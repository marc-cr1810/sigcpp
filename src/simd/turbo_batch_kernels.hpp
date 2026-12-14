// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Inter-frame batch BCJR for the LTE 8-state turbo constituent code.
//
// The single-frame kernel puts the eight trellis states in the eight lanes of a
// vector, which fills the register but leaves the decoder latency-bound: each
// forward step is a serial chain of two cross-lane permutes, an add, a max and a
// normalize -- roughly eighteen cycles of dependency for seven instructions of
// work, and the backward step pays two horizontal reductions on top.
//
// Putting independent frames in the lanes instead turns the state index into a
// plain array index: the permutes vanish, the horizontal reductions become
// vertical ones, and the eight state updates of a step are independent of each
// other, so they pipeline. What is left is ordinary data-parallel C++ over the
// batch dimension, which every per-ISA translation unit vectorizes on its own.

#pragma once

#include <sig/core/config.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

#if defined(SIG_TURBO_NEON_MAX)
#include <arm_neon.h>
#include <bit>
#endif

// Force-inlines a lambda the state loops are written out through.
#if !defined(SIG_TURBO_LAMBDA_INLINE)
#if defined(__GNUC__) || defined(__clang__)
#define SIG_TURBO_LAMBDA_INLINE __attribute__((always_inline))
#else
#define SIG_TURBO_LAMBDA_INLINE
#endif
#endif

namespace sig::simd::detail
{

// Internal linkage: every per-ISA translation unit compiles these with its own
// instruction set, and with external linkage the linker would keep one copy of
// each template for all of them -- possibly the scalar target's.
namespace
{

// Widest batch a single kernel invocation accepts.
inline constexpr std::size_t TURBO_BATCH_MAX = 16;
inline constexpr std::size_t TURBO_STATES = 8;

// LTE (13,15)_8 trellis, transcribed from the single-frame kernel's shuffle
// masks: `pre0[s]` / `pre1[s]` are the predecessors of state `s` under input 0
// and 1, `nxt0[s]` / `nxt1[s]` its successors, and the parity arrays the sign
// the branch metric carries in the forward and backward recursions.
inline constexpr std::array<uint8_t, TURBO_STATES> TURBO_PRE0{0, 3, 4, 7, 1, 2, 5, 6};
inline constexpr std::array<uint8_t, TURBO_STATES> TURBO_PRE1{1, 2, 5, 6, 0, 3, 4, 7};
inline constexpr std::array<uint8_t, TURBO_STATES> TURBO_NXT0{0, 4, 5, 1, 2, 6, 7, 3};
inline constexpr std::array<uint8_t, TURBO_STATES> TURBO_NXT1{4, 0, 1, 5, 6, 2, 3, 7};
inline constexpr std::array<float, TURBO_STATES> TURBO_FWD_PAR{1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f};
inline constexpr std::array<float, TURBO_STATES> TURBO_BWD_PAR{1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f};

inline constexpr float TURBO_NEG_INF = -1.0e9f;

// One frame per lane, held in `turbo_lanes_t<Batch>`: either a vector type of
// exactly `Batch` floats, so each lane loop below is a few whole-register
// operations whatever the compiler's loop vectorizer decides, or an array the
// same operations loop over.
//
//   Clang: always the vector type. Written as plain loops, Clang left much of
//          this kernel scalar (batch decoding 2.3x slower than GCC); it splits
//          a vector wider than the target's registers cleanly.
//   GCC:   the vector type when it fits the target's registers (8 lanes from
//          AVX, 16 from AVX-512), otherwise the array. GCC vectorizes the loops
//          well, but lowers an over-wide vector type poorly (3x slower on SSE).
//   other: the array.
//
// SIG_TURBO_PORTABLE_LANES forces the array everywhere, to test that path.
template <std::size_t Batch>
struct turbo_lanes_array_t
{
  std::array<float, Batch> v;

  SIG_ALWAYS_INLINE auto operator[](std::size_t i) noexcept -> float& { return v[i]; }
  SIG_ALWAYS_INLINE auto operator[](std::size_t i) const noexcept -> float { return v[i]; }

  template <typename F>
  SIG_ALWAYS_INLINE static auto map(F f) noexcept -> turbo_lanes_array_t
  {
    turbo_lanes_array_t r{};
    for (std::size_t i = 0; i < Batch; ++i)
    {
      r.v[i] = f(i);
    }
    return r;
  }
  SIG_ALWAYS_INLINE friend auto operator+(turbo_lanes_array_t a, turbo_lanes_array_t b) noexcept -> turbo_lanes_array_t
  {
    return map([&](std::size_t i) { return a.v[i] + b.v[i]; });
  }
  SIG_ALWAYS_INLINE friend auto operator-(turbo_lanes_array_t a, turbo_lanes_array_t b) noexcept -> turbo_lanes_array_t
  {
    return map([&](std::size_t i) { return a.v[i] - b.v[i]; });
  }
  SIG_ALWAYS_INLINE friend auto operator+(turbo_lanes_array_t a, float b) noexcept -> turbo_lanes_array_t
  {
    return map([&](std::size_t i) { return a.v[i] + b; });
  }
  SIG_ALWAYS_INLINE friend auto operator*(float a, turbo_lanes_array_t b) noexcept -> turbo_lanes_array_t
  {
    return map([&](std::size_t i) { return a * b.v[i]; });
  }
  SIG_ALWAYS_INLINE friend auto operator*(turbo_lanes_array_t a, float b) noexcept -> turbo_lanes_array_t
  {
    return map([&](std::size_t i) { return a.v[i] * b; });
  }
  SIG_ALWAYS_INLINE friend auto operator*(turbo_lanes_array_t a, turbo_lanes_array_t b) noexcept -> turbo_lanes_array_t
  {
    return map([&](std::size_t i) { return a.v[i] * b.v[i]; });
  }
  SIG_ALWAYS_INLINE friend auto operator/(float a, turbo_lanes_array_t b) noexcept -> turbo_lanes_array_t
  {
    return map([&](std::size_t i) { return a / b.v[i]; });
  }
  SIG_ALWAYS_INLINE auto operator-=(turbo_lanes_array_t b) noexcept -> turbo_lanes_array_t&
  {
    *this = *this - b;
    return *this;
  }
};

#if defined(__GNUC__) && !defined(SIG_TURBO_PORTABLE_LANES)
template <std::size_t Batch>
struct turbo_lanes_vector_of
{
  typedef float type __attribute__((vector_size(Batch * sizeof(float)))); // NOLINT(modernize-use-using): attribute
};

// Widest lane vector, in bytes, to use the vector type for.
#if defined(__clang__)
inline constexpr std::size_t TURBO_LANES_MAX_BYTES = 64;
#elif defined(__AVX512F__)
inline constexpr std::size_t TURBO_LANES_MAX_BYTES = 64;
#elif defined(__AVX__)
inline constexpr std::size_t TURBO_LANES_MAX_BYTES = 32;
#else
inline constexpr std::size_t TURBO_LANES_MAX_BYTES = 16;
#endif

// The helpers pass vectors wider than the baseline ISA by value, which GCC and
// Clang note (-Wpsabi) as an ABI change in the SSE and scalar targets. Every
// helper is always inlined into the kernel, so no such call exists; the
// library's build turns the note off (GCC reports it at the end of the
// translation unit, out of reach of a diagnostic pragma).
template <std::size_t Batch>
using turbo_lanes_t = std::conditional_t<(Batch * sizeof(float) <= TURBO_LANES_MAX_BYTES),
                                         typename turbo_lanes_vector_of<Batch>::type,
                                         turbo_lanes_array_t<Batch>>;
#else
template <std::size_t Batch>
using turbo_lanes_t = turbo_lanes_array_t<Batch>;
#endif

template <typename V>
SIG_ALWAYS_INLINE auto turbo_lanes_max(V a, V b) noexcept -> V
{
  if constexpr (requires { a.v; })
  {
    return V::map([&](std::size_t i) { return a.v[i] > b.v[i] ? a.v[i] : b.v[i]; });
  }
#if defined(SIG_TURBO_NEON_MAX)
  else if constexpr (sizeof(V) == 16)
  {
    // fmax: one instruction where the select below is a compare and a bit
    // select, both on every recursion's critical path. It differs from the
    // select only for NaN, which the clamped inputs never give, and in which
    // of two equal zeros it returns, which no later sum or sign test sees.
    return std::bit_cast<V>(vmaxq_f32(std::bit_cast<float32x4_t>(a), std::bit_cast<float32x4_t>(b)));
  }
#endif
  else
  {
    return a > b ? a : b;
  }
}

template <typename V>
SIG_ALWAYS_INLINE auto turbo_lanes_min(V a, V b) noexcept -> V
{
  if constexpr (requires { a.v; })
  {
    return V::map([&](std::size_t i) { return a.v[i] > b.v[i] ? b.v[i] : a.v[i]; });
  }
  else
  {
    return a > b ? b : a;
  }
}

template <typename V>
SIG_ALWAYS_INLINE auto turbo_lanes_load(const float* p) noexcept -> V
{
  V v;
  std::memcpy(&v, p, sizeof(V));
  return v;
}

template <typename V>
SIG_ALWAYS_INLINE auto turbo_lanes_store(float* p, const V& v) noexcept -> void
{
  std::memcpy(p, &v, sizeof(V));
}

template <typename V>
SIG_ALWAYS_INLINE auto turbo_lanes_splat(float x) noexcept -> V
{
  return V{} + x;
}

template <bool Exact, std::size_t Batch>
SIG_ALWAYS_INLINE auto turbo_lanes_max_star(turbo_lanes_t<Batch> a, turbo_lanes_t<Batch> b) noexcept
    -> turbo_lanes_t<Batch>
{
  auto hi = turbo_lanes_max(a, b);
  if constexpr (Exact)
  {
    const auto lo = turbo_lanes_min(a, b);
    for (std::size_t i = 0; i < Batch; ++i)
    {
      hi[i] += std::log1p(std::exp(lo[i] - hi[i]));
    }
  }
  return hi;
}

template <std::size_t Batch>
using turbo_lane_states_t = std::array<turbo_lanes_t<Batch>, TURBO_STATES>;

// f(integral_constant<s>) for each state s in order: the state loops written
// out, so every trellis index is a constant and the states stay in registers.
// As plain loops GCC kept some rolled on NEON, loading the indices from the
// tables and the states from the stack.
template <typename F, std::size_t... S>
SIG_ALWAYS_INLINE auto turbo_each_state(F&& f, std::index_sequence<S...> /*states*/) noexcept -> void
{
  (f(std::integral_constant<std::size_t, S>{}), ...);
}

template <typename F>
SIG_ALWAYS_INLINE auto turbo_each_state(F&& f) noexcept -> void
{
  turbo_each_state(f, std::make_index_sequence<TURBO_STATES>{});
}

// Subtract state 0 from every state to keep the recursion bounded.
template <std::size_t Batch>
SIG_ALWAYS_INLINE auto turbo_lanes_normalize(turbo_lane_states_t<Batch>& m) noexcept -> void
{
  const auto base = m[0];
  for (auto& row : m)
  {
    row -= base;
  }
}

// One trellis step: `next[s] = max*(cur[from0[s]] + g, cur[from1[s]] - g)` with
// `g = hs + parity[s] * hp`, then normalized.
template <bool Exact, std::size_t Batch>
SIG_ALWAYS_INLINE auto turbo_lanes_step(
    turbo_lanes_t<Batch> hs,
    turbo_lanes_t<Batch> hp,
    const std::array<uint8_t, TURBO_STATES>& from0,
    const std::array<uint8_t, TURBO_STATES>& from1,
    const std::array<float, TURBO_STATES>& parity,
    const turbo_lane_states_t<Batch>& cur) noexcept -> turbo_lane_states_t<Batch>
{
  turbo_lane_states_t<Batch> next;
  turbo_each_state(
      [&](auto sc) SIG_TURBO_LAMBDA_INLINE
      {
        constexpr std::size_t s = decltype(sc)::value;
        const auto g = hs + parity[s] * hp;
        next[s] = turbo_lanes_max_star<Exact, Batch>(cur[from0[s]] + g, cur[from1[s]] - g);
      });
  turbo_lanes_normalize<Batch>(next);
  return next;
}

template <std::size_t Batch>
SIG_ALWAYS_INLINE auto turbo_lanes_initial() noexcept -> turbo_lane_states_t<Batch>
{
  turbo_lane_states_t<Batch> m;
  m.fill(turbo_lanes_splat<turbo_lanes_t<Batch>>(TURBO_NEG_INF));
  m[0] = turbo_lanes_splat<turbo_lanes_t<Batch>>(0.0f);
  return m;
}

template <std::size_t Batch>
SIG_ALWAYS_INLINE auto turbo_lanes_store_states(float* p, const turbo_lane_states_t<Batch>& m) noexcept -> void
{
  for (std::size_t s = 0; s < TURBO_STATES; ++s)
  {
    turbo_lanes_store(p + s * Batch, m[s]);
  }
}

// e^x for x in [-87, 0]: 2^n times a degree-5 polynomial on
// [-ln 2 / 2, ln 2 / 2], n rounded by the 1.5 * 2^23 shift and ln 2 split in
// two (Cody-Waite) so n ln 2 is exact. Lane loops of these vectorize.
SIG_ALWAYS_INLINE auto turbo_exp_nonpos(float x) noexcept -> float
{
  constexpr float SHIFT = 12582912.0f;
  const float n = (x * 1.4426950408889634f + SHIFT) - SHIFT;
  const float r = (x - n * 0.693145751953125f) - n * 1.428606765330187e-06f;
  float p = 0.0083333333f * r + 0.0416666667f;
  p = p * r + 0.16666667f;
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  const auto e = static_cast<uint32_t>(static_cast<int32_t>(n) + 127) << 23;
  float scale;
  std::memcpy(&scale, &e, sizeof(scale));
  return p * scale;
}

// ln x for x in [FLT_MIN, FLT_MAX]: the exponent, and ln(1 + f) for the
// mantissa taken into [sqrt(1/2), sqrt(2)) as f - f^2/2 + f^3 q(f), q of
// degree 6 (8.7e-8 at most off).
SIG_ALWAYS_INLINE auto turbo_log_pos(float x) noexcept -> float
{
  int32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  // Rebias by sqrt(1/2)'s bits so a mantissa from sqrt(2) up carries into the
  // exponent.
  const int32_t off = bits - 0x3F3504F3;
  const int32_t e = off >> 23;
  const int32_t mbits = (off & 0x007FFFFF) + 0x3F3504F3;
  float m;
  std::memcpy(&m, &mbits, sizeof(m));
  const float f = m - 1.0f;
  float q = 0.0927228331565857f * f - 0.14118431508541107f;
  q = q * f + 0.14676378667354584f;
  q = q * f - 0.16592855751514435f;
  q = q * f + 0.19985128939151764f;
  q = q * f - 0.2500092089176178f;
  q = q * f + 0.3333340883255005f;
  const float f2 = f * f;
  return (f - 0.5f * f2 + f2 * f * q) + static_cast<float>(e) * 0.6931471805599453f;
}

template <typename V, std::size_t Batch, typename F>
SIG_ALWAYS_INLINE auto turbo_lanes_apply(V a, F f) noexcept -> V
{
  std::array<float, Batch> t;
  std::memcpy(t.data(), &a, sizeof(V));
  for (std::size_t i = 0; i < Batch; ++i)
  {
    t[i] = f(t[i]);
  }
  std::memcpy(&a, t.data(), sizeof(V));
  return a;
}

// The backward sweeps read the alpha rows in descending order, which the
// Cortex-A53's prefetcher does not follow: every row waited on L2, and on
// memory once the trace outgrew L2 (K = 6144). Each cache line of the row
// TURBO_PREFETCH_ROWS ahead is asked for here.
inline constexpr std::size_t TURBO_PREFETCH_ROWS = 8;

template <std::size_t SB>
SIG_ALWAYS_INLINE auto turbo_prefetch_alpha_row(const float* cur_a, std::size_t ii) noexcept -> void
{
#if defined(__GNUC__)
  if (ii >= TURBO_PREFETCH_ROWS)
  {
    for (std::size_t o = 0; o < SB; o += 16)
    {
      __builtin_prefetch(cur_a - TURBO_PREFETCH_ROWS * SB + o);
    }
  }
#else
  (void)cur_a;
  (void)ii;
#endif
}

// The forward sweep, every row of alpha stored, then the backward one:
// fwd(i, alpha) is the forward step over bit i, bwd(i, row) the backward step
// over bit i, given the alpha before it as SB floats.
template <std::size_t Batch, typename Fwd, typename Bwd>
SIG_ALWAYS_INLINE auto turbo_batch_sweeps(
    std::size_t k,
    const turbo_lane_states_t<Batch>& alpha0,
    float* __restrict alpha_scratch,
    Fwd&& fwd,
    Bwd&& bwd) noexcept -> void
{
  constexpr std::size_t SB = TURBO_STATES * Batch;
  using states = turbo_lane_states_t<Batch>;
  states alpha = alpha0;
  turbo_lanes_store_states<Batch>(alpha_scratch, alpha);
  for (std::size_t i = 0; i < k; ++i)
  {
    alpha = fwd(i, alpha);
    turbo_lanes_store_states<Batch>(alpha_scratch + (i + 1) * SB, alpha);
  }
  for (std::size_t ii = k; ii-- > 0;)
  {
    const float* cur_a = alpha_scratch + ii * SB;
    turbo_prefetch_alpha_row<SB>(cur_a, ii);
    bwd(ii, cur_a);
  }
}

// Exact Log-MAP as the normalized MAP recursion: the trellis in the linear
// domain, where max* is an addition -- mathematically the log-domain kernel
// below, up to one positive scale a step, which cancels. The log-domain one
// spends an exponential and a logarithm on every max*, 46 a step; this spends
// two exponentials a step and one logarithm a bit, the extrinsic's.
//
// A branch weighs e^(+-hs +- hp), here scaled by e^(-|hs| - |hp|), common to
// every branch of the step: each factor is then 1 or e^(-2|h|), which cannot
// overflow. With sp = e^(hs - |hs|), sn = e^(-hs - |hs|), pp and pn alike, the
// branch g = hs + parity * hp weighs sp pp (parity +) or sp pn (-), and -g
// weighs sn pn or sn pp.
//
// |hp| goes to 40 at most (an LLR of 80): from every state the branch whose
// input agrees with hs weighs at least e^(-2|hp|), so metrics normalized to
// sum 1 sum to at least e^(-80) / 8 a step later, inside float. |hs| goes to
// 43.5, the exponential's range; that branch then weighs e^-87, not 0.
//
// The extrinsic leaves the systematic factor out, L_e = ln(S0 / S1) with S_u
// the sum of alpha * parity factor * beta over the input-u branches, and
// app = L_e + l_in: app first, less l_in, would lose L_e to an underflowed
// systematic factor whenever |l_in| is large. The single-frame NEON kernel
// (neon64_turbo_siso_logmap_f32) is the same algorithm.
template <std::size_t Batch, std::size_t Stride = Batch>
inline auto turbo_lte_siso_batch_linear(
    const float* __restrict sys,
    const float* __restrict apriori,
    const float* __restrict par,
    const float* __restrict tail6,
    std::size_t k,
    float ext_scale,
    float* __restrict alpha_scratch,
    float* __restrict ext_out,
    float* __restrict app_out) noexcept -> void
{
  using lanes = turbo_lanes_t<Batch>;
  using states = turbo_lane_states_t<Batch>;

  struct factors
  {
    lanes plus_pp;  // sp pp: g with parity +
    lanes plus_pn;  // sp pn: g with parity -
    lanes minus_pn; // sn pn: -g with parity +
    lanes minus_pp; // sn pp: -g with parity -
    lanes pp;
    lanes pn;
  };
  const auto make_factors = [](lanes hs, lanes hp) noexcept -> factors
  {
    std::array<float, Batch> s;
    std::array<float, Batch> p;
    std::memcpy(s.data(), &hs, sizeof(lanes));
    std::memcpy(p.data(), &hp, sizeof(lanes));
    std::array<float, Batch> sp;
    std::array<float, Batch> sn;
    std::array<float, Batch> pp;
    std::array<float, Batch> pn;
    for (std::size_t i = 0; i < Batch; ++i)
    {
      // std::min(0, NaN) is 0: a NaN input (an infinite LLR met by its
      // opposite) weighs as h = 0, no evidence, rather than poisoning the
      // recursion.
      const float es = turbo_exp_nonpos(std::max(-87.0f, std::min(0.0f, -2.0f * std::fabs(s[i]))));
      const float ep = turbo_exp_nonpos(std::max(-80.0f, std::min(0.0f, -2.0f * std::fabs(p[i]))));
      sp[i] = s[i] >= 0.0f ? 1.0f : es;
      sn[i] = s[i] >= 0.0f ? es : 1.0f;
      pp[i] = p[i] >= 0.0f ? 1.0f : ep;
      pn[i] = p[i] >= 0.0f ? ep : 1.0f;
    }
    factors f;
    const auto sp_l = turbo_lanes_load<lanes>(sp.data());
    const auto sn_l = turbo_lanes_load<lanes>(sn.data());
    f.pp = turbo_lanes_load<lanes>(pp.data());
    f.pn = turbo_lanes_load<lanes>(pn.data());
    f.plus_pp = sp_l * f.pp;
    f.plus_pn = sp_l * f.pn;
    f.minus_pn = sn_l * f.pn;
    f.minus_pp = sn_l * f.pp;
    return f;
  };
  const auto normalize = [](states& m) noexcept
  {
    auto sum = m[0];
    for (std::size_t s = 1; s < TURBO_STATES; ++s)
    {
      sum = sum + m[s];
    }
    const auto inv = 1.0f / sum;
    for (auto& row : m)
    {
      row = row * inv;
    }
  };
  // next[s] = cur[from0[s]] * w(g) + cur[from1[s]] * w(-g), normalized.
  const auto step = [&](const factors& f,
                        const std::array<uint8_t, TURBO_STATES>& from0,
                        const std::array<uint8_t, TURBO_STATES>& from1,
                        const std::array<float, TURBO_STATES>& parity,
                        const states& cur) noexcept -> states
  {
    states next;
    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const bool plus = parity[s] > 0.0f;
      next[s] = cur[from0[s]] * (plus ? f.plus_pp : f.plus_pn) + cur[from1[s]] * (plus ? f.minus_pn : f.minus_pp);
    }
    normalize(next);
    return next;
  };
  const auto initial = []() noexcept -> states
  {
    states m;
    m.fill(turbo_lanes_splat<lanes>(0.0f));
    m[0] = turbo_lanes_splat<lanes>(1.0f);
    return m;
  };

  states beta = initial();
  for (std::size_t t = 3; t-- > 0;)
  {
    const auto hs = 0.5f * turbo_lanes_load<lanes>(tail6 + (2 * t) * Stride);
    const auto hp = 0.5f * turbo_lanes_load<lanes>(tail6 + (2 * t + 1) * Stride);
    beta = step(make_factors(hs, hp), TURBO_NXT0, TURBO_NXT1, TURBO_BWD_PAR, beta);
  }

  const auto ext_lo = turbo_lanes_splat<lanes>(-24.0f);
  const auto ext_hi = turbo_lanes_splat<lanes>(24.0f);
  const auto tiny = turbo_lanes_splat<lanes>(std::numeric_limits<float>::min());
  const auto huge = turbo_lanes_splat<lanes>(std::numeric_limits<float>::max());
  const auto fwd = [&](std::size_t i, const states& a) SIG_TURBO_LAMBDA_INLINE -> states
  {
    const auto hs = 0.5f * (turbo_lanes_load<lanes>(sys + i * Stride) + turbo_lanes_load<lanes>(apriori + i * Stride));
    const auto hp = 0.5f * turbo_lanes_load<lanes>(par + i * Stride);
    return step(make_factors(hs, hp), TURBO_PRE0, TURBO_PRE1, TURBO_FWD_PAR, a);
  };
  const auto bwd = [&](std::size_t ii, const float* cur_a) SIG_TURBO_LAMBDA_INLINE
  {
    const auto l_in = turbo_lanes_load<lanes>(sys + ii * Stride) + turbo_lanes_load<lanes>(apriori + ii * Stride);
    const auto hp = 0.5f * turbo_lanes_load<lanes>(par + ii * Stride);
    const factors f = make_factors(0.5f * l_in, hp);

    // S_u over the input-u branches, with the parity factor alone.
    auto s0 = turbo_lanes_splat<lanes>(0.0f);
    auto s1 = turbo_lanes_splat<lanes>(0.0f);
    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const bool plus = TURBO_BWD_PAR[s] > 0.0f;
      const auto a_s = turbo_lanes_load<lanes>(cur_a + s * Batch);
      s0 = s0 + a_s * beta[TURBO_NXT0[s]] * (plus ? f.pp : f.pn);
      s1 = s1 + a_s * beta[TURBO_NXT1[s]] * (plus ? f.pn : f.pp);
    }
    // Each sum floored at FLT_MIN (both underflowed: L_e = 0), the ratio kept
    // inside the normal floats.
    const auto ratio = turbo_lanes_max(s0, tiny) * (1.0f / turbo_lanes_max(s1, tiny));
    const auto le = turbo_lanes_apply<lanes, Batch>(turbo_lanes_min(turbo_lanes_max(ratio, tiny), huge), turbo_log_pos);
    turbo_lanes_store(app_out + ii * Stride, le + l_in);
    turbo_lanes_store(ext_out + ii * Stride, turbo_lanes_min(turbo_lanes_max(le * ext_scale, ext_lo), ext_hi));

    beta = step(f, TURBO_NXT0, TURBO_NXT1, TURBO_BWD_PAR, beta);
  };
  turbo_batch_sweeps<Batch>(k, initial(), alpha_scratch, fwd, bwd);
}

template <bool Exact, std::size_t Batch, std::size_t Stride = Batch>
inline auto turbo_lte_siso_batch_impl(
    const float* __restrict sys,
    const float* __restrict apriori,
    const float* __restrict par,
    const float* __restrict tail6,
    std::size_t k,
    float ext_scale,
    float* __restrict alpha_scratch,
    float* __restrict ext_out,
    float* __restrict app_out) noexcept -> void
{
  using lanes = turbo_lanes_t<Batch>;
  using states = turbo_lane_states_t<Batch>;

  states beta = turbo_lanes_initial<Batch>();

  // Three tail steps terminate the trellis before the data sweep begins.
  for (std::size_t t = 3; t-- > 0;)
  {
    const auto hs = 0.5f * turbo_lanes_load<lanes>(tail6 + (2 * t) * Stride);
    const auto hp = 0.5f * turbo_lanes_load<lanes>(tail6 + (2 * t + 1) * Stride);
    beta = turbo_lanes_step<Exact, Batch>(hs, hp, TURBO_NXT0, TURBO_NXT1, TURBO_BWD_PAR, beta);
  }

  const auto ext_lo = turbo_lanes_splat<lanes>(-24.0f);
  const auto ext_hi = turbo_lanes_splat<lanes>(24.0f);
  const auto fwd = [&](std::size_t i, const states& a) SIG_TURBO_LAMBDA_INLINE -> states
  {
    const auto hs = 0.5f * (turbo_lanes_load<lanes>(sys + i * Stride) + turbo_lanes_load<lanes>(apriori + i * Stride));
    const auto hp = 0.5f * turbo_lanes_load<lanes>(par + i * Stride);
    return turbo_lanes_step<Exact, Batch>(hs, hp, TURBO_PRE0, TURBO_PRE1, TURBO_FWD_PAR, a);
  };
  const auto bwd = [&](std::size_t ii, const float* cur_a) SIG_TURBO_LAMBDA_INLINE
  {
    const auto l_in = turbo_lanes_load<lanes>(sys + ii * Stride) + turbo_lanes_load<lanes>(apriori + ii * Stride);
    const auto hs = 0.5f * l_in;
    const auto hp = 0.5f * turbo_lanes_load<lanes>(par + ii * Stride);

    // One pass over the states: their two candidates, the APP's running max*
    // and the new beta. In state order the trellis's butterflies -- (0, 1),
    // (2, 3), (4, 5), (6, 7), each pair reading the same two betas -- come one
    // after another, so each pair of old betas dies as its pair of new ones is
    // made: separate passes held all sixteen candidates at once. The
    // operations and their order are those of separate passes.
    states next;
    lanes m0;
    lanes m1;
    turbo_each_state(
        [&](auto sc) SIG_TURBO_LAMBDA_INLINE
        {
          constexpr std::size_t s = decltype(sc)::value;
          const auto bg = hs + TURBO_BWD_PAR[s] * hp;
          const auto b0 = beta[TURBO_NXT0[s]] + bg;
          const auto b1 = beta[TURBO_NXT1[s]] - bg;
          // Per-frame APP: a max* over the eight state rows, each lane its own frame.
          const auto a_s = turbo_lanes_load<lanes>(cur_a + s * Batch);
          if constexpr (s == 0)
          {
            m0 = a_s + b0;
            m1 = a_s + b1;
          }
          else
          {
            m0 = turbo_lanes_max_star<Exact, Batch>(m0, a_s + b0);
            m1 = turbo_lanes_max_star<Exact, Batch>(m1, a_s + b1);
          }
          next[s] = turbo_lanes_max_star<Exact, Batch>(b0, b1);
        });

    const auto app = m0 - m1;
    turbo_lanes_store(app_out + ii * Stride, app);
    turbo_lanes_store(ext_out + ii * Stride, turbo_lanes_min(turbo_lanes_max((app - l_in) * ext_scale, ext_lo), ext_hi));

    beta = next;
    turbo_lanes_normalize<Batch>(beta);
  };
  turbo_batch_sweeps<Batch>(k, turbo_lanes_initial<Batch>(), alpha_scratch, fwd, bwd);
}

// Lanes a kernel pass takes at once: 0 for the whole batch, else a divisor
// of it. A target whose registers cannot hold eight states of the whole batch
// defines SIG_TURBO_LANE_GROUP before including this header and the batch
// runs as groups of that many frames, one pass each, every group reading its
// lanes of the interleaved rows and keeping its own part of alpha_scratch.
// The arithmetic of every lane is unchanged.
//
// NEON (4): eight frames in two registers a state spilled the states of both
// recursions to the stack around every step, on a Cortex-A53 a third of the
// single-frame decoder's speed; four frames hold a step's sixteen metrics in
// sixteen registers.
#if defined(SIG_TURBO_LANE_GROUP)
inline constexpr std::size_t TURBO_LANE_GROUP = SIG_TURBO_LANE_GROUP;
#else
inline constexpr std::size_t TURBO_LANE_GROUP = 0;
#endif

template <std::size_t Batch>
SIG_ALWAYS_INLINE auto turbo_lte_siso_batch_width(
    const float* sys,
    const float* apriori,
    const float* par,
    const float* tail6,
    std::size_t k,
    float ext_scale,
    bool exact_log_map,
    float* alpha_scratch,
    float* ext_out,
    float* app_out) noexcept -> void
{
  constexpr std::size_t G = (TURBO_LANE_GROUP != 0 && TURBO_LANE_GROUP < Batch) ? TURBO_LANE_GROUP : Batch;
  static_assert(Batch % G == 0, "the lane group must divide the batch");
  for (std::size_t g = 0; g < Batch; g += G)
  {
    float* alpha = alpha_scratch + (g / G) * (k + 1) * TURBO_STATES * G;
    if (exact_log_map)
    {
      turbo_lte_siso_batch_linear<G, Batch>(
          sys + g, apriori + g, par + g, tail6 + g, k, ext_scale, alpha, ext_out + g, app_out + g);
    }
    else
    {
      turbo_lte_siso_batch_impl<false, G, Batch>(
          sys + g, apriori + g, par + g, tail6 + g, k, ext_scale, alpha, ext_out + g, app_out + g);
    }
  }
}

inline auto turbo_lte_siso_batch_generic(
    const float* sys,
    const float* apriori,
    const float* par,
    const float* tail6,
    std::size_t k,
    std::size_t batch,
    float ext_scale,
    bool exact_log_map,
    float* alpha_scratch,
    float* ext_out,
    float* app_out) noexcept -> void
{
  // The batch width must be a compile-time constant or the lane loops, only
  // `batch` iterations long, get vectorized behind runtime guards that cost more
  // than they save. Only the widths the decoders actually use are instantiated.
  if (batch == 8)
  {
    turbo_lte_siso_batch_width<8>(sys, apriori, par, tail6, k, ext_scale, exact_log_map, alpha_scratch, ext_out, app_out);
  }
  else if (batch == 16)
  {
    turbo_lte_siso_batch_width<16>(
        sys, apriori, par, tail6, k, ext_scale, exact_log_map, alpha_scratch, ext_out, app_out);
  }
}

} // namespace

}  // namespace sig::simd::detail
