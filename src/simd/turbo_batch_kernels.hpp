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
#include <type_traits>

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
  for (std::size_t s = 0; s < TURBO_STATES; ++s)
  {
    const auto g = hs + parity[s] * hp;
    next[s] = turbo_lanes_max_star<Exact, Batch>(cur[from0[s]] + g, cur[from1[s]] - g);
  }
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

template <bool Exact, std::size_t Batch>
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
  constexpr std::size_t SB = TURBO_STATES * Batch;

  // ---- Forward recursion, every step stored for the backward sweep ----------
  states alpha = turbo_lanes_initial<Batch>();
  turbo_lanes_store_states<Batch>(alpha_scratch, alpha);
  for (std::size_t i = 0; i < k; ++i)
  {
    const auto hs = 0.5f * (turbo_lanes_load<lanes>(sys + i * Batch) + turbo_lanes_load<lanes>(apriori + i * Batch));
    const auto hp = 0.5f * turbo_lanes_load<lanes>(par + i * Batch);
    alpha = turbo_lanes_step<Exact, Batch>(hs, hp, TURBO_PRE0, TURBO_PRE1, TURBO_FWD_PAR, alpha);
    turbo_lanes_store_states<Batch>(alpha_scratch + (i + 1) * SB, alpha);
  }

  // ---- Backward recursion ---------------------------------------------------
  states beta = turbo_lanes_initial<Batch>();

  // Three tail steps terminate the trellis before the data sweep begins.
  for (std::size_t t = 3; t-- > 0;)
  {
    const auto hs = 0.5f * turbo_lanes_load<lanes>(tail6 + (2 * t) * Batch);
    const auto hp = 0.5f * turbo_lanes_load<lanes>(tail6 + (2 * t + 1) * Batch);
    beta = turbo_lanes_step<Exact, Batch>(hs, hp, TURBO_NXT0, TURBO_NXT1, TURBO_BWD_PAR, beta);
  }

  const auto ext_lo = turbo_lanes_splat<lanes>(-24.0f);
  const auto ext_hi = turbo_lanes_splat<lanes>(24.0f);
  for (std::size_t ii = k; ii-- > 0;)
  {
    const float* cur_a = alpha_scratch + ii * SB;
    const auto l_in = turbo_lanes_load<lanes>(sys + ii * Batch) + turbo_lanes_load<lanes>(apriori + ii * Batch);
    const auto hs = 0.5f * l_in;
    const auto hp = 0.5f * turbo_lanes_load<lanes>(par + ii * Batch);

    states b0;
    states b1;
    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const auto bg = hs + TURBO_BWD_PAR[s] * hp;
      b0[s] = beta[TURBO_NXT0[s]] + bg;
      b1[s] = beta[TURBO_NXT1[s]] - bg;
    }

    // Per-frame APP: a max* over the eight state rows, each lane its own frame.
    const auto a0 = turbo_lanes_load<lanes>(cur_a);
    auto m0 = a0 + b0[0];
    auto m1 = a0 + b1[0];
    for (std::size_t s = 1; s < TURBO_STATES; ++s)
    {
      const auto a_s = turbo_lanes_load<lanes>(cur_a + s * Batch);
      m0 = turbo_lanes_max_star<Exact, Batch>(m0, a_s + b0[s]);
      m1 = turbo_lanes_max_star<Exact, Batch>(m1, a_s + b1[s]);
    }

    const auto app = m0 - m1;
    turbo_lanes_store(app_out + ii * Batch, app);
    turbo_lanes_store(ext_out + ii * Batch, turbo_lanes_min(turbo_lanes_max((app - l_in) * ext_scale, ext_lo), ext_hi));

    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      beta[s] = turbo_lanes_max_star<Exact, Batch>(b0[s], b1[s]);
    }
    turbo_lanes_normalize<Batch>(beta);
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
    if (exact_log_map)
    {
      turbo_lte_siso_batch_impl<true, 8>(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
    }
    else
    {
      turbo_lte_siso_batch_impl<false, 8>(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
    }
  }
  else if (batch == 16)
  {
    if (exact_log_map)
    {
      turbo_lte_siso_batch_impl<true, 16>(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
    }
    else
    {
      turbo_lte_siso_batch_impl<false, 16>(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
    }
  }
}

} // namespace

}  // namespace sig::simd::detail
