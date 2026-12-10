// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>

#include "sig/core/config.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/simd/dispatch.hpp"
#include "sig/simd/kernels.hpp"
#include "simd/fir_kernels.hpp"
#include "simd/resamp_kernels.hpp"

namespace sig::simd::detail
{

// Whole-buffer kernel table. The indirect call is paid once per span invocation
// rather than per sample, keeping inner vector loops free of dispatch overhead.
struct target_table_t
{
  arch_e arch;
  const char* name;

  void (*complex_mul_cf32)(const std::complex<float>* a, const std::complex<float>* b, std::complex<float>* out, std::size_t n) noexcept;
  void (*complex_conj_mul_cf32)(const std::complex<float>* a, const std::complex<float>* b, std::complex<float>* out, std::size_t n) noexcept;
  void (*complex_mag_sq_cf32)(const std::complex<float>* in, float* out, std::size_t n) noexcept;
  void (*complex_scale_cf32)(const std::complex<float>* in, float gain, std::complex<float>* out, std::size_t n) noexcept;
  void (*apply_window_cf32)(const std::complex<float>* in, const float* win, std::complex<float>* out, std::size_t n) noexcept;
  void (*apply_window_f32)(const float* in, const float* win, float* out, std::size_t n) noexcept;

  float (*dot_f32)(const float* a, const float* b, std::size_t n) noexcept;
  std::complex<float> (*dot_cf32_f32)(const std::complex<float>* iq, const float* taps, std::size_t n) noexcept;
  std::complex<float> (*dot_cf32)(const std::complex<float>* a, const std::complex<float>* b, std::size_t n) noexcept;
  std::complex<float> (*dot_conj_cf32)(const std::complex<float>* a, const std::complex<float>* b, std::size_t n) noexcept;
  float (*energy_f32)(const float* in, std::size_t n) noexcept;
  float (*energy_cf32)(const std::complex<float>* in, std::size_t n) noexcept;

  void (*deinterleave_cf32)(const std::complex<float>* in, float* out_i, float* out_q, std::size_t n) noexcept;
  void (*interleave_cf32)(const float* in_i, const float* in_q, std::complex<float>* out, std::size_t n) noexcept;

  void (*ci16_to_cf32)(const iq16_t* in, std::complex<float>* out, std::size_t n) noexcept;
  void (*cf32_to_ci16)(const std::complex<float>* in, iq16_t* out, std::size_t n) noexcept;
  void (*cu8_to_cf32)(const iqu8_t* in, std::complex<float>* out, std::size_t n) noexcept;

  void (*quantize_llr8_f32)(const float* in, float scale, llr8_t* out, std::size_t n) noexcept;
  void (*llr8_sat_add)(const llr8_t* a, const llr8_t* b, llr8_t* out, std::size_t n) noexcept;

  void (*nco_mix_cf32)(const std::complex<float>* in_nullable, std::complex<float>* out, std::size_t n, uint64_t& phase_inout, uint64_t phase_inc, float sign) noexcept;
  void (*fft_radix4_first_cf32)(std::complex<float>* data, std::size_t n, bool inverse) noexcept;
  void (*fft_radix2_stage_cf32)(std::complex<float>* data, const std::complex<float>* twiddles, std::size_t n, std::size_t half_m, bool inverse) noexcept;
  void (*fft_radix4_stage_cf32)(std::complex<float>* data, const std::complex<float>* tw1, const std::complex<float>* tw2, std::size_t n, std::size_t quarter_m, bool inverse) noexcept;
  void (*fft_radix8_stage_cf32)(std::complex<float>* data, const std::complex<float>* tw8, std::size_t n, std::size_t eighth_m, bool inverse) noexcept;
  void (*fft_stockham_stage_cf32)(const std::complex<float>* src, std::complex<float>* dst, const std::complex<float>* twiddles, std::size_t radix, std::size_t sub_len, std::size_t next_stride, bool inverse) noexcept;
  void (*viterbi_acs_i16)(
      const int16_t* prev_metrics,
      const int8_t* sym_lut16,
      const uint8_t* out_lo_u0,
      const uint8_t* out_hi_u0,
      const uint8_t* out_lo_u1,
      const uint8_t* out_hi_u1,
      int16_t* next_metrics,
      uint8_t* decisions,
      std::size_t half_states) noexcept;
  uint32_t (*crc32_ieee)(uint32_t state, const uint8_t* data, std::size_t len) noexcept;
  uint32_t (*crc32c)(uint32_t state, const uint8_t* data, std::size_t len) noexcept;
  void (*ldpc_qc_layer_f32)(float* post_rot, float* c2v_base, std::size_t deg, std::size_t z, float norm_factor, float offset_beta) noexcept;
  void (*turbo_lte_siso_f32)(
      const float* sys,
      const float* apriori,
      const float* par,
      const float* tail6,
      std::size_t k,
      float ext_scale,
      bool exact_log_map,
      float* alpha_scratch,
      float* ext_out,
      float* app_out) noexcept;
  void (*polar_f_minsum_f32)(const float* parent, float* child, std::size_t half, std::size_t count) noexcept;
  void (*polar_g_step_f32)(const float* parent, const uint8_t* left_psum, float* child, uint8_t* parent_psum, std::size_t half, std::size_t count) noexcept;
  void (*polar_node_metrics_f32)(const float* llr, std::size_t len, float* p0_out, float* p1_out) noexcept;
  uint32_t (*polar_hard_decide_f32)(const float* llr, uint8_t* psum, float* mag, std::size_t len) noexcept;
  void (*polar_psum_combine_u8)(const uint8_t* child, uint8_t* parent, std::size_t half, std::size_t count) noexcept;
  void (*polar_transform_u8)(uint8_t* bits, std::size_t n) noexcept;
  void (*fft_bitrev_radix4_cf32)(const std::complex<float>* in, std::complex<float>* out, const uint32_t* bitrev4, std::size_t n, bool inverse) noexcept;
  void (*fft_stockham_l1_cf32)(const std::complex<float>* src, std::complex<float>* dst, std::size_t radix, std::size_t next_stride, bool inverse) noexcept;
  void (*polar_batch_hard_u8)(const float* llr, uint8_t* psum, std::size_t count) noexcept;
  void (*polar_batch_llr_sum_f32)(const float* llr, std::size_t len, std::size_t batch, float* sums) noexcept;
  void (*polar_batch_spc_u8)(const float* llr, uint8_t* psum, std::size_t len, std::size_t batch, uint8_t* parity, uint32_t* argmin) noexcept;
  void (*polar_batch_transform_u8)(uint8_t* bits, std::size_t n, std::size_t batch) noexcept;
  void (*polar_batch_interleave_f32)(const float* src, std::size_t src_stride, float* dst, std::size_t n, std::size_t batch, std::size_t rows) noexcept;
  void (*turbo_lte_siso_batch_f32)(const float* sys, const float* apriori, const float* par, const float* tail6, std::size_t k, std::size_t batch, float ext_scale, bool exact_log_map, float* alpha_scratch, float* ext_out, float* app_out) noexcept;
  void (*turbo_lte_siso_batch_i16)(const int16_t* sys, const int16_t* apriori, const int16_t* par, const int16_t* tail6, std::size_t k, std::size_t batch, int16_t* alpha_scratch, int16_t* ext_out, int16_t* app_out, const sig::simd::turbo_window_bounds_t* bounds) noexcept;

  void (*adaptive_fir_eval_cf32)(const std::complex<float>* win, const std::complex<float>* weights, std::size_t n, std::complex<float>* y_out, float* energy_out) noexcept;
  void (*fir_block_cf32)(const std::complex<float>* in, const float* taps_dup, std::size_t n_taps, std::size_t count, std::size_t in_stride, std::size_t out_stride, std::complex<float>* out) noexcept;
  void (*fir_block_gather_cf32)(const std::complex<float>* const* windows, const float* bank_dup, std::size_t n_taps, std::size_t count, std::size_t arm_stride, std::complex<float>* out) noexcept;
  void (*fir_block_f32)(const float* in, const float* taps, std::size_t n_taps, std::size_t count, std::size_t in_stride, std::size_t out_stride, float* out) noexcept;

  void (*resamp_arb_block_cf32)(const std::complex<float>* in, const float* bank_rev, const float* diff_rev, const uint32_t* pos, const uint32_t* arm, const float* frac, std::size_t count, std::size_t taps, bool interpolated, std::complex<float>* out) noexcept;

  // Whether this target's radix-8 stage beats the radix-4 plus radix-2 pair it
  // would replace. Measured, not assumed, and it does not go the same way
  // everywhere: folding three factors of two into one pass saves a sweep of the
  // array but needs eight live complex values and seven twiddle rows, which a
  // vector target absorbs and a scalar one does not.
  //
  //   N              32     128     512    2048
  //   scalar       0.82x   0.85x   0.89x   0.91x   -> radix-2 tail kept
  //   sse41        1.13x   1.04x   1.02x   1.01x
  //   avx2         1.33x   1.12x   1.07x   1.04x
  //
  // Both stage chains are correct and produce identical results, so this only
  // selects the faster one and may differ per target or change at runtime with
  // the active arch. neon64 has no vectorized radix-8 yet and so keeps its
  // vectorized radix-2 tail rather than falling back to the scalar butterfly,
  // which would be a regression; writing that kernel is what flipping its flag
  // waits on.
  bool fft_radix8_preferred;
};

auto get_scalar_table() noexcept -> const target_table_t&;

#if defined(SIG_HAVE_SSE41)
auto get_sse41_table() noexcept -> const target_table_t&;
#endif

#if defined(SIG_HAVE_AVX2)
auto get_avx2_table() noexcept -> const target_table_t&;
#endif

#if defined(SIG_HAVE_AVX512)
auto get_avx512_table() noexcept -> const target_table_t&;
#endif

#if defined(SIG_HAVE_NEON64)
auto get_neon64_table() noexcept -> const target_table_t&;
#endif

// Shared scalar reference primitives: used directly by target_scalar.cpp (the
// differential oracle) and for non-multiple-of-vector-width tail elements.
namespace scalar
{

SIG_ALWAYS_INLINE auto complex_mul_tail(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::complex<float>* out,
    std::size_t start,
    std::size_t n) noexcept -> void
{
  for (std::size_t k = start; k < n; ++k)
  {
    const float ar = a[k].real();
    const float ai = a[k].imag();
    const float br = b[k].real();
    const float bi = b[k].imag();
    out[k] = {ar * br - ai * bi, ar * bi + ai * br};
  }
}

SIG_ALWAYS_INLINE auto complex_conj_mul_tail(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::complex<float>* out,
    std::size_t start,
    std::size_t n) noexcept -> void
{
  for (std::size_t k = start; k < n; ++k)
  {
    const float ar = a[k].real();
    const float ai = a[k].imag();
    const float br = b[k].real();
    const float bi = b[k].imag();
    out[k] = {ar * br + ai * bi, ai * br - ar * bi};
  }
}

SIG_ALWAYS_INLINE auto nco_mix_tail(
    const std::complex<float>* in_nullable,
    std::complex<float>* out,
    std::size_t start,
    std::size_t n,
    uint64_t& phase,
    uint64_t phase_inc,
    float sign) noexcept -> void
{
  constexpr float PHASE_SCALE = PI<float> / 2147483648.0f;
  for (std::size_t k = start; k < n; ++k)
  {
    const auto top = static_cast<int32_t>(static_cast<uint32_t>(phase >> 32));
    phase += phase_inc;
    const auto sc = fast_sincos(static_cast<float>(top) * PHASE_SCALE);
    const float c = sc.cos;
    const float s = sc.sin * sign;
    if (in_nullable == nullptr)
    {
      out[k] = {c, s};
    }
    else
    {
      const float xr = in_nullable[k].real();
      const float xi = in_nullable[k].imag();
      out[k] = {xr * c - xi * s, xr * s + xi * c};
    }
  }
}

SIG_ALWAYS_INLINE auto fft_radix4_first_scalar(
    std::complex<float>* data,
    std::size_t n,
    bool inverse) noexcept -> void
{
  const float sgn = inverse ? 1.0f : -1.0f;
  for (std::size_t base = 0; base + 4 <= n; base += 4)
  {
    const auto x0 = data[base + 0];
    const auto x1 = data[base + 1];
    const auto x2 = data[base + 2];
    const auto x3 = data[base + 3];

    const auto a0 = x0 + x1;
    const auto a1 = x0 - x1;
    const auto a2 = x2 + x3;
    const auto a3 = x2 - x3;
    // t3 = a3 * exp(sgn * j * pi/2): (-j)*a3 = {im, -re}; (+j)*a3 = {-im, +re}.
    const std::complex<float> t3{-sgn * a3.imag(), sgn * a3.real()};

    data[base + 0] = a0 + a2;
    data[base + 1] = a1 + t3;
    data[base + 2] = a0 - a2;
    data[base + 3] = a1 - t3;
  }
}

SIG_ALWAYS_INLINE auto fft_radix2_group_tail(
    std::complex<float>* u_ptr,
    std::complex<float>* v_ptr,
    const std::complex<float>* tw_ptr,
    std::size_t start,
    std::size_t half_m,
    bool inverse) noexcept -> void
{
  if (!inverse)
  {
    for (std::size_t j = start; j < half_m; ++j)
    {
      const auto u = u_ptr[j];
      const auto v = v_ptr[j];
      const auto w = tw_ptr[j];
      const std::complex<float> t{v.real() * w.real() - v.imag() * w.imag(),
                                  v.real() * w.imag() + v.imag() * w.real()};
      u_ptr[j] = u + t;
      v_ptr[j] = u - t;
    }
  }
  else
  {
    for (std::size_t j = start; j < half_m; ++j)
    {
      const auto u = u_ptr[j];
      const auto v = v_ptr[j];
      const auto w = tw_ptr[j];
      const std::complex<float> t{v.real() * w.real() + v.imag() * w.imag(),
                                  v.imag() * w.real() - v.real() * w.imag()};
      u_ptr[j] = u + t;
      v_ptr[j] = u - t;
    }
  }
}

SIG_ALWAYS_INLINE constexpr auto sat_add_i16(int16_t a, int16_t b) noexcept -> int16_t
{
  const int32_t s = static_cast<int32_t>(a) + static_cast<int32_t>(b);
  if (s > 32767)
  {
    return 32767;
  }
  if (s < -32768)
  {
    return -32768;
  }
  return static_cast<int16_t>(s);
}

SIG_ALWAYS_INLINE auto viterbi_acs_tail(
    const int16_t* prev_metrics,
    const int8_t* sym_lut16,
    const uint8_t* out_lo_u0,
    const uint8_t* out_hi_u0,
    const uint8_t* out_lo_u1,
    const uint8_t* out_hi_u1,
    int16_t* next_metrics,
    uint8_t* decisions,
    std::size_t start_j,
    std::size_t half_states) noexcept -> void
{
  for (std::size_t j = start_j; j < half_states; ++j)
  {
    const int16_t m_lo = prev_metrics[j];
    const int16_t m_hi = prev_metrics[j + half_states];

    const int16_t c0_lo = sat_add_i16(m_lo, static_cast<int16_t>(sym_lut16[out_lo_u0[j] & 0x0FU]));
    const int16_t c0_hi = sat_add_i16(m_hi, static_cast<int16_t>(sym_lut16[out_hi_u0[j] & 0x0FU]));
    const bool pick0_hi = (c0_hi > c0_lo);
    next_metrics[2 * j] = pick0_hi ? c0_hi : c0_lo;
    decisions[2 * j] = pick0_hi ? uint8_t{1} : uint8_t{0};

    const int16_t c1_lo = sat_add_i16(m_lo, static_cast<int16_t>(sym_lut16[out_lo_u1[j] & 0x0FU]));
    const int16_t c1_hi = sat_add_i16(m_hi, static_cast<int16_t>(sym_lut16[out_hi_u1[j] & 0x0FU]));
    const bool pick1_hi = (c1_hi > c1_lo);
    next_metrics[2 * j + 1] = pick1_hi ? c1_hi : c1_lo;
    decisions[2 * j + 1] = pick1_hi ? uint8_t{1} : uint8_t{0};
  }
}

template <uint32_t RefPoly>
consteval auto make_crc32_ref_table() noexcept -> std::array<uint32_t, 256>
{
  std::array<uint32_t, 256> tbl{};
  for (uint32_t i = 0; i < 256; ++i)
  {
    uint32_t c = i;
    for (int b = 0; b < 8; ++b)
    {
      c = (c & 1U) != 0U ? ((c >> 1) ^ RefPoly) : (c >> 1);
    }
    tbl[i] = c;
  }
  return tbl;
}

template <uint32_t RefPoly>
SIG_ALWAYS_INLINE auto crc32_ref_scalar(uint32_t state, const uint8_t* data, std::size_t len) noexcept -> uint32_t
{
  static constexpr auto TABLE = make_crc32_ref_table<RefPoly>();
  uint32_t c = state;
  for (std::size_t i = 0; i < len; ++i)
  {
    c = (c >> 8) ^ TABLE[(c ^ data[i]) & 0xFFU];
  }
  return c;
}

SIG_ALWAYS_INLINE auto tw_mul_cf32(std::complex<float> v, std::complex<float> w, bool inverse) noexcept -> std::complex<float>
{
  if (!inverse)
  {
    return {v.real() * w.real() - v.imag() * w.imag(), v.real() * w.imag() + v.imag() * w.real()};
  }
  return {v.real() * w.real() + v.imag() * w.imag(), v.imag() * w.real() - v.real() * w.imag()};
}

SIG_ALWAYS_INLINE auto fft_radix4_group_tail(
    std::complex<float>* base_ptr,
    const std::complex<float>* tw1,
    const std::complex<float>* tw2,
    std::size_t start,
    std::size_t quarter_m,
    bool inverse) noexcept -> void
{
  auto* p0 = base_ptr;
  auto* p1 = base_ptr + quarter_m;
  auto* p2 = base_ptr + 2 * quarter_m;
  auto* p3 = base_ptr + 3 * quarter_m;
  const auto* tw2_b = tw2 + quarter_m;

  for (std::size_t j = start; j < quarter_m; ++j)
  {
    const auto x0 = p0[j];
    const auto x1 = p1[j];
    const auto x2 = p2[j];
    const auto x3 = p3[j];
    const auto w1 = tw1[j];

    const auto t0 = tw_mul_cf32(x1, w1, inverse);
    const auto t1 = tw_mul_cf32(x3, w1, inverse);

    const auto u0 = x0 + t0;
    const auto u1 = x0 - t0;
    const auto u2 = x2 + t1;
    const auto u3 = x2 - t1;

    const auto t2 = tw_mul_cf32(u2, tw2[j], inverse);
    const auto t3 = tw_mul_cf32(u3, tw2_b[j], inverse);

    p0[j] = u0 + t2;
    p2[j] = u0 - t2;
    p1[j] = u1 + t3;
    p3[j] = u1 - t3;
  }
}

// Radix-8 stage butterfly: three fused radix-2 levels.
//
// This exists to remove a memory pass, not to save arithmetic. A length whose
// log2 is odd used to finish with a radix-2 stage -- a full sweep of the array
// that buys only a factor of two, which is why N = 512 cost 3.1x N = 256 for
// twice the work. Folding that factor of two into the preceding radix-4 makes
// one radix-8 pass where there were two.
//
// The structure follows `fft_radix4_group_tail`, which is itself two radix-2
// levels fused: the data is in bit-reversed order, so the legs are not a
// natural-order 8-point DFT and cannot be treated as one. Levels combine legs
// at distance 1, then 2, then 4, with exactly the twiddles three successive
// `fft_radix2_stage` calls at half_m = L, 2L and 4L would use -- which is what
// makes this a fusion of known-correct steps rather than a new derivation.
//
// `tw8` holds seven contiguous rows of `eighth_m` entries, with w =
// exp(-2*pi*i/(8 * eighth_m)) and L = eighth_m:
//
//   row 0: w^(4j)       level 1, every pair
//   row 1: w^(2j)       level 2, legs 0-2 and 4-6
//   row 2: w^(2L + 2j)  level 2, legs 1-3 and 5-7
//   row 3: w^j          level 3, legs 0-4
//   row 4: w^(L + j)    level 3, legs 1-5
//   row 5: w^(2L + j)   level 3, legs 2-6
//   row 6: w^(3L + j)   level 3, legs 3-7
SIG_ALWAYS_INLINE auto fft_radix8_group_tail(
    std::complex<float>* base_ptr,
    const std::complex<float>* tw8,
    std::size_t start,
    std::size_t eighth_m,
    bool inverse) noexcept -> void
{
  const std::size_t l = eighth_m;
  const auto* w_l1 = tw8;
  const auto* w_l2a = tw8 + l;
  const auto* w_l2b = tw8 + 2 * l;
  const auto* w_l3a = tw8 + 3 * l;
  const auto* w_l3b = tw8 + 4 * l;
  const auto* w_l3c = tw8 + 5 * l;
  const auto* w_l3d = tw8 + 6 * l;

  for (std::size_t j = start; j < l; ++j)
  {
    const auto x0 = base_ptr[j];
    const auto x1 = base_ptr[l + j];
    const auto x2 = base_ptr[2 * l + j];
    const auto x3 = base_ptr[3 * l + j];
    const auto x4 = base_ptr[4 * l + j];
    const auto x5 = base_ptr[5 * l + j];
    const auto x6 = base_ptr[6 * l + j];
    const auto x7 = base_ptr[7 * l + j];

    // Level 1: distance 1, one twiddle row shared by all four pairs.
    const auto t1 = w_l1[j];
    const auto p1 = tw_mul_cf32(x1, t1, inverse);
    const auto p3 = tw_mul_cf32(x3, t1, inverse);
    const auto p5 = tw_mul_cf32(x5, t1, inverse);
    const auto p7 = tw_mul_cf32(x7, t1, inverse);
    const auto a0 = x0 + p1;
    const auto a1 = x0 - p1;
    const auto a2 = x2 + p3;
    const auto a3 = x2 - p3;
    const auto a4 = x4 + p5;
    const auto a5 = x4 - p5;
    const auto a6 = x6 + p7;
    const auto a7 = x6 - p7;

    // Level 2: distance 2.
    const auto t2a = w_l2a[j];
    const auto t2b = w_l2b[j];
    const auto q2 = tw_mul_cf32(a2, t2a, inverse);
    const auto q3 = tw_mul_cf32(a3, t2b, inverse);
    const auto q6 = tw_mul_cf32(a6, t2a, inverse);
    const auto q7 = tw_mul_cf32(a7, t2b, inverse);
    const auto b0 = a0 + q2;
    const auto b2 = a0 - q2;
    const auto b1 = a1 + q3;
    const auto b3 = a1 - q3;
    const auto b4 = a4 + q6;
    const auto b6 = a4 - q6;
    const auto b5 = a5 + q7;
    const auto b7 = a5 - q7;

    // Level 3: distance 4.
    const auto r4 = tw_mul_cf32(b4, w_l3a[j], inverse);
    const auto r5 = tw_mul_cf32(b5, w_l3b[j], inverse);
    const auto r6 = tw_mul_cf32(b6, w_l3c[j], inverse);
    const auto r7 = tw_mul_cf32(b7, w_l3d[j], inverse);

    base_ptr[j] = b0 + r4;
    base_ptr[l + j] = b1 + r5;
    base_ptr[2 * l + j] = b2 + r6;
    base_ptr[3 * l + j] = b3 + r7;
    base_ptr[4 * l + j] = b0 - r4;
    base_ptr[5 * l + j] = b1 - r5;
    base_ptr[6 * l + j] = b2 - r6;
    base_ptr[7 * l + j] = b3 - r7;
  }
}

// Cos/sin of 2*pi*m/P for m = 1 .. (P-1)/2, the only trig an odd-radix
// butterfly needs. Hard-coded rather than computed so the kernels stay free of
// runtime trig (and of <cmath> in a freestanding build).
template <std::size_t P>
struct odd_radix_consts_t;

template <>
struct odd_radix_consts_t<7>
{
  static constexpr std::array<float, 3> COS{
      0.62348980185873359439f, -0.22252093395631433737f, -0.90096886790241903498f};
  static constexpr std::array<float, 3> SIN{
      0.78183148246802980363f, 0.97492791218182361934f, 0.43388373911755823142f};
};

template <>
struct odd_radix_consts_t<11>
{
  static constexpr std::array<float, 5> COS{
      0.84125353283118120551f, 0.41541501300188643508f, -0.14231483827328500480f,
      -0.65486073394528498959f, -0.95949297361449736865f};
  static constexpr std::array<float, 5> SIN{
      0.54064081745559755543f, 0.90963199535451833011f, 0.98982144188093279524f,
      0.75574957435425826890f, 0.28173255684142967104f};
};

template <>
struct odd_radix_consts_t<13>
{
  static constexpr std::array<float, 6> COS{
      0.88545602565320991051f, 0.56806474673115592289f, 0.12053668025532300601f,
      -0.35460488704253545489f, -0.74851074817110119231f, -0.97094181742605201180f};
  static constexpr std::array<float, 6> SIN{
      0.46472317204376850652f, 0.82298386589365635224f, 0.99270887409805397272f,
      0.93501624268541483342f, 0.66312265824079519305f, 0.23931566428755768339f};
};

// Symmetric butterfly for an odd radix P, with no Rader/Winograd restructuring.
//
// X_u = sum_j z_j W^{j u}, W = exp(sgn * 2i*pi / P). Pairing j against P - j
// collapses the P^2 complex products into (P-1)/2 sums and differences scaled
// by reals:
//
//   s_j = z_j + z_{P-j},   d_j = z_j - z_{P-j}
//   X_0     = z_0 + sum_j s_j
//   X_u     = (z_0 + sum_j cos(2*pi*j*u/P) s_j) + sgn*i*(sum_j sin(2*pi*j*u/P) d_j)
//   X_{P-u} = the same with the second term negated
//
// Index (j*u) mod P reflects into [1, (P-1)/2] through cos(2*pi - x) = cos(x)
// and sin(2*pi - x) = -sin(x). With P a template parameter every loop bound and
// table index here is a constant, so the whole butterfly unrolls to straight
// line code.
template <std::size_t P>
SIG_ALWAYS_INLINE auto odd_radix_butterfly(
    const std::array<std::complex<float>, P>& z,
    std::complex<float>* out,
    std::size_t out_stride,
    float sgn) noexcept -> void
{
  constexpr std::size_t H = (P - 1) / 2;
  using consts_t = odd_radix_consts_t<P>;

  std::array<std::complex<float>, H + 1> s{};
  std::array<std::complex<float>, H + 1> d{};
  std::complex<float> total = z[0];
  for (std::size_t j = 1; j <= H; ++j)
  {
    s[j] = z[j] + z[P - j];
    d[j] = z[j] - z[P - j];
    total += s[j];
  }
  out[0] = total;

  for (std::size_t u = 1; u <= H; ++u)
  {
    std::complex<float> r = z[0];
    std::complex<float> q_raw{0.0f, 0.0f};
    for (std::size_t j = 1; j <= H; ++j)
    {
      const std::size_t m = (j * u) % P;
      const bool lower = (2 * m) < P;
      const std::size_t idx = (lower ? m : P - m) - 1;
      r += consts_t::COS[idx] * s[j];
      q_raw += (lower ? consts_t::SIN[idx] : -consts_t::SIN[idx]) * d[j];
    }
    const std::complex<float> q{-sgn * q_raw.imag(), sgn * q_raw.real()};
    out[u * out_stride] = r + q;
    out[(P - u) * out_stride] = r - q;
  }
}

// Scalar odd-radix Stockham stage over one group `q`, from element `start_k`.
//
// Deliberately *not* inlined. `fft_stockham_tail` is force-inlined into every
// per-ISA stage kernel, and a fully unrolled P x P butterfly for each of P = 7,
// 11 and 13 more than doubled the size of that kernel (1850 -> 4053
// instructions on AVX2), which cost 2-6x on the radix-2/3/4/5 sizes that never
// reach this code: N = 1536 went from 3.6 to 22.4 us. Out of line, those sizes
// are unaffected.
template <std::size_t P>
SIG_NOINLINE auto fft_stockham_odd_tail(
    const std::complex<float>* src,
    std::complex<float>* dst,
    const std::complex<float>* twiddles,
    std::size_t l,
    std::size_t m_next,
    std::size_t start_k,
    std::size_t q,
    bool inverse) noexcept -> void
{
  const float sgn = inverse ? 1.0f : -1.0f;
  const auto* s0 = src + q * l;
  auto* d0 = dst + q * P * l;
  for (std::size_t k = start_k; k < l; ++k)
  {
    std::array<std::complex<float>, P> z{};
    z[0] = s0[k];
    for (std::size_t j = 1; j < P; ++j)
    {
      z[j] = tw_mul_cf32(src[(q + j * m_next) * l + k], twiddles[(j - 1) * l + k], inverse);
    }
    odd_radix_butterfly<P>(z, d0 + k, l, sgn);
  }
}

SIG_ALWAYS_INLINE auto fft_stockham_tail(
    const std::complex<float>* src,
    std::complex<float>* dst,
    const std::complex<float>* twiddles,
    std::size_t radix,
    std::size_t l,
    std::size_t m_next,
    std::size_t start_k,
    std::size_t q,
    bool inverse) noexcept -> void
{
  const float sgn = inverse ? 1.0f : -1.0f;
  const std::size_t rl = radix * l;
  constexpr float SIN_120 = 0.86602540378443864676f;
  constexpr float C5_1 = 0.30901699437494742410f;
  constexpr float C5_2 = -0.80901699437494742410f;
  constexpr float S5_1 = 0.95105651629515357212f;
  constexpr float S5_2 = 0.58778525229247312917f;

  if (radix == 2)
  {
    const auto* s0 = src + q * l;
    const auto* s1 = src + (q + m_next) * l;
    const auto* tw1 = twiddles;
    auto* d0 = dst + q * rl;
    auto* d1 = d0 + l;
    for (std::size_t k = start_k; k < l; ++k)
    {
      const auto z0 = s0[k];
      const auto z1 = tw_mul_cf32(s1[k], tw1[k], inverse);
      d0[k] = z0 + z1;
      d1[k] = z0 - z1;
    }
  }
  else if (radix == 3)
  {
    const auto* s0 = src + q * l;
    const auto* s1 = src + (q + m_next) * l;
    const auto* s2 = src + (q + 2 * m_next) * l;
    const auto* tw1 = twiddles;
    const auto* tw2 = twiddles + l;
    auto* d0 = dst + q * rl;
    auto* d1 = d0 + l;
    auto* d2 = d0 + 2 * l;
    for (std::size_t k = start_k; k < l; ++k)
    {
      const auto z0 = s0[k];
      const auto z1 = tw_mul_cf32(s1[k], tw1[k], inverse);
      const auto z2 = tw_mul_cf32(s2[k], tw2[k], inverse);
      const auto sum12 = z1 + z2;
      const auto dif12 = z1 - z2;
      const auto center = z0 - 0.5f * sum12;
      const std::complex<float> rot{-sgn * SIN_120 * dif12.imag(), sgn * SIN_120 * dif12.real()};
      d0[k] = z0 + sum12;
      d1[k] = center + rot;
      d2[k] = center - rot;
    }
  }
  else if (radix == 4)
  {
    const auto* s0 = src + q * l;
    const auto* s1 = src + (q + m_next) * l;
    const auto* s2 = src + (q + 2 * m_next) * l;
    const auto* s3 = src + (q + 3 * m_next) * l;
    const auto* tw1 = twiddles;
    const auto* tw2 = twiddles + l;
    const auto* tw3 = twiddles + 2 * l;
    auto* d0 = dst + q * rl;
    auto* d1 = d0 + l;
    auto* d2 = d0 + 2 * l;
    auto* d3 = d0 + 3 * l;
    for (std::size_t k = start_k; k < l; ++k)
    {
      const auto z0 = s0[k];
      const auto z1 = tw_mul_cf32(s1[k], tw1[k], inverse);
      const auto z2 = tw_mul_cf32(s2[k], tw2[k], inverse);
      const auto z3 = tw_mul_cf32(s3[k], tw3[k], inverse);
      const auto a0 = z0 + z2;
      const auto a1 = z0 - z2;
      const auto a2 = z1 + z3;
      const auto d13 = z1 - z3;
      const std::complex<float> t3{-sgn * d13.imag(), sgn * d13.real()};
      d0[k] = a0 + a2;
      d1[k] = a1 + t3;
      d2[k] = a0 - a2;
      d3[k] = a1 - t3;
    }
  }
  else if (radix == 5)
  {
    const auto* s0 = src + q * l;
    const auto* s1 = src + (q + m_next) * l;
    const auto* s2 = src + (q + 2 * m_next) * l;
    const auto* s3 = src + (q + 3 * m_next) * l;
    const auto* s4 = src + (q + 4 * m_next) * l;
    const auto* tw1 = twiddles;
    const auto* tw2 = twiddles + l;
    const auto* tw3 = twiddles + 2 * l;
    const auto* tw4 = twiddles + 3 * l;
    auto* d0 = dst + q * rl;
    auto* d1 = d0 + l;
    auto* d2 = d0 + 2 * l;
    auto* d3 = d0 + 3 * l;
    auto* d4 = d0 + 4 * l;
    for (std::size_t k = start_k; k < l; ++k)
    {
      const auto z0 = s0[k];
      const auto z1 = tw_mul_cf32(s1[k], tw1[k], inverse);
      const auto z2 = tw_mul_cf32(s2[k], tw2[k], inverse);
      const auto z3 = tw_mul_cf32(s3[k], tw3[k], inverse);
      const auto z4 = tw_mul_cf32(s4[k], tw4[k], inverse);
      const auto s14 = z1 + z4;
      const auto s23 = z2 + z3;
      const auto d14 = z1 - z4;
      const auto d23 = z2 - z3;
      const auto r1 = z0 + C5_1 * s14 + C5_2 * s23;
      const auto r2 = z0 + C5_2 * s14 + C5_1 * s23;
      const auto q1_raw = S5_1 * d14 + S5_2 * d23;
      const auto q2_raw = S5_2 * d14 - S5_1 * d23;
      const std::complex<float> q1{-sgn * q1_raw.imag(), sgn * q1_raw.real()};
      const std::complex<float> q2{-sgn * q2_raw.imag(), sgn * q2_raw.real()};
      d0[k] = z0 + s14 + s23;
      d1[k] = r1 + q1;
      d2[k] = r2 + q2;
      d3[k] = r2 - q2;
      d4[k] = r1 - q1;
    }
  }
  else if (radix == 7)
  {
    fft_stockham_odd_tail<7>(src, dst, twiddles, l, m_next, start_k, q, inverse);
  }
  else if (radix == 11)
  {
    fft_stockham_odd_tail<11>(src, dst, twiddles, l, m_next, start_k, q, inverse);
  }
  else if (radix == 13)
  {
    fft_stockham_odd_tail<13>(src, dst, twiddles, l, m_next, start_k, q, inverse);
  }
  // No trailing `else`: the planner only emits the radices above, and leaving an
  // unknown radix to produce nothing fails visibly rather than computing a
  // different transform than the plan intends.
}

SIG_ALWAYS_INLINE auto ldpc_qc_layer_tail(
    float* post_rot,
    float* c2v_base,
    std::size_t deg,
    std::size_t z,
    std::size_t start_k,
    float norm_factor,
    float offset_beta) noexcept -> void
{
  for (std::size_t k = start_k; k < z; ++k)
  {
    float min1 = 1.0e9f;
    float min2 = 1.0e9f;
    std::size_t min1_idx = 0;
    uint32_t neg_mask = 0U;
    uint32_t row_parity = 0U;

    for (std::size_t j = 0; j < deg; ++j)
    {
      const std::size_t idx = j * z + k;
      const float q = post_rot[idx] - c2v_base[idx];
      post_rot[idx] = q;
      const uint32_t is_neg = (q < 0.0f) ? 1U : 0U;
      neg_mask |= (is_neg << j);
      row_parity ^= is_neg;
      const float mag = std::fabs(q);
      if (mag < min1)
      {
        min2 = min1;
        min1 = mag;
        min1_idx = j;
      }
      else if (mag < min2)
      {
        min2 = mag;
      }
    }

    for (std::size_t j = 0; j < deg; ++j)
    {
      const std::size_t idx = j * z + k;
      const float mag = (j == min1_idx) ? min2 : min1;
      const float scaled = std::clamp(norm_factor * mag - offset_beta, 0.0f, 32.0f);
      const uint32_t ext_neg = row_parity ^ ((neg_mask >> j) & 1U);
      const float r_new = (ext_neg != 0U) ? -scaled : scaled;
      c2v_base[idx] = r_new;
      post_rot[idx] = std::clamp(post_rot[idx] + r_new, -64.0f, 64.0f);
    }
  }
}

SIG_ALWAYS_INLINE auto turbo_max_star_scalar(float a, float b, bool exact) noexcept -> float
{
  const float hi = a > b ? a : b;
  if (!exact)
  {
    return hi;
  }
  const float diff = a > b ? (a - b) : (b - a);
  if (diff > 15.0f)
  {
    return hi;
  }
  return hi + std::log1pf(std::exp(-diff));
}

SIG_ALWAYS_INLINE auto turbo_lte_siso_scalar(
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
  static constexpr std::array<std::array<uint8_t, 2>, 8> NEXT_ST = {{
      {0, 4},
      {4, 0},
      {5, 1},
      {1, 5},
      {2, 6},
      {6, 2},
      {7, 3},
      {3, 7},
  }};
  static constexpr std::array<uint8_t, 8> PAR_SIGN = {{0, 0, 1, 1, 1, 1, 0, 0}};
  constexpr float NEG_INF = -1.0e9f;

  alpha_scratch[0] = 0.0f;
  for (std::size_t s = 1; s < 8; ++s)
  {
    alpha_scratch[s] = NEG_INF;
  }

  for (std::size_t i = 0; i < k; ++i)
  {
    const float* cur_a = alpha_scratch + i * 8;
    float* nxt_a = alpha_scratch + (i + 1) * 8;
    for (std::size_t s = 0; s < 8; ++s)
    {
      nxt_a[s] = NEG_INF;
    }

    const float hs = 0.5f * (sys[i] + apriori[i]);
    const float hp = 0.5f * par[i];

    for (std::size_t s = 0; s < 8; ++s)
    {
      const float as = cur_a[s];
      const float g0 = hs + (PAR_SIGN[s] == 0U ? hp : -hp);
      const float g1 = -g0;
      const uint8_t ns0 = NEXT_ST[s][0];
      const uint8_t ns1 = NEXT_ST[s][1];
      nxt_a[ns0] = turbo_max_star_scalar(nxt_a[ns0], as + g0, exact_log_map);
      nxt_a[ns1] = turbo_max_star_scalar(nxt_a[ns1], as + g1, exact_log_map);
    }

    const float norm = nxt_a[0];
    for (std::size_t s = 0; s < 8; ++s)
    {
      nxt_a[s] -= norm;
    }
  }

  std::array<float, 8> beta{};
  std::array<float, 8> nxt_beta{};
  beta[0] = 0.0f;
  for (std::size_t s = 1; s < 8; ++s)
  {
    beta[s] = NEG_INF;
  }

  for (int t = 2; t >= 0; --t)
  {
    const float hs = 0.5f * tail6[2 * t];
    const float hp = 0.5f * tail6[2 * t + 1];
    for (std::size_t s = 0; s < 8; ++s)
    {
      const float g0 = hs + (PAR_SIGN[s] == 0U ? hp : -hp);
      const float g1 = -g0;
      nxt_beta[s] = turbo_max_star_scalar(
          beta[NEXT_ST[s][0]] + g0,
          beta[NEXT_ST[s][1]] + g1,
          exact_log_map);
    }
    const float norm = nxt_beta[0];
    for (std::size_t s = 0; s < 8; ++s)
    {
      beta[s] = nxt_beta[s] - norm;
    }
  }

  for (std::size_t ii = k; ii > 0; --ii)
  {
    const std::size_t i = ii - 1;
    const float* cur_a = alpha_scratch + i * 8;
    const float l_in = sys[i] + apriori[i];
    const float hs = 0.5f * l_in;
    const float hp = 0.5f * par[i];

    float m0 = NEG_INF;
    float m1 = NEG_INF;

    for (std::size_t s = 0; s < 8; ++s)
    {
      const float as = cur_a[s];
      const float gp = (PAR_SIGN[s] == 0U) ? hp : -hp;
      const float g0 = hs + gp;
      const float g1 = -g0;
      const float b0 = beta[NEXT_ST[s][0]] + g0;
      const float b1 = beta[NEXT_ST[s][1]] + g1;

      m0 = turbo_max_star_scalar(m0, as + b0, exact_log_map);
      m1 = turbo_max_star_scalar(m1, as + b1, exact_log_map);
      nxt_beta[s] = turbo_max_star_scalar(b0, b1, exact_log_map);
    }

    const float app = m0 - m1;
    app_out[i] = app;
    ext_out[i] = std::clamp((app - l_in) * ext_scale, -24.0f, 24.0f);

    const float norm = nxt_beta[0];
    for (std::size_t s = 0; s < 8; ++s)
    {
      beta[s] = nxt_beta[s] - norm;
    }
  }
}

} // namespace scalar

} // namespace sig::simd::detail
