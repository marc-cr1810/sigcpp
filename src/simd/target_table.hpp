// SPDX-License-Identifier: MIT
#pragma once

#include "sig/fft/fft_dit.hpp"
#include "sig/fft/fft_small.hpp"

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
#include "simd/xcorr_kernels.hpp"
#include "simd/rfft_kernels.hpp"
#include "simd/fourstep_kernels.hpp"
#include "simd/fm_kernels.hpp"
#include "simd/resamp_kernels.hpp"

namespace sig::simd::detail
{

// Whole-buffer kernel table. The indirect call is paid once per span invocation
// rather than per sample, keeping inner vector loops free of dispatch overhead.
// Each target fills this in with designated initializers (`.name = value`),
// so an entry can neither land in the wrong slot nor be left out without
// -Wmissing-field-initializers saying so; new kernels go at the end.
// The codelet lengths a two-pass transform (fft_twopass_simd.hpp) has on every
// target: 4 to 19, and 23. Not 2 or 3, narrower than the widest vector; not
// the composites from 20 to 32, which measured no faster than the
// decimation-in-time and Stockham paths on average (0.8-1.1x, against 1.1-2x
// for the lengths kept) while each took 8-15 KB of code per target, precision
// and direction; and not 29 or 31, whose codelets took 37-42 KB each.
[[nodiscard]] constexpr auto twopass_codelet(std::size_t m) noexcept -> bool
{
  return (m >= 4 && m <= 19) || m == 23;
}
inline constexpr std::size_t TWOPASS_MAX_M = 23;

// The column pass of the long transforms (fft_colpass_simd.hpp) builds its
// twiddles per group of this many columns; n2 must be at least this.
inline constexpr std::size_t COLPASS_G = 8;

// Whether the NEON target runs its double-precision Stockham stages with real
// and imaginary parts in separate registers rather than interleaved. Chosen
// in dispatch.cpp (the f64 mode); one relaxed load.
[[nodiscard]] auto fft_neon_f64_planar_stockham() noexcept -> bool;

// Splits the vector targets also have with both lengths fixed at compile time.
// The first eleven are those of 64, 72, 80, 96, 120, 128, 144, 160, 192, 240
// and 256 points: with every stride a constant, the passes ran 4-16% faster on
// AVX2 than with the strides known only at run time, whose address arithmetic
// was a quarter of the instructions; that took them from 0.84-0.96x of FFTW to
// 0.9-1.18x. The last six, for 320, 384, 400, 512, 640 and 768 points, use
// codelets of 20, 32 and 64 points that no other split has: two passes over
// the data where the decimation-in-time path makes three or four, measured
// 4-28% faster in double (384: 0.55 to 0.40 us) and up to 12% in float. Each
// split costs 5-20 KB per target, precision and direction, so only these;
// fft_twopass_split() picks them over any other split of the same length.
// 1024 points is 16 x 64, added for x86: in float 1.12x faster than
// decimation in time on AVX2 and 1.11x on SSE4.1, which took it from 0.95x
// of FFTW (MEASURE) to 1.01-1.04x; in double 1.10x and 1.19x. 32 x 32 was 2%
// slower than decimation in time on AVX2 and 64 x 16 1.5% slower. On a
// Cortex-A53 16 x 64 lost (float 6%, double 31%), so NEON skips it
// (dispatch.cpp). 512 points is 16 x 32, not 8 x 64: on a Cortex-A53 the 64-point codelet
// spills, and 8 x 64 ran 8% behind the decimation-in-time path (6.9 us)
// where 16 x 32 takes 5.6; on SSE4.1 16 x 32 is 7% faster in float, and on
// AVX2 level in float and 2% behind in double. 240 points is 12 x 20, not
// 15 x 16: 12% faster on the A53 (2.73 to 2.40 us), 3-4% on SSE4.1 and AVX2
// in float and 10% in double. 1280 points is 20 x 64, against decimation in
// time: on AVX2 1.05x faster in float and 1.33x in double, on SSE4.1 1.17x and
// 1.14x (sigcpp-tune-headroom); on a Cortex-A53 it lost, so NEON skips it.
// 2048 = 32 x 64 was tried and lost to decimation in time on AVX2 and SSE4.1
// (by 4-14%), so it is not here.
inline constexpr std::array<std::array<std::size_t, 2>, 19> TWOPASS_FIXED = {{
    {8, 8},
    {8, 9},
    {8, 10},
    {8, 12},
    {10, 12},
    {8, 16},
    {12, 12},
    {10, 16},
    {12, 16},
    {12, 20},
    {16, 16},
    {16, 20},
    {12, 32},
    {20, 20},
    {20, 32},
    {12, 64},
    {16, 32},
    {16, 64},
    {20, 64},
}};

// The longest codelet any split has: the fixed ones go past TWOPASS_MAX_M.
inline constexpr std::size_t TWOPASS_FIXED_MAX_M = 64;

// Direct DFTs (fft_direct_simd.hpp) take lengths up to this, with their
// tables' rows padded to a multiple of DIRECT_PAD values: two vectors of the
// widest target's floats.
inline constexpr std::size_t DIRECT_MAX_N = 100;
inline constexpr std::size_t DIRECT_PAD = 16;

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
  void (*fft_stockham_stage_cf32)(const std::complex<float>* src, std::complex<float>* dst, const std::complex<float>* twiddles, std::size_t radix, std::size_t sub_len, std::size_t next_stride, bool inverse) noexcept;
  int16_t* (*viterbi_forward_i16)(
      const viterbi_trellis_t& trellis,
      const llr8_t* llrs,
      std::size_t steps,
      int16_t* metrics,
      int16_t* scratch,
      uint8_t* decisions,
      std::size_t row_bytes) noexcept;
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
  void (*fft_dit_cf32)(const std::complex<float>* in, std::complex<float>* out, const sig::detail::fft_dit::layout_t& layout, const uint32_t* first_dest, const float* tw, std::complex<float>* scratch, bool inverse) noexcept;
  void (*fft_stockham_l1_cf32)(const std::complex<float>* src, std::complex<float>* dst, std::size_t radix, std::size_t next_stride, bool inverse) noexcept;
  // Straight-line short-transform kernels by length (sig/fft/fft_small.hpp).
  const std::array<sig::detail::fft_small::kernel_t<float>, sig::detail::fft_small::MAX_N + 1>* fft_small_cf32;
  // The same four transforms in double precision.
  void (*fft_dit_cf64)(const std::complex<double>* in, std::complex<double>* out, const sig::detail::fft_dit::layout_t& layout, const uint32_t* first_dest, const double* tw, std::complex<double>* scratch, bool inverse) noexcept;
  void (*fft_stockham_stage_cf64)(const std::complex<double>* src, std::complex<double>* dst, const std::complex<double>* twiddles, std::size_t radix, std::size_t sub_len, std::size_t next_stride, bool inverse) noexcept;
  void (*fft_stockham_l1_cf64)(const std::complex<double>* src, std::complex<double>* dst, std::size_t radix, std::size_t next_stride, bool inverse) noexcept;
  const std::array<sig::detail::fft_small::kernel_t<double>, sig::detail::fft_small::MAX_N + 1>* fft_small_cf64;
  // Two-pass transforms (fft_twopass_simd.hpp), on splits of twopass_codelet()
  // lengths.
  void (*fft_twopass_cf32)(const std::complex<float>* in, std::complex<float>* out, std::size_t n1, std::size_t n2, const float* tw, std::complex<float>* tmp, bool inverse) noexcept;
  void (*fft_twopass_cf64)(const std::complex<double>* in, std::complex<double>* out, std::size_t n1, std::size_t n2, const double* tw, std::complex<double>* tmp, bool inverse) noexcept;
  // Direct DFTs (fft_direct_simd.hpp).
  void (*fft_direct_cf32)(const std::complex<float>* in, std::complex<float>* out, std::size_t n, const float* c, const float* s, std::size_t hp, bool inverse) noexcept;
  void (*fft_direct_cf64)(const std::complex<double>* in, std::complex<double>* out, std::size_t n, const double* c, const double* s, std::size_t hp, bool inverse) noexcept;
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
  uint16_t xcorr_block_lags[4]; // f32, cf32, f64, cf64
  void (*xcorr_direct_f32)(const float* x, std::size_t nx, const float* y, std::size_t ny, std::ptrdiff_t lo, std::size_t count, float* out) noexcept;
  void (*xcorr_direct_cf32)(const std::complex<float>* x, std::size_t nx, const std::complex<float>* y, std::size_t ny, std::ptrdiff_t lo, std::size_t count, std::complex<float>* out) noexcept;
  void (*xcorr_direct_f64)(const double* x, std::size_t nx, const double* y, std::size_t ny, std::ptrdiff_t lo, std::size_t count, double* out) noexcept;
  void (*xcorr_direct_cf64)(const std::complex<double>* x, std::size_t nx, const std::complex<double>* y, std::size_t ny, std::ptrdiff_t lo, std::size_t count, std::complex<double>* out) noexcept;
  // The real FFT's twist, bins 1 .. k_end - 1 (rfft_kernels.hpp).
  void (*rfft_twist_cf32)(const std::complex<float>* in, const std::complex<float>* tw, std::complex<float>* out, std::size_t m, std::size_t k_end, bool inverse) noexcept;
  void (*rfft_twist_cf64)(const std::complex<double>* in, const std::complex<double>* tw, std::complex<double>* out, std::size_t m, std::size_t k_end, bool inverse) noexcept;
  // Four-step data movement (fourstep_kernels.hpp): a strided block transpose
  // and the twiddle multiply between the column and row transforms.
  void (*fs_transpose_cf32)(const std::complex<float>* src, std::size_t src_stride, std::complex<float>* dst, std::size_t dst_stride, std::size_t rows, std::size_t cols) noexcept;
  void (*fs_transpose_cf64)(const std::complex<double>* src, std::size_t src_stride, std::complex<double>* dst, std::size_t dst_stride, std::size_t rows, std::size_t cols) noexcept;
  void (*fs_twiddle_cf32)(const std::complex<float>* in, std::complex<float>* out, const std::complex<float>* hi, const std::complex<float>* lo, std::size_t n, std::size_t low, bool inverse) noexcept;
  void (*fs_twiddle_cf64)(const std::complex<double>* in, std::complex<double>* out, const std::complex<double>* hi, const std::complex<double>* lo, std::size_t n, std::size_t low, bool inverse) noexcept;
  // The column pass of a long transform whose column length has a codelet
  // (fft_colpass_simd.hpp).
  void (*fft_colpass_cf32)(const std::complex<float>* in, std::complex<float>* out, std::size_t n1, std::size_t n2, std::size_t ld, const std::complex<float>* hi, const std::complex<float>* lo, unsigned lo_bits, const std::complex<float>* wl, bool inverse) noexcept;
  void (*fft_colpass_cf64)(const std::complex<double>* in, std::complex<double>* out, std::size_t n1, std::size_t n2, std::size_t ld, const std::complex<double>* hi, const std::complex<double>* lo, unsigned lo_bits, const std::complex<double>* wl, bool inverse) noexcept;

  void (*resamp_arb_block_cf32)(const std::complex<float>* in, const float* bank_rev, const float* diff_rev, const uint32_t* pos, const uint32_t* arm, const float* frac, std::size_t count, std::size_t taps, bool interpolated, std::complex<float>* out) noexcept;
  void (*fm_discriminate_cf32)(const std::complex<float>* in, std::complex<float> prev, float gain, float* out, std::size_t n) noexcept;
  void (*fm_modulate_cf32)(const float* in, float scale, uint32_t& phase_inout, std::complex<float>* out, std::size_t n) noexcept;
  void (*resamp_arb_block_f32)(const float* in, const float* bank_rev, const float* diff_rev, const uint32_t* pos, const uint32_t* arm, const float* frac, std::size_t count, std::size_t taps, bool interpolated, float* out) noexcept;

};

auto get_scalar_table() noexcept -> const target_table_t&;

#if defined(SIG_HAVE_SSE41)
auto get_sse41_table() noexcept -> const target_table_t&;
#endif

#if defined(SIG_HAVE_AVX2)
auto get_avx2_table() noexcept -> const target_table_t&;
// The AVX2 short-transform kernels, which the AVX-512 table shares: they use
// 128-bit registers only, so a 512-bit build of them would be the same code.
extern const std::array<sig::detail::fft_small::kernel_t<float>, sig::detail::fft_small::MAX_N + 1> AVX2_FFT_SMALL;
#endif

#if defined(SIG_HAVE_AVX512)
auto get_avx512_table() noexcept -> const target_table_t&;
#endif

#if defined(SIG_HAVE_NEON64)
auto get_neon64_table() noexcept -> const target_table_t&;
#endif

// Shared scalar reference primitives: used directly by target_scalar.cpp (the
// differential oracle) and for non-multiple-of-vector-width tail elements.
// Internal linkage, since every per-ISA target compiles them with its own
// instruction set (tools/check_target_symbols.sh).
namespace
{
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
  // Decisions are packed: bit (ns & 7) of byte ns / 8 for next state ns. A
  // byte holds four butterflies, so `start_j` is a multiple of 4 (the vector
  // loops stop on one) and every byte here is written whole.
  unsigned acc = 0;
  for (std::size_t j = start_j; j < half_states; ++j)
  {
    const int16_t m_lo = prev_metrics[j];
    const int16_t m_hi = prev_metrics[j + half_states];

    const int16_t c0_lo = sat_add_i16(m_lo, static_cast<int16_t>(sym_lut16[out_lo_u0[j] & 0x0FU]));
    const int16_t c0_hi = sat_add_i16(m_hi, static_cast<int16_t>(sym_lut16[out_hi_u0[j] & 0x0FU]));
    const bool pick0_hi = (c0_hi > c0_lo);
    next_metrics[2 * j] = pick0_hi ? c0_hi : c0_lo;

    const int16_t c1_lo = sat_add_i16(m_lo, static_cast<int16_t>(sym_lut16[out_lo_u1[j] & 0x0FU]));
    const int16_t c1_hi = sat_add_i16(m_hi, static_cast<int16_t>(sym_lut16[out_hi_u1[j] & 0x0FU]));
    const bool pick1_hi = (c1_hi > c1_lo);
    next_metrics[2 * j + 1] = pick1_hi ? c1_hi : c1_lo;

    const unsigned shift = static_cast<unsigned>(2 * j) & 7U;
    acc |= ((pick0_hi ? 1U : 0U) | (pick1_hi ? 2U : 0U)) << shift;
    if (shift == 6U || j + 1 == half_states)
    {
      decisions[(2 * j) >> 3] = static_cast<uint8_t>(acc);
      acc = 0;
    }
  }
}

// A step's branch correlations, codeword c at lut[c]: the sum over streams of
// +L for a 0 bit and -L for a 1, the LLRs first halved toward zero until the
// sum of their magnitudes fits an int8_t, so low-SNR LLRs keep full resolution
// and high-SNR ones never clip. The rate is a constant: through loops on a
// runtime rate this was about 200 instructions a step, more than the ACS.
template <unsigned RInv>
SIG_ALWAYS_INLINE auto viterbi_branch_lut(const llr8_t* llrs, int8_t* lut) noexcept -> void
{
  std::array<int32_t, RInv> l{};
  int32_t abs_sum = 0;
  for (unsigned r = 0; r < RInv; ++r)
  {
    const int32_t v = llrs[r].raw;
    l[r] = v;
    abs_sum += (v < 0) ? -v : v;
  }
  while (abs_sum > 127)
  {
    abs_sum = 0;
    for (unsigned r = 0; r < RInv; ++r)
    {
      l[r] /= 2;
      abs_sum += (l[r] < 0) ? -l[r] : l[r];
    }
  }
  for (unsigned c = 0; c < (1U << RInv); ++c)
  {
    int32_t corr = 0;
    for (unsigned r = 0; r < RInv; ++r)
    {
      corr += ((c >> r) & 1U) != 0U ? -l[r] : l[r];
    }
    lut[c] = static_cast<int8_t>(corr);
  }
}

// Shift the metrics so the best is 0, floored at -24000, so int16_t never
// overflows on a long block.
SIG_ALWAYS_INLINE auto viterbi_renormalize(int16_t* m, std::size_t n_states) noexcept -> void
{
  int16_t anchor = m[0];
  for (std::size_t s = 1; s < n_states; ++s)
  {
    anchor = std::max(anchor, m[s]);
  }
  for (std::size_t s = 0; s < n_states; ++s)
  {
    m[s] = static_cast<int16_t>(std::max<int32_t>(static_cast<int32_t>(m[s]) - anchor, -24000));
  }
}

// The forward recursion every target runs, around its own ACS step:
// step(prev, lut, next, decisions) for one trellis step.
template <unsigned RInv, typename Step>
SIG_ALWAYS_INLINE auto viterbi_forward_loop(
    const llr8_t* llrs,
    std::size_t steps,
    std::size_t n_states,
    int16_t* a,
    int16_t* b,
    uint8_t* decisions,
    std::size_t row_bytes,
    Step step) noexcept -> int16_t*
{
  alignas(16) int8_t lut[16]{};
  for (std::size_t t = 0; t < steps; ++t)
  {
    viterbi_branch_lut<RInv>(llrs + t * RInv, lut);
    step(a, lut, b, decisions + t * row_bytes);
    std::swap(a, b);
    if (((t + 1) & 31U) == 0U)
    {
      viterbi_renormalize(a, n_states);
    }
  }
  return a;
}

template <typename Step>
SIG_ALWAYS_INLINE auto viterbi_forward_rates(
    unsigned rate_inv,
    const llr8_t* llrs,
    std::size_t steps,
    std::size_t n_states,
    int16_t* a,
    int16_t* b,
    uint8_t* decisions,
    std::size_t row_bytes,
    Step step) noexcept -> int16_t*
{
  switch (rate_inv)
  {
    case 2:
      return viterbi_forward_loop<2>(llrs, steps, n_states, a, b, decisions, row_bytes, step);
    case 3:
      return viterbi_forward_loop<3>(llrs, steps, n_states, a, b, decisions, row_bytes, step);
    default:
      return viterbi_forward_loop<4>(llrs, steps, n_states, a, b, decisions, row_bytes, step);
  }
}

// The whole recursion on a target whose vector ACS step is `general` (four
// table lookups a butterfly) and `symmetric` (one), each returning the first
// butterfly it left to the scalar tail.
template <typename General, typename Symmetric>
SIG_ALWAYS_INLINE auto viterbi_forward_target(
    const viterbi_trellis_t& tr,
    const llr8_t* llrs,
    std::size_t steps,
    int16_t* metrics,
    int16_t* scratch,
    uint8_t* decisions,
    std::size_t row_bytes,
    General general,
    Symmetric symmetric) noexcept -> int16_t*
{
  const std::size_t half = tr.half_states;
  const uint8_t* const lo0 = tr.out_lo_u0;
  const uint8_t* const hi0 = tr.out_hi_u0;
  const uint8_t* const lo1 = tr.out_lo_u1;
  const uint8_t* const hi1 = tr.out_hi_u1;
  if (tr.symmetric)
  {
    return viterbi_forward_rates(tr.rate_inv, llrs, steps, 2 * half, metrics, scratch, decisions, row_bytes,
                                 [=](const int16_t* prev, const int8_t* lut, int16_t* next, uint8_t* dec)
                                 {
                                   const std::size_t j = symmetric(prev, lut, lo0, next, dec, half);
                                   viterbi_acs_tail(prev, lut, lo0, hi0, lo1, hi1, next, dec, j, half);
                                 });
  }
  return viterbi_forward_rates(tr.rate_inv, llrs, steps, 2 * half, metrics, scratch, decisions, row_bytes,
                               [=](const int16_t* prev, const int8_t* lut, int16_t* next, uint8_t* dec)
                               {
                                 const std::size_t j = general(prev, lut, lo0, hi0, lo1, hi1, next, dec, half);
                                 viterbi_acs_tail(prev, lut, lo0, hi0, lo1, hi1, next, dec, j, half);
                               });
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

// Advancing a reflected CRC-32 state (polynomial `RefPoly`) past `BYTES` zero bytes is a linear map on the
// 32-bit state; tabulated a byte of the state at a time, it costs four loads.
// Built at compile time: the map for one zero bit, squared log2(8 * BYTES)
// times, as a GF(2) matrix whose column i is the image of bit i.
template <uint32_t RefPoly, std::size_t BYTES>
struct crc32_shift_t
{
  static_assert(BYTES >= 8 && (BYTES & (BYTES - 1)) == 0, "BYTES must be a power of two");
  uint32_t t[4][256]{};

  static constexpr auto apply(const uint32_t (&m)[32], uint32_t x) noexcept -> uint32_t
  {
    uint32_t r = 0;
    for (unsigned i = 0; i < 32; ++i)
    {
      r ^= ((x >> i) & 1U) != 0U ? m[i] : 0U;
    }
    return r;
  }

  constexpr crc32_shift_t() noexcept
  {
    uint32_t m[32]{};
    for (unsigned i = 0; i < 32; ++i) // one zero bit through the reflected register
    {
      const uint32_t x = uint32_t{1} << i;
      m[i] = (x >> 1) ^ ((x & 1U) != 0U ? RefPoly : 0U);
    }
    for (std::size_t bits = 1; bits < 8 * BYTES; bits *= 2)
    {
      uint32_t sq[32]{};
      for (unsigned i = 0; i < 32; ++i)
      {
        sq[i] = apply(m, m[i]);
      }
      for (unsigned i = 0; i < 32; ++i)
      {
        m[i] = sq[i];
      }
    }
    for (unsigned j = 0; j < 4; ++j)
    {
      for (unsigned b = 0; b < 256; ++b)
      {
        t[j][b] = apply(m, b << (8 * j));
      }
    }
  }

  [[nodiscard]] auto operator()(uint32_t x) const noexcept -> uint32_t
  {
    return t[0][x & 0xFFU] ^ t[1][(x >> 8) & 0xFFU] ^ t[2][(x >> 16) & 0xFFU] ^ t[3][x >> 24];
  }
};

template <uint32_t RefPoly, std::size_t BYTES>
constexpr crc32_shift_t<RefPoly, BYTES> CRC32_SHIFT{};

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
} // namespace

} // namespace sig::simd::detail
