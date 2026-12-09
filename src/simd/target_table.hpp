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

} // namespace scalar

} // namespace sig::simd::detail
