// SPDX-License-Identifier: MIT
#include "simd/x86_fft_kernels.hpp"
#include "simd/x86_polar_kernels.hpp"
#include "simd/target_table.hpp"
#include "simd/x86_fec_kernels.hpp"
#include "simd/turbo_batch_kernels.hpp"
#include "simd/turbo_batch_i16_kernels.hpp"

#include <immintrin.h>

namespace sig::simd::detail
{

namespace
{

// 8 complex samples per zmm register.
SIG_ALWAYS_INLINE auto cmul_avx512(__m512 a, __m512 b) noexcept -> __m512
{
  const __m512 a_re = _mm512_moveldup_ps(a);
  const __m512 a_im = _mm512_movehdup_ps(a);
  const __m512 b_sw = _mm512_permute_ps(b, 0xB1);
  return _mm512_fmaddsub_ps(a_re, b, _mm512_mul_ps(a_im, b_sw));
}

SIG_ALWAYS_INLINE auto cconj_mul_avx512(__m512 a, __m512 b) noexcept -> __m512
{
  const __m512 b_re = _mm512_moveldup_ps(b);
  const __m512 b_im = _mm512_movehdup_ps(b);
  const __m512 a_sw = _mm512_permute_ps(a, 0xB1);
  return _mm512_fmsubadd_ps(b_re, a, _mm512_mul_ps(b_im, a_sw));
}

auto avx512_complex_mul_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  auto* po = reinterpret_cast<float*>(out);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    _mm512_storeu_ps(po + 2 * k, cmul_avx512(_mm512_loadu_ps(pa + 2 * k), _mm512_loadu_ps(pb + 2 * k)));
  }
  scalar::complex_mul_tail(a, b, out, k, n);
}

auto avx512_complex_conj_mul_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  auto* po = reinterpret_cast<float*>(out);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    _mm512_storeu_ps(po + 2 * k, cconj_mul_avx512(_mm512_loadu_ps(pa + 2 * k), _mm512_loadu_ps(pb + 2 * k)));
  }
  scalar::complex_conj_mul_tail(a, b, out, k, n);
}

auto avx512_complex_mag_sq_cf32(
    const std::complex<float>* in,
    float* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  const __m512i even_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  const __m512i odd_idx = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
  std::size_t k = 0;
  for (; k + 16 <= n; k += 16)
  {
    const __m512 v0 = _mm512_loadu_ps(pin + 2 * k);
    const __m512 v1 = _mm512_loadu_ps(pin + 2 * k + 16);
    const __m512 re = _mm512_permutex2var_ps(v0, even_idx, v1);
    const __m512 im = _mm512_permutex2var_ps(v0, odd_idx, v1);
    _mm512_storeu_ps(out + k, _mm512_fmadd_ps(re, re, _mm512_mul_ps(im, im)));
  }
  for (; k < n; ++k)
  {
    out[k] = in[k].real() * in[k].real() + in[k].imag() * in[k].imag();
  }
}

auto avx512_complex_scale_cf32(
    const std::complex<float>* in,
    float gain,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  auto* po = reinterpret_cast<float*>(out);
  const __m512 vg = _mm512_set1_ps(gain);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    _mm512_storeu_ps(po + 2 * k, _mm512_mul_ps(_mm512_loadu_ps(pin + 2 * k), vg));
  }
  for (; k < n; ++k)
  {
    out[k] = {in[k].real() * gain, in[k].imag() * gain};
  }
}

auto avx512_apply_window_cf32(
    const std::complex<float>* in,
    const float* win,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  auto* po = reinterpret_cast<float*>(out);
  const __m512i idx_lo = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
  const __m512i idx_hi = _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
  std::size_t k = 0;
  for (; k + 16 <= n; k += 16)
  {
    const __m512 w = _mm512_loadu_ps(win + k);
    _mm512_storeu_ps(po + 2 * k, _mm512_mul_ps(_mm512_loadu_ps(pin + 2 * k), _mm512_permutexvar_ps(idx_lo, w)));
    _mm512_storeu_ps(po + 2 * k + 16, _mm512_mul_ps(_mm512_loadu_ps(pin + 2 * k + 16), _mm512_permutexvar_ps(idx_hi, w)));
  }
  for (; k < n; ++k)
  {
    out[k] = {in[k].real() * win[k], in[k].imag() * win[k]};
  }
}

auto avx512_apply_window_f32(
    const float* in,
    const float* win,
    float* out,
    std::size_t n) noexcept -> void
{
  std::size_t k = 0;
  for (; k + 16 <= n; k += 16)
  {
    _mm512_storeu_ps(out + k, _mm512_mul_ps(_mm512_loadu_ps(in + k), _mm512_loadu_ps(win + k)));
  }
  for (; k < n; ++k)
  {
    out[k] = in[k] * win[k];
  }
}

auto avx512_dot_f32(
    const float* a,
    const float* b,
    std::size_t n) noexcept -> float
{
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  std::size_t k = 0;
  for (; k + 32 <= n; k += 32)
  {
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 16), _mm512_loadu_ps(b + k + 16), acc1);
  }
  for (; k + 16 <= n; k += 16)
  {
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), acc0);
  }
  float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
  for (; k < n; ++k)
  {
    sum += a[k] * b[k];
  }
  return sum;
}

auto avx512_dot_cf32_f32(
    const std::complex<float>* iq,
    const float* taps,
    std::size_t n) noexcept -> std::complex<float>
{
  const auto* piq = reinterpret_cast<const float*>(iq);
  const __m512i idx_lo = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
  const __m512i idx_hi = _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  std::size_t k = 0;
  for (; k + 16 <= n; k += 16)
  {
    const __m512 h = _mm512_loadu_ps(taps + k);
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(piq + 2 * k), _mm512_permutexvar_ps(idx_lo, h), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(piq + 2 * k + 16), _mm512_permutexvar_ps(idx_hi, h), acc1);
  }
  const __m512 total = _mm512_add_ps(acc0, acc1);
  const __m256 sum256 = _mm256_add_ps(_mm512_castps512_ps256(total), _mm512_extractf32x8_ps(total, 1));
  const __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(sum256), _mm256_extractf128_ps(sum256, 1));
  const __m128 pair = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
  alignas(16) float out[4];
  _mm_store_ps(out, pair);
  float re = out[0];
  float im = out[1];
  for (; k < n; ++k)
  {
    re += iq[k].real() * taps[k];
    im += iq[k].imag() * taps[k];
  }
  return {re, im};
}

auto avx512_dot_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::size_t n) noexcept -> std::complex<float>
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  __m512 acc = _mm512_setzero_ps();
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    acc = _mm512_add_ps(acc, cmul_avx512(_mm512_loadu_ps(pa + 2 * k), _mm512_loadu_ps(pb + 2 * k)));
  }
  const __m256 sum256 = _mm256_add_ps(_mm512_castps512_ps256(acc), _mm512_extractf32x8_ps(acc, 1));
  const __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(sum256), _mm256_extractf128_ps(sum256, 1));
  const __m128 pair = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
  alignas(16) float out[4];
  _mm_store_ps(out, pair);
  float re = out[0];
  float im = out[1];
  for (; k < n; ++k)
  {
    const float ar = a[k].real();
    const float ai = a[k].imag();
    const float br = b[k].real();
    const float bi = b[k].imag();
    re += ar * br - ai * bi;
    im += ar * bi + ai * br;
  }
  return {re, im};
}

auto avx512_dot_conj_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::size_t n) noexcept -> std::complex<float>
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  __m512 acc = _mm512_setzero_ps();
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    acc = _mm512_add_ps(acc, cconj_mul_avx512(_mm512_loadu_ps(pa + 2 * k), _mm512_loadu_ps(pb + 2 * k)));
  }
  const __m256 sum256 = _mm256_add_ps(_mm512_castps512_ps256(acc), _mm512_extractf32x8_ps(acc, 1));
  const __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(sum256), _mm256_extractf128_ps(sum256, 1));
  const __m128 pair = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
  alignas(16) float out[4];
  _mm_store_ps(out, pair);
  float re = out[0];
  float im = out[1];
  for (; k < n; ++k)
  {
    const float ar = a[k].real();
    const float ai = a[k].imag();
    const float br = b[k].real();
    const float bi = b[k].imag();
    re += ar * br + ai * bi;
    im += ai * br - ar * bi;
  }
  return {re, im};
}

auto avx512_energy_f32(const float* in, std::size_t n) noexcept -> float
{
  return avx512_dot_f32(in, in, n);
}

auto avx512_energy_cf32(const std::complex<float>* in, std::size_t n) noexcept -> float
{
  const auto* p = reinterpret_cast<const float*>(in);
  return avx512_dot_f32(p, p, 2 * n);
}

auto avx512_deinterleave_cf32(
    const std::complex<float>* in,
    float* out_i,
    float* out_q,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  const __m512i even_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  const __m512i odd_idx = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
  std::size_t k = 0;
  for (; k + 16 <= n; k += 16)
  {
    const __m512 v0 = _mm512_loadu_ps(pin + 2 * k);
    const __m512 v1 = _mm512_loadu_ps(pin + 2 * k + 16);
    _mm512_storeu_ps(out_i + k, _mm512_permutex2var_ps(v0, even_idx, v1));
    _mm512_storeu_ps(out_q + k, _mm512_permutex2var_ps(v0, odd_idx, v1));
  }
  for (; k < n; ++k)
  {
    out_i[k] = in[k].real();
    out_q[k] = in[k].imag();
  }
}

auto avx512_interleave_cf32(
    const float* in_i,
    const float* in_q,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  auto* po = reinterpret_cast<float*>(out);
  const __m512i idx0 = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
  const __m512i idx1 = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
  std::size_t k = 0;
  for (; k + 16 <= n; k += 16)
  {
    const __m512 vi = _mm512_loadu_ps(in_i + k);
    const __m512 vq = _mm512_loadu_ps(in_q + k);
    _mm512_storeu_ps(po + 2 * k, _mm512_permutex2var_ps(vi, idx0, vq));
    _mm512_storeu_ps(po + 2 * k + 16, _mm512_permutex2var_ps(vi, idx1, vq));
  }
  for (; k < n; ++k)
  {
    out[k] = {in_i[k], in_q[k]};
  }
}

auto avx512_ci16_to_cf32(
    const iq16_t* in,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const int16_t*>(in);
  auto* po = reinterpret_cast<float*>(out);
  const __m512 scale = _mm512_set1_ps(1.0f / 32768.0f);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + 2 * k));
    _mm512_storeu_ps(po + 2 * k, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(raw)), scale));
  }
  for (; k < n; ++k)
  {
    out[k] = in[k].to_cf32();
  }
}

auto avx512_cf32_to_ci16(
    const std::complex<float>* in,
    iq16_t* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  auto* po = reinterpret_cast<int16_t*>(out);
  const __m512 scale = _mm512_set1_ps(32768.0f);
  const __m512 vmin = _mm512_set1_ps(-32768.0f);
  const __m512 vmax = _mm512_set1_ps(32767.0f);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    const __m512 f = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(pin + 2 * k), scale), vmin), vmax);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(po + 2 * k), _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(f)));
  }
  for (; k < n; ++k)
  {
    const float sr = std::clamp(in[k].real() * 32768.0f, -32768.0f, 32767.0f);
    const float si = std::clamp(in[k].imag() * 32768.0f, -32768.0f, 32767.0f);
    out[k] = {static_cast<int16_t>(std::lrintf(sr)), static_cast<int16_t>(std::lrintf(si))};
  }
}

auto avx512_cu8_to_cf32(
    const iqu8_t* in,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const uint8_t*>(in);
  auto* po = reinterpret_cast<float*>(out);
  const __m512 scale = _mm512_set1_ps(1.0f / 127.5f);
  const __m512 bias = _mm512_set1_ps(-1.0f);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + 2 * k));
    _mm512_storeu_ps(po + 2 * k, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(raw)), scale, bias));
  }
  for (; k < n; ++k)
  {
    out[k] = in[k].to_cf32();
  }
}

auto avx512_quantize_llr8_f32(
    const float* in,
    float scale,
    llr8_t* out,
    std::size_t n) noexcept -> void
{
  auto* po = reinterpret_cast<int8_t*>(out);
  const __m512 vscale = _mm512_set1_ps(scale);
  const __m512 vmin = _mm512_set1_ps(-127.0f);
  const __m512 vmax = _mm512_set1_ps(127.0f);
  std::size_t k = 0;
  for (; k + 16 <= n; k += 16)
  {
    const __m512 f = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(in + k), vscale), vmin), vmax);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(po + k), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(f)));
  }
  for (; k < n; ++k)
  {
    const float s = std::clamp(in[k] * scale, -127.0f, 127.0f);
    out[k] = llr8_t{static_cast<int32_t>(std::lrintf(s))};
  }
}

auto avx512_llr8_sat_add(
    const llr8_t* a,
    const llr8_t* b,
    llr8_t* out,
    std::size_t n) noexcept -> void
{
  const auto* pa = reinterpret_cast<const int8_t*>(a);
  const auto* pb = reinterpret_cast<const int8_t*>(b);
  auto* po = reinterpret_cast<int8_t*>(out);
  const __m512i floor_m127 = _mm512_set1_epi8(-127);
  std::size_t k = 0;
  for (; k + 64 <= n; k += 64)
  {
    const __m512i va = _mm512_loadu_si512(pa + k);
    const __m512i vb = _mm512_loadu_si512(pb + k);
    _mm512_storeu_si512(po + k, _mm512_max_epi8(_mm512_adds_epi8(va, vb), floor_m127));
  }
  for (; k < n; ++k)
  {
    out[k] = llr8_t::sat_add(a[k], b[k]);
  }
}

auto avx512_nco_mix_cf32(
    const std::complex<float>* in_nullable,
    std::complex<float>* out,
    std::size_t n,
    uint64_t& phase_inout,
    uint64_t phase_inc,
    float sign) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in_nullable);
  auto* po = reinterpret_cast<float*>(out);

  const __m512 v_phase_scale = _mm512_set1_ps(PI<float> / 2147483648.0f);
  const __m512 v_inv_pio2 = _mm512_set1_ps(0.63661977236758134308f);
  const __m512 v_pio2_hi = _mm512_set1_ps(1.57079625129699707031f);
  const __m512 v_pio2_lo = _mm512_set1_ps(7.54978941586159635335e-8f);
  const __m512 v_s4 = _mm512_set1_ps(0.00000275573192239859f);
  const __m512 v_s3 = _mm512_set1_ps(-0.00019841270113829523f);
  const __m512 v_s2 = _mm512_set1_ps(0.00833333376795053482f);
  const __m512 v_s1 = _mm512_set1_ps(-0.16666667163372039795f);
  const __m512 v_c4 = _mm512_set1_ps(0.00002480158728947673f);
  const __m512 v_c3 = _mm512_set1_ps(-0.00138888892251998186f);
  const __m512 v_c2 = _mm512_set1_ps(0.04166666790843010000f);
  const __m512 v_c1 = _mm512_set1_ps(-0.5f);
  const __m512 v_one = _mm512_set1_ps(1.0f);
  const __m512i v_one_i32 = _mm512_set1_epi32(1);
  const __m512i v_two_i32 = _mm512_set1_epi32(2);
  const __m512i v_sign_mask = _mm512_set1_epi32(static_cast<int32_t>(0x80000000U));
  const __m512i v_nco_sign = _mm512_set1_epi32(sign < 0.0f ? static_cast<int32_t>(0x80000000U) : 0);
  const __m512i odd32_idx = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
  const __m512i inter0 = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
  const __m512i inter1 = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);

  uint64_t p = phase_inout;
  __m512i p_lo = _mm512_setr_epi64(
      static_cast<int64_t>(p + 0ULL * phase_inc), static_cast<int64_t>(p + 1ULL * phase_inc),
      static_cast<int64_t>(p + 2ULL * phase_inc), static_cast<int64_t>(p + 3ULL * phase_inc),
      static_cast<int64_t>(p + 4ULL * phase_inc), static_cast<int64_t>(p + 5ULL * phase_inc),
      static_cast<int64_t>(p + 6ULL * phase_inc), static_cast<int64_t>(p + 7ULL * phase_inc));
  __m512i p_hi = _mm512_setr_epi64(
      static_cast<int64_t>(p + 8ULL * phase_inc), static_cast<int64_t>(p + 9ULL * phase_inc),
      static_cast<int64_t>(p + 10ULL * phase_inc), static_cast<int64_t>(p + 11ULL * phase_inc),
      static_cast<int64_t>(p + 12ULL * phase_inc), static_cast<int64_t>(p + 13ULL * phase_inc),
      static_cast<int64_t>(p + 14ULL * phase_inc), static_cast<int64_t>(p + 15ULL * phase_inc));
  const __m512i step16 = _mm512_set1_epi64(static_cast<int64_t>(16ULL * phase_inc));

  std::size_t k = 0;
  for (; k + 16 <= n; k += 16)
  {
    const __m512i top_i32 = _mm512_permutex2var_epi32(p_lo, odd32_idx, p_hi);
    p_lo = _mm512_add_epi64(p_lo, step16);
    p_hi = _mm512_add_epi64(p_hi, step16);

    const __m512 rad = _mm512_mul_ps(_mm512_cvtepi32_ps(top_i32), v_phase_scale);
    const __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(rad, v_inv_pio2));
    const __m512 qf = _mm512_cvtepi32_ps(q);
    const __m512 r = _mm512_fnmadd_ps(qf, v_pio2_lo, _mm512_fnmadd_ps(qf, v_pio2_hi, rad));
    const __m512 r2 = _mm512_mul_ps(r, r);

    __m512 sp = _mm512_fmadd_ps(r2, v_s4, v_s3);
    sp = _mm512_fmadd_ps(r2, sp, v_s2);
    sp = _mm512_fmadd_ps(r2, sp, v_s1);
    const __m512 s = _mm512_fmadd_ps(_mm512_mul_ps(r, r2), sp, r);

    __m512 cp = _mm512_fmadd_ps(r2, v_c4, v_c3);
    cp = _mm512_fmadd_ps(r2, cp, v_c2);
    cp = _mm512_fmadd_ps(r2, cp, v_c1);
    const __m512 c = _mm512_fmadd_ps(r2, cp, v_one);

    const __mmask16 swap_m = _mm512_test_epi32_mask(q, v_one_i32);
    const __m512 sin_base = _mm512_mask_blend_ps(swap_m, s, c);
    const __m512 cos_base = _mm512_mask_blend_ps(swap_m, c, s);

    const __m512i sin_flip = _mm512_xor_si512(_mm512_and_si512(_mm512_slli_epi32(q, 30), v_sign_mask), v_nco_sign);
    const __m512i cos_flip = _mm512_and_si512(_mm512_slli_epi32(_mm512_and_si512(_mm512_add_epi32(q, v_one_i32), v_two_i32), 30), v_sign_mask);

    const __m512 vsin = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(sin_base), sin_flip));
    const __m512 vcos = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(cos_base), cos_flip));

    const __m512 tone0 = _mm512_permutex2var_ps(vcos, inter0, vsin);
    const __m512 tone1 = _mm512_permutex2var_ps(vcos, inter1, vsin);

    if (pin == nullptr)
    {
      _mm512_storeu_ps(po + 2 * k, tone0);
      _mm512_storeu_ps(po + 2 * k + 16, tone1);
    }
    else
    {
      _mm512_storeu_ps(po + 2 * k, cmul_avx512(_mm512_loadu_ps(pin + 2 * k), tone0));
      _mm512_storeu_ps(po + 2 * k + 16, cmul_avx512(_mm512_loadu_ps(pin + 2 * k + 16), tone1));
    }
  }

  p += static_cast<uint64_t>(k) * phase_inc;
  scalar::nco_mix_tail(in_nullable, out, k, n, p, phase_inc, sign);
  phase_inout = p;
}

auto avx512_fft_radix4_first_cf32(
    std::complex<float>* data,
    std::size_t n,
    bool inverse) noexcept -> void
{
  scalar::fft_radix4_first_scalar(data, n, inverse);
}

auto avx512_fft_radix2_stage_cf32(
    std::complex<float>* data,
    const std::complex<float>* twiddles,
    std::size_t n,
    std::size_t half_m,
    bool inverse) noexcept -> void
{
  const std::size_t m = 2 * half_m;
  const auto* pw = reinterpret_cast<const float*>(twiddles);
  for (std::size_t base = 0; base + m <= n; base += m)
  {
    auto* u_ptr = data + base;
    auto* v_ptr = data + base + half_m;
    auto* pu = reinterpret_cast<float*>(u_ptr);
    auto* pv = reinterpret_cast<float*>(v_ptr);
    std::size_t j = 0;
    if (!inverse)
    {
      for (; j + 8 <= half_m; j += 8)
      {
        const __m512 u = _mm512_loadu_ps(pu + 2 * j);
        const __m512 t = cmul_avx512(_mm512_loadu_ps(pv + 2 * j), _mm512_loadu_ps(pw + 2 * j));
        _mm512_storeu_ps(pu + 2 * j, _mm512_add_ps(u, t));
        _mm512_storeu_ps(pv + 2 * j, _mm512_sub_ps(u, t));
      }
    }
    else
    {
      for (; j + 8 <= half_m; j += 8)
      {
        const __m512 u = _mm512_loadu_ps(pu + 2 * j);
        const __m512 t = cconj_mul_avx512(_mm512_loadu_ps(pv + 2 * j), _mm512_loadu_ps(pw + 2 * j));
        _mm512_storeu_ps(pu + 2 * j, _mm512_add_ps(u, t));
        _mm512_storeu_ps(pv + 2 * j, _mm512_sub_ps(u, t));
      }
    }
    scalar::fft_radix2_group_tail(u_ptr, v_ptr, twiddles, j, half_m, inverse);
  }
}

// Three fused radix-2 levels, 8 complex lanes at a time. See
// scalar::fft_radix8_group_tail for the twiddle row layout and why the legs are
// combined at distance 1, 2 and 4 rather than as a natural-order 8-point DFT.
template <bool Inverse>
SIG_NOINLINE auto avx512_fft_radix8_body(
    std::complex<float>* data,
    const std::complex<float>* tw8,
    std::size_t n,
    std::size_t l) noexcept -> void
{
  const auto tmul = [](__m512 a, __m512 b) noexcept -> __m512
  { return Inverse ? cconj_mul_avx512(a, b) : cmul_avx512(a, b); };

  const auto* w1 = reinterpret_cast<const float*>(tw8);
  const auto* w2a = reinterpret_cast<const float*>(tw8 + l);
  const auto* w2b = reinterpret_cast<const float*>(tw8 + 2 * l);
  const auto* w3a = reinterpret_cast<const float*>(tw8 + 3 * l);
  const auto* w3b = reinterpret_cast<const float*>(tw8 + 4 * l);
  const auto* w3c = reinterpret_cast<const float*>(tw8 + 5 * l);
  const auto* w3d = reinterpret_cast<const float*>(tw8 + 6 * l);

  const std::size_t step = 8 * l;
  for (std::size_t base = 0; base + step <= n; base += step)
  {
    auto* p = reinterpret_cast<float*>(data + base);
    std::size_t j = 0;
    for (; j + 8 <= l; j += 8)
    {
      const __m512 t1 = _mm512_loadu_ps(w1 + 2 * j);
      const __m512 q1 = tmul(_mm512_loadu_ps(p + 2 * (l + j)), t1);
      const __m512 q3 = tmul(_mm512_loadu_ps(p + 2 * (3 * l + j)), t1);
      const __m512 q5 = tmul(_mm512_loadu_ps(p + 2 * (5 * l + j)), t1);
      const __m512 q7 = tmul(_mm512_loadu_ps(p + 2 * (7 * l + j)), t1);

      const __m512 x0 = _mm512_loadu_ps(p + 2 * j);
      const __m512 x2 = _mm512_loadu_ps(p + 2 * (2 * l + j));
      const __m512 x4 = _mm512_loadu_ps(p + 2 * (4 * l + j));
      const __m512 x6 = _mm512_loadu_ps(p + 2 * (6 * l + j));

      const __m512 a0 = _mm512_add_ps(x0, q1);
      const __m512 a1 = _mm512_sub_ps(x0, q1);
      const __m512 a2 = _mm512_add_ps(x2, q3);
      const __m512 a3 = _mm512_sub_ps(x2, q3);
      const __m512 a4 = _mm512_add_ps(x4, q5);
      const __m512 a5 = _mm512_sub_ps(x4, q5);
      const __m512 a6 = _mm512_add_ps(x6, q7);
      const __m512 a7 = _mm512_sub_ps(x6, q7);

      const __m512 t2a = _mm512_loadu_ps(w2a + 2 * j);
      const __m512 t2b = _mm512_loadu_ps(w2b + 2 * j);
      const __m512 r2 = tmul(a2, t2a);
      const __m512 r3 = tmul(a3, t2b);
      const __m512 r6 = tmul(a6, t2a);
      const __m512 r7 = tmul(a7, t2b);

      const __m512 b0 = _mm512_add_ps(a0, r2);
      const __m512 b2 = _mm512_sub_ps(a0, r2);
      const __m512 b1 = _mm512_add_ps(a1, r3);
      const __m512 b3 = _mm512_sub_ps(a1, r3);
      const __m512 b4 = _mm512_add_ps(a4, r6);
      const __m512 b6 = _mm512_sub_ps(a4, r6);
      const __m512 b5 = _mm512_add_ps(a5, r7);
      const __m512 b7 = _mm512_sub_ps(a5, r7);

      const __m512 s4 = tmul(b4, _mm512_loadu_ps(w3a + 2 * j));
      const __m512 s5 = tmul(b5, _mm512_loadu_ps(w3b + 2 * j));
      const __m512 s6 = tmul(b6, _mm512_loadu_ps(w3c + 2 * j));
      const __m512 s7 = tmul(b7, _mm512_loadu_ps(w3d + 2 * j));

      _mm512_storeu_ps(p + 2 * j, _mm512_add_ps(b0, s4));
      _mm512_storeu_ps(p + 2 * (l + j), _mm512_add_ps(b1, s5));
      _mm512_storeu_ps(p + 2 * (2 * l + j), _mm512_add_ps(b2, s6));
      _mm512_storeu_ps(p + 2 * (3 * l + j), _mm512_add_ps(b3, s7));
      _mm512_storeu_ps(p + 2 * (4 * l + j), _mm512_sub_ps(b0, s4));
      _mm512_storeu_ps(p + 2 * (5 * l + j), _mm512_sub_ps(b1, s5));
      _mm512_storeu_ps(p + 2 * (6 * l + j), _mm512_sub_ps(b2, s6));
      _mm512_storeu_ps(p + 2 * (7 * l + j), _mm512_sub_ps(b3, s7));
    }
    if (j < l)
    {
      scalar::fft_radix8_group_tail(data + base, tw8, j, l, Inverse);
    }
  }
}

auto avx512_fft_radix8_stage_cf32(
    std::complex<float>* data,
    const std::complex<float>* tw8,
    std::size_t n,
    std::size_t eighth_m,
    bool inverse) noexcept -> void
{
  if (inverse)
  {
    avx512_fft_radix8_body<true>(data, tw8, n, eighth_m);
  }
  else
  {
    avx512_fft_radix8_body<false>(data, tw8, n, eighth_m);
  }
}

auto avx512_fft_radix4_stage_cf32(
    std::complex<float>* data,
    const std::complex<float>* tw1,
    const std::complex<float>* tw2,
    std::size_t n,
    std::size_t quarter_m,
    bool inverse) noexcept -> void
{
  const std::size_t step = 4 * quarter_m;
  const float* pw1 = reinterpret_cast<const float*>(tw1);
  const float* pw2_a = reinterpret_cast<const float*>(tw2);
  const float* pw2_b = reinterpret_cast<const float*>(tw2 + quarter_m);

  for (std::size_t base = 0; base + step <= n; base += step)
  {
    auto* base_ptr = data + base;
    auto* p0 = reinterpret_cast<float*>(base_ptr);
    auto* p1 = reinterpret_cast<float*>(base_ptr + quarter_m);
    auto* p2 = reinterpret_cast<float*>(base_ptr + 2 * quarter_m);
    auto* p3 = reinterpret_cast<float*>(base_ptr + 3 * quarter_m);

    std::size_t j = 0;
    for (; j + 8 <= quarter_m; j += 8)
    {
      const __m512 x0 = _mm512_loadu_ps(p0 + 2 * j);
      const __m512 x1 = _mm512_loadu_ps(p1 + 2 * j);
      const __m512 x2 = _mm512_loadu_ps(p2 + 2 * j);
      const __m512 x3 = _mm512_loadu_ps(p3 + 2 * j);
      const __m512 w1 = _mm512_loadu_ps(pw1 + 2 * j);
      const __m512 w2a = _mm512_loadu_ps(pw2_a + 2 * j);
      const __m512 w2b = _mm512_loadu_ps(pw2_b + 2 * j);

      const __m512 t0 = inverse ? cconj_mul_avx512(x1, w1) : cmul_avx512(x1, w1);
      const __m512 t1 = inverse ? cconj_mul_avx512(x3, w1) : cmul_avx512(x3, w1);
      const __m512 u0 = _mm512_add_ps(x0, t0);
      const __m512 u1 = _mm512_sub_ps(x0, t0);
      const __m512 u2 = _mm512_add_ps(x2, t1);
      const __m512 u3 = _mm512_sub_ps(x2, t1);

      const __m512 t2 = inverse ? cconj_mul_avx512(u2, w2a) : cmul_avx512(u2, w2a);
      const __m512 t3 = inverse ? cconj_mul_avx512(u3, w2b) : cmul_avx512(u3, w2b);
      _mm512_storeu_ps(p0 + 2 * j, _mm512_add_ps(u0, t2));
      _mm512_storeu_ps(p2 + 2 * j, _mm512_sub_ps(u0, t2));
      _mm512_storeu_ps(p1 + 2 * j, _mm512_add_ps(u1, t3));
      _mm512_storeu_ps(p3 + 2 * j, _mm512_sub_ps(u1, t3));
    }
    scalar::fft_radix4_group_tail(base_ptr, tw1, tw2, j, quarter_m, inverse);
  }
}

// Vectorized odd-radix Stockham stage, k-major. See the AVX2 copy in
// src/simd/target_avx2.cpp for the derivation; the symmetric butterfly itself is
// `scalar::odd_radix_butterfly`. For `sub_len >= 8` each leg is contiguous
// along k, so every step is lane-wise and both loads and stores stay unit-stride.
//
// Out of line on purpose: inlining it into the stage kernel next to the
// radix-2/3/4/5 blocks doubles that kernel and slows the 5-smooth sizes that
// never reach here.
template <std::size_t P>
SIG_NOINLINE auto avx512_fft_stockham_odd_stage(
    const std::complex<float>* src,
    std::complex<float>* dst,
    const std::complex<float>* twiddles,
    std::size_t l,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  constexpr std::size_t H = (P - 1) / 2;
  using consts_t = scalar::odd_radix_consts_t<P>;

  const __m512 swap_neg = inverse
      ? _mm512_setr_ps(-0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f,
                       -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f)
      : _mm512_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f,
                       0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
  const auto* tw_base = reinterpret_cast<const float*>(twiddles);

  for (std::size_t q = 0; q < next_stride; ++q)
  {
    auto* d_base = reinterpret_cast<float*>(dst + q * P * l);
    std::size_t k = 0;
    for (; k + 8 <= l; k += 8)
    {
      __m512 z[P];
      z[0] = _mm512_loadu_ps(reinterpret_cast<const float*>(src + q * l) + 2 * k);
      for (std::size_t j = 1; j < P; ++j)
      {
        const __m512 v = _mm512_loadu_ps(reinterpret_cast<const float*>(src + (q + j * next_stride) * l) + 2 * k);
        const __m512 w = _mm512_loadu_ps(tw_base + 2 * (j - 1) * l + 2 * k);
        z[j] = inverse ? cconj_mul_avx512(v, w) : cmul_avx512(v, w);
      }

      __m512 sum[H + 1];
      __m512 dif[H + 1];
      __m512 total = z[0];
      for (std::size_t j = 1; j <= H; ++j)
      {
        sum[j] = _mm512_add_ps(z[j], z[P - j]);
        dif[j] = _mm512_sub_ps(z[j], z[P - j]);
        total = _mm512_add_ps(total, sum[j]);
      }
      _mm512_storeu_ps(d_base + 2 * k, total);

      for (std::size_t u = 1; u <= H; ++u)
      {
        __m512 r = z[0];
        __m512 q_raw = _mm512_setzero_ps();
        for (std::size_t j = 1; j <= H; ++j)
        {
          const std::size_t m = (j * u) % P;
          const bool lower = (2 * m) < P;
          const std::size_t idx = (lower ? m : P - m) - 1;
          r = _mm512_fmadd_ps(_mm512_set1_ps(consts_t::COS[idx]), sum[j], r);
          const __m512 sv = _mm512_set1_ps(consts_t::SIN[idx]);
          q_raw = lower ? _mm512_fmadd_ps(sv, dif[j], q_raw) : _mm512_fnmadd_ps(sv, dif[j], q_raw);
        }
        // Multiply by sgn * i: swap re/im, then flip the sign of one of them.
        const __m512 rot = _mm512_xor_ps(_mm512_permute_ps(q_raw, 0xB1), swap_neg);
        _mm512_storeu_ps(d_base + 2 * u * l + 2 * k, _mm512_add_ps(r, rot));
        _mm512_storeu_ps(d_base + 2 * (P - u) * l + 2 * k, _mm512_sub_ps(r, rot));
      }
    }
    scalar::fft_stockham_odd_tail<P>(src, dst, twiddles, l, next_stride, k, q, inverse);
  }
}

auto avx512_fft_stockham_stage_cf32(
    const std::complex<float>* src,
    std::complex<float>* dst,
    const std::complex<float>* twiddles,
    std::size_t radix,
    std::size_t sub_len,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  const std::size_t l = sub_len;
  const std::size_t rl = radix * l;

  // The stage template is generic in the radix, so every odd radix with a
  // constant table gets the vectorized path. Leaving 13 out sent lengths with a
  // factor of 13 down the scalar tail: N = 1183 = 7 * 13^2 ran at 79 MSPS where
  // comparable 7- and 11-smooth lengths ran at 400 to 500.
  if (l >= 8 && (radix == 7 || radix == 11 || radix == 13))
  {
    if (radix == 7)
    {
      avx512_fft_stockham_odd_stage<7>(src, dst, twiddles, l, next_stride, inverse);
    }
    else if (radix == 11)
    {
      avx512_fft_stockham_odd_stage<11>(src, dst, twiddles, l, next_stride, inverse);
    }
    else
    {
      avx512_fft_stockham_odd_stage<13>(src, dst, twiddles, l, next_stride, inverse);
    }
    return;
  }

  const auto* tw_base = reinterpret_cast<const float*>(twiddles);
  const __m512i j_sgn_xor = inverse
                                ? _mm512_set_epi32(0, static_cast<int32_t>(0x80000000U), 0, static_cast<int32_t>(0x80000000U),
                                                   0, static_cast<int32_t>(0x80000000U), 0, static_cast<int32_t>(0x80000000U),
                                                   0, static_cast<int32_t>(0x80000000U), 0, static_cast<int32_t>(0x80000000U),
                                                   0, static_cast<int32_t>(0x80000000U), 0, static_cast<int32_t>(0x80000000U))
                                : _mm512_set_epi32(static_cast<int32_t>(0x80000000U), 0, static_cast<int32_t>(0x80000000U), 0,
                                                   static_cast<int32_t>(0x80000000U), 0, static_cast<int32_t>(0x80000000U), 0,
                                                   static_cast<int32_t>(0x80000000U), 0, static_cast<int32_t>(0x80000000U), 0,
                                                   static_cast<int32_t>(0x80000000U), 0, static_cast<int32_t>(0x80000000U), 0);
  const __m512 half_v = _mm512_set1_ps(0.5f);
  const __m512 sin120_v = _mm512_set1_ps(0.86602540378443864676f);
  const __m512 c5_1 = _mm512_set1_ps(0.30901699437494742410f);
  const __m512 c5_2 = _mm512_set1_ps(-0.80901699437494742410f);
  const __m512 s5_1 = _mm512_set1_ps(0.95105651629515357212f);
  const __m512 s5_2 = _mm512_set1_ps(0.58778525229247312917f);

  auto mul_tw = [&](__m512 z, const float* pw) noexcept -> __m512
  {
    const __m512 w = _mm512_loadu_ps(pw);
    return inverse ? cconj_mul_avx512(z, w) : cmul_avx512(z, w);
  };
  auto mul_j_sgn = [&](__m512 v) noexcept -> __m512
  {
    const __m512 sw = _mm512_permute_ps(v, 0xB1);
    return _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(sw), j_sgn_xor));
  };

  for (std::size_t q = 0; q < next_stride; ++q)
  {
    std::size_t k = 0;
    if (l >= 8)
    {
      if (radix == 2)
      {
        const float* s0 = reinterpret_cast<const float*>(src + q * l);
        const float* s1 = reinterpret_cast<const float*>(src + (q + next_stride) * l);
        float* d0 = reinterpret_cast<float*>(dst + q * rl);
        float* d1 = d0 + 2 * l;
        for (; k + 8 <= l; k += 8)
        {
          const __m512 z0 = _mm512_loadu_ps(s0 + 2 * k);
          const __m512 z1 = mul_tw(_mm512_loadu_ps(s1 + 2 * k), tw_base + 2 * k);
          _mm512_storeu_ps(d0 + 2 * k, _mm512_add_ps(z0, z1));
          _mm512_storeu_ps(d1 + 2 * k, _mm512_sub_ps(z0, z1));
        }
      }
      else if (radix == 3)
      {
        const float* s0 = reinterpret_cast<const float*>(src + q * l);
        const float* s1 = reinterpret_cast<const float*>(src + (q + next_stride) * l);
        const float* s2 = reinterpret_cast<const float*>(src + (q + 2 * next_stride) * l);
        const float* tw1 = tw_base;
        const float* tw2 = tw_base + 2 * l;
        float* d0 = reinterpret_cast<float*>(dst + q * rl);
        float* d1 = d0 + 2 * l;
        float* d2 = d0 + 4 * l;
        for (; k + 8 <= l; k += 8)
        {
          const __m512 z0 = _mm512_loadu_ps(s0 + 2 * k);
          const __m512 z1 = mul_tw(_mm512_loadu_ps(s1 + 2 * k), tw1 + 2 * k);
          const __m512 z2 = mul_tw(_mm512_loadu_ps(s2 + 2 * k), tw2 + 2 * k);
          const __m512 sum12 = _mm512_add_ps(z1, z2);
          const __m512 dif12 = _mm512_sub_ps(z1, z2);
          const __m512 center = _mm512_fnmadd_ps(half_v, sum12, z0);
          const __m512 rot = mul_j_sgn(_mm512_mul_ps(sin120_v, dif12));
          _mm512_storeu_ps(d0 + 2 * k, _mm512_add_ps(z0, sum12));
          _mm512_storeu_ps(d1 + 2 * k, _mm512_add_ps(center, rot));
          _mm512_storeu_ps(d2 + 2 * k, _mm512_sub_ps(center, rot));
        }
      }
      else if (radix == 4)
      {
        const float* s0 = reinterpret_cast<const float*>(src + q * l);
        const float* s1 = reinterpret_cast<const float*>(src + (q + next_stride) * l);
        const float* s2 = reinterpret_cast<const float*>(src + (q + 2 * next_stride) * l);
        const float* s3 = reinterpret_cast<const float*>(src + (q + 3 * next_stride) * l);
        const float* tw1 = tw_base;
        const float* tw2 = tw_base + 2 * l;
        const float* tw3 = tw_base + 4 * l;
        float* d0 = reinterpret_cast<float*>(dst + q * rl);
        float* d1 = d0 + 2 * l;
        float* d2 = d0 + 4 * l;
        float* d3 = d0 + 6 * l;
        for (; k + 8 <= l; k += 8)
        {
          const __m512 z0 = _mm512_loadu_ps(s0 + 2 * k);
          const __m512 z1 = mul_tw(_mm512_loadu_ps(s1 + 2 * k), tw1 + 2 * k);
          const __m512 z2 = mul_tw(_mm512_loadu_ps(s2 + 2 * k), tw2 + 2 * k);
          const __m512 z3 = mul_tw(_mm512_loadu_ps(s3 + 2 * k), tw3 + 2 * k);
          const __m512 a0 = _mm512_add_ps(z0, z2);
          const __m512 a1 = _mm512_sub_ps(z0, z2);
          const __m512 a2 = _mm512_add_ps(z1, z3);
          const __m512 t3 = mul_j_sgn(_mm512_sub_ps(z1, z3));
          _mm512_storeu_ps(d0 + 2 * k, _mm512_add_ps(a0, a2));
          _mm512_storeu_ps(d1 + 2 * k, _mm512_add_ps(a1, t3));
          _mm512_storeu_ps(d2 + 2 * k, _mm512_sub_ps(a0, a2));
          _mm512_storeu_ps(d3 + 2 * k, _mm512_sub_ps(a1, t3));
        }
      }
      else if (radix == 5)
      {
        const float* s0 = reinterpret_cast<const float*>(src + q * l);
        const float* s1 = reinterpret_cast<const float*>(src + (q + next_stride) * l);
        const float* s2 = reinterpret_cast<const float*>(src + (q + 2 * next_stride) * l);
        const float* s3 = reinterpret_cast<const float*>(src + (q + 3 * next_stride) * l);
        const float* s4 = reinterpret_cast<const float*>(src + (q + 4 * next_stride) * l);
        const float* tw1 = tw_base;
        const float* tw2 = tw_base + 2 * l;
        const float* tw3 = tw_base + 4 * l;
        const float* tw4 = tw_base + 6 * l;
        float* d0 = reinterpret_cast<float*>(dst + q * rl);
        float* d1 = d0 + 2 * l;
        float* d2 = d0 + 4 * l;
        float* d3 = d0 + 6 * l;
        float* d4 = d0 + 8 * l;
        for (; k + 8 <= l; k += 8)
        {
          const __m512 z0 = _mm512_loadu_ps(s0 + 2 * k);
          const __m512 z1 = mul_tw(_mm512_loadu_ps(s1 + 2 * k), tw1 + 2 * k);
          const __m512 z2 = mul_tw(_mm512_loadu_ps(s2 + 2 * k), tw2 + 2 * k);
          const __m512 z3 = mul_tw(_mm512_loadu_ps(s3 + 2 * k), tw3 + 2 * k);
          const __m512 z4 = mul_tw(_mm512_loadu_ps(s4 + 2 * k), tw4 + 2 * k);
          const __m512 s14 = _mm512_add_ps(z1, z4);
          const __m512 s23 = _mm512_add_ps(z2, z3);
          const __m512 d14 = _mm512_sub_ps(z1, z4);
          const __m512 d23 = _mm512_sub_ps(z2, z3);
          const __m512 r1 = _mm512_add_ps(z0, _mm512_fmadd_ps(c5_1, s14, _mm512_mul_ps(c5_2, s23)));
          const __m512 r2 = _mm512_add_ps(z0, _mm512_fmadd_ps(c5_2, s14, _mm512_mul_ps(c5_1, s23)));
          const __m512 q1 = mul_j_sgn(_mm512_fmadd_ps(s5_1, d14, _mm512_mul_ps(s5_2, d23)));
          const __m512 q2 = mul_j_sgn(_mm512_fmsub_ps(s5_2, d14, _mm512_mul_ps(s5_1, d23)));
          _mm512_storeu_ps(d0 + 2 * k, _mm512_add_ps(z0, _mm512_add_ps(s14, s23)));
          _mm512_storeu_ps(d1 + 2 * k, _mm512_add_ps(r1, q1));
          _mm512_storeu_ps(d2 + 2 * k, _mm512_add_ps(r2, q2));
          _mm512_storeu_ps(d3 + 2 * k, _mm512_sub_ps(r2, q2));
          _mm512_storeu_ps(d4 + 2 * k, _mm512_sub_ps(r1, q1));
        }
      }
    }
    scalar::fft_stockham_tail(src, dst, twiddles, radix, l, next_stride, k, q, inverse);
  }
}

auto avx512_viterbi_acs_i16(
    const int16_t* prev,
    const int8_t* sym_lut16,
    const uint8_t* lo_u0,
    const uint8_t* hi_u0,
    const uint8_t* lo_u1,
    const uint8_t* hi_u1,
    int16_t* next,
    uint8_t* dec,
    std::size_t half) noexcept -> void
{
  const std::size_t j = acs_i16_avx2(prev, sym_lut16, lo_u0, hi_u0, lo_u1, hi_u1, next, dec, half);
  scalar::viterbi_acs_tail(prev, sym_lut16, lo_u0, hi_u0, lo_u1, hi_u1, next, dec, j, half);
}

auto avx512_crc32_ieee(uint32_t state, const uint8_t* data, std::size_t len) noexcept -> uint32_t
{
#if defined(__PCLMUL__) && defined(__SSE4_1__)
  return crc32_ieee_clmul(state, data, len);
#else
  return scalar::crc32_ref_scalar<0xEDB88320U>(state, data, len);
#endif
}

auto avx512_crc32c(uint32_t state, const uint8_t* data, std::size_t len) noexcept -> uint32_t
{
#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
  return crc32c_sse42(state, data, len);
#else
  return scalar::crc32_ref_scalar<0x82F63B78U>(state, data, len);
#endif
}

auto avx512_ldpc_qc_layer_f32(
    float* post_rot,
    float* c2v_base,
    std::size_t deg,
    std::size_t z,
    float norm_factor,
    float offset_beta) noexcept -> void
{
  const __m512 v_inf = _mm512_set1_ps(1.0e9f);
  const __m512i v_abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
  const __m512i v_sign_mask = _mm512_set1_epi32(static_cast<int32_t>(0x80000000U));
  const __m512 v_alpha = _mm512_set1_ps(norm_factor);
  const __m512 v_beta = _mm512_set1_ps(offset_beta);
  const __m512 v_zero = _mm512_setzero_ps();
  const __m512 v_cap32 = _mm512_set1_ps(32.0f);
  const __m512 v_cap64 = _mm512_set1_ps(64.0f);
  const __m512 v_ncap64 = _mm512_set1_ps(-64.0f);

  std::size_t k = 0;
  for (; k + 16 <= z; k += 16)
  {
    __m512 min1 = v_inf;
    __m512 min2 = v_inf;
    __m512i min1_idx = _mm512_setzero_si512();
    __m512i row_sign = _mm512_setzero_si512();

    for (std::size_t j = 0; j < deg; ++j)
    {
      const std::size_t idx = j * z + k;
      const __m512 q = _mm512_sub_ps(_mm512_loadu_ps(post_rot + idx), _mm512_loadu_ps(c2v_base + idx));
      _mm512_storeu_ps(post_rot + idx, q);

      const __m512i qi = _mm512_castps_si512(q);
      row_sign = _mm512_xor_si512(row_sign, _mm512_and_si512(qi, v_sign_mask));
      const __m512 mag = _mm512_castsi512_ps(_mm512_and_si512(qi, v_abs_mask));

      const __mmask16 lt1 = _mm512_cmp_ps_mask(mag, min1, _CMP_LT_OQ);
      const __mmask16 lt2 = _mm512_cmp_ps_mask(mag, min2, _CMP_LT_OQ);
      min2 = _mm512_mask_mov_ps(_mm512_mask_mov_ps(min2, lt2, mag), lt1, min1);
      min1 = _mm512_mask_mov_ps(min1, lt1, mag);
      min1_idx = _mm512_mask_mov_epi32(min1_idx, lt1, _mm512_set1_epi32(static_cast<int32_t>(j)));
    }

    for (std::size_t j = 0; j < deg; ++j)
    {
      const std::size_t idx = j * z + k;
      const __m512 q = _mm512_loadu_ps(post_rot + idx);
      const __mmask16 is_min1 = _mm512_cmpeq_epi32_mask(min1_idx, _mm512_set1_epi32(static_cast<int32_t>(j)));
      const __m512 raw_mag = _mm512_mask_mov_ps(min1, is_min1, min2);
      const __m512 scaled = _mm512_min_ps(_mm512_max_ps(_mm512_fmsub_ps(v_alpha, raw_mag, v_beta), v_zero), v_cap32);
      const __m512i ext_sign = _mm512_xor_si512(row_sign, _mm512_and_si512(_mm512_castps_si512(q), v_sign_mask));
      const __m512 r_new = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(scaled), ext_sign));
      _mm512_storeu_ps(c2v_base + idx, r_new);
      const __m512 post_new = _mm512_max_ps(_mm512_min_ps(_mm512_add_ps(q, r_new), v_cap64), v_ncap64);
      _mm512_storeu_ps(post_rot + idx, post_new);
    }
  }
  scalar::ldpc_qc_layer_tail(post_rot, c2v_base, deg, z, k, norm_factor, offset_beta);
}

auto avx512_turbo_lte_siso_f32(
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
  scalar::turbo_lte_siso_scalar(sys, apriori, par, tail6, k, ext_scale, exact_log_map, alpha_scratch, ext_out, app_out);
}


auto avx512_polar_f_minsum_f32(
    const float* parent,
    float* child,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_f_minsum_generic(parent, child, half, count);
}

auto avx512_polar_g_step_f32(
    const float* parent,
    const uint8_t* left_psum,
    float* child,
    uint8_t* parent_psum,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_g_step_generic(parent, left_psum, child, parent_psum, half, count);
}

auto avx512_polar_node_metrics_f32(
    const float* llr,
    std::size_t len,
    float* p0_out,
    float* p1_out) noexcept -> void
{
  polar_node_metrics_generic(llr, len, p0_out, p1_out);
}

auto avx512_polar_hard_decide_f32(
    const float* llr,
    uint8_t* psum,
    float* mag,
    std::size_t len) noexcept -> uint32_t
{
  return polar_hard_decide_generic(llr, psum, mag, len);
}

auto avx512_polar_psum_combine_u8(
    const uint8_t* child,
    uint8_t* parent,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_psum_combine_generic(child, parent, half, count);
}

auto avx512_polar_transform_u8(uint8_t* bits, std::size_t n) noexcept -> void
{
  polar_transform_bytes_generic(bits, n);
}


auto avx512_fft_bitrev_radix4_cf32(
    const std::complex<float>* in,
    std::complex<float>* out,
    const uint32_t* bitrev4,
    std::size_t n,
    bool inverse) noexcept -> void
{
  fft_bitrev_radix4_avx2(in, out, bitrev4, n, inverse);
}

auto avx512_fft_stockham_l1_cf32(
    const std::complex<float>* src,
    std::complex<float>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_l1_avx2(src, dst, radix, next_stride, inverse);
}


auto avx512_polar_batch_hard_u8(const float* llr, uint8_t* psum, std::size_t count) noexcept -> void
{
  polar_batch_hard_generic(llr, psum, count);
}

auto avx512_polar_batch_llr_sum_f32(const float* llr, std::size_t len, std::size_t batch, float* sums) noexcept -> void
{
  polar_batch_llr_sum_generic(llr, len, batch, sums);
}

auto avx512_polar_batch_spc_u8(
    const float* llr,
    uint8_t* psum,
    std::size_t len,
    std::size_t batch,
    uint8_t* parity,
    uint32_t* argmin) noexcept -> void
{
  polar_batch_spc_generic(llr, psum, len, batch, parity, argmin);
}

auto avx512_polar_batch_transform_u8(uint8_t* bits, std::size_t n, std::size_t batch) noexcept -> void
{
  polar_batch_transform_generic(bits, n, batch);
}

auto avx512_polar_batch_interleave_f32(
    const float* src,
    std::size_t src_stride,
    float* dst,
    std::size_t n,
    std::size_t batch,
    std::size_t rows) noexcept -> void
{
#if defined(__AVX2__)
  if (batch == 8 && rows == 8)
  {
    polar_batch_interleave_avx2(src, src_stride, dst, n);
    return;
  }
#endif
  polar_batch_interleave_generic(src, src_stride, dst, 0, n, batch, rows);
}

// Composed from this target's own dot and energy, which are hand-written
// intrinsics: two sweeps of a window that fits in L1 cost far less than the
// second dispatch they replace. A single fused sweep written generically
// measured 4.3 ns per tap against these two at 0.2, because the real-imaginary
// swap a complex dot needs is a shuffle the vectorizer will not produce from an
// index expression -- which is what cmul_avx512 exists to spell.
auto avx512_adaptive_fir_eval_cf32(
    const std::complex<float>* win,
    const std::complex<float>* weights,
    std::size_t n,
    std::complex<float>* y_out,
    float* energy_out) noexcept -> void
{
  *y_out = avx512_dot_cf32(win, weights, n);
  *energy_out = avx512_energy_cf32(win, n);
}

auto avx512_fir_block_cf32(
    const std::complex<float>* in,
    const float* taps_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t in_stride,
    std::size_t out_stride,
    std::complex<float>* out) noexcept -> void
{
  fir_block_cf32_generic(in, taps_dup, n_taps, count, in_stride, out_stride, out);
}

auto avx512_fir_block_gather_cf32(
    const std::complex<float>* const* windows,
    const float* bank_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t arm_stride,
    std::complex<float>* out) noexcept -> void
{
  fir_block_gather_cf32_generic(windows, bank_dup, n_taps, count, arm_stride, out);
}

auto avx512_fir_block_f32(
    const float* in,
    const float* taps,
    std::size_t n_taps,
    std::size_t count,
    std::size_t in_stride,
    std::size_t out_stride,
    float* out) noexcept -> void
{
  fir_block_f32_generic(in, taps, n_taps, count, in_stride, out_stride, out);
}

auto avx512_resamp_arb_block_cf32(
    const std::complex<float>* in,
    const float* bank_rev,
    const float* diff_rev,
    const uint32_t* pos,
    const uint32_t* arm,
    const float* frac,
    std::size_t count,
    std::size_t taps,
    bool interpolated,
    std::complex<float>* out) noexcept -> void
{
  resamp_arb_block_generic(in, bank_rev, diff_rev, pos, arm, frac, count, taps, interpolated, out);
}

auto avx512_turbo_lte_siso_batch_i16(
    const int16_t* sys,
    const int16_t* apriori,
    const int16_t* par,
    const int16_t* tail6,
    std::size_t k,
    std::size_t batch,
    int16_t* alpha_scratch,
    int16_t* ext_out,
    int16_t* app_out,
    const sig::simd::turbo_window_bounds_t* bounds) noexcept -> void
{
  turbo_lte_siso_batch_i16_generic(sys, apriori, par, tail6, k, batch, alpha_scratch, ext_out, app_out, bounds);
}

auto avx512_turbo_lte_siso_batch_f32(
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
  turbo_lte_siso_batch_generic(sys, apriori, par, tail6, k, batch, ext_scale, exact_log_map, alpha_scratch, ext_out, app_out);
}

const target_table_t AVX512_TABLE = {
    arch_e::avx512,
    "avx512",
    avx512_complex_mul_cf32,
    avx512_complex_conj_mul_cf32,
    avx512_complex_mag_sq_cf32,
    avx512_complex_scale_cf32,
    avx512_apply_window_cf32,
    avx512_apply_window_f32,
    avx512_dot_f32,
    avx512_dot_cf32_f32,
    avx512_dot_cf32,
    avx512_dot_conj_cf32,
    avx512_energy_f32,
    avx512_energy_cf32,
    avx512_deinterleave_cf32,
    avx512_interleave_cf32,
    avx512_ci16_to_cf32,
    avx512_cf32_to_ci16,
    avx512_cu8_to_cf32,
    avx512_quantize_llr8_f32,
    avx512_llr8_sat_add,
    avx512_nco_mix_cf32,
    avx512_fft_radix4_first_cf32,
    avx512_fft_radix2_stage_cf32,
    avx512_fft_radix4_stage_cf32,
    avx512_fft_radix8_stage_cf32,
    avx512_fft_stockham_stage_cf32,
    avx512_viterbi_acs_i16,
    avx512_crc32_ieee,
    avx512_crc32c,
    avx512_ldpc_qc_layer_f32,
    avx512_turbo_lte_siso_f32,
    avx512_polar_f_minsum_f32,
    avx512_polar_g_step_f32,
    avx512_polar_node_metrics_f32,
    avx512_polar_hard_decide_f32,
    avx512_polar_psum_combine_u8,
    avx512_polar_transform_u8,
    avx512_fft_bitrev_radix4_cf32,
    avx512_fft_stockham_l1_cf32,
    avx512_polar_batch_hard_u8,
    avx512_polar_batch_llr_sum_f32,
    avx512_polar_batch_spc_u8,
    avx512_polar_batch_transform_u8,
    avx512_polar_batch_interleave_f32,
    avx512_turbo_lte_siso_batch_f32,
    avx512_turbo_lte_siso_batch_i16,
    avx512_adaptive_fir_eval_cf32,
    avx512_fir_block_cf32,
    avx512_fir_block_gather_cf32,
    avx512_fir_block_f32,
    avx512_resamp_arb_block_cf32,
    true,
};

} // namespace

auto get_avx512_table() noexcept -> const target_table_t&
{
  return AVX512_TABLE;
}

} // namespace sig::simd::detail
