// SPDX-License-Identifier: MIT
#include "simd/target_table.hpp"
#include "simd/x86_fec_kernels.hpp"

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
    avx512_viterbi_acs_i16,
    avx512_crc32_ieee,
    avx512_crc32c,
};

} // namespace

auto get_avx512_table() noexcept -> const target_table_t&
{
  return AVX512_TABLE;
}

} // namespace sig::simd::detail
