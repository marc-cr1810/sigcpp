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

SIG_ALWAYS_INLINE auto hsum256_ps(__m256 v) noexcept -> float
{
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(sum);
  sum = _mm_add_ps(sum, shuf);
  shuf = _mm_movehl_ps(shuf, sum);
  sum = _mm_add_ss(sum, shuf);
  return _mm_cvtss_f32(sum);
}

// 4 complex samples per ymm register:
// even lanes: a_r*b_r - a_i*b_i, odd lanes: a_r*b_i + a_i*b_r.
SIG_ALWAYS_INLINE auto cmul_avx2(__m256 a, __m256 b) noexcept -> __m256
{
  const __m256 a_re = _mm256_moveldup_ps(a);
  const __m256 a_im = _mm256_movehdup_ps(a);
  const __m256 b_sw = _mm256_permute_ps(b, 0xB1);
  return _mm256_fmaddsub_ps(a_re, b, _mm256_mul_ps(a_im, b_sw));
}

// Conjugate multiply a * conj(b):
// even lanes: b_r*a_r + b_i*a_i, odd lanes: b_r*a_i - b_i*a_r.
SIG_ALWAYS_INLINE auto cconj_mul_avx2(__m256 a, __m256 b) noexcept -> __m256
{
  const __m256 b_re = _mm256_moveldup_ps(b);
  const __m256 b_im = _mm256_movehdup_ps(b);
  const __m256 a_sw = _mm256_permute_ps(a, 0xB1);
  return _mm256_fmsubadd_ps(b_re, a, _mm256_mul_ps(b_im, a_sw));
}

auto avx2_complex_mul_cf32(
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
    const __m256 p0 = cmul_avx2(_mm256_loadu_ps(pa + 2 * k), _mm256_loadu_ps(pb + 2 * k));
    const __m256 p1 = cmul_avx2(_mm256_loadu_ps(pa + 2 * k + 8), _mm256_loadu_ps(pb + 2 * k + 8));
    _mm256_storeu_ps(po + 2 * k, p0);
    _mm256_storeu_ps(po + 2 * k + 8, p1);
  }
  for (; k + 4 <= n; k += 4)
  {
    _mm256_storeu_ps(po + 2 * k, cmul_avx2(_mm256_loadu_ps(pa + 2 * k), _mm256_loadu_ps(pb + 2 * k)));
  }
  scalar::complex_mul_tail(a, b, out, k, n);
}

auto avx2_complex_conj_mul_cf32(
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
    const __m256 p0 = cconj_mul_avx2(_mm256_loadu_ps(pa + 2 * k), _mm256_loadu_ps(pb + 2 * k));
    const __m256 p1 = cconj_mul_avx2(_mm256_loadu_ps(pa + 2 * k + 8), _mm256_loadu_ps(pb + 2 * k + 8));
    _mm256_storeu_ps(po + 2 * k, p0);
    _mm256_storeu_ps(po + 2 * k + 8, p1);
  }
  for (; k + 4 <= n; k += 4)
  {
    _mm256_storeu_ps(po + 2 * k, cconj_mul_avx2(_mm256_loadu_ps(pa + 2 * k), _mm256_loadu_ps(pb + 2 * k)));
  }
  scalar::complex_conj_mul_tail(a, b, out, k, n);
}

auto avx2_complex_mag_sq_cf32(
    const std::complex<float>* in,
    float* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    const __m256 v0 = _mm256_loadu_ps(pin + 2 * k);
    const __m256 v1 = _mm256_loadu_ps(pin + 2 * k + 8);
    const __m256 h = _mm256_hadd_ps(_mm256_mul_ps(v0, v0), _mm256_mul_ps(v1, v1));
    const __m256 ordered = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(h), 0xD8));
    _mm256_storeu_ps(out + k, ordered);
  }
  for (; k < n; ++k)
  {
    out[k] = in[k].real() * in[k].real() + in[k].imag() * in[k].imag();
  }
}

auto avx2_complex_scale_cf32(
    const std::complex<float>* in,
    float gain,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  auto* po = reinterpret_cast<float*>(out);
  const __m256 vg = _mm256_set1_ps(gain);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    _mm256_storeu_ps(po + 2 * k, _mm256_mul_ps(_mm256_loadu_ps(pin + 2 * k), vg));
  }
  for (; k < n; ++k)
  {
    out[k] = {in[k].real() * gain, in[k].imag() * gain};
  }
}

auto avx2_apply_window_cf32(
    const std::complex<float>* in,
    const float* win,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  auto* po = reinterpret_cast<float*>(out);
  const __m256i idx_lo = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
  const __m256i idx_hi = _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    const __m256 w = _mm256_loadu_ps(win + k);
    const __m256 w0 = _mm256_permutevar8x32_ps(w, idx_lo);
    const __m256 w1 = _mm256_permutevar8x32_ps(w, idx_hi);
    _mm256_storeu_ps(po + 2 * k, _mm256_mul_ps(_mm256_loadu_ps(pin + 2 * k), w0));
    _mm256_storeu_ps(po + 2 * k + 8, _mm256_mul_ps(_mm256_loadu_ps(pin + 2 * k + 8), w1));
  }
  for (; k < n; ++k)
  {
    out[k] = {in[k].real() * win[k], in[k].imag() * win[k]};
  }
}

auto avx2_apply_window_f32(
    const float* in,
    const float* win,
    float* out,
    std::size_t n) noexcept -> void
{
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    _mm256_storeu_ps(out + k, _mm256_mul_ps(_mm256_loadu_ps(in + k), _mm256_loadu_ps(win + k)));
  }
  for (; k < n; ++k)
  {
    out[k] = in[k] * win[k];
  }
}

// Four independent FMA accumulators saturate dual FMA ports despite 4-cycle FMA latency.
auto avx2_dot_f32(
    const float* a,
    const float* b,
    std::size_t n) noexcept -> float
{
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  std::size_t k = 0;
  for (; k + 32 <= n; k += 32)
  {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 0), _mm256_loadu_ps(b + k + 0), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 16), _mm256_loadu_ps(b + k + 16), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 24), _mm256_loadu_ps(b + k + 24), acc3);
  }
  for (; k + 8 <= n; k += 8)
  {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
  }
  float sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
  for (; k < n; ++k)
  {
    sum += a[k] * b[k];
  }
  return sum;
}

auto avx2_dot_cf32_f32(
    const std::complex<float>* iq,
    const float* taps,
    std::size_t n) noexcept -> std::complex<float>
{
  const auto* piq = reinterpret_cast<const float*>(iq);
  const __m256i idx_lo = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
  const __m256i idx_hi = _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7);
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    const __m256 h = _mm256_loadu_ps(taps + k);
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(piq + 2 * k), _mm256_permutevar8x32_ps(h, idx_lo), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(piq + 2 * k + 8), _mm256_permutevar8x32_ps(h, idx_hi), acc1);
  }
  const __m256 total = _mm256_add_ps(acc0, acc1);
  const __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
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

auto avx2_dot_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::size_t n) noexcept -> std::complex<float>
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    acc0 = _mm256_add_ps(acc0, cmul_avx2(_mm256_loadu_ps(pa + 2 * k), _mm256_loadu_ps(pb + 2 * k)));
    acc1 = _mm256_add_ps(acc1, cmul_avx2(_mm256_loadu_ps(pa + 2 * k + 8), _mm256_loadu_ps(pb + 2 * k + 8)));
  }
  for (; k + 4 <= n; k += 4)
  {
    acc0 = _mm256_add_ps(acc0, cmul_avx2(_mm256_loadu_ps(pa + 2 * k), _mm256_loadu_ps(pb + 2 * k)));
  }
  const __m256 total = _mm256_add_ps(acc0, acc1);
  const __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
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

auto avx2_dot_conj_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::size_t n) noexcept -> std::complex<float>
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    acc0 = _mm256_add_ps(acc0, cconj_mul_avx2(_mm256_loadu_ps(pa + 2 * k), _mm256_loadu_ps(pb + 2 * k)));
    acc1 = _mm256_add_ps(acc1, cconj_mul_avx2(_mm256_loadu_ps(pa + 2 * k + 8), _mm256_loadu_ps(pb + 2 * k + 8)));
  }
  for (; k + 4 <= n; k += 4)
  {
    acc0 = _mm256_add_ps(acc0, cconj_mul_avx2(_mm256_loadu_ps(pa + 2 * k), _mm256_loadu_ps(pb + 2 * k)));
  }
  const __m256 total = _mm256_add_ps(acc0, acc1);
  const __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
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

auto avx2_energy_f32(const float* in, std::size_t n) noexcept -> float
{
  return avx2_dot_f32(in, in, n);
}

auto avx2_energy_cf32(const std::complex<float>* in, std::size_t n) noexcept -> float
{
  const auto* p = reinterpret_cast<const float*>(in);
  return avx2_dot_f32(p, p, 2 * n);
}

auto avx2_deinterleave_cf32(
    const std::complex<float>* in,
    float* out_i,
    float* out_q,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    const __m256 v0 = _mm256_loadu_ps(pin + 2 * k);
    const __m256 v1 = _mm256_loadu_ps(pin + 2 * k + 8);
    const __m256 ui = _mm256_shuffle_ps(v0, v1, 0x88);
    const __m256 uq = _mm256_shuffle_ps(v0, v1, 0xDD);
    _mm256_storeu_ps(out_i + k, _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(ui), 0xD8)));
    _mm256_storeu_ps(out_q + k, _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(uq), 0xD8)));
  }
  for (; k < n; ++k)
  {
    out_i[k] = in[k].real();
    out_q[k] = in[k].imag();
  }
}

auto avx2_interleave_cf32(
    const float* in_i,
    const float* in_q,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  auto* po = reinterpret_cast<float*>(out);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    const __m256 vi = _mm256_loadu_ps(in_i + k);
    const __m256 vq = _mm256_loadu_ps(in_q + k);
    const __m256 lo = _mm256_unpacklo_ps(vi, vq);
    const __m256 hi = _mm256_unpackhi_ps(vi, vq);
    _mm256_storeu_ps(po + 2 * k, _mm256_permute2f128_ps(lo, hi, 0x20));
    _mm256_storeu_ps(po + 2 * k + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
  }
  for (; k < n; ++k)
  {
    out[k] = {in_i[k], in_q[k]};
  }
}

auto avx2_ci16_to_cf32(
    const iq16_t* in,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const int16_t*>(in);
  auto* po = reinterpret_cast<float*>(out);
  const __m256 scale = _mm256_set1_ps(1.0f / 32768.0f);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + 2 * k));
    const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + 2 * k + 8));
    _mm256_storeu_ps(po + 2 * k, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(raw0)), scale));
    _mm256_storeu_ps(po + 2 * k + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(raw1)), scale));
  }
  for (; k < n; ++k)
  {
    out[k] = in[k].to_cf32();
  }
}

auto avx2_cf32_to_ci16(
    const std::complex<float>* in,
    iq16_t* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  auto* po = reinterpret_cast<int16_t*>(out);
  const __m256 scale = _mm256_set1_ps(32768.0f);
  const __m256 vmin = _mm256_set1_ps(-32768.0f);
  const __m256 vmax = _mm256_set1_ps(32767.0f);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    const __m256 f0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(pin + 2 * k), scale), vmin), vmax);
    const __m256 f1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(pin + 2 * k + 8), scale), vmin), vmax);
    const __m256i packed = _mm256_packs_epi32(_mm256_cvtps_epi32(f0), _mm256_cvtps_epi32(f1));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(po + 2 * k), _mm256_permute4x64_epi64(packed, 0xD8));
  }
  for (; k < n; ++k)
  {
    const float sr = std::clamp(in[k].real() * 32768.0f, -32768.0f, 32767.0f);
    const float si = std::clamp(in[k].imag() * 32768.0f, -32768.0f, 32767.0f);
    out[k] = {static_cast<int16_t>(std::lrintf(sr)), static_cast<int16_t>(std::lrintf(si))};
  }
}

auto avx2_cu8_to_cf32(
    const iqu8_t* in,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const uint8_t*>(in);
  auto* po = reinterpret_cast<float*>(out);
  const __m256 scale = _mm256_set1_ps(1.0f / 127.5f);
  const __m256 bias = _mm256_set1_ps(-1.0f);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + 2 * k));
    const __m256i lo32 = _mm256_cvtepu8_epi32(raw);
    const __m256i hi32 = _mm256_cvtepu8_epi32(_mm_srli_si128(raw, 8));
    _mm256_storeu_ps(po + 2 * k, _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo32), scale, bias));
    _mm256_storeu_ps(po + 2 * k + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi32), scale, bias));
  }
  for (; k < n; ++k)
  {
    out[k] = in[k].to_cf32();
  }
}

auto avx2_quantize_llr8_f32(
    const float* in,
    float scale,
    llr8_t* out,
    std::size_t n) noexcept -> void
{
  auto* po = reinterpret_cast<int8_t*>(out);
  const __m256 vscale = _mm256_set1_ps(scale);
  const __m256 vmin = _mm256_set1_ps(-127.0f);
  const __m256 vmax = _mm256_set1_ps(127.0f);
  std::size_t k = 0;
  for (; k + 32 <= n; k += 32)
  {
    const __m256 f0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(in + k + 0), vscale), vmin), vmax);
    const __m256 f1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(in + k + 8), vscale), vmin), vmax);
    const __m256 f2 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(in + k + 16), vscale), vmin), vmax);
    const __m256 f3 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(in + k + 24), vscale), vmin), vmax);
    const __m256i p16_0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(f0), _mm256_cvtps_epi32(f1)), 0xD8);
    const __m256i p16_1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(f2), _mm256_cvtps_epi32(f3)), 0xD8);
    const __m256i p8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p16_0, p16_1), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(po + k), p8);
  }
  for (; k < n; ++k)
  {
    const float s = std::clamp(in[k] * scale, -127.0f, 127.0f);
    out[k] = llr8_t{static_cast<int32_t>(std::lrintf(s))};
  }
}

auto avx2_llr8_sat_add(
    const llr8_t* a,
    const llr8_t* b,
    llr8_t* out,
    std::size_t n) noexcept -> void
{
  const auto* pa = reinterpret_cast<const int8_t*>(a);
  const auto* pb = reinterpret_cast<const int8_t*>(b);
  auto* po = reinterpret_cast<int8_t*>(out);
  const __m256i floor_m127 = _mm256_set1_epi8(-127);
  std::size_t k = 0;
  for (; k + 32 <= n; k += 32)
  {
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + k));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + k));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(po + k), _mm256_max_epi8(_mm256_adds_epi8(va, vb), floor_m127));
  }
  for (; k < n; ++k)
  {
    out[k] = llr8_t::sat_add(a[k], b[k]);
  }
}

auto avx2_nco_mix_cf32(
    const std::complex<float>* in_nullable,
    std::complex<float>* out,
    std::size_t n,
    uint64_t& phase_inout,
    uint64_t phase_inc,
    float sign) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in_nullable);
  auto* po = reinterpret_cast<float*>(out);

  const __m256 v_phase_scale = _mm256_set1_ps(PI<float> / 2147483648.0f);
  const __m256 v_inv_pio2 = _mm256_set1_ps(0.63661977236758134308f);
  const __m256 v_pio2_hi = _mm256_set1_ps(1.57079625129699707031f);
  const __m256 v_pio2_lo = _mm256_set1_ps(7.54978941586159635335e-8f);
  const __m256 v_s4 = _mm256_set1_ps(0.00000275573192239859f);
  const __m256 v_s3 = _mm256_set1_ps(-0.00019841270113829523f);
  const __m256 v_s2 = _mm256_set1_ps(0.00833333376795053482f);
  const __m256 v_s1 = _mm256_set1_ps(-0.16666667163372039795f);
  const __m256 v_c4 = _mm256_set1_ps(0.00002480158728947673f);
  const __m256 v_c3 = _mm256_set1_ps(-0.00138888892251998186f);
  const __m256 v_c2 = _mm256_set1_ps(0.04166666790843010000f);
  const __m256 v_c1 = _mm256_set1_ps(-0.5f);
  const __m256 v_one = _mm256_set1_ps(1.0f);
  const __m256i v_one_i32 = _mm256_set1_epi32(1);
  const __m256i v_sign_mask = _mm256_set1_epi32(static_cast<int32_t>(0x80000000U));
  const __m256i v_nco_sign = _mm256_set1_epi32(sign < 0.0f ? static_cast<int32_t>(0x80000000U) : 0);

  uint64_t p = phase_inout;
  __m256i p_lo = _mm256_set_epi64x(
      static_cast<int64_t>(p + 3ULL * phase_inc),
      static_cast<int64_t>(p + 2ULL * phase_inc),
      static_cast<int64_t>(p + 1ULL * phase_inc),
      static_cast<int64_t>(p));
  __m256i p_hi = _mm256_set_epi64x(
      static_cast<int64_t>(p + 7ULL * phase_inc),
      static_cast<int64_t>(p + 6ULL * phase_inc),
      static_cast<int64_t>(p + 5ULL * phase_inc),
      static_cast<int64_t>(p + 4ULL * phase_inc));
  const __m256i step8 = _mm256_set1_epi64x(static_cast<int64_t>(8ULL * phase_inc));

  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    const __m256 shuf = _mm256_shuffle_ps(_mm256_castsi256_ps(p_lo), _mm256_castsi256_ps(p_hi), 0xDD);
    const __m256i top_i32 = _mm256_permute4x64_epi64(_mm256_castps_si256(shuf), 0xD8);
    p_lo = _mm256_add_epi64(p_lo, step8);
    p_hi = _mm256_add_epi64(p_hi, step8);

    const __m256 rad = _mm256_mul_ps(_mm256_cvtepi32_ps(top_i32), v_phase_scale);
    const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(rad, v_inv_pio2));
    const __m256 qf = _mm256_cvtepi32_ps(q);
    const __m256 r = _mm256_fnmadd_ps(qf, v_pio2_lo, _mm256_fnmadd_ps(qf, v_pio2_hi, rad));
    const __m256 r2 = _mm256_mul_ps(r, r);

    __m256 sp = _mm256_fmadd_ps(r2, v_s4, v_s3);
    sp = _mm256_fmadd_ps(r2, sp, v_s2);
    sp = _mm256_fmadd_ps(r2, sp, v_s1);
    const __m256 s = _mm256_fmadd_ps(_mm256_mul_ps(r, r2), sp, r);

    __m256 cp = _mm256_fmadd_ps(r2, v_c4, v_c3);
    cp = _mm256_fmadd_ps(r2, cp, v_c2);
    cp = _mm256_fmadd_ps(r2, cp, v_c1);
    const __m256 c = _mm256_fmadd_ps(r2, cp, v_one);

    const __m256 swap_mask = _mm256_castsi256_ps(_mm256_slli_epi32(q, 31));
    const __m256 sin_base = _mm256_blendv_ps(s, c, swap_mask);
    const __m256 cos_base = _mm256_blendv_ps(c, s, swap_mask);

    const __m256 sin_sign = _mm256_castsi256_ps(_mm256_xor_si256(_mm256_and_si256(_mm256_slli_epi32(q, 30), v_sign_mask), v_nco_sign));
    const __m256 cos_sign = _mm256_castsi256_ps(_mm256_and_si256(_mm256_slli_epi32(_mm256_add_epi32(q, v_one_i32), 30), v_sign_mask));

    const __m256 vsin = _mm256_xor_ps(sin_base, sin_sign);
    const __m256 vcos = _mm256_xor_ps(cos_base, cos_sign);

    const __m256 lo = _mm256_unpacklo_ps(vcos, vsin);
    const __m256 hi = _mm256_unpackhi_ps(vcos, vsin);
    const __m256 tone0 = _mm256_permute2f128_ps(lo, hi, 0x20);
    const __m256 tone1 = _mm256_permute2f128_ps(lo, hi, 0x31);

    if (pin == nullptr)
    {
      _mm256_storeu_ps(po + 2 * k, tone0);
      _mm256_storeu_ps(po + 2 * k + 8, tone1);
    }
    else
    {
      _mm256_storeu_ps(po + 2 * k, cmul_avx2(_mm256_loadu_ps(pin + 2 * k), tone0));
      _mm256_storeu_ps(po + 2 * k + 8, cmul_avx2(_mm256_loadu_ps(pin + 2 * k + 8), tone1));
    }
  }

  p += static_cast<uint64_t>(k) * phase_inc;
  scalar::nco_mix_tail(in_nullable, out, k, n, p, phase_inc, sign);
  phase_inout = p;
}

auto avx2_fft_radix4_first_cf32(
    std::complex<float>* data,
    std::size_t n,
    bool inverse) noexcept -> void
{
  auto* pd = reinterpret_cast<double*>(data);
  // After swapping real/imag of A3 -> [im, re], XORing with rot_sign yields
  // forward (-j)*A3 = [+im, -re] or inverse (+j)*A3 = [-im, +re].
  const __m128 rot_sign = inverse ? _mm_setr_ps(-0.0f, 0.0f, -0.0f, 0.0f)
                                  : _mm_setr_ps(0.0f, -0.0f, 0.0f, -0.0f);
  std::size_t base = 0;
  for (; base + 8 <= n; base += 8)
  {
    const __m256d g0 = _mm256_loadu_pd(pd + base);
    const __m256d g1 = _mm256_loadu_pd(pd + base + 4);
    const __m256 even = _mm256_castpd_ps(_mm256_unpacklo_pd(g0, g1));
    const __m256 odd = _mm256_castpd_ps(_mm256_unpackhi_pd(g0, g1));

    const __m256 sum = _mm256_add_ps(even, odd); // [A0_x, A0_y | A2_x, A2_y]
    const __m256 dif = _mm256_sub_ps(even, odd); // [A1_x, A1_y | A3_x, A3_y]

    const __m128 a0 = _mm256_castps256_ps128(sum);
    const __m128 a2 = _mm256_extractf128_ps(sum, 1);
    const __m128 a1 = _mm256_castps256_ps128(dif);
    const __m128 a3 = _mm256_extractf128_ps(dif, 1);
    const __m128 t3 = _mm_xor_ps(_mm_permute_ps(a3, 0xB1), rot_sign);

    const __m128d out0 = _mm_castps_pd(_mm_add_ps(a0, a2));
    const __m128d out1 = _mm_castps_pd(_mm_add_ps(a1, t3));
    const __m128d out2 = _mm_castps_pd(_mm_sub_ps(a0, a2));
    const __m128d out3 = _mm_castps_pd(_mm_sub_ps(a1, t3));

    const __m128d x01 = _mm_unpacklo_pd(out0, out1);
    const __m128d x23 = _mm_unpacklo_pd(out2, out3);
    const __m128d y01 = _mm_unpackhi_pd(out0, out1);
    const __m128d y23 = _mm_unpackhi_pd(out2, out3);

    _mm256_storeu_pd(pd + base, _mm256_insertf128_pd(_mm256_castpd128_pd256(x01), x23, 1));
    _mm256_storeu_pd(pd + base + 4, _mm256_insertf128_pd(_mm256_castpd128_pd256(y01), y23, 1));
  }
  if (base < n)
  {
    scalar::fft_radix4_first_scalar(data + base, n - base, inverse);
  }
}

auto avx2_fft_radix2_stage_cf32(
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
        const __m256 u0 = _mm256_loadu_ps(pu + 2 * j);
        const __m256 u1 = _mm256_loadu_ps(pu + 2 * j + 8);
        const __m256 t0 = cmul_avx2(_mm256_loadu_ps(pv + 2 * j), _mm256_loadu_ps(pw + 2 * j));
        const __m256 t1 = cmul_avx2(_mm256_loadu_ps(pv + 2 * j + 8), _mm256_loadu_ps(pw + 2 * j + 8));
        _mm256_storeu_ps(pu + 2 * j, _mm256_add_ps(u0, t0));
        _mm256_storeu_ps(pv + 2 * j, _mm256_sub_ps(u0, t0));
        _mm256_storeu_ps(pu + 2 * j + 8, _mm256_add_ps(u1, t1));
        _mm256_storeu_ps(pv + 2 * j + 8, _mm256_sub_ps(u1, t1));
      }
      for (; j + 4 <= half_m; j += 4)
      {
        const __m256 u0 = _mm256_loadu_ps(pu + 2 * j);
        const __m256 t0 = cmul_avx2(_mm256_loadu_ps(pv + 2 * j), _mm256_loadu_ps(pw + 2 * j));
        _mm256_storeu_ps(pu + 2 * j, _mm256_add_ps(u0, t0));
        _mm256_storeu_ps(pv + 2 * j, _mm256_sub_ps(u0, t0));
      }
    }
    else
    {
      for (; j + 8 <= half_m; j += 8)
      {
        const __m256 u0 = _mm256_loadu_ps(pu + 2 * j);
        const __m256 u1 = _mm256_loadu_ps(pu + 2 * j + 8);
        const __m256 t0 = cconj_mul_avx2(_mm256_loadu_ps(pv + 2 * j), _mm256_loadu_ps(pw + 2 * j));
        const __m256 t1 = cconj_mul_avx2(_mm256_loadu_ps(pv + 2 * j + 8), _mm256_loadu_ps(pw + 2 * j + 8));
        _mm256_storeu_ps(pu + 2 * j, _mm256_add_ps(u0, t0));
        _mm256_storeu_ps(pv + 2 * j, _mm256_sub_ps(u0, t0));
        _mm256_storeu_ps(pu + 2 * j + 8, _mm256_add_ps(u1, t1));
        _mm256_storeu_ps(pv + 2 * j + 8, _mm256_sub_ps(u1, t1));
      }
      for (; j + 4 <= half_m; j += 4)
      {
        const __m256 u0 = _mm256_loadu_ps(pu + 2 * j);
        const __m256 t0 = cconj_mul_avx2(_mm256_loadu_ps(pv + 2 * j), _mm256_loadu_ps(pw + 2 * j));
        _mm256_storeu_ps(pu + 2 * j, _mm256_add_ps(u0, t0));
        _mm256_storeu_ps(pv + 2 * j, _mm256_sub_ps(u0, t0));
      }
    }
    scalar::fft_radix2_group_tail(u_ptr, v_ptr, twiddles, j, half_m, inverse);
  }
}

// Three fused radix-2 levels, four complex lanes at a time. See
// scalar::fft_radix8_group_tail for the twiddle row layout and why the legs are
// combined at distance 1, 2 and 4 rather than as a natural-order 8-point DFT.
//
// Templated on the direction so the inner loop carries no branch; eight live
// vectors per level is close to the sixteen ymm registers, so the levels are
// written to let each set die before the next is built.
template <bool Inverse>
SIG_NOINLINE auto avx2_fft_radix8_body(
    std::complex<float>* data,
    const std::complex<float>* tw8,
    std::size_t n,
    std::size_t l) noexcept -> void
{
  const auto tmul = [](__m256 a, __m256 b) noexcept -> __m256
  { return Inverse ? cconj_mul_avx2(a, b) : cmul_avx2(a, b); };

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
    for (; j + 4 <= l; j += 4)
    {
      const __m256 t1 = _mm256_loadu_ps(w1 + 2 * j);
      const __m256 q1 = tmul(_mm256_loadu_ps(p + 2 * (l + j)), t1);
      const __m256 q3 = tmul(_mm256_loadu_ps(p + 2 * (3 * l + j)), t1);
      const __m256 q5 = tmul(_mm256_loadu_ps(p + 2 * (5 * l + j)), t1);
      const __m256 q7 = tmul(_mm256_loadu_ps(p + 2 * (7 * l + j)), t1);

      const __m256 x0 = _mm256_loadu_ps(p + 2 * j);
      const __m256 x2 = _mm256_loadu_ps(p + 2 * (2 * l + j));
      const __m256 x4 = _mm256_loadu_ps(p + 2 * (4 * l + j));
      const __m256 x6 = _mm256_loadu_ps(p + 2 * (6 * l + j));

      const __m256 a0 = _mm256_add_ps(x0, q1);
      const __m256 a1 = _mm256_sub_ps(x0, q1);
      const __m256 a2 = _mm256_add_ps(x2, q3);
      const __m256 a3 = _mm256_sub_ps(x2, q3);
      const __m256 a4 = _mm256_add_ps(x4, q5);
      const __m256 a5 = _mm256_sub_ps(x4, q5);
      const __m256 a6 = _mm256_add_ps(x6, q7);
      const __m256 a7 = _mm256_sub_ps(x6, q7);

      const __m256 t2a = _mm256_loadu_ps(w2a + 2 * j);
      const __m256 t2b = _mm256_loadu_ps(w2b + 2 * j);
      const __m256 r2 = tmul(a2, t2a);
      const __m256 r3 = tmul(a3, t2b);
      const __m256 r6 = tmul(a6, t2a);
      const __m256 r7 = tmul(a7, t2b);

      const __m256 b0 = _mm256_add_ps(a0, r2);
      const __m256 b2 = _mm256_sub_ps(a0, r2);
      const __m256 b1 = _mm256_add_ps(a1, r3);
      const __m256 b3 = _mm256_sub_ps(a1, r3);
      const __m256 b4 = _mm256_add_ps(a4, r6);
      const __m256 b6 = _mm256_sub_ps(a4, r6);
      const __m256 b5 = _mm256_add_ps(a5, r7);
      const __m256 b7 = _mm256_sub_ps(a5, r7);

      const __m256 s4 = tmul(b4, _mm256_loadu_ps(w3a + 2 * j));
      const __m256 s5 = tmul(b5, _mm256_loadu_ps(w3b + 2 * j));
      const __m256 s6 = tmul(b6, _mm256_loadu_ps(w3c + 2 * j));
      const __m256 s7 = tmul(b7, _mm256_loadu_ps(w3d + 2 * j));

      _mm256_storeu_ps(p + 2 * j, _mm256_add_ps(b0, s4));
      _mm256_storeu_ps(p + 2 * (l + j), _mm256_add_ps(b1, s5));
      _mm256_storeu_ps(p + 2 * (2 * l + j), _mm256_add_ps(b2, s6));
      _mm256_storeu_ps(p + 2 * (3 * l + j), _mm256_add_ps(b3, s7));
      _mm256_storeu_ps(p + 2 * (4 * l + j), _mm256_sub_ps(b0, s4));
      _mm256_storeu_ps(p + 2 * (5 * l + j), _mm256_sub_ps(b1, s5));
      _mm256_storeu_ps(p + 2 * (6 * l + j), _mm256_sub_ps(b2, s6));
      _mm256_storeu_ps(p + 2 * (7 * l + j), _mm256_sub_ps(b3, s7));
    }
    if (j < l)
    {
      scalar::fft_radix8_group_tail(data + base, tw8, j, l, Inverse);
    }
  }
}

auto avx2_fft_radix8_stage_cf32(
    std::complex<float>* data,
    const std::complex<float>* tw8,
    std::size_t n,
    std::size_t eighth_m,
    bool inverse) noexcept -> void
{
  if (inverse)
  {
    avx2_fft_radix8_body<true>(data, tw8, n, eighth_m);
  }
  else
  {
    avx2_fft_radix8_body<false>(data, tw8, n, eighth_m);
  }
}

auto avx2_fft_radix4_stage_cf32(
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
    if (!inverse)
    {
      for (; j + 4 <= quarter_m; j += 4)
      {
        const __m256 x0 = _mm256_loadu_ps(p0 + 2 * j);
        const __m256 x1 = _mm256_loadu_ps(p1 + 2 * j);
        const __m256 x2 = _mm256_loadu_ps(p2 + 2 * j);
        const __m256 x3 = _mm256_loadu_ps(p3 + 2 * j);
        const __m256 w1 = _mm256_loadu_ps(pw1 + 2 * j);
        const __m256 w2a = _mm256_loadu_ps(pw2_a + 2 * j);
        const __m256 w2b = _mm256_loadu_ps(pw2_b + 2 * j);

        const __m256 t0 = cmul_avx2(x1, w1);
        const __m256 t1 = cmul_avx2(x3, w1);
        const __m256 u0 = _mm256_add_ps(x0, t0);
        const __m256 u1 = _mm256_sub_ps(x0, t0);
        const __m256 u2 = _mm256_add_ps(x2, t1);
        const __m256 u3 = _mm256_sub_ps(x2, t1);

        const __m256 t2 = cmul_avx2(u2, w2a);
        const __m256 t3 = cmul_avx2(u3, w2b);
        _mm256_storeu_ps(p0 + 2 * j, _mm256_add_ps(u0, t2));
        _mm256_storeu_ps(p2 + 2 * j, _mm256_sub_ps(u0, t2));
        _mm256_storeu_ps(p1 + 2 * j, _mm256_add_ps(u1, t3));
        _mm256_storeu_ps(p3 + 2 * j, _mm256_sub_ps(u1, t3));
      }
    }
    else
    {
      for (; j + 4 <= quarter_m; j += 4)
      {
        const __m256 x0 = _mm256_loadu_ps(p0 + 2 * j);
        const __m256 x1 = _mm256_loadu_ps(p1 + 2 * j);
        const __m256 x2 = _mm256_loadu_ps(p2 + 2 * j);
        const __m256 x3 = _mm256_loadu_ps(p3 + 2 * j);
        const __m256 w1 = _mm256_loadu_ps(pw1 + 2 * j);
        const __m256 w2a = _mm256_loadu_ps(pw2_a + 2 * j);
        const __m256 w2b = _mm256_loadu_ps(pw2_b + 2 * j);

        const __m256 t0 = cconj_mul_avx2(x1, w1);
        const __m256 t1 = cconj_mul_avx2(x3, w1);
        const __m256 u0 = _mm256_add_ps(x0, t0);
        const __m256 u1 = _mm256_sub_ps(x0, t0);
        const __m256 u2 = _mm256_add_ps(x2, t1);
        const __m256 u3 = _mm256_sub_ps(x2, t1);

        const __m256 t2 = cconj_mul_avx2(u2, w2a);
        const __m256 t3 = cconj_mul_avx2(u3, w2b);
        _mm256_storeu_ps(p0 + 2 * j, _mm256_add_ps(u0, t2));
        _mm256_storeu_ps(p2 + 2 * j, _mm256_sub_ps(u0, t2));
        _mm256_storeu_ps(p1 + 2 * j, _mm256_add_ps(u1, t3));
        _mm256_storeu_ps(p3 + 2 * j, _mm256_sub_ps(u1, t3));
      }
    }
    scalar::fft_radix4_group_tail(base_ptr, tw1, tw2, j, quarter_m, inverse);
  }
}

// Vectorized odd-radix Stockham stage, k-major.
//
// For `sub_len >= 4` each butterfly leg is contiguous along k, so the whole
// symmetric butterfly (see `scalar::odd_radix_butterfly`) is lane-wise: sums,
// differences, real scalings and one multiply by +-i. Both the loads and the
// stores stay unit-stride, four complex at a time.
//
// Out of line on purpose: force-inlining this into the stage kernel alongside
// the radix-2/3/4/5 blocks doubled that kernel's size and cost the 5-smooth
// sizes several times their runtime.
template <std::size_t P>
SIG_NOINLINE auto avx2_fft_stockham_odd_stage(
    const std::complex<float>* src,
    std::complex<float>* dst,
    const std::complex<float>* twiddles,
    std::size_t l,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  constexpr std::size_t H = (P - 1) / 2;
  using consts_t = scalar::odd_radix_consts_t<P>;

  const __m256 swap_neg = inverse ? _mm256_setr_ps(-0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f)
                                  : _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
  const auto* tw_base = reinterpret_cast<const float*>(twiddles);

  for (std::size_t q = 0; q < next_stride; ++q)
  {
    auto* d_base = reinterpret_cast<float*>(dst + q * P * l);
    std::size_t k = 0;
    for (; k + 4 <= l; k += 4)
    {
      __m256 z[P];
      z[0] = _mm256_loadu_ps(reinterpret_cast<const float*>(src + q * l) + 2 * k);
      for (std::size_t j = 1; j < P; ++j)
      {
        const __m256 v = _mm256_loadu_ps(reinterpret_cast<const float*>(src + (q + j * next_stride) * l) + 2 * k);
        const __m256 w = _mm256_loadu_ps(tw_base + 2 * (j - 1) * l + 2 * k);
        z[j] = inverse ? cconj_mul_avx2(v, w) : cmul_avx2(v, w);
      }

      __m256 sum[H + 1];
      __m256 dif[H + 1];
      __m256 total = z[0];
      for (std::size_t j = 1; j <= H; ++j)
      {
        sum[j] = _mm256_add_ps(z[j], z[P - j]);
        dif[j] = _mm256_sub_ps(z[j], z[P - j]);
        total = _mm256_add_ps(total, sum[j]);
      }
      _mm256_storeu_ps(d_base + 2 * k, total);

      for (std::size_t u = 1; u <= H; ++u)
      {
        __m256 r = z[0];
        __m256 q_raw = _mm256_setzero_ps();
        for (std::size_t j = 1; j <= H; ++j)
        {
          const std::size_t m = (j * u) % P;
          const bool lower = (2 * m) < P;
          const std::size_t idx = (lower ? m : P - m) - 1;
          r = _mm256_fmadd_ps(_mm256_set1_ps(consts_t::COS[idx]), sum[j], r);
          const __m256 sv = _mm256_set1_ps(consts_t::SIN[idx]);
          q_raw = lower ? _mm256_fmadd_ps(sv, dif[j], q_raw) : _mm256_fnmadd_ps(sv, dif[j], q_raw);
        }
        // Multiply by sgn * i: swap re/im then flip the sign of one of them.
        const __m256 rot = _mm256_xor_ps(_mm256_permute_ps(q_raw, 0xB1), swap_neg);
        _mm256_storeu_ps(d_base + 2 * u * l + 2 * k, _mm256_add_ps(r, rot));
        _mm256_storeu_ps(d_base + 2 * (P - u) * l + 2 * k, _mm256_sub_ps(r, rot));
      }
    }
    scalar::fft_stockham_odd_tail<P>(src, dst, twiddles, l, next_stride, k, q, inverse);
  }
}

auto avx2_fft_stockham_stage_cf32(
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
  if (l >= 4 && (radix == 7 || radix == 11 || radix == 13))
  {
    if (radix == 7)
    {
      avx2_fft_stockham_odd_stage<7>(src, dst, twiddles, l, next_stride, inverse);
    }
    else if (radix == 11)
    {
      avx2_fft_stockham_odd_stage<11>(src, dst, twiddles, l, next_stride, inverse);
    }
    else
    {
      avx2_fft_stockham_odd_stage<13>(src, dst, twiddles, l, next_stride, inverse);
    }
    return;
  }

  const auto* tw_base = reinterpret_cast<const float*>(twiddles);
  const __m256 swap_neg = inverse ? _mm256_setr_ps(-0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f)
                                  : _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
  const __m256 half_v = _mm256_set1_ps(0.5f);
  const __m256 sin120_v = _mm256_set1_ps(0.86602540378443864676f);
  const __m256 c5_1 = _mm256_set1_ps(0.30901699437494742410f);
  const __m256 c5_2 = _mm256_set1_ps(-0.80901699437494742410f);
  const __m256 s5_1 = _mm256_set1_ps(0.95105651629515357212f);
  const __m256 s5_2 = _mm256_set1_ps(0.58778525229247312917f);

  auto mul_tw = [&](__m256 z, const float* pw) noexcept -> __m256
  {
    const __m256 w = _mm256_loadu_ps(pw);
    return inverse ? cconj_mul_avx2(z, w) : cmul_avx2(z, w);
  };
  auto mul_j_sgn = [&](__m256 v) noexcept -> __m256
  {
    return _mm256_xor_ps(_mm256_permute_ps(v, 0xB1), swap_neg);
  };

  for (std::size_t q = 0; q < next_stride; ++q)
  {
    std::size_t k = 0;
    if (l >= 4)
    {
      if (radix == 2)
      {
        const float* s0 = reinterpret_cast<const float*>(src + q * l);
        const float* s1 = reinterpret_cast<const float*>(src + (q + next_stride) * l);
        float* d0 = reinterpret_cast<float*>(dst + q * rl);
        float* d1 = d0 + 2 * l;
        for (; k + 4 <= l; k += 4)
        {
          const __m256 z0 = _mm256_loadu_ps(s0 + 2 * k);
          const __m256 z1 = mul_tw(_mm256_loadu_ps(s1 + 2 * k), tw_base + 2 * k);
          _mm256_storeu_ps(d0 + 2 * k, _mm256_add_ps(z0, z1));
          _mm256_storeu_ps(d1 + 2 * k, _mm256_sub_ps(z0, z1));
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
        for (; k + 4 <= l; k += 4)
        {
          const __m256 z0 = _mm256_loadu_ps(s0 + 2 * k);
          const __m256 z1 = mul_tw(_mm256_loadu_ps(s1 + 2 * k), tw1 + 2 * k);
          const __m256 z2 = mul_tw(_mm256_loadu_ps(s2 + 2 * k), tw2 + 2 * k);
          const __m256 sum12 = _mm256_add_ps(z1, z2);
          const __m256 dif12 = _mm256_sub_ps(z1, z2);
          const __m256 center = _mm256_fnmadd_ps(half_v, sum12, z0);
          const __m256 rot = mul_j_sgn(_mm256_mul_ps(sin120_v, dif12));
          _mm256_storeu_ps(d0 + 2 * k, _mm256_add_ps(z0, sum12));
          _mm256_storeu_ps(d1 + 2 * k, _mm256_add_ps(center, rot));
          _mm256_storeu_ps(d2 + 2 * k, _mm256_sub_ps(center, rot));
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
        for (; k + 4 <= l; k += 4)
        {
          const __m256 z0 = _mm256_loadu_ps(s0 + 2 * k);
          const __m256 z1 = mul_tw(_mm256_loadu_ps(s1 + 2 * k), tw1 + 2 * k);
          const __m256 z2 = mul_tw(_mm256_loadu_ps(s2 + 2 * k), tw2 + 2 * k);
          const __m256 z3 = mul_tw(_mm256_loadu_ps(s3 + 2 * k), tw3 + 2 * k);
          const __m256 a0 = _mm256_add_ps(z0, z2);
          const __m256 a1 = _mm256_sub_ps(z0, z2);
          const __m256 a2 = _mm256_add_ps(z1, z3);
          const __m256 t3 = mul_j_sgn(_mm256_sub_ps(z1, z3));
          _mm256_storeu_ps(d0 + 2 * k, _mm256_add_ps(a0, a2));
          _mm256_storeu_ps(d1 + 2 * k, _mm256_add_ps(a1, t3));
          _mm256_storeu_ps(d2 + 2 * k, _mm256_sub_ps(a0, a2));
          _mm256_storeu_ps(d3 + 2 * k, _mm256_sub_ps(a1, t3));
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
        for (; k + 4 <= l; k += 4)
        {
          const __m256 z0 = _mm256_loadu_ps(s0 + 2 * k);
          const __m256 z1 = mul_tw(_mm256_loadu_ps(s1 + 2 * k), tw1 + 2 * k);
          const __m256 z2 = mul_tw(_mm256_loadu_ps(s2 + 2 * k), tw2 + 2 * k);
          const __m256 z3 = mul_tw(_mm256_loadu_ps(s3 + 2 * k), tw3 + 2 * k);
          const __m256 z4 = mul_tw(_mm256_loadu_ps(s4 + 2 * k), tw4 + 2 * k);
          const __m256 s14 = _mm256_add_ps(z1, z4);
          const __m256 s23 = _mm256_add_ps(z2, z3);
          const __m256 d14 = _mm256_sub_ps(z1, z4);
          const __m256 d23 = _mm256_sub_ps(z2, z3);
          const __m256 r1 = _mm256_add_ps(z0, _mm256_fmadd_ps(c5_1, s14, _mm256_mul_ps(c5_2, s23)));
          const __m256 r2 = _mm256_add_ps(z0, _mm256_fmadd_ps(c5_2, s14, _mm256_mul_ps(c5_1, s23)));
          const __m256 q1 = mul_j_sgn(_mm256_fmadd_ps(s5_1, d14, _mm256_mul_ps(s5_2, d23)));
          const __m256 q2 = mul_j_sgn(_mm256_fmsub_ps(s5_2, d14, _mm256_mul_ps(s5_1, d23)));
          _mm256_storeu_ps(d0 + 2 * k, _mm256_add_ps(z0, _mm256_add_ps(s14, s23)));
          _mm256_storeu_ps(d1 + 2 * k, _mm256_add_ps(r1, q1));
          _mm256_storeu_ps(d2 + 2 * k, _mm256_add_ps(r2, q2));
          _mm256_storeu_ps(d3 + 2 * k, _mm256_sub_ps(r2, q2));
          _mm256_storeu_ps(d4 + 2 * k, _mm256_sub_ps(r1, q1));
        }
      }
    }
    scalar::fft_stockham_tail(src, dst, twiddles, radix, l, next_stride, k, q, inverse);
  }
}

auto avx2_viterbi_acs_i16(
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

auto avx2_crc32_ieee(uint32_t state, const uint8_t* data, std::size_t len) noexcept -> uint32_t
{
#if defined(__PCLMUL__) && defined(__SSE4_1__)
  return crc32_ieee_clmul(state, data, len);
#else
  return scalar::crc32_ref_scalar<0xEDB88320U>(state, data, len);
#endif
}

auto avx2_crc32c(uint32_t state, const uint8_t* data, std::size_t len) noexcept -> uint32_t
{
#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
  return crc32c_sse42(state, data, len);
#else
  return scalar::crc32_ref_scalar<0x82F63B78U>(state, data, len);
#endif
}

auto avx2_ldpc_qc_layer_f32(
    float* post_rot,
    float* c2v_base,
    std::size_t deg,
    std::size_t z,
    float norm_factor,
    float offset_beta) noexcept -> void
{
  const __m256 v_inf = _mm256_set1_ps(1.0e9f);
  const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 v_sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int32_t>(0x80000000U)));
  const __m256 v_alpha = _mm256_set1_ps(norm_factor);
  const __m256 v_beta = _mm256_set1_ps(offset_beta);
  const __m256 v_zero = _mm256_setzero_ps();
  const __m256 v_cap32 = _mm256_set1_ps(32.0f);
  const __m256 v_cap64 = _mm256_set1_ps(64.0f);
  const __m256 v_ncap64 = _mm256_set1_ps(-64.0f);

  std::size_t k = 0;
  for (; k + 8 <= z; k += 8)
  {
    __m256 min1 = v_inf;
    __m256 min2 = v_inf;
    __m256i min1_idx = _mm256_setzero_si256();
    __m256 row_sign = v_zero;

    for (std::size_t j = 0; j < deg; ++j)
    {
      const std::size_t idx = j * z + k;
      const __m256 q = _mm256_sub_ps(_mm256_loadu_ps(post_rot + idx), _mm256_loadu_ps(c2v_base + idx));
      _mm256_storeu_ps(post_rot + idx, q);

      row_sign = _mm256_xor_ps(row_sign, _mm256_and_ps(q, v_sign_mask));
      const __m256 mag = _mm256_and_ps(q, v_abs_mask);

      const __m256 lt1 = _mm256_cmp_ps(mag, min1, _CMP_LT_OQ);
      const __m256 lt2 = _mm256_cmp_ps(mag, min2, _CMP_LT_OQ);
      min2 = _mm256_blendv_ps(_mm256_blendv_ps(min2, mag, lt2), min1, lt1);
      min1 = _mm256_blendv_ps(min1, mag, lt1);
      const __m256i v_j = _mm256_set1_epi32(static_cast<int32_t>(j));
      min1_idx = _mm256_blendv_epi8(min1_idx, v_j, _mm256_castps_si256(lt1));
    }

    for (std::size_t j = 0; j < deg; ++j)
    {
      const std::size_t idx = j * z + k;
      const __m256 q = _mm256_loadu_ps(post_rot + idx);
      const __m256 is_min1 = _mm256_castsi256_ps(_mm256_cmpeq_epi32(min1_idx, _mm256_set1_epi32(static_cast<int32_t>(j))));
      const __m256 raw_mag = _mm256_blendv_ps(min1, min2, is_min1);
      const __m256 scaled = _mm256_min_ps(_mm256_max_ps(_mm256_fmsub_ps(v_alpha, raw_mag, v_beta), v_zero), v_cap32);
      const __m256 ext_sign = _mm256_xor_ps(row_sign, _mm256_and_ps(q, v_sign_mask));
      const __m256 r_new = _mm256_or_ps(scaled, ext_sign);
      _mm256_storeu_ps(c2v_base + idx, r_new);
      const __m256 post_new = _mm256_max_ps(_mm256_min_ps(_mm256_add_ps(q, r_new), v_cap64), v_ncap64);
      _mm256_storeu_ps(post_rot + idx, post_new);
    }
  }
  scalar::ldpc_qc_layer_tail(post_rot, c2v_base, deg, z, k, norm_factor, offset_beta);
}

SIG_ALWAYS_INLINE auto log1p_exp_neg_avx2(__m256 diff) noexcept -> __m256
{
  const __m256 active = _mm256_cmp_ps(diff, _mm256_set1_ps(15.0f), _CMP_LT_OQ);
  const __m256 neg_d = _mm256_min_ps(_mm256_sub_ps(_mm256_setzero_ps(), diff), _mm256_setzero_ps());

  // e = exp(-diff) via base-2 Cody-Waite reduction and degree-5 polynomial on [-ln2/2, ln2/2].
  const __m256 t = _mm256_round_ps(_mm256_mul_ps(neg_d, _mm256_set1_ps(1.4426950408889634f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 r = _mm256_fnmadd_ps(t, _mm256_set1_ps(0.6931471805599453f), neg_d);
  __m256 pe = _mm256_fmadd_ps(r, _mm256_set1_ps(0.0083333333f), _mm256_set1_ps(0.0416666667f));
  pe = _mm256_fmadd_ps(r, pe, _mm256_set1_ps(0.16666667f));
  pe = _mm256_fmadd_ps(r, pe, _mm256_set1_ps(0.5f));
  pe = _mm256_fmadd_ps(r, pe, _mm256_set1_ps(1.0f));
  pe = _mm256_fmadd_ps(r, pe, _mm256_set1_ps(1.0f));

  const __m256i ki = _mm256_max_epi32(_mm256_cvtps_epi32(t), _mm256_set1_epi32(-120));
  const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
  const __m256 e = _mm256_mul_ps(pe, pow2k);

  // ln(1 + e) = 2*u * (1 + u^2/3 + u^4/5 + u^6/7 + u^8/9) where u = e / (2 + e) in [0, 1/3].
  const __m256 u = _mm256_div_ps(e, _mm256_add_ps(_mm256_set1_ps(2.0f), e));
  const __m256 u2 = _mm256_mul_ps(u, u);
  __m256 lu = _mm256_fmadd_ps(u2, _mm256_set1_ps(1.0f / 9.0f), _mm256_set1_ps(1.0f / 7.0f));
  lu = _mm256_fmadd_ps(u2, lu, _mm256_set1_ps(0.2f));
  lu = _mm256_fmadd_ps(u2, lu, _mm256_set1_ps(1.0f / 3.0f));
  lu = _mm256_fmadd_ps(u2, lu, _mm256_set1_ps(1.0f));
  const __m256 corr = _mm256_mul_ps(_mm256_add_ps(u, u), lu);
  return _mm256_and_ps(corr, active);
}

template <bool ExactLogMap>
auto turbo_lte_siso_avx2_impl(
    const float* sys,
    const float* apriori,
    const float* par,
    const float* tail6,
    std::size_t k,
    float ext_scale,
    float* alpha_scratch,
    float* ext_out,
    float* app_out) noexcept -> void
{
  const __m256 v_neg_inf = _mm256_set1_ps(-1.0e9f);
  const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256i pre0_perm = _mm256_setr_epi32(0, 3, 4, 7, 1, 2, 5, 6);
  const __m256i pre1_perm = _mm256_setr_epi32(1, 2, 5, 6, 0, 3, 4, 7);
  const __m256i nxt0_perm = _mm256_setr_epi32(0, 4, 5, 1, 2, 6, 7, 3);
  const __m256i nxt1_perm = _mm256_setr_epi32(4, 0, 1, 5, 6, 2, 3, 7);
  const __m256i zero_perm = _mm256_setzero_si256();
  const __m256 fwd_par_sign = _mm256_castsi256_ps(_mm256_setr_epi32(
      0, static_cast<int32_t>(0x80000000U), static_cast<int32_t>(0x80000000U), 0,
      0, static_cast<int32_t>(0x80000000U), static_cast<int32_t>(0x80000000U), 0));
  const __m256 bwd_par_sign = _mm256_castsi256_ps(_mm256_setr_epi32(
      0, 0, static_cast<int32_t>(0x80000000U), static_cast<int32_t>(0x80000000U),
      static_cast<int32_t>(0x80000000U), static_cast<int32_t>(0x80000000U), 0, 0));

  auto v_max_star = [&](__m256 a, __m256 b) noexcept -> __m256
  {
    const __m256 hi = _mm256_max_ps(a, b);
    if constexpr (!ExactLogMap)
    {
      return hi;
    }
    else
    {
      const __m256 diff = _mm256_and_ps(_mm256_sub_ps(a, b), v_abs_mask);
      return _mm256_add_ps(hi, log1p_exp_neg_avx2(diff));
    }
  };

  auto hreduce_max_star = [&](__m256 v) noexcept -> float
  {
    const __m256 s4 = v_max_star(v, _mm256_permute2f128_ps(v, v, 0x01));
    const __m256 s2 = v_max_star(s4, _mm256_permute_ps(s4, 0x4E));
    const __m256 s1 = v_max_star(s2, _mm256_permute_ps(s2, 0xB1));
    return _mm256_cvtss_f32(s1);
  };

  __m256 alpha = _mm256_setr_ps(0.0f, -1.0e9f, -1.0e9f, -1.0e9f, -1.0e9f, -1.0e9f, -1.0e9f, -1.0e9f);
  _mm256_storeu_ps(alpha_scratch, alpha);

  for (std::size_t i = 0; i < k; ++i)
  {
    const __m256 v_hs = _mm256_set1_ps(0.5f * (sys[i] + apriori[i]));
    const __m256 v_hp = _mm256_set1_ps(0.5f * par[i]);
    const __m256 g0 = _mm256_add_ps(v_hs, _mm256_xor_ps(v_hp, fwd_par_sign));
    const __m256 a0 = _mm256_add_ps(_mm256_permutevar8x32_ps(alpha, pre0_perm), g0);
    const __m256 a1 = _mm256_sub_ps(_mm256_permutevar8x32_ps(alpha, pre1_perm), g0);
    const __m256 nxt = v_max_star(a0, a1);
    alpha = _mm256_sub_ps(nxt, _mm256_permutevar8x32_ps(nxt, zero_perm));
    _mm256_storeu_ps(alpha_scratch + (i + 1) * 8, alpha);
  }

  // Vectorized 3-step termination for backward beta initialization.
  __m256 beta = _mm256_setr_ps(0.0f, -1.0e9f, -1.0e9f, -1.0e9f, -1.0e9f, -1.0e9f, -1.0e9f, -1.0e9f);
  for (int t = 2; t >= 0; --t)
  {
    const __m256 v_hs = _mm256_set1_ps(0.5f * tail6[2 * t]);
    const __m256 v_hp = _mm256_set1_ps(0.5f * tail6[2 * t + 1]);
    const __m256 bg0 = _mm256_add_ps(v_hs, _mm256_xor_ps(v_hp, bwd_par_sign));
    const __m256 b0 = _mm256_add_ps(_mm256_permutevar8x32_ps(beta, nxt0_perm), bg0);
    const __m256 b1 = _mm256_sub_ps(_mm256_permutevar8x32_ps(beta, nxt1_perm), bg0);
    const __m256 nb = v_max_star(b0, b1);
    beta = _mm256_sub_ps(nb, _mm256_permutevar8x32_ps(nb, zero_perm));
  }
  (void)v_neg_inf;

  for (std::size_t ii = k; ii > 0; --ii)
  {
    const std::size_t i = ii - 1;
    const __m256 cur_a = _mm256_loadu_ps(alpha_scratch + i * 8);
    const float l_in = sys[i] + apriori[i];
    const __m256 v_hs = _mm256_set1_ps(0.5f * l_in);
    const __m256 v_hp = _mm256_set1_ps(0.5f * par[i]);
    const __m256 bg0 = _mm256_add_ps(v_hs, _mm256_xor_ps(v_hp, bwd_par_sign));

    const __m256 b0 = _mm256_add_ps(_mm256_permutevar8x32_ps(beta, nxt0_perm), bg0);
    const __m256 b1 = _mm256_sub_ps(_mm256_permutevar8x32_ps(beta, nxt1_perm), bg0);

    const float m0 = hreduce_max_star(_mm256_add_ps(cur_a, b0));
    const float m1 = hreduce_max_star(_mm256_add_ps(cur_a, b1));

    const float app = m0 - m1;
    app_out[i] = app;
    ext_out[i] = std::clamp((app - l_in) * ext_scale, -24.0f, 24.0f);

    const __m256 nb = v_max_star(b0, b1);
    beta = _mm256_sub_ps(nb, _mm256_permutevar8x32_ps(nb, zero_perm));
  }
}

auto avx2_turbo_lte_siso_f32(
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
  if (exact_log_map)
  {
    turbo_lte_siso_avx2_impl<true>(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
  }
  else
  {
    turbo_lte_siso_avx2_impl<false>(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
  }
}


auto avx2_polar_f_minsum_f32(
    const float* parent,
    float* child,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_f_minsum_generic(parent, child, half, count);
}

auto avx2_polar_g_step_f32(
    const float* parent,
    const uint8_t* left_psum,
    float* child,
    uint8_t* parent_psum,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_g_step_generic(parent, left_psum, child, parent_psum, half, count);
}

auto avx2_polar_node_metrics_f32(
    const float* llr,
    std::size_t len,
    float* p0_out,
    float* p1_out) noexcept -> void
{
  polar_node_metrics_generic(llr, len, p0_out, p1_out);
}

auto avx2_polar_hard_decide_f32(
    const float* llr,
    uint8_t* psum,
    float* mag,
    std::size_t len) noexcept -> uint32_t
{
  return polar_hard_decide_generic(llr, psum, mag, len);
}

auto avx2_polar_psum_combine_u8(
    const uint8_t* child,
    uint8_t* parent,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_psum_combine_generic(child, parent, half, count);
}

auto avx2_polar_transform_u8(uint8_t* bits, std::size_t n) noexcept -> void
{
  polar_transform_bytes_generic(bits, n);
}


auto avx2_fft_bitrev_radix4_cf32(
    const std::complex<float>* in,
    std::complex<float>* out,
    const uint32_t* bitrev4,
    std::size_t n,
    bool inverse) noexcept -> void
{
  fft_bitrev_radix4_avx2(in, out, bitrev4, n, inverse);
}

auto avx2_fft_stockham_l1_cf32(
    const std::complex<float>* src,
    std::complex<float>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_l1_avx2(src, dst, radix, next_stride, inverse);
}


auto avx2_polar_batch_hard_u8(const float* llr, uint8_t* psum, std::size_t count) noexcept -> void
{
  polar_batch_hard_generic(llr, psum, count);
}

auto avx2_polar_batch_llr_sum_f32(const float* llr, std::size_t len, std::size_t batch, float* sums) noexcept -> void
{
  polar_batch_llr_sum_generic(llr, len, batch, sums);
}

auto avx2_polar_batch_spc_u8(
    const float* llr,
    uint8_t* psum,
    std::size_t len,
    std::size_t batch,
    uint8_t* parity,
    uint32_t* argmin) noexcept -> void
{
  polar_batch_spc_generic(llr, psum, len, batch, parity, argmin);
}

auto avx2_polar_batch_transform_u8(uint8_t* bits, std::size_t n, std::size_t batch) noexcept -> void
{
  polar_batch_transform_generic(bits, n, batch);
}

auto avx2_polar_batch_interleave_f32(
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
// index expression -- which is what cmul_avx2 exists to spell.
auto avx2_adaptive_fir_eval_cf32(
    const std::complex<float>* win,
    const std::complex<float>* weights,
    std::size_t n,
    std::complex<float>* y_out,
    float* energy_out) noexcept -> void
{
  *y_out = avx2_dot_cf32(win, weights, n);
  *energy_out = avx2_energy_cf32(win, n);
}

auto avx2_fir_block_cf32(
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

auto avx2_fir_block_gather_cf32(
    const std::complex<float>* const* windows,
    const float* bank_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t arm_stride,
    std::complex<float>* out) noexcept -> void
{
  fir_block_gather_cf32_generic(windows, bank_dup, n_taps, count, arm_stride, out);
}

auto avx2_fir_block_f32(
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

auto avx2_resamp_arb_block_cf32(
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

auto avx2_turbo_lte_siso_batch_i16(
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

auto avx2_turbo_lte_siso_batch_f32(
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

const target_table_t AVX2_TABLE = {
    arch_e::avx2,
    "avx2",
    avx2_complex_mul_cf32,
    avx2_complex_conj_mul_cf32,
    avx2_complex_mag_sq_cf32,
    avx2_complex_scale_cf32,
    avx2_apply_window_cf32,
    avx2_apply_window_f32,
    avx2_dot_f32,
    avx2_dot_cf32_f32,
    avx2_dot_cf32,
    avx2_dot_conj_cf32,
    avx2_energy_f32,
    avx2_energy_cf32,
    avx2_deinterleave_cf32,
    avx2_interleave_cf32,
    avx2_ci16_to_cf32,
    avx2_cf32_to_ci16,
    avx2_cu8_to_cf32,
    avx2_quantize_llr8_f32,
    avx2_llr8_sat_add,
    avx2_nco_mix_cf32,
    avx2_fft_radix4_first_cf32,
    avx2_fft_radix2_stage_cf32,
    avx2_fft_radix4_stage_cf32,
    avx2_fft_radix8_stage_cf32,
    avx2_fft_stockham_stage_cf32,
    avx2_viterbi_acs_i16,
    avx2_crc32_ieee,
    avx2_crc32c,
    avx2_ldpc_qc_layer_f32,
    avx2_turbo_lte_siso_f32,
    avx2_polar_f_minsum_f32,
    avx2_polar_g_step_f32,
    avx2_polar_node_metrics_f32,
    avx2_polar_hard_decide_f32,
    avx2_polar_psum_combine_u8,
    avx2_polar_transform_u8,
    avx2_fft_bitrev_radix4_cf32,
    avx2_fft_stockham_l1_cf32,
    avx2_polar_batch_hard_u8,
    avx2_polar_batch_llr_sum_f32,
    avx2_polar_batch_spc_u8,
    avx2_polar_batch_transform_u8,
    avx2_polar_batch_interleave_f32,
    avx2_turbo_lte_siso_batch_f32,
    avx2_turbo_lte_siso_batch_i16,
    avx2_adaptive_fir_eval_cf32,
    avx2_fir_block_cf32,
    avx2_fir_block_gather_cf32,
    avx2_fir_block_f32,
    avx2_resamp_arb_block_cf32,
    true,
};

} // namespace

auto get_avx2_table() noexcept -> const target_table_t&
{
  return AVX2_TABLE;
}

} // namespace sig::simd::detail
