// SPDX-License-Identifier: MIT
#include "simd/fft_colpass_simd.hpp"
#include "simd/x86_fft_kernels.hpp"
#include "simd/x86_polar_kernels.hpp"
#include "simd/target_table.hpp"
#include "simd/fft_stockham_simd.hpp"
#include "simd/fft_small_simd.hpp"
#include "simd/fft_direct_simd.hpp"
#include "simd/fft_twopass_simd.hpp"
#include "simd/x86_fec_kernels.hpp"
#include "simd/turbo_batch_kernels.hpp"
#include "simd/turbo_batch_i16_kernels.hpp"
#include "simd/x86_turbo_kernels.hpp"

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

// Decimation-in-time FFT: the shared kernels of fft_dit_simd.hpp on this target.
using avx2_dit = fft_dit_simd<avx2_fft_ops>;

auto avx2_fft_dit_cf32(
    const std::complex<float>* in,
    std::complex<float>* out,
    const sig::detail::fft_dit::layout_t& layout,
    const uint32_t* first_dest,
    const float* tw,
    std::complex<float>* scratch,
    bool inverse) noexcept -> void
{
  sig::detail::fft_dit::execute<avx2_dit>(in, out, layout, first_dest, tw, inverse, scratch);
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
  fft_stockham_simd<avx2_fft_ops>::stage(src, dst, twiddles, radix, sub_len, next_stride, inverse);
}

auto avx2_viterbi_forward_i16(
    const viterbi_trellis_t& trellis,
    const llr8_t* llrs,
    std::size_t steps,
    int16_t* metrics,
    int16_t* scratch,
    uint8_t* decisions,
    std::size_t row_bytes) noexcept -> int16_t*
{
  return scalar::viterbi_forward_target(trellis, llrs, steps, metrics, scratch, decisions, row_bytes,
                                        [](auto... a) noexcept { return acs_i16_avx2(a...); },
                                        [](auto... a) noexcept { return acs_i16_avx2_sym(a...); });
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

auto turbo_lte_siso_avx2_maxlog(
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

  auto v_max_star = [](__m256 a, __m256 b) noexcept -> __m256 { return _mm256_max_ps(a, b); };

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
    turbo_lte_siso_avx2_logmap(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
  }
  else
  {
    turbo_lte_siso_avx2_maxlog(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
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


auto avx2_fft_stockham_l1_cf32(
    const std::complex<float>* src,
    std::complex<float>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_simd<avx2_fft_ops>::stage(src, dst, nullptr, radix, 1, next_stride, inverse);
}

// Double precision.
auto avx2_fft_dit_cf64(
    const std::complex<double>* in,
    std::complex<double>* out,
    const sig::detail::fft_dit::layout_t& layout,
    const uint32_t* first_dest,
    const double* tw,
    std::complex<double>* scratch,
    bool inverse) noexcept -> void
{
  sig::detail::fft_dit::execute<fft_dit_simd<avx2_fft_ops_f64>>(in, out, layout, first_dest, tw, inverse, scratch);
}

auto avx2_fft_stockham_stage_cf64(
    const std::complex<double>* src,
    std::complex<double>* dst,
    const std::complex<double>* twiddles,
    std::size_t radix,
    std::size_t sub_len,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_simd<avx2_fft_ops_f64>::stage(src, dst, twiddles, radix, sub_len, next_stride, inverse);
}

auto avx2_fft_stockham_l1_cf64(
    const std::complex<double>* src,
    std::complex<double>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_simd<avx2_fft_ops_f64>::stage(src, dst, nullptr, radix, 1, next_stride, inverse);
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

struct avx2_xcorr_f32_ops
{
  using V = __m256;
  static constexpr std::size_t W = 8;
  static SIG_ALWAYS_INLINE auto zero() noexcept -> V { return _mm256_setzero_ps(); }
  static SIG_ALWAYS_INLINE auto set1(float v) noexcept -> V { return _mm256_set1_ps(v); }
  static SIG_ALWAYS_INLINE auto loadu(const float* p) noexcept -> V { return _mm256_loadu_ps(p); }
  static SIG_ALWAYS_INLINE auto store(float* p, V v) noexcept -> void { _mm256_storeu_ps(p, v); }
  static SIG_ALWAYS_INLINE auto fma(V a, V b, V c) noexcept -> V { return _mm256_fmadd_ps(a, b, c); }
  static SIG_ALWAYS_INLINE auto add_swapneg(V p, V q) noexcept -> V { return _mm256_add_ps(p, _mm256_xor_ps(_mm256_permute_ps(q, 0xB1), _mm256_set_ps(-0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f))); }
};
struct avx2_xcorr_f64_ops
{
  using V = __m256d;
  static constexpr std::size_t W = 4;
  static SIG_ALWAYS_INLINE auto zero() noexcept -> V { return _mm256_setzero_pd(); }
  static SIG_ALWAYS_INLINE auto set1(double v) noexcept -> V { return _mm256_set1_pd(v); }
  static SIG_ALWAYS_INLINE auto loadu(const double* p) noexcept -> V { return _mm256_loadu_pd(p); }
  static SIG_ALWAYS_INLINE auto store(double* p, V v) noexcept -> void { _mm256_storeu_pd(p, v); }
  static SIG_ALWAYS_INLINE auto fma(V a, V b, V c) noexcept -> V { return _mm256_fmadd_pd(a, b, c); }
  static SIG_ALWAYS_INLINE auto add_swapneg(V p, V q) noexcept -> V { return _mm256_add_pd(p, _mm256_xor_pd(_mm256_permute_pd(q, 0x5), _mm256_set_pd(-0.0, 0.0, -0.0, 0.0))); }
};

auto avx2_xcorr_direct_f32(
    const float* x,
    std::size_t nx,
    const float* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    float* out) noexcept -> void
{
  xcorr_direct_real<avx2_xcorr_f32_ops, 4>(x, nx, y, ny, lo, count, out);
}

auto avx2_xcorr_direct_cf32(
    const std::complex<float>* x,
    std::size_t nx,
    const std::complex<float>* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    std::complex<float>* out) noexcept -> void
{
  xcorr_direct_complex<avx2_xcorr_f32_ops, 4>(x, nx, y, ny, lo, count, out);
}

auto avx2_xcorr_direct_f64(
    const double* x,
    std::size_t nx,
    const double* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    double* out) noexcept -> void
{
  xcorr_direct_real<avx2_xcorr_f64_ops, 4>(x, nx, y, ny, lo, count, out);
}

auto avx2_fs_transpose_cf32(
    const std::complex<float>* src,
    std::size_t src_stride,
    std::complex<float>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void
{
  fs_transpose_simd<avx2_fft_ops>(src, src_stride, dst, dst_stride, rows, cols);
}

auto avx2_fs_twiddle_cf32(
    const std::complex<float>* in,
    std::complex<float>* out,
    const std::complex<float>* hi,
    const std::complex<float>* lo,
    std::size_t n,
    std::size_t low,
    bool inverse) noexcept -> void
{
  inverse ? fs_twiddle_simd<avx2_fft_ops, true>(in, out, hi, lo, n, low) : fs_twiddle_simd<avx2_fft_ops, false>(in, out, hi, lo, n, low);
}

auto avx2_fs_transpose_cf64(
    const std::complex<double>* src,
    std::size_t src_stride,
    std::complex<double>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void
{
  fs_transpose_simd<avx2_fft_ops_f64>(src, src_stride, dst, dst_stride, rows, cols);
}

auto avx2_fs_twiddle_cf64(
    const std::complex<double>* in,
    std::complex<double>* out,
    const std::complex<double>* hi,
    const std::complex<double>* lo,
    std::size_t n,
    std::size_t low,
    bool inverse) noexcept -> void
{
  inverse ? fs_twiddle_simd<avx2_fft_ops_f64, true>(in, out, hi, lo, n, low) : fs_twiddle_simd<avx2_fft_ops_f64, false>(in, out, hi, lo, n, low);
}

auto avx2_rfft_twist_cf32(
    const std::complex<float>* in,
    const std::complex<float>* tw,
    std::complex<float>* out,
    std::size_t m,
    std::size_t k_end,
    bool inverse) noexcept -> void
{
  inverse ? rfft_twist_simd<avx2_fft_ops, true>(in, tw, out, m, k_end) : rfft_twist_simd<avx2_fft_ops, false>(in, tw, out, m, k_end);
}

auto avx2_rfft_twist_cf64(
    const std::complex<double>* in,
    const std::complex<double>* tw,
    std::complex<double>* out,
    std::size_t m,
    std::size_t k_end,
    bool inverse) noexcept -> void
{
  inverse ? rfft_twist_simd<avx2_fft_ops_f64, true>(in, tw, out, m, k_end) : rfft_twist_simd<avx2_fft_ops_f64, false>(in, tw, out, m, k_end);
}

auto avx2_xcorr_direct_cf64(
    const std::complex<double>* x,
    std::size_t nx,
    const std::complex<double>* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    std::complex<double>* out) noexcept -> void
{
  xcorr_direct_complex<avx2_xcorr_f64_ops, 4>(x, nx, y, ny, lo, count, out);
}

// Resampler outputs two at a time, as on NEON: the generic loop compiles to
// one output at a time with a reduction through the stack, about 20 cycles a
// 16-tap output here. Two outputs with two accumulators each keep four
// independent FMA chains in flight, and both reductions finish in registers.
// The banks are the duplicated ones ([h0, h0, h1, h1, ...]), so even lanes sum
// the real part and odd lanes the imaginary; interpolated taps are h + f * d.
template <bool Interpolated>
SIG_ALWAYS_INLINE auto avx2_resamp_taps(const float* h, const float* d, __m256 f, std::size_t i) noexcept -> __m256
{
  if constexpr (Interpolated)
  {
    return _mm256_fmadd_ps(_mm256_loadu_ps(d + i), f, _mm256_loadu_ps(h + i));
  }
  else
  {
    (void)d;
    (void)f;
    return _mm256_loadu_ps(h + i);
  }
}

template <bool Interpolated>
SIG_ALWAYS_INLINE auto avx2_resamp_taps4(const float* h, const float* d, __m128 f, std::size_t i) noexcept -> __m128
{
  if constexpr (Interpolated)
  {
    return _mm_fmadd_ps(_mm_loadu_ps(d + i), f, _mm_loadu_ps(h + i));
  }
  else
  {
    (void)d;
    (void)f;
    return _mm_loadu_ps(h + i);
  }
}

// [re, im, re, im] partial sums down to (re, im) in the low two lanes.
SIG_ALWAYS_INLINE auto avx2_resamp_reduce(__m256 a0, __m256 a1, __m128 t) noexcept -> __m128
{
  const __m256 a = _mm256_add_ps(a0, a1);
  __m128 r = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1)), t);
  return _mm_add_ps(r, _mm_movehl_ps(r, r));
}

template <bool Interpolated>
auto avx2_resamp_arb_block_impl(
    const std::complex<float>* __restrict in,
    const float* __restrict bank_dup,
    const float* __restrict diff_dup,
    const uint32_t* __restrict pos,
    const uint32_t* __restrict arm,
    const float* __restrict frac,
    std::size_t count,
    std::size_t taps,
    std::complex<float>* __restrict out) noexcept -> void
{
  const std::size_t n2 = 2 * taps;
  const std::size_t n16 = n2 - (n2 % 16);
  const std::size_t n8 = n2 - (n2 % 8);
  const std::size_t n4 = n2 - (n2 % 4);
  float* const of = reinterpret_cast<float*>(out);
  const auto window = [&](std::size_t j) noexcept { return reinterpret_cast<const float*>(in + pos[j]); };
  const auto bank = [&](const float* b, std::size_t j) noexcept { return b + static_cast<std::size_t>(arm[j]) * n2; };
  const auto blend = [&](std::size_t j) noexcept { return Interpolated ? frac[j] : 0.0f; };

  // One output's remainder after the 16-float steps: an 8-float step into a0,
  // the 4- and 2-float tails into t.
  const auto one = [&] SIG_ALWAYS_INLINE_LAMBDA(const float* w, const float* h, const float* d, float fs, __m256& a0, __m128& t, std::size_t i) noexcept
  {
    const __m256 f = _mm256_set1_ps(fs);
    if (i < n8)
    {
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), avx2_resamp_taps<Interpolated>(h, d, f, i), a0);
      i += 8;
    }
    if (i < n4)
    {
      t = _mm_fmadd_ps(_mm_loadu_ps(w + i), avx2_resamp_taps4<Interpolated>(h, d, _mm256_castps256_ps128(f), i), t);
      i += 4;
    }
    if (i < n2)
    {
      const __m128 w2 = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(w + i)));
      const __m128 h2 = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(h + i)));
      __m128 t2 = h2;
      if constexpr (Interpolated)
      {
        const __m128 d2 = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(d + i)));
        t2 = _mm_fmadd_ps(d2, _mm256_castps256_ps128(f), h2);
      }
      t = _mm_fmadd_ps(w2, t2, t);
    }
  };

  std::size_t j = 0;
  for (; j + 2 <= count; j += 2)
  {
    const float* wa = window(j);
    const float* wb = window(j + 1);
    const float* ha = bank(bank_dup, j);
    const float* hb = bank(bank_dup, j + 1);
    const float* da = Interpolated ? bank(diff_dup, j) : nullptr;
    const float* db = Interpolated ? bank(diff_dup, j + 1) : nullptr;
    const __m256 fa = _mm256_set1_ps(blend(j));
    const __m256 fb = _mm256_set1_ps(blend(j + 1));
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = a0;
    __m256 b0 = a0;
    __m256 b1 = a0;
    std::size_t i = 0;
    for (; i < n16; i += 16)
    {
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wa + i), avx2_resamp_taps<Interpolated>(ha, da, fa, i), a0);
      b0 = _mm256_fmadd_ps(_mm256_loadu_ps(wb + i), avx2_resamp_taps<Interpolated>(hb, db, fb, i), b0);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wa + i + 8), avx2_resamp_taps<Interpolated>(ha, da, fa, i + 8), a1);
      b1 = _mm256_fmadd_ps(_mm256_loadu_ps(wb + i + 8), avx2_resamp_taps<Interpolated>(hb, db, fb, i + 8), b1);
    }
    __m128 ta = _mm_setzero_ps();
    __m128 tb = ta;
    one(wa, ha, da, blend(j), a0, ta, i);
    one(wb, hb, db, blend(j + 1), b0, tb, i);
    const __m128 ra = avx2_resamp_reduce(a0, a1, ta);
    const __m128 rb = avx2_resamp_reduce(b0, b1, tb);
    _mm_storeu_ps(of + 2 * j, _mm_movelh_ps(ra, rb));
  }
  if (j < count)
  {
    const float* wa = window(j);
    const float* ha = bank(bank_dup, j);
    const float* da = Interpolated ? bank(diff_dup, j) : nullptr;
    const __m256 fa = _mm256_set1_ps(blend(j));
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = a0;
    std::size_t i = 0;
    for (; i < n16; i += 16)
    {
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wa + i), avx2_resamp_taps<Interpolated>(ha, da, fa, i), a0);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wa + i + 8), avx2_resamp_taps<Interpolated>(ha, da, fa, i + 8), a1);
    }
    __m128 ta = _mm_setzero_ps();
    one(wa, ha, da, blend(j), a0, ta, i);
    _mm_storel_pi(reinterpret_cast<__m64*>(of + 2 * j), avx2_resamp_reduce(a0, a1, ta));
  }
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
  if (interpolated)
  {
    avx2_resamp_arb_block_impl<true>(in, bank_rev, diff_rev, pos, arm, frac, count, taps, out);
  }
  else
  {
    avx2_resamp_arb_block_impl<false>(in, bank_rev, diff_rev, pos, arm, frac, count, taps, out);
  }
}

auto avx2_fm_discriminate_cf32(
    const std::complex<float>* in,
    std::complex<float> prev,
    float gain,
    float* out,
    std::size_t n) noexcept -> void
{
  fm_discriminate_generic(in, prev, gain, out, n);
}

auto avx2_fm_modulate_cf32(const float* in, float scale, uint32_t& phase_inout, std::complex<float>* out, std::size_t n) noexcept -> void
{
  fm_modulate_generic(in, scale, phase_inout, out, n);
}

auto avx2_resamp_arb_block_f32(
    const float* in,
    const float* bank_rev,
    const float* diff_rev,
    const uint32_t* pos,
    const uint32_t* arm,
    const float* frac,
    std::size_t count,
    std::size_t taps,
    bool interpolated,
    float* out) noexcept -> void
{
  resamp_arb_block_f32_generic(in, bank_rev, diff_rev, pos, arm, frac, count, taps, interpolated, out);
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
    .arch = arch_e::avx2,
    .name = "avx2",
    .complex_mul_cf32 = avx2_complex_mul_cf32,
    .complex_conj_mul_cf32 = avx2_complex_conj_mul_cf32,
    .complex_mag_sq_cf32 = avx2_complex_mag_sq_cf32,
    .complex_scale_cf32 = avx2_complex_scale_cf32,
    .apply_window_cf32 = avx2_apply_window_cf32,
    .apply_window_f32 = avx2_apply_window_f32,
    .dot_f32 = avx2_dot_f32,
    .dot_cf32_f32 = avx2_dot_cf32_f32,
    .dot_cf32 = avx2_dot_cf32,
    .dot_conj_cf32 = avx2_dot_conj_cf32,
    .energy_f32 = avx2_energy_f32,
    .energy_cf32 = avx2_energy_cf32,
    .deinterleave_cf32 = avx2_deinterleave_cf32,
    .interleave_cf32 = avx2_interleave_cf32,
    .ci16_to_cf32 = avx2_ci16_to_cf32,
    .cf32_to_ci16 = avx2_cf32_to_ci16,
    .cu8_to_cf32 = avx2_cu8_to_cf32,
    .quantize_llr8_f32 = avx2_quantize_llr8_f32,
    .llr8_sat_add = avx2_llr8_sat_add,
    .nco_mix_cf32 = avx2_nco_mix_cf32,
    .fft_stockham_stage_cf32 = avx2_fft_stockham_stage_cf32,
    .viterbi_forward_i16 = avx2_viterbi_forward_i16,
    .crc32_ieee = avx2_crc32_ieee,
    .crc32c = avx2_crc32c,
    .ldpc_qc_layer_f32 = avx2_ldpc_qc_layer_f32,
    .turbo_lte_siso_f32 = avx2_turbo_lte_siso_f32,
    .polar_f_minsum_f32 = avx2_polar_f_minsum_f32,
    .polar_g_step_f32 = avx2_polar_g_step_f32,
    .polar_node_metrics_f32 = avx2_polar_node_metrics_f32,
    .polar_hard_decide_f32 = avx2_polar_hard_decide_f32,
    .polar_psum_combine_u8 = avx2_polar_psum_combine_u8,
    .polar_transform_u8 = avx2_polar_transform_u8,
    .fft_dit_cf32 = avx2_fft_dit_cf32,
    .fft_stockham_l1_cf32 = avx2_fft_stockham_l1_cf32,
    .fft_small_cf32 = &AVX2_FFT_SMALL,
    .fft_dit_cf64 = avx2_fft_dit_cf64,
    .fft_stockham_stage_cf64 = avx2_fft_stockham_stage_cf64,
    .fft_stockham_l1_cf64 = avx2_fft_stockham_l1_cf64,
    .fft_small_cf64 = &sig::detail::fft_small::KERNELS<x86_small_ops_f64<true>, avx2_pair_ops_f64>,
    .fft_twopass_cf32 = fft_twopass_simd<avx2_lanes_f32>::run,
    .fft_twopass_cf64 = fft_twopass_simd<avx2_lanes_f64>::run,
    .fft_direct_cf32 = fft_direct_simd<avx2_direct_ops_f32>::run,
    .fft_direct_cf64 = fft_direct_simd<avx2_direct_ops_f64>::run,
    .polar_batch_hard_u8 = avx2_polar_batch_hard_u8,
    .polar_batch_llr_sum_f32 = avx2_polar_batch_llr_sum_f32,
    .polar_batch_spc_u8 = avx2_polar_batch_spc_u8,
    .polar_batch_transform_u8 = avx2_polar_batch_transform_u8,
    .polar_batch_interleave_f32 = avx2_polar_batch_interleave_f32,
    .turbo_lte_siso_batch_f32 = avx2_turbo_lte_siso_batch_f32,
    .turbo_lte_siso_batch_i16 = avx2_turbo_lte_siso_batch_i16,
    .adaptive_fir_eval_cf32 = avx2_adaptive_fir_eval_cf32,
    .fir_block_cf32 = avx2_fir_block_cf32,
    .fir_block_gather_cf32 = avx2_fir_block_gather_cf32,
    .fir_block_f32 = avx2_fir_block_f32,
    .xcorr_block_lags = {xcorr_block_lags<avx2_xcorr_f32_ops, 4, false>(), xcorr_block_lags<avx2_xcorr_f32_ops, 4, true>(),
                         xcorr_block_lags<avx2_xcorr_f64_ops, 4, false>(), xcorr_block_lags<avx2_xcorr_f64_ops, 4, true>()},
    .xcorr_direct_f32 = avx2_xcorr_direct_f32,
    .xcorr_direct_cf32 = avx2_xcorr_direct_cf32,
    .xcorr_direct_f64 = avx2_xcorr_direct_f64,
    .xcorr_direct_cf64 = avx2_xcorr_direct_cf64,
    .rfft_twist_cf32 = avx2_rfft_twist_cf32,
    .rfft_twist_cf64 = avx2_rfft_twist_cf64,
    .fs_transpose_cf32 = avx2_fs_transpose_cf32,
    .fs_transpose_cf64 = avx2_fs_transpose_cf64,
    .fs_twiddle_cf32 = avx2_fs_twiddle_cf32,
    .fs_twiddle_cf64 = avx2_fs_twiddle_cf64,
    .fft_colpass_cf32 = fft_colpass_simd<avx2_lanes_f32>::run,
    .fft_colpass_cf64 = fft_colpass_simd<avx2_lanes_f64>::run,
    .resamp_arb_block_cf32 = avx2_resamp_arb_block_cf32,
    .fm_discriminate_cf32 = avx2_fm_discriminate_cf32,
    .fm_modulate_cf32 = avx2_fm_modulate_cf32,
    .resamp_arb_block_f32 = avx2_resamp_arb_block_f32,
};

} // namespace

const std::array<sig::detail::fft_small::kernel_t<float>, sig::detail::fft_small::MAX_N + 1> AVX2_FFT_SMALL =
    sig::detail::fft_small::KERNELS<x86_small_ops<true>, x86_pair_ops<true>>;

auto get_avx2_table() noexcept -> const target_table_t&
{
  return AVX2_TABLE;
}

} // namespace sig::simd::detail
