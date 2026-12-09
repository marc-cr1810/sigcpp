// SPDX-License-Identifier: MIT
#include "simd/target_table.hpp"
#include "simd/x86_fec_kernels.hpp"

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
    avx2_viterbi_acs_i16,
    avx2_crc32_ieee,
    avx2_crc32c,
};

} // namespace

auto get_avx2_table() noexcept -> const target_table_t&
{
  return AVX2_TABLE;
}

} // namespace sig::simd::detail
