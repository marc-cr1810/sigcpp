// SPDX-License-Identifier: MIT
#include "simd/fft_colpass_simd.hpp"
#include "simd/fft_dit_simd.hpp"
#include "simd/polar_kernels.hpp"
#include "simd/target_table.hpp"
#include "simd/fft_stockham_simd.hpp"
#include "simd/fft_small_simd.hpp"
#include "simd/fft_direct_simd.hpp"
#include "simd/fft_twopass_simd.hpp"
#include "simd/x86_fec_kernels.hpp"
#include "simd/turbo_batch_kernels.hpp"
#include "simd/turbo_batch_i16_kernels.hpp"

#include <immintrin.h>

namespace sig::simd::detail
{

namespace
{

SIG_ALWAYS_INLINE auto hsum_ps(__m128 v) noexcept -> float
{
  __m128 shuf = _mm_movehdup_ps(v);
  __m128 sums = _mm_add_ps(v, shuf);
  shuf = _mm_movehl_ps(shuf, sums);
  sums = _mm_add_ss(sums, shuf);
  return _mm_cvtss_f32(sums);
}

// 2 complex samples per 128-bit register: (a_r + j*a_i) * (b_r + j*b_i) via addsubps.
SIG_ALWAYS_INLINE auto cmul_sse(__m128 a, __m128 b) noexcept -> __m128
{
  const __m128 a_re = _mm_moveldup_ps(a);
  const __m128 a_im = _mm_movehdup_ps(a);
  const __m128 b_sw = _mm_shuffle_ps(b, b, _MM_SHUFFLE(2, 3, 0, 1));
  return _mm_addsub_ps(_mm_mul_ps(a_re, b), _mm_mul_ps(a_im, b_sw));
}

// Conjugate multiply a * conj(b): real = b_r*a_r + b_i*a_i, imag = b_r*a_i - b_i*a_r.
SIG_ALWAYS_INLINE auto cconj_mul_sse(__m128 a, __m128 b) noexcept -> __m128
{
  const __m128 b_re = _mm_moveldup_ps(b);
  const __m128 b_im = _mm_movehdup_ps(b);
  const __m128 a_sw = _mm_shuffle_ps(a, a, _MM_SHUFFLE(2, 3, 0, 1));
  const __m128 sign_flip = _mm_setr_ps(1.0f, -1.0f, 1.0f, -1.0f);
  return _mm_add_ps(_mm_mul_ps(b_re, a), _mm_mul_ps(_mm_mul_ps(b_im, a_sw), sign_flip));
}

auto sse41_complex_mul_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  auto* po = reinterpret_cast<float*>(out);
  std::size_t k = 0;
  for (; k + 2 <= n; k += 2)
  {
    const __m128 va = _mm_loadu_ps(pa + 2 * k);
    const __m128 vb = _mm_loadu_ps(pb + 2 * k);
    _mm_storeu_ps(po + 2 * k, cmul_sse(va, vb));
  }
  scalar::complex_mul_tail(a, b, out, k, n);
}

auto sse41_complex_conj_mul_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  auto* po = reinterpret_cast<float*>(out);
  std::size_t k = 0;
  for (; k + 2 <= n; k += 2)
  {
    const __m128 va = _mm_loadu_ps(pa + 2 * k);
    const __m128 vb = _mm_loadu_ps(pb + 2 * k);
    _mm_storeu_ps(po + 2 * k, cconj_mul_sse(va, vb));
  }
  scalar::complex_conj_mul_tail(a, b, out, k, n);
}

auto sse41_complex_mag_sq_cf32(
    const std::complex<float>* in,
    float* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const __m128 v0 = _mm_loadu_ps(pin + 2 * k);
    const __m128 v1 = _mm_loadu_ps(pin + 2 * k + 4);
    const __m128 sq0 = _mm_mul_ps(v0, v0);
    const __m128 sq1 = _mm_mul_ps(v1, v1);
    _mm_storeu_ps(out + k, _mm_hadd_ps(sq0, sq1));
  }
  for (; k < n; ++k)
  {
    out[k] = in[k].real() * in[k].real() + in[k].imag() * in[k].imag();
  }
}

auto sse41_complex_scale_cf32(
    const std::complex<float>* in,
    float gain,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  auto* po = reinterpret_cast<float*>(out);
  const __m128 vg = _mm_set1_ps(gain);
  std::size_t k = 0;
  for (; k + 2 <= n; k += 2)
  {
    _mm_storeu_ps(po + 2 * k, _mm_mul_ps(_mm_loadu_ps(pin + 2 * k), vg));
  }
  for (; k < n; ++k)
  {
    out[k] = {in[k].real() * gain, in[k].imag() * gain};
  }
}

auto sse41_apply_window_cf32(
    const std::complex<float>* in,
    const float* win,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  auto* po = reinterpret_cast<float*>(out);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const __m128 w = _mm_loadu_ps(win + k);
    const __m128 w_lo = _mm_unpacklo_ps(w, w);
    const __m128 w_hi = _mm_unpackhi_ps(w, w);
    _mm_storeu_ps(po + 2 * k, _mm_mul_ps(_mm_loadu_ps(pin + 2 * k), w_lo));
    _mm_storeu_ps(po + 2 * k + 4, _mm_mul_ps(_mm_loadu_ps(pin + 2 * k + 4), w_hi));
  }
  for (; k < n; ++k)
  {
    out[k] = {in[k].real() * win[k], in[k].imag() * win[k]};
  }
}

auto sse41_apply_window_f32(
    const float* in,
    const float* win,
    float* out,
    std::size_t n) noexcept -> void
{
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    _mm_storeu_ps(out + k, _mm_mul_ps(_mm_loadu_ps(in + k), _mm_loadu_ps(win + k)));
  }
  for (; k < n; ++k)
  {
    out[k] = in[k] * win[k];
  }
}

auto sse41_dot_f32(
    const float* a,
    const float* b,
    std::size_t n) noexcept -> float
{
  __m128 acc0 = _mm_setzero_ps();
  __m128 acc1 = _mm_setzero_ps();
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + k), _mm_loadu_ps(b + k)));
    acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a + k + 4), _mm_loadu_ps(b + k + 4)));
  }
  for (; k + 4 <= n; k += 4)
  {
    acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + k), _mm_loadu_ps(b + k)));
  }
  float sum = hsum_ps(_mm_add_ps(acc0, acc1));
  for (; k < n; ++k)
  {
    sum += a[k] * b[k];
  }
  return sum;
}

auto sse41_dot_cf32_f32(
    const std::complex<float>* iq,
    const float* taps,
    std::size_t n) noexcept -> std::complex<float>
{
  const auto* piq = reinterpret_cast<const float*>(iq);
  __m128 acc0 = _mm_setzero_ps();
  __m128 acc1 = _mm_setzero_ps();
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const __m128 h = _mm_loadu_ps(taps + k);
    acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(piq + 2 * k), _mm_unpacklo_ps(h, h)));
    acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(piq + 2 * k + 4), _mm_unpackhi_ps(h, h)));
  }
  const __m128 sum2 = _mm_add_ps(acc0, acc1);
  const __m128 hi = _mm_movehl_ps(sum2, sum2);
  const __m128 pair = _mm_add_ps(sum2, hi);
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

auto sse41_dot_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::size_t n) noexcept -> std::complex<float>
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  __m128 acc = _mm_setzero_ps();
  std::size_t k = 0;
  for (; k + 2 <= n; k += 2)
  {
    acc = _mm_add_ps(acc, cmul_sse(_mm_loadu_ps(pa + 2 * k), _mm_loadu_ps(pb + 2 * k)));
  }
  const __m128 pair = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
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

auto sse41_dot_conj_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::size_t n) noexcept -> std::complex<float>
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  __m128 acc = _mm_setzero_ps();
  std::size_t k = 0;
  for (; k + 2 <= n; k += 2)
  {
    acc = _mm_add_ps(acc, cconj_mul_sse(_mm_loadu_ps(pa + 2 * k), _mm_loadu_ps(pb + 2 * k)));
  }
  const __m128 pair = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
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

auto sse41_energy_f32(const float* in, std::size_t n) noexcept -> float
{
  return sse41_dot_f32(in, in, n);
}

auto sse41_energy_cf32(const std::complex<float>* in, std::size_t n) noexcept -> float
{
  const auto* p = reinterpret_cast<const float*>(in);
  return sse41_dot_f32(p, p, 2 * n);
}

auto sse41_deinterleave_cf32(
    const std::complex<float>* in,
    float* out_i,
    float* out_q,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const __m128 v0 = _mm_loadu_ps(pin + 2 * k);
    const __m128 v1 = _mm_loadu_ps(pin + 2 * k + 4);
    _mm_storeu_ps(out_i + k, _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0)));
    _mm_storeu_ps(out_q + k, _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1)));
  }
  for (; k < n; ++k)
  {
    out_i[k] = in[k].real();
    out_q[k] = in[k].imag();
  }
}

auto sse41_interleave_cf32(
    const float* in_i,
    const float* in_q,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  auto* po = reinterpret_cast<float*>(out);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const __m128 vi = _mm_loadu_ps(in_i + k);
    const __m128 vq = _mm_loadu_ps(in_q + k);
    _mm_storeu_ps(po + 2 * k, _mm_unpacklo_ps(vi, vq));
    _mm_storeu_ps(po + 2 * k + 4, _mm_unpackhi_ps(vi, vq));
  }
  for (; k < n; ++k)
  {
    out[k] = {in_i[k], in_q[k]};
  }
}

auto sse41_ci16_to_cf32(
    const iq16_t* in,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const int16_t*>(in);
  auto* po = reinterpret_cast<float*>(out);
  const __m128 scale = _mm_set1_ps(1.0f / 32768.0f);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + 2 * k));
    const __m128i lo32 = _mm_cvtepi16_epi32(raw);
    const __m128i hi32 = _mm_cvtepi16_epi32(_mm_srli_si128(raw, 8));
    _mm_storeu_ps(po + 2 * k, _mm_mul_ps(_mm_cvtepi32_ps(lo32), scale));
    _mm_storeu_ps(po + 2 * k + 4, _mm_mul_ps(_mm_cvtepi32_ps(hi32), scale));
  }
  for (; k < n; ++k)
  {
    out[k] = in[k].to_cf32();
  }
}

auto sse41_cf32_to_ci16(
    const std::complex<float>* in,
    iq16_t* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  auto* po = reinterpret_cast<int16_t*>(out);
  const __m128 scale = _mm_set1_ps(32768.0f);
  const __m128 vmin = _mm_set1_ps(-32768.0f);
  const __m128 vmax = _mm_set1_ps(32767.0f);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const __m128 f0 = _mm_min_ps(_mm_max_ps(_mm_mul_ps(_mm_loadu_ps(pin + 2 * k), scale), vmin), vmax);
    const __m128 f1 = _mm_min_ps(_mm_max_ps(_mm_mul_ps(_mm_loadu_ps(pin + 2 * k + 4), scale), vmin), vmax);
    const __m128i packed = _mm_packs_epi32(_mm_cvtps_epi32(f0), _mm_cvtps_epi32(f1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(po + 2 * k), packed);
  }
  for (; k < n; ++k)
  {
    const float sr = std::clamp(in[k].real() * 32768.0f, -32768.0f, 32767.0f);
    const float si = std::clamp(in[k].imag() * 32768.0f, -32768.0f, 32767.0f);
    out[k] = {static_cast<int16_t>(std::lrintf(sr)), static_cast<int16_t>(std::lrintf(si))};
  }
}

auto sse41_cu8_to_cf32(
    const iqu8_t* in,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const uint8_t*>(in);
  auto* po = reinterpret_cast<float*>(out);
  const __m128 scale = _mm_set1_ps(1.0f / 127.5f);
  const __m128 bias = _mm_set1_ps(-1.0f);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pin + 2 * k));
    const __m128i lo32 = _mm_cvtepu8_epi32(raw8);
    const __m128i hi32 = _mm_cvtepu8_epi32(_mm_srli_si128(raw8, 4));
    _mm_storeu_ps(po + 2 * k, _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(lo32), scale), bias));
    _mm_storeu_ps(po + 2 * k + 4, _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(hi32), scale), bias));
  }
  for (; k < n; ++k)
  {
    out[k] = in[k].to_cf32();
  }
}

auto sse41_quantize_llr8_f32(
    const float* in,
    float scale,
    llr8_t* out,
    std::size_t n) noexcept -> void
{
  auto* po = reinterpret_cast<int8_t*>(out);
  const __m128 vscale = _mm_set1_ps(scale);
  const __m128 vmin = _mm_set1_ps(-127.0f);
  const __m128 vmax = _mm_set1_ps(127.0f);
  std::size_t k = 0;
  for (; k + 16 <= n; k += 16)
  {
    const __m128 f0 = _mm_min_ps(_mm_max_ps(_mm_mul_ps(_mm_loadu_ps(in + k + 0), vscale), vmin), vmax);
    const __m128 f1 = _mm_min_ps(_mm_max_ps(_mm_mul_ps(_mm_loadu_ps(in + k + 4), vscale), vmin), vmax);
    const __m128 f2 = _mm_min_ps(_mm_max_ps(_mm_mul_ps(_mm_loadu_ps(in + k + 8), vscale), vmin), vmax);
    const __m128 f3 = _mm_min_ps(_mm_max_ps(_mm_mul_ps(_mm_loadu_ps(in + k + 12), vscale), vmin), vmax);
    const __m128i p16_0 = _mm_packs_epi32(_mm_cvtps_epi32(f0), _mm_cvtps_epi32(f1));
    const __m128i p16_1 = _mm_packs_epi32(_mm_cvtps_epi32(f2), _mm_cvtps_epi32(f3));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(po + k), _mm_packs_epi16(p16_0, p16_1));
  }
  for (; k < n; ++k)
  {
    const float s = std::clamp(in[k] * scale, -127.0f, 127.0f);
    out[k] = llr8_t{static_cast<int32_t>(std::lrintf(s))};
  }
}

auto sse41_llr8_sat_add(
    const llr8_t* a,
    const llr8_t* b,
    llr8_t* out,
    std::size_t n) noexcept -> void
{
  const auto* pa = reinterpret_cast<const int8_t*>(a);
  const auto* pb = reinterpret_cast<const int8_t*>(b);
  auto* po = reinterpret_cast<int8_t*>(out);
  const __m128i floor_m127 = _mm_set1_epi8(-127);
  std::size_t k = 0;
  for (; k + 16 <= n; k += 16)
  {
    const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pa + k));
    const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + k));
    const __m128i sum = _mm_max_epi8(_mm_adds_epi8(va, vb), floor_m127);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(po + k), sum);
  }
  for (; k < n; ++k)
  {
    out[k] = llr8_t::sat_add(a[k], b[k]);
  }
}

auto sse41_nco_mix_cf32(
    const std::complex<float>* in_nullable,
    std::complex<float>* out,
    std::size_t n,
    uint64_t& phase_inout,
    uint64_t phase_inc,
    float sign) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in_nullable);
  auto* po = reinterpret_cast<float*>(out);

  const __m128 v_phase_scale = _mm_set1_ps(PI<float> / 2147483648.0f);
  const __m128 v_inv_pio2 = _mm_set1_ps(0.63661977236758134308f);
  const __m128 v_pio2_hi = _mm_set1_ps(1.57079625129699707031f);
  const __m128 v_pio2_lo = _mm_set1_ps(7.54978941586159635335e-8f);
  const __m128 v_s4 = _mm_set1_ps(0.00000275573192239859f);
  const __m128 v_s3 = _mm_set1_ps(-0.00019841270113829523f);
  const __m128 v_s2 = _mm_set1_ps(0.00833333376795053482f);
  const __m128 v_s1 = _mm_set1_ps(-0.16666667163372039795f);
  const __m128 v_c4 = _mm_set1_ps(0.00002480158728947673f);
  const __m128 v_c3 = _mm_set1_ps(-0.00138888892251998186f);
  const __m128 v_c2 = _mm_set1_ps(0.04166666790843010000f);
  const __m128 v_c1 = _mm_set1_ps(-0.5f);
  const __m128 v_one = _mm_set1_ps(1.0f);
  const __m128i v_one_i32 = _mm_set1_epi32(1);
  const __m128i v_sign_mask = _mm_set1_epi32(static_cast<int32_t>(0x80000000U));
  const __m128i v_nco_sign = _mm_set1_epi32(sign < 0.0f ? static_cast<int32_t>(0x80000000U) : 0);

  uint64_t p = phase_inout;
  __m128i p_lo = _mm_set_epi64x(static_cast<int64_t>(p + phase_inc), static_cast<int64_t>(p));
  __m128i p_hi = _mm_set_epi64x(static_cast<int64_t>(p + 3ULL * phase_inc), static_cast<int64_t>(p + 2ULL * phase_inc));
  const __m128i step4 = _mm_set1_epi64x(static_cast<int64_t>(4ULL * phase_inc));

  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const __m128 top_f = _mm_shuffle_ps(_mm_castsi128_ps(p_lo), _mm_castsi128_ps(p_hi), _MM_SHUFFLE(3, 1, 3, 1));
    p_lo = _mm_add_epi64(p_lo, step4);
    p_hi = _mm_add_epi64(p_hi, step4);

    const __m128 rad = _mm_mul_ps(_mm_cvtepi32_ps(_mm_castps_si128(top_f)), v_phase_scale);
    const __m128i q = _mm_cvtps_epi32(_mm_mul_ps(rad, v_inv_pio2));
    const __m128 qf = _mm_cvtepi32_ps(q);
    const __m128 r = _mm_sub_ps(_mm_sub_ps(rad, _mm_mul_ps(qf, v_pio2_hi)), _mm_mul_ps(qf, v_pio2_lo));
    const __m128 r2 = _mm_mul_ps(r, r);

    __m128 sp = _mm_add_ps(_mm_mul_ps(r2, v_s4), v_s3);
    sp = _mm_add_ps(_mm_mul_ps(r2, sp), v_s2);
    sp = _mm_add_ps(_mm_mul_ps(r2, sp), v_s1);
    const __m128 s = _mm_add_ps(r, _mm_mul_ps(_mm_mul_ps(r, r2), sp));

    __m128 cp = _mm_add_ps(_mm_mul_ps(r2, v_c4), v_c3);
    cp = _mm_add_ps(_mm_mul_ps(r2, cp), v_c2);
    cp = _mm_add_ps(_mm_mul_ps(r2, cp), v_c1);
    const __m128 c = _mm_add_ps(v_one, _mm_mul_ps(r2, cp));

    const __m128 swap_mask = _mm_castsi128_ps(_mm_slli_epi32(q, 31));
    const __m128 sin_base = _mm_blendv_ps(s, c, swap_mask);
    const __m128 cos_base = _mm_blendv_ps(c, s, swap_mask);

    const __m128 sin_sign = _mm_castsi128_ps(_mm_xor_si128(_mm_and_si128(_mm_slli_epi32(q, 30), v_sign_mask), v_nco_sign));
    const __m128 cos_sign = _mm_castsi128_ps(_mm_and_si128(_mm_slli_epi32(_mm_add_epi32(q, v_one_i32), 30), v_sign_mask));

    const __m128 vsin = _mm_xor_ps(sin_base, sin_sign);
    const __m128 vcos = _mm_xor_ps(cos_base, cos_sign);

    const __m128 tone0 = _mm_unpacklo_ps(vcos, vsin);
    const __m128 tone1 = _mm_unpackhi_ps(vcos, vsin);

    if (pin == nullptr)
    {
      _mm_storeu_ps(po + 2 * k, tone0);
      _mm_storeu_ps(po + 2 * k + 4, tone1);
    }
    else
    {
      _mm_storeu_ps(po + 2 * k, cmul_sse(_mm_loadu_ps(pin + 2 * k), tone0));
      _mm_storeu_ps(po + 2 * k + 4, cmul_sse(_mm_loadu_ps(pin + 2 * k + 4), tone1));
    }
  }

  p += static_cast<uint64_t>(k) * phase_inc;
  scalar::nco_mix_tail(in_nullable, out, k, n, p, phase_inc, sign);
  phase_inout = p;
}

// Vector operations for the power-of-two FFT kernels (fft_dit_simd.hpp): two
// interleaved complex values per register. No FMA here, so the multiplies are
// mul + addsub.
struct sse41_fft_ops
{
  using T = float;
  using v = __m128;
  static constexpr std::size_t K = 2;

  // Complex conjugate of each value, and the K values in reverse order (the
  // real FFT's k / m - k pairing, rfft_kernels.hpp).
  SIG_ALWAYS_INLINE static auto conj(__m128 x) noexcept -> __m128
  {
    return _mm_xor_ps(x, _mm_setr_ps(0.0F, -0.0F, 0.0F, -0.0F));
  }
  SIG_ALWAYS_INLINE static auto reverse(__m128 x) noexcept -> __m128
  {
    return _mm_shuffle_ps(x, x, 0x4E);
  }

  SIG_ALWAYS_INLINE static auto load(const std::complex<float>* p) noexcept -> v
  {
    return _mm_loadu_ps(reinterpret_cast<const float*>(p));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<float>* p, v x) noexcept -> void
  {
    _mm_storeu_ps(reinterpret_cast<float*>(p), x);
  }
  SIG_ALWAYS_INLINE static auto load_tw(const float* p) noexcept -> v
  {
    return _mm_load_ps(p);
  }
  SIG_ALWAYS_INLINE static auto add(v a, v b) noexcept -> v
  {
    return _mm_add_ps(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(v a, v b) noexcept -> v
  {
    return _mm_sub_ps(a, b);
  }
  SIG_ALWAYS_INLINE static auto scale(v a, float s) noexcept -> v
  {
    return _mm_mul_ps(a, _mm_set1_ps(s));
  }
  SIG_ALWAYS_INLINE static auto swap_ri(v x) noexcept -> v
  {
    return _mm_shuffle_ps(x, x, 0xB1);
  }
  // Real or imaginary part of each complex, duplicated over its pair.
  SIG_ALWAYS_INLINE static auto dup_re(v x) noexcept -> v
  {
    return _mm_moveldup_ps(x);
  }
  SIG_ALWAYS_INLINE static auto dup_im(v x) noexcept -> v
  {
    return _mm_movehdup_ps(x);
  }
  // acc + x * s: SSE4.1 has no fused multiply-add.
  SIG_ALWAYS_INLINE static auto madd(v acc, v x, float s) noexcept -> v
  {
    return _mm_add_ps(acc, _mm_mul_ps(x, _mm_set1_ps(s)));
  }
  SIG_ALWAYS_INLINE static auto negate(v x) noexcept -> v
  {
    return _mm_xor_ps(x, _mm_set1_ps(-0.0F));
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto tw_mul(v x, v wr, v wi) noexcept -> v
  {
    const v r = _mm_mul_ps(x, wr);
    const v c = _mm_mul_ps(swap_ri(x), wi);
    return Inv ? _mm_addsub_ps(r, negate(c)) : _mm_addsub_ps(r, c);
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto rot(v x) noexcept -> v
  {
    const v sign = Inv ? _mm_setr_ps(-0.0F, 0.0F, -0.0F, 0.0F) : _mm_setr_ps(0.0F, -0.0F, 0.0F, -0.0F);
    return _mm_xor_ps(swap_ri(x), sign);
  }
  // a + i b is addsub(a, swap b), a - i b is addsub(a, -swap b).
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto pm_rot(v a, v b, v& p, v& m) noexcept -> void
  {
    const v s = swap_ri(b);
    const v plus_i = _mm_addsub_ps(a, s);
    const v minus_i = _mm_addsub_ps(a, negate(s));
    p = Inv ? plus_i : minus_i;
    m = Inv ? minus_i : plus_i;
  }
  SIG_ALWAYS_INLINE static auto transpose(const v* in, v* out) noexcept -> void
  {
    const __m128d d0 = _mm_castps_pd(in[0]);
    const __m128d d1 = _mm_castps_pd(in[1]);
    out[0] = _mm_castpd_ps(_mm_unpacklo_pd(d0, d1));
    out[1] = _mm_castpd_ps(_mm_unpackhi_pd(d0, d1));
  }
};

// The same operations on complex<double>, one value per register.
struct sse41_fft_ops_f64
{
  using T = double;
  using v = __m128d;
  static constexpr std::size_t K = 1;

  // Complex conjugate of each value, and the K values in reverse order (the
  // real FFT's k / m - k pairing, rfft_kernels.hpp).
  SIG_ALWAYS_INLINE static auto conj(__m128d x) noexcept -> __m128d
  {
    return _mm_xor_pd(x, _mm_setr_pd(0.0, -0.0));
  }
  SIG_ALWAYS_INLINE static auto reverse(__m128d x) noexcept -> __m128d
  {
    return x;
  }

  SIG_ALWAYS_INLINE static auto load(const std::complex<double>* p) noexcept -> v
  {
    return _mm_loadu_pd(reinterpret_cast<const double*>(p));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<double>* p, v x) noexcept -> void
  {
    _mm_storeu_pd(reinterpret_cast<double*>(p), x);
  }
  SIG_ALWAYS_INLINE static auto load_tw(const double* p) noexcept -> v
  {
    return _mm_load_pd(p);
  }
  SIG_ALWAYS_INLINE static auto add(v a, v b) noexcept -> v
  {
    return _mm_add_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(v a, v b) noexcept -> v
  {
    return _mm_sub_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto scale(v a, double s) noexcept -> v
  {
    return _mm_mul_pd(a, _mm_set1_pd(s));
  }
  SIG_ALWAYS_INLINE static auto swap_ri(v x) noexcept -> v
  {
    return _mm_shuffle_pd(x, x, 1);
  }
  SIG_ALWAYS_INLINE static auto dup_re(v x) noexcept -> v
  {
    return _mm_movedup_pd(x);
  }
  SIG_ALWAYS_INLINE static auto dup_im(v x) noexcept -> v
  {
    return _mm_unpackhi_pd(x, x);
  }
  SIG_ALWAYS_INLINE static auto madd(v acc, v x, double s) noexcept -> v
  {
    return _mm_add_pd(acc, _mm_mul_pd(x, _mm_set1_pd(s)));
  }
  SIG_ALWAYS_INLINE static auto negate(v x) noexcept -> v
  {
    return _mm_xor_pd(x, _mm_set1_pd(-0.0));
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto tw_mul(v x, v wr, v wi) noexcept -> v
  {
    const v r = _mm_mul_pd(x, wr);
    const v c = _mm_mul_pd(swap_ri(x), wi);
    return Inv ? _mm_addsub_pd(r, negate(c)) : _mm_addsub_pd(r, c);
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto rot(v x) noexcept -> v
  {
    const v sign = Inv ? _mm_setr_pd(-0.0, 0.0) : _mm_setr_pd(0.0, -0.0);
    return _mm_xor_pd(swap_ri(x), sign);
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto pm_rot(v a, v b, v& p, v& m) noexcept -> void
  {
    const v s = swap_ri(b);
    const v plus_i = _mm_addsub_pd(a, s);
    const v minus_i = _mm_addsub_pd(a, negate(s));
    p = Inv ? plus_i : minus_i;
    m = Inv ? minus_i : plus_i;
  }
  SIG_ALWAYS_INLINE static auto transpose(const v* in, v* out) noexcept -> void
  {
    out[0] = in[0];
  }
};

// Decimation-in-time FFT: the shared kernels of fft_dit_simd.hpp on this target.
using sse41_dit = fft_dit_simd<sse41_fft_ops>;

auto sse41_fft_dit_cf32(
    const std::complex<float>* in,
    std::complex<float>* out,
    const sig::detail::fft_dit::layout_t& layout,
    const uint32_t* first_dest,
    const float* tw,
    std::complex<float>* scratch,
    bool inverse) noexcept -> void
{
  sig::detail::fft_dit::execute<sse41_dit>(in, out, layout, first_dest, tw, inverse, scratch);
}

auto sse41_fft_stockham_stage_cf32(
    const std::complex<float>* src,
    std::complex<float>* dst,
    const std::complex<float>* twiddles,
    std::size_t radix,
    std::size_t sub_len,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_simd<sse41_fft_ops>::stage(src, dst, twiddles, radix, sub_len, next_stride, inverse);
}

auto sse41_ldpc_qc_layer_f32(
    float* post_rot,
    float* c2v_base,
    std::size_t deg,
    std::size_t z,
    float norm_factor,
    float offset_beta) noexcept -> void
{
  const __m128 v_inf = _mm_set1_ps(1.0e9f);
  const __m128 v_abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
  const __m128 v_sign_mask = _mm_castsi128_ps(_mm_set1_epi32(static_cast<int32_t>(0x80000000U)));
  const __m128 v_alpha = _mm_set1_ps(norm_factor);
  const __m128 v_beta = _mm_set1_ps(offset_beta);
  const __m128 v_zero = _mm_setzero_ps();
  const __m128 v_cap32 = _mm_set1_ps(32.0f);
  const __m128 v_cap64 = _mm_set1_ps(64.0f);
  const __m128 v_ncap64 = _mm_set1_ps(-64.0f);

  std::size_t k = 0;
  for (; k + 4 <= z; k += 4)
  {
    __m128 min1 = v_inf;
    __m128 min2 = v_inf;
    __m128i min1_idx = _mm_setzero_si128();
    __m128 row_sign = v_zero;

    for (std::size_t j = 0; j < deg; ++j)
    {
      const std::size_t idx = j * z + k;
      const __m128 q = _mm_sub_ps(_mm_loadu_ps(post_rot + idx), _mm_loadu_ps(c2v_base + idx));
      _mm_storeu_ps(post_rot + idx, q);

      row_sign = _mm_xor_ps(row_sign, _mm_and_ps(q, v_sign_mask));
      const __m128 mag = _mm_and_ps(q, v_abs_mask);

      const __m128 lt1 = _mm_cmplt_ps(mag, min1);
      const __m128 lt2 = _mm_cmplt_ps(mag, min2);
      min2 = _mm_blendv_ps(_mm_blendv_ps(min2, mag, lt2), min1, lt1);
      min1 = _mm_blendv_ps(min1, mag, lt1);
      const __m128i v_j = _mm_set1_epi32(static_cast<int32_t>(j));
      min1_idx = _mm_blendv_epi8(min1_idx, v_j, _mm_castps_si128(lt1));
    }

    for (std::size_t j = 0; j < deg; ++j)
    {
      const std::size_t idx = j * z + k;
      const __m128 q = _mm_loadu_ps(post_rot + idx);
      const __m128 is_min1 = _mm_castsi128_ps(_mm_cmpeq_epi32(min1_idx, _mm_set1_epi32(static_cast<int32_t>(j))));
      const __m128 raw_mag = _mm_blendv_ps(min1, min2, is_min1);
      const __m128 scaled = _mm_min_ps(_mm_max_ps(_mm_sub_ps(_mm_mul_ps(v_alpha, raw_mag), v_beta), v_zero), v_cap32);
      const __m128 ext_sign = _mm_xor_ps(row_sign, _mm_and_ps(q, v_sign_mask));
      const __m128 r_new = _mm_or_ps(scaled, ext_sign);
      _mm_storeu_ps(c2v_base + idx, r_new);
      const __m128 post_new = _mm_max_ps(_mm_min_ps(_mm_add_ps(q, r_new), v_cap64), v_ncap64);
      _mm_storeu_ps(post_rot + idx, post_new);
    }
  }
  scalar::ldpc_qc_layer_tail(post_rot, c2v_base, deg, z, k, norm_factor, offset_beta);
}

auto sse41_turbo_lte_siso_f32(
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
    // The batch kernel on a single lane: the normalized MAP recursion in
    // scalar code, 8-9x the log-domain one, whose every max* calls log1p
    // and exp.
    turbo_lte_siso_batch_linear<1>(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
    return;
  }
  scalar::turbo_lte_siso_scalar(sys, apriori, par, tail6, k, ext_scale, false, alpha_scratch, ext_out, app_out);
}

auto sse41_viterbi_forward_i16(
    const viterbi_trellis_t& trellis,
    const llr8_t* llrs,
    std::size_t steps,
    int16_t* metrics,
    int16_t* scratch,
    uint8_t* decisions,
    std::size_t row_bytes) noexcept -> int16_t*
{
  return scalar::viterbi_forward_target(trellis, llrs, steps, metrics, scratch, decisions, row_bytes,
                                        [](auto... a) noexcept { return acs_i16_sse(a...); },
                                        [](auto... a) noexcept { return acs_i16_sse_sym(a...); });
}

auto sse41_crc32_ieee(uint32_t state, const uint8_t* data, std::size_t len) noexcept -> uint32_t
{
#if defined(__PCLMUL__) && defined(__SSE4_1__)
  return crc32_ieee_clmul(state, data, len);
#else
  return scalar::crc32_ref_scalar<0xEDB88320U>(state, data, len);
#endif
}

auto sse41_crc32c(uint32_t state, const uint8_t* data, std::size_t len) noexcept -> uint32_t
{
#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
  return crc32c_sse42(state, data, len);
#else
  return scalar::crc32_ref_scalar<0x82F63B78U>(state, data, len);
#endif
}


auto sse41_polar_f_minsum_f32(
    const float* parent,
    float* child,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_f_minsum_generic(parent, child, half, count);
}

auto sse41_polar_g_step_f32(
    const float* parent,
    const uint8_t* left_psum,
    float* child,
    uint8_t* parent_psum,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_g_step_generic(parent, left_psum, child, parent_psum, half, count);
}

auto sse41_polar_node_metrics_f32(
    const float* llr,
    std::size_t len,
    float* p0_out,
    float* p1_out) noexcept -> void
{
  polar_node_metrics_generic(llr, len, p0_out, p1_out);
}

auto sse41_polar_hard_decide_f32(
    const float* llr,
    uint8_t* psum,
    float* mag,
    std::size_t len) noexcept -> uint32_t
{
  return polar_hard_decide_generic(llr, psum, mag, len);
}

auto sse41_polar_psum_combine_u8(
    const uint8_t* child,
    uint8_t* parent,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_psum_combine_generic(child, parent, half, count);
}

auto sse41_polar_transform_u8(uint8_t* bits, std::size_t n) noexcept -> void
{
  polar_transform_bytes_generic(bits, n);
}


auto sse41_fft_stockham_l1_cf32(
    const std::complex<float>* src,
    std::complex<float>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_simd<sse41_fft_ops>::stage(src, dst, nullptr, radix, 1, next_stride, inverse);
}

// Double precision.
auto sse41_fft_dit_cf64(
    const std::complex<double>* in,
    std::complex<double>* out,
    const sig::detail::fft_dit::layout_t& layout,
    const uint32_t* first_dest,
    const double* tw,
    std::complex<double>* scratch,
    bool inverse) noexcept -> void
{
  sig::detail::fft_dit::execute<fft_dit_simd<sse41_fft_ops_f64>>(in, out, layout, first_dest, tw, inverse, scratch);
}

auto sse41_fft_stockham_stage_cf64(
    const std::complex<double>* src,
    std::complex<double>* dst,
    const std::complex<double>* twiddles,
    std::size_t radix,
    std::size_t sub_len,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_simd<sse41_fft_ops_f64>::stage(src, dst, twiddles, radix, sub_len, next_stride, inverse);
}

auto sse41_fft_stockham_l1_cf64(
    const std::complex<double>* src,
    std::complex<double>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_simd<sse41_fft_ops_f64>::stage(src, dst, nullptr, radix, 1, next_stride, inverse);
}


auto sse41_polar_batch_hard_u8(const float* llr, uint8_t* psum, std::size_t count) noexcept -> void
{
  polar_batch_hard_generic(llr, psum, count);
}

auto sse41_polar_batch_llr_sum_f32(const float* llr, std::size_t len, std::size_t batch, float* sums) noexcept -> void
{
  polar_batch_llr_sum_generic(llr, len, batch, sums);
}

auto sse41_polar_batch_spc_u8(
    const float* llr,
    uint8_t* psum,
    std::size_t len,
    std::size_t batch,
    uint8_t* parity,
    uint32_t* argmin) noexcept -> void
{
  polar_batch_spc_generic(llr, psum, len, batch, parity, argmin);
}

auto sse41_polar_batch_transform_u8(uint8_t* bits, std::size_t n, std::size_t batch) noexcept -> void
{
  polar_batch_transform_generic(bits, n, batch);
}

auto sse41_polar_batch_interleave_f32(
    const float* src,
    std::size_t src_stride,
    float* dst,
    std::size_t n,
    std::size_t batch,
    std::size_t rows) noexcept -> void
{
  polar_batch_interleave_generic(src, src_stride, dst, 0, n, batch, rows);
}

// Composed from this target's own dot and energy, which are hand-written
// intrinsics: two sweeps of a window that fits in L1 cost far less than the
// second dispatch they replace. A single fused sweep written generically
// measured 4.3 ns per tap against these two at 0.2, because the real-imaginary
// swap a complex dot needs is a shuffle the vectorizer will not produce from an
// index expression -- which is what cmul_sse41 exists to spell.
auto sse41_adaptive_fir_eval_cf32(
    const std::complex<float>* win,
    const std::complex<float>* weights,
    std::size_t n,
    std::complex<float>* y_out,
    float* energy_out) noexcept -> void
{
  *y_out = sse41_dot_cf32(win, weights, n);
  *energy_out = sse41_energy_cf32(win, n);
}

auto sse41_fir_block_cf32(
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

auto sse41_fir_block_gather_cf32(
    const std::complex<float>* const* windows,
    const float* bank_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t arm_stride,
    std::complex<float>* out) noexcept -> void
{
  fir_block_gather_cf32_generic(windows, bank_dup, n_taps, count, arm_stride, out);
}

auto sse41_fir_block_f32(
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

struct sse41_xcorr_f32_ops
{
  using V = __m128;
  static constexpr std::size_t W = 4;
  static SIG_ALWAYS_INLINE auto zero() noexcept -> V { return _mm_setzero_ps(); }
  static SIG_ALWAYS_INLINE auto set1(float v) noexcept -> V { return _mm_set1_ps(v); }
  static SIG_ALWAYS_INLINE auto loadu(const float* p) noexcept -> V { return _mm_loadu_ps(p); }
  static SIG_ALWAYS_INLINE auto store(float* p, V v) noexcept -> void { _mm_storeu_ps(p, v); }
  static SIG_ALWAYS_INLINE auto fma(V a, V b, V c) noexcept -> V { return _mm_add_ps(_mm_mul_ps(a, b), c); }
  static SIG_ALWAYS_INLINE auto add_swapneg(V p, V q) noexcept -> V { return _mm_add_ps(p, _mm_xor_ps(_mm_shuffle_ps(q, q, _MM_SHUFFLE(2, 3, 0, 1)), _mm_set_ps(-0.0f, 0.0f, -0.0f, 0.0f))); }
};
struct sse41_xcorr_f64_ops
{
  using V = __m128d;
  static constexpr std::size_t W = 2;
  static SIG_ALWAYS_INLINE auto zero() noexcept -> V { return _mm_setzero_pd(); }
  static SIG_ALWAYS_INLINE auto set1(double v) noexcept -> V { return _mm_set1_pd(v); }
  static SIG_ALWAYS_INLINE auto loadu(const double* p) noexcept -> V { return _mm_loadu_pd(p); }
  static SIG_ALWAYS_INLINE auto store(double* p, V v) noexcept -> void { _mm_storeu_pd(p, v); }
  static SIG_ALWAYS_INLINE auto fma(V a, V b, V c) noexcept -> V { return _mm_add_pd(_mm_mul_pd(a, b), c); }
  static SIG_ALWAYS_INLINE auto add_swapneg(V p, V q) noexcept -> V { return _mm_add_pd(p, _mm_xor_pd(_mm_shuffle_pd(q, q, 1), _mm_set_pd(-0.0, 0.0))); }
};

auto sse41_xcorr_direct_f32(
    const float* x,
    std::size_t nx,
    const float* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    float* out) noexcept -> void
{
  xcorr_direct_real<sse41_xcorr_f32_ops, 4>(x, nx, y, ny, lo, count, out);
}

auto sse41_xcorr_direct_cf32(
    const std::complex<float>* x,
    std::size_t nx,
    const std::complex<float>* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    std::complex<float>* out) noexcept -> void
{
  xcorr_direct_complex<sse41_xcorr_f32_ops, 4>(x, nx, y, ny, lo, count, out);
}

auto sse41_xcorr_direct_f64(
    const double* x,
    std::size_t nx,
    const double* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    double* out) noexcept -> void
{
  xcorr_direct_real<sse41_xcorr_f64_ops, 4>(x, nx, y, ny, lo, count, out);
}

auto sse41_fs_transpose_cf32(
    const std::complex<float>* src,
    std::size_t src_stride,
    std::complex<float>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void
{
  fs_transpose_simd<sse41_fft_ops>(src, src_stride, dst, dst_stride, rows, cols);
}

auto sse41_fs_twiddle_cf32(
    const std::complex<float>* in,
    std::complex<float>* out,
    const std::complex<float>* hi,
    const std::complex<float>* lo,
    std::size_t n,
    std::size_t low,
    bool inverse) noexcept -> void
{
  inverse ? fs_twiddle_simd<sse41_fft_ops, true>(in, out, hi, lo, n, low) : fs_twiddle_simd<sse41_fft_ops, false>(in, out, hi, lo, n, low);
}

auto sse41_fs_transpose_cf64(
    const std::complex<double>* src,
    std::size_t src_stride,
    std::complex<double>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void
{
  fs_transpose_simd<sse41_fft_ops_f64>(src, src_stride, dst, dst_stride, rows, cols);
}

auto sse41_fs_twiddle_cf64(
    const std::complex<double>* in,
    std::complex<double>* out,
    const std::complex<double>* hi,
    const std::complex<double>* lo,
    std::size_t n,
    std::size_t low,
    bool inverse) noexcept -> void
{
  inverse ? fs_twiddle_simd<sse41_fft_ops_f64, true>(in, out, hi, lo, n, low) : fs_twiddle_simd<sse41_fft_ops_f64, false>(in, out, hi, lo, n, low);
}

auto sse41_rfft_twist_cf32(
    const std::complex<float>* in,
    const std::complex<float>* tw,
    std::complex<float>* out,
    std::size_t m,
    std::size_t k_end,
    bool inverse) noexcept -> void
{
  inverse ? rfft_twist_simd<sse41_fft_ops, true>(in, tw, out, m, k_end) : rfft_twist_simd<sse41_fft_ops, false>(in, tw, out, m, k_end);
}

auto sse41_rfft_twist_cf64(
    const std::complex<double>* in,
    const std::complex<double>* tw,
    std::complex<double>* out,
    std::size_t m,
    std::size_t k_end,
    bool inverse) noexcept -> void
{
  inverse ? rfft_twist_simd<sse41_fft_ops_f64, true>(in, tw, out, m, k_end) : rfft_twist_simd<sse41_fft_ops_f64, false>(in, tw, out, m, k_end);
}

auto sse41_xcorr_direct_cf64(
    const std::complex<double>* x,
    std::size_t nx,
    const std::complex<double>* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    std::complex<double>* out) noexcept -> void
{
  xcorr_direct_complex<sse41_xcorr_f64_ops, 4>(x, nx, y, ny, lo, count, out);
}

auto sse41_resamp_arb_block_cf32(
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

auto sse41_fm_discriminate_cf32(
    const std::complex<float>* in,
    std::complex<float> prev,
    float gain,
    float* out,
    std::size_t n) noexcept -> void
{
  fm_discriminate_generic(in, prev, gain, out, n);
}

auto sse41_fm_modulate_cf32(const float* in, float scale, uint32_t& phase_inout, std::complex<float>* out, std::size_t n) noexcept -> void
{
  fm_modulate_generic(in, scale, phase_inout, out, n);
}

auto sse41_resamp_arb_block_f32(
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

auto sse41_turbo_lte_siso_batch_i16(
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

auto sse41_turbo_lte_siso_batch_f32(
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

const target_table_t SSE41_TABLE = {
    .arch = arch_e::sse41,
    .name = "sse41",
    .complex_mul_cf32 = sse41_complex_mul_cf32,
    .complex_conj_mul_cf32 = sse41_complex_conj_mul_cf32,
    .complex_mag_sq_cf32 = sse41_complex_mag_sq_cf32,
    .complex_scale_cf32 = sse41_complex_scale_cf32,
    .apply_window_cf32 = sse41_apply_window_cf32,
    .apply_window_f32 = sse41_apply_window_f32,
    .dot_f32 = sse41_dot_f32,
    .dot_cf32_f32 = sse41_dot_cf32_f32,
    .dot_cf32 = sse41_dot_cf32,
    .dot_conj_cf32 = sse41_dot_conj_cf32,
    .energy_f32 = sse41_energy_f32,
    .energy_cf32 = sse41_energy_cf32,
    .deinterleave_cf32 = sse41_deinterleave_cf32,
    .interleave_cf32 = sse41_interleave_cf32,
    .ci16_to_cf32 = sse41_ci16_to_cf32,
    .cf32_to_ci16 = sse41_cf32_to_ci16,
    .cu8_to_cf32 = sse41_cu8_to_cf32,
    .quantize_llr8_f32 = sse41_quantize_llr8_f32,
    .llr8_sat_add = sse41_llr8_sat_add,
    .nco_mix_cf32 = sse41_nco_mix_cf32,
    .fft_stockham_stage_cf32 = sse41_fft_stockham_stage_cf32,
    .viterbi_forward_i16 = sse41_viterbi_forward_i16,
    .crc32_ieee = sse41_crc32_ieee,
    .crc32c = sse41_crc32c,
    .ldpc_qc_layer_f32 = sse41_ldpc_qc_layer_f32,
    .turbo_lte_siso_f32 = sse41_turbo_lte_siso_f32,
    .polar_f_minsum_f32 = sse41_polar_f_minsum_f32,
    .polar_g_step_f32 = sse41_polar_g_step_f32,
    .polar_node_metrics_f32 = sse41_polar_node_metrics_f32,
    .polar_hard_decide_f32 = sse41_polar_hard_decide_f32,
    .polar_psum_combine_u8 = sse41_polar_psum_combine_u8,
    .polar_transform_u8 = sse41_polar_transform_u8,
    .fft_dit_cf32 = sse41_fft_dit_cf32,
    .fft_stockham_l1_cf32 = sse41_fft_stockham_l1_cf32,
    // The scalar set (to 24) in one-value registers: CPUs with SSE4.1 but no
    // AVX2 predate 2013, and the full set would be another 100 KB here.
    .fft_small_cf32 = &sig::detail::fft_small::KERNELS<x86_small_ops<false>>,
    .fft_dit_cf64 = sse41_fft_dit_cf64,
    .fft_stockham_stage_cf64 = sse41_fft_stockham_stage_cf64,
    .fft_stockham_l1_cf64 = sse41_fft_stockham_l1_cf64,
    .fft_small_cf64 = &sig::detail::fft_small::KERNELS<x86_small_ops_f64<false>>,
    .fft_twopass_cf32 = fft_twopass_simd<sse_lanes_f32>::run,
    .fft_twopass_cf64 = fft_twopass_simd<sse_lanes_f64>::run,
    .fft_direct_cf32 = fft_direct_simd<sse_direct_ops_f32>::run,
    .fft_direct_cf64 = fft_direct_simd<sse_direct_ops_f64>::run,
    .polar_batch_hard_u8 = sse41_polar_batch_hard_u8,
    .polar_batch_llr_sum_f32 = sse41_polar_batch_llr_sum_f32,
    .polar_batch_spc_u8 = sse41_polar_batch_spc_u8,
    .polar_batch_transform_u8 = sse41_polar_batch_transform_u8,
    .polar_batch_interleave_f32 = sse41_polar_batch_interleave_f32,
    .turbo_lte_siso_batch_f32 = sse41_turbo_lte_siso_batch_f32,
    .turbo_lte_siso_batch_i16 = sse41_turbo_lte_siso_batch_i16,
    .adaptive_fir_eval_cf32 = sse41_adaptive_fir_eval_cf32,
    .fir_block_cf32 = sse41_fir_block_cf32,
    .fir_block_gather_cf32 = sse41_fir_block_gather_cf32,
    .fir_block_f32 = sse41_fir_block_f32,
    .xcorr_block_lags = {xcorr_block_lags<sse41_xcorr_f32_ops, 4, false>(), xcorr_block_lags<sse41_xcorr_f32_ops, 4, true>(),
                         xcorr_block_lags<sse41_xcorr_f64_ops, 4, false>(), xcorr_block_lags<sse41_xcorr_f64_ops, 4, true>()},
    .xcorr_direct_f32 = sse41_xcorr_direct_f32,
    .xcorr_direct_cf32 = sse41_xcorr_direct_cf32,
    .xcorr_direct_f64 = sse41_xcorr_direct_f64,
    .xcorr_direct_cf64 = sse41_xcorr_direct_cf64,
    .rfft_twist_cf32 = sse41_rfft_twist_cf32,
    .rfft_twist_cf64 = sse41_rfft_twist_cf64,
    .fs_transpose_cf32 = sse41_fs_transpose_cf32,
    .fs_transpose_cf64 = sse41_fs_transpose_cf64,
    .fs_twiddle_cf32 = sse41_fs_twiddle_cf32,
    .fs_twiddle_cf64 = sse41_fs_twiddle_cf64,
    .fft_colpass_cf32 = fft_colpass_simd<sse_lanes_f32>::run,
    .fft_colpass_cf64 = fft_colpass_simd<sse_lanes_f64>::run,
    .resamp_arb_block_cf32 = sse41_resamp_arb_block_cf32,
    .fm_discriminate_cf32 = sse41_fm_discriminate_cf32,
    .fm_modulate_cf32 = sse41_fm_modulate_cf32,
    .resamp_arb_block_f32 = sse41_resamp_arb_block_f32,
};

} // namespace

auto get_sse41_table() noexcept -> const target_table_t&
{
  return SSE41_TABLE;
}

} // namespace sig::simd::detail
