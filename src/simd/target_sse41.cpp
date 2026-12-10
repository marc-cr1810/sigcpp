// SPDX-License-Identifier: MIT
#include "simd/fft_kernels.hpp"
#include "simd/polar_kernels.hpp"
#include "simd/target_table.hpp"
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

auto sse41_fft_radix4_first_cf32(
    std::complex<float>* data,
    std::size_t n,
    bool inverse) noexcept -> void
{
  scalar::fft_radix4_first_scalar(data, n, inverse);
}

auto sse41_fft_radix2_stage_cf32(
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
      for (; j + 2 <= half_m; j += 2)
      {
        const __m128 u = _mm_loadu_ps(pu + 2 * j);
        const __m128 t = cmul_sse(_mm_loadu_ps(pv + 2 * j), _mm_loadu_ps(pw + 2 * j));
        _mm_storeu_ps(pu + 2 * j, _mm_add_ps(u, t));
        _mm_storeu_ps(pv + 2 * j, _mm_sub_ps(u, t));
      }
    }
    else
    {
      for (; j + 2 <= half_m; j += 2)
      {
        const __m128 u = _mm_loadu_ps(pu + 2 * j);
        const __m128 t = cconj_mul_sse(_mm_loadu_ps(pv + 2 * j), _mm_loadu_ps(pw + 2 * j));
        _mm_storeu_ps(pu + 2 * j, _mm_add_ps(u, t));
        _mm_storeu_ps(pv + 2 * j, _mm_sub_ps(u, t));
      }
    }
    scalar::fft_radix2_group_tail(u_ptr, v_ptr, twiddles, j, half_m, inverse);
  }
}

// Three fused radix-2 levels, 2 complex lanes at a time. See
// scalar::fft_radix8_group_tail for the twiddle row layout and why the legs are
// combined at distance 1, 2 and 4 rather than as a natural-order 8-point DFT.
template <bool Inverse>
SIG_NOINLINE auto sse41_fft_radix8_body(
    std::complex<float>* data,
    const std::complex<float>* tw8,
    std::size_t n,
    std::size_t l) noexcept -> void
{
  const auto tmul = [](__m128 a, __m128 b) noexcept -> __m128
  { return Inverse ? cconj_mul_sse(a, b) : cmul_sse(a, b); };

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
    for (; j + 2 <= l; j += 2)
    {
      const __m128 t1 = _mm_loadu_ps(w1 + 2 * j);
      const __m128 q1 = tmul(_mm_loadu_ps(p + 2 * (l + j)), t1);
      const __m128 q3 = tmul(_mm_loadu_ps(p + 2 * (3 * l + j)), t1);
      const __m128 q5 = tmul(_mm_loadu_ps(p + 2 * (5 * l + j)), t1);
      const __m128 q7 = tmul(_mm_loadu_ps(p + 2 * (7 * l + j)), t1);

      const __m128 x0 = _mm_loadu_ps(p + 2 * j);
      const __m128 x2 = _mm_loadu_ps(p + 2 * (2 * l + j));
      const __m128 x4 = _mm_loadu_ps(p + 2 * (4 * l + j));
      const __m128 x6 = _mm_loadu_ps(p + 2 * (6 * l + j));

      const __m128 a0 = _mm_add_ps(x0, q1);
      const __m128 a1 = _mm_sub_ps(x0, q1);
      const __m128 a2 = _mm_add_ps(x2, q3);
      const __m128 a3 = _mm_sub_ps(x2, q3);
      const __m128 a4 = _mm_add_ps(x4, q5);
      const __m128 a5 = _mm_sub_ps(x4, q5);
      const __m128 a6 = _mm_add_ps(x6, q7);
      const __m128 a7 = _mm_sub_ps(x6, q7);

      const __m128 t2a = _mm_loadu_ps(w2a + 2 * j);
      const __m128 t2b = _mm_loadu_ps(w2b + 2 * j);
      const __m128 r2 = tmul(a2, t2a);
      const __m128 r3 = tmul(a3, t2b);
      const __m128 r6 = tmul(a6, t2a);
      const __m128 r7 = tmul(a7, t2b);

      const __m128 b0 = _mm_add_ps(a0, r2);
      const __m128 b2 = _mm_sub_ps(a0, r2);
      const __m128 b1 = _mm_add_ps(a1, r3);
      const __m128 b3 = _mm_sub_ps(a1, r3);
      const __m128 b4 = _mm_add_ps(a4, r6);
      const __m128 b6 = _mm_sub_ps(a4, r6);
      const __m128 b5 = _mm_add_ps(a5, r7);
      const __m128 b7 = _mm_sub_ps(a5, r7);

      const __m128 s4 = tmul(b4, _mm_loadu_ps(w3a + 2 * j));
      const __m128 s5 = tmul(b5, _mm_loadu_ps(w3b + 2 * j));
      const __m128 s6 = tmul(b6, _mm_loadu_ps(w3c + 2 * j));
      const __m128 s7 = tmul(b7, _mm_loadu_ps(w3d + 2 * j));

      _mm_storeu_ps(p + 2 * j, _mm_add_ps(b0, s4));
      _mm_storeu_ps(p + 2 * (l + j), _mm_add_ps(b1, s5));
      _mm_storeu_ps(p + 2 * (2 * l + j), _mm_add_ps(b2, s6));
      _mm_storeu_ps(p + 2 * (3 * l + j), _mm_add_ps(b3, s7));
      _mm_storeu_ps(p + 2 * (4 * l + j), _mm_sub_ps(b0, s4));
      _mm_storeu_ps(p + 2 * (5 * l + j), _mm_sub_ps(b1, s5));
      _mm_storeu_ps(p + 2 * (6 * l + j), _mm_sub_ps(b2, s6));
      _mm_storeu_ps(p + 2 * (7 * l + j), _mm_sub_ps(b3, s7));
    }
    if (j < l)
    {
      scalar::fft_radix8_group_tail(data + base, tw8, j, l, Inverse);
    }
  }
}

auto sse41_fft_radix8_stage_cf32(
    std::complex<float>* data,
    const std::complex<float>* tw8,
    std::size_t n,
    std::size_t eighth_m,
    bool inverse) noexcept -> void
{
  if (inverse)
  {
    sse41_fft_radix8_body<true>(data, tw8, n, eighth_m);
  }
  else
  {
    sse41_fft_radix8_body<false>(data, tw8, n, eighth_m);
  }
}

auto sse41_fft_radix4_stage_cf32(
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
    for (; j + 2 <= quarter_m; j += 2)
    {
      const __m128 x0 = _mm_loadu_ps(p0 + 2 * j);
      const __m128 x1 = _mm_loadu_ps(p1 + 2 * j);
      const __m128 x2 = _mm_loadu_ps(p2 + 2 * j);
      const __m128 x3 = _mm_loadu_ps(p3 + 2 * j);
      const __m128 w1 = _mm_loadu_ps(pw1 + 2 * j);
      const __m128 w2a = _mm_loadu_ps(pw2_a + 2 * j);
      const __m128 w2b = _mm_loadu_ps(pw2_b + 2 * j);

      const __m128 t0 = inverse ? cconj_mul_sse(x1, w1) : cmul_sse(x1, w1);
      const __m128 t1 = inverse ? cconj_mul_sse(x3, w1) : cmul_sse(x3, w1);
      const __m128 u0 = _mm_add_ps(x0, t0);
      const __m128 u1 = _mm_sub_ps(x0, t0);
      const __m128 u2 = _mm_add_ps(x2, t1);
      const __m128 u3 = _mm_sub_ps(x2, t1);

      const __m128 t2 = inverse ? cconj_mul_sse(u2, w2a) : cmul_sse(u2, w2a);
      const __m128 t3 = inverse ? cconj_mul_sse(u3, w2b) : cmul_sse(u3, w2b);
      _mm_storeu_ps(p0 + 2 * j, _mm_add_ps(u0, t2));
      _mm_storeu_ps(p2 + 2 * j, _mm_sub_ps(u0, t2));
      _mm_storeu_ps(p1 + 2 * j, _mm_add_ps(u1, t3));
      _mm_storeu_ps(p3 + 2 * j, _mm_sub_ps(u1, t3));
    }
    scalar::fft_radix4_group_tail(base_ptr, tw1, tw2, j, quarter_m, inverse);
  }
}

// SSE4.1 has no FMA; these keep the odd-radix stage below readable and let the
// compiler contract them where the target does support it.
SIG_ALWAYS_INLINE auto sse_fmadd(__m128 a, __m128 b, __m128 c) noexcept -> __m128
{
  return _mm_add_ps(_mm_mul_ps(a, b), c);
}

SIG_ALWAYS_INLINE auto sse_fnmadd(__m128 a, __m128 b, __m128 c) noexcept -> __m128
{
  return _mm_sub_ps(c, _mm_mul_ps(a, b));
}

// Vectorized odd-radix Stockham stage, k-major. See the AVX2 copy in
// src/simd/target_avx2.cpp for the derivation; the symmetric butterfly itself is
// `scalar::odd_radix_butterfly`. For `sub_len >= 2` each leg is contiguous
// along k, so every step is lane-wise and both loads and stores stay unit-stride.
//
// Out of line on purpose: inlining it into the stage kernel next to the
// radix-2/3/4/5 blocks doubles that kernel and slows the 5-smooth sizes that
// never reach here.
template <std::size_t P>
SIG_NOINLINE auto sse41_fft_stockham_odd_stage(
    const std::complex<float>* src,
    std::complex<float>* dst,
    const std::complex<float>* twiddles,
    std::size_t l,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  constexpr std::size_t H = (P - 1) / 2;
  using consts_t = scalar::odd_radix_consts_t<P>;

  const __m128 swap_neg = inverse ? _mm_setr_ps(-0.0f, 0.0f, -0.0f, 0.0f)
                                : _mm_setr_ps(0.0f, -0.0f, 0.0f, -0.0f);
  const auto* tw_base = reinterpret_cast<const float*>(twiddles);

  for (std::size_t q = 0; q < next_stride; ++q)
  {
    auto* d_base = reinterpret_cast<float*>(dst + q * P * l);
    std::size_t k = 0;
    for (; k + 2 <= l; k += 2)
    {
      __m128 z[P];
      z[0] = _mm_loadu_ps(reinterpret_cast<const float*>(src + q * l) + 2 * k);
      for (std::size_t j = 1; j < P; ++j)
      {
        const __m128 v = _mm_loadu_ps(reinterpret_cast<const float*>(src + (q + j * next_stride) * l) + 2 * k);
        const __m128 w = _mm_loadu_ps(tw_base + 2 * (j - 1) * l + 2 * k);
        z[j] = inverse ? cconj_mul_sse(v, w) : cmul_sse(v, w);
      }

      __m128 sum[H + 1];
      __m128 dif[H + 1];
      __m128 total = z[0];
      for (std::size_t j = 1; j <= H; ++j)
      {
        sum[j] = _mm_add_ps(z[j], z[P - j]);
        dif[j] = _mm_sub_ps(z[j], z[P - j]);
        total = _mm_add_ps(total, sum[j]);
      }
      _mm_storeu_ps(d_base + 2 * k, total);

      for (std::size_t u = 1; u <= H; ++u)
      {
        __m128 r = z[0];
        __m128 q_raw = _mm_setzero_ps();
        for (std::size_t j = 1; j <= H; ++j)
        {
          const std::size_t m = (j * u) % P;
          const bool lower = (2 * m) < P;
          const std::size_t idx = (lower ? m : P - m) - 1;
          r = sse_fmadd(_mm_set1_ps(consts_t::COS[idx]), sum[j], r);
          const __m128 sv = _mm_set1_ps(consts_t::SIN[idx]);
          q_raw = lower ? sse_fmadd(sv, dif[j], q_raw) : sse_fnmadd(sv, dif[j], q_raw);
        }
        // Multiply by sgn * i: swap re/im, then flip the sign of one of them.
        const __m128 rot = _mm_xor_ps(_mm_shuffle_ps(q_raw, q_raw, _MM_SHUFFLE(2, 3, 0, 1)), swap_neg);
        _mm_storeu_ps(d_base + 2 * u * l + 2 * k, _mm_add_ps(r, rot));
        _mm_storeu_ps(d_base + 2 * (P - u) * l + 2 * k, _mm_sub_ps(r, rot));
      }
    }
    scalar::fft_stockham_odd_tail<P>(src, dst, twiddles, l, next_stride, k, q, inverse);
  }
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
  const std::size_t l = sub_len;
  const std::size_t rl = radix * l;

  // The stage template is generic in the radix, so every odd radix with a
  // constant table gets the vectorized path. Leaving 13 out sent lengths with a
  // factor of 13 down the scalar tail: N = 1183 = 7 * 13^2 ran at 79 MSPS where
  // comparable 7- and 11-smooth lengths ran at 400 to 500.
  if (l >= 2 && (radix == 7 || radix == 11 || radix == 13))
  {
    if (radix == 7)
    {
      sse41_fft_stockham_odd_stage<7>(src, dst, twiddles, l, next_stride, inverse);
    }
    else if (radix == 11)
    {
      sse41_fft_stockham_odd_stage<11>(src, dst, twiddles, l, next_stride, inverse);
    }
    else
    {
      sse41_fft_stockham_odd_stage<13>(src, dst, twiddles, l, next_stride, inverse);
    }
    return;
  }
  const auto* tw_base = reinterpret_cast<const float*>(twiddles);
  const __m128 swap_neg = inverse ? _mm_setr_ps(-0.0f, 0.0f, -0.0f, 0.0f)
                                  : _mm_setr_ps(0.0f, -0.0f, 0.0f, -0.0f);
  const __m128 half_v = _mm_set1_ps(0.5f);
  const __m128 sin120_v = _mm_set1_ps(0.86602540378443864676f);
  const __m128 c5_1 = _mm_set1_ps(0.30901699437494742410f);
  const __m128 c5_2 = _mm_set1_ps(-0.80901699437494742410f);
  const __m128 s5_1 = _mm_set1_ps(0.95105651629515357212f);
  const __m128 s5_2 = _mm_set1_ps(0.58778525229247312917f);

  auto mul_tw = [&](__m128 z, const float* pw) noexcept -> __m128
  {
    const __m128 w = _mm_loadu_ps(pw);
    return inverse ? cconj_mul_sse(z, w) : cmul_sse(z, w);
  };
  auto mul_j_sgn = [&](__m128 v) noexcept -> __m128
  {
    return _mm_xor_ps(_mm_shuffle_ps(v, v, 0xB1), swap_neg);
  };

  for (std::size_t q = 0; q < next_stride; ++q)
  {
    std::size_t k = 0;
    if (l >= 2)
    {
      if (radix == 2)
      {
        const float* s0 = reinterpret_cast<const float*>(src + q * l);
        const float* s1 = reinterpret_cast<const float*>(src + (q + next_stride) * l);
        float* d0 = reinterpret_cast<float*>(dst + q * rl);
        float* d1 = d0 + 2 * l;
        for (; k + 2 <= l; k += 2)
        {
          const __m128 z0 = _mm_loadu_ps(s0 + 2 * k);
          const __m128 z1 = mul_tw(_mm_loadu_ps(s1 + 2 * k), tw_base + 2 * k);
          _mm_storeu_ps(d0 + 2 * k, _mm_add_ps(z0, z1));
          _mm_storeu_ps(d1 + 2 * k, _mm_sub_ps(z0, z1));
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
        for (; k + 2 <= l; k += 2)
        {
          const __m128 z0 = _mm_loadu_ps(s0 + 2 * k);
          const __m128 z1 = mul_tw(_mm_loadu_ps(s1 + 2 * k), tw1 + 2 * k);
          const __m128 z2 = mul_tw(_mm_loadu_ps(s2 + 2 * k), tw2 + 2 * k);
          const __m128 sum12 = _mm_add_ps(z1, z2);
          const __m128 dif12 = _mm_sub_ps(z1, z2);
          const __m128 center = _mm_sub_ps(z0, _mm_mul_ps(half_v, sum12));
          const __m128 rot = mul_j_sgn(_mm_mul_ps(sin120_v, dif12));
          _mm_storeu_ps(d0 + 2 * k, _mm_add_ps(z0, sum12));
          _mm_storeu_ps(d1 + 2 * k, _mm_add_ps(center, rot));
          _mm_storeu_ps(d2 + 2 * k, _mm_sub_ps(center, rot));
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
        for (; k + 2 <= l; k += 2)
        {
          const __m128 z0 = _mm_loadu_ps(s0 + 2 * k);
          const __m128 z1 = mul_tw(_mm_loadu_ps(s1 + 2 * k), tw1 + 2 * k);
          const __m128 z2 = mul_tw(_mm_loadu_ps(s2 + 2 * k), tw2 + 2 * k);
          const __m128 z3 = mul_tw(_mm_loadu_ps(s3 + 2 * k), tw3 + 2 * k);
          const __m128 a0 = _mm_add_ps(z0, z2);
          const __m128 a1 = _mm_sub_ps(z0, z2);
          const __m128 a2 = _mm_add_ps(z1, z3);
          const __m128 t3 = mul_j_sgn(_mm_sub_ps(z1, z3));
          _mm_storeu_ps(d0 + 2 * k, _mm_add_ps(a0, a2));
          _mm_storeu_ps(d1 + 2 * k, _mm_add_ps(a1, t3));
          _mm_storeu_ps(d2 + 2 * k, _mm_sub_ps(a0, a2));
          _mm_storeu_ps(d3 + 2 * k, _mm_sub_ps(a1, t3));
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
        for (; k + 2 <= l; k += 2)
        {
          const __m128 z0 = _mm_loadu_ps(s0 + 2 * k);
          const __m128 z1 = mul_tw(_mm_loadu_ps(s1 + 2 * k), tw1 + 2 * k);
          const __m128 z2 = mul_tw(_mm_loadu_ps(s2 + 2 * k), tw2 + 2 * k);
          const __m128 z3 = mul_tw(_mm_loadu_ps(s3 + 2 * k), tw3 + 2 * k);
          const __m128 z4 = mul_tw(_mm_loadu_ps(s4 + 2 * k), tw4 + 2 * k);
          const __m128 s14 = _mm_add_ps(z1, z4);
          const __m128 s23 = _mm_add_ps(z2, z3);
          const __m128 d14 = _mm_sub_ps(z1, z4);
          const __m128 d23 = _mm_sub_ps(z2, z3);
          const __m128 r1 = _mm_add_ps(z0, _mm_add_ps(_mm_mul_ps(c5_1, s14), _mm_mul_ps(c5_2, s23)));
          const __m128 r2 = _mm_add_ps(z0, _mm_add_ps(_mm_mul_ps(c5_2, s14), _mm_mul_ps(c5_1, s23)));
          const __m128 q1 = mul_j_sgn(_mm_add_ps(_mm_mul_ps(s5_1, d14), _mm_mul_ps(s5_2, d23)));
          const __m128 q2 = mul_j_sgn(_mm_sub_ps(_mm_mul_ps(s5_2, d14), _mm_mul_ps(s5_1, d23)));
          _mm_storeu_ps(d0 + 2 * k, _mm_add_ps(z0, _mm_add_ps(s14, s23)));
          _mm_storeu_ps(d1 + 2 * k, _mm_add_ps(r1, q1));
          _mm_storeu_ps(d2 + 2 * k, _mm_add_ps(r2, q2));
          _mm_storeu_ps(d3 + 2 * k, _mm_sub_ps(r2, q2));
          _mm_storeu_ps(d4 + 2 * k, _mm_sub_ps(r1, q1));
        }
      }
    }
    scalar::fft_stockham_tail(src, dst, twiddles, radix, l, next_stride, k, q, inverse);
  }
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
  scalar::turbo_lte_siso_scalar(sys, apriori, par, tail6, k, ext_scale, exact_log_map, alpha_scratch, ext_out, app_out);
}

auto sse41_viterbi_acs_i16(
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
  const std::size_t j = acs_i16_sse(prev, sym_lut16, lo_u0, hi_u0, lo_u1, hi_u1, next, dec, half);
  scalar::viterbi_acs_tail(prev, sym_lut16, lo_u0, hi_u0, lo_u1, hi_u1, next, dec, j, half);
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


auto sse41_fft_bitrev_radix4_cf32(
    const std::complex<float>* in,
    std::complex<float>* out,
    const uint32_t* bitrev4,
    std::size_t n,
    bool inverse) noexcept -> void
{
  fft_bitrev_radix4_generic(in, out, bitrev4, n, inverse);
}

auto sse41_fft_stockham_l1_cf32(
    const std::complex<float>* src,
    std::complex<float>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_l1_generic(src, dst, radix, next_stride, 0, inverse);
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
    arch_e::sse41,
    "sse41",
    sse41_complex_mul_cf32,
    sse41_complex_conj_mul_cf32,
    sse41_complex_mag_sq_cf32,
    sse41_complex_scale_cf32,
    sse41_apply_window_cf32,
    sse41_apply_window_f32,
    sse41_dot_f32,
    sse41_dot_cf32_f32,
    sse41_dot_cf32,
    sse41_dot_conj_cf32,
    sse41_energy_f32,
    sse41_energy_cf32,
    sse41_deinterleave_cf32,
    sse41_interleave_cf32,
    sse41_ci16_to_cf32,
    sse41_cf32_to_ci16,
    sse41_cu8_to_cf32,
    sse41_quantize_llr8_f32,
    sse41_llr8_sat_add,
    sse41_nco_mix_cf32,
    sse41_fft_radix4_first_cf32,
    sse41_fft_radix2_stage_cf32,
    sse41_fft_radix4_stage_cf32,
    sse41_fft_radix8_stage_cf32,
    sse41_fft_stockham_stage_cf32,
    sse41_viterbi_acs_i16,
    sse41_crc32_ieee,
    sse41_crc32c,
    sse41_ldpc_qc_layer_f32,
    sse41_turbo_lte_siso_f32,
    sse41_polar_f_minsum_f32,
    sse41_polar_g_step_f32,
    sse41_polar_node_metrics_f32,
    sse41_polar_hard_decide_f32,
    sse41_polar_psum_combine_u8,
    sse41_polar_transform_u8,
    sse41_fft_bitrev_radix4_cf32,
    sse41_fft_stockham_l1_cf32,
    sse41_polar_batch_hard_u8,
    sse41_polar_batch_llr_sum_f32,
    sse41_polar_batch_spc_u8,
    sse41_polar_batch_transform_u8,
    sse41_polar_batch_interleave_f32,
    sse41_turbo_lte_siso_batch_f32,
    sse41_turbo_lte_siso_batch_i16,
    sse41_adaptive_fir_eval_cf32,
    sse41_fir_block_cf32,
    sse41_fir_block_gather_cf32,
    sse41_fir_block_f32,
    sse41_resamp_arb_block_cf32,
    true,
};

} // namespace

auto get_sse41_table() noexcept -> const target_table_t&
{
  return SSE41_TABLE;
}

} // namespace sig::simd::detail
