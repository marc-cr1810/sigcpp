// SPDX-License-Identifier: MIT
#include "simd/fft_dit_simd.hpp"
#include "simd/polar_kernels.hpp"
#include "simd/target_table.hpp"
#include "simd/fft_stockham_simd.hpp"
#include "simd/fft_small_simd.hpp"
#include "simd/fft_direct_simd.hpp"
#include "simd/fft_twopass_simd.hpp"
#include "simd/turbo_batch_kernels.hpp"
#include "simd/turbo_batch_i16_kernels.hpp"

#include <arm_neon.h>

namespace sig::simd::detail
{

namespace
{

// ARM64 NEON has native two-stream deinterleave/interleave loads and stores
// (vld2q_f32 / vst2q_f32), so complex arithmetic operates directly on planar
// I and Q register pairs with zero shuffle instructions.
auto neon64_complex_mul_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  auto* po = reinterpret_cast<float*>(out);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const float32x4x2_t va = vld2q_f32(pa + 2 * k);
    const float32x4x2_t vb = vld2q_f32(pb + 2 * k);
    float32x4x2_t vo;
    vo.val[0] = vfmsq_f32(vmulq_f32(va.val[0], vb.val[0]), va.val[1], vb.val[1]);
    vo.val[1] = vfmaq_f32(vmulq_f32(va.val[0], vb.val[1]), va.val[1], vb.val[0]);
    vst2q_f32(po + 2 * k, vo);
  }
  scalar::complex_mul_tail(a, b, out, k, n);
}

auto neon64_complex_conj_mul_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  auto* po = reinterpret_cast<float*>(out);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const float32x4x2_t va = vld2q_f32(pa + 2 * k);
    const float32x4x2_t vb = vld2q_f32(pb + 2 * k);
    float32x4x2_t vo;
    vo.val[0] = vfmaq_f32(vmulq_f32(va.val[0], vb.val[0]), va.val[1], vb.val[1]);
    vo.val[1] = vfmsq_f32(vmulq_f32(va.val[1], vb.val[0]), va.val[0], vb.val[1]);
    vst2q_f32(po + 2 * k, vo);
  }
  scalar::complex_conj_mul_tail(a, b, out, k, n);
}

auto neon64_complex_mag_sq_cf32(
    const std::complex<float>* in,
    float* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const float32x4x2_t v = vld2q_f32(pin + 2 * k);
    vst1q_f32(out + k, vfmaq_f32(vmulq_f32(v.val[0], v.val[0]), v.val[1], v.val[1]));
  }
  for (; k < n; ++k)
  {
    out[k] = in[k].real() * in[k].real() + in[k].imag() * in[k].imag();
  }
}

auto neon64_complex_scale_cf32(
    const std::complex<float>* in,
    float gain,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  auto* po = reinterpret_cast<float*>(out);
  std::size_t k = 0;
  for (; k + 2 <= n; k += 2)
  {
    vst1q_f32(po + 2 * k, vmulq_n_f32(vld1q_f32(pin + 2 * k), gain));
  }
  for (; k < n; ++k)
  {
    out[k] = {in[k].real() * gain, in[k].imag() * gain};
  }
}

auto neon64_apply_window_cf32(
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
    const float32x4_t w = vld1q_f32(win + k);
    float32x4x2_t v = vld2q_f32(pin + 2 * k);
    v.val[0] = vmulq_f32(v.val[0], w);
    v.val[1] = vmulq_f32(v.val[1], w);
    vst2q_f32(po + 2 * k, v);
  }
  for (; k < n; ++k)
  {
    out[k] = {in[k].real() * win[k], in[k].imag() * win[k]};
  }
}

auto neon64_apply_window_f32(
    const float* in,
    const float* win,
    float* out,
    std::size_t n) noexcept -> void
{
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    vst1q_f32(out + k, vmulq_f32(vld1q_f32(in + k), vld1q_f32(win + k)));
  }
  for (; k < n; ++k)
  {
    out[k] = in[k] * win[k];
  }
}

auto neon64_dot_f32(
    const float* a,
    const float* b,
    std::size_t n) noexcept -> float
{
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + k), vld1q_f32(b + k));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + k + 4), vld1q_f32(b + k + 4));
  }
  for (; k + 4 <= n; k += 4)
  {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + k), vld1q_f32(b + k));
  }
  float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
  for (; k < n; ++k)
  {
    sum += a[k] * b[k];
  }
  return sum;
}

auto neon64_dot_cf32_f32(
    const std::complex<float>* iq,
    const float* taps,
    std::size_t n) noexcept -> std::complex<float>
{
  const auto* piq = reinterpret_cast<const float*>(iq);
  float32x4_t acc_re = vdupq_n_f32(0.0f);
  float32x4_t acc_im = vdupq_n_f32(0.0f);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const float32x4x2_t v = vld2q_f32(piq + 2 * k);
    const float32x4_t h = vld1q_f32(taps + k);
    acc_re = vfmaq_f32(acc_re, v.val[0], h);
    acc_im = vfmaq_f32(acc_im, v.val[1], h);
  }
  float re = vaddvq_f32(acc_re);
  float im = vaddvq_f32(acc_im);
  for (; k < n; ++k)
  {
    re += iq[k].real() * taps[k];
    im += iq[k].imag() * taps[k];
  }
  return {re, im};
}

auto neon64_dot_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::size_t n) noexcept -> std::complex<float>
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  float32x4_t acc_re = vdupq_n_f32(0.0f);
  float32x4_t acc_im = vdupq_n_f32(0.0f);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const float32x4x2_t va = vld2q_f32(pa + 2 * k);
    const float32x4x2_t vb = vld2q_f32(pb + 2 * k);
    acc_re = vfmsq_f32(vfmaq_f32(acc_re, va.val[0], vb.val[0]), va.val[1], vb.val[1]);
    acc_im = vfmaq_f32(vfmaq_f32(acc_im, va.val[0], vb.val[1]), va.val[1], vb.val[0]);
  }
  float re = vaddvq_f32(acc_re);
  float im = vaddvq_f32(acc_im);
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

auto neon64_dot_conj_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::size_t n) noexcept -> std::complex<float>
{
  const auto* pa = reinterpret_cast<const float*>(a);
  const auto* pb = reinterpret_cast<const float*>(b);
  float32x4_t acc_re = vdupq_n_f32(0.0f);
  float32x4_t acc_im = vdupq_n_f32(0.0f);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const float32x4x2_t va = vld2q_f32(pa + 2 * k);
    const float32x4x2_t vb = vld2q_f32(pb + 2 * k);
    acc_re = vfmaq_f32(vfmaq_f32(acc_re, va.val[0], vb.val[0]), va.val[1], vb.val[1]);
    acc_im = vfmsq_f32(vfmaq_f32(acc_im, va.val[1], vb.val[0]), va.val[0], vb.val[1]);
  }
  float re = vaddvq_f32(acc_re);
  float im = vaddvq_f32(acc_im);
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

auto neon64_energy_f32(const float* in, std::size_t n) noexcept -> float
{
  return neon64_dot_f32(in, in, n);
}

auto neon64_energy_cf32(const std::complex<float>* in, std::size_t n) noexcept -> float
{
  const auto* p = reinterpret_cast<const float*>(in);
  return neon64_dot_f32(p, p, 2 * n);
}

auto neon64_deinterleave_cf32(
    const std::complex<float>* in,
    float* out_i,
    float* out_q,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const float32x4x2_t v = vld2q_f32(pin + 2 * k);
    vst1q_f32(out_i + k, v.val[0]);
    vst1q_f32(out_q + k, v.val[1]);
  }
  for (; k < n; ++k)
  {
    out_i[k] = in[k].real();
    out_q[k] = in[k].imag();
  }
}

auto neon64_interleave_cf32(
    const float* in_i,
    const float* in_q,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  auto* po = reinterpret_cast<float*>(out);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    float32x4x2_t v;
    v.val[0] = vld1q_f32(in_i + k);
    v.val[1] = vld1q_f32(in_q + k);
    vst2q_f32(po + 2 * k, v);
  }
  for (; k < n; ++k)
  {
    out[k] = {in_i[k], in_q[k]};
  }
}

auto neon64_ci16_to_cf32(
    const iq16_t* in,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const int16_t*>(in);
  auto* po = reinterpret_cast<float*>(out);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const int16x8_t raw = vld1q_s16(pin + 2 * k);
    const float32x4_t lo = vcvtq_n_f32_s32(vmovl_s16(vget_low_s16(raw)), 15);
    const float32x4_t hi = vcvtq_n_f32_s32(vmovl_high_s16(raw), 15);
    vst1q_f32(po + 2 * k, lo);
    vst1q_f32(po + 2 * k + 4, hi);
  }
  for (; k < n; ++k)
  {
    out[k] = in[k].to_cf32();
  }
}

auto neon64_cf32_to_ci16(
    const std::complex<float>* in,
    iq16_t* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in);
  auto* po = reinterpret_cast<int16_t*>(out);
  const float32x4_t vmin = vdupq_n_f32(-32768.0f);
  const float32x4_t vmax = vdupq_n_f32(32767.0f);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const float32x4_t f0 = vminq_f32(vmaxq_f32(vmulq_n_f32(vld1q_f32(pin + 2 * k), 32768.0f), vmin), vmax);
    const float32x4_t f1 = vminq_f32(vmaxq_f32(vmulq_n_f32(vld1q_f32(pin + 2 * k + 4), 32768.0f), vmin), vmax);
    const int16x4_t p0 = vqmovn_s32(vcvtnq_s32_f32(f0));
    const int16x8_t packed = vqmovn_high_s32(p0, vcvtnq_s32_f32(f1));
    vst1q_s16(po + 2 * k, packed);
  }
  for (; k < n; ++k)
  {
    const float sr = std::clamp(in[k].real() * 32768.0f, -32768.0f, 32767.0f);
    const float si = std::clamp(in[k].imag() * 32768.0f, -32768.0f, 32767.0f);
    out[k] = {static_cast<int16_t>(std::lrintf(sr)), static_cast<int16_t>(std::lrintf(si))};
  }
}

auto neon64_cu8_to_cf32(
    const iqu8_t* in,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  const auto* pin = reinterpret_cast<const uint8_t*>(in);
  auto* po = reinterpret_cast<float*>(out);
  const float32x4_t scale = vdupq_n_f32(1.0f / 127.5f);
  const float32x4_t bias = vdupq_n_f32(-1.0f);
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const uint8x8_t raw8 = vld1_u8(pin + 2 * k);
    const uint16x8_t u16 = vmovl_u8(raw8);
    const float32x4_t lo = vfmaq_f32(bias, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16))), scale);
    const float32x4_t hi = vfmaq_f32(bias, vcvtq_f32_u32(vmovl_high_u16(u16)), scale);
    vst1q_f32(po + 2 * k, lo);
    vst1q_f32(po + 2 * k + 4, hi);
  }
  for (; k < n; ++k)
  {
    out[k] = in[k].to_cf32();
  }
}

auto neon64_quantize_llr8_f32(
    const float* in,
    float scale,
    llr8_t* out,
    std::size_t n) noexcept -> void
{
  auto* po = reinterpret_cast<int8_t*>(out);
  const float32x4_t vmin = vdupq_n_f32(-127.0f);
  const float32x4_t vmax = vdupq_n_f32(127.0f);
  std::size_t k = 0;
  for (; k + 16 <= n; k += 16)
  {
    const float32x4_t f0 = vminq_f32(vmaxq_f32(vmulq_n_f32(vld1q_f32(in + k + 0), scale), vmin), vmax);
    const float32x4_t f1 = vminq_f32(vmaxq_f32(vmulq_n_f32(vld1q_f32(in + k + 4), scale), vmin), vmax);
    const float32x4_t f2 = vminq_f32(vmaxq_f32(vmulq_n_f32(vld1q_f32(in + k + 8), scale), vmin), vmax);
    const float32x4_t f3 = vminq_f32(vmaxq_f32(vmulq_n_f32(vld1q_f32(in + k + 12), scale), vmin), vmax);
    const int16x8_t p16_0 = vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(f0)), vcvtnq_s32_f32(f1));
    const int16x8_t p16_1 = vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(f2)), vcvtnq_s32_f32(f3));
    const int8x16_t p8 = vqmovn_high_s16(vqmovn_s16(p16_0), p16_1);
    vst1q_s8(po + k, p8);
  }
  for (; k < n; ++k)
  {
    const float s = std::clamp(in[k] * scale, -127.0f, 127.0f);
    out[k] = llr8_t{static_cast<int32_t>(std::lrintf(s))};
  }
}

auto neon64_llr8_sat_add(
    const llr8_t* a,
    const llr8_t* b,
    llr8_t* out,
    std::size_t n) noexcept -> void
{
  const auto* pa = reinterpret_cast<const int8_t*>(a);
  const auto* pb = reinterpret_cast<const int8_t*>(b);
  auto* po = reinterpret_cast<int8_t*>(out);
  const int8x16_t floor_m127 = vdupq_n_s8(-127);
  std::size_t k = 0;
  for (; k + 16 <= n; k += 16)
  {
    vst1q_s8(po + k, vmaxq_s8(vqaddq_s8(vld1q_s8(pa + k), vld1q_s8(pb + k)), floor_m127));
  }
  for (; k < n; ++k)
  {
    out[k] = llr8_t::sat_add(a[k], b[k]);
  }
}

auto neon64_nco_mix_cf32(
    const std::complex<float>* in_nullable,
    std::complex<float>* out,
    std::size_t n,
    uint64_t& phase_inout,
    uint64_t phase_inc,
    float sign) noexcept -> void
{
  const auto* pin = reinterpret_cast<const float*>(in_nullable);
  auto* po = reinterpret_cast<float*>(out);

  const float32x4_t v_phase_scale = vdupq_n_f32(PI<float> / 2147483648.0f);
  const float32x4_t v_inv_pio2 = vdupq_n_f32(0.63661977236758134308f);
  const float32x4_t v_pio2_hi = vdupq_n_f32(1.57079625129699707031f);
  const float32x4_t v_pio2_lo = vdupq_n_f32(7.54978941586159635335e-8f);
  const float32x4_t v_s4 = vdupq_n_f32(0.00000275573192239859f);
  const float32x4_t v_s3 = vdupq_n_f32(-0.00019841270113829523f);
  const float32x4_t v_s2 = vdupq_n_f32(0.00833333376795053482f);
  const float32x4_t v_s1 = vdupq_n_f32(-0.16666667163372039795f);
  const float32x4_t v_c4 = vdupq_n_f32(0.00002480158728947673f);
  const float32x4_t v_c3 = vdupq_n_f32(-0.00138888892251998186f);
  const float32x4_t v_c2 = vdupq_n_f32(0.04166666790843010000f);
  const float32x4_t v_c1 = vdupq_n_f32(-0.5f);
  const float32x4_t v_one = vdupq_n_f32(1.0f);
  const int32x4_t v_one_i32 = vdupq_n_s32(1);
  const int32x4_t v_two_i32 = vdupq_n_s32(2);
  const uint32x4_t v_sign_mask = vdupq_n_u32(0x80000000U);
  const uint32x4_t v_nco_sign = vdupq_n_u32(sign < 0.0f ? 0x80000000U : 0U);

  uint64_t p = phase_inout;
  const uint64_t init_lo[2] = {p, p + phase_inc};
  const uint64_t init_hi[2] = {p + 2ULL * phase_inc, p + 3ULL * phase_inc};
  uint64x2_t p_lo = vld1q_u64(init_lo);
  uint64x2_t p_hi = vld1q_u64(init_hi);
  const uint64x2_t step4 = vdupq_n_u64(4ULL * phase_inc);

  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    const int32x4_t top_i32 = vuzp2q_s32(vreinterpretq_s32_u64(p_lo), vreinterpretq_s32_u64(p_hi));
    p_lo = vaddq_u64(p_lo, step4);
    p_hi = vaddq_u64(p_hi, step4);

    const float32x4_t rad = vmulq_f32(vcvtq_f32_s32(top_i32), v_phase_scale);
    const int32x4_t q = vcvtnq_s32_f32(vmulq_f32(rad, v_inv_pio2));
    const float32x4_t qf = vcvtq_f32_s32(q);
    const float32x4_t r = vfmsq_f32(vfmsq_f32(rad, qf, v_pio2_hi), qf, v_pio2_lo);
    const float32x4_t r2 = vmulq_f32(r, r);

    float32x4_t sp = vfmaq_f32(v_s3, r2, v_s4);
    sp = vfmaq_f32(v_s2, r2, sp);
    sp = vfmaq_f32(v_s1, r2, sp);
    const float32x4_t s = vfmaq_f32(r, vmulq_f32(r, r2), sp);

    float32x4_t cp = vfmaq_f32(v_c3, r2, v_c4);
    cp = vfmaq_f32(v_c2, r2, cp);
    cp = vfmaq_f32(v_c1, r2, cp);
    const float32x4_t c = vfmaq_f32(v_one, r2, cp);

    const uint32x4_t swap_m = vtstq_s32(q, v_one_i32);
    const float32x4_t sin_base = vbslq_f32(swap_m, c, s);
    const float32x4_t cos_base = vbslq_f32(swap_m, s, c);

    const uint32x4_t sin_flip = veorq_u32(vandq_u32(vreinterpretq_u32_s32(vshlq_n_s32(q, 30)), v_sign_mask), v_nco_sign);
    const uint32x4_t cos_flip = vandq_u32(vreinterpretq_u32_s32(vshlq_n_s32(vandq_s32(vaddq_s32(q, v_one_i32), v_two_i32), 30)), v_sign_mask);

    const float32x4_t vsin = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(sin_base), sin_flip));
    const float32x4_t vcos = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(cos_base), cos_flip));

    if (pin == nullptr)
    {
      float32x4x2_t tone;
      tone.val[0] = vcos;
      tone.val[1] = vsin;
      vst2q_f32(po + 2 * k, tone);
    }
    else
    {
      const float32x4x2_t vx = vld2q_f32(pin + 2 * k);
      float32x4x2_t vo;
      vo.val[0] = vfmsq_f32(vmulq_f32(vx.val[0], vcos), vx.val[1], vsin);
      vo.val[1] = vfmaq_f32(vmulq_f32(vx.val[0], vsin), vx.val[1], vcos);
      vst2q_f32(po + 2 * k, vo);
    }
  }

  p += static_cast<uint64_t>(k) * phase_inc;
  scalar::nco_mix_tail(in_nullable, out, k, n, p, phase_inc, sign);
  phase_inout = p;
}

// Vector operations for the power-of-two FFT kernels (fft_dit_simd.hpp): two
// interleaved complex values per register.
struct neon64_fft_ops
{
  using T = float;
  using v = float32x4_t;
  static constexpr std::size_t K = 2;

  SIG_ALWAYS_INLINE static auto load(const std::complex<float>* p) noexcept -> v
  {
    return vld1q_f32(reinterpret_cast<const float*>(p));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<float>* p, v x) noexcept -> void
  {
    vst1q_f32(reinterpret_cast<float*>(p), x);
  }
  SIG_ALWAYS_INLINE static auto load_tw(const float* p) noexcept -> v
  {
    return vld1q_f32(p);
  }
  SIG_ALWAYS_INLINE static auto add(v a, v b) noexcept -> v
  {
    return vaddq_f32(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(v a, v b) noexcept -> v
  {
    return vsubq_f32(a, b);
  }
  SIG_ALWAYS_INLINE static auto scale(v a, float s) noexcept -> v
  {
    return vmulq_n_f32(a, s);
  }
  SIG_ALWAYS_INLINE static auto swap_ri(v x) noexcept -> v
  {
    return vrev64q_f32(x);
  }
  // Real or imaginary part of each complex, duplicated over its pair.
  SIG_ALWAYS_INLINE static auto dup_re(v x) noexcept -> v
  {
    return vtrn1q_f32(x, x);
  }
  SIG_ALWAYS_INLINE static auto dup_im(v x) noexcept -> v
  {
    return vtrn2q_f32(x, x);
  }
  // acc + x * s.
  SIG_ALWAYS_INLINE static auto madd(v acc, v x, float s) noexcept -> v
  {
    return vfmaq_n_f32(acc, x, s);
  }
  // Sign flip of the real (even) or imaginary (odd) lanes.
  SIG_ALWAYS_INLINE static auto flip_re(v x) noexcept -> v
  {
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(x), vreinterpretq_u32_u64(vdupq_n_u64(0x80000000ULL))));
  }
  SIG_ALWAYS_INLINE static auto flip_im(v x) noexcept -> v
  {
    return vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(x), vreinterpretq_u32_u64(vdupq_n_u64(0x8000000000000000ULL))));
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto tw_mul(v x, v wr, v wi) noexcept -> v
  {
    const v c = vmulq_f32(swap_ri(x), wi);
    return vfmaq_f32(Inv ? flip_im(c) : flip_re(c), x, wr);
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto rot(v x) noexcept -> v
  {
    return Inv ? flip_re(swap_ri(x)) : flip_im(swap_ri(x));
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto pm_rot(v a, v b, v& p, v& m) noexcept -> void
  {
    const v r = rot<Inv>(b);
    p = vaddq_f32(a, r);
    m = vsubq_f32(a, r);
  }
  SIG_ALWAYS_INLINE static auto transpose(const v* in, v* out) noexcept -> void
  {
    out[0] = vcombine_f32(vget_low_f32(in[0]), vget_low_f32(in[1]));
    out[1] = vcombine_f32(vget_high_f32(in[0]), vget_high_f32(in[1]));
  }
};

// The same operations on complex<double>, one value per register.
struct neon64_fft_ops_f64
{
  using T = double;
  using v = float64x2_t;
  static constexpr std::size_t K = 1;

  SIG_ALWAYS_INLINE static auto load(const std::complex<double>* p) noexcept -> v
  {
    return vld1q_f64(reinterpret_cast<const double*>(p));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<double>* p, v x) noexcept -> void
  {
    vst1q_f64(reinterpret_cast<double*>(p), x);
  }
  SIG_ALWAYS_INLINE static auto load_tw(const double* p) noexcept -> v
  {
    return vld1q_f64(p);
  }
  SIG_ALWAYS_INLINE static auto add(v a, v b) noexcept -> v
  {
    return vaddq_f64(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(v a, v b) noexcept -> v
  {
    return vsubq_f64(a, b);
  }
  SIG_ALWAYS_INLINE static auto scale(v a, double s) noexcept -> v
  {
    return vmulq_n_f64(a, s);
  }
  SIG_ALWAYS_INLINE static auto swap_ri(v x) noexcept -> v
  {
    return vextq_f64(x, x, 1);
  }
  SIG_ALWAYS_INLINE static auto dup_re(v x) noexcept -> v
  {
    return vdupq_laneq_f64(x, 0);
  }
  SIG_ALWAYS_INLINE static auto dup_im(v x) noexcept -> v
  {
    return vdupq_laneq_f64(x, 1);
  }
  SIG_ALWAYS_INLINE static auto madd(v acc, v x, double s) noexcept -> v
  {
    return vfmaq_n_f64(acc, x, s);
  }
  SIG_ALWAYS_INLINE static auto flip_re(v x) noexcept -> v
  {
    return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(x), uint64x2_t{0x8000000000000000ULL, 0}));
  }
  SIG_ALWAYS_INLINE static auto flip_im(v x) noexcept -> v
  {
    return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(x), uint64x2_t{0, 0x8000000000000000ULL}));
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto tw_mul(v x, v wr, v wi) noexcept -> v
  {
    const v c = vmulq_f64(swap_ri(x), wi);
    return vfmaq_f64(Inv ? flip_im(c) : flip_re(c), x, wr);
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto rot(v x) noexcept -> v
  {
    return Inv ? flip_re(swap_ri(x)) : flip_im(swap_ri(x));
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto pm_rot(v a, v b, v& p, v& m) noexcept -> void
  {
    const v r = rot<Inv>(b);
    p = vaddq_f64(a, r);
    m = vsubq_f64(a, r);
  }
  SIG_ALWAYS_INLINE static auto transpose(const v* in, v* out) noexcept -> void
  {
    out[0] = in[0];
  }
};

// Decimation-in-time FFT: the shared kernels of fft_dit_simd.hpp on this target.
using neon64_dit = fft_dit_simd<neon64_fft_ops>;

auto neon64_fft_dit_cf32(
    const std::complex<float>* in,
    std::complex<float>* out,
    const sig::detail::fft_dit::layout_t& layout,
    const uint32_t* first_dest,
    const float* tw,
    std::complex<float>* scratch,
    bool inverse) noexcept -> void
{
  sig::detail::fft_dit::execute<neon64_dit>(in, out, layout, first_dest, tw, inverse, scratch);
}

auto neon64_fft_stockham_stage_cf32(
    const std::complex<float>* src,
    std::complex<float>* dst,
    const std::complex<float>* twiddles,
    std::size_t radix,
    std::size_t sub_len,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_simd<neon64_fft_ops>::stage(src, dst, twiddles, radix, sub_len, next_stride, inverse);
}

// TBL as the 16-entry branch-metric table, 8 butterflies per iteration; `Sym`
// as in acs_i16_sse_impl (x86_fec_kernels.hpp): one lookup a butterfly.
template <bool Sym>
SIG_ALWAYS_INLINE auto neon64_acs_i16_impl(
    const int16_t* prev,
    const int8_t* sym_lut16,
    const uint8_t* lo_u0,
    const uint8_t* hi_u0,
    const uint8_t* lo_u1,
    const uint8_t* hi_u1,
    int16_t* next,
    uint8_t* dec,
    std::size_t half) noexcept -> std::size_t
{
  const int8x16_t lut = vld1q_s8(sym_lut16);
  // Bit weights for a movemask: a byte's eight lanes summed give its bits.
  const uint8x16_t weights = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const auto metric = [&](const uint8_t* codes) noexcept { return vmovl_s8(vqtbl1_s8(lut, vld1_u8(codes))); };
  std::size_t j = 0;
  for (; j + 8 <= half; j += 8)
  {
    const int16x8_t m_lo = vld1q_s16(prev + j);
    const int16x8_t m_hi = vld1q_s16(prev + j + half);
    int16x8_t c0l, c0h, c1l, c1h;
    if constexpr (Sym)
    {
      const int16x8_t b = metric(lo_u0 + j);
      c0l = vqaddq_s16(m_lo, b);
      c0h = vqsubq_s16(m_hi, b);
      c1l = vqsubq_s16(m_lo, b);
      c1h = vqaddq_s16(m_hi, b);
    }
    else
    {
      c0l = vqaddq_s16(m_lo, metric(lo_u0 + j));
      c0h = vqaddq_s16(m_hi, metric(hi_u0 + j));
      c1l = vqaddq_s16(m_lo, metric(lo_u1 + j));
      c1h = vqaddq_s16(m_hi, metric(hi_u1 + j));
    }
    int16x8x2_t nm;
    nm.val[0] = vmaxq_s16(c0l, c0h);
    nm.val[1] = vmaxq_s16(c1l, c1h);
    vst2q_s16(next + 2 * j, nm);
    // One bit per next state, in state order: 16 states, two bytes. The zip
    // puts the u=0 and u=1 decisions of each butterfly side by side.
    const uint8x8x2_t z = vzip_u8(vmovn_u16(vcgtq_s16(c0h, c0l)), vmovn_u16(vcgtq_s16(c1h, c1l)));
    const uint8x16_t m = vandq_u8(vcombine_u8(z.val[0], z.val[1]), weights);
    dec[j / 4] = vaddv_u8(vget_low_u8(m));
    dec[j / 4 + 1] = vaddv_u8(vget_high_u8(m));
  }
  return j;
}

auto neon64_viterbi_forward_i16(
    const viterbi_trellis_t& trellis,
    const llr8_t* llrs,
    std::size_t steps,
    int16_t* metrics,
    int16_t* scratch,
    uint8_t* decisions,
    std::size_t row_bytes) noexcept -> int16_t*
{
  const auto general = [](const int16_t* prev, const int8_t* lut, const uint8_t* lo0, const uint8_t* hi0, const uint8_t* lo1,
                          const uint8_t* hi1, int16_t* next, uint8_t* dec, std::size_t half) noexcept
  { return neon64_acs_i16_impl<false>(prev, lut, lo0, hi0, lo1, hi1, next, dec, half); };
  const auto symmetric = [](const int16_t* prev, const int8_t* lut, const uint8_t* lo0, int16_t* next, uint8_t* dec,
                            std::size_t half) noexcept
  { return neon64_acs_i16_impl<true>(prev, lut, lo0, nullptr, nullptr, nullptr, next, dec, half); };
  return scalar::viterbi_forward_target(trellis, llrs, steps, metrics, scratch, decisions, row_bytes, general, symmetric);
}

auto neon64_crc32_ieee(uint32_t state, const uint8_t* data, std::size_t len) noexcept -> uint32_t
{
  return scalar::crc32_ref_scalar<0xEDB88320U>(state, data, len);
}

auto neon64_crc32c(uint32_t state, const uint8_t* data, std::size_t len) noexcept -> uint32_t
{
  return scalar::crc32_ref_scalar<0x82F63B78U>(state, data, len);
}

auto neon64_ldpc_qc_layer_f32(
    float* post_rot,
    float* c2v_base,
    std::size_t deg,
    std::size_t z,
    float norm_factor,
    float offset_beta) noexcept -> void
{
  const float32x4_t v_inf = vdupq_n_f32(1.0e9f);
  const uint32x4_t v_sign_mask = vdupq_n_u32(0x80000000U);
  const float32x4_t v_alpha = vdupq_n_f32(norm_factor);
  const float32x4_t v_beta = vdupq_n_f32(offset_beta);
  const float32x4_t v_zero = vdupq_n_f32(0.0f);
  const float32x4_t v_cap32 = vdupq_n_f32(32.0f);
  const float32x4_t v_cap64 = vdupq_n_f32(64.0f);
  const float32x4_t v_ncap64 = vdupq_n_f32(-64.0f);

  std::size_t k = 0;
  for (; k + 4 <= z; k += 4)
  {
    float32x4_t min1 = v_inf;
    float32x4_t min2 = v_inf;
    uint32x4_t min1_idx = vdupq_n_u32(0);
    uint32x4_t row_sign = vdupq_n_u32(0);

    for (std::size_t j = 0; j < deg; ++j)
    {
      const std::size_t idx = j * z + k;
      const float32x4_t q = vsubq_f32(vld1q_f32(post_rot + idx), vld1q_f32(c2v_base + idx));
      vst1q_f32(post_rot + idx, q);

      row_sign = veorq_u32(row_sign, vandq_u32(vreinterpretq_u32_f32(q), v_sign_mask));
      const float32x4_t mag = vabsq_f32(q);
      const uint32x4_t lt1 = vcltq_f32(mag, min1);
      const uint32x4_t lt2 = vcltq_f32(mag, min2);
      min2 = vbslq_f32(lt1, min1, vbslq_f32(lt2, mag, min2));
      min1 = vbslq_f32(lt1, mag, min1);
      min1_idx = vbslq_u32(lt1, vdupq_n_u32(static_cast<uint32_t>(j)), min1_idx);
    }

    for (std::size_t j = 0; j < deg; ++j)
    {
      const std::size_t idx = j * z + k;
      const float32x4_t q = vld1q_f32(post_rot + idx);
      const uint32x4_t is_min1 = vceqq_u32(min1_idx, vdupq_n_u32(static_cast<uint32_t>(j)));
      const float32x4_t raw_mag = vbslq_f32(is_min1, min2, min1);
      const float32x4_t scaled = vminq_f32(vmaxq_f32(vsubq_f32(vmulq_f32(v_alpha, raw_mag), v_beta), v_zero), v_cap32);
      const uint32x4_t ext_sign = veorq_u32(row_sign, vandq_u32(vreinterpretq_u32_f32(q), v_sign_mask));
      const float32x4_t r_new = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(scaled), ext_sign));
      vst1q_f32(c2v_base + idx, r_new);
      vst1q_f32(post_rot + idx, vmaxq_f32(vminq_f32(vaddq_f32(q, r_new), v_cap64), v_ncap64));
    }
  }
  scalar::ldpc_qc_layer_tail(post_rot, c2v_base, deg, z, k, norm_factor, offset_beta);
}

auto neon64_turbo_lte_siso_f32(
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


auto neon64_polar_f_minsum_f32(
    const float* parent,
    float* child,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_f_minsum_generic(parent, child, half, count);
}

auto neon64_polar_g_step_f32(
    const float* parent,
    const uint8_t* left_psum,
    float* child,
    uint8_t* parent_psum,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_g_step_generic(parent, left_psum, child, parent_psum, half, count);
}

auto neon64_polar_node_metrics_f32(
    const float* llr,
    std::size_t len,
    float* p0_out,
    float* p1_out) noexcept -> void
{
  polar_node_metrics_generic(llr, len, p0_out, p1_out);
}

auto neon64_polar_hard_decide_f32(
    const float* llr,
    uint8_t* psum,
    float* mag,
    std::size_t len) noexcept -> uint32_t
{
  return polar_hard_decide_generic(llr, psum, mag, len);
}

auto neon64_polar_psum_combine_u8(
    const uint8_t* child,
    uint8_t* parent,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_psum_combine_generic(child, parent, half, count);
}

auto neon64_polar_transform_u8(uint8_t* bits, std::size_t n) noexcept -> void
{
  polar_transform_bytes_generic(bits, n);
}


auto neon64_fft_stockham_l1_cf32(
    const std::complex<float>* src,
    std::complex<float>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_simd<neon64_fft_ops>::stage(src, dst, nullptr, radix, 1, next_stride, inverse);
}

// Double precision.
auto neon64_fft_dit_cf64(
    const std::complex<double>* in,
    std::complex<double>* out,
    const sig::detail::fft_dit::layout_t& layout,
    const uint32_t* first_dest,
    const double* tw,
    std::complex<double>* scratch,
    bool inverse) noexcept -> void
{
  sig::detail::fft_dit::execute<fft_dit_simd<neon64_fft_ops_f64>>(in, out, layout, first_dest, tw, inverse, scratch);
}

auto neon64_fft_stockham_stage_cf64(
    const std::complex<double>* src,
    std::complex<double>* dst,
    const std::complex<double>* twiddles,
    std::size_t radix,
    std::size_t sub_len,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_simd<neon64_fft_ops_f64>::stage(src, dst, twiddles, radix, sub_len, next_stride, inverse);
}

auto neon64_fft_stockham_l1_cf64(
    const std::complex<double>* src,
    std::complex<double>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  fft_stockham_simd<neon64_fft_ops_f64>::stage(src, dst, nullptr, radix, 1, next_stride, inverse);
}

// Its own type, so these kernels are this target's copies.
struct neon64_f64_small_ops : sig::detail::fft_small::f64_ops
{
};


auto neon64_polar_batch_hard_u8(const float* llr, uint8_t* psum, std::size_t count) noexcept -> void
{
  polar_batch_hard_generic(llr, psum, count);
}

auto neon64_polar_batch_llr_sum_f32(const float* llr, std::size_t len, std::size_t batch, float* sums) noexcept -> void
{
  polar_batch_llr_sum_generic(llr, len, batch, sums);
}

auto neon64_polar_batch_spc_u8(
    const float* llr,
    uint8_t* psum,
    std::size_t len,
    std::size_t batch,
    uint8_t* parity,
    uint32_t* argmin) noexcept -> void
{
  polar_batch_spc_generic(llr, psum, len, batch, parity, argmin);
}

auto neon64_polar_batch_transform_u8(uint8_t* bits, std::size_t n, std::size_t batch) noexcept -> void
{
  polar_batch_transform_generic(bits, n, batch);
}

auto neon64_polar_batch_interleave_f32(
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
// index expression -- which is what cmul_neon64 exists to spell.
auto neon64_adaptive_fir_eval_cf32(
    const std::complex<float>* win,
    const std::complex<float>* weights,
    std::size_t n,
    std::complex<float>* y_out,
    float* energy_out) noexcept -> void
{
  *y_out = neon64_dot_cf32(win, weights, n);
  *energy_out = neon64_energy_cf32(win, n);
}

auto neon64_fir_block_cf32(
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

auto neon64_fir_block_gather_cf32(
    const std::complex<float>* const* windows,
    const float* bank_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t arm_stride,
    std::complex<float>* out) noexcept -> void
{
  fir_block_gather_cf32_generic(windows, bank_dup, n_taps, count, arm_stride, out);
}

auto neon64_fir_block_f32(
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

auto neon64_resamp_arb_block_cf32(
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

auto neon64_fm_discriminate_cf32(
    const std::complex<float>* in,
    std::complex<float> prev,
    float gain,
    float* out,
    std::size_t n) noexcept -> void
{
  fm_discriminate_generic(in, prev, gain, out, n);
}

auto neon64_fm_modulate_cf32(const float* in, float scale, uint32_t& phase_inout, std::complex<float>* out, std::size_t n) noexcept -> void
{
  fm_modulate_generic(in, scale, phase_inout, out, n);
}

auto neon64_resamp_arb_block_f32(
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

auto neon64_turbo_lte_siso_batch_i16(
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

auto neon64_turbo_lte_siso_batch_f32(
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

const target_table_t NEON64_TABLE = {
    .arch = arch_e::neon64,
    .name = "neon64",
    .complex_mul_cf32 = neon64_complex_mul_cf32,
    .complex_conj_mul_cf32 = neon64_complex_conj_mul_cf32,
    .complex_mag_sq_cf32 = neon64_complex_mag_sq_cf32,
    .complex_scale_cf32 = neon64_complex_scale_cf32,
    .apply_window_cf32 = neon64_apply_window_cf32,
    .apply_window_f32 = neon64_apply_window_f32,
    .dot_f32 = neon64_dot_f32,
    .dot_cf32_f32 = neon64_dot_cf32_f32,
    .dot_cf32 = neon64_dot_cf32,
    .dot_conj_cf32 = neon64_dot_conj_cf32,
    .energy_f32 = neon64_energy_f32,
    .energy_cf32 = neon64_energy_cf32,
    .deinterleave_cf32 = neon64_deinterleave_cf32,
    .interleave_cf32 = neon64_interleave_cf32,
    .ci16_to_cf32 = neon64_ci16_to_cf32,
    .cf32_to_ci16 = neon64_cf32_to_ci16,
    .cu8_to_cf32 = neon64_cu8_to_cf32,
    .quantize_llr8_f32 = neon64_quantize_llr8_f32,
    .llr8_sat_add = neon64_llr8_sat_add,
    .nco_mix_cf32 = neon64_nco_mix_cf32,
    .fft_stockham_stage_cf32 = neon64_fft_stockham_stage_cf32,
    .viterbi_forward_i16 = neon64_viterbi_forward_i16,
    .crc32_ieee = neon64_crc32_ieee,
    .crc32c = neon64_crc32c,
    .ldpc_qc_layer_f32 = neon64_ldpc_qc_layer_f32,
    .turbo_lte_siso_f32 = neon64_turbo_lte_siso_f32,
    .polar_f_minsum_f32 = neon64_polar_f_minsum_f32,
    .polar_g_step_f32 = neon64_polar_g_step_f32,
    .polar_node_metrics_f32 = neon64_polar_node_metrics_f32,
    .polar_hard_decide_f32 = neon64_polar_hard_decide_f32,
    .polar_psum_combine_u8 = neon64_polar_psum_combine_u8,
    .polar_transform_u8 = neon64_polar_transform_u8,
    .fft_dit_cf32 = neon64_fft_dit_cf32,
    .fft_stockham_l1_cf32 = neon64_fft_stockham_l1_cf32,
    .fft_small_cf32 = &sig::detail::fft_small::KERNELS<neon_small_ops, neon_pair_ops>,
    .fft_dit_cf64 = neon64_fft_dit_cf64,
    .fft_stockham_stage_cf64 = neon64_fft_stockham_stage_cf64,
    .fft_stockham_l1_cf64 = neon64_fft_stockham_l1_cf64,
    .fft_small_cf64 = &sig::detail::fft_small::KERNELS<neon64_f64_small_ops>,
    .fft_twopass_cf32 = fft_twopass_simd<neon_lanes_f32>::run,
    .fft_twopass_cf64 = fft_twopass_simd<neon_lanes_f64>::run,
    .fft_direct_cf32 = fft_direct_simd<neon_direct_ops_f32>::run,
    .fft_direct_cf64 = fft_direct_simd<neon_direct_ops_f64>::run,
    .polar_batch_hard_u8 = neon64_polar_batch_hard_u8,
    .polar_batch_llr_sum_f32 = neon64_polar_batch_llr_sum_f32,
    .polar_batch_spc_u8 = neon64_polar_batch_spc_u8,
    .polar_batch_transform_u8 = neon64_polar_batch_transform_u8,
    .polar_batch_interleave_f32 = neon64_polar_batch_interleave_f32,
    .turbo_lte_siso_batch_f32 = neon64_turbo_lte_siso_batch_f32,
    .turbo_lte_siso_batch_i16 = neon64_turbo_lte_siso_batch_i16,
    .adaptive_fir_eval_cf32 = neon64_adaptive_fir_eval_cf32,
    .fir_block_cf32 = neon64_fir_block_cf32,
    .fir_block_gather_cf32 = neon64_fir_block_gather_cf32,
    .fir_block_f32 = neon64_fir_block_f32,
    .resamp_arb_block_cf32 = neon64_resamp_arb_block_cf32,
    .fm_discriminate_cf32 = neon64_fm_discriminate_cf32,
    .fm_modulate_cf32 = neon64_fm_modulate_cf32,
    .resamp_arb_block_f32 = neon64_resamp_arb_block_f32,
};

} // namespace

auto get_neon64_table() noexcept -> const target_table_t&
{
  return NEON64_TABLE;
}

} // namespace sig::simd::detail
