// SPDX-License-Identifier: MIT
#include "simd/fft_colpass_simd.hpp"
#include "simd/fft_dit_simd.hpp"
#include "simd/polar_kernels.hpp"
#include "simd/target_table.hpp"
#include "simd/fft_stockham_simd.hpp"
#include "simd/fft_small_simd.hpp"
#include "simd/fft_direct_simd.hpp"
#include "simd/fft_twopass_simd.hpp"
#define SIG_TURBO_LANE_GROUP 4 // see turbo_lte_siso_batch_width
#define SIG_TURBO_NEON_MAX 1   // see turbo_lanes_max
#include "simd/turbo_batch_kernels.hpp"
#include "simd/turbo_batch_i16_kernels.hpp"

#include <arm_neon.h>

#include <cstring>
#include <limits>
#include <type_traits>
#if defined(__linux__)
#include <sys/auxv.h>
#endif

namespace sig::simd::detail
{

namespace
{

// ARM64 NEON has native two-stream deinterleave/interleave loads and stores
// (vld2q_f32 / vst2q_f32), so complex arithmetic operates directly on planar
// I and Q register pairs with zero shuffle instructions.
//
// These element-wise loops do two vectors a pass: on the in-order Cortex-A53
// one vector's loads, arithmetic and store form a dependent chain, and a
// second independent one fills its stalls.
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
  for (; k + 8 <= n; k += 8)
  {
    const float32x4x2_t va = vld2q_f32(pa + 2 * k);
    const float32x4x2_t vb = vld2q_f32(pb + 2 * k);
    const float32x4x2_t wa = vld2q_f32(pa + 2 * k + 8);
    const float32x4x2_t wb = vld2q_f32(pb + 2 * k + 8);
    float32x4x2_t vo;
    float32x4x2_t wo;
    vo.val[0] = vfmsq_f32(vmulq_f32(va.val[0], vb.val[0]), va.val[1], vb.val[1]);
    wo.val[0] = vfmsq_f32(vmulq_f32(wa.val[0], wb.val[0]), wa.val[1], wb.val[1]);
    vo.val[1] = vfmaq_f32(vmulq_f32(va.val[0], vb.val[1]), va.val[1], vb.val[0]);
    wo.val[1] = vfmaq_f32(vmulq_f32(wa.val[0], wb.val[1]), wa.val[1], wb.val[0]);
    vst2q_f32(po + 2 * k, vo);
    vst2q_f32(po + 2 * k + 8, wo);
  }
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
  for (; k + 8 <= n; k += 8)
  {
    const float32x4x2_t va = vld2q_f32(pa + 2 * k);
    const float32x4x2_t vb = vld2q_f32(pb + 2 * k);
    const float32x4x2_t wa = vld2q_f32(pa + 2 * k + 8);
    const float32x4x2_t wb = vld2q_f32(pb + 2 * k + 8);
    float32x4x2_t vo;
    float32x4x2_t wo;
    vo.val[0] = vfmaq_f32(vmulq_f32(va.val[0], vb.val[0]), va.val[1], vb.val[1]);
    wo.val[0] = vfmaq_f32(vmulq_f32(wa.val[0], wb.val[0]), wa.val[1], wb.val[1]);
    vo.val[1] = vfmsq_f32(vmulq_f32(va.val[1], vb.val[0]), va.val[0], vb.val[1]);
    wo.val[1] = vfmsq_f32(vmulq_f32(wa.val[1], wb.val[0]), wa.val[0], wb.val[1]);
    vst2q_f32(po + 2 * k, vo);
    vst2q_f32(po + 2 * k + 8, wo);
  }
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
  for (; k + 8 <= n; k += 8)
  {
    const float32x4x2_t v = vld2q_f32(pin + 2 * k);
    const float32x4x2_t w = vld2q_f32(pin + 2 * k + 8);
    vst1q_f32(out + k, vfmaq_f32(vmulq_f32(v.val[0], v.val[0]), v.val[1], v.val[1]));
    vst1q_f32(out + k + 4, vfmaq_f32(vmulq_f32(w.val[0], w.val[0]), w.val[1], w.val[1]));
  }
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
  for (; k + 4 <= n; k += 4)
  {
    const float32x4_t v = vld1q_f32(pin + 2 * k);
    const float32x4_t w = vld1q_f32(pin + 2 * k + 4);
    vst1q_f32(po + 2 * k, vmulq_n_f32(v, gain));
    vst1q_f32(po + 2 * k + 4, vmulq_n_f32(w, gain));
  }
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
  for (; k + 8 <= n; k += 8)
  {
    const float32x4_t w0 = vld1q_f32(win + k);
    const float32x4_t w1 = vld1q_f32(win + k + 4);
    float32x4x2_t v = vld2q_f32(pin + 2 * k);
    float32x4x2_t u = vld2q_f32(pin + 2 * k + 8);
    v.val[0] = vmulq_f32(v.val[0], w0);
    u.val[0] = vmulq_f32(u.val[0], w1);
    v.val[1] = vmulq_f32(v.val[1], w0);
    u.val[1] = vmulq_f32(u.val[1], w1);
    vst2q_f32(po + 2 * k, v);
    vst2q_f32(po + 2 * k + 8, u);
  }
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
  float32x4_t acc_re1 = vdupq_n_f32(0.0f);
  float32x4_t acc_im1 = vdupq_n_f32(0.0f);
  std::size_t k = 0;
  for (; k + 8 <= n; k += 8)
  {
    const float32x4x2_t v = vld2q_f32(piq + 2 * k);
    const float32x4x2_t u = vld2q_f32(piq + 2 * k + 8);
    const float32x4_t h = vld1q_f32(taps + k);
    const float32x4_t g = vld1q_f32(taps + k + 4);
    acc_re = vfmaq_f32(acc_re, v.val[0], h);
    acc_re1 = vfmaq_f32(acc_re1, u.val[0], g);
    acc_im = vfmaq_f32(acc_im, v.val[1], h);
    acc_im1 = vfmaq_f32(acc_im1, u.val[1], g);
  }
  acc_re = vaddq_f32(acc_re, acc_re1);
  acc_im = vaddq_f32(acc_im, acc_im1);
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
  float32x4_t acc_re1 = vdupq_n_f32(0.0f);
  float32x4_t acc_im1 = vdupq_n_f32(0.0f);
  for (; k + 8 <= n; k += 8)
  {
    const float32x4x2_t ua = vld2q_f32(pa + 2 * k + 8);
    const float32x4x2_t ub = vld2q_f32(pb + 2 * k + 8);
    const float32x4x2_t va = vld2q_f32(pa + 2 * k);
    const float32x4x2_t vb = vld2q_f32(pb + 2 * k);
    acc_re = vfmsq_f32(vfmaq_f32(acc_re, va.val[0], vb.val[0]), va.val[1], vb.val[1]);
    acc_im = vfmaq_f32(vfmaq_f32(acc_im, va.val[0], vb.val[1]), va.val[1], vb.val[0]);
    acc_re1 = vfmsq_f32(vfmaq_f32(acc_re1, ua.val[0], ub.val[0]), ua.val[1], ub.val[1]);
    acc_im1 = vfmaq_f32(vfmaq_f32(acc_im1, ua.val[0], ub.val[1]), ua.val[1], ub.val[0]);
  }
  acc_re = vaddq_f32(acc_re, acc_re1);
  acc_im = vaddq_f32(acc_im, acc_im1);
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
  float32x4_t acc_re1 = vdupq_n_f32(0.0f);
  float32x4_t acc_im1 = vdupq_n_f32(0.0f);
  for (; k + 8 <= n; k += 8)
  {
    const float32x4x2_t ua = vld2q_f32(pa + 2 * k + 8);
    const float32x4x2_t ub = vld2q_f32(pb + 2 * k + 8);
    const float32x4x2_t va = vld2q_f32(pa + 2 * k);
    const float32x4x2_t vb = vld2q_f32(pb + 2 * k);
    acc_re = vfmaq_f32(vfmaq_f32(acc_re, va.val[0], vb.val[0]), va.val[1], vb.val[1]);
    acc_im = vfmsq_f32(vfmaq_f32(acc_im, va.val[1], vb.val[0]), va.val[0], vb.val[1]);
    acc_re1 = vfmaq_f32(vfmaq_f32(acc_re1, ua.val[0], ub.val[0]), ua.val[1], ub.val[1]);
    acc_im1 = vfmsq_f32(vfmaq_f32(acc_im1, ua.val[1], ub.val[0]), ua.val[0], ub.val[1]);
  }
  acc_re = vaddq_f32(acc_re, acc_re1);
  acc_im = vaddq_f32(acc_im, acc_im1);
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

  // Complex conjugate of each value, and the K values in reverse order (the
  // real FFT's k / m - k pairing, rfft_kernels.hpp).
  SIG_ALWAYS_INLINE static auto conj(float32x4_t x) noexcept -> float32x4_t
  {
    static constexpr float S[4] = {1.0F, -1.0F, 1.0F, -1.0F};
    return vmulq_f32(x, vld1q_f32(S));
  }
  SIG_ALWAYS_INLINE static auto reverse(float32x4_t x) noexcept -> float32x4_t
  {
    return vextq_f32(x, x, 2);
  }
  // Two vectors of columns a pass in the radix-3 and radix-5 DIT stages: an
  // in-order core cannot overlap one column's chain with the next on its own.
  static constexpr bool ODD_TWO_COLUMNS = true;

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

  // Complex conjugate of each value, and the K values in reverse order (the
  // real FFT's k / m - k pairing, rfft_kernels.hpp).
  SIG_ALWAYS_INLINE static auto conj(float64x2_t x) noexcept -> float64x2_t
  {
    return vcopyq_laneq_f64(x, 1, vnegq_f64(x), 1);
  }
  SIG_ALWAYS_INLINE static auto reverse(float64x2_t x) noexcept -> float64x2_t
  {
    return x;
  }
  static constexpr bool ODD_TWO_COLUMNS = true;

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

// complex<double> two values a register pair, real parts in one register and
// imaginary parts in the other (ld2 / st2 split and join them), for the
// Stockham stages. Multiplying by +-i is then a swap of the pair, and a
// twiddle multiply needs no lane permutes: on a Cortex-A53, where a 128-bit
// double operation costs two scalar ones, the permutes of the interleaved
// form were the overhead (see fft_neon_f64_planar_stockham in dispatch.cpp).
struct neon64_fft_ops_f64x2
{
  using T = double;
  struct v
  {
    float64x2_t re;
    float64x2_t im;
  };
  static constexpr std::size_t K = 2;

  // Complex conjugate of each value, and the K values in reverse order (the
  // real FFT's k / m - k pairing, rfft_kernels.hpp).
  SIG_ALWAYS_INLINE static auto conj(v x) noexcept -> v
  {
    return {x.re, vnegq_f64(x.im)};
  }
  SIG_ALWAYS_INLINE static auto reverse(v x) noexcept -> v
  {
    return {vextq_f64(x.re, x.re, 1), vextq_f64(x.im, x.im, 1)};
  }

  SIG_ALWAYS_INLINE static auto load(const std::complex<double>* p) noexcept -> v
  {
    const float64x2x2_t t = vld2q_f64(reinterpret_cast<const double*>(p));
    return {t.val[0], t.val[1]};
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<double>* p, v x) noexcept -> void
  {
    vst2q_f64(reinterpret_cast<double*>(p), float64x2x2_t{{x.re, x.im}});
  }
  SIG_ALWAYS_INLINE static auto add(v a, v b) noexcept -> v
  {
    return {vaddq_f64(a.re, b.re), vaddq_f64(a.im, b.im)};
  }
  SIG_ALWAYS_INLINE static auto sub(v a, v b) noexcept -> v
  {
    return {vsubq_f64(a.re, b.re), vsubq_f64(a.im, b.im)};
  }
  SIG_ALWAYS_INLINE static auto scale(v a, double s) noexcept -> v
  {
    return {vmulq_n_f64(a.re, s), vmulq_n_f64(a.im, s)};
  }
  SIG_ALWAYS_INLINE static auto madd(v acc, v x, double s) noexcept -> v
  {
    return {vfmaq_n_f64(acc.re, x.re, s), vfmaq_n_f64(acc.im, x.im, s)};
  }
  // Of two twiddles loaded as data: their cosines (re) or sines (im), which
  // tw_mul reads from the re half.
  SIG_ALWAYS_INLINE static auto dup_re(v x) noexcept -> v
  {
    return {x.re, x.re};
  }
  SIG_ALWAYS_INLINE static auto dup_im(v x) noexcept -> v
  {
    return {x.im, x.im};
  }
  // x (c + i s), or x (c - i s) when Inv; c = wr.re, s = wi.re.
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto tw_mul(v x, v wr, v wi) noexcept -> v
  {
    const float64x2_t c = wr.re;
    const float64x2_t s = wi.re;
    if constexpr (Inv)
    {
      return {vfmaq_f64(vmulq_f64(x.re, c), x.im, s), vfmsq_f64(vmulq_f64(x.im, c), x.re, s)};
    }
    else
    {
      return {vfmsq_f64(vmulq_f64(x.re, c), x.im, s), vfmaq_f64(vmulq_f64(x.im, c), x.re, s)};
    }
  }
  // -i x, or +i x when Inv.
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto rot(v x) noexcept -> v
  {
    return Inv ? v{vnegq_f64(x.im), x.re} : v{x.im, vnegq_f64(x.re)};
  }
  // p = a + rot(b), m = a - rot(b), with no negation.
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto pm_rot(v a, v b, v& p, v& m) noexcept -> void
  {
    if constexpr (Inv)
    {
      p = {vsubq_f64(a.re, b.im), vaddq_f64(a.im, b.re)};
      m = {vaddq_f64(a.re, b.im), vsubq_f64(a.im, b.re)};
    }
    else
    {
      p = {vaddq_f64(a.re, b.im), vsubq_f64(a.im, b.re)};
      m = {vsubq_f64(a.re, b.im), vaddq_f64(a.im, b.re)};
    }
  }
  // 2 x 2 complex transpose.
  SIG_ALWAYS_INLINE static auto transpose(const v* in, v* out) noexcept -> void
  {
    out[0] = {vzip1q_f64(in[0].re, in[1].re), vzip1q_f64(in[0].im, in[1].im)};
    out[1] = {vzip2q_f64(in[0].re, in[1].re), vzip2q_f64(in[0].im, in[1].im)};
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
    // One bit per next state, in state order: 16 states, two bytes. trn1 of
    // the 16-bit masks as bytes puts the u=0 and u=1 decisions of each
    // butterfly side by side; three pairwise adds sum each byte's eight
    // weighted lanes, where two addv were slower on the A53.
    const uint8x16_t m = vandq_u8(
        vtrn1q_u8(vreinterpretq_u8_u16(vcgtq_s16(c0h, c0l)), vreinterpretq_u8_u16(vcgtq_s16(c1h, c1l))), weights);
    uint8x8_t p = vpadd_u8(vget_low_u8(m), vget_high_u8(m));
    p = vpadd_u8(p, p);
    p = vpadd_u8(p, p);
    vst1_lane_u16(reinterpret_cast<uint16_t*>(dec + j / 4), vreinterpret_u16_u8(p), 0);
  }
  return j;
}

// The branch-metric table of scalar::viterbi_branch_lut, without its loop: the
// LLRs are halved toward zero s times, s the number of k >= 0 for which the
// sum of |l| >> k still exceeds 127 (that sum only falls as k grows). With no
// branch the compiler can schedule it among the previous step's ACS, which on
// the in-order A53 is where it is free. Entry c of the result is the sum over
// streams of -l for a 1 bit of c and +l for a 0, as int8_t.
template <unsigned RInv>
SIG_ALWAYS_INLINE auto neon64_viterbi_lut(const llr8_t* llrs) noexcept -> int8x16_t
{
  std::array<int32_t, RInv> a{};
  std::array<int32_t, RInv> neg{};
  for (unsigned r = 0; r < RInv; ++r)
  {
    const int32_t v = llrs[r].raw;
    neg[r] = v >> 31;
    a[r] = (v ^ neg[r]) - neg[r];
  }
  // At most RInv * 128 = 512: by k = 3 every sum is 127 or less.
  int32_t s = 0;
  for (int32_t k = 0; k < 3; ++k)
  {
    int32_t sum = 0;
    for (unsigned r = 0; r < RInv; ++r)
    {
      sum += a[r] >> k;
    }
    s += (sum > 127) ? 1 : 0;
  }
  // The masks select the streams whose bit is set in each entry's codeword.
  static constexpr auto masks = []
  {
    std::array<std::array<uint8_t, 16>, 4> m{};
    for (unsigned r = 0; r < 4; ++r)
    {
      for (unsigned c = 0; c < 16; ++c)
      {
        m[r][c] = ((c >> r) & 1U) != 0U ? 0xFF : 0x00;
      }
    }
    return m;
  }();
  int8x16_t lut = vdupq_n_s8(0);
  for (unsigned r = 0; r < RInv; ++r)
  {
    const int32_t l = ((a[r] >> s) ^ neg[r]) - neg[r];
    const int8x16_t m = vreinterpretq_s8_u8(vld1q_u8(masks[r].data()));
    // (l ^ m) - m: +l where the bit is 0, -l where it is 1.
    lut = vaddq_s8(lut, vsubq_s8(veorq_s8(vdupq_n_s8(static_cast<int8_t>(l)), m), m));
  }
  return lut;
}

// The branch-metric tables of eight steps at once, one step a lane, for rates
// 1/2 and 1/3: neon64_viterbi_lut's arithmetic in int16_t lanes. Step i's
// 2^RInv entries go to out[i * 2^RInv ...]. (At rate 1/4 the 16 entries a
// step would take a transpose; that rate builds its tables a step at a time.)
template <unsigned RInv>
SIG_ALWAYS_INLINE auto neon64_viterbi_lut8(const llr8_t* llrs, int8_t* out) noexcept -> void
{
  static_assert(RInv == 2 || RInv == 3);
  int16x8_t l[RInv];
  const auto* p = reinterpret_cast<const int8_t*>(llrs);
  if constexpr (RInv == 2)
  {
    const int8x8x2_t v = vld2_s8(p);
    l[0] = vmovl_s8(v.val[0]);
    l[1] = vmovl_s8(v.val[1]);
  }
  else
  {
    const int8x8x3_t v = vld3_s8(p);
    l[0] = vmovl_s8(v.val[0]);
    l[1] = vmovl_s8(v.val[1]);
    l[2] = vmovl_s8(v.val[2]);
  }
  int16x8_t a[RInv];
  int16x8_t sum0 = vdupq_n_s16(0);
  int16x8_t sum1 = vdupq_n_s16(0);
  int16x8_t sum2 = vdupq_n_s16(0);
  for (unsigned r = 0; r < RInv; ++r)
  {
    a[r] = vabsq_s16(l[r]);
    sum0 = vaddq_s16(sum0, a[r]);
    sum1 = vsraq_n_s16(sum1, a[r], 1);
    sum2 = vsraq_n_s16(sum2, a[r], 2);
  }
  // Minus the halvings: each true compare is -1.
  const int16x8_t lim = vdupq_n_s16(127);
  const int16x8_t neg_s = vaddq_s16(vaddq_s16(vreinterpretq_s16_u16(vcgtq_s16(sum0, lim)),
                                               vreinterpretq_s16_u16(vcgtq_s16(sum1, lim))),
                                     vreinterpretq_s16_u16(vcgtq_s16(sum2, lim)));
  int8x8_t e[1U << RInv];
  if constexpr (RInv == 2)
  {
    const int16x8_t x0 = vbslq_s16(vcltzq_s16(l[0]), vnegq_s16(vshlq_s16(a[0], neg_s)), vshlq_s16(a[0], neg_s));
    const int16x8_t x1 = vbslq_s16(vcltzq_s16(l[1]), vnegq_s16(vshlq_s16(a[1], neg_s)), vshlq_s16(a[1], neg_s));
    // Entry c: +l_r where bit r of c is 0, -l_r where it is 1.
    const int8x8_t p01 = vmovn_s16(vaddq_s16(x0, x1));
    const int8x8_t m01 = vmovn_s16(vsubq_s16(x0, x1));
    e[0] = p01;
    e[1] = vneg_s8(m01);
    e[2] = m01;
    e[3] = vneg_s8(p01);
    int8x8x4_t st{{e[0], e[1], e[2], e[3]}};
    vst4_s8(out, st);
  }
  else
  {
    int16x8_t x[3];
    for (unsigned r = 0; r < 3; ++r)
    {
      const int16x8_t m = vshlq_s16(a[r], neg_s);
      x[r] = vbslq_s16(vcltzq_s16(l[r]), vnegq_s16(m), m);
    }
    // c = 0..3 with bit 2 clear: +l2; c = 4..7 its negation.
    const int16x8_t p01 = vaddq_s16(x[0], x[1]);
    const int16x8_t m01 = vsubq_s16(x[0], x[1]);
    e[0] = vmovn_s16(vaddq_s16(p01, x[2]));
    e[1] = vmovn_s16(vsubq_s16(x[2], m01));
    e[2] = vmovn_s16(vaddq_s16(m01, x[2]));
    e[3] = vmovn_s16(vsubq_s16(x[2], p01));
    for (unsigned c = 0; c < 4; ++c)
    {
      e[c + 4] = vneg_s8(e[3 - c]);
    }
    // As int16_t lanes, (e0, e1) (e2, e3) (e4, e5) (e6, e7): st4 writes a
    // step's eight entries in order.
    int16x8x4_t st;
    for (unsigned k = 0; k < 4; ++k)
    {
      st.val[k] = vreinterpretq_s16_s8(vcombine_s8(vzip1_s8(e[2 * k], e[2 * k + 1]), vzip2_s8(e[2 * k], e[2 * k + 1])));
    }
    vst4q_s16(reinterpret_cast<int16_t*>(out), st);
  }
}

// The whole forward recursion for a symmetric code with 64 states (K = 7, the
// 802.11, LTE and DVB codes), its metrics in eight registers from the first
// step to the last. The general loop stores each step's metrics with st2 and
// loads them back for the next; here the interleave is a zip in registers.
// Each step's 64 decisions are one 64-bit word: trn1 lays a group's u = 0 and
// u = 1 decisions side by side in state order, and four ands with the bit
// weights and four pairwise adds sum each byte's eight lanes, where the
// general loop spent eight addv, slow on the A53. The branch-metric tables
// are made ahead, eight steps to a pass (rates 1/2 and 1/3), and each step
// loads its own with one ld1r. Bit-exact with the general loop.
template <unsigned RInv>
auto neon64_viterbi_k7_sym(
    const uint8_t* codes,
    const llr8_t* llrs,
    std::size_t steps,
    int16_t* metrics,
    int16_t* scratch,
    uint8_t* decisions,
    std::size_t row_bytes) noexcept -> int16_t*
{
  constexpr std::size_t E = std::size_t{1} << RInv; // table entries a step
  constexpr bool AHEAD = RInv <= 3;
  constexpr std::size_t CHUNK = 64;
  alignas(16) int8_t luts[AHEAD ? CHUNK * E : 16];
  int16x8_t m[8];
  for (std::size_t i = 0; i < 8; ++i)
  {
    m[i] = vld1q_s16(metrics + 8 * i);
  }
  const uint8x16_t c_lo = vandq_u8(vld1q_u8(codes), vdupq_n_u8(0x0F));
  const uint8x16_t c_hi = vandq_u8(vld1q_u8(codes + 16), vdupq_n_u8(0x0F));
  const uint8x16_t weights = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const int16x8_t floor = vdupq_n_s16(-24000);
  for (std::size_t t0 = 0; t0 < steps; t0 += CHUNK)
  {
    const std::size_t n = std::min(CHUNK, steps - t0);
    if constexpr (AHEAD)
    {
      std::size_t i = 0;
      for (; i + 8 <= n; i += 8)
      {
        neon64_viterbi_lut8<RInv>(llrs + (t0 + i) * RInv, luts + i * E);
      }
      for (; i < n; ++i)
      {
        const int8x16_t one = neon64_viterbi_lut<RInv>(llrs + (t0 + i) * RInv);
        if constexpr (E == 4)
        {
          vst1q_lane_s32(reinterpret_cast<int32_t*>(luts + i * E), vreinterpretq_s32_s8(one), 0);
        }
        else
        {
          vst1_s8(luts + i * E, vget_low_s8(one));
        }
      }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
      const std::size_t t = t0 + i;
      int8x16_t lut;
      if constexpr (!AHEAD)
      {
        lut = neon64_viterbi_lut<RInv>(llrs + t * RInv);
      }
      else if constexpr (E == 4)
      {
        lut = vreinterpretq_s8_s32(vld1q_dup_s32(reinterpret_cast<const int32_t*>(luts + i * E)));
      }
      else
      {
        lut = vreinterpretq_s8_s64(vld1q_dup_s64(reinterpret_cast<const int64_t*>(luts + i * E)));
      }
      const int8x16_t b_lo = vqtbl1q_s8(lut, c_lo);
      const int8x16_t b_hi = vqtbl1q_s8(lut, c_hi);
      const int16x8_t b[4] = {vmovl_s8(vget_low_s8(b_lo)), vmovl_high_s8(b_lo), vmovl_s8(vget_low_s8(b_hi)),
                              vmovl_high_s8(b_hi)};
      int16x8_t nx[8];
      uint8x16_t d[4];
      for (std::size_t q = 0; q < 4; ++q)
      {
        const int16x8_t c0l = vqaddq_s16(m[q], b[q]);
        const int16x8_t c0h = vqsubq_s16(m[q + 4], b[q]);
        const int16x8_t c1l = vqsubq_s16(m[q], b[q]);
        const int16x8_t c1h = vqaddq_s16(m[q + 4], b[q]);
        const int16x8_t n0 = vmaxq_s16(c0l, c0h);
        const int16x8_t n1 = vmaxq_s16(c1l, c1h);
        nx[2 * q] = vzip1q_s16(n0, n1);
        nx[2 * q + 1] = vzip2q_s16(n0, n1);
        d[q] = vandq_u8(
            vtrn1q_u8(vreinterpretq_u8_u16(vcgtq_s16(c0h, c0l)), vreinterpretq_u8_u16(vcgtq_s16(c1h, c1l))), weights);
      }
      const uint8x16_t s = vpaddq_u8(vpaddq_u8(d[0], d[1]), vpaddq_u8(d[2], d[3]));
      vst1_u8(decisions + t * row_bytes, vget_low_u8(vpaddq_u8(s, s)));
      for (std::size_t k = 0; k < 8; ++k)
      {
        m[k] = nx[k];
      }
      if (((t + 1) & 31U) == 0U)
      {
        // scalar::viterbi_renormalize: the metrics stay within int16_t
        // between renormalizations, so the difference needs no widening.
        const int16x8_t a = vmaxq_s16(vmaxq_s16(vmaxq_s16(m[0], m[1]), vmaxq_s16(m[2], m[3])),
                                      vmaxq_s16(vmaxq_s16(m[4], m[5]), vmaxq_s16(m[6], m[7])));
        const int16x8_t anchor = vdupq_n_s16(vmaxvq_s16(a));
        for (std::size_t k = 0; k < 8; ++k)
        {
          m[k] = vmaxq_s16(vsubq_s16(m[k], anchor), floor);
        }
      }
    }
  }
  // Where the general loop, swapping its two buffers each step, ends.
  int16_t* const out = (steps & 1U) != 0U ? scratch : metrics;
  for (std::size_t i = 0; i < 8; ++i)
  {
    vst1q_s16(out + 8 * i, m[i]);
  }
  return out;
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
  if (trellis.symmetric && trellis.half_states == 32)
  {
    switch (trellis.rate_inv)
    {
      case 2:
        return neon64_viterbi_k7_sym<2>(trellis.out_lo_u0, llrs, steps, metrics, scratch, decisions, row_bytes);
      case 3:
        return neon64_viterbi_k7_sym<3>(trellis.out_lo_u0, llrs, steps, metrics, scratch, decisions, row_bytes);
      default:
        return neon64_viterbi_k7_sym<4>(trellis.out_lo_u0, llrs, steps, metrics, scratch, decisions, row_bytes);
    }
  }

  const auto general = [](const int16_t* prev, const int8_t* lut, const uint8_t* lo0, const uint8_t* hi0, const uint8_t* lo1,
                          const uint8_t* hi1, int16_t* next, uint8_t* dec, std::size_t half) noexcept
  { return neon64_acs_i16_impl<false>(prev, lut, lo0, hi0, lo1, hi1, next, dec, half); };
  const auto symmetric = [](const int16_t* prev, const int8_t* lut, const uint8_t* lo0, int16_t* next, uint8_t* dec,
                            std::size_t half) noexcept
  { return neon64_acs_i16_impl<true>(prev, lut, lo0, nullptr, nullptr, nullptr, next, dec, half); };
  return scalar::viterbi_forward_target(trellis, llrs, steps, metrics, scratch, decisions, row_bytes, general, symmetric);
}

// The CRC32 instructions are optional in ARMv8.0, though every Cortex-A53 we
// target has them. Built for them whatever -mcpu says, and used only when the
// kernel reports them.
[[nodiscard]] auto neon64_has_crc32() noexcept -> bool
{
#if defined(__ARM_FEATURE_CRC32)
  return true;
#elif defined(__linux__)
  static const bool has = (getauxval(AT_HWCAP) & (1UL << 7)) != 0; // HWCAP_CRC32
  return has;
#else
  return false;
#endif
}

template <bool Castagnoli>
__attribute__((target("+crc"))) SIG_ALWAYS_INLINE auto neon64_crc32_word(uint32_t c, uint64_t v) noexcept -> uint32_t
{
  if constexpr (Castagnoli)
  {
    return __builtin_aarch64_crc32cx(c, v);
  }
  else
  {
    return __builtin_aarch64_crc32x(c, v);
  }
}

template <bool Castagnoli>
__attribute__((target("+crc"))) SIG_ALWAYS_INLINE auto neon64_crc32_byte(uint32_t c, uint8_t v) noexcept -> uint32_t
{
  if constexpr (Castagnoli)
  {
    return __builtin_aarch64_crc32cb(c, v);
  }
  else
  {
    return __builtin_aarch64_crc32b(c, v);
  }
}

// Three streams of `BLOCK` bytes while at least 3 * BLOCK remain, as on x86:
// the A53's crc32x has a latency of several cycles and issues every cycle, so
// one dependency chain leaves most of it idle. Streams two and three start from
// zero and are folded in with the zero-shift tables.
template <bool Castagnoli, std::size_t BLOCK>
__attribute__((target("+crc"))) SIG_ALWAYS_INLINE auto neon64_crc32_three_way(
    uint32_t& c, const uint8_t*& p, std::size_t& len) noexcept -> void
{
  constexpr uint32_t POLY = Castagnoli ? 0x82F63B78U : 0xEDB88320U;
  constexpr const auto& shift = scalar::CRC32_SHIFT<POLY, BLOCK>;
  while (len >= 3 * BLOCK)
  {
    uint32_t c1 = 0;
    uint32_t c2 = 0;
    for (std::size_t i = 0; i < BLOCK; i += 8)
    {
      uint64_t v0 = 0;
      uint64_t v1 = 0;
      uint64_t v2 = 0;
      std::memcpy(&v0, p + i, 8);
      std::memcpy(&v1, p + BLOCK + i, 8);
      std::memcpy(&v2, p + 2 * BLOCK + i, 8);
      c = neon64_crc32_word<Castagnoli>(c, v0);
      c1 = neon64_crc32_word<Castagnoli>(c1, v1);
      c2 = neon64_crc32_word<Castagnoli>(c2, v2);
    }
    c = shift(shift(c) ^ c1) ^ c2;
    p += 3 * BLOCK;
    len -= 3 * BLOCK;
  }
}

template <bool Castagnoli>
__attribute__((target("+crc"))) auto neon64_crc32_hw(uint32_t c, const uint8_t* p, std::size_t len) noexcept -> uint32_t
{
  neon64_crc32_three_way<Castagnoli, 1024>(c, p, len);
  neon64_crc32_three_way<Castagnoli, 128>(c, p, len);
  for (; len >= 8; p += 8, len -= 8)
  {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    c = neon64_crc32_word<Castagnoli>(c, v);
  }
  for (; len > 0; ++p, --len)
  {
    c = neon64_crc32_byte<Castagnoli>(c, *p);
  }
  return c;
}

auto neon64_crc32_ieee(uint32_t state, const uint8_t* data, std::size_t len) noexcept -> uint32_t
{
  if (neon64_has_crc32())
  {
    return neon64_crc32_hw<false>(state, data, len);
  }
  return scalar::crc32_ref_scalar<0xEDB88320U>(state, data, len);
}

auto neon64_crc32c(uint32_t state, const uint8_t* data, std::size_t len) noexcept -> uint32_t
{
  if (neon64_has_crc32())
  {
    return neon64_crc32_hw<true>(state, data, len);
  }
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

// Single-frame max-log BCJR on NEON: the eight states in two registers.
//
// AVX2 holds the states in one register and permutes it twice a step; NEON has
// no cheap eight-lane permute (a two-register TBL), so the states are kept in
// orders where one step needs only a zip or unzip of the two registers.
// Searched over every split of the trellis into two lane orders:
//
//   alpha, even/odd: X = states (0, 2, 4, 6), Y = (1, 3, 5, 7). Each lane of
//     X and Y holds both predecessors of state j (and of j + 4), so a step
//     yields states 0-3 and 4-7 lane by lane, and uzp1 / uzp2 of those give
//     the even/odd layout back.
//   beta, natural: U = (0, 1, 2, 3), V = (4, 5, 6, 7). A step yields the even
//     and odd states lane by lane -- the layout alpha is stored in, so the
//     app sums pair up lane for lane -- and zip1 / zip2 restore U and V.
//
// Which register holds the input-0 branch alternates by lane; that becomes a
// fixed sign pattern on the branch metric (forward) or a fixed select
// (backward). The branch metrics are the scalar kernel's own hs + hp and
// hs - hp, so every sum matches it; max is exact whatever the order.
// alpha_scratch holds the even/odd layout, which only this kernel reads.
auto neon64_turbo_siso_maxlog_f32(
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
  constexpr float NEG_INF = -1.0e9f;
  // Lanes 1 and 3 negated: (a, -b, b, -a) from (a, b, b, a).
  const uint32x4_t odd_sign = {0U, 0x80000000U, 0U, 0x80000000U};
  // Backward: lanes where U, not V, holds the even state's input-0 successor.
  const uint32x4_t u_first = {~0U, 0U, ~0U, 0U};

  // (a, b, b, a) with a = hs + hp and b = hs - hp, rounded as the scalar does.
  const auto branch = [](float hs, float hp) noexcept -> float32x4_t
  {
    const float32x2_t ab = {hs + hp, hs - hp};
    return vcombine_f32(ab, vrev64_f32(ab));
  };

  float32x4_t x = {0.0f, NEG_INF, NEG_INF, NEG_INF};
  float32x4_t y = vdupq_n_f32(NEG_INF);
  vst1q_f32(alpha_scratch, x);
  vst1q_f32(alpha_scratch + 4, y);

  for (std::size_t i = 0; i < k; ++i)
  {
    const float hs = 0.5f * (sys[i] + apriori[i]);
    const float hp = 0.5f * par[i];
    // State j's branch metric, signed for the register its input-0
    // predecessor is in: + where that is X, - where it is Y.
    const float32x4_t g = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(branch(hs, hp)), odd_sign));
    const float32x4_t lo = vmaxq_f32(vaddq_f32(x, g), vsubq_f32(y, g)); // states 0-3
    const float32x4_t hi = vmaxq_f32(vsubq_f32(x, g), vaddq_f32(y, g)); // states 4-7
    const float32x4_t norm = vdupq_laneq_f32(lo, 0);
    x = vsubq_f32(vuzp1q_f32(lo, hi), norm);
    y = vsubq_f32(vuzp2q_f32(lo, hi), norm);
    vst1q_f32(alpha_scratch + (i + 1) * 8, x);
    vst1q_f32(alpha_scratch + (i + 1) * 8 + 4, y);
  }

  float32x4_t u = {0.0f, NEG_INF, NEG_INF, NEG_INF};
  float32x4_t v = vdupq_n_f32(NEG_INF);
  // One backward step: the even and odd states' candidates from U and V.
  const auto candidates = [&](float hs, float hp, float32x4_t& b0e, float32x4_t& b1e, float32x4_t& b0o,
                              float32x4_t& b1o) noexcept
  {
    const float32x4_t g = branch(hs, hp);
    const float32x4_t p = vbslq_f32(u_first, u, v);
    const float32x4_t q = vbslq_f32(u_first, v, u);
    b0e = vaddq_f32(p, g);
    b1e = vsubq_f32(q, g);
    b0o = vaddq_f32(q, g);
    b1o = vsubq_f32(p, g);
  };
  const auto advance = [&](float32x4_t ne, float32x4_t no) noexcept
  {
    const float32x4_t norm = vdupq_laneq_f32(ne, 0);
    u = vsubq_f32(vzip1q_f32(ne, no), norm);
    v = vsubq_f32(vzip2q_f32(ne, no), norm);
  };

  for (int t = 2; t >= 0; --t)
  {
    float32x4_t b0e, b1e, b0o, b1o;
    candidates(0.5f * tail6[2 * t], 0.5f * tail6[2 * t + 1], b0e, b1e, b0o, b1o);
    advance(vmaxq_f32(b0e, b1e), vmaxq_f32(b0o, b1o));
  }

  for (std::size_t ii = k; ii > 0; --ii)
  {
    const std::size_t i = ii - 1;
    const float l_in = sys[i] + apriori[i];
    float32x4_t b0e, b1e, b0o, b1o;
    candidates(0.5f * l_in, 0.5f * par[i], b0e, b1e, b0o, b1o);
    const float32x4_t ae = vld1q_f32(alpha_scratch + i * 8);
    const float32x4_t ao = vld1q_f32(alpha_scratch + i * 8 + 4);
    const float m0 = vmaxvq_f32(vmaxq_f32(vaddq_f32(ae, b0e), vaddq_f32(ao, b0o)));
    const float m1 = vmaxvq_f32(vmaxq_f32(vaddq_f32(ae, b1e), vaddq_f32(ao, b1o)));
    const float app = m0 - m1;
    app_out[i] = app;
    ext_out[i] = std::clamp((app - l_in) * ext_scale, -24.0f, 24.0f);
    advance(vmaxq_f32(b0e, b1e), vmaxq_f32(b0o, b1o));
  }
}

// e^x for x in [-87, 0]: 2^n times a degree-5 polynomial on
// [-ln 2 / 2, ln 2 / 2], as log1p_exp_neg_avx2 takes it.
SIG_ALWAYS_INLINE auto neon64_exp_nonpos(float32x4_t x) noexcept -> float32x4_t
{
  const float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
  const float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.6931471805599453f));
  float32x4_t p = vfmaq_f32(vdupq_n_f32(0.0416666667f), r, vdupq_n_f32(0.0083333333f));
  p = vfmaq_f32(vdupq_n_f32(0.16666667f), r, p);
  p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
  p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
  p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
  const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

// ln x for x in [FLT_MIN, FLT_MAX]: the exponent, and ln(1 + f) for the
// mantissa taken into [sqrt(1/2), sqrt(2)) as f - f^2/2 + f^3 q(f), q of
// degree 6 (8.7e-8 at most off in float).
SIG_ALWAYS_INLINE auto neon64_log_pos(float32x4_t x) noexcept -> float32x4_t
{
  const int32x4_t bits = vreinterpretq_s32_f32(x);
  // Rebias by sqrt(1/2)'s mantissa so a mantissa from sqrt(2) up borrows into
  // the exponent: m in [sqrt(1/2), sqrt(2)).
  const int32x4_t off = vsubq_s32(bits, vdupq_n_s32(0x3F3504F3));
  const int32x4_t e = vshrq_n_s32(off, 23);
  const float32x4_t m =
      vreinterpretq_f32_s32(vaddq_s32(vandq_s32(off, vdupq_n_s32(0x007FFFFF)), vdupq_n_s32(0x3F3504F3)));
  const float32x4_t f = vsubq_f32(m, vdupq_n_f32(1.0f));
  float32x4_t q = vfmaq_f32(vdupq_n_f32(-0.14118431508541107f), f, vdupq_n_f32(0.0927228331565857f));
  q = vfmaq_f32(vdupq_n_f32(0.14676378667354584f), f, q);
  q = vfmaq_f32(vdupq_n_f32(-0.16592855751514435f), f, q);
  q = vfmaq_f32(vdupq_n_f32(0.19985128939151764f), f, q);
  q = vfmaq_f32(vdupq_n_f32(-0.2500092089176178f), f, q);
  q = vfmaq_f32(vdupq_n_f32(0.3333340883255005f), f, q);
  const float32x4_t f2 = vmulq_f32(f, f);
  const float32x4_t lnm = vfmaq_f32(vfmsq_f32(f, f2, vdupq_n_f32(0.5f)), vmulq_f32(f2, f), q);
  return vfmaq_f32(lnm, vcvtq_f32_s32(e), vdupq_n_f32(0.6931471805599453f));
}

// The branch-metric factors of two trellis steps. In the linear domain a
// branch weighs e^(+-hs +- hp); scaled by e^(-|hs| - |hp|), common to every
// branch of a step, each factor is 1 or e^(-2|h|), which cannot overflow and
// leaves the branch agreeing with both signs at exactly 1. From
// h = (hs0, hp0, hs1, hp1):
//   s = (e^(hs0 - |hs0|), e^(-hs0 - |hs0|), the same for hs1)    "sp, sn"
//   p = (e^(hp0 - |hp0|), e^(-hp0 - |hp0|), the same for hp1)    "pp, pn"
//
// |hp| is taken to 40 at most (an LLR of 80): from every state the branch
// whose input bit agrees with hs weighs at least e^(-2|hp|), so the eight
// metrics, normalized to sum 1 each step, sum to at least e^(-80) / 8 after
// the next -- inside float. |hs| goes to 43.5, the exponential's range.
SIG_ALWAYS_INLINE auto neon64_turbo_lin_factors(float32x4_t h, float32x4_t& s, float32x4_t& p) noexcept -> void
{
  const float32x4_t lim = {-87.0f, -80.0f, -87.0f, -80.0f};
  const float32x4_t e = neon64_exp_nonpos(vmaxq_f32(vmulq_n_f32(vabsq_f32(h), -2.0f), lim));
  const uint32x4_t nonneg = vcgezq_f32(h);
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t pos = vbslq_f32(nonneg, one, e);
  const float32x4_t neg = vbslq_f32(nonneg, e, one);
  s = vtrn1q_f32(pos, neg);
  p = vtrn2q_f32(pos, neg);
}

// Exact Log-MAP as the normalized MAP recursion: the same trellis in the
// linear domain, where max* is an addition. Mathematically the log-domain
// recursion (exp of every log metric, up to one scale a step), but its only
// transcendentals are the two exponentials a step above -- which depend on
// the inputs alone, so they run beside the recursion -- and one logarithm a
// bit for the extrinsic, after it. max* in the log domain put an exponential
// and a logarithm on the recursion's critical path for every state.
//
// The register layouts are neon64_turbo_siso_maxlog_f32's: X/Y even/odd
// forward, U/V natural backward, alpha_scratch the even/odd rows.
//
// The extrinsic leaves out the systematic factor: L_e = ln(S0 / S1) with
// S_u = sum of alpha * parity weight * beta over the input-u branches, and
// app = L_e + l_in. Taking app first and subtracting l_in would lose L_e to an
// underflowed systematic weight whenever |l_in| is large.
//
// Each step is normalized to sum 1 by a reciprocal estimate: any positive
// scale cancels from S0 / S1, so 8 bits of it are enough.
auto neon64_turbo_siso_logmap_f32(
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
  const uint32x4_t u_first = {~0U, 0U, ~0U, 0U};
  const auto normalize = [](float32x4_t a, float32x4_t b) noexcept -> float
  { return vrecpes_f32(vaddvq_f32(vaddq_f32(a, b))); };
  // (hs, hp) of steps i and i + 1, interleaved.
  const auto halves = [&](std::size_t i0, std::size_t i1) noexcept -> float32x4_t
  {
    const float32x2_t s2 = {sys[i0] + apriori[i0], sys[i1] + apriori[i1]};
    const float32x2_t p2 = {par[i0], par[i1]};
    const float32x2x2_t z = vzip_f32(vmul_n_f32(s2, 0.5f), vmul_n_f32(p2, 0.5f));
    return vcombine_f32(z.val[0], z.val[1]);
  };
  // (sp, sn, sp, sn) and (pp, pp, pn, pn) of step J of a pair.
  const auto fwd_gamma = [](float32x4_t s, float32x4_t p, auto j) noexcept -> float32x4_t
  {
    const float32x4_t ss = vreinterpretq_f32_f64(vdupq_laneq_f64(vreinterpretq_f64_f32(s), decltype(j)::value));
    const float32x4_t pp = (decltype(j)::value == 0) ? vzip1q_f32(p, p) : vzip2q_f32(p, p);
    return vmulq_f32(ss, pp);
  };

  float32x4_t x = {1.0f, 0.0f, 0.0f, 0.0f};
  float32x4_t y = vdupq_n_f32(0.0f);
  vst1q_f32(alpha_scratch, x);
  vst1q_f32(alpha_scratch + 4, y);
  // G+ weighs the X-register predecessor of states 0-3 (even/odd lanes as
  // the max-log kernel's signed g), G- = reversed G+ the Y-register one.
  const auto fwd_step = [&](float32x4_t gp, std::size_t row) noexcept
  {
    const float32x4_t r = vrev64q_f32(gp);
    const float32x4_t gm = vextq_f32(r, r, 2);
    const float32x4_t lo = vfmaq_f32(vmulq_f32(x, gp), y, gm); // states 0-3
    const float32x4_t hi = vfmaq_f32(vmulq_f32(x, gm), y, gp); // states 4-7
    const float c = normalize(lo, hi);
    x = vmulq_n_f32(vuzp1q_f32(lo, hi), c);
    y = vmulq_n_f32(vuzp2q_f32(lo, hi), c);
    vst1q_f32(alpha_scratch + row * 8, x);
    vst1q_f32(alpha_scratch + row * 8 + 4, y);
  };
  std::size_t i = 0;
  for (; i + 2 <= k; i += 2)
  {
    float32x4_t s, p;
    neon64_turbo_lin_factors(halves(i, i + 1), s, p);
    fwd_step(fwd_gamma(s, p, std::integral_constant<int, 0>{}), i + 1);
    fwd_step(fwd_gamma(s, p, std::integral_constant<int, 1>{}), i + 2);
  }
  if (i < k)
  {
    float32x4_t s, p;
    neon64_turbo_lin_factors(halves(i, i), s, p);
    fwd_step(fwd_gamma(s, p, std::integral_constant<int, 0>{}), i + 1);
  }

  // Backward. Gb weighs the input-0 branches, sp * (pp, pn, pn, pp), and Gb'
  // the input-1 ones, sn * (pn, pp, pp, pn): the max-log kernel's +g and -g.
  float32x4_t u = {1.0f, 0.0f, 0.0f, 0.0f};
  float32x4_t v = vdupq_n_f32(0.0f);
  const auto advance = [&](float32x4_t ne, float32x4_t no) noexcept
  {
    const float c = normalize(ne, no);
    u = vmulq_n_f32(vzip1q_f32(ne, no), c);
    v = vmulq_n_f32(vzip2q_f32(ne, no), c);
  };
  // One step from (sp, sn) and (pp, pn): the new beta, and with the alpha row
  // at `arow` the two sums of the extrinsic, stored as a pair at `sums`.
  const auto bwd_step = [&](float32x2_t s2, float32x2_t pp2, const float* arow, float* sums) noexcept
  {
    const float32x4_t h0 = vcombine_f32(pp2, vrev64_f32(pp2)); // (pp, pn, pn, pp)
    const float32x4_t h1 = vrev64q_f32(h0);                    // (pn, pp, pp, pn)
    const float32x4_t gb = vmulq_lane_f32(h0, s2, 0);
    const float32x4_t gbn = vmulq_lane_f32(h1, s2, 1);
    const float32x4_t pv = vbslq_f32(u_first, u, v);
    const float32x4_t qv = vbslq_f32(u_first, v, u);
    if (arow != nullptr)
    {
      const float32x4_t ae = vld1q_f32(arow);
      const float32x4_t ao = vld1q_f32(arow + 4);
      const float32x4_t t0 = vmulq_f32(vfmaq_f32(vmulq_f32(ae, pv), ao, qv), h0);
      const float32x4_t t1 = vmulq_f32(vfmaq_f32(vmulq_f32(ae, qv), ao, pv), h1);
      const float32x4_t hsum = vpaddq_f32(t0, t1);
      vst1_f32(sums, vget_low_f32(vpaddq_f32(hsum, hsum)));
    }
    advance(vfmaq_f32(vmulq_f32(pv, gb), qv, gbn), vfmaq_f32(vmulq_f32(qv, gb), pv, gbn));
  };

  for (int t = 2; t >= 0; --t)
  {
    const float32x2_t h = {0.5f * tail6[2 * t], 0.5f * tail6[2 * t + 1]};
    float32x4_t s, p;
    neon64_turbo_lin_factors(vcombine_f32(h, h), s, p);
    bwd_step(vget_low_f32(s), vget_low_f32(p), nullptr, nullptr);
  }

  // The sums of step i go to 6k + 8 + 2i, past every alpha row still to be
  // read: row i - 1 ends at 8i.
  float* sums = alpha_scratch + 6 * k + 8;
  std::size_t ii = k;
  if (ii % 2 != 0)
  {
    const std::size_t i0 = ii - 1;
    float32x4_t s, p;
    neon64_turbo_lin_factors(halves(i0, i0), s, p);
    bwd_step(vget_low_f32(s), vget_low_f32(p), alpha_scratch + i0 * 8, sums + 2 * i0);
    --ii;
  }
  for (; ii >= 2; ii -= 2)
  {
    const std::size_t i0 = ii - 2;
    float32x4_t s, p;
    neon64_turbo_lin_factors(halves(i0, i0 + 1), s, p);
    bwd_step(vget_high_f32(s), vget_high_f32(p), alpha_scratch + (i0 + 1) * 8, sums + 2 * (i0 + 1));
    bwd_step(vget_low_f32(s), vget_low_f32(p), alpha_scratch + i0 * 8, sums + 2 * i0);
  }

  // L_e = ln(S0 / S1), each sum floored at FLT_MIN (both underflowed: 0) and
  // the ratio kept inside the normal floats.
  const float32x4_t tiny = vdupq_n_f32(std::numeric_limits<float>::min());
  const float32x4_t huge = vdupq_n_f32(std::numeric_limits<float>::max());
  const float32x4_t cap = vdupq_n_f32(24.0f);
  const auto extrinsic = [&](float32x4_t s0, float32x4_t s1) noexcept -> float32x4_t
  {
    const float32x4_t r = vdivq_f32(vmaxq_f32(s0, tiny), vmaxq_f32(s1, tiny));
    return neon64_log_pos(vminq_f32(vmaxq_f32(r, tiny), huge));
  };
  std::size_t j = 0;
  for (; j + 4 <= k; j += 4)
  {
    const float32x4x2_t sv = vld2q_f32(sums + 2 * j);
    const float32x4_t le = extrinsic(sv.val[0], sv.val[1]);
    const float32x4_t l_in = vaddq_f32(vld1q_f32(sys + j), vld1q_f32(apriori + j));
    vst1q_f32(app_out + j, vaddq_f32(le, l_in));
    vst1q_f32(ext_out + j, vminq_f32(vmaxq_f32(vmulq_n_f32(le, ext_scale), vnegq_f32(cap)), cap));
  }
  for (; j < k; ++j)
  {
    const float le = vgetq_lane_f32(extrinsic(vdupq_n_f32(sums[2 * j]), vdupq_n_f32(sums[2 * j + 1])), 0);
    app_out[j] = le + (sys[j] + apriori[j]);
    ext_out[j] = std::clamp(le * ext_scale, -24.0f, 24.0f);
  }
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
  if (exact_log_map)
  {
    neon64_turbo_siso_logmap_f32(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
    return;
  }
  neon64_turbo_siso_maxlog_f32(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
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

// Whether a double Stockham stage of radix `radix` over n / radix columns
// runs split. Each stage reads and writes interleaved memory, so the choice
// is per stage. Measured on the UNO Q, both forms in one session, five
// passes: split ran 1.03-1.19x faster from 147 points (radices 2-9), but
// 0.87-0.94x below 64 (25, 35, 45, 49, 63) and 0.97x at 81, where the
// transposes of the L == 1 stage outweigh the multiplies, and 0.72x at
// 1183 = 7 x 13 x 13, whose radix-13 butterflies need more registers than a
// split pair leaves. With this rule 1183 ran 1.04x and 3549 1.09x (their
// radix-7 stages split), and nothing below 128 points changed.
SIG_ALWAYS_INLINE auto neon64_planar_stage(std::size_t radix, std::size_t columns) noexcept -> bool
{
  return radix <= 9 && radix * columns >= 128 && fft_neon_f64_planar_stockham();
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
  if (neon64_planar_stage(radix, sub_len * next_stride))
  {
    fft_stockham_simd<neon64_fft_ops_f64x2>::stage(src, dst, twiddles, radix, sub_len, next_stride, inverse);
  }
  else
  {
    fft_stockham_simd<neon64_fft_ops_f64>::stage(src, dst, twiddles, radix, sub_len, next_stride, inverse);
  }
}

auto neon64_fft_stockham_l1_cf64(
    const std::complex<double>* src,
    std::complex<double>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  if (neon64_planar_stage(radix, next_stride))
  {
    fft_stockham_simd<neon64_fft_ops_f64x2>::stage(src, dst, nullptr, radix, 1, next_stride, inverse);
  }
  else
  {
    fft_stockham_simd<neon64_fft_ops_f64>::stage(src, dst, nullptr, radix, 1, next_stride, inverse);
  }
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

// Complex-by-real block FIR, written for in-order cores such as the
// Cortex-A53. The generic loop computes one output at a time: two
// multiply-add chains, a separate multiply and add (no fusing without
// -ffp-contract), and two 128-bit loads per two complex products, which leaves
// it waiting on loads and on its own accumulators. These kernels compute
// several outputs at once instead, so each loaded tap or window serves more
// than one product and there are four independent accumulators.

// Eight consecutive outputs of a stride-1 FIR. Output j + m is the sum over i
// of h[i] * x[j + m + i]; the 128-bit load at x + j + i + 2q holds outputs
// 2q and 2q + 1's samples for tap i, so each tap is one fused multiply-add by
// lane per pair of outputs, and taps arrive two at a time from the duplicated
// layout (lanes 0 and 2 of [h_i, h_i, h_i+1, h_i+1]).
SIG_ALWAYS_INLINE auto neon64_fir8_stride1(
    const float* x, const float* taps_dup, std::size_t n_taps, float32x4_t (&acc)[4]) noexcept -> void
{
  float32x4_t a0 = vdupq_n_f32(0.0f);
  float32x4_t a1 = a0;
  float32x4_t a2 = a0;
  float32x4_t a3 = a0;
  std::size_t i = 0;
  for (; i + 2 <= n_taps; i += 2)
  {
    const float32x4_t h = vld1q_f32(taps_dup + 2 * i);
    const float* w = x + 2 * i;
    a0 = vfmaq_laneq_f32(a0, vld1q_f32(w), h, 0);
    a1 = vfmaq_laneq_f32(a1, vld1q_f32(w + 4), h, 0);
    a2 = vfmaq_laneq_f32(a2, vld1q_f32(w + 8), h, 0);
    a3 = vfmaq_laneq_f32(a3, vld1q_f32(w + 12), h, 0);
    a0 = vfmaq_laneq_f32(a0, vld1q_f32(w + 2), h, 2);
    a1 = vfmaq_laneq_f32(a1, vld1q_f32(w + 6), h, 2);
    a2 = vfmaq_laneq_f32(a2, vld1q_f32(w + 10), h, 2);
    a3 = vfmaq_laneq_f32(a3, vld1q_f32(w + 14), h, 2);
  }
  if (i < n_taps)
  {
    const float32x4_t h = vdupq_n_f32(taps_dup[2 * i]);
    const float* w = x + 2 * i;
    a0 = vfmaq_f32(a0, vld1q_f32(w), h);
    a1 = vfmaq_f32(a1, vld1q_f32(w + 4), h);
    a2 = vfmaq_f32(a2, vld1q_f32(w + 8), h);
    a3 = vfmaq_f32(a3, vld1q_f32(w + 12), h);
  }
  acc[0] = a0;
  acc[1] = a1;
  acc[2] = a2;
  acc[3] = a3;
}

// Four outputs with windows and tap rows of their own (a decimator's strided
// windows, or a channelizer's scattered ones). Tap rows that coincide are
// loaded once: the compiler folds the repeated loads when SharedTaps.
template <bool SharedTaps>
SIG_ALWAYS_INLINE auto neon64_fir4_windows(
    const float* const (&w)[4], const float* const (&h)[4], std::size_t n_taps, std::complex<float> (&y)[4]) noexcept
    -> void
{
  const std::size_t n2 = 2 * n_taps;
  float32x4_t a[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
  std::size_t i = 0;
  for (; i + 4 <= n2; i += 4)
  {
    const float32x4_t t0 = vld1q_f32(h[0] + i);
    for (int m = 0; m < 4; ++m)
    {
      const float32x4_t t = SharedTaps ? t0 : vld1q_f32(h[m] + i);
      a[m] = vfmaq_f32(a[m], vld1q_f32(w[m] + i), t);
    }
  }
  for (int m = 0; m < 4; ++m)
  {
    float32x2_t r = vadd_f32(vget_low_f32(a[m]), vget_high_f32(a[m]));
    if (i < n2) // one tap left over: an odd tap count
    {
      r = vfma_f32(r, vld1_f32(w[m] + i), vld1_f32(h[SharedTaps ? 0 : m] + i));
    }
    y[m] = {vget_lane_f32(r, 0), vget_lane_f32(r, 1)};
  }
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
  std::size_t j = 0;
  if (in_stride == 1)
  {
    for (; j + 8 <= count; j += 8)
    {
      float32x4_t acc[4];
      neon64_fir8_stride1(reinterpret_cast<const float*>(in + j), taps_dup, n_taps, acc);
      for (int q = 0; q < 4; ++q)
      {
        out[(j + 2 * q) * out_stride] = {vgetq_lane_f32(acc[q], 0), vgetq_lane_f32(acc[q], 1)};
        out[(j + 2 * q + 1) * out_stride] = {vgetq_lane_f32(acc[q], 2), vgetq_lane_f32(acc[q], 3)};
      }
    }
  }
  for (; j + 4 <= count; j += 4)
  {
    const float* w[4];
    for (int m = 0; m < 4; ++m)
    {
      w[m] = reinterpret_cast<const float*>(in + (j + m) * in_stride);
    }
    const float* const h[4] = {taps_dup, taps_dup, taps_dup, taps_dup};
    std::complex<float> y[4];
    neon64_fir4_windows<true>(w, h, n_taps, y);
    for (int m = 0; m < 4; ++m)
    {
      out[(j + m) * out_stride] = y[m];
    }
  }
  if (j < count)
  {
    fir_block_cf32_generic(in + j * in_stride, taps_dup, n_taps, count - j, in_stride, out_stride, out + j * out_stride);
  }
}

auto neon64_fir_block_gather_cf32(
    const std::complex<float>* const* windows,
    const float* bank_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t arm_stride,
    std::complex<float>* out) noexcept -> void
{
  std::size_t j = 0;
  for (; j + 4 <= count; j += 4)
  {
    const float* w[4];
    const float* h[4];
    for (std::size_t m = 0; m < 4; ++m)
    {
      w[m] = reinterpret_cast<const float*>(windows[j + m]);
      h[m] = bank_dup + (j + m) * arm_stride;
    }
    std::complex<float> y[4];
    neon64_fir4_windows<false>(w, h, n_taps, y);
    for (int m = 0; m < 4; ++m)
    {
      out[j + m] = y[m];
    }
  }
  if (j < count)
  {
    fir_block_gather_cf32_generic(windows + j, bank_dup + j * arm_stride, n_taps, count - j, arm_stride, out + j);
  }
}

// Real block FIR, for the A53 as the complex kernels above. The generic loop
// made each output a dot product of its own: two 8-wide chunks at 17 taps, a
// scalar tail and an 8-way horizontal sum, 80 cycles an output on the A53.

SIG_ALWAYS_INLINE auto neon64_store4_f32(float* out, std::size_t stride, float32x4_t v) noexcept -> void
{
  if (stride == 1)
  {
    vst1q_f32(out, v);
    return;
  }
  vst1q_lane_f32(out, v, 0);
  vst1q_lane_f32(out + stride, v, 1);
  vst1q_lane_f32(out + 2 * stride, v, 2);
  vst1q_lane_f32(out + 3 * stride, v, 3);
}

// Sixteen consecutive outputs at unit stride, one per lane: tap i is one fused
// multiply-add by lane into each of four accumulators, against the window
// loaded at x + 4q + i. Four taps are loaded at a time.
SIG_ALWAYS_INLINE auto neon64_fir16_f32_stride1(const float* x, const float* taps, std::size_t n_taps,
                                                float32x4_t (&acc)[4]) noexcept -> void
{
  float32x4_t a0 = vdupq_n_f32(0.0f);
  float32x4_t a1 = a0;
  float32x4_t a2 = a0;
  float32x4_t a3 = a0;
  std::size_t i = 0;
  const auto tap = [&](const float* w, float32x4_t h, auto lane) noexcept
  {
    constexpr int L = decltype(lane)::value;
    a0 = vfmaq_laneq_f32(a0, vld1q_f32(w), h, L);
    a1 = vfmaq_laneq_f32(a1, vld1q_f32(w + 4), h, L);
    a2 = vfmaq_laneq_f32(a2, vld1q_f32(w + 8), h, L);
    a3 = vfmaq_laneq_f32(a3, vld1q_f32(w + 12), h, L);
  };
  for (; i + 4 <= n_taps; i += 4)
  {
    const float32x4_t h = vld1q_f32(taps + i);
    tap(x + i, h, std::integral_constant<int, 0>{});
    tap(x + i + 1, h, std::integral_constant<int, 1>{});
    tap(x + i + 2, h, std::integral_constant<int, 2>{});
    tap(x + i + 3, h, std::integral_constant<int, 3>{});
  }
  for (; i < n_taps; ++i)
  {
    tap(x + i, vdupq_n_f32(taps[i]), std::integral_constant<int, 0>{});
  }
  acc[0] = a0;
  acc[1] = a1;
  acc[2] = a2;
  acc[3] = a3;
}

// Four outputs with windows of their own (a decimator's), sharing the taps:
// each output accumulates four taps a lane, then two pairwise adds put the
// four sums in one register.
SIG_ALWAYS_INLINE auto neon64_fir4_f32_windows(const float* const (&w)[4], const float* taps, std::size_t n_taps) noexcept
    -> float32x4_t
{
  float32x4_t a[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
  std::size_t i = 0;
  for (; i + 4 <= n_taps; i += 4)
  {
    const float32x4_t h = vld1q_f32(taps + i);
    for (int m = 0; m < 4; ++m)
    {
      a[m] = vfmaq_f32(a[m], vld1q_f32(w[m] + i), h);
    }
  }
  float32x4_t r = vpaddq_f32(vpaddq_f32(a[0], a[1]), vpaddq_f32(a[2], a[3]));
  for (; i < n_taps; ++i)
  {
    const float32x4_t x = {w[0][i], w[1][i], w[2][i], w[3][i]};
    r = vfmaq_n_f32(r, x, taps[i]);
  }
  return r;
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
  std::size_t j = 0;
  if (in_stride == 1)
  {
    for (; j + 16 <= count; j += 16)
    {
      float32x4_t acc[4];
      neon64_fir16_f32_stride1(in + j, taps, n_taps, acc);
      for (std::size_t q = 0; q < 4; ++q)
      {
        neon64_store4_f32(out + (j + 4 * q) * out_stride, out_stride, acc[q]);
      }
    }
  }
  for (; j + 4 <= count; j += 4)
  {
    const float* const w[4] = {in + j * in_stride, in + (j + 1) * in_stride, in + (j + 2) * in_stride,
                               in + (j + 3) * in_stride};
    neon64_store4_f32(out + j * out_stride, out_stride, neon64_fir4_f32_windows(w, taps, n_taps));
  }
  if (j < count)
  {
    fir_block_f32_generic(in + j * in_stride, taps, n_taps, count - j, in_stride, out_stride, out + j * out_stride);
  }
}

struct neon64_xcorr_f32_ops
{
  using V = float32x4_t;
  static constexpr std::size_t W = 4;
  static SIG_ALWAYS_INLINE auto zero() noexcept -> V { return vdupq_n_f32(0.0f); }
  static SIG_ALWAYS_INLINE auto set1(float v) noexcept -> V { return vdupq_n_f32(v); }
  static SIG_ALWAYS_INLINE auto loadu(const float* p) noexcept -> V { return vld1q_f32(p); }
  static SIG_ALWAYS_INLINE auto store(float* p, V v) noexcept -> void { vst1q_f32(p, v); }
  static SIG_ALWAYS_INLINE auto fma(V a, V b, V c) noexcept -> V { return vfmaq_f32(c, a, b); }
  static SIG_ALWAYS_INLINE auto add_swapneg(V p, V q) noexcept -> V { return vaddq_f32(p, vreinterpretq_f32_u64(veorq_u64(vreinterpretq_u64_f32(vrev64q_f32(q)), vdupq_n_u64(0x8000000000000000ULL)))); }
};
struct neon64_xcorr_f64_ops
{
  using V = float64x2_t;
  static constexpr std::size_t W = 2;
  static SIG_ALWAYS_INLINE auto zero() noexcept -> V { return vdupq_n_f64(0.0); }
  static SIG_ALWAYS_INLINE auto set1(double v) noexcept -> V { return vdupq_n_f64(v); }
  static SIG_ALWAYS_INLINE auto loadu(const double* p) noexcept -> V { return vld1q_f64(p); }
  static SIG_ALWAYS_INLINE auto store(double* p, V v) noexcept -> void { vst1q_f64(p, v); }
  static SIG_ALWAYS_INLINE auto fma(V a, V b, V c) noexcept -> V { return vfmaq_f64(c, a, b); }
  static SIG_ALWAYS_INLINE auto add_swapneg(V p, V q) noexcept -> V { return vaddq_f64(p, vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vextq_f64(q, q, 1)), vcombine_u64(vdup_n_u64(0), vdup_n_u64(0x8000000000000000ULL))))); }
};

auto neon64_xcorr_direct_f32(
    const float* x,
    std::size_t nx,
    const float* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    float* out) noexcept -> void
{
  xcorr_direct_real<neon64_xcorr_f32_ops, 4>(x, nx, y, ny, lo, count, out);
}

auto neon64_xcorr_direct_cf32(
    const std::complex<float>* x,
    std::size_t nx,
    const std::complex<float>* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    std::complex<float>* out) noexcept -> void
{
  xcorr_direct_complex<neon64_xcorr_f32_ops, 4>(x, nx, y, ny, lo, count, out);
}

auto neon64_xcorr_direct_f64(
    const double* x,
    std::size_t nx,
    const double* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    double* out) noexcept -> void
{
  xcorr_direct_real<neon64_xcorr_f64_ops, 4>(x, nx, y, ny, lo, count, out);
}

auto neon64_fs_transpose_cf32(
    const std::complex<float>* src,
    std::size_t src_stride,
    std::complex<float>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void
{
  fs_transpose_simd<neon64_fft_ops>(src, src_stride, dst, dst_stride, rows, cols);
}

auto neon64_fs_twiddle_cf32(
    const std::complex<float>* in,
    std::complex<float>* out,
    const std::complex<float>* hi,
    const std::complex<float>* lo,
    std::size_t n,
    std::size_t low,
    bool inverse) noexcept -> void
{
  inverse ? fs_twiddle_simd<neon64_fft_ops, true>(in, out, hi, lo, n, low) : fs_twiddle_simd<neon64_fft_ops, false>(in, out, hi, lo, n, low);
}

auto neon64_fs_transpose_cf64(
    const std::complex<double>* src,
    std::size_t src_stride,
    std::complex<double>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void
{
  fs_transpose_simd<neon64_fft_ops_f64x2>(src, src_stride, dst, dst_stride, rows, cols);
}

auto neon64_fs_twiddle_cf64(
    const std::complex<double>* in,
    std::complex<double>* out,
    const std::complex<double>* hi,
    const std::complex<double>* lo,
    std::size_t n,
    std::size_t low,
    bool inverse) noexcept -> void
{
  inverse ? fs_twiddle_simd<neon64_fft_ops_f64x2, true>(in, out, hi, lo, n, low) : fs_twiddle_simd<neon64_fft_ops_f64x2, false>(in, out, hi, lo, n, low);
}

// The real FFT's twist (rfft_kernels.hpp) in float with real and imaginary
// parts in separate registers: vld2q / vst2q take four bins at a time
// already split, where the interleaved FFT operations need a swap per
// product. The header loop it replaced auto-vectorized this way under GCC on
// a Cortex-A53, and the interleaved kernel ran up to 19% slower than it
// forward (512 points: 3.95 us against 3.32); this one is level with it
// forward and 1.1-1.3x as fast inverse, where that loop stayed scalar.
template <bool Inv>
auto neon64_rfft_twist_planar_f32(
    const std::complex<float>* in,
    const std::complex<float>* tw,
    std::complex<float>* out,
    std::size_t m,
    std::size_t k_end) noexcept -> void
{
  const auto rev = [](float32x4_t x) noexcept {
    const float32x4_t r = vrev64q_f32(x);
    return vextq_f32(r, r, 2);
  };
  const float h = Inv ? 1.0F : 0.5F;
  std::size_t k = 1;
  for (; k + 4 <= k_end && 2 * (k + 3) < m; k += 4)
  {
    const std::size_t j = m - k - 3;
    const float32x4x2_t a = vld2q_f32(reinterpret_cast<const float*>(in + k));
    const float32x4x2_t b = vld2q_f32(reinterpret_cast<const float*>(in + j));
    const float32x4x2_t w = vld2q_f32(reinterpret_cast<const float*>(tw + k));
    const float32x4_t br = rev(b.val[0]);
    const float32x4_t bi = vnegq_f32(rev(b.val[1]));
    const float32x4_t er = vaddq_f32(a.val[0], br);
    const float32x4_t ei = vaddq_f32(a.val[1], bi);
    const float32x4_t dr = vsubq_f32(a.val[0], br);
    const float32x4_t di = vsubq_f32(a.val[1], bi);
    float32x4_t rr;
    float32x4_t ri;
    if constexpr (Inv)
    {
      // p = d conj(t); r = i p.
      const float32x4_t pr = vfmaq_f32(vmulq_f32(dr, w.val[0]), di, w.val[1]);
      const float32x4_t pi = vfmsq_f32(vmulq_f32(di, w.val[0]), dr, w.val[1]);
      rr = vnegq_f32(pi);
      ri = pr;
    }
    else
    {
      // p = d t; r = -i p.
      const float32x4_t pr = vfmsq_f32(vmulq_f32(dr, w.val[0]), di, w.val[1]);
      const float32x4_t pi = vfmaq_f32(vmulq_f32(di, w.val[0]), dr, w.val[1]);
      rr = pi;
      ri = vnegq_f32(pr);
    }
    float32x4x2_t lo;
    float32x4x2_t hi;
    lo.val[0] = vmulq_n_f32(vaddq_f32(er, rr), h);
    lo.val[1] = vmulq_n_f32(vaddq_f32(ei, ri), h);
    hi.val[0] = rev(vmulq_n_f32(vsubq_f32(er, rr), h));
    hi.val[1] = rev(vmulq_n_f32(vsubq_f32(ri, ei), h));
    vst2q_f32(reinterpret_cast<float*>(out + k), lo);
    vst2q_f32(reinterpret_cast<float*>(out + j), hi);
  }
  for (; k < k_end; ++k)
  {
    rfft_twist_one<Inv>(in, tw, out, m, k);
  }
}

auto neon64_rfft_twist_cf32(
    const std::complex<float>* in,
    const std::complex<float>* tw,
    std::complex<float>* out,
    std::size_t m,
    std::size_t k_end,
    bool inverse) noexcept -> void
{
  inverse ? neon64_rfft_twist_planar_f32<true>(in, tw, out, m, k_end) : neon64_rfft_twist_planar_f32<false>(in, tw, out, m, k_end);
}

auto neon64_rfft_twist_cf64(
    const std::complex<double>* in,
    const std::complex<double>* tw,
    std::complex<double>* out,
    std::size_t m,
    std::size_t k_end,
    bool inverse) noexcept -> void
{
  inverse ? rfft_twist_simd<neon64_fft_ops_f64x2, true>(in, tw, out, m, k_end) : rfft_twist_simd<neon64_fft_ops_f64x2, false>(in, tw, out, m, k_end);
}

auto neon64_xcorr_direct_cf64(
    const std::complex<double>* x,
    std::size_t nx,
    const std::complex<double>* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    std::complex<double>* out) noexcept -> void
{
  xcorr_direct_complex<neon64_xcorr_f64_ops, 4>(x, nx, y, ny, lo, count, out);
}

// Resampler outputs two at a time. The generic loop compiled to one output at
// a time, fmul then fadd into two accumulators, and a reduction through the
// stack: about 136 cycles a 16-tap output on the A53, where the loads alone
// need about 35. Two independent outputs give the in-order core something to
// issue while each FMA waits on the one before, and their reductions stay in
// registers. The banks are the duplicated ones ([h0, h0, h1, h1, ...]), so a
// complex window times real taps is a flat elementwise multiply-add whose
// even and odd lanes are the real and imaginary sums. With interpolation the
// taps are h + f * d, as in the generic kernel.
template <bool Interpolated>
SIG_ALWAYS_INLINE auto neon64_resamp_taps(const float* h, const float* d, float32x4_t f, std::size_t i) noexcept -> float32x4_t
{
  if constexpr (Interpolated)
  {
    return vfmaq_f32(vld1q_f32(h + i), vld1q_f32(d + i), f);
  }
  else
  {
    (void)d;
    (void)f;
    return vld1q_f32(h + i);
  }
}

template <bool Interpolated>
SIG_ALWAYS_INLINE auto neon64_resamp_taps2(const float* h, const float* d, float32x2_t f, std::size_t i) noexcept -> float32x2_t
{
  if constexpr (Interpolated)
  {
    return vfma_f32(vld1_f32(h + i), vld1_f32(d + i), f);
  }
  else
  {
    (void)d;
    (void)f;
    return vld1_f32(h + i);
  }
}

// One complex output from its lane accumulators: the even lanes are real, the
// odd ones imaginary.
SIG_ALWAYS_INLINE auto neon64_resamp_reduce(float32x4_t a0, float32x4_t a1, float32x2_t t) noexcept -> float32x2_t
{
  const float32x4_t a = vaddq_f32(a0, a1);
  return vadd_f32(vadd_f32(vget_low_f32(a), vget_high_f32(a)), t);
}

template <bool Interpolated>
auto neon64_resamp_arb_block_impl(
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
  const std::size_t n8 = n2 - (n2 % 8);
  const std::size_t n4 = n2 - (n2 % 4);
  float* const of = reinterpret_cast<float*>(out);
  const auto window = [&](std::size_t j) noexcept { return reinterpret_cast<const float*>(in + pos[j]); };
  const auto bank = [&](const float* b, std::size_t j) noexcept { return b + static_cast<std::size_t>(arm[j]) * n2; };
  const auto blend = [&](std::size_t j) noexcept { return Interpolated ? frac[j] : 0.0f; };

  std::size_t j = 0;
  for (; j + 2 <= count; j += 2)
  {
    const float* wa = window(j);
    const float* wb = window(j + 1);
    const float* ha = bank(bank_dup, j);
    const float* hb = bank(bank_dup, j + 1);
    const float* da = Interpolated ? bank(diff_dup, j) : nullptr;
    const float* db = Interpolated ? bank(diff_dup, j + 1) : nullptr;
    const float32x4_t fa = vdupq_n_f32(blend(j));
    const float32x4_t fb = vdupq_n_f32(blend(j + 1));
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = a0;
    float32x4_t b0 = a0;
    float32x4_t b1 = a0;
    std::size_t i = 0;
    for (; i < n8; i += 8)
    {
      a0 = vfmaq_f32(a0, vld1q_f32(wa + i), neon64_resamp_taps<Interpolated>(ha, da, fa, i));
      b0 = vfmaq_f32(b0, vld1q_f32(wb + i), neon64_resamp_taps<Interpolated>(hb, db, fb, i));
      a1 = vfmaq_f32(a1, vld1q_f32(wa + i + 4), neon64_resamp_taps<Interpolated>(ha, da, fa, i + 4));
      b1 = vfmaq_f32(b1, vld1q_f32(wb + i + 4), neon64_resamp_taps<Interpolated>(hb, db, fb, i + 4));
    }
    if (i < n4)
    {
      a0 = vfmaq_f32(a0, vld1q_f32(wa + i), neon64_resamp_taps<Interpolated>(ha, da, fa, i));
      b0 = vfmaq_f32(b0, vld1q_f32(wb + i), neon64_resamp_taps<Interpolated>(hb, db, fb, i));
      i += 4;
    }
    float32x2_t ta = vdup_n_f32(0.0f);
    float32x2_t tb = ta;
    if (i < n2)
    {
      ta = vmul_f32(vld1_f32(wa + i), neon64_resamp_taps2<Interpolated>(ha, da, vget_low_f32(fa), i));
      tb = vmul_f32(vld1_f32(wb + i), neon64_resamp_taps2<Interpolated>(hb, db, vget_low_f32(fb), i));
    }
    vst1_f32(of + 2 * j, neon64_resamp_reduce(a0, a1, ta));
    vst1_f32(of + 2 * j + 2, neon64_resamp_reduce(b0, b1, tb));
  }
  if (j < count)
  {
    const float* wa = window(j);
    const float* ha = bank(bank_dup, j);
    const float* da = Interpolated ? bank(diff_dup, j) : nullptr;
    const float32x4_t fa = vdupq_n_f32(blend(j));
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = a0;
    std::size_t i = 0;
    for (; i < n8; i += 8)
    {
      a0 = vfmaq_f32(a0, vld1q_f32(wa + i), neon64_resamp_taps<Interpolated>(ha, da, fa, i));
      a1 = vfmaq_f32(a1, vld1q_f32(wa + i + 4), neon64_resamp_taps<Interpolated>(ha, da, fa, i + 4));
    }
    if (i < n4)
    {
      a0 = vfmaq_f32(a0, vld1q_f32(wa + i), neon64_resamp_taps<Interpolated>(ha, da, fa, i));
      i += 4;
    }
    float32x2_t ta = vdup_n_f32(0.0f);
    if (i < n2)
    {
      ta = vmul_f32(vld1_f32(wa + i), neon64_resamp_taps2<Interpolated>(ha, da, vget_low_f32(fa), i));
    }
    vst1_f32(of + 2 * j, neon64_resamp_reduce(a0, a1, ta));
  }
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
  if (interpolated)
  {
    neon64_resamp_arb_block_impl<true>(in, bank_rev, diff_rev, pos, arm, frac, count, taps, out);
  }
  else
  {
    neon64_resamp_arb_block_impl<false>(in, bank_rev, diff_rev, pos, arm, frac, count, taps, out);
  }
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

// FM modulator, four samples a pass, bit-identical to fm_modulate_generic:
// the same float multiply for each phase step, the same round-half-away (one
// float add of +-0.5) and truncation through int64 (exact via double, which
// holds every float), a four-lane prefix sum of the steps, and sincos_turns32's
// polynomial with its multiplies and adds unfused and in its order. GCC
// vectorized the polynomial of the generic loop but left the int64 rounding and
// the phase accumulation scalar, which on the A53 cost more than the polynomial.
auto neon64_fm_modulate_cf32(const float* in, float scale, uint32_t& phase_inout, std::complex<float>* out, std::size_t n) noexcept -> void
{
  constexpr float RAD_PER_LSB = static_cast<float>(TWO_PI<double> / 4294967296.0);
  const float32x4_t half = vdupq_n_f32(0.5f);
  const float32x4_t neg_half = vdupq_n_f32(-0.5f);
  const float32x4_t one = vdupq_n_f32(1.0f);
  const uint32x4_t zero_u = vdupq_n_u32(0U);
  float* f = reinterpret_cast<float*>(out);
  uint32_t p = phase_inout;

  // turns32_from_float(in[j] * scale) for four samples.
  const auto steps = [&](const float* src) noexcept -> uint32x4_t
  {
    const float32x4_t lsbs = vmulq_n_f32(vld1q_f32(src), scale);
    const float32x4_t rounded = vaddq_f32(lsbs, vbslq_f32(vcgeq_f32(lsbs, vdupq_n_f32(0.0f)), half, neg_half));
    const int64x2_t lo = vcvtq_s64_f64(vcvt_f64_f32(vget_low_f32(rounded)));
    const int64x2_t hi = vcvtq_s64_f64(vcvt_high_f64_f32(rounded));
    return vreinterpretq_u32_s32(vcombine_s32(vmovn_s64(lo), vmovn_s64(hi)));
  };
  // Inclusive prefix sum of four steps.
  const auto prefix = [&](uint32x4_t step) noexcept -> uint32x4_t
  {
    const uint32x4_t ph = vaddq_u32(step, vextq_u32(zero_u, step, 3));
    return vaddq_u32(ph, vextq_u32(zero_u, ph, 2));
  };
  // sincos_turns32, lane by lane, as cos/sin pairs.
  const auto sincos = [&](uint32x4_t ph) noexcept -> float32x4x2_t
  {
    const uint32x4_t quad = vshrq_n_u32(vaddq_u32(ph, vdupq_n_u32(1U << 29)), 30);
    const int32x4_t rem = vreinterpretq_s32_u32(vsubq_u32(ph, vshlq_n_u32(quad, 30)));
    const float32x4_t r = vmulq_n_f32(vcvtq_f32_s32(rem), RAD_PER_LSB);
    const float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t ts = vmulq_n_f32(r2, 0.00000275573192239859f);
    ts = vaddq_f32(vdupq_n_f32(-0.00019841270113829523f), ts);
    ts = vmulq_f32(r2, ts);
    ts = vaddq_f32(vdupq_n_f32(0.00833333376795053482f), ts);
    ts = vmulq_f32(r2, ts);
    ts = vaddq_f32(vdupq_n_f32(-0.16666667163372039795f), ts);
    const float32x4_t sv = vaddq_f32(r, vmulq_f32(vmulq_f32(r, r2), ts));
    float32x4_t tc = vmulq_n_f32(r2, 0.00002480158728947673f);
    tc = vaddq_f32(vdupq_n_f32(-0.00138888892251998186f), tc);
    tc = vmulq_f32(r2, tc);
    tc = vaddq_f32(vdupq_n_f32(0.04166666790843010000f), tc);
    tc = vmulq_f32(r2, tc);
    tc = vaddq_f32(vdupq_n_f32(-0.5f), tc);
    const float32x4_t cv = vaddq_f32(one, vmulq_f32(r2, tc));

    const float32x4_t odd = vcvtq_f32_s32(vreinterpretq_s32_u32(vandq_u32(quad, vdupq_n_u32(1U))));
    const float32x4_t sin_sign = vsubq_f32(one, vcvtq_f32_s32(vreinterpretq_s32_u32(vandq_u32(quad, vdupq_n_u32(2U)))));
    const float32x4_t cos_sign =
        vsubq_f32(one, vcvtq_f32_s32(vreinterpretq_s32_u32(vandq_u32(vaddq_u32(quad, vdupq_n_u32(1U)), vdupq_n_u32(2U)))));
    const float32x4_t even = vsubq_f32(one, odd);
    float32x4x2_t cs;
    cs.val[0] = vmulq_f32(vaddq_f32(vmulq_f32(cv, even), vmulq_f32(sv, odd)), cos_sign);
    cs.val[1] = vmulq_f32(vaddq_f32(vmulq_f32(sv, even), vmulq_f32(cv, odd)), sin_sign);
    return cs;
  };

  // Eight samples a pass: two independent polynomial chains, which the
  // in-order core interleaves. With one, it waits out every multiply's and
  // add's latency in turn (fusing them saved under 2%: an fmla's latency is
  // about that of the pair).
  uint32x4_t carry = vdupq_n_u32(p);
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8)
  {
    const uint32x4_t ph0 = vaddq_u32(prefix(steps(in + i)), carry);
    const uint32x4_t ph1 = vaddq_u32(prefix(steps(in + i + 4)), vdupq_laneq_u32(ph0, 3));
    carry = vdupq_laneq_u32(ph1, 3);
    vst2q_f32(f + 2 * i, sincos(ph0));
    vst2q_f32(f + 2 * i + 8, sincos(ph1));
  }
  for (; i + 4 <= n; i += 4)
  {
    const uint32x4_t ph = vaddq_u32(prefix(steps(in + i)), carry);
    carry = vdupq_laneq_u32(ph, 3);
    vst2q_f32(f + 2 * i, sincos(ph));
  }
  p = vgetq_lane_u32(carry, 0);
  for (; i < n; ++i)
  {
    p += turns32_from_float(in[i] * scale);
    const auto sc = sincos_turns32(p);
    f[2 * i] = sc.cos;
    f[2 * i + 1] = sc.sin;
  }
  phase_inout = p;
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

// The fixed-point batch SISO with its state metrics in registers.
//
// turbo_lte_siso_batch_i16_generic computes the same thing through small
// arrays; GCC vectorizes the lane loops but leaves every intermediate (branch
// metrics, both metric sets, the per-state candidates) going through memory,
// about 720 instructions a trellis step on the Cortex-A53 where the arithmetic
// is about 200. Sixteen int16 lanes are two NEON registers, so the eight
// states of one half (eight frames) are eight registers, and the two halves of
// a step are independent and run one after the other. Every operation is the
// generic kernel's own -- wrapping int16 add, subtract, max and arithmetic
// shift -- and the two clamps are rewritten in int16 with the same results
// (see the backward step), so the output is bit-identical to every other ISA.
//
// The alpha trace is the one large working set: K x 256 bytes, 1.5 MB at
// K = 6144, three times the A53's L2. The backward sweep reads it in
// descending order and the in-order core stalls on every miss, so both
// sweeps prefetch it a few steps ahead.
namespace neon64_turbo_i16
{

using v_t = int16x8_t;
constexpr std::size_t B = TURBO_BATCH_I16; // 16 lanes: two halves of 8
constexpr std::size_t SB = TURBO_STATES * B;
// Prefetch distances, measured on the A53 at K = 6144: 6 steps of alpha trace
// (1.5 KB) beat 16 and 32. The inputs are 32 bytes a step per array, so a line
// lasts two steps and they run further ahead.
constexpr std::size_t AHEAD = 6;
constexpr std::size_t IN_AHEAD = 4 * AHEAD;

struct metrics_t
{
  v_t m[2][TURBO_STATES]; // [half][state]
};

SIG_ALWAYS_INLINE auto load(metrics_t& out, const int16_t* src) noexcept -> void
{
  for (std::size_t h = 0; h < 2; ++h)
  {
    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      out.m[h][s] = vld1q_s16(src + s * B + 8 * h);
    }
  }
}

SIG_ALWAYS_INLINE auto store(int16_t* dst, const metrics_t& in) noexcept -> void
{
  for (std::size_t h = 0; h < 2; ++h)
  {
    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      vst1q_s16(dst + s * B + 8 * h, in.m[h][s]);
    }
  }
}

SIG_ALWAYS_INLINE auto initial(metrics_t& out) noexcept -> void
{
  for (std::size_t h = 0; h < 2; ++h)
  {
    out.m[h][0] = vdupq_n_s16(0);
    for (std::size_t s = 1; s < TURBO_STATES; ++s)
    {
      out.m[h][s] = vdupq_n_s16(TURBO_I16_NEG_INF);
    }
  }
}

// Subtract state 0 from every state, as turbo_batch_i16_normalize does.
SIG_ALWAYS_INLINE auto normalize(v_t (&m)[TURBO_STATES]) noexcept -> void
{
  const v_t base = m[0];
  for (std::size_t s = 0; s < TURBO_STATES; ++s)
  {
    m[s] = vsubq_s16(m[s], base);
  }
}

// One backward step of beta alone, for one half: the tail steps' form.
SIG_ALWAYS_INLINE auto beta_step(v_t (&beta)[TURBO_STATES], v_t hs, v_t hp) noexcept -> void
{
  const v_t gp = vaddq_s16(hs, hp);
  const v_t gm = vsubq_s16(hs, hp);
  v_t nb[TURBO_STATES];
  for (std::size_t s = 0; s < TURBO_STATES; ++s)
  {
    const v_t g = TURBO_BWD_PAR[s] < 0.0f ? gm : gp;
    nb[s] = vmaxq_s16(vaddq_s16(beta[TURBO_NXT0[s]], g), vsubq_s16(beta[TURBO_NXT1[s]], g));
  }
  normalize(nb);
  for (std::size_t s = 0; s < TURBO_STATES; ++s)
  {
    beta[s] = nb[s];
  }
}

SIG_ALWAYS_INLINE auto prefetch_read(const int16_t* p) noexcept -> void
{
  for (std::size_t line = 0; line < SB * sizeof(int16_t); line += 64)
  {
    __builtin_prefetch(reinterpret_cast<const char*>(p) + line, 0, 3);
  }
}

SIG_ALWAYS_INLINE auto prefetch_write(int16_t* p) noexcept -> void
{
  for (std::size_t line = 0; line < SB * sizeof(int16_t); line += 64)
  {
    __builtin_prefetch(reinterpret_cast<char*>(p) + line, 1, 3);
  }
}

inline auto siso(
    const int16_t* __restrict sys,
    const int16_t* __restrict apriori,
    const int16_t* __restrict par,
    const int16_t* __restrict tail6,
    std::size_t k,
    int16_t* __restrict alpha_scratch,
    int16_t* __restrict ext_out,
    int16_t* __restrict app_out,
    const turbo_window_bounds_t* bounds) noexcept -> void
{
  metrics_t a;
  if (bounds != nullptr && bounds->alpha_init != nullptr)
  {
    load(a, bounds->alpha_init);
  }
  else
  {
    initial(a);
  }
  store(alpha_scratch, a);

  for (std::size_t i = 0; i < k; ++i)
  {
    prefetch_write(alpha_scratch + (i + 1 + AHEAD) * SB);
    if ((i & 1) == 0)
    {
      __builtin_prefetch(sys + (i + IN_AHEAD) * B, 0, 3);
      __builtin_prefetch(apriori + (i + IN_AHEAD) * B, 0, 3);
      __builtin_prefetch(par + (i + IN_AHEAD) * B, 0, 3);
    }
    for (std::size_t h = 0; h < 2; ++h)
    {
      const std::size_t o = i * B + 8 * h;
      const v_t hs = vshrq_n_s16(vaddq_s16(vld1q_s16(sys + o), vld1q_s16(apriori + o)), 1);
      const v_t hp = vshrq_n_s16(vld1q_s16(par + o), 1);
      const v_t gp = vaddq_s16(hs, hp);
      const v_t gm = vsubq_s16(hs, hp);
      v_t na[TURBO_STATES];
      for (std::size_t s = 0; s < TURBO_STATES; ++s)
      {
        const v_t g = TURBO_FWD_PAR[s] < 0.0f ? gm : gp;
        na[s] = vmaxq_s16(vaddq_s16(a.m[h][TURBO_PRE0[s]], g), vsubq_s16(a.m[h][TURBO_PRE1[s]], g));
      }
      normalize(na);
      for (std::size_t s = 0; s < TURBO_STATES; ++s)
      {
        a.m[h][s] = na[s];
        vst1q_s16(alpha_scratch + (i + 1) * SB + s * B + 8 * h, na[s]);
      }
    }
  }

  metrics_t b;
  const bool windowed = bounds != nullptr && bounds->beta_init != nullptr;
  if (windowed)
  {
    load(b, bounds->beta_init);
  }
  else
  {
    initial(b);
    for (std::size_t t = 3; t-- > 0;)
    {
      for (std::size_t h = 0; h < 2; ++h)
      {
        const v_t hs = vshrq_n_s16(vld1q_s16(tail6 + 2 * t * B + 8 * h), 1);
        const v_t hp = vshrq_n_s16(vld1q_s16(tail6 + (2 * t + 1) * B + 8 * h), 1);
        beta_step(b.m[h], hs, hp);
      }
    }
  }

  const v_t clip_hi = vdupq_n_s16(TURBO_I16_CLIP_Q);
  const v_t clip_lo = vdupq_n_s16(static_cast<int16_t>(-TURBO_I16_CLIP_Q));
  const v_t pre_hi = vdupq_n_s16(1024);
  const v_t pre_lo = vdupq_n_s16(-1024);
  const v_t app_lo = vdupq_n_s16(-32767);

  for (std::size_t ii = k; ii-- > 0;)
  {
    const int16_t* cur_a = alpha_scratch + ii * SB;
    if (ii >= AHEAD)
    {
      prefetch_read(cur_a - AHEAD * SB);
    }
    if ((ii & 1) == 0 && ii >= IN_AHEAD)
    {
      __builtin_prefetch(sys + (ii - IN_AHEAD) * B, 0, 3);
      __builtin_prefetch(apriori + (ii - IN_AHEAD) * B, 0, 3);
      __builtin_prefetch(par + (ii - IN_AHEAD) * B, 0, 3);
    }
    for (std::size_t h = 0; h < 2; ++h)
    {
      const std::size_t o = ii * B + 8 * h;
      const v_t l_in = vaddq_s16(vld1q_s16(sys + o), vld1q_s16(apriori + o));
      const v_t hs = vshrq_n_s16(l_in, 1);
      const v_t hp = vshrq_n_s16(vld1q_s16(par + o), 1);
      const v_t gp = vaddq_s16(hs, hp);
      const v_t gm = vsubq_s16(hs, hp);

      // A running max over the states. A three-deep tree measured slower on
      // the A53 (it holds sixteen candidates live and spills).
      v_t m0 = vdupq_n_s16(0);
      v_t m1 = m0;
      v_t nb[TURBO_STATES];
      for (std::size_t s = 0; s < TURBO_STATES; ++s)
      {
        const v_t g = TURBO_BWD_PAR[s] < 0.0f ? gm : gp;
        const v_t c0 = vaddq_s16(b.m[h][TURBO_NXT0[s]], g);
        const v_t c1 = vsubq_s16(b.m[h][TURBO_NXT1[s]], g);
        const v_t as = vld1q_s16(cur_a + s * B + 8 * h);
        const v_t t0 = vaddq_s16(as, c0);
        const v_t t1 = vaddq_s16(as, c1);
        m0 = s == 0 ? t0 : vmaxq_s16(m0, t0);
        m1 = s == 0 ? t1 : vmaxq_s16(m1, t1);
        nb[s] = vmaxq_s16(c0, c1);
      }

      // app = clamp(m0 - m1, -32767, 32767) in int32: a saturating int16
      // subtract gives the same except at -32768, which the max lifts.
      const v_t app = vmaxq_s16(vqsubq_s16(m0, m1), app_lo);
      vst1q_s16(app_out + o, app);
      // ext = clamp(((m0 - m1 - l_in) * 3) >> 2, -768, 768) in int32. The
      // result hits +768 exactly from 1024 up and -768 from -1023 down, so
      // clamping the difference to +-1024 first changes nothing, and keeps
      // 3 * t inside int16. Where m0 - m1 saturated, the difference is far
      // outside +-1024 either way.
      const v_t t = vminq_s16(vmaxq_s16(vqsubq_s16(vqsubq_s16(m0, m1), l_in), pre_lo), pre_hi);
      const v_t e = vshrq_n_s16(vaddq_s16(t, vshlq_n_s16(t, 1)), 2);
      vst1q_s16(ext_out + o, vminq_s16(vmaxq_s16(e, clip_lo), clip_hi));

      normalize(nb);
      for (std::size_t s = 0; s < TURBO_STATES; ++s)
      {
        b.m[h][s] = nb[s];
      }
    }
  }

  if (bounds != nullptr && bounds->beta_out != nullptr)
  {
    store(bounds->beta_out, b);
  }
}

} // namespace neon64_turbo_i16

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
  if (batch == TURBO_BATCH_I16)
  {
    neon64_turbo_i16::siso(sys, apriori, par, tail6, k, alpha_scratch, ext_out, app_out, bounds);
  }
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
    .xcorr_block_lags = {xcorr_block_lags<neon64_xcorr_f32_ops, 4, false>(), xcorr_block_lags<neon64_xcorr_f32_ops, 4, true>(),
                         xcorr_block_lags<neon64_xcorr_f64_ops, 4, false>(), xcorr_block_lags<neon64_xcorr_f64_ops, 4, true>()},
    .xcorr_direct_f32 = neon64_xcorr_direct_f32,
    .xcorr_direct_cf32 = neon64_xcorr_direct_cf32,
    .xcorr_direct_f64 = neon64_xcorr_direct_f64,
    .xcorr_direct_cf64 = neon64_xcorr_direct_cf64,
    .rfft_twist_cf32 = neon64_rfft_twist_cf32,
    .rfft_twist_cf64 = neon64_rfft_twist_cf64,
    .fs_transpose_cf32 = neon64_fs_transpose_cf32,
    .fs_transpose_cf64 = neon64_fs_transpose_cf64,
    .fs_twiddle_cf32 = neon64_fs_twiddle_cf32,
    .fs_twiddle_cf64 = neon64_fs_twiddle_cf64,
    .fft_colpass_cf32 = fft_colpass_simd<neon_lanes_f32>::run,
    .fft_colpass_cf64 = fft_colpass_simd<neon_lanes_f64>::run,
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
