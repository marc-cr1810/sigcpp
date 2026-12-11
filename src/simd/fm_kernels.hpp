// SPDX-License-Identifier: MIT
#pragma once

#include "sig/core/config.hpp"
#include "sig/core/math.hpp"
#include "simd/madd.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>

namespace sig::simd::detail
{

// Internal linkage: every per-ISA target compiles this with its own
// instruction set (tools/check_target_symbols.sh).
namespace
{

// FM discriminator: out[k] = gain * arg(in[k] * conj(in[k - 1])), with
// in[-1] = `prev`.
//
// Written once here and compiled in every target's translation unit, like the
// resampler block, so each ISA gets its own vectorization of the same
// arithmetic. That works because nothing carries from one output to the next:
// the previous sample is an input, not state, and every step of the atan2 is a
// select rather than a branch.
//
// Its multiply-adds are madd's: fused where the target has FMA, which the
// result is free to use since it is promised to 2e-6 rad, not bit for bit.
//
// The atan2 is fast_atan2's -- octant folding onto [0, 1] and a degree-11
// minimax polynomial, under 2e-6 rad -- restated in a form the vectorizer can
// take whole: the zero case is folded into the divide (max(|x|, |y|) floored
// at the smallest normal, so 0/0 becomes 0/tiny = 0), and the quadrant fixes
// are arithmetic blends. It agrees with fast_atan2 to rounding and with
// std::atan2 to 2e-6 rad, signed zeros included, except that a zero product
// reads 0 whatever the signs of its zeros: it carries no phase, and a silent
// input should demodulate to silence, not to a full-scale pi.
SIG_ALWAYS_INLINE auto fm_angle(float re, float im) noexcept -> float
{
  const float ax = std::fabs(re);
  const float ay = std::fabs(im);
  const float mx = std::max(ax, ay);
  const float mn = std::min(ax, ay);
  const float z = mn / std::max(mx, 1.17549435e-38f);
  const float z2 = z * z;
  float p = -0.01172120f;
  p = madd(p, z2, 0.05265332f);
  p = madd(p, z2, -0.11643287f);
  p = madd(p, z2, 0.19354346f);
  p = madd(p, z2, -0.33262347f);
  p = madd(p, z2, 0.99997726f);
  const float a0 = p * z;
  // The quadrant fixes as arithmetic rather than selects: a conditional
  // subtraction is a speculated FP op, which GCC will not if-convert without
  // -fno-trapping-math, and that alone kept SSE4.1 and AVX2 scalar.
  const float steep = ay > ax ? 1.0f : 0.0f;
  const float left = re < 0.0f ? 1.0f : 0.0f;
  const float a1 = madd(steep, madd(-2.0f, a0, HALF_PI<float>), a0);
  const float a2 = madd(left, madd(-2.0f, a1, PI<float>), a1);
  return std::copysign(a2, im);
}

inline auto fm_discriminate_generic(
    const std::complex<float>* __restrict in,
    std::complex<float> prev,
    float gain,
    float* __restrict out,
    std::size_t n) noexcept -> void
{
  if (n == 0)
  {
    return;
  }
  {
    const float re = madd(in[0].real(), prev.real(), in[0].imag() * prev.imag());
    const float im = madd(in[0].imag(), prev.real(), -(in[0].real() * prev.imag()));
    out[0] = gain * fm_angle(re, im);
  }
  // Plain float indexing: the vectorizer handles the even/odd interleave of
  // the complex samples as a load-and-permute, which it does not reliably do
  // through std::complex accessors.
  const float* __restrict f = reinterpret_cast<const float*>(in);
  for (std::size_t k = 1; k < n; ++k)
  {
    const float cr = f[2 * k];
    const float ci = f[2 * k + 1];
    const float pr = f[2 * k - 2];
    const float pi = f[2 * k - 1];
    const float re = madd(cr, pr, ci * pi);
    const float im = madd(ci, pr, -(cr * pi));
    out[k] = gain * fm_angle(re, im);
  }
}

// FM modulation: phase += round(m * scale) per sample, out = exp(j * phase).
// The accumulation is a serial integer chain, cheap on its own; the sincos is
// the cost, and it is independent per sample. So each block is two passes --
// phases into a small array, then sincos_turns32 over it, which vectorizes --
// and the output is the same bits as calling the scalar steps in order.
inline auto fm_modulate_generic(const float* __restrict in, float scale, uint32_t& phase_inout,
                                std::complex<float>* __restrict out, std::size_t n) noexcept -> void
{
  constexpr std::size_t BLOCK = 256;
  alignas(64) uint32_t ph[BLOCK];
  uint32_t p = phase_inout;
  float* f = reinterpret_cast<float*>(out);
  for (std::size_t base = 0; base < n; base += BLOCK)
  {
    const std::size_t len = std::min(BLOCK, n - base);
    for (std::size_t k = 0; k < len; ++k)
    {
      p += turns32_from_float(in[base + k] * scale);
      ph[k] = p;
    }
    float* fb = f + 2 * base;
    for (std::size_t k = 0; k < len; ++k)
    {
      const auto sc = sincos_turns32(ph[k]);
      fb[2 * k] = sc.cos;
      fb[2 * k + 1] = sc.sin;
    }
  }
  phase_inout = p;
}

} // namespace

} // namespace sig::simd::detail
