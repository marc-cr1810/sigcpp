// SPDX-License-Identifier: MIT
#pragma once

// Complex operations for the straight-line short-transform kernels of
// sig/fft/fft_small.hpp on each SIMD target: `*_small_ops` with one complex
// value in the low 64 bits of a 128-bit register (x86) or in a 64-bit one
// (NEON), and `*_pair_ops` with two in a 128-bit register.
//
// Scalar code, where a complex value is two floats, measured 1.5-2x slower:
// every addition, subtraction and real scaling is one instruction here and
// two there. Keeping the values as std::complex<float> was slower still,
// 2-10x: GCC moves arrays of them through the stack, and its 64-bit reloads
// of two 32-bit stores miss store forwarding.

#include "sig/fft/fft_small.hpp"

#include <complex>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

namespace sig::simd::detail
{

namespace
{

#if defined(__aarch64__) || defined(_M_ARM64)

struct neon_small_ops
{
  using T = float;
  using c = float32x2_t;

  SIG_ALWAYS_INLINE static auto load(const std::complex<float>* p) noexcept -> c
  {
    return vld1_f32(reinterpret_cast<const float*>(p));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<float>* p, c v) noexcept -> void
  {
    vst1_f32(reinterpret_cast<float*>(p), v);
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return vadd_f32(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return vsub_f32(a, b);
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return vneg_f32(a);
  }
  SIG_ALWAYS_INLINE static auto scale(c a, float s) noexcept -> c
  {
    return vmul_n_f32(a, s);
  }
  SIG_ALWAYS_INLINE static auto mul_add(c a, float s, c acc) noexcept -> c
  {
    return vfma_n_f32(acc, a, s);
  }
  // -i a = (a.i, -a.r)
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    const float32x2_t sign = {1.0F, -1.0F};
    return vmul_f32(vrev64_f32(a), sign);
  }
  // a (wr + i wi) = a wr + (a.i, a.r) (-wi, wi)
  SIG_ALWAYS_INLINE static auto mul(c a, float wr, float wi) noexcept -> c
  {
    const float32x2_t w = {-wi, wi};
    return vfma_f32(vmul_n_f32(a, wr), vrev64_f32(a), w);
  }
};

struct neon_pair_ops
{
  using T = float;
  using c = float32x4_t;

  SIG_ALWAYS_INLINE static auto load(const std::complex<float>* p) noexcept -> c
  {
    return vld1q_f32(reinterpret_cast<const float*>(p));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<float>* p, c v) noexcept -> void
  {
    vst1q_f32(reinterpret_cast<float*>(p), v);
  }
  SIG_ALWAYS_INLINE static auto store_lo(std::complex<float>* p, c v) noexcept -> void
  {
    vst1_f32(reinterpret_cast<float*>(p), vget_low_f32(v));
  }
  SIG_ALWAYS_INLINE static auto store_hi(std::complex<float>* p, c v) noexcept -> void
  {
    vst1_f32(reinterpret_cast<float*>(p), vget_high_f32(v));
  }
  SIG_ALWAYS_INLINE static auto lo_lo(c a, c b) noexcept -> c
  {
    return vcombine_f32(vget_low_f32(a), vget_low_f32(b));
  }
  SIG_ALWAYS_INLINE static auto hi_hi(c a, c b) noexcept -> c
  {
    return vcombine_f32(vget_high_f32(a), vget_high_f32(b));
  }
  SIG_ALWAYS_INLINE static auto swap_halves(c a) noexcept -> c
  {
    return vextq_f32(a, a, 2);
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return vaddq_f32(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return vsubq_f32(a, b);
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return vnegq_f32(a);
  }
  SIG_ALWAYS_INLINE static auto scale(c a, float s) noexcept -> c
  {
    return vmulq_n_f32(a, s);
  }
  SIG_ALWAYS_INLINE static auto mul_add(c a, float s, c acc) noexcept -> c
  {
    return vfmaq_n_f32(acc, a, s);
  }
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    const float32x4_t sign = {1.0F, -1.0F, 1.0F, -1.0F};
    return vmulq_f32(vrev64q_f32(a), sign);
  }
  SIG_ALWAYS_INLINE static auto mul2(c a, float w0r, float w0i, float w1r, float w1i) noexcept -> c
  {
    const float32x4_t wr = {w0r, w0r, w1r, w1r};
    const float32x4_t wi = {-w0i, w0i, -w1i, w1i};
    return vfmaq_f32(vmulq_f32(a, wr), vrev64q_f32(a), wi);
  }
  SIG_ALWAYS_INLINE static auto mul(c a, float wr, float wi) noexcept -> c
  {
    return mul2(a, wr, wi, wr, wi);
  }
};

#else

// `Fma`: the target has FMA (AVX2 and AVX-512); SSE4.1 multiplies and adds.
template <bool Fma>
struct x86_small_ops
{
  using T = float;
  using c = __m128;

  SIG_ALWAYS_INLINE static auto load(const std::complex<float>* p) noexcept -> c
  {
    return _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(p)));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<float>* p, c v) noexcept -> void
  {
    _mm_store_sd(reinterpret_cast<double*>(p), _mm_castps_pd(v));
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return _mm_add_ps(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return _mm_sub_ps(a, b);
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return _mm_xor_ps(a, _mm_set1_ps(-0.0F));
  }
  SIG_ALWAYS_INLINE static auto scale(c a, float s) noexcept -> c
  {
    return _mm_mul_ps(a, _mm_set1_ps(s));
  }
  SIG_ALWAYS_INLINE static auto mul_add(c a, float s, c acc) noexcept -> c
  {
    if constexpr (Fma)
    {
      return _mm_fmadd_ps(a, _mm_set1_ps(s), acc);
    }
    else
    {
      return _mm_add_ps(acc, _mm_mul_ps(a, _mm_set1_ps(s)));
    }
  }
  // -i a = (a.i, -a.r)
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    return _mm_xor_ps(_mm_shuffle_ps(a, a, _MM_SHUFFLE(2, 3, 0, 1)), _mm_setr_ps(0.0F, -0.0F, 0.0F, -0.0F));
  }
  // a (wr + i wi) = (a.r wr - a.i wi, a.i wr + a.r wi)
  SIG_ALWAYS_INLINE static auto mul(c a, float wr, float wi) noexcept -> c
  {
    const c swapped_wi = _mm_mul_ps(_mm_shuffle_ps(a, a, _MM_SHUFFLE(2, 3, 0, 1)), _mm_set1_ps(wi));
    if constexpr (Fma)
    {
      return _mm_fmaddsub_ps(a, _mm_set1_ps(wr), swapped_wi);
    }
    else
    {
      return _mm_addsub_ps(_mm_mul_ps(a, _mm_set1_ps(wr)), swapped_wi);
    }
  }
};

// The same arithmetic on both halves of the register.
template <bool Fma>
struct x86_pair_ops : x86_small_ops<Fma>
{
  using c = __m128;

  SIG_ALWAYS_INLINE static auto load(const std::complex<float>* p) noexcept -> c
  {
    return _mm_loadu_ps(reinterpret_cast<const float*>(p));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<float>* p, c v) noexcept -> void
  {
    _mm_storeu_ps(reinterpret_cast<float*>(p), v);
  }
  SIG_ALWAYS_INLINE static auto store_lo(std::complex<float>* p, c v) noexcept -> void
  {
    _mm_store_sd(reinterpret_cast<double*>(p), _mm_castps_pd(v));
  }
  SIG_ALWAYS_INLINE static auto store_hi(std::complex<float>* p, c v) noexcept -> void
  {
    _mm_storeh_pd(reinterpret_cast<double*>(p), _mm_castps_pd(v));
  }
  SIG_ALWAYS_INLINE static auto lo_lo(c a, c b) noexcept -> c
  {
    return _mm_movelh_ps(a, b);
  }
  SIG_ALWAYS_INLINE static auto hi_hi(c a, c b) noexcept -> c
  {
    return _mm_movehl_ps(b, a);
  }
  SIG_ALWAYS_INLINE static auto swap_halves(c a) noexcept -> c
  {
    return _mm_shuffle_ps(a, a, _MM_SHUFFLE(1, 0, 3, 2));
  }
  // Lane 0 by w0r + i w0i, lane 1 by w1r + i w1i.
  SIG_ALWAYS_INLINE static auto mul2(c a, float w0r, float w0i, float w1r, float w1i) noexcept -> c
  {
    const c swapped_wi = _mm_mul_ps(_mm_shuffle_ps(a, a, _MM_SHUFFLE(2, 3, 0, 1)), _mm_setr_ps(w0i, w0i, w1i, w1i));
    const c wr = _mm_setr_ps(w0r, w0r, w1r, w1r);
    if constexpr (Fma)
    {
      return _mm_fmaddsub_ps(a, wr, swapped_wi);
    }
    else
    {
      return _mm_addsub_ps(_mm_mul_ps(a, wr), swapped_wi);
    }
  }
};

#endif

} // namespace

} // namespace sig::simd::detail
