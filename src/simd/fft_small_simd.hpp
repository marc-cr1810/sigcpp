// SPDX-License-Identifier: MIT
#pragma once

// Complex operations for the straight-line short-transform kernels of
// sig/fft/fft_small.hpp on each SIMD target: `*_small_ops` with one complex
// value in the low 64 bits of a 128-bit register (x86) or in a 64-bit one
// (NEON), and `*_pair_ops` with two in a 128-bit register. In double
// precision, `x86_small_ops_f64` holds one complex value in a 128-bit
// register and `avx2_pair_ops_f64` two in a 256-bit one.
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
  // a - rot(b) = (a.r - b.i, a.i + b.r) and a + rot(b) = (a.r + b.i, a.i - b.r):
  // a swap and one add (addsub, or a fused a * 1 -+ b, which rounds once like
  // the add), where rot then an add is a swap, a sign flip and an add.
  SIG_ALWAYS_INLINE static auto sub_rot(c a, c b) noexcept -> c
  {
    return _mm_addsub_ps(a, _mm_shuffle_ps(b, b, _MM_SHUFFLE(2, 3, 0, 1)));
  }
  SIG_ALWAYS_INLINE static auto add_rot(c a, c b) noexcept -> c
  {
    if constexpr (Fma)
    {
      return _mm_fmsubadd_ps(a, _mm_set1_ps(1.0F), _mm_shuffle_ps(b, b, _MM_SHUFFLE(2, 3, 0, 1)));
    }
    else
    {
      return _mm_add_ps(a, rot(b));
    }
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

// Double precision, one complex value per 128-bit register.
template <bool Fma>
struct x86_small_ops_f64
{
  using T = double;
  using c = __m128d;

  SIG_ALWAYS_INLINE static auto load(const std::complex<double>* p) noexcept -> c
  {
    return _mm_loadu_pd(reinterpret_cast<const double*>(p));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<double>* p, c v) noexcept -> void
  {
    _mm_storeu_pd(reinterpret_cast<double*>(p), v);
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return _mm_add_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return _mm_sub_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return _mm_xor_pd(a, _mm_set1_pd(-0.0));
  }
  SIG_ALWAYS_INLINE static auto scale(c a, double s) noexcept -> c
  {
    return _mm_mul_pd(a, _mm_set1_pd(s));
  }
  SIG_ALWAYS_INLINE static auto mul_add(c a, double s, c acc) noexcept -> c
  {
    if constexpr (Fma)
    {
      return _mm_fmadd_pd(a, _mm_set1_pd(s), acc);
    }
    else
    {
      return _mm_add_pd(acc, _mm_mul_pd(a, _mm_set1_pd(s)));
    }
  }
  // -i a = (a.i, -a.r)
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    return _mm_xor_pd(_mm_shuffle_pd(a, a, 1), _mm_setr_pd(0.0, -0.0));
  }
  // a - rot(b) and a + rot(b), as in x86_small_ops.
  SIG_ALWAYS_INLINE static auto sub_rot(c a, c b) noexcept -> c
  {
    return _mm_addsub_pd(a, _mm_shuffle_pd(b, b, 1));
  }
  SIG_ALWAYS_INLINE static auto add_rot(c a, c b) noexcept -> c
  {
    if constexpr (Fma)
    {
      return _mm_fmsubadd_pd(a, _mm_set1_pd(1.0), _mm_shuffle_pd(b, b, 1));
    }
    else
    {
      return _mm_add_pd(a, rot(b));
    }
  }
  SIG_ALWAYS_INLINE static auto mul(c a, double wr, double wi) noexcept -> c
  {
    const c swapped_wi = _mm_mul_pd(_mm_shuffle_pd(a, a, 1), _mm_set1_pd(wi));
    if constexpr (Fma)
    {
      return _mm_fmaddsub_pd(a, _mm_set1_pd(wr), swapped_wi);
    }
    else
    {
      return _mm_addsub_pd(_mm_mul_pd(a, _mm_set1_pd(wr)), swapped_wi);
    }
  }
};

#if defined(__AVX2__)

// Double precision, two complex values per 256-bit register: the pair
// operations of fft_small::paired.
struct avx2_pair_ops_f64
{
  using T = double;
  using c = __m256d;

  SIG_ALWAYS_INLINE static auto load(const std::complex<double>* p) noexcept -> c
  {
    return _mm256_loadu_pd(reinterpret_cast<const double*>(p));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<double>* p, c v) noexcept -> void
  {
    _mm256_storeu_pd(reinterpret_cast<double*>(p), v);
  }
  SIG_ALWAYS_INLINE static auto store_lo(std::complex<double>* p, c v) noexcept -> void
  {
    _mm_storeu_pd(reinterpret_cast<double*>(p), _mm256_castpd256_pd128(v));
  }
  SIG_ALWAYS_INLINE static auto store_hi(std::complex<double>* p, c v) noexcept -> void
  {
    _mm_storeu_pd(reinterpret_cast<double*>(p), _mm256_extractf128_pd(v, 1));
  }
  SIG_ALWAYS_INLINE static auto lo_lo(c a, c b) noexcept -> c
  {
    return _mm256_permute2f128_pd(a, b, 0x20);
  }
  SIG_ALWAYS_INLINE static auto hi_hi(c a, c b) noexcept -> c
  {
    return _mm256_permute2f128_pd(a, b, 0x31);
  }
  SIG_ALWAYS_INLINE static auto swap_halves(c a) noexcept -> c
  {
    return _mm256_permute2f128_pd(a, a, 0x01);
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return _mm256_add_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return _mm256_sub_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return _mm256_xor_pd(a, _mm256_set1_pd(-0.0));
  }
  SIG_ALWAYS_INLINE static auto scale(c a, double s) noexcept -> c
  {
    return _mm256_mul_pd(a, _mm256_set1_pd(s));
  }
  SIG_ALWAYS_INLINE static auto mul_add(c a, double s, c acc) noexcept -> c
  {
    return _mm256_fmadd_pd(a, _mm256_set1_pd(s), acc);
  }
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    return _mm256_xor_pd(_mm256_permute_pd(a, 0x5), _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
  }
  // a - rot(b) and a + rot(b), as in x86_small_ops.
  SIG_ALWAYS_INLINE static auto sub_rot(c a, c b) noexcept -> c
  {
    return _mm256_addsub_pd(a, _mm256_permute_pd(b, 0x5));
  }
  SIG_ALWAYS_INLINE static auto add_rot(c a, c b) noexcept -> c
  {
    return _mm256_fmsubadd_pd(a, _mm256_set1_pd(1.0), _mm256_permute_pd(b, 0x5));
  }
  SIG_ALWAYS_INLINE static auto mul2(c a, double w0r, double w0i, double w1r, double w1i) noexcept -> c
  {
    const c swapped_wi = _mm256_mul_pd(_mm256_permute_pd(a, 0x5), _mm256_setr_pd(w0i, w0i, w1i, w1i));
    return _mm256_fmaddsub_pd(a, _mm256_setr_pd(w0r, w0r, w1r, w1r), swapped_wi);
  }
  SIG_ALWAYS_INLINE static auto mul(c a, double wr, double wi) noexcept -> c
  {
    return mul2(a, wr, wi, wr, wi);
  }
};

#endif // __AVX2__

#endif

} // namespace

} // namespace sig::simd::detail
