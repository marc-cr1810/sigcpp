// SPDX-License-Identifier: MIT
#pragma once

// Direct DFT for short lengths with no fast factorization (primes from 23 to
// 97, and twice or three times such a prime), as a matrix-vector product
// vectorized across outputs. With h = (n - 1) / 2 and, for j and k from 1 to
// h,
//
//   u_j = a_j + a_(n-j),   v_j = a_j - a_(n-j),
//   S_k = sum_j u_j cos(2 pi j k / n),   T_k = sum_j v_j sin(2 pi j k / n),
//   X_k = a_0 + S_k - i T_k,   X_(n-k) = a_0 + S_k + i T_k   (forward),
//
// plus, for even n, a_(n/2) (-1)^k in each X_k and X_(n/2) on its own. The
// inverse swaps the signs of the T terms, so one table serves both. That is
// about h^2 / W vector multiply-adds for W lanes: on AVX2 it measured 1.3-3x
// faster than FFTW from 23 to 97 points, and 1.2-2.9x faster than Bluestein
// or the prime-radix stage it replaces. (Written as plain loops, GCC
// vectorized the sum over j instead, and without reassociation that left a
// chain of scalar adds three times as slow.)
//
// Tables, values of T: cos at c[j * hp + k] and sin at s[j * hp + k] for j and
// k below h (angle 2 pi (j + 1)(k + 1) / n), zero for k from h to hp, where hp
// is h rounded up to a multiple of DIRECT_PAD. Both are 64-byte aligned.
//
// `in == out` is allowed: everything read from `in` is read before the first
// store.

#include "sig/core/config.hpp"

#include <complex>
#include <cstddef>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

namespace sig::simd::detail
{

namespace
{

template <class V>
struct fft_direct_simd
{
  using T = typename V::T;
  using v = typename V::v;
  using cpx = std::complex<T>;
  static constexpr std::size_t W = V::W;

  static auto run(const cpx* in, cpx* out, std::size_t n, const T* c, const T* s, std::size_t hp, bool inverse) noexcept
      -> void
  {
    constexpr std::size_t MAX_H = 64;
    const std::size_t h = (n - 1) / 2;
    if (n < 3 || hp > MAX_H || hp < h || hp % (2 * W) != 0)
    {
      return;
    }
    alignas(64) T ur[MAX_H];
    alignas(64) T ui[MAX_H];
    alignas(64) T vr[MAX_H];
    alignas(64) T vi[MAX_H];
    const bool even = (n % 2) == 0;
    const T a0r = in[0].real();
    const T a0i = in[0].imag();
    const T mr = even ? in[n / 2].real() : T(0);
    const T mi = even ? in[n / 2].imag() : T(0);
    T s0r = a0r + mr;
    T s0i = a0i + mi;
    // X_(n/2) for even n: the alternating sum, where a_(n/2) has the sign
    // (-1)^(n/2).
    T xr = (n / 2) % 2 == 0 ? a0r + mr : a0r - mr;
    T xi = (n / 2) % 2 == 0 ? a0i + mi : a0i - mi;
    for (std::size_t j = 0; j < h; ++j)
    {
      const cpx a = in[j + 1];
      const cpx b = in[n - 1 - j];
      ur[j] = a.real() + b.real();
      ui[j] = a.imag() + b.imag();
      vr[j] = a.real() - b.real();
      vi[j] = a.imag() - b.imag();
      s0r += ur[j];
      s0i += ui[j];
      // j + 1 and n - 1 - j have the same parity when n is even.
      if ((j & 1) == 0)
      {
        xr -= ur[j];
        xi -= ui[j];
      }
      else
      {
        xr += ur[j];
        xi += ui[j];
      }
    }

    alignas(64) T sr[MAX_H];
    alignas(64) T si[MAX_H];
    alignas(64) T tr[MAX_H];
    alignas(64) T ti[MAX_H];
    for (std::size_t k = 0; k < hp; k += 2 * W)
    {
      v sr0 = V::zero();
      v si0 = V::zero();
      v tr0 = V::zero();
      v ti0 = V::zero();
      v sr1 = V::zero();
      v si1 = V::zero();
      v tr1 = V::zero();
      v ti1 = V::zero();
      const T* cp = c + k;
      const T* sp = s + k;
      for (std::size_t j = 0; j < h; ++j, cp += hp, sp += hp)
      {
        const v c0 = V::load(cp);
        const v c1 = V::load(cp + W);
        const v s0 = V::load(sp);
        const v s1 = V::load(sp + W);
        const v a = V::set1(ur[j]);
        const v b = V::set1(ui[j]);
        const v e = V::set1(vr[j]);
        const v f = V::set1(vi[j]);
        sr0 = V::madd(a, c0, sr0);
        si0 = V::madd(b, c0, si0);
        tr0 = V::madd(e, s0, tr0);
        ti0 = V::madd(f, s0, ti0);
        sr1 = V::madd(a, c1, sr1);
        si1 = V::madd(b, c1, si1);
        tr1 = V::madd(e, s1, tr1);
        ti1 = V::madd(f, s1, ti1);
      }
      V::store(sr + k, sr0);
      V::store(si + k, si0);
      V::store(tr + k, tr0);
      V::store(ti + k, ti0);
      V::store(sr + k + W, sr1);
      V::store(si + k + W, si1);
      V::store(tr + k + W, tr1);
      V::store(ti + k + W, ti1);
    }

    out[0] = {s0r, s0i};
    for (std::size_t k = 0; k < h; ++k)
    {
      // a_0 + a_(n/2) (-1)^(k+1)
      const T br = (k & 1) != 0 ? a0r + mr : a0r - mr;
      const T bi = (k & 1) != 0 ? a0i + mi : a0i - mi;
      const T pr = br + sr[k];
      const T pi = bi + si[k];
      const T qr = inverse ? -ti[k] : ti[k];
      const T qi = inverse ? -tr[k] : tr[k];
      out[k + 1] = {pr + qr, pi - qi};
      out[n - 1 - k] = {pr - qr, pi + qi};
    }
    if (even)
    {
      out[n / 2] = {xr, xi};
    }
  }
};

template <typename Real>
struct scalar_direct_ops
{
  using T = Real;
  using v = Real;
  static constexpr std::size_t W = 1;
  SIG_ALWAYS_INLINE static auto zero() noexcept -> v
  {
    return v(0);
  }
  SIG_ALWAYS_INLINE static auto load(const T* p) noexcept -> v
  {
    return *p;
  }
  SIG_ALWAYS_INLINE static auto store(T* p, v x) noexcept -> void
  {
    *p = x;
  }
  SIG_ALWAYS_INLINE static auto set1(T x) noexcept -> v
  {
    return x;
  }
  SIG_ALWAYS_INLINE static auto madd(v a, v b, v acc) noexcept -> v
  {
    return acc + a * b;
  }
};

#if defined(__aarch64__) || defined(_M_ARM64)

struct neon_direct_ops_f32
{
  using T = float;
  using v = float32x4_t;
  static constexpr std::size_t W = 4;
  SIG_ALWAYS_INLINE static auto zero() noexcept -> v
  {
    return vdupq_n_f32(0.0f);
  }
  SIG_ALWAYS_INLINE static auto load(const T* p) noexcept -> v
  {
    return vld1q_f32(p);
  }
  SIG_ALWAYS_INLINE static auto store(T* p, v x) noexcept -> void
  {
    vst1q_f32(p, x);
  }
  SIG_ALWAYS_INLINE static auto set1(T x) noexcept -> v
  {
    return vdupq_n_f32(x);
  }
  SIG_ALWAYS_INLINE static auto madd(v a, v b, v acc) noexcept -> v
  {
    return vfmaq_f32(acc, a, b);
  }
};

struct neon_direct_ops_f64
{
  using T = double;
  using v = float64x2_t;
  static constexpr std::size_t W = 2;
  SIG_ALWAYS_INLINE static auto zero() noexcept -> v
  {
    return vdupq_n_f64(0.0);
  }
  SIG_ALWAYS_INLINE static auto load(const T* p) noexcept -> v
  {
    return vld1q_f64(p);
  }
  SIG_ALWAYS_INLINE static auto store(T* p, v x) noexcept -> void
  {
    vst1q_f64(p, x);
  }
  SIG_ALWAYS_INLINE static auto set1(T x) noexcept -> v
  {
    return vdupq_n_f64(x);
  }
  SIG_ALWAYS_INLINE static auto madd(v a, v b, v acc) noexcept -> v
  {
    return vfmaq_f64(acc, a, b);
  }
};

#endif

#if defined(__AVX2__)

struct avx2_direct_ops_f32
{
  using T = float;
  using v = __m256;
  static constexpr std::size_t W = 8;
  SIG_ALWAYS_INLINE static auto zero() noexcept -> v
  {
    return _mm256_setzero_ps();
  }
  SIG_ALWAYS_INLINE static auto load(const T* p) noexcept -> v
  {
    return _mm256_load_ps(p);
  }
  SIG_ALWAYS_INLINE static auto store(T* p, v x) noexcept -> void
  {
    _mm256_store_ps(p, x);
  }
  SIG_ALWAYS_INLINE static auto set1(T x) noexcept -> v
  {
    return _mm256_set1_ps(x);
  }
  SIG_ALWAYS_INLINE static auto madd(v a, v b, v acc) noexcept -> v
  {
    return _mm256_fmadd_ps(a, b, acc);
  }
};

struct avx2_direct_ops_f64
{
  using T = double;
  using v = __m256d;
  static constexpr std::size_t W = 4;
  SIG_ALWAYS_INLINE static auto zero() noexcept -> v
  {
    return _mm256_setzero_pd();
  }
  SIG_ALWAYS_INLINE static auto load(const T* p) noexcept -> v
  {
    return _mm256_load_pd(p);
  }
  SIG_ALWAYS_INLINE static auto store(T* p, v x) noexcept -> void
  {
    _mm256_store_pd(p, x);
  }
  SIG_ALWAYS_INLINE static auto set1(T x) noexcept -> v
  {
    return _mm256_set1_pd(x);
  }
  SIG_ALWAYS_INLINE static auto madd(v a, v b, v acc) noexcept -> v
  {
    return _mm256_fmadd_pd(a, b, acc);
  }
};

#endif

#if defined(__SSE4_1__)

struct sse_direct_ops_f32
{
  using T = float;
  using v = __m128;
  static constexpr std::size_t W = 4;
  SIG_ALWAYS_INLINE static auto zero() noexcept -> v
  {
    return _mm_setzero_ps();
  }
  SIG_ALWAYS_INLINE static auto load(const T* p) noexcept -> v
  {
    return _mm_load_ps(p);
  }
  SIG_ALWAYS_INLINE static auto store(T* p, v x) noexcept -> void
  {
    _mm_store_ps(p, x);
  }
  SIG_ALWAYS_INLINE static auto set1(T x) noexcept -> v
  {
    return _mm_set1_ps(x);
  }
  SIG_ALWAYS_INLINE static auto madd(v a, v b, v acc) noexcept -> v
  {
    return _mm_add_ps(acc, _mm_mul_ps(a, b));
  }
};

struct sse_direct_ops_f64
{
  using T = double;
  using v = __m128d;
  static constexpr std::size_t W = 2;
  SIG_ALWAYS_INLINE static auto zero() noexcept -> v
  {
    return _mm_setzero_pd();
  }
  SIG_ALWAYS_INLINE static auto load(const T* p) noexcept -> v
  {
    return _mm_load_pd(p);
  }
  SIG_ALWAYS_INLINE static auto store(T* p, v x) noexcept -> void
  {
    _mm_store_pd(p, x);
  }
  SIG_ALWAYS_INLINE static auto set1(T x) noexcept -> v
  {
    return _mm_set1_pd(x);
  }
  SIG_ALWAYS_INLINE static auto madd(v a, v b, v acc) noexcept -> v
  {
    return _mm_add_pd(acc, _mm_mul_pd(a, b));
  }
};

#endif

} // namespace

} // namespace sig::simd::detail
