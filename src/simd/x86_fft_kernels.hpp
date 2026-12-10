// SPDX-License-Identifier: MIT
#pragma once

// AVX2 FFT micro-kernels shared by the AVX2 and AVX-512 translation units.
// Internal linkage keeps a wider copy out of narrower code paths.

#include "simd/fft_kernels.hpp"
#include "simd/fft_pow2_simd.hpp"

#include <immintrin.h>

namespace sig::simd::detail
{

namespace
{

#if defined(__AVX2__)

// Transpose four complex<float> quadruples held one per register (lane = group)
// into four registers holding one group's four outputs, so each store is a
// contiguous 32-byte write.
SIG_ALWAYS_INLINE auto transpose4x4_cf32(
    __m256 y0,
    __m256 y1,
    __m256 y2,
    __m256 y3,
    __m256d& z0,
    __m256d& z1,
    __m256d& z2,
    __m256d& z3) noexcept -> void
{
  const __m256d d0 = _mm256_castps_pd(y0);
  const __m256d d1 = _mm256_castps_pd(y1);
  const __m256d d2 = _mm256_castps_pd(y2);
  const __m256d d3 = _mm256_castps_pd(y3);
  const __m256d t0 = _mm256_unpacklo_pd(d0, d1);
  const __m256d t1 = _mm256_unpackhi_pd(d0, d1);
  const __m256d t2 = _mm256_unpacklo_pd(d2, d3);
  const __m256d t3 = _mm256_unpackhi_pd(d2, d3);
  z0 = _mm256_permute2f128_pd(t0, t2, 0x20);
  z1 = _mm256_permute2f128_pd(t1, t3, 0x20);
  z2 = _mm256_permute2f128_pd(t0, t2, 0x31);
  z3 = _mm256_permute2f128_pd(t1, t3, 0x31);
}

// Vector operations for the power-of-two FFT kernels (fft_pow2_simd.hpp): four
// interleaved complex values per register. The AVX-512 target uses these too;
// target_avx512.cpp says why.
struct avx2_fft_ops
{
  using v = __m256;
  static constexpr std::size_t K = 4;

  SIG_ALWAYS_INLINE static auto load(const std::complex<float>* p) noexcept -> v
  {
    return _mm256_loadu_ps(reinterpret_cast<const float*>(p));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<float>* p, v x) noexcept -> void
  {
    _mm256_storeu_ps(reinterpret_cast<float*>(p), x);
  }
  SIG_ALWAYS_INLINE static auto load_tw(const float* p) noexcept -> v
  {
    return _mm256_load_ps(p);
  }
  SIG_ALWAYS_INLINE static auto add(v a, v b) noexcept -> v
  {
    return _mm256_add_ps(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(v a, v b) noexcept -> v
  {
    return _mm256_sub_ps(a, b);
  }
  SIG_ALWAYS_INLINE static auto scale(v a, float s) noexcept -> v
  {
    return _mm256_mul_ps(a, _mm256_set1_ps(s));
  }
  SIG_ALWAYS_INLINE static auto swap_ri(v x) noexcept -> v
  {
    return _mm256_permute_ps(x, 0xB1);
  }
  // wr and wi arrive duplicated over each (re, im) pair, so the product needs
  // one shuffle of the data rather than three.
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto tw_mul(v x, v wr, v wi) noexcept -> v
  {
    const v c = _mm256_mul_ps(swap_ri(x), wi);
    return Inv ? _mm256_fmsubadd_ps(x, wr, c) : _mm256_fmaddsub_ps(x, wr, c);
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto rot(v x) noexcept -> v
  {
    const v sign = Inv ? _mm256_setr_ps(-0.0F, 0.0F, -0.0F, 0.0F, -0.0F, 0.0F, -0.0F, 0.0F)
                       : _mm256_setr_ps(0.0F, -0.0F, 0.0F, -0.0F, 0.0F, -0.0F, 0.0F, -0.0F);
    return _mm256_xor_ps(swap_ri(x), sign);
  }
  // a + i b is addsub(a, swap b); a - i b is fmsubadd(1, a, swap b). Two
  // instructions for the pair where an explicit rotation would take three.
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto pm_rot(v a, v b, v& p, v& m) noexcept -> void
  {
    const v s = swap_ri(b);
    const v plus_i = _mm256_addsub_ps(a, s);
    const v minus_i = _mm256_fmsubadd_ps(_mm256_set1_ps(1.0F), a, s);
    p = Inv ? plus_i : minus_i;
    m = Inv ? minus_i : plus_i;
  }
  SIG_ALWAYS_INLINE static auto transpose(const v* in, v* out) noexcept -> void
  {
    __m256d z0;
    __m256d z1;
    __m256d z2;
    __m256d z3;
    transpose4x4_cf32(in[0], in[1], in[2], in[3], z0, z1, z2, z3);
    out[0] = _mm256_castpd_ps(z0);
    out[1] = _mm256_castpd_ps(z1);
    out[2] = _mm256_castpd_ps(z2);
    out[3] = _mm256_castpd_ps(z3);
  }
};

// `sub_len == 1` Stockham radix-4 stage: four unit-stride loads over `q`, one
// transpose, and a contiguous 16-complex store per vector of groups.
inline auto fft_stockham_l1_avx2(
    const std::complex<float>* src,
    std::complex<float>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  if (radix != 4 && radix != 2)
  {
    fft_stockham_l1_generic(src, dst, radix, next_stride, 0, inverse);
    return;
  }

  const __m256 rot = inverse
                         ? _mm256_setr_ps(-0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f)
                         : _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
  (void)rot;
  std::size_t q = 0;

  if (radix == 4)
  {
    for (; q + 4 <= next_stride; q += 4)
    {
      const __m256 z0 = _mm256_loadu_ps(reinterpret_cast<const float*>(src + q));
      const __m256 z1 = _mm256_loadu_ps(reinterpret_cast<const float*>(src + q + next_stride));
      const __m256 z2 = _mm256_loadu_ps(reinterpret_cast<const float*>(src + q + 2 * next_stride));
      const __m256 z3 = _mm256_loadu_ps(reinterpret_cast<const float*>(src + q + 3 * next_stride));

      const __m256 a0 = _mm256_add_ps(z0, z2);
      const __m256 a1 = _mm256_sub_ps(z0, z2);
      const __m256 a2 = _mm256_add_ps(z1, z3);
      const __m256 t3 = _mm256_xor_ps(_mm256_permute_ps(_mm256_sub_ps(z1, z3), 0xB1), rot);

      __m256d w0;
      __m256d w1;
      __m256d w2;
      __m256d w3;
      transpose4x4_cf32(
          _mm256_add_ps(a0, a2),
          _mm256_add_ps(a1, t3),
          _mm256_sub_ps(a0, a2),
          _mm256_sub_ps(a1, t3),
          w0, w1, w2, w3);

      auto* d = reinterpret_cast<double*>(dst + 4 * q);
      _mm256_storeu_pd(d + 0, w0);
      _mm256_storeu_pd(d + 4, w1);
      _mm256_storeu_pd(d + 8, w2);
      _mm256_storeu_pd(d + 12, w3);
    }
  }
  else
  {
    for (; q + 4 <= next_stride; q += 4)
    {
      const __m256 z0 = _mm256_loadu_ps(reinterpret_cast<const float*>(src + q));
      const __m256 z1 = _mm256_loadu_ps(reinterpret_cast<const float*>(src + q + next_stride));
      const __m256d sum = _mm256_castps_pd(_mm256_add_ps(z0, z1));
      const __m256d dif = _mm256_castps_pd(_mm256_sub_ps(z0, z1));
      const __m256d lo = _mm256_unpacklo_pd(sum, dif);
      const __m256d hi = _mm256_unpackhi_pd(sum, dif);
      auto* d = reinterpret_cast<double*>(dst + 2 * q);
      _mm256_storeu_pd(d + 0, _mm256_permute2f128_pd(lo, hi, 0x20));
      _mm256_storeu_pd(d + 4, _mm256_permute2f128_pd(lo, hi, 0x31));
    }
  }

  fft_stockham_l1_generic(src, dst, radix, next_stride, q, inverse);
}

#endif // __AVX2__

} // namespace

} // namespace sig::simd::detail
