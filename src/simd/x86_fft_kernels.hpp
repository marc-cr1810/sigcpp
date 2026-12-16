// SPDX-License-Identifier: MIT
#pragma once

// AVX2 FFT micro-kernels shared by the AVX2 and AVX-512 translation units.
// Internal linkage keeps a wider copy out of narrower code paths.

#include "simd/target_table.hpp"
#include "simd/fft_dit_simd.hpp"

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

// Vector operations for the power-of-two FFT kernels (fft_dit_simd.hpp): four
// interleaved complex values per register. The AVX-512 target uses these too;
// target_avx512.cpp says why.
struct avx2_fft_ops
{
  using T = float;
  using v = __m256;
  static constexpr std::size_t K = 4;

  // Complex conjugate of each value, and the K values in reverse order (the
  // real FFT's k / m - k pairing, rfft_kernels.hpp).
  SIG_ALWAYS_INLINE static auto conj(__m256 x) noexcept -> __m256
  {
    return _mm256_xor_ps(x, _mm256_setr_ps(0.0F, -0.0F, 0.0F, -0.0F, 0.0F, -0.0F, 0.0F, -0.0F));
  }
  SIG_ALWAYS_INLINE static auto reverse(__m256 x) noexcept -> __m256
  {
    return _mm256_permute_ps(_mm256_permute2f128_ps(x, x, 0x01), 0x4E);
  }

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
  // Real or imaginary part of each complex, duplicated over its pair.
  SIG_ALWAYS_INLINE static auto dup_re(v x) noexcept -> v
  {
    return _mm256_moveldup_ps(x);
  }
  SIG_ALWAYS_INLINE static auto dup_im(v x) noexcept -> v
  {
    return _mm256_movehdup_ps(x);
  }
  // acc + x * s.
  SIG_ALWAYS_INLINE static auto madd(v acc, v x, float s) noexcept -> v
  {
    return _mm256_fmadd_ps(x, _mm256_set1_ps(s), acc);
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

// The same operations on complex<double>: two values per register.
struct avx2_fft_ops_f64
{
  using T = double;
  using v = __m256d;
  static constexpr std::size_t K = 2;

  // Complex conjugate of each value, and the K values in reverse order (the
  // real FFT's k / m - k pairing, rfft_kernels.hpp).
  SIG_ALWAYS_INLINE static auto conj(__m256d x) noexcept -> __m256d
  {
    return _mm256_xor_pd(x, _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
  }
  SIG_ALWAYS_INLINE static auto reverse(__m256d x) noexcept -> __m256d
  {
    return _mm256_permute2f128_pd(x, x, 0x01);
  }

  SIG_ALWAYS_INLINE static auto load(const std::complex<double>* p) noexcept -> v
  {
    return _mm256_loadu_pd(reinterpret_cast<const double*>(p));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<double>* p, v x) noexcept -> void
  {
    _mm256_storeu_pd(reinterpret_cast<double*>(p), x);
  }
  SIG_ALWAYS_INLINE static auto load_tw(const double* p) noexcept -> v
  {
    return _mm256_load_pd(p);
  }
  SIG_ALWAYS_INLINE static auto add(v a, v b) noexcept -> v
  {
    return _mm256_add_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(v a, v b) noexcept -> v
  {
    return _mm256_sub_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto scale(v a, double s) noexcept -> v
  {
    return _mm256_mul_pd(a, _mm256_set1_pd(s));
  }
  SIG_ALWAYS_INLINE static auto swap_ri(v x) noexcept -> v
  {
    return _mm256_permute_pd(x, 0x5);
  }
  SIG_ALWAYS_INLINE static auto dup_re(v x) noexcept -> v
  {
    return _mm256_movedup_pd(x);
  }
  SIG_ALWAYS_INLINE static auto dup_im(v x) noexcept -> v
  {
    return _mm256_permute_pd(x, 0xF);
  }
  SIG_ALWAYS_INLINE static auto madd(v acc, v x, double s) noexcept -> v
  {
    return _mm256_fmadd_pd(x, _mm256_set1_pd(s), acc);
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto tw_mul(v x, v wr, v wi) noexcept -> v
  {
    const v c = _mm256_mul_pd(swap_ri(x), wi);
    return Inv ? _mm256_fmsubadd_pd(x, wr, c) : _mm256_fmaddsub_pd(x, wr, c);
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto rot(v x) noexcept -> v
  {
    const v sign = Inv ? _mm256_setr_pd(-0.0, 0.0, -0.0, 0.0) : _mm256_setr_pd(0.0, -0.0, 0.0, -0.0);
    return _mm256_xor_pd(swap_ri(x), sign);
  }
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto pm_rot(v a, v b, v& p, v& m) noexcept -> void
  {
    const v s = swap_ri(b);
    const v plus_i = _mm256_addsub_pd(a, s);
    const v minus_i = _mm256_fmsubadd_pd(_mm256_set1_pd(1.0), a, s);
    p = Inv ? plus_i : minus_i;
    m = Inv ? minus_i : plus_i;
  }
  SIG_ALWAYS_INLINE static auto transpose(const v* in, v* out) noexcept -> void
  {
    out[0] = _mm256_permute2f128_pd(in[0], in[1], 0x20);
    out[1] = _mm256_permute2f128_pd(in[0], in[1], 0x31);
  }
};

#endif // __AVX2__

} // namespace

} // namespace sig::simd::detail
