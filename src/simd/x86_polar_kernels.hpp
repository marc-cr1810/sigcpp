// SPDX-License-Identifier: MIT OR Apache-2.0
//
// x86 batch-interleave for the polar batch decoder. Compiled once per ISA
// translation unit; the AVX2 body is gated on `__AVX2__` so the SSE4.1 target
// falls through to the generic transpose.

#pragma once

#include "simd/polar_kernels.hpp"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace sig::simd::detail
{

// Internal linkage: the AVX2 and AVX-512 targets both compile this, and with
// external linkage the linker keeps one copy for both -- if the AVX-512 one,
// the AVX2 target would run AVX-512 instructions.
namespace
{

#if defined(__AVX2__)

// Register 8x8 single-precision transpose: eight contiguous loads per frame,
// twelve shuffles, eight contiguous stores. Replaces 64 strided scalar stores.
// Each load has its NaNs made 0 (`|x| > inf` on the bits) on the way in.
inline auto polar_batch_interleave_avx2(
    const float* src,
    std::size_t src_stride,
    float* dst,
    std::size_t n) noexcept -> void
{
  const __m256i abs_mask = _mm256_set1_epi32(0x7FFF'FFFF);
  const __m256i above_inf = _mm256_set1_epi32(0x7F80'0001);
  for (std::size_t j0 = 0; j0 + 8 <= n; j0 += 8)
  {
    __m256 r[8];
    for (std::size_t b = 0; b < 8; ++b)
    {
      const __m256i v = _mm256_castps_si256(_mm256_loadu_ps(src + b * src_stride + j0));
      const __m256i keep = _mm256_cmpgt_epi32(above_inf, _mm256_and_si256(v, abs_mask));
      r[b] = _mm256_castsi256_ps(_mm256_and_si256(v, keep));
    }

    __m256 t[8];
    for (std::size_t q = 0; q < 8; q += 2)
    {
      t[q] = _mm256_unpacklo_ps(r[q], r[q + 1]);
      t[q + 1] = _mm256_unpackhi_ps(r[q], r[q + 1]);
    }

    __m256 u[8];
    u[0] = _mm256_shuffle_ps(t[0], t[2], 0x44);
    u[1] = _mm256_shuffle_ps(t[0], t[2], 0xEE);
    u[2] = _mm256_shuffle_ps(t[1], t[3], 0x44);
    u[3] = _mm256_shuffle_ps(t[1], t[3], 0xEE);
    u[4] = _mm256_shuffle_ps(t[4], t[6], 0x44);
    u[5] = _mm256_shuffle_ps(t[4], t[6], 0xEE);
    u[6] = _mm256_shuffle_ps(t[5], t[7], 0x44);
    u[7] = _mm256_shuffle_ps(t[5], t[7], 0xEE);

    for (std::size_t q = 0; q < 4; ++q)
    {
      _mm256_storeu_ps(dst + (j0 + q) * 8, _mm256_permute2f128_ps(u[q], u[q + 4], 0x20));
      _mm256_storeu_ps(dst + (j0 + q + 4) * 8, _mm256_permute2f128_ps(u[q], u[q + 4], 0x31));
    }
  }

  polar_batch_interleave_generic(src, src_stride, dst, n & ~std::size_t{7}, n, 8, 8);
}

#endif

} // namespace

}  // namespace sig::simd::detail
