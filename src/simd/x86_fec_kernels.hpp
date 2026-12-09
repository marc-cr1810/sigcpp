// SPDX-License-Identifier: MIT
#pragma once

// Shared x86 FEC micro-kernels (Viterbi ACS butterflies, CRC-32 folding).
//
// This header is included by several per-ISA translation units compiled with
// different `-m` flags. Every helper therefore lives in an anonymous namespace
// (internal linkage) so the linker can never merge an AVX2-compiled copy into
// the SSE4.1 or scalar code paths (which would fault with SIGILL on older CPUs).

#include "simd/target_table.hpp"

#include <cstring>
#include <immintrin.h>

namespace sig::simd::detail
{

namespace
{

#if defined(__SSSE3__) || defined(__SSE4_1__) || defined(__AVX2__)

// 8 butterflies (16 next states) per iteration using PSHUFB as a 16-entry
// branch-metric table lookup. Returns the first unprocessed butterfly index.
inline auto acs_i16_sse(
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
  const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sym_lut16));
  const __m128i one8 = _mm_set1_epi8(1);
  std::size_t j = 0;
  for (; j + 8 <= half; j += 8)
  {
    const __m128i b_lo0 = _mm_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lo_u0 + j))));
    const __m128i b_hi0 = _mm_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(hi_u0 + j))));
    const __m128i b_lo1 = _mm_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lo_u1 + j))));
    const __m128i b_hi1 = _mm_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(hi_u1 + j))));

    const __m128i m_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(prev + j));
    const __m128i m_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(prev + j + half));

    const __m128i c0l = _mm_adds_epi16(m_lo, b_lo0);
    const __m128i c0h = _mm_adds_epi16(m_hi, b_hi0);
    const __m128i c1l = _mm_adds_epi16(m_lo, b_lo1);
    const __m128i c1h = _mm_adds_epi16(m_hi, b_hi1);

    const __m128i n0 = _mm_max_epi16(c0l, c0h);
    const __m128i n1 = _mm_max_epi16(c1l, c1h);
    const __m128i d0 = _mm_cmpgt_epi16(c0h, c0l);
    const __m128i d1 = _mm_cmpgt_epi16(c1h, c1l);

    _mm_storeu_si128(reinterpret_cast<__m128i*>(next + 2 * j), _mm_unpacklo_epi16(n0, n1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(next + 2 * j + 8), _mm_unpackhi_epi16(n0, n1));

    const __m128i packed = _mm_packs_epi16(_mm_unpacklo_epi16(d0, d1), _mm_unpackhi_epi16(d0, d1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dec + 2 * j), _mm_and_si128(packed, one8));
  }
  return j;
}

#endif

#if defined(__AVX2__)

// 16 butterflies (32 next states) per iteration.
inline auto acs_i16_avx2(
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
  const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sym_lut16));
  const __m256i one8 = _mm256_set1_epi8(1);
  std::size_t j = 0;
  for (; j + 16 <= half; j += 16)
  {
    const __m256i b_lo0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo_u0 + j))));
    const __m256i b_hi0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi_u0 + j))));
    const __m256i b_lo1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo_u1 + j))));
    const __m256i b_hi1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi_u1 + j))));

    const __m256i m_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + j));
    const __m256i m_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + j + half));

    const __m256i c0l = _mm256_adds_epi16(m_lo, b_lo0);
    const __m256i c0h = _mm256_adds_epi16(m_hi, b_hi0);
    const __m256i c1l = _mm256_adds_epi16(m_lo, b_lo1);
    const __m256i c1h = _mm256_adds_epi16(m_hi, b_hi1);

    const __m256i n0 = _mm256_max_epi16(c0l, c0h);
    const __m256i n1 = _mm256_max_epi16(c1l, c1h);
    const __m256i d0 = _mm256_cmpgt_epi16(c0h, c0l);
    const __m256i d1 = _mm256_cmpgt_epi16(c1h, c1l);

    // unpack{lo,hi} interleave within 128-bit lanes; permute2x128 restores j order.
    const __m256i nlo = _mm256_unpacklo_epi16(n0, n1);
    const __m256i nhi = _mm256_unpackhi_epi16(n0, n1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(next + 2 * j), _mm256_permute2x128_si256(nlo, nhi, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(next + 2 * j + 16), _mm256_permute2x128_si256(nlo, nhi, 0x31));

    const __m256i dlo = _mm256_unpacklo_epi16(d0, d1);
    const __m256i dhi = _mm256_unpackhi_epi16(d0, d1);
    const __m256i dd0 = _mm256_permute2x128_si256(dlo, dhi, 0x20);
    const __m256i dd1 = _mm256_permute2x128_si256(dlo, dhi, 0x31);
    const __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(dd0, dd1), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dec + 2 * j), _mm256_and_si256(packed, one8));
  }
  return j;
}

#endif

#if defined(__PCLMUL__) && defined(__SSE4_1__)

SIG_ALWAYS_INLINE auto clmul_fold(__m128i x, __m128i k, __m128i next) noexcept -> __m128i
{
  return _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x, k, 0x00), _mm_clmulepi64_si128(x, k, 0x11)), next);
}

// Reflected IEEE CRC-32 (0xEDB88320) via 4-way / 1-way 128-bit PCLMULQDQ folding
// (Gopal et al., "Fast CRC Computation Using PCLMULQDQ"). The final 128-bit
// remainder is reduced through the byte-wise table instead of Barrett reduction,
// keeping the kernel compact and exactly equivalent to the scalar oracle.
inline auto crc32_ieee_clmul(uint32_t state, const uint8_t* p, std::size_t len) noexcept -> uint32_t
{
  constexpr uint32_t POLY = 0xEDB88320U;
  if (len < 32)
  {
    return scalar::crc32_ref_scalar<POLY>(state, p, len);
  }
  const __m128i k_fold4 = _mm_set_epi64x(0x1c6e41596LL, 0x154442bd4LL);
  const __m128i k_fold1 = _mm_set_epi64x(0x0ccaa009eLL, 0x1751997d0LL);

  __m128i x0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), _mm_cvtsi32_si128(static_cast<int>(state)));
  p += 16;
  len -= 16;

  if (len >= 48)
  {
    __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
    __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32));
    p += 48;
    len -= 48;
    while (len >= 64)
    {
      x0 = clmul_fold(x0, k_fold4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
      x1 = clmul_fold(x1, k_fold4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)));
      x2 = clmul_fold(x2, k_fold4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32)));
      x3 = clmul_fold(x3, k_fold4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48)));
      p += 64;
      len -= 64;
    }
    x0 = clmul_fold(x0, k_fold1, x1);
    x0 = clmul_fold(x0, k_fold1, x2);
    x0 = clmul_fold(x0, k_fold1, x3);
  }

  while (len >= 16)
  {
    x0 = clmul_fold(x0, k_fold1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    p += 16;
    len -= 16;
  }

  alignas(16) uint8_t rem[16];
  _mm_store_si128(reinterpret_cast<__m128i*>(rem), x0);
  const uint32_t c = scalar::crc32_ref_scalar<POLY>(0U, rem, 16);
  return scalar::crc32_ref_scalar<POLY>(c, p, len);
}

#endif

#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))

// Castagnoli CRC-32C using the dedicated SSE4.2 CRC32 instruction (8 bytes/cycle class).
inline auto crc32c_sse42(uint32_t state, const uint8_t* p, std::size_t len) noexcept -> uint32_t
{
  uint64_t c = state;
  while (len >= 8)
  {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    c = _mm_crc32_u64(c, v);
    p += 8;
    len -= 8;
  }
  auto c32 = static_cast<uint32_t>(c);
  while (len > 0)
  {
    c32 = _mm_crc32_u8(c32, *p);
    ++p;
    --len;
  }
  return c32;
}

#endif

} // namespace

} // namespace sig::simd::detail
