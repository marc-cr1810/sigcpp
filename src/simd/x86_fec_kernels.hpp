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

// 8 butterflies (16 next states) per iteration, PSHUFB as the 16-entry
// branch-metric table. `Sym` is the symmetric trellis (viterbi_trellis_t): one
// lookup a butterfly, its other three branch metrics being -b, -b and b
// (sym_lut16 holds -corr(c) at ~c, and adds(m, -b) is subs(m, b) for |b| <= 127).
// Returns the first butterfly left to the scalar tail.
template <bool Sym>
SIG_ALWAYS_INLINE auto acs_i16_sse_impl(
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
  // packs(d0, d1) holds the u=0 decisions of 8 butterflies, then the u=1 ones;
  // this puts them in next-state order for the movemask.
  const __m128i to_state_order = _mm_setr_epi8(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
  const auto metric = [&](const uint8_t* codes) noexcept
  {
    return _mm_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes))));
  };
  std::size_t j = 0;
  for (; j + 8 <= half; j += 8)
  {
    const __m128i m_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(prev + j));
    const __m128i m_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(prev + j + half));

    __m128i c0l, c0h, c1l, c1h;
    if constexpr (Sym)
    {
      const __m128i b = metric(lo_u0 + j);
      c0l = _mm_adds_epi16(m_lo, b);
      c0h = _mm_subs_epi16(m_hi, b);
      c1l = _mm_subs_epi16(m_lo, b);
      c1h = _mm_adds_epi16(m_hi, b);
    }
    else
    {
      c0l = _mm_adds_epi16(m_lo, metric(lo_u0 + j));
      c0h = _mm_adds_epi16(m_hi, metric(hi_u0 + j));
      c1l = _mm_adds_epi16(m_lo, metric(lo_u1 + j));
      c1h = _mm_adds_epi16(m_hi, metric(hi_u1 + j));
    }

    const __m128i n0 = _mm_max_epi16(c0l, c0h);
    const __m128i n1 = _mm_max_epi16(c1l, c1h);
    const __m128i d0 = _mm_cmpgt_epi16(c0h, c0l);
    const __m128i d1 = _mm_cmpgt_epi16(c1h, c1l);

    _mm_storeu_si128(reinterpret_cast<__m128i*>(next + 2 * j), _mm_unpacklo_epi16(n0, n1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(next + 2 * j + 8), _mm_unpackhi_epi16(n0, n1));

    // One bit per next state, in state order: 16 states, two bytes.
    const __m128i packed = _mm_shuffle_epi8(_mm_packs_epi16(d0, d1), to_state_order);
    const auto bits = static_cast<uint16_t>(_mm_movemask_epi8(packed));
    std::memcpy(dec + j / 4, &bits, sizeof bits);
  }
  return j;
}

inline auto acs_i16_sse(
    const int16_t* prev, const int8_t* lut, const uint8_t* lo_u0, const uint8_t* hi_u0, const uint8_t* lo_u1,
    const uint8_t* hi_u1, int16_t* next, uint8_t* dec, std::size_t half) noexcept -> std::size_t
{
  return acs_i16_sse_impl<false>(prev, lut, lo_u0, hi_u0, lo_u1, hi_u1, next, dec, half);
}

inline auto acs_i16_sse_sym(
    const int16_t* prev, const int8_t* lut, const uint8_t* lo_u0, int16_t* next, uint8_t* dec, std::size_t half) noexcept -> std::size_t
{
  return acs_i16_sse_impl<true>(prev, lut, lo_u0, nullptr, nullptr, nullptr, next, dec, half);
}

#endif

#if defined(__AVX2__)

// 16 butterflies (32 next states) per iteration; as acs_i16_sse_impl.
// Shuffles (port 5 on Intel) bound this loop: four lookups and their widenings,
// the metric interleave and the decision packing were 18 an iteration; with one
// lookup and the decisions packed in-lane before the movemask they are 8.
template <bool Sym>
SIG_ALWAYS_INLINE auto acs_i16_avx2_impl(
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
  const __m256i to_state_order = _mm256_setr_epi8(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
                                                  0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
  const auto metric = [&](const uint8_t* codes) noexcept
  {
    return _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes))));
  };
  std::size_t j = 0;
  for (; j + 16 <= half; j += 16)
  {
    const __m256i m_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + j));
    const __m256i m_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + j + half));

    __m256i c0l, c0h, c1l, c1h;
    if constexpr (Sym)
    {
      const __m256i b = metric(lo_u0 + j);
      c0l = _mm256_adds_epi16(m_lo, b);
      c0h = _mm256_subs_epi16(m_hi, b);
      c1l = _mm256_subs_epi16(m_lo, b);
      c1h = _mm256_adds_epi16(m_hi, b);
    }
    else
    {
      c0l = _mm256_adds_epi16(m_lo, metric(lo_u0 + j));
      c0h = _mm256_adds_epi16(m_hi, metric(hi_u0 + j));
      c1l = _mm256_adds_epi16(m_lo, metric(lo_u1 + j));
      c1h = _mm256_adds_epi16(m_hi, metric(hi_u1 + j));
    }

    const __m256i n0 = _mm256_max_epi16(c0l, c0h);
    const __m256i n1 = _mm256_max_epi16(c1l, c1h);
    const __m256i d0 = _mm256_cmpgt_epi16(c0h, c0l);
    const __m256i d1 = _mm256_cmpgt_epi16(c1h, c1l);

    // unpack{lo,hi} interleave within 128-bit lanes; permute2x128 restores j order.
    const __m256i nlo = _mm256_unpacklo_epi16(n0, n1);
    const __m256i nhi = _mm256_unpackhi_epi16(n0, n1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(next + 2 * j), _mm256_permute2x128_si256(nlo, nhi, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(next + 2 * j + 16), _mm256_permute2x128_si256(nlo, nhi, 0x31));

    // packs(d0, d1) keeps lanes: lane 0 holds butterflies 0-7 (u=0, then u=1),
    // lane 1 butterflies 8-15, so an in-lane byte shuffle gives next states
    // 0-31 in order. One bit per state: four bytes.
    const __m256i packed = _mm256_shuffle_epi8(_mm256_packs_epi16(d0, d1), to_state_order);
    const auto bits = static_cast<uint32_t>(_mm256_movemask_epi8(packed));
    std::memcpy(dec + j / 4, &bits, sizeof bits);
  }
  return j;
}

inline auto acs_i16_avx2(
    const int16_t* prev, const int8_t* lut, const uint8_t* lo_u0, const uint8_t* hi_u0, const uint8_t* lo_u1,
    const uint8_t* hi_u1, int16_t* next, uint8_t* dec, std::size_t half) noexcept -> std::size_t
{
  return acs_i16_avx2_impl<false>(prev, lut, lo_u0, hi_u0, lo_u1, hi_u1, next, dec, half);
}

inline auto acs_i16_avx2_sym(
    const int16_t* prev, const int8_t* lut, const uint8_t* lo_u0, int16_t* next, uint8_t* dec, std::size_t half) noexcept -> std::size_t
{
  return acs_i16_avx2_impl<true>(prev, lut, lo_u0, nullptr, nullptr, nullptr, next, dec, half);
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

// Advancing a CRC-32C state past `BYTES` zero bytes is a linear map on the
// 32-bit state; tabulated a byte of the state at a time, it costs four loads.
// Built at compile time: the map for one zero bit, squared log2(8 * BYTES)
// times, as a GF(2) matrix whose column i is the image of bit i.
template <std::size_t BYTES>
struct crc32c_shift_t
{
  static_assert(BYTES >= 8 && (BYTES & (BYTES - 1)) == 0, "BYTES must be a power of two");
  uint32_t t[4][256]{};

  static constexpr auto apply(const uint32_t (&m)[32], uint32_t x) noexcept -> uint32_t
  {
    uint32_t r = 0;
    for (unsigned i = 0; i < 32; ++i)
    {
      r ^= ((x >> i) & 1U) != 0U ? m[i] : 0U;
    }
    return r;
  }

  constexpr crc32c_shift_t() noexcept
  {
    uint32_t m[32]{};
    for (unsigned i = 0; i < 32; ++i) // one zero bit through the reflected Castagnoli register
    {
      const uint32_t x = uint32_t{1} << i;
      m[i] = (x >> 1) ^ ((x & 1U) != 0U ? 0x82F63B78U : 0U);
    }
    for (std::size_t bits = 1; bits < 8 * BYTES; bits *= 2)
    {
      uint32_t sq[32]{};
      for (unsigned i = 0; i < 32; ++i)
      {
        sq[i] = apply(m, m[i]);
      }
      for (unsigned i = 0; i < 32; ++i)
      {
        m[i] = sq[i];
      }
    }
    for (unsigned j = 0; j < 4; ++j)
    {
      for (unsigned b = 0; b < 256; ++b)
      {
        t[j][b] = apply(m, b << (8 * j));
      }
    }
  }

  [[nodiscard]] auto operator()(uint32_t x) const noexcept -> uint32_t
  {
    return t[0][x & 0xFFU] ^ t[1][(x >> 8) & 0xFFU] ^ t[2][(x >> 16) & 0xFFU] ^ t[3][x >> 24];
  }
};

template <std::size_t BYTES>
constexpr crc32c_shift_t<BYTES> CRC32C_SHIFT{};

// Three streams of `BLOCK` bytes at a time while at least 3 * BLOCK remain.
// crc32 has a 3-cycle latency and a 1-cycle throughput, so one dependency
// chain runs at a third of the instruction's rate; three run at nearly all of
// it. Streams two and three start from zero, and the state after all three is
// shift(shift(c0) ^ c1) ^ c2, each shift moving a state past BLOCK bytes.
template <std::size_t BLOCK>
SIG_ALWAYS_INLINE auto crc32c_three_way(uint64_t& c, const uint8_t*& p, std::size_t& len) noexcept -> void
{
  if (len < 3 * BLOCK)
  {
    return;
  }
  constexpr const auto& shift = CRC32C_SHIFT<BLOCK>;
  do
  {
    uint64_t c1 = 0;
    uint64_t c2 = 0;
    for (std::size_t i = 0; i < BLOCK; i += 8)
    {
      uint64_t v0 = 0;
      uint64_t v1 = 0;
      uint64_t v2 = 0;
      std::memcpy(&v0, p + i, 8);
      std::memcpy(&v1, p + BLOCK + i, 8);
      std::memcpy(&v2, p + 2 * BLOCK + i, 8);
      c = _mm_crc32_u64(c, v0);
      c1 = _mm_crc32_u64(c1, v1);
      c2 = _mm_crc32_u64(c2, v2);
    }
    c = shift(shift(static_cast<uint32_t>(c)) ^ static_cast<uint32_t>(c1)) ^ static_cast<uint32_t>(c2);
    p += 3 * BLOCK;
    len -= 3 * BLOCK;
  } while (len >= 3 * BLOCK);
}

// Castagnoli CRC-32C using the dedicated SSE4.2 CRC32 instruction: three
// interleaved streams down to 384-byte stretches, then one.
inline auto crc32c_sse42(uint32_t state, const uint8_t* p, std::size_t len) noexcept -> uint32_t
{
  uint64_t c = state;
  crc32c_three_way<1024>(c, p, len);
  crc32c_three_way<128>(c, p, len);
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
