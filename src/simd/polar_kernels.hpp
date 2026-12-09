// SPDX-License-Identifier: MIT
#pragma once

// Shared Fast-SSCL polar decoder micro-kernels.
//
// These loops are written as plain data-parallel C++ rather than intrinsics: the
// header is included by every per-ISA translation unit, so each target compiles
// its own vectorized copy under its own `-m` flags (SSE4.1 / AVX2 / AVX-512 /
// NEON) with no duplicated intrinsic code to maintain. Internal linkage keeps a
// wider copy from ever being linked into a narrower code path.
//
// `polar_decoder_t` pads every tree level to at least 16 elements, which lets
// the butterfly kernels run a full vector even on the tiny levels near the
// leaves (`half` = 1, 2, 4): the caller passes `count >= half` lanes and ignores
// whatever lands in the padding.

#include "simd/target_table.hpp"

#include <bit>
#include <cstddef>
#include <cstring>
#include <cstdint>

namespace sig::simd::detail
{

namespace
{

constexpr uint32_t POLAR_SIGN_BIT = 0x80000000U;

// Min-sum check-node update: child[j] = sign(a * b) * min(|a|, |b|).
inline auto polar_f_minsum_generic(
    const float* parent,
    float* child,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  for (std::size_t j = 0; j < count; ++j)
  {
    const uint32_t a = std::bit_cast<uint32_t>(parent[j]);
    const uint32_t b = std::bit_cast<uint32_t>(parent[j + half]);
    const float ma = std::bit_cast<float>(a & ~POLAR_SIGN_BIT);
    const float mb = std::bit_cast<float>(b & ~POLAR_SIGN_BIT);
    const float m = (ma < mb) ? ma : mb;
    child[j] = std::bit_cast<float>(std::bit_cast<uint32_t>(m) | ((a ^ b) & POLAR_SIGN_BIT));
  }
}

// Variable-node update plus left partial-sum write-back:
// parent_psum[j] = left_psum[j], child[j] = (-1)^left_psum[j] * parent[j] + parent[j + half].
inline auto polar_g_step_generic(
    const float* parent,
    const uint8_t* left_psum,
    float* child,
    uint8_t* parent_psum,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  for (std::size_t j = 0; j < count; ++j)
  {
    const uint8_t vl = left_psum[j];
    parent_psum[j] = vl;
    const uint32_t p = std::bit_cast<uint32_t>(parent[j]);
    const uint32_t flip = (vl != 0U) ? POLAR_SIGN_BIT : 0U;
    child[j] = std::bit_cast<float>(p ^ flip) + parent[j + half];
  }
}

// Rate-0 / Repetition node path-metric penalties:
// p0 = sum of max(0, -llr) (cost of deciding all-zero), p1 = sum of max(0, +llr).
// Eight independent accumulators keep the reduction vectorizable and the result
// bit-identical across runs on a given target.
inline auto polar_node_metrics_generic(
    const float* llr,
    std::size_t len,
    float* p0_out,
    float* p1_out) noexcept -> void
{
  float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  std::size_t j = 0;
  for (; j + 8 <= len; j += 8)
  {
    for (std::size_t k = 0; k < 8; ++k)
    {
      const float v = llr[j + k];
      acc0[k] += (v < 0.0f) ? -v : 0.0f;
      acc1[k] += (v > 0.0f) ? v : 0.0f;
    }
  }

  float p0 = 0.0f;
  float p1 = 0.0f;
  for (std::size_t k = 0; k < 8; ++k)
  {
    p0 += acc0[k];
    p1 += acc1[k];
  }
  for (; j < len; ++j)
  {
    const float v = llr[j];
    p0 += (v < 0.0f) ? -v : 0.0f;
    p1 += (v > 0.0f) ? v : 0.0f;
  }

  *p0_out = p0;
  *p1_out = p1;
}

// Rate-1 / SPC node hard decision: psum[j] = signbit(llr[j]), mag[j] = |llr[j]|.
// Returns the XOR parity of the hard-decided bits.
inline auto polar_hard_decide_generic(
    const float* llr,
    uint8_t* psum,
    float* mag,
    std::size_t len) noexcept -> uint32_t
{
  uint32_t ones = 0U;
  for (std::size_t j = 0; j < len; ++j)
  {
    const uint32_t w = std::bit_cast<uint32_t>(llr[j]);
    const uint32_t b = w >> 31;
    psum[j] = static_cast<uint8_t>(b);
    mag[j] = std::bit_cast<float>(w & ~POLAR_SIGN_BIT);
    ones += b;
  }
  return ones & 1U;
}

// Partial-sum combine: parent[j] ^= child[j], parent[j + half] = child[j].
inline auto polar_psum_combine_generic(
    const uint8_t* child,
    uint8_t* parent,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  for (std::size_t j = 0; j < count; ++j)
  {
    const uint8_t vr = child[j];
    parent[j] = static_cast<uint8_t>(parent[j] ^ vr);
    parent[j + half] = vr;
  }
}

// In-place Arikan transform `F^{\otimes log2(n)}` on 0/1 bytes (n a power of two).
//
// The first three stages (`half` = 1, 2, 4) couple only bytes inside one 64-bit
// word, so they collapse into three shift-and-mask XORs per word instead of
// `1.5 * n` individual byte butterflies. The remaining stages are plain block
// XORs, which vectorize.
inline auto polar_transform_bytes_generic(uint8_t* bits, std::size_t n) noexcept -> void
{
  std::size_t half = 1;

  if constexpr (std::endian::native == std::endian::little)
  {
    if (n >= 8)
    {
      constexpr uint64_t M1 = 0x00FF00FF00FF00FFULL;
      constexpr uint64_t M2 = 0x0000FFFF0000FFFFULL;
      constexpr uint64_t M4 = 0x00000000FFFFFFFFULL;
      for (std::size_t i = 0; i < n; i += 8)
      {
        uint64_t w = 0;
        std::memcpy(&w, bits + i, sizeof(w));
        w ^= (w >> 8) & M1;
        w ^= (w >> 16) & M2;
        w ^= (w >> 32) & M4;
        std::memcpy(bits + i, &w, sizeof(w));
      }
      half = 8;
    }
  }

  for (; half < n; half <<= 1)
  {
    const std::size_t step = half << 1;
    for (std::size_t base = 0; base < n; base += step)
    {
      uint8_t* lo = bits + base;
      const uint8_t* hi = lo + half;
      for (std::size_t j = 0; j < half; ++j)
      {
        lo[j] = static_cast<uint8_t>(lo[j] ^ hi[j]);
      }
    }
  }
}

} // namespace

} // namespace sig::simd::detail
