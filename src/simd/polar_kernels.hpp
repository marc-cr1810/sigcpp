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

#include <sig/core/types.hpp>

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

// ---- Inter-frame batch kernels ---------------------------------------------
//
// The batch decoder stores `batch` independent codewords interleaved, so element
// `j` of frame `b` sits at `j * batch + b`. Lane `b` of every vector operation
// therefore belongs to codeword `b`: even a one-element tree node is a full
// vector, and the butterflies above need no batch-specific kernel at all (they
// are the single-frame ones called with `half * batch`).

// Hard decision over a whole interleaved node: psum[i] = signbit(llr[i]).
inline auto polar_batch_hard_generic(
    const float* llr,
    uint8_t* psum,
    std::size_t count) noexcept -> void
{
  for (std::size_t i = 0; i < count; ++i)
  {
    psum[i] = static_cast<uint8_t>(std::bit_cast<uint32_t>(llr[i]) >> 31);
  }
}

// Per-frame LLR sum over an interleaved node. For a Repetition node under SC the
// sign of this sum is the decision, since `p1 - p0 = sum_j llr[j]`.
//
// The lane loops here and in the SPC kernel below are specialized on the batch
// width and carry `#pragma omp simd`: at a runtime trip count of eight GCC
// peels and partly scalarizes them, which on these short loops costs more than
// the vector work itself.
template <std::size_t Batch>
inline auto polar_batch_llr_sum_width(
    const float* llr,
    std::size_t len,
    float* sums) noexcept -> void
{
  alignas(64) float acc[Batch];
#pragma omp simd
  for (std::size_t b = 0; b < Batch; ++b)
  {
    acc[b] = 0.0f;
  }
  for (std::size_t j = 0; j < len; ++j)
  {
    const float* row = llr + j * Batch;
#pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      acc[b] += row[b];
    }
  }
#pragma omp simd
  for (std::size_t b = 0; b < Batch; ++b)
  {
    sums[b] = acc[b];
  }
}

inline auto polar_batch_llr_sum_generic(
    const float* llr,
    std::size_t len,
    std::size_t batch,
    float* sums) noexcept -> void
{
  if (batch == 8)
  {
    polar_batch_llr_sum_width<8>(llr, len, sums);
    return;
  }
  for (std::size_t b = 0; b < batch; ++b)
  {
    sums[b] = 0.0f;
  }
  for (std::size_t j = 0; j < len; ++j)
  {
    const float* row = llr + j * batch;
    for (std::size_t b = 0; b < batch; ++b)
    {
      sums[b] += row[b];
    }
  }
}

// Single-parity-check node over an interleaved batch: hard decisions plus, for
// each frame, the parity of those decisions and the index of its least reliable
// position. The arg-min is written branchlessly so the lane loop stays a vector.
template <std::size_t Batch>
inline auto polar_batch_spc_width(
    const float* llr,
    uint8_t* psum,
    std::size_t len,
    uint8_t* parity,
    uint32_t* argmin) noexcept -> void
{
  alignas(64) float minmag[Batch];
  alignas(64) uint32_t best[Batch];
  alignas(64) uint32_t par[Batch];
#pragma omp simd
  for (std::size_t b = 0; b < Batch; ++b)
  {
    minmag[b] = 3.0e38f;
    best[b] = 0U;
    par[b] = 0U;
  }

  for (std::size_t j = 0; j < len; ++j)
  {
    const float* row = llr + j * Batch;
    uint8_t* prow = psum + j * Batch;
#pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      const uint32_t w = std::bit_cast<uint32_t>(row[b]);
      const uint32_t bit = w >> 31;
      prow[b] = static_cast<uint8_t>(bit);
      par[b] ^= bit;
      const float m = std::bit_cast<float>(w & ~POLAR_SIGN_BIT);
      const bool lower = m < minmag[b];
      minmag[b] = lower ? m : minmag[b];
      best[b] = lower ? static_cast<uint32_t>(j) : best[b];
    }
  }

#pragma omp simd
  for (std::size_t b = 0; b < Batch; ++b)
  {
    parity[b] = static_cast<uint8_t>(par[b]);
    argmin[b] = best[b];
  }
}

inline auto polar_batch_spc_generic(
    const float* llr,
    uint8_t* psum,
    std::size_t len,
    std::size_t batch,
    uint8_t* parity,
    uint32_t* argmin) noexcept -> void
{
  if (batch == 8)
  {
    polar_batch_spc_width<8>(llr, psum, len, parity, argmin);
    return;
  }

  constexpr std::size_t MAX_LANES = 16;
  float minmag[MAX_LANES];
  for (std::size_t b = 0; b < batch; ++b)
  {
    minmag[b] = 3.0e38f;
    argmin[b] = 0U;
    parity[b] = 0U;
  }
  for (std::size_t j = 0; j < len; ++j)
  {
    const float* row = llr + j * batch;
    uint8_t* prow = psum + j * batch;
    for (std::size_t b = 0; b < batch; ++b)
    {
      const uint32_t w = std::bit_cast<uint32_t>(row[b]);
      const auto bit = static_cast<uint8_t>(w >> 31);
      prow[b] = bit;
      parity[b] = static_cast<uint8_t>(parity[b] ^ bit);
      const float m = std::bit_cast<float>(w & ~POLAR_SIGN_BIT);
      const bool lower = m < minmag[b];
      minmag[b] = lower ? m : minmag[b];
      argmin[b] = lower ? static_cast<uint32_t>(j) : argmin[b];
    }
  }
}

// Interleave `rows` frames of `n` LLRs into the batch layout, transposing
// `rows x n` into `n x batch`. Lanes at or past `rows` are zeroed, which is a
// legal (maximally uncertain) LLR, so a short tail group needs no branches
// anywhere in the tree below. A NaN LLR becomes 0 too, an erasure: done here,
// where every value passes through a register anyway, it costs no extra pass.
// `j_begin` lets a vectorized override finish its tail here without
// recomputing addresses.
inline auto polar_batch_interleave_generic(
    const float* src,
    std::size_t src_stride,
    float* dst,
    std::size_t j_begin,
    std::size_t n,
    std::size_t batch,
    std::size_t rows) noexcept -> void
{
  for (std::size_t j = j_begin; j < n; ++j)
  {
    float* out = dst + j * batch;
    for (std::size_t b = 0; b < rows; ++b)
    {
      out[b] = ::sig::detail::nan_to_zero(src[b * src_stride + j]);
    }
    for (std::size_t b = rows; b < batch; ++b)
    {
      out[b] = 0.0f;
    }
  }
}

// Arikan transform over an interleaved batch. In this layout a butterfly stage
// is a XOR over `len * batch` contiguous bytes, so one pass transforms every
// frame in the group at full vector width -- including the `len == 1` stage,
// which is `batch` wide rather than scalar.
inline auto polar_batch_transform_generic(
    uint8_t* bits,
    std::size_t n,
    std::size_t batch) noexcept -> void
{
  for (std::size_t len = 1; len < n; len <<= 1)
  {
    const std::size_t span = len * batch;
    for (std::size_t i = 0; i < n; i += 2 * len)
    {
      uint8_t* lo = bits + i * batch;
      const uint8_t* hi = lo + span;
      for (std::size_t j = 0; j < span; ++j)
      {
        lo[j] = static_cast<uint8_t>(lo[j] ^ hi[j]);
      }
    }
  }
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
