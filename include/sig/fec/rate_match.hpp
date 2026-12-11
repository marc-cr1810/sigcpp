// SPDX-License-Identifier: MIT OR Apache-2.0
//
// LTE turbo rate matching and dematching, 3GPP TS 36.212 clause 5.1.4.1.
//
// The turbo encoder emits a fixed rate-1/3 codeword. Rate matching is what
// turns that into the arbitrary number of bits a transport block actually gets
// on the air: the three streams are sub-block interleaved, collected into a
// circular buffer, and read out from a redundancy-version-dependent starting
// point, wrapping to repeat or stopping early to puncture. Without it the codec
// cannot talk to a real LTE link, and HARQ -- where each retransmission reads
// the same buffer from a different offset -- has nowhere to live.
//
// Every formula here was taken from the clause text of TS 36.212 and
// independently cross-checked against a published MATLAB reference
// implementation of the same clause. The places where a mistake would be
// invisible to a round-trip test through this library alone -- the
// inter-column permutation table, the stream-2 permutation's `+ 1`, the
// starting-point formula, and the tail-bit distribution -- are called out
// where they appear.

#pragma once

#include <sig/core/buffer.hpp>
#include <sig/core/config.hpp>
#include <sig/core/error.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace sig
{

// Inter-column permutation pattern, TS 36.212 Table 5.1.4-1: P(j) is the
// original column position of the j-th permuted column.
//
// Written out as the table gives it rather than generated, so it can be read
// against the standard; the assertion below then pins the structure the table
// happens to have. A transcription slip that preserved the permutation property
// -- and most single-digit slips here do -- would pass every self-consistency
// check this library could run on itself, which is the same trap the QPP
// parameter table fell into.
inline constexpr std::array<uint8_t, 32> SUBBLOCK_PERMUTATION = {
    0,  16, 8,  24, 4,  20, 12, 28, 2,  18, 10, 26, 6,  22, 14, 30,
    1,  17, 9,  25, 5,  21, 13, 29, 3,  19, 11, 27, 7,  23, 15, 31};

// The table is exactly the 5-bit bit-reversal permutation.
consteval auto subblock_permutation_is_bit_reversal() noexcept -> bool
{
  for (std::size_t j = 0; j < SUBBLOCK_PERMUTATION.size(); ++j)
  {
    std::size_t reversed = 0;
    for (std::size_t b = 0; b < 5; ++b)
    {
      reversed = (reversed << 1U) | ((j >> b) & 1U);
    }
    if (SUBBLOCK_PERMUTATION[j] != reversed)
    {
      return false;
    }
  }
  return true;
}
static_assert(subblock_permutation_is_bit_reversal(),
              "TS 36.212 Table 5.1.4-1 is the 5-bit bit-reversal permutation; a mismatch here is a typo "
              "in SUBBLOCK_PERMUTATION");

// LTE turbo rate matcher for one code block.
//
// Both directions are driven by a single precomputed map from circular-buffer
// position to a position in this library's rate-1/3 codeword layout (`-1`
// marking a dummy bit), so matching and dematching cannot drift apart: they
// walk the identical sequence of positions in opposite directions.
class lte_rate_matcher_t
{
public:
  // Columns of the sub-block interleaver matrix, TS 36.212 5.1.4.1.1 step (1).
  static constexpr std::size_t COLUMNS = 32;

  // Trellis-termination bits in the rate-1/3 codeword, six per constituent.
  static constexpr std::size_t TAIL_BITS = 12;

  // Bits the turbo encoder appends to each of the three streams for
  // termination, so each stream is D = K + 4 long.
  static constexpr std::size_t STREAM_TAIL = 4;

  static constexpr std::size_t NUM_STREAMS = 3;

  lte_rate_matcher_t() noexcept = default;

  explicit lte_rate_matcher_t(std::size_t block_size) noexcept { sig::detail::check_constructor_settings(configure(block_size)); }

  // `block_size` is K, the number of information bits -- the same K the turbo
  // encoder and decoder are configured with. Any K is accepted, not only the
  // 188 standard ones, since the sub-block interleaver does not depend on the
  // QPP table.
  [[nodiscard]] auto configure(std::size_t block_size) noexcept -> result_t<void>
  {
    m_valid = false;
    if (block_size == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    const std::size_t k = block_size;
    const std::size_t d = k + STREAM_TAIL;
    // Step (2): the smallest R with D <= R * C.
    const std::size_t rows = (d + COLUMNS - 1) / COLUMNS;
    const std::size_t k_pi = rows * COLUMNS;
    const std::size_t n_d = k_pi - d;
    const std::size_t k_w = NUM_STREAMS * k_pi;

    if (!m_map.resize(k_w))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    m_block_size = k;
    m_rows = rows;
    m_k_pi = k_pi;
    m_buffer_size = k_w;

    build_map(k, n_d);
    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool { return m_valid; }

  // K, the information block size.
  [[nodiscard]] auto block_size() const noexcept -> std::size_t { return m_block_size; }

  // D = K + 4, the length of each of the three sub-block interleaver inputs.
  [[nodiscard]] auto stream_size() const noexcept -> std::size_t { return m_block_size + STREAM_TAIL; }

  // R_subblock, the interleaver's row count. The starting point k_0 is a
  // multiple of it, which is why retransmissions land on column boundaries.
  [[nodiscard]] auto rows() const noexcept -> std::size_t { return m_rows; }

  // K_Pi = R_subblock * 32.
  [[nodiscard]] auto interleaved_size() const noexcept -> std::size_t { return m_k_pi; }

  // K_w = 3 * K_Pi, the full circular buffer length, dummy bits included.
  [[nodiscard]] auto buffer_size() const noexcept -> std::size_t { return m_buffer_size; }

  // Bits in the rate-1/3 codeword this matcher reads from: 3K + 12.
  [[nodiscard]] auto coded_size() const noexcept -> std::size_t
  {
    return NUM_STREAMS * m_block_size + TAIL_BITS;
  }

  // Real (non-dummy) bits in the circular buffer: 3 * (K + 4). Reading exactly
  // this many bits from rv 0 transmits the whole codeword once.
  [[nodiscard]] auto payload_size() const noexcept -> std::size_t
  {
    return NUM_STREAMS * stream_size();
  }

  // The starting point k_0, TS 36.212 5.1.4.1.2.
  //
  // `soft_buffer` is N_cb: pass 0 for the unlimited-buffer case, where
  // N_cb = K_w. For limited buffer rate matching the caller computes
  // floor(N_IR / C) itself, since N_IR and C are transport-block properties
  // this class cannot see.
  [[nodiscard]] auto starting_point(std::size_t rv_idx, std::size_t soft_buffer = 0) const noexcept -> std::size_t
  {
    const std::size_t n_cb = effective_buffer(soft_buffer);
    const std::size_t denom = 8 * m_rows;
    const std::size_t ceil_term = (n_cb + denom - 1) / denom;
    return m_rows * (2 * ceil_term * rv_idx + 2);
  }

  // Rate matching: read `out.size()` bits from the circular buffer starting at
  // k_0(rv_idx), skipping dummy bits and wrapping at N_cb. `out` shorter than
  // the payload punctures; longer repeats.
  [[nodiscard]] auto match(
      std::span<const uint8_t> coded,
      std::span<uint8_t> out,
      std::size_t rv_idx = 0,
      std::size_t soft_buffer = 0) noexcept -> result_t<void>
  {
    if (coded.size() < coded_size())
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    const auto walk = prepare(out.size(), rv_idx, soft_buffer);
    if (!walk)
    {
      return std::unexpected(walk.error());
    }
    const std::size_t k_0 = walk->first;
    const std::size_t n_cb = walk->second;
    std::size_t written = 0;
    for (std::size_t j = 0; written < out.size(); ++j)
    {
      const int32_t pos = m_map[(k_0 + j) % n_cb];
      if (pos >= 0)
      {
        out[written] = coded[static_cast<std::size_t>(pos)];
        ++written;
      }
    }
    return {};
  }

  // Rate dematching: scatter received soft values back to the rate-1/3 LLR
  // layout the turbo decoder reads, walking the same positions `match` wrote.
  //
  // Punctured positions are left at zero, the neutral LLR, and repeated
  // positions accumulate -- which is the correct soft combining for a
  // repetition, and, with `combine_e::accumulate` and the same buffer reused, for HARQ
  // across redundancy versions.
  [[nodiscard]] auto dematch(
      std::span<const float> received,
      std::span<float> llrs_out,
      std::size_t rv_idx = 0,
      std::size_t soft_buffer = 0,
      combine_e combine = combine_e::overwrite) noexcept -> result_t<void>
  {
    if (llrs_out.size() < coded_size())
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    const auto walk = prepare(received.size(), rv_idx, soft_buffer);
    if (!walk)
    {
      return std::unexpected(walk.error());
    }
    if (combine == combine_e::overwrite)
    {
      std::fill_n(llrs_out.data(), coded_size(), 0.0f);
    }
    const std::size_t k_0 = walk->first;
    const std::size_t n_cb = walk->second;
    std::size_t read = 0;
    for (std::size_t j = 0; read < received.size(); ++j)
    {
      const int32_t pos = m_map[(k_0 + j) % n_cb];
      if (pos >= 0)
      {
        llrs_out[static_cast<std::size_t>(pos)] += received[read];
        ++read;
      }
    }
    return {};
  }

  // Circular-buffer position `p` reads codeword position `map()[p]`, or is a
  // dummy bit when that is negative. Exposed for testing and for callers
  // building their own HARQ buffer management.
  [[nodiscard]] auto map() const noexcept -> std::span<const int32_t>
  {
    return std::span<const int32_t>{m_map.data(), m_buffer_size};
  }

private:
  [[nodiscard]] auto effective_buffer(std::size_t soft_buffer) const noexcept -> std::size_t
  {
    return (soft_buffer == 0 || soft_buffer > m_buffer_size) ? m_buffer_size : soft_buffer;
  }

  // Shared argument checking for both directions. Returns (k_0, N_cb).
  [[nodiscard]] auto prepare(std::size_t out_size, std::size_t rv_idx, std::size_t soft_buffer) const noexcept
      -> result_t<std::pair<std::size_t, std::size_t>>
  {
    if (!m_valid || rv_idx > 3)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t n_cb = effective_buffer(soft_buffer);
    if (out_size > 0)
    {
      // A window holding no real bits would spin forever below. It cannot
      // happen for a buffer this class built, but the check costs one pass and
      // turns a hang into an error if N_cb is ever made small enough to matter.
      bool any = false;
      for (std::size_t p = 0; p < n_cb && !any; ++p)
      {
        any = m_map[p] >= 0;
      }
      if (!any)
      {
        return std::unexpected(error_e::invalid_argument);
      }
    }
    return std::pair<std::size_t, std::size_t>{starting_point(rv_idx, soft_buffer) % n_cb, n_cb};
  }

  // Build the circular-buffer position map once, following 5.1.4.1.1 and
  // 5.1.4.1.2 in order.
  auto build_map(std::size_t k, std::size_t n_d) noexcept -> void
  {
    const std::size_t rows = m_rows;
    const std::size_t k_pi = m_k_pi;

    // Where d^(i)_j lives in the rate-1/3 codeword. For j < K the encoder
    // interleaves the three streams as (systematic, parity 1, parity 2)
    // triplets; the last four of each stream are termination bits, distributed
    // across the streams by TS 36.212 5.1.3.2.2.
    //
    // This encoder emits tail_1 as (x_K, z_K, x_K+1, z_K+1, x_K+2, z_K+2) at
    // 3K.., and tail_2 as the primed sequence at 3K+6.., so the clause's
    //   d^(0): x_K,    z_K+1,  x'_K,    z'_K+1
    //   d^(1): z_K,    x_K+2,  z'_K,    x'_K+2
    //   d^(2): x_K+1,  z_K+2,  x'_K+1,  z'_K+2
    // becomes the offsets below. Getting this wrong still round-trips through
    // this library -- it is a consistent relabelling of four bits per stream --
    // and only shows up against another implementation.
    const std::size_t t1 = NUM_STREAMS * k;
    const std::size_t t2 = t1 + 6;
    const std::array<std::array<std::size_t, STREAM_TAIL>, NUM_STREAMS> tail_pos{{
        {t1 + 0, t1 + 3, t2 + 0, t2 + 3},
        {t1 + 1, t1 + 4, t2 + 1, t2 + 4},
        {t1 + 2, t1 + 5, t2 + 2, t2 + 5},
    }};

    const auto stream_pos = [&](std::size_t stream, std::size_t j) noexcept -> int32_t
    {
      if (j < k)
      {
        return static_cast<int32_t>(NUM_STREAMS * j + stream);
      }
      return static_cast<int32_t>(tail_pos[stream][j - k]);
    };

    // y^(i)_p, with the N_D dummy bits ahead of the data (step (3)).
    const auto y = [&](std::size_t stream, std::size_t p) noexcept -> int32_t
    {
      return p < n_d ? int32_t{-1} : stream_pos(stream, p - n_d);
    };

    for (std::size_t p = 0; p < m_buffer_size; ++p)
    {
      m_map[p] = -1;
    }

    // Streams 0 and 1: permute the columns, then read out column by column, so
    // output index j * R + r is the entry at permuted column j, row r.
    for (std::size_t stream = 0; stream < 2; ++stream)
    {
      for (std::size_t col = 0; col < COLUMNS; ++col)
      {
        const std::size_t src_col = SUBBLOCK_PERMUTATION[col];
        for (std::size_t row = 0; row < rows; ++row)
        {
          const int32_t pos = y(stream, src_col + row * COLUMNS);
          const std::size_t v_index = col * rows + row;
          // Bit collection: v^(0) fills the first K_Pi, v^(1) the even offsets
          // after it.
          m_map[stream == 0 ? v_index : (k_pi + 2 * v_index)] = pos;
        }
      }
    }

    // Stream 2 uses the closed-form permutation instead, which is not the same
    // as the column read-out: the trailing `+ 1` rotates it by one position.
    for (std::size_t v_index = 0; v_index < k_pi; ++v_index)
    {
      const std::size_t pi =
          (static_cast<std::size_t>(SUBBLOCK_PERMUTATION[v_index / rows]) + COLUMNS * (v_index % rows) + 1) % k_pi;
      m_map[k_pi + 2 * v_index + 1] = y(2, pi);
    }

  }

  aligned_buffer_t<int32_t> m_map;
  std::size_t m_block_size = 0;
  std::size_t m_rows = 0;
  std::size_t m_k_pi = 0;
  std::size_t m_buffer_size = 0;
  bool m_valid = false;
};

}  // namespace sig
