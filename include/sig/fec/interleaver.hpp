// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <type_traits>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"

namespace sig
{

// Compile-time fixed-dimension matrix block interleaver (write row-wise, read column-wise).
// Works with unpacked bits (`uint8_t`), soft LLRs (`llr8_t`, `float`), or IQ symbols.
template <std::size_t Rows, std::size_t Cols>
class static_block_interleaver_t
{
  static_assert(Rows > 0 && Cols > 0, "static_block_interleaver_t dimensions must be positive");

public:
  static constexpr std::size_t SIZE = Rows * Cols;

  [[nodiscard]] static constexpr auto size() noexcept -> std::size_t
  {
    return SIZE;
  }

  template <typename T>
  [[nodiscard]] static constexpr auto interleave(
      std::type_identity_t<std::span<const T>> in,
      std::span<T> out) noexcept -> result_t<std::size_t>
  {
    if (in.size() < SIZE || out.size() < SIZE)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    if (in.data() == out.data())
    {
      return std::unexpected(error_e::invalid_argument);
    }
    std::size_t k = 0;
    for (std::size_t c = 0; c < Cols; ++c)
    {
      for (std::size_t r = 0; r < Rows; ++r)
      {
        out[k++] = in[r * Cols + c];
      }
    }
    return SIZE;
  }

  template <typename T>
  [[nodiscard]] static constexpr auto deinterleave(
      std::type_identity_t<std::span<const T>> in,
      std::span<T> out) noexcept -> result_t<std::size_t>
  {
    if (in.size() < SIZE || out.size() < SIZE)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    if (in.data() == out.data())
    {
      return std::unexpected(error_e::invalid_argument);
    }
    std::size_t k = 0;
    for (std::size_t c = 0; c < Cols; ++c)
    {
      for (std::size_t r = 0; r < Rows; ++r)
      {
        out[r * Cols + c] = in[k++];
      }
    }
    return SIZE;
  }
};

// Runtime-dimensioned zero-heap matrix block interleaver (`rows * cols` elements per block).
class block_interleaver_t
{
public:
  constexpr block_interleaver_t() noexcept = default;

  constexpr block_interleaver_t(std::size_t rows, std::size_t cols) noexcept
  {
    (void)configure(rows, cols);
  }

  constexpr auto configure(std::size_t rows, std::size_t cols) noexcept -> result_t<void>
  {
    if (rows == 0 || cols == 0)
    {
      m_rows = 0;
      m_cols = 0;
      return std::unexpected(error_e::invalid_size);
    }
    m_rows = rows;
    m_cols = cols;
    return {};
  }

  [[nodiscard]] constexpr auto valid() const noexcept -> bool
  {
    return m_rows > 0 && m_cols > 0;
  }

  [[nodiscard]] constexpr auto rows() const noexcept -> std::size_t
  {
    return m_rows;
  }

  [[nodiscard]] constexpr auto cols() const noexcept -> std::size_t
  {
    return m_cols;
  }

  [[nodiscard]] constexpr auto block_size() const noexcept -> std::size_t
  {
    return m_rows * m_cols;
  }

  template <typename T>
  [[nodiscard]] constexpr auto interleave(
      std::type_identity_t<std::span<const T>> in,
      std::span<T> out) const noexcept -> result_t<std::size_t>
  {
    const std::size_t blk = block_size();
    if (blk == 0)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (in.size() < blk || out.size() < blk)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    if (in.data() == out.data())
    {
      return std::unexpected(error_e::invalid_argument);
    }
    std::size_t k = 0;
    for (std::size_t c = 0; c < m_cols; ++c)
    {
      for (std::size_t r = 0; r < m_rows; ++r)
      {
        out[k++] = in[r * m_cols + c];
      }
    }
    return blk;
  }

  template <typename T>
  [[nodiscard]] constexpr auto deinterleave(
      std::type_identity_t<std::span<const T>> in,
      std::span<T> out) const noexcept -> result_t<std::size_t>
  {
    const std::size_t blk = block_size();
    if (blk == 0)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (in.size() < blk || out.size() < blk)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    if (in.data() == out.data())
    {
      return std::unexpected(error_e::invalid_argument);
    }
    std::size_t k = 0;
    for (std::size_t c = 0; c < m_cols; ++c)
    {
      for (std::size_t r = 0; r < m_rows; ++r)
      {
        out[r * m_cols + c] = in[k++];
      }
    }
    return blk;
  }

private:
  std::size_t m_rows = 0;
  std::size_t m_cols = 0;
};

#if SIG_HOSTED

// Forney / Ramsey streaming triangular convolutional interleaver & deinterleaver
// (used in DVB-S/C/T outer Reed-Solomon framing, e.g. B = 12 branches, M = 17).
//
// Interleaver branch `b` in [0, B) applies FIFO delay `b * M` symbols;
// Deinterleaver branch `b` applies complementary delay `(B - 1 - b) * M` symbols,
// yielding a constant end-to-end delay of `B * (B - 1) * M` symbols across all branches!
template <typename T>
class convolutional_interleaver_t
{
public:
  convolutional_interleaver_t() noexcept = default;

  convolutional_interleaver_t(std::size_t branches, std::size_t slope, bool is_deinterleaver = false) noexcept
  {
    (void)configure(branches, slope, is_deinterleaver);
  }

  [[nodiscard]] auto configure(std::size_t branches, std::size_t slope, bool is_deinterleaver = false) noexcept -> result_t<void>
  {
    m_valid = false;
    if (branches == 0 || slope == 0)
    {
      return std::unexpected(error_e::invalid_size);
    }
    m_branches = branches;
    m_slope = slope;
    m_deinterleave = is_deinterleaver;

    if (!m_offsets.resize(branches) || !m_lengths.resize(branches) || !m_heads.resize(branches, 0))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    std::size_t total_fifo = 0;
    for (std::size_t b = 0; b < branches; ++b)
    {
      const std::size_t delay = is_deinterleaver ? ((branches - 1 - b) * slope) : (b * slope);
      m_offsets[b] = total_fifo;
      m_lengths[b] = delay;
      total_fifo += delay;
    }

    if (total_fifo > 0 && !m_fifo.resize(total_fifo, T{}))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    m_commutator = 0;
    m_valid = true;
    return {};
  }

  auto reset(const T& fill_val = T{}) noexcept -> void
  {
    m_fifo.fill(fill_val);
    m_heads.fill(0);
    m_commutator = 0;
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  // Total end-to-end latency (in symbols) of a matched interleaver + deinterleaver pair.
  [[nodiscard]] auto pair_delay() const noexcept -> std::size_t
  {
    return m_branches * (m_branches - 1) * m_slope;
  }

  [[nodiscard]] auto step(const T& x) noexcept -> T
  {
    const std::size_t b = m_commutator;
    m_commutator = (b + 1 == m_branches) ? 0 : (b + 1);
    const std::size_t len = m_lengths[b];
    if (len == 0)
    {
      return x;
    }
    T* line = m_fifo.data() + m_offsets[b];
    const std::size_t h = m_heads[b];
    const T out = line[h];
    line[h] = x;
    m_heads[b] = (h + 1 == len) ? 0 : (h + 1);
    return out;
  }

  auto process(std::span<const T> in, std::span<T> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    for (std::size_t i = 0; i < n; ++i)
    {
      out[i] = step(in[i]);
    }
    return n;
  }

private:
  aligned_buffer_t<T> m_fifo;
  aligned_buffer_t<std::size_t> m_offsets;
  aligned_buffer_t<std::size_t> m_lengths;
  aligned_buffer_t<std::size_t> m_heads;
  std::size_t m_branches = 0;
  std::size_t m_slope = 0;
  std::size_t m_commutator = 0;
  bool m_deinterleave = false;
  bool m_valid = false;
};

struct qpp_params_t
{
  std::size_t block_size = 0;
  uint32_t f1 = 0;
  uint32_t f2 = 0;
};

// Look up standard 3GPP TS 36.212 Table 5.1.3-3 contention-free QPP parameters.
//
// This is a SUBSET of the standard's 188 block sizes: the 24 values of K in
// [40, 6144] that callers ask for most. `configure(K, f1, f2)` takes explicit
// parameters for any other size.
//
// Every (f1, f2) here is pinned to the published table by
// `tests/fec_modern_test.cpp`. The bijection check in `qpp_interleaver_t`
// cannot police these values: a wrong-but-coprime (f1, f2) still permutes
// [0, K), so encode-then-decode round-trips in this library keep passing while
// interop with a standards-compliant peer silently breaks. Any edit to the
// table has to be checked against the specification, not against our tests
// passing.
[[nodiscard]] constexpr auto lookup_lte_qpp(std::size_t k) noexcept -> result_t<qpp_params_t>
{
  constexpr std::array<qpp_params_t, 24> TABLE = {{
      {40, 3, 10},     {48, 7, 12},     {56, 19, 42},    {64, 7, 16},
      {72, 7, 18},     {80, 11, 20},    {88, 5, 22},     {96, 11, 24},
      {104, 7, 26},    {112, 41, 84},   {120, 103, 90},  {128, 15, 32},
      {192, 23, 48},   {256, 15, 32},   {320, 21, 120},  {384, 23, 48},
      {512, 31, 64},   {768, 217, 48},  {1024, 31, 64},  {1536, 71, 48},
      {2048, 31, 64},  {3072, 47, 96},  {4096, 31, 64},  {6144, 263, 480},
  }};
  for (const auto& entry : TABLE)
  {
    if (entry.block_size == k)
    {
      return entry;
    }
  }
  return std::unexpected(error_e::invalid_argument);
}

// 3GPP LTE contention-free Quadratic Permutation Polynomial (QPP) interleaver:
//   out[i] = in[pi(i)],  where pi(i) = (f1 * i + f2 * i^2) mod K.
//
// Validates at `configure()` time that `pi` is a strict bijection on [0, K),
// and precomputes the permutation table once so `interleave` / `deinterleave`
// execute in O(K) with zero heap allocations.
class qpp_interleaver_t
{
public:
  qpp_interleaver_t() noexcept = default;

  explicit qpp_interleaver_t(std::size_t lte_block_size) noexcept
  {
    (void)configure_lte(lte_block_size);
  }

  qpp_interleaver_t(std::size_t block_size, uint32_t f1, uint32_t f2) noexcept
  {
    (void)configure(block_size, f1, f2);
  }

  [[nodiscard]] auto configure_lte(std::size_t lte_block_size) noexcept -> result_t<void>
  {
    const auto p = lookup_lte_qpp(lte_block_size);
    if (!p)
    {
      m_valid = false;
      return std::unexpected(p.error());
    }
    return configure(p->block_size, p->f1, p->f2);
  }

  [[nodiscard]] auto configure(std::size_t block_size, uint32_t f1, uint32_t f2) noexcept -> result_t<void>
  {
    m_valid = false;
    if (block_size == 0 || std::gcd(static_cast<std::size_t>(f1), block_size) != 1)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (!m_perm.resize(block_size))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    aligned_buffer_t<uint8_t> seen(block_size, 0);
    if (seen.empty())
    {
      return std::unexpected(error_e::out_of_memory);
    }

    const auto k64 = static_cast<uint64_t>(block_size);
    for (std::size_t i = 0; i < block_size; ++i)
    {
      const auto i64 = static_cast<uint64_t>(i);
      const uint64_t term1 = (static_cast<uint64_t>(f1) % k64) * i64 % k64;
      const uint64_t term2 = ((static_cast<uint64_t>(f2) % k64) * i64 % k64) * i64 % k64;
      const auto idx = static_cast<uint32_t>((term1 + term2) % k64);
      if (seen[idx] != 0U)
      {
        return std::unexpected(error_e::invalid_argument);
      }
      seen[idx] = 1U;
      m_perm[i] = idx;
    }

    m_f1 = f1;
    m_f2 = f2;
    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto size() const noexcept -> std::size_t
  {
    return m_perm.size();
  }

  [[nodiscard]] auto permutation() const noexcept -> std::span<const uint32_t>
  {
    return m_perm.span();
  }

  template <typename T>
  [[nodiscard]] auto interleave(
      std::type_identity_t<std::span<const T>> in,
      std::span<T> out) const noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t k = m_perm.size();
    if (in.size() < k || out.size() < k)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    if (in.data() == out.data())
    {
      return std::unexpected(error_e::invalid_argument);
    }
    for (std::size_t i = 0; i < k; ++i)
    {
      out[i] = in[m_perm[i]];
    }
    return k;
  }

  template <typename T>
  [[nodiscard]] auto deinterleave(
      std::type_identity_t<std::span<const T>> in,
      std::span<T> out) const noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t k = m_perm.size();
    if (in.size() < k || out.size() < k)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    if (in.data() == out.data())
    {
      return std::unexpected(error_e::invalid_argument);
    }
    for (std::size_t i = 0; i < k; ++i)
    {
      out[m_perm[i]] = in[i];
    }
    return k;
  }

private:
  aligned_buffer_t<uint32_t> m_perm;
  uint32_t m_f1 = 0;
  uint32_t m_f2 = 0;
  bool m_valid = false;
};

#endif // SIG_HOSTED

} // namespace sig
