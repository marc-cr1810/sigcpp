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
#include "sig/core/types.hpp"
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
    sig::detail::check_constructor_settings(configure(rows, cols));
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

  convolutional_interleaver_t(std::size_t branches, std::size_t slope, interleave_dir_e dir = interleave_dir_e::interleave) noexcept
  {
    sig::detail::check_constructor_settings(configure(branches, slope, dir));
  }

  [[nodiscard]] auto configure(std::size_t branches, std::size_t slope, interleave_dir_e dir = interleave_dir_e::interleave) noexcept -> result_t<void>
  {
    const bool is_deinterleaver = dir == interleave_dir_e::deinterleave;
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

// Look up 3GPP TS 36.212 Table 5.1.3-3 contention-free QPP parameters.
//
// All 188 standard LTE turbo code block sizes K. The K sequence is fixed by the
// standard -- 40..512 step 8, 528..1024 step 16, 1056..2048 step 32,
// 2112..6144 step 64 -- so the row is found by arithmetic rather than by
// scanning, and the stored K is then compared against the requested one. That
// comparison is the point: without it a mis-ordered table would silently return
// a neighbouring row's parameters.
//
// The bijection check in `qpp_interleaver_t` cannot police these values. A
// wrong (f1, f2) that still satisfies the QPP conditions -- f1 coprime with K,
// every prime factor of K dividing f2 -- permutes [0, K) perfectly well, so
// encode-then-decode round-trips in this library keep passing while interop
// with a standards-compliant peer breaks. K = 1536 carried the K = 3072 row for
// exactly that reason. Any edit here has to be checked against the
// specification, not against our tests passing.
[[nodiscard]] constexpr auto lookup_lte_qpp(std::size_t k) noexcept -> result_t<qpp_params_t>
{
  constexpr std::array<qpp_params_t, 188> TABLE = {{
      {40, 3, 10},      {48, 7, 12},      {56, 19, 42},
      {64, 7, 16},      {72, 7, 18},      {80, 11, 20},
      {88, 5, 22},      {96, 11, 24},     {104, 7, 26},
      {112, 41, 84},    {120, 103, 90},   {128, 15, 32},
      {136, 9, 34},     {144, 17, 108},   {152, 9, 38},
      {160, 21, 120},   {168, 101, 84},   {176, 21, 44},
      {184, 57, 46},    {192, 23, 48},    {200, 13, 50},
      {208, 27, 52},    {216, 11, 36},    {224, 27, 56},
      {232, 85, 58},    {240, 29, 60},    {248, 33, 62},
      {256, 15, 32},    {264, 17, 198},   {272, 33, 68},
      {280, 103, 210},  {288, 19, 36},    {296, 19, 74},
      {304, 37, 76},    {312, 19, 78},    {320, 21, 120},
      {328, 21, 82},    {336, 115, 84},   {344, 193, 86},
      {352, 21, 44},    {360, 133, 90},   {368, 81, 46},
      {376, 45, 94},    {384, 23, 48},    {392, 243, 98},
      {400, 151, 40},   {408, 155, 102},  {416, 25, 52},
      {424, 51, 106},   {432, 47, 72},    {440, 91, 110},
      {448, 29, 168},   {456, 29, 114},   {464, 247, 58},
      {472, 29, 118},   {480, 89, 180},   {488, 91, 122},
      {496, 157, 62},   {504, 55, 84},    {512, 31, 64},
      {528, 17, 66},    {544, 35, 68},    {560, 227, 420},
      {576, 65, 96},    {592, 19, 74},    {608, 37, 76},
      {624, 41, 234},   {640, 39, 80},    {656, 185, 82},
      {672, 43, 252},   {688, 21, 86},    {704, 155, 44},
      {720, 79, 120},   {736, 139, 92},   {752, 23, 94},
      {768, 217, 48},   {784, 25, 98},    {800, 17, 80},
      {816, 127, 102},  {832, 25, 52},    {848, 239, 106},
      {864, 17, 48},    {880, 137, 110},  {896, 215, 112},
      {912, 29, 114},   {928, 15, 58},    {944, 147, 118},
      {960, 29, 60},    {976, 59, 122},   {992, 65, 124},
      {1008, 55, 84},   {1024, 31, 64},   {1056, 17, 66},
      {1088, 171, 204}, {1120, 67, 140},  {1152, 35, 72},
      {1184, 19, 74},   {1216, 39, 76},   {1248, 19, 78},
      {1280, 199, 240}, {1312, 21, 82},   {1344, 211, 252},
      {1376, 21, 86},   {1408, 43, 88},   {1440, 149, 60},
      {1472, 45, 92},   {1504, 49, 846},  {1536, 71, 48},
      {1568, 13, 28},   {1600, 17, 80},   {1632, 25, 102},
      {1664, 183, 104}, {1696, 55, 954},  {1728, 127, 96},
      {1760, 27, 110},  {1792, 29, 112},  {1824, 29, 114},
      {1856, 57, 116},  {1888, 45, 354},  {1920, 31, 120},
      {1952, 59, 610},  {1984, 185, 124}, {2016, 113, 420},
      {2048, 31, 64},   {2112, 17, 66},   {2176, 171, 136},
      {2240, 209, 420}, {2304, 253, 216}, {2368, 367, 444},
      {2432, 265, 456}, {2496, 181, 468}, {2560, 39, 80},
      {2624, 27, 164},  {2688, 127, 504}, {2752, 143, 172},
      {2816, 43, 88},   {2880, 29, 300},  {2944, 45, 92},
      {3008, 157, 188}, {3072, 47, 96},   {3136, 13, 28},
      {3200, 111, 240}, {3264, 443, 204}, {3328, 51, 104},
      {3392, 51, 212},  {3456, 451, 192}, {3520, 257, 220},
      {3584, 57, 336},  {3648, 313, 228}, {3712, 271, 232},
      {3776, 179, 236}, {3840, 331, 120}, {3904, 363, 244},
      {3968, 375, 248}, {4032, 127, 168}, {4096, 31, 64},
      {4160, 33, 130},  {4224, 43, 264},  {4288, 33, 134},
      {4352, 477, 408}, {4416, 35, 138},  {4480, 233, 280},
      {4544, 357, 142}, {4608, 337, 480}, {4672, 37, 146},
      {4736, 71, 444},  {4800, 71, 120},  {4864, 37, 152},
      {4928, 39, 462},  {4992, 127, 234}, {5056, 39, 158},
      {5120, 39, 80},   {5184, 31, 96},   {5248, 113, 902},
      {5312, 41, 166},  {5376, 251, 336}, {5440, 43, 170},
      {5504, 21, 86},   {5568, 43, 174},  {5632, 45, 176},
      {5696, 45, 178},  {5760, 161, 120}, {5824, 89, 182},
      {5888, 323, 184}, {5952, 47, 186},  {6016, 23, 94},
      {6080, 47, 190},  {6144, 263, 480},
  }};

  std::size_t index = 0;
  if (k >= 40 && k <= 512 && (k % 8) == 0)
  {
    index = (k - 40) / 8;
  }
  else if (k > 512 && k <= 1024 && (k % 16) == 0)
  {
    index = 60 + (k - 528) / 16;
  }
  else if (k > 1024 && k <= 2048 && (k % 32) == 0)
  {
    index = 92 + (k - 1056) / 32;
  }
  else if (k > 2048 && k <= 6144 && (k % 64) == 0)
  {
    index = 124 + (k - 2112) / 64;
  }
  else
  {
    return std::unexpected(error_e::invalid_argument);
  }

  if (index >= TABLE.size() || TABLE[index].block_size != k)
  {
    return std::unexpected(error_e::invalid_argument);
  }
  return TABLE[index];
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
    sig::detail::check_constructor_settings(configure_lte(lte_block_size));
  }

  qpp_interleaver_t(std::size_t block_size, uint32_t f1, uint32_t f2) noexcept
  {
    sig::detail::check_constructor_settings(configure(block_size, f1, f2));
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
