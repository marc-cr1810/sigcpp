// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/types.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

#if SIG_HOSTED

enum class wlan_ldpc_rate_e : uint8_t
{
  r1_2, // Rate 1/2 (N = 648, K = 324, Z = 27)
  r2_3, // Rate 2/3 (N = 648, K = 432, Z = 27)
  r3_4, // Rate 3/4 (N = 648, K = 486, Z = 27)
  r5_6, // Rate 5/6 (N = 648, K = 540, Z = 27)
};

// Quasi-Cyclic Sparse LDPC Code definition & systematic encoder (`H` expanded from
// an `M_b x N_b` base shift matrix with circulant expansion size `Z`).
//
// Each base entry `shifts[r * N_b + c]` in `[-1, Z - 1]` represents either an
// all-zero `Z x Z` block (`-1`) or a `Z x Z` identity matrix circularly right-shifted
// by `s` (`row z` has a 1 at column `c * Z + ((z + s) % Z)`).
//
// Supports O(N) linear-time dual-diagonal encoding (IEEE 802.11n/ac/ax, WiMAX,
// 5G-style parity structures) as well as general GF(2) systematic parity generation
// for arbitrary full-rank user QC-LDPC base matrices!
class qc_ldpc_code_t
{
public:
  static constexpr std::size_t MAX_ROW_DEGREE = 32;

  qc_ldpc_code_t() noexcept = default;

  explicit qc_ldpc_code_t(wlan_ldpc_rate_e preset) noexcept
  {
    sig::detail::check_constructor_settings(configure_ieee80211_n648(preset));
  }

  qc_ldpc_code_t(
      std::size_t base_rows,
      std::size_t base_cols,
      std::size_t expansion_z,
      std::span<const int16_t> base_shifts) noexcept
  {
    sig::detail::check_constructor_settings(configure(base_rows, base_cols, expansion_z, base_shifts));
  }

  [[nodiscard]] auto configure_ieee80211_n648(wlan_ldpc_rate_e rate) noexcept -> result_t<void>
  {
    switch (rate)
    {
    case wlan_ldpc_rate_e::r1_2:
    {
      // IEEE 802.11-2020 Annex F Table F-1 (N = 648, Z = 27, R = 1/2, 12 x 24).
      static constexpr std::array<int16_t, 12 * 24> B = {{
          0,  -1, -1, -1, 0,  0,  -1, -1, 0,  -1, -1, 0,  1,  0,  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
          22, 0,  -1, -1, 17, -1, 0,  0,  12, -1, -1, -1, -1, 0,  0,  -1, -1, -1, -1, -1, -1, -1, -1, -1,
          6,  -1, 0,  -1, 10, -1, -1, -1, 24, -1, 0,  -1, -1, -1, 0,  0,  -1, -1, -1, -1, -1, -1, -1, -1,
          2,  -1, -1, 0,  20, -1, -1, -1, 25, 0,  -1, -1, -1, -1, -1, 0,  0,  -1, -1, -1, -1, -1, -1, -1,
          23, -1, -1, -1, 3,  -1, -1, -1, 0,  -1, 9,  11, -1, -1, -1, -1, 0,  0,  -1, -1, -1, -1, -1, -1,
          24, -1, 23, 1,  17, -1, 3,  -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, 0,  0,  -1, -1, -1, -1, -1,
          25, -1, -1, -1, 8,  -1, -1, -1, 7,  18, -1, -1, 0,  -1, -1, -1, -1, -1, 0,  0,  -1, -1, -1, -1,
          13, 24, -1, -1, 0,  -1, 8,  -1, 6,  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,  0,  -1, -1, -1,
          7,  20, -1, 16, 22, 10, -1, -1, 23, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,  0,  -1, -1,
          11, -1, -1, -1, 19, -1, -1, -1, 13, -1, 3,  17, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,  0,  -1,
          25, -1, 8,  -1, 23, 18, -1, 14, 9,  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,  0,
          3,  -1, -1, -1, 16, -1, -1, 2,  25, 5,  -1, -1, 0,  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,
      }};
      return configure(12, 24, 27, B);
    }
    case wlan_ldpc_rate_e::r2_3:
    {
      // IEEE 802.11-2020 Annex F Table F-1 (N = 648, Z = 27, R = 2/3, 8 x 24).
      static constexpr std::array<int16_t, 8 * 24> B = {{
          25, 26, 14, -1, 20, -1, 2,  -1, 4,  -1, -1, 8,  -1, 16, -1, 18, 1,  0,  -1, -1, -1, -1, -1, -1,
          10, 9,  15, 11, -1, 0,  -1, 1,  -1, -1, 18, -1, 8,  -1, 10, -1, -1, 0,  0,  -1, -1, -1, -1, -1,
          16, 2,  20, 26, 21, -1, 6,  -1, 1,  26, -1, 7,  -1, -1, -1, -1, -1, -1, 0,  0,  -1, -1, -1, -1,
          10, 13, 5,  0,  -1, 3,  -1, 7,  -1, -1, 26, -1, 7,  -1, 6,  -1, 0,  -1, -1, 0,  0,  -1, -1, -1,
          23, 14, 24, -1, 12, -1, 19, -1, 17, -1, -1, -1, 20, -1, 21, -1, -1, -1, -1, -1, 0,  0,  -1, -1,
          6,  22, 9,  20, -1, 25, -1, 17, -1, 8,  -1, 14, -1, 18, -1, -1, -1, -1, -1, -1, -1, 0,  0,  -1,
          14, 23, 21, 11, 20, -1, 24, -1, 18, -1, 19, -1, -1, -1, -1, 22, -1, -1, -1, -1, -1, -1, 0,  0,
          17, 11, 11, 20, -1, 21, -1, 26, -1, 3,  -1, -1, 18, -1, 26, -1, 0,  -1, -1, -1, -1, -1, -1, 0,
      }};
      return configure(8, 24, 27, B);
    }
    case wlan_ldpc_rate_e::r3_4:
    {
      // IEEE 802.11-2020 Annex F Table F-1 (N = 648, Z = 27, R = 3/4, 6 x 24).
      static constexpr std::array<int16_t, 6 * 24> B = {{
          16, 17, 22, 24, 9,  3,  14, -1, 4,  2,  7,  -1, 26, -1, 2,  -1, 21, -1, 1,  0,  -1, -1, -1, -1,
          25, 12, 12, 3,  3,  26, 6,  21, -1, 15, 22, -1, 15, -1, 4,  -1, -1, 16, -1, 0,  0,  -1, -1, -1,
          25, 18, 26, 16, 22, 23, 9,  -1, 0,  -1, 4,  -1, 4,  -1, 8,  23, 11, -1, -1, -1, 0,  0,  -1, -1,
          9,  7,  0,  1,  17, -1, -1, 7,  3,  -1, 3,  23, -1, 16, -1, -1, 21, -1, 0,  -1, -1, 0,  0,  -1,
          24, 5,  26, 7,  1,  -1, -1, 15, 24, 15, -1, 8,  -1, 13, -1, 13, -1, 11, -1, -1, -1, -1, 0,  0,
          2,  2,  19, 14, 24, 1,  15, 19, -1, 21, -1, 2,  -1, 24, -1, 3,  -1, 2,  0,  -1, -1, -1, -1, 0,
      }};
      return configure(6, 24, 27, B);
    }
    case wlan_ldpc_rate_e::r5_6:
    {
      // IEEE 802.11-2020 Annex F Table F-1 (N = 648, Z = 27, R = 5/6, 4 x 24).
      static constexpr std::array<int16_t, 4 * 24> B = {{
          17, 13, 8,  21, 9,  3,  18, 12, 10, 0,  4,  15, 19, 2,  5,  10, 26, 19, 13, 13, 0,  0,  -1, -1,
          3,  12, 11, 14, 11, 25, 5,  18, 0,  9,  2,  26, 26, 10, 24, 7,  14, 20, 4,  2,  -1, 0,  0,  -1,
          22, 16, 4,  3,  10, 21, 12, 5,  21, 14, 19, 5,  -1, 8,  5,  18, 11, 5,  5,  15, 1,  -1, 0,  0,
          7,  7,  14, 14, 4,  16, 16, 24, 24, 10, 1,  7,  15, 6,  10, 26, 8,  18, 21, 14, 0,  -1, -1, 0,
      }};
      return configure(4, 24, 27, B);
    }
    }
    return std::unexpected(error_e::invalid_argument);
  }

  [[nodiscard]] auto configure(
      std::size_t base_rows,
      std::size_t base_cols,
      std::size_t expansion_z,
      std::span<const int16_t> base_shifts) noexcept -> result_t<void>
  {
    m_valid = false;
    if (base_rows < 2 || base_cols <= base_rows || expansion_z == 0 ||
        base_shifts.size() < base_rows * base_cols)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    const std::size_t kb = base_cols - base_rows;
    const std::size_t m = base_rows * expansion_z;
    const std::size_t n = base_cols * expansion_z;

    std::size_t base_nnz = 0;
    for (std::size_t r = 0; r < base_rows; ++r)
    {
      std::size_t row_deg = 0;
      for (std::size_t c = 0; c < base_cols; ++c)
      {
        const int16_t sh = base_shifts[r * base_cols + c];
        if (sh >= static_cast<int16_t>(expansion_z) || sh < -1)
        {
          return std::unexpected(error_e::invalid_argument);
        }
        if (sh >= 0)
        {
          ++row_deg;
          ++base_nnz;
        }
      }
      if (row_deg == 0 || row_deg > MAX_ROW_DEGREE)
      {
        return std::unexpected(error_e::invalid_argument);
      }
    }

    if (!m_base.resize(base_rows * base_cols) ||
        !m_row_offsets.resize(m + 1) ||
        !m_edge_vars.resize(base_nnz * expansion_z) ||
        !m_qc_row_off.resize(base_rows + 1) ||
        !m_qc_cols.resize(base_nnz) ||
        !m_qc_shifts.resize(base_nnz) ||
        !m_info_syndrome.resize(m))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    std::copy_n(base_shifts.data(), base_rows * base_cols, m_base.data());

    std::size_t qc_cursor = 0;
    for (std::size_t rb = 0; rb < base_rows; ++rb)
    {
      m_qc_row_off[rb] = static_cast<uint32_t>(qc_cursor);
      for (std::size_t cb = 0; cb < base_cols; ++cb)
      {
        const int16_t sh = m_base[rb * base_cols + cb];
        if (sh >= 0)
        {
          m_qc_cols[qc_cursor] = static_cast<uint16_t>(cb);
          m_qc_shifts[qc_cursor] = static_cast<uint16_t>(sh);
          ++qc_cursor;
        }
      }
    }
    m_qc_row_off[base_rows] = static_cast<uint32_t>(qc_cursor);

    // Build expanded CSR check-to-variable adjacency table once at configuration time.
    std::size_t edge_cursor = 0;
    for (std::size_t rb = 0; rb < base_rows; ++rb)
    {
      for (std::size_t z = 0; z < expansion_z; ++z)
      {
        const std::size_t row = rb * expansion_z + z;
        m_row_offsets[row] = static_cast<uint32_t>(edge_cursor);
        for (std::size_t cb = 0; cb < base_cols; ++cb)
        {
          const int16_t sh = m_base[rb * base_cols + cb];
          if (sh >= 0)
          {
            const std::size_t col = cb * expansion_z + ((z + static_cast<std::size_t>(sh)) % expansion_z);
            m_edge_vars[edge_cursor++] = static_cast<uint32_t>(col);
          }
        }
      }
    }
    m_row_offsets[m] = static_cast<uint32_t>(edge_cursor);

    m_base_rows = base_rows;
    m_base_cols = base_cols;
    m_kb = kb;
    m_z = expansion_z;
    m_num_checks = m;
    m_num_vars = n;

    // Detect O(N) dual-diagonal parity submatrix in columns [kb .. base_cols - 1].
    m_dual_diagonal = detect_dual_diagonal();
    if (!m_dual_diagonal)
    {
      // General fallback: precompute dense GF(2) parity generator matrix `G_p` (M x K bits) via Gauss-Jordan.
      if (!build_general_generator())
      {
        return std::unexpected(error_e::numerical_singular);
      }
    }

    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto info_size() const noexcept -> std::size_t
  {
    return m_kb * m_z;
  }

  [[nodiscard]] auto codeword_size() const noexcept -> std::size_t
  {
    return m_num_vars;
  }

  [[nodiscard]] auto parity_size() const noexcept -> std::size_t
  {
    return m_num_checks;
  }

  [[nodiscard]] auto expansion_factor() const noexcept -> std::size_t
  {
    return m_z;
  }

  [[nodiscard]] auto num_edges() const noexcept -> std::size_t
  {
    return m_edge_vars.size();
  }

  [[nodiscard]] auto row_offsets() const noexcept -> std::span<const uint32_t>
  {
    return m_row_offsets.span();
  }

  [[nodiscard]] auto edge_vars() const noexcept -> std::span<const uint32_t>
  {
    return m_edge_vars.span();
  }

  [[nodiscard]] auto base_rows() const noexcept -> std::size_t
  {
    return m_base_rows;
  }

  [[nodiscard]] auto qc_row_offsets() const noexcept -> std::span<const uint32_t>
  {
    return m_qc_row_off.span();
  }

  [[nodiscard]] auto qc_edge_cols() const noexcept -> std::span<const uint16_t>
  {
    return m_qc_cols.span();
  }

  [[nodiscard]] auto qc_edge_shifts() const noexcept -> std::span<const uint16_t>
  {
    return m_qc_shifts.span();
  }

  // Verify `H * codeword^T == 0 (mod 2)` across all M parity-check equations.
  [[nodiscard]] auto check_syndrome(std::span<const uint8_t> codeword_bits) const noexcept -> bool
  {
    if (!m_valid || codeword_bits.size() < m_num_vars)
    {
      return false;
    }
    for (std::size_t row = 0; row < m_num_checks; ++row)
    {
      uint8_t parity = 0U;
      const uint32_t e0 = m_row_offsets[row];
      const uint32_t e1 = m_row_offsets[row + 1];
      for (uint32_t e = e0; e < e1; ++e)
      {
        parity ^= static_cast<uint8_t>(codeword_bits[m_edge_vars[e]] & 1U);
      }
      if (parity != 0U)
      {
        return false;
      }
    }
    return true;
  }

  // Systematic encode: `codeword_out[0..K-1] = info_bits`, `codeword_out[K..N-1] = parity` (0 heap).
  [[nodiscard]] auto encode(
      std::span<const uint8_t> info_bits,
      std::span<uint8_t> codeword_out) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t k = info_size();
    const std::size_t n = m_num_vars;
    if (info_bits.size() < k || codeword_out.size() < n)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    for (std::size_t i = 0; i < k; ++i)
    {
      codeword_out[i] = static_cast<uint8_t>(info_bits[i] & 1U);
    }

    if (m_dual_diagonal)
    {
      m_info_syndrome.fill(0U);
      for (std::size_t rb = 0; rb < m_base_rows; ++rb)
      {
        uint8_t* s_row = m_info_syndrome.data() + rb * m_z;
        for (std::size_t cb = 0; cb < m_kb; ++cb)
        {
          const int16_t sh = m_base[rb * m_base_cols + cb];
          if (sh >= 0)
          {
            const uint8_t* u_blk = codeword_out.data() + cb * m_z;
            const auto shu = static_cast<std::size_t>(sh);
            for (std::size_t z = 0; z < m_z; ++z)
            {
              s_row[z] ^= u_blk[(z + shu) % m_z];
            }
          }
        }
      }

      // XOR all M_b block-rows to solve p_0 via its uncancelled shift `m_dd_odd_shift`.
      uint8_t* p0 = codeword_out.data() + k;
      for (std::size_t z = 0; z < m_z; ++z)
      {
        uint8_t sum = 0U;
        for (std::size_t rb = 0; rb < m_base_rows; ++rb)
        {
          sum ^= m_info_syndrome[rb * m_z + z];
        }
        p0[(z + m_dd_odd_shift) % m_z] = sum;
      }

      // Forward-substitute staircase blocks p_1 .. p_{M_b - 1}.
      for (std::size_t rb = 0; rb + 1 < m_base_rows; ++rb)
      {
        const uint8_t* s_row = m_info_syndrome.data() + rb * m_z;
        uint8_t* p_next = codeword_out.data() + k + (rb + 1) * m_z;
        const int16_t p0_sh = m_base[rb * m_base_cols + m_kb];

        for (std::size_t z = 0; z < m_z; ++z)
        {
          uint8_t v = s_row[z];
          if (rb > 0)
          {
            v ^= codeword_out[k + rb * m_z + z];
          }
          if (p0_sh >= 0)
          {
            v ^= p0[(z + static_cast<std::size_t>(p0_sh)) % m_z];
          }
          p_next[z] = v;
        }
      }
      return n;
    }

    // General GF(2) parity matrix fallback: p[r] = sum_{j=0}^{K-1} G_p[r, j] * u[j].
    const std::size_t words_per_row = (k + 63) / 64;
    for (std::size_t r = 0; r < m_num_checks; ++r)
    {
      const uint64_t* grow = m_gen_bits.data() + r * words_per_row;
      uint8_t acc = 0U;
      for (std::size_t i = 0; i < k; ++i)
      {
        if (codeword_out[i] != 0U)
        {
          acc ^= static_cast<uint8_t>((grow[i / 64] >> (i % 64)) & 1ULL);
        }
      }
      codeword_out[k + r] = acc;
    }
    return n;
  }

private:
  [[nodiscard]] auto detect_dual_diagonal() noexcept -> bool
  {
    // Verify columns kb + 1 .. base_cols - 1 have 0 on (r, kb + r + 1) & (r + 1, kb + r + 1), -1 elsewhere.
    for (std::size_t j = 1; j < m_base_rows; ++j)
    {
      const std::size_t cb = m_kb + j;
      for (std::size_t rb = 0; rb < m_base_rows; ++rb)
      {
        const int16_t sh = m_base[rb * m_base_cols + cb];
        if (rb + 1 == j || rb == j)
        {
          if (sh != 0)
          {
            return false;
          }
        }
        else if (sh != -1)
        {
          return false;
        }
      }
    }

    // Verify column kb has weight 3 with two identical shifts (cancelling in row sum) and one uncancelled shift.
    std::array<int16_t, 3> p0_shifts{};
    std::size_t cnt = 0;
    for (std::size_t rb = 0; rb < m_base_rows; ++rb)
    {
      const int16_t sh = m_base[rb * m_base_cols + m_kb];
      if (sh >= 0)
      {
        if (cnt >= 3)
        {
          return false;
        }
        p0_shifts[cnt++] = sh;
      }
    }
    if (cnt != 3)
    {
      return false;
    }
    if (p0_shifts[0] == p0_shifts[1])
    {
      m_dd_odd_shift = static_cast<std::size_t>(p0_shifts[2]);
      return true;
    }
    if (p0_shifts[0] == p0_shifts[2])
    {
      m_dd_odd_shift = static_cast<std::size_t>(p0_shifts[1]);
      return true;
    }
    if (p0_shifts[1] == p0_shifts[2])
    {
      m_dd_odd_shift = static_cast<std::size_t>(p0_shifts[0]);
      return true;
    }
    return false;
  }

  [[nodiscard]] auto build_general_generator() noexcept -> bool
  {
    const std::size_t m = m_num_checks;
    const std::size_t k = info_size();
    const std::size_t total_cols = m + k;
    const std::size_t words = (total_cols + 63) / 64;
    aligned_buffer_t<uint64_t> aug(m * words, 0ULL);
    if (aug.empty())
    {
      return false;
    }

    // Augmented matrix [H_p | H_u]: row-reduce H_p to I_m so H_p^{-1} H_u gives systematic parity.
    for (std::size_t r = 0; r < m; ++r)
    {
      uint64_t* row_ptr = aug.data() + r * words;
      for (uint32_t e = m_row_offsets[r]; e < m_row_offsets[r + 1]; ++e)
      {
        const std::size_t col = m_edge_vars[e];
        const std::size_t aug_col = (col >= k) ? (col - k) : (m + col);
        row_ptr[aug_col / 64] |= (1ULL << (aug_col % 64));
      }
    }

    for (std::size_t piv = 0; piv < m; ++piv)
    {
      std::size_t sel = m;
      for (std::size_t r = piv; r < m; ++r)
      {
        if (((aug[r * words + (piv / 64)] >> (piv % 64)) & 1ULL) != 0ULL)
        {
          sel = r;
          break;
        }
      }
      if (sel == m)
      {
        return false;
      }
      if (sel != piv)
      {
        for (std::size_t w = 0; w < words; ++w)
        {
          std::swap(aug[piv * words + w], aug[sel * words + w]);
        }
      }
      const uint64_t* piv_row = aug.data() + piv * words;
      for (std::size_t r = 0; r < m; ++r)
      {
        if (r != piv && (((aug[r * words + (piv / 64)] >> (piv % 64)) & 1ULL) != 0ULL))
        {
          uint64_t* dst = aug.data() + r * words;
          for (std::size_t w = 0; w < words; ++w)
          {
            dst[w] ^= piv_row[w];
          }
        }
      }
    }

    const std::size_t g_words = (k + 63) / 64;
    if (!m_gen_bits.resize(m * g_words, 0ULL))
    {
      return false;
    }
    for (std::size_t r = 0; r < m; ++r)
    {
      const uint64_t* src = aug.data() + r * words;
      uint64_t* dst = m_gen_bits.data() + r * g_words;
      for (std::size_t j = 0; j < k; ++j)
      {
        const std::size_t ac = m + j;
        if (((src[ac / 64] >> (ac % 64)) & 1ULL) != 0ULL)
        {
          dst[j / 64] |= (1ULL << (j % 64));
        }
      }
    }
    return true;
  }

  aligned_buffer_t<int16_t> m_base;
  aligned_buffer_t<uint32_t> m_row_offsets;
  aligned_buffer_t<uint32_t> m_edge_vars;
  aligned_buffer_t<uint32_t> m_qc_row_off;
  aligned_buffer_t<uint16_t> m_qc_cols;
  aligned_buffer_t<uint16_t> m_qc_shifts;
  aligned_buffer_t<uint8_t> m_info_syndrome;
  aligned_buffer_t<uint64_t> m_gen_bits;

  std::size_t m_base_rows = 0;
  std::size_t m_base_cols = 0;
  std::size_t m_kb = 0;
  std::size_t m_z = 0;
  std::size_t m_num_checks = 0;
  std::size_t m_num_vars = 0;
  std::size_t m_dd_odd_shift = 0;
  bool m_dual_diagonal = false;
  bool m_valid = false;
};

struct ldpc_decode_stats_t
{
  std::size_t iterations_used = 0;
  bool syndrome_valid = false;
};

// Horizontal Layered Normalized / Offset Min-Sum Sparse LDPC Decoder.
//
// Updates variable posterior LLRs immediately after each check-node row, achieving
// ~2x faster convergence than flooding belief propagation, with per-iteration
// syndrome early stopping and strictly zero dynamic heap allocations in `decode()`.
class ldpc_decoder_t
{
public:
  // Codewords decoded per vector lane set by `decode_batch`.
  static constexpr std::size_t BATCH_FRAMES = 8;

  ldpc_decoder_t() noexcept = default;

  explicit ldpc_decoder_t(const qc_ldpc_code_t& code) noexcept
  {
    sig::detail::check_constructor_settings(configure(code));
  }

  // `batch_e::enabled` additionally allocates the interleaved working set
  // `decode_batch` needs -- `BATCH_FRAMES` times the single-frame one -- so it
  // is opt-in and callers that only use `decode()` never pay for it.
  [[nodiscard]] auto configure(const qc_ldpc_code_t& code, batch_e batch = batch_e::disabled) noexcept -> result_t<void>
  {
    m_valid = false;
    if (!code.valid())
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t z = code.expansion_factor();
    // The QC path keeps each layer's rows `zp` apart, z rounded up to whole
    // vectors. The rows past z are check rows of their own that nothing reads:
    // they keep the layer kernel off its scalar tail (802.11's z = 27 left 3
    // rows in 27 to it). Measured per iteration, 802.11 N = 648: Cortex-A53
    // 1.11-1.14x faster padded to 28; x86 AVX2 1.17-1.5x padded to 32, and 3%
    // slower padded to 28, which still leaves AVX2 a tail.
    const std::size_t zp = (std::max<std::size_t>(z, 1) + QC_LANES - 1) / QC_LANES * QC_LANES;
    const std::size_t qc_edges = code.num_edges() / std::max<std::size_t>(z, 1) * zp;
    if (!m_post.resize(code.codeword_size()) ||
        !m_c2v.resize(std::max(code.num_edges(), qc_edges)) ||
        !m_hard.resize(code.codeword_size()) ||
        !m_f32_scratch.resize(code.codeword_size()) ||
        !m_qc_rot.resize(qc_ldpc_code_t::MAX_ROW_DEGREE * zp, 0.0f) ||
        !m_qc_syn.resize(std::max<std::size_t>(z, 1)))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    m_batch_ready = false;
    if (batch == batch_e::enabled)
    {
      constexpr std::size_t b = BATCH_FRAMES;
      if (!m_bpost.resize(code.codeword_size() * b) ||
          !m_bc2v.resize(code.num_edges() * b) ||
          !m_bhard.resize(code.codeword_size() * b) ||
          !m_bqc_rot.resize(qc_ldpc_code_t::MAX_ROW_DEGREE * std::max<std::size_t>(z, 1) * b) ||
          !m_bqc_syn.resize(std::max<std::size_t>(z, 1) * b))
      {
        return std::unexpected(error_e::out_of_memory);
      }
      m_batch_ready = true;
    }

    m_info_size = code.info_size();
    m_codeword_size = code.codeword_size();
    m_num_checks = code.parity_size();
    m_z = z;
    m_zp = zp;
    m_num_edges = code.num_edges();
    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  // ---- Inter-frame batch decoding -------------------------------------------
  //
  // Layered normalized min-sum over `frames` independent codewords of the same
  // code at once, the frames interleaved so that variable `v` of frame `b` sits
  // at `v * BATCH_FRAMES + b`.
  //
  // The layer kernel already vectorizes across the `z` expanded checks of a base
  // row, but at WLAN's `z = 27` that is only three and a bit vectors wide, and
  // the per-layer rotation and bookkeeping are amortized over too little work:
  // the same graph at `z = 162` costs half as much per bit. Interleaving frames
  // makes each `(expansion, frame)` pair an independent check row, so the kernel
  // runs `z * BATCH_FRAMES` wide with no change at all -- and because a cyclic
  // shift of `sh` block rows becomes a shift of `sh * BATCH_FRAMES` elements,
  // the rotations stay contiguous copies.
  //
  // Requires `configure(code, batch_e::enabled)`. `codeword_llrs` holds
  // `frames * N` values frame-major and `bits_out` takes `frames * K` bits (or
  // `frames * N` for full codewords) frame-major; `stats_out`, if given, takes
  // one record per frame. A frame's bits are snapshotted the iteration its
  // syndrome clears, so later iterations for its group cannot disturb them.
  // Returns how many frames converged. Zero heap allocations.
  [[nodiscard]] auto decode_batch(
      const qc_ldpc_code_t& code,
      std::span<const float> codeword_llrs,
      std::span<uint8_t> bits_out,
      std::size_t frames,
      std::size_t max_iterations = 15,
      float norm_factor = 0.75f,
      float offset_beta = 0.0f,
      std::span<ldpc_decode_stats_t> stats_out = {}) noexcept -> result_t<std::size_t>
  {
    if (!m_valid || !m_batch_ready || !code.valid() || max_iterations == 0 || m_z < 4 ||
        code.codeword_size() != m_codeword_size || code.num_edges() * BATCH_FRAMES != m_bc2v.size())
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t per_frame_out = std::min(bits_out.size() / std::max<std::size_t>(frames, 1), m_codeword_size);
    if (codeword_llrs.size() < frames * m_codeword_size || per_frame_out < m_info_size)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    constexpr std::size_t B = BATCH_FRAMES;
    const std::size_t n = m_codeword_size;
    const std::size_t zb = m_z * B;
    const std::size_t base_rows = code.base_rows();
    const auto qc_roff = code.qc_row_offsets();
    const auto qc_cols = code.qc_edge_cols();
    const auto qc_shifts = code.qc_edge_shifts();
    std::size_t converged_frames = 0;

    for (std::size_t f0 = 0; f0 < frames; f0 += B)
    {
      const std::size_t nb = std::min(B, frames - f0);
      float* post = m_bpost.data();
      uint8_t* hard = m_bhard.data();
      float* rot = m_bqc_rot.data();
      float* c2v = m_bc2v.data();

      std::fill_n(post, n * B, 0.0f);
      for (std::size_t b = 0; b < nb; ++b)
      {
        const float* src = codeword_llrs.data() + (f0 + b) * n;
        for (std::size_t v = 0; v < n; ++v)
        {
          post[v * B + b] = detail::saturate_llr(src[v], 48.0f); // a NaN is an erasure
        }
      }
      for (std::size_t i = 0; i < n * B; ++i)
      {
        hard[i] = post[i] < 0.0f ? uint8_t{1} : uint8_t{0};
      }
      std::fill_n(c2v, m_bc2v.size(), 0.0f);

      std::array<uint8_t, B> done{};
      std::array<std::size_t, B> iters{};
      std::size_t group_done = 0;

      // Iteration 0 tests the channel hard decisions alone.
      for (std::size_t iter = 0; iter <= max_iterations; ++iter)
      {
        std::array<uint8_t, B> bad{};
        check_qc_syndrome_batch(code, hard, bad);
        for (std::size_t b = 0; b < nb; ++b)
        {
          if (done[b] != 0U || bad[b] != 0U)
          {
            continue;
          }
          done[b] = 1U;
          iters[b] = iter;
          ++group_done;
          uint8_t* out = bits_out.data() + (f0 + b) * per_frame_out;
          for (std::size_t v = 0; v < per_frame_out; ++v)
          {
            out[v] = hard[v * B + b];
          }
        }
        if (group_done == nb || iter == max_iterations)
        {
          break;
        }

        for (std::size_t rb = 0; rb < base_rows; ++rb)
        {
          const uint32_t q0 = qc_roff[rb];
          const std::size_t deg = qc_roff[rb + 1] - q0;

          // A shift of `sh` block rows is a shift of `sh * B` elements here.
          for (std::size_t j = 0; j < deg; ++j)
          {
            const std::size_t col_off = static_cast<std::size_t>(qc_cols[q0 + j]) * zb;
            const std::size_t sh = static_cast<std::size_t>(qc_shifts[q0 + j]) * B;
            const std::size_t tail = zb - sh;
            float* dst = rot + j * zb;
            std::copy_n(post + col_off + sh, tail, dst);
            if (sh > 0)
            {
              std::copy_n(post + col_off, sh, dst + tail);
            }
          }

          // Each `(expansion, frame)` pair is an independent check row, so the
          // single-frame kernel runs `z * B` wide, unchanged.
          simd::ldpc_qc_layer_f32(rot, c2v + static_cast<std::size_t>(q0) * zb, deg, zb, norm_factor, offset_beta);

          for (std::size_t j = 0; j < deg; ++j)
          {
            const std::size_t col_off = static_cast<std::size_t>(qc_cols[q0 + j]) * zb;
            const std::size_t sh = static_cast<std::size_t>(qc_shifts[q0 + j]) * B;
            const std::size_t tail = zb - sh;
            const float* src = rot + j * zb;
            std::copy_n(src, tail, post + col_off + sh);
            if (sh > 0)
            {
              std::copy_n(src + tail, sh, post + col_off);
            }
          }
        }

        for (std::size_t i = 0; i < n * B; ++i)
        {
          hard[i] = post[i] < 0.0f ? uint8_t{1} : uint8_t{0};
        }
      }

      // Frames that never cleared their syndrome get their last hard decisions.
      for (std::size_t b = 0; b < nb; ++b)
      {
        if (done[b] == 0U)
        {
          for (std::size_t v = 0; v < per_frame_out; ++v)
          {
            bits_out[(f0 + b) * per_frame_out + v] = hard[v * B + b];
          }
        }
        converged_frames += done[b] != 0U ? 1U : 0U;
        if (f0 + b < stats_out.size())
        {
          stats_out[f0 + b] = ldpc_decode_stats_t{done[b] != 0U ? iters[b] : max_iterations, done[b] != 0U};
        }
      }
    }

    return converged_frames;
  }

  // Decode floating-point codeword LLRs (`L > 0` => bit 0, `L < 0` => bit 1)
  // into `info_out` (`code.info_size()` bits; or pass a buffer of `code.codeword_size()`
  // to receive the full decoded codeword!).
  [[nodiscard]] auto decode(
      const qc_ldpc_code_t& code,
      std::span<const float> codeword_llrs,
      std::span<uint8_t> bits_out,
      std::size_t max_iterations = 15,
      float norm_factor = 0.75f,
      float offset_beta = 0.0f) noexcept -> result_t<ldpc_decode_stats_t>
  {
    if (!m_valid || !code.valid() || max_iterations == 0 ||
        code.codeword_size() != m_codeword_size || code.num_edges() != m_num_edges)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (codeword_llrs.size() < m_codeword_size || bits_out.size() < m_info_size)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    const std::size_t out_count = std::min(bits_out.size(), m_codeword_size);
    for (std::size_t v = 0; v < m_codeword_size; ++v)
    {
      const float lv = detail::saturate_llr(codeword_llrs[v], 48.0f); // a NaN is an erasure
      m_post[v] = lv;
      m_hard[v] = lv < 0.0f ? uint8_t{1} : uint8_t{0};
    }

    const bool use_qc_simd = (m_z >= 4);
    if (use_qc_simd ? check_qc_syndrome(code) : code.check_syndrome(m_hard.span()))
    {
      std::copy_n(m_hard.data(), out_count, bits_out.data());
      return ldpc_decode_stats_t{0, true};
    }

    m_c2v.fill(0.0f);

    if (use_qc_simd)
    {
      const std::size_t base_rows = code.base_rows();
      const auto qc_roff = code.qc_row_offsets();
      const auto qc_cols = code.qc_edge_cols();
      const auto qc_shifts = code.qc_edge_shifts();
      float* post = m_post.data();
      float* rot = m_qc_rot.data();
      float* c2v = m_c2v.data();

      for (std::size_t iter = 0; iter < max_iterations; ++iter)
      {
        for (std::size_t rb = 0; rb < base_rows; ++rb)
        {
          const uint32_t q0 = qc_roff[rb];
          const uint32_t q1 = qc_roff[rb + 1];
          const std::size_t deg = q1 - q0;

          // Rows `zp` apart; the padding rows of `rot` keep whatever the
          // kernel last left there, finite and read by nothing else.
          const std::size_t zp = m_zp;
          for (std::size_t j = 0; j < deg; ++j)
          {
            const std::size_t col_off = static_cast<std::size_t>(qc_cols[q0 + j]) * m_z;
            const std::size_t sh = static_cast<std::size_t>(qc_shifts[q0 + j]);
            const std::size_t tail = m_z - sh;
            float* dst = rot + j * zp;
            std::copy_n(post + col_off + sh, tail, dst);
            if (sh > 0)
            {
              std::copy_n(post + col_off, sh, dst + tail);
            }
          }

          simd::ldpc_qc_layer_f32(rot, c2v + static_cast<std::size_t>(q0) * zp, deg, zp, norm_factor, offset_beta);

          for (std::size_t j = 0; j < deg; ++j)
          {
            const std::size_t col_off = static_cast<std::size_t>(qc_cols[q0 + j]) * m_z;
            const std::size_t sh = static_cast<std::size_t>(qc_shifts[q0 + j]);
            const std::size_t tail = m_z - sh;
            const float* src = rot + j * zp;
            std::copy_n(src, tail, post + col_off + sh);
            if (sh > 0)
            {
              std::copy_n(src + tail, sh, post + col_off);
            }
          }
        }

        for (std::size_t v = 0; v < m_codeword_size; ++v)
        {
          m_hard[v] = post[v] < 0.0f ? uint8_t{1} : uint8_t{0};
        }
        if (check_qc_syndrome(code))
        {
          std::copy_n(m_hard.data(), out_count, bits_out.data());
          return ldpc_decode_stats_t{iter + 1, true};
        }
      }

      std::copy_n(m_hard.data(), out_count, bits_out.data());
      return ldpc_decode_stats_t{max_iterations, false};
    }

    const auto rows = code.row_offsets();
    const auto edges = code.edge_vars();

    std::array<float, qc_ldpc_code_t::MAX_ROW_DEGREE> v2c{};

    for (std::size_t iter = 0; iter < max_iterations; ++iter)
    {
      for (std::size_t r = 0; r < m_num_checks; ++r)
      {
        const uint32_t e0 = rows[r];
        const uint32_t e1 = rows[r + 1];
        const uint32_t deg = e1 - e0;

        float min1 = 1.0e9f;
        float min2 = 1.0e9f;
        uint32_t min1_idx = 0U;
        uint32_t neg_mask = 0U;
        uint32_t row_neg_parity = 0U;

        for (uint32_t j = 0; j < deg; ++j)
        {
          const uint32_t e = e0 + j;
          const uint32_t v = edges[e];
          const float q = m_post[v] - m_c2v[e];
          v2c[j] = q;

          const uint32_t is_neg = (q < 0.0f) ? 1U : 0U;
          neg_mask |= (is_neg << j);
          row_neg_parity ^= is_neg;

          const float mag = std::fabs(q);
          if (mag < min1)
          {
            min2 = min1;
            min1 = mag;
            min1_idx = j;
          }
          else if (mag < min2)
          {
            min2 = mag;
          }
        }

        for (uint32_t j = 0; j < deg; ++j)
        {
          const uint32_t e = e0 + j;
          const uint32_t v = edges[e];
          const float raw_mag = (j == min1_idx) ? min2 : min1;
          const float scaled = std::max(0.0f, norm_factor * raw_mag - offset_beta);
          const uint32_t ext_neg = row_neg_parity ^ ((neg_mask >> j) & 1U);
          const float r_new = std::clamp(ext_neg != 0U ? -scaled : scaled, -32.0f, 32.0f);
          m_c2v[e] = r_new;
          m_post[v] = std::clamp(v2c[j] + r_new, -64.0f, 64.0f);
        }
      }

      for (std::size_t v = 0; v < m_codeword_size; ++v)
      {
        m_hard[v] = m_post[v] < 0.0f ? uint8_t{1} : uint8_t{0};
      }
      if (code.check_syndrome(m_hard.span()))
      {
        std::copy_n(m_hard.data(), out_count, bits_out.data());
        return ldpc_decode_stats_t{iter + 1, true};
      }
    }

    std::copy_n(m_hard.data(), out_count, bits_out.data());
    return ldpc_decode_stats_t{max_iterations, false};
  }

  // Decode quantized `llr8_t` inputs directly (zero heap allocations).
  [[nodiscard]] auto decode(
      const qc_ldpc_code_t& code,
      std::span<const llr8_t> codeword_llrs,
      std::span<uint8_t> bits_out,
      std::size_t max_iterations = 15,
      float norm_factor = 0.75f,
      float offset_beta = 0.0f,
      float inv_scale = 0.125f) noexcept -> result_t<ldpc_decode_stats_t>
  {
    if (!m_valid || codeword_llrs.size() < m_codeword_size)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    for (std::size_t i = 0; i < m_codeword_size; ++i)
    {
      m_f32_scratch[i] = static_cast<float>(codeword_llrs[i].raw) * inv_scale;
    }
    return decode(code, m_f32_scratch.span(), bits_out, max_iterations, norm_factor, offset_beta);
  }

private:
  // Syndrome check for a whole interleaved group: `bad[b]` comes out non-zero
  // for each frame that still has an unsatisfied check. Same shape as the
  // single-frame check below, with every stride and length scaled by
  // `BATCH_FRAMES`, so the byte XORs run a vector wide instead of one frame at
  // a time -- otherwise re-extracting and re-checking each frame every
  // iteration costs about a fifth of the group's work.
  auto check_qc_syndrome_batch(
      const qc_ldpc_code_t& code,
      const uint8_t* hard,
      std::array<uint8_t, BATCH_FRAMES>& bad) noexcept -> void
  {
    constexpr std::size_t B = BATCH_FRAMES;
    const std::size_t zb = m_z * B;
    const std::size_t base_rows = code.base_rows();
    const auto qc_roff = code.qc_row_offsets();
    const auto qc_cols = code.qc_edge_cols();
    const auto qc_shifts = code.qc_edge_shifts();
    uint8_t* syn = m_bqc_syn.data();

    bad.fill(0U);
    for (std::size_t rb = 0; rb < base_rows; ++rb)
    {
      std::fill_n(syn, zb, uint8_t{0});
      const uint32_t q0 = qc_roff[rb];
      const uint32_t q1 = qc_roff[rb + 1];
      for (uint32_t q = q0; q < q1; ++q)
      {
        const uint8_t* col_bits = hard + static_cast<std::size_t>(qc_cols[q]) * zb;
        const std::size_t sh = static_cast<std::size_t>(qc_shifts[q]) * B;
        const std::size_t tail = zb - sh;
        for (std::size_t t = 0; t < tail; ++t)
        {
          syn[t] = static_cast<uint8_t>(syn[t] ^ col_bits[sh + t]);
        }
        for (std::size_t t = 0; t < sh; ++t)
        {
          syn[tail + t] = static_cast<uint8_t>(syn[tail + t] ^ col_bits[t]);
        }
      }
      for (std::size_t zi = 0; zi < m_z; ++zi)
      {
        const uint8_t* row = syn + zi * B;
        for (std::size_t b = 0; b < B; ++b)
        {
          bad[b] = static_cast<uint8_t>(bad[b] | row[b]);
        }
      }
    }
  }

  [[nodiscard]] auto check_qc_syndrome(const qc_ldpc_code_t& code) noexcept -> bool
  {
    const std::size_t base_rows = code.base_rows();
    const auto qc_roff = code.qc_row_offsets();
    const auto qc_cols = code.qc_edge_cols();
    const auto qc_shifts = code.qc_edge_shifts();
    const uint8_t* hard = m_hard.data();
    uint8_t* syn = m_qc_syn.data();

    for (std::size_t rb = 0; rb < base_rows; ++rb)
    {
      std::fill_n(syn, m_z, uint8_t{0});
      const uint32_t q0 = qc_roff[rb];
      const uint32_t q1 = qc_roff[rb + 1];
      for (uint32_t q = q0; q < q1; ++q)
      {
        const uint8_t* col_bits = hard + static_cast<std::size_t>(qc_cols[q]) * m_z;
        const std::size_t sh = static_cast<std::size_t>(qc_shifts[q]);
        const std::size_t tail = m_z - sh;
        for (std::size_t k = 0; k < tail; ++k)
        {
          syn[k] ^= col_bits[sh + k];
        }
        for (std::size_t k = 0; k < sh; ++k)
        {
          syn[tail + k] ^= col_bits[k];
        }
      }
      for (std::size_t k = 0; k < m_z; ++k)
      {
        if (syn[k] != 0U)
        {
          return false;
        }
      }
    }
    return true;
  }

#if defined(__aarch64__) || defined(__arm__)
  static constexpr std::size_t QC_LANES = 4;
#else
  static constexpr std::size_t QC_LANES = 8;
#endif

  aligned_buffer_t<float> m_post;
  aligned_buffer_t<float> m_c2v;
  aligned_buffer_t<uint8_t> m_hard;
  aligned_buffer_t<float> m_f32_scratch;
  aligned_buffer_t<float> m_qc_rot;
  aligned_buffer_t<uint8_t> m_qc_syn;
  std::size_t m_info_size = 0;
  std::size_t m_codeword_size = 0;
  std::size_t m_num_checks = 0;
  std::size_t m_z = 0;
  std::size_t m_zp = 0;
  std::size_t m_num_edges = 0;
  aligned_buffer_t<float> m_bpost;
  aligned_buffer_t<float> m_bc2v;
  aligned_buffer_t<float> m_bqc_rot;
  aligned_buffer_t<uint8_t> m_bhard;
  aligned_buffer_t<uint8_t> m_bqc_syn;
  bool m_batch_ready = false;
  bool m_valid = false;
};

#endif // SIG_HOSTED

} // namespace sig
