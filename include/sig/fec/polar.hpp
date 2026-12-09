// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/types.hpp"
#include "sig/fec/crc.hpp"

namespace sig
{

enum class polar_crc_e : uint8_t
{
  none = 0,     // Pure SC / SCL without outer CRC check
  crc8 = 8,     // 8-bit CRC (`crc8_smbus_t`, poly 0x07)
  crc11 = 11,   // 3GPP 5G NR 11-bit UCI CRC (`crc11_nr_t`, poly 0x621)
  crc16 = 16,   // 3GPP / XMODEM 16-bit CRC (`crc16_xmodem_t`, poly 0x1021)
  crc24c = 24,  // 3GPP 24-bit CRC (`crc24b_lte_t`, poly 0x800063)
};

// In-place Arikan polar transform `x = u * F^{\otimes n}` over GF(2) (N must be a power of two).
// Because `F = [[1, 0], [1, 1]]` is self-inverse over GF(2), applying this transform twice is the identity.
constexpr auto polar_transform_inplace(std::span<uint8_t> bits) noexcept -> result_t<void>
{
  const std::size_t n = bits.size();
  if (n == 0 || (n & (n - 1)) != 0)
  {
    return std::unexpected(error_e::invalid_size);
  }
  for (std::size_t i = 0; i < n; ++i)
  {
    bits[i] = static_cast<uint8_t>(bits[i] & 1U);
  }
  for (std::size_t half = 1; half < n; half <<= 1)
  {
    const std::size_t step = half << 1;
    for (std::size_t base = 0; base < n; base += step)
    {
      for (std::size_t j = 0; j < half; ++j)
      {
        bits[base + j] = static_cast<uint8_t>(bits[base + j] ^ bits[base + j + half]);
      }
    }
  }
  return {};
}

#if SIG_HOSTED

// Arikan Polar / 5G-style CRC-Aided Polar Code specification & O(N log N) encoder.
//
// Constructs channel reliabilities via exact Bhattacharyya parameter recursion at
// `design_snr_db`, freezes the `N - (K + crc_bits)` least reliable bit-channels,
// attaches the selected outer CRC to `K` payload bits, and applies `F^{\otimes n}`
// with zero dynamic heap allocations during `encode()`.
class polar_code_t
{
public:
  polar_code_t() noexcept = default;

  polar_code_t(
      std::size_t codeword_n,
      std::size_t info_k,
      polar_crc_e crc_mode = polar_crc_e::crc11,
      double design_snr_db = 2.5) noexcept
  {
    (void)configure(codeword_n, info_k, crc_mode, design_snr_db);
  }

  [[nodiscard]] auto configure(
      std::size_t codeword_n,
      std::size_t info_k,
      polar_crc_e crc_mode = polar_crc_e::crc11,
      double design_snr_db = 2.5) noexcept -> result_t<void>
  {
    m_valid = false;
    const auto crc_len = static_cast<std::size_t>(crc_mode);
    if (codeword_n < 8 || (codeword_n & (codeword_n - 1)) != 0 ||
        info_k == 0 || (info_k + crc_len) > codeword_n)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    const std::size_t k_total = info_k + crc_len;
    const unsigned n_stages = static_cast<unsigned>(std::countr_zero(codeword_n));

    if (!m_frozen.resize(codeword_n, 1U) ||
        !m_frozen_prefix.resize(codeword_n + 1, 0U) ||
        !m_unfrozen_indices.resize(k_total) ||
        !m_u_scratch.resize(codeword_n) ||
        !m_msg_crc_scratch.resize(k_total))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    // Bhattacharyya recursion matching our top-down SC/SCL tree:
    // MSB (stage n_stages - 1, half = N/2): bit == 0 => left f-branch (2z - z^2), bit == 1 => right g-branch (z^2).
    aligned_buffer_t<double> z_param(codeword_n);
    aligned_buffer_t<std::size_t> order(codeword_n);
    if (z_param.empty() || order.empty())
    {
      return std::unexpected(error_e::out_of_memory);
    }

    const double snr_lin = std::pow(10.0, design_snr_db / 10.0);
    const double z0 = std::clamp(std::exp(-snr_lin), 1.0e-6, 1.0 - 1.0e-6);

    for (std::size_t i = 0; i < codeword_n; ++i)
    {
      double z = z0;
      for (int bit = static_cast<int>(n_stages) - 1; bit >= 0; --bit)
      {
        if (((i >> static_cast<unsigned>(bit)) & 1U) == 0U)
        {
          // Evaluate 2z - z^2 = z * (2 - z) in log-safe form to avoid underflow ties at large N.
          z = z * (2.0 - z);
        }
        else
        {
          z = z * z;
        }
        z = std::clamp(z, 1.0e-300, 1.0 - 1.0e-16);
      }
      z_param[i] = z;
      order[i] = i;
    }

    // Pick the `k_total` channels with smallest Bhattacharyya parameter Z (break ties toward higher index / Hamming weight).
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b)
              {
                if (z_param[a] != z_param[b])
                {
                  return z_param[a] < z_param[b];
                }
                const auto wa = std::popcount(a);
                const auto wb = std::popcount(b);
                return (wa != wb) ? (wa > wb) : (a > b);
              });

    m_frozen.fill(1U);
    for (std::size_t j = 0; j < k_total; ++j)
    {
      m_frozen[order[j]] = 0U;
    }

    std::size_t w = 0;
    m_frozen_prefix[0] = 0U;
    for (std::size_t i = 0; i < codeword_n; ++i)
    {
      m_frozen_prefix[i + 1] = m_frozen_prefix[i] + static_cast<uint32_t>(m_frozen[i]);
      if (m_frozen[i] == 0U)
      {
        m_unfrozen_indices[w++] = static_cast<uint32_t>(i);
      }
    }

    m_n = codeword_n;
    m_n_stages = n_stages;
    m_k_info = info_k;
    m_k_total = k_total;
    m_crc_mode = crc_mode;
    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto codeword_size() const noexcept -> std::size_t
  {
    return m_n;
  }

  [[nodiscard]] auto stages() const noexcept -> unsigned
  {
    return m_n_stages;
  }

  [[nodiscard]] auto info_size() const noexcept -> std::size_t
  {
    return m_k_info;
  }

  [[nodiscard]] auto unfrozen_size() const noexcept -> std::size_t
  {
    return m_k_total;
  }

  [[nodiscard]] auto crc_mode() const noexcept -> polar_crc_e
  {
    return m_crc_mode;
  }

  [[nodiscard]] auto frozen_mask() const noexcept -> std::span<const uint8_t>
  {
    return m_frozen.span();
  }

  [[nodiscard]] auto frozen_count(std::size_t base_idx, std::size_t len) const noexcept -> std::size_t
  {
    return static_cast<std::size_t>(m_frozen_prefix[base_idx + len] - m_frozen_prefix[base_idx]);
  }

  [[nodiscard]] auto unfrozen_indices() const noexcept -> std::span<const uint32_t>
  {
    return m_unfrozen_indices.span();
  }

  // Attach configured outer CRC (if any), place onto unfrozen coordinates, and run F^{\otimes n} (0 heap).
  [[nodiscard]] auto encode(
      std::span<const uint8_t> info_bits,
      std::span<uint8_t> codeword_out) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (info_bits.size() < m_k_info || codeword_out.size() < m_n)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    const auto payload = info_bits.first(m_k_info);
    switch (m_crc_mode)
    {
    case polar_crc_e::none:
      for (std::size_t i = 0; i < m_k_info; ++i)
      {
        m_msg_crc_scratch[i] = static_cast<uint8_t>(payload[i] & 1U);
      }
      break;
    case polar_crc_e::crc8:
      (void)crc8_smbus_t::attach_bits(payload, m_msg_crc_scratch.span());
      break;
    case polar_crc_e::crc11:
      (void)crc11_nr_t::attach_bits(payload, m_msg_crc_scratch.span());
      break;
    case polar_crc_e::crc16:
      (void)crc16_xmodem_t::attach_bits(payload, m_msg_crc_scratch.span());
      break;
    case polar_crc_e::crc24c:
      (void)crc24b_lte_t::attach_bits(payload, m_msg_crc_scratch.span());
      break;
    }

    auto out = codeword_out.first(m_n);
    std::fill_n(out.data(), m_n, uint8_t{0});
    for (std::size_t j = 0; j < m_k_total; ++j)
    {
      out[m_unfrozen_indices[j]] = m_msg_crc_scratch[j];
    }
    (void)polar_transform_inplace(out);
    return m_n;
  }

  [[nodiscard]] auto check_crc(std::span<const uint8_t> unfrozen_bits) const noexcept -> bool
  {
    if (unfrozen_bits.size() < m_k_total)
    {
      return false;
    }
    const auto frame = unfrozen_bits.first(m_k_total);
    switch (m_crc_mode)
    {
    case polar_crc_e::none:
      return true;
    case polar_crc_e::crc8:
      return crc8_smbus_t::check_bits(frame);
    case polar_crc_e::crc11:
      return crc11_nr_t::check_bits(frame);
    case polar_crc_e::crc16:
      return crc16_xmodem_t::check_bits(frame);
    case polar_crc_e::crc24c:
      return crc24b_lte_t::check_bits(frame);
    }
    return false;
  }

private:
  aligned_buffer_t<uint8_t> m_frozen;
  aligned_buffer_t<uint32_t> m_frozen_prefix;
  aligned_buffer_t<uint32_t> m_unfrozen_indices;
  aligned_buffer_t<uint8_t> m_u_scratch;
  aligned_buffer_t<uint8_t> m_msg_crc_scratch;

  std::size_t m_n = 0;
  unsigned m_n_stages = 0;
  std::size_t m_k_info = 0;
  std::size_t m_k_total = 0;
  polar_crc_e m_crc_mode = polar_crc_e::crc11;
  bool m_valid = false;
};

struct polar_decode_stats_t
{
  bool crc_passed = false;
  float winning_path_metric = 0.0f;
};

// Successive Cancellation (`list_size == 1`) & CRC-Aided Successive Cancellation
// List (`CA-SCL`, `list_size` in [1, 32]) Polar Decoder.
//
// Pre-allocates contiguous LLR/partial-sum binary trees for all `max_list_size`
// survivor paths once in `configure()`. Every `decode()` call executes with
// strictly zero dynamic heap allocations!
class polar_decoder_t
{
public:
  static constexpr std::size_t MAX_LIST_LIMIT = 32;

  polar_decoder_t() noexcept = default;

  polar_decoder_t(const polar_code_t& code, std::size_t max_list_size = 8) noexcept
  {
    (void)configure(code, max_list_size);
  }

  [[nodiscard]] auto configure(const polar_code_t& code, std::size_t max_list_size = 8) noexcept -> result_t<void>
  {
    m_valid = false;
    if (!code.valid() || max_list_size == 0 || max_list_size > MAX_LIST_LIMIT)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    const std::size_t n = code.codeword_size();
    const std::size_t tree_stride = 2 * n; // Level offset = (N - len) .. (N - len + len - 1)? Even simpler: 2*N - 2*len!

    if (!m_llr_trees.resize(max_list_size * tree_stride) ||
        !m_psum_trees.resize(max_list_size * tree_stride) ||
        !m_u_paths.resize(max_list_size * n) ||
        !m_cand_extract.resize(code.unfrozen_size()) ||
        !m_f32_scratch.resize(n))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    m_n = n;
    m_tree_stride = tree_stride;
    m_max_list = max_list_size;
    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto max_list_size() const noexcept -> std::size_t
  {
    return m_max_list;
  }

  // Decode floating-point LLRs (`L > 0` => bit 0, `L < 0` => bit 1) via SC (`list_size = 1`)
  // or CA-SCL (`list_size` in [2, max_list_size]). Zero heap allocations.
  [[nodiscard]] auto decode(
      const polar_code_t& code,
      std::span<const float> codeword_llrs,
      std::span<uint8_t> info_out,
      std::size_t list_size = 8) noexcept -> result_t<polar_decode_stats_t>
  {
    if (!m_valid || !code.valid() || code.codeword_size() != m_n ||
        list_size == 0 || list_size > m_max_list)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (codeword_llrs.size() < m_n || info_out.size() < code.info_size())
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    // Initialize single root path 0 with channel LLRs at top level (offset 0, length N).
    m_active_paths = 1;
    m_pm.fill(0.0f);
    float* root_llr = llr_node(0, m_n);
    for (std::size_t i = 0; i < m_n; ++i)
    {
      root_llr[i] = codeword_llrs[i];
    }

    decode_subtree(code, /*base_idx=*/0, /*len=*/m_n, list_size);

    // Sort surviving paths by path-metric penalty ascending (most likely path first).
    std::array<std::size_t, MAX_LIST_LIMIT> rank{};
    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      rank[l] = l;
    }
    std::sort(rank.begin(), rank.begin() + m_active_paths, [&](std::size_t a, std::size_t b)
              {
                return m_pm[a] < m_pm[b];
              });

    const auto unfrozen = code.unfrozen_indices();
    const std::size_t k_total = code.unfrozen_size();
    const std::size_t k_info = code.info_size();

    std::size_t chosen = rank[0];
    bool crc_ok = false;

    for (std::size_t r = 0; r < m_active_paths; ++r)
    {
      const std::size_t l = rank[r];
      const uint8_t* u_path = m_u_paths.data() + l * m_n;
      for (std::size_t j = 0; j < k_total; ++j)
      {
        m_cand_extract[j] = u_path[unfrozen[j]];
      }
      if (code.check_crc(m_cand_extract.span()))
      {
        chosen = l;
        crc_ok = true;
        break;
      }
    }

    const uint8_t* best_u = m_u_paths.data() + chosen * m_n;
    for (std::size_t j = 0; j < k_info; ++j)
    {
      info_out[j] = best_u[unfrozen[j]];
    }

    return polar_decode_stats_t{crc_ok, m_pm[chosen]};
  }

  // Decode quantized `llr8_t` inputs directly (zero heap allocations).
  [[nodiscard]] auto decode(
      const polar_code_t& code,
      std::span<const llr8_t> codeword_llrs,
      std::span<uint8_t> info_out,
      std::size_t list_size = 8,
      float inv_scale = 0.125f) noexcept -> result_t<polar_decode_stats_t>
  {
    if (!m_valid || codeword_llrs.size() < m_n)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    for (std::size_t i = 0; i < m_n; ++i)
    {
      m_f32_scratch[i] = static_cast<float>(codeword_llrs[i].raw) * inv_scale;
    }
    return decode(code, m_f32_scratch.span(), info_out, list_size);
  }

private:
  // Level offset inside a `2 * N`-element buffer for segment length `len` in {N, N/2, ..., 1}:
  // `2 * (N - len)` maps N -> 0 (size N), N/2 -> N (size N/2), ..., 1 -> 2N - 2 (size 1) with zero overlap!
  [[nodiscard]] SIG_ALWAYS_INLINE auto llr_node(std::size_t path, std::size_t len) noexcept -> float*
  {
    return m_llr_trees.data() + path * m_tree_stride + 2 * (m_n - len);
  }

  [[nodiscard]] SIG_ALWAYS_INLINE auto psum_node(std::size_t path, std::size_t len) noexcept -> uint8_t*
  {
    return m_psum_trees.data() + path * m_tree_stride + 2 * (m_n - len);
  }

  [[nodiscard]] SIG_ALWAYS_INLINE static auto f_minsum(float a, float b) noexcept -> float
  {
    const float mag = std::min(std::fabs(a), std::fabs(b));
    return ((a < 0.0f) != (b < 0.0f)) ? -mag : mag;
  }

  [[nodiscard]] SIG_ALWAYS_INLINE static auto pm_penalty(float llr, uint8_t bit) noexcept -> float
  {
    // Hardware/AFF3CT min-sum LLR path-metric penalty: max(0, -(1 - 2*bit) * llr).
    const float x = (bit == 0U) ? -llr : llr;
    return (x > 0.0f) ? x : 0.0f;
  }

  // Fork and prune SCL list paths given candidate penalties `{pm0[l], pm1[l]}` for each
  // active path `l`. Writes winning `bit` across all `len` partial-sum leaves (`fill_psum`)
  // and `u_paths[l * N + bit_u_idx] = bit` (exact unified helper for leaf and Repetition nodes).
  auto expand_binary_decision(
      std::size_t bit_u_idx,
      std::size_t psum_len,
      const std::array<float, MAX_LIST_LIMIT>& pm0,
      const std::array<float, MAX_LIST_LIMIT>& pm1,
      std::size_t list_limit) noexcept -> void
  {
    if (list_limit == 1)
    {
      const uint8_t bit = (pm1[0] < pm0[0]) ? uint8_t{1} : uint8_t{0};
      m_pm[0] = (bit == 0U) ? pm0[0] : pm1[0];
      std::fill_n(psum_node(0, psum_len), psum_len, bit);
      m_u_paths[bit_u_idx] = bit;
      return;
    }

    struct cand_t
    {
      float pm = 0.0f;
      uint16_t parent = 0;
      uint8_t bit = 0;
    };
    std::array<cand_t, 2 * MAX_LIST_LIMIT> cands{};
    const std::size_t num_cands = 2 * m_active_paths;

    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      cands[2 * l + 0] = {pm0[l], static_cast<uint16_t>(l), 0U};
      cands[2 * l + 1] = {pm1[l], static_cast<uint16_t>(l), 1U};
    }

    const std::size_t keep = std::min(num_cands, list_limit);
    if (num_cands > keep)
    {
      std::partial_sort(
          cands.begin(),
          cands.begin() + static_cast<std::ptrdiff_t>(keep),
          cands.begin() + static_cast<std::ptrdiff_t>(num_cands),
          [](const cand_t& a, const cand_t& b)
          {
            return a.pm < b.pm;
          });
    }

    std::array<uint8_t, MAX_LIST_LIMIT> ref_count{};
    std::array<int16_t, MAX_LIST_LIMIT> primary_cand{};
    primary_cand.fill(-1);

    for (std::size_t k = 0; k < keep; ++k)
    {
      const auto p = cands[k].parent;
      if (ref_count[p] == 0U)
      {
        primary_cand[p] = static_cast<int16_t>(k);
      }
      ++ref_count[p];
    }

    std::array<std::size_t, MAX_LIST_LIMIT> free_slots{};
    std::size_t num_free = 0;
    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      if (ref_count[l] == 0U)
      {
        free_slots[num_free++] = l;
      }
    }
    for (std::size_t l = m_active_paths; l < keep; ++l)
    {
      free_slots[num_free++] = l;
    }

    std::size_t free_cursor = 0;
    for (std::size_t k = 0; k < keep; ++k)
    {
      const auto p = cands[k].parent;
      if (static_cast<int16_t>(k) != primary_cand[p])
      {
        const std::size_t dst = free_slots[free_cursor++];
        clone_path_state(dst, p);
        m_pm[dst] = cands[k].pm;
        std::fill_n(psum_node(dst, psum_len), psum_len, cands[k].bit);
        m_u_paths[dst * m_n + bit_u_idx] = cands[k].bit;
      }
    }

    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      if (primary_cand[l] >= 0)
      {
        const auto& c = cands[static_cast<std::size_t>(primary_cand[l])];
        m_pm[l] = c.pm;
        std::fill_n(psum_node(l, psum_len), psum_len, c.bit);
        m_u_paths[l * m_n + bit_u_idx] = c.bit;
      }
    }

    m_active_paths = keep;
  }

  auto clone_path_state(std::size_t dst, std::size_t src) noexcept -> void
  {
    if (dst == src)
    {
      return;
    }
    std::copy_n(m_llr_trees.data() + src * m_tree_stride, m_tree_stride, m_llr_trees.data() + dst * m_tree_stride);
    std::copy_n(m_psum_trees.data() + src * m_tree_stride, m_tree_stride, m_psum_trees.data() + dst * m_tree_stride);
    std::copy_n(m_u_paths.data() + src * m_n, m_n, m_u_paths.data() + dst * m_n);
    m_pm[dst] = m_pm[src];
  }

  auto decode_subtree(
      const polar_code_t& code,
      std::size_t base_idx,
      std::size_t len,
      std::size_t list_limit) noexcept -> void
  {
    const std::size_t n_frozen = code.frozen_count(base_idx, len);

    // Fast-SSC Rate-0 node: all leaves in [base_idx .. base_idx + len) are frozen 0.
    if (n_frozen == len)
    {
      for (std::size_t l = 0; l < m_active_paths; ++l)
      {
        const float* llrs = llr_node(l, len);
        float add_pm = 0.0f;
        for (std::size_t j = 0; j < len; ++j)
        {
          add_pm += (llrs[j] < 0.0f) ? (-llrs[j]) : 0.0f;
        }
        m_pm[l] += add_pm;
        std::fill_n(psum_node(l, len), len, uint8_t{0});
        std::fill_n(m_u_paths.data() + l * m_n + base_idx, len, uint8_t{0});
      }
      return;
    }

    // Fast-SSC Repetition node (and leaf unfrozen when len == 1):
    // First `len - 1` bits are frozen 0, only `base_idx + len - 1` is unfrozen.
    if (n_frozen == len - 1 && code.frozen_mask()[base_idx + len - 1] == 0U)
    {
      std::array<float, MAX_LIST_LIMIT> pm0{};
      std::array<float, MAX_LIST_LIMIT> pm1{};
      for (std::size_t l = 0; l < m_active_paths; ++l)
      {
        if (len > 1)
        {
          std::fill_n(m_u_paths.data() + l * m_n + base_idx, len - 1, uint8_t{0});
        }
        const float* llrs = llr_node(l, len);
        float p0 = 0.0f;
        float p1 = 0.0f;
        for (std::size_t j = 0; j < len; ++j)
        {
          const float v = llrs[j];
          p0 += (v < 0.0f) ? (-v) : 0.0f;
          p1 += (v > 0.0f) ? v : 0.0f;
        }
        pm0[l] = m_pm[l] + p0;
        pm1[l] = m_pm[l] + p1;
      }
      expand_binary_decision(base_idx + len - 1, len, pm0, pm1, list_limit);
      return;
    }

    // Fast-SSC Rate-1 & SPC nodes in SC mode (`list_limit == 1`):
    if (list_limit == 1 &&
        (n_frozen == 0 || (n_frozen == 1 && code.frozen_mask()[base_idx] == 1U)))
    {
      const float* llrs = llr_node(0, len);
      uint8_t* psum = psum_node(0, len);
      uint8_t parity = 0U;
      float min_mag = 1.0e30f;
      std::size_t min_idx = 0;

      for (std::size_t j = 0; j < len; ++j)
      {
        const float v = llrs[j];
        const uint8_t b = (v < 0.0f) ? uint8_t{1} : uint8_t{0};
        psum[j] = b;
        parity ^= b;
        const float mag = std::fabs(v);
        if (mag < min_mag)
        {
          min_mag = mag;
          min_idx = j;
        }
      }
      if (n_frozen == 1 && parity != 0U)
      {
        psum[min_idx] ^= 1U;
      }
      uint8_t* u_dst = m_u_paths.data() + base_idx;
      std::copy_n(psum, len, u_dst);
      (void)polar_transform_inplace(std::span<uint8_t>{u_dst, len});
      if (n_frozen == 1)
      {
        u_dst[0] = 0U;
      }
      return;
    }

    const std::size_t half = len >> 1;

    // 1. Left f-step: L_child[j] = f(L_parent[j], L_parent[j + half]).
    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      const float* p_llr = llr_node(l, len);
      float* c_llr = llr_node(l, half);
      for (std::size_t j = 0; j < half; ++j)
      {
        c_llr[j] = f_minsum(p_llr[j], p_llr[j + half]);
      }
    }

    decode_subtree(code, base_idx, half, list_limit);

    // Save left partial sums into parent's first half `[0 .. half - 1]` and compute right g-step LLRs.
    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      const float* p_llr = llr_node(l, len);
      float* c_llr = llr_node(l, half);
      const uint8_t* c_psum = psum_node(l, half);
      uint8_t* p_psum = psum_node(l, len);

      for (std::size_t j = 0; j < half; ++j)
      {
        const uint8_t vl = c_psum[j];
        p_psum[j] = vl;
        c_llr[j] = (vl == 0U ? p_llr[j] : -p_llr[j]) + p_llr[j + half];
      }
    }

    decode_subtree(code, base_idx + half, half, list_limit);

    // Combine partial sums: p_psum[j] = v_left[j] ^ v_right[j], p_psum[j + half] = v_right[j].
    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      const uint8_t* c_psum = psum_node(l, half);
      uint8_t* p_psum = psum_node(l, len);
      for (std::size_t j = 0; j < half; ++j)
      {
        const uint8_t vr = c_psum[j];
        p_psum[j] = static_cast<uint8_t>(p_psum[j] ^ vr);
        p_psum[j + half] = vr;
      }
    }
  }

  aligned_buffer_t<float> m_llr_trees;
  aligned_buffer_t<uint8_t> m_psum_trees;
  aligned_buffer_t<uint8_t> m_u_paths;
  aligned_buffer_t<uint8_t> m_cand_extract;
  aligned_buffer_t<float> m_f32_scratch;
  std::array<float, MAX_LIST_LIMIT> m_pm{};

  std::size_t m_n = 0;
  std::size_t m_tree_stride = 0;
  std::size_t m_max_list = 0;
  std::size_t m_active_paths = 0;
  bool m_valid = false;
};

#endif // SIG_HOSTED

} // namespace sig
