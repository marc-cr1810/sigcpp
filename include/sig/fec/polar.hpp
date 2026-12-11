// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/types.hpp"
#include "sig/fec/crc.hpp"
#include "sig/simd/kernels.hpp"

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
    sig::detail::check_constructor_settings(configure(codeword_n, info_k, crc_mode, design_snr_db));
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

namespace detail
{

constexpr uint32_t POLAR_SIGN = 0x80000000U;

// Scalar twins of the `simd::polar_*` kernels, used for the short nodes near the
// leaves where an indirect dispatch call would cost more than the butterfly itself.
SIG_ALWAYS_INLINE auto polar_f_inline(
    const float* parent,
    float* child,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  for (std::size_t j = 0; j < count; ++j)
  {
    const uint32_t a = std::bit_cast<uint32_t>(parent[j]);
    const uint32_t b = std::bit_cast<uint32_t>(parent[j + half]);
    const float ma = std::bit_cast<float>(a & ~POLAR_SIGN);
    const float mb = std::bit_cast<float>(b & ~POLAR_SIGN);
    const float m = (ma < mb) ? ma : mb;
    child[j] = std::bit_cast<float>(std::bit_cast<uint32_t>(m) | ((a ^ b) & POLAR_SIGN));
  }
}

SIG_ALWAYS_INLINE auto polar_g_inline(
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
    const uint32_t flip = (vl != 0U) ? POLAR_SIGN : 0U;
    child[j] = std::bit_cast<float>(p ^ flip) + parent[j + half];
  }
}

SIG_ALWAYS_INLINE auto polar_combine_inline(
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

SIG_ALWAYS_INLINE auto polar_hard_inline(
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
    mag[j] = std::bit_cast<float>(w & ~POLAR_SIGN);
    ones += b;
  }
  return ones & 1U;
}

SIG_ALWAYS_INLINE auto polar_metrics_inline(
    const float* llr,
    std::size_t len,
    float& p0_out,
    float& p1_out) noexcept -> void
{
  float p0 = 0.0f;
  float p1 = 0.0f;
  for (std::size_t j = 0; j < len; ++j)
  {
    const float v = llr[j];
    p0 += (v < 0.0f) ? -v : 0.0f;
    p1 += (v > 0.0f) ? v : 0.0f;
  }
  p0_out = p0;
  p1_out = p1;
}

} // namespace detail

// Successive Cancellation (`list_size == 1`) & CRC-Aided Successive Cancellation
// List (`CA-SCL`, `list_size` in [1, 32]) Polar Decoder with Fast-SSCL node pruning.
//
// Four structural choices keep throughput high:
//
// 1. Lazy per-depth path memory. A survivor references one LLR and one
//    partial-sum buffer per tree level out of a pooled slot array instead of
//    owning a private `2 * N` tree, so forking copies `log2(N) + 1` slot bytes
//    rather than `2 * N` floats. Every level is fully rewritten before it is
//    read again except the partial-sum prefix a node parks across its right
//    subtree, and only those bytes are ever copied.
// 2. Deterministic slot ownership. A path writing a level always claims the slot
//    with its own index, so there is no reference counting, no free-slot search
//    and no allocation bookkeeping on the fork path at all.
// 3. Fast-SSCL constituent nodes. Rate-0 (all-frozen), Repetition (single
//    trailing unfrozen bit), Rate-1 (no frozen bit) and SPC (single leading
//    frozen bit) subtrees are resolved in one pass over the node instead of
//    recursing to the leaves, and Rate-1 / SPC nodes split only on their
//    `ceil(log2(L))` least reliable positions - provably enough to preserve
//    CA-SCL error-rate performance.
// 4. No per-path information-bit array. The survivor's codeword estimate is
//    already in the root partial-sum buffer and `F^{\otimes n}` is self-inverse,
//    so the bits are recovered once per CRC candidate instead of being tracked
//    and copied on every fork.
//
// Every buffer is pre-allocated in `configure()`. `decode()` performs strictly
// zero dynamic heap allocations.
class polar_decoder_t
{
public:
  static constexpr std::size_t MAX_LIST_LIMIT = 32;

  // Maximum Fast-SSCL split count per Rate-1 / SPC node (covers `L` up to 32).
  static constexpr std::size_t MAX_SPLITS = 5;

  // Codewords decoded per vector lane set by `decode_batch`.
  static constexpr std::size_t BATCH_FRAMES = 8;

  polar_decoder_t() noexcept = default;

  polar_decoder_t(const polar_code_t& code, std::size_t max_list_size = 8) noexcept
  {
    sig::detail::check_constructor_settings(configure(code, max_list_size));
  }

  [[nodiscard]] auto configure(const polar_code_t& code, std::size_t max_list_size = 8) noexcept -> result_t<void>
  {
    m_valid = false;
    if (!code.valid() || max_list_size == 0 || max_list_size > MAX_LIST_LIMIT)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    const std::size_t n = code.codeword_size();
    const unsigned stages = code.stages();
    const std::size_t slot_stride = static_cast<std::size_t>(stages) + 1;

    // Level `d` holds `len = N >> d` elements, padded up to `LEVEL_PAD` so the
    // butterfly kernels can run a full vector even on the tiny levels near the
    // leaves. `max_list` slots live side by side inside each level's region.
    std::size_t pool_elems = 0;
    for (std::size_t d = 0; d < slot_stride; ++d)
    {
      const std::size_t len = n >> d;
      const std::size_t stride = std::max<std::size_t>(len, LEVEL_PAD);
      m_level_off[d] = pool_elems;
      m_level_stride[d] = stride;
      pool_elems += stride * max_list_size;
    }

    if (!m_llr_pool.resize(pool_elems, 0.0f) ||
        !m_psum_pool.resize(pool_elems, 0U) ||
        !m_llr_slot.resize(max_list_size * slot_stride) ||
        !m_psum_slot.resize(max_list_size * slot_stride) ||
        !m_psum_scratch.resize(max_list_size * n) ||
        !m_split_idx.resize(max_list_size * MAX_SPLITS) ||
        !m_split_mag.resize(max_list_size * MAX_SPLITS) ||
        !m_split_pair.resize(max_list_size) ||
        !m_mag.resize(n) ||
        !m_xhat.resize(n) ||
        !m_cand_extract.resize(n) ||
        !m_f32_scratch.resize(n) ||
        !m_bllr.resize(2 * n * BATCH_FRAMES, 0.0f) ||
        !m_bpsum.resize(2 * n * BATCH_FRAMES, 0U))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    m_n = n;
    m_stages = stages;
    m_slot_stride = slot_stride;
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

    reset_paths();
    float* root_llr = llr_own(0, m_n);
    for (std::size_t i = 0; i < m_n; ++i)
    {
      root_llr[i] = detail::saturate_llr(codeword_llrs[i], std::numeric_limits<float>::infinity()); // NaN -> 0, an erasure
    }

    decode_subtree(code, /*base_idx=*/0, /*len=*/m_n, list_size);

    // Sort surviving paths by path-metric penalty ascending (most likely path first).
    std::array<uint8_t, MAX_LIST_LIMIT> rank{};
    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      rank[l] = static_cast<uint8_t>(l);
    }
    std::sort(rank.begin(), rank.begin() + static_cast<std::ptrdiff_t>(m_active_paths), [&](uint8_t a, uint8_t b)
              {
                return m_pm[a] < m_pm[b];
              });

    std::size_t chosen = rank[0];
    bool crc_ok = false;
    for (std::size_t r = 0; r < m_active_paths; ++r)
    {
      extract_unfrozen(code, rank[r]);
      if (code.check_crc(std::span<const uint8_t>{m_cand_extract.data(), code.unfrozen_size()}))
      {
        chosen = rank[r];
        crc_ok = true;
        break;
      }
    }
    if (!crc_ok)
    {
      extract_unfrozen(code, chosen);
    }

    const std::size_t k_info = code.info_size();
    for (std::size_t j = 0; j < k_info; ++j)
    {
      info_out[j] = m_cand_extract[j];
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

  // ---- Inter-frame batch decoding -------------------------------------------
  //
  // Successive-cancellation decode of `frames` independent codewords of the same
  // code. The LLR and partial-sum trees are interleaved by frame -- element `j`
  // of frame `b` lives at `j * BATCH_FRAMES + b` -- so lane `b` of every vector
  // operation belongs to codeword `b`. Two things follow: the butterflies run
  // `half * BATCH_FRAMES` wide, and even a one-element node fills a vector,
  // where the single-frame decoder has to fall back to scalar code near the
  // leaves. This is the throughput path for BER simulation and multi-packet
  // frames; the tree is walked once per group of `BATCH_FRAMES`, so latency is
  // that of a whole group. List decoding branches per frame and is deliberately
  // not batched -- call `decode()` in a loop when `list_size > 1`.
  //
  // `codeword_llrs` holds `frames * N` LLRs frame-major, `info_out` takes
  // `frames * K` bits frame-major, and `crc_out`, if given, one flag per frame.
  // Returns how many frames passed CRC. Zero heap allocations.
  [[nodiscard]] auto decode_batch(
      const polar_code_t& code,
      std::span<const float> codeword_llrs,
      std::span<uint8_t> info_out,
      std::size_t frames,
      std::span<uint8_t> crc_out = {}) noexcept -> result_t<std::size_t>
  {
    if (!m_valid || !code.valid() || code.codeword_size() != m_n)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t k_info = code.info_size();
    if (codeword_llrs.size() < frames * m_n || info_out.size() < frames * k_info)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    const auto unfrozen = code.unfrozen_indices();
    const std::size_t k_total = code.unfrozen_size();
    std::size_t crc_passed = 0;

    for (std::size_t f0 = 0; f0 < frames; f0 += BATCH_FRAMES)
    {
      const std::size_t nb = std::min(BATCH_FRAMES, frames - f0);

      // Interleave the group's LLRs. Lanes past `nb` are zeroed, which is a
      // legal (maximally uncertain) LLR, so a short tail costs no branches
      // anywhere below this point.
      simd::polar_batch_interleave(
          codeword_llrs.data() + f0 * m_n, m_n, batch_llr(m_n), m_n, BATCH_FRAMES, nb);
      float* const root = batch_llr(m_n);
      for (std::size_t i = 0; i < m_n * BATCH_FRAMES; ++i)
      {
        root[i] = detail::saturate_llr(root[i], std::numeric_limits<float>::infinity()); // NaN -> 0, an erasure
      }

      decode_batch_subtree(code, /*base_idx=*/0, /*len=*/m_n);

      // `F^{\otimes n}` is self-inverse over GF(2), so one transform of the
      // codeword estimates recovers `u` -- and interleaved it is one vectorized
      // pass for the whole group, after which only the `K` unfrozen coordinates
      // need de-interleaving per frame instead of all `N`.
      uint8_t* est = batch_psum(m_n);
      simd::polar_batch_transform(est, m_n, BATCH_FRAMES);
      for (std::size_t b = 0; b < nb; ++b)
      {
        for (std::size_t j = 0; j < k_total; ++j)
        {
          m_cand_extract[j] = est[unfrozen[j] * BATCH_FRAMES + b];
        }
        const bool ok = code.check_crc(std::span<const uint8_t>{m_cand_extract.data(), k_total});
        crc_passed += ok ? 1U : 0U;
        if (f0 + b < crc_out.size())
        {
          crc_out[f0 + b] = ok ? uint8_t{1} : uint8_t{0};
        }
        std::copy_n(m_cand_extract.data(), k_info, info_out.data() + (f0 + b) * k_info);
      }
    }

    return crc_passed;
  }

private:
  // ---- Interleaved batch tree -----------------------------------------------
  //
  // One buffer per decoder, levels laid end to end: level `d` holds
  // `(N >> d) * BATCH_FRAMES` elements, so the level holding `len` starts at
  // `BATCH_FRAMES * (2N - 2 * len)`. Every offset is a multiple of
  // `2 * BATCH_FRAMES`, keeping each level vector-aligned.

  [[nodiscard]] SIG_ALWAYS_INLINE auto batch_llr(std::size_t len) noexcept -> float*
  {
    return m_bllr.data() + BATCH_FRAMES * 2 * (m_n - len);
  }

  [[nodiscard]] SIG_ALWAYS_INLINE auto batch_psum(std::size_t len) noexcept -> uint8_t*
  {
    return m_bpsum.data() + BATCH_FRAMES * 2 * (m_n - len);
  }

  auto decode_batch_subtree(
      const polar_code_t& code,
      std::size_t base_idx,
      std::size_t len) noexcept -> void
  {
    const std::size_t n_frozen = code.frozen_count(base_idx, len);
    const std::size_t wide = len * BATCH_FRAMES;

    // Rate-0: every leaf frozen to 0, and SC keeps no path metric to penalize.
    if (n_frozen == len)
    {
      std::fill_n(batch_psum(len), wide, uint8_t{0});
      return;
    }

    // Repetition (and the unfrozen leaf, `len == 1`): under SC the decision is
    // the sign of the node's LLR sum, since `p1 - p0 = sum_j llr[j]`.
    if (n_frozen == len - 1 && code.frozen_mask()[base_idx + len - 1] == 0U)
    {
      std::array<float, BATCH_FRAMES> sums{};
      simd::polar_batch_llr_sum(batch_llr(len), len, BATCH_FRAMES, sums.data());
      std::array<uint8_t, BATCH_FRAMES> bits{};
      for (std::size_t b = 0; b < BATCH_FRAMES; ++b)
      {
        bits[b] = static_cast<uint8_t>(sums[b] < 0.0f ? 1U : 0U);
      }
      uint8_t* ps = batch_psum(len);
      for (std::size_t j = 0; j < len; ++j)
      {
        std::copy_n(bits.data(), BATCH_FRAMES, ps + j * BATCH_FRAMES);
      }
      return;
    }

    // Rate-1: hard decisions, nothing to check.
    if (n_frozen == 0)
    {
      simd::polar_batch_hard(batch_llr(len), batch_psum(len), wide);
      return;
    }

    // SPC: hard decisions, then each frame flips its own least reliable
    // position if its own parity came out wrong.
    if (n_frozen == 1 && code.frozen_mask()[base_idx] == 1U)
    {
      std::array<uint8_t, BATCH_FRAMES> parity{};
      std::array<uint32_t, BATCH_FRAMES> argmin{};
      uint8_t* ps = batch_psum(len);
      simd::polar_batch_spc(batch_llr(len), ps, len, BATCH_FRAMES, parity.data(), argmin.data());
      for (std::size_t b = 0; b < BATCH_FRAMES; ++b)
      {
        ps[static_cast<std::size_t>(argmin[b]) * BATCH_FRAMES + b] ^= parity[b];
      }
      return;
    }

    // Interior node. Because frames are the minor axis, the butterflies are the
    // single-frame kernels run `half * BATCH_FRAMES` wide.
    const std::size_t half = len >> 1;
    const std::size_t hw = half * BATCH_FRAMES;
    const float* p_llr = batch_llr(len);
    float* c_llr = batch_llr(half);

    simd::polar_f_minsum(p_llr, c_llr, hw, hw);
    decode_batch_subtree(code, base_idx, half);

    uint8_t* p_psum = batch_psum(len);
    simd::polar_g_step(p_llr, batch_psum(half), c_llr, p_psum, hw, hw);
    decode_batch_subtree(code, base_idx + half, half);

    simd::polar_psum_combine(batch_psum(half), p_psum, hw, hw);
  }

  // ---- Pooled per-depth path memory -----------------------------------------

  [[nodiscard]] SIG_ALWAYS_INLINE auto level_of(std::size_t len) const noexcept -> std::size_t
  {
    return static_cast<std::size_t>(m_stages) - static_cast<std::size_t>(std::countr_zero(len));
  }

  [[nodiscard]] SIG_ALWAYS_INLINE auto llr_node(std::size_t path, std::size_t len) noexcept -> const float*
  {
    const std::size_t d = level_of(len);
    const std::size_t slot = m_llr_slot[path * m_slot_stride + d];
    return m_llr_pool.data() + m_level_off[d] + slot * m_level_stride[d];
  }

  [[nodiscard]] SIG_ALWAYS_INLINE auto psum_node(std::size_t path, std::size_t len) noexcept -> const uint8_t*
  {
    const std::size_t d = level_of(len);
    const std::size_t slot = m_psum_slot[path * m_slot_stride + d];
    return m_psum_pool.data() + m_level_off[d] + slot * m_level_stride[d];
  }

  // Claim a level for a full overwrite. A path always claims the slot carrying
  // its own index, which is what removes reference counting from the fork path:
  // the previous occupant of this level is dead by construction (every level is
  // rewritten for all survivors before it is read again).
  [[nodiscard]] SIG_ALWAYS_INLINE auto llr_own(std::size_t path, std::size_t len) noexcept -> float*
  {
    const std::size_t d = level_of(len);
    m_llr_slot[path * m_slot_stride + d] = static_cast<uint8_t>(path);
    return m_llr_pool.data() + m_level_off[d] + path * m_level_stride[d];
  }

  [[nodiscard]] SIG_ALWAYS_INLINE auto psum_own(std::size_t path, std::size_t len) noexcept -> uint8_t*
  {
    const std::size_t d = level_of(len);
    m_psum_slot[path * m_slot_stride + d] = static_cast<uint8_t>(path);
    return m_psum_pool.data() + m_level_off[d] + path * m_level_stride[d];
  }

  // Move every survivor's still-live partial-sum prefix at this level into the
  // buffer it owns. Reads all go through a scratch staging area first, because a
  // forked path may be reusing the pool slot that another survivor still points at.
  auto materialize_psum(std::size_t len, std::size_t copy_len) noexcept -> void
  {
    const std::size_t d = level_of(len);
    const std::size_t stride = m_level_stride[d];
    uint8_t* base = m_psum_pool.data() + m_level_off[d];

    uint32_t pending = 0U;
    for (std::size_t p = 0; p < m_active_paths; ++p)
    {
      const std::size_t cur = m_psum_slot[p * m_slot_stride + d];
      if (cur != p)
      {
        std::copy_n(base + cur * stride, copy_len, m_psum_scratch.data() + p * m_n);
        pending |= (1U << p);
      }
    }
    while (pending != 0U)
    {
      const auto p = static_cast<std::size_t>(std::countr_zero(pending));
      pending &= pending - 1U;
      std::copy_n(m_psum_scratch.data() + p * m_n, copy_len, base + p * stride);
      m_psum_slot[p * m_slot_stride + d] = static_cast<uint8_t>(p);
    }
  }

  auto reset_paths() noexcept -> void
  {
    m_active_paths = 1;
    m_split_count = 0;
    m_pm.fill(0.0f);
    for (std::size_t d = 0; d < m_slot_stride; ++d)
    {
      m_llr_slot[d] = 0U;
      m_psum_slot[d] = 0U;
    }
  }

  // O(log N) fork: inherit every level by index and copy only the per-path scalars.
  auto clone_path(std::size_t dst, std::size_t src) noexcept -> void
  {
    std::copy_n(m_llr_slot.data() + src * m_slot_stride, m_slot_stride, m_llr_slot.data() + dst * m_slot_stride);
    std::copy_n(m_psum_slot.data() + src * m_slot_stride, m_slot_stride, m_psum_slot.data() + dst * m_slot_stride);
    for (std::size_t t = 0; t < m_split_count; ++t)
    {
      m_split_idx[dst * MAX_SPLITS + t] = m_split_idx[src * MAX_SPLITS + t];
      m_split_mag[dst * MAX_SPLITS + t] = m_split_mag[src * MAX_SPLITS + t];
    }
    m_split_pair[dst] = m_split_pair[src];
    m_pm[dst] = m_pm[src];
  }

  auto extract_unfrozen(const polar_code_t& code, std::size_t path) noexcept -> void
  {
    // The root partial-sum buffer holds the survivor's codeword estimate and
    // `F^{\otimes n}` is self-inverse over GF(2), so one transform recovers `u`.
    std::copy_n(psum_node(path, m_n), m_n, m_xhat.data());
    simd::polar_transform_bytes(m_xhat.data(), m_n);

    const auto unfrozen = code.unfrozen_indices();
    const std::size_t k_total = code.unfrozen_size();
    for (std::size_t j = 0; j < k_total; ++j)
    {
      m_cand_extract[j] = m_xhat[unfrozen[j]];
    }
  }

  // Fork every survivor on one binary decision with candidate penalties
  // `{pm0[l], pm1[l]}`, prune back to `list_limit`, hand each survivor the
  // partial-sum buffer it owns, then let `apply(path, bit)` commit its bit.
  template <typename ApplyFn>
  auto fork_prune(
      const std::array<float, MAX_LIST_LIMIT>& pm0,
      const std::array<float, MAX_LIST_LIMIT>& pm1,
      std::size_t list_limit,
      std::size_t node_len,
      std::size_t keep_len,
      ApplyFn&& apply) noexcept -> void
  {
    if (list_limit == 1)
    {
      const uint8_t bit = (pm1[0] < pm0[0]) ? uint8_t{1} : uint8_t{0};
      m_pm[0] = (bit == 0U) ? pm0[0] : pm1[0];
      apply(std::size_t{0}, bit);
      return;
    }

    // Top-k selection over the `2 * L` candidate metrics, best branch of every
    // path first. That ordering fills the list from the most likely candidates,
    // so the second pass is almost entirely early rejects against the running
    // worst metric - one well-predicted compare per candidate.
    const std::size_t ncand = 2 * m_active_paths;
    const std::size_t keep = std::min(ncand, list_limit);

    std::array<float, MAX_LIST_LIMIT> sel_pm{};
    std::array<uint8_t, MAX_LIST_LIMIT> sel_code{};
    std::size_t cnt = 0;
    float worst = 0.0f;

    const auto insert_cand = [&](float pm, uint8_t code) noexcept
    {
      if (cnt == keep && !(pm < worst))
      {
        return;
      }
      std::size_t t = (cnt < keep) ? cnt : (keep - 1);
      while (t > 0 && sel_pm[t - 1] > pm)
      {
        sel_pm[t] = sel_pm[t - 1];
        sel_code[t] = sel_code[t - 1];
        --t;
      }
      sel_pm[t] = pm;
      sel_code[t] = code;
      cnt += (cnt < keep) ? 1U : 0U;
      worst = sel_pm[cnt - 1];
    };

    std::array<uint8_t, MAX_LIST_LIMIT> bit_lo{};
    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      bit_lo[l] = (pm1[l] < pm0[l]) ? uint8_t{1} : uint8_t{0};
      const float lo = (bit_lo[l] != 0U) ? pm1[l] : pm0[l];
      insert_cand(lo, static_cast<uint8_t>((l << 1) | bit_lo[l]));
    }
    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      const float hi = (bit_lo[l] != 0U) ? pm0[l] : pm1[l];
      insert_cand(hi, static_cast<uint8_t>((l << 1) | (bit_lo[l] ^ 1U)));
    }

    std::array<uint8_t, MAX_LIST_LIMIT> lo_surv{};
    std::array<uint8_t, MAX_LIST_LIMIT> hi_surv{};
    for (std::size_t k = 0; k < cnt; ++k)
    {
      const std::size_t parent = sel_code[k] >> 1;
      if ((sel_code[k] & 1U) == bit_lo[parent])
      {
        lo_surv[parent] = 1U;
      }
      else
      {
        hi_surv[parent] = 1U;
      }
    }

    // Each surviving path keeps its own index for its better branch; the second
    // branch, when it also survives, forks into a freed or fresh index.
    std::array<uint8_t, MAX_LIST_LIMIT> new_bit{};
    std::array<uint8_t, MAX_LIST_LIMIT> alive{};
    std::array<float, MAX_LIST_LIMIT> stay_pm{};
    std::array<uint8_t, MAX_LIST_LIMIT> free_slots{};
    std::array<uint8_t, MAX_LIST_LIMIT> fork_parent{};
    std::array<uint8_t, MAX_LIST_LIMIT> fork_bit{};
    std::array<float, MAX_LIST_LIMIT> fork_pm{};
    std::size_t num_free = 0;
    std::size_t num_forks = 0;

    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      if (lo_surv[l] == 0U && hi_surv[l] == 0U)
      {
        free_slots[num_free++] = static_cast<uint8_t>(l);
        continue;
      }
      alive[l] = 1U;
      const uint8_t stay_bit = (lo_surv[l] != 0U) ? bit_lo[l] : static_cast<uint8_t>(bit_lo[l] ^ 1U);
      new_bit[l] = stay_bit;
      stay_pm[l] = (stay_bit != 0U) ? pm1[l] : pm0[l];
      if (lo_surv[l] != 0U && hi_surv[l] != 0U)
      {
        const auto other = static_cast<uint8_t>(stay_bit ^ 1U);
        fork_parent[num_forks] = static_cast<uint8_t>(l);
        fork_bit[num_forks] = other;
        fork_pm[num_forks] = (other != 0U) ? pm1[l] : pm0[l];
        ++num_forks;
      }
    }
    for (std::size_t l = m_active_paths; l < keep; ++l)
    {
      free_slots[num_free++] = static_cast<uint8_t>(l);
    }

    // Forked copies first: a parent's metric must still be its pre-decision value.
    for (std::size_t e = 0; e < num_forks; ++e)
    {
      const std::size_t dst = free_slots[e];
      clone_path(dst, fork_parent[e]);
      m_pm[dst] = fork_pm[e];
      new_bit[dst] = fork_bit[e];
    }
    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      if (alive[l] != 0U)
      {
        m_pm[l] = stay_pm[l];
      }
    }

    m_active_paths = keep;
    if (keep_len != 0)
    {
      materialize_psum(node_len, keep_len);
    }
    for (std::size_t l = 0; l < keep; ++l)
    {
      apply(l, new_bit[l]);
    }
  }

  // Fast-SSCL Rate-1 (`is_spc == false`) and Single-Parity-Check (`is_spc == true`)
  // node: hard-decide the whole node in one pass, then split only on the
  // `ceil(log2(L))` least reliable positions.
  auto handle_rate1_node(std::size_t len, bool is_spc, std::size_t list_limit) noexcept -> void
  {
    const std::size_t reserved = is_spc ? 1U : 0U;
    std::size_t splits = 0;
    if (list_limit > 1)
    {
      const auto lg = static_cast<std::size_t>(std::bit_width(list_limit - 1));
      splits = std::min(std::min<std::size_t>(MAX_SPLITS, lg), len - reserved);
    }
    const std::size_t need = splits + reserved;
    m_split_count = splits;

    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      const float* llrs = llr_node(l, len);
      uint8_t* psum = psum_own(l, len);

      std::array<float, MAX_SPLITS + 1> mag{};
      std::array<uint32_t, MAX_SPLITS + 1> pos{};
      for (std::size_t t = 0; t < need; ++t)
      {
        mag[t] = 1.0e30f;
        pos[t] = 0U;
      }

      const uint32_t parity = (len >= SIMD_MIN)
                                  ? simd::polar_hard_decide(llrs, psum, m_mag.data(), len)
                                  : detail::polar_hard_inline(llrs, psum, m_mag.data(), len);

      // Collect the `need` least reliable positions: one compare per bit, with
      // the insertion branch taken only O(need * log len) times.
      if (need != 0)
      {
        const float* mags = m_mag.data();
        float thresh = 1.0e30f;
        for (std::size_t j = 0; j < len; ++j)
        {
          const float m = mags[j];
          if (m < thresh)
          {
            std::size_t t = need - 1;
            while (t > 0 && mag[t - 1] > m)
            {
              mag[t] = mag[t - 1];
              pos[t] = pos[t - 1];
              --t;
            }
            mag[t] = m;
            pos[t] = static_cast<uint32_t>(j);
            thresh = mag[need - 1];
          }
        }
      }

      if (is_spc)
      {
        // Restore even parity on the least reliable position; splits then toggle
        // that position together with a second one to stay inside the subcode.
        if (parity != 0U)
        {
          psum[pos[0]] = static_cast<uint8_t>(psum[pos[0]] ^ 1U);
          m_pm[l] += mag[0];
        }
        m_split_pair[l] = pos[0];
        const float bias = (parity != 0U) ? -mag[0] : mag[0];
        for (std::size_t t = 0; t < splits; ++t)
        {
          m_split_idx[l * MAX_SPLITS + t] = pos[t + 1];
          m_split_mag[l * MAX_SPLITS + t] = std::max(0.0f, mag[t + 1] + bias);
        }
      }
      else
      {
        m_split_pair[l] = NO_PAIR;
        for (std::size_t t = 0; t < splits; ++t)
        {
          m_split_idx[l * MAX_SPLITS + t] = pos[t];
          m_split_mag[l * MAX_SPLITS + t] = mag[t];
        }
      }
    }

    std::array<float, MAX_LIST_LIMIT> pm0{};
    std::array<float, MAX_LIST_LIMIT> pm1{};
    for (std::size_t t = 0; t < splits; ++t)
    {
      for (std::size_t l = 0; l < m_active_paths; ++l)
      {
        pm0[l] = m_pm[l];
        pm1[l] = m_pm[l] + m_split_mag[l * MAX_SPLITS + t];
      }
      fork_prune(pm0, pm1, list_limit, len, /*keep_len=*/len, [&](std::size_t path, uint8_t bit) noexcept
                 {
                   if (bit == 0U)
                   {
                     return;
                   }
                   uint8_t* ps = m_psum_pool.data() + m_level_off[level_of(len)] + path * m_level_stride[level_of(len)];
                   ps[m_split_idx[path * MAX_SPLITS + t]] ^= 1U;
                   const uint32_t pair = m_split_pair[path];
                   if (pair != NO_PAIR)
                   {
                     ps[pair] ^= 1U;
                   }
                 });
    }
    m_split_count = 0;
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
        float p0 = 0.0f;
        float p1 = 0.0f;
        if (len >= SIMD_MIN)
        {
          simd::polar_node_metrics(llr_node(l, len), len, p0, p1);
        }
        else
        {
          detail::polar_metrics_inline(llr_node(l, len), len, p0, p1);
        }
        m_pm[l] += p0;
        std::fill_n(psum_own(l, len), len, uint8_t{0});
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
        float p0 = 0.0f;
        float p1 = 0.0f;
        if (len >= SIMD_MIN)
        {
          simd::polar_node_metrics(llr_node(l, len), len, p0, p1);
        }
        else
        {
          detail::polar_metrics_inline(llr_node(l, len), len, p0, p1);
        }
        pm0[l] = m_pm[l] + p0;
        pm1[l] = m_pm[l] + p1;
      }
      m_split_count = 0;
      fork_prune(pm0, pm1, list_limit, len, /*keep_len=*/0, [&](std::size_t path, uint8_t bit) noexcept
                 {
                   std::fill_n(psum_own(path, len), len, bit);
                 });
      return;
    }

    // Fast-SSCL Rate-1 (no frozen leaf) and SPC (only the first leaf frozen) nodes.
    if (n_frozen == 0 || (n_frozen == 1 && code.frozen_mask()[base_idx] == 1U))
    {
      handle_rate1_node(len, /*is_spc=*/n_frozen == 1, list_limit);
      return;
    }

    const std::size_t half = len >> 1;
    const std::size_t count = half;

    // 1. Left f-step: L_child[j] = f(L_parent[j], L_parent[j + half]).
    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      const float* p_llr = llr_node(l, len);
      float* c_llr = llr_own(l, half);
      if (count >= SIMD_MIN)
      {
        simd::polar_f_minsum(p_llr, c_llr, half, count);
      }
      else
      {
        detail::polar_f_inline(p_llr, c_llr, half, count);
      }
    }

    decode_subtree(code, base_idx, half, list_limit);

    // 2. Park the left partial sums in the parent's first half and run the right g-step.
    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      const float* p_llr = llr_node(l, len);
      const uint8_t* c_psum = psum_node(l, half);
      uint8_t* p_psum = psum_own(l, len);
      float* c_llr = llr_own(l, half);
      if (count >= SIMD_MIN)
      {
        simd::polar_g_step(p_llr, c_psum, c_llr, p_psum, half, count);
      }
      else
      {
        detail::polar_g_inline(p_llr, c_psum, c_llr, p_psum, half, count);
      }
    }

    decode_subtree(code, base_idx + half, half, list_limit);

    // 3. Combine: p_psum[j] = v_left[j] ^ v_right[j], p_psum[j + half] = v_right[j].
    materialize_psum(len, half);
    for (std::size_t l = 0; l < m_active_paths; ++l)
    {
      const uint8_t* c_psum = psum_node(l, half);
      uint8_t* p_psum = m_psum_pool.data() + m_level_off[level_of(len)] + l * m_level_stride[level_of(len)];
      if (count >= SIMD_MIN)
      {
        simd::polar_psum_combine(c_psum, p_psum, half, count);
      }
      else
      {
        detail::polar_combine_inline(c_psum, p_psum, half, count);
      }
    }
  }

  static constexpr uint32_t NO_PAIR = 0xFFFFFFFFU;
  static constexpr std::size_t MAX_LEVELS = 32;
  static constexpr std::size_t LEVEL_PAD = 16;

  // Below this element count a dispatched kernel call costs more than the loop.
  static constexpr std::size_t SIMD_MIN = 32;


  aligned_buffer_t<float> m_llr_pool;
  aligned_buffer_t<uint8_t> m_psum_pool;
  aligned_buffer_t<uint8_t> m_llr_slot;
  aligned_buffer_t<uint8_t> m_psum_slot;
  aligned_buffer_t<uint8_t> m_psum_scratch;
  aligned_buffer_t<uint32_t> m_split_idx;
  aligned_buffer_t<float> m_split_mag;
  aligned_buffer_t<uint32_t> m_split_pair;
  aligned_buffer_t<float> m_mag;
  aligned_buffer_t<uint8_t> m_xhat;
  aligned_buffer_t<uint8_t> m_cand_extract;
  aligned_buffer_t<float> m_f32_scratch;
  aligned_buffer_t<float> m_bllr;
  aligned_buffer_t<uint8_t> m_bpsum;
  std::array<float, MAX_LIST_LIMIT> m_pm{};

  std::array<std::size_t, MAX_LEVELS> m_level_off{};
  std::array<std::size_t, MAX_LEVELS> m_level_stride{};

  std::size_t m_n = 0;
  unsigned m_stages = 0;
  std::size_t m_slot_stride = 0;
  std::size_t m_max_list = 0;
  std::size_t m_active_paths = 0;
  std::size_t m_split_count = 0;
  bool m_valid = false;
};

#endif // SIG_HOSTED

} // namespace sig
