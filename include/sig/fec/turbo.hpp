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
#include "sig/fec/interleaver.hpp"

namespace sig
{

#if SIG_HOSTED

// 3GPP TS 36.212 rate-1/3 Parallel Concatenated Convolutional Code (PCCC) Turbo Encoder.
//
// Constituent 8-state RSC encoders use G(D) = [1, (1 + D + D^3) / (1 + D^2 + D^3)]
// coupled through a contention-free QPP interleaver (`qpp_interleaver_t`), with
// dual trellis termination producing `3 * K + 12` coded bits:
// - `[0 .. 3*K - 1]`: triples (x_k, z_k, z'_k)
// - `[3*K .. 3*K + 5]`: Encoder 1 termination pairs (x_K, z_K, x_{K+1}, z_{K+1}, x_{K+2}, z_{K+2})
// - `[3*K + 6 .. 3*K + 11]`: Encoder 2 termination pairs (x'_K, z'_K, x'_{K+1}, z'_{K+1}, x'_{K+2}, z'_{K+2})
class turbo_encoder_t
{
public:
  static constexpr std::size_t TAIL_BITS = 12;

  turbo_encoder_t() noexcept = default;

  explicit turbo_encoder_t(std::size_t lte_block_size) noexcept
  {
    (void)configure_lte(lte_block_size);
  }

  turbo_encoder_t(std::size_t block_size, uint32_t qpp_f1, uint32_t qpp_f2) noexcept
  {
    (void)configure(block_size, qpp_f1, qpp_f2);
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

  [[nodiscard]] auto configure(std::size_t block_size, uint32_t qpp_f1, uint32_t qpp_f2) noexcept -> result_t<void>
  {
    m_valid = false;
    if (const auto r = m_qpp.configure(block_size, qpp_f1, qpp_f2); !r)
    {
      return r;
    }
    if (!m_interleaved.resize(block_size) ||
        !m_par1.resize(block_size) ||
        !m_par2.resize(block_size))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto block_size() const noexcept -> std::size_t
  {
    return m_qpp.size();
  }

  [[nodiscard]] auto coded_size() const noexcept -> std::size_t
  {
    return 3 * m_qpp.size() + TAIL_BITS;
  }

  // Encode `block_size()` unpacked {0, 1} bits into `coded_size()` unpacked {0, 1} bits (zero heap).
  [[nodiscard]] auto encode(
      std::span<const uint8_t> info_bits,
      std::span<uint8_t> coded_out) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t k = m_qpp.size();
    const std::size_t n_out = 3 * k + TAIL_BITS;
    if (info_bits.size() < k || coded_out.size() < n_out)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    (void)m_qpp.interleave(info_bits.first(k), m_interleaved.span());

    std::array<uint8_t, 6> tail1{};
    std::array<uint8_t, 6> tail2{};
    encode_rsc_constituent(info_bits.first(k), m_par1.span(), tail1);
    encode_rsc_constituent(m_interleaved.span(), m_par2.span(), tail2);

    for (std::size_t i = 0; i < k; ++i)
    {
      coded_out[3 * i + 0] = static_cast<uint8_t>(info_bits[i] & 1U);
      coded_out[3 * i + 1] = m_par1[i];
      coded_out[3 * i + 2] = m_par2[i];
    }
    for (std::size_t t = 0; t < 6; ++t)
    {
      coded_out[3 * k + t] = tail1[t];
      coded_out[3 * k + 6 + t] = tail2[t];
    }
    return n_out;
  }

private:
  static auto encode_rsc_constituent(
      std::span<const uint8_t> u_in,
      std::span<uint8_t> z_out,
      std::array<uint8_t, 6>& tail_out) noexcept -> void
  {
    uint32_t st = 0U; // bit 2 = s0 (D^1), bit 1 = s1 (D^2), bit 0 = s2 (D^3)
    for (std::size_t i = 0; i < u_in.size(); ++i)
    {
      const uint32_t u = u_in[i] & 1U;
      const uint32_t s0 = (st >> 2) & 1U;
      const uint32_t s1 = (st >> 1) & 1U;
      const uint32_t s2 = st & 1U;
      const uint32_t fb = u ^ s1 ^ s2;
      z_out[i] = static_cast<uint8_t>(fb ^ s0 ^ s2);
      st = (fb << 2) | (s0 << 1) | s1;
    }

    // 3 trellis termination steps forcing feedback `fb = 0` so `st -> 0`.
    for (std::size_t t = 0; t < 3; ++t)
    {
      const uint32_t s0 = (st >> 2) & 1U;
      const uint32_t s1 = (st >> 1) & 1U;
      const uint32_t s2 = st & 1U;
      const uint32_t u_tail = s1 ^ s2; // makes fb = u_tail ^ s1 ^ s2 == 0
      const uint32_t z_tail = s0 ^ s2; // fb (0) ^ s0 ^ s2
      tail_out[2 * t + 0] = static_cast<uint8_t>(u_tail);
      tail_out[2 * t + 1] = static_cast<uint8_t>(z_tail);
      st = (s0 << 1) | s1;
    }
  }

  qpp_interleaver_t m_qpp;
  aligned_buffer_t<uint8_t> m_interleaved;
  aligned_buffer_t<uint8_t> m_par1;
  aligned_buffer_t<uint8_t> m_par2;
  bool m_valid = false;
};

struct turbo_decode_stats_t
{
  std::size_t iterations_used = 0;
  bool converged = false;
};

// Iterative BCJR SISO Turbo Decoder (Normalized Max-Log-MAP and exact Jacobian Log-MAP).
//
// Pre-allocates all forward/backward state-metric buffers once in `configure*()`.
// Every `decode()` call executes with strictly zero dynamic heap allocations.
class turbo_decoder_t
{
public:
  static constexpr std::size_t NUM_STATES = 8;
  static constexpr std::size_t TAIL_BITS = 12;

  turbo_decoder_t() noexcept
  {
    init_trellis_tables();
  }

  explicit turbo_decoder_t(std::size_t lte_block_size) noexcept
  {
    init_trellis_tables();
    (void)configure_lte(lte_block_size);
  }

  turbo_decoder_t(std::size_t block_size, uint32_t qpp_f1, uint32_t qpp_f2) noexcept
  {
    init_trellis_tables();
    (void)configure(block_size, qpp_f1, qpp_f2);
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

  [[nodiscard]] auto configure(std::size_t block_size, uint32_t qpp_f1, uint32_t qpp_f2) noexcept -> result_t<void>
  {
    m_valid = false;
    if (const auto r = m_qpp.configure(block_size, qpp_f1, qpp_f2); !r)
    {
      return r;
    }
    if (!m_sys.resize(block_size) ||
        !m_sys_int.resize(block_size) ||
        !m_par1.resize(block_size) ||
        !m_par2.resize(block_size) ||
        !m_ext_1to2.resize(block_size) ||
        !m_ext_1to2_int.resize(block_size) ||
        !m_ext_2to1_int.resize(block_size) ||
        !m_ext_2to1.resize(block_size) ||
        !m_app.resize(block_size) ||
        !m_hard_a.resize(block_size) ||
        !m_hard_b.resize(block_size) ||
        !m_alpha.resize((block_size + 1) * NUM_STATES) ||
        !m_f32_scratch.resize(3 * block_size + TAIL_BITS))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto block_size() const noexcept -> std::size_t
  {
    return m_qpp.size();
  }

  [[nodiscard]] auto coded_size() const noexcept -> std::size_t
  {
    return 3 * m_qpp.size() + TAIL_BITS;
  }

  // Decode floating-point LLRs (`L > 0` => bit 0, `L < 0` => bit 1).
  // Set `exact_log_map = true` for exact Jacobian-logarithm Log-MAP, or `false`
  // (default) for fast Normalized Max-Log-MAP (0.75 extrinsic scaling).
  [[nodiscard]] auto decode(
      std::span<const float> coded_llrs,
      std::span<uint8_t> info_out,
      std::size_t max_iterations = 6,
      bool exact_log_map = false) noexcept -> result_t<turbo_decode_stats_t>
  {
    if (!m_valid || max_iterations == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t k = m_qpp.size();
    const std::size_t n_in = 3 * k + TAIL_BITS;
    if (coded_llrs.size() < n_in || info_out.size() < k)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    for (std::size_t i = 0; i < k; ++i)
    {
      m_sys[i] = coded_llrs[3 * i + 0];
      m_par1[i] = coded_llrs[3 * i + 1];
      m_par2[i] = coded_llrs[3 * i + 2];
    }
    (void)m_qpp.interleave(m_sys.span(), m_sys_int.span());

    std::array<float, 6> tail1{};
    std::array<float, 6> tail2{};
    for (std::size_t t = 0; t < 6; ++t)
    {
      tail1[t] = coded_llrs[3 * k + t];
      tail2[t] = coded_llrs[3 * k + 6 + t];
    }

    m_ext_2to1.fill(0.0f);
    const float ext_scale = exact_log_map ? 1.0f : 0.75f;
    std::size_t agree_streak = 0;
    std::size_t iters_done = 0;
    bool converged = false;

    for (std::size_t iter = 0; iter < max_iterations; ++iter)
    {
      iters_done = iter + 1;

      // Half-iteration 1: natural domain (sys + ext_2to1, par1, tail1).
      bcjr_siso(m_sys.span(), m_ext_2to1.span(), m_par1.span(), tail1, ext_scale, exact_log_map, m_ext_1to2.span(), m_app.span());
      for (std::size_t i = 0; i < k; ++i)
      {
        m_hard_a[i] = m_app[i] < 0.0f ? uint8_t{1} : uint8_t{0};
      }

      // Interleave extrinsic 1 -> 2.
      (void)m_qpp.interleave(m_ext_1to2.span(), m_ext_1to2_int.span());

      // Half-iteration 2: interleaved domain (sys_int + ext_1to2_int, par2, tail2).
      bcjr_siso(m_sys_int.span(), m_ext_1to2_int.span(), m_par2.span(), tail2, ext_scale, exact_log_map, m_ext_2to1_int.span(), m_app.span());

      // Deinterleave extrinsic 2 -> 1 and check cross-constituent hard-decision agreement.
      (void)m_qpp.deinterleave(m_ext_2to1_int.span(), m_ext_2to1.span());
      const auto perm = m_qpp.permutation();
      bool all_match = true;
      for (std::size_t i = 0; i < k; ++i)
      {
        const uint8_t bit_b = m_app[i] < 0.0f ? uint8_t{1} : uint8_t{0};
        m_hard_b[perm[i]] = bit_b;
        if (bit_b != m_hard_a[perm[i]])
        {
          all_match = false;
        }
      }

      if (all_match)
      {
        ++agree_streak;
        if (agree_streak >= 2)
        {
          converged = true;
          break;
        }
      }
      else
      {
        agree_streak = 0;
      }
    }

    // Final hard decisions in natural bit order from Decoder 2's deinterleaved APP.
    for (std::size_t i = 0; i < k; ++i)
    {
      const float total_llr = m_sys[i] + m_ext_1to2[i] + m_ext_2to1[i];
      info_out[i] = total_llr < 0.0f ? uint8_t{1} : uint8_t{0};
    }

    return turbo_decode_stats_t{iters_done, converged};
  }

  // Decode quantized `llr8_t` soft inputs directly (zero heap allocations).
  [[nodiscard]] auto decode(
      std::span<const llr8_t> coded_llrs,
      std::span<uint8_t> info_out,
      std::size_t max_iterations = 6,
      bool exact_log_map = false,
      float inv_scale = 0.125f) noexcept -> result_t<turbo_decode_stats_t>
  {
    const std::size_t n_in = coded_size();
    if (!m_valid || coded_llrs.size() < n_in)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    for (std::size_t i = 0; i < n_in; ++i)
    {
      m_f32_scratch[i] = static_cast<float>(coded_llrs[i].raw) * inv_scale;
    }
    return decode(m_f32_scratch.span().first(n_in), info_out, max_iterations, exact_log_map);
  }

private:
  auto init_trellis_tables() noexcept -> void
  {
    for (uint32_t st = 0; st < NUM_STATES; ++st)
    {
      const uint32_t s0 = (st >> 2) & 1U;
      const uint32_t s1 = (st >> 1) & 1U;
      const uint32_t s2 = st & 1U;
      for (uint32_t u = 0; u < 2; ++u)
      {
        const uint32_t fb = u ^ s1 ^ s2;
        const uint32_t par = fb ^ s0 ^ s2;
        const uint32_t ns = (fb << 2) | (s0 << 1) | s1;
        m_next_state[st][u] = static_cast<uint8_t>(ns);
        m_parity_out[st][u] = static_cast<uint8_t>(par);
      }
    }
  }

  [[nodiscard]] SIG_ALWAYS_INLINE static auto max_star(float a, float b, bool exact) noexcept -> float
  {
    const float hi = a > b ? a : b;
    if (!exact)
    {
      return hi;
    }
    const float diff = a > b ? (a - b) : (b - a);
    if (diff > 15.0f)
    {
      return hi;
    }
    return hi + std::log1pf(std::exp(-diff));
  }

  auto bcjr_siso(
      std::span<const float> sys,
      std::span<const float> apriori,
      std::span<const float> par,
      const std::array<float, 6>& tail,
      float ext_scale,
      bool exact,
      std::span<float> ext_out,
      std::span<float> app_out) noexcept -> void
  {
    constexpr float NEG_INF = -1.0e9f;
    const std::size_t k = sys.size();

    // 1. Forward recursion alpha_0 .. alpha_K.
    float* a0 = m_alpha.data();
    a0[0] = 0.0f;
    for (std::size_t s = 1; s < NUM_STATES; ++s)
    {
      a0[s] = NEG_INF;
    }

    for (std::size_t i = 0; i < k; ++i)
    {
      const float* cur_a = m_alpha.data() + i * NUM_STATES;
      float* nxt_a = m_alpha.data() + (i + 1) * NUM_STATES;
      for (std::size_t s = 0; s < NUM_STATES; ++s)
      {
        nxt_a[s] = NEG_INF;
      }

      const float hs = 0.5f * (sys[i] + apriori[i]);
      const float hp = 0.5f * par[i];

      for (std::size_t s = 0; s < NUM_STATES; ++s)
      {
        const float as = cur_a[s];
        const uint8_t ns0 = m_next_state[s][0];
        const uint8_t ns1 = m_next_state[s][1];
        const float g0 = hs + (m_parity_out[s][0] == 0U ? hp : -hp);
        const float g1 = -hs + (m_parity_out[s][1] == 0U ? hp : -hp);
        nxt_a[ns0] = max_star(nxt_a[ns0], as + g0, exact);
        nxt_a[ns1] = max_star(nxt_a[ns1], as + g1, exact);
      }

      // Normalize by state 0 metric to keep forward metrics bounded.
      const float norm = nxt_a[0];
      for (std::size_t s = 0; s < NUM_STATES; ++s)
      {
        nxt_a[s] -= norm;
      }
    }

    // 2. Backward initialization at terminated state 0 through the 3 tail transitions.
    std::array<float, NUM_STATES> beta{};
    std::array<float, NUM_STATES> next_beta{};
    beta[0] = 0.0f;
    for (std::size_t s = 1; s < NUM_STATES; ++s)
    {
      beta[s] = NEG_INF;
    }

    for (int t = 2; t >= 0; --t)
    {
      const float hs = 0.5f * tail[static_cast<std::size_t>(2 * t + 0)];
      const float hp = 0.5f * tail[static_cast<std::size_t>(2 * t + 1)];
      for (std::size_t s = 0; s < NUM_STATES; ++s)
      {
        const float g0 = hs + (m_parity_out[s][0] == 0U ? hp : -hp);
        const float g1 = -hs + (m_parity_out[s][1] == 0U ? hp : -hp);
        next_beta[s] = max_star(beta[m_next_state[s][0]] + g0, beta[m_next_state[s][1]] + g1, exact);
      }
      const float norm = next_beta[0];
      for (std::size_t s = 0; s < NUM_STATES; ++s)
      {
        beta[s] = next_beta[s] - norm;
      }
    }

    // 3. Backward recursion k - 1 .. 0 with on-the-fly APP & extrinsic extraction.
    for (std::size_t step = k; step > 0; --step)
    {
      const std::size_t i = step - 1;
      const float* cur_a = m_alpha.data() + i * NUM_STATES;
      const float l_in = sys[i] + apriori[i];
      const float hs = 0.5f * l_in;
      const float hp = 0.5f * par[i];

      float m0 = NEG_INF;
      float m1 = NEG_INF;

      for (std::size_t s = 0; s < NUM_STATES; ++s)
      {
        const float as = cur_a[s];
        const float g0 = hs + (m_parity_out[s][0] == 0U ? hp : -hp);
        const float g1 = -hs + (m_parity_out[s][1] == 0U ? hp : -hp);
        const float b0 = beta[m_next_state[s][0]] + g0;
        const float b1 = beta[m_next_state[s][1]] + g1;

        m0 = max_star(m0, as + b0, exact);
        m1 = max_star(m1, as + b1, exact);
        next_beta[s] = max_star(b0, b1, exact);
      }

      const float app = m0 - m1;
      app_out[i] = app;
      ext_out[i] = std::clamp((app - l_in) * ext_scale, -24.0f, 24.0f);

      const float norm = next_beta[0];
      for (std::size_t s = 0; s < NUM_STATES; ++s)
      {
        beta[s] = next_beta[s] - norm;
      }
    }
  }

  std::array<std::array<uint8_t, 2>, NUM_STATES> m_next_state{};
  std::array<std::array<uint8_t, 2>, NUM_STATES> m_parity_out{};

  qpp_interleaver_t m_qpp;
  aligned_buffer_t<float> m_sys;
  aligned_buffer_t<float> m_sys_int;
  aligned_buffer_t<float> m_par1;
  aligned_buffer_t<float> m_par2;
  aligned_buffer_t<float> m_ext_1to2;
  aligned_buffer_t<float> m_ext_1to2_int;
  aligned_buffer_t<float> m_ext_2to1_int;
  aligned_buffer_t<float> m_ext_2to1;
  aligned_buffer_t<float> m_app;
  aligned_buffer_t<uint8_t> m_hard_a;
  aligned_buffer_t<uint8_t> m_hard_b;
  aligned_buffer_t<float> m_alpha;
  aligned_buffer_t<float> m_f32_scratch;
  bool m_valid = false;
};

#endif // SIG_HOSTED

} // namespace sig
