// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/types.hpp"

#if SIG_HOSTED
#include "sig/simd/kernels.hpp"
#endif

namespace sig
{

enum class conv_term_e : uint8_t
{
  zero_tailed, // Appends K - 1 zero flush bits to return encoder to state 0
  truncated,   // No tail bits; decoder starts in state 0 and picks best final state
  tail_biting, // Circular trellis: initial state == final state (last K - 1 info bits)
};

// Feed-forward rate-1/R convolutional code specification (K in [3, 9], R in [2, 4]).
//
// Generator polynomials follow standard IEEE 802.11 / CCSDS / 3GPP octal/binary
// convention where bit (K - 1) is the current input tap D^0 and bit 0 is the
// oldest memory tap D^(K - 1). For example, WLAN K = 7 uses {0133u, 0171u}.
// `invert_mask` optionally inverts output stream r when `(invert_mask >> r) & 1`
// is set (e.g. CCSDS 131.0-B inverts G2 -> `invert_mask = 0b10`).
struct conv_code_spec_t
{
  unsigned constraint_len = 7;
  unsigned rate_inv = 2;
  std::array<uint16_t, 4> polys{0133U, 0171U, 0U, 0U};
  uint8_t invert_mask = 0U;
  conv_term_e termination = conv_term_e::zero_tailed;

  [[nodiscard]] constexpr auto valid() const noexcept -> bool
  {
    if (constraint_len < 3 || constraint_len > 9 || rate_inv < 2 || rate_inv > 4)
    {
      return false;
    }
    const uint16_t mask = static_cast<uint16_t>((1U << constraint_len) - 1U);
    for (unsigned r = 0; r < rate_inv; ++r)
    {
      if ((polys[r] & mask) == 0U)
      {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] constexpr auto memory() const noexcept -> std::size_t
  {
    return constraint_len - 1U;
  }

  [[nodiscard]] constexpr auto num_states() const noexcept -> std::size_t
  {
    return std::size_t{1} << (constraint_len - 1U);
  }

  [[nodiscard]] constexpr auto coded_length(std::size_t info_bits) const noexcept -> std::size_t
  {
    const std::size_t trellis_steps = (termination == conv_term_e::zero_tailed) ? (info_bits + memory()) : info_bits;
    return trellis_steps * rate_inv;
  }
};

namespace conv_presets
{

// IEEE 802.11a/g/n / DVB-T K = 7, rate 1/2: G0 = 133_8, G1 = 171_8.
[[nodiscard]] constexpr auto wlan_k7_r12(conv_term_e term = conv_term_e::zero_tailed) noexcept -> conv_code_spec_t
{
  return {7, 2, {0133U, 0171U, 0U, 0U}, 0U, term};
}

// CCSDS 131.0-B / NASA Voyager K = 7, rate 1/2: G1 = 171_8, G2 = 133_8 (with G2 inverted when `invert_g2` is true).
[[nodiscard]] constexpr auto ccsds_k7_r12(bool invert_g2 = false, conv_term_e term = conv_term_e::zero_tailed) noexcept -> conv_code_spec_t
{
  return {7, 2, {0171U, 0133U, 0U, 0U}, static_cast<uint8_t>(invert_g2 ? 0b10U : 0U), term};
}

// GSM TCH/FS K = 5, rate 1/2: G0 = 23_8, G1 = 33_8.
[[nodiscard]] constexpr auto gsm_k5_r12(conv_term_e term = conv_term_e::zero_tailed) noexcept -> conv_code_spec_t
{
  return {5, 2, {023U, 033U, 0U, 0U}, 0U, term};
}

// 3GPP LTE PBCH / PDCCH tail-biting K = 7, rate 1/3: (133_8, 171_8, 165_8).
[[nodiscard]] constexpr auto lte_k7_r13(conv_term_e term = conv_term_e::tail_biting) noexcept -> conv_code_spec_t
{
  return {7, 3, {0133U, 0171U, 0165U, 0U}, 0U, term};
}

// NASA / CCSDS K = 9, rate 1/2: (561_8, 753_8) (256 states).
[[nodiscard]] constexpr auto nasa_k9_r12(conv_term_e term = conv_term_e::zero_tailed) noexcept -> conv_code_spec_t
{
  return {9, 2, {0561U, 0753U, 0U, 0U}, 0U, term};
}

} // namespace conv_presets

// Periodic puncturing & depuncturing helper for higher code rates (2/3, 3/4, 5/6, 7/8).
struct puncture_pattern_t
{
  std::array<uint8_t, 16> mask{};
  std::size_t period = 0;

  [[nodiscard]] constexpr auto kept_per_period() const noexcept -> std::size_t
  {
    std::size_t cnt = 0;
    for (std::size_t i = 0; i < period; ++i)
    {
      cnt += (mask[i] != 0U) ? 1U : 0U;
    }
    return cnt;
  }

  [[nodiscard]] constexpr auto punctured_length(std::size_t mother_len) const noexcept -> std::size_t
  {
    if (period == 0)
    {
      return 0;
    }
    const std::size_t full = (mother_len / period) * kept_per_period();
    const std::size_t rem = mother_len % period;
    std::size_t tail = 0;
    for (std::size_t i = 0; i < rem; ++i)
    {
      tail += (mask[i] != 0U) ? 1U : 0U;
    }
    return full + tail;
  }

  [[nodiscard]] constexpr auto puncture_bits(
      std::span<const uint8_t> mother_bits,
      std::span<uint8_t> out_bits) const noexcept -> result_t<std::size_t>
  {
    if (period == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t need = punctured_length(mother_bits.size());
    if (out_bits.size() < need)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    std::size_t w = 0;
    for (std::size_t i = 0; i < mother_bits.size(); ++i)
    {
      if (mask[i % period] != 0U)
      {
        out_bits[w++] = mother_bits[i];
      }
    }
    return w;
  }

  // Insert neutral erasure LLR (0) at punctured mother-code positions.
  template <typename LlrT>
  [[nodiscard]] constexpr auto depuncture(
      std::type_identity_t<std::span<const LlrT>> punctured_llrs,
      std::span<LlrT> mother_llrs_out) const noexcept -> result_t<std::size_t>
  {
    if (period == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t need_in = punctured_length(mother_llrs_out.size());
    if (punctured_llrs.size() < need_in)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    std::size_t r = 0;
    for (std::size_t i = 0; i < mother_llrs_out.size(); ++i)
    {
      if (mask[i % period] != 0U)
      {
        mother_llrs_out[i] = punctured_llrs[r++];
      }
      else
      {
        mother_llrs_out[i] = LlrT{};
      }
    }
    return mother_llrs_out.size();
  }

  // IEEE 802.11 / DVB-T standard rate-2/3 puncturing from rate-1/2 mother code: [1, 1, 1, 0].
  [[nodiscard]] static constexpr auto ieee80211_r23() noexcept -> puncture_pattern_t
  {
    return {{1, 1, 1, 0}, 4};
  }

  // IEEE 802.11 / DVB-T standard rate-3/4 puncturing from rate-1/2 mother code: [1, 1, 1, 0, 0, 1].
  [[nodiscard]] static constexpr auto ieee80211_r34() noexcept -> puncture_pattern_t
  {
    return {{1, 1, 1, 0, 0, 1}, 6};
  }

  // IEEE 802.11 / DVB-T standard rate-5/6 puncturing from rate-1/2 mother code: [1, 1, 1, 0, 0, 1, 1, 0, 0, 1].
  [[nodiscard]] static constexpr auto ieee80211_r56() noexcept -> puncture_pattern_t
  {
    return {{1, 1, 1, 0, 0, 1, 1, 0, 0, 1}, 10};
  }

  // DVB-S / DVB-T standard rate-7/8 puncturing from rate-1/2 mother code.
  [[nodiscard]] static constexpr auto dvb_r78() noexcept -> puncture_pattern_t
  {
    return {{1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1}, 14};
  }
};

namespace detail
{

[[nodiscard]] constexpr auto reflect_poly_k(uint16_t poly, unsigned k) noexcept -> uint16_t
{
  uint16_t r = 0;
  for (unsigned i = 0; i < k; ++i)
  {
    r = static_cast<uint16_t>((r << 1) | ((poly >> i) & 1U));
  }
  return r;
}

[[nodiscard]] constexpr auto conv_output_codeword(
    uint32_t reg_k,
    unsigned rate_inv,
    const std::array<uint16_t, 4>& rev_polys,
    uint8_t invert_mask) noexcept -> uint8_t
{
  uint8_t code = 0;
  for (unsigned r = 0; r < rate_inv; ++r)
  {
    const auto bit = static_cast<uint8_t>((std::popcount(reg_k & rev_polys[r]) & 1) ^ ((invert_mask >> r) & 1U));
    code = static_cast<uint8_t>(code | (bit << r));
  }
  return code;
}

} // namespace detail

// Freestanding `constexpr`-capable feed-forward convolutional encoder.
class conv_encoder_t
{
public:
  constexpr conv_encoder_t() noexcept
  {
    sig::detail::check_constructor_settings(configure(conv_presets::wlan_k7_r12()));
  }

  explicit constexpr conv_encoder_t(const conv_code_spec_t& spec) noexcept
  {
    sig::detail::check_constructor_settings(configure(spec));
  }

  constexpr auto configure(const conv_code_spec_t& spec) noexcept -> result_t<void>
  {
    if (!spec.valid())
    {
      m_valid = false;
      return std::unexpected(error_e::invalid_argument);
    }
    m_spec = spec;
    for (unsigned r = 0; r < spec.rate_inv; ++r)
    {
      m_rev_polys[r] = detail::reflect_poly_k(spec.polys[r], spec.constraint_len);
    }
    m_state = 0;
    m_valid = true;
    return {};
  }

  constexpr auto reset(uint32_t state = 0) noexcept -> void
  {
    m_state = state & static_cast<uint32_t>(m_spec.num_states() - 1);
  }

  [[nodiscard]] constexpr auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] constexpr auto spec() const noexcept -> const conv_code_spec_t&
  {
    return m_spec;
  }

  [[nodiscard]] constexpr auto coded_length(std::size_t info_bits) const noexcept -> std::size_t
  {
    return m_spec.coded_length(info_bits);
  }

  // Encode a complete block of unpacked {0, 1} information bits into unpacked {0, 1} coded bits.
  [[nodiscard]] constexpr auto encode(
      std::span<const uint8_t> info_bits,
      std::span<uint8_t> coded_out) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t mem = m_spec.memory();
    if (m_spec.termination == conv_term_e::tail_biting && info_bits.size() < mem)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t out_len = m_spec.coded_length(info_bits.size());
    if (coded_out.size() < out_len)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    const auto state_mask = static_cast<uint32_t>(m_spec.num_states() - 1);
    uint32_t st = 0;
    if (m_spec.termination == conv_term_e::tail_biting)
    {
      // Pre-load the shift register with the last K - 1 info bits so final state == initial state.
      for (std::size_t i = info_bits.size() - mem; i < info_bits.size(); ++i)
      {
        st = ((st << 1) | (info_bits[i] & 1U)) & state_mask;
      }
    }

    std::size_t w = 0;
    for (const uint8_t b : info_bits)
    {
      const uint32_t reg_k = (st << 1) | (b & 1U);
      const uint8_t sym = detail::conv_output_codeword(reg_k, m_spec.rate_inv, m_rev_polys, m_spec.invert_mask);
      for (unsigned r = 0; r < m_spec.rate_inv; ++r)
      {
        coded_out[w++] = static_cast<uint8_t>((sym >> r) & 1U);
      }
      st = reg_k & state_mask;
    }

    if (m_spec.termination == conv_term_e::zero_tailed)
    {
      for (std::size_t t = 0; t < mem; ++t)
      {
        const uint32_t reg_k = st << 1;
        const uint8_t sym = detail::conv_output_codeword(reg_k, m_spec.rate_inv, m_rev_polys, m_spec.invert_mask);
        for (unsigned r = 0; r < m_spec.rate_inv; ++r)
        {
          coded_out[w++] = static_cast<uint8_t>((sym >> r) & 1U);
        }
        st = reg_k & state_mask;
      }
    }

    m_state = st;
    return w;
  }

private:
  conv_code_spec_t m_spec{};
  std::array<uint16_t, 4> m_rev_polys{};
  uint32_t m_state = 0;
  bool m_valid = false;
};

#if SIG_HOSTED

// Multi-ISA SIMD Soft/Hard Viterbi Decoder (K in [3, 9], rate 1/2..1/4).
//
// Pre-allocates the survivor decision matrix and branch-index LUTs once in
// `configure(spec, max_info_bits)`. Every `decode_*()` call executes with
// zero dynamic heap allocations, dispatching through `sig::simd::viterbi_forward`
// (PSHUFB/VPSHUFB/VTBL 16-entry LUT + saturating int16 ACS butterflies) and
// supporting zero-tailed, truncated, and WAVA wrap-around tail-biting modes!
class viterbi_decoder_t
{
public:
  viterbi_decoder_t() noexcept = default;

  viterbi_decoder_t(const conv_code_spec_t& spec, std::size_t max_info_bits = 4096) noexcept
  {
    sig::detail::check_constructor_settings(configure(spec, max_info_bits));
  }

  [[nodiscard]] auto configure(const conv_code_spec_t& spec, std::size_t max_info_bits = 4096) noexcept -> result_t<void>
  {
    m_valid = false;
    if (!spec.valid() || max_info_bits == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    m_spec = spec;
    m_max_info_bits = max_info_bits;
    const std::size_t n_states = spec.num_states();
    const std::size_t half = n_states / 2;
    const std::size_t max_steps = max_info_bits + spec.memory();

    for (unsigned r = 0; r < spec.rate_inv; ++r)
    {
      m_rev_polys[r] = detail::reflect_poly_k(spec.polys[r], spec.constraint_len);
    }

    if (!m_out_lo_u0.resize(half) ||
        !m_out_hi_u0.resize(half) ||
        !m_out_lo_u1.resize(half) ||
        !m_out_hi_u1.resize(half) ||
        !m_metrics_a.resize(n_states) ||
        !m_metrics_b.resize(n_states) ||
        !m_decisions.resize(max_steps * decision_row_bytes(n_states)) ||
        !m_llr_scratch.resize(max_steps * spec.rate_inv))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    for (std::size_t j = 0; j < half; ++j)
    {
      const auto s_lo = static_cast<uint32_t>(j);
      const auto s_hi = static_cast<uint32_t>(j + half);
      m_out_lo_u0[j] = detail::conv_output_codeword((s_lo << 1) | 0U, spec.rate_inv, m_rev_polys, spec.invert_mask);
      m_out_hi_u0[j] = detail::conv_output_codeword((s_hi << 1) | 0U, spec.rate_inv, m_rev_polys, spec.invert_mask);
      m_out_lo_u1[j] = detail::conv_output_codeword((s_lo << 1) | 1U, spec.rate_inv, m_rev_polys, spec.invert_mask);
      m_out_hi_u1[j] = detail::conv_output_codeword((s_hi << 1) | 1U, spec.rate_inv, m_rev_polys, spec.invert_mask);
    }

    // Symmetric when every generator taps both ends of the register (true of
    // all the presets): checked on the tables themselves.
    const auto all_streams = static_cast<uint8_t>((1U << spec.rate_inv) - 1U);
    bool symmetric = true;
    for (std::size_t j = 0; j < half; ++j)
    {
      const auto complement = static_cast<uint8_t>(~m_out_lo_u0[j] & all_streams);
      symmetric = symmetric && m_out_hi_u0[j] == complement && m_out_lo_u1[j] == complement && m_out_hi_u1[j] == m_out_lo_u0[j];
    }
    m_symmetric = symmetric;

    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto spec() const noexcept -> const conv_code_spec_t&
  {
    return m_spec;
  }

  [[nodiscard]] auto max_info_bits() const noexcept -> std::size_t
  {
    return m_max_info_bits;
  }

  // Decode quantized soft LLRs (`L > 0` => bit 0, `L < 0` => bit 1; `L == 0` => punctured erasure).
  // decode() is overloaded on the LLR type, as for every soft decoder in
  // sig::fec; decode_hard() takes {0, 1} bits, which are not LLRs.
  [[nodiscard]] auto decode(
      std::span<const llr8_t> coded_llrs,
      std::span<uint8_t> info_out,
      std::size_t wava_passes = 3) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t r_inv = m_spec.rate_inv;
    const std::size_t mem = m_spec.memory();
    if (coded_llrs.empty() || (coded_llrs.size() % r_inv) != 0)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t total_steps = coded_llrs.size() / r_inv;
    if (m_spec.termination == conv_term_e::zero_tailed && total_steps <= mem)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (m_spec.termination == conv_term_e::tail_biting && total_steps < mem)
    {
      return std::unexpected(error_e::invalid_size);
    }

    const std::size_t info_len = (m_spec.termination == conv_term_e::zero_tailed) ? (total_steps - mem) : total_steps;
    if (info_len > m_max_info_bits)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (info_out.size() < info_len)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    const std::size_t n_states = m_spec.num_states();

    int16_t* prev_m = m_metrics_a.data();
    int16_t* next_m = m_metrics_b.data();

    if (m_spec.termination == conv_term_e::tail_biting)
    {
      // Wrap-Around Viterbi Algorithm (WAVA, Shao-Lin-Fossorier):
      // Initialize all circular starting states equally (0), then run up to `wava_passes`
      // circular sweeps around the trellis until the winning final state matches the
      // traced-back initial state (or pick best state on the final pass).
      std::fill_n(prev_m, n_states, int16_t{0});
      const std::size_t passes = std::max<std::size_t>(1, wava_passes);
      std::size_t best_final = 0;

      for (std::size_t p = 0; p < passes; ++p)
      {
        run_forward_trellis(coded_llrs, total_steps, prev_m, next_m);
        best_final = argmax_state(prev_m, n_states);
        const std::size_t init_state = traceback_steps(total_steps, best_final, info_out.first(info_len));
        if (init_state == best_final)
        {
          return info_len;
        }
      }
      return info_len;
    }

    // Standard zero-tailed or truncated trellis starting from known state 0.
    constexpr int16_t NEG_INF = -16384;
    std::fill_n(prev_m, n_states, NEG_INF);
    prev_m[0] = 0;

    run_forward_trellis(coded_llrs, total_steps, prev_m, next_m);

    std::size_t final_state = 0;
    if (m_spec.termination == conv_term_e::truncated)
    {
      final_state = argmax_state(prev_m, n_states);
    }

    // Trace back through tail flush steps (if zero-tailed), then emit `info_len` decoded bits.
    std::size_t st = final_state;
    for (std::size_t t = total_steps; t > info_len; --t)
    {
      st = (st >> 1) | (decision(t - 1, st) << (mem - 1));
    }
    (void)traceback_steps(info_len, st, info_out.first(info_len));
    return info_len;
  }

  // Decode floating-point soft LLRs, quantized by `scale` into an `llr8_t`
  // scratch buffer with 0 heap. The leading arguments match the llr8_t form.
  [[nodiscard]] auto decode(
      std::span<const float> coded_llrs,
      std::span<uint8_t> info_out,
      std::size_t wava_passes = 3,
      float scale = 16.0f) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (coded_llrs.size() > m_llr_scratch.size())
    {
      return std::unexpected(error_e::invalid_size);
    }
    auto dst = m_llr_scratch.span().first(coded_llrs.size());
    simd::quantize_llr8(coded_llrs, scale, dst);
    return decode(dst, info_out, wava_passes);
  }

  // Hard-decision Hamming-distance Viterbi decoding on unpacked {0, 1} coded bits.
  [[nodiscard]] auto decode_hard(
      std::span<const uint8_t> coded_bits,
      std::span<uint8_t> info_out,
      std::size_t wava_passes = 3) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (coded_bits.size() > m_llr_scratch.size())
    {
      return std::unexpected(error_e::invalid_size);
    }
    for (std::size_t i = 0; i < coded_bits.size(); ++i)
    {
      m_llr_scratch[i] = llr8_t{(coded_bits[i] & 1U) != 0U ? -32 : 32};
    }
    return decode(m_llr_scratch.span().first(coded_bits.size()), info_out, wava_passes);
  }

private:
  auto run_forward_trellis(
      std::span<const llr8_t> coded_llrs,
      std::size_t total_steps,
      int16_t*& prev_m,
      int16_t*& next_m) noexcept -> void
  {
    // One call for the whole recursion: through a call a step (two, with the
    // dispatch), its nine arguments and the branch-metric table built around it
    // cost the decoder about as much as the add-compare-select itself.
    // Made here, not kept: it points into this decoder's buffers, which a copy
    // does not share.
    const simd::viterbi_trellis_t trellis{
        .out_lo_u0 = m_out_lo_u0.data(),
        .out_hi_u0 = m_out_hi_u0.data(),
        .out_lo_u1 = m_out_lo_u1.data(),
        .out_hi_u1 = m_out_hi_u1.data(),
        .half_states = m_spec.num_states() / 2,
        .rate_inv = m_spec.rate_inv,
        .symmetric = m_symmetric,
    };
    int16_t* const final_m = simd::viterbi_forward(
        trellis,
        coded_llrs.first(total_steps * m_spec.rate_inv),
        prev_m,
        next_m,
        m_decisions.data(),
        decision_row_bytes(m_spec.num_states()));
    next_m = (final_m == prev_m) ? next_m : prev_m;
    prev_m = final_m;
  }

  [[nodiscard]] static auto argmax_state(const int16_t* metrics, std::size_t n_states) noexcept -> std::size_t
  {
    std::size_t best = 0;
    int16_t best_val = metrics[0];
    for (std::size_t s = 1; s < n_states; ++s)
    {
      if (metrics[s] > best_val)
      {
        best_val = metrics[s];
        best = s;
      }
    }
    return best;
  }

  // Trace back `steps` transitions starting from `end_state` at step `steps`,
  // writing decoded bits into `out` and returning the initial state at step 0.
  auto traceback_steps(std::size_t steps, std::size_t end_state, std::span<uint8_t> out) const noexcept -> std::size_t
  {
    // half = n_states / 2 = 2^(memory - 1): a shift on the chain from one
    // step's state to the next, where a multiply by `half` cost two cycles more.
    const std::size_t top = m_spec.memory() - 1;
    std::size_t st = end_state;
    for (std::size_t t = steps; t > 0; --t)
    {
      out[t - 1] = static_cast<uint8_t>(st & 1U);
      st = (st >> 1) | (decision(t - 1, st) << top);
    }
    return st;
  }

  // Decisions are one bit per state (bit ns & 7 of byte ns / 8), in a row of at
  // least 8 bytes per step. As bytes per state they were 64 a step at K = 7,
  // 131 KB for a 2048-bit block: out of L1, so each load of the traceback, the
  // chain from one step's state to the next, waited on L2. Packed they are 16
  // KB, and up to 64 states a step's row is one 64-bit word whose address does
  // not depend on the state, so the load leaves that chain.
  [[nodiscard]] static constexpr auto decision_row_bytes(std::size_t n_states) noexcept -> std::size_t
  {
    return std::max<std::size_t>(8, n_states / 8);
  }

  [[nodiscard]] auto decision(std::size_t t, std::size_t st) const noexcept -> std::size_t
  {
    const std::size_t n_states = m_spec.num_states();
    const uint8_t* const row = m_decisions.data() + t * decision_row_bytes(n_states);
    if constexpr (std::endian::native == std::endian::little)
    {
      if (n_states <= 64)
      {
        uint64_t word = 0;
        std::memcpy(&word, row, sizeof word);
        return static_cast<std::size_t>((word >> st) & 1U);
      }
    }
    return static_cast<std::size_t>((row[st >> 3] >> (st & 7U)) & 1U);
  }

  conv_code_spec_t m_spec{};
  std::array<uint16_t, 4> m_rev_polys{};
  std::size_t m_max_info_bits = 0;

  aligned_buffer_t<uint8_t> m_out_lo_u0;
  aligned_buffer_t<uint8_t> m_out_hi_u0;
  aligned_buffer_t<uint8_t> m_out_lo_u1;
  aligned_buffer_t<uint8_t> m_out_hi_u1;
  bool m_symmetric = false;
  aligned_buffer_t<int16_t> m_metrics_a;
  aligned_buffer_t<int16_t> m_metrics_b;
  aligned_buffer_t<uint8_t> m_decisions;
  aligned_buffer_t<llr8_t> m_llr_scratch;
  bool m_valid = false;
};

#endif // SIG_HOSTED

} // namespace sig
