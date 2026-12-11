// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/types.hpp"
#include "sig/fec/bits.hpp"

namespace sig
{

// Whether a PRBS is used as its generator produces it or inverted. ITU-T O.150
// transmits its 2^15 - 1 and 2^23 - 1 patterns inverted (zeros' longest run is
// then the register length); the register runs the same either way.
enum class prbs_output_e : uint8_t
{
  direct,
  inverted,
};

// Frame-synchronous additive (XOR) LFSR PRBS scrambler / descrambler.
//
// Convention:
// - `degree` in [2, 32] is the shift-register length m.
// - Bit 0 (LSB) of `m_state` holds delay stage x^-1, ..., bit (m - 1) holds x^-m.
// - `tap_mask` has bit (k - 1) set for each feedback tap x^-k in 1 + sum c_k x^-k.
//   For example, IEEE 802.11 WLAN 1 + x^-4 + x^-7 has degree = 7 and
//   tap_mask = (1u << 3) | (1u << 6) = 0x48.
// - At each step, `fb = popcount(m_state & tap_mask) & 1`, the register shifts
//   left by 1 (`m_state = ((m_state << 1) | fb) & reg_mask`), and the PRBS bit is
//   `fb`, or `fb ^ 1` with `prbs_output_e::inverted`.
//
// Because XOR is its own inverse, calling `process_bits` or `process_bytes` with
// the same initial seed scrambles on TX and descrambles on RX; for soft-decision
// receivers, `descramble_llrs` flips LLR signs wherever `prbs_bit == 1`!
class additive_scrambler_t
{
public:
  constexpr additive_scrambler_t() noexcept = default;

  constexpr additive_scrambler_t(
      unsigned degree,
      uint32_t tap_mask,
      uint32_t init_state,
      prbs_output_e output = prbs_output_e::direct) noexcept
  {
    sig::detail::check_constructor_settings(configure(degree, tap_mask, init_state, output));
  }

  [[nodiscard]] constexpr auto configure(
      unsigned degree,
      uint32_t tap_mask,
      uint32_t init_state,
      prbs_output_e output = prbs_output_e::direct) noexcept -> result_t<void>
  {
    if (degree < 2 || degree > 32)
    {
      m_valid = false;
      return std::unexpected(error_e::invalid_argument);
    }
    m_reg_mask = (degree == 32) ? ~0U : ((1U << degree) - 1U);
    m_tap_mask = tap_mask & m_reg_mask;
    m_init = init_state & m_reg_mask;
    if (m_tap_mask == 0U || m_init == 0U)
    {
      m_valid = false;
      return std::unexpected(error_e::invalid_argument);
    }
    m_state = m_init;
    m_out_xor = (output == prbs_output_e::inverted) ? 1U : 0U;
    m_valid = true;
    return {};
  }

  constexpr auto reset() noexcept -> void
  {
    m_state = m_init;
  }

  constexpr auto reset(uint32_t seed) noexcept -> void
  {
    m_state = seed & m_reg_mask;
  }

  [[nodiscard]] constexpr auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] constexpr auto state() const noexcept -> uint32_t
  {
    return m_state;
  }

  // Generate next PRBS bit in {0, 1}.
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto next_bit() noexcept -> uint8_t
  {
    const auto fb = static_cast<uint32_t>(std::popcount(m_state & m_tap_mask) & 1);
    m_state = ((m_state << 1) | fb) & m_reg_mask;
    return static_cast<uint8_t>(fb ^ m_out_xor);
  }

  // Scramble or descramble unpacked {0, 1} bits (in-place safe).
  constexpr auto process_bits(std::span<const uint8_t> in, std::span<uint8_t> out) noexcept -> std::size_t
  {
    const std::size_t n = in.size() < out.size() ? in.size() : out.size();
    for (std::size_t i = 0; i < n; ++i)
    {
      out[i] = static_cast<uint8_t>((in[i] & 1U) ^ next_bit());
    }
    return n;
  }

  // Scramble or descramble packed bytes according to `order` (in-place safe).
  constexpr auto process_bytes(
      std::span<const uint8_t> in,
      std::span<uint8_t> out,
      bit_order_e order = bit_order_e::msb_first) noexcept -> std::size_t
  {
    const std::size_t n = in.size() < out.size() ? in.size() : out.size();
    for (std::size_t b = 0; b < n; ++b)
    {
      uint8_t mask = 0;
      if (order == bit_order_e::msb_first)
      {
        for (int i = 7; i >= 0; --i)
        {
          mask = static_cast<uint8_t>(mask | (next_bit() << i));
        }
      }
      else
      {
        for (int i = 0; i < 8; ++i)
        {
          mask = static_cast<uint8_t>(mask | (next_bit() << i));
        }
      }
      out[b] = static_cast<uint8_t>(in[b] ^ mask);
    }
    return n;
  }

  // Soft-domain descrambling: negates LLRs where PRBS bit == 1 (`-llr8_t` is closed on [-127, +127]).
  constexpr auto descramble_llrs(std::span<const llr8_t> in, std::span<llr8_t> out) noexcept -> std::size_t
  {
    const std::size_t n = in.size() < out.size() ? in.size() : out.size();
    for (std::size_t i = 0; i < n; ++i)
    {
      out[i] = (next_bit() != 0U) ? (-in[i]) : in[i];
    }
    return n;
  }

  constexpr auto descramble_llrs(std::span<const float> in, std::span<float> out) noexcept -> std::size_t
  {
    const std::size_t n = in.size() < out.size() ? in.size() : out.size();
    for (std::size_t i = 0; i < n; ++i)
    {
      out[i] = (next_bit() != 0U) ? (-in[i]) : in[i];
    }
    return n;
  }

  // --- Standard communications presets -------------------------------------

  // IEEE 802.11a/g/n/ac/ax WLAN: S(x) = x^7 + x^4 + 1 (default all-ones 0x7F seed).
  [[nodiscard]] static constexpr auto ieee80211(uint32_t seed = 0x7FU) noexcept -> additive_scrambler_t
  {
    return additive_scrambler_t{7, (1U << 3) | (1U << 6), seed};
  }

  // DVB-S / DVB-T energy dispersal (EN 300 421, EN 300 744): 1 + x^14 + x^15,
  // registers 1 to 15 loaded with 100101010000000 at the start of every eighth
  // packet. Register k is bit k - 1 here, so that is 0x00A9, and the sequence
  // starts 03 F6 08 34 30 B8 A3 93. Framing (which bytes it skips) is the
  // caller's. (Before 0.2 the default seed was the start value bit-reversed,
  // 0x4A80, which does not produce the DVB sequence.)
  [[nodiscard]] static constexpr auto dvb(uint32_t seed = 0x00A9U) noexcept -> additive_scrambler_t
  {
    return additive_scrambler_t{15, (1U << 13) | (1U << 14), seed};
  }

  // CCSDS 131.0-B pseudo-randomizer: h(x) = x^8 + x^7 + x^5 + x^3 + 1 from the
  // all-ones state, so a frame's sequence starts FF 48 0E C0 9A 0D ...
  //
  // This class's register holds the last eight output bits and outputs its
  // feedback, so the standard's taps land at 1, 3, 5 and 8, and its all-ones
  // starting register is the state 0x58 here: the eight bits that precede the
  // sequence. The standard fixes the starting state, so there is no seed; call
  // reset() at each frame. (Before 0.2 this preset had the taps reversed and
  // did not produce the CCSDS sequence.)
  [[nodiscard]] static constexpr auto ccsds() noexcept -> additive_scrambler_t
  {
    return additive_scrambler_t{8, (1U << 0) | (1U << 2) | (1U << 4) | (1U << 7), 0x58U};
  }

  // ITU-T O.150 2^15 - 1 pattern: 1 + x^14 + x^15, inverted as O.150 specifies
  // (longest run: 15 zeros). Pass prbs_output_e::direct for the uninverted
  // generator output, which some equipment uses. (Before 0.2 it was direct.)
  [[nodiscard]] static constexpr auto prbs15(
      uint32_t seed = 0x7FFFU,
      prbs_output_e output = prbs_output_e::inverted) noexcept -> additive_scrambler_t
  {
    return additive_scrambler_t{15, (1U << 13) | (1U << 14), seed, output};
  }

  // ITU-T O.150 2^23 - 1 pattern: 1 + x^18 + x^23, inverted as O.150 specifies
  // (longest run: 23 zeros). (Before 0.2 it was direct.)
  [[nodiscard]] static constexpr auto prbs23(
      uint32_t seed = 0x7FFFFFU,
      prbs_output_e output = prbs_output_e::inverted) noexcept -> additive_scrambler_t
  {
    return additive_scrambler_t{23, (1U << 17) | (1U << 22), seed, output};
  }

private:
  uint32_t m_tap_mask = (1U << 3) | (1U << 6);
  uint32_t m_reg_mask = 0x7FU;
  uint32_t m_init = 0x7FU;
  uint32_t m_state = 0x7FU;
  uint32_t m_out_xor = 0U;
  bool m_valid = true;
};

// Self-synchronizing (multiplicative) LFSR scrambler & descrambler.
//
// TX: y[n] = x[n] ^ popcount(state & tap_mask), then shifts y[n] into `state`.
// RX: x_hat[n] = y[n] ^ popcount(state & tap_mask), then shifts y[n] into `state`.
// Automatically synchronizes after `degree` error-free received bits with no
// frame-boundary reset required (e.g. G3RUH / AX.25 9600-baud `1 + x^-12 + x^-17`
// or ITU-T V.34 `1 + x^-18 + x^-23`).
class multiplicative_scrambler_t
{
public:
  constexpr multiplicative_scrambler_t() noexcept = default;

  constexpr multiplicative_scrambler_t(unsigned degree, uint32_t tap_mask, uint32_t init_state = 0U) noexcept
  {
    sig::detail::check_constructor_settings(configure(degree, tap_mask, init_state));
  }

  [[nodiscard]] constexpr auto configure(unsigned degree, uint32_t tap_mask, uint32_t init_state = 0U) noexcept
      -> result_t<void>
  {
    if (degree < 2 || degree > 32)
    {
      m_valid = false;
      return std::unexpected(error_e::invalid_argument);
    }
    m_reg_mask = (degree == 32) ? ~0U : ((1U << degree) - 1U);
    m_tap_mask = tap_mask & m_reg_mask;
    if (m_tap_mask == 0U)
    {
      m_valid = false;
      return std::unexpected(error_e::invalid_argument);
    }
    m_init = init_state & m_reg_mask;
    m_state = m_init;
    m_valid = true;
    return {};
  }

  constexpr auto reset() noexcept -> void
  {
    m_state = m_init;
  }

  [[nodiscard]] constexpr auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto scramble_bit(uint8_t in_bit) noexcept -> uint8_t
  {
    const auto fb = static_cast<uint32_t>(std::popcount(m_state & m_tap_mask) & 1);
    const uint32_t y = (in_bit & 1U) ^ fb;
    m_state = ((m_state << 1) | y) & m_reg_mask;
    return static_cast<uint8_t>(y);
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto descramble_bit(uint8_t rx_bit) noexcept -> uint8_t
  {
    const uint32_t y = rx_bit & 1U;
    const auto fb = static_cast<uint32_t>(std::popcount(m_state & m_tap_mask) & 1);
    m_state = ((m_state << 1) | y) & m_reg_mask;
    return static_cast<uint8_t>(y ^ fb);
  }

  constexpr auto scramble_bits(std::span<const uint8_t> in, std::span<uint8_t> out) noexcept -> std::size_t
  {
    const std::size_t n = in.size() < out.size() ? in.size() : out.size();
    for (std::size_t i = 0; i < n; ++i)
    {
      out[i] = scramble_bit(in[i]);
    }
    return n;
  }

  constexpr auto descramble_bits(std::span<const uint8_t> in, std::span<uint8_t> out) noexcept -> std::size_t
  {
    const std::size_t n = in.size() < out.size() ? in.size() : out.size();
    for (std::size_t i = 0; i < n; ++i)
    {
      out[i] = descramble_bit(in[i]);
    }
    return n;
  }

  // Amateur satellite G3RUH / K9NG scrambler: 1 + x^-12 + x^-17.
  [[nodiscard]] static constexpr auto g3ruh(uint32_t init_state = 0U) noexcept -> multiplicative_scrambler_t
  {
    return multiplicative_scrambler_t{17, (1U << 11) | (1U << 16), init_state};
  }

  // ITU-T V.34 / SONET / SDH style 23-stage: 1 + x^-18 + x^-23.
  [[nodiscard]] static constexpr auto itu_v34(uint32_t init_state = 0U) noexcept -> multiplicative_scrambler_t
  {
    return multiplicative_scrambler_t{23, (1U << 17) | (1U << 22), init_state};
  }

private:
  uint32_t m_tap_mask = (1U << 11) | (1U << 16);
  uint32_t m_reg_mask = (1U << 17) - 1U;
  uint32_t m_init = 0U;
  uint32_t m_state = 0U;
  bool m_valid = true;
};

} // namespace sig
