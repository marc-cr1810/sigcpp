// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "sig/core/config.hpp"
#include "sig/core/error.hpp"

#if SIG_HOSTED
#include "sig/simd/kernels.hpp"
#endif

namespace sig
{

namespace detail
{

template <unsigned Width>
using crc_value_t = std::conditional_t<(Width <= 8), uint8_t,
                                       std::conditional_t<(Width <= 16), uint16_t,
                                                          std::conditional_t<(Width <= 32), uint32_t, uint64_t>>>;

[[nodiscard]] constexpr auto reflect_bits(uint64_t v, unsigned width) noexcept -> uint64_t
{
  uint64_t r = 0;
  for (unsigned i = 0; i < width; ++i)
  {
    r = (r << 1) | ((v >> i) & 1ULL);
  }
  return r;
}

} // namespace detail

// Generic parameterized CRC following the Rocksoft / "Catalogue of parametrised
// CRC algorithms" model: CRC(Width, Poly, Init, RefIn, RefOut, XorOut).
//
// * `compute(bytes)` / `update(bytes)`: byte-oriented, 256-entry `constexpr`
//   table (requires Width >= 8). CRC-32 (IEEE) and CRC-32C are transparently
//   accelerated at runtime via PCLMULQDQ folding / the SSE4.2 CRC32 instruction.
// * `compute_bits(bits)`: bit-serial over unpacked {0, 1} bits in transmission
//   order (any Width in [1, 64]), as used by 3GPP / DVB transport-block CRCs.
//   For RefIn specs, compute(bytes) == compute_bits(unpack_bits(bytes, lsb_first)).
// * `attach_bits` / `check_bits`: append / verify CRC parity bits MSB-first.
template <unsigned Width, uint64_t Poly, uint64_t Init, bool RefIn, bool RefOut, uint64_t XorOut>
class crc_t
{
  static_assert(Width >= 1 && Width <= 64, "crc_t Width must be in [1, 64]");

public:
  using value_t = detail::crc_value_t<Width>;

  static constexpr unsigned WIDTH = Width;
  static constexpr uint64_t MASK = (Width == 64) ? ~0ULL : ((1ULL << Width) - 1ULL);
  static constexpr uint64_t POLY = Poly & MASK;
  static constexpr uint64_t INIT = Init & MASK;
  static constexpr uint64_t XOR_OUT = XorOut & MASK;
  static constexpr bool REF_IN = RefIn;
  static constexpr bool REF_OUT = RefOut;

  constexpr crc_t() noexcept = default;

  constexpr auto reset() noexcept -> void
  {
    m_reg = initial_register();
  }

  // Feed bytes (Width >= 8 only).
  constexpr auto update(std::span<const uint8_t> bytes) noexcept -> crc_t&
  {
    static_assert(Width >= 8, "byte-wise crc_t::update requires Width >= 8; use compute_bits()");
    m_reg = update_register(m_reg, bytes);
    return *this;
  }

  [[nodiscard]] constexpr auto finalize() const noexcept -> value_t
  {
    return finalize_register(m_reg);
  }

  [[nodiscard]] static constexpr auto compute(std::span<const uint8_t> bytes) noexcept -> value_t
  {
    static_assert(Width >= 8, "byte-wise crc_t::compute requires Width >= 8; use compute_bits()");
    return finalize_register(update_register(initial_register(), bytes));
  }

  [[nodiscard]] static constexpr auto compute_bits(std::span<const uint8_t> bits) noexcept -> value_t
  {
    constexpr uint64_t TOP = 1ULL << (Width - 1);
    uint64_t reg = INIT;
    for (const uint8_t b : bits)
    {
      const bool fb = (((reg & TOP) != 0U) ? 1U : 0U) ^ (b & 1U);
      reg = (reg << 1) & MASK;
      if (fb)
      {
        reg ^= POLY;
      }
    }
    if constexpr (RefOut)
    {
      reg = detail::reflect_bits(reg, Width);
    }
    return static_cast<value_t>((reg ^ XOR_OUT) & MASK);
  }

  // out_bits = payload_bits || CRC (MSB-first). Returns payload.size() + Width.
  [[nodiscard]] static constexpr auto attach_bits(std::span<const uint8_t> payload_bits, std::span<uint8_t> out_bits) noexcept -> result_t<std::size_t>
  {
    const std::size_t total = payload_bits.size() + Width;
    if (out_bits.size() < total)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    const uint64_t crc = compute_bits(payload_bits);
    for (std::size_t i = 0; i < payload_bits.size(); ++i)
    {
      out_bits[i] = static_cast<uint8_t>(payload_bits[i] & 1U);
    }
    for (unsigned i = 0; i < Width; ++i)
    {
      out_bits[payload_bits.size() + i] = static_cast<uint8_t>((crc >> (Width - 1 - i)) & 1ULL);
    }
    return total;
  }

  // True when the trailing Width bits equal the CRC over the preceding bits.
  [[nodiscard]] static constexpr auto check_bits(std::span<const uint8_t> frame_bits) noexcept -> bool
  {
    if (frame_bits.size() < Width)
    {
      return false;
    }
    const std::size_t payload = frame_bits.size() - Width;
    const uint64_t crc = compute_bits(frame_bits.first(payload));
    for (unsigned i = 0; i < Width; ++i)
    {
      if (static_cast<uint8_t>((crc >> (Width - 1 - i)) & 1ULL) != (frame_bits[payload + i] & 1U))
      {
        return false;
      }
    }
    return true;
  }

private:
  static constexpr bool IS_CRC32_IEEE = (Width == 32 && POLY == 0x04C11DB7ULL && RefIn);
  static constexpr bool IS_CRC32C = (Width == 32 && POLY == 0x1EDC6F41ULL && RefIn);

  static consteval auto make_table() noexcept -> std::array<uint64_t, 256>
  {
    std::array<uint64_t, 256> tbl{};
    if constexpr (Width >= 8)
    {
      if constexpr (RefIn)
      {
        const uint64_t rpoly = detail::reflect_bits(POLY, Width);
        for (uint64_t i = 0; i < 256; ++i)
        {
          uint64_t c = i;
          for (int b = 0; b < 8; ++b)
          {
            c = (c & 1ULL) != 0U ? ((c >> 1) ^ rpoly) : (c >> 1);
          }
          tbl[i] = c & MASK;
        }
      }
      else
      {
        constexpr uint64_t TOP = 1ULL << (Width - 1);
        for (uint64_t i = 0; i < 256; ++i)
        {
          uint64_t c = (i << (Width - 8)) & MASK;
          for (int b = 0; b < 8; ++b)
          {
            c = (c & TOP) != 0U ? (((c << 1) ^ POLY) & MASK) : ((c << 1) & MASK);
          }
          tbl[i] = c;
        }
      }
    }
    return tbl;
  }

  static constexpr std::array<uint64_t, 256> TABLE = make_table();

  [[nodiscard]] static constexpr auto initial_register() noexcept -> uint64_t
  {
    if constexpr (RefIn)
    {
      return detail::reflect_bits(INIT, Width);
    }
    else
    {
      return INIT;
    }
  }

  [[nodiscard]] static constexpr auto update_register(uint64_t reg, std::span<const uint8_t> bytes) noexcept -> uint64_t
  {
#if SIG_HOSTED
    if !consteval
    {
      if constexpr (IS_CRC32_IEEE)
      {
        return simd::crc32_ieee_update(static_cast<uint32_t>(reg), bytes);
      }
      else if constexpr (IS_CRC32C)
      {
        return simd::crc32c_update(static_cast<uint32_t>(reg), bytes);
      }
    }
#endif
    for (const uint8_t byte : bytes)
    {
      if constexpr (RefIn)
      {
        reg = (reg >> 8) ^ TABLE[(reg ^ byte) & 0xFFU];
      }
      else
      {
        reg = ((reg << 8) ^ TABLE[((reg >> (Width - 8)) ^ byte) & 0xFFU]) & MASK;
      }
    }
    return reg;
  }

  [[nodiscard]] static constexpr auto finalize_register(uint64_t reg) noexcept -> value_t
  {
    if constexpr (RefIn != RefOut)
    {
      reg = detail::reflect_bits(reg, Width);
    }
    return static_cast<value_t>((reg ^ XOR_OUT) & MASK);
  }

  uint64_t m_reg = initial_register();
};

// --- Catalogue presets (check value = CRC of ASCII "123456789") -------------
using crc8_smbus_t = crc_t<8, 0x07, 0x00, false, false, 0x00>;                                                  // check 0xF4
using crc16_ccitt_false_t = crc_t<16, 0x1021, 0xFFFF, false, false, 0x0000>;                                     // check 0x29B1
using crc16_xmodem_t = crc_t<16, 0x1021, 0x0000, false, false, 0x0000>;                                          // check 0x31C3 (3GPP gCRC16)
using crc16_arc_t = crc_t<16, 0x8005, 0x0000, true, true, 0x0000>;                                               // check 0xBB3D
using crc24a_lte_t = crc_t<24, 0x864CFB, 0x000000, false, false, 0x000000>;                                      // check 0xCDE703 (3GPP gCRC24A)
using crc24b_lte_t = crc_t<24, 0x800063, 0x000000, false, false, 0x000000>;                                      // check 0x23EF52 (3GPP gCRC24B)
using crc24_openpgp_t = crc_t<24, 0x864CFB, 0xB704CE, false, false, 0x000000>;                                   // check 0x21CF02
using crc32_t = crc_t<32, 0x04C11DB7, 0xFFFFFFFF, true, true, 0xFFFFFFFF>;                                       // check 0xCBF43926 (IEEE 802.3)
using crc32c_t = crc_t<32, 0x1EDC6F41, 0xFFFFFFFF, true, true, 0xFFFFFFFF>;                                      // check 0xE3069283 (Castagnoli)
using crc64_xz_t = crc_t<64, 0x42F0E1EBA9EA3693ULL, ~0ULL, true, true, ~0ULL>;                                   // check 0x995DC9BBDF1939FA
using crc6_nr_t = crc_t<6, 0x21, 0x00, false, false, 0x00>;                                                      // 3GPP NR gCRC6 (bit-serial only)
using crc11_nr_t = crc_t<11, 0x621, 0x000, false, false, 0x000>;                                                 // 3GPP NR gCRC11 (bit-serial only)

} // namespace sig
