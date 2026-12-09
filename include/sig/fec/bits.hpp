// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "sig/core/error.hpp"
#include "sig/core/types.hpp"

namespace sig
{

// Bit-to-byte packing order. `msb_first` matches network / 3GPP / DVB transmission
// order (bit 0 of the stream lands in bit 7 of byte 0); `lsb_first` matches
// UART / IEEE 802.15.4 / reflected-CRC byte conventions.
enum class bit_order_e : uint8_t
{
  msb_first,
  lsb_first,
};

// Pack unpacked bits {0, 1} into bytes. A trailing partial byte is zero-padded.
// Returns the number of bytes written (ceil(bits.size() / 8)).
[[nodiscard]] constexpr auto pack_bits(
    std::span<const uint8_t> bits,
    std::span<uint8_t> bytes,
    bit_order_e order = bit_order_e::msb_first) noexcept -> result_t<std::size_t>
{
  const std::size_t n_bytes = (bits.size() + 7) / 8;
  if (bytes.size() < n_bytes)
  {
    return std::unexpected(error_e::buffer_too_small);
  }
  for (std::size_t b = 0; b < n_bytes; ++b)
  {
    uint8_t acc = 0;
    for (std::size_t i = 0; i < 8; ++i)
    {
      const std::size_t idx = b * 8 + i;
      const uint8_t bit = idx < bits.size() ? static_cast<uint8_t>(bits[idx] & 1U) : uint8_t{0};
      if (order == bit_order_e::msb_first)
      {
        acc = static_cast<uint8_t>(acc | (bit << (7 - i)));
      }
      else
      {
        acc = static_cast<uint8_t>(acc | (bit << i));
      }
    }
    bytes[b] = acc;
  }
  return n_bytes;
}

// Unpack `bits.size()` bits from `bytes` (requires bytes.size() * 8 >= bits.size()).
[[nodiscard]] constexpr auto unpack_bits(
    std::span<const uint8_t> bytes,
    std::span<uint8_t> bits,
    bit_order_e order = bit_order_e::msb_first) noexcept -> result_t<std::size_t>
{
  if (bytes.size() * 8 < bits.size())
  {
    return std::unexpected(error_e::buffer_too_small);
  }
  for (std::size_t idx = 0; idx < bits.size(); ++idx)
  {
    const uint8_t byte = bytes[idx / 8];
    const std::size_t i = idx % 8;
    if (order == bit_order_e::msb_first)
    {
      bits[idx] = static_cast<uint8_t>((byte >> (7 - i)) & 1U);
    }
    else
    {
      bits[idx] = static_cast<uint8_t>((byte >> i) & 1U);
    }
  }
  return bits.size();
}

// Hard decisions from soft LLRs (positive -> 0, negative -> 1, matching `llr8_t`).
constexpr auto hard_decide(std::span<const llr8_t> llrs, std::span<uint8_t> bits) noexcept -> std::size_t
{
  const std::size_t n = llrs.size() < bits.size() ? llrs.size() : bits.size();
  for (std::size_t i = 0; i < n; ++i)
  {
    bits[i] = llrs[i].hard_bit();
  }
  return n;
}

constexpr auto hard_decide(std::span<const float> llrs, std::span<uint8_t> bits) noexcept -> std::size_t
{
  const std::size_t n = llrs.size() < bits.size() ? llrs.size() : bits.size();
  for (std::size_t i = 0; i < n; ++i)
  {
    bits[i] = llrs[i] < 0.0f ? uint8_t{1} : uint8_t{0};
  }
  return n;
}

// Map bits to ideal (noise-free) soft LLRs of magnitude `magnitude` (bit 0 -> +, bit 1 -> -).
constexpr auto bits_to_llr8(std::span<const uint8_t> bits, std::span<llr8_t> llrs, int32_t magnitude = 64) noexcept -> std::size_t
{
  const std::size_t n = bits.size() < llrs.size() ? bits.size() : llrs.size();
  for (std::size_t i = 0; i < n; ++i)
  {
    llrs[i] = llr8_t{(bits[i] & 1U) != 0U ? -magnitude : magnitude};
  }
  return n;
}

// Number of positions where two bit sequences differ (over the common length).
[[nodiscard]] constexpr auto count_bit_errors(std::span<const uint8_t> a, std::span<const uint8_t> b) noexcept -> std::size_t
{
  const std::size_t n = a.size() < b.size() ? a.size() : b.size();
  std::size_t errs = 0;
  for (std::size_t i = 0; i < n; ++i)
  {
    errs += ((a[i] ^ b[i]) & 1U) != 0U ? 1U : 0U;
  }
  return errs;
}

} // namespace sig
