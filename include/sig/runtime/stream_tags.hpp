// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>

#include "sig/core/config.hpp"

namespace sig
{

enum class tag_key_e : uint16_t
{
  custom = 0,
  sample_rate_hz,
  center_freq_hz,
  rx_time_ns,
  tx_time_ns,
  gain_db,
  rssi_db,
  snr_db,
  cfo_hz,
  burst_start,
  burst_end,
  packet_len,
  frame_id,
  overflow_dropped,
};

[[nodiscard]] constexpr auto to_string(tag_key_e key) noexcept -> std::string_view
{
  switch (key)
  {
  case tag_key_e::custom:
    return "custom";
  case tag_key_e::sample_rate_hz:
    return "sample_rate_hz";
  case tag_key_e::center_freq_hz:
    return "center_freq_hz";
  case tag_key_e::rx_time_ns:
    return "rx_time_ns";
  case tag_key_e::tx_time_ns:
    return "tx_time_ns";
  case tag_key_e::gain_db:
    return "gain_db";
  case tag_key_e::rssi_db:
    return "rssi_db";
  case tag_key_e::snr_db:
    return "snr_db";
  case tag_key_e::cfo_hz:
    return "cfo_hz";
  case tag_key_e::burst_start:
    return "burst_start";
  case tag_key_e::burst_end:
    return "burst_end";
  case tag_key_e::packet_len:
    return "packet_len";
  case tag_key_e::frame_id:
    return "frame_id";
  case tag_key_e::overflow_dropped:
    return "overflow_dropped";
  }
  return "unknown";
}

enum class tag_value_kind_e : uint8_t
{
  none = 0,
  u64,
  i64,
  f64,
  label8,
};

// Fixed-size, trivially copyable, zero-heap stream metadata tag attached to an
// absolute monotonic sample index `offset`. Replaces heap-allocated PMT objects
// on real-time SDR streaming paths.
struct stream_tag_t
{
  uint64_t offset = 0;
  tag_key_e key = tag_key_e::custom;
  tag_value_kind_e value_kind = tag_value_kind_e::none;
  uint8_t channel = 0;
  uint32_t user_id = 0;

  union payload_u
  {
    uint64_t u64;
    int64_t i64;
    double f64;
    std::array<char, 8> label;

    constexpr payload_u() noexcept : u64(0)
    {
    }
  } value{};

  [[nodiscard]] static constexpr auto make_marker(
      uint64_t sample_offset,
      tag_key_e tag_key,
      uint32_t custom_id = 0,
      uint8_t ch = 0) noexcept -> stream_tag_t
  {
    stream_tag_t t;
    t.offset = sample_offset;
    t.key = tag_key;
    t.value_kind = tag_value_kind_e::none;
    t.channel = ch;
    t.user_id = custom_id;
    return t;
  }

  [[nodiscard]] static constexpr auto make_u64(
      uint64_t sample_offset,
      tag_key_e tag_key,
      uint64_t val,
      uint32_t custom_id = 0,
      uint8_t ch = 0) noexcept -> stream_tag_t
  {
    stream_tag_t t;
    t.offset = sample_offset;
    t.key = tag_key;
    t.value_kind = tag_value_kind_e::u64;
    t.channel = ch;
    t.user_id = custom_id;
    t.value.u64 = val;
    return t;
  }

  [[nodiscard]] static constexpr auto make_i64(
      uint64_t sample_offset,
      tag_key_e tag_key,
      int64_t val,
      uint32_t custom_id = 0,
      uint8_t ch = 0) noexcept -> stream_tag_t
  {
    stream_tag_t t;
    t.offset = sample_offset;
    t.key = tag_key;
    t.value_kind = tag_value_kind_e::i64;
    t.channel = ch;
    t.user_id = custom_id;
    t.value.i64 = val;
    return t;
  }

  [[nodiscard]] static constexpr auto make_f64(
      uint64_t sample_offset,
      tag_key_e tag_key,
      double val,
      uint32_t custom_id = 0,
      uint8_t ch = 0) noexcept -> stream_tag_t
  {
    stream_tag_t t;
    t.offset = sample_offset;
    t.key = tag_key;
    t.value_kind = tag_value_kind_e::f64;
    t.channel = ch;
    t.user_id = custom_id;
    t.value.f64 = val;
    return t;
  }

  [[nodiscard]] static constexpr auto make_label(
      uint64_t sample_offset,
      std::string_view text,
      tag_key_e tag_key = tag_key_e::custom,
      uint32_t custom_id = 0,
      uint8_t ch = 0) noexcept -> stream_tag_t
  {
    stream_tag_t t;
    t.offset = sample_offset;
    t.key = tag_key;
    t.value_kind = tag_value_kind_e::label8;
    t.channel = ch;
    t.user_id = custom_id;
    t.value.label.fill('\0');
    const std::size_t n = std::min<std::size_t>(text.size(), 8);
    for (std::size_t i = 0; i < n; ++i)
    {
      t.value.label[i] = text[i];
    }
    return t;
  }

  [[nodiscard]] constexpr auto label_view() const noexcept -> std::string_view
  {
    if (value_kind != tag_value_kind_e::label8)
    {
      return {};
    }
    std::size_t len = 0;
    while (len < value.label.size() && value.label[len] != '\0')
    {
      ++len;
    }
    return std::string_view{value.label.data(), len};
  }
};

static_assert(std::is_trivially_copyable_v<stream_tag_t>, "stream_tag_t must be trivially copyable");
static_assert(sizeof(stream_tag_t) == 24, "stream_tag_t expected to pack cleanly into 24 bytes");

// Carry a tag's sample offset across a stage making `interp_l` outputs for
// every `decim_m` inputs: onto the first output whose nominal instant,
// offset * decim_m / interp_l, is at or after the tag's, so it never lands
// early. This knows nothing of the stage's delay; flowgraph_t::add_stage()
// uses the stage's own input_position() instead wherever it has one.
[[nodiscard]] constexpr auto scale_tag_offset(
    stream_tag_t tag,
    std::size_t interp_l,
    std::size_t decim_m) noexcept -> stream_tag_t
{
  const uint64_t interp = interp_l > 0 ? interp_l : 1U;
  const uint64_t decim = decim_m > 0 ? decim_m : 1U;
  // ceil(offset * interp / decim) without forming the product.
  const uint64_t whole = tag.offset / decim;
  const uint64_t rest = tag.offset % decim;
  tag.offset = whole * interp + (rest * interp + decim - 1) / decim;
  return tag;
}

// Carry a `sample_rate_hz` tag's value across a stage making `interp_l`
// outputs for every `decim_m` inputs: the rate times interp_l / decim_m,
// exact wherever the result is representable, rounded to nearest for integer
// payloads. Any other tag comes back unchanged.
[[nodiscard]] constexpr auto scale_tag_rate(
    stream_tag_t tag,
    std::size_t interp_l,
    std::size_t decim_m) noexcept -> stream_tag_t
{
  if (tag.key != tag_key_e::sample_rate_hz)
  {
    return tag;
  }
  const uint64_t interp = interp_l > 0 ? interp_l : 1U;
  const uint64_t decim = decim_m > 0 ? decim_m : 1U;
  const auto scale_magnitude = [interp, decim](uint64_t v) noexcept -> uint64_t
  {
    // round(v * interp / decim) without forming the product.
    const uint64_t whole = v / decim;
    const uint64_t rest = v % decim;
    return whole * interp + (rest * interp + decim / 2) / decim;
  };
  switch (tag.value_kind)
  {
  case tag_value_kind_e::f64:
    tag.value.f64 = tag.value.f64 * static_cast<double>(interp) / static_cast<double>(decim);
    break;
  case tag_value_kind_e::u64:
    tag.value.u64 = scale_magnitude(tag.value.u64);
    break;
  case tag_value_kind_e::i64:
  {
    const bool negative = tag.value.i64 < 0;
    const uint64_t mag = negative ? uint64_t{0} - static_cast<uint64_t>(tag.value.i64)
                                  : static_cast<uint64_t>(tag.value.i64);
    const uint64_t scaled = scale_magnitude(mag);
    tag.value.i64 = negative ? -static_cast<int64_t>(scaled) : static_cast<int64_t>(scaled);
    break;
  }
  default:
    break;
  }
  return tag;
}

namespace detail
{

// The ratio num / den, with den at most 2^20, that `x` is within 1e-13 of
// (relative), if there is one -- the fixed ratio a measured rate came from.
// Found among the continued-fraction convergents, which are the best
// approximations for their denominator size. A rate that is not such a ratio
// is occasionally this close to one anyway; snapping it then moves it by at
// most 1e-13 of itself.
[[nodiscard]] constexpr auto exact_ratio(double x, uint64_t& num, uint64_t& den) noexcept -> bool
{
  constexpr uint64_t MAX_DEN = uint64_t{1} << 20;
  constexpr double MAX_TERM = 4503599627370496.0; // 2^52
  if (!(x > 0.0) || !(x < MAX_TERM))
  {
    return false;
  }
  uint64_t h_prev = 0;
  uint64_t h = 1;
  uint64_t k_prev = 1;
  uint64_t k = 0;
  double r = x;
  for (int i = 0; i < 64; ++i)
  {
    const auto a = static_cast<uint64_t>(r); // r > 0, so truncation is floor.
    // Stop before either term can overflow; past these the denominator is
    // over MAX_DEN, or the numerator over 2^62, anyway.
    if ((k != 0 && a > MAX_DEN / k) || (a != 0 && h > ((uint64_t{1} << 62) - h_prev) / a))
    {
      break;
    }
    const uint64_t h_next = a * h + h_prev;
    const uint64_t k_next = a * k + k_prev;
    if (k_next > MAX_DEN)
    {
      break;
    }
    h_prev = h;
    h = h_next;
    k_prev = k;
    k = k_next;
    const double err = x - static_cast<double>(h) / static_cast<double>(k);
    if ((err < 0.0 ? -err : err) <= 1e-13 * x)
    {
      num = h;
      den = k;
      return h > 0;
    }
    const double frac = r - static_cast<double>(a);
    if (!(frac > 0.0))
    {
      break;
    }
    r = 1.0 / frac;
    if (!(r < MAX_TERM))
    {
      break;
    }
  }
  return false;
}

// scale_tag_rate() for a stage reporting `in_per_out` input samples per
// output, as its positions measure it: exact when that is a fixed ratio.
[[nodiscard]] constexpr auto scale_tag_rate_by(stream_tag_t tag, double in_per_out) noexcept -> stream_tag_t
{
  if (tag.key != tag_key_e::sample_rate_hz || !(in_per_out > 0.0))
  {
    return tag;
  }
  uint64_t num = 0;
  uint64_t den = 0;
  if (exact_ratio(in_per_out, num, den))
  {
    return scale_tag_rate(tag, static_cast<std::size_t>(den), static_cast<std::size_t>(num));
  }
  switch (tag.value_kind)
  {
  case tag_value_kind_e::f64:
    tag.value.f64 /= in_per_out;
    break;
  case tag_value_kind_e::u64:
    tag.value.u64 = static_cast<uint64_t>(static_cast<double>(tag.value.u64) / in_per_out + 0.5);
    break;
  case tag_value_kind_e::i64:
  {
    const double v = static_cast<double>(tag.value.i64) / in_per_out;
    tag.value.i64 = static_cast<int64_t>(v < 0.0 ? v - 0.5 : v + 0.5);
    break;
  }
  default:
    break;
  }
  return tag;
}

} // namespace detail

// Lock-free, zero-allocation SPSC/SPMC sideband ring buffer for `stream_tag_t`.
template <std::size_t Capacity = 512>
class tag_ring_t
{
  static_assert(Capacity >= 8 && (Capacity & (Capacity - 1)) == 0, "tag_ring_t Capacity must be a power of two >= 8");
  static constexpr uint64_t MASK = Capacity - 1;

public:
  tag_ring_t() noexcept = default;

  [[nodiscard]] static constexpr auto capacity() noexcept -> std::size_t
  {
    return Capacity;
  }

  auto reset() noexcept -> void
  {
    m_write_idx.store(0, std::memory_order_relaxed);
    m_tail_idx.store(0, std::memory_order_relaxed);
  }

  [[nodiscard]] auto size() const noexcept -> std::size_t
  {
    const uint64_t w = m_write_idx.load(std::memory_order_acquire);
    const uint64_t t = m_tail_idx.load(std::memory_order_acquire);
    return (w >= t) ? static_cast<std::size_t>(w - t) : 0U;
  }

  // Producer: append a tag onto the sideband ring. Returns false if Capacity is full.
  auto push(const stream_tag_t& tag) noexcept -> bool
  {
    const uint64_t w = m_write_idx.load(std::memory_order_relaxed);
    const uint64_t t = m_tail_idx.load(std::memory_order_acquire);
    if (w - t >= Capacity)
    {
      return false;
    }
    m_slots[static_cast<std::size_t>(w & MASK)] = tag;
    m_write_idx.store(w + 1, std::memory_order_release);
    return true;
  }

  // Consumer: copy all tags whose `offset` falls within `[start_offset, end_offset)` into `out`.
  [[nodiscard]] auto query_range(
      uint64_t start_offset,
      uint64_t end_offset,
      std::span<stream_tag_t> out) const noexcept -> std::size_t
  {
    uint64_t cursor = 0;
    return query_range(start_offset, end_offset, out, cursor);
  }

  // As above, resuming the scan at `cursor` and leaving it just past the last
  // slot examined. Start it at 0; while a call fills `out`, call again with the
  // same cursor for the rest, so a window holding more tags than `out` has
  // room for loses none.
  [[nodiscard]] auto query_range(
      uint64_t start_offset,
      uint64_t end_offset,
      std::span<stream_tag_t> out,
      uint64_t& cursor) const noexcept -> std::size_t
  {
    if (out.empty() || end_offset <= start_offset)
    {
      return 0;
    }

    const uint64_t t = m_tail_idx.load(std::memory_order_acquire);
    const uint64_t w = m_write_idx.load(std::memory_order_acquire);

    std::size_t found = 0;
    uint64_t idx = std::max(cursor, t);
    for (; idx < w && found < out.size(); ++idx)
    {
      const stream_tag_t tag = m_slots[static_cast<std::size_t>(idx & MASK)];
      if (tag.offset >= start_offset && tag.offset < end_offset)
      {
        out[found++] = tag;
      }
    }
    cursor = idx;
    return found;
  }

  // Reclaim tag slots strictly preceding `min_reader_offset`.
  auto prune_before(uint64_t min_reader_offset) noexcept -> void
  {
    uint64_t t = m_tail_idx.load(std::memory_order_acquire);
    const uint64_t w = m_write_idx.load(std::memory_order_acquire);

    while (t < w)
    {
      const stream_tag_t& oldest = m_slots[static_cast<std::size_t>(t & MASK)];
      if (oldest.offset >= min_reader_offset)
      {
        break;
      }
      if (!m_tail_idx.compare_exchange_weak(
              t,
              t + 1,
              std::memory_order_release,
              std::memory_order_acquire))
      {
        // Another reader already advanced `t`; loop continues with reloaded `t`.
        continue;
      }
      ++t;
    }
  }

private:
  alignas(CACHE_LINE_BYTES) std::atomic<uint64_t> m_write_idx{0};
  alignas(CACHE_LINE_BYTES) std::atomic<uint64_t> m_tail_idx{0};
  alignas(CACHE_LINE_BYTES) std::array<stream_tag_t, Capacity> m_slots{};
};

} // namespace sig
