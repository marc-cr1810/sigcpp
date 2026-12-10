// SPDX-License-Identifier: MIT
#pragma once

#include <compare>
#include <cstdint>

#include "sig/core/config.hpp"

namespace sig
{

// A position on a sample stream: `index` whole samples counted from the
// stream's reset, plus `frac` in [0, 1).
//
// Split this way because a single double cannot do the job for long. At 100
// MS/s a stream passes 2^40 samples in three hours, and by then a double's
// resolution is 2^-12 of a sample -- too coarse to timestamp anything through a
// resampler. Keeping the whole part as an integer makes it exact for as long as
// an int64 lasts, and leaves the double only the small fraction, where it has
// its full precision.
//
// Signed, because a filter's output represents an instant *before* the input
// sample that completed it: the first outputs of a 33-tap filter represent
// instants before input 0.
struct sample_pos_t
{
  int64_t index = 0;
  double frac = 0.0;

  // Build a position from a whole part and any offset, moving the offset's own
  // whole part into the index. Offsets passed in are small -- a group delay, a
  // phase -- so the conversion below stays inside int64 range.
  [[nodiscard]] static constexpr auto make(int64_t whole, double offset) noexcept -> sample_pos_t
  {
    const double fl = floor_small(offset);
    double f = offset - fl;
    int64_t w = whole + static_cast<int64_t>(fl);
    // offset - floor(offset) can round up to exactly 1.0 for an offset a hair
    // below an integer.
    if (f >= 1.0)
    {
      f -= 1.0;
      ++w;
    }
    return {w, f};
  }

  // Nearest double. Loses the exactness this type exists for once the index
  // passes 2^53, so prefer the members below for arithmetic.
  [[nodiscard]] constexpr auto value() const noexcept -> double
  {
    return static_cast<double>(index) + frac;
  }

  [[nodiscard]] constexpr auto operator+(double d) const noexcept -> sample_pos_t
  {
    return make(index, frac + d);
  }

  [[nodiscard]] constexpr auto operator-(double d) const noexcept -> sample_pos_t
  {
    return make(index, frac - d);
  }

  // Signed distance in samples; exact in the whole part, so accurate whenever
  // the two positions are within a double's integer range of each other.
  [[nodiscard]] friend constexpr auto operator-(sample_pos_t a, sample_pos_t b) noexcept -> double
  {
    return static_cast<double>(a.index - b.index) + (a.frac - b.frac);
  }

  constexpr auto operator==(const sample_pos_t&) const noexcept -> bool = default;
  constexpr auto operator<=>(const sample_pos_t&) const noexcept = default;

  [[nodiscard]] static constexpr auto floor_small(double x) noexcept -> double
  {
    // Past 2^52 every double is already an integer.
    if (!(x < 4.5e15 && x > -4.5e15))
    {
      return x;
    }
    const auto t = static_cast<double>(static_cast<int64_t>(x));
    return t > x ? t - 1.0 : t;
  }
};

namespace detail
{

// x * num / den + offset for a fixed rational ratio -- the map every
// integer-ratio stage has from its output axis to its input axis.
//
// The whole part is computed in integers by splitting x's index on `den`
// first, so it stays exact at any index; only the remainder, which is smaller
// than `den * num`, and the fraction go through a double.
[[nodiscard]] constexpr auto scale_position(
    sample_pos_t x,
    int64_t num,
    int64_t den,
    double offset) noexcept -> sample_pos_t
{
  int64_t q = x.index / den;
  int64_t r = x.index % den;
  if (r < 0)
  {
    r += den;
    --q;
  }
  const double rest =
      (static_cast<double>(r * num) + x.frac * static_cast<double>(num)) / static_cast<double>(den) + offset;
  return sample_pos_t::make(q * num, rest);
}

// a * b as hi + lo with hi + lo exactly equal to the real product (Dekker).
// Written out rather than with std::fma so it stays constexpr and gives the
// same bits at compile time and run time.
struct two_product_t
{
  double hi = 0.0;
  double lo = 0.0;
};

[[nodiscard]] constexpr auto two_product(double a, double b) noexcept -> two_product_t
{
  constexpr double SPLIT = 134217729.0; // 2^27 + 1
  const double p = a * b;
  const double ca = SPLIT * a;
  const double a_hi = ca - (ca - a);
  const double a_lo = a - a_hi;
  const double cb = SPLIT * b;
  const double b_hi = cb - (cb - b);
  const double b_lo = b - b_hi;
  const double err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
  return {p, err};
}

// anchor + (x - anchor_out) * step, for a stage whose ratio is a double or
// changes at run time. `anchor` is the input position output `anchor_out`
// represents. The product is split exactly, so the whole part stays exact
// however far x is from the anchor; what does grow with distance is how far a
// constant step can drift from the stage's own accumulated one, which is why
// callers anchor near the outputs being asked about.
[[nodiscard]] constexpr auto extrapolate_position(
    sample_pos_t anchor,
    int64_t anchor_out,
    sample_pos_t x,
    double step) noexcept -> sample_pos_t
{
  const auto d = static_cast<double>(x.index - anchor_out);
  const auto [hi, lo] = two_product(d, step);
  const double whole = sample_pos_t::floor_small(hi);
  const double rest = (hi - whole) + lo + x.frac * step + anchor.frac;
  return sample_pos_t::make(anchor.index + static_cast<int64_t>(whole), rest);
}

} // namespace detail

} // namespace sig
