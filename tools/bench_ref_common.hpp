// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Shared timing harness for the reference comparison (tools/bench_ref*.cpp).
// Every section times with the same function so their numbers are comparable.
#pragma once

#include <algorithm>
#include <chrono>
#include <complex>
#include <cstddef>
#include <span>

namespace sig_bench
{

// Best of several timed runs rather than a mean: the distribution's left edge
// is the measurement, and everything above it is interference from the rest of
// the machine. A single run of a short transform can be off by 3x.
template <typename Fn>
inline auto best_us(Fn&& fn, std::size_t work) noexcept -> double
{
  const int reps = std::max(3, static_cast<int>(2.0e7 / (static_cast<double>(work) * 12.0)));
  double best = 1e30;
  for (int round = 0; round < 5; ++round)
  {
    for (int warm = 0; warm < 3; ++warm)
    {
      fn();
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i)
    {
      fn();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double>(t1 - t0).count() * 1e6 / reps;
    best = std::min(best, us);
  }
  return best;
}

// Under a power-saving governor the core idles at a fraction of its clock and
// takes tens of milliseconds of load to reach it. Whatever is timed first pays
// for that ramp, and best-of-five does not help when all five rounds fall
// inside it: the first FFT row read 0.50 us for a transform that takes 0.08.
// Busy the core until the work rate stops climbing before timing anything.
inline auto spin_up_clock() noexcept -> void
{
  volatile double sink = 0.0;
  const auto chunk_us = [&sink]
  {
    const auto t0 = std::chrono::steady_clock::now();
    double acc = sink;
    for (int i = 0; i < 2'000'000; ++i)
    {
      acc = acc * 0.999999 + 1.0;
    }
    sink = acc;
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  };
  // Stop after three chunks in a row no faster than the best by 1%, or after
  // two seconds if the machine never settles.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  double best = chunk_us();
  int settled = 0;
  while (settled < 3 && std::chrono::steady_clock::now() < deadline)
  {
    const double us = chunk_us();
    if (us < best * 0.99)
    {
      best = us;
      settled = 0;
    }
    else
    {
      ++settled;
    }
  }
}

// Largest error relative to the largest magnitude in `a`.
inline auto max_rel_error(
    std::span<const std::complex<float>> a,
    std::span<const std::complex<float>> b) -> double
{
  double err = 0.0;
  double scale = 0.0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i)
  {
    err = std::max(err, static_cast<double>(std::abs(a[i] - b[i])));
    scale = std::max(scale, static_cast<double>(std::abs(a[i])));
  }
  return scale > 0.0 ? err / scale : err;
}

// Sections defined in their own translation units.
auto bench_blocks() -> void;
auto bench_chains() -> void;

} // namespace sig_bench
