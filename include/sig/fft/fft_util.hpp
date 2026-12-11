// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

#include "sig/core/math.hpp"
#include "sig/core/types.hpp"

namespace sig
{

// Scaling convention for forward/inverse FFT pairs:
// - backward: forward unscaled, inverse multiplied by 1/N (default: inverse(forward(x)) == x).
// - none:     both forward and inverse unscaled (FFTW raw convention).
// - ortho:    both forward and inverse multiplied by 1/sqrt(N) (unitary / energy-preserving).
enum class fft_norm_e : uint8_t
{
  backward = 0,
  none,
  ortho,
};

[[nodiscard]] constexpr auto is_power_of_two(std::size_t n) noexcept -> bool
{
  return n > 0 && ((n & (n - 1)) == 0);
}

[[nodiscard]] constexpr auto next_power_of_two(std::size_t n) noexcept -> std::size_t
{
  if (n <= 1)
  {
    return 1;
  }
  std::size_t p = 1;
  while (p < n)
  {
    p <<= 1;
  }
  return p;
}

// True when n factors completely over {2, 3, 5} (handled by fast Stockham stages without Bluestein).
[[nodiscard]] constexpr auto is_smooth_235(std::size_t n) noexcept -> bool
{
  if (n == 0)
  {
    return false;
  }
  for (const std::size_t p : {std::size_t{2}, std::size_t{3}, std::size_t{5}})
  {
    while ((n % p) == 0)
    {
      n /= p;
    }
  }
  return n == 1;
}

// Radices the Stockham stages implement directly. Anything whose prime
// factorization stays inside this set is transformed without Bluestein.
inline constexpr std::array<std::size_t, 6> FFT_STAGE_RADICES{2, 3, 5, 7, 11, 13};

// True when n factors completely over `FFT_STAGE_RADICES`, the radices with
// butterflies of their own. Broader than `is_smooth_235`: 7-smooth sizes such
// as 1400 and 3584, and 11/13 multiples such as the LTE K = 1408, are common
// in SDR and comms and used to fall through to Bluestein. `fft_plan_t` also
// avoids Bluestein for most lengths with a prime factor from 17 to 97
// (fft_dit::MAX_PRIME_RADIX), which this does not count.
[[nodiscard]] constexpr auto is_fft_stage_factorable(std::size_t n) noexcept -> bool
{
  if (n == 0)
  {
    return false;
  }
  for (const std::size_t p : FFT_STAGE_RADICES)
  {
    while ((n % p) == 0)
    {
      n /= p;
    }
  }
  return n == 1;
}

// Smallest 5-smooth length (2^a * 3^b * 5^c) >= n, optimal for zero-padded FFT convolution and PSDs.
[[nodiscard]] constexpr auto next_fast_fft_size(std::size_t n) noexcept -> std::size_t
{
  if (n <= 1)
  {
    return 1;
  }
  std::size_t best = next_power_of_two(n);
  for (std::size_t p5 = 1; p5 < best; p5 *= 5)
  {
    for (std::size_t p35 = p5; p35 < best; p35 *= 3)
    {
      std::size_t cand = p35;
      while (cand < n)
      {
        cand <<= 1;
      }
      if (cand < best)
      {
        best = cand;
      }
    }
  }
  return best;
}

// Pick Bluestein's cyclic-convolution length M >= min_m (= 2N - 1).
//
// Any M >= 2N - 1 is valid -- the chirp kernel's wraparound only needs
// M - k >= N for k < N -- so M is the smallest length the decimation-in-time
// path covers with its cheaper stages: divisible by four, with no prime factor
// above 7. Per point those lengths run within a few percent of a power of two
// (1536 points: 1.84 us against 2.4 us for 2048, AVX2), so the shortest wins,
// and they are dense enough that M stays within a few percent of 2N - 1.
[[nodiscard]] constexpr auto bluestein_conv_size(std::size_t min_m) noexcept -> std::size_t
{
  for (std::size_t m = (min_m + 3) / 4 * 4;; m += 4)
  {
    std::size_t rest = m / 4;
    for (const std::size_t p : {2U, 3U, 5U, 7U})
    {
      while (rest % p == 0)
      {
        rest /= p;
      }
    }
    if (rest == 1)
    {
      return m;
    }
  }
}

// In-place zero-frequency centering: moves DC from bin 0 to bin floor(N/2).
// Handles both even and odd N cleanly via three-reversal std::rotate (0 allocations).
template <typename T>
constexpr auto fft_shift(std::span<T> data) noexcept -> void
{
  if (data.size() > 1)
  {
    const std::size_t pivot = (data.size() + 1) / 2;
    std::rotate(data.begin(), data.begin() + static_cast<std::ptrdiff_t>(pivot), data.end());
  }
}

// Inverse of fft_shift: moves DC from floor(N/2) back to bin 0.
template <typename T>
constexpr auto ifft_shift(std::span<T> data) noexcept -> void
{
  if (data.size() > 1)
  {
    const std::size_t pivot = data.size() / 2;
    std::rotate(data.begin(), data.begin() + static_cast<std::ptrdiff_t>(pivot), data.end());
  }
}

template <typename T>
constexpr auto fft_shift(std::span<const T> in, std::span<T> out) noexcept -> void
{
  const std::size_t n = std::min(in.size(), out.size());
  if (n == 0)
  {
    return;
  }
  const std::size_t pivot = (n + 1) / 2;
  const std::size_t right = n - pivot;
  for (std::size_t i = 0; i < right; ++i)
  {
    out[i] = in[pivot + i];
  }
  for (std::size_t i = 0; i < pivot; ++i)
  {
    out[right + i] = in[i];
  }
}

template <typename T>
constexpr auto ifft_shift(std::span<const T> in, std::span<T> out) noexcept -> void
{
  const std::size_t n = std::min(in.size(), out.size());
  if (n == 0)
  {
    return;
  }
  const std::size_t pivot = n / 2;
  const std::size_t right = n - pivot;
  for (std::size_t i = 0; i < right; ++i)
  {
    out[i] = in[pivot + i];
  }
  for (std::size_t i = 0; i < pivot; ++i)
  {
    out[right + i] = in[i];
  }
}

// Populate two-sided DFT bin frequencies in Hz (unshifted [0..fs/2, -fs/2..0) or DC-centered).
template <real_sample_c T>
constexpr auto fft_freqs(std::span<T> out, T sample_rate_hz = T{1}, freq_order_e order = freq_order_e::natural) noexcept -> void
{
  const std::size_t n = out.size();
  if (n == 0)
  {
    return;
  }
  const T df = sample_rate_hz / static_cast<T>(n);
  const std::size_t pos_end = (n + 1) / 2;
  for (std::size_t k = 0; k < pos_end; ++k)
  {
    out[k] = static_cast<T>(k) * df;
  }
  for (std::size_t k = pos_end; k < n; ++k)
  {
    out[k] = -static_cast<T>(n - k) * df;
  }
  if (order == freq_order_e::centered)
  {
    fft_shift(out);
  }
}

// Populate one-sided RFFT bin frequencies [0, df, ..., floor(n_fft/2)*df] in Hz.
template <real_sample_c T>
constexpr auto rfft_freqs(std::span<T> out, std::size_t n_fft, T sample_rate_hz = T{1}) noexcept -> void
{
  if (n_fft == 0 || out.empty())
  {
    return;
  }
  const std::size_t bins = std::min(out.size(), n_fft / 2 + 1);
  const T df = sample_rate_hz / static_cast<T>(n_fft);
  for (std::size_t k = 0; k < bins; ++k)
  {
    out[k] = static_cast<T>(k) * df;
  }
}

namespace detail
{

template <real_sample_c T>
[[nodiscard]] constexpr auto fft_scale_factor(std::size_t n, bool inverse, fft_norm_e norm) noexcept -> T
{
  if (n <= 1)
  {
    return T{1};
  }
  switch (norm)
  {
  case fft_norm_e::backward:
    return inverse ? (T{1} / static_cast<T>(n)) : T{1};
  case fft_norm_e::none:
    return T{1};
  case fft_norm_e::ortho:
    return T{1} / cx::sqrt(static_cast<T>(n));
  }
  return T{1};
}

} // namespace detail

} // namespace sig
