// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

// Analog frequency modulation: a message m[n] carried as the frequency of a
// constant-envelope carrier.
//
//   modulator     s[n] = exp(j * phi[n]),  phi[n] = phi[n - 1] + 2 * pi * kf * m[n]
//   demodulator   m[n] = arg(s[n] * conj(s[n - 1])) / (2 * pi * kf)
//
// kf is the deviation as a fraction of the sample rate: the frequency offset a
// message of 1.0 produces, over fs. Broadcast FM's 75 kHz deviation sampled at
// 250 kHz is kf = 0.3; `from_hz` does the division. This is liquid-dsp's
// freqmod/freqdem convention, so a modulator from either library feeds a
// demodulator from the other.
//
// Both are 1:1 streaming blocks for any chunking -- the demodulator carries the
// last sample of each call into the next, so splitting the input anywhere gives
// the same output, to the last-bit rounding of the SIMD kernel's vector body
// against its tail -- and both compose in a pipe through step() and process().
//
// FM spreads its sidebands about 2 * (deviation + message bandwidth) wide
// (Carson's rule): the stream must be sampled at least that fast, which is why
// a broadcast receiver demodulates at 200-250 kHz before decimating to audio.

// Frequency discriminator: the instantaneous frequency of each sample, from the
// phase step since the previous one, scaled so that a deviation of kf reads 1.
//
// The angle is a minimax atan2 within 2e-6 rad of std::atan2, which at the
// output is 2e-6 / (2 pi kf) -- 1e-6 of full scale at kf = 0.3. The float path
// runs as one dispatched SIMD call per block. Output n represents the instant
// halfway between inputs n - 1 and n, so group_delay() is half a sample.
//
// The amplitude of the input does not matter, which is FM's robustness: no AGC
// is needed in front of it. A sample of exactly zero reads as zero frequency.
template <real_sample_c T = float>
class fm_demodulator_t
{
public:
  using complex_t = std::complex<T>;

  fm_demodulator_t() noexcept = default;

  explicit fm_demodulator_t(double deviation_norm) noexcept
  {
    sig::detail::check_constructor_settings(configure(deviation_norm));
  }

  // Settings in Hz. Like the constructor, it asserts on settings configure()
  // rejects (a non-positive rate among them); sig::create<&fm_demodulator_t::configure_hz>
  // returns the error instead.
  [[nodiscard]] static auto from_hz(double deviation_hz, double sample_rate_hz) noexcept -> fm_demodulator_t
  {
    fm_demodulator_t block;
    sig::detail::check_constructor_settings(block.configure_hz(deviation_hz, sample_rate_hz));
    return block;
  }

  [[nodiscard]] auto configure_hz(double deviation_hz, double sample_rate_hz) noexcept -> result_t<void>
  {
    return configure(sample_rate_hz > 0.0 ? deviation_hz / sample_rate_hz : 0.0);
  }

  // `deviation_norm` in (0, 0.5]: past half the sample rate the phase step
  // wraps and the deviation cannot be told from its alias.
  [[nodiscard]] auto configure(double deviation_norm) noexcept -> result_t<void>
  {
    if (!(deviation_norm > 0.0 && deviation_norm <= 0.5))
    {
      m_valid = false;
      return std::unexpected(error_e::invalid_argument);
    }
    m_deviation = deviation_norm;
    m_gain = static_cast<T>(1.0 / (TWO_PI<double> * deviation_norm));
    m_valid = true;
    reset();
    return {};
  }

  // The previous sample is forgotten, so the first output after a reset is 0.
  constexpr auto reset() noexcept -> void
  {
    m_prev = complex_t{};
  }

  [[nodiscard]] constexpr auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] constexpr auto deviation() const noexcept -> double
  {
    return m_deviation;
  }

  [[nodiscard]] constexpr auto group_delay() const noexcept -> double
  {
    return 0.5;
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(complex_t x) noexcept -> T
  {
    const T re = x.real() * m_prev.real() + x.imag() * m_prev.imag();
    const T im = x.imag() * m_prev.real() - x.real() * m_prev.imag();
    m_prev = x;
    return m_gain * fast_atan2(im, re);
  }

  auto process(std::span<const complex_t> in, std::span<T> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    if (n == 0)
    {
      return 0;
    }
    if constexpr (std::is_same_v<T, float>)
    {
      simd::fm_discriminate(in.first(n), m_prev, m_gain, out.first(n));
      m_prev = in[n - 1];
    }
    else
    {
      for (std::size_t k = 0; k < n; ++k)
      {
        out[k] = step(in[k]);
      }
    }
    return n;
  }

private:
  complex_t m_prev{};
  T m_gain = T{0};
  double m_deviation = 0.0;
  bool m_valid = false;
};

// Frequency modulator: integrates the message into the phase of a unit carrier.
//
// The phase is a 32-bit fixed-point accumulator in turns, as in nco_t, so it
// cannot drift: after any number of samples it is the exact wrapped sum of the
// increments, never a float that has lost its low bits to a growing whole
// part. Each increment is quantized to 2^-32 of a turn.
template <real_sample_c T = float>
class fm_modulator_t
{
public:
  using complex_t = std::complex<T>;

  fm_modulator_t() noexcept = default;

  explicit fm_modulator_t(double deviation_norm) noexcept
  {
    sig::detail::check_constructor_settings(configure(deviation_norm));
  }

  // Settings in Hz. Like the constructor, it asserts on settings configure()
  // rejects (a non-positive rate among them); sig::create<&fm_modulator_t::configure_hz>
  // returns the error instead.
  [[nodiscard]] static auto from_hz(double deviation_hz, double sample_rate_hz) noexcept -> fm_modulator_t
  {
    fm_modulator_t block;
    sig::detail::check_constructor_settings(block.configure_hz(deviation_hz, sample_rate_hz));
    return block;
  }

  [[nodiscard]] auto configure_hz(double deviation_hz, double sample_rate_hz) noexcept -> result_t<void>
  {
    return configure(sample_rate_hz > 0.0 ? deviation_hz / sample_rate_hz : 0.0);
  }

  [[nodiscard]] auto configure(double deviation_norm) noexcept -> result_t<void>
  {
    if (!(deviation_norm > 0.0 && deviation_norm <= 0.5))
    {
      m_valid = false;
      return std::unexpected(error_e::invalid_argument);
    }
    m_deviation = deviation_norm;
    m_turns_scale = static_cast<T>(deviation_norm * 4294967296.0);
    m_valid = true;
    reset();
    return {};
  }

  constexpr auto reset() noexcept -> void
  {
    m_phase = 0;
  }

  [[nodiscard]] constexpr auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] constexpr auto deviation() const noexcept -> double
  {
    return m_deviation;
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(T m) noexcept -> complex_t
  {
    // Rounded to the nearest 2^-32 turn through int64, so a message beyond
    // +-1 (over-deviation) still wraps the phase rather than overflowing.
    if constexpr (std::is_same_v<T, float>)
    {
      // The same two helpers the SIMD kernel runs, so step() and process()
      // give the same bits.
      m_phase += turns32_from_float(m * m_turns_scale);
      const auto sc = sincos_turns32(m_phase);
      return {sc.cos, sc.sin};
    }
    else
    {
      const T v = m * m_turns_scale;
      const auto inc = static_cast<int64_t>(v >= T{0} ? v + T{0.5} : v - T{0.5});
      m_phase += static_cast<uint32_t>(inc);
      // Signed reading of the turn count puts the angle in [-pi, pi), where
      // the sin/cos reduction is cheapest and exact.
      constexpr T RAD_PER_LSB = static_cast<T>(TWO_PI<double> / 4294967296.0);
      const T rad = static_cast<T>(static_cast<int32_t>(m_phase)) * RAD_PER_LSB;
      const auto sc = fast_sincos(rad);
      return {sc.cos, sc.sin};
    }
  }

  auto process(std::span<const T> in, std::span<complex_t> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    if constexpr (std::is_same_v<T, float>)
    {
      simd::fm_modulate(in.first(n), m_turns_scale, m_phase, out.first(n));
    }
    else
    {
      for (std::size_t k = 0; k < n; ++k)
      {
        out[k] = step(in[k]);
      }
    }
    return n;
  }

private:
  uint32_t m_phase = 0;
  T m_turns_scale = T{0};
  double m_deviation = 0.0;
  bool m_valid = false;
};

} // namespace sig
