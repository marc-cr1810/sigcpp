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
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

// Numerically Controlled Oscillator (NCO) / Direct Digital Synthesizer (DDS).
//
// Phase is stored as a 64-bit unsigned fixed-point turn fraction in [0, 2^64),
// mapping [0, 2*pi) onto natural two's-complement wrap-around. Unlike a float
// accumulator that loses precision or accumulates rounding drift over long
// runs, integer modular arithmetic keeps exact frequency resolution (~5.4e-20
// cycles/sample) indefinitely.
template <real_sample_c T = float>
class nco_t
{
public:
  constexpr nco_t() noexcept = default;

  constexpr nco_t(T freq_hz, T sample_rate_hz, T initial_phase_rad = T{0}) noexcept
  {
    set_frequency(freq_hz, sample_rate_hz);
    set_phase(initial_phase_rad);
  }

  explicit constexpr nco_t(T normalized_cycles_per_sample) noexcept
  {
    set_normalized_frequency(normalized_cycles_per_sample);
  }

  [[nodiscard]] static constexpr auto from_normalized(T cycles_per_sample, T initial_phase_rad = T{0}) noexcept -> nco_t
  {
    nco_t osc;
    osc.set_normalized_frequency(cycles_per_sample);
    osc.set_phase(initial_phase_rad);
    return osc;
  }

  [[nodiscard]] static constexpr auto from_angular(T rad_per_sample, T initial_phase_rad = T{0}) noexcept -> nco_t
  {
    nco_t osc;
    osc.set_angular_frequency(rad_per_sample);
    osc.set_phase(initial_phase_rad);
    return osc;
  }

  constexpr auto reset(T initial_phase_rad = T{0}) noexcept -> void
  {
    set_phase(initial_phase_rad);
  }

  // Set frequency in Hz for a given sample rate in Hz.
  constexpr auto set_frequency(T freq_hz, T sample_rate_hz) noexcept -> void
  {
    if (sample_rate_hz <= T{0})
    {
      m_phase_inc = 0;
      return;
    }
    set_normalized_frequency(freq_hz / sample_rate_hz);
  }

  // Set frequency in cycles per sample (typically in [-0.5, +0.5]).
  constexpr auto set_normalized_frequency(T cycles_per_sample) noexcept -> void
  {
    m_phase_inc = cycles_to_u64(static_cast<double>(cycles_per_sample));
  }

  // Set angular frequency in radians per sample (typically in [-pi, +pi]).
  constexpr auto set_angular_frequency(T rad_per_sample) noexcept -> void
  {
    set_normalized_frequency(rad_per_sample * INV_TWO_PI<T>);
  }

  constexpr auto adjust_angular_frequency(T delta_rad_per_sample) noexcept -> void
  {
    m_phase_inc += cycles_to_u64(static_cast<double>(delta_rad_per_sample) * INV_TWO_PI<double>);
  }

  constexpr auto set_phase(T phase_rad) noexcept -> void
  {
    m_phase = cycles_to_u64(static_cast<double>(phase_rad) * INV_TWO_PI<double>);
  }

  constexpr auto adjust_phase(T delta_rad) noexcept -> void
  {
    m_phase += cycles_to_u64(static_cast<double>(delta_rad) * INV_TWO_PI<double>);
  }

  [[nodiscard]] constexpr auto phase() const noexcept -> T
  {
    // Reinterpreting the top 32 bits as signed int32 maps [0, 2^32) onto [-pi, pi).
    const auto top = static_cast<int32_t>(static_cast<uint32_t>(m_phase >> 32));
    constexpr double SCALE = PI<double> / 2147483648.0;
    return static_cast<T>(static_cast<double>(top) * SCALE);
  }

  [[nodiscard]] constexpr auto normalized_frequency() const noexcept -> T
  {
    const auto signed_inc = static_cast<int64_t>(m_phase_inc);
    // 2^-64 cycles per LSB.
    constexpr double INV_2P64 = 5.42101086242752217004e-20;
    return static_cast<T>(static_cast<double>(signed_inc) * INV_2P64);
  }

  [[nodiscard]] constexpr auto angular_frequency() const noexcept -> T
  {
    return normalized_frequency() * TWO_PI<T>;
  }

  // Evaluate current complex phasor without advancing phase.
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto phasor() const noexcept -> std::complex<T>
  {
    const auto sc = fast_sincos(phase());
    return {sc.cos, sc.sin};
  }

  // Evaluate current phasor and advance by one sample.
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step() noexcept -> std::complex<T>
  {
    const auto out = phasor();
    m_phase += m_phase_inc;
    return out;
  }

  // Mix one sample up: x * exp(+j * phi), then advance phase.
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto mix_up_step(std::complex<T> x) noexcept -> std::complex<T>
  {
    const auto sc = fast_sincos(phase());
    m_phase += m_phase_inc;
    return {x.real() * sc.cos - x.imag() * sc.sin, x.real() * sc.sin + x.imag() * sc.cos};
  }

  // Mix one sample down: x * exp(-j * phi), then advance phase.
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto mix_down_step(std::complex<T> x) noexcept -> std::complex<T>
  {
    const auto sc = fast_sincos(phase());
    m_phase += m_phase_inc;
    return {x.real() * sc.cos + x.imag() * sc.sin, x.imag() * sc.cos - x.real() * sc.sin};
  }

  // Generate a block of complex sinusoid samples exp(+j * phi[k]). Returns
  // out.size(), the samples written, as mix_up() and mix_down() do.
  auto generate(std::span<std::complex<T>> out) noexcept -> std::size_t
  {
    if constexpr (std::is_same_v<T, float>)
    {
      simd::nco_mix_or_generate(nullptr, out.data(), out.size(), m_phase, m_phase_inc, 1.0f);
    }
    else
    {
      for (auto& s : out)
      {
        s = step();
      }
    }
    return out.size();
  }

  // Block frequency translation up: out[k] = in[k] * exp(+j * phi[k]).
  auto mix_up(std::span<const std::complex<T>> in, std::span<std::complex<T>> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    if constexpr (std::is_same_v<T, float>)
    {
      simd::nco_mix_or_generate(in.data(), out.data(), n, m_phase, m_phase_inc, 1.0f);
    }
    else
    {
      for (std::size_t k = 0; k < n; ++k)
      {
        out[k] = mix_up_step(in[k]);
      }
    }
    return n;
  }

  // Block frequency translation down: out[k] = in[k] * exp(-j * phi[k]).
  auto mix_down(std::span<const std::complex<T>> in, std::span<std::complex<T>> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    if constexpr (std::is_same_v<T, float>)
    {
      simd::nco_mix_or_generate(in.data(), out.data(), n, m_phase, m_phase_inc, -1.0f);
    }
    else
    {
      for (std::size_t k = 0; k < n; ++k)
      {
        out[k] = mix_down_step(in[k]);
      }
    }
    return n;
  }

private:
  [[nodiscard]] static constexpr auto cycles_to_u64(double cycles) noexcept -> uint64_t
  {
    // Reduce cycles modulo 1.0 into [0.0, 1.0), then extract two 32-bit halves
    // so float-to-integer conversion stays strictly inside [0, 2^32] with zero
    // signed/unsigned 64-bit boundary overflow in constexpr evaluation.
    const auto whole = static_cast<int64_t>(cycles);
    double frac = cycles - static_cast<double>(whole);
    if (frac < 0.0)
    {
      frac += 1.0;
    }
    if (frac >= 1.0)
    {
      frac -= 1.0;
    }
    constexpr double TWO_P32 = 4294967296.0;
    const double hi_f = frac * TWO_P32;
    const auto hi = static_cast<uint64_t>(hi_f);
    const double rem = hi_f - static_cast<double>(hi);
    const auto lo = static_cast<uint64_t>(rem * TWO_P32 + 0.5);
    return (hi << 32) + lo;
  }

  uint64_t m_phase = 0;
  uint64_t m_phase_inc = 0;
};

} // namespace sig
