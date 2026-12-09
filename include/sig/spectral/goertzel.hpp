// SPDX-License-Identifier: MIT
#pragma once

#include <complex>
#include <cstddef>
#include <span>

#include "sig/core/config.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"

namespace sig
{

// Generalized second-order Goertzel single-frequency DFT resonator.
//
// Evaluates X(f_target) = sum_{n=0}^{N-1} x[n] * exp(-j * 2 * pi * (f_target / fs) * n)
// in O(N) real multiplies (1 real MAC per real input sample) with zero heap
// memory. Supports arbitrary non-integer DFT bin indices (e.g. exact DTMF,
// CTCSS, or pilot tones that do not land on an integer FFT bin).
template <real_sample_c T = float>
class goertzel_t
{
public:
  constexpr goertzel_t() noexcept = default;

  constexpr goertzel_t(T target_freq_hz, T sample_rate_hz) noexcept
  {
    set_frequency(target_freq_hz, sample_rate_hz);
  }

  constexpr auto set_frequency(T target_freq_hz, T sample_rate_hz) noexcept -> void
  {
    const T norm = (sample_rate_hz > T{0}) ? (target_freq_hz / sample_rate_hz) : T{0};
    set_normalized_frequency(norm);
  }

  // Normalized frequency in cycles/sample.
  constexpr auto set_normalized_frequency(T cycles_per_sample) noexcept -> void
  {
    m_omega = TWO_PI<double> * static_cast<double>(cycles_per_sample);
    const auto sc = cx::sincos_double(m_omega);
    m_cos_w = sc.cos;
    m_sin_w = sc.sin;
    m_coeff = 2.0 * m_cos_w;
    reset();
  }

  constexpr auto reset() noexcept -> void
  {
    m_s1_re = 0.0;
    m_s2_re = 0.0;
    m_s1_im = 0.0;
    m_s2_im = 0.0;
    m_count = 0;
  }

  SIG_ALWAYS_INLINE constexpr auto push(T x) noexcept -> void
  {
    const double s0 = static_cast<double>(x) + m_coeff * m_s1_re - m_s2_re;
    m_s2_re = m_s1_re;
    m_s1_re = s0;
    ++m_count;
  }

  SIG_ALWAYS_INLINE constexpr auto push(std::complex<T> x) noexcept -> void
  {
    const double s0_r = static_cast<double>(x.real()) + m_coeff * m_s1_re - m_s2_re;
    const double s0_i = static_cast<double>(x.imag()) + m_coeff * m_s1_im - m_s2_im;
    m_s2_re = m_s1_re;
    m_s1_re = s0_r;
    m_s2_im = m_s1_im;
    m_s1_im = s0_i;
    ++m_count;
  }

  template <sample_c SampleT>
  constexpr auto process_acc(std::span<const SampleT> samples) noexcept -> void
  {
    for (const auto& s : samples)
    {
      push(s);
    }
  }

  [[nodiscard]] constexpr auto samples_processed() const noexcept -> std::size_t
  {
    return m_count;
  }

  // Exact DFT sum sum_{n=0}^{N-1} x[n] * exp(-j * omega * n) across all pushed samples.
  [[nodiscard]] constexpr auto dft_bin() const noexcept -> std::complex<T>
  {
    if (m_count == 0)
    {
      return {T{0}, T{0}};
    }
    // Recombine real and imaginary resonator branches:
    // s_{N-1} - exp(-j*omega)*s_{N-2} = exp(+j*omega*(N-1)) * sum_{n=0}^{N-1} x[n]*exp(-j*omega*n).
    const double a_re = m_s1_re - m_s2_re * m_cos_w;
    const double a_im = m_s2_re * m_sin_w;

    const double b_re = m_s1_im - m_s2_im * m_cos_w;
    const double b_im = m_s2_im * m_sin_w;

    // Combine A + j * B -> (a_re - b_im) + j * (a_im + b_re), then phase-correct by -(N - 1) * omega.
    const double u_re = a_re - b_im;
    const double u_im = a_im + b_re;

    const auto phase_corr = cx::sincos_double(-m_omega * static_cast<double>(m_count - 1));
    const double y_re = u_re * phase_corr.cos - u_im * phase_corr.sin;
    const double y_im = u_re * phase_corr.sin + u_im * phase_corr.cos;
    return {static_cast<T>(y_re), static_cast<T>(y_im)};
  }

  [[nodiscard]] constexpr auto magnitude_squared() const noexcept -> T
  {
    const auto y = dft_bin();
    return y.real() * y.real() + y.imag() * y.imag();
  }

  // Evaluate a complete block in one call and reset internal state afterwards.
  template <sample_c SampleT>
  [[nodiscard]] constexpr auto evaluate(std::span<const SampleT> block) noexcept -> std::complex<T>
  {
    reset();
    process_acc(block);
    const auto res = dft_bin();
    reset();
    return res;
  }

private:
  double m_omega = 0.0;
  double m_cos_w = 1.0;
  double m_sin_w = 0.0;
  double m_coeff = 2.0;
  double m_s1_re = 0.0;
  double m_s2_re = 0.0;
  double m_s1_im = 0.0;
  double m_s2_im = 0.0;
  std::size_t m_count = 0;
};

} // namespace sig
