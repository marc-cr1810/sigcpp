// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>

#include "sig/core/config.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"

namespace sig
{

// Log-domain multiplicative Automatic Gain Control (AGC).
//
// Updating log2(gain) rather than linear gain yields a constant closed-loop
// time constant independent of whether the incoming signal sits at -70 dBFS
// or +10 dBFS. Supports asymmetric attack/decay bandwidths, maximum gain
// clamping (so dead-air thermal noise is not amplified to full scale), and a
// lock detector. Freestanding, zero heap.
template <sample_c SampleT = std::complex<float>>
class agc_t
{
public:
  using real_t = real_of_t<SampleT>;

  constexpr agc_t() noexcept = default;

  explicit constexpr agc_t(
      real_t target_level = real_t{1},
      real_t bandwidth = real_t{0.01},
      real_t max_gain_linear = real_t{10000}) noexcept
  {
    configure(target_level, bandwidth, bandwidth, max_gain_linear);
  }

  constexpr auto configure(
      real_t target_level,
      real_t attack_bw,
      real_t decay_bw,
      real_t max_gain_linear = real_t{10000}) noexcept -> void
  {
    m_target_log2 = fast_log2(static_cast<float>(std::max(target_level, real_t{1e-6})));
    m_attack_bw = std::clamp(attack_bw, real_t{1e-6}, real_t{0.5});
    m_decay_bw = std::clamp(decay_bw, real_t{1e-6}, real_t{0.5});
    m_max_log2_gain = fast_log2(static_cast<float>(std::max(max_gain_linear, real_t{1})));
    m_min_log2_gain = -m_max_log2_gain;
    reset();
  }

  constexpr auto reset(real_t initial_gain = real_t{1}) noexcept -> void
  {
    m_log2_gain = std::clamp(
        static_cast<real_t>(fast_log2(static_cast<float>(std::max(initial_gain, real_t{1e-6})))),
        m_min_log2_gain,
        m_max_log2_gain);
    m_gain = cx::exp(m_log2_gain * LN2<real_t>);
    m_avg_err = real_t{1};
  }

  [[nodiscard]] constexpr auto gain() const noexcept -> real_t
  {
    return m_gain;
  }

  [[nodiscard]] constexpr auto gain_db() const noexcept -> real_t
  {
    // 20 * log10(2^log2_gain) = 6.020599913 * log2_gain.
    return m_log2_gain * real_t{6.020599913279624};
  }

  // Estimated input signal level in dBFS (inferred from converged inverse gain).
  [[nodiscard]] constexpr auto rssi_db() const noexcept -> real_t
  {
    return (m_target_log2 - m_log2_gain) * real_t{6.020599913279624};
  }

  [[nodiscard]] constexpr auto locked() const noexcept -> bool
  {
    return m_avg_err < real_t{0.15};
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(SampleT x) noexcept -> SampleT
  {
    const SampleT y = x * m_gain;
    real_t mag_sq{};
    if constexpr (complex_sample_c<SampleT>)
    {
      mag_sq = y.real() * y.real() + y.imag() * y.imag();
    }
    else
    {
      mag_sq = y * y;
    }

    if (mag_sq > real_t{1e-20})
    {
      // log2(|y|) = 0.5 * log2(|y|^2).
      const real_t y_log2 = real_t{0.5} * static_cast<real_t>(fast_log2(static_cast<float>(mag_sq)));
      const real_t err = m_target_log2 - y_log2;
      // Signal too loud (err < 0) -> use attack_bw; signal too quiet (err > 0) -> use decay_bw.
      const real_t bw = (err < real_t{0}) ? m_attack_bw : m_decay_bw;
      m_log2_gain = std::clamp(m_log2_gain + bw * err, m_min_log2_gain, m_max_log2_gain);
      m_gain = cx::exp(m_log2_gain * LN2<real_t>);
      m_avg_err = (real_t{1} - bw) * m_avg_err + bw * cx::abs(err);
    }
    return y;
  }

  constexpr auto process(std::span<const SampleT> in, std::span<SampleT> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    for (std::size_t k = 0; k < n; ++k)
    {
      out[k] = step(in[k]);
    }
    return n;
  }

private:
  real_t m_target_log2 = real_t{0};
  real_t m_attack_bw = real_t{0.01};
  real_t m_decay_bw = real_t{0.01};
  real_t m_min_log2_gain = real_t{-13.2877};
  real_t m_max_log2_gain = real_t{13.2877};
  real_t m_log2_gain = real_t{0};
  real_t m_gain = real_t{1};
  real_t m_avg_err = real_t{1};
};

} // namespace sig
