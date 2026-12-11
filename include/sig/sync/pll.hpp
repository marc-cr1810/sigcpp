// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>

#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"

namespace sig
{

namespace detail
{

struct pi_gains_t
{
  double alpha = 0.0;
  double beta = 0.0;
};

// Standard 2nd-order discrete type-II PI loop filter gains from normalized
// noise bandwidth `loop_bw` (B_L * T_s, typically 0.001..0.05) and damping `zeta`.
// Callers validate first with loop_args_valid(); the gains are only defined
// for what it accepts.
[[nodiscard]] constexpr auto compute_pi_gains(double loop_bw, double damping = INV_SQRT2<double>) noexcept -> pi_gains_t
{
  const double bw = loop_bw;
  const double z = damping;
  const double theta = bw / (z + 0.25 / z);
  const double den = 1.0 + 2.0 * z * theta + theta * theta;
  const double alpha = (4.0 * z * theta) / den;
  const double beta = (4.0 * theta * theta) / den;
  return {alpha, beta};
}

// What every second-order loop (PLL, Costas, timing) accepts: a bandwidth in
// (0, 0.25] -- above that the discrete loop no longer approximates the analog
// one it is designed from -- and a positive damping.
[[nodiscard]] constexpr auto loop_args_valid(double loop_bw, double damping) noexcept -> bool
{
  return loop_bw > 0.0 && loop_bw <= 0.25 && damping > 0.0;
}

} // namespace detail

// Second-order complex Phase-Locked Loop (PLL) for unmodulated carrier / pilot tracking.
// Freestanding, zero heap.
template <real_sample_c T = float>
class pll_t
{
public:
  constexpr pll_t() noexcept
  {
    sig::detail::check_constructor_settings(configure(0.02));
  }

  explicit constexpr pll_t(double loop_bw, double damping = INV_SQRT2<double>) noexcept
  {
    sig::detail::check_constructor_settings(configure(loop_bw, damping));
  }

  // `loop_bw` is the normalized noise bandwidth B_L * T_s, in (0, 0.25];
  // `damping` must be positive. Anything else is rejected and leaves the loop
  // invalid. Resets the loop.
  [[nodiscard]] constexpr auto configure(double loop_bw, double damping = INV_SQRT2<double>) noexcept
      -> result_t<void>
  {
    m_valid = false;
    if (!detail::loop_args_valid(loop_bw, damping))
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const auto g = detail::compute_pi_gains(loop_bw, damping);
    m_alpha = static_cast<T>(g.alpha);
    m_beta = static_cast<T>(g.beta);
    m_valid = true;
    reset();
    return {};
  }

  // The most frequency offset the loop will track, in cycles/sample, in
  // (0, 0.5]. 0.5 (the default) is no limit.
  [[nodiscard]] constexpr auto set_frequency_limit(T cycles_per_sample) noexcept -> result_t<void>
  {
    if (!(cycles_per_sample > T{0} && cycles_per_sample <= T{0.5}))
    {
      return std::unexpected(error_e::invalid_argument);
    }
    m_max_freq = cycles_per_sample * TWO_PI<T>;
    m_freq = std::clamp(m_freq, -m_max_freq, m_max_freq);
    return {};
  }

  [[nodiscard]] constexpr auto frequency_limit() const noexcept -> T
  {
    return m_max_freq * INV_TWO_PI<T>;
  }

  [[nodiscard]] constexpr auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  constexpr auto reset(T initial_phase_rad = T{0}) noexcept -> void
  {
    m_phase = wrap_phase_pi(initial_phase_rad);
    m_freq = T{0};
    m_avg_err = PI<T>;
  }

  // Seed the tracked frequency, in cycles/sample (clamped to the limit), as
  // an NCO's set_normalized_frequency() does.
  constexpr auto set_normalized_frequency(T cycles_per_sample) noexcept -> void
  {
    m_freq = std::clamp(cycles_per_sample * TWO_PI<T>, -m_max_freq, m_max_freq);
  }

  [[nodiscard]] constexpr auto phase() const noexcept -> T
  {
    return m_phase;
  }

  // Tracked angular frequency in radians/sample (divide by 2*pi for cycles/sample).
  [[nodiscard]] constexpr auto angular_frequency() const noexcept -> T
  {
    return m_freq;
  }

  [[nodiscard]] constexpr auto normalized_frequency() const noexcept -> T
  {
    return m_freq * INV_TWO_PI<T>;
  }

  [[nodiscard]] constexpr auto locked() const noexcept -> bool
  {
    return m_avg_err < T{0.15};
  }

  // Mix input `x` by exp(-j * m_phase) and update loop phase/frequency estimates.
  // Returns the phase-derotated baseband sample.
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(std::complex<T> x) noexcept -> std::complex<T>
  {
    const auto sc = fast_sincos(m_phase);
    const std::complex<T> derot{x.real() * sc.cos + x.imag() * sc.sin,
                                x.imag() * sc.cos - x.real() * sc.sin};
    const T err = fast_atan2(derot.imag(), derot.real());

    m_freq = std::clamp(m_freq + m_beta * err, -m_max_freq, m_max_freq);
    m_phase = wrap_phase_pi(m_phase + m_freq + m_alpha * err);
    m_avg_err = T{0.98} * m_avg_err + T{0.02} * cx::abs(err);
    return derot;
  }

  constexpr auto process(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out) noexcept -> std::size_t
  {
    if (!m_valid)
    {
      return 0;
    }
    const std::size_t n = std::min(in.size(), out.size());
    for (std::size_t k = 0; k < n; ++k)
    {
      out[k] = step(in[k]);
    }
    return n;
  }

private:
  T m_alpha = T{0.05};
  T m_beta = T{0.001};
  T m_max_freq = PI<T>;
  T m_phase = T{0};
  T m_freq = T{0};
  T m_avg_err = PI<T>;
  bool m_valid = false;
};

enum class costas_mode_e : uint8_t
{
  bpsk = 2,
  qpsk = 4,
  psk8 = 8,
};

// Suppressed-carrier Decision-Directed Costas Loop for BPSK, QPSK / QAM, and 8-PSK.
//
// Uses high-SNR-efficient sign/decision-directed phase error detectors rather
// than M-th power squaring (`z^M`), avoiding squaring noise-floor amplification.
// Freestanding, zero heap.
template <real_sample_c T = float>
class costas_loop_t
{
public:
  constexpr costas_loop_t() noexcept
  {
    sig::detail::check_constructor_settings(configure(costas_mode_e::qpsk, 0.02));
  }

  constexpr costas_loop_t(costas_mode_e mode, double loop_bw, double damping = INV_SQRT2<double>) noexcept
  {
    sig::detail::check_constructor_settings(configure(mode, loop_bw, damping));
  }

  // As for pll_t::configure, with the detector for `mode`.
  [[nodiscard]] constexpr auto configure(costas_mode_e mode, double loop_bw, double damping = INV_SQRT2<double>) noexcept
      -> result_t<void>
  {
    m_valid = false;
    if (!detail::loop_args_valid(loop_bw, damping))
    {
      return std::unexpected(error_e::invalid_argument);
    }
    m_mode = mode;
    const auto g = detail::compute_pi_gains(loop_bw, damping);
    m_alpha = static_cast<T>(g.alpha);
    m_beta = static_cast<T>(g.beta);
    m_valid = true;
    reset();
    return {};
  }

  // The most frequency offset the loop will track, in cycles/sample, in
  // (0, 0.5]. The default is 1 / (2 pi), one radian per sample: past that a
  // decision-directed detector slips cycles faster than it can pull in.
  [[nodiscard]] constexpr auto set_frequency_limit(T cycles_per_sample) noexcept -> result_t<void>
  {
    if (!(cycles_per_sample > T{0} && cycles_per_sample <= T{0.5}))
    {
      return std::unexpected(error_e::invalid_argument);
    }
    m_max_freq = cycles_per_sample * TWO_PI<T>;
    m_freq = std::clamp(m_freq, -m_max_freq, m_max_freq);
    return {};
  }

  [[nodiscard]] constexpr auto frequency_limit() const noexcept -> T
  {
    return m_max_freq * INV_TWO_PI<T>;
  }

  [[nodiscard]] constexpr auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  constexpr auto reset(T initial_phase_rad = T{0}) noexcept -> void
  {
    m_phase = wrap_phase_pi(initial_phase_rad);
    m_freq = T{0};
    m_avg_err = T{1};
  }

  // Seed the tracked frequency, in cycles/sample (clamped to the limit).
  constexpr auto set_normalized_frequency(T cycles_per_sample) noexcept -> void
  {
    m_freq = std::clamp(cycles_per_sample * TWO_PI<T>, -m_max_freq, m_max_freq);
  }

  [[nodiscard]] constexpr auto phase() const noexcept -> T
  {
    return m_phase;
  }

  [[nodiscard]] constexpr auto angular_frequency() const noexcept -> T
  {
    return m_freq;
  }

  [[nodiscard]] constexpr auto normalized_frequency() const noexcept -> T
  {
    return m_freq * INV_TWO_PI<T>;
  }

  [[nodiscard]] constexpr auto locked() const noexcept -> bool
  {
    return m_avg_err < T{0.15};
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(std::complex<T> x) noexcept -> std::complex<T>
  {
    const auto sc = fast_sincos(m_phase);
    const std::complex<T> y{x.real() * sc.cos + x.imag() * sc.sin,
                            x.imag() * sc.cos - x.real() * sc.sin};

    T err = T{0};
    switch (m_mode)
    {
    case costas_mode_e::bpsk:
    {
      const T sgn_i = (y.real() >= T{0}) ? T{1} : T{-1};
      err = sgn_i * y.imag();
      break;
    }
    case costas_mode_e::qpsk:
    {
      // Decision-directed 4-quadrant detector for (+/-1 +/- j)/sqrt(2):
      // small-angle slope normalized to ~1 rad^-1 at unit symbol amplitude.
      const T sgn_i = (y.real() >= T{0}) ? T{1} : T{-1};
      const T sgn_q = (y.imag() >= T{0}) ? T{1} : T{-1};
      err = INV_SQRT2<T> * (sgn_i * y.imag() - sgn_q * y.real());
      break;
    }
    case costas_mode_e::psk8:
    {
      // Fold angle modulo pi/4 around pi/8 constellation points ((2k + 1) * pi/8).
      const T ang = fast_atan2(y.imag(), y.real());
      constexpr T SECTOR = PI<T> * T{0.25};
      constexpr T INV_SECTOR = T{4} * INV_PI<T>;
      const T shifted = ang * INV_SECTOR;
      const auto k = static_cast<int32_t>(shifted >= T{0} ? shifted : (shifted - T{1}));
      const T center = (static_cast<T>(k) + T{0.5}) * SECTOR;
      err = ang - center;
      break;
    }
    }

    err = std::clamp(err, T{-1}, T{1});
    m_freq = std::clamp(m_freq + m_beta * err, -m_max_freq, m_max_freq);
    m_phase = wrap_phase_pi(m_phase + m_freq + m_alpha * err);
    m_avg_err = T{0.98} * m_avg_err + T{0.02} * cx::abs(err);
    return y;
  }

  constexpr auto process(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out) noexcept -> std::size_t
  {
    if (!m_valid)
    {
      return 0;
    }
    const std::size_t n = std::min(in.size(), out.size());
    for (std::size_t k = 0; k < n; ++k)
    {
      out[k] = step(in[k]);
    }
    return n;
  }

private:
  costas_mode_e m_mode = costas_mode_e::qpsk;
  T m_alpha = T{0.05};
  T m_beta = T{0.001};
  T m_max_freq = T{1};
  T m_phase = T{0};
  T m_freq = T{0};
  T m_avg_err = T{1};
  bool m_valid = false;
};

} // namespace sig
