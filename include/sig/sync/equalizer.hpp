// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <span>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

#if SIG_HOSTED

namespace detail
{

// Type routing for one adaptive step, in one place: complex float reaches the
// kernels, every other instantiation takes the scalar form and loses speed
// rather than correctness.

// The filter output and the window energy from a single sweep. Both NLMS and
// CMA need the two together -- the energy is what normalizes the step -- and
// taking them in one pass is why these are a kernel rather than a dispatched
// dot_product followed by a dispatched energy over the same window.
//
// Up to ADAPTIVE_INLINE_TAPS taps the sweep is written out here instead: an
// equalizer is a few taps (CMA's usual 11 is 22 complex multiply-adds), and
// a dispatched call costs as much as the sweep. Complex products are spelled
// out in real arithmetic, as std::complex's operator* is not: without
// -ffast-math it checks every product for NaN and keeps a library call for
// that case, which also stops it vectorizing. Two sets of accumulators, for
// even and odd taps, let an in-order core overlap them.
inline constexpr std::size_t ADAPTIVE_INLINE_TAPS = 32;

template <real_sample_c T>
inline auto adaptive_eval(
    std::span<const std::complex<T>> win,
    std::span<const std::complex<T>> weights,
    std::complex<T>& y_out,
    T& energy_out) noexcept -> void
{
  const std::size_t n = std::min(win.size(), weights.size());
  if constexpr (std::is_same_v<T, float>)
  {
    if (n > ADAPTIVE_INLINE_TAPS)
    {
      simd::adaptive_fir_eval_cf32(win.data(), weights.data(), n, &y_out, &energy_out);
      return;
    }
  }
  const T* w = reinterpret_cast<const T*>(win.data());
  const T* h = reinterpret_cast<const T*>(weights.data());
  T yr0{0}, yi0{0}, e0{0};
  T yr1{0}, yi1{0}, e1{0};
  std::size_t i = 0;
  for (; i + 2 <= n; i += 2)
  {
    const T wr0 = w[2 * i], wi0 = w[2 * i + 1], hr0 = h[2 * i], hi0 = h[2 * i + 1];
    const T wr1 = w[2 * i + 2], wi1 = w[2 * i + 3], hr1 = h[2 * i + 2], hi1 = h[2 * i + 3];
    yr0 += wr0 * hr0 - wi0 * hi0;
    yi0 += wr0 * hi0 + wi0 * hr0;
    e0 += wr0 * wr0 + wi0 * wi0;
    yr1 += wr1 * hr1 - wi1 * hi1;
    yi1 += wr1 * hi1 + wi1 * hr1;
    e1 += wr1 * wr1 + wi1 * wi1;
  }
  if (i < n)
  {
    const T wr0 = w[2 * i], wi0 = w[2 * i + 1], hr0 = h[2 * i], hi0 = h[2 * i + 1];
    yr0 += wr0 * hr0 - wi0 * hi0;
    yi0 += wr0 * hi0 + wi0 * hr0;
    e0 += wr0 * wr0 + wi0 * wi0;
  }
  y_out = {yr0 + yr1, yi0 + yi1};
  energy_out = e0 + e1;
}

// weights[i] += step * conj(win[i]).
//
// Deliberately a plain loop rather than a dispatched kernel. The compiler
// vectorizes this to about 1 ns per tap even at -O2, so for the tap counts an
// equalizer actually uses a dispatched call costs more than it saves: measured
// 8.3 ns here against 32.9 through a kernel at 8 taps, and 16.7 against 33.7 at
// 16. A kernel only starts to win past about 32 taps, and a threshold tuned on
// one machine is worse than a loop that is already fast everywhere.
//
// It is here rather than in each class so the two equalizers cannot drift apart.
//
// The product is written out in real arithmetic: std::complex's operator*
// checks each result for NaN and keeps a library call for that case, which
// cost more than the update itself and kept it from vectorizing. For finite
// values it is the same arithmetic.
template <real_sample_c T>
inline auto adaptive_update(
    std::span<const std::complex<T>> win,
    std::span<std::complex<T>> weights,
    std::complex<T> step) noexcept -> void
{
  const std::size_t n = std::min(win.size(), weights.size());
  const T* w = reinterpret_cast<const T*>(win.data());
  T* h = reinterpret_cast<T*>(weights.data());
  const T sr = step.real();
  const T si = step.imag();
  for (std::size_t i = 0; i < n; ++i)
  {
    // (sr + j si)(wr - j wi) = (sr wr + si wi) + j (si wr - sr wi)
    const T wr = w[2 * i];
    const T wi = w[2 * i + 1];
    h[2 * i] += sr * wr + si * wi;
    h[2 * i + 1] += si * wr - sr * wi;
  }
}

} // namespace detail

// Normalized Least-Mean-Squares (NLMS) adaptive complex FIR equalizer.
//
// Supports both pilot-aided training (`step_train(rx, desired_ref)`) and
// decision-directed tracking (`step_dd(rx, slicer_fn)`). Weights are initialized
// with a unit center spike so the equalizer passes undistorted input at t = 0.
// Zero dynamic allocations during `step_*()` and `process_*()`.
template <real_sample_c T = float>
class nlms_equalizer_t
{
public:
  using complex_t = std::complex<T>;

  nlms_equalizer_t() noexcept = default;

  explicit nlms_equalizer_t(std::size_t num_taps, T step_size = T{0.15}, T reg_eps = T{1e-4}) noexcept
  {
    sig::detail::check_constructor_settings(configure(num_taps, step_size, reg_eps));
  }

  [[nodiscard]] auto configure(std::size_t num_taps, T step_size = T{0.15}, T reg_eps = T{1e-4}) noexcept -> result_t<void>
  {
    m_valid = false;
    if (num_taps == 0 || step_size <= T{0} || step_size >= T{2})
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (!m_weights.resize(num_taps) || !m_delay.configure(num_taps))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_mu = step_size;
    m_eps = std::max(reg_eps, T{1e-8});
    reset();
    m_valid = true;
    return {};
  }

  auto reset() noexcept -> void
  {
    m_delay.reset();
    if (!m_weights.empty())
    {
      m_weights.fill({T{0}, T{0}});
      // Center-spike initialization minimizes initial group-delay distortion for non-minimum-phase channels.
      m_weights[m_weights.size() / 2] = {T{1}, T{0}};
    }
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto num_taps() const noexcept -> std::size_t
  {
    return m_weights.size();
  }

  [[nodiscard]] auto weights() const noexcept -> std::span<const complex_t>
  {
    return m_weights.span();
  }

  auto set_step_size(T step_size) noexcept -> void
  {
    if (step_size > T{0})
    {
      m_mu = step_size;
    }
  }

  // Evaluate current filter output without updating tap weights.
  [[nodiscard]] auto filter_only(complex_t rx) noexcept -> complex_t
  {
    m_delay.push(rx);
    complex_t y{};
    T energy{0};
    detail::adaptive_eval<T>(m_delay.window(), m_weights.span(), y, energy);
    return y;
  }

  // Trained NLMS step given known reference symbol `desired` (aligned to center tap delay).
  [[nodiscard]] auto step_train(complex_t rx, complex_t desired) noexcept -> complex_t
  {
    m_delay.push(rx);
    const auto win = m_delay.window();
    complex_t y{};
    T energy{0};
    detail::adaptive_eval<T>(win, m_weights.span(), y, energy);
    detail::adaptive_update<T>(win, m_weights.span(), nlms_step(desired - y, energy));
    return y;
  }

  // Decision-directed NLMS step using caller-supplied hard slicer `decide(y) -> nearest_symbol`.
  //
  // The decision comes from caller code, so the error rule cannot go into the
  // kernel: the sweep and the update are dispatched either side of it.
  template <typename SlicerFn>
  [[nodiscard]] auto step_dd(complex_t rx, SlicerFn&& decide) noexcept -> complex_t
  {
    m_delay.push(rx);
    const auto win = m_delay.window();
    complex_t y{};
    T energy{0};
    detail::adaptive_eval<T>(win, m_weights.span(), y, energy);
    const complex_t d_hat = decide(y);
    detail::adaptive_update<T>(win, m_weights.span(), nlms_step(d_hat - y, energy));
    return y;
  }

  auto process_train(
      std::span<const complex_t> rx_in,
      std::span<const complex_t> desired_in,
      std::span<complex_t> eq_out) noexcept -> std::size_t
  {
    const std::size_t n = std::min({rx_in.size(), desired_in.size(), eq_out.size()});
    for (std::size_t k = 0; k < n; ++k)
    {
      eq_out[k] = step_train(rx_in[k], desired_in[k]);
    }
    return n;
  }

private:
  // Gradient of |e|^2 with respect to w_i* for y = sum w_i * x_i is
  // -e * conj(x_i), so the step is the error scaled by mu over the
  // regularized window energy.
  [[nodiscard]] auto nlms_step(complex_t err, T energy) const noexcept -> complex_t
  {
    return (m_mu / (m_eps + energy)) * err;
  }

  aligned_buffer_t<complex_t> m_weights;
  mirrored_delay_t<complex_t, std::dynamic_extent> m_delay;
  T m_mu = T{0.15};
  T m_eps = T{1e-4};
  bool m_valid = false;
};

// Blind Normalized Constant Modulus Algorithm (NCMA, Godard p = 2) adaptive FIR equalizer.
//
// Minimizes E[(|y|^2 - R_2)^2] without pilot symbols, where the Dispersion
// Constant R_2 = E[|s|^4] / E[|s|^2] equals 1.0 for constant-modulus PSK
// constellations (and e.g. 1.32 for unit-energy 16-QAM). Step size `step_size`
// is normalized by the instantaneous tap-window energy ||x||^2 (stable range
// ~0.02..0.35 independent of `num_taps`). Because CMA cost is phase-blind,
// follow `cma_equalizer_t` with `costas_loop_t` to lock carrier phase!
template <real_sample_c T = float>
class cma_equalizer_t
{
public:
  using complex_t = std::complex<T>;

  cma_equalizer_t() noexcept = default;

  explicit cma_equalizer_t(
      std::size_t num_taps,
      T step_size = T{0.10},
      T modulus_r2 = T{1.0}) noexcept
  {
    sig::detail::check_constructor_settings(configure(num_taps, step_size, modulus_r2));
  }

  [[nodiscard]] auto configure(
      std::size_t num_taps,
      T step_size = T{0.10},
      T modulus_r2 = T{1.0}) noexcept -> result_t<void>
  {
    m_valid = false;
    if (num_taps == 0 || step_size <= T{0} || modulus_r2 <= T{0})
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (!m_weights.resize(num_taps) || !m_delay.configure(num_taps))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_mu = step_size;
    m_r2 = modulus_r2;
    reset();
    m_valid = true;
    return {};
  }

  auto reset() noexcept -> void
  {
    m_delay.reset();
    if (!m_weights.empty())
    {
      m_weights.fill({T{0}, T{0}});
      m_weights[m_weights.size() / 2] = {T{1}, T{0}};
    }
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto num_taps() const noexcept -> std::size_t
  {
    return m_weights.size();
  }

  [[nodiscard]] auto weights() const noexcept -> std::span<const complex_t>
  {
    return m_weights.span();
  }

  auto set_step_size(T step_size) noexcept -> void
  {
    if (step_size > T{0})
    {
      m_mu = step_size;
    }
  }

  [[nodiscard]] auto step(complex_t rx) noexcept -> complex_t
  {
    m_delay.push(rx);
    const auto win = m_delay.window();
    complex_t y{};
    T energy{0};
    detail::adaptive_eval<T>(win, m_weights.span(), y, energy);

    const T mag2 = y.real() * y.real() + y.imag() * y.imag();
    // Clamp instantaneous CMA error against burst outliers to guarantee stability.
    const T dev = std::clamp(m_r2 - mag2, T{-4}, T{4});
    const T norm_sq = T{1e-3} + energy;
    detail::adaptive_update<T>(win, m_weights.span(), (m_mu * dev / norm_sq) * y);
    return y;
  }

  auto process(std::span<const complex_t> in, std::span<complex_t> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    for (std::size_t k = 0; k < n; ++k)
    {
      out[k] = step(in[k]);
    }
    return n;
  }

private:
  aligned_buffer_t<complex_t> m_weights;
  mirrored_delay_t<complex_t, std::dynamic_extent> m_delay;
  T m_mu = T{0.10};
  T m_r2 = T{1.0};
  bool m_valid = false;
};

#endif // SIG_HOSTED

} // namespace sig
