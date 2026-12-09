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
    (void)configure(num_taps, step_size, reg_eps);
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
    return eval_inner(m_delay.window());
  }

  // Trained NLMS step given known reference symbol `desired` (aligned to center tap delay).
  [[nodiscard]] auto step_train(complex_t rx, complex_t desired) noexcept -> complex_t
  {
    m_delay.push(rx);
    const auto win = m_delay.window();
    const complex_t y = eval_inner(win);
    const complex_t err = desired - y;
    update_weights(win, err);
    return y;
  }

  // Decision-directed NLMS step using caller-supplied hard slicer `decide(y) -> nearest_symbol`.
  template <typename SlicerFn>
  [[nodiscard]] auto step_dd(complex_t rx, SlicerFn&& decide) noexcept -> complex_t
  {
    m_delay.push(rx);
    const auto win = m_delay.window();
    const complex_t y = eval_inner(win);
    const complex_t d_hat = decide(y);
    update_weights(win, d_hat - y);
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
  [[nodiscard]] auto eval_inner(std::span<const complex_t> win) const noexcept -> complex_t
  {
    if constexpr (std::is_same_v<T, float>)
    {
      return simd::dot_product(win, m_weights.span());
    }
    else
    {
      complex_t acc{T{0}, T{0}};
      for (std::size_t i = 0; i < m_weights.size(); ++i)
      {
        acc += win[i] * m_weights[i];
      }
      return acc;
    }
  }

  auto update_weights(std::span<const complex_t> win, complex_t err) noexcept -> void
  {
    T norm_sq = m_eps;
    if constexpr (std::is_same_v<T, float>)
    {
      norm_sq += simd::energy(win);
    }
    else
    {
      for (const auto& x : win)
      {
        norm_sq += x.real() * x.real() + x.imag() * x.imag();
      }
    }
    const complex_t step_err = (m_mu / norm_sq) * err;
    for (std::size_t i = 0; i < m_weights.size(); ++i)
    {
      // Gradient of |e|^2 with respect to w_i* for y = sum w_i * x_i is -e * conj(x_i).
      m_weights[i] += step_err * std::conj(win[i]);
    }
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
    (void)configure(num_taps, step_size, modulus_r2);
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
    if constexpr (std::is_same_v<T, float>)
    {
      y = simd::dot_product(win, m_weights.span());
    }
    else
    {
      for (std::size_t i = 0; i < m_weights.size(); ++i)
      {
        y += win[i] * m_weights[i];
      }
    }

    const T mag2 = y.real() * y.real() + y.imag() * y.imag();
    // Clamp instantaneous CMA error against burst outliers to guarantee stability.
    const T dev = std::clamp(m_r2 - mag2, T{-4}, T{4});
    T norm_sq = T{1e-3};
    if constexpr (std::is_same_v<T, float>)
    {
      norm_sq += simd::energy(win);
    }
    else
    {
      for (const auto& x : win)
      {
        norm_sq += x.real() * x.real() + x.imag() * x.imag();
      }
    }
    const complex_t scale = (m_mu * dev / norm_sq) * y;
    for (std::size_t i = 0; i < m_weights.size(); ++i)
    {
      m_weights[i] += scale * std::conj(win[i]);
    }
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
