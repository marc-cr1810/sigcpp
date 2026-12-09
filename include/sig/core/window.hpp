// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "sig/core/math.hpp"
#include "sig/core/types.hpp"

namespace sig
{

enum class window_e : uint8_t
{
  rectangular = 0,
  hann,
  hamming,
  blackman,
  blackman_harris_4,
  blackman_harris_7,
  flattop,
  bartlett,
  welch,
  kaiser,
  tukey,
};

// Periodic (DFT-even, denominator N) is the right choice for FFT, STFT, and
// Welch PSD analysis so overlapped frames sum cleanly without repeating the
// endpoint. Symmetric (denominator N - 1) is the right choice for linear-phase
// FIR filter design so h[n] == h[N - 1 - n].
enum class window_symmetry_e : uint8_t
{
  periodic = 0,
  symmetric,
};

struct window_metrics_t
{
  double coherent_gain = 1.0;
  double power_gain = 1.0;
  double enbw_bins = 1.0;
  double processing_gain_db = 0.0;
};

namespace detail
{

template <real_sample_c T>
[[nodiscard]] constexpr auto eval_cosine_series(double phase, std::span<const double> a) noexcept -> T
{
  double acc = a[0];
  double sign = -1.0;
  for (std::size_t k = 1; k < a.size(); ++k)
  {
    acc += sign * a[k] * cx::cos(static_cast<double>(k) * phase);
    sign = -sign;
  }
  return static_cast<T>(acc);
}

} // namespace detail

// Populate `out` with the requested window taper.
// `param` controls `beta` for Kaiser (default 8.6 -> ~90 dB sidelobes) and
// `alpha` taper fraction in [0, 1] for Tukey (default 0.5).
template <real_sample_c T>
constexpr auto fill_window(
    std::span<T> out,
    window_e kind,
    window_symmetry_e symmetry = window_symmetry_e::periodic,
    T param = T{8.6}) noexcept -> void
{
  const std::size_t n = out.size();
  if (n == 0)
  {
    return;
  }
  if (n == 1)
  {
    out[0] = T{1};
    return;
  }

  const std::size_t denom_n = (symmetry == window_symmetry_e::periodic) ? n : (n - 1);
  const double inv_denom = 1.0 / static_cast<double>(denom_n);

  if (kind == window_e::rectangular)
  {
    for (std::size_t i = 0; i < n; ++i)
    {
      out[i] = T{1};
    }
    return;
  }

  if (kind == window_e::kaiser)
  {
    const double beta = static_cast<double>(param);
    const double inv_i0_beta = 1.0 / cx::bessel_i0(beta);
    const double half = 0.5 * static_cast<double>(denom_n);
    for (std::size_t i = 0; i < n; ++i)
    {
      const double u = (static_cast<double>(i) - half) / half;
      const double rad = 1.0 - u * u;
      const double arg = beta * cx::sqrt(rad > 0.0 ? rad : 0.0);
      out[i] = static_cast<T>(cx::bessel_i0(arg) * inv_i0_beta);
    }
    return;
  }

  if (kind == window_e::tukey)
  {
    double alpha = static_cast<double>(param);
    if (alpha <= 0.0)
    {
      for (std::size_t i = 0; i < n; ++i)
      {
        out[i] = T{1};
      }
      return;
    }
    if (alpha >= 1.0)
    {
      fill_window(out, window_e::hann, symmetry, param);
      return;
    }
    const double edge = 0.5 * alpha * static_cast<double>(denom_n);
    for (std::size_t i = 0; i < n; ++i)
    {
      const double x = static_cast<double>(i);
      if (x < edge)
      {
        out[i] = static_cast<T>(0.5 * (1.0 + cx::cos(PI<double> * (x / edge - 1.0))));
      }
      else if (x > static_cast<double>(denom_n) - edge)
      {
        out[i] = static_cast<T>(0.5 * (1.0 + cx::cos(PI<double> * ((x - static_cast<double>(denom_n)) / edge + 1.0))));
      }
      else
      {
        out[i] = T{1};
      }
    }
    return;
  }

  for (std::size_t i = 0; i < n; ++i)
  {
    const double u = static_cast<double>(i) * inv_denom;
    const double phase = TWO_PI<double> * u;
    switch (kind)
    {
    case window_e::hann:
    {
      constexpr std::array<double, 2> A = {0.5, 0.5};
      out[i] = detail::eval_cosine_series<T>(phase, A);
      break;
    }
    case window_e::hamming:
    {
      constexpr std::array<double, 2> A = {0.54, 0.46};
      out[i] = detail::eval_cosine_series<T>(phase, A);
      break;
    }
    case window_e::blackman:
    {
      constexpr std::array<double, 3> A = {0.42, 0.50, 0.08};
      out[i] = detail::eval_cosine_series<T>(phase, A);
      break;
    }
    case window_e::blackman_harris_4:
    {
      // Classic Harris 4-term (-92 dB highest sidelobe).
      constexpr std::array<double, 4> A = {0.35875, 0.48829, 0.14128, 0.01168};
      out[i] = detail::eval_cosine_series<T>(phase, A);
      break;
    }
    case window_e::blackman_harris_7:
    {
      // Nuttall/Albrecht 7-term (~-180 dB sidelobe floor for float64 dynamic range).
      constexpr std::array<double, 7> A = {
          0.27105140069342,
          0.43329793923448,
          0.21812299954311,
          0.06592544638803,
          0.01081174209837,
          0.00077658482522,
          0.00001388721735,
      };
      out[i] = detail::eval_cosine_series<T>(phase, A);
      break;
    }
    case window_e::flattop:
    {
      // Stanford / HFT95 (< 0.01 dB amplitude scalloping error for tone measurement).
      constexpr std::array<double, 5> A = {0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368};
      out[i] = detail::eval_cosine_series<T>(phase, A);
      break;
    }
    case window_e::bartlett:
    {
      const double v = 1.0 - cx::abs(2.0 * u - 1.0);
      out[i] = static_cast<T>(v);
      break;
    }
    case window_e::welch:
    {
      const double c = 2.0 * u - 1.0;
      out[i] = static_cast<T>(1.0 - c * c);
      break;
    }
    default:
      out[i] = T{1};
      break;
    }
  }
}

template <real_sample_c T, std::size_t N>
[[nodiscard]] constexpr auto make_window(
    window_e kind,
    window_symmetry_e symmetry = window_symmetry_e::periodic,
    T param = T{8.6}) noexcept -> std::array<T, N>
{
  std::array<T, N> w{};
  fill_window<T>(w, kind, symmetry, param);
  return w;
}

template <real_sample_c T>
[[nodiscard]] constexpr auto compute_window_metrics(std::span<const T> w) noexcept -> window_metrics_t
{
  if (w.empty())
  {
    return {};
  }
  double sum = 0.0;
  double sum_sq = 0.0;
  for (const T v : w)
  {
    const double d = static_cast<double>(v);
    sum += d;
    sum_sq += d * d;
  }
  const double n = static_cast<double>(w.size());
  const double cg = sum / n;
  const double pg = sum_sq / n;
  const double enbw = (sum > 0.0) ? (n * sum_sq / (sum * sum)) : 1.0;
  const double pg_db = (enbw > 0.0) ? static_cast<double>(-linear_to_db10(enbw)) : 0.0;
  return {cg, pg, enbw, pg_db};
}

} // namespace sig
