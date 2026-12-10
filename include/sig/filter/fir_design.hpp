// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/core/window.hpp"

namespace sig
{

struct kaiser_spec_t
{
  std::size_t num_taps = 1;
  double beta = 0.0;
};

namespace detail
{

[[nodiscard]] constexpr auto cx_pow_04(double x) noexcept -> double
{
  if (x <= 0.0)
  {
    return 0.0;
  }
  // x^0.4 = (x^2)^(1/5); solve y^5 = x^2 via Newton-Raphson for portable constexpr evaluation.
  const double target = x * x;
  double y = 1.0;
  while (y * y * y * y * y < target)
  {
    y *= 2.0;
  }
  for (int i = 0; i < 36; ++i)
  {
    const double y4 = y * y * y * y;
    y = 0.8 * y + 0.2 * (target / y4);
  }
  return y;
}

} // namespace detail

// Pure constexpr Kaiser shape parameter beta for a desired stopband attenuation (dB).
[[nodiscard]] constexpr auto kaiser_beta(double stopband_atten_db) noexcept -> double
{
  if (stopband_atten_db > 50.0)
  {
    return 0.1102 * (stopband_atten_db - 8.7);
  }
  if (stopband_atten_db >= 21.0)
  {
    const double d = stopband_atten_db - 21.0;
    return 0.5842 * detail::cx_pow_04(d) + 0.07886 * d;
  }
  return 0.0;
}

[[nodiscard]] constexpr auto kaiser_num_taps(double stopband_atten_db, double transition_norm) noexcept -> std::size_t
{
  const double a = stopband_atten_db < 8.0 ? 8.0 : stopband_atten_db;
  const double dw = TWO_PI<double> * (transition_norm <= 1e-6 ? 1e-6 : transition_norm);
  const double order_est = (a - 7.95) / (2.285 * dw);
  auto taps = static_cast<std::size_t>(order_est + 1.5) + 1;
  if ((taps & 1U) == 0U)
  {
    ++taps;
  }
  return taps < 3 ? std::size_t{3} : taps;
}

// Kaiser's empirical design equations: estimate odd FIR tap count and shape
// parameter `beta` for a target stopband attenuation (dB) and normalized
// transition width `transition_norm = delta_f_hz / sample_rate_hz` in (0, 0.5).
[[nodiscard]] constexpr auto kaiser_estimate(double stopband_atten_db, double transition_norm) noexcept -> kaiser_spec_t
{
  return {kaiser_num_taps(stopband_atten_db, transition_norm), kaiser_beta(stopband_atten_db)};
}

// Windowed-sinc lowpass FIR designer.
// `cutoff_norm` is in cycles/sample (0, 0.5), where 0.5 is Nyquist (fs / 2).
template <real_sample_c T>
constexpr auto fill_fir_lowpass(
    std::span<T> taps_out,
    double cutoff_norm,
    window_e window = window_e::hamming,
    double window_param = 8.6,
    tap_gain_e gain = tap_gain_e::unity) noexcept -> result_t<void>
{
  const std::size_t n = taps_out.size();
  if (n == 0 || cutoff_norm <= 0.0 || cutoff_norm >= 0.5)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  fill_window<T>(taps_out, window, window_symmetry_e::symmetric, static_cast<T>(window_param));
  const double center = 0.5 * static_cast<double>(n - 1);
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i)
  {
    const double m = static_cast<double>(i) - center;
    const double ideal = 2.0 * cutoff_norm * cx::sinc(2.0 * cutoff_norm * m);
    const double val = ideal * static_cast<double>(taps_out[i]);
    taps_out[i] = static_cast<T>(val);
    sum += val;
  }

  if (gain == tap_gain_e::unity && cx::abs(sum) > 1e-15)
  {
    const T inv_sum = static_cast<T>(1.0 / sum);
    for (auto& h : taps_out)
    {
      h *= inv_sum;
    }
  }
  return {};
}

template <real_sample_c T, std::size_t NumTaps>
[[nodiscard]] constexpr auto design_fir_lowpass(
    double cutoff_norm,
    window_e window = window_e::hamming,
    double window_param = 8.6) noexcept -> std::array<T, NumTaps>
{
  std::array<T, NumTaps> h{};
  (void)fill_fir_lowpass<T>(h, cutoff_norm, window, window_param, tap_gain_e::unity);
  return h;
}

// Windowed-sinc highpass FIR designer via spectral inversion (requires odd tap length so Type-I passes Nyquist).
template <real_sample_c T>
constexpr auto fill_fir_highpass(
    std::span<T> taps_out,
    double cutoff_norm,
    window_e window = window_e::hamming,
    double window_param = 8.6) noexcept -> result_t<void>
{
  const std::size_t n = taps_out.size();
  if (n == 0 || (n & 1U) == 0U || cutoff_norm <= 0.0 || cutoff_norm >= 0.5)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  if (const auto r = fill_fir_lowpass<T>(taps_out, cutoff_norm, window, window_param, tap_gain_e::unity); !r)
  {
    return r;
  }
  for (auto& h : taps_out)
  {
    h = -h;
  }
  taps_out[n / 2] += T{1};

  // Normalize unity gain at Nyquist (f = 0.5 -> alternating (-1)^i sum).
  double nyq_gain = 0.0;
  for (std::size_t i = 0; i < n; ++i)
  {
    nyq_gain += ((i & 1U) == 0U ? 1.0 : -1.0) * static_cast<double>(taps_out[i]);
  }
  if (cx::abs(nyq_gain) > 1e-12)
  {
    const T inv = static_cast<T>(1.0 / cx::abs(nyq_gain));
    for (auto& h : taps_out)
    {
      h *= inv;
    }
  }
  return {};
}

template <real_sample_c T, std::size_t NumTaps>
[[nodiscard]] constexpr auto design_fir_highpass(
    double cutoff_norm,
    window_e window = window_e::hamming,
    double window_param = 8.6) noexcept -> std::array<T, NumTaps>
{
  static_assert((NumTaps & 1U) == 1U, "Highpass linear-phase FIR requires an odd number of taps");
  std::array<T, NumTaps> h{};
  (void)fill_fir_highpass<T>(h, cutoff_norm, window, window_param);
  return h;
}

// Windowed-sinc bandpass FIR designer for passband [low_norm, high_norm] subset of (0, 0.5).
template <real_sample_c T>
constexpr auto fill_fir_bandpass(
    std::span<T> taps_out,
    double low_norm,
    double high_norm,
    window_e window = window_e::hamming,
    double window_param = 8.6) noexcept -> result_t<void>
{
  const std::size_t n = taps_out.size();
  if (n == 0 || low_norm <= 0.0 || high_norm >= 0.5 || low_norm >= high_norm)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  fill_window<T>(taps_out, window, window_symmetry_e::symmetric, static_cast<T>(window_param));
  const double center = 0.5 * static_cast<double>(n - 1);
  const double fc = 0.5 * (low_norm + high_norm);
  double center_gain = 0.0;

  for (std::size_t i = 0; i < n; ++i)
  {
    const double m = static_cast<double>(i) - center;
    const double ideal = 2.0 * high_norm * cx::sinc(2.0 * high_norm * m) - 2.0 * low_norm * cx::sinc(2.0 * low_norm * m);
    const double val = ideal * static_cast<double>(taps_out[i]);
    taps_out[i] = static_cast<T>(val);
    center_gain += val * cx::cos(TWO_PI<double> * fc * m);
  }

  if (cx::abs(center_gain) > 1e-12)
  {
    const T inv = static_cast<T>(1.0 / center_gain);
    for (auto& h : taps_out)
    {
      h *= inv;
    }
  }
  return {};
}

template <real_sample_c T, std::size_t NumTaps>
[[nodiscard]] constexpr auto design_fir_bandpass(
    double low_norm,
    double high_norm,
    window_e window = window_e::hamming,
    double window_param = 8.6) noexcept -> std::array<T, NumTaps>
{
  std::array<T, NumTaps> h{};
  (void)fill_fir_bandpass<T>(h, low_norm, high_norm, window, window_param);
  return h;
}

// Windowed-sinc bandstop (notch) FIR designer (odd length).
template <real_sample_c T>
constexpr auto fill_fir_bandstop(
    std::span<T> taps_out,
    double low_norm,
    double high_norm,
    window_e window = window_e::hamming,
    double window_param = 8.6) noexcept -> result_t<void>
{
  const std::size_t n = taps_out.size();
  if (n == 0 || (n & 1U) == 0U || low_norm <= 0.0 || high_norm >= 0.5 || low_norm >= high_norm)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  fill_window<T>(taps_out, window, window_symmetry_e::symmetric, static_cast<T>(window_param));
  const double center = 0.5 * static_cast<double>(n - 1);
  double dc_gain = 0.0;
  for (std::size_t i = 0; i < n; ++i)
  {
    const double m = static_cast<double>(i) - center;
    const double bp = 2.0 * high_norm * cx::sinc(2.0 * high_norm * m) - 2.0 * low_norm * cx::sinc(2.0 * low_norm * m);
    const double delta = (i == n / 2) ? 1.0 : 0.0;
    const double val = (delta - bp) * static_cast<double>(taps_out[i]);
    taps_out[i] = static_cast<T>(val);
    dc_gain += val;
  }

  if (cx::abs(dc_gain) > 1e-12)
  {
    const T inv = static_cast<T>(1.0 / dc_gain);
    for (auto& h : taps_out)
    {
      h *= inv;
    }
  }
  return {};
}

// Root-Raised-Cosine (RRC) matched pulse-shaping filter.
//
// `samples_per_symbol` > 0, `rolloff` alpha in [0, 1]. Normalized to unit energy
// (sum h[n]^2 == 1) so cascading TX RRC + RX RRC produces an exact Nyquist
// Raised-Cosine pulse with peak 1.0 at lag 0 and zero ISI at +/- k * sps.
template <real_sample_c T>
constexpr auto fill_rrc(
    std::span<T> taps_out,
    double samples_per_symbol,
    double rolloff) noexcept -> result_t<void>
{
  const std::size_t n = taps_out.size();
  if (n == 0 || samples_per_symbol <= 0.0 || rolloff < 0.0 || rolloff > 1.0)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  const double center = 0.5 * static_cast<double>(n - 1);
  double energy = 0.0;

  for (std::size_t i = 0; i < n; ++i)
  {
    const double t = (static_cast<double>(i) - center) / samples_per_symbol;
    double val = 0.0;

    if (cx::abs(t) < 1e-12)
    {
      val = 1.0 - rolloff + (4.0 * rolloff * INV_PI<double>);
    }
    else if (rolloff > 0.0 && cx::abs(cx::abs(4.0 * rolloff * t) - 1.0) < 1e-9)
    {
      const double arg = PI<double> / (4.0 * rolloff);
      const auto sc = cx::sincos_double(arg);
      val = (rolloff * INV_SQRT2<double>) * ((1.0 + 2.0 * INV_PI<double>) * sc.sin + (1.0 - 2.0 * INV_PI<double>) * sc.cos);
    }
    else
    {
      const double num = cx::sin(PI<double> * t * (1.0 - rolloff)) + 4.0 * rolloff * t * cx::cos(PI<double> * t * (1.0 + rolloff));
      const double four_at = 4.0 * rolloff * t;
      const double den = PI<double> * t * (1.0 - four_at * four_at);
      val = num / den;
    }

    taps_out[i] = static_cast<T>(val);
    energy += val * val;
  }

  if (energy > 0.0)
  {
    const T inv_norm = static_cast<T>(1.0 / cx::sqrt(energy));
    for (auto& h : taps_out)
    {
      h *= inv_norm;
    }
  }
  return {};
}

template <real_sample_c T, std::size_t NumTaps>
[[nodiscard]] constexpr auto design_rrc(double samples_per_symbol, double rolloff) noexcept -> std::array<T, NumTaps>
{
  std::array<T, NumTaps> h{};
  (void)fill_rrc<T>(h, samples_per_symbol, rolloff);
  return h;
}

// Raised-Cosine (RC) Nyquist zero-ISI filter (peak normalized to 1.0 at center tap).
template <real_sample_c T>
constexpr auto fill_rc(
    std::span<T> taps_out,
    double samples_per_symbol,
    double rolloff) noexcept -> result_t<void>
{
  const std::size_t n = taps_out.size();
  if (n == 0 || samples_per_symbol <= 0.0 || rolloff < 0.0 || rolloff > 1.0)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  const double center = 0.5 * static_cast<double>(n - 1);
  for (std::size_t i = 0; i < n; ++i)
  {
    const double t = (static_cast<double>(i) - center) / samples_per_symbol;
    double val = 0.0;
    if (rolloff > 0.0 && cx::abs(cx::abs(2.0 * rolloff * t) - 1.0) < 1e-9)
    {
      val = (PI<double> * 0.25) * cx::sinc(1.0 / (2.0 * rolloff));
    }
    else
    {
      const double two_at = 2.0 * rolloff * t;
      val = cx::sinc(t) * cx::cos(PI<double> * rolloff * t) / (1.0 - two_at * two_at);
    }
    taps_out[i] = static_cast<T>(val);
  }
  return {};
}

// Gaussian pulse-shaping FIR filter for GFSK / GMSK modems (BT = bandwidth * symbol_period).
// Normalized so sum(taps) == 1.0 (preserving exact modulation index h across 1 symbol integration).
template <real_sample_c T>
constexpr auto fill_gaussian(
    std::span<T> taps_out,
    double samples_per_symbol,
    double bt_product) noexcept -> result_t<void>
{
  const std::size_t n = taps_out.size();
  if (n == 0 || samples_per_symbol <= 0.0 || bt_product <= 0.0)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  const double center = 0.5 * static_cast<double>(n - 1);
  const double alpha = cx::sqrt(LN2<double> * 0.5) / bt_product;
  const double coeff = cx::sqrt(PI<double>) / alpha;
  double sum = 0.0;

  for (std::size_t i = 0; i < n; ++i)
  {
    const double t = (static_cast<double>(i) - center) / samples_per_symbol;
    const double u = PI<double> * t / alpha;
    const double val = coeff * cx::exp(-u * u);
    taps_out[i] = static_cast<T>(val);
    sum += val;
  }

  if (sum > 0.0)
  {
    const T inv = static_cast<T>(1.0 / sum);
    for (auto& h : taps_out)
    {
      h *= inv;
    }
  }
  return {};
}

// Odd-length Type-III FIR Hilbert transformer: h[m] = (2 / (pi * m)) * sin^2(pi * m / 2).
template <real_sample_c T>
constexpr auto fill_fir_hilbert(
    std::span<T> taps_out,
    window_e window = window_e::blackman_harris_4,
    double window_param = 8.6) noexcept -> result_t<void>
{
  const std::size_t n = taps_out.size();
  if (n < 3 || (n & 1U) == 0U)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  fill_window<T>(taps_out, window, window_symmetry_e::symmetric, static_cast<T>(window_param));
  const auto mid = static_cast<int64_t>(n / 2);
  for (std::size_t i = 0; i < n; ++i)
  {
    const int64_t m = static_cast<int64_t>(i) - mid;
    if ((m & 1LL) == 0LL)
    {
      taps_out[i] = T{0};
    }
    else
    {
      const double ideal = 2.0 / (PI<double> * static_cast<double>(m));
      taps_out[i] = static_cast<T>(ideal * static_cast<double>(taps_out[i]));
    }
  }
  return {};
}

// Parks-McClellan (Remez exchange) minimax equiripple Type-I linear-phase FIR designer.
//
// Each band specifies [low_norm, high_norm] in [0.0, 0.5] cycles/sample, target
// real amplitude `desired`, and relative ripple weight `weight` > 0.
struct remez_band_t
{
  double low_norm = 0.0;
  double high_norm = 0.5;
  double desired = 1.0;
  double weight = 1.0;
};

#if SIG_HOSTED

template <real_sample_c T>
[[nodiscard]] auto design_remez(
    std::span<const remez_band_t> bands,
    std::span<T> taps_out,
    int max_iterations = 40) noexcept -> result_t<double>
{
  const std::size_t n = taps_out.size();
  if (n < 3 || (n & 1U) == 0U || bands.empty() || max_iterations <= 0)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  for (std::size_t b = 0; b < bands.size(); ++b)
  {
    if (bands[b].low_norm < 0.0 || bands[b].high_norm > 0.5 || bands[b].low_norm >= bands[b].high_norm || bands[b].weight <= 0.0)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (b > 0 && bands[b].low_norm <= bands[b - 1].high_norm)
    {
      return std::unexpected(error_e::invalid_argument);
    }
  }

  const std::size_t half_order = n / 2;   // M
  const std::size_t num_ext = half_order + 2; // r = M + 2
  constexpr std::size_t GRID_DENSITY = 16;
  const double df = 0.5 / static_cast<double>(GRID_DENSITY * half_order);

  std::vector<double> grid_x;
  std::vector<double> grid_d;
  std::vector<double> grid_w;
  std::vector<uint8_t> is_band_edge;
  grid_x.reserve(GRID_DENSITY * half_order + 4 * bands.size());
  grid_d.reserve(grid_x.capacity());
  grid_w.reserve(grid_x.capacity());
  is_band_edge.reserve(grid_x.capacity());

  for (const auto& band : bands)
  {
    const double span = band.high_norm - band.low_norm;
    const auto steps = std::max<std::size_t>(2, static_cast<std::size_t>(span / df + 0.5));
    for (std::size_t s = 0; s <= steps; ++s)
    {
      const double f = band.low_norm + span * (static_cast<double>(s) / static_cast<double>(steps));
      grid_x.push_back(cx::cos(TWO_PI<double> * f));
      grid_d.push_back(band.desired);
      grid_w.push_back(band.weight);
      is_band_edge.push_back((s == 0 || s == steps) ? uint8_t{1} : uint8_t{0});
    }
  }

  const std::size_t g_len = grid_x.size();
  if (g_len < num_ext)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  std::vector<std::size_t> ext(num_ext);
  for (std::size_t k = 0; k < num_ext; ++k)
  {
    ext[k] = (k * (g_len - 1)) / (num_ext - 1);
  }

  std::vector<double> beta(num_ext);
  std::vector<double> gamma(half_order + 1);
  std::vector<double> y_ext(num_ext);
  std::vector<double> err(g_len);
  std::vector<std::size_t> cand;
  cand.reserve(num_ext + 16);

  auto eval_poly = [&](double x) noexcept -> double
  {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t k = 0; k <= half_order; ++k)
    {
      const double diff = x - grid_x[ext[k]];
      if (cx::abs(diff) < 1e-14)
      {
        return y_ext[k];
      }
      const double c = gamma[k] / diff;
      num += c * y_ext[k];
      den += c;
    }
    return num / den;
  };

  double delta = 0.0;
  for (int iter = 0; iter < max_iterations; ++iter)
  {
    // Scale differences by 2.0 (Chebyshev capacity of [-1, 1] is 0.5) to prevent underflow at high order.
    for (std::size_t k = 0; k < num_ext; ++k)
    {
      double prod = 1.0;
      const double xk = grid_x[ext[k]];
      for (std::size_t j = 0; j < num_ext; ++j)
      {
        if (j != k)
        {
          prod *= 2.0 * (xk - grid_x[ext[j]]);
        }
      }
      if (cx::abs(prod) < 1e-300)
      {
        return std::unexpected(error_e::numerical_singular);
      }
      beta[k] = 1.0 / prod;
    }

    for (std::size_t k = 0; k <= half_order; ++k)
    {
      gamma[k] = beta[k] * 2.0 * (grid_x[ext[k]] - grid_x[ext[num_ext - 1]]);
    }

    double num_d = 0.0;
    double den_d = 0.0;
    double sign = 1.0;
    for (std::size_t k = 0; k < num_ext; ++k)
    {
      const std::size_t idx = ext[k];
      num_d += beta[k] * grid_d[idx];
      den_d += sign * (beta[k] / grid_w[idx]);
      sign = -sign;
    }
    delta = num_d / den_d;

    sign = 1.0;
    for (std::size_t k = 0; k < num_ext; ++k)
    {
      const std::size_t idx = ext[k];
      y_ext[k] = grid_d[idx] - sign * (delta / grid_w[idx]);
      sign = -sign;
    }

    double max_abs_err = 0.0;
    for (std::size_t g = 0; g < g_len; ++g)
    {
      const double a_val = eval_poly(grid_x[g]);
      err[g] = grid_w[g] * (grid_d[g] - a_val);
      max_abs_err = std::max(max_abs_err, cx::abs(err[g]));
    }

    // Collect local extrema (including band edges) while collapsing adjacent same-sign peaks.
    cand.clear();
    for (std::size_t g = 0; g < g_len; ++g)
    {
      const double e = err[g];
      if (cx::abs(e) < 1e-15)
      {
        continue;
      }
      bool is_peak = (is_band_edge[g] != 0);
      if (!is_peak && g > 0 && g + 1 < g_len)
      {
        if (e > 0.0)
        {
          is_peak = (e >= err[g - 1]) && (e >= err[g + 1]) && (e > err[g - 1] || e > err[g + 1]);
        }
        else
        {
          is_peak = (e <= err[g - 1]) && (e <= err[g + 1]) && (e < err[g - 1] || e < err[g + 1]);
        }
      }

      if (!is_peak)
      {
        continue;
      }

      if (!cand.empty() && ((err[cand.back()] > 0.0) == (e > 0.0)))
      {
        if (cx::abs(e) > cx::abs(err[cand.back()]))
        {
          cand.back() = g;
        }
      }
      else
      {
        cand.push_back(g);
      }
    }

    if (cand.size() < num_ext)
    {
      break;
    }

    // Prune excess alternating extrema in adjacent (+/-) pairs to preserve strict alternation.
    while (cand.size() >= num_ext + 2)
    {
      std::size_t worst_i = 0;
      double worst_mag = cx::abs(err[cand[0]]) + cx::abs(err[cand[1]]);
      for (std::size_t i = 1; i + 1 < cand.size(); ++i)
      {
        const double pair_mag = cx::abs(err[cand[i]]) + cx::abs(err[cand[i + 1]]);
        if (pair_mag < worst_mag)
        {
          worst_mag = pair_mag;
          worst_i = i;
        }
      }
      cand.erase(cand.begin() + static_cast<std::ptrdiff_t>(worst_i),
                 cand.begin() + static_cast<std::ptrdiff_t>(worst_i + 2));
    }
    if (cand.size() == num_ext + 1)
    {
      if (cx::abs(err[cand.front()]) < cx::abs(err[cand.back()]))
      {
        cand.erase(cand.begin());
      }
      else
      {
        cand.pop_back();
      }
    }

    const bool unchanged = (cand == ext);
    ext = cand;
    const double abs_delta = cx::abs(delta);
    if (unchanged || (abs_delta > 0.0 && (max_abs_err - abs_delta) <= 1e-6 * abs_delta))
    {
      break;
    }
  }

  // Reconstruct Type-I impulse response h[0..N-1] via inverse cosine DFT of A(cos(2*pi*k/N)).
  std::vector<double> ak(half_order + 1);
  for (std::size_t k = 0; k <= half_order; ++k)
  {
    ak[k] = eval_poly(cx::cos(TWO_PI<double> * static_cast<double>(k) / static_cast<double>(n)));
  }

  const double inv_n = 1.0 / static_cast<double>(n);
  for (std::size_t m = 0; m <= half_order; ++m)
  {
    double sum = ak[0];
    for (std::size_t k = 1; k <= half_order; ++k)
    {
      sum += 2.0 * ak[k] * cx::cos(TWO_PI<double> * static_cast<double>(k * m) * inv_n);
    }
    const auto tap = static_cast<T>(sum * inv_n);
    taps_out[half_order - m] = tap;
    taps_out[half_order + m] = tap;
  }

  return cx::abs(delta);
}

#endif // SIG_HOSTED

} // namespace sig
