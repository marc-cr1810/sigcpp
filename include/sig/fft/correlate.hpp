// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/types.hpp"
#include "sig/fft/convolve.hpp"
#include "sig/fft/fft_plan.hpp"
#include "sig/fft/fft_util.hpp"
#include "sig/fft/rfft_plan.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

// Cross-correlation, autocorrelation and delay estimation.
//
// Convention (the one NumPy, SciPy and MATLAB use):
//
//   r[k] = sum_n x[n + k] * conj(y[n])
//
// so a peak at lag k > 0 means x is y delayed by k samples. The lags with any
// overlap run from -(ny - 1) to nx - 1; a lag outside that range is zero.

enum class xcorr_mode_e : uint8_t
{
  full,  // every lag with overlap: nx + ny - 1 outputs, from lag -(ny - 1)
  same,  // nx outputs centred on the full output, as SciPy's mode="same"
  valid, // lags where the shorter input lies wholly inside the longer: |nx - ny| + 1 outputs
};

enum class xcorr_scale_e : uint8_t
{
  none,     // r[k] as defined above
  biased,   // r[k] / max(nx, ny)
  unbiased, // r[k] / (max(nx, ny) - |k|), as MATLAB's xcorr(..., "unbiased")
  coeff,    // r[k] / sqrt(Ex * Ey): 1 at lag 0 for an autocorrelation
  local,    // r[k] / sqrt(energy of x and of y where they overlap at lag k); |result| <= 1
};

enum class xcorr_method_e : uint8_t
{
  automatic, // whichever of the two costs less for these sizes
  direct,    // one dot product per lag
  fft,       // FFT products: one transform of both, or overlap-save blocks for a long x
};

// A contiguous run of lags: first, first + 1, ..., first + count - 1.
struct xcorr_lags_t
{
  std::ptrdiff_t first = 0;
  std::size_t count = 0;

  [[nodiscard]] constexpr auto last() const noexcept -> std::ptrdiff_t
  {
    return first + static_cast<std::ptrdiff_t>(count) - 1;
  }

  [[nodiscard]] constexpr auto lag(std::size_t index) const noexcept -> std::ptrdiff_t
  {
    return first + static_cast<std::ptrdiff_t>(index);
  }
};

// What xcorr_plan_t's planner estimated for a configuration.
struct xcorr_cost_terms_t
{
  double macs = 0.0;           // multiply-adds the direct sums take
  double lane_macs = 0.0;      // lane multiply-adds the direct kernel runs for them
  double edge_macs = 0.0;      // and products it sums one by one
  double direct_ns = 0.0;      // predicted time of the direct sums
  double fft_ns = 0.0;         // predicted time of the best FFT layout
  std::size_t transforms = 0;  // transforms that layout runs per call
};

// The lags a mode produces for inputs of nx and ny samples.
[[nodiscard]] constexpr auto xcorr_lags(std::size_t nx, std::size_t ny, xcorr_mode_e mode) noexcept -> xcorr_lags_t
{
  if (nx == 0 || ny == 0)
  {
    return {};
  }
  const auto sx = static_cast<std::ptrdiff_t>(nx);
  const auto sy = static_cast<std::ptrdiff_t>(ny);
  switch (mode)
  {
  case xcorr_mode_e::same:
    return {.first = (sy - 1) / 2 - (sy - 1), .count = nx};
  case xcorr_mode_e::valid:
    return {.first = std::min(sx, sy) - sy, .count = static_cast<std::size_t>(sx > sy ? sx - sy : sy - sx) + 1};
  case xcorr_mode_e::full:
  default:
    return {.first = -(sy - 1), .count = nx + ny - 1};
  }
}

// Lags -max_lag ... max_lag, as MATLAB's xcorr(x, y, maxlag).
[[nodiscard]] constexpr auto xcorr_lags_within(std::size_t max_lag) noexcept -> xcorr_lags_t
{
  return {.first = -static_cast<std::ptrdiff_t>(max_lag), .count = 2 * max_lag + 1};
}

// The strongest lag of a correlation, by magnitude, refined to a fraction of a
// sample by fitting a parabola through the magnitudes either side of it.
template <sample_c S>
struct xcorr_peak_t
{
  std::ptrdiff_t lag = 0;    // lag of the largest |r|
  double delay = 0.0;        // lag refined by parabolic interpolation, within half a sample of `lag`
  real_of_t<S> magnitude{};  // |r| at `lag`
  S value{};                 // r at `lag`; its phase is the carrier phase offset for complex inputs
  std::size_t index = 0;     // position of `lag` in the correlation it was found in
  bool found = false;        // false only for an empty input
};

template <sample_c S>
[[nodiscard]] auto xcorr_peak(std::span<const S> r, std::ptrdiff_t first_lag = 0) noexcept -> xcorr_peak_t<S>
{
  using real_t = real_of_t<S>;
  xcorr_peak_t<S> peak{};
  if (r.empty())
  {
    return peak;
  }
  const auto mag2 = [](const S& v) noexcept -> real_t {
    if constexpr (complex_sample_c<S>)
    {
      return v.real() * v.real() + v.imag() * v.imag();
    }
    else
    {
      return v * v;
    }
  };
  std::size_t best = 0;
  real_t best_m2 = mag2(r[0]);
  for (std::size_t i = 1; i < r.size(); ++i)
  {
    const real_t m2 = mag2(r[i]);
    if (m2 > best_m2)
    {
      best_m2 = m2;
      best = i;
    }
  }
  double frac = 0.0;
  if (best > 0 && best + 1 < r.size())
  {
    const double a = std::sqrt(static_cast<double>(mag2(r[best - 1])));
    const double b = std::sqrt(static_cast<double>(best_m2));
    const double c = std::sqrt(static_cast<double>(mag2(r[best + 1])));
    const double den = a - 2.0 * b + c;
    if (den < 0.0)
    {
      frac = std::clamp(0.5 * (a - c) / den, -0.5, 0.5);
    }
  }
  peak.index = best;
  peak.lag = first_lag + static_cast<std::ptrdiff_t>(best);
  peak.delay = static_cast<double>(peak.lag) + frac;
  peak.magnitude = std::sqrt(best_m2);
  peak.value = r[best];
  peak.found = true;
  return peak;
}

#if SIG_HOSTED

namespace detail
{

template <sample_c S>
[[nodiscard]] SIG_ALWAYS_INLINE auto xcorr_norm2(const S& v) noexcept -> double
{
  if constexpr (complex_sample_c<S>)
  {
    return static_cast<double>(v.real()) * v.real() + static_cast<double>(v.imag()) * v.imag();
  }
  else
  {
    return static_cast<double>(v) * v;
  }
}

template <sample_c S>
[[nodiscard]] inline auto xcorr_energy(std::span<const S> v) noexcept -> double
{
  double e = 0.0;
  for (const auto& s : v)
  {
    e += xcorr_norm2(s);
  }
  return e;
}

// Smallest even 5-smooth length >= n: real transforms of even length run as
// half-length complex ones.
[[nodiscard]] constexpr auto xcorr_even_fft_size(std::size_t n) noexcept -> std::size_t
{
  return 2 * next_fast_fft_size(std::max<std::size_t>((n + 1) / 2, 1));
}

// Number of products in the direct sums for lags [lo, hi] (each clipped to overlap).
[[nodiscard]] constexpr auto xcorr_direct_macs(
    std::size_t nx, std::size_t ny, std::ptrdiff_t lo, std::ptrdiff_t hi) noexcept -> double
{
  const auto sx = static_cast<std::ptrdiff_t>(nx);
  const auto sy = static_cast<std::ptrdiff_t>(ny);
  // overlap(k) = min(sy, sx - k) - max(0, -k), piecewise linear; sum it per segment.
  double total = 0.0;
  const auto overlap = [&](std::ptrdiff_t k) noexcept -> double {
    const std::ptrdiff_t v = std::min(sy, sx - k) - std::max<std::ptrdiff_t>(0, -k);
    return v > 0 ? static_cast<double>(v) : 0.0;
  };
  // Breakpoints where a min/max switches: k = 0 and k = sx - sy.
  std::ptrdiff_t cuts[4] = {lo, std::clamp<std::ptrdiff_t>(0, lo, hi + 1),
                            std::clamp<std::ptrdiff_t>(sx - sy, lo, hi + 1), hi + 1};
  std::sort(cuts + 1, cuts + 3);
  for (int s = 0; s < 3; ++s)
  {
    const std::ptrdiff_t a = cuts[s];
    const std::ptrdiff_t b = cuts[s + 1] - 1;
    if (b < a)
    {
      continue;
    }
    // Linear within the segment: the mean of its end values times its length.
    total += 0.5 * (overlap(a) + overlap(b)) * static_cast<double>(b - a + 1);
  }
  return total;
}

// The work of simd::xcorr_direct for lags [lo, hi], block by block as it does
// it: lane products (each block's lags times the range of y it runs over,
// padding included) and products summed one by one at the ends of a y too
// long to pad.
struct xcorr_direct_work_t
{
  double lane_macs = 0.0;
  double edge_macs = 0.0;
};

[[nodiscard]] inline auto xcorr_direct_work(
    std::size_t nx_, std::size_t ny_, std::ptrdiff_t lo, std::ptrdiff_t hi, simd::xcorr_direct_shape_t shape) noexcept
    -> xcorr_direct_work_t
{
  const auto nx = static_cast<std::ptrdiff_t>(nx_);
  const auto ny = static_cast<std::ptrdiff_t>(ny_);
  const auto b = static_cast<std::ptrdiff_t>(std::max<std::size_t>(shape.block_lags, 1));
  const bool padded = ny + 2 * b - 2 <= static_cast<std::ptrdiff_t>(shape.edge_pad);
  const auto n0 = [](std::ptrdiff_t k) noexcept { return k < 0 ? -k : std::ptrdiff_t{0}; };
  const auto n1 = [&](std::ptrdiff_t k) noexcept { return std::min(ny, nx - k); };
  xcorr_direct_work_t w{};
  const std::ptrdiff_t interior_lo = 0;
  const std::ptrdiff_t interior_hi = nx - ny - b + 1; // last k0 of a whole interior block
  for (std::ptrdiff_t k0 = lo; k0 <= hi; k0 += b)
  {
    if (k0 >= interior_lo && k0 <= interior_hi)
    {
      // A run of interior blocks costs the same each: count them at once.
      const std::ptrdiff_t last = std::min(interior_hi, hi - b + 1);
      if (last >= k0)
      {
        const std::ptrdiff_t blocks = (last - k0) / b + 1;
        w.lane_macs += static_cast<double>(blocks * b * ny);
        k0 += (blocks - 1) * b;
        continue;
      }
    }
    if (padded)
    {
      w.lane_macs += static_cast<double>(b * std::max<std::ptrdiff_t>(0, n1(k0) - n0(k0 + b - 1)));
    }
    else
    {
      const std::ptrdiff_t c0 = n0(k0);
      const std::ptrdiff_t c1 = n1(k0 + b - 1);
      w.lane_macs += static_cast<double>(b * std::max<std::ptrdiff_t>(0, c1 - c0));
      for (std::ptrdiff_t k = k0; k < std::min(k0 + b, hi + 1); ++k)
      {
        const std::ptrdiff_t len = std::max<std::ptrdiff_t>(0, n1(k) - n0(k));
        const std::ptrdiff_t common = c1 > c0 ? std::max<std::ptrdiff_t>(0, std::min(c1, n1(k)) - std::max(c0, n0(k))) : 0;
        w.edge_macs += static_cast<double>(len - common);
      }
    }
  }
  return w;
}

} // namespace detail

// Reusable cross-correlation of an nx-sample x against an ny-sample y over a
// fixed run of lags. configure() allocates and plans; correlate() does not
// allocate. The method follows the sizes: direct sums when they are cheap, one
// FFT product, or overlap-save blocks when x is much longer than y.
//
// set_reference() transforms y once for repeated correlations against it
// (a code search, a radar or sonar pulse); correlate_ref() then costs one
// forward and one inverse transform per block.
template <sample_c S = std::complex<float>>
class xcorr_plan_t
{
public:
  using sample_t = S;
  using real_t = real_of_t<S>;
  using complex_t = std::complex<real_t>;
  static constexpr bool is_complex = complex_sample_c<S>;

  xcorr_plan_t() noexcept = default;

  xcorr_plan_t(
      std::size_t nx,
      std::size_t ny,
      xcorr_mode_e mode = xcorr_mode_e::full,
      xcorr_method_e method = xcorr_method_e::automatic) noexcept
  {
    sig::detail::check_constructor_settings(configure(nx, ny, mode, method));
  }

  xcorr_plan_t(
      std::size_t nx,
      std::size_t ny,
      xcorr_lags_t lags,
      xcorr_method_e method = xcorr_method_e::automatic) noexcept
  {
    sig::detail::check_constructor_settings(configure(nx, ny, lags, method));
  }

  xcorr_plan_t(xcorr_plan_t&&) noexcept = default;
  auto operator=(xcorr_plan_t&&) noexcept -> xcorr_plan_t& = default;
  xcorr_plan_t(const xcorr_plan_t&) = delete;
  auto operator=(const xcorr_plan_t&) -> xcorr_plan_t& = delete;

  [[nodiscard]] auto configure(
      std::size_t nx,
      std::size_t ny,
      xcorr_mode_e mode = xcorr_mode_e::full,
      xcorr_method_e method = xcorr_method_e::automatic,
      std::size_t fft_len = 0) noexcept -> result_t<void>
  {
    return configure(nx, ny, xcorr_lags(nx, ny, mode), method, fft_len);
  }

  // `fft_len`, when not 0, forces the FFT method with blocks of about that
  // length (rounded up to a fast even length of at least 2 ny); for tests and
  // tuning. A length that covers every lag in one transform uses one.
  [[nodiscard]] auto configure(
      std::size_t nx,
      std::size_t ny,
      xcorr_lags_t lags,
      xcorr_method_e method = xcorr_method_e::automatic,
      std::size_t fft_len = 0) noexcept -> result_t<void>
  {
    // configure_autocorr() sets m_autocorr just before calling here; any
    // other call plans a cross-correlation.
    const bool autocorr = std::exchange(m_autocorr_next, false);
    m_autocorr = autocorr && nx == ny;
    m_valid = false;
    m_has_ref = false;
    if (nx == 0 || ny == 0 || lags.count == 0)
    {
      return std::unexpected(error_e::invalid_size);
    }
    m_nx = nx;
    m_ny = ny;
    m_lags = lags;

    const auto sy = static_cast<std::ptrdiff_t>(ny);
    const auto sx = static_cast<std::ptrdiff_t>(nx);
    m_lo = std::max(lags.first, -(sy - 1));
    m_hi = std::min(lags.last(), sx - 1);
    m_strategy = strategy_e::direct;
    m_fft_len = 0;

    m_cost = {};
    if (m_lo <= m_hi)
    {
      const auto cost = simd::xcorr_cost(std::is_same_v<real_t, double>, is_complex);
      const auto count = static_cast<std::size_t>(m_hi - m_lo + 1);
      m_cost.macs = detail::xcorr_direct_macs(nx, ny, m_lo, m_hi);
      const auto work = detail::xcorr_direct_work(nx, ny, m_lo, m_hi,
                                                  simd::xcorr_direct_shape(std::is_same_v<real_t, double>, is_complex));
      m_cost.lane_macs = work.lane_macs;
      m_cost.edge_macs = work.edge_macs;
      const double direct_ns = cost.mac_ns * work.lane_macs + cost.edge_ns * work.edge_macs +
                               cost.lag_ns * static_cast<double>(count) + cost.call_ns;
      // A transform of length n: the FFT itself, the pointwise work around
      // it (copies, the product, the scaling), and a fixed cost per call.
      const auto transform_ns = [&](std::size_t n) noexcept -> double {
        const double nc = static_cast<double>(is_complex ? n : n / 2);
        const bool big = nc * static_cast<double>(sizeof(complex_t)) > cost.big_bytes;
        return (cost.fft_ns + (big ? cost.fft_big_ns : 0.0)) * nc * std::log2(std::max(nc, 2.0)) +
               cost.point_ns * nc + cost.transform_ns;
      };
      // Transforms per call besides the blocks: y's, unless it is x itself.
      const std::size_t extra = m_autocorr ? 0 : 1;
      // One transform: lag k lands at k mod N, and no other lag with overlap
      // may land on a requested one. Both inputs must also fit, unwrapped.
      const std::size_t n_one = detail::xcorr_even_fft_size(
          static_cast<std::size_t>(std::max({m_hi + sy, sx - m_lo, sx, sy})));
      std::size_t best_n = n_one;
      std::size_t best_transforms = 2 + extra;
      double best_fft = static_cast<double>(best_transforms) * transform_ns(n_one);
      bool blocks = false;
      // Overlap-save: fast even lengths from 2 ny up, while shorter than n_one.
      if (!m_autocorr)
      {
        for (std::size_t m = 2 * ny;; m *= 2)
        {
          const std::size_t n = detail::xcorr_even_fft_size(m);
          if (n >= n_one)
          {
            break;
          }
          const std::size_t step = n - ny + 1;
          const std::size_t transforms = 2 * ((count + step - 1) / step) + 1;
          const double t = static_cast<double>(transforms) * transform_ns(n);
          if (t < best_fft)
          {
            best_fft = t;
            best_n = n;
            best_transforms = transforms;
            blocks = true;
          }
        }
      }
      if (fft_len != 0)
      {
        const std::size_t n = detail::xcorr_even_fft_size(std::max(fft_len, 2 * ny));
        blocks = n < n_one;
        best_n = blocks ? n : n_one;
        const std::size_t step = best_n - ny + 1;
        best_transforms = blocks ? 2 * ((count + step - 1) / step) + 1 : 2 + extra;
        method = xcorr_method_e::fft;
      }
      m_cost.direct_ns = direct_ns;
      m_cost.fft_ns = best_fft;
      m_cost.transforms = best_transforms;

      bool use_fft = false;
      if (method == xcorr_method_e::fft)
      {
        use_fft = true;
      }
      else if (method == xcorr_method_e::automatic)
      {
        use_fft = best_fft < direct_ns;
      }
      if (use_fft)
      {
        m_strategy = blocks ? strategy_e::blocks : strategy_e::single;
        m_fft_len = best_n;
      }
    }

    if (m_strategy == strategy_e::direct)
    {
      m_fwd = {};
      m_time = {};
      m_spec = {};
      m_spec_y = {};
      m_spec_ref = {};
    }
    else
    {
      if (const auto r = m_fwd.configure(m_fft_len); !r)
      {
        return r;
      }
      const std::size_t bins = is_complex ? m_fft_len : m_fft_len / 2 + 1;
      if (!m_time.resize(m_fft_len) || !m_spec.resize(bins) || !m_spec_y.resize(bins) || !m_spec_ref.resize(bins))
      {
        return std::unexpected(error_e::out_of_memory);
      }
    }
    if (!m_ref.resize(ny))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_valid = true;
    return {};
  }

  // For autocorrelations, correlate(x, x, ...): the FFT method then needs one
  // transform fewer, which moves the choice between the methods.
  [[nodiscard]] auto configure_autocorr(
      std::size_t n,
      xcorr_lags_t lags,
      xcorr_method_e method = xcorr_method_e::automatic,
      std::size_t fft_len = 0) noexcept -> result_t<void>
  {
    m_autocorr_next = true;
    return configure(n, n, lags, method, fft_len);
  }

  [[nodiscard]] auto configure_autocorr(
      std::size_t n,
      xcorr_mode_e mode = xcorr_mode_e::full,
      xcorr_method_e method = xcorr_method_e::automatic) noexcept -> result_t<void>
  {
    return configure_autocorr(n, xcorr_lags(n, n, mode), method);
  }

  // The planner's estimates for these sizes, whichever method it chose: for
  // tuning and for the evidence tools.
  [[nodiscard]] auto cost_terms() const noexcept -> xcorr_cost_terms_t
  {
    return m_cost;
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto input_size() const noexcept -> std::size_t
  {
    return m_nx;
  }

  [[nodiscard]] auto reference_size() const noexcept -> std::size_t
  {
    return m_ny;
  }

  [[nodiscard]] auto lags() const noexcept -> xcorr_lags_t
  {
    return m_lags;
  }

  [[nodiscard]] auto output_size() const noexcept -> std::size_t
  {
    return m_lags.count;
  }

  // The method configure() settled on: direct or fft.
  [[nodiscard]] auto method() const noexcept -> xcorr_method_e
  {
    return m_strategy == strategy_e::direct ? xcorr_method_e::direct : xcorr_method_e::fft;
  }

  // Transform length, or 0 for the direct method.
  [[nodiscard]] auto fft_size() const noexcept -> std::size_t
  {
    return m_fft_len;
  }

  // True when the FFT method runs in overlap-save blocks rather than one transform.
  [[nodiscard]] auto uses_blocks() const noexcept -> bool
  {
    return m_strategy == strategy_e::blocks;
  }

  [[nodiscard]] auto has_reference() const noexcept -> bool
  {
    return m_has_ref;
  }

  // r[k] for the configured lags into out[0 .. output_size()). x must hold
  // input_size() samples and y reference_size(). Passing the same span as x and
  // y computes an autocorrelation, with one transform fewer on the FFT method.
  auto correlate(
      std::span<const S> x,
      std::span<const S> y,
      std::span<S> out,
      xcorr_scale_e scale = xcorr_scale_e::none) noexcept -> result_t<void>
  {
    if (const auto r = check(x, out); !r)
    {
      return r;
    }
    if (y.size() != m_ny)
    {
      return std::unexpected(error_e::invalid_size);
    }
    run(x, y, out, scale, false);
    return {};
  }

  // Keep y (reference_size() samples) for correlate_ref(), transformed once.
  auto set_reference(std::span<const S> y) noexcept -> result_t<void>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (y.size() != m_ny)
    {
      return std::unexpected(error_e::invalid_size);
    }
    m_ref_energy = detail::xcorr_energy(y);
    std::copy(y.begin(), y.end(), m_ref.data());
    if (m_strategy != strategy_e::direct)
    {
      reference_spectrum(y, m_spec_ref.data());
    }
    m_has_ref = true;
    return {};
  }

  // As correlate(x, y, ...), against the reference from set_reference().
  auto correlate_ref(
      std::span<const S> x,
      std::span<S> out,
      xcorr_scale_e scale = xcorr_scale_e::none) noexcept -> result_t<void>
  {
    if (const auto r = check(x, out); !r)
    {
      return r;
    }
    if (!m_has_ref)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    run(x, {}, out, scale, true);
    return {};
  }

private:
  enum class strategy_e : uint8_t
  {
    direct,
    single,
    blocks,
  };

  using plan_t = std::conditional_t<is_complex, fft_plan_t<real_t>, rfft_plan_t<real_t>>;

  [[nodiscard]] auto check(std::span<const S> x, std::span<S> out) const noexcept -> result_t<void>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (x.size() != m_nx)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (out.size() < m_lags.count)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    return {};
  }

  // The spectrum the strategy multiplies by, scaled by 1 / N: conj(Y) for one
  // transform, the transform of conj(y) reversed for overlap-save blocks.
  auto reference_spectrum(std::span<const S> y, complex_t* spec) noexcept -> void
  {
    S* t = m_time.data();
    std::fill_n(t, m_fft_len, S{});
    if (m_strategy == strategy_e::single)
    {
      std::copy(y.begin(), y.end(), t);
    }
    else
    {
      for (std::size_t m = 0; m < m_ny; ++m)
      {
        t[m] = conj_of(y[m_ny - 1 - m]);
      }
    }
    forward(t, spec);
    const std::size_t bins = m_spec.size();
    const real_t inv_n = real_t{1} / static_cast<real_t>(m_fft_len);
    if (m_strategy == strategy_e::single)
    {
      for (std::size_t k = 0; k < bins; ++k)
      {
        spec[k] = std::conj(spec[k]) * inv_n;
      }
    }
    else
    {
      for (std::size_t k = 0; k < bins; ++k)
      {
        spec[k] *= inv_n;
      }
    }
  }

  [[nodiscard]] static SIG_ALWAYS_INLINE auto conj_of(const S& v) noexcept -> S
  {
    if constexpr (is_complex)
    {
      return std::conj(v);
    }
    else
    {
      return v;
    }
  }

  auto forward(const S* in, complex_t* out) noexcept -> void
  {
    const std::size_t bins = m_spec.size();
    (void)m_fwd.forward(std::span<const S>{in, m_fft_len}, std::span<complex_t>{out, bins}, fft_norm_e::none);
  }

  auto inverse(complex_t* in, S* out) noexcept -> void
  {
    const std::size_t bins = m_spec.size();
    (void)m_fwd.inverse(std::span<const complex_t>{in, bins}, std::span<S>{out, m_fft_len}, fft_norm_e::none);
  }

  static auto multiply(complex_t* a, const complex_t* b, std::size_t n) noexcept -> void
  {
    if constexpr (std::is_same_v<real_t, float>)
    {
      simd::complex_mul(std::span<const complex_t>{a, n}, std::span<const complex_t>{b, n}, std::span<complex_t>{a, n});
    }
    else
    {
      // Spelled out: std::complex<double>'s operator* calls __muldc3 for
      // its NaN handling unless the user's build has -ffast-math.
      for (std::size_t k = 0; k < n; ++k)
      {
        const real_t ar = a[k].real();
        const real_t ai = a[k].imag();
        const real_t br = b[k].real();
        const real_t bi = b[k].imag();
        a[k] = {ar * br - ai * bi, ar * bi + ai * br};
      }
    }
  }

  auto run(std::span<const S> x, std::span<const S> y, std::span<S> out, xcorr_scale_e scale, bool use_ref) noexcept
      -> void
  {
    const std::span<const S> yy = use_ref ? std::span<const S>{m_ref.data(), m_ny} : y;
    const std::size_t count = m_lags.count;
    // Outputs whose lags have no overlap are zero.
    const auto lead = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(m_lo - m_lags.first, 0,
                                                                            static_cast<std::ptrdiff_t>(count)));
    std::fill_n(out.data(), std::min(lead, count), S{});
    if (m_lo > m_hi)
    {
      std::fill_n(out.data(), count, S{});
      return;
    }
    const auto n_mid = static_cast<std::size_t>(m_hi - m_lo + 1);
    std::fill(out.begin() + static_cast<std::ptrdiff_t>(lead + n_mid), out.begin() + static_cast<std::ptrdiff_t>(count),
              S{});
    S* dst = out.data() + lead;

    switch (m_strategy)
    {
    case strategy_e::direct:
      run_direct(x.data(), yy.data(), dst);
      break;
    case strategy_e::single:
      run_single(x, yy, dst, use_ref);
      break;
    case strategy_e::blocks:
      run_blocks(x, yy, dst, use_ref);
      break;
    }

    apply_scale(x, yy, dst, scale, use_ref);
  }

  auto run_direct(const S* x, const S* y, S* dst) const noexcept -> void
  {
    simd::xcorr_direct(x, m_nx, y, m_ny, m_lo, static_cast<std::size_t>(m_hi - m_lo + 1), dst);
  }

  auto run_single(std::span<const S> x, std::span<const S> y, S* dst, bool use_ref) noexcept -> void
  {
    S* t = m_time.data();
    complex_t* sx = m_spec.data();
    const std::size_t bins = m_spec.size();
    const bool autocorr = !use_ref && x.data() == y.data();

    const auto transform_padded = [&](std::span<const S> v, complex_t* spec) noexcept {
      if (v.size() == m_fft_len)
      {
        forward(v.data(), spec);
      }
      else
      {
        std::copy(v.begin(), v.end(), t);
        std::fill(t + v.size(), t + m_fft_len, S{});
        forward(t, spec);
      }
    };

    transform_padded(x, sx);
    if (use_ref)
    {
      multiply(sx, m_spec_ref.data(), bins);
    }
    else if (autocorr)
    {
      const real_t inv_n = real_t{1} / static_cast<real_t>(m_fft_len);
      for (std::size_t k = 0; k < bins; ++k)
      {
        const complex_t v = sx[k];
        sx[k] = {(v.real() * v.real() + v.imag() * v.imag()) * inv_n, real_t{0}};
      }
    }
    else
    {
      complex_t* sy = m_spec_y.data();
      transform_padded(y, sy);
      if constexpr (std::is_same_v<real_t, float>)
      {
        simd::complex_conj_mul(std::span<const complex_t>{sx, bins}, std::span<const complex_t>{sy, bins},
                               std::span<complex_t>{sx, bins});
      }
      else
      {
        // One pass, products spelled out (see multiply()).
        const real_t inv_n = real_t{1} / static_cast<real_t>(m_fft_len);
        for (std::size_t k = 0; k < bins; ++k)
        {
          const real_t ar = sx[k].real();
          const real_t ai = sx[k].imag();
          const real_t br = sy[k].real();
          const real_t bi = sy[k].imag();
          sx[k] = {(ar * br + ai * bi) * inv_n, (ai * br - ar * bi) * inv_n};
        }
      }
      if constexpr (std::is_same_v<real_t, float>)
      {
        simd::complex_scale(std::span<const complex_t>{sx, bins}, real_t{1} / static_cast<real_t>(m_fft_len),
                            std::span<complex_t>{sx, bins});
      }
    }
    inverse(sx, t);

    // Lag k sits at k mod N: the non-negative lags from the front, the
    // negative ones from the back.
    const auto n = static_cast<std::ptrdiff_t>(m_fft_len);
    std::ptrdiff_t k = m_lo;
    if (k < 0)
    {
      const std::ptrdiff_t neg_end = std::min<std::ptrdiff_t>(m_hi, -1);
      const auto len = static_cast<std::size_t>(neg_end - k + 1);
      std::copy_n(t + (n + k), len, dst);
      dst += len;
      k = neg_end + 1;
    }
    if (k <= m_hi)
    {
      std::copy_n(t + k, static_cast<std::size_t>(m_hi - k + 1), dst);
    }
  }

  auto run_blocks(std::span<const S> x, std::span<const S> y, S* dst, bool use_ref) noexcept -> void
  {
    if (!use_ref)
    {
      reference_spectrum(y, m_spec_y.data());
    }
    const complex_t* h = use_ref ? m_spec_ref.data() : m_spec_y.data();
    S* t = m_time.data();
    complex_t* spec = m_spec.data();
    const std::size_t bins = m_spec.size();
    const auto sx = static_cast<std::ptrdiff_t>(m_nx);
    const auto sy = static_cast<std::ptrdiff_t>(m_ny);
    const std::size_t step = m_fft_len - m_ny + 1;

    // Full-convolution output i = k + ny - 1 needs x[i - ny + 1 .. i].
    std::ptrdiff_t i0 = m_lo + sy - 1;
    const std::ptrdiff_t i_end = m_hi + sy; // one past the last output
    while (i0 < i_end)
    {
      const auto cnt = static_cast<std::size_t>(std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(step), i_end - i0));
      const std::ptrdiff_t j0 = i0 - (sy - 1);
      const std::ptrdiff_t j1 = j0 + static_cast<std::ptrdiff_t>(m_fft_len);
      const std::ptrdiff_t a = std::max<std::ptrdiff_t>(j0, 0);
      const std::ptrdiff_t b = std::min(j1, sx);
      if (a == j0 && b == j1)
      {
        forward(x.data() + j0, spec);
      }
      else
      {
        std::fill(t, t + (a - j0), S{});
        if (b > a)
        {
          std::copy(x.data() + a, x.data() + b, t + (a - j0));
        }
        std::fill(t + std::max(b - j0, a - j0), t + m_fft_len, S{});
        forward(t, spec);
      }
      multiply(spec, h, bins);
      inverse(spec, t);
      std::copy_n(t + (m_ny - 1), cnt, dst);
      dst += cnt;
      i0 += static_cast<std::ptrdiff_t>(cnt);
    }
  }

  auto apply_scale(std::span<const S> x, std::span<const S> y, S* dst, xcorr_scale_e scale, bool use_ref) const noexcept
      -> void
  {
    const auto n_mid = static_cast<std::size_t>(m_hi - m_lo + 1);
    switch (scale)
    {
    case xcorr_scale_e::none:
      return;
    case xcorr_scale_e::biased:
    {
      const real_t g = real_t{1} / static_cast<real_t>(std::max(m_nx, m_ny));
      scale_all(dst, n_mid, g);
      return;
    }
    case xcorr_scale_e::unbiased:
    {
      const auto big = static_cast<std::ptrdiff_t>(std::max(m_nx, m_ny));
      for (std::ptrdiff_t k = m_lo; k <= m_hi; ++k)
      {
        const std::ptrdiff_t d = big - (k < 0 ? -k : k);
        *dst++ *= (d > 0 ? real_t{1} / static_cast<real_t>(d) : real_t{0});
      }
      return;
    }
    case xcorr_scale_e::coeff:
    {
      const double ex = detail::xcorr_energy(x);
      const double ey = use_ref ? m_ref_energy : detail::xcorr_energy(y);
      const double p = ex * ey;
      scale_all(dst, n_mid, p > 0.0 ? static_cast<real_t>(1.0 / std::sqrt(p)) : real_t{0});
      return;
    }
    case xcorr_scale_e::local:
    {
      scale_local(x.data(), y.data(), dst);
      return;
    }
    }
  }

  static auto scale_all(S* dst, std::size_t n, real_t g) noexcept -> void
  {
    if constexpr (std::is_same_v<S, std::complex<float>>)
    {
      simd::complex_scale(std::span<const S>{dst, n}, g, std::span<S>{dst, n});
    }
    else
    {
      for (std::size_t i = 0; i < n; ++i)
      {
        dst[i] *= g;
      }
    }
  }

  // Divide each lag by the root of the energies of x and y over the samples
  // that overlap at that lag, kept as running sums in double as the windows
  // move. The lags up to max(0, nx - ny) are swept upwards and the rest
  // downwards, so the windows only grow (or, in between, slide) and the short
  // windows at either end are summed exactly rather than left over from a
  // subtraction. A window with less than 1e-13 of its signal's energy counts
  // as silent and gives 0.
  //
  // On the FFT method each lag carries rounding of about eps * sqrt(Ex * Ey),
  // from the whole signals; dividing by the overlap's energies scales that by
  // sqrt(Ex * Ey / (wx * wy)), which is large only for lags with little
  // overlap or quiet windows (the far ends of a full correlation). Use the
  // direct method, or the valid lags, where those must be exact.
  auto scale_local(const S* x, const S* y, S* dst) const noexcept -> void
  {
    const auto sx = static_cast<std::ptrdiff_t>(m_nx);
    const auto sy = static_cast<std::ptrdiff_t>(m_ny);
    double tx = 0.0;
    double ty = 0.0;
    for (std::ptrdiff_t i = 0; i < sx; ++i)
    {
      tx += detail::xcorr_norm2(x[i]);
    }
    for (std::ptrdiff_t i = 0; i < sy; ++i)
    {
      ty += detail::xcorr_norm2(y[i]);
    }
    const double floor_x = 1e-13 * tx;
    const double floor_y = 1e-13 * ty;

    struct window_t
    {
      std::ptrdiff_t xa, xb, ya, yb;
      double ex = 0.0;
      double ey = 0.0;
    };
    // At lag k: x over [max(0, k), min(nx, k + ny)), y over [max(0, -k), min(ny, nx - k)).
    const auto bounds = [&](std::ptrdiff_t k, window_t& w) noexcept {
      w.xa = std::max<std::ptrdiff_t>(0, k);
      w.xb = std::min(sx, k + sy);
      w.ya = std::max<std::ptrdiff_t>(0, -k);
      w.yb = std::min(sy, sx - k);
    };
    const auto start = [&](std::ptrdiff_t k) noexcept -> window_t {
      window_t w{};
      bounds(k, w);
      for (std::ptrdiff_t i = w.xa; i < w.xb; ++i)
      {
        w.ex += detail::xcorr_norm2(x[i]);
      }
      for (std::ptrdiff_t i = w.ya; i < w.yb; ++i)
      {
        w.ey += detail::xcorr_norm2(y[i]);
      }
      return w;
    };
    // Move the sums to lag k: add what enters, then take away what leaves.
    // A short window is summed afresh: sliding leaves rounding of the order
    // of everything that passed through it, too much against a few samples.
    const auto move_to = [&](std::ptrdiff_t k, window_t& w) noexcept {
      window_t n{};
      bounds(k, n);
      if (n.xb - n.xa <= 16 || n.yb - n.ya <= 16)
      {
        w = start(k);
        return;
      }
      for (std::ptrdiff_t i = n.xa; i < std::min(w.xa, n.xb); ++i)
      {
        w.ex += detail::xcorr_norm2(x[i]);
      }
      for (std::ptrdiff_t i = std::max(w.xb, n.xa); i < n.xb; ++i)
      {
        w.ex += detail::xcorr_norm2(x[i]);
      }
      for (std::ptrdiff_t i = n.ya; i < std::min(w.ya, n.yb); ++i)
      {
        w.ey += detail::xcorr_norm2(y[i]);
      }
      for (std::ptrdiff_t i = std::max(w.yb, n.ya); i < n.yb; ++i)
      {
        w.ey += detail::xcorr_norm2(y[i]);
      }
      for (std::ptrdiff_t i = w.xa; i < std::min(n.xa, w.xb); ++i)
      {
        w.ex -= detail::xcorr_norm2(x[i]);
      }
      for (std::ptrdiff_t i = std::max(n.xb, w.xa); i < w.xb; ++i)
      {
        w.ex -= detail::xcorr_norm2(x[i]);
      }
      for (std::ptrdiff_t i = w.ya; i < std::min(n.ya, w.yb); ++i)
      {
        w.ey -= detail::xcorr_norm2(y[i]);
      }
      for (std::ptrdiff_t i = std::max(n.yb, w.ya); i < w.yb; ++i)
      {
        w.ey -= detail::xcorr_norm2(y[i]);
      }
      w.xa = n.xa;
      w.xb = n.xb;
      w.ya = n.ya;
      w.yb = n.yb;
    };
    const auto gain = [&](const window_t& w) noexcept -> real_t {
      const bool live = w.ex > floor_x && w.ey > floor_y && w.ex > 0.0 && w.ey > 0.0;
      return live ? static_cast<real_t>(1.0 / std::sqrt(w.ex * w.ey)) : real_t{0};
    };

    const std::ptrdiff_t pivot = std::clamp<std::ptrdiff_t>(std::max<std::ptrdiff_t>(0, sx - sy), m_lo - 1, m_hi);
    if (m_lo <= pivot)
    {
      window_t w = start(m_lo);
      for (std::ptrdiff_t k = m_lo;; ++k)
      {
        dst[k - m_lo] *= gain(w);
        if (k == pivot)
        {
          break;
        }
        move_to(k + 1, w);
      }
    }
    if (pivot < m_hi)
    {
      window_t w = start(m_hi);
      for (std::ptrdiff_t k = m_hi;; --k)
      {
        dst[k - m_lo] *= gain(w);
        if (k == pivot + 1)
        {
          break;
        }
        move_to(k - 1, w);
      }
    }
  }

  std::size_t m_nx = 0;
  std::size_t m_ny = 0;
  xcorr_lags_t m_lags{};
  std::ptrdiff_t m_lo = 0; // requested lags clipped to the ones with overlap
  std::ptrdiff_t m_hi = -1;
  strategy_e m_strategy = strategy_e::direct;
  std::size_t m_fft_len = 0;
  bool m_valid = false;
  bool m_has_ref = false;
  bool m_autocorr = false;
  bool m_autocorr_next = false;
  double m_ref_energy = 0.0;
  xcorr_cost_terms_t m_cost{};

  plan_t m_fwd;
  aligned_buffer_t<S> m_time;
  aligned_buffer_t<complex_t> m_spec;
  aligned_buffer_t<complex_t> m_spec_y;
  aligned_buffer_t<complex_t> m_spec_ref;
  aligned_buffer_t<S> m_ref; // a copy of the reference from set_reference()
};

// One-shot r[k] of x against y for a mode, into out (xcorr_lags(...).count
// samples). Plans and allocates on every call: keep an xcorr_plan_t to repeat.
template <sample_c S>
[[nodiscard]] auto xcorr(
    std::span<const S> x,
    std::span<const S> y,
    std::span<S> out,
    xcorr_mode_e mode = xcorr_mode_e::full,
    xcorr_scale_e scale = xcorr_scale_e::none) noexcept -> result_t<std::size_t>
{
  xcorr_plan_t<S> plan;
  if (const auto r = plan.configure(x.size(), y.size(), mode); !r)
  {
    return std::unexpected(r.error());
  }
  if (const auto r = plan.correlate(x, y, out, scale); !r)
  {
    return std::unexpected(r.error());
  }
  return plan.output_size();
}

// One-shot r[k] over a run of lags.
template <sample_c S>
[[nodiscard]] auto xcorr(
    std::span<const S> x,
    std::span<const S> y,
    std::span<S> out,
    xcorr_lags_t lags,
    xcorr_scale_e scale = xcorr_scale_e::none) noexcept -> result_t<std::size_t>
{
  xcorr_plan_t<S> plan;
  if (const auto r = plan.configure(x.size(), y.size(), lags); !r)
  {
    return std::unexpected(r.error());
  }
  if (const auto r = plan.correlate(x, y, out, scale); !r)
  {
    return std::unexpected(r.error());
  }
  return plan.output_size();
}

// One-shot autocorrelation of x over a run of lags; xcorr_lags(n, n, mode) or
// xcorr_lags_within(max_lag) give the usual ones, {0, m + 1} lags 0 ... m.
template <sample_c S>
[[nodiscard]] auto autocorr(
    std::span<const S> x,
    std::span<S> out,
    xcorr_lags_t lags,
    xcorr_scale_e scale = xcorr_scale_e::none) noexcept -> result_t<std::size_t>
{
  xcorr_plan_t<S> plan;
  if (const auto r = plan.configure_autocorr(x.size(), lags); !r)
  {
    return std::unexpected(r.error());
  }
  if (const auto r = plan.correlate(x, x, out, scale); !r)
  {
    return std::unexpected(r.error());
  }
  return plan.output_size();
}

template <sample_c S>
[[nodiscard]] auto autocorr(
    std::span<const S> x,
    std::span<S> out,
    xcorr_mode_e mode = xcorr_mode_e::full,
    xcorr_scale_e scale = xcorr_scale_e::none) noexcept -> result_t<std::size_t>
{
  return autocorr(x, out, xcorr_lags(x.size(), x.size(), mode), scale);
}

// Generalised cross-correlation with phase transform (GCC-PHAT) for the time
// difference of arrival between two recordings of one source. Each cross
// spectrum bin is divided by its magnitude, so every frequency weighs the same
// and reverberant or coloured sources still give one sharp peak. The lag of
// that peak is the delay of x relative to y, as for xcorr.
template <sample_c S = float>
class gcc_phat_t
{
public:
  using real_t = real_of_t<S>;
  using complex_t = std::complex<real_t>;
  static constexpr bool is_complex = complex_sample_c<S>;

  gcc_phat_t() noexcept = default;

  gcc_phat_t(std::size_t nx, std::size_t ny, std::size_t max_lag) noexcept
  {
    sig::detail::check_constructor_settings(configure(nx, ny, max_lag));
  }

  gcc_phat_t(gcc_phat_t&&) noexcept = default;
  auto operator=(gcc_phat_t&&) noexcept -> gcc_phat_t& = default;
  gcc_phat_t(const gcc_phat_t&) = delete;
  auto operator=(const gcc_phat_t&) -> gcc_phat_t& = delete;

  // Signals of nx and ny samples, searched over lags -max_lag ... max_lag.
  [[nodiscard]] auto configure(std::size_t nx, std::size_t ny, std::size_t max_lag) noexcept -> result_t<void>
  {
    m_valid = false;
    if (nx == 0 || ny == 0)
    {
      return std::unexpected(error_e::invalid_size);
    }
    m_nx = nx;
    m_ny = ny;
    m_lags = xcorr_lags_within(max_lag);
    const auto sx = static_cast<std::ptrdiff_t>(nx);
    const auto sy = static_cast<std::ptrdiff_t>(ny);
    const std::ptrdiff_t lo = std::max(m_lags.first, -(sy - 1));
    const std::ptrdiff_t hi = std::min(m_lags.last(), sx - 1);
    m_fft_len = detail::xcorr_even_fft_size(static_cast<std::size_t>(std::max(hi + sy, sx - lo)));
    if (const auto r = m_plan.configure(m_fft_len); !r)
    {
      return r;
    }
    const std::size_t bins = is_complex ? m_fft_len : m_fft_len / 2 + 1;
    if (!m_time.resize(m_fft_len) || !m_sx.resize(bins) || !m_sy.resize(bins) || !m_r.resize(m_lags.count))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto lags() const noexcept -> xcorr_lags_t
  {
    return m_lags;
  }

  [[nodiscard]] auto fft_size() const noexcept -> std::size_t
  {
    return m_fft_len;
  }

  // The weighted correlation over lags() into out, peak normalised to about 1
  // for a pure delay. Returns the peak.
  auto correlate(std::span<const S> x, std::span<const S> y, std::span<S> out) noexcept -> result_t<xcorr_peak_t<S>>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (x.size() != m_nx || y.size() != m_ny)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (out.size() < m_lags.count)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    const std::size_t bins = m_sx.size();
    transform(x, m_sx.data());
    transform(y, m_sy.data());
    const real_t inv_n = real_t{1} / static_cast<real_t>(m_fft_len);
    // A bin this far below the strongest is rounding, not signal: leave it out
    // rather than lift it to full weight.
    real_t peak2{0};
    for (std::size_t k = 0; k < bins; ++k)
    {
      // X conj(Y), spelled out: std::complex's operator* calls __muldc3.
      const real_t ar = m_sx[k].real();
      const real_t ai = m_sx[k].imag();
      const real_t br = m_sy[k].real();
      const real_t bi = m_sy[k].imag();
      const complex_t g{ar * br + ai * bi, ai * br - ar * bi};
      m_sx[k] = g;
      peak2 = std::max(peak2, g.real() * g.real() + g.imag() * g.imag());
    }
    const real_t floor2 = peak2 * (std::is_same_v<real_t, float> ? real_t{1e-12} : real_t{1e-24});
    for (std::size_t k = 0; k < bins; ++k)
    {
      const complex_t g = m_sx[k];
      const real_t m2 = g.real() * g.real() + g.imag() * g.imag();
      m_sx[k] = m2 > floor2 ? g * (inv_n / std::sqrt(m2)) : complex_t{};
    }
    (void)m_plan.inverse(std::span<const complex_t>{m_sx.data(), bins}, m_time.span(), fft_norm_e::none);

    const auto n = static_cast<std::ptrdiff_t>(m_fft_len);
    const auto sx = static_cast<std::ptrdiff_t>(m_nx);
    const auto sy = static_cast<std::ptrdiff_t>(m_ny);
    for (std::size_t i = 0; i < m_lags.count; ++i)
    {
      const std::ptrdiff_t k = m_lags.lag(i);
      out[i] = (k <= -sy || k >= sx) ? S{} : m_time[static_cast<std::size_t>((k % n + n) % n)];
    }
    return xcorr_peak(std::span<const S>{out.data(), m_lags.count}, m_lags.first);
  }

  // The delay of x relative to y, in samples, refined by interpolation.
  auto estimate(std::span<const S> x, std::span<const S> y) noexcept -> result_t<xcorr_peak_t<S>>
  {
    return correlate(x, y, m_r.span());
  }

private:
  auto transform(std::span<const S> v, complex_t* spec) noexcept -> void
  {
    const std::size_t bins = m_sx.size();
    std::copy(v.begin(), v.end(), m_time.data());
    std::fill(m_time.data() + v.size(), m_time.data() + m_fft_len, S{});
    (void)m_plan.forward(m_time.span(), std::span<complex_t>{spec, bins}, fft_norm_e::none);
  }

  using plan_t = std::conditional_t<is_complex, fft_plan_t<real_t>, rfft_plan_t<real_t>>;

  std::size_t m_nx = 0;
  std::size_t m_ny = 0;
  std::size_t m_fft_len = 0;
  xcorr_lags_t m_lags{};
  bool m_valid = false;
  plan_t m_plan;
  aligned_buffer_t<S> m_time;
  aligned_buffer_t<complex_t> m_sx;
  aligned_buffer_t<complex_t> m_sy;
  aligned_buffer_t<S> m_r;
};

// Streaming matched filter: output n is the correlation of the reference with
// the num_taps() input samples ending at n, sum_m in[n - L + 1 + m] * conj(ref[m]).
// A copy of the reference arriving at input sample s peaks at output
// s + latency(). Built on fast_convolver_t, so long references cost
// O(log L) per sample; for normalised preamble detection see frame_correlator_t.
template <sample_c S = std::complex<float>>
class matched_filter_t
{
public:
  matched_filter_t() noexcept = default;

  explicit matched_filter_t(std::span<const S> reference, std::size_t fft_len = 0) noexcept
  {
    sig::detail::check_constructor_settings(configure(reference, fft_len));
  }

  [[nodiscard]] auto configure(std::span<const S> reference, std::size_t fft_len = 0) noexcept -> result_t<void>
  {
    if (reference.empty())
    {
      return std::unexpected(error_e::invalid_size);
    }
    aligned_buffer_t<S> taps;
    if (!taps.resize(reference.size()))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    const std::size_t n = reference.size();
    for (std::size_t m = 0; m < n; ++m)
    {
      if constexpr (complex_sample_c<S>)
      {
        taps[m] = std::conj(reference[n - 1 - m]);
      }
      else
      {
        taps[m] = reference[n - 1 - m];
      }
    }
    return m_conv.configure(taps.span(), fft_len);
  }

  auto reset() noexcept -> void
  {
    m_conv.reset();
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_conv.valid();
  }

  [[nodiscard]] auto num_taps() const noexcept -> std::size_t
  {
    return m_conv.num_taps();
  }

  // Samples from the start of a matching segment to its peak: num_taps() - 1.
  [[nodiscard]] auto latency() const noexcept -> std::size_t
  {
    return m_conv.num_taps() == 0 ? 0 : m_conv.num_taps() - 1;
  }

  auto process(std::span<const S> in, std::span<S> out) noexcept -> std::size_t
  {
    return m_conv.process(in, out);
  }

private:
  fast_convolver_t<S> m_conv;
};

#endif // SIG_HOSTED

} // namespace sig
