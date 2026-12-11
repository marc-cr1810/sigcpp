// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <complex>
#include <cstddef>
#include <span>

#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/sample_pos.hpp"
#include "sig/core/types.hpp"
#include "sig/filter/resampler.hpp"
#include "sig/sync/pll.hpp"

namespace sig
{

namespace detail
{

// Where a timing loop's recent symbols were taken, for input_position().
//
// A symbol sync is the one stage whose spacing changes every output -- the
// loop nudges its step on each symbol -- so neither a closed form nor a few
// anchors can say where an earlier symbol sat. It keeps the exact instants of
// its last N symbols instead. Within those, a position is exact (and a
// fractional one is interpolated between the two symbols around it); past
// either end it is extrapolated at the loop's current samples per symbol.
template <std::size_t N>
struct symbol_positions_t
{
  std::array<sample_pos_t, N> ring{};
  int64_t produced = 0;

  constexpr auto reset() noexcept -> void
  {
    produced = 0;
  }

  constexpr auto record(sample_pos_t p) noexcept -> void
  {
    ring[static_cast<std::size_t>(produced) % N] = p;
    ++produced;
  }

  [[nodiscard]] constexpr auto at(int64_t k) const noexcept -> sample_pos_t
  {
    return ring[static_cast<std::size_t>(k) % N];
  }

  [[nodiscard]] constexpr auto input_position(sample_pos_t out, double sps) const noexcept -> sample_pos_t
  {
    if (produced == 0)
    {
      return extrapolate_position(sample_pos_t{}, 0, out, sps);
    }
    const int64_t newest = produced - 1;
    const int64_t oldest = produced > static_cast<int64_t>(N) ? produced - static_cast<int64_t>(N) : 0;
    if (out.index >= newest)
    {
      return extrapolate_position(at(newest), newest, out, sps);
    }
    if (out.index < oldest)
    {
      return extrapolate_position(at(oldest), oldest, out, sps);
    }
    const sample_pos_t a = at(out.index);
    if (out.frac == 0.0)
    {
      return a;
    }
    return a + out.frac * (at(out.index + 1) - a);
  }
};

} // namespace detail

// Carrier-phase-independent Gardner Symbol Timing Synchronizer.
//
// Combines a 4-tap Cubic Lagrange Farrow fractional interpolator with a 2nd-order
// PI timing NCO running at two strobes per symbol (mid-symbol transition strobe +
// optimal decision strobe):
//   e_k = Re{ conj(y_k - y_{k-1}) * y_{k - 1/2} }
// Because `e_k` is invariant to a constant complex rotation exp(j*theta), Gardner
// acquires symbol clock timing cleanly *before* downstream Costas carrier lock.
// Supports any nominal `samples_per_symbol >= 2.0`. Freestanding, zero heap.
template <real_sample_c T = float>
class symbol_sync_gardner_t
{
public:
  using complex_t = std::complex<T>;

  constexpr symbol_sync_gardner_t() noexcept
  {
    sig::detail::check_constructor_settings(configure(4.0, 0.01));
  }

  explicit constexpr symbol_sync_gardner_t(
      double samples_per_symbol,
      double loop_bw = 0.01,
      double damping = INV_SQRT2<double>,
      double max_rate_deviation_ratio = 0.05) noexcept
  {
    sig::detail::check_constructor_settings(configure(samples_per_symbol, loop_bw, damping, max_rate_deviation_ratio));
  }

  // `samples_per_symbol` is at least 2; `loop_bw` and `damping` as for
  // pll_t; `max_rate_deviation_ratio`, the clock offset the loop may track, in
  // (0, 0.25]. Anything else is rejected and leaves the loop invalid.
  [[nodiscard]] constexpr auto configure(
      double samples_per_symbol,
      double loop_bw = 0.01,
      double damping = INV_SQRT2<double>,
      double max_rate_deviation_ratio = 0.05) noexcept -> result_t<void>
  {
    m_valid = false;
    if (!(samples_per_symbol >= 2.0) || !detail::loop_args_valid(loop_bw, damping) ||
        !(max_rate_deviation_ratio > 0.0 && max_rate_deviation_ratio <= 0.25))
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const double sps = samples_per_symbol;
    // Half-symbol NCO step: 2.0 half-symbols per symbol / sps samples per symbol.
    m_nom_step = 2.0 / sps;
    const double dev = max_rate_deviation_ratio * m_nom_step;
    m_min_step = m_nom_step - dev;
    m_max_step = m_nom_step + dev;

    const auto g = detail::compute_pi_gains(loop_bw, damping);
    m_alpha = g.alpha;
    m_beta = g.beta;
    m_valid = true;
    reset();
    return {};
  }

  [[nodiscard]] constexpr auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  constexpr auto reset() noexcept -> void
  {
    m_farrow.reset();
    m_phase = 0.0;
    m_step = m_nom_step;
    m_prev_sym = {T{0}, T{0}};
    m_mid_sample = {T{0}, T{0}};
    m_is_decision_strobe = false;
    m_consumed = 0;
    m_positions.reset();
  }

  // Instantaneous estimated samples/symbol (reflects tracked TX/RX sample-clock offset).
  [[nodiscard]] constexpr auto estimated_sps() const noexcept -> double
  {
    return 2.0 / m_step;
  }

  // Positions, counted from reset(). Each symbol is the cubic Farrow
  // interpolated at (newest - 2) + mu, so that is the input instant it
  // represents -- exactly, for the last SYMBOL_HISTORY symbols; see
  // detail::symbol_positions_t. group_delay() is 2: the most input samples that
  // can arrive after a symbol's instant before the symbol is produced.
  static constexpr std::size_t SYMBOL_HISTORY = 32;

  [[nodiscard]] static constexpr auto group_delay() noexcept -> double
  {
    return 2.0;
  }

  [[nodiscard]] constexpr auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    return m_positions.input_position(out, 2.0 / m_step);
  }


  // Process oversampled baseband IQ `in` and emit 1-sample/symbol synchronized symbols into `symbols_out`.
  constexpr auto process(
      std::span<const complex_t> in,
      std::span<complex_t> symbols_out) noexcept -> io_count_t
  {
    if (!m_valid)
    {
      return {};
    }
    std::size_t in_idx = 0;
    std::size_t out_idx = 0;

    while (in_idx < in.size() && out_idx < symbols_out.size())
    {
      m_farrow.push(in[in_idx++]);

      double p_start = m_phase;
      double p_end = p_start + m_step;

      while (p_end >= 1.0 && out_idx < symbols_out.size())
      {
        const double mu = std::clamp((1.0 - p_start) / m_step, 0.0, 1.0);
        const complex_t interp = m_farrow.interpolate(static_cast<T>(mu));

        p_start -= 1.0;
        p_end -= 1.0;

        if (!m_is_decision_strobe)
        {
          m_mid_sample = interp;
          m_is_decision_strobe = true;
        }
        else
        {
          symbols_out[out_idx++] = interp;
          m_is_decision_strobe = false;
          m_positions.record(sample_pos_t::make(m_consumed + static_cast<int64_t>(in_idx) - 3, mu));

          // Gardner TED: e > 0 when sampling late -> advance NCO phase & step so next strobe occurs earlier.
          const complex_t diff = interp - m_prev_sym;
          double err = static_cast<double>(diff.real() * m_mid_sample.real() + diff.imag() * m_mid_sample.imag());
          err = std::clamp(err, -2.0, 2.0);
          m_prev_sym = interp;

          m_step = std::clamp(m_step + m_beta * err, m_min_step, m_max_step);
          p_start += m_alpha * err;
          p_end += m_alpha * err;
        }
      }

      m_phase = std::max(0.0, p_end);
    }

    m_consumed += static_cast<int64_t>(in_idx);
    return {in_idx, out_idx};
  }

private:
  farrow_cubic_t<complex_t> m_farrow;
  double m_nom_step = 0.5;
  double m_min_step = 0.475;
  double m_max_step = 0.525;
  double m_alpha = 0.02;
  double m_beta = 0.0002;
  double m_phase = 0.0;
  double m_step = 0.5;
  complex_t m_prev_sym{};
  complex_t m_mid_sample{};
  bool m_is_decision_strobe = false;
  int64_t m_consumed = 0;
  detail::symbol_positions_t<SYMBOL_HISTORY> m_positions{};
  bool m_valid = false;
};

// Decision-directed Mueller & Müller Symbol Timing Synchronizer (supports sps >= 2.0,
// operates on 1 strobe per symbol: e_k = Re{ conj(d_{k-1}) * y_k - conj(d_k) * y_{k-1} }).
// Requires carrier frequency offset to be small/locked so QPSK/BPSK decisions `d_k` are valid.
template <real_sample_c T = float>
class symbol_sync_mm_t
{
public:
  using complex_t = std::complex<T>;

  constexpr symbol_sync_mm_t() noexcept
  {
    sig::detail::check_constructor_settings(configure(2.0, 0.01));
  }

  explicit constexpr symbol_sync_mm_t(
      double samples_per_symbol,
      double loop_bw = 0.01,
      double damping = INV_SQRT2<double>,
      double max_rate_deviation_ratio = 0.05) noexcept
  {
    sig::detail::check_constructor_settings(configure(samples_per_symbol, loop_bw, damping, max_rate_deviation_ratio));
  }

  // `samples_per_symbol` is at least 1.5; `loop_bw` and `damping` as for
  // pll_t; `max_rate_deviation_ratio`, the clock offset the loop may track, in
  // (0, 0.25]. Anything else is rejected and leaves the loop invalid.
  [[nodiscard]] constexpr auto configure(
      double samples_per_symbol,
      double loop_bw = 0.01,
      double damping = INV_SQRT2<double>,
      double max_rate_deviation_ratio = 0.05) noexcept -> result_t<void>
  {
    m_valid = false;
    if (!(samples_per_symbol >= 1.5) || !detail::loop_args_valid(loop_bw, damping) ||
        !(max_rate_deviation_ratio > 0.0 && max_rate_deviation_ratio <= 0.25))
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const double sps = samples_per_symbol;
    m_nom_step = 1.0 / sps;
    const double dev = max_rate_deviation_ratio * m_nom_step;
    m_min_step = m_nom_step - dev;
    m_max_step = m_nom_step + dev;

    const auto g = detail::compute_pi_gains(loop_bw, damping);
    m_alpha = g.alpha;
    m_beta = g.beta;
    m_valid = true;
    reset();
    return {};
  }

  [[nodiscard]] constexpr auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  constexpr auto reset() noexcept -> void
  {
    m_farrow.reset();
    m_phase = 0.0;
    m_step = m_nom_step;
    m_prev_sym = {T{0}, T{0}};
    m_prev_dec = {T{0}, T{0}};
    m_consumed = 0;
    m_positions.reset();
  }

  [[nodiscard]] constexpr auto estimated_sps() const noexcept -> double
  {
    return 1.0 / m_step;
  }

  // Positions, counted from reset(). Each symbol is the cubic Farrow
  // interpolated at (newest - 2) + mu, so that is the input instant it
  // represents -- exactly, for the last SYMBOL_HISTORY symbols; see
  // detail::symbol_positions_t. group_delay() is 2: the most input samples that
  // can arrive after a symbol's instant before the symbol is produced.
  static constexpr std::size_t SYMBOL_HISTORY = 32;

  [[nodiscard]] static constexpr auto group_delay() noexcept -> double
  {
    return 2.0;
  }

  [[nodiscard]] constexpr auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    return m_positions.input_position(out, 1.0 / m_step);
  }


  constexpr auto process(
      std::span<const complex_t> in,
      std::span<complex_t> symbols_out) noexcept -> io_count_t
  {
    if (!m_valid)
    {
      return {};
    }
    std::size_t in_idx = 0;
    std::size_t out_idx = 0;

    while (in_idx < in.size() && out_idx < symbols_out.size())
    {
      m_farrow.push(in[in_idx++]);

      double p_start = m_phase;
      double p_end = p_start + m_step;

      while (p_end >= 1.0 && out_idx < symbols_out.size())
      {
        const double mu = std::clamp((1.0 - p_start) / m_step, 0.0, 1.0);
        const complex_t y = m_farrow.interpolate(static_cast<T>(mu));
        symbols_out[out_idx++] = y;
        m_positions.record(sample_pos_t::make(m_consumed + static_cast<int64_t>(in_idx) - 3, mu));

        p_start -= 1.0;
        p_end -= 1.0;

        // Hard QPSK/BPSK quadrant decision: if |Im| is negligible, BPSK +/-1; otherwise QPSK corner.
        const complex_t dec = (cx::abs(y.imag()) < T{0.15} * cx::abs(y.real()))
                                  ? complex_t{y.real() >= T{0} ? T{1} : T{-1}, T{0}}
                                  : complex_t{y.real() >= T{0} ? INV_SQRT2<T> : -INV_SQRT2<T>,
                                              y.imag() >= T{0} ? INV_SQRT2<T> : -INV_SQRT2<T>};

        // M&M TED: Re{ conj(d_k) * y_{k-1} - conj(d_{k-1}) * y_k } > 0 when sampling late!
        // Verify on rising BPSK (-1 -> +1) sampled late (tau > 0 -> y_{k-1} > -1 + pulse_tail, y_k = +1 - pulse_tail?
        // Wait: for symmetric pulse g(t) peaking at 0 with g(-T + tau) > 0 and g(T + tau) < g(T):
        // y_{k-1} = -g(tau) + g(-T + tau), y_k = -g(T + tau) + g(tau):
        // d_k * y_{k-1} - d_{k-1} * y_k = (+1)*(-g(tau) + g(-T+tau)) - (-1)*(-g(T+tau) + g(tau)) = g(-T+tau) - g(T+tau) > 0 when tau > 0!
        const T term1 = dec.real() * m_prev_sym.real() + dec.imag() * m_prev_sym.imag();
        const T term2 = m_prev_dec.real() * y.real() + m_prev_dec.imag() * y.imag();
        const double err = std::clamp(static_cast<double>(term1 - term2), -2.0, 2.0);

        m_prev_sym = y;
        m_prev_dec = dec;

        m_step = std::clamp(m_step + m_beta * err, m_min_step, m_max_step);
        p_start += m_alpha * err;
        p_end += m_alpha * err;
      }

      m_phase = std::max(0.0, p_end);
    }

    m_consumed += static_cast<int64_t>(in_idx);
    return {in_idx, out_idx};
  }

private:
  farrow_cubic_t<complex_t> m_farrow;
  double m_nom_step = 0.5;
  double m_min_step = 0.475;
  double m_max_step = 0.525;
  double m_alpha = 0.02;
  double m_beta = 0.0002;
  double m_phase = 0.0;
  double m_step = 0.5;
  complex_t m_prev_sym{};
  complex_t m_prev_dec{};
  int64_t m_consumed = 0;
  detail::symbol_positions_t<SYMBOL_HISTORY> m_positions{};
  bool m_valid = false;
};

} // namespace sig
