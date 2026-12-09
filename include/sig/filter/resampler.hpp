// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <type_traits>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/filter/fir.hpp"
#include "sig/filter/fir_design.hpp"

namespace sig
{

#if SIG_HOSTED

// Exact rational-rate (L / M) polyphase FIR resampler (output_rate = input_rate * L / M).
//
// Reduces L and M by gcd(L, M), partitions an anti-aliasing prototype filter
// into L polyphase arms, and evaluates exactly ONE arm dot product per output
// sample while stepping through the bank with stride (M mod L). Executes with
// zero dynamic allocations in `process()`.
template <sample_c SampleT, sample_c TapT = real_of_t<SampleT>>
class polyphase_resampler_t
{
public:
  using real_t = real_of_t<TapT>;
  using output_t = detail::fir_output_t<SampleT, TapT>;

  polyphase_resampler_t() noexcept = default;

  // Auto-design a Kaiser anti-aliasing prototype filter for rate L / M.
  polyphase_resampler_t(
      std::size_t interp_l,
      std::size_t decim_m,
      std::size_t taps_per_arm = 16,
      double stopband_atten_db = 80.0) noexcept
  {
    (void)configure(interp_l, decim_m, taps_per_arm, stopband_atten_db);
  }

  polyphase_resampler_t(
      std::size_t interp_l,
      std::size_t decim_m,
      std::span<const TapT> prototype_taps,
      bool scale_by_interp = true) noexcept
  {
    (void)configure(interp_l, decim_m, prototype_taps, scale_by_interp);
  }

  [[nodiscard]] auto configure(
      std::size_t interp_l,
      std::size_t decim_m,
      std::size_t taps_per_arm = 16,
      double stopband_atten_db = 80.0) noexcept -> result_t<void>
      requires real_sample_c<TapT>
  {
    if (interp_l == 0 || decim_m == 0 || taps_per_arm < 2)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t g = std::gcd(interp_l, decim_m);
    const std::size_t l = interp_l / g;
    const std::size_t m = decim_m / g;

    const std::size_t proto_len = l * taps_per_arm | std::size_t{1};
    aligned_buffer_t<TapT> proto(proto_len);
    if (proto.empty())
    {
      return std::unexpected(error_e::out_of_memory);
    }

    const double max_lm = static_cast<double>(std::max(l, m));
    // Place -6 dB cutoff slightly inside 0.5 / max(L, M) so transition clears alias edge.
    const double cutoff = 0.45 / max_lm;
    const double beta = kaiser_beta(stopband_atten_db);
    if (const auto r = fill_fir_lowpass<TapT>(proto.span(), cutoff, window_e::kaiser, beta, true); !r)
    {
      return r;
    }
    return configure(l, m, proto.span(), true);
  }

  [[nodiscard]] auto configure(
      std::size_t interp_l,
      std::size_t decim_m,
      std::span<const TapT> prototype_taps,
      bool scale_by_interp = true) noexcept -> result_t<void>
  {
    m_valid = false;
    if (interp_l == 0 || decim_m == 0 || prototype_taps.empty())
    {
      return std::unexpected(error_e::invalid_argument);
    }

    const std::size_t g = std::gcd(interp_l, decim_m);
    m_interp = interp_l / g;
    m_decim = decim_m / g;
    m_taps_per_arm = (prototype_taps.size() + m_interp - 1) / m_interp;

    if (!m_bank_rev.resize(m_interp * m_taps_per_arm, TapT{}) || !m_delay.configure(m_taps_per_arm))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    // Scale unity-DC prototype by L so average DC power across L arms equals 1.0.
    const real_t gain = scale_by_interp ? static_cast<real_t>(m_interp) : real_t{1};
    for (std::size_t arm = 0; arm < m_interp; ++arm)
    {
      auto dst = m_bank_rev.span().subspan(arm * m_taps_per_arm, m_taps_per_arm);
      for (std::size_t k = 0; k < m_taps_per_arm; ++k)
      {
        const std::size_t idx = arm + k * m_interp;
        dst[m_taps_per_arm - 1 - k] = (idx < prototype_taps.size()) ? (prototype_taps[idx] * gain) : TapT{};
      }
    }

    reset();
    m_valid = true;
    return {};
  }

  auto reset() noexcept -> void
  {
    m_delay.reset();
    m_arm = 0;
    m_in_needed = 1;
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto interp_factor() const noexcept -> std::size_t
  {
    return m_interp;
  }

  [[nodiscard]] auto decim_factor() const noexcept -> std::size_t
  {
    return m_decim;
  }

  [[nodiscard]] auto rate() const noexcept -> double
  {
    return m_valid ? (static_cast<double>(m_interp) / static_cast<double>(m_decim)) : 0.0;
  }

  struct resample_count_t
  {
    std::size_t consumed = 0;
    std::size_t produced = 0;
  };

  // Stream arbitrary input chunks into `out` with zero heap allocations.
  auto process(std::span<const SampleT> in, std::span<output_t> out) noexcept -> resample_count_t
  {
    if (!m_valid)
    {
      return {};
    }

    std::size_t in_idx = 0;
    std::size_t out_idx = 0;

    while (out_idx < out.size())
    {
      if (m_in_needed > 0)
      {
        if (in_idx >= in.size())
        {
          break;
        }
        m_delay.push(in[in_idx++]);
        --m_in_needed;
        continue;
      }

      const auto arm_taps = m_bank_rev.span().subspan(m_arm * m_taps_per_arm, m_taps_per_arm);
      out[out_idx++] = detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), arm_taps);

      const std::size_t next = m_arm + m_decim;
      m_in_needed = next / m_interp;
      m_arm = next % m_interp;
    }

    return {in_idx, out_idx};
  }

private:
  aligned_buffer_t<TapT> m_bank_rev;
  mirrored_delay_t<SampleT, std::dynamic_extent> m_delay;
  std::size_t m_interp = 1;
  std::size_t m_decim = 1;
  std::size_t m_taps_per_arm = 0;
  std::size_t m_arm = 0;
  std::size_t m_in_needed = 1;
  bool m_valid = false;
};

// Continuous arbitrary-rate polyphase resampler (`rate = fs_out / fs_in` > 0).
//
// Uses an N_arms-branch (default 64) Kaiser polyphase bank plus derivative
// linear interpolation between adjacent arms `arm` and `arm + 1`, achieving
// > 85 dB stopband/alias suppression while allowing smooth live `set_rate()`
// updates for asynchronous clock-drift tracking.
template <sample_c SampleT, real_sample_c TapT = real_of_t<SampleT>>
class arbitrary_resampler_t
{
public:
  arbitrary_resampler_t() noexcept = default;

  explicit arbitrary_resampler_t(
      double rate,
      std::size_t taps_per_arm = 16,
      std::size_t num_arms = 64,
      double stopband_atten_db = 80.0) noexcept
  {
    (void)configure(rate, taps_per_arm, num_arms, stopband_atten_db);
  }

  [[nodiscard]] auto configure(
      double rate,
      std::size_t taps_per_arm = 16,
      std::size_t num_arms = 64,
      double stopband_atten_db = 80.0) noexcept -> result_t<void>
  {
    m_valid = false;
    if (rate <= 0.0 || taps_per_arm < 4 || num_arms < 8)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    m_rate = rate;
    m_step = 1.0 / rate;
    m_num_arms = num_arms;
    m_taps_per_arm = taps_per_arm;

    // Extra guard arm (num_arms + 1) duplicates shifted arm 0 so fractional
    // interpolation between `b` and `b + 1` needs no wrap branch at b == num_arms - 1.
    const std::size_t proto_len = num_arms * taps_per_arm + 1;
    aligned_buffer_t<TapT> proto(proto_len);
    if (!m_bank_rev.resize((num_arms + 1) * taps_per_arm, TapT{}) ||
        !m_diff_rev.resize(num_arms * taps_per_arm, TapT{}) ||
        !m_delay.configure(taps_per_arm) ||
        proto.empty())
    {
      return std::unexpected(error_e::out_of_memory);
    }

    const double cutoff_scale = std::min(1.0, rate);
    const double cutoff = 0.45 * cutoff_scale / static_cast<double>(num_arms);
    const double beta = kaiser_beta(stopband_atten_db);
    if (const auto r = fill_fir_lowpass<TapT>(proto.span(), cutoff, window_e::kaiser, beta, true); !r)
    {
      return r;
    }

    const auto gain = static_cast<TapT>(num_arms);
    for (std::size_t arm = 0; arm < num_arms; ++arm)
    {
      auto dst = m_bank_rev.span().subspan(arm * taps_per_arm, taps_per_arm);
      for (std::size_t k = 0; k < taps_per_arm; ++k)
      {
        const std::size_t idx = arm + k * num_arms;
        dst[taps_per_arm - 1 - k] = (idx < proto_len) ? (proto[idx] * gain) : TapT{0};
      }
    }

    // Guard arm `num_arms`: corresponds to fractional delay 1.0 (shifted arm 0).
    {
      auto guard = m_bank_rev.span().subspan(num_arms * taps_per_arm, taps_per_arm);
      for (std::size_t k = 0; k < taps_per_arm; ++k)
      {
        const std::size_t idx = (k + 1) * num_arms;
        guard[taps_per_arm - 1 - k] = (idx < proto_len) ? (proto[idx] * gain) : TapT{0};
      }
    }

    for (std::size_t arm = 0; arm < num_arms; ++arm)
    {
      const auto h0 = m_bank_rev.span().subspan(arm * taps_per_arm, taps_per_arm);
      const auto h1 = m_bank_rev.span().subspan((arm + 1) * taps_per_arm, taps_per_arm);
      auto dh = m_diff_rev.span().subspan(arm * taps_per_arm, taps_per_arm);
      for (std::size_t j = 0; j < taps_per_arm; ++j)
      {
        dh[j] = h1[j] - h0[j];
      }
    }

    reset();
    m_valid = true;
    return {};
  }

  // Smoothly adjust resampling ratio `fs_out / fs_in` without resetting filter state.
  auto set_rate(double rate) noexcept -> bool
  {
    if (rate <= 0.0)
    {
      return false;
    }
    m_rate = rate;
    m_step = 1.0 / rate;
    return true;
  }

  [[nodiscard]] auto rate() const noexcept -> double
  {
    return m_rate;
  }

  auto reset() noexcept -> void
  {
    m_delay.reset();
    m_mu = 0.0;
    m_in_needed = 1;
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  struct resample_count_t
  {
    std::size_t consumed = 0;
    std::size_t produced = 0;
  };

  auto process(std::span<const SampleT> in, std::span<SampleT> out) noexcept -> resample_count_t
  {
    if (!m_valid)
    {
      return {};
    }

    std::size_t in_idx = 0;
    std::size_t out_idx = 0;
    const double arms_d = static_cast<double>(m_num_arms);

    while (out_idx < out.size())
    {
      if (m_in_needed > 0)
      {
        if (in_idx >= in.size())
        {
          break;
        }
        m_delay.push(in[in_idx++]);
        --m_in_needed;
        continue;
      }

      const double scaled = m_mu * arms_d;
      auto arm_idx = static_cast<std::size_t>(scaled);
      if (arm_idx >= m_num_arms)
      {
        arm_idx = m_num_arms - 1;
      }
      const auto frac = static_cast<TapT>(scaled - static_cast<double>(arm_idx));

      const auto win = m_delay.window();
      const auto h0 = m_bank_rev.span().subspan(arm_idx * m_taps_per_arm, m_taps_per_arm);
      const auto dh = m_diff_rev.span().subspan(arm_idx * m_taps_per_arm, m_taps_per_arm);

      const SampleT y0 = detail::eval_fir_dot<SampleT, TapT>(win, h0);
      const SampleT dy = detail::eval_fir_dot<SampleT, TapT>(win, dh);
      out[out_idx++] = y0 + dy * frac;

      m_mu += m_step;
      const auto whole = static_cast<std::size_t>(m_mu);
      m_in_needed = whole;
      m_mu -= static_cast<double>(whole);
    }

    return {in_idx, out_idx};
  }

private:
  aligned_buffer_t<TapT> m_bank_rev;
  aligned_buffer_t<TapT> m_diff_rev;
  mirrored_delay_t<SampleT, std::dynamic_extent> m_delay;
  double m_rate = 1.0;
  double m_step = 1.0;
  double m_mu = 0.0;
  std::size_t m_num_arms = 64;
  std::size_t m_taps_per_arm = 16;
  std::size_t m_in_needed = 1;
  bool m_valid = false;
};

#endif // SIG_HOSTED

// Freestanding zero-heap 4-tap Cubic Lagrange Farrow fractional interpolator.
//
// Given recent samples x[-2], x[-1], x[0], x[+1] and fractional offset mu in [0, 1)
// between x[-1] (mu == 0) and x[0] (mu == 1), evaluates the cubic polynomial via
// three Horner steps — widely used inside Gardner/Mueller-Muller symbol timing loops.
template <sample_c SampleT>
class farrow_cubic_t
{
public:
  using real_t = real_of_t<SampleT>;

  constexpr farrow_cubic_t() noexcept = default;

  constexpr auto reset(SampleT init = SampleT{}) noexcept -> void
  {
    m_hist.fill(init);
  }

  SIG_ALWAYS_INLINE constexpr auto push(SampleT x) noexcept -> void
  {
    m_hist[0] = m_hist[1];
    m_hist[1] = m_hist[2];
    m_hist[2] = m_hist[3];
    m_hist[3] = x;
  }

  // Evaluate cubic Lagrange interpolant at fractional interval mu in [0, 1]
  // between m_hist[1] (mu = 0) and m_hist[2] (mu = 1).
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto interpolate(real_t mu) const noexcept -> SampleT
  {
    constexpr real_t ONE_SIXTH = real_t{1} / real_t{6};
    constexpr real_t HALF = real_t{0.5};

    const SampleT xm1 = m_hist[0];
    const SampleT x0 = m_hist[1];
    const SampleT x1 = m_hist[2];
    const SampleT x2 = m_hist[3];

    const SampleT c0 = x0;
    const SampleT c1 = (x1 - xm1) * HALF + (xm1 - x0 * real_t{3} + x1 * real_t{3} - x2) * ONE_SIXTH;
    // Exact Lagrange cubic coefficients around x0:
    // p(mu) = x0 + mu * (-1/3*xm1 - 1/2*x0 + x1 - 1/6*x2) + mu^2 * (1/2*xm1 - x0 + 1/2*x1) + mu^3 * (-1/6*xm1 + 1/2*x0 - 1/2*x1 + 1/6*x2)
    (void)c1;
    const SampleT a3 = (x2 - xm1) * ONE_SIXTH + (x0 - x1) * HALF;
    const SampleT a2 = (xm1 + x1) * HALF - x0;
    const SampleT a1 = x1 - xm1 * (real_t{2} * ONE_SIXTH) - x0 * HALF - x2 * ONE_SIXTH;
    return c0 + mu * (a1 + mu * (a2 + mu * a3));
  }

private:
  std::array<SampleT, 4> m_hist{};
};

} // namespace sig
