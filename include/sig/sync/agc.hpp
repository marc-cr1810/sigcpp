// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>

#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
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
      real_t target_level,
      real_t bandwidth = real_t{0.01},
      real_t max_gain_linear = real_t{10000}) noexcept
  {
    sig::detail::check_constructor_settings(configure(target_level, bandwidth, bandwidth, max_gain_linear));
  }

  // `target_level` is the output RMS to hold, above 0; the attack and decay
  // bandwidths are per-sample loop gains in (0, 0.5]; `max_gain_linear` is at
  // least 1. Anything else is rejected and leaves the AGC invalid. Resets it.
  [[nodiscard]] constexpr auto configure(
      real_t target_level,
      real_t attack_bw,
      real_t decay_bw,
      real_t max_gain_linear = real_t{10000}) noexcept -> result_t<void>
  {
    m_valid = false;
    const auto bw_ok = [](real_t bw) { return bw > real_t{0} && bw <= real_t{0.5}; };
    if (!(target_level > real_t{0}) || !bw_ok(attack_bw) || !bw_ok(decay_bw) || !(max_gain_linear >= real_t{1}))
    {
      return std::unexpected(error_e::invalid_argument);
    }
    m_target_log2 = fast_log2(static_cast<float>(target_level));
    m_attack_bw = attack_bw;
    m_decay_bw = decay_bw;
    m_max_log2_gain = fast_log2(static_cast<float>(max_gain_linear));
    m_min_log2_gain = -m_max_log2_gain;
    m_valid = true;
    reset();
    return {};
  }

  constexpr auto reset(real_t initial_gain = real_t{1}) noexcept -> void
  {
    m_log2_gain = std::clamp(
        static_cast<real_t>(fast_log2(static_cast<float>(std::max(initial_gain, real_t{1e-6})))),
        m_min_log2_gain,
        m_max_log2_gain);
    m_gain = cx::exp2(m_log2_gain);
    m_avg_err = real_t{1};
    m_block_acc = real_t{0};
    m_block_fill = 0;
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
      m_gain = cx::exp2(m_log2_gain);
      m_avg_err = (real_t{1} - bw) * m_avg_err + bw * cx::abs(err);
    }
    return y;
  }

  // How many samples share one gain update in `process()`. 1 keeps the
  // per-sample loop exactly as it was.
  //
  // A gain loop runs far slower than the sample rate -- at bandwidth 0.01 its
  // time constant is about 100 samples -- so updating every sample buys nothing
  // and costs a log2, an exp2 and a clamp per sample. Spreading one update over
  // a block leaves `process()` a tight multiply-and-accumulate over the block,
  // with the loop bandwidth scaled so the response is the same.
  //
  // This is opt-in rather than the default because it is a different control
  // loop, not just a faster one: it measures the block's mean power instead of
  // each sample's magnitude, so converged gains agree but the sample-by-sample
  // trajectory does not.
  constexpr auto set_gain_interval(std::size_t samples) noexcept -> void
  {
    m_gain_interval = samples == 0 ? 1 : samples;
    // A partial block under the old interval is dropped, not stretched.
    m_block_acc = real_t{0};
    m_block_fill = 0;
  }

  [[nodiscard]] constexpr auto gain_interval() const noexcept -> std::size_t
  {
    return m_gain_interval;
  }

  [[nodiscard]] constexpr auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  constexpr auto process(std::span<const SampleT> in, std::span<SampleT> out) noexcept -> std::size_t
  {
    if (!m_valid)
    {
      return 0;
    }
    const std::size_t n = std::min(in.size(), out.size());
    if (m_gain_interval <= 1)
    {
      for (std::size_t k = 0; k < n; ++k)
      {
        out[k] = step(in[k]);
      }
      return n;
    }

    // A gain block can span calls: its partial power sum is carried, and the
    // gain changes only when a whole interval is in. So the output does not
    // depend on where the calls split, as for every streaming block.
    std::size_t k = 0;
    while (k < n)
    {
      const std::size_t blk = std::min(m_gain_interval - m_block_fill, n - k);
      // One gain for the whole block, so this loop is a scale and a reduction.
      const real_t g = m_gain;
      real_t acc = m_block_acc;
      for (std::size_t i = 0; i < blk; ++i)
      {
        const SampleT y = in[k + i] * g;
        out[k + i] = y;
        if constexpr (complex_sample_c<SampleT>)
        {
          acc += y.real() * y.real() + y.imag() * y.imag();
        }
        else
        {
          acc += y * y;
        }
      }
      k += blk;
      m_block_fill += blk;
      m_block_acc = acc;
      if (m_block_fill == m_gain_interval)
      {
        update_gain(acc / static_cast<real_t>(m_gain_interval), m_gain_interval);
        m_block_acc = real_t{0};
        m_block_fill = 0;
      }
    }
    return n;
  }

private:
  // One gain update from a block's mean power. `blk` scales the loop bandwidth
  // so a block of n samples moves the gain as n single-sample steps would,
  // capped because a bandwidth at or above 1 would overshoot rather than settle.
  constexpr auto update_gain(real_t mean_mag_sq, std::size_t blk) noexcept -> void
  {
    if (mean_mag_sq <= real_t{1e-20})
    {
      return;
    }
    const real_t y_log2 = real_t{0.5} * static_cast<real_t>(fast_log2(static_cast<float>(mean_mag_sq)));
    const real_t err = m_target_log2 - y_log2;
    const real_t bw = (err < real_t{0}) ? m_attack_bw : m_decay_bw;
    const real_t eff = std::min(bw * static_cast<real_t>(blk), real_t{0.5});
    m_log2_gain = std::clamp(m_log2_gain + eff * err, m_min_log2_gain, m_max_log2_gain);
    m_gain = cx::exp2(m_log2_gain);
    m_avg_err = (real_t{1} - eff) * m_avg_err + eff * cx::abs(err);
  }

  real_t m_target_log2 = real_t{0};
  real_t m_attack_bw = real_t{0.01};
  real_t m_decay_bw = real_t{0.01};
  real_t m_min_log2_gain = real_t{-13.2877};
  real_t m_max_log2_gain = real_t{13.2877};
  real_t m_log2_gain = real_t{0};
  real_t m_gain = real_t{1};
  real_t m_avg_err = real_t{1};
  real_t m_block_acc = real_t{0};
  std::size_t m_block_fill = 0;
  // The member defaults are a valid configuration (unity target, 0.01
  // bandwidth, 80 dB of gain), so a default-constructed AGC works.
  bool m_valid = true;
  std::size_t m_gain_interval = 1;
};

} // namespace sig
