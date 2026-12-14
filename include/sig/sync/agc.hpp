// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>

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
namespace detail
{
// The AGC's float log2 and exp2, written branch-free so the same expression
// runs on one value (step()) or on a vector of them (process()) and gives the
// same bits either way. With -ffp-contract=off every operation is the IEEE
// one; where the compiler may fuse multiply-adds it fuses both forms alike
// (checked with GCC at -O3 -march=native, FMA, and on the Cortex-A53).
//
// agc_log2(x), x > 0 and finite: fast_log2's polynomial (max error < 1.5e-5).
// agc_exp2(x): Cephes' exp2f polynomial on [-0.5, 0.5] (relative error below
// 2e-7, a couple of ulp) times 2^round(x); x is clamped to [-126, 127], and a
// NaN gives 2^-126 -- the AGC's gain is clamped and never NaN.
template <typename F, typename I>
SIG_ALWAYS_INLINE constexpr auto agc_log2(F x) noexcept -> F
{
  constexpr uint32_t sqrt2_bits = 0x3FB504F3U; // SQRT2<float>
  const I bits = std::bit_cast<I>(x);
  const I mant = (bits & 0x007FFFFF) | 0x3F800000;
  // Mantissas above sqrt(2) are halved (exponent field one less) and count
  // one more in the exponent: the same as fast_log2's branch.
  const I big = mant > static_cast<int32_t>(sqrt2_bits) ? I{} - 1 : I{}; // all ones where above sqrt(2)
  const F m = std::bit_cast<F>(mant - (big & 0x00800000));
  const I e = ((bits >> 23) & 0xFF) - 127 - big;
  const F f = (m - 1.0f) / (m + 1.0f);
  const F f2 = f * f;
  const F poly = 2.88539008f * f * (1.0f + f2 * (0.33333333f + f2 * (0.20001715f + f2 * 0.14285714f)));
  if constexpr (std::is_same_v<F, float>)
  {
    return static_cast<float>(e) + poly;
  }
  else
  {
    return __builtin_convertvector(e, F) + poly;
  }
}

template <typename F, typename I>
SIG_ALWAYS_INLINE constexpr auto agc_exp2(F x) noexcept -> F
{
  x = x >= -126.0f ? x : F{} - 126.0f;
  x = x <= 127.0f ? x : F{} + 127.0f;
  // Round to nearest: adding 1.5 * 2^23 leaves no fraction bits.
  const F k = (x + 12582912.0f) - 12582912.0f;
  const F f = x - k;
  F p = 1.535336188319500e-4f * f + 1.339887440266574e-3f;
  p = p * f + 9.618437357674640e-3f;
  p = p * f + 5.550332471162809e-2f;
  p = p * f + 2.402264791363012e-1f;
  p = p * f + 6.931472028550421e-1f;
  p = p * f + 1.0f;
  I ki;
  if constexpr (std::is_same_v<F, float>)
  {
    ki = static_cast<int32_t>(k);
  }
  else
  {
    ki = __builtin_convertvector(k, I);
  }
  return p * std::bit_cast<F>((ki + 127) << 23);
}
} // namespace detail

template <sample_c SampleT = std::complex<float>>
class agc_t
{
public:
  using real_t = real_of_t<SampleT>;
#if SIG_VECTOR_EXT
  typedef float vf __attribute__((vector_size(16)));
  typedef int32_t vi __attribute__((vector_size(16)));
#endif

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
    m_gain = gain_of(m_log2_gain);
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
    loop_state_t st = loop_state();
    loop_step(st, input_half_log2(x));
    m_log2_gain = st.log2_gain;
    m_avg_err = st.avg_err;
    m_gain = gain_of(m_log2_gain);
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
      // step() a sample at a time, in three passes over a block: the input
      // levels, the gain loop alone (the one serial part, a few adds and
      // compares a sample), then the gains and the scaling. Each pass does
      // exactly what step() does, so the output is step()'s, bit for bit.
      constexpr std::size_t B = 64;
      std::array<real_t, B> level; // not cleared: each pass writes what the next reads
      std::array<real_t, B> lg_used;
      for (std::size_t k = 0; k < n; k += B)
      {
        const std::size_t blk = std::min(B, n - k);
        std::size_t i = 0;
#if SIG_VECTOR_EXT
        if constexpr (std::is_same_v<SampleT, std::complex<float>>)
        {
          const float* const x = reinterpret_cast<const float*>(in.data() + k);
          for (; i + 4 <= blk; i += 4)
          {
            vf a;
            vf b;
            std::memcpy(&a, x + 2 * i, sizeof a);
            std::memcpy(&b, x + 2 * i + 4, sizeof b);
            const vf re = __builtin_shufflevector(a, b, 0, 2, 4, 6);
            const vf im = __builtin_shufflevector(a, b, 1, 3, 5, 7);
            const vf mag_sq = re * re + im * im;
            const vf half = 0.5f * detail::agc_log2<vf, vi>(mag_sq);
            const vi has_power = mag_sq > 0.0f;
            const vf none = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            const vf v = std::bit_cast<vf>((std::bit_cast<vi>(half) & has_power) | (std::bit_cast<vi>(none) & ~has_power));
            std::memcpy(level.data() + i, &v, sizeof v);
          }
        }
#endif
        for (; i < blk; ++i)
        {
          level[i] = input_half_log2(in[k + i]);
        }

        // The loop on locals: through the members, every step would store
        // them, as `out` might alias them.
        loop_state_t st = loop_state();
        for (i = 0; i < blk; ++i)
        {
          lg_used[i] = st.log2_gain;
          loop_step(st, level[i]);
        }
        m_log2_gain = st.log2_gain;
        m_avg_err = st.avg_err;

        i = 0;
#if SIG_VECTOR_EXT
        if constexpr (std::is_same_v<SampleT, std::complex<float>>)
        {
          const float* const x = reinterpret_cast<const float*>(in.data() + k);
          float* const y = reinterpret_cast<float*>(out.data() + k);
          for (; i + 4 <= blk; i += 4)
          {
            vf lg;
            std::memcpy(&lg, lg_used.data() + i, sizeof lg);
            const vf g = detail::agc_exp2<vf, vi>(lg);
            vf a;
            vf b;
            std::memcpy(&a, x + 2 * i, sizeof a);
            std::memcpy(&b, x + 2 * i + 4, sizeof b);
            a *= __builtin_shufflevector(g, g, 0, 0, 1, 1);
            b *= __builtin_shufflevector(g, g, 2, 2, 3, 3);
            std::memcpy(y + 2 * i, &a, sizeof a);
            std::memcpy(y + 2 * i + 4, &b, sizeof b);
          }
        }
#endif
        for (; i < blk; ++i)
        {
          out[k + i] = in[k + i] * gain_of(lg_used[i]);
        }
        m_gain = gain_of(m_log2_gain);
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
  // log2|y|^2 = log2|x|^2 + 2 log2(gain): the loop's measure of the output
  // level is the input's plus the gain it holds, so the loop never waits for
  // a multiply, a log2 or an exp2. Half the input's log2 power, or -inf for no
  // power (zero, NaN), which no gain lifts over the floor.
  [[nodiscard]] SIG_ALWAYS_INLINE static constexpr auto input_half_log2(SampleT x) noexcept -> real_t
  {
    real_t mag_sq{};
    if constexpr (complex_sample_c<SampleT>)
    {
      mag_sq = x.real() * x.real() + x.imag() * x.imag();
    }
    else
    {
      mag_sq = x * x;
    }
    if constexpr (std::is_same_v<real_t, float>)
    {
      return mag_sq > 0.0f ? 0.5f * detail::agc_log2<float, int32_t>(mag_sq) : -std::numeric_limits<float>::infinity();
    }
    else
    {
      return mag_sq > real_t{0} ? real_t{0.5} * static_cast<real_t>(fast_log2(mag_sq)) : -std::numeric_limits<real_t>::infinity();
    }
  }

  // The linear gain for a log2 gain: process() and step() both come here.
  [[nodiscard]] SIG_ALWAYS_INLINE static constexpr auto gain_of(real_t log2_gain) noexcept -> real_t
  {
    if constexpr (std::is_same_v<real_t, float>)
    {
      return detail::agc_exp2<float, int32_t>(log2_gain);
    }
    else
    {
      return cx::exp2(log2_gain);
    }
  }

  // The loop's state and settings as values, so a loop over samples keeps
  // them in registers: through `this`, every step would reload and store
  // them, as `out` might alias the members.
  struct loop_state_t
  {
    real_t log2_gain;
    real_t avg_err;
    real_t target_log2;
    real_t attack_bw;
    real_t decay_bw;
    real_t min_log2_gain;
    real_t max_log2_gain;
  };

  [[nodiscard]] constexpr auto loop_state() const noexcept -> loop_state_t
  {
    return {m_log2_gain, m_avg_err, m_target_log2, m_attack_bw, m_decay_bw, m_min_log2_gain, m_max_log2_gain};
  }

  // One step of the gain loop for an input at `half_log2` (log2 of its
  // magnitude). An output power at or below 1e-20 (-200 dB) leaves the loop
  // alone: there is nothing to measure.
  SIG_ALWAYS_INLINE static constexpr auto loop_step(loop_state_t& st, real_t half_log2) noexcept -> void
  {
    // 0.5 * log2(1e-20).
    constexpr real_t floor_log2 = real_t{-33.219280948873624};
    const real_t y_log2 = half_log2 + st.log2_gain;
    if (y_log2 > floor_log2)
    {
      const real_t err = st.target_log2 - y_log2;
      // Signal too loud (err < 0) -> use attack_bw; signal too quiet (err > 0) -> use decay_bw.
      const real_t bw = (err < real_t{0}) ? st.attack_bw : st.decay_bw;
      st.log2_gain = std::clamp(st.log2_gain + bw * err, st.min_log2_gain, st.max_log2_gain);
      st.avg_err = (real_t{1} - bw) * st.avg_err + bw * cx::abs(err);
    }
  }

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
    m_gain = gain_of(m_log2_gain);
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
