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
#include "sig/core/sample_pos.hpp"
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
    sig::detail::check_constructor_settings(configure(interp_l, decim_m, taps_per_arm, stopband_atten_db));
  }

  polyphase_resampler_t(
      std::size_t interp_l,
      std::size_t decim_m,
      std::span<const TapT> prototype_taps,
      tap_gain_e gain = tap_gain_e::unity) noexcept
  {
    sig::detail::check_constructor_settings(configure(interp_l, decim_m, prototype_taps, gain));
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
    if (const auto r = fill_fir_lowpass<TapT>(proto.span(), cutoff, window_e::kaiser, beta, tap_gain_e::unity); !r)
    {
      return r;
    }
    return configure(l, m, proto.span(), tap_gain_e::unity);
  }

  [[nodiscard]] auto configure(
      std::size_t interp_l,
      std::size_t decim_m,
      std::span<const TapT> prototype_taps,
      tap_gain_e gain = tap_gain_e::unity) noexcept -> result_t<void>
  {
    m_valid = false;
    if (interp_l == 0 || decim_m == 0 || prototype_taps.empty())
    {
      return std::unexpected(error_e::invalid_argument);
    }

    const std::size_t g = std::gcd(interp_l, decim_m);
    m_interp = interp_l / g;
    m_decim = decim_m / g;
    m_proto_len = prototype_taps.size();
    m_taps_per_arm = (prototype_taps.size() + m_interp - 1) / m_interp;

    const std::size_t blocked = detail::fir_blocked_taps_size<SampleT, TapT>(m_taps_per_arm);
    if (!m_bank_rev.resize(m_interp * m_taps_per_arm, TapT{}) || !m_bank_dup.resize(m_interp * blocked, TapT{}) ||
        !m_delay.configure(m_taps_per_arm) ||
        !m_sched.resize(3 * m_interp + 2 * (m_interp <= SCHED_BLOCK ? SCHED_BLOCK / m_interp * m_interp : 0)))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    // The schedule repeats every L outputs: from arm 0, output t of the period
    // uses arm sched_arm[t], and sched_step[t] more inputs reach the next
    // output's window. sched_at[a] is where arm a falls in the period.
    {
      uint32_t* sched_arm = m_sched.data();
      uint32_t* sched_step = sched_arm + m_interp;
      uint32_t* sched_at = sched_step + m_interp;
      std::size_t a = 0;
      for (std::size_t t = 0; t < m_interp; ++t)
      {
        sched_arm[t] = static_cast<uint32_t>(a);
        sched_at[a] = static_cast<uint32_t>(t);
        sched_step[t] = static_cast<uint32_t>((a + m_decim) / m_interp);
        a = (a + m_decim) % m_interp;
      }
      // Whole periods to a block, from the start of a period: output k's
      // window ends block_off[k] samples after the first's, with arm
      // block_arm[k].
      m_sched_block = m_interp <= SCHED_BLOCK ? SCHED_BLOCK / m_interp * m_interp : 0;
      uint32_t* block_arm = sched_at + m_interp;
      uint32_t* block_off = block_arm + m_sched_block;
      uint32_t off = 0;
      for (std::size_t k = 0; k < m_sched_block; ++k)
      {
        block_arm[k] = sched_arm[k % m_interp];
        block_off[k] = off;
        off += sched_step[k % m_interp];
      }
      m_sched_block_len = off;
    }

    // Scale unity-DC prototype by L so average DC power across L arms equals 1.0.
    const real_t tap_scale = gain == tap_gain_e::unity ? static_cast<real_t>(m_interp) : real_t{1};
    for (std::size_t arm = 0; arm < m_interp; ++arm)
    {
      auto dst = m_bank_rev.span().subspan(arm * m_taps_per_arm, m_taps_per_arm);
      for (std::size_t k = 0; k < m_taps_per_arm; ++k)
      {
        const std::size_t idx = arm + k * m_interp;
        dst[m_taps_per_arm - 1 - k] = (idx < prototype_taps.size()) ? (prototype_taps[idx] * tap_scale) : TapT{};
      }
      detail::fill_fir_blocked_taps<SampleT, TapT>(dst, m_bank_dup.span().subspan(arm * blocked, blocked));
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

  // Positions, counted from reset(). The resampler starts at arm 0 and steps
  // the upsampled index by M per output, so output j is upsampled index j*M,
  // and it represents input instant (j*M - (N - 1) / 2) / L for an N-tap
  // prototype, with L and M reduced by their gcd as the bank is. Exact at any
  // index. group_delay() is the prototype's (N - 1) / 2 in input samples.
  [[nodiscard]] auto group_delay() const noexcept -> double
  {
    return m_proto_len == 0 ? 0.0 : static_cast<double>(m_proto_len - 1) / (2.0 * static_cast<double>(m_interp));
  }

  [[nodiscard]] auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    return detail::scale_position(out, static_cast<int64_t>(m_decim), static_cast<int64_t>(m_interp),
                                  -group_delay());
  }


  // Stream arbitrary input chunks into `out` with zero heap allocations.
  auto process(std::span<const SampleT> in, std::span<output_t> out) noexcept -> io_count_t
  {
    if (!m_valid)
    {
      return {};
    }

    std::size_t in_idx = 0;
    std::size_t out_idx = 0;
    const std::size_t taps = m_taps_per_arm;
    std::size_t pushed = 0;

    // Per-sample while a window still reaches back into the previous call's
    // samples; once `taps` samples of this call are consumed every window lies
    // inside `in` and the block kernel can index it directly. A type with no
    // block kernel stays here for the whole call: stopping at `taps` there
    // left everything after it unprocessed, every call.
    while (out_idx < out.size() && (!detail::resamp_block_available<SampleT, TapT>() || in_idx < taps))
    {
      if (m_in_needed > 0)
      {
        if (in_idx >= in.size())
        {
          break;
        }
        m_delay.push(in[in_idx++]);
        ++pushed;
        --m_in_needed;
        continue;
      }

      const auto arm_taps = m_bank_rev.span().subspan(m_arm * taps, taps);
      out[out_idx++] = detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), arm_taps);

      const std::size_t next = m_arm + m_decim;
      m_in_needed = next / m_interp;
      m_arm = next % m_interp;
    }

    // One dispatched call per block of outputs. A rational resampler picks one
    // arm per output and never blends, so this is the same kernel the
    // arbitrary-ratio resampler uses with interpolation switched off.
    if constexpr (detail::resamp_block_available<SampleT, TapT>())
    {
      constexpr std::size_t BLOCK = SCHED_BLOCK;
      std::array<uint32_t, BLOCK> pos;
      std::array<uint32_t, BLOCK> arm;
      std::array<float, BLOCK> frc;
      const uint32_t* sched_arm = m_sched.data();
      const uint32_t* sched_step = sched_arm + m_interp;
      const uint32_t* block_arm = sched_step + 2 * m_interp;
      const uint32_t* block_off = block_arm + m_sched_block;
      const std::size_t period = m_interp;
      // `end` is one past the newest sample of the next output's window, and
      // `t` that output's place in the period. Window positions come from the
      // tables made at configure, with no division: measured on x86 (3/2, 16
      // taps), working the schedule out output by output took 40% of the
      // time, the kernel the rest. From the start of a period, a block of
      // whole periods whose last window ends within `in` takes its arms from
      // the table as they are and its positions from one add per output;
      // otherwise outputs are taken one at a time while their windows end
      // within `in`.
      std::size_t end = in_idx + m_in_needed;
      std::size_t t = m_sched.data()[2 * period + m_arm];
      std::size_t last_end = 0;
      bool produced = false;
      const std::size_t limit = in.size();
      // Complex samples take the duplicated bank, real ones the bank as is.
      const TapT* bank = complex_sample_c<SampleT> ? m_bank_dup.data() : m_bank_rev.data();
      if (in_idx >= taps && out_idx < out.size())
      {
        while (out_idx < out.size() && end <= limit)
        {
          const std::size_t room = std::min(BLOCK, out.size() - out_idx);
          const std::size_t whole = m_sched_block;
          if (t == 0 && whole != 0 && room >= whole && end + block_off[whole - 1] <= limit)
          {
            const std::size_t first = end - taps;
            for (std::size_t k = 0; k < whole; ++k)
            {
              pos[k] = static_cast<uint32_t>(first + block_off[k]);
            }
            simd::resamp_arb_block(in.data(), bank, bank, pos.data(), block_arm, frc.data(), whole, taps, false,
                                   out.data() + out_idx);
            last_end = end + block_off[whole - 1];
            end += m_sched_block_len;
            out_idx += whole;
            produced = true;
            continue;
          }
          // Up to the start of the next period, or as far as room and input
          // allow.
          std::size_t nb = 0;
          do
          {
            pos[nb] = static_cast<uint32_t>(end - taps);
            arm[nb] = sched_arm[t];
            last_end = end;
            end += sched_step[t];
            t = t + 1 == period ? 0 : t + 1;
            ++nb;
          } while (nb < room && end <= limit && (t != 0 || whole == 0));
          simd::resamp_arb_block(in.data(), bank, bank, pos.data(), arm.data(), frc.data(), nb, taps, false,
                                 out.data() + out_idx);
          out_idx += nb;
          produced = true;
        }
        // Stopped by output room: consumed up to the last output's window, as
        // the prologue leaves it, whether or not the next window fits in `in`.
        // Stopped by input: all of `in` consumed, the rest of the next window
        // still needed.
        if (produced && out_idx == out.size())
        {
          in_idx = last_end;
          m_in_needed = end - last_end;
        }
        else
        {
          in_idx = limit;
          m_in_needed = end - limit;
        }
        m_arm = sched_arm[t];
      }
    }

    // The delay line is what the next call's prologue reads, so the samples the
    // block path consumed without pushing are pushed now.
    detail::sync_delay_tail(m_delay, in, pushed, in_idx, taps);

    return {in_idx, out_idx};
  }

private:
  aligned_buffer_t<TapT> m_bank_rev;
  // The bank in the layout the block kernel wants; fir.hpp's
  // fill_fir_blocked_taps is the one place that layout is produced.
  aligned_buffer_t<TapT> m_bank_dup;
  // The output schedule over one period of L outputs: arms, input steps, and
  // each arm's place in the period (see configure).
  aligned_buffer_t<uint32_t> m_sched;
  static constexpr std::size_t SCHED_BLOCK = 256;
  std::size_t m_sched_block = 0;
  std::size_t m_sched_block_len = 0;
  mirrored_delay_t<SampleT, std::dynamic_extent> m_delay;
  std::size_t m_interp = 1;
  std::size_t m_decim = 1;
  std::size_t m_taps_per_arm = 0;
  // The prototype's own length; padding to whole arms adds trailing zeros,
  // which do not move the delay.
  std::size_t m_proto_len = 0;
  std::size_t m_arm = 0;
  std::size_t m_in_needed = 1;
  bool m_valid = false;
};

// Halfband interpolate-by-2.
//
// A general L=2 polyphase resampler evaluates one arm dot product per output
// sample, which is already the right structure -- but a halfband prototype
// makes one of those two arms free. Designed at a cutoff of exactly 0.25, the
// windowed sinc is sinc(0.5 * m) at offset m from the centre, which vanishes at
// every even non-zero offset. So one polyphase arm holds a single non-zero tap
// and is a scaled delay, and the other holds all the work. Per pair of outputs
// that is one dot product instead of two.
//
// This is where `polyphase_resampler_t` lost to liquid's multi-stage resampler
// at rate 2.0 (3230 us against 2827 for 65536 samples): liquid cascades
// halfband stages there, and a general rational resampler cannot match that
// however well its arms are written. Decimation needed no such path -- at rate
// 0.5 the general resampler was already 1.46x ahead.
//
// Only the ratio 2 is specialised, deliberately. The whole saving comes from
// the even-offset taps being zero, which is a property of the halfband design
// and not of rational resampling in general.
template <sample_c SampleT, real_sample_c TapT = real_of_t<SampleT>>
class halfband_interpolator_t
{
public:
  halfband_interpolator_t() noexcept = default;

  explicit halfband_interpolator_t(std::size_t half_taps, double stopband_atten_db = 80.0) noexcept
  {
    sig::detail::check_constructor_settings(configure(half_taps, stopband_atten_db));
  }

  // `half_taps` is the number of non-zero taps in the working arm, and must be
  // even; the prototype is 2 * half_taps - 1 long, the 4N-1 a halfband needs.
  [[nodiscard]] auto configure(std::size_t half_taps = 16, double stopband_atten_db = 80.0) noexcept
      -> result_t<void>
      requires real_sample_c<TapT>
  {
    m_valid = false;
    if (half_taps < 4 || (half_taps % 2) != 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (!m_proto.resize(2 * half_taps - 1, TapT{}))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    const double beta = kaiser_beta(stopband_atten_db);
    if (const auto r = fill_fir_lowpass<TapT>(m_proto.span(), 0.25, window_e::kaiser, beta, tap_gain_e::unity); !r)
    {
      return r;
    }
    return configure(std::span<const TapT>(m_proto.span()));
  }

  // Configure from an explicit prototype, whose length must be 4N-1. Taps at
  // even offsets from the centre are not checked for being zero: a prototype
  // that is not halfband will simply have them ignored, which is why the
  // designing overload above is the one to prefer.
  [[nodiscard]] auto configure(std::span<const TapT> prototype) noexcept -> result_t<void>
  {
    m_valid = false;
    const std::size_t len = prototype.size();
    if (len < 7 || (len % 4) != 3)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t w = (len + 1) / 2;
    if (!m_even_rev.resize(w, TapT{}) ||
        !m_even_blocked.resize(detail::fir_blocked_taps_size<SampleT, TapT>(w), TapT{}) || !m_delay.configure(w))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    // Reversed, so eval_fir_dot's chronological window lines up: the dot wants
    // tap i against x[n - i], and window()[j] holds x[n - (w - 1 - j)].
    for (std::size_t i = 0; i < w; ++i)
    {
      m_even_rev[w - 1 - i] = static_cast<TapT>(2) * prototype[2 * i];
    }
    detail::fill_fir_blocked_taps<SampleT, TapT>(m_even_rev.span(), m_even_blocked.span());
    m_center = static_cast<TapT>(2) * prototype[w - 1];
    m_center_slot = w / 2;
    m_delay.reset();
    m_phase = 0;
    m_valid = true;
    return {};
  }

  auto reset() noexcept -> void
  {
    m_delay.reset();
    m_phase = 0;
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto taps_per_arm() const noexcept -> std::size_t
  {
    return m_even_rev.size();
  }

  // Positions, counted from reset(). Output 2i is the even arm after input i
  // and output 2i + 1 the centre tap against the same window, which together
  // are a (2w - 1)-tap prototype at the output rate: output j represents input
  // instant (j - (w - 1)) / 2. Exact at any index.
  [[nodiscard]] auto group_delay() const noexcept -> double
  {
    return m_even_rev.size() == 0 ? 0.0 : static_cast<double>(m_even_rev.size() - 1) / 2.0;
  }

  [[nodiscard]] auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    return detail::scale_position(out, 1, 2, -group_delay());
  }


  // Two outputs per input. Returns {inputs consumed, outputs produced}; stops on
  // whichever side runs out, and a pair split across calls resumes correctly.
  auto process(std::span<const SampleT> in, std::span<SampleT> out) noexcept -> io_count_t
  {
    if (!m_valid)
    {
      return {0, 0};
    }
    std::size_t in_idx = 0;
    std::size_t out_idx = 0;
    const std::size_t w = m_even_rev.size();

    // Per-sample to finish a pair the previous call left half-done, and while a
    // window still reaches back into the previous call's samples.
    while (out_idx < out.size() && (m_phase != 0 || in_idx < w))
    {
      if (m_phase == 0)
      {
        if (in_idx >= in.size())
        {
          return {in_idx, out_idx};
        }
        m_delay.push(in[in_idx++]);
        out[out_idx++] = detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), m_even_rev.span());
        m_phase = 1;
      }
      else
      {
        // The free arm: one tap, so a scaled read of the delay line.
        out[out_idx++] = m_delay.window()[m_center_slot] * m_center;
        m_phase = 0;
      }
    }

    // Each input produces one dot and one free-arm sample, interleaved, so the
    // two kinds are strided views of the same output block: one dispatched call
    // for every dot, and a copy loop for the arm that needs no arithmetic.
    if constexpr (detail::fir_block_available<SampleT, TapT>())
    {
      if (out_idx < out.size() && m_phase == 0 && in_idx >= w && w > 0)
      {
        const std::size_t n = std::min((out.size() - out_idx) / 2, in.size() - in_idx);
        if (n > 0)
        {
          detail::eval_fir_block<SampleT, TapT>(in.data() + in_idx - (w - 1), m_even_blocked.span(), w, n, 1, 2,
                                                out.data() + out_idx);
          for (std::size_t j = 0; j < n; ++j)
          {
            out[out_idx + 2 * j + 1] = in[in_idx + j - (w - 1) + m_center_slot] * m_center;
          }
          detail::sync_delay_tail(m_delay, in, in_idx, in_idx + n, w);
          in_idx += n;
          out_idx += 2 * n;
        }
      }
    }

    // A trailing odd output, or the pair that `out` had no room for.
    while (out_idx < out.size())
    {
      if (m_phase == 0)
      {
        if (in_idx >= in.size())
        {
          break;
        }
        m_delay.push(in[in_idx++]);
        out[out_idx++] = detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), m_even_rev.span());
        m_phase = 1;
      }
      else
      {
        out[out_idx++] = m_delay.window()[m_center_slot] * m_center;
        m_phase = 0;
      }
    }
    return {in_idx, out_idx};
  }

private:
  aligned_buffer_t<TapT> m_proto;
  aligned_buffer_t<TapT> m_even_rev;
  aligned_buffer_t<TapT> m_even_blocked;
  mirrored_delay_t<SampleT, std::dynamic_extent> m_delay;
  TapT m_center{};
  std::size_t m_center_slot = 0;
  unsigned m_phase = 0;
  bool m_valid = false;
};

// How `arbitrary_resampler_t` lands between polyphase arms.
enum class arm_blend_e : uint8_t
{
  // Two dot products per output: the arm below the wanted phase, plus the
  // difference to the arm above scaled by how far between them the phase falls.
  // The arm count then sets only the interpolation error, not the phase error,
  // which is what lets `set_rate` move continuously without audible steps.
  interpolated,
  // One dot product per output, from the nearest arm. Half the arithmetic, and
  // the phase resolution is whatever the arm count gives on its own.
  nearest,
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
    sig::detail::check_constructor_settings(configure(rate, taps_per_arm, num_arms, stopband_atten_db));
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
        !m_bank_dup.resize(detail::fir_blocked_taps_size<SampleT, TapT>((num_arms + 1) * taps_per_arm), TapT{}) ||
        !m_diff_dup.resize(detail::fir_blocked_taps_size<SampleT, TapT>(num_arms * taps_per_arm), TapT{}) ||
        !m_delay.configure(taps_per_arm) ||
        proto.empty())
    {
      return std::unexpected(error_e::out_of_memory);
    }

    const double cutoff_scale = std::min(1.0, rate);
    const double cutoff = 0.45 * cutoff_scale / static_cast<double>(num_arms);
    const double beta = kaiser_beta(stopband_atten_db);
    if (const auto r = fill_fir_lowpass<TapT>(proto.span(), cutoff, window_e::kaiser, beta, tap_gain_e::unity); !r)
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

    detail::fill_fir_blocked_taps<SampleT, TapT>(m_bank_rev.span(), m_bank_dup.span());
    detail::fill_fir_blocked_taps<SampleT, TapT>(m_diff_rev.span(), m_diff_dup.span());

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
    // The next output's position is already fixed -- the accumulator moved
    // with the old step when the last output was made -- so it is the boundary
    // between the old spacing and the new one. Remembering it keeps the
    // positions of outputs made before this call exact; see input_position().
    if (m_produced > 0)
    {
      m_changes[m_num_changes % RATE_HISTORY] = {m_produced, next_output_position(), m_step};
      ++m_num_changes;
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
    m_consumed = 0;
    m_produced = 0;
    m_num_changes = 0;
  }

  // Positions, counted from reset(). Arm a of P after newest input i is
  // upsampled index P*i + a of the (P * taps + 1)-tap prototype, so with the
  // accumulator at mu = a / P the output represents input instant
  // i + mu - taps / 2, and group_delay() is taps / 2.
  //
  // Unlike the fixed-ratio stages there is no closed form: the ratio is a
  // double and set_rate() can change it between calls. So positions are
  // anchored at the resampler's own state -- the next output's instant, which
  // is exact -- and stepped back from there. Outputs made before a set_rate()
  // are stepped back from that change at the step that made them, for the last
  // RATE_HISTORY changes; anything older is extrapolated at the oldest step
  // remembered. In the nearest mode the arm actually used is the nearest of P,
  // so the sample computed sits about 1 / (2P) from the instant reported here
  // (measured 8.4e-3 input samples at P = 64, quantization plus ripple).
  static constexpr std::size_t RATE_HISTORY = 8;

  [[nodiscard]] auto group_delay() const noexcept -> double
  {
    return static_cast<double>(m_taps_per_arm) / 2.0;
  }

  [[nodiscard]] auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    const std::size_t kept = std::min(m_num_changes, RATE_HISTORY);
    if (kept == 0 || out.index >= m_changes[(m_num_changes - 1) % RATE_HISTORY].out)
    {
      return detail::extrapolate_position(next_output_position(), m_produced, out, m_step);
    }
    // Newest change first: change k closes the segment that used its step.
    for (std::size_t back = 1; back <= kept; ++back)
    {
      const auto& c = m_changes[(m_num_changes - back) % RATE_HISTORY];
      const bool oldest = back == kept;
      const int64_t seg_start = oldest ? 0 : m_changes[(m_num_changes - back - 1) % RATE_HISTORY].out;
      if (oldest || out.index >= seg_start)
      {
        return detail::extrapolate_position(c.pos, c.out, out, c.step_before);
      }
    }
    return detail::extrapolate_position(next_output_position(), m_produced, out, m_step);
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }


  // Select the arm blend. Changeable between calls: it alters cost and accuracy,
  // not the filter or the streaming state, so a caller can run interpolated
  // while tracking a drifting clock and nearest once the rate has settled.
  auto set_arm_blend(arm_blend_e blend) noexcept -> void
  {
    m_blend = blend;
  }

  [[nodiscard]] auto arm_blend() const noexcept -> arm_blend_e
  {
    return m_blend;
  }

  auto process(std::span<const SampleT> in, std::span<SampleT> out) noexcept -> io_count_t
  {
    // Chosen once per call, not once per output: the whole point of the nearest
    // mode is to drop a dot product, which a branch inside the loop would spend
    // part of again.
    const io_count_t r = m_blend == arm_blend_e::nearest ? process_impl<arm_blend_e::nearest>(in, out)
                                                               : process_impl<arm_blend_e::interpolated>(in, out);
    m_consumed += static_cast<int64_t>(r.consumed);
    m_produced += static_cast<int64_t>(r.produced);
    return r;
  }

private:
  template <arm_blend_e Blend>
  auto process_impl(std::span<const SampleT> in, std::span<SampleT> out) noexcept -> io_count_t
  {
    if (!m_valid)
    {
      return {};
    }

    std::size_t in_idx = 0;
    std::size_t out_idx = 0;
    const double arms_d = static_cast<double>(m_num_arms);
    const std::size_t taps = m_taps_per_arm;
    std::size_t pushed = 0;

    // Phase of one output, as the block kernel wants it.
    const auto arm_and_frac = [&](double scaled) noexcept
    {
      std::size_t idx = 0;
      TapT fr{};
      if constexpr (Blend == arm_blend_e::nearest)
      {
        idx = static_cast<std::size_t>(scaled + 0.5);
        if (idx > m_num_arms)
        {
          idx = m_num_arms;
        }
      }
      else
      {
        idx = static_cast<std::size_t>(scaled);
        if (idx >= m_num_arms)
        {
          idx = m_num_arms - 1;
        }
        fr = static_cast<TapT>(scaled - static_cast<double>(idx));
      }
      return std::pair<std::size_t, TapT>{idx, fr};
    };

    // Per-sample prologue, for as long as a window would reach back into the
    // previous call's samples. Once `taps` samples of this call have been
    // consumed every window lies wholly inside `in`, and the block path can
    // index it directly instead of going through the delay line. Types with
    // no block kernel (real, double) run the whole call here.
    while (out_idx < out.size() && (!detail::resamp_block_available<SampleT, TapT>() || in_idx < taps))
    {
      if (m_in_needed > 0)
      {
        if (in_idx >= in.size())
        {
          break;
        }
        m_delay.push(in[in_idx++]);
        ++pushed;
        --m_in_needed;
        continue;
      }

      const double scaled = m_mu * arms_d;
      // Rounding rather than truncating in the nearest mode: the bank already
      // carries a guard arm at phase 1.0 for the interpolated mode to reach, so
      // index `m_num_arms` is valid and rounding halves the worst-case phase
      // error for the same single dot product.
      const auto [arm_idx, frac] = arm_and_frac(scaled);

      const auto win = m_delay.window();
      const auto h0 = m_bank_rev.span().subspan(arm_idx * m_taps_per_arm, m_taps_per_arm);

      if constexpr (Blend == arm_blend_e::nearest)
      {
        out[out_idx++] = detail::eval_fir_dot<SampleT, TapT>(win, h0);
      }
      else
      {
        const auto dh = m_diff_rev.span().subspan(arm_idx * m_taps_per_arm, m_taps_per_arm);
        const SampleT y0 = detail::eval_fir_dot<SampleT, TapT>(win, h0);
        const SampleT dy = detail::eval_fir_dot<SampleT, TapT>(win, dh);
        out[out_idx++] = y0 + dy * frac;
      }

      m_mu += m_step;
      const auto whole = static_cast<std::size_t>(m_mu);
      m_in_needed = whole;
      m_mu -= static_cast<double>(whole);
    }

    // Block path: one dispatched kernel call per batch of outputs instead of
    // one or two per output. The triples are cheap scalar bookkeeping; what
    // this buys is not doing a cross-translation-unit indirect call for every
    // 16-tap dot product.
    // if constexpr, not a runtime test: the kernel below is complex-float only,
    // so for any other instantiation this body must not be compiled at all.
    if constexpr (detail::resamp_block_available<SampleT, TapT>())
    {
    constexpr std::size_t BLOCK = 256;
    std::array<uint32_t, BLOCK> pos{};
    std::array<uint32_t, BLOCK> arm{};
    std::array<float, BLOCK> frc{};
    while (out_idx < out.size() && in_idx >= taps)
    {
      std::size_t nb = 0;
      std::size_t bi = in_idx;
      double mu = m_mu;
      std::size_t needed = m_in_needed;
      bool starved = false;

      const std::size_t room = std::min(BLOCK, out.size() - out_idx);
      while (nb < room)
      {
        // Take the samples this output still needs, or all there are.
        const std::size_t take = std::min(needed, in.size() - bi);
        bi += take;
        needed -= take;
        if (needed > 0)
        {
          starved = true;
          break;
        }
        const auto [a, f] = arm_and_frac(mu * arms_d);
        // The newest sample of this window is in[bi - 1], so the oldest is
        // in[bi - taps].
        pos[nb] = static_cast<uint32_t>(bi - taps);
        arm[nb] = static_cast<uint32_t>(a);
        frc[nb] = static_cast<float>(f);
        ++nb;

        mu += m_step;
        const auto whole = static_cast<std::size_t>(mu);
        needed = whole;
        mu -= static_cast<double>(whole);
      }

      if (nb == 0)
      {
        in_idx = bi;
        m_mu = mu;
        m_in_needed = needed;
        break;
      }

      const TapT* bank = complex_sample_c<SampleT> ? m_bank_dup.data() : m_bank_rev.data();
      const TapT* diff = complex_sample_c<SampleT> ? m_diff_dup.data() : m_diff_rev.data();
      simd::resamp_arb_block(in.data(), bank, diff, pos.data(), arm.data(), frc.data(), nb,
                             taps, Blend == arm_blend_e::interpolated, out.data() + out_idx);
      out_idx += nb;
      in_idx = bi;
      m_mu = mu;
      m_in_needed = needed;
      if (starved)
      {
        break;
      }
    }
    }

    // The delay line is the state the next call's prologue reads; only its
    // tail matters, so only the tail is pushed.
    detail::sync_delay_tail(m_delay, in, pushed, in_idx, taps);

    return {in_idx, out_idx};
  }

  aligned_buffer_t<TapT> m_bank_rev;
  aligned_buffer_t<TapT> m_diff_rev;
  // The same two banks with every tap stored twice, which is the layout the
  // block kernel needs; see resamp_arb_block_impl for why it earns the extra
  // memory.
  aligned_buffer_t<TapT> m_bank_dup;
  aligned_buffer_t<TapT> m_diff_dup;
  mirrored_delay_t<SampleT, std::dynamic_extent> m_delay;
  double m_rate = 1.0;
  double m_step = 1.0;
  double m_mu = 0.0;
  arm_blend_e m_blend = arm_blend_e::interpolated;
  std::size_t m_num_arms = 64;
  std::size_t m_taps_per_arm = 16;
  std::size_t m_in_needed = 1;
  bool m_valid = false;

  // Where the next output sits: its newest input is m_in_needed samples past
  // the last one consumed, at accumulator phase m_mu.
  [[nodiscard]] auto next_output_position() const noexcept -> sample_pos_t
  {
    const int64_t newest = m_consumed - 1 + static_cast<int64_t>(m_in_needed);
    return sample_pos_t::make(newest, m_mu - group_delay());
  }

  struct rate_change_t
  {
    int64_t out = 0;
    sample_pos_t pos{};
    double step_before = 1.0;
  };

  int64_t m_consumed = 0;
  int64_t m_produced = 0;
  std::array<rate_change_t, RATE_HISTORY> m_changes{};
  std::size_t m_num_changes = 0;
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
