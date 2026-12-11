// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/sample_pos.hpp"
#include "sig/core/types.hpp"
#include "sig/fft/fft_plan.hpp"
#include "sig/filter/fir.hpp"
#include "sig/filter/fir_design.hpp"

namespace sig
{

namespace detail
{

struct cic_reg_t
{
  uint64_t re = 0;
  uint64_t im = 0;
};

} // namespace detail

// Multiplier-free Cascaded Integrator-Comb (CIC / Hogenauer) high-ratio decimator.
//
// Integrator wrap-around MUST execute in exact modular two's-complement integer
// arithmetic (uint64_t casting to int64_t at the comb output): floating-point
// integrators diverge due to rounding drift. Input float/complex<float> samples
// in [-1, +1] are quantized internally to Q1.20 (leaving 43 bits of bit-growth
// headroom -> supports R^Stages up to 2^43, e.g. R = 16384 at Stages = 3) and
// normalized by 1 / R^Stages at output. Freestanding, zero heap.
template <sample_c SampleT, std::size_t Stages = 3>
class cic_decimator_t
{
  static_assert(Stages >= 1 && Stages <= 6, "CIC stage count must be in [1, 6]");

public:
  using real_t = real_of_t<SampleT>;

  constexpr cic_decimator_t() noexcept
  {
    set_factor(1);
  }

  explicit constexpr cic_decimator_t(std::size_t factor) noexcept
  {
    set_factor(factor);
  }

  constexpr auto set_factor(std::size_t factor) noexcept -> void
  {
    m_factor = factor > 0 ? factor : 1;
    double r_pow = 1.0;
    for (std::size_t s = 0; s < Stages; ++s)
    {
      r_pow *= static_cast<double>(m_factor);
    }
    m_out_scale = static_cast<real_t>(1.0 / (SCALE_IN * r_pow));
    reset();
  }

  constexpr auto reset() noexcept -> void
  {
    m_integ.fill({});
    m_comb_prev.fill({});
    m_phase = 0;
  }

  [[nodiscard]] constexpr auto factor() const noexcept -> std::size_t
  {
    return m_factor;
  }

  // Positions, counted from reset(). A CIC of N stages with differential delay
  // 1 is a boxcar of length R convolved N times: N(R - 1) + 1 symmetric taps,
  // so its delay is N(R - 1) / 2 input samples. The phase starts at zero, so
  // input j*R completes output j, which represents input instant
  // j*R - N(R - 1) / 2. Exact at any index.
  [[nodiscard]] constexpr auto group_delay() const noexcept -> double
  {
    return static_cast<double>(Stages) * static_cast<double>(m_factor - 1) / 2.0;
  }

  [[nodiscard]] constexpr auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    return detail::scale_position(out, static_cast<int64_t>(m_factor), 1, -group_delay());
  }

  constexpr auto process(std::span<const SampleT> in, std::span<SampleT> out) noexcept -> io_count_t
  {
    std::size_t produced = 0;
    std::size_t consumed = 0;
    for (const auto& s : in)
    {
      // As for fir_decimator_t: only an input that needs an output slot can
      // stop the loop, so the inputs between kept ones are never dropped.
      if (m_phase == 0 && produced >= out.size())
      {
        break;
      }

      detail::cic_reg_t v = to_reg(s);
      for (std::size_t st = 0; st < Stages; ++st)
      {
        m_integ[st].re += v.re;
        if constexpr (complex_sample_c<SampleT>)
        {
          m_integ[st].im += v.im;
        }
        v = m_integ[st];
      }

      if (m_phase == 0)
      {
        for (std::size_t st = 0; st < Stages; ++st)
        {
          const detail::cic_reg_t prev = m_comb_prev[st];
          m_comb_prev[st] = v;
          v.re -= prev.re;
          if constexpr (complex_sample_c<SampleT>)
          {
            v.im -= prev.im;
          }
        }
        out[produced++] = from_reg(v);
      }

      m_phase = (m_phase + 1 == m_factor) ? 0 : (m_phase + 1);
      ++consumed;
    }
    return {consumed, produced};
  }

private:
  static constexpr double SCALE_IN = 1048576.0; // 2^20

  [[nodiscard]] static SIG_ALWAYS_INLINE constexpr auto to_reg(SampleT s) noexcept -> detail::cic_reg_t
  {
    if constexpr (complex_sample_c<SampleT>)
    {
      const auto ir = static_cast<int64_t>(static_cast<double>(s.real()) * SCALE_IN);
      const auto ii = static_cast<int64_t>(static_cast<double>(s.imag()) * SCALE_IN);
      return {static_cast<uint64_t>(ir), static_cast<uint64_t>(ii)};
    }
    else
    {
      const auto ir = static_cast<int64_t>(static_cast<double>(s) * SCALE_IN);
      return {static_cast<uint64_t>(ir), 0ULL};
    }
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto from_reg(detail::cic_reg_t v) const noexcept -> SampleT
  {
    const real_t r = static_cast<real_t>(static_cast<int64_t>(v.re)) * m_out_scale;
    if constexpr (complex_sample_c<SampleT>)
    {
      const real_t im = static_cast<real_t>(static_cast<int64_t>(v.im)) * m_out_scale;
      return {r, im};
    }
    else
    {
      return r;
    }
  }

  std::array<detail::cic_reg_t, Stages> m_integ{};
  std::array<detail::cic_reg_t, Stages> m_comb_prev{};
  std::size_t m_factor = 1;
  std::size_t m_phase = 0;
  real_t m_out_scale = real_t{1};
};

// Multiplier-free Cascaded Integrator-Comb (CIC) high-ratio interpolator.
// Gain is normalized to unity DC (dividing zero-order-hold comb->integrator gain R^(Stages-1)).
template <sample_c SampleT, std::size_t Stages = 3>
class cic_interpolator_t
{
  static_assert(Stages >= 1 && Stages <= 6, "CIC stage count must be in [1, 6]");

public:
  using real_t = real_of_t<SampleT>;

  constexpr cic_interpolator_t() noexcept
  {
    set_factor(1);
  }

  explicit constexpr cic_interpolator_t(std::size_t factor) noexcept
  {
    set_factor(factor);
  }

  constexpr auto set_factor(std::size_t factor) noexcept -> void
  {
    m_factor = factor > 0 ? factor : 1;
    // Zero-stuffed comb->integrator cascade has DC gain R^(Stages - 1).
    double r_pow = 1.0;
    for (std::size_t s = 1; s < Stages; ++s)
    {
      r_pow *= static_cast<double>(m_factor);
    }
    m_out_scale = static_cast<real_t>(1.0 / (SCALE_IN * r_pow));
    reset();
  }

  constexpr auto reset() noexcept -> void
  {
    m_comb_prev.fill({});
    m_integ.fill({});
  }

  [[nodiscard]] constexpr auto factor() const noexcept -> std::size_t
  {
    return m_factor;
  }

  // Positions, counted from reset(). Combs at the input rate, zero-stuffing and
  // integrators at the output rate make the same N(R - 1) + 1 tap boxcar
  // product running at the output rate, so output j represents input instant
  // (j - N(R - 1) / 2) / R, and group_delay() is N(R - 1) / (2R) input samples.
  // Exact at any index.
  [[nodiscard]] constexpr auto group_delay() const noexcept -> double
  {
    return static_cast<double>(Stages) * static_cast<double>(m_factor - 1) / (2.0 * static_cast<double>(m_factor));
  }

  [[nodiscard]] constexpr auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    return detail::scale_position(out, 1, static_cast<int64_t>(m_factor), -group_delay());
  }

  // At most factor() outputs per input: the pipe sizes buffers by it.
  [[nodiscard]] constexpr auto max_expansion() const noexcept -> std::size_t
  {
    return m_factor;
  }

  constexpr auto process(std::span<const SampleT> in, std::span<SampleT> out) noexcept -> io_count_t
  {
    const std::size_t max_in = std::min(in.size(), out.size() / m_factor);
    for (std::size_t i = 0; i < max_in; ++i)
    {
      detail::cic_reg_t v = to_reg(in[i]);
      for (std::size_t st = 0; st < Stages; ++st)
      {
        const detail::cic_reg_t prev = m_comb_prev[st];
        m_comb_prev[st] = v;
        v.re -= prev.re;
        if constexpr (complex_sample_c<SampleT>)
        {
          v.im -= prev.im;
        }
      }

      for (std::size_t ph = 0; ph < m_factor; ++ph)
      {
        detail::cic_reg_t u = (ph == 0) ? v : detail::cic_reg_t{};
        for (std::size_t st = 0; st < Stages; ++st)
        {
          m_integ[st].re += u.re;
          if constexpr (complex_sample_c<SampleT>)
          {
            m_integ[st].im += u.im;
          }
          u = m_integ[st];
        }
        out[i * m_factor + ph] = from_reg(u);
      }
    }
    return {max_in, max_in * m_factor};
  }

private:
  static constexpr double SCALE_IN = 1048576.0;

  [[nodiscard]] static SIG_ALWAYS_INLINE constexpr auto to_reg(SampleT s) noexcept -> detail::cic_reg_t
  {
    if constexpr (complex_sample_c<SampleT>)
    {
      const auto ir = static_cast<int64_t>(static_cast<double>(s.real()) * SCALE_IN);
      const auto ii = static_cast<int64_t>(static_cast<double>(s.imag()) * SCALE_IN);
      return {static_cast<uint64_t>(ir), static_cast<uint64_t>(ii)};
    }
    else
    {
      const auto ir = static_cast<int64_t>(static_cast<double>(s) * SCALE_IN);
      return {static_cast<uint64_t>(ir), 0ULL};
    }
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto from_reg(detail::cic_reg_t v) const noexcept -> SampleT
  {
    const real_t r = static_cast<real_t>(static_cast<int64_t>(v.re)) * m_out_scale;
    if constexpr (complex_sample_c<SampleT>)
    {
      const real_t im = static_cast<real_t>(static_cast<int64_t>(v.im)) * m_out_scale;
      return {r, im};
    }
    else
    {
      return r;
    }
  }

  std::array<detail::cic_reg_t, Stages> m_comb_prev{};
  std::array<detail::cic_reg_t, Stages> m_integ{};
  std::size_t m_factor = 1;
  real_t m_out_scale = real_t{1};
};

#if SIG_HOSTED

// M-channel critically sampled Uniform DFT Analysis Polyphase Filterbank (PFB) Channelizer.
//
// Splits a wideband complex IQ stream at sample rate `fs` into M simultaneous
// decimated baseband channels (each at rate `fs / M`), with channel `k` centered
// at `f_k = k * (fs / M)` (or negative frequency `(k - M) * (fs / M)` for k > M/2).
// Combines M SIMD polyphase FIR sub-filters with a single M-point inverse FFT,
// performing zero dynamic allocations in `demux_block()` / `process()`.
template <real_sample_c T = float>
class pfb_channelizer_t
{
public:
  using complex_t = std::complex<T>;

  pfb_channelizer_t() noexcept = default;

  explicit pfb_channelizer_t(
      std::size_t num_channels,
      std::size_t taps_per_channel = 12,
      double stopband_atten_db = 80.0) noexcept
  {
    sig::detail::check_constructor_settings(configure(num_channels, taps_per_channel, stopband_atten_db));
  }

  [[nodiscard]] auto configure(
      std::size_t num_channels,
      std::size_t taps_per_channel = 12,
      double stopband_atten_db = 80.0) noexcept -> result_t<void>
  {
    if (num_channels < 2 || taps_per_channel < 2)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    aligned_buffer_t<T> proto(num_channels * taps_per_channel);
    if (proto.empty())
    {
      return std::unexpected(error_e::out_of_memory);
    }
    const double cutoff = 0.45 / static_cast<double>(num_channels);
    const double beta = kaiser_beta(stopband_atten_db);
    if (const auto r = fill_fir_lowpass<T>(proto.span(), cutoff, window_e::kaiser, beta, tap_gain_e::unity); !r)
    {
      return r;
    }
    return configure(num_channels, proto.span());
  }

  [[nodiscard]] auto configure(std::size_t num_channels, std::span<const T> prototype_taps) noexcept -> result_t<void>
  {
    m_valid = false;
    if (num_channels < 2 || prototype_taps.empty())
    {
      return std::unexpected(error_e::invalid_argument);
    }

    m_channels = num_channels;
    m_taps_per_ch = (prototype_taps.size() + num_channels - 1) / num_channels;

    if (const auto r = m_fft.configure(num_channels); !r)
    {
      return r;
    }

    m_arm_stride = detail::fir_blocked_taps_size<complex_t, T>(m_taps_per_ch);
    if (!m_bank_rev.resize(num_channels * m_taps_per_ch, T{0}) ||
        !m_bank_dup.resize(num_channels * m_arm_stride, T{0}) || !m_poly_out.resize(num_channels))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    m_delays.resize(num_channels);
    m_windows.resize(num_channels, nullptr);
    for (std::size_t p = 0; p < num_channels; ++p)
    {
      if (!m_delays[p].configure(m_taps_per_ch))
      {
        return std::unexpected(error_e::out_of_memory);
      }
      auto dst = m_bank_rev.span().subspan(p * m_taps_per_ch, m_taps_per_ch);
      for (std::size_t r = 0; r < m_taps_per_ch; ++r)
      {
        const std::size_t idx = p + r * num_channels;
        dst[m_taps_per_ch - 1 - r] = (idx < prototype_taps.size()) ? prototype_taps[idx] : T{0};
      }
      detail::fill_fir_blocked_taps<complex_t, T>(dst, m_bank_dup.span().subspan(p * m_arm_stride, m_arm_stride));
    }

    m_valid = true;
    return {};
  }

  auto reset() noexcept -> void
  {
    for (auto& d : m_delays)
    {
      d.reset();
    }
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto num_channels() const noexcept -> std::size_t
  {
    return m_channels;
  }

  // Demultiplex one M-sample wideband block `wideband_block` (length == num_channels())
  // into M baseband channel samples `channels_out[0..M-1]` (0 heap allocations).
  auto demux_block(
      std::span<const complex_t> wideband_block,
      std::span<complex_t> channels_out) noexcept -> result_t<void>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (wideband_block.size() < m_channels || channels_out.size() < m_channels)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    // Commutator feeds newest sample wideband_block[M - 1 - p] into branch p:
    // Y_k[m] = sum_{p=0}^{M-1} (sum_{r=0}^{P-1} h[p + r*M] * x[m*M - p - r*M]) * exp(+j*2*pi*k*p/M).
    // One dispatched call for the whole branch bank rather than one per branch.
    // A branch's window is contiguous but each lives in its own delay line, so
    // the kernel takes a pointer per output; recording M pointers costs one
    // store per input sample against the ~35 ns a dispatched dot per branch was
    // costing.
    if constexpr (std::is_same_v<T, float>)
    {
      for (std::size_t p = 0; p < m_channels; ++p)
      {
        m_delays[p].push(wideband_block[m_channels - 1 - p]);
        m_windows[p] = m_delays[p].window().data();
      }
      simd::fir_block_gather_cf32(m_windows.data(), m_bank_dup.data(), m_taps_per_ch, m_channels, m_arm_stride,
                                  m_poly_out.data());
    }
    else
    {
      for (std::size_t p = 0; p < m_channels; ++p)
      {
        m_delays[p].push(wideband_block[m_channels - 1 - p]);
        const auto arm = m_bank_rev.span().subspan(p * m_taps_per_ch, m_taps_per_ch);
        m_poly_out[p] = detail::eval_fir_dot<complex_t, T>(m_delays[p].window(), arm);
      }
    }

    return m_fft.inverse(m_poly_out.span(), channels_out.subspan(0, m_channels), fft_norm_e::none);
  }

  // Demultiplex whole blocks of M wideband samples into row-major
  // `[block][channel]` frames: as many as both spans hold. A trailing partial
  // block is left unconsumed for the next call, so like every block that works
  // in groups this reports what it took, and composes in a pipe; 0 and 0 when
  // not configured.
  auto process(
      std::span<const complex_t> wideband_in,
      std::span<complex_t> frames_out) noexcept -> io_count_t
  {
    if (!m_valid)
    {
      return {};
    }
    const std::size_t blocks = std::min(wideband_in.size() / m_channels, frames_out.size() / m_channels);
    for (std::size_t b = 0; b < blocks; ++b)
    {
      // Cannot fail: configured, and both blocks are exactly M long.
      (void)demux_block(wideband_in.subspan(b * m_channels, m_channels),
                        frames_out.subspan(b * m_channels, m_channels));
    }
    return {blocks * m_channels, blocks * m_channels};
  }

private:
  std::size_t m_channels = 0;
  std::size_t m_taps_per_ch = 0;
  bool m_valid = false;

  fft_plan_t<T> m_fft;
  aligned_buffer_t<T> m_bank_rev;
  aligned_buffer_t<complex_t> m_poly_out;
  // The bank in the block kernel's layout, and one window pointer per branch;
  // fir.hpp's fill_fir_blocked_taps is the one place that layout is produced.
  aligned_buffer_t<T> m_bank_dup;
  std::vector<const complex_t*> m_windows;
  std::size_t m_arm_stride = 0;
  std::vector<mirrored_delay_t<complex_t, std::dynamic_extent>> m_delays;
};

// M-channel Synthesis Polyphase Filterbank Multiplexer (dual of `pfb_channelizer_t`).
//
// Multiplexes M simultaneous narrowband baseband channels (each at `fs / M`) into
// a single wideband complex IQ stream at rate `fs`, placing channel `k` onto
// carrier `f_k = k * (fs / M)`.
template <real_sample_c T = float>
class pfb_synthesizer_t
{
public:
  using complex_t = std::complex<T>;

  pfb_synthesizer_t() noexcept = default;

  explicit pfb_synthesizer_t(
      std::size_t num_channels,
      std::size_t taps_per_channel = 12,
      double stopband_atten_db = 80.0) noexcept
  {
    sig::detail::check_constructor_settings(configure(num_channels, taps_per_channel, stopband_atten_db));
  }

  [[nodiscard]] auto configure(
      std::size_t num_channels,
      std::size_t taps_per_channel = 12,
      double stopband_atten_db = 80.0) noexcept -> result_t<void>
  {
    if (num_channels < 2 || taps_per_channel < 2)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    aligned_buffer_t<T> proto(num_channels * taps_per_channel);
    if (proto.empty())
    {
      return std::unexpected(error_e::out_of_memory);
    }
    const double cutoff = 0.45 / static_cast<double>(num_channels);
    const double beta = kaiser_beta(stopband_atten_db);
    if (const auto r = fill_fir_lowpass<T>(proto.span(), cutoff, window_e::kaiser, beta, tap_gain_e::unity); !r)
    {
      return r;
    }
    return configure(num_channels, proto.span());
  }

  [[nodiscard]] auto configure(std::size_t num_channels, std::span<const T> prototype_taps) noexcept -> result_t<void>
  {
    m_valid = false;
    if (num_channels < 2 || prototype_taps.empty())
    {
      return std::unexpected(error_e::invalid_argument);
    }

    m_channels = num_channels;
    m_taps_per_ch = (prototype_taps.size() + num_channels - 1) / num_channels;

    if (const auto r = m_fft.configure(num_channels); !r)
    {
      return r;
    }
    m_arm_stride = detail::fir_blocked_taps_size<complex_t, T>(m_taps_per_ch);
    if (!m_bank_rev.resize(num_channels * m_taps_per_ch, T{0}) ||
        !m_bank_dup.resize(num_channels * m_arm_stride, T{0}) || !m_ifft_out.resize(num_channels))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    const auto gain = static_cast<T>(num_channels);
    m_delays.resize(num_channels);
    m_windows.resize(num_channels, nullptr);
    for (std::size_t p = 0; p < num_channels; ++p)
    {
      if (!m_delays[p].configure(m_taps_per_ch))
      {
        return std::unexpected(error_e::out_of_memory);
      }
      auto dst = m_bank_rev.span().subspan(p * m_taps_per_ch, m_taps_per_ch);
      for (std::size_t r = 0; r < m_taps_per_ch; ++r)
      {
        const std::size_t idx = p + r * num_channels;
        dst[m_taps_per_ch - 1 - r] = (idx < prototype_taps.size()) ? (prototype_taps[idx] * gain) : T{0};
      }
      detail::fill_fir_blocked_taps<complex_t, T>(dst, m_bank_dup.span().subspan(p * m_arm_stride, m_arm_stride));
    }

    m_valid = true;
    return {};
  }

  auto reset() noexcept -> void
  {
    for (auto& d : m_delays)
    {
      d.reset();
    }
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto num_channels() const noexcept -> std::size_t
  {
    return m_channels;
  }

  // Multiplex M narrowband samples `channels_in[0..M-1]` into M wideband IQ samples `wideband_out[0..M-1]`.
  auto mux_block(
      std::span<const complex_t> channels_in,
      std::span<complex_t> wideband_out) noexcept -> result_t<void>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (channels_in.size() < m_channels || wideband_out.size() < m_channels)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    // Unscaled IFFT turns unit channel phasor X_k into unit-amplitude branch sequence exp(+j*2*pi*k*p/M);
    // each M-scaled polyphase arm has DC gain M * (1/M) = 1.0, yielding unit-amplitude RF carrier output.
    if (const auto r = m_fft.inverse(channels_in.subspan(0, m_channels), m_ifft_out.span(), fft_norm_e::none); !r)
    {
      return r;
    }

    // One dispatched call for the whole branch bank; see the channelizer's
    // process_block for why the kernel takes a pointer per branch.
    if constexpr (std::is_same_v<T, float>)
    {
      for (std::size_t p = 0; p < m_channels; ++p)
      {
        m_delays[p].push(m_ifft_out[p]);
        m_windows[p] = m_delays[p].window().data();
      }
      simd::fir_block_gather_cf32(m_windows.data(), m_bank_dup.data(), m_taps_per_ch, m_channels, m_arm_stride,
                                  wideband_out.data());
    }
    else
    {
      for (std::size_t p = 0; p < m_channels; ++p)
      {
        m_delays[p].push(m_ifft_out[p]);
        const auto arm = m_bank_rev.span().subspan(p * m_taps_per_ch, m_taps_per_ch);
        wideband_out[p] = detail::eval_fir_dot<complex_t, T>(m_delays[p].window(), arm);
      }
    }
    return {};
  }


  // The inverse of pfb_channelizer_t::process: whole row-major
  // `[block][channel]` frames in, M wideband samples per frame out, as many as
  // both spans hold.
  auto process(
      std::span<const complex_t> frames_in,
      std::span<complex_t> wideband_out) noexcept -> io_count_t
  {
    if (!m_valid)
    {
      return {};
    }
    const std::size_t blocks = std::min(frames_in.size() / m_channels, wideband_out.size() / m_channels);
    for (std::size_t b = 0; b < blocks; ++b)
    {
      (void)mux_block(frames_in.subspan(b * m_channels, m_channels), wideband_out.subspan(b * m_channels, m_channels));
    }
    return {blocks * m_channels, blocks * m_channels};
  }
private:
  std::size_t m_channels = 0;
  std::size_t m_taps_per_ch = 0;
  bool m_valid = false;

  fft_plan_t<T> m_fft;
  aligned_buffer_t<T> m_bank_rev;
  // The bank in the block kernel's layout, and one window pointer per branch;
  // fir.hpp's fill_fir_blocked_taps is the one place that layout is produced.
  aligned_buffer_t<T> m_bank_dup;
  std::vector<const complex_t*> m_windows;
  std::size_t m_arm_stride = 0;
  aligned_buffer_t<complex_t> m_ifft_out;
  std::vector<mirrored_delay_t<complex_t, std::dynamic_extent>> m_delays;
};

#endif // SIG_HOSTED

} // namespace sig
