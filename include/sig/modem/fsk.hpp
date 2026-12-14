// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/filter/fir.hpp"
#include "sig/filter/fir_design.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

#if SIG_HOSTED

// Continuous-Phase FSK / GFSK / MSK / GMSK baseband modulator.
//
// - Binary CPFSK / MSK: set `modulation_index = 0.5`, `gaussian_bt = 0.0` (rectangular pulse).
// - GMSK (GSM BT=0.3, AIS BT=0.4): set `modulation_index = 0.5`, `gaussian_bt = 0.3` or `0.4`.
// - Bluetooth GFSK: set `modulation_index = 0.32..0.5`, `gaussian_bt = 0.5`.
//
// Bit 0 maps to -1 (-pi*h rad/symbol), bit 1 maps to +1 (+pi*h rad/symbol).
// Wait: to keep sign alignment with LLR convention (bit 0 -> +LLR, bit 1 -> -LLR),
// we map bit 0 -> +1 (+pi*h rad/symbol) and bit 1 -> -1 (-pi*h rad/symbol)!
template <real_sample_c T = float>
class gfsk_modulator_t
{
public:
  gfsk_modulator_t() noexcept = default;

  gfsk_modulator_t(
      std::size_t samples_per_symbol,
      double modulation_index = 0.5,
      double gaussian_bt = 0.5,
      std::size_t pulse_symbol_span = 4) noexcept
  {
    sig::detail::check_constructor_settings(configure(samples_per_symbol, modulation_index, gaussian_bt, pulse_symbol_span));
  }

  [[nodiscard]] auto configure(
      std::size_t samples_per_symbol,
      double modulation_index = 0.5,
      double gaussian_bt = 0.5,
      std::size_t pulse_symbol_span = 4) noexcept -> result_t<void>
  {
    m_valid = false;
    if (samples_per_symbol < 2 || modulation_index <= 0.0 || pulse_symbol_span < 1)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    m_sps = samples_per_symbol;
    m_mod_index = static_cast<T>(modulation_index);
    m_use_gaussian = gaussian_bt > 0.0;

    if (m_use_gaussian)
    {
      // Convolve rectangular NRZ symbol pulse of width `sps` with Gaussian impulse response
      // so total phase integrated over 1 symbol equals +/- pi * modulation_index.
      const std::size_t g_len = (pulse_symbol_span * samples_per_symbol) | std::size_t{1};
      aligned_buffer_t<T> g_taps(g_len);
      if (g_taps.empty() || !fill_gaussian<T>(g_taps.span(), static_cast<double>(samples_per_symbol), gaussian_bt))
      {
        return std::unexpected(error_e::out_of_memory);
      }
      if (const auto r = m_pulse_fir.configure(g_taps.span()); !r)
      {
        return r;
      }
    }

    // Peak angular step per sample for unit NRZ (+1): pi * h / sps radians/sample.
    m_phase_gain = static_cast<T>(PI<double> * modulation_index / static_cast<double>(samples_per_symbol));
    // The same step in 2^-32 turns, for the float path's phase accumulator.
    m_turns_scale = static_cast<float>(modulation_index / (2.0 * static_cast<double>(samples_per_symbol)) * 4294967296.0);
    reset();
    m_valid = true;
    return {};
  }

  auto reset() noexcept -> void
  {
    m_phase = T{0};
    m_turns = 0;
    m_pulse_fir.reset();
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto samples_per_symbol() const noexcept -> std::size_t
  {
    return m_sps;
  }

  // Modulate unpacked 0/1 bits into `bits_in.size() * samples_per_symbol()` constant-envelope IQ samples.
  auto modulate_bits(
      std::span<const uint8_t> bits_in,
      std::span<std::complex<T>> iq_out) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t total_samples = bits_in.size() * m_sps;
    if (iq_out.size() < total_samples)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    if constexpr (std::is_same_v<T, float>)
    {
      // A block at a time: the NRZ samples, the Gaussian pulse by the block
      // FIR kernel, then the phase accumulated and turned into IQ by the FM
      // modulator's kernel (simd::fm_modulate) on a 32-bit turn count. Sample
      // by sample, through a scalar FIR step, a float phase wrap and a
      // sincos, it took 200 cycles a sample on a Cortex-A53.
      constexpr std::size_t BLOCK = 512;
      alignas(64) float nrz[BLOCK];
      alignas(64) float shaped[BLOCK];
      for (std::size_t done = 0; done < total_samples; done += BLOCK)
      {
        const std::size_t n = std::min(BLOCK, total_samples - done);
        std::size_t bit = done / m_sps;
        std::size_t sub = done % m_sps;
        for (std::size_t k = 0; k < n; ++k)
        {
          // Bit 0 -> +1 (+deviation), Bit 1 -> -1 (-deviation).
          nrz[k] = (bits_in[bit] & 1U) == 0U ? 1.0F : -1.0F;
          if (++sub == m_sps)
          {
            sub = 0;
            ++bit;
          }
        }
        const float* msg = nrz;
        if (m_use_gaussian)
        {
          (void)m_pulse_fir.process(std::span<const float>(nrz, n), std::span<float>(shaped, n));
          msg = shaped;
        }
        simd::fm_modulate(std::span<const float>(msg, n), m_turns_scale, m_turns, iq_out.subspan(done, n));
      }
      return total_samples;
    }

    std::size_t idx = 0;
    for (const uint8_t bit : bits_in)
    {
      // Bit 0 -> +1 (+deviation), Bit 1 -> -1 (-deviation).
      const T nrz = (bit & 1U) == 0U ? T{1} : T{-1};
      for (std::size_t k = 0; k < m_sps; ++k)
      {
        const T shaped = m_use_gaussian ? m_pulse_fir.step(nrz) : nrz;
        m_phase = wrap_phase_pi(m_phase + m_phase_gain * shaped);
        const auto sc = fast_sincos(m_phase);
        iq_out[idx++] = {sc.cos, sc.sin};
      }
    }
    return total_samples;
  }

private:
  std::size_t m_sps = 4;
  T m_mod_index = T{0.5};
  T m_phase_gain = T{0};
  T m_phase = T{0};
  float m_turns_scale = 0.0F;
  uint32_t m_turns = 0;
  bool m_use_gaussian = true;
  bool m_valid = false;

  fir_t<T, T> m_pulse_fir;
};

// Non-coherent Quadrature FM-Discriminator + Integrate-and-Dump FSK / GFSK / GMSK Demodulator.
//
// Computes instantaneous phase difference dphi[n] = arg(z[n] * conj(z[n - 1]))
// across each `samples_per_symbol` symbol interval, compensating any group delay
// introduced by TX Gaussian pulse shaping when `symbol_delay` is provided.
template <real_sample_c T = float>
class gfsk_demodulator_t
{
public:
  gfsk_demodulator_t() noexcept = default;

  explicit gfsk_demodulator_t(std::size_t samples_per_symbol, double modulation_index = 0.5) noexcept
  {
    sig::detail::check_constructor_settings(configure(samples_per_symbol, modulation_index));
  }

  [[nodiscard]] auto configure(std::size_t samples_per_symbol, double modulation_index = 0.5) noexcept -> result_t<void>
  {
    if (samples_per_symbol < 2 || modulation_index <= 0.0)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    m_sps = samples_per_symbol;
    m_expected_dphi = static_cast<T>(PI<double> * modulation_index);
    reset();
    m_valid = true;
    return {};
  }

  auto reset() noexcept -> void
  {
    m_prev = {T{1}, T{0}};
    m_has_prev = false;
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  // Demodulate symbol-aligned IQ (`rx_iq.size() / sps` symbols) into soft metrics
  // (positive -> bit 0, negative -> bit 1) with zero heap allocations.
  auto demodulate_soft(
      std::span<const std::complex<T>> rx_iq,
      std::span<T> soft_out) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t num_syms = rx_iq.size() / m_sps;
    if (soft_out.size() < num_syms)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    const T norm = T{1} / m_expected_dphi;
    for (std::size_t s = 0; s < num_syms; ++s)
    {
      T phase_acc = T{0};
      for (std::size_t k = 0; k < m_sps; ++k)
      {
        const auto cur = rx_iq[s * m_sps + k];
        if (m_has_prev)
        {
          const T re = cur.real() * m_prev.real() + cur.imag() * m_prev.imag();
          const T im = cur.imag() * m_prev.real() - cur.real() * m_prev.imag();
          phase_acc += fast_atan2(im, re);
        }
        m_prev = cur;
        m_has_prev = true;
      }
      soft_out[s] = phase_acc * norm;
    }
    return num_syms;
  }

  auto demodulate_hard(
      std::span<const std::complex<T>> rx_iq,
      std::span<uint8_t> bits_out) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t num_syms = rx_iq.size() / m_sps;
    if (bits_out.size() < num_syms)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    for (std::size_t s = 0; s < num_syms; ++s)
    {
      T metric = T{0};
      (void)demodulate_soft(rx_iq.subspan(s * m_sps, m_sps), std::span<T>{&metric, 1});
      bits_out[s] = metric < T{0} ? uint8_t{1} : uint8_t{0};
    }
    return num_syms;
  }

private:
  std::size_t m_sps = 4;
  T m_expected_dphi = HALF_PI<T>;
  std::complex<T> m_prev{T{1}, T{0}};
  bool m_has_prev = false;
  bool m_valid = false;
};

#endif // SIG_HOSTED

} // namespace sig
