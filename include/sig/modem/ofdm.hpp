// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/types.hpp"
#include "sig/fft/fft_plan.hpp"
#include "sig/fft/fft_util.hpp"

namespace sig
{

enum class subcarrier_e : uint8_t
{
  null_guard = 0,
  pilot,
  data,
};

#if SIG_HOSTED

// Cyclic-Prefix OFDM (CP-OFDM) Carrier Allocation & Transceiver.
//
// Subcarriers are specified in natural DC-centered logical indices [0 .. n_fft - 1]
// corresponding to [-n_fft/2 .. +n_fft/2 - 1] (fft_shifted layout), with DC at
// `n_fft / 2` nulled automatically by `make_standard_ofdm_map()`.
//
// Receiver performs comb-pilot LS estimation + piecewise linear complex channel
// interpolation across all active subcarriers + 1-tap MMSE / ZF equalization,
// executing with zero dynamic allocations in `modulate_symbol()` / `demodulate_symbol()`.
template <real_sample_c T = float>
class ofdm_transceiver_t
{
public:
  using complex_t = std::complex<T>;

  ofdm_transceiver_t() noexcept = default;

  // Build a symmetric WLAN/DVB-style carrier layout with edge guards, nulled DC,
  // and evenly spaced BPSK pilot comb subcarriers.
  ofdm_transceiver_t(
      std::size_t n_fft,
      std::size_t cp_len,
      std::size_t guard_band_each_side = 6,
      std::size_t pilot_spacing = 8) noexcept
  {
    sig::detail::check_constructor_settings(configure_standard(n_fft, cp_len, guard_band_each_side, pilot_spacing));
  }

  [[nodiscard]] auto configure_standard(
      std::size_t n_fft,
      std::size_t cp_len,
      std::size_t guard_band_each_side = 6,
      std::size_t pilot_spacing = 8) noexcept -> result_t<void>
  {
    if (n_fft < 8 || (n_fft & 1U) != 0U || guard_band_each_side * 2 + 4 >= n_fft || pilot_spacing < 2)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    std::vector<subcarrier_e> map(n_fft, subcarrier_e::null_guard);
    const std::size_t dc = n_fft / 2;
    const std::size_t lo = guard_band_each_side;
    const std::size_t hi = n_fft - guard_band_each_side - 1;

    for (std::size_t k = lo; k <= hi; ++k)
    {
      if (k == dc)
      {
        continue;
      }
      if (((k - lo) % pilot_spacing) == 0 || k == hi)
      {
        map[k] = subcarrier_e::pilot;
      }
      else
      {
        map[k] = subcarrier_e::data;
      }
    }
    return configure(n_fft, cp_len, map);
  }

  [[nodiscard]] auto configure(
      std::size_t n_fft,
      std::size_t cp_len,
      std::span<const subcarrier_e> shifted_carrier_map) noexcept -> result_t<void>
  {
    m_valid = false;
    if (n_fft < 4 || cp_len >= n_fft || shifted_carrier_map.size() != n_fft)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    if (const auto r = m_fft.configure(n_fft); !r)
    {
      return r;
    }

    m_n_fft = n_fft;
    m_cp_len = cp_len;
    m_data_indices.clear();
    m_pilot_indices.clear();

    for (std::size_t k = 0; k < n_fft; ++k)
    {
      if (shifted_carrier_map[k] == subcarrier_e::data)
      {
        m_data_indices.push_back(k);
      }
      else if (shifted_carrier_map[k] == subcarrier_e::pilot)
      {
        m_pilot_indices.push_back(k);
      }
    }

    if (m_data_indices.empty())
    {
      return std::unexpected(error_e::invalid_argument);
    }

    // Deterministic LFSR BPSK pilot sequence (+/-1) lowers PAPR vs all-+1 pilots.
    m_pilot_values.resize(m_pilot_indices.size());
    uint32_t lfsr = 0x7FU;
    for (std::size_t i = 0; i < m_pilot_indices.size(); ++i)
    {
      const uint32_t bit = ((lfsr >> 6U) ^ (lfsr >> 5U)) & 1U;
      lfsr = ((lfsr << 1U) | bit) & 0x7FU;
      m_pilot_values[i] = (bit == 0U) ? complex_t{T{1}, T{0}} : complex_t{T{-1}, T{0}};
    }

    if (!m_grid_shifted.resize(n_fft) ||
        !m_grid_raw.resize(n_fft) ||
        !m_time_sym.resize(n_fft) ||
        !m_chan_est.resize(n_fft, {T{1}, T{0}}))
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

  [[nodiscard]] auto fft_size() const noexcept -> std::size_t
  {
    return m_n_fft;
  }

  [[nodiscard]] auto cp_size() const noexcept -> std::size_t
  {
    return m_cp_len;
  }

  [[nodiscard]] auto symbol_samples() const noexcept -> std::size_t
  {
    return m_n_fft + m_cp_len;
  }

  [[nodiscard]] auto num_data_carriers() const noexcept -> std::size_t
  {
    return m_data_indices.size();
  }

  [[nodiscard]] auto num_pilot_carriers() const noexcept -> std::size_t
  {
    return m_pilot_indices.size();
  }

  // Modulate 1 OFDM symbol: `data_in` length == num_data_carriers(),
  // `tx_iq_out` length == symbol_samples() (cp_len + n_fft). Zero heap allocations.
  auto modulate_symbol(
      std::span<const complex_t> data_in,
      std::span<complex_t> tx_iq_out) noexcept -> result_t<void>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (data_in.size() < m_data_indices.size() || tx_iq_out.size() < symbol_samples())
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    m_grid_shifted.fill({T{0}, T{0}});
    for (std::size_t i = 0; i < m_pilot_indices.size(); ++i)
    {
      m_grid_shifted[m_pilot_indices[i]] = m_pilot_values[i];
    }
    for (std::size_t i = 0; i < m_data_indices.size(); ++i)
    {
      m_grid_shifted[m_data_indices[i]] = data_in[i];
    }

    ifft_shift<complex_t>(m_grid_shifted.span(), m_grid_raw.span());
    if (const auto r = m_fft.inverse(m_grid_raw.span(), m_time_sym.span(), fft_norm_e::ortho); !r)
    {
      return r;
    }

    // Prepend Cyclic Prefix from the tail of m_time_sym.
    std::copy_n(m_time_sym.data() + (m_n_fft - m_cp_len), m_cp_len, tx_iq_out.data());
    std::copy_n(m_time_sym.data(), m_n_fft, tx_iq_out.data() + m_cp_len);
    return {};
  }

  // Batch modulate `num_syms = data_in.size() / num_data_carriers()` OFDM symbols.
  auto modulate(
      std::span<const complex_t> data_in,
      std::span<complex_t> tx_iq_out) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t d_per_sym = m_data_indices.size();
    const std::size_t s_len = symbol_samples();
    const std::size_t num_syms = data_in.size() / d_per_sym;
    if (tx_iq_out.size() < num_syms * s_len)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    for (std::size_t s = 0; s < num_syms; ++s)
    {
      if (const auto r = modulate_symbol(data_in.subspan(s * d_per_sym, d_per_sym),
                                         tx_iq_out.subspan(s * s_len, s_len));
          !r)
      {
        return std::unexpected(r.error());
      }
    }
    return num_syms * s_len;
  }

  // Demodulate and pilot-equalize 1 CP-OFDM symbol (`rx_iq_in` length == symbol_samples())
  // into `data_out` (length == num_data_carriers()) using 1-tap MMSE regularization `noise_var`.
  auto demodulate_symbol(
      std::span<const complex_t> rx_iq_in,
      std::span<complex_t> data_out,
      T noise_var = T{1e-6}) noexcept -> result_t<void>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (rx_iq_in.size() < symbol_samples() || data_out.size() < m_data_indices.size())
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    // Strip CP and transform into frequency domain.
    const auto active_td = rx_iq_in.subspan(m_cp_len, m_n_fft);
    if (const auto r = m_fft.forward(active_td, m_grid_raw.span(), fft_norm_e::ortho); !r)
    {
      return r;
    }
    fft_shift<complex_t>(m_grid_raw.span(), m_grid_shifted.span());

    if (!m_pilot_indices.empty())
    {
      estimate_channel_from_pilots();
      const T reg = std::max(noise_var, T{1e-10});
      for (std::size_t i = 0; i < m_data_indices.size(); ++i)
      {
        const std::size_t k = m_data_indices[i];
        const auto h = m_chan_est[k];
        const auto y = m_grid_shifted[k];
        const T h_mag2 = h.real() * h.real() + h.imag() * h.imag();
        const T inv_den = T{1} / (h_mag2 + reg);
        // conj(h) * y / (|h|^2 + noise_var)
        data_out[i] = {(h.real() * y.real() + h.imag() * y.imag()) * inv_den,
                       (h.real() * y.imag() - h.imag() * y.real()) * inv_den};
      }
    }
    else
    {
      for (std::size_t i = 0; i < m_data_indices.size(); ++i)
      {
        data_out[i] = m_grid_shifted[m_data_indices[i]];
      }
    }
    return {};
  }

  auto demodulate(
      std::span<const complex_t> rx_iq_in,
      std::span<complex_t> data_out,
      T noise_var = T{1e-6}) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t d_per_sym = m_data_indices.size();
    const std::size_t s_len = symbol_samples();
    const std::size_t num_syms = rx_iq_in.size() / s_len;
    if (data_out.size() < num_syms * d_per_sym)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    for (std::size_t s = 0; s < num_syms; ++s)
    {
      if (const auto r = demodulate_symbol(rx_iq_in.subspan(s * s_len, s_len),
                                           data_out.subspan(s * d_per_sym, d_per_sym),
                                           noise_var);
          !r)
      {
        return std::unexpected(r.error());
      }
    }
    return num_syms * d_per_sym;
  }

  [[nodiscard]] auto last_channel_estimate() const noexcept -> std::span<const complex_t>
  {
    return m_chan_est.span();
  }

private:
  auto estimate_channel_from_pilots() noexcept -> void
  {
    const std::size_t np = m_pilot_indices.size();
    for (std::size_t p = 0; p < np; ++p)
    {
      const std::size_t k = m_pilot_indices[p];
      // Pilots are unit-magnitude BPSK (+/-1), so Y[k] / P[k] == Y[k] * conj(P[k]).
      m_chan_est[k] = m_grid_shifted[k] * std::conj(m_pilot_values[p]);
    }

    // Hold constant outside outermost pilots.
    for (std::size_t k = 0; k < m_pilot_indices.front(); ++k)
    {
      m_chan_est[k] = m_chan_est[m_pilot_indices.front()];
    }
    for (std::size_t k = m_pilot_indices.back() + 1; k < m_n_fft; ++k)
    {
      m_chan_est[k] = m_chan_est[m_pilot_indices.back()];
    }

    // Piecewise linear interpolation across each pilot interval [k0, k1].
    for (std::size_t p = 0; p + 1 < np; ++p)
    {
      const std::size_t k0 = m_pilot_indices[p];
      const std::size_t k1 = m_pilot_indices[p + 1];
      const auto h0 = m_chan_est[k0];
      const auto dh = m_chan_est[k1] - h0;
      const T inv_span = T{1} / static_cast<T>(k1 - k0);
      for (std::size_t k = k0 + 1; k < k1; ++k)
      {
        const T alpha = static_cast<T>(k - k0) * inv_span;
        m_chan_est[k] = h0 + dh * alpha;
      }
    }
  }

  std::size_t m_n_fft = 0;
  std::size_t m_cp_len = 0;
  bool m_valid = false;

  fft_plan_t<T> m_fft;
  std::vector<std::size_t> m_data_indices;
  std::vector<std::size_t> m_pilot_indices;
  std::vector<complex_t> m_pilot_values;

  aligned_buffer_t<complex_t> m_grid_shifted;
  aligned_buffer_t<complex_t> m_grid_raw;
  aligned_buffer_t<complex_t> m_time_sym;
  aligned_buffer_t<complex_t> m_chan_est;
};

#endif // SIG_HOSTED

} // namespace sig
