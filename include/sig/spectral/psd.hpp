// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/core/window.hpp"
#include "sig/fft/fft_plan.hpp"
#include "sig/fft/fft_util.hpp"
#include "sig/fft/rfft_plan.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

// Physical normalization for Welch / periodogram estimators:
// - density:  Power Spectral Density in units^2 / Hz (1 / (fs * sum(w^2))).
//             Integrating sum(psd) * (fs / n_fft) equals signal variance.
// - spectrum: Power Spectrum in units^2 (1 / (sum(w))^2).
//             A bin-centered sinusoid reads its exact mean squared power.
enum class psd_scaling_e : uint8_t
{
  density = 0,
  spectrum,
};

enum class psd_detrend_e : uint8_t
{
  none = 0,
  mean,
};

#if SIG_HOSTED

struct welch_options_t
{
  std::size_t segment_len = 1024;
  std::size_t overlap_len = 512; // < segment_len
  std::size_t n_fft = 1024;      // >= segment_len (0 selects segment_len)
  double sample_rate_hz = 1.0;
  window_e window = window_e::hann;
  double window_param = 8.6;
  psd_scaling_e scaling = psd_scaling_e::density;
  psd_detrend_e detrend = psd_detrend_e::none;
  bool fft_shift_complex = true; // DC-center two-sided complex IQ spectra [-fs/2, +fs/2)
};

// Calibrated Welch averaged modified periodogram Power Spectral Density estimator.
//
// - Real SampleT: outputs one-sided PSD of length `n_fft / 2 + 1` covering [0, fs/2],
//   folding negative-frequency energy (+3 dB) onto interior bins (0 < k < n_fft/2).
// - Complex SampleT: outputs two-sided PSD of length `n_fft` covering [-fs/2, fs/2)
//   when `fft_shift_complex` is true (or [0, fs) raw bin order when false).
template <sample_c SampleT = std::complex<float>>
class welch_psd_t
{
public:
  using real_t = real_of_t<SampleT>;
  using complex_t = std::complex<real_t>;

  welch_psd_t() noexcept = default;

  explicit welch_psd_t(const welch_options_t& opts) noexcept
  {
    sig::detail::check_constructor_settings(configure(opts));
  }

  [[nodiscard]] auto configure(const welch_options_t& opts) noexcept -> result_t<void>
  {
    m_valid = false;
    const std::size_t n_fft = (opts.n_fft == 0) ? opts.segment_len : opts.n_fft;
    if (opts.segment_len == 0 || opts.overlap_len >= opts.segment_len || n_fft < opts.segment_len || opts.sample_rate_hz <= 0.0)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    m_seg_len = opts.segment_len;
    m_hop_len = opts.segment_len - opts.overlap_len;
    m_n_fft = n_fft;
    m_bins = complex_sample_c<SampleT> ? n_fft : (n_fft / 2 + 1);
    m_sample_rate = static_cast<real_t>(opts.sample_rate_hz);
    m_scaling = opts.scaling;
    m_detrend = opts.detrend;
    m_shift_complex = opts.fft_shift_complex;

    if (!m_window.resize(m_seg_len) ||
        !m_seg_buf.resize(m_n_fft) ||
        !m_spec_buf.resize(m_bins) ||
        !m_mag_buf.resize(m_bins))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    fill_window<real_t>(m_window.span(), opts.window, window_symmetry_e::periodic, static_cast<real_t>(opts.window_param));

    double w_sum = 0.0;
    double w_sum_sq = 0.0;
    for (std::size_t i = 0; i < m_seg_len; ++i)
    {
      const double w = static_cast<double>(m_window[i]);
      w_sum += w;
      w_sum_sq += w * w;
    }

    if (m_scaling == psd_scaling_e::density)
    {
      m_norm_scale = (w_sum_sq > 0.0) ? static_cast<real_t>(1.0 / (opts.sample_rate_hz * w_sum_sq)) : real_t{1};
    }
    else
    {
      m_norm_scale = (w_sum > 0.0) ? static_cast<real_t>(1.0 / (w_sum * w_sum)) : real_t{1};
    }

    if constexpr (complex_sample_c<SampleT>)
    {
      if (const auto r = m_cfft.configure(m_n_fft); !r)
      {
        return r;
      }
    }
    else
    {
      if (const auto r = m_rfft.configure(m_n_fft); !r)
      {
        return r;
      }
    }

    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto num_bins() const noexcept -> std::size_t
  {
    return m_bins;
  }

  [[nodiscard]] auto fft_size() const noexcept -> std::size_t
  {
    return m_n_fft;
  }

  // Populate bin center frequencies in Hz matching `estimate()` output ordering.
  auto frequencies(std::span<real_t> freq_out) const noexcept -> result_t<void>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (freq_out.size() < m_bins)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    if constexpr (complex_sample_c<SampleT>)
    {
      fft_freqs<real_t>(freq_out.subspan(0, m_bins), m_sample_rate, m_shift_complex);
    }
    else
    {
      rfft_freqs<real_t>(freq_out.subspan(0, m_bins), m_n_fft, m_sample_rate);
    }
    return {};
  }

  // Estimate linear PSD across `signal` with zero heap allocations.
  // Returns the number of averaged Welch segments.
  auto estimate(std::span<const SampleT> signal, std::span<real_t> psd_out) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (signal.size() < m_seg_len || psd_out.size() < m_bins)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    const std::size_t num_segs = 1 + (signal.size() - m_seg_len) / m_hop_len;
    std::fill_n(psd_out.data(), m_bins, real_t{0});

    for (std::size_t seg = 0; seg < num_segs; ++seg)
    {
      const auto src = signal.subspan(seg * m_hop_len, m_seg_len);

      if (m_detrend == psd_detrend_e::mean)
      {
        SampleT mean{};
        for (const auto& s : src)
        {
          mean += s;
        }
        mean /= static_cast<real_t>(m_seg_len);
        for (std::size_t i = 0; i < m_seg_len; ++i)
        {
          m_seg_buf[i] = (src[i] - mean) * m_window[i];
        }
      }
      else
      {
        if constexpr (std::is_same_v<real_t, float>)
        {
          simd::apply_window(src, m_window.span(), m_seg_buf.span().subspan(0, m_seg_len));
        }
        else
        {
          for (std::size_t i = 0; i < m_seg_len; ++i)
          {
            m_seg_buf[i] = src[i] * m_window[i];
          }
        }
      }

      for (std::size_t i = m_seg_len; i < m_n_fft; ++i)
      {
        m_seg_buf[i] = SampleT{};
      }

      if constexpr (complex_sample_c<SampleT>)
      {
        if (const auto r = m_cfft.forward(m_seg_buf.span(), m_spec_buf.span(), fft_norm_e::none); !r)
        {
          return std::unexpected(r.error());
        }
      }
      else
      {
        if (const auto r = m_rfft.forward(m_seg_buf.span(), m_spec_buf.span(), fft_norm_e::none); !r)
        {
          return std::unexpected(r.error());
        }
      }

      if constexpr (std::is_same_v<real_t, float>)
      {
        simd::complex_mag_sq(m_spec_buf.span(), m_mag_buf.span());
        for (std::size_t k = 0; k < m_bins; ++k)
        {
          psd_out[k] += m_mag_buf[k];
        }
      }
      else
      {
        for (std::size_t k = 0; k < m_bins; ++k)
        {
          psd_out[k] += std::norm(m_spec_buf[k]);
        }
      }
    }

    const real_t avg_scale = m_norm_scale / static_cast<real_t>(num_segs);
    for (std::size_t k = 0; k < m_bins; ++k)
    {
      psd_out[k] *= avg_scale;
    }

    if constexpr (!complex_sample_c<SampleT>)
    {
      // Fold negative-frequency energy onto positive interior bins; DC (k = 0)
      // and even-N Nyquist (k = m_n_fft / 2) are unique and stay un-doubled.
      const std::size_t last_interior = ((m_n_fft & 1U) == 0U) ? (m_bins - 1) : m_bins;
      for (std::size_t k = 1; k < last_interior; ++k)
      {
        psd_out[k] *= real_t{2};
      }
    }
    else
    {
      if (m_shift_complex)
      {
        fft_shift(psd_out.subspan(0, m_bins));
      }
    }

    return num_segs;
  }

  // Estimate PSD directly in dB (10 * log10(psd)) with configurable floor_db.
  auto estimate_db(
      std::span<const SampleT> signal,
      std::span<real_t> psd_db_out,
      real_t floor_db = real_t{-200}) noexcept -> result_t<std::size_t>
  {
    const auto res = estimate(signal, psd_db_out);
    if (!res)
    {
      return res;
    }
    for (std::size_t k = 0; k < m_bins; ++k)
    {
      psd_db_out[k] = linear_to_db10(psd_db_out[k], floor_db);
    }
    return res;
  }

private:
  std::size_t m_seg_len = 0;
  std::size_t m_hop_len = 0;
  std::size_t m_n_fft = 0;
  std::size_t m_bins = 0;
  real_t m_sample_rate = real_t{1};
  real_t m_norm_scale = real_t{1};
  psd_scaling_e m_scaling = psd_scaling_e::density;
  psd_detrend_e m_detrend = psd_detrend_e::none;
  bool m_shift_complex = true;
  bool m_valid = false;

  aligned_buffer_t<real_t> m_window;
  aligned_buffer_t<SampleT> m_seg_buf;
  aligned_buffer_t<complex_t> m_spec_buf;
  aligned_buffer_t<real_t> m_mag_buf;
  fft_plan_t<real_t> m_cfft;
  rfft_plan_t<real_t> m_rfft;
};

#endif // SIG_HOSTED

} // namespace sig
