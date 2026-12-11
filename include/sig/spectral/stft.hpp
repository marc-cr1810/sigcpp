// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/types.hpp"
#include "sig/core/window.hpp"
#include "sig/fft/fft_plan.hpp"
#include "sig/fft/rfft_plan.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

// Check the Nonzero Overlap-Add (NOLA) reconstruction condition:
// min_n sum_m w^2[n - m * hop_len] > tol across one steady-state hop period.
template <real_sample_c T>
[[nodiscard]] constexpr auto check_nola(
    std::span<const T> window,
    std::size_t hop_len,
    T tol = T{1e-7}) noexcept -> bool
{
  const std::size_t win_len = window.size();
  if (win_len == 0 || hop_len == 0 || hop_len > win_len)
  {
    return false;
  }
  for (std::size_t r = 0; r < hop_len; ++r)
  {
    double acc = 0.0;
    for (std::size_t idx = r; idx < win_len; idx += hop_len)
    {
      const double w = static_cast<double>(window[idx]);
      acc += w * w;
    }
    if (acc <= static_cast<double>(tol))
    {
      return false;
    }
  }
  return true;
}

#if SIG_HOSTED

struct stft_options_t
{
  std::size_t win_len = 256;
  std::size_t hop_len = 128;
  std::size_t n_fft = 256; // >= win_len (0 selects win_len)
  window_e window = window_e::hann;
  window_symmetry_e symmetry = window_symmetry_e::periodic;
  double window_param = 8.6;
};

// Short-Time Fourier Transform analyzer.
//
// For real SampleT, computes one-sided RFFT spectra of width (n_fft / 2 + 1).
// For complex SampleT, computes full two-sided FFT spectra of width n_fft.
// All window and transform workspace is allocated once in configure().
template <sample_c SampleT = std::complex<float>>
class stft_t
{
public:
  using real_t = real_of_t<SampleT>;
  using complex_t = std::complex<real_t>;

  stft_t() noexcept = default;

  explicit stft_t(const stft_options_t& opts) noexcept
  {
    sig::detail::check_constructor_settings(configure(opts));
  }

  [[nodiscard]] auto configure(const stft_options_t& opts) noexcept -> result_t<void>
  {
    m_valid = false;
    const std::size_t n_fft = (opts.n_fft == 0) ? opts.win_len : opts.n_fft;
    if (opts.win_len == 0 || opts.hop_len == 0 || n_fft < opts.win_len)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    m_win_len = opts.win_len;
    m_hop_len = opts.hop_len;
    m_n_fft = n_fft;
    m_bins = complex_sample_c<SampleT> ? n_fft : (n_fft / 2 + 1);

    if (!m_window.resize(m_win_len) || !m_frame_buf.resize(m_n_fft))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    fill_window<real_t>(m_window.span(), opts.window, opts.symmetry, static_cast<real_t>(opts.window_param));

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

  [[nodiscard]] auto window_size() const noexcept -> std::size_t
  {
    return m_win_len;
  }

  [[nodiscard]] auto hop_size() const noexcept -> std::size_t
  {
    return m_hop_len;
  }

  [[nodiscard]] auto fft_size() const noexcept -> std::size_t
  {
    return m_n_fft;
  }

  [[nodiscard]] auto num_bins() const noexcept -> std::size_t
  {
    return m_bins;
  }

  [[nodiscard]] auto window() const noexcept -> std::span<const real_t>
  {
    return m_window.span();
  }

  // Number of complete frames contained in `signal_len` samples.
  [[nodiscard]] auto num_frames(std::size_t signal_len) const noexcept -> std::size_t
  {
    if (!m_valid || signal_len < m_win_len)
    {
      return 0;
    }
    return 1 + (signal_len - m_win_len) / m_hop_len;
  }

  // Transform a single `win_len`-sample frame into `num_bins()` complex spectrum bins (0 heap allocs).
  auto analyze_frame(
      std::span<const SampleT> frame_in,
      std::span<complex_t> spectrum_out) noexcept -> result_t<void>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (frame_in.size() < m_win_len || spectrum_out.size() < m_bins)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    if constexpr (std::is_same_v<real_t, float>)
    {
      simd::apply_window(frame_in.subspan(0, m_win_len), m_window.span(), m_frame_buf.span().subspan(0, m_win_len));
    }
    else
    {
      for (std::size_t i = 0; i < m_win_len; ++i)
      {
        m_frame_buf[i] = frame_in[i] * m_window[i];
      }
    }

    for (std::size_t i = m_win_len; i < m_n_fft; ++i)
    {
      m_frame_buf[i] = SampleT{};
    }

    if constexpr (complex_sample_c<SampleT>)
    {
      return m_cfft.forward(m_frame_buf.span(), spectrum_out.subspan(0, m_bins), fft_norm_e::none);
    }
    else
    {
      return m_rfft.forward(m_frame_buf.span(), spectrum_out.subspan(0, m_bins), fft_norm_e::none);
    }
  }

  // Batch STFT writing row-major `[frame][bin]` spectra into `spectrogram_out`.
  // Returns the number of frames produced.
  auto analyze(
      std::span<const SampleT> signal,
      std::span<complex_t> spectrogram_out) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t frames = num_frames(signal.size());
    if (spectrogram_out.size() < frames * m_bins)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    for (std::size_t f = 0; f < frames; ++f)
    {
      const auto r = analyze_frame(signal.subspan(f * m_hop_len, m_win_len),
                                   spectrogram_out.subspan(f * m_bins, m_bins));
      if (!r)
      {
        return std::unexpected(r.error());
      }
    }
    return frames;
  }

private:
  std::size_t m_win_len = 0;
  std::size_t m_hop_len = 0;
  std::size_t m_n_fft = 0;
  std::size_t m_bins = 0;
  bool m_valid = false;

  aligned_buffer_t<real_t> m_window;
  aligned_buffer_t<SampleT> m_frame_buf;
  fft_plan_t<real_t> m_cfft;
  rfft_plan_t<real_t> m_rfft;
};

// Inverse Short-Time Fourier Transform via Dual-Window Weighted Overlap-Add:
// x_hat[n] = (sum_m w[n - m*H] * y_m[n - m*H]) / (sum_m w^2[n - m*H]).
template <sample_c SampleT = std::complex<float>>
class istft_t
{
public:
  using real_t = real_of_t<SampleT>;
  using complex_t = std::complex<real_t>;

  istft_t() noexcept = default;

  explicit istft_t(const stft_options_t& opts) noexcept
  {
    sig::detail::check_constructor_settings(configure(opts));
  }

  [[nodiscard]] auto configure(const stft_options_t& opts) noexcept -> result_t<void>
  {
    m_valid = false;
    const std::size_t n_fft = (opts.n_fft == 0) ? opts.win_len : opts.n_fft;
    if (opts.win_len == 0 || opts.hop_len == 0 || n_fft < opts.win_len)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    m_win_len = opts.win_len;
    m_hop_len = opts.hop_len;
    m_n_fft = n_fft;
    m_bins = complex_sample_c<SampleT> ? n_fft : (n_fft / 2 + 1);

    if (!m_window.resize(m_win_len) || !m_frame_buf.resize(m_n_fft))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    fill_window<real_t>(m_window.span(), opts.window, opts.symmetry, static_cast<real_t>(opts.window_param));

    if (!check_nola<real_t>(m_window.span(), m_hop_len))
    {
      return std::unexpected(error_e::invalid_argument);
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

  [[nodiscard]] auto output_length(std::size_t num_frames) const noexcept -> std::size_t
  {
    if (!m_valid || num_frames == 0)
    {
      return 0;
    }
    return m_win_len + (num_frames - 1) * m_hop_len;
  }

  // Synthesize `num_frames` STFT spectra into `signal_out`, using `norm_scratch`
  // of length >= output_length(num_frames) to accumulate window-squared weights (0 heap allocs).
  auto synthesize(
      std::span<const complex_t> spectrogram_in,
      std::size_t num_frames,
      std::span<SampleT> signal_out,
      std::span<real_t> norm_scratch) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (num_frames == 0)
    {
      return std::size_t{0};
    }
    const std::size_t out_len = output_length(num_frames);
    if (spectrogram_in.size() < num_frames * m_bins || signal_out.size() < out_len || norm_scratch.size() < out_len)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    std::fill_n(signal_out.data(), out_len, SampleT{});
    std::fill_n(norm_scratch.data(), out_len, real_t{0});

    for (std::size_t f = 0; f < num_frames; ++f)
    {
      const auto spec = spectrogram_in.subspan(f * m_bins, m_bins);
      if constexpr (complex_sample_c<SampleT>)
      {
        if (const auto r = m_cfft.inverse(spec, m_frame_buf.span(), fft_norm_e::backward); !r)
        {
          return std::unexpected(r.error());
        }
      }
      else
      {
        if (const auto r = m_rfft.inverse(spec, m_frame_buf.span(), fft_norm_e::backward); !r)
        {
          return std::unexpected(r.error());
        }
      }

      const std::size_t base = f * m_hop_len;
      for (std::size_t i = 0; i < m_win_len; ++i)
      {
        const real_t w = m_window[i];
        signal_out[base + i] += m_frame_buf[i] * w;
        norm_scratch[base + i] += w * w;
      }
    }

    constexpr real_t EPS = real_t{1e-12};
    for (std::size_t n = 0; n < out_len; ++n)
    {
      if (norm_scratch[n] > EPS)
      {
        signal_out[n] /= norm_scratch[n];
      }
    }
    return out_len;
  }

private:
  std::size_t m_win_len = 0;
  std::size_t m_hop_len = 0;
  std::size_t m_n_fft = 0;
  std::size_t m_bins = 0;
  bool m_valid = false;

  aligned_buffer_t<real_t> m_window;
  aligned_buffer_t<SampleT> m_frame_buf;
  fft_plan_t<real_t> m_cfft;
  rfft_plan_t<real_t> m_rfft;
};

#endif // SIG_HOSTED

} // namespace sig
