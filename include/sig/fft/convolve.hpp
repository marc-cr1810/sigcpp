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
#include "sig/core/sample_pos.hpp"
#include "sig/core/types.hpp"
#include "sig/fft/fft_plan.hpp"
#include "sig/fft/fft_util.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

#if SIG_HOSTED

// Streaming zero-allocation Overlap-Save fast FIR convolver.
//
// Partitioning continuous input streams into power-of-two FFT blocks of size
// N_fft >= 4 * M_taps reduces large-filter cost from O(M) MACs/sample to
// O(log2(N_fft)) operations/sample while preserving exact linear convolution
// continuity across arbitrarily sized `process()` calls.
template <sample_c SampleT = std::complex<float>>
class fast_convolver_t
{
public:
  using real_t = real_of_t<SampleT>;
  using complex_t = std::complex<real_t>;

  fast_convolver_t() noexcept = default;

  explicit fast_convolver_t(std::span<const SampleT> taps, std::size_t fft_len = 0) noexcept
  {
    sig::detail::check_constructor_settings(configure(taps, fft_len));
  }

  [[nodiscard]] auto configure(std::span<const SampleT> taps, std::size_t fft_len = 0) noexcept -> result_t<void>
  {
    m_valid = false;
    if (taps.empty())
    {
      return std::unexpected(error_e::invalid_size);
    }

    m_num_taps = taps.size();
    const std::size_t min_fft = next_power_of_two(2 * m_num_taps);
    const std::size_t target_fft = (fft_len == 0)
                                       ? std::max<std::size_t>(min_fft, next_power_of_two(4 * m_num_taps))
                                       : next_power_of_two(std::max(fft_len, m_num_taps + 1));

    m_fft_len = target_fft;
    m_step_len = m_fft_len - (m_num_taps - 1);

    if (const auto r = m_fft.configure(m_fft_len); !r)
    {
      return r;
    }

    if (!m_filter_spec.resize(m_fft_len) ||
        !m_time_block.resize(m_fft_len) ||
        !m_freq_block.resize(m_fft_len) ||
        !m_history.resize(m_num_taps - 1 > 0 ? (m_num_taps - 1) : 1))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    if (!m_taps.resize(m_num_taps))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    std::copy(taps.begin(), taps.end(), m_taps.data());
    // A call this short costs less as a direct sum than as one FFT frame:
    // about 2 N log2 N butterflies against M multiply-adds per sample.
    {
      std::size_t lg = 0;
      while ((std::size_t{1} << lg) < m_fft_len)
      {
        ++lg;
      }
      m_direct_max = (2 * m_fft_len * lg) / m_num_taps;
    }

    m_time_block.fill({real_t{0}, real_t{0}});
    for (std::size_t i = 0; i < m_num_taps; ++i)
    {
      if constexpr (complex_sample_c<SampleT>)
      {
        m_time_block[i] = taps[i];
      }
      else
      {
        m_time_block[i] = {taps[i], real_t{0}};
      }
    }

    if (const auto r = m_fft.forward(m_time_block.span(), m_filter_spec.span(), fft_norm_e::none); !r)
    {
      return r;
    }

    // Fold 1 / N_fft inverse scaling into the precomputed filter spectrum once.
    const real_t inv_n = real_t{1} / static_cast<real_t>(m_fft_len);
    for (std::size_t i = 0; i < m_fft_len; ++i)
    {
      m_filter_spec[i] *= inv_n;
    }

    reset();
    m_valid = true;
    return {};
  }

  auto reset() noexcept -> void
  {
    m_history.fill(SampleT{});
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto fft_size() const noexcept -> std::size_t
  {
    return m_fft_len;
  }

  [[nodiscard]] auto num_taps() const noexcept -> std::size_t
  {
    return m_num_taps;
  }

  // Positions, exactly as for fir_t: the convolution is the same linear
  // convolution with no added latency, so output n completes input instant n
  // and represents n - group_delay(). (M - 1) / 2 is exact for the symmetric
  // taps design_fir_* produces and the nominal centre otherwise.
  [[nodiscard]] auto group_delay() const noexcept -> double
  {
    return m_num_taps == 0 ? 0.0 : static_cast<double>(m_num_taps - 1) / 2.0;
  }

  [[nodiscard]] auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    return out - group_delay();
  }

  // Filter `n = min(in.size(), out.size())` samples and return n, or 0 when not
  // configured: the streaming contract of fir_t, so the two are
  // interchangeable, in a pipe or out of it. Each call is cut into FFT frames
  // of up to fft_size() - num_taps() + 1 samples; a call shorter than about
  // 2 N log2 N / M samples is summed directly instead, so small calls do not
  // each pay for a whole frame. The two paths agree to rounding.
  auto process(std::span<const SampleT> in, std::span<SampleT> out) noexcept -> std::size_t
  {
    if (!m_valid)
    {
      return 0;
    }
    const std::size_t total = std::min(in.size(), out.size());
    const std::size_t overlap = m_num_taps - 1;
    std::size_t pos = 0;

    if (total <= m_direct_max)
    {
      direct(in.first(total), out.first(total));
      push_history(in, 0, total);
      return total;
    }

    while (pos < total)
    {
      const std::size_t chunk = std::min(m_step_len, total - pos);

      // Build overlap-save frame: [overlap history | chunk new samples | zero pad].
      for (std::size_t i = 0; i < overlap; ++i)
      {
        m_time_block[i] = to_complex(m_history[i]);
      }
      for (std::size_t i = 0; i < chunk; ++i)
      {
        m_time_block[overlap + i] = to_complex(in[pos + i]);
      }
      for (std::size_t i = overlap + chunk; i < m_fft_len; ++i)
      {
        m_time_block[i] = {real_t{0}, real_t{0}};
      }

      push_history(in, pos, chunk);

      (void)m_fft.forward(m_time_block.span(), m_freq_block.span(), fft_norm_e::none);
      if constexpr (std::is_same_v<real_t, float>)
      {
        simd::complex_mul(m_freq_block.span(), m_filter_spec.span(), m_freq_block.span());
      }
      else
      {
        // Spelled out: std::complex's operator* calls __muldc3.
        for (std::size_t i = 0; i < m_fft_len; ++i)
        {
          m_freq_block[i] = sig::detail::fft_dit::tw_mul(m_freq_block[i], m_filter_spec[i], false);
        }
      }
      (void)m_fft.inverse(m_freq_block.span(), m_time_block.span(), fft_norm_e::none);

      // Discard `overlap` circular-aliased prefix samples; retain `chunk` valid linear outputs.
      for (std::size_t i = 0; i < chunk; ++i)
      {
        if constexpr (complex_sample_c<SampleT>)
        {
          out[pos + i] = m_time_block[overlap + i];
        }
        else
        {
          out[pos + i] = m_time_block[overlap + i].real();
        }
      }

      pos += chunk;
    }

    return total;
  }

private:
  // Advance the overlap history (the last num_taps() - 1 inputs) by
  // in[pos, pos + chunk).
  auto push_history(std::span<const SampleT> in, std::size_t pos, std::size_t chunk) noexcept -> void
  {
    const std::size_t overlap = m_num_taps - 1;
    if (overlap == 0)
    {
      return;
    }
    if (chunk >= overlap)
    {
      std::copy_n(in.data() + pos + chunk - overlap, overlap, m_history.data());
    }
    else
    {
      const std::size_t keep = overlap - chunk;
      std::copy_n(m_history.data() + chunk, keep, m_history.data());
      std::copy_n(in.data() + pos, chunk, m_history.data() + keep);
    }
  }

  // y[i] = sum_j h[j] x[i - j], reading x before this call from the history.
  auto direct(std::span<const SampleT> in, std::span<SampleT> out) const noexcept -> void
  {
    const std::size_t overlap = m_num_taps - 1;
    for (std::size_t i = 0; i < in.size(); ++i)
    {
      SampleT acc{};
      for (std::size_t j = 0; j < m_num_taps; ++j)
      {
        const std::size_t w = overlap + i - j;
        const SampleT x = w < overlap ? m_history[w] : in[w - overlap];
        if constexpr (complex_sample_c<SampleT>)
        {
          // Spelled out: std::complex's operator* calls __mulsc3 / __muldc3.
          acc += sig::detail::fft_dit::tw_mul(m_taps[j], x, false);
        }
        else
        {
          acc += m_taps[j] * x;
        }
      }
      out[i] = acc;
    }
  }

  [[nodiscard]] static constexpr auto to_complex(SampleT x) noexcept -> complex_t
  {
    if constexpr (complex_sample_c<SampleT>)
    {
      return x;
    }
    else
    {
      return {x, real_t{0}};
    }
  }

  std::size_t m_num_taps = 0;
  std::size_t m_fft_len = 0;
  std::size_t m_step_len = 0;
  std::size_t m_direct_max = 0;
  bool m_valid = false;

  fft_plan_t<real_t> m_fft;
  aligned_buffer_t<complex_t> m_filter_spec;
  aligned_buffer_t<complex_t> m_time_block;
  aligned_buffer_t<complex_t> m_freq_block;
  aligned_buffer_t<SampleT> m_history;
  aligned_buffer_t<SampleT> m_taps;
};

// Full linear convolution of length `a.size() + b.size() - 1` via single FFT pass.
template <sample_c SampleT>
[[nodiscard]] auto convolve_fft(
    std::span<const SampleT> a,
    std::span<const SampleT> b,
    std::span<SampleT> out) noexcept -> result_t<std::size_t>
{
  using real_t = real_of_t<SampleT>;
  using complex_t = std::complex<real_t>;

  if (a.empty() || b.empty())
  {
    return std::size_t{0};
  }
  const std::size_t full_len = a.size() + b.size() - 1;
  if (out.size() < full_len)
  {
    return std::unexpected(error_e::buffer_too_small);
  }

  const std::size_t n_fft = next_fast_fft_size(full_len);
  fft_plan_t<real_t> plan(n_fft);
  if (!plan.valid())
  {
    return std::unexpected(error_e::out_of_memory);
  }

  aligned_buffer_t<complex_t> fa(n_fft);
  aligned_buffer_t<complex_t> fb(n_fft);
  if (fa.size() < n_fft || fb.size() < n_fft)
  {
    return std::unexpected(error_e::out_of_memory);
  }

  for (std::size_t i = 0; i < a.size(); ++i)
  {
    if constexpr (complex_sample_c<SampleT>)
    {
      fa[i] = a[i];
    }
    else
    {
      fa[i] = {a[i], real_t{0}};
    }
  }
  for (std::size_t i = 0; i < b.size(); ++i)
  {
    if constexpr (complex_sample_c<SampleT>)
    {
      fb[i] = b[i];
    }
    else
    {
      fb[i] = {b[i], real_t{0}};
    }
  }

  (void)plan.forward(fa.span(), fa.span(), fft_norm_e::none);
  (void)plan.forward(fb.span(), fb.span(), fft_norm_e::none);

  if constexpr (std::is_same_v<real_t, float>)
  {
    simd::complex_mul(fa.span(), fb.span(), fa.span());
  }
  else
  {
    // Spelled out: std::complex's operator* calls __muldc3.
    for (std::size_t i = 0; i < n_fft; ++i)
    {
      fa[i] = sig::detail::fft_dit::tw_mul(fa[i], fb[i], false);
    }
  }

  (void)plan.inverse(fa.span(), fa.span(), fft_norm_e::backward);

  for (std::size_t i = 0; i < full_len; ++i)
  {
    if constexpr (complex_sample_c<SampleT>)
    {
      out[i] = fa[i];
    }
    else
    {
      out[i] = fa[i].real();
    }
  }
  return full_len;
}

#endif // SIG_HOSTED

} // namespace sig
