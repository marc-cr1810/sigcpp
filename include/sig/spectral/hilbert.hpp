// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/simd/kernels.hpp"
#include "sig/core/types.hpp"
#include "sig/fft/fft_plan.hpp"

namespace sig
{

#if SIG_HOSTED

// Spectral Hilbert transformer producing the complex analytic signal
// z[n] = x[n] + j * H{x}[n] from a real input frame of length N.
//
// Positive frequency bins (0 < k < N/2) are doubled, DC (k = 0) and Nyquist
// (k = N/2 for even N) retain unit weight, and negative frequency bins are
// zeroed before the inverse FFT. All workspace is pre-allocated at configure().
template <real_sample_c T = float>
class hilbert_t
{
public:
  hilbert_t() noexcept = default;

  explicit hilbert_t(std::size_t n) noexcept
  {
    sig::detail::check_constructor_settings(configure(n));
  }

  [[nodiscard]] auto configure(std::size_t n) noexcept -> result_t<void>
  {
    m_valid = false;
    if (n == 0)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (const auto r = m_fft.configure(n); !r)
    {
      return r;
    }
    if (!m_work.resize(n))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_n = n;
    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto size() const noexcept -> std::size_t
  {
    return m_n;
  }

  // Transform N real samples into N complex analytic samples with zero heap allocations.
  auto process(std::span<const T> in, std::span<std::complex<T>> analytic_out) noexcept -> result_t<void>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (in.size() < m_n || analytic_out.size() < m_n)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    for (std::size_t i = 0; i < m_n; ++i)
    {
      m_work[i] = {in[i], T{0}};
    }

    if (const auto r = m_fft.forward(m_work.span(), m_work.span(), fft_norm_e::none); !r)
    {
      return r;
    }

    const std::size_t pos_end = (m_n + 1) / 2;
    for (std::size_t k = 1; k < pos_end; ++k)
    {
      m_work[k] *= T{2};
    }
    const std::size_t neg_start = (m_n / 2) + 1;
    for (std::size_t k = neg_start; k < m_n; ++k)
    {
      m_work[k] = {T{0}, T{0}};
    }

    return m_fft.inverse(m_work.span(), analytic_out.subspan(0, m_n), fft_norm_e::backward);
  }

private:
  std::size_t m_n = 0;
  bool m_valid = false;
  fft_plan_t<T> m_fft;
  aligned_buffer_t<std::complex<T>> m_work;
};

#endif // SIG_HOSTED

// Extract instantaneous envelope |z[k]| from an analytic or baseband IQ stream.
template <real_sample_c T>
constexpr auto instantaneous_envelope(
    std::span<const std::complex<T>> analytic,
    std::span<T> out) noexcept -> std::size_t
{
  const std::size_t n = std::min(analytic.size(), out.size());
  for (std::size_t k = 0; k < n; ++k)
  {
    const T r = analytic[k].real();
    const T i = analytic[k].imag();
    out[k] = cx::sqrt(r * r + i * i);
  }
  return n;
}

// Extract instantaneous frequency (in Hz) via delay-and-conjugate-multiply discriminator:
// f_inst[k] = (fs / (2*pi)) * arg(z[k + 1] * conj(z[k])), for one buffer.
//
// One-shot: it writes analytic.size() - 1 values and keeps nothing between
// calls, so a stream cut into buffers loses the step across each cut. For a
// stream, fm_demodulator_t carries the last sample across calls. The float path
// runs the same dispatched discriminator.
template <real_sample_c T>
auto instantaneous_frequency(
    std::span<const std::complex<T>> analytic,
    T sample_rate_hz,
    std::span<T> out) noexcept -> std::size_t
{
  if (analytic.size() < 2 || out.empty())
  {
    return 0;
  }
  const std::size_t n = std::min(analytic.size() - 1, out.size());
  const T scale = sample_rate_hz * INV_TWO_PI<T>;
  if constexpr (std::is_same_v<T, float>)
  {
    simd::fm_discriminate(analytic.subspan(1, n), analytic[0], scale, out.first(n));
  }
  else
  {
    for (std::size_t k = 0; k < n; ++k)
    {
      const auto cur = analytic[k + 1];
      const auto prev = analytic[k];
      const T prod_re = cur.real() * prev.real() + cur.imag() * prev.imag();
      const T prod_im = cur.imag() * prev.real() - cur.real() * prev.imag();
      out[k] = fast_atan2(prod_im, prod_re) * scale;
    }
  }
  return n;
}

} // namespace sig
