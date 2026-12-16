// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <span>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/fft/fft_plan.hpp"
#include "sig/fft/fft_util.hpp"

namespace sig
{

#if SIG_HOSTED

// Real-input half-spectrum FFT plan (N real samples <-> floor(N/2) + 1 complex bins).
//
// For all even lengths N = 2*M, packs the real sequence into an M-point complex
// transform without copying input data, cutting compute and memory roughly in half
// relative to a full N-point complex FFT. Odd lengths fall back transparently to
// an N-point complex plan while exposing the same (N/2 + 1)-bin half-spectrum API.
template <real_sample_c T = float>
class rfft_plan_t
{
public:
  rfft_plan_t() noexcept = default;

  explicit rfft_plan_t(std::size_t n) noexcept
  {
    sig::detail::check_constructor_settings(configure(n));
  }

  rfft_plan_t(rfft_plan_t&&) noexcept = default;
  auto operator=(rfft_plan_t&&) noexcept -> rfft_plan_t& = default;
  rfft_plan_t(const rfft_plan_t&) = delete;
  auto operator=(const rfft_plan_t&) -> rfft_plan_t& = delete;

  [[nodiscard]] auto configure(std::size_t n) noexcept -> result_t<void>
  {
    m_valid = false;
    m_n = 0;
    m_bins = 0;
    if (n == 0)
    {
      return std::unexpected(error_e::invalid_size);
    }

    m_n = n;
    m_bins = n / 2 + 1;
    m_even_packed = (n >= 2) && ((n & 1U) == 0U);

    if (m_even_packed)
    {
      const std::size_t m = n / 2;
      if (const auto r = m_cfft.configure(m); !r)
      {
        return r;
      }
      if (!m_unpack_tw.resize(m / 2 + 1) || !m_work.resize(m))
      {
        return std::unexpected(error_e::out_of_memory);
      }
      const double step = -PI<double> / static_cast<double>(m);
      for (std::size_t k = 0; k <= m / 2; ++k)
      {
        const auto sc = cx::sincos_double(step * static_cast<double>(k));
        m_unpack_tw[k] = {static_cast<T>(sc.cos), static_cast<T>(sc.sin)};
      }
    }
    else
    {
      if (const auto r = m_cfft.configure(n); !r)
      {
        return r;
      }
      if (!m_work.resize(2 * n))
      {
        return std::unexpected(error_e::out_of_memory);
      }
    }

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

  [[nodiscard]] auto num_bins() const noexcept -> std::size_t
  {
    return m_bins;
  }

  // Forward real-to-complex transform: `in` has >= size() reals, `out` has >= num_bins() complex bins.
  auto forward(
      std::span<const T> in,
      std::span<std::complex<T>> out,
      fft_norm_e norm = fft_norm_e::backward) noexcept -> result_t<void>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (in.size() < m_n || out.size() < m_bins)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    if (m_even_packed)
    {
      const std::size_t m = m_n / 2;
      // ISO C++ [complex.numbers] guarantees std::complex<T> has identical alignment
      // and layout to T[2], allowing zero-copy out-of-place bit-reversal gather into m_work.
      const auto* packed_in = reinterpret_cast<const std::complex<T>*>(in.data());
      if (const auto r = m_cfft.forward({packed_in, m}, m_work.span(), fft_norm_e::none); !r)
      {
        return r;
      }

      const std::complex<T>* SIG_RESTRICT w_ptr = m_work.data();
      const std::complex<T>* SIG_RESTRICT tw_ptr = m_unpack_tw.data();
      std::complex<T>* SIG_RESTRICT out_ptr = out.data();

      out_ptr[0] = {w_ptr[0].real() + w_ptr[0].imag(), T{0}};
      out_ptr[m] = {w_ptr[0].real() - w_ptr[0].imag(), T{0}};

      const std::size_t half_m = m / 2;
      const std::size_t k_end = ((m & 1U) == 0U) ? half_m : (half_m + 1);
      // Bins 1 .. k_end - 1 from k and m - k: a dispatched SIMD kernel
      // (src/simd/rfft_kernels.hpp), here inline up to TWIST_INLINE_M, where
      // the call cost more than the kernel saved (x86, 16 points: 13.5 ns
      // inline, 17.6 through the kernel).
      if (m <= TWIST_INLINE_M)
      {
        for (std::size_t k = 1; k < k_end; ++k)
        {
          const T z1r = w_ptr[k].real();
          const T z1i = w_ptr[k].imag();
          const T z2r = w_ptr[m - k].real();
          const T z2i = -w_ptr[m - k].imag();
          const T er = T{0.5} * (z1r + z2r);
          const T ei = T{0.5} * (z1i + z2i);
          const T odr = T{0.5} * (z1i - z2i);
          const T odi = T{0.5} * (z2r - z1r);
          const T twr = tw_ptr[k].real();
          const T twi = tw_ptr[k].imag();
          const T tr = odr * twr - odi * twi;
          const T ti = odr * twi + odi * twr;
          out_ptr[k] = {er + tr, ei + ti};
          out_ptr[m - k] = {er - tr, -(ei - ti)};
        }
      }
      else
      {
        simd::rfft_twist(w_ptr, tw_ptr, out_ptr, m, k_end, false);
      }
      if ((m & 1U) == 0U)
      {
        out_ptr[half_m] = std::conj(w_ptr[half_m]);
      }
    }
    else
    {
      auto c_in = m_work.span().subspan(0, m_n);
      auto c_out = m_work.span().subspan(m_n, m_n);
      for (std::size_t i = 0; i < m_n; ++i)
      {
        c_in[i] = {in[i], T{0}};
      }
      if (const auto r = m_cfft.forward(c_in, c_out, fft_norm_e::none); !r)
      {
        return r;
      }
      std::copy_n(c_out.data(), m_bins, out.data());
    }

    const T scale = detail::fft_scale_factor<T>(m_n, false, norm);
    if (scale != T{1})
    {
      for (std::size_t k = 0; k < m_bins; ++k)
      {
        out[k] *= scale;
      }
    }
    return {};
  }

  // Inverse complex-to-real transform: `in` has >= num_bins() complex bins, `out` has >= size() reals.
  auto inverse(
      std::span<const std::complex<T>> in,
      std::span<T> out,
      fft_norm_e norm = fft_norm_e::backward) noexcept -> result_t<void>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (in.size() < m_bins || out.size() < m_n)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    if (m_even_packed)
    {
      const std::size_t m = m_n / 2;
      const T x0 = in[0].real();
      const T xm = in[m].real();
      // Undo forward unpack; omits the 0.5 factor here and applies full scaling at the end.
      m_work[0] = {x0 + xm, x0 - xm};

      const std::size_t half_m = m / 2;
      const std::size_t k_end = ((m & 1U) == 0U) ? half_m : (half_m + 1);
      // Bins 1 .. k_end - 1 from k and m - k, as in forward().
      if (m <= TWIST_INLINE_M)
      {
        for (std::size_t k = 1; k < k_end; ++k)
        {
          const auto a = in[k];
          const auto b = std::conj(in[m - k]);
          const auto even2 = a + b;
          const auto t2 = a - b;
          const auto tw = m_unpack_tw[k];
          const std::complex<T> odd2{t2.real() * tw.real() + t2.imag() * tw.imag(),
                                     t2.imag() * tw.real() - t2.real() * tw.imag()};
          const std::complex<T> j_odd2{-odd2.imag(), odd2.real()};
          m_work[k] = even2 + j_odd2;
          m_work[m - k] = std::conj(even2 - j_odd2);
        }
      }
      else
      {
        simd::rfft_twist(in.data(), m_unpack_tw.data(), m_work.data(), m, k_end, true);
      }
      if ((m & 1U) == 0U)
      {
        m_work[half_m] = T{2} * std::conj(in[half_m]);
      }

      auto* packed_out = reinterpret_cast<std::complex<T>*>(out.data());
      if (const auto r = m_cfft.inverse(m_work.span(), {packed_out, m}, fft_norm_e::none); !r)
      {
        return r;
      }

      // packed_out holds unscaled IDFT_M(2 * Z) = 2 * M * z = N * z; scaling by
      // detail::fft_scale_factor(N, true, norm) (1/N for backward) yields z in-place.
      const T scale = detail::fft_scale_factor<T>(m_n, true, norm);
      if (scale != T{1})
      {
        if constexpr (std::is_same_v<T, float>)
        {
          simd::complex_scale({packed_out, m}, scale, {packed_out, m});
        }
        else
        {
          for (std::size_t i = 0; i < m_n; ++i)
          {
            out[i] *= scale;
          }
        }
      }
    }
    else
    {
      auto c_in = m_work.span().subspan(0, m_n);
      auto c_out = m_work.span().subspan(m_n, m_n);
      c_in[0] = {in[0].real(), T{0}};
      for (std::size_t k = 1; k < m_bins; ++k)
      {
        c_in[k] = in[k];
        c_in[m_n - k] = std::conj(in[k]);
      }
      if (const auto r = m_cfft.inverse(c_in, c_out, norm); !r)
      {
        return r;
      }
      for (std::size_t i = 0; i < m_n; ++i)
      {
        out[i] = c_out[i].real();
      }
    }

    return {};
  }

private:
  // Half-lengths up to which the twist runs inline (see forward()).
  static constexpr std::size_t TWIST_INLINE_M = 16;
  std::size_t m_n = 0;
  std::size_t m_bins = 0;
  bool m_even_packed = false;
  bool m_valid = false;

  fft_plan_t<T> m_cfft;
  aligned_buffer_t<std::complex<T>> m_unpack_tw;
  aligned_buffer_t<std::complex<T>> m_work;
};

#endif // SIG_HOSTED

} // namespace sig
