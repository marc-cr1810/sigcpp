// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/fft/fft_util.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

// Freestanding, zero-heap, constexpr-capable power-of-two complex FFT.
//
// When instantiated as `constexpr static_fft_t<float, 1024> FFT_1K;`, both the
// bit-reversal permutation and all per-stage contiguous twiddle tables reside
// directly in `.rodata` with zero runtime initialization cost.
// Execution requires zero scratch memory (both in-place and out-of-place) and
// is 100% thread-safe across concurrent `const` callers.
template <real_sample_c T, std::size_t N>
class static_fft_t
{
  static_assert(is_power_of_two(N), "static_fft_t<T, N> requires N to be a power of two >= 1");

public:
  constexpr static_fft_t() noexcept
  {
    unsigned bits = 0;
    while ((std::size_t{1} << bits) < N)
    {
      ++bits;
    }

    for (std::size_t i = 0; i < N; ++i)
    {
      std::size_t x = i;
      std::size_t r = 0;
      for (unsigned b = 0; b < bits; ++b)
      {
        r = (r << 1) | (x & 1U);
        x >>= 1;
      }
      m_bitrev[i] = static_cast<uint32_t>(r);
    }

    // Contiguous per-stage forward twiddles for half_m = 1, 2, 4, ..., N/2.
    // Total storage is sum_{k=0}^{bits-1} 2^k = N - 1 elements.
    if constexpr (N > 1)
    {
      std::size_t offset = 0;
      for (std::size_t half_m = 1; half_m < N; half_m <<= 1)
      {
        const double step = -PI<double> / static_cast<double>(half_m);
        for (std::size_t j = 0; j < half_m; ++j)
        {
          const auto sc = cx::sincos_double(step * static_cast<double>(j));
          m_twiddles[offset + j] = {static_cast<T>(sc.cos), static_cast<T>(sc.sin)};
        }
        offset += half_m;
      }
    }
  }

  [[nodiscard]] static constexpr auto size() noexcept -> std::size_t
  {
    return N;
  }

  constexpr auto forward(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      fft_norm_e norm = fft_norm_e::backward) const noexcept -> result_t<void>
  {
    return execute(in, out, false, norm);
  }

  constexpr auto inverse(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      fft_norm_e norm = fft_norm_e::backward) const noexcept -> result_t<void>
  {
    return execute(in, out, true, norm);
  }

private:
  constexpr auto execute(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      bool is_inverse,
      fft_norm_e norm) const noexcept -> result_t<void>
  {
    if (in.size() < N || out.size() < N)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    if (in.data() == out.data())
    {
      for (std::size_t i = 0; i < N; ++i)
      {
        const std::size_t r = m_bitrev[i];
        if (i < r)
        {
          std::swap(out[i], out[r]);
        }
      }
    }
    else
    {
      for (std::size_t i = 0; i < N; ++i)
      {
        out[i] = in[m_bitrev[i]];
      }
    }

    if constexpr (N > 1)
    {
      if constexpr (std::is_same_v<T, float> && N >= 4)
      {
        if (!std::is_constant_evaluated())
        {
          simd::fft_radix4_first_pass(out.data(), N, is_inverse);
          // Offset skips half_m = 1 (1 elem) and half_m = 2 (2 elems) = 3 elems.
          std::size_t offset = 3;
          for (std::size_t half_m = 4; half_m < N; half_m <<= 1)
          {
            simd::fft_radix2_stage(out.data(), m_twiddles.data() + offset, N, half_m, is_inverse);
            offset += half_m;
          }
          apply_scale(out.subspan(0, N), detail::fft_scale_factor<T>(N, is_inverse, norm));
          return {};
        }
      }

      std::size_t offset = 0;
      for (std::size_t half_m = 1; half_m < N; half_m <<= 1)
      {
        const std::size_t m = half_m << 1;
        for (std::size_t base = 0; base < N; base += m)
        {
          for (std::size_t j = 0; j < half_m; ++j)
          {
            const auto u = out[base + j];
            const auto v = out[base + half_m + j];
            const auto w = m_twiddles[offset + j];
            const std::complex<T> t = !is_inverse
                                          ? std::complex<T>{v.real() * w.real() - v.imag() * w.imag(),
                                                            v.real() * w.imag() + v.imag() * w.real()}
                                          : std::complex<T>{v.real() * w.real() + v.imag() * w.imag(),
                                                            v.imag() * w.real() - v.real() * w.imag()};
            out[base + j] = u + t;
            out[base + half_m + j] = u - t;
          }
        }
        offset += half_m;
      }
    }

    apply_scale(out.subspan(0, N), detail::fft_scale_factor<T>(N, is_inverse, norm));
    return {};
  }

  static constexpr auto apply_scale(std::span<std::complex<T>> data, T scale) noexcept -> void
  {
    if (scale == T{1})
    {
      return;
    }
    if constexpr (std::is_same_v<T, float>)
    {
      if (!std::is_constant_evaluated())
      {
        simd::complex_scale(data, scale, data);
        return;
      }
    }
    for (auto& c : data)
    {
      c = {c.real() * scale, c.imag() * scale};
    }
  }

  static constexpr std::size_t TWIDDLE_COUNT = (N > 1) ? (N - 1) : 1;
  alignas(SIMD_ALIGN_BYTES) std::array<std::complex<T>, TWIDDLE_COUNT> m_twiddles{};
  std::array<uint32_t, N> m_bitrev{};
};

} // namespace sig
