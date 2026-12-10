// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/fft/fft_pow2.hpp"
#include "sig/fft/fft_util.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

// Freestanding, zero-heap, constexpr-capable power-of-two complex FFT.
//
// The same algorithm and tables as the power-of-two `fft_plan_t`
// (sig/fft/fft_pow2.hpp), built at compile time: as
// `constexpr static_fft_t<float, 1024> FFT_1K;` the first-pass destinations and
// every stage's twiddles sit in `.rodata` with no run-time initialization. At
// run time float transforms run the active SIMD target's kernels; double and
// constant evaluation run the portable ones. Execution needs no scratch, in
// place or out of place, and concurrent `const` callers are safe.
template <real_sample_c T, std::size_t N>
class static_fft_t
{
  static_assert(is_power_of_two(N), "static_fft_t<T, N> requires N to be a power of two >= 1");

  static constexpr detail::fft_pow2::layout_t LAYOUT = detail::fft_pow2::make_layout(N);
  static constexpr std::size_t GROUPS = (N >= 4) ? N / LAYOUT.first_radix : 1;
  static constexpr std::size_t TW_SIZE = (LAYOUT.tw_size > 0) ? LAYOUT.tw_size : 1;

public:
  constexpr static_fft_t() noexcept
  {
    if constexpr (N >= 4)
    {
      detail::fft_pow2::fill_group_bitrev(m_group_bitrev.data(), N, LAYOUT.first_radix);
      detail::fft_pow2::fill_twiddles(m_twiddles.data(), LAYOUT);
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

    transform(in.data(), out.data(), is_inverse);

    apply_scale(out.subspan(0, N), detail::fft_scale_factor<T>(N, is_inverse, norm));
    return {};
  }

  constexpr auto transform(const std::complex<T>* in, std::complex<T>* data, bool is_inverse) const noexcept -> void
  {
    if constexpr (std::is_same_v<T, float>)
    {
      if (!std::is_constant_evaluated())
      {
        simd::fft_pow2(in, data, LAYOUT, m_group_bitrev.data(), m_twiddles.data(), is_inverse);
        return;
      }
    }
    detail::fft_pow2::execute<detail::fft_pow2::portable_kernels>(
        in, data, LAYOUT, m_group_bitrev.data(), m_twiddles.data(), is_inverse);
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

  alignas(SIMD_ALIGN_BYTES) std::array<T, TW_SIZE> m_twiddles{};
  std::array<uint32_t, GROUPS> m_group_bitrev{};
};

} // namespace sig
