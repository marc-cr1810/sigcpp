// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/types.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

namespace detail
{

template <sample_c SampleT, sample_c TapT>
using fir_output_t = decltype(SampleT{} * TapT{});

template <sample_c SampleT, sample_c TapT>
[[nodiscard]] SIG_ALWAYS_INLINE constexpr auto eval_fir_dot(
    std::span<const SampleT> window,
    std::span<const TapT> rev_taps) noexcept -> fir_output_t<SampleT, TapT>
{
  using out_t = fir_output_t<SampleT, TapT>;
  if (!std::is_constant_evaluated())
  {
    if constexpr (std::is_same_v<SampleT, float> && std::is_same_v<TapT, float>)
    {
      return simd::dot_product(window, rev_taps);
    }
    else if constexpr (std::is_same_v<SampleT, std::complex<float>> && std::is_same_v<TapT, float>)
    {
      return simd::dot_product(window, rev_taps);
    }
    else if constexpr (std::is_same_v<SampleT, std::complex<float>> && std::is_same_v<TapT, std::complex<float>>)
    {
      return simd::dot_product(window, rev_taps);
    }
  }

  out_t acc{};
  const std::size_t n = std::min(window.size(), rev_taps.size());
  for (std::size_t i = 0; i < n; ++i)
  {
    acc += window[i] * rev_taps[i];
  }
  return acc;
}

} // namespace detail

// Stateful SIMD FIR filter supporting both freestanding static extent (Extent = N,
// zero heap, constexpr-capable) and hosted dynamic extent (Extent = std::dynamic_extent).
//
// Taps are stored in time-reversed order against a `mirrored_delay_t`, so each
// output sample reduces to a single contiguous SIMD dot product with zero
// circular-buffer modulo arithmetic and zero memmove shifts.
template <sample_c SampleT, sample_c TapT = real_of_t<SampleT>, std::size_t Extent = std::dynamic_extent>
class fir_t
{
  static_assert(Extent > 0, "Static fir_t extent must be > 0");

public:
  using output_t = detail::fir_output_t<SampleT, TapT>;

  constexpr fir_t() noexcept = default;

  explicit constexpr fir_t(std::span<const TapT, Extent> taps) noexcept
  {
    set_taps(taps);
  }

  constexpr auto set_taps(std::span<const TapT, Extent> taps) noexcept -> void
  {
    for (std::size_t i = 0; i < Extent; ++i)
    {
      m_rev_taps[i] = taps[Extent - 1 - i];
    }
  }

  constexpr auto reset() noexcept -> void
  {
    m_delay.reset();
  }

  [[nodiscard]] static constexpr auto num_taps() noexcept -> std::size_t
  {
    return Extent;
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(SampleT x) noexcept -> output_t
  {
    m_delay.push(x);
    return detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), m_rev_taps);
  }

  constexpr auto process(std::span<const SampleT> in, std::span<output_t> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    for (std::size_t k = 0; k < n; ++k)
    {
      out[k] = step(in[k]);
    }
    return n;
  }

private:
  alignas(SIMD_ALIGN_BYTES) std::array<TapT, Extent> m_rev_taps{};
  mirrored_delay_t<SampleT, Extent> m_delay;
};

#if SIG_HOSTED

template <sample_c SampleT, sample_c TapT>
class fir_t<SampleT, TapT, std::dynamic_extent>
{
public:
  using output_t = detail::fir_output_t<SampleT, TapT>;

  fir_t() noexcept = default;

  explicit fir_t(std::span<const TapT> taps) noexcept
  {
    (void)configure(taps);
  }

  [[nodiscard]] auto configure(std::span<const TapT> taps) noexcept -> result_t<void>
  {
    if (taps.empty())
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t m = taps.size();
    if (!m_rev_taps.resize(m) || !m_delay.configure(m))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    for (std::size_t i = 0; i < m; ++i)
    {
      m_rev_taps[i] = taps[m - 1 - i];
    }
    return {};
  }

  auto reset() noexcept -> void
  {
    m_delay.reset();
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_rev_taps.size() > 0;
  }

  [[nodiscard]] auto num_taps() const noexcept -> std::size_t
  {
    return m_rev_taps.size();
  }

  [[nodiscard]] SIG_ALWAYS_INLINE auto step(SampleT x) noexcept -> output_t
  {
    m_delay.push(x);
    return detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), m_rev_taps.span());
  }

  auto process(std::span<const SampleT> in, std::span<output_t> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    for (std::size_t k = 0; k < n; ++k)
    {
      out[k] = step(in[k]);
    }
    return n;
  }

private:
  aligned_buffer_t<TapT> m_rev_taps;
  mirrored_delay_t<SampleT, std::dynamic_extent> m_delay;
};

#endif // SIG_HOSTED

// Stateful integer-factor (M) polyphase FIR decimator.
//
// Evaluates the SIMD dot product only once per M incoming samples while keeping
// exact phase state across arbitrarily chunked `process()` calls (even when
// `in.size()` is not divisible by M).
template <sample_c SampleT, sample_c TapT = real_of_t<SampleT>, std::size_t Extent = std::dynamic_extent>
class fir_decimator_t
{
  static_assert(Extent > 0, "Static fir_decimator_t extent must be > 0");

public:
  using output_t = detail::fir_output_t<SampleT, TapT>;

  constexpr fir_decimator_t() noexcept = default;

  constexpr fir_decimator_t(std::span<const TapT, Extent> taps, std::size_t factor) noexcept
      : m_factor(factor > 0 ? factor : 1)
  {
    for (std::size_t i = 0; i < Extent; ++i)
    {
      m_rev_taps[i] = taps[Extent - 1 - i];
    }
  }

  constexpr auto reset() noexcept -> void
  {
    m_delay.reset();
    m_phase = 0;
  }

  [[nodiscard]] constexpr auto factor() const noexcept -> std::size_t
  {
    return m_factor;
  }

  // Process `in` and write decimated samples to `out`. Returns number of output samples written.
  constexpr auto process(std::span<const SampleT> in, std::span<output_t> out) noexcept -> std::size_t
  {
    std::size_t produced = 0;
    for (const auto& s : in)
    {
      if (produced >= out.size())
      {
        break;
      }
      m_delay.push(s);
      if (m_phase == 0)
      {
        out[produced++] = detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), m_rev_taps);
      }
      m_phase = (m_phase + 1 == m_factor) ? 0 : (m_phase + 1);
    }
    return produced;
  }

private:
  alignas(SIMD_ALIGN_BYTES) std::array<TapT, Extent> m_rev_taps{};
  mirrored_delay_t<SampleT, Extent> m_delay;
  std::size_t m_factor = 1;
  std::size_t m_phase = 0;
};

#if SIG_HOSTED

template <sample_c SampleT, sample_c TapT>
class fir_decimator_t<SampleT, TapT, std::dynamic_extent>
{
public:
  using output_t = detail::fir_output_t<SampleT, TapT>;

  fir_decimator_t() noexcept = default;

  fir_decimator_t(std::span<const TapT> taps, std::size_t factor) noexcept
  {
    (void)configure(taps, factor);
  }

  [[nodiscard]] auto configure(std::span<const TapT> taps, std::size_t factor) noexcept -> result_t<void>
  {
    if (taps.empty() || factor == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t m = taps.size();
    if (!m_rev_taps.resize(m) || !m_delay.configure(m))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    for (std::size_t i = 0; i < m; ++i)
    {
      m_rev_taps[i] = taps[m - 1 - i];
    }
    m_factor = factor;
    m_phase = 0;
    return {};
  }

  auto reset() noexcept -> void
  {
    m_delay.reset();
    m_phase = 0;
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_rev_taps.size() > 0;
  }

  [[nodiscard]] auto factor() const noexcept -> std::size_t
  {
    return m_factor;
  }

  auto process(std::span<const SampleT> in, std::span<output_t> out) noexcept -> std::size_t
  {
    std::size_t produced = 0;
    for (const auto& s : in)
    {
      if (produced >= out.size())
      {
        break;
      }
      m_delay.push(s);
      if (m_phase == 0)
      {
        out[produced++] = detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), m_rev_taps.span());
      }
      m_phase = (m_phase + 1 == m_factor) ? 0 : (m_phase + 1);
    }
    return produced;
  }

private:
  aligned_buffer_t<TapT> m_rev_taps;
  mirrored_delay_t<SampleT, std::dynamic_extent> m_delay;
  std::size_t m_factor = 1;
  std::size_t m_phase = 0;
};

// Polyphase integer-factor (L) FIR interpolator.
//
// Partitions the N-tap prototype filter into L polyphase sub-filters of length
// P = ceil(N / L), eliminating multiplications against zero-stuffed samples.
// Prototype taps should have DC gain L (or pass `scale_by_factor = true` to scale
// a unity-gain prototype automatically).
template <sample_c SampleT, sample_c TapT = real_of_t<SampleT>>
class fir_interpolator_t
{
public:
  using output_t = detail::fir_output_t<SampleT, TapT>;

  fir_interpolator_t() noexcept = default;

  fir_interpolator_t(std::span<const TapT> taps, std::size_t factor, bool scale_by_factor = true) noexcept
  {
    (void)configure(taps, factor, scale_by_factor);
  }

  [[nodiscard]] auto configure(
      std::span<const TapT> taps,
      std::size_t factor,
      bool scale_by_factor = true) noexcept -> result_t<void>
  {
    m_valid = false;
    if (taps.empty() || factor == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    m_factor = factor;
    m_taps_per_arm = (taps.size() + factor - 1) / factor;
    if (!m_bank_rev.resize(factor * m_taps_per_arm, TapT{}) || !m_delay.configure(m_taps_per_arm))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    const auto gain = scale_by_factor ? static_cast<real_of_t<TapT>>(factor) : real_of_t<TapT>{1};
    // Arm `phase` (0..L-1) uses prototype taps h[phase + k * L] for k = 0..P-1,
    // stored reversed at [P - 1 - k] to align with `m_delay.window()` (oldest..newest).
    for (std::size_t phase = 0; phase < factor; ++phase)
    {
      auto arm = m_bank_rev.span().subspan(phase * m_taps_per_arm, m_taps_per_arm);
      for (std::size_t k = 0; k < m_taps_per_arm; ++k)
      {
        const std::size_t src_idx = phase + k * factor;
        arm[m_taps_per_arm - 1 - k] = (src_idx < taps.size()) ? (taps[src_idx] * gain) : TapT{};
      }
    }

    m_valid = true;
    return {};
  }

  auto reset() noexcept -> void
  {
    m_delay.reset();
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto factor() const noexcept -> std::size_t
  {
    return m_factor;
  }

  // Push 1 input sample and write `factor()` interpolated output samples into `out_arm`.
  auto step(SampleT x, std::span<output_t> out_arm) noexcept -> void
  {
    assert(m_valid && out_arm.size() >= m_factor);
    m_delay.push(x);
    const auto win = m_delay.window();
    for (std::size_t phase = 0; phase < m_factor; ++phase)
    {
      const auto arm = m_bank_rev.span().subspan(phase * m_taps_per_arm, m_taps_per_arm);
      out_arm[phase] = detail::eval_fir_dot<SampleT, TapT>(win, arm);
    }
  }

  // Process up to `min(in.size(), out.size() / factor())` input samples; returns outputs written.
  auto process(std::span<const SampleT> in, std::span<output_t> out) noexcept -> std::size_t
  {
    if (!m_valid || m_factor == 0)
    {
      return 0;
    }
    const std::size_t max_in = std::min(in.size(), out.size() / m_factor);
    for (std::size_t i = 0; i < max_in; ++i)
    {
      step(in[i], out.subspan(i * m_factor, m_factor));
    }
    return max_in * m_factor;
  }

private:
  aligned_buffer_t<TapT> m_bank_rev;
  mirrored_delay_t<SampleT, std::dynamic_extent> m_delay;
  std::size_t m_factor = 1;
  std::size_t m_taps_per_arm = 0;
  bool m_valid = false;
};

#endif // SIG_HOSTED

} // namespace sig
