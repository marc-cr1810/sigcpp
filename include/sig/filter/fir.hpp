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
#include "sig/core/sample_pos.hpp"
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

// The tap layout the block kernels want: complex samples need every tap stored
// twice, [h0, h0, h1, h1, ...], so a complex-by-real dot becomes a flat
// elementwise multiply-add; real samples take their taps as they are.
//
// This lives here, beside eval_fir_block, so that every filter class producing
// the layout produces the same one. Each rolling its own duplication loop is
// how layouts drift apart.
template <sample_c SampleT, sample_c TapT>
[[nodiscard]] constexpr auto fir_blocked_taps_size(std::size_t n_taps) noexcept -> std::size_t
{
  if constexpr (std::is_same_v<SampleT, std::complex<float>> && std::is_same_v<TapT, float>)
  {
    return 2 * n_taps;
  }
  else
  {
    return n_taps;
  }
}

template <sample_c SampleT, sample_c TapT>
constexpr auto fill_fir_blocked_taps(std::span<const TapT> rev_taps, std::span<TapT> blocked) noexcept -> void
{
  const std::size_t n = rev_taps.size();
  if (blocked.size() < fir_blocked_taps_size<SampleT, TapT>(n))
  {
    return;
  }
  if constexpr (std::is_same_v<SampleT, std::complex<float>> && std::is_same_v<TapT, float>)
  {
    for (std::size_t i = 0; i < n; ++i)
    {
      blocked[2 * i] = rev_taps[i];
      blocked[2 * i + 1] = rev_taps[i];
    }
  }
  else
  {
    for (std::size_t i = 0; i < n; ++i)
    {
      blocked[i] = rev_taps[i];
    }
  }
}

// Whether a block kernel covers this sample and tap pair. The classes keep
// their per-sample path for the combinations that have none, so adding a type
// costs speed rather than silently losing the dot product.
template <sample_c SampleT, sample_c TapT>
[[nodiscard]] constexpr auto fir_block_available() noexcept -> bool
{
  return (std::is_same_v<SampleT, float> && std::is_same_v<TapT, float>) ||
         (std::is_same_v<SampleT, std::complex<float>> && std::is_same_v<TapT, float>);
}

// Whether the resamplers' block kernel covers this pair: float taps on real or
// complex float samples, the same pairs fir_block_available() covers. Double
// precision keeps the per-sample path.
template <sample_c SampleT, sample_c TapT>
[[nodiscard]] constexpr auto resamp_block_available() noexcept -> bool
{
  return (std::is_same_v<SampleT, float> || std::is_same_v<SampleT, std::complex<float>>) &&
         std::is_same_v<TapT, float>;
}

// Bring the delay line up to date after a block path ran without pushing.
//
// Only the tail needs to reach it. The delay line exists to give the NEXT
// call's prologue its history, which is the last `keep` samples and nothing
// earlier, so pushing every consumed sample spends two stores each on samples
// no one will read again -- and in a decimator, on three samples in four whose
// dots were never taken, which is the first thing a reviewer pointed at.
//
// A mirrored delay is a ring: pushing a contiguous run in order leaves it
// holding exactly the last `keep` of them, so skipping ahead is safe as long as
// the run ends at `upto - 1` and no sample between `start` and `upto` is
// skipped.
template <typename DelayT, sample_c SampleT>
inline auto sync_delay_tail(
    DelayT& delay,
    std::span<const SampleT> in,
    std::size_t pushed,
    std::size_t upto,
    std::size_t keep) noexcept -> void
{
  const std::size_t start = (upto > keep && upto - keep > pushed) ? (upto - keep) : pushed;
  for (std::size_t p = start; p < upto; ++p)
  {
    delay.push(in[p]);
  }
}

// The block form of eval_fir_dot: `count` outputs, output j being the dot of
// the taps against the window at `in + j * stride`.
//
// eval_fir_dot reaches simd::dot_product, which is defined in dispatch.cpp and
// found through the target table, so calling it once per output sample spends a
// cross-translation-unit indirect call on 16 taps of arithmetic -- 31.1 ns per
// output against 13.4 ns for the same arithmetic inlined. Dispatch has to be
// amortized over a block, so the block has to reach the SIMD layer intact.
// `in_stride` carries a decimation factor so a decimator computes only the
// outputs it keeps; `out_stride` lets an interpolator write one arm straight
// into its interleaved output.
template <sample_c SampleT, sample_c TapT>
auto eval_fir_block(
    const SampleT* in,
    std::span<const TapT> blocked,
    std::size_t n_taps,
    std::size_t count,
    std::size_t in_stride,
    std::size_t out_stride,
    fir_output_t<SampleT, TapT>* out) noexcept -> void
{
  if constexpr (std::is_same_v<SampleT, std::complex<float>> && std::is_same_v<TapT, float>)
  {
    simd::fir_block_cf32(in, blocked.data(), n_taps, count, in_stride, out_stride, out);
  }
  else if constexpr (std::is_same_v<SampleT, float> && std::is_same_v<TapT, float>)
  {
    simd::fir_block_f32(in, blocked.data(), n_taps, count, in_stride, out_stride, out);
  }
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
    detail::fill_fir_blocked_taps<SampleT, TapT>(m_rev_taps, m_blocked_taps);
  }

  constexpr auto reset() noexcept -> void
  {
    m_delay.reset();
  }

  [[nodiscard]] static constexpr auto num_taps() noexcept -> std::size_t
  {
    return Extent;
  }

  // Positions. Output `out` represents input instant input_position(out), both
  // counted from reset(); group_delay() is how far, in input samples, an
  // output is completed after the instant it represents. (N - 1) / 2 is the
  // exact delay of the symmetric taps design_fir_* produces; for taps that are
  // not symmetric it is the nominal centre and nothing more.
  [[nodiscard]] static constexpr auto group_delay() noexcept -> double
  {
    return static_cast<double>(Extent - 1) / 2.0;
  }

  [[nodiscard]] static constexpr auto input_position(sample_pos_t out) noexcept -> sample_pos_t
  {
    return out - group_delay();
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(SampleT x) noexcept -> output_t
  {
    m_delay.push(x);
    return detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), m_rev_taps);
  }

  constexpr auto process(std::span<const SampleT> in, std::span<output_t> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    std::size_t k = 0;

    // Per-sample while a window still reaches back into the previous call's
    // samples; from output Extent - 1 on, every window lies inside `in` and
    // the whole remainder goes to the SIMD layer in one call.
    const std::size_t prologue = std::min(n, Extent - 1);
    for (; k < prologue; ++k)
    {
      out[k] = step(in[k]);
    }

    if constexpr (detail::fir_block_available<SampleT, TapT>())
    {
      if (!std::is_constant_evaluated() && k < n)
      {
        detail::eval_fir_block<SampleT, TapT>(in.data() + k - (Extent - 1), m_blocked_taps, Extent, n - k, 1, 1,
                                              out.data() + k);
        detail::sync_delay_tail(m_delay, in, k, n, Extent);
        return n;
      }
    }

    for (; k < n; ++k)
    {
      out[k] = step(in[k]);
    }
    return n;
  }

private:
  alignas(SIMD_ALIGN_BYTES) std::array<TapT, Extent> m_rev_taps{};
  alignas(SIMD_ALIGN_BYTES) std::array<TapT, detail::fir_blocked_taps_size<SampleT, TapT>(Extent)> m_blocked_taps{};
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
    sig::detail::check_constructor_settings(configure(taps));
  }

  [[nodiscard]] auto configure(std::span<const TapT> taps) noexcept -> result_t<void>
  {
    if (taps.empty())
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t m = taps.size();
    if (!m_rev_taps.resize(m) || !m_blocked_taps.resize(detail::fir_blocked_taps_size<SampleT, TapT>(m)) ||
        !m_delay.configure(m))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    for (std::size_t i = 0; i < m; ++i)
    {
      m_rev_taps[i] = taps[m - 1 - i];
    }
    detail::fill_fir_blocked_taps<SampleT, TapT>(m_rev_taps.span(), m_blocked_taps.span());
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

  // Positions. Output `out` represents input instant input_position(out), both
  // counted from reset(); group_delay() is how far, in input samples, an
  // output is completed after the instant it represents. (N - 1) / 2 is the
  // exact delay of the symmetric taps design_fir_* produces; for taps that are
  // not symmetric it is the nominal centre and nothing more.
  [[nodiscard]] auto group_delay() const noexcept -> double
  {
    return m_rev_taps.size() == 0 ? 0.0 : static_cast<double>(m_rev_taps.size() - 1) / 2.0;
  }

  [[nodiscard]] auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    return out - group_delay();
  }

  [[nodiscard]] SIG_ALWAYS_INLINE auto step(SampleT x) noexcept -> output_t
  {
    m_delay.push(x);
    return detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), m_rev_taps.span());
  }

  auto process(std::span<const SampleT> in, std::span<output_t> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    const std::size_t nt = m_rev_taps.size();
    std::size_t k = 0;

    // Per-sample while a window still reaches back into the previous call's
    // samples; from output nt - 1 on, every window lies inside `in` and the
    // whole remainder goes to the SIMD layer in one call.
    const std::size_t prologue = nt == 0 ? n : std::min(n, nt - 1);
    for (; k < prologue; ++k)
    {
      out[k] = step(in[k]);
    }

    if constexpr (detail::fir_block_available<SampleT, TapT>())
    {
      if (nt > 0 && k < n)
      {
        detail::eval_fir_block<SampleT, TapT>(in.data() + k - (nt - 1), m_blocked_taps.span(), nt, n - k, 1, 1,
                                              out.data() + k);
        detail::sync_delay_tail(m_delay, in, k, n, nt);
        return n;
      }
    }

    for (; k < n; ++k)
    {
      out[k] = step(in[k]);
    }
    return n;
  }

private:
  aligned_buffer_t<TapT> m_rev_taps;
  aligned_buffer_t<TapT> m_blocked_taps;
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
    detail::fill_fir_blocked_taps<SampleT, TapT>(m_rev_taps, m_blocked_taps);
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

  // Positions, as for fir_t. Input j * factor() completes output j, because
  // the phase starts at zero on reset, so output j represents input instant
  // j * factor() - group_delay(). Exact at any index.
  [[nodiscard]] static constexpr auto group_delay() noexcept -> double
  {
    return static_cast<double>(Extent - 1) / 2.0;
  }

  [[nodiscard]] constexpr auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    return detail::scale_position(out, static_cast<int64_t>(m_factor), 1, -group_delay());
  }

  // Process `in` and write decimated samples to `out`. Every input is consumed
  // up to the first one that would need an output slot `out` does not have, so
  // an `out` with room for the outputs `in` yields always takes all of `in`;
  // otherwise `consumed` says where to resume.
  constexpr auto process(std::span<const SampleT> in, std::span<output_t> out) noexcept -> io_count_t
  {
    const std::size_t nt = Extent;
    std::size_t produced = 0;
    std::size_t i = 0;

    // Per-sample while a window still reaches back into the previous call's
    // samples. From input nt - 1 on every window lies inside `in`, and the
    // kept outputs are a strided read over it.
    const std::size_t prologue = nt == 0 ? in.size() : std::min(in.size(), nt - 1);
    for (; i < prologue; ++i)
    {
      // Stop only at an input that needs an output slot `out` no longer has.
      // The inputs between two kept ones produce nothing, so they are always
      // taken: stopping on them too dropped them from the stream.
      if (m_phase == 0 && produced >= out.size())
      {
        return {i, produced};
      }
      m_delay.push(in[i]);
      if (m_phase == 0)
      {
        out[produced++] = detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), m_rev_taps);
      }
      m_phase = (m_phase + 1 == m_factor) ? 0 : (m_phase + 1);
    }

    if constexpr (detail::fir_block_available<SampleT, TapT>())
    {
      // The next input the filter keeps is the next one whose phase is zero.
      const std::size_t first = i + ((m_factor - m_phase) % m_factor);
      if (!std::is_constant_evaluated() && nt > 0 && first < in.size() && produced < out.size())
      {
        const std::size_t avail = (in.size() - first + m_factor - 1) / m_factor;
        const std::size_t count = std::min(avail, out.size() - produced);
        detail::eval_fir_block<SampleT, TapT>(in.data() + first - (nt - 1), m_blocked_taps, nt, count, m_factor, 1,
                                              out.data() + produced);
        produced += count;
        i = first + (count - 1) * m_factor + 1;
        m_phase = 1 % m_factor;

        detail::sync_delay_tail(m_delay, in, prologue, i, nt);
      }
    }

    // Any trailing inputs the block path could not turn into an output: fewer
    // than m_factor of them, or none when `out` filled up first.
    for (; i < in.size(); ++i)
    {
      if (m_phase == 0 && produced >= out.size())
      {
        break;
      }
      m_delay.push(in[i]);
      if (m_phase == 0)
      {
        out[produced++] = detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), m_rev_taps);
      }
      m_phase = (m_phase + 1 == m_factor) ? 0 : (m_phase + 1);
    }
    return {i, produced};
  }

private:
  alignas(SIMD_ALIGN_BYTES) std::array<TapT, Extent> m_rev_taps{};
  alignas(SIMD_ALIGN_BYTES) std::array<TapT, detail::fir_blocked_taps_size<SampleT, TapT>(Extent)> m_blocked_taps{};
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
    sig::detail::check_constructor_settings(configure(taps, factor));
  }

  [[nodiscard]] auto configure(std::span<const TapT> taps, std::size_t factor) noexcept -> result_t<void>
  {
    if (taps.empty() || factor == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t m = taps.size();
    if (!m_rev_taps.resize(m) || !m_blocked_taps.resize(detail::fir_blocked_taps_size<SampleT, TapT>(m)) ||
        !m_delay.configure(m))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    for (std::size_t i = 0; i < m; ++i)
    {
      m_rev_taps[i] = taps[m - 1 - i];
    }
    detail::fill_fir_blocked_taps<SampleT, TapT>(m_rev_taps.span(), m_blocked_taps.span());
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

  // Positions, as for fir_t. Input j * factor() completes output j, because
  // the phase starts at zero on reset, so output j represents input instant
  // j * factor() - group_delay(). Exact at any index.
  [[nodiscard]] auto group_delay() const noexcept -> double
  {
    return m_rev_taps.size() == 0 ? 0.0 : static_cast<double>(m_rev_taps.size() - 1) / 2.0;
  }

  [[nodiscard]] auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    return detail::scale_position(out, static_cast<int64_t>(m_factor), 1, -group_delay());
  }

  // As for the fixed-length form: every input is consumed up to the first one
  // that would need an output slot `out` does not have.
  auto process(std::span<const SampleT> in, std::span<output_t> out) noexcept -> io_count_t
  {
    const std::size_t nt = m_rev_taps.size();
    std::size_t produced = 0;
    std::size_t i = 0;

    // Per-sample while a window still reaches back into the previous call's
    // samples. From input nt - 1 on every window lies inside `in`, and the
    // kept outputs are a strided read over it.
    const std::size_t prologue = nt == 0 ? in.size() : std::min(in.size(), nt - 1);
    for (; i < prologue; ++i)
    {
      // Stop only at an input that needs an output slot `out` no longer has.
      // The inputs between two kept ones produce nothing, so they are always
      // taken: stopping on them too dropped them from the stream.
      if (m_phase == 0 && produced >= out.size())
      {
        return {i, produced};
      }
      m_delay.push(in[i]);
      if (m_phase == 0)
      {
        out[produced++] = detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), m_rev_taps.span());
      }
      m_phase = (m_phase + 1 == m_factor) ? 0 : (m_phase + 1);
    }

    if constexpr (detail::fir_block_available<SampleT, TapT>())
    {
      // The next input the filter keeps is the next one whose phase is zero.
      const std::size_t first = i + ((m_factor - m_phase) % m_factor);
      if (nt > 0 && first < in.size() && produced < out.size())
      {
        const std::size_t avail = (in.size() - first + m_factor - 1) / m_factor;
        const std::size_t count = std::min(avail, out.size() - produced);
        detail::eval_fir_block<SampleT, TapT>(in.data() + first - (nt - 1), m_blocked_taps.span(), nt, count, m_factor, 1,
                                              out.data() + produced);
        produced += count;
        i = first + (count - 1) * m_factor + 1;
        m_phase = 1 % m_factor;

        detail::sync_delay_tail(m_delay, in, prologue, i, nt);
      }
    }

    // Any trailing inputs the block path could not turn into an output: fewer
    // than m_factor of them, or none when `out` filled up first.
    for (; i < in.size(); ++i)
    {
      if (m_phase == 0 && produced >= out.size())
      {
        break;
      }
      m_delay.push(in[i]);
      if (m_phase == 0)
      {
        out[produced++] = detail::eval_fir_dot<SampleT, TapT>(m_delay.window(), m_rev_taps.span());
      }
      m_phase = (m_phase + 1 == m_factor) ? 0 : (m_phase + 1);
    }
    return {i, produced};
  }

private:
  aligned_buffer_t<TapT> m_rev_taps;
  aligned_buffer_t<TapT> m_blocked_taps;
  mirrored_delay_t<SampleT, std::dynamic_extent> m_delay;
  std::size_t m_factor = 1;
  std::size_t m_phase = 0;
};

// Polyphase integer-factor (L) FIR interpolator.
//
// Partitions the N-tap prototype filter into L polyphase sub-filters of length
// P = ceil(N / L), eliminating multiplications against zero-stuffed samples.
// Prototype taps should have DC gain L (or pass `tap_gain_e::unity`, the default, to scale
// a unity-gain prototype automatically).
template <sample_c SampleT, sample_c TapT = real_of_t<SampleT>>
class fir_interpolator_t
{
public:
  using output_t = detail::fir_output_t<SampleT, TapT>;

  fir_interpolator_t() noexcept = default;

  fir_interpolator_t(std::span<const TapT> taps, std::size_t factor, tap_gain_e gain = tap_gain_e::unity) noexcept
  {
    sig::detail::check_constructor_settings(configure(taps, factor, gain));
  }

  [[nodiscard]] auto configure(
      std::span<const TapT> taps,
      std::size_t factor,
      tap_gain_e gain = tap_gain_e::unity) noexcept -> result_t<void>
  {
    m_valid = false;
    if (taps.empty() || factor == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    m_factor = factor;
    m_proto_len = taps.size();
    m_taps_per_arm = (taps.size() + factor - 1) / factor;
    const std::size_t blocked = detail::fir_blocked_taps_size<SampleT, TapT>(m_taps_per_arm);
    if (!m_bank_rev.resize(factor * m_taps_per_arm, TapT{}) || !m_bank_blocked.resize(factor * blocked, TapT{}) ||
        !m_delay.configure(m_taps_per_arm))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    const auto tap_scale = gain == tap_gain_e::unity ? static_cast<real_of_t<TapT>>(factor) : real_of_t<TapT>{1};
    // Arm `phase` (0..L-1) uses prototype taps h[phase + k * L] for k = 0..P-1,
    // stored reversed at [P - 1 - k] to align with `m_delay.window()` (oldest..newest).
    for (std::size_t phase = 0; phase < factor; ++phase)
    {
      auto arm = m_bank_rev.span().subspan(phase * m_taps_per_arm, m_taps_per_arm);
      for (std::size_t k = 0; k < m_taps_per_arm; ++k)
      {
        const std::size_t src_idx = phase + k * factor;
        arm[m_taps_per_arm - 1 - k] = (src_idx < taps.size()) ? (taps[src_idx] * tap_scale) : TapT{};
      }
      detail::fill_fir_blocked_taps<SampleT, TapT>(arm, m_bank_blocked.span().subspan(phase * blocked, blocked));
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

  // Positions. Output L*i + p is arm p after input i, which is upsampled index
  // L*i + p of a filter running at the output rate, so it represents input
  // instant (L*i + p - (N - 1) / 2) / L for an N-tap prototype. group_delay()
  // is that (N - 1) / 2 in input samples. Exact at any index.
  [[nodiscard]] auto group_delay() const noexcept -> double
  {
    return m_proto_len == 0 ? 0.0 : static_cast<double>(m_proto_len - 1) / (2.0 * static_cast<double>(m_factor));
  }

  [[nodiscard]] auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    return detail::scale_position(out, 1, static_cast<int64_t>(m_factor), -group_delay());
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

  // At most one output per input per factor(): the pipe sizes buffers by it.
  [[nodiscard]] auto max_expansion() const noexcept -> std::size_t
  {
    return m_factor;
  }

  // Process up to `min(in.size(), out.size() / factor())` whole input
  // samples, each producing factor() outputs.
  auto process(std::span<const SampleT> in, std::span<output_t> out) noexcept -> io_count_t
  {
    if (!m_valid || m_factor == 0)
    {
      return {};
    }
    const std::size_t max_in = std::min(in.size(), out.size() / m_factor);
    const std::size_t p = m_taps_per_arm;
    std::size_t i = 0;

    // Per-sample while a window still reaches back into the previous call's
    // samples.
    const std::size_t prologue = p == 0 ? max_in : std::min(max_in, p - 1);
    for (; i < prologue; ++i)
    {
      step(in[i], out.subspan(i * m_factor, m_factor));
    }

    if constexpr (detail::fir_block_available<SampleT, TapT>())
    {
      if (p > 0 && i < max_in)
      {
        // One dispatched call per arm for the whole block, rather than every
        // arm of every input sample. Each arm writes straight into its own
        // phase of the interleaved output, which is what out_stride is for.
        const std::size_t count = max_in - i;
        const std::size_t blocked = detail::fir_blocked_taps_size<SampleT, TapT>(p);
        for (std::size_t phase = 0; phase < m_factor; ++phase)
        {
          detail::eval_fir_block<SampleT, TapT>(in.data() + i - (p - 1),
                                                m_bank_blocked.span().subspan(phase * blocked, blocked), p, count, 1,
                                                m_factor, out.data() + i * m_factor + phase);
        }
        detail::sync_delay_tail(m_delay, in, i, max_in, p);
        i = max_in;
        return {max_in, max_in * m_factor};
      }
    }

    for (; i < max_in; ++i)
    {
      step(in[i], out.subspan(i * m_factor, m_factor));
    }
    return {max_in, max_in * m_factor};
  }

private:
  aligned_buffer_t<TapT> m_bank_rev;
  aligned_buffer_t<TapT> m_bank_blocked;
  mirrored_delay_t<SampleT, std::dynamic_extent> m_delay;
  std::size_t m_factor = 1;
  std::size_t m_taps_per_arm = 0;
  // The prototype's own length, before padding to whole arms: the padding is
  // trailing zeros, so the delay is set by this, not by factor * taps_per_arm.
  std::size_t m_proto_len = 0;
  bool m_valid = false;
};

#endif // SIG_HOSTED

} // namespace sig
