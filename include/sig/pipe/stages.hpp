// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

#include "sig/core/config.hpp"
#include "sig/core/nco.hpp"
#include "sig/core/types.hpp"
#include "sig/pipe/concepts.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

// Frequency-translation pipeline stage wrapping an `nco_t<T>` (by reference or value).
template <typename NcoStorageT, bool MixUp = false>
class nco_mixer_stage_t
{
public:
  static constexpr bool IS_SIG_PIPE_NODE = true;
  using nco_type_t = std::remove_cvref_t<NcoStorageT>;
  using complex_t = decltype(std::declval<nco_type_t&>().step());
  using pipe_output_t = complex_t;

  explicit constexpr nco_mixer_stage_t(NcoStorageT nco) noexcept
      : m_nco(std::forward<NcoStorageT>(nco))
  {
  }

  constexpr auto reset() noexcept -> void
  {
    m_nco.reset();
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(complex_t x) noexcept -> complex_t
  {
    if constexpr (MixUp)
    {
      return m_nco.mix_up_step(x);
    }
    else
    {
      return m_nco.mix_down_step(x);
    }
  }

  auto process(std::span<const complex_t> in, std::span<complex_t> out) noexcept -> std::size_t
  {
    if constexpr (MixUp)
    {
      return m_nco.mix_up(in, out);
    }
    else
    {
      return m_nco.mix_down(in, out);
    }
  }

private:
  NcoStorageT m_nco;
};

template <typename NcoT>
[[nodiscard]] constexpr auto mix_down_stage(NcoT&& nco) noexcept -> nco_mixer_stage_t<NcoT, false>
{
  return nco_mixer_stage_t<NcoT, false>(std::forward<NcoT>(nco));
}

template <typename NcoT>
[[nodiscard]] constexpr auto mix_up_stage(NcoT&& nco) noexcept -> nco_mixer_stage_t<NcoT, true>
{
  return nco_mixer_stage_t<NcoT, true>(std::forward<NcoT>(nco));
}

// Elementwise function / lambda adapter: `out[k] = fn(in[k])`.
// Supports type transformations (e.g., `iq16_t -> std::complex<float>` or `std::complex<float> -> float`).
template <typename Fn>
class map_stage_t
{
public:
  static constexpr bool IS_SIG_PIPE_NODE = true;

  template <typename InT>
  using pipe_output_for_t = std::remove_cvref_t<decltype(std::declval<Fn&>()(std::declval<InT>()))>;

  explicit constexpr map_stage_t(Fn fn) noexcept
      : m_fn(std::move(fn))
  {
  }

  template <typename InT>
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(InT x) noexcept -> pipe_output_for_t<InT>
  {
    return m_fn(x);
  }

  template <typename InT>
  constexpr auto process(
      std::span<const InT> in,
      std::span<pipe_output_for_t<InT>> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    for (std::size_t k = 0; k < n; ++k)
    {
      out[k] = m_fn(in[k]);
    }
    return n;
  }

private:
  Fn m_fn;
};

template <typename Fn>
[[nodiscard]] constexpr auto map_stage(Fn&& fn) noexcept -> map_stage_t<std::decay_t<Fn>>
{
  return map_stage_t<std::decay_t<Fn>>(std::forward<Fn>(fn));
}

// SIMD-accelerated scalar or complex gain stage: `out[k] = in[k] * gain`.
template <typename GainT>
class scale_stage_t
{
public:
  static constexpr bool IS_SIG_PIPE_NODE = true;

  template <typename InT>
  using pipe_output_for_t = std::remove_cvref_t<decltype(std::declval<InT>() * std::declval<GainT>())>;

  explicit constexpr scale_stage_t(GainT gain) noexcept
      : m_gain(gain)
  {
  }

  constexpr auto set_gain(GainT gain) noexcept -> void
  {
    m_gain = gain;
  }

  [[nodiscard]] constexpr auto gain() const noexcept -> GainT
  {
    return m_gain;
  }

  template <typename InT>
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(InT x) const noexcept -> pipe_output_for_t<InT>
  {
    return x * m_gain;
  }

  template <typename InT>
  constexpr auto process(
      std::span<const InT> in,
      std::span<pipe_output_for_t<InT>> out) const noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    if (!std::is_constant_evaluated())
    {
      if constexpr (std::is_same_v<InT, std::complex<float>> && std::is_same_v<GainT, float>)
      {
        simd::complex_scale(in.first(n), m_gain, out.first(n));
        return n;
      }
    }
    for (std::size_t k = 0; k < n; ++k)
    {
      out[k] = in[k] * m_gain;
    }
    return n;
  }

private:
  GainT m_gain{};
};

template <typename GainT>
[[nodiscard]] constexpr auto scale_stage(GainT gain) noexcept -> scale_stage_t<GainT>
{
  return scale_stage_t<GainT>(gain);
}

// Non-mutating probe tap stage: invokes `fn(std::span<const T>)` on each tile
// as samples flow past, forwarding samples downstream unchanged. Ideal for live
// power meters, constellation monitors, or Welch PSD accumulation mid-chain.
template <typename Fn>
class tap_stage_t
{
public:
  static constexpr bool IS_SIG_PIPE_NODE = true;

  template <typename InT>
  using pipe_output_for_t = InT;

  explicit constexpr tap_stage_t(Fn fn) noexcept
      : m_fn(std::move(fn))
  {
  }

  template <typename InT>
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(InT x) noexcept -> InT
  {
    const InT one = x;
    m_fn(std::span<const InT>{&one, 1});
    return x;
  }

  template <typename InT>
  constexpr auto process(std::span<const InT> in, std::span<InT> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    const auto slice = in.first(n);
    m_fn(slice);
    if (in.data() != out.data())
    {
      std::copy_n(in.data(), n, out.data());
    }
    return n;
  }

private:
  Fn m_fn;
};

template <typename Fn>
[[nodiscard]] constexpr auto tap_stage(Fn&& fn) noexcept -> tap_stage_t<std::decay_t<Fn>>
{
  return tap_stage_t<std::decay_t<Fn>>(std::forward<Fn>(fn));
}

// SIMD wire-to-float conversion adapters for direct composition (`ci16_to_cf32_stage() | fir | ...`).
struct ci16_to_cf32_stage_t
{
  static constexpr bool IS_SIG_PIPE_NODE = true;
  using pipe_output_t = std::complex<float>;

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(iq16_t x) const noexcept -> std::complex<float>
  {
    return x.to_cf32();
  }

  auto process(std::span<const iq16_t> in, std::span<std::complex<float>> out) const noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    simd::ci16_to_cf32(in.first(n), out.first(n));
    return n;
  }
};

struct cf32_to_ci16_stage_t
{
  static constexpr bool IS_SIG_PIPE_NODE = true;
  using pipe_output_t = iq16_t;

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(std::complex<float> x) const noexcept -> iq16_t
  {
    return iq16_t::from_cf32(x);
  }

  auto process(std::span<const std::complex<float>> in, std::span<iq16_t> out) const noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    simd::cf32_to_ci16(in.first(n), out.first(n));
    return n;
  }
};

struct cu8_to_cf32_stage_t
{
  static constexpr bool IS_SIG_PIPE_NODE = true;
  using pipe_output_t = std::complex<float>;

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(iqu8_t x) const noexcept -> std::complex<float>
  {
    return x.to_cf32();
  }

  auto process(std::span<const iqu8_t> in, std::span<std::complex<float>> out) const noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    simd::cu8_to_cf32(in.first(n), out.first(n));
    return n;
  }
};

[[nodiscard]] constexpr auto ci16_to_cf32_stage() noexcept -> ci16_to_cf32_stage_t
{
  return {};
}

[[nodiscard]] constexpr auto cf32_to_ci16_stage() noexcept -> cf32_to_ci16_stage_t
{
  return {};
}

[[nodiscard]] constexpr auto cu8_to_cf32_stage() noexcept -> cu8_to_cf32_stage_t
{
  return {};
}

// Fan-out: passes its input through unchanged and also runs it through
// `branch`, handing the branch's output to `sink(std::span<const BranchOut>)`.
// A shared front end then feeds several back ends without computing it twice:
//
//   auto rx = ci16_to_cf32_stage() | mix_down_stage(lo) | decim
//           | tee_stage(audio_chain, [&](std::span<const float> pcm) { play(pcm); })
//           | symbol_sync | slicer;
//
// The branch is any stage or chain, bound by reference when passed an lvalue,
// like every stage. It runs on the same tile the main path does, before the
// stages after the tee, and its output is handed over as it is made, in pieces
// of up to 256 samples. The tee itself is 1:1 with no delay, so positions and
// tags downstream are unaffected; the branch's positions are its own.
template <typename BranchT, typename SinkFn>
class tee_stage_t
{
public:
  static constexpr bool IS_SIG_PIPE_NODE = true;

  template <typename InT>
  using pipe_output_for_t = InT;

  constexpr tee_stage_t(BranchT branch, SinkFn sink) noexcept
      : m_branch(std::forward<BranchT>(branch)), m_sink(std::move(sink))
  {
  }

  constexpr auto reset() noexcept -> void
  {
    if constexpr (requires { m_branch.reset(); })
    {
      m_branch.reset();
    }
  }

  [[nodiscard]] constexpr auto branch() noexcept -> std::remove_reference_t<BranchT>&
  {
    return m_branch;
  }

  template <typename InT>
  constexpr auto process(std::span<const InT> in, std::span<InT> out) noexcept -> std::size_t
  {
    using branch_out_t = stage_output_t<std::remove_reference_t<BranchT>, InT>;
    static_assert(!detail::IS_STAGE_FAILURE_V<branch_out_t>,
                  "tee_stage: the branch cannot take the samples at this point in the chain");
    const std::size_t n = std::min(in.size(), out.size());
    std::copy_n(in.data(), n, out.data());

    std::array<branch_out_t, 256> piece{};
    std::size_t done = 0;
    while (done < n)
    {
      const io_count_t io = detail::invoke_stage<InT, branch_out_t>(
          m_branch, in.subspan(done, n - done), std::span<branch_out_t>(piece));
      if (io.produced > 0)
      {
        m_sink(std::span<const branch_out_t>(piece.data(), io.produced));
      }
      if (io.consumed == 0 && io.produced == 0)
      {
        break;
      }
      done += io.consumed;
    }
    return n;
  }

private:
  BranchT m_branch;
  SinkFn m_sink;
};

template <typename BranchT, typename SinkFn>
[[nodiscard]] constexpr auto tee_stage(BranchT&& branch, SinkFn&& sink) noexcept
    -> tee_stage_t<BranchT, std::decay_t<SinkFn>>
{
  return tee_stage_t<BranchT, std::decay_t<SinkFn>>(std::forward<BranchT>(branch), std::forward<SinkFn>(sink));
}

} // namespace sig
