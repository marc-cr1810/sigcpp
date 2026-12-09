// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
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

// Non-mutating probe tap stage: invokes `fn(std::span<const T>)` on each L1 tile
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

} // namespace sig
