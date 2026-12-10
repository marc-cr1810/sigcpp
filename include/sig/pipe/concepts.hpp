// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

#include "sig/core/config.hpp"
#include "sig/core/sample_pos.hpp"
#include "sig/core/types.hpp"

namespace sig
{

template <sample_c SampleT, sample_c TapT, std::size_t Extent>
class fir_decimator_t;

#if SIG_HOSTED
template <sample_c SampleT, sample_c TapT>
class fir_interpolator_t;
#endif

template <sample_c SampleT, std::size_t Stages>
class cic_decimator_t;

template <sample_c SampleT, std::size_t Stages>
class cic_interpolator_t;

// Unified input/output sample count returned by Layer 2 pipeline execution.
struct pipe_io_t
{
  std::size_t consumed = 0;
  std::size_t produced = 0;

  auto operator==(const pipe_io_t&) const noexcept -> bool = default;
};

enum class stage_rate_kind_e : uint8_t
{
  one_to_one = 0,
  decimator,
  interpolator,
  general_pair,
};

template <typename Stage>
struct stage_rate_traits_t
{
  static constexpr stage_rate_kind_e KIND = stage_rate_kind_e::one_to_one;
};

template <sample_c SampleT, sample_c TapT, std::size_t Extent>
struct stage_rate_traits_t<fir_decimator_t<SampleT, TapT, Extent>>
{
  static constexpr stage_rate_kind_e KIND = stage_rate_kind_e::decimator;
};

template <sample_c SampleT, std::size_t Stages>
struct stage_rate_traits_t<cic_decimator_t<SampleT, Stages>>
{
  static constexpr stage_rate_kind_e KIND = stage_rate_kind_e::decimator;
};

#if SIG_HOSTED
template <sample_c SampleT, sample_c TapT>
struct stage_rate_traits_t<fir_interpolator_t<SampleT, TapT>>
{
  static constexpr stage_rate_kind_e KIND = stage_rate_kind_e::interpolator;
};
#endif

template <sample_c SampleT, std::size_t Stages>
struct stage_rate_traits_t<cic_interpolator_t<SampleT, Stages>>
{
  static constexpr stage_rate_kind_e KIND = stage_rate_kind_e::interpolator;
};

template <typename Stage, typename InT>
concept sample_step_c = requires(std::remove_cvref_t<Stage>& stage, InT x)
{
  { stage.step(x) };
} && (!std::is_void_v<decltype(std::declval<std::remove_cvref_t<Stage>&>().step(std::declval<InT>()))>);

template <typename Stage, typename InT, typename OutT>
concept block_process_count_c = requires(
    std::remove_cvref_t<Stage>& stage,
    std::span<const InT> in,
    std::span<OutT> out)
{
  { stage.process(in, out) } -> std::convertible_to<std::size_t>;
};

template <typename Stage, typename InT, typename OutT>
concept block_process_pair_c = requires(
    std::remove_cvref_t<Stage>& stage,
    std::span<const InT> in,
    std::span<OutT> out)
{
  { stage.process(in, out).consumed } -> std::convertible_to<std::size_t>;
  { stage.process(in, out).produced } -> std::convertible_to<std::size_t>;
};

namespace detail
{

template <typename Stage, typename InT, typename = void>
struct stage_output_impl_t
{
};

// Priority 1: Stage declares `pipe_output_t` or `template pipe_output_for_t<InT>`.
template <typename Stage, typename InT>
  requires requires { typename std::remove_cvref_t<Stage>::template pipe_output_for_t<InT>; }
struct stage_output_impl_t<Stage, InT, void>
{
  using type = typename std::remove_cvref_t<Stage>::template pipe_output_for_t<InT>;
};

template <typename Stage, typename InT>
  requires (!requires { typename std::remove_cvref_t<Stage>::template pipe_output_for_t<InT>; }) &&
           requires { typename std::remove_cvref_t<Stage>::pipe_output_t; }
struct stage_output_impl_t<Stage, InT, void>
{
  using type = typename std::remove_cvref_t<Stage>::pipe_output_t;
};

// Priority 2: Single-sample `step(InT) -> OutT`.
template <typename Stage, typename InT>
  requires (!requires { typename std::remove_cvref_t<Stage>::template pipe_output_for_t<InT>; }) &&
           (!requires { typename std::remove_cvref_t<Stage>::pipe_output_t; }) &&
           sample_step_c<Stage, InT>
struct stage_output_impl_t<Stage, InT, void>
{
  using type = std::remove_cvref_t<decltype(std::declval<std::remove_cvref_t<Stage>&>().step(std::declval<InT>()))>;
};

// Priority 3: Stage defines `output_t` (e.g. fir_decimator_t, fir_interpolator_t, polyphase_resampler_t).
template <typename Stage, typename InT>
  requires (!requires { typename std::remove_cvref_t<Stage>::template pipe_output_for_t<InT>; }) &&
           (!requires { typename std::remove_cvref_t<Stage>::pipe_output_t; }) &&
           (!sample_step_c<Stage, InT>) &&
           requires { typename std::remove_cvref_t<Stage>::output_t; }
struct stage_output_impl_t<Stage, InT, void>
{
  using type = typename std::remove_cvref_t<Stage>::output_t;
};

// Priority 4: Homogeneous block processor `process(span<const InT>, span<InT>)` (e.g. cic_decimator_t, symbol_sync_gardner_t).
template <typename Stage, typename InT>
  requires (!requires { typename std::remove_cvref_t<Stage>::template pipe_output_for_t<InT>; }) &&
           (!requires { typename std::remove_cvref_t<Stage>::pipe_output_t; }) &&
           (!sample_step_c<Stage, InT>) &&
           (!requires { typename std::remove_cvref_t<Stage>::output_t; }) &&
           (block_process_count_c<Stage, InT, InT> || block_process_pair_c<Stage, InT, InT>)
struct stage_output_impl_t<Stage, InT, void>
{
  using type = InT;
};

} // namespace detail

template <typename Stage, typename InT>
using stage_output_t = typename detail::stage_output_impl_t<Stage, InT>::type;

template <typename Stage, typename InT>
concept pipe_stage_for_c = requires
{
  typename stage_output_t<Stage, InT>;
} && (block_process_pair_c<Stage, InT, stage_output_t<Stage, InT>> ||
      block_process_count_c<Stage, InT, stage_output_t<Stage, InT>> ||
      sample_step_c<Stage, InT>);

// Loose syntactic concept recognizing DSP blocks and pipeline adapters for `operator|`
// without colliding with built-in arithmetic/enum bitwise `|` or `std::ranges` views.
template <typename T>
concept pipe_node_c = std::is_class_v<std::remove_cvref_t<T>> &&
    (requires { std::remove_cvref_t<T>::IS_SIG_PIPE_NODE; } ||
     requires(std::remove_cvref_t<T>& s, float rf, std::span<const float> r_in, std::span<float> r_out)
     {
       s.process(r_in, r_out);
     } ||
     requires(std::remove_cvref_t<T>& s, std::span<const std::complex<float>> c_in, std::span<std::complex<float>> c_out)
     {
       s.process(c_in, c_out);
     } ||
     requires(std::remove_cvref_t<T>& s, std::span<const double> d_in, std::span<double> d_out)
     {
       s.process(d_in, d_out);
     } ||
     requires(std::remove_cvref_t<T>& s, std::span<const std::complex<double>> z_in, std::span<std::complex<double>> z_out)
     {
       s.process(z_in, z_out);
     } ||
     requires(std::remove_cvref_t<T>& s, std::span<const float> r_in, std::span<std::complex<float>> c_out)
     {
       s.process(r_in, c_out);
     } ||
     requires(std::remove_cvref_t<T>& s, float x) { s.step(x); } ||
     requires(std::remove_cvref_t<T>& s, std::complex<float> x) { s.step(x); });

// ---------------------------------------------------------------------------
// Sample positions through a chain.
//
// A stage that reports positions maps a position on its output axis to the
// input instant it represents. Anything a chain cannot prove keeps the rate --
// a decimating or interpolating kind, anything with factor(), rate() or
// max_expansion(), or a process() that reports consumed and produced
// separately -- must report them, or asking the chain for positions is a
// compile-time error. Only stages that provably run 1:1 may stay silent, and
// they count as the identity with no delay: a filter that has a delay should
// say so with group_delay() and input_position().

template <typename Stage>
concept positioned_stage_c = requires(const std::remove_cvref_t<Stage>& s, sample_pos_t p)
{
  { s.input_position(p) } -> std::same_as<sample_pos_t>;
};

template <typename Stage>
concept delayed_stage_c = requires(const std::remove_cvref_t<Stage>& s)
{
  { s.group_delay() } -> std::convertible_to<double>;
};

namespace detail
{

template <typename S, typename T>
concept pair_process_for_c = requires(S& s, std::span<const T> in, std::span<T> out)
{
  s.process(in, out).consumed;
};

} // namespace detail

template <typename Stage>
concept rate_changing_stage_c =
    stage_rate_traits_t<std::remove_cvref_t<Stage>>::KIND != stage_rate_kind_e::one_to_one ||
    requires(const std::remove_cvref_t<Stage>& s) { s.factor(); } ||
    requires(const std::remove_cvref_t<Stage>& s) { s.rate(); } ||
    requires(const std::remove_cvref_t<Stage>& s) { s.max_expansion(); } ||
    detail::pair_process_for_c<std::remove_cvref_t<Stage>, float> ||
    detail::pair_process_for_c<std::remove_cvref_t<Stage>, double> ||
    detail::pair_process_for_c<std::remove_cvref_t<Stage>, std::complex<float>> ||
    detail::pair_process_for_c<std::remove_cvref_t<Stage>, std::complex<double>>;

template <typename Stage>
concept position_ready_stage_c = positioned_stage_c<Stage> || !rate_changing_stage_c<Stage>;

namespace detail
{

template <typename Stage>
[[nodiscard]] constexpr auto stage_input_position(const Stage& s, sample_pos_t out) noexcept -> sample_pos_t
{
  if constexpr (positioned_stage_c<Stage>)
  {
    return s.input_position(out);
  }
  else
  {
    return out;
  }
}

template <typename Stage>
[[nodiscard]] constexpr auto stage_group_delay(const Stage& s) noexcept -> double
{
  if constexpr (delayed_stage_c<Stage>)
  {
    return static_cast<double>(s.group_delay());
  }
  else
  {
    return 0.0;
  }
}

// The output position whose input position is `in`: the inverse of a stage's
// (or chain's) input_position(), which moving a tag from an input sample to
// the output that carries it needs. Linearized at `frontier`, an output index
// the map has state for, then one correcting step: exact up to rounding for
// fixed-ratio maps and close for the rest, whose spacing barely moves over a
// step.
template <typename InputPositionFn>
[[nodiscard]] constexpr auto invert_input_position(
    const InputPositionFn& input_position,
    sample_pos_t in,
    sample_pos_t frontier) noexcept -> sample_pos_t
{
  const sample_pos_t p0 = input_position(frontier);
  const double slope = input_position(frontier + 1.0) - p0;
  if (!(slope > 0.0))
  {
    return frontier;
  }
  sample_pos_t x = frontier + (in - p0) / slope;
  x = x + (in - input_position(x)) / slope;
  return x;
}

template <typename Stage>
[[nodiscard]] constexpr auto stage_output_position(
    const Stage& s,
    sample_pos_t in,
    sample_pos_t frontier) noexcept -> sample_pos_t
{
  return invert_input_position(
      [&s](sample_pos_t x) noexcept { return stage_input_position(s, x); },
      in,
      frontier);
}

// The first whole output at or after output position `x`. Positions that miss
// an integer by rounding alone (1e-9 of a sample) count as that integer, so an
// output that represents an instant exactly is not skipped for a rounding
// error.
[[nodiscard]] constexpr auto first_output_at_or_after(sample_pos_t x) noexcept -> int64_t
{
  constexpr double ROUNDING = 1e-9;
  return x.frac <= ROUNDING ? x.index : x.index + 1;
}

} // namespace detail

namespace detail
{

template <typename Stage>
[[nodiscard]] constexpr auto stage_max_output_per_input(const Stage& stage) noexcept -> std::size_t
{
  using raw_t = std::remove_cvref_t<Stage>;
  if constexpr (stage_rate_traits_t<raw_t>::KIND == stage_rate_kind_e::interpolator)
  {
    const std::size_t f = stage.factor();
    return f > 0 ? f : 1U;
  }
  else if constexpr (requires { { stage.max_expansion() } -> std::convertible_to<std::size_t>; })
  {
    const auto g = static_cast<std::size_t>(stage.max_expansion());
    return g > 0 ? g : 1U;
  }
  else if constexpr (requires { { stage.rate() } -> std::convertible_to<double>; })
  {
    const double r = static_cast<double>(stage.rate());
    if (r > 1.0)
    {
      return static_cast<std::size_t>(std::ceil(r)) + 1U;
    }
    return 1U;
  }
  else
  {
    return 1U;
  }
}

template <typename InT, typename OutT, typename Stage>
[[nodiscard]] constexpr auto invoke_stage(
    Stage& stage,
    std::span<const InT> in,
    std::span<OutT> out) noexcept -> pipe_io_t
{
  using raw_t = std::remove_cvref_t<Stage>;
  if (in.empty() || out.empty())
  {
    return {0, 0};
  }

  if constexpr (block_process_pair_c<raw_t, InT, OutT>)
  {
    const auto res = stage.process(in, out);
    return {static_cast<std::size_t>(res.consumed), static_cast<std::size_t>(res.produced)};
  }
  else if constexpr (stage_rate_traits_t<raw_t>::KIND == stage_rate_kind_e::decimator)
  {
    const std::size_t factor = std::max<std::size_t>(stage.factor(), 1);
    // Guarantee `produced` never exceeds `out.size()` regardless of initial phase,
    // ensuring 100% of `in_slice` is consumed without losing track of consumed count.
    const std::size_t safe_max_in = (out.size() - 1) * factor + 1;
    const std::size_t max_in = std::min(in.size(), safe_max_in);
    const std::size_t prod = stage.process(in.first(max_in), out);
    return {max_in, prod};
  }
  else if constexpr (stage_rate_traits_t<raw_t>::KIND == stage_rate_kind_e::interpolator)
  {
    const std::size_t factor = std::max<std::size_t>(stage.factor(), 1);
    const std::size_t prod = stage.process(in, out);
    return {prod / factor, prod};
  }
  else if constexpr (block_process_count_c<raw_t, InT, OutT>)
  {
    const std::size_t n = stage.process(in, out);
    return {n, n};
  }
  else
  {
    static_assert(sample_step_c<raw_t, InT>, "Stage does not satisfy block or sample DSP interface");
    const std::size_t n = std::min(in.size(), out.size());
    for (std::size_t k = 0; k < n; ++k)
    {
      out[k] = stage.step(in[k]);
    }
    return {n, n};
  }
}

} // namespace detail

} // namespace sig
