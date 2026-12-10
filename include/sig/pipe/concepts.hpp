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

// What a chain reports as a stage's output when the stage cannot take the
// samples it is given: no `process(span<const InT>, span<Out>)` returning a
// count or `io_count_t`, and no `step(InT)`. It is never instantiated; its
// name is the diagnostic. A chain stops at the first one, so a call that does
// not compile names, in this type, the stage that broke it and the input it
// was handed:
//
//   no matching function for call to `process(span<iq16_t>, span<complex<float>>)`
//   ... span<sig::stage_cannot_take_input<sig::fir_t<...>, sig::iq16_t>> ...
template <typename Stage, typename InT>
struct stage_cannot_take_input;

namespace detail
{

template <typename T>
inline constexpr bool IS_STAGE_FAILURE_V = false;

template <typename Stage, typename InT>
inline constexpr bool IS_STAGE_FAILURE_V<stage_cannot_take_input<Stage, InT>> = true;

// Fallback: none of the ways below gives an output type.
template <typename Stage, typename InT, typename = void>
struct stage_output_impl_t
{
  using type = stage_cannot_take_input<std::remove_cvref_t<Stage>, InT>;
};

// Priority 1: Stage declares `pipe_output_t` or `template pipe_output_for_t<InT>`.
template <typename Stage, typename InT>
  requires requires { typename std::remove_cvref_t<Stage>::template pipe_output_for_t<InT>; }
struct stage_output_impl_t<Stage, InT, void>
{
  using type = typename std::remove_cvref_t<Stage>::template pipe_output_for_t<InT>;
};

// A declared output type counts only if the stage can take InT to make it.
template <typename Stage, typename InT, typename OutT>
concept takes_input_c = block_process_count_c<Stage, InT, OutT> || block_process_pair_c<Stage, InT, OutT> ||
                        sample_step_c<Stage, InT>;

template <typename Stage, typename InT>
  requires (!requires { typename std::remove_cvref_t<Stage>::template pipe_output_for_t<InT>; }) &&
           requires { typename std::remove_cvref_t<Stage>::pipe_output_t; } &&
           takes_input_c<Stage, InT, typename std::remove_cvref_t<Stage>::pipe_output_t>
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
           requires { typename std::remove_cvref_t<Stage>::output_t; } &&
           takes_input_c<Stage, InT, typename std::remove_cvref_t<Stage>::output_t>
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
  if constexpr (requires { { stage.max_expansion() } -> std::convertible_to<std::size_t>; })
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
    std::span<OutT> out) noexcept -> io_count_t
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
  else if constexpr (block_process_count_c<raw_t, InT, OutT>)
  {
    const std::size_t n = stage.process(in, out);
    return {n, n};
  }
  else
  {
    static_assert(sample_step_c<raw_t, InT>,
                  "sig pipe: a stage cannot take the samples it is given. It needs "
                  "process(std::span<const In>, std::span<Out>) returning a count or sig::io_count_t, or "
                  "step(In); the template arguments of this invoke_stage name the input and the stage.");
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
