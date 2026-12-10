// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/pipe/concepts.hpp"

namespace sig
{

// Samples per L1 tile. Measured, not guessed: 4M samples through
// ci16->cf32 | mix_down | fir_decimator_t x4 with 33 taps, one configuration
// per process and pinned to a P-core, milliseconds:
//
//   tile      no AGC   + AGC (block gain)
//   64         35.25        36.57
//   128        28.05        29.28
//   256        24.92        25.75
//   512        22.27        23.89
//   2048       21.11        25.34
//   4096       21.09        25.88
//   separate   26.93        30.23
//
// 256 to 2048 are all within about 5% and 512 sits in the middle of that
// plateau, so it stays. Smaller tiles lose clearly: at 64 the per-tile call
// into each stage stops being amortized.
//
// This used to be the other way round. A reviewer measuring an earlier version
// found 64 always best and 512 never, which was true then -- the per-sample
// blocks underneath were slow enough to hide the per-tile overhead, so only the
// cache footprint mattered. Once the blocks moved to one dispatched call per
// block, tile size started trading cache footprint against call overhead, and
// the optimum moved up by three octaves. Re-measure this after any change to
// the kernels, not after a change to this file.
inline constexpr std::size_t DEFAULT_PIPE_TILE_SAMPLES = 512;

namespace detail
{

template <typename InT, typename... Stages>
struct chain_output_impl_t;

template <typename InT, typename Stage0>
struct chain_output_impl_t<InT, Stage0>
{
  using type = stage_output_t<Stage0, InT>;
};

template <typename InT, typename Stage0, typename Stage1, typename... Rest>
struct chain_output_impl_t<InT, Stage0, Stage1, Rest...>
{
  using mid_t = stage_output_t<Stage0, InT>;
  using type = typename chain_output_impl_t<mid_t, Stage1, Rest...>::type;
};

template <std::size_t TargetIdx, std::size_t CurIdx, typename CurInT, typename... Stages>
struct stage_input_at_impl_t;

template <std::size_t TargetIdx, typename CurInT, typename Stage0, typename... Rest>
struct stage_input_at_impl_t<TargetIdx, TargetIdx, CurInT, Stage0, Rest...>
{
  using type = CurInT;
};

template <std::size_t TargetIdx, std::size_t CurIdx, typename CurInT, typename Stage0, typename... Rest>
  requires (CurIdx < TargetIdx)
struct stage_input_at_impl_t<TargetIdx, CurIdx, CurInT, Stage0, Rest...>
{
  using next_in_t = stage_output_t<Stage0, CurInT>;
  using type = typename stage_input_at_impl_t<TargetIdx, CurIdx + 1, next_in_t, Rest...>::type;
};

template <typename InT, typename... Stages>
consteval auto all_stages_steppable() noexcept -> bool
{
  if constexpr (sizeof...(Stages) == 0)
  {
    return false;
  }
  else
  {
    return []<std::size_t... Is>(std::index_sequence<Is...>) consteval -> bool
    {
      return (sample_step_c<
                  std::tuple_element_t<Is, std::tuple<Stages...>>,
                  typename stage_input_at_impl_t<Is, 0, InT, Stages...>::type> &&
              ...);
    }(std::make_index_sequence<sizeof...(Stages)>{});
  }
}

} // namespace detail

// Compile-time L1-cache-tiled DSP pipeline (`Stage0 | Stage1 | ... | StageN`).
//
// Fuses an arbitrary sequence of 1:1, decimating, interpolating, and fractional
// resampling DSP blocks into cache-resident tiles (`static_buffer_t<MidT, TileN>`)
// allocated solely on the stack inside `process()`.
//
// Lvalues passed into `operator|` bind by reference (`Stage&`, zero copy, directly
// updating caller-owned filter/PLL/AGC state), while rvalue temporaries (`scale_stage`,
// `map_stage`, inline `fir_t{...}`) are owned by value inside the chain.
template <std::size_t TileN, typename... Stages>
class pipe_chain_t
{
  static_assert(TileN >= 16, "Pipeline L1 tile capacity must be at least 16 samples");
  static_assert(sizeof...(Stages) >= 1, "pipe_chain_t requires at least one stage");

public:
  static constexpr bool IS_SIG_PIPE_NODE = true;
  static constexpr std::size_t NUM_STAGES = sizeof...(Stages);
  static constexpr std::size_t TILE_SAMPLES = TileN;

  template <typename InT>
  using pipe_output_for_t = typename detail::chain_output_impl_t<InT, Stages...>::type;

  explicit constexpr pipe_chain_t(std::tuple<Stages...> stages) noexcept
      : m_stages(std::move(stages))
  {
  }

  [[nodiscard]] constexpr auto stages() noexcept -> std::tuple<Stages...>&
  {
    return m_stages;
  }

  [[nodiscard]] constexpr auto stages() const noexcept -> const std::tuple<Stages...>&
  {
    return m_stages;
  }

  template <std::size_t Idx>
  [[nodiscard]] constexpr auto stage() noexcept -> auto&
  {
    return std::get<Idx>(m_stages);
  }

  template <std::size_t Idx>
  [[nodiscard]] constexpr auto stage() const noexcept -> const auto&
  {
    return std::get<Idx>(m_stages);
  }

  // Reset all stages in the chain that expose a `.reset()` member function,
  // and the chain's own sample counts, which restarts both position axes.
  constexpr auto reset() noexcept -> void
  {
    reset_impl(std::make_index_sequence<NUM_STAGES>{});
    m_consumed = 0;
    m_produced = 0;
  }

  // Samples taken from the chain's input and written to its output since
  // construction or reset().
  [[nodiscard]] constexpr auto consumed() const noexcept -> uint64_t
  {
    return m_consumed;
  }

  [[nodiscard]] constexpr auto produced() const noexcept -> uint64_t
  {
    return m_produced;
  }

  // ---- Sample positions through rate changes ------------------------------
  //
  // input_position(k) is the instant on the chain's input that output k
  // represents, both counted from reset(): through every decimator,
  // interpolator, resampler and symbol sync, with each filter's delay taken
  // out. A detection found at out[j] of a call that started after `before`
  // outputs is at input_position(before + j) -- a timestamp, to a fraction of
  // an input sample, with no bookkeeping by the caller.
  //
  // How exact it is follows from the stages; see each one's input_position().
  // Fixed-ratio stages are exact at any index. The arbitrary resampler and the
  // symbol syncs are exact for recent outputs and extrapolate for old ones.
  // 1:1 stages that do not report positions count as the identity with no
  // delay, and a rate-changing stage that does not is a compile-time error.
  //
  // Positions are counted from when the stages were last reset together. A
  // stage bound by reference that ran before joining the chain shifts the axis
  // until the chain is reset.
  template <bool Enable = true>
  [[nodiscard]] constexpr auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    static_assert(Enable && (position_ready_stage_c<Stages> && ...),
                  "pipe_chain_t::input_position: a stage in this chain changes the sample rate but has no "
                  "input_position(sample_pos_t) member, so the chain cannot say where its outputs came from. "
                  "Give that stage input_position() (and group_delay(), if it has a delay).");
    return input_position_from<NUM_STAGES - 1>(out);
  }

  [[nodiscard]] constexpr auto input_position(uint64_t out_index) const noexcept -> sample_pos_t
  {
    return input_position(sample_pos_t{static_cast<int64_t>(out_index), 0.0});
  }

  // The chain-output position that represents input instant `in` -- the
  // inverse of input_position(), which is what moving a tag from an input
  // sample to the output that carries it needs. Usually fractional; the first
  // output at or after the instant is its ceiling.
  //
  // Solved by linearizing the chain at its output frontier and taking a second
  // step from there, which is exact up to rounding for fixed-ratio chains and
  // close for the rest, whose spacing barely moves over a step.
  template <bool Enable = true>
  [[nodiscard]] constexpr auto output_position(sample_pos_t in) const noexcept -> sample_pos_t
  {
    const sample_pos_t x0{static_cast<int64_t>(m_produced), 0.0};
    const sample_pos_t p0 = input_position<Enable>(x0);
    const double slope = input_position<Enable>(x0 + 1.0) - p0;
    if (!(slope > 0.0))
    {
      return x0;
    }
    sample_pos_t x = x0 + (in - p0) / slope;
    x = x + (in - input_position<Enable>(x)) / slope;
    return x;
  }

  // Input samples by which the chain's output trails what it represents, at
  // most: each stage's group_delay() carried back to the chain's input rate
  // and summed, with the rates taken at the current output frontier. That is
  // how many more input samples to feed to flush out the output representing
  // the last real one. Stages that do not report a delay count as zero.
  template <bool Enable = true>
  [[nodiscard]] constexpr auto group_delay() const noexcept -> double
  {
    std::array<double, NUM_STAGES> slope{};
    std::array<double, NUM_STAGES> delay{};
    collect_rates<NUM_STAGES - 1, Enable>(sample_pos_t{static_cast<int64_t>(m_produced), 0.0}, slope, delay);
    double total = 0.0;
    double in_per_stage_in = 1.0;
    for (std::size_t s = 0; s < NUM_STAGES; ++s)
    {
      total += delay[s] * in_per_stage_in;
      in_per_stage_in *= slope[s];
    }
    return total;
  }

  [[nodiscard]] constexpr auto max_expansion() const noexcept -> std::size_t
  {
    return downstream_expansion_from<0>();
  }

  // Single-sample register-fused evaluation when all stages support `.step(x)`.
  template <typename InT>
    requires (detail::all_stages_steppable<InT, Stages...>())
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(InT x) noexcept -> pipe_output_for_t<InT>
  {
    return step_from<InT, 0>(x);
  }

  // L1-tiled streaming block execution with zero dynamic heap allocations.
  // Accepts any `std::span` (mutable, const, fixed-extent, or dynamic-extent).
  template <typename InT, std::size_t InExtent = std::dynamic_extent, std::size_t OutExtent = std::dynamic_extent>
  constexpr auto process(
      std::span<InT, InExtent> in,
      std::span<pipe_output_for_t<std::remove_const_t<InT>>, OutExtent> out) noexcept -> pipe_io_t
  {
    using clean_in_t = std::remove_const_t<InT>;
    using out_t = pipe_output_for_t<clean_in_t>;
    const std::span<const clean_in_t> cin{in.data(), in.size()};
    const std::span<out_t> dout{out.data(), out.size()};
    if (cin.empty() || dout.empty())
    {
      return {0, 0};
    }

    pipe_io_t io{};
    if constexpr (NUM_STAGES == 1)
    {
      io = detail::invoke_stage<clean_in_t, out_t>(std::get<0>(m_stages), cin, dout);
    }
    else
    {
      io = process_tiled<clean_in_t>(cin, dout, std::make_index_sequence<NUM_STAGES - 1>{});
    }
    m_consumed += io.consumed;
    m_produced += io.produced;
    return io;
  }

private:
  template <std::size_t Idx>
  [[nodiscard]] constexpr auto input_position_from(sample_pos_t x) const noexcept -> sample_pos_t
  {
    const sample_pos_t y = detail::stage_input_position(std::get<Idx>(m_stages), x);
    if constexpr (Idx == 0)
    {
      return y;
    }
    else
    {
      return input_position_from<Idx - 1>(y);
    }
  }

  template <std::size_t Idx, bool Enable>
  constexpr auto collect_rates(
      sample_pos_t x,
      std::array<double, NUM_STAGES>& slope,
      std::array<double, NUM_STAGES>& delay) const noexcept -> void
  {
    static_assert(Enable && (position_ready_stage_c<Stages> && ...),
                  "pipe_chain_t::group_delay: a stage in this chain changes the sample rate but has no "
                  "input_position(sample_pos_t) member, so the chain cannot carry its delay back to the input.");
    const auto& st = std::get<Idx>(m_stages);
    const sample_pos_t y = detail::stage_input_position(st, x);
    slope[Idx] = detail::stage_input_position(st, x + 1.0) - y;
    delay[Idx] = detail::stage_group_delay(st);
    if constexpr (Idx > 0)
    {
      collect_rates<Idx - 1, Enable>(y, slope, delay);
    }
  }

  template <std::size_t... Is>
  constexpr auto reset_impl(std::index_sequence<Is...>) noexcept -> void
  {
    (reset_one(std::get<Is>(m_stages)), ...);
  }

  template <typename StageT>
  static constexpr auto reset_one(StageT& s) noexcept -> void
  {
    if constexpr (requires { s.reset(); })
    {
      s.reset();
    }
  }

  template <typename In0, std::size_t Idx, typename CurT>
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step_from(CurT x) noexcept -> pipe_output_for_t<In0>
  {
    auto y = std::get<Idx>(m_stages).step(x);
    if constexpr (Idx + 1 == NUM_STAGES)
    {
      return y;
    }
    else
    {
      return step_from<In0, Idx + 1>(y);
    }
  }

  template <std::size_t StartIdx>
  [[nodiscard]] constexpr auto downstream_expansion_from() const noexcept -> std::size_t
  {
    if constexpr (StartIdx >= NUM_STAGES)
    {
      return 1U;
    }
    else
    {
      const std::size_t g = detail::stage_max_output_per_input(std::get<StartIdx>(m_stages));
      return g * downstream_expansion_from<StartIdx + 1>();
    }
  }

  template <typename InT, std::size_t boundary_idx>
  using mid_type_at_t = stage_output_t<
      std::tuple_element_t<boundary_idx, std::tuple<Stages...>>,
      typename detail::stage_input_at_impl_t<boundary_idx, 0, InT, Stages...>::type>;

  template <typename InT, std::size_t... BoundaryIs>
  constexpr auto process_tiled(
      std::span<const InT> in,
      std::span<pipe_output_for_t<InT>> out,
      std::index_sequence<BoundaryIs...>) noexcept -> pipe_io_t
  {
    std::tuple<static_buffer_t<mid_type_at_t<InT, BoundaryIs>, TileN>...> tiles{};

    // Maximum cumulative expansion across downstream stages [1 .. NUM_STAGES - 1].
    const std::size_t post_stage0_gain = std::max<std::size_t>(downstream_expansion_from<1>(), 1U);
    const std::size_t max_tile0_cap = std::max<std::size_t>(TileN / post_stage0_gain, 1U);

    std::size_t total_consumed = 0;
    std::size_t total_produced = 0;

    while (total_consumed < in.size() && total_produced < out.size())
    {
      const std::size_t rem_out = out.size() - total_produced;
      if (rem_out < post_stage0_gain)
      {
        break;
      }

      const std::size_t cap0 = std::min(max_tile0_cap, rem_out / post_stage0_gain);
      auto span0 = std::get<0>(tiles).span().first(cap0);
      const auto io0 = detail::invoke_stage<InT, mid_type_at_t<InT, 0>>(
          std::get<0>(m_stages),
          in.subspan(total_consumed),
          span0);

      if (io0.consumed == 0 && io0.produced == 0)
      {
        break;
      }
      total_consumed += io0.consumed;

      const std::size_t produced_last = run_downstream<InT, 1>(
          tiles,
          io0.produced,
          out.subspan(total_produced));
      total_produced += produced_last;
    }

    return {total_consumed, total_produced};
  }

  template <typename InT, std::size_t StageIdx, typename TilesTuple>
  constexpr auto run_downstream(
      TilesTuple& tiles,
      std::size_t prev_count,
      std::span<pipe_output_for_t<InT>> final_out) noexcept -> std::size_t
  {
    if (prev_count == 0)
    {
      return 0;
    }

    using cur_in_t = mid_type_at_t<InT, StageIdx - 1>;
    const std::span<const cur_in_t> cur_in = std::get<StageIdx - 1>(tiles).span().first(prev_count);

    if constexpr (StageIdx + 1 == NUM_STAGES)
    {
      using final_out_t = pipe_output_for_t<InT>;
      const auto io = detail::invoke_stage<cur_in_t, final_out_t>(
          std::get<StageIdx>(m_stages),
          cur_in,
          final_out);
      return io.produced;
    }
    else
    {
      using cur_out_t = mid_type_at_t<InT, StageIdx>;
      const auto io = detail::invoke_stage<cur_in_t, cur_out_t>(
          std::get<StageIdx>(m_stages),
          cur_in,
          std::get<StageIdx>(tiles).span());
      return run_downstream<InT, StageIdx + 1>(tiles, io.produced, final_out);
    }
  }

  std::tuple<Stages...> m_stages;
  uint64_t m_consumed = 0;
  uint64_t m_produced = 0;
};

namespace detail
{

template <typename T>
struct is_pipe_chain_t : std::false_type
{
};

template <std::size_t TileN, typename... Stages>
struct is_pipe_chain_t<pipe_chain_t<TileN, Stages...>> : std::true_type
{
};

template <typename T>
inline constexpr bool IS_PIPE_CHAIN_V = is_pipe_chain_t<std::remove_cvref_t<T>>::value;

template <typename ChainT>
[[nodiscard]] constexpr auto forward_chain_stages(ChainT&& chain) noexcept -> decltype(auto)
{
  if constexpr (std::is_lvalue_reference_v<ChainT>)
  {
    return chain.stages();
  }
  else
  {
    return std::move(chain.stages());
  }
}

} // namespace detail

// Explicit pipeline builder allowing custom L1 tile sizes (e.g., `make_pipeline<1024>(s0, s1, s2)`).
template <std::size_t TileN = DEFAULT_PIPE_TILE_SAMPLES, typename... Stages>
  requires (sizeof...(Stages) >= 1)
[[nodiscard]] constexpr auto make_pipeline(Stages&&... stages) noexcept -> pipe_chain_t<TileN, Stages...>
{
  return pipe_chain_t<TileN, Stages...>(std::tuple<Stages...>(std::forward<Stages>(stages)...));
}

// `StageA | StageB` -> flattened `pipe_chain_t`.
template <typename Lhs, typename Rhs>
  requires pipe_node_c<Lhs> && pipe_node_c<Rhs> &&
           (!detail::IS_PIPE_CHAIN_V<Lhs>) && (!detail::IS_PIPE_CHAIN_V<Rhs>)
[[nodiscard]] constexpr auto operator|(Lhs&& lhs, Rhs&& rhs) noexcept
    -> pipe_chain_t<DEFAULT_PIPE_TILE_SAMPLES, Lhs, Rhs>
{
  return pipe_chain_t<DEFAULT_PIPE_TILE_SAMPLES, Lhs, Rhs>(
      std::tuple<Lhs, Rhs>(std::forward<Lhs>(lhs), std::forward<Rhs>(rhs)));
}

// `pipe_chain_t | StageB` -> flattened `pipe_chain_t<TileN, Stages..., Rhs>`.
template <typename Lhs, typename Rhs>
  requires detail::IS_PIPE_CHAIN_V<Lhs> && pipe_node_c<Rhs> && (!detail::IS_PIPE_CHAIN_V<Rhs>)
[[nodiscard]] constexpr auto operator|(Lhs&& lhs, Rhs&& rhs) noexcept
{
  using raw_lhs_t = std::remove_cvref_t<Lhs>;
  constexpr std::size_t TILE_N = raw_lhs_t::TILE_SAMPLES;
  auto merged = std::tuple_cat(
      detail::forward_chain_stages(std::forward<Lhs>(lhs)),
      std::tuple<Rhs>(std::forward<Rhs>(rhs)));
  return [&]<typename... All>(std::tuple<All...>&& tup)
  {
    return pipe_chain_t<TILE_N, All...>(std::move(tup));
  }(std::move(merged));
}

// `StageA | pipe_chain_t` -> flattened `pipe_chain_t<TileN, Lhs, Stages...>`.
template <typename Lhs, typename Rhs>
  requires pipe_node_c<Lhs> && (!detail::IS_PIPE_CHAIN_V<Lhs>) && detail::IS_PIPE_CHAIN_V<Rhs>
[[nodiscard]] constexpr auto operator|(Lhs&& lhs, Rhs&& rhs) noexcept
{
  using raw_rhs_t = std::remove_cvref_t<Rhs>;
  constexpr std::size_t TILE_N = raw_rhs_t::TILE_SAMPLES;
  auto merged = std::tuple_cat(
      std::tuple<Lhs>(std::forward<Lhs>(lhs)),
      detail::forward_chain_stages(std::forward<Rhs>(rhs)));
  return [&]<typename... All>(std::tuple<All...>&& tup)
  {
    return pipe_chain_t<TILE_N, All...>(std::move(tup));
  }(std::move(merged));
}

// `pipe_chain_t | pipe_chain_t` -> flattened `pipe_chain_t`.
template <typename Lhs, typename Rhs>
  requires detail::IS_PIPE_CHAIN_V<Lhs> && detail::IS_PIPE_CHAIN_V<Rhs>
[[nodiscard]] constexpr auto operator|(Lhs&& lhs, Rhs&& rhs) noexcept
{
  using raw_lhs_t = std::remove_cvref_t<Lhs>;
  constexpr std::size_t TILE_N = raw_lhs_t::TILE_SAMPLES;
  auto merged = std::tuple_cat(
      detail::forward_chain_stages(std::forward<Lhs>(lhs)),
      detail::forward_chain_stages(std::forward<Rhs>(rhs)));
  return [&]<typename... All>(std::tuple<All...>&& tup)
  {
    return pipe_chain_t<TILE_N, All...>(std::move(tup));
  }(std::move(merged));
}

} // namespace sig
