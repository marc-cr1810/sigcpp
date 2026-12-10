// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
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
    return detail::invert_input_position(
        [this](sample_pos_t x) noexcept { return this->template input_position<Enable>(x); },
        in,
        sample_pos_t{static_cast<int64_t>(m_produced), 0.0});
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
      std::span<pipe_output_for_t<std::remove_const_t<InT>>, OutExtent> out) noexcept -> io_count_t
  {
    using clean_in_t = std::remove_const_t<InT>;
    using out_t = pipe_output_for_t<clean_in_t>;
    const std::span<const clean_in_t> cin{in.data(), in.size()};
    const std::span<out_t> dout{out.data(), out.size()};
    if (cin.empty() || dout.empty())
    {
      return {0, 0};
    }

    io_count_t io{};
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

  // Fill state of the tiles between stages during one process() call.
  struct tile_state_t
  {
    std::array<std::size_t, NUM_STAGES - 1> fill{};
    // The stage that writes tile k stopped short of its input because the
    // tile had no more room: what is in it is all it will get for now.
    std::array<bool, NUM_STAGES - 1> stalled{};
    std::size_t consumed = 0;
    std::size_t admitted = 0;
    std::size_t produced = 0;
    bool progress = false;
  };

  // Each stage runs on a full tile, not on whatever the stage before it made
  // from one tile of input. The difference is a decimator: run once per input
  // tile, a x4 decimator hands every later stage a quarter tile, and each of
  // those stages pays its per-call setup four times as often. So a stage runs
  // when its input tile is full, when the stage feeding it is stalled on room,
  // or when everything upstream has drained -- which also means a stage that
  // takes only part of its input keeps the rest for its next run.
  //
  // The input admitted at a time is capped so that everything it can become
  // fits in what is left of `out`; every admitted sample is through the chain
  // by the return, so nothing is held between calls and process() keeps its
  // stack-only tiles.
  template <typename InT, std::size_t... BoundaryIs>
  constexpr auto process_tiled(
      std::span<const InT> in,
      std::span<pipe_output_for_t<InT>> out,
      std::index_sequence<BoundaryIs...>) noexcept -> io_count_t
  {
    std::tuple<static_buffer_t<mid_type_at_t<InT, BoundaryIs>, TileN>...> tiles{};
    tile_state_t st{};
    const std::size_t gain = std::max<std::size_t>(downstream_expansion_from<0>(), 1U);

    // Rounds: admit what the remaining room can surely take, then run until
    // nothing moves, which leaves every tile empty. A decimating chain turns a
    // round's input into far fewer outputs than the bound allows for, so it
    // goes round again with the room that is left.
    while (st.consumed < in.size())
    {
      const std::size_t room = (out.size() - st.produced) / gain;
      if (room == 0)
      {
        break;
      }
      st.admitted = st.consumed + std::min(in.size() - st.consumed, room);
      do
      {
        st.progress = false;
        sweep<InT, 0>(tiles, st, in, out);
      } while (st.progress);
      // A round ends only once every tile has drained. A stage that would not
      // take its input with room to write would leave samples here, and they
      // would be lost with the stack frame; no stage in the library does, and
      // a stage of your own must not either.
      assert(std::all_of(st.fill.begin(), st.fill.end(), [](std::size_t f) { return f == 0; }));
      if (st.consumed < st.admitted)
      {
        // The first stage would not take admitted input with room to put it:
        // it needs more than this call can give (a block-based stage), so stop
        // and report where to resume.
        break;
      }
    }

    return {st.consumed, st.produced};
  }

  template <typename InT, std::size_t K, typename TilesTuple>
  constexpr auto sweep(
      TilesTuple& tiles,
      tile_state_t& st,
      std::span<const InT> in,
      std::span<pipe_output_for_t<InT>> out) noexcept -> void
  {
    if constexpr (K == 0)
    {
      auto& dst = std::get<0>(tiles);
      if (st.consumed < st.admitted && st.fill[0] < TileN)
      {
        const auto io = detail::invoke_stage<InT, mid_type_at_t<InT, 0>>(
            std::get<0>(m_stages), in.subspan(st.consumed, st.admitted - st.consumed),
            dst.span().subspan(st.fill[0]));
        st.consumed += io.consumed;
        st.fill[0] += io.produced;
        st.stalled[0] = st.consumed < st.admitted;
        st.progress = st.progress || io.consumed > 0 || io.produced > 0;
      }
    }
    else
    {
      using cur_in_t = mid_type_at_t<InT, K - 1>;
      auto& src = std::get<K - 1>(tiles);
      const std::size_t n = st.fill[K - 1];
      bool upstream_done = st.consumed == st.admitted;
      for (std::size_t j = 0; j + 1 < K; ++j)
      {
        upstream_done = upstream_done && st.fill[j] == 0;
      }
      if (n > 0 && (n == TileN || st.stalled[K - 1] || upstream_done))
      {
        const std::span<const cur_in_t> cur_in = src.span().first(n);
        io_count_t io{};
        if constexpr (K + 1 == NUM_STAGES)
        {
          io = detail::invoke_stage<cur_in_t, pipe_output_for_t<InT>>(std::get<K>(m_stages), cur_in,
                                                                     out.subspan(st.produced));
          st.produced += io.produced;
        }
        else
        {
          auto& dst = std::get<K>(tiles);
          io = detail::invoke_stage<cur_in_t, mid_type_at_t<InT, K>>(std::get<K>(m_stages), cur_in,
                                                                    dst.span().subspan(st.fill[K]));
          st.fill[K] += io.produced;
          st.stalled[K] = io.consumed < n;
        }
        // Whatever this stage left stays at the front of its tile.
        std::copy(src.data() + io.consumed, src.data() + n, src.data());
        st.fill[K - 1] = n - io.consumed;
        st.stalled[K - 1] = false;
        st.progress = st.progress || io.consumed > 0 || io.produced > 0;
      }
    }

    if constexpr (K + 1 < NUM_STAGES)
    {
      sweep<InT, K + 1>(tiles, st, in, out);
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
