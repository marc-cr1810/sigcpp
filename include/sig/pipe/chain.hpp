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

#if SIG_HOSTED
#include <chrono>
#endif

namespace sig
{

// Samples per tile. A chain built with `|` or `make_pipeline<>()` sizes its
// tiles itself (PIPE_TILE_AUTO): the largest power of two, from 64 to 4096,
// whose tiles -- one per stage boundary, on the stack inside process() --
// fit in SIG_PIPE_TILE_STACK_BYTES. `make_pipeline<N>()` fixes N instead.
//
// Larger tiles are faster: each stage pays its per-call setup once per tile.
// The receiver of docs/benchmarks.md (ci16 -> cf32 | mix | decimate x4 | AGC
// | resample, four cf32 boundaries), whole 1M input in one call, ms:
//
//   tile   64    128   256   512   1024  2048  4096
//   ms     16.9  13.5  10.8  9.52  8.88  8.51  8.35
//
// Small calls do not pay for large tiles, since the tiles are not cleared (see
// pipe_tile_t): a mix | decimate x4 | AGC chain fed 256 samples a call took
// 7.07 ms per 1M with 512-sample tiles and 7.37 with 4096. The limit is the
// stack. 64 KB for hosted builds gives that receiver 2048-sample tiles;
// freestanding builds, whose threads often have a few KB of stack, default to
// 16 KB, which is where the old fixed 512 put a four-boundary chain.
inline constexpr std::size_t PIPE_TILE_AUTO = 0;

#ifndef SIG_PIPE_TILE_STACK_BYTES
#if SIG_HOSTED
#define SIG_PIPE_TILE_STACK_BYTES 65536
#else
#define SIG_PIPE_TILE_STACK_BYTES 16384
#endif
#endif

inline constexpr std::size_t PIPE_TILE_STACK_BYTES = SIG_PIPE_TILE_STACK_BYTES;
inline constexpr std::size_t PIPE_TILE_MIN = 64;
inline constexpr std::size_t PIPE_TILE_MAX = 4096;

// The tile size `|` and `make_pipeline<>()` use.
inline constexpr std::size_t DEFAULT_PIPE_TILE_SAMPLES = PIPE_TILE_AUTO;

// Per-stage counters, filled by `chain.process(in, out, profile)`: how often
// each stage ran, what it took and gave, and the time inside it (hosted
// builds). Processing without a profile compiles to the same code as before,
// so the hook costs nothing unless used.
template <std::size_t NumStages>
struct pipe_profile_t
{
  struct stage_stats_t
  {
    uint64_t calls = 0;
    uint64_t consumed = 0;
    uint64_t produced = 0;
    uint64_t nanoseconds = 0;
  };

  std::array<stage_stats_t, NumStages> stages{};

  constexpr auto clear() noexcept -> void
  {
    stages = {};
  }
};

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
  // Stop at the first stage that cannot take its input, so the type a failed
  // call reports names that stage rather than the last one.
  using type = typename std::conditional_t<IS_STAGE_FAILURE_V<mid_t>, std::type_identity<mid_t>,
                                           chain_output_impl_t<mid_t, Stage1, Rest...>>::type;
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

template <typename InT, std::size_t TileN, typename... Stages>
class buffered_pipe_t;

// Compile-time L1-cache-tiled DSP pipeline (`Stage0 | Stage1 | ... | StageN`).
//
// Fuses an arbitrary sequence of 1:1, decimating, interpolating, and fractional
// resampling DSP blocks into cache-resident tiles (`static_buffer_t<MidT, TileN>`)
// allocated solely on the stack inside `process()`.
//
// Lvalues passed into `operator|` bind by reference (`Stage&`, zero copy, directly
// updating caller-owned filter/PLL/AGC state), while rvalue temporaries (`scale_stage`,
// `map_stage`, inline `fir_t{...}`) are owned by value inside the chain.
namespace detail
{

// A tile between two stages, left uninitialized: a stage writes every sample
// before the next one reads it. The array sits in a union so that no element
// is constructed -- std::complex's default constructor zeroes, so a plain
// array of it cost a full memset of every tile on every process() call (64 KB
// a call with 4096-sample tiles, which made small calls 70% slower). The
// sample types are implicit-lifetime, so writing them through data() starts
// their lifetime. Constant evaluation, which needs an active member, uses
// zeroed static_buffer_t tiles instead (see process_tiled).
template <typename T, std::size_t N>
struct alignas(SIMD_ALIGN_BYTES) pipe_tile_t
{
  static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>,
                "pipe tiles hold trivially copyable samples");

  constexpr pipe_tile_t() noexcept {} // NOLINT(modernize-use-equals-default): must not initialize

  [[nodiscard]] auto data() noexcept -> T*
  {
    return m_data;
  }

  [[nodiscard]] auto span() noexcept -> std::span<T, N>
  {
    return std::span<T, N>(m_data, N);
  }

  union
  {
    T m_data[N]; // NOLINT(*-avoid-c-arrays)
  };
};

} // namespace detail

template <std::size_t TileN, typename... Stages>
class pipe_chain_t
{
  static_assert(TileN == PIPE_TILE_AUTO || TileN >= 16, "Pipeline tile capacity must be at least 16 samples");
  static_assert(sizeof...(Stages) >= 1, "pipe_chain_t requires at least one stage");

public:
  static constexpr bool IS_SIG_PIPE_NODE = true;
  static constexpr std::size_t NUM_STAGES = sizeof...(Stages);
  // The requested tile size: PIPE_TILE_AUTO, or a fixed size from
  // make_pipeline<N>(). tile_samples<InT>() is the size process() uses.
  static constexpr std::size_t TILE_SAMPLES = TileN;

  using profile_t = pipe_profile_t<sizeof...(Stages)>;

  template <typename InT>
  [[nodiscard]] static consteval auto tile_samples() noexcept -> std::size_t
  {
    if constexpr (TileN != PIPE_TILE_AUTO)
    {
      return TileN;
    }
    else if constexpr (sizeof...(Stages) == 1)
    {
      return PIPE_TILE_MIN;
    }
    else
    {
      const std::size_t per_sample = boundary_bytes<InT>(std::make_index_sequence<sizeof...(Stages) - 1>{});
      std::size_t tile = PIPE_TILE_MAX;
      while (tile > PIPE_TILE_MIN && tile * per_sample > PIPE_TILE_STACK_BYTES)
      {
        tile /= 2;
      }
      return tile;
    }
  }

  template <typename InT>
  using pipe_output_for_t = typename detail::chain_output_impl_t<InT, Stages...>::type;

  explicit constexpr pipe_chain_t(std::tuple<Stages...> stages) noexcept
      : m_stages(std::move(stages))
  {
  }

  // The same stages in a chain that keeps its tiles between process() calls,
  // for input of type InT, so that every stage runs on full tiles however
  // little each call brings; see buffered_pipe_t. Stages bound by reference
  // stay bound. BufTileN fixes the tile size; by default the chain's own.
  template <typename InT, std::size_t BufTileN = TileN>
  [[nodiscard]] constexpr auto buffered() && noexcept -> buffered_pipe_t<InT, BufTileN, Stages...>
  {
    static_assert(!detail::IS_STAGE_FAILURE_V<pipe_output_for_t<InT>>,
                  "pipe_chain_t::buffered<InT>: a stage of this chain cannot take what the stage before it "
                  "produces from InT; pipe_output_for_t<InT> names the stage.");
    return buffered_pipe_t<InT, BufTileN, Stages...>(pipe_chain_t<BufTileN, Stages...>(std::move(m_stages)));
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
    m_flush_left = NO_FLUSH;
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

  // Tiled streaming block execution with zero dynamic heap allocations.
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

    m_flush_left = NO_FLUSH;
    return process_impl<clean_in_t>(cin, dout, static_cast<profile_t*>(nullptr));
  }

  // The same, recording each stage's calls, samples and time in `profile`
  // (added to what it holds; clear() it to start over).
  template <typename InT, std::size_t InExtent = std::dynamic_extent, std::size_t OutExtent = std::dynamic_extent>
  constexpr auto process(
      std::span<InT, InExtent> in,
      std::span<pipe_output_for_t<std::remove_const_t<InT>>, OutExtent> out,
      profile_t& profile) noexcept -> io_count_t
  {
    using clean_in_t = std::remove_const_t<InT>;
    using out_t = pipe_output_for_t<clean_in_t>;
    const std::span<const clean_in_t> cin{in.data(), in.size()};
    const std::span<out_t> dout{out.data(), out.size()};
    if (cin.empty() || dout.empty())
    {
      return {0, 0};
    }
    m_flush_left = NO_FLUSH;
    return process_impl<clean_in_t>(cin, dout, &profile);
  }

  // Input samples flush() feeds: the chain's group delay, rounded up.
  [[nodiscard]] constexpr auto flush_length() const noexcept -> std::size_t
  {
    const double d = group_delay();
    const auto whole = static_cast<std::size_t>(d);
    return static_cast<double>(whole) < d ? whole + 1 : whole;
  }

  // End of a burst: feed zeros (`InT{}`) through the chain until the output
  // representing the last real input has come out, flush_length() of them in
  // all. Returns the zeros taken and the outputs written. With too little
  // room in `out` it stops early; call it again with more, and it continues
  // where it stopped. The next process() call ends the flush, and reset()
  // starts the next burst clean.
  template <typename InT>
  constexpr auto flush(std::span<pipe_output_for_t<InT>> out) noexcept -> io_count_t
  {
    if (m_flush_left == NO_FLUSH)
    {
      m_flush_left = flush_length();
    }
    constexpr std::size_t CHUNK = 256;
    std::array<InT, CHUNK> zeros{};
    io_count_t total{};
    while (m_flush_left > 0 && total.produced < out.size())
    {
      const std::size_t n = std::min<std::size_t>(CHUNK, m_flush_left);
      const auto io = process_impl<InT>(std::span<const InT>(zeros.data(), n), out.subspan(total.produced),
                                        static_cast<profile_t*>(nullptr));
      if (io.consumed == 0 && io.produced == 0)
      {
        break;
      }
      total.consumed += io.consumed;
      total.produced += io.produced;
      m_flush_left -= io.consumed;
    }
    return total;
  }

  // Start of a burst: run `history` through the chain to fill its filters and
  // loops, and discard what comes out, so the first output of the next call is
  // already settled. Typically the last flush_length() samples before the
  // burst, or a known preamble. Positions keep counting through it: subtract
  // history.size() from input positions to measure from the burst.
  template <typename InT>
  constexpr auto preroll(std::span<const InT> history) noexcept -> void
  {
    using out_t = pipe_output_for_t<InT>;
    std::array<out_t, 256> sink{};
    std::size_t done = 0;
    while (done < history.size())
    {
      const auto io = process_impl<InT>(history.subspan(done), std::span<out_t>(sink),
                                        static_cast<profile_t*>(nullptr));
      if (io.consumed == 0)
      {
        break;
      }
      done += io.consumed;
    }
  }

private:
  template <typename, std::size_t, typename...>
  friend class buffered_pipe_t;

  static constexpr std::size_t NO_FLUSH = ~std::size_t{0};

  template <typename InT, std::size_t... Bs>
  static consteval auto boundary_bytes(std::index_sequence<Bs...>) noexcept -> std::size_t
  {
    return (std::size_t{0} + ... + sizeof(mid_type_at_t<InT, Bs>));
  }

  template <typename InT, typename Prof>
  constexpr auto process_impl(
      std::span<const InT> cin,
      std::span<pipe_output_for_t<InT>> dout,
      Prof* prof) noexcept -> io_count_t
  {
    io_count_t io{};
    if constexpr (NUM_STAGES == 1)
    {
      io = run_stage<0, InT, pipe_output_for_t<InT>>(cin, dout, prof);
    }
    else
    {
      io = process_tiled<InT>(cin, dout, prof, std::make_index_sequence<NUM_STAGES - 1>{});
    }
    m_consumed += io.consumed;
    m_produced += io.produced;
    return io;
  }

  // One call into stage Idx, timed when profiling.
  template <std::size_t Idx, typename StageIn, typename StageOut, typename Prof>
  constexpr auto run_stage(std::span<const StageIn> in, std::span<StageOut> out, Prof* prof) noexcept -> io_count_t
  {
    if (prof == nullptr)
    {
      return detail::invoke_stage<StageIn, StageOut>(std::get<Idx>(m_stages), in, out);
    }
    auto& stats = prof->stages[Idx];
#if SIG_HOSTED
    if !consteval
    {
      const auto t0 = std::chrono::steady_clock::now();
      const io_count_t io = detail::invoke_stage<StageIn, StageOut>(std::get<Idx>(m_stages), in, out);
      const auto t1 = std::chrono::steady_clock::now();
      stats.nanoseconds += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
      stats.calls += 1;
      stats.consumed += io.consumed;
      stats.produced += io.produced;
      return io;
    }
#endif
    const io_count_t io = detail::invoke_stage<StageIn, StageOut>(std::get<Idx>(m_stages), in, out);
    stats.calls += 1;
    stats.consumed += io.consumed;
    stats.produced += io.produced;
    return io;
  }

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
    // Run a stage on a part-filled tile once everything upstream has drained.
    // Always so for process(); a buffered_pipe_t clears it, so its stages wait
    // for full tiles, and sets it only to flush or preroll.
    bool drain = true;
  };

  // The tiles a buffered_pipe_t keeps between calls: one per boundary, as
  // process_tiled() puts on the stack.
  template <typename InT, std::size_t TILE, typename Seq>
  struct held_tiles_impl_t;

  template <typename InT, std::size_t TILE, std::size_t... Bs>
  struct held_tiles_impl_t<InT, TILE, std::index_sequence<Bs...>>
  {
    using type = std::tuple<static_buffer_t<mid_type_at_t<InT, Bs>, TILE>...>;
  };

  template <typename InT, std::size_t TILE>
  using held_tiles_t = typename held_tiles_impl_t<InT, TILE, std::make_index_sequence<NUM_STAGES - 1>>::type;

  // One buffered_pipe_t call: the same sweeps as run_rounds(), over tiles
  // that outlive it. Input is taken while tile 0 has room, with no bound from
  // `out`: what `out` cannot take waits in the tiles for the next call.
  template <typename InT, std::size_t TILE, typename TilesTuple, typename Prof>
  constexpr auto run_held(
      TilesTuple& tiles,
      tile_state_t& st,
      std::span<const InT> in,
      std::span<pipe_output_for_t<InT>> out,
      Prof* prof,
      bool drain) noexcept -> io_count_t
  {
    st.consumed = 0;
    st.admitted = in.size();
    st.produced = 0;
    st.drain = drain;
    do
    {
      st.progress = false;
      sweep<InT, 0, TILE>(tiles, st, in, out, prof);
    } while (st.progress);
    m_consumed += st.consumed;
    m_produced += st.produced;
    return {st.consumed, st.produced};
  }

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
  template <typename InT, typename Prof, std::size_t... BoundaryIs>
  constexpr auto process_tiled(
      std::span<const InT> in,
      std::span<pipe_output_for_t<InT>> out,
      Prof* prof,
      std::index_sequence<BoundaryIs...>) noexcept -> io_count_t
  {
    constexpr std::size_t TILE = tile_samples<InT>();
    if consteval
    {
      std::tuple<static_buffer_t<mid_type_at_t<InT, BoundaryIs>, TILE>...> tiles{};
      return run_rounds<InT, TILE>(tiles, in, out, prof);
    }
    else
    {
      std::tuple<detail::pipe_tile_t<mid_type_at_t<InT, BoundaryIs>, TILE>...> tiles;
      return run_rounds<InT, TILE>(tiles, in, out, prof);
    }
  }

  template <typename InT, std::size_t TILE, typename TilesTuple, typename Prof>
  constexpr auto run_rounds(
      TilesTuple& tiles,
      std::span<const InT> in,
      std::span<pipe_output_for_t<InT>> out,
      Prof* prof) noexcept -> io_count_t
  {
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
        sweep<InT, 0, TILE>(tiles, st, in, out, prof);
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

  template <typename InT, std::size_t K, std::size_t TILE, typename TilesTuple, typename Prof>
  constexpr auto sweep(
      TilesTuple& tiles,
      tile_state_t& st,
      std::span<const InT> in,
      std::span<pipe_output_for_t<InT>> out,
      Prof* prof) noexcept -> void
  {
    if constexpr (K == 0)
    {
      auto& dst = std::get<0>(tiles);
      if (st.consumed < st.admitted && st.fill[0] < TILE)
      {
        const auto io = run_stage<0, InT, mid_type_at_t<InT, 0>>(
            in.subspan(st.consumed, st.admitted - st.consumed), dst.span().subspan(st.fill[0]), prof);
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
      if (n > 0 && (n == TILE || st.stalled[K - 1] || (st.drain && upstream_done)))
      {
        const std::span<const cur_in_t> cur_in = src.span().first(n);
        io_count_t io{};
        if constexpr (K + 1 == NUM_STAGES)
        {
          io = run_stage<K, cur_in_t, pipe_output_for_t<InT>>(cur_in, out.subspan(st.produced), prof);
          st.produced += io.produced;
        }
        else
        {
          auto& dst = std::get<K>(tiles);
          io = run_stage<K, cur_in_t, mid_type_at_t<InT, K>>(cur_in, dst.span().subspan(st.fill[K]), prof);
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
      sweep<InT, K + 1, TILE>(tiles, st, in, out, prof);
    }
  }

  std::tuple<Stages...> m_stages;
  uint64_t m_consumed = 0;
  uint64_t m_produced = 0;
  std::size_t m_flush_left = NO_FLUSH;
};

// A pipe that keeps its tiles between process() calls: `(a | b | c).buffered<InT>()`.
//
// pipe_chain_t finishes every call: each sample a call admits is through the
// chain by the return, which is what lets its tiles live on the stack. It also
// means no stage runs on more than one call's worth of input. Fed 64 samples a
// call, every stage is called with 64 (16 after a x4 decimator) and pays its
// per-call setup that often, so the tiles only help calls larger than a tile.
// Here every stage waits for a full tile instead, whatever size the calls
// are: the input is gathered into a tile of its own before the first stage,
// except whole tiles of a large call, which go straight from the caller's
// span. The receiver of docs/benchmarks.md, ms per 1M in:
//
//   samples a call   64     256    1024   4096   all at once
//   pipe_chain_t     23.7   12.5   9.53   8.70   8.85
//   buffered         8.99   8.77   8.71   8.66   8.64
//
// What it costs:
// * Latency. A stage runs when its input tile is full, so output trails input
//   by up to a tile at every boundary and one at the input, each counted at
//   its own rate: up to 22528 input samples for that receiver (2048-sample
//   tiles; the two after its x4 decimator hold 8192 inputs' worth each).
//   held() says how much is waiting; flush() drains it.
// * Size. The tiles are members, not stack: sizeof grows by them (72 KB for
//   that receiver). PIPE_TILE_AUTO sizes the tiles between stages by the same
//   budget as pipe_chain_t's stack tiles; the input tile comes on top.
// * Bursts. One call can write far more than its input implies, when it
//   completes a tile. What does not fit in `out` waits in the chain, and
//   process() takes only the input the tiles have room for, reporting the
//   rest as not consumed. max_burst(n) is the room with which a call of n
//   samples always takes them all.
//
// The input type is fixed because the tiles hold the samples between calls.
// Positions, delay, profiling, flush() and preroll() work as on pipe_chain_t.
template <typename InT, std::size_t TileN, typename... Stages>
class buffered_pipe_t
{
  using chain_t = pipe_chain_t<TileN, Stages...>;

public:
  using input_t = InT;
  using output_t = typename chain_t::template pipe_output_for_t<InT>;
  using profile_t = typename chain_t::profile_t;
  static constexpr std::size_t NUM_STAGES = chain_t::NUM_STAGES;

  [[nodiscard]] static consteval auto tile_samples() noexcept -> std::size_t
  {
    return chain_t::template tile_samples<InT>();
  }

  explicit constexpr buffered_pipe_t(chain_t chain) noexcept
      : m_chain(std::move(chain))
  {
  }

  [[nodiscard]] constexpr auto stages() noexcept -> std::tuple<Stages...>&
  {
    return m_chain.stages();
  }

  [[nodiscard]] constexpr auto stages() const noexcept -> const std::tuple<Stages...>&
  {
    return m_chain.stages();
  }

  template <std::size_t Idx>
  [[nodiscard]] constexpr auto stage() noexcept -> auto&
  {
    return m_chain.template stage<Idx>();
  }

  template <std::size_t Idx>
  [[nodiscard]] constexpr auto stage() const noexcept -> const auto&
  {
    return m_chain.template stage<Idx>();
  }

  // Resets every stage and the counts, and empties the tiles.
  constexpr auto reset() noexcept -> void
  {
    m_chain.reset();
    m_state = {};
    m_in_fill = 0;
    m_flush_left = NO_FLUSH;
  }

  // Samples taken from the input, including those still in the tiles, and
  // written to the output, since construction or reset().
  [[nodiscard]] constexpr auto consumed() const noexcept -> uint64_t
  {
    return m_chain.consumed() + m_in_fill;
  }

  [[nodiscard]] constexpr auto produced() const noexcept -> uint64_t
  {
    return m_chain.produced();
  }

  // As pipe_chain_t: positions depend on the stages, not on what is held.
  template <bool Enable = true>
  [[nodiscard]] constexpr auto input_position(sample_pos_t out) const noexcept -> sample_pos_t
  {
    return m_chain.template input_position<Enable>(out);
  }

  [[nodiscard]] constexpr auto input_position(uint64_t out_index) const noexcept -> sample_pos_t
  {
    return m_chain.input_position(out_index);
  }

  template <bool Enable = true>
  [[nodiscard]] constexpr auto output_position(sample_pos_t in) const noexcept -> sample_pos_t
  {
    return m_chain.template output_position<Enable>(in);
  }

  template <bool Enable = true>
  [[nodiscard]] constexpr auto group_delay() const noexcept -> double
  {
    return m_chain.template group_delay<Enable>();
  }

  [[nodiscard]] constexpr auto flush_length() const noexcept -> std::size_t
  {
    return m_chain.flush_length();
  }

  // Input samples waiting in the tiles, counted at the input rate: how far
  // the output trails the input beyond the stages' own delay.
  template <bool Enable = true>
  [[nodiscard]] constexpr auto held() const noexcept -> double
  {
    if constexpr (NUM_STAGES == 1)
    {
      return static_cast<double>(m_in_fill);
    }
    else
    {
      std::array<double, NUM_STAGES> slope{};
      std::array<double, NUM_STAGES> delay{};
      m_chain.template collect_rates<NUM_STAGES - 1, Enable>(
          sample_pos_t{static_cast<int64_t>(m_chain.produced()), 0.0}, slope, delay);
      double total = static_cast<double>(m_in_fill);
      double in_per_sample = 1.0;
      for (std::size_t k = 0; k + 1 < NUM_STAGES; ++k)
      {
        in_per_sample *= slope[k];
        total += static_cast<double>(m_state.fill[k]) * in_per_sample;
      }
      return total;
    }
  }

  // Room in `out` with which a call of `in_size` samples is sure to take them
  // all: what they and the input tile can become, plus what every other tile
  // can become. An upper bound; most calls write far less.
  [[nodiscard]] constexpr auto max_burst(std::size_t in_size) const noexcept -> std::size_t
  {
    return (in_size + TILE) * m_chain.template downstream_expansion_from<0>() +
           tiles_burst(std::make_index_sequence<NUM_STAGES - 1>{});
  }

  // Takes input while the tiles have room and runs every stage whose input
  // tile is full. Returns the input taken and the output written; input not
  // taken is for the next call. An empty `in` still moves along what was
  // waiting for room in `out`.
  constexpr auto process(std::span<const InT> in, std::span<output_t> out) noexcept -> io_count_t
  {
    m_flush_left = NO_FLUSH;
    return run(in, out, static_cast<profile_t*>(nullptr), false);
  }

  // The same, recording each stage's calls, samples and time in `profile`.
  constexpr auto process(std::span<const InT> in, std::span<output_t> out, profile_t& profile) noexcept
      -> io_count_t
  {
    m_flush_left = NO_FLUSH;
    return run(in, out, &profile, false);
  }

  // End of a burst: run what the tiles hold through to `out`, then feed zeros
  // until the output representing the last real input has come out, as
  // pipe_chain_t::flush(). With too little room it stops early; call it again
  // and it continues. The next process() call ends the flush.
  constexpr auto flush(std::span<output_t> out) noexcept -> io_count_t
  {
    if (m_flush_left == NO_FLUSH)
    {
      m_flush_left = flush_length();
    }
    constexpr std::size_t CHUNK = 256;
    std::array<InT, CHUNK> zeros{};
    io_count_t total{};
    while (total.produced < out.size())
    {
      const std::size_t n = std::min<std::size_t>(CHUNK, m_flush_left);
      const auto io = run(std::span<const InT>(zeros.data(), n), out.subspan(total.produced),
                          static_cast<profile_t*>(nullptr), true);
      total.consumed += io.consumed;
      total.produced += io.produced;
      m_flush_left -= io.consumed;
      if (io.consumed == 0 && io.produced == 0)
      {
        break;
      }
    }
    return total;
  }

  // Start of a burst: run `history` all the way through and discard what
  // comes out, tiles included, so the first output of the next call is
  // settled, as pipe_chain_t::preroll().
  constexpr auto preroll(std::span<const InT> history) noexcept -> void
  {
    std::array<output_t, 256> sink{};
    std::size_t done = 0;
    while (true)
    {
      const auto io = run(history.subspan(done), std::span<output_t>(sink), static_cast<profile_t*>(nullptr), true);
      done += io.consumed;
      if (io.consumed == 0 && io.produced == 0)
      {
        break;
      }
    }
  }

private:
  static constexpr std::size_t NO_FLUSH = ~std::size_t{0};
  static constexpr std::size_t TILE = tile_samples();

  using tiles_t = typename chain_t::template held_tiles_t<InT, TILE>;
  using state_t = typename chain_t::tile_state_t;

  template <std::size_t... Bs>
  [[nodiscard]] constexpr auto tiles_burst(std::index_sequence<Bs...>) const noexcept -> std::size_t
  {
    return (std::size_t{0} + ... + (TILE * m_chain.template downstream_expansion_from<Bs + 1>()));
  }

  // The first stage waits for a full tile too: input is gathered in m_in
  // until a tile's worth has come. Whole tiles of a large call go to it
  // straight from the caller's span, so only the part of a call short of a
  // tile is copied. Draining (flush, preroll) runs it on whatever is there.
  template <typename Prof>
  constexpr auto run(std::span<const InT> in, std::span<output_t> out, Prof* prof, bool drain) noexcept
      -> io_count_t
  {
    std::size_t taken = 0;
    std::size_t produced = 0;
    while (true)
    {
      const std::size_t left = in.size() - taken;
      io_count_t io{};
      std::size_t copied = 0;
      if (m_in_fill == 0 && (left >= TILE || (drain && left > 0)))
      {
        const std::size_t n = drain ? left : left / TILE * TILE;
        io = feed(in.subspan(taken, n), out.subspan(produced), prof, drain);
        taken += io.consumed;
      }
      else
      {
        copied = std::min(left, TILE - m_in_fill);
        std::copy_n(in.data() + taken, copied, m_in.data() + m_in_fill);
        m_in_fill += copied;
        taken += copied;
        const std::size_t ready = (m_in_fill == TILE || drain) ? m_in_fill : 0;
        io = feed(std::span<const InT>(m_in.data(), ready), out.subspan(produced), prof, drain);
        std::copy(m_in.data() + io.consumed, m_in.data() + m_in_fill, m_in.data());
        m_in_fill -= io.consumed;
      }
      produced += io.produced;
      if (copied == 0 && io.consumed == 0 && io.produced == 0)
      {
        break;
      }
    }
    return {taken, produced};
  }

  template <typename Prof>
  constexpr auto feed(std::span<const InT> in, std::span<output_t> out, Prof* prof, bool drain) noexcept
      -> io_count_t
  {
    if constexpr (NUM_STAGES == 1)
    {
      return m_chain.template process_impl<InT>(in, out, prof);
    }
    else
    {
      return m_chain.template run_held<InT, TILE>(m_tiles, m_state, in, out, prof, drain);
    }
  }

  chain_t m_chain;
  static_buffer_t<InT, TILE> m_in{};
  tiles_t m_tiles{};
  state_t m_state{};
  std::size_t m_in_fill = 0;
  std::size_t m_flush_left = NO_FLUSH;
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

// Explicit pipeline builder with a fixed tile size (e.g., `make_pipeline<1024>(s0, s1, s2)`).
template <std::size_t TileN = DEFAULT_PIPE_TILE_SAMPLES, typename... Stages>
  requires (sizeof...(Stages) >= 1)
[[nodiscard]] constexpr auto make_pipeline(Stages&&... stages) noexcept -> pipe_chain_t<TileN, Stages...>
{
  return pipe_chain_t<TileN, Stages...>(std::tuple<Stages...>(std::forward<Stages>(stages)...));
}

// A stage on one side of `|` and something that is not a stage on the other.
// Without this the compiler lists every operator| it knows; with it, the error
// is at the `|` and says what a stage needs.
template <typename Lhs, typename Rhs>
  requires (std::is_class_v<std::remove_cvref_t<Lhs>> && std::is_class_v<std::remove_cvref_t<Rhs>>) &&
           ((pipe_node_c<Lhs> && !pipe_node_c<Rhs>) || (!pipe_node_c<Lhs> && pipe_node_c<Rhs>))
constexpr auto operator|(Lhs&&, Rhs&&) noexcept -> void
{
  static_assert(pipe_node_c<Lhs> && pipe_node_c<Rhs>,
                "sig pipe: one side of `|` is not a pipeline stage. A stage needs "
                "process(std::span<const In>, std::span<Out>) returning a count or sig::io_count_t, "
                "or step(In) returning the output sample; see docs/pipelines_and_io.md, "
                "\"Writing a stage\".");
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
