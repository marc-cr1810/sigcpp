// SPDX-License-Identifier: MIT
#pragma once

#include "sig/core/config.hpp"

#if SIG_HOSTED

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "sig/core/error.hpp"
#include "sig/pipe/concepts.hpp"
#include "sig/runtime/stream_tags.hpp"
#include "sig/runtime/vm_ring_buffer.hpp"

namespace sig
{

enum class work_status_e : uint8_t
{
  progressed = 0,
  idle,
  done,
};

// Typed lock-free stream edge pairing a double-mapped virtual sample ring buffer
// (`vm_ring_buffer_t<T>`) with a zero-allocation `tag_ring_t` metadata sideband
// and an atomic end-of-stream (`closed`) latch.
template <typename T, std::size_t TagCapacity = 512>
class channel_t
{
public:
  class writer_t
  {
  public:
    writer_t() noexcept = default;

    explicit writer_t(channel_t* ch) noexcept : m_ch(ch)
    {
    }

    [[nodiscard]] auto valid() const noexcept -> bool
    {
      return m_ch != nullptr && m_ch->valid();
    }

    [[nodiscard]] auto write_span() noexcept -> std::span<T>
    {
      return m_ch != nullptr ? m_ch->m_ring.write_span() : std::span<T>{};
    }

    [[nodiscard]] auto write_offset() const noexcept -> uint64_t
    {
      return m_ch != nullptr ? m_ch->m_ring.write_offset() : 0ULL;
    }

    auto push_tag(const stream_tag_t& tag) noexcept -> bool
    {
      return m_ch != nullptr && m_ch->m_tags.push(tag);
    }

    // Attach a tag at `write_offset() + relative_offset` inside the current `write_span()`.
    auto push_relative_tag(uint64_t relative_offset, stream_tag_t tag) noexcept -> bool
    {
      if (m_ch == nullptr)
      {
        return false;
      }
      tag.offset = m_ch->m_ring.write_offset() + relative_offset;
      return m_ch->m_tags.push(tag);
    }

    auto commit(std::size_t count) noexcept -> void
    {
      if (m_ch != nullptr)
      {
        m_ch->m_ring.commit_write(count);
      }
    }

    auto close() noexcept -> void
    {
      if (m_ch != nullptr)
      {
        m_ch->close();
      }
    }

    [[nodiscard]] auto is_closed() const noexcept -> bool
    {
      return m_ch == nullptr || m_ch->is_closed();
    }

  private:
    channel_t* m_ch = nullptr;
  };

  class reader_t
  {
  public:
    reader_t() noexcept = default;

    reader_t(channel_t* ch, std::size_t reader_id) noexcept
        : m_ch(ch),
          m_reader_id(reader_id)
    {
    }

    [[nodiscard]] auto valid() const noexcept -> bool
    {
      return m_ch != nullptr && m_ch->valid() && m_reader_id < m_ch->m_ring.num_readers();
    }

    [[nodiscard]] auto reader_id() const noexcept -> std::size_t
    {
      return m_reader_id;
    }

    [[nodiscard]] auto read_span() const noexcept -> std::span<const T>
    {
      return m_ch != nullptr ? m_ch->m_ring.read_span(m_reader_id) : std::span<const T>{};
    }

    [[nodiscard]] auto read_offset() const noexcept -> uint64_t
    {
      return m_ch != nullptr ? m_ch->m_ring.read_offset(m_reader_id) : 0ULL;
    }

    // Query stream tags falling in `[read_offset(), read_offset() + window_len)`.
    [[nodiscard]] auto read_tags(std::size_t window_len, std::span<stream_tag_t> out) const noexcept -> std::size_t
    {
      uint64_t cursor = 0;
      return read_tags(window_len, out, cursor);
    }

    // As above, resumable: start `cursor` at 0 and call again with it while a
    // call fills `out`, to read a window holding more tags than `out` fits.
    [[nodiscard]] auto read_tags(
        std::size_t window_len,
        std::span<stream_tag_t> out,
        uint64_t& cursor) const noexcept -> std::size_t
    {
      if (m_ch == nullptr || window_len == 0)
      {
        return 0;
      }
      const uint64_t r0 = m_ch->m_ring.read_offset(m_reader_id);
      return m_ch->m_tags.query_range(r0, r0 + window_len, out, cursor);
    }

    auto commit(std::size_t count) noexcept -> void
    {
      if (m_ch != nullptr && count > 0)
      {
        m_ch->m_ring.commit_read(count, m_reader_id);
        m_ch->m_tags.prune_before(m_ch->m_ring.min_read_offset());
      }
    }

    [[nodiscard]] auto is_closed() const noexcept -> bool
    {
      return m_ch == nullptr || m_ch->is_closed();
    }

    // True when upstream closed the channel AND all buffered samples have been read.
    [[nodiscard]] auto eof() const noexcept -> bool
    {
      if (m_ch == nullptr)
      {
        return true;
      }
      // Check closed BEFORE read_span() so samples published right before close() are never missed!
      const bool closed = m_ch->is_closed();
      if (!closed)
      {
        return false;
      }
      return m_ch->m_ring.read_span(m_reader_id).empty();
    }

  private:
    channel_t* m_ch = nullptr;
    std::size_t m_reader_id = 0;
  };

  channel_t() noexcept = default;

  explicit channel_t(std::size_t min_capacity_elements, std::size_t num_readers = 1) noexcept
  {
    sig::detail::check_constructor_settings(configure(min_capacity_elements, num_readers));
  }

  [[nodiscard]] auto configure(
      std::size_t min_capacity_elements,
      std::size_t num_readers = 1) noexcept -> result_t<void>
  {
    m_closed.store(false, std::memory_order_relaxed);
    m_tags.reset();
    return m_ring.configure(min_capacity_elements, num_readers);
  }

  [[nodiscard]] auto add_reader() noexcept -> result_t<reader_t>
  {
    const auto id = m_ring.add_reader();
    if (!id)
    {
      return std::unexpected(id.error());
    }
    return reader_t{this, *id};
  }

  auto reset() noexcept -> void
  {
    m_closed.store(false, std::memory_order_relaxed);
    m_ring.reset();
    m_tags.reset();
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_ring.valid();
  }

  [[nodiscard]] auto capacity() const noexcept -> std::size_t
  {
    return m_ring.capacity();
  }

  [[nodiscard]] auto writer() noexcept -> writer_t
  {
    return writer_t{this};
  }

  [[nodiscard]] auto reader(std::size_t reader_id = 0) noexcept -> reader_t
  {
    return reader_t{this, reader_id};
  }

  auto close() noexcept -> void
  {
    m_closed.store(true, std::memory_order_release);
  }

  [[nodiscard]] auto is_closed() const noexcept -> bool
  {
    return m_closed.load(std::memory_order_acquire);
  }

private:
  vm_ring_buffer_t<T> m_ring;
  tag_ring_t<TagCapacity> m_tags;
  alignas(CACHE_LINE_BYTES) std::atomic<bool> m_closed{false};
};

// Fixed resampling ratio for flowgraph_t::add_stage() on a stage that has no
// input_position(): `interp` outputs for every `decim` inputs.
struct tag_rate_t
{
  std::size_t interp = 1;
  std::size_t decim = 1;
};

// Per-node settings for flowgraph_t::add_stage().
struct stage_options_t
{
  // Most samples handed to the stage in one call.
  std::size_t max_chunk_samples = 16384;
};

// Layer 3 Streaming Flowgraph Runner.
//
// Executes arbitrary topologies of source, DSP/pipeline, fan-out (`1 -> N`),
// combiner (`N -> 1`), and sink nodes connected via `channel_t<T>` double-mapped
// virtual ring buffers. Supports both deterministic single-threaded execution
// (`run_until_done()`, ideal for reproducible simulations and tests) and
// lock-free multi-threaded execution (`start()` / `wait()` / `run_threaded()`).
class flowgraph_t
{
public:
  using work_fn_t = std::move_only_function<auto() noexcept -> work_status_e>;

  flowgraph_t() = default;

  ~flowgraph_t() noexcept
  {
    stop_and_join();
  }

  flowgraph_t(const flowgraph_t&) = delete;
  auto operator=(const flowgraph_t&) -> flowgraph_t& = delete;

  [[nodiscard]] auto num_nodes() const noexcept -> std::size_t
  {
    return m_nodes.size();
  }

  // A node whose work can become ready without any other node making
  // progress -- it reads hardware, a socket, a queue fed from outside the
  // graph -- polls while idle (`polls_outside`, the default for nodes added
  // here and for sources). Stages and sinks only wait on other nodes, so their
  // workers sleep until one of them makes progress.
  auto add_node(std::string_view name, work_fn_t fn, bool polls_outside = true) -> std::size_t
  {
    const std::size_t idx = m_nodes.size();
    auto node = std::make_unique<node_t>();
    node->name = std::string{name};
    node->work = std::move(fn);
    node->polls_outside = polls_outside;
    m_nodes.push_back(std::move(node));
    return idx;
  }

  // Register a source node: `produce_fn(writer_t& out) -> bool` returns `true` while
  // more samples remain to be generated, or `false` when finished (automatically closing `out`).
  template <typename OutT, std::size_t TagCap, typename Fn>
  auto add_source(
      std::string_view name,
      typename channel_t<OutT, TagCap>::writer_t out,
      Fn&& produce_fn) -> std::size_t
  {
    return add_node(
        name,
        [out, fn = std::forward<Fn>(produce_fn)]() mutable noexcept -> work_status_e
        {
          if (out.is_closed())
          {
            return work_status_e::done;
          }
          const uint64_t before = out.write_offset();
          const bool keep_going = fn(out);
          const uint64_t after = out.write_offset();
          if (!keep_going)
          {
            out.close();
            return work_status_e::done;
          }
          return (after > before) ? work_status_e::progressed : work_status_e::idle;
        });
  }

  // Register any Layer 1 DSP block or Layer 2 fused `pipe_chain_t` (`a | b | c`)
  // as a zero-copy streaming node executing directly from `in.read_span()` into
  // `out.write_span()`.
  //
  // Stream tags move with the samples they mark: a tag on input sample j lands
  // on the first output that represents an instant at or after j, by the
  // stage's own input_position() -- through every decimator, interpolator,
  // resampler and symbol sync, with each filter's delay taken out, and
  // independent of how the runtime chunks the stream. So a tag never lands
  // before the event it marks; it trails it by at most one output. Positions
  // count from the stage's last reset, so hand the node a fresh stage.
  //
  // A sample_rate_hz tag's value is rescaled to the rate at its output -- the
  // stage's output samples per input sample there, recovered exactly when the
  // stage has a fixed ratio -- so it states the rate of the stream it is on.
  //
  // A tag whose output the stage never produces (one in the last group-delay's
  // worth of input when the stream ends) is dropped with that input.
  //
  // A stage that changes the rate but has no input_position() cannot be placed
  // this way; give it one, or use the overload taking `tag_rate_t`.
  template <typename InT, typename OutT, std::size_t InTagCap, std::size_t OutTagCap, typename StageT>
  auto add_stage(
      std::string_view name,
      typename channel_t<InT, InTagCap>::reader_t in,
      typename channel_t<OutT, OutTagCap>::writer_t out,
      StageT&& stage,
      stage_options_t options = {}) -> std::size_t
  {
    using stage_t = std::remove_cvref_t<StageT>;
    static_assert(position_ready_stage_c<stage_t>,
                  "flowgraph_t::add_stage: this stage changes the sample rate but has no "
                  "input_position(sample_pos_t) member, so the flowgraph cannot tell which output a tag "
                  "belongs on. Give the stage input_position() (and group_delay(), if it has a delay), "
                  "or pass its ratio as tag_rate_t{interp, decim}.");
    return add_stage_node<InT, OutT, InTagCap, OutTagCap>(
        name,
        in,
        out,
        std::forward<StageT>(stage),
        [](const stage_t& st, uint64_t in_index, uint64_t produced) noexcept -> uint64_t
        {
          const sample_pos_t at = detail::stage_output_position(
              st,
              sample_pos_t{static_cast<int64_t>(in_index), 0.0},
              sample_pos_t{static_cast<int64_t>(produced), 0.0});
          const int64_t k = detail::first_output_at_or_after(at);
          return k > 0 ? static_cast<uint64_t>(k) : 0U;
        },
        [](const stage_t& st, uint64_t out_index, const stream_tag_t& tag) noexcept -> stream_tag_t
        {
          // Spacing measured over SPAN outputs, so the fraction's rounding is
          // spread thin enough for a fixed ratio to be recognised exactly.
          constexpr double SPAN = 1024.0;
          const sample_pos_t k{static_cast<int64_t>(out_index), 0.0};
          const double in_per_out =
              (detail::stage_input_position(st, k + SPAN) - detail::stage_input_position(st, k)) / SPAN;
          return detail::scale_tag_rate_by(tag, in_per_out);
        },
        options);
  }

  // For a stage with no input_position(): tags are carried by the fixed ratio
  // `rate` (interp outputs per decim inputs) instead, to the first output whose
  // nominal instant j * decim / interp is at or after the tag. That ignores the
  // stage's delay -- a filter's tags land group_delay() inputs early -- so
  // prefer giving the stage input_position(). A stage that has one must use
  // the overload without a ratio, so there is one answer per stage.
  // sample_rate_hz values are scaled by interp / decim.
  template <typename InT, typename OutT, std::size_t InTagCap, std::size_t OutTagCap, typename StageT>
  auto add_stage(
      std::string_view name,
      typename channel_t<InT, InTagCap>::reader_t in,
      typename channel_t<OutT, OutTagCap>::writer_t out,
      StageT&& stage,
      tag_rate_t rate,
      stage_options_t options = {}) -> std::size_t
  {
    using stage_t = std::remove_cvref_t<StageT>;
    static_assert(!positioned_stage_c<stage_t>,
                  "flowgraph_t::add_stage: this stage reports its own input_position(), which places tags "
                  "exactly, delay included; drop the tag_rate_t argument.");
    return add_stage_node<InT, OutT, InTagCap, OutTagCap>(
        name,
        in,
        out,
        std::forward<StageT>(stage),
        [rate](const stage_t&, uint64_t in_index, uint64_t) noexcept -> uint64_t
        {
          stream_tag_t at{};
          at.offset = in_index;
          return scale_tag_offset(at, rate.interp, rate.decim).offset;
        },
        [rate](const stage_t&, uint64_t, const stream_tag_t& tag) noexcept -> stream_tag_t
        { return scale_tag_rate(tag, rate.interp, rate.decim); },
        options);
  }

  // Register a sink node: `consume_fn(reader_t& in)` reads and commits samples/tags from `in`.
  template <typename InT, std::size_t TagCap, typename Fn>
  auto add_sink(
      std::string_view name,
      typename channel_t<InT, TagCap>::reader_t in,
      Fn&& consume_fn) -> std::size_t
  {
    return add_node(
        name,
        [in, fn = std::forward<Fn>(consume_fn)]() mutable noexcept -> work_status_e
        {
          if (in.eof())
          {
            return work_status_e::done;
          }
          const auto avail = in.read_span();
          if (avail.empty())
          {
            return in.eof() ? work_status_e::done : work_status_e::idle;
          }
          const uint64_t before = in.read_offset();
          fn(in);
          const uint64_t after = in.read_offset();
          if (in.eof())
          {
            return work_status_e::done;
          }
          return (after > before) ? work_status_e::progressed : work_status_e::idle;
        },
        /*polls_outside=*/false);
  }

  // Deterministic single-threaded round-robin execution until all nodes finish.
  [[nodiscard]] auto run_until_done(std::size_t max_idle_sweeps = 100000) noexcept -> result_t<void>
  {
    for (auto& n : m_nodes)
    {
      n->done.store(false, std::memory_order_relaxed);
    }

    std::size_t idle_sweeps = 0;
    while (true)
    {
      bool all_done = true;
      bool any_progressed = false;

      for (auto& n : m_nodes)
      {
        if (n->done.load(std::memory_order_relaxed))
        {
          continue;
        }
        all_done = false;
        const work_status_e st = n->work();
        if (st == work_status_e::done)
        {
          n->done.store(true, std::memory_order_relaxed);
          any_progressed = true;
        }
        else if (st == work_status_e::progressed)
        {
          any_progressed = true;
        }
      }

      if (all_done)
      {
        return {};
      }

      if (any_progressed)
      {
        idle_sweeps = 0;
      }
      else
      {
        ++idle_sweeps;
        if (idle_sweeps > max_idle_sweeps)
        {
          return std::unexpected(error_e::not_converged);
        }
      }
    }
  }

  // Start the graph on worker threads: with no argument, one per node; with
  // `workers`, that many threads, each running a fixed share of the nodes in
  // turn, which scales past the core count.
  //
  // A worker that finds all its nodes idle spins briefly, then sleeps until
  // any node in the graph makes progress. Workers whose nodes include one that
  // polls outside the graph (sources, add_node) wake every 50 us to poll
  // anyway; the rest wake at the latest every 2 ms, a safety net for channels
  // read or written from outside the graph.
  auto start(std::size_t workers = 0) -> void
  {
    stop_and_join();
    m_stop_requested.store(false, std::memory_order_relaxed);
    const std::size_t n_workers = (workers == 0) ? m_nodes.size() : std::min(workers, m_nodes.size());
    m_threads.reserve(n_workers);
    for (auto& node : m_nodes)
    {
      node->done.store(false, std::memory_order_relaxed);
    }

    for (std::size_t w = 0; w < n_workers; ++w)
    {
      std::vector<node_t*> group;
      bool polls = false;
      for (std::size_t i = w; i < m_nodes.size(); i += n_workers)
      {
        group.push_back(m_nodes[i].get());
        polls = polls || m_nodes[i]->polls_outside;
      }
      const auto timeout = polls ? std::chrono::microseconds{50} : std::chrono::microseconds{2000};
      m_threads.emplace_back(
          [this, group = std::move(group), timeout](std::stop_token stoken) noexcept
          {
            std::size_t idle_rounds = 0;
            while (!stoken.stop_requested() && !m_stop_requested.load(std::memory_order_acquire))
            {
              const uint64_t seen = m_epoch.load(std::memory_order_seq_cst);
              bool all_done = true;
              bool progressed = false;
              for (node_t* node : group)
              {
                if (node->done.load(std::memory_order_relaxed))
                {
                  continue;
                }
                all_done = false;
                const work_status_e status = node->work();
                if (status == work_status_e::done)
                {
                  node->done.store(true, std::memory_order_release);
                  progressed = true;
                }
                else if (status == work_status_e::progressed)
                {
                  progressed = true;
                }
              }
              if (progressed)
              {
                signal_progress();
                idle_rounds = 0;
              }
              if (all_done)
              {
                break;
              }
              if (progressed)
              {
                continue;
              }
              // A short spin keeps a busy pipeline's latency low; past it,
              // sleep until something moves.
              if (++idle_rounds < IDLE_SPIN_ROUNDS)
              {
                std::this_thread::yield();
                continue;
              }
              sleep_until_progress(seen, timeout, stoken);
            }
          });
    }
  }

  auto request_stop() noexcept -> void
  {
    m_stop_requested.store(true, std::memory_order_release);
    {
      const std::lock_guard<std::mutex> lock(m_wake_mutex);
      m_wake_cv.notify_all();
    }
    for (auto& th : m_threads)
    {
      (void)th.request_stop();
    }
  }

  auto wait() noexcept -> void
  {
    for (auto& th : m_threads)
    {
      if (th.joinable())
      {
        th.join();
      }
    }
    m_threads.clear();
  }

  auto stop_and_join() noexcept -> void
  {
    request_stop();
    wait();
  }

  auto run_threaded(std::size_t workers = 0) -> void
  {
    start(workers);
    wait();
  }

private:
  // The node behind both add_stage() overloads. `tag_out(stage, j, produced)`
  // returns the stage-output index that should carry a tag on stage-input
  // index j, with `produced` outputs made so far; both counted from the node's
  // first call, and mapped onto the channels' absolute offsets here.
  // `tag_rate(stage, k, tag)` returns the tag as it should read on output k,
  // which changes the value of a sample_rate_hz tag only.
  template <typename InT,
            typename OutT,
            std::size_t InTagCap,
            std::size_t OutTagCap,
            typename StageT,
            typename TagOutFn,
            typename TagRateFn>
  auto add_stage_node(
      std::string_view name,
      typename channel_t<InT, InTagCap>::reader_t in,
      typename channel_t<OutT, OutTagCap>::writer_t out,
      StageT&& stage,
      TagOutFn tag_out,
      TagRateFn tag_rate,
      stage_options_t options) -> std::size_t
  {
    const std::size_t max_chunk_samples = options.max_chunk_samples > 0 ? options.max_chunk_samples : 1U;
    const uint64_t in_origin = in.read_offset();
    const uint64_t out_origin = out.write_offset();
    return add_node(
        name,
        [in,
         out,
         st = std::forward<StageT>(stage),
         tag_out,
         tag_rate,
         max_chunk_samples,
         in_origin,
         out_origin,
         produced = uint64_t{0},
         last_tag = uint64_t{0}]() mutable noexcept -> work_status_e
        {
          if (out.is_closed())
          {
            return work_status_e::done;
          }

          const bool upstream_closed = in.is_closed();
          auto r_span = in.read_span();
          if (r_span.empty())
          {
            if (upstream_closed)
            {
              out.close();
              return work_status_e::done;
            }
            return work_status_e::idle;
          }

          auto w_span = out.write_span();
          if (w_span.empty())
          {
            return work_status_e::idle;
          }

          if (r_span.size() > max_chunk_samples)
          {
            r_span = r_span.first(max_chunk_samples);
          }
          if (w_span.size() > max_chunk_samples)
          {
            w_span = w_span.first(max_chunk_samples);
          }

          const io_count_t io = detail::invoke_stage<InT, OutT>(st, r_span, w_span);
          if (io.consumed == 0 && io.produced == 0)
          {
            if (upstream_closed && in.read_span().size() <= r_span.size())
            {
              // Remaining fractional tail is smaller than one decimation/resampler block.
              in.commit(r_span.size());
              out.close();
              return work_status_e::done;
            }
            return work_status_e::idle;
          }
          produced += io.produced;

          if (io.consumed > 0)
          {
            std::array<stream_tag_t, 32> tag_buf{};
            uint64_t cursor = 0;
            std::size_t n_tags = 0;
            do
            {
              n_tags = in.read_tags(io.consumed, tag_buf, cursor);
              for (std::size_t k = 0; k < n_tags; ++k)
              {
                stream_tag_t fwd = tag_buf[k];
                // Tags leave in input order; keep their output offsets in that
                // order too, which pruning the output tag ring relies on.
                last_tag = std::max(last_tag, tag_out(std::as_const(st), fwd.offset - in_origin, produced));
                if (fwd.key == tag_key_e::sample_rate_hz)
                {
                  fwd = tag_rate(std::as_const(st), last_tag, fwd);
                }
                fwd.offset = out_origin + last_tag;
                (void)out.push_tag(fwd);
              }
            } while (n_tags == tag_buf.size());
            in.commit(io.consumed);
          }

          if (io.produced > 0)
          {
            out.commit(io.produced);
          }

          if (in.eof())
          {
            out.close();
            return work_status_e::done;
          }
          return work_status_e::progressed;
        },
        /*polls_outside=*/false);
  }

  struct node_t
  {
    std::string name;
    work_fn_t work;
    std::atomic<bool> done{false};
    bool polls_outside = true;
  };

  static constexpr std::size_t IDLE_SPIN_ROUNDS = 64;

  // Any node's progress may make another's work ready, so a worker that made
  // progress bumps the epoch and wakes the sleepers. The sleeper count keeps
  // the lock off the hot path when nobody sleeps; both sides use seq_cst so a
  // sleeper that registered is always seen, or saw the new epoch itself.
  auto signal_progress() noexcept -> void
  {
    m_epoch.fetch_add(1, std::memory_order_seq_cst);
    if (m_sleepers.load(std::memory_order_seq_cst) > 0)
    {
      const std::lock_guard<std::mutex> lock(m_wake_mutex);
      m_wake_cv.notify_all();
    }
  }

  auto sleep_until_progress(uint64_t seen, std::chrono::microseconds timeout, const std::stop_token& stoken) noexcept
      -> void
  {
    m_sleepers.fetch_add(1, std::memory_order_seq_cst);
    {
      std::unique_lock<std::mutex> lock(m_wake_mutex);
      (void)m_wake_cv.wait_for(lock, timeout, [&] {
        return m_epoch.load(std::memory_order_seq_cst) != seen || stoken.stop_requested() ||
               m_stop_requested.load(std::memory_order_acquire);
      });
    }
    m_sleepers.fetch_sub(1, std::memory_order_seq_cst);
  }

  std::vector<std::unique_ptr<node_t>> m_nodes;
  std::vector<std::jthread> m_threads;
  std::atomic<bool> m_stop_requested{false};
  std::atomic<uint64_t> m_epoch{0};
  std::atomic<uint32_t> m_sleepers{0};
  std::mutex m_wake_mutex;
  std::condition_variable m_wake_cv;
};

} // namespace sig

#endif // SIG_HOSTED
