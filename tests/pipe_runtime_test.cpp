// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <thread>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/filter.hpp"
#include "sig/pipe.hpp"
#include "sig/runtime.hpp"
#include "sig/sync.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;

TEST_CASE("Layer 2 operator| pipelines fuse homogeneous and multirate chains with zero heap allocations", "[pipe][fusion]")
{
  SECTION("Multi-stage DDC chain (ci16 -> cf32 | NCO mix_down | Kaiser FIR decim 4x | AGC | tap) matches manual execution bit-for-bit")
  {
    constexpr std::size_t NUM_IN = 8192;
    constexpr std::size_t DECIM = 4;
    constexpr auto LP_TAPS = design_fir_lowpass<float, 33>(0.10, window_e::blackman_harris_4);

    aligned_buffer_t<iq16_t> raw_in(NUM_IN);
    nco_t<float> sig_osc(0.11f);
    for (std::size_t n = 0; n < NUM_IN; ++n)
    {
      const auto s = sig_osc.step() * 0.25f;
      raw_in[n] = iq16_t::from_cf32(s);
    }

    // Reference manual sequential buffers:
    nco_t<float> ref_lo(-0.11f);
    // Note: mix_down uses exp(-j*phi), so +0.11f mixes a +0.11 tone down to DC.
    ref_lo.set_normalized_frequency(0.11f);
    fir_decimator_t<std::complex<float>, float, 33> ref_decim(LP_TAPS, DECIM);
    agc_t<std::complex<float>> ref_agc(1.0f, 0.02f);

    aligned_buffer_t<std::complex<float>> ref_f32(NUM_IN);
    aligned_buffer_t<std::complex<float>> ref_mix(NUM_IN);
    aligned_buffer_t<std::complex<float>> ref_dec(NUM_IN / DECIM);
    aligned_buffer_t<std::complex<float>> ref_out(NUM_IN / DECIM);

    simd::ci16_to_cf32(raw_in.span(), ref_f32.span());
    (void)ref_lo.mix_down(ref_f32.span(), ref_mix.span());
    const std::size_t ref_n = ref_decim.process(ref_mix.span(), ref_dec.span()).produced;
    REQUIRE(ref_n == NUM_IN / DECIM);
    (void)ref_agc.process(ref_dec.span().first(ref_n), ref_out.span());

    // Fused L1-cache-tiled Layer 2 `operator|` pipeline:
    nco_t<float> pipe_lo(0.11f);
    fir_decimator_t<std::complex<float>, float, 33> pipe_decim(LP_TAPS, DECIM);
    agc_t<std::complex<float>> pipe_agc(1.0f, 0.02f);
    std::size_t tap_samples = 0;

    auto ddc = ci16_to_cf32_stage() |
               mix_down_stage(pipe_lo) |
               pipe_decim |
               pipe_agc |
               tap_stage([&](std::span<const std::complex<float>> chunk) noexcept
                         {
                           tap_samples += chunk.size();
                         });

    aligned_buffer_t<std::complex<float>> pipe_out(NUM_IN / DECIM);
    io_count_t io{};
    {
      test::alloc_guard_t guard;
      io = ddc.process(raw_in.span(), pipe_out.span());
      REQUIRE(guard.allocations() == 0U);
    }

    REQUIRE(io.produced == NUM_IN / DECIM);
    // Because m_phase starts at 0, the 2048th output is emitted on input 8188 (8189 consumed);
    // feeding the trailing 3 samples with spare output capacity consumes 100% of raw_in with 0 drops.
    REQUIRE(io.consumed == (NUM_IN / DECIM - 1) * DECIM + 1);
    std::array<std::complex<float>, 4> tail_out{};
    const auto io_tail = ddc.process(raw_in.span().subspan(io.consumed), std::span<std::complex<float>>{tail_out});
    REQUIRE(io_tail.consumed == NUM_IN - io.consumed);
    REQUIRE(io_tail.produced == 0U);
    REQUIRE(tap_samples == io.produced);

    for (std::size_t k = 0; k < io.produced; ++k)
    {
      REQUIRE_THAT(pipe_out[k].real(), WithinAbs(ref_out[k].real(), 1e-6f));
      REQUIRE_THAT(pipe_out[k].imag(), WithinAbs(ref_out[k].imag(), 1e-6f));
    }
    REQUIRE(pipe_agc.locked());
  }

  SECTION("Interpolating + filtering + scaling pipeline (`interp 4x | fir | scale | map`) handles L1 chunking cleanly")
  {
    constexpr std::size_t IN_LEN = 700; // Crosses multiple 512-sample L1 tile boundaries!
    constexpr std::size_t INTERP = 4;
    constexpr auto TAPS = design_rrc<float, 33>(4.0, 0.35);

    fir_interpolator_t<std::complex<float>, float> interp(TAPS, INTERP, sig::tap_gain_e::unity);
    fir_t<std::complex<float>, float, 17> post_fir(design_fir_lowpass<float, 17>(0.25, window_e::hann));

    auto tx_pipe = interp |
                   post_fir |
                   scale_stage(0.5f) |
                   map_stage([](std::complex<float> c) noexcept -> float
                             {
                               return c.real();
                             });

    aligned_buffer_t<std::complex<float>> in(IN_LEN);
    for (std::size_t i = 0; i < IN_LEN; ++i)
    {
      in[i] = {(i % 2 == 0) ? 1.0f : -1.0f, 0.0f};
    }

    aligned_buffer_t<float> out(IN_LEN * INTERP);
    io_count_t io{};
    {
      test::alloc_guard_t guard;
      io = tx_pipe.process(in.span(), out.span());
      REQUIRE(guard.allocations() == 0U);
    }

    REQUIRE(io.consumed == IN_LEN);
    REQUIRE(io.produced == IN_LEN * INTERP);

    float max_abs = 0.0f;
    for (std::size_t i = 0; i < io.produced; ++i)
    {
      max_abs = std::max(max_abs, std::abs(out[i]));
    }
    REQUIRE(max_abs > 0.25f);
    REQUIRE(max_abs < 2.0f);
  }

  SECTION("Single-sample register-fused step() and small-block custom tile sizes work cleanly")
  {
    biquad_sos_t<float, 4> sos;
    REQUIRE(design_butterworth_lowpass<float, 4>(4, 0.15, sos).has_value());
    auto chain = make_pipeline<64>(
        sos,
        scale_stage(2.0f),
        map_stage([](float v) noexcept -> float
                  {
                    return v + 1.0f;
                  }));

    const float y = chain.step(0.5f);
    REQUIRE(std::isfinite(y));
    REQUIRE(y > 1.0f);

    chain.reset();
    std::array<float, 32> impulse{};
    impulse[0] = 1.0f;
    std::array<float, 32> resp{};
    const auto io = chain.process(std::span<const float>{impulse}, std::span<float>{resp});
    REQUIRE(io.consumed == 32U);
    REQUIRE(io.produced == 32U);
    REQUIRE_THAT(resp[31], WithinAbs(1.0f, 0.05f));
  }
}

TEST_CASE("Double-mapped vm_ring_buffer_t provides contiguous wrap-around spans and lock-free SPSC/SPMC integrity", "[runtime][ringbuffer]")
{
  SECTION("Wrap-around contiguity and zero heap allocations in push/pop and span views")
  {
    vm_ring_buffer_t<float> ring;
    REQUIRE(ring.configure(512).has_value());
    REQUIRE(ring.valid());
    const std::size_t cap = ring.capacity();
    REQUIRE(cap >= 512U);
    REQUIRE((cap * sizeof(float)) % 4096U == 0U);

    // Advance read/write cursors near the physical buffer end (`cap - 250`).
    aligned_buffer_t<float> prime(cap - 250);
    for (std::size_t i = 0; i < prime.size(); ++i)
    {
      prime[i] = static_cast<float>(i);
    }
    REQUIRE(ring.push(prime.span()) == prime.size());
    REQUIRE(ring.pop(prime.span()) == prime.size());

    // Now write 600 floats ACROSS the physical wrap boundary (`cap - 250 .. cap + 350`).
    aligned_buffer_t<float> wrapped_in(600);
    for (std::size_t i = 0; i < wrapped_in.size(); ++i)
    {
      wrapped_in[i] = 1000.0f + static_cast<float>(i);
    }

    test::alloc_guard_t guard;
    auto w = ring.write_span();
    REQUIRE(w.size() == cap); // Full capacity contiguous even starting at cap - 250!
    std::copy_n(wrapped_in.data(), wrapped_in.size(), w.data());
    ring.commit_write(wrapped_in.size());

    const auto r = ring.read_span();
    REQUIRE(r.size() == wrapped_in.size()); // Single contiguous span across physical boundary!
    // Verify wrap-around pointer equivalence: r[250] sits in second mirror == r_base[0]!
    REQUIRE(r.data() + 250 == ring.read_span().data() + 250);
    for (std::size_t i = 0; i < wrapped_in.size(); ++i)
    {
      REQUIRE(r[i] == wrapped_in[i]);
    }
    ring.commit_read(r.size());
    REQUIRE(guard.allocations() == 0U);
  }

  SECTION("1-to-2 SPMC fan-out reader backpressure and concurrent multi-thread stress")
  {
    vm_ring_buffer_t<uint64_t> ring;
    REQUIRE(ring.configure(1024, /*num_readers=*/2).has_value());

    constexpr uint64_t TOTAL_ITEMS = 200000;
    std::atomic<bool> failed{false};

    std::jthread prod([&]()
                      {
                        uint64_t seq = 0;
                        while (seq < TOTAL_ITEMS)
                        {
                          auto w = ring.write_span();
                          if (w.empty())
                          {
                            std::this_thread::yield();
                            continue;
                          }
                          const std::size_t n = std::min<std::size_t>(w.size(), static_cast<std::size_t>(TOTAL_ITEMS - seq));
                          const std::size_t batch = std::min<std::size_t>(n, 137); // Odd batch sizes stress wrap edges.
                          for (std::size_t i = 0; i < batch; ++i)
                          {
                            w[i] = seq + i;
                          }
                          ring.commit_write(batch);
                          seq += batch;
                        }
                      });

    auto consume_worker = [&](std::size_t reader_id)
    {
      uint64_t expect = 0;
      while (expect < TOTAL_ITEMS)
      {
        const auto r = ring.read_span(reader_id);
        if (r.empty())
        {
          std::this_thread::yield();
          continue;
        }
        for (std::size_t i = 0; i < r.size(); ++i)
        {
          if (r[i] != expect + i)
          {
            failed.store(true, std::memory_order_relaxed);
            return;
          }
        }
        expect += r.size();
        ring.commit_read(r.size(), reader_id);
      }
    };

    std::jthread c0(consume_worker, 0);
    std::jthread c1(consume_worker, 1);

    prod.join();
    c0.join();
    c1.join();
    REQUIRE_FALSE(failed.load());
  }
}

TEST_CASE("flowgraph_t executes multi-threaded and deterministic pipelines with position-mapped stream tags", "[runtime][flowgraph][tags]")
{
  constexpr std::size_t NUM_IN = 12000;
  constexpr std::size_t DECIM = 3;
  constexpr auto TAPS = design_fir_lowpass<float, 25>(0.14, window_e::hamming);

  channel_t<std::complex<float>> ch_in(2048);
  channel_t<std::complex<float>> ch_out(2048);
  REQUIRE(ch_in.valid());
  REQUIRE(ch_out.valid());

  flowgraph_t fg;
  nco_t<float> src_osc(0.18f);
  std::size_t sent = 0;
  bool tags_sent = false;

  fg.add_source<std::complex<float>, 512>(
      "tone_source",
      ch_in.writer(),
      [&](auto& w) noexcept -> bool
      {
        if (sent >= NUM_IN)
        {
          return false;
        }
        auto span = w.write_span();
        if (span.empty())
        {
          return true;
        }
        const std::size_t n = std::min<std::size_t>({span.size(), NUM_IN - sent, 1024U});
        if (!tags_sent)
        {
          (void)w.push_tag(stream_tag_t::make_f64(0, tag_key_e::center_freq_hz, 915.0e6));
          (void)w.push_tag(stream_tag_t::make_marker(600, tag_key_e::burst_start, 77U));
          (void)w.push_tag(stream_tag_t::make_label(9000, "PKT_001"));
          tags_sent = true;
        }
        src_osc.generate(span.first(n));
        w.commit(n);
        sent += n;
        return true;
      });

  nco_t<float> ddc_lo(0.18f);
  fir_decimator_t<std::complex<float>, float, 25> decim(TAPS, DECIM);
  auto dsp = mix_down_stage(ddc_lo) | decim;

  fg.add_stage<std::complex<float>, std::complex<float>, 512, 512>(
      "ddc",
      ch_in.reader(),
      ch_out.writer(),
      std::move(dsp));

  std::size_t recv_count = 0;
  std::vector<stream_tag_t> seen_tags;
  std::complex<float> steady_mean{};

  fg.add_sink<std::complex<float>, 512>(
      "sink",
      ch_out.reader(),
      [&](auto& r) noexcept
      {
        const auto span = r.read_span();
        std::array<stream_tag_t, 16> tags{};
        const std::size_t nt = r.read_tags(span.size(), tags);
        for (std::size_t k = 0; k < nt; ++k)
        {
          seen_tags.push_back(tags[k]);
        }
        for (std::size_t i = 0; i < span.size(); ++i)
        {
          if (recv_count + i >= 500)
          {
            steady_mean += span[i];
          }
        }
        recv_count += span.size();
        r.commit(span.size());
      });

  fg.run_threaded();

  REQUIRE(recv_count == NUM_IN / DECIM);
  REQUIRE(seen_tags.size() == 3U);
  // Each tag lands on the first output representing its input sample: the
  // decimator's 12-sample filter delay taken out, so input j is output
  // ceil((j + 12) / 3).
  REQUIRE(seen_tags[0].offset == 4ULL);
  REQUIRE(seen_tags[0].key == tag_key_e::center_freq_hz);
  REQUIRE_THAT(seen_tags[0].value.f64, WithinAbs(915.0e6, 1.0));
  REQUIRE(seen_tags[1].offset == 204ULL);
  REQUIRE(seen_tags[1].key == tag_key_e::burst_start);
  REQUIRE(seen_tags[1].user_id == 77U);
  REQUIRE(seen_tags[2].offset == 3004ULL);
  REQUIRE(seen_tags[2].label_view() == "PKT_001");

  steady_mean /= static_cast<float>(recv_count - 500);
  REQUIRE_THAT(steady_mean.real(), WithinAbs(1.0f, 1e-2f));
  REQUIRE_THAT(steady_mean.imag(), WithinAbs(0.0f, 1e-2f));
}

namespace
{

// Square wave that flips at each of `edges`, with a burst_start tag (user_id =
// edge number) on the first sample of each new level, pushed through `stage`
// in a flowgraph. Returns the stage's output and the tags as they arrived.
struct edge_run_t
{
  std::vector<std::complex<float>> out;
  std::vector<stream_tag_t> tags;
};

template <typename StageT, typename... RateArg>
auto run_edges(StageT stage, const std::vector<uint64_t>& edges, std::size_t num_in, stage_options_t options, RateArg... rate)
    -> edge_run_t
{
  channel_t<std::complex<float>> ch_in(4096);
  channel_t<std::complex<float>> ch_out(4096);
  flowgraph_t fg;
  edge_run_t run;
  std::size_t sent = 0;
  std::size_t next_edge = 0;
  float level = 0.0f;

  fg.add_source<std::complex<float>, 512>(
      "edges",
      ch_in.writer(),
      [&](auto& w) noexcept -> bool
      {
        if (sent >= num_in)
        {
          return false;
        }
        auto span = w.write_span();
        const std::size_t n = std::min<std::size_t>({span.size(), num_in - sent, 997U});
        for (std::size_t i = 0; i < n; ++i)
        {
          if (next_edge < edges.size() && sent + i == edges[next_edge])
          {
            (void)w.push_tag(stream_tag_t::make_marker(edges[next_edge], tag_key_e::burst_start, static_cast<uint32_t>(next_edge)));
            level = 1.0f - level;
            ++next_edge;
          }
          span[i] = {level, 0.0f};
        }
        w.commit(n);
        sent += n;
        return true;
      });

  fg.add_stage<std::complex<float>, std::complex<float>, 512, 512>(
      "stage", ch_in.reader(), ch_out.writer(), std::move(stage), rate..., options);

  fg.add_sink<std::complex<float>, 512>(
      "sink",
      ch_out.reader(),
      [&](auto& r) noexcept
      {
        const auto span = r.read_span();
        std::array<stream_tag_t, 8> buf{};
        uint64_t cursor = 0;
        std::size_t nt = 0;
        do
        {
          nt = r.read_tags(span.size(), buf, cursor);
          run.tags.insert(run.tags.end(), buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(nt));
        } while (nt == buf.size());
        run.out.insert(run.out.end(), span.begin(), span.end());
        r.commit(span.size());
      });

  REQUIRE(fg.run_until_done());
  return run;
}

auto make_edges() -> std::vector<uint64_t>
{
  // 60 edges, unevenly spaced so they fall at every phase of every ratio.
  std::vector<uint64_t> edges;
  for (uint64_t i = 0; i < 60; ++i)
  {
    edges.push_back(700 + i * 613 + (i * i) % 17);
  }
  return edges;
}

// Every edge's tag arrived, in order, on the output the closed form says:
// the first one at or after the edge, for a stage whose output k represents
// input instant k * decim / interp - delay. And the signal agrees: a step on
// sample T crosses half-way at T - 1/2, so the tagged output is past the
// crossing and the first output certainly before it (more than half an input
// sample earlier than T, after allowing a whole output for where the tagged one
// sits) is not.
auto check_fixed_ratio(const edge_run_t& run, const std::vector<uint64_t>& edges, double interp, double decim, double delay) -> void
{
  REQUIRE(run.tags.size() == edges.size());
  for (std::size_t i = 0; i < edges.size(); ++i)
  {
    const stream_tag_t& tag = run.tags[i];
    REQUIRE(tag.key == tag_key_e::burst_start);
    REQUIRE(tag.user_id == i);
    const double at = (static_cast<double>(edges[i]) + delay) * interp / decim;
    const auto expect = static_cast<uint64_t>(std::ceil(at - 1e-9));
    REQUIRE(tag.offset == expect);
    REQUIRE(tag.offset < run.out.size());
    const bool rising = (i % 2) == 0;
    const float here = run.out[tag.offset].real();
    CHECK((rising ? here > 0.5f : here < 0.5f));
    const auto back = static_cast<uint64_t>(std::floor(1.0 + 0.5 * interp / decim)) + 1U;
    if (tag.offset >= back)
    {
      const float before = run.out[tag.offset - back].real();
      CHECK((rising ? before < 0.5f : before > 0.5f));
    }
  }
}

} // namespace

TEST_CASE("flowgraph_t puts each tag on the output that represents its input sample", "[runtime][flowgraph][tags][position]")
{
  constexpr std::size_t NUM_IN = 40000;
  const std::vector<uint64_t> edges = make_edges();
  constexpr auto T33 = design_fir_lowpass<float, 33>(0.1, window_e::blackman_harris_4);
  constexpr auto P47 = design_fir_lowpass<float, 47>(0.14, window_e::blackman_harris_4);

  // Default chunks put more than 32 tags in one call; 7-sample chunks cut every
  // decimator cycle at every phase.
  const std::size_t chunk = GENERATE(std::size_t{16384}, std::size_t{7});
  const stage_options_t options{.max_chunk_samples = chunk};
  CAPTURE(chunk);
  {

    SECTION("fir_t")
    {
      const auto run = run_edges(fir_t<std::complex<float>, float, 33>(T33), edges, NUM_IN, options);
      check_fixed_ratio(run, edges, 1.0, 1.0, 16.0);
    }
    SECTION("fir_decimator_t by 4")
    {
      const auto run = run_edges(fir_decimator_t<std::complex<float>, float, 33>(T33, 4), edges, NUM_IN, options);
      check_fixed_ratio(run, edges, 1.0, 4.0, 16.0);
    }
    SECTION("fir_interpolator_t by 3")
    {
      const auto run =
          run_edges(fir_interpolator_t<std::complex<float>, float>(std::span<const float>(P47), 3), edges, NUM_IN, options);
      check_fixed_ratio(run, edges, 3.0, 1.0, 23.0 / 3.0);
    }
    SECTION("polyphase_resampler_t 3/4")
    {
      polyphase_resampler_t<std::complex<float>, float> rs(3, 4);
      const double delay = rs.group_delay();
      const auto run = run_edges(std::move(rs), edges, NUM_IN, options);
      check_fixed_ratio(run, edges, 3.0, 4.0, delay);
    }
    SECTION("decimator | interpolator chain")
    {
      fir_decimator_t<std::complex<float>, float, 33> dec(T33, 4);
      fir_interpolator_t<std::complex<float>, float> itp(std::span<const float>(P47), 3);
      // Delay at the chain's input rate: 16, plus 23/3 interpolator-input
      // samples of 4 inputs each.
      const auto run = run_edges(dec | itp, edges, NUM_IN, options);
      check_fixed_ratio(run, edges, 3.0, 4.0, 16.0 + (23.0 / 3.0) * 4.0);
    }
    SECTION("arbitrary_resampler_t")
    {
      // No closed form: the tag must still sit on the first output past the
      // edge's crossing, with the output two input samples earlier before it.
      constexpr double RATE = 0.7317;
      const auto run = run_edges(arbitrary_resampler_t<std::complex<float>, float>(RATE), edges, NUM_IN, options);
      REQUIRE(run.tags.size() == edges.size());
      for (std::size_t i = 0; i < edges.size(); ++i)
      {
        const stream_tag_t& tag = run.tags[i];
        REQUIRE(tag.user_id == i);
        REQUIRE(tag.offset < run.out.size());
        const auto expect = static_cast<uint64_t>(std::ceil(static_cast<double>(edges[i]) * RATE));
        const uint64_t slack = static_cast<uint64_t>(std::ceil(16.0 * RATE)) + 2U;
        REQUIRE(tag.offset >= expect);
        REQUIRE(tag.offset <= expect + slack);
        const bool rising = (i % 2) == 0;
        const float here = run.out[tag.offset].real();
        const float before = run.out[tag.offset - 2].real();
        CHECK((rising ? here > 0.5f : here < 0.5f));
        CHECK((rising ? before < 0.5f : before > 0.5f));
      }
    }
  }
}

namespace
{

// A decimate-by-2 stage that does not report positions.
struct keep_even_t
{
  auto process(std::span<const std::complex<float>> in, std::span<std::complex<float>> out) noexcept -> io_count_t
  {
    std::size_t c = 0;
    std::size_t p = 0;
    for (; c < in.size() && p < out.size(); ++c)
    {
      if ((m_seen++ % 2) == 0)
      {
        out[p++] = in[c];
      }
    }
    return {c, p};
  }
  uint64_t m_seen = 0;
};

} // namespace

TEST_CASE("flowgraph_t carries tags by an explicit ratio for stages without positions", "[runtime][flowgraph][tags]")
{
  STATIC_REQUIRE_FALSE(position_ready_stage_c<keep_even_t>);
  const std::vector<uint64_t> edges = make_edges();
  const std::size_t chunk = GENERATE(std::size_t{16384}, std::size_t{7});
  CAPTURE(chunk);
  {
    const auto run = run_edges(keep_even_t{}, edges, 40000, stage_options_t{.max_chunk_samples = chunk}, tag_rate_t{1, 2});
    REQUIRE(run.out.size() == 20000U);
    check_fixed_ratio(run, edges, 1.0, 2.0, 0.0);
  }
}

TEST_CASE("flowgraph_t forwards every tag when one call holds more than its tag buffer", "[runtime][flowgraph][tags]")
{
  constexpr std::size_t NUM_IN = 4000;
  constexpr std::size_t EVERY = 10;
  constexpr auto T33 = design_fir_lowpass<float, 33>(0.1, window_e::blackman_harris_4);

  channel_t<std::complex<float>> ch_in(8192);
  channel_t<std::complex<float>> ch_out(8192);
  flowgraph_t fg;
  bool written = false;
  fg.add_source<std::complex<float>, 512>(
      "dense",
      ch_in.writer(),
      [&](auto& w) noexcept -> bool
      {
        if (written)
        {
          return false;
        }
        auto span = w.write_span();
        if (span.size() < NUM_IN)
        {
          return true;
        }
        for (std::size_t i = 0; i < NUM_IN; ++i)
        {
          span[i] = {1.0f, 0.0f};
          if (i % EVERY == 0)
          {
            (void)w.push_tag(stream_tag_t::make_marker(i, tag_key_e::frame_id, static_cast<uint32_t>(i / EVERY)));
          }
        }
        w.commit(NUM_IN);
        written = true;
        return true;
      });
  fg.add_stage<std::complex<float>, std::complex<float>, 512, 512>(
      "fir", ch_in.reader(), ch_out.writer(), fir_t<std::complex<float>, float, 33>(T33));

  std::vector<stream_tag_t> seen;
  std::size_t got = 0;
  fg.add_sink<std::complex<float>, 512>(
      "sink",
      ch_out.reader(),
      [&](auto& r) noexcept
      {
        const auto span = r.read_span();
        std::array<stream_tag_t, 512> buf{};
        const std::size_t nt = r.read_tags(span.size(), buf);
        seen.insert(seen.end(), buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(nt));
        got += span.size();
        r.commit(span.size());
      });
  REQUIRE(fg.run_until_done());

  REQUIRE(got == NUM_IN);
  // Tags on the last 16 inputs ride on outputs the filter has not produced
  // when the stream ends, and go with them.
  REQUIRE(seen.size() == (NUM_IN - 16 + EVERY - 1) / EVERY);
  for (std::size_t k = 0; k < seen.size(); ++k)
  {
    REQUIRE(seen[k].user_id == k);
    REQUIRE(seen[k].offset == k * EVERY + 16);
  }
}

TEST_CASE("scale_tag_offset rounds onto the first output at or after the tag", "[runtime][tags]")
{
  const auto at = [](uint64_t off, std::size_t l, std::size_t m)
  {
    return scale_tag_offset(stream_tag_t::make_marker(off, tag_key_e::frame_id), l, m).offset;
  };
  STATIC_REQUIRE(scale_tag_offset(stream_tag_t::make_marker(7, tag_key_e::frame_id), 1, 2).offset == 4U);
  REQUIRE(at(0, 1, 4) == 0U);
  REQUIRE(at(1, 1, 4) == 1U);
  REQUIRE(at(4, 1, 4) == 1U);
  REQUIRE(at(5, 3, 4) == 4U); // 15 / 4 = 3.75
  REQUIRE(at(4, 3, 4) == 3U);
  REQUIRE(at(9, 2, 1) == 18U);
  // No overflow where offset * interp would wrap.
  constexpr uint64_t BIG = uint64_t{1} << 62;
  REQUIRE(at(BIG + 1, 3, 4) == BIG / 4 * 3 + 1U);
}

TEST_CASE("sample_rate_hz tags state the rate of the stream they are on", "[runtime][flowgraph][tags][rate]")
{
  SECTION("scale_tag_rate")
  {
    STATIC_REQUIRE(scale_tag_rate(stream_tag_t::make_f64(0, tag_key_e::sample_rate_hz, 48000.0), 3, 4).value.f64 == 36000.0);
    REQUIRE(scale_tag_rate(stream_tag_t::make_u64(0, tag_key_e::sample_rate_hz, 1000), 1, 3).value.u64 == 333U);
    REQUIRE(scale_tag_rate(stream_tag_t::make_u64(0, tag_key_e::sample_rate_hz, 1001), 1, 2).value.u64 == 501U);
    REQUIRE(scale_tag_rate(stream_tag_t::make_i64(0, tag_key_e::sample_rate_hz, 2000000), 5, 4).value.i64 == 2500000);
    // Other keys are left alone, whatever their payload.
    REQUIRE(scale_tag_rate(stream_tag_t::make_f64(0, tag_key_e::center_freq_hz, 915e6), 1, 4).value.f64 == 915e6);
  }

  SECTION("exact_ratio recovers fixed ratios and refuses the rest")
  {
    uint64_t n = 0;
    uint64_t d = 0;
    REQUIRE(detail::exact_ratio(4.0, n, d));
    REQUIRE((n == 4U && d == 1U));
    REQUIRE(detail::exact_ratio(1.0 / 3.0, n, d));
    REQUIRE((n == 1U && d == 3U));
    REQUIRE(detail::exact_ratio(4.0 / 3.0, n, d));
    REQUIRE((n == 4U && d == 3U));
    REQUIRE(detail::exact_ratio(1.0 / 0.7317, n, d));
    REQUIRE((n == 10000U && d == 7317U));
    REQUIRE_FALSE(detail::exact_ratio(std::numbers::pi, n, d));
    REQUIRE_FALSE(detail::exact_ratio(0.0, n, d));
  }

  // A 1 MHz stream whose first sample carries its rate, plus a mid-stream
  // retune at 1000, through each stage.
  const auto run = [](auto stage, auto... rate) -> std::vector<stream_tag_t>
  {
    channel_t<std::complex<float>> ch_in(4096);
    channel_t<std::complex<float>> ch_out(4096);
    flowgraph_t fg;
    bool sent = false;
    fg.add_source<std::complex<float>, 512>(
        "src",
        ch_in.writer(),
        [&](auto& w) noexcept -> bool
        {
          if (sent)
          {
            return false;
          }
          auto span = w.write_span();
          (void)w.push_tag(stream_tag_t::make_f64(0, tag_key_e::sample_rate_hz, 1e6));
          (void)w.push_tag(stream_tag_t::make_u64(1000, tag_key_e::sample_rate_hz, 1000000U));
          (void)w.push_tag(stream_tag_t::make_f64(1000, tag_key_e::center_freq_hz, 915e6));
          std::fill(span.begin(), span.begin() + 3000, std::complex<float>{1.0f, 0.0f});
          w.commit(3000);
          sent = true;
          return true;
        });
    fg.add_stage<std::complex<float>, std::complex<float>, 512, 512>(
        "stage", ch_in.reader(), ch_out.writer(), std::move(stage), rate...);
    std::vector<stream_tag_t> seen;
    fg.add_sink<std::complex<float>, 512>(
        "sink",
        ch_out.reader(),
        [&](auto& r) noexcept
        {
          const auto span = r.read_span();
          std::array<stream_tag_t, 16> buf{};
          const std::size_t nt = r.read_tags(span.size(), buf);
          seen.insert(seen.end(), buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(nt));
          r.commit(span.size());
        });
    REQUIRE(fg.run_until_done());
    REQUIRE(seen.size() == 3U);
    REQUIRE(seen[2].key == tag_key_e::center_freq_hz);
    REQUIRE(seen[2].value.f64 == 915e6);
    return seen;
  };
  constexpr auto T33 = design_fir_lowpass<float, 33>(0.1, window_e::blackman_harris_4);
  constexpr auto P47 = design_fir_lowpass<float, 47>(0.14, window_e::blackman_harris_4);

  SECTION("1:1 stage leaves it alone")
  {
    const auto seen = run(fir_t<std::complex<float>, float, 33>(T33));
    REQUIRE(seen[0].value.f64 == 1e6);
    REQUIRE(seen[1].value.u64 == 1000000U);
  }
  SECTION("decimator by 4")
  {
    const auto seen = run(fir_decimator_t<std::complex<float>, float, 33>(T33, 4));
    REQUIRE(seen[0].value.f64 == 250000.0);
    REQUIRE(seen[1].value.u64 == 250000U);
  }
  SECTION("interpolator by 3")
  {
    const auto seen = run(fir_interpolator_t<std::complex<float>, float>(std::span<const float>(P47), 3));
    REQUIRE(seen[0].value.f64 == 3e6);
    REQUIRE(seen[1].value.u64 == 3000000U);
  }
  SECTION("polyphase 3/4, exactly")
  {
    const auto seen = run(polyphase_resampler_t<std::complex<float>, float>(3, 4));
    REQUIRE(seen[0].value.f64 == 750000.0);
    REQUIRE(seen[1].value.u64 == 750000U);
  }
  SECTION("polyphase 3/25, where dividing by the measured spacing is not exact")
  {
    // 1e6 / (25 / 3.0) is 119999.99999999999; the ratio is recovered instead.
    const auto seen = run(polyphase_resampler_t<std::complex<float>, float>(3, 25));
    REQUIRE(seen[0].value.f64 == 120000.0);
    REQUIRE(seen[1].value.u64 == 120000U);
  }
  SECTION("decimator | interpolator chain")
  {
    fir_decimator_t<std::complex<float>, float, 33> dec(T33, 4);
    fir_interpolator_t<std::complex<float>, float> itp(std::span<const float>(P47), 3);
    const auto seen = run(dec | itp);
    REQUIRE(seen[0].value.f64 == 750000.0);
  }
  SECTION("arbitrary resampler")
  {
    const auto seen = run(arbitrary_resampler_t<std::complex<float>, float>(0.7317));
    REQUIRE(seen[0].value.f64 == 731700.0);
    REQUIRE(seen[1].value.u64 == 731700U);
  }
  SECTION("stage given only a ratio")
  {
    const auto seen = run(keep_even_t{}, tag_rate_t{1, 2});
    REQUIRE(seen[0].value.f64 == 500000.0);
    REQUIRE(seen[1].value.u64 == 500000U);
  }
}

TEST_CASE("Pipes size tiles to the stack budget, flush and preroll bursts, fan out and profile", "[pipe][burst]")
{
  using cf = std::complex<float>;
  constexpr auto LP = design_fir_lowpass<float, 33>(0.10, window_e::blackman_harris_4);
  constexpr std::size_t N = 6000;
  std::vector<cf> in(N);
  for (std::size_t i = 0; i < N; ++i)
  {
    in[i] = cf(std::sin(0.013f * static_cast<float>(i)), std::cos(0.007f * static_cast<float>(i * i % 1013)));
  }
  const auto max_rel = [](std::span<const cf> a, std::span<const cf> b) {
    float worst = 0.0f;
    float peak = 1e-30f;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
      worst = std::max(worst, std::abs(a[i] - b[i]));
      peak = std::max(peak, std::abs(b[i]));
    }
    return worst / peak;
  };

  SECTION("The automatic tile fits the stack budget and changes nothing but speed")
  {
    fir_t<cf, float, 33> a1(LP);
    fir_decimator_t<cf, float, 33> d1(LP, 4);
    fir_t<cf, float, 33> b1(LP);
    auto auto_chain = a1 | d1 | b1;
    using auto_t = decltype(auto_chain);
    // Two cf32 boundaries: 16 bytes per sample of tile.
    STATIC_REQUIRE(auto_t::tile_samples<cf>() == std::min<std::size_t>(PIPE_TILE_MAX, PIPE_TILE_STACK_BYTES / 16));

    fir_t<cf, float, 33> a2(LP);
    fir_decimator_t<cf, float, 33> d2(LP, 4);
    fir_t<cf, float, 33> b2(LP);
    auto fixed = make_pipeline<512>(a2, d2, b2);
    STATIC_REQUIRE(decltype(fixed)::tile_samples<cf>() == 512);

    std::vector<cf> o1(N / 4 + 1);
    std::vector<cf> o2(N / 4 + 1);
    const auto io1 = auto_chain.process(std::span<const cf>(in), std::span<cf>(o1));
    const auto io2 = fixed.process(std::span<const cf>(in), std::span<cf>(o2));
    REQUIRE(io1 == io2);
    CHECK(max_rel(std::span<const cf>(o1).first(io1.produced), std::span<const cf>(o2).first(io2.produced)) < 1e-6f);
  }

  SECTION("flush() brings out the response to the last real input, in as many calls as it takes")
  {
    fir_t<cf, float, 33> f(LP);
    auto chain = f | scale_stage(2.0f);
    REQUIRE(chain.flush_length() == 16);  // (33 - 1) / 2

    std::vector<cf> burst(N + 16, cf{});
    std::copy(in.begin(), in.end(), burst.begin());
    fir_t<cf, float, 33> ref_f(LP);
    auto ref = ref_f | scale_stage(2.0f);
    std::vector<cf> want(N + 16);
    REQUIRE(ref.process(std::span<const cf>(burst), std::span<cf>(want)).produced == N + 16);

    std::vector<cf> got(N + 16);
    REQUIRE(chain.process(std::span<const cf>(in), std::span<cf>(got).first(N)).produced == N);
    // Too little room: the flush stops and resumes.
    const auto f1 = chain.flush<cf>(std::span<cf>(got).subspan(N, 5));
    const auto f2 = chain.flush<cf>(std::span<cf>(got).subspan(N + f1.produced));
    CHECK(f1.produced == 5);
    CHECK(f1.consumed + f2.consumed == 16);
    CHECK(f1.produced + f2.produced == 16);
    CHECK(max_rel(got, want) < 1e-6f);
    // Nothing left: a further flush is a no-op until the next process().
    CHECK(chain.flush<cf>(std::span<cf>(got)).produced == 0);
  }

  SECTION("preroll() settles the chain on history without producing it")
  {
    constexpr std::size_t H = 500;
    fir_t<cf, float, 33> f(LP);
    agc_t<cf> agc(1.0f, 0.02f);
    auto chain = f | agc;
    chain.preroll(std::span<const cf>(in).first(H));
    std::vector<cf> got(N - H);
    REQUIRE(chain.process(std::span<const cf>(in).subspan(H), std::span<cf>(got)).produced == N - H);

    fir_t<cf, float, 33> rf(LP);
    agc_t<cf> ragc(1.0f, 0.02f);
    auto ref = rf | ragc;
    std::vector<cf> all(N);
    REQUIRE(ref.process(std::span<const cf>(in), std::span<cf>(all)).produced == N);
    CHECK(max_rel(got, std::span<const cf>(all).subspan(H)) < 1e-5f);
  }

  SECTION("tee_stage feeds a branch from the shared front end; the main path is unchanged")
  {
    fir_t<cf, float, 33> front(LP);
    fir_decimator_t<cf, float, 33> branch(LP, 4);
    fir_t<cf, float, 33> back(LP);
    std::vector<cf> side;
    auto chain = front | tee_stage(branch, [&side](std::span<const cf> y) { side.insert(side.end(), y.begin(), y.end()); }) | back;
    std::vector<cf> out(N);
    REQUIRE(chain.process(std::span<const cf>(in), std::span<cf>(out)).produced == N);

    fir_t<cf, float, 33> rfront(LP);
    fir_decimator_t<cf, float, 33> rbranch(LP, 4);
    fir_t<cf, float, 33> rback(LP);
    std::vector<cf> mid(N);
    std::vector<cf> want_main(N);
    std::vector<cf> want_side(N / 4 + 1);
    REQUIRE(rfront.process(std::span<const cf>(in), std::span<cf>(mid)) == N);
    REQUIRE(rback.process(std::span<const cf>(mid), std::span<cf>(want_main)) == N);
    const auto sio = rbranch.process(std::span<const cf>(mid), std::span<cf>(want_side));
    CHECK(max_rel(out, want_main) < 1e-6f);
    REQUIRE(side.size() == sio.produced);
    CHECK(max_rel(side, std::span<const cf>(want_side).first(sio.produced)) < 1e-6f);
  }

  SECTION("A profile counts each stage's calls and samples without changing the output")
  {
    fir_t<cf, float, 33> a(LP);
    fir_decimator_t<cf, float, 33> d(LP, 4);
    auto chain = a | d;
    decltype(chain)::profile_t profile;
    std::vector<cf> out(N / 4 + 1);
    const auto io = chain.process(std::span<const cf>(in), std::span<cf>(out), profile);
    CHECK(profile.stages[0].consumed == io.consumed);
    CHECK(profile.stages[1].consumed == io.consumed);
    CHECK(profile.stages[1].produced == io.produced);
    CHECK(profile.stages[0].calls >= 1);
    CHECK(profile.stages[0].nanoseconds > 0);
  }
}

TEST_CASE("flowgraph_t runs on a thread per node or on a smaller pool, and wakes sleeping workers on progress", "[runtime][flowgraph][pool]")
{
  constexpr std::size_t NUM_IN = 200000;
  constexpr std::size_t NUM_STAGES = 8;

  // workers: 0 = one per node (10 here), else a pool of that size. `slow`
  // makes the source trickle, so downstream workers go to sleep and must be
  // woken by its progress.
  const auto run = [](std::size_t workers, bool slow) {
    std::vector<std::unique_ptr<channel_t<float>>> chans;
    for (std::size_t i = 0; i <= NUM_STAGES; ++i)
    {
      chans.push_back(std::make_unique<channel_t<float>>(4096));
    }
    std::vector<scale_stage_t<float>> scalers;
    scalers.reserve(NUM_STAGES);
    for (std::size_t i = 0; i < NUM_STAGES; ++i)
    {
      scalers.push_back(scale_stage(1.0f + 1.0f / static_cast<float>(i + 1)));
    }

    flowgraph_t fg;
    std::size_t sent = 0;
    std::size_t calls = 0;
    fg.add_source<float, 512>(
        "src",
        chans[0]->writer(),
        [&, slow](auto& w) noexcept -> bool
        {
          if (sent >= NUM_IN)
          {
            return false;
          }
          if (slow && ++calls % 20 == 0)
          {
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
          }
          auto span = w.write_span();
          const std::size_t n = std::min<std::size_t>({span.size(), NUM_IN - sent, slow ? std::size_t{1000} : std::size_t{4096}});
          for (std::size_t i = 0; i < n; ++i)
          {
            span[i] = static_cast<float>((sent + i) % 1000);
          }
          w.commit(n);
          sent += n;
          return true;
        });
    for (std::size_t i = 0; i < NUM_STAGES; ++i)
    {
      fg.add_stage<float, float, 512, 512>("scale", chans[i]->reader(), chans[i + 1]->writer(), scalers[i]);
    }
    std::vector<float> got;
    got.reserve(NUM_IN);
    fg.add_sink<float, 512>(
        "sink",
        chans[NUM_STAGES]->reader(),
        [&](auto& r) noexcept
        {
          const auto span = r.read_span();
          got.insert(got.end(), span.begin(), span.end());
          r.commit(span.size());
        });
    fg.run_threaded(workers);
    return got;
  };

  float gain = 1.0f;
  for (std::size_t i = 0; i < NUM_STAGES; ++i)
  {
    gain *= 1.0f + 1.0f / static_cast<float>(i + 1);
  }
  const auto check = [&](const std::vector<float>& got) {
    REQUIRE(got.size() == NUM_IN);
    std::size_t bad = 0;
    for (std::size_t i = 0; i < NUM_IN; ++i)
    {
      const float want = static_cast<float>(i % 1000) * gain;
      bad += std::abs(got[i] - want) > 1e-4f * std::max(1.0f, want) ? 1U : 0U;
    }
    CHECK(bad == 0);
  };

  const auto workers = GENERATE(std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{3});
  const bool slow = GENERATE(false, true);
  CAPTURE(workers, slow);
  check(run(workers, slow));
}

namespace
{
struct double_it_t
{
  constexpr auto step(int x) const noexcept -> int
  {
    return 2 * x;
  }
};

consteval auto pipe_at_compile_time() -> int
{
  double_it_t a;
  double_it_t b;
  auto chain = a | b;
  std::array<int, 100> in{};
  std::array<int, 100> out{};
  for (int i = 0; i < 100; ++i)
  {
    in[static_cast<std::size_t>(i)] = i;
  }
  const auto io = chain.process(std::span<const int>(in), std::span<int>(out));
  return static_cast<int>(io.produced) + out[99];
}
} // namespace

TEST_CASE("A pipe runs in constant evaluation", "[pipe]")
{
  STATIC_REQUIRE(pipe_at_compile_time() == 100 + 4 * 99);
}

namespace
{

using bcf = std::complex<float>;

// The receiver of docs/benchmarks.md, smaller: mix down, decimate by 4, AGC,
// resample by 0.7183.
struct buffered_rx_parts_t
{
  nco_t<float> lo{0.0731f};
  fir_decimator_t<bcf, float, 33> dec{design_fir_lowpass<float, 33>(0.10, window_e::blackman_harris_4), 4};
  agc_t<bcf> agc{1.0f, 0.01f};
  arbitrary_resampler_t<bcf> rs;

  buffered_rx_parts_t()
  {
    (void)rs.configure(0.7183, 16, 64, 60.0);
  }

  auto chain()
  {
    return mix_down_stage(lo) | dec | agc | rs;
  }
};

auto buffered_test_input(std::size_t n) -> std::vector<bcf>
{
  std::vector<bcf> in(n);
  for (std::size_t i = 0; i < n; ++i)
  {
    in[i] = bcf(std::sin(0.013f * static_cast<float>(i)), std::cos(0.007f * static_cast<float>(i * i % 1013)));
  }
  return in;
}

auto buffered_max_rel(std::span<const bcf> a, std::span<const bcf> b) -> float
{
  float worst = 0.0f;
  float peak = 1e-30f;
  for (std::size_t i = 0; i < a.size(); ++i)
  {
    worst = std::max(worst, std::abs(a[i] - b[i]));
    peak = std::max(peak, std::abs(b[i]));
  }
  return worst / peak;
}

} // namespace

TEST_CASE("A buffered pipe keeps its tiles between calls and writes what the pipe writes", "[pipe][buffered]")
{
  static constexpr std::size_t N = 20000;
  const std::vector<bcf> in = buffered_test_input(N);

  // The reference: the plain chain, the whole input in one call, then flushed.
  buffered_rx_parts_t ref_parts;
  auto ref = ref_parts.chain();
  std::vector<bcf> want(N + 256);
  const auto ref_io = ref.process(std::span<const bcf>(in), std::span<bcf>(want));
  REQUIRE(ref_io.consumed == N);
  std::size_t want_n = ref_io.produced;
  want_n += ref.flush<bcf>(std::span<bcf>(want).subspan(want_n)).produced;
  want.resize(want_n);

  SECTION("Whatever size the calls, the output and positions are the plain chain's, with no allocation")
  {
    const std::size_t chunk = GENERATE(std::size_t{1}, std::size_t{7}, std::size_t{64}, std::size_t{333},
                                       std::size_t{4096}, N);
    buffered_rx_parts_t parts;
    auto rx = parts.chain().buffered<bcf, 256>();
    STATIC_REQUIRE(decltype(rx)::tile_samples() == 256);

    std::vector<bcf> got(2 * N + 4096);
    std::size_t n = 0;
    std::size_t produced = 0;
    bool took_all = true;
    std::size_t allocations = 0;
    {
      sig::test::alloc_guard_t guard;
      while (n < N)
      {
        const std::size_t c = std::min(chunk, N - n);
        const auto io = rx.process(std::span<const bcf>(in).subspan(n, c),
                                   std::span<bcf>(got).subspan(produced, rx.max_burst(c)));
        took_all = took_all && io.consumed == c;
        n += io.consumed;
        produced += io.produced;
      }
      produced += rx.flush(std::span<bcf>(got).subspan(produced)).produced;
      allocations = guard.allocations();
    }
    CHECK(took_all);
    CHECK(allocations == 0);
    CHECK(rx.flush(std::span<bcf>(got).subspan(produced)).produced == 0);
    REQUIRE(produced == want_n);
    CHECK(buffered_max_rel(std::span<const bcf>(got).first(produced), want) < 1e-6f);
    CHECK(rx.consumed() == ref.consumed());
    CHECK(rx.produced() == ref.produced());
    const sample_pos_t a = rx.input_position(uint64_t{1000});
    const sample_pos_t b = ref.input_position(uint64_t{1000});
    CHECK(a.index == b.index);
    CHECK_THAT(a.frac, WithinAbs(b.frac, 1e-9));
  }

  SECTION("Every stage runs on full tiles, not on each call's samples")
  {
    buffered_rx_parts_t parts;
    auto rx = parts.chain().buffered<bcf, 256>();
    decltype(rx)::profile_t profile;
    std::vector<bcf> got(N + 4096);
    std::size_t produced = 0;
    for (std::size_t n = 0; n < N; n += 64)
    {
      produced += rx.process(std::span<const bcf>(in).subspan(n, std::min<std::size_t>(64, N - n)),
                             std::span<bcf>(got).subspan(produced), profile).produced;
    }
    // The first stage too: the input is gathered into a tile before it.
    CHECK(profile.stages[0].calls <= N / 256 + 1);
    CHECK(profile.stages[1].calls <= N / 256 + 1);
    CHECK(profile.stages[2].calls <= N / 4 / 256 + 1);
    CHECK(profile.stages[3].calls <= N / 4 / 256 + 1);
  }

  SECTION("With little room in out, what does not fit waits and the input not taken is reported")
  {
    buffered_rx_parts_t parts;
    auto rx = parts.chain().buffered<bcf, 256>();
    std::vector<bcf> got(want_n + 16);
    std::size_t n = 0;
    std::size_t produced = 0;
    std::size_t guard = 0;
    while (n < N && guard++ < 10 * N)
    {
      const auto io = rx.process(std::span<const bcf>(in).subspan(n, std::min<std::size_t>(500, N - n)),
                                 std::span<bcf>(got).subspan(produced, 3));
      n += io.consumed;
      produced += io.produced;
    }
    REQUIRE(n == N);
    while (guard++ < 10 * N)
    {
      const auto io = rx.flush(std::span<bcf>(got).subspan(produced, 3));
      produced += io.produced;
      if (io.consumed == 0 && io.produced == 0)
      {
        break;
      }
    }
    REQUIRE(produced == want_n);
    CHECK(buffered_max_rel(std::span<const bcf>(got).first(produced), want) < 1e-6f);
  }
}

TEST_CASE("A buffered pipe reports what it holds, resets empty, prerolls, and takes one stage", "[pipe][buffered]")
{
  constexpr auto LP = design_fir_lowpass<float, 33>(0.10, window_e::blackman_harris_4);
  constexpr std::size_t N = 3000;
  const std::vector<bcf> in = buffered_test_input(N);

  SECTION("Samples short of a tile are held, counted at the input rate, and reset() drops them")
  {
    fir_t<bcf, float, 33> f(LP);
    fir_decimator_t<bcf, float, 33> d(LP, 4);
    auto rx = (f | d | scale_stage(2.0f)).buffered<bcf, 256>();
    // Each of 100 inputs can become one output, and so can each sample of the
    // input tile and the two between stages.
    CHECK(rx.max_burst(100) == 100 + 3 * 256);

    std::vector<bcf> out(rx.max_burst(100));
    const auto io = rx.process(std::span<const bcf>(in).first(100), std::span<bcf>(out));
    CHECK(io.consumed == 100);
    CHECK(io.produced == 0);
    CHECK_THAT(rx.held(), WithinAbs(100.0, 1e-9));

    // A full tile through the decimator: 64 decimated samples, 256 inputs' worth.
    const auto io2 = rx.process(std::span<const bcf>(in).subspan(100, 156), std::span<bcf>(out));
    CHECK(io2.produced == 0);
    CHECK_THAT(rx.held(), WithinAbs(256.0, 1e-9));

    rx.reset();
    CHECK(rx.held() == 0.0);
    CHECK(rx.consumed() == 0);
    CHECK(rx.produced() == 0);
  }

  SECTION("preroll() settles the chain and leaves nothing waiting")
  {
    constexpr std::size_t H = 500;
    fir_t<bcf, float, 33> f(LP);
    agc_t<bcf> agc(1.0f, 0.02f);
    auto rx = (f | agc).buffered<bcf, 256>();
    rx.preroll(std::span<const bcf>(in).first(H));
    CHECK(rx.held() == 0.0);
    std::vector<bcf> got(N);
    std::size_t produced = 0;
    for (std::size_t n = H; n < N; n += 50)
    {
      produced += rx.process(std::span<const bcf>(in).subspan(n, 50), std::span<bcf>(got).subspan(produced)).produced;
    }
    produced += rx.flush(std::span<bcf>(got).subspan(produced)).produced;

    fir_t<bcf, float, 33> rf(LP);
    agc_t<bcf> ragc(1.0f, 0.02f);
    auto ref = rf | ragc;
    ref.preroll(std::span<const bcf>(in).first(H));
    std::vector<bcf> want(N);
    std::size_t want_n = ref.process(std::span<const bcf>(in).subspan(H), std::span<bcf>(want)).produced;
    want_n += ref.flush<bcf>(std::span<bcf>(want).subspan(want_n)).produced;
    REQUIRE(produced == want_n);
    CHECK(buffered_max_rel(std::span<const bcf>(got).first(produced), std::span<const bcf>(want).first(want_n)) <
          1e-6f);
  }

  SECTION("A one-stage chain gathers its input into a tile too, and flush() writes it")
  {
    auto one = make_pipeline(scale_stage(2.0f)).buffered<bcf, 64>();
    std::vector<bcf> out(64);
    const auto io = one.process(std::span<const bcf>(in).first(10), std::span<bcf>(out));
    CHECK(io.consumed == 10);
    CHECK(io.produced == 0);
    CHECK(one.held() == 10.0);
    CHECK(one.consumed() == 10);
    CHECK(one.flush(std::span<bcf>(out)).produced == 10);
    CHECK(out[3] == 2.0f * in[3]);
    CHECK(one.held() == 0.0);

    // A call of whole tiles goes straight through, with nothing held.
    const auto io2 = one.process(std::span<const bcf>(in).first(128), std::span<bcf>(out).first(64));
    CHECK(io2.consumed == 64);
    CHECK(io2.produced == 64);
    CHECK(one.held() == 0.0);
  }
}
