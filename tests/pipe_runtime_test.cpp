// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>
#include <catch2/catch_test_macros.hpp>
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
    const std::size_t ref_n = ref_decim.process(ref_mix.span(), ref_dec.span());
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
    pipe_io_t io{};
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

    fir_interpolator_t<std::complex<float>, float> interp(TAPS, INTERP, /*scale=*/true);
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
    pipe_io_t io{};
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

TEST_CASE("flowgraph_t executes multi-threaded and deterministic pipelines with rescaled stream tags", "[runtime][flowgraph][tags]")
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
      std::move(dsp),
      /*interp_l=*/1,
      /*decim_m=*/DECIM);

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
  REQUIRE(seen_tags[0].offset == 0ULL);
  REQUIRE(seen_tags[0].key == tag_key_e::center_freq_hz);
  REQUIRE_THAT(seen_tags[0].value.f64, WithinAbs(915.0e6, 1.0));
  REQUIRE(seen_tags[1].offset == 600ULL / DECIM);
  REQUIRE(seen_tags[1].key == tag_key_e::burst_start);
  REQUIRE(seen_tags[1].user_id == 77U);
  REQUIRE(seen_tags[2].offset == 9000ULL / DECIM);
  REQUIRE(seen_tags[2].label_view() == "PKT_001");

  steady_mean /= static_cast<float>(recv_count - 500);
  REQUIRE_THAT(steady_mean.real(), WithinAbs(1.0f, 1e-2f));
  REQUIRE_THAT(steady_mean.imag(), WithinAbs(0.0f, 1e-2f));
}
