// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <bit>
#include <cmath>
#include <random>
#include <vector>
#include <complex>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/filter.hpp"
#include "sig/modem.hpp"
#include "sig/sync.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

TEST_CASE("Log-domain agc_t normalizes -50 dBFS and +20 dBFS signals with accurate RSSI and zero allocations", "[sync][agc]")
{
  for (const float in_amp : {0.00316228f, 10.0f})
  {
    agc_t<std::complex<float>> agc(/*target=*/1.0f, /*bw=*/0.03f, /*max_gain=*/50000.0f);
    std::complex<float> y{};

    test::alloc_guard_t guard;
    for (int n = 0; n < 800; ++n)
    {
      y = agc.step(std::polar(in_amp, 0.1f * static_cast<float>(n)));
    }
    REQUIRE(guard.allocations() == 0u);
    REQUIRE(agc.locked());
    REQUIRE_THAT(std::abs(y), WithinAbs(1.0f, 0.02f));
    REQUIRE_THAT(agc.rssi_db(), WithinAbs(20.0f * std::log10(in_amp), 0.3f));
  }
}

TEST_CASE("pll_t and costas_loop_t acquire carrier frequency and phase offsets cleanly", "[sync][pll][costas]")
{
  SECTION("pll_t locks onto pilot carrier with +0.012 cycles/sample CFO")
  {
    constexpr std::size_t N = 1500;
    nco_t<float> tx_pilot(0.012f);
    tx_pilot.set_phase(1.8f);
    pll_t<float> pll(/*loop_bw=*/0.03, INV_SQRT2<double>);

    std::complex<float> out{};
    test::alloc_guard_t guard;
    for (std::size_t n = 0; n < N; ++n)
    {
      out = pll.step(tx_pilot.step());
    }
    REQUIRE(guard.allocations() == 0u);
    REQUIRE(pll.locked());
    REQUIRE_THAT(pll.normalized_frequency(), WithinAbs(0.012f, 2e-4f));
    REQUIRE_THAT(out.real(), WithinAbs(1.0f, 1e-2f));
    REQUIRE_THAT(out.imag(), WithinAbs(0.0f, 1e-2f));
  }

  SECTION("costas_loop_t locks onto suppressed-carrier QPSK symbols with CFO")
  {
    constexpr std::size_t N = 2000;
    psk_modem_t<float, 4> qpsk;
    prng_t rng(33);
    nco_t<float> cfo_osc(-0.005f);
    cfo_osc.set_phase(0.45f); // Within (-pi/4, pi/4) so unambiguous quadrant lock occurs without 90-deg slip

    costas_loop_t<float> costas(costas_mode_e::qpsk, /*loop_bw=*/0.025);
    aligned_buffer_t<uint32_t> tx_syms(N);
    aligned_buffer_t<std::complex<float>> rx_syms(N);

    test::alloc_guard_t guard;
    for (std::size_t n = 0; n < N; ++n)
    {
      tx_syms[n] = static_cast<uint32_t>(rng.next_u64() & 3ULL);
      const auto rotated = cfo_osc.mix_up_step(qpsk.modulate_symbol(tx_syms[n]));
      rx_syms[n] = costas.step(rotated);
    }
    REQUIRE(guard.allocations() == 0u);
    REQUIRE(costas.locked());
    REQUIRE_THAT(costas.normalized_frequency(), WithinAbs(-0.005f, 3e-4f));

    // Determine constant pi/2 quadrant ambiguity from symbol 1000 and verify 0 errors across last 800 symbols!
    const auto ref1000 = qpsk.modulate_symbol(tx_syms[1000]);
    const auto ambig = rx_syms[1000] * std::conj(ref1000);
    const auto derot = std::conj(ambig) / std::abs(ambig);

    for (std::size_t n = 1200; n < N; ++n)
    {
      REQUIRE(qpsk.slice_symbol(rx_syms[n] * derot) == tx_syms[n]);
    }
  }
}

TEST_CASE("Gardner and Mueller-Muller timing synchronizers recover RRC pulse-shaped symbols under timing and clock offset", "[sync][timing]")
{
  constexpr std::size_t SPS = 4;
  constexpr std::size_t NUM_SYMS = 1200;
  const auto rrc = design_rrc<float, 49>(static_cast<double>(SPS), 0.35);

  psk_modem_t<float, 4> qpsk;
  prng_t rng(808);
  aligned_buffer_t<uint32_t> sym_words(NUM_SYMS);
  aligned_buffer_t<std::complex<float>> symbols(NUM_SYMS);
  for (std::size_t i = 0; i < NUM_SYMS; ++i)
  {
    sym_words[i] = static_cast<uint32_t>(rng.next_u64() & 3ULL);
    symbols[i] = qpsk.modulate_symbol(sym_words[i]);
  }

  // TX RRC upsample by 4x -> apply +500 ppm sample-clock offset + fractional delay -> RX matched RRC filter!
  fir_interpolator_t<std::complex<float>, float> tx_interp(rrc, SPS, sig::tap_gain_e::as_given);
  // Scale TX by sqrt(SPS) so matched RX RRC yields unit symbol peak amplitude!
  aligned_buffer_t<std::complex<float>> tx_iq(NUM_SYMS * SPS);
  (void)tx_interp.process(symbols.span(), tx_iq.span());
  simd::complex_scale(tx_iq.span(), static_cast<float>(SPS), tx_iq.span());

  arbitrary_resampler_t<std::complex<float>> clock_drift(1.0005, 16, 64, 80.0);
  aligned_buffer_t<std::complex<float>> drifted_iq(NUM_SYMS * SPS + 64);
  const auto dr = clock_drift.process(tx_iq.span(), drifted_iq.span());

  fir_t<std::complex<float>, float, 49> rx_mf(rrc);
  aligned_buffer_t<std::complex<float>> mf_iq(dr.produced);
  (void)rx_mf.process(drifted_iq.span().subspan(0, dr.produced), mf_iq.span());
  // Divide by SPS to normalize unit symbol magnitude after TX*SPS gain:
  simd::complex_scale(mf_iq.span(), 1.0f / static_cast<float>(SPS), mf_iq.span());

  symbol_sync_gardner_t<float> gardner(static_cast<double>(SPS), /*loop_bw=*/0.015);
  aligned_buffer_t<std::complex<float>> synced(NUM_SYMS + 64);

  test::alloc_guard_t guard;
  const auto tc = gardner.process(mf_iq.span(), synced.span());
  REQUIRE(guard.allocations() == 0u);
  REQUIRE(tc.produced > 1000u);

  // Measure post-convergence EVM against nearest QPSK decision points (eye must be wide open!).
  double evm_num = 0.0;
  double evm_den = 0.0;
  for (std::size_t k = 500; k + 20 < tc.produced; ++k)
  {
    const auto s = synced[k];
    const auto ideal = qpsk.modulate_symbol(qpsk.slice_symbol(s));
    evm_num += std::norm(s - ideal);
    evm_den += std::norm(ideal);
  }
  const double evm_rms = std::sqrt(evm_num / evm_den);
  REQUIRE(evm_rms < 0.08);

  SECTION("Mueller-Muller symbol_sync_mm_t also opens the eye cleanly")
  {
    symbol_sync_mm_t<float> mm(static_cast<double>(SPS), 0.012);
    aligned_buffer_t<std::complex<float>> mm_out(NUM_SYMS + 64);
    const auto mc = mm.process(mf_iq.span(), mm_out.span());
    REQUIRE(mc.produced > 1000u);

    double m_num = 0.0;
    double m_den = 0.0;
    for (std::size_t k = 500; k + 20 < mc.produced; ++k)
    {
      const auto s = mm_out[k];
      const auto ideal = qpsk.modulate_symbol(qpsk.slice_symbol(s));
      m_num += std::norm(s - ideal);
      m_den += std::norm(ideal);
    }
    REQUIRE(std::sqrt(m_num / m_den) < 0.10);
  }
}

TEST_CASE("nlms_equalizer_t and blind cma_equalizer_t restore multipath-corrupted QPSK constellations", "[sync][equalizer]")
{
  constexpr std::size_t N = 7000;
  psk_modem_t<float, 4> qpsk;
  prng_t rng(909);
  aligned_buffer_t<uint32_t> tx_words(N);
  aligned_buffer_t<std::complex<float>> tx_syms(N);
  aligned_buffer_t<std::complex<float>> rx_distorted(N);

  for (std::size_t i = 0; i < N; ++i)
  {
    tx_words[i] = static_cast<uint32_t>(rng.next_u64() & 3ULL);
    tx_syms[i] = qpsk.modulate_symbol(tx_words[i]);
  }

  const std::array<std::complex<float>, 3> isi_taps = {{
      {0.85f, 0.10f},
      {0.42f, -0.25f},
      {-0.15f, 0.12f},
  }};
  channel_sim_t<float> chan(111);
  REQUIRE(chan.set_multipath(isi_taps).has_value());
  (void)chan.apply(tx_syms.span(), rx_distorted.span());

  SECTION("Trained + Decision-Directed NLMS equalizer achieves zero steady-state bit errors")
  {
    constexpr std::size_t EQ_TAPS = 11;
    constexpr std::size_t DELAY = EQ_TAPS / 2; // Center-tap reference alignment
    nlms_equalizer_t<float> nlms(EQ_TAPS, /*step_size=*/0.25f);
    REQUIRE(nlms.valid());

    aligned_buffer_t<std::complex<float>> eq_out(N);
    test::alloc_guard_t guard;
    for (std::size_t n = 0; n < N; ++n)
    {
      if (n < 500)
      {
        const auto desired = (n >= DELAY) ? tx_syms[n - DELAY] : std::complex<float>{0.0f, 0.0f};
        eq_out[n] = nlms.step_train(rx_distorted[n], desired);
      }
      else
      {
        eq_out[n] = nlms.step_dd(rx_distorted[n], [&](std::complex<float> y)
                                 {
                                   return qpsk.modulate_symbol(qpsk.slice_symbol(y));
                                 });
      }
    }
    REQUIRE(guard.allocations() == 0u);

    for (std::size_t n = 800; n < N; ++n)
    {
      REQUIRE(qpsk.slice_symbol(eq_out[n]) == tx_words[n - DELAY]);
    }
  }

  SECTION("Blind CMA equalizer + Costas loop restores unit-modulus QPSK without training pilots")
  {
    cma_equalizer_t<float> cma(/*num_taps=*/25, /*step_size=*/0.22f, /*R2=*/1.0f);
    costas_loop_t<float> costas(costas_mode_e::qpsk, 0.02);
    aligned_buffer_t<std::complex<float>> recovered(N);

    test::alloc_guard_t guard;
    for (std::size_t n = 0; n < N; ++n)
    {
      if (n == 4500)
      {
        cma.set_step_size(0.05f);
      }
      recovered[n] = costas.step(cma.step(rx_distorted[n]));
    }
    REQUIRE(guard.allocations() == 0u);

    double evm_num = 0.0;
    for (std::size_t n = 5500; n < N; ++n)
    {
      const auto ideal = qpsk.modulate_symbol(qpsk.slice_symbol(recovered[n]));
      evm_num += std::norm(recovered[n] - ideal);
    }
    REQUIRE(std::sqrt(evm_num / static_cast<double>(N - 5500)) < 0.06);
  }
}

TEST_CASE("Barker, Zadoff-Chu CAZAC, and frame_correlator_t detect bursts and estimate complex channel gain", "[sync][frame_sync]")
{
  SECTION("Barker-13 and Zadoff-Chu-63 autocorrelation properties")
  {
    std::array<float, 13> b13{};
    REQUIRE(fill_barker<float>(b13).has_value());
    for (std::size_t lag = 1; lag < 13; ++lag)
    {
      float corr = 0.0f;
      for (std::size_t i = 0; i + lag < 13; ++i)
      {
        corr += b13[i] * b13[i + lag];
      }
      REQUIRE(std::abs(corr) <= 1.0001f);
    }

    constexpr std::size_t ZC_LEN = 63;
    aligned_buffer_t<std::complex<float>> zc(ZC_LEN);
    REQUIRE(fill_zadoff_chu<float>(25, zc.span()).has_value());
    for (std::size_t lag = 1; lag < ZC_LEN; ++lag)
    {
      std::complex<float> periodic_corr{0.0f, 0.0f};
      for (std::size_t n = 0; n < ZC_LEN; ++n)
      {
        periodic_corr += zc[n] * std::conj(zc[(n + lag) % ZC_LEN]);
      }
      REQUIRE(std::abs(periodic_corr) < 1e-4f);
    }
  }

  SECTION("frame_correlator_t locates scaled/rotated Zadoff-Chu preamble inside noisy burst")
  {
    constexpr std::size_t ZC_LEN = 61; // Prime length -> every root 1..60 is valid
    aligned_buffer_t<std::complex<float>> preamble(ZC_LEN);
    REQUIRE(fill_zadoff_chu<float>(7, preamble.span()).has_value());

    constexpr std::size_t BURST_START = 137;
    constexpr std::size_t TOTAL = 400;
    const auto true_gain = std::polar(0.045f, 1.27f); // -27 dB attenuation + 1.27 rad phase rotation!

    aligned_buffer_t<std::complex<float>> rx(TOTAL);
    prng_t rng(2026);
    for (std::size_t i = 0; i < TOTAL; ++i)
    {
      rx[i] = 0.004f * rng.complex_normal_unit<float>();
    }
    for (std::size_t i = 0; i < ZC_LEN; ++i)
    {
      rx[BURST_START + i] += true_gain * preamble[i];
    }

    frame_correlator_t<float> det(preamble.span(), /*threshold=*/0.75f);
    REQUIRE(det.valid());

    test::alloc_guard_t guard;
    const auto hit = det.find_best(rx.span());
    REQUIRE(guard.allocations() == 0u);
    REQUIRE(hit.detected);
    REQUIRE(hit.end_sample_index == BURST_START + ZC_LEN - 1);
    REQUIRE(hit.score > 0.95f);
    REQUIRE_THAT(hit.channel_gain().real(), WithinAbs(true_gain.real(), 2e-3f));
    REQUIRE_THAT(hit.channel_gain().imag(), WithinAbs(true_gain.imag(), 2e-3f));
  }
}

TEST_CASE("frame_correlator_t::find_best agrees with stepping sample by sample, across blocks", "[sync][frame_sync]")
{
  // find_best correlates long blocks by FFT and keeps a running window energy;
  // it has to report what a step() loop reports and leave the same state.
  constexpr std::size_t ZC_LEN = 63;
  aligned_buffer_t<std::complex<float>> preamble(ZC_LEN);
  REQUIRE(fill_zadoff_chu<float>(1, preamble.span()).has_value());

  constexpr std::size_t TOTAL = 3000;
  aligned_buffer_t<std::complex<float>> rx(TOTAL);
  prng_t rng(77);
  for (std::size_t i = 0; i < TOTAL; ++i)
  {
    rx[i] = 0.05f * rng.complex_normal_unit<float>();
  }
  // Bursts at different levels: one inside the first window after reset, one
  // across a block boundary, one loud enough to dwarf the noise after it.
  const std::array<std::pair<std::size_t, std::complex<float>>, 4> bursts{{
      {10, std::polar(0.3f, 0.4f)},
      {590, std::polar(0.2f, -2.0f)},
      {1500, std::polar(40.0f, 1.0f)},
      {2400, std::polar(0.5f, 2.5f)},
  }};
  for (const auto& [at, g] : bursts)
  {
    for (std::size_t i = 0; i < ZC_LEN; ++i)
    {
      rx[at + i] += g * preamble[i];
    }
  }

  for (const float thr : {0.3f, 0.6f})
  {
    frame_correlator_t<float> by_step(preamble.span(), thr);
    frame_correlator_t<float> by_block(preamble.span(), thr);
    std::size_t pos = 0;
    std::size_t hits = 0;
    for (const std::size_t chunk : {0U, 5U, 600U, 40U, 1U, 900U, 64U, 70U, 1320U})
    {
      const std::size_t len = std::min(chunk, TOTAL - pos);
      frame_detection_t<float> want{};
      for (std::size_t i = 0; i < len; ++i)
      {
        auto cur = by_step.step(rx[pos + i]);
        cur.end_sample_index = i;
        if (cur.detected && (!want.detected || cur.score > want.score))
        {
          want = cur;
        }
      }
      frame_detection_t<float> got{};
      {
        test::alloc_guard_t guard;
        got = by_block.find_best(rx.span().subspan(pos, len));
        REQUIRE(guard.allocations() == 0u);
      }
      INFO("threshold " << thr << " block at " << pos << " of " << len);
      REQUIRE(got.detected == want.detected);
      if (want.detected)
      {
        ++hits;
        REQUIRE(got.end_sample_index == want.end_sample_index);
        REQUIRE_THAT(got.score, WithinAbs(want.score, 2e-4f));
        REQUIRE_THAT(got.gain_real, WithinRel(want.gain_real, 1e-3f));
        REQUIRE_THAT(got.gain_imag, WithinRel(want.gain_imag, 1e-3f));
      }
      pos += len;
    }
    REQUIRE(pos == TOTAL);
    REQUIRE(hits >= 4); // every burst found, including the one split across blocks
    // The same state afterwards: the next sample scores alike.
    const auto a = by_step.step(rx[7]);
    const auto b = by_block.step(rx[7]);
    REQUIRE(a.score == b.score);
  }
}

// The adaptive step reaches a kernel only for complex float; `real_sample_c T`
// also admits double, which takes the scalar form in detail::adaptive_eval.
// Both classes share that helper, so instantiating each at both precisions is
// what keeps the two from drifting apart again.
TEST_CASE("adaptive equalizers instantiate and converge at both precisions", "[sync][equalizer][instantiation]")
{
  static constexpr std::size_t N = 4096;
  static constexpr std::size_t TAPS = 11;

  auto run = [](auto tag)
  {
    using T = decltype(tag);
    using cx = std::complex<T>;
    // A mild two-ray channel the equalizer has to invert.
    std::mt19937 rng(20260210U);
    std::uniform_int_distribution<int> bit(0, 1);
    std::vector<cx> ref(N);
    std::vector<cx> rx(N);
    for (std::size_t i = 0; i < N; ++i)
    {
      ref[i] = cx{bit(rng) != 0 ? T{1} : T{-1}, bit(rng) != 0 ? T{1} : T{-1}};
    }
    for (std::size_t i = 0; i < N; ++i)
    {
      rx[i] = ref[i] + (i > 0 ? T{0.35} * ref[i - 1] : cx{});
    }

    nlms_equalizer_t<T> eq;
    REQUIRE(eq.configure(TAPS, T{0.2}).has_value());
    std::vector<cx> out(N);
    // The reference is aligned to the centre tap, so train against a delayed copy.
    const std::size_t d = TAPS / 2;
    for (std::size_t i = 0; i < N; ++i)
    {
      out[i] = eq.step_train(rx[i], i >= d ? ref[i - d] : cx{});
    }
    // Late symbols should be far closer to the reference than the raw input.
    T err_eq{0};
    T err_raw{0};
    for (std::size_t i = N / 2; i < N; ++i)
    {
      err_eq += std::norm(out[i] - ref[i - d]);
      err_raw += std::norm(rx[i] - ref[i]);
    }
    REQUIRE(err_eq < err_raw / T{4});

    cma_equalizer_t<T> cma;
    REQUIRE(cma.configure(TAPS, T{0.05}).has_value());
    for (std::size_t i = 0; i < N; ++i)
    {
      const auto y = cma.step(rx[i]);
      REQUIRE(std::isfinite(y.real()));
      REQUIRE(std::isfinite(y.imag()));
    }
  };

  SECTION("float takes the fused kernel")
  {
    run(float{});
  }
  SECTION("double takes the scalar path")
  {
    run(double{});
  }
}

// The AGC's gain loop runs far slower than the sample rate, so it does not need
// a log2 and an exp2 per sample. `set_gain_interval(n)` spreads one update over
// n samples; this fixes both the convergence and the blocking behaviour.
TEST_CASE("AGC block gain updates converge and estimate level more accurately", "[sync][agc][block]")
{
  constexpr std::size_t N = 65536;
  constexpr float RMS = 0.05F;
  const float true_db = 20.0F * std::log10(RMS);

  prng_t rng(97);
  std::vector<std::complex<float>> in(N);
  for (std::size_t i = 0; i < N; ++i)
  {
    in[i] = RMS * rng.complex_normal_unit<float>();
  }
  std::vector<std::complex<float>> out(N);

  SECTION("interval 1 matches step() sample for sample")
  {
    agc_t<std::complex<float>> a(1.0F, 0.01F);
    agc_t<std::complex<float>> b(1.0F, 0.01F);
    REQUIRE(a.configure(1.0F, 0.01F, 0.01F).has_value());
    REQUIRE(b.configure(1.0F, 0.01F, 0.01F).has_value());
    b.set_gain_interval(1);
    REQUIRE(b.process(std::span{in}, std::span{out}) == N);
    for (std::size_t i = 0; i < N; ++i)
    {
      REQUIRE(a.step(in[i]) == out[i]);
    }
    REQUIRE(a.gain() == b.gain());
  }

  SECTION("block mode converges to a gain that holds the target")
  {
    for (const std::size_t iv : {4U, 16U, 64U})
    {
      agc_t<std::complex<float>> agc(1.0F, 0.01F);
      REQUIRE(agc.configure(1.0F, 0.01F, 0.01F).has_value());
      agc.set_gain_interval(iv);
      REQUIRE(agc.gain_interval() == iv);
      REQUIRE(agc.process(std::span{in}, std::span{out}) == N);

      // Output RMS should sit at the target of 1.0 once settled.
      double acc = 0.0;
      const std::size_t tail = N / 2;
      for (std::size_t i = tail; i < N; ++i)
      {
        acc += std::norm(out[i]);
      }
      const double rms = std::sqrt(acc / double(N - tail));
      INFO("interval " << iv << " settled output rms " << rms);
      REQUIRE(rms > 0.7);
      REQUIRE(rms < 1.4);
    }
  }

  SECTION("block mode reports input level closer to the truth than per-sample")
  {
    // Averaging in the log domain is a geometric mean, which for a Rayleigh
    // envelope sits about 2.5 dB below the RMS the block mode measures. The
    // per-sample loop is biased low by that amount; the block mode is not.
    agc_t<std::complex<float>> per_sample(1.0F, 0.01F);
    REQUIRE(per_sample.configure(1.0F, 0.01F, 0.01F).has_value());
    REQUIRE(per_sample.process(std::span{in}, std::span{out}) == N);

    agc_t<std::complex<float>> blocked(1.0F, 0.01F);
    REQUIRE(blocked.configure(1.0F, 0.01F, 0.01F).has_value());
    blocked.set_gain_interval(16);
    REQUIRE(blocked.process(std::span{in}, std::span{out}) == N);

    const float err_sample = std::abs(per_sample.rssi_db() - true_db);
    const float err_block = std::abs(blocked.rssi_db() - true_db);
    INFO("true " << true_db << " per-sample " << per_sample.rssi_db() << " blocked " << blocked.rssi_db());
    REQUIRE(err_block < 0.5F);
    REQUIRE(err_sample > 1.5F);
  }

  SECTION("a block interval survives being cut across process() calls")
  {
    agc_t<std::complex<float>> agc(1.0F, 0.01F);
    REQUIRE(agc.configure(1.0F, 0.01F, 0.01F).has_value());
    agc.set_gain_interval(16);
    // Prime chunk sizes, so blocks are repeatedly cut short.
    std::size_t k = 0;
    for (const std::size_t chunk : {17U, 53U, 101U, 7U})
    {
      while (k + chunk <= N)
      {
        const auto wrote = agc.process(std::span{in}.subspan(k, chunk), std::span{out}.subspan(k, chunk));
        REQUIRE(wrote == chunk);
        k += chunk;
      }
    }
    // Still converged, and the gain is finite and positive.
    REQUIRE(agc.gain() > 0.0F);
    REQUIRE(std::isfinite(agc.gain()));
    REQUIRE(std::abs(agc.rssi_db() - true_db) < 1.0F);
  }
}

// With a gain interval above 1 the AGC holds one gain per block of samples.
// A block that straddles two calls has to finish in the second call rather
// than being cut short at the first call's end, or the output depends on how
// the caller happened to split the stream -- which a pipe changes freely.
TEST_CASE("AGC block gain gives the same output for every chunking", "[sync][agc][block][chunking]")
{
  constexpr std::size_t N = 5000;
  std::vector<std::complex<float>> x(N);
  for (std::size_t i = 0; i < N; ++i)
  {
    const float a = i < N / 2 ? 0.05f : 3.0f;
    x[i] = a * std::polar(1.0f, 0.013f * static_cast<float>(i));
  }
  agc_t<std::complex<float>> ref(1.0f, 0.01f);
  ref.set_gain_interval(64);
  std::vector<std::complex<float>> want(N);
  (void)ref.process(x, want);

  for (const std::size_t chunk : {std::size_t{1}, std::size_t{37}, std::size_t{63}, std::size_t{100}, std::size_t{1000}})
  {
    agc_t<std::complex<float>> a(1.0f, 0.01f);
    a.set_gain_interval(64);
    std::vector<std::complex<float>> got(N);
    for (std::size_t k = 0; k < N; k += chunk)
    {
      const std::size_t len = std::min(chunk, N - k);
      (void)a.process(std::span(x).subspan(k, len), std::span(got).subspan(k, len));
    }
    INFO("chunk " << chunk);
    REQUIRE(got == want);
  }
}

// The CMA equalizer runs its float taps two to a vector, in a block. Against
// the update written out tap by tap in double, for tap counts on both sides
// of the in-register limit, odd and even (the odd ones end on a padded lane).
TEST_CASE("CMA equalizer follows the tap-by-tap CMA update", "[sync][equalizer][cma]")
{
  using cx = std::complex<float>;
  using cxd = std::complex<double>;
  for (const std::size_t taps : {1U, 2U, 3U, 5U, 11U, 16U, 17U, 25U, 40U})
  {
    CAPTURE(taps);
    std::mt19937 rng(static_cast<unsigned>(taps));
    std::normal_distribution<float> g(0.0F, 0.7F);
    constexpr std::size_t N = 3000;
    std::vector<cx> in(N);
    for (auto& v : in)
    {
      v = {g(rng), g(rng)};
    }
    const float mu = 0.01F;
    cma_equalizer_t<float> cma(taps, mu, 1.0F);
    std::vector<cx> out(N);
    REQUIRE(cma.process(in, out) == N);

    std::vector<cxd> h(taps), win(taps);
    h[taps / 2] = 1.0;
    double max_err = 0.0;
    for (std::size_t k = 0; k < N; ++k)
    {
      for (std::size_t i = 0; i + 1 < taps; ++i)
      {
        win[i] = win[i + 1];
      }
      win[taps - 1] = cxd(in[k]);
      cxd y{};
      double e = 0.0;
      for (std::size_t i = 0; i < taps; ++i)
      {
        y += win[i] * h[i];
        e += std::norm(win[i]);
      }
      const double dev = std::clamp(1.0 - std::norm(y), -4.0, 4.0);
      const cxd st = (mu * dev / (1e-3 + e)) * y;
      for (std::size_t i = 0; i < taps; ++i)
      {
        h[i] += st * std::conj(win[i]);
      }
      max_err = std::max(max_err, std::abs(cxd(out[k]) - y));
    }
    CHECK(max_err < 1e-4);
    const auto w = cma.weights();
    REQUIRE(w.size() == taps);
    for (std::size_t i = 0; i < taps; ++i)
    {
      CHECK(std::abs(cxd(w[i]) - h[i]) < 1e-4);
    }
  }
}

TEST_CASE("CMA equalizer process() equals step() bit for bit, for every chunking", "[sync][equalizer][cma][chunking]")
{
  using cx = std::complex<float>;
  for (const std::size_t taps : {1U, 4U, 11U, 16U, 25U})
  {
    CAPTURE(taps);
    std::mt19937 rng(9);
    std::normal_distribution<float> g(0.0F, 1.0F);
    constexpr std::size_t N = 1500;
    std::vector<cx> in(N);
    for (auto& v : in)
    {
      v = {g(rng), g(rng)};
    }
    // Specials partway through: the equalizer may go non-finite from here,
    // but step() and process() must do so identically.
    in[700] = {std::numeric_limits<float>::infinity(), 0.0F};
    in[1200] = {std::numeric_limits<float>::quiet_NaN(), 1.0F};

    cma_equalizer_t<float> ref(taps, 0.02F, 1.0F);
    std::vector<cx> expect(N);
    for (std::size_t k = 0; k < N; ++k)
    {
      expect[k] = ref.step(in[k]);
    }
    for (const std::size_t chunk : {1U, 3U, 63U, 64U, 65U, 1000U, 1500U})
    {
      CAPTURE(chunk);
      cma_equalizer_t<float> eq(taps, 0.02F, 1.0F);
      std::vector<cx> out(N);
      for (std::size_t k = 0; k < N; k += chunk)
      {
        const std::size_t c = std::min(chunk, N - k);
        REQUIRE(eq.process(std::span<const cx>(in).subspan(k, c), std::span<cx>(out).subspan(k, c)) == c);
      }
      // Bit for bit, except that a NaN may come out with another sign or
      // payload: which operand's NaN an operation passes on depends on the
      // operand order the compiler picked, which can differ between a
      // vectorized loop and its scalar tail.
      const auto same = [](float x, float y) { return std::bit_cast<std::uint32_t>(x) == std::bit_cast<std::uint32_t>(y) || (std::isnan(x) && std::isnan(y)); };
      std::size_t differ = 0;
      for (std::size_t k = 0; k < N; ++k)
      {
        differ += (same(out[k].real(), expect[k].real()) && same(out[k].imag(), expect[k].imag())) ? 0U : 1U;
      }
      CHECK(differ == 0);
      const auto a = eq.weights();
      const auto b = ref.weights();
      std::size_t wdiffer = 0;
      for (std::size_t i = 0; i < taps; ++i)
      {
        wdiffer += (same(a[i].real(), b[i].real()) && same(a[i].imag(), b[i].imag())) ? 0U : 1U;
      }
      CHECK(wdiffer == 0);
    }
  }
}

TEST_CASE("Per-sample AGC process() equals step() bit for bit, for every chunking and input", "[sync][agc][chunking]")
{
  constexpr std::size_t N = 3000;
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::mt19937 rng(7);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<std::complex<float>> x(N);
  for (std::size_t i = 0; i < N; ++i)
  {
    // Level steps from -100 dB to +40 dB, silence, and a few special values.
    const float a = i < 600 ? 1e-5f : i < 1200 ? 100.0f : i < 1300 ? 0.0f : i < 2000 ? 0.3f : 1e-12f;
    x[i] = a * std::complex<float>(g(rng), g(rng));
  }
  for (const std::size_t i : {std::size_t{5}, std::size_t{701}, std::size_t{1500}, std::size_t{2500}})
  {
    x[i] = {nan, 0.0f};
    x[i + 1] = {0.0f, inf};
    x[i + 2] = {-0.0f, -0.0f};
    x[i + 3] = {3e38f, 3e38f};
    x[i + 4] = {1e-40f, 0.0f};
  }

  for (const float max_gain : {10000.0f, 1e30f})
  {
    agc_t<std::complex<float>> ref(1.0f, 0.02f, max_gain);
    std::vector<std::complex<float>> want(N);
    std::vector<float> want_gain(N);
    for (std::size_t i = 0; i < N; ++i)
    {
      want[i] = ref.step(x[i]);
      want_gain[i] = ref.gain();
    }
    for (const std::size_t chunk : {std::size_t{1}, std::size_t{3}, std::size_t{4}, std::size_t{63}, std::size_t{64}, std::size_t{65}, std::size_t{1000}, N})
    {
      agc_t<std::complex<float>> a(1.0f, 0.02f, max_gain);
      std::vector<std::complex<float>> got(N);
      std::size_t gain_mismatch = 0;
      for (std::size_t k = 0; k < N; k += chunk)
      {
        const std::size_t len = std::min(chunk, N - k);
        REQUIRE(a.process(std::span(x).subspan(k, len), std::span(got).subspan(k, len)) == len);
        gain_mismatch += std::bit_cast<uint32_t>(a.gain()) == std::bit_cast<uint32_t>(want_gain[k + len - 1]) ? 0U : 1U;
      }
      std::size_t bad = 0;
      for (std::size_t i = 0; i < N; ++i)
      {
        const auto bits = [](std::complex<float> v) { return std::pair{std::bit_cast<uint32_t>(v.real()), std::bit_cast<uint32_t>(v.imag())}; };
        bad += bits(got[i]) == bits(want[i]) ? 0U : 1U;
      }
      INFO("max gain " << max_gain << ", chunk " << chunk);
      REQUIRE(bad == 0U);
      REQUIRE(gain_mismatch == 0U);
      REQUIRE(a.rssi_db() == ref.rssi_db());
    }
  }
}

// Every configure() in the library rejects what it cannot honour with a
// result_t error and leaves the block invalid, rather than clamping to
// something the caller did not ask for. An invalid stream block processes
// nothing.
TEST_CASE("Loops reject settings they cannot honour instead of clamping them", "[sync][config]")
{
  std::vector<std::complex<float>> x(16, {1.0f, 0.0f});
  std::vector<std::complex<float>> y(16);

  pll_t<float> pll;
  REQUIRE(pll.valid());
  REQUIRE_FALSE(pll.configure(0.0).has_value());
  REQUIRE_FALSE(pll.valid());
  REQUIRE(pll.process(x, y) == 0u);
  REQUIRE_FALSE(pll.configure(0.3).has_value());
  REQUIRE_FALSE(pll.configure(0.02, 0.0).has_value());
  REQUIRE(pll.configure(0.25).has_value());
  REQUIRE(pll.process(x, y) == 16u);
  REQUIRE_FALSE(pll.set_frequency_limit(0.6f).has_value());
  REQUIRE_FALSE(pll.set_frequency_limit(0.0f).has_value());
  REQUIRE(pll.set_frequency_limit(0.01f).has_value());
  REQUIRE_THAT(pll.frequency_limit(), WithinAbs(0.01f, 1e-7f));
  pll.set_normalized_frequency(0.2f);
  REQUIRE_THAT(pll.normalized_frequency(), WithinAbs(0.01f, 1e-7f));

  costas_loop_t<float> costas;
  REQUIRE(costas.valid());
  REQUIRE_THAT(costas.frequency_limit(), WithinAbs(INV_TWO_PI<float>, 1e-7f));
  REQUIRE_FALSE(costas.configure(costas_mode_e::bpsk, -0.01).has_value());
  REQUIRE(costas.process(x, y) == 0u);

  agc_t<std::complex<float>> agc;
  REQUIRE(agc.valid());
  REQUIRE_FALSE(agc.configure(0.0f, 0.01f, 0.01f).has_value());
  REQUIRE(agc.process(x, y) == 0u);
  REQUIRE_FALSE(agc.configure(1.0f, 0.6f, 0.01f).has_value());
  REQUIRE_FALSE(agc.configure(1.0f, 0.01f, 0.0f).has_value());
  REQUIRE_FALSE(agc.configure(1.0f, 0.01f, 0.01f, 0.5f).has_value());
  REQUIRE(agc.configure(1.0f, 0.01f, 0.01f).has_value());

  symbol_sync_gardner_t<float> gardner;
  REQUIRE(gardner.valid());
  REQUIRE_FALSE(gardner.configure(1.9).has_value());
  REQUIRE(gardner.process(x, y).produced == 0u);
  REQUIRE_FALSE(gardner.configure(4.0, 0.01, INV_SQRT2<double>, 0.3).has_value());
  symbol_sync_mm_t<float> mm;
  REQUIRE(mm.valid());
  REQUIRE_FALSE(mm.configure(1.4).has_value());
  REQUIRE(mm.configure(1.5).has_value());
}
