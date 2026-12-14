// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <cmath>
#include <complex>
#include <algorithm>
#include <random>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/filter.hpp"
#include "sig/spectral.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;

TEST_CASE("fir_decimator_t and fir_interpolator_t preserve in-band tones and suppress aliases across uneven chunks", "[filter][multirate]")
{
  constexpr std::size_t FACTOR = 4;
  constexpr std::size_t N = 2000;
  const auto taps = design_fir_lowpass<float, 65>(0.10, window_e::blackman_harris_4);

  // In-band tone at f = 0.03 + out-of-band interference at f = 0.23 (which would alias to -0.02 without filtering).
  aligned_buffer_t<std::complex<float>> in(N);
  for (std::size_t n = 0; n < N; ++n)
  {
    const float t = static_cast<float>(n);
    in[n] = std::polar(1.0f, TWO_PI<float> * 0.03f * t) + std::polar(1.0f, TWO_PI<float> * 0.23f * t);
  }

  fir_decimator_t<std::complex<float>, float, 65> decim(taps, FACTOR);
  aligned_buffer_t<std::complex<float>> dec_out(N / FACTOR);

  test::alloc_guard_t guard;
  // Feed uneven prime chunks (17, 53, remainder) to verify phase continuity.
  std::size_t written = 0;
  written += decim.process(in.span().subspan(0, 17), dec_out.span().subspan(written)).produced;
  written += decim.process(in.span().subspan(17, 53), dec_out.span().subspan(written)).produced;
  written += decim.process(in.span().subspan(70), dec_out.span().subspan(written)).produced;
  REQUIRE(written == N / FACTOR);
  REQUIRE(guard.allocations() == 0u);

  // After 30-sample filter transient, output must be a pure f = 0.03 * 4 = 0.12 cycles/sample unit-amplitude phasor.
  for (std::size_t m = 30; m < written; ++m)
  {
    REQUIRE_THAT(std::abs(dec_out[m]), WithinAbs(1.0f, 3e-3f));
    const auto phase_step = dec_out[m] * std::conj(dec_out[m - 1]);
    const float f_est = std::atan2(phase_step.imag(), phase_step.real()) * INV_TWO_PI<float>;
    REQUIRE_THAT(f_est, WithinAbs(0.12f, 1e-3f));
  }

  SECTION("fir_interpolator_t upsamples by 4x without imaging")
  {
    constexpr std::size_t BASE_N = 300;
    aligned_buffer_t<std::complex<float>> base_in(BASE_N);
    aligned_buffer_t<std::complex<float>> up_out(BASE_N * FACTOR);
    for (std::size_t n = 0; n < BASE_N; ++n)
    {
      base_in[n] = std::polar(1.0f, TWO_PI<float> * 0.08f * static_cast<float>(n));
    }

    fir_interpolator_t<std::complex<float>, float> interp(taps, FACTOR, sig::tap_gain_e::unity);
    REQUIRE(interp.valid());

    test::alloc_guard_t ig;
    const std::size_t up_written = interp.process(base_in.span(), up_out.span()).produced;
    REQUIRE(up_written == BASE_N * FACTOR);
    REQUIRE(ig.allocations() == 0u);

    for (std::size_t k = 100; k < up_written; ++k)
    {
      REQUIRE_THAT(std::abs(up_out[k]), WithinAbs(1.0f, 5e-3f));
      const auto step = up_out[k] * std::conj(up_out[k - 1]);
      const float f_est = std::atan2(step.imag(), step.real()) * INV_TWO_PI<float>;
      REQUIRE_THAT(f_est, WithinAbs(0.02f, 1e-3f));
    }
  }
}

TEST_CASE("polyphase_resampler_t and arbitrary_resampler_t convert sample rates cleanly with zero allocations", "[filter][resampler]")
{
  SECTION("Exact rational L/M = 3/2 and 5/12 polyphase resampling")
  {
    constexpr std::size_t IN_LEN = 2400;
    aligned_buffer_t<std::complex<float>> in(IN_LEN);
    for (std::size_t n = 0; n < IN_LEN; ++n)
    {
      in[n] = std::polar(1.0f, TWO_PI<float> * 0.05f * static_cast<float>(n));
    }

    polyphase_resampler_t<std::complex<float>> res_3_2(3, 2, /*taps_per_arm=*/20, /*atten_db=*/85.0);
    REQUIRE(res_3_2.valid());
    aligned_buffer_t<std::complex<float>> out_up(4000);

    test::alloc_guard_t guard;
    const auto r1 = res_3_2.process(in.span(), out_up.span());
    REQUIRE(guard.allocations() == 0u);
    REQUIRE(r1.consumed == IN_LEN);
    REQUIRE(r1.produced == (IN_LEN * 3) / 2);

    // Input normalized frequency 0.05 -> output normalized frequency 0.05 * (2 / 3) = 1 / 30.
    for (std::size_t k = 120; k + 10 < r1.produced; ++k)
    {
      REQUIRE_THAT(std::abs(out_up[k]), WithinAbs(1.0f, 3e-3f));
      const auto step = out_up[k] * std::conj(out_up[k - 1]);
      const float f_est = std::atan2(step.imag(), step.real()) * INV_TWO_PI<float>;
      REQUIRE_THAT(f_est, WithinAbs(1.0f / 30.0f, 5e-4f));
    }
  }

  SECTION("Irrational rate r = 1 / sqrt(2) arbitrary_resampler_t")
  {
    const double rate = INV_SQRT2<double>;
    constexpr std::size_t IN_LEN = 3000;
    aligned_buffer_t<std::complex<float>> in(IN_LEN);
    for (std::size_t n = 0; n < IN_LEN; ++n)
    {
      in[n] = std::polar(1.0f, TWO_PI<float> * 0.04f * static_cast<float>(n));
    }

    arbitrary_resampler_t<std::complex<float>> arb(rate, /*taps_per_arm=*/16, /*num_arms=*/64, 80.0);
    REQUIRE(arb.valid());
    aligned_buffer_t<std::complex<float>> out(3000);

    test::alloc_guard_t guard;
    const auto r = arb.process(in.span(), out.span());
    REQUIRE(guard.allocations() == 0u);
    REQUIRE(r.consumed == IN_LEN);
    REQUIRE(std::abs(static_cast<double>(r.produced) - static_cast<double>(IN_LEN) * rate) < 3.0);

    const float expected_f = static_cast<float>(0.04 / rate);
    for (std::size_t k = 80; k + 10 < r.produced; ++k)
    {
      REQUIRE_THAT(std::abs(out[k]), WithinAbs(1.0f, 4e-3f));
      const auto step = out[k] * std::conj(out[k - 1]);
      const float f_est = std::atan2(step.imag(), step.real()) * INV_TWO_PI<float>;
      REQUIRE_THAT(f_est, WithinAbs(expected_f, 1e-3f));
    }
  }

  SECTION("farrow_cubic_t interpolates arbitrary degree-3 polynomials exactly")
  {
    auto poly = [](double t) -> double
    {
      return -0.25 * t * t * t + 1.1 * t * t - 0.7 * t + 2.3;
    };
    farrow_cubic_t<double> farrow;
    farrow.push(poly(-1.0));
    farrow.push(poly(0.0));
    farrow.push(poly(1.0));
    farrow.push(poly(2.0));

    for (double mu = 0.0; mu <= 1.0; mu += 0.125)
    {
      REQUIRE_THAT(farrow.interpolate(mu), WithinAbs(poly(mu), 1e-13));
    }
  }
}

TEST_CASE("cic_decimator_t and cic_interpolator_t preserve DC and place deep nulls at folding multiples", "[filter][cic]")
{
  constexpr std::size_t R = 16;
  constexpr std::size_t N = 4096;

  // DC offset (0.6) + tone right at the first CIC folding null f = 1 / R = 0.0625!
  aligned_buffer_t<std::complex<float>> in(N);
  for (std::size_t n = 0; n < N; ++n)
  {
    const float null_tone = 0.3f * std::cos(TWO_PI<float> * static_cast<float>(n) / static_cast<float>(R));
    in[n] = {0.6f + null_tone, -0.4f};
  }

  cic_decimator_t<std::complex<float>, 3> cic_dec(R);
  aligned_buffer_t<std::complex<float>> dec_out(N / R);

  test::alloc_guard_t guard;
  const std::size_t n_dec = cic_dec.process(in.span(), dec_out.span()).produced;
  REQUIRE(n_dec == N / R);
  REQUIRE(guard.allocations() == 0u);

  // After 5 decimated samples of transient, the f = 1/R folding tone is nulled completely!
  for (std::size_t k = 8; k < n_dec; ++k)
  {
    REQUIRE_THAT(dec_out[k].real(), WithinAbs(0.6f, 1e-5f));
    REQUIRE_THAT(dec_out[k].imag(), WithinAbs(-0.4f, 1e-5f));
  }

  cic_interpolator_t<float, 3> cic_int(8);
  aligned_buffer_t<float> dc_in(64, 0.75f);
  aligned_buffer_t<float> up_out(64 * 8);
  REQUIRE(cic_int.process(dc_in.span(), up_out.span()).produced == 64 * 8);
  REQUIRE_THAT(up_out[64 * 8 - 1], WithinAbs(0.75f, 1e-5f));
}

TEST_CASE("pfb_channelizer_t and pfb_synthesizer_t demultiplex and multiplex multi-channel IQ cleanly", "[filter][pfb]")
{
  constexpr std::size_t M = 8;
  constexpr std::size_t BLOCKS = 200;
  constexpr std::size_t TOTAL = M * BLOCKS;

  // Inject two simultaneous carriers:
  // - Channel 2 (+2/8 cycles/sample) modulated with a slow +0.02 baseband tone, amplitude 1.0
  // - Channel 5 (-3/8 cycles/sample) unmodulated DC carrier, amplitude 0.6
  aligned_buffer_t<std::complex<float>> wideband(TOTAL);
  for (std::size_t n = 0; n < TOTAL; ++n)
  {
    const float t = static_cast<float>(n);
    const auto ch2_bb = std::polar(1.0f, TWO_PI<float> * (0.02f / static_cast<float>(M)) * t);
    const auto ch2_rf = ch2_bb * std::polar(1.0f, TWO_PI<float> * (2.0f / static_cast<float>(M)) * t);
    const auto ch5_rf = std::polar(0.6f, TWO_PI<float> * (5.0f / static_cast<float>(M)) * t);
    wideband[n] = ch2_rf + ch5_rf;
  }

  pfb_channelizer_t<float> chan(M, /*taps_per_channel=*/16, /*atten_db=*/85.0);
  REQUIRE(chan.valid());
  aligned_buffer_t<std::complex<float>> ch_frames(TOTAL);

  test::alloc_guard_t guard;
  const io_count_t io = chan.process(wideband.span(), ch_frames.span());
  REQUIRE(io.consumed == BLOCKS * M);
  REQUIRE(io.produced == BLOCKS * M);
  REQUIRE(guard.allocations() == 0u);

  // Measure steady-state channel powers after 25 blocks of filter transient.
  std::array<double, M> ch_power{};
  constexpr std::size_t START_B = 30;
  const double count = static_cast<double>(BLOCKS - START_B);
  for (std::size_t b = START_B; b < BLOCKS; ++b)
  {
    for (std::size_t k = 0; k < M; ++k)
    {
      ch_power[k] += std::norm(ch_frames[b * M + k]) / count;
    }
    // Verify channel 2 baseband rotation is +0.02 cycles per channel sample.
    if (b > START_B)
    {
      const auto step = ch_frames[b * M + 2] * std::conj(ch_frames[(b - 1) * M + 2]);
      const float f_bb = std::atan2(step.imag(), step.real()) * INV_TWO_PI<float>;
      REQUIRE_THAT(f_bb, WithinAbs(0.02f, 1e-3f));
    }
  }

  REQUIRE_THAT(ch_power[2], WithinAbs(1.0, 0.02));
  REQUIRE_THAT(ch_power[5], WithinAbs(0.36, 0.01));
  for (std::size_t k = 0; k < M; ++k)
  {
    if (k != 2 && k != 5)
    {
      // Inactive channels must sit > 75 dB below active channels (< 3e-8 linear power).
      REQUIRE(ch_power[k] < 1e-7);
    }
  }

  SECTION("pfb_synthesizer_t places channel input onto exact RF carrier bin")
  {
    pfb_synthesizer_t<float> synth(M, 16, 85.0);
    REQUIRE(synth.valid());

    aligned_buffer_t<std::complex<float>> mux_in(M, {0.0f, 0.0f});
    mux_in[3] = {1.0f, 0.0f}; // Activate channel 3 -> carrier at +3 / 8 cycles/sample
    aligned_buffer_t<std::complex<float>> synth_wb(TOTAL);

    test::alloc_guard_t sg;
    for (std::size_t b = 0; b < BLOCKS; ++b)
    {
      REQUIRE(synth.mux_block(mux_in.span(), synth_wb.span().subspan(b * M, M)).has_value());
    }
    REQUIRE(sg.allocations() == 0u);

    // process() over the same frames, with a trailing partial frame left over,
    // gives the same wideband samples and leaves the partial frame unconsumed.
    pfb_synthesizer_t<float> synth2(M, 16, 85.0);
    aligned_buffer_t<std::complex<float>> frames(BLOCKS * M + 3);
    for (std::size_t b = 0; b < BLOCKS; ++b)
    {
      std::copy(mux_in.data(), mux_in.data() + M, frames.data() + b * M);
    }
    aligned_buffer_t<std::complex<float>> wb2(TOTAL + M);
    const io_count_t sio = synth2.process(frames.span(), wb2.span());
    REQUIRE(sio.consumed == BLOCKS * M);
    REQUIRE(sio.produced == BLOCKS * M);
    for (std::size_t n = 0; n < TOTAL; ++n)
    {
      REQUIRE(wb2[n] == synth_wb[n]);
    }

    // Verify synthesized wideband carrier frequency is +3/8 = +0.375 cycles/sample.
    for (std::size_t n = 400; n < TOTAL; ++n)
    {
      REQUIRE_THAT(std::abs(synth_wb[n]), WithinAbs(1.0f, 0.02f));
      const auto step = synth_wb[n] * std::conj(synth_wb[n - 1]);
      const float f_rf = std::atan2(step.imag(), step.real()) * INV_TWO_PI<float>;
      REQUIRE_THAT(f_rf, WithinAbs(3.0f / static_cast<float>(M), 2e-3f));
    }
  }
}

// Real and complex float run the block kernels; double precision runs the
// per-sample path. That path used to stop once `taps` inputs of a call were
// consumed -- the point where the block kernel takes over -- so double (and,
// before it had a kernel, real float) resamplers produced a handful of outputs
// per call and reported the rest unconsumed. Each type is run over one whole
// buffer and held to the complex-float result on the same real-valued input,
// which also checks the real-float kernel against the complex one.
TEST_CASE("Resamplers run whole buffers for every sample type, not only complex float", "[filter][resampler]")
{
  constexpr std::size_t N = 6000;
  std::vector<float> x(N);
  for (std::size_t i = 0; i < N; ++i)
  {
    const auto t = static_cast<double>(i);
    x[i] = static_cast<float>(std::sin(0.05 * t) + 0.3 * std::cos(0.31 * t));
  }

  const auto check = [&](auto make, const char* name)
  {
    // Reference: the complex-float block path, on x + 0j.
    auto ref = make(std::complex<float>{});
    std::vector<std::complex<float>> xc(x.begin(), x.end());
    std::vector<std::complex<float>> yc(2 * N);
    const auto rio = ref.process(std::span<const std::complex<float>>(xc), std::span<std::complex<float>>(yc));
    REQUIRE(rio.consumed == N);

    const auto run = [&](auto sample)
    {
      using T = decltype(sample);
      auto r = make(T{});
      std::vector<T> xt(N);
      for (std::size_t i = 0; i < N; ++i)
      {
        xt[i] = static_cast<T>(x[i]);
      }
      std::vector<T> y(2 * N);
      const auto io = r.process(std::span<const T>(xt), std::span<T>(y));
      INFO(name << " consumed " << io.consumed << " produced " << io.produced << " vs " << rio.produced);
      REQUIRE(io.consumed == N);
      REQUIRE(io.produced == rio.produced);
      for (std::size_t i = 0; i < io.produced; ++i)
      {
        if constexpr (std::is_same_v<T, std::complex<double>>)
        {
          REQUIRE_THAT(y[i].real(), WithinAbs(yc[i].real(), 1e-5));
        }
        else
        {
          REQUIRE_THAT(static_cast<double>(y[i]), WithinAbs(yc[i].real(), 1e-5));
        }
      }
    };
    run(float{});
    run(double{});
    run(std::complex<double>{});
  };

  check([](auto s) { return polyphase_resampler_t<decltype(s)>(3, 2, 16, 60.0); }, "polyphase 3/2");
  check([](auto s) { return polyphase_resampler_t<decltype(s)>(1, 5, 16, 60.0); }, "polyphase 1/5");
  check([](auto s) { return arbitrary_resampler_t<decltype(s)>(0.7183, 16, 64, 60.0); }, "arbitrary 0.7183");
  check([](auto s) { return arbitrary_resampler_t<decltype(s)>(1.37, 16, 64, 60.0); }, "arbitrary 1.37");
}

// The rational resampler takes whole periods of its output schedule as blocks
// and the rest one output at a time, so where a call stops -- out of input or
// out of output room, mid-period or on a period boundary -- is bookkeeping it
// must get right. Any chunking, down to one sample in and one out, has to give
// the outputs of one call over the whole buffer: the same number, and the same
// values to float rounding. Not the same bits: outputs whose window reaches
// back into the previous call take the scalar dot product, the rest the SIMD
// kernel, and the two round differently. Includes periods longer than a block
// (441, 300) and a period of one (1/5, 1/1).
TEST_CASE("Rational resampling gives the same outputs for every chunking of input and output", "[filter][resampler]")
{
  constexpr std::size_t N = 6000;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  std::vector<std::complex<float>> xc(N);
  std::vector<float> xr(N);
  for (std::size_t i = 0; i < N; ++i)
  {
    xc[i] = {u(rng), u(rng)};
    xr[i] = u(rng);
  }

  const auto check = [&](const auto& x, std::size_t l, std::size_t m, std::size_t taps)
  {
    using T = typename std::remove_cvref_t<decltype(x)>::value_type;
    polyphase_resampler_t<T> whole(l, m, taps, 60.0);
    std::vector<T> ref(N * l / m + 16);
    const auto io = whole.process(std::span<const T>(x), std::span<T>(ref));
    REQUIRE(io.consumed == N);
    for (const std::size_t max_in : {std::size_t{1}, std::size_t{7}, std::size_t{4000}})
    {
      for (const std::size_t max_out : {std::size_t{1}, std::size_t{5}, std::size_t{3000}})
      {
        INFO(l << "/" << m << " taps " << taps << " in chunks to " << max_in << ", out room to " << max_out);
        polyphase_resampler_t<T> r(l, m, taps, 60.0);
        std::vector<T> got;
        std::vector<T> buf(max_out);
        std::size_t ip = 0;
        while (ip < N)
        {
          const std::size_t ci = std::min<std::size_t>(N - ip, 1 + rng() % max_in);
          const std::size_t room = 1 + rng() % max_out;
          const auto step = r.process(std::span<const T>(x.data() + ip, ci), std::span<T>(buf.data(), room));
          if (step.consumed == 0 && step.produced == 0)
          {
            break;
          }
          got.insert(got.end(), buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(step.produced));
          ip += step.consumed;
        }
        // Outputs still owed for the samples already taken.
        for (auto step = r.process({}, std::span<T>(buf)); step.produced > 0; step = r.process({}, std::span<T>(buf)))
        {
          got.insert(got.end(), buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(step.produced));
        }
        REQUIRE(got.size() == io.produced);
        double worst = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i)
        {
          worst = std::max(worst, static_cast<double>(std::abs(got[i] - ref[i])));
        }
        REQUIRE(worst < 1e-5);
      }
    }
  };

  const std::size_t ratios[][2] = {{3, 2}, {2, 3}, {160, 147}, {1, 5}, {5, 1}, {1, 1}, {441, 160}, {300, 1}, {256, 255}};
  for (const auto& q : ratios)
  {
    for (const std::size_t taps : {std::size_t{3}, std::size_t{16}, std::size_t{33}})
    {
      check(xc, q[0], q[1], taps);
      check(xr, q[0], q[1], taps);
    }
  }
}
