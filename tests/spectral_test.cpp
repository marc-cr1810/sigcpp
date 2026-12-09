// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <cmath>
#include <complex>
#include <random>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/spectral.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;

TEST_CASE("hilbert_t recovers quadrature sin component, envelope, and instantaneous frequency", "[spectral][hilbert]")
{
  constexpr std::size_t N = 512;
  constexpr float FS = 5120.0f;
  constexpr float F0 = 320.0f; // Exact integer cycle count (32 cycles) over N = 512
  constexpr float AMP = 1.75f;

  aligned_buffer_t<float> real_in(N);
  aligned_buffer_t<std::complex<float>> analytic(N);
  aligned_buffer_t<float> env(N);
  aligned_buffer_t<float> inst_f(N - 1);

  for (std::size_t n = 0; n < N; ++n)
  {
    const float phase = TWO_PI<float> * F0 * static_cast<float>(n) / FS + 0.3f;
    real_in[n] = AMP * std::cos(phase);
  }

  hilbert_t<float> hilb(N);
  REQUIRE(hilb.valid());

  test::alloc_guard_t guard;
  REQUIRE(hilb.process(real_in.span(), analytic.span()).has_value());
  (void)instantaneous_envelope<float>(analytic.span(), env.span());
  (void)instantaneous_frequency<float>(analytic.span(), FS, inst_f.span());
  REQUIRE(guard.allocations() == 0u);

  for (std::size_t n = 0; n < N; ++n)
  {
    const float phase = TWO_PI<float> * F0 * static_cast<float>(n) / FS + 0.3f;
    REQUIRE_THAT(analytic[n].real(), WithinAbs(AMP * std::cos(phase), 1e-4f));
    REQUIRE_THAT(analytic[n].imag(), WithinAbs(AMP * std::sin(phase), 1e-4f));
    REQUIRE_THAT(env[n], WithinAbs(AMP, 1e-4f));
  }
  for (std::size_t n = 0; n < N - 1; ++n)
  {
    REQUIRE_THAT(inst_f[n], WithinAbs(F0, 1e-2f));
  }
}

TEST_CASE("goertzel_t matches exact DFT at integer and non-integer frequencies", "[spectral][goertzel]")
{
  // DTMF 697 Hz over N = 205 samples at fs = 8000 Hz (fractional bin k = 17.860625).
  constexpr std::size_t N = 205;
  constexpr double FS = 8000.0;
  constexpr double F_TARGET = 697.0;

  aligned_buffer_t<float> dtmf(N);
  for (std::size_t n = 0; n < N; ++n)
  {
    const double t = static_cast<double>(n) / FS;
    dtmf[n] = static_cast<float>(std::cos(TWO_PI<double> * 697.0 * t) + 0.8 * std::cos(TWO_PI<double> * 1209.0 * t));
  }

  // Exact direct DFT sum at F_TARGET and off-tone 770 Hz.
  auto exact_bin = [&](double freq_hz) -> std::complex<double>
  {
    std::complex<double> sum{0.0, 0.0};
    const double w = -TWO_PI<double> * freq_hz / FS;
    for (std::size_t n = 0; n < N; ++n)
    {
      sum += static_cast<double>(dtmf[n]) * std::complex<double>{std::cos(w * static_cast<double>(n)), std::sin(w * static_cast<double>(n))};
    }
    return sum;
  };

  goertzel_t<float> g_hit(static_cast<float>(F_TARGET), static_cast<float>(FS));
  goertzel_t<float> g_miss(770.0f, static_cast<float>(FS));

  test::alloc_guard_t guard;
  const auto bin_hit = g_hit.evaluate<float>(dtmf.span());
  const auto bin_miss = g_miss.evaluate<float>(dtmf.span());
  REQUIRE(guard.allocations() == 0u);

  const auto ref_hit = exact_bin(F_TARGET);
  REQUIRE_THAT(bin_hit.real(), WithinAbs(static_cast<float>(ref_hit.real()), 1e-3f));
  REQUIRE_THAT(bin_hit.imag(), WithinAbs(static_cast<float>(ref_hit.imag()), 1e-3f));
  REQUIRE(std::norm(bin_hit) > 50.0f * std::norm(bin_miss));
}

TEST_CASE("stft_t and istft_t achieve exact weighted overlap-add reconstruction for real and complex signals", "[spectral][stft]")
{
  stft_options_t opts{};
  opts.win_len = 256;
  opts.hop_len = 64;
  opts.n_fft = 512; // 2x zero-padded oversampled STFT
  opts.window = window_e::hann;
  opts.symmetry = window_symmetry_e::periodic;

  SECTION("Real STFT -> ISTFT round-trip")
  {
    stft_t<float> stft(opts);
    istft_t<float> istft(opts);
    REQUIRE(stft.valid());
    REQUIRE(istft.valid());

    constexpr std::size_t FRAMES = 18;
    const std::size_t sig_len = istft.output_length(FRAMES);
    aligned_buffer_t<float> x(sig_len);
    aligned_buffer_t<std::complex<float>> spec(FRAMES * stft.num_bins());
    aligned_buffer_t<float> x_hat(sig_len);
    aligned_buffer_t<float> norm_scratch(sig_len);

    std::mt19937 rng(314);
    std::uniform_real_distribution<float> noise(-0.2f, 0.2f);
    for (std::size_t n = 0; n < sig_len; ++n)
    {
      x[n] = 0.7f * std::sin(0.11f * static_cast<float>(n)) + noise(rng);
    }

    test::alloc_guard_t guard;
    const auto nf = stft.analyze(x.span(), spec.span());
    REQUIRE(nf.has_value());
    REQUIRE(*nf == FRAMES);
    const auto out_n = istft.synthesize(spec.span(), FRAMES, x_hat.span(), norm_scratch.span());
    REQUIRE(out_n.has_value());
    REQUIRE(*out_n == sig_len);
    REQUIRE(guard.allocations() == 0u);

    // Interior steady-state region (and even edges where w^2 > 0) reconstructs cleanly.
    for (std::size_t n = opts.hop_len; n + opts.hop_len < sig_len; ++n)
    {
      REQUIRE_THAT(x_hat[n], WithinAbs(x[n], 1e-5f));
    }
  }

  SECTION("Complex IQ STFT -> ISTFT round-trip")
  {
    stft_t<std::complex<float>> stft(opts);
    istft_t<std::complex<float>> istft(opts);
    REQUIRE(stft.valid());
    REQUIRE(istft.valid());

    constexpr std::size_t FRAMES = 12;
    const std::size_t sig_len = istft.output_length(FRAMES);
    aligned_buffer_t<std::complex<float>> x(sig_len);
    aligned_buffer_t<std::complex<float>> spec(FRAMES * stft.num_bins());
    aligned_buffer_t<std::complex<float>> x_hat(sig_len);
    aligned_buffer_t<float> norm_scratch(sig_len);

    for (std::size_t n = 0; n < sig_len; ++n)
    {
      const float t = static_cast<float>(n);
      x[n] = {std::cos(0.08f * t), -0.6f * std::sin(0.23f * t)};
    }

    REQUIRE(stft.analyze(x.span(), spec.span()).value() == FRAMES);
    REQUIRE(istft.synthesize(spec.span(), FRAMES, x_hat.span(), norm_scratch.span()).value() == sig_len);

    for (std::size_t n = opts.hop_len; n + opts.hop_len < sig_len; ++n)
    {
      REQUIRE_THAT(x_hat[n].real(), WithinAbs(x[n].real(), 1e-5f));
      REQUIRE_THAT(x_hat[n].imag(), WithinAbs(x[n].imag(), 1e-5f));
    }
  }
}

TEST_CASE("welch_psd_t calibrates sinusoid power and white-noise Parseval density accurately", "[spectral][psd]")
{
  constexpr std::size_t SEG = 1024;
  constexpr double FS = 10240.0; // Bin spacing df = 10 Hz

  SECTION("Real sinusoid power spectrum reads exact A^2 / 2 mean power on bin center")
  {
    // A = 2.0 -> mean power A^2 / 2 = 2.0 (+3.0103 dB) at f0 = 1200 Hz (bin 120).
    constexpr std::size_t LEN = 8192;
    aligned_buffer_t<float> sig_in(LEN);
    for (std::size_t n = 0; n < LEN; ++n)
    {
      sig_in[n] = 2.0f * std::cos(TWO_PI<float> * 1200.0f * static_cast<float>(n) / static_cast<float>(FS));
    }

    welch_options_t opts{};
    opts.segment_len = SEG;
    opts.overlap_len = SEG / 2;
    opts.n_fft = SEG;
    opts.sample_rate_hz = FS;
    opts.window = window_e::hann;
    opts.scaling = psd_scaling_e::spectrum;

    welch_psd_t<float> welch(opts);
    REQUIRE(welch.valid());
    aligned_buffer_t<float> psd(welch.num_bins());
    aligned_buffer_t<float> freqs(welch.num_bins());

    test::alloc_guard_t guard;
    const auto segs = welch.estimate(sig_in.span(), psd.span());
    REQUIRE(segs.has_value());
    REQUIRE(welch.frequencies(freqs.span()).has_value());
    REQUIRE(guard.allocations() == 0u);

    REQUIRE_THAT(freqs[120], WithinAbs(1200.0f, 1e-3f));
    REQUIRE_THAT(psd[120], WithinAbs(2.0f, 1e-3f));
  }

  SECTION("Complex AWGN two-sided density integrates to true time-domain variance")
  {
    constexpr std::size_t LEN = 65536;
    constexpr float TARGET_VAR = 2.5f; // 1.25 per I and Q rail
    aligned_buffer_t<std::complex<float>> noise(LEN);

    std::mt19937 rng(12345);
    std::normal_distribution<float> gauss(0.0f, std::sqrt(TARGET_VAR * 0.5f));
    for (auto& s : noise)
    {
      s = {gauss(rng), gauss(rng)};
    }

    welch_options_t opts{};
    opts.segment_len = SEG;
    opts.overlap_len = SEG / 2;
    opts.n_fft = SEG;
    opts.sample_rate_hz = FS;
    opts.window = window_e::hann;
    opts.scaling = psd_scaling_e::density;
    opts.fft_shift_complex = true;

    welch_psd_t<std::complex<float>> welch(opts);
    REQUIRE(welch.valid());
    aligned_buffer_t<float> psd(welch.num_bins());
    REQUIRE(welch.estimate(noise.span(), psd.span()).has_value());

    double integrated_power = 0.0;
    const double df = FS / static_cast<double>(SEG);
    for (const float p : psd)
    {
      integrated_power += static_cast<double>(p) * df;
    }
    REQUIRE_THAT(integrated_power, WithinAbs(static_cast<double>(TARGET_VAR), 0.12));
  }
}
