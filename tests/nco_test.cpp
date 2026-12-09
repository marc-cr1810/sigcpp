// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <cmath>
#include <complex>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/core.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;

namespace
{

constexpr auto test_constexpr_nco() noexcept -> std::complex<float>
{
  nco_t<float> osc(0.25f);
  (void)osc.step();
  return osc.step();
}

} // namespace

TEST_CASE("nco_t steps at compile time and maintains zero drift over millions of samples", "[core][nco]")
{
  STATIC_REQUIRE(cx::abs(test_constexpr_nco().imag() - 1.0f) < 1e-5f);

  // Exact 1/8 cycle per sample: after 8'000'000 samples phase returns bit-identically to 0.
  nco_t<float> osc(125'000.0f, 1'000'000.0f);
  aligned_buffer_t<std::complex<float>> chunk(1000);

  test::alloc_guard_t guard;
  for (int i = 0; i < 8000; ++i)
  {
    osc.generate(chunk.span());
  }
  REQUIRE(guard.allocations() == 0u);
  REQUIRE(osc.phase() == 0.0f);
  const auto p = osc.phasor();
  REQUIRE_THAT(p.real(), WithinAbs(1.0f, 1e-6f));
  REQUIRE_THAT(p.imag(), WithinAbs(0.0f, 1e-6f));
}

TEST_CASE("nco_t mix_up followed by mix_down reconstructs signal at float32 and float64 noise floors", "[core][nco][simd]")
{
  constexpr std::size_t N = 2053; // Prime length stresses vector + tail boundaries
  aligned_buffer_t<std::complex<float>> baseband(N);
  aligned_buffer_t<std::complex<float>> passband(N);
  aligned_buffer_t<std::complex<float>> recovered(N);

  for (std::size_t k = 0; k < N; ++k)
  {
    const float t = static_cast<float>(k) * 0.01f;
    baseband[k] = {0.7f * std::cos(t), -0.4f * std::sin(1.7f * t)};
  }

  for (const auto arch : simd::supported_archs())
  {
    INFO("arch=" << simd::to_string(arch));
    REQUIRE(simd::select_arch(arch));

    nco_t<float> tx_lo(137'450.0f, 1'000'000.0f, 0.42f);
    nco_t<float> rx_lo(137'450.0f, 1'000'000.0f, 0.42f);

    test::alloc_guard_t guard;
    (void)tx_lo.mix_up(baseband.span().subspan(0, 509), passband.span().subspan(0, 509));
    (void)tx_lo.mix_up(baseband.span().subspan(509), passband.span().subspan(509));

    (void)rx_lo.mix_down(passband.span().subspan(0, 1117), recovered.span().subspan(0, 1117));
    (void)rx_lo.mix_down(passband.span().subspan(1117), recovered.span().subspan(1117));
    REQUIRE(guard.allocations() == 0u);

    double sig_pwr = 0.0;
    double err_pwr = 0.0;
    for (std::size_t k = 0; k < N; ++k)
    {
      const auto diff = recovered[k] - baseband[k];
      sig_pwr += std::norm(baseband[k]);
      err_pwr += std::norm(diff);
    }
    const double snr_db = 10.0 * std::log10(sig_pwr / std::max(err_pwr, 1e-30));
    // Two cascaded binary32 trig+mixer stages achieve ~117-125 dB SNR (~20 ENOB).
    REQUIRE(snr_db > 115.0);
  }
  (void)simd::reset_arch();

  SECTION("double-precision nco_t exceeds 180 dB reconstruction SNR")
  {
    aligned_buffer_t<std::complex<double>> bb64(N);
    aligned_buffer_t<std::complex<double>> pb64(N);
    aligned_buffer_t<std::complex<double>> rx64(N);
    for (std::size_t k = 0; k < N; ++k)
    {
      const double t = static_cast<double>(k) * 0.01;
      bb64[k] = {0.7 * std::cos(t), -0.4 * std::sin(1.7 * t)};
    }
    nco_t<double> tx64(137'450.0, 1'000'000.0, 0.42);
    nco_t<double> lo64(137'450.0, 1'000'000.0, 0.42);
    (void)tx64.mix_up(bb64.span(), pb64.span());
    (void)lo64.mix_down(pb64.span(), rx64.span());

    double sig_pwr = 0.0;
    double err_pwr = 0.0;
    for (std::size_t k = 0; k < N; ++k)
    {
      const auto diff = rx64[k] - bb64[k];
      sig_pwr += std::norm(bb64[k]);
      err_pwr += std::norm(diff);
    }
    const double snr_db = 10.0 * std::log10(sig_pwr / std::max(err_pwr, 1e-300));
    // 32-bit phase word feeding sin/cos yields ~192 dB SQNR (6.02 * 32 dB).
    REQUIRE(snr_db > 180.0);
  }
}

TEST_CASE("nco_t SIMD block mix matches single-sample step across all ISAs", "[core][nco][simd]")
{
  constexpr std::size_t N = 521;
  aligned_buffer_t<std::complex<float>> in(N);
  aligned_buffer_t<std::complex<float>> ref_out(N);
  aligned_buffer_t<std::complex<float>> blk_out(N);

  for (std::size_t k = 0; k < N; ++k)
  {
    in[k] = {std::sin(0.13f * static_cast<float>(k)), std::cos(0.07f * static_cast<float>(k))};
  }

  auto step_osc = nco_t<float>::from_normalized(-0.1937f, -1.1f);
  for (std::size_t k = 0; k < N; ++k)
  {
    ref_out[k] = step_osc.mix_down_step(in[k]);
  }

  for (const auto arch : simd::supported_archs())
  {
    INFO("arch=" << simd::to_string(arch));
    REQUIRE(simd::select_arch(arch));

    auto blk_osc = nco_t<float>::from_normalized(-0.1937f, -1.1f);
    (void)blk_osc.mix_down(in.span(), blk_out.span());

    REQUIRE(blk_osc.phase() == step_osc.phase());
    for (std::size_t k = 0; k < N; ++k)
    {
      REQUIRE_THAT(blk_out[k].real(), WithinAbs(ref_out[k].real(), 1e-6f));
      REQUIRE_THAT(blk_out[k].imag(), WithinAbs(ref_out[k].imag(), 1e-6f));
    }
  }
  (void)simd::reset_arch();
}
