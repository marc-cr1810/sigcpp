// SPDX-License-Identifier: MIT
//
// sig::create<T>(...) across the library: a block comes back only when its
// configure() accepted the settings, and a rejected setting comes back as the
// same error configure() gives.

#include <array>
#include <complex>
#include <span>

#include <catch2/catch_test_macros.hpp>

#include "sig/sig.hpp"

namespace
{
using cf = std::complex<float>;
constexpr std::array<float, 5> TAPS{0.1f, 0.2f, 0.4f, 0.2f, 0.1f};
} // namespace

TEST_CASE("create returns a valid block or the error configure gives", "[core][create]")
{
  SECTION("Filters, transforms and resamplers")
  {
    auto fir = sig::create<sig::fir_t<cf, float>>(std::span<const float>(TAPS));
    REQUIRE(fir.has_value());
    CHECK(fir->valid());

    auto decim = sig::create<sig::fir_decimator_t<cf, float>>(std::span<const float>(TAPS), std::size_t{2});
    REQUIRE(decim.has_value());

    auto plan = sig::create<sig::fft_plan_t<float>>(std::size_t{1024});
    REQUIRE(plan.has_value());
    CHECK(plan->size() == 1024);

    const auto bad_plan = sig::create<sig::fft_plan_t<float>>(std::size_t{0});
    REQUIRE_FALSE(bad_plan.has_value());
    sig::fft_plan_t<float> direct;
    CHECK(bad_plan.error() == direct.configure(0).error());

    auto conv = sig::create<sig::fast_convolver_t<cf>>(std::span<const cf>(), std::size_t{0});
    CHECK_FALSE(conv.has_value());
  }

  SECTION("Loops reject what they cannot honour")
  {
    CHECK(sig::create<sig::pll_t<float>>(0.01, 0.707).has_value());
    CHECK_FALSE(sig::create<sig::pll_t<float>>(0.6, 0.707).has_value());
    CHECK(sig::create<sig::costas_loop_t<float>>(sig::costas_mode_e::qpsk, 0.02, 0.707).has_value());
    CHECK_FALSE(sig::create<sig::symbol_sync_gardner_t<float>>(1.5, 0.01, 0.707, 0.1).has_value());
    CHECK_FALSE(sig::create<sig::agc_t<cf>>(-1.0f, 0.01f, 0.01f, 100.0f).has_value());
  }

  SECTION("Named configure members")
  {
    auto enc = sig::create<&sig::turbo_encoder_t::configure_lte>(std::size_t{40});
    REQUIRE(enc.has_value());
    CHECK_FALSE(sig::create<&sig::turbo_encoder_t::configure_lte>(std::size_t{41}).has_value());

    auto dec = sig::create<&sig::turbo_decoder_t::configure_lte>(std::size_t{1408}, sig::batch_e::enabled);
    REQUIRE(dec.has_value());
    CHECK(dec->windowing_available());

    auto qpp = sig::create<&sig::qpp_interleaver_t::configure_lte>(std::size_t{6144});
    REQUIRE(qpp.has_value());
    CHECK(qpp->size() == 6144);
  }
}
