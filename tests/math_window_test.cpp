// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <cmath>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/core.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;

constexpr auto CX_KAISER = make_window<double, 33>(window_e::kaiser, window_symmetry_e::symmetric, 8.6);

TEST_CASE("cx elementary functions evaluate at compile time", "[core][math][constexpr]")
{
  STATIC_REQUIRE(cx::abs(cx::sin(HALF_PI<double>) - 1.0) < 1e-14);
  STATIC_REQUIRE(cx::abs(cx::cos(PI<double>) + 1.0) < 1e-14);
  STATIC_REQUIRE(cx::abs(cx::sinc(0.0) - 1.0) < 1e-15);
  STATIC_REQUIRE(cx::abs(cx::sinc(1.0)) < 1e-14);
  STATIC_REQUIRE(cx::abs(cx::sqrt(2.0) - SQRT2<double>) < 1e-15);
  STATIC_REQUIRE(cx::abs(cx::bessel_i0(0.0) - 1.0) < 1e-15);
  STATIC_REQUIRE(CX_KAISER[16] > 0.999999999);
  STATIC_REQUIRE(cx::abs(CX_KAISER[0] - CX_KAISER[32]) < 1e-15);
}

TEST_CASE("fast_sincos and fast_atan2 stay within tight ULP/radian tolerances", "[core][math]")
{
  SECTION("fast_sincos across wide angle range")
  {
    test::alloc_guard_t guard;
    float max_err = 0.0f;
    for (int i = -20000; i <= 20000; ++i)
    {
      const float rad = static_cast<float>(i) * 0.0137f;
      const auto sc = fast_sincos(rad);
      max_err = std::max(max_err, std::abs(sc.sin - std::sin(rad)));
      max_err = std::max(max_err, std::abs(sc.cos - std::cos(rad)));
    }
    REQUIRE(max_err < 3.0e-6f);
    REQUIRE(guard.allocations() == 0u);
  }

  SECTION("fast_atan2 across all four quadrants")
  {
    REQUIRE(fast_atan2(0.0f, 0.0f) == 0.0f);
    float max_err = 0.0f;
    for (int deg = -180; deg <= 180; ++deg)
    {
      const float rad = static_cast<float>(deg) * (PI<float> / 180.0f);
      for (float r : {0.01f, 1.0f, 250.0f})
      {
        const float x = r * std::cos(rad);
        const float y = r * std::sin(rad);
        const float est = fast_atan2(y, x);
        const float ref = std::atan2(y, x);
        max_err = std::max(max_err, std::abs(wrap_phase_pi(est - ref)));
      }
    }
    REQUIRE(max_err < 5.0e-6f);
  }
}

TEST_CASE("fast_log and dB conversions round-trip accurately", "[core][math][db]")
{
  for (float p : {1e-6f, 0.01f, 0.5f, 1.0f, 2.0f, 100.0f, 1e5f})
  {
    const float db10 = linear_to_db10(p);
    REQUIRE_THAT(db10, WithinAbs(10.0f * std::log10(p), 1.5e-3f));
    REQUIRE_THAT(db10_to_linear(db10), WithinAbs(p, p * 5e-4f));

    const float db20 = linear_to_db20(p);
    REQUIRE_THAT(db20, WithinAbs(20.0f * std::log10(p), 3.0e-3f));
    REQUIRE_THAT(db20_to_linear(db20), WithinAbs(p, p * 5e-4f));
  }
  REQUIRE(linear_to_db10(0.0f, -140.0f) == -140.0f);
}

TEST_CASE("CORDIC rotation and vectoring match analytical trigonometry", "[core][math][cordic]")
{
  for (int deg = -179; deg <= 179; deg += 7)
  {
    const double rad = static_cast<double>(deg) * (PI<double> / 180.0);
    const auto sc = cordic::sincos(rad);
    REQUIRE_THAT(sc.sin, WithinAbs(std::sin(rad), 2e-6));
    REQUIRE_THAT(sc.cos, WithinAbs(std::cos(rad), 2e-6));

    const auto pol = cordic::vector_to_polar(2.5 * sc.cos, 2.5 * sc.sin);
    REQUIRE_THAT(pol.mag, WithinAbs(2.5, 5e-6));
    REQUIRE_THAT(wrap_phase_pi(pol.phase - rad), WithinAbs(0.0, 2e-6));
  }
}

TEST_CASE("Spectral and FIR windows satisfy theoretical ENBW and symmetry", "[core][window]")
{
  SECTION("Periodic Hann has coherent gain 0.5 and ENBW 1.5 bins")
  {
    const auto hann_p = make_window<double, 1024>(window_e::hann, window_symmetry_e::periodic);
    const auto m = compute_window_metrics<double>(hann_p);
    REQUIRE_THAT(m.coherent_gain, WithinAbs(0.5, 1e-6));
    REQUIRE_THAT(m.enbw_bins, WithinAbs(1.5, 1e-6));
  }

  SECTION("Symmetric 4-term Blackman-Harris is strictly symmetric around centre tap")
  {
    const auto bh4 = make_window<double, 129>(window_e::blackman_harris_4, window_symmetry_e::symmetric);
    REQUIRE_THAT(bh4[64], WithinAbs(1.0, 1e-6));
    for (std::size_t i = 0; i < 64; ++i)
    {
      REQUIRE_THAT(bh4[i], WithinAbs(bh4[128 - i], 1e-14));
    }
    const auto m = compute_window_metrics<double>(bh4);
    REQUIRE_THAT(m.enbw_bins, WithinAbs(2.00, 0.03));
  }

  SECTION("Flat-Top coherent gain matches HFT95 reference")
  {
    const auto ft = make_window<double, 512>(window_e::flattop, window_symmetry_e::periodic);
    const auto m = compute_window_metrics<double>(ft);
    REQUIRE_THAT(m.coherent_gain, WithinAbs(0.21557895, 1e-6));
  }
}
