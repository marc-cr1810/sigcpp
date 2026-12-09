// SPDX-License-Identifier: MIT
#define SIG_DEFINE_ALLOC_HOOKS
#include "alloc_guard.hpp"

#include <cstdint>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/core.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;

TEST_CASE("Sample concepts classify real and complex arithmetic types", "[core][types]")
{
  STATIC_REQUIRE(real_sample_c<float>);
  STATIC_REQUIRE(real_sample_c<double>);
  STATIC_REQUIRE(!real_sample_c<int>);
  STATIC_REQUIRE(complex_sample_c<std::complex<float>>);
  STATIC_REQUIRE(complex_sample_c<std::complex<double>>);
  STATIC_REQUIRE(sample_c<float>);
  STATIC_REQUIRE(sample_c<std::complex<double>>);
  STATIC_REQUIRE(std::is_same_v<real_of_t<std::complex<float>>, float>);
}

TEST_CASE("q15_t saturates symmetrically and prevents -1 * -1 wrap-around", "[core][types][q15]")
{
  REQUIRE(q15_t::from_float(0.5f).raw == 16384);
  REQUIRE(q15_t::from_float(2.0f).raw == 32767);
  REQUIRE(q15_t::from_float(-2.0f).raw == -32768);
  REQUIRE_THAT(q15_t::from_float(-0.5f).to_float(), WithinAbs(-0.5f, 1e-5f));

  // -1.0 * -1.0 = +1.0 overflows Q1.15 and must saturate to +32767 rather than wrapping negative.
  const q15_t minus_one{-32768};
  REQUIRE(q15_t::sat_mul(minus_one, minus_one).raw == 32767);
  REQUIRE(q15_t::sat_add(q15_t{30000}, q15_t{10000}).raw == 32767);
  REQUIRE(q15_t::sat_sub(q15_t{-30000}, q15_t{10000}).raw == -32768);
}

TEST_CASE("llr8_t excludes INT8_MIN and stays closed under negation", "[core][types][llr8]")
{
  constexpr llr8_t clamped_low{-128};
  STATIC_REQUIRE(clamped_low.raw == -127);
  STATIC_REQUIRE((-clamped_low).raw == 127);

  REQUIRE(llr8_t::quantize(100.0f, 16.0f).raw == 127);
  REQUIRE(llr8_t::quantize(-100.0f, 16.0f).raw == -127);
  REQUIRE(llr8_t::quantize(1.5f, 10.0f).hard_bit() == 0);
  REQUIRE(llr8_t::quantize(-1.5f, 10.0f).hard_bit() == 1);
  REQUIRE(llr8_t::sat_add(llr8_t{-90}, llr8_t{-90}).raw == -127);
  REQUIRE(llr8_t::sat_add(llr8_t{90}, llr8_t{90}).raw == 127);
}

TEST_CASE("Static and aligned buffers enforce 64-byte SIMD alignment", "[core][buffer]")
{
  static_buffer_t<float, 128> sbuf;
  REQUIRE(reinterpret_cast<uintptr_t>(sbuf.data()) % SIMD_ALIGN_BYTES == 0u);

  aligned_buffer_t<std::complex<float>> dbuf(257, {1.0f, -1.0f});
  REQUIRE(dbuf.size() == 257u);
  REQUIRE(reinterpret_cast<uintptr_t>(dbuf.data()) % SIMD_ALIGN_BYTES == 0u);
  REQUIRE(dbuf[256].real() == 1.0f);
  REQUIRE(dbuf[256].imag() == -1.0f);

  SECTION("alloc_guard_t detects dynamic heap allocations")
  {
    test::alloc_guard_t guard;
    aligned_buffer_t<float> probe(64);
    REQUIRE(guard.allocations() == 1u);
  }
}

TEST_CASE("mirrored_delay_t exposes contiguous chronological windows with zero allocations", "[core][buffer]")
{
  mirrored_delay_t<int, 5> static_delay;
  mirrored_delay_t<int> dyn_delay(5);

  test::alloc_guard_t guard;
  for (int x = 1; x <= 17; ++x)
  {
    static_delay.push(x);
    dyn_delay.push(x);

    const auto sw = static_delay.window();
    const auto dw = dyn_delay.window();
    REQUIRE(sw.size() == 5u);
    REQUIRE(dw.size() == 5u);
    for (std::size_t i = 0; i < 5; ++i)
    {
      const int expected = std::max(0, x - 4 + static_cast<int>(i));
      REQUIRE(sw[i] == expected);
      REQUIRE(dw[i] == expected);
    }
  }
  REQUIRE(guard.allocations() == 0u);
}

TEST_CASE("error_e descriptions and result_t behave without exceptions", "[core][error]")
{
  STATIC_REQUIRE(to_string(error_e::ok) == "ok");
  REQUIRE(!to_string(error_e::buffer_too_small).empty());

  const result_t<int> ok_res = 42;
  REQUIRE(ok_res.has_value());
  REQUIRE(*ok_res == 42);
}
