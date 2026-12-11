// SPDX-License-Identifier: MIT
#define SIG_DEFINE_ALLOC_HOOKS
#include "alloc_guard.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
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

TEST_CASE("llr8_t::quantize saturates and rounds half away from zero, branch free", "[core][types][llr8]")
{
  STATIC_REQUIRE(llr8_t::quantize(126.5f, 1.0f).raw == 127);
  STATIC_REQUIRE(llr8_t::quantize(126.49f, 1.0f).raw == 126);
  STATIC_REQUIRE(llr8_t::quantize(-126.5f, 1.0f).raw == -127);
  STATIC_REQUIRE(llr8_t::quantize(0.5f, 1.0f).raw == 1);
  STATIC_REQUIRE(llr8_t::quantize(-0.5f, 1.0f).raw == -1);
  STATIC_REQUIRE(llr8_t::quantize(0.49f, 1.0f).raw == 0);
  STATIC_REQUIRE(llr8_t::quantize(-0.0f, 1.0f).raw == 0);
  STATIC_REQUIRE(llr8_t::quantize(2.0f).raw == 32);

  // The same rounding at the turbo decoder's int16 clip, 24 LLR units * 32.
  STATIC_REQUIRE(detail::round_saturate(1.0e30f, 768.0f) == 768);
  STATIC_REQUIRE(detail::round_saturate(-1.0e30f, 768.0f) == -768);
  STATIC_REQUIRE(detail::round_saturate(767.5f, 768.0f) == 768);
  STATIC_REQUIRE(detail::round_saturate(-767.49f, 768.0f) == -767);
  STATIC_REQUIRE(detail::round_saturate(3.0e9f, 768.0f) == 768); // beyond int32: no undefined conversion

  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  REQUIRE(llr8_t::quantize(inf, 1.0f).raw == 127);
  REQUIRE(llr8_t::quantize(-inf, 1.0f).raw == -127);
  // A NaN is an erasure, whatever its sign or payload.
  const float payload_nan = std::bit_cast<float>(0xFFC0'1234U);
  REQUIRE(llr8_t::quantize(nan, 1.0f).raw == 0);
  REQUIRE(llr8_t::quantize(-nan, 1.0f).raw == 0);
  REQUIRE(llr8_t::quantize(payload_nan, 16.0f).raw == 0);
  REQUIRE(detail::round_saturate(nan, 768.0f) == 0);
  REQUIRE(detail::round_saturate(-nan, 768.0f) == 0);

  // The clamp works on bit patterns. Against the plain branching form, over a
  // stride through every finite float and at several scales:
  const auto reference = [](float llr, float scale) -> int
  {
    const float s = llr * scale;
    if (s >= 127.0f)
    {
      return 127;
    }
    if (s <= -127.0f)
    {
      return -127;
    }
    return static_cast<int>(s >= 0.0f ? (s + 0.5f) : (s - 0.5f));
  };
  std::size_t mismatches = 0;
  for (const float scale : {1.0f, 16.0f, 0.37f})
  {
    for (uint64_t bits = 0; bits < (uint64_t{1} << 32); bits += 65537)
    {
      const float x = std::bit_cast<float>(static_cast<uint32_t>(bits));
      if (!std::isnan(x) && llr8_t::quantize(x, scale).raw != reference(x, scale))
      {
        ++mismatches;
      }
    }
  }
  REQUIRE(mismatches == 0);
}

TEST_CASE("detail::nan_to_zero makes every NaN +0 and keeps everything else", "[core][types][llr8]")
{
  const float inf = std::numeric_limits<float>::infinity();
  STATIC_REQUIRE(detail::nan_to_zero(-2.5f) == -2.5f);
  REQUIRE(detail::nan_to_zero(inf) == inf);
  REQUIRE(detail::nan_to_zero(-inf) == -inf);
  REQUIRE(std::signbit(detail::nan_to_zero(-0.0f)));
  std::size_t mismatches = 0;
  for (uint64_t bits = 0; bits < (uint64_t{1} << 32); bits += 4099)
  {
    const auto u = static_cast<uint32_t>(bits);
    const float x = std::bit_cast<float>(u);
    const uint32_t want = std::isnan(x) ? 0U : u;
    mismatches += std::bit_cast<uint32_t>(detail::nan_to_zero(x)) != want ? 1U : 0U;
  }
  for (const uint32_t u : {0x7F80'0001U, 0x7FFF'FFFFU, 0xFF80'0001U, 0xFFFF'FFFFU, 0x7FC0'0000U})
  {
    mismatches += std::bit_cast<uint32_t>(detail::nan_to_zero(std::bit_cast<float>(u))) != 0U ? 1U : 0U;
  }
  REQUIRE(mismatches == 0);
}

TEST_CASE("detail::saturate_llr clamps like std::clamp and makes a NaN +0", "[core][types][llr8]")
{
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  STATIC_REQUIRE(detail::saturate_llr(3.5f, 48.0f) == 3.5f);
  STATIC_REQUIRE(detail::saturate_llr(-1.0e9f, 48.0f) == -48.0f);
  STATIC_REQUIRE(detail::saturate_llr(1.0e30f, 1.0e6f) == 1.0e6f);
  REQUIRE(detail::saturate_llr(-inf, 48.0f) == -48.0f);
  REQUIRE(detail::saturate_llr(-inf, inf) == -inf);
  REQUIRE(std::signbit(detail::saturate_llr(-0.0f, 48.0f)));
  for (const float limit : {48.0f, inf})
  {
    for (const float x : {nan, -nan, std::bit_cast<float>(0x7F80'0001U), std::bit_cast<float>(0xFFC0'1234U)})
    {
      REQUIRE(std::bit_cast<uint32_t>(detail::saturate_llr(x, limit)) == 0U); // +0
    }
  }

  // Bit for bit std::clamp on everything else, over a stride through every float.
  std::size_t mismatches = 0;
  for (const float limit : {48.0f, 1.0e6f, inf})
  {
    for (uint64_t bits = 0; bits < (uint64_t{1} << 32); bits += 65537)
    {
      const float x = std::bit_cast<float>(static_cast<uint32_t>(bits));
      if (!std::isnan(x) &&
          std::bit_cast<uint32_t>(detail::saturate_llr(x, limit)) != std::bit_cast<uint32_t>(std::clamp(x, -limit, limit)))
      {
        ++mismatches;
      }
    }
  }
  REQUIRE(mismatches == 0);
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
