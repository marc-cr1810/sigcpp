// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <cmath>
#include <complex>
#include <random>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/core.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;

namespace
{

// Covers 0, 1, vector widths (2, 4, 8, 16, 32, 64), and +/-1 tails.
constexpr std::array<std::size_t, 16> TEST_SIZES = {0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 263};

} // namespace

TEST_CASE("Every supported SIMD architecture matches scalar oracle with zero heap allocations", "[simd][kernels]")
{
  constexpr std::size_t MAX_N = 300;
  aligned_buffer_t<std::complex<float>> a(MAX_N);
  aligned_buffer_t<std::complex<float>> b(MAX_N);
  aligned_buffer_t<float> rf1(MAX_N);
  aligned_buffer_t<float> rf2(MAX_N);
  aligned_buffer_t<iq16_t> iq16_in(MAX_N);
  aligned_buffer_t<iqu8_t> iqu8_in(MAX_N);
  aligned_buffer_t<llr8_t> llr_a(MAX_N);
  aligned_buffer_t<llr8_t> llr_b(MAX_N);

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.4f, 1.4f);
  std::uniform_int_distribution<int> dist16(-32768, 32767);
  std::uniform_int_distribution<int> distu8(0, 255);
  std::uniform_int_distribution<int> dist_llr(-127, 127);

  for (std::size_t i = 0; i < MAX_N; ++i)
  {
    a[i] = {dist(rng), dist(rng)};
    b[i] = {dist(rng), dist(rng)};
    rf1[i] = dist(rng) * 12.0f;
    rf2[i] = dist(rng);
    iq16_in[i] = {static_cast<int16_t>(dist16(rng)), static_cast<int16_t>(dist16(rng))};
    iqu8_in[i] = {static_cast<uint8_t>(distu8(rng)), static_cast<uint8_t>(distu8(rng))};
    llr_a[i] = llr8_t{dist_llr(rng)};
    llr_b[i] = llr8_t{dist_llr(rng)};
  }

  aligned_buffer_t<std::complex<float>> ref_c(MAX_N);
  aligned_buffer_t<std::complex<float>> got_c(MAX_N);
  aligned_buffer_t<float> ref_f(MAX_N);
  aligned_buffer_t<float> got_f(MAX_N);
  aligned_buffer_t<float> ref_i(MAX_N);
  aligned_buffer_t<float> ref_q(MAX_N);
  aligned_buffer_t<float> got_i(MAX_N);
  aligned_buffer_t<float> got_q(MAX_N);
  aligned_buffer_t<iq16_t> ref_iq16(MAX_N);
  aligned_buffer_t<iq16_t> got_iq16(MAX_N);
  aligned_buffer_t<llr8_t> ref_llr(MAX_N);
  aligned_buffer_t<llr8_t> got_llr(MAX_N);

  const auto archs = simd::supported_archs();
  REQUIRE(archs.size() >= 1u);
  REQUIRE(archs[0] == simd::arch_e::scalar);

  for (const std::size_t n : TEST_SIZES)
  {
    const auto sa = a.span().subspan(0, n);
    const auto sb = b.span().subspan(0, n);
    const auto srf1 = rf1.span().subspan(0, n);
    const auto srf2 = rf2.span().subspan(0, n);

    for (const auto arch : archs)
    {
      INFO("arch=" << simd::to_string(arch) << " n=" << n);

      REQUIRE(simd::select_arch(simd::arch_e::scalar));
      simd::complex_mul(sa, sb, ref_c.span().subspan(0, n));
      REQUIRE(simd::select_arch(arch));
      {
        test::alloc_guard_t guard;
        simd::complex_mul(sa, sb, got_c.span().subspan(0, n));
        REQUIRE(guard.allocations() == 0u);
      }
      for (std::size_t k = 0; k < n; ++k)
      {
        REQUIRE_THAT(got_c[k].real(), WithinAbs(ref_c[k].real(), 1e-5f));
        REQUIRE_THAT(got_c[k].imag(), WithinAbs(ref_c[k].imag(), 1e-5f));
      }

      REQUIRE(simd::select_arch(simd::arch_e::scalar));
      simd::complex_conj_mul(sa, sb, ref_c.span().subspan(0, n));
      REQUIRE(simd::select_arch(arch));
      simd::complex_conj_mul(sa, sb, got_c.span().subspan(0, n));
      for (std::size_t k = 0; k < n; ++k)
      {
        REQUIRE_THAT(got_c[k].real(), WithinAbs(ref_c[k].real(), 1e-5f));
        REQUIRE_THAT(got_c[k].imag(), WithinAbs(ref_c[k].imag(), 1e-5f));
      }

      REQUIRE(simd::select_arch(simd::arch_e::scalar));
      simd::complex_mag_sq(sa, ref_f.span().subspan(0, n));
      REQUIRE(simd::select_arch(arch));
      simd::complex_mag_sq(sa, got_f.span().subspan(0, n));
      for (std::size_t k = 0; k < n; ++k)
      {
        REQUIRE_THAT(got_f[k], WithinAbs(ref_f[k], 1e-5f));
      }

      REQUIRE(simd::select_arch(simd::arch_e::scalar));
      simd::complex_scale(sa, -2.25f, ref_c.span().subspan(0, n));
      REQUIRE(simd::select_arch(arch));
      simd::complex_scale(sa, -2.25f, got_c.span().subspan(0, n));
      for (std::size_t k = 0; k < n; ++k)
      {
        REQUIRE_THAT(got_c[k].real(), WithinAbs(ref_c[k].real(), 1e-5f));
        REQUIRE_THAT(got_c[k].imag(), WithinAbs(ref_c[k].imag(), 1e-5f));
      }

      REQUIRE(simd::select_arch(simd::arch_e::scalar));
      simd::apply_window(sa, srf2, ref_c.span().subspan(0, n));
      simd::apply_window(srf1, srf2, ref_f.span().subspan(0, n));
      REQUIRE(simd::select_arch(arch));
      simd::apply_window(sa, srf2, got_c.span().subspan(0, n));
      simd::apply_window(srf1, srf2, got_f.span().subspan(0, n));
      for (std::size_t k = 0; k < n; ++k)
      {
        REQUIRE_THAT(got_c[k].real(), WithinAbs(ref_c[k].real(), 1e-5f));
        REQUIRE_THAT(got_c[k].imag(), WithinAbs(ref_c[k].imag(), 1e-5f));
        REQUIRE_THAT(got_f[k], WithinAbs(ref_f[k], 1e-4f));
      }

      REQUIRE(simd::select_arch(simd::arch_e::scalar));
      const float ref_dp_f = simd::dot_product(srf1, srf2);
      const auto ref_dp_cf = simd::dot_product(sa, srf2);
      const auto ref_dp_cc = simd::dot_product(sa, sb);
      const auto ref_dp_cj = simd::dot_conj_product(sa, sb);
      const float ref_en_f = simd::energy(srf2);
      const float ref_en_c = simd::energy(sa);

      REQUIRE(simd::select_arch(arch));
      test::alloc_guard_t dp_guard;
      const float got_dp_f = simd::dot_product(srf1, srf2);
      const auto got_dp_cf = simd::dot_product(sa, srf2);
      const auto got_dp_cc = simd::dot_product(sa, sb);
      const auto got_dp_cj = simd::dot_conj_product(sa, sb);
      const float got_en_f = simd::energy(srf2);
      const float got_en_c = simd::energy(sa);
      REQUIRE(dp_guard.allocations() == 0u);

      const float tol = 1e-3f * static_cast<float>(n + 1);
      REQUIRE_THAT(got_dp_f, WithinAbs(ref_dp_f, tol));
      REQUIRE_THAT(got_dp_cf.real(), WithinAbs(ref_dp_cf.real(), tol));
      REQUIRE_THAT(got_dp_cf.imag(), WithinAbs(ref_dp_cf.imag(), tol));
      REQUIRE_THAT(got_dp_cc.real(), WithinAbs(ref_dp_cc.real(), tol));
      REQUIRE_THAT(got_dp_cc.imag(), WithinAbs(ref_dp_cc.imag(), tol));
      REQUIRE_THAT(got_dp_cj.real(), WithinAbs(ref_dp_cj.real(), tol));
      REQUIRE_THAT(got_dp_cj.imag(), WithinAbs(ref_dp_cj.imag(), tol));
      REQUIRE_THAT(got_en_f, WithinAbs(ref_en_f, tol));
      REQUIRE_THAT(got_en_c, WithinAbs(ref_en_c, tol));

      REQUIRE(simd::select_arch(simd::arch_e::scalar));
      simd::deinterleave_iq(sa, ref_i.span().subspan(0, n), ref_q.span().subspan(0, n));
      REQUIRE(simd::select_arch(arch));
      simd::deinterleave_iq(sa, got_i.span().subspan(0, n), got_q.span().subspan(0, n));
      simd::interleave_iq(got_i.span().subspan(0, n), got_q.span().subspan(0, n), got_c.span().subspan(0, n));
      for (std::size_t k = 0; k < n; ++k)
      {
        REQUIRE(got_i[k] == ref_i[k]);
        REQUIRE(got_q[k] == ref_q[k]);
        REQUIRE(got_c[k].real() == sa[k].real());
        REQUIRE(got_c[k].imag() == sa[k].imag());
      }

      REQUIRE(simd::select_arch(simd::arch_e::scalar));
      simd::ci16_to_cf32(iq16_in.span().subspan(0, n), ref_c.span().subspan(0, n));
      simd::cf32_to_ci16(sa, ref_iq16.span().subspan(0, n));
      REQUIRE(simd::select_arch(arch));
      simd::ci16_to_cf32(iq16_in.span().subspan(0, n), got_c.span().subspan(0, n));
      simd::cf32_to_ci16(sa, got_iq16.span().subspan(0, n));
      for (std::size_t k = 0; k < n; ++k)
      {
        REQUIRE_THAT(got_c[k].real(), WithinAbs(ref_c[k].real(), 1e-7f));
        REQUIRE_THAT(got_c[k].imag(), WithinAbs(ref_c[k].imag(), 1e-7f));
        REQUIRE(std::abs(static_cast<int>(got_iq16[k].i) - static_cast<int>(ref_iq16[k].i)) <= 1);
        REQUIRE(std::abs(static_cast<int>(got_iq16[k].q) - static_cast<int>(ref_iq16[k].q)) <= 1);
      }

      REQUIRE(simd::select_arch(simd::arch_e::scalar));
      simd::cu8_to_cf32(iqu8_in.span().subspan(0, n), ref_c.span().subspan(0, n));
      REQUIRE(simd::select_arch(arch));
      simd::cu8_to_cf32(iqu8_in.span().subspan(0, n), got_c.span().subspan(0, n));
      for (std::size_t k = 0; k < n; ++k)
      {
        REQUIRE_THAT(got_c[k].real(), WithinAbs(ref_c[k].real(), 1e-6f));
        REQUIRE_THAT(got_c[k].imag(), WithinAbs(ref_c[k].imag(), 1e-6f));
      }

      REQUIRE(simd::select_arch(simd::arch_e::scalar));
      simd::quantize_llr8(srf1, 14.5f, ref_llr.span().subspan(0, n));
      REQUIRE(simd::select_arch(arch));
      simd::quantize_llr8(srf1, 14.5f, got_llr.span().subspan(0, n));
      for (std::size_t k = 0; k < n; ++k)
      {
        REQUIRE(std::abs(static_cast<int>(got_llr[k].raw) - static_cast<int>(ref_llr[k].raw)) <= 1);
        REQUIRE(got_llr[k].raw >= -127);
        REQUIRE(got_llr[k].raw <= 127);
      }

      REQUIRE(simd::select_arch(simd::arch_e::scalar));
      simd::llr8_sat_add(llr_a.span().subspan(0, n), llr_b.span().subspan(0, n), ref_llr.span().subspan(0, n));
      REQUIRE(simd::select_arch(arch));
      simd::llr8_sat_add(llr_a.span().subspan(0, n), llr_b.span().subspan(0, n), got_llr.span().subspan(0, n));
      for (std::size_t k = 0; k < n; ++k)
      {
        REQUIRE(got_llr[k].raw == ref_llr[k].raw);
      }
    }
  }

  (void)simd::reset_arch();
}
