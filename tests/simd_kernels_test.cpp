// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <complex>
#include <numbers>
#include <random>
#include <string_view>
#include <vector>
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

TEST_CASE("SIGCPP_FORCE_ARCH runs the named target or fails", "[simd][dispatch]")
{
  // Dispatch ignores a forced target the CPU cannot run and keeps the best
  // one, which is right for users but would let a CI job that forces, say,
  // AVX2 pass on a machine without it while testing something else.
  const char* forced = std::getenv("SIGCPP_FORCE_ARCH"); // NOLINT(concurrency-mt-unsafe): read once, never set
  if (forced == nullptr || forced[0] == '\0')
  {
    SUCCEED("SIGCPP_FORCE_ARCH not set; running " << simd::to_string(simd::reset_arch()));
    return;
  }
  INFO("SIGCPP_FORCE_ARCH=" << forced);
  CHECK(simd::to_string(simd::reset_arch()) == std::string_view{forced});
}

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

// The discriminator is judged against std::atan2 in double, not against the
// scalar target: every target compiles the same source, so agreeing with each
// other would say nothing about whether the angle is right. Edge cases are the
// ones an atan2 gets wrong: both axes in both directions, the octant diagonals
// where the folding switches, zero products (a silent input or a zero
// previous sample), signed zeros, and magnitudes near both ends of float.
TEST_CASE("FM discriminator matches std::atan2 on every architecture", "[simd][kernels][fm]")
{
  constexpr std::size_t MAX_N = 600;
  aligned_buffer_t<std::complex<float>> in(MAX_N);
  aligned_buffer_t<float> out(MAX_N);
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> ang(-3.14159f, 3.14159f);
  std::uniform_real_distribution<float> mag(0.01f, 10.0f);

  const std::array<std::complex<float>, 16> edges = {{{1.0f, 0.0f},
                                                     {0.0f, 1.0f},
                                                     {-1.0f, 0.0f},
                                                     {0.0f, -1.0f},
                                                     {1.0f, 1.0f},
                                                     {-1.0f, 1.0f},
                                                     {-1.0f, -1.0f},
                                                     {1.0f, -1.0f},
                                                     {0.0f, 0.0f},
                                                     {-1.0f, -0.0f},
                                                     {1e-30f, 1e-30f},
                                                     {1e30f, -1e30f},
                                                     {2.0f, 0.0f},
                                                     {0.0f, 0.0f},
                                                     {-3.0f, 1e-7f},
                                                     {-3.0f, -1e-7f}}};
  for (std::size_t i = 0; i < MAX_N; ++i)
  {
    in[i] = i < edges.size() ? edges[i] : std::polar(mag(rng), ang(rng));
  }
  constexpr float GAIN = 0.37f;
  const std::complex<float> prev{0.6f, -0.8f};

  for (const auto arch : simd::supported_archs())
  {
    REQUIRE(simd::select_arch(arch));
    for (const std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{16}, std::size_t{17},
                                std::size_t{63}, MAX_N})
    {
      INFO("arch=" << simd::to_string(arch) << " n=" << n);
      {
        test::alloc_guard_t guard;
        simd::fm_discriminate(in.span().first(n), prev, GAIN, out.span().first(n));
        REQUIRE(guard.allocations() == 0u);
      }
      for (std::size_t k = 0; k < n; ++k)
      {
        const std::complex<double> c(in[k].real(), in[k].imag());
        const std::complex<double> p = k == 0 ? std::complex<double>(prev.real(), prev.imag())
                                              : std::complex<double>(in[k - 1].real(), in[k - 1].imag());
        // The product formed as the kernel forms it, in float, so the
        // reference differs only by the angle and not by the multiply.
        const float re = static_cast<float>(c.real() * p.real() + c.imag() * p.imag());
        const float im = static_cast<float>(c.imag() * p.real() - c.real() * p.imag());
        // A zero product carries no phase: the kernel reads it as 0 where
        // std::atan2 would give pi for (+0, -0).
        const double want =
            (re == 0.0f && im == 0.0f) ? 0.0 : GAIN * std::atan2(static_cast<double>(im), static_cast<double>(re));
        INFO("k=" << k << " re=" << re << " im=" << im);
        REQUIRE_THAT(static_cast<double>(out[k]), Catch::Matchers::WithinAbs(want, 2.5e-6 * GAIN));
      }
    }
  }
  (void)simd::reset_arch();
}

TEST_CASE("FM modulator kernel is bit-identical to its scalar steps on every architecture", "[simd][kernels][fm]")
{
  // Includes over-deviated steps (|m * scale| beyond half a turn) and values
  // that round exactly on .5, so the wrap and the rounding are both covered.
  constexpr std::size_t N = 777;
  std::vector<float> m(N);
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  for (std::size_t i = 0; i < N; ++i)
  {
    m[i] = dist(rng);
  }
  m[5] = 0.0f;
  m[6] = 1.0f;
  m[7] = -1.0f;
  const float scale = static_cast<float>(0.4 * 4294967296.0);

  std::vector<std::complex<float>> want(N);
  uint32_t p_want = 0x12345678U;
  const uint32_t p0 = p_want;
  for (std::size_t i = 0; i < N; ++i)
  {
    p_want += turns32_from_float(m[i] * scale);
    const auto sc = sincos_turns32(p_want);
    want[i] = {sc.cos, sc.sin};
  }

  for (const auto arch : simd::supported_archs())
  {
    simd::select_arch(arch);
    INFO("arch=" << simd::to_string(arch));
    std::vector<std::complex<float>> got(N);
    uint32_t p = p0;
    {
      test::alloc_guard_t guard;
      simd::fm_modulate(m, scale, p, got);
      REQUIRE(guard.allocations() == 0u);
    }
    REQUIRE(p == p_want);
    for (std::size_t i = 0; i < N; ++i)
    {
      REQUIRE(std::bit_cast<uint64_t>(got[i]) == std::bit_cast<uint64_t>(want[i]));
    }
  }
  simd::reset_arch();
}

TEST_CASE("sincos_turns32 is accurate across every quadrant boundary", "[simd][fm][math]")
{
  double worst = 0.0;
  const auto check = [&](uint32_t ph)
  {
    const auto sc = sincos_turns32(ph);
    const double rad = static_cast<double>(ph) * (2.0 * std::numbers::pi / 4294967296.0);
    worst = std::max({worst, std::abs(sc.sin - std::sin(rad)), std::abs(sc.cos - std::cos(rad))});
  };
  for (uint32_t q = 0; q < 8; ++q)
  {
    const uint32_t edge = q << 29;
    for (uint32_t d = 0; d < 300; ++d)
    {
      check(edge + d);
      check(edge - d);
    }
  }
  for (uint64_t ph = 0; ph < (1ULL << 32); ph += 9973)
  {
    check(static_cast<uint32_t>(ph));
  }
  INFO("worst " << worst);
  REQUIRE(worst < 3e-7);
  static_assert(sincos_turns32(0).cos == 1.0f && sincos_turns32(0).sin == 0.0f);
  static_assert(sincos_turns32(1U << 30).sin == 1.0f);
}

TEST_CASE("Block FIR kernels match a double-precision dot product on every architecture", "[simd][kernels][fir]")
{
  // Tap counts odd and even around the kernels' two-tap and four-float steps;
  // counts leaving every remainder of the eight- and four-output blocks;
  // strides 1 (plain FIR) to 5 (decimators), and an interleaving out_stride.
  constexpr std::array<std::size_t, 9> TAPS = {1, 2, 3, 4, 5, 16, 17, 33, 65};
  constexpr std::array<std::size_t, 9> COUNTS = {0, 1, 3, 4, 7, 8, 9, 15, 37};
  constexpr std::size_t MAX_IN = 37 * 5 + 65;

  std::mt19937 rng(31);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<std::complex<float>> x(MAX_IN);
  for (auto& s : x)
  {
    s = {dist(rng), dist(rng)};
  }
  std::vector<float> h(65);
  for (auto& t : h)
  {
    t = dist(rng);
  }
  std::vector<float> h_dup(2 * h.size());
  for (std::size_t i = 0; i < h.size(); ++i)
  {
    h_dup[2 * i] = h[i];
    h_dup[2 * i + 1] = h[i];
  }

  // The products' magnitudes bound the rounding of any summation order.
  const auto check = [](std::complex<float> got, std::complex<double> want, double bound)
  {
    const double tol = 1e-6 * bound + 1e-7;
    REQUIRE_THAT(static_cast<double>(got.real()), WithinAbs(want.real(), tol));
    REQUIRE_THAT(static_cast<double>(got.imag()), WithinAbs(want.imag(), tol));
  };

  for (const auto arch : simd::supported_archs())
  {
    simd::select_arch(arch);
    INFO("arch=" << simd::to_string(arch));
    for (const std::size_t n_taps : TAPS)
    {
      for (const std::size_t count : COUNTS)
      {
        for (const std::size_t in_stride : {1U, 2U, 4U, 5U})
        {
          for (const std::size_t out_stride : {1U, 3U})
          {
            INFO("taps=" << n_taps << " count=" << count << " in_stride=" << in_stride << " out_stride=" << out_stride);
            const std::complex<float> sentinel{1234.5f, -6789.25f};
            std::vector<std::complex<float>> y(count * out_stride + 1, sentinel);
            {
              test::alloc_guard_t guard;
              simd::fir_block_cf32(x.data(), h_dup.data(), n_taps, count, in_stride, out_stride, y.data());
              REQUIRE(guard.allocations() == 0u);
            }
            for (std::size_t j = 0; j < count; ++j)
            {
              std::complex<double> want{};
              double bound = 0.0;
              for (std::size_t i = 0; i < n_taps; ++i)
              {
                const auto s = std::complex<double>(x[j * in_stride + i]);
                want += s * static_cast<double>(h[i]);
                bound += std::abs(s) * std::abs(static_cast<double>(h[i]));
              }
              check(y[j * out_stride], want, bound);
              for (std::size_t g = 1; g < out_stride; ++g) // the interleave's gaps stay untouched
              {
                REQUIRE(y[j * out_stride + g] == sentinel);
              }
            }
            REQUIRE(y[count * out_stride] == sentinel);
          }
        }

        // The channelizer's form: each output a window and a tap row of its own.
        const std::size_t arm_stride = 2 * n_taps + 2;
        std::vector<float> bank(count * arm_stride + 2 * n_taps);
        for (auto& t : bank)
        {
          t = dist(rng);
        }
        for (std::size_t j = 0; j < count; ++j)
        {
          for (std::size_t i = 0; i < n_taps; ++i)
          {
            bank[j * arm_stride + 2 * i + 1] = bank[j * arm_stride + 2 * i];
          }
        }
        std::vector<const std::complex<float>*> windows(count);
        for (std::size_t j = 0; j < count; ++j)
        {
          windows[j] = x.data() + (j * 7) % (MAX_IN - n_taps);
        }
        std::vector<std::complex<float>> y(count);
        simd::fir_block_gather_cf32(windows.data(), bank.data(), n_taps, count, arm_stride, y.data());
        for (std::size_t j = 0; j < count; ++j)
        {
          std::complex<double> want{};
          double bound = 0.0;
          for (std::size_t i = 0; i < n_taps; ++i)
          {
            const auto s = std::complex<double>(windows[j][i]);
            const auto t = static_cast<double>(bank[j * arm_stride + 2 * i]);
            want += s * t;
            bound += std::abs(s) * std::abs(t);
          }
          INFO("gather taps=" << n_taps << " count=" << count << " j=" << j);
          check(y[j], want, bound);
        }
      }
    }
  }
  simd::reset_arch();
}
