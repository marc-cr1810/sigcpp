// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <complex>
#include <numbers>
#include <random>
#include <thread>
#include <vector>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/fft.hpp"
#include "sig/filter/fir.hpp"
#include "sig/filter/fir_design.hpp"
#include "sig/pipe.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;

namespace
{

constexpr auto test_constexpr_static_fft() noexcept -> bool
{
  constexpr static_fft_t<double, 8> fft8;
  std::array<std::complex<double>, 8> in{};
  std::array<std::complex<double>, 8> spec{};
  std::array<std::complex<double>, 8> rec{};
  // Impulse at n = 0 -> flat spectrum of all 1s.
  in[0] = {1.0, 0.0};
  if (!fft8.forward(in, spec))
  {
    return false;
  }
  for (const auto& b : spec)
  {
    if (cx::abs(b.real() - 1.0) > 1e-12 || cx::abs(b.imag()) > 1e-12)
    {
      return false;
    }
  }
  if (!fft8.inverse(spec, rec))
  {
    return false;
  }
  return cx::abs(rec[0].real() - 1.0) < 1e-12 && cx::abs(rec[3].real()) < 1e-12;
}

// A delayed impulse, transformed at compile time in place: x[d] = 1 has
// X[k] = exp(-2 pi i k d / N), so every bin has unit magnitude and the phase
// pins down where each output landed. Covers each first-pass radix and the
// radix-4 stage (N = 16: 4 + r4, 32: 4 + r8, 64: 8 + r8, 128: 4 + r4 + r8).
template <std::size_t N>
constexpr auto constexpr_static_fft_delay() noexcept -> bool
{
  constexpr static_fft_t<double, N> fft;
  std::array<std::complex<double>, N> x{};
  x[3 % N] = {1.0, 0.0};
  if (!fft.forward(x, x))
  {
    return false;
  }
  // X[k] = X[1]^k.
  std::complex<double> w{1.0, 0.0};
  for (std::size_t k = 0; k < N; ++k)
  {
    if (cx::abs(x[k].real() - w.real()) > 1e-9 || cx::abs(x[k].imag() - w.imag()) > 1e-9)
    {
      return false;
    }
    // By components: libstdc++'s operator*= is not constant-evaluable under Clang.
    const auto z = x[1 % N];
    w = {w.real() * z.real() - w.imag() * z.imag(), w.real() * z.imag() + w.imag() * z.real()};
  }
  return true;
}

// Direct O(N^2) double-precision DFT oracle for verifying arbitrary lengths.
auto naive_dft(std::span<const std::complex<float>> in, bool inverse) -> std::vector<std::complex<double>>
{
  const std::size_t n = in.size();
  std::vector<std::complex<double>> out(n, {0.0, 0.0});
  const double sgn = inverse ? 1.0 : -1.0;
  for (std::size_t k = 0; k < n; ++k)
  {
    std::complex<double> acc{0.0, 0.0};
    for (std::size_t t = 0; t < n; ++t)
    {
      const double angle = sgn * TWO_PI<double> * static_cast<double>((k * t) % n) / static_cast<double>(n);
      const std::complex<double> w{std::cos(angle), std::sin(angle)};
      acc += std::complex<double>{in[t].real(), in[t].imag()} * w;
    }
    if (inverse)
    {
      acc /= static_cast<double>(n);
    }
    out[k] = acc;
  }
  return out;
}

// Textbook iterative radix-2 FFT in double: no code or tables shared with the
// library. Unnormalized in both directions.
auto ref_fft_pow2(const std::vector<std::complex<double>>& in, bool inverse) -> std::vector<std::complex<double>>
{
  const std::size_t n = in.size();
  std::vector<std::complex<double>> a(in);
  for (std::size_t i = 1, j = 0; i < n; ++i)
  {
    std::size_t bit = n >> 1;
    for (; (j & bit) != 0; bit >>= 1)
    {
      j ^= bit;
    }
    j ^= bit;
    if (i < j)
    {
      std::swap(a[i], a[j]);
    }
  }
  const double sgn = inverse ? 1.0 : -1.0;
  for (std::size_t len = 2; len <= n; len <<= 1)
  {
    for (std::size_t k = 0; k < len / 2; ++k)
    {
      const std::complex<double> w = std::polar(1.0, sgn * 2.0 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(len));
      for (std::size_t base = 0; base < n; base += len)
      {
        const auto u = a[base + k];
        const auto v = a[base + k + len / 2] * w;
        a[base + k] = u + v;
        a[base + k + len / 2] = u - v;
      }
    }
  }
  return a;
}

// Any-length DFT in double by Bluestein's chirp-z over ref_fft_pow2: shares
// no code or tables with the library, and costs O(N log N), so it can check
// lengths a direct DFT would take minutes on. Unnormalized.
auto ref_dft_any(const std::vector<std::complex<double>>& x, bool inverse) -> std::vector<std::complex<double>>
{
  const std::size_t n = x.size();
  std::size_t m = 1;
  while (m < 2 * n - 1)
  {
    m <<= 1;
  }
  const double sgn = inverse ? 1.0 : -1.0;
  std::vector<std::complex<double>> w(n);
  for (std::size_t k = 0; k < n; ++k)
  {
    const auto kk = static_cast<double>((static_cast<unsigned long long>(k) * k) % (2ULL * n));
    w[k] = std::polar(1.0, sgn * std::numbers::pi * kk / static_cast<double>(n));
  }
  std::vector<std::complex<double>> a(m);
  std::vector<std::complex<double>> b(m);
  for (std::size_t k = 0; k < n; ++k)
  {
    a[k] = x[k] * w[k];
    b[k] = std::conj(w[k]);
    if (k != 0)
    {
      b[m - k] = std::conj(w[k]);
    }
  }
  auto fa = ref_fft_pow2(a, false);
  const auto fb = ref_fft_pow2(b, false);
  for (std::size_t i = 0; i < m; ++i)
  {
    fa[i] *= fb[i];
  }
  const auto conv = ref_fft_pow2(fa, true);
  std::vector<std::complex<double>> out(n);
  for (std::size_t k = 0; k < n; ++k)
  {
    out[k] = w[k] * conv[k] / static_cast<double>(m);
  }
  return out;
}

template <typename T>
auto rel_rms_error(const std::complex<T>* got, const std::vector<std::complex<double>>& want) -> double
{
  double err = 0.0;
  double ref = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i)
  {
    const std::complex<double> g{static_cast<double>(got[i].real()), static_cast<double>(got[i].imag())};
    err += std::norm(g - want[i]);
    ref += std::norm(want[i]);
  }
  return ref > 0.0 ? std::sqrt(err / ref) : std::sqrt(err);
}

} // namespace

TEST_CASE("static_fft_t executes at compile time and across all SIMD targets with zero allocations", "[fft][static_fft]")
{
  STATIC_REQUIRE(test_constexpr_static_fft());
  STATIC_REQUIRE(constexpr_static_fft_delay<4>());
  STATIC_REQUIRE(constexpr_static_fft_delay<16>());
  STATIC_REQUIRE(constexpr_static_fft_delay<32>());
  STATIC_REQUIRE(constexpr_static_fft_delay<64>());
  STATIC_REQUIRE(constexpr_static_fft_delay<128>());

  static_fft_t<float, 64> fft64;
  static_buffer_t<std::complex<float>, 64> in;
  static_buffer_t<std::complex<float>, 64> spec;
  static_buffer_t<std::complex<float>, 64> rec;

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (std::size_t i = 0; i < 64; ++i)
  {
    in[i] = {dist(rng), dist(rng)};
  }
  const auto oracle = naive_dft(in.span(), false);

  for (const auto arch : simd::supported_archs())
  {
    INFO("arch=" << simd::to_string(arch));
    REQUIRE(simd::select_arch(arch));

    test::alloc_guard_t guard;
    REQUIRE(fft64.forward(in.span(), spec.span()).has_value());
    REQUIRE(fft64.inverse(spec.span(), rec.span()).has_value());
    REQUIRE(guard.allocations() == 0u);

    for (std::size_t k = 0; k < 64; ++k)
    {
      REQUIRE_THAT(spec[k].real(), WithinAbs(static_cast<float>(oracle[k].real()), 1e-4f));
      REQUIRE_THAT(spec[k].imag(), WithinAbs(static_cast<float>(oracle[k].imag()), 1e-4f));
      REQUIRE_THAT(rec[k].real(), WithinAbs(in[k].real(), 1e-5f));
      REQUIRE_THAT(rec[k].imag(), WithinAbs(in[k].imag(), 1e-5f));
    }
  }
  (void)simd::reset_arch();
}

TEST_CASE("static_fft_t gives the power-of-two plan's results at every layout", "[fft][static_fft]")
{
  const auto check = []<std::size_t N>(std::integral_constant<std::size_t, N>)
  {
    static const static_fft_t<float, N> sfft;
    fft_plan_t<float> plan(N);
    REQUIRE(plan.valid());
    std::mt19937 rng(static_cast<unsigned>(N));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::array<std::complex<float>, N> in{};
    for (auto& x : in)
    {
      x = {dist(rng), dist(rng)};
    }
    for (const auto arch : simd::supported_archs())
    {
      INFO("N=" << N << " arch=" << simd::to_string(arch));
      REQUIRE(simd::select_arch(arch));
      for (const bool inverse : {false, true})
      {
        std::array<std::complex<float>, N> want{};
        std::array<std::complex<float>, N> got{};
        std::array<std::complex<float>, N> inplace = in;
        REQUIRE((inverse ? plan.inverse(in, want) : plan.forward(in, want)));
        REQUIRE((inverse ? sfft.inverse(in, got) : sfft.forward(in, got)));
        REQUIRE((inverse ? sfft.inverse(inplace, inplace) : sfft.forward(inplace, inplace)));
        // Bins grow as sqrt(N), and so does the rounding: the plan may run
        // another algorithm (two passes of codelets from 64 points), and in
        // place takes the radix-4 + radix-2 route where out of place may take
        // radix 8.
        const float tol = 1e-5f * std::sqrt(static_cast<float>(N));
        for (std::size_t k = 0; k < N; ++k)
        {
          REQUIRE_THAT(got[k].real(), WithinAbs(want[k].real(), tol));
          REQUIRE_THAT(got[k].imag(), WithinAbs(want[k].imag(), tol));
          REQUIRE_THAT(inplace[k].real(), WithinAbs(want[k].real(), tol));
          REQUIRE_THAT(inplace[k].imag(), WithinAbs(want[k].imag(), tol));
        }
      }
    }
    (void)simd::reset_arch();
  };
  check(std::integral_constant<std::size_t, 1>{});
  check(std::integral_constant<std::size_t, 2>{});
  check(std::integral_constant<std::size_t, 4>{});
  check(std::integral_constant<std::size_t, 8>{});
  check(std::integral_constant<std::size_t, 16>{});
  check(std::integral_constant<std::size_t, 32>{});
  check(std::integral_constant<std::size_t, 64>{});
  check(std::integral_constant<std::size_t, 128>{});
  check(std::integral_constant<std::size_t, 512>{});
  check(std::integral_constant<std::size_t, 1024>{});
  check(std::integral_constant<std::size_t, 4096>{});
}

TEST_CASE("fft_plan_t matches naive DFT oracle across power-of-2, Stockham 2-3-5, and Bluestein prime sizes", "[fft][plan]")
{
  // Covers trivial (1), powers of two (2, 4, 8, 16, 128), the decimation-in-time
  // path's odd radices (12, 56, 60, 120, 180, 1400, 1408), Stockham over every
  // stage radix for lengths not divisible by four (3, 5, 6, 7, 11, 13, 15, 21,
  // 30, 77, 91, 143), and Bluestein, which only sees lengths with a prime
  // factor above 13 (17, 19, 97, 131, 289). Two passes of codelets take 64
  // to 768 points: with both strides fixed (64, 120, 128, 240, and 320, 384
  // and 768 with 20-, 32- and 64-point passes), at run time (77, 91), and
  // with a 19- or 23-point pass, which the scalar target computes from a table
  // (76, 92, 95, 115). 97 is a direct DFT.
  constexpr std::array<std::size_t, 39> SIZES = {
      1,  2,  3,  4,  5,   6,   7,   8,   11,  12,  13,  15,  16,  17,  19,  21,  30,  56,   60,  64,
      76, 77, 91, 92, 95, 97, 115, 120, 128, 131, 143, 180, 240, 289, 320, 384, 768, 1400, 1408};

  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  for (const std::size_t n : SIZES)
  {
    aligned_buffer_t<std::complex<float>> in(n);
    aligned_buffer_t<std::complex<float>> spec(n);
    aligned_buffer_t<std::complex<float>> inplace(n);
    aligned_buffer_t<std::complex<float>> rec(n);
    for (std::size_t i = 0; i < n; ++i)
    {
      in[i] = {dist(rng), dist(rng)};
    }

    const auto oracle_fwd = naive_dft(in.span(), false);
    fft_plan_t<float> plan(n);
    REQUIRE(plan.valid());
    if (is_power_of_two(n))
    {
      REQUIRE(plan.scratch_size() == 0u);
    }

    for (const auto arch : simd::supported_archs())
    {
      INFO("n=" << n << " arch=" << simd::to_string(arch));
      REQUIRE(simd::select_arch(arch));

      std::copy_n(in.data(), n, inplace.data());

      test::alloc_guard_t guard;
      REQUIRE(plan.forward(in.span(), spec.span()).has_value());
      REQUIRE(plan.forward(inplace.span(), inplace.span()).has_value());
      REQUIRE(plan.inverse(spec.span(), rec.span()).has_value());
      REQUIRE(guard.allocations() == 0u);

      const float fwd_tol = 2e-4f * static_cast<float>(n);
      for (std::size_t k = 0; k < n; ++k)
      {
        REQUIRE_THAT(spec[k].real(), WithinAbs(static_cast<float>(oracle_fwd[k].real()), fwd_tol));
        REQUIRE_THAT(spec[k].imag(), WithinAbs(static_cast<float>(oracle_fwd[k].imag()), fwd_tol));
        REQUIRE_THAT(inplace[k].real(), WithinAbs(spec[k].real(), fwd_tol));
        REQUIRE_THAT(inplace[k].imag(), WithinAbs(spec[k].imag(), fwd_tol));
        REQUIRE_THAT(rec[k].real(), WithinAbs(in[k].real(), 5e-5f));
        REQUIRE_THAT(rec[k].imag(), WithinAbs(in[k].imag(), 5e-5f));
      }
    }
  }
  (void)simd::reset_arch();
}

TEST_CASE("Bluestein plans honour scratch_size() on awkward lengths and match the internal-scratch path", "[fft][plan][bluestein]")
{
  // `bluestein_conv_size` picks the cyclic-convolution length M, which is
  // rarely a power of two. Such an M builds a sub-plan that declares scratch of
  // its own where a power-of-two sub-plan declared none -- so `scratch_size()`
  // has to account for it. Getting this
  // wrong does not throw: the sub-transform fails its size check, leaves the
  // buffer untouched, and the plan returns plausible-looking garbage. Compare
  // the `const` explicit-scratch path against the internal-scratch path and
  // against the naive DFT, on lengths whose M is deliberately non-power-of-two.
  // 303 = 3 * 101: a prime factor no stage or codelet takes.
  constexpr std::array<std::size_t, 6> SIZES = {101, 1009, 2039, 4093, 303, 2047};

  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  for (const std::size_t n : SIZES)
  {
    const std::size_t conv_m = bluestein_conv_size(2 * n - 1);
    INFO("n=" << n << " M=" << conv_m);
    REQUIRE(conv_m >= 2 * n - 1);

    aligned_buffer_t<std::complex<float>> in(n);
    aligned_buffer_t<std::complex<float>> internal(n);
    aligned_buffer_t<std::complex<float>> external(n);
    aligned_buffer_t<std::complex<float>> rec(n);
    for (std::size_t i = 0; i < n; ++i)
    {
      in[i] = {dist(rng), dist(rng)};
    }

    const fft_plan_t<float> plan(n);
    REQUIRE(plan.valid());
    REQUIRE(plan.scratch_size() >= conv_m);

    aligned_buffer_t<std::complex<float>> scratch(plan.scratch_size());
    REQUIRE(scratch.size() == plan.scratch_size());

    {
      test::alloc_guard_t guard;
      REQUIRE(plan.forward(in.span(), external.span(), scratch.span()).has_value());
      REQUIRE(plan.inverse(external.span(), rec.span(), scratch.span()).has_value());
      REQUIRE(guard.allocations() == 0u);
    }

    fft_plan_t<float> owning(n);
    REQUIRE(owning.valid());
    REQUIRE(owning.forward(in.span(), internal.span()).has_value());

    // One short scratch span must be rejected outright rather than silently
    // producing a wrong transform.
    aligned_buffer_t<std::complex<float>> too_small(plan.scratch_size() - 1);
    REQUIRE_FALSE(plan.forward(in.span(), external.span(), too_small.span()).has_value());

    const auto oracle = naive_dft(in.span(), false);
    const float tol = 2e-4f * static_cast<float>(n);
    for (std::size_t k = 0; k < n; ++k)
    {
      REQUIRE_THAT(external[k].real(), WithinAbs(internal[k].real(), tol));
      REQUIRE_THAT(external[k].imag(), WithinAbs(internal[k].imag(), tol));
      REQUIRE_THAT(external[k].real(), WithinAbs(static_cast<float>(oracle[k].real()), tol));
      REQUIRE_THAT(external[k].imag(), WithinAbs(static_cast<float>(oracle[k].imag()), tol));
      REQUIRE_THAT(rec[k].real(), WithinAbs(in[k].real(), 1e-4f));
      REQUIRE_THAT(rec[k].imag(), WithinAbs(in[k].imag(), 1e-4f));
    }
  }
}

TEST_CASE("fft_plan_t preserves Parseval energy under ortho scaling and executes concurrently across threads", "[fft][threads]")
{
  // 1200 subcarriers = 100 LTE / 5G NR resource blocks (2^4 * 3 * 5^2 Stockham).
  constexpr std::size_t N = 1200;
  const fft_plan_t<float> shared_plan(N);
  REQUIRE(shared_plan.valid());

  constexpr int THREADS = 4;
  std::vector<std::thread> workers;
  std::atomic<bool> all_ok{true};

  for (int tid = 0; tid < THREADS; ++tid)
  {
    workers.emplace_back([&, tid]()
                         {
                           aligned_buffer_t<std::complex<float>> x(N);
                           aligned_buffer_t<std::complex<float>> y(N);
                           aligned_buffer_t<std::complex<float>> z(N);
                           aligned_buffer_t<std::complex<float>> scratch(shared_plan.scratch_size());

                           std::mt19937 rng(static_cast<uint32_t>(1000 + tid));
                           std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
                           for (std::size_t i = 0; i < N; ++i)
                           {
                             x[i] = {dist(rng), dist(rng)};
                           }

                           const float e_time = simd::energy(x.span());
                           for (int iter = 0; iter < 25; ++iter)
                           {
                             if (!shared_plan.forward(x.span(), y.span(), scratch.span(), fft_norm_e::ortho) ||
                                 !shared_plan.inverse(y.span(), z.span(), scratch.span(), fft_norm_e::ortho))
                             {
                               all_ok.store(false);
                               return;
                             }
                           }
                           const float e_freq = simd::energy(y.span());
                           if (std::abs(e_time - e_freq) > 1e-2f * e_time || std::abs(z[17].real() - x[17].real()) > 1e-4f)
                           {
                             all_ok.store(false);
                           }
                         });
  }
  for (auto& th : workers)
  {
    th.join();
  }
  REQUIRE(all_ok.load());
}

TEST_CASE("rfft_plan_t matches full complex FFT half-spectrum and round-trips even and odd sizes", "[fft][rfft]")
{
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  for (const std::size_t n : {std::size_t{8}, std::size_t{15}, std::size_t{64}, std::size_t{97}, std::size_t{120}, std::size_t{512}})
  {
    INFO("rfft n=" << n);
    rfft_plan_t<float> rplan(n);
    fft_plan_t<float> cplan(n);
    REQUIRE(rplan.valid());
    REQUIRE(rplan.num_bins() == n / 2 + 1);

    aligned_buffer_t<float> real_in(n);
    aligned_buffer_t<float> real_rec(n);
    aligned_buffer_t<std::complex<float>> comp_in(n);
    aligned_buffer_t<std::complex<float>> comp_spec(n);
    aligned_buffer_t<std::complex<float>> rspec(rplan.num_bins());

    for (std::size_t i = 0; i < n; ++i)
    {
      real_in[i] = dist(rng);
      comp_in[i] = {real_in[i], 0.0f};
    }

    REQUIRE(cplan.forward(comp_in.span(), comp_spec.span()).has_value());

    test::alloc_guard_t guard;
    REQUIRE(rplan.forward(real_in.span(), rspec.span()).has_value());
    REQUIRE(rplan.inverse(rspec.span(), real_rec.span()).has_value());
    REQUIRE(guard.allocations() == 0u);

    for (std::size_t k = 0; k < rplan.num_bins(); ++k)
    {
      REQUIRE_THAT(rspec[k].real(), WithinAbs(comp_spec[k].real(), 1e-3f));
      REQUIRE_THAT(rspec[k].imag(), WithinAbs(comp_spec[k].imag(), 1e-3f));
    }
    for (std::size_t i = 0; i < n; ++i)
    {
      REQUIRE_THAT(real_rec[i], WithinAbs(real_in[i], 1e-4f));
    }
  }
}

TEMPLATE_TEST_CASE("rfft_plan_t matches a double reference at every even length and round-trips", "[fft][rfft]", float,
                   double)
{
  // The twist pairs bin k with m - k, K at a time from both ends of the
  // vector (src/simd/rfft_kernels.hpp): every even length to 96 covers odd
  // and even m, blocks that meet in the middle and the scalar remainder on
  // every target; the longer ones the steady state.
  using T = TestType;
  std::vector<std::size_t> lengths;
  for (std::size_t n = 2; n <= 96; n += 2)
  {
    lengths.push_back(n);
  }
  for (const std::size_t n : {126U, 130U, 250U, 254U, 510U, 1000U, 1022U, 4098U, 8190U, 65536U})
  {
    lengths.push_back(n);
  }
  const double tol = std::is_same_v<T, float> ? 4e-6 : 1e-14;
  std::mt19937 rng(4242);
  std::normal_distribution<double> dist(0.0, 1.0);
  for (const std::size_t n : lengths)
  {
    INFO("n = " << n);
    rfft_plan_t<T> plan(n);
    REQUIRE(plan.valid());
    const std::size_t bins = n / 2 + 1;
    aligned_buffer_t<T> x(n);
    aligned_buffer_t<T> back(n);
    aligned_buffer_t<std::complex<T>> spec(bins);
    aligned_buffer_t<std::complex<double>> xc(n);
    aligned_buffer_t<std::complex<double>> want(n);
    for (std::size_t i = 0; i < n; ++i)
    {
      x[i] = static_cast<T>(dist(rng));
      xc[i] = {static_cast<double>(x[i]), 0.0};
    }
    fft_plan_t<double> ref(n);
    REQUIRE(ref.forward(xc.span(), want.span(), fft_norm_e::none));

    REQUIRE(plan.forward(x.span(), spec.span(), fft_norm_e::none));
    double peak = 0.0;
    double err = 0.0;
    for (std::size_t k = 0; k < bins; ++k)
    {
      peak = std::max(peak, std::abs(want[k]));
      err = std::max(err, std::abs(std::complex<double>(spec[k]) - want[k]));
    }
    CHECK(err / peak < tol);

    // Inverse of the reference spectrum, scaled 1/n: x again.
    for (std::size_t k = 0; k < bins; ++k)
    {
      spec[k] = std::complex<T>(want[k]);
    }
    REQUIRE(plan.inverse(spec.span(), back.span(), fft_norm_e::backward));
    double xpk = 0.0;
    double xerr = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
      xpk = std::max(xpk, std::abs(static_cast<double>(x[i])));
      xerr = std::max(xerr, std::abs(static_cast<double>(back[i]) - static_cast<double>(x[i])));
    }
    CHECK(xerr / xpk < tol * 4);
  }
}

TEST_CASE("fft_shift, ifft_shift, and next_fast_fft_size handle even and odd sizes", "[fft][util]")
{
  STATIC_REQUIRE(next_fast_fft_size(1025) == 1080); // 2^3 * 3^3 * 5 = 1080 < 2048!
  STATIC_REQUIRE(next_fast_fft_size(1200) == 1200);

  std::array<int, 5> odd = {0, 1, 2, -2, -1};
  fft_shift<int>(odd);
  REQUIRE(odd == std::array<int, 5>{-2, -1, 0, 1, 2});
  ifft_shift<int>(odd);
  REQUIRE(odd == std::array<int, 5>{0, 1, 2, -2, -1});

  std::array<int, 4> even = {0, 1, -2, -1};
  fft_shift<int>(even);
  REQUIRE(even == std::array<int, 4>{-2, -1, 0, 1});
  ifft_shift<int>(even);
  REQUIRE(even == std::array<int, 4>{0, 1, -2, -1});
}

TEST_CASE("fast_convolver_t matches direct time-domain FIR across arbitrary streaming chunk boundaries", "[fft][convolve]")
{
  constexpr std::size_t SIG_LEN = 1500;
  constexpr std::size_t TAP_LEN = 93;

  aligned_buffer_t<std::complex<float>> x(SIG_LEN);
  aligned_buffer_t<std::complex<float>> h(TAP_LEN);
  aligned_buffer_t<std::complex<float>> y_stream(SIG_LEN);
  aligned_buffer_t<std::complex<float>> y_ref(SIG_LEN);

  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
  for (auto& s : x)
  {
    s = {dist(rng), dist(rng)};
  }
  for (auto& t : h)
  {
    t = {dist(rng) * 0.2f, dist(rng) * 0.2f};
  }

  // Direct causal FIR reference: y[n] = sum_{m=0}^{M-1} h[m] * x[n - m].
  for (std::size_t n = 0; n < SIG_LEN; ++n)
  {
    std::complex<float> acc{0.0f, 0.0f};
    const std::size_t m_max = std::min(n + 1, TAP_LEN);
    for (std::size_t m = 0; m < m_max; ++m)
    {
      acc += h[m] * x[n - m];
    }
    y_ref[n] = acc;
  }

  fast_convolver_t<std::complex<float>> conv(h.span());
  REQUIRE(conv.valid());

  // Feed irregularly sized chunks (1, 13, 257, 64, remainder) to stress overlap-save history state.
  constexpr std::array<std::size_t, 5> CHUNKS = {1, 13, 257, 64, 2000};
  std::size_t offset = 0;
  test::alloc_guard_t guard;
  for (const std::size_t c : CHUNKS)
  {
    if (offset >= SIG_LEN)
    {
      break;
    }
    const std::size_t len = std::min(c, SIG_LEN - offset);
    const auto processed = conv.process(x.span().subspan(offset, len), y_stream.span().subspan(offset, len));
    REQUIRE(processed == len);
    offset += len;
  }
  REQUIRE(guard.allocations() == 0u);

  for (std::size_t n = 0; n < SIG_LEN; ++n)
  {
    REQUIRE_THAT(y_stream[n].real(), WithinAbs(y_ref[n].real(), 1e-4f));
    REQUIRE_THAT(y_stream[n].imag(), WithinAbs(y_ref[n].imag(), 1e-4f));
  }

  // One-shot full linear convolution check.
  aligned_buffer_t<std::complex<float>> y_full(SIG_LEN + TAP_LEN - 1);
  const auto full_res = convolve_fft<std::complex<float>>(x.span(), h.span(), y_full.span());
  REQUIRE(full_res.has_value());
  for (std::size_t n = 0; n < SIG_LEN; ++n)
  {
    REQUIRE_THAT(y_full[n].real(), WithinAbs(y_ref[n].real(), 1e-4f));
    REQUIRE_THAT(y_full[n].imag(), WithinAbs(y_ref[n].imag(), 1e-4f));
  }
}

TEST_CASE("Many-transform execution matches a loop over single transforms", "[fft][many]")
{
  // `forward_many` exists for layout and convenience, not speed, so what has to
  // hold is that it is indistinguishable from the caller's own loop -- bit for
  // bit, not to a tolerance, since it runs the identical kernels.
  SECTION("packed batches agree bit for bit, forward and inverse")
  {
    for (const std::size_t n : {1u, 2u, 7u, 8u, 15u, 16u, 56u, 64u, 97u, 128u, 1400u})
    {
      fft_plan_t<float> plan;
      REQUIRE(plan.configure(n).has_value());
      constexpr std::size_t COUNT = 5;

      std::mt19937 rng(0x3A11u + static_cast<unsigned>(n));
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      aligned_buffer_t<std::complex<float>> in(n * COUNT);
      for (std::size_t i = 0; i < in.size(); ++i)
      {
        in[i] = std::complex<float>{dist(rng), dist(rng)};
      }

      aligned_buffer_t<std::complex<float>> ref(n * COUNT);
      aligned_buffer_t<std::complex<float>> many(n * COUNT);
      for (const bool inv : {false, true})
      {
        for (std::size_t t = 0; t < COUNT; ++t)
        {
          const auto src = in.span().subspan(t * n, n);
          const auto dst = ref.span().subspan(t * n, n);
          REQUIRE((inv ? plan.inverse(src, dst) : plan.forward(src, dst)).has_value());
        }
        REQUIRE((inv ? plan.inverse_many(in.span(), many.span(), COUNT)
                     : plan.forward_many(in.span(), many.span(), COUNT))
                    .has_value());
        for (std::size_t i = 0; i < n * COUNT; ++i)
        {
          REQUIRE(many[i] == ref[i]);
        }
      }
    }
  }

  SECTION("strides let a batch live inside a wider buffer")
  {
    constexpr std::size_t N = 60;
    constexpr std::size_t COUNT = 4;
    constexpr std::size_t IN_STRIDE = 77;   // gaps between transforms
    constexpr std::size_t OUT_STRIDE = 64;

    fft_plan_t<float> plan;
    REQUIRE(plan.configure(N).has_value());

    std::mt19937 rng(0x5712u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    aligned_buffer_t<std::complex<float>> in((COUNT - 1) * IN_STRIDE + N);
    for (std::size_t i = 0; i < in.size(); ++i)
    {
      in[i] = std::complex<float>{dist(rng), dist(rng)};
    }
    aligned_buffer_t<std::complex<float>> out((COUNT - 1) * OUT_STRIDE + N);
    const std::complex<float> fill{-7.0f, 3.0f};
    std::fill_n(out.data(), out.size(), fill);

    REQUIRE(plan.forward_many(in.span(), out.span(), COUNT, IN_STRIDE, OUT_STRIDE).has_value());

    aligned_buffer_t<std::complex<float>> ref(N);
    for (std::size_t t = 0; t < COUNT; ++t)
    {
      REQUIRE(plan.forward(in.span().subspan(t * IN_STRIDE, N), ref.span()).has_value());
      for (std::size_t j = 0; j < N; ++j)
      {
        REQUIRE(out[t * OUT_STRIDE + j] == ref[j]);
      }
    }
    // The gaps between output transforms must be untouched.
    for (std::size_t t = 0; t + 1 < COUNT; ++t)
    {
      for (std::size_t j = N; j < OUT_STRIDE; ++j)
      {
        REQUIRE(out[t * OUT_STRIDE + j] == fill);
      }
    }
  }

  SECTION("a shared const plan serves a whole batch from one scratch span")
  {
    // Bluestein lengths need scratch; one span suffices for any number of
    // transforms, because they run in sequence.
    constexpr std::size_t N = 1009;
    constexpr std::size_t COUNT = 3;
    fft_plan_t<float> plan;
    REQUIRE(plan.configure(N).has_value());
    REQUIRE(plan.scratch_size() > 0U);

    std::mt19937 rng(0x9001u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    aligned_buffer_t<std::complex<float>> in(N * COUNT);
    for (std::size_t i = 0; i < in.size(); ++i)
    {
      in[i] = std::complex<float>{dist(rng), dist(rng)};
    }
    aligned_buffer_t<std::complex<float>> scratch(plan.scratch_size());
    aligned_buffer_t<std::complex<float>> many(N * COUNT);

    const auto& cplan = plan;
    REQUIRE(cplan.forward_many(in.span(), many.span(), scratch.span(), COUNT).has_value());

    aligned_buffer_t<std::complex<float>> ref(N);
    for (std::size_t t = 0; t < COUNT; ++t)
    {
      REQUIRE(cplan.forward(in.span().subspan(t * N, N), ref.span(), scratch.span()).has_value());
      for (std::size_t j = 0; j < N; ++j)
      {
        REQUIRE(many[t * N + j] == ref[j]);
      }
    }

    // One element short must be refused, not quietly produce garbage.
    aligned_buffer_t<std::complex<float>> short_scratch(plan.scratch_size() - 1);
    REQUIRE_FALSE(cplan.forward_many(in.span(), many.span(), short_scratch.span(), COUNT).has_value());
  }

  SECTION("argument checking")
  {
    constexpr std::size_t N = 64;
    fft_plan_t<float> plan;
    REQUIRE(plan.configure(N).has_value());
    aligned_buffer_t<std::complex<float>> in(N * 4);
    aligned_buffer_t<std::complex<float>> out(N * 4);

    // Zero transforms is a no-op, not an error.
    REQUIRE(plan.forward_many(in.span(), out.span(), 0).has_value());

    // A stride shorter than the transform would overlap transforms.
    REQUIRE_FALSE(plan.forward_many(in.span(), out.span(), 4, N - 1, 0).has_value());
    REQUIRE_FALSE(plan.forward_many(in.span(), out.span(), 4, 0, N - 1).has_value());

    // Buffers must hold the last transform, though not a full stride past it.
    REQUIRE_FALSE(plan.forward_many(in.span().first(N * 3), out.span(), 4).has_value());
    REQUIRE_FALSE(plan.forward_many(in.span(), out.span().first(N * 3), 4).has_value());
    REQUIRE(plan.forward_many(in.span(), out.span(), 4, 0, 0).has_value());

    fft_plan_t<float> unset;
    REQUIRE_FALSE(unset.forward_many(in.span(), out.span(), 1).has_value());
  }
}

TEST_CASE("Mixed-radix decimation-in-time plans match an independent reference", "[fft][dit]")
{
  // Every odd radix alone and together, each power-of-two remainder (first
  // pass of 4 and 8, with and without the radix-4 stage), group counts that
  // leave a remainder below a vector (7500: 1875 groups), the block-major path
  // past 16384 points, in and out of place, both precisions, every target.
  // (Lengths to 62 have kernels of their own, tested below.)
  constexpr std::array<std::size_t, 26> SIZES = {
      192, 80, 112, 176, 208, 72, 200, 384, 96, 120, 240, 360, 1200, 1400, 1408, 1536, 2016, 3840,
      4004, 3888, 7500, 6144, 15360, 49152, 98304, 4 * 3 * 5 * 7 * 11 * 13};
  std::mt19937 rng(0xd17u);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  const auto norm = fft_norm_e::none;

  for (const std::size_t n : SIZES)
  {
    std::vector<std::complex<double>> src(n);
    for (auto& x : src)
    {
      x = {dist(rng), dist(rng)};
    }
    fft_plan_t<double> plan_d(n);
    fft_plan_t<float> plan_f(n);
    REQUIRE(plan_d.valid());
    REQUIRE(plan_f.valid());
    REQUIRE(plan_f.scratch_size() == n);

    for (const bool inverse : {false, true})
    {
      INFO("n=" << n << " inverse=" << inverse);
      const auto ref = ref_dft_any(src, inverse);

      aligned_buffer_t<std::complex<double>> in_d(n);
      aligned_buffer_t<std::complex<double>> out_d(n);
      std::copy_n(src.data(), n, in_d.data());
      REQUIRE((inverse ? plan_d.inverse(in_d.span(), out_d.span(), norm) : plan_d.forward(in_d.span(), out_d.span(), norm)));
      REQUIRE(rel_rms_error(out_d.data(), ref) < 1e-12);
      REQUIRE((inverse ? plan_d.inverse(in_d.span(), in_d.span(), norm) : plan_d.forward(in_d.span(), in_d.span(), norm)));
      REQUIRE(rel_rms_error(in_d.data(), ref) < 1e-12);

      aligned_buffer_t<std::complex<float>> in_f(n);
      aligned_buffer_t<std::complex<float>> out_f(n);
      for (const auto arch : simd::supported_archs())
      {
        INFO("arch=" << simd::to_string(arch));
        REQUIRE(simd::select_arch(arch));
        for (std::size_t i = 0; i < n; ++i)
        {
          in_f[i] = {static_cast<float>(src[i].real()), static_cast<float>(src[i].imag())};
        }
        REQUIRE((inverse ? plan_f.inverse(in_f.span(), out_f.span(), norm) : plan_f.forward(in_f.span(), out_f.span(), norm)));
        REQUIRE(rel_rms_error(out_f.data(), ref) < 2e-6);
        REQUIRE((inverse ? plan_f.inverse(in_f.span(), in_f.span(), norm) : plan_f.forward(in_f.span(), in_f.span(), norm)));
        REQUIRE(rel_rms_error(in_f.data(), ref) < 2e-6);
      }
      (void)simd::reset_arch();
    }
  }
}

TEST_CASE("Power-of-two plans match an independent radix-2 reference at every size, in and out of place", "[fft][pow2]")
{
  // Every layout the planner makes (first pass of radix 4 or 8, with and
  // without the radix-4 stage, or of radix 16 on ARM), the block-major path past BLOCK_ELEMS, the
  // in-place path, both precisions and every target. The reference is a
  // textbook radix-2 transform in double, sharing no code or tables with the
  // library.
  std::mt19937 rng(0x9022u);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);

  for (unsigned bits = 0; bits <= 20; ++bits)
  {
    const std::size_t n = std::size_t{1} << bits;
    std::vector<std::complex<double>> src(n);
    for (auto& x : src)
    {
      x = {dist(rng), dist(rng)};
    }

    for (const bool inverse : {false, true})
    {
      const auto ref = ref_fft_pow2(src, inverse);

      aligned_buffer_t<std::complex<double>> in_d(n);
      aligned_buffer_t<std::complex<double>> out_d(n);
      std::copy_n(src.data(), n, in_d.data());
      fft_plan_t<double> plan_d(n);
      REQUIRE(plan_d.valid());
      REQUIRE(plan_d.scratch_size() == 0u);
      const auto norm = fft_norm_e::none;
      REQUIRE((inverse ? plan_d.inverse(in_d.span(), out_d.span(), norm) : plan_d.forward(in_d.span(), out_d.span(), norm)));
      INFO("n=" << n << " inverse=" << inverse);
      REQUIRE(rel_rms_error(out_d.data(), ref) < 1e-13);
      REQUIRE((inverse ? plan_d.inverse(in_d.span(), in_d.span(), norm) : plan_d.forward(in_d.span(), in_d.span(), norm)));
      REQUIRE(rel_rms_error(in_d.data(), ref) < 1e-13);

      aligned_buffer_t<std::complex<float>> in_f(n);
      aligned_buffer_t<std::complex<float>> out_f(n);
      fft_plan_t<float> plan_f(n);
      REQUIRE(plan_f.valid());
      for (const auto arch : simd::supported_archs())
      {
        INFO("arch=" << simd::to_string(arch));
        REQUIRE(simd::select_arch(arch));
        for (std::size_t i = 0; i < n; ++i)
        {
          in_f[i] = {static_cast<float>(src[i].real()), static_cast<float>(src[i].imag())};
        }
        REQUIRE((inverse ? plan_f.inverse(in_f.span(), out_f.span(), norm) : plan_f.forward(in_f.span(), out_f.span(), norm)));
        REQUIRE(rel_rms_error(out_f.data(), ref) < 2e-6);
        REQUIRE((inverse ? plan_f.inverse(in_f.span(), in_f.span(), norm) : plan_f.forward(in_f.span(), in_f.span(), norm)));
        REQUIRE(rel_rms_error(in_f.data(), ref) < 2e-6);
      }
      (void)simd::reset_arch();
    }
  }
}

// fast_convolver_t keeps fir_t's streaming contract, so the two are
// interchangeable: same output to rounding, in a pipe, for any chunking,
// including calls short enough to take the direct-sum path.
TEST_CASE("fast_convolver_t is a drop-in for fir_t, in and out of a pipe", "[fft][convolve][pipe]")
{
  constexpr std::size_t M = 129;
  constexpr std::size_t N = 6000;
  const auto taps = design_fir_lowpass<float, M>(0.08, window_e::blackman_harris_4);
  std::vector<std::complex<float>> ctaps(taps.begin(), taps.end());
  std::vector<std::complex<float>> x(N);
  std::mt19937 rng(9);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (auto& v : x)
  {
    v = {dist(rng), dist(rng)};
  }

  fir_t<std::complex<float>, float, M> ref(taps);
  std::vector<std::complex<float>> want(N);
  (void)ref.process(x, want);

  fast_convolver_t<std::complex<float>> conv(ctaps);
  REQUIRE(conv.valid());
  REQUIRE(conv.group_delay() == ref.group_delay());
  for (const std::size_t chunk : {std::size_t{1}, std::size_t{5}, std::size_t{100}, std::size_t{777}, N})
  {
    conv.reset();
    std::vector<std::complex<float>> got(N);
    for (std::size_t k = 0; k < N; k += chunk)
    {
      const std::size_t len = std::min(chunk, N - k);
      REQUIRE(conv.process(std::span(x).subspan(k, len), std::span(got).subspan(k, len)) == len);
    }
    INFO("chunk " << chunk);
    for (std::size_t i = 0; i < N; ++i)
    {
      REQUIRE(std::abs(got[i] - want[i]) < 2e-5f);
    }
  }

  conv.reset();
  auto chain = conv | scale_stage(2.0f);
  std::vector<std::complex<float>> piped(N);
  const auto io = chain.process(std::span<const std::complex<float>>(x), std::span(piped));
  REQUIRE(io.consumed == N);
  REQUIRE(io.produced == N);
  for (std::size_t i = 0; i < N; ++i)
  {
    REQUIRE(std::abs(piped[i] - 2.0f * want[i]) < 4e-5f);
  }
  REQUIRE(chain.group_delay() == ref.group_delay());

  fast_convolver_t<std::complex<float>> unconfigured;
  std::vector<std::complex<float>> o(4);
  REQUIRE(unconfigured.process(std::span(x).first(4), std::span(o)) == 0u);
}

TEST_CASE("A misaligned output gives the aligned output's bits, staged or not", "[fft][plan][align]")
{
  using cf = std::complex<float>;
  // Lengths below and above the staging threshold, power of two and mixed
  // radix; offsets of one and two complex values from a 64-byte boundary.
  // All decimation in time on every target: from 32768 points ARM plans run
  // four steps, which given only scratch_size() fall back to decimation in
  // time and its rounding ("Long power-of-two plans agree across scratch
  // sizes" holds them to that).
  for (const std::size_t n : {std::size_t{256}, std::size_t{512}, std::size_t{4096}, std::size_t{9600}, std::size_t{16384}})
  {
    sig::fft_plan_t<float> plan(n);
    REQUIRE(plan.valid());
    REQUIRE(plan.staged_scratch_size() >= plan.scratch_size());

    sig::aligned_buffer_t<cf> in(n + 16);
    std::vector<cf> ref(n);
    sig::aligned_buffer_t<cf> out(n + 16);
    for (std::size_t i = 0; i < n + 16; ++i)
    {
      in[i] = cf(std::sin(0.37f * static_cast<float>(i)), std::cos(0.11f * static_cast<float>(i * i % 97)));
    }

    for (const std::size_t off : {std::size_t{0}, std::size_t{1}, std::size_t{2}})
    {
      const std::span<const cf> src(in.data() + off, n);
      REQUIRE(plan.forward(src, std::span<cf>(ref)).has_value());
      const auto same_bits = [&](std::span<const cf> got) {
        return std::memcmp(got.data(), ref.data(), n * sizeof(cf)) == 0;
      };

      // Through the plan's own scratch, which stages a misaligned `out`.
      for (const std::size_t out_off : {std::size_t{1}, std::size_t{2}})
      {
        const std::span<cf> dst(out.data() + out_off, n);
        REQUIRE(plan.forward(src, dst).has_value());
        CHECK(same_bits(dst));

        // Through caller scratch: the minimum runs in place on `out`, the
        // staged size stages. Both must agree with the aligned run.
        const sig::fft_plan_t<float>& shared = plan;
        sig::aligned_buffer_t<cf> scr(2 * n + 64);
        REQUIRE(plan.staged_scratch_size() <= scr.size());
        REQUIRE(shared.forward(src, dst, scr.span().first(plan.scratch_size())).has_value());
        CHECK(same_bits(dst));
        REQUIRE(shared.forward(src, dst, scr.span().first(plan.staged_scratch_size())).has_value());
        CHECK(same_bits(dst));
      }

      // In place on a misaligned buffer.
      const std::span<cf> inplace(out.data() + 1, n);
      std::copy_n(src.data(), n, inplace.data());
      REQUIRE(plan.forward(inplace, inplace).has_value());
      // In place takes a different first pass, so compare to rounding.
      float worst = 0.0f;
      float peak = 0.0f;
      for (std::size_t i = 0; i < n; ++i)
      {
        worst = std::max(worst, std::abs(inplace[i] - ref[i]));
        peak = std::max(peak, std::abs(ref[i]));
      }
      CHECK(worst <= 1e-5f * peak);
    }
  }
}

// Long powers of two in float run in four steps on ARM when the scratch
// allows (staged_scratch_size()), and their DIT tables when it does not. On
// any target: every way of calling gives the right transform, the plan's own
// scratch and staged caller scratch give the same bits.
TEST_CASE("Long power-of-two plans agree across scratch sizes and in place", "[fft][plan][fourstep]")
{
  using cf = std::complex<float>;
  for (const std::size_t n : {std::size_t{32768}, std::size_t{65536}, std::size_t{131072}})
  {
    INFO("n=" << n);
    sig::fft_plan_t<float> plan(n);
    REQUIRE(plan.valid());
    REQUIRE(plan.scratch_size() == 0U);
    std::mt19937 rng(static_cast<unsigned>(n));
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<std::complex<double>> src(n);
    for (auto& x : src)
    {
      x = {dist(rng), dist(rng)};
    }
    for (const bool inverse : {false, true})
    {
      INFO("inverse=" << inverse);
      const auto ref = ref_fft_pow2(src, inverse);
      sig::aligned_buffer_t<cf> in(n);
      for (std::size_t i = 0; i < n; ++i)
      {
        in[i] = {static_cast<float>(src[i].real()), static_cast<float>(src[i].imag())};
      }
      const auto run = [&](const sig::fft_plan_t<float>& p, std::span<const cf> x, std::span<cf> y, std::span<cf> scr) {
        return inverse ? p.inverse(x, y, scr, sig::fft_norm_e::none) : p.forward(x, y, scr, sig::fft_norm_e::none);
      };
      sig::aligned_buffer_t<cf> own(n);
      REQUIRE((inverse ? plan.inverse(in.span(), own.span(), sig::fft_norm_e::none)
                       : plan.forward(in.span(), own.span(), sig::fft_norm_e::none)));
      CHECK(rel_rms_error(own.data(), ref) < 2e-6);

      sig::aligned_buffer_t<cf> scr(plan.staged_scratch_size() + 1);
      sig::aligned_buffer_t<cf> got(n);
      REQUIRE(run(plan, in.span(), got.span(), scr.span().first(plan.staged_scratch_size())));
      CHECK(std::memcmp(got.data(), own.data(), n * sizeof(cf)) == 0);
      REQUIRE(run(plan, in.span(), got.span(), scr.span().first(plan.scratch_size())));
      CHECK(rel_rms_error(got.data(), ref) < 2e-6);

      sig::aligned_buffer_t<cf> io(n);
      std::copy_n(in.data(), n, io.data());
      REQUIRE((inverse ? plan.inverse(io.span(), io.span(), sig::fft_norm_e::none)
                       : plan.forward(io.span(), io.span(), sig::fft_norm_e::none)));
      // The DIT path takes a different first pass in place, so to rounding.
      CHECK(rel_rms_error(io.data(), ref) < 2e-6);
    }
  }
}

// The planner takes four steps for long mixed-radix lengths, float and
// double, only where the target's cache calls for it (on ARM, from about
// 100 KB; not on x86). This builds the route on every
// target, through the same probe tools/tune_headroom.cpp uses.
namespace sig::detail
{
template <class T>
struct fft_plan_probe<fft_plan_t<T>>
{
  static auto split(std::size_t n) -> std::size_t
  {
    return fft_plan_t<T>::fourstep_split(n);
  }
  static auto force_fourstep(fft_plan_t<T>& p, std::size_t n1, std::size_t n2, bool colpass = false) -> bool
  {
    if (!p.configure(n1 * n2))
    {
      return false;
    }
    p.m_valid = false;
    p.m_small = false;
    p.m_small_kernel = nullptr;
    p.m_scratch_needed = 0;
    p.m_stage_len = 0;
    return p.init_fourstep(n1, n2, colpass).has_value() && p.m_mode == fft_plan_t<T>::mode_e::fourstep &&
           p.m_fs_colpass == colpass;
  }
  static auto colpass(const fft_plan_t<T>& p) -> bool
  {
    return p.m_mode == fft_plan_t<T>::mode_e::fourstep && p.m_fs_colpass;
  }
};
} // namespace sig::detail

TEMPLATE_TEST_CASE("Four-step plans of any split match an independent reference", "[fft][plan][fourstep]", float, double)
{
  using T = TestType;
  using cx = std::complex<T>;
  using probe = sig::detail::fft_plan_probe<sig::fft_plan_t<T>>;
  const double tol = std::is_same_v<T, float> ? 2e-6 : 1e-14;
  // Splits the planner takes (n1 = 0) and fixed ones whose sides K = 8 does
  // not divide, so the last block of each pass is short. Fallbacks: DIT for
  // the multiples of four, Stockham for the rest.
  // The colpass cases run the column pass across columns
  // (simd::fft_colpass): a codelet length n1 of each size class, n2 a
  // multiple of its group of 8 or not (the last group overlapping), both
  // routes for the rows.
  struct case_t
  {
    std::size_t n;
    std::size_t n1;
    bool colpass = false;
  };
  for (const case_t c : {case_t{13122, 0}, case_t{18750, 0}, case_t{9375, 0}, case_t{42525, 0}, case_t{61440, 0},
                         case_t{12288, 0}, case_t{4096, 0}, case_t{3 * 5 * 7 * 11 * 13, 0}, case_t{6075, 45},
                         case_t{6075, 135}, case_t{2310, 21}, case_t{4100, 41}, case_t{16 * 4096, 16, true},
                         case_t{23 * 64, 23, true}, case_t{5 * 1000, 5, true}, case_t{7 * 2048, 7, true},
                         case_t{11 * 8, 11, true}, case_t{19 * 120, 19, true}, case_t{4 * 32, 4, true},
                         case_t{13 * 6000, 13, true}, case_t{8 * 9000, 8, true}, case_t{12 * 1536, 12, true},
                         case_t{5 * 9, 5, true}, case_t{16 * 13, 16, true}, case_t{12 * 1875, 12, true},
                         case_t{7 * 1001, 7, true}})
  {
    const std::size_t n1 = c.n1 != 0 ? c.n1 : probe::split(c.n);
    INFO("n=" << c.n << " n1=" << n1 << " colpass=" << c.colpass);
    REQUIRE(n1 != 0);
    sig::fft_plan_t<T> plan;
    REQUIRE(probe::force_fourstep(plan, n1, c.n / n1, c.colpass));
    REQUIRE(plan.valid());

    std::mt19937 rng(static_cast<unsigned>(c.n));
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<std::complex<double>> src(c.n);
    for (auto& x : src)
    {
      x = {dist(rng), dist(rng)};
    }
    sig::aligned_buffer_t<cx> in(c.n);
    for (std::size_t i = 0; i < c.n; ++i)
    {
      in[i] = {static_cast<T>(src[i].real()), static_cast<T>(src[i].imag())};
    }
    for (const bool inverse : {false, true})
    {
      INFO("inverse=" << inverse);
      const auto ref = ref_dft_any(src, inverse);
      const auto run = [&](std::span<const cx> x, std::span<cx> y, std::span<cx> scr) {
        return inverse ? plan.inverse(x, y, scr, sig::fft_norm_e::none) : plan.forward(x, y, scr, sig::fft_norm_e::none);
      };
      sig::aligned_buffer_t<cx> own(c.n);
      REQUIRE((inverse ? plan.inverse(in.span(), own.span(), sig::fft_norm_e::none)
                       : plan.forward(in.span(), own.span(), sig::fft_norm_e::none)));
      CHECK(rel_rms_error(own.data(), ref) < tol);

      // Caller scratch: the staged size runs four steps, bit for bit; the
      // minimum runs the fallback route.
      sig::aligned_buffer_t<cx> scr(plan.staged_scratch_size() + 1);
      sig::aligned_buffer_t<cx> got(c.n);
      REQUIRE(run(in.span(), got.span(), scr.span().first(plan.staged_scratch_size())));
      CHECK(std::memcmp(got.data(), own.data(), c.n * sizeof(cx)) == 0);
      REQUIRE(run(in.span(), got.span(), scr.span().first(plan.scratch_size())));
      CHECK(rel_rms_error(got.data(), ref) < tol);

      // In place.
      sig::aligned_buffer_t<cx> io(c.n);
      std::copy_n(in.data(), c.n, io.data());
      REQUIRE((inverse ? plan.inverse(io.span(), io.span(), sig::fft_norm_e::none)
                       : plan.forward(io.span(), io.span(), sig::fft_norm_e::none)));
      CHECK(std::memcmp(io.data(), own.data(), c.n * sizeof(cx)) == 0);
    }
  }
}

// Lengths where the planner takes the column pass on AVX2 in double
// (simd::fft_colpass_split), one per column length the rule can pick first;
// on other targets the same lengths check whichever route they take.
TEST_CASE("Long double plans match an independent reference on the planner's route", "[fft][plan][fourstep]")
{
  using cx = std::complex<double>;
  using probe = sig::detail::fft_plan_probe<sig::fft_plan_t<double>>;
  for (const std::size_t n : {262144, 489888, 810000, 405000, 279936, 716800, 337500})
  {
    const std::size_t n1 = sig::simd::fft_colpass_split(n, 0.0);
    INFO("n=" << n << " colpass n1=" << n1);
    sig::fft_plan_t<double> plan(n);
    REQUIRE(plan.valid());
    CHECK(probe::colpass(plan) == (n1 != 0));
    std::mt19937 rng(static_cast<unsigned>(n));
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<cx> src(n);
    for (auto& x : src)
    {
      x = {dist(rng), dist(rng)};
    }
    sig::aligned_buffer_t<cx> in(n);
    std::copy(src.begin(), src.end(), in.data());
    for (const bool inverse : {false, true})
    {
      INFO("inverse=" << inverse);
      const auto ref = ref_dft_any(src, inverse);
      sig::aligned_buffer_t<cx> got(n);
      REQUIRE((inverse ? plan.inverse(in.span(), got.span(), sig::fft_norm_e::none)
                       : plan.forward(in.span(), got.span(), sig::fft_norm_e::none)));
      CHECK(rel_rms_error(got.data(), ref) < 1e-14);
    }
  }
}

TEST_CASE("Odd and twice-odd plans match an independent reference on every target", "[fft][stockham]")
{
  // The Stockham path, for lengths not divisible by four. Chosen to reach each
  // case of its vector kernels:
  //   radix 9 first, later, and repeated (9, 27, 81, 243, 729, 2187, 19683);
  //   radix 9 with other factors (45, 63, 99, 117, 1215) and twice odd (18, 162, 4374);
  //   sub-length-1 stages whose group count leaves a remainder below a vector
  //   (35: 5 groups of 7) or is exactly one vector (45: radix 9 first, 5 groups);
  //   sub-lengths that are not a multiple of the vector, so the last vector
  //   overlaps (125, 625, 1183, 3125);
  //   radix 2 last at an odd sub-length (30, 250, 1890, 6250);
  //   tiny lengths where every stage is narrower than a vector (3, 6, 9, 15, 25).
  constexpr std::array<std::size_t, 37> SIZES = {
      3, 5, 6, 7, 9, 11, 13, 15, 18, 25, 27, 30, 35, 45, 63, 81, 99, 117, 121, 125, 143,
      162, 169, 243, 250, 625, 729, 1183, 1215, 1890, 2187, 3125, 4374, 6250, 15015, 19683, 3 * 5 * 7 * 9 * 11 * 13};
  std::mt19937 rng(0x5709u);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  const auto norm = fft_norm_e::none;

  for (const std::size_t n : SIZES)
  {
    std::vector<std::complex<double>> src(n);
    for (auto& x : src)
    {
      x = {dist(rng), dist(rng)};
    }
    fft_plan_t<double> plan_d(n);
    fft_plan_t<float> plan_f(n);
    REQUIRE(plan_d.valid());
    REQUIRE(plan_f.valid());

    for (const bool inverse : {false, true})
    {
      INFO("n=" << n << " inverse=" << inverse);
      const auto ref = ref_dft_any(src, inverse);

      aligned_buffer_t<std::complex<double>> in_d(n);
      aligned_buffer_t<std::complex<double>> out_d(n);
      std::copy_n(src.data(), n, in_d.data());
      REQUIRE((inverse ? plan_d.inverse(in_d.span(), out_d.span(), norm) : plan_d.forward(in_d.span(), out_d.span(), norm)));
      REQUIRE(rel_rms_error(out_d.data(), ref) < 1e-12);

      aligned_buffer_t<std::complex<float>> in_f(n);
      aligned_buffer_t<std::complex<float>> out_f(n + 1);
      for (const auto arch : simd::supported_archs())
      {
        INFO("arch=" << simd::to_string(arch));
        REQUIRE(simd::select_arch(arch));
        for (std::size_t i = 0; i < n; ++i)
        {
          in_f[i] = {static_cast<float>(src[i].real()), static_cast<float>(src[i].imag())};
        }
        // A guard value past the end catches a vector store that runs over.
        out_f[n] = {12345.0F, -6789.0F};
        const auto out = out_f.span().first(n);
        REQUIRE((inverse ? plan_f.inverse(in_f.span(), out, norm) : plan_f.forward(in_f.span(), out, norm)));
        REQUIRE(rel_rms_error(out_f.data(), ref) < 2e-6);
        REQUIRE(out_f[n] == std::complex<float>(12345.0F, -6789.0F));
        REQUIRE((inverse ? plan_f.inverse(in_f.span(), in_f.span(), norm) : plan_f.forward(in_f.span(), in_f.span(), norm)));
        REQUIRE(rel_rms_error(in_f.data(), ref) < 2e-6);
      }
      (void)simd::reset_arch();
    }
  }
}

TEST_CASE("Plans with a prime factor from 17 to 97 match an independent reference on every target", "[fft][prime]")
{
  // A prime above 13 runs as one stage of the runtime-radix butterfly, in the
  // decimation-in-time path when four divides N and in Stockham otherwise.
  // Chosen to reach:
  //   DIT after a radix-4 first pass (68, 272, 348, 388 = 4 * 97, the largest
  //   prime) and a radix-8 one (152, 1952, 4352); two such primes (1292);
  //   stages run block by block past 16384 points (17408);
  //   Stockham with the prime last at a sub-length that is not a multiple of
  //   the vector, so its last vector overlaps (85, 217, 873, 2225), twice odd
  //   (102, 582), and two such primes (1615);
  //   the lengths that stay on Bluestein: below four times the prime (79,
  //   74, 69, 291) and a prime above 97 (404 = 4 * 101). (17, 34 and 51 have
  //   kernels of their own, tested below.)
  constexpr std::array<std::size_t, 25> SIZES = {
      79, 74, 69, 68, 85, 102, 152, 217, 272, 291, 348, 388, 404,
      582, 873, 1292, 1615, 1952, 2225, 4352, 17408, 4 * 5 * 7 * 41, 2 * 3 * 5 * 7 * 43, 9 * 25 * 19, 8 * 3 * 11 * 13 * 23};
  std::mt19937 rng(0x9717u);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  const auto norm = fft_norm_e::none;

  for (const std::size_t n : SIZES)
  {
    std::vector<std::complex<double>> src(n);
    for (auto& x : src)
    {
      x = {dist(rng), dist(rng)};
    }
    fft_plan_t<double> plan_d(n);
    fft_plan_t<float> plan_f(n);
    REQUIRE(plan_d.valid());
    REQUIRE(plan_f.valid());

    for (const bool inverse : {false, true})
    {
      INFO("n=" << n << " inverse=" << inverse);
      const auto ref = ref_dft_any(src, inverse);

      aligned_buffer_t<std::complex<double>> in_d(n);
      aligned_buffer_t<std::complex<double>> out_d(n);
      std::copy_n(src.data(), n, in_d.data());
      REQUIRE((inverse ? plan_d.inverse(in_d.span(), out_d.span(), norm) : plan_d.forward(in_d.span(), out_d.span(), norm)));
      REQUIRE(rel_rms_error(out_d.data(), ref) < 1e-12);
      REQUIRE((inverse ? plan_d.inverse(in_d.span(), in_d.span(), norm) : plan_d.forward(in_d.span(), in_d.span(), norm)));
      REQUIRE(rel_rms_error(in_d.data(), ref) < 1e-12);

      aligned_buffer_t<std::complex<float>> in_f(n);
      aligned_buffer_t<std::complex<float>> out_f(n + 1);
      for (const auto arch : simd::supported_archs())
      {
        INFO("arch=" << simd::to_string(arch));
        REQUIRE(simd::select_arch(arch));
        for (std::size_t i = 0; i < n; ++i)
        {
          in_f[i] = {static_cast<float>(src[i].real()), static_cast<float>(src[i].imag())};
        }
        out_f[n] = {12345.0F, -6789.0F};
        const auto out = out_f.span().first(n);
        REQUIRE((inverse ? plan_f.inverse(in_f.span(), out, norm) : plan_f.forward(in_f.span(), out, norm)));
        REQUIRE(rel_rms_error(out_f.data(), ref) < 2e-6);
        REQUIRE(out_f[n] == std::complex<float>(12345.0F, -6789.0F));
        REQUIRE((inverse ? plan_f.inverse(in_f.span(), in_f.span(), norm) : plan_f.forward(in_f.span(), in_f.span(), norm)));
        REQUIRE(rel_rms_error(in_f.data(), ref) < 2e-6);
      }
      (void)simd::reset_arch();
    }
  }
}

TEST_CASE("Short lengths with a kernel of their own match an independent reference on every target", "[fft][small]")
{
  // Every length to 66, so both sides of the covered sets: kernels of one
  // value per register (odd), two (multiples of 4) and twice odd, scalar
  // ones (the scalar target and double) and the fallback where a target has
  // none, the inverse by reversed outputs, every normalization, in and out of
  // place, and outputs one element off alignment with a guard on either side.
  std::mt19937 rng(0x5a11u);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  for (std::size_t n = 1; n <= 66; ++n)
  {
    std::vector<std::complex<double>> src(n);
    for (auto& x : src)
    {
      x = {dist(rng), dist(rng)};
    }
    fft_plan_t<double> plan_d(n);
    fft_plan_t<float> plan_f(n);
    REQUIRE(plan_d.valid());
    REQUIRE(plan_f.valid());

    for (const bool inverse : {false, true})
    {
      const auto unscaled = ref_dft_any(src, inverse);
      for (const auto norm : {fft_norm_e::backward, fft_norm_e::none, fft_norm_e::ortho})
      {
        INFO("n=" << n << " inverse=" << inverse << " norm=" << static_cast<int>(norm));
        const double scale = detail::fft_scale_factor<double>(n, inverse, norm);
        std::vector<std::complex<double>> ref(n);
        for (std::size_t i = 0; i < n; ++i)
        {
          ref[i] = unscaled[i] * scale;
        }

        aligned_buffer_t<std::complex<double>> in_d(n);
        aligned_buffer_t<std::complex<double>> out_d(n);
        std::copy_n(src.data(), n, in_d.data());
        REQUIRE((inverse ? plan_d.inverse(in_d.span(), out_d.span(), norm) : plan_d.forward(in_d.span(), out_d.span(), norm)));
        REQUIRE(rel_rms_error(out_d.data(), ref) < 1e-13);
        REQUIRE((inverse ? plan_d.inverse(in_d.span(), in_d.span(), norm) : plan_d.forward(in_d.span(), in_d.span(), norm)));
        REQUIRE(rel_rms_error(in_d.data(), ref) < 1e-13);

        aligned_buffer_t<std::complex<float>> in_f(n);
        aligned_buffer_t<std::complex<float>> out_f(n + 2);
        const std::complex<float> guard{12345.0F, -6789.0F};
        for (const auto arch : simd::supported_archs())
        {
          INFO("arch=" << simd::to_string(arch));
          REQUIRE(simd::select_arch(arch));
          for (std::size_t i = 0; i < n; ++i)
          {
            in_f[i] = {static_cast<float>(src[i].real()), static_cast<float>(src[i].imag())};
          }
          out_f[0] = guard;
          out_f[n + 1] = guard;
          const auto out = out_f.span().subspan(1, n);
          REQUIRE((inverse ? plan_f.inverse(in_f.span(), out, norm) : plan_f.forward(in_f.span(), out, norm)));
          REQUIRE(rel_rms_error(out.data(), ref) < 1e-6);
          REQUIRE(out_f[0] == guard);
          REQUIRE(out_f[n + 1] == guard);
          REQUIRE((inverse ? plan_f.inverse(in_f.span(), in_f.span(), norm) : plan_f.forward(in_f.span(), in_f.span(), norm)));
          REQUIRE(rel_rms_error(in_f.data(), ref) < 1e-6);
        }
        (void)simd::reset_arch();
      }
    }
  }
}

TEST_CASE("The scalar target plans no two-pass splits, and runs a split planned elsewhere", "[fft][twopass]")
{
  // Lengths with a two-pass split on the vector targets, a 19- and a 23-point
  // pass among them (the ones two passes lose worst at on one lane).
  constexpr std::array<std::size_t, 5> LENGTHS = {64, 76, 92, 256, 768};
  std::mt19937 rng(91);
  std::normal_distribution<double> g(0.0, 1.0);
  for (const std::size_t n : LENGTHS)
  {
    INFO("n=" << n);
    std::vector<std::complex<double>> src(n);
    for (auto& v : src)
    {
      v = {g(rng), g(rng)};
    }
    const auto ref = ref_dft_any(src, false);
    aligned_buffer_t<std::complex<float>> in(n);
    aligned_buffer_t<std::complex<float>> out(n);
    for (std::size_t i = 0; i < n; ++i)
    {
      in[i] = {static_cast<float>(src[i].real()), static_cast<float>(src[i].imag())};
    }

    REQUIRE(simd::select_arch(simd::arch_e::scalar));
    REQUIRE(simd::fft_twopass_split(n, 0.0f) == std::array<std::size_t, 2>{0, 0});
    REQUIRE(simd::fft_twopass_split(n, 0.0) == std::array<std::size_t, 2>{0, 0});
    fft_plan_t<float> on_scalar(n);
    REQUIRE(on_scalar.forward(in.span(), out.span()));
    REQUIRE(rel_rms_error(out.data(), ref) < 2e-6);

    for (const auto arch : simd::supported_archs())
    {
      if (arch == simd::arch_e::scalar)
      {
        continue;
      }
      INFO("planned on " << simd::to_string(arch));
      REQUIRE(simd::select_arch(arch));
      REQUIRE(simd::fft_twopass_split(n, 0.0f)[0] != 0);
      fft_plan_t<float> planned(n);
      REQUIRE(simd::select_arch(simd::arch_e::scalar));
      REQUIRE(planned.forward(in.span(), out.span()));
      REQUIRE(rel_rms_error(out.data(), ref) < 2e-6);
    }
    (void)simd::reset_arch();
  }
}

TEST_CASE("Lengths the targets route differently match an independent reference on every target", "[fft][plan][route]")
{
  // The lengths whose route depends on the target (simd::fft_twopass_split,
  // fft_direct_pays, fft_prefers_stockham): direct DFTs where a short kernel
  // is missing (19, 34, 38) and at even lengths (46, 58, 82), the float
  // two-pass skips (104, 252), the NEON double ones (121, 512, 768), Stockham
  // over decimation in time at 4 x odd (116, 260, 300, 396) and the lengths
  // beside them that keep decimation in time (432, 720, 972, 1008), a direct
  // DFT past where it pays on x86 (71, 93), and 1024, 16 x 64 on x86 and
  // decimation in time on NEON.
  constexpr std::array<std::size_t, 22> LENGTHS = {19, 34, 38, 46, 58, 71, 82, 93, 104, 116, 121,
                                                   252, 260, 300, 396, 432, 512, 720, 768, 972, 1008, 1024};
  std::mt19937 rng(57);
  std::normal_distribution<double> g(0.0, 1.0);
  for (const std::size_t n : LENGTHS)
  {
    std::vector<std::complex<double>> src(n);
    for (auto& v : src)
    {
      v = {g(rng), g(rng)};
    }
    for (const bool inverse : {false, true})
    {
      const auto ref = ref_dft_any(src, inverse);
      for (const auto arch : simd::supported_archs())
      {
        INFO("n=" << n << " inverse=" << inverse << " arch=" << simd::to_string(arch));
        REQUIRE(simd::select_arch(arch));
        aligned_buffer_t<std::complex<double>> in_d(n);
        aligned_buffer_t<std::complex<double>> out_d(n);
        aligned_buffer_t<std::complex<float>> in_f(n);
        aligned_buffer_t<std::complex<float>> out_f(n);
        for (std::size_t i = 0; i < n; ++i)
        {
          in_d[i] = src[i];
          in_f[i] = {static_cast<float>(src[i].real()), static_cast<float>(src[i].imag())};
        }
        fft_plan_t<double> plan_d(n);
        fft_plan_t<float> plan_f(n);
        const auto norm = fft_norm_e::none;
        REQUIRE((inverse ? plan_d.inverse(in_d.span(), out_d.span(), norm) : plan_d.forward(in_d.span(), out_d.span(), norm)));
        REQUIRE(rel_rms_error(out_d.data(), ref) < 1e-12);
        REQUIRE((inverse ? plan_d.inverse(in_d.span(), in_d.span(), norm) : plan_d.forward(in_d.span(), in_d.span(), norm)));
        REQUIRE(rel_rms_error(in_d.data(), ref) < 1e-12);
        REQUIRE((inverse ? plan_f.inverse(in_f.span(), out_f.span(), norm) : plan_f.forward(in_f.span(), out_f.span(), norm)));
        REQUIRE(rel_rms_error(out_f.data(), ref) < 2e-6);
        REQUIRE((inverse ? plan_f.inverse(in_f.span(), in_f.span(), norm) : plan_f.forward(in_f.span(), in_f.span(), norm)));
        REQUIRE(rel_rms_error(in_f.data(), ref) < 2e-6);
      }
      (void)simd::reset_arch();
    }
  }
}
