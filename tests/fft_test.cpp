// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <cmath>
#include <complex>
#include <random>
#include <thread>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/fft.hpp"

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

} // namespace

TEST_CASE("static_fft_t executes at compile time and across all SIMD targets with zero allocations", "[fft][static_fft]")
{
  STATIC_REQUIRE(test_constexpr_static_fft());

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

TEST_CASE("fft_plan_t matches naive DFT oracle across power-of-2, Stockham 2-3-5, and Bluestein prime sizes", "[fft][plan]")
{
  // Covers trivial (1), pow2 (2, 4, 8, 16, 128), Stockham over every stage radix
  // -- 3, 5, 7, 11, 13 alone and in combination (6, 12, 15, 21, 30, 60, 120,
  // 180, 56, 77, 91, 143, 1400, 1408) -- and Bluestein, which now only sees
  // lengths with a prime factor above 13 (17, 19, 97, 131, 289).
  constexpr std::array<std::size_t, 30> SIZES = {
      1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 15, 16, 17, 19, 21,
      30, 56, 60, 77, 91, 97, 120, 128, 131, 143, 180, 289, 1400, 1408};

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
  // `bluestein_conv_size` picks the cyclic-convolution length M, which is no
  // longer always a power of two. A 5-smooth M builds a *Stockham* sub-plan,
  // and that sub-plan needs scratch of its own where a power-of-two sub-plan
  // needed none -- so `scratch_size()` has to account for it. Getting this
  // wrong does not throw: the sub-transform fails its size check, leaves the
  // buffer untouched, and the plan returns plausible-looking garbage. Compare
  // the `const` explicit-scratch path against the internal-scratch path and
  // against the naive DFT, on lengths whose M is deliberately non-power-of-two.
  constexpr std::array<std::size_t, 6> SIZES = {17, 1009, 2039, 4093, 391, 2047};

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
    REQUIRE(processed.has_value());
    REQUIRE(*processed == len);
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

TEST_CASE("Radix-8 stage is exactly the three radix-2 stages it fuses", "[fft][radix8]")
{
  // The radix-8 stage's whole justification is that it does what a radix-2
  // stage at half_m = L, then 2L, then 4L does, in one pass instead of three.
  // That is a checkable claim, and checking it is what validates the seven
  // twiddle rows: a wrong row, or a wrong leg pairing, still produces a
  // self-consistent transform of something, and the end-to-end oracle test
  // only says the whole plan is wrong without saying where.
  for (const std::size_t l : {1u, 2u, 3u, 4u, 5u, 8u, 13u, 16u, 64u})
  {
    const std::size_t n = 8 * l;

    std::mt19937 rng(0x5238u + static_cast<unsigned>(l));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    aligned_buffer_t<std::complex<float>> seed(n);
    for (std::size_t i = 0; i < n; ++i)
    {
      seed[i] = {dist(rng), dist(rng)};
    }

    // Radix-2 twiddles for a stage at half_m = h: exp(-2*pi*i*j/(2h)).
    const auto radix2_twiddles = [](std::size_t h)
    {
      aligned_buffer_t<std::complex<float>> tw(h);
      for (std::size_t j = 0; j < h; ++j)
      {
        const double a = -2.0 * M_PI * static_cast<double>(j) / static_cast<double>(2 * h);
        tw[j] = {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
      }
      return tw;
    };

    // The seven rows, as fft_radix8_group_tail documents them.
    aligned_buffer_t<std::complex<float>> tw8(7 * l);
    {
      const std::array<std::size_t, 7> mul{4, 2, 2, 1, 1, 1, 1};
      const std::array<std::size_t, 7> add{0, 0, 2 * l, 0, l, 2 * l, 3 * l};
      for (std::size_t row = 0; row < 7; ++row)
      {
        for (std::size_t j = 0; j < l; ++j)
        {
          const std::size_t e = (mul[row] * j + add[row]) % n;
          const double a = -2.0 * M_PI * static_cast<double>(e) / static_cast<double>(n);
          tw8[row * l + j] = {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
        }
      }
    }

    const auto tw_l = radix2_twiddles(l);
    const auto tw_2l = radix2_twiddles(2 * l);
    const auto tw_4l = radix2_twiddles(4 * l);

    for (const auto arch : simd::supported_archs())
    {
      (void)simd::select_arch(arch);
      for (const bool inverse : {false, true})
      {
        aligned_buffer_t<std::complex<float>> three(n);
        std::copy_n(seed.data(), n, three.data());
        simd::fft_radix2_stage(three.data(), tw_l.data(), n, l, inverse);
        simd::fft_radix2_stage(three.data(), tw_2l.data(), n, 2 * l, inverse);
        simd::fft_radix2_stage(three.data(), tw_4l.data(), n, 4 * l, inverse);

        aligned_buffer_t<std::complex<float>> fused(n);
        std::copy_n(seed.data(), n, fused.data());
        simd::fft_radix8_stage(fused.data(), tw8.data(), n, l, inverse);

        for (std::size_t i = 0; i < n; ++i)
        {
          INFO("l=" << l << " arch=" << simd::to_string(arch) << " inverse=" << inverse << " i=" << i);
          REQUIRE_THAT(fused[i].real(), WithinAbs(three[i].real(), 2e-4f));
          REQUIRE_THAT(fused[i].imag(), WithinAbs(three[i].imag(), 2e-4f));
        }
      }
    }
    (void)simd::reset_arch();
  }
}
