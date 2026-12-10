// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Reference-library comparison benchmark.
//
// Measuring this library against itself says only whether a change helped.
// Whether the result is any good is a question about other people's code, so
// this benchmark puts sigcpp next to the established implementations on the
// same sizes, in the same harness, with the same timing method -- and, where a
// reference is available, checks the two agree numerically before reporting a
// speed at all. A fast wrong transform is not a result.
//
// Every reference is optional and detected at configure time. With none of
// them present this still builds and runs, reporting sigcpp alone and naming
// what was missing, so it is always buildable from a fresh clone:
//
//   cmake -B build -DSIGCPP_BENCH_REFERENCE=ON
//
//   FFTW 3        libfftw3f + fftw3.h          ESTIMATE and MEASURE planning
//   pocketfft     pocketfft_hdronly.h          header only
//   liquid-dsp    libliquid + liquid/liquid.h  resampler comparison
//
// The size list is deliberately awkward. Benchmarking only powers of two
// hides exactly the cases a mixed-radix implementation gets wrong: lengths
// whose largest factor is 7, 11 or 13, primes that fall back to Bluestein,
// 63 * 2^k, and the odd LTE block sizes.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "sig/sig.hpp"

#if SIGCPP_HAVE_FFTW
#include <fftw3.h>
#endif

#if SIGCPP_HAVE_POCKETFFT
// pocketfft defaults POCKETFFT_CACHE_SIZE to 0, which rebuilds the twiddle
// plan on every c2c call. Timing that against sigcpp's and FFTW's reused plans
// made pocketfft look 6 to 9x slower than it is; this compares transforms.
#define POCKETFFT_CACHE_SIZE 10
#include "pocketfft_hdronly.h"
#endif

#if SIGCPP_HAVE_LIQUID
#include <liquid/liquid.h>
#endif

using namespace sig;

namespace
{

// Best of several timed runs rather than a mean: the distribution's left edge
// is the measurement, and everything above it is interference from the rest of
// the machine. A single run of a short transform can be off by 3x.
template <typename Fn>
auto best_us(Fn&& fn, std::size_t work) noexcept -> double
{
  const int reps = std::max(3, static_cast<int>(2.0e7 / (static_cast<double>(work) * 12.0)));
  double best = 1e30;
  for (int round = 0; round < 5; ++round)
  {
    for (int warm = 0; warm < 3; ++warm)
    {
      fn();
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i)
    {
      fn();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double>(t1 - t0).count() * 1e6 / reps;
    best = std::min(best, us);
  }
  return best;
}

// How a length will be routed, which is what the comparison is really about.
auto size_kind(std::size_t n) -> const char*
{
  const auto smooth_to = [n](std::size_t limit)
  {
    std::size_t m = n;
    for (const std::size_t p : {2U, 3U, 5U, 7U, 11U, 13U})
    {
      if (p > limit)
      {
        break;
      }
      while (m % p == 0)
      {
        m /= p;
      }
    }
    return m == 1;
  };
  if ((n & (n - 1)) == 0)
  {
    return "pow2";
  }
  if (smooth_to(5))
  {
    return "5-smooth";
  }
  if (smooth_to(13))
  {
    return "7-13-smooth";
  }
  for (std::size_t d = 2; d * d <= n; ++d)
  {
    if (n % d == 0)
    {
      return "composite";
    }
  }
  return "prime";
}

#if SIGCPP_HAVE_FFTW || SIGCPP_HAVE_POCKETFFT
// Only an FFT reference gives anything to compare against.
auto max_rel_error(
    std::span<const std::complex<float>> a,
    std::span<const std::complex<float>> b) -> double
{
  double err = 0.0;
  double scale = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i)
  {
    err = std::max(err, static_cast<double>(std::abs(a[i] - b[i])));
    scale = std::max(scale, static_cast<double>(std::abs(a[i])));
  }
  return scale > 0.0 ? err / scale : err;
}
#endif

auto bench_fft() -> void
{
  // Powers of two, then the cases that actually separate implementations.
  const std::vector<std::size_t> sizes = {
      64,   256,  512,  1024, 4096, 16384, 65536,  // powers of two
      240,  1200, 3840, 7500,                      // 5-smooth
      1400, 3584, 2016, 6300,                      // a factor of 7
      1408, 2156, 1183,                            // factors of 11 and 13
      2016, 4032,                                  // 63 * 2^k
      1009, 2039, 4093,                            // primes: Bluestein
      1536, 6144,                                  // LTE block sizes
  };

  std::printf("\nFFT, forward, complex float, microseconds (lower is better)\n");
  std::printf("%-8s %-13s %10s", "N", "routing", "sigcpp");
#if SIGCPP_HAVE_FFTW
  std::printf(" %10s %10s", "fftw-est", "fftw-meas");
#endif
#if SIGCPP_HAVE_POCKETFFT
  std::printf(" %10s", "pocketfft");
#endif
  std::printf("   %s\n", "ratios vs sigcpp");
  std::printf("%s\n", std::string(100, '-').c_str());

  for (const std::size_t n : sizes)
  {
    fft_plan_t<float> plan;
    if (!plan.configure(n))
    {
      std::printf("%-8zu configure failed\n", n);
      continue;
    }
    aligned_buffer_t<std::complex<float>> in(n);
    aligned_buffer_t<std::complex<float>> out(n);
    prng_t rng(17);
    for (std::size_t i = 0; i < n; ++i)
    {
      in[i] = rng.complex_normal_unit<float>();
    }

    const double t_sig = best_us([&] { (void)plan.forward(in.span(), out.span()); }, n);
    std::printf("%-8zu %-13s %10.3f", n, size_kind(n), t_sig);

    double worst_err = 0.0;

#if SIGCPP_HAVE_FFTW
    auto* fin = static_cast<fftwf_complex*>(fftwf_malloc(sizeof(fftwf_complex) * n));
    auto* fout = static_cast<fftwf_complex*>(fftwf_malloc(sizeof(fftwf_complex) * n));
    const auto load_fftw_input = [&]
    {
      for (std::size_t i = 0; i < n; ++i)
      {
        fin[i][0] = in[i].real();
        fin[i][1] = in[i].imag();
      }
    };

    load_fftw_input();
    fftwf_plan pe = fftwf_plan_dft_1d(static_cast<int>(n), fin, fout, FFTW_FORWARD, FFTW_ESTIMATE);
    load_fftw_input();
    const double t_est = best_us([&] { fftwf_execute(pe); }, n);

    // FFTW is the oracle here, not just the competitor.
    {
      std::vector<std::complex<float>> ref(n);
      for (std::size_t i = 0; i < n; ++i)
      {
        ref[i] = {fout[i][0], fout[i][1]};
      }
      worst_err = std::max(worst_err, max_rel_error(out.span(), ref));
    }
    fftwf_destroy_plan(pe);

    // MEASURE times candidate plans, so it must be built before the input is
    // reloaded for timing: planning overwrites the arrays.
    fftwf_plan pm = fftwf_plan_dft_1d(static_cast<int>(n), fin, fout, FFTW_FORWARD, FFTW_MEASURE);
    load_fftw_input();
    const double t_meas = best_us([&] { fftwf_execute(pm); }, n);
    fftwf_destroy_plan(pm);
    fftwf_free(fin);
    fftwf_free(fout);
    std::printf(" %10.3f %10.3f", t_est, t_meas);
#endif

#if SIGCPP_HAVE_POCKETFFT
    std::vector<std::complex<float>> pin(n);
    std::vector<std::complex<float>> pout(n);
    for (std::size_t i = 0; i < n; ++i)
    {
      pin[i] = in[i];
    }
    const pocketfft::shape_t shape{n};
    const pocketfft::stride_t stride{static_cast<std::ptrdiff_t>(sizeof(std::complex<float>))};
    const double t_pf = best_us(
        [&]
        {
          pocketfft::c2c(shape, stride, stride, pocketfft::shape_t{0}, pocketfft::FORWARD, pin.data(),
                         pout.data(), 1.0F);
        },
        n);
    worst_err = std::max(worst_err, max_rel_error(out.span(), pout));
    std::printf(" %10.3f", t_pf);
#endif

    std::printf("   ");
#if SIGCPP_HAVE_FFTW
    std::printf("est %.2fx meas %.2fx ", t_est / t_sig, t_meas / t_sig);
#endif
#if SIGCPP_HAVE_POCKETFFT
    std::printf("pfft %.2fx ", t_pf / t_sig);
#endif
    // A speed is only reported alongside the agreement check that earns it.
    if (worst_err > 1e-4)
    {
      std::printf(" DISAGREES rel=%.2e", worst_err);
    }
    std::printf("\n");
  }

#if !SIGCPP_HAVE_FFTW && !SIGCPP_HAVE_POCKETFFT
  std::printf("\n  (no reference FFT found: install libfftw3-dev, or point\n"
              "   -DPOCKETFFT_INCLUDE_DIR at a pocketfft checkout)\n");
#endif
}

auto bench_resampler() -> void
{
#if SIGCPP_HAVE_LIQUID
  // Two liquid objects, because they are not the same algorithm. msresamp is a
  // multi-stage halfband cascade, which is cheaper than any arbitrary
  // resampler can be at ratios near a power of two and is the right choice
  // there; resamp is liquid's arbitrary polyphase resampler, and is what
  // sigcpp's arbitrary_resampler_t is actually comparable to. Reporting only
  // the msresamp column would say sigcpp is slow when what it really shows is
  // that sigcpp has no fixed-ratio path.
  std::printf("\nArbitrary-ratio resampler, complex float, microseconds for 65536 input samples\n");
  std::printf("%-10s %10s %10s %10s %9s %9s\n", "ratio", "sigcpp", "liq-resamp", "liq-msres", "vs resamp", "vs msres");
  std::printf("%s\n", std::string(64, '-').c_str());

  constexpr std::size_t IN_LEN = 65536;
  for (const float rate : {0.5F, 1.0F / 3.0F, 1.5F, 2.0F, 1.2345F})
  {
    aligned_buffer_t<std::complex<float>> in(IN_LEN);
    prng_t rng(23);
    for (std::size_t i = 0; i < IN_LEN; ++i)
    {
      in[i] = rng.complex_normal_unit<float>();
    }
    const std::size_t out_cap = static_cast<std::size_t>(static_cast<double>(IN_LEN) * rate) + 64;
    aligned_buffer_t<std::complex<float>> out(out_cap);

    // Both sides are asked for the same 60 dB stopband. sigcpp's default is 80,
    // and leaving it there would have measured the extra filter length rather
    // than the implementation -- the same equal-quality rule the FEC rows use.
    constexpr double STOPBAND_DB = 60.0;
    arbitrary_resampler_t<std::complex<float>> rs;
    if (!rs.configure(static_cast<double>(rate), 16, 64, STOPBAND_DB))
    {
      std::printf("%-12.4f configure failed\n", static_cast<double>(rate));
      continue;
    }
    const double t_sig = best_us([&] { (void)rs.process(in.span(), out.span()); }, IN_LEN);

    std::vector<liquid_float_complex> lin(IN_LEN);
    std::vector<liquid_float_complex> lout(out_cap);
    for (std::size_t i = 0; i < IN_LEN; ++i)
    {
      lin[i] = {in[i].real(), in[i].imag()};
    }

    // Matched to sigcpp: 64 arms, and a semi-length of 8 symbols gives
    // 2*8*64+1 = 1025 prototype taps against sigcpp's 16 * 64 = 1024.
    resamp_crcf ar = resamp_crcf_create(rate, 8, 0.45F * std::min(1.0F, rate),
                                        static_cast<float>(STOPBAND_DB), 64);
    unsigned int ar_out = 0;
    const double t_ar = best_us(
        [&] { resamp_crcf_execute_block(ar, lin.data(), static_cast<unsigned>(IN_LEN), lout.data(), &ar_out); },
        IN_LEN);
    resamp_crcf_destroy(ar);

    msresamp_crcf ms = msresamp_crcf_create(rate, static_cast<float>(STOPBAND_DB));
    unsigned int produced = 0;
    const double t_liq = best_us(
        [&] { msresamp_crcf_execute(ms, lin.data(), static_cast<unsigned>(IN_LEN), lout.data(), &produced); },
        IN_LEN);
    msresamp_crcf_destroy(ms);

    std::printf("%-10.4f %10.2f %10.2f %10.2f %8.2fx %8.2fx\n", static_cast<double>(rate), t_sig, t_ar,
                t_liq, t_ar / t_sig, t_liq / t_sig);
  }
#else
  std::printf("\n  (liquid-dsp not found: install libliquid-dev for the resampler comparison)\n");
#endif
}

}  // namespace

auto main() -> int
{
  std::printf("sigcpp reference comparison\n");
  std::printf("references compiled in:");
#if SIGCPP_HAVE_FFTW
  std::printf(" fftw3");
#endif
#if SIGCPP_HAVE_POCKETFFT
  std::printf(" pocketfft");
#endif
#if SIGCPP_HAVE_LIQUID
  std::printf(" liquid");
#endif
#if !SIGCPP_HAVE_FFTW && !SIGCPP_HAVE_POCKETFFT && !SIGCPP_HAVE_LIQUID
  std::printf(" none");
#endif
  std::printf("\nactive ISA: %s\n", simd::to_string(simd::active_arch()).data());

  bench_fft();
  bench_resampler();
  return 0;
}
