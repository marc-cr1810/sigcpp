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
//   liquid-dsp    libliquid + liquid/liquid.h  resampler, every block with a
//                                              liquid counterpart, whole chains
//   turbofec      libturbofec + turbofec/*.h   turbo and Viterbi
//
// The block and chain sections live in bench_ref_blocks.cpp and
// bench_ref_chains.cpp; docs/benchmarks.md records a full run.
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
#include <random>
#include <string>
#include <vector>

#include "sig/sig.hpp"
#include "bench_ref_common.hpp"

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

#if SIGCPP_HAVE_TURBOFEC
extern "C" {
#include <turbofec/turbo.h>
}
#endif

using namespace sig;
using sig_bench::best_us;
using sig_bench::max_rel_error;
using sig_bench::spin_up_clock;

namespace
{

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
  std::printf("+8B: input and output 8 bytes off a 64-byte boundary, as a sub-span of a\n"
              "larger capture or a std::vector gives (FFTW planned with FFTW_UNALIGNED)\n");
  std::printf("%-8s %-13s %10s %10s", "N", "size class", "sigcpp", "sig +8B");
#if SIGCPP_HAVE_FFTW
  std::printf(" %10s %10s %10s", "fftw-est", "fftw-meas", "meas +8B");
#endif
#if SIGCPP_HAVE_POCKETFFT
  std::printf(" %10s", "pocketfft");
#endif
  std::printf("   %s\n", "ratios vs sigcpp");
  std::printf("%s\n", std::string(130, '-').c_str());

  for (const std::size_t n : sizes)
  {
    fft_plan_t<float> plan;
    if (!plan.configure(n))
    {
      std::printf("%-8zu configure failed\n", n);
      continue;
    }
    aligned_buffer_t<std::complex<float>> in(n + 1);
    aligned_buffer_t<std::complex<float>> out(n + 1);
    prng_t rng(17);
    for (std::size_t i = 0; i < n + 1; ++i)
    {
      in[i] = rng.complex_normal_unit<float>();
    }
    const std::span<const std::complex<float>> in_a(in.data(), n);
    const std::span<std::complex<float>> out_a(out.data(), n);
    const std::span<const std::complex<float>> in_m(in.data() + 1, n);
    const std::span<std::complex<float>> out_m(out.data() + 1, n);

    const double t_sig_m = best_us([&] { (void)plan.forward(in_m, out_m); }, n);
    const double t_sig = best_us([&] { (void)plan.forward(in_a, out_a); }, n);
    std::printf("%-8zu %-13s %10.3f %10.3f", n, size_kind(n), t_sig, t_sig_m);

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
      worst_err = std::max(worst_err, max_rel_error(out_a, ref));
    }
    fftwf_destroy_plan(pe);

    // MEASURE times candidate plans, so it must be built before the input is
    // reloaded for timing: planning overwrites the arrays.
    fftwf_plan pm = fftwf_plan_dft_1d(static_cast<int>(n), fin, fout, FFTW_FORWARD, FFTW_MEASURE);
    load_fftw_input();
    const double t_meas = best_us([&] { fftwf_execute(pm); }, n);
    fftwf_destroy_plan(pm);

    // The same transform 8 bytes off alignment, which FFTW only accepts from
    // a plan made for it.
    auto* fin_big = static_cast<fftwf_complex*>(fftwf_malloc(sizeof(fftwf_complex) * (n + 1)));
    auto* fout_big = static_cast<fftwf_complex*>(fftwf_malloc(sizeof(fftwf_complex) * (n + 1)));
    fftwf_plan pu = fftwf_plan_dft_1d(
        static_cast<int>(n), fin_big + 1, fout_big + 1, FFTW_FORWARD, FFTW_MEASURE | FFTW_UNALIGNED);
    for (std::size_t i = 0; i < n; ++i)
    {
      fin_big[i + 1][0] = in[i].real();
      fin_big[i + 1][1] = in[i].imag();
    }
    const double t_meas_m = best_us([&] { fftwf_execute(pu); }, n);
    fftwf_destroy_plan(pu);
    fftwf_free(fin_big);
    fftwf_free(fout_big);
    fftwf_free(fin);
    fftwf_free(fout);
    std::printf(" %10.3f %10.3f %10.3f", t_est, t_meas, t_meas_m);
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
    worst_err = std::max(worst_err, max_rel_error(out_a, pout));
    std::printf(" %10.3f", t_pf);
#endif

    std::printf("   ");
#if SIGCPP_HAVE_FFTW
    std::printf("est %.2fx meas %.2fx +8B %.2fx ", t_est / t_sig, t_meas / t_sig, t_meas_m / t_sig_m);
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
  std::printf("%-9s %9s %9s %9s %10s %9s %9s\n", "ratio", "sig-arb", "sig-near", "sig-fixed", "liq-resamp",
              "liq-msres", "arb/liq");
  std::printf("%s\n", std::string(78, '-').c_str());

  constexpr std::size_t IN_LEN = 65536;
  // Each rate carries the L/M it really is, so the fixed-ratio classes can be
  // measured on it. 1.2345 has no small rational form, which is exactly when
  // arbitrary_resampler_t is the right tool and the fixed-ratio column is blank.
  struct ratio_t
  {
    float rate;
    std::size_t l;
    std::size_t m;
  };
  for (const auto [rate, rl, rm] : {ratio_t{0.5F, 1, 2}, ratio_t{1.0F / 3.0F, 1, 3}, ratio_t{1.5F, 3, 2},
                                    ratio_t{2.0F, 2, 1}, ratio_t{1.2345F, 0, 0}})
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
    const double t_sig = best_us([&] { rs.reset(); (void)rs.process(in.span(), out.span()); }, IN_LEN);

    // The nearest-arm mode: one dot product per output instead of two. Listed
    // beside the interpolated one because it is not the same output -- it has
    // the accuracy the arm count alone gives, so this column is a cost/accuracy
    // choice and not a faster way to compute the same thing.
    rs.set_arm_blend(arm_blend_e::nearest);
    const double t_near = best_us([&] { rs.reset(); (void)rs.process(in.span(), out.span()); }, IN_LEN);
    rs.set_arm_blend(arm_blend_e::interpolated);

    std::vector<liquid_float_complex> lin(IN_LEN);
    std::vector<liquid_float_complex> lout(out_cap);
    for (std::size_t i = 0; i < IN_LEN; ++i)
    {
      lin[i] = {in[i].real(), in[i].imag()};
    }

    // The fixed-ratio classes. polyphase_resampler_t evaluates one arm dot per
    // output where the arbitrary resampler evaluates two, blending adjacent
    // arms so set_rate stays smooth; halfband_interpolator_t goes further at
    // ratio 2, where one of the two arms is a scaled delay. Choosing the right
    // one of these is the difference the earlier single-column table hid.
    double t_fixed = 0.0;
    if (rl != 0)
    {
      if (rl == 2 && rm == 1)
      {
        halfband_interpolator_t<std::complex<float>> hbi;
        if (hbi.configure(16, STOPBAND_DB))
        {
          t_fixed = best_us([&] { hbi.reset(); (void)hbi.process(in.span(), out.span()); }, IN_LEN);
        }
      }
      else
      {
        polyphase_resampler_t<std::complex<float>> pp;
        if (pp.configure(rl, rm, 16, STOPBAND_DB))
        {
          t_fixed = best_us([&] { pp.reset(); (void)pp.process(in.span(), out.span()); }, IN_LEN);
        }
      }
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

    // The ratios compare liquid against whichever sigcpp class suits the rate,
    // which is the only comparison that says anything about the libraries.
    // liquid's resamp interpolates between arms too -- (1 - mu) * y0 + mu * y1 --
    // so sig-arb against liq-resamp is the like-for-like ratio. sig-near is not
    // part of it: it computes a less accurate output.
    char fixed_cell[16];
    if (t_fixed > 0.0)
    {
      std::snprintf(fixed_cell, sizeof fixed_cell, "%9.2f", t_fixed);
    }
    else
    {
      std::snprintf(fixed_cell, sizeof fixed_cell, "%9s", "-");
    }
    std::printf("%-9.4f %9.2f %9.2f %s %10.2f %9.2f %8.2fx\n", static_cast<double>(rate), t_sig, t_near, fixed_cell,
                t_ar, t_liq, t_ar / t_sig);
  }
#else
  std::printf("\n  (liquid-dsp not found: install libliquid-dev for the resampler comparison)\n");
#endif
}

// Turbo decoding against turbofec.
//
// This is the only comparison here that checks correctness against an
// independent implementation rather than against sigcpp itself. Every turbo
// test in the suite encodes and decodes with the same library, which cannot
// catch a wrong-but-self-consistent QPP interleaver: pi(i) = (f1*i + f2*i^2)
// mod K is a bijection whenever gcd(f1, K) = 1 and every prime factor of K
// divides f2, so a wrong (f1, f2) pair round-trips perfectly and still fails
// to interoperate with any real network. Agreeing with turbofec's encoder on
// every LTE block size is what rules that out.
auto bench_turbo() -> void
{
#if SIGCPP_HAVE_TURBOFEC
  std::printf("\nLTE turbo encoder vs turbofec, all 188 block sizes\n");

  std::size_t checked = 0;
  std::size_t agreed = 0;
  std::size_t first_bad = 0;
  for (std::size_t k = 40; k <= 6144; ++k)
  {
    turbo_encoder_t enc;
    if (!enc.configure_lte(k))
    {
      continue;  // not one of the 188 valid sizes
    }
    ++checked;

    std::mt19937_64 rng(0xC0DEu + k);
    aligned_buffer_t<uint8_t> info(k);
    for (std::size_t i = 0; i < k; ++i)
    {
      info[i] = static_cast<uint8_t>(rng() & 1U);
    }

    aligned_buffer_t<uint8_t> coded(3 * k + 12);
    if (!enc.encode(info.span(), coded.span()))
    {
      continue;
    }

    std::vector<uint8_t> tin(info.data(), info.data() + k);
    std::vector<uint8_t> d0(k + 4), d1(k + 4), d2(k + 4);
    const lte_turbo_code tc{2, 4, static_cast<int>(k), 013, 015};
    lte_turbo_encode(&tc, tin.data(), d0.data(), d1.data(), d2.data());

    bool same = true;
    for (std::size_t i = 0; i < k && same; ++i)
    {
      same = (coded[3 * i + 0] == d0[i]) && (coded[3 * i + 1] == d1[i]) && (coded[3 * i + 2] == d2[i]);
    }
    // The 12 termination bits, distributed over the three streams as
    // 36.212 5.1.3.2.2 prescribes. sigcpp stores them as
    // [x_K, z_K, x_K+1, z_K+1, x_K+2, z_K+2] per constituent encoder.
    const uint8_t* t1 = &coded[3 * k];
    const uint8_t* t2 = &coded[3 * k + 6];
    const std::array<uint8_t, 4> e0{t1[0], t1[3], t2[0], t2[3]};
    const std::array<uint8_t, 4> e1{t1[1], t1[4], t2[1], t2[4]};
    const std::array<uint8_t, 4> e2{t1[2], t1[5], t2[2], t2[5]};
    for (std::size_t t = 0; t < 4 && same; ++t)
    {
      same = (e0[t] == d0[k + t]) && (e1[t] == d1[k + t]) && (e2[t] == d2[k + t]);
    }

    if (same)
    {
      ++agreed;
    }
    else if (first_bad == 0)
    {
      first_bad = k;
    }
  }

  if (agreed == checked)
  {
    std::printf("  %zu/%zu sizes agree bit-for-bit, payload and all 12 tail bits\n", agreed, checked);
  }
  else
  {
    std::printf("  DISAGREES: %zu/%zu agree, first failure at K=%zu\n", agreed, checked, first_bad);
  }

  // Equal-quality decode comparison. Speed is only meaningful beside the error
  // rate it was achieved at, so both are reported; the representations differ
  // by design (turbofec int8, sigcpp float and int16) and that is the point.
  constexpr std::size_t FRAMES = 1024;
  constexpr std::size_t ITERS = 6;
  for (const std::size_t K : {std::size_t{1408}, std::size_t{6144}})
  {
  std::printf("\nLTE turbo decoder, K=%zu, %zu iterations, %zu frames per point\n", K, ITERS, FRAMES);
  std::printf("%-23s %7s %10s %10s %10s %10s\n", "decoder", "Eb/N0", "us/frame", "Mbps", "BER", "BLER");
  std::printf("%s\n", std::string(74, '-').c_str());

  // Swept rather than taken at one point. At 1.0 dB all three decoders are
  // error-free and at -0.5 dB all three fail, so a speed table at either says
  // nothing about quality. These points bracket the waterfall, where the two
  // implementations' thresholds actually separate.
  for (const double EBNO_DB : {0.25, 0.5, 0.75, 1.0, 1.25})
  {

  turbo_encoder_t enc;
  if (!enc.configure_lte(K))
  {
    std::printf("  encoder configure failed\n");
    break;
  }
  const std::size_t n_coded = 3 * K + 12;
  const double rate = static_cast<double>(K) / static_cast<double>(n_coded);
  const double esno = std::pow(10.0, EBNO_DB / 10.0) * rate;
  const double sigma = std::sqrt(1.0 / (2.0 * esno));

  std::vector<std::vector<uint8_t>> info(FRAMES, std::vector<uint8_t>(K));
  std::vector<std::vector<float>> llr(FRAMES, std::vector<float>(n_coded));
  std::mt19937_64 rng(0xBE57u);
  std::normal_distribution<double> gauss(0.0, sigma);
  for (std::size_t f = 0; f < FRAMES; ++f)
  {
    for (std::size_t i = 0; i < K; ++i)
    {
      info[f][i] = static_cast<uint8_t>(rng() & 1U);
    }
    aligned_buffer_t<uint8_t> coded(n_coded);
    (void)enc.encode(std::span<const uint8_t>(info[f]), coded.span());
    for (std::size_t i = 0; i < n_coded; ++i)
    {
      // BPSK: bit 0 -> +1. Channel LLR log(P0/P1) = 2y/sigma^2, so a positive
      // LLR means bit 0 -- sigcpp's convention. turbofec's is the opposite
      // sign, which is applied where its buffers are filled.
      const double y = (coded[i] != 0 ? -1.0 : 1.0) + gauss(rng);
      llr[f][i] = static_cast<float>(2.0 * y / (sigma * sigma));
    }
  }

  const auto report = [&](const char* name, double us, std::size_t bit_err, std::size_t blk_err)
  {
    const double mbps = static_cast<double>(K) / us;
    std::printf("%-23s %7.2f %10.1f %10.2f %10.2e %10.2e\n", name, EBNO_DB, us, mbps,
                static_cast<double>(bit_err) / static_cast<double>(K * FRAMES),
                static_cast<double>(blk_err) / static_cast<double>(FRAMES));
  };

  // sigcpp, single frame, float.
  {
    turbo_decoder_t dec;
    if (!dec.configure_lte(K))
    {
      std::printf("  decoder configure failed\n");
      break;
    }
    aligned_buffer_t<uint8_t> out(K);
    std::size_t be = 0;
    std::size_t fe = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t f = 0; f < FRAMES; ++f)
    {
      (void)dec.decode(std::span<const float>(llr[f]), out.span(), ITERS);
      std::size_t e = 0;
      for (std::size_t i = 0; i < K; ++i)
      {
        e += (out[i] != info[f][i]) ? 1U : 0U;
      }
      be += e;
      fe += (e != 0) ? 1U : 0U;
    }
    const auto t1 = std::chrono::steady_clock::now();
    report("sigcpp f32 (1 frame)",
           std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(FRAMES), be, fe);
  }

  // sigcpp, single frame, float, exact Log-MAP: the best this decoder does.
  {
    turbo_decoder_t dec;
    if (!dec.configure_lte(K))
    {
      std::printf("  decoder configure failed\n");
      break;
    }
    aligned_buffer_t<uint8_t> out(K);
    std::size_t be = 0;
    std::size_t fe = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t f = 0; f < FRAMES; ++f)
    {
      (void)dec.decode(std::span<const float>(llr[f]), out.span(), ITERS, sig::log_map_e::exact);
      std::size_t e = 0;
      for (std::size_t i = 0; i < K; ++i)
      {
        e += (out[i] != info[f][i]) ? 1U : 0U;
      }
      be += e;
      fe += (e != 0) ? 1U : 0U;
    }
    const auto t1 = std::chrono::steady_clock::now();
    report("sigcpp f32 exact",
           std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(FRAMES), be, fe);
  }

  // sigcpp, 16 frames per batch, int16.
  {
    turbo_decoder_t dec;
    if (!dec.configure_lte(K, sig::batch_e::enabled))
    {
      std::printf("  batch decoder configure failed\n");
    }
    else
    {
      constexpr std::size_t B = 16;
      aligned_buffer_t<uint8_t> out(B * K);
      std::vector<float> packed(B * n_coded);
      std::size_t be = 0;
      std::size_t fe = 0;
      const auto t0 = std::chrono::steady_clock::now();
      for (std::size_t f0 = 0; f0 + B <= FRAMES; f0 += B)
      {
        for (std::size_t b = 0; b < B; ++b)
        {
          std::copy(llr[f0 + b].begin(), llr[f0 + b].end(), packed.begin() + static_cast<std::ptrdiff_t>(b * n_coded));
        }
        (void)dec.decode_batch_i16(std::span<const float>(packed), out.span(), B, ITERS);
        for (std::size_t b = 0; b < B; ++b)
        {
          std::size_t e = 0;
          for (std::size_t i = 0; i < K; ++i)
          {
            e += (out[b * K + i] != info[f0 + b][i]) ? 1U : 0U;
          }
          be += e;
          fe += (e != 0) ? 1U : 0U;
        }
      }
      const auto t1 = std::chrono::steady_clock::now();
      report("sigcpp i16 (16 frames)",
             std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(FRAMES), be, fe);
    }
  }

  // sigcpp, single frame decoded as 16 windows in the 16 lanes. This is the
  // like-for-like comparison against turbofec: one frame in, one frame out, no
  // batching assumed.
  {
    turbo_decoder_t dec;
    if (!dec.configure_lte(K, sig::batch_e::enabled) || !dec.windowing_available())
    {
      std::printf("  windowed decoder unavailable\n");
    }
    else
    {
      aligned_buffer_t<uint8_t> out(K);
      std::size_t be = 0;
      std::size_t fe = 0;
      const auto t0 = std::chrono::steady_clock::now();
      for (std::size_t f = 0; f < FRAMES; ++f)
      {
        (void)dec.decode_windowed(std::span<const float>(llr[f]), out.span(), ITERS);
        std::size_t e = 0;
        for (std::size_t i = 0; i < K; ++i)
        {
          e += (out[i] != info[f][i]) ? 1U : 0U;
        }
        be += e;
        fe += (e != 0) ? 1U : 0U;
      }
      const auto t1 = std::chrono::steady_clock::now();
      report("sigcpp i16 (16 windows)",
             std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(FRAMES), be, fe);
    }
  }

  // turbofec, single frame, int8. Fed from the same channel, with its own sign
  // convention (positive = bit 1) and its own amplitude scale.
  {
    tdecoder* td = alloc_tdec();
    std::vector<int8_t> d0(K + 4);
    std::vector<int8_t> d1(K + 4);
    std::vector<int8_t> d2(K + 4);
    std::vector<uint8_t> out(K);
    std::size_t be = 0;
    std::size_t fe = 0;
    // turbofec's own test pipeline emits soft bits as received symbols at
    // amplitude 32 (its DEFAULT_AMP), not as LLRs. Since LLR = 2y/sigma^2, the
    // symbol is y = LLR * sigma^2 / 2, so scaling by 16 * sigma^2 puts a
    // noiseless bit at +-32 exactly as its tests do -- giving it the int8
    // resolution it was tuned for instead of an arbitrary fraction of it. The
    // sign flips because positive means bit 1 there and bit 0 here. Max-log-MAP
    // is scale invariant, so this sets resolution, not the decision rule.
    const float tf_scale = -16.0F * static_cast<float>(sigma * sigma);
    const auto q = [tf_scale](float v)
    { return static_cast<int8_t>(std::clamp(v * tf_scale, -127.0F, 127.0F)); };
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t f = 0; f < FRAMES; ++f)
    {
      for (std::size_t i = 0; i < K; ++i)
      {
        d0[i] = q(llr[f][3 * i + 0]);
        d1[i] = q(llr[f][3 * i + 1]);
        d2[i] = q(llr[f][3 * i + 2]);
      }
      const float* t1p = &llr[f][3 * K];
      const float* t2p = &llr[f][3 * K + 6];
      const std::array<float, 4> e0{t1p[0], t1p[3], t2p[0], t2p[3]};
      const std::array<float, 4> e1{t1p[1], t1p[4], t2p[1], t2p[4]};
      const std::array<float, 4> e2{t1p[2], t1p[5], t2p[2], t2p[5]};
      for (std::size_t t = 0; t < 4; ++t)
      {
        d0[K + t] = q(e0[t]);
        d1[K + t] = q(e1[t]);
        d2[K + t] = q(e2[t]);
      }
      lte_turbo_decode_unpack(td, static_cast<int>(K), static_cast<int>(ITERS), out.data(), d0.data(), d1.data(),
                              d2.data());
      std::size_t e = 0;
      for (std::size_t i = 0; i < K; ++i)
      {
        e += (out[i] != info[f][i]) ? 1U : 0U;
      }
      be += e;
      fe += (e != 0) ? 1U : 0U;
    }
    const auto t1 = std::chrono::steady_clock::now();
    free_tdec(td);
    report("turbofec i8 (1 frame)",
           std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(FRAMES), be, fe);
  }
  std::printf("\n");
  }
  }
#else
  std::printf("\n  (turbofec not found: point -DTURBOFEC_INCLUDE_DIR and -DTURBOFEC_LIBRARY at a checkout\n");
  std::printf("   to compare the turbo encoder and decoder against an independent implementation)\n");
#endif
}

}  // namespace

// Sections can be named on the command line, in any order; with none, all
// of them run. The turbo section alone takes about a minute, so picking
// sections is the normal way to iterate on one comparison.
auto main(int argc, char** argv) -> int
{
  const auto wanted = [&](const char* name)
  {
    if (argc < 2)
    {
      return true;
    }
    for (int i = 1; i < argc; ++i)
    {
      if (std::string(argv[i]) == name)
      {
        return true;
      }
    }
    return false;
  };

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
#if SIGCPP_HAVE_TURBOFEC
  std::printf(" turbofec");
#endif
#if !SIGCPP_HAVE_FFTW && !SIGCPP_HAVE_POCKETFFT && !SIGCPP_HAVE_LIQUID && !SIGCPP_HAVE_TURBOFEC
  std::printf(" none");
#endif
  std::printf("\nactive ISA: %s\n", simd::to_string(simd::active_arch()).data());
  std::printf("sections: fft resampler blocks chains turbo (name any to run only those)\n");

  spin_up_clock();
  if (wanted("fft"))
  {
    bench_fft();
  }
  if (wanted("resampler"))
  {
    bench_resampler();
  }
  if (wanted("blocks"))
  {
    sig_bench::bench_blocks();
  }
  if (wanted("chains"))
  {
    sig_bench::bench_chains();
  }
  if (wanted("turbo"))
  {
    bench_turbo();
  }
  return 0;
}
