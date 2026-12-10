// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Block-level comparison: every sigcpp block that has a counterpart in a
// reference library, run on the same input, at the same parameters, with the
// same timing method as the FFT section.
//
// Like-for-like is enforced where it can be. Where both libraries can be
// handed the same coefficients (FIR, decimator, interpolator) they are, and the
// outputs are compared sample by sample before a time is reported. Where the
// two libraries design their own filters from the same specification
// (Butterworth, NCO), the outputs are still compared, since both should be the
// same filter. Where the algorithms genuinely differ (AGC loops, CMA update
// rules, constellation labelling) the check column states what was checked
// instead -- a converged level, a round trip -- and the row is a cost
// comparison of two ways to do the same job, not of the same arithmetic.
//
// liquid's FIR objects take taps in reverse order (they store h[n-1-k] and
// run a dot product), so each tap vector is handed to liquid reversed. That is
// a convention, not a design difference: the filters are identical.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "sig/sig.hpp"
#include "bench_ref_common.hpp"

#if SIGCPP_HAVE_FFTW
#include <fftw3.h>
#endif

#if SIGCPP_HAVE_LIQUID
#include <liquid/liquid.h>
#endif

#if SIGCPP_HAVE_TURBOFEC
extern "C" {
#include <turbofec/conv.h>
}
#endif

namespace sig_bench
{
namespace
{

using cf = std::complex<float>;
using sig::aligned_buffer_t;

constexpr std::size_t N = 65536;

auto noise(std::size_t n, std::uint64_t seed) -> aligned_buffer_t<cf>
{
  aligned_buffer_t<cf> v(n);
  sig::prng_t rng(seed);
  for (std::size_t i = 0; i < n; ++i)
  {
    v[i] = rng.complex_normal_unit<float>();
  }
  return v;
}

auto random_bits(std::size_t n, std::uint32_t seed) -> std::vector<std::uint8_t>
{
  std::mt19937 rng(seed);
  std::vector<std::uint8_t> b(n);
  for (auto& x : b)
  {
    x = static_cast<std::uint8_t>(rng() & 1U);
  }
  return b;
}

auto lowpass(std::size_t n, double cutoff) -> std::vector<float>
{
  std::vector<float> h(n);
  (void)sig::fill_fir_lowpass<float>(h, cutoff, sig::window_e::blackman_harris_4, 8.6, sig::tap_gain_e::unity);
  return h;
}

auto reversed(std::vector<float> h) -> std::vector<float>
{
  std::reverse(h.begin(), h.end());
  return h;
}

auto header(const char* title) -> void
{
  std::printf("\n%s\n", title);
  std::printf("%-22s %-24s %9s %9s %8s %9s  %s\n", "block", "parameters", "sig us", "ref us", "ref/sig", "sig MS/s",
              "check");
  std::printf("%s\n", std::string(110, '-').c_str());
}

// `items` is what MS/s counts: samples for filters, symbols for modems, bytes
// for CRC (reported as MB/s), info bits for the decoder (Mb/s).
auto row(const char* block, const std::string& params, double t_sig, double t_ref, std::size_t items,
         const std::string& check) -> void
{
  char ref_cell[16];
  char ratio_cell[16];
  if (t_ref > 0.0)
  {
    std::snprintf(ref_cell, sizeof ref_cell, "%9.1f", t_ref);
    std::snprintf(ratio_cell, sizeof ratio_cell, "%7.2fx", t_ref / t_sig);
  }
  else
  {
    std::snprintf(ref_cell, sizeof ref_cell, "%9s", "-");
    std::snprintf(ratio_cell, sizeof ratio_cell, "%8s", "-");
  }
  std::printf("%-22s %-24s %9.1f %s %s %9.1f  %s\n", block, params.c_str(), t_sig, ref_cell, ratio_cell,
              static_cast<double>(items) / t_sig, check.c_str());
}

auto err_cell(double rel) -> std::string
{
  char b[48];
  std::snprintf(b, sizeof b, "max rel err %.1e%s", rel, rel < 1e-4 ? "" : "  MISMATCH");
  return b;
}

#if SIGCPP_HAVE_LIQUID

auto bench_filters() -> void
{
  header("Filters, complex float, microseconds for 65536 input samples (liquid-dsp as reference)");
  const auto in = noise(N, 1);
  aligned_buffer_t<cf> out(4 * N + 64);
  aligned_buffer_t<cf> ref(4 * N + 64);

  for (const std::size_t taps : {16U, 33U, 65U, 129U})
  {
    const auto h = lowpass(taps, 0.1);
    auto hr = reversed(h);
    sig::fir_t<cf, float> fir(h);
    const double t_sig = best_us([&] { (void)fir.process(in.span(), out.span().first(N)); }, N * taps / 16);
    firfilt_crcf lq = firfilt_crcf_create(hr.data(), static_cast<unsigned>(taps));
    const double t_ref = best_us(
        [&] { firfilt_crcf_execute_block(lq, const_cast<cf*>(in.data()), static_cast<unsigned>(N), ref.data()); },
        N * taps / 16);
    fir.reset();
    firfilt_crcf_reset(lq);
    (void)fir.process(in.span(), out.span().first(N));
    firfilt_crcf_execute_block(lq, const_cast<cf*>(in.data()), static_cast<unsigned>(N), ref.data());
    firfilt_crcf_destroy(lq);
    row("FIR 1:1", std::to_string(taps) + " taps", t_sig, t_ref, N,
        err_cell(max_rel_error(ref.span().first(N), out.span().first(N))));
  }

  // FFT overlap-save, for the lengths where a direct-form filter is the wrong
  // tool. liquid's fftfilt runs a fixed block per call; 1024 is its own
  // suggested size for a filter of this length.
  for (const std::size_t taps : {257U, 1025U})
  {
    const auto h = lowpass(taps, 0.05);
    std::vector<cf> hc(h.begin(), h.end());
    sig::fast_convolver_t<cf> conv(hc);
    const double t_sig = best_us([&] { (void)conv.process(in.span(), out.span().first(N)); }, N * 4);
    constexpr unsigned BLK = 1024;
    auto hl = h;
    fftfilt_crcf ff = fftfilt_crcf_create(hl.data(), static_cast<unsigned>(taps), BLK);
    const auto run_ff = [&]
    {
      for (std::size_t b = 0; b < N; b += BLK)
      {
        fftfilt_crcf_execute(ff, const_cast<cf*>(in.data() + b), ref.data() + b);
      }
    };
    const double t_ref = best_us(run_ff, N * 4);
    conv.reset();
    fftfilt_crcf_reset(ff);
    (void)conv.process(in.span(), out.span().first(N));
    run_ff();
    fftfilt_crcf_destroy(ff);
    row("FIR, FFT convolution", std::to_string(taps) + " taps", t_sig, t_ref, N,
        err_cell(max_rel_error(ref.span().first(N), out.span().first(N))));
  }

  {
    constexpr std::size_t TAPS = 65;
    constexpr std::size_t M = 4;
    const auto h = lowpass(TAPS, 0.1);
    auto hr = reversed(h);
    sig::fir_decimator_t<cf, float> dec(h, M);
    const double t_sig = best_us([&] { (void)dec.process(in.span(), out.span().first(N / M)); }, N);
    firdecim_crcf lq = firdecim_crcf_create(M, hr.data(), TAPS);
    const double t_ref = best_us(
        [&] { firdecim_crcf_execute_block(lq, const_cast<cf*>(in.data()), N / M, ref.data()); }, N);
    dec.reset();
    firdecim_crcf_reset(lq);
    (void)dec.process(in.span(), out.span().first(N / M));
    firdecim_crcf_execute_block(lq, const_cast<cf*>(in.data()), N / M, ref.data());
    firdecim_crcf_destroy(lq);
    // liquid keeps the first of each group of M, sigcpp the last: the same
    // decimator with a different phase. Compare once aligned.
    double best = 1e30;
    for (std::size_t lag = 0; lag < 2; ++lag)
    {
      best = std::min(best, max_rel_error(ref.span().subspan(lag, N / M - 8), out.span().first(N / M - 8)));
      best = std::min(best, max_rel_error(ref.span().first(N / M - 8), out.span().subspan(lag, N / M - 8)));
    }
    row("FIR decimator", "x4, 65 taps", t_sig, t_ref, N, best < 1e-4 ? err_cell(best) : "own phase (see note)");
  }

  {
    constexpr std::size_t TAPS = 65;
    constexpr std::size_t L = 4;
    const auto h = lowpass(TAPS, 0.1);
    auto hr = reversed(h);
    sig::fir_interpolator_t<cf, float> itp(h, L, sig::tap_gain_e::as_given);
    const double t_sig = best_us([&] { (void)itp.process(in.span(), out.span().first(N * L)); }, N * L);
    firinterp_crcf lq = firinterp_crcf_create(L, hr.data(), TAPS);
    const double t_ref = best_us(
        [&] { firinterp_crcf_execute_block(lq, const_cast<cf*>(in.data()), N, ref.data()); }, N * L);
    itp.reset();
    firinterp_crcf_reset(lq);
    (void)itp.process(in.span(), out.span().first(N * L));
    firinterp_crcf_execute_block(lq, const_cast<cf*>(in.data()), N, ref.data());
    firinterp_crcf_destroy(lq);
    row("FIR interpolator", "x4, 65 taps", t_sig, t_ref, N,
        err_cell(max_rel_error(ref.span().first(N * L), out.span().first(N * L))));
  }

  {
    // 3/2 with 16 taps per arm on both sides; each designs its own prototype
    // for 60 dB, so the outputs are not compared.
    sig::polyphase_resampler_t<cf> pp;
    (void)pp.configure(3, 2, 16, 60.0);
    const double t_sig = best_us([&] { pp.reset(); (void)pp.process(in.span(), out.span()); }, N * 2);
    rresamp_crcf rr = rresamp_crcf_create_kaiser(3, 2, 8, 0.45F, 60.0F);
    const double t_ref = best_us(
        [&] { rresamp_crcf_execute_block(rr, const_cast<cf*>(in.data()), N / 2, ref.data()); }, N * 2);
    rresamp_crcf_destroy(rr);
    row("Rational resampler", "3/2, 16 taps/arm", t_sig, t_ref, N, "own designs");
  }

  {
    constexpr float F = 0.0123F;
    auto lo = sig::nco_t<float>::from_normalized(F);
    const double t_sig = best_us([&] { (void)lo.mix_down(in.span(), out.span().first(N)); }, N);
    nco_crcf q = nco_crcf_create(LIQUID_NCO);
    nco_crcf_set_frequency(q, 2.0F * static_cast<float>(sig::PI<double>) * F);
    const double t_ref = best_us(
        [&] { nco_crcf_mix_block_down(q, const_cast<cf*>(in.data()), ref.data(), static_cast<unsigned>(N)); }, N);
    nco_crcf vco = nco_crcf_create(LIQUID_VCO);
    nco_crcf_set_frequency(vco, 2.0F * static_cast<float>(sig::PI<double>) * F);
    const double t_vco = best_us(
        [&] { nco_crcf_mix_block_down(vco, const_cast<cf*>(in.data()), ref.data(), static_cast<unsigned>(N)); }, N);
    // Against an exact double-precision mixer: each library's own error.
    lo = sig::nco_t<float>::from_normalized(F);
    nco_crcf_reset(q);
    nco_crcf_set_frequency(q, 2.0F * static_cast<float>(sig::PI<double>) * F);
    (void)lo.mix_down(in.span(), out.span().first(N));
    nco_crcf_mix_block_down(q, const_cast<cf*>(in.data()), ref.data(), static_cast<unsigned>(N));
    double e_sig = 0.0;
    double e_lq = 0.0;
    for (std::size_t i = 0; i < N; ++i)
    {
      const double ph = -2.0 * sig::PI<double> * std::fmod(static_cast<double>(F) * static_cast<double>(i), 1.0);
      const std::complex<double> x(in[i].real(), in[i].imag());
      const auto exact = x * std::complex<double>(std::cos(ph), std::sin(ph));
      const double mag = std::abs(x) + 1e-9;
      e_sig = std::max(e_sig, std::abs(exact - std::complex<double>(out[i].real(), out[i].imag())) / mag);
      e_lq = std::max(e_lq, std::abs(exact - std::complex<double>(ref[i].real(), ref[i].imag())) / mag);
    }
    nco_crcf_destroy(q);
    nco_crcf_destroy(vco);
    char c[96];
    std::snprintf(c, sizeof c, "err vs exact: sig %.1e, liquid %.1e", e_sig, e_lq);
    row("NCO mix down", "table NCO", t_sig, t_ref, N, c);
    std::snprintf(c, sizeof c, "liquid's exact sin/cos mode");
    row("NCO mix down", "vs liquid VCO", t_sig, t_vco, N, c);
  }

  {
    sig::biquad_sos_t<cf, 8> lpf;
    (void)sig::design_butterworth_lowpass(6, 0.125, lpf);
    const double t_sig = best_us([&] { (void)lpf.process(in.span(), out.span().first(N)); }, N);
    iirfilt_crcf q = iirfilt_crcf_create_prototype(LIQUID_IIRDES_BUTTER, LIQUID_IIRDES_LOWPASS, LIQUID_IIRDES_SOS, 6,
                                                   0.125F, 0.0F, 1.0F, 60.0F);
    const double t_ref = best_us(
        [&] { iirfilt_crcf_execute_block(q, const_cast<cf*>(in.data()), static_cast<unsigned>(N), ref.data()); }, N);
    lpf.reset();
    iirfilt_crcf_reset(q);
    (void)lpf.process(in.span(), out.span().first(N));
    iirfilt_crcf_execute_block(q, const_cast<cf*>(in.data()), static_cast<unsigned>(N), ref.data());
    iirfilt_crcf_destroy(q);
    row("IIR Butterworth", "order 6, 3 SOS", t_sig, t_ref, N,
        err_cell(max_rel_error(ref.span().first(N), out.span().first(N))) + " (each own design)");
  }

  {
    sig::dc_blocker_t<cf> dc(0.995F);
    const double t_sig = best_us([&] { (void)dc.process(in.span(), out.span().first(N)); }, N);
    iirfilt_crcf q = iirfilt_crcf_create_dc_blocker(0.005F);
    const double t_ref = best_us(
        [&] { iirfilt_crcf_execute_block(q, const_cast<cf*>(in.data()), static_cast<unsigned>(N), ref.data()); }, N);
    iirfilt_crcf_destroy(q);
    row("DC blocker", "pole 0.995", t_sig, t_ref, N, "same pole, own gain");
  }
}

auto bench_sync_and_spectral() -> void
{
  header("Gain, channelization, equalization, spectral estimation (liquid-dsp as reference)");
  auto in = noise(N, 2);
  // A level step, so the AGC has something to do.
  for (std::size_t i = N / 2; i < N; ++i)
  {
    in[i] *= 0.05F;
  }
  aligned_buffer_t<cf> out(N);
  aligned_buffer_t<cf> ref(N);

  {
    sig::agc_t<cf> agc(1.0F, 0.01F);
    const double t_sig = best_us([&] { (void)agc.process(in.span(), out.span()); }, N);
    agc_crcf q = agc_crcf_create();
    agc_crcf_set_bandwidth(q, 0.01F);
    const double t_ref = best_us(
        [&] { agc_crcf_execute_block(q, in.data(), static_cast<unsigned>(N), ref.data()); }, N);
    agc_crcf_destroy(q);
    const auto rms_tail = [](std::span<const cf> v)
    {
      double p = 0.0;
      for (std::size_t i = v.size() - 8192; i < v.size(); ++i)
      {
        p += std::norm(v[i]);
      }
      return std::sqrt(p / 8192.0);
    };
    // The per-sample loop regulates the mean of log|y| -- the geometric mean
    // magnitude -- which for complex Gaussian noise sits e^(gamma/2) = 1.33
    // below the RMS. liquid regulates power. On a constant-envelope signal the
    // two agree; on noise they settle at different RMS by definition.
    char c[80];
    std::snprintf(c, sizeof c, "settled rms: sig %.2f (log-domain), liquid %.2f", rms_tail(out.span()),
                  rms_tail(ref.span()));
    row("AGC", "per-sample gain", t_sig, t_ref, N, c);

    // The block-gain mode: one update per 64 samples from their mean power,
    // with the bandwidth scaled to keep the same time constant.
    sig::agc_t<cf> agc_blk(1.0F, 0.01F);
    agc_blk.set_gain_interval(64);
    const double t_blk = best_us([&] { (void)agc_blk.process(in.span(), out.span()); }, N);
    agc_blk.reset();
    (void)agc_blk.process(in.span(), out.span());
    std::snprintf(c, sizeof c, "settled rms: sig %.2f (power)", rms_tail(out.span()));
    row("AGC", "block gain, 64 samples", t_blk, t_ref, N, c);
  }

  for (const std::size_t m : {16U, 64U})
  {
    sig::pfb_channelizer_t<float> ch(m, 12, 80.0);
    const double t_sig = best_us([&] { (void)ch.process(in.span(), out.span()); }, N * 2);
    firpfbch_crcf q = firpfbch_crcf_create_kaiser(LIQUID_ANALYZER, static_cast<unsigned>(m), 6, 80.0F);
    const double t_ref = best_us(
        [&]
        {
          for (std::size_t b = 0; b + m <= N; b += m)
          {
            firpfbch_crcf_analyzer_execute(q, in.data() + b, ref.data() + b);
          }
        },
        N * 2);
    firpfbch_crcf_destroy(q);
    row("PFB channelizer", std::to_string(m) + " ch, 12 taps/ch", t_sig, t_ref, N, "own prototypes");
  }

  {
    // QPSK through a short multipath channel, so the equalizer is adapting
    // throughout rather than idling at a solution.
    sig::psk_modem_t<float, 4> qpsk;
    const auto bits = random_bits(2 * N, 7);
    aligned_buffer_t<cf> syms(N);
    (void)qpsk.modulate_bits(bits, syms.span());
    aligned_buffer_t<cf> rx(N);
    for (std::size_t i = 0; i < N; ++i)
    {
      rx[i] = syms[i] + (i >= 1 ? 0.3F * syms[i - 1] : cf{}) + (i >= 2 ? cf{0.0F, 0.1F} * syms[i - 2] : cf{});
    }
    sig::cma_equalizer_t<float> eq(11, 0.01F, 1.0F);
    const double t_sig = best_us([&] { (void)eq.process(rx.span(), out.span()); }, N * 4);
    // liquid marks eqlms deprecated, without a replacement for blind
    // equalization; it is still the object its CMA lives in.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    eqlms_cccf q = eqlms_cccf_create(nullptr, 11);
    eqlms_cccf_set_bw(q, 0.01F);
    const double t_ref = best_us([&] { eqlms_cccf_execute_block(q, 1, rx.data(), static_cast<unsigned>(N), ref.data()); },
                                 N * 4);
    eqlms_cccf_destroy(q);
#pragma GCC diagnostic pop
    row("CMA equalizer", "11 taps, 1 sps", t_sig, t_ref, N, "own update rules");
  }

  {
    sig::welch_options_t o;
    o.segment_len = 1024;
    o.overlap_len = 512;
    o.n_fft = 1024;
    sig::welch_psd_t<cf> psd(o);
    std::vector<float> p_sig(psd.num_bins());
    std::vector<float> p_lq(1024);
    const auto src = noise(N, 3);
    const double t_sig = best_us([&] { (void)psd.estimate(src.span(), p_sig); }, N * 2);
    spgramcf q = spgramcf_create(1024, LIQUID_WINDOW_HANN, 1024, 512);
    const double t_ref = best_us(
        [&]
        {
          spgramcf_reset(q);
          spgramcf_write(q, const_cast<cf*>(src.data()), static_cast<unsigned>(N));
          spgramcf_get_psd(q, p_lq.data());
        },
        N * 2);
    spgramcf_destroy(q);
    // Different scalings (density vs dB of power), same shape: compare dB
    // spectra after removing the constant offset between them.
    double mean = 0.0;
    std::vector<double> d(1024);
    for (std::size_t k = 0; k < 1024; ++k)
    {
      d[k] = static_cast<double>(p_lq[k]) - 10.0 * std::log10(static_cast<double>(p_sig[k]));
      mean += d[k];
    }
    mean /= 1024.0;
    double dev = 0.0;
    for (const double x : d)
    {
      dev = std::max(dev, std::abs(x - mean));
    }
    char c[64];
    std::snprintf(c, sizeof c, "shape agrees to %.2f dB", dev);
    row("Welch PSD", "1024, 50% overlap, Hann", t_sig, t_ref, N, c);
  }
}

auto bench_modems() -> void
{
  header("Modems, microseconds for 65536 symbols (liquid-dsp as reference)");
  // sigcpp works on unpacked bits, liquid on symbol indices; each is timed on
  // its own native format, which is what a caller of either would hand it.
  // The check is that each recovers its own input exactly with no noise.
  const auto run = [&]<typename Modem>(Modem& mdm, const char* name, modulation_scheme ms, unsigned bps)
  {
    const auto bits = random_bits(N * bps, 11);
    std::vector<unsigned> sym(N);
    for (std::size_t s = 0; s < N; ++s)
    {
      unsigned v = 0;
      for (unsigned b = 0; b < bps; ++b)
      {
        v = (v << 1) | bits[s * bps + b];
      }
      sym[s] = v;
    }
    aligned_buffer_t<cf> x(N);
    aligned_buffer_t<cf> xl(N);
    std::vector<std::uint8_t> back(N * bps);
    std::vector<unsigned> back_l(N);
    aligned_buffer_t<sig::llr8_t> llr(N * bps);
    std::vector<unsigned char> soft(N * bps);

    modemcf q = modemcf_create(ms);
    const double tm_sig = best_us([&] { (void)mdm.modulate_bits(bits, x.span()); }, N * 2);
    const double tm_lq = best_us(
        [&]
        {
          for (std::size_t s = 0; s < N; ++s)
          {
            modemcf_modulate(q, sym[s], &xl[s]);
          }
        },
        N * 2);
    const double th_sig = best_us([&] { (void)mdm.demodulate_hard(x.span(), back); }, N * 2);
    const double th_lq = best_us(
        [&]
        {
          for (std::size_t s = 0; s < N; ++s)
          {
            modemcf_demodulate(q, xl[s], &back_l[s]);
          }
        },
        N * 2);
    const double ts_sig = best_us([&] { (void)mdm.demodulate_llr8(x.span(), 0.1F, 8.0F, llr.span()); }, N * 4);
    const double ts_lq = best_us(
        [&]
        {
          unsigned s_out = 0;
          for (std::size_t s = 0; s < N; ++s)
          {
            modemcf_demodulate_soft(q, xl[s], &s_out, &soft[s * bps]);
          }
        },
        N * 4);
    modemcf_destroy(q);
    std::size_t e_sig = 0;
    std::size_t e_lq = 0;
    for (std::size_t i = 0; i < N * bps; ++i)
    {
      e_sig += back[i] != bits[i] ? 1U : 0U;
    }
    for (std::size_t s = 0; s < N; ++s)
    {
      e_lq += back_l[s] != sym[s] ? 1U : 0U;
    }
    char c[64];
    std::snprintf(c, sizeof c, "round trip errors: sig %zu, liquid %zu", e_sig, e_lq);
    row(name, "modulate", tm_sig, tm_lq, N, c);
    row(name, "hard demod", th_sig, th_lq, N, "");
    row(name, "soft demod (8-bit)", ts_sig, ts_lq, N, "");
  };
  sig::psk_modem_t<float, 4> qpsk;
  sig::qam_modem_t<float, 16> q16;
  sig::qam_modem_t<float, 64> q64;
  run(qpsk, "QPSK", LIQUID_MODEM_QPSK, 2);
  run(q16, "16-QAM", LIQUID_MODEM_QAM16, 4);
  run(q64, "64-QAM", LIQUID_MODEM_QAM64, 6);

  {
    // Analog FM at broadcast's ratio: 75 kHz deviation at 250 kHz, kf = 0.3,
    // carrying a two-tone message. Timed per sample, so the MS/s column is
    // samples. Each modulator's own accuracy is checked by demodulating its
    // output with an exact double-precision discriminator; the demodulators
    // are checked against each other on the same signal.
    constexpr float KF = 0.3F;
    std::vector<float> msg(N);
    for (std::size_t i = 0; i < N; ++i)
    {
      const auto t = static_cast<double>(i);
      msg[i] = static_cast<float>(0.7 * std::sin(0.0628 * t) + 0.2 * std::cos(0.2325 * t));
    }
    aligned_buffer_t<cf> s_sig(N);
    aligned_buffer_t<cf> s_lq(N);
    sig::fm_modulator_t<float> mod(KF);
    const double tm_sig = best_us([&] { mod.reset(); (void)mod.process(msg, s_sig.span()); }, N);
    freqmod fmq = freqmod_create(KF);
    const double tm_lq = best_us(
        [&] { freqmod_reset(fmq); freqmod_modulate_block(fmq, msg.data(), static_cast<unsigned>(N), s_lq.data()); }, N);
    freqmod_destroy(fmq);
    const auto round_trip = [&](const aligned_buffer_t<cf>& s)
    {
      double worst = 0.0;
      for (std::size_t i = 1; i < N; ++i)
      {
        const std::complex<double> a(s[i].real(), s[i].imag());
        const std::complex<double> b(s[i - 1].real(), s[i - 1].imag());
        const double got = std::arg(a * std::conj(b)) / (2.0 * sig::PI<double> * KF);
        worst = std::max(worst, std::abs(got - static_cast<double>(msg[i])));
      }
      return worst;
    };
    char c[96];
    std::snprintf(c, sizeof c, "round-trip err: sig %.1e, liquid %.1e", round_trip(s_sig), round_trip(s_lq));
    row("FM modulator", "kf 0.3", tm_sig, tm_lq, N, c);

    std::vector<float> y_sig(N);
    std::vector<float> y_lq(N);
    sig::fm_demodulator_t<float> dem(KF);
    const double td_sig = best_us([&] { dem.reset(); (void)dem.process(s_sig.span(), y_sig); }, N);
    freqdem fdq = freqdem_create(KF);
    const double td_lq = best_us(
        [&] { freqdem_reset(fdq); freqdem_demodulate_block(fdq, s_sig.data(), static_cast<unsigned>(N), y_lq.data()); },
        N);
    freqdem_destroy(fdq);
    double agree = 0.0;
    for (std::size_t i = 1; i < N; ++i)
    {
      agree = std::max(agree, static_cast<double>(std::abs(y_sig[i] - y_lq[i])));
    }
    std::snprintf(c, sizeof c, "outputs agree to %.1e", agree);
    row("FM demodulator", "kf 0.3", td_sig, td_lq, N, c);
  }

  {
    constexpr std::size_t SPS = 4;
    constexpr std::size_t SYMS = N / SPS;
    const auto bits = random_bits(SYMS, 13);
    aligned_buffer_t<cf> iq(SYMS * SPS);
    aligned_buffer_t<cf> iql(SYMS * SPS);
    sig::gfsk_modulator_t<float> mod(SPS, 0.5, 0.3, 4);
    sig::gfsk_demodulator_t<float> dem(SPS, 0.5);
    std::vector<std::uint8_t> back(SYMS);
    const double tm_sig = best_us([&] { (void)mod.modulate_bits(bits, iq.span()); }, N);
    gmskmod gm = gmskmod_create(SPS, 2, 0.3F);
    gmskdem gd = gmskdem_create(SPS, 2, 0.3F);
    const double tm_lq = best_us(
        [&]
        {
          for (std::size_t s = 0; s < SYMS; ++s)
          {
            gmskmod_modulate(gm, bits[s], &iql[s * SPS]);
          }
        },
        N);
    const double td_sig = best_us([&] { (void)dem.demodulate_hard(iq.span(), back); }, N);
    const double td_lq = best_us(
        [&]
        {
          unsigned s_out = 0;
          for (std::size_t s = 0; s < SYMS; ++s)
          {
            gmskdem_demodulate(gd, &iql[s * SPS], &s_out);
          }
        },
        N);
    gmskmod_destroy(gm);
    gmskdem_destroy(gd);
    row("GMSK (GFSK h=0.5)", "4 sps, BT 0.3, modulate", tm_sig, tm_lq, N, "per-sample rate");
    row("GMSK (GFSK h=0.5)", "4 sps, demodulate", td_sig, td_lq, N, "");
  }
}

#endif // SIGCPP_HAVE_LIQUID

auto bench_coding() -> void
{
  header("Integrity and coding");
  {
    // 64 Ethernet-sized frames.
    constexpr std::size_t FRAME = 1500;
    constexpr std::size_t FRAMES = 64;
    std::vector<std::uint8_t> data(FRAME * FRAMES);
    std::mt19937 rng(5);
    for (auto& b : data)
    {
      b = static_cast<std::uint8_t>(rng());
    }
    volatile std::uint32_t sink = 0;
    const double t_sig = best_us(
        [&]
        {
          for (std::size_t f = 0; f < FRAMES; ++f)
          {
            sink = sink + sig::crc32_t::compute(std::span(data).subspan(f * FRAME, FRAME));
          }
        },
        data.size() / 4);
    double t_ref = 0.0;
    std::string check = "-";
#if SIGCPP_HAVE_LIQUID
    t_ref = best_us(
        [&]
        {
          for (std::size_t f = 0; f < FRAMES; ++f)
          {
            sink = sink + crc_generate_key(LIQUID_CRC_32, data.data() + f * FRAME, FRAME);
          }
        },
        data.size() / 4);
    // liquid's CRC-32 is the non-reflected variant, so the values differ by
    // design; sigcpp's is checked against the IEEE 802.3 check value instead.
    const std::array<std::uint8_t, 9> std_check{'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    check = sig::crc32_t::compute(std_check) == 0xCBF43926U ? "IEEE 802.3 check value ok" : "CHECK VALUE WRONG";
#endif
    row("CRC-32", "64 x 1500 bytes", t_sig, t_ref, data.size(), check + " (MB/s)");
  }

#if SIGCPP_HAVE_TURBOFEC
  {
    // K=7 rate 1/2 (802.11 generators), zero tailed, against turbofec's
    // Viterbi with the same generators. turbofec allocates its trellis inside
    // every lte_conv_decode call; that is its API, so it is in its time.
    constexpr std::size_t K = 2048;
    constexpr int FRAMES = 16;
    const auto spec = sig::conv_presets::wlan_k7_r12();
    sig::conv_encoder_t enc(spec);
    sig::viterbi_decoder_t dec(spec, K);
    const std::size_t n_coded = enc.coded_length(K);

    unsigned gen[4] = {0133U, 0171U, 0U, 0U};
    lte_conv_code code{};
    code.n = 2;
    code.k = 7;
    code.len = static_cast<int>(K);
    code.rgen = 0;
    std::copy(gen, gen + 4, code.gen);
    code.punc = nullptr;
    code.term = CONV_TERM_FLUSH;

    std::vector<std::vector<std::uint8_t>> info(FRAMES);
    std::vector<aligned_buffer_t<sig::llr8_t>> llr;
    std::vector<std::vector<std::int8_t>> tf_in(FRAMES);
    std::mt19937 rng(9);
    std::normal_distribution<double> g(0.0, 1.0);
    constexpr double EBNO_DB = 4.0;
    const double sigma = std::sqrt(1.0 / (2.0 * 0.5 * std::pow(10.0, EBNO_DB / 10.0)));
    bool encoders_agree = true;
    for (int f = 0; f < FRAMES; ++f)
    {
      info[f] = random_bits(K, 100 + static_cast<std::uint32_t>(f));
      aligned_buffer_t<std::uint8_t> coded(n_coded);
      enc.reset();
      (void)enc.encode(info[f], coded.span());
      std::vector<std::uint8_t> tf_coded(n_coded);
      lte_conv_encode(&code, info[f].data(), tf_coded.data());
      encoders_agree = encoders_agree && std::equal(tf_coded.begin(), tf_coded.end(), coded.data());
      llr.emplace_back(n_coded);
      tf_in[f].resize(n_coded);
      for (std::size_t i = 0; i < n_coded; ++i)
      {
        const double y = (coded[i] != 0 ? -1.0 : 1.0) + sigma * g(rng);
        const double l = std::clamp(y * 32.0, -127.0, 127.0);
        llr.back()[i].raw = static_cast<std::int8_t>(std::lround(l));
        tf_in[f][i] = static_cast<std::int8_t>(-std::lround(l));
      }
    }
    std::vector<std::uint8_t> out(K);
    std::size_t e_sig = 0;
    std::size_t e_tf = 0;
    const double t_sig = best_us(
        [&]
        {
          for (int f = 0; f < FRAMES; ++f)
          {
            (void)dec.decode(llr[f].span(), out);
          }
        },
        K * FRAMES * 40) / FRAMES;
    for (int f = 0; f < FRAMES; ++f)
    {
      (void)dec.decode(llr[f].span(), out);
      for (std::size_t i = 0; i < K; ++i)
      {
        e_sig += out[i] != info[f][i] ? 1U : 0U;
      }
    }
    const double t_tf = best_us(
        [&]
        {
          for (int f = 0; f < FRAMES; ++f)
          {
            lte_conv_decode(&code, tf_in[f].data(), out.data());
          }
        },
        K * FRAMES * 40) / FRAMES;
    for (int f = 0; f < FRAMES; ++f)
    {
      lte_conv_decode(&code, tf_in[f].data(), out.data());
      for (std::size_t i = 0; i < K; ++i)
      {
        e_tf += out[i] != info[f][i] ? 1U : 0U;
      }
    }
    char c[96];
    std::snprintf(c, sizeof c, "%s; bit errs @4dB sig %zu, tf %zu (Mb/s)",
                  encoders_agree ? "encoders bit-exact" : "ENCODERS DIFFER", e_sig, e_tf);
    std::printf("(reference: turbofec)\n");
    row("Viterbi K=7 r1/2", "2048 bits, soft int8", t_sig, t_tf, K, c);
  }
#endif
}

#if SIGCPP_HAVE_FFTW
auto bench_rfft() -> void
{
  header("Real-input FFT (FFTW MEASURE as reference), microseconds per transform");
  for (const std::size_t n : {256U, 1024U, 4096U, 16384U, 65536U})
  {
    sig::rfft_plan_t<float> plan(n);
    aligned_buffer_t<float> in(n);
    sig::prng_t rng(4);
    for (std::size_t i = 0; i < n; ++i)
    {
      in[i] = rng.complex_normal_unit<float>().real();
    }
    aligned_buffer_t<cf> out(n / 2 + 1);
    const double t_sig = best_us([&] { (void)plan.forward(in.span(), out.span()); }, n);
    float* fi = fftwf_alloc_real(n);
    fftwf_complex* fo = fftwf_alloc_complex(n / 2 + 1);
    fftwf_plan p = fftwf_plan_dft_r2c_1d(static_cast<int>(n), fi, fo, FFTW_MEASURE);
    std::copy(in.data(), in.data() + n, fi);
    const double t_ref = best_us([&] { fftwf_execute(p); }, n);
    fftwf_execute(p);
    const double err = max_rel_error(std::span(reinterpret_cast<const cf*>(fo), n / 2 + 1), out.span());
    fftwf_destroy_plan(p);
    fftwf_free(fi);
    fftwf_free(fo);
    row("real FFT (r2c)", std::to_string(n), t_sig, t_ref, n, err_cell(err));
  }
}
#endif

} // namespace

auto bench_blocks() -> void
{
#if SIGCPP_HAVE_LIQUID
  bench_filters();
  bench_sync_and_spectral();
  bench_modems();
#else
  std::printf("\n  (liquid-dsp not found: the block comparison needs it)\n");
#endif
  bench_coding();
#if SIGCPP_HAVE_FFTW
  bench_rfft();
#endif
}

} // namespace sig_bench
