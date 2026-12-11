// SPDX-License-Identifier: MIT
#include <chrono>
#include <cstdio>
#include <random>

#include "sig/sig.hpp"

using namespace sig;

namespace
{

template <typename Fn>
auto measure_msps(std::size_t samples_per_iter, int iters, Fn&& fn) -> double
{
  for (int i = 0; i < 8; ++i)
  {
    fn();
  }
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i)
  {
    fn();
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double secs = std::chrono::duration<double>(t1 - t0).count();
  return (static_cast<double>(samples_per_iter) * static_cast<double>(iters)) / (secs * 1e6);
}

} // namespace

auto main() -> int
{
  constexpr std::size_t N = 16384;
  constexpr int ITERS = 4000;

  aligned_buffer_t<std::complex<float>> a(N);
  aligned_buffer_t<std::complex<float>> b(N);
  aligned_buffer_t<std::complex<float>> out_c(N);
  aligned_buffer_t<float> real_in(N);
  aligned_buffer_t<float> taps(N);
  aligned_buffer_t<iq16_t> iq16(N);
  aligned_buffer_t<llr8_t> llr_a(N * 4);
  aligned_buffer_t<llr8_t> llr_b(N * 4);
  aligned_buffer_t<llr8_t> llr_out(N * 4);

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-0.9f, 0.9f);
  for (std::size_t i = 0; i < N; ++i)
  {
    a[i] = {dist(rng), dist(rng)};
    b[i] = {dist(rng), dist(rng)};
    real_in[i] = dist(rng);
    taps[i] = dist(rng);
    iq16[i] = iq16_t::from_cf32(a[i]);
  }
  for (std::size_t i = 0; i < N * 4; ++i)
  {
    llr_a[i] = llr8_t::quantize(dist(rng), 40.0f);
    llr_b[i] = llr8_t::quantize(dist(rng), 40.0f);
  }

  std::printf("sigcpp Layer 0 Micro-Kernels (N = %zu samples, active arch = %.*s)\n",
              N,
              static_cast<int>(simd::to_string(simd::active_arch()).size()),
              simd::to_string(simd::active_arch()).data());
  std::printf("--------------------------------------------------------------------------------\n");
  std::printf("%-10s | %12s | %12s | %12s | %12s | %12s\n",
              "Arch", "cmul (MSPS)", "fir_cf (MSPS)", "nco_mix(MSPS)", "ci16->cf32", "llr8_add(M/s)");
  std::printf("--------------------------------------------------------------------------------\n");

  volatile float sink = 0.0f;

  for (const auto arch : simd::supported_archs())
  {
    (void)simd::select_arch(arch);

    const double cmul_msps = measure_msps(N, ITERS, [&]()
                                          {
                                            simd::complex_mul(a.span(), b.span(), out_c.span());
                                            sink += out_c[0].real();
                                          });

    const double dot_msps = measure_msps(N, ITERS, [&]()
                                         {
                                           const auto acc = simd::dot_product(a.span(), taps.span());
                                           sink += acc.real();
                                         });

    nco_t<float> lo(0.0731f);
    const double nco_msps = measure_msps(N, ITERS, [&]()
                                         {
                                           (void)lo.mix_down(a.span(), out_c.span());
                                           sink += out_c[0].imag();
                                         });

    const double ci16_msps = measure_msps(N, ITERS, [&]()
                                          {
                                            simd::ci16_to_cf32(iq16.span(), out_c.span());
                                            sink += out_c[0].real();
                                          });

    const double llr_msps = measure_msps(N * 4, ITERS, [&]()
                                         {
                                           simd::llr8_sat_add(llr_a.span(), llr_b.span(), llr_out.span());
                                           sink += static_cast<float>(llr_out[0].raw);
                                         });

    const auto name = simd::to_string(arch);
    std::printf("%-10.*s | %12.1f | %12.1f | %12.1f | %12.1f | %12.1f\n",
                static_cast<int>(name.size()), name.data(),
                cmul_msps, dot_msps, nco_msps, ci16_msps, llr_msps);
  }

  std::printf("\nsigcpp Layer 1 FFT & Spectral Throughput (MSPS)\n");
  std::printf("--------------------------------------------------------------------------------\n");
  std::printf("%-10s | %12s | %12s | %12s | %12s | %12s\n",
              "Arch", "CFFT-1024", "RFFT-1024", "CFFT-1200", "Conv-129tap", "Welch-1024");
  std::printf("--------------------------------------------------------------------------------\n");

  aligned_buffer_t<float> psd_out(1024);

  // Everything that holds an FFT plan is built after the switch: a plan picks
  // its route for the target active when it is made (two passes or not, which
  // short kernel), so each column is what a process on that target plans and
  // runs, not a plan made for another target.
  for (const auto arch : simd::supported_archs())
  {
    (void)simd::select_arch(arch);
    fft_plan_t<float> fft_1024(1024);
    rfft_plan_t<float> rfft_1024(1024);
    fft_plan_t<float> fft_1200(1200);
    fast_convolver_t<std::complex<float>> conv_129(a.span().subspan(0, 129), 1024);
    welch_psd_t<std::complex<float>> welch_1024({.segment_len = 1024, .overlap_len = 512, .n_fft = 1024, .sample_rate_hz = 1e6});

    const double c1024_msps = measure_msps(1024, 6000, [&]()
                                           {
                                             (void)fft_1024.forward(a.span().subspan(0, 1024), out_c.span().subspan(0, 1024));
                                             sink += out_c[1].real();
                                           });

    const double r1024_msps = measure_msps(1024, 6000, [&]()
                                           {
                                             (void)rfft_1024.forward(real_in.span().subspan(0, 1024), out_c.span().subspan(0, 513));
                                             sink += out_c[1].real();
                                           });

    const double c1200_msps = measure_msps(1200, 3000, [&]()
                                           {
                                             (void)fft_1200.forward(a.span().subspan(0, 1200), out_c.span().subspan(0, 1200));
                                             sink += out_c[1].real();
                                           });

    const double conv_msps = measure_msps(N, 800, [&]()
                                          {
                                            (void)conv_129.process(a.span(), out_c.span());
                                            sink += out_c[0].real();
                                          });

    const double welch_msps = measure_msps(N, 600, [&]()
                                           {
                                             (void)welch_1024.estimate(a.span(), psd_out.span());
                                             sink += psd_out[0];
                                           });

    const auto name = simd::to_string(arch);
    std::printf("%-10.*s | %12.1f | %12.1f | %12.1f | %12.1f | %12.1f\n",
                static_cast<int>(name.size()), name.data(),
                c1024_msps, r1024_msps, c1200_msps, conv_msps, welch_msps);
  }

  std::printf("\nsigcpp Layer 1 Filters & Multirate Throughput (input MSPS)\n");
  std::printf("--------------------------------------------------------------------------------\n");
  std::printf("%-10s | %12s | %12s | %12s | %12s | %12s\n",
              "Arch", "FIR-65cf", "Decim4-65cf", "Resamp-3/4", "IIR-SOS6", "PFB-8ch");
  std::printf("--------------------------------------------------------------------------------\n");

  const auto rrc65 = design_rrc<float, 65>(4.0, 0.35);
  fir_t<std::complex<float>, float, 65> fir65(rrc65);
  fir_decimator_t<std::complex<float>, float, 65> dec4(rrc65, 4);
  polyphase_resampler_t<std::complex<float>> res34(3, 4, 16, 80.0);
  biquad_sos_t<std::complex<float>, 8> sos6;
  (void)design_butterworth_lowpass<std::complex<float>, 8>(6, 0.15, sos6);

  for (const auto arch : simd::supported_archs())
  {
    (void)simd::select_arch(arch);
    pfb_channelizer_t<float> pfb8(8, 12, 80.0); // holds an FFT plan: made per target

    const double fir_msps = measure_msps(N, 600, [&]()
                                         {
                                           (void)fir65.process(a.span(), out_c.span());
                                           sink += out_c[0].real();
                                         });

    const double dec_msps = measure_msps(N, 1200, [&]()
                                         {
                                           (void)dec4.process(a.span(), out_c.span());
                                           sink += out_c[0].real();
                                         });

    const double res_msps = measure_msps(N, 800, [&]()
                                         {
                                           (void)res34.process(a.span(), out_c.span());
                                           sink += out_c[0].real();
                                         });

    const double sos_msps = measure_msps(N, 600, [&]()
                                         {
                                           (void)sos6.process(a.span(), out_c.span());
                                           sink += out_c[0].real();
                                         });

    const double pfb_msps = measure_msps(N, 800, [&]()
                                         {
                                           (void)pfb8.process(a.span(), out_c.span());
                                           sink += out_c[0].real();
                                         });

    const auto name = simd::to_string(arch);
    std::printf("%-10.*s | %12.1f | %12.1f | %12.1f | %12.1f | %12.1f\n",
                static_cast<int>(name.size()), name.data(),
                fir_msps, dec_msps, res_msps, sos_msps, pfb_msps);
  }

  std::printf("\nsigcpp Layer 1 Modems & Synchronization Throughput (MSPS / MSym/s)\n");
  std::printf("--------------------------------------------------------------------------------\n");
  std::printf("%-10s | %12s | %12s | %12s | %12s | %12s\n",
              "Arch", "64QAM-LLR8", "OFDM64-Rx", "Costas-QPSK", "Gardner-4x", "ZC63-Corr");
  std::printf("--------------------------------------------------------------------------------\n");

  qam_modem_t<float, 64> qam64;
  aligned_buffer_t<llr8_t> qam_llrs(N * 6);
  aligned_buffer_t<std::complex<float>> ofdm_payload((N / 80) * ofdm_transceiver_t<float>(64, 16, 6, 12).num_data_carriers());
  costas_loop_t<float> costas_qpsk(costas_mode_e::qpsk, 0.02);
  symbol_sync_gardner_t<float> gardner4(4.0, 0.01);
  aligned_buffer_t<std::complex<float>> zc63(63);
  (void)fill_zadoff_chu<float>(1, zc63.span());
  frame_correlator_t<float> corr63(zc63.span(), 0.75f);

  for (const auto arch : simd::supported_archs())
  {
    (void)simd::select_arch(arch);
    ofdm_transceiver_t<float> ofdm64(64, 16, 6, 12); // holds an FFT plan: made per target

    const double qam_msyms = measure_msps(N, 800, [&]()
                                          {
                                            (void)qam64.demodulate_llr8(a.span(), 0.05f, 8.0f, qam_llrs.span());
                                            sink += static_cast<float>(qam_llrs[0].raw);
                                          });

    const std::size_t ofdm_samples = (N / 80) * 80;
    const double ofdm_msps = measure_msps(ofdm_samples, 1000, [&]()
                                          {
                                            (void)ofdm64.demodulate(a.span().subspan(0, ofdm_samples), ofdm_payload.span(), 0.02f);
                                            sink += ofdm_payload[0].real();
                                          });

    const double costas_msps = measure_msps(N, 600, [&]()
                                            {
                                              (void)costas_qpsk.process(a.span(), out_c.span());
                                              sink += out_c[0].real();
                                            });

    const double gardner_msps = measure_msps(N, 600, [&]()
                                             {
                                               (void)gardner4.process(a.span(), out_c.span());
                                               sink += out_c[0].real();
                                             });

    const double corr_msps = measure_msps(4096, 600, [&]()
                                          {
                                            const auto hit = corr63.find_best(a.span().subspan(0, 4096));
                                            sink += hit.score;
                                          });

    const auto name = simd::to_string(arch);
    std::printf("%-10.*s | %12.1f | %12.1f | %12.1f | %12.1f | %12.1f\n",
                static_cast<int>(name.size()), name.data(),
                qam_msyms, ofdm_msps, costas_msps, gardner_msps, corr_msps);
  }

  std::printf("\nsigcpp Layer 1 FEC & Framing Throughput (CRC in GB/s, Decoders in info Mbps)\n");
  std::printf("--------------------------------------------------------------------------------\n");
  std::printf("%-10s | %12s | %12s | %12s | %12s | %12s\n",
              "Arch", "CRC32(GB/s)", "CRC32C(GB/s)", "Vit-K7(Mbps)", "LDPC648(Mb/s)", "Turbo512(Mb/s)");
  std::printf("--------------------------------------------------------------------------------\n");

  aligned_buffer_t<uint8_t> crc_bytes(N);
  for (std::size_t i = 0; i < N; ++i)
  {
    crc_bytes[i] = static_cast<uint8_t>(i * 131U + 17U);
  }

  constexpr std::size_t VIT_K = 1024;
  conv_encoder_t vit_enc(conv_presets::wlan_k7_r12());
  viterbi_decoder_t vit_dec(conv_presets::wlan_k7_r12(), VIT_K);
  aligned_buffer_t<uint8_t> vit_info(VIT_K);
  aligned_buffer_t<uint8_t> vit_coded(vit_enc.coded_length(VIT_K));
  aligned_buffer_t<llr8_t> vit_llrs(vit_coded.size());
  aligned_buffer_t<uint8_t> vit_out(VIT_K);
  for (std::size_t i = 0; i < VIT_K; ++i)
  {
    vit_info[i] = static_cast<uint8_t>((i * 73U + 5U) & 1U);
  }
  (void)vit_enc.encode(vit_info.span(), vit_coded.span());
  (void)bits_to_llr8(vit_coded.span(), vit_llrs.span(), 32);
  vit_llrs[17] = llr8_t{-vit_llrs[17].raw};
  vit_llrs[211] = llr8_t{-vit_llrs[211].raw};

  qc_ldpc_code_t ldpc648(wlan_ldpc_rate_e::r1_2);
  ldpc_decoder_t ldpc_dec(ldpc648);
  aligned_buffer_t<uint8_t> ldpc_cw(648);
  aligned_buffer_t<float> ldpc_llrs(648);
  aligned_buffer_t<uint8_t> ldpc_out(324);
  (void)ldpc648.encode(vit_info.span().first(324), ldpc_cw.span());
  for (std::size_t i = 0; i < 648; ++i)
  {
    ldpc_llrs[i] = (ldpc_cw[i] != 0U) ? -4.0f : 4.0f;
  }
  // Flip 12 bits so Layered Min-Sum executes active belief-propagation iterations before syndrome convergence:
  for (std::size_t e = 0; e < 12; ++e)
  {
    ldpc_llrs[e * 51 + 7] = -ldpc_llrs[e * 51 + 7];
  }

  turbo_encoder_t turbo_enc(512);
  turbo_decoder_t turbo_dec(512);
  aligned_buffer_t<uint8_t> turbo_coded(turbo_enc.coded_size());
  aligned_buffer_t<float> turbo_llrs(turbo_enc.coded_size());
  aligned_buffer_t<uint8_t> turbo_out(512);
  (void)turbo_enc.encode(vit_info.span().first(512), turbo_coded.span());
  for (std::size_t i = 0; i < turbo_coded.size(); ++i)
  {
    turbo_llrs[i] = (turbo_coded[i] != 0U) ? -3.0f : 3.0f;
  }
  for (std::size_t e = 0; e < 24; ++e)
  {
    turbo_llrs[e * 61 + 3] = -turbo_llrs[e * 61 + 3];
  }

  for (const auto arch : simd::supported_archs())
  {
    (void)simd::select_arch(arch);

    const double crc32_gbs = measure_msps(N, 8000, [&]()
                                          {
                                            sink += static_cast<float>(crc32_t::compute(crc_bytes.span()) & 0xFFU);
                                          }) /
                             1000.0;

    const double crc32c_gbs = measure_msps(N, 8000, [&]()
                                           {
                                             sink += static_cast<float>(crc32c_t::compute(crc_bytes.span()) & 0xFFU);
                                           }) /
                              1000.0;

    const double vit_mbps = measure_msps(VIT_K, 1500, [&]()
                                         {
                                           (void)vit_dec.decode(vit_llrs.span(), vit_out.span());
                                           sink += static_cast<float>(vit_out[0]);
                                         });

    const double ldpc_mbps = measure_msps(324, 1500, [&]()
                                          {
                                            const auto st = ldpc_dec.decode(ldpc648, ldpc_llrs.span(), ldpc_out.span(), 10);
                                            sink += static_cast<float>(st ? st->iterations_used : 0U);
                                          });

    const double turbo_mbps = measure_msps(512, 400, [&]()
                                           {
                                             const auto st = turbo_dec.decode(turbo_llrs.span(), turbo_out.span(), 4);
                                             sink += static_cast<float>(st ? st->iterations_used : 0U);
                                           });

    const auto name = simd::to_string(arch);
    std::printf("%-10.*s | %12.2f | %12.2f | %12.1f | %12.1f | %12.1f\n",
                static_cast<int>(name.size()), name.data(),
                crc32_gbs, crc32c_gbs, vit_mbps, ldpc_mbps, turbo_mbps);
  }

  std::printf("\nsigcpp Fast-SSC Polar Throughput (N=256, K=128)\n");
  std::printf("--------------------------------------------------------------------------------\n");
  {
    (void)simd::reset_arch();
    polar_code_t pcode(256, 128, polar_crc_e::crc11);
    polar_decoder_t pdec(pcode, 8);
    aligned_buffer_t<uint8_t> pinfo(128, 0U);
    aligned_buffer_t<uint8_t> pcw(256);
    aligned_buffer_t<float> pllrs(256);
    aligned_buffer_t<uint8_t> pout(128);
    for (std::size_t i = 0; i < 128; ++i)
    {
      pinfo[i] = static_cast<uint8_t>((i * 7U + 3U) & 1U);
    }
    (void)pcode.encode(pinfo.span(), pcw.span());
    for (std::size_t i = 0; i < 256; ++i)
    {
      pllrs[i] = (pcw[i] != 0U) ? -4.0f : 4.0f;
    }
    pllrs[17] = -pllrs[17];
    pllrs[93] = -pllrs[93];
    const double sc_mbps = measure_msps(128, 4000, [&]()
                                        {
                                          (void)pdec.decode(pcode, pllrs.span(), pout.span(), 1);
                                          sink += static_cast<float>(pout[0]);
                                        });
    const double scl8_mbps = measure_msps(128, 1000, [&]()
                                          {
                                            (void)pdec.decode(pcode, pllrs.span(), pout.span(), 8);
                                            sink += static_cast<float>(pout[0]);
                                          });
    std::printf("Polar-256 SC(L=1): %8.1f info Mbps | CA-SCL(L=8): %8.1f info Mbps\n", sc_mbps, scl8_mbps);
  }

  std::printf("\nsigcpp Inter-Frame Batch Decoders (frames in vector lanes, info Mbps)\n");
  std::printf("--------------------------------------------------------------------------------\n");
  {
    (void)simd::reset_arch();
    constexpr std::size_t FRAMES = 64;

    // Polar SC, N=256 K=128.
    {
      constexpr std::size_t PN = 256;
      constexpr std::size_t PK = 128;
      polar_code_t code(PN, PK, polar_crc_e::crc11);
      polar_decoder_t dec(code, 8);
      aligned_buffer_t<uint8_t> info(PK, 0U);
      aligned_buffer_t<uint8_t> cw(PN);
      aligned_buffer_t<float> llrs(FRAMES * PN);
      aligned_buffer_t<uint8_t> out(FRAMES * PK);
      for (std::size_t i = 0; i < PK; ++i)
      {
        info[i] = static_cast<uint8_t>((i * 7U + 3U) & 1U);
      }
      (void)code.encode(info.span(), cw.span());
      for (std::size_t f = 0; f < FRAMES; ++f)
      {
        for (std::size_t j = 0; j < PN; ++j)
        {
          llrs[f * PN + j] = (cw[j] != 0U) ? -4.0f : 4.0f;
        }
        llrs[f * PN + (17 + f) % PN] = -llrs[f * PN + (17 + f) % PN];
        llrs[f * PN + (93 + f) % PN] = -llrs[f * PN + (93 + f) % PN];
      }
      const double one = measure_msps(FRAMES * PK, 60, [&]()
                                      {
                                        for (std::size_t f = 0; f < FRAMES; ++f)
                                        {
                                          (void)dec.decode(code, llrs.span().subspan(f * PN, PN), out.span().subspan(f * PK, PK), 1);
                                        }
                                        sink += static_cast<float>(out[0]);
                                      });
      const double bat = measure_msps(FRAMES * PK, 60, [&]()
                                      {
                                        (void)dec.decode_batch(code, llrs.span(), out.span(), FRAMES);
                                        sink += static_cast<float>(out[0]);
                                      });
      std::printf("Polar-256 SC   per-frame %8.1f | batch(8) %8.1f  (%.2fx)\n", one, bat, bat / one);
    }

    // QC-LDPC 802.11n N=648 R=1/2, z=27.
    {
      qc_ldpc_code_t code;
      (void)code.configure_ieee80211_n648(wlan_ldpc_rate_e::r1_2);
      ldpc_decoder_t dec;
      (void)dec.configure(code, sig::batch_e::enabled);
      const std::size_t n = code.codeword_size();
      const std::size_t k = code.info_size();
      aligned_buffer_t<uint8_t> info(k, 0U);
      aligned_buffer_t<uint8_t> cw(n);
      aligned_buffer_t<float> llrs(FRAMES * n);
      aligned_buffer_t<uint8_t> out(FRAMES * k);
      for (std::size_t i = 0; i < k; ++i)
      {
        info[i] = static_cast<uint8_t>((i * 5U + 1U) & 1U);
      }
      (void)code.encode(info.span(), cw.span());
      for (std::size_t f = 0; f < FRAMES; ++f)
      {
        for (std::size_t j = 0; j < n; ++j)
        {
          llrs[f * n + j] = (cw[j] != 0U) ? -3.0f : 3.0f;
        }
        for (std::size_t e = 0; e < 12; ++e)
        {
          const std::size_t idx = f * n + (e * 53 + f * 7) % n;
          llrs[idx] = -llrs[idx];
        }
      }
      const double one = measure_msps(FRAMES * k, 30, [&]()
                                      {
                                        for (std::size_t f = 0; f < FRAMES; ++f)
                                        {
                                          (void)dec.decode(code, llrs.span().subspan(f * n, n), out.span().subspan(f * k, k), 15, 0.75f);
                                        }
                                        sink += static_cast<float>(out[0]);
                                      });
      const double bat = measure_msps(FRAMES * k, 30, [&]()
                                      {
                                        (void)dec.decode_batch(code, llrs.span(), out.span(), FRAMES, 15, 0.75f);
                                        sink += static_cast<float>(out[0]);
                                      });
      std::printf("LDPC-648 r1/2  per-frame %8.1f | batch(8) %8.1f  (%.2fx)\n", one, bat, bat / one);
    }

    // LTE turbo K=512, 6 iterations.
    {
      turbo_encoder_t enc;
      (void)enc.configure_lte(512);
      turbo_decoder_t dec;
      (void)dec.configure_lte(512, sig::batch_e::enabled);
      const std::size_t k = dec.block_size();
      const std::size_t n = dec.coded_size();
      aligned_buffer_t<uint8_t> info(k, 0U);
      aligned_buffer_t<uint8_t> coded(n);
      aligned_buffer_t<float> llrs(FRAMES * n);
      aligned_buffer_t<uint8_t> out(FRAMES * k);
      for (std::size_t i = 0; i < k; ++i)
      {
        info[i] = static_cast<uint8_t>((i * 3U + 2U) & 1U);
      }
      (void)enc.encode(info.span(), coded.span());
      for (std::size_t f = 0; f < FRAMES; ++f)
      {
        for (std::size_t j = 0; j < n; ++j)
        {
          llrs[f * n + j] = (coded[j] != 0U) ? -2.5f : 2.5f;
        }
        for (std::size_t e = 0; e < 20; ++e)
        {
          const std::size_t idx = f * n + (e * 71 + f * 11) % n;
          llrs[idx] = -llrs[idx];
        }
      }
      const double one = measure_msps(FRAMES * k, 20, [&]()
                                      {
                                        for (std::size_t f = 0; f < FRAMES; ++f)
                                        {
                                          (void)dec.decode(llrs.span().subspan(f * n, n), out.span().subspan(f * k, k), 6);
                                        }
                                        sink += static_cast<float>(out[0]);
                                      });
      const double bat = measure_msps(FRAMES * k, 20, [&]()
                                      {
                                        (void)dec.decode_batch(llrs.span(), out.span(), FRAMES, 6);
                                        sink += static_cast<float>(out[0]);
                                      });
      std::printf("Turbo-512 i=6  per-frame %8.1f | batch(8) %8.1f  (%.2fx)\n", one, bat, bat / one);
    }
  }

  std::printf("\nsigcpp Layer 2 Pipelines & Layer 3 Double-Mapped VM Ring Throughput\n");
  std::printf("--------------------------------------------------------------------------------\n");
  {
    (void)simd::reset_arch();
    constexpr auto LP33 = design_fir_lowpass<float, 33>(0.10, window_e::blackman_harris_4);
    nco_t<float> lo(0.11f);
    fir_decimator_t<std::complex<float>, float, 33> decim(LP33, 4);
    agc_t<std::complex<float>> agc(1.0f, 0.02f);
    auto ddc_pipe = ci16_to_cf32_stage() | mix_down_stage(lo) | decim | agc;
    aligned_buffer_t<std::complex<float>> pipe_out(N / 4 + 1);

    const double pipe_msps = measure_msps(N, 2000, [&]()
                                          {
                                            const auto io = ddc_pipe.process(iq16.span(), pipe_out.span());
                                            sink += pipe_out[io.produced > 0 ? 0 : 0].real();
                                          });

    vm_ring_buffer_t<std::complex<float>> ring;
    (void)ring.configure(N * 2);
    const double ring_msps = measure_msps(N, 4000, [&]()
                                          {
                                            const std::size_t pushed = ring.push(a.span());
                                            const auto r = ring.read_span();
                                            sink += r.empty() ? 0.0f : r[0].real();
                                            ring.commit_read(pushed);
                                          });

    std::printf("DDC operator| (ci16->mix->fir33/4->agc): %8.1f MSPS in | vm_ring SPSC: %8.1f MSPS\n",
                pipe_msps, ring_msps);
  }

  // ---------------------------------------------------------------------------
  // Awkward FFT lengths.
  //
  // Benchmarking powers of two alone hides precisely the cases a mixed-radix
  // implementation gets wrong. Each row below names how the length is routed,
  // so a regression points at the stage that caused it, and the per-point cost
  // is what to compare across rows -- not the microseconds, which scale with N.
  // ---------------------------------------------------------------------------
  {
    struct fft_case_t
    {
      std::size_t n;
      const char* routing;
    };
    constexpr std::array<fft_case_t, 18> CASES{{
        {256, "pow2, 4 radix-4"},
        {512, "pow2 + radix-2 tail"},
        {1024, "pow2, 5 radix-4"},
        {2048, "pow2 + radix-2 tail"},
        {4096, "pow2, 6 radix-4"},
        {1200, "5-smooth"},
        {3840, "5-smooth"},
        {1400, "radix-7"},
        {3584, "radix-7"},
        {2016, "63 * 32, radix-7"},
        {4032, "63 * 64, radix-7"},
        {1408, "radix-11"},
        {2156, "radix-7 and 11"},
        {1183, "radix-7 and 13"},
        {1536, "LTE K, 5-smooth"},
        {6144, "LTE K, 5-smooth"},
        {1009, "prime, Bluestein"},
        {2039, "prime, rough n-1"},
    }};

    std::printf("\n");
    std::printf("FFT across awkward lengths (MSPS, and nanoseconds per point)\n");
    std::printf("%-7s %-22s", "N", "routing");
    for (const auto arch : simd::supported_archs())
    {
      std::printf(" %14s", simd::to_string(arch).data());
    }
    std::printf("\n%s\n", std::string(30 + 15 * simd::supported_archs().size(), '-').c_str());

    for (const auto& fc : CASES)
    {
      aligned_buffer_t<std::complex<float>> fin(fc.n);
      aligned_buffer_t<std::complex<float>> fout(fc.n);
      for (std::size_t i = 0; i < fc.n; ++i)
      {
        fin[i] = a[i % N];
      }

      std::printf("%-7zu %-22s", fc.n, fc.routing);
      for (const auto arch : simd::supported_archs())
      {
        (void)simd::select_arch(arch);
        fft_plan_t<float> plan; // planned for this target, as a process on it would
        if (!plan.configure(fc.n))
        {
          std::printf("  configure failed");
          continue;
        }
        const int iters = static_cast<int>(std::max<std::size_t>(200, 4000000 / fc.n));
        const double msps = measure_msps(fc.n, iters, [&]()
                                         {
                                           (void)plan.forward(fin.span(), fout.span());
                                           sink += fout[1].real();
                                         });
        std::printf(" %8.1f/%4.2f", msps, msps > 0.0 ? 1000.0 / msps : 0.0);
      }
      std::printf("\n");
    }
    (void)simd::reset_arch();
  }

  // ---------------------------------------------------------------------------
  // FEC throughput at equal quality.
  //
  // A decoder speed with no error rate beside it is not a result: iterating
  // fewer times, or quantizing harder, buys throughput by giving away coding
  // gain. So every row here is measured on a real AWGN channel at a fixed
  // Eb/N0 and reports the bit and block error rate it achieved next to the
  // megabits it achieved them at. The int16 path exists to be twice as fast,
  // and the only way to see that it is not also worse is to print both.
  // ---------------------------------------------------------------------------
  {
    constexpr std::size_t K = 512;
    constexpr std::size_t FRAMES = 32;
    constexpr std::size_t BLOCK_SETS = 8;

    turbo_encoder_t enc(K);
    turbo_decoder_t dec;
    (void)dec.configure_lte(K, sig::batch_e::enabled);
    const std::size_t n = enc.coded_size();
    const double rate = static_cast<double>(K) / static_cast<double>(n);

    std::printf("\n");
    std::printf("LTE turbo at equal quality, K=%zu, 8 iterations, QPSK over AWGN\n", K);
    std::printf("(real transport blocks: %zu data bits + gCRC24B, which is what makes the\n", K - 24);
    std::printf(" CRC-aided stop row meaningful -- on blocks carrying no CRC the hook can\n");
    std::printf(" never fire and measures only its own overhead)\n");
    std::printf("%-8s %-22s %10s %12s %10s\n", "Eb/N0", "path", "Mbps", "BER", "BLER");
    std::printf("%s\n", std::string(66, '-').c_str());

    for (const double ebn0 : {0.5, 1.0, 1.5})
    {
      const auto n0 = static_cast<float>(eb_n0_to_noise_variance(ebn0, 2.0 * rate));

      // One fixed set of channel realizations, decoded by every path, so the
      // error rates differ only by the arithmetic.
      aligned_buffer_t<float> llrs(FRAMES * BLOCK_SETS * n);
      aligned_buffer_t<uint8_t> tx(FRAMES * BLOCK_SETS * K);
      {
        prng_t rng(0xBEEFu);
        channel_sim_t<float> chan(0xC0DEu);
        chan.set_noise_variance(n0);
        psk_modem_t<float, 4> qpsk;
        aligned_buffer_t<uint8_t> info(K);
        aligned_buffer_t<uint8_t> coded(n);
        aligned_buffer_t<std::complex<float>> sym(n / 2);
        aligned_buffer_t<float> one_llr(n);
        for (std::size_t f = 0; f < FRAMES * BLOCK_SETS; ++f)
        {
          for (std::size_t i = 0; i < K - 24; ++i)
          {
            info[i] = static_cast<uint8_t>(rng.next_u64() & 1U);
          }
          (void)crc24b_lte_t::attach_bits(info.span().first(K - 24), info.span());
          for (std::size_t i = 0; i < K; ++i)
          {
            tx[f * K + i] = info[i];
          }
          (void)enc.encode(info.span(), coded.span());
          (void)qpsk.modulate_bits(coded.span(), sym.span());
          (void)chan.apply(sym.span(), sym.span());
          (void)qpsk.demodulate_llr(sym.span(), n0, one_llr.span());
          std::copy_n(one_llr.data(), n, llrs.data() + f * n);
        }
      }

      aligned_buffer_t<uint8_t> out(FRAMES * BLOCK_SETS * K);
      const auto report = [&](const char* name, auto&& run)
      {
        const double mbps = measure_msps(FRAMES * BLOCK_SETS * K, 8, [&]()
                                         {
                                           run();
                                           sink += static_cast<float>(out[0]);
                                         });
        run();
        std::size_t bit_errors = 0;
        std::size_t block_errors = 0;
        for (std::size_t f = 0; f < FRAMES * BLOCK_SETS; ++f)
        {
          std::size_t e = 0;
          for (std::size_t i = 0; i < K; ++i)
          {
            e += (tx[f * K + i] != out[f * K + i]) ? 1U : 0U;
          }
          bit_errors += e;
          block_errors += e != 0U ? 1U : 0U;
        }
        const double total = static_cast<double>(FRAMES * BLOCK_SETS * K);
        std::printf("%-8.2f %-22s %10.2f %12.3e %10.4f\n", ebn0, name, mbps,
                    static_cast<double>(bit_errors) / total,
                    static_cast<double>(block_errors) / static_cast<double>(FRAMES * BLOCK_SETS));
      };

      report("single-frame f32", [&]
             {
               for (std::size_t f = 0; f < FRAMES * BLOCK_SETS; ++f)
               {
                 (void)dec.decode(llrs.span().subspan(f * n, n), out.span().subspan(f * K, K), 8);
               }
             });
      report("batch-8 f32", [&]
             {
               (void)dec.decode_batch(llrs.span(), out.span(), FRAMES * BLOCK_SETS, 8, sig::log_map_e::max_log);
             });
      report("batch-16 int16", [&]
             {
               (void)dec.decode_batch_i16(llrs.span(), out.span(), FRAMES * BLOCK_SETS, 8);
             });
      report("single-frame + CRC stop", [&]
             {
               for (std::size_t f = 0; f < FRAMES * BLOCK_SETS; ++f)
               {
                 (void)dec.decode(llrs.span().subspan(f * n, n), out.span().subspan(f * K, K), 8, sig::log_map_e::max_log,
                                  lte_crc24b_stop_hook());
               }
             });
      std::printf("\n");
    }
  }

  (void)sink;
  (void)simd::reset_arch();
  return 0;
}
