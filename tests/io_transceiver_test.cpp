// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/sig.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;

namespace
{

struct temp_dir_guard_t
{
  std::filesystem::path dir;

  explicit temp_dir_guard_t(const char* tag)
  {
    dir = std::filesystem::temp_directory_path() / ("sigcpp_io_" + std::string{tag});
    std::filesystem::create_directories(dir);
  }

  ~temp_dir_guard_t()
  {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

} // namespace

TEST_CASE("iq_file_reader_t and iq_file_writer_t stream cf32, ci16, and cu8 with zero steady-state allocations", "[io][iq]")
{
  temp_dir_guard_t tmp("raw_iq");
  constexpr std::size_t N = 4096;

  aligned_buffer_t<std::complex<float>> tx(N);
  nco_t<float> osc(0.0625f);
  osc.generate(tx.span());
  simd::complex_scale(tx.span(), 0.75f, tx.span());

  for (const auto fmt : {wire_format_e::cf32_le, wire_format_e::ci16_le, wire_format_e::cu8})
  {
    const auto path = (tmp.dir / ("test_" + std::string{sigmf_datatype_string(fmt)} + ".bin")).string();

    {
      iq_file_writer_t writer;
      REQUIRE(writer.open(path, fmt).has_value());

      test::alloc_guard_t guard;
      REQUIRE(writer.write_cf32(tx.span()).value() == N);
      REQUIRE(guard.allocations() == 0U);
      REQUIRE(writer.samples_written() == N);
      writer.close();
    }

    aligned_buffer_t<std::complex<float>> rx(N);
    {
      iq_file_reader_t reader;
      REQUIRE(reader.open(path, fmt).has_value());
      REQUIRE(reader.total_samples() == N);

      test::alloc_guard_t guard;
      REQUIRE(reader.read_cf32(rx.span()).value() == N);
      REQUIRE(guard.allocations() == 0U);
      REQUIRE(reader.eof());

      // Random-access seek check:
      REQUIRE(reader.seek_sample(123).has_value());
      std::array<std::complex<float>, 1> one{};
      REQUIRE(reader.read_cf32(one).value() == 1U);
      const float seek_tol = (fmt == wire_format_e::cu8) ? 0.02f : 1e-4f;
      REQUIRE_THAT(one[0].real(), WithinAbs(tx[123].real(), seek_tol));
      REQUIRE_THAT(one[0].imag(), WithinAbs(tx[123].imag(), seek_tol));
    }

    const float tol = (fmt == wire_format_e::cu8) ? 0.02f : 1e-4f;
    for (std::size_t i = 0; i < N; ++i)
    {
      REQUIRE_THAT(rx[i].real(), WithinAbs(tx[i].real(), tol));
      REQUIRE_THAT(rx[i].imag(), WithinAbs(tx[i].imag(), tol));
    }
  }
}

TEST_CASE("wav_reader_t and wav_writer_t handle PCM16/float32 mono audio and stereo IQ baseband", "[io][wav]")
{
  temp_dir_guard_t tmp("wav");

  SECTION("Stereo PCM16 I/Q WAV round-trip")
  {
    const auto path = (tmp.dir / "baseband_iq.wav").string();
    constexpr std::size_t N = 2048;
    aligned_buffer_t<std::complex<float>> iq(N);
    nco_t<float> osc(1000.0f, 48000.0f);
    osc.generate(iq.span());
    simd::complex_scale(iq.span(), 0.5f, iq.span());

    {
      wav_writer_t writer;
      REQUIRE(writer.open(path, 48000, 2, wav_encoding_e::pcm16).has_value());
      test::alloc_guard_t guard;
      REQUIRE(writer.write_iq_cf32(iq.span()).value() == N);
      REQUIRE(guard.allocations() == 0U);
      writer.close();
    }

    wav_reader_t reader;
    REQUIRE(reader.open(path).has_value());
    REQUIRE(reader.info().sample_rate_hz == 48000U);
    REQUIRE(reader.info().num_channels == 2U);
    REQUIRE(reader.info().encoding == wav_encoding_e::pcm16);
    REQUIRE(reader.info().num_frames == N);

    aligned_buffer_t<std::complex<float>> rx(N);
    test::alloc_guard_t guard;
    REQUIRE(reader.read_iq_cf32(rx.span()).value() == N);
    REQUIRE(guard.allocations() == 0U);

    for (std::size_t i = 0; i < N; ++i)
    {
      REQUIRE_THAT(rx[i].real(), WithinAbs(iq[i].real(), 1e-4f));
      REQUIRE_THAT(rx[i].imag(), WithinAbs(iq[i].imag(), 1e-4f));
    }
  }

  SECTION("Mono IEEE Float32 WAV round-trip + seek_frame")
  {
    const auto path = (tmp.dir / "mono_f32.wav").string();
    constexpr std::size_t N = 1024;
    aligned_buffer_t<float> mono(N);
    for (std::size_t i = 0; i < N; ++i)
    {
      mono[i] = 0.8f * std::sin(TWO_PI<float> * 0.03f * static_cast<float>(i));
    }

    wav_writer_t writer;
    REQUIRE(writer.open(path, 96000, 1, wav_encoding_e::ieee_float32).has_value());
    REQUIRE(writer.write_f32(mono.span()).value() == N);
    writer.close();

    wav_reader_t reader;
    REQUIRE(reader.open(path).has_value());
    REQUIRE(reader.info().sample_rate_hz == 96000U);
    REQUIRE(reader.info().num_channels == 1U);
    REQUIRE(reader.info().encoding == wav_encoding_e::ieee_float32);

    aligned_buffer_t<float> rx(N);
    REQUIRE(reader.read_f32(rx.span()).value() == N);
    for (std::size_t i = 0; i < N; ++i)
    {
      REQUIRE_THAT(rx[i], WithinAbs(mono[i], 1e-6f));
    }

    REQUIRE(reader.seek_frame(200).has_value());
    std::array<float, 4> sub{};
    REQUIRE(reader.read_f32(sub).value() == 4U);
    REQUIRE_THAT(sub[0], WithinAbs(mono[200], 1e-6f));
    REQUIRE_THAT(sub[3], WithinAbs(mono[203], 1e-6f));
  }
}

TEST_CASE("sigmf_writer_t and sigmf_reader_t preserve metadata, captures, annotations, and ci16 samples", "[io][sigmf]")
{
  temp_dir_guard_t tmp("sigmf");
  const auto stem = (tmp.dir / "burst_capture").string();

  constexpr std::size_t N = 2000;
  aligned_buffer_t<std::complex<float>> samples(N);
  nco_t<float> osc(0.05f);
  osc.generate(samples.span());
  simd::complex_scale(samples.span(), 0.6f, samples.span());

  sigmf_metadata_t meta;
  meta.global.datatype = wire_format_e::ci16_le;
  meta.global.sample_rate_hz = 2.0e6;
  meta.global.description = "QPSK Burst \"Alpha\"";
  meta.global.author = "sigcpp-test";
  meta.global.hw = "Simulated RF Front-End";
  meta.captures.push_back({.sample_start = 0, .frequency_hz = 915.0e6, .has_frequency = true, .datetime = "2026-12-09T00:00:00Z"});

  {
    sigmf_writer_t writer;
    REQUIRE(writer.open(stem, meta).has_value());
    REQUIRE(writer.write_cf32(samples.span()).value() == N);
    writer.add_annotation({
        .sample_start = 250,
        .sample_count = 1000,
        .freq_lower_edge_hz = 914.9e6,
        .freq_upper_edge_hz = 915.1e6,
        .has_freq_bounds = true,
        .label = "ZC_PKT_0",
        .comment = "CRC-32 + LDPC packet",
    });
    REQUIRE(writer.close().has_value());
  }

  sigmf_reader_t reader;
  REQUIRE(reader.open(stem + ".sigmf-meta").has_value());
  REQUIRE(reader.datatype() == wire_format_e::ci16_le);
  REQUIRE_THAT(reader.sample_rate_hz(), WithinAbs(2.0e6, 1.0));
  REQUIRE(reader.metadata().global.description == "QPSK Burst \"Alpha\"");
  REQUIRE(reader.metadata().captures.size() == 1U);
  REQUIRE_THAT(reader.metadata().captures[0].frequency_hz, WithinAbs(915.0e6, 1.0));
  REQUIRE(reader.metadata().annotations.size() == 1U);
  REQUIRE(reader.metadata().annotations[0].label == "ZC_PKT_0");
  REQUIRE(reader.metadata().annotations[0].sample_start == 250ULL);
  REQUIRE(reader.metadata().annotations[0].sample_count == 1000ULL);
  REQUIRE(reader.metadata().annotations[0].has_freq_bounds);
  REQUIRE(reader.total_samples() == N);

  aligned_buffer_t<std::complex<float>> loaded(N);
  REQUIRE(reader.read_cf32(loaded.span()).value() == N);
  for (std::size_t i = 0; i < N; ++i)
  {
    REQUIRE_THAT(loaded[i].real(), WithinAbs(samples[i].real(), 1e-4f));
    REQUIRE_THAT(loaded[i].imag(), WithinAbs(samples[i].imag(), 1e-4f));
  }
}

TEST_CASE("End-to-end packet transceiver recovers CRC-32 + scrambled + QC-LDPC + RRC/QPSK frame over RF channel", "[e2e][transceiver]")
{
  // Full stack integration:
  // Payload bytes -> CRC-32 -> IEEE 802.11 Scrambler -> QC-LDPC N=648 R=1/2
  // -> Zadoff-Chu Preamble + QPSK Data -> RRC TX Interpolator (4x) -> sigmf_writer
  // -> sigmf_reader -> channel_sim_t (CFO + phase + AWGN) -> operator| RX Front-End
  // (AGC | RRC Matched Filter) -> Frame Correlator (ZC Peak + CFO/Phase Acquisition)
  // -> Soft Max-Log LLR Demapper -> Layered Min-Sum LDPC -> Descrambler -> CRC-32 verify!

  const std::string payload_str = "sigcpp permissive DSP+FEC+SDR end-to-end transceiver check! #42";
  static_assert(648 / 2 == 324); // QC-LDPC N=648 R=1/2 holds K = 324 bits = 40.5 bytes -> use 36 bytes (288 bits) + 4 byte CRC-32 = 320 info bits + 4 tail bits!
  constexpr std::size_t PAYLOAD_BYTES = 36;
  constexpr std::size_t FRAMED_BYTES = PAYLOAD_BYTES + 4; // + CRC-32
  constexpr std::size_t LDPC_K = 324;
  constexpr std::size_t LDPC_N = 648;
  constexpr std::size_t NUM_DATA_SYMS = LDPC_N / 2; // 324 QPSK symbols
  constexpr std::size_t PREAMBLE_LEN = 67;          // Zadoff-Chu prime length 67
  constexpr std::size_t SPS = 4;

  std::array<uint8_t, FRAMED_BYTES> tx_frame{};
  for (std::size_t i = 0; i < PAYLOAD_BYTES; ++i)
  {
    tx_frame[i] = static_cast<uint8_t>(payload_str[i % payload_str.size()]);
  }
  const uint32_t tx_crc = crc32_t::compute(std::span<const uint8_t>{tx_frame.data(), PAYLOAD_BYTES});
  tx_frame[PAYLOAD_BYTES + 0] = static_cast<uint8_t>((tx_crc >> 24) & 0xFFU);
  tx_frame[PAYLOAD_BYTES + 1] = static_cast<uint8_t>((tx_crc >> 16) & 0xFFU);
  tx_frame[PAYLOAD_BYTES + 2] = static_cast<uint8_t>((tx_crc >> 8) & 0xFFU);
  tx_frame[PAYLOAD_BYTES + 3] = static_cast<uint8_t>(tx_crc & 0xFFU);

  std::array<uint8_t, LDPC_K> info_bits{};
  REQUIRE(unpack_bits(tx_frame, std::span<uint8_t>{info_bits.data(), FRAMED_BYTES * 8U}).has_value());

  auto tx_scram = additive_scrambler_t::ieee80211(0x5DU);
  tx_scram.process_bits(info_bits, info_bits);

  qc_ldpc_code_t ldpc(wlan_ldpc_rate_e::r1_2);
  REQUIRE(ldpc.valid());

  std::array<uint8_t, LDPC_N> coded_bits{};
  REQUIRE(ldpc.encode(info_bits, coded_bits).has_value());

  psk_modem_t<float, 4> qpsk;
  std::array<std::complex<float>, NUM_DATA_SYMS> data_syms{};
  REQUIRE(qpsk.modulate_bits(coded_bits, data_syms).value() == NUM_DATA_SYMS);

  std::array<std::complex<float>, PREAMBLE_LEN> zc_preamble{};
  REQUIRE(fill_zadoff_chu<float>(/*root=*/7, zc_preamble).has_value());

  constexpr std::size_t GUARD_SYMS = 40;
  constexpr std::size_t TOTAL_SYMS = GUARD_SYMS + PREAMBLE_LEN + NUM_DATA_SYMS + GUARD_SYMS;
  aligned_buffer_t<std::complex<float>> tx_syms(TOTAL_SYMS, std::complex<float>{0.0f, 0.0f});
  std::copy_n(zc_preamble.data(), PREAMBLE_LEN, tx_syms.data() + GUARD_SYMS);
  std::copy_n(data_syms.data(), NUM_DATA_SYMS, tx_syms.data() + GUARD_SYMS + PREAMBLE_LEN);

  constexpr auto RRC_TAPS = design_rrc<float, 49>(static_cast<double>(SPS), 0.35);
  fir_interpolator_t<std::complex<float>, float> tx_interp(RRC_TAPS, SPS, sig::tap_gain_e::as_given);
  aligned_buffer_t<std::complex<float>> tx_iq(TOTAL_SYMS * SPS);
  REQUIRE(tx_interp.process(tx_syms.span(), tx_iq.span()).produced == tx_iq.size());

  // Archive TX waveform to SigMF, then stream back through simulated RF channel + Layer 2 RX pipeline:
  temp_dir_guard_t tmp("e2e_sigmf");
  const auto dataset = (tmp.dir / "e2e_packet").string();
  {
    sigmf_metadata_t meta;
    meta.global.datatype = wire_format_e::cf32_le;
    meta.global.sample_rate_hz = 1.0e6;
    meta.global.description = "E2E QPSK + LDPC Packet";
    sigmf_writer_t writer;
    REQUIRE(writer.open(dataset, meta).has_value());
    REQUIRE(writer.write_cf32(tx_iq.span()).value() == tx_iq.size());
    REQUIRE(writer.close().has_value());
  }

  sigmf_reader_t reader;
  REQUIRE(reader.open(dataset).has_value());
  aligned_buffer_t<std::complex<float>> rx_wire(reader.total_samples());
  REQUIRE(reader.read_cf32(rx_wire.span()).value() == tx_iq.size());

  // Apply non-trivial RF channel: attenuation + CFO (+0.0003 cyc/samp) + phase rotation + AWGN:
  channel_sim_t<float> chan(202606);
  const float rx_amp = 0.2f;
  const float cfo_norm = 0.0003f;
  const float n0_sym = static_cast<float>(eb_n0_to_noise_variance(4.5, 1.0)); // R=1/2 * 2 bits/sym = 1 bit/sym
  simd::complex_scale(rx_wire.span(), rx_amp, rx_wire.span());
  chan.set_cfo(cfo_norm, 0.9f);
  // Unit-energy matched-filter pair (sum(RRC^2) == 1): symbol output noise variance == sample variance.
  chan.set_noise_variance(n0_sym * rx_amp * rx_amp);
  REQUIRE(chan.apply(rx_wire.span(), rx_wire.span()) == rx_wire.size());

  // Layer 2 RX front-end: Log AGC | RRC Matched Filter:
  agc_t<std::complex<float>> rx_agc(1.0f, 0.02f);
  fir_t<std::complex<float>, float, 49> rx_mf(RRC_TAPS);
  auto rx_fe = rx_agc | rx_mf;
  aligned_buffer_t<std::complex<float>> mf_iq(rx_wire.size());
  REQUIRE(rx_fe.process(rx_wire.span(), mf_iq.span()).produced == mf_iq.size());

  // Oversampled ZC correlator to locate frame start + sample phase + LS complex gain:
  frame_correlator_t<float> corr(zc_preamble, /*threshold=*/0.45f);
  std::size_t best_idx = 0;
  float best_score = 0.0f;
  std::complex<float> best_h{1.0f, 0.0f};

  // Evaluate each SPS polyphase branch separately so the correlator aligns to exact symbol spacing:
  for (std::size_t phase = 0; phase < SPS; ++phase)
  {
    corr.reset();
    for (std::size_t i = phase; i < mf_iq.size(); i += SPS)
    {
      const auto det = corr.step(mf_iq[i]);
      if (det.detected && det.score > best_score)
      {
        best_score = det.score;
        best_idx = i + SPS; // First data symbol immediately follows last preamble symbol!
        best_h = det.channel_gain();
      }
    }
  }

  REQUIRE(best_score > 0.55f);
  REQUIRE(best_idx + (NUM_DATA_SYMS - 1) * SPS < mf_iq.size());

  // Normalize amplitude from preamble gain `|best_h|`, seed Costas from midpoint-extrapolated phase
  // and symbol-rate CFO, then track residual CFO/phase across payload symbols:
  costas_loop_t<float> costas(costas_mode_e::qpsk, 0.025);
  const float inv_gain = 1.0f / std::max(std::abs(best_h), 1e-4f);
  const float init_freq = TWO_PI<float> * cfo_norm * static_cast<float>(SPS);
  const float init_phase = std::arg(best_h) + 0.5f * static_cast<float>(PREAMBLE_LEN + 1) * init_freq;
  costas.reset(init_phase);
  costas.set_normalized_frequency(init_freq * INV_TWO_PI<float>);

  std::array<std::complex<float>, NUM_DATA_SYMS> rx_syms{};
  for (std::size_t s = 0; s < NUM_DATA_SYMS; ++s)
  {
    rx_syms[s] = costas.step(mf_iq[best_idx + s * SPS] * inv_gain);
  }

  // Soft-decision QPSK LLR demapping -> Layered Min-Sum QC-LDPC -> Descramble -> CRC-32 check:
  std::array<llr8_t, LDPC_N> rx_llrs{};
  REQUIRE(qpsk.demodulate_llr8(rx_syms, n0_sym, 8.0f, rx_llrs).value() == LDPC_N);

  ldpc_decoder_t ldpc_dec(ldpc);
  std::array<uint8_t, LDPC_K> dec_info{};
  const auto dec_res = ldpc_dec.decode(ldpc, rx_llrs, dec_info, /*max_iterations=*/25);
  REQUIRE(dec_res.has_value());
  REQUIRE(dec_res->syndrome_valid);

  auto rx_scram = additive_scrambler_t::ieee80211(0x5DU);
  rx_scram.process_bits(dec_info, dec_info);

  std::array<uint8_t, FRAMED_BYTES> rx_frame{};
  REQUIRE(pack_bits(std::span<const uint8_t>{dec_info.data(), FRAMED_BYTES * 8U}, rx_frame).has_value());

  const uint32_t rx_crc = (static_cast<uint32_t>(rx_frame[PAYLOAD_BYTES + 0]) << 24) |
                          (static_cast<uint32_t>(rx_frame[PAYLOAD_BYTES + 1]) << 16) |
                          (static_cast<uint32_t>(rx_frame[PAYLOAD_BYTES + 2]) << 8) |
                          static_cast<uint32_t>(rx_frame[PAYLOAD_BYTES + 3]);
  const uint32_t calc_crc = crc32_t::compute(std::span<const uint8_t>{rx_frame.data(), PAYLOAD_BYTES});
  REQUIRE(rx_crc == calc_crc);
  for (std::size_t i = 0; i < PAYLOAD_BYTES; ++i)
  {
    REQUIRE(rx_frame[i] == tx_frame[i]);
  }
}
