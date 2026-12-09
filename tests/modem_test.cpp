// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <bit>
#include <cmath>
#include <complex>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/modem.hpp"
#include "sig/sync/channel.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;

namespace
{

template <std::size_t Order>
constexpr auto verify_psk_energy_and_gray() noexcept -> bool
{
  psk_modem_t<double, Order> modem;
  double energy = 0.0;
  for (uint32_t b = 0; b < Order; ++b)
  {
    const auto s = modem.modulate_symbol(b);
    energy += s.real() * s.real() + s.imag() * s.imag();
  }
  if (cx::abs(energy / static_cast<double>(Order) - 1.0) > 1e-12)
  {
    return false;
  }

  // Adjacent geometric points around the unit circle must differ by strictly 1 bit.
  for (uint32_t pos = 0; pos < Order; ++pos)
  {
    const uint32_t next_pos = (pos + 1U) % Order;
    const uint32_t label_a = gray_encode(pos);
    const uint32_t label_b = gray_encode(next_pos);
    if (std::popcount(label_a ^ label_b) != 1)
    {
      return false;
    }
    if (modem.slice_symbol(modem.modulate_symbol(label_a)) != label_a)
    {
      return false;
    }
  }
  return true;
}

template <std::size_t Order>
constexpr auto verify_qam_energy_and_gray() noexcept -> bool
{
  qam_modem_t<double, Order> modem;
  double energy = 0.0;
  for (uint32_t b = 0; b < Order; ++b)
  {
    const auto s = modem.modulate_symbol(b);
    energy += s.real() * s.real() + s.imag() * s.imag();
    if (modem.slice_symbol(s) != b)
    {
      return false;
    }
  }
  if (cx::abs(energy / static_cast<double>(Order) - 1.0) > 1e-11)
  {
    return false;
  }

  // Every 2D horizontal and vertical neighbor on the PAMxPAM grid must differ by 1 bit.
  constexpr std::size_t M = qam_modem_t<double, Order>::PAM_M;
  constexpr std::size_t RB = qam_modem_t<double, Order>::RAIL_BITS;
  for (uint32_t ix = 0; ix < M; ++ix)
  {
    for (uint32_t iy = 0; iy < M; ++iy)
    {
      const uint32_t cur = (gray_encode(ix) << RB) | gray_encode(iy);
      if (ix + 1 < M)
      {
        const uint32_t right = (gray_encode(ix + 1) << RB) | gray_encode(iy);
        if (std::popcount(cur ^ right) != 1)
        {
          return false;
        }
      }
      if (iy + 1 < M)
      {
        const uint32_t up = (gray_encode(ix) << RB) | gray_encode(iy + 1);
        if (std::popcount(cur ^ up) != 1)
        {
          return false;
        }
      }
    }
  }
  return true;
}

} // namespace

TEST_CASE("PSK and square QAM constellations have unit average energy and strict 1-bit Gray adjacency", "[modem][constellation]")
{
  STATIC_REQUIRE(verify_psk_energy_and_gray<2>());
  STATIC_REQUIRE(verify_psk_energy_and_gray<4>());
  STATIC_REQUIRE(verify_psk_energy_and_gray<8>());
  STATIC_REQUIRE(verify_psk_energy_and_gray<16>());

  STATIC_REQUIRE(verify_qam_energy_and_gray<4>());
  STATIC_REQUIRE(verify_qam_energy_and_gray<16>());
  STATIC_REQUIRE(verify_qam_energy_and_gray<64>());
  STATIC_REQUIRE(verify_qam_energy_and_gray<256>());
  REQUIRE(verify_qam_energy_and_gray<4096>());
}

TEST_CASE("QPSK and 16-QAM simulated AWGN BER and soft LLR signs match theoretical erfc curves", "[modem][ber][llr]")
{
  prng_t bit_rng(20261209ULL);

  SECTION("QPSK at Eb/N0 = 6.0 dB matches 0.5 * erfc(sqrt(Eb/N0))")
  {
    constexpr std::size_t NUM_SYMS = 30000;
    constexpr std::size_t NUM_BITS = NUM_SYMS * 2;
    constexpr double EB_N0_DB = 6.0;

    psk_modem_t<float, 4> qpsk;
    aligned_buffer_t<uint8_t> tx_bits(NUM_BITS);
    aligned_buffer_t<uint8_t> rx_bits(NUM_BITS);
    aligned_buffer_t<std::complex<float>> syms(NUM_SYMS);
    aligned_buffer_t<llr8_t> llr8(NUM_BITS);

    for (std::size_t i = 0; i < NUM_BITS; ++i)
    {
      tx_bits[i] = static_cast<uint8_t>(bit_rng.next_u64() & 1ULL);
    }

    const auto n0 = static_cast<float>(eb_n0_to_noise_variance(EB_N0_DB, /*bits_per_symbol=*/2.0));
    channel_sim_t<float> chan(98765ULL);
    chan.set_noise_variance(n0);

    test::alloc_guard_t guard;
    REQUIRE(qpsk.modulate_bits(tx_bits.span(), syms.span()).value() == NUM_SYMS);
    REQUIRE(chan.apply(syms.span(), syms.span()) == NUM_SYMS);
    REQUIRE(qpsk.demodulate_hard(syms.span(), rx_bits.span()).value() == NUM_BITS);
    REQUIRE(qpsk.demodulate_llr8(syms.span(), n0, 8.0f, llr8.span()).value() == NUM_BITS);
    REQUIRE(guard.allocations() == 0u);

    std::size_t hard_errs = 0;
    std::size_t llr_errs = 0;
    for (std::size_t i = 0; i < NUM_BITS; ++i)
    {
      hard_errs += (rx_bits[i] != tx_bits[i]) ? 1U : 0U;
      llr_errs += (llr8[i].hard_bit() != tx_bits[i]) ? 1U : 0U;
    }

    const double sim_ber = static_cast<double>(hard_errs) / static_cast<double>(NUM_BITS);
    const double llr_ber = static_cast<double>(llr_errs) / static_cast<double>(NUM_BITS);
    const double theory_ber = 0.5 * std::erfc(std::sqrt(db10_to_linear(EB_N0_DB)));
    REQUIRE_THAT(sim_ber, WithinAbs(theory_ber, 7e-4));
    REQUIRE_THAT(llr_ber, WithinAbs(sim_ber, 2e-4));
  }

  SECTION("16-QAM at Eb/N0 = 8.0 dB matches Gray 16-QAM analytical BER and exact Log-MAP LLR")
  {
    constexpr std::size_t NUM_SYMS = 15000;
    constexpr std::size_t NUM_BITS = NUM_SYMS * 4;
    constexpr double EB_N0_DB = 8.0;

    qam_modem_t<float, 16> qam16;
    aligned_buffer_t<uint8_t> tx_bits(NUM_BITS);
    aligned_buffer_t<uint8_t> rx_bits(NUM_BITS);
    aligned_buffer_t<std::complex<float>> syms(NUM_SYMS);
    aligned_buffer_t<float> llr_exact(NUM_BITS);

    for (std::size_t i = 0; i < NUM_BITS; ++i)
    {
      tx_bits[i] = static_cast<uint8_t>(bit_rng.next_u64() & 1ULL);
    }

    const auto n0 = static_cast<float>(eb_n0_to_noise_variance(EB_N0_DB, /*bits_per_symbol=*/4.0));
    channel_sim_t<float> chan(54321ULL);
    chan.set_noise_variance(n0);

    test::alloc_guard_t guard;
    REQUIRE(qam16.modulate_bits(tx_bits.span(), syms.span()).value() == NUM_SYMS);
    (void)chan.apply(syms.span(), syms.span());
    REQUIRE(qam16.demodulate_hard(syms.span(), rx_bits.span()).value() == NUM_BITS);
    REQUIRE(qam16.demodulate_llr(syms.span(), n0, llr_exact.span(), /*exact_log_map=*/true).value() == NUM_BITS);
    REQUIRE(guard.allocations() == 0u);

    std::size_t errs = 0;
    std::size_t llr_errs = 0;
    for (std::size_t i = 0; i < NUM_BITS; ++i)
    {
      errs += (rx_bits[i] != tx_bits[i]) ? 1U : 0U;
      const uint8_t lbit = llr_exact[i] < 0.0f ? 1U : 0U;
      llr_errs += (lbit != tx_bits[i]) ? 1U : 0U;
    }

    const double sim_ber = static_cast<double>(errs) / static_cast<double>(NUM_BITS);
    const double llr_ber = static_cast<double>(llr_errs) / static_cast<double>(NUM_BITS);
    // Leading Gray 16-QAM term: (3/8) * erfc(sqrt((2/5) * Eb/N0)).
    const double theory_ber = 0.375 * std::erfc(std::sqrt(0.4 * db10_to_linear(EB_N0_DB)));
    REQUIRE_THAT(sim_ber, WithinAbs(theory_ber, 2e-3));
    REQUIRE_THAT(llr_ber, WithinAbs(sim_ber, 2e-4));
  }
}

TEST_CASE("dpsk_modem_t and gfsk_modulator_t/demodulator_t recover non-coherent bitstreams under phase offsets", "[modem][dpsk][fsk]")
{
  prng_t rng(444);
  constexpr std::size_t N_BITS = 400;
  aligned_buffer_t<uint8_t> tx_bits(N_BITS);
  aligned_buffer_t<uint8_t> rx_bits(N_BITS);
  for (std::size_t i = 0; i < N_BITS; ++i)
  {
    tx_bits[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
  }

  SECTION("DQPSK immune to arbitrary static carrier phase rotation")
  {
    dpsk_modem_t<float, 4> tx_dpsk;
    dpsk_modem_t<float, 4> rx_dpsk;
    aligned_buffer_t<std::complex<float>> syms(N_BITS / 2);

    REQUIRE(tx_dpsk.modulate_bits(tx_bits.span(), syms.span()).value() == N_BITS / 2);
    const auto rot = std::polar(1.0f, 2.13f);
    for (auto& s : syms)
    {
      s *= rot;
    }
    REQUIRE(rx_dpsk.demodulate_hard(syms.span(), rx_bits.span()).value() == N_BITS);

    // Skip symbol 0 startup reference transition; remaining 398 bits must match 100%.
    for (std::size_t i = 2; i < N_BITS; ++i)
    {
      REQUIRE(rx_bits[i] == tx_bits[i]);
    }
  }

  SECTION("MSK and Bluetooth GFSK constant-envelope modulation and FM discrimination")
  {
    constexpr std::size_t SPS = 8;
    // MSK (gaussian_bt = 0.0) has zero pulse-filter group delay -> direct symbol alignment.
    gfsk_modulator_t<float> msk_mod(SPS, /*h=*/0.5, /*gaussian_bt=*/0.0);
    gfsk_demodulator_t<float> msk_dem(SPS, /*h=*/0.5);
    aligned_buffer_t<std::complex<float>> iq(N_BITS * SPS);

    test::alloc_guard_t guard;
    REQUIRE(msk_mod.modulate_bits(tx_bits.span(), iq.span()).value() == N_BITS * SPS);
    for (const auto& s : iq)
    {
      REQUIRE_THAT(std::abs(s), WithinAbs(1.0f, 1e-5f));
    }
    // Rotate by static phase offset: FM discriminator must remain completely unaffected.
    const auto rot = std::polar(0.7f, -1.4f);
    for (auto& s : iq)
    {
      s *= rot;
    }
    REQUIRE(msk_dem.demodulate_hard(iq.span(), rx_bits.span()).value() == N_BITS);
    REQUIRE(guard.allocations() == 0u);

    for (std::size_t i = 1; i < N_BITS; ++i)
    {
      REQUIRE(rx_bits[i] == tx_bits[i]);
    }

    // GFSK (BT = 0.5, span = 4 symbols -> group delay = (4*SPS)/2 = 2 symbols).
    gfsk_modulator_t<float> gfsk_mod(SPS, 0.5, /*gaussian_bt=*/0.5, /*span=*/4);
    gfsk_demodulator_t<float> gfsk_dem(SPS, 0.5);
    aligned_buffer_t<uint8_t> padded_tx(N_BITS + 4, 0);
    std::copy_n(tx_bits.data(), N_BITS, padded_tx.data());
    aligned_buffer_t<std::complex<float>> gfsk_iq((N_BITS + 4) * SPS);
    aligned_buffer_t<uint8_t> gfsk_rx(N_BITS + 2);

    REQUIRE(gfsk_mod.modulate_bits(padded_tx.span(), gfsk_iq.span()).has_value());
    // Offset by Gaussian FIR group delay of 2 * SPS samples:
    REQUIRE(gfsk_dem.demodulate_hard(gfsk_iq.span().subspan(2 * SPS), gfsk_rx.span()).has_value());
    for (std::size_t i = 2; i < N_BITS - 2; ++i)
    {
      REQUIRE(gfsk_rx[i] == tx_bits[i]);
    }
  }
}

TEST_CASE("ofdm_transceiver_t equalizes 16-QAM payload across dispersive multipath channel via comb pilots", "[modem][ofdm]")
{
  ofdm_transceiver_t<float> ofdm(/*n_fft=*/64, /*cp_len=*/16, /*guard_each_side=*/4, /*pilot_spacing=*/4);
  REQUIRE(ofdm.valid());

  qam_modem_t<float, 16> qam16;
  constexpr std::size_t OFDM_SYMS = 10;
  const std::size_t data_sc = ofdm.num_data_carriers();
  const std::size_t total_qam = OFDM_SYMS * data_sc;
  const std::size_t total_bits = total_qam * 4;

  aligned_buffer_t<uint8_t> tx_bits(total_bits);
  aligned_buffer_t<uint8_t> rx_bits(total_bits);
  aligned_buffer_t<std::complex<float>> tx_qam(total_qam);
  aligned_buffer_t<std::complex<float>> rx_qam(total_qam);
  aligned_buffer_t<std::complex<float>> tx_td(OFDM_SYMS * ofdm.symbol_samples());
  aligned_buffer_t<std::complex<float>> rx_td(OFDM_SYMS * ofdm.symbol_samples());

  prng_t rng(77);
  for (std::size_t i = 0; i < total_bits; ++i)
  {
    tx_bits[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
  }
  REQUIRE(qam16.modulate_bits(tx_bits.span(), tx_qam.span()).value() == total_qam);

  // 3-tap multipath channel well within the 16-sample Cyclic Prefix!
  const std::array<std::complex<float>, 3> mp = {
      std::polar(0.90f, 0.55f),
      std::polar(0.28f, -1.20f),
      std::polar(0.10f, 2.10f),
  };
  channel_sim_t<float> chan(101);
  REQUIRE(chan.set_multipath(mp).has_value());

  test::alloc_guard_t guard;
  REQUIRE(ofdm.modulate(tx_qam.span(), tx_td.span()).value() == tx_td.size());
  REQUIRE(chan.apply(tx_td.span(), rx_td.span()) == rx_td.size());
  REQUIRE(ofdm.demodulate(rx_td.span(), rx_qam.span(), 1e-6f).value() == total_qam);
  REQUIRE(qam16.demodulate_hard(rx_qam.span(), rx_bits.span()).value() == total_bits);
  REQUIRE(guard.allocations() == 0u);

  for (std::size_t i = 0; i < total_bits; ++i)
  {
    REQUIRE(rx_bits[i] == tx_bits[i]);
  }
}
