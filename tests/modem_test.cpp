// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <bit>
#include <random>
#include <limits>
#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/filter/fir.hpp"
#include "sig/filter/fir_design.hpp"
#include "sig/filter/iir.hpp"
#include "sig/modem.hpp"
#include "sig/pipe.hpp"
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

TEST_CASE("8-bit soft demappers equal the quantized float LLRs across block boundaries", "[modem][llr]")
{
  const auto check = [](const auto& modem, const char* name)
  {
    constexpr std::size_t MAX_SYMS = 200;
    std::vector<std::complex<float>> rx(MAX_SYMS);
    for (std::size_t i = 0; i < MAX_SYMS; ++i)
    {
      const float t = static_cast<float>(i);
      rx[i] = {1.3f * std::sin(0.71f * t), 1.1f * std::cos(1.37f * t)};
    }
    const std::size_t bps = modem.bits_per_symbol();
    for (const std::size_t n : {std::size_t{1}, std::size_t{63}, std::size_t{64}, std::size_t{65}, MAX_SYMS})
    {
      const std::span<const std::complex<float>> in(rx.data(), n);
      std::vector<float> llr(n * bps);
      std::vector<llr8_t> llr8(n * bps);
      REQUIRE(modem.demodulate_llr(in, 0.05f, std::span<float>(llr)).value() == n * bps);
      REQUIRE(modem.demodulate_llr8(in, 0.05f, 6.0f, std::span<llr8_t>(llr8)).value() == n * bps);
      for (std::size_t k = 0; k < n * bps; ++k)
      {
        INFO(name << ", " << n << " symbols, LLR " << k);
        REQUIRE(llr8[k] == llr8_t::quantize(llr[k], 6.0f));
      }
    }
  };
  check(psk_modem_t<float, 2>{}, "BPSK");
  check(psk_modem_t<float, 4>{}, "QPSK");
  check(psk_modem_t<float, 8>{}, "8-PSK");
  check(qam_modem_t<float, 16>{}, "16-QAM");
  check(qam_modem_t<float, 64>{}, "64-QAM");
  check(qam_modem_t<float, 4096>{}, "4096-QAM");
}

TEST_CASE("QAM hard demodulation equals slicing each symbol, for every order, length and input", "[modem][constellation]")
{
  // demodulate_hard slices all rails branch-free, then copies each rail's bits
  // a word at a time; it must give slice_symbol's bits and write nothing past
  // the output it was given.
  const auto check = [](auto modem)
  {
    using M = decltype(modem);
    constexpr std::size_t BPS = M::bits_per_symbol();
    constexpr float INF = std::numeric_limits<float>::infinity();
    constexpr float NAN_F = std::numeric_limits<float>::quiet_NaN();
    std::vector<std::complex<float>> rx;
    // Every decision boundary and grid point, a hair either side, the clamped
    // ranges, and values whose conversion to an integer would overflow.
    const float step = std::abs(modem.modulate_symbol(1).imag() - modem.modulate_symbol(0).imag());
    for (int k = -80; k <= 80; ++k)
    {
      const float v = 0.25f * step * static_cast<float>(k);
      rx.emplace_back(v, std::nextafter(v, INF));
      rx.emplace_back(std::nextafter(v, -INF), -v);
    }
    for (const float v : {1e30f, -1e30f, INF, -INF, NAN_F, 0.0f, -0.0f, 3e9f})
    {
      rx.emplace_back(v, -v);
      rx.emplace_back(0.1f, v);
    }
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> d(-1.6f, 1.6f);
    for (int i = 0; i < 2000; ++i)
    {
      rx.emplace_back(d(rng), d(rng));
    }

    // Past the outer levels is the outer level, however far (this once sliced
    // as the opposite edge, through an integer conversion that overflowed).
    REQUIRE(modem.slice_symbol({INF, -INF}) == modem.slice_symbol({10.0f, -10.0f}));
    REQUIRE(modem.slice_symbol({3e9f, -1e30f}) == modem.slice_symbol({10.0f, -10.0f}));

    std::vector<uint8_t> want(rx.size() * BPS);
    for (std::size_t s = 0; s < rx.size(); ++s)
    {
      const uint32_t w = modem.slice_symbol(rx[s]);
      for (std::size_t k = 0; k < BPS; ++k)
      {
        want[s * BPS + k] = static_cast<uint8_t>((w >> (BPS - 1 - k)) & 1U);
      }
    }
    std::vector<uint8_t> got(rx.size() * BPS + 16, 0xEE);
    REQUIRE(modem.demodulate_hard(rx, std::span(got).first(rx.size() * BPS)) == rx.size() * BPS);
    REQUIRE(std::equal(want.begin(), want.end(), got.begin()));
    REQUIRE(std::all_of(got.begin() + static_cast<std::ptrdiff_t>(want.size()), got.end(), [](uint8_t b) { return b == 0xEE; }));

    // Short calls, into a buffer exactly their size.
    for (std::size_t n = 0; n <= 40; ++n)
    {
      std::vector<uint8_t> exact(n * BPS + 16, 0xEE);
      REQUIRE(modem.demodulate_hard(std::span(rx).subspan(100, n), std::span(exact).first(n * BPS)) == n * BPS);
      REQUIRE(std::equal(want.begin() + 100 * BPS, want.begin() + static_cast<std::ptrdiff_t>((100 + n) * BPS), exact.begin()));
      REQUIRE(exact[n * BPS] == 0xEE);
    }
  };
  check(qam_modem_t<float, 4>{});
  check(qam_modem_t<float, 16>{});
  check(qam_modem_t<float, 64>{});
  check(qam_modem_t<float, 256>{});
  check(qam_modem_t<float, 1024>{});
  check(qam_modem_t<float, 4096>{});
}

namespace
{
// The max-log demapper as it was first written: rail by rail, metric
// -(d * d) * inv_var, merged with std::max, LLR m0 - m1. The library now
// computes it differently (costs, minimum, vectors); this is the definition.
template <std::size_t Order>
auto max_log_reference(const sig::qam_modem_t<float, Order>& modem, std::complex<float> y, float noise_var) -> std::vector<float>
{
  constexpr uint32_t rail_bits = static_cast<uint32_t>(std::countr_zero(Order) / 2);
  constexpr uint32_t pam_m = 1U << rail_bits;
  const float inv_var = 1.0f / std::max(noise_var, 1e-12f);
  std::vector<float> out;
  for (const float v : {y.real(), y.imag()})
  {
    for (uint32_t bit = 0; bit < rail_bits; ++bit)
    {
      const uint32_t mask = 1U << (rail_bits - 1 - bit);
      float m0 = -std::numeric_limits<float>::max();
      float m1 = -std::numeric_limits<float>::max();
      for (uint32_t b = 0; b < pam_m; ++b)
      {
        const float d = v - modem.modulate_symbol(b).imag(); // Q rail carries level b
        const float metric = -(d * d) * inv_var;
        if ((b & mask) == 0U)
        {
          m0 = std::max(m0, metric);
        }
        else
        {
          m1 = std::max(m1, metric);
        }
      }
      out.push_back(m0 - m1);
    }
  }
  return out;
}

template <std::size_t Order>
void check_max_log_bits()
{
  const sig::qam_modem_t<float, Order> modem;
  constexpr std::size_t bps = static_cast<std::size_t>(std::countr_zero(Order));
  std::mt19937 rng(Order);
  std::uniform_real_distribution<float> u(-1.6f, 1.6f);
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float big = std::numeric_limits<float>::max();
  std::vector<std::complex<float>> in;
  for (const float a : {0.0f, -0.0f, inf, -inf, nan, big, -big, 1e19f, -1e19f, 1e-30f})
  {
    in.emplace_back(a, u(rng));
    in.emplace_back(u(rng), a);
  }
  while (in.size() < 1000)
  {
    in.emplace_back(u(rng), u(rng));
  }
  const auto same = [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b) || (std::isnan(a) && std::isnan(b)); };
  for (const float noise_var : {0.05f, 1.0f, 0.0f})
  {
    for (const std::size_t len : {std::size_t{1}, std::size_t{3}, std::size_t{4}, std::size_t{7}, std::size_t{64}, std::size_t{65}, in.size()})
    {
      std::vector<float> llr(len * bps);
      REQUIRE(modem.demodulate_llr(std::span<const std::complex<float>>(in.data(), len), noise_var, std::span<float>(llr)).value() == len * bps);
      std::size_t bad = 0;
      for (std::size_t s = 0; s < len; ++s)
      {
        const auto ref = max_log_reference(modem, in[s], noise_var);
        for (std::size_t k = 0; k < bps; ++k)
        {
          bad += same(llr[s * bps + k], ref[k]) ? 0U : 1U;
        }
      }
      INFO("order " << Order << ", noise variance " << noise_var << ", " << len << " symbols");
      REQUIRE(bad == 0U);
    }
  }
}
} // namespace

TEST_CASE("QAM max-log LLRs equal the rail-by-rail definition bit for bit", "[modem][llr]")
{
  check_max_log_bits<4>();
  check_max_log_bits<16>();
  check_max_log_bits<64>();
  check_max_log_bits<256>();
  check_max_log_bits<1024>();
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
    REQUIRE(qam16.demodulate_llr(syms.span(), n0, llr_exact.span(), sig::log_map_e::exact).value() == NUM_BITS);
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

namespace
{

// A two-tone message, and its FM signal generated in double with a
// floating-point phase -- independent of fm_modulator_t's fixed-point one.
constexpr double FM_KF = 0.3;

auto fm_message(std::size_t n) -> std::vector<double>
{
  std::vector<double> m(n);
  for (std::size_t i = 0; i < n; ++i)
  {
    const auto t = static_cast<double>(i);
    m[i] = 0.7 * std::sin(TWO_PI<double> * 0.01 * t) + 0.2 * std::cos(TWO_PI<double> * 0.037 * t);
  }
  return m;
}

auto fm_signal(const std::vector<double>& m, double amplitude, double kf = FM_KF) -> std::vector<std::complex<float>>
{
  std::vector<std::complex<float>> s(m.size());
  double phi = 0.0;
  for (std::size_t i = 0; i < m.size(); ++i)
  {
    phi += TWO_PI<double> * kf * m[i];
    s[i] = {static_cast<float>(amplitude * std::cos(phi)), static_cast<float>(amplitude * std::sin(phi))};
  }
  return s;
}

} // namespace

TEST_CASE("FM demodulator recovers the message, at any amplitude and any chunking", "[modem][fm]")
{
  constexpr std::size_t N = 4096;
  const auto m = fm_message(N);
  const auto s = fm_signal(m, 0.5);

  fm_demodulator_t<float> dem(FM_KF);
  REQUIRE(dem.valid());
  std::vector<float> y(N);
  {
    test::alloc_guard_t guard;
    REQUIRE(dem.process(s, y) == N);
    REQUIRE(guard.allocations() == 0u);
  }

  SECTION("the message, to the atan2's accuracy")
  {
    // No previous sample after a reset, so the first output is zero.
    REQUIRE(y[0] == 0.0f);
    for (std::size_t i = 1; i < N; ++i)
    {
      INFO("i=" << i);
      // 2e-6 rad of angle is 1e-6 of message at kf = 0.3; the rest is the
      // float rounding of the samples themselves.
      REQUIRE_THAT(y[i], WithinAbs(m[i], 1e-5));
    }
  }

  // To rounding rather than bit for bit, as for the FIR chunking test. The
  // carried sample is exact, but where a cut falls decides whether a sample is
  // computed by the kernel's vector body, its scalar tail or its first-sample
  // case, and a compiler that contracts a * b + c * d into an FMA (GCC on
  // aarch64 does) may contract those differently: an ulp, never a phase step.
  SECTION("the same output for every chunking")
  {
    for (const std::size_t chunk : {std::size_t{1}, std::size_t{2}, std::size_t{7}, std::size_t{64}, std::size_t{1000}})
    {
      dem.reset();
      std::vector<float> got(N);
      for (std::size_t k = 0; k < N; k += chunk)
      {
        const std::size_t len = std::min(chunk, N - k);
        REQUIRE(dem.process(std::span(s).subspan(k, len), std::span(got).subspan(k, len)) == len);
      }
      INFO("chunk=" << chunk);
      for (std::size_t i = 0; i < N; ++i)
      {
        REQUIRE_THAT(got[i], WithinAbs(y[i], 1e-6));
      }
    }
  }

  SECTION("step() agrees with process()")
  {
    dem.reset();
    for (std::size_t i = 0; i < N; ++i)
    {
      REQUIRE_THAT(dem.step(s[i]), WithinAbs(y[i], 1e-6));
    }
  }

  SECTION("the input level does not matter")
  {
    for (const double amp : {1e-4, 1.0, 3e4})
    {
      const auto scaled = fm_signal(m, amp);
      dem.reset();
      std::vector<float> got(N);
      (void)dem.process(scaled, got);
      for (std::size_t i = 0; i < N; ++i)
      {
        REQUIRE_THAT(got[i], WithinAbs(y[i], 1e-5));
      }
    }
  }

  SECTION("silence demodulates to silence")
  {
    const std::vector<std::complex<float>> zeros(64);
    dem.reset();
    std::vector<float> got(64, 1.0f);
    (void)dem.process(zeros, got);
    for (const float v : got)
    {
      REQUIRE(v == 0.0f);
    }
  }

  SECTION("double precision")
  {
    fm_demodulator_t<double> dd(FM_KF);
    std::vector<std::complex<double>> sd(N);
    double phi = 0.0;
    for (std::size_t i = 0; i < N; ++i)
    {
      phi += TWO_PI<double> * FM_KF * m[i];
      sd[i] = std::polar(1.0, phi);
    }
    std::vector<double> yd(N);
    REQUIRE(dd.process(sd, yd) == N);
    for (std::size_t i = 1; i < N; ++i)
    {
      REQUIRE_THAT(yd[i], WithinAbs(m[i], 1e-9));
    }
  }
}

TEST_CASE("FM modulator round-trips through the demodulator and does not drift", "[modem][fm]")
{
  constexpr std::size_t N = 4096;
  const auto md = fm_message(N);
  std::vector<float> m(md.begin(), md.end());

  auto mod = fm_modulator_t<float>::from_hz(75'000.0, 250'000.0);
  REQUIRE(mod.valid());
  REQUIRE_THAT(mod.deviation(), WithinAbs(FM_KF, 1e-12));
  std::vector<std::complex<float>> s(N);
  {
    test::alloc_guard_t guard;
    REQUIRE(mod.process(m, s) == N);
    REQUIRE(guard.allocations() == 0u);
  }
  for (const auto& v : s)
  {
    REQUIRE_THAT(std::abs(v), WithinAbs(1.0, 1e-6));
  }

  fm_demodulator_t<float> dem(FM_KF);
  std::vector<float> y(N);
  (void)dem.process(s, y);
  for (std::size_t i = 1; i < N; ++i)
  {
    INFO("i=" << i);
    REQUIRE_THAT(y[i], WithinAbs(m[i], 1e-5));
  }

  SECTION("chunking does not change the output")
  {
    mod.reset();
    std::vector<std::complex<float>> got(N);
    for (std::size_t k = 0; k < N; k += 13)
    {
      const std::size_t len = std::min<std::size_t>(13, N - k);
      (void)mod.process(std::span(m).subspan(k, len), std::span(got).subspan(k, len));
    }
    float worst = 0.0f;
    for (std::size_t i = 0; i < N; ++i)
    {
      worst = std::max(worst, std::abs(got[i] - s[i]));
    }
    INFO("worst " << worst);
    REQUIRE(worst == 0.0f);
  }

  SECTION("a million samples of a constant message land on the exact phase")
  {
    // The accumulator is integer, so after any run its phase is the exact
    // wrapped sum of the quantized increments.
    fm_modulator_t<float> m2(0.1);
    const float msg = 0.123f;
    std::complex<float> last{};
    for (std::size_t i = 0; i < 1'000'000; ++i)
    {
      last = m2.step(msg);
    }
    const auto inc = static_cast<uint64_t>(std::llround(static_cast<double>(msg * static_cast<float>(0.1 * 4294967296.0))));
    const uint32_t phase = static_cast<uint32_t>(inc * 1'000'000ULL);
    const double rad = static_cast<double>(static_cast<int32_t>(phase)) * TWO_PI<double> / 4294967296.0;
    REQUIRE_THAT(last.real(), WithinAbs(std::cos(rad), 2e-6));
    REQUIRE_THAT(last.imag(), WithinAbs(std::sin(rad), 2e-6));
  }
}

TEST_CASE("FM blocks reject deviations they cannot represent", "[modem][fm]")
{
  fm_demodulator_t<float> d;
  REQUIRE_FALSE(d.valid());
  REQUIRE_FALSE(d.configure(0.0).has_value());
  REQUIRE_FALSE(d.configure(-0.1).has_value());
  REQUIRE_FALSE(d.configure(0.51).has_value());
  REQUIRE(d.configure(0.5).has_value());
  fm_modulator_t<float> m;
  REQUIRE_FALSE(m.configure(0.6).has_value());
  REQUIRE_FALSE(sig::create<&fm_demodulator_t<float>::configure_hz>(5'000.0, 0.0).has_value());
  REQUIRE(sig::create<&fm_modulator_t<float>::configure_hz>(75'000.0, 250'000.0).has_value());
}

TEST_CASE("FM de-emphasis is unity at DC and -3 dB at its corner", "[modem][fm][iir]")
{
  struct case_t
  {
    double tau;
    double fs;
  };
  for (const auto [tau, fs] : {case_t{75e-6, 48'000.0}, case_t{50e-6, 48'000.0}, case_t{75e-6, 250'000.0}})
  {
    const auto c = design_fm_deemphasis<float>(tau, fs);
    REQUIRE(c.has_value());
    const double fc_norm = 1.0 / (TWO_PI<double> * tau * fs);
    INFO("tau=" << tau << " fs=" << fs);
    REQUIRE_THAT(std::abs(c->response(0.0)), WithinAbs(1.0, 1e-6));
    REQUIRE_THAT(std::abs(c->response(fc_norm)), WithinAbs(std::sqrt(0.5), 1e-6));
    // A first-order rolloff: an octave above the corner it is down about 7 dB.
    REQUIRE(std::abs(c->response(2.0 * fc_norm)) < 0.46);
  }
  REQUIRE_FALSE(design_fm_deemphasis<float>(0.0, 48'000.0).has_value());
  REQUIRE_FALSE(design_fm_deemphasis<float>(75e-6, 0.0).has_value());
  // Corner at or above Nyquist: 75 us puts it at 2122 Hz, so 4 kHz sampling fails.
  REQUIRE_FALSE(design_fm_deemphasis<float>(75e-6, 4'000.0).has_value());
  static_assert(design_fm_deemphasis<double>(75e-6, 48'000.0).has_value());
}

TEST_CASE("An FM receiver composes as a pipe and matches its blocks", "[modem][fm][pipe]")
{
  // Wire samples -> float -> decimate by 4 -> demodulate -> de-emphasis: the
  // demodulator changes the sample type mid-chain, from complex to real.
  constexpr std::size_t N = 8192;
  constexpr auto TAPS = design_fir_lowpass<float, 33>(0.1, window_e::hann);
  // Deviation is a fraction of the sample rate, so decimating by 4 multiplies
  // it by 4: generated at kf / 4, the signal demodulates at kf after the
  // decimator.
  const auto s = fm_signal(fm_message(N), 0.5, FM_KF / 4.0);
  std::vector<iq16_t> wire(N);
  for (std::size_t i = 0; i < N; ++i)
  {
    wire[i] = iq16_t::from_cf32(s[i]);
  }
  const auto de = design_fm_deemphasis<float>(75e-6, 250'000.0);
  REQUIRE(de.has_value());

  fir_decimator_t<std::complex<float>, float, 33> dec_a(TAPS, 4);
  fm_demodulator_t<float> dem_a(FM_KF);
  biquad_t<float> bq_a(*de);
  auto chain = ci16_to_cf32_stage() | dec_a | dem_a | bq_a;
  // One slot more than the input yields. A pipe admits input only while it
  // can prove room for everything it may become; with `out` exactly full it
  // stops and reports the last inputs as not consumed, for the next call. That
  // is the pipe's accounting, not the demodulator's.
  std::vector<float> got(N / 4 + 1);
  const auto io = chain.process(std::span<const iq16_t>(wire), std::span<float>(got));
  REQUIRE(io.consumed == N);
  REQUIRE(io.produced == N / 4);

  fir_decimator_t<std::complex<float>, float, 33> dec_b(TAPS, 4);
  fm_demodulator_t<float> dem_b(FM_KF);
  biquad_t<float> bq_b(*de);
  std::vector<std::complex<float>> f(N);
  std::vector<std::complex<float>> d(N / 4);
  std::vector<float> y(N / 4);
  std::vector<float> want(N / 4);
  (void)ci16_to_cf32_stage().process(wire, f);
  REQUIRE(dec_b.process(f, d).produced == N / 4);
  (void)dem_b.process(d, y);
  (void)bq_b.process(y, want);
  for (std::size_t i = 0; i < N / 4; ++i)
  {
    INFO("i=" << i);
    REQUIRE_THAT(got[i], WithinAbs(want[i], 1e-5));
  }
  // The positions carry through: half a sample of discriminator delay on top
  // of the decimator's 16, so output k stands for input 4k - 16 - 0.5 * 4.
  REQUIRE_THAT(chain.group_delay(), WithinAbs(16.0 + 0.5 * 4.0, 1e-9));
}
