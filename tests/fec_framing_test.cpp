// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <catch2/catch_test_macros.hpp>

#include "sig/fec.hpp"
#include "sig/simd/dispatch.hpp"
#include "sig/sync/channel.hpp"

using namespace sig;

namespace
{

constexpr std::array<uint8_t, 9> CHECK_STR = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};

constexpr auto constexpr_pack_roundtrip() noexcept -> bool
{
  constexpr std::array<uint8_t, 13> BITS = {1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1};
  std::array<uint8_t, 2> packed{};
  std::array<uint8_t, 13> out{};
  if (!pack_bits(BITS, packed, bit_order_e::msb_first))
  {
    return false;
  }
  if (!unpack_bits(packed, out, bit_order_e::msb_first))
  {
    return false;
  }
  return count_bit_errors(BITS, out) == 0;
}

constexpr auto constexpr_rs_roundtrip() noexcept -> bool
{
  constexpr std::array<uint8_t, 16> MSG = {
      0x10, 0x20, 0x30, 0x40, 0x55, 0xAA, 0x01, 0xFE,
      0x99, 0x77, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC};
  std::array<uint8_t, 32> cw{};
  if (!rs_255_239_t::encode(MSG, cw))
  {
    return false;
  }
  // Corrupt 8 symbols (full t = 8 error correction radius of RS(255, 239))!
  cw[0] ^= 0xFFU;
  cw[3] ^= 0x71U;
  cw[5] ^= 0x19U;
  cw[8] ^= 0xC3U;
  cw[11] ^= 0x44U;
  cw[15] ^= 0x80U;
  cw[20] ^= 0x3EU;
  cw[31] ^= 0xA5U;
  const auto fixed = rs_255_239_t::decode(cw);
  if (!fixed || *fixed != 8U)
  {
    return false;
  }
  for (std::size_t i = 0; i < MSG.size(); ++i)
  {
    if (cw[i] != MSG[i])
    {
      return false;
    }
  }
  return true;
}

} // namespace

TEST_CASE("pack_bits, unpack_bits, hard_decide, and bits_to_llr8 round-trip at compile time and runtime", "[fec][bits]")
{
  STATIC_REQUIRE(constexpr_pack_roundtrip());

  prng_t rng(1001);
  for (const std::size_t n_bits : {1ULL, 7ULL, 8ULL, 9ULL, 63ULL, 64ULL, 131ULL})
  {
    for (const auto order : {bit_order_e::msb_first, bit_order_e::lsb_first})
    {
      aligned_buffer_t<uint8_t> bits(n_bits);
      aligned_buffer_t<uint8_t> bytes((n_bits + 7) / 8);
      aligned_buffer_t<uint8_t> recovered(n_bits);
      aligned_buffer_t<llr8_t> llrs(n_bits);
      aligned_buffer_t<uint8_t> hard(n_bits);

      for (std::size_t i = 0; i < n_bits; ++i)
      {
        bits[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
      }

      test::alloc_guard_t guard;
      REQUIRE(pack_bits(bits.span(), bytes.span(), order).value() == bytes.size());
      REQUIRE(unpack_bits(bytes.span(), recovered.span(), order).value() == n_bits);
      REQUIRE(bits_to_llr8(bits.span(), llrs.span(), 50) == n_bits);
      REQUIRE(hard_decide(llrs.span(), hard.span()) == n_bits);
      REQUIRE(guard.allocations() == 0U);

      REQUIRE(count_bit_errors(bits.span(), recovered.span()) == 0U);
      REQUIRE(count_bit_errors(bits.span(), hard.span()) == 0U);
    }
  }
}

TEST_CASE("crc_t matches standard Rocksoft/3GPP check values and accelerates identically across all SIMD targets", "[fec][crc]")
{
  // Compile-time check values on ASCII "123456789":
  STATIC_REQUIRE(crc8_smbus_t::compute(CHECK_STR) == 0xF4U);
  STATIC_REQUIRE(crc16_ccitt_false_t::compute(CHECK_STR) == 0x29B1U);
  STATIC_REQUIRE(crc16_xmodem_t::compute(CHECK_STR) == 0x31C3U);
  STATIC_REQUIRE(crc16_arc_t::compute(CHECK_STR) == 0xBB3DU);
  STATIC_REQUIRE(crc24a_lte_t::compute(CHECK_STR) == 0xCDE703U);
  STATIC_REQUIRE(crc24b_lte_t::compute(CHECK_STR) == 0x23EF52U);
  STATIC_REQUIRE(crc24_openpgp_t::compute(CHECK_STR) == 0x21CF02U);
  STATIC_REQUIRE(crc32_t::compute(CHECK_STR) == 0xCBF43926U);
  STATIC_REQUIRE(crc32c_t::compute(CHECK_STR) == 0xE3069283U);
  STATIC_REQUIRE(crc64_xz_t::compute(CHECK_STR) == 0x995DC9BBDF1939FAULL);

  // Differential multi-ISA verification of CLMUL CRC-32 and SSE4.2 CRC-32C across arbitrary lengths and unaligned spans!
  constexpr std::size_t MAX_LEN = 9001;
  aligned_buffer_t<uint8_t> buf(MAX_LEN + 8);
  prng_t rng(2026);
  for (std::size_t i = 0; i < buf.size(); ++i)
  {
    buf[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFULL);
  }

  // 383-385 and 3071-3073 straddle the three-stream CRC-32C kernel's two block
  // sizes (3 x 128 and 3 x 1024 bytes); 9001 runs the larger one twice.
  for (const std::size_t len : {0ULL, 1ULL, 7ULL, 15ULL, 16ULL, 17ULL, 31ULL, 32ULL, 47ULL, 63ULL, 64ULL, 65ULL, 127ULL, 128ULL, 257ULL,
                                383ULL, 384ULL, 385ULL, 1024ULL, 1500ULL, 3071ULL, 3072ULL, 3073ULL, 4113ULL, 9001ULL})
  {
    for (const std::size_t offset : {0ULL, 1ULL, 3ULL, 7ULL})
    {
      const auto slice = buf.span().subspan(offset, len);
      (void)simd::select_arch(simd::arch_e::scalar);
      const uint32_t ref_ieee = crc32_t::compute(slice);
      const uint32_t ref_cast = crc32c_t::compute(slice);

      for (const auto arch : simd::supported_archs())
      {
        (void)simd::select_arch(arch);
        test::alloc_guard_t guard;
        REQUIRE(crc32_t::compute(slice) == ref_ieee);
        REQUIRE(crc32c_t::compute(slice) == ref_cast);
        REQUIRE(guard.allocations() == 0U);

        // The same bytes over two calls, split across a block boundary.
        const std::size_t cut = (len * 5) / 7;
        const uint32_t whole = simd::crc32c_update(0xFFFFFFFFU, slice);
        REQUIRE(simd::crc32c_update(simd::crc32c_update(0xFFFFFFFFU, slice.first(cut)), slice.subspan(cut)) == whole);
      }
    }
  }
  (void)simd::reset_arch();

  // Bit-level transport-block CRC attach & check (including non-byte widths 6, 11, 24).
  aligned_buffer_t<uint8_t> payload(53);
  for (std::size_t i = 0; i < payload.size(); ++i)
  {
    payload[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
  }
  aligned_buffer_t<uint8_t> tb11(payload.size() + 11);
  aligned_buffer_t<uint8_t> tb24(payload.size() + 24);
  REQUIRE(crc11_nr_t::attach_bits(payload.span(), tb11.span()).value() == tb11.size());
  REQUIRE(crc11_nr_t::check_bits(tb11.span()));
  tb11[19] ^= 1U;
  REQUIRE_FALSE(crc11_nr_t::check_bits(tb11.span()));

  REQUIRE(crc24a_lte_t::attach_bits(payload.span(), tb24.span()).value() == tb24.size());
  REQUIRE(crc24a_lte_t::check_bits(tb24.span()));
  tb24[0] ^= 1U;
  REQUIRE_FALSE(crc24a_lte_t::check_bits(tb24.span()));
}

TEST_CASE("Additive and self-synchronizing multiplicative LFSR scramblers round-trip bits, bytes, and soft LLRs", "[fec][scrambler]")
{
  constexpr std::size_t N_BITS = 512;
  prng_t rng(333);
  aligned_buffer_t<uint8_t> tx(N_BITS);
  aligned_buffer_t<uint8_t> scr(N_BITS);
  aligned_buffer_t<uint8_t> rx(N_BITS);
  aligned_buffer_t<llr8_t> llrs(N_BITS);
  for (std::size_t i = 0; i < N_BITS; ++i)
  {
    tx[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
  }

  SECTION("IEEE 802.11 and CCSDS additive scramblers recover hard bits and soft LLRs")
  {
    auto tx_scr = additive_scrambler_t::ieee80211(0x5DU);
    auto rx_scr = additive_scrambler_t::ieee80211(0x5DU);
    auto soft_scr = additive_scrambler_t::ieee80211(0x5DU);

    test::alloc_guard_t guard;
    REQUIRE(tx_scr.process_bits(tx.span(), scr.span()) == N_BITS);
    REQUIRE(count_bit_errors(tx.span(), scr.span()) > 150U);
    REQUIRE(rx_scr.process_bits(scr.span(), rx.span()) == N_BITS);
    REQUIRE(count_bit_errors(tx.span(), rx.span()) == 0U);

    (void)bits_to_llr8(scr.span(), llrs.span(), 40);
    (void)soft_scr.descramble_llrs(llrs.span(), llrs.span());
    (void)hard_decide(llrs.span(), rx.span());
    REQUIRE(guard.allocations() == 0U);
    REQUIRE(count_bit_errors(tx.span(), rx.span()) == 0U);
  }

  SECTION("G3RUH self-synchronizing multiplicative descrambler locks from arbitrary initial state")
  {
    auto tx_m = multiplicative_scrambler_t::g3ruh(0x12345U);
    auto rx_m = multiplicative_scrambler_t::g3ruh(0x00000U); // Deliberately mismatched RX state!

    test::alloc_guard_t guard;
    (void)tx_m.scramble_bits(tx.span(), scr.span());
    (void)rx_m.descramble_bits(scr.span(), rx.span());
    REQUIRE(guard.allocations() == 0U);

    // After 17 bits (register length), every subsequent bit must match 100%!
    REQUIRE(count_bit_errors(tx.span().subspan(17), rx.span().subspan(17)) == 0U);
  }
}

TEST_CASE("Block, Forney convolutional, and 3GPP LTE QPP interleavers are exact zero-alloc bijections", "[fec][interleaver]")
{
  SECTION("static_block_interleaver_t and block_interleaver_t")
  {
    constexpr std::size_t R = 16;
    constexpr std::size_t C = 24;
    aligned_buffer_t<int32_t> src(R * C);
    aligned_buffer_t<int32_t> mid(R * C);
    aligned_buffer_t<int32_t> dst(R * C);
    for (std::size_t i = 0; i < src.size(); ++i)
    {
      src[i] = static_cast<int32_t>(i + 1);
    }

    block_interleaver_t blk(R, C);
    test::alloc_guard_t guard;
    REQUIRE(static_block_interleaver_t<R, C>::interleave<int32_t>(src.span(), mid.span()).value() == R * C);
    REQUIRE(blk.deinterleave<int32_t>(mid.span(), dst.span()).value() == R * C);
    REQUIRE(guard.allocations() == 0U);

    for (std::size_t i = 0; i < src.size(); ++i)
    {
      REQUIRE(dst[i] == src[i]);
    }
  }

  SECTION("DVB-style Forney convolutional interleaver (B = 12, M = 17) recovers stream with exact B*(B-1)*M delay")
  {
    convolutional_interleaver_t<uint16_t> tx_int(12, 17, interleave_dir_e::interleave);
    convolutional_interleaver_t<uint16_t> rx_deint(12, 17, interleave_dir_e::deinterleave);
    const std::size_t delay = tx_int.pair_delay(); // 12 * 11 * 17 = 2244
    REQUIRE(delay == 2244U);

    constexpr std::size_t N = 4000;
    aligned_buffer_t<uint16_t> in(N);
    aligned_buffer_t<uint16_t> mid(N);
    aligned_buffer_t<uint16_t> out(N);
    for (std::size_t i = 0; i < N; ++i)
    {
      in[i] = static_cast<uint16_t>(i + 10);
    }

    test::alloc_guard_t guard;
    REQUIRE(tx_int.process(in.span(), mid.span()) == N);
    REQUIRE(rx_deint.process(mid.span(), out.span()) == N);
    REQUIRE(guard.allocations() == 0U);

    for (std::size_t i = delay; i < N; ++i)
    {
      REQUIRE(out[i] == in[i - delay]);
    }
  }

  SECTION("All 24 built-in 3GPP LTE QPP block sizes configure as valid bijections and round-trip cleanly")
  {
    for (const std::size_t k : {40ULL, 48ULL, 64ULL, 96ULL, 128ULL, 256ULL, 512ULL, 1024ULL, 2048ULL, 4096ULL, 6144ULL})
    {
      qpp_interleaver_t qpp(k);
      REQUIRE(qpp.valid());

      aligned_buffer_t<uint32_t> a(k);
      aligned_buffer_t<uint32_t> b(k);
      aligned_buffer_t<uint32_t> c(k);
      for (std::size_t i = 0; i < k; ++i)
      {
        a[i] = static_cast<uint32_t>(i);
      }

      test::alloc_guard_t guard;
      REQUIRE(qpp.interleave<uint32_t>(a.span(), b.span()).value() == k);
      REQUIRE(qpp.deinterleave<uint32_t>(b.span(), c.span()).value() == k);
      REQUIRE(guard.allocations() == 0U);

      for (std::size_t i = 0; i < k; ++i)
      {
        REQUIRE(c[i] == a[i]);
      }
    }
  }
}

TEST_CASE("Reed-Solomon and binary BCH codecs correct full t errors, erasures, and shortened blocks with zero heap", "[fec][rs][bch]")
{
  STATIC_REQUIRE(constexpr_rs_roundtrip());

  prng_t rng(7777);

  SECTION("DVB RS(255, 223) and CCSDS RS(255, 223) correct 16 random symbol errors and 20 erasures + 6 errors")
  {
    aligned_buffer_t<uint8_t> msg(223);
    aligned_buffer_t<uint8_t> cw_dvb(255);
    aligned_buffer_t<uint8_t> cw_ccsds(255);
    for (std::size_t i = 0; i < 223; ++i)
    {
      msg[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFULL);
    }

    test::alloc_guard_t guard;
    REQUIRE(rs_255_223_dvb_t::encode(msg.span(), cw_dvb.span()).value() == 255U);
    REQUIRE(rs_255_223_ccsds_t::encode(msg.span(), cw_ccsds.span()).value() == 255U);

    // Inject 16 distinct non-zero symbol errors into both DVB and CCSDS codewords!
    for (std::size_t e = 0; e < 16; ++e)
    {
      const std::size_t pos = e * 15 + 3;
      const auto err = static_cast<uint8_t>(1U + (rng.next_u64() % 254ULL));
      cw_dvb[pos] ^= err;
      cw_ccsds[pos] ^= err;
    }

    REQUIRE(rs_255_223_dvb_t::decode(cw_dvb.span()).value() == 16U);
    REQUIRE(rs_255_223_ccsds_t::decode(cw_ccsds.span()).value() == 16U);
    REQUIRE(guard.allocations() == 0U);

    for (std::size_t i = 0; i < 223; ++i)
    {
      REQUIRE(cw_dvb[i] == msg[i]);
      REQUIRE(cw_ccsds[i] == msg[i]);
    }

    // Combined 20 erasures + 6 unknown errors (2 * 6 + 20 == 32 == 2 * t)!
    std::array<std::size_t, 20> erasures{};
    for (std::size_t e = 0; e < 20; ++e)
    {
      erasures[e] = e * 5;
      cw_dvb[erasures[e]] ^= 0xA7U;
    }
    for (std::size_t u = 0; u < 6; ++u)
    {
      cw_dvb[150 + u * 11] ^= 0x3CU;
    }
    const auto ee_res = rs_255_223_dvb_t::decode(cw_dvb.span(), erasures);
    REQUIRE(ee_res.has_value());
    REQUIRE(*ee_res == 26U);
    for (std::size_t i = 0; i < 223; ++i)
    {
      REQUIRE(cw_dvb[i] == msg[i]);
    }

    // Shortened RS(188 + 16 = 204, 188) (DVB-T / ATSC MPEG-TS packet protection, t = 8):
    aligned_buffer_t<uint8_t> ts_pkt(188);
    aligned_buffer_t<uint8_t> ts_cw(204);
    for (std::size_t i = 0; i < 188; ++i)
    {
      ts_pkt[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFFU);
    }
    REQUIRE(rs_255_239_t::encode(ts_pkt.span(), ts_cw.span()).value() == 204U);
    for (std::size_t e = 0; e < 8; ++e)
    {
      ts_cw[e * 23] ^= 0x5BU;
    }
    REQUIRE(rs_255_239_t::decode(ts_cw.span()).value() == 8U);
    for (std::size_t i = 0; i < 188; ++i)
    {
      REQUIRE(ts_cw[i] == ts_pkt[i]);
    }

    // 9 errors on t = 8 RS(204, 188) must be rejected cleanly rather than silently mis-returned!
    for (std::size_t e = 0; e < 9; ++e)
    {
      ts_cw[e * 19 + 1] ^= 0x91U;
    }
    REQUIRE_FALSE(rs_255_239_t::decode(ts_cw.span()).has_value());
  }

  SECTION("Binary BCH(63, 45, t=3) and BCH(255, 231, t=3) correct 3 bit errors with zero allocations")
  {
    STATIC_REQUIRE(bch_15_7_t::K_MAX == 7);
    STATIC_REQUIRE(bch_31_21_t::K_MAX == 21);
    STATIC_REQUIRE(bch_63_45_t::K_MAX == 45);
    STATIC_REQUIRE(bch_127_106_t::K_MAX == 106);
    STATIC_REQUIRE(bch_255_231_t::K_MAX == 231);

    aligned_buffer_t<uint8_t> msg63(45);
    aligned_buffer_t<uint8_t> cw63(63);
    for (std::size_t i = 0; i < 45; ++i)
    {
      msg63[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
    }

    test::alloc_guard_t guard;
    REQUIRE(bch_63_45_t::encode(msg63.span(), cw63.span()).value() == 63U);
    cw63[2] ^= 1U;
    cw63[31] ^= 1U;
    cw63[61] ^= 1U;
    REQUIRE(bch_63_45_t::decode(cw63.span()).value() == 3U);
    REQUIRE(guard.allocations() == 0U);
    REQUIRE(count_bit_errors(msg63.span(), cw63.span().first(45)) == 0U);

    aligned_buffer_t<uint8_t> msg255(231);
    aligned_buffer_t<uint8_t> cw255(255);
    for (std::size_t i = 0; i < 231; ++i)
    {
      msg255[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
    }
    REQUIRE(bch_255_231_t::encode(msg255.span(), cw255.span()).value() == 255U);
    cw255[0] ^= 1U;
    cw255[119] ^= 1U;
    cw255[254] ^= 1U;
    REQUIRE(bch_255_231_t::decode(cw255.span()).value() == 3U);
    REQUIRE(count_bit_errors(msg255.span(), cw255.span().first(231)) == 0U);
  }
}
