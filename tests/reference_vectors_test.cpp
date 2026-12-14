// SPDX-License-Identifier: MIT
//
// sigcpp against independent implementations and published standards, with no
// reference library needed at test time.
//
// - tests/vectors/turbo_*.txt come from turbofec (tools/gen_reference_vectors.cpp):
//   its encoder on all 188 LTE block sizes, its rate matcher over puncturing
//   and repetition at every redundancy version, and noisy frames its decoder
//   recovers. Self-consistent round trips cannot catch a wrong QPP pair or a
//   wrong rate-matching start point; agreeing with a separate implementation
//   can.
// - Scrambler sequences are the ones printed in the standards.
// - CRC check values on "123456789" are tested in fec_framing_test.cpp.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "sig/fec.hpp"

namespace
{

// The build tree's vectors, unless SIGCPP_VECTORS_DIR names another copy: a
// cross-built binary runs on a board that has no source tree.
auto vectors_path(const char* name) -> std::string
{
  const char* dir = std::getenv("SIGCPP_VECTORS_DIR");
  return std::string(dir != nullptr && *dir != '\0' ? dir : SIGCPP_VECTORS_DIR) + "/" + name;
}

// Data lines of a vector file: '#' comments and blank lines skipped.
auto data_lines(const char* name) -> std::vector<std::string>
{
  std::ifstream in(vectors_path(name));
  std::vector<std::string> lines;
  for (std::string line; std::getline(in, line);)
  {
    if (!line.empty() && line[0] != '#')
    {
      lines.push_back(line);
    }
  }
  return lines;
}

auto fnv1a(const std::vector<uint8_t>& bytes) -> uint64_t
{
  uint64_t h = 0xCBF29CE484222325ULL;
  for (const uint8_t b : bytes)
  {
    h ^= b;
    h *= 0x100000001B3ULL;
  }
  return h;
}

auto info_bits(std::size_t k) -> std::vector<uint8_t>
{
  std::mt19937_64 rng(0xC0DEULL + k);
  std::vector<uint8_t> bits(k);
  for (auto& b : bits)
  {
    b = static_cast<uint8_t>(rng() & 1U);
  }
  return bits;
}

auto encode(std::size_t k) -> std::vector<uint8_t>
{
  sig::turbo_encoder_t enc;
  REQUIRE(enc.configure_lte(k).has_value());
  const auto info = info_bits(k);
  std::vector<uint8_t> coded(3 * k + 12);
  REQUIRE(enc.encode(info, coded).has_value());
  return coded;
}

} // namespace

TEST_CASE("The turbo encoder matches turbofec on all 188 LTE block sizes", "[fec][turbo][vectors]")
{
  const auto lines = data_lines("turbo_encode.txt");
  REQUIRE(lines.size() == 188);
  for (const auto& line : lines)
  {
    std::istringstream row(line);
    std::size_t k = 0;
    std::string hash;
    row >> k >> hash;
    const auto coded = encode(k);

    // turbofec's layout: three streams of K + 4, payload then tail. sigcpp
    // interleaves the payload as [d0, d1, d2] per bit and puts the twelve
    // tail values last, value j being stream j % 3 at position K + j / 3.
    std::vector<uint8_t> streams;
    for (std::size_t st = 0; st < 3; ++st)
    {
      for (std::size_t i = 0; i < k; ++i)
      {
        streams.push_back(coded[3 * i + st]);
      }
      for (std::size_t t = 0; t < 4; ++t)
      {
        streams.push_back(coded[3 * k + 3 * t + st]);
      }
    }
    char got[17];
    std::snprintf(got, sizeof got, "%016llx", static_cast<unsigned long long>(fnv1a(streams)));
    INFO("K = " << k);
    CHECK(hash == got);
  }
}

TEST_CASE("Rate matching matches turbofec from heavy puncturing to repetition, every rv", "[fec][rate_match][vectors]")
{
  const auto lines = data_lines("turbo_rate_match.txt");
  REQUIRE(lines.size() >= 100);
  for (const auto& line : lines)
  {
    std::istringstream row(line);
    std::size_t k = 0;
    std::size_t e = 0;
    std::size_t rv = 0;
    std::string hash;
    row >> k >> e >> rv >> hash;

    sig::lte_rate_matcher_t rm;
    REQUIRE(rm.configure(k).has_value());
    const auto coded = encode(k);
    std::vector<uint8_t> out(e);
    REQUIRE(rm.match(coded, out, rv).has_value());
    char got[17];
    std::snprintf(got, sizeof got, "%016llx", static_cast<unsigned long long>(fnv1a(out)));
    INFO("K = " << k << ", E = " << e << ", rv = " << rv);
    CHECK(hash == got);
  }
}

TEST_CASE("The turbo decoder recovers frames turbofec's decoder recovers", "[fec][turbo][vectors]")
{
  const auto lines = data_lines("turbo_decode_llr8.txt");
  REQUIRE(lines.size() == 6);
  for (std::size_t f = 0; f + 1 < lines.size(); f += 2)
  {
    std::istringstream head(lines[f]);
    std::size_t k = 0;
    double ebn0 = 0.0;
    head >> k >> ebn0;
    const std::string& hex = lines[f + 1];
    REQUIRE(hex.size() == 2 * (3 * k + 12));

    std::vector<sig::llr8_t> llr8(3 * k + 12);
    std::vector<float> llr(3 * k + 12);
    for (std::size_t i = 0; i < llr8.size(); ++i)
    {
      const auto raw = static_cast<int8_t>(std::stoul(hex.substr(2 * i, 2), nullptr, 16));
      llr8[i] = sig::llr8_t(raw);
      llr[i] = static_cast<float>(raw) / 8.0f;
    }

    sig::turbo_decoder_t dec;
    REQUIRE(dec.configure_lte(k).has_value());
    const auto info = info_bits(k);
    std::vector<uint8_t> out(k);
    INFO("K = " << k << " at " << ebn0 << " dB");
    REQUIRE(dec.decode(std::span<const sig::llr8_t>(llr8), out, 8).has_value());
    CHECK(out == info);
    REQUIRE(dec.decode(std::span<const float>(llr), out, 8).has_value());
    CHECK(out == info);
  }
}

TEST_CASE("Scramblers produce the sequences printed in their standards", "[fec][scrambler][vectors]")
{
  const auto bits_msb_first = [](std::initializer_list<uint8_t> bytes, std::size_t count) {
    std::vector<uint8_t> bits;
    for (const uint8_t b : bytes)
    {
      for (int i = 7; i >= 0 && bits.size() < count; --i)
      {
        bits.push_back(static_cast<uint8_t>((b >> i) & 1U));
      }
    }
    return bits;
  };

  SECTION("IEEE 802.11 (17.3.5.5): the 127-bit sequence from the all-ones state")
  {
    const auto expected = bits_msb_first({0x0E, 0xF2, 0xC9, 0x02, 0x26, 0x2E, 0xB6, 0x0C, 0xD4, 0xE7, 0xB4, 0x2A,
                                          0xFA, 0x51, 0xB8, 0xFE},
                                         127);
    auto scr = sig::additive_scrambler_t::ieee80211(0x7FU);
    std::vector<uint8_t> zeros(254, 0);
    std::vector<uint8_t> seq(254);
    (void)scr.process_bits(zeros, seq);
    CHECK(std::vector<uint8_t>(seq.begin(), seq.begin() + 127) == expected);
    // It repeats with period 127.
    CHECK(std::vector<uint8_t>(seq.begin() + 127, seq.end()) == expected);
  }

  SECTION("CCSDS 131.0-B pseudo-randomizer: starts FF 48 0E C0 from the all-ones state")
  {
    const auto expected = bits_msb_first({0xFF, 0x48, 0x0E, 0xC0, 0x9A, 0x0D, 0x70, 0xBC, 0x8E, 0x2C, 0x93, 0xAD,
                                          0xA7, 0xB7, 0x46, 0xCE},
                                         128);
    auto scr = sig::additive_scrambler_t::ccsds();
    std::vector<uint8_t> zeros(128, 0);
    std::vector<uint8_t> seq(128);
    (void)scr.process_bits(zeros, seq);
    CHECK(seq == expected);
  }

  // The standards below define a generator and its start but print no output,
  // so the expected bytes come from an independent model of each standard's
  // shift-register figure (stages 1..n, feedback from the named stages into
  // stage 1), written apart from this library.
  SECTION("DVB energy dispersal (EN 300 421 4.4.1): starts 03 F6 08 34 from 100101010000000")
  {
    const auto expected = bits_msb_first({0x03, 0xF6, 0x08, 0x34, 0x30, 0xB8, 0xA3, 0x93, 0xC9, 0x68, 0xB7, 0x73,
                                          0xB3, 0x29, 0xAA, 0xF5},
                                         128);
    auto scr = sig::additive_scrambler_t::dvb();
    std::vector<uint8_t> zeros(128, 0);
    std::vector<uint8_t> seq(128);
    (void)scr.process_bits(zeros, seq);
    CHECK(seq == expected);
  }

  // O.150 gives each pattern's generator, that it is sent inverted, and the
  // longest run of zeros; check all three over a whole period.
  const auto check_o150 = [&](sig::additive_scrambler_t scr, unsigned degree, std::initializer_list<uint8_t> head) {
    const std::size_t period = (std::size_t{1} << degree) - 1;
    std::vector<uint8_t> zeros(period + 128, 0);
    std::vector<uint8_t> seq(period + 128);
    (void)scr.process_bits(zeros, seq);
    CHECK(std::vector<uint8_t>(seq.begin(), seq.begin() + 128) == bits_msb_first(head, 128));
    CHECK(std::equal(seq.begin(), seq.begin() + 128, seq.begin() + static_cast<std::ptrdiff_t>(period)));
    std::size_t run = 0;
    std::size_t longest_zeros = 0;
    std::size_t longest_ones = 0;
    for (std::size_t i = 0; i < period; ++i)
    {
      run = (i > 0 && seq[i] == seq[i - 1]) ? run + 1 : 1;
      (seq[i] == 0 ? longest_zeros : longest_ones) = std::max(seq[i] == 0 ? longest_zeros : longest_ones, run);
    }
    CHECK(longest_zeros == degree);
    CHECK(longest_ones == degree - 1);
  };

  SECTION("ITU-T O.150 2^15 - 1: inverted, period 32767, longest run 15 zeros")
  {
    check_o150(sig::additive_scrambler_t::prbs15(), 15,
               {0xFF, 0xFD, 0xFF, 0xF3, 0xFF, 0xD7, 0xFF, 0x0F, 0xFD, 0xDF, 0xF3, 0x3F, 0xD5, 0x7F, 0x00, 0xFD});
  }

  SECTION("ITU-T O.150 2^23 - 1: inverted, period 8388607, longest run 23 zeros")
  {
    check_o150(sig::additive_scrambler_t::prbs23(), 23,
               {0xFF, 0xFF, 0xC1, 0xFF, 0xF0, 0x03, 0xFC, 0x1F, 0x07, 0x00, 0x00, 0x31, 0xFF, 0xF3, 0xE3, 0xFC});
  }

  SECTION("prbs_output_e::direct is the generator output, the complement of O.150's")
  {
    auto inverted = sig::additive_scrambler_t::prbs15();
    auto direct = sig::additive_scrambler_t::prbs15(0x7FFFU, sig::prbs_output_e::direct);
    for (int i = 0; i < 1000; ++i)
    {
      REQUIRE((inverted.next_bit() ^ direct.next_bit()) == 1U);
    }
  }
}
