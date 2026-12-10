// SPDX-License-Identifier: MIT
//
// Writes the golden vectors in tests/vectors/ from turbofec, an independent
// LTE turbo implementation, so `make test` checks sigcpp against it without
// turbofec installed. Run it only to regenerate them:
//
//   cmake -B build -DSIGCPP_BENCH_REFERENCE=ON    (finds turbofec)
//   cmake --build build --target sigcpp-gen-vectors
//   ./build/sigcpp-gen-vectors tests/vectors
//
// Nothing here calls sigcpp: every expected value comes from turbofec. Inputs
// are drawn from std::mt19937_64, whose output the C++ standard fixes, so the
// tests regenerate the same inputs on any platform.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" {
#include <turbofec/rate_match.h>
#include <turbofec/turbo.h>
}

namespace
{

// The 188 LTE block sizes, TS 36.212 Table 5.1.3-3.
auto lte_block_sizes() -> std::vector<int>
{
  std::vector<int> k;
  for (int v = 40; v <= 512; v += 8)
  {
    k.push_back(v);
  }
  for (int v = 528; v <= 1024; v += 16)
  {
    k.push_back(v);
  }
  for (int v = 1056; v <= 2048; v += 32)
  {
    k.push_back(v);
  }
  for (int v = 2112; v <= 6144; v += 64)
  {
    k.push_back(v);
  }
  return k;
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

// Same seed rule as the tests: one stream per block size.
auto info_bits(int k) -> std::vector<uint8_t>
{
  std::mt19937_64 rng(0xC0DEULL + static_cast<uint64_t>(k));
  std::vector<uint8_t> bits(static_cast<std::size_t>(k));
  for (auto& b : bits)
  {
    b = static_cast<uint8_t>(rng() & 1U);
  }
  return bits;
}

struct streams_t
{
  std::vector<uint8_t> d0;
  std::vector<uint8_t> d1;
  std::vector<uint8_t> d2;
};

auto encode(int k) -> streams_t
{
  const auto info = info_bits(k);
  streams_t s{std::vector<uint8_t>(k + 4), std::vector<uint8_t>(k + 4), std::vector<uint8_t>(k + 4)};
  const lte_turbo_code code{2, 4, k, 013, 015};
  lte_turbo_encode(&code, info.data(), s.d0.data(), s.d1.data(), s.d2.data());
  return s;
}

auto write_encoder(const std::string& dir) -> bool
{
  FILE* f = std::fopen((dir + "/turbo_encode.txt").c_str(), "w");
  if (f == nullptr)
  {
    return false;
  }
  std::fprintf(f, "# LTE turbo encoder output from turbofec, all 188 block sizes.\n"
                  "# Input: K bits, bit i = mt19937_64(0xC0DE + K)() & 1 for i = 0..K-1.\n"
                  "# Hash: FNV-1a 64 over the three K + 4 bit streams d0, d1, d2 in turn,\n"
                  "# tails included, one byte (0 or 1) per bit, as TS 36.212 5.1.3.2 lays\n"
                  "# them out.\n"
                  "# K hash\n");
  for (const int k : lte_block_sizes())
  {
    const auto s = encode(k);
    std::vector<uint8_t> all;
    all.insert(all.end(), s.d0.begin(), s.d0.end());
    all.insert(all.end(), s.d1.begin(), s.d1.end());
    all.insert(all.end(), s.d2.begin(), s.d2.end());
    std::fprintf(f, "%d %016llx\n", k, static_cast<unsigned long long>(fnv1a(all)));
  }
  std::fclose(f);
  return true;
}

auto write_rate_match(const std::string& dir) -> bool
{
  FILE* f = std::fopen((dir + "/turbo_rate_match.txt").c_str(), "w");
  if (f == nullptr)
  {
    return false;
  }
  std::fprintf(f, "# LTE turbo rate matching from turbofec (TS 36.212 5.1.4.1, unlimited\n"
                  "# soft buffer N_cb = K_w), applied to the encoder output of\n"
                  "# turbo_encode.txt for the same K.\n"
                  "# E runs from heavy puncturing (E < K) through the whole codeword to\n"
                  "# several repetitions; rv is the redundancy version.\n"
                  "# Hash: FNV-1a 64 over the E output bits, one byte (0 or 1) per bit.\n"
                  "# K E rv hash\n");
  lte_rate_matcher* rm = lte_rate_matcher_alloc();
  for (const int k : {40, 512, 1408, 6144})
  {
    const auto s = encode(k);
    std::vector<signed char> d0(s.d0.begin(), s.d0.end());
    std::vector<signed char> d1(s.d1.begin(), s.d1.end());
    std::vector<signed char> d2(s.d2.begin(), s.d2.end());
    const int n = 3 * k + 12;
    for (const int e : {k / 2 + 1, (2 * n) / 5, n / 2, n - 1, n, n + 7, 2 * n, 5 * n})
    {
      if (e > 28800)
      {
        continue;  // turbofec's MAX_E
      }
      for (int rv = 0; rv < 4; ++rv)
      {
        std::vector<signed char> out(static_cast<std::size_t>(e));
        lte_rate_matcher_io io{k + 4, e, {d0.data(), d1.data(), d2.data()}, out.data()};
        if (lte_rate_match_fw(rm, &io, rv) != 0)
        {
          std::fprintf(stderr, "turbofec rate match failed: K %d E %d rv %d\n", k, e, rv);
          return false;
        }
        std::vector<uint8_t> bits(out.begin(), out.end());
        std::fprintf(f, "%d %d %d %016llx\n", k, e, rv, static_cast<unsigned long long>(fnv1a(bits)));
      }
    }
  }
  lte_rate_matcher_free(rm);
  std::fclose(f);
  return true;
}

// Noisy frames that turbofec's own decoder decodes without error, stored as
// the llr8_t LLRs sigcpp reads (raw = 8 * LLR, positive = bit 0, rate-1/3
// layout [s, p1, p2] per bit, then the 12 tail bits as sigcpp orders them).
auto write_decoder(const std::string& dir) -> bool
{
  FILE* f = std::fopen((dir + "/turbo_decode_llr8.txt").c_str(), "w");
  if (f == nullptr)
  {
    return false;
  }
  std::fprintf(f, "# Noisy LTE turbo frames: turbofec's encoder output over BPSK and AWGN,\n"
                  "# kept only if turbofec's decoder recovers every bit in 8 iterations.\n"
                  "# Each frame is a header line \"K ebn0_db\" and then one line of 3K + 12\n"
                  "# int8 LLRs in hex (raw = round(8 * LLR), clamped to +-127; positive\n"
                  "# means bit 0). Order: d0_i, d1_i, d2_i for each bit i < K, then the\n"
                  "# twelve tail values, value j being stream j %% 3 at position K + j / 3.\n"
                  "# The expected output is the encoder input of turbo_encode.txt.\n");
  tdecoder* td = alloc_tdec();
  for (const auto& [k, ebn0] : std::array<std::pair<int, double>, 3>{{{40, 3.0}, {1408, 1.5}, {6144, 1.2}}})
  {
    const auto info = info_bits(k);
    const auto s = encode(k);
    const int n = 3 * k + 12;
    const double sigma = std::sqrt(1.0 / (2.0 * (static_cast<double>(k) / n) * std::pow(10.0, ebn0 / 10.0)));
    std::mt19937_64 rng(0x5EEDULL + static_cast<uint64_t>(k));
    const auto gauss = [&rng]
    {
      // Box-Muller from 53-bit uniforms, so no library distribution is involved.
      const double u1 = (static_cast<double>(rng() >> 11) + 0.5) * 0x1.0p-53;
      const double u2 = static_cast<double>(rng() >> 11) * 0x1.0p-53;
      return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    };
    // Received symbols per stream position, then both decoders' inputs.
    std::array<std::vector<double>, 3> y{std::vector<double>(k + 4), std::vector<double>(k + 4),
                                         std::vector<double>(k + 4)};
    const std::array<const std::vector<uint8_t>*, 3> d{&s.d0, &s.d1, &s.d2};
    for (std::size_t st = 0; st < 3; ++st)
    {
      for (int i = 0; i < k + 4; ++i)
      {
        y[st][i] = ((*d[st])[i] != 0 ? -1.0 : 1.0) + sigma * gauss();
      }
    }
    std::array<std::vector<int8_t>, 3> tf{std::vector<int8_t>(k + 4), std::vector<int8_t>(k + 4),
                                          std::vector<int8_t>(k + 4)};
    for (std::size_t st = 0; st < 3; ++st)
    {
      for (int i = 0; i < k + 4; ++i)
      {
        // turbofec: received symbol at amplitude 32, positive = bit 1.
        tf[st][i] = static_cast<int8_t>(std::clamp(-32.0 * y[st][i], -127.0, 127.0));
      }
    }
    std::vector<uint8_t> out(static_cast<std::size_t>(k));
    lte_turbo_decode_unpack(td, k, 8, out.data(), tf[0].data(), tf[1].data(), tf[2].data());
    if (out != info)
    {
      std::fprintf(stderr, "turbofec did not decode K %d at %.1f dB; pick a higher SNR\n", k, ebn0);
      return false;
    }

    const auto llr8 = [sigma](double v)
    {
      const double llr = 2.0 * v / (sigma * sigma);
      return static_cast<int8_t>(std::clamp(std::lround(8.0 * llr), -127L, 127L));
    };
    std::vector<int8_t> seq;
    for (int i = 0; i < k; ++i)
    {
      seq.push_back(llr8(y[0][i]));
      seq.push_back(llr8(y[1][i]));
      seq.push_back(llr8(y[2][i]));
    }
    // Tails, in sigcpp's order: twelve values, value j being stream j % 3 at
    // position K + j / 3 (positions K .. K+3 of each stream).
    const auto at = [&](std::size_t st, int t) { return llr8(y[st][k + t]); };
    for (int j = 0; j < 12; ++j)
    {
      seq.push_back(at(static_cast<std::size_t>(j % 3), j / 3));
    }

    std::fprintf(f, "%d %.1f\n", k, ebn0);
    for (const int8_t v : seq)
    {
      std::fprintf(f, "%02x", static_cast<unsigned>(static_cast<uint8_t>(v)));
    }
    std::fprintf(f, "\n");
  }
  free_tdec(td);
  std::fclose(f);
  return true;
}

} // namespace

auto main(int argc, char** argv) -> int
{
  if (argc != 2)
  {
    std::fprintf(stderr, "usage: %s <output directory>\n", argv[0]);
    return 2;
  }
  const std::string dir = argv[1];
  if (!write_encoder(dir) || !write_rate_match(dir) || !write_decoder(dir))
  {
    return 1;
  }
  std::printf("wrote turbo_encode.txt, turbo_rate_match.txt and turbo_decode_llr8.txt to %s\n", dir.c_str());
  return 0;
}
