// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include <sig/simd/kernels.hpp>
#include <catch2/catch_test_macros.hpp>

#include "sig/fec.hpp"
#include "sig/modem.hpp"
#include "sig/simd/dispatch.hpp"
#include "sig/sync/channel.hpp"

using namespace sig;

TEST_CASE("SIMD Viterbi decoder matches scalar oracle across all ISAs, K=5..9, puncturing, and WAVA tail-biting", "[fec][viterbi]")
{
  prng_t rng(202605);
  psk_modem_t<float, 4> qpsk;

  SECTION("Differential multi-ISA agreement on noisy K=5, K=7, K=9, and LTE rate-1/3 tail-biting trellises")
  {
    const std::array<conv_code_spec_t, 4> specs = {{
        conv_presets::gsm_k5_r12(),
        conv_presets::ccsds_k7_r12(/*invert_g2=*/true),
        conv_presets::lte_k7_r13(conv_term_e::tail_biting),
        conv_presets::nasa_k9_r12(),
    }};

    constexpr std::size_t INFO_LEN = 240;
    aligned_buffer_t<uint8_t> info(INFO_LEN);
    for (std::size_t i = 0; i < INFO_LEN; ++i)
    {
      info[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
    }

    for (const auto& spec : specs)
    {
      conv_encoder_t enc(spec);
      viterbi_decoder_t dec(spec, INFO_LEN);
      REQUIRE(enc.valid());
      REQUIRE(dec.valid());

      const std::size_t coded_len = enc.coded_length(INFO_LEN);
      // Pad coded_len to even for QPSK modulation if odd:
      const std::size_t padded_coded = (coded_len + 1U) & ~std::size_t{1};
      aligned_buffer_t<uint8_t> coded(padded_coded, 0U);
      aligned_buffer_t<std::complex<float>> syms(padded_coded / 2);
      aligned_buffer_t<llr8_t> llrs(padded_coded);
      aligned_buffer_t<uint8_t> ref_out(INFO_LEN);
      aligned_buffer_t<uint8_t> isa_out(INFO_LEN);

      REQUIRE(enc.encode(info.span(), coded.span()).value() == coded_len);
      REQUIRE(qpsk.modulate_bits(coded.span(), syms.span()).value() == syms.size());

      // Moderate AWGN (Eb/N0 = 4.5 dB): forces non-trivial ACS tie/survivor paths while decoding error-free!
      const double code_rate = static_cast<double>(INFO_LEN) / static_cast<double>(coded_len);
      const auto n0 = static_cast<float>(eb_n0_to_noise_variance(4.5, 2.0 * code_rate));
      channel_sim_t<float> chan(4242);
      chan.set_noise_variance(n0);
      (void)chan.apply(syms.span(), syms.span());
      (void)qpsk.demodulate_llr8(syms.span(), n0, 8.0f, llrs.span());

      (void)simd::select_arch(simd::arch_e::scalar);
      REQUIRE(dec.decode(llrs.span().first(coded_len), ref_out.span()).value() == INFO_LEN);
      REQUIRE(count_bit_errors(info.span(), ref_out.span()) == 0U);

      for (const auto arch : simd::supported_archs())
      {
        (void)simd::select_arch(arch);
        test::alloc_guard_t guard;
        REQUIRE(dec.decode(llrs.span().first(coded_len), isa_out.span()).value() == INFO_LEN);
        REQUIRE(guard.allocations() == 0U);
        REQUIRE(count_bit_errors(ref_out.span(), isa_out.span()) == 0U);
      }
    }
    (void)simd::reset_arch();
  }

  SECTION("IEEE 802.11 punctured rates 2/3, 3/4, and 5/6 + AWGN coding gain at Eb/N0 = 5.5 dB")
  {
    constexpr std::size_t INFO_LEN = 1200;
    conv_encoder_t enc(conv_presets::wlan_k7_r12());
    viterbi_decoder_t dec(conv_presets::wlan_k7_r12(), INFO_LEN);

    aligned_buffer_t<uint8_t> info(INFO_LEN);
    for (std::size_t i = 0; i < INFO_LEN; ++i)
    {
      info[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
    }

    const std::size_t mother_len = enc.coded_length(INFO_LEN);
    aligned_buffer_t<uint8_t> mother_bits(mother_len);
    REQUIRE(enc.encode(info.span(), mother_bits.span()).value() == mother_len);

    for (const auto& pat : {puncture_pattern_t::ieee80211_r23(),
                            puncture_pattern_t::ieee80211_r34(),
                            puncture_pattern_t::ieee80211_r56()})
    {
      const std::size_t punc_len = pat.punctured_length(mother_len);
      const std::size_t pad_len = (punc_len + 1U) & ~std::size_t{1};
      aligned_buffer_t<uint8_t> punc_bits(pad_len, 0U);
      aligned_buffer_t<std::complex<float>> syms(pad_len / 2);
      aligned_buffer_t<llr8_t> punc_llrs(pad_len);
      aligned_buffer_t<llr8_t> depunc_llrs(mother_len);
      aligned_buffer_t<uint8_t> out(INFO_LEN);

      const double eff_rate = static_cast<double>(INFO_LEN) / static_cast<double>(punc_len);
      const auto n0 = static_cast<float>(eb_n0_to_noise_variance(6.0, 2.0 * eff_rate));
      channel_sim_t<float> chan(9191);
      chan.set_noise_variance(n0);

      test::alloc_guard_t guard;
      REQUIRE(pat.puncture_bits(mother_bits.span(), punc_bits.span()).value() == punc_len);
      (void)qpsk.modulate_bits(punc_bits.span(), syms.span());
      (void)chan.apply(syms.span(), syms.span());
      (void)qpsk.demodulate_llr8(syms.span(), n0, 8.0f, punc_llrs.span());
      REQUIRE(pat.depuncture(punc_llrs.span().first(punc_len), depunc_llrs.span()).value() == mother_len);
      REQUIRE(dec.decode(depunc_llrs.span(), out.span()).value() == INFO_LEN);
      REQUIRE(guard.allocations() == 0U);

      REQUIRE(count_bit_errors(info.span(), out.span()) == 0U);
    }
  }
}

namespace
{

// A plain Viterbi decoder for the reference: int32 metrics with no saturation
// or renormalization, one byte per decision, and the branch metrics the
// library's decoder documents (LLRs halved toward zero until the sum of their
// magnitudes fits an int8_t; correlation +L for a 0 bit, -L for a 1). Ties go
// to the lower predecessor and to the lowest final state, as the library's do.
auto reference_viterbi(const conv_code_spec_t& spec, std::span<const llr8_t> llrs, std::span<uint8_t> out) -> void
{
  const std::size_t n_states = spec.num_states();
  const std::size_t half = n_states / 2;
  const std::size_t mem = spec.memory();
  const unsigned r_inv = spec.rate_inv;
  const std::size_t steps = llrs.size() / r_inv;
  std::array<uint16_t, 4> rev{};
  for (unsigned r = 0; r < r_inv; ++r)
  {
    rev[r] = detail::reflect_poly_k(spec.polys[r], spec.constraint_len);
  }

  constexpr int32_t NEG_INF = std::numeric_limits<int32_t>::min() / 2;
  std::vector<int32_t> metric(n_states, NEG_INF);
  std::vector<int32_t> next(n_states);
  std::vector<uint8_t> dec(steps * n_states);
  metric[0] = 0;
  for (std::size_t t = 0; t < steps; ++t)
  {
    std::array<int32_t, 4> l{};
    int32_t sum = 0;
    for (unsigned r = 0; r < r_inv; ++r)
    {
      l[r] = llrs[t * r_inv + r].raw;
      sum += l[r] < 0 ? -l[r] : l[r];
    }
    while (sum > 127)
    {
      sum = 0;
      for (unsigned r = 0; r < r_inv; ++r)
      {
        l[r] /= 2;
        sum += l[r] < 0 ? -l[r] : l[r];
      }
    }
    for (std::size_t ns = 0; ns < n_states; ++ns)
    {
      int32_t cand[2]{};
      for (std::size_t which = 0; which < 2; ++which)
      {
        const std::size_t p = (ns >> 1) + which * half;
        const uint8_t code = detail::conv_output_codeword(static_cast<uint32_t>((p << 1) | (ns & 1U)), r_inv, rev, spec.invert_mask);
        int32_t corr = 0;
        for (unsigned r = 0; r < r_inv; ++r)
        {
          corr += ((code >> r) & 1U) != 0U ? -l[r] : l[r];
        }
        cand[which] = metric[p] + corr;
      }
      dec[t * n_states + ns] = cand[1] > cand[0] ? 1U : 0U;
      next[ns] = std::max(cand[0], cand[1]);
    }
    std::swap(metric, next);
  }

  std::size_t st = 0;
  if (spec.termination == conv_term_e::truncated)
  {
    st = static_cast<std::size_t>(std::max_element(metric.begin(), metric.end()) - metric.begin());
  }
  const std::size_t info_len = spec.termination == conv_term_e::zero_tailed ? steps - mem : steps;
  for (std::size_t t = steps; t > 0; --t)
  {
    if (t <= info_len)
    {
      out[t - 1] = static_cast<uint8_t>(st & 1U);
    }
    st = (st >> 1) | (static_cast<std::size_t>(dec[(t - 1) * n_states + st]) << (mem - 1));
  }
}

} // namespace

TEST_CASE("Viterbi decoder matches a plain reference decoder bit for bit at K=3..9 on every ISA", "[fec][viterbi]")
{
  // Noisy enough that every block decodes with errors, so the survivors and the
  // traceback are checked, not just a clean path; K=3 and 4 fill part of one
  // decision byte, K=8 and 9 take more than one word a step. Large LLRs (to
  // the halving rule) and erasures (zero) are mixed in. Each code comes in a
  // form whose generators all tap both ends of the register (one table lookup
  // a butterfly) and one whose last generator skips the oldest tap (four).
  constexpr std::array<std::array<uint16_t, 2>, 7> POLYS = {{
      {07U, 05U},
      {017U, 015U},
      {023U, 035U},
      {053U, 075U},
      {0133U, 0171U},
      {0247U, 0371U},
      {0561U, 0753U},
  }};
  prng_t rng(7019);
  for (unsigned k = 3; k <= 9; ++k)
  {
    for (const unsigned r_inv : {2U, 3U, 4U})
    {
      for (const auto term : {conv_term_e::zero_tailed, conv_term_e::truncated})
      {
        for (const bool symmetric : {true, false})
        {
          conv_code_spec_t spec{};
          spec.constraint_len = k;
          spec.rate_inv = r_inv;
          const uint16_t top = static_cast<uint16_t>(1U << (k - 1));
          spec.polys = {POLYS[k - 3][0], POLYS[k - 3][1],
                        static_cast<uint16_t>(POLYS[k - 3][0] ^ POLYS[k - 3][1] ^ top ^ 1U),
                        static_cast<uint16_t>(top | 3U)};
          if (!symmetric)
          {
            spec.polys[r_inv - 1] = static_cast<uint16_t>(spec.polys[r_inv - 1] & ~1U);
          }
          spec.termination = term;
          spec.invert_mask = static_cast<uint8_t>(k & 1U);
          REQUIRE(spec.valid());

          const std::size_t info_len = (k & 1U) != 0U ? 333 : 1000;
          conv_encoder_t enc(spec);
          viterbi_decoder_t dec(spec, info_len);
          REQUIRE(dec.valid());
          std::vector<uint8_t> info(info_len);
          for (auto& b : info)
          {
            b = static_cast<uint8_t>(rng.next_u64() & 1U);
          }
          std::vector<uint8_t> coded(enc.coded_length(info_len));
          REQUIRE(enc.encode(info, coded).value() == coded.size());
          aligned_buffer_t<llr8_t> llrs(coded.size());
          for (std::size_t i = 0; i < coded.size(); ++i)
          {
            const double noise = rng.complex_normal_unit<double>().real() * 30.0 * std::sqrt(static_cast<double>(r_inv));
            double v = (coded[i] != 0U ? -24.0 : 24.0) + noise;
            if ((rng.next_u64() % 16U) == 0U)
            {
              v *= 6.0;
            }
            if ((rng.next_u64() % 32U) == 0U)
            {
              v = 0.0;
            }
            llrs[i].raw = static_cast<int8_t>(std::clamp(v, -127.0, 127.0));
          }

          std::vector<uint8_t> expected(info_len);
          reference_viterbi(spec, llrs.span(), expected);
          INFO("K=" << k << " rate 1/" << r_inv << (term == conv_term_e::truncated ? " truncated" : " zero-tailed")
                    << (symmetric ? "" : ", asymmetric"));
          CHECK(count_bit_errors(std::span<const uint8_t>(info), std::span<const uint8_t>(expected)) > 0U);
          for (const auto arch : simd::supported_archs())
          {
            (void)simd::select_arch(arch);
            std::vector<uint8_t> got(info_len, 2U);
            REQUIRE(dec.decode(llrs.span(), got).value() == info_len);
            INFO("arch " << simd::to_string(arch));
            CHECK(got == expected);
          }
        }
      }
    }
  }
  (void)simd::reset_arch();
}

TEST_CASE("LTE QPP parameter table covers all 188 36.212 block sizes and every row is a valid permutation", "[fec][turbo][qpp]")
{
  // The standard's K sequence: 40..512 step 8, 528..1024 step 16,
  // 1056..2048 step 32, 2112..6144 step 64. 188 values.
  std::vector<std::size_t> sizes;
  for (std::size_t k = 40; k <= 512; k += 8) { sizes.push_back(k); }
  for (std::size_t k = 528; k <= 1024; k += 16) { sizes.push_back(k); }
  for (std::size_t k = 1056; k <= 2048; k += 32) { sizes.push_back(k); }
  for (std::size_t k = 2112; k <= 6144; k += 64) { sizes.push_back(k); }
  REQUIRE(sizes.size() == 188U);

  SECTION("every standard block size resolves to its own row")
  {
    for (const std::size_t k : sizes)
    {
      INFO("K=" << k);
      const auto p = lookup_lte_qpp(k);
      REQUIRE(p.has_value());
      CHECK(p->block_size == k);
      CHECK(p->f1 > 0U);
      CHECK(p->f2 > 0U);
    }
  }

  SECTION("every row satisfies the QPP conditions and permutes [0, K) exactly")
  {
    // pi(i) = (f1*i + f2*i^2) mod K is a bijection iff gcd(f1, K) == 1 and
    // every prime factor of K divides f2. Both are checked, and then the
    // permutation is verified exhaustively -- a typo in f1 or f2 that breaks
    // either property is caught here rather than showing up as a decode
    // failure. (A typo that happens to preserve both is not: see the
    // known-answer section below, and the comment on `lookup_lte_qpp`.)
    for (const std::size_t k : sizes)
    {
      INFO("K=" << k);
      const auto p = lookup_lte_qpp(k);
      REQUIRE(p.has_value());

      const auto gcd = [](std::size_t a, std::size_t b) noexcept
      {
        while (b != 0U) { const std::size_t t = a % b; a = b; b = t; }
        return a;
      };
      CHECK(gcd(p->f1, k) == 1U);

      std::size_t rem = k;
      for (std::size_t prime = 2; prime * prime <= rem; ++prime)
      {
        if ((rem % prime) == 0U)
        {
          CHECK((p->f2 % prime) == 0U);
          while ((rem % prime) == 0U) { rem /= prime; }
        }
      }
      if (rem > 1U)
      {
        CHECK((p->f2 % rem) == 0U);
      }

      std::vector<uint8_t> seen(k, 0U);
      const std::size_t f1 = p->f1;
      const std::size_t f2 = p->f2;
      for (std::size_t i = 0; i < k; ++i)
      {
        const std::size_t pi = (f1 * i + f2 * i * i) % k;
        REQUIRE(seen[pi] == 0U);
        seen[pi] = 1U;
      }
    }
  }

  SECTION("rows cross-checked against an independent implementation are exact")
  {
    // These 24 were read out of a second, unrelated LTE implementation's f1/f2
    // tables and agree with this one exactly. The other 164 rows come from one
    // source plus the structural checks above, so this is the subset with
    // two-source agreement -- and it is the only kind of check that catches a
    // wrong-but-still-valid row. K = 1536 was (47, 96), the K = 3072 row, which
    // passes every structural test above while permuting 1512 of its 1536
    // positions differently from the standard.
    struct row_t { std::size_t k; uint32_t f1; uint32_t f2; };
    static constexpr std::array<row_t, 24> PINNED = {{
        {40, 3, 10},    {48, 7, 12},    {56, 19, 42},   {64, 7, 16},
        {72, 7, 18},    {80, 11, 20},   {88, 5, 22},    {96, 11, 24},
        {104, 7, 26},   {112, 41, 84},  {120, 103, 90}, {128, 15, 32},
        {192, 23, 48},  {256, 15, 32},  {320, 21, 120}, {384, 23, 48},
        {512, 31, 64},  {768, 217, 48}, {1024, 31, 64}, {1536, 71, 48},
        {2048, 31, 64}, {3072, 47, 96}, {4096, 31, 64}, {6144, 263, 480},
    }};
    for (const auto& row : PINNED)
    {
      INFO("K=" << row.k);
      const auto p = lookup_lte_qpp(row.k);
      REQUIRE(p.has_value());
      CHECK(p->f1 == row.f1);
      CHECK(p->f2 == row.f2);
    }
  }

  SECTION("sizes outside the standard's sequence are rejected, not rounded")
  {
    // Each of these sits inside a step region but off its grid, so an index
    // computed without the stored-K comparison would hand back a neighbour's
    // parameters.
    for (const std::size_t k : {std::size_t{0}, std::size_t{8}, std::size_t{39},
                                std::size_t{44}, std::size_t{520}, std::size_t{1040},
                                std::size_t{2080}, std::size_t{6145}, std::size_t{8192}})
    {
      INFO("K=" << k);
      CHECK_FALSE(lookup_lte_qpp(k).has_value());
    }
  }
}

TEST_CASE("CRC-aided early stop ends turbo iteration sooner and never fires on a wrong block", "[fec][turbo][crc]")
{
  // An LTE code block is [payload | gCRC24B]. Stopping when that CRC checks is
  // both cheaper than running the iteration budget out and stronger than the
  // hard-decision agreement criterion, which can only say the two constituent
  // decoders stopped disagreeing -- not that they agreed on the right answer.
  constexpr std::size_t K = 512;
  constexpr std::size_t PAYLOAD = K - 24;

  turbo_encoder_t enc(K);
  turbo_decoder_t dec(K);
  REQUIRE(enc.valid());
  REQUIRE(dec.valid());

  const std::size_t coded_len = enc.coded_size();
  psk_modem_t<float, 4> qpsk;
  prng_t rng(24024);

  aligned_buffer_t<uint8_t> payload(PAYLOAD);
  aligned_buffer_t<uint8_t> frame(K);
  aligned_buffer_t<uint8_t> coded(coded_len);
  aligned_buffer_t<std::complex<float>> syms(coded_len / 2);
  aligned_buffer_t<float> llrs(coded_len);
  aligned_buffer_t<uint8_t> rx_hook(K);
  aligned_buffer_t<uint8_t> rx_plain(K);

  const double rate = static_cast<double>(K) / static_cast<double>(coded_len);
  const auto n0 = static_cast<float>(eb_n0_to_noise_variance(2.5, 2.0 * rate));
  channel_sim_t<float> chan(1234);
  chan.set_noise_variance(n0);

  const auto hook = lte_crc24b_stop_hook();
  std::size_t hook_iters = 0;
  std::size_t plain_iters = 0;
  std::size_t hook_stops = 0;
  std::size_t blocks_correct = 0;
  // Enough blocks that a hook which disagrees with the emitted block only on
  // marginal bits -- roughly one block in ten -- cannot slip through.
  constexpr int BLOCKS = 120;

  for (int blk = 0; blk < BLOCKS; ++blk)
  {
    for (std::size_t i = 0; i < PAYLOAD; ++i)
    {
      payload[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
    }
    REQUIRE(crc24b_lte_t::attach_bits(payload.span(), frame.span()).has_value());
    REQUIRE(crc24b_lte_t::check_bits(frame.span()));

    REQUIRE(enc.encode(frame.span(), coded.span()).value() == coded_len);
    (void)qpsk.modulate_bits(coded.span(), syms.span());
    (void)chan.apply(syms.span(), syms.span());
    (void)qpsk.demodulate_llr(syms.span(), n0, llrs.span());

    test::alloc_guard_t guard;
    const auto st_hook = dec.decode(llrs.span(), rx_hook.span(), 12, sig::log_map_e::max_log, hook);
    REQUIRE(guard.allocations() == 0U);
    const auto st_plain = dec.decode(llrs.span(), rx_plain.span(), 12, sig::log_map_e::max_log);
    REQUIRE(st_hook.has_value());
    REQUIRE(st_plain.has_value());

    hook_iters += st_hook->iterations_used;
    plain_iters += st_plain->iterations_used;

    // The hook may only report a stop when the emitted block really does carry
    // a valid CRC -- that is the whole claim being made.
    if (st_hook->stop_hook_passed)
    {
      ++hook_stops;
      CHECK(st_hook->converged);
      // The claim the hook makes is about the block the caller receives, not
      // about some intermediate decision vector. REQUIRE, not CHECK: a single
      // violation means the hook is reading the wrong thing.
      REQUIRE(crc24b_lte_t::check_bits(std::span<const uint8_t>{rx_hook.data(), K}));
    }

    // Stopping early must not change the answer where both decode cleanly.
    if (count_bit_errors(frame.span(), rx_plain.span()) == 0U)
    {
      ++blocks_correct;
      CHECK(count_bit_errors(frame.span(), rx_hook.span()) == 0U);
    }
  }

  // Guard against a vacuous pass: the channel has to be benign enough that
  // blocks actually decode, or none of the above means anything.
  REQUIRE(blocks_correct >= BLOCKS - 6);
  CHECK(hook_stops >= BLOCKS - 6);
  // And the hook has to be earning its keep rather than just tracking the
  // existing criterion.
  CHECK(hook_iters < plain_iters);
  INFO("hook iterations " << hook_iters << " vs agreement-only " << plain_iters);
}

TEST_CASE("gCRC24B accepts the all-zero block, so a CRC early stop can fire on a dead channel", "[fec][turbo][crc]")
{
  // 3GPP gCRC24B has a zero init and zero final XOR, which makes the all-zero
  // frame a valid codeword. This is the standard's definition rather than a
  // defect, but it is a real limit on CRC-aided early stopping and it is
  // documented on `lte_crc24b_stop_hook`, so pin it rather than let someone
  // discover it in the field.
  aligned_buffer_t<uint8_t> zeros(512);
  std::fill_n(zeros.data(), zeros.size(), uint8_t{0});
  CHECK(crc24b_lte_t::check_bits(zeros.span()));
}

TEST_CASE("Turbo stop hook is not consulted into a false stop on an undecodable block", "[fec][turbo][crc]")
{
  // Pure noise: the CRC must never pass, so the hook must never report a stop
  // and the decoder must run its full budget.
  constexpr std::size_t K = 256;
  turbo_decoder_t dec(K);
  REQUIRE(dec.valid());

  const std::size_t coded_len = 3 * K + 12;
  aligned_buffer_t<float> llrs(coded_len);
  aligned_buffer_t<uint8_t> out(K);
  prng_t rng(777);
  for (std::size_t i = 0; i < coded_len; ++i)
  {
    llrs[i] = (static_cast<float>(rng.next_u64() % 2000U) - 1000.0f) * 0.002f;
  }

  const auto st = dec.decode(llrs.span(), out.span(), 8, sig::log_map_e::max_log, lte_crc24b_stop_hook());
  REQUIRE(st.has_value());
  CHECK_FALSE(st->stop_hook_passed);
  CHECK_FALSE(crc24b_lte_t::check_bits(std::span<const uint8_t>{out.data(), K}));
}

TEST_CASE("Fixed-point turbo batch decoding is bit-exact across ISAs and matches float quality", "[fec][turbo][i16]")
{
  // The int16 batch kernel is pure integer arithmetic -- add, subtract, max and
  // shift, with no reassociation anywhere -- so every ISA must produce not just
  // an equivalent result but the identical one. That makes cross-ISA equality a
  // real test of the lane indexing in each wrapper, which a float kernel can
  // only check to a tolerance.
  constexpr std::size_t K = 512;
  constexpr std::size_t FRAMES = 37;  // deliberately not a multiple of 16

  turbo_encoder_t enc(K);
  turbo_decoder_t dec;
  REQUIRE(dec.configure_lte(K, sig::batch_e::enabled).has_value());
  const std::size_t n = enc.coded_size();

  prng_t rng(0x1D16u);
  aligned_buffer_t<uint8_t> info(FRAMES * K);
  aligned_buffer_t<uint8_t> coded(n);
  aligned_buffer_t<float> llrs(FRAMES * n);
  std::size_t uncoded_errs = 0;
  for (std::size_t f = 0; f < FRAMES; ++f)
  {
    for (std::size_t i = 0; i < K; ++i)
    {
      info[f * K + i] = static_cast<uint8_t>(rng.next_u64() & 1U);
    }
    REQUIRE(enc.encode(info.span().subspan(f * K, K), coded.span()).has_value());
    for (std::size_t j = 0; j < n; ++j)
    {
      const float x = coded[j] != 0U ? -1.0f : 1.0f;
      llrs[f * n + j] = 2.0f * (x + 0.9f * rng.complex_normal_unit<float>().real());
      uncoded_errs += ((llrs[f * n + j] < 0.0f ? 1U : 0U) != coded[j]) ? 1U : 0U;
    }
  }
  REQUIRE(uncoded_errs > 100U);

  SECTION("every ISA produces the same bits, allocating nothing")
  {
    aligned_buffer_t<uint8_t> first(FRAMES * K);
    bool have_first = false;
    for (const auto arch : simd::supported_archs())
    {
      (void)simd::select_arch(arch);
      aligned_buffer_t<uint8_t> out(FRAMES * K);

      test::alloc_guard_t guard;
      const auto got = dec.decode_batch_i16(llrs.span(), out.span(), FRAMES, /*max_iterations=*/8);
      REQUIRE(guard.allocations() == 0U);
      REQUIRE(got.has_value());

      if (!have_first)
      {
        std::copy_n(out.data(), FRAMES * K, first.data());
        have_first = true;
      }
      else
      {
        for (std::size_t i = 0; i < FRAMES * K; ++i)
        {
          REQUIRE(out[i] == first[i]);
        }
      }
    }
    (void)simd::reset_arch();

    // And the bits it agrees on are the transmitted ones: at this SNR the code
    // closes a channel that was wrong in over a hundred positions per frame.
    std::size_t errs = 0;
    for (std::size_t i = 0; i < FRAMES * K; ++i)
    {
      errs += (first[i] != info[i]) ? 1U : 0U;
    }
    REQUIRE(errs == 0U);
  }

  SECTION("quality tracks the float path on the same channel realization")
  {
    // Quantizing to int16 must not cost error-rate performance. Compared frame
    // by frame on identical LLRs rather than by rerunning the channel, so the
    // only difference between the two numbers is the arithmetic.
    aligned_buffer_t<uint8_t> out_f32(FRAMES * K);
    aligned_buffer_t<uint8_t> out_i16(FRAMES * K);
    REQUIRE(dec.decode_batch(llrs.span(), out_f32.span(), FRAMES, 8, sig::log_map_e::max_log).has_value());
    REQUIRE(dec.decode_batch_i16(llrs.span(), out_i16.span(), FRAMES, 8).has_value());

    std::size_t disagree = 0;
    for (std::size_t i = 0; i < FRAMES * K; ++i)
    {
      disagree += (out_f32[i] != out_i16[i]) ? 1U : 0U;
    }
    // Both decode this block set cleanly, so they agree bit for bit. Broad
    // error-rate equivalence across the waterfall is a measurement rather than
    // a unit test; see the fixed-point notes in turbo.hpp.
    REQUIRE(disagree == 0U);
  }

  SECTION("argument checking")
  {
    aligned_buffer_t<uint8_t> out(FRAMES * K);
    REQUIRE_FALSE(dec.decode_batch_i16(llrs.span(), out.span(), FRAMES, 0).has_value());
    REQUIRE_FALSE(dec.decode_batch_i16(llrs.span().first(n), out.span(), FRAMES, 8).has_value());
    REQUIRE_FALSE(dec.decode_batch_i16(llrs.span(), out.span().first(K), FRAMES, 8).has_value());

    // Batch decoding has to be asked for at configure time, since it is what
    // allocates the interleaved buffers.
    turbo_decoder_t plain;
    REQUIRE(plain.configure_lte(K, sig::batch_e::disabled).has_value());
    REQUIRE_FALSE(plain.decode_batch_i16(llrs.span(), out.span(), FRAMES, 8).has_value());
  }

  SECTION("the kernel declines a width it was not instantiated for")
  {
    // Only batch 16 is compiled; the dispatcher must reject anything else rather
    // than leave the output untouched and report success.
    constexpr std::size_t KK = 64;
    std::vector<int16_t> sys(KK * 16, 0), apr(KK * 16, 0), par(KK * 16, 0), tail(6 * 16, 0);
    std::vector<int16_t> alpha((KK + 1) * 8 * 16, 0), ext(KK * 16, 0), app(KK * 16, 0);
    for (std::size_t i = 0; i < KK * 16; ++i)
    {
      sys[i] = 96;
      par[i] = 64;
    }

    constexpr int16_t SENTINEL = 12345;
    for (const std::size_t bad : {std::size_t{1}, std::size_t{8}, std::size_t{15}, std::size_t{32}})
    {
      std::fill(ext.begin(), ext.end(), SENTINEL);
      simd::turbo_lte_siso_batch_i16(sys.data(), apr.data(), par.data(), tail.data(), KK, bad,
                                     alpha.data(), ext.data(), app.data());
      REQUIRE(ext[0] == SENTINEL);
    }

    std::fill(ext.begin(), ext.end(), SENTINEL);
    simd::turbo_lte_siso_batch_i16(sys.data(), apr.data(), par.data(), tail.data(), KK, 16,
                                   alpha.data(), ext.data(), app.data());
    REQUIRE(ext[0] != SENTINEL);
    // A strongly positive systematic LLR with zero a priori must come back as a
    // positive extrinsic, which pins the sign convention as well as the width.
    REQUIRE(ext[0] > 0);
  }
}

TEST_CASE("Turbo decoders keep the sign of infinite and huge LLRs", "[fec][turbo][i16]")
{
  // Known bits are often marked with +-inf, and every decoder used to turn a
  // perfect channel so marked into coin flips. The int16 paths rounded before
  // clipping, and the conversion of anything beyond +-2^31 (here +-inf * 32)
  // gave INT_MIN on x86, a confident 1. The float `decode` overflowed its path
  // metrics to inf - inf = NaN, on +-inf and on values near FLT_MAX alike.
  constexpr std::size_t K = 512;
  constexpr std::size_t FRAMES = 5; // not a multiple of the batch width
  turbo_encoder_t enc;
  REQUIRE(enc.configure_lte(K));
  turbo_decoder_t dec;
  REQUIRE(dec.configure_lte(K, batch_e::enabled));
  const std::size_t n = enc.coded_size();

  std::vector<uint8_t> info(FRAMES * K);
  std::vector<uint8_t> coded(n);
  std::vector<float> llr(FRAMES * n);
  uint32_t lcg = 12345U;
  for (std::size_t f = 0; f < FRAMES; ++f)
  {
    for (std::size_t i = 0; i < K; ++i)
    {
      lcg = lcg * 1664525U + 1013904223U;
      info[f * K + i] = static_cast<uint8_t>(lcg >> 31);
    }
    REQUIRE(enc.encode(std::span<const uint8_t>(info).subspan(f * K, K), coded));
    for (std::size_t i = 0; i < n; ++i)
    {
      // Infinities, values near FLT_MAX, and values far past 2^31 / 32.
      const float mag = (i % 3 == 0) ? std::numeric_limits<float>::infinity() : (i % 3 == 1) ? 3.0e38f : 1.0e12f;
      llr[f * n + i] = coded[i] != 0U ? -mag : mag;
    }
  }

  std::vector<uint8_t> out(FRAMES * K);
  REQUIRE(dec.decode_batch_i16(llr, out, FRAMES, 4));
  CHECK(out == info);

  std::vector<uint8_t> one(K);
  for (std::size_t f = 0; f < FRAMES; ++f)
  {
    REQUIRE(dec.decode_windowed(std::span<const float>(llr).subspan(f * n, n), one, 4));
    CHECK(std::equal(one.begin(), one.end(), info.begin() + static_cast<std::ptrdiff_t>(f * K)));
  }

  for (const auto metric : {log_map_e::max_log, log_map_e::exact})
  {
    REQUIRE(dec.decode_batch(llr, out, FRAMES, 4, metric));
    CHECK(out == info);
    for (std::size_t f = 0; f < FRAMES; ++f)
    {
      REQUIRE(dec.decode(std::span<const float>(llr).subspan(f * n, n), one, 4, metric));
      CHECK(std::equal(one.begin(), one.end(), info.begin() + static_cast<std::ptrdiff_t>(f * K)));
    }
  }
}

TEST_CASE("Float turbo decoders use known bits marked with huge or infinite LLRs", "[fec][turbo]")
{
  // The float SISOs mark unreachable states with -1e9. Known bits marked past
  // about 1e7 used to push live path metrics beyond that, and every noisy
  // frame carrying one failed, at any SNR; the decoders now clamp at 1e6.
  constexpr std::size_t K = 512;
  constexpr std::size_t FRAMES = 8;
  turbo_encoder_t enc;
  REQUIRE(enc.configure_lte(K));
  turbo_decoder_t dec;
  REQUIRE(dec.configure_lte(K, batch_e::enabled));
  const std::size_t n = enc.coded_size();

  prng_t rng(77);
  std::vector<uint8_t> info(FRAMES * K);
  std::vector<uint8_t> coded(n);
  std::vector<float> llr(FRAMES * n);
  constexpr float SIGMA = 0.8f; // Eb/N0 about 3.7 dB: error-free without the known bits
  for (const float known_mag : {1.0e8f, 3.0e38f, std::numeric_limits<float>::infinity()})
  {
    for (std::size_t f = 0; f < FRAMES; ++f)
    {
      for (std::size_t i = 0; i < K; ++i)
      {
        info[f * K + i] = static_cast<uint8_t>(rng.next_u64() >> 63);
      }
      REQUIRE(enc.encode(std::span<const uint8_t>(info).subspan(f * K, K), coded));
      for (std::size_t i = 0; i < n; ++i)
      {
        const float s = coded[i] != 0U ? -1.0f : 1.0f;
        const bool known = i < 3 * K && i % 21 == 0; // every 7th systematic bit
        const float y = s + SIGMA * 1.41421356f * rng.complex_normal_unit<float>().real();
        llr[f * n + i] = known ? s * known_mag : 2.0f * y / (SIGMA * SIGMA);
      }
    }

    std::vector<uint8_t> out(FRAMES * K);
    std::vector<uint8_t> one(K);
    for (const auto metric : {log_map_e::max_log, log_map_e::exact})
    {
      REQUIRE(dec.decode_batch(llr, out, FRAMES, 6, metric));
      CHECK(out == info);
      for (std::size_t f = 0; f < FRAMES; ++f)
      {
        REQUIRE(dec.decode(std::span<const float>(llr).subspan(f * n, n), one, 6, metric));
        CHECK(std::equal(one.begin(), one.end(), info.begin() + static_cast<std::ptrdiff_t>(f * K)));
      }
    }
  }
}

TEST_CASE("Soft decoders read a NaN LLR as an erasure", "[fec][turbo][ldpc][polar]")
{
  // NaN means no information about the bit, as 0 does. Each decoder must give
  // exactly what it gives with 0 at the same positions. Before, one NaN in 500
  // failed every float turbo frame, and LDPC and polar lost the frames
  // holding one.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  prng_t rng(404);
  // Noise-free +-4, with every 20th position replaced by `hole`.
  const auto llr_of = [](uint8_t bit, std::size_t i, float hole) { return i % 20 == 3 ? hole : (bit != 0U ? -4.0f : 4.0f); };

  SECTION("turbo, all four decoders")
  {
    constexpr std::size_t K = 512;
    constexpr std::size_t FRAMES = 16;
    turbo_encoder_t enc;
    REQUIRE(enc.configure_lte(K));
    turbo_decoder_t dec;
    REQUIRE(dec.configure_lte(K, batch_e::enabled));
    const std::size_t n = enc.coded_size();
    std::vector<uint8_t> info(FRAMES * K);
    std::vector<uint8_t> coded(n);
    std::vector<float> with_nan(FRAMES * n);
    std::vector<float> with_zero(FRAMES * n);
    for (auto& b : info)
    {
      b = static_cast<uint8_t>(rng.next_u64() >> 63);
    }
    for (std::size_t f = 0; f < FRAMES; ++f)
    {
      REQUIRE(enc.encode(std::span<const uint8_t>(info).subspan(f * K, K), coded));
      for (std::size_t i = 0; i < n; ++i)
      {
        with_nan[f * n + i] = llr_of(coded[i], i, nan);
        with_zero[f * n + i] = llr_of(coded[i], i, 0.0f);
      }
    }
    const auto run = [&](const std::vector<float>& llr, int which)
    {
      std::vector<uint8_t> out(FRAMES * K);
      const std::span<const float> all(llr);
      for (std::size_t f = 0; f < FRAMES; ++f)
      {
        const auto in = all.subspan(f * n, n);
        const auto o = std::span<uint8_t>(out).subspan(f * K, K);
        if (which == 0) REQUIRE(dec.decode(in, o, 6));
        if (which == 1) REQUIRE(dec.decode(in, o, 6, log_map_e::exact));
        if (which == 2) REQUIRE(dec.decode_windowed(in, o, 6));
      }
      if (which == 3) REQUIRE(dec.decode_batch(all, out, FRAMES, 6));
      if (which == 4) REQUIRE(dec.decode_batch_i16(all, out, FRAMES, 6));
      return out;
    };
    for (int which = 0; which < 5; ++which)
    {
      INFO("decoder " << which);
      const auto out = run(with_nan, which);
      CHECK(out == run(with_zero, which));
      CHECK(out == info);
    }
  }

  SECTION("LDPC, single and batch")
  {
    constexpr std::size_t FRAMES = 16;
    qc_ldpc_code_t code(wlan_ldpc_rate_e::r1_2);
    ldpc_decoder_t dec;
    REQUIRE(dec.configure(code, batch_e::enabled));
    const std::size_t k = code.info_size();
    const std::size_t n = code.codeword_size();
    std::vector<uint8_t> info(k);
    std::vector<uint8_t> cw(FRAMES * n);
    std::vector<float> with_nan(FRAMES * n);
    std::vector<float> with_zero(FRAMES * n);
    for (std::size_t f = 0; f < FRAMES; ++f)
    {
      for (auto& b : info)
      {
        b = static_cast<uint8_t>(rng.next_u64() >> 63);
      }
      REQUIRE(code.encode(info, std::span<uint8_t>(cw).subspan(f * n, n)));
      for (std::size_t i = 0; i < n; ++i)
      {
        with_nan[f * n + i] = llr_of(cw[f * n + i], i, nan);
        with_zero[f * n + i] = llr_of(cw[f * n + i], i, 0.0f);
      }
    }
    std::vector<uint8_t> a(FRAMES * n);
    std::vector<uint8_t> b(FRAMES * n);
    for (std::size_t f = 0; f < FRAMES; ++f)
    {
      REQUIRE(dec.decode(code, std::span<const float>(with_nan).subspan(f * n, n), std::span<uint8_t>(a).subspan(f * n, n)));
      REQUIRE(dec.decode(code, std::span<const float>(with_zero).subspan(f * n, n), std::span<uint8_t>(b).subspan(f * n, n)));
    }
    CHECK(a == b);
    CHECK(a == cw);
    REQUIRE(dec.decode_batch(code, with_nan, a, FRAMES));
    REQUIRE(dec.decode_batch(code, with_zero, b, FRAMES));
    CHECK(a == b);
    CHECK(a == cw);
  }

  SECTION("polar, SC, list and batch")
  {
    constexpr std::size_t N = 256;
    constexpr std::size_t K = 128;
    constexpr std::size_t FRAMES = 16;
    polar_code_t code(N, K, polar_crc_e::crc11, 2.5);
    polar_decoder_t dec(code, 8);
    REQUIRE(code.valid());
    std::vector<uint8_t> info(FRAMES * K);
    std::vector<uint8_t> cw(N);
    std::vector<float> with_nan(FRAMES * N);
    std::vector<float> with_zero(FRAMES * N);
    for (auto& b : info)
    {
      b = static_cast<uint8_t>(rng.next_u64() >> 63);
    }
    for (std::size_t f = 0; f < FRAMES; ++f)
    {
      REQUIRE(code.encode(std::span<const uint8_t>(info).subspan(f * K, K), cw));
      for (std::size_t i = 0; i < N; ++i)
      {
        with_nan[f * N + i] = llr_of(cw[i], i, nan);
        with_zero[f * N + i] = llr_of(cw[i], i, 0.0f);
      }
    }
    std::vector<uint8_t> a(FRAMES * K);
    std::vector<uint8_t> b(FRAMES * K);
    for (const std::size_t list : {std::size_t{1}, std::size_t{8}})
    {
      for (std::size_t f = 0; f < FRAMES; ++f)
      {
        REQUIRE(dec.decode(code, std::span<const float>(with_nan).subspan(f * N, N), std::span<uint8_t>(a).subspan(f * K, K), list));
        REQUIRE(dec.decode(code, std::span<const float>(with_zero).subspan(f * N, N), std::span<uint8_t>(b).subspan(f * K, K), list));
      }
      CHECK(a == b);
      CHECK(a == info);
    }
    REQUIRE(dec.decode_batch(code, with_nan, a, FRAMES));
    REQUIRE(dec.decode_batch(code, with_zero, b, FRAMES));
    CHECK(a == b);
    CHECK(a == info);
  }
}

TEST_CASE("LTE turbo codec round-trips block sizes that only the full QPP table reaches", "[fec][turbo][qpp]")
{
  // Before the table covered all 188 sizes, `turbo_encoder_t(K)` failed to
  // configure for every K outside a 24-entry subset, which excluded most real
  // LTE code block sizes. These are drawn from across the four step regions,
  // and include the two rows whose f2 is an unusually large fraction of K
  // (1504 -> f2 = 846, 1696 -> f2 = 954), since those are the rows a
  // transcription error would most plausibly have mangled.
  constexpr std::array<std::size_t, 8> SIZES = {136, 504, 1056, 1408, 1504, 1696, 2368, 5248};

  prng_t rng(51213);
  for (const std::size_t k : SIZES)
  {
    INFO("K=" << k);
    turbo_encoder_t enc(k);
    turbo_decoder_t dec(k);
    REQUIRE(enc.valid());
    REQUIRE(dec.valid());

    const std::size_t coded_len = enc.coded_size();
    REQUIRE(coded_len == 3 * k + 12);

    aligned_buffer_t<uint8_t> tx(k);
    aligned_buffer_t<uint8_t> coded(coded_len);
    aligned_buffer_t<float> llrs(coded_len);
    aligned_buffer_t<uint8_t> rx(k);
    for (std::size_t i = 0; i < k; ++i)
    {
      tx[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
    }

    REQUIRE(enc.encode(tx.span(), coded.span()).value() == coded_len);

    // Clean channel: this is about the interleaver being a usable permutation at
    // these sizes, not about noise performance.
    for (std::size_t i = 0; i < coded_len; ++i)
    {
      llrs[i] = coded[i] != 0U ? -4.0f : 4.0f;
    }

    test::alloc_guard_t guard;
    const auto st = dec.decode(llrs.span(), rx.span(), 4, sig::log_map_e::max_log);
    REQUIRE(guard.allocations() == 0U);
    REQUIRE(st.has_value());
    CHECK(count_bit_errors(tx.span(), rx.span()) == 0U);
  }
}

TEST_CASE("3GPP LTE QPP BCJR Turbo codec achieves near-capacity waterfall recovery with zero heap allocations", "[fec][turbo]")
{
  constexpr std::size_t K = 512;
  turbo_encoder_t enc(K);
  turbo_decoder_t dec(K);
  REQUIRE(enc.valid());
  REQUIRE(dec.valid());

  const std::size_t coded_len = enc.coded_size(); // 3 * 512 + 12 = 1548 (even!)
  psk_modem_t<float, 4> qpsk;
  prng_t rng(36212);

  aligned_buffer_t<uint8_t> tx_bits(K);
  aligned_buffer_t<uint8_t> coded_bits(coded_len);
  aligned_buffer_t<std::complex<float>> syms(coded_len / 2);
  aligned_buffer_t<float> llrs(coded_len);
  aligned_buffer_t<uint8_t> rx_maxlog(K);
  aligned_buffer_t<uint8_t> rx_logmap(K);
  aligned_buffer_t<uint8_t> raw_hard(coded_len);

  // Test at Eb/N0 = 2.0 dB (rate ~1/3 => Es/N0 on QPSK = 2.0 + 10*log10(2/3) = 0.24 dB, high raw channel BER ~7.5%!).
  const double rate = static_cast<double>(K) / static_cast<double>(coded_len);
  const auto n0 = static_cast<float>(eb_n0_to_noise_variance(2.0, 2.0 * rate));
  channel_sim_t<float> chan(8888);
  chan.set_noise_variance(n0);

  std::size_t raw_sys_errors = 0;
  for (int blk = 0; blk < 6; ++blk)
  {
    for (std::size_t i = 0; i < K; ++i)
    {
      tx_bits[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
    }

    test::alloc_guard_t guard;
    REQUIRE(enc.encode(tx_bits.span(), coded_bits.span()).value() == coded_len);
    (void)qpsk.modulate_bits(coded_bits.span(), syms.span());
    (void)chan.apply(syms.span(), syms.span());
    (void)qpsk.demodulate_llr(syms.span(), n0, llrs.span());

    const auto st_max = dec.decode(llrs.span(), rx_maxlog.span(), /*max_iterations=*/8, sig::log_map_e::max_log);
    const auto st_exact = dec.decode(llrs.span(), rx_logmap.span(), /*max_iterations=*/8, sig::log_map_e::exact);
    REQUIRE(guard.allocations() == 0U);

    REQUIRE(st_max.has_value());
    REQUIRE(st_exact.has_value());
    REQUIRE(count_bit_errors(tx_bits.span(), rx_maxlog.span()) == 0U);
    REQUIRE(count_bit_errors(tx_bits.span(), rx_logmap.span()) == 0U);

    (void)hard_decide(llrs.span(), raw_hard.span());
    for (std::size_t i = 0; i < K; ++i)
    {
      raw_sys_errors += (raw_hard[3 * i] != tx_bits[i]) ? 1U : 0U;
    }
  }
  // Confirm the channel genuinely injected ~150+ uncoded systematic bit errors that BCJR corrected to 0!
  REQUIRE(raw_sys_errors > 100U);

  // Differential multi-ISA verification: scalar oracle == sse41 == avx2 for Max-Log & Log-MAP!
  aligned_buffer_t<float> ext_ref(K);
  aligned_buffer_t<float> app_ref(K);
  aligned_buffer_t<float> ext_isa(K);
  aligned_buffer_t<float> app_isa(K);
  aligned_buffer_t<float> alpha_buf((K + 1) * 8);
  aligned_buffer_t<float> sys_v(K), apr_v(K), par_v(K);
  std::array<float, 6> tail_v{};
  for (std::size_t i = 0; i < K; ++i)
  {
    sys_v[i] = llrs[3 * i];
    apr_v[i] = 0.25f * llrs[3 * i + 2];
    par_v[i] = llrs[3 * i + 1];
  }
  for (std::size_t t = 0; t < 6; ++t)
  {
    tail_v[t] = llrs[3 * K + t];
  }

  for (const bool exact : {false, true})
  {
    (void)simd::select_arch(simd::arch_e::scalar);
    simd::turbo_lte_siso_f32(
        sys_v.data(), apr_v.data(), par_v.data(), tail_v.data(), K, 0.75f, exact,
        alpha_buf.data(), ext_ref.data(), app_ref.data());

    for (const auto arch : simd::supported_archs())
    {
      (void)simd::select_arch(arch);
      simd::turbo_lte_siso_f32(
          sys_v.data(), apr_v.data(), par_v.data(), tail_v.data(), K, 0.75f, exact,
          alpha_buf.data(), ext_isa.data(), app_isa.data());
      const float tol = exact ? 1e-3f : 1e-4f;
      for (std::size_t i = 0; i < K; ++i)
      {
        REQUIRE(std::abs(ext_isa[i] - ext_ref[i]) < tol);
        REQUIRE(std::abs(app_isa[i] - app_ref[i]) < tol);
      }
    }
  }
  (void)simd::reset_arch();
}

TEST_CASE("IEEE 802.11 QC-LDPC encoder and Horizontal Layered Min-Sum decoder satisfy syndromes and correct AWGN errors", "[fec][ldpc]")
{
  prng_t rng(80211);
  psk_modem_t<float, 4> qpsk;

  SECTION("All 4 IEEE 802.11n/ac/ax N=648 rates + general Gauss-Jordan custom QC-LDPC produce valid codewords")
  {
    for (const auto rate : {wlan_ldpc_rate_e::r1_2, wlan_ldpc_rate_e::r2_3, wlan_ldpc_rate_e::r3_4, wlan_ldpc_rate_e::r5_6})
    {
      qc_ldpc_code_t code(rate);
      REQUIRE(code.valid());

      aligned_buffer_t<uint8_t> info(code.info_size());
      aligned_buffer_t<uint8_t> cw(code.codeword_size());
      for (std::size_t i = 0; i < info.size(); ++i)
      {
        info[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
      }

      test::alloc_guard_t guard;
      REQUIRE(code.encode(info.span(), cw.span()).value() == 648U);
      REQUIRE(code.check_syndrome(cw.span()));
      REQUIRE(guard.allocations() == 0U);
    }

    // Also test a non-dual-diagonal custom 3x6 QC-LDPC (Z = 8 -> N = 48, K = 24) to verify general GF(2) generator!
    static constexpr std::array<int16_t, 3 * 6> CUSTOM_B = {{
        0, 2, -1, 0, -1, -1,
        1, -1, 3, -1, 0, -1,
        -1, 4, 1, -1, -1, 0,
    }};
    qc_ldpc_code_t custom(3, 6, 8, CUSTOM_B);
    REQUIRE(custom.valid());
    aligned_buffer_t<uint8_t> c_info(24);
    aligned_buffer_t<uint8_t> c_cw(48);
    for (std::size_t i = 0; i < 24; ++i)
    {
      c_info[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
    }
    REQUIRE(custom.encode(c_info.span(), c_cw.span()).value() == 48U);
    REQUIRE(custom.check_syndrome(c_cw.span()));
  }

  SECTION("Layered Normalized Min-Sum decodes IEEE 802.11 N=648 R=1/2 at Eb/N0 = 3.0 dB with zero allocations")
  {
    qc_ldpc_code_t code(wlan_ldpc_rate_e::r1_2);
    ldpc_decoder_t dec(code);
    REQUIRE(dec.valid());

    const std::size_t k = code.info_size();     // 324
    const std::size_t n = code.codeword_size(); // 648
    aligned_buffer_t<uint8_t> tx_info(k);
    aligned_buffer_t<uint8_t> cw(n);
    aligned_buffer_t<std::complex<float>> syms(n / 2);
    aligned_buffer_t<float> llrs(n);
    aligned_buffer_t<uint8_t> rx_cw(n);

    const auto n0 = static_cast<float>(eb_n0_to_noise_variance(3.0, /*bits_per_sym*rate=*/1.0));
    channel_sim_t<float> chan(648);
    chan.set_noise_variance(n0);

    std::size_t uncoded_errs = 0;
    for (int blk = 0; blk < 10; ++blk)
    {
      for (std::size_t i = 0; i < k; ++i)
      {
        tx_info[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
      }

      test::alloc_guard_t guard;
      REQUIRE(code.encode(tx_info.span(), cw.span()).value() == n);
      (void)qpsk.modulate_bits(cw.span(), syms.span());
      (void)chan.apply(syms.span(), syms.span());
      (void)qpsk.demodulate_llr(syms.span(), n0, llrs.span());

      for (std::size_t i = 0; i < n; ++i)
      {
        uncoded_errs += ((llrs[i] < 0.0f ? 1U : 0U) != cw[i]) ? 1U : 0U;
      }

      const auto st = dec.decode(code, llrs.span(), rx_cw.span(), /*max_iterations=*/15, /*norm=*/0.75f);
      REQUIRE(guard.allocations() == 0U);
      REQUIRE(st.has_value());
      REQUIRE(st->syndrome_valid);
      REQUIRE(st->iterations_used <= 12U);
      REQUIRE(count_bit_errors(tx_info.span(), rx_cw.span().first(k)) == 0U);

      // Verify exact multi-ISA agreement on block 0:
      if (blk == 0)
      {
        aligned_buffer_t<uint8_t> ref_cw(n);
        (void)simd::select_arch(simd::arch_e::scalar);
        const auto st_ref = dec.decode(code, llrs.span(), ref_cw.span(), 15, 0.75f);
        REQUIRE(st_ref.has_value());
        for (const auto arch : simd::supported_archs())
        {
          aligned_buffer_t<uint8_t> isa_cw(n);
          (void)simd::select_arch(arch);
          const auto st_isa = dec.decode(code, llrs.span(), isa_cw.span(), 15, 0.75f);
          REQUIRE(st_isa.has_value());
          REQUIRE(st_isa->iterations_used == st_ref->iterations_used);
          REQUIRE(count_bit_errors(ref_cw.span(), isa_cw.span()) == 0U);
        }
        (void)simd::reset_arch();
      }
    }
    REQUIRE(uncoded_errs > 150U);
  }
}

TEST_CASE("CRC-Aided Successive Cancellation List (CA-SCL) Polar codec outperforms SC and runs with zero allocations", "[fec][polar]")
{
  constexpr std::size_t N = 256;
  constexpr std::size_t K = 128;
  polar_code_t code(N, K, polar_crc_e::crc11, /*design_snr_db=*/2.5);
  polar_decoder_t dec(code, /*max_list_size=*/8);
  REQUIRE(code.valid());
  REQUIRE(dec.valid());

  psk_modem_t<float, 4> qpsk;
  prng_t rng(38212);

  aligned_buffer_t<uint8_t> tx_info(K);
  aligned_buffer_t<uint8_t> cw(N);
  aligned_buffer_t<std::complex<float>> syms(N / 2);
  aligned_buffer_t<float> llrs(N);
  aligned_buffer_t<uint8_t> rx_sc(K);
  aligned_buffer_t<uint8_t> rx_scl8(K);

  // Test across 30 blocks at Eb/N0 = 3.0 dB: CA-SCL(L=8) must recover every block cleanly and beat SC(L=1)!
  const auto n0 = static_cast<float>(eb_n0_to_noise_variance(3.0, /*bits_per_sym*rate=*/1.0));
  channel_sim_t<float> chan(256128);
  chan.set_noise_variance(n0);

  std::size_t sc_bit_errors = 0;
  std::size_t scl8_bit_errors = 0;

  for (int blk = 0; blk < 30; ++blk)
  {
    for (std::size_t i = 0; i < K; ++i)
    {
      tx_info[i] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
    }

    test::alloc_guard_t guard;
    REQUIRE(code.encode(tx_info.span(), cw.span()).value() == N);
    (void)qpsk.modulate_bits(cw.span(), syms.span());
    (void)chan.apply(syms.span(), syms.span());
    (void)qpsk.demodulate_llr(syms.span(), n0, llrs.span());

    const auto st_sc = dec.decode(code, llrs.span(), rx_sc.span(), /*list_size=*/1);
    const auto st_scl = dec.decode(code, llrs.span(), rx_scl8.span(), /*list_size=*/8);
    REQUIRE(guard.allocations() == 0U);

    REQUIRE(st_sc.has_value());
    REQUIRE(st_scl.has_value());

    sc_bit_errors += count_bit_errors(tx_info.span(), rx_sc.span());
    scl8_bit_errors += count_bit_errors(tx_info.span(), rx_scl8.span());
  }

  REQUIRE(scl8_bit_errors == 0U);
  REQUIRE(scl8_bit_errors <= sc_bit_errors);
}

TEST_CASE("Inter-frame batch decoders reproduce per-frame output bit for bit on every ISA with zero allocations", "[fec][batch]")
{
  // `decode_batch` interleaves independent codewords so that a vector lane is a
  // frame rather than an element of one frame. That is purely a data-layout
  // change, so each batch path must agree with its single-frame counterpart on
  // every bit, on every ISA, and still allocate nothing.
  constexpr std::size_t FRAMES = 19;  // deliberately not a multiple of 8

  SECTION("polar SC")
  {
    constexpr std::size_t N = 256;
    constexpr std::size_t K = 128;
    polar_code_t code(N, K, polar_crc_e::crc11, /*design_snr_db=*/2.5);
    polar_decoder_t dec(code, /*max_list_size=*/8);
    REQUIRE(code.valid());
    REQUIRE(dec.valid());

    prng_t rng(90125);
    std::size_t uncoded_errs = 0;
    aligned_buffer_t<uint8_t> info(FRAMES * K);
    aligned_buffer_t<uint8_t> cw(N);
    aligned_buffer_t<float> llrs(FRAMES * N);
    for (std::size_t f = 0; f < FRAMES; ++f)
    {
      for (std::size_t i = 0; i < K; ++i)
      {
        info[f * K + i] = static_cast<uint8_t>(rng.next_u64() & 1U);
      }
      REQUIRE(code.encode(info.span().subspan(f * K, K), cw.span()).has_value());
      for (std::size_t j = 0; j < N; ++j)
      {
        const float x = cw[j] != 0U ? -1.0f : 1.0f;
        llrs[f * N + j] = 2.0f * (x + 1.05f * rng.complex_normal_unit<float>().real());
        uncoded_errs += ((llrs[f * N + j] < 0.0f ? 1U : 0U) != cw[j]) ? 1U : 0U;
      }
    }

    // Guards against the comparison going vacuous: the channel must be noisy
    // enough that the decoders have real work to do.
    REQUIRE(uncoded_errs > 100U);

    aligned_buffer_t<uint8_t> ref(FRAMES * K);
    aligned_buffer_t<uint8_t> bat(FRAMES * K);
    for (const auto arch : simd::supported_archs())
    {
      (void)simd::select_arch(arch);
      for (std::size_t f = 0; f < FRAMES; ++f)
      {
        const auto st = dec.decode(code, llrs.span().subspan(f * N, N), ref.span().subspan(f * K, K), /*list_size=*/1);
        REQUIRE(st.has_value());
      }

      test::alloc_guard_t guard;
      const auto got = dec.decode_batch(code, llrs.span(), bat.span(), FRAMES);
      REQUIRE(guard.allocations() == 0U);
      REQUIRE(got.has_value());
      for (std::size_t i = 0; i < FRAMES * K; ++i)
      {
        REQUIRE(bat[i] == ref[i]);
      }
    }
    (void)simd::reset_arch();
  }

  SECTION("QC-LDPC layered min-sum")
  {
    qc_ldpc_code_t code;
    REQUIRE(code.configure_ieee80211_n648(wlan_ldpc_rate_e::r1_2).has_value());
    ldpc_decoder_t dec;
    REQUIRE(dec.configure(code, sig::batch_e::enabled).has_value());
    const std::size_t n = code.codeword_size();
    const std::size_t k = code.info_size();

    prng_t rng(4711);
    std::size_t uncoded_errs = 0;
    aligned_buffer_t<uint8_t> info(FRAMES * k);
    aligned_buffer_t<uint8_t> cw(n);
    aligned_buffer_t<float> llrs(FRAMES * n);
    for (std::size_t f = 0; f < FRAMES; ++f)
    {
      for (std::size_t i = 0; i < k; ++i)
      {
        info[f * k + i] = static_cast<uint8_t>(rng.next_u64() & 1U);
      }
      REQUIRE(code.encode(info.span().subspan(f * k, k), cw.span()).has_value());
      for (std::size_t j = 0; j < n; ++j)
      {
        const float x = cw[j] != 0U ? -1.0f : 1.0f;
        llrs[f * n + j] = 2.0f * (x + 0.98f * rng.complex_normal_unit<float>().real());
        uncoded_errs += ((llrs[f * n + j] < 0.0f ? 1U : 0U) != cw[j]) ? 1U : 0U;
      }
    }
    REQUIRE(uncoded_errs > 100U);

    aligned_buffer_t<uint8_t> ref(FRAMES * k);
    aligned_buffer_t<uint8_t> bat(FRAMES * k);
    for (const auto arch : simd::supported_archs())
    {
      (void)simd::select_arch(arch);
      for (std::size_t f = 0; f < FRAMES; ++f)
      {
        const auto st = dec.decode(code, llrs.span().subspan(f * n, n), ref.span().subspan(f * k, k), 15, 0.75f);
        REQUIRE(st.has_value());
      }

      test::alloc_guard_t guard;
      const auto got = dec.decode_batch(code, llrs.span(), bat.span(), FRAMES, 15, 0.75f);
      REQUIRE(guard.allocations() == 0U);
      REQUIRE(got.has_value());
      for (std::size_t i = 0; i < FRAMES * k; ++i)
      {
        REQUIRE(bat[i] == ref[i]);
      }
    }
    (void)simd::reset_arch();
  }

  SECTION("LTE turbo BCJR")
  {
    turbo_encoder_t enc;
    REQUIRE(enc.configure_lte(512).has_value());
    turbo_decoder_t dec;
    REQUIRE(dec.configure_lte(512, sig::batch_e::enabled).has_value());
    const std::size_t k = dec.block_size();
    const std::size_t n = dec.coded_size();

    prng_t rng(10203);
    std::size_t uncoded_errs = 0;
    aligned_buffer_t<uint8_t> info(FRAMES * k);
    aligned_buffer_t<uint8_t> coded(n);
    aligned_buffer_t<float> llrs(FRAMES * n);
    for (std::size_t f = 0; f < FRAMES; ++f)
    {
      for (std::size_t i = 0; i < k; ++i)
      {
        info[f * k + i] = static_cast<uint8_t>(rng.next_u64() & 1U);
      }
      REQUIRE(enc.encode(info.span().subspan(f * k, k), coded.span()).has_value());
      for (std::size_t j = 0; j < n; ++j)
      {
        const float x = coded[j] != 0U ? -1.0f : 1.0f;
        llrs[f * n + j] = 2.0f * (x + 1.25f * rng.complex_normal_unit<float>().real());
        uncoded_errs += ((llrs[f * n + j] < 0.0f ? 1U : 0U) != coded[j]) ? 1U : 0U;
      }
    }
    REQUIRE(uncoded_errs > 100U);

    aligned_buffer_t<uint8_t> ref(FRAMES * k);
    aligned_buffer_t<uint8_t> bat(FRAMES * k);
    for (const auto arch : simd::supported_archs())
    {
      (void)simd::select_arch(arch);
      for (std::size_t f = 0; f < FRAMES; ++f)
      {
        const auto st = dec.decode(llrs.span().subspan(f * n, n), ref.span().subspan(f * k, k), /*max_iterations=*/6);
        REQUIRE(st.has_value());
      }

      test::alloc_guard_t guard;
      const auto got = dec.decode_batch(llrs.span(), bat.span(), FRAMES, /*max_iterations=*/6);
      REQUIRE(guard.allocations() == 0U);
      REQUIRE(got.has_value());
      for (std::size_t i = 0; i < FRAMES * k; ++i)
      {
        REQUIRE(bat[i] == ref[i]);
      }
    }
    (void)simd::reset_arch();
  }
}

TEST_CASE("LTE rate matching follows 36.212 5.1.4.1 and dematching inverts it", "[fec][turbo][ratematch]")
{
  // The circular buffer is built from the spec's clause text, cross-checked
  // against a published MATLAB implementation of the same clause. What this
  // test can still catch on its own is a structural misreading: a permutation
  // that drops or duplicates a bit, a starting point off the column grid, or a
  // dematcher that does not land where the matcher read.
  SECTION("buffer geometry matches the clause for every standard block size")
  {
    for (std::size_t k = 40; k <= 6144; k += 8)
    {
      if (!lookup_lte_qpp(k))
      {
        continue;
      }
      lte_rate_matcher_t rm;
      REQUIRE(rm.configure(k).has_value());

      const std::size_t d = k + 4;
      // Step (2): R is the smallest row count that fits D in 32 columns.
      REQUIRE(rm.rows() * 32U >= d);
      REQUIRE((rm.rows() - 1U) * 32U < d);
      REQUIRE(rm.interleaved_size() == rm.rows() * 32U);
      REQUIRE(rm.buffer_size() == 3U * rm.interleaved_size());
      REQUIRE(rm.coded_size() == 3U * k + 12U);
      REQUIRE(rm.payload_size() == 3U * d);

      // Every real codeword bit appears exactly once in the buffer, and the
      // dummy count is exactly 3 * N_D. This is the property a transposed index
      // or an off-by-one in the stream-2 rotation breaks.
      std::vector<int> seen(rm.coded_size(), 0);
      std::size_t dummies = 0;
      for (const int32_t pos : rm.map())
      {
        if (pos < 0)
        {
          ++dummies;
          continue;
        }
        REQUIRE(static_cast<std::size_t>(pos) < rm.coded_size());
        ++seen[static_cast<std::size_t>(pos)];
      }
      REQUIRE(dummies == 3U * (rm.interleaved_size() - d));
      for (const int count : seen)
      {
        REQUIRE(count == 1);
      }
    }
  }

  SECTION("starting points sit on the column grid and are pinned by hand")
  {
    // k_0 = R * (2 * ceil(N_cb / (8R)) * rv + 2). At K = 40: D = 44, R = 2,
    // K_Pi = 64, K_w = 192, so ceil(192 / 16) = 12 and k_0 is 4, 52, 100, 148.
    lte_rate_matcher_t rm40;
    REQUIRE(rm40.configure(40).has_value());
    REQUIRE(rm40.rows() == 2U);
    REQUIRE(rm40.interleaved_size() == 64U);
    REQUIRE(rm40.buffer_size() == 192U);
    REQUIRE(rm40.starting_point(0) == 4U);
    REQUIRE(rm40.starting_point(1) == 52U);
    REQUIRE(rm40.starting_point(2) == 100U);
    REQUIRE(rm40.starting_point(3) == 148U);

    // At K = 6144: D = 6148, R = 193, K_Pi = 6176, K_w = 18528. Here
    // 8R = 1544 divides K_w exactly, 1544 * 12 = 18528, so the ceiling is 12
    // rather than 13 and k_0 = 193 * (24 rv + 2).
    lte_rate_matcher_t rm6144;
    REQUIRE(rm6144.configure(6144).has_value());
    REQUIRE(rm6144.rows() == 193U);
    REQUIRE(rm6144.buffer_size() == 18528U);
    REQUIRE(rm6144.starting_point(0) == 386U);
    REQUIRE(rm6144.starting_point(1) == 5018U);
    for (std::size_t rv = 0; rv < 4U; ++rv)
    {
      REQUIRE(rm6144.starting_point(rv) == 193U * (24U * rv + 2U));
      // Every starting point is a multiple of R, which is what makes a
      // retransmission begin on a column boundary.
      REQUIRE(rm6144.starting_point(rv) % rm6144.rows() == 0U);
    }
  }

  SECTION("reading the whole payload from rv 0 is a permutation of the codeword")
  {
    constexpr std::size_t K = 512;
    lte_rate_matcher_t rm;
    REQUIRE(rm.configure(K).has_value());

    // A codeword of distinct values, so the output reveals the mapping.
    aligned_buffer_t<uint8_t> coded(rm.coded_size());
    prng_t rng(0x5A7Eu);
    for (std::size_t i = 0; i < coded.size(); ++i)
    {
      coded[i] = static_cast<uint8_t>(rng.next_u64() & 1U);
    }

    aligned_buffer_t<uint8_t> e(rm.payload_size());
    REQUIRE(rm.match(coded.span(), e.span(), 0).has_value());

    // Dematching ±1 soft values must put every bit back where it came from, so
    // the recovered sign pattern reproduces the codeword exactly with no
    // position left at zero.
    aligned_buffer_t<float> soft(e.size());
    for (std::size_t i = 0; i < e.size(); ++i)
    {
      soft[i] = e[i] != 0U ? -1.0f : 1.0f;
    }
    aligned_buffer_t<float> llrs(rm.coded_size());
    REQUIRE(rm.dematch(soft.span(), llrs.span(), 0).has_value());
    for (std::size_t i = 0; i < rm.coded_size(); ++i)
    {
      REQUIRE(llrs[i] != 0.0f);
      REQUIRE((llrs[i] < 0.0f ? 1U : 0U) == coded[i]);
    }
  }

  SECTION("puncturing and repetition both round-trip, at every redundancy version")
  {
    constexpr std::size_t K = 512;
    lte_rate_matcher_t rm;
    REQUIRE(rm.configure(K).has_value());
    aligned_buffer_t<uint8_t> coded(rm.coded_size());
    prng_t rng(0xB17Eu);
    for (std::size_t i = 0; i < coded.size(); ++i)
    {
      coded[i] = static_cast<uint8_t>(rng.next_u64() & 1U);
    }

    // Below the payload size this punctures; above it, it wraps and repeats.
    for (const std::size_t e_len : {K, K + K / 2, rm.payload_size(), 2U * rm.payload_size()})
    {
      for (std::size_t rv = 0; rv < 4U; ++rv)
      {
        aligned_buffer_t<uint8_t> e(e_len);
        REQUIRE(rm.match(coded.span(), e.span(), rv).has_value());

        aligned_buffer_t<float> soft(e_len);
        for (std::size_t i = 0; i < e_len; ++i)
        {
          soft[i] = e[i] != 0U ? -1.0f : 1.0f;
        }
        aligned_buffer_t<float> llrs(rm.coded_size());
        REQUIRE(rm.dematch(soft.span(), llrs.span(), rv).has_value());

        // Wherever a bit was actually transmitted the sign must agree; a
        // punctured position stays at exactly zero, the neutral LLR.
        std::size_t delivered = 0;
        for (std::size_t i = 0; i < rm.coded_size(); ++i)
        {
          if (llrs[i] != 0.0f)
          {
            REQUIRE((llrs[i] < 0.0f ? 1U : 0U) == coded[i]);
            ++delivered;
          }
        }
        REQUIRE(delivered == std::min(e_len, rm.payload_size()));
      }
    }
  }

  SECTION("HARQ accumulation across redundancy versions fills the codeword")
  {
    // Four quarter-length transmissions at rv 0..3, soft-combined into one
    // buffer, should between them cover the codeword -- which is the point of
    // the rv offsets being spread around the circular buffer.
    constexpr std::size_t K = 512;
    lte_rate_matcher_t rm;
    REQUIRE(rm.configure(K).has_value());
    aligned_buffer_t<uint8_t> coded(rm.coded_size());
    prng_t rng(0x4A7Du);
    for (std::size_t i = 0; i < coded.size(); ++i)
    {
      coded[i] = static_cast<uint8_t>(rng.next_u64() & 1U);
    }

    const std::size_t chunk = rm.payload_size() / 4U;
    aligned_buffer_t<float> llrs(rm.coded_size());
    std::fill_n(llrs.data(), llrs.size(), 0.0f);
    for (std::size_t rv = 0; rv < 4U; ++rv)
    {
      aligned_buffer_t<uint8_t> e(chunk);
      REQUIRE(rm.match(coded.span(), e.span(), rv).has_value());
      aligned_buffer_t<float> soft(chunk);
      for (std::size_t i = 0; i < chunk; ++i)
      {
        soft[i] = e[i] != 0U ? -1.0f : 1.0f;
      }
      REQUIRE(rm.dematch(soft.span(), llrs.span(), rv, 0, sig::combine_e::accumulate).has_value());
    }

    std::size_t covered = 0;
    for (std::size_t i = 0; i < rm.coded_size(); ++i)
    {
      if (llrs[i] != 0.0f)
      {
        REQUIRE((llrs[i] < 0.0f ? 1U : 0U) == coded[i]);
        ++covered;
      }
    }
    // The four windows overlap, so coverage is high rather than complete.
    REQUIRE(covered > (rm.coded_size() * 7U) / 10U);
  }

  SECTION("rv 0 carries the systematic bits and rv 2 carries parity")
  {
    // This is the strongest interop check available without a foreign vector.
    // The clause puts v^(0) -- the systematic stream -- at the head of the
    // circular buffer and sets k_0 for rv 0 to 2R, just past the dummy bits, so
    // a short first transmission is almost entirely systematic and self
    // decodable. rv 2 starts past the systematic region and carries parity
    // only, so it is not decodable alone; it is meant to be combined with an
    // earlier transmission. A wrong bit-collection order or a wrong k_0 would
    // not reproduce that split.
    constexpr std::size_t K = 512;
    lte_rate_matcher_t rm;
    REQUIRE(rm.configure(K).has_value());
    REQUIRE(rm.rows() == 17U);
    REQUIRE(rm.starting_point(0) == 2U * rm.rows());

    const std::size_t e_len = 568;  // a little over one bit per information bit
    const auto delivered = [&](std::size_t rv)
    {
      aligned_buffer_t<float> soft(e_len);
      std::fill_n(soft.data(), e_len, 1.0f);
      aligned_buffer_t<float> llrs(rm.coded_size());
      REQUIRE(rm.dematch(soft.span(), llrs.span(), rv).has_value());
      std::size_t sys = 0;
      std::size_t par = 0;
      for (std::size_t i = 0; i < K; ++i)
      {
        sys += llrs[3 * i + 0] != 0.0f ? 1U : 0U;
        par += llrs[3 * i + 1] != 0.0f ? 1U : 0U;
        par += llrs[3 * i + 2] != 0.0f ? 1U : 0U;
      }
      return std::pair<std::size_t, std::size_t>{sys, par};
    };

    const auto [sys0, par0] = delivered(0);
    REQUIRE(sys0 == 480U);
    REQUIRE(par0 == 84U);

    const auto [sys2, par2] = delivered(2);
    REQUIRE(sys2 == 0U);
    REQUIRE(par2 == 564U);

    // At the full payload length every version wraps the whole buffer, so all
    // four deliver the complete codeword.
    for (std::size_t rv = 0; rv < 4U; ++rv)
    {
      aligned_buffer_t<float> soft(rm.payload_size());
      std::fill_n(soft.data(), soft.size(), 1.0f);
      aligned_buffer_t<float> llrs(rm.coded_size());
      REQUIRE(rm.dematch(soft.span(), llrs.span(), rv).has_value());
      for (std::size_t i = 0; i < rm.coded_size(); ++i)
      {
        REQUIRE(llrs[i] != 0.0f);
      }
    }
  }

  SECTION("a real link decodes through the matcher above the mother code rate")
  {
    // Rate matching exists to run the codec at a rate other than 1/3, so the
    // chain that matters is encode, match, modulate, channel, demodulate,
    // dematch, decode -- at rv 0, the self-decodable version.
    constexpr std::size_t K = 512;
    turbo_encoder_t enc(K);
    turbo_decoder_t dec(K);
    lte_rate_matcher_t rm(K);
    psk_modem_t<float, 4> qpsk;

    struct point_t
    {
      std::size_t e_len;
      double ebn0;
      double max_bler;
    };
    // Each rate is measured near its own threshold; the bounds are loose enough
    // to be stable across seeds but tight enough that a broken matcher, which
    // would sit at a block error rate of 1, cannot pass.
    for (const auto& pt : {point_t{1536, 0.8, 0.20}, point_t{1024, 1.5, 0.20}, point_t{682, 2.5, 0.60}})
    {
      const double rate = static_cast<double>(K) / static_cast<double>(pt.e_len);
      const auto n0 = static_cast<float>(eb_n0_to_noise_variance(pt.ebn0, 2.0 * rate));
      prng_t rng(0x515Au);
      channel_sim_t<float> chan(0x7A1u);
      chan.set_noise_variance(n0);

      aligned_buffer_t<uint8_t> info(K);
      aligned_buffer_t<uint8_t> coded(enc.coded_size());
      aligned_buffer_t<uint8_t> e(pt.e_len);
      aligned_buffer_t<uint8_t> out(K);
      aligned_buffer_t<std::complex<float>> sym(pt.e_len / 2);
      aligned_buffer_t<float> soft(pt.e_len);
      aligned_buffer_t<float> llrs(enc.coded_size());

      constexpr std::size_t BLOCKS = 100;
      std::size_t block_errors = 0;
      for (std::size_t b = 0; b < BLOCKS; ++b)
      {
        for (std::size_t i = 0; i < K; ++i)
        {
          info[i] = static_cast<uint8_t>(rng.next_u64() & 1U);
        }
        REQUIRE(enc.encode(info.span(), coded.span()).has_value());
        REQUIRE(rm.match(coded.span(), e.span(), 0).has_value());
        REQUIRE(qpsk.modulate_bits(e.span(), sym.span()).has_value());
        REQUIRE(chan.apply(sym.span(), sym.span()) == sym.size());
        REQUIRE(qpsk.demodulate_llr(sym.span(), n0, soft.span()).has_value());
        REQUIRE(rm.dematch(soft.span(), llrs.span(), 0).has_value());
        REQUIRE(dec.decode(llrs.span(), out.span(), 8).has_value());

        std::size_t errs = 0;
        for (std::size_t i = 0; i < K; ++i)
        {
          errs += (info[i] != out[i]) ? 1U : 0U;
        }
        block_errors += errs != 0U ? 1U : 0U;
      }
      REQUIRE(static_cast<double>(block_errors) / BLOCKS <= pt.max_bler);
    }
  }

  SECTION("argument checking")
  {
    lte_rate_matcher_t rm;
    REQUIRE_FALSE(rm.configure(0).has_value());

    REQUIRE(rm.configure(64).has_value());
    aligned_buffer_t<uint8_t> coded(rm.coded_size());
    aligned_buffer_t<uint8_t> e(32);
    aligned_buffer_t<float> soft(32);
    aligned_buffer_t<float> llrs(rm.coded_size());

    REQUIRE_FALSE(rm.match(coded.span().first(rm.coded_size() - 1), e.span(), 0).has_value());
    REQUIRE_FALSE(rm.match(coded.span(), e.span(), 4).has_value());
    REQUIRE_FALSE(rm.dematch(soft.span(), llrs.span().first(rm.coded_size() - 1), 0).has_value());
    REQUIRE_FALSE(rm.dematch(soft.span(), llrs.span(), 4).has_value());

    lte_rate_matcher_t unset;
    REQUIRE_FALSE(unset.match(coded.span(), e.span(), 0).has_value());
  }
}

TEST_CASE("Windowed single-frame turbo decoding trades a known BLER cost for lane width", "[fec][turbo][window]")
{
  // The point of this path is latency: one frame, sixteen lanes. What it gives
  // up is exact window boundaries, so the test pins both halves -- that it
  // decodes correctly and identically everywhere once above the threshold, and
  // that the cost at the threshold is bounded rather than unexamined.
  constexpr std::size_t K = 1024;
  constexpr std::size_t N = 3 * K + 12;

  SECTION("availability follows the stated block-size contract")
  {
    turbo_decoder_t d1024;
    REQUIRE(d1024.configure_lte(K, sig::batch_e::enabled));
    REQUIRE(d1024.windowing_available());

    // 40 is a valid LTE size but gives windows of 2 symbols, far below the
    // memory depth of the code, so it is declined rather than decoded badly.
    turbo_decoder_t d40;
    REQUIRE(d40.configure_lte(40, sig::batch_e::enabled));
    REQUIRE_FALSE(d40.windowing_available());

    // Without the batch buffers there are no lanes to window into.
    turbo_decoder_t plain;
    REQUIRE(plain.configure_lte(K));
    REQUIRE_FALSE(plain.windowing_available());
    aligned_buffer_t<float> llr(N);
    aligned_buffer_t<uint8_t> out(K);
    REQUIRE_FALSE(plain.decode_windowed(llr.span(), out.span()));
  }

  turbo_encoder_t enc;
  REQUIRE(enc.configure_lte(K));
  turbo_decoder_t dec;
  REQUIRE(dec.configure_lte(K, sig::batch_e::enabled));

  // prng_t's complex rails each carry variance 1/2, so a unit-variance real
  // sample is one rail times sqrt(2).
  constexpr float SQRT2 = 1.41421356237f;
  prng_t rng(0x5A17u);
  aligned_buffer_t<uint8_t> info(K);
  for (std::size_t i = 0; i < K; ++i)
  {
    info[i] = static_cast<uint8_t>(static_cast<uint32_t>(rng.next_u64()) & 1U);
  }
  aligned_buffer_t<uint8_t> coded(N);
  REQUIRE(enc.encode(info.span(), coded.span()));

  SECTION("well above the threshold it is exact, allocation-free and identical across ISAs")
  {
    // 3 dB: every decoder in this library is error-free here, so any difference
    // between window layouts would be a bug rather than a boundary effect.
    const float amp = 3.0f;
    aligned_buffer_t<float> llr(N);
    for (std::size_t i = 0; i < N; ++i)
    {
      llr[i] = (coded[i] != 0 ? -amp : amp) + 0.25f * SQRT2 * rng.complex_normal_unit<float>().real();
    }

    std::vector<std::vector<uint8_t>> per_arch;
    for (const auto arch : simd::supported_archs())
    {
      (void)simd::select_arch(arch);
      aligned_buffer_t<uint8_t> out(K);
      {
        test::alloc_guard_t guard;
        const auto st = dec.decode_windowed(llr.span(), out.span(), 6);
        REQUIRE(st);
        REQUIRE(guard.allocations() == 0U);
      }
      for (std::size_t i = 0; i < K; ++i)
      {
        INFO("arch=" << simd::to_string(arch) << " i=" << i);
        REQUIRE(out[i] == info[i]);
      }
      per_arch.emplace_back(out.data(), out.data() + K);
    }
    (void)simd::reset_arch();
    for (std::size_t a = 1; a < per_arch.size(); ++a)
    {
      REQUIRE(per_arch[a] == per_arch[0]);
    }
  }

  SECTION("argument checking")
  {
    aligned_buffer_t<float> llr(N);
    aligned_buffer_t<uint8_t> out(K);
    REQUIRE_FALSE(dec.decode_windowed(llr.span().first(N - 1), out.span()));
    REQUIRE_FALSE(dec.decode_windowed(llr.span(), out.span().first(K - 1)));
    REQUIRE_FALSE(dec.decode_windowed(llr.span(), out.span(), 0));
  }

  SECTION("near the threshold the boundary approximation costs little")
  {
    // Next-iteration boundary initialization is wrong on the first iteration by
    // construction, so the honest check is not that quality is unchanged but
    // that the loss stays small where it is largest. A boundary bug -- a wrong
    // carry direction, a lane shifted the wrong way -- breaks the recursion
    // outright and shows up here as a BER far above the sequential path, not as
    // a few percent.
    constexpr std::size_t FRAMES = 48;
    const float sigma = 0.95f;
    std::size_t seq_bits = 0;
    std::size_t win_bits = 0;
    for (std::size_t f = 0; f < FRAMES; ++f)
    {
      aligned_buffer_t<uint8_t> fi(K);
      for (std::size_t i = 0; i < K; ++i)
      {
        fi[i] = static_cast<uint8_t>(static_cast<uint32_t>(rng.next_u64()) & 1U);
      }
      aligned_buffer_t<uint8_t> fc(N);
      REQUIRE(enc.encode(fi.span(), fc.span()));
      aligned_buffer_t<float> llr(N);
      for (std::size_t i = 0; i < N; ++i)
      {
        const float y = (fc[i] != 0 ? -1.0f : 1.0f) + sigma * SQRT2 * rng.complex_normal_unit<float>().real();
        llr[i] = 2.0f * y / (sigma * sigma);
      }

      aligned_buffer_t<uint8_t> seq(K);
      aligned_buffer_t<uint8_t> win(K);
      REQUIRE(dec.decode(llr.span(), seq.span(), 8));
      REQUIRE(dec.decode_windowed(llr.span(), win.span(), 8));
      for (std::size_t i = 0; i < K; ++i)
      {
        seq_bits += (seq[i] != fi[i]) ? 1U : 0U;
        win_bits += (win[i] != fi[i]) ? 1U : 0U;
      }
    }

    // Measured at K=6144 the windowed path costs BLER 0.242 -> 0.336 at the
    // threshold and nothing at all 0.25 dB above it. A factor of three on bit
    // errors is well clear of that and nowhere near what a broken recursion
    // would produce.
    INFO("sequential bit errors " << seq_bits << ", windowed " << win_bits);
    REQUIRE(win_bits <= 3 * seq_bits + K / 8);
  }
}
