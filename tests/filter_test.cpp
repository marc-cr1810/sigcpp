// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <cmath>
#include <complex>
#include <numbers>
#include <random>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/filter.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;

namespace
{

// Evaluate FIR complex frequency response H(exp(j * 2 * pi * f_norm)).
template <real_sample_c T>
auto fir_freq_response(std::span<const T> taps, double f_norm) -> std::complex<double>
{
  std::complex<double> acc{0.0, 0.0};
  for (std::size_t n = 0; n < taps.size(); ++n)
  {
    const double w = -TWO_PI<double> * f_norm * static_cast<double>(n);
    acc += static_cast<double>(taps[n]) * std::complex<double>{std::cos(w), std::sin(w)};
  }
  return acc;
}

constexpr auto CX_LP_17 = design_fir_lowpass<float, 17>(0.15);
constexpr auto CX_RRC_33 = design_rrc<float, 33>(4.0, 0.35);

constexpr auto test_constexpr_filters() noexcept -> bool
{
  fir_t<float, float, 17> fir(CX_LP_17);
  float last = 0.0f;
  for (int i = 0; i < 20; ++i)
  {
    last = fir.step(1.0f);
  }
  biquad_sos_t<double, 4> sos;
  if (!design_butterworth_lowpass<double, 4>(4, 0.1, sos))
  {
    return false;
  }
  double y = 0.0;
  for (int i = 0; i < 60; ++i)
  {
    y = sos.step(1.0);
  }
  return cx::abs(last - 1.0f) < 1e-4f && cx::abs(y - 1.0) < 1e-2;
}

} // namespace

TEST_CASE("FIR and IIR filters design and step at compile time", "[filter][constexpr]")
{
  STATIC_REQUIRE(CX_LP_17[0] == CX_LP_17[16]);
  STATIC_REQUIRE(CX_RRC_33[0] == CX_RRC_33[32]);
  STATIC_REQUIRE(kaiser_estimate(80.0, 0.05).num_taps >= 25);
  STATIC_REQUIRE(test_constexpr_filters());
}

TEST_CASE("Kaiser and windowed-sinc FIR designers meet passband and stopband attenuation targets", "[filter][fir_design]")
{
  const auto spec = kaiser_estimate(80.0, 0.04);
  aligned_buffer_t<float> lp(spec.num_taps);
  REQUIRE(fill_fir_lowpass<float>(lp.span(), 0.15, window_e::kaiser, spec.beta).has_value());

  // Passband [0, 0.12] within +/- 0.05 dB; stopband [0.19, 0.50] below -75 dB.
  for (double f = 0.0; f <= 0.12; f += 0.01)
  {
    const double mag_db = 20.0 * std::log10(std::abs(fir_freq_response<float>(lp.span(), f)));
    REQUIRE(std::abs(mag_db) < 0.05);
  }
  for (double f = 0.19; f <= 0.50; f += 0.01)
  {
    const double mag_db = 20.0 * std::log10(std::max(1e-12, std::abs(fir_freq_response<float>(lp.span(), f))));
    REQUIRE(mag_db < -75.0);
  }

  SECTION("Highpass, Bandpass, and Bandstop unity passband & deep stopband")
  {
    const auto hp = design_fir_highpass<double, 101>(0.25, window_e::blackman_harris_4);
    REQUIRE(std::abs(fir_freq_response<double>(hp, 0.0)) < 1e-4);
    REQUIRE_THAT(std::abs(fir_freq_response<double>(hp, 0.45)), WithinAbs(1.0, 1e-3));

    const auto bp = design_fir_bandpass<double, 101>(0.15, 0.30, window_e::blackman_harris_4);
    REQUIRE(std::abs(fir_freq_response<double>(bp, 0.02)) < 1e-4);
    REQUIRE_THAT(std::abs(fir_freq_response<double>(bp, 0.225)), WithinAbs(1.0, 1e-3));
    REQUIRE(std::abs(fir_freq_response<double>(bp, 0.45)) < 1e-4);

    std::array<double, 101> bs{};
    REQUIRE(fill_fir_bandstop<double>(bs, 0.18, 0.28, window_e::blackman_harris_4).has_value());
    REQUIRE_THAT(std::abs(fir_freq_response<double>(bs, 0.0)), WithinAbs(1.0, 1e-3));
    REQUIRE(std::abs(fir_freq_response<double>(bs, 0.23)) < 1e-3);
    REQUIRE_THAT(std::abs(fir_freq_response<double>(bs, 0.45)), WithinAbs(1.0, 2e-3));
  }
}

TEST_CASE("Root-Raised-Cosine matched filter pair satisfies Nyquist zero-ISI criterion", "[filter][rrc]")
{
  constexpr std::size_t SPS = 4;
  // 16 symbol spans -> 65 taps; handles t = +/- Ts / (4 * alpha) singularity cleanly at alpha = 0.25!
  const auto rrc = design_rrc<double, 65>(static_cast<double>(SPS), 0.25);

  double energy = 0.0;
  for (const double h : rrc)
  {
    energy += h * h;
  }
  REQUIRE_THAT(energy, WithinAbs(1.0, 1e-12));

  // Matched-filter cascade rrc * rrc at symbol instants center + k * SPS:
  constexpr int CENTER = 64;
  std::array<double, 129> rc_conv{};
  for (std::size_t i = 0; i < 65; ++i)
  {
    for (std::size_t j = 0; j < 65; ++j)
    {
      rc_conv[i + j] += rrc[i] * rrc[j];
    }
  }

  REQUIRE_THAT(rc_conv[CENTER], WithinAbs(1.0, 1e-12));
  for (int sym = -6; sym <= 6; ++sym)
  {
    if (sym == 0)
    {
      continue;
    }
    const auto idx = static_cast<std::size_t>(CENTER + sym * static_cast<int>(SPS));
    REQUIRE_THAT(rc_conv[idx], WithinAbs(0.0, 6e-4));
  }
}

TEST_CASE("Parks-McClellan Remez produces optimal equiripple Type-I FIR response", "[filter][remez]")
{
  constexpr std::array<remez_band_t, 2> BANDS = {{
      {.low_norm = 0.0, .high_norm = 0.15, .desired = 1.0, .weight = 1.0},
      {.low_norm = 0.22, .high_norm = 0.50, .desired = 0.0, .weight = 10.0},
  }};

  aligned_buffer_t<double> taps(51);
  const auto delta = design_remez<double>(BANDS, taps.span());
  REQUIRE(delta.has_value());
  REQUIRE(*delta < 0.02);

  for (double f = 0.0; f <= 0.15; f += 0.005)
  {
    const double mag = std::abs(fir_freq_response<double>(taps.span(), f));
    REQUIRE(std::abs(mag - 1.0) <= *delta * 1.15);
  }
  for (double f = 0.22; f <= 0.50; f += 0.005)
  {
    const double mag = std::abs(fir_freq_response<double>(taps.span(), f));
    // Stopband weight is 10x passband weight, so stopband ripple is delta / 10.
    REQUIRE(mag <= (*delta / 10.0) * 1.15);
  }
}

TEST_CASE("fir_t static and dynamic engines match direct convolution across all SIMD targets with zero allocations", "[filter][fir][simd]")
{
  constexpr std::size_t M = 37;
  constexpr std::size_t N = 400;
  const auto taps = design_fir_lowpass<float, M>(0.18f, window_e::blackman);

  aligned_buffer_t<std::complex<float>> x(N);
  aligned_buffer_t<std::complex<float>> y_ref(N);
  aligned_buffer_t<std::complex<float>> y_static(N);
  aligned_buffer_t<std::complex<float>> y_dyn(N);

  std::mt19937 rng(55);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto& s : x)
  {
    s = {dist(rng), dist(rng)};
  }

  for (std::size_t n = 0; n < N; ++n)
  {
    std::complex<float> acc{0.0f, 0.0f};
    const std::size_t k_max = std::min(n + 1, M);
    for (std::size_t k = 0; k < k_max; ++k)
    {
      acc += x[n - k] * taps[k];
    }
    y_ref[n] = acc;
  }

  for (const auto arch : simd::supported_archs())
  {
    INFO("arch=" << simd::to_string(arch));
    REQUIRE(simd::select_arch(arch));

    fir_t<std::complex<float>, float, M> sfir(taps);
    fir_t<std::complex<float>, float> dfir(taps);
    REQUIRE(dfir.valid());

    test::alloc_guard_t guard;
    REQUIRE(sfir.process(x.span(), y_static.span()) == N);
    REQUIRE(dfir.process(x.span(), y_dyn.span()) == N);
    REQUIRE(guard.allocations() == 0u);

    for (std::size_t n = 0; n < N; ++n)
    {
      REQUIRE_THAT(y_static[n].real(), WithinAbs(y_ref[n].real(), 1e-5f));
      REQUIRE_THAT(y_static[n].imag(), WithinAbs(y_ref[n].imag(), 1e-5f));
      REQUIRE_THAT(y_dyn[n].real(), WithinAbs(y_ref[n].real(), 1e-5f));
      REQUIRE_THAT(y_dyn[n].imag(), WithinAbs(y_ref[n].imag(), 1e-5f));
    }
  }
  (void)simd::reset_arch();
}

TEST_CASE("Butterworth, Chebyshev I/II, RBJ biquads, and dc_blocker_t meet exact response specs with zero heap", "[filter][iir]")
{
  SECTION("6th-order Butterworth lowpass hits exact -3.0103 dB at cutoff and matches streaming steady-state")
  {
    biquad_sos_t<float, 8> sos;
    test::alloc_guard_t guard;
    REQUIRE(design_butterworth_lowpass<float, 8>(6, 0.125, sos).has_value());
    REQUIRE(sos.num_sections() == 3u);

    REQUIRE_THAT(std::abs(sos.response(0.0)), WithinAbs(1.0, 1e-6));
    REQUIRE_THAT(std::abs(sos.response(0.125)), WithinAbs(INV_SQRT2<double>, 1e-5));
    REQUIRE(20.0 * std::log10(std::abs(sos.response(0.30))) < -55.0);

    // Time-domain verification at f = 0.05 (passband) and f = 0.125 (-3 dB point).
    float rms_sq = 0.0f;
    constexpr int TOTAL = 2000;
    constexpr int MEASURE = 1000;
    for (int n = 0; n < TOTAL; ++n)
    {
      const float s = std::cos(TWO_PI<float> * 0.125f * static_cast<float>(n));
      const float y = sos.step(s);
      if (n >= TOTAL - MEASURE)
      {
        rms_sq += y * y;
      }
    }
    REQUIRE(guard.allocations() == 0u);
    // Input mean power = 0.5; after -3 dB filter mean power = 0.25.
    REQUIRE_THAT(rms_sq / static_cast<float>(MEASURE), WithinAbs(0.25f, 3e-3f));
  }

  SECTION("Butterworth highpass, Chebyshev Type-I, and Chebyshev Type-II")
  {
    biquad_sos_t<double, 8> hp;
    REQUIRE(design_butterworth_highpass<double, 8>(5, 0.20, hp).has_value());
    REQUIRE(std::abs(hp.response(0.0)) < 1e-12);
    REQUIRE_THAT(std::abs(hp.response(0.20)), WithinAbs(INV_SQRT2<double>, 1e-6));
    REQUIRE_THAT(std::abs(hp.response(0.49)), WithinAbs(1.0, 1e-3));

    biquad_sos_t<double, 8> cheb1;
    REQUIRE(design_chebyshev1_lowpass<double, 8>(6, 1.0, 0.15, cheb1).has_value());
    const double min_pb = db20_to_linear(-1.0);
    for (double f = 0.0; f <= 0.15; f += 0.005)
    {
      const double mag = std::abs(cheb1.response(f));
      REQUIRE(mag >= min_pb - 1e-4);
      REQUIRE(mag <= 1.0 + 1e-4);
    }

    biquad_sos_t<double, 8> cheb2;
    REQUIRE(design_chebyshev2_lowpass<double, 8>(6, 60.0, 0.22, cheb2).has_value());
    REQUIRE_THAT(std::abs(cheb2.response(0.0)), WithinAbs(1.0, 1e-6));
    for (double f = 0.22; f <= 0.49; f += 0.01)
    {
      REQUIRE(20.0 * std::log10(std::max(1e-15, std::abs(cheb2.response(f)))) <= -59.9);
    }
  }

  SECTION("RBJ notch and dc_blocker_t")
  {
    const auto notch_c = design_biquad_notch<double>(0.20, 15.0);
    REQUIRE(std::abs(notch_c.response(0.20)) < 1e-12);
    REQUIRE_THAT(std::abs(notch_c.response(0.05)), WithinAbs(1.0, 2e-3));

    dc_blocker_t<std::complex<float>> dc(0.995f);
    std::complex<float> out{};
    for (int n = 0; n < 4000; ++n)
    {
      const float ac = std::cos(TWO_PI<float> * 0.1f * static_cast<float>(n));
      out = dc.step({2.5f + ac, -1.8f});
    }
    REQUIRE(std::abs(out.imag()) < 1e-3f);
  }
}

TEST_CASE("biquad_sos_t::process equals step() bit for bit for every section count and chunking", "[filter][iir]")
{
  // process() skews the sections across samples; it must still be the same
  // arithmetic per section and sample as the plain step() loop.
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> d(-1.0f, 1.0f);
  std::vector<std::complex<float>> in(1000);
  for (auto& v : in)
  {
    v = {d(rng), d(rng)};
  }
  for (std::size_t order = 1; order <= 20; ++order)
  {
    biquad_sos_t<std::complex<float>, 10> ref;
    REQUIRE(design_butterworth_lowpass<std::complex<float>, 10>(order, 0.11, ref).has_value());
    auto blk = ref;
    std::vector<std::complex<float>> want(in.size());
    for (std::size_t k = 0; k < in.size(); ++k)
    {
      want[k] = ref.step(in[k]);
    }
    // Chunks shorter than the cascade, of one sample, and empty, to exercise fill and drain.
    std::vector<std::complex<float>> got(in.size());
    std::size_t pos = 0;
    for (std::size_t chunk : {0U, 1U, 2U, 3U, 7U, 0U, 64U, 1U, 250U, 5U})
    {
      const std::size_t len = std::min(chunk, in.size() - pos);
      REQUIRE(blk.process(std::span(in).subspan(pos, len), std::span(got).subspan(pos, len)) == len);
      pos += len;
    }
    REQUIRE(blk.process(std::span(in).subspan(pos), std::span(got).subspan(pos)) == in.size() - pos);
    for (std::size_t k = 0; k < in.size(); ++k)
    {
      INFO("order " << order << " sample " << k);
      REQUIRE(got[k] == want[k]);
    }
  }

  biquad_sos_t<float, 8> rsos;
  REQUIRE(design_butterworth_lowpass<float, 8>(6, 0.2, rsos).has_value());
  auto rblk = rsos;
  std::vector<float> rin(333);
  std::vector<float> rgot(333);
  for (auto& v : rin)
  {
    v = d(rng);
  }
  REQUIRE(rblk.process(rin, rgot) == rin.size());
  for (std::size_t k = 0; k < rin.size(); ++k)
  {
    REQUIRE(rgot[k] == rsos.step(rin[k]));
  }
}

TEST_CASE("Halfband interpolation equals the general polyphase it specialises", "[filter][resampler][halfband]")
{
  // The halfband class exists only to be a faster way of computing exactly what
  // polyphase_resampler_t(2, 1) computes with the same prototype. That makes it
  // checkable against the thing it replaces rather than against a tolerance
  // chosen to fit: a wrong arm assignment, a wrong delay slot or a missing
  // factor of two all show up as disagreement, where an end-to-end spectral
  // check would mostly still look like a lowpass.
  constexpr std::size_t IN_LEN = 4096;

  for (const std::size_t half_taps : {4u, 6u, 8u, 16u, 32u})
  {
    aligned_buffer_t<float> proto(2 * half_taps - 1);
    const double beta = kaiser_beta(60.0);
    REQUIRE(fill_fir_lowpass<float>(proto.span(), 0.25, window_e::kaiser, beta, tap_gain_e::unity));

    // The property the whole optimisation rests on: at a cutoff of exactly
    // 0.25, every even non-zero offset from the centre is a null.
    const std::size_t centre = half_taps - 1;
    for (std::size_t off = 2; off <= centre; off += 2)
    {
      INFO("half_taps=" << half_taps << " offset=" << off);
      REQUIRE_THAT(proto[centre - off], WithinAbs(0.0f, 1e-7f));
      REQUIRE_THAT(proto[centre + off], WithinAbs(0.0f, 1e-7f));
    }

    halfband_interpolator_t<std::complex<float>> hb;
    REQUIRE(hb.configure(std::span<const float>(proto.span())));
    REQUIRE(hb.valid());
    REQUIRE(hb.taps_per_arm() == half_taps);

    polyphase_resampler_t<std::complex<float>> pr;
    REQUIRE(pr.configure(2, 1, std::span<const float>(proto.span()), tap_gain_e::unity));

    aligned_buffer_t<std::complex<float>> in(IN_LEN);
    std::mt19937 rng(0x4B17u + static_cast<unsigned>(half_taps));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (std::size_t i = 0; i < IN_LEN; ++i)
    {
      in[i] = {dist(rng), dist(rng)};
    }

    aligned_buffer_t<std::complex<float>> a(2 * IN_LEN);
    aligned_buffer_t<std::complex<float>> b(2 * IN_LEN);
    const auto ra = hb.process(in.span(), a.span());
    const auto rb = pr.process(in.span(), b.span());
    REQUIRE(ra.consumed == IN_LEN);
    REQUIRE(ra.produced == 2 * IN_LEN);
    REQUIRE(rb.produced == ra.produced);
    for (std::size_t i = 0; i < ra.produced; ++i)
    {
      INFO("half_taps=" << half_taps << " i=" << i);
      REQUIRE_THAT(a[i].real(), WithinAbs(b[i].real(), 1e-6f));
      REQUIRE_THAT(a[i].imag(), WithinAbs(b[i].imag(), 1e-6f));
    }

    // In steady state the free arm is a scaled delay, so every odd output is an
    // input sample scaled by twice the centre tap. Stating it this way is what
    // catches an off-by-one in the delay slot, which the comparison above would
    // also catch but not localise.
    const float g = 2.0f * proto[centre];
    for (std::size_t n = half_taps; n < IN_LEN; ++n)
    {
      INFO("half_taps=" << half_taps << " n=" << n);
      REQUIRE_THAT(a[2 * n + 1].real(), WithinAbs(g * in[n - (half_taps / 2 - 1)].real(), 1e-6f));
    }
  }

  SECTION("streaming in uneven chunks matches one pass, and a split pair resumes")
  {
    aligned_buffer_t<float> proto(31);
    REQUIRE(fill_fir_lowpass<float>(proto.span(), 0.25, window_e::kaiser, kaiser_beta(60.0), tap_gain_e::unity));
    halfband_interpolator_t<std::complex<float>> one;
    halfband_interpolator_t<std::complex<float>> many;
    REQUIRE(one.configure(std::span<const float>(proto.span())));
    REQUIRE(many.configure(std::span<const float>(proto.span())));

    aligned_buffer_t<std::complex<float>> in(1024);
    std::mt19937 rng(0x99u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (std::size_t i = 0; i < in.size(); ++i)
    {
      in[i] = {dist(rng), dist(rng)};
    }
    aligned_buffer_t<std::complex<float>> ref(2048);
    aligned_buffer_t<std::complex<float>> inc(2048);
    REQUIRE(one.process(in.span(), ref.span()).produced == 2048);

    // Odd output chunk sizes split a pair across calls on purpose.
    std::size_t ci = 0;
    std::size_t co = 0;
    for (const std::size_t chunk : {1u, 7u, 3u, 64u, 5u})
    {
      while (ci < in.size() && co < inc.size())
      {
        const std::size_t ni = std::min(chunk, in.size() - ci);
        const std::size_t no = std::min(chunk, inc.size() - co);
        const auto r = many.process(in.span().subspan(ci, ni), inc.span().subspan(co, no));
        if (r.consumed == 0 && r.produced == 0)
        {
          break;
        }
        ci += r.consumed;
        co += r.produced;
      }
    }
    // The free arm needs no input, so the second output of a pair can still be
    // drained after the last sample has been consumed.
    if (co < inc.size())
    {
      const auto r = many.process({}, inc.span().subspan(co));
      REQUIRE(r.consumed == 0);
      REQUIRE(r.produced == 1);
      co += r.produced;
    }
    REQUIRE(co == 2048);
    for (std::size_t i = 0; i < 2048; ++i)
    {
      INFO("i=" << i);
      REQUIRE_THAT(inc[i].real(), WithinAbs(ref[i].real(), 1e-6f));
      REQUIRE_THAT(inc[i].imag(), WithinAbs(ref[i].imag(), 1e-6f));
    }
  }

  SECTION("argument checking")
  {
    halfband_interpolator_t<std::complex<float>> hb;
    REQUIRE_FALSE(hb.configure(2));   // below the minimum arm length
    REQUIRE_FALSE(hb.configure(7));   // odd arm length has no halfband prototype
    REQUIRE(hb.configure(8));
    aligned_buffer_t<float> bad(30);  // 4N-1 only
    REQUIRE_FALSE(hb.configure(std::span<const float>(bad.span())));
    aligned_buffer_t<float> tiny(3);
    REQUIRE_FALSE(hb.configure(std::span<const float>(tiny.span())));
  }
}

TEST_CASE("Nearest-arm resampling is exact on arm-commensurate rates and trades SNR for work elsewhere",
          "[filter][resampler][nearest]")
{
  // The nearest mode drops one of the two dot products per output. Where the
  // wanted phase lands exactly on an arm there is nothing to interpolate, so
  // the two modes must agree bit-for-bit -- which is the strongest available
  // check that the mode selects the right arm and applies the right taps.
  // Everywhere else it is a deliberate accuracy loss, so the rest of this case
  // bounds that loss rather than denying it.
  constexpr std::size_t ARMS = 64;
  constexpr std::size_t IN_LEN = 4096;

  const auto make_input = [](std::size_t n)
  {
    aligned_buffer_t<std::complex<float>> in(n);
    std::mt19937 rng(0x7E57u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (std::size_t i = 0; i < n; ++i)
    {
      in[i] = {dist(rng), dist(rng)};
    }
    return in;
  };

  SECTION("arm-commensurate rates give identical output in both modes")
  {
    // mu * ARMS is an integer at every output for these, so frac is always zero.
    for (const double rate : {1.0, 0.5, 2.0, 0.25, 4.0})
    {
      const auto in = make_input(IN_LEN);
      const std::size_t cap = static_cast<std::size_t>(static_cast<double>(IN_LEN) * rate) + 64;

      aligned_buffer_t<std::complex<float>> a(cap);
      aligned_buffer_t<std::complex<float>> b(cap);
      arbitrary_resampler_t<std::complex<float>> ri;
      arbitrary_resampler_t<std::complex<float>> rn;
      REQUIRE(ri.configure(rate, 16, ARMS, 60.0));
      REQUIRE(rn.configure(rate, 16, ARMS, 60.0));
      REQUIRE(ri.arm_blend() == arm_blend_e::interpolated);
      rn.set_arm_blend(arm_blend_e::nearest);
      REQUIRE(rn.arm_blend() == arm_blend_e::nearest);

      const auto ra = ri.process(in.span(), a.span());
      const auto rb = rn.process(in.span(), b.span());
      REQUIRE(rb.produced == ra.produced);
      REQUIRE(rb.consumed == ra.consumed);
      // To rounding, not to the bit. The kernel computes the interpolated
      // output as dot(w, h + f * d) through one accumulator rather than as two
      // dots blended, so at f = 0 the two modes evaluate the same quantity by
      // different expressions and land within float rounding of each other.
      //
      // The bound is absolute, not relative: the inputs are unit-variance and
      // the taps sum to about one, so rounding noise is a fixed ~1e-7 on the
      // output scale, while an individual output can be near zero through
      // cancellation and make any relative bound meaningless. Every structural
      // error this section exists to catch -- wrong arm, wrong window offset,
      // wrong taps -- moves the output by order 0.1 or more.
      for (std::size_t i = 0; i < ra.produced; ++i)
      {
        INFO("rate=" << rate << " i=" << i);
        REQUIRE_THAT(a[i].real(), WithinAbs(b[i].real(), 2e-6f));
        REQUIRE_THAT(a[i].imag(), WithinAbs(b[i].imag(), 2e-6f));
      }
    }
  }

  // SNR of a resampled tone against the ideal, with the constant gain and delay
  // fitted out. Arm quantization lands here as a noise floor.
  const auto tone_snr_db = [](std::size_t arms, arm_blend_e blend, double rate) -> double
  {
    constexpr std::size_t N = 1U << 14;
    const double f0 = 0.0371;  // deliberately not commensurate with any arm count
    aligned_buffer_t<std::complex<float>> in(N);
    for (std::size_t i = 0; i < N; ++i)
    {
      const double ph = 2.0 * std::numbers::pi * f0 * static_cast<double>(i);
      in[i] = {static_cast<float>(std::cos(ph)), static_cast<float>(std::sin(ph))};
    }
    arbitrary_resampler_t<std::complex<float>> rs;
    if (!rs.configure(rate, 16, arms, 80.0))
    {
      return -1e9;
    }
    rs.set_arm_blend(blend);
    aligned_buffer_t<std::complex<float>> out(static_cast<std::size_t>(static_cast<double>(N) * rate) + 64);
    const auto r = rs.process(in.span(), out.span());
    const std::size_t skip = 256;
    if (r.produced <= skip + 1024)
    {
      return -1e9;
    }
    const std::size_t n = r.produced - skip;
    const double fo = f0 / rate;
    std::complex<double> acc{};
    for (std::size_t i = 0; i < n; ++i)
    {
      const double ph = 2.0 * std::numbers::pi * fo * static_cast<double>(skip + i);
      acc += std::complex<double>(out[skip + i]) * std::conj(std::complex<double>{std::cos(ph), std::sin(ph)});
    }
    const std::complex<double> g = acc / static_cast<double>(n);
    double err = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
      const double ph = 2.0 * std::numbers::pi * fo * static_cast<double>(skip + i);
      err += std::norm(std::complex<double>(out[skip + i]) - g * std::complex<double>{std::cos(ph), std::sin(ph)});
    }
    return err <= 0.0 ? 200.0 : 10.0 * std::log10(std::norm(g) * static_cast<double>(n) / err);
  };

  SECTION("the accuracy each mode delivers is what the arm count says it should be")
  {
    const double rate = 1.2345;

    // Interpolated: the arm count sets only the interpolation error, so the
    // floor is the prototype's own stopband and more arms change nothing.
    const double i64 = tone_snr_db(64, arm_blend_e::interpolated, rate);
    const double i256 = tone_snr_db(256, arm_blend_e::interpolated, rate);
    INFO("interpolated 64 arms " << i64 << " dB, 256 arms " << i256 << " dB");
    REQUIRE(i64 > 80.0);
    REQUIRE(std::abs(i64 - i256) < 3.0);

    // Nearest: the arm count IS the phase resolution, so each doubling buys
    // about 6 dB. Measured 59.5, 65.5, 71.4, 77.1 at 64, 128, 256 and 512.
    const double n64 = tone_snr_db(64, arm_blend_e::nearest, rate);
    const double n256 = tone_snr_db(256, arm_blend_e::nearest, rate);
    INFO("nearest 64 arms " << n64 << " dB, 256 arms " << n256 << " dB");
    REQUIRE(n64 > 50.0);
    REQUIRE(n64 < i64 - 15.0);
    REQUIRE(n256 > n64 + 8.0);
    REQUIRE(n256 < n64 + 16.0);
  }

  SECTION("switching mode mid-stream keeps the filter state")
  {
    // The mode changes cost and accuracy, not the filter or the delay line, so
    // a switch must not restart the stream or drop a sample.
    const auto in = make_input(IN_LEN);
    aligned_buffer_t<std::complex<float>> out(IN_LEN * 2);
    arbitrary_resampler_t<std::complex<float>> rs;
    REQUIRE(rs.configure(1.2345, 16, ARMS, 60.0));

    std::size_t ci = 0;
    std::size_t co = 0;
    for (std::size_t chunk = 0; chunk < 8; ++chunk)
    {
      rs.set_arm_blend((chunk % 2 == 0) ? arm_blend_e::interpolated : arm_blend_e::nearest);
      const std::size_t ni = std::min<std::size_t>(512, IN_LEN - ci);
      const auto r = rs.process(in.span().subspan(ci, ni), out.span().subspan(co));
      ci += r.consumed;
      co += r.produced;
    }
    REQUIRE(ci == IN_LEN);
    // 1.2345 outputs per input, less the samples still in the delay line.
    REQUIRE(co > static_cast<std::size_t>(1.2f * static_cast<float>(IN_LEN)) - 64);
  }
}

// The block kernels cover complex-float samples with real taps and, for the
// plain FIR path, real samples with real taps. Every other instantiation has to
// keep working through the per-sample path, and a block path guarded by a
// runtime test instead of `if constexpr` still has to compile for all of them --
// which is how `arbitrary_resampler_t<float, float>` briefly stopped compiling.
// Instantiating each one here is the cheapest way to keep that from recurring.
TEST_CASE("filter templates instantiate for every documented sample and tap pair", "[filter][instantiation]")
{
  aligned_buffer_t<float> rin(64);
  aligned_buffer_t<float> rout(64);
  aligned_buffer_t<std::complex<float>> cin(64);
  aligned_buffer_t<std::complex<float>> cout(64);
  const std::array<float, 7> taps{0.1F, 0.2F, 0.3F, 0.4F, 0.3F, 0.2F, 0.1F};

  SECTION("real samples with real taps take the per-sample path where no kernel exists")
  {
    fir_t<float, float> fir;
    REQUIRE(fir.configure(taps).has_value());
    REQUIRE(fir.process(rin.span(), rout.span()) == 64);

    fir_decimator_t<float, float> dec;
    REQUIRE(dec.configure(taps, 2).has_value());
    REQUIRE(dec.process(rin.span(), rout.span()).produced == 32);

    fir_interpolator_t<float, float> interp;
    REQUIRE(interp.configure(taps, 2).has_value());
    REQUIRE(interp.process(rin.span().subspan(0, 32), rout.span()).produced == 64);

    polyphase_resampler_t<float, float> poly;
    REQUIRE(poly.configure(3, 2).has_value());
    const auto pc = poly.process(rin.span(), rout.span());
    REQUIRE(pc.produced > 0);

    halfband_interpolator_t<float, float> hb;
    REQUIRE(hb.configure(8).has_value());
    const auto hc = hb.process(rin.span().subspan(0, 32), rout.span());
    REQUIRE(hc.produced == 64);

    arbitrary_resampler_t<float, float> arb;
    REQUIRE(arb.configure(0.5).has_value());
    const auto ac = arb.process(rin.span(), rout.span());
    REQUIRE(ac.produced > 0);
  }

  SECTION("complex taps against complex samples")
  {
    const std::array<std::complex<float>, 3> ctaps{{{0.5F, 0.1F}, {0.3F, 0.0F}, {0.2F, -0.1F}}};
    fir_t<std::complex<float>, std::complex<float>> fir;
    REQUIRE(fir.configure(ctaps).has_value());
    REQUIRE(fir.process(cin.span(), cout.span()) == 64);
  }
}

// The block paths bring their delay line up to date by pushing only the tail,
// because that is all the next call's prologue reads. That is a claim about a
// ring buffer, so it is worth testing head-on: feeding uneven chunks has to
// give bit-for-bit what one call gives, for every class that does it.
namespace
{
// A 1:1 block returns a count, a rate changer an io_count_t.
auto as_io(std::size_t n) -> io_count_t
{
  return {n, n};
}
auto as_io(io_count_t io) -> io_count_t
{
  return io;
}
} // namespace

TEST_CASE("FIR block paths are invariant to how the input is chunked", "[filter][fir][chunking]")
{
  constexpr std::size_t M = 33;
  constexpr std::size_t N = 2048;
  constexpr auto TAPS = design_fir_lowpass<float, M>(0.15, window_e::hann);

  std::mt19937 rng(4242);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  aligned_buffer_t<std::complex<float>> x(N);
  for (std::size_t n = 0; n < N; ++n)
  {
    x[n] = std::complex<float>(dist(rng), dist(rng));
  }

  // Chunk sizes that repeatedly cut a block short, including ones below and
  // above the tap count, so the tail run is sometimes shorter than `keep`.
  const std::vector<std::size_t> chunks = {1, 2, 7, 31, 33, 34, 64, 129, 512};

  auto stream_matches = [&](auto&& make, std::size_t out_per_in, std::size_t in_div) -> void
  {
    aligned_buffer_t<std::complex<float>> one(N * out_per_in + 8);
    auto ref = make();
    const std::size_t total = as_io(ref.process(x.span().subspan(0, N / in_div * in_div), one.span())).produced;
    REQUIRE(total > 0u);

    // Each chunking runs twice: with room to spare in `out`, and with exactly
    // the outputs the chunk yields. The second is how a caller sizes buffers
    // between blocks, and it is the case that used to fail: a decimator that
    // filled `out` stopped reading, dropping the inputs after its last kept
    // one, and only the spare-room run was being tested.
    for (const bool exact_out : {false, true})
    for (const std::size_t chunk : chunks)
    {
      auto cut = make();
      aligned_buffer_t<std::complex<float>> got(N * out_per_in + 8);
      std::size_t ci = 0;
      std::size_t co = 0;
      const std::size_t limit = N / in_div * in_div;
      while (ci < limit)
      {
        const std::size_t ni = std::min(chunk * in_div, limit - ci);
        const auto dst = exact_out ? got.span().subspan(co, ni * out_per_in / in_div) : got.span().subspan(co);
        const io_count_t io = as_io(cut.process(x.span().subspan(ci, ni), dst));
        // Every block takes the whole chunk when `out` has room for what it
        // yields, and says so.
        REQUIRE(io.consumed == ni);
        co += io.produced;
        ci += ni;
      }
      // The count is the part that must be exact: it is the streaming
      // bookkeeping, and a mistake in the tail logic shows up here or as a
      // grossly wrong sample, never as a last-bit difference.
      INFO("chunk " << chunk << (exact_out ? " (exact out)" : "") << " produced " << co << " against " << total);
      REQUIRE(co == total);
      // The values agree to rounding rather than bit-for-bit, and that is not
      // the tail logic. A small chunk runs the per-sample prologue, which sums
      // a dot in order, while a large one reaches the block kernel, which sums
      // eight lanes and folds them; the same products added in a different
      // order land about an ulp apart. Measured worst case here is 1.5e-8.
      for (std::size_t n = 0; n < total; ++n)
      {
        INFO("sample " << n);
        REQUIRE_THAT(got[n].real(), WithinAbs(one[n].real(), 1e-5f));
        REQUIRE_THAT(got[n].imag(), WithinAbs(one[n].imag(), 1e-5f));
      }
    }
  };

  SECTION("fir_t, static and dynamic extent")
  {
    stream_matches([&] { return fir_t<std::complex<float>, float, M>(TAPS); }, 1, 1);
    stream_matches([&] { return fir_t<std::complex<float>, float>(std::span<const float>(TAPS)); }, 1, 1);
  }

  SECTION("fir_decimator_t, static and dynamic extent")
  {
    for (const std::size_t factor : {2u, 3u, 4u})
    {
      stream_matches([&] { return fir_decimator_t<std::complex<float>, float, M>(TAPS, factor); }, 1, factor);
      stream_matches(
          [&] { return fir_decimator_t<std::complex<float>, float>(std::span<const float>(TAPS), factor); }, 1,
          factor);
    }
  }

  SECTION("fir_interpolator_t")
  {
    for (const std::size_t factor : {2u, 3u, 4u})
    {
      stream_matches([&] { return fir_interpolator_t<std::complex<float>, float>(std::span<const float>(TAPS), factor); },
                     factor, 1);
    }
  }
  SECTION("cic_decimator_t")
  {
    for (const std::size_t factor : {2u, 3u, 4u})
    {
      stream_matches([&] { return cic_decimator_t<std::complex<float>, 3>(factor); }, 1, factor);
    }
  }
}

// A rate changer with too little room in `out` stops early. It used to return
// only the outputs written, so the caller could not tell which inputs to offer
// again; now it reports both counts, and resuming from `consumed` with small
// output buffers reproduces one large call exactly.
TEST_CASE("Complex resamplers equal resampling the real and imaginary parts apart", "[filter][resampler]")
{
  // The complex-float block kernel (NEON has its own) checked against the
  // real-sample path, which has its own kernel: the same filter run on each
  // part must give the same output to rounding. Odd tap counts reach the
  // kernels' tails, odd output counts their single-output path, and the
  // chunks the schedulers' resumption with input left over or short.
  using cf = std::complex<float>;
  constexpr std::size_t N = 3001;
  std::mt19937 rng(9);
  std::uniform_real_distribution<float> d(-1.0f, 1.0f);
  std::vector<cf> in(N);
  std::vector<float> re(N);
  std::vector<float> im(N);
  for (std::size_t i = 0; i < N; ++i)
  {
    in[i] = {d(rng), d(rng)};
    re[i] = in[i].real();
    im[i] = in[i].imag();
  }
  const auto run = [&](auto& rc, auto& rr, auto& ri)
  {
    std::vector<cf> oc(4 * N);
    std::vector<float> orr(4 * N);
    std::vector<float> oi(4 * N);
    std::size_t pc = 0;
    std::size_t pr = 0;
    std::size_t pi = 0;
    std::size_t pos = 0;
    for (const std::size_t chunk : {1U, 7U, 2U, 300U, 33U, 1000U, 5U, 2000U})
    {
      const std::size_t len = std::min(chunk, N - pos);
      const auto c = rc.process(std::span<const cf>(in).subspan(pos, len), std::span(oc).subspan(pc));
      const auto r = rr.process(std::span<const float>(re).subspan(pos, len), std::span(orr).subspan(pr));
      const auto q = ri.process(std::span<const float>(im).subspan(pos, len), std::span(oi).subspan(pi));
      REQUIRE(c.consumed == len);
      REQUIRE(r.consumed == len);
      REQUIRE(q.consumed == len);
      pc += c.produced;
      pr += r.produced;
      pi += q.produced;
      pos += len;
    }
    REQUIRE(pc == pr);
    REQUIRE(pc == pi);
    REQUIRE(pc > N / 3);
    for (std::size_t k = 0; k < pc; ++k)
    {
      INFO("output " << k);
      REQUIRE_THAT(oc[k].real(), WithinAbs(orr[k], 2e-5));
      REQUIRE_THAT(oc[k].imag(), WithinAbs(oi[k], 2e-5));
    }
  };

  for (const auto& [l, m, taps] : std::array<std::array<std::size_t, 3>, 4>{{{3, 2, 17}, {3, 4, 16}, {5, 7, 13}, {2, 1, 5}}})
  {
    INFO("polyphase " << l << "/" << m << ", " << taps << " taps");
    polyphase_resampler_t<cf> rc(l, m, taps, 60.0);
    polyphase_resampler_t<float> rr(l, m, taps, 60.0);
    polyphase_resampler_t<float> ri(l, m, taps, 60.0);
    run(rc, rr, ri);
  }
  for (const double rate : {1.5, 0.7183, 2.25})
  {
    for (const auto blend : {arm_blend_e::interpolated, arm_blend_e::nearest})
    {
      INFO("arbitrary " << rate << (blend == arm_blend_e::nearest ? " nearest" : " interpolated"));
      arbitrary_resampler_t<cf> rc;
      arbitrary_resampler_t<float> rr;
      arbitrary_resampler_t<float> ri;
      REQUIRE(rc.configure(rate, 15, 32, 60.0));
      REQUIRE(rr.configure(rate, 15, 32, 60.0));
      REQUIRE(ri.configure(rate, 15, 32, 60.0));
      rc.set_arm_blend(blend);
      rr.set_arm_blend(blend);
      ri.set_arm_blend(blend);
      run(rc, rr, ri);
    }
  }
}

TEST_CASE("Rate changers report where to resume when the output fills early", "[filter][multirate][io]")
{
  constexpr std::size_t N = 1000;
  constexpr auto TAPS = design_fir_lowpass<float, 17>(0.1, window_e::hann);
  std::vector<float> x(N);
  for (std::size_t i = 0; i < N; ++i)
  {
    x[i] = std::sin(0.01f * static_cast<float>(i)) + 0.1f * static_cast<float>(i % 7);
  }

  const auto resume_matches = [&](auto make, std::size_t out_chunk)
  {
    auto whole = make();
    std::vector<float> want(4 * N);
    const io_count_t all = whole.process(std::span<const float>(x), std::span<float>(want));
    REQUIRE(all.consumed == N);

    auto part = make();
    std::vector<float> got(4 * N);
    std::size_t ci = 0;
    std::size_t co = 0;
    while (ci < N)
    {
      const io_count_t io = part.process(std::span<const float>(x).subspan(ci),
                                         std::span<float>(got).subspan(co, std::min(out_chunk, got.size() - co)));
      REQUIRE(io.consumed + io.produced > 0);
      ci += io.consumed;
      co += io.produced;
    }
    REQUIRE(co == all.produced);
    for (std::size_t i = 0; i < co; ++i)
    {
      REQUIRE_THAT(got[i], WithinAbs(want[i], 1e-6));
    }
  };

  for (const std::size_t oc : {std::size_t{1}, std::size_t{3}, std::size_t{10}, std::size_t{64}})
  {
    INFO("out chunk " << oc);
    resume_matches([&] { return fir_decimator_t<float, float, 17>(TAPS, 4); }, oc);
    resume_matches([&] { return fir_decimator_t<float, float>(std::span<const float>(TAPS), 3); }, oc);
    resume_matches([&] { return cic_decimator_t<float, 3>(5); }, oc);
    resume_matches([&] { return fir_interpolator_t<float, float>(std::span<const float>(TAPS), 2); }, oc + 1);
    resume_matches([&] { return cic_interpolator_t<float, 3>(2); }, oc + 1);
    resume_matches([&] { return arbitrary_resampler_t<float>(0.37); }, oc);
    resume_matches([&] { return polyphase_resampler_t<float>(2, 3); }, oc);
  }
}
