// SPDX-License-Identifier: MIT
//
// Sample positions through rate changes.
//
// Every check that a position is *right* -- not just self-consistent -- uses
// the same physical argument: feed a slow complex tone x[n] = exp(i w n)
// through a linear-phase stage, and output j comes out as g * exp(i w t_j),
// with g real and positive, where t_j is the input instant it represents.
// So the phase of y[j] * conj(exp(i w p_j)) is zero exactly when the reported
// position p_j is t_j, and p_j - t_j = phase / w. A wrong delay, an
// off-by-one, a half-sample slip or a reversed arm all show up as a phase.
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/core.hpp"
#include "sig/filter.hpp"
#include "sig/pipe.hpp"
#include "sig/sync.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;
using cf = std::complex<float>;

namespace
{

constexpr double TONE = 0.01; // cycles per input sample
const double W = 2.0 * std::numbers::pi * TONE;

auto tone(std::size_t n) -> std::vector<cf>
{
  std::vector<cf> x(n);
  for (std::size_t i = 0; i < n; ++i)
  {
    const double ph = W * static_cast<double>(i);
    x[i] = cf(static_cast<float>(std::cos(ph)), static_cast<float>(std::sin(ph)));
  }
  return x;
}

// Worst |reported - true| position, in input samples, over outputs whose
// represented instant lies past `settle` input samples (so every filter is
// full) and before `limit` (so nothing reaches past the end of the input).
template <typename PosFn>
auto worst_position_error(const std::vector<cf>& y, std::size_t produced, PosFn&& pos, double settle, double limit)
    -> double
{
  double worst = 0.0;
  std::size_t checked = 0;
  for (std::size_t j = 0; j < produced; ++j)
  {
    const sample_pos_t p = pos(sample_pos_t{static_cast<int64_t>(j), 0.0});
    const double t = p.value();
    if (t < settle || t > limit)
    {
      continue;
    }
    const std::complex<double> ref(std::cos(W * t), std::sin(W * t));
    const std::complex<double> yj(y[j].real(), y[j].imag());
    const double err = std::arg(yj * std::conj(ref)) / W;
    worst = std::max(worst, std::abs(err));
    ++checked;
  }
  REQUIRE(checked > 50u);
  return worst;
}

} // namespace

TEST_CASE("sample_pos_t keeps the whole part exact", "[position]")
{
  STATIC_REQUIRE(sample_pos_t::make(10, 2.25) == sample_pos_t{12, 0.25});
  STATIC_REQUIRE(sample_pos_t::make(10, -0.25) == sample_pos_t{9, 0.75});
  STATIC_REQUIRE(sample_pos_t::make(0, -16.0) == sample_pos_t{-16, 0.0});
  STATIC_REQUIRE((sample_pos_t{5, 0.5} - sample_pos_t{3, 0.75}) == 1.75);

  // x * 4 / 3 - 7.5 at an index a double could not hold exactly.
  constexpr int64_t BIG = (int64_t{1} << 60) + 1;
  constexpr sample_pos_t p = detail::scale_position(sample_pos_t{BIG, 0.0}, 4, 3, -7.5);
  // 2^60 is 1 mod 3, so BIG = 3q + 2 and BIG * 4 / 3 = 4q + 8/3. Taking 7.5
  // off leaves 4q - 5 + 1/6.
  STATIC_REQUIRE(BIG % 3 == 2);
  STATIC_REQUIRE(p.index == BIG / 3 * 4 - 5);
  REQUIRE_THAT(p.frac, WithinAbs(1.0 / 6.0, 1e-15));

  // Dekker split: the whole part of a large product of an integer and a step
  // that is not a power of two stays exact.
  const sample_pos_t e = detail::extrapolate_position(sample_pos_t{}, 0, sample_pos_t{int64_t{1} << 50, 0.0}, 0.1);
  // 2^50 * 0.1 in the double nearest 0.1 is 112589990684262.4 plus 2^50 * (0.1d - 0.1).
  const long double exact = static_cast<long double>(int64_t{1} << 50) * static_cast<long double>(0.1);
  REQUIRE(e.index == static_cast<int64_t>(std::floor(exact)));
  REQUIRE_THAT(e.frac, WithinAbs(static_cast<double>(exact - std::floor(exact)), 1e-3));
}

TEST_CASE("every stage reports the input instant its outputs represent", "[position]")
{
  constexpr std::size_t N = 4096;
  const auto x = tone(N);
  std::vector<cf> y(4 * N + 64);
  const double end = static_cast<double>(N) - 64.0;

  SECTION("fir_t, odd and even length")
  {
    constexpr auto T33 = design_fir_lowpass<float, 33>(0.1, window_e::blackman_harris_4);
    fir_t<cf, float, 33> f(T33);
    REQUIRE(f.process(std::span{x}, std::span{y}.first(N)) == N);
    REQUIRE(worst_position_error(y, N, [&](sample_pos_t o) { return f.input_position(o); }, 40, end) < 0.01);
    STATIC_REQUIRE(fir_t<cf, float, 33>::group_delay() == 16.0);

    // Even length: the delay is a half sample, which is the case a rounded
    // integer delay gets wrong.
    constexpr auto T32 = design_fir_lowpass<float, 32>(0.1, window_e::blackman_harris_4);
    fir_t<cf, float> g{std::span<const float>(T32)};
    REQUIRE(g.process(std::span{x}, std::span{y}.first(N)) == N);
    REQUIRE(g.group_delay() == 15.5);
    REQUIRE(worst_position_error(y, N, [&](sample_pos_t o) { return g.input_position(o); }, 40, end) < 0.01);
  }

  SECTION("fir_decimator_t, static and dynamic")
  {
    constexpr auto T33 = design_fir_lowpass<float, 33>(0.1, window_e::blackman_harris_4);
    fir_decimator_t<cf, float, 33> d(T33, 4);
    const std::size_t n = d.process(std::span{x}, std::span{y}).produced;
    REQUIRE(n == N / 4);
    REQUIRE(worst_position_error(y, n, [&](sample_pos_t o) { return d.input_position(o); }, 40, end) < 0.01);

    fir_decimator_t<cf, float> dd(std::span<const float>(T33), 3);
    const std::size_t m = dd.process(std::span{x}, std::span{y}).produced;
    REQUIRE(worst_position_error(y, m, [&](sample_pos_t o) { return dd.input_position(o); }, 40, end) < 0.01);
  }

  SECTION("fir_interpolator_t, prototype not a multiple of the factor")
  {
    constexpr auto P = design_fir_lowpass<float, 47>(0.14, window_e::blackman_harris_4);
    fir_interpolator_t<cf, float> it(std::span<const float>(P), 3);
    const std::size_t n = it.process(std::span{x}, std::span{y}).produced;
    REQUIRE(n == 3 * N);
    REQUIRE(it.group_delay() == 23.0 / 3.0);
    REQUIRE(worst_position_error(y, n, [&](sample_pos_t o) { return it.input_position(o); }, 40, end) < 0.01);
  }

  SECTION("polyphase_resampler_t 3/4")
  {
    polyphase_resampler_t<cf, float> r(3, 4);
    REQUIRE(r.valid());
    const auto io = r.process(std::span{x}, std::span{y});
    REQUIRE(worst_position_error(y, io.produced, [&](sample_pos_t o) { return r.input_position(o); }, 80, end) <
            0.01);
  }

  SECTION("halfband_interpolator_t")
  {
    halfband_interpolator_t<cf, float> h(16);
    REQUIRE(h.valid());
    const auto io = h.process(std::span{x}, std::span{y});
    REQUIRE(io.produced == 2 * N);
    REQUIRE(worst_position_error(y, io.produced, [&](sample_pos_t o) { return h.input_position(o); }, 40, end) <
            0.01);
  }

  SECTION("CIC decimator and interpolator")
  {
    cic_decimator_t<cf, 3> cd(4);
    const std::size_t n = cd.process(std::span{x}, std::span{y}).produced;
    REQUIRE(cd.group_delay() == 4.5);
    REQUIRE(worst_position_error(y, n, [&](sample_pos_t o) { return cd.input_position(o); }, 40, end) < 0.01);

    cic_interpolator_t<cf, 3> ci(4);
    const std::size_t m = ci.process(std::span{x}, std::span{y}).produced;
    REQUIRE(m == 4 * N);
    REQUIRE(worst_position_error(y, m, [&](sample_pos_t o) { return ci.input_position(o); }, 40, end) < 0.01);
  }

  SECTION("arbitrary_resampler_t, both blends")
  {
    for (const auto blend : {arm_blend_e::interpolated, arm_blend_e::nearest})
    {
      arbitrary_resampler_t<cf, float> r(0.7317);
      r.set_arm_blend(blend);
      const auto io = r.process(std::span{x}, std::span{y});
      // Nearest computes at the nearest of 64 arms, so it is within 1/128 of
      // the instant reported.
      const double tol = blend == arm_blend_e::nearest ? 0.01 : 0.002;
      REQUIRE(worst_position_error(y, io.produced, [&](sample_pos_t o) { return r.input_position(o); }, 40, end) <
              tol);
    }
  }

  SECTION("arbitrary_resampler_t across set_rate")
  {
    arbitrary_resampler_t<cf, float> r(0.7317);
    std::vector<cf> y2(N * 3);
    std::size_t produced = 0;
    std::size_t consumed = 0;
    // Five calls at five rates. Afterwards every output is checked, which
    // reaches back across all four changes.
    for (const double rate : {0.7317, 1.4142, 0.5, 2.25, 0.9})
    {
      REQUIRE(r.set_rate(rate));
      const std::size_t take = N / 5;
      const auto io = r.process(std::span{x}.subspan(consumed, take), std::span{y2}.subspan(produced));
      consumed += io.consumed;
      produced += io.produced;
    }
    REQUIRE(worst_position_error(y2, produced, [&](sample_pos_t o) { return r.input_position(o); }, 40,
                                 static_cast<double>(consumed) - 16.0) < 0.002);
  }

  SECTION("symbol syncs: exact for recent symbols")
  {
    symbol_sync_gardner_t<float> g(4.0);
    const auto io = g.process(std::span{x}, std::span{y});
    REQUIRE(io.produced > 900u);
    // Only the last SYMBOL_HISTORY symbols are kept exactly.
    auto recent = [&](auto& s, std::size_t produced)
    {
      double worst = 0.0;
      for (std::size_t j = produced - 32; j < produced; ++j)
      {
        const double t = s.input_position(sample_pos_t{static_cast<int64_t>(j), 0.0}).value();
        const std::complex<double> ref(std::cos(W * t), std::sin(W * t));
        const std::complex<double> yj(y[j].real(), y[j].imag());
        worst = std::max(worst, std::abs(std::arg(yj * std::conj(ref)) / W));
      }
      return worst;
    };
    REQUIRE(recent(g, io.produced) < 0.01);

    symbol_sync_mm_t<float> m(4.0);
    const auto io2 = m.process(std::span{x}, std::span{y});
    REQUIRE(io2.produced > 900u);
    REQUIRE(recent(m, io2.produced) < 0.01);
  }
}

TEST_CASE("a chain maps its outputs back through every rate change", "[position][pipe]")
{
  constexpr std::size_t N = 1 << 15;
  const auto x = tone(N);
  constexpr auto T33 = design_fir_lowpass<float, 33>(0.1, window_e::blackman_harris_4);
  constexpr auto P = design_fir_lowpass<float, 47>(0.14, window_e::blackman_harris_4);

  SECTION("decimate, interpolate, filter: exact composition")
  {
    fir_decimator_t<cf, float, 33> dec(T33, 4);
    fir_interpolator_t<cf, float> itp(std::span<const float>(P), 3);
    auto chain = dec | itp | fir_t<cf, float, 33>(T33);
    std::vector<cf> y(N);
    const auto io = chain.process(std::span<const cf>{x}, std::span{y});
    REQUIRE(chain.consumed() == io.consumed);
    REQUIRE(chain.produced() == io.produced);

    // By hand: fir_t takes 16 off, the interpolator maps (x - 23) / 3, the
    // decimator maps 4x - 16. Small enough here to be exact in a double.
    for (std::size_t k = 0; k < io.produced; k += 97)
    {
      const double after_fir = static_cast<double>(k) - 16.0;
      const double after_itp = (after_fir - 23.0) / 3.0;
      const double expected = 4.0 * after_itp - 16.0;
      REQUIRE_THAT(chain.input_position(k).value(), WithinAbs(expected, 1e-9));
      // And the inverse.
      REQUIRE_THAT(chain.output_position(chain.input_position(k)).value(), WithinAbs(static_cast<double>(k), 1e-9));
    }
    REQUIRE(worst_position_error(y, io.produced, [&](sample_pos_t o) { return chain.input_position(o); }, 200,
                                 N - 200.0) < 0.02);

    // Every stage's delay carried back to the input: 16 + (23/3) * 4 + 16 * 4/3.
    REQUIRE_THAT(chain.group_delay(), WithinAbs(16.0 + 23.0 / 3.0 * 4.0 + 16.0 * 4.0 / 3.0, 1e-12));
  }

  SECTION("a realistic front end: decimate, resample, AGC")
  {
    fir_decimator_t<cf, float, 33> dec(T33, 4);
    arbitrary_resampler_t<cf, float> rs(0.8137);
    agc_t<cf> agc(1.0f, 0.01f);
    auto chain = make_pipeline<256>(dec, rs, agc);
    std::vector<cf> y(N);
    // Uneven chunks, so tiles and calls cut everywhere.
    std::size_t c = 0;
    std::size_t p = 0;
    for (std::size_t chunk = 1; c < N; chunk = chunk * 3 % 1001 + 7)
    {
      const std::size_t take = std::min(chunk, N - c);
      const auto io = chain.process(std::span<const cf>{x}.subspan(c, take), std::span{y}.subspan(p));
      c += io.consumed;
      p += io.produced;
      if (io.consumed == 0)
      {
        break;
      }
    }
    REQUIRE(chain.produced() == p);
    // The AGC only scales, so the phase check still holds through it.
    REQUIRE(worst_position_error(y, p, [&](sample_pos_t o) { return chain.input_position(o); }, 400, N - 200.0) <
            0.01);
  }

  SECTION("reset restarts the axes")
  {
    fir_decimator_t<cf, float, 33> dec(T33, 4);
    auto chain = dec | scale_stage(2.0f);
    std::vector<cf> y(N);
    (void)chain.process(std::span<const cf>{x}, std::span{y});
    chain.reset();
    REQUIRE(chain.produced() == 0u);
    REQUIRE(chain.input_position(uint64_t{0}) == sample_pos_t{-16, 0.0});
    // Exact far past where a double could count samples.
    REQUIRE(chain.input_position(uint64_t{1} << 60) == sample_pos_t{(int64_t{1} << 62) - 16, 0.0});
  }
}

namespace
{

// A stage that changes the rate without saying where its outputs come from.
struct silent_decimator_t
{
  struct io_t
  {
    std::size_t consumed;
    std::size_t produced;
  };
  auto process(std::span<const cf> in, std::span<cf> out) noexcept -> io_t
  {
    const std::size_t n = std::min(in.size() / 2, out.size());
    for (std::size_t i = 0; i < n; ++i)
    {
      out[i] = in[2 * i];
    }
    return {2 * n, n};
  }
};

struct plain_gain_t
{
  auto step(cf v) noexcept -> cf
  {
    return v * 2.0f;
  }
};

} // namespace

TEST_CASE("positions are refused, not guessed, for a rate change that is not described", "[position][pipe]")
{
  // The identity is only assumed for stages that provably keep the rate.
  STATIC_REQUIRE(position_ready_stage_c<plain_gain_t>);
  STATIC_REQUIRE(!position_ready_stage_c<silent_decimator_t>);
  STATIC_REQUIRE(position_ready_stage_c<fir_decimator_t<cf, float, 33>>);
  STATIC_REQUIRE(position_ready_stage_c<arbitrary_resampler_t<cf, float>>);
  STATIC_REQUIRE(position_ready_stage_c<symbol_sync_gardner_t<float>>);
  STATIC_REQUIRE(position_ready_stage_c<cic_interpolator_t<cf, 3>>);
  // A chain is itself a positioned stage, so chains nest.
  using inner_t = pipe_chain_t<512, fir_decimator_t<cf, float, 33>, plain_gain_t>;
  STATIC_REQUIRE(positioned_stage_c<inner_t>);
}
