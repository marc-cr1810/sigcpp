// SPDX-License-Identifier: MIT
#include "alloc_guard.hpp"

#include <cmath>
#include <complex>
#include <random>
#include <vector>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "sig/fft.hpp"
#include "sig/core/create.hpp"

using namespace sig;
using Catch::Matchers::WithinAbs;

namespace
{

template <class S>
auto random_signal(std::size_t n, std::mt19937& rng) -> std::vector<S>
{
  std::normal_distribution<double> dist(0.0, 1.0);
  std::vector<S> v(n);
  for (auto& s : v)
  {
    if constexpr (complex_sample_c<S>)
    {
      s = S{static_cast<real_of_t<S>>(dist(rng)), static_cast<real_of_t<S>>(dist(rng))};
    }
    else
    {
      s = static_cast<S>(dist(rng));
    }
  }
  return v;
}

template <class S>
auto to_cd(const S& v) -> std::complex<double>
{
  if constexpr (complex_sample_c<S>)
  {
    return {static_cast<double>(v.real()), static_cast<double>(v.imag())};
  }
  else
  {
    return {static_cast<double>(v), 0.0};
  }
}

// The definition, summed in double, with every scaling.
template <class S>
auto reference_xcorr(const std::vector<S>& x, const std::vector<S>& y, xcorr_lags_t lags, xcorr_scale_e scale,
                     std::vector<double>* amplification = nullptr) -> std::vector<std::complex<double>>
{
  const auto nx = static_cast<std::ptrdiff_t>(x.size());
  const auto ny = static_cast<std::ptrdiff_t>(y.size());
  double ex = 0.0;
  double ey = 0.0;
  for (const auto& v : x)
  {
    ex += std::norm(to_cd(v));
  }
  for (const auto& v : y)
  {
    ey += std::norm(to_cd(v));
  }
  std::vector<std::complex<double>> r(lags.count);
  if (amplification != nullptr)
  {
    amplification->assign(lags.count, 1.0);
  }
  for (std::size_t i = 0; i < lags.count; ++i)
  {
    const std::ptrdiff_t k = lags.lag(i);
    std::complex<double> acc{};
    double wx = 0.0;
    double wy = 0.0;
    for (std::ptrdiff_t n = 0; n < ny; ++n)
    {
      if (n + k >= 0 && n + k < nx)
      {
        acc += to_cd(x[static_cast<std::size_t>(n + k)]) * std::conj(to_cd(y[static_cast<std::size_t>(n)]));
        wx += std::norm(to_cd(x[static_cast<std::size_t>(n + k)]));
        wy += std::norm(to_cd(y[static_cast<std::size_t>(n)]));
      }
    }
    switch (scale)
    {
    case xcorr_scale_e::none:
      break;
    case xcorr_scale_e::biased:
      acc /= static_cast<double>(std::max(nx, ny));
      break;
    case xcorr_scale_e::unbiased:
    {
      const std::ptrdiff_t d = std::max(nx, ny) - (k < 0 ? -k : k);
      acc = d > 0 ? acc / static_cast<double>(d) : std::complex<double>{};
      if (amplification != nullptr && d > 0)
      {
        (*amplification)[i] = static_cast<double>(std::max(nx, ny)) / static_cast<double>(d);
      }
      break;
    }
    case xcorr_scale_e::coeff:
      acc /= std::sqrt(ex * ey);
      break;
    case xcorr_scale_e::local:
      acc = (wx > 0.0 && wy > 0.0) ? acc / std::sqrt(wx * wy) : std::complex<double>{};
      if (amplification != nullptr && wx > 0.0 && wy > 0.0)
      {
        (*amplification)[i] = std::sqrt(ex * ey / (wx * wy));
      }
      break;
    }
    r[i] = acc;
  }
  return r;
}

// Largest error against the reference, relative to the scale of the outputs:
// FFT rounding is relative to the whole signal, not to each lag.
template <class S>
auto max_rel_error(const std::vector<S>& got, const std::vector<std::complex<double>>& want) -> double
{
  double norm = 0.0;
  for (const auto& w : want)
  {
    norm = std::max(norm, std::abs(w));
  }
  double err = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i)
  {
    err = std::max(err, std::abs(to_cd(got[i]) - want[i]));
  }
  return norm > 0.0 ? err / norm : err;
}

// As max_rel_error, for a scaling that is larger at some lags than at others
// (unbiased, local): FFT rounding is relative to the whole signals, so each
// lag's error and value are first divided by how much the scaling enlarges
// that lag over the plain biased or coefficient one.
template <class S>
auto max_amplified_error(const std::vector<S>& got, const std::vector<std::complex<double>>& want,
                         const std::vector<double>& amplification) -> double
{
  double norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i)
  {
    norm = std::max(norm, std::abs(want[i]) / amplification[i]);
  }
  double err = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i)
  {
    err = std::max(err, std::abs(to_cd(got[i]) - want[i]) / amplification[i]);
  }
  return norm > 0.0 ? err / norm : err;
}

template <class S>
constexpr double TOL = std::is_same_v<real_of_t<S>, float> ? 2e-5 : 1e-12;

} // namespace

TEST_CASE("xcorr_lags gives SciPy's lags for each mode", "[fft][xcorr]")
{
  CHECK(xcorr_lags(5, 3, xcorr_mode_e::full).first == -2);
  CHECK(xcorr_lags(5, 3, xcorr_mode_e::full).count == 7);
  CHECK(xcorr_lags(5, 3, xcorr_mode_e::same).first == -1);
  CHECK(xcorr_lags(5, 3, xcorr_mode_e::same).count == 5);
  CHECK(xcorr_lags(5, 3, xcorr_mode_e::valid).first == 0);
  CHECK(xcorr_lags(5, 3, xcorr_mode_e::valid).count == 3);
  CHECK(xcorr_lags(3, 5, xcorr_mode_e::same).first == -2);
  CHECK(xcorr_lags(3, 5, xcorr_mode_e::same).count == 3);
  CHECK(xcorr_lags(3, 5, xcorr_mode_e::valid).first == -2);
  CHECK(xcorr_lags(3, 5, xcorr_mode_e::valid).count == 3);
  CHECK(xcorr_lags_within(4).first == -4);
  CHECK(xcorr_lags_within(4).count == 9);
}

TEST_CASE("xcorr matches scipy.signal.correlate on small inputs", "[fft][xcorr]")
{
  // scipy.signal.correlate(x, y, mode) and correlate(y, x, mode), SciPy 1.16.
  const std::vector<double> x{1, 2, 3, 4, 5};
  const std::vector<double> y{0, 1, 0.5};
  struct case_t
  {
    xcorr_mode_e mode;
    std::vector<double> xy;
    std::vector<double> yx;
  };
  const std::vector<case_t> cases{
      {xcorr_mode_e::full, {0.5, 2, 3.5, 5, 6.5, 5, 0}, {0, 5, 6.5, 5, 3.5, 2, 0.5}},
      {xcorr_mode_e::same, {2, 3.5, 5, 6.5, 5}, {6.5, 5, 3.5}},
      {xcorr_mode_e::valid, {3.5, 5, 6.5}, {6.5, 5, 3.5}},
  };
  for (const auto& c : cases)
  {
    for (const auto method : {xcorr_method_e::direct, xcorr_method_e::fft})
    {
      xcorr_plan_t<double> pxy;
      REQUIRE(pxy.configure(x.size(), y.size(), c.mode, method).has_value());
      std::vector<double> out(pxy.output_size());
      REQUIRE(pxy.correlate(x, y, out).has_value());
      REQUIRE(out.size() == c.xy.size());
      for (std::size_t i = 0; i < out.size(); ++i)
      {
        CHECK_THAT(out[i], WithinAbs(c.xy[i], 1e-12));
      }
      xcorr_plan_t<double> pyx;
      REQUIRE(pyx.configure(y.size(), x.size(), c.mode, method).has_value());
      std::vector<double> out2(pyx.output_size());
      REQUIRE(pyx.correlate(y, x, out2).has_value());
      REQUIRE(out2.size() == c.yx.size());
      for (std::size_t i = 0; i < out2.size(); ++i)
      {
        CHECK_THAT(out2[i], WithinAbs(c.yx[i], 1e-12));
      }
    }
  }

  // Complex: the conjugate is on y.
  using cd = std::complex<double>;
  const std::vector<cd> xc{{1, 1}, {2, -1}, {0, 0.5}};
  const std::vector<cd> yc{{0, 1}, {1, -2}};
  const std::vector<cd> want{{-1, 3}, {5, 2}, {-2, -1.5}, {0.5, 0}};
  for (const auto method : {xcorr_method_e::direct, xcorr_method_e::fft})
  {
    xcorr_plan_t<cd> p(xc.size(), yc.size(), xcorr_mode_e::full, method);
    std::vector<cd> out(p.output_size());
    REQUIRE(p.correlate(xc, yc, out).has_value());
    for (std::size_t i = 0; i < want.size(); ++i)
    {
      CHECK(std::abs(out[i] - want[i]) < 1e-12);
    }
  }
}

TEMPLATE_TEST_CASE("xcorr_plan_t matches the definition for every method, mode, scaling and size",
                   "[fft][xcorr]", float, double, std::complex<float>, std::complex<double>)
{
  using S = TestType;
  std::mt19937 rng(1234);
  const std::vector<std::pair<std::size_t, std::size_t>> sizes{
      {1, 1},     {1, 7},     {7, 1},      {16, 16},   {37, 5},   {5, 37},  {200, 31},
      {31, 200},  {1000, 64}, {333, 333},  {4097, 129}, {700, 690}, {2000, 701}, {650, 1500}};
  const std::vector<xcorr_scale_e> scales{xcorr_scale_e::none, xcorr_scale_e::biased, xcorr_scale_e::unbiased,
                                          xcorr_scale_e::coeff, xcorr_scale_e::local};
  for (const auto& [nx, ny] : sizes)
  {
    const auto x = random_signal<S>(nx, rng);
    const auto y = random_signal<S>(ny, rng);
    std::vector<xcorr_lags_t> lag_sets{xcorr_lags(nx, ny, xcorr_mode_e::full), xcorr_lags(nx, ny, xcorr_mode_e::same),
                                       xcorr_lags(nx, ny, xcorr_mode_e::valid), xcorr_lags_within(3),
                                       // reaching past every overlap on both sides
                                       {.first = -static_cast<std::ptrdiff_t>(ny) - 4, .count = nx + ny + 8},
                                       // wholly outside: all zero
                                       {.first = static_cast<std::ptrdiff_t>(nx) + 2, .count = 5}};
    for (const auto& lags : lag_sets)
    {
      // automatic, direct, one transform, and blocks as short as allowed
      for (int variant = 0; variant < 4; ++variant)
      {
        xcorr_plan_t<S> plan;
        const auto method = variant == 0   ? xcorr_method_e::automatic
                            : variant == 1 ? xcorr_method_e::direct
                                           : xcorr_method_e::fft;
        const std::size_t fft_len = variant == 3 ? 1 : 0;
        REQUIRE(plan.configure(nx, ny, lags, method, fft_len).has_value());
        std::vector<S> out(plan.output_size());
        REQUIRE(plan.set_reference(y).has_value());
        for (const auto scale : scales)
        {
          INFO("nx " << nx << " ny " << ny << " first " << lags.first << " count " << lags.count << " variant "
                     << variant << " fft " << plan.fft_size() << " blocks " << plan.uses_blocks() << " scale "
                     << static_cast<int>(scale));
          std::vector<double> amp;
          const auto want = reference_xcorr(x, y, lags, scale, &amp);
          // The direct sums are exact at every lag; on the FFT method the
          // unbiased and local scalings enlarge rounding from the whole signals.
          const auto error = [&] {
            return plan.method() == xcorr_method_e::direct ? max_rel_error(out, want)
                                                           : max_amplified_error(out, want, amp);
          };
          {
            test::alloc_guard_t guard;
            REQUIRE(plan.correlate(x, y, out, scale).has_value());
            CHECK(guard.allocations() == 0);
          }
          CHECK(error() < TOL<S>);
          {
            test::alloc_guard_t guard;
            REQUIRE(plan.correlate_ref(x, out, scale).has_value());
            CHECK(guard.allocations() == 0);
          }
          CHECK(error() < TOL<S>);
        }
      }
    }
  }
}

TEMPLATE_TEST_CASE("Autocorrelation through the same span matches the definition", "[fft][xcorr]", float, double,
                   std::complex<float>, std::complex<double>)
{
  using S = TestType;
  std::mt19937 rng(77);
  for (const std::size_t n : {1u, 2u, 9u, 64u, 1000u, 3001u})
  {
    const auto x = random_signal<S>(n, rng);
    for (const auto& lags : {xcorr_lags(n, n, xcorr_mode_e::full), xcorr_lags_within(std::min<std::size_t>(n, 10)),
                             xcorr_lags_t{.first = 0, .count = n}})
    {
      for (const auto method : {xcorr_method_e::direct, xcorr_method_e::fft})
      {
        std::vector<S> out(lags.count);
        xcorr_plan_t<S> plan;
        REQUIRE(plan.configure(n, n, lags, method).has_value());
        REQUIRE(plan.correlate(x, x, out, xcorr_scale_e::coeff).has_value());
        CHECK(max_rel_error(out, reference_xcorr(x, x, lags, xcorr_scale_e::coeff)) < TOL<S>);
        // Lag 0 of a coefficient-scaled autocorrelation is 1.
        if (lags.first <= 0 && lags.last() >= 0)
        {
          CHECK(std::abs(to_cd(out[static_cast<std::size_t>(-lags.first)]) - 1.0) < TOL<S> * 10);
        }
      }
      std::vector<S> out1(lags.count);
      REQUIRE(autocorr<S>(x, out1, lags).has_value());
      CHECK(max_rel_error(out1, reference_xcorr(x, x, lags, xcorr_scale_e::none)) < TOL<S>);
    }
  }
}

TEMPLATE_TEST_CASE("Direct sums over a long overlap keep float accuracy", "[fft][xcorr]", float, std::complex<float>)
{
  // Each lag sums 200000 products. One running float sum per lag loses
  // about sqrt(n) epsilon of the total; the kernel sums in chunks instead.
  using S = TestType;
  constexpr std::size_t n = 200000;
  std::mt19937 rng(77);
  const auto x = random_signal<S>(n, rng);
  const auto y = random_signal<S>(n, rng);
  xcorr_plan_t<S> plan(n, n, xcorr_lags_within(4), xcorr_method_e::direct);
  REQUIRE(plan.method() == xcorr_method_e::direct);
  std::vector<S> out(plan.output_size());
  REQUIRE(plan.correlate(x, y, out));

  double peak = 0.0;
  double err = 0.0;
  for (std::size_t i = 0; i < out.size(); ++i)
  {
    const std::ptrdiff_t k = plan.lags().lag(i);
    std::complex<double> want{};
    for (std::size_t m = 0; m < n; ++m)
    {
      const auto j = static_cast<std::ptrdiff_t>(m) + k;
      if (j >= 0 && j < static_cast<std::ptrdiff_t>(n))
      {
        want += std::complex<double>(x[static_cast<std::size_t>(j)]) * std::conj(std::complex<double>(y[m]));
      }
    }
    peak = std::max(peak, std::abs(want));
    err = std::max(err, std::abs(std::complex<double>(out[i]) - want));
  }
  // Relative to the peak, as sigcpp-xcorr-vs-ref reports it: 0.5-1.2e-6
  // summed in chunks, 1e-5 as one running sum (x86, AVX2 and scalar).
  CHECK(peak > 0.0);
  CHECK(err / peak < 4e-6);
}

TEST_CASE("xcorr_plan_t picks the direct sums for short inputs and transforms for long ones", "[fft][xcorr]")
{
  // The crossover depends on the target; these are far enough either side
  // of it on every one measured.
  using cf = std::complex<float>;
  CHECK(xcorr_plan_t<float>(8, 4).method() == xcorr_method_e::direct);
  CHECK(xcorr_plan_t<float>(32, 4, xcorr_mode_e::valid).method() == xcorr_method_e::direct);
  CHECK(xcorr_plan_t<cf>(65536, 4096).method() == xcorr_method_e::fft);
  CHECK(xcorr_plan_t<double>(65536, 65536).method() == xcorr_method_e::fft);
  // A long x against a short reference is blocked rather than transformed whole.
  const xcorr_plan_t<cf> blocked(1 << 20, 1024, xcorr_mode_e::valid);
  CHECK(blocked.method() == xcorr_method_e::fft);
  CHECK(blocked.uses_blocks());
  CHECK(blocked.fft_size() < (1u << 20));
}

TEST_CASE("xcorr_plan_t rejects mismatched sizes and a missing reference", "[fft][xcorr]")
{
  xcorr_plan_t<float> plan(10, 4);
  std::vector<float> x(10), y(4), out(plan.output_size());
  std::vector<float> short_out(plan.output_size() - 1);
  std::vector<float> x9(9);
  CHECK(plan.correlate(x9, y, out).error() == error_e::invalid_size);
  CHECK(plan.correlate(x, y, short_out).error() == error_e::buffer_too_small);
  CHECK(plan.correlate_ref(x, out).error() == error_e::invalid_argument);
  CHECK(plan.correlate(x, y, out).has_value());
  CHECK(xcorr_plan_t<float>().configure(0, 4).error() == error_e::invalid_size);
  CHECK(sig::create<xcorr_plan_t<float>>(std::size_t{8}, std::size_t{3}).has_value());
}

TEST_CASE("xcorr_peak finds a delay and refines it between samples", "[fft][xcorr]")
{
  std::mt19937 rng(5);
  // A noise burst y, and x = y delayed by 137 samples inside more noise.
  const auto y = random_signal<std::complex<float>>(256, rng);
  auto x = random_signal<std::complex<float>>(4096, rng);
  for (auto& v : x)
  {
    v *= 0.3f;
  }
  const std::complex<float> gain = std::polar(2.0f, 0.7f);
  for (std::size_t i = 0; i < y.size(); ++i)
  {
    x[137 + i] += gain * y[i];
  }
  xcorr_plan_t<std::complex<float>> plan(x.size(), y.size(), xcorr_mode_e::full);
  std::vector<std::complex<float>> r(plan.output_size());
  REQUIRE(plan.correlate(x, y, r).has_value());
  const auto peak = xcorr_peak<std::complex<float>>(r, plan.lags().first);
  REQUIRE(peak.found);
  CHECK(peak.lag == 137);
  CHECK(std::abs(peak.delay - 137.0) <= 0.5);
  CHECK(std::abs(std::arg(peak.value) - 0.7f) < 0.05f);

  // Parabola through samples of a parabola recovers its vertex exactly.
  std::vector<double> p(9);
  for (std::size_t i = 0; i < p.size(); ++i)
  {
    const double t = static_cast<double>(i) - 4.3;
    p[i] = 10.0 - t * t;
  }
  const auto pk = xcorr_peak<double>(p, -4);
  CHECK(pk.lag == 0);
  CHECK_THAT(pk.delay, WithinAbs(0.3, 1e-12));
  CHECK_FALSE(xcorr_peak<double>(std::span<const double>{}).found);
}

TEMPLATE_TEST_CASE("gcc_phat_t finds the delay between coloured recordings", "[fft][xcorr][gcc]", float, double,
                   std::complex<float>)
{
  using S = TestType;
  std::mt19937 rng(9);
  const std::size_t n = 4000;
  // A strongly low-pass source: a plain correlation peak is broad, PHAT's is sharp.
  auto src = random_signal<S>(n + 200, rng);
  for (std::size_t i = 1; i < src.size(); ++i)
  {
    src[i] = static_cast<real_of_t<S>>(0.95) * src[i - 1] + src[i];
  }
  for (const std::ptrdiff_t delay : {-37, 0, 12, 95})
  {
    std::vector<S> x(n), y(n);
    for (std::size_t i = 0; i < n; ++i)
    {
      y[i] = src[i + 100];
      x[i] = static_cast<real_of_t<S>>(0.5) * src[static_cast<std::size_t>(static_cast<std::ptrdiff_t>(i + 100) - delay)];
    }
    gcc_phat_t<S> gcc(n, n, 150);
    const auto peak = gcc.estimate(x, y);
    REQUIRE(peak.has_value());
    CHECK(peak->lag == delay);
    CHECK(peak->magnitude > static_cast<real_of_t<S>>(0.5));
  }
}

TEMPLATE_TEST_CASE("matched_filter_t streams the correlation and peaks after latency()", "[fft][xcorr][matched]",
                   float, std::complex<float>)
{
  using S = TestType;
  std::mt19937 rng(21);
  const auto ref = random_signal<S>(100, rng);
  auto in = random_signal<S>(3000, rng);
  for (auto& v : in)
  {
    v *= static_cast<real_of_t<S>>(0.1);
  }
  const std::size_t at = 1234;
  for (std::size_t i = 0; i < ref.size(); ++i)
  {
    in[at + i] += ref[i];
  }
  matched_filter_t<S> mf(ref);
  REQUIRE(mf.valid());
  std::vector<S> out(in.size());
  // Odd chunk sizes, to cross the convolver's frames.
  std::size_t pos = 0;
  for (const std::size_t chunk : {1u, 7u, 300u, 999u, 1693u})
  {
    REQUIRE(mf.process(std::span<const S>{in.data() + pos, chunk}, std::span<S>{out.data() + pos, chunk}) == chunk);
    pos += chunk;
  }
  REQUIRE(pos == in.size());
  // Output n equals the correlation of the window ending at n.
  const auto want = reference_xcorr(in, ref, {.first = -static_cast<std::ptrdiff_t>(ref.size()) + 1, .count = in.size()},
                                    xcorr_scale_e::none);
  CHECK(max_rel_error(out, want) < 2e-5);
  const auto peak = xcorr_peak<S>(out);
  CHECK(peak.index == at + mf.latency());
}
