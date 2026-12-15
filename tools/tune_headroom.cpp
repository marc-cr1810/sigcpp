// SPDX-License-Identifier: MIT
//
// sigcpp-tune-headroom: how much a per-machine tuning file could win.
//
// For every FFT length in the sweep it builds the plan the planner picks, then
// one plan per other route that can take the length (each two-pass split, the
// direct DFT, decimation in time, Stockham, Bluestein, the short kernels), checks
// each against a double-precision DFT, and times them all. The gap between the
// planner's route and the fastest correct one is what a tuning file choosing
// routes per machine could recover; where it is small everywhere, the built-in
// rules are already as good as tuning would make them.
//
//   sigcpp-tune-headroom [--arch NAME]... [--float|--double] [--max N]
//                        [--n N,N,...] [--ms MS] [--csv FILE]

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "sig/sig.hpp"

namespace sig::detail
{

enum class route_e : uint8_t
{
  small,
  twopass,
  direct,
  dit,
  stockham,
  bluestein,
  fourstep,
};

struct route_t
{
  route_e kind = route_e::dit;
  std::size_t n1 = 0;
  std::size_t n2 = 0;

  [[nodiscard]] auto label() const -> std::string
  {
    switch (kind)
    {
    case route_e::small:
      return "small";
    case route_e::twopass:
      return "tp" + std::to_string(n1) + "x" + std::to_string(n2);
    case route_e::direct:
      return "direct";
    case route_e::dit:
      return "dit";
    case route_e::stockham:
      return "stockham";
    case route_e::bluestein:
      return "bluestein";
    case route_e::fourstep:
      return "4step" + std::to_string(n1) + "x" + std::to_string(n2);
    }
    return "?";
  }

  [[nodiscard]] auto operator==(const route_t&) const -> bool = default;
};

template <class T>
struct fft_plan_probe<fft_plan_t<T>>
{
  using plan_t = fft_plan_t<T>;
  using mode_e = typename plan_t::mode_e;

  // The route a plan the planner built takes.
  static auto route_of(const plan_t& p) -> route_t
  {
    if (p.m_small && p.m_small_kernel != nullptr)
    {
      return {route_e::small};
    }
    switch (p.m_mode)
    {
    case mode_e::twopass:
      return {route_e::twopass, p.m_tp_n1, p.m_tp_n2};
    case mode_e::direct:
      return {route_e::direct};
    case mode_e::stockham_235:
      return {route_e::stockham};
    case mode_e::bluestein:
      return {route_e::bluestein};
    case mode_e::fourstep:
      return {route_e::fourstep, p.m_tp_n1, p.m_tp_n2};
    default:
      return {route_e::dit};
    }
  }

  // Every route the plan has code for at length n. Whether each gives the
  // right answer is checked by running it.
  static auto candidates(std::size_t n) -> std::vector<route_t>
  {
    std::vector<route_t> out;
    if (detail::fft_small::covers(n))
    {
      out.push_back({route_e::small});
    }
    if (n <= plan_t::TWOPASS_MAX_N)
    {
      // Every codelet length (4-19, 23) and the three only fixed splits have
      // (20, 32, 64), both orders; the kernel does nothing for a pair it has
      // no code for, which the check catches.
      static constexpr std::size_t CODELETS[] = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 32, 64};
      for (const std::size_t a : CODELETS)
      {
        if (n % a == 0)
        {
          const std::size_t b = n / a;
          if (std::find(std::begin(CODELETS), std::end(CODELETS), b) != std::end(CODELETS))
          {
            out.push_back({route_e::twopass, a, b});
          }
        }
      }
    }
    if (n >= 3 && n <= plan_t::DIRECT_MAX_N)
    {
      out.push_back({route_e::direct});
    }
    if (n >= 2 && detail::fft_dit::make_layout(n).first_radix != 0)
    {
      out.push_back({route_e::dit});
    }
    if (n >= 2 && plan_t::stockham_covers(n))
    {
      out.push_back({route_e::stockham});
    }
    // Four steps, from 4096 points: the splits n1 x n2 nearest the square
    // root whose sides the Stockham stages cover, at most four of them.
    if (n >= 4096)
    {
      std::vector<std::size_t> divs;
      for (std::size_t d = 16; d * d <= n * 16 && d <= n / 16; ++d)
      {
        if (n % d == 0 && plan_t::stockham_covers(d) && plan_t::stockham_covers(n / d))
        {
          divs.push_back(d);
        }
      }
      const double root = std::sqrt(static_cast<double>(n));
      std::sort(divs.begin(), divs.end(), [&](std::size_t x, std::size_t y)
                { return std::abs(std::log(static_cast<double>(x) / root)) < std::abs(std::log(static_cast<double>(y) / root)); });
      for (std::size_t i = 0; i < divs.size() && i < 4; ++i)
      {
        out.push_back({route_e::fourstep, divs[i], n / divs[i]});
      }
    }
    if (n >= 2)
    {
      out.push_back({route_e::bluestein});
    }
    return out;
  }

  // Builds `p` on route r, past the planner.
  static auto force(plan_t& p, std::size_t n, const route_t& r) -> bool
  {
    if (!p.configure(n))
    {
      return false;
    }
    if (r.kind == route_e::small)
    {
      return p.m_small && p.m_small_kernel != nullptr;
    }
    p.m_valid = false;
    p.m_small = false;
    p.m_small_kernel = nullptr;
    p.m_scratch_needed = 0;
    p.m_stage_len = 0;
    switch (r.kind)
    {
    case route_e::twopass:
      return p.init_twopass(r.n1, r.n2).has_value();
    case route_e::direct:
      return p.init_direct(n).has_value();
    case route_e::dit:
      return p.init_dit(n).has_value();
    case route_e::stockham:
      return p.init_stockham_235(n).has_value();
    case route_e::bluestein:
      return p.init_bluestein(n).has_value();
    case route_e::fourstep:
      return p.init_fourstep(r.n1, r.n2).has_value();
    default:
      return false;
    }
  }
};

} // namespace sig::detail

namespace
{

using namespace sig;
using detail::route_e;
using detail::route_t;

struct options_t
{
  std::vector<simd::arch_e> archs;
  bool do_float = true;
  bool do_double = true;
  std::size_t max_n = 1024;
  double batch_ms = 1.0;
  std::size_t pad = 0; // --pad: bytes allocated before each plan, to move its tables
  int reps = 5;
  const char* csv = nullptr;
  std::vector<std::size_t> only; // --n: these lengths instead of the sweep
};

// The lengths beyond the dense sweep: the long transforms radio work uses.
constexpr std::size_t LONG_LENGTHS[] = {1152, 1200, 1280, 1536, 1920, 2048, 2400, 3072, 4096, 6144, 8192};

// Lengths worth naming in the summary whatever their gap.
constexpr std::size_t COMMON[] = {64, 128, 256, 512, 1024, 2048, 4096, 8192, 12, 24, 48, 96, 192, 384, 768, 1536,
                                  72, 144, 288, 576, 1152, 300, 600, 900, 1200, 160, 320, 640, 1280};

struct row_t
{
  std::size_t n = 0;
  route_t def;
  double def_ns = 0.0;
  route_t best;
  double best_ns = 0.0;
  std::size_t routes = 0; // correct routes timed
  std::string all;        // label=ns for every route
};

volatile double g_sink = 0.0;

template <class T>
auto reference_dft(const std::vector<std::complex<T>>& in) -> std::vector<std::complex<double>>
{
  const std::size_t n = in.size();
  std::vector<std::complex<double>> w(n);
  for (std::size_t k = 0; k < n; ++k)
  {
    const double a = -2.0 * 3.14159265358979323846 * static_cast<double>(k) / static_cast<double>(n);
    w[k] = {std::cos(a), std::sin(a)};
  }
  // Past 4096 points the O(n^2) sum takes minutes on a slow core: a double
  // transform, at ~1e-16, is as good a reference for a float or double route.
  if (n > 4096)
  {
    std::vector<std::complex<double>> src(in.begin(), in.end());
    std::vector<std::complex<double>> res(n);
    fft_plan_t<double> ref_plan(n);
    (void)ref_plan.forward(src, res, fft_norm_e::none);
    return res;
  }
  std::vector<std::complex<double>> out(n);
  for (std::size_t k = 0; k < n; ++k)
  {
    std::complex<double> acc{};
    std::size_t idx = 0;
    for (std::size_t j = 0; j < n; ++j)
    {
      acc += std::complex<double>(in[j]) * w[idx];
      idx += k;
      if (idx >= n)
      {
        idx -= n;
      }
    }
    out[k] = acc;
  }
  return out;
}

template <class T>
auto max_rel_error(std::span<const std::complex<T>> got, const std::vector<std::complex<double>>& ref) -> double
{
  double peak = 0.0;
  double err = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i)
  {
    peak = std::max(peak, std::abs(ref[i]));
    const double e = std::abs(std::complex<double>(got[i]) - ref[i]);
    err = std::isfinite(e) ? std::max(err, e) : INFINITY;
  }
  return peak > 0.0 ? err / peak : err;
}

// Nanoseconds a forward transform, best of `reps` batches of about batch_ms.
template <class T>
auto time_plan(fft_plan_t<T>& plan, aligned_buffer_t<std::complex<T>>& in, aligned_buffer_t<std::complex<T>>& out,
               const options_t& opt) -> double
{
  using clock = std::chrono::steady_clock;
  auto run = [&](std::size_t iters)
  {
    for (std::size_t i = 0; i < iters; ++i)
    {
      (void)plan.forward(in.span(), out.span());
    }
    g_sink = g_sink + static_cast<double>(out[1].real());
  };
  run(4);
  std::size_t iters = 1;
  for (;;)
  {
    const auto t0 = clock::now();
    run(iters);
    const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    if (ms >= opt.batch_ms / 4.0 || iters >= (std::size_t{1} << 24))
    {
      iters = std::max<std::size_t>(1, static_cast<std::size_t>(static_cast<double>(iters) * opt.batch_ms / std::max(ms, 1e-6)));
      break;
    }
    iters *= 4;
  }
  double best = INFINITY;
  for (int r = 0; r < opt.reps; ++r)
  {
    const auto t0 = clock::now();
    run(iters);
    const double ns = std::chrono::duration<double, std::nano>(clock::now() - t0).count() / static_cast<double>(iters);
    best = std::min(best, ns);
  }
  return best;
}

template <class T>
auto sweep(simd::arch_e arch, const options_t& opt, std::FILE* csv) -> std::vector<row_t>
{
  using probe = detail::fft_plan_probe<fft_plan_t<T>>;
  const double tol = std::is_same_v<T, float> ? 1e-3 : 1e-9;
  const char* prec = std::is_same_v<T, float> ? "f32" : "f64";

  std::vector<std::size_t> lengths = opt.only;
  if (lengths.empty())
  {
    for (std::size_t n = 2; n <= opt.max_n; ++n)
    {
      lengths.push_back(n);
    }
    for (const std::size_t n : LONG_LENGTHS)
    {
      if (n > opt.max_n)
      {
        lengths.push_back(n);
      }
    }
  }

  std::mt19937 rng(12345);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::vector<row_t> rows;
  for (const std::size_t n : lengths)
  {
    std::vector<std::complex<T>> src(n);
    for (auto& v : src)
    {
      v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
    }
    const auto ref = reference_dft(src);
    aligned_buffer_t<std::complex<T>> in(n);
    aligned_buffer_t<std::complex<T>> out(n);
    std::copy(src.begin(), src.end(), in.data());

    fft_plan_t<T> def_plan;
    if (!def_plan.configure(n))
    {
      continue;
    }
    row_t row;
    row.n = n;
    row.def = probe::route_of(def_plan);
    row.best_ns = INFINITY;
    row.def_ns = INFINITY;

    for (const route_t& r : probe::candidates(n))
    {
      std::vector<char> pad(opt.pad, 1);
      fft_plan_t<T> plan;
      if (!probe::force(plan, n, r))
      {
        continue;
      }
      std::fill(out.data(), out.data() + n, std::complex<T>(T(1e30), T(-1e30)));
      (void)plan.forward(in.span(), out.span());
      if (max_rel_error<T>(std::span<const std::complex<T>>(out.data(), n), ref) > tol)
      {
        continue;
      }
      const double ns = time_plan(plan, in, out, opt);
      ++row.routes;
      row.all += (row.all.empty() ? "" : " ") + r.label() + "=" + std::to_string(static_cast<long>(ns + 0.5));
      if (r == row.def)
      {
        row.def_ns = ns;
      }
      if (ns < row.best_ns)
      {
        row.best_ns = ns;
        row.best = r;
      }
    }
    if (!std::isfinite(row.def_ns))
    {
      // The planner's route was not among the candidates or failed the check.
      row.def_ns = time_plan(def_plan, in, out, opt);
      row.all += " default(" + row.def.label() + ")=" + std::to_string(static_cast<long>(row.def_ns + 0.5));
    }
    // Re-time a large gap: noise on one route should not count as headroom.
    if (row.best_ns < row.def_ns * 0.95 && !(row.best == row.def))
    {
      fft_plan_t<T> best_plan;
      (void)probe::force(best_plan, n, row.best);
      for (int k = 0; k < 2; ++k)
      {
        row.def_ns = std::min(row.def_ns, time_plan(def_plan, in, out, opt));
        row.best_ns = std::min(row.best_ns, time_plan(best_plan, in, out, opt));
      }
      if (row.def_ns <= row.best_ns)
      {
        row.best = row.def;
        row.best_ns = row.def_ns;
      }
    }
    if (csv != nullptr)
    {
      std::fprintf(csv, "%s,%s,%zu,%s,%.1f,%s,%.1f,%.4f,%zu,%s\n", std::string(simd::to_string(arch)).c_str(), prec, n,
                   row.def.label().c_str(), row.def_ns, row.best.label().c_str(), row.best_ns, row.def_ns / row.best_ns,
                   row.routes, row.all.c_str());
      std::fflush(csv);
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

auto summarise(simd::arch_e arch, const char* prec, const std::vector<row_t>& rows) -> void
{
  std::size_t choice = 0;
  std::size_t gap5 = 0;
  std::size_t gap10 = 0;
  std::size_t gap25 = 0;
  double log_sum = 0.0;
  double log_sum_gap = 0.0;
  for (const auto& r : rows)
  {
    if (r.routes < 2)
    {
      continue;
    }
    ++choice;
    const double g = r.def_ns / r.best_ns;
    log_sum += std::log(g);
    gap5 += g > 1.05 ? 1 : 0;
    gap10 += g > 1.10 ? 1 : 0;
    gap25 += g > 1.25 ? 1 : 0;
    if (g > 1.05)
    {
      log_sum_gap += std::log(g);
    }
  }
  std::printf("\n== %s %s: %zu lengths, %zu with more than one correct route\n", std::string(simd::to_string(arch)).c_str(),
              prec, rows.size(), choice);
  if (choice == 0)
  {
    return;
  }
  std::printf("   default within 5%% of best: %zu (%.1f%%); 5-10%% slower: %zu; 10-25%%: %zu; >25%%: %zu\n", choice - gap5,
              100.0 * static_cast<double>(choice - gap5) / static_cast<double>(choice), gap5 - gap10, gap10 - gap25, gap25);
  std::printf("   geomean default/best over all: %.3fx; over the >5%% ones: %.3fx\n",
              std::exp(log_sum / static_cast<double>(choice)),
              gap5 > 0 ? std::exp(log_sum_gap / static_cast<double>(gap5)) : 1.0);

  std::vector<const row_t*> worst;
  for (const auto& r : rows)
  {
    if (r.routes >= 2 && r.def_ns > r.best_ns * 1.05)
    {
      worst.push_back(&r);
    }
  }
  std::sort(worst.begin(), worst.end(),
            [](const row_t* a, const row_t* b) { return a->def_ns / a->best_ns > b->def_ns / b->best_ns; });
  std::printf("   largest gaps:\n     %6s  %-10s %10s   %-10s %10s  %6s\n", "n", "default", "ns", "best", "ns", "gap");
  for (std::size_t i = 0; i < std::min<std::size_t>(20, worst.size()); ++i)
  {
    const auto& r = *worst[i];
    std::printf("     %6zu  %-10s %10.1f   %-10s %10.1f  %5.2fx\n", r.n, r.def.label().c_str(), r.def_ns,
                r.best.label().c_str(), r.best_ns, r.def_ns / r.best_ns);
  }
  std::printf("   common lengths:\n");
  for (const std::size_t n : COMMON)
  {
    for (const auto& r : rows)
    {
      if (r.n == n)
      {
        std::printf("     %6zu  %-10s %10.1f   %-10s %10.1f  %5.2fx\n", r.n, r.def.label().c_str(), r.def_ns,
                    r.best.label().c_str(), r.best_ns, r.def_ns / r.best_ns);
      }
    }
  }
}

auto parse(int argc, char** argv, options_t& opt) -> bool
{
  for (int i = 1; i < argc; ++i)
  {
    const std::string_view a = argv[i];
    auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
    if (a == "--arch")
    {
      const char* v = next();
      bool found = false;
      for (const auto arch : simd::supported_archs())
      {
        if (v != nullptr && simd::to_string(arch) == v)
        {
          opt.archs.push_back(arch);
          found = true;
        }
      }
      if (!found)
      {
        std::fprintf(stderr, "unsupported arch: %s\n", v != nullptr ? v : "(none)");
        return false;
      }
    }
    else if (a == "--float")
    {
      opt.do_double = false;
    }
    else if (a == "--double")
    {
      opt.do_float = false;
    }
    else if (a == "--max")
    {
      const char* v = next();
      opt.max_n = v != nullptr ? std::strtoul(v, nullptr, 10) : opt.max_n;
    }
    else if (a == "--ms")
    {
      const char* v = next();
      opt.batch_ms = v != nullptr ? std::strtod(v, nullptr) : opt.batch_ms;
    }
    else if (a == "--csv")
    {
      opt.csv = next();
    }
    else if (a == "--pad")
    {
      const char* v = next();
      opt.pad = v != nullptr ? std::strtoul(v, nullptr, 10) : 0;
    }
    else if (a == "--n")
    {
      // Comma-separated lengths.
      for (const char* v = next(); v != nullptr && *v != '\0';)
      {
        char* end = nullptr;
        const unsigned long n = std::strtoul(v, &end, 10);
        if (end == v)
        {
          break;
        }
        opt.only.push_back(n);
        v = *end == ',' ? end + 1 : end;
      }
    }
    else
    {
      std::fprintf(stderr, "usage: %s [--arch NAME]... [--float|--double] [--max N] [--n N,N,...] [--ms MS] [--csv FILE]\n", argv[0]);
      return false;
    }
  }
  if (opt.archs.empty())
  {
    for (const auto arch : simd::supported_archs())
    {
      opt.archs.push_back(arch);
    }
  }
  return true;
}

} // namespace

auto main(int argc, char** argv) -> int
{
  options_t opt;
  if (!parse(argc, argv, opt))
  {
    return 2;
  }
  std::FILE* csv = nullptr;
  if (opt.csv != nullptr)
  {
    csv = std::fopen(opt.csv, "w");
    if (csv == nullptr)
    {
      std::perror(opt.csv);
      return 1;
    }
    std::fprintf(csv, "arch,prec,n,default,default_ns,best,best_ns,gap,routes,all_ns\n");
  }
  for (const auto arch : opt.archs)
  {
    // Planned on the target it runs on, as a process there would plan.
    (void)simd::select_arch(arch);
    if (opt.do_float)
    {
      summarise(arch, "f32", sweep<float>(arch, opt, csv));
    }
    if (opt.do_double)
    {
      summarise(arch, "f64", sweep<double>(arch, opt, csv));
    }
    std::fflush(stdout);
  }
  (void)simd::reset_arch();
  if (csv != nullptr)
  {
    std::fclose(csv);
  }
  return 0;
}
