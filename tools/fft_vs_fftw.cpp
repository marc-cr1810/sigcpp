// fft_vs_fftw: sigcpp's complex FFT against FFTW over a length sweep, in float
// or double, one CSV row a length.
//
//   sigcpp-fft-vs-fftw [--float|--double] [--est-only] [--n N,N,...] [--min N] [--max N] [--ms MS] [--csv FILE]
//
// Without --n the sweep is every 7-smooth length to 1024, 7-smooth lengths
// spaced at least 6% apart above that (every power of two kept) up to --max,
// and a set of primes and lengths with a factor of 11, 13 or 17 to 97.
//
// Each length is timed forward, in-place-free (separate aligned input and
// output), as the best of five batches of about --ms milliseconds, sigcpp and
// FFTW alternating batch by batch so a clock change hits both. FFTW plans with
// ESTIMATE and, unless --est-only, MEASURE; the ratio column is FFTW's faster
// plan over sigcpp, so below 1 means FFTW is ahead. The error column is
// sigcpp's peak error against FFTW's output, relative to the peak magnitude.

#include <sig/sig.hpp>

#include <fftw3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace sig;

namespace
{

template <class T>
struct fftw_api;

template <>
struct fftw_api<float>
{
  using cpx = fftwf_complex;
  using plan = fftwf_plan;
  static auto alloc(std::size_t n) -> cpx* { return static_cast<cpx*>(fftwf_malloc(sizeof(cpx) * n)); }
  static auto free(cpx* p) -> void { fftwf_free(p); }
  static auto make(std::size_t n, cpx* in, cpx* out, unsigned flags) -> plan
  {
    return fftwf_plan_dft_1d(static_cast<int>(n), in, out, FFTW_FORWARD, flags);
  }
  static auto run(plan p) -> void { fftwf_execute(p); }
  static auto destroy(plan p) -> void { fftwf_destroy_plan(p); }
};

template <>
struct fftw_api<double>
{
  using cpx = fftw_complex;
  using plan = fftw_plan;
  static auto alloc(std::size_t n) -> cpx* { return static_cast<cpx*>(fftw_malloc(sizeof(cpx) * n)); }
  static auto free(cpx* p) -> void { fftw_free(p); }
  static auto make(std::size_t n, cpx* in, cpx* out, unsigned flags) -> plan
  {
    return fftw_plan_dft_1d(static_cast<int>(n), in, out, FFTW_FORWARD, flags);
  }
  static auto run(plan p) -> void { fftw_execute(p); }
  static auto destroy(plan p) -> void { fftw_destroy_plan(p); }
};

struct options_t
{
  bool is_double = false;
  bool est_only = false;
  std::size_t min_n = 2;
  std::size_t max_n = std::size_t{1} << 20;
  double batch_ms = 20.0;
  const char* csv = nullptr;
  std::vector<std::size_t> only;
};

auto smooth7(std::size_t n) -> bool
{
  for (const std::size_t p : {2U, 3U, 5U, 7U})
  {
    while (n % p == 0)
    {
      n /= p;
    }
  }
  return n == 1;
}

auto default_lengths(const options_t& opt) -> std::vector<std::size_t>
{
  std::vector<std::size_t> v;
  std::size_t last = 0;
  for (std::size_t n = 2; n <= opt.max_n; ++n)
  {
    if (!smooth7(n))
    {
      continue;
    }
    const bool pow2 = (n & (n - 1)) == 0;
    if (n <= 1024 || pow2 || static_cast<double>(n) >= static_cast<double>(last) * 1.06)
    {
      v.push_back(n);
      last = n;
    }
  }
  for (const std::size_t n : {11U,   13U,   17U,   19U,    23U,    31U,    61U,    97U,    101U,   127U,
                              251U,  509U,  1009U, 2039U,  4093U,  8191U,  16381U, 65521U, 88U,    176U,
                              352U,  1408U, 2156U, 1183U, 2816U,  5632U,  11264U, 4352U,  6528U,  9728U,
                              13312U, 26624U, 44352U, 61440U, 99000U, 123552U})
  {
    if (n <= opt.max_n)
    {
      v.push_back(n);
    }
  }
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  std::erase_if(v, [&](std::size_t n) { return n < opt.min_n; });
  return v;
}

template <class Fn>
auto iters_for(Fn&& fn, double ms_target) -> std::size_t
{
  using clock = std::chrono::steady_clock;
  std::size_t iters = 1;
  for (;;)
  {
    const auto t0 = clock::now();
    for (std::size_t i = 0; i < iters; ++i)
    {
      fn();
    }
    const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    if (ms >= ms_target / 4.0 || iters >= (std::size_t{1} << 24))
    {
      return std::max<std::size_t>(1, static_cast<std::size_t>(static_cast<double>(iters) * ms_target / std::max(ms, 1e-6)));
    }
    iters *= 4;
  }
}

template <class Fn>
auto batch_ns(Fn&& fn, std::size_t iters) -> double
{
  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();
  for (std::size_t i = 0; i < iters; ++i)
  {
    fn();
  }
  return std::chrono::duration<double, std::nano>(clock::now() - t0).count() / static_cast<double>(iters);
}

template <class T>
auto run(const options_t& opt) -> int
{
  using api = fftw_api<T>;
  std::FILE* csv = opt.csv != nullptr ? std::fopen(opt.csv, "w") : nullptr;
  if (opt.csv != nullptr && csv == nullptr)
  {
    std::fprintf(stderr, "cannot open %s\n", opt.csv);
    return 1;
  }
  const char* prec = opt.is_double ? "f64" : "f32";
  const char* head = "prec,n,sig_ns,est_ns,meas_ns,ratio,err\n";
  std::fputs(head, stdout);
  if (csv != nullptr)
  {
    std::fputs(head, csv);
  }

  const auto lengths = opt.only.empty() ? default_lengths(opt) : opt.only;
  std::size_t behind = 0;
  double worst = INFINITY;
  std::size_t worst_n = 0;
  for (const std::size_t n : lengths)
  {
    fft_plan_t<T> plan;
    if (!plan.configure(n))
    {
      std::printf("%s,%zu,configure failed\n", prec, n);
      continue;
    }
    aligned_buffer_t<std::complex<T>> in(n);
    aligned_buffer_t<std::complex<T>> out(n);
    prng_t rng(17);
    for (std::size_t i = 0; i < n; ++i)
    {
      in[i] = rng.complex_normal_unit<T>();
    }
    auto* fin = api::alloc(n);
    auto* fout = api::alloc(n);
    const auto load = [&]
    {
      for (std::size_t i = 0; i < n; ++i)
      {
        fin[i][0] = in[i].real();
        fin[i][1] = in[i].imag();
      }
    };

    typename api::plan pe = api::make(n, fin, fout, FFTW_ESTIMATE);
    typename api::plan pm = opt.est_only ? nullptr : api::make(n, fin, fout, FFTW_MEASURE);
    load();

    auto f_sig = [&] { (void)plan.forward(in.span(), out.span()); };
    auto f_est = [&] { api::run(pe); };
    auto f_meas = [&] { api::run(pm); };

    // Error against FFTW, from the estimate plan's output.
    f_sig();
    f_est();
    double peak = 0.0;
    double err = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
      const std::complex<double> r(fout[i][0], fout[i][1]);
      peak = std::max(peak, std::abs(r));
      err = std::max(err, std::abs(std::complex<double>(out[i]) - r));
    }
    err = peak > 0.0 ? err / peak : err;

    const std::size_t it_sig = iters_for(f_sig, opt.batch_ms);
    const std::size_t it_est = iters_for(f_est, opt.batch_ms);
    const std::size_t it_meas = opt.est_only ? 0 : iters_for(f_meas, opt.batch_ms);
    double t_sig = INFINITY;
    double t_est = INFINITY;
    double t_meas = INFINITY;
    for (int r = 0; r < 5; ++r)
    {
      t_sig = std::min(t_sig, batch_ns(f_sig, it_sig));
      t_est = std::min(t_est, batch_ns(f_est, it_est));
      if (!opt.est_only)
      {
        t_meas = std::min(t_meas, batch_ns(f_meas, it_meas));
      }
    }
    const double ratio = std::min(t_est, t_meas) / t_sig;
    if (ratio < 0.97)
    {
      ++behind;
    }
    if (ratio < worst)
    {
      worst = ratio;
      worst_n = n;
    }

    char line[256];
    std::snprintf(line, sizeof line, "%s,%zu,%.1f,%.1f,%.1f,%.4f,%.2e\n", prec, n, t_sig, t_est,
                  opt.est_only ? 0.0 : t_meas, ratio, err);
    std::fputs(line, stdout);
    std::fflush(stdout);
    if (csv != nullptr)
    {
      std::fputs(line, csv);
      std::fflush(csv);
    }

    api::destroy(pe);
    if (pm != nullptr)
    {
      api::destroy(pm);
    }
    api::free(fin);
    api::free(fout);
  }
  std::fprintf(stderr, "%s: %zu lengths, %zu more than 3%% behind FFTW, worst %.3f at %zu\n", prec, lengths.size(),
               behind, worst, worst_n);
  if (csv != nullptr)
  {
    std::fclose(csv);
  }
  return 0;
}

auto parse_list(const char* s) -> std::vector<std::size_t>
{
  std::vector<std::size_t> v;
  while (*s != '\0')
  {
    char* end = nullptr;
    v.push_back(std::strtoull(s, &end, 10));
    s = (*end == ',') ? end + 1 : end;
    if (end == s && *s != '\0')
    {
      break;
    }
  }
  return v;
}

} // namespace

auto main(int argc, char** argv) -> int
{
  options_t opt;
  for (int i = 1; i < argc; ++i)
  {
    const std::string a = argv[i];
    const bool has_next = i + 1 < argc;
    if (a == "--double")
    {
      opt.is_double = true;
    }
    else if (a == "--float")
    {
      opt.is_double = false;
    }
    else if (a == "--est-only")
    {
      opt.est_only = true;
    }
    else if (a == "--n" && has_next)
    {
      opt.only = parse_list(argv[++i]);
    }
    else if (a == "--min" && has_next)
    {
      opt.min_n = std::strtoull(argv[++i], nullptr, 10);
    }
    else if (a == "--max" && has_next)
    {
      opt.max_n = std::strtoull(argv[++i], nullptr, 10);
    }
    else if (a == "--ms" && has_next)
    {
      opt.batch_ms = std::strtod(argv[++i], nullptr);
    }
    else if (a == "--csv" && has_next)
    {
      opt.csv = argv[++i];
    }
    else
    {
      std::fprintf(stderr,
                   "usage: %s [--float|--double] [--est-only] [--n N,N,...] [--min N] [--max N] [--ms MS] [--csv FILE]\n",
                   argv[0]);
      return 2;
    }
  }
  return opt.is_double ? run<double>(opt) : run<float>(opt);
}
