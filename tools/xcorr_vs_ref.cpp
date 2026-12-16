// xcorr_vs_ref: sigcpp's cross-correlation against the same correlation built
// from FFTW, from pocketfft (the FFT engine under SciPy and NumPy) and from
// liquid-dsp's dot products, one CSV row per case.
//
//   sigcpp-xcorr-vs-ref [--type f32r,f32c,f64r,f64c] [--set quick|full] [--ms MS] [--est-only] [--csv FILE]
//
// Cases:
//   full    r[k] of two n-sample signals over every lag (SciPy mode="full")
//   auto    autocorrelation of one n-sample signal over every lag
//   maxlag  lags -L ... L of two n-sample signals (MATLAB xcorr(x, y, L))
//   valid   a short y slid along a long x (SciPy mode="valid"): template matching
//   ref     as valid, with y transformed once beforehand (sigcpp set_reference)
//
// What each column times, every one producing the same output into a caller's
// buffer, with all planning and allocation done beforehand:
//
//   sig     sigcpp xcorr_plan_t::correlate (or correlate_ref for "ref"),
//           whatever method its planner picked (the method column).
//   fftw    the fastest of these, each tried and timed, plans made with
//           FFTW_MEASURE (FFTW_ESTIMATE with --est-only):
//             one transform of the smallest length that holds every requested
//             lag without wrap-around (the same bound sigcpp uses), at the
//             next even 5-smooth length and the next power of two;
//             overlap-save blocks of every power of two from 2 ny below that.
//           Real inputs use FFTW's real-input transforms. For "auto" one
//           forward transform; for "ref" y's spectrum is computed beforehand.
//           The fftw_how column says which won.
//   pocket  pocketfft, as scipy.signal.correlate(method="fft") does it: one
//           transform of next 5-smooth length >= nx + ny - 1, the full
//           correlation, then the requested lags cut out. Plans cached.
//   liquid  liquid-dsp dotprod objects, one call per lag (valid and ref only,
//           where every lag has the same length; float only).
//
// Each is timed as the best of five batches of about --ms milliseconds, the
// implementations alternating batch by batch. ratio = best reference / sig,
// so below 1 means a reference is ahead. err is sigcpp's largest deviation
// from FFTW's double-precision result, relative to the peak magnitude.

#include <sig/sig.hpp>

#include <fftw3.h>

#if SIGCPP_HAVE_POCKETFFT
#define POCKETFFT_CACHE_SIZE 16
#define POCKETFFT_NO_MULTITHREADING
#include "pocketfft_hdronly.h"
#endif

#if SIGCPP_HAVE_LIQUID
#include <liquid/liquid.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace sig;

namespace
{

struct options_t
{
  std::vector<std::string> types{"f32r", "f32c", "f64r", "f64c"};
  bool full_set = false;
  bool est_only = false;
  double batch_ms = 10.0;
  const char* csv = nullptr;
  bool tune = false;
};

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

// Best of five batches for each function, interleaved.
auto time_all(std::vector<std::function<void()>>& fns, double ms) -> std::vector<double>
{
  std::vector<std::size_t> iters;
  for (auto& f : fns)
  {
    iters.push_back(iters_for(f, ms));
  }
  std::vector<double> best(fns.size(), INFINITY);
  for (int round = 0; round < 5; ++round)
  {
    for (std::size_t i = 0; i < fns.size(); ++i)
    {
      best[i] = std::min(best[i], batch_ns(fns[i], iters[i]));
    }
  }
  return best;
}

// ---- FFTW, templated on the sample type ----------------------------------

template <class T>
struct fftw_api;

template <>
struct fftw_api<float>
{
  using cpx = fftwf_complex;
  using plan = fftwf_plan;
  static auto alloc_r(std::size_t n) -> float* { return static_cast<float*>(fftwf_malloc(sizeof(float) * n)); }
  static auto alloc_c(std::size_t n) -> cpx* { return static_cast<cpx*>(fftwf_malloc(sizeof(cpx) * n)); }
  static auto free(void* p) -> void { fftwf_free(p); }
  static auto c2c(std::size_t n, cpx* in, cpx* out, int sign, unsigned f) -> plan
  {
    return fftwf_plan_dft_1d(static_cast<int>(n), in, out, sign, f);
  }
  static auto r2c(std::size_t n, float* in, cpx* out, unsigned f) -> plan
  {
    return fftwf_plan_dft_r2c_1d(static_cast<int>(n), in, out, f);
  }
  static auto c2r(std::size_t n, cpx* in, float* out, unsigned f) -> plan
  {
    return fftwf_plan_dft_c2r_1d(static_cast<int>(n), in, out, f);
  }
  static auto run(plan p) -> void { fftwf_execute(p); }
  static auto destroy(plan p) -> void { fftwf_destroy_plan(p); }
};

template <>
struct fftw_api<double>
{
  using cpx = fftw_complex;
  using plan = fftw_plan;
  static auto alloc_r(std::size_t n) -> double* { return static_cast<double*>(fftw_malloc(sizeof(double) * n)); }
  static auto alloc_c(std::size_t n) -> cpx* { return static_cast<cpx*>(fftw_malloc(sizeof(cpx) * n)); }
  static auto free(void* p) -> void { fftw_free(p); }
  static auto c2c(std::size_t n, cpx* in, cpx* out, int sign, unsigned f) -> plan
  {
    return fftw_plan_dft_1d(static_cast<int>(n), in, out, sign, f);
  }
  static auto r2c(std::size_t n, double* in, cpx* out, unsigned f) -> plan
  {
    return fftw_plan_dft_r2c_1d(static_cast<int>(n), in, out, f);
  }
  static auto c2r(std::size_t n, cpx* in, double* out, unsigned f) -> plan
  {
    return fftw_plan_dft_c2r_1d(static_cast<int>(n), in, out, f);
  }
  static auto run(plan p) -> void { fftw_execute(p); }
  static auto destroy(plan p) -> void { fftw_destroy_plan(p); }
};

struct problem_t
{
  std::size_t nx = 0;
  std::size_t ny = 0;
  xcorr_lags_t lags{};
  bool autocorr = false;
  bool cached_ref = false;
};

// Requested lags clipped to the ones with overlap; outputs outside are zero.
struct clip_t
{
  std::ptrdiff_t lo;
  std::ptrdiff_t hi;
  std::size_t lead; // outputs before lo
};

auto clip(const problem_t& p) -> clip_t
{
  const auto sx = static_cast<std::ptrdiff_t>(p.nx);
  const auto sy = static_cast<std::ptrdiff_t>(p.ny);
  const std::ptrdiff_t lo = std::max(p.lags.first, -(sy - 1));
  const std::ptrdiff_t hi = std::min(p.lags.last(), sx - 1);
  return {lo, hi, static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, lo - p.lags.first))};
}

// The correlation with FFTW: one transform of length n (blocks == false), or
// overlap-save blocks of length n.
template <class S>
class fftw_corr_t
{
public:
  using T = real_of_t<S>;
  using api = fftw_api<T>;
  using cpx = typename api::cpx;
  static constexpr bool is_complex = complex_sample_c<S>;

  fftw_corr_t(const problem_t& p, std::size_t n, bool blocks, unsigned flags) : m_p(p), m_n(n), m_blocks(blocks)
  {
    m_bins = is_complex ? n : n / 2 + 1;
    m_t = api::alloc_c(n); // big enough for either
    m_spec = api::alloc_c(m_bins);
    m_yspec = api::alloc_c(m_bins);
    if constexpr (is_complex)
    {
      m_fwd = api::c2c(n, m_t, m_spec, FFTW_FORWARD, flags);
      m_fwd_y = api::c2c(n, m_t, m_yspec, FFTW_FORWARD, flags);
      m_inv = api::c2c(n, m_spec, m_t, FFTW_BACKWARD, flags);
    }
    else
    {
      auto* tr = reinterpret_cast<T*>(m_t);
      m_fwd = api::r2c(n, tr, m_spec, flags);
      m_fwd_y = api::r2c(n, tr, m_yspec, flags);
      m_inv = api::c2r(n, m_spec, tr, flags);
    }
  }

  ~fftw_corr_t()
  {
    api::destroy(m_fwd);
    api::destroy(m_fwd_y);
    api::destroy(m_inv);
    api::free(m_t);
    api::free(m_spec);
    api::free(m_yspec);
  }

  fftw_corr_t(const fftw_corr_t&) = delete;
  auto operator=(const fftw_corr_t&) -> fftw_corr_t& = delete;

  auto set_reference(const S* y) -> void
  {
    reference(y);
  }

  auto run(const S* x, const S* y, S* out) -> void
  {
    const auto c = clip(m_p);
    std::fill_n(out, m_p.lags.count, S{});
    if (c.lo > c.hi)
    {
      return;
    }
    S* dst = out + c.lead;
    if (!m_p.cached_ref && !m_p.autocorr)
    {
      reference(y);
    }
    if (!m_blocks)
    {
      load(x, 0, static_cast<std::ptrdiff_t>(m_p.nx));
      api::run(m_fwd);
      if (m_p.autocorr)
      {
        const T inv = T{1} / static_cast<T>(m_n);
        for (std::size_t k = 0; k < m_bins; ++k)
        {
          const T re = m_spec[k][0];
          const T im = m_spec[k][1];
          m_spec[k][0] = (re * re + im * im) * inv;
          m_spec[k][1] = 0;
        }
      }
      else
      {
        mul();
      }
      api::run(m_inv);
      const auto n = static_cast<std::ptrdiff_t>(m_n);
      for (std::ptrdiff_t k = c.lo; k <= c.hi; ++k)
      {
        *dst++ = at(k < 0 ? k + n : k);
      }
      return;
    }
    const auto sy = static_cast<std::ptrdiff_t>(m_p.ny);
    const std::size_t step = m_n - m_p.ny + 1;
    std::ptrdiff_t i0 = c.lo + sy - 1;
    const std::ptrdiff_t i_end = c.hi + sy;
    while (i0 < i_end)
    {
      const auto cnt = static_cast<std::size_t>(std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(step), i_end - i0));
      const std::ptrdiff_t j0 = i0 - (sy - 1);
      load(x, j0, static_cast<std::ptrdiff_t>(m_p.nx));
      api::run(m_fwd);
      mul();
      api::run(m_inv);
      for (std::size_t q = 0; q < cnt; ++q)
      {
        *dst++ = at(static_cast<std::ptrdiff_t>(m_p.ny - 1 + q));
      }
      i0 += static_cast<std::ptrdiff_t>(cnt);
    }
  }

private:
  auto at(std::ptrdiff_t i) const -> S
  {
    if constexpr (is_complex)
    {
      return {m_t[i][0], m_t[i][1]};
    }
    else
    {
      return reinterpret_cast<const T*>(m_t)[i];
    }
  }

  // t[p] = v[j0 + p], zero outside [0, nv).
  auto load(const S* v, std::ptrdiff_t j0, std::ptrdiff_t nv) -> void
  {
    if constexpr (is_complex)
    {
      auto* t = reinterpret_cast<S*>(m_t);
      for (std::ptrdiff_t q = 0; q < static_cast<std::ptrdiff_t>(m_n); ++q)
      {
        const std::ptrdiff_t j = j0 + q;
        t[q] = (j >= 0 && j < nv) ? v[j] : S{};
      }
    }
    else
    {
      auto* t = reinterpret_cast<T*>(m_t);
      const std::ptrdiff_t a = std::clamp<std::ptrdiff_t>(-j0, 0, static_cast<std::ptrdiff_t>(m_n));
      const std::ptrdiff_t b = std::clamp<std::ptrdiff_t>(nv - j0, a, static_cast<std::ptrdiff_t>(m_n));
      std::fill(t, t + a, T{});
      std::copy(v + j0 + a, v + j0 + b, t + a);
      std::fill(t + b, t + m_n, T{});
    }
  }

  // The multiplier, scaled by 1 / n: conj(Y) for one transform, the
  // transform of conj(y) reversed for blocks.
  auto reference(const S* y) -> void
  {
    if (!m_blocks)
    {
      load(y, 0, static_cast<std::ptrdiff_t>(m_p.ny));
    }
    else
    {
      std::vector<S> r(m_p.ny);
      for (std::size_t m = 0; m < m_p.ny; ++m)
      {
        if constexpr (is_complex)
        {
          r[m] = std::conj(y[m_p.ny - 1 - m]);
        }
        else
        {
          r[m] = y[m_p.ny - 1 - m];
        }
      }
      load(r.data(), 0, static_cast<std::ptrdiff_t>(m_p.ny));
    }
    api::run(m_fwd_y);
    const T inv = T{1} / static_cast<T>(m_n);
    const T sign = m_blocks ? T{1} : T{-1};
    for (std::size_t k = 0; k < m_bins; ++k)
    {
      m_yspec[k][0] *= inv;
      m_yspec[k][1] *= sign * inv;
    }
  }

  auto mul() -> void
  {
    for (std::size_t k = 0; k < m_bins; ++k)
    {
      const T ar = m_spec[k][0], ai = m_spec[k][1], br = m_yspec[k][0], bi = m_yspec[k][1];
      m_spec[k][0] = ar * br - ai * bi;
      m_spec[k][1] = ar * bi + ai * br;
    }
  }

  problem_t m_p;
  std::size_t m_n;
  bool m_blocks;
  std::size_t m_bins = 0;
  cpx* m_t = nullptr;
  cpx* m_spec = nullptr;
  cpx* m_yspec = nullptr;
  typename api::plan m_fwd{};
  typename api::plan m_fwd_y{};
  typename api::plan m_inv{};
};

#if SIGCPP_HAVE_POCKETFFT
// scipy.signal.correlate(method="fft"): the full correlation by one transform
// of next_fast_len(nx + ny - 1), then the requested lags cut out of it.
template <class S>
class pocket_corr_t
{
public:
  using T = real_of_t<S>;
  static constexpr bool is_complex = complex_sample_c<S>;

  explicit pocket_corr_t(const problem_t& p) : m_p(p)
  {
    m_n = next_fast_fft_size(p.nx + p.ny - 1);
    m_bins = is_complex ? m_n : m_n / 2 + 1;
    m_a.resize(m_n);
    m_b.resize(m_n);
    m_sa.resize(m_bins);
    m_sb.resize(m_bins);
    m_full.resize(m_n);
  }

  auto run(const S* x, const S* y, S* out) -> void
  {
    std::fill(m_a.begin(), m_a.end(), S{});
    std::copy(x, x + m_p.nx, m_a.begin());
    fwd(m_a, m_sa);
    if (!m_p.autocorr)
    {
      // correlate(x, y) is convolve(x, conj(y) reversed)
      std::fill(m_b.begin(), m_b.end(), S{});
      for (std::size_t m = 0; m < m_p.ny; ++m)
      {
        if constexpr (is_complex)
        {
          m_b[m] = std::conj(y[m_p.ny - 1 - m]);
        }
        else
        {
          m_b[m] = y[m_p.ny - 1 - m];
        }
      }
      fwd(m_b, m_sb);
      for (std::size_t k = 0; k < m_bins; ++k)
      {
        m_sa[k] *= m_sb[k];
      }
    }
    else
    {
      for (std::size_t k = 0; k < m_bins; ++k)
      {
        m_sa[k] = std::norm(m_sa[k]);
      }
    }
    inv(m_sa, m_full);
    // full output index i = k + ny - 1 (for autocorr the product is |X|^2 and
    // lag k sits at k mod n)
    const auto sy = static_cast<std::ptrdiff_t>(m_p.ny);
    const auto n = static_cast<std::ptrdiff_t>(m_n);
    const auto full = static_cast<std::ptrdiff_t>(m_p.nx + m_p.ny - 1);
    for (std::size_t i = 0; i < m_p.lags.count; ++i)
    {
      const std::ptrdiff_t k = m_p.lags.lag(i);
      if (m_p.autocorr)
      {
        out[i] = (k <= -sy || k >= static_cast<std::ptrdiff_t>(m_p.nx)) ? S{} : m_full[static_cast<std::size_t>((k + n) % n)];
      }
      else
      {
        const std::ptrdiff_t idx = k + sy - 1;
        out[i] = (idx < 0 || idx >= full) ? S{} : m_full[static_cast<std::size_t>(idx)];
      }
    }
  }

private:
  auto fwd(const std::vector<S>& in, std::vector<std::complex<T>>& out) -> void
  {
    const pocketfft::shape_t shape{m_n};
    if constexpr (is_complex)
    {
      const pocketfft::stride_t st{static_cast<std::ptrdiff_t>(sizeof(S))};
      pocketfft::c2c(shape, st, st, {0}, pocketfft::FORWARD, in.data(), out.data(), T{1});
    }
    else
    {
      pocketfft::r2c(shape, {static_cast<std::ptrdiff_t>(sizeof(T))},
                     {static_cast<std::ptrdiff_t>(sizeof(std::complex<T>))}, 0, pocketfft::FORWARD, in.data(),
                     out.data(), T{1});
    }
  }

  auto inv(const std::vector<std::complex<T>>& in, std::vector<S>& out) -> void
  {
    const pocketfft::shape_t shape{m_n};
    const T f = T{1} / static_cast<T>(m_n);
    if constexpr (is_complex)
    {
      const pocketfft::stride_t st{static_cast<std::ptrdiff_t>(sizeof(S))};
      pocketfft::c2c(shape, st, st, {0}, pocketfft::BACKWARD, in.data(), out.data(), f);
    }
    else
    {
      pocketfft::c2r(shape, {static_cast<std::ptrdiff_t>(sizeof(std::complex<T>))},
                     {static_cast<std::ptrdiff_t>(sizeof(T))}, 0, pocketfft::BACKWARD, in.data(), out.data(), f);
    }
  }

  problem_t m_p;
  std::size_t m_n = 0;
  std::size_t m_bins = 0;
  std::vector<S> m_a, m_b, m_full;
  std::vector<std::complex<T>> m_sa, m_sb;
};
#endif

#if SIGCPP_HAVE_LIQUID
// One liquid dotprod object over conj(y), executed at each lag of a valid
// correlation (every lag the full ny samples long).
template <class S>
class liquid_corr_t
{
public:
  explicit liquid_corr_t(const problem_t& p, const S* y) : m_p(p)
  {
    std::vector<S> v(p.ny);
    for (std::size_t m = 0; m < p.ny; ++m)
    {
      if constexpr (complex_sample_c<S>)
      {
        v[m] = std::conj(y[m]);
      }
      else
      {
        v[m] = y[m];
      }
    }
    if constexpr (complex_sample_c<S>)
    {
      m_c = dotprod_cccf_create(reinterpret_cast<liquid_float_complex*>(v.data()), static_cast<unsigned>(p.ny));
    }
    else
    {
      m_r = dotprod_rrrf_create(v.data(), static_cast<unsigned>(p.ny));
    }
  }

  ~liquid_corr_t()
  {
    if constexpr (complex_sample_c<S>)
    {
      dotprod_cccf_destroy(m_c);
    }
    else
    {
      dotprod_rrrf_destroy(m_r);
    }
  }

  liquid_corr_t(const liquid_corr_t&) = delete;
  auto operator=(const liquid_corr_t&) -> liquid_corr_t& = delete;

  auto run(const S* x, S* out) -> void
  {
    const std::size_t count = m_p.lags.count;
    for (std::size_t i = 0; i < count; ++i)
    {
      auto* xi = const_cast<S*>(x + m_p.lags.first + static_cast<std::ptrdiff_t>(i));
      if constexpr (complex_sample_c<S>)
      {
        dotprod_cccf_execute(m_c, reinterpret_cast<liquid_float_complex*>(xi),
                             reinterpret_cast<liquid_float_complex*>(out + i));
      }
      else
      {
        dotprod_rrrf_execute(m_r, xi, out + i);
      }
    }
  }

private:
  problem_t m_p;
  dotprod_cccf m_c = nullptr;
  dotprod_rrrf m_r = nullptr;
};
#endif

template <class S>
auto make_signal(std::size_t n, uint64_t seed) -> std::vector<S>
{
  prng_t rng(seed);
  std::vector<S> v(n);
  for (auto& s : v)
  {
    const auto c = rng.complex_normal_unit<real_of_t<S>>();
    if constexpr (complex_sample_c<S>)
    {
      s = c;
    }
    else
    {
      s = c.real();
    }
  }
  return v;
}

auto pow2_at_least(std::size_t n) -> std::size_t
{
  std::size_t p = 1;
  while (p < n)
  {
    p *= 2;
  }
  return p;
}

auto even_fast(std::size_t n) -> std::size_t
{
  return 2 * next_fast_fft_size(std::max<std::size_t>((n + 1) / 2, 1));
}

struct case_t
{
  const char* kind;
  problem_t p;
};

auto cases(bool full_set) -> std::vector<case_t>
{
  std::vector<case_t> v;
  const std::vector<std::size_t> lens = full_set
      ? std::vector<std::size_t>{8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288}
      : std::vector<std::size_t>{8, 32, 128, 512, 2048, 8192, 32768, 131072, 524288};
  for (const std::size_t n : lens)
  {
    v.push_back({"full", {n, n, xcorr_lags(n, n, xcorr_mode_e::full), false, false}});
  }
  for (const std::size_t n : lens)
  {
    v.push_back({"auto", {n, n, xcorr_lags(n, n, xcorr_mode_e::full), true, false}});
  }
  for (const std::size_t n : {std::size_t{4096}, std::size_t{65536}, std::size_t{1} << 20})
  {
    for (const std::size_t l : {std::size_t{16}, std::size_t{256}})
    {
      v.push_back({"maxlag", {n, n, xcorr_lags_within(l), false, false}});
    }
  }
  const std::vector<std::size_t> nys = full_set ? std::vector<std::size_t>{4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048}
                                                : std::vector<std::size_t>{8, 32, 128, 512, 2048};
  for (const char* kind : {"valid", "ref"})
  {
    for (const std::size_t nx : {std::size_t{4096}, std::size_t{65536}, std::size_t{1} << 20})
    {
      for (const std::size_t ny : nys)
      {
        v.push_back({kind, {nx, ny, xcorr_lags(nx, ny, xcorr_mode_e::valid), false, std::strcmp(kind, "ref") == 0}});
      }
    }
  }
  return v;
}

template <class S>
auto peak_err(const std::vector<S>& got, const std::vector<std::complex<double>>& want) -> double
{
  double peak = 0.0;
  double err = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i)
  {
    std::complex<double> g;
    if constexpr (complex_sample_c<S>)
    {
      g = {static_cast<double>(got[i].real()), static_cast<double>(got[i].imag())};
    }
    else
    {
      g = {static_cast<double>(got[i]), 0.0};
    }
    peak = std::max(peak, std::abs(want[i]));
    err = std::max(err, std::abs(g - want[i]));
  }
  return peak > 0.0 ? err / peak : err;
}

template <class S>
auto run_type(const char* type, const options_t& opt, std::FILE* csv) -> void
{
  using T = real_of_t<S>;
  constexpr bool is_complex = complex_sample_c<S>;
  using D = std::conditional_t<is_complex, std::complex<double>, double>;
  const unsigned flags = opt.est_only ? FFTW_ESTIMATE : FFTW_MEASURE;

  for (const auto& c : cases(opt.full_set))
  {
    const problem_t& p = c.p;
    const auto x = make_signal<S>(p.nx, 11);
    const auto y = p.autocorr ? x : make_signal<S>(p.ny, 23);
    const S* yp = p.autocorr ? x.data() : y.data();

    // sigcpp
    xcorr_plan_t<S> plan;
    if (!(p.autocorr ? plan.configure_autocorr(p.nx, p.lags) : plan.configure(p.nx, p.ny, p.lags)))
    {
      std::printf("%s,%s,%zu,%zu,configure failed\n", type, c.kind, p.nx, p.ny);
      continue;
    }
    if (p.cached_ref)
    {
      (void)plan.set_reference(y);
    }
    std::vector<S> out_sig(p.lags.count);
    std::function<void()> f_sig;
    if (p.cached_ref)
    {
      f_sig = [&] { (void)plan.correlate_ref(x, out_sig); };
    }
    else if (p.autocorr)
    {
      f_sig = [&] { (void)plan.correlate(x, x, out_sig); };
    }
    else
    {
      f_sig = [&] { (void)plan.correlate(x, y, out_sig); };
    }

    // FFTW candidates
    const auto sx = static_cast<std::ptrdiff_t>(p.nx);
    const auto sy = static_cast<std::ptrdiff_t>(p.ny);
    const auto cl = clip(p);
    const auto bound = static_cast<std::size_t>(std::max({cl.hi + sy, sx - cl.lo, sx, sy}));
    struct cand_t
    {
      std::size_t n;
      bool blocks;
    };
    std::vector<cand_t> cands{{even_fast(bound), false}};
    if (pow2_at_least(bound) != even_fast(bound))
    {
      cands.push_back({pow2_at_least(bound), false});
    }
    if (!p.autocorr)
    {
      for (std::size_t n = pow2_at_least(2 * p.ny); n < even_fast(bound); n *= 2)
      {
        cands.push_back({n, true});
      }
    }
    std::vector<std::unique_ptr<fftw_corr_t<S>>> fw;
    std::vector<std::vector<S>> fw_out;
    for (const auto& cd : cands)
    {
      fw.push_back(std::make_unique<fftw_corr_t<S>>(p, cd.n, cd.blocks, flags));
      if (p.cached_ref)
      {
        fw.back()->set_reference(yp);
      }
      fw_out.emplace_back(p.lags.count);
    }

    std::vector<std::function<void()>> fns{f_sig};
    for (std::size_t i = 0; i < fw.size(); ++i)
    {
      fns.push_back([&, i] { fw[i]->run(x.data(), yp, fw_out[i].data()); });
    }
#if SIGCPP_HAVE_POCKETFFT
    pocket_corr_t<S> pk(p);
    std::vector<S> pk_out(p.lags.count);
    const std::size_t pk_idx = fns.size();
    fns.push_back([&] { pk.run(x.data(), yp, pk_out.data()); });
#endif
#if SIGCPP_HAVE_LIQUID
    std::unique_ptr<liquid_corr_t<S>> lq;
    std::vector<S> lq_out(p.lags.count);
    std::size_t lq_idx = 0;
    if constexpr (std::is_same_v<T, float>)
    {
      if (std::strcmp(c.kind, "valid") == 0 || std::strcmp(c.kind, "ref") == 0)
      {
        lq = std::make_unique<liquid_corr_t<S>>(p, yp);
        lq_idx = fns.size();
        fns.push_back([&] { lq->run(x.data(), lq_out.data()); });
      }
    }
#endif

    const auto ns = time_all(fns, opt.batch_ms);

    // Accuracy against FFTW in double.
    std::vector<D> xd(p.nx), yd(p.ny);
    for (std::size_t i = 0; i < p.nx; ++i)
    {
      xd[i] = static_cast<D>(x[i]);
    }
    for (std::size_t i = 0; i < p.ny; ++i)
    {
      yd[i] = static_cast<D>(yp[i]);
    }
    std::vector<D> ref_d(p.lags.count);
    {
      fftw_corr_t<D> exact(p, even_fast(bound), false, FFTW_ESTIMATE);
      if (p.cached_ref)
      {
        exact.set_reference(yd.data());
      }
      exact.run(xd.data(), yd.data(), ref_d.data());
    }
    std::vector<std::complex<double>> want(p.lags.count);
    for (std::size_t i = 0; i < p.lags.count; ++i)
    {
      want[i] = std::complex<double>(ref_d[i]);
    }
    f_sig();
    const double err = peak_err(out_sig, want);
    double fw_err = 0.0;

    std::size_t best_fw = 0;
    for (std::size_t i = 1; i < fw.size(); ++i)
    {
      if (ns[1 + i] < ns[1 + best_fw])
      {
        best_fw = i;
      }
    }
    fw_err = peak_err(fw_out[best_fw], want);
    char how[48];
    std::snprintf(how, sizeof how, "%s%zu", cands[best_fw].blocks ? "ols" : "one", cands[best_fw].n);
    const double t_sig = ns[0];
    const double t_fw = ns[1 + best_fw];
    double t_pk = NAN;
    double t_lq = NAN;
    double best_ref = t_fw;
#if SIGCPP_HAVE_POCKETFFT
    t_pk = ns[pk_idx];
    best_ref = std::min(best_ref, t_pk);
    const double pk_err = peak_err(pk_out, want);
    if (pk_err > 1e-3)
    {
      std::fprintf(stderr, "warning: pocketfft err %.1e on %s %s\n", pk_err, type, c.kind);
    }
#endif
#if SIGCPP_HAVE_LIQUID
    if (lq)
    {
      t_lq = ns[lq_idx];
      best_ref = std::min(best_ref, t_lq);
      const double lq_err = peak_err(lq_out, want);
      if (lq_err > 1e-3)
      {
        std::fprintf(stderr, "warning: liquid err %.1e on %s %s\n", lq_err, type, c.kind);
      }
    }
#endif
    char line[512];
    std::snprintf(line, sizeof line, "%s,%s,%zu,%zu,%td,%zu,%s,%zu,%.1f,%.1f,%s,%.1f,%.1f,%.3f,%.1e,%.1e\n", type,
                  c.kind, p.nx, p.ny, p.lags.first, p.lags.count,
                  plan.method() == xcorr_method_e::direct ? "direct" : (plan.uses_blocks() ? "ols" : "one"),
                  plan.fft_size(), t_sig, t_fw, how, t_pk, t_lq, best_ref / t_sig, err, fw_err);
    std::fputs(line, stdout);
    std::fflush(stdout);
    if (csv != nullptr)
    {
      std::fputs(line, csv);
      std::fflush(csv);
    }
  }
}

// --tune: sigcpp alone, the same problem forced to the direct sums and to
// FFTs, over a grid around the crossover; the rows fit the planner's cost
// model (tools/xcorr_fit.py).
template <class S>
auto tune_type(const char* type, const options_t& opt, std::FILE* csv) -> void
{
  struct pt_t
  {
    const char* kind;
    std::size_t nx, ny;
    xcorr_lags_t lags;
    bool autocorr;
  };
  std::vector<pt_t> pts;
  for (const std::size_t nx : {std::size_t{1024}, std::size_t{16384}, std::size_t{262144}})
  {
    for (const std::size_t ny : {2U, 4U, 8U, 12U, 16U, 24U, 32U, 48U, 64U, 96U, 128U, 192U, 256U, 384U, 512U})
    {
      if (ny < nx)
      {
        pts.push_back({"valid", nx, ny, xcorr_lags(nx, ny, xcorr_mode_e::valid), false});
      }
    }
    for (const std::size_t l : {2U, 8U, 32U, 128U, 512U})
    {
      pts.push_back({"maxlag", nx, nx, xcorr_lags_within(l), false});
    }
  }
  for (const std::size_t n : {4U, 8U, 12U, 16U, 24U, 32U, 48U, 64U, 96U, 128U, 192U, 256U, 384U, 512U, 1024U})
  {
    pts.push_back({"full", n, n, xcorr_lags(n, n, xcorr_mode_e::full), false});
    pts.push_back({"auto", n, n, xcorr_lags(n, n, xcorr_mode_e::full), true});
    pts.push_back({"full4", 4 * n, n, xcorr_lags(4 * n, n, xcorr_mode_e::full), false});
  }
  for (const auto& pt : pts)
  {
    const auto x = make_signal<S>(pt.nx, 11);
    const auto y = pt.autocorr ? x : make_signal<S>(pt.ny, 23);
    xcorr_plan_t<S> pd;
    xcorr_plan_t<S> pf;
    if (!pd.configure(pt.nx, pt.ny, pt.lags, xcorr_method_e::direct) ||
        !(pt.autocorr ? pf.configure_autocorr(pt.nx, pt.lags, xcorr_method_e::fft)
                      : pf.configure(pt.nx, pt.ny, pt.lags, xcorr_method_e::fft)))
    {
      continue;
    }
    xcorr_plan_t<S> pa;
    if (pt.autocorr)
    {
      (void)pa.configure_autocorr(pt.nx, pt.lags);
    }
    else
    {
      (void)pa.configure(pt.nx, pt.ny, pt.lags);
    }
    std::vector<S> o1(pt.lags.count), o2(pt.lags.count), o3(pt.lags.count);
    const S* yp = pt.autocorr ? x.data() : y.data();
    const std::span<const S> ys{yp, pt.ny};
    std::vector<std::function<void()>> fns{[&] { (void)pd.correlate(x, ys, o1); },
                                           [&] { (void)pf.correlate(x, ys, o2); },
                                           [&] { (void)pa.correlate(x, ys, o3); }};
    const auto ns = time_all(fns, opt.batch_ms);
    const auto c = pf.cost_terms();
    char line[400];
    std::snprintf(line, sizeof line, "%s,%s,%zu,%zu,%td,%zu,%.0f,%.0f,%.0f,%zu,%zu,%zu,%.1f,%.1f,%s,%.1f,%.3f\n", type,
                  pt.kind, pt.nx, pt.ny, pt.lags.first, pt.lags.count, c.macs, c.lane_macs, c.edge_macs, pf.fft_size(),
                  c.transforms,
                  static_cast<std::size_t>(pt.autocorr), ns[0], ns[1],
                  pa.method() == xcorr_method_e::direct ? "direct" : "fft", ns[2],
                  ns[2] / std::min(ns[0], ns[1]));
    std::fputs(line, stdout);
    std::fflush(stdout);
    if (csv != nullptr)
    {
      std::fputs(line, csv);
      std::fflush(csv);
    }
  }
}

} // namespace

int main(int argc, char** argv)
{
  options_t opt;
  for (int i = 1; i < argc; ++i)
  {
    const std::string a = argv[i];
    if (a == "--type" && i + 1 < argc)
    {
      opt.types.clear();
      std::string s = argv[++i];
      std::size_t pos = 0;
      while (pos <= s.size())
      {
        const std::size_t e = std::min(s.find(',', pos), s.size());
        opt.types.push_back(s.substr(pos, e - pos));
        pos = e + 1;
      }
    }
    else if (a == "--set" && i + 1 < argc)
    {
      opt.full_set = std::strcmp(argv[++i], "full") == 0;
    }
    else if (a == "--ms" && i + 1 < argc)
    {
      opt.batch_ms = std::atof(argv[++i]);
    }
    else if (a == "--tune")
    {
      opt.tune = true;
    }
    else if (a == "--est-only")
    {
      opt.est_only = true;
    }
    else if (a == "--csv" && i + 1 < argc)
    {
      opt.csv = argv[++i];
    }
    else
    {
      std::fprintf(stderr,
                   "usage: %s [--type f32r,f32c,f64r,f64c] [--set quick|full] [--ms MS] [--est-only] [--tune] [--csv FILE]\n",
                   argv[0]);
      return 2;
    }
  }
  std::FILE* csv = opt.csv != nullptr ? std::fopen(opt.csv, "w") : nullptr;
  const char* head =
      opt.tune ? "type,kind,nx,ny,first_lag,lags,macs,lane_macs,edge_macs,fft_n,transforms,autocorr,direct_ns,fft_ns,auto_method,auto_ns,auto_regret\n"
               : "type,kind,nx,ny,first_lag,lags,sig_method,sig_fft,sig_ns,fftw_ns,fftw_how,pocket_ns,liquid_ns,ratio,err,fftw_err\n";
  std::fputs(head, stdout);
  if (csv != nullptr)
  {
    std::fputs(head, csv);
  }
  for (const auto& t : opt.types)
  {
    if (t == "f32r")
    {
      opt.tune ? tune_type<float>("f32r", opt, csv) : run_type<float>("f32r", opt, csv);
    }
    else if (t == "f32c")
    {
      opt.tune ? tune_type<std::complex<float>>("f32c", opt, csv) : run_type<std::complex<float>>("f32c", opt, csv);
    }
    else if (t == "f64r")
    {
      opt.tune ? tune_type<double>("f64r", opt, csv) : run_type<double>("f64r", opt, csv);
    }
    else if (t == "f64c")
    {
      opt.tune ? tune_type<std::complex<double>>("f64c", opt, csv) : run_type<std::complex<double>>("f64c", opt, csv);
    }
  }
  if (csv != nullptr)
  {
    std::fclose(csv);
  }
  return 0;
}
