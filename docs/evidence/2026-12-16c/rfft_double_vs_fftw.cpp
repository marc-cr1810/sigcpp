// sigcpp rfft<double> vs FFTW MEASURE r2c/c2r, forward and inverse separately.
#include <sig/sig.hpp>
#include <fftw3.h>
#include <chrono>
#include <cstdio>
#include <vector>
#include <complex>
#include <random>
using clk = std::chrono::steady_clock;
template <class F> double best(F f, std::size_t n) {
  // reps for ~20 ms, best of 7
  std::size_t it = 1;
  for (;;) { auto t0 = clk::now(); for (std::size_t i = 0; i < it; ++i) f();
    double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count(); if (ms > 20) break; it *= 2; }
  double b = 1e300;
  for (int r = 0; r < 7; ++r) { auto t0 = clk::now(); for (std::size_t i = 0; i < it; ++i) f();
    b = std::min(b, std::chrono::duration<double, std::nano>(clk::now() - t0).count() / it); }
  (void)n; return b;
}
int main() {
  std::printf("n,sig_fwd,fftw_fwd,sig_inv,fftw_inv,fwd_ratio,inv_ratio,cfft_half_fwd,cfft_half_inv,fwd_pack,inv_pack\n");
  for (std::size_t n : {128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u, 65536u, 131072u, 262144u, 524288u, 1048576u}) {
    std::size_t b = n / 2 + 1;
    std::vector<double> x(n), t(n); std::vector<std::complex<double>> X(b);
    std::mt19937 g(1); std::normal_distribution<double> d; for (auto& v : x) v = d(g);
    sig::rfft_plan_t<double> p(n);
    double* fi = fftw_alloc_real(n); fftw_complex* fo = fftw_alloc_complex(b); double* fr = fftw_alloc_real(n);
    fftw_plan pf = fftw_plan_dft_r2c_1d((int)n, fi, fo, FFTW_MEASURE);
    fftw_plan pi = fftw_plan_dft_c2r_1d((int)n, fo, fr, FFTW_MEASURE | FFTW_DESTROY_INPUT);
    for (std::size_t i = 0; i < n; ++i) fi[i] = x[i];
    double sf = best([&] { (void)p.forward(x, X, sig::fft_norm_e::none); }, n);
    double ff = best([&] { fftw_execute(pf); }, n);
    (void)p.forward(x, X, sig::fft_norm_e::none);
    double si = best([&] { (void)p.inverse(X, t, sig::fft_norm_e::none); }, n);
    fftw_execute(pf);
    double fi_ = best([&] { fftw_execute(pi); }, n);
    sig::fft_plan_t<double> c(n / 2);
    std::vector<std::complex<double>> ci(n / 2), co(n / 2);
    for (std::size_t i = 0; i < n / 2; ++i) ci[i] = {x[2 * i], x[2 * i + 1]};
    double cf = best([&] { (void)c.forward(ci, co, sig::fft_norm_e::none); }, n);
    double cinv = best([&] { (void)c.inverse(ci, co, sig::fft_norm_e::none); }, n);
    std::printf("%zu,%.0f,%.0f,%.0f,%.0f,%.3f,%.3f,%.0f,%.0f,%.0f,%.0f\n", n, sf, ff, si, fi_, ff / sf, fi_ / si, cf, cinv, sf - cf, si - cinv);
    fftw_destroy_plan(pf); fftw_destroy_plan(pi); fftw_free(fi); fftw_free(fo); fftw_free(fr);
  }
}
