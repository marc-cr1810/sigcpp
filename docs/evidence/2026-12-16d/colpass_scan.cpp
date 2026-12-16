// Column-pass splits n1 x n2 (forced through fft_plan_probe, every codelet
// n1 that divides n with n2 >= 8) against the planner's own route and FFTW's
// MEASURE plan: double, forward, best of 5 batches of at least 30 ms.
//
//   g++ -std=gnu++23 -O3 -DNDEBUG -Iinclude colpass_scan.cpp \
//       build/bench/libsigcpp.a -lfftw3 -o colpass_scan
//   taskset -c 2 ./colpass_scan 262144 430080 1048576 ...
//
// x86-colpass-scan-n2mult8.csv was taken before the last group could overlap,
// with `(n / n1) % 8` in place of `(n / n1) < 8` below.
#include <sig/sig.hpp>
#include <fftw3.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace sig::detail {
template <class T> struct fft_plan_probe<fft_plan_t<T>> {
  static auto force_fourstep(fft_plan_t<T>& p, std::size_t n1, std::size_t n2, bool cp = false) -> bool {
    if (!p.configure(n1 * n2)) return false;
    p.m_valid = false; p.m_small = false; p.m_small_kernel = nullptr; p.m_scratch_needed = 0; p.m_stage_len = 0;
    return p.init_fourstep(n1, n2, cp).has_value() && p.m_mode == fft_plan_t<T>::mode_e::fourstep;
  }
  static auto covers(std::size_t n) -> bool { return fft_plan_t<T>::stockham_covers(n); }
};
}
using clk = std::chrono::steady_clock;
template <class F> double best(F f) {
  std::size_t it = 1;
  for (;;) { auto t0 = clk::now(); for (std::size_t i = 0; i < it; ++i) f();
    if (std::chrono::duration<double, std::milli>(clk::now() - t0).count() > 30) break; it *= 2; }
  double b = 1e300;
  for (int r = 0; r < 5; ++r) { auto t0 = clk::now(); for (std::size_t i = 0; i < it; ++i) f();
    b = std::min(b, std::chrono::duration<double, std::nano>(clk::now() - t0).count() / it); }
  return b;
}
int main(int argc, char** argv) {
  using T = double;
  using probe = sig::detail::fft_plan_probe<sig::fft_plan_t<T>>;
  std::printf("n,route,n1,n2,ns,fftw_ns,ratio\n");
  for (int a = 1; a < argc; ++a) {
    const std::size_t n = std::strtoull(argv[a], nullptr, 10);
    sig::aligned_buffer_t<std::complex<T>> in(n), out(n);
    sig::prng_t rng(3); for (std::size_t i = 0; i < n; ++i) in[i] = rng.complex_normal_unit<T>();
    fftw_complex* fi = fftw_alloc_complex(n); fftw_complex* fo = fftw_alloc_complex(n);
    fftw_plan fp = fftw_plan_dft_1d((int)n, fi, fo, FFTW_FORWARD, FFTW_MEASURE);
    for (std::size_t i = 0; i < n; ++i) { fi[i][0] = in[i].real(); fi[i][1] = in[i].imag(); }
    const double tf = best([&] { fftw_execute(fp); });
    sig::fft_plan_t<T> d(n);
    const double td = best([&] { (void)d.forward(in.span(), out.span()); });
    std::printf("%zu,default,0,0,%.0f,%.0f,%.3f\n", n, td, tf, tf / td);
    for (std::size_t n1 = 4; n1 <= 23; ++n1) {
      if (!((n1 <= 19) || n1 == 23) || n % n1 || (n / n1) < 8) continue;
      const std::size_t n2 = n / n1;
      sig::fft_plan_t<T> p;
      if (!probe::force_fourstep(p, n1, n2, true)) continue;
      const double t = best([&] { (void)p.forward(in.span(), out.span()); });
      std::printf("%zu,colpass,%zu,%zu,%.0f,%.0f,%.3f\n", n, n1, n2, t, tf, tf / t);
      std::fflush(stdout);
    }
    fftw_destroy_plan(fp); fftw_free(fi); fftw_free(fo);
  }
}
