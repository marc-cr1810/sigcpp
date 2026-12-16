// The column pass and the row pass of one column-pass split, timed apart:
// colpass_parts n1 n2 [rows per block] [row padding]. Used to find where the
// time went (the padding between rows; see performance_evidence.md).
//
//   g++ -std=gnu++23 -O3 -DNDEBUG -Iinclude colpass_parts.cpp \
//       build/bench/libsigcpp.a -o colpass_parts
#include <sig/sig.hpp>
#include <sig/simd/kernels.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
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
  using T = double; using cx = std::complex<T>;
  const std::size_t n1 = std::strtoull(argv[1], nullptr, 10), n2 = std::strtoull(argv[2], nullptr, 10), n = n1 * n2;
  const std::size_t kb = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 8;
  const std::size_t pad = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 0, ld = n2 + pad;
  sig::aligned_buffer_t<cx> in(n), tmp(n1 * ld), out(n), blk(kb * (n2 + 8));
  for (std::size_t i = 0; i < n; ++i) in[i] = {std::sin(0.1 * i), std::cos(0.3 * i)};
  const std::size_t nhi = (n >> 10) + 1;
  std::vector<cx> hi(nhi), lo(1024), wl(2 * n1 * 8, cx{1, 1});
  for (std::size_t i = 0; i < nhi; ++i) hi[i] = std::polar(1.0, -2 * M_PI * double(i << 10) / n);
  for (std::size_t i = 0; i < 1024; ++i) lo[i] = std::polar(1.0, -2 * M_PI * double(i) / n);
  const double tc = best([&] { sig::simd::fft_colpass(in.data(), tmp.data(), n1, n2, ld, hi.data(), lo.data(), 10, wl.data(), false); });
  sig::fft_plan_t<T> p2(n2);
  sig::aligned_buffer_t<cx> scr(p2.staged_scratch_size());
  const double tr = best([&] {
    for (std::size_t k0 = 0; k0 < n1; k0 += kb) {
      for (std::size_t j = 0; j < kb; ++j)
        (void)p2.forward(tmp.span().subspan((k0 + j) * ld, n2), blk.span().subspan(j * (n2 + 8), n2), scr.span());
      sig::simd::fs_transpose(blk.data(), n2 + 8, out.data() + k0, n1, kb, n2);
    }
  });
  const double tf = best([&] { for (std::size_t j = 0; j < n1; ++j) (void)p2.forward(tmp.span().subspan(j * ld, n2), blk.span().first(n2), scr.span()); });
  const double tt = best([&] { for (std::size_t k0 = 0; k0 < n1; k0 += kb) sig::simd::fs_transpose(blk.data(), n2 + 8, out.data() + k0, n1, kb, n2); });
  const double tcopy = best([&] { std::memcpy(out.data(), in.data(), n * sizeof(cx)); });
  std::printf("pad=%zu n=%zu %zux%zu kb=%zu: colpass %.0f us, rowpass %.0f us (row ffts only %.0f, transposes only %.0f), memcpy %.0f us\n", pad, n, n1, n2, kb, tc / 1e3, tr / 1e3, tf / 1e3, tt / 1e3, tcopy / 1e3);
}
