// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <type_traits>
#include <utility>

#include "sig/core/config.hpp"
#include "sig/core/math.hpp"

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define SIG_FFT_SMALL_SSE2 1
#elif defined(__aarch64__) && !defined(_MSC_VER)
#include <arm_neon.h>
#define SIG_FFT_SMALL_NEON_F64 1
#endif

// Straight-line kernels for short transforms.
//
// Below a few dozen points the staged algorithms spend more on their own
// bookkeeping (loops, tables, passes through memory, a vector half empty)
// than on arithmetic. These kernels are instead generated at compile time,
// one function per length: a mixed-radix decimation in time unrolled down to
// the butterflies, every twiddle a constant (the trivial ones, 1, -i, -1 and
// the eighth roots, folded into additions and rotations), every value in a
// register from the first load to the last store.
//
// `codelet<O>` is written against a small set of complex operations, `O`, so
// the same generator serves the portable scalar code below and each SIMD
// target's (src/simd/fft_small_simd.hpp). An inverse transform is the forward
// one with its outputs stored in reverse order, X[-k], so each length has one
// kernel for both directions.
namespace sig::detail::fft_small
{

// Longest length with a kernel.
inline constexpr std::size_t MAX_N = 60;

// Odd lengths with a kernel on the SIMD targets: to 21, and the larger ones
// where the staged plan measured slowest (35, 45, 49, 55 and 63 measured
// faster without one). The primes 23, 29 and 31 and their multiples are left
// out for size: a kernel for one is 5-12 KB of code per target, and the
// staged plan already matches FFTW there.
[[nodiscard]] constexpr auto covers_odd(std::size_t n) noexcept -> bool
{
  return (n % 2 == 1 && n >= 3 && n <= 21) || n == 25 || n == 27 || n == 33 || n == 39;
}

// Lengths with a kernel on targets with two-value registers (avx2, avx512,
// neon64): the odd ones above, twice each of them, and every multiple
// of 4 to 60. At 64 the radix-8 plan is faster.
[[nodiscard]] constexpr auto covers(std::size_t n) noexcept -> bool
{
  if (n < 2 || n > MAX_N)
  {
    return false;
  }
  return n == 2 || n % 4 == 0 || covers_odd(n) || (n % 2 == 0 && covers_odd(n / 2));
}

// Lengths with a kernel in scalar code (the scalar target, and double
// precision everywhere), and on SSE4.1: to 24 but for the primes 19 and 23.
// Scalar kernels are about 3.5 times the code of the vector ones, and these
// are the lengths that gained most: 1.3-8x in double, most at the primes 7
// to 17.
[[nodiscard]] constexpr auto covers_scalar(std::size_t n) noexcept -> bool
{
  return n >= 2 && n <= 24 && n != 19 && n != 23;
}

[[nodiscard]] consteval auto scalar_set_within_vector_set() noexcept -> bool
{
  for (std::size_t n = 0; n <= MAX_N; ++n)
  {
    if (covers_scalar(n) && !covers(n))
    {
      return false;
    }
  }
  return true;
}
// A float plan asks for a kernel wherever `covers` has one; on the scalar
// target that finds the `covers_scalar` ones.
static_assert(scalar_set_within_vector_set());

// Lengths that are one butterfly (2, 4, 8, and primes to 31); the rest split
// into R sub-transforms of N / R points.
[[nodiscard]] constexpr auto is_butterfly(std::size_t n) noexcept -> bool
{
  return (n >= 1 && n <= 5) || n == 7 || n == 8 || n == 11 || n == 13 || n == 17 || n == 19 || n == 23 || n == 29 || n == 31;
}

// Radix of the last pass of a composite n: 4 before 2, so more twiddles are
// the trivial ones; for odd n, the smallest prime factor.
[[nodiscard]] constexpr auto split_radix(std::size_t n) noexcept -> std::size_t
{
  if (n % 4 == 0)
  {
    return 4;
  }
  if (n % 2 == 0)
  {
    return 2;
  }
  for (const std::size_t p : {3, 5, 7, 11, 13, 17, 19, 23, 29, 31})
  {
    if (n % p == 0)
    {
      return p;
    }
  }
  return 0;
}

// Whether a composite n splits into coprime factors R = split_radix(n) and
// M = n / R that both have a butterfly: then the codelet runs it by the prime
// factor (Good-Thomas) algorithm, which needs no twiddles between the two
// stages. Its index maps are constants in straight-line code, so they cost
// nothing.
#ifndef SIG_FFT_SMALL_PFA
#define SIG_FFT_SMALL_PFA 1
#endif
[[nodiscard]] constexpr auto pfa_split(std::size_t n) noexcept -> bool
{
  if (SIG_FFT_SMALL_PFA == 0 || is_butterfly(n))
  {
    return false;
  }
  const std::size_t r = split_radix(n);
  if (r == 0)
  {
    return false;
  }
  const std::size_t m = n / r;
  std::size_t a = r;
  std::size_t b = m;
  while (b != 0)
  {
    const std::size_t t = a % b;
    a = b;
    b = t;
  }
  return a == 1 && is_butterfly(m) && is_butterfly(r);
}

// x with x * a = 1 (mod m), for coprime a and m > 1.
[[nodiscard]] constexpr auto inverse_mod(std::size_t a, std::size_t m) noexcept -> std::size_t
{
  for (std::size_t x = 1; x < m; ++x)
  {
    if ((a * x) % m == 1)
    {
      return x;
    }
  }
  return 1;
}

inline constexpr double TWO_PI = 6.28318530717958647692;

// cos and sin of 2 pi m / P, in double, rounded once to T where used.
template <std::size_t P, std::size_t M>
inline constexpr auto ROOT = cx::sincos_double(TWO_PI * static_cast<double>(M % P) / static_cast<double>(P));

// Complex values as two scalars, for the scalar target and double precision.
template <typename Real>
struct scalar_ops
{
  using T = Real;
  struct c
  {
    T r;
    T i;
  };

  SIG_ALWAYS_INLINE static auto load(const std::complex<T>* p) noexcept -> c
  {
    return {p->real(), p->imag()};
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<T>* p, c v) noexcept -> void
  {
    *p = std::complex<T>(v.r, v.i);
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return {a.r + b.r, a.i + b.i};
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return {a.r - b.r, a.i - b.i};
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return {-a.r, -a.i};
  }
  SIG_ALWAYS_INLINE static auto scale(c a, T s) noexcept -> c
  {
    return {a.r * s, a.i * s};
  }
  // acc + a * s
  SIG_ALWAYS_INLINE static auto mul_add(c a, T s, c acc) noexcept -> c
  {
    return {acc.r + a.r * s, acc.i + a.i * s};
  }
  // -i a
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    return {a.i, -a.r};
  }
  // a (wr + i wi)
  SIG_ALWAYS_INLINE static auto mul(c a, T wr, T wi) noexcept -> c
  {
    return {a.r * wr - a.i * wi, a.i * wr + a.r * wi};
  }
};

// Double precision, one complex per 128-bit register. Double-precision plans run
// these in the caller's translation unit, not through dispatch, so they use
// only what every x86-64 and AArch64 CPU has: SSE2, or NEON. Without them the
// compiler is left to pair the scalar operations itself, which it does unevenly.
#if defined(SIG_FFT_SMALL_SSE2)
struct sse2_f64_ops
{
  using T = double;
  using c = __m128d; // (re, im)

  SIG_ALWAYS_INLINE static auto load(const std::complex<T>* p) noexcept -> c
  {
    return _mm_loadu_pd(reinterpret_cast<const double*>(p));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<T>* p, c v) noexcept -> void
  {
    _mm_storeu_pd(reinterpret_cast<double*>(p), v);
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return _mm_add_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return _mm_sub_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return _mm_xor_pd(a, _mm_set1_pd(-0.0));
  }
  SIG_ALWAYS_INLINE static auto scale(c a, T s) noexcept -> c
  {
    return _mm_mul_pd(a, _mm_set1_pd(s));
  }
  SIG_ALWAYS_INLINE static auto mul_add(c a, T s, c acc) noexcept -> c
  {
    return _mm_add_pd(acc, _mm_mul_pd(a, _mm_set1_pd(s)));
  }
  // -i a = (a.i, -a.r)
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    return _mm_xor_pd(_mm_shuffle_pd(a, a, 1), _mm_set_pd(-0.0, 0.0));
  }
  // a (wr + i wi) = a wr + (a.i, a.r) (-wi, wi)
  SIG_ALWAYS_INLINE static auto mul(c a, T wr, T wi) noexcept -> c
  {
    return _mm_add_pd(_mm_mul_pd(a, _mm_set1_pd(wr)), _mm_mul_pd(_mm_shuffle_pd(a, a, 1), _mm_set_pd(wi, -wi)));
  }
};
using f64_ops = sse2_f64_ops;
#elif defined(SIG_FFT_SMALL_NEON_F64)
struct neon_f64_ops
{
  using T = double;
  using c = float64x2_t; // (re, im)

  SIG_ALWAYS_INLINE static auto load(const std::complex<T>* p) noexcept -> c
  {
    return vld1q_f64(reinterpret_cast<const double*>(p));
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<T>* p, c v) noexcept -> void
  {
    vst1q_f64(reinterpret_cast<double*>(p), v);
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return vaddq_f64(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return vsubq_f64(a, b);
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return vnegq_f64(a);
  }
  SIG_ALWAYS_INLINE static auto scale(c a, T s) noexcept -> c
  {
    return vmulq_n_f64(a, s);
  }
  SIG_ALWAYS_INLINE static auto mul_add(c a, T s, c acc) noexcept -> c
  {
    return vaddq_f64(acc, vmulq_n_f64(a, s));
  }
  // -i a = (a.i, -a.r)
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    return vmulq_f64(vextq_f64(a, a, 1), c{1.0, -1.0});
  }
  // a (wr + i wi) = a wr + (a.i, a.r) (-wi, wi)
  SIG_ALWAYS_INLINE static auto mul(c a, T wr, T wi) noexcept -> c
  {
    return vaddq_f64(vmulq_n_f64(a, wr), vmulq_f64(vextq_f64(a, a, 1), c{-wi, wi}));
  }
};
using f64_ops = neon_f64_ops;
#else
using f64_ops = scalar_ops<double>;
#endif

// The forward DFT of N points, generated for the operations `O`.
template <class O>
struct codelet
{
  using c = typename O::c;
  using T = typename O::T;
  using cpx = std::complex<T>;

  static constexpr T SQRT_HALF = static_cast<T>(0.70710678118654752440L);

  // a + rot(b) and a - rot(b), fused where the operations offer it (a swap
  // and one add, against a swap, a sign flip and an add).
  SIG_ALWAYS_INLINE static auto add_rot(c a, c b) noexcept -> c
  {
    if constexpr (requires { O::add_rot(a, b); })
    {
      return O::add_rot(a, b);
    }
    else
    {
      return O::add(a, O::rot(b));
    }
  }
  SIG_ALWAYS_INLINE static auto sub_rot(c a, c b) noexcept -> c
  {
    if constexpr (requires { O::sub_rot(a, b); })
    {
      return O::sub_rot(a, b);
    }
    else
    {
      return O::sub(a, O::rot(b));
    }
  }

  // x * w_N^E, w_N = exp(-2 pi i / N).
  template <std::size_t N, std::size_t E>
  SIG_ALWAYS_INLINE static auto twiddle(c x) noexcept -> c
  {
    constexpr std::size_t e = E % N;
    if constexpr (e == 0)
    {
      return x;
    }
    else if constexpr (2 * e == N)
    {
      return O::neg(x);
    }
    else if constexpr (4 * e == N)
    {
      return O::rot(x);
    }
    else if constexpr (4 * e == 3 * N)
    {
      return O::neg(O::rot(x));
    }
    else if constexpr (8 * e == N)
    {
      return O::scale(add_rot(x, x), SQRT_HALF);
    }
    else if constexpr (8 * e == 3 * N)
    {
      return O::scale(sub_rot(x, x), -SQRT_HALF);
    }
    else if constexpr (8 * e == 5 * N)
    {
      return O::scale(add_rot(x, x), -SQRT_HALF);
    }
    else if constexpr (8 * e == 7 * N)
    {
      return O::scale(sub_rot(x, x), SQRT_HALF);
    }
    else
    {
      return O::mul(x, static_cast<T>(ROOT<N, e>.cos), static_cast<T>(-ROOT<N, e>.sin));
    }
  }

  // Odd P by the symmetric butterfly (as fft_dit::dft_odd): with
  // s_j = x_j + x_{P-j} and d_j = x_j - x_{P-j}, output pair U is
  // r +- rot(q), r = x_0 + sum_j cos(2 pi j U / P) s_j, q = sum_j sin(...) d_j.
  template <std::size_t P, std::size_t U, std::size_t... J>
  SIG_ALWAYS_INLINE static auto odd_pair(c* x, c x0, const c* s, const c* d, std::index_sequence<J...>) noexcept
      -> void
  {
    c r = x0;
    ((r = O::mul_add(s[J], static_cast<T>(ROOT<P, (J + 1) * U>.cos), r)), ...);
    c q = O::scale(d[0], static_cast<T>(ROOT<P, U>.sin));
    ((q = (J == 0) ? q : O::mul_add(d[J], static_cast<T>(ROOT<P, (J + 1) * U>.sin), q)), ...);
    x[U] = add_rot(r, q);
    x[P - U] = sub_rot(r, q);
  }

  template <std::size_t P, std::size_t... U>
  SIG_ALWAYS_INLINE static auto odd_pairs(c* x, c x0, const c* s, const c* d, std::index_sequence<U...>) noexcept
      -> void
  {
    (odd_pair<P, U + 1>(x, x0, s, d, std::make_index_sequence<(P - 1) / 2>{}), ...);
  }

  template <std::size_t P, std::size_t... J>
  SIG_ALWAYS_INLINE static auto odd(c* x, std::index_sequence<J...> js) noexcept -> void
  {
    c s[sizeof...(J)];
    c d[sizeof...(J)];
    ((s[J] = O::add(x[J + 1], x[P - 1 - J])), ...);
    ((d[J] = O::sub(x[J + 1], x[P - 1 - J])), ...);
    const c x0 = x[0];
    c total = x0;
    ((total = O::add(total, s[J])), ...);
    x[0] = total;
    odd_pairs<P>(x, x0, s, d, js);
  }

  template <std::size_t P>
  SIG_ALWAYS_INLINE static auto butterfly(c* x) noexcept -> void
  {
    if constexpr (P == 2)
    {
      const c a = x[0];
      x[0] = O::add(a, x[1]);
      x[1] = O::sub(a, x[1]);
    }
    else if constexpr (P == 4)
    {
      const c a0 = O::add(x[0], x[2]);
      const c a1 = O::sub(x[0], x[2]);
      const c b0 = O::add(x[1], x[3]);
      const c d1 = O::sub(x[1], x[3]);
      x[0] = O::add(a0, b0);
      x[2] = O::sub(a0, b0);
      x[1] = add_rot(a1, d1);
      x[3] = sub_rot(a1, d1);
    }
    else if constexpr (P == 8)
    {
      c e[4] = {x[0], x[2], x[4], x[6]};
      c o[4] = {x[1], x[3], x[5], x[7]};
      butterfly<4>(e);
      butterfly<4>(o);
      // o1 w^1, o2 w^2 = rot(o2) and o3 w^3 = -(o3 - rot(o3)) / sqrt 2; the
      // last two fold into the adds.
      o[1] = O::scale(add_rot(o[1], o[1]), SQRT_HALF);
      o[3] = O::scale(sub_rot(o[3], o[3]), SQRT_HALF);
      x[0] = O::add(e[0], o[0]);
      x[4] = O::sub(e[0], o[0]);
      x[1] = O::add(e[1], o[1]);
      x[5] = O::sub(e[1], o[1]);
      x[2] = add_rot(e[2], o[2]);
      x[6] = sub_rot(e[2], o[2]);
      x[3] = O::sub(e[3], o[3]);
      x[7] = O::add(e[3], o[3]);
    }
    else
    {
      static_assert(P % 2 == 1, "butterfly radix must be 2, 4, 8 or odd");
      odd<P>(x, std::make_index_sequence<(P - 1) / 2>{});
    }
  }

  // Output K of each of the R sub-transforms y (M = N / R points each),
  // twiddled and combined into outputs K, K + M, ..., K + (R - 1) M.
  template <std::size_t N, std::size_t R, std::size_t K, std::size_t... Rs>
  SIG_ALWAYS_INLINE static auto combine(const c* y, c* out, std::index_sequence<Rs...>) noexcept -> void
  {
    constexpr std::size_t M = N / R;
    c t[R] = {twiddle<N, Rs * K>(y[Rs * M + K])...};
    butterfly<R>(t);
    ((out[K + Rs * M] = t[Rs]), ...);
  }

  template <std::size_t N, std::size_t R, std::size_t... Ks>
  SIG_ALWAYS_INLINE static auto combine_all(const c* y, c* out, std::index_sequence<Ks...>) noexcept -> void
  {
    (combine<N, R, Ks>(y, out, std::make_index_sequence<R>{}), ...);
  }

  template <std::size_t M, std::size_t S, std::size_t... Rs>
  SIG_ALWAYS_INLINE static auto subs(const cpx* in, c* y, std::index_sequence<Rs...>) noexcept -> void
  {
    (run<M, S * sizeof...(Rs)>(in + Rs * S, y + Rs * M), ...);
  }

  template <std::size_t S, std::size_t... I>
  SIG_ALWAYS_INLINE static auto gather(const cpx* in, c* x, std::index_sequence<I...>) noexcept -> void
  {
    ((x[I] = O::load(in + I * S)), ...);
  }

  // Prime factor algorithm for N = R M, R and M coprime (pfa_split). With
  // input n = (M n1 + R n2) mod N and output k = (A k1 + B k2) mod N, where
  // A = 1 (mod R), 0 (mod M) and B = 0 (mod R), 1 (mod M), the kernel
  // w_N^(n k) factors as w_R^(n1 k1) w_M^(n2 k2): an M-point DFT for each n1,
  // then an R-point DFT for each k2, and no twiddles. `ld(i)` loads input i.
  template <std::size_t N, std::size_t N1, class L, std::size_t... N2>
  SIG_ALWAYS_INLINE static auto pfa_row(L& ld, c* y, std::index_sequence<N2...>) noexcept -> void
  {
    constexpr std::size_t R = split_radix(N);
    constexpr std::size_t M = N / R;
    c t[M] = {ld(std::integral_constant<std::size_t, (M * N1 + R * N2) % N>{})...};
    butterfly<M>(t);
    ((y[N1 * M + N2] = t[N2]), ...);
  }
  template <std::size_t N, std::size_t K2, std::size_t... N1>
  SIG_ALWAYS_INLINE static auto pfa_col(const c* y, c* x, std::index_sequence<N1...>) noexcept -> void
  {
    constexpr std::size_t R = split_radix(N);
    constexpr std::size_t M = N / R;
    constexpr std::size_t A = M * inverse_mod(M % R, R);
    constexpr std::size_t B = R * inverse_mod(R % M, M);
    c u[R] = {y[N1 * M + K2]...};
    butterfly<R>(u);
    ((x[(A * N1 + B * K2) % N] = u[N1]), ...);
  }
  template <std::size_t N, class L, std::size_t... N1>
  SIG_ALWAYS_INLINE static auto pfa_rows(L& ld, c* y, std::index_sequence<N1...>) noexcept -> void
  {
    (pfa_row<N, N1>(ld, y, std::make_index_sequence<N / split_radix(N)>{}), ...);
  }
  template <std::size_t N, std::size_t... K2>
  SIG_ALWAYS_INLINE static auto pfa_cols(const c* y, c* x, std::index_sequence<K2...>) noexcept -> void
  {
    (pfa_col<N, K2>(y, x, std::make_index_sequence<split_radix(N)>{}), ...);
  }
  template <std::size_t N, class L>
  SIG_ALWAYS_INLINE static auto pfa(L ld, c* x) noexcept -> void
  {
    c y[N];
    pfa_rows<N>(ld, y, std::make_index_sequence<split_radix(N)>{});
    pfa_cols<N>(y, x, std::make_index_sequence<N / split_radix(N)>{});
  }

  // DFT of in[0], in[S], ..., in[(N - 1) S] into x[0 .. N - 1].
  template <std::size_t N, std::size_t S>
  SIG_ALWAYS_INLINE static auto run(const cpx* in, c* x) noexcept -> void
  {
    if constexpr (pfa_split(N))
    {
      pfa<N>([in] SIG_ALWAYS_INLINE_LAMBDA(auto i) noexcept { return O::load(in + decltype(i)::value * S); }, x);
    }
    else if constexpr (is_butterfly(N))
    {
      gather<S>(in, x, std::make_index_sequence<N>{});
      if constexpr (N > 1)
      {
        butterfly<N>(x);
      }
    }
    else
    {
      constexpr std::size_t R = split_radix(N);
      static_assert(R != 0, "no kernel for this length");
      c y[N];
      subs<N / R, S>(in, y, std::make_index_sequence<R>{});
      combine_all<N, R>(y, x, std::make_index_sequence<N / R>{});
    }
  }

  // run<N, S> with the stride S known only at run time.
  template <std::size_t... I>
  SIG_ALWAYS_INLINE static auto gather_s(const cpx* in, std::size_t s, c* x, std::index_sequence<I...>) noexcept -> void
  {
    ((x[I] = O::load(in + I * s)), ...);
  }

  template <std::size_t M, std::size_t... Rs>
  SIG_ALWAYS_INLINE static auto subs_s(const cpx* in, std::size_t s, c* y, std::index_sequence<Rs...>) noexcept -> void
  {
    (run_s<M>(in + Rs * s, s * sizeof...(Rs), y + Rs * M), ...);
  }

  template <std::size_t N>
  SIG_ALWAYS_INLINE static auto run_s(const cpx* in, std::size_t s, c* x) noexcept -> void
  {
    if constexpr (pfa_split(N))
    {
      pfa<N>([in, s] SIG_ALWAYS_INLINE_LAMBDA(auto i) noexcept { return O::load(in + decltype(i)::value * s); }, x);
    }
    else if constexpr (is_butterfly(N))
    {
      gather_s(in, s, x, std::make_index_sequence<N>{});
      if constexpr (N > 1)
      {
        butterfly<N>(x);
      }
    }
    else
    {
      constexpr std::size_t R = split_radix(N);
      static_assert(R != 0, "no kernel for this length");
      c y[N];
      subs_s<N / R>(in, s, y, std::make_index_sequence<R>{});
      combine_all<N, R>(y, x, std::make_index_sequence<N / R>{});
    }
  }

  template <std::size_t N, std::size_t... I>
  SIG_ALWAYS_INLINE static auto put(const c* x, cpx* out, bool inverse, std::index_sequence<I...>) noexcept -> void
  {
    if (inverse)
    {
      // X[-k]: the inverse DFT, unnormalized, of the same input.
      (O::store(out + (N - I) % N, x[I]), ...);
    }
    else
    {
      (O::store(out + I, x[I]), ...);
    }
  }

  // Every load precedes every store, so `in` may equal `out`.
  template <std::size_t N>
  SIG_ALWAYS_INLINE static auto transform(const cpx* in, cpx* out, bool inverse) noexcept -> void
  {
    c x[N];
    run<N, 1>(in, x);
    put<N>(x, out, inverse, std::make_index_sequence<N>{});
  }
};

// Two complex values per register, for even N, on targets whose operations
// `O` hold a pair: those of `codelet` (applied to both lanes at once) and
//
//   lo_lo(a, b), hi_hi(a, b)  the low halves of a and b, the high halves
//   swap_halves(a)            the two values exchanged
//   mul2(a, w0r, w0i, w1r, w1i)  each lane by its own twiddle
//   store_lo(p, a), store_hi(p, a)  one value
//
// The first pass splits N into R sub-transforms with R even; sub-transforms
// 2a and 2a + 1 read adjacent inputs, so one register load serves both and
// they run together, lane by lane, through `codelet::run`. The last pass
// needs instead a register per sub-transform holding two adjacent outputs
// k, k + 1, whose results then land adjacent too: a 2 x 2 transpose of each
// pair of registers gets there. That takes N / R even as well, so N a
// multiple of 4. For N = 2M with M odd, the two sub-transforms share the
// register to the end and the last pass, one radix-2 butterfly across the
// lanes, stores its two results apart.
//
// Measured on AVX2 against one value per register: 1.6-2.1x faster from N = 6
// to 60.
template <class O>
struct paired
{
  using c = typename O::c;
  using T = typename O::T;
  using cpx = std::complex<T>;
  using single = codelet<O>;

  // x * (w_N^E0, w_N^E1), lane by lane.
  template <std::size_t N, std::size_t E0, std::size_t E1>
  SIG_ALWAYS_INLINE static auto twiddle2(c x) noexcept -> c
  {
    if constexpr (E0 % N == 0 && E1 % N == 0)
    {
      return x;
    }
    else
    {
      return O::mul2(
          x,
          static_cast<T>(ROOT<N, E0>.cos),
          static_cast<T>(-ROOT<N, E0>.sin),
          static_cast<T>(ROOT<N, E1>.cos),
          static_cast<T>(-ROOT<N, E1>.sin));
    }
  }

  // y[a M + k] holds output k of sub-transforms 2a and 2a + 1; this makes
  // outputs K and K + 1 (K even) of the R-point combination.
  template <std::size_t N, std::size_t R, std::size_t K, std::size_t... Rs>
  SIG_ALWAYS_INLINE static auto combine(const c* y, c* x, std::index_sequence<Rs...>) noexcept -> void
  {
    constexpr std::size_t M = N / R;
    c t[R] = {((Rs % 2 == 0) ? O::lo_lo(y[(Rs / 2) * M + K], y[(Rs / 2) * M + K + 1])
                             : O::hi_hi(y[(Rs / 2) * M + K], y[(Rs / 2) * M + K + 1]))...};
    ((t[Rs] = twiddle2<N, Rs * K, Rs * (K + 1)>(t[Rs])), ...);
    single::template butterfly<R>(t);
    ((x[(K + Rs * M) / 2] = t[Rs]), ...);
  }

  template <std::size_t N, std::size_t R, std::size_t... Kh>
  SIG_ALWAYS_INLINE static auto combine_all(const c* y, c* x, std::index_sequence<Kh...>) noexcept -> void
  {
    (combine<N, R, 2 * Kh>(y, x, std::make_index_sequence<R>{}), ...);
  }

  template <std::size_t M, std::size_t R, std::size_t... A>
  SIG_ALWAYS_INLINE static auto subs(const cpx* in, c* y, std::index_sequence<A...>) noexcept -> void
  {
    (single::template run<M, R>(in + 2 * A, y + A * M), ...);
  }

  // x[j] holds X[2j], X[2j + 1].
  template <std::size_t N, std::size_t... J>
  SIG_ALWAYS_INLINE static auto put(const c* x, cpx* out, bool inverse, std::index_sequence<J...>) noexcept -> void
  {
    if (inverse)
    {
      // X[-2j - 1], X[-2j] are adjacent, in that order, except at j = 0.
      O::store_lo(out, x[0]);
      O::store_hi(out + N - 1, x[0]);
      ((J == 0 ? void() : O::store(out + N - 2 * J - 1, O::swap_halves(x[J]))), ...);
    }
    else
    {
      (O::store(out + 2 * J, x[J]), ...);
    }
  }

  // N a multiple of 4.
  template <std::size_t N>
  SIG_ALWAYS_INLINE static auto transform4(const cpx* in, cpx* out, bool inverse) noexcept -> void
  {
    constexpr std::size_t R = (N % 8 == 0) ? 4 : 2;
    c y[N / 2];
    c x[N / 2];
    subs<N / R, R>(in, y, std::make_index_sequence<R / 2>{});
    combine_all<N, R>(y, x, std::make_index_sequence<N / R / 2>{});
    put<N>(x, out, inverse, std::make_index_sequence<N / 2>{});
  }

  // N = 2M, M odd: y[k] holds output k of both sub-transforms.
  template <std::size_t N, std::size_t... K>
  SIG_ALWAYS_INLINE static auto combine_halves(const c* y, cpx* out, bool inverse, std::index_sequence<K...>) noexcept
      -> void
  {
    constexpr std::size_t M = N / 2;
    c sum[M];
    c dif[M];
    ((sum[K] = twiddle2<N, 0, K>(y[K])), ...);
    ((dif[K] = O::sub(sum[K], O::swap_halves(sum[K]))), ...);
    ((sum[K] = O::add(sum[K], O::swap_halves(sum[K]))), ...);
    // The low lanes: X[K] and X[K + M].
    if (inverse)
    {
      ((O::store_lo(out + (N - K) % N, sum[K]), O::store_lo(out + M - K, dif[K])), ...);
    }
    else
    {
      ((O::store_lo(out + K, sum[K]), O::store_lo(out + K + M, dif[K])), ...);
    }
  }

  template <std::size_t N>
  SIG_ALWAYS_INLINE static auto transform2(const cpx* in, cpx* out, bool inverse) noexcept -> void
  {
    c y[N / 2];
    single::template run<N / 2, 2>(in, y);
    combine_halves<N>(y, out, inverse, std::make_index_sequence<N / 2>{});
  }
};

template <typename T>
using kernel_t = void (*)(const std::complex<T>* in, std::complex<T>* out, bool inverse) noexcept;

// `Pair` is void on targets without two-value registers.
template <class O, class Pair, std::size_t N>
auto kernel(const std::complex<typename O::T>* in, std::complex<typename O::T>* out, bool inverse) noexcept -> void
{
  if constexpr (std::is_void_v<Pair> || N % 2 == 1)
  {
    codelet<O>::template transform<N>(in, out, inverse);
  }
  else if constexpr (N % 4 == 0)
  {
    paired<Pair>::template transform4<N>(in, out, inverse);
  }
  else
  {
    paired<Pair>::template transform2<N>(in, out, inverse);
  }
}

// The set of lengths for operations `O` with pair operations `Pair`.
template <class Pair>
[[nodiscard]] constexpr auto has_kernel(std::size_t n) noexcept -> bool
{
  return std::is_void_v<Pair> ? covers_scalar(n) : covers(n);
}

template <class O, class Pair, std::size_t... N>
constexpr auto make_kernels(std::index_sequence<N...>) noexcept -> std::array<kernel_t<typename O::T>, MAX_N + 1>
{
  return {(has_kernel<Pair>(N) ? &kernel<O, Pair, (has_kernel<Pair>(N) ? N : 1)> : nullptr)...};
}

// Kernel by length, null where there is none: for `covers` with pair
// operations, `covers_scalar` without.
template <class O, class Pair = void>
inline constexpr std::array<kernel_t<typename O::T>, MAX_N + 1> KERNELS =
    make_kernels<O, Pair>(std::make_index_sequence<MAX_N + 1>{});

} // namespace sig::detail::fft_small
