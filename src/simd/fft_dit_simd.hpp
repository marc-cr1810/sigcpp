// SPDX-License-Identifier: MIT
#pragma once

// Vector kernels for the decimation-in-time FFT in sig/fft/fft_dit.hpp: the
// `Kernels` its `execute` driver runs on a vector target.
//
// Written once against a small operations struct, so SSE4.1, AVX2, AVX-512
// and NEON run the same algorithm on the same tables and differ only in how a
// vector of K interleaved complex values is loaded, multiplied and transposed.
// Each target's translation unit instantiates it with its own `Ops` under its
// own compiler flags; nothing here names an instruction.
//
// `Ops` provides, for `v` holding K = Ops::K complex<T> values:
//   T                            float or double, the complex value's part
//   load / store                 unaligned, K complex
//   load_tw(p)                   one twiddle row slice: 2K values, aligned to their size
//   add / sub / scale(v, T)
//   tw_mul<Inv>(x, wr, wi)       x * w, or x * conj(w) when Inv, from duplicated rows
//   dup_re / dup_im              real or imaginary parts duplicated over each pair
//                                (to split compact twiddle rows, fft_dit::TW_COMPACT)
//   rot<Inv>(x)                  -i * x, or +i * x when Inv
//   pm_rot<Inv>(a, b, p, m)      p = a + rot(b), m = a - rot(b)
//   transpose(in, out)           K x K complex transpose, registers <-> lanes

#include "sig/fft/fft_dit.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace sig::simd::detail
{

namespace
{

// Instantiating the shared scalar stages with this type keeps each target's
// copy of them its own (see fft_dit::dit_stage).
struct dit_local_tag
{
};

template <class Ops>
struct fft_dit_simd
{
  using v = typename Ops::v;
  using T = typename Ops::T;
  static constexpr std::size_t K = Ops::K;
  static constexpr std::size_t ROW = sig::detail::fft_dit::TW_ROW;
  static constexpr std::size_t GROUP = sig::detail::fft_dit::TW_GROUP;
  static constexpr std::size_t RSTRIDE = sig::detail::fft_dit::TW_RSTRIDE;
  static constexpr bool COMPACT = sig::detail::fft_dit::TW_COMPACT;

  // x * w for the twiddle at `row`.
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto tw_apply(v x, const T* row) noexcept -> v
  {
    if constexpr (COMPACT)
    {
      const v w = Ops::load_tw(row);
      return Ops::template tw_mul<Inv>(x, Ops::dup_re(w), Ops::dup_im(w));
    }
    else
    {
      return Ops::template tw_mul<Inv>(x, Ops::load_tw(row), Ops::load_tw(row + ROW));
    }
  }
  static_assert(GROUP % K == 0, "a vector must not straddle a twiddle group");

  // Lane-wise natural-order DFT of four vectors.
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto dft4(v& y0, v& y1, v& y2, v& y3) noexcept -> void
  {
    const v a0 = Ops::add(y0, y2);
    const v a1 = Ops::sub(y0, y2);
    const v b0 = Ops::add(y1, y3);
    const v b1 = Ops::sub(y1, y3);
    y0 = Ops::add(a0, b0);
    y2 = Ops::sub(a0, b0);
    Ops::template pm_rot<Inv>(a1, b1, y1, y3);
  }

  // Lane-wise natural-order DFT of eight vectors, x[0..7] in and out.
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto dft8(v* x) noexcept -> void
  {
    v e0 = x[0];
    v e1 = x[2];
    v e2 = x[4];
    v e3 = x[6];
    v o0 = x[1];
    v o1 = x[3];
    v o2 = x[5];
    v o3 = x[7];
    dft4<Inv>(e0, e1, e2, e3);
    dft4<Inv>(o0, o1, o2, o3);
    // w_8^1 o = (o + rot o) / sqrt 2, w_8^3 o = (rot o - o) / sqrt 2; w_8^2 is
    // folded into the pm_rot below.
    constexpr T S = static_cast<T>(0.70710678118654752440L);
    o1 = Ops::scale(Ops::add(o1, Ops::template rot<Inv>(o1)), S);
    o3 = Ops::scale(Ops::sub(Ops::template rot<Inv>(o3), o3), S);
    x[0] = Ops::add(e0, o0);
    x[4] = Ops::sub(e0, o0);
    x[1] = Ops::add(e1, o1);
    x[5] = Ops::sub(e1, o1);
    Ops::template pm_rot<Inv>(e2, o2, x[2], x[6]);
    x[3] = Ops::add(e3, o3);
    x[7] = Ops::sub(e3, o3);
  }

  // w_16^k o from (cos, sin) of 2 pi k / 16: cos o + sin rot o.
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto tw16(v o, T c, T s) noexcept -> v
  {
    return Ops::add(Ops::scale(o, c), Ops::scale(Ops::template rot<Inv>(o), s));
  }

  // Lane-wise natural-order DFT of sixteen vectors: two of eight, even and
  // odd inputs, then the w_16 twiddles on the odd half.
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto dft16(v* x) noexcept -> void
  {
    constexpr T C1 = static_cast<T>(0.92387953251128675613L);
    constexpr T S1 = static_cast<T>(0.38268343236508977173L);
    constexpr T H = static_cast<T>(0.70710678118654752440L);
    v e[8];
    v o[8];
    for (std::size_t k = 0; k < 8; ++k)
    {
      e[k] = x[2 * k];
      o[k] = x[2 * k + 1];
    }
    dft8<Inv>(e);
    dft8<Inv>(o);
    o[1] = tw16<Inv>(o[1], C1, S1);
    o[2] = Ops::scale(Ops::add(o[2], Ops::template rot<Inv>(o[2])), H);
    o[3] = tw16<Inv>(o[3], S1, C1);
    o[4] = Ops::template rot<Inv>(o[4]);
    o[5] = tw16<Inv>(o[5], -S1, C1);
    o[6] = Ops::scale(Ops::sub(Ops::template rot<Inv>(o[6]), o[6]), H);
    o[7] = tw16<Inv>(o[7], -C1, S1);
    for (std::size_t k = 0; k < 8; ++k)
    {
      x[k] = Ops::add(e[k], o[k]);
      x[k + 8] = Ops::sub(e[k], o[k]);
    }
  }

  // Twiddle multiply of leg r at column j of a radix-R stage.
  template <bool Inv, unsigned R>
  SIG_ALWAYS_INLINE static auto leg(const std::complex<T>* p, const T* group, std::size_t jj, std::size_t r)
      noexcept -> v
  {
    const T* row = group + (r - 1) * RSTRIDE + 2 * jj;
    return tw_apply<Inv>(Ops::load(p), row);
  }

  template <bool Inv>
  static auto stage2(std::complex<T>* data, const T* tw, std::size_t n, std::size_t l) noexcept -> void
  {
    for (std::size_t base = 0; base < n; base += 2 * l)
    {
      std::complex<T>* p = data + base;
      for (std::size_t j = 0; j < l; j += K)
      {
        const T* group = tw + (j / GROUP) * RSTRIDE;
        const v x0 = Ops::load(p + j);
        const v x1 = leg<Inv, 2>(p + l + j, group, j % GROUP, 1);
        Ops::store(p + j, Ops::add(x0, x1));
        Ops::store(p + l + j, Ops::sub(x0, x1));
      }
    }
  }

  template <bool Inv>
  static auto stage4(std::complex<T>* data, const T* tw, std::size_t n, std::size_t l) noexcept -> void
  {
    for (std::size_t base = 0; base < n; base += 4 * l)
    {
      std::complex<T>* p = data + base;
      for (std::size_t j = 0; j < l; j += K)
      {
        const T* group = tw + (j / GROUP) * 3 * RSTRIDE;
        const std::size_t jj = j % GROUP;
        // Leg p holds residue bitrev_4(p): 0, 2, 1, 3.
        v x0 = Ops::load(p + j);
        v x1 = leg<Inv, 4>(p + 2 * l + j, group, jj, 1);
        v x2 = leg<Inv, 4>(p + l + j, group, jj, 2);
        v x3 = leg<Inv, 4>(p + 3 * l + j, group, jj, 3);
        dft4<Inv>(x0, x1, x2, x3);
        Ops::store(p + j, x0);
        Ops::store(p + l + j, x1);
        Ops::store(p + 2 * l + j, x2);
        Ops::store(p + 3 * l + j, x3);
      }
    }
  }

  template <bool Inv>
  static auto stage8(std::complex<T>* data, const T* tw, std::size_t n, std::size_t l) noexcept -> void
  {
    for (std::size_t base = 0; base < n; base += 8 * l)
    {
      std::complex<T>* p = data + base;
      for (std::size_t j = 0; j < l; j += K)
      {
        const T* group = tw + (j / GROUP) * 7 * RSTRIDE;
        const std::size_t jj = j % GROUP;
        // Leg p holds residue bitrev_8(p): 0, 4, 2, 6, 1, 5, 3, 7.
        v x[8];
        x[0] = Ops::load(p + j);
        x[4] = leg<Inv, 8>(p + l + j, group, jj, 4);
        x[2] = leg<Inv, 8>(p + 2 * l + j, group, jj, 2);
        x[6] = leg<Inv, 8>(p + 3 * l + j, group, jj, 6);
        x[1] = leg<Inv, 8>(p + 4 * l + j, group, jj, 1);
        x[5] = leg<Inv, 8>(p + 5 * l + j, group, jj, 5);
        x[3] = leg<Inv, 8>(p + 6 * l + j, group, jj, 3);
        x[7] = leg<Inv, 8>(p + 7 * l + j, group, jj, 7);
        dft8<Inv>(x);
        for (std::size_t q = 0; q < 8; ++q)
        {
          Ops::store(p + q * l + j, x[q]);
        }
      }
    }
  }

  // Whether the target asks for two vectors of columns a pass in the radix-3
  // and radix-5 stages (Ops::ODD_TWO_COLUMNS): NEON, with 32 registers and an
  // in-order core to feed. On AVX2, with 16, it spilled: 5-9% slower at 1200,
  // 1400, 3840 and 7500 points in float.
  static constexpr auto odd_two_columns() noexcept -> bool
  {
    if constexpr (requires { Ops::ODD_TWO_COLUMNS; })
    {
      return Ops::ODD_TWO_COLUMNS;
    }
    else
    {
      return false;
    }
  }

  // Odd radix P, legs in natural order, by the symmetric butterfly of
  // fft_dit::dft_odd run lane-wise: K columns per vector. Where the target
  // asks, radices 3 and 5 take two vectors of columns a pass, every load before any arithmetic and
  // every store after it: one column's butterfly is a single chain of
  // dependent operations, and on an in-order core (Cortex-A53) the next
  // column's could not start until it drained. The radix-3 stages took half
  // the stage time of a 2016-point transform that way.
  template <bool Inv, unsigned P>
  static auto stage_odd(std::complex<T>* data, const T* tw, std::size_t n, std::size_t l) noexcept -> void
  {
    constexpr std::size_t U = (P <= 5 && odd_two_columns()) ? 2 : 1;
    for (std::size_t base = 0; base < n; base += P * l)
    {
      std::complex<T>* p = data + base;
      std::size_t j = 0;
      for (; j + U * K <= l; j += U * K)
      {
        odd_columns<Inv, P, U>(p, tw, l, j);
      }
      for (; j < l; j += K)
      {
        odd_columns<Inv, P, 1>(p, tw, l, j);
      }
    }
  }

  // r += s cos(2 pi m / P), q += d sin(2 pi m / P), for a constant m; m = 0
  // (a composite P) adds s alone.
  template <unsigned P, unsigned M>
  SIG_ALWAYS_INLINE static auto odd_term(v& r, v& q, v s, v d) noexcept -> void
  {
    using c = sig::detail::fft_dit::odd_consts<T, P>;
    if constexpr (M == 0)
    {
      r = Ops::add(r, s);
    }
    else
    {
      r = Ops::madd(r, s, c::COS[M - 1]);
      q = Ops::madd(q, d, c::SIN[M - 1]);
    }
  }

  // Output pair U of the symmetric odd butterfly, before the rotation:
  // r = z0 + sum_k cos(2 pi k U / P) sum[k], q = sum_k sin(2 pi k U / P) dif[k],
  // k = 1 .. (P-1)/2 in that order. A fold over a compile-time k and U, so
  // every constant is known where it is used: written as loops over u and k,
  // GCC left them rolled at P = 11 and 13, computed (k u) mod P with a multiply
  // and subtract and loaded each constant as a scalar, one long chain through
  // all the outputs (radix 13 at 1183 points on a Cortex-A53).
  template <unsigned P, unsigned U, std::size_t... J>
  SIG_ALWAYS_INLINE static auto odd_rq(v z0, const v* sum, const v* dif, v& r, v& q, std::index_sequence<J...>) noexcept
      -> void
  {
    using c = sig::detail::fft_dit::odd_consts<T, P>;
    r = Ops::madd(z0, sum[1], c::COS[U - 1]);
    q = Ops::scale(dif[1], c::SIN[U - 1]);
    (odd_term<P, ((J + 2) * U) % P>(r, q, sum[J + 2], dif[J + 2]), ...);
  }

  template <unsigned P, unsigned U>
  SIG_ALWAYS_INLINE static auto odd_rq(v z0, const v* sum, const v* dif, v& r, v& q) noexcept -> void
  {
    odd_rq<P, U>(z0, sum, dif, r, q, std::make_index_sequence<(P - 1) / 2 - 1>{});
  }

  // Output pair U for each of M vectors of columns.
  template <bool Inv, unsigned P, std::size_t M, unsigned U>
  SIG_ALWAYS_INLINE static auto odd_pair_cols(
      const v* z0,
      const v (*sum)[(P + 1) / 2],
      const v (*dif)[(P + 1) / 2],
      v (*lo)[(P + 1) / 2],
      v (*hi)[(P + 1) / 2]) noexcept -> void
  {
    for (std::size_t m = 0; m < M; ++m)
    {
      v r;
      v q;
      odd_rq<P, U>(z0[m], sum[m], dif[m], r, q);
      const v rq = Ops::template rot<Inv>(q);
      lo[m][U] = Ops::add(r, rq);
      hi[m][U] = Ops::sub(r, rq);
    }
  }

  template <bool Inv, unsigned P, std::size_t M, std::size_t... U>
  SIG_ALWAYS_INLINE static auto odd_pairs_cols(
      const v* z0,
      const v (*sum)[(P + 1) / 2],
      const v (*dif)[(P + 1) / 2],
      v (*lo)[(P + 1) / 2],
      v (*hi)[(P + 1) / 2],
      std::index_sequence<U...>) noexcept -> void
  {
    (odd_pair_cols<Inv, P, M, U + 1>(z0, sum, dif, lo, hi), ...);
  }

  // U vectors of columns from j of one radix-P group of a stage.
  template <bool Inv, unsigned P, std::size_t U>
  SIG_ALWAYS_INLINE static auto odd_columns(std::complex<T>* p, const T* tw, std::size_t l, std::size_t j0) noexcept
      -> void
  {
    constexpr unsigned H = (P - 1) / 2;
    v x[U][P];
    for (std::size_t m = 0; m < U; ++m)
    {
      const std::size_t j = j0 + m * K;
      const T* group = tw + (j / GROUP) * (P - 1) * RSTRIDE;
      const std::size_t jj = j % GROUP;
      x[m][0] = Ops::load(p + j);
      for (unsigned r = 1; r < P; ++r)
      {
        x[m][r] = leg<Inv, P>(p + r * l + j, group, jj, r);
      }
    }
    v sum[U][H + 1];
    v dif[U][H + 1];
    v total[U];
    for (std::size_t m = 0; m < U; ++m)
    {
      total[m] = x[m][0];
      for (unsigned k = 1; k <= H; ++k)
      {
        sum[m][k] = Ops::add(x[m][k], x[m][P - k]);
        dif[m][k] = Ops::sub(x[m][k], x[m][P - k]);
        total[m] = Ops::add(total[m], sum[m][k]);
      }
    }
    // Fused multiply-adds, written out: the library builds with
    // -ffp-contract=off, so nothing is fused that the code does not ask for.
    v z0[U];
    for (std::size_t m = 0; m < U; ++m)
    {
      z0[m] = x[m][0];
    }
    v lo[U][H + 1];
    v hi[U][H + 1];
    odd_pairs_cols<Inv, P, U>(z0, sum, dif, lo, hi, std::make_index_sequence<H>{});
    for (std::size_t m = 0; m < U; ++m)
    {
      const std::size_t j = j0 + m * K;
      Ops::store(p + j, total[m]);
      for (unsigned u = 1; u <= H; ++u)
      {
        Ops::store(p + u * l + j, lo[m][u]);
        Ops::store(p + (P - u) * l + j, hi[m][u]);
      }
    }
  }

  // Lane-wise DFT of three, (a, b, c) in place.
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto dft3(v& a, v& b, v& c) noexcept -> void
  {
    const v sum = Ops::add(b, c);
    const v q = Ops::scale(Ops::sub(b, c), static_cast<T>(sig::detail::fft_dit::DFT3_S));
    const v r = Ops::madd(a, sum, T{-0.5});
    a = Ops::add(a, sum);
    Ops::template pm_rot<Inv>(r, q, b, c);
  }

  // x * exp(-+ i theta) for a constant theta.
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto twiddle_const(v x, long double c, long double s) noexcept -> v
  {
    return Ops::madd(Ops::scale(x, static_cast<T>(c)), Ops::template rot<Inv>(x), static_cast<T>(s));
  }

  // Lane-wise natural-order DFT of nine as fft_dit::dft9: three DFTs of
  // three down the columns x[a + 3b], the constant twiddles w_9^(a k1), three
  // along the rows, then a 3 x 3 transpose of the registers (free: the
  // compiler renames them). The Stockham radix-9 stages use it too.
  template <bool Inv>
  SIG_ALWAYS_INLINE static auto dft9(v* x) noexcept -> void
  {
    namespace fd = sig::detail::fft_dit;
    dft3<Inv>(x[0], x[3], x[6]);
    dft3<Inv>(x[1], x[4], x[7]);
    dft3<Inv>(x[2], x[5], x[8]);
    x[4] = twiddle_const<Inv>(x[4], fd::DFT9_C1, fd::DFT9_S1);
    x[5] = twiddle_const<Inv>(x[5], fd::DFT9_C2, fd::DFT9_S2);
    x[7] = twiddle_const<Inv>(x[7], fd::DFT9_C2, fd::DFT9_S2);
    x[8] = twiddle_const<Inv>(x[8], fd::DFT9_C4, fd::DFT9_S4);
    dft3<Inv>(x[0], x[1], x[2]);
    dft3<Inv>(x[3], x[4], x[5]);
    dft3<Inv>(x[6], x[7], x[8]);
    // x[3 k1 + k2] holds output k1 + 3 k2.
    v t = x[1];
    x[1] = x[3];
    x[3] = t;
    t = x[2];
    x[2] = x[6];
    x[6] = t;
    t = x[5];
    x[5] = x[7];
    x[7] = t;
  }

  template <bool Inv>
  static auto stage9(std::complex<T>* data, const T* tw, std::size_t n, std::size_t l) noexcept -> void
  {
    for (std::size_t base = 0; base < n; base += 9 * l)
    {
      std::complex<T>* p = data + base;
      for (std::size_t j = 0; j < l; j += K)
      {
        const T* group = tw + (j / GROUP) * 8 * RSTRIDE;
        const std::size_t jj = j % GROUP;
        v x[9];
        x[0] = Ops::load(p + j);
        for (unsigned r = 1; r < 9; ++r)
        {
          x[r] = leg<Inv, 9>(p + r * l + j, group, jj, r);
        }
        dft9<Inv>(x);
        for (unsigned u = 0; u < 9; ++u)
        {
          Ops::store(p + u * l + j, x[u]);
        }
      }
    }
  }

  // Lane-wise DFT of a prime p > 13 known at run time: the symmetric
  // butterfly of fft_dit::dft_prime on the same constant table, four outputs
  // u at a time. That keeps eight multiply-add chains in flight rather than
  // two, and each pass over j reads one table row in order: an index stepped
  // modulo p per output cost more than the arithmetic it fed.
  template <bool Inv>
  static auto dft_prime(v* x, unsigned p, const T* c) noexcept -> void
  {
    constexpr std::size_t HMAX = (sig::detail::fft_dit::MAX_PRIME_RADIX - 1) / 2;
    constexpr std::size_t B = sig::detail::fft_dit::PRIME_BLOCK;
    static_assert(B == 4, "the block below is written out for four outputs");
    const std::size_t h = (p - 1) / 2;
    v sum[HMAX + 1];
    v dif[HMAX + 1];
    v total = x[0];
    for (std::size_t j = 1; j <= h; ++j)
    {
      sum[j] = Ops::add(x[j], x[p - j]);
      dif[j] = Ops::sub(x[j], x[p - j]);
      total = Ops::add(total, sum[j]);
    }
    const v z0 = x[0];
    x[0] = total;
    for (std::size_t b = 0; b * B < h; ++b)
    {
      const T* row = c + b * h * 2 * B;
      v r0 = Ops::madd(z0, sum[1], row[0]);
      v r1 = Ops::madd(z0, sum[1], row[1]);
      v r2 = Ops::madd(z0, sum[1], row[2]);
      v r3 = Ops::madd(z0, sum[1], row[3]);
      v q0 = Ops::scale(dif[1], row[4]);
      v q1 = Ops::scale(dif[1], row[5]);
      v q2 = Ops::scale(dif[1], row[6]);
      v q3 = Ops::scale(dif[1], row[7]);
      for (std::size_t j = 2; j <= h; ++j)
      {
        row += 2 * B;
        r0 = Ops::madd(r0, sum[j], row[0]);
        r1 = Ops::madd(r1, sum[j], row[1]);
        r2 = Ops::madd(r2, sum[j], row[2]);
        r3 = Ops::madd(r3, sum[j], row[3]);
        q0 = Ops::madd(q0, dif[j], row[4]);
        q1 = Ops::madd(q1, dif[j], row[5]);
        q2 = Ops::madd(q2, dif[j], row[6]);
        q3 = Ops::madd(q3, dif[j], row[7]);
      }
      // Outputs past h have zero constants; only the real ones are kept.
      const std::size_t u = b * B + 1;
      Ops::template pm_rot<Inv>(r0, q0, x[u], x[p - u]);
      if (u + 1 <= h)
      {
        Ops::template pm_rot<Inv>(r1, q1, x[u + 1], x[p - u - 1]);
      }
      if (u + 2 <= h)
      {
        Ops::template pm_rot<Inv>(r2, q2, x[u + 2], x[p - u - 2]);
      }
      if (u + 3 <= h)
      {
        Ops::template pm_rot<Inv>(r3, q3, x[u + 3], x[p - u - 3]);
      }
    }
  }

  // A prime-radix stage, K columns per vector.
  template <bool Inv>
  static auto stage_prime(std::complex<T>* data, const T* tw, std::size_t n, std::size_t l, unsigned p) noexcept
      -> void
  {
    const T* c = tw + (p - 1) * sig::detail::fft_dit::TW_PER * l;
    for (std::size_t base = 0; base < n; base += p * l)
    {
      std::complex<T>* d = data + base;
      for (std::size_t j = 0; j < l; j += K)
      {
        const T* group = tw + (j / GROUP) * (p - 1) * RSTRIDE;
        const std::size_t jj = j % GROUP;
        v x[sig::detail::fft_dit::MAX_PRIME_RADIX];
        x[0] = Ops::load(d + j);
        for (unsigned r = 1; r < p; ++r)
        {
          const T* row = group + (r - 1) * RSTRIDE + 2 * jj;
          x[r] = tw_apply<Inv>(Ops::load(d + r * l + j), row);
        }
        dft_prime<Inv>(x, p, c);
        for (unsigned u = 0; u < p; ++u)
        {
          Ops::store(d + u * l + j, x[u]);
        }
      }
    }
  }

  // Out-of-place digit-reversing first pass, K groups per vector, over the
  // first `blocks * K` groups; `first` runs any remainder.
  //
  // The blocks of K consecutive groups are visited in a scrambled order -- a
  // walk with a prime step modulo the block count -- not in sequence. In
  // sequence, consecutive iterations store to digit-reversed addresses: for a
  // power of two, strides that land in the same cache sets, which measured
  // 2.5x slower than the same stores in random order -- the scattered write
  // pattern, not the scattering, is what costs. Scrambling the block order
  // breaks the stride and took the N = 65536 first pass from 68 us to 46 us on
  // AVX2. A prime above 13 is coprime to every block count a layout can have,
  // so the walk visits each block once. The loads stay unit-stride within each
  // vector.
  template <bool Inv, unsigned R>
  static auto first_vec(
      const std::complex<T>* in,
      std::complex<T>* out,
      const uint32_t* first_dest,
      std::size_t n,
      std::size_t blocks) noexcept -> void
  {
    constexpr std::size_t STEP_PRIME = 2654435761U;
    const std::size_t groups = n / R;
    const std::size_t step = ((blocks & (blocks - 1)) == 0) ? (STEP_PRIME & (blocks - 1)) : (STEP_PRIME % blocks);
    std::size_t at = 0;
    for (std::size_t b = 0; b < blocks; ++b)
    {
      const std::size_t c = K * at;
      at += step;
      at = (at >= blocks) ? at - blocks : at;
      v x[R];
      for (std::size_t t = 0; t < R; ++t)
      {
        x[t] = Ops::load(in + c + t * groups);
      }
      if constexpr (R == 4)
      {
        dft4<Inv>(x[0], x[1], x[2], x[3]);
      }
      else if constexpr (R == 8)
      {
        dft8<Inv>(x);
      }
      else
      {
        static_assert(R == 16);
        dft16<Inv>(x);
      }
      // x[k] holds output k of K groups; transpose each run of K outputs so a
      // register holds K consecutive outputs of one group.
      for (std::size_t k0 = 0; k0 < R; k0 += K)
      {
        v y[K];
        Ops::transpose(x + k0, y);
        for (std::size_t i = 0; i < K; ++i)
        {
          Ops::store(out + first_dest[c + i] + k0, y[i]);
        }
      }
    }
  }

  template <bool Inv>
  static auto first4_inplace(std::complex<T>* data, std::size_t n) noexcept -> void
  {
    // Groups of four are contiguous and already bit-reversed: transpose K
    // groups into lanes, run the DFT lane-wise, and transpose back.
    const std::size_t groups = n / 4;
    std::size_t g = 0;
    for (; g + K <= groups; g += K)
    {
      std::complex<T>* d = data + 4 * g;
      v rows[4];
      v cols[4];
      for (std::size_t k0 = 0; k0 < 4; k0 += K)
      {
        v in_rows[K];
        for (std::size_t i = 0; i < K; ++i)
        {
          in_rows[i] = Ops::load(d + 4 * i + k0);
        }
        Ops::transpose(in_rows, cols + k0);
      }
      // cols[k] holds element k of K groups, in bit-reversed order 0, 2, 1, 3.
      v y0 = cols[0];
      v y1 = cols[2];
      v y2 = cols[1];
      v y3 = cols[3];
      dft4<Inv>(y0, y1, y2, y3);
      const v res[4] = {y0, y1, y2, y3};
      for (std::size_t k0 = 0; k0 < 4; k0 += K)
      {
        Ops::transpose(res + k0, rows);
        for (std::size_t i = 0; i < K; ++i)
        {
          Ops::store(d + 4 * i + k0, rows[i]);
        }
      }
    }
    sig::detail::fft_dit::first4_inplace(data, n, Inv, g);
  }

  static auto stage(
      std::complex<T>* data,
      const T* tw,
      std::size_t n,
      std::size_t sub_len,
      std::size_t radix,
      bool inverse) noexcept -> void
  {
    if (sub_len % K != 0)
    {
      sig::detail::fft_dit::dit_stage<T, dit_local_tag>(data, tw, n, sub_len, static_cast<unsigned>(radix), inverse);
      return;
    }
    switch (radix)
    {
    case 2:
      inverse ? stage2<true>(data, tw, n, sub_len) : stage2<false>(data, tw, n, sub_len);
      return;
    case 4:
      inverse ? stage4<true>(data, tw, n, sub_len) : stage4<false>(data, tw, n, sub_len);
      return;
    case 8:
      inverse ? stage8<true>(data, tw, n, sub_len) : stage8<false>(data, tw, n, sub_len);
      return;
    case 3:
      inverse ? stage_odd<true, 3>(data, tw, n, sub_len) : stage_odd<false, 3>(data, tw, n, sub_len);
      return;
    case 5:
      inverse ? stage_odd<true, 5>(data, tw, n, sub_len) : stage_odd<false, 5>(data, tw, n, sub_len);
      return;
    case 7:
      inverse ? stage_odd<true, 7>(data, tw, n, sub_len) : stage_odd<false, 7>(data, tw, n, sub_len);
      return;
    case 9:
      inverse ? stage9<true>(data, tw, n, sub_len) : stage9<false>(data, tw, n, sub_len);
      return;
    case 11:
      inverse ? stage_odd<true, 11>(data, tw, n, sub_len) : stage_odd<false, 11>(data, tw, n, sub_len);
      return;
    case 13:
      inverse ? stage_odd<true, 13>(data, tw, n, sub_len) : stage_odd<false, 13>(data, tw, n, sub_len);
      return;
    default:
      inverse ? stage_prime<true>(data, tw, n, sub_len, static_cast<unsigned>(radix))
              : stage_prime<false>(data, tw, n, sub_len, static_cast<unsigned>(radix));
      return;
    }
  }

  template <unsigned R>
  static auto first(
      const std::complex<T>* in,
      std::complex<T>* out,
      const uint32_t* first_dest,
      std::size_t n,
      bool inverse) noexcept -> void
  {
    const std::size_t blocks = (n / R) / K;
    if (blocks > 0)
    {
      inverse ? first_vec<true, R>(in, out, first_dest, n, blocks) : first_vec<false, R>(in, out, first_dest, n, blocks);
    }
    sig::detail::fft_dit::first_pass<R, T, uint32_t, dit_local_tag>(in, out, first_dest, n, inverse, blocks * K);
  }

  static auto first4_inplace(std::complex<T>* data, std::size_t n, bool inverse) noexcept -> void
  {
    inverse ? first4_inplace<true>(data, n) : first4_inplace<false>(data, n);
  }
};

} // namespace

} // namespace sig::simd::detail
