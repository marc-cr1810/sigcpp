// SPDX-License-Identifier: MIT
#pragma once

// Vector kernels for the Stockham auto-sort FFT that `fft_plan_t` runs on
// lengths the decimation-in-time path does not cover: odd and twice-odd
// lengths whose factors are 2, 3, 5, 7, 11 and 13 (radix 9 for pairs of 3s).
//
// Written once against the same operations struct as fft_dit_simd.hpp, so
// SSE4.1, AVX2, AVX-512 and NEON run one algorithm. A stage of radix R at
// sub-length L reads, for group q < M = N / (R L) and column k < L,
//
//   z_j = src[(q + j M) L + k] * w^(j k),   w = exp(-+2 pi i / (R L))
//
// and writes the R-point DFT of z to dst[q R L + u L + k], u < R.
//
// Two shapes, because one of them always has unit-stride legs:
//
// * L >= K: vectorize along k. Each leg and each output row is contiguous.
//   When K does not divide L, the last vector starts at L - K and recomputes
//   up to K - 1 columns. That is safe because every stage is out of place
//   (src != dst), and it replaces what used to be a scalar loop over the
//   remainder: at L = 5 on AVX2 that loop was a fifth of the stage.
//
// * L == 1: every twiddle is 1 and k has one value, so vectorize across the
//   groups q instead, which are contiguous in every leg. The K groups' outputs
//   are R contiguous values each, so K x K transposes turn lanes back into
//   runs. Until this kernel, only radix 2 and 4 had a vector form here, and an
//   odd length's whole first pass ran scalar.
//
// What is left scalar: groups past the last whole vector at L == 1, and
// stages with 1 < L < K, which no length the planner emits reaches on a
// K <= 4 target except N = 6.
//
// A prime radix above 13 has no butterfly of its own: R = 0 in the templates
// below, the radix comes at run time, and the butterfly is fft_dit_simd's
// dft_prime. Its constants follow the stage's twiddles in the plan's table,
// at tw + (p - 1) L, laid out as fft_dit::fill_prime_consts lays them out.
//
// `Ops` needs, beyond what fft_dit_simd uses: dup_re / dup_im (the real or
// imaginary part of each complex, duplicated over its pair) and
// madd(acc, x, s) = acc + x * s.

#include "sig/fft/fft_dit.hpp"
#include "simd/fft_dit_simd.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <utility>

namespace sig::simd::detail
{

namespace
{

// Portable reference for one butterfly, natural order in and out. Used for the
// scalar remainders and by the scalar target, so every path computes the same
// arithmetic in the same order up to vector width.
template <unsigned R, typename T>
SIG_ALWAYS_INLINE auto stockham_dft_scalar(std::complex<T>* x, bool inverse) noexcept -> void
{
  sig::detail::fft_dit::dft<R>(x, inverse);
}

// The constants of a prime-radix stage (R = 0): after its (p - 1) L twiddles.
template <typename T>
SIG_ALWAYS_INLINE auto stockham_prime_consts(const std::complex<T>* tw, unsigned p, std::size_t l) noexcept -> const T*
{
  return reinterpret_cast<const T*>(tw + (p - 1) * l);
}

// R = 0: prime radix `p` at run time.
template <unsigned R, typename T>
auto stockham_stage_scalar(
    const std::complex<T>* src,
    std::complex<T>* dst,
    const std::complex<T>* tw,
    std::size_t l,
    std::size_t m,
    std::size_t q_begin,
    bool inverse,
    unsigned p = R) noexcept -> void
{
  const unsigned rr = (R != 0) ? R : p;
  std::array<std::complex<T>, (R != 0) ? R : sig::detail::fft_dit::MAX_PRIME_RADIX> x{};
  for (std::size_t q = q_begin; q < m; ++q)
  {
    for (std::size_t k = 0; k < l; ++k)
    {
      x[0] = src[q * l + k];
      for (std::size_t j = 1; j < rr; ++j)
      {
        const std::complex<T> v = src[(q + j * m) * l + k];
        const std::complex<T> w = (l == 1) ? std::complex<T>{T{1}, T{0}} : tw[(j - 1) * l + k];
        // Spelled out (fft_dit::tw_mul): std::complex's operator* calls
        // __mulsc3 / __muldc3 for its NaN and infinity handling.
        x[j] = sig::detail::fft_dit::tw_mul(v, w, inverse);
      }
      if constexpr (R == 0)
      {
        sig::detail::fft_dit::dft_prime(x.data(), rr, stockham_prime_consts(tw, rr, l), inverse);
      }
      else
      {
        stockham_dft_scalar<R>(x.data(), inverse);
      }
      for (std::size_t u = 0; u < rr; ++u)
      {
        dst[q * rr * l + u * l + k] = x[u];
      }
    }
  }
}

template <class Ops>
struct fft_stockham_simd
{
  using v = typename Ops::v;
  using T = typename Ops::T;
  static constexpr std::size_t K = Ops::K;

  template <bool Inv>
  SIG_ALWAYS_INLINE static auto cmul(v x, v w) noexcept -> v
  {
    return Ops::template tw_mul<Inv>(x, Ops::dup_re(w), Ops::dup_im(w));
  }

  // Lane-wise natural-order DFT of R vectors (p when R = 0), in place.
  template <bool Inv, unsigned R>
  SIG_ALWAYS_INLINE static auto dft(v* x, unsigned p, const T* c) noexcept -> void
  {
    if constexpr (R == 0)
    {
      fft_dit_simd<Ops>::template dft_prime<Inv>(x, p, c);
    }
    else
    {
      dft<Inv, R>(x);
    }
  }

  template <bool Inv, unsigned R>
  SIG_ALWAYS_INLINE static auto dft(v* x) noexcept -> void
  {
    if constexpr (R == 2)
    {
      const v a = x[0];
      x[0] = Ops::add(a, x[1]);
      x[1] = Ops::sub(a, x[1]);
    }
    else if constexpr (R == 4)
    {
      const v a0 = Ops::add(x[0], x[2]);
      const v a1 = Ops::sub(x[0], x[2]);
      const v b0 = Ops::add(x[1], x[3]);
      const v b1 = Ops::sub(x[1], x[3]);
      x[0] = Ops::add(a0, b0);
      x[2] = Ops::sub(a0, b0);
      Ops::template pm_rot<Inv>(a1, b1, x[1], x[3]);
    }
    else if constexpr (R == 9)
    {
      // Three by three, as the decimation-in-time stages: fewer operations
      // than the symmetric butterfly below at R = 9.
      fft_dit_simd<Ops>::template dft9<Inv>(x);
    }
    else
    {
      // Symmetric butterfly (fft_dit::dft_odd): pairing z_j with z_{R-j}
      // leaves (R-1)/2 sums and differences scaled by reals. Holds for any
      // odd R, prime or not.
      static_assert(R % 2 == 1, "radix must be 2, 4 or odd");
      constexpr unsigned H = (R - 1) / 2;
      v sum[H + 1];
      v dif[H + 1];
      v total = x[0];
      for (unsigned j = 1; j <= H; ++j)
      {
        sum[j] = Ops::add(x[j], x[R - j]);
        dif[j] = Ops::sub(x[j], x[R - j]);
        total = Ops::add(total, sum[j]);
      }
      const v z0 = x[0];
      x[0] = total;
      odd_pairs<Inv, R>(x, z0, sum, dif, std::make_index_sequence<H>{});
    }
  }

  // Outputs u and R - u of the symmetric butterfly, each u a constant
  // (fft_dit_simd::odd_rq).
  template <bool Inv, unsigned R, std::size_t... U>
  SIG_ALWAYS_INLINE static auto odd_pairs(v* x, v z0, const v* sum, const v* dif, std::index_sequence<U...>) noexcept
      -> void
  {
    (odd_pair<Inv, R, U + 1>(x, z0, sum, dif), ...);
  }

  template <bool Inv, unsigned R, unsigned U>
  SIG_ALWAYS_INLINE static auto odd_pair(v* x, v z0, const v* sum, const v* dif) noexcept -> void
  {
    v r;
    v q;
    fft_dit_simd<Ops>::template odd_rq<R, U>(z0, sum, dif, r, q);
    Ops::template pm_rot<Inv>(r, q, x[U], x[R - U]);
  }

  // Vectors a radix-R butterfly holds (R = 0: the largest prime radix).
  static constexpr unsigned slots(unsigned r) noexcept
  {
    return (r != 0) ? r : sig::detail::fft_dit::MAX_PRIME_RADIX;
  }

  // L >= K, vectorized along k.
  template <bool Inv, unsigned R>
  SIG_NOINLINE static auto stage_k(
      const std::complex<T>* src,
      std::complex<T>* dst,
      const std::complex<T>* tw,
      std::size_t l,
      std::size_t m,
      unsigned p) noexcept -> void
  {
    const unsigned rr = (R != 0) ? R : p;
    const T* c = (R != 0) ? nullptr : stockham_prime_consts(tw, rr, l);
    for (std::size_t q = 0; q < m; ++q)
    {
      const std::complex<T>* s = src + q * l;
      std::complex<T>* d = dst + q * rr * l;
      std::size_t k = 0;
      while (true)
      {
        v x[slots(R)];
        x[0] = Ops::load(s + k);
        for (unsigned j = 1; j < rr; ++j)
        {
          x[j] = cmul<Inv>(Ops::load(s + j * m * l + k), Ops::load(tw + (j - 1) * l + k));
        }
        dft<Inv, R>(x, rr, c);
        for (unsigned u = 0; u < rr; ++u)
        {
          Ops::store(d + u * l + k, x[u]);
        }
        if (k + K == l)
        {
          break;
        }
        k += K;
        // The last vector overlaps the one before it rather than running the
        // remainder scalar; see the header comment.
        k = (k + K > l) ? l - K : k;
      }
    }
  }

  // L == 1, vectorized across groups.
  template <bool Inv, unsigned R>
  SIG_NOINLINE static auto stage_l1(
      const std::complex<T>* src,
      std::complex<T>* dst,
      const std::complex<T>* tw,
      std::size_t m,
      unsigned p) noexcept -> void
  {
    const unsigned rr = (R != 0) ? R : p;
    const T* c = (R != 0) ? nullptr : stockham_prime_consts(tw, rr, 1);
    std::size_t q = 0;
    for (; q + K <= m; q += K)
    {
      v x[slots(R)];
      for (unsigned j = 0; j < rr; ++j)
      {
        x[j] = Ops::load(src + j * m + q);
      }
      dft<Inv, R>(x, rr, c);
      // Lane i of x[u] is output u of group q + i, which belongs at
      // dst[(q + i) R + u]. Transpose rows u0 .. u0 + K - 1 so a register
      // holds K consecutive outputs of one group. A last block of fewer than K
      // rows still stores K values: the extra ones land in the next group's
      // outputs, which the next lane's store (or the next iteration) rewrites.
      // Only the final group of the stage has no next group, so the very last
      // vector writes its short block through a buffer instead.
      const bool spill_ok = q + K < m;
      v blocks[(slots(R) + K - 1) / K][K];
      for (unsigned u0 = 0; u0 < rr; u0 += K)
      {
        v rows[K];
        for (std::size_t t = 0; t < K; ++t)
        {
          rows[t] = (u0 + t < rr) ? x[u0 + t] : Ops::sub(x[0], x[0]);
        }
        Ops::transpose(rows, blocks[u0 / K]);
      }
      for (std::size_t i = 0; i < K; ++i)
      {
        std::complex<T>* out = dst + (q + i) * rr;
        for (unsigned u0 = 0; u0 < rr; u0 += K)
        {
          const std::size_t count = (rr - u0 < K) ? rr - u0 : K;
          if (count == K || spill_ok || i + 1 < K)
          {
            Ops::store(out + u0, blocks[u0 / K][i]);
          }
          else
          {
            alignas(64) std::complex<T> tmp[K];
            Ops::store(tmp, blocks[u0 / K][i]);
            for (std::size_t t = 0; t < count; ++t)
            {
              out[u0 + t] = tmp[t];
            }
          }
        }
      }
    }
    stockham_stage_scalar<R>(src, dst, tw, 1, m, q, Inv, rr);
  }

  template <bool Inv, unsigned R>
  static auto run(
      const std::complex<T>* src,
      std::complex<T>* dst,
      const std::complex<T>* tw,
      std::size_t l,
      std::size_t m,
      unsigned p = R) noexcept -> void
  {
    if (l == 1)
    {
      stage_l1<Inv, R>(src, dst, tw, m, p);
    }
    else if (l >= K)
    {
      stage_k<Inv, R>(src, dst, tw, l, m, p);
    }
    else
    {
      stockham_stage_scalar<R>(src, dst, tw, l, m, 0, Inv, p);
    }
  }

  template <bool Inv>
  static auto run(
      const std::complex<T>* src,
      std::complex<T>* dst,
      const std::complex<T>* tw,
      std::size_t radix,
      std::size_t l,
      std::size_t m) noexcept -> void
  {
    switch (radix)
    {
    case 2:
      run<Inv, 2>(src, dst, tw, l, m);
      return;
    case 3:
      run<Inv, 3>(src, dst, tw, l, m);
      return;
    case 4:
      run<Inv, 4>(src, dst, tw, l, m);
      return;
    case 5:
      run<Inv, 5>(src, dst, tw, l, m);
      return;
    case 7:
      run<Inv, 7>(src, dst, tw, l, m);
      return;
    case 9:
      run<Inv, 9>(src, dst, tw, l, m);
      return;
    case 11:
      run<Inv, 11>(src, dst, tw, l, m);
      return;
    case 13:
      run<Inv, 13>(src, dst, tw, l, m);
      return;
    default:
      // A prime above 13 (fft_dit::is_prime_radix): its constants follow
      // the twiddles, so `tw` is the stage's table even at L == 1.
      if (sig::detail::fft_dit::is_prime_radix(radix) && radix <= sig::detail::fft_dit::MAX_PRIME_RADIX &&
          tw != nullptr)
      {
        run<Inv, 0>(src, dst, tw, l, m, static_cast<unsigned>(radix));
      }
      return;
    }
  }

  static auto stage(
      const std::complex<T>* src,
      std::complex<T>* dst,
      const std::complex<T>* tw,
      std::size_t radix,
      std::size_t l,
      std::size_t m,
      bool inverse) noexcept -> void
  {
    inverse ? run<true>(src, dst, tw, radix, l, m) : run<false>(src, dst, tw, radix, l, m);
  }
};

// The scalar target's Stockham stage: the same plan and order of operations,
// one column at a time.
template <typename T>
auto stockham_stage_portable(
    const std::complex<T>* src,
    std::complex<T>* dst,
    const std::complex<T>* tw,
    std::size_t radix,
    std::size_t l,
    std::size_t m,
    bool inverse) noexcept -> void
{
  switch (radix)
  {
  case 2:
    stockham_stage_scalar<2>(src, dst, tw, l, m, 0, inverse);
    return;
  case 3:
    stockham_stage_scalar<3>(src, dst, tw, l, m, 0, inverse);
    return;
  case 4:
    stockham_stage_scalar<4>(src, dst, tw, l, m, 0, inverse);
    return;
  case 5:
    stockham_stage_scalar<5>(src, dst, tw, l, m, 0, inverse);
    return;
  case 7:
    stockham_stage_scalar<7>(src, dst, tw, l, m, 0, inverse);
    return;
  case 9:
    stockham_stage_scalar<9>(src, dst, tw, l, m, 0, inverse);
    return;
  case 11:
    stockham_stage_scalar<11>(src, dst, tw, l, m, 0, inverse);
    return;
  case 13:
    stockham_stage_scalar<13>(src, dst, tw, l, m, 0, inverse);
    return;
  default:
    if (sig::detail::fft_dit::is_prime_radix(radix) && radix <= sig::detail::fft_dit::MAX_PRIME_RADIX &&
        tw != nullptr)
    {
      stockham_stage_scalar<0>(src, dst, tw, l, m, 0, inverse, static_cast<unsigned>(radix));
    }
    return;
  }
}

} // namespace

} // namespace sig::simd::detail
