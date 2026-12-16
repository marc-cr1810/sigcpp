#pragma once

#include "sig/core/config.hpp"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>

namespace sig::simd::detail
{

// Internal linkage: every per-ISA target compiles this with its own
// instruction set (tools/check_target_symbols.sh).
namespace
{

// Direct cross-correlation, r[k] = sum_n x[n + k] * conj(y[n]), for `count`
// lags from `lo`, each summed over the n where both are defined.
//
// One call covers every lag, so dispatch is paid once rather than per lag (a
// per-lag dot product cost 11 ns for an 8-sample y on AVX2, nearly all of it
// call and reduction overhead). The lags go B at a time: for each n, y[n] is
// broadcast against x[n + k0 ... n + k0 + B), so the vector lanes run across
// lags, each lane its own accumulator summing in order of n. Nothing is
// reduced across lanes or reassociated. The compiler's own vectorization of
// such a loop (with the project's -ffp-contract=off) gave unfused, shuffled
// code at 2.7 ns a lag for 8 complex products, so each target passes its
// intrinsics in as `Ops`.
//
// A block whose lags all overlap the whole of y runs straight through. At the
// ends the lags overlap y on different ranges: for a y of up to EDGE_PAD
// samples the block runs over the union of those ranges against a copy of
// the ends of x padded with zeros, so it stays vectorized; for a longer y it
// runs over their common range and each lag adds its few remaining products
// one by one, which is then a small share of the work.
//
// Ops is the target's vector type for T: V, lane count W, zero(), set1(),
// loadu(), store(), fma(a, b, c) = a * b + c (two roundings where the target
// has no fused multiply-add) and, for complex lanes, add_swapneg(p, q) =
// p + (q.im, -q.re) per complex pair. NACC vectors of lags per block.

[[nodiscard]] SIG_ALWAYS_INLINE auto xcorr_n0(std::ptrdiff_t k) noexcept -> std::ptrdiff_t
{
  return k < 0 ? -k : 0;
}

[[nodiscard]] SIG_ALWAYS_INLINE auto xcorr_n1(std::ptrdiff_t k, std::ptrdiff_t nx, std::ptrdiff_t ny) noexcept
    -> std::ptrdiff_t
{
  return std::min(ny, nx - k);
}

inline constexpr std::ptrdiff_t XCORR_EDGE_PAD = 640;

// B lags against y[n_lo .. n_hi), x at xs (xs[E * j] is x[k0 + j]), into dst
// (B lags of E reals).
// Lags per block, for the planner's estimate of the kernel's work.
// Products summed in one run before they are added to a lag's total.
constexpr std::ptrdiff_t XCORR_CHUNK = 512;

template <class Ops, std::size_t NACC, bool C>
constexpr auto xcorr_block_lags() noexcept -> uint16_t
{
  return static_cast<uint16_t>(std::max<std::size_t>(1, Ops::W / (C ? 2 : 1)) * NACC);
}

template <class Ops, std::size_t NACC, bool C, class T>
SIG_ALWAYS_INLINE auto xcorr_block(
    const T* __restrict xs,
    const T* __restrict y,
    std::ptrdiff_t n_lo,
    std::ptrdiff_t n_hi,
    T* __restrict dst) noexcept -> void
{
  constexpr std::size_t W = Ops::W;
  constexpr std::size_t E = C ? 2 : 1;
  constexpr std::size_t B = std::max<std::size_t>(1, W / E) * NACC;
  constexpr std::size_t NV = B * E / W;
  using V = typename Ops::V;
  // Each lane sums one lag's products in order. Over a long y that one
  // running sum loses accuracy like sqrt(n) epsilon of the total, so the
  // products are summed XCORR_CHUNK at a time and the chunks added up
  // (fma by one is an exact add): about sqrt(n / XCORR_CHUNK) as much error
  // at one extra add per chunk.
  if constexpr (!C)
  {
    V a[NV];
    for (std::ptrdiff_t c0 = n_lo; c0 < n_hi || c0 == n_lo; c0 += XCORR_CHUNK)
    {
      const std::ptrdiff_t c1 = std::min(c0 + XCORR_CHUNK, n_hi);
      V c[NV];
#pragma GCC unroll 16
      for (std::size_t i = 0; i < NV; ++i)
      {
        c[i] = Ops::zero();
      }
      for (std::ptrdiff_t n = c0; n < c1; ++n)
      {
        const V yv = Ops::set1(y[n]);
        const T* xn = xs + n;
#pragma GCC unroll 16
        for (std::size_t i = 0; i < NV; ++i)
        {
          c[i] = Ops::fma(Ops::loadu(xn + i * W), yv, c[i]);
        }
      }
      if (c0 == n_lo)
      {
#pragma GCC unroll 16
        for (std::size_t i = 0; i < NV; ++i)
        {
          a[i] = c[i];
        }
      }
      else
      {
        const V one = Ops::set1(T{1});
#pragma GCC unroll 16
        for (std::size_t i = 0; i < NV; ++i)
        {
          a[i] = Ops::fma(c[i], one, a[i]);
        }
      }
    }
#pragma GCC unroll 16
    for (std::size_t i = 0; i < NV; ++i)
    {
      Ops::store(dst + i * W, a[i]);
    }
  }
  else
  {
    // p += x * yr and q += x * yi hold everything:
    //   re r = sum xr yr + xi yi = p.re + q.im
    //   im r = sum xi yr - xr yi = p.im - q.re
    V p[NV];
    V q[NV];
    for (std::ptrdiff_t c0 = n_lo; c0 < n_hi || c0 == n_lo; c0 += XCORR_CHUNK)
    {
      const std::ptrdiff_t c1 = std::min(c0 + XCORR_CHUNK, n_hi);
      V cp[NV];
      V cq[NV];
#pragma GCC unroll 16
      for (std::size_t i = 0; i < NV; ++i)
      {
        cp[i] = Ops::zero();
        cq[i] = Ops::zero();
      }
      for (std::ptrdiff_t n = c0; n < c1; ++n)
      {
        const V yr = Ops::set1(y[2 * n]);
        const V yi = Ops::set1(y[2 * n + 1]);
        const T* xn = xs + 2 * n;
#pragma GCC unroll 16
        for (std::size_t i = 0; i < NV; ++i)
        {
          const V xv = Ops::loadu(xn + i * W);
          cp[i] = Ops::fma(xv, yr, cp[i]);
          cq[i] = Ops::fma(xv, yi, cq[i]);
        }
      }
      if (c0 == n_lo)
      {
#pragma GCC unroll 16
        for (std::size_t i = 0; i < NV; ++i)
        {
          p[i] = cp[i];
          q[i] = cq[i];
        }
      }
      else
      {
        const V one = Ops::set1(T{1});
#pragma GCC unroll 16
        for (std::size_t i = 0; i < NV; ++i)
        {
          p[i] = Ops::fma(cp[i], one, p[i]);
          q[i] = Ops::fma(cq[i], one, q[i]);
        }
      }
    }
    if constexpr (W >= 2)
    {
#pragma GCC unroll 16
      for (std::size_t i = 0; i < NV; ++i)
      {
        Ops::store(dst + i * W, Ops::add_swapneg(p[i], q[i]));
      }
    }
    else
    {
      // One real a vector: lanes alternate re and im.
#pragma GCC unroll 16
      for (std::size_t i = 0; i < NV; i += 2)
      {
        dst[i] = p[i] + q[i + 1];
        dst[i + 1] = p[i + 1] - q[i];
      }
    }
  }
}

template <class Ops, std::size_t NACC, bool C, class T>
inline auto xcorr_direct_kernel(
    const T* __restrict x,
    std::size_t nx_,
    const T* __restrict y,
    std::size_t ny_,
    std::ptrdiff_t lo,
    std::size_t count,
    T* __restrict out) noexcept -> void
{
  constexpr std::size_t W = Ops::W;
  constexpr std::size_t E = C ? 2 : 1;
  constexpr std::size_t B = std::max<std::size_t>(1, W / E) * NACC;
  constexpr auto SB = static_cast<std::ptrdiff_t>(B);
  const auto nx = static_cast<std::ptrdiff_t>(nx_);
  const auto ny = static_cast<std::ptrdiff_t>(ny_);
  const std::ptrdiff_t end = lo + static_cast<std::ptrdiff_t>(count);

  // Zero-padded ends of x: the left one holds x[-(B - 1) ... ny + B - 1), the
  // right one x[nx - ny - B + 1 ... nx + B - 1), each a run of ny + 2B - 2.
  const std::ptrdiff_t pad_len = ny + 2 * SB - 2;
  const bool padded = pad_len <= XCORR_EDGE_PAD;
  alignas(64) T left[E * XCORR_EDGE_PAD];
  alignas(64) T right[E * XCORR_EDGE_PAD];
  const std::ptrdiff_t left_base = -(SB - 1);
  const std::ptrdiff_t right_base = nx - ny - SB + 1;
  bool have_left = false;
  bool have_right = false;
  const auto fill = [&](T* buf, std::ptrdiff_t base) noexcept {
    for (std::ptrdiff_t i = 0; i < pad_len; ++i)
    {
      const std::ptrdiff_t j = base + i;
      const bool in = j >= 0 && j < nx;
      for (std::size_t e = 0; e < E; ++e)
      {
        buf[static_cast<std::size_t>(i) * E + e] = in ? x[static_cast<std::size_t>(j) * E + e] : T{};
      }
    }
  };

  alignas(64) T tmp[E * B];
  for (std::ptrdiff_t k0 = lo; k0 < end; k0 += SB)
  {
    const auto b = static_cast<std::size_t>(std::min(SB, end - k0));
    T* dst = b == B ? out : tmp;
    if (k0 >= 0 && k0 + SB - 1 <= nx - ny)
    {
      xcorr_block<Ops, NACC, C>(x + E * static_cast<std::size_t>(k0), y, 0, ny, dst);
    }
    else if (padded)
    {
      const std::ptrdiff_t n_lo = xcorr_n0(k0 + SB - 1);
      const std::ptrdiff_t n_hi = xcorr_n1(k0, nx, ny);
      const T* xs = nullptr;
      if (k0 < 0)
      {
        if (!have_left)
        {
          fill(left, left_base);
          have_left = true;
        }
        xs = left + E * static_cast<std::size_t>(k0 - left_base);
      }
      else
      {
        if (!have_right)
        {
          fill(right, right_base);
          have_right = true;
        }
        xs = right + E * static_cast<std::size_t>(k0 - right_base);
      }
      if (n_hi > n_lo)
      {
        xcorr_block<Ops, NACC, C>(xs, y, n_lo, n_hi, dst);
      }
      else
      {
        std::fill_n(dst, E * B, T{});
      }
    }
    else
    {
      const std::ptrdiff_t c0 = xcorr_n0(k0);
      const std::ptrdiff_t c1 = xcorr_n1(k0 + SB - 1, nx, ny);
      if (c1 > c0)
      {
        xcorr_block<Ops, NACC, C>(x + static_cast<std::ptrdiff_t>(E) * k0, y, c0, c1, dst);
      }
      else
      {
        std::fill_n(dst, E * B, T{});
      }
      for (std::size_t j = 0; j < b; ++j)
      {
        const std::ptrdiff_t k = k0 + static_cast<std::ptrdiff_t>(j);
        const std::ptrdiff_t n0 = xcorr_n0(k);
        const std::ptrdiff_t n1 = xcorr_n1(k, nx, ny);
        // The products outside the common range: before it and after it, or
        // all of them when there is none.
        const std::ptrdiff_t e0 = c1 > c0 ? std::min(c0, n1) : n1;
        const std::ptrdiff_t s1 = c1 > c0 ? std::max(c1, n0) : n1;
        const auto add = [&](std::ptrdiff_t a, std::ptrdiff_t e) noexcept {
          if constexpr (C)
          {
            T sr = T{};
            T si = T{};
            for (std::ptrdiff_t n = a; n < e; ++n)
            {
              const T ar = x[2 * (n + k)], ai = x[2 * (n + k) + 1];
              const T br = y[2 * n], bi = y[2 * n + 1];
              sr += ar * br + ai * bi;
              si += ai * br - ar * bi;
            }
            dst[2 * j] += sr;
            dst[2 * j + 1] += si;
          }
          else
          {
            T sr = T{};
            for (std::ptrdiff_t n = a; n < e; ++n)
            {
              sr += x[n + k] * y[n];
            }
            dst[j] += sr;
          }
        };
        add(n0, e0);
        add(s1, n1);
      }
    }
    if (b < B)
    {
      std::copy_n(tmp, E * b, out);
    }
    out += E * b;
  }
}

template <class Ops, std::size_t NACC, class T>
inline auto xcorr_direct_real(
    const T* x, std::size_t nx, const T* y, std::size_t ny, std::ptrdiff_t lo, std::size_t count, T* out) noexcept
    -> void
{
  xcorr_direct_kernel<Ops, NACC, false>(x, nx, y, ny, lo, count, out);
}

template <class Ops, std::size_t NACC, class T>
inline auto xcorr_direct_complex(
    const std::complex<T>* x,
    std::size_t nx,
    const std::complex<T>* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    std::complex<T>* out) noexcept -> void
{
  xcorr_direct_kernel<Ops, NACC, true>(reinterpret_cast<const T*>(x), nx, reinterpret_cast<const T*>(y), ny, lo,
                                       count, reinterpret_cast<T*>(out));
}

// Plain scalars as a one-lane vector, for the scalar target.
template <class T>
struct xcorr_scalar_ops
{
  using V = T;
  static constexpr std::size_t W = 1;
  static SIG_ALWAYS_INLINE auto zero() noexcept -> V { return T{}; }
  static SIG_ALWAYS_INLINE auto set1(T v) noexcept -> V { return v; }
  static SIG_ALWAYS_INLINE auto loadu(const T* p) noexcept -> V { return *p; }
  static SIG_ALWAYS_INLINE auto store(T* p, V v) noexcept -> void { *p = v; }
  static SIG_ALWAYS_INLINE auto fma(V a, V b, V c) noexcept -> V { return a * b + c; }
};

} // namespace

} // namespace sig::simd::detail
