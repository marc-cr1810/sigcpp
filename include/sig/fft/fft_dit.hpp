// SPDX-License-Identifier: MIT
#pragma once

// Decimation-in-time FFT for every length divisible by four whose remaining
// factors are 2, 3, 5, 7, 11 or 13: the stage plan, the tables, the portable
// kernels and the driver that runs them.
//
// One algorithm serves `fft_plan_t` and `static_fft_t`, float and double, run
// time and constant evaluation, and every SIMD target. The portable kernels
// here are what double precision and constant evaluation run, what the scalar
// target dispatches to, and the reference the vector kernels in
// src/simd/fft_dit_simd.hpp reproduce lane for lane on the same tables.
//
// Structure. A transform is one digit-reversing first pass of radix 4 or 8,
// then in-place stages: the odd radices, then the radix-8 stages that carry
// the remaining factors of two, with one radix-4 stage when those do not
// divide into threes. For N = 2^b * m, m odd:
//
//   b % 3 == 0   radix-8 first pass, odd stages, radix-8 stages
//   b % 3 == 2   radix-4 first pass, odd stages, radix-8 stages
//   b % 3 == 1   radix-4 first pass, odd stages, one radix-4, radix-8 stages
//
// Radix 8 rather than radix 2 or 4, because a stage is bound by its arithmetic
// and its loads, and per factor of two a radix-8 stage needs fewer of both: on
// AVX2 it costs about 15% less per bit than radix 4. N = 4096 is four passes
// over the data instead of six.
//
// The first pass reads the input in natural order as R unit-stride streams --
// group c takes in[c + t * N/R] for t < R -- computes an R-point DFT per group,
// and writes the R results to output element first_dest[c], which is where a
// decimation-in-time transform wants them: the digits of c in the stages'
// mixed radix, reversed. Each later stage of radix R merges R interleaved
// sub-transforms of length L into one of length R * L. Leg q of a stage holds
// the sub-transform of residue leg_residue(q): q itself for an odd radix, and
// q bit-reversed for a power of two, which makes the whole permutation of a
// power-of-two length the plain bit reversal -- an involution, so that length
// can permute in place.
//
// Twiddle layout. A radix-R stage at sub-length L multiplies leg r of column j
// by w^(r * j), w = exp(-2 pi i / (R * L)). Its table is grouped by four
// columns: for each group, for r = 1 .. R-1, eight values of the real part and
// then eight of the imaginary part, each duplicated -- re(j0) re(j0) re(j0+1)
// re(j0+1) ... -- so a vector kernel loads them already spread over the
// (re, im) pairs of interleaved complex data and multiplies with one shuffle
// instead of three. The inverse multiplies by the conjugate, so one table
// serves both directions. Every sub-length a stage can have is a multiple of
// four, so groups never straddle the end of a stage.

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>

#include "sig/core/math.hpp"

namespace sig::detail::fft_dit
{

// Columns per twiddle group, and the values of one group's row pair.
inline constexpr std::size_t TW_GROUP = 4;
inline constexpr std::size_t TW_ROW = 8;

// Enough for any length a 64-bit size can hold: 4 * 3^39 > 2^64.
inline constexpr std::size_t MAX_STAGES = 42;

// The odd radices a stage implements, largest first.
inline constexpr std::array<unsigned, 5> ODD_RADICES{13, 11, 7, 5, 3};

struct stage_t
{
  uint8_t radix = 8;
  std::size_t sub_len = 0;   // L, the sub-transform length this stage merges
  std::size_t tw_offset = 0; // into the plan's twiddle table, in values of T
};

struct layout_t
{
  std::size_t n = 0;
  // 1 for N = 1, 2 for N = 2, otherwise 4 or 8; 0 when this algorithm does
  // not cover N.
  unsigned first_radix = 0;
  // N is a power of two: the first-pass permutation is an involution, and an
  // in-place transform can apply it by swapping.
  bool pow2 = false;
  std::size_t stage_count = 0;
  std::array<stage_t, MAX_STAGES> stages{};
  // A radix-8 first pass has no in-place form here, so an in-place
  // power-of-two transform runs the radix-4 one and finishes the third factor
  // of two with a radix-2 stage at L = 4, whose table sits after the stage
  // tables.
  std::size_t inplace_tw_offset = 0;
  std::size_t tw_size = 0;
};

[[nodiscard]] constexpr auto stage_tw_size(std::size_t radix, std::size_t sub_len) noexcept -> std::size_t
{
  return (radix - 1) * 4 * sub_len;
}

[[nodiscard]] constexpr auto log2_exact(std::size_t n) noexcept -> unsigned
{
  unsigned bits = 0;
  while ((std::size_t{1} << bits) < n)
  {
    ++bits;
  }
  return bits;
}

[[nodiscard]] constexpr auto make_layout(std::size_t n) noexcept -> layout_t
{
  layout_t lay{};
  lay.n = n;
  if (n <= 2)
  {
    lay.first_radix = (n == 2) ? 2U : 1U;
    lay.pow2 = true;
    return lay;
  }
  if (n % 4 != 0)
  {
    return lay;
  }

  unsigned bits = 0;
  std::size_t odd = n;
  while (odd % 2 == 0)
  {
    odd /= 2;
    ++bits;
  }
  std::array<unsigned, MAX_STAGES> odd_stages{};
  std::size_t odd_count = 0;
  for (const unsigned p : ODD_RADICES)
  {
    while (odd % p == 0)
    {
      odd_stages[odd_count++] = p;
      odd /= p;
    }
  }
  if (odd != 1)
  {
    return lay;
  }
  lay.pow2 = odd_count == 0;

  lay.first_radix = (bits % 3 == 0) ? 8U : 4U;
  std::size_t sub_len = lay.first_radix;
  std::size_t offset = 0;
  const auto push = [&](unsigned radix) noexcept
  {
    lay.stages[lay.stage_count] = stage_t{static_cast<uint8_t>(radix), sub_len, offset};
    ++lay.stage_count;
    offset += stage_tw_size(radix, sub_len);
    sub_len *= radix;
  };
  for (std::size_t k = 0; k < odd_count; ++k)
  {
    push(odd_stages[k]);
  }
  if (bits % 3 == 1)
  {
    push(4);
  }
  while (sub_len < n)
  {
    push(8);
  }
  if (lay.pow2 && lay.first_radix == 8)
  {
    lay.inplace_tw_offset = offset;
    offset += stage_tw_size(2, 4);
  }
  lay.tw_size = offset;
  return lay;
}

[[nodiscard]] constexpr auto bit_reverse(std::size_t x, unsigned bits) noexcept -> std::size_t
{
  std::size_t r = 0;
  for (unsigned b = 0; b < bits; ++b)
  {
    r = (r << 1) | (x & 1U);
    x >>= 1;
  }
  return r;
}

// The residue whose sub-transform leg q of a radix-R stage holds.
[[nodiscard]] constexpr auto leg_residue(std::size_t q, unsigned radix) noexcept -> std::size_t
{
  return (radix % 2 == 0) ? bit_reverse(q, log2_exact(radix)) : q;
}

// Where the first pass writes group c, for c < n / first_radix: the digits of
// c in the stages' mixed radix, least significant digit for the last stage,
// each placed at its stage's leg holding that residue.
template <typename Index>
constexpr auto fill_first_dest(Index* table, const layout_t& lay) noexcept -> void
{
  const std::size_t groups = lay.n / lay.first_radix;
  for (std::size_t c = 0; c < groups; ++c)
  {
    std::size_t rest = c;
    std::size_t pos = 0;
    for (std::size_t s = lay.stage_count; s-- > 0;)
    {
      const unsigned radix = lay.stages[s].radix;
      // leg_residue is an involution for every radix, so it also maps a
      // residue to its leg.
      pos += leg_residue(rest % radix, radix) * lay.stages[s].sub_len;
      rest /= radix;
    }
    table[c] = static_cast<Index>(pos);
  }
}

template <typename T>
constexpr auto fill_stage_twiddles(T* tw, std::size_t radix, std::size_t sub_len) noexcept -> void
{
  const std::size_t span = radix * sub_len;
  for (std::size_t j0 = 0; j0 < sub_len; j0 += TW_GROUP)
  {
    T* group = tw + (j0 / TW_GROUP) * (radix - 1) * 2 * TW_ROW;
    for (std::size_t r = 1; r < radix; ++r)
    {
      T* row = group + (r - 1) * 2 * TW_ROW;
      for (std::size_t jj = 0; jj < TW_GROUP; ++jj)
      {
        // Reduced modulo the span so the phase argument stays small.
        const uint64_t e = (static_cast<uint64_t>(r) * static_cast<uint64_t>(j0 + jj)) % static_cast<uint64_t>(span);
        const double angle = -2.0 * PI<double> * static_cast<double>(e) / static_cast<double>(span);
        const auto sc = cx::sincos_double(angle);
        row[2 * jj] = static_cast<T>(sc.cos);
        row[2 * jj + 1] = static_cast<T>(sc.cos);
        row[TW_ROW + 2 * jj] = static_cast<T>(sc.sin);
        row[TW_ROW + 2 * jj + 1] = static_cast<T>(sc.sin);
      }
    }
  }
}

template <typename T>
constexpr auto fill_twiddles(T* tw, const layout_t& lay) noexcept -> void
{
  for (std::size_t s = 0; s < lay.stage_count; ++s)
  {
    fill_stage_twiddles(tw + lay.stages[s].tw_offset, lay.stages[s].radix, lay.stages[s].sub_len);
  }
  if (lay.pow2 && lay.first_radix == 8)
  {
    fill_stage_twiddles(tw + lay.inplace_tw_offset, 2, 4);
  }
}

// cos and sin of 2 pi m / P for m = 1 .. P-1: the constants of an odd-radix
// butterfly, computed once at compile time to the precision of T.
template <typename T, unsigned P>
struct odd_consts
{
  static constexpr auto make(bool want_sin) noexcept -> std::array<T, P - 1>
  {
    std::array<T, P - 1> out{};
    for (unsigned m = 1; m < P; ++m)
    {
      const auto sc = cx::sincos_double(2.0 * PI<double> * static_cast<double>(m) / static_cast<double>(P));
      out[m - 1] = static_cast<T>(want_sin ? sc.sin : sc.cos);
    }
    return out;
  }
  static constexpr std::array<T, P - 1> COS = make(false);
  static constexpr std::array<T, P - 1> SIN = make(true);
};

// ---------------------------------------------------------------------------
// Portable kernels.

template <typename T>
[[nodiscard]] constexpr auto twiddle(const T* tw, std::size_t radix, std::size_t j, std::size_t r) noexcept
    -> std::complex<T>
{
  const T* row = tw + (j / TW_GROUP) * (radix - 1) * 2 * TW_ROW + (r - 1) * 2 * TW_ROW + 2 * (j % TW_GROUP);
  return {row[0], row[TW_ROW]};
}

// x * w forward, x * conj(w) inverse.
template <typename T>
[[nodiscard]] constexpr auto tw_mul(std::complex<T> x, std::complex<T> w, bool inverse) noexcept -> std::complex<T>
{
  if (!inverse)
  {
    return {x.real() * w.real() - x.imag() * w.imag(), x.imag() * w.real() + x.real() * w.imag()};
  }
  return {x.real() * w.real() + x.imag() * w.imag(), x.imag() * w.real() - x.real() * w.imag()};
}

// -i * x forward, +i * x inverse: the twiddle w_4^1 of the direction.
template <typename T>
[[nodiscard]] constexpr auto rot(std::complex<T> x, bool inverse) noexcept -> std::complex<T>
{
  return inverse ? std::complex<T>{-x.imag(), x.real()} : std::complex<T>{x.imag(), -x.real()};
}

// Sum, difference and real scaling by components. libstdc++ implements the
// std::complex operators with a compiler builtin that Clang cannot evaluate in
// a constant expression, so these keep static_fft_t constexpr on every
// compiler; at run time they compile to the same instructions.
template <typename T>
[[nodiscard]] constexpr auto add(std::complex<T> a, std::complex<T> b) noexcept -> std::complex<T>
{
  return {a.real() + b.real(), a.imag() + b.imag()};
}

template <typename T>
[[nodiscard]] constexpr auto sub(std::complex<T> a, std::complex<T> b) noexcept -> std::complex<T>
{
  return {a.real() - b.real(), a.imag() - b.imag()};
}

template <typename T>
[[nodiscard]] constexpr auto scale(std::complex<T> a, T s) noexcept -> std::complex<T>
{
  return {a.real() * s, a.imag() * s};
}

// Natural-order DFTs, in place in `x`.
template <typename T>
constexpr auto dft4(std::complex<T>* x, bool inverse) noexcept -> void
{
  const auto a0 = add(x[0], x[2]);
  const auto a1 = sub(x[0], x[2]);
  const auto b0 = add(x[1], x[3]);
  const auto b1 = rot(sub(x[1], x[3]), inverse);
  x[0] = add(a0, b0);
  x[2] = sub(a0, b0);
  x[1] = add(a1, b1);
  x[3] = sub(a1, b1);
}

template <typename T>
constexpr auto dft8(std::complex<T>* x, bool inverse) noexcept -> void
{
  constexpr T S = static_cast<T>(0.70710678118654752440L);
  std::array<std::complex<T>, 4> e{x[0], x[2], x[4], x[6]};
  std::array<std::complex<T>, 4> o{x[1], x[3], x[5], x[7]};
  dft4(e.data(), inverse);
  dft4(o.data(), inverse);
  // w_8^1 o = (o + rot o) / sqrt 2, w_8^2 o = rot o, w_8^3 o = (rot o - o) / sqrt 2.
  const auto r1 = rot(o[1], inverse);
  const auto r3 = rot(o[3], inverse);
  o[1] = scale(add(o[1], r1), S);
  o[2] = rot(o[2], inverse);
  o[3] = scale(sub(r3, o[3]), S);
  for (std::size_t k = 0; k < 4; ++k)
  {
    x[k] = add(e[k], o[k]);
    x[k + 4] = sub(e[k], o[k]);
  }
}

// Odd radix P by the symmetric butterfly: pairing z_j with z_{P-j} turns the
// P^2 complex products into (P-1)/2 sums and differences scaled by reals.
//
//   s_j = z_j + z_{P-j},  d_j = z_j - z_{P-j},  theta = 2 pi j u / P
//   r_u = z_0 + sum_j cos(theta) s_j,  q_u = sum_j sin(theta) d_j
//   X_u = r_u + rot(q_u),  X_{P-u} = r_u - rot(q_u)
//
// with rot the -i (forward) or +i (inverse) of the direction.
template <unsigned P, typename T>
constexpr auto dft_odd(std::complex<T>* x, bool inverse) noexcept -> void
{
  constexpr unsigned H = (P - 1) / 2;
  using c = odd_consts<T, P>;
  std::array<std::complex<T>, H + 1> s{};
  std::array<std::complex<T>, H + 1> d{};
  std::complex<T> total = x[0];
  for (unsigned j = 1; j <= H; ++j)
  {
    s[j] = add(x[j], x[P - j]);
    d[j] = sub(x[j], x[P - j]);
    total = add(total, s[j]);
  }
  const std::complex<T> z0 = x[0];
  x[0] = total;
  for (unsigned u = 1; u <= H; ++u)
  {
    std::complex<T> r = z0;
    std::complex<T> q{};
    for (unsigned j = 1; j <= H; ++j)
    {
      // A composite P (9) can give j * u = 0 mod P: cos 0 = 1, sin 0 = 0.
      const unsigned m = (j * u) % P;
      r = add(r, (m == 0) ? s[j] : scale(s[j], c::COS[m - 1]));
      q = (m == 0) ? q : add(q, scale(d[j], c::SIN[m - 1]));
    }
    const auto rq = rot(q, inverse);
    x[u] = add(r, rq);
    x[P - u] = sub(r, rq);
  }
}

template <unsigned R, typename T>
constexpr auto dft(std::complex<T>* x, bool inverse) noexcept -> void
{
  if constexpr (R == 2)
  {
    const auto a = x[0];
    x[0] = add(a, x[1]);
    x[1] = sub(a, x[1]);
  }
  else if constexpr (R == 4)
  {
    dft4(x, inverse);
  }
  else if constexpr (R == 8)
  {
    dft8(x, inverse);
  }
  else
  {
    static_assert(R % 2 == 1, "radix must be 2, 4, 8 or odd");
    dft_odd<R>(x, inverse);
  }
}

// Out-of-place first pass over groups [c_begin, n / R). `in` and `out` must
// not alias.
template <unsigned R, typename T, typename Index>
constexpr auto first_pass(
    const std::complex<T>* in,
    std::complex<T>* out,
    const Index* first_dest,
    std::size_t n,
    bool inverse,
    std::size_t c_begin = 0) noexcept -> void
{
  const std::size_t groups = n / R;
  std::array<std::complex<T>, R> x{};
  for (std::size_t c = c_begin; c < groups; ++c)
  {
    for (std::size_t t = 0; t < R; ++t)
    {
      x[t] = in[c + t * groups];
    }
    dft<R>(x.data(), inverse);
    std::complex<T>* d = out + first_dest[c];
    for (std::size_t k = 0; k < R; ++k)
    {
      d[k] = x[k];
    }
  }
}

// In place, power-of-two lengths only: permute to bit-reversed order by
// swapping. Element c * R + k goes where the first pass would have sent it.
template <typename T, typename Index>
constexpr auto bitrev_permute(std::complex<T>* data, const Index* first_dest, std::size_t n, unsigned radix) noexcept
    -> void
{
  const std::size_t groups = n / radix;
  std::array<std::size_t, 8> leg_offset{};
  for (std::size_t k = 0; k < radix; ++k)
  {
    leg_offset[k] = leg_residue(k, radix) * groups;
  }
  for (std::size_t c = 0; c < groups; ++c)
  {
    const std::size_t base = static_cast<std::size_t>(first_dest[c]) / radix;
    for (std::size_t k = 0; k < radix; ++k)
    {
      const std::size_t i = c * radix + k;
      const std::size_t r = leg_offset[k] + base;
      if (i < r)
      {
        const auto tmp = data[i];
        data[i] = data[r];
        data[r] = tmp;
      }
    }
  }
}

// In place, on data already in bit-reversed order: the twiddle-free radix-4
// pass over contiguous groups of four, groups [g_begin, n / 4).
template <typename T>
constexpr auto first4_inplace(std::complex<T>* data, std::size_t n, bool inverse, std::size_t g_begin = 0) noexcept
    -> void
{
  for (std::size_t g = g_begin; g < n / 4; ++g)
  {
    std::complex<T>* d = data + 4 * g;
    std::array<std::complex<T>, 4> x{d[0], d[2], d[1], d[3]};
    dft4(x.data(), inverse);
    for (std::size_t k = 0; k < 4; ++k)
    {
      d[k] = x[k];
    }
  }
}

// One radix-R stage at sub-length L, columns [j_begin, L) of every block.
template <unsigned R, typename T>
constexpr auto dit_stage(
    std::complex<T>* data,
    const T* tw,
    std::size_t n,
    std::size_t sub_len,
    bool inverse,
    std::size_t j_begin = 0) noexcept -> void
{
  std::array<std::complex<T>, R> x{};
  for (std::size_t base = 0; base < n; base += R * sub_len)
  {
    std::complex<T>* p = data + base;
    for (std::size_t j = j_begin; j < sub_len; ++j)
    {
      x[0] = p[j];
      for (std::size_t q = 1; q < R; ++q)
      {
        const std::size_t r = leg_residue(q, R);
        x[r] = tw_mul(p[q * sub_len + j], twiddle(tw, R, j, r), inverse);
      }
      dft<R>(x.data(), inverse);
      for (std::size_t q = 0; q < R; ++q)
      {
        p[q * sub_len + j] = x[q];
      }
    }
  }
}

template <typename T>
constexpr auto dit_stage(
    std::complex<T>* data,
    const T* tw,
    std::size_t n,
    std::size_t sub_len,
    unsigned radix,
    bool inverse) noexcept -> void
{
  switch (radix)
  {
  case 2:
    dit_stage<2>(data, tw, n, sub_len, inverse);
    return;
  case 3:
    dit_stage<3>(data, tw, n, sub_len, inverse);
    return;
  case 4:
    dit_stage<4>(data, tw, n, sub_len, inverse);
    return;
  case 5:
    dit_stage<5>(data, tw, n, sub_len, inverse);
    return;
  case 7:
    dit_stage<7>(data, tw, n, sub_len, inverse);
    return;
  case 8:
    dit_stage<8>(data, tw, n, sub_len, inverse);
    return;
  case 11:
    dit_stage<11>(data, tw, n, sub_len, inverse);
    return;
  case 13:
    dit_stage<13>(data, tw, n, sub_len, inverse);
    return;
  default:
    return;
  }
}

// The kernels `execute` runs when no vector target does: double precision,
// constant evaluation, and the scalar target. A vector target supplies the
// same three entry points (src/simd/fft_dit_simd.hpp).
struct portable_kernels
{
  template <unsigned R, typename T, typename Index>
  static constexpr auto first(
      const std::complex<T>* in,
      std::complex<T>* out,
      const Index* first_dest,
      std::size_t n,
      bool inverse) noexcept -> void
  {
    fft_dit::first_pass<R>(in, out, first_dest, n, inverse);
  }

  template <typename T>
  static constexpr auto first4_inplace(std::complex<T>* data, std::size_t n, bool inverse) noexcept -> void
  {
    fft_dit::first4_inplace(data, n, inverse);
  }

  template <typename T>
  static constexpr auto stage(
      std::complex<T>* data,
      const T* tw,
      std::size_t n,
      std::size_t sub_len,
      std::size_t radix,
      bool inverse) noexcept -> void
  {
    fft_dit::dit_stage(data, tw, n, sub_len, static_cast<unsigned>(radix), inverse);
  }
};

// Past this many points, the stages whose span fits in a block run block by
// block, so each block is loaded once for all of them rather than the whole
// transform streaming through the cache once per stage. Small enough to stay
// in the mid-level cache with its twiddles.
inline constexpr std::size_t BLOCK_ELEMS = 16384;

// The whole transform of lay.n points: `in` to `data`, unnormalized. `in ==
// data` runs in place; otherwise the two must not overlap. In place, a length
// that is not a power of two first copies the input to `scratch` (lay.n
// elements, unused otherwise). One driver for every caller, so the plan, the
// static transform, both precisions and every target take the same steps and
// differ only in `Kernels`.
template <typename Kernels, typename T, typename Index>
constexpr auto execute(
    const std::complex<T>* in,
    std::complex<T>* data,
    const layout_t& lay,
    const Index* first_dest,
    const T* tw,
    bool inverse,
    std::complex<T>* scratch = nullptr) noexcept -> void
{
  const std::size_t n = lay.n;
  if (lay.first_radix == 1)
  {
    data[0] = in[0];
    return;
  }
  if (lay.first_radix == 2)
  {
    const auto a = in[0];
    const auto b = in[1];
    data[0] = add(a, b);
    data[1] = sub(a, b);
    return;
  }

  if (in == data && !lay.pow2)
  {
    for (std::size_t i = 0; i < n; ++i)
    {
      scratch[i] = data[i];
    }
    in = scratch;
  }

  if (in != data)
  {
    if (lay.first_radix == 8)
    {
      Kernels::template first<8>(in, data, first_dest, n, inverse);
    }
    else
    {
      Kernels::template first<4>(in, data, first_dest, n, inverse);
    }
  }
  else
  {
    // In place there is nowhere to scatter to, so permute first and run the
    // radix-4 pass on contiguous groups; a radix-8 layout finishes its first
    // three factors of two with a radix-2 stage.
    bitrev_permute(data, first_dest, n, lay.first_radix);
    Kernels::first4_inplace(data, n, inverse);
    if (lay.first_radix == 8)
    {
      Kernels::stage(data, tw + lay.inplace_tw_offset, n, 4, 2, inverse);
    }
  }

  // Stages nest: each one's span (radix times sub-length) is a multiple of the
  // last, so every stage up to a span of B works within blocks of B.
  std::size_t s = 0;
  if (n > BLOCK_ELEMS)
  {
    std::size_t near = 0;
    while (near < lay.stage_count && lay.stages[near].radix * lay.stages[near].sub_len <= BLOCK_ELEMS)
    {
      ++near;
    }
    if (near >= 2)
    {
      const std::size_t block = lay.stages[near - 1].radix * lay.stages[near - 1].sub_len;
      for (std::size_t base = 0; base < n; base += block)
      {
        for (std::size_t k = 0; k < near; ++k)
        {
          const auto& st = lay.stages[k];
          Kernels::stage(data + base, tw + st.tw_offset, block, st.sub_len, st.radix, inverse);
        }
      }
      s = near;
    }
  }
  for (; s < lay.stage_count; ++s)
  {
    const auto& st = lay.stages[s];
    Kernels::stage(data, tw + st.tw_offset, n, st.sub_len, st.radix, inverse);
  }
}

} // namespace sig::detail::fft_dit
