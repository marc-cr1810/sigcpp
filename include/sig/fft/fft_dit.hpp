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
#include <utility>

#include "sig/core/config.hpp"
#include "sig/core/math.hpp"

namespace sig::detail::fft_dit
{

// Columns per twiddle group, and the values of one group's row pair.
inline constexpr std::size_t TW_GROUP = 4;
inline constexpr std::size_t TW_ROW = 8;
// Twiddle row layout, one per architecture so every target in a binary reads
// the same table. Full rows hold a row of cosines and a row of sines, each
// value duplicated over its complex pair, so x86 multiplies by them straight
// from memory. Compact rows hold each twiddle once as (cos, sin), half the
// size; a kernel splits them with two permutes. On a Cortex-A53, where the
// full table crowded the data out of L2, compact measured 1.18x faster at N = 16384
// (L2 refills 1718 -> 599 per transform) and 1.29x at 65536, and was never
// slower; on AVX2 it was 7% slower at 1024 and only 4% faster at 65536.
#if defined(__aarch64__) || defined(_M_ARM64)
inline constexpr bool TW_COMPACT = true;
#else
inline constexpr bool TW_COMPACT = false;
#endif
// Power-of-two exponents of the form 3k + 1 (1024, 8192) take a radix-16
// first pass, 16 x 8 x ... x 8, instead of a radix-4 pass and a radix-4
// stage: one pass over the data fewer. It needs 16 vectors of data live, so
// only where there are 32 registers.
#if defined(__aarch64__) || defined(_M_ARM64)
inline constexpr bool FIRST16 = true;
#else
inline constexpr bool FIRST16 = false;
#endif
inline constexpr std::size_t TW_PER = TW_COMPACT ? 2 : 4;            // floats per twiddle
inline constexpr std::size_t TW_RSTRIDE = TW_COMPACT ? TW_ROW : 2 * TW_ROW; // floats per leg in a group
inline constexpr std::size_t TW_SIN = TW_COMPACT ? 1 : TW_ROW;       // sin's offset from cos

// Enough for any length a 64-bit size can hold: 4 * 3^39 > 2^64.
inline constexpr std::size_t MAX_STAGES = 42;

// The odd radices a stage implements with a butterfly of their own, largest
// first.
// 9 is two factors of 3 in one stage (dft9, a 3 x 3 butterfly): one pass
// over the data and one twiddle row per leg where two radix-3 stages made two.
// On a Cortex-A53, 2016 = 4 * 9 * 7 * 8 points ran 1.17x faster and other
// lengths with a factor of 9 1.15-1.25x; x86 1.0-1.1x.
inline constexpr std::array<unsigned, 6> ODD_RADICES{13, 11, 9, 7, 5, 3};

// The constants of dft9: cos and sin of 2 pi k / 9 for k = 1, 2, 4, and sin of
// 2 pi / 3.
inline constexpr long double DFT9_C1 = 0.76604444311897803520L;
inline constexpr long double DFT9_S1 = 0.64278760968653932632L;
inline constexpr long double DFT9_C2 = 0.17364817766693034885L;
inline constexpr long double DFT9_S2 = 0.98480775301220805936L;
inline constexpr long double DFT9_C4 = -0.93969262078590838405L;
inline constexpr long double DFT9_S4 = 0.34202014332566873304L;
inline constexpr long double DFT3_S = 0.86602540378443864676L;

// Primes above 13 up to this one run as one stage of a butterfly that takes
// its radix at run time (`dft_prime`), at O(P^2) per butterfly, rather than
// sending the whole length to Bluestein. Against Bluestein, with the stage
// vectorized: P <= 67 ran 2-6x faster on AVX2, SSE4.1 and the scalar target
// alike; P = 97 from 1.0x (scalar, 4 * 97) to 2x (AVX2); P = 127 still won
// on AVX2 at large N but lost by 1.2-1.6x on SSE4.1 and scalar code, and on
// AVX2 at 5 * 127. So 97.
inline constexpr unsigned MAX_PRIME_RADIX = 97;
// Odd for the stepping in take_prime_radices; a stage's radix is a uint8_t.
static_assert(MAX_PRIME_RADIX % 2 == 1 && MAX_PRIME_RADIX < 256);

// A radix with no butterfly of its own: the runtime one serves it.
[[nodiscard]] constexpr auto is_prime_radix(std::size_t radix) noexcept -> bool
{
  return radix > 13;
}

// Outputs of a prime butterfly computed together (see dft_prime).
inline constexpr std::size_t PRIME_BLOCK = 4;

// Values of T the constant table of a prime radix P takes after the stage's
// twiddles. With h = (P - 1) / 2 and theta = 2 pi j u / P, it holds for each
// block b of PRIME_BLOCK outputs u = PRIME_BLOCK b + 1 + i, and each j = 1 .. h,
// the four cos(theta) then the four sin(theta): the butterfly reads it in
// order, with no index arithmetic. Outputs past h get zeros. Padded to 64
// bytes of float so the next stage's table stays aligned.
[[nodiscard]] constexpr auto prime_const_size(std::size_t radix) noexcept -> std::size_t
{
  if (!is_prime_radix(radix))
  {
    return 0;
  }
  const std::size_t h = (radix - 1) / 2;
  const std::size_t blocks = (h + PRIME_BLOCK - 1) / PRIME_BLOCK;
  return (blocks * h * 2 * PRIME_BLOCK + 15) / 16 * 16;
}

// Divides `rest` by every prime from 17 to MAX_PRIME_RADIX it holds, largest
// first, appending each to `out`. Factors 2 to 13 must already be gone.
template <typename Out>
constexpr auto take_prime_radices(std::size_t& rest, Out&& out) noexcept -> void
{
  for (std::size_t p = MAX_PRIME_RADIX; p >= 17; p -= 2)
  {
    // Every composite odd p here has a factor below p that was taken
    // already, so only primes divide what is left.
    while (rest % p == 0)
    {
      out(static_cast<unsigned>(p));
      rest /= p;
    }
  }
}

struct stage_t
{
  uint8_t radix = 8;
  std::size_t sub_len = 0;   // L, the sub-transform length this stage merges
  std::size_t tw_offset = 0; // into the plan's twiddle table, in values of T
};

struct layout_t
{
  std::size_t n = 0;
  // 1 for N = 1, 2 for N = 2, otherwise 4, 8 or 16 (FIRST16); 0 when this algorithm does
  // not cover N.
  unsigned first_radix = 0;
  // N is a power of two: the first-pass permutation is an involution, and an
  // in-place transform can apply it by swapping.
  bool pow2 = false;
  std::size_t stage_count = 0;
  std::array<stage_t, MAX_STAGES> stages{};
  // A radix-8 or radix-16 first pass has no in-place form here, so an
  // in-place power-of-two transform runs the radix-4 one and finishes with a
  // radix-2 or radix-4 stage at L = 4, whose table sits after the stage
  // tables.
  std::size_t inplace_tw_offset = 0;
  std::size_t tw_size = 0;
};

[[nodiscard]] constexpr auto stage_tw_size(std::size_t radix, std::size_t sub_len) noexcept -> std::size_t
{
  return (radix - 1) * TW_PER * sub_len + prime_const_size(radix);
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
  // Odd stages largest radix first: primes above 13, then ODD_RADICES.
  std::array<unsigned, MAX_STAGES> odd_stages{};
  std::size_t odd_count = 0;
  std::size_t rest = odd;
  for (const unsigned p : ODD_RADICES)
  {
    while (rest % p == 0)
    {
      rest /= p;
    }
  }
  take_prime_radices(rest, [&](unsigned p) noexcept { odd_stages[odd_count++] = p; });
  if (rest != 1)
  {
    return lay;
  }
  for (const unsigned p : ODD_RADICES)
  {
    while (odd % p == 0)
    {
      odd_stages[odd_count++] = p;
      odd /= p;
    }
  }
  lay.pow2 = odd_count == 0;

  const bool first16 = FIRST16 && bits % 3 == 1 && bits >= 4;
  lay.first_radix = first16 ? 16U : (bits % 3 == 0) ? 8U : 4U;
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
  if (bits % 3 == 1 && !first16)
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
  else if (lay.pow2 && lay.first_radix == 16)
  {
    lay.inplace_tw_offset = offset;
    offset += stage_tw_size(4, 4);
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
    T* group = tw + (j0 / TW_GROUP) * (radix - 1) * TW_RSTRIDE;
    for (std::size_t r = 1; r < radix; ++r)
    {
      T* row = group + (r - 1) * TW_RSTRIDE;
      for (std::size_t jj = 0; jj < TW_GROUP; ++jj)
      {
        // Reduced modulo the span so the phase argument stays small.
        const uint64_t e = (static_cast<uint64_t>(r) * static_cast<uint64_t>(j0 + jj)) % static_cast<uint64_t>(span);
        const double angle = -2.0 * PI<double> * static_cast<double>(e) / static_cast<double>(span);
        const auto sc = cx::sincos_double(angle);
        if constexpr (TW_COMPACT)
        {
          row[2 * jj] = static_cast<T>(sc.cos);
          row[2 * jj + 1] = static_cast<T>(sc.sin);
        }
        else
        {
          row[2 * jj] = static_cast<T>(sc.cos);
          row[2 * jj + 1] = static_cast<T>(sc.cos);
          row[TW_ROW + 2 * jj] = static_cast<T>(sc.sin);
          row[TW_ROW + 2 * jj + 1] = static_cast<T>(sc.sin);
        }
      }
    }
  }
}

// The constant table of a prime radix (see prime_const_size).
template <typename T>
constexpr auto fill_prime_consts(T* c, std::size_t radix) noexcept -> void
{
  const std::size_t h = (radix - 1) / 2;
  const std::size_t size = prime_const_size(radix);
  for (std::size_t i = 0; i < size; ++i)
  {
    c[i] = T{0};
  }
  for (std::size_t b = 0; b * PRIME_BLOCK < h; ++b)
  {
    for (std::size_t j = 1; j <= h; ++j)
    {
      T* row = c + (b * h + j - 1) * 2 * PRIME_BLOCK;
      for (std::size_t i = 0; i < PRIME_BLOCK; ++i)
      {
        const std::size_t u = b * PRIME_BLOCK + 1 + i;
        if (u > h)
        {
          continue;
        }
        // Reduced modulo P so the phase argument stays small.
        const std::size_t e = (j * u) % radix;
        const auto sc = cx::sincos_double(2.0 * PI<double> * static_cast<double>(e) / static_cast<double>(radix));
        row[i] = static_cast<T>(sc.cos);
        row[PRIME_BLOCK + i] = static_cast<T>(sc.sin);
      }
    }
  }
}

template <typename T>
constexpr auto fill_twiddles(T* tw, const layout_t& lay) noexcept -> void
{
  for (std::size_t s = 0; s < lay.stage_count; ++s)
  {
    const auto& st = lay.stages[s];
    fill_stage_twiddles(tw + st.tw_offset, st.radix, st.sub_len);
    if (is_prime_radix(st.radix))
    {
      fill_prime_consts(tw + st.tw_offset + (st.radix - 1) * TW_PER * st.sub_len, st.radix);
    }
  }
  if (lay.pow2 && lay.first_radix == 8)
  {
    fill_stage_twiddles(tw + lay.inplace_tw_offset, 2, 4);
  }
  else if (lay.pow2 && lay.first_radix == 16)
  {
    fill_stage_twiddles(tw + lay.inplace_tw_offset, 4, 4);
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
  const T* row = tw + (j / TW_GROUP) * (radix - 1) * TW_RSTRIDE + (r - 1) * TW_RSTRIDE + 2 * (j % TW_GROUP);
  return {row[0], row[TW_SIN]};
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
SIG_ALWAYS_INLINE constexpr auto dft4(std::complex<T>* x, bool inverse) noexcept -> void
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
SIG_ALWAYS_INLINE constexpr auto dft8(std::complex<T>* x, bool inverse) noexcept -> void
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

// w_16^k o for k = 1 .. 7 from (cos, sin) of 2 pi k / 16: cos o + sin rot o.
template <typename T>
SIG_ALWAYS_INLINE constexpr auto tw16(std::complex<T> o, T c, T s, bool inverse) noexcept -> std::complex<T>
{
  return add(scale(o, c), scale(rot(o, inverse), s));
}

template <typename T>
SIG_ALWAYS_INLINE constexpr auto dft16(std::complex<T>* x, bool inverse) noexcept -> void
{
  constexpr T C1 = static_cast<T>(0.92387953251128675613L);
  constexpr T S1 = static_cast<T>(0.38268343236508977173L);
  constexpr T H = static_cast<T>(0.70710678118654752440L);
  std::array<std::complex<T>, 8> e{};
  std::array<std::complex<T>, 8> o{};
  for (std::size_t k = 0; k < 8; ++k)
  {
    e[k] = x[2 * k];
    o[k] = x[2 * k + 1];
  }
  dft8(e.data(), inverse);
  dft8(o.data(), inverse);
  o[1] = tw16(o[1], C1, S1, inverse);
  o[2] = tw16(o[2], H, H, inverse);
  o[3] = tw16(o[3], S1, C1, inverse);
  o[4] = rot(o[4], inverse);
  o[5] = tw16(o[5], -S1, C1, inverse);
  o[6] = tw16(o[6], -H, H, inverse);
  o[7] = tw16(o[7], -C1, S1, inverse);
  for (std::size_t k = 0; k < 8; ++k)
  {
    x[k] = add(e[k], o[k]);
    x[k + 8] = sub(e[k], o[k]);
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
// r += cos(2 pi m / P) s, q += sin(2 pi m / P) d for a constant m. A composite
// P can give m = 0: cos 0 = 1, sin 0 = 0.
template <unsigned P, unsigned M, typename T>
SIG_ALWAYS_INLINE constexpr auto odd_term(std::complex<T>& r, std::complex<T>& q, std::complex<T> s, std::complex<T> d) noexcept
    -> void
{
  using c = odd_consts<T, P>;
  if constexpr (M == 0)
  {
    r = add(r, s);
  }
  else
  {
    r = add(r, scale(s, c::COS[M - 1]));
    q = add(q, scale(d, c::SIN[M - 1]));
  }
}

// Outputs U and P - U, j = J + 1 = 1 .. (P-1)/2. Folds over compile-time U and
// j rather than loops: GCC kept the loops rolled at P = 11 and 13, computing
// (j u) mod P and loading each constant at run time.
template <unsigned P, unsigned U, typename T, std::size_t... J>
SIG_ALWAYS_INLINE constexpr auto dft_odd_pair(
    std::complex<T>* x,
    std::complex<T> z0,
    const std::complex<T>* s,
    const std::complex<T>* d,
    bool inverse,
    std::index_sequence<J...>) noexcept -> void
{
  std::complex<T> r = z0;
  std::complex<T> q{};
  (odd_term<P, ((J + 1) * U) % P>(r, q, s[J + 1], d[J + 1]), ...);
  const auto rq = rot(q, inverse);
  x[U] = add(r, rq);
  x[P - U] = sub(r, rq);
}

template <unsigned P, typename T, std::size_t... U>
SIG_ALWAYS_INLINE constexpr auto dft_odd_pairs(
    std::complex<T>* x,
    std::complex<T> z0,
    const std::complex<T>* s,
    const std::complex<T>* d,
    bool inverse,
    std::index_sequence<U...>) noexcept -> void
{
  (dft_odd_pair<P, U + 1>(x, z0, s, d, inverse, std::make_index_sequence<(P - 1) / 2>{}), ...);
}

template <unsigned P, typename T>
SIG_ALWAYS_INLINE constexpr auto dft_odd(std::complex<T>* x, bool inverse) noexcept -> void
{
  constexpr unsigned H = (P - 1) / 2;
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
  dft_odd_pairs<P>(x, z0, s.data(), d.data(), inverse, std::make_index_sequence<H>{});
}

// Natural-order DFT of three: x = (a, b, c) in place.
template <typename T>
SIG_ALWAYS_INLINE constexpr auto dft3(std::complex<T>& a, std::complex<T>& b, std::complex<T>& c, bool inverse) noexcept
    -> void
{
  const auto sum = add(b, c);
  const auto q = rot(scale(sub(b, c), static_cast<T>(DFT3_S)), inverse);
  const auto r = add(a, scale(sum, T{-0.5}));
  a = add(a, sum);
  b = add(r, q);
  c = sub(r, q);
}

// x * exp(-+ i theta), cos and sin of theta given.
template <typename T>
SIG_ALWAYS_INLINE constexpr auto twiddle_const(std::complex<T> x, T c, T s, bool inverse) noexcept -> std::complex<T>
{
  return add(scale(x, c), scale(rot(x, inverse), s));
}

// Natural-order DFT of nine as three DFTs of three down the columns x[a + 3b],
// the twiddles w_9^(a k1), and three along the rows: 12 complex constant
// multiplies fewer than dft_odd<9>, and the same structure as the vector
// kernels' stage9.
template <typename T>
SIG_ALWAYS_INLINE constexpr auto dft9(std::complex<T>* x, bool inverse) noexcept -> void
{
  for (std::size_t a = 0; a < 3; ++a)
  {
    dft3(x[a], x[a + 3], x[a + 6], inverse);
  }
  x[4] = twiddle_const(x[4], static_cast<T>(DFT9_C1), static_cast<T>(DFT9_S1), inverse);
  x[5] = twiddle_const(x[5], static_cast<T>(DFT9_C2), static_cast<T>(DFT9_S2), inverse);
  x[7] = twiddle_const(x[7], static_cast<T>(DFT9_C2), static_cast<T>(DFT9_S2), inverse);
  x[8] = twiddle_const(x[8], static_cast<T>(DFT9_C4), static_cast<T>(DFT9_S4), inverse);
  for (std::size_t k1 = 0; k1 < 3; ++k1)
  {
    dft3(x[3 * k1], x[3 * k1 + 1], x[3 * k1 + 2], inverse);
  }
  // x[3 k1 + k2] holds output k1 + 3 k2: a 3 x 3 transpose.
  const auto swap = [](std::complex<T>& a, std::complex<T>& b) constexpr noexcept
  {
    const auto t = a;
    a = b;
    b = t;
  };
  swap(x[1], x[3]);
  swap(x[2], x[6]);
  swap(x[5], x[7]);
}

// The same butterfly for a prime P > 13 known only at run time, with its
// constants from the table fill_prime_consts lays out: PRIME_BLOCK outputs at
// a time, each pass over j reading one row of the table.
template <typename T>
SIG_ALWAYS_INLINE constexpr auto dft_prime(std::complex<T>* x, unsigned p, const T* c, bool inverse) noexcept -> void
{
  // Plain T, left uninitialized: std::complex would zero all of them on
  // every butterfly, which cost more than the butterfly at P = 17.
  constexpr std::size_t HM = (MAX_PRIME_RADIX + 1) / 2;
  constexpr std::size_t B = PRIME_BLOCK;
  const std::size_t h = (p - 1) / 2;
  T sr[HM];
  T si[HM];
  T dr[HM];
  T di[HM];
  const T zr = x[0].real();
  const T zi = x[0].imag();
  T tr = zr;
  T ti = zi;
  for (std::size_t j = 1; j <= h; ++j)
  {
    const T ar = x[j].real();
    const T ai = x[j].imag();
    const T br = x[p - j].real();
    const T bi = x[p - j].imag();
    sr[j] = ar + br;
    si[j] = ai + bi;
    dr[j] = ar - br;
    di[j] = ai - bi;
    tr += sr[j];
    ti += si[j];
  }
  x[0] = {tr, ti};
  for (std::size_t b = 0; b * B < h; ++b)
  {
    T rr[B];
    T ri[B];
    T qr[B];
    T qi[B];
    for (std::size_t i = 0; i < B; ++i)
    {
      rr[i] = zr;
      ri[i] = zi;
      qr[i] = T{0};
      qi[i] = T{0};
    }
    const T* row = c + b * h * 2 * B;
    for (std::size_t j = 1; j <= h; ++j, row += 2 * B)
    {
      for (std::size_t i = 0; i < B; ++i)
      {
        rr[i] += sr[j] * row[i];
        ri[i] += si[j] * row[i];
        qr[i] += dr[j] * row[B + i];
        qi[i] += di[j] * row[B + i];
      }
    }
    for (std::size_t i = 0; i < B && b * B + 1 + i <= h; ++i)
    {
      const std::size_t u = b * B + 1 + i;
      // rot(q): -i q forward, +i q inverse.
      const T or_ = inverse ? -qi[i] : qi[i];
      const T oi = inverse ? qr[i] : -qr[i];
      x[u] = {rr[i] + or_, ri[i] + oi};
      x[p - u] = {rr[i] - or_, ri[i] - oi};
    }
  }
}

template <unsigned R, typename T>
SIG_ALWAYS_INLINE constexpr auto dft(std::complex<T>* x, bool inverse) noexcept -> void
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
  else if constexpr (R == 16)
  {
    dft16(x, inverse);
  }
  else if constexpr (R == 9)
  {
    dft9(x, inverse);
  }
  else
  {
    static_assert(R % 2 == 1, "radix must be 2, 4, 8, 16 or odd");
    dft_odd<R>(x, inverse);
  }
}

// Out-of-place first pass over groups [c_begin, n / R). `in` and `out` must
// not alias. `Tag` only sets the linkage, as for dit_stage.
template <unsigned R, typename T, typename Index, typename Tag = void>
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
  std::array<std::size_t, 16> leg_offset{};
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
//
// `Tag` changes nothing but the instantiation's linkage. The SIMD targets fall
// back to these stages, each compiled with its own instruction set; passing a
// type with internal linkage gives each target its own copy, where otherwise
// the linker keeps one for all (tools/check_target_symbols.sh).
template <unsigned R, typename T, typename Tag = void>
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

// A prime-radix stage (is_prime_radix), columns [j_begin, L) of every block.
template <typename T, typename Tag = void>
constexpr auto dit_stage_prime(
    std::complex<T>* data,
    const T* tw,
    std::size_t n,
    std::size_t sub_len,
    unsigned radix,
    bool inverse,
    std::size_t j_begin = 0) noexcept -> void
{
  const T* c = tw + (radix - 1) * TW_PER * sub_len;
  std::array<std::complex<T>, MAX_PRIME_RADIX> x{};
  for (std::size_t base = 0; base < n; base += radix * sub_len)
  {
    std::complex<T>* p = data + base;
    for (std::size_t j = j_begin; j < sub_len; ++j)
    {
      x[0] = p[j];
      for (std::size_t q = 1; q < radix; ++q)
      {
        x[q] = tw_mul(p[q * sub_len + j], twiddle(tw, radix, j, q), inverse);
      }
      dft_prime(x.data(), radix, c, inverse);
      for (std::size_t q = 0; q < radix; ++q)
      {
        p[q * sub_len + j] = x[q];
      }
    }
  }
}

template <typename T, typename Tag = void>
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
    dit_stage<2, T, Tag>(data, tw, n, sub_len, inverse);
    return;
  case 3:
    dit_stage<3, T, Tag>(data, tw, n, sub_len, inverse);
    return;
  case 4:
    dit_stage<4, T, Tag>(data, tw, n, sub_len, inverse);
    return;
  case 5:
    dit_stage<5, T, Tag>(data, tw, n, sub_len, inverse);
    return;
  case 7:
    dit_stage<7, T, Tag>(data, tw, n, sub_len, inverse);
    return;
  case 8:
    dit_stage<8, T, Tag>(data, tw, n, sub_len, inverse);
    return;
  case 9:
    dit_stage<9, T, Tag>(data, tw, n, sub_len, inverse);
    return;
  case 11:
    dit_stage<11, T, Tag>(data, tw, n, sub_len, inverse);
    return;
  case 13:
    dit_stage<13, T, Tag>(data, tw, n, sub_len, inverse);
    return;
  default:
    dit_stage_prime<T, Tag>(data, tw, n, sub_len, radix, inverse);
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
    else if (FIRST16 && lay.first_radix == 16)
    {
      if constexpr (FIRST16)
      {
        Kernels::template first<16>(in, data, first_dest, n, inverse);
      }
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
    else if (lay.first_radix == 16)
    {
      Kernels::stage(data, tw + lay.inplace_tw_offset, n, 4, 4, inverse);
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
