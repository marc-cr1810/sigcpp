// SPDX-License-Identifier: MIT
#pragma once

// Shared FFT micro-kernels that are not written as intrinsics.
//
// This header is included by every per-ISA translation unit so each target
// compiles its own copy under its own `-m` flags; internal linkage keeps a wider
// copy from ever being linked into a narrower code path.

#include "simd/target_table.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>

namespace sig::simd::detail
{

namespace
{

// Fused bit-reversal permutation and twiddle-free radix-4 first pass.
//
// Writing `out[i] = in[bitrev(i)]` as its own pass costs a scalar gather over
// the whole transform before any vector work starts. Iterating the *destination*
// group index in bit-reversed order instead makes every read sequential:
// for `i = 4b + j` and `Q = N / 4`, `bitrev(4b + j) = bitrev2(j) * Q + c` with
// `c = bitrev(b)`, so group `b` reads `in[c]`, `in[c + 2Q]`, `in[c + Q]`,
// `in[c + 3Q]` - four unit-stride streams - and writes four contiguous outputs.
//
// `bitrev4[c]` holds the output element index `4 * bitrev(c)` for `c < N / 4`.
// `in` and `out` must not alias.
inline auto fft_bitrev_radix4_generic(
    const std::complex<float>* in,
    std::complex<float>* out,
    const uint32_t* bitrev4,
    std::size_t n,
    bool inverse) noexcept -> void
{
  const std::size_t q = n / 4;
  const float sgn = inverse ? 1.0f : -1.0f;
  for (std::size_t c = 0; c < q; ++c)
  {
    const auto x0 = in[c];
    const auto x1 = in[c + 2 * q];
    const auto x2 = in[c + q];
    const auto x3 = in[c + 3 * q];

    const auto a0 = x0 + x1;
    const auto a1 = x0 - x1;
    const auto a2 = x2 + x3;
    const auto a3 = x2 - x3;
    const std::complex<float> t3{-sgn * a3.imag(), sgn * a3.real()};

    std::complex<float>* d = out + bitrev4[c];
    d[0] = a0 + a2;
    d[1] = a1 + t3;
    d[2] = a0 - a2;
    d[3] = a1 - t3;
  }
}

// `sub_len == 1` stage for an odd radix: unity twiddles, contiguous outputs.
// Out of line for the same reason as `fft_stockham_odd_tail`.
template <std::size_t P>
SIG_NOINLINE auto fft_stockham_l1_odd(
    const std::complex<float>* src,
    std::complex<float>* dst,
    std::size_t next_stride,
    std::size_t q_begin,
    float sgn) noexcept -> void
{
  for (std::size_t q = q_begin; q < next_stride; ++q)
  {
    std::array<std::complex<float>, P> z{};
    for (std::size_t j = 0; j < P; ++j)
    {
      z[j] = src[q + j * next_stride];
    }
    scalar::odd_radix_butterfly<P>(z, dst + P * q, 1, sgn);
  }
}

// Stockham stage with `sub_len == 1`: every twiddle is unity, so the pass is a
// pure radix-`r` butterfly over `next_stride` groups. Reading `r` unit-stride
// streams over `q` and transposing before the store keeps both sides sequential,
// where the generic `k`-major kernel would run one scalar butterfly per group.
inline auto fft_stockham_l1_generic(
    const std::complex<float>* src,
    std::complex<float>* dst,
    std::size_t radix,
    std::size_t next_stride,
    std::size_t q_begin,
    bool inverse) noexcept -> void
{
  const float sgn = inverse ? 1.0f : -1.0f;
  if (radix == 4)
  {
    const auto* s0 = src;
    const auto* s1 = src + next_stride;
    const auto* s2 = src + 2 * next_stride;
    const auto* s3 = src + 3 * next_stride;
    for (std::size_t q = q_begin; q < next_stride; ++q)
    {
      const auto z0 = s0[q];
      const auto z1 = s1[q];
      const auto z2 = s2[q];
      const auto z3 = s3[q];
      const auto a0 = z0 + z2;
      const auto a1 = z0 - z2;
      const auto a2 = z1 + z3;
      const auto d13 = z1 - z3;
      const std::complex<float> t3{-sgn * d13.imag(), sgn * d13.real()};
      std::complex<float>* d = dst + 4 * q;
      d[0] = a0 + a2;
      d[1] = a1 + t3;
      d[2] = a0 - a2;
      d[3] = a1 - t3;
    }
    return;
  }
  if (radix == 2)
  {
    const auto* s0 = src;
    const auto* s1 = src + next_stride;
    for (std::size_t q = q_begin; q < next_stride; ++q)
    {
      const auto z0 = s0[q];
      const auto z1 = s1[q];
      std::complex<float>* d = dst + 2 * q;
      d[0] = z0 + z1;
      d[1] = z0 - z1;
    }
    return;
  }
  if (radix == 3)
  {
    constexpr float SIN_120 = 0.86602540378443864676f;
    const auto* s0 = src;
    const auto* s1 = src + next_stride;
    const auto* s2 = src + 2 * next_stride;
    for (std::size_t q = q_begin; q < next_stride; ++q)
    {
      const auto z0 = s0[q];
      const auto z1 = s1[q];
      const auto z2 = s2[q];
      const auto sum12 = z1 + z2;
      const auto dif12 = z1 - z2;
      const auto center = z0 - 0.5f * sum12;
      const std::complex<float> rot{-sgn * SIN_120 * dif12.imag(), sgn * SIN_120 * dif12.real()};
      std::complex<float>* d = dst + 3 * q;
      d[0] = z0 + sum12;
      d[1] = center + rot;
      d[2] = center - rot;
    }
    return;
  }

  if (radix != 5)
  {
    // Odd radices 7, 11 and 13: all twiddles are unity at sub_len == 1, so the
    // pass is a bare butterfly per group with contiguous outputs.
    switch (radix)
    {
    case 7:
      fft_stockham_l1_odd<7>(src, dst, next_stride, q_begin, sgn);
      return;
    case 11:
      fft_stockham_l1_odd<11>(src, dst, next_stride, q_begin, sgn);
      return;
    case 13:
      fft_stockham_l1_odd<13>(src, dst, next_stride, q_begin, sgn);
      return;
    default:
      // The planner emits no other radix; produce nothing rather than silently
      // computing a radix-5 pass over a stage that is not radix 5.
      return;
    }
  }

  constexpr float C5_1 = 0.30901699437494742410f;
  constexpr float C5_2 = -0.80901699437494742410f;
  constexpr float S5_1 = 0.95105651629515357212f;
  constexpr float S5_2 = 0.58778525229247312917f;
  const auto* s0 = src;
  const auto* s1 = src + next_stride;
  const auto* s2 = src + 2 * next_stride;
  const auto* s3 = src + 3 * next_stride;
  const auto* s4 = src + 4 * next_stride;
  for (std::size_t q = q_begin; q < next_stride; ++q)
  {
    const auto z0 = s0[q];
    const auto z1 = s1[q];
    const auto z2 = s2[q];
    const auto z3 = s3[q];
    const auto z4 = s4[q];
    const auto s14 = z1 + z4;
    const auto s23 = z2 + z3;
    const auto d14 = z1 - z4;
    const auto d23 = z2 - z3;
    const auto r1 = z0 + C5_1 * s14 + C5_2 * s23;
    const auto r2 = z0 + C5_2 * s14 + C5_1 * s23;
    const auto q1_raw = S5_1 * d14 + S5_2 * d23;
    const auto q2_raw = S5_2 * d14 - S5_1 * d23;
    const std::complex<float> q1{-sgn * q1_raw.imag(), sgn * q1_raw.real()};
    const std::complex<float> q2{-sgn * q2_raw.imag(), sgn * q2_raw.real()};
    std::complex<float>* d = dst + 5 * q;
    d[0] = z0 + s14 + s23;
    d[1] = r1 + q1;
    d[2] = r2 + q2;
    d[3] = r2 - q2;
    d[4] = r1 - q1;
  }
}

} // namespace

} // namespace sig::simd::detail
