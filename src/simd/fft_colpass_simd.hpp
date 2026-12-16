// SPDX-License-Identifier: MIT
#pragma once

// The column pass of a long transform N = N1 * n2 with N1 a codelet length
// (fft_plan_t's four-step route on x86):
//
//   out[k1 n2 + c] = w_N^(c k1) sum_j1 in[j1 n2 + c] w_N1^(j1 k1),  c < n2.
//
// K adjacent columns run in the K lanes of one vector, as in the first pass of
// fft_twopass_simd.hpp: their inputs are adjacent, so every load is a whole
// vector and nothing is gathered, and the codelet leaves column c's value k1
// in lane c of x[k1], which is where it belongs in the output row k1. So it
// needs no transpose either way, where the four-step route's general column
// pass copied K columns into a block, ran one plan call per column, and copied
// them back. The rows the pass leaves are then transformed in place, each
// whole and contiguous (fft_plan_t::exec_fourstep).
//
// Twiddles: N1 n2 = N values would be a table as large as the data, read once
// per transform, so they are built per group of COLPASS_G columns from two
// small tables. For a group starting at column c0, w_N^((c0 + l) k1) =
// w_N^(c0 k1) w_N^(l k1): the first factor is one complex number per k1,
// itself the product hi[e >> lo_bits] lo[e mod 2^lo_bits] for e = c0 k1 < N,
// and the second comes from `wl`, laid out to load straight into the lanes:
// for each k1, the COLPASS_G values (cos, cos) of w_N^(l k1), then their
// (sin, sin). Each twiddle is so a product of three correctly rounded values.

#include "sig/fft/fft_dit.hpp"
#include "sig/fft/fft_small.hpp"
#include "simd/fft_twopass_simd.hpp"
#include "simd/target_table.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <utility>

namespace sig::simd::detail
{

namespace
{

template <class Lanes>
struct fft_colpass_simd
{
  static constexpr std::size_t K = Lanes::K;
  static constexpr std::size_t G = COLPASS_G;
  static_assert(G % K == 0);
  using T = typename Lanes::template ops<false>::T;
  using c = typename Lanes::template ops<false>::c;
  using cpx = std::complex<T>;
  static constexpr std::size_t MAX_M = TWOPASS_MAX_M;

  using pass_t = void (*)(const cpx* in, cpx* out, std::size_t n2, std::size_t ld, const cpx* hi, const cpx* lo, unsigned lo_bits, const cpx* wl) noexcept;

  template <std::size_t N1, bool Inv>
  static auto pass(const cpx* in, cpx* out, std::size_t n2, std::size_t ld, const cpx* hi, const cpx* lo, unsigned lo_bits, const cpx* wl) noexcept
      -> void
  {
    using O = typename Lanes::template ops<Inv>;
    using cl = sig::detail::fft_small::codelet<O>;
    const std::size_t mask = (std::size_t{1} << lo_bits) - 1;
    const T* wt = reinterpret_cast<const T*>(wl);
    // When G does not divide n2 the last group starts G before the end and
    // recomputes up to G - 1 columns, as fft_twopass_simd.hpp does: safe
    // because the pass never runs in place. Its twiddle base is that of its
    // own first column, so `wl` serves it unchanged.
    for (std::size_t b = 0;; b += G)
    {
      const std::size_t c0 = (b + G > n2) ? n2 - G : b;
      T br[N1];
      T bi[N1];
      for (std::size_t k1 = 1; k1 < N1; ++k1)
      {
        const std::size_t e = c0 * k1;
        const cpx h = hi[e >> lo_bits];
        const cpx l = lo[e & mask];
        br[k1] = h.real() * l.real() - h.imag() * l.imag();
        bi[k1] = h.real() * l.imag() + h.imag() * l.real();
      }
      for (std::size_t l = 0; l < G; l += K)
      {
        c x[N1];
        cl::template run_s<N1>(in + c0 + l, n2, x);
        O::store(out + c0 + l, x[0]);
        twopass_each(std::make_index_sequence<N1 - 1>{}, [&](auto i) {
          constexpr std::size_t k1 = i + 1;
          const c ur = O::load_t(wt + 2 * (2 * k1 * G + l));
          const c ui = O::load_t(wt + 2 * ((2 * k1 + 1) * G + l));
          const c wr = O::mul_add(ui, -bi[k1], O::scale(ur, br[k1]));
          const c wi = O::mul_add(ur, bi[k1], O::scale(ui, br[k1]));
          O::store(out + k1 * ld + c0 + l, O::cmul2(x[k1], wr, wi));
        });
      }
      if (c0 + G >= n2)
      {
        break;
      }
    }
  }

  static constexpr auto has(std::size_t m) noexcept -> bool
  {
    return twopass_codelet(m) && m >= K;
  }

  template <bool Inv, std::size_t... M>
  static constexpr auto make(std::index_sequence<M...>) noexcept -> std::array<pass_t, MAX_M + 1>
  {
    return {(has(M) ? &pass<has(M) ? M : 4, Inv> : nullptr)...};
  }

  static constexpr std::array<pass_t, MAX_M + 1> FWD = make<false>(std::make_index_sequence<MAX_M + 1>{});
  static constexpr std::array<pass_t, MAX_M + 1> INV = make<true>(std::make_index_sequence<MAX_M + 1>{});

  // Does nothing for an n1 without a codelet or an n2 below COLPASS_G. `out`
  // must not overlap `in`.
  static auto run(
      const cpx* in,
      cpx* out,
      std::size_t n1,
      std::size_t n2,
      std::size_t ld,
      const cpx* hi,
      const cpx* lo,
      unsigned lo_bits,
      const cpx* wl,
      bool inverse) noexcept -> void
  {
    if (n1 > MAX_M || !has(n1) || n2 < G)
    {
      return;
    }
    (inverse ? INV : FWD)[n1](in, out, n2, ld, hi, lo, lo_bits, wl);
  }
};

// The same pass one column at a time in scalar code, as a direct DFT of
// length n1 accumulated in double: the scalar target's entry, there so that
// every target computes the route (the planner takes it only on x86).
template <typename T>
auto fft_colpass_scalar(
    const std::complex<T>* in,
    std::complex<T>* out,
    std::size_t n1,
    std::size_t n2,
    std::size_t ld,
    const std::complex<T>* hi,
    const std::complex<T>* lo,
    unsigned lo_bits,
    const std::complex<T>* wl,
    bool inverse) noexcept -> void
{
  if (n1 > TWOPASS_MAX_M || !twopass_codelet(n1) || n2 < COLPASS_G)
  {
    return;
  }
  const std::size_t mask = (std::size_t{1} << lo_bits) - 1;
  const double sgn = inverse ? 1.0 : -1.0;
  std::complex<double> x[TWOPASS_MAX_M];
  for (std::size_t c = 0; c < n2; ++c)
  {
    for (std::size_t j = 0; j < n1; ++j)
    {
      x[j] = std::complex<double>(in[j * n2 + c]);
    }
    // The group the vector pass computes column c in last.
    const std::size_t g = c - c % COLPASS_G;
    const std::size_t c0 = (g + COLPASS_G > n2) ? n2 - COLPASS_G : g;
    const std::size_t l = c - c0;
    for (std::size_t k1 = 0; k1 < n1; ++k1)
    {
      double ar = 0.0;
      double ai = 0.0;
      for (std::size_t j = 0; j < n1; ++j)
      {
        const double th = sgn * 6.28318530717958647692 * static_cast<double>((j * k1) % n1) / static_cast<double>(n1);
        const double cr = std::cos(th);
        const double ci = std::sin(th);
        ar += x[j].real() * cr - x[j].imag() * ci;
        ai += x[j].real() * ci + x[j].imag() * cr;
      }
      const std::size_t e = c0 * k1;
      const std::complex<T> b = sig::detail::fft_dit::tw_mul(hi[e >> lo_bits], lo[e & mask], false);
      const std::complex<T> u{wl[2 * k1 * COLPASS_G + l].real(), wl[(2 * k1 + 1) * COLPASS_G + l].real()};
      const std::complex<T> w = sig::detail::fft_dit::tw_mul(b, u, false);
      out[k1 * ld + c] = sig::detail::fft_dit::tw_mul(std::complex<T>(static_cast<T>(ar), static_cast<T>(ai)), w, inverse);
    }
  }
}

} // namespace

} // namespace sig::simd::detail
