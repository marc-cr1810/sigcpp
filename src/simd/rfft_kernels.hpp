// SPDX-License-Identifier: MIT
#pragma once

// The real FFT's twist (sig/fft/rfft_plan.hpp): the pass that turns the
// half-length complex FFT of an even real signal into its half spectrum
// (forward), or a half spectrum into the half-length input of the inverse.
// Bin k pairs with bin m - k:
//
//   forward   a = w[k], b = conj(w[m - k]), t = tw[k]
//             out[k]     =       (a + b) / 2 + (-i)(a - b) t / 2
//             out[m - k] = conj( (a + b) / 2 - (-i)(a - b) t / 2 )
//   inverse   a = in[k], b = conj(in[m - k])
//             out[k]     =       (a + b) + i (a - b) conj(t)
//             out[m - k] = conj( (a + b) - i (a - b) conj(t) )
//
// for k = 1 .. k_end - 1; the caller writes bins 0, m / 2 and m. Written once
// against a target's FFT operations (fft_dit_simd.hpp's `Ops`, plus conj and
// reverse): K values of k at a time and the K mirrored values of m - k,
// reversed into the same lanes. In the header this loop compiled to scalar
// code under the user's flags, a third of the transform at 512-4096 points.

#include "sig/fft/fft_dit.hpp"

#include <complex>
#include <cstddef>

namespace sig::simd::detail
{

namespace
{

template <bool Inv, typename T>
SIG_ALWAYS_INLINE auto rfft_twist_one(
    const std::complex<T>* in,
    const std::complex<T>* tw,
    std::complex<T>* out,
    std::size_t m,
    std::size_t k) noexcept -> void
{
  const T ar = in[k].real();
  const T ai = in[k].imag();
  const T br = in[m - k].real();
  const T bi = -in[m - k].imag();
  const T er = ar + br;
  const T ei = ai + bi;
  const T dr = ar - br;
  const T di = ai - bi;
  const T wr = tw[k].real();
  const T wi = tw[k].imag();
  // p = d t (forward) or d conj(t) (inverse); r = -i p or +i p.
  const T pr = Inv ? dr * wr + di * wi : dr * wr - di * wi;
  const T pi = Inv ? di * wr - dr * wi : di * wr + dr * wi;
  const T rr = Inv ? -pi : pi;
  const T ri = Inv ? pr : -pr;
  const T h = Inv ? T{1} : T{0.5};
  out[k] = {h * (er + rr), h * (ei + ri)};
  out[m - k] = {h * (er - rr), -h * (ei - ri)};
}

template <bool Inv, typename T>
auto rfft_twist_scalar(
    const std::complex<T>* in,
    const std::complex<T>* tw,
    std::complex<T>* out,
    std::size_t m,
    std::size_t k_end) noexcept -> void
{
  for (std::size_t k = 1; k < k_end; ++k)
  {
    rfft_twist_one<Inv>(in, tw, out, m, k);
  }
}

template <class Ops, bool Inv>
auto rfft_twist_simd(
    const std::complex<typename Ops::T>* in,
    const std::complex<typename Ops::T>* tw,
    std::complex<typename Ops::T>* out,
    std::size_t m,
    std::size_t k_end) noexcept -> void
{
  using v = typename Ops::v;
  using T = typename Ops::T;
  constexpr std::size_t K = Ops::K;
  std::size_t k = 1;
  // A block of k .. k + K - 1 and its mirror m - k - K + 1 .. m - k, while
  // the two stay apart and below k_end; each pair is read before either is
  // written, so `out` may be `in`.
  for (; k + K <= k_end && 2 * (k + K - 1) < m; k += K)
  {
    const std::size_t j = m - k - (K - 1);
    const v a = Ops::load(in + k);
    const v b = Ops::conj(Ops::reverse(Ops::load(in + j)));
    const v w = Ops::load(tw + k);
    const v e = Ops::add(a, b);
    const v r = Ops::template rot<Inv>(Ops::template tw_mul<Inv>(Ops::sub(a, b), Ops::dup_re(w), Ops::dup_im(w)));
    v lo = Ops::add(e, r);
    v hi = Ops::conj(Ops::sub(e, r));
    if constexpr (!Inv)
    {
      lo = Ops::scale(lo, T{0.5});
      hi = Ops::scale(hi, T{0.5});
    }
    Ops::store(out + k, lo);
    Ops::store(out + j, Ops::reverse(hi));
  }
  for (; k < k_end; ++k)
  {
    rfft_twist_one<Inv>(in, tw, out, m, k);
  }
}

} // namespace

} // namespace sig::simd::detail
