// SPDX-License-Identifier: MIT
#pragma once

// The data movement of the four-step FFT (fft_plan_t::exec_fourstep): a
// strided block transpose, which gathers columns into a block, writes the
// block back as rows and writes the result out transposed, and the twiddle
// multiply between the column and row transforms. In the header these ran as
// scalar loops under the user's flags; here they run K x K register
// transposes (fft_dit_simd.hpp's `Ops::transpose`) and K twiddle products at
// a time.

#include "sig/fft/fft_dit.hpp"

#include <complex>
#include <cstddef>

namespace sig::simd::detail
{

namespace
{

// dst[c * dst_stride + r] = src[r * src_stride + c], r < rows, c < cols.
template <typename T>
auto fs_transpose_scalar(
    const std::complex<T>* src,
    std::size_t src_stride,
    std::complex<T>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void
{
  for (std::size_t r = 0; r < rows; ++r)
  {
    const std::complex<T>* s = src + r * src_stride;
    for (std::size_t c = 0; c < cols; ++c)
    {
      dst[c * dst_stride + r] = s[c];
    }
  }
}

template <class Ops>
auto fs_transpose_simd(
    const std::complex<typename Ops::T>* src,
    std::size_t src_stride,
    std::complex<typename Ops::T>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void
{
  using v = typename Ops::v;
  constexpr std::size_t K = Ops::K;
  if constexpr (K == 1)
  {
    fs_transpose_scalar(src, src_stride, dst, dst_stride, rows, cols);
  }
  else
  {
    const std::size_t rk = rows - rows % K;
    const std::size_t ck = cols - cols % K;
    const auto tile = [&](std::size_t r, std::size_t c) noexcept {
      v in[K];
      v out[K];
#pragma GCC unroll 8
      for (std::size_t i = 0; i < K; ++i)
      {
        in[i] = Ops::load(src + (r + i) * src_stride + c);
      }
      Ops::transpose(in, out);
#pragma GCC unroll 8
      for (std::size_t i = 0; i < K; ++i)
      {
        Ops::store(dst + (c + i) * dst_stride + r, out[i]);
      }
    };
    // The short side innermost, so a row of whichever side is long is read
    // or written whole before the next: walking the long side in the inner
    // loop wrote each destination line in pieces thousands of stores apart
    // (a block of 8 rows written out to 2048 destination rows ran the
    // four-step at 1M points 1.7x slower than scalar code in this order).
    if (rows >= cols)
    {
      for (std::size_t r = 0; r < rk; r += K)
      {
        for (std::size_t c = 0; c < ck; c += K)
        {
          tile(r, c);
        }
      }
    }
    else
    {
      for (std::size_t c = 0; c < ck; c += K)
      {
        for (std::size_t r = 0; r < rk; r += K)
        {
          tile(r, c);
        }
      }
    }
    // Remainders: the last cols % K columns of the first rk rows, then the
    // last rows % K rows.
    for (std::size_t r = 0; r < rk; ++r)
    {
      for (std::size_t c = ck; c < cols; ++c)
      {
        dst[c * dst_stride + r] = src[r * src_stride + c];
      }
    }
    for (std::size_t r = rk; r < rows; ++r)
    {
      for (std::size_t c = 0; c < cols; ++c)
      {
        dst[c * dst_stride + r] = src[r * src_stride + c];
      }
    }
  }
}

// out[a low + b] = in[a low + b] w, w = hi[a] lo[b] (conjugated for the
// inverse), for the n values of one column; `out` may be `in`.
template <typename T>
auto fs_twiddle_scalar(
    const std::complex<T>* in,
    std::complex<T>* out,
    const std::complex<T>* hi,
    const std::complex<T>* lo,
    std::size_t n,
    std::size_t low,
    bool inverse) noexcept -> void
{
  for (std::size_t a = 0; a * low < n; ++a)
  {
    const std::size_t b_end = std::min(low, n - a * low);
    for (std::size_t b = 0; b < b_end; ++b)
    {
      const std::complex<T> w = sig::detail::fft_dit::tw_mul(hi[a], lo[b], false);
      out[a * low + b] = sig::detail::fft_dit::tw_mul(in[a * low + b], w, inverse);
    }
  }
}

template <class Ops, bool Inv>
auto fs_twiddle_simd(
    const std::complex<typename Ops::T>* in,
    std::complex<typename Ops::T>* out,
    const std::complex<typename Ops::T>* hi,
    const std::complex<typename Ops::T>* lo,
    std::size_t n,
    std::size_t low) noexcept -> void
{
  using v = typename Ops::v;
  using T = typename Ops::T;
  constexpr std::size_t K = Ops::K;
  for (std::size_t a = 0; a * low < n; ++a)
  {
    const std::size_t base = a * low;
    const std::size_t b_end = std::min(low, n - base);
    std::complex<T> rep[K];
    for (std::size_t i = 0; i < K; ++i)
    {
      rep[i] = hi[a];
    }
    const v h = Ops::load(rep);
    const v hr = Ops::dup_re(h);
    const v hi_ = Ops::dup_im(h);
    std::size_t b = 0;
    for (; b + K <= b_end; b += K)
    {
      const v w = Ops::template tw_mul<false>(Ops::load(lo + b), hr, hi_);
      Ops::store(out + base + b, Ops::template tw_mul<Inv>(Ops::load(in + base + b), Ops::dup_re(w), Ops::dup_im(w)));
    }
    for (; b < b_end; ++b)
    {
      const std::complex<T> w = sig::detail::fft_dit::tw_mul(hi[a], lo[b], false);
      out[base + b] = sig::detail::fft_dit::tw_mul(in[base + b], w, Inv);
    }
  }
}

} // namespace

} // namespace sig::simd::detail
