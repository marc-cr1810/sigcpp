#pragma once

#include "sig/core/config.hpp"
#include "sig/simd/kernels.hpp"

#include <complex>
#include <cstddef>

namespace sig::simd::detail
{

// Internal linkage: every per-ISA target compiles this with its own
// instruction set (tools/check_target_symbols.sh).
namespace
{

// Block FIR: `count` outputs, output j being the dot of `taps` against the
// window starting at `in + j * stride`.
//
// This exists because the dispatch boundary was in the wrong place. The filter
// classes called the dispatched `dot_product` once per output sample, so a
// 16-tap filter paid a cross-translation-unit indirect call to do 16 taps of
// arithmetic -- measured at 31.1 ns per output against 13.4 ns for the same
// arithmetic inlined. Dispatch has to be amortized over a block; a per-sample
// primitive cannot be, however well written.
//
// `in_stride` carries a decimation factor, so a decimating filter computes only
// the outputs it keeps rather than discarding most of what it computed, and
// `out_stride` lets a polyphase interpolator write one arm straight into its
// interleaved output. Between them one kernel serves every filter class in the
// library rather than each growing its own.
//
// Complex samples take their taps with every value stored twice,
// [h0, h0, h1, h1, ...], which makes a complex-by-real dot a flat elementwise
// multiply-add with the real and imaginary parts in the even and odd lanes of
// one accumulator. `fir_blocked_taps_size` and `fill_fir_blocked_taps` in
// sig/filter/fir.hpp are the one place that layout is produced.
inline auto fir_block_cf32_generic(
    const std::complex<float>* __restrict in,
    const float* __restrict taps_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t in_stride,
    std::size_t out_stride,
    std::complex<float>* __restrict out) noexcept -> void
{
  constexpr std::size_t V = 8;
  const std::size_t n2 = 2 * n_taps;
  const std::size_t nv = n2 - (n2 % V);

  for (std::size_t j = 0; j < count; ++j)
  {
    const auto* wf = reinterpret_cast<const float*>(in + j * in_stride);
    alignas(64) float acc[V]{};
    float ar = 0.0f;
    float ai = 0.0f;

    for (std::size_t i = 0; i < nv; i += V)
    {
      for (std::size_t k = 0; k < V; ++k)
      {
        acc[k] += wf[i + k] * taps_dup[i + k];
      }
    }
    for (std::size_t i = nv; i < n2; i += 2)
    {
      ar += wf[i] * taps_dup[i];
      ai += wf[i + 1] * taps_dup[i + 1];
    }
    for (std::size_t k = 0; k < V; k += 2)
    {
      ar += acc[k];
      ai += acc[k + 1];
    }
    out[j * out_stride] = {ar, ai};
  }
}

// Windows that are each contiguous but scattered in memory: output j is the dot
// of `bank_dup + j * arm_stride` against `windows[j]`.
//
// The polyphase channelizer keeps a separate delay line per branch, which is
// what makes each branch's window contiguous, so the windows cannot be reached
// as a strided view of one buffer. A pointer per output is how one dispatched
// call still covers every branch: before this, the channelizer spent one
// dispatched dot per branch per block, which is one per input sample, and
// measured ~36 ns per input sample whatever the channel count -- more than the
// inverse FFT it feeds.
inline auto fir_block_gather_cf32_generic(
    const std::complex<float>* const* windows,
    const float* __restrict bank_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t arm_stride,
    std::complex<float>* __restrict out) noexcept -> void
{
  constexpr std::size_t V = 8;
  const std::size_t n2 = 2 * n_taps;
  const std::size_t nv = n2 - (n2 % V);

  for (std::size_t j = 0; j < count; ++j)
  {
    const auto* wf = reinterpret_cast<const float*>(windows[j]);
    const float* h = bank_dup + j * arm_stride;
    alignas(64) float acc[V]{};
    float ar = 0.0f;
    float ai = 0.0f;

    for (std::size_t i = 0; i < nv; i += V)
    {
      for (std::size_t k = 0; k < V; ++k)
      {
        acc[k] += wf[i + k] * h[i + k];
      }
    }
    for (std::size_t i = nv; i < n2; i += 2)
    {
      ar += wf[i] * h[i];
      ai += wf[i + 1] * h[i + 1];
    }
    for (std::size_t k = 0; k < V; k += 2)
    {
      ar += acc[k];
      ai += acc[k + 1];
    }
    out[j] = {ar, ai};
  }
}

// Real samples need no duplicated layout: the dot is already elementwise.
inline auto fir_block_f32_generic(
    const float* __restrict in,
    const float* __restrict taps,
    std::size_t n_taps,
    std::size_t count,
    std::size_t in_stride,
    std::size_t out_stride,
    float* __restrict out) noexcept -> void
{
  constexpr std::size_t V = 8;
  const std::size_t nv = n_taps - (n_taps % V);

  for (std::size_t j = 0; j < count; ++j)
  {
    const float* w = in + j * in_stride;
    alignas(64) float acc[V]{};
    float a = 0.0f;

    for (std::size_t i = 0; i < nv; i += V)
    {
      for (std::size_t k = 0; k < V; ++k)
      {
        acc[k] += w[i + k] * taps[i + k];
      }
    }
    for (std::size_t i = nv; i < n_taps; ++i)
    {
      a += w[i] * taps[i];
    }
    for (std::size_t k = 0; k < V; ++k)
    {
      a += acc[k];
    }
    out[j * out_stride] = a;
  }
}

} // namespace

}  // namespace sig::simd::detail
