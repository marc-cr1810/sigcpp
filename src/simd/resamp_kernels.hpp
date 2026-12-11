#pragma once

#include "sig/core/config.hpp"
#include "sig/simd/kernels.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>

namespace sig::simd::detail
{

// Internal linkage: every per-ISA target compiles this with its own
// instruction set (tools/check_target_symbols.sh).
namespace
{

// Arbitrary-ratio resampler output block.
//
// The resampler used to call the dispatched `dot_product` once or twice per
// output sample. For a 16-tap arm that is the wrong granularity by a wide
// margin: measured on two 16-tap complex-by-real dots, going through the
// dispatch table cost 31.1 ns per output against 13.4 ns for the same
// arithmetic inlined, so roughly 18 ns of every output was call overhead rather
// than filtering. Dispatch has to be amortized over a block of outputs, not
// paid per output.
//
// The control logic stays in the header, which precomputes one triple per
// output -- where the window starts, which arm, and how far between arms --
// leaving this kernel pure arithmetic. That keeps the resampler's timing
// recurrence in one place instead of restating it in every target, and makes
// the kernel identical in shape across ISAs.
//
// `pos[j]` is the index in `in` of the OLDEST sample of output j's window, so
// the window is `in[pos[j] .. pos[j] + taps - 1]` against time-reversed taps.
//
// The banks arrive with every tap stored twice, h = [h0, h0, h1, h1, ...]. That
// is what turns a complex-by-real dot into a flat elementwise multiply-add over
// 2 * taps floats, with the real and imaginary parts falling out of the even and
// odd lanes of one accumulator at the end. Written the obvious way instead --
// indexing wf[2 * i] and wf[2 * i + 1] against a single h[i] -- this kernel
// measured 36.4 ns per output where the same arithmetic inlined took 13.4: the
// stride-two window reads against a scalar tap give the vectorizer a gather and
// a broadcast per element rather than one load and one FMA.
template <bool Interpolated>
inline auto resamp_arb_block_impl(
    const std::complex<float>* __restrict in,
    const float* __restrict bank_dup,
    const float* __restrict diff_dup,
    const uint32_t* __restrict pos,
    const uint32_t* __restrict arm,
    const float* __restrict frac,
    std::size_t count,
    std::size_t taps,
    std::complex<float>* __restrict out) noexcept -> void
{
  constexpr std::size_t V = 8;
  const std::size_t n2 = 2 * taps;
  const std::size_t nv = n2 - (n2 % V);

  for (std::size_t j = 0; j < count; ++j)
  {
    const auto* wf = reinterpret_cast<const float*>(in + pos[j]);
    const float* h = bank_dup + static_cast<std::size_t>(arm[j]) * n2;

    alignas(64) float acc[V]{};
    float ar = 0.0f;
    float ai = 0.0f;

    if constexpr (Interpolated)
    {
      // dot(w, h) + f * dot(w, d) is dot(w, h + f * d), which is the same
      // flop count through a single accumulator chain. Carrying two
      // accumulators instead measured 44.2 ns per output against 20.0: the
      // second chain does not fit alongside the first, and the loop stops
      // vectorizing cleanly.
      const float* d = diff_dup + static_cast<std::size_t>(arm[j]) * n2;
      const float f = frac[j];

      for (std::size_t i = 0; i < nv; i += V)
      {
        for (std::size_t k = 0; k < V; ++k)
        {
          acc[k] += wf[i + k] * (h[i + k] + f * d[i + k]);
        }
      }
      for (std::size_t i = nv; i < n2; i += 2)
      {
        ar += wf[i] * (h[i] + f * d[i]);
        ai += wf[i + 1] * (h[i + 1] + f * d[i + 1]);
      }
      for (std::size_t k = 0; k < V; k += 2)
      {
        ar += acc[k];
        ai += acc[k + 1];
      }
      out[j] = {ar, ai};
    }
    else
    {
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
}

inline auto resamp_arb_block_generic(
    const std::complex<float>* in,
    const float* bank_rev,
    const float* diff_rev,
    const uint32_t* pos,
    const uint32_t* arm,
    const float* frac,
    std::size_t count,
    std::size_t taps,
    bool interpolated,
    std::complex<float>* out) noexcept -> void
{
  if (interpolated)
  {
    resamp_arb_block_impl<true>(in, bank_rev, diff_rev, pos, arm, frac, count, taps, out);
  }
  else
  {
    resamp_arb_block_impl<false>(in, bank_rev, diff_rev, pos, arm, frac, count, taps, out);
  }
}

// The same block for real samples. A real window against real taps is a plain
// dot product, so the banks are the time-reversed ones as they are -- no
// duplicated taps -- and the accumulator's lanes all sum into one output.
template <bool Interpolated>
inline auto resamp_arb_block_f32_impl(
    const float* __restrict in,
    const float* __restrict bank_rev,
    const float* __restrict diff_rev,
    const uint32_t* __restrict pos,
    const uint32_t* __restrict arm,
    const float* __restrict frac,
    std::size_t count,
    std::size_t taps,
    float* __restrict out) noexcept -> void
{
  constexpr std::size_t V = 8;
  const std::size_t nv = taps - (taps % V);

  for (std::size_t j = 0; j < count; ++j)
  {
    const float* w = in + pos[j];
    const float* h = bank_rev + static_cast<std::size_t>(arm[j]) * taps;
    alignas(64) float acc[V]{};
    float tail = 0.0f;
    if constexpr (Interpolated)
    {
      // As for complex samples: one chain over h + f * d.
      const float* d = diff_rev + static_cast<std::size_t>(arm[j]) * taps;
      const float f = frac[j];
      for (std::size_t i = 0; i < nv; i += V)
      {
        for (std::size_t k = 0; k < V; ++k)
        {
          acc[k] += w[i + k] * (h[i + k] + f * d[i + k]);
        }
      }
      for (std::size_t i = nv; i < taps; ++i)
      {
        tail += w[i] * (h[i] + f * d[i]);
      }
    }
    else
    {
      for (std::size_t i = 0; i < nv; i += V)
      {
        for (std::size_t k = 0; k < V; ++k)
        {
          acc[k] += w[i + k] * h[i + k];
        }
      }
      for (std::size_t i = nv; i < taps; ++i)
      {
        tail += w[i] * h[i];
      }
    }
    for (std::size_t k = 0; k < V; ++k)
    {
      tail += acc[k];
    }
    out[j] = tail;
  }
}

inline auto resamp_arb_block_f32_generic(
    const float* in,
    const float* bank_rev,
    const float* diff_rev,
    const uint32_t* pos,
    const uint32_t* arm,
    const float* frac,
    std::size_t count,
    std::size_t taps,
    bool interpolated,
    float* out) noexcept -> void
{
  if (interpolated)
  {
    resamp_arb_block_f32_impl<true>(in, bank_rev, diff_rev, pos, arm, frac, count, taps, out);
  }
  else
  {
    resamp_arb_block_f32_impl<false>(in, bank_rev, diff_rev, pos, arm, frac, count, taps, out);
  }
}

} // namespace

}  // namespace sig::simd::detail
