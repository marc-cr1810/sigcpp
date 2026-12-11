// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Fixed-point inter-frame batch BCJR for the LTE 8-state turbo constituent code.
//
// The float batch kernel (turbo_batch_kernels.hpp) puts independent frames in
// the lanes, which removes the single-frame kernel's cross-lane permutes but
// does not add lanes: eight floats already fill a 256-bit register exactly, so
// batching there bought instruction-level parallelism rather than width.
//
// int16 metrics are what add width -- sixteen frames per 256-bit register
// instead of eight -- and they halve the alpha trace, which is the kernel's
// only large working set (K * 8 metrics, re-read in full by the backward
// sweep). Normalized max-log-MAP is exactly the algorithm that survives the
// move: it needs only add, subtract and max, with no exp or log to approximate.
// The exact Jacobian-logarithm variant is not offered here, and callers asking
// for it keep the float path.
//
// Range analysis, which is what makes plain (non-saturating) int16 arithmetic
// safe here. LLRs are quantized at TURBO_I16_SCALE and clipped to
// +-TURBO_I16_LLR_CLIP, so |sys|, |apriori| <= 768 and
// |gamma| <= (768 + 768)/2 + 768/2 = 1152. Metrics are normalized against state
// 0 after every step, which bounds their spread by the trellis merge depth
// rather than by K. Measured over 300 blocks per point at K = 512 and K = 6144
// and Eb/N0 from 0.5 to 2.5 dB, the largest intermediate magnitude anywhere in
// the recursion was 8636 -- dominated by the TURBO_I16_NEG_INF sentinel, with
// the true metric spread around 340 -- against the 32767 int16 limit, and
// nothing saturated. The app/ext computation at the end of each symbol is the
// one place a difference of two metrics can exceed that bound, so it alone
// widens to int32 and clamps.

#pragma once

#include <sig/core/config.hpp>

#include "simd/turbo_batch_kernels.hpp"

#include <sig/simd/kernels.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace sig::simd::detail
{

// Internal linkage: every per-ISA translation unit compiles these with its own
// instruction set, and with external linkage the linker would keep one copy of
// each template for all of them -- possibly the scalar target's.
namespace
{

// The LLR format and batch width are public (sig/simd/kernels.hpp) because
// callers have to quantize into them; the sentinel below is not.
using sig::simd::TURBO_BATCH_I16;
using sig::simd::turbo_window_bounds_t;
using sig::simd::TURBO_I16_LLR_CLIP;
using sig::simd::TURBO_I16_SCALE;

inline constexpr int16_t TURBO_I16_CLIP_Q = static_cast<int16_t>(TURBO_I16_LLR_CLIP * TURBO_I16_SCALE);

// Unreachable-state sentinel. Only has to sit well below any reachable
// normalized metric; keeping it small preserves overflow headroom, since it is
// the largest magnitude anywhere in the recursion.
inline constexpr int16_t TURBO_I16_NEG_INF = -8192;

// Subtract state 0 from every state in place. Descending `s` lets state 0 be its
// own last reader, so no copy is needed.
template <std::size_t Batch>
SIG_ALWAYS_INLINE auto turbo_batch_i16_normalize(int16_t* m) noexcept -> void
{
  for (std::size_t s = TURBO_STATES; s-- > 0;)
  {
    int16_t* row = m + s * Batch;
    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      row[b] = static_cast<int16_t>(row[b] - m[b]);
    }
  }
}

template <std::size_t Batch>
inline auto turbo_lte_siso_batch_i16_impl(
    const int16_t* __restrict sys,
    const int16_t* __restrict apriori,
    const int16_t* __restrict par,
    const int16_t* __restrict tail6,
    std::size_t k,
    int16_t* __restrict alpha_scratch,
    int16_t* __restrict ext_out,
    int16_t* __restrict app_out,
    const turbo_window_bounds_t* bounds) noexcept -> void
{
  constexpr std::size_t SB = TURBO_STATES * Batch;

  // Both recursions run in local double buffers for the same reason as the
  // float kernel: reading the previous step out of `alpha_scratch` leaves the
  // compiler unable to prove the next step does not overlap it, and it then
  // emits the lane loops scalar.
  alignas(64) int16_t a_store[2 * SB];
  alignas(64) int16_t b_store[2 * SB];
  alignas(64) int16_t b0v[SB];
  alignas(64) int16_t b1v[SB];
  alignas(64) int16_t hs[Batch];
  alignas(64) int16_t hp[Batch];
  alignas(64) int16_t l_in[Batch];
  alignas(64) int16_t m0[Batch];
  alignas(64) int16_t m1[Batch];

  int16_t* acur = a_store;
  int16_t* anext = a_store + SB;

  if (bounds != nullptr && bounds->alpha_init != nullptr)
  {
    std::copy_n(bounds->alpha_init, SB, acur);
  }
  else
  {
    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const int16_t init = (s == 0) ? int16_t{0} : TURBO_I16_NEG_INF;
      #pragma omp simd
      for (std::size_t b = 0; b < Batch; ++b)
      {
        acur[s * Batch + b] = init;
      }
    }
  }
  std::copy_n(acur, SB, alpha_scratch);

  for (std::size_t i = 0; i < k; ++i)
  {
    const int16_t* sys_i = sys + i * Batch;
    const int16_t* apr_i = apriori + i * Batch;
    const int16_t* par_i = par + i * Batch;
    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      hs[b] = static_cast<int16_t>((sys_i[b] + apr_i[b]) >> 1);
      hp[b] = static_cast<int16_t>(par_i[b] >> 1);
    }

    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const int16_t* p0 = acur + static_cast<std::size_t>(TURBO_PRE0[s]) * Batch;
      const int16_t* p1 = acur + static_cast<std::size_t>(TURBO_PRE1[s]) * Batch;
      const bool neg = TURBO_FWD_PAR[s] < 0.0f;
      int16_t* out = anext + s * Batch;
      #pragma omp simd
      for (std::size_t b = 0; b < Batch; ++b)
      {
        const int16_t g = neg ? static_cast<int16_t>(hs[b] - hp[b]) : static_cast<int16_t>(hs[b] + hp[b]);
        const int16_t v0 = static_cast<int16_t>(p0[b] + g);
        const int16_t v1 = static_cast<int16_t>(p1[b] - g);
        out[b] = v0 > v1 ? v0 : v1;
      }
    }
    turbo_batch_i16_normalize<Batch>(anext);
    std::copy_n(anext, SB, alpha_scratch + (i + 1) * SB);
    std::swap(acur, anext);
  }

  int16_t* beta = b_store;
  int16_t* beta_next = b_store + SB;

  const bool windowed = bounds != nullptr && bounds->beta_init != nullptr;
  if (windowed)
  {
    std::copy_n(bounds->beta_init, SB, beta);
  }
  else
  {
    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const int16_t init = (s == 0) ? int16_t{0} : TURBO_I16_NEG_INF;
      #pragma omp simd
      for (std::size_t b = 0; b < Batch; ++b)
      {
        beta[s * Batch + b] = init;
      }
    }
  }

  // Three tail steps terminate the trellis before the data sweep. Skipped when
  // the lanes are windows: they do not share a termination, so the caller has
  // already folded the tail into lane 15 of `beta_init`.
  for (std::size_t t = windowed ? 0 : 3; t-- > 0;)
  {
    const int16_t* ts = tail6 + (2 * t) * Batch;
    const int16_t* tp = tail6 + (2 * t + 1) * Batch;
    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      hs[b] = static_cast<int16_t>(ts[b] >> 1);
      hp[b] = static_cast<int16_t>(tp[b] >> 1);
    }
    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const int16_t* n0 = beta + static_cast<std::size_t>(TURBO_NXT0[s]) * Batch;
      const int16_t* n1 = beta + static_cast<std::size_t>(TURBO_NXT1[s]) * Batch;
      const bool neg = TURBO_BWD_PAR[s] < 0.0f;
      int16_t* out = beta_next + s * Batch;
      #pragma omp simd
      for (std::size_t b = 0; b < Batch; ++b)
      {
        const int16_t bg = neg ? static_cast<int16_t>(hs[b] - hp[b]) : static_cast<int16_t>(hs[b] + hp[b]);
        const int16_t v0 = static_cast<int16_t>(n0[b] + bg);
        const int16_t v1 = static_cast<int16_t>(n1[b] - bg);
        out[b] = v0 > v1 ? v0 : v1;
      }
    }
    turbo_batch_i16_normalize<Batch>(beta_next);
    std::swap(beta, beta_next);
  }

  for (std::size_t ii = k; ii-- > 0;)
  {
    const int16_t* cur_a = alpha_scratch + ii * SB;
    const int16_t* sys_i = sys + ii * Batch;
    const int16_t* apr_i = apriori + ii * Batch;
    const int16_t* par_i = par + ii * Batch;

    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      l_in[b] = static_cast<int16_t>(sys_i[b] + apr_i[b]);
      hs[b] = static_cast<int16_t>(l_in[b] >> 1);
      hp[b] = static_cast<int16_t>(par_i[b] >> 1);
    }

    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const int16_t* n0 = beta + static_cast<std::size_t>(TURBO_NXT0[s]) * Batch;
      const int16_t* n1 = beta + static_cast<std::size_t>(TURBO_NXT1[s]) * Batch;
      const bool neg = TURBO_BWD_PAR[s] < 0.0f;
      int16_t* o0 = b0v + s * Batch;
      int16_t* o1 = b1v + s * Batch;
      #pragma omp simd
      for (std::size_t b = 0; b < Batch; ++b)
      {
        const int16_t bg = neg ? static_cast<int16_t>(hs[b] - hp[b]) : static_cast<int16_t>(hs[b] + hp[b]);
        o0[b] = static_cast<int16_t>(n0[b] + bg);
        o1[b] = static_cast<int16_t>(n1[b] - bg);
      }
    }

    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      m0[b] = static_cast<int16_t>(cur_a[b] + b0v[b]);
      m1[b] = static_cast<int16_t>(cur_a[b] + b1v[b]);
    }
    for (std::size_t s = 1; s < TURBO_STATES; ++s)
    {
      const int16_t* a_s = cur_a + s * Batch;
      const int16_t* c0 = b0v + s * Batch;
      const int16_t* c1 = b1v + s * Batch;
      #pragma omp simd
      for (std::size_t b = 0; b < Batch; ++b)
      {
        const int16_t t0 = static_cast<int16_t>(a_s[b] + c0[b]);
        const int16_t t1 = static_cast<int16_t>(a_s[b] + c1[b]);
        m0[b] = m0[b] > t0 ? m0[b] : t0;
        m1[b] = m1[b] > t1 ? m1[b] : t1;
      }
    }

    int16_t* ext_i = ext_out + ii * Batch;
    int16_t* app_i = app_out + ii * Batch;
    // The only widening in the kernel: a difference of two metrics is the one
    // quantity whose range is not bounded by the analysis above.
    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      const int32_t app = static_cast<int32_t>(m0[b]) - static_cast<int32_t>(m1[b]);
      app_i[b] = static_cast<int16_t>(std::clamp(app, int32_t{-32767}, int32_t{32767}));
      // 0.75 * (app - l_in), the max-log extrinsic scaling, then clipped to the
      // same range the inputs are quantized into.
      const int32_t scaled = ((app - static_cast<int32_t>(l_in[b])) * 3) >> 2;
      ext_i[b] = static_cast<int16_t>(std::clamp(scaled,
                                                 static_cast<int32_t>(-TURBO_I16_CLIP_Q),
                                                 static_cast<int32_t>(TURBO_I16_CLIP_Q)));
    }

    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const int16_t* c0 = b0v + s * Batch;
      const int16_t* c1 = b1v + s * Batch;
      int16_t* out = beta_next + s * Batch;
      #pragma omp simd
      for (std::size_t b = 0; b < Batch; ++b)
      {
        out[b] = c0[b] > c1[b] ? c0[b] : c1[b];
      }
    }
    turbo_batch_i16_normalize<Batch>(beta_next);
    std::swap(beta, beta_next);
  }

  // `beta` now holds each window's left-edge metrics, which is the right-edge
  // boundary of the window to its left.
  if (bounds != nullptr && bounds->beta_out != nullptr)
  {
    std::copy_n(beta, SB, bounds->beta_out);
  }
}

// Beta at the data/tail boundary of a terminated trellis: the known end state
// run backwards through the three tail steps.
//
// The windowed decoder needs this separately because only the last window ends
// in the terminated state, and the lanes of one kernel call cannot each have
// their own termination. The caller computes it once -- the tail LLRs do not
// change between iterations -- and places it in lane 15 of `beta_init`.
template <std::size_t Batch>
inline auto turbo_tail_beta_i16(const int16_t* tail6, int16_t* beta_out) noexcept -> void
{
  constexpr std::size_t SB = TURBO_STATES * Batch;
  alignas(64) int16_t cur[SB];
  alignas(64) int16_t nxt[SB];
  alignas(64) int16_t hs[Batch];
  alignas(64) int16_t hp[Batch];

  for (std::size_t s = 0; s < TURBO_STATES; ++s)
  {
    const int16_t init = (s == 0) ? int16_t{0} : TURBO_I16_NEG_INF;
    for (std::size_t b = 0; b < Batch; ++b)
    {
      cur[s * Batch + b] = init;
    }
  }

  for (std::size_t t = 3; t-- > 0;)
  {
    const int16_t* ts = tail6 + (2 * t) * Batch;
    const int16_t* tp = tail6 + (2 * t + 1) * Batch;
    for (std::size_t b = 0; b < Batch; ++b)
    {
      hs[b] = static_cast<int16_t>(ts[b] >> 1);
      hp[b] = static_cast<int16_t>(tp[b] >> 1);
    }
    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const int16_t* n0 = cur + static_cast<std::size_t>(TURBO_NXT0[s]) * Batch;
      const int16_t* n1 = cur + static_cast<std::size_t>(TURBO_NXT1[s]) * Batch;
      const bool neg = TURBO_BWD_PAR[s] < 0.0f;
      int16_t* out = nxt + s * Batch;
      for (std::size_t b = 0; b < Batch; ++b)
      {
        const int16_t bg = neg ? static_cast<int16_t>(hs[b] - hp[b]) : static_cast<int16_t>(hs[b] + hp[b]);
        const int16_t v0 = static_cast<int16_t>(n0[b] + bg);
        const int16_t v1 = static_cast<int16_t>(n1[b] - bg);
        out[b] = v0 > v1 ? v0 : v1;
      }
    }
    turbo_batch_i16_normalize<Batch>(nxt);
    std::copy_n(nxt, SB, cur);
  }
  std::copy_n(cur, SB, beta_out);
}

inline auto turbo_lte_siso_batch_i16_generic(
    const int16_t* sys,
    const int16_t* apriori,
    const int16_t* par,
    const int16_t* tail6,
    std::size_t k,
    std::size_t batch,
    int16_t* alpha_scratch,
    int16_t* ext_out,
    int16_t* app_out,
    const turbo_window_bounds_t* bounds) noexcept -> void
{
  // Compile-time width, for the same reason as the float kernel: a runtime
  // `batch` puts the lane loops behind profitability guards that cost more than
  // they save.
  if (batch == TURBO_BATCH_I16)
  {
    turbo_lte_siso_batch_i16_impl<TURBO_BATCH_I16>(sys, apriori, par, tail6, k, alpha_scratch, ext_out, app_out,
                                                   bounds);
  }
}

} // namespace

}  // namespace sig::simd::detail
