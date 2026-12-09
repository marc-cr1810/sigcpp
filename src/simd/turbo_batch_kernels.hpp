// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Inter-frame batch BCJR for the LTE 8-state turbo constituent code.
//
// The single-frame kernel puts the eight trellis states in the eight lanes of a
// vector, which fills the register but leaves the decoder latency-bound: each
// forward step is a serial chain of two cross-lane permutes, an add, a max and a
// normalize -- roughly eighteen cycles of dependency for seven instructions of
// work, and the backward step pays two horizontal reductions on top.
//
// Putting independent frames in the lanes instead turns the state index into a
// plain array index: the permutes vanish, the horizontal reductions become
// vertical ones, and the eight state updates of a step are independent of each
// other, so they pipeline. What is left is ordinary data-parallel C++ over the
// batch dimension, which every per-ISA translation unit vectorizes on its own.

#pragma once

#include <sig/core/config.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace sig::simd::detail
{

// Widest batch a single kernel invocation accepts.
inline constexpr std::size_t TURBO_BATCH_MAX = 16;
inline constexpr std::size_t TURBO_STATES = 8;

// LTE (13,15)_8 trellis, transcribed from the single-frame kernel's shuffle
// masks: `pre0[s]` / `pre1[s]` are the predecessors of state `s` under input 0
// and 1, `nxt0[s]` / `nxt1[s]` its successors, and the parity arrays the sign
// the branch metric carries in the forward and backward recursions.
inline constexpr std::array<uint8_t, TURBO_STATES> TURBO_PRE0{0, 3, 4, 7, 1, 2, 5, 6};
inline constexpr std::array<uint8_t, TURBO_STATES> TURBO_PRE1{1, 2, 5, 6, 0, 3, 4, 7};
inline constexpr std::array<uint8_t, TURBO_STATES> TURBO_NXT0{0, 4, 5, 1, 2, 6, 7, 3};
inline constexpr std::array<uint8_t, TURBO_STATES> TURBO_NXT1{4, 0, 1, 5, 6, 2, 3, 7};
inline constexpr std::array<float, TURBO_STATES> TURBO_FWD_PAR{1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f};
inline constexpr std::array<float, TURBO_STATES> TURBO_BWD_PAR{1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f};

inline constexpr float TURBO_NEG_INF = -1.0e9f;

template <bool Exact>
[[nodiscard]] SIG_ALWAYS_INLINE auto turbo_max_star(float a, float b) noexcept -> float
{
  const float hi = a > b ? a : b;
  if constexpr (!Exact)
  {
    return hi;
  }
  else
  {
    const float lo = a > b ? b : a;
    return hi + std::log1p(std::exp(lo - hi));
  }
}

// Subtract state 0 from every state, in place, to keep the recursion bounded.
// Descending `s` lets state 0 be its own last reader, so no copy is needed.
//
// Every lane loop below carries `#pragma omp simd` (enabled by `-fopenmp-simd`,
// a vectorization directive only -- no OpenMP runtime, nothing linked). Without
// it GCC rules these fixed eight-iteration loops "not profitable", scalarizes
// the small local arrays and reassembles vectors element by element, which is
// slower than the single-frame kernel it is meant to beat.
template <std::size_t Batch>
SIG_ALWAYS_INLINE auto turbo_batch_normalize(float* m) noexcept -> void
{
  for (std::size_t s = TURBO_STATES; s-- > 0;)
  {
    float* row = m + s * Batch;
    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      row[b] -= m[b];
    }
  }
}

template <bool Exact, std::size_t Batch>
inline auto turbo_lte_siso_batch_impl(
    const float* __restrict sys,
    const float* __restrict apriori,
    const float* __restrict par,
    const float* __restrict tail6,
    std::size_t k,
    float ext_scale,
    float* __restrict alpha_scratch,
    float* __restrict ext_out,
    float* __restrict app_out) noexcept -> void
{
  constexpr std::size_t SB = TURBO_STATES * Batch;

  // Both recursions run entirely in local double buffers. Reading the previous
  // step straight out of `alpha_scratch` would leave the compiler unable to
  // prove the next step does not overlap it, and it then emits the lane loops
  // scalar -- the whole point of this layout is that they are one vector op.
  alignas(64) float a_store[2 * SB];
  alignas(64) float b_store[2 * SB];
  alignas(64) float b0v[SB];
  alignas(64) float b1v[SB];
  alignas(64) float hs[Batch];
  alignas(64) float hp[Batch];
  alignas(64) float l_in[Batch];
  alignas(64) float m0[Batch];
  alignas(64) float m1[Batch];

  float* acur = a_store;
  float* anext = a_store + SB;

  // ---- Forward recursion, every step mirrored out for the backward sweep ----
  for (std::size_t s = 0; s < TURBO_STATES; ++s)
  {
    const float init = (s == 0) ? 0.0f : TURBO_NEG_INF;
    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      acur[s * Batch + b] = init;
    }
  }
  std::copy_n(acur, SB, alpha_scratch);

  for (std::size_t i = 0; i < k; ++i)
  {
    const float* sys_i = sys + i * Batch;
    const float* apr_i = apriori + i * Batch;
    const float* par_i = par + i * Batch;
    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      hs[b] = 0.5f * (sys_i[b] + apr_i[b]);
      hp[b] = 0.5f * par_i[b];
    }

    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const float* p0 = acur + static_cast<std::size_t>(TURBO_PRE0[s]) * Batch;
      const float* p1 = acur + static_cast<std::size_t>(TURBO_PRE1[s]) * Batch;
      const float fs = TURBO_FWD_PAR[s];
      float* out = anext + s * Batch;
      #pragma omp simd
      for (std::size_t b = 0; b < Batch; ++b)
      {
        const float g = hs[b] + fs * hp[b];
        out[b] = turbo_max_star<Exact>(p0[b] + g, p1[b] - g);
      }
    }
    turbo_batch_normalize<Batch>(anext);
    std::copy_n(anext, SB, alpha_scratch + (i + 1) * SB);
    std::swap(acur, anext);
  }

  // ---- Backward recursion ---------------------------------------------------
  float* beta = b_store;
  float* beta_next = b_store + SB;

  for (std::size_t s = 0; s < TURBO_STATES; ++s)
  {
    const float init = (s == 0) ? 0.0f : TURBO_NEG_INF;
    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      beta[s * Batch + b] = init;
    }
  }

  // Three tail steps terminate the trellis before the data sweep begins.
  for (std::size_t t = 3; t-- > 0;)
  {
    const float* ts = tail6 + (2 * t) * Batch;
    const float* tp = tail6 + (2 * t + 1) * Batch;
    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      hs[b] = 0.5f * ts[b];
      hp[b] = 0.5f * tp[b];
    }
    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const float* n0 = beta + static_cast<std::size_t>(TURBO_NXT0[s]) * Batch;
      const float* n1 = beta + static_cast<std::size_t>(TURBO_NXT1[s]) * Batch;
      const float bs = TURBO_BWD_PAR[s];
      float* out = beta_next + s * Batch;
      #pragma omp simd
      for (std::size_t b = 0; b < Batch; ++b)
      {
        const float bg = hs[b] + bs * hp[b];
        out[b] = turbo_max_star<Exact>(n0[b] + bg, n1[b] - bg);
      }
    }
    turbo_batch_normalize<Batch>(beta_next);
    std::swap(beta, beta_next);
  }

  for (std::size_t ii = k; ii-- > 0;)
  {
    const float* cur_a = alpha_scratch + ii * SB;
    const float* sys_i = sys + ii * Batch;
    const float* apr_i = apriori + ii * Batch;
    const float* par_i = par + ii * Batch;

    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      l_in[b] = sys_i[b] + apr_i[b];
      hs[b] = 0.5f * l_in[b];
      hp[b] = 0.5f * par_i[b];
    }

    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const float* n0 = beta + static_cast<std::size_t>(TURBO_NXT0[s]) * Batch;
      const float* n1 = beta + static_cast<std::size_t>(TURBO_NXT1[s]) * Batch;
      const float bs = TURBO_BWD_PAR[s];
      float* o0 = b0v + s * Batch;
      float* o1 = b1v + s * Batch;
      #pragma omp simd
      for (std::size_t b = 0; b < Batch; ++b)
      {
        const float bg = hs[b] + bs * hp[b];
        o0[b] = n0[b] + bg;
        o1[b] = n1[b] - bg;
      }
    }

    // Per-frame APP: what was a horizontal max* over the state lanes is now a
    // vertical one over the eight state rows, so each lane keeps its own frame.
    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      m0[b] = cur_a[b] + b0v[b];
      m1[b] = cur_a[b] + b1v[b];
    }
    for (std::size_t s = 1; s < TURBO_STATES; ++s)
    {
      const float* a_s = cur_a + s * Batch;
      const float* c0 = b0v + s * Batch;
      const float* c1 = b1v + s * Batch;
      #pragma omp simd
      for (std::size_t b = 0; b < Batch; ++b)
      {
        m0[b] = turbo_max_star<Exact>(m0[b], a_s[b] + c0[b]);
        m1[b] = turbo_max_star<Exact>(m1[b], a_s[b] + c1[b]);
      }
    }

    float* ext_i = ext_out + ii * Batch;
    float* app_i = app_out + ii * Batch;
    #pragma omp simd
    for (std::size_t b = 0; b < Batch; ++b)
    {
      const float app = m0[b] - m1[b];
      app_i[b] = app;
      ext_i[b] = std::clamp((app - l_in[b]) * ext_scale, -24.0f, 24.0f);
    }

    for (std::size_t s = 0; s < TURBO_STATES; ++s)
    {
      const float* c0 = b0v + s * Batch;
      const float* c1 = b1v + s * Batch;
      float* out = beta_next + s * Batch;
      #pragma omp simd
      for (std::size_t b = 0; b < Batch; ++b)
      {
        out[b] = turbo_max_star<Exact>(c0[b], c1[b]);
      }
    }
    turbo_batch_normalize<Batch>(beta_next);
    std::swap(beta, beta_next);
  }
}

inline auto turbo_lte_siso_batch_generic(
    const float* sys,
    const float* apriori,
    const float* par,
    const float* tail6,
    std::size_t k,
    std::size_t batch,
    float ext_scale,
    bool exact_log_map,
    float* alpha_scratch,
    float* ext_out,
    float* app_out) noexcept -> void
{
  // The batch width must be a compile-time constant or the lane loops, only
  // `batch` iterations long, get vectorized behind runtime guards that cost more
  // than they save. Only the widths the decoders actually use are instantiated.
  if (batch == 8)
  {
    if (exact_log_map)
    {
      turbo_lte_siso_batch_impl<true, 8>(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
    }
    else
    {
      turbo_lte_siso_batch_impl<false, 8>(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
    }
  }
  else if (batch == 16)
  {
    if (exact_log_map)
    {
      turbo_lte_siso_batch_impl<true, 16>(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
    }
    else
    {
      turbo_lte_siso_batch_impl<false, 16>(sys, apriori, par, tail6, k, ext_scale, alpha_scratch, ext_out, app_out);
    }
  }
}

}  // namespace sig::simd::detail
