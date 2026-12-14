// SPDX-License-Identifier: MIT
#pragma once

// Single-frame turbo SISO kernels shared by the x86 targets that have AVX2 and
// FMA (the AVX2 and AVX-512 ones). Like x86_fec_kernels.hpp, everything is in
// an anonymous namespace: each target's copy is compiled for its own
// instruction set and never merged with another's.

#include "simd/target_table.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>

#include <immintrin.h>

namespace sig::simd::detail
{

namespace
{

#if defined(__AVX2__) && defined(__FMA__)

// e^x for x in [-87, 0], eight lanes: turbo_exp_nonpos (turbo_batch_kernels.hpp).
SIG_ALWAYS_INLINE auto turbo_exp_nonpos_avx2(__m256 x) noexcept -> __m256
{
  const __m256 shift = _mm256_set1_ps(12582912.0f);
  const __m256 n = _mm256_sub_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(1.4426950408889634f), shift), shift);
  const __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.428606765330187e-06f),
                                    _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145751953125f), x));
  __m256 p = _mm256_fmadd_ps(r, _mm256_set1_ps(0.0083333333f), _mm256_set1_ps(0.0416666667f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666667f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

// ln x for x in [FLT_MIN, FLT_MAX], eight lanes: turbo_log_pos.
SIG_ALWAYS_INLINE auto turbo_log_pos_avx2(__m256 x) noexcept -> __m256
{
  const __m256i rebias = _mm256_set1_epi32(0x3F3504F3);
  const __m256i off = _mm256_sub_epi32(_mm256_castps_si256(x), rebias);
  const __m256 e = _mm256_cvtepi32_ps(_mm256_srai_epi32(off, 23));
  const __m256 m = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_and_si256(off, _mm256_set1_epi32(0x007FFFFF)), rebias));
  const __m256 f = _mm256_sub_ps(m, _mm256_set1_ps(1.0f));
  __m256 q = _mm256_fmadd_ps(f, _mm256_set1_ps(0.0927228331565857f), _mm256_set1_ps(-0.14118431508541107f));
  q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(0.14676378667354584f));
  q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(-0.16592855751514435f));
  q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(0.19985128939151764f));
  q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(-0.2500092089176178f));
  q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(0.3333340883255005f));
  const __m256 f2 = _mm256_mul_ps(f, f);
  const __m256 poly = _mm256_fmadd_ps(_mm256_mul_ps(f2, f), q, _mm256_fnmadd_ps(f2, _mm256_set1_ps(0.5f), f));
  return _mm256_fmadd_ps(e, _mm256_set1_ps(0.6931471805599453f), poly);
}

// e^(-2|h|), its exponent floored at `lim`, carrying h's sign: negative when
// h < 0. A NaN h (an infinite LLR met by its opposite) is h = 0, no evidence:
// minps returns its second operand when either is NaN.
SIG_ALWAYS_INLINE auto turbo_lin_signed_avx2(__m256 h, float lim) noexcept -> __m256
{
  const __m256 sign = _mm256_set1_ps(-0.0f);
  const __m256 x = _mm256_min_ps(_mm256_mul_ps(_mm256_andnot_ps(sign, h), _mm256_set1_ps(-2.0f)), _mm256_setzero_ps());
  const __m256 e = turbo_exp_nonpos_avx2(_mm256_max_ps(x, _mm256_set1_ps(lim)));
  const __m256 neg = _mm256_cmp_ps(h, _mm256_setzero_ps(), _CMP_LT_OQ);
  return _mm256_or_ps(e, _mm256_and_ps(neg, sign));
}

// Exact Log-MAP as the normalized MAP recursion, the linear-domain trellis of
// turbo_lte_siso_batch_linear (see there for the branch factors, the caps on
// |hs| and |hp| and why the extrinsic leaves the systematic factor out) with
// the eight states in the lanes of one register, as the max-log kernel has
// them.
//
// The recursion is the latency of one step after another, so the forward and
// backward ones run interleaved, each half the frame at a time: first alpha
// over bits [0, h) and beta over [h, k), each storing its metrics; then alpha
// over [h, k) and beta over [0, h), each meeting the other's stored metrics
// to form the extrinsic sums. Alpha rows 0..h-1 and beta rows h+1..k share
// the k + 1 rows of alpha_scratch, and a bit's partly reduced extrinsic sums
// go into the row they were formed from, which nothing reads again.
//
// Normalization is off the critical path: a step multiplies its result by
// the reciprocal of its input's sum, computed beside the step. The step is
// linear, so this is the step of the normalized input, and the metrics in
// the registers sum to [e^-80, 2]; the same reciprocal normalizes what is
// stored and what meets the stored rows.
auto turbo_lte_siso_avx2_logmap(
    const float* sys,
    const float* apriori,
    const float* par,
    const float* tail6,
    std::size_t k,
    float ext_scale,
    float* alpha_scratch,
    float* ext_out,
    float* app_out) noexcept -> void
{
  const __m256i pre0_perm = _mm256_setr_epi32(0, 3, 4, 7, 1, 2, 5, 6);
  const __m256i pre1_perm = _mm256_setr_epi32(1, 2, 5, 6, 0, 3, 4, 7);
  const __m256i nxt0_perm = _mm256_setr_epi32(0, 4, 5, 1, 2, 6, 7, 3);
  const __m256i nxt1_perm = _mm256_setr_epi32(4, 0, 1, 5, 6, 2, 3, 7);
  const __m256 sign = _mm256_set1_ps(-0.0f);
  const __m256 one = _mm256_set1_ps(1.0f);
  // Sign bits on the lanes whose branch g has parity - (TURBO_FWD_PAR, TURBO_BWD_PAR).
  const __m256 fwd_par_sign = _mm256_setr_ps(0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f, 0.0f);
  const __m256 bwd_par_sign = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f, 0.0f, 0.0f);

  // The signed factors of eight steps, (hs, hp) as turbo_lin_signed_avx2
  // gives them; one block for each recursion.
  struct block_t
  {
    alignas(32) float s[8];
    alignas(32) float p[8];
    std::size_t base;
  };
  const auto fill = [&](block_t& b, std::size_t i) noexcept
  {
    b.base = i & ~std::size_t{7};
    __m256 hs;
    __m256 hp;
    if (b.base + 8 <= k)
    {
      hs = _mm256_add_ps(_mm256_loadu_ps(sys + b.base), _mm256_loadu_ps(apriori + b.base));
      hp = _mm256_loadu_ps(par + b.base);
    }
    else
    {
      alignas(32) float ts[8] = {};
      alignas(32) float tp[8] = {};
      for (std::size_t j = b.base; j < k; ++j)
      {
        ts[j - b.base] = sys[j] + apriori[j];
        tp[j - b.base] = par[j];
      }
      hs = _mm256_load_ps(ts);
      hp = _mm256_load_ps(tp);
    }
    const __m256 half = _mm256_set1_ps(0.5f);
    _mm256_store_ps(b.s, turbo_lin_signed_avx2(_mm256_mul_ps(hs, half), -87.0f));
    _mm256_store_ps(b.p, turbo_lin_signed_avx2(_mm256_mul_ps(hp, half), -80.0f));
  };
  const auto at = [&](block_t& b, std::size_t i, __m256& bs, __m256& bp) noexcept
  {
    if (i < b.base || i >= b.base + 8)
    {
      fill(b, i);
    }
    bs = _mm256_broadcast_ss(b.s + (i - b.base));
    bp = _mm256_broadcast_ss(b.p + (i - b.base));
  };

  // Parity factors of the input-0 (pf) and input-1 (qf) branches under a
  // parity pattern: 1 where the parity agrees with hp, e^(-2|hp|) where not.
  const auto parity = [&](__m256 bp, __m256 par_sign, __m256& pf, __m256& qf) noexcept
  {
    const __m256 ep = _mm256_andnot_ps(sign, bp);
    const __m256 x = _mm256_xor_ps(bp, par_sign); // sign: disagrees
    pf = _mm256_blendv_ps(one, ep, x);
    qf = _mm256_blendv_ps(ep, one, x);
  };
  // Branch weights: systematic factor times parity factor.
  const auto weights = [&](__m256 bs, __m256 pf, __m256 qf, __m256& w0, __m256& w1) noexcept
  {
    const __m256 es = _mm256_andnot_ps(sign, bs);
    w0 = _mm256_mul_ps(_mm256_blendv_ps(one, es, bs), pf);
    w1 = _mm256_mul_ps(_mm256_blendv_ps(es, one, bs), qf);
  };
  const auto inv_sum = [](__m256 v) noexcept -> __m256
  {
    __m256 t = _mm256_add_ps(v, _mm256_permute2f128_ps(v, v, 0x01));
    t = _mm256_add_ps(t, _mm256_permute_ps(t, 0x4E));
    t = _mm256_add_ps(t, _mm256_permute_ps(t, 0xB1));
    return _mm256_rcp_ps(t);
  };
  // Metrics as stored and met: normalized, so the products of the sums keep
  // the range of turbo_lte_siso_batch_linear's. The same reciprocal as the
  // step's, off its critical path.
  const auto normalized = [&](__m256 m) noexcept -> __m256 { return _mm256_mul_ps(m, inv_sum(m)); };
  const auto step = [&](__m256 m, __m256i perm0, __m256i perm1, __m256 w0, __m256 w1) noexcept -> __m256
  {
    const __m256 c = inv_sum(m);
    const __m256 n = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(m, perm1), w1,
                                     _mm256_mul_ps(_mm256_permutevar8x32_ps(m, perm0), w0));
    return _mm256_mul_ps(n, c);
  };
  // The terms of S0 and S1 of one bit, from its alpha and the beta after it,
  // pairwise added and stored as a row: S0 is the sum of lanes 0, 1, 4, 5
  // and S1 of lanes 2, 3, 6, 7. The final pass completes eight rows at once.
  const auto sums = [&](__m256 a, __m256 b, __m256 pf, __m256 qf, float* out) noexcept
  {
    const __m256 t0 = _mm256_mul_ps(_mm256_mul_ps(a, _mm256_permutevar8x32_ps(b, nxt0_perm)), pf);
    const __m256 t1 = _mm256_mul_ps(_mm256_mul_ps(a, _mm256_permutevar8x32_ps(b, nxt1_perm)), qf);
    _mm256_storeu_ps(out, _mm256_hadd_ps(t0, t1));
  };
  const auto fwd = [&](__m256 m, __m256 bs, __m256 bp) noexcept -> __m256
  {
    __m256 pf, qf, w0, w1;
    parity(bp, fwd_par_sign, pf, qf);
    weights(bs, pf, qf, w0, w1);
    return step(m, pre0_perm, pre1_perm, w0, w1);
  };
  const auto bwd = [&](__m256 m, __m256 bs, __m256 pf, __m256 qf) noexcept -> __m256
  {
    __m256 w0, w1;
    weights(bs, pf, qf, w0, w1);
    return step(m, nxt0_perm, nxt1_perm, w0, w1);
  };

  const __m256 initial = _mm256_setr_ps(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
  __m256 alpha = initial;
  __m256 beta = initial;
  {
    alignas(32) float ts[8] = {};
    alignas(32) float tp[8] = {};
    for (std::size_t t = 0; t < 3; ++t)
    {
      ts[t] = 0.5f * tail6[2 * t];
      tp[t] = 0.5f * tail6[2 * t + 1];
    }
    _mm256_store_ps(ts, turbo_lin_signed_avx2(_mm256_load_ps(ts), -87.0f));
    _mm256_store_ps(tp, turbo_lin_signed_avx2(_mm256_load_ps(tp), -80.0f));
    for (std::size_t t = 3; t-- > 0;)
    {
      __m256 pf, qf;
      parity(_mm256_broadcast_ss(tp + t), bwd_par_sign, pf, qf);
      beta = bwd(beta, _mm256_broadcast_ss(ts + t), pf, qf);
    }
  }

  block_t fb{};
  block_t bb{};
  fb.base = k + 8;
  bb.base = k + 8;
  const std::size_t h = k / 2;

  // Alpha over [0, h), beta over [h, k): metrics stored.
  for (std::size_t j = 0; j < k - h; ++j)
  {
    __m256 bs, bp;
    if (j < h)
    {
      _mm256_storeu_ps(alpha_scratch + j * 8, normalized(alpha));
      at(fb, j, bs, bp);
      alpha = fwd(alpha, bs, bp);
    }
    const std::size_t i = k - 1 - j;
    _mm256_storeu_ps(alpha_scratch + (i + 1) * 8, normalized(beta));
    at(bb, i, bs, bp);
    __m256 pf, qf;
    parity(bp, bwd_par_sign, pf, qf);
    beta = bwd(beta, bs, pf, qf);
  }

  // Alpha over [h, k), beta over [0, h): the extrinsic sums.
  for (std::size_t j = 0; j < k - h; ++j)
  {
    __m256 bs, bp, pf, qf;
    {
      const std::size_t i = h + j;
      float* row = alpha_scratch + (i + 1) * 8;
      at(fb, i, bs, bp);
      parity(bp, bwd_par_sign, pf, qf);
      sums(normalized(alpha), _mm256_loadu_ps(row), pf, qf, row);
      alpha = fwd(alpha, bs, bp);
    }
    if (j < h)
    {
      const std::size_t i = h - 1 - j;
      float* row = alpha_scratch + i * 8;
      at(bb, i, bs, bp);
      parity(bp, bwd_par_sign, pf, qf);
      sums(_mm256_loadu_ps(row), normalized(beta), pf, qf, row);
      beta = bwd(beta, bs, pf, qf);
    }
  }

  // L_e = ln(S0 / S1), each sum floored at FLT_MIN (both underflowed: 0) and
  // the ratio kept inside the normal floats; app = L_e + l_in.
  const __m256 tiny = _mm256_set1_ps(std::numeric_limits<float>::min());
  const __m256 huge = _mm256_set1_ps(std::numeric_limits<float>::max());
  const __m256 cap = _mm256_set1_ps(24.0f);
  const __m256 v_scale = _mm256_set1_ps(ext_scale);
  for (std::size_t j0 = 0; j0 < k; j0 += 8)
  {
    const std::size_t n = std::min<std::size_t>(8, k - j0);
    // Bit i's row is i below h and i + 1 from h on; past k, the last bit's.
    const auto row = [&](std::size_t j) noexcept -> __m256
    {
      const std::size_t i = j0 + std::min(j, n - 1);
      return _mm256_loadu_ps(alpha_scratch + (i + (i >= h ? 1 : 0)) * 8);
    };
    // hadd of two rows: (S0, S1) halves of both, low lanes then high.
    const __m256 x01 = _mm256_hadd_ps(row(0), row(1));
    const __m256 x23 = _mm256_hadd_ps(row(2), row(3));
    const __m256 x45 = _mm256_hadd_ps(row(4), row(5));
    const __m256 x67 = _mm256_hadd_ps(row(6), row(7));
    const __m256 p0 = _mm256_shuffle_ps(x01, x23, 0x88); // S0 halves of bits 0-3
    const __m256 p1 = _mm256_shuffle_ps(x01, x23, 0xDD); // S1 halves
    const __m256 q0 = _mm256_shuffle_ps(x45, x67, 0x88);
    const __m256 q1 = _mm256_shuffle_ps(x45, x67, 0xDD);
    const __m256 s0 = _mm256_add_ps(_mm256_permute2f128_ps(p0, q0, 0x20), _mm256_permute2f128_ps(p0, q0, 0x31));
    const __m256 s1 = _mm256_add_ps(_mm256_permute2f128_ps(p1, q1, 0x20), _mm256_permute2f128_ps(p1, q1, 0x31));

    const __m256 r = _mm256_div_ps(_mm256_max_ps(s0, tiny), _mm256_max_ps(s1, tiny));
    const __m256 le = turbo_log_pos_avx2(_mm256_min_ps(_mm256_max_ps(r, tiny), huge));
    const __m256 ext = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(le, v_scale), _mm256_sub_ps(_mm256_setzero_ps(), cap)), cap);
    if (n == 8)
    {
      const __m256 l_in = _mm256_add_ps(_mm256_loadu_ps(sys + j0), _mm256_loadu_ps(apriori + j0));
      _mm256_storeu_ps(app_out + j0, _mm256_add_ps(le, l_in));
      _mm256_storeu_ps(ext_out + j0, ext);
    }
    else
    {
      alignas(32) float tl[8];
      alignas(32) float te[8];
      _mm256_store_ps(tl, le);
      _mm256_store_ps(te, ext);
      for (std::size_t j = 0; j < n; ++j)
      {
        app_out[j0 + j] = tl[j] + (sys[j0 + j] + apriori[j0 + j]);
        ext_out[j0 + j] = te[j];
      }
    }
  }
}

#endif // __AVX2__ && __FMA__

} // namespace

} // namespace sig::simd::detail
