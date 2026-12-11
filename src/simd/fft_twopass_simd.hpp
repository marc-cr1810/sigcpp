// SPDX-License-Identifier: MIT
#pragma once

// Two-pass transforms for mid lengths: N = N1 * N2, each pass a straight-line
// codelet of sig/fft/fft_small.hpp run lane by lane, K transforms per vector.
//
//   pass 1  for each column n2 < N2: the N1-point DFT of in[n2 + N2 n1] over
//           n1, times w_N^(n2 k1), into tmp[n2 N1 + k1]. K adjacent columns
//           run in the K lanes of one vector (their inputs are adjacent), and
//           a K x K transpose turns the lanes back into runs of k1 to store.
//   pass 2  for each row k1 < N1: the N2-point DFT of tmp[n2 N1 + k1] over
//           n2, into out[k1 + N1 k2]. K adjacent rows run in the lanes, so
//           every load and store is a whole vector.
//
// It is the structure FFTW picks for these lengths (a codelet pass and a
// twiddle pass), and it needs no permutation: input and output are in natural
// order. Against the decimation-in-time and Stockham paths it does one pass
// fewer than the first and holds a whole sub-transform in registers; on AVX2
// it measured 1.2-1.6x faster from 64 to 512 points, and 1.5-3x on lengths
// with factors 7, 11 and 13. Every array index inside a pass is a constant:
// with a loop index, GCC kept the codelet's values on the stack and the same
// passes ran 30-45% slower.
//
// When K does not divide N2 (or N1), the last block of columns (or rows)
// starts K before the end and recomputes up to K - 1 of them. That is safe
// because no pass runs in place: pass 1 reads `in` and writes `tmp`, pass 2
// reads `tmp` and writes `out`. So `in == out` is fine.
//
// An inverse transform runs the same codelets on operations that rotate by +i
// and multiply by conjugate twiddles.
//
// Twiddle table, values of T: for each k1 < N1 and n2 < N2, cos(theta) twice
// at 2 (k1 N2 + n2), then from 2 N the same layout for sin(theta), with theta
// = -2 pi k1 n2 / N. A vector load at a column takes K columns' values already
// spread over their (re, im) pairs.
//
// `Lanes` provides `template <bool Inv> struct ops` (the codelet operations,
// plus `cmul2(x, wr, wi)`, `transpose(in, out)` of K x K, and T, c) and K.

#include "sig/fft/fft_small.hpp"
#include "simd/target_table.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <utility>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

namespace sig::simd::detail
{

namespace
{

template <std::size_t... I, typename F>
SIG_ALWAYS_INLINE auto twopass_each(std::index_sequence<I...>, F&& f) noexcept -> void
{
  (f(std::integral_constant<std::size_t, I>{}), ...);
}

template <class Lanes>
struct fft_twopass_simd
{
  static constexpr std::size_t K = Lanes::K;
  using T = typename Lanes::template ops<false>::T;
  using c = typename Lanes::template ops<false>::c;
  using cpx = std::complex<T>;

  // Codelet lengths each pass has: those twopass_codelet() gives, up to
  // this.
  static constexpr std::size_t MAX_M = TWOPASS_MAX_M;

  using pass1_t = void (*)(const cpx* in, cpx* tmp, const T* tw, std::size_t n2) noexcept;
  using pass2_t = void (*)(const cpx* tmp, cpx* out, std::size_t n1) noexcept;

  template <std::size_t N1, bool Inv>
  static auto pass1(const cpx* in, cpx* tmp, const T* tw, std::size_t n2) noexcept -> void
  {
    using O = typename Lanes::template ops<Inv>;
    using cl = sig::detail::fft_small::codelet<O>;
    const std::size_t n = N1 * n2;
    for (std::size_t b = 0;; b += K)
    {
      const std::size_t col = (b + K > n2) ? n2 - K : b;
      c x[N1];
      cl::template run_s<N1>(in + col, n2, x);
      const T* wr = tw + 2 * col;
      const T* wi = tw + 2 * n + 2 * col;
      twopass_each(std::make_index_sequence<N1 - 1>{}, [&](auto i) {
        constexpr std::size_t k1 = i + 1;
        x[k1] = O::cmul2(x[k1], O::load_t(wr + 2 * k1 * n2), O::load_t(wi + 2 * k1 * n2));
      });
      twopass_each(std::make_index_sequence<(N1 + K - 1) / K>{}, [&](auto ti) {
        constexpr std::size_t k = (ti * K + K > N1) ? N1 - K : ti * K;
        c z[K];
        O::transpose(x + k, z);
        twopass_each(std::make_index_sequence<K>{}, [&](auto l) { O::store(tmp + (col + l) * N1 + k, z[l]); });
      });
      if (col + K >= n2)
      {
        break;
      }
    }
  }

  template <std::size_t N2, bool Inv>
  static auto pass2(const cpx* tmp, cpx* out, std::size_t n1) noexcept -> void
  {
    using O = typename Lanes::template ops<Inv>;
    using cl = sig::detail::fft_small::codelet<O>;
    for (std::size_t b = 0;; b += K)
    {
      const std::size_t k = (b + K > n1) ? n1 - K : b;
      c y[N2];
      cl::template run_s<N2>(tmp + k, n1, y);
      twopass_each(std::make_index_sequence<N2>{}, [&](auto k2) { O::store(out + k + n1 * k2, y[k2]); });
      if (k + K >= n1)
      {
        break;
      }
    }
  }

  // Both passes with N1 and N2 fixed: every stride a constant (see
  // TWOPASS_FIXED).
  template <std::size_t N1, std::size_t N2, bool Inv>
  static auto fixed(const cpx* in, cpx* out, const T* tw, cpx* tmp) noexcept -> void
  {
    using O = typename Lanes::template ops<Inv>;
    using cl = sig::detail::fft_small::codelet<O>;
    constexpr std::size_t n = N1 * N2;
    for (std::size_t b = 0;; b += K)
    {
      const std::size_t col = (b + K > N2) ? N2 - K : b;
      c x[N1];
      cl::template run<N1, N2>(in + col, x);
      const T* wr = tw + 2 * col;
      const T* wi = tw + 2 * n + 2 * col;
      twopass_each(std::make_index_sequence<N1 - 1>{}, [&](auto i) {
        constexpr std::size_t k1 = i + 1;
        x[k1] = O::cmul2(x[k1], O::load_t(wr + 2 * k1 * N2), O::load_t(wi + 2 * k1 * N2));
      });
      twopass_each(std::make_index_sequence<(N1 + K - 1) / K>{}, [&](auto ti) {
        constexpr std::size_t k = (ti * K + K > N1) ? N1 - K : ti * K;
        c z[K];
        O::transpose(x + k, z);
        twopass_each(std::make_index_sequence<K>{}, [&](auto l) { O::store(tmp + (col + l) * N1 + k, z[l]); });
      });
      if (col + K >= N2)
      {
        break;
      }
    }
    for (std::size_t b = 0;; b += K)
    {
      const std::size_t k = (b + K > N1) ? N1 - K : b;
      c y[N2];
      cl::template run<N2, N1>(tmp + k, y);
      twopass_each(std::make_index_sequence<N2>{}, [&](auto k2) { O::store(out + k + N1 * k2, y[k2]); });
      if (k + K >= N1)
      {
        break;
      }
    }
  }

  // The fixed split I, if it is n1 x n2.
  template <std::size_t I>
  SIG_ALWAYS_INLINE static auto try_fixed(
      const cpx* in, cpx* out, std::size_t n1, std::size_t n2, const T* tw, cpx* tmp, bool inverse) noexcept -> bool
  {
    constexpr std::size_t N1 = TWOPASS_FIXED[I][0];
    constexpr std::size_t N2 = TWOPASS_FIXED[I][1];
    if (n1 != N1 || n2 != N2)
    {
      return false;
    }
    if (inverse)
    {
      fixed<N1, N2, true>(in, out, tw, tmp);
    }
    else
    {
      fixed<N1, N2, false>(in, out, tw, tmp);
    }
    return true;
  }
  template <std::size_t... I>
  static auto run_fixed(
      const cpx* in,
      cpx* out,
      std::size_t n1,
      std::size_t n2,
      const T* tw,
      cpx* tmp,
      bool inverse,
      std::index_sequence<I...>) noexcept -> bool
  {
    return (try_fixed<I>(in, out, n1, n2, tw, tmp, inverse) || ...);
  }

  // The table slots: a codelet length, or none.
  static constexpr auto has(std::size_t m) noexcept -> bool
  {
    return twopass_codelet(m) && m >= K;
  }

  template <bool Inv, std::size_t... M>
  static constexpr auto make_pass1(std::index_sequence<M...>) noexcept -> std::array<pass1_t, MAX_M + 1>
  {
    return {(has(M) ? &pass1<has(M) ? M : 4, Inv> : nullptr)...};
  }
  template <bool Inv, std::size_t... M>
  static constexpr auto make_pass2(std::index_sequence<M...>) noexcept -> std::array<pass2_t, MAX_M + 1>
  {
    return {(has(M) ? &pass2<has(M) ? M : 4, Inv> : nullptr)...};
  }

  static constexpr std::array<pass1_t, MAX_M + 1> PASS1_FWD = make_pass1<false>(std::make_index_sequence<MAX_M + 1>{});
  static constexpr std::array<pass1_t, MAX_M + 1> PASS1_INV = make_pass1<true>(std::make_index_sequence<MAX_M + 1>{});
  static constexpr std::array<pass2_t, MAX_M + 1> PASS2_FWD = make_pass2<false>(std::make_index_sequence<MAX_M + 1>{});
  static constexpr std::array<pass2_t, MAX_M + 1> PASS2_INV = make_pass2<true>(std::make_index_sequence<MAX_M + 1>{});

  // Both lengths have codelets and fill a vector.
  [[nodiscard]] static constexpr auto supports(std::size_t n1, std::size_t n2) noexcept -> bool
  {
    return n1 <= MAX_M && n2 <= MAX_M && has(n1) && has(n2);
  }

  static auto run(const cpx* in, cpx* out, std::size_t n1, std::size_t n2, const T* tw, cpx* tmp, bool inverse) noexcept
      -> void
  {
    if (run_fixed(in, out, n1, n2, tw, tmp, inverse, std::make_index_sequence<TWOPASS_FIXED.size()>{}) ||
        !supports(n1, n2))
    {
      return;
    }
    if (inverse)
    {
      PASS1_INV[n1](in, tmp, tw, n2);
      PASS2_INV[n2](tmp, out, n1);
    }
    else
    {
      PASS1_FWD[n1](in, tmp, tw, n2);
      PASS2_FWD[n2](tmp, out, n1);
    }
  }
};

#if defined(__aarch64__) || defined(_M_ARM64)

template <bool Inv>
struct neon_lane_ops_f32
{
  using T = float;
  using c = float32x4_t;
  SIG_ALWAYS_INLINE static auto load(const std::complex<float>* p) noexcept -> c
  {
    return vld1q_f32(reinterpret_cast<const float*>(p));
  }
  SIG_ALWAYS_INLINE static auto load_t(const float* p) noexcept -> c
  {
    return vld1q_f32(p);
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<float>* p, c v) noexcept -> void
  {
    vst1q_f32(reinterpret_cast<float*>(p), v);
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return vaddq_f32(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return vsubq_f32(a, b);
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return vnegq_f32(a);
  }
  SIG_ALWAYS_INLINE static auto scale(c a, float s) noexcept -> c
  {
    return vmulq_n_f32(a, s);
  }
  SIG_ALWAYS_INLINE static auto mul_add(c a, float s, c acc) noexcept -> c
  {
    return vfmaq_n_f32(acc, a, s);
  }
  // Sign flip of the real (even) or imaginary (odd) lanes.
  SIG_ALWAYS_INLINE static auto flip_re(c x) noexcept -> c
  {
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(x), vreinterpretq_u32_u64(vdupq_n_u64(0x80000000ULL))));
  }
  SIG_ALWAYS_INLINE static auto flip_im(c x) noexcept -> c
  {
    return vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(x), vreinterpretq_u32_u64(vdupq_n_u64(0x8000000000000000ULL))));
  }
  // -i a forward, +i a inverse.
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    return Inv ? flip_re(vrev64q_f32(a)) : flip_im(vrev64q_f32(a));
  }
  // a (wr + i wi) forward, a (wr - i wi) inverse; wr, wi spread over the pairs.
  SIG_ALWAYS_INLINE static auto cmul2(c a, c wr, c wi) noexcept -> c
  {
    const c t = vmulq_f32(vrev64q_f32(a), wi);
    return vfmaq_f32(Inv ? flip_im(t) : flip_re(t), a, wr);
  }
  SIG_ALWAYS_INLINE static auto mul(c a, float wr, float wi) noexcept -> c
  {
    return cmul2(a, vdupq_n_f32(wr), vdupq_n_f32(wi));
  }
  SIG_ALWAYS_INLINE static auto transpose(const c* in, c* out) noexcept -> void
  {
    out[0] = vcombine_f32(vget_low_f32(in[0]), vget_low_f32(in[1]));
    out[1] = vcombine_f32(vget_high_f32(in[0]), vget_high_f32(in[1]));
  }
};
struct neon_lanes_f32
{
  template <bool Inv>
  using ops = neon_lane_ops_f32<Inv>;
  static constexpr std::size_t K = 2;
};

template <bool Inv>
struct neon_lane_ops_f64
{
  using T = double;
  using c = float64x2_t;
  SIG_ALWAYS_INLINE static auto load(const std::complex<double>* p) noexcept -> c
  {
    return vld1q_f64(reinterpret_cast<const double*>(p));
  }
  SIG_ALWAYS_INLINE static auto load_t(const double* p) noexcept -> c
  {
    return vld1q_f64(p);
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<double>* p, c v) noexcept -> void
  {
    vst1q_f64(reinterpret_cast<double*>(p), v);
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return vaddq_f64(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return vsubq_f64(a, b);
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return vnegq_f64(a);
  }
  SIG_ALWAYS_INLINE static auto scale(c a, double s) noexcept -> c
  {
    return vmulq_n_f64(a, s);
  }
  SIG_ALWAYS_INLINE static auto mul_add(c a, double s, c acc) noexcept -> c
  {
    return vfmaq_n_f64(acc, a, s);
  }
  SIG_ALWAYS_INLINE static auto flip_re(c x) noexcept -> c
  {
    return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(x), uint64x2_t{0x8000000000000000ULL, 0}));
  }
  SIG_ALWAYS_INLINE static auto flip_im(c x) noexcept -> c
  {
    return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(x), uint64x2_t{0, 0x8000000000000000ULL}));
  }
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    return Inv ? flip_re(vextq_f64(a, a, 1)) : flip_im(vextq_f64(a, a, 1));
  }
  SIG_ALWAYS_INLINE static auto cmul2(c a, c wr, c wi) noexcept -> c
  {
    const c t = vmulq_f64(vextq_f64(a, a, 1), wi);
    return vfmaq_f64(Inv ? flip_im(t) : flip_re(t), a, wr);
  }
  SIG_ALWAYS_INLINE static auto mul(c a, double wr, double wi) noexcept -> c
  {
    return cmul2(a, vdupq_n_f64(wr), vdupq_n_f64(wi));
  }
  SIG_ALWAYS_INLINE static auto transpose(const c* in, c* out) noexcept -> void
  {
    out[0] = in[0];
  }
};
struct neon_lanes_f64
{
  template <bool Inv>
  using ops = neon_lane_ops_f64<Inv>;
  static constexpr std::size_t K = 1;
};

#else

#if defined(__AVX2__)

template <bool Inv>
struct avx2_lane_ops_f32
{
  using T = float;
  using c = __m256;
  SIG_ALWAYS_INLINE static auto load(const std::complex<float>* p) noexcept -> c
  {
    return _mm256_loadu_ps(reinterpret_cast<const float*>(p));
  }
  SIG_ALWAYS_INLINE static auto load_t(const float* p) noexcept -> c
  {
    return _mm256_loadu_ps(p);
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<float>* p, c v) noexcept -> void
  {
    _mm256_storeu_ps(reinterpret_cast<float*>(p), v);
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return _mm256_add_ps(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return _mm256_sub_ps(a, b);
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return _mm256_xor_ps(a, _mm256_set1_ps(-0.0F));
  }
  SIG_ALWAYS_INLINE static auto scale(c a, float s) noexcept -> c
  {
    return _mm256_mul_ps(a, _mm256_set1_ps(s));
  }
  SIG_ALWAYS_INLINE static auto mul_add(c a, float s, c acc) noexcept -> c
  {
    return _mm256_fmadd_ps(a, _mm256_set1_ps(s), acc);
  }
  SIG_ALWAYS_INLINE static auto swap(c a) noexcept -> c
  {
    return _mm256_permute_ps(a, 0xB1);
  }
  // -i a forward, +i a inverse.
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    return _mm256_xor_ps(swap(a),
                         Inv ? _mm256_setr_ps(-0.0F, 0.0F, -0.0F, 0.0F, -0.0F, 0.0F, -0.0F, 0.0F)
                             : _mm256_setr_ps(0.0F, -0.0F, 0.0F, -0.0F, 0.0F, -0.0F, 0.0F, -0.0F));
  }  // a - rot(b) and a + rot(b): a swap and one add (addsub, or a fused
  // a * 1 -+ b, which rounds once like the add) for the swap, sign flip and
  // add of rot then an add.
  SIG_ALWAYS_INLINE static auto sub_rot(c a, c b) noexcept -> c
  {
    return Inv ? _mm256_fmsubadd_ps(a, _mm256_set1_ps(1.0F), swap(b)) : _mm256_addsub_ps(a, swap(b));
  }
  SIG_ALWAYS_INLINE static auto add_rot(c a, c b) noexcept -> c
  {
    return Inv ? _mm256_addsub_ps(a, swap(b)) : _mm256_fmsubadd_ps(a, _mm256_set1_ps(1.0F), swap(b));
  }

  // a (wr + i wi) forward, a (wr - i wi) inverse; wr, wi spread over the pairs.
  SIG_ALWAYS_INLINE static auto cmul2(c a, c wr, c wi) noexcept -> c
  {
    const c t = _mm256_mul_ps(swap(a), wi);
    return Inv ? _mm256_fmsubadd_ps(a, wr, t) : _mm256_fmaddsub_ps(a, wr, t);
  }
  SIG_ALWAYS_INLINE static auto mul(c a, float wr, float wi) noexcept -> c
  {
    return cmul2(a, _mm256_set1_ps(wr), _mm256_set1_ps(wi));
  }
  SIG_ALWAYS_INLINE static auto transpose(const c* in, c* out) noexcept -> void
  {
    const __m256d d0 = _mm256_castps_pd(in[0]);
    const __m256d d1 = _mm256_castps_pd(in[1]);
    const __m256d d2 = _mm256_castps_pd(in[2]);
    const __m256d d3 = _mm256_castps_pd(in[3]);
    const __m256d t0 = _mm256_unpacklo_pd(d0, d1);
    const __m256d t1 = _mm256_unpackhi_pd(d0, d1);
    const __m256d t2 = _mm256_unpacklo_pd(d2, d3);
    const __m256d t3 = _mm256_unpackhi_pd(d2, d3);
    out[0] = _mm256_castpd_ps(_mm256_permute2f128_pd(t0, t2, 0x20));
    out[1] = _mm256_castpd_ps(_mm256_permute2f128_pd(t1, t3, 0x20));
    out[2] = _mm256_castpd_ps(_mm256_permute2f128_pd(t0, t2, 0x31));
    out[3] = _mm256_castpd_ps(_mm256_permute2f128_pd(t1, t3, 0x31));
  }
};
struct avx2_lanes_f32
{
  template <bool Inv>
  using ops = avx2_lane_ops_f32<Inv>;
  static constexpr std::size_t K = 4;
};

template <bool Inv>
struct avx2_lane_ops_f64
{
  using T = double;
  using c = __m256d;
  SIG_ALWAYS_INLINE static auto load(const std::complex<double>* p) noexcept -> c
  {
    return _mm256_loadu_pd(reinterpret_cast<const double*>(p));
  }
  SIG_ALWAYS_INLINE static auto load_t(const double* p) noexcept -> c
  {
    return _mm256_loadu_pd(p);
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<double>* p, c v) noexcept -> void
  {
    _mm256_storeu_pd(reinterpret_cast<double*>(p), v);
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return _mm256_add_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return _mm256_sub_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return _mm256_xor_pd(a, _mm256_set1_pd(-0.0));
  }
  SIG_ALWAYS_INLINE static auto scale(c a, double s) noexcept -> c
  {
    return _mm256_mul_pd(a, _mm256_set1_pd(s));
  }
  SIG_ALWAYS_INLINE static auto mul_add(c a, double s, c acc) noexcept -> c
  {
    return _mm256_fmadd_pd(a, _mm256_set1_pd(s), acc);
  }
  SIG_ALWAYS_INLINE static auto swap(c a) noexcept -> c
  {
    return _mm256_permute_pd(a, 0x5);
  }
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    return _mm256_xor_pd(swap(a), Inv ? _mm256_setr_pd(-0.0, 0.0, -0.0, 0.0) : _mm256_setr_pd(0.0, -0.0, 0.0, -0.0));
  }  // a - rot(b) and a + rot(b), as for float.
  SIG_ALWAYS_INLINE static auto sub_rot(c a, c b) noexcept -> c
  {
    return Inv ? _mm256_fmsubadd_pd(a, _mm256_set1_pd(1.0), swap(b)) : _mm256_addsub_pd(a, swap(b));
  }
  SIG_ALWAYS_INLINE static auto add_rot(c a, c b) noexcept -> c
  {
    return Inv ? _mm256_addsub_pd(a, swap(b)) : _mm256_fmsubadd_pd(a, _mm256_set1_pd(1.0), swap(b));
  }

  SIG_ALWAYS_INLINE static auto cmul2(c a, c wr, c wi) noexcept -> c
  {
    const c t = _mm256_mul_pd(swap(a), wi);
    return Inv ? _mm256_fmsubadd_pd(a, wr, t) : _mm256_fmaddsub_pd(a, wr, t);
  }
  SIG_ALWAYS_INLINE static auto mul(c a, double wr, double wi) noexcept -> c
  {
    return cmul2(a, _mm256_set1_pd(wr), _mm256_set1_pd(wi));
  }
  SIG_ALWAYS_INLINE static auto transpose(const c* in, c* out) noexcept -> void
  {
    out[0] = _mm256_permute2f128_pd(in[0], in[1], 0x20);
    out[1] = _mm256_permute2f128_pd(in[0], in[1], 0x31);
  }
};
struct avx2_lanes_f64
{
  template <bool Inv>
  using ops = avx2_lane_ops_f64<Inv>;
  static constexpr std::size_t K = 2;
};

#endif // __AVX2__

#if defined(__SSE4_1__)

// SSE4.1 has no fused multiply-add: multiply, then addsub.
template <bool Inv>
struct sse_lane_ops_f32
{
  using T = float;
  using c = __m128;
  SIG_ALWAYS_INLINE static auto load(const std::complex<float>* p) noexcept -> c
  {
    return _mm_loadu_ps(reinterpret_cast<const float*>(p));
  }
  SIG_ALWAYS_INLINE static auto load_t(const float* p) noexcept -> c
  {
    return _mm_loadu_ps(p);
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<float>* p, c v) noexcept -> void
  {
    _mm_storeu_ps(reinterpret_cast<float*>(p), v);
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return _mm_add_ps(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return _mm_sub_ps(a, b);
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return _mm_xor_ps(a, _mm_set1_ps(-0.0F));
  }
  SIG_ALWAYS_INLINE static auto scale(c a, float s) noexcept -> c
  {
    return _mm_mul_ps(a, _mm_set1_ps(s));
  }
  SIG_ALWAYS_INLINE static auto mul_add(c a, float s, c acc) noexcept -> c
  {
    return _mm_add_ps(acc, _mm_mul_ps(a, _mm_set1_ps(s)));
  }
  SIG_ALWAYS_INLINE static auto swap(c a) noexcept -> c
  {
    return _mm_shuffle_ps(a, a, 0xB1);
  }
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    return _mm_xor_ps(swap(a), Inv ? _mm_setr_ps(-0.0F, 0.0F, -0.0F, 0.0F) : _mm_setr_ps(0.0F, -0.0F, 0.0F, -0.0F));
  }  // a - rot(b) forward and a + rot(b) inverse are a + i b: a swap and an
  // addsub.
  SIG_ALWAYS_INLINE static auto sub_rot(c a, c b) noexcept -> c
  {
    return Inv ? _mm_sub_ps(a, rot(b)) : _mm_addsub_ps(a, swap(b));
  }
  SIG_ALWAYS_INLINE static auto add_rot(c a, c b) noexcept -> c
  {
    return Inv ? _mm_addsub_ps(a, swap(b)) : _mm_add_ps(a, rot(b));
  }

  SIG_ALWAYS_INLINE static auto cmul2(c a, c wr, c wi) noexcept -> c
  {
    const c t = _mm_mul_ps(swap(a), wi);
    const c r = _mm_mul_ps(a, wr);
    return Inv ? _mm_addsub_ps(r, _mm_xor_ps(t, _mm_set1_ps(-0.0F))) : _mm_addsub_ps(r, t);
  }
  SIG_ALWAYS_INLINE static auto mul(c a, float wr, float wi) noexcept -> c
  {
    return cmul2(a, _mm_set1_ps(wr), _mm_set1_ps(wi));
  }
  SIG_ALWAYS_INLINE static auto transpose(const c* in, c* out) noexcept -> void
  {
    const __m128d d0 = _mm_castps_pd(in[0]);
    const __m128d d1 = _mm_castps_pd(in[1]);
    out[0] = _mm_castpd_ps(_mm_unpacklo_pd(d0, d1));
    out[1] = _mm_castpd_ps(_mm_unpackhi_pd(d0, d1));
  }
};
struct sse_lanes_f32
{
  template <bool Inv>
  using ops = sse_lane_ops_f32<Inv>;
  static constexpr std::size_t K = 2;
};

template <bool Inv>
struct sse_lane_ops_f64
{
  using T = double;
  using c = __m128d;
  SIG_ALWAYS_INLINE static auto load(const std::complex<double>* p) noexcept -> c
  {
    return _mm_loadu_pd(reinterpret_cast<const double*>(p));
  }
  SIG_ALWAYS_INLINE static auto load_t(const double* p) noexcept -> c
  {
    return _mm_loadu_pd(p);
  }
  SIG_ALWAYS_INLINE static auto store(std::complex<double>* p, c v) noexcept -> void
  {
    _mm_storeu_pd(reinterpret_cast<double*>(p), v);
  }
  SIG_ALWAYS_INLINE static auto add(c a, c b) noexcept -> c
  {
    return _mm_add_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto sub(c a, c b) noexcept -> c
  {
    return _mm_sub_pd(a, b);
  }
  SIG_ALWAYS_INLINE static auto neg(c a) noexcept -> c
  {
    return _mm_xor_pd(a, _mm_set1_pd(-0.0));
  }
  SIG_ALWAYS_INLINE static auto scale(c a, double s) noexcept -> c
  {
    return _mm_mul_pd(a, _mm_set1_pd(s));
  }
  SIG_ALWAYS_INLINE static auto mul_add(c a, double s, c acc) noexcept -> c
  {
    return _mm_add_pd(acc, _mm_mul_pd(a, _mm_set1_pd(s)));
  }
  SIG_ALWAYS_INLINE static auto swap(c a) noexcept -> c
  {
    return _mm_shuffle_pd(a, a, 1);
  }
  SIG_ALWAYS_INLINE static auto rot(c a) noexcept -> c
  {
    return _mm_xor_pd(swap(a), Inv ? _mm_setr_pd(-0.0, 0.0) : _mm_setr_pd(0.0, -0.0));
  }  // As for float.
  SIG_ALWAYS_INLINE static auto sub_rot(c a, c b) noexcept -> c
  {
    return Inv ? _mm_sub_pd(a, rot(b)) : _mm_addsub_pd(a, swap(b));
  }
  SIG_ALWAYS_INLINE static auto add_rot(c a, c b) noexcept -> c
  {
    return Inv ? _mm_addsub_pd(a, swap(b)) : _mm_add_pd(a, rot(b));
  }

  SIG_ALWAYS_INLINE static auto cmul2(c a, c wr, c wi) noexcept -> c
  {
    const c t = _mm_mul_pd(swap(a), wi);
    const c r = _mm_mul_pd(a, wr);
    return Inv ? _mm_addsub_pd(r, _mm_xor_pd(t, _mm_set1_pd(-0.0))) : _mm_addsub_pd(r, t);
  }
  SIG_ALWAYS_INLINE static auto mul(c a, double wr, double wi) noexcept -> c
  {
    return cmul2(a, _mm_set1_pd(wr), _mm_set1_pd(wi));
  }
  SIG_ALWAYS_INLINE static auto transpose(const c* in, c* out) noexcept -> void
  {
    out[0] = in[0];
  }
};
struct sse_lanes_f64
{
  template <bool Inv>
  using ops = sse_lane_ops_f64<Inv>;
  static constexpr std::size_t K = 1;
};

#endif // __SSE4_1__

#endif

} // namespace

} // namespace sig::simd::detail
