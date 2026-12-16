// SPDX-License-Identifier: MIT
#include "sig/fft/fft_dit.hpp"
#include "simd/fft_colpass_simd.hpp"
#include "simd/polar_kernels.hpp"
#include "simd/target_table.hpp"
#include "simd/fft_stockham_simd.hpp"
#include "simd/fft_direct_simd.hpp"
#include "simd/turbo_batch_kernels.hpp"
#include "simd/turbo_batch_i16_kernels.hpp"

#include <algorithm>
#include <cmath>

namespace sig::simd::detail
{

namespace
{

auto scalar_complex_mul_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  scalar::complex_mul_tail(a, b, out, 0, n);
}

auto scalar_complex_conj_mul_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  scalar::complex_conj_mul_tail(a, b, out, 0, n);
}

auto scalar_complex_mag_sq_cf32(
    const std::complex<float>* in,
    float* out,
    std::size_t n) noexcept -> void
{
  for (std::size_t k = 0; k < n; ++k)
  {
    const float r = in[k].real();
    const float i = in[k].imag();
    out[k] = r * r + i * i;
  }
}

auto scalar_complex_scale_cf32(
    const std::complex<float>* in,
    float gain,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  for (std::size_t k = 0; k < n; ++k)
  {
    out[k] = {in[k].real() * gain, in[k].imag() * gain};
  }
}

auto scalar_apply_window_cf32(
    const std::complex<float>* in,
    const float* win,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  for (std::size_t k = 0; k < n; ++k)
  {
    const float w = win[k];
    out[k] = {in[k].real() * w, in[k].imag() * w};
  }
}

auto scalar_apply_window_f32(
    const float* in,
    const float* win,
    float* out,
    std::size_t n) noexcept -> void
{
  for (std::size_t k = 0; k < n; ++k)
  {
    out[k] = in[k] * win[k];
  }
}

auto scalar_dot_f32(
    const float* a,
    const float* b,
    std::size_t n) noexcept -> float
{
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  std::size_t k = 0;
  for (; k + 4 <= n; k += 4)
  {
    acc0 += a[k + 0] * b[k + 0];
    acc1 += a[k + 1] * b[k + 1];
    acc2 += a[k + 2] * b[k + 2];
    acc3 += a[k + 3] * b[k + 3];
  }
  float acc = (acc0 + acc1) + (acc2 + acc3);
  for (; k < n; ++k)
  {
    acc += a[k] * b[k];
  }
  return acc;
}

auto scalar_dot_cf32_f32(
    const std::complex<float>* iq,
    const float* taps,
    std::size_t n) noexcept -> std::complex<float>
{
  float re = 0.0f;
  float im = 0.0f;
  for (std::size_t k = 0; k < n; ++k)
  {
    const float h = taps[k];
    re += iq[k].real() * h;
    im += iq[k].imag() * h;
  }
  return {re, im};
}

auto scalar_dot_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::size_t n) noexcept -> std::complex<float>
{
  float re = 0.0f;
  float im = 0.0f;
  for (std::size_t k = 0; k < n; ++k)
  {
    const float ar = a[k].real();
    const float ai = a[k].imag();
    const float br = b[k].real();
    const float bi = b[k].imag();
    re += ar * br - ai * bi;
    im += ar * bi + ai * br;
  }
  return {re, im};
}

auto scalar_dot_conj_cf32(
    const std::complex<float>* a,
    const std::complex<float>* b,
    std::size_t n) noexcept -> std::complex<float>
{
  float re = 0.0f;
  float im = 0.0f;
  for (std::size_t k = 0; k < n; ++k)
  {
    const float ar = a[k].real();
    const float ai = a[k].imag();
    const float br = b[k].real();
    const float bi = b[k].imag();
    re += ar * br + ai * bi;
    im += ai * br - ar * bi;
  }
  return {re, im};
}

auto scalar_energy_f32(const float* in, std::size_t n) noexcept -> float
{
  return scalar_dot_f32(in, in, n);
}

auto scalar_energy_cf32(const std::complex<float>* in, std::size_t n) noexcept -> float
{
  const auto* as_floats = reinterpret_cast<const float*>(in);
  return scalar_dot_f32(as_floats, as_floats, 2 * n);
}

auto scalar_deinterleave_cf32(
    const std::complex<float>* in,
    float* out_i,
    float* out_q,
    std::size_t n) noexcept -> void
{
  for (std::size_t k = 0; k < n; ++k)
  {
    out_i[k] = in[k].real();
    out_q[k] = in[k].imag();
  }
}

auto scalar_interleave_cf32(
    const float* in_i,
    const float* in_q,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  for (std::size_t k = 0; k < n; ++k)
  {
    out[k] = {in_i[k], in_q[k]};
  }
}

auto scalar_ci16_to_cf32(
    const iq16_t* in,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  for (std::size_t k = 0; k < n; ++k)
  {
    out[k] = in[k].to_cf32();
  }
}

auto scalar_cf32_to_ci16(
    const std::complex<float>* in,
    iq16_t* out,
    std::size_t n) noexcept -> void
{
  for (std::size_t k = 0; k < n; ++k)
  {
    const float sr = std::clamp(in[k].real() * 32768.0f, -32768.0f, 32767.0f);
    const float si = std::clamp(in[k].imag() * 32768.0f, -32768.0f, 32767.0f);
    out[k] = {static_cast<int16_t>(std::lrintf(sr)), static_cast<int16_t>(std::lrintf(si))};
  }
}

auto scalar_cu8_to_cf32(
    const iqu8_t* in,
    std::complex<float>* out,
    std::size_t n) noexcept -> void
{
  for (std::size_t k = 0; k < n; ++k)
  {
    out[k] = in[k].to_cf32();
  }
}

auto scalar_quantize_llr8_f32(
    const float* in,
    float scale,
    llr8_t* out,
    std::size_t n) noexcept -> void
{
  for (std::size_t k = 0; k < n; ++k)
  {
    const float s = std::clamp(in[k] * scale, -127.0f, 127.0f);
    out[k] = llr8_t{static_cast<int32_t>(std::lrintf(s))};
  }
}

auto scalar_llr8_sat_add(
    const llr8_t* a,
    const llr8_t* b,
    llr8_t* out,
    std::size_t n) noexcept -> void
{
  for (std::size_t k = 0; k < n; ++k)
  {
    out[k] = llr8_t::sat_add(a[k], b[k]);
  }
}

auto scalar_nco_mix_cf32(
    const std::complex<float>* in_nullable,
    std::complex<float>* out,
    std::size_t n,
    uint64_t& phase_inout,
    uint64_t phase_inc,
    float sign) noexcept -> void
{
  scalar::nco_mix_tail(in_nullable, out, 0, n, phase_inout, phase_inc, sign);
}

// The short-transform kernels on two floats per complex value. A type of this
// file's own, so its kernels cannot merge at link time with any other
// translation unit's, compiled with other instruction sets.
struct scalar_small_ops : sig::detail::fft_small::scalar_ops<float>
{
};

// Decimation-in-time FFT: the portable kernels of sig/fft/fft_dit.hpp.
auto scalar_fft_dit_cf32(
    const std::complex<float>* in,
    std::complex<float>* out,
    const sig::detail::fft_dit::layout_t& layout,
    const uint32_t* first_dest,
    const float* tw,
    std::complex<float>* scratch,
    bool inverse) noexcept -> void
{
  sig::detail::fft_dit::execute<sig::detail::fft_dit::portable_kernels>(in, out, layout, first_dest, tw, inverse, scratch);
}

auto scalar_fft_stockham_stage_cf32(
    const std::complex<float>* src,
    std::complex<float>* dst,
    const std::complex<float>* twiddles,
    std::size_t radix,
    std::size_t sub_len,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  stockham_stage_portable(src, dst, twiddles, radix, sub_len, next_stride, inverse);
}

auto scalar_viterbi_forward_i16(
    const viterbi_trellis_t& trellis,
    const llr8_t* llrs,
    std::size_t steps,
    int16_t* metrics,
    int16_t* scratch,
    uint8_t* decisions,
    std::size_t row_bytes) noexcept -> int16_t*
{
  // No vector step: the scalar tail runs every butterfly.
  const auto none = [](auto&&...) noexcept -> std::size_t { return 0; };
  return scalar::viterbi_forward_target(trellis, llrs, steps, metrics, scratch, decisions, row_bytes, none, none);
}

auto scalar_crc32_ieee(uint32_t state, const uint8_t* data, std::size_t len) noexcept -> uint32_t
{
  return scalar::crc32_ref_scalar<0xEDB88320U>(state, data, len);
}

auto scalar_crc32c(uint32_t state, const uint8_t* data, std::size_t len) noexcept -> uint32_t
{
  return scalar::crc32_ref_scalar<0x82F63B78U>(state, data, len);
}

auto scalar_ldpc_qc_layer_f32(
    float* post_rot,
    float* c2v_base,
    std::size_t deg,
    std::size_t z,
    float norm_factor,
    float offset_beta) noexcept -> void
{
  scalar::ldpc_qc_layer_tail(post_rot, c2v_base, deg, z, 0, norm_factor, offset_beta);
}

auto scalar_turbo_lte_siso_f32(
    const float* sys,
    const float* apriori,
    const float* par,
    const float* tail6,
    std::size_t k,
    float ext_scale,
    bool exact_log_map,
    float* alpha_scratch,
    float* ext_out,
    float* app_out) noexcept -> void
{
  scalar::turbo_lte_siso_scalar(sys, apriori, par, tail6, k, ext_scale, exact_log_map, alpha_scratch, ext_out, app_out);
}


auto scalar_polar_f_minsum_f32(
    const float* parent,
    float* child,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_f_minsum_generic(parent, child, half, count);
}

auto scalar_polar_g_step_f32(
    const float* parent,
    const uint8_t* left_psum,
    float* child,
    uint8_t* parent_psum,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_g_step_generic(parent, left_psum, child, parent_psum, half, count);
}

auto scalar_polar_node_metrics_f32(
    const float* llr,
    std::size_t len,
    float* p0_out,
    float* p1_out) noexcept -> void
{
  polar_node_metrics_generic(llr, len, p0_out, p1_out);
}

auto scalar_polar_hard_decide_f32(
    const float* llr,
    uint8_t* psum,
    float* mag,
    std::size_t len) noexcept -> uint32_t
{
  return polar_hard_decide_generic(llr, psum, mag, len);
}

auto scalar_polar_psum_combine_u8(
    const uint8_t* child,
    uint8_t* parent,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  polar_psum_combine_generic(child, parent, half, count);
}

auto scalar_polar_transform_u8(uint8_t* bits, std::size_t n) noexcept -> void
{
  polar_transform_bytes_generic(bits, n);
}


auto scalar_fft_stockham_l1_cf32(
    const std::complex<float>* src,
    std::complex<float>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  stockham_stage_portable<float>(src, dst, nullptr, radix, 1, next_stride, inverse);
}

// Double precision.
auto scalar_fft_dit_cf64(
    const std::complex<double>* in,
    std::complex<double>* out,
    const sig::detail::fft_dit::layout_t& layout,
    const uint32_t* first_dest,
    const double* tw,
    std::complex<double>* scratch,
    bool inverse) noexcept -> void
{
  sig::detail::fft_dit::execute<sig::detail::fft_dit::portable_kernels>(in, out, layout, first_dest, tw, inverse, scratch);
}

auto scalar_fft_stockham_stage_cf64(
    const std::complex<double>* src,
    std::complex<double>* dst,
    const std::complex<double>* twiddles,
    std::size_t radix,
    std::size_t sub_len,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  stockham_stage_portable<double>(src, dst, twiddles, radix, sub_len, next_stride, inverse);
}

auto scalar_fft_stockham_l1_cf64(
    const std::complex<double>* src,
    std::complex<double>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  stockham_stage_portable<double>(src, dst, nullptr, radix, 1, next_stride, inverse);
}

// Its own type, so these kernels are this target's copies.
struct scalar_f64_small_ops : sig::detail::fft_small::f64_ops
{
};

// The roots exp(-2 pi i e / P), e < P, for the codelet lengths without a short
// scalar kernel.
template <std::size_t P, std::size_t... E>
constexpr auto twopass_roots(std::index_sequence<E...>) noexcept -> std::array<std::array<double, 2>, P>
{
  return {{{sig::detail::fft_small::ROOT<P, E>.cos, -sig::detail::fft_small::ROOT<P, E>.sin}...}};
}
constexpr auto ROOTS_19 = twopass_roots<19>(std::make_index_sequence<19>{});
constexpr auto ROOTS_23 = twopass_roots<23>(std::make_index_sequence<23>{});

// The 32- and 64-point transforms of the fixed splits, as the short kernels
// are built: the inverse by swapping real and imaginary parts on the way in
// and out.
template <std::size_t N, class Ops>
auto twopass_long(const std::complex<typename Ops::T>* x, std::complex<typename Ops::T>* y, bool inverse) noexcept
    -> void
{
  using cl = sig::detail::fft_small::codelet<Ops>;
  using cpx = std::complex<typename Ops::T>;
  std::array<cpx, N> in;
  for (std::size_t i = 0; i < N; ++i)
  {
    in[i] = inverse ? cpx{x[i].imag(), x[i].real()} : x[i];
  }
  typename Ops::c v[N];
  cl::template run<N, 1>(in.data(), v);
  for (std::size_t i = 0; i < N; ++i)
  {
    Ops::store(y + i, v[i]);
    if (inverse)
    {
      y[i] = {y[i].imag(), y[i].real()};
    }
  }
}

// The m-point DFT of x into y: the short scalar kernel; for 32 and 64, the
// codelets above; for 19 and 23, the sum from the table of roots.
template <typename T, class Ops>
auto twopass_dft(std::size_t m, const std::complex<T>* x, std::complex<T>* y, bool inverse) noexcept -> void
{
  if (m == 32 || m == 64)
  {
    (m == 32 ? twopass_long<32, Ops> : twopass_long<64, Ops>)(x, y, inverse);
    return;
  }
  if (const auto kernel = sig::detail::fft_small::KERNELS<Ops>[m]; kernel != nullptr)
  {
    kernel(x, y, inverse);
    return;
  }
  const std::array<double, 2>* roots = m == 19 ? ROOTS_19.data() : ROOTS_23.data();
  for (std::size_t k = 0; k < m; ++k)
  {
    T re = 0;
    T im = 0;
    for (std::size_t j = 0; j < m; ++j)
    {
      const auto& w = roots[(j * k) % m];
      const T wr = static_cast<T>(w[0]);
      const T wi = inverse ? -static_cast<T>(w[1]) : static_cast<T>(w[1]);
      re += x[j].real() * wr - x[j].imag() * wi;
      im += x[j].imag() * wr + x[j].real() * wi;
    }
    y[k] = {re, im};
  }
}

// Two-pass transforms here run the passes of fft_twopass_simd.hpp one column
// at a time through this target's short kernels, so they add almost no code:
// unrolled as on the vector targets, they took 440 KB.
template <typename T, class Ops>
auto scalar_fft_twopass(
    const std::complex<T>* in,
    std::complex<T>* out,
    std::size_t n1,
    std::size_t n2,
    const T* tw,
    std::complex<T>* tmp,
    bool inverse) noexcept -> void
{
  bool fixed = false;
  for (const auto& f : TWOPASS_FIXED)
  {
    fixed = fixed || (f[0] == n1 && f[1] == n2);
  }
  if (!fixed && (n1 > TWOPASS_MAX_M || n2 > TWOPASS_MAX_M || !twopass_codelet(n1) || !twopass_codelet(n2)))
  {
    return;
  }
  const std::size_t n = n1 * n2;
  std::array<std::complex<T>, TWOPASS_FIXED_MAX_M> a;
  std::array<std::complex<T>, TWOPASS_FIXED_MAX_M> b;
  for (std::size_t col = 0; col < n2; ++col)
  {
    for (std::size_t j = 0; j < n1; ++j)
    {
      a[j] = in[col + n2 * j];
    }
    twopass_dft<T, Ops>(n1, a.data(), b.data(), inverse);
    std::complex<T>* row = tmp + col * n1;
    row[0] = b[0];
    for (std::size_t k1 = 1; k1 < n1; ++k1)
    {
      const std::size_t at = 2 * (k1 * n2 + col);
      const T wr = tw[at];
      const T wi = inverse ? -tw[2 * n + at] : tw[2 * n + at];
      row[k1] = {b[k1].real() * wr - b[k1].imag() * wi, b[k1].imag() * wr + b[k1].real() * wi};
    }
  }
  for (std::size_t k1 = 0; k1 < n1; ++k1)
  {
    for (std::size_t j = 0; j < n2; ++j)
    {
      a[j] = tmp[k1 + n1 * j];
    }
    twopass_dft<T, Ops>(n2, a.data(), b.data(), inverse);
    for (std::size_t k2 = 0; k2 < n2; ++k2)
    {
      out[k1 + n1 * k2] = b[k2];
    }
  }
}


auto scalar_polar_batch_hard_u8(const float* llr, uint8_t* psum, std::size_t count) noexcept -> void
{
  polar_batch_hard_generic(llr, psum, count);
}

auto scalar_polar_batch_llr_sum_f32(const float* llr, std::size_t len, std::size_t batch, float* sums) noexcept -> void
{
  polar_batch_llr_sum_generic(llr, len, batch, sums);
}

auto scalar_polar_batch_spc_u8(
    const float* llr,
    uint8_t* psum,
    std::size_t len,
    std::size_t batch,
    uint8_t* parity,
    uint32_t* argmin) noexcept -> void
{
  polar_batch_spc_generic(llr, psum, len, batch, parity, argmin);
}

auto scalar_polar_batch_transform_u8(uint8_t* bits, std::size_t n, std::size_t batch) noexcept -> void
{
  polar_batch_transform_generic(bits, n, batch);
}

auto scalar_polar_batch_interleave_f32(
    const float* src,
    std::size_t src_stride,
    float* dst,
    std::size_t n,
    std::size_t batch,
    std::size_t rows) noexcept -> void
{
  polar_batch_interleave_generic(src, src_stride, dst, 0, n, batch, rows);
}

// Composed from this target's own dot and energy, which are hand-written
// intrinsics: two sweeps of a window that fits in L1 cost far less than the
// second dispatch they replace. A single fused sweep written generically
// measured 4.3 ns per tap against these two at 0.2, because the real-imaginary
// swap a complex dot needs is a shuffle the vectorizer will not produce from an
// index expression -- which is what cmul_scalar exists to spell.
auto scalar_adaptive_fir_eval_cf32(
    const std::complex<float>* win,
    const std::complex<float>* weights,
    std::size_t n,
    std::complex<float>* y_out,
    float* energy_out) noexcept -> void
{
  *y_out = scalar_dot_cf32(win, weights, n);
  *energy_out = scalar_energy_cf32(win, n);
}

auto scalar_fir_block_cf32(
    const std::complex<float>* in,
    const float* taps_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t in_stride,
    std::size_t out_stride,
    std::complex<float>* out) noexcept -> void
{
  fir_block_cf32_generic(in, taps_dup, n_taps, count, in_stride, out_stride, out);
}

auto scalar_fir_block_gather_cf32(
    const std::complex<float>* const* windows,
    const float* bank_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t arm_stride,
    std::complex<float>* out) noexcept -> void
{
  fir_block_gather_cf32_generic(windows, bank_dup, n_taps, count, arm_stride, out);
}

auto scalar_fir_block_f32(
    const float* in,
    const float* taps,
    std::size_t n_taps,
    std::size_t count,
    std::size_t in_stride,
    std::size_t out_stride,
    float* out) noexcept -> void
{
  fir_block_f32_generic(in, taps, n_taps, count, in_stride, out_stride, out);
}

auto scalar_xcorr_direct_f32(
    const float* x,
    std::size_t nx,
    const float* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    float* out) noexcept -> void
{
  xcorr_direct_real<xcorr_scalar_ops<float>, 4>(x, nx, y, ny, lo, count, out);
}

auto scalar_xcorr_direct_cf32(
    const std::complex<float>* x,
    std::size_t nx,
    const std::complex<float>* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    std::complex<float>* out) noexcept -> void
{
  xcorr_direct_complex<xcorr_scalar_ops<float>, 4>(x, nx, y, ny, lo, count, out);
}

auto scalar_xcorr_direct_f64(
    const double* x,
    std::size_t nx,
    const double* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    double* out) noexcept -> void
{
  xcorr_direct_real<xcorr_scalar_ops<double>, 4>(x, nx, y, ny, lo, count, out);
}

auto scalar_fs_transpose_cf32(
    const std::complex<float>* src,
    std::size_t src_stride,
    std::complex<float>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void
{
  fs_transpose_scalar(src, src_stride, dst, dst_stride, rows, cols);
}

auto scalar_fs_twiddle_cf32(
    const std::complex<float>* in,
    std::complex<float>* out,
    const std::complex<float>* hi,
    const std::complex<float>* lo,
    std::size_t n,
    std::size_t low,
    bool inverse) noexcept -> void
{
  fs_twiddle_scalar(in, out, hi, lo, n, low, inverse);
}

auto scalar_fs_transpose_cf64(
    const std::complex<double>* src,
    std::size_t src_stride,
    std::complex<double>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void
{
  fs_transpose_scalar(src, src_stride, dst, dst_stride, rows, cols);
}

auto scalar_fs_twiddle_cf64(
    const std::complex<double>* in,
    std::complex<double>* out,
    const std::complex<double>* hi,
    const std::complex<double>* lo,
    std::size_t n,
    std::size_t low,
    bool inverse) noexcept -> void
{
  fs_twiddle_scalar(in, out, hi, lo, n, low, inverse);
}

auto scalar_rfft_twist_cf32(
    const std::complex<float>* in,
    const std::complex<float>* tw,
    std::complex<float>* out,
    std::size_t m,
    std::size_t k_end,
    bool inverse) noexcept -> void
{
  inverse ? rfft_twist_scalar<true>(in, tw, out, m, k_end) : rfft_twist_scalar<false>(in, tw, out, m, k_end);
}

auto scalar_rfft_twist_cf64(
    const std::complex<double>* in,
    const std::complex<double>* tw,
    std::complex<double>* out,
    std::size_t m,
    std::size_t k_end,
    bool inverse) noexcept -> void
{
  inverse ? rfft_twist_scalar<true>(in, tw, out, m, k_end) : rfft_twist_scalar<false>(in, tw, out, m, k_end);
}

auto scalar_xcorr_direct_cf64(
    const std::complex<double>* x,
    std::size_t nx,
    const std::complex<double>* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    std::complex<double>* out) noexcept -> void
{
  xcorr_direct_complex<xcorr_scalar_ops<double>, 4>(x, nx, y, ny, lo, count, out);
}

auto scalar_resamp_arb_block_cf32(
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
  resamp_arb_block_generic(in, bank_rev, diff_rev, pos, arm, frac, count, taps, interpolated, out);
}

auto scalar_fm_discriminate_cf32(
    const std::complex<float>* in,
    std::complex<float> prev,
    float gain,
    float* out,
    std::size_t n) noexcept -> void
{
  fm_discriminate_generic(in, prev, gain, out, n);
}

auto scalar_fm_modulate_cf32(const float* in, float scale, uint32_t& phase_inout, std::complex<float>* out, std::size_t n) noexcept -> void
{
  fm_modulate_generic(in, scale, phase_inout, out, n);
}

auto scalar_resamp_arb_block_f32(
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
  resamp_arb_block_f32_generic(in, bank_rev, diff_rev, pos, arm, frac, count, taps, interpolated, out);
}

auto scalar_turbo_lte_siso_batch_i16(
    const int16_t* sys,
    const int16_t* apriori,
    const int16_t* par,
    const int16_t* tail6,
    std::size_t k,
    std::size_t batch,
    int16_t* alpha_scratch,
    int16_t* ext_out,
    int16_t* app_out,
    const sig::simd::turbo_window_bounds_t* bounds) noexcept -> void
{
  turbo_lte_siso_batch_i16_generic(sys, apriori, par, tail6, k, batch, alpha_scratch, ext_out, app_out, bounds);
}

auto scalar_turbo_lte_siso_batch_f32(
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
  turbo_lte_siso_batch_generic(sys, apriori, par, tail6, k, batch, ext_scale, exact_log_map, alpha_scratch, ext_out, app_out);
}

const target_table_t SCALAR_TABLE = {
    .arch = arch_e::scalar,
    .name = "scalar",
    .complex_mul_cf32 = scalar_complex_mul_cf32,
    .complex_conj_mul_cf32 = scalar_complex_conj_mul_cf32,
    .complex_mag_sq_cf32 = scalar_complex_mag_sq_cf32,
    .complex_scale_cf32 = scalar_complex_scale_cf32,
    .apply_window_cf32 = scalar_apply_window_cf32,
    .apply_window_f32 = scalar_apply_window_f32,
    .dot_f32 = scalar_dot_f32,
    .dot_cf32_f32 = scalar_dot_cf32_f32,
    .dot_cf32 = scalar_dot_cf32,
    .dot_conj_cf32 = scalar_dot_conj_cf32,
    .energy_f32 = scalar_energy_f32,
    .energy_cf32 = scalar_energy_cf32,
    .deinterleave_cf32 = scalar_deinterleave_cf32,
    .interleave_cf32 = scalar_interleave_cf32,
    .ci16_to_cf32 = scalar_ci16_to_cf32,
    .cf32_to_ci16 = scalar_cf32_to_ci16,
    .cu8_to_cf32 = scalar_cu8_to_cf32,
    .quantize_llr8_f32 = scalar_quantize_llr8_f32,
    .llr8_sat_add = scalar_llr8_sat_add,
    .nco_mix_cf32 = scalar_nco_mix_cf32,
    .fft_stockham_stage_cf32 = scalar_fft_stockham_stage_cf32,
    .viterbi_forward_i16 = scalar_viterbi_forward_i16,
    .crc32_ieee = scalar_crc32_ieee,
    .crc32c = scalar_crc32c,
    .ldpc_qc_layer_f32 = scalar_ldpc_qc_layer_f32,
    .turbo_lte_siso_f32 = scalar_turbo_lte_siso_f32,
    .polar_f_minsum_f32 = scalar_polar_f_minsum_f32,
    .polar_g_step_f32 = scalar_polar_g_step_f32,
    .polar_node_metrics_f32 = scalar_polar_node_metrics_f32,
    .polar_hard_decide_f32 = scalar_polar_hard_decide_f32,
    .polar_psum_combine_u8 = scalar_polar_psum_combine_u8,
    .polar_transform_u8 = scalar_polar_transform_u8,
    .fft_dit_cf32 = scalar_fft_dit_cf32,
    .fft_stockham_l1_cf32 = scalar_fft_stockham_l1_cf32,
    .fft_small_cf32 = &sig::detail::fft_small::KERNELS<scalar_small_ops>,
    .fft_dit_cf64 = scalar_fft_dit_cf64,
    .fft_stockham_stage_cf64 = scalar_fft_stockham_stage_cf64,
    .fft_stockham_l1_cf64 = scalar_fft_stockham_l1_cf64,
    .fft_small_cf64 = &sig::detail::fft_small::KERNELS<scalar_f64_small_ops>,
    .fft_twopass_cf32 = scalar_fft_twopass<float, scalar_small_ops>,
    .fft_twopass_cf64 = scalar_fft_twopass<double, scalar_f64_small_ops>,
    .fft_direct_cf32 = fft_direct_simd<scalar_direct_ops<float>>::run,
    .fft_direct_cf64 = fft_direct_simd<scalar_direct_ops<double>>::run,
    .polar_batch_hard_u8 = scalar_polar_batch_hard_u8,
    .polar_batch_llr_sum_f32 = scalar_polar_batch_llr_sum_f32,
    .polar_batch_spc_u8 = scalar_polar_batch_spc_u8,
    .polar_batch_transform_u8 = scalar_polar_batch_transform_u8,
    .polar_batch_interleave_f32 = scalar_polar_batch_interleave_f32,
    .turbo_lte_siso_batch_f32 = scalar_turbo_lte_siso_batch_f32,
    .turbo_lte_siso_batch_i16 = scalar_turbo_lte_siso_batch_i16,
    .adaptive_fir_eval_cf32 = scalar_adaptive_fir_eval_cf32,
    .fir_block_cf32 = scalar_fir_block_cf32,
    .fir_block_gather_cf32 = scalar_fir_block_gather_cf32,
    .fir_block_f32 = scalar_fir_block_f32,
    .xcorr_block_lags = {xcorr_block_lags<xcorr_scalar_ops<float>, 4, false>(), xcorr_block_lags<xcorr_scalar_ops<float>, 4, true>(),
                         xcorr_block_lags<xcorr_scalar_ops<double>, 4, false>(), xcorr_block_lags<xcorr_scalar_ops<double>, 4, true>()},
    .xcorr_direct_f32 = scalar_xcorr_direct_f32,
    .xcorr_direct_cf32 = scalar_xcorr_direct_cf32,
    .xcorr_direct_f64 = scalar_xcorr_direct_f64,
    .xcorr_direct_cf64 = scalar_xcorr_direct_cf64,
    .rfft_twist_cf32 = scalar_rfft_twist_cf32,
    .rfft_twist_cf64 = scalar_rfft_twist_cf64,
    .fs_transpose_cf32 = scalar_fs_transpose_cf32,
    .fs_transpose_cf64 = scalar_fs_transpose_cf64,
    .fs_twiddle_cf32 = scalar_fs_twiddle_cf32,
    .fs_twiddle_cf64 = scalar_fs_twiddle_cf64,
    .fft_colpass_cf32 = fft_colpass_scalar<float>,
    .fft_colpass_cf64 = fft_colpass_scalar<double>,
    .resamp_arb_block_cf32 = scalar_resamp_arb_block_cf32,
    .fm_discriminate_cf32 = scalar_fm_discriminate_cf32,
    .fm_modulate_cf32 = scalar_fm_modulate_cf32,
    .resamp_arb_block_f32 = scalar_resamp_arb_block_f32,
};

} // namespace

auto get_scalar_table() noexcept -> const target_table_t&
{
  return SCALAR_TABLE;
}

} // namespace sig::simd::detail
