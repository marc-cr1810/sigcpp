// SPDX-License-Identifier: MIT
#include "sig/fft/fft_dit.hpp"
#include "simd/polar_kernels.hpp"
#include "simd/target_table.hpp"
#include "simd/fft_stockham_simd.hpp"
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

auto scalar_viterbi_acs_i16(
    const int16_t* prev,
    const int8_t* sym_lut16,
    const uint8_t* lo_u0,
    const uint8_t* hi_u0,
    const uint8_t* lo_u1,
    const uint8_t* hi_u1,
    int16_t* next,
    uint8_t* dec,
    std::size_t half) noexcept -> void
{
  scalar::viterbi_acs_tail(prev, sym_lut16, lo_u0, hi_u0, lo_u1, hi_u1, next, dec, 0, half);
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
  stockham_stage_portable(src, dst, nullptr, radix, 1, next_stride, inverse);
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
    .viterbi_acs_i16 = scalar_viterbi_acs_i16,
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
