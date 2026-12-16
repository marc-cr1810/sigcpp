// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <atomic>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>

#include "sig/core/types.hpp"
#include "sig/simd/dispatch.hpp"

namespace sig::detail::fft_dit
{
struct layout_t;
} // namespace sig::detail::fft_dit

namespace sig::simd
{

// Elementwise complex product: out[k] = a[k] * b[k]. In-place (out == a or b) is allowed.
auto complex_mul(
    std::span<const std::complex<float>> a,
    std::span<const std::complex<float>> b,
    std::span<std::complex<float>> out) noexcept -> void;

// Elementwise conjugate product: out[k] = a[k] * conj(b[k]).
auto complex_conj_mul(
    std::span<const std::complex<float>> a,
    std::span<const std::complex<float>> b,
    std::span<std::complex<float>> out) noexcept -> void;

// Elementwise squared magnitude: out[k] = re(in[k])^2 + im(in[k])^2.
auto complex_mag_sq(
    std::span<const std::complex<float>> in,
    std::span<float> out) noexcept -> void;

// Elementwise real scalar gain on complex IQ: out[k] = gain * in[k].
auto complex_scale(
    std::span<const std::complex<float>> in,
    float gain,
    std::span<std::complex<float>> out) noexcept -> void;

// Apply real window taper to complex or real samples.
auto apply_window(
    std::span<const std::complex<float>> in,
    std::span<const float> window,
    std::span<std::complex<float>> out) noexcept -> void;

auto apply_window(
    std::span<const float> in,
    std::span<const float> window,
    std::span<float> out) noexcept -> void;

// Dot products and signal energy reductions.
[[nodiscard]] auto dot_product(
    std::span<const float> a,
    std::span<const float> b) noexcept -> float;

[[nodiscard]] auto dot_product(
    std::span<const std::complex<float>> iq,
    std::span<const float> real_taps) noexcept -> std::complex<float>;

[[nodiscard]] auto dot_product(
    std::span<const std::complex<float>> a,
    std::span<const std::complex<float>> b) noexcept -> std::complex<float>;

// Hermitian inner product: sum_k a[k] * conj(b[k]).
[[nodiscard]] auto dot_conj_product(
    std::span<const std::complex<float>> a,
    std::span<const std::complex<float>> b) noexcept -> std::complex<float>;

[[nodiscard]] auto energy(std::span<const float> in) noexcept -> float;
[[nodiscard]] auto energy(std::span<const std::complex<float>> in) noexcept -> float;

// Interleaved AoS <-> Planar SoA IQ shuffles.
auto deinterleave_iq(
    std::span<const std::complex<float>> in,
    std::span<float> out_i,
    std::span<float> out_q) noexcept -> void;

auto interleave_iq(
    std::span<const float> in_i,
    std::span<const float> in_q,
    std::span<std::complex<float>> out) noexcept -> void;

// Hardware SDR wire-format conversions.
auto ci16_to_cf32(
    std::span<const iq16_t> in,
    std::span<std::complex<float>> out) noexcept -> void;

auto cf32_to_ci16(
    std::span<const std::complex<float>> in,
    std::span<iq16_t> out) noexcept -> void;

auto cu8_to_cf32(
    std::span<const iqu8_t> in,
    std::span<std::complex<float>> out) noexcept -> void;

// Soft-decision FEC LLR quantization and symmetric [-127, +127] saturating add.
auto quantize_llr8(
    std::span<const float> llr_in,
    float scale,
    std::span<llr8_t> llr_out) noexcept -> void;

auto llr8_sat_add(
    std::span<const llr8_t> a,
    std::span<const llr8_t> b,
    std::span<llr8_t> out) noexcept -> void;

// Drift-free 64-bit modular phase NCO tone generation (in == empty) or
// single-pass complex frequency mixing: out[k] = in[k] * exp(j * sign * phi[k]).
// `sign` must be +1.0f (mix up / +freq) or -1.0f (mix down / -freq).
auto nco_mix_or_generate(
    const std::complex<float>* in_nullable,
    std::complex<float>* out,
    std::size_t count,
    uint64_t& phase_inout,
    uint64_t phase_inc,
    float sign) noexcept -> void;

// The whole decimation-in-time transform (sig/fft/fft_dit.hpp), unnormalized,
// on the active target's vectors: fft_dit::execute with that target's kernels.
// `layout`, `first_dest` and `tw` are the tables fft_dit.hpp builds for it;
// `tw` must be aligned to SIMD_ALIGN_BYTES. `in == out` runs in place, which
// for a length that is not a power of two needs `scratch` of layout.n
// elements; otherwise `in` and `out` must not overlap and `scratch` is unused.
auto fft_dit(
    const std::complex<float>* in,
    std::complex<float>* out,
    const sig::detail::fft_dit::layout_t& layout,
    const uint32_t* first_dest,
    const float* tw,
    std::complex<float>* scratch,
    bool inverse) noexcept -> void;

// A whole transform of n points, unnormalized, by the active target's
// straight-line kernel for n (sig/fft/fft_small.hpp: fft_small::covers(n) on
// the vector targets, fft_small::covers_scalar(n) on the scalar one). `in ==
// out` runs in place; otherwise they must not overlap. Returns false, having
// done nothing, when the target has no kernel for n.
[[nodiscard]] auto fft_small(const std::complex<float>* in, std::complex<float>* out, std::size_t n, bool inverse) noexcept
    -> bool;

namespace detail
{
// See arch_epoch(). Constant-initialized, so it is valid before main.
extern std::atomic<std::uint32_t> g_arch_epoch;
} // namespace detail

// Changes each time select_arch() or reset_arch() sets the active target. A
// kernel pointer taken from the active target (fft_small_kernel) is still the
// active target's while this has not changed, so a caller can keep it and skip
// the dispatcher.
[[nodiscard]] inline auto arch_epoch() noexcept -> std::uint32_t
{
  return detail::g_arch_epoch.load(std::memory_order_relaxed);
}

// The active target's short-transform kernel for n points (as fft_small
// runs), or null where it has none. The second argument picks the precision.
[[nodiscard]] auto fft_small_kernel(std::size_t n, float) noexcept
    -> void (*)(const std::complex<float>* in, std::complex<float>* out, bool inverse) noexcept;
[[nodiscard]] auto fft_small_kernel(std::size_t n, double) noexcept
    -> void (*)(const std::complex<double>* in, std::complex<double>* out, bool inverse) noexcept;

// A whole transform of n1 * n2 points, unnormalized, in two passes of the
// active target's codelets (src/simd/fft_twopass_simd.hpp): `tw` is the table
// fft_twopass_twiddles fills and `tmp` holds n1 * n2 elements. `in == out` is
// allowed. Does nothing where fft_twopass_split gives no split.
auto fft_twopass(
    const std::complex<float>* in,
    std::complex<float>* out,
    std::size_t n1,
    std::size_t n2,
    const float* tw,
    std::complex<float>* tmp,
    bool inverse) noexcept -> void;
auto fft_twopass(
    const std::complex<double>* in,
    std::complex<double>* out,
    std::size_t n1,
    std::size_t n2,
    const double* tw,
    std::complex<double>* tmp,
    bool inverse) noexcept -> void;

// The DFT of n points, unnormalized, computed directly as a matrix-vector
// product (src/simd/fft_direct_simd.hpp), for 3 <= n <= 100: `c` and `s` are
// the tables fft_plan_t builds, rows of `hp` values. `in == out` is allowed.
auto fft_direct(
    const std::complex<float>* in,
    std::complex<float>* out,
    std::size_t n,
    const float* c,
    const float* s,
    std::size_t hp,
    bool inverse) noexcept -> void;
auto fft_direct(
    const std::complex<double>* in,
    std::complex<double>* out,
    std::size_t n,
    const double* c,
    const double* s,
    std::size_t hp,
    bool inverse) noexcept -> void;

// The split n1 * n2 the active target runs n points as in two passes, or
// {0, 0} where it has none (always, on the scalar target, where two passes
// lose). The second argument picks the precision.
[[nodiscard]] auto fft_twopass_split(std::size_t n, float) noexcept -> std::array<std::size_t, 2>;
[[nodiscard]] auto fft_twopass_split(std::size_t n, double) noexcept -> std::array<std::size_t, 2>;

// Whether the active target's direct DFT is worth taking at n points as far as
// the length and its parity go; the plan also asks for a prime factor above 13
// and no short kernel. The second argument picks the precision.
[[nodiscard]] auto fft_direct_pays(std::size_t n, float) noexcept -> bool;
[[nodiscard]] auto fft_direct_pays(std::size_t n, double) noexcept -> bool;

// Whether the active target runs n points faster in Stockham stages than by
// decimation in time, where both can. The second argument picks the precision.
[[nodiscard]] auto fft_prefers_stockham(std::size_t n, float) noexcept -> bool;
[[nodiscard]] auto fft_prefers_stockham(std::size_t n, double) noexcept -> bool;
// Whether a length the planner would run by DIT (`via_stockham` false) or
// Stockham passes over the whole array runs faster in four steps on the active
// target: rows and columns that fit in cache, one transpose each way. It pays
// once the array outgrows the cache the passes stream through.
[[nodiscard]] auto fft_prefers_fourstep(std::size_t n, bool via_stockham, float) noexcept -> bool;
[[nodiscard]] auto fft_prefers_fourstep(std::size_t n, bool via_stockham, double) noexcept -> bool;

// The same three, and fft_stockham_l1 below, in double precision.
auto fft_dit(
    const std::complex<double>* in,
    std::complex<double>* out,
    const sig::detail::fft_dit::layout_t& layout,
    const uint32_t* first_dest,
    const double* tw,
    std::complex<double>* scratch,
    bool inverse) noexcept -> void;
[[nodiscard]] auto fft_small(const std::complex<double>* in, std::complex<double>* out, std::size_t n, bool inverse) noexcept
    -> bool;
auto fft_stockham_stage(
    const std::complex<double>* src,
    std::complex<double>* dst,
    const std::complex<double>* twiddles,
    std::size_t radix,
    std::size_t sub_len,
    std::size_t next_stride,
    bool inverse) noexcept -> void;
auto fft_stockham_l1(
    const std::complex<double>* src,
    std::complex<double>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void;

// Vectorized out-of-place Stockham auto-sort butterfly pass for radix r in {2, 3, 4, 5}.
// `twiddles` holds `(r - 1)` planar blocks of length `sub_len` (leg `p` at `(p - 1) * sub_len`).
auto fft_stockham_stage(
    const std::complex<float>* src,
    std::complex<float>* dst,
    const std::complex<float>* twiddles,
    std::size_t radix,
    std::size_t sub_len,
    std::size_t next_stride,
    bool inverse) noexcept -> void;

// Stockham auto-sort stage with `sub_len == 1`, where every twiddle is unity.
// Vectorizes across the `next_stride` butterfly groups instead of along the
// (length-1) sub-transform, which the general stage kernel cannot do.
auto fft_stockham_l1(
    const std::complex<float>* src,
    std::complex<float>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void;

// Inter-frame batch polar kernels. The batch decoder interleaves `batch`
// independent codewords, element `j` of frame `b` at `j * batch + b`, so lane `b`
// of every vector operation belongs to codeword `b`. The tree butterflies reuse
// the single-frame kernels above with `half * batch`; these cover the node types
// whose result is per frame rather than per element.

// Hard decision over a whole interleaved node: psum[i] = signbit(llr[i]).
auto polar_batch_hard(
    const float* llr,
    uint8_t* psum,
    std::size_t count) noexcept -> void;

// Per-frame LLR sum over an interleaved node (Repetition node decision under SC).
auto polar_batch_llr_sum(
    const float* llr,
    std::size_t len,
    std::size_t batch,
    float* sums) noexcept -> void;

// Interleaved single-parity-check node: hard decisions, plus each frame's parity
// and the index of its least reliable position. `batch` must be at most 16.
auto polar_batch_spc(
    const float* llr,
    uint8_t* psum,
    std::size_t len,
    std::size_t batch,
    uint8_t* parity,
    uint32_t* argmin) noexcept -> void;

// Inter-frame batch BCJR for the LTE 8-state turbo constituent code. `sys`,
// `apriori`, `par`, `ext_out` and `app_out` hold `k * batch` floats with frame
// `b` of symbol `i` at `i * batch + b`; `tail6` holds `6 * batch` the same way.
// `alpha_scratch` needs `(k + 1) * 8 * batch` floats. `batch` must be at most 16.
//
// The single-frame kernel spends the eight lanes on trellis states, which fills
// the register but leaves the serial recursion latency-bound. Spending them on
// independent frames makes the eight state updates of a step independent of one
// another, and removes every cross-lane permute and horizontal reduction.
auto turbo_lte_siso_batch_f32(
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
    float* app_out) noexcept -> void;

// Fixed-point LLR format for `turbo_lte_siso_batch_i16`: an LLR of 1.0 is
// `TURBO_I16_SCALE`, and inputs are clipped to +-`TURBO_I16_LLR_CLIP` LLR units.
// The scale is set by overflow headroom rather than resolution -- see the range
// analysis in src/simd/turbo_batch_i16_kernels.hpp.
inline constexpr int TURBO_I16_SCALE = 32;
inline constexpr int TURBO_I16_LLR_CLIP = 24;

// The one batch width the fixed-point kernel is instantiated for.
inline constexpr std::size_t TURBO_BATCH_I16 = 16;

// Boundary state metrics for decoding one frame as sixteen windows in the
// sixteen lanes, rather than sixteen frames.
//
// The BCJR recursions are sequential along the trellis, so a single frame has
// no lanes to fill -- which is why single-frame decoding stays scalar-width
// while batch decoding is sixteen wide. Splitting the frame into sixteen
// windows gives sixteen independent recursions, at the cost of not knowing
// each window's boundary metrics: only window 0 begins in the known start
// state and only window 15 ends in the terminated state.
//
// `alpha_init` and `beta_init` supply those metrics per lane (8 states by 16
// lanes, state-major), and `beta_out` returns each window's left-edge beta so
// the caller can hand it to the window on its left next iteration. A null
// pointer selects the frames-in-lanes behaviour: start state 0, terminated
// end, tail steps from `tail6`. When `beta_init` is given the tail steps are
// skipped, because the lanes do not share a termination -- the caller runs the
// three tail steps once and puts the result in lane 15.
struct turbo_window_bounds_t
{
  const int16_t* alpha_init = nullptr;
  const int16_t* beta_init = nullptr;
  int16_t* beta_out = nullptr;
};

// Fixed-point batch SISO: sixteen frames per 256-bit register instead of eight,
// and half the alpha trace. Normalized max-log-MAP only -- there is no exact
// Log-MAP variant, since the Jacobian correction is what fixed point cannot
// carry cheaply. LLRs are quantized at `TURBO_I16_SCALE` (an LLR of 1.0 is 32)
// and clipped to +-24 LLR units; `batch` must be exactly 16.
auto turbo_lte_siso_batch_i16(
    const int16_t* sys,
    const int16_t* apriori,
    const int16_t* par,
    const int16_t* tail6,
    std::size_t k,
    std::size_t batch,
    int16_t* alpha_scratch,
    int16_t* ext_out,
    int16_t* app_out,
    const turbo_window_bounds_t* bounds = nullptr) noexcept -> void;

// Beta at the data/tail boundary of a terminated trellis, broadcast to all
// `batch` lanes: what lane 15 of a windowed decode's `beta_init` must hold.
// `batch` must be exactly 16.
auto turbo_lte_tail_beta_i16(const int16_t* tail6, std::size_t batch, int16_t* beta_out) noexcept -> void;

// An adaptive FIR's filter output and window energy in one dispatched call.
//
// An adaptive filter cannot be blocked the way the fixed filters were: output k
// comes from the weights that output k - 1 updated, so there is no block of
// outputs to hand down. What it can do is stop paying two dispatches for one
// symbol. Every adaptive step here needs the dot and the energy of the same
// window -- the energy is what normalizes the step -- and each target composes
// its own dot_product and energy to serve both from one call.
//
// The error rule stays in the caller: trained NLMS, decision-directed NLMS and
// CMA differ only in how they turn y into an error, and the decision-directed
// one gets its decision from a slicer the caller supplies.
auto adaptive_fir_eval_cf32(
    const std::complex<float>* win,
    const std::complex<float>* weights,
    std::size_t n,
    std::complex<float>* y_out,
    float* energy_out) noexcept -> void;

// Block FIR: `count` outputs, output j being the dot of the taps against the
// window at `in + j * stride`. One dispatched call per block rather than per
// output sample -- see src/simd/fir_kernels.hpp for why that distinction is
// worth a kernel. `in_stride` carries a decimation factor and `out_stride` an
// interpolator's interleave. Complex samples take
// the duplicated tap layout that `fill_fir_blocked_taps` produces.
auto fir_block_cf32(
    const std::complex<float>* in,
    const float* taps_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t in_stride,
    std::size_t out_stride,
    std::complex<float>* out) noexcept -> void;

auto fir_block_f32(
    const float* in,
    const float* taps,
    std::size_t n_taps,
    std::size_t count,
    std::size_t in_stride,
    std::size_t out_stride,
    float* out) noexcept -> void;

// The time model sig::xcorr_plan_t plans with, measured per target: the
// direct sums cost mac_ns per lane multiply-add the kernel runs (whole blocks
// of lags, see xcorr_direct_shape), edge_ns per product it sums one by one,
// lag_ns per lag and call_ns per call; a transform of nc complex points
// (nc = n / 2 for a real one) costs fft_ns * nc log2 nc + point_ns * nc +
// transform_ns, with fft_big_ns added to fft_ns past big_bytes of data.
struct xcorr_cost_t
{
  double mac_ns;
  double lag_ns;
  double call_ns;
  double fft_ns;
  double point_ns;
  double transform_ns;
  double edge_ns;     // per product summed one by one at the ends of a long y
  double fft_big_ns;  // added to fft_ns once a transform's data passes big_bytes
  double big_bytes;
};

// How the direct kernel lays out its work on the active target: lags per
// block, and the longest y whose end blocks it pads to stay vectorized.
struct xcorr_direct_shape_t
{
  std::size_t block_lags;
  std::size_t edge_pad;
};

// The column pass of a long FFT n1 x n2 whose n1 has a codelet
// (src/simd/fft_colpass_simd.hpp): out[k1 n2 + c] = w_N^(c k1) times the
// n1-point DFT of in[j1 n2 + c] over j1 (out's rows `ld` apart), conjugated
// when inverse. `hi` and
// `lo` give w_N^e = hi[e >> lo_bits] lo[e mod 2^lo_bits]; `wl` holds, for
// each k1, the (cos, cos) then (sin, sin) of w_N^(l k1) for l < 8. Does
// nothing unless n1 has a codelet and n2 is at least 8; `out` must not
// overlap `in`.
auto fft_colpass(
    const std::complex<float>* in,
    std::complex<float>* out,
    std::size_t n1,
    std::size_t n2,
    std::size_t ld,
    const std::complex<float>* hi,
    const std::complex<float>* lo,
    unsigned lo_bits,
    const std::complex<float>* wl,
    bool inverse) noexcept -> void;
auto fft_colpass(
    const std::complex<double>* in,
    std::complex<double>* out,
    std::size_t n1,
    std::size_t n2,
    std::size_t ld,
    const std::complex<double>* hi,
    const std::complex<double>* lo,
    unsigned lo_bits,
    const std::complex<double>* wl,
    bool inverse) noexcept -> void;
// The column length n1 the long-FFT column pass takes at length n on this
// target, or 0 where the planner should not take that route.
[[nodiscard]] auto fft_colpass_split(std::size_t n, float) noexcept -> std::size_t;
[[nodiscard]] auto fft_colpass_split(std::size_t n, double) noexcept -> std::size_t;

// Four-step FFT data movement (fft_plan_t; src/simd/fourstep_kernels.hpp):
// dst[c * dst_stride + r] = src[r * src_stride + c] for r < rows, c < cols;
// and out[a low + b] = in[a low + b] hi[a] lo[b] (conjugated when inverse)
// for n values, `out` may be `in`.
auto fs_transpose(
    const std::complex<float>* src,
    std::size_t src_stride,
    std::complex<float>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void;
auto fs_twiddle(
    const std::complex<float>* in,
    std::complex<float>* out,
    const std::complex<float>* hi,
    const std::complex<float>* lo,
    std::size_t n,
    std::size_t low,
    bool inverse) noexcept -> void;
auto fs_transpose(
    const std::complex<double>* src,
    std::size_t src_stride,
    std::complex<double>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void;
auto fs_twiddle(
    const std::complex<double>* in,
    std::complex<double>* out,
    const std::complex<double>* hi,
    const std::complex<double>* lo,
    std::size_t n,
    std::size_t low,
    bool inverse) noexcept -> void;

// The real FFT's twist between the half-length complex FFT and the half
// spectrum, bins 1 .. k_end - 1 of m (rfft_plan_t; src/simd/rfft_kernels.hpp).
// `out` may be `in`.
auto rfft_twist(
    const std::complex<float>* in,
    const std::complex<float>* tw,
    std::complex<float>* out,
    std::size_t m,
    std::size_t k_end,
    bool inverse) noexcept -> void;
auto rfft_twist(
    const std::complex<double>* in,
    const std::complex<double>* tw,
    std::complex<double>* out,
    std::size_t m,
    std::size_t k_end,
    bool inverse) noexcept -> void;

[[nodiscard]] auto xcorr_direct_shape(bool is_double, bool is_complex) noexcept -> xcorr_direct_shape_t;

[[nodiscard]] auto xcorr_cost(bool is_double, bool is_complex) noexcept -> xcorr_cost_t;

// Direct cross-correlation r[k] = sum_n x[n + k] * conj(y[n]) for `count` lags
// from `lo`, each summed over the n where x and y are both defined; lags with
// no overlap give 0. One dispatched call for every lag: see
// src/simd/xcorr_kernels.hpp.
auto xcorr_direct(
    const float* x,
    std::size_t nx,
    const float* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    float* out) noexcept -> void;
auto xcorr_direct(
    const std::complex<float>* x,
    std::size_t nx,
    const std::complex<float>* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    std::complex<float>* out) noexcept -> void;
auto xcorr_direct(
    const double* x,
    std::size_t nx,
    const double* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    double* out) noexcept -> void;
auto xcorr_direct(
    const std::complex<double>* x,
    std::size_t nx,
    const std::complex<double>* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    std::complex<double>* out) noexcept -> void;

// Block FIR over windows that are each contiguous but scattered: output j is
// the dot of `bank_dup + j * arm_stride` against `windows[j]`. For the
// polyphase channelizer, whose per-branch delay lines cannot be reached as a
// strided view of one buffer.
auto fir_block_gather_cf32(
    const std::complex<float>* const* windows,
    const float* bank_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t arm_stride,
    std::complex<float>* out) noexcept -> void;

// Arbitrary-ratio resampler output block, one dispatched call for `count`
// outputs rather than one or two per output. `pos[j]` indexes the oldest sample
// of output j's window; `arm[j]` and `frac[j]` select and blend the polyphase
// arms. With `interpolated` false, `diff_rev` and `frac` are unused and each
// output costs a single dot product.
auto resamp_arb_block(
    const std::complex<float>* in,
    const float* bank_rev,
    const float* diff_rev,
    const uint32_t* pos,
    const uint32_t* arm,
    const float* frac,
    std::size_t count,
    std::size_t taps,
    bool interpolated,
    std::complex<float>* out) noexcept -> void;

// The same for real samples, with the banks un-duplicated (`taps` floats per
// arm), as a real-by-real dot needs.
auto resamp_arb_block(
    const float* in,
    const float* bank_rev,
    const float* diff_rev,
    const uint32_t* pos,
    const uint32_t* arm,
    const float* frac,
    std::size_t count,
    std::size_t taps,
    bool interpolated,
    float* out) noexcept -> void;

// FM discriminator: out[k] = gain * arg(in[k] * conj(in[k - 1])) for k in
// [0, min(in.size(), out.size())), with in[-1] = `prev`. The angle is a
// minimax atan2, within 2e-6 rad of std::atan2. Carrying `prev` across calls
// is the caller's job; fm_demodulator_t does it.
auto fm_discriminate(
    std::span<const std::complex<float>> in,
    std::complex<float> prev,
    float gain,
    std::span<float> out) noexcept -> void;

// FM modulation through a 32-bit phase accumulator: for each k,
// phase += round(in[k] * scale) (scale in 2^-32 turns per unit of message) and
// out[k] = exp(j * phase). Bit-identical to sincos_turns32 / turns32_from_float
// applied one sample at a time. Processes min(in.size(), out.size()) samples.
auto fm_modulate(std::span<const float> in, float scale, uint32_t& phase_inout,
                 std::span<std::complex<float>> out) noexcept -> void;

// Transpose `rows` frames of `n` LLRs into the batch layout, element `j` of
// frame `b` landing at `j * batch + b`. Lanes at or past `rows` are zeroed,
// and so is any NaN LLR (an erasure).
auto polar_batch_interleave(
    const float* src,
    std::size_t src_stride,
    float* dst,
    std::size_t n,
    std::size_t batch,
    std::size_t rows) noexcept -> void;

// Arikan transform `F^{\otimes log2(n)}` over an interleaved batch of `batch`
// frames of `n` 0/1 bytes each (`n` a power of two).
auto polar_batch_transform(
    uint8_t* bits,
    std::size_t n,
    std::size_t batch) noexcept -> void;

// Vectorized horizontal QC-LDPC base-row update over all `z` expansion checks simultaneously.
// `post_rot` and `c2v_base` each contain `deg * z` contiguous floats in `[edge_j][check_z]` layout;
// on entry `post_rot` holds rotated posterior LLRs and on exit holds updated posterior LLRs.
auto ldpc_qc_layer_f32(
    float* post_rot,
    float* c2v_base,
    std::size_t deg,
    std::size_t z,
    float norm_factor,
    float offset_beta) noexcept -> void;

// Vectorized 8-state 3GPP LTE RSC BCJR SISO pass (Max-Log or Log-MAP).
// `alpha_scratch` must hold `(k + 1) * 8` floats.
auto turbo_lte_siso_f32(
    const float* sys,
    const float* apriori,
    const float* par,
    const float* tail6,
    std::size_t k,
    float ext_scale,
    bool exact_log_map,
    float* alpha_scratch,
    float* ext_out,
    float* app_out) noexcept -> void;

// A rate-1/rate_inv feed-forward trellis of `2 * half_states` states, as the
// Viterbi forward recursion reads it. Next state ns = 2j + u has predecessors
// j ("lo") and j + half_states ("hi"); out_{lo,hi}_u{0,1}[j] is the codeword
// (bit r for output stream r) on the branch from that predecessor with input u.
// `symmetric` says every hi and u=1 codeword is the lo u=0 one or its
// complement, as in any code whose generators all tap both ends of the
// register: out_hi_u0 = out_lo_u1 = ~out_lo_u0 and out_hi_u1 = out_lo_u0. The
// kernels then need one branch metric per butterfly where they looked up four.
struct viterbi_trellis_t
{
  const uint8_t* out_lo_u0 = nullptr;
  const uint8_t* out_hi_u0 = nullptr;
  const uint8_t* out_lo_u1 = nullptr;
  const uint8_t* out_hi_u1 = nullptr;
  std::size_t half_states = 0;
  unsigned rate_inv = 2;
  bool symmetric = false;
};

// The Viterbi forward recursion over `llrs.size() / rate_inv` steps, with
// saturating int16_t path metrics (larger is better) and add-compare-select on
// the active target. A step's branch metric for codeword c is the sum over
// streams r of +L_r for a 0 bit and -L_r for a 1, its LLRs first halved
// (toward zero) until the sum of their magnitudes fits an int8_t; every 32
// steps the metrics are shifted so the best is 0, floored at -24000.
// `metrics` holds the starting metrics and `scratch` is as large; the result is
// whichever of the two holds the final metrics. Step t's decisions go to the
// `row_bytes` (at least (2 * half_states + 7) / 8) at `decisions + t * row_bytes`:
// bit ns & 7 of byte ns / 8 is 0 if predecessor ns / 2 won, 1 if
// ns / 2 + half_states did (ties go to ns / 2).
auto viterbi_forward(
    const viterbi_trellis_t& trellis,
    std::span<const llr8_t> llrs,
    int16_t* metrics,
    int16_t* scratch,
    uint8_t* decisions,
    std::size_t row_bytes) noexcept -> int16_t*;

// Fast-SSCL polar decoder tree kernels.
//
// `polar_decoder_t` pads every tree level to at least 16 elements so these
// butterflies can run a whole vector even near the leaves: pass `count >= half`
// (rounded up to the vector width) and the padding lanes are simply ignored.
//
// `polar_f_minsum`: child[j] = sign(parent[j] * parent[j + half]) * min(|.|, |.|).
auto polar_f_minsum(
    const float* parent,
    float* child,
    std::size_t half,
    std::size_t count) noexcept -> void;

// `polar_g_step`: parent_psum[j] = left_psum[j] and
// child[j] = (-1)^left_psum[j] * parent[j] + parent[j + half].
auto polar_g_step(
    const float* parent,
    const uint8_t* left_psum,
    float* child,
    uint8_t* parent_psum,
    std::size_t half,
    std::size_t count) noexcept -> void;

// Rate-0 / Repetition node penalties: `p0 = sum max(0, -llr)`, `p1 = sum max(0, llr)`.
auto polar_node_metrics(
    const float* llr,
    std::size_t len,
    float& p0_out,
    float& p1_out) noexcept -> void;

// Rate-1 / SPC node hard decision: `psum[j] = signbit(llr[j])`, `mag[j] = |llr[j]|`.
// Returns the XOR parity of the hard-decided bits.
[[nodiscard]] auto polar_hard_decide(
    const float* llr,
    uint8_t* psum,
    float* mag,
    std::size_t len) noexcept -> uint32_t;

// Partial-sum combine: `parent[j] ^= child[j]`, `parent[j + half] = child[j]`.
auto polar_psum_combine(
    const uint8_t* child,
    uint8_t* parent,
    std::size_t half,
    std::size_t count) noexcept -> void;

// In-place Arikan transform `F^{\otimes log2(n)}` on 0/1 bytes (n a power of two).
auto polar_transform_bytes(uint8_t* bits, std::size_t n) noexcept -> void;

// Un-finalized reflected CRC-32 accumulators (hardware PCLMULQDQ / SSE4.2 CRC32C when available):
// - IEEE 802.3 / Ethernet / MPEG / ZIP reflected polynomial 0xEDB88320 (normal 0x04C11DB7)
// - Castagnoli / iSCSI / 5G-style CRC-32C reflected polynomial 0x82F63B78 (normal 0x1EDC6F41)
[[nodiscard]] auto crc32_ieee_update(
    uint32_t state,
    std::span<const uint8_t> bytes) noexcept -> uint32_t;

[[nodiscard]] auto crc32c_update(
    uint32_t state,
    std::span<const uint8_t> bytes) noexcept -> uint32_t;

} // namespace sig::simd
