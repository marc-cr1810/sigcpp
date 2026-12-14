// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

#if SIG_HOSTED

namespace detail
{

// Type routing for one adaptive step, in one place: complex float reaches the
// kernels, every other instantiation takes the scalar form and loses speed
// rather than correctness.

// The filter output and the window energy from a single sweep. Both NLMS and
// CMA need the two together -- the energy is what normalizes the step -- and
// taking them in one pass is why these are a kernel rather than a dispatched
// dot_product followed by a dispatched energy over the same window.
//
// Up to ADAPTIVE_INLINE_TAPS taps the sweep is written out here instead: an
// equalizer is a few taps (CMA's usual 11 is 22 complex multiply-adds), and
// a dispatched call costs as much as the sweep. Complex products are spelled
// out in real arithmetic, as std::complex's operator* is not: without
// -ffast-math it checks every product for NaN and keeps a library call for
// that case, which also stops it vectorizing. Two sets of accumulators, for
// even and odd taps, let an in-order core overlap them.
inline constexpr std::size_t ADAPTIVE_INLINE_TAPS = 32;

template <real_sample_c T>
inline auto adaptive_eval(
    std::span<const std::complex<T>> win,
    std::span<const std::complex<T>> weights,
    std::complex<T>& y_out,
    T& energy_out) noexcept -> void
{
  const std::size_t n = std::min(win.size(), weights.size());
  if constexpr (std::is_same_v<T, float>)
  {
    if (n > ADAPTIVE_INLINE_TAPS)
    {
      simd::adaptive_fir_eval_cf32(win.data(), weights.data(), n, &y_out, &energy_out);
      return;
    }
  }
  const T* w = reinterpret_cast<const T*>(win.data());
  const T* h = reinterpret_cast<const T*>(weights.data());
  T yr0{0}, yi0{0}, e0{0};
  T yr1{0}, yi1{0}, e1{0};
  std::size_t i = 0;
  for (; i + 2 <= n; i += 2)
  {
    const T wr0 = w[2 * i], wi0 = w[2 * i + 1], hr0 = h[2 * i], hi0 = h[2 * i + 1];
    const T wr1 = w[2 * i + 2], wi1 = w[2 * i + 3], hr1 = h[2 * i + 2], hi1 = h[2 * i + 3];
    yr0 += wr0 * hr0 - wi0 * hi0;
    yi0 += wr0 * hi0 + wi0 * hr0;
    e0 += wr0 * wr0 + wi0 * wi0;
    yr1 += wr1 * hr1 - wi1 * hi1;
    yi1 += wr1 * hi1 + wi1 * hr1;
    e1 += wr1 * wr1 + wi1 * wi1;
  }
  if (i < n)
  {
    const T wr0 = w[2 * i], wi0 = w[2 * i + 1], hr0 = h[2 * i], hi0 = h[2 * i + 1];
    yr0 += wr0 * hr0 - wi0 * hi0;
    yi0 += wr0 * hi0 + wi0 * hr0;
    e0 += wr0 * wr0 + wi0 * wi0;
  }
  y_out = {yr0 + yr1, yi0 + yi1};
  energy_out = e0 + e1;
}

// weights[i] += step * conj(win[i]).
//
// Deliberately a plain loop rather than a dispatched kernel. The compiler
// vectorizes this to about 1 ns per tap even at -O2, so for the tap counts an
// equalizer actually uses a dispatched call costs more than it saves: measured
// 8.3 ns here against 32.9 through a kernel at 8 taps, and 16.7 against 33.7 at
// 16. A kernel only starts to win past about 32 taps, and a threshold tuned on
// one machine is worse than a loop that is already fast everywhere.
//
// It is here rather than in each class so the two equalizers cannot drift apart.
//
// The product is written out in real arithmetic: std::complex's operator*
// checks each result for NaN and keeps a library call for that case, which
// cost more than the update itself and kept it from vectorizing. For finite
// values it is the same arithmetic.
template <real_sample_c T>
inline auto adaptive_update(
    std::span<const std::complex<T>> win,
    std::span<std::complex<T>> weights,
    std::complex<T> step) noexcept -> void
{
  const std::size_t n = std::min(win.size(), weights.size());
  const T* w = reinterpret_cast<const T*>(win.data());
  T* h = reinterpret_cast<T*>(weights.data());
  const T sr = step.real();
  const T si = step.imag();
  for (std::size_t i = 0; i < n; ++i)
  {
    // (sr + j si)(wr - j wi) = (sr wr + si wi) + j (si wr - sr wi)
    const T wr = w[2 * i];
    const T wi = w[2 * i + 1];
    h[2 * i] += sr * wr + si * wi;
    h[2 * i + 1] += si * wr - sr * wi;
  }
}

} // namespace detail

// Normalized Least-Mean-Squares (NLMS) adaptive complex FIR equalizer.
//
// Supports both pilot-aided training (`step_train(rx, desired_ref)`) and
// decision-directed tracking (`step_dd(rx, slicer_fn)`). Weights are initialized
// with a unit center spike so the equalizer passes undistorted input at t = 0.
// Zero dynamic allocations during `step_*()` and `process_*()`.
template <real_sample_c T = float>
class nlms_equalizer_t
{
public:
  using complex_t = std::complex<T>;

  nlms_equalizer_t() noexcept = default;

  explicit nlms_equalizer_t(std::size_t num_taps, T step_size = T{0.15}, T reg_eps = T{1e-4}) noexcept
  {
    sig::detail::check_constructor_settings(configure(num_taps, step_size, reg_eps));
  }

  [[nodiscard]] auto configure(std::size_t num_taps, T step_size = T{0.15}, T reg_eps = T{1e-4}) noexcept -> result_t<void>
  {
    m_valid = false;
    if (num_taps == 0 || step_size <= T{0} || step_size >= T{2})
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (!m_weights.resize(num_taps) || !m_delay.configure(num_taps))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_mu = step_size;
    m_eps = std::max(reg_eps, T{1e-8});
    reset();
    m_valid = true;
    return {};
  }

  auto reset() noexcept -> void
  {
    m_delay.reset();
    if (!m_weights.empty())
    {
      m_weights.fill({T{0}, T{0}});
      // Center-spike initialization minimizes initial group-delay distortion for non-minimum-phase channels.
      m_weights[m_weights.size() / 2] = {T{1}, T{0}};
    }
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto num_taps() const noexcept -> std::size_t
  {
    return m_weights.size();
  }

  [[nodiscard]] auto weights() const noexcept -> std::span<const complex_t>
  {
    return m_weights.span();
  }

  auto set_step_size(T step_size) noexcept -> void
  {
    if (step_size > T{0})
    {
      m_mu = step_size;
    }
  }

  // Evaluate current filter output without updating tap weights.
  [[nodiscard]] auto filter_only(complex_t rx) noexcept -> complex_t
  {
    m_delay.push(rx);
    complex_t y{};
    T energy{0};
    detail::adaptive_eval<T>(m_delay.window(), m_weights.span(), y, energy);
    return y;
  }

  // Trained NLMS step given known reference symbol `desired` (aligned to center tap delay).
  [[nodiscard]] auto step_train(complex_t rx, complex_t desired) noexcept -> complex_t
  {
    m_delay.push(rx);
    const auto win = m_delay.window();
    complex_t y{};
    T energy{0};
    detail::adaptive_eval<T>(win, m_weights.span(), y, energy);
    detail::adaptive_update<T>(win, m_weights.span(), nlms_step(desired - y, energy));
    return y;
  }

  // Decision-directed NLMS step using caller-supplied hard slicer `decide(y) -> nearest_symbol`.
  //
  // The decision comes from caller code, so the error rule cannot go into the
  // kernel: the sweep and the update are dispatched either side of it.
  template <typename SlicerFn>
  [[nodiscard]] auto step_dd(complex_t rx, SlicerFn&& decide) noexcept -> complex_t
  {
    m_delay.push(rx);
    const auto win = m_delay.window();
    complex_t y{};
    T energy{0};
    detail::adaptive_eval<T>(win, m_weights.span(), y, energy);
    const complex_t d_hat = decide(y);
    detail::adaptive_update<T>(win, m_weights.span(), nlms_step(d_hat - y, energy));
    return y;
  }

  auto process_train(
      std::span<const complex_t> rx_in,
      std::span<const complex_t> desired_in,
      std::span<complex_t> eq_out) noexcept -> std::size_t
  {
    const std::size_t n = std::min({rx_in.size(), desired_in.size(), eq_out.size()});
    for (std::size_t k = 0; k < n; ++k)
    {
      eq_out[k] = step_train(rx_in[k], desired_in[k]);
    }
    return n;
  }

private:
  // Gradient of |e|^2 with respect to w_i* for y = sum w_i * x_i is
  // -e * conj(x_i), so the step is the error scaled by mu over the
  // regularized window energy.
  [[nodiscard]] auto nlms_step(complex_t err, T energy) const noexcept -> complex_t
  {
    return (m_mu / (m_eps + energy)) * err;
  }

  aligned_buffer_t<complex_t> m_weights;
  mirrored_delay_t<complex_t, std::dynamic_extent> m_delay;
  T m_mu = T{0.15};
  T m_eps = T{1e-4};
  bool m_valid = false;
};

// Blind Normalized Constant Modulus Algorithm (NCMA, Godard p = 2) adaptive FIR equalizer.
//
// Minimizes E[(|y|^2 - R_2)^2] without pilot symbols, where the Dispersion
// Constant R_2 = E[|s|^4] / E[|s|^2] equals 1.0 for constant-modulus PSK
// constellations (and e.g. 1.32 for unit-energy 16-QAM). Step size `step_size`
// is normalized by the instantaneous tap-window energy ||x||^2 (stable range
// ~0.02..0.35 independent of `num_taps`). Because CMA cost is phase-blind,
// follow `cma_equalizer_t` with `costas_loop_t` to lock carrier phase!
template <real_sample_c T = float>
class cma_equalizer_t
{
public:
  using complex_t = std::complex<T>;

  cma_equalizer_t() noexcept = default;

  explicit cma_equalizer_t(
      std::size_t num_taps,
      T step_size = T{0.10},
      T modulus_r2 = T{1.0}) noexcept
  {
    sig::detail::check_constructor_settings(configure(num_taps, step_size, modulus_r2));
  }

  [[nodiscard]] auto configure(
      std::size_t num_taps,
      T step_size = T{0.10},
      T modulus_r2 = T{1.0}) noexcept -> result_t<void>
  {
    m_valid = false;
    if (num_taps == 0 || step_size <= T{0} || modulus_r2 <= T{0})
    {
      return std::unexpected(error_e::invalid_argument);
    }
    m_fast = VECTOR_PATH && num_taps <= VECTOR_MAX_TAPS;
    if (m_fast)
    {
      // Real and imaginary parts apart, four taps to a vector, the weights
      // padded to a multiple of four. The line holds the last num_taps
      // inputs and a block; its planar copy has room for the padded lanes
      // of the last window, which are read and masked off.
      const std::size_t padded = (num_taps + 3) & ~std::size_t{3};
      const std::size_t span = num_taps + BLOCK;
      if (!m_weights.resize(num_taps) || !m_lag.resize(2 * padded) || !m_line.resize(span) ||
          !m_scratch.resize(5 * (span + 8)))
      {
        return std::unexpected(error_e::out_of_memory);
      }
    }
    else if (!m_weights.resize(num_taps) || !m_delay.configure(num_taps))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_taps = num_taps;
    m_mu = step_size;
    m_r2 = modulus_r2;
    reset();
    m_valid = true;
    return {};
  }

  auto reset() noexcept -> void
  {
    if (m_weights.empty())
    {
      return;
    }
    m_weights.fill({T{0}, T{0}});
    m_weights[m_taps / 2] = {T{1}, T{0}};
    if (m_fast)
    {
      m_line.fill({T{0}, T{0}});
      m_scratch.fill(T{0});
      m_lag.fill(T{0});
      m_lag[m_taps / 2] = T{1};
      m_step = {};
    }
    else
    {
      m_delay.reset();
    }
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto num_taps() const noexcept -> std::size_t
  {
    return m_taps;
  }

  [[nodiscard]] auto weights() const noexcept -> std::span<const complex_t>
  {
    return m_weights.span();
  }

  auto set_step_size(T step_size) noexcept -> void
  {
    if (step_size > T{0})
    {
      m_mu = step_size;
    }
  }

  [[nodiscard]] auto step(complex_t rx) noexcept -> complex_t
  {
    if (m_fast)
    {
      // One sample through the same block code as process(), so that step()
      // and process() agree bit for bit however the input is split.
      complex_t y{};
      m_line[m_taps] = rx;
      run_block(1, &y);
      std::copy(m_line.data() + 1, m_line.data() + 1 + m_taps, m_line.data());
      return y;
    }
    return step_direct(rx);
  }

  auto process(std::span<const complex_t> in, std::span<complex_t> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    // Each path in a function of its own: with both in one loop the
    // compiler laid out the vector path measurably worse (2.5 ns a sample
    // on x86).
    if (m_fast)
    {
      process_fast(in.data(), out.data(), n);
    }
    else
    {
      process_direct(in.data(), out.data(), n);
    }
    return n;
  }

private:
#if SIG_VECTOR_EXT
  static constexpr bool VECTOR_PATH = std::is_same_v<T, float>;
#else
  static constexpr bool VECTOR_PATH = false;
#endif
  static constexpr std::size_t BLOCK = 64;
  // Up to this many taps the weights stay in vector registers for a whole
  // block, and up to CARRY_TAPS the window before the current one does too,
  // rather than being loaded again for the update.
  static constexpr std::size_t REGISTER_TAPS = 32;
  static constexpr std::size_t CARRY_TAPS = 16;
  // Past REGISTER_TAPS the weights live in memory and the window sums grow
  // with the tap count. On x86 the vector path is still faster there (1.4x
  // at 64 taps); on the Cortex-A53 it was 10-15% slower than the
  // tap-by-tap form at 33 and 64 taps, so longer equalizers keep that form.
#if defined(__aarch64__) || defined(__arm__)
  static constexpr std::size_t VECTOR_MAX_TAPS = REGISTER_TAPS;
#else
  static constexpr std::size_t VECTOR_MAX_TAPS = static_cast<std::size_t>(-1);
#endif

  // The tap-by-tap form: double, compilers without vector extensions, and
  // long equalizers on ARM (see VECTOR_MAX_TAPS).
  SIG_ALWAYS_INLINE auto step_direct(complex_t rx) noexcept -> complex_t
  {
    m_delay.push(rx);
    const auto win = m_delay.window();
    complex_t y{};
    T energy{0};
    detail::adaptive_eval<T>(win, m_weights.span(), y, energy);

    const T mag2 = y.real() * y.real() + y.imag() * y.imag();
    // Clamp instantaneous CMA error against burst outliers to guarantee stability.
    const T dev = std::clamp(m_r2 - mag2, T{-4}, T{4});
    const T norm_sq = T{1e-3} + energy;
    detail::adaptive_update<T>(win, m_weights.span(), (m_mu * dev / norm_sq) * y);
    return y;
  }

  SIG_NOINLINE auto process_direct(const complex_t* in, complex_t* out, std::size_t n) noexcept -> void
  {
    for (std::size_t k = 0; k < n; ++k)
    {
      out[k] = step_direct(in[k]);
    }
  }

  SIG_NOINLINE auto process_fast(const complex_t* in, complex_t* out, std::size_t n) noexcept -> void
  {
    const std::size_t hist = m_taps;
    for (std::size_t k = 0; k < n;)
    {
      const std::size_t c = std::min(BLOCK, n - k);
      std::copy(in + k, in + k + c, m_line.data() + hist);
      run_block(c, out + k);
      std::copy(m_line.data() + c, m_line.data() + c + hist, m_line.data());
      k += c;
    }
  }

  // The adaptive loop for float: c outputs from the c samples at
  // m_line[taps, taps + c), the taps before them being the history.
  //
  // With w_k the window of sample k, h_k the weights that filter it and s_k
  // its step, CMA is y_k = w_k . h_k, then h_{k+1} = h_k + s_k conj(w_k). Each
  // sample waits on the one before, and written that way the wait is the
  // whole update and a whole dot product. Here
  //
  //   y_k = w_k . h_{k-1} + s_{k-1} c_k,   c_k = w_k . conj(w_{k-1}),
  //
  // which is the same y_k. c_k and each window's energy come from the input
  // alone and are computed for the block first. The dot product uses weights
  // one update old, so it and the update run beside the chain from s_{k-1}
  // to s_k, which is a complex multiply-add and a few scalar steps. y_k
  // differs from the direct form by float rounding.
  //
  // Within a sample the taps run four to a vector, real and imaginary parts
  // in separate vectors, so no lanes need swapping.
  auto run_block(std::size_t c, complex_t* out) noexcept -> void
  {
#if SIG_VECTOR_EXT
    if constexpr (VECTOR_PATH)
    {
      const std::size_t taps = m_taps;
      const std::size_t len = taps + c;
      // Five planes of taps + BLOCK + 8 floats: the loops below run in whole
      // vectors and may compute up to three values past what is used.
      const std::size_t plane = taps + BLOCK + 8;
      float* lr = m_scratch.data();
      float* li = lr + plane;
      float* pw = li + plane;
      float* rr = pw + plane;
      float* ri = rr + plane;
      const float* line = reinterpret_cast<const float*>(m_line.data());
      for (std::size_t j = 0; j < len; ++j)
      {
        lr[j] = line[2 * j];
        li[j] = line[2 * j + 1];
      }
      // These loops are written in whole vectors with no scalar tail. With
      // floating-point contraction on (GNU mode, or -march with FMA), a
      // compiler may fuse a vectorized loop's products differently from its
      // scalar tail, and which samples took the tail would then depend on
      // how the input was split, and step() would stop matching process().
      //
      // Over line samples j + 1 for j in [0, len - 1): power, and the product
      // with the conjugate of the sample before.
      for (std::size_t j = 0; j + 1 < len; j += 4)
      {
        const vf ar = load(lr + j + 1);
        const vf ai = load(li + j + 1);
        const vf br = load(lr + j);
        const vf bi = load(li + j);
        const vf p = ar * ar + ai * ai;
        const vf r = ar * br + ai * bi;
        const vf q = ai * br - ar * bi;
        __builtin_memcpy(pw + j, &p, sizeof p);
        __builtin_memcpy(rr + j, &r, sizeof r);
        __builtin_memcpy(ri + j, &q, sizeof q);
      }
      // Window sums, four windows at a time with the sums in registers, each
      // added in tap order. The arrays have room for the last group's unused
      // lanes.
      alignas(16) float gain[BLOCK];
      alignas(16) float cr[BLOCK];
      alignas(16) float ci[BLOCK];
      for (std::size_t k = 0; k < c; k += 4)
      {
        vf e{}, sr{}, si{};
        for (std::size_t i = 0; i < taps; ++i)
        {
          e += load(pw + k + i);
          sr += load(rr + k + i);
          si += load(ri + k + i);
        }
        e = m_mu / (1e-3F + e);
        __builtin_memcpy(gain + k, &e, sizeof e);
        __builtin_memcpy(cr + k, &sr, sizeof sr);
        __builtin_memcpy(ci + k, &si, sizeof si);
      }
      const std::size_t nv = (taps + 3) / 4;
      const std::size_t tail = taps - 4 * (nv - 1);
      const vi last_mask = {-1, tail > 1 ? -1 : 0, tail > 2 ? -1 : 0, tail > 3 ? -1 : 0};
      static_assert(CARRY_TAPS == 16 && REGISTER_TAPS == 32);
      switch (taps <= REGISTER_TAPS ? nv : 0)
      {
      case 1: adapt<1, true>(nv, last_mask, lr, li, c, gain, cr, ci, out); break;
      case 2: adapt<2, true>(nv, last_mask, lr, li, c, gain, cr, ci, out); break;
      case 3: adapt<3, true>(nv, last_mask, lr, li, c, gain, cr, ci, out); break;
      case 4: adapt<4, true>(nv, last_mask, lr, li, c, gain, cr, ci, out); break;
      case 5: adapt<5, false>(nv, last_mask, lr, li, c, gain, cr, ci, out); break;
      case 6: adapt<6, false>(nv, last_mask, lr, li, c, gain, cr, ci, out); break;
      case 7: adapt<7, false>(nv, last_mask, lr, li, c, gain, cr, ci, out); break;
      case 8: adapt<8, false>(nv, last_mask, lr, li, c, gain, cr, ci, out); break;
      default: adapt<0, false>(nv, last_mask, lr, li, c, gain, cr, ci, out); break;
      }
    }
#else
    (void)c;
    (void)out;
#endif
  }

#if SIG_VECTOR_EXT
  typedef float vf __attribute__((vector_size(16)));
  typedef std::int32_t vi __attribute__((vector_size(16)));

  SIG_ALWAYS_INLINE static auto load(const float* p) noexcept -> vf
  {
    vf v;
    __builtin_memcpy(&v, p, sizeof v);
    return v;
  }

  // Vector j of a window, the lanes past the last tap masked to an exact
  // zero: they add +0 to the output, and the padded weights never move from
  // zero.
  SIG_ALWAYS_INLINE static auto window_vec(const float* w, std::size_t j, std::size_t m, vi last_mask) noexcept -> vf
  {
    const vf v = load(w + 4 * j);
    return j == m - 1 ? vf(vi(v) & last_mask) : v;
  }

  // h += s conj(w): hr += sr wr + si wi, hi += si wr - sr wi.
  SIG_ALWAYS_INLINE static auto update(vf& hr, vf& hi, vf wr, vf wi, float sr, float si) noexcept -> void
  {
    hr = hr + sr * wr;
    hr = hr + si * wi;
    hi = hi + si * wr;
    hi = hi - sr * wi;
  }

  // NV vectors of weights per plane in registers, or NV == 0 for any count,
  // in memory. CARRY keeps the previous window in registers too.
  template <std::size_t NV, bool CARRY>
  auto adapt(
      std::size_t nv,
      vi last_mask,
      const float* lr,
      const float* li,
      std::size_t c,
      const float* gain,
      const float* cr,
      const float* ci,
      complex_t* out) noexcept -> void
  {
    constexpr bool REG = NV > 0;
    constexpr std::size_t R = REG ? NV : 1;
    const std::size_t m = REG ? NV : nv;
    float* lag = m_lag.data();
    const std::size_t padded = 4 * m;
    constexpr std::size_t RC = CARRY ? R : 1;
    vf hr_reg[R], hi_reg[R], pr[RC], pi[RC];
    vf* hr = REG ? hr_reg : reinterpret_cast<vf*>(lag);
    vf* hi = REG ? hi_reg : reinterpret_cast<vf*>(lag + padded);
    if constexpr (REG)
    {
      for (std::size_t j = 0; j < NV; ++j)
      {
        hr_reg[j] = load(lag + 4 * j);
        hi_reg[j] = load(lag + padded + 4 * j);
        if constexpr (CARRY)
        {
          // Window k - 1 for k = 0 starts at line sample 0.
          pr[j] = window_vec(lr, j, m, last_mask);
          pi[j] = window_vec(li, j, m, last_mask);
        }
      }
    }
    const float r2 = m_r2;
    float sr = m_step.real();
    float si = m_step.imag();
    for (std::size_t k = 0; k < c; ++k)
    {
      // Window k starts at line sample k + 1.
      const float* wr = lr + k + 1;
      const float* wi = li + k + 1;
      // p = w_k . h_{k-1}: re = wr hr - wi hi, im = wr hi + wi hr.
      vf a0{}, b0{}, a1{}, b1{};
      for (std::size_t j = 0; j < m; ++j)
      {
        const vf xr = window_vec(wr, j, m, last_mask);
        const vf xi = window_vec(wi, j, m, last_mask);
        if (j & 1U)
        {
          a1 = a1 + xr * hr[j];
          a1 = a1 - xi * hi[j];
          b1 = b1 + xr * hi[j];
          b1 = b1 + xi * hr[j];
        }
        else
        {
          a0 = a0 + xr * hr[j];
          a0 = a0 - xi * hi[j];
          b0 = b0 + xr * hi[j];
          b0 = b0 + xi * hr[j];
        }
        // h_k = h_{k-1} + s_{k-1} conj(w_{k-1}).
        if constexpr (REG && CARRY)
        {
          update(hr[j], hi[j], pr[j], pi[j], sr, si);
          pr[j] = xr;
          pi[j] = xi;
        }
        else
        {
          update(hr[j], hi[j], window_vec(wr - 1, j, m, last_mask), window_vec(wi - 1, j, m, last_mask), sr, si);
        }
      }
      const vf a = a0 + a1;
      const vf b = b0 + b1;
      const vf t = __builtin_shufflevector(a, b, 0, 1, 4, 5) + __builtin_shufflevector(a, b, 2, 3, 6, 7);
      const float yr = (t[0] + t[1]) + (sr * cr[k] - si * ci[k]);
      const float yi = (t[2] + t[3]) + (sr * ci[k] + si * cr[k]);
      out[k] = {yr, yi};

      const float mag2 = yr * yr + yi * yi;
      // Clamp instantaneous CMA error against burst outliers to guarantee stability.
      const float q = std::clamp(r2 - mag2, -4.0F, 4.0F) * gain[k];
      sr = q * yr;
      si = q * yi;
    }
    if constexpr (REG)
    {
      for (std::size_t j = 0; j < NV; ++j)
      {
        __builtin_memcpy(lag + 4 * j, &hr_reg[j], sizeof(vf));
        __builtin_memcpy(lag + padded + 4 * j, &hi_reg[j], sizeof(vf));
      }
    }
    m_step = {sr, si};
    // The weights as weights() reports them, with the last step applied.
    const float* wr = lr + c;
    const float* wi = li + c;
    alignas(16) float fr[4];
    alignas(16) float fi[4];
    complex_t* h = m_weights.data();
    for (std::size_t j = 0; j < m; ++j)
    {
      vf vr = hr[j];
      vf vi_ = hi[j];
      update(vr, vi_, window_vec(wr, j, m, last_mask), window_vec(wi, j, m, last_mask), sr, si);
      __builtin_memcpy(fr, &vr, sizeof vr);
      __builtin_memcpy(fi, &vi_, sizeof vi_);
      for (std::size_t l = 0; l < 4 && 4 * j + l < m_taps; ++l)
      {
        h[4 * j + l] = {fr[l], fi[l]};
      }
    }
  }
#endif

  aligned_buffer_t<complex_t> m_weights;
  mirrored_delay_t<complex_t, std::dynamic_extent> m_delay;
  // Float path: the weights one step behind (h_{k-1}), real parts then
  // imaginary, the step s_{k-1} still to apply to them, the input history and
  // block, and per-block scratch.
  aligned_buffer_t<T> m_lag;
  complex_t m_step{};
  aligned_buffer_t<complex_t> m_line;
  aligned_buffer_t<T> m_scratch;
  std::size_t m_taps = 0;
  T m_mu = T{0.10};
  T m_r2 = T{1.0};
  bool m_valid = false;
  bool m_fast = false;
};

#endif // SIG_HOSTED

} // namespace sig
