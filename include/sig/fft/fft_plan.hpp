// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/fft/fft_util.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

#if SIG_HOSTED

// Arbitrary-length complex FFT plan without global state or planner locks.
//
// Three specialized execution strategies are selected automatically at construction:
// 1. Power-of-two (N = 2^k): fused radix-4 initial pass + SIMD contiguous-twiddle
//    radix-2 stages. Requires 0 scratch elements, so even `const fft_plan_t<T>`
//    runs concurrently across threads with no external workspace.
// 2. 5-smooth composite (N = 2^a * 3^b * 5^c, e.g. 1200, 1536, 1920, 3840):
//    auto-sorting Stockham mixed-radix {4, 2, 3, 5} stages with unit-stride inner
//    loops and zero irregular scatter.
// 3. Arbitrary prime / general length N: exact modular-(2N) Bluestein Chirp-Z
//    reduction mapped onto a power-of-two fast convolution of size M >= 2N - 1.
template <real_sample_c T = float>
class fft_plan_t
{
public:
  fft_plan_t() noexcept = default;

  explicit fft_plan_t(std::size_t n) noexcept
  {
    (void)configure(n);
  }

  fft_plan_t(fft_plan_t&&) noexcept = default;
  auto operator=(fft_plan_t&&) noexcept -> fft_plan_t& = default;
  fft_plan_t(const fft_plan_t&) = delete;
  auto operator=(const fft_plan_t&) -> fft_plan_t& = delete;

  [[nodiscard]] auto configure(std::size_t n) noexcept -> result_t<void>
  {
    m_valid = false;
    m_n = 0;
    m_scratch_needed = 0;
    if (n == 0)
    {
      return std::unexpected(error_e::invalid_size);
    }

    m_n = n;
    if (n == 1)
    {
      m_mode = mode_e::trivial;
      m_valid = true;
      return {};
    }

    if (is_power_of_two(n))
    {
      return init_pow2(n);
    }

    if (is_fft_stage_factorable(n))
    {
      return init_stockham_235(n);
    }

    // Rader's algorithm is the obvious thing to reach for here, and it was
    // implemented and measured: for prime n it turns the DFT into one cyclic
    // convolution of length n - 1, where Bluestein needs at least 2n - 1, so it
    // runs two sub-transforms at about half the length against Bluestein's two
    // at double. It still lost, on every prime where n - 1 was factorable and
    // the comparison was therefore possible, best of three runs with the
    // Bluestein-only sizes held as a control:
    //
    //   n          769    1009    1153    2017    2593    3137    4481
    //   Bluestein 7.43   14.05   12.40   29.40   36.72   34.27   62.42  us
    //   Rader    10.52   14.24   16.54   29.76   39.54   46.21   69.03  us
    //
    // The arithmetic saving is real but the memory access pattern is not.
    // Rader's index permutation is a random gather over n elements on the way
    // in and a random scatter on the way out, while every access Bluestein
    // makes is sequential, and at these lengths the gather costs more than the
    // shorter transform saves. Choosing the convolution length by cost rather
    // than rounding up to a power of two, which `bluestein_conv_size` does,
    // had already taken most of what Rader was meant to win.
    return init_bluestein(n);
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto size() const noexcept -> std::size_t
  {
    return m_n;
  }

  // Scratch complex<T> elements required when executing a shared `const fft_plan_t`
  // concurrently across multiple threads. Always 0 for power-of-two lengths.
  [[nodiscard]] auto scratch_size() const noexcept -> std::size_t
  {
    return m_scratch_needed;
  }

  // Single-thread / per-thread plan execution using pre-allocated internal scratch (0 heap allocs).
  auto forward(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      fft_norm_e norm = fft_norm_e::backward) noexcept -> result_t<void>
  {
    return execute(in, out, m_scratch.span(), false, norm);
  }

  auto inverse(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      fft_norm_e norm = fft_norm_e::backward) noexcept -> result_t<void>
  {
    return execute(in, out, m_scratch.span(), true, norm);
  }

  // Concurrent `const` execution using caller-supplied thread-local scratch (or empty span when scratch_size() == 0).
  auto forward(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      std::span<std::complex<T>> scratch,
      fft_norm_e norm = fft_norm_e::backward) const noexcept -> result_t<void>
  {
    return execute(in, out, scratch, false, norm);
  }

  auto inverse(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      std::span<std::complex<T>> scratch,
      fft_norm_e norm = fft_norm_e::backward) const noexcept -> result_t<void>
  {
    return execute(in, out, scratch, true, norm);
  }

  // Many-transform execution: `count` transforms of this plan's length in one
  // call.
  //
  // `in_stride` and `out_stride` are the element distance between the starts of
  // consecutive transforms; 0 means tightly packed, a stride of `size()`. A
  // stride larger than the length leaves gaps, which is how a caller holds a
  // batch inside a wider matrix without copying.
  //
  // This is a convenience and layout API, not a faster one. Measured against
  // the caller's own loop over `forward`, from N = 16 to N = 4096, it runs at
  // 0.95x to 1.00x: `forward` is already a thin inline wrapper, so there is no
  // per-call overhead left to amortize.
  //
  // Nor does it vectorize across transforms. Putting transforms in the lanes is
  // what would add width, and it pays only when one transform cannot fill the
  // vector units -- but these kernels already vectorize across butterfly
  // groups, so for any length worth batching there is no idle width to claim,
  // and the transpose into and out of a transform-interleaved layout costs
  // O(N * count) on top. What the call does give you is one argument check, one
  // scratch span for a whole batch of a shared `const` plan, and strides, so a
  // batch living inside a wider matrix needs no copy.
  auto forward_many(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      std::size_t count,
      std::size_t in_stride = 0,
      std::size_t out_stride = 0,
      fft_norm_e norm = fft_norm_e::backward) noexcept -> result_t<void>
  {
    return execute_many(in, out, m_scratch.span(), count, in_stride, out_stride, false, norm);
  }

  auto inverse_many(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      std::size_t count,
      std::size_t in_stride = 0,
      std::size_t out_stride = 0,
      fft_norm_e norm = fft_norm_e::backward) noexcept -> result_t<void>
  {
    return execute_many(in, out, m_scratch.span(), count, in_stride, out_stride, true, norm);
  }

  // Concurrent `const` many-transform execution with caller-supplied scratch.
  // One scratch span serves the whole batch, since the transforms run in
  // sequence.
  auto forward_many(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      std::span<std::complex<T>> scratch,
      std::size_t count,
      std::size_t in_stride = 0,
      std::size_t out_stride = 0,
      fft_norm_e norm = fft_norm_e::backward) const noexcept -> result_t<void>
  {
    return execute_many(in, out, scratch, count, in_stride, out_stride, false, norm);
  }

  auto inverse_many(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      std::span<std::complex<T>> scratch,
      std::size_t count,
      std::size_t in_stride = 0,
      std::size_t out_stride = 0,
      fft_norm_e norm = fft_norm_e::backward) const noexcept -> result_t<void>
  {
    return execute_many(in, out, scratch, count, in_stride, out_stride, true, norm);
  }

private:
  // Block size for block-major staging: large enough that several radix-4 stages
  // fit inside it, small enough to stay in the mid-level cache.
  static constexpr std::size_t BLOCK_ELEMS = 16384;

  enum class mode_e : uint8_t
  {
    trivial = 0,
    pow2,
    stockham_235,
    bluestein,
  };

  // Largest radix any Stockham stage can be, i.e. max(FFT_STAGE_RADICES).
  static constexpr std::size_t MAX_ODD_RADIX = 13;

  struct stockham_stage_t
  {
    uint8_t radix = 2;
    std::size_t sub_len = 1;     // L before this stage
    std::size_t next_stride = 1; // M_next = N / (radix * L)
    std::size_t tw_offset = 0;   // offset into m_twiddles (size (radix - 1) * L)
  };

  auto init_pow2(std::size_t n) noexcept -> result_t<void>
  {
    m_mode = mode_e::pow2;
    m_scratch_needed = 0;
    if (!m_bitrev.resize(n) || !m_twiddles.resize(n - 1) || !m_bitrev4.resize(std::max<std::size_t>(1, n / 4)))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    unsigned bits = 0;
    while ((std::size_t{1} << bits) < n)
    {
      ++bits;
    }
    for (std::size_t i = 0; i < n; ++i)
    {
      std::size_t x = i;
      std::size_t r = 0;
      for (unsigned b = 0; b < bits; ++b)
      {
        r = (r << 1) | (x & 1U);
        x >>= 1;
      }
      m_bitrev[i] = static_cast<uint32_t>(r);
    }

    // Destination-group table for the fused bit-reversal / radix-4 first pass:
    // group `c` of the permuted input lands at output element `4 * bitrev(c)`,
    // and `bitrev_{bits}(4c) == bitrev_{bits - 2}(c)`.
    for (std::size_t c = 0; c < n / 4; ++c)
    {
      m_bitrev4[c] = 4 * m_bitrev[4 * c];
    }

    std::size_t offset = 0;
    for (std::size_t half_m = 1; half_m < n; half_m <<= 1)
    {
      const double step = -PI<double> / static_cast<double>(half_m);
      for (std::size_t j = 0; j < half_m; ++j)
      {
        const auto sc = cx::sincos_double(step * static_cast<double>(j));
        m_twiddles[offset + j] = {static_cast<T>(sc.cos), static_cast<T>(sc.sin)};
      }
      offset += half_m;
    }

    // A length whose log2 is odd used to finish with a radix-2 stage: a full
    // sweep of the array for only a factor of two, which is why N = 512 cost
    // 3.1x N = 256 for twice the work. Build a radix-8 table so the last three
    // factors of two become one pass instead of two.
    //
    // Below 32 there is nothing to fold -- the fused first pass already
    // produces length-4 sub-transforms, so N = 8 has only the one factor of two
    // left -- and those lengths keep the radix-2 tail.
    // Asked once here, not per transform: the query is a cross-translation-unit
    // call through the dispatch table, and at N = 32 paying it on every
    // forward() cost more than the stage saves -- it showed up as a 7 to 9%
    // loss across every affected length. Changing the active arch after
    // configure therefore keeps this choice, which is safe because both stage
    // chains are correct and only their speed differs.
    m_radix8_len = 0;
    if ((bits % 2U) == 1U && n >= 32 && simd::fft_radix8_preferred())
    {
      const std::size_t eighth = n / 8;
      if (!m_tw8.resize(7 * eighth))
      {
        return std::unexpected(error_e::out_of_memory);
      }
      // The seven rows are the twiddles three successive radix-2 stages at
      // half_m = L, 2L and 4L would use, with w = exp(-2*pi*i/n) and L = n/8:
      // w^(4j); w^(2j) and w^(2L+2j); w^j, w^(L+j), w^(2L+j) and w^(3L+j).
      // See fft_radix8_group_tail for why these and not w^(k*j).
      const std::array<std::size_t, 7> row_mul{4, 2, 2, 1, 1, 1, 1};
      const std::array<std::size_t, 7> row_add{0, 0, 2 * eighth, 0, eighth, 2 * eighth, 3 * eighth};
      for (std::size_t row = 0; row < 7; ++row)
      {
        for (std::size_t j = 0; j < eighth; ++j)
        {
          // Reduced modulo n so the phase argument stays small, the same reason
          // the Bluestein chirp reduces k^2 modulo 2N.
          const uint64_t e = (static_cast<uint64_t>(row_mul[row]) * static_cast<uint64_t>(j) +
                              static_cast<uint64_t>(row_add[row])) %
                             static_cast<uint64_t>(n);
          const double angle = -2.0 * PI<double> * static_cast<double>(e) / static_cast<double>(n);
          const auto sc = cx::sincos_double(angle);
          m_tw8[row * eighth + j] = {static_cast<T>(sc.cos), static_cast<T>(sc.sin)};
        }
      }
      m_radix8_len = eighth;
    }

    m_valid = true;
    return {};
  }

  auto init_stockham_235(std::size_t n) noexcept -> result_t<void>
  {
    m_mode = mode_e::stockham_235;
    m_stage_count = 0;

    // Stage order. The stage *count* is fixed by the factorization, but which
    // radix lands in which stage is not, and that matters: stage 0 runs at
    // `sub_len == 1`, where the kernel vectorizes across butterfly groups, and
    // later stages run k-major, where each leg is contiguous and the odd-radix
    // kernel vectorizes along the sub-transform. Keeping radix-4 first and the
    // odd radices later puts each where its faster kernel applies. (Emitting
    // the odd radices first instead, to give them unity twiddles at stage 0,
    // was measured: no change, because the butterfly rather than the twiddle
    // multiply is the cost.)
    std::size_t rem = n;
    while ((rem % 4) == 0)
    {
      m_stages[m_stage_count++].radix = 4;
      rem /= 4;
    }
    while ((rem % 13) == 0)
    {
      m_stages[m_stage_count++].radix = 13;
      rem /= 13;
    }
    while ((rem % 11) == 0)
    {
      m_stages[m_stage_count++].radix = 11;
      rem /= 11;
    }
    while ((rem % 7) == 0)
    {
      m_stages[m_stage_count++].radix = 7;
      rem /= 7;
    }
    while ((rem % 5) == 0)
    {
      m_stages[m_stage_count++].radix = 5;
      rem /= 5;
    }
    while ((rem % 3) == 0)
    {
      m_stages[m_stage_count++].radix = 3;
      rem /= 3;
    }
    while ((rem % 2) == 0)
    {
      m_stages[m_stage_count++].radix = 2;
      rem /= 2;
    }

    std::size_t sub_len = 1;
    std::size_t total_tw = 0;
    for (std::size_t s = 0; s < m_stage_count; ++s)
    {
      const std::size_t r = m_stages[s].radix;
      m_stages[s].sub_len = sub_len;
      m_stages[s].next_stride = n / (r * sub_len);
      m_stages[s].tw_offset = total_tw;
      total_tw += (r - 1) * sub_len;
      sub_len *= r;
    }

    if (!m_twiddles.resize(std::max<std::size_t>(1, total_tw)))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    for (std::size_t s = 0; s < m_stage_count; ++s)
    {
      const std::size_t r = m_stages[s].radix;
      const std::size_t l = m_stages[s].sub_len;
      const std::size_t off = m_stages[s].tw_offset;
      const double base_angle = -TWO_PI<double> / static_cast<double>(r * l);
      // Planar by butterfly leg `p` so SIMD Stockham stages load `tw[off + (p - 1)*l + k]` unit-stride over `k`.
      for (std::size_t p = 1; p < r; ++p)
      {
        for (std::size_t k = 0; k < l; ++k)
        {
          const auto sc = cx::sincos_double(base_angle * static_cast<double>(k * p));
          m_twiddles[off + (p - 1) * l + k] = {static_cast<T>(sc.cos), static_cast<T>(sc.sin)};
        }
      }
    }

    // Stockham ping-pongs between `out` and one N-element buffer; 2*N handles in==out cleanly.
    m_scratch_needed = 2 * n;
    if (!m_scratch.resize(m_scratch_needed))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    m_valid = true;
    return {};
  }

  auto init_bluestein(std::size_t n) noexcept -> result_t<void>
  {
    m_mode = mode_e::bluestein;
    // Bluestein needs *any* cyclic-convolution length M >= 2N - 1; nothing in the
    // chirp construction below requires a power of two. `bluestein_conv_size`
    // weighs the next power of two against the smallest 5-smooth length, which
    // is often far shorter: N = 1400 convolves at M = 2880 rather than 4096,
    // N = 2240 at 4500 rather than 8192.
    const std::size_t conv_m = bluestein_conv_size(2 * n - 1);
    m_bluestein_m = conv_m;

    m_sub_fft = std::make_unique<fft_plan_t<T>>();
    if (!m_sub_fft || !m_sub_fft->configure(conv_m))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    if (!m_chirp.resize(n) || !m_chirp_fft.resize(conv_m))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    // Modular (k^2 mod 2N) prevents large-k^2 floating-point phase catastrophic loss.
    const uint64_t mod_2n = 2ULL * static_cast<uint64_t>(n);
    for (std::size_t k = 0; k < n; ++k)
    {
      const uint64_t kk_mod = (static_cast<uint64_t>(k) * static_cast<uint64_t>(k)) % mod_2n;
      const double angle = -PI<double> * static_cast<double>(kk_mod) / static_cast<double>(n);
      const auto sc = cx::sincos_double(angle);
      m_chirp[k] = {static_cast<T>(sc.cos), static_cast<T>(sc.sin)};
    }

    aligned_buffer_t<std::complex<T>> kernel_time(conv_m, {T{0}, T{0}});
    kernel_time[0] = std::conj(m_chirp[0]);
    for (std::size_t k = 1; k < n; ++k)
    {
      const auto c = std::conj(m_chirp[k]);
      kernel_time[k] = c;
      kernel_time[conv_m - k] = c;
    }

    if (const auto r = m_sub_fft->forward(kernel_time.span(), m_chirp_fft.span(), fft_norm_e::none); !r)
    {
      return r;
    }

    // Pre-divide kernel spectrum by conv_m so runtime execution needs only unscaled forward + inverse.
    const T inv_m = T{1} / static_cast<T>(conv_m);
    for (std::size_t i = 0; i < conv_m; ++i)
    {
      m_chirp_fft[i] *= inv_m;
    }

    // `conv_m` for the convolution buffer, plus whatever the sub-plan needs: a
    // 5-smooth M selects a Stockham sub-plan, which (unlike the power-of-two
    // plans this path used to build) requires 2*M scratch of its own.
    m_scratch_needed = conv_m + m_sub_fft->scratch_size();
    if (!m_scratch.resize(m_scratch_needed))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    m_valid = true;
    return {};
  }

  auto execute_many(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      std::span<std::complex<T>> scratch,
      std::size_t count,
      std::size_t in_stride,
      std::size_t out_stride,
      bool inverse,
      fft_norm_e norm) const noexcept -> result_t<void>
  {
    if (m_n == 0)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (count == 0)
    {
      return {};
    }

    const std::size_t istride = in_stride == 0 ? m_n : in_stride;
    const std::size_t ostride = out_stride == 0 ? m_n : out_stride;
    if (istride < m_n || ostride < m_n)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    // The last transform needs only its own length past its start, not a whole
    // stride, so a tightly fitting buffer is accepted.
    if (in.size() < (count - 1) * istride + m_n || out.size() < (count - 1) * ostride + m_n)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    for (std::size_t t = 0; t < count; ++t)
    {
      const auto res = execute(in.subspan(t * istride, m_n), out.subspan(t * ostride, m_n), scratch, inverse, norm);
      if (!res)
      {
        return res;
      }
    }
    return {};
  }

  auto execute(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      std::span<std::complex<T>> scratch,
      bool is_inverse,
      fft_norm_e norm) const noexcept -> result_t<void>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (in.size() < m_n || out.size() < m_n || scratch.size() < m_scratch_needed)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    switch (m_mode)
    {
    case mode_e::trivial:
      out[0] = in[0];
      return {};
    case mode_e::pow2:
      exec_pow2(in, out.subspan(0, m_n), is_inverse);
      break;
    case mode_e::stockham_235:
      exec_stockham(in, out.subspan(0, m_n), scratch, is_inverse);
      break;
    case mode_e::bluestein:
      if (const auto r = exec_bluestein(in, out.subspan(0, m_n), scratch.subspan(0, m_scratch_needed), is_inverse); !r)
      {
        return r;
      }
      break;
    }

    const T scale = detail::fft_scale_factor<T>(m_n, is_inverse, norm);
    if (scale != T{1})
    {
      if constexpr (std::is_same_v<T, float>)
      {
        simd::complex_scale(out.subspan(0, m_n), scale, out.subspan(0, m_n));
      }
      else
      {
        for (std::size_t i = 0; i < m_n; ++i)
        {
          out[i] *= scale;
        }
      }
    }
    return {};
  }

  auto exec_pow2(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      bool is_inverse) const noexcept -> void
  {
    if constexpr (std::is_same_v<T, float>)
    {
      // Out-of-place: fuse the reorder into the twiddle-free radix-4 pass so no
      // scalar gather pass runs over the transform at all.
      if (m_n >= 4 && in.data() != out.data())
      {
        simd::fft_bitrev_radix4(in.data(), out.data(), m_bitrev4.data(), m_n, is_inverse);
        exec_pow2_stages(out, is_inverse);
        return;
      }
    }

    if (in.data() == out.data())
    {
      for (std::size_t i = 0; i < m_n; ++i)
      {
        const std::size_t r = m_bitrev[i];
        if (i < r)
        {
          std::swap(out[i], out[r]);
        }
      }
    }
    else
    {
      for (std::size_t i = 0; i < m_n; ++i)
      {
        out[i] = in[m_bitrev[i]];
      }
    }

    if constexpr (std::is_same_v<T, float>)
    {
      if (m_n >= 4)
      {
        simd::fft_radix4_first_pass(out.data(), m_n, is_inverse);
        exec_pow2_stages(out, is_inverse);
        return;
      }
    }

    std::size_t offset = 0;
    for (std::size_t half_m = 1; half_m < m_n; half_m <<= 1)
    {
      const std::size_t m = half_m << 1;
      for (std::size_t base = 0; base < m_n; base += m)
      {
        for (std::size_t j = 0; j < half_m; ++j)
        {
          const auto u = out[base + j];
          const auto v = out[base + half_m + j];
          const auto w = m_twiddles[offset + j];
          const std::complex<T> t = !is_inverse
                                        ? std::complex<T>{v.real() * w.real() - v.imag() * w.imag(),
                                                          v.real() * w.imag() + v.imag() * w.real()}
                                        : std::complex<T>{v.real() * w.real() + v.imag() * w.imag(),
                                                          v.imag() * w.real() - v.real() * w.imag()};
          out[base + j] = u + t;
          out[base + half_m + j] = u - t;
        }
      }
      offset += half_m;
    }
  }

  // Radix-4 (plus a trailing radix-2 when log2(N) is odd) stages after the first
  // twiddle-free pass has already placed the data in natural order.
  //
  // Every stage whose butterfly groups fit inside one cache-resident block is run
  // block-major: a block is loaded once and pushed through all of them, instead of
  // streaming the whole transform once per stage. Past L1 that is what the flat
  // ladder is limited by - it reads and writes N complex per stage - so folding
  // the near stages into a single pass cuts total traffic by close to half on
  // multi-megabyte transforms. The twiddle slices depend only on the stage, not
  // on the block, so no extra tables are needed.
  auto exec_pow2_stages(std::span<std::complex<T>> out, bool is_inverse) const noexcept -> void
  {
    std::size_t offset = 3;
    std::size_t half_m = 4;

    const std::size_t block = std::min(m_n, BLOCK_ELEMS);
    if (block < m_n && 16 * 4 <= block)
    {
      for (std::size_t base = 0; base < m_n; base += block)
      {
        std::size_t off = offset;
        std::size_t hm = half_m;
        while (4 * hm <= block)
        {
          simd::fft_radix4_stage(
              out.data() + base,
              m_twiddles.data() + off,
              m_twiddles.data() + off + hm,
              block,
              hm,
              is_inverse);
          off += 3 * hm;
          hm <<= 2;
        }
      }
      while (4 * half_m <= block)
      {
        offset += 3 * half_m;
        half_m <<= 2;
      }
    }

    // With a radix-8 final stage the ladder stops one factor of 4 short, so the
    // last factor of 8 is a single pass rather than a radix-4 plus a radix-2.
    const std::size_t radix4_limit = m_radix8_len != 0 ? m_n / 8 : m_n;
    while (4 * half_m <= radix4_limit)
    {
      simd::fft_radix4_stage(
          out.data(),
          m_twiddles.data() + offset,
          m_twiddles.data() + offset + half_m,
          m_n,
          half_m,
          is_inverse);
      offset += 3 * half_m;
      half_m <<= 2;
    }
    // The radix-8 stage is taken only when the ladder actually landed on n/8.
    // Checking rather than assuming means an unexpected stage chain -- from the
    // block-major staging above, say -- falls back to the radix-2 tail and
    // stays correct instead of transforming the wrong length.
    if (m_radix8_len == half_m && 8 * half_m == m_n)
    {
      simd::fft_radix8_stage(out.data(), m_tw8.data(), m_n, half_m, is_inverse);
    }
    else if (half_m < m_n)
    {
      // Measured opportunity, not yet taken: this trailing radix-2 stage is a
      // full pass over the array that buys only a factor of two, and it is why
      // every length with an odd log2 sits below its neighbours.
      //
      //   N        256     512    1024    2048    4096
      //   passes     4       5       5       6       6
      //   ns/point 1.263   1.961   1.463   1.648   2.071
      //
      // N = 512 spends five passes on 512 points where N = 1024 spends five on
      // 1024, so it costs 3.1x N = 256 for 2x the work. The stage itself is not
      // the problem -- it is fully vectorized on every ISA -- the position is: a
      // radix-8 final stage would fold this and the preceding radix-4 into one
      // pass, taking N = 512 from five passes to four, worth about 1.25x on
      // half of all power-of-two lengths. That needs a new kernel in each of
      // the five target files and a seven-table twiddle layout, so it is
      // deliberately left here rather than half-done.
      simd::fft_radix2_stage(out.data(), m_twiddles.data() + offset, m_n, half_m, is_inverse);
    }
  }

  SIG_ALWAYS_INLINE static auto tw_mul(std::complex<T> v, std::complex<T> w, bool is_inverse) noexcept -> std::complex<T>
  {
    if (!is_inverse)
    {
      return {v.real() * w.real() - v.imag() * w.imag(), v.real() * w.imag() + v.imag() * w.real()};
    }
    return {v.real() * w.real() + v.imag() * w.imag(), v.imag() * w.real() - v.real() * w.imag()};
  }

  auto exec_stockham(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      std::span<std::complex<T>> scratch,
      bool is_inverse) const noexcept -> void
  {
    std::complex<T>* buf_a = scratch.data();
    std::complex<T>* buf_b = scratch.data() + m_n;

    // Choose initial ping-pong destinations so the final stage lands directly in `out`.
    const bool odd_stages = (m_stage_count & 1U) != 0U;
    std::complex<T>* dst0 = odd_stages ? out.data() : buf_a;
    if (in.data() == out.data() && odd_stages)
    {
      std::copy_n(in.data(), m_n, buf_b);
      in = {buf_b, m_n};
    }

    const T sgn = is_inverse ? T{1} : T{-1};
    // Constants for radix-3 and radix-5 butterflies.
    constexpr T SIN_120 = T{0.86602540378443864676}; // sqrt(3)/2
    constexpr T C5_1 = T{0.30901699437494742410};    // cos(2*pi/5)
    constexpr T C5_2 = T{-0.80901699437494742410};   // cos(4*pi/5)
    constexpr T S5_1 = T{0.95105651629515357212};    // sin(2*pi/5)
    constexpr T S5_2 = T{0.58778525229247312917};    // sin(4*pi/5)

    const std::complex<T>* src = in.data();
    std::complex<T>* dst = dst0;

    for (std::size_t s = 0; s < m_stage_count; ++s)
    {
      const auto& st = m_stages[s];
      const std::size_t r = st.radix;
      const std::size_t l = st.sub_len;
      const std::size_t m_next = st.next_stride;
      const std::size_t rl = r * l;
      const std::complex<T>* tw = m_twiddles.data() + st.tw_offset;

      if constexpr (std::is_same_v<T, float>)
      {
        // `l == 1` has unit twiddles throughout, so it vectorizes across the
        // butterfly groups rather than along the (length-1) sub-transform.
        if (l == 1)
        {
          simd::fft_stockham_l1(src, dst, r, m_next, is_inverse);
        }
        else
        {
          simd::fft_stockham_stage(src, dst, tw, r, l, m_next, is_inverse);
        }
      }
      else if (r == 2)
      {
        const std::complex<T>* tw1 = tw;
        for (std::size_t q = 0; q < m_next; ++q)
        {
          for (std::size_t k = 0; k < l; ++k)
          {
            const auto z0 = src[k + l * q];
            const auto z1 = (k == 0) ? src[k + l * (q + m_next)] : tw_mul(src[k + l * (q + m_next)], tw1[k], is_inverse);
            dst[k + rl * q] = z0 + z1;
            dst[k + l + rl * q] = z0 - z1;
          }
        }
      }
      else if (r == 4)
      {
        const std::complex<T>* tw1 = tw;
        const std::complex<T>* tw2 = tw + l;
        const std::complex<T>* tw3 = tw + 2 * l;
        for (std::size_t q = 0; q < m_next; ++q)
        {
          for (std::size_t k = 0; k < l; ++k)
          {
            const auto z0 = src[k + l * q];
            std::complex<T> z1 = src[k + l * (q + m_next)];
            std::complex<T> z2 = src[k + l * (q + 2 * m_next)];
            std::complex<T> z3 = src[k + l * (q + 3 * m_next)];
            if (k != 0)
            {
              z1 = tw_mul(z1, tw1[k], is_inverse);
              z2 = tw_mul(z2, tw2[k], is_inverse);
              z3 = tw_mul(z3, tw3[k], is_inverse);
            }
            const auto a0 = z0 + z2;
            const auto a1 = z0 - z2;
            const auto a2 = z1 + z3;
            const auto d13 = z1 - z3;
            const std::complex<T> t3{-sgn * d13.imag(), sgn * d13.real()};

            dst[k + 0 * l + rl * q] = a0 + a2;
            dst[k + 1 * l + rl * q] = a1 + t3;
            dst[k + 2 * l + rl * q] = a0 - a2;
            dst[k + 3 * l + rl * q] = a1 - t3;
          }
        }
      }
      else if (r == 3)
      {
        const std::complex<T>* tw1 = tw;
        const std::complex<T>* tw2 = tw + l;
        for (std::size_t q = 0; q < m_next; ++q)
        {
          for (std::size_t k = 0; k < l; ++k)
          {
            const auto z0 = src[k + l * q];
            std::complex<T> z1 = src[k + l * (q + m_next)];
            std::complex<T> z2 = src[k + l * (q + 2 * m_next)];
            if (k != 0)
            {
              z1 = tw_mul(z1, tw1[k], is_inverse);
              z2 = tw_mul(z2, tw2[k], is_inverse);
            }
            const auto s12 = z1 + z2;
            const auto d12 = z1 - z2;
            const auto center = z0 - T{0.5} * s12;
            const std::complex<T> rot{-sgn * SIN_120 * d12.imag(), sgn * SIN_120 * d12.real()};

            dst[k + 0 * l + rl * q] = z0 + s12;
            dst[k + 1 * l + rl * q] = center + rot;
            dst[k + 2 * l + rl * q] = center - rot;
          }
        }
      }
      else if (r == 5)
      {
        const std::complex<T>* tw1 = tw;
        const std::complex<T>* tw2 = tw + l;
        const std::complex<T>* tw3 = tw + 2 * l;
        const std::complex<T>* tw4 = tw + 3 * l;
        for (std::size_t q = 0; q < m_next; ++q)
        {
          for (std::size_t k = 0; k < l; ++k)
          {
            const auto z0 = src[k + l * q];
            std::complex<T> z1 = src[k + l * (q + 1 * m_next)];
            std::complex<T> z2 = src[k + l * (q + 2 * m_next)];
            std::complex<T> z3 = src[k + l * (q + 3 * m_next)];
            std::complex<T> z4 = src[k + l * (q + 4 * m_next)];
            if (k != 0)
            {
              z1 = tw_mul(z1, tw1[k], is_inverse);
              z2 = tw_mul(z2, tw2[k], is_inverse);
              z3 = tw_mul(z3, tw3[k], is_inverse);
              z4 = tw_mul(z4, tw4[k], is_inverse);
            }
            const auto s14 = z1 + z4;
            const auto s23 = z2 + z3;
            const auto d14 = z1 - z4;
            const auto d23 = z2 - z3;

            const auto r1 = z0 + C5_1 * s14 + C5_2 * s23;
            const auto r2 = z0 + C5_2 * s14 + C5_1 * s23;
            const auto q1_raw = S5_1 * d14 + S5_2 * d23;
            const auto q2_raw = S5_2 * d14 - S5_1 * d23;
            const std::complex<T> q1{-sgn * q1_raw.imag(), sgn * q1_raw.real()};
            const std::complex<T> q2{-sgn * q2_raw.imag(), sgn * q2_raw.real()};

            dst[k + 0 * l + rl * q] = z0 + s14 + s23;
            dst[k + 1 * l + rl * q] = r1 + q1;
            dst[k + 2 * l + rl * q] = r2 + q2;
            dst[k + 3 * l + rl * q] = r2 - q2;
            dst[k + 4 * l + rl * q] = r1 - q1;
          }
        }
      }
      else
      {
        // Odd radices 7, 11 and 13 share one symmetric butterfly: pairing leg j
        // with leg r - j turns the r^2 complex products into (r-1)/2 sums and
        // differences scaled by cos/sin(2*pi*j*u/r), built once per stage here
        // rather than per butterfly. The float path uses the compile-time
        // version of this in src/simd/target_table.hpp.
        constexpr std::size_t MAX_HALF = (MAX_ODD_RADIX - 1) / 2;
        const std::size_t h = (r - 1) / 2;
        std::array<T, MAX_HALF> cs{};
        std::array<T, MAX_HALF> sn{};
        for (std::size_t m = 1; m <= h; ++m)
        {
          const auto sc = cx::sincos_double(
              TWO_PI<double> * static_cast<double>(m) / static_cast<double>(r));
          cs[m - 1] = static_cast<T>(sc.cos);
          sn[m - 1] = static_cast<T>(sc.sin);
        }

        for (std::size_t q = 0; q < m_next; ++q)
        {
          for (std::size_t k = 0; k < l; ++k)
          {
            std::array<std::complex<T>, MAX_ODD_RADIX> z{};
            z[0] = src[k + l * q];
            for (std::size_t j = 1; j < r; ++j)
            {
              const auto v = src[k + l * (q + j * m_next)];
              z[j] = (k == 0) ? v : tw_mul(v, tw[(j - 1) * l + k], is_inverse);
            }

            std::array<std::complex<T>, MAX_HALF + 1> sum{};
            std::array<std::complex<T>, MAX_HALF + 1> dif{};
            auto total = z[0];
            for (std::size_t j = 1; j <= h; ++j)
            {
              sum[j] = z[j] + z[r - j];
              dif[j] = z[j] - z[r - j];
              total += sum[j];
            }
            dst[k + rl * q] = total;

            for (std::size_t u = 1; u <= h; ++u)
            {
              auto acc = z[0];
              std::complex<T> q_raw{T{0}, T{0}};
              for (std::size_t j = 1; j <= h; ++j)
              {
                const std::size_t mm = (j * u) % r;
                const bool lower = (2 * mm) < r;
                const std::size_t idx = (lower ? mm : r - mm) - 1;
                acc += cs[idx] * sum[j];
                q_raw += (lower ? sn[idx] : -sn[idx]) * dif[j];
              }
              const std::complex<T> rot{-sgn * q_raw.imag(), sgn * q_raw.real()};
              dst[k + u * l + rl * q] = acc + rot;
              dst[k + (r - u) * l + rl * q] = acc - rot;
            }
          }
        }
      }

      src = dst;
      const bool next_is_last = (s + 2 == m_stage_count);
      if (next_is_last)
      {
        dst = out.data();
      }
      else
      {
        dst = (src == buf_a) ? buf_b : buf_a;
      }
    }
  }

  // `work` is the plan's full scratch: `m_bluestein_m` convolution elements
  // followed by the sub-plan's own scratch requirement. The sub-plan is only a
  // power-of-two (and so scratch-free) when `m_bluestein_m` happens to be one,
  // so its scratch has to be handed in explicitly -- passing an empty span here
  // makes the sub-transform fail its size check and leave `work` untouched,
  // which turns into silently wrong output rather than an error.
  auto exec_bluestein(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      std::span<std::complex<T>> work,
      bool is_inverse) const noexcept -> result_t<void>
  {
    const auto conv = work.first(m_bluestein_m);
    const auto sub_scratch = work.subspan(m_bluestein_m);

    // Inverse DFT via conj(DFT(conj(x))): keeps one pre-transformed forward chirp spectrum.
    if constexpr (std::is_same_v<T, float>)
    {
      if (!is_inverse)
      {
        simd::complex_mul(in.first(m_n), m_chirp.span(), conv.first(m_n));
      }
      else
      {
        simd::complex_conj_mul(m_chirp.span(), in.first(m_n), conv.first(m_n));
      }
    }
    else
    {
      for (std::size_t k = 0; k < m_n; ++k)
      {
        const auto x = is_inverse ? std::conj(in[k]) : in[k];
        conv[k] = x * m_chirp[k];
      }
    }
    std::fill(conv.begin() + static_cast<std::ptrdiff_t>(m_n), conv.end(), std::complex<T>{T{0}, T{0}});

    if (const auto r = m_sub_fft->forward(conv, conv, sub_scratch, fft_norm_e::none); !r)
    {
      return r;
    }

    if constexpr (std::is_same_v<T, float>)
    {
      simd::complex_mul(conv, m_chirp_fft.span(), conv);
    }
    else
    {
      for (std::size_t i = 0; i < m_bluestein_m; ++i)
      {
        conv[i] *= m_chirp_fft[i];
      }
    }

    if (const auto r = m_sub_fft->inverse(conv, conv, sub_scratch, fft_norm_e::none); !r)
    {
      return r;
    }

    if constexpr (std::is_same_v<T, float>)
    {
      if (!is_inverse)
      {
        simd::complex_mul(conv.first(m_n), m_chirp.span(), out.first(m_n));
      }
      else
      {
        for (std::size_t k = 0; k < m_n; ++k)
        {
          out[k] = std::conj(conv[k] * m_chirp[k]);
        }
      }
    }
    else
    {
      for (std::size_t k = 0; k < m_n; ++k)
      {
        const auto y = conv[k] * m_chirp[k];
        out[k] = is_inverse ? std::conj(y) : y;
      }
    }
    return {};
  }

  std::size_t m_n = 0;
  std::size_t m_scratch_needed = 0;
  mode_e m_mode = mode_e::trivial;
  bool m_valid = false;

  aligned_buffer_t<uint32_t> m_bitrev;
  aligned_buffer_t<uint32_t> m_bitrev4;
  aligned_buffer_t<std::complex<T>> m_twiddles;

  std::array<stockham_stage_t, 32> m_stages{};
  aligned_buffer_t<std::complex<T>> m_tw8;
  std::size_t m_radix8_len = 0;
  std::size_t m_stage_count = 0;

  std::size_t m_bluestein_m = 0;
  std::unique_ptr<fft_plan_t<T>> m_sub_fft;
  aligned_buffer_t<std::complex<T>> m_chirp;
  aligned_buffer_t<std::complex<T>> m_chirp_fft;

  aligned_buffer_t<std::complex<T>> m_scratch;
};

#endif // SIG_HOSTED

} // namespace sig
