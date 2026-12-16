// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <bit>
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
#include "sig/fft/fft_dit.hpp"
#include "sig/fft/fft_small.hpp"
#include "sig/fft/fft_util.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

#if SIG_HOSTED

namespace detail
{
// Declared here, defined only by tools/tune_headroom.cpp: it builds a plan on
// a route of its choosing, to measure how far the planner's choice is from the
// fastest one. Not part of the API.
template <class Plan>
struct fft_plan_probe;
} // namespace detail

// Arbitrary-length complex FFT plan without global state or planner locks.
//
// Short lengths first try a kernel of their own (sig/fft/fft_small.hpp): one
// straight-line function per length, every twiddle a constant and every value
// in a register, for most lengths to 60 on the vector targets
// (fft_small::covers) and to 24 in scalar code (fft_small::covers_scalar: the
// scalar target and SSE4.1, and other types than float and double). A target
// without one for the length runs the strategy below that the plan also
// prepares.
//
// Execution strategies, selected at construction (the first two for float and
// double only):
// 0. Two passes of codelets (N = N1 * N2 up to 1280 with both from 4 to 19 or
//    23, or one of the fixed splits, simd::detail::TWOPASS_FIXED): an
//    N1-point codelet down each column with the twiddles, then an N2-point
//    codelet along each row, every value in a register from load to store
//    (src/simd/fft_twopass_simd.hpp). Powers of two still need no scratch.
// 0b. Direct DFT (N up to 100 with a prime factor above 13, no split and no
//    short kernel, at lengths the target's simd::fft_direct_pays allows):
//    a matrix-vector product over the paired inputs x_j +- x_(N-j)
//    (src/simd/fft_direct_simd.hpp).
// 1. Decimation in time (N divisible by 4, other factors 2, 3, 5, 7, 11, 13,
//    and primes up to fft_dit::MAX_PRIME_RADIX by a runtime-radix stage):
//    a digit-reversing radix-4 or radix-8 first pass, the odd-radix stages,
//    then radix-8 stages (sig/fft/fft_dit.hpp). Powers of two need 0 scratch
//    elements, so even a `const fft_plan_t<T>` runs concurrently across
//    threads with no external workspace; other lengths need N, and only use
//    it in place.
// 1b. Four steps (float powers of two from FOURSTEP_MIN_N, and any length
//    the DIT or Stockham path takes once simd::fft_prefers_fourstep says the
//    array has outgrown the cache: on ARM only): N = N1 * N2, N1-point
//    transforms down the columns a block of columns at a time, the twiddles,
//    then N2-point transforms along the rows, each pass one read and one
//    write of the data instead of one per radix stage. Needs
//    staged_scratch_size(); with less, it runs the DIT or Stockham tables it
//    also builds, and a power of two still needs no scratch.
// 2. Remaining factorable lengths (odd, or twice odd, over the same primes,
//    a prime above 13 only when the rest of N is at least 4), and those the
//    target runs faster this way (simd::fft_prefers_stockham): auto-sorting
//    Stockham mixed-radix stages with unit-stride inner loops.
// 3. Any other length: exact modular-(2N) Bluestein chirp-z, a cyclic
//    convolution of length M >= 2N - 1 chosen by cost (fft_util.hpp).
template <real_sample_c T = float>
class fft_plan_t
{
public:
  fft_plan_t() noexcept = default;

  explicit fft_plan_t(std::size_t n) noexcept
  {
    sig::detail::check_constructor_settings(configure(n));
  }

  fft_plan_t(fft_plan_t&&) noexcept = default;
  auto operator=(fft_plan_t&&) noexcept -> fft_plan_t& = default;
  fft_plan_t(const fft_plan_t&) = delete;
  auto operator=(const fft_plan_t&) -> fft_plan_t& = delete;

  [[nodiscard]] auto configure(std::size_t n) noexcept -> result_t<void>
  {
    m_valid = false;
    m_small = false;
    m_n = 0;
    m_scratch_needed = 0;
    m_stage_len = 0;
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

    // Float and double take the active target's kernel (covers_scalar is a
    // subset of covers, and a target without a kernel for n says so); other
    // types run the portable kernels, exactly where covers_scalar says.
    // forward() and inverse() try it before execute(), whose prologue alone
    // made a 2-point transform take 1.4x as long, and call the kernel looked up
    // here while the active target is the one it came from: through the
    // dispatcher, 2 to 8 points took 1.3-3x as long.
    m_small = (std::is_same_v<T, float> || std::is_same_v<T, double>) ? detail::fft_small::covers(n)
                                                                      : detail::fft_small::covers_scalar(n);
    m_small_kernel = nullptr;
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
    {
      if (m_small)
      {
        m_small_epoch = simd::arch_epoch();
        m_small_kernel = simd::fft_small_kernel(n, T{});
      }
    }

    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
    {
      if (n <= TWOPASS_MAX_N)
      {
        if (const auto split = simd::fft_twopass_split(n, T{}); split[0] != 0)
        {
          return init_twopass(split[0], split[1]);
        }
      }
    }

    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
    {
      if (direct_takes(n))
      {
        return init_direct(n);
      }
    }

    if constexpr (std::is_same_v<T, float>)
    {
      if (FOURSTEP_MIN_N != 0 && n >= FOURSTEP_MIN_N && (n & (n - 1)) == 0)
      {
        const std::size_t n1 = std::size_t{1} << (static_cast<unsigned>(std::bit_width(n) - 1) / 2);
        return init_fourstep(n1, n / n1);
      }
    }

    const bool dit_ok = detail::fft_dit::make_layout(n).first_radix != 0;
    bool stockham = false;
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
    {
      stockham = dit_ok && stockham_covers(n) && simd::fft_prefers_stockham(n, T{});
      // A long length with a codelet factor: its column pass across
      // columns, then whole rows (simd::fft_colpass_split; x86).
      if (const std::size_t n1 = simd::fft_colpass_split(n, T{});
          n1 != 0 && (dit_ok || stockham_covers(n)) &&
          (stockham_covers(n / n1) || detail::fft_dit::make_layout(n / n1).first_radix != 0) &&
          init_fourstep(n1, n / n1, true))
      {
        return {};
      }
      // A long array runs faster in four steps once the passes over the
      // whole of it spill the cache (simd::fft_prefers_fourstep).
      if ((dit_ok || stockham_covers(n)) && simd::fft_prefers_fourstep(n, !dit_ok || stockham, T{}))
      {
        if (const std::size_t n1 = fourstep_split(n); n1 != 0 && init_fourstep(n1, n / n1))
        {
          return {};
        }
      }
    }

    if (dit_ok && !stockham)
    {
      return init_dit(n);
    }

    if (stockham_covers(n))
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

  // Scratch that also lets a transform into a misaligned `out` run at full
  // speed: `scratch_size()` plus room for one aligned staging copy of the
  // output. Equal to `scratch_size()` where staging does not pay (short
  // transforms, and Stockham and Bluestein plans, whose passes run in scratch).
  // The plan's own `forward`/`inverse` always have this much.
  [[nodiscard]] auto staged_scratch_size() const noexcept -> std::size_t
  {
    return m_scratch_needed + m_stage_len;
  }

  // Single-thread / per-thread plan execution using pre-allocated internal scratch (0 heap allocs).
  auto forward(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      fft_norm_e norm = fft_norm_e::backward) noexcept -> result_t<void>
  {
    if (m_small && in.size() >= m_n && out.size() >= m_n && run_small(in.data(), out.data(), false))
    {
      apply_scale(out, false, norm);
      return {};
    }
    return execute(in, out, m_scratch.span(), false, norm);
  }

  auto inverse(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      fft_norm_e norm = fft_norm_e::backward) noexcept -> result_t<void>
  {
    if (m_small && in.size() >= m_n && out.size() >= m_n && run_small(in.data(), out.data(), true))
    {
      apply_scale(out, true, norm);
      return {};
    }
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
  template <class>
  friend struct detail::fft_plan_probe;

  enum class mode_e : uint8_t
  {
    trivial = 0,
    dit,
    stockham_235,
    bluestein,
    twopass,
    direct,
    fourstep,
  };

  // Longest length the direct path takes (src/simd/fft_direct_simd.hpp), and
  // the multiple its table rows are padded to: two of the widest vectors.
  static constexpr std::size_t DIRECT_MAX_N = 100;
  static constexpr std::size_t DIRECT_PAD = 16;

  // Longest length the two-pass path takes (src/simd/fft_twopass_simd.hpp).
  static constexpr std::size_t TWOPASS_MAX_N = 1280;

  // Shortest power of two the planner runs in four steps (float), or 0 for
  // never. See init_fourstep for what was measured.
#if defined(__aarch64__) || defined(_M_ARM64)
  static constexpr std::size_t FOURSTEP_MIN_N = 32768;
#else
  static constexpr std::size_t FOURSTEP_MIN_N = 0;
#endif
  // Columns (and rows) a four-step pass takes at a time, the split of a
  // twiddle exponent into a high and a low part of FOURSTEP_LOW values, and
  // the padding between the block's columns. Unpadded, the block's columns
  // lay a power of two apart (2 KB at 65536 points) in the same few cache
  // sets, and gathering into them and scattering out of them evicted each
  // other. Padded by 8 values (one 64-byte line), on a Cortex-A53 at 2 GHz,
  // median of 6 launches: 65536 points 71.2 to 63.5 ns a point, 262144 88.8
  // to 72.6, 1M 119.4 to 91.5. With the padding, 8 columns at a time came out
  // level with or ahead of 16 (16: 65.1, 76.3, 93.7), and the block fits the
  // A53's 32 KB L1 where 16 columns filled it.
  static constexpr std::size_t FOURSTEP_K = 8;
  static constexpr std::size_t FOURSTEP_LOW = 16;
  static constexpr std::size_t FOURSTEP_PAD = 8;
  // The column pass's twiddle split (init_fourstep) and group width.
  static constexpr unsigned COLPASS_LO_BITS = 10;
  static constexpr std::size_t COLPASS_G = 8;

  // Shortest DIT length that stages a misaligned `out` (see init_dit), and the
  // extra elements that let the staging copy start on a 64-byte boundary
  // wherever the scratch span starts.
  static constexpr std::size_t STAGE_MIN_N = 512;
  static constexpr std::size_t STAGE_PAD = SIMD_ALIGN_BYTES / sizeof(std::complex<T>);

  // Largest radix any Stockham stage can be.
  static constexpr std::size_t MAX_ODD_RADIX = detail::fft_dit::MAX_PRIME_RADIX;

  // The Stockham stages factor n: over FFT_STAGE_RADICES, plus primes up to
  // MAX_PRIME_RADIX by the runtime butterfly when the rest of n is at least 4,
  // so each of those stages runs at a sub-length a vector fills. Below that
  // (N = P, 2P, 3P) it would run scalar, and a scalar O(P^2) butterfly loses
  // to Bluestein from P = 17 up.
  [[nodiscard]] static constexpr auto stockham_covers(std::size_t n) noexcept -> bool
  {
    std::size_t rest = n;
    for (const std::size_t p : FFT_STAGE_RADICES)
    {
      while (rest % p == 0)
      {
        rest /= p;
      }
    }
    std::size_t primes = 1;
    detail::fft_dit::take_prime_radices(rest, [&](unsigned p) noexcept { primes *= p; });
    return rest == 1 && (primes == 1 || n / primes >= 4);
  }

  struct stockham_stage_t
  {
    uint8_t radix = 2;
    std::size_t sub_len = 1;     // L before this stage
    std::size_t next_stride = 1; // M_next = N / (radix * L)
    std::size_t tw_offset = 0;   // offset into m_twiddles (size (radix - 1) * L)
  };

  auto init_dit(std::size_t n) noexcept -> result_t<void>
  {
    m_mode = mode_e::dit;
    // The first pass's destination table is 32-bit: every entry is below n.
    if (static_cast<uint64_t>(n) > (uint64_t{1} << 32))
    {
      return std::unexpected(error_e::invalid_size);
    }
    m_dit = detail::fft_dit::make_layout(n);
    // Only an in-place transform of a length that is not a power of two uses
    // scratch: its digit reversal is not an involution, so it cannot be done
    // by swapping, and the input is copied aside first.
    m_scratch_needed = m_dit.pow2 ? 0 : n;
    // Every radix pass reads and writes `out`. When `out` is not 64-byte
    // aligned, vector loads and stores in those passes straddle cache lines,
    // which cost 15-40% (AVX2, 8- and 16-byte offsets alike; a misaligned
    // input, read once, costs ~4%). So the plan keeps room to run the passes
    // in an aligned buffer and copy the result out once. The staged transform
    // then costs the aligned one plus that copy, which measured 3-16% faster
    // than running in place on the misaligned `out` from N = 512 up and was
    // never slower; below 512 there is nothing to win. Trying instead to have
    // the last pass write to `out` directly was slower than either: its
    // misaligned stores land on lines not yet in cache.
    m_stage_len = n >= STAGE_MIN_N ? n + STAGE_PAD : 0;
    const std::size_t groups = n / m_dit.first_radix;
    if (!m_first_dest.resize(std::max<std::size_t>(1, groups)) ||
        !m_tw_dit.resize(std::max<std::size_t>(1, m_dit.tw_size)) ||
        !m_scratch.resize(m_scratch_needed + m_stage_len))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    detail::fft_dit::fill_first_dest(m_first_dest.data(), m_dit);
    detail::fft_dit::fill_twiddles(m_tw_dit.data(), m_dit);
    m_valid = true;
    return {};
  }

  // Lengths up to 100 with a prime factor above 13 and no short kernel (the
  // two-pass split, tried first, takes the rest of them): measured on AVX2
  // against the Bluestein and prime-radix paths they replace, the direct DFT
  // was 1.2-4x faster in double at every such length, and 1.5-3x ahead of
  // FFTW. In float it was 1.03-2.2x faster at the odd ones; at the even ones
  // the prime-radix stage's other half costs less than doubling h does. How
  // far that holds depends on the target: see simd::fft_direct_pays.
  [[nodiscard]] static auto direct_takes(std::size_t n) noexcept -> bool
  {
    // A length fft_small covers but the active target has no kernel for
    // (19 and 23 on SSE4.1, 2 x 17 and 2 x 19 in double) would otherwise go to
    // Bluestein, which ran 1.4-2.7x slower there.
    if (n < 3 || n > DIRECT_MAX_N || simd::fft_small_kernel(n, T{}) != nullptr || !simd::fft_direct_pays(n, T{}))
    {
      return false;
    }
    std::size_t rest = n;
    std::size_t largest = 1;
    for (std::size_t p = 2; p * p <= rest; ++p)
    {
      while (rest % p == 0)
      {
        largest = p;
        rest /= p;
      }
    }
    largest = std::max(largest, rest);
    return largest > 13;
  }

  // The DFT as a matrix-vector product: cos and sin tables, no scratch.
  auto init_direct(std::size_t n) noexcept -> result_t<void>
  {
    m_mode = mode_e::direct;
    const std::size_t h = (n - 1) / 2;
    m_direct_hp = (h + DIRECT_PAD - 1) / DIRECT_PAD * DIRECT_PAD;
    if (!m_tw_tp.resize(2 * h * m_direct_hp))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    T* c = m_tw_tp.data();
    T* s = c + h * m_direct_hp;
    for (std::size_t j = 0; j < h; ++j)
    {
      for (std::size_t k = 0; k < m_direct_hp; ++k)
      {
        const double angle = 6.28318530717958647692 * static_cast<double>(((j + 1) * (k + 1)) % n) / static_cast<double>(n);
        const auto sc = cx::sincos_double(angle);
        c[j * m_direct_hp + k] = k < h ? static_cast<T>(sc.cos) : T(0);
        s[j * m_direct_hp + k] = k < h ? static_cast<T>(sc.sin) : T(0);
      }
    }
    m_scratch_needed = 0;
    m_valid = true;
    return {};
  }

  // Two passes of n1- and n2-point codelets, with the n points between them
  // in scratch. A power of two keeps its promise of needing none: out of
  // place, the first pass writes `out` and the second runs on it in place
  // (n1 is a multiple of every target's vector, so its blocks do not
  // overlap); in place with no scratch, the plan runs its DIT tables instead,
  // which it builds for that.
  auto init_twopass(std::size_t n1, std::size_t n2) noexcept -> result_t<void>
  {
    const std::size_t n = n1 * n2;
    const bool pow2 = (n & (n - 1)) == 0;
    if (pow2)
    {
      if (const auto r = init_dit(n); !r)
      {
        return r;
      }
      m_stage_len = 0;
    }
    m_mode = mode_e::twopass;
    m_tp_n1 = n1;
    m_tp_n2 = n2;
    if (!m_tw_tp.resize(4 * n))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    // cos and sin of -2 pi k1 col / n, each twice: see fft_twopass_simd.hpp.
    T* wr = m_tw_tp.data();
    T* wi = m_tw_tp.data() + 2 * n;
    for (std::size_t k1 = 0; k1 < n1; ++k1)
    {
      for (std::size_t col = 0; col < n2; ++col)
      {
        const double angle = -6.28318530717958647692 * static_cast<double>((k1 * col) % n) / static_cast<double>(n);
        const auto sc = cx::sincos_double(angle);
        const std::size_t at = 2 * (k1 * n2 + col);
        wr[at] = wr[at + 1] = static_cast<T>(sc.cos);
        wi[at] = wi[at + 1] = static_cast<T>(sc.sin);
      }
    }
    m_scratch_needed = pow2 ? 0 : n;
    if (!m_scratch.resize(n))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_valid = true;
    return {};
  }

  // Four steps, for long powers of two in float. A DIT transform makes one
  // pass over the data per radix stage, six at N = 65536, and on a
  // Cortex-A53 a 512 KB transform no longer fits in L2: each pass streams
  // from DRAM, at 101 to 118 ns a point against 23 at 4096. Here N = N1 * N2:
  //
  //   pass 1  K columns at a time: gather in[c + N2 r] for r < N1 into a
  //           block, an N1-point transform of each column, times
  //           w_N^(c k1), and write the block back as rows of tmp
  //           (tmp[k1 N2 + c]).
  //   pass 2  K rows of tmp at a time: an N2-point transform of each, written
  //           to out[k1 + N1 k2].
  //
  // The sub-transforms run in a block that stays in L1 and L2, so the data
  // goes through DRAM twice. The twiddle w_N^(c k1), with k1 = a LOW + b, is
  // w_N^(c a LOW) w_N^(c b), each from a table of N2 * N1 / LOW or N2 * LOW
  // values: 64 KB at 65536 rather than the 512 KB of a full table, for one
  // complex multiply more a point. What it costs in accuracy is one
  // rounding: against the DIT path the output differs by 1.7e-7 of its RMS.
  //
  // On the A53 from 32768 points, where three launches each timed it at
  // 1.76-1.81 ms against 1.86-2.22 for DIT; at 16384 the two were level
  // (0.51-0.53 against 0.50-0.58). It runs only where it measured faster:
  // on x86 the DIT transform's data
  // stays in L2 at these lengths and four steps were 2.1x slower at 65536
  // and 3.1x at 262144 (AVX2), and still 2.0x with the padded block.
  // The four-step split, n1 (the column transforms, run first) x n / n1, or
  // 0 if there is none. Both sides must be lengths the Stockham stages cover,
  // so that neither runs Bluestein, and within 4x of each other. Of those:
  // most sides divisible by 4 (they take the faster decimation-in-time
  // path), then nearest the square root, then the side divisible by 4 first,
  // then the longer side first (8192: 128 x 64 2% ahead of 64 x 128).
  // Measured on the Cortex-A53, against every split near the root: 17496 =
  // 2^3 3^7 in double ran 216 x 81 1.56 ms, 108 x 162 1.65, 162 x 108 1.73
  // (decimation in time 1.60); 123552 in float 396 x 312 9.98 ms against
  // 352 x 351 11.30; 75000 200 x 375 6.08 against 300 x 250 6.38.
  [[nodiscard]] static auto fourstep_split(std::size_t n) noexcept -> std::size_t
  {
    const double root = std::sqrt(static_cast<double>(n));
    std::size_t best = 0;
    int best_fours = -1;
    double best_dist = 0.0;
    bool best_first4 = false;
    for (std::size_t n1 = 2; n1 <= n / 2; ++n1)
    {
      if (n % n1 != 0)
      {
        continue;
      }
      const std::size_t n2 = n / n1;
      if (n1 > 4 * n2 || n2 > 4 * n1 || !stockham_covers(n1) || !stockham_covers(n2))
      {
        continue;
      }
      const int fours = static_cast<int>(n1 % 4 == 0) + static_cast<int>(n2 % 4 == 0);
      const double dist = std::abs(std::log(static_cast<double>(n1) / root));
      const bool first4 = n1 % 4 == 0;
      const bool better = best == 0 || fours > best_fours ||
                          (fours == best_fours && (dist < best_dist - 1e-9 ||
                                                   (std::abs(dist - best_dist) <= 1e-9 && (first4 || !best_first4))));
      if (better)
      {
        best = n1;
        best_fours = fours;
        best_dist = dist;
        best_first4 = first4;
      }
    }
    return best;
  }

  // Any split n = n1 n2 with both sides at least 2. Blocks of FOURSTEP_K
  // columns, the last one shorter when K does not divide the side.
  auto init_fourstep(std::size_t n1, std::size_t n2, bool colpass = false) noexcept -> result_t<void>
  {
    const std::size_t n = n1 * n2;
    if (n1 < 2 || n2 < 2)
    {
      return std::unexpected(error_e::invalid_size);
    }
    // The fallback route's tables serve a caller that gives too little
    // scratch, so that a power of two still needs none: DIT where it applies,
    // else Stockham.
    if (detail::fft_dit::make_layout(n).first_radix != 0)
    {
      if (const auto r = init_dit(n); !r)
      {
        return r;
      }
    }
    else if (stockham_covers(n))
    {
      if (const auto r = init_stockham_235(n); !r)
      {
        return r;
      }
    }
    else
    {
      return std::unexpected(error_e::invalid_size);
    }
    m_fs_fallback = m_mode;
    m_valid = false;
    m_mode = mode_e::fourstep;
    m_tp_n1 = n1;
    m_tp_n2 = n2;
    m_sub_fft = std::make_unique<fft_plan_t<T>>();
    if (!m_sub_fft || !m_sub_fft->configure(n1))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_sub_fft2.reset();
    if (n2 != n1)
    {
      m_sub_fft2 = std::make_unique<fft_plan_t<T>>();
      if (!m_sub_fft2 || !m_sub_fft2->configure(n2))
      {
        return std::unexpected(error_e::out_of_memory);
      }
    }
    const auto tw = [n](std::size_t e) noexcept {
      const auto sc = cx::sincos_double(-6.28318530717958647692 * static_cast<double>(e % n) / static_cast<double>(n));
      return std::complex<T>{static_cast<T>(sc.cos), static_cast<T>(sc.sin)};
    };
    m_fs_colpass = colpass;
    if (colpass)
    {
      // simd::fft_colpass's tables: w_N^e = hi[e >> LB] lo[e mod 2^LB], and
      // for each k1 the (cos, cos) then (sin, sin) of w_N^(l k1), l < G.
      constexpr std::size_t G = COLPASS_G;
      const std::size_t nhi = (n >> COLPASS_LO_BITS) + 1;
      constexpr std::size_t nlo = std::size_t{1} << COLPASS_LO_BITS;
      if (n2 < G || !m_tw_fs.resize(nhi + nlo + 2 * n1 * G))
      {
        return std::unexpected(error_e::invalid_size);
      }
      std::complex<T>* t = m_tw_fs.data();
      for (std::size_t i = 0; i < nhi; ++i)
      {
        t[i] = tw(i << COLPASS_LO_BITS);
      }
      for (std::size_t i = 0; i < nlo; ++i)
      {
        t[nhi + i] = tw(i);
      }
      std::complex<T>* wl = t + nhi + nlo;
      for (std::size_t k1 = 0; k1 < n1; ++k1)
      {
        for (std::size_t l = 0; l < G; ++l)
        {
          const std::complex<T> w = tw(l * k1);
          wl[2 * k1 * G + l] = {w.real(), w.real()};
          wl[(2 * k1 + 1) * G + l] = {w.imag(), w.imag()};
        }
      }
      m_stage_len = fourstep_scratch();
      if (!m_scratch.resize(m_scratch_needed + m_stage_len))
      {
        return std::unexpected(error_e::out_of_memory);
      }
      m_valid = true;
      return {};
    }
    const std::size_t high = (n1 + FOURSTEP_LOW - 1) / FOURSTEP_LOW;
    if (!m_tw_fs.resize(n2 * (high + FOURSTEP_LOW)))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    std::complex<T>* hi_tw = m_tw_fs.data();
    std::complex<T>* lo_tw = hi_tw + n2 * high;
    for (std::size_t c = 0; c < n2; ++c)
    {
      for (std::size_t a = 0; a < high; ++a)
      {
        hi_tw[c * high + a] = tw(c * a * FOURSTEP_LOW);
      }
      for (std::size_t b = 0; b < FOURSTEP_LOW; ++b)
      {
        lo_tw[c * FOURSTEP_LOW + b] = tw(c * b);
      }
    }
    // tmp, the block, and the sub-transforms' own scratch (which lets them
    // take their fastest path in place).
    m_stage_len = fourstep_scratch();
    if (!m_scratch.resize(m_scratch_needed + m_stage_len))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_valid = true;
    return {};
  }

  [[nodiscard]] auto fourstep_scratch() const noexcept -> std::size_t
  {
    const std::size_t sub = std::max(m_sub_fft->staged_scratch_size(), m_sub_fft2 ? m_sub_fft2->staged_scratch_size() : 0);
    const std::size_t side = std::max(m_tp_n1, m_tp_n2);
    // tmp, the block, one column out of place (see exec_fourstep), and the
    // sub-transforms' scratch.
    return fourstep_tmp_len() + FOURSTEP_K * (side + FOURSTEP_PAD) + (m_tp_n1 + FOURSTEP_PAD) + std::max(sub, side);
  }

  // The array between the passes. The column pass across columns leaves its
  // rows FOURSTEP_PAD apart: n2 apart, a power of two put every row's
  // stores in one cache set.
  [[nodiscard]] auto fourstep_tmp_len() const noexcept -> std::size_t
  {
    return m_fs_colpass ? m_tp_n1 * (m_tp_n2 + FOURSTEP_PAD) : m_n;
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
    // Pairs of 3s as one radix-9 stage: one pass over the data instead of
    // two, and for a power of three the second stage no longer runs at
    // sub-length 3, narrower than a vector. Not below 28 points, where too few
    // groups fill a vector and a scalar 9-point butterfly costs more than two
    // 3-point ones (N = 18: 0.128 us against 0.089).
    while (n > 27 && (rem % 9) == 0)
    {
      m_stages[m_stage_count++].radix = 9;
      rem /= 9;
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
    // Primes above 13 last, at sub-length N / P >= 4 (stockham_covers), where
    // every vector width vectorizes them along k with no scalar remainder.
    // First, at sub-length 1, groups past the last whole vector would each
    // run a scalar O(P^2) butterfly: N = 485 = 5 * 97 took twice Bluestein's
    // time on AVX2 that way.
    detail::fft_dit::take_prime_radices(
        rem,
        [&](unsigned p) noexcept { m_stages[m_stage_count++].radix = static_cast<uint8_t>(p); });

    std::size_t sub_len = 1;
    std::size_t total_tw = 0;
    for (std::size_t s = 0; s < m_stage_count; ++s)
    {
      const std::size_t r = m_stages[s].radix;
      m_stages[s].sub_len = sub_len;
      m_stages[s].next_stride = n / (r * sub_len);
      m_stages[s].tw_offset = total_tw;
      // A prime radix's butterfly constants follow its twiddles.
      total_tw += (r - 1) * sub_len + detail::fft_dit::prime_const_size(r) / 2;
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
      if (detail::fft_dit::is_prime_radix(r))
      {
        // prime_const_size values of T, as complex<T> pairs.
        detail::fft_dit::fill_prime_consts(reinterpret_cast<T*>(m_twiddles.data() + off + (r - 1) * l), r);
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
    // takes the shortest length the decimation-in-time path runs with its
    // cheaper stages, which is usually far shorter than the next power of two:
    // N = 2039 convolves at M = 4080 rather than 8192.
    const std::size_t conv_m = bluestein_conv_size(2 * n - 1);
    m_bluestein_m = conv_m;

    m_sub_fft = std::make_unique<fft_plan_t<T>>();
    if (!m_sub_fft || !m_sub_fft->configure(conv_m))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    // The convolution's own transforms take the staged path even where a
    // short kernel exists: their output is read at once by full-width vector
    // multiplies, which cannot forward from the kernels' 16-byte stores while
    // those are still in the store buffer. With kernels, N = 23 and 29
    // (convolutions of 48 and 60) measured 10-20% slower.
    m_sub_fft->m_small = false;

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

    // Two `conv_m` buffers for the out-of-place sub-transforms, plus whatever
    // the sub-plan declares it needs, so the plan never depends on which path
    // the sub-plan took.
    m_scratch_needed = 2 * conv_m + m_sub_fft->scratch_size();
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

    if (m_small && run_small(in.data(), out.data(), is_inverse))
    {
      apply_scale(out, is_inverse, norm);
      return {};
    }

    switch (m_mode)
    {
    case mode_e::trivial:
      out[0] = in[0];
      return {};
    case mode_e::dit:
      if (std::complex<T>* stage = staging_for(out.data(), scratch); stage != nullptr)
      {
        exec_dit(in, {stage, m_n}, scratch, is_inverse);
        std::copy_n(stage, m_n, out.data());
      }
      else
      {
        exec_dit(in, out.subspan(0, m_n), scratch, is_inverse);
      }
      break;
    case mode_e::stockham_235:
      exec_stockham(in, out.subspan(0, m_n), scratch, is_inverse);
      break;
    case mode_e::direct:
      if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
      {
        const std::size_t h = (m_n - 1) / 2;
        simd::fft_direct(
            in.data(), out.data(), m_n, m_tw_tp.data(), m_tw_tp.data() + h * m_direct_hp, m_direct_hp, is_inverse);
      }
      break;
    case mode_e::twopass:
      if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
      {
        if (scratch.size() >= m_n)
        {
          simd::fft_twopass(in.data(), out.data(), m_tp_n1, m_tp_n2, m_tw_tp.data(), scratch.data(), is_inverse);
        }
        else if (in.data() != out.data())
        {
          simd::fft_twopass(in.data(), out.data(), m_tp_n1, m_tp_n2, m_tw_tp.data(), out.data(), is_inverse);
        }
        else
        {
          exec_dit(in, out.subspan(0, m_n), scratch, is_inverse);
        }
      }
      break;
    case mode_e::fourstep:
      if (scratch.size() >= m_scratch_needed + m_stage_len)
      {
        exec_fourstep(in.data(), out.data(), scratch.data() + m_scratch_needed, is_inverse);
      }
      else if (m_fs_fallback == mode_e::stockham_235)
      {
        exec_stockham(in, out.subspan(0, m_n), scratch, is_inverse);
      }
      else
      {
        exec_dit(in, out.subspan(0, m_n), scratch, is_inverse);
      }
      break;
    case mode_e::bluestein:
      if (const auto r = exec_bluestein(in, out.subspan(0, m_n), scratch.subspan(0, m_scratch_needed), is_inverse); !r)
      {
        return r;
      }
      break;
    }

    apply_scale(out, is_inverse, norm);
    return {};
  }

  auto run_small(const std::complex<T>* in, std::complex<T>* out, bool is_inverse) const noexcept -> bool
  {
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
    {
      if (simd::arch_epoch() == m_small_epoch)
      {
        // The lookup at configure is still current. A target without a
        // kernel for n says so there, so ask the dispatcher only after a
        // target switch: at 30 points in double on NEON, which has none,
        // asking on every call (forward() and execute() each) cost 2-3%.
        if (m_small_kernel == nullptr)
        {
          return false;
        }
        m_small_kernel(in, out, is_inverse);
        return true;
      }
      return simd::fft_small(in, out, m_n, is_inverse);
    }
    else
    {
      detail::fft_small::KERNELS<detail::fft_small::scalar_ops<T>>[m_n](in, out, is_inverse);
      return true;
    }
  }

  auto apply_scale(std::span<std::complex<T>> out, bool is_inverse, fft_norm_e norm) const noexcept -> void
  {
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
  }

  // The aligned staging buffer to transform into instead of `out`, or null
  // when `out` is aligned, the plan does not stage, or `scratch` is too short.
  auto staging_for(const std::complex<T>* out, std::span<std::complex<T>> scratch) const noexcept -> std::complex<T>*
  {
    if (m_stage_len == 0 || reinterpret_cast<std::uintptr_t>(out) % SIMD_ALIGN_BYTES == 0 ||
        scratch.size() < m_scratch_needed + m_stage_len)
    {
      return nullptr;
    }
    const auto base = reinterpret_cast<std::uintptr_t>(scratch.data() + m_scratch_needed);
    const std::size_t skip = ((SIMD_ALIGN_BYTES - base % SIMD_ALIGN_BYTES) % SIMD_ALIGN_BYTES) / sizeof(std::complex<T>);
    if (skip > STAGE_PAD || (base + skip * sizeof(std::complex<T>)) % SIMD_ALIGN_BYTES != 0)
    {
      return nullptr;
    }
    return scratch.data() + m_scratch_needed + skip;
  }

  auto exec_dit(
      std::span<const std::complex<T>> in,
      std::span<std::complex<T>> out,
      std::span<std::complex<T>> scratch,
      bool is_inverse) const noexcept -> void
  {
    std::complex<T>* scr = m_scratch_needed > 0 ? scratch.data() : nullptr;
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
    {
      simd::fft_dit(in.data(), out.data(), m_dit, m_first_dest.data(), m_tw_dit.data(), scr, is_inverse);
    }
    else
    {
      detail::fft_dit::execute<detail::fft_dit::portable_kernels>(
          in.data(), out.data(), m_dit, m_first_dest.data(), m_tw_dit.data(), is_inverse, scr);
    }
  }

  // See init_fourstep. `in` may equal `out`: pass 1 has read all of `in`
  // before pass 2 writes `out`.
  auto exec_fourstep(const std::complex<T>* in, std::complex<T>* out, std::complex<T>* scratch, bool is_inverse) const noexcept
      -> void
  {
    constexpr std::size_t K = FOURSTEP_K;
    constexpr std::size_t LOW = FOURSTEP_LOW;
    const std::size_t n1 = m_tp_n1;
    const std::size_t n2 = m_tp_n2;
    const std::size_t high = (n1 + LOW - 1) / LOW;
    const std::size_t side = std::max(n1, n2);
    std::complex<T>* tmp = scratch;
    std::complex<T>* blk = tmp + fourstep_tmp_len();
    std::complex<T>* colbuf = blk + K * (side + FOURSTEP_PAD);
    std::complex<T>* sub = colbuf + (n1 + FOURSTEP_PAD);
    const std::size_t sub_len = fourstep_scratch() - fourstep_tmp_len() - K * (side + FOURSTEP_PAD) - (n1 + FOURSTEP_PAD);
    const std::size_t ld1 = n1 + FOURSTEP_PAD;
    const std::size_t ld2 = n2 + FOURSTEP_PAD;
    const fft_plan_t<T>& p1 = *m_sub_fft;
    const fft_plan_t<T>& p2 = m_sub_fft2 ? *m_sub_fft2 : *m_sub_fft;
    const std::complex<T>* hi_tw = m_tw_fs.data();
    const std::complex<T>* lo_tw = hi_tw + n2 * high;

    constexpr bool simd_moves = std::is_same_v<T, float> || std::is_same_v<T, double>;
    // The column pass's output rows, padded apart (see fourstep_scratch).
    const std::size_t ldt = m_fs_colpass ? n2 + FOURSTEP_PAD : n2;
    if constexpr (simd_moves)
    {
      if (m_fs_colpass)
      {
        const std::size_t nhi = (m_n >> COLPASS_LO_BITS) + 1;
        const std::complex<T>* t = m_tw_fs.data();
        simd::fft_colpass(in, tmp, n1, n2, ldt, t, t + nhi, COLPASS_LO_BITS, t + nhi + (std::size_t{1} << COLPASS_LO_BITS), is_inverse);
      }
    }
    for (std::size_t c0 = 0; !m_fs_colpass && c0 < n2; c0 += K)
    {
      const std::size_t kc = std::min(K, n2 - c0);
      // Gather kc columns into the block, one column per ld1 values.
      if constexpr (simd_moves)
      {
        simd::fs_transpose(in + c0, n2, blk, ld1, n1, kc);
      }
      else
      {
        for (std::size_t r = 0; r < n1; ++r)
        {
          const std::complex<T>* row = in + c0 + n2 * r;
          for (std::size_t j = 0; j < kc; ++j)
          {
            blk[j * ld1 + r] = row[j];
          }
        }
      }
      for (std::size_t j = 0; j < kc; ++j)
      {
        // Out of place into colbuf, and the twiddles on the way back: run in
        // place, a length that is not a power of two copies its input aside
        // first.
        std::complex<T>* col = blk + j * ld1;
        (void)p1.execute({col, n1}, {colbuf, n1}, {sub, sub_len}, is_inverse, fft_norm_e::none);
        // col[a LOW + b] = colbuf[a LOW + b] w_N^(c a LOW) w_N^(c b),
        // conjugated for the inverse.
        const std::complex<T>* ht = hi_tw + (c0 + j) * high;
        const std::complex<T>* lt = lo_tw + (c0 + j) * LOW;
        if constexpr (simd_moves)
        {
          simd::fs_twiddle(colbuf, col, ht, lt, n1, LOW, is_inverse);
        }
        else
        {
          for (std::size_t a = 0; a < high; ++a)
          {
            const std::size_t b_end = std::min(LOW, n1 - a * LOW);
            for (std::size_t b = 0; b < b_end; ++b)
            {
              const std::complex<T> w = tw_mul(ht[a], lt[b], false);
              col[a * LOW + b] = tw_mul(colbuf[a * LOW + b], w, is_inverse);
            }
          }
        }
      }
      // The block back as rows k1 of tmp, columns c0 .. c0 + kc - 1.
      if constexpr (simd_moves)
      {
        simd::fs_transpose(blk, ld1, tmp + c0, n2, kc, n1);
      }
      else
      {
        for (std::size_t k1 = 0; k1 < n1; ++k1)
        {
          std::complex<T>* row = tmp + k1 * n2 + c0;
          for (std::size_t j = 0; j < kc; ++j)
          {
            row[j] = blk[j * ld1 + k1];
          }
        }
      }
    }

    for (std::size_t k0 = 0; k0 < n1; k0 += K)
    {
      const std::size_t kc = std::min(K, n1 - k0);
      for (std::size_t j = 0; j < kc; ++j)
      {
        (void)p2.execute({tmp + (k0 + j) * ldt, n2}, {blk + j * ld2, n2}, {sub, sub_len}, is_inverse, fft_norm_e::none);
      }
      // out[k0 + j + n1 k2] = blk[j ld2 + k2].
      if constexpr (simd_moves)
      {
        simd::fs_transpose(blk, ld2, out + k0, n1, kc, n2);
      }
      else
      {
        for (std::size_t k2 = 0; k2 < n2; ++k2)
        {
          std::complex<T>* dst = out + k0 + n1 * k2;
          for (std::size_t j = 0; j < kc; ++j)
          {
            dst[j] = blk[j * ld2 + k2];
          }
        }
      }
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

      if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
      {
        // `l == 1` has unit twiddles throughout, so it vectorizes across the
        // butterfly groups rather than along the (length-1) sub-transform.
        // A prime radix above 13 reads its constants from the table, so it
        // takes the general entry even at L == 1.
        if (l == 1 && !detail::fft_dit::is_prime_radix(r))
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
        // Odd radices from 7 up. The work arrays live outside the loops:
        // std::complex zeroes an array on construction, and per butterfly
        // that cost more than the butterfly.
        std::array<std::complex<T>, MAX_ODD_RADIX> z{};
        if (detail::fft_dit::is_prime_radix(r))
        {
          // A prime above 13: the table-driven butterfly the float kernels
          // run, on the constants after the stage's twiddles.
          const T* consts = reinterpret_cast<const T*>(tw + (r - 1) * l);
          for (std::size_t q = 0; q < m_next; ++q)
          {
            for (std::size_t k = 0; k < l; ++k)
            {
              z[0] = src[k + l * q];
              for (std::size_t j = 1; j < r; ++j)
              {
                const auto v = src[k + l * (q + j * m_next)];
                z[j] = (k == 0) ? v : tw_mul(v, tw[(j - 1) * l + k], is_inverse);
              }
              detail::fft_dit::dft_prime(z.data(), static_cast<unsigned>(r), consts, is_inverse);
              for (std::size_t u = 0; u < r; ++u)
              {
                dst[k + u * l + rl * q] = z[u];
              }
            }
          }
          continue_ping_pong(src, dst, buf_a, buf_b, out, s);
          continue;
        }
        // 7, 9, 11 and 13 share one symmetric butterfly: pairing leg j with
        // leg r - j turns the r^2 complex products into (r-1)/2 sums and
        // differences scaled by cos/sin(2*pi*j*u/r), built once per stage here
        // rather than per butterfly. The float path runs the same butterfly in
        // src/simd/fft_stockham_simd.hpp.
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

        std::array<std::complex<T>, MAX_HALF + 1> sum{};
        std::array<std::complex<T>, MAX_HALF + 1> dif{};
        for (std::size_t q = 0; q < m_next; ++q)
        {
          for (std::size_t k = 0; k < l; ++k)
          {
            z[0] = src[k + l * q];
            for (std::size_t j = 1; j < r; ++j)
            {
              const auto v = src[k + l * (q + j * m_next)];
              z[j] = (k == 0) ? v : tw_mul(v, tw[(j - 1) * l + k], is_inverse);
            }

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
                if (mm == 0)
                {
                  // Radix 9 at j = u = 3: cos 0 = 1, sin 0 = 0.
                  acc += sum[j];
                  continue;
                }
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

      continue_ping_pong(src, dst, buf_a, buf_b, out, s);
    }
  }

  // After stage s: its output is the next stage's input, and the next output
  // is the other buffer, or `out` for the last stage.
  auto continue_ping_pong(
      const std::complex<T>*& src,
      std::complex<T>*& dst,
      std::complex<T>* buf_a,
      std::complex<T>* buf_b,
      std::span<std::complex<T>> out,
      std::size_t s) const noexcept -> void
  {
    src = dst;
    if (s + 2 == m_stage_count)
    {
      dst = out.data();
    }
    else
    {
      dst = (src == buf_a) ? buf_b : buf_a;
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
    // Both sub-transforms run out of place, between `conv` and `spec`: in
    // place a power-of-two transform has to permute by swapping, which cost
    // more than the transform at these lengths.
    const auto conv = work.first(m_bluestein_m);
    const auto spec = work.subspan(m_bluestein_m, m_bluestein_m);
    const auto sub_scratch = work.subspan(2 * m_bluestein_m);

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
      // Written out: std::complex's operator* checks for NaN and can call a
      // library routine, element by element.
      for (std::size_t k = 0; k < m_n; ++k)
      {
        conv[k] = tw_mul(m_chirp[k], in[k], is_inverse);
      }
    }
    std::fill(conv.begin() + static_cast<std::ptrdiff_t>(m_n), conv.end(), std::complex<T>{T{0}, T{0}});

    if (const auto r = m_sub_fft->forward(conv, spec, sub_scratch, fft_norm_e::none); !r)
    {
      return r;
    }

    if constexpr (std::is_same_v<T, float>)
    {
      simd::complex_mul(spec, m_chirp_fft.span(), spec);
    }
    else
    {
      for (std::size_t i = 0; i < m_bluestein_m; ++i)
      {
        spec[i] = tw_mul(spec[i], m_chirp_fft[i], false);
      }
    }

    if (const auto r = m_sub_fft->inverse(spec, conv, sub_scratch, fft_norm_e::none); !r)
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
          const auto y = tw_mul(conv[k], m_chirp[k], false);
          out[k] = {y.real(), -y.imag()};
        }
      }
    }
    else
    {
      for (std::size_t k = 0; k < m_n; ++k)
      {
        const auto y = tw_mul(conv[k], m_chirp[k], false);
        out[k] = is_inverse ? std::complex<T>{y.real(), -y.imag()} : y;
      }
    }
    return {};
  }

  std::size_t m_n = 0;
  std::size_t m_scratch_needed = 0;
  std::size_t m_stage_len = 0;
  mode_e m_mode = mode_e::trivial;
  bool m_valid = false;
  // Try a short-transform kernel before the mode's own path: the one looked
  // up at configure() while the target is unchanged (arch_epoch()).
  bool m_small = false;
  std::uint32_t m_small_epoch = 0;
  detail::fft_small::kernel_t<T> m_small_kernel = nullptr;

  // Power-of-two plan: stage layout, first-pass destinations, stage twiddles.
  detail::fft_dit::layout_t m_dit{};
  aligned_buffer_t<uint32_t> m_first_dest;
  aligned_buffer_t<T> m_tw_dit;

  // Two-pass plan: the split and its twiddles. A direct plan keeps its cos
  // and sin tables in m_tw_tp too, in rows of m_direct_hp.
  std::size_t m_tp_n1 = 0;
  std::size_t m_tp_n2 = 0;
  std::size_t m_direct_hp = 0;
  aligned_buffer_t<T> m_tw_tp;

  // Stockham plan.
  aligned_buffer_t<std::complex<T>> m_twiddles;

  std::array<stockham_stage_t, 32> m_stages{};
  std::size_t m_stage_count = 0;

  std::size_t m_bluestein_m = 0;
  std::unique_ptr<fft_plan_t<T>> m_sub_fft;
  // Four-step plan: the row transforms when N2 != N1 (m_sub_fft does the
  // columns), its twiddle tables, and the route that runs when the caller
  // gives too little scratch (whose tables init_fourstep also builds).
  std::unique_ptr<fft_plan_t<T>> m_sub_fft2;
  aligned_buffer_t<std::complex<T>> m_tw_fs;
  mode_e m_fs_fallback = mode_e::dit;
  // The four-step route's column pass runs codelets across columns
  // (simd::fft_colpass) rather than a plan call per column.
  bool m_fs_colpass = false;
  aligned_buffer_t<std::complex<T>> m_chirp;
  aligned_buffer_t<std::complex<T>> m_chirp_fft;

  aligned_buffer_t<std::complex<T>> m_scratch;
};

#endif // SIG_HOSTED

} // namespace sig
