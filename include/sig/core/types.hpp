// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <concepts>
#include <cstdint>
#include <span>
#include <type_traits>

#include "sig/core/config.hpp"

namespace sig
{

template <typename T>
concept real_sample_c = std::floating_point<std::remove_cv_t<T>>;

namespace detail
{

template <typename T>
struct is_complex_t : std::false_type
{
};

template <std::floating_point T>
struct is_complex_t<std::complex<T>> : std::true_type
{
};

template <typename T>
struct real_of_impl_t
{
  using type = T;
};

template <typename T>
struct real_of_impl_t<std::complex<T>>
{
  using type = T;
};

} // namespace detail

// What one process() call of a block that changes the sample rate did: how
// many of its inputs it took and how many outputs it wrote. Every decimator,
// interpolator, resampler and timing loop returns this, and so does a pipe, so
// a caller can always tell where to resume -- a block may stop early when
// `out` fills, and the inputs it did not take must be offered again. Blocks
// that keep the rate return a plain count instead: they take exactly as many
// inputs as they write outputs.
struct io_count_t
{
  std::size_t consumed = 0;
  std::size_t produced = 0;

  constexpr auto operator==(const io_count_t&) const noexcept -> bool = default;
};

// Named settings for what would otherwise be a bare `true`/`false` argument.
// Each says which of two behaviours a block uses, so a call reads the same at
// the call site as in the documentation.

// Soft demapping and turbo decoding: max-log approximation (fast, the usual
// choice) or exact Jacobian logarithm (about 0.1-0.2 dB better, slower).
enum class log_map_e : uint8_t
{
  max_log,
  exact,
};

// FEC decoders: also allocate the interleaved working set that batched and
// windowed decoding need.
enum class batch_e : uint8_t
{
  disabled,
  enabled,
};

// Rate dematching: overwrite the output, or add into it (soft combining of
// HARQ retransmissions).
enum class combine_e : uint8_t
{
  overwrite,
  accumulate,
};

// Interleavers that run either way round.
enum class interleave_dir_e : uint8_t
{
  interleave,
  deinterleave,
};

// FIR design and interpolators: scale taps for unity passband gain, or use
// them as given.
enum class tap_gain_e : uint8_t
{
  unity,
  as_given,
};

// Frequency axes: FFT order (0, positive, then negative) or centred
// (negative to positive, as after fft_shift).
enum class freq_order_e : uint8_t
{
  natural,
  centered,
};

template <typename T>
concept complex_sample_c = detail::is_complex_t<std::remove_cv_t<T>>::value;

template <typename T>
concept sample_c = real_sample_c<T> || complex_sample_c<T>;

template <sample_c T>
using real_of_t = typename detail::real_of_impl_t<std::remove_cv_t<T>>::type;

template <real_sample_c T>
using complex_of_t = std::complex<std::remove_cv_t<T>>;

// Signed Q1.15 saturating fixed-point sample in [-1.0, +32767/32768].
struct q15_t
{
  int16_t raw = 0;

  constexpr q15_t() noexcept = default;

  explicit constexpr q15_t(int16_t v) noexcept : raw(v)
  {
  }

  [[nodiscard]] static constexpr auto from_float(float x) noexcept -> q15_t
  {
    const float scaled = x * 32768.0f;
    if (scaled >= 32767.0f)
    {
      return q15_t{int16_t{32767}};
    }
    if (scaled <= -32768.0f)
    {
      return q15_t{int16_t{-32768}};
    }
    const int32_t rounded = static_cast<int32_t>(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
    return q15_t{static_cast<int16_t>(std::clamp<int32_t>(rounded, -32768, 32767))};
  }

  [[nodiscard]] constexpr auto to_float() const noexcept -> float
  {
    return static_cast<float>(raw) * (1.0f / 32768.0f);
  }

  [[nodiscard]] static constexpr auto sat_add(q15_t a, q15_t b) noexcept -> q15_t
  {
    const int32_t sum = static_cast<int32_t>(a.raw) + static_cast<int32_t>(b.raw);
    return q15_t{static_cast<int16_t>(std::clamp<int32_t>(sum, -32768, 32767))};
  }

  [[nodiscard]] static constexpr auto sat_sub(q15_t a, q15_t b) noexcept -> q15_t
  {
    const int32_t diff = static_cast<int32_t>(a.raw) - static_cast<int32_t>(b.raw);
    return q15_t{static_cast<int16_t>(std::clamp<int32_t>(diff, -32768, 32767))};
  }

  [[nodiscard]] static constexpr auto sat_mul(q15_t a, q15_t b) noexcept -> q15_t
  {
    // Q1.15 * Q1.15 -> Q2.30; add 0x4000 for symmetric rounding before >> 15.
    // (-32768 * -32768) overflows Q1.15 (+1.0), so clamp to +32767.
    const int32_t prod = (static_cast<int32_t>(a.raw) * static_cast<int32_t>(b.raw) + 0x4000) >> 15;
    return q15_t{static_cast<int16_t>(std::clamp<int32_t>(prod, -32768, 32767))};
  }

  auto operator==(const q15_t&) const noexcept -> bool = default;
};

// Signed Q1.31 saturating fixed-point sample.
struct q31_t
{
  int32_t raw = 0;

  constexpr q31_t() noexcept = default;

  explicit constexpr q31_t(int32_t v) noexcept : raw(v)
  {
  }

  [[nodiscard]] static constexpr auto from_double(double x) noexcept -> q31_t
  {
    constexpr double SCALE = 2147483648.0;
    const double scaled = x * SCALE;
    if (scaled >= 2147483647.0)
    {
      return q31_t{int32_t{2147483647}};
    }
    if (scaled <= -2147483648.0)
    {
      return q31_t{static_cast<int32_t>(-2147483647 - 1)};
    }
    const int64_t rounded = static_cast<int64_t>(scaled >= 0.0 ? (scaled + 0.5) : (scaled - 0.5));
    return q31_t{static_cast<int32_t>(std::clamp<int64_t>(rounded, -2147483648LL, 2147483647LL))};
  }

  [[nodiscard]] constexpr auto to_double() const noexcept -> double
  {
    return static_cast<double>(raw) * (1.0 / 2147483648.0);
  }

  auto operator==(const q31_t&) const noexcept -> bool = default;
};

// Interleaved 16-bit signed IQ wire sample (USRP sc16 / BladeRF / PlutoSDR ci16).
struct iq16_t
{
  int16_t i = 0;
  int16_t q = 0;

  [[nodiscard]] constexpr auto to_cf32() const noexcept -> std::complex<float>
  {
    constexpr float INV_SCALE = 1.0f / 32768.0f;
    return {static_cast<float>(i) * INV_SCALE, static_cast<float>(q) * INV_SCALE};
  }

  [[nodiscard]] static constexpr auto from_cf32(std::complex<float> c) noexcept -> iq16_t
  {
    return {q15_t::from_float(c.real()).raw, q15_t::from_float(c.imag()).raw};
  }

  auto operator==(const iq16_t&) const noexcept -> bool = default;
};

// Interleaved 8-bit signed IQ wire sample (HackRF cs8).
struct iq8_t
{
  int8_t i = 0;
  int8_t q = 0;

  auto operator==(const iq8_t&) const noexcept -> bool = default;
};

// Interleaved 8-bit unsigned offset-binary IQ wire sample (RTL-SDR cu8, midpoint 127.5).
struct iqu8_t
{
  uint8_t i = 128;
  uint8_t q = 128;

  [[nodiscard]] constexpr auto to_cf32() const noexcept -> std::complex<float>
  {
    constexpr float INV_SCALE = 1.0f / 127.5f;
    return {(static_cast<float>(i) - 127.5f) * INV_SCALE, (static_cast<float>(q) - 127.5f) * INV_SCALE};
  }

  auto operator==(const iqu8_t&) const noexcept -> bool = default;
};

namespace detail
{

// A NaN LLR is an erasure: no information about the bit, the 0 that rate
// dematching puts at punctured positions. NaN reaches a decoder from 0/0 in a
// demapper (a sample on the decision boundary with zero noise variance, where
// 0 is the right answer) or from a bug upstream. Read as a bit it would be a
// confident one, wrong half the time; propagated, it spreads through the
// decoder's metrics and fails the frame. The turbo, LDPC and polar decoders
// read their float LLRs through the functions below. (simd::quantize_llr8,
// behind the Viterbi decoder's float overload, does not make NaN 0 yet.)

// `s` with a NaN made +0, every other value kept bit for bit. The NaN test is
// a signed integer compare, `|s| > inf` on the bits: both sides are below
// 2^31, and plain SSE2 has a vector signed compare but no unsigned one, so
// this stays four vector operations at the x86-64 baseline.
[[nodiscard]] constexpr auto nan_to_zero(float s) noexcept -> float
{
  const auto u = std::bit_cast<int32_t>(s);
  return std::bit_cast<float>(u & -static_cast<int32_t>((u & 0x7FFF'FFFF) <= 0x7F80'0000));
}

// `s` saturated to [-limit, +limit], with a NaN made +0. `limit` must not be
// NaN; +infinity keeps every non-NaN value as it is, but nan_to_zero does
// that for less.
[[nodiscard]] constexpr auto saturate_llr(float s, float limit) noexcept -> float
{
  constexpr uint32_t SIGN = 0x8000'0000U;
  const uint32_t v = std::bit_cast<uint32_t>(nan_to_zero(s));
  return std::bit_cast<float>((v & SIGN) | std::min(v & ~SIGN, std::bit_cast<uint32_t>(limit)));
}

// round(s), half away from zero, saturated to [-limit, +limit]; a NaN gives 0.
// `limit` must be a whole number below 2^24.
//
// Both functions are branch free and use no floating-point comparison, so
// -ffinite-math-only cannot remove the NaN test. The clamp works on the
// magnitude's bit pattern, which orders like an unsigned integer. With float
// compares GCC either branched (taking the saturated path to a constant) or,
// under its default -ftrapping-math, refused to vectorize a loop of these.
// Soft-decision quantizers call this once per LLR, on values whose sign and
// saturation are random, and those branches were nearly all of their
// mispredictions.
[[nodiscard]] constexpr auto round_saturate(float s, float limit) noexcept -> int32_t
{
  constexpr uint32_t SIGN = 0x8000'0000U;
  constexpr uint32_t INF = 0x7F80'0000U;
  const uint32_t u0 = std::bit_cast<uint32_t>(s);
  // NaN -> +0. A mask, not a select: GCC turns `nan ? 0 : u0` into a branch
  // to the constant, and then will not vectorize the caller's loop.
  const uint32_t u = u0 & (static_cast<uint32_t>((u0 & ~SIGN) > INF) - 1U);
  const uint32_t mag = u & ~SIGN;
  const uint32_t sign = u & SIGN;
  const float clamped = std::bit_cast<float>(sign | std::min(mag, std::bit_cast<uint32_t>(limit)));
  const float half = std::bit_cast<float>(sign | std::bit_cast<uint32_t>(0.5f));
  return static_cast<int32_t>(clamped + half);
}

} // namespace detail

// Symmetric saturating 8-bit soft-decision log-likelihood ratio in [-127, +127].
//
// Restricting the domain to exclude INT8_MIN (-128) is deliberate: negating an
// LLR (bit-flipping or BPSK sign application via psignb) must be closed without
// wrapping -128 back onto -128. Positive values favour bit 0; negative favour 1.
struct llr8_t
{
  int8_t raw = 0;

  static constexpr int8_t MIN_VAL = -127;
  static constexpr int8_t MAX_VAL = 127;

  constexpr llr8_t() noexcept = default;

  explicit constexpr llr8_t(int32_t v) noexcept
      : raw(static_cast<int8_t>(std::clamp<int32_t>(v, MIN_VAL, MAX_VAL)))
  {
  }

  // Saturates to [-127, +127] and rounds half away from zero; a NaN gives 0.
  // Branch free (see detail::round_saturate).
  [[nodiscard]] static constexpr auto quantize(float llr, float scale = 16.0f) noexcept -> llr8_t
  {
    llr8_t q;
    q.raw = static_cast<int8_t>(detail::round_saturate(llr * scale, 127.0f)); // in range already: skip the constructor's clamp
    return q;
  }

  [[nodiscard]] constexpr auto hard_bit() const noexcept -> uint8_t
  {
    return raw < 0 ? uint8_t{1} : uint8_t{0};
  }

  [[nodiscard]] constexpr auto operator-() const noexcept -> llr8_t
  {
    return llr8_t{-static_cast<int32_t>(raw)};
  }

  [[nodiscard]] static constexpr auto sat_add(llr8_t a, llr8_t b) noexcept -> llr8_t
  {
    return llr8_t{static_cast<int32_t>(a.raw) + static_cast<int32_t>(b.raw)};
  }

  auto operator==(const llr8_t&) const noexcept -> bool = default;
};

// Non-owning view over split planar (I, Q) buffers.
template <typename T>
struct planar_span_t
{
  std::span<T> i;
  std::span<T> q;

  [[nodiscard]] constexpr auto size() const noexcept -> std::size_t
  {
    return std::min(i.size(), q.size());
  }

  [[nodiscard]] constexpr auto valid() const noexcept -> bool
  {
    return i.size() == q.size();
  }
};

} // namespace sig
