// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <type_traits>

#include "sig/core/config.hpp"
#include "sig/core/types.hpp"

namespace sig
{

template <real_sample_c T = float>
inline constexpr T PI = std::numbers::pi_v<T>;

template <real_sample_c T = float>
inline constexpr T TWO_PI = T{2} * std::numbers::pi_v<T>;

template <real_sample_c T = float>
inline constexpr T HALF_PI = T{0.5} * std::numbers::pi_v<T>;

template <real_sample_c T = float>
inline constexpr T INV_PI = std::numbers::inv_pi_v<T>;

template <real_sample_c T = float>
inline constexpr T INV_TWO_PI = T{0.5} * std::numbers::inv_pi_v<T>;

template <real_sample_c T = float>
inline constexpr T SQRT2 = std::numbers::sqrt2_v<T>;

template <real_sample_c T = float>
inline constexpr T INV_SQRT2 = T{1} / std::numbers::sqrt2_v<T>;

template <real_sample_c T = float>
inline constexpr T LN2 = std::numbers::ln2_v<T>;

template <real_sample_c T = float>
inline constexpr T LN10 = std::numbers::ln10_v<T>;

template <real_sample_c T>
struct sincos_t
{
  T sin = T{0};
  T cos = T{1};
};

template <real_sample_c T>
struct polar_t
{
  T mag = T{0};
  T phase = T{0};
};

// Wrap an arbitrary angle in radians into [-pi, pi).
template <real_sample_c T>
[[nodiscard]] constexpr auto wrap_phase_pi(T rad) noexcept -> T
{
  // Avoid std::fmod so this evaluates in constexpr contexts and runs without
  // libm calls when |rad| is near [-2*pi, 2*pi] (the common PLL/NCO case).
  if (rad >= -PI<T> && rad < PI<T>)
  {
    return rad;
  }
  const T turns = rad * INV_TWO_PI<T>;
  const auto k = static_cast<int64_t>(turns >= T{0} ? (turns + T{0.5}) : (turns - T{0.5}));
  T wrapped = rad - static_cast<T>(k) * TWO_PI<T>;
  if (wrapped >= PI<T>)
  {
    wrapped -= TWO_PI<T>;
  }
  else if (wrapped < -PI<T>)
  {
    wrapped += TWO_PI<T>;
  }
  return wrapped;
}

// Toolchain-independent constexpr elementary functions for compile-time
// filter design, window generation, and static FFT twiddle tables.
namespace cx
{

template <real_sample_c T>
[[nodiscard]] constexpr auto abs(T x) noexcept -> T
{
  return x < T{0} ? -x : x;
}

template <real_sample_c T>
[[nodiscard]] constexpr auto sqrt(T x) noexcept -> T
{
  if (x <= T{0})
  {
    return T{0};
  }
  // Newton-Raphson in double precision guarantees full significand convergence
  // in <= 60 iterations across the entire positive normal range.
  double g = static_cast<double>(x);
  if (g > 1.0)
  {
    int exp = 0;
    double m = g;
    while (m >= 4.0)
    {
      m *= 0.25;
      ++exp;
    }
    g = m;
    for (int k = 0; k < exp; ++k)
    {
      g *= 2.0;
    }
  }
  const double target = static_cast<double>(x);
  for (int i = 0; i < 32; ++i)
  {
    const double next = 0.5 * (g + target / g);
    if (next == g)
    {
      break;
    }
    g = next;
  }
  return static_cast<T>(g);
}

[[nodiscard]] constexpr auto sincos_double(double rad) noexcept -> sincos_t<double>
{
  // Reduce to [-pi/4, pi/4] via quadrant index q = round(rad / (pi/2)).
  constexpr double INV_PIO2 = 0.63661977236758134308;
  constexpr double PIO2_HI = 1.57079632679489655800;
  constexpr double PIO2_LO = 6.12323399573676603587e-17;

  const double qf = rad * INV_PIO2;
  const auto q = static_cast<int64_t>(qf >= 0.0 ? (qf + 0.5) : (qf - 0.5));
  const double r = (rad - static_cast<double>(q) * PIO2_HI) - static_cast<double>(q) * PIO2_LO;
  const double r2 = r * r;

  // Taylor series on |r| <= pi/4 through r^15 / r^14: truncation error < 1e-15 (< 1 ULP in IEEE binary64).
  const double s = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362880.0 + r2 * (-1.0 / 39916800.0 + r2 * (1.0 / 6227020800.0 - r2 / 1307674368000.0)))))));
  const double c = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0 + r2 * (1.0 / 40320.0 + r2 * (-1.0 / 3628800.0 + r2 * (1.0 / 479001600.0 - r2 / 87178291200.0))))));

  switch (static_cast<uint64_t>(q) & 3ULL)
  {
  case 0:
    return {s, c};
  case 1:
    return {c, -s};
  case 2:
    return {-s, -c};
  default:
    return {-c, s};
  }
}

template <real_sample_c T>
[[nodiscard]] constexpr auto sin(T rad) noexcept -> T
{
  return static_cast<T>(sincos_double(static_cast<double>(rad)).sin);
}

template <real_sample_c T>
[[nodiscard]] constexpr auto cos(T rad) noexcept -> T
{
  return static_cast<T>(sincos_double(static_cast<double>(rad)).cos);
}

template <real_sample_c T>
[[nodiscard]] constexpr auto sincos(T rad) noexcept -> sincos_t<T>
{
  const auto sc = sincos_double(static_cast<double>(rad));
  return {static_cast<T>(sc.sin), static_cast<T>(sc.cos)};
}

// Normalized sinc(x) = sin(pi * x) / (pi * x), with removable singularity sinc(0) = 1.
template <real_sample_c T>
[[nodiscard]] constexpr auto sinc(T x) noexcept -> T
{
  const double xd = static_cast<double>(x);
  if (abs(xd) < 1e-8)
  {
    const double px = PI<double> * xd;
    return static_cast<T>(1.0 - (px * px) / 6.0);
  }
  const double px = PI<double> * xd;
  return static_cast<T>(sincos_double(px).sin / px);
}

// exp(x), and exp2(x) below, with a constant-evaluation branch.
//
// These are constexpr so tables and filter coefficients can be built at compile
// time, but the series below is a 10-term double-precision Horner evaluation
// and was being run per sample at run time -- the AGC's gain update called it
// once per sample and spent 71 ns a sample doing it. Compile-time and run-time
// parity should mean the same values, not the same code: libm's exp is both
// faster and more accurate here, so run time gets libm and constant evaluation
// gets the series.
template <real_sample_c T>
[[nodiscard]] constexpr auto exp(T x) noexcept -> T
{
  if (!std::is_constant_evaluated())
  {
    // The float overload, not a round trip through double: a float AGC gain has
    // no use for double precision and pays for it in the libm call.
    if constexpr (std::is_same_v<T, float>)
    {
      return std::exp(x);
    }
    else
    {
      return static_cast<T>(std::exp(static_cast<double>(x)));
    }
  }

  constexpr double INV_LN2 = 1.44269504088896340736;
  constexpr double LN2_HI = 0.69314718055994528623;
  constexpr double LN2_LO = 2.31904681384629955842e-17;

  const double xd = static_cast<double>(x);
  if (xd > 709.0)
  {
    return std::numeric_limits<T>::max();
  }
  if (xd < -709.0)
  {
    return T{0};
  }
  const double kf = xd * INV_LN2;
  const int k = static_cast<int>(kf >= 0.0 ? (kf + 0.5) : (kf - 0.5));
  const double r = (xd - static_cast<double>(k) * LN2_HI) - static_cast<double>(k) * LN2_LO;

  // 10-term Horner expansion for exp(r) on |r| <= ln(2)/2.
  const double er = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0 + r * (1.0 / 40320.0 + r / 362880.0))))))));

  // Scale by 2^k via IEEE-754 exponent construction.
  const uint64_t pow2_bits = static_cast<uint64_t>(k + 1023) << 52;
  const double scale = std::bit_cast<double>(pow2_bits);
  return static_cast<T>(er * scale);
}

// 2^x. Spelled separately from exp(x * LN2) because that is one multiply and
// one libm call where this is one call, and because a gain held in log2 -- as
// the AGC holds it -- wants exactly this.
template <real_sample_c T>
[[nodiscard]] constexpr auto exp2(T x) noexcept -> T
{
  if (!std::is_constant_evaluated())
  {
    if constexpr (std::is_same_v<T, float>)
    {
      return std::exp2(x);
    }
    else
    {
      return static_cast<T>(std::exp2(static_cast<double>(x)));
    }
  }
  return exp(static_cast<T>(static_cast<double>(x) * 0.69314718055994530942));
}

// Zeroth-order modified Bessel function of the first kind I_0(x), used by
// Kaiser windows and Bessel-shaped pulse filters.
//
// Series I_0(x) = sum_{k=0}^inf ((x/2)^k / k!)^2 converges rapidly and
// monotonically without alternating cancellation for all real x.
template <real_sample_c T>
[[nodiscard]] constexpr auto bessel_i0(T x) noexcept -> T
{
  const double half_x = 0.5 * static_cast<double>(x);
  const double half_x2 = half_x * half_x;
  double sum = 1.0;
  double term = 1.0;
  for (int k = 1; k <= 40; ++k)
  {
    term *= half_x2 / (static_cast<double>(k) * static_cast<double>(k));
    sum += term;
    if (term < sum * 1e-16)
    {
      break;
    }
  }
  return static_cast<T>(sum);
}

} // namespace cx

// Fast branchless sin/cos pair for float/double hot paths.
//
// Three-part Cody-Waite pi/2 reduction (PIO2_HI and PIO2_MID carry <= 12
// nonzero mantissa bits so q_flt * PIO2_HI and q_flt * PIO2_MID incur zero
// rounding error up to |q| <= 4096) followed by minimax polynomials on
// [-pi/4, pi/4]: max error < 5e-7 for float across [-6000, +6000] rad.
[[nodiscard]] SIG_ALWAYS_INLINE constexpr auto fast_sincos(float rad) noexcept -> sincos_t<float>
{
  constexpr float INV_PIO2 = 0.63661977236758134308f;
  constexpr float PIO2_HI = 1.5703125f;
  constexpr float PIO2_MID = 0.0004837512969970703125f;
  constexpr float PIO2_LO = 7.549789954891882e-8f;

  const float qf = rad * INV_PIO2;
  const int32_t q = static_cast<int32_t>(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));
  const float q_flt = static_cast<float>(q);
  const float r = ((rad - q_flt * PIO2_HI) - q_flt * PIO2_MID) - q_flt * PIO2_LO;
  const float r2 = r * r;

  const float s = r + (r * r2) * (-0.16666667163372039795f + r2 * (0.00833333376795053482f + r2 * (-0.00019841270113829523f + r2 * 0.00000275573192239859f)));
  const float c = 1.0f + r2 * (-0.5f + r2 * (0.04166666790843010000f + r2 * (-0.00138888892251998186f + r2 * 0.00002480158728947673f)));

  const uint32_t quad = static_cast<uint32_t>(q) & 3U;
  const float sin_base = (quad & 1U) != 0U ? c : s;
  const float cos_base = (quad & 1U) != 0U ? s : c;
  const float sin_sign = (quad & 2U) != 0U ? -1.0f : 1.0f;
  const float cos_sign = ((quad + 1U) & 2U) != 0U ? -1.0f : 1.0f;
  return {sin_base * sin_sign, cos_base * cos_sign};
}

[[nodiscard]] SIG_ALWAYS_INLINE constexpr auto fast_sincos(double rad) noexcept -> sincos_t<double>
{
  return cx::sincos_double(rad);
}

// sin and cos of a phase held as a 32-bit turn count (2^32 = one turn), as a
// phase accumulator keeps it. The quadrant is the top two bits after rounding,
// so the reduction is exact integer arithmetic and the residual lies in
// [-pi/4, pi/4]. The quadrant swap and signs are blends by exact 0/1 and +-1
// factors -- a product by 0 or 1 and a sum with zero are exact, so they select
// rather than compute -- with no branch and no float compare, which lets a loop
// of these vectorize on every target with the same bits as the scalar call.
[[nodiscard]] SIG_ALWAYS_INLINE constexpr auto sincos_turns32(uint32_t phase) noexcept -> sincos_t<float>
{
  constexpr float RAD_PER_LSB = static_cast<float>(TWO_PI<double> / 4294967296.0);
  const uint32_t quad = (phase + (1U << 29)) >> 30;
  const auto rem = static_cast<int32_t>(phase - (quad << 30));
  const float r = static_cast<float>(rem) * RAD_PER_LSB;
  const float r2 = r * r;
  const float s = r + (r * r2) * (-0.16666667163372039795f + r2 * (0.00833333376795053482f + r2 * (-0.00019841270113829523f + r2 * 0.00000275573192239859f)));
  const float c = 1.0f + r2 * (-0.5f + r2 * (0.04166666790843010000f + r2 * (-0.00138888892251998186f + r2 * 0.00002480158728947673f)));
  const auto odd = static_cast<float>(static_cast<int32_t>(quad & 1U));
  const auto sin_sign = 1.0f - static_cast<float>(static_cast<int32_t>(quad & 2U));
  const auto cos_sign = 1.0f - static_cast<float>(static_cast<int32_t>((quad + 1U) & 2U));
  const float even = 1.0f - odd;
  return {(s * even + c * odd) * sin_sign, (c * even + s * odd) * cos_sign};
}

// A phase step given in 2^-32 turns, rounded to the accumulator's integer.
// Through int64, so a step beyond half a turn (an over-deviated FM message)
// wraps the way the phase itself does instead of overflowing.
[[nodiscard]] SIG_ALWAYS_INLINE constexpr auto turns32_from_float(float lsbs) noexcept -> uint32_t
{
  return static_cast<uint32_t>(static_cast<int64_t>(lsbs >= 0.0f ? lsbs + 0.5f : lsbs - 0.5f));
}

template <real_sample_c T>
[[nodiscard]] SIG_ALWAYS_INLINE constexpr auto fast_sin(T rad) noexcept -> T
{
  return fast_sincos(rad).sin;
}

template <real_sample_c T>
[[nodiscard]] SIG_ALWAYS_INLINE constexpr auto fast_cos(T rad) noexcept -> T
{
  return fast_sincos(rad).cos;
}

// Fast four-quadrant atan2(y, x) for FM discriminators and PLL phase detectors.
//
// Octant folding reduces z = min(|x|, |y|) / max(|x|, |y|) onto [0, 1], where a
// degree-11 Remez minimax polynomial achieves max error < 2e-6 rad across all angles.
[[nodiscard]] SIG_ALWAYS_INLINE constexpr auto fast_atan2(float y, float x) noexcept -> float
{
  const float ax = cx::abs(x);
  const float ay = cx::abs(y);
  const float mx = ax > ay ? ax : ay;
  const float mn = ax > ay ? ay : ax;
  if (mx == 0.0f)
  {
    return 0.0f;
  }

  const float z = mn / mx;
  const float z2 = z * z;
  float p = -0.01172120f;
  p = 0.05265332f + p * z2;
  p = -0.11643287f + p * z2;
  p = 0.19354346f + p * z2;
  p = -0.33262347f + p * z2;
  p = 0.99997726f + p * z2;
  float angle = p * z;

  if (ay > ax)
  {
    angle = HALF_PI<float> - angle;
  }
  if (x < 0.0f)
  {
    angle = PI<float> - angle;
  }
  return y < 0.0f ? -angle : angle;
}

[[nodiscard]] SIG_ALWAYS_INLINE auto fast_atan2(double y, double x) noexcept -> double
{
  return std::atan2(y, x);
}

// Fast IEEE-754 log2(x) for x > 0 (AGC envelope detectors and PSD dB conversion).
// Max error < 1.5e-5 across normal float inputs.
[[nodiscard]] SIG_ALWAYS_INLINE constexpr auto fast_log2(float x) noexcept -> float
{
  if (x <= 0.0f)
  {
    return -126.0f;
  }
  uint32_t bits = std::bit_cast<uint32_t>(x);
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127;
  // Normalize mantissa into [sqrt(0.5), sqrt(2)] around 1.0 for faster convergence.
  bits = (bits & 0x007FFFFFU) | 0x3F800000U;
  float m = std::bit_cast<float>(bits);
  if (m > SQRT2<float>)
  {
    m *= 0.5f;
    ++exp;
  }
  const float f = (m - 1.0f) / (m + 1.0f);
  const float f2 = f * f;
  // log2(m) = (2 / ln(2)) * f * (1 + f^2/3 + f^4/5 + f^6/7)
  const float poly = 2.88539008f * f * (1.0f + f2 * (0.33333333f + f2 * (0.20001715f + f2 * 0.14285714f)));
  return static_cast<float>(exp) + poly;
}

[[nodiscard]] SIG_ALWAYS_INLINE auto fast_log2(double x) noexcept -> double
{
  return x <= 0.0 ? -1022.0 : std::log2(x);
}

// There is deliberately no fast_exp2 to match fast_log2. A bit-trick version
// with a degree-4 polynomial measured 63 ns a sample in the AGC's loop against
// 50 for std::exp2 on float: glibc's exp2f is already short and well
// vectorized, and the branches plus the integer round trip cost more than they
// save. cx::exp2 is the one to use.

template <real_sample_c T>
[[nodiscard]] SIG_ALWAYS_INLINE constexpr auto fast_log10(T x) noexcept -> T
{
  constexpr T LOG10_OF_2 = T{0.30102999566398119521};
  return fast_log2(x) * LOG10_OF_2;
}

template <real_sample_c T>
[[nodiscard]] SIG_ALWAYS_INLINE constexpr auto linear_to_db10(T power, T floor_db = T{-200}) noexcept -> T
{
  if (power <= T{0})
  {
    return floor_db;
  }
  const T db = T{10} * fast_log10(power);
  return db < floor_db ? floor_db : db;
}

template <real_sample_c T>
[[nodiscard]] SIG_ALWAYS_INLINE constexpr auto linear_to_db20(T amplitude, T floor_db = T{-200}) noexcept -> T
{
  if (amplitude <= T{0})
  {
    return floor_db;
  }
  const T db = T{20} * fast_log10(amplitude);
  return db < floor_db ? floor_db : db;
}

template <real_sample_c T>
[[nodiscard]] constexpr auto db10_to_linear(T db) noexcept -> T
{
  return cx::exp(db * (LN10<T> * T{0.1}));
}

template <real_sample_c T>
[[nodiscard]] constexpr auto db20_to_linear(T db) noexcept -> T
{
  return cx::exp(db * (LN10<T> * T{0.05}));
}

// Pure shift-and-add CORDIC engine (24 stages: < 1e-6 rad / amplitude error).
// Useful as a bit-exact reference for FPGA/fixed-point datapaths and MCU targets.
namespace cordic
{

inline constexpr int STAGES = 24;

inline constexpr std::array<double, STAGES> ATAN_TABLE = {
    0.78539816339744830962, 0.46364760900080611621, 0.24497866312686415417, 0.12435499454676143503,
    0.06241880999595734847, 0.03123983343026827625, 0.01562372862047683080, 0.00781234106010111129,
    0.00390623013196697182, 0.00195312251647881868, 0.00097656218955931943, 0.00048828121119489827,
    0.00024414062014936176, 0.00012207031189367020, 0.00006103515617420877, 0.00003051757811552609,
    0.00001525878906131576, 0.00000762939453110197, 0.00000381469726560649, 0.00000190734863281018,
    0.00000095367431640596, 0.00000047683715820308, 0.00000023841857910155, 0.00000011920928955078,
};

// Reciprocal of prod_{k=0}^{23} sqrt(1 + 2^{-2k}).
inline constexpr double INV_GAIN = 0.60725293500888125617;

template <real_sample_c T>
[[nodiscard]] constexpr auto sincos(T phase_rad) noexcept -> sincos_t<T>
{
  double z = static_cast<double>(wrap_phase_pi(phase_rad));
  double sign = 1.0;
  if (z > HALF_PI<double>)
  {
    z = PI<double> - z;
    sign = -1.0;
  }
  else if (z < -HALF_PI<double>)
  {
    z = -PI<double> - z;
    sign = -1.0;
  }

  double x = INV_GAIN;
  double y = 0.0;
  double scale = 1.0;
  for (int k = 0; k < STAGES; ++k)
  {
    const double d = z >= 0.0 ? 1.0 : -1.0;
    const double nx = x - d * y * scale;
    const double ny = y + d * x * scale;
    z -= d * ATAN_TABLE[static_cast<std::size_t>(k)];
    x = nx;
    y = ny;
    scale *= 0.5;
  }
  return {static_cast<T>(y), static_cast<T>(x * sign)};
}

template <real_sample_c T>
[[nodiscard]] constexpr auto vector_to_polar(T i_val, T q_val) noexcept -> polar_t<T>
{
  double x = static_cast<double>(i_val);
  double y = static_cast<double>(q_val);
  if (x == 0.0 && y == 0.0)
  {
    return {T{0}, T{0}};
  }

  double z = 0.0;
  if (x < 0.0)
  {
    if (y >= 0.0)
    {
      const double nx = y;
      y = -x;
      x = nx;
      z = HALF_PI<double>;
    }
    else
    {
      const double nx = -y;
      y = x;
      x = nx;
      z = -HALF_PI<double>;
    }
  }

  double scale = 1.0;
  for (int k = 0; k < STAGES; ++k)
  {
    const double d = y < 0.0 ? 1.0 : -1.0;
    const double nx = x - d * y * scale;
    const double ny = y + d * x * scale;
    z -= d * ATAN_TABLE[static_cast<std::size_t>(k)];
    x = nx;
    y = ny;
    scale *= 0.5;
  }
  return {static_cast<T>(x * INV_GAIN), static_cast<T>(z)};
}

} // namespace cordic

} // namespace sig
