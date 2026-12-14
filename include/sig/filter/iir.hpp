// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"

namespace sig
{

#if SIG_VECTOR_EXT
namespace detail
{
template <typename T>
struct iir_lane_pair_t;
template <>
struct iir_lane_pair_t<float>
{
  typedef float type __attribute__((vector_size(8)));
};
template <>
struct iir_lane_pair_t<double>
{
  typedef double type __attribute__((vector_size(16)));
};
} // namespace detail
#endif

// Normalized second-order IIR section (a0 == 1):
// H(z) = (b0 + b1 * z^-1 + b2 * z^-2) / (1 + a1 * z^-1 + a2 * z^-2).
template <real_sample_c T = float>
struct biquad_coeffs_t
{
  T b0 = T{1};
  T b1 = T{0};
  T b2 = T{0};
  T a1 = T{0};
  T a2 = T{0};

  // Evaluate complex frequency response H(exp(j * 2 * pi * freq_norm)) at normalized cycles/sample.
  [[nodiscard]] constexpr auto response(double freq_norm) const noexcept -> std::complex<double>
  {
    const double w = TWO_PI<double> * freq_norm;
    const auto z1 = cx::sincos_double(-w);
    const auto z2 = cx::sincos_double(-2.0 * w);
    const std::complex<double> ej1{z1.cos, z1.sin};
    const std::complex<double> ej2{z2.cos, z2.sin};
    const std::complex<double> num = static_cast<double>(b0) + static_cast<double>(b1) * ej1 + static_cast<double>(b2) * ej2;
    const std::complex<double> den = 1.0 + static_cast<double>(a1) * ej1 + static_cast<double>(a2) * ej2;
    return num / den;
  }
};

// Direct-Form II Transposed biquad state machine (freestanding, zero heap).
// DF2T keeps internal state registers scaled close to signal magnitude even
// when poles lie near z = 1 (narrow low-frequency filters / high Q).
template <sample_c SampleT, real_sample_c CoeffT = real_of_t<SampleT>>
class biquad_t
{
public:
  constexpr biquad_t() noexcept = default;

  explicit constexpr biquad_t(const biquad_coeffs_t<CoeffT>& c) noexcept : m_c(c)
  {
  }

  constexpr auto set_coeffs(const biquad_coeffs_t<CoeffT>& c) noexcept -> void
  {
    m_c = c;
  }

  [[nodiscard]] constexpr auto coeffs() const noexcept -> const biquad_coeffs_t<CoeffT>&
  {
    return m_c;
  }

  constexpr auto reset() noexcept -> void
  {
    m_s1 = SampleT{};
    m_s2 = SampleT{};
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(SampleT x) noexcept -> SampleT
  {
    const SampleT y = x * m_c.b0 + m_s1;
    m_s1 = x * m_c.b1 - y * m_c.a1 + m_s2;
    m_s2 = x * m_c.b2 - y * m_c.a2;
    return y;
  }

  constexpr auto process(std::span<const SampleT> in, std::span<SampleT> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    for (std::size_t k = 0; k < n; ++k)
    {
      out[k] = step(in[k]);
    }
    return n;
  }

private:
  template <sample_c, std::size_t>
  friend class biquad_sos_t;

  biquad_coeffs_t<CoeffT> m_c{};
  SampleT m_s1{};
  SampleT m_s2{};
};

// Zero-heap cascaded Second-Order Sections (SOS) IIR engine (supports orders up to 2 * MaxSections).
template <sample_c SampleT, std::size_t MaxSections = 16>
class biquad_sos_t
{
public:
  using coeff_t = real_of_t<SampleT>;

  constexpr biquad_sos_t() noexcept = default;

  [[nodiscard]] constexpr auto set_sections(std::span<const biquad_coeffs_t<coeff_t>> secs) noexcept -> result_t<void>
  {
    if (secs.empty() || secs.size() > MaxSections)
    {
      return std::unexpected(error_e::invalid_size);
    }
    m_count = secs.size();
    for (std::size_t i = 0; i < m_count; ++i)
    {
      m_sections[i].set_coeffs(secs[i]);
      m_sections[i].reset();
    }
    return {};
  }

  constexpr auto reset() noexcept -> void
  {
    for (std::size_t i = 0; i < m_count; ++i)
    {
      m_sections[i].reset();
    }
  }

  [[nodiscard]] constexpr auto num_sections() const noexcept -> std::size_t
  {
    return m_count;
  }

  [[nodiscard]] constexpr auto section(std::size_t idx) const noexcept -> const biquad_coeffs_t<coeff_t>&
  {
    return m_sections[idx].coeffs();
  }

  [[nodiscard]] constexpr auto response(double freq_norm) const noexcept -> std::complex<double>
  {
    std::complex<double> h{1.0, 0.0};
    for (std::size_t i = 0; i < m_count; ++i)
    {
      h *= m_sections[i].coeffs().response(freq_norm);
    }
    return h;
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(SampleT x) noexcept -> SampleT
  {
    SampleT y = x;
    for (std::size_t i = 0; i < m_count; ++i)
    {
      y = m_sections[i].step(y);
    }
    return y;
  }

  // Sections are skewed: in pass t section i filters sample t - i, so the
  // sections of one pass do not wait on each other, and an in-order core can
  // overlap them instead of running the cascade's whole latency per sample.
  // Each section still sees its samples in order through the same arithmetic,
  // so the output is identical to calling step() sample by sample.
  constexpr auto process(std::span<const SampleT> in, std::span<SampleT> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    switch (m_count)
    {
    case 1: process_fixed<1>(in.data(), out.data(), n); break;
    case 2: process_fixed<2>(in.data(), out.data(), n); break;
    case 3: process_fixed<3>(in.data(), out.data(), n); break;
    case 4: process_fixed<4>(in.data(), out.data(), n); break;
    case 5: process_fixed<5>(in.data(), out.data(), n); break;
    case 6: process_fixed<6>(in.data(), out.data(), n); break;
    case 7: process_fixed<7>(in.data(), out.data(), n); break;
    case 8: process_fixed<8>(in.data(), out.data(), n); break;
    default:
      for (std::size_t k = 0; k < n; ++k)
      {
        out[k] = step(in[k]);
      }
      break;
    }
    return n;
  }

private:
  // Coefficients as {b0, b1, b2, a1, a2}.
  template <typename CV>
  using section_coeffs_t = std::array<CV, 5>;

  // The skewed cascade over S sections, for any value type V with coefficient
  // type CV: in pass t section i filters sample t - i, highest section first,
  // so each reads its input before the section below overwrites it. Guarded
  // passes fill and drain the skew at the block ends.
  template <std::size_t S, typename V, typename CV, typename In, typename Out>
  SIG_ALWAYS_INLINE static constexpr auto run_skewed(const std::array<section_coeffs_t<CV>, S>& c,
                                                     std::array<V, S>& s1,
                                                     std::array<V, S>& s2,
                                                     In&& load,
                                                     Out&& store,
                                                     std::size_t n) noexcept -> void
  {
    std::array<V, S> x{}; // x[i]: the sample waiting for section i (x[0] unused)
    const auto pass = [&]<bool Guarded> SIG_ALWAYS_INLINE_LAMBDA(std::size_t t, std::bool_constant<Guarded>) noexcept
    {
      [&]<std::size_t... J> SIG_ALWAYS_INLINE_LAMBDA(std::index_sequence<J...>) noexcept
      {
        (
            [&] SIG_ALWAYS_INLINE_LAMBDA() noexcept
            {
              constexpr std::size_t i = S - 1 - J;
              if constexpr (Guarded)
              {
                if (t < i || t - i >= n)
                {
                  return;
                }
              }
              V v;
              if constexpr (i == 0)
              {
                v = load(t);
              }
              else
              {
                v = x[i];
              }
              const V y = v * c[i][0] + s1[i];
              s1[i] = v * c[i][1] - y * c[i][3] + s2[i];
              s2[i] = v * c[i][2] - y * c[i][4];
              if constexpr (i + 1 == S)
              {
                store(t - i, y);
              }
              else
              {
                x[i + 1] = y;
              }
            }(),
            ...);
      }(std::make_index_sequence<S>{});
    };

    const std::size_t total = n + S - 1;
    std::size_t t = 0;
    for (; t + 1 < S && t < total; ++t)
    {
      pass(t, std::true_type{});
    }
    for (; t < n; ++t)
    {
      pass(t, std::false_type{});
    }
    for (; t < total; ++t)
    {
      pass(t, std::true_type{});
    }
  }

  // A fixed section count keeps coefficients and state in registers for the
  // whole block; they go back to the sections at the end.
  template <std::size_t S>
  constexpr auto process_fixed(const SampleT* in, SampleT* out, std::size_t n) noexcept -> void
  {
    if constexpr (S > MaxSections)
    {
      (void)in;
      (void)out;
      (void)n;
    }
    else
    {
#if SIG_VECTOR_EXT
      // Complex samples with real coefficients: I and Q are two independent
      // filters, so run them as the two lanes of one vector. Each lane does
      // the same IEEE operations std::complex does, so results are unchanged.
      if constexpr (complex_sample_c<SampleT> &&
                    (std::is_same_v<real_of_t<SampleT>, float> || std::is_same_v<real_of_t<SampleT>, double>))
      {
        if (!std::is_constant_evaluated())
        {
          using lane_t = real_of_t<SampleT>;
          using v2_t = typename detail::iir_lane_pair_t<lane_t>::type;
          std::array<section_coeffs_t<v2_t>, S> c{};
          std::array<v2_t, S> s1{};
          std::array<v2_t, S> s2{};
          for (std::size_t i = 0; i < S; ++i)
          {
            const auto& k = m_sections[i].m_c;
            const lane_t kv[5] = {k.b0, k.b1, k.b2, k.a1, k.a2};
            for (std::size_t j = 0; j < 5; ++j)
            {
              c[i][j] = v2_t{kv[j], kv[j]};
            }
            s1[i] = std::bit_cast<v2_t>(m_sections[i].m_s1);
            s2[i] = std::bit_cast<v2_t>(m_sections[i].m_s2);
          }
          run_skewed<S>(
              c, s1, s2,
              [in] SIG_ALWAYS_INLINE_LAMBDA(std::size_t t) noexcept { return std::bit_cast<v2_t>(in[t]); },
              [out] SIG_ALWAYS_INLINE_LAMBDA(std::size_t k, v2_t y) noexcept { out[k] = std::bit_cast<SampleT>(y); },
              n);
          for (std::size_t i = 0; i < S; ++i)
          {
            m_sections[i].m_s1 = std::bit_cast<SampleT>(s1[i]);
            m_sections[i].m_s2 = std::bit_cast<SampleT>(s2[i]);
          }
          return;
        }
      }
#endif
      std::array<section_coeffs_t<coeff_t>, S> c{};
      std::array<SampleT, S> s1{};
      std::array<SampleT, S> s2{};
      for (std::size_t i = 0; i < S; ++i)
      {
        const auto& k = m_sections[i].m_c;
        c[i] = {k.b0, k.b1, k.b2, k.a1, k.a2};
        s1[i] = m_sections[i].m_s1;
        s2[i] = m_sections[i].m_s2;
      }
      run_skewed<S>(
          c, s1, s2,
          [in] SIG_ALWAYS_INLINE_LAMBDA(std::size_t t) noexcept { return in[t]; },
          [out] SIG_ALWAYS_INLINE_LAMBDA(std::size_t k, const SampleT& y) noexcept { out[k] = y; },
          n);
      for (std::size_t i = 0; i < S; ++i)
      {
        m_sections[i].m_s1 = s1[i];
        m_sections[i].m_s2 = s2[i];
      }
    }
  }

  std::array<biquad_t<SampleT, coeff_t>, MaxSections> m_sections{};
  std::size_t m_count = 0;
};

// First-order recursive SDR DC offset blocker: H(z) = ((1 + pole)/2) * (1 - z^-1) / (1 - pole * z^-1).
template <sample_c SampleT>
class dc_blocker_t
{
public:
  using real_t = real_of_t<SampleT>;

  explicit constexpr dc_blocker_t(real_t pole = real_t{0.995}) noexcept
      : m_pole(pole),
        m_gain(real_t{0.5} * (real_t{1} + pole))
  {
  }

  constexpr auto reset() noexcept -> void
  {
    m_prev_x = SampleT{};
    m_prev_y = SampleT{};
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto step(SampleT x) noexcept -> SampleT
  {
    const SampleT y = (x - m_prev_x) * m_gain + m_prev_y * m_pole;
    m_prev_x = x;
    m_prev_y = y;
    return y;
  }

  constexpr auto process(std::span<const SampleT> in, std::span<SampleT> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    for (std::size_t k = 0; k < n; ++k)
    {
      out[k] = step(in[k]);
    }
    return n;
  }

private:
  real_t m_pole = real_t{0.995};
  real_t m_gain = real_t{0.9975};
  SampleT m_prev_x{};
  SampleT m_prev_y{};
};

namespace detail
{

[[nodiscard]] constexpr auto cx_sinh(double x) noexcept -> double
{
  return 0.5 * (cx::exp(x) - cx::exp(-x));
}

[[nodiscard]] constexpr auto cx_cosh(double x) noexcept -> double
{
  return 0.5 * (cx::exp(x) + cx::exp(-x));
}

[[nodiscard]] constexpr auto cx_asinh(double x) noexcept -> double
{
  // asinh(x) = ln(x + sqrt(x^2 + 1)); solve exp(y) = x + sqrt(x^2 + 1) via Newton-Raphson for constexpr safety.
  const double target = x + cx::sqrt(x * x + 1.0);
  double y = 0.0;
  double ey = 1.0;
  while (ey < target)
  {
    y += 0.5;
    ey = cx::exp(y);
  }
  for (int i = 0; i < 24; ++i)
  {
    const double f = cx::exp(y);
    y -= (f - target) / f;
  }
  return y;
}

template <real_sample_c T>
[[nodiscard]] constexpr auto bilinear_lp_pair(double sigma, double omega, double dc_gain) noexcept -> biquad_coeffs_t<T>
{
  const double mag2 = sigma * sigma + omega * omega;
  const double den = (1.0 - sigma) * (1.0 - sigma) + omega * omega;
  const double a1 = 2.0 * (mag2 - 1.0) / den;
  const double a2 = ((1.0 + sigma) * (1.0 + sigma) + omega * omega) / den;
  const double b0 = dc_gain * 0.25 * (1.0 + a1 + a2);
  return {static_cast<T>(b0), static_cast<T>(2.0 * b0), static_cast<T>(b0), static_cast<T>(a1), static_cast<T>(a2)};
}

template <real_sample_c T>
[[nodiscard]] constexpr auto bilinear_hp_pair(double sigma, double omega, double nyq_gain) noexcept -> biquad_coeffs_t<T>
{
  const double mag2 = sigma * sigma + omega * omega;
  const double den = (1.0 - sigma) * (1.0 - sigma) + omega * omega;
  const double a1 = 2.0 * (mag2 - 1.0) / den;
  const double a2 = ((1.0 + sigma) * (1.0 + sigma) + omega * omega) / den;
  const double b0 = nyq_gain * 0.25 * (1.0 - a1 + a2);
  return {static_cast<T>(b0), static_cast<T>(-2.0 * b0), static_cast<T>(b0), static_cast<T>(a1), static_cast<T>(a2)};
}

template <real_sample_c T>
[[nodiscard]] constexpr auto bilinear_lp_real(double sigma, double dc_gain) noexcept -> biquad_coeffs_t<T>
{
  const double z0 = (1.0 + sigma) / (1.0 - sigma);
  const double a1 = -z0;
  const double b0 = dc_gain * 0.5 * (1.0 + a1);
  return {static_cast<T>(b0), static_cast<T>(b0), T{0}, static_cast<T>(a1), T{0}};
}

template <real_sample_c T>
[[nodiscard]] constexpr auto bilinear_hp_real(double sigma, double nyq_gain) noexcept -> biquad_coeffs_t<T>
{
  const double z0 = (1.0 + sigma) / (1.0 - sigma);
  const double a1 = -z0;
  const double b0 = nyq_gain * 0.5 * (1.0 - a1);
  return {static_cast<T>(b0), static_cast<T>(-b0), T{0}, static_cast<T>(a1), T{0}};
}

} // namespace detail

// Design an N-th order Butterworth lowpass or highpass IIR filter into a `biquad_sos_t` (constexpr-capable, 0 heap).
template <sample_c SampleT, std::size_t MaxSections = 16>
[[nodiscard]] constexpr auto design_butterworth_lowpass(
    std::size_t order,
    double cutoff_norm,
    biquad_sos_t<SampleT, MaxSections>& sos_out) noexcept -> result_t<void>
{
  using coeff_t = real_of_t<SampleT>;
  const std::size_t secs_needed = (order + 1) / 2;
  if (order == 0 || secs_needed > MaxSections || cutoff_norm <= 0.0 || cutoff_norm >= 0.5)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  const auto sc_w = cx::sincos_double(PI<double> * cutoff_norm);
  const double wc = sc_w.sin / sc_w.cos;

  std::array<biquad_coeffs_t<coeff_t>, MaxSections> secs{};
  std::size_t idx = 0;

  for (std::size_t k = 0; k < order / 2; ++k)
  {
    const double theta = PI<double> * (static_cast<double>(2 * k + 1) + static_cast<double>(order)) / (2.0 * static_cast<double>(order));
    const auto p = cx::sincos_double(theta);
    secs[idx++] = detail::bilinear_lp_pair<coeff_t>(wc * p.cos, wc * p.sin, 1.0);
  }
  if ((order & 1U) != 0U)
  {
    secs[idx++] = detail::bilinear_lp_real<coeff_t>(-wc, 1.0);
  }
  return sos_out.set_sections(std::span<const biquad_coeffs_t<coeff_t>>{secs.data(), idx});
}

template <sample_c SampleT, std::size_t MaxSections = 16>
[[nodiscard]] constexpr auto design_butterworth_highpass(
    std::size_t order,
    double cutoff_norm,
    biquad_sos_t<SampleT, MaxSections>& sos_out) noexcept -> result_t<void>
{
  using coeff_t = real_of_t<SampleT>;
  const std::size_t secs_needed = (order + 1) / 2;
  if (order == 0 || secs_needed > MaxSections || cutoff_norm <= 0.0 || cutoff_norm >= 0.5)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  const auto sc_w = cx::sincos_double(PI<double> * cutoff_norm);
  const double wc = sc_w.sin / sc_w.cos;

  std::array<biquad_coeffs_t<coeff_t>, MaxSections> secs{};
  std::size_t idx = 0;

  for (std::size_t k = 0; k < order / 2; ++k)
  {
    // Unit-circle Butterworth poles have |p_k| == 1, so 1 / p_k == conj(p_k), scaled by wc.
    const double theta = PI<double> * (static_cast<double>(2 * k + 1) + static_cast<double>(order)) / (2.0 * static_cast<double>(order));
    const auto p = cx::sincos_double(theta);
    secs[idx++] = detail::bilinear_hp_pair<coeff_t>(wc * p.cos, wc * p.sin, 1.0);
  }
  if ((order & 1U) != 0U)
  {
    secs[idx++] = detail::bilinear_hp_real<coeff_t>(-wc, 1.0);
  }
  return sos_out.set_sections(std::span<const biquad_coeffs_t<coeff_t>>{secs.data(), idx});
}

// Design an N-th order Chebyshev Type-I (passband equiripple) lowpass or highpass IIR into `biquad_sos_t`.
template <sample_c SampleT, std::size_t MaxSections = 16>
[[nodiscard]] constexpr auto design_chebyshev1_lowpass(
    std::size_t order,
    double passband_ripple_db,
    double cutoff_norm,
    biquad_sos_t<SampleT, MaxSections>& sos_out) noexcept -> result_t<void>
{
  using coeff_t = real_of_t<SampleT>;
  const std::size_t secs_needed = (order + 1) / 2;
  if (order == 0 || secs_needed > MaxSections || passband_ripple_db <= 0.0 || cutoff_norm <= 0.0 || cutoff_norm >= 0.5)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  const auto sc_w = cx::sincos_double(PI<double> * cutoff_norm);
  const double wc = sc_w.sin / sc_w.cos;

  const double eps = cx::sqrt(cx::exp(passband_ripple_db * LN10<double> * 0.1) - 1.0);
  const double mu = detail::cx_asinh(1.0 / eps) / static_cast<double>(order);
  const double sh = detail::cx_sinh(mu);
  const double ch = detail::cx_cosh(mu);

  std::array<biquad_coeffs_t<coeff_t>, MaxSections> secs{};
  std::size_t idx = 0;

  // Even-order Chebyshev Type-I has DC magnitude 1 / sqrt(1 + eps^2) (-ripple_db) rather than 1.0.
  const double total_dc = ((order & 1U) == 0U) ? (1.0 / cx::sqrt(1.0 + eps * eps)) : 1.0;

  for (std::size_t k = 0; k < order / 2; ++k)
  {
    const double phi = PI<double> * static_cast<double>(2 * k + 1) / (2.0 * static_cast<double>(order));
    const auto sc = cx::sincos_double(phi);
    const double sigma = -wc * sh * sc.sin;
    const double omega = wc * ch * sc.cos;
    const double sec_dc = (k == 0) ? total_dc : 1.0;
    secs[idx++] = detail::bilinear_lp_pair<coeff_t>(sigma, omega, sec_dc);
  }
  if ((order & 1U) != 0U)
  {
    secs[idx++] = detail::bilinear_lp_real<coeff_t>(-wc * sh, 1.0);
  }
  return sos_out.set_sections(std::span<const biquad_coeffs_t<coeff_t>>{secs.data(), idx});
}

// Design an N-th order Chebyshev Type-II (monotonic passband, equiripple stopband) lowpass IIR into `biquad_sos_t`.
template <sample_c SampleT, std::size_t MaxSections = 16>
[[nodiscard]] constexpr auto design_chebyshev2_lowpass(
    std::size_t order,
    double stopband_atten_db,
    double stopband_norm,
    biquad_sos_t<SampleT, MaxSections>& sos_out) noexcept -> result_t<void>
{
  using coeff_t = real_of_t<SampleT>;
  const std::size_t secs_needed = (order + 1) / 2;
  if (order == 0 || secs_needed > MaxSections || stopband_atten_db <= 3.0 || stopband_norm <= 0.0 || stopband_norm >= 0.5)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  const auto sc_w = cx::sincos_double(PI<double> * stopband_norm);
  const double ws = sc_w.sin / sc_w.cos;

  const double gamma = cx::exp(stopband_atten_db * LN10<double> * 0.05);
  const double eps = 1.0 / cx::sqrt(gamma * gamma - 1.0);
  const double mu = detail::cx_asinh(1.0 / eps) / static_cast<double>(order);
  const double sh = detail::cx_sinh(mu);
  const double ch = detail::cx_cosh(mu);

  std::array<biquad_coeffs_t<coeff_t>, MaxSections> secs{};
  std::size_t idx = 0;

  for (std::size_t k = 0; k < order / 2; ++k)
  {
    const double phi = PI<double> * static_cast<double>(2 * k + 1) / (2.0 * static_cast<double>(order));
    const auto sc = cx::sincos_double(phi);
    // Inverted Chebyshev-I pole: p_II = ws / p_I.
    const double pr = -sh * sc.sin;
    const double pi_im = ch * sc.cos;
    const double p_mag2 = pr * pr + pi_im * pi_im;
    const double sigma = ws * (pr / p_mag2);
    const double omega = ws * (pi_im / p_mag2);

    // Finite j*omega_z zero at ws / cos(phi).
    const double wz = ws / sc.cos;

    const double den = (1.0 - sigma) * (1.0 - sigma) + omega * omega;
    const double a1 = 2.0 * ((sigma * sigma + omega * omega) - 1.0) / den;
    const double a2 = ((1.0 + sigma) * (1.0 + sigma) + omega * omega) / den;
    const double c1 = 2.0 * (wz * wz - 1.0) / (1.0 + wz * wz);
    const double b0 = (1.0 + a1 + a2) / (2.0 + c1);
    secs[idx++] = {static_cast<coeff_t>(b0), static_cast<coeff_t>(b0 * c1), static_cast<coeff_t>(b0),
                   static_cast<coeff_t>(a1), static_cast<coeff_t>(a2)};
  }
  if ((order & 1U) != 0U)
  {
    secs[idx++] = detail::bilinear_lp_real<coeff_t>(-ws / sh, 1.0);
  }
  return sos_out.set_sections(std::span<const biquad_coeffs_t<coeff_t>>{secs.data(), idx});
}

// RBJ Cookbook second-order biquad designers (`freq_norm` in (0, 0.5) cycles/sample).
template <real_sample_c T = float>
[[nodiscard]] constexpr auto design_biquad_lowpass(double freq_norm, double q = INV_SQRT2<double>) noexcept -> biquad_coeffs_t<T>
{
  const auto sc = cx::sincos_double(TWO_PI<double> * freq_norm);
  const double alpha = sc.sin / (2.0 * q);
  const double inv_a0 = 1.0 / (1.0 + alpha);
  const double b1 = (1.0 - sc.cos) * inv_a0;
  const double b0 = 0.5 * b1;
  return {static_cast<T>(b0), static_cast<T>(b1), static_cast<T>(b0),
          static_cast<T>(-2.0 * sc.cos * inv_a0), static_cast<T>((1.0 - alpha) * inv_a0)};
}

template <real_sample_c T = float>
[[nodiscard]] constexpr auto design_biquad_highpass(double freq_norm, double q = INV_SQRT2<double>) noexcept -> biquad_coeffs_t<T>
{
  const auto sc = cx::sincos_double(TWO_PI<double> * freq_norm);
  const double alpha = sc.sin / (2.0 * q);
  const double inv_a0 = 1.0 / (1.0 + alpha);
  const double b0 = 0.5 * (1.0 + sc.cos) * inv_a0;
  return {static_cast<T>(b0), static_cast<T>(-2.0 * b0), static_cast<T>(b0),
          static_cast<T>(-2.0 * sc.cos * inv_a0), static_cast<T>((1.0 - alpha) * inv_a0)};
}

template <real_sample_c T = float>
[[nodiscard]] constexpr auto design_biquad_bandpass(double freq_norm, double q = 1.0) noexcept -> biquad_coeffs_t<T>
{
  const auto sc = cx::sincos_double(TWO_PI<double> * freq_norm);
  const double alpha = sc.sin / (2.0 * q);
  const double inv_a0 = 1.0 / (1.0 + alpha);
  const double b0 = alpha * inv_a0; // Unity 0 dB peak gain at freq_norm
  return {static_cast<T>(b0), T{0}, static_cast<T>(-b0),
          static_cast<T>(-2.0 * sc.cos * inv_a0), static_cast<T>((1.0 - alpha) * inv_a0)};
}

template <real_sample_c T = float>
[[nodiscard]] constexpr auto design_biquad_notch(double freq_norm, double q = 10.0) noexcept -> biquad_coeffs_t<T>
{
  const auto sc = cx::sincos_double(TWO_PI<double> * freq_norm);
  const double alpha = sc.sin / (2.0 * q);
  const double inv_a0 = 1.0 / (1.0 + alpha);
  const double b1 = -2.0 * sc.cos * inv_a0;
  return {static_cast<T>(inv_a0), static_cast<T>(b1), static_cast<T>(inv_a0),
          static_cast<T>(b1), static_cast<T>((1.0 - alpha) * inv_a0)};
}

template <real_sample_c T = float>
[[nodiscard]] constexpr auto design_biquad_peaking_eq(double freq_norm, double q, double gain_db) noexcept -> biquad_coeffs_t<T>
{
  const double a_lin = cx::exp(gain_db * LN10<double> * 0.025); // 10^(gain_db / 40)
  const auto sc = cx::sincos_double(TWO_PI<double> * freq_norm);
  const double alpha = sc.sin / (2.0 * q);
  const double inv_a0 = 1.0 / (1.0 + alpha / a_lin);
  return {static_cast<T>((1.0 + alpha * a_lin) * inv_a0),
          static_cast<T>(-2.0 * sc.cos * inv_a0),
          static_cast<T>((1.0 - alpha * a_lin) * inv_a0),
          static_cast<T>(-2.0 * sc.cos * inv_a0),
          static_cast<T>((1.0 - alpha / a_lin) * inv_a0)};
}

// FM de-emphasis: the first-order lowpass 1 / (1 + s * tau) a broadcast receiver
// applies after demodulation, undoing the transmitter's treble boost and taking
// most of the discriminator's high-frequency noise with it. tau is 75 us in the
// Americas and Korea, 50 us elsewhere; the corner is 1 / (2 pi tau), 2122 Hz
// and 3183 Hz.
//
// Bilinear transform prewarped at that corner, so the digital filter is exactly
// -3 dB there and exactly unity at DC whatever the sample rate. It is one pole,
// held in a biquad_coeffs_t with b2 = a2 = 0 so it runs in biquad_t or as one
// section of a biquad_sos_t.
template <real_sample_c T = float>
[[nodiscard]] constexpr auto design_fm_deemphasis(double tau_seconds, double sample_rate_hz) noexcept
    -> result_t<biquad_coeffs_t<T>>
{
  if (!(tau_seconds > 0.0) || !(sample_rate_hz > 0.0))
  {
    return std::unexpected(error_e::invalid_argument);
  }
  const double fc_norm = 1.0 / (TWO_PI<double> * tau_seconds * sample_rate_hz);
  if (fc_norm >= 0.5)
  {
    return std::unexpected(error_e::invalid_argument);
  }
  const auto sc = cx::sincos_double(PI<double> * fc_norm);
  const double k = sc.sin / sc.cos;
  const double b0 = k / (1.0 + k);
  const double a1 = (k - 1.0) / (k + 1.0);
  return biquad_coeffs_t<T>{static_cast<T>(b0), static_cast<T>(b0), T{0}, static_cast<T>(a1), T{0}};
}

} // namespace sig
