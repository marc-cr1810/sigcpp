// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>

#include "sig/core/config.hpp"
#include "sig/core/math.hpp"
#include "sig/core/nco.hpp"
#include "sig/core/types.hpp"
#include "sig/filter/fir.hpp"

namespace sig
{

// Freestanding deterministic Xoshiro256** PRNG + Box-Muller complex Gaussian generator.
// Guarantees identical cross-platform pseudorandom AWGN sequences across compilers
// (unlike std::normal_distribution whose algorithm is unspecified by ISO C++).
class prng_t
{
public:
  explicit constexpr prng_t(uint64_t seed = 0x853C49E6748FEA9BULL) noexcept
  {
    reseed(seed);
  }

  constexpr auto reseed(uint64_t seed) noexcept -> void
  {
    auto splitmix64 = [&]() noexcept -> uint64_t
    {
      seed += 0x9E3779B97F4A7C15ULL;
      uint64_t z = seed;
      z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
      return z ^ (z >> 31U);
    };
    for (auto& s : m_state)
    {
      s = splitmix64();
    }
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto next_u64() noexcept -> uint64_t
  {
    const uint64_t s0 = m_state[0];
    const uint64_t s1 = m_state[1] * 5ULL;
    const uint64_t result = ((s1 << 7U) | (s1 >> 57U)) * 9ULL;
    const uint64_t t = m_state[1] << 17U;

    m_state[2] ^= s0;
    m_state[3] ^= m_state[1];
    m_state[1] ^= m_state[2];
    m_state[0] ^= m_state[3];
    m_state[2] ^= t;
    m_state[3] = (m_state[3] << 45U) | (m_state[3] >> 19U);
    return result;
  }

  // Uniform open interval (0, 1) in 53-bit IEEE double precision.
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto uniform_open01() noexcept -> double
  {
    // Map upper 53 bits to {1, 3, ..., 2^54 - 1} * 2^-54, strictly inside (0, 1).
    const uint64_t u53 = (next_u64() >> 11U) * 2ULL + 1ULL;
    return static_cast<double>(u53) * (1.0 / 18014398509481984.0);
  }

  // Circularly symmetric complex Gaussian CN(0, 1): E[|z|^2] == 1.0 (each rail has variance 0.5).
  template <real_sample_c T = float>
  [[nodiscard]] SIG_ALWAYS_INLINE auto complex_normal_unit() noexcept -> std::complex<T>
  {
    const double u1 = uniform_open01();
    const double u2 = uniform_open01();
    // For CN(0, 1) with rail variance 1/2: r = sqrt(-ln(u1)).
    const double r = std::sqrt(-std::log(u1));
    const auto sc = fast_sincos(static_cast<float>(TWO_PI<double> * u2));
    return {static_cast<T>(r * static_cast<double>(sc.cos)),
            static_cast<T>(r * static_cast<double>(sc.sin))};
  }

private:
  std::array<uint64_t, 4> m_state{};
};

// Calibrated complex noise variance N0 = E[|w|^2] from Eb/N0 (dB), bits per symbol,
// code rate R_c, and oversampling factor `samples_per_symbol` (assuming unit symbol energy E_s == 1).
[[nodiscard]] constexpr auto eb_n0_to_noise_variance(
    double eb_n0_db,
    double bits_per_symbol = 1.0,
    double code_rate = 1.0,
    double samples_per_symbol = 1.0) noexcept -> double
{
  const double eb_n0_lin = db10_to_linear(eb_n0_db);
  const double es_n0_lin = eb_n0_lin * bits_per_symbol * code_rate;
  // At 1 sample/symbol with E_s == 1, N0 = 1 / (Es/N0); oversampled discrete white noise scales by sps.
  return samples_per_symbol / std::max(es_n0_lin, 1e-30);
}

#if SIG_HOSTED

// Deterministic RF Propagation & Hardware Impairment Channel Simulator.
//
// Applies (in physical order):
// 1. Multipath tapped-delay-line FIR channel (optional)
// 2. Carrier Frequency Offset (CFO) & static carrier phase offset via 64-bit `nco_t`
// 3. Receiver IQ amplitude/phase imbalance & DC offset
// 4. Calibrated circularly symmetric complex AWGN of variance `noise_variance` (N0)
//
// Zero dynamic allocations during `apply()`.
template <real_sample_c T = float>
class channel_sim_t
{
public:
  using complex_t = std::complex<T>;

  explicit channel_sim_t(uint64_t seed = 0x123456789ABCDEF0ULL) noexcept
      : m_rng(seed)
  {
  }

  auto reseed(uint64_t seed) noexcept -> void
  {
    m_rng.reseed(seed);
  }

  auto reset() noexcept -> void
  {
    m_cfo_nco.set_phase(m_initial_phase_rad);
    m_multipath.reset();
  }

  // Set complex AWGN variance N0 = E[|w|^2] (0 disables noise).
  auto set_noise_variance(T n0) noexcept -> void
  {
    m_noise_std = (n0 > T{0}) ? cx::sqrt(n0) : T{0};
    m_noise_var = std::max(n0, T{0});
  }

  // Convenience setter from Es/N0 in dB (assuming unit input symbol power E[|x|^2] == 1).
  auto set_es_n0_db(double es_n0_db, double samples_per_symbol = 1.0) noexcept -> void
  {
    const double n0 = samples_per_symbol / db10_to_linear(es_n0_db);
    set_noise_variance(static_cast<T>(n0));
  }

  [[nodiscard]] auto noise_variance() const noexcept -> T
  {
    return m_noise_var;
  }

  // Set Carrier Frequency Offset in normalized cycles/sample and initial phase in radians.
  auto set_cfo(T cycles_per_sample, T initial_phase_rad = T{0}) noexcept -> void
  {
    m_has_cfo = (cycles_per_sample != T{0}) || (initial_phase_rad != T{0});
    m_initial_phase_rad = initial_phase_rad;
    m_cfo_nco.set_normalized_frequency(cycles_per_sample);
    m_cfo_nco.set_phase(initial_phase_rad);
  }

  // Configure complex multipath impulse response h[0..L-1] (empty span disables multipath).
  [[nodiscard]] auto set_multipath(std::span<const complex_t> taps) noexcept -> result_t<void>
  {
    if (taps.empty())
    {
      m_has_multipath = false;
      return {};
    }
    if (const auto r = m_multipath.configure(taps); !r)
    {
      return r;
    }
    m_has_multipath = true;
    return {};
  }

  // Configure RX front-end IQ gain mismatch (dB), quadrature phase skew (rad), and DC offset.
  auto set_iq_imbalance(T gain_imbalance_db, T phase_skew_rad, complex_t dc_offset = {T{0}, T{0}}) noexcept -> void
  {
    m_has_impairment = (gain_imbalance_db != T{0}) || (phase_skew_rad != T{0}) ||
                       (dc_offset.real() != T{0}) || (dc_offset.imag() != T{0});
    const T g = db20_to_linear(T{0.5} * gain_imbalance_db);
    m_iq_gain_i = g;
    m_iq_gain_q = T{1} / g;
    const auto sc = fast_sincos(phase_skew_rad);
    m_skew_sin = sc.sin;
    m_skew_cos = sc.cos;
    m_dc = dc_offset;
  }

  // Apply configured impairments from `tx_in` into `rx_out` (in-place allowed; 0 heap allocations).
  auto apply(std::span<const complex_t> tx_in, std::span<complex_t> rx_out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(tx_in.size(), rx_out.size());
    if (m_has_multipath)
    {
      (void)m_multipath.process(tx_in.subspan(0, n), rx_out.subspan(0, n));
    }
    else if (tx_in.data() != rx_out.data())
    {
      std::copy_n(tx_in.data(), n, rx_out.data());
    }

    if (m_has_cfo)
    {
      (void)m_cfo_nco.mix_up(rx_out.subspan(0, n), rx_out.subspan(0, n));
    }

    if (m_has_impairment)
    {
      for (std::size_t k = 0; k < n; ++k)
      {
        const T i_raw = rx_out[k].real();
        const T q_raw = rx_out[k].imag();
        const T i_imp = m_iq_gain_i * i_raw + m_dc.real();
        const T q_imp = m_iq_gain_q * (i_raw * m_skew_sin + q_raw * m_skew_cos) + m_dc.imag();
        rx_out[k] = {i_imp, q_imp};
      }
    }

    if (m_noise_std > T{0})
    {
      for (std::size_t k = 0; k < n; ++k)
      {
        rx_out[k] += m_noise_std * m_rng.complex_normal_unit<T>();
      }
    }
    return n;
  }

private:
  prng_t m_rng;
  nco_t<T> m_cfo_nco;
  fir_t<complex_t, complex_t> m_multipath;

  T m_noise_var = T{0};
  T m_noise_std = T{0};
  T m_initial_phase_rad = T{0};
  T m_iq_gain_i = T{1};
  T m_iq_gain_q = T{1};
  T m_skew_sin = T{0};
  T m_skew_cos = T{1};
  complex_t m_dc{T{0}, T{0}};

  bool m_has_multipath = false;
  bool m_has_cfo = false;
  bool m_has_impairment = false;
};

#endif // SIG_HOSTED

} // namespace sig
