// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

// Populate a known Barker +/-1 sequence (supported lengths: 2, 3, 4, 5, 7, 11, 13).
// Peak autocorrelation is N; all off-peak aperiodic sidelobes have magnitude <= 1.
template <real_sample_c T = float>
constexpr auto fill_barker(std::span<T> out) noexcept -> result_t<void>
{
  auto assign = [&](std::span<const int8_t> seq) -> result_t<void>
  {
    for (std::size_t i = 0; i < seq.size(); ++i)
    {
      out[i] = static_cast<T>(seq[i]);
    }
    return {};
  };

  switch (out.size())
  {
  case 2:
  {
    constexpr std::array<int8_t, 2> B2 = {1, -1};
    return assign(B2);
  }
  case 3:
  {
    constexpr std::array<int8_t, 3> B3 = {1, 1, -1};
    return assign(B3);
  }
  case 4:
  {
    constexpr std::array<int8_t, 4> B4 = {1, 1, -1, 1};
    return assign(B4);
  }
  case 5:
  {
    constexpr std::array<int8_t, 5> B5 = {1, 1, 1, -1, 1};
    return assign(B5);
  }
  case 7:
  {
    constexpr std::array<int8_t, 7> B7 = {1, 1, 1, -1, -1, 1, -1};
    return assign(B7);
  }
  case 11:
  {
    constexpr std::array<int8_t, 11> B11 = {1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1};
    return assign(B11);
  }
  case 13:
  {
    constexpr std::array<int8_t, 13> B13 = {1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1};
    return assign(B13);
  }
  default:
    return std::unexpected(error_e::invalid_size);
  }
}

// Generate a maximal-length LFSR M-sequence of length (2^degree - 1) as BPSK +/-1 values
// or unpacked 0/1 bits. `poly_mask` specifies feedback taps (e.g. degree 5: 0b10100 -> x^5 + x^2 + 1).
constexpr auto fill_m_sequence_bits(
    unsigned degree,
    uint32_t poly_mask,
    uint32_t seed,
    std::span<uint8_t> bits_out) noexcept -> result_t<std::size_t>
{
  if (degree < 2 || degree > 24 || seed == 0U)
  {
    return std::unexpected(error_e::invalid_argument);
  }
  const uint32_t state_mask = (1U << degree) - 1U;
  uint32_t reg = seed & state_mask;
  if (reg == 0U)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  for (std::size_t i = 0; i < bits_out.size(); ++i)
  {
    bits_out[i] = static_cast<uint8_t>(reg & 1U);
    const uint32_t fb_bits = reg & poly_mask;
    uint32_t parity = 0U;
    uint32_t tmp = fb_bits;
    while (tmp != 0U)
    {
      parity ^= (tmp & 1U);
      tmp >>= 1U;
    }
    reg = (reg >> 1U) | (parity << (degree - 1U));
  }
  return bits_out.size();
}

// Generate a Gold code sequence (XOR of two preferred-pair LFSR M-sequences) mapped to BPSK (+1 for 0, -1 for 1).
template <real_sample_c T = float>
constexpr auto fill_gold_sequence(
    unsigned degree,
    uint32_t poly_a,
    uint32_t seed_a,
    uint32_t poly_b,
    uint32_t seed_b,
    std::span<T> bpsk_out) noexcept -> result_t<std::size_t>
{
  if (degree < 3 || degree > 24 || seed_a == 0U || seed_b == 0U)
  {
    return std::unexpected(error_e::invalid_argument);
  }
  const uint32_t mask = (1U << degree) - 1U;
  uint32_t ra = seed_a & mask;
  uint32_t rb = seed_b & mask;
  if (ra == 0U || rb == 0U)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  auto step_lfsr = [degree](uint32_t& reg, uint32_t poly) noexcept -> uint32_t
  {
    const uint32_t out_bit = reg & 1U;
    uint32_t tmp = reg & poly;
    uint32_t parity = 0U;
    while (tmp != 0U)
    {
      parity ^= (tmp & 1U);
      tmp >>= 1U;
    }
    reg = (reg >> 1U) | (parity << (degree - 1U));
    return out_bit;
  };

  for (std::size_t i = 0; i < bpsk_out.size(); ++i)
  {
    const uint32_t bit = step_lfsr(ra, poly_a) ^ step_lfsr(rb, poly_b);
    bpsk_out[i] = (bit == 0U) ? T{1} : T{-1};
  }
  return bpsk_out.size();
}

// Generate a Zadoff-Chu Constant-Amplitude Zero-Autocorrelation (CAZAC) sequence:
// z[n] = exp(-j * pi * root * n * (n + (N & 1)) / N), requiring gcd(root, N) == 1.
// Used extensively for LTE / 5G NR PSS, PRACH, and precision ToA/CFO estimation.
template <real_sample_c T = float>
constexpr auto fill_zadoff_chu(
    std::size_t root,
    std::span<std::complex<T>> out) noexcept -> result_t<void>
{
  const std::size_t n_zc = out.size();
  if (n_zc < 2 || root == 0 || root >= n_zc || std::gcd(root, n_zc) != 1)
  {
    return std::unexpected(error_e::invalid_argument);
  }

  const uint64_t mod_2n = 2ULL * static_cast<uint64_t>(n_zc);
  const uint64_t odd_shift = static_cast<uint64_t>(n_zc & 1U);
  for (std::size_t n = 0; n < n_zc; ++n)
  {
    const uint64_t nu = static_cast<uint64_t>(n);
    const uint64_t prod = ((static_cast<uint64_t>(root) % mod_2n) * ((nu * (nu + odd_shift)) % mod_2n)) % mod_2n;
    const double angle = -PI<double> * static_cast<double>(prod) / static_cast<double>(n_zc);
    const auto sc = cx::sincos_double(angle);
    out[n] = {static_cast<T>(sc.cos), static_cast<T>(sc.sin)};
  }
  return {};
}

template <real_sample_c T = float>
struct frame_detection_t
{
  bool detected = false;
  std::size_t end_sample_index = 0; // Index of the final preamble sample inside the scanned span
  T score = T{0};                   // Normalized Cauchy-Schwarz correlation |<w, p>|^2 / (||w||^2 * ||p||^2) in [0, 1]
  T gain_real = T{1};               // Real part of LS channel tap <w, p> / ||p||^2
  T gain_imag = T{0};               // Imag part of LS channel tap <w, p> / ||p||^2

  [[nodiscard]] constexpr auto channel_gain() const noexcept -> std::complex<T>
  {
    return {gain_real, gain_imag};
  }
};

#if SIG_HOSTED

// Streaming energy-normalized preamble / sync-word frame detector.
//
// Evaluates normalized inner product |sum_{k=0}^{L-1} w[k] * conj(p[k])|^2 / (||w||^2 * ||p||^2)
// via `mirrored_delay_t` + `sig::simd::dot_conj_product` & `sig::simd::energy`, making
// detection threshold `threshold` (typically ~0.65..0.85) completely invariant to RX gain!
// Also returns the complex LS channel tap `channel_gain` so the caller can immediately
// derotate initial phase offset before handing off to a Costas loop. Zero runtime heap allocs.
template <real_sample_c T = float>
class frame_correlator_t
{
public:
  using complex_t = std::complex<T>;

  frame_correlator_t() noexcept = default;

  explicit frame_correlator_t(std::span<const complex_t> preamble, T threshold = T{0.70}) noexcept
  {
    sig::detail::check_constructor_settings(configure(preamble, threshold));
  }

  [[nodiscard]] auto configure(std::span<const complex_t> preamble, T threshold = T{0.70}) noexcept -> result_t<void>
  {
    m_valid = false;
    if (preamble.empty() || threshold <= T{0} || threshold > T{1})
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (!m_preamble.resize(preamble.size()) || !m_delay.configure(preamble.size()))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    std::copy_n(preamble.data(), preamble.size(), m_preamble.data());
    T p_energy = T{0};
    for (const auto& c : preamble)
    {
      p_energy += c.real() * c.real() + c.imag() * c.imag();
    }
    if (p_energy <= T{1e-12})
    {
      return std::unexpected(error_e::invalid_argument);
    }

    m_preamble_energy = p_energy;
    m_inv_preamble_energy = T{1} / p_energy;
    m_threshold = threshold;
    reset();
    m_valid = true;
    return {};
  }

  auto reset() noexcept -> void
  {
    m_delay.reset();
    m_samples_seen = 0;
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto length() const noexcept -> std::size_t
  {
    return m_preamble.size();
  }

  // Push one sample and return instantaneous correlation metric & trigger status.
  [[nodiscard]] auto step(complex_t rx) noexcept -> frame_detection_t<T>
  {
    m_delay.push(rx);
    ++m_samples_seen;
    if (m_samples_seen < m_preamble.size())
    {
      return {};
    }

    const auto win = m_delay.window();
    complex_t corr{};
    T win_energy{};
    if constexpr (std::is_same_v<T, float>)
    {
      corr = simd::dot_conj_product(win, m_preamble.span());
      win_energy = simd::energy(win);
    }
    else
    {
      for (std::size_t i = 0; i < m_preamble.size(); ++i)
      {
        corr += win[i] * std::conj(m_preamble[i]);
        win_energy += std::norm(win[i]);
      }
    }

    if (win_energy <= T{1e-15})
    {
      return {};
    }

    const T corr_mag2 = corr.real() * corr.real() + corr.imag() * corr.imag();
    const T score = corr_mag2 / (win_energy * m_preamble_energy);
    const complex_t gain = corr * m_inv_preamble_energy;
    return {
        .detected = (score >= m_threshold),
        .end_sample_index = 0,
        .score = score,
        .gain_real = gain.real(),
        .gain_imag = gain.imag(),
    };
  }

  // Scan a block and return the highest-scoring peak exceeding `threshold` (if any).
  [[nodiscard]] auto find_best(std::span<const complex_t> rx_block) noexcept -> frame_detection_t<T>
  {
    frame_detection_t<T> best{};
    for (std::size_t i = 0; i < rx_block.size(); ++i)
    {
      auto cur = step(rx_block[i]);
      cur.end_sample_index = i;
      if (cur.detected && (!best.detected || cur.score > best.score))
      {
        best = cur;
      }
    }
    return best;
  }

private:
  aligned_buffer_t<complex_t> m_preamble;
  mirrored_delay_t<complex_t, std::dynamic_extent> m_delay;
  T m_preamble_energy = T{1};
  T m_inv_preamble_energy = T{1};
  T m_threshold = T{0.70};
  std::size_t m_samples_seen = 0;
  bool m_valid = false;
};

#endif // SIG_HOSTED

} // namespace sig
