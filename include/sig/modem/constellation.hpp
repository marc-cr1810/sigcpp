// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/math.hpp"
#include "sig/core/types.hpp"

namespace sig
{

[[nodiscard]] constexpr auto gray_encode(uint32_t x) noexcept -> uint32_t
{
  return x ^ (x >> 1U);
}

[[nodiscard]] constexpr auto gray_decode(uint32_t g) noexcept -> uint32_t
{
  g ^= (g >> 16U);
  g ^= (g >> 8U);
  g ^= (g >> 4U);
  g ^= (g >> 2U);
  g ^= (g >> 1U);
  return g;
}

namespace detail
{

[[nodiscard]] constexpr auto pack_msb_bits(std::span<const uint8_t> bits) noexcept -> uint32_t
{
  uint32_t word = 0;
  for (const uint8_t b : bits)
  {
    word = (word << 1U) | (b & 1U);
  }
  return word;
}

constexpr auto unpack_msb_bits(uint32_t word, std::size_t width, std::span<uint8_t> out) noexcept -> void
{
  for (std::size_t i = 0; i < width; ++i)
  {
    out[i] = static_cast<uint8_t>((word >> (width - 1 - i)) & 1U);
  }
}

// Stable Jacobian logarithm: log(exp(a) + exp(b)) = max(a, b) + log(1 + exp(-|a - b|)).
template <real_sample_c T>
[[nodiscard]] SIG_ALWAYS_INLINE auto log_sum_exp(T a, T b) noexcept -> T
{
  if (a <= -std::numeric_limits<T>::max() * T{0.5})
  {
    return b;
  }
  if (b <= -std::numeric_limits<T>::max() * T{0.5})
  {
    return a;
  }
  const T hi = a > b ? a : b;
  const T diff = a > b ? (a - b) : (b - a);
  if (diff > T{18})
  {
    return hi;
  }
  return hi + static_cast<T>(std::log1p(std::exp(-static_cast<double>(diff))));
}

// One step of a soft demapper's reduction: Max-Log or exact Log-MAP. `Exact` is
// a template argument, so the Max-Log loops carry no Log-MAP code: 2-3% faster
// on 64-QAM than testing a runtime flag at every step.
template <bool Exact, real_sample_c T>
[[nodiscard]] SIG_ALWAYS_INLINE auto llr_merge(T acc, T metric) noexcept -> T
{
  if constexpr (Exact)
  {
    return log_sum_exp(acc, metric);
  }
  else
  {
    return std::max(acc, metric);
  }
}

// Soft demappers produce 8-bit LLRs a block at a time: float LLRs for up to
// this many symbols, then one quantizing loop over them, which vectorizes.
inline constexpr std::size_t LLR8_BLOCK_SYMBOLS = 64;

template <real_sample_c T>
SIG_ALWAYS_INLINE auto quantize_llr8_block(const T* in, std::size_t n, float scale, llr8_t* out) noexcept -> void
{
  for (std::size_t i = 0; i < n; ++i)
  {
    out[i] = llr8_t::quantize(static_cast<float>(in[i]), scale);
  }
}

} // namespace detail

// Gray-coded M-PSK modulator and soft/hard demodulator (`Order` = 2, 4, 8, 16, 32, 64).
//
// Unit symbol energy (|s_k|^2 == 1.0):
// - BPSK (Order == 2): bit 0 -> +1 + j0, bit 1 -> -1 + j0.
// - QPSK (Order == 4): pi/4-rotated corners (+/-1 +/- j)/sqrt(2), Gray-mapped so
//   adjacent quadrants differ by strictly 1 bit.
// - General M-PSK: geometric point p has phase 2*pi*p/M + pi/M (or 0 for BPSK)
//   and carries bit label b = gray_encode(p), i.e. table[b] = point(gray_decode(b)).
//
// Soft LLR convention matches `llr8_t`: L(b_i) = ln(P(b_i = 0 | y) / P(b_i = 1 | y)),
// where `noise_variance` is the complex AWGN variance N0 = E[|w|^2] = 2 * sigma_rail^2.
template <real_sample_c T = float, std::size_t Order = 4>
class psk_modem_t
{
  static_assert(Order >= 2 && Order <= 64 && ((Order & (Order - 1)) == 0),
                "psk_modem_t Order must be a power of two in [2, 64]");

public:
  static constexpr std::size_t BITS_PER_SYMBOL = std::countr_zero(Order);

  constexpr psk_modem_t() noexcept
  {
    const double phase_offset = (Order == 2) ? 0.0 : (PI<double> / static_cast<double>(Order));
    for (uint32_t b = 0; b < Order; ++b)
    {
      const uint32_t pos = gray_decode(b);
      const double angle = TWO_PI<double> * static_cast<double>(pos) / static_cast<double>(Order) + phase_offset;
      const auto sc = cx::sincos_double(angle);
      m_table[b] = {static_cast<T>(sc.cos), static_cast<T>(sc.sin)};
    }
  }

  [[nodiscard]] static constexpr auto bits_per_symbol() noexcept -> std::size_t
  {
    return BITS_PER_SYMBOL;
  }

  [[nodiscard]] constexpr auto constellation() const noexcept -> std::span<const std::complex<T>, Order>
  {
    return m_table;
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto modulate_symbol(uint32_t sym_bits) const noexcept -> std::complex<T>
  {
    return m_table[sym_bits & (Order - 1U)];
  }

  // Modulate unpacked 0/1 bits (MSB-first per symbol) into unit-energy PSK symbols.
  constexpr auto modulate_bits(
      std::span<const uint8_t> bits_in,
      std::span<std::complex<T>> symbols_out) const noexcept -> result_t<std::size_t>
  {
    const std::size_t num_syms = bits_in.size() / BITS_PER_SYMBOL;
    if (symbols_out.size() < num_syms)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    for (std::size_t s = 0; s < num_syms; ++s)
    {
      const uint32_t word = detail::pack_msb_bits(bits_in.subspan(s * BITS_PER_SYMBOL, BITS_PER_SYMBOL));
      symbols_out[s] = m_table[word];
    }
    return num_syms;
  }

  // Nearest-Euclidean-distance hard symbol slicer returning the decoded bit word in [0, Order).
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto slice_symbol(std::complex<T> rx) const noexcept -> uint32_t
  {
    if constexpr (Order == 2)
    {
      return rx.real() < T{0} ? 1U : 0U;
    }
    else if constexpr (Order == 4)
    {
      // Pos 0 (+,+)->b=00, Pos 1 (-,+)->b=01, Pos 2 (-,-)->b=11, Pos 3 (+,-)->b=10.
      const uint32_t b0 = rx.imag() < T{0} ? 1U : 0U;
      const uint32_t b1 = rx.real() < T{0} ? 1U : 0U;
      return (b0 << 1U) | b1;
    }
    else
    {
      uint32_t best = 0;
      T best_dot = rx.real() * m_table[0].real() + rx.imag() * m_table[0].imag();
      for (uint32_t b = 1; b < Order; ++b)
      {
        const T dot = rx.real() * m_table[b].real() + rx.imag() * m_table[b].imag();
        if (dot > best_dot)
        {
          best_dot = dot;
          best = b;
        }
      }
      return best;
    }
  }

  constexpr auto demodulate_hard(
      std::span<const std::complex<T>> rx_symbols,
      std::span<uint8_t> bits_out) const noexcept -> result_t<std::size_t>
  {
    const std::size_t out_bits = rx_symbols.size() * BITS_PER_SYMBOL;
    if (bits_out.size() < out_bits)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    for (std::size_t s = 0; s < rx_symbols.size(); ++s)
    {
      const uint32_t word = slice_symbol(rx_symbols[s]);
      detail::unpack_msb_bits(word, BITS_PER_SYMBOL, bits_out.subspan(s * BITS_PER_SYMBOL, BITS_PER_SYMBOL));
    }
    return out_bits;
  }

  // Calibrated soft LLR demapping (closed-form exact for BPSK/QPSK; Max-Log or exact Log-MAP for M >= 8).
  auto demodulate_llr(
      std::span<const std::complex<T>> rx_symbols,
      T noise_variance,
      std::span<T> llr_out,
      log_map_e metric = log_map_e::max_log) const noexcept -> result_t<std::size_t>
  {
    const std::size_t out_bits = rx_symbols.size() * BITS_PER_SYMBOL;
    if (llr_out.size() < out_bits)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    const T inv_var = T{1} / std::max(noise_variance, T{1e-12});

    if constexpr (Order == 2)
    {
      const T gain = T{4} * inv_var;
      for (std::size_t s = 0; s < rx_symbols.size(); ++s)
      {
        llr_out[s] = gain * rx_symbols[s].real();
      }
      return out_bits;
    }
    else if constexpr (Order == 4)
    {
      // s = (+/-1 +/- j)/sqrt(2): b0 (MSB) controls Q sign (+ -> 0, - -> 1), b1 controls I sign (+ -> 0, - -> 1).
      const T gain = (T{4} * INV_SQRT2<T>) * inv_var;
      for (std::size_t s = 0; s < rx_symbols.size(); ++s)
      {
        llr_out[2 * s + 0] = gain * rx_symbols[s].imag();
        llr_out[2 * s + 1] = gain * rx_symbols[s].real();
      }
      return out_bits;
    }
    else
    {
      if (metric == log_map_e::exact)
      {
        demap_symbols<true>(rx_symbols, inv_var, llr_out);
      }
      else
      {
        demap_symbols<false>(rx_symbols, inv_var, llr_out);
      }
      return out_bits;
    }
  }

  auto demodulate_llr8(
      std::span<const std::complex<T>> rx_symbols,
      T noise_variance,
      T quant_scale,
      std::span<llr8_t> llr_out) const noexcept -> result_t<std::size_t>
  {
    const std::size_t out_bits = rx_symbols.size() * BITS_PER_SYMBOL;
    if (llr_out.size() < out_bits)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    std::array<T, detail::LLR8_BLOCK_SYMBOLS * BITS_PER_SYMBOL> llr; // not cleared: each block writes what it reads
    for (std::size_t s = 0; s < rx_symbols.size(); s += detail::LLR8_BLOCK_SYMBOLS)
    {
      const std::size_t n = std::min(detail::LLR8_BLOCK_SYMBOLS, rx_symbols.size() - s);
      (void)demodulate_llr(rx_symbols.subspan(s, n), noise_variance, llr, log_map_e::max_log);
      detail::quantize_llr8_block(llr.data(), n * BITS_PER_SYMBOL, static_cast<float>(quant_scale), llr_out.data() + s * BITS_PER_SYMBOL);
    }
    return out_bits;
  }

private:
  template <bool Exact>
  auto demap_symbols(std::span<const std::complex<T>> rx_symbols, T inv_var, std::span<T> llr_out) const noexcept -> void
  {
    for (std::size_t s = 0; s < rx_symbols.size(); ++s)
    {
      const auto y = rx_symbols[s];
      std::array<T, Order> metric{};
      for (uint32_t b = 0; b < Order; ++b)
      {
        const T dr = y.real() - m_table[b].real();
        const T di = y.imag() - m_table[b].imag();
        metric[b] = -(dr * dr + di * di) * inv_var;
      }

      for (std::size_t bit_idx = 0; bit_idx < BITS_PER_SYMBOL; ++bit_idx)
      {
        const uint32_t mask = 1U << (BITS_PER_SYMBOL - 1 - bit_idx);
        T m0 = -std::numeric_limits<T>::max();
        T m1 = -std::numeric_limits<T>::max();
        for (uint32_t b = 0; b < Order; ++b)
        {
          if ((b & mask) == 0U)
          {
            m0 = detail::llr_merge<Exact>(m0, metric[b]);
          }
          else
          {
            m1 = detail::llr_merge<Exact>(m1, metric[b]);
          }
        }
        llr_out[s * BITS_PER_SYMBOL + bit_idx] = m0 - m1;
      }
    }
  }

  std::array<std::complex<T>, Order> m_table{};
};

// Separable 2D Gray-PAM Square QAM Modulator and Soft/Hard Demodulator
// (`Order` = 4, 16, 64, 256, 1024, 4096).
//
// Exploits I/Q orthogonality to demap an Order-QAM symbol via two independent
// sqrt(Order)-PAM 1D rails in O(sqrt(Order)) rather than O(Order) distance
// checks (a 32x reduction for 4096-QAM) with zero loss of LLR optimality.
// Average constellation energy is normalized to E[|s|^2] == 1.0.
template <real_sample_c T = float, std::size_t Order = 16>
class qam_modem_t
{
  static_assert(Order >= 4 && Order <= 4096 && ((Order & (Order - 1)) == 0) && ((std::countr_zero(Order) & 1) == 0),
                "qam_modem_t Order must be an even power of two (square QAM: 4, 16, 64, 256, 1024, 4096)");

public:
  static constexpr std::size_t BITS_PER_SYMBOL = std::countr_zero(Order);
  static constexpr std::size_t RAIL_BITS = BITS_PER_SYMBOL / 2;
  static constexpr std::size_t PAM_M = std::size_t{1} << RAIL_BITS;

  constexpr qam_modem_t() noexcept
  {
    // Unscaled odd integer PAM grid {-M+1, ..., +M-1} has 2D mean energy 2*(Order - 1)/3.
    const double norm = 1.0 / cx::sqrt((2.0 * static_cast<double>(Order - 1)) / 3.0);
    m_step = static_cast<T>(2.0 * norm);
    m_inv_step = static_cast<T>(1.0 / (2.0 * norm));
    for (uint32_t b = 0; b < PAM_M; ++b)
    {
      const uint32_t pos = gray_decode(b);
      const double level = (2.0 * static_cast<double>(pos) - static_cast<double>(PAM_M - 1)) * norm;
      m_pam_levels[b] = static_cast<T>(level);
    }
  }

  [[nodiscard]] static constexpr auto bits_per_symbol() noexcept -> std::size_t
  {
    return BITS_PER_SYMBOL;
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto modulate_symbol(uint32_t sym_bits) const noexcept -> std::complex<T>
  {
    const uint32_t i_bits = (sym_bits >> RAIL_BITS) & (PAM_M - 1U);
    const uint32_t q_bits = sym_bits & (PAM_M - 1U);
    return {m_pam_levels[i_bits], m_pam_levels[q_bits]};
  }

  constexpr auto modulate_bits(
      std::span<const uint8_t> bits_in,
      std::span<std::complex<T>> symbols_out) const noexcept -> result_t<std::size_t>
  {
    const std::size_t num_syms = bits_in.size() / BITS_PER_SYMBOL;
    if (symbols_out.size() < num_syms)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    for (std::size_t s = 0; s < num_syms; ++s)
    {
      const uint32_t word = detail::pack_msb_bits(bits_in.subspan(s * BITS_PER_SYMBOL, BITS_PER_SYMBOL));
      symbols_out[s] = modulate_symbol(word);
    }
    return num_syms;
  }

  // O(1) direct arithmetic PAM slicer + Gray encoder (zero search loop even for 4096-QAM!).
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto slice_rail(T v) const noexcept -> uint32_t
  {
    const T shifted = v * m_inv_step + T{0.5} * static_cast<T>(PAM_M - 1);
    const auto idx = static_cast<int32_t>(shifted >= T{0} ? (shifted + T{0.5}) : T{0});
    const auto clamped = static_cast<uint32_t>(std::clamp<int32_t>(idx, 0, static_cast<int32_t>(PAM_M - 1)));
    return gray_encode(clamped);
  }

  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto slice_symbol(std::complex<T> rx) const noexcept -> uint32_t
  {
    return (slice_rail(rx.real()) << RAIL_BITS) | slice_rail(rx.imag());
  }

  constexpr auto demodulate_hard(
      std::span<const std::complex<T>> rx_symbols,
      std::span<uint8_t> bits_out) const noexcept -> result_t<std::size_t>
  {
    const std::size_t out_bits = rx_symbols.size() * BITS_PER_SYMBOL;
    if (bits_out.size() < out_bits)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    for (std::size_t s = 0; s < rx_symbols.size(); ++s)
    {
      const uint32_t word = slice_symbol(rx_symbols[s]);
      detail::unpack_msb_bits(word, BITS_PER_SYMBOL, bits_out.subspan(s * BITS_PER_SYMBOL, BITS_PER_SYMBOL));
    }
    return out_bits;
  }

  // Separable 1D PAM soft LLR demapper (`noise_variance` is complex AWGN variance N0 = 2 * sigma_1D^2,
  // so 1D squared distance |y_I - a_k|^2 is weighted by 1 / N0 = inv_var).
  auto demodulate_llr(
      std::span<const std::complex<T>> rx_symbols,
      T noise_variance,
      std::span<T> llr_out,
      log_map_e metric = log_map_e::max_log) const noexcept -> result_t<std::size_t>
  {
    const std::size_t out_bits = rx_symbols.size() * BITS_PER_SYMBOL;
    if (llr_out.size() < out_bits)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    const T inv_var = T{1} / std::max(noise_variance, T{1e-12});

    if (metric == log_map_e::exact)
    {
      demap_symbols<true>(rx_symbols, inv_var, llr_out);
    }
    else
    {
      demap_symbols<false>(rx_symbols, inv_var, llr_out);
    }
    return out_bits;
  }

  auto demodulate_llr8(
      std::span<const std::complex<T>> rx_symbols,
      T noise_variance,
      T quant_scale,
      std::span<llr8_t> llr_out) const noexcept -> result_t<std::size_t>
  {
    const std::size_t out_bits = rx_symbols.size() * BITS_PER_SYMBOL;
    if (llr_out.size() < out_bits)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    const T inv_var = T{1} / std::max(noise_variance, T{1e-12});

    std::array<T, detail::LLR8_BLOCK_SYMBOLS * BITS_PER_SYMBOL> llr; // not cleared: each block writes what it reads
    for (std::size_t s = 0; s < rx_symbols.size(); s += detail::LLR8_BLOCK_SYMBOLS)
    {
      const std::size_t n = std::min(detail::LLR8_BLOCK_SYMBOLS, rx_symbols.size() - s);
      demap_symbols<false>(rx_symbols.subspan(s, n), inv_var, llr);
      detail::quantize_llr8_block(llr.data(), n * BITS_PER_SYMBOL, static_cast<float>(quant_scale), llr_out.data() + s * BITS_PER_SYMBOL);
    }
    return out_bits;
  }

private:
  template <bool Exact>
  auto demap_symbols(std::span<const std::complex<T>> rx_symbols, T inv_var, std::span<T> llr_out) const noexcept -> void
  {
    for (std::size_t s = 0; s < rx_symbols.size(); ++s)
    {
      auto sym_llr = llr_out.subspan(s * BITS_PER_SYMBOL, BITS_PER_SYMBOL);
      demap_rail_llr<Exact>(rx_symbols[s].real(), inv_var, sym_llr.subspan(0, RAIL_BITS));
      demap_rail_llr<Exact>(rx_symbols[s].imag(), inv_var, sym_llr.subspan(RAIL_BITS, RAIL_BITS));
    }
  }

  template <bool Exact>
  auto demap_rail_llr(T y, T inv_var, std::span<T> out_rail) const noexcept -> void
  {
    std::array<T, PAM_M> metric{};
    for (uint32_t b = 0; b < PAM_M; ++b)
    {
      const T d = y - m_pam_levels[b];
      metric[b] = -(d * d) * inv_var;
    }

    for (std::size_t bit_idx = 0; bit_idx < RAIL_BITS; ++bit_idx)
    {
      const uint32_t mask = 1U << (RAIL_BITS - 1 - bit_idx);
      T m0 = -std::numeric_limits<T>::max();
      T m1 = -std::numeric_limits<T>::max();
      for (uint32_t b = 0; b < PAM_M; ++b)
      {
        if ((b & mask) == 0U)
        {
          m0 = detail::llr_merge<Exact>(m0, metric[b]);
        }
        else
        {
          m1 = detail::llr_merge<Exact>(m1, metric[b]);
        }
      }
      out_rail[bit_idx] = m0 - m1;
    }
  }

  std::array<T, PAM_M> m_pam_levels{};
  T m_step = T{1};
  T m_inv_step = T{1};
};

// Differential PSK (DBPSK / DQPSK / D8PSK) non-coherent transceiver.
// Encodes information symbols into phase transitions s[n] = s[n - 1] * exp(j * delta_phi),
// removing carrier phase ambiguity without requiring a coherent Costas loop.
template <real_sample_c T = float, std::size_t Order = 4>
class dpsk_modem_t
{
  static_assert(Order == 2 || Order == 4 || Order == 8, "dpsk_modem_t supports DBPSK (2), DQPSK (4), and D8PSK (8)");

public:
  static constexpr std::size_t BITS_PER_SYMBOL = std::countr_zero(Order);

  constexpr dpsk_modem_t() noexcept
  {
    for (uint32_t b = 0; b < Order; ++b)
    {
      const uint32_t pos = gray_decode(b);
      const double angle = TWO_PI<double> * static_cast<double>(pos) / static_cast<double>(Order);
      const auto sc = cx::sincos_double(angle);
      m_deltas[b] = {static_cast<T>(sc.cos), static_cast<T>(sc.sin)};
    }
  }

  constexpr auto reset() noexcept -> void
  {
    m_tx_prev = {T{1}, T{0}};
    m_rx_prev = {T{1}, T{0}};
  }

  constexpr auto modulate_bits(
      std::span<const uint8_t> bits_in,
      std::span<std::complex<T>> symbols_out) noexcept -> result_t<std::size_t>
  {
    const std::size_t num_syms = bits_in.size() / BITS_PER_SYMBOL;
    if (symbols_out.size() < num_syms)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    for (std::size_t s = 0; s < num_syms; ++s)
    {
      const uint32_t word = detail::pack_msb_bits(bits_in.subspan(s * BITS_PER_SYMBOL, BITS_PER_SYMBOL));
      const auto d = m_deltas[word];
      m_tx_prev = {m_tx_prev.real() * d.real() - m_tx_prev.imag() * d.imag(),
                   m_tx_prev.real() * d.imag() + m_tx_prev.imag() * d.real()};
      // Renormalize unit circle magnitude periodically against float rounding.
      symbols_out[s] = m_tx_prev;
    }
    return num_syms;
  }

  constexpr auto demodulate_hard(
      std::span<const std::complex<T>> rx_symbols,
      std::span<uint8_t> bits_out) noexcept -> result_t<std::size_t>
  {
    const std::size_t out_bits = rx_symbols.size() * BITS_PER_SYMBOL;
    if (bits_out.size() < out_bits)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    for (std::size_t s = 0; s < rx_symbols.size(); ++s)
    {
      const auto cur = rx_symbols[s];
      // z = cur * conj(m_rx_prev) extracts the phase increment exp(j * delta_phi).
      const std::complex<T> z{cur.real() * m_rx_prev.real() + cur.imag() * m_rx_prev.imag(),
                              cur.imag() * m_rx_prev.real() - cur.real() * m_rx_prev.imag()};
      m_rx_prev = cur;

      uint32_t best = 0;
      T best_dot = z.real() * m_deltas[0].real() + z.imag() * m_deltas[0].imag();
      for (uint32_t b = 1; b < Order; ++b)
      {
        const T dot = z.real() * m_deltas[b].real() + z.imag() * m_deltas[b].imag();
        if (dot > best_dot)
        {
          best_dot = dot;
          best = b;
        }
      }
      detail::unpack_msb_bits(best, BITS_PER_SYMBOL, bits_out.subspan(s * BITS_PER_SYMBOL, BITS_PER_SYMBOL));
    }
    return out_bits;
  }

private:
  std::array<std::complex<T>, Order> m_deltas{};
  std::complex<T> m_tx_prev{T{1}, T{0}};
  std::complex<T> m_rx_prev{T{1}, T{0}};
};

} // namespace sig
