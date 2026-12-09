// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "sig/core/config.hpp"
#include "sig/core/error.hpp"

namespace sig
{

// Compile-time Galois Field GF(2^M) arithmetic (M in [3, 8]).
//
// `PrimPoly` is the degree-M binary primitive polynomial including the x^M bit,
// e.g. 0x11D (x^8 + x^4 + x^3 + x^2 + 1, IEEE / DVB / ATSC) or
// 0x187 (x^8 + x^7 + x^2 + x + 1, CCSDS).
template <unsigned M, uint32_t PrimPoly>
class gf2m_t
{
  static_assert(M >= 3 && M <= 8, "gf2m_t M must be in [3, 8]");

public:
  static constexpr unsigned DEGREE = M;
  static constexpr std::size_t FIELD_SIZE = std::size_t{1} << M;
  static constexpr std::size_t ORDER = FIELD_SIZE - 1; // Multiplicative group size 2^M - 1
  static constexpr uint32_t PRIM_POLY = PrimPoly;

  [[nodiscard]] static constexpr auto add(uint8_t a, uint8_t b) noexcept -> uint8_t
  {
    return static_cast<uint8_t>(a ^ b);
  }

  [[nodiscard]] static constexpr auto exp_of(int32_t power) noexcept -> uint8_t
  {
    constexpr auto ord = static_cast<int32_t>(ORDER);
    int32_t r = power % ord;
    if (r < 0)
    {
      r += ord;
    }
    return TABLES.exp[static_cast<std::size_t>(r)];
  }

  [[nodiscard]] static constexpr auto log_of(uint8_t x) noexcept -> int32_t
  {
    return TABLES.log[x];
  }

  [[nodiscard]] static constexpr auto mul(uint8_t a, uint8_t b) noexcept -> uint8_t
  {
    if (a == 0U || b == 0U)
    {
      return 0U;
    }
    return TABLES.exp[static_cast<std::size_t>(TABLES.log[a] + TABLES.log[b])];
  }

  [[nodiscard]] static constexpr auto inv(uint8_t a) noexcept -> uint8_t
  {
    if (a == 0U)
    {
      return 0U;
    }
    return TABLES.exp[ORDER - static_cast<std::size_t>(TABLES.log[a])];
  }

  [[nodiscard]] static constexpr auto div(uint8_t a, uint8_t b) noexcept -> uint8_t
  {
    if (a == 0U || b == 0U)
    {
      return 0U;
    }
    const int32_t diff = static_cast<int32_t>(TABLES.log[a]) - static_cast<int32_t>(TABLES.log[b]);
    return TABLES.exp[static_cast<std::size_t>(diff < 0 ? (diff + static_cast<int32_t>(ORDER)) : diff)];
  }

  [[nodiscard]] static constexpr auto pow(uint8_t a, int32_t exponent) noexcept -> uint8_t
  {
    if (exponent == 0)
    {
      return 1U;
    }
    if (a == 0U)
    {
      return 0U;
    }
    return exp_of(static_cast<int32_t>(TABLES.log[a]) * exponent);
  }

private:
  struct tables_t
  {
    std::array<uint8_t, 2 * ORDER> exp{};
    std::array<uint16_t, FIELD_SIZE> log{};
  };

  static consteval auto make_tables() noexcept -> tables_t
  {
    tables_t t{};
    uint32_t x = 1U;
    for (std::size_t i = 0; i < ORDER; ++i)
    {
      t.exp[i] = static_cast<uint8_t>(x);
      t.exp[i + ORDER] = static_cast<uint8_t>(x);
      t.log[x] = static_cast<uint16_t>(i);
      x <<= 1;
      if ((x & FIELD_SIZE) != 0U)
      {
        x ^= PrimPoly;
      }
    }
    t.log[0] = 0U;
    return t;
  }

  static constexpr tables_t TABLES = make_tables();
};

using gf16_t = gf2m_t<4, 0x13U>;        // x^4 + x + 1
using gf32_t = gf2m_t<5, 0x25U>;        // x^5 + x^2 + 1
using gf64_t = gf2m_t<6, 0x43U>;        // x^6 + x + 1
using gf128_t = gf2m_t<7, 0x89U>;       // x^7 + x^3 + 1
using gf256_ieee_t = gf2m_t<8, 0x11DU>; // x^8 + x^4 + x^3 + x^2 + 1 (DVB / IEEE 802.16 / Optical / QR)
using gf256_ccsds_t = gf2m_t<8, 0x187U>; // x^8 + x^7 + x^2 + x + 1 (CCSDS)

// Systematic Reed-Solomon RS(N, K) codec over GF(2^M) correcting up to `T_Corr`
// symbol errors (or `2 * E_err + E_erase <= 2 * T_Corr` errors + erasures).
//
// - Natural block size: N_MAX = 2^M - 1, K_MAX = N_MAX - 2 * T_Corr.
// - Shortened RS(N_MAX - s, K_MAX - s) is supported automatically by passing
//   any message length `k` in [1, K_MAX] to `encode` and codeword length
//   `k + 2 * T_Corr` to `decode`!
// - `constexpr`-capable and strictly zero heap allocations.
template <unsigned M = 8, std::size_t T_Corr = 16, uint32_t PrimPoly = 0x11DU, int32_t Fcr = 1>
class reed_solomon_t
{
  static_assert(M >= 3 && M <= 8, "reed_solomon_t M must be in [3, 8]");
  static_assert(T_Corr >= 1 && (2 * T_Corr) < ((std::size_t{1} << M) - 1),
                "2 * T_Corr must be strictly less than 2^M - 1");

public:
  using gf_t = gf2m_t<M, PrimPoly>;

  static constexpr std::size_t N_MAX = gf_t::ORDER;
  static constexpr std::size_t PARITY_LEN = 2 * T_Corr;
  static constexpr std::size_t K_MAX = N_MAX - PARITY_LEN;
  static constexpr std::size_t MAX_CORRECTABLE = T_Corr;

  // Encode `msg` (length k in [1, K_MAX]) systematically into `codeword_out` (length k + 2 * T_Corr):
  // `codeword_out[0..k-1] = msg`, `codeword_out[k..k+2*T_Corr-1] = parity`.
  [[nodiscard]] static constexpr auto encode(
      std::span<const uint8_t> msg,
      std::span<uint8_t> codeword_out) noexcept -> result_t<std::size_t>
  {
    if (msg.empty() || msg.size() > K_MAX)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t n = msg.size() + PARITY_LEN;
    if (codeword_out.size() < n)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    constexpr uint8_t SYM_MASK = static_cast<uint8_t>(gf_t::FIELD_SIZE - 1);
    std::array<uint8_t, PARITY_LEN> parity{};
    for (std::size_t j = 0; j < msg.size(); ++j)
    {
      const uint8_t sym = static_cast<uint8_t>(msg[j] & SYM_MASK);
      const uint8_t fb = static_cast<uint8_t>(sym ^ parity[0]);
      for (std::size_t i = 0; i + 1 < PARITY_LEN; ++i)
      {
        parity[i] = static_cast<uint8_t>(parity[i + 1] ^ gf_t::mul(fb, GEN[i + 1]));
      }
      parity[PARITY_LEN - 1] = gf_t::mul(fb, GEN[PARITY_LEN]);
    }

    // Copy message after parity calculation so `msg` and `codeword_out.first(k)` may alias.
    for (std::size_t j = 0; j < msg.size(); ++j)
    {
      codeword_out[j] = static_cast<uint8_t>(msg[j] & SYM_MASK);
    }
    for (std::size_t i = 0; i < PARITY_LEN; ++i)
    {
      codeword_out[msg.size() + i] = parity[i];
    }
    return n;
  }

  // In-place Berlekamp-Massey + Chien + Forney decoder with optional erasure positions.
  // Returns total number of corrected symbols (errors + non-zero erasures), or
  // `error_e::not_converged` when the error pattern exceeds decoding radius.
  [[nodiscard]] static constexpr auto decode(
      std::span<uint8_t> codeword_inout,
      std::span<const std::size_t> erasure_indices = {}) noexcept -> result_t<std::size_t>
  {
    const std::size_t n = codeword_inout.size();
    if (n <= PARITY_LEN || n > N_MAX)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (erasure_indices.size() > PARITY_LEN)
    {
      return std::unexpected(error_e::not_converged);
    }

    constexpr uint8_t SYM_MASK = static_cast<uint8_t>(gf_t::FIELD_SIZE - 1);
    for (std::size_t j = 0; j < n; ++j)
    {
      codeword_inout[j] = static_cast<uint8_t>(codeword_inout[j] & SYM_MASK);
    }

    // 1. Evaluate syndromes S_i = C(alpha^(Fcr + i)) for i = 0 .. 2*T_Corr - 1.
    std::array<uint8_t, PARITY_LEN> synd{};
    bool all_zero = true;
    for (std::size_t i = 0; i < PARITY_LEN; ++i)
    {
      const uint8_t root = gf_t::exp_of(Fcr + static_cast<int32_t>(i));
      uint8_t acc = 0U;
      for (std::size_t j = 0; j < n; ++j)
      {
        acc = static_cast<uint8_t>(gf_t::mul(acc, root) ^ codeword_inout[j]);
      }
      synd[i] = acc;
      if (acc != 0U)
      {
        all_zero = false;
      }
    }
    if (all_zero)
    {
      return std::size_t{0};
    }

    // 2. Build erasure locator polynomial Gamma(z) = prod (1 + X_e * z), deduplicating indices.
    std::array<uint8_t, PARITY_LEN + 1> lambda{};
    lambda[0] = 1U;
    std::size_t num_erasures = 0;
    for (std::size_t e = 0; e < erasure_indices.size(); ++e)
    {
      const std::size_t idx = erasure_indices[e];
      if (idx >= n)
      {
        return std::unexpected(error_e::invalid_argument);
      }
      bool dup = false;
      for (std::size_t prev = 0; prev < e; ++prev)
      {
        if (erasure_indices[prev] == idx)
        {
          dup = true;
          break;
        }
      }
      if (dup)
      {
        continue;
      }
      const auto p = static_cast<int32_t>(n - 1 - idx);
      const uint8_t xe = gf_t::exp_of(p);
      for (std::size_t d = num_erasures + 1; d > 0; --d)
      {
        lambda[d] = static_cast<uint8_t>(lambda[d] ^ gf_t::mul(xe, lambda[d - 1]));
      }
      ++num_erasures;
    }

    // 3. Erasure-initialized Berlekamp-Massey for combined locator Lambda(z).
    std::array<uint8_t, PARITY_LEN + 1> b_poly = lambda;
    std::size_t l_deg = num_erasures;
    std::size_t m_shift = 1;
    uint8_t b_prev = 1U;

    for (std::size_t r = num_erasures; r < PARITY_LEN; ++r)
    {
      uint8_t disc = synd[r];
      for (std::size_t i = 1; i <= l_deg; ++i)
      {
        disc = static_cast<uint8_t>(disc ^ gf_t::mul(lambda[i], synd[r - i]));
      }

      if (disc == 0U)
      {
        ++m_shift;
      }
      else
      {
        auto t_poly = lambda;
        const uint8_t scale = gf_t::div(disc, b_prev);
        for (std::size_t i = 0; i + m_shift <= PARITY_LEN; ++i)
        {
          if (b_poly[i] != 0U)
          {
            t_poly[i + m_shift] = static_cast<uint8_t>(t_poly[i + m_shift] ^ gf_t::mul(scale, b_poly[i]));
          }
        }
        if (2 * l_deg <= r + num_erasures)
        {
          l_deg = r + 1 + num_erasures - l_deg;
          b_poly = lambda;
          b_prev = disc;
          m_shift = 1;
        }
        else
        {
          ++m_shift;
        }
        lambda = t_poly;
      }
    }

    std::size_t deg_lambda = 0;
    for (std::size_t i = 1; i <= PARITY_LEN; ++i)
    {
      if (lambda[i] != 0U)
      {
        deg_lambda = i;
      }
    }
    if (deg_lambda != l_deg || deg_lambda > PARITY_LEN)
    {
      return std::unexpected(error_e::not_converged);
    }

    // 4. Chien search across active codeword positions j in [0, n).
    std::array<std::size_t, PARITY_LEN> err_pos{};
    std::array<int32_t, PARITY_LEN> err_deg{};
    std::size_t found = 0;

    for (std::size_t j = 0; j < n; ++j)
    {
      const auto p = static_cast<int32_t>(n - 1 - j);
      const uint8_t z0 = gf_t::exp_of(-p); // X^{-1} = alpha^{-p}
      uint8_t val = 1U;
      uint8_t z_pow = z0;
      for (std::size_t i = 1; i <= deg_lambda; ++i)
      {
        val = static_cast<uint8_t>(val ^ gf_t::mul(lambda[i], z_pow));
        z_pow = gf_t::mul(z_pow, z0);
      }
      if (val == 0U)
      {
        if (found >= PARITY_LEN)
        {
          return std::unexpected(error_e::not_converged);
        }
        err_pos[found] = j;
        err_deg[found] = p;
        ++found;
      }
    }

    if (found != deg_lambda)
    {
      return std::unexpected(error_e::not_converged);
    }

    // 5. Error evaluator Omega(z) = (S(z) * Lambda(z)) mod z^(2 * T_Corr).
    std::array<uint8_t, PARITY_LEN> omega{};
    for (std::size_t k = 0; k < PARITY_LEN; ++k)
    {
      uint8_t acc = 0U;
      const std::size_t lim = k < deg_lambda ? k : deg_lambda;
      for (std::size_t i = 0; i <= lim; ++i)
      {
        acc = static_cast<uint8_t>(acc ^ gf_t::mul(lambda[i], synd[k - i]));
      }
      omega[k] = acc;
    }

    // 6. Forney error magnitudes: e_u = X_u^(1 - Fcr) * Omega(z0) / Lambda'(z0).
    std::size_t corrected_non_zero = 0;
    for (std::size_t u = 0; u < found; ++u)
    {
      const int32_t p = err_deg[u];
      const uint8_t z0 = gf_t::exp_of(-p);
      const uint8_t z0_sq = gf_t::mul(z0, z0);

      uint8_t num = 0U;
      uint8_t z_pow = 1U;
      for (std::size_t k = 0; k < PARITY_LEN; ++k)
      {
        num = static_cast<uint8_t>(num ^ gf_t::mul(omega[k], z_pow));
        z_pow = gf_t::mul(z_pow, z0);
      }

      uint8_t den = 0U;
      uint8_t z_even = 1U;
      for (std::size_t i = 1; i <= deg_lambda; i += 2)
      {
        den = static_cast<uint8_t>(den ^ gf_t::mul(lambda[i], z_even));
        z_even = gf_t::mul(z_even, z0_sq);
      }
      if (den == 0U)
      {
        return std::unexpected(error_e::not_converged);
      }

      const uint8_t phase = gf_t::exp_of(p * (1 - Fcr));
      const uint8_t mag = gf_t::mul(phase, gf_t::div(num, den));
      codeword_inout[err_pos[u]] = static_cast<uint8_t>(codeword_inout[err_pos[u]] ^ mag);
      if (mag != 0U)
      {
        ++corrected_non_zero;
      }
    }

    // 7. Re-check syndromes to guarantee the corrected word is a valid codeword.
    for (std::size_t i = 0; i < PARITY_LEN; ++i)
    {
      const uint8_t root = gf_t::exp_of(Fcr + static_cast<int32_t>(i));
      uint8_t acc = 0U;
      for (std::size_t j = 0; j < n; ++j)
      {
        acc = static_cast<uint8_t>(gf_t::mul(acc, root) ^ codeword_inout[j]);
      }
      if (acc != 0U)
      {
        return std::unexpected(error_e::not_converged);
      }
    }

    return corrected_non_zero;
  }

private:
  // Generator polynomial g(x) = prod_{i=0}^{2*T_Corr - 1} (x + alpha^(Fcr + i)),
  // stored descending from x^(2*T_Corr) (`GEN[0] == 1`) down to x^0 (`GEN[2*T_Corr]`).
  static consteval auto make_generator() noexcept -> std::array<uint8_t, PARITY_LEN + 1>
  {
    std::array<uint8_t, PARITY_LEN + 1> g{};
    g[0] = 1U;
    for (std::size_t i = 0; i < PARITY_LEN; ++i)
    {
      const uint8_t root = gf_t::exp_of(Fcr + static_cast<int32_t>(i));
      for (std::size_t j = i + 1; j > 0; --j)
      {
        g[j] = static_cast<uint8_t>(g[j] ^ gf_t::mul(g[j - 1], root));
      }
    }
    return g;
  }

  static constexpr std::array<uint8_t, PARITY_LEN + 1> GEN = make_generator();
};

// Standard Reed-Solomon aliases:
using rs_255_223_dvb_t = reed_solomon_t<8, 16, 0x11DU, 0>;    // DVB-T / DVB-S RS(255, 223), t = 16, Fcr = 0
using rs_255_223_ccsds_t = reed_solomon_t<8, 16, 0x187U, 112>; // CCSDS RS(255, 223), t = 16 (conventional root alpha^112, step 1)
using rs_255_239_t = reed_solomon_t<8, 8, 0x11DU, 1>;         // ITU-T G.975 / Optical RS(255, 239), t = 8

// Binary narrow-sense primitive BCH(2^M - 1, K, T_Corr) codec over GF(2) (unpacked {0, 1} bits).
//
// Constructs the exact binary generator polynomial g(x) = lcm(m_1(x), m_3(x), ..., m_{2t-1}(x))
// at compile time via cyclotomic cosets in GF(2^M), supports shortened BCH blocks,
// and decodes up to `T_Corr` bit errors with zero heap allocations.
template <unsigned M, std::size_t T_Corr, uint32_t PrimPoly>
class bch_codec_t
{
  static_assert(M >= 3 && M <= 8, "bch_codec_t M must be in [3, 8]");
  static_assert(T_Corr >= 1 && (2 * T_Corr) < ((std::size_t{1} << M) - 1),
                "2 * T_Corr must be strictly less than 2^M - 1");

public:
  using gf_t = gf2m_t<M, PrimPoly>;
  static constexpr std::size_t N_MAX = gf_t::ORDER;

private:
  struct gen_info_t
  {
    std::array<uint8_t, N_MAX + 1> coeffs{}; // coeffs[0] == 1 (x^deg) .. coeffs[deg] (x^0)
    std::size_t degree = 0;
  };

  static consteval auto make_bch_generator() noexcept -> gen_info_t
  {
    std::array<bool, N_MAX> coset_used{};
    std::size_t deg = 0;
    for (std::size_t e = 1; e <= 2 * T_Corr - 1; e += 2)
    {
      std::size_t c = e % N_MAX;
      while (!coset_used[c])
      {
        coset_used[c] = true;
        ++deg;
        c = (c * 2) % N_MAX;
      }
    }

    // Multiply (x + alpha^c) over GF(2^M) for all roots c in the union of cyclotomic cosets.
    std::array<uint8_t, N_MAX + 1> poly{};
    poly[0] = 1U;
    std::size_t cur_deg = 0;
    for (std::size_t c = 0; c < N_MAX; ++c)
    {
      if (!coset_used[c])
      {
        continue;
      }
      const uint8_t root = gf_t::exp_of(static_cast<int32_t>(c));
      ++cur_deg;
      for (std::size_t j = cur_deg; j > 0; --j)
      {
        poly[j] = static_cast<uint8_t>(poly[j] ^ gf_t::mul(poly[j - 1], root));
      }
    }

    gen_info_t info{};
    info.degree = deg;
    for (std::size_t j = 0; j <= deg; ++j)
    {
      info.coeffs[j] = static_cast<uint8_t>(poly[j] & 1U);
    }
    return info;
  }

  static constexpr gen_info_t GEN_INFO = make_bch_generator();

public:
  static constexpr std::size_t PARITY_BITS = GEN_INFO.degree;
  static constexpr std::size_t K_MAX = N_MAX - PARITY_BITS;
  static constexpr std::size_t MAX_CORRECTABLE = T_Corr;

  // Systematic binary BCH encode: `msg_bits` (length k in [1, K_MAX]) -> `codeword_bits` (length k + PARITY_BITS).
  [[nodiscard]] static constexpr auto encode(
      std::span<const uint8_t> msg_bits,
      std::span<uint8_t> codeword_bits) noexcept -> result_t<std::size_t>
  {
    if (msg_bits.empty() || msg_bits.size() > K_MAX)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t n = msg_bits.size() + PARITY_BITS;
    if (codeword_bits.size() < n)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    std::array<uint8_t, PARITY_BITS> parity{};
    for (std::size_t j = 0; j < msg_bits.size(); ++j)
    {
      const uint8_t b = static_cast<uint8_t>(msg_bits[j] & 1U);
      const uint8_t fb = static_cast<uint8_t>(b ^ parity[0]);
      for (std::size_t i = 0; i + 1 < PARITY_BITS; ++i)
      {
        parity[i] = static_cast<uint8_t>(parity[i + 1] ^ (fb & GEN_INFO.coeffs[i + 1]));
      }
      parity[PARITY_BITS - 1] = static_cast<uint8_t>(fb & GEN_INFO.coeffs[PARITY_BITS]);
    }

    for (std::size_t j = 0; j < msg_bits.size(); ++j)
    {
      codeword_bits[j] = static_cast<uint8_t>(msg_bits[j] & 1U);
    }
    for (std::size_t i = 0; i < PARITY_BITS; ++i)
    {
      codeword_bits[msg_bits.size() + i] = parity[i];
    }
    return n;
  }

  // In-place Berlekamp-Massey + Chien decoder for binary BCH. Returns number of flipped bits.
  [[nodiscard]] static constexpr auto decode(std::span<uint8_t> codeword_bits) noexcept -> result_t<std::size_t>
  {
    const std::size_t n = codeword_bits.size();
    if (n <= PARITY_BITS || n > N_MAX)
    {
      return std::unexpected(error_e::invalid_size);
    }
    for (std::size_t j = 0; j < n; ++j)
    {
      codeword_bits[j] = static_cast<uint8_t>(codeword_bits[j] & 1U);
    }

    constexpr std::size_t SYND_LEN = 2 * T_Corr;
    std::array<uint8_t, SYND_LEN> synd{};
    bool all_zero = true;
    for (std::size_t i = 0; i < SYND_LEN; ++i)
    {
      const uint8_t root = gf_t::exp_of(static_cast<int32_t>(i + 1));
      uint8_t acc = 0U;
      for (std::size_t j = 0; j < n; ++j)
      {
        acc = static_cast<uint8_t>(gf_t::mul(acc, root) ^ codeword_bits[j]);
      }
      synd[i] = acc;
      if (acc != 0U)
      {
        all_zero = false;
      }
    }
    if (all_zero)
    {
      return std::size_t{0};
    }

    std::array<uint8_t, SYND_LEN + 1> lambda{};
    std::array<uint8_t, SYND_LEN + 1> b_poly{};
    lambda[0] = 1U;
    b_poly[0] = 1U;
    std::size_t l_deg = 0;
    std::size_t m_shift = 1;
    uint8_t b_prev = 1U;

    for (std::size_t r = 0; r < SYND_LEN; ++r)
    {
      uint8_t disc = synd[r];
      for (std::size_t i = 1; i <= l_deg; ++i)
      {
        disc = static_cast<uint8_t>(disc ^ gf_t::mul(lambda[i], synd[r - i]));
      }
      if (disc == 0U)
      {
        ++m_shift;
      }
      else
      {
        auto t_poly = lambda;
        const uint8_t scale = gf_t::div(disc, b_prev);
        for (std::size_t i = 0; i + m_shift <= SYND_LEN; ++i)
        {
          if (b_poly[i] != 0U)
          {
            t_poly[i + m_shift] = static_cast<uint8_t>(t_poly[i + m_shift] ^ gf_t::mul(scale, b_poly[i]));
          }
        }
        if (2 * l_deg <= r)
        {
          l_deg = r + 1 - l_deg;
          b_poly = lambda;
          b_prev = disc;
          m_shift = 1;
        }
        else
        {
          ++m_shift;
        }
        lambda = t_poly;
      }
    }

    std::size_t deg_lambda = 0;
    for (std::size_t i = 1; i <= SYND_LEN; ++i)
    {
      if (lambda[i] != 0U)
      {
        deg_lambda = i;
      }
    }
    if (deg_lambda != l_deg || deg_lambda > T_Corr)
    {
      return std::unexpected(error_e::not_converged);
    }

    std::array<std::size_t, T_Corr> err_pos{};
    std::size_t found = 0;
    for (std::size_t j = 0; j < n; ++j)
    {
      const auto p = static_cast<int32_t>(n - 1 - j);
      const uint8_t z0 = gf_t::exp_of(-p);
      uint8_t val = 1U;
      uint8_t z_pow = z0;
      for (std::size_t i = 1; i <= deg_lambda; ++i)
      {
        val = static_cast<uint8_t>(val ^ gf_t::mul(lambda[i], z_pow));
        z_pow = gf_t::mul(z_pow, z0);
      }
      if (val == 0U)
      {
        if (found >= T_Corr)
        {
          return std::unexpected(error_e::not_converged);
        }
        err_pos[found++] = j;
      }
    }

    if (found != deg_lambda)
    {
      return std::unexpected(error_e::not_converged);
    }

    for (std::size_t u = 0; u < found; ++u)
    {
      codeword_bits[err_pos[u]] ^= 1U;
    }

    for (std::size_t i = 0; i < SYND_LEN; ++i)
    {
      const uint8_t root = gf_t::exp_of(static_cast<int32_t>(i + 1));
      uint8_t acc = 0U;
      for (std::size_t j = 0; j < n; ++j)
      {
        acc = static_cast<uint8_t>(gf_t::mul(acc, root) ^ codeword_bits[j]);
      }
      if (acc != 0U)
      {
        return std::unexpected(error_e::not_converged);
      }
    }

    return found;
  }
};

using bch_15_7_t = bch_codec_t<4, 2, 0x13U>;    // BCH(15, 7), t = 2
using bch_31_21_t = bch_codec_t<5, 2, 0x25U>;   // BCH(31, 21), t = 2 (POCSAG / paging)
using bch_63_45_t = bch_codec_t<6, 3, 0x43U>;   // BCH(63, 45), t = 3 (CCSDS TC)
using bch_127_106_t = bch_codec_t<7, 3, 0x89U>; // BCH(127, 106), t = 3
using bch_255_231_t = bch_codec_t<8, 3, 0x11DU>; // BCH(255, 231), t = 3

} // namespace sig
