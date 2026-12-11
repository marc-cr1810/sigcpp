// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "sig/core/buffer.hpp"
#include "sig/core/config.hpp"
#include "sig/core/error.hpp"
#include "sig/core/types.hpp"
#include "sig/fec/crc.hpp"
#include "sig/fec/interleaver.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

#if SIG_HOSTED

// 3GPP TS 36.212 rate-1/3 Parallel Concatenated Convolutional Code (PCCC) Turbo Encoder.
//
// Constituent 8-state RSC encoders use G(D) = [1, (1 + D + D^3) / (1 + D^2 + D^3)]
// coupled through a contention-free QPP interleaver (`qpp_interleaver_t`), with
// dual trellis termination producing `3 * K + 12` coded bits:
// - `[0 .. 3*K - 1]`: triples (x_k, z_k, z'_k)
// - `[3*K .. 3*K + 5]`: Encoder 1 termination pairs (x_K, z_K, x_{K+1}, z_{K+1}, x_{K+2}, z_{K+2})
// - `[3*K + 6 .. 3*K + 11]`: Encoder 2 termination pairs (x'_K, z'_K, x'_{K+1}, z'_{K+1}, x'_{K+2}, z'_{K+2})
class turbo_encoder_t
{
public:
  static constexpr std::size_t TAIL_BITS = 12;

  turbo_encoder_t() noexcept = default;

  explicit turbo_encoder_t(std::size_t lte_block_size) noexcept
  {
    sig::detail::check_constructor_settings(configure_lte(lte_block_size));
  }

  turbo_encoder_t(std::size_t block_size, uint32_t qpp_f1, uint32_t qpp_f2) noexcept
  {
    sig::detail::check_constructor_settings(configure(block_size, qpp_f1, qpp_f2));
  }

  [[nodiscard]] auto configure_lte(std::size_t lte_block_size) noexcept -> result_t<void>
  {
    const auto p = lookup_lte_qpp(lte_block_size);
    if (!p)
    {
      m_valid = false;
      return std::unexpected(p.error());
    }
    return configure(p->block_size, p->f1, p->f2);
  }

  [[nodiscard]] auto configure(std::size_t block_size, uint32_t qpp_f1, uint32_t qpp_f2) noexcept -> result_t<void>
  {
    m_valid = false;
    if (const auto r = m_qpp.configure(block_size, qpp_f1, qpp_f2); !r)
    {
      return r;
    }
    if (!m_interleaved.resize(block_size) ||
        !m_par1.resize(block_size) ||
        !m_par2.resize(block_size))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto block_size() const noexcept -> std::size_t
  {
    return m_qpp.size();
  }

  [[nodiscard]] auto coded_size() const noexcept -> std::size_t
  {
    return 3 * m_qpp.size() + TAIL_BITS;
  }

  // Encode `block_size()` unpacked {0, 1} bits into `coded_size()` unpacked {0, 1} bits (zero heap).
  [[nodiscard]] auto encode(
      std::span<const uint8_t> info_bits,
      std::span<uint8_t> coded_out) noexcept -> result_t<std::size_t>
  {
    if (!m_valid)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t k = m_qpp.size();
    const std::size_t n_out = 3 * k + TAIL_BITS;
    if (info_bits.size() < k || coded_out.size() < n_out)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    (void)m_qpp.interleave(info_bits.first(k), m_interleaved.span());

    std::array<uint8_t, 6> tail1{};
    std::array<uint8_t, 6> tail2{};
    encode_rsc_constituent(info_bits.first(k), m_par1.span(), tail1);
    encode_rsc_constituent(m_interleaved.span(), m_par2.span(), tail2);

    for (std::size_t i = 0; i < k; ++i)
    {
      coded_out[3 * i + 0] = static_cast<uint8_t>(info_bits[i] & 1U);
      coded_out[3 * i + 1] = m_par1[i];
      coded_out[3 * i + 2] = m_par2[i];
    }
    for (std::size_t t = 0; t < 6; ++t)
    {
      coded_out[3 * k + t] = tail1[t];
      coded_out[3 * k + 6 + t] = tail2[t];
    }
    return n_out;
  }

private:
  static auto encode_rsc_constituent(
      std::span<const uint8_t> u_in,
      std::span<uint8_t> z_out,
      std::array<uint8_t, 6>& tail_out) noexcept -> void
  {
    uint32_t st = 0U; // bit 2 = s0 (D^1), bit 1 = s1 (D^2), bit 0 = s2 (D^3)
    for (std::size_t i = 0; i < u_in.size(); ++i)
    {
      const uint32_t u = u_in[i] & 1U;
      const uint32_t s0 = (st >> 2) & 1U;
      const uint32_t s1 = (st >> 1) & 1U;
      const uint32_t s2 = st & 1U;
      const uint32_t fb = u ^ s1 ^ s2;
      z_out[i] = static_cast<uint8_t>(fb ^ s0 ^ s2);
      st = (fb << 2) | (s0 << 1) | s1;
    }

    // 3 trellis termination steps forcing feedback `fb = 0` so `st -> 0`.
    for (std::size_t t = 0; t < 3; ++t)
    {
      const uint32_t s0 = (st >> 2) & 1U;
      const uint32_t s1 = (st >> 1) & 1U;
      const uint32_t s2 = st & 1U;
      const uint32_t u_tail = s1 ^ s2; // makes fb = u_tail ^ s1 ^ s2 == 0
      const uint32_t z_tail = s0 ^ s2; // fb (0) ^ s0 ^ s2
      tail_out[2 * t + 0] = static_cast<uint8_t>(u_tail);
      tail_out[2 * t + 1] = static_cast<uint8_t>(z_tail);
      st = (s0 << 1) | s1;
    }
  }

  qpp_interleaver_t m_qpp;
  aligned_buffer_t<uint8_t> m_interleaved;
  aligned_buffer_t<uint8_t> m_par1;
  aligned_buffer_t<uint8_t> m_par2;
  bool m_valid = false;
};

struct turbo_decode_stats_t
{
  std::size_t iterations_used = 0;
  bool converged = false;
  // True when `converged` was decided by the caller's stop hook rather than by
  // the hard-decision agreement criterion. A hook that validates a CRC makes
  // this a statement that the block is almost certainly correct, where
  // agreement only says the two constituent decoders stopped disagreeing.
  bool stop_hook_passed = false;
};

// Optional per-iteration early-stop test.
//
// `check` is called once per full iteration with the current hard decisions in
// natural bit order, one bit per byte, and returns true to stop. It runs in a
// `noexcept` zero-allocation decode, so it must not allocate or throw.
//
// The hard-decision agreement criterion still applies when the hook returns
// false throughout, so a block whose check never passes still stops early once
// the two constituent decoders agree. The hook is tested first: a passing CRC
// is stronger evidence than agreement.
struct turbo_stop_hook_t
{
  bool (*check)(std::span<const uint8_t> info_bits, void* ctx) noexcept = nullptr;
  void* ctx = nullptr;
};

// Stop as soon as the block's trailing 24 bits check out as a 3GPP gCRC24B over
// the bits before them, which is how an LTE code block is framed. Cheaper and
// far more reliable than waiting for the decoders to agree, and it detects the
// residual-error case that agreement cannot.
//
// Note that gCRC24B has a zero init and zero final XOR, so the all-zero block
// is a valid frame and passes this check. That is the standard's definition,
// not a defect here, but it means a decoder driven to an all-zero decision
// vector by a dead channel stops immediately and reports success. Callers that
// need to tell that case apart should check for it outside the decoder.
[[nodiscard]] inline auto lte_crc24b_stop_hook() noexcept -> turbo_stop_hook_t
{
  return turbo_stop_hook_t{
      [](std::span<const uint8_t> info_bits, void*) noexcept -> bool
      { return crc24b_lte_t::check_bits(info_bits); },
      nullptr};
}

// Iterative BCJR SISO Turbo Decoder (Normalized Max-Log-MAP and exact Jacobian Log-MAP).
//
// Pre-allocates all forward/backward state-metric buffers once in `configure*()`.
// Every `decode()` call executes with strictly zero dynamic heap allocations.
class turbo_decoder_t
{
public:
  static constexpr std::size_t NUM_STATES = 8;
  static constexpr std::size_t TAIL_BITS = 12;

  // Codewords decoded per vector lane set by `decode_batch`.
  static constexpr std::size_t BATCH_FRAMES = 8;

  // Fixed-point batch width. Sixteen int16 metrics fill a 256-bit register where
  // eight floats do, so this path carries twice the frames per vector operation
  // and halves the alpha trace. It is normalized max-log-MAP only.
  static constexpr std::size_t BATCH_FRAMES_I16 = 16;

  // Frame index -> window-layout slot. Window b covers frame symbols
  // [b * kw, (b + 1) * kw), and the kernel reads lane b of symbol i at
  // i * 16 + b, so slot = (i % kw) * 16 + (i / kw).
  static constexpr auto w_index(std::size_t i, std::size_t kw) noexcept -> std::size_t
  {
    return (i % kw) * BATCH_FRAMES_I16 + (i / kw);
  }

  turbo_decoder_t() noexcept
  {
    init_trellis_tables();
  }

  explicit turbo_decoder_t(std::size_t lte_block_size) noexcept
  {
    init_trellis_tables();
    sig::detail::check_constructor_settings(configure_lte(lte_block_size));
  }

  turbo_decoder_t(std::size_t block_size, uint32_t qpp_f1, uint32_t qpp_f2) noexcept
  {
    init_trellis_tables();
    sig::detail::check_constructor_settings(configure(block_size, qpp_f1, qpp_f2));
  }

  // `batch_e::enabled` additionally allocates the interleaved working set
  // `decode_batch` needs -- roughly `BATCH_FRAMES` times the single-frame one,
  // so it is opt-in and callers that only use `decode()` never pay for it.
  [[nodiscard]] auto configure_lte(std::size_t lte_block_size, batch_e batch = batch_e::disabled) noexcept -> result_t<void>
  {
    const auto p = lookup_lte_qpp(lte_block_size);
    if (!p)
    {
      m_valid = false;
      return std::unexpected(p.error());
    }
    return configure(p->block_size, p->f1, p->f2, batch);
  }

  [[nodiscard]] auto configure(
      std::size_t block_size,
      uint32_t qpp_f1,
      uint32_t qpp_f2,
      batch_e batch = batch_e::disabled) noexcept -> result_t<void>
  {
    m_valid = false;
    if (const auto r = m_qpp.configure(block_size, qpp_f1, qpp_f2); !r)
    {
      return r;
    }
    if (!m_sys.resize(block_size) ||
        !m_sys_int.resize(block_size) ||
        !m_par1.resize(block_size) ||
        !m_par2.resize(block_size) ||
        !m_ext_1to2.resize(block_size) ||
        !m_ext_1to2_int.resize(block_size) ||
        !m_ext_2to1_int.resize(block_size) ||
        !m_ext_2to1.resize(block_size) ||
        !m_app.resize(block_size) ||
        !m_hard_a.resize(block_size) ||
        !m_hard_b.resize(block_size) ||
        !m_alpha.resize((block_size + 1) * NUM_STATES) ||
        !m_f32_scratch.resize(3 * block_size + TAIL_BITS))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    m_batch_ready = false;
    if (batch == batch_e::enabled)
    {
      constexpr std::size_t b = BATCH_FRAMES;
      if (!m_bsys.resize(block_size * b) ||
          !m_bsys_int.resize(block_size * b) ||
          !m_bpar1.resize(block_size * b) ||
          !m_bpar2.resize(block_size * b) ||
          !m_bext_1to2.resize(block_size * b) ||
          !m_bext_1to2_int.resize(block_size * b) ||
          !m_bext_2to1_int.resize(block_size * b) ||
          !m_bext_2to1.resize(block_size * b) ||
          !m_bapp.resize(block_size * b) ||
          !m_bhard_a.resize(block_size * b) ||
          !m_bhard_b.resize(block_size * b) ||
          !m_btail1.resize(6 * b) ||
          !m_btail2.resize(6 * b) ||
          !m_balpha.resize((block_size + 1) * NUM_STATES * b))
      {
        return std::unexpected(error_e::out_of_memory);
      }

      // The fixed-point set is the same byte count as the float set above: twice
      // the frames at half the width per element.
      constexpr std::size_t qb = BATCH_FRAMES_I16;
      if (!m_qsys.resize(block_size * qb) ||
          !m_qsys_int.resize(block_size * qb) ||
          !m_qpar1.resize(block_size * qb) ||
          !m_qpar2.resize(block_size * qb) ||
          !m_qext_1to2.resize(block_size * qb) ||
          !m_qext_1to2_int.resize(block_size * qb) ||
          !m_qext_2to1_int.resize(block_size * qb) ||
          !m_qext_2to1.resize(block_size * qb) ||
          !m_qapp.resize(block_size * qb) ||
          !m_qhard_a.resize(block_size * qb) ||
          !m_qhard_b.resize(block_size * qb) ||
          !m_qtail1.resize(6 * qb) ||
          !m_qtail2.resize(6 * qb) ||
          !m_qalpha.resize((block_size + 1) * NUM_STATES * qb) ||
          !m_wperm.resize(block_size))
      {
        return std::unexpected(error_e::out_of_memory);
      }
      // The QPP permutation and the window transform compose, so the
      // interleave stays a single gather in window layout instead of a
      // transpose back to frame order and out again on every half-iteration.
      if (block_size % BATCH_FRAMES_I16 == 0)
      {
        const std::size_t kw = block_size / BATCH_FRAMES_I16;
        const auto pm = m_qpp.permutation();
        for (std::size_t i = 0; i < block_size; ++i)
        {
          m_wperm[w_index(i, kw)] = static_cast<uint32_t>(w_index(static_cast<std::size_t>(pm[i]), kw));
        }
      }
      m_batch_ready = true;
    }

    m_valid = true;
    return {};
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_valid;
  }

  [[nodiscard]] auto block_size() const noexcept -> std::size_t
  {
    return m_qpp.size();
  }

  [[nodiscard]] auto coded_size() const noexcept -> std::size_t
  {
    return 3 * m_qpp.size() + TAIL_BITS;
  }

  // Decode floating-point LLRs (`L > 0` => bit 0, `L < 0` => bit 1).
  // `log_map_e::exact` runs exact Jacobian-logarithm Log-MAP; the default,
  // `log_map_e::max_log`, runs Normalized Max-Log-MAP (0.75 extrinsic scaling).
  [[nodiscard]] auto decode(
      std::span<const float> coded_llrs,
      std::span<uint8_t> info_out,
      std::size_t max_iterations = 6,
      log_map_e metric = log_map_e::max_log,
      turbo_stop_hook_t stop_hook = {}) noexcept -> result_t<turbo_decode_stats_t>
  {
    if (!m_valid || max_iterations == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t k = m_qpp.size();
    const std::size_t n_in = 3 * k + TAIL_BITS;
    if (coded_llrs.size() < n_in || info_out.size() < k)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    for (std::size_t i = 0; i < k; ++i)
    {
      m_sys[i] = clamp_llr(coded_llrs[3 * i + 0]);
      m_par1[i] = clamp_llr(coded_llrs[3 * i + 1]);
      m_par2[i] = clamp_llr(coded_llrs[3 * i + 2]);
    }
    (void)m_qpp.interleave(m_sys.span(), m_sys_int.span());

    std::array<float, 6> tail1{};
    std::array<float, 6> tail2{};
    for (std::size_t t = 0; t < 6; ++t)
    {
      tail1[t] = clamp_llr(coded_llrs[3 * k + t]);
      tail2[t] = clamp_llr(coded_llrs[3 * k + 6 + t]);
    }

    m_ext_2to1.fill(0.0f);
    const bool exact_log_map = metric == log_map_e::exact;
    const float ext_scale = exact_log_map ? 1.0f : 0.75f;
    std::size_t agree_streak = 0;
    std::size_t iters_done = 0;
    bool converged = false;
    bool hook_passed = false;

    for (std::size_t iter = 0; iter < max_iterations; ++iter)
    {
      iters_done = iter + 1;

      // Half-iteration 1: natural domain (sys + ext_2to1, par1, tail1).
      bcjr_siso(m_sys.span(), m_ext_2to1.span(), m_par1.span(), tail1, ext_scale, exact_log_map, m_ext_1to2.span(), m_app.span());
      for (std::size_t i = 0; i < k; ++i)
      {
        m_hard_a[i] = m_app[i] < 0.0f ? uint8_t{1} : uint8_t{0};
      }

      // Interleave extrinsic 1 -> 2.
      (void)m_qpp.interleave(m_ext_1to2.span(), m_ext_1to2_int.span());

      // Half-iteration 2: interleaved domain (sys_int + ext_1to2_int, par2, tail2).
      bcjr_siso(m_sys_int.span(), m_ext_1to2_int.span(), m_par2.span(), tail2, ext_scale, exact_log_map, m_ext_2to1_int.span(), m_app.span());

      // Deinterleave extrinsic 2 -> 1 and check cross-constituent hard-decision agreement.
      (void)m_qpp.deinterleave(m_ext_2to1_int.span(), m_ext_2to1.span());
      const auto perm = m_qpp.permutation();
      bool all_match = true;
      for (std::size_t i = 0; i < k; ++i)
      {
        const uint8_t bit_b = m_app[i] < 0.0f ? uint8_t{1} : uint8_t{0};
        m_hard_b[perm[i]] = bit_b;
        if (bit_b != m_hard_a[perm[i]])
        {
          all_match = false;
        }
      }

      // The hook has to be shown the decisions `info_out` will actually
      // receive. `m_hard_b` is close but not equal: it comes from the SISO's
      // `app` output, which carries the *unscaled* extrinsic, while the emitted
      // decision uses the 0.75-scaled one, so bits near zero LLR differ between
      // them. Checking a CRC against the wrong one of those reports a pass for
      // a block that is then not emitted. Write the real decisions into
      // `info_out` -- which is overwritten below anyway -- and check those.
      if (stop_hook.check != nullptr)
      {
        write_hard_decisions(k, info_out);
        if (stop_hook.check(std::span<const uint8_t>{info_out.data(), k}, stop_hook.ctx))
        {
          converged = true;
          hook_passed = true;
          break;
        }
      }

      if (all_match)
      {
        ++agree_streak;
        if (agree_streak >= 2)
        {
          converged = true;
          break;
        }
      }
      else
      {
        agree_streak = 0;
      }
    }

    write_hard_decisions(k, info_out);
    return turbo_decode_stats_t{iters_done, converged, hook_passed};
  }

  // ---- Inter-frame batch decoding -------------------------------------------
  //
  // Decode `frames` independent blocks of the same size at once, with the frames
  // interleaved so lane `b` of every vector operation belongs to frame `b`. The
  // single-frame BCJR spends its eight lanes on trellis states, which fills the
  // register but leaves the recursions latency-bound: each step is a serial
  // chain of two cross-lane permutes, an add, a max and a normalize, and the
  // backward step pays two horizontal reductions on top. With frames in the
  // lanes the state index becomes a plain array index -- the permutes and the
  // horizontal reductions disappear, and a step's eight state updates are
  // independent of one another, so they pipeline.
  //
  // Requires `configure(..., batch_e::enabled)`. `coded_llrs` holds
  // `frames * coded_size()` values frame-major, `info_out` takes `frames * K`
  // bits frame-major, and `stats_out`, if given, one record per frame. A group
  // shares its iteration loop, so it runs until every frame in the group has
  // converged (or `max_iterations`), while each frame's stats still report where
  // it converged. Returns how many frames converged. Zero heap allocations.
  [[nodiscard]] auto decode_batch(
      std::span<const float> coded_llrs,
      std::span<uint8_t> info_out,
      std::size_t frames,
      std::size_t max_iterations = 6,
      log_map_e metric = log_map_e::max_log,
      std::span<turbo_decode_stats_t> stats_out = {}) noexcept -> result_t<std::size_t>
  {
    if (!m_valid || !m_batch_ready || max_iterations == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t k = m_qpp.size();
    const std::size_t n_in = 3 * k + TAIL_BITS;
    if (coded_llrs.size() < frames * n_in || info_out.size() < frames * k)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    constexpr std::size_t B = BATCH_FRAMES;
    const auto perm = m_qpp.permutation();
    const bool exact_log_map = metric == log_map_e::exact;
    const float ext_scale = exact_log_map ? 1.0f : 0.75f;
    std::size_t converged_frames = 0;

    for (std::size_t f0 = 0; f0 < frames; f0 += B)
    {
      const std::size_t nb = std::min(B, frames - f0);

      // De-multiplex the group's systematic, parity and tail streams into the
      // interleaved layout. Lanes past `nb` hold zero, a neutral LLR, so the
      // tail group needs no special case anywhere below.
      std::fill_n(m_bsys.data(), k * B, 0.0f);
      std::fill_n(m_bpar1.data(), k * B, 0.0f);
      std::fill_n(m_bpar2.data(), k * B, 0.0f);
      std::fill_n(m_btail1.data(), 6 * B, 0.0f);
      std::fill_n(m_btail2.data(), 6 * B, 0.0f);
      for (std::size_t b = 0; b < nb; ++b)
      {
        const float* src = coded_llrs.data() + (f0 + b) * n_in;
        for (std::size_t i = 0; i < k; ++i)
        {
          m_bsys[i * B + b] = clamp_llr(src[3 * i + 0]);
          m_bpar1[i * B + b] = clamp_llr(src[3 * i + 1]);
          m_bpar2[i * B + b] = clamp_llr(src[3 * i + 2]);
        }
        for (std::size_t t = 0; t < 6; ++t)
        {
          m_btail1[t * B + b] = clamp_llr(src[3 * k + t]);
          m_btail2[t * B + b] = clamp_llr(src[3 * k + 6 + t]);
        }
      }

      batch_interleave(m_bsys.data(), m_bsys_int.data(), perm, k);
      std::fill_n(m_bext_2to1.data(), k * B, 0.0f);

      std::array<std::size_t, B> streak{};
      std::array<std::size_t, B> iters{};
      std::array<uint8_t, B> done{};
      std::size_t iter_used = 0;

      for (std::size_t iter = 0; iter < max_iterations; ++iter)
      {
        iter_used = iter + 1;

        batch_siso(m_bsys.data(), m_bext_2to1.data(), m_bpar1.data(), m_btail1.data(),
                   k, ext_scale, exact_log_map, m_bext_1to2.data(), m_bapp.data());
        for (std::size_t i = 0; i < k * B; ++i)
        {
          m_bhard_a[i] = m_bapp[i] < 0.0f ? uint8_t{1} : uint8_t{0};
        }

        batch_interleave(m_bext_1to2.data(), m_bext_1to2_int.data(), perm, k);

        batch_siso(m_bsys_int.data(), m_bext_1to2_int.data(), m_bpar2.data(), m_btail2.data(),
                   k, ext_scale, exact_log_map, m_bext_2to1_int.data(), m_bapp.data());
        batch_deinterleave(m_bext_2to1_int.data(), m_bext_2to1.data(), perm, k);

        // Cross-constituent hard-decision agreement, tracked per lane.
        std::array<uint8_t, B> mismatch{};
        for (std::size_t i = 0; i < k; ++i)
        {
          const std::size_t nat = static_cast<std::size_t>(perm[i]) * B;
          for (std::size_t b = 0; b < B; ++b)
          {
            const uint8_t bit_b = m_bapp[i * B + b] < 0.0f ? uint8_t{1} : uint8_t{0};
            m_bhard_b[nat + b] = bit_b;
            mismatch[b] = static_cast<uint8_t>(mismatch[b] | (bit_b != m_bhard_a[nat + b] ? 1U : 0U));
          }
        }

        bool all_done = true;
        for (std::size_t b = 0; b < nb; ++b)
        {
          streak[b] = mismatch[b] != 0U ? 0U : streak[b] + 1U;
          if (done[b] == 0U && streak[b] >= 2U)
          {
            done[b] = 1U;
            iters[b] = iter_used;
          }
          all_done = all_done && done[b] != 0U;
        }
        if (all_done)
        {
          break;
        }
      }

      for (std::size_t b = 0; b < nb; ++b)
      {
        uint8_t* out = info_out.data() + (f0 + b) * k;
        for (std::size_t i = 0; i < k; ++i)
        {
          const std::size_t idx = i * B + b;
          const float total = m_bsys[idx] + m_bext_1to2[idx] + m_bext_2to1[idx];
          out[i] = total < 0.0f ? uint8_t{1} : uint8_t{0};
        }
        converged_frames += done[b] != 0U ? 1U : 0U;
        if (f0 + b < stats_out.size())
        {
          stats_out[f0 + b] = turbo_decode_stats_t{done[b] != 0U ? iters[b] : iter_used, done[b] != 0U};
        }
      }
    }

    return converged_frames;
  }

  // Fixed-point inter-frame batch decoding: sixteen frames per group, metrics in
  // int16, normalized max-log-MAP.
  //
  // Same contract as `decode_batch` -- `frames` independent blocks of this
  // decoder's size, laid out back to back, decoded into `info_out`, returning
  // how many converged, zero heap allocations -- but twice the frames per
  // vector operation, because sixteen int16 metrics fill the register that
  // eight floats do. There is no exact Log-MAP option: the Jacobian correction
  // is the part fixed point cannot carry cheaply, and callers needing it should
  // use `decode_batch`.
  //
  // Input LLRs are quantized at `simd::TURBO_I16_SCALE` and clipped to
  // +-24 LLR units, which is the same clamp the float kernel applies to its
  // extrinsics. Measured over 300 blocks per point at K = 512 and K = 6144 and
  // Eb/N0 from 0.5 to 2.5 dB, bit and block error rates are indistinguishable
  // from the float max-log-MAP path.
  [[nodiscard]] auto decode_batch_i16(
      std::span<const float> coded_llrs,
      std::span<uint8_t> info_out,
      std::size_t frames,
      std::size_t max_iterations = 6,
      std::span<turbo_decode_stats_t> stats_out = {}) noexcept -> result_t<std::size_t>
  {
    if (!m_valid || !m_batch_ready || max_iterations == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t k = m_qpp.size();
    const std::size_t n_in = 3 * k + TAIL_BITS;
    if (coded_llrs.size() < frames * n_in || info_out.size() < frames * k)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    constexpr std::size_t B = BATCH_FRAMES_I16;
    constexpr int SCALE = simd::TURBO_I16_SCALE;
    constexpr int CLIP = simd::TURBO_I16_LLR_CLIP * SCALE;
    const auto perm = m_qpp.permutation();
    std::size_t converged_frames = 0;

    const auto quantize = [](float v) noexcept -> int16_t
    { return static_cast<int16_t>(detail::round_saturate(v * static_cast<float>(SCALE), static_cast<float>(CLIP))); };

    for (std::size_t f0 = 0; f0 < frames; f0 += B)
    {
      const std::size_t nb = std::min(B, frames - f0);

      // Lanes past `nb` hold zero, a neutral LLR, so the tail group needs no
      // special case below.
      std::fill_n(m_qsys.data(), k * B, int16_t{0});
      std::fill_n(m_qpar1.data(), k * B, int16_t{0});
      std::fill_n(m_qpar2.data(), k * B, int16_t{0});
      std::fill_n(m_qtail1.data(), 6 * B, int16_t{0});
      std::fill_n(m_qtail2.data(), 6 * B, int16_t{0});
      for (std::size_t b = 0; b < nb; ++b)
      {
        const float* src = coded_llrs.data() + (f0 + b) * n_in;
        for (std::size_t i = 0; i < k; ++i)
        {
          m_qsys[i * B + b] = quantize(src[3 * i + 0]);
          m_qpar1[i * B + b] = quantize(src[3 * i + 1]);
          m_qpar2[i * B + b] = quantize(src[3 * i + 2]);
        }
        for (std::size_t t = 0; t < 6; ++t)
        {
          m_qtail1[t * B + b] = quantize(src[3 * k + t]);
          m_qtail2[t * B + b] = quantize(src[3 * k + 6 + t]);
        }
      }

      batch_interleave_w<B>(m_qsys.data(), m_qsys_int.data(), perm, k);
      std::fill_n(m_qext_2to1.data(), k * B, int16_t{0});

      std::array<std::size_t, B> streak{};
      std::array<std::size_t, B> iters{};
      std::array<uint8_t, B> done{};
      std::size_t iter_used = 0;

      for (std::size_t iter = 0; iter < max_iterations; ++iter)
      {
        iter_used = iter + 1;

        simd::turbo_lte_siso_batch_i16(m_qsys.data(), m_qext_2to1.data(), m_qpar1.data(), m_qtail1.data(),
                                       k, B, m_qalpha.data(), m_qext_1to2.data(), m_qapp.data());
        for (std::size_t i = 0; i < k * B; ++i)
        {
          m_qhard_a[i] = m_qapp[i] < 0 ? uint8_t{1} : uint8_t{0};
        }

        batch_interleave_w<B>(m_qext_1to2.data(), m_qext_1to2_int.data(), perm, k);

        simd::turbo_lte_siso_batch_i16(m_qsys_int.data(), m_qext_1to2_int.data(), m_qpar2.data(), m_qtail2.data(),
                                       k, B, m_qalpha.data(), m_qext_2to1_int.data(), m_qapp.data());
        batch_deinterleave_w<B>(m_qext_2to1_int.data(), m_qext_2to1.data(), perm, k);

        std::array<uint8_t, B> mismatch{};
        for (std::size_t i = 0; i < k; ++i)
        {
          const std::size_t nat = static_cast<std::size_t>(perm[i]) * B;
          for (std::size_t b = 0; b < B; ++b)
          {
            const uint8_t bit_b = m_qapp[i * B + b] < 0 ? uint8_t{1} : uint8_t{0};
            m_qhard_b[nat + b] = bit_b;
            mismatch[b] = static_cast<uint8_t>(mismatch[b] | (bit_b != m_qhard_a[nat + b] ? 1U : 0U));
          }
        }

        bool all_done = true;
        for (std::size_t b = 0; b < nb; ++b)
        {
          streak[b] = mismatch[b] != 0U ? 0U : streak[b] + 1U;
          if (done[b] == 0U && streak[b] >= 2U)
          {
            done[b] = 1U;
            iters[b] = iter_used;
          }
          all_done = all_done && done[b] != 0U;
        }
        if (all_done)
        {
          break;
        }
      }

      for (std::size_t b = 0; b < nb; ++b)
      {
        uint8_t* out = info_out.data() + (f0 + b) * k;
        for (std::size_t i = 0; i < k; ++i)
        {
          const std::size_t idx = i * B + b;
          const int total = static_cast<int>(m_qsys[idx]) + static_cast<int>(m_qext_1to2[idx]) +
                            static_cast<int>(m_qext_2to1[idx]);
          out[i] = total < 0 ? uint8_t{1} : uint8_t{0};
        }
        converged_frames += done[b] != 0U ? 1U : 0U;
        if (f0 + b < stats_out.size())
        {
          stats_out[f0 + b] = turbo_decode_stats_t{done[b] != 0U ? iters[b] : iter_used, done[b] != 0U, false};
        }
      }
    }

    return converged_frames;
  }

  // Decode one frame with sixteen windows in the sixteen SIMD lanes.
  //
  // Single-frame decoding is the latency case, and it is where this library was
  // slowest: the BCJR recursions are sequential along the trellis, so one frame
  // offers nothing to vectorize across and the single-frame path runs one lane
  // wide while the batch path runs sixteen. Splitting the trellis into sixteen
  // windows supplies the lanes from within one frame.
  //
  // The cost is that interior windows do not know their boundary state metrics.
  // This uses next-iteration initialization: each window's edge metrics are
  // taken from what its neighbour computed in the previous iteration, starting
  // from uniform (no information) on the first. Only window 0's left edge and
  // window 15's right edge are exact, being the known start state and the
  // terminated end.
  //
  // Requires a block size divisible by sixteen with windows of at least 32
  // symbols; below that the boundary approximation covers too large a fraction
  // of each window to be worth it, and `decode` should be used instead.
  [[nodiscard]] auto decode_windowed(
      std::span<const float> coded_llrs,
      std::span<uint8_t> info_out,
      std::size_t max_iterations = 6,
      turbo_decode_stats_t* stats_out = nullptr) noexcept -> result_t<turbo_decode_stats_t>
  {
    const std::size_t k = m_qpp.size();
    if (!m_valid || !m_batch_ready || max_iterations == 0 || !windowing_available())
    {
      return std::unexpected(error_e::invalid_argument);
    }
    const std::size_t n_in = 3 * k + TAIL_BITS;
    if (coded_llrs.size() < n_in || info_out.size() < k)
    {
      return std::unexpected(error_e::buffer_too_small);
    }

    constexpr std::size_t B = BATCH_FRAMES_I16;
    constexpr std::size_t SB = NUM_STATES * B;
    constexpr int SCALE = simd::TURBO_I16_SCALE;
    constexpr int CLIP = simd::TURBO_I16_LLR_CLIP * SCALE;
    const std::size_t kw = k / B;
    const auto perm = m_qpp.permutation();

    const auto quantize = [](float v) noexcept -> int16_t
    { return static_cast<int16_t>(detail::round_saturate(v * static_cast<float>(SCALE), static_cast<float>(CLIP))); };
    // Frame index of a window-layout slot, the inverse of the `w_index` used to
    // build the composed permutation.
    const auto frame_of = [kw](std::size_t j) noexcept -> std::size_t
    { return (j % B) * kw + (j / B); };

    const float* src = coded_llrs.data();
    for (std::size_t i = 0; i < k; ++i)
    {
      const std::size_t j = w_index(i, kw);
      m_qsys[j] = quantize(src[3 * i + 0]);
      m_qpar1[j] = quantize(src[3 * i + 1]);
      m_qpar2[j] = quantize(src[3 * i + 2]);
    }
    // The tail LLRs are broadcast to every lane: the kernel reads them per lane,
    // and only the terminated-boundary helper consumes them here.
    for (std::size_t t = 0; t < 6; ++t)
    {
      const int16_t q1 = quantize(src[3 * k + t]);
      const int16_t q2 = quantize(src[3 * k + 6 + t]);
      for (std::size_t b = 0; b < B; ++b)
      {
        m_qtail1[t * B + b] = q1;
        m_qtail2[t * B + b] = q2;
      }
    }
    for (std::size_t j = 0; j < k; ++j)
    {
      m_qsys_int[j] = m_qsys[m_wperm[j]];
    }
    std::fill_n(m_qext_2to1.data(), k, int16_t{0});

    // Exact edges: the start state for window 0's alpha, the terminated trellis
    // for window 15's beta. Neither changes between iterations.
    alignas(64) std::array<int16_t, SB> a0_exact{};
    alignas(64) std::array<int16_t, SB> b1_tail{};
    alignas(64) std::array<int16_t, SB> b2_tail{};
    for (std::size_t s = 0; s < NUM_STATES; ++s)
    {
      for (std::size_t b = 0; b < B; ++b)
      {
        a0_exact[s * B + b] = (s == 0) ? int16_t{0} : int16_t{-8192};
      }
    }
    simd::turbo_lte_tail_beta_i16(m_qtail1.data(), B, b1_tail.data());
    simd::turbo_lte_tail_beta_i16(m_qtail2.data(), B, b2_tail.data());

    // Interior boundaries start uniform: on iteration 1 a window genuinely knows
    // nothing about where its neighbour left off.
    alignas(64) std::array<int16_t, SB> a1{};
    alignas(64) std::array<int16_t, SB> b1{};
    alignas(64) std::array<int16_t, SB> a2{};
    alignas(64) std::array<int16_t, SB> b2{};
    alignas(64) std::array<int16_t, SB> edge{};
    for (std::size_t s = 0; s < NUM_STATES; ++s)
    {
      a1[s * B] = a0_exact[s * B];
      a2[s * B] = a0_exact[s * B];
      b1[s * B + (B - 1)] = b1_tail[s * B + (B - 1)];
      b2[s * B + (B - 1)] = b2_tail[s * B + (B - 1)];
    }

    // Shift a window's right-edge alpha into its neighbour's left edge, and its
    // left-edge beta into the neighbour on the other side. Lane 0's alpha and
    // lane 15's beta are exact and never shifted into.
    const auto carry_alpha = [&](std::array<int16_t, SB>& dst, const int16_t* a_end)
    {
      for (std::size_t s = 0; s < NUM_STATES; ++s)
      {
        for (std::size_t b = B - 1; b > 0; --b)
        {
          dst[s * B + b] = a_end[s * B + (b - 1)];
        }
      }
    };
    const auto carry_beta = [&](std::array<int16_t, SB>& dst, const int16_t* b_start)
    {
      for (std::size_t s = 0; s < NUM_STATES; ++s)
      {
        for (std::size_t b = 0; b + 1 < B; ++b)
        {
          dst[s * B + b] = b_start[s * B + (b + 1)];
        }
      }
    };

    std::size_t streak = 0;
    std::size_t iter_used = 0;
    bool converged = false;
    for (std::size_t iter = 0; iter < max_iterations; ++iter)
    {
      iter_used = iter + 1;

      simd::turbo_window_bounds_t wb1{a1.data(), b1.data(), edge.data()};
      simd::turbo_lte_siso_batch_i16(m_qsys.data(), m_qext_2to1.data(), m_qpar1.data(), nullptr, kw, B,
                                     m_qalpha.data(), m_qext_1to2.data(), m_qapp.data(), &wb1);
      carry_alpha(a1, m_qalpha.data() + kw * SB);
      carry_beta(b1, edge.data());
      for (std::size_t j = 0; j < k; ++j)
      {
        m_qhard_a[frame_of(j)] = m_qapp[j] < 0 ? uint8_t{1} : uint8_t{0};
      }

      for (std::size_t j = 0; j < k; ++j)
      {
        m_qext_1to2_int[j] = m_qext_1to2[m_wperm[j]];
      }

      simd::turbo_window_bounds_t wb2{a2.data(), b2.data(), edge.data()};
      simd::turbo_lte_siso_batch_i16(m_qsys_int.data(), m_qext_1to2_int.data(), m_qpar2.data(), nullptr, kw, B,
                                     m_qalpha.data(), m_qext_2to1_int.data(), m_qapp.data(), &wb2);
      carry_alpha(a2, m_qalpha.data() + kw * SB);
      carry_beta(b2, edge.data());
      for (std::size_t j = 0; j < k; ++j)
      {
        m_qext_2to1[m_wperm[j]] = m_qext_2to1_int[j];
      }

      bool mismatch = false;
      for (std::size_t j = 0; j < k; ++j)
      {
        // Decoder 2 works the interleaved sequence, so its window slot carries
        // frame bit perm[frame_of(j)].
        const std::size_t nat = static_cast<std::size_t>(perm[frame_of(j)]);
        const uint8_t bit_b = m_qapp[j] < 0 ? uint8_t{1} : uint8_t{0};
        mismatch = mismatch || (bit_b != m_qhard_a[nat]);
      }
      streak = mismatch ? 0U : streak + 1U;
      if (streak >= 2U)
      {
        converged = true;
        break;
      }
    }

    for (std::size_t j = 0; j < k; ++j)
    {
      const int total = static_cast<int>(m_qsys[j]) + static_cast<int>(m_qext_1to2[j]) +
                        static_cast<int>(m_qext_2to1[j]);
      info_out[frame_of(j)] = total < 0 ? uint8_t{1} : uint8_t{0};
    }

    const turbo_decode_stats_t st{iter_used, converged, false};
    if (stats_out != nullptr)
    {
      *stats_out = st;
    }
    return st;
  }

  // Whether `decode_windowed` can run for this block size.
  [[nodiscard]] auto windowing_available() const noexcept -> bool
  {
    const std::size_t k = m_qpp.size();
    return m_batch_ready && k % BATCH_FRAMES_I16 == 0 && k / BATCH_FRAMES_I16 >= 32;
  }

  // Decode quantized `llr8_t` soft inputs directly (zero heap allocations).
  [[nodiscard]] auto decode(
      std::span<const llr8_t> coded_llrs,
      std::span<uint8_t> info_out,
      std::size_t max_iterations = 6,
      log_map_e metric = log_map_e::max_log,
      float inv_scale = 0.125f,
      turbo_stop_hook_t stop_hook = {}) noexcept -> result_t<turbo_decode_stats_t>
  {
    const std::size_t n_in = coded_size();
    if (!m_valid || coded_llrs.size() < n_in)
    {
      return std::unexpected(error_e::buffer_too_small);
    }
    for (std::size_t i = 0; i < n_in; ++i)
    {
      m_f32_scratch[i] = static_cast<float>(coded_llrs[i].raw) * inv_scale;
    }
    return decode(m_f32_scratch.span().first(n_in), info_out, max_iterations, metric, stop_hook);
  }

private:
  // The float SISOs mark unreachable trellis states with -1e9. A channel LLR
  // much past 1e7, as callers mark a known bit (often +-inf), drives real path
  // metrics beyond that, so pruned states outrank live ones and the frame
  // decodes as noise; +-inf also gives inf - inf = NaN. The float decoders
  // clamp their input to +-1e6, an Es/N0 of about 54 dB, so any channel LLR
  // reaches the SISO exactly as given. The int16 paths saturate at 24 anyway.
  // A NaN is an erasure, 0, here and in the int16 paths (detail::saturate_llr).
  static constexpr float LLR_LIMIT = 1.0e6f;

  [[nodiscard]] static auto clamp_llr(float v) noexcept -> float
  {
    return detail::saturate_llr(v, LLR_LIMIT);
  }

  // Final hard decisions in natural bit order, from the total LLR of Decoder 1's
  // systematic input plus both extrinsics. The single definition of the
  // decoder's output: the early-stop hook is shown this and nothing else, so a
  // hook that accepts a block is accepting what the caller receives.
  auto write_hard_decisions(std::size_t k, std::span<uint8_t> info_out) const noexcept -> void
  {
    for (std::size_t i = 0; i < k; ++i)
    {
      const float total_llr = m_sys[i] + m_ext_1to2[i] + m_ext_2to1[i];
      info_out[i] = total_llr < 0.0f ? uint8_t{1} : uint8_t{0};
    }
  }

  auto init_trellis_tables() noexcept -> void
  {
    for (uint32_t st = 0; st < NUM_STATES; ++st)
    {
      const uint32_t s0 = (st >> 2) & 1U;
      const uint32_t s1 = (st >> 1) & 1U;
      const uint32_t s2 = st & 1U;
      for (uint32_t u = 0; u < 2; ++u)
      {
        const uint32_t fb = u ^ s1 ^ s2;
        const uint32_t par = fb ^ s0 ^ s2;
        const uint32_t ns = (fb << 2) | (s0 << 1) | s1;
        m_next_state[st][u] = static_cast<uint8_t>(ns);
        m_parity_out[st][u] = static_cast<uint8_t>(par);
      }
    }
  }

  [[nodiscard]] SIG_ALWAYS_INLINE static auto max_star(float a, float b, bool exact) noexcept -> float
  {
    const float hi = a > b ? a : b;
    if (!exact)
    {
      return hi;
    }
    const float diff = a > b ? (a - b) : (b - a);
    if (diff > 15.0f)
    {
      return hi;
    }
    return hi + std::log1pf(std::exp(-diff));
  }

  // In the interleaved layout a permutation moves whole `BATCH_FRAMES`-wide
  // rows, so both directions are contiguous vector copies.
  template <std::size_t B, typename T>
  static auto batch_interleave_w(
      const T* src,
      T* dst,
      std::span<const uint32_t> perm,
      std::size_t k) noexcept -> void
  {
    for (std::size_t i = 0; i < k; ++i)
    {
      std::copy_n(src + static_cast<std::size_t>(perm[i]) * B, B, dst + i * B);
    }
  }

  template <std::size_t B, typename T>
  static auto batch_deinterleave_w(
      const T* src,
      T* dst,
      std::span<const uint32_t> perm,
      std::size_t k) noexcept -> void
  {
    for (std::size_t i = 0; i < k; ++i)
    {
      std::copy_n(src + i * B, B, dst + static_cast<std::size_t>(perm[i]) * B);
    }
  }

  static auto batch_interleave(
      const float* src,
      float* dst,
      std::span<const uint32_t> perm,
      std::size_t k) noexcept -> void
  {
    batch_interleave_w<BATCH_FRAMES>(src, dst, perm, k);
  }

  static auto batch_deinterleave(
      const float* src,
      float* dst,
      std::span<const uint32_t> perm,
      std::size_t k) noexcept -> void
  {
    batch_deinterleave_w<BATCH_FRAMES>(src, dst, perm, k);
  }

  auto batch_siso(
      const float* sys,
      const float* apriori,
      const float* par,
      const float* tail6,
      std::size_t k,
      float ext_scale,
      bool exact,
      float* ext_out,
      float* app_out) noexcept -> void
  {
    simd::turbo_lte_siso_batch_f32(
        sys, apriori, par, tail6, k, BATCH_FRAMES, ext_scale, exact, m_balpha.data(), ext_out, app_out);
  }

  auto bcjr_siso(
      std::span<const float> sys,
      std::span<const float> apriori,
      std::span<const float> par,
      const std::array<float, 6>& tail,
      float ext_scale,
      bool exact,
      std::span<float> ext_out,
      std::span<float> app_out) noexcept -> void
  {
    simd::turbo_lte_siso_f32(
        sys.data(),
        apriori.data(),
        par.data(),
        tail.data(),
        sys.size(),
        ext_scale,
        exact,
        m_alpha.data(),
        ext_out.data(),
        app_out.data());
  }

  std::array<std::array<uint8_t, 2>, NUM_STATES> m_next_state{};
  std::array<std::array<uint8_t, 2>, NUM_STATES> m_parity_out{};

  qpp_interleaver_t m_qpp;
  aligned_buffer_t<float> m_sys;
  aligned_buffer_t<float> m_sys_int;
  aligned_buffer_t<float> m_par1;
  aligned_buffer_t<float> m_par2;
  aligned_buffer_t<float> m_ext_1to2;
  aligned_buffer_t<float> m_ext_1to2_int;
  aligned_buffer_t<float> m_ext_2to1_int;
  aligned_buffer_t<float> m_ext_2to1;
  aligned_buffer_t<float> m_app;
  aligned_buffer_t<uint8_t> m_hard_a;
  aligned_buffer_t<uint8_t> m_hard_b;
  aligned_buffer_t<float> m_alpha;
  aligned_buffer_t<float> m_f32_scratch;
  aligned_buffer_t<float> m_bsys;
  aligned_buffer_t<float> m_bsys_int;
  aligned_buffer_t<float> m_bpar1;
  aligned_buffer_t<float> m_bpar2;
  aligned_buffer_t<float> m_bext_1to2;
  aligned_buffer_t<float> m_bext_1to2_int;
  aligned_buffer_t<float> m_bext_2to1_int;
  aligned_buffer_t<float> m_bext_2to1;
  aligned_buffer_t<float> m_bapp;
  aligned_buffer_t<float> m_btail1;
  aligned_buffer_t<float> m_btail2;
  aligned_buffer_t<float> m_balpha;
  aligned_buffer_t<uint8_t> m_bhard_a;
  aligned_buffer_t<uint8_t> m_bhard_b;
  aligned_buffer_t<int16_t> m_qsys;
  aligned_buffer_t<int16_t> m_qsys_int;
  aligned_buffer_t<int16_t> m_qpar1;
  aligned_buffer_t<int16_t> m_qpar2;
  aligned_buffer_t<int16_t> m_qext_1to2;
  aligned_buffer_t<int16_t> m_qext_1to2_int;
  aligned_buffer_t<int16_t> m_qext_2to1_int;
  aligned_buffer_t<int16_t> m_qext_2to1;
  aligned_buffer_t<int16_t> m_qapp;
  aligned_buffer_t<int16_t> m_qtail1;
  aligned_buffer_t<int16_t> m_qtail2;
  aligned_buffer_t<int16_t> m_qalpha;
  aligned_buffer_t<uint32_t> m_wperm;
  aligned_buffer_t<uint8_t> m_qhard_a;
  aligned_buffer_t<uint8_t> m_qhard_b;
  bool m_batch_ready = false;
  bool m_valid = false;
};

#endif // SIG_HOSTED

} // namespace sig
