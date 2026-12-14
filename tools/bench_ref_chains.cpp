// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Whole chains rather than single blocks: the same receiver and transmitter
// built five ways, on one megasample.
//
//   sig pipe        the blocks composed with operator|, run through the L1
//                   tiles (the chain's own buffers between stages)
//   sig buffered    the same pipe with .buffered<In>(): its tiles are kept
//                   between calls, so stages run on full tiles at any chunk
//   sig blocks      the same block objects called one after another, each over
//                   a whole chunk, with chunk-sized buffers between them
//   liquid blocks   liquid-dsp's equivalent objects, called the same way
//   liquid fused    liquid's streaming idiom: one loop over the input that
//                   pushes each sample through every object before the next
//
// Every variant is handed the input one chunk at a time, and the chunk size is
// the row. It is what an application controls -- the size of the reads from
// the radio or file -- and it is what decides whether the buffers between
// block-by-block stages fit in cache. The plain pipe tiles each chunk but
// finishes it within the call, so below a tile every stage still runs on one
// chunk at a time; the buffered pipe does not care how large the chunks are.
//
// Both sigcpp variants run the identical objects and so must produce the same
// output, to rounding; that is checked, not assumed. (It is how this benchmark
// found that the decimators dropped inputs when handed an exactly-sized output
// buffer -- the pipe never does that, so only block-by-block use showed it.) liquid designs its own resampler
// prototype and runs its own AGC loop, so sigcpp and liquid are compared on
// cost, as two implementations of one receiver.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "sig/sig.hpp"
#include "bench_ref_common.hpp"

#if SIGCPP_HAVE_LIQUID
#include <liquid/liquid.h>
#endif

namespace sig_bench
{
namespace
{

using cf = std::complex<float>;
using sig::aligned_buffer_t;
using sig::iq16_t;

constexpr std::size_t TOTAL = std::size_t{1} << 20;
constexpr std::size_t CHUNKS[] = {64, 256, 1024, 4096, 16384, 65536, TOTAL};

// Receiver: ci16 wire samples -> float -> mix to baseband -> FIR decimate by 4
// (65 taps) -> AGC -> arbitrary resample by 0.7183 (16 taps x 64 arms, 60 dB).
constexpr std::size_t RX_DECIM = 4;
constexpr std::size_t RX_TAPS = 65;
constexpr double RX_RATE = 0.7183;
constexpr float RX_LO = 0.0731F;

// Transmitter: symbols -> RRC interpolate by 4 (33 taps) -> mix up -> scale ->
// ci16 wire samples.
constexpr std::size_t TX_INTERP = 4;
constexpr std::size_t TX_TAPS = 33;
constexpr float TX_LO = 0.1F;
constexpr float TX_GAIN = 0.25F;

auto rx_taps() -> std::vector<float>
{
  std::vector<float> h(RX_TAPS);
  (void)sig::fill_fir_lowpass<float>(h, 0.1, sig::window_e::blackman_harris_4, 8.6, sig::tap_gain_e::unity);
  return h;
}

auto tx_taps() -> std::vector<float>
{
  const auto a = sig::design_rrc<float, TX_TAPS>(4.0, 0.35);
  return {a.begin(), a.end()};
}

auto wire_input() -> std::vector<iq16_t>
{
  std::vector<iq16_t> v(TOTAL);
  sig::prng_t rng(17);
  for (std::size_t i = 0; i < TOTAL; ++i)
  {
    const cf x = 0.2F * rng.complex_normal_unit<float>() +
                 0.3F * std::polar(1.0F, 2.0F * static_cast<float>(sig::PI<double>) * 0.08F * static_cast<float>(i));
    v[i] = iq16_t::from_cf32(x);
  }
  return v;
}

// The scalar conversion a liquid user writes: liquid has no wire-format types.
inline auto to_cf(iq16_t x) noexcept -> cf
{
  return {static_cast<float>(x.i) * (1.0F / 32768.0F), static_cast<float>(x.q) * (1.0F / 32768.0F)};
}

inline auto to_i16(cf x) noexcept -> iq16_t
{
  const auto q = [](float v)
  { return static_cast<std::int16_t>(std::lrint(std::clamp(v * 32768.0F, -32768.0F, 32767.0F))); };
  return {q(x.real()), q(x.imag())};
}

struct cell_t
{
  double us = 0.0;
  std::size_t produced = 0;
};

auto print_header(const char* title, const char* note) -> void
{
  std::printf("\n%s\n%s\n", title, note);
  std::printf("%-9s %11s %11s %11s %11s %11s   %9s %9s %9s %9s\n", "chunk", "sig pipe", "sig buffer",
              "sig blocks", "liquid blk", "liquid fused", "blk/pipe", "blk/buf", "liqB/buf", "liqF/buf");
  std::printf("%s\n", std::string(124, '-').c_str());
}

auto print_row(std::size_t chunk, const cell_t& pipe, const cell_t& buf, const cell_t& blocks, const cell_t& lb,
               const cell_t& lf) -> void
{
  const auto ms = [](const cell_t& c) { return c.us / 1000.0; };
  char label[16];
  if (chunk == TOTAL)
  {
    std::snprintf(label, sizeof label, "all (1M)");
  }
  else
  {
    std::snprintf(label, sizeof label, "%zu", chunk);
  }
  std::printf("%-9s %8.2f ms %8.2f ms %8.2f ms %8.2f ms %9.2f ms   %8.2fx %8.2fx %8.2fx %8.2fx\n", label, ms(pipe),
              ms(buf), ms(blocks), ms(lb), ms(lf), blocks.us / pipe.us, blocks.us / buf.us, lb.us / buf.us,
              lf.us / buf.us);
}

// A buffered pipe handed the input `chunk` samples at a time, then flushed of
// what its tiles still hold, so it has done all the work the others have.
template <typename Chain, typename In, typename Out>
auto run_buffered(Chain& chain, std::span<const In> in, std::span<Out> out, std::size_t chunk) -> cell_t
{
  cell_t c;
  c.us = best_us(
      [&]
      {
        chain.reset();
        std::size_t produced = 0;
        for (std::size_t k = 0; k < in.size(); k += chunk)
        {
          produced += chain.process(in.subspan(k, std::min(chunk, in.size() - k)), out.subspan(produced)).produced;
        }
        produced += chain.flush(out.subspan(produced)).produced;
        c.produced = produced;
      },
      in.size());
  return c;
}

// ---------------------------------------------------------------- receiver

struct sig_rx_t
{
  sig::nco_t<float> lo = sig::nco_t<float>::from_normalized(RX_LO);
  sig::fir_decimator_t<cf, float> dec;
  sig::agc_t<cf> agc{1.0F, 0.01F};
  sig::arbitrary_resampler_t<cf> rs;

  explicit sig_rx_t(std::size_t agc_interval)
  {
    const auto h = rx_taps();
    (void)dec.configure(h, RX_DECIM);
    agc.set_gain_interval(agc_interval);
    (void)rs.configure(RX_RATE, 16, 64, 60.0);
  }

  auto reset() -> void
  {
    lo.reset();
    dec.reset();
    agc.reset();
    rs.reset();
  }
};

auto rx_sig_pipe(sig_rx_t& r, std::span<const iq16_t> in, std::span<cf> out, std::size_t chunk) -> cell_t
{
  auto chain = sig::ci16_to_cf32_stage() | sig::mix_down_stage(r.lo) | r.dec | r.agc | r.rs;
  cell_t c;
  c.us = best_us(
      [&]
      {
        chain.reset();
        std::size_t produced = 0;
        for (std::size_t k = 0; k < in.size(); k += chunk)
        {
          const auto io = chain.process(in.subspan(k, std::min(chunk, in.size() - k)), out.subspan(produced));
          produced += io.produced;
        }
        c.produced = produced;
      },
      in.size());
  return c;
}

auto rx_sig_blocks(sig_rx_t& r, std::span<const iq16_t> in, std::span<cf> out, std::size_t chunk) -> cell_t
{
  aligned_buffer_t<cf> b0(chunk);
  aligned_buffer_t<cf> b1(chunk);
  aligned_buffer_t<cf> b2(chunk / RX_DECIM);
  aligned_buffer_t<cf> b3(chunk / RX_DECIM);
  const auto conv = sig::ci16_to_cf32_stage();
  cell_t c;
  c.us = best_us(
      [&]
      {
        r.reset();
        std::size_t produced = 0;
        for (std::size_t k = 0; k < in.size(); k += chunk)
        {
          const std::size_t n = std::min(chunk, in.size() - k);
          (void)conv.process(in.subspan(k, n), b0.span().first(n));
          (void)r.lo.mix_down(b0.span().first(n), b1.span().first(n));
          const std::size_t nd = r.dec.process(b1.span().first(n), b2.span()).produced;
          (void)r.agc.process(b2.span().first(nd), b3.span().first(nd));
          produced += r.rs.process(b3.span().first(nd), out.subspan(produced)).produced;
        }
        c.produced = produced;
      },
      in.size());
  return c;
}

#if SIGCPP_HAVE_LIQUID
struct liquid_rx_t
{
  nco_crcf lo = nco_crcf_create(LIQUID_NCO);
  firdecim_crcf dec{};
  agc_crcf agc = agc_crcf_create();
  resamp_crcf rs = resamp_crcf_create(static_cast<float>(RX_RATE), 8, 0.45F * static_cast<float>(RX_RATE), 60.0F, 64);

  liquid_rx_t()
  {
    auto h = rx_taps();
    std::reverse(h.begin(), h.end());
    dec = firdecim_crcf_create(RX_DECIM, h.data(), RX_TAPS);
    agc_crcf_set_bandwidth(agc, 0.01F);
    reset();
  }
  ~liquid_rx_t()
  {
    nco_crcf_destroy(lo);
    firdecim_crcf_destroy(dec);
    agc_crcf_destroy(agc);
    resamp_crcf_destroy(rs);
  }
  liquid_rx_t(const liquid_rx_t&) = delete;
  auto operator=(const liquid_rx_t&) -> liquid_rx_t& = delete;

  auto reset() -> void
  {
    nco_crcf_reset(lo);
    nco_crcf_set_frequency(lo, 2.0F * static_cast<float>(sig::PI<double>) * RX_LO);
    firdecim_crcf_reset(dec);
    agc_crcf_reset(agc);
    resamp_crcf_reset(rs);
  }
};

auto rx_liquid_blocks(liquid_rx_t& r, std::span<const iq16_t> in, std::span<cf> out, std::size_t chunk) -> cell_t
{
  aligned_buffer_t<cf> b0(chunk);
  aligned_buffer_t<cf> b1(chunk);
  aligned_buffer_t<cf> b2(chunk / RX_DECIM);
  aligned_buffer_t<cf> b3(chunk / RX_DECIM);
  cell_t c;
  c.us = best_us(
      [&]
      {
        r.reset();
        std::size_t produced = 0;
        for (std::size_t k = 0; k < in.size(); k += chunk)
        {
          const std::size_t n = std::min(chunk, in.size() - k);
          for (std::size_t i = 0; i < n; ++i)
          {
            b0[i] = to_cf(in[k + i]);
          }
          nco_crcf_mix_block_down(r.lo, b0.data(), b1.data(), static_cast<unsigned>(n));
          const auto nd = static_cast<unsigned>(n / RX_DECIM);
          firdecim_crcf_execute_block(r.dec, b1.data(), nd, b2.data());
          agc_crcf_execute_block(r.agc, b2.data(), nd, b3.data());
          unsigned nw = 0;
          resamp_crcf_execute_block(r.rs, b3.data(), nd, out.data() + produced, &nw);
          produced += nw;
        }
        c.produced = produced;
      },
      in.size());
  return c;
}

auto rx_liquid_fused(liquid_rx_t& r, std::span<const iq16_t> in, std::span<cf> out, std::size_t chunk) -> cell_t
{
  cell_t c;
  c.us = best_us(
      [&]
      {
        r.reset();
        std::size_t produced = 0;
        for (std::size_t k = 0; k < in.size(); k += chunk)
        {
          const std::size_t n = std::min(chunk, in.size() - k);
          for (std::size_t i = 0; i + RX_DECIM <= n; i += RX_DECIM)
          {
            cf grp[RX_DECIM];
            for (std::size_t j = 0; j < RX_DECIM; ++j)
            {
              nco_crcf_mix_down(r.lo, to_cf(in[k + i + j]), &grp[j]);
              nco_crcf_step(r.lo);
            }
            cf d;
            cf g;
            firdecim_crcf_execute(r.dec, grp, &d);
            agc_crcf_execute(r.agc, d, &g);
            unsigned nw = 0;
            resamp_crcf_execute(r.rs, g, out.data() + produced, &nw);
            produced += nw;
          }
        }
        c.produced = produced;
      },
      in.size());
  return c;
}
#endif

auto bench_rx(std::size_t agc_interval, const char* title, const char* note) -> void
{
  const auto in = wire_input();
  const std::size_t cap = static_cast<std::size_t>(static_cast<double>(TOTAL / RX_DECIM) * RX_RATE) + 1024;
  aligned_buffer_t<cf> out_pipe(cap);
  aligned_buffer_t<cf> out_buf(cap);
  aligned_buffer_t<cf> out_blk(cap);
  aligned_buffer_t<cf> out_lq(cap);
  aligned_buffer_t<cf> out_lf(cap);
  sig_rx_t sr(agc_interval);
  auto buffered = (sig::ci16_to_cf32_stage() | sig::mix_down_stage(sr.lo) | sr.dec | sr.agc | sr.rs).buffered<iq16_t>();

  print_header(title, note);
  double worst = 0.0;
  for (const std::size_t chunk : CHUNKS)
  {
    const cell_t p = rx_sig_pipe(sr, in, out_pipe.span(), chunk);
    const cell_t f = run_buffered(buffered, std::span<const iq16_t>(in), out_buf.span(), chunk);
    const cell_t b = rx_sig_blocks(sr, in, out_blk.span(), chunk);
    worst = std::max(worst, p.produced == b.produced
                                ? max_rel_error(out_blk.span().first(b.produced), out_pipe.span().first(p.produced))
                                : 1.0);
    // The buffered run is flushed, so it goes on past the others by the
    // chain's delay; up to where they stop it must match them.
    worst = std::max(worst, f.produced >= b.produced
                                ? max_rel_error(out_blk.span().first(b.produced), out_buf.span().first(b.produced))
                                : 1.0);
    cell_t lb;
    cell_t lf;
#if SIGCPP_HAVE_LIQUID
    liquid_rx_t lr;
    lb = rx_liquid_blocks(lr, in, out_lq.span(), chunk);
    lf = rx_liquid_fused(lr, in, out_lf.span(), chunk);
#endif
    print_row(chunk, p, f, b, lb, lf);
  }
  // Not bit-identical, and not expected to be: where a call or tile boundary
  // falls decides whether a FIR output comes from the per-sample prologue or
  // the block kernel, which add the same products in a different order.
  std::printf("sig pipe and buffered vs sig blocks, same objects: max rel difference %.1e (%s)\n", worst,
              worst < 1e-5 ? "rounding only" : "MISMATCH");
}

// ------------------------------------------------------------- transmitter

auto tx_symbols() -> std::vector<cf>
{
  sig::psk_modem_t<float, 4> qpsk;
  std::vector<std::uint8_t> bits(2 * (TOTAL / TX_INTERP));
  sig::prng_t rng(29);
  for (auto& b : bits)
  {
    b = rng.uniform_open01() < 0.5 ? 0 : 1;
  }
  std::vector<cf> s(TOTAL / TX_INTERP);
  (void)qpsk.modulate_bits(bits, s);
  return s;
}

auto bench_tx() -> void
{
  const auto syms = tx_symbols();
  const std::span<const cf> in(syms);
  const auto h = tx_taps();
  aligned_buffer_t<iq16_t> out_pipe(TOTAL);
  aligned_buffer_t<iq16_t> out_buf(TOTAL + 1024);
  aligned_buffer_t<iq16_t> out_blk(TOTAL);
  aligned_buffer_t<iq16_t> out_lq(TOTAL);

  sig::fir_interpolator_t<cf, float> itp(h, TX_INTERP);
  auto lo = sig::nco_t<float>::from_normalized(TX_LO);
  const auto reset_sig = [&]
  {
    itp.reset();
    lo.reset();
  };

  print_header("Transmitter: QPSK symbols -> RRC x4 (33 taps) -> mix up -> scale -> ci16, 1M output samples",
               "chunk is in output samples; each variant is handed chunk / 4 symbols at a time");
  double worst = 0.0;
  for (const std::size_t chunk_out : CHUNKS)
  {
    const std::size_t chunk = chunk_out / TX_INTERP;

    cell_t p;
    {
      auto chain = itp | sig::mix_up_stage(lo) | sig::scale_stage(TX_GAIN) | sig::cf32_to_ci16_stage();
      p.us = best_us(
          [&]
          {
            chain.reset();
            std::size_t produced = 0;
            for (std::size_t k = 0; k < in.size(); k += chunk)
            {
              produced += chain.process(in.subspan(k, std::min(chunk, in.size() - k)), out_pipe.span().subspan(produced))
                              .produced;
            }
            p.produced = produced;
          },
          TOTAL);
    }

    cell_t b;
    {
      aligned_buffer_t<cf> b0(chunk_out);
      aligned_buffer_t<cf> b1(chunk_out);
      const auto conv = sig::cf32_to_ci16_stage();
      b.us = best_us(
          [&]
          {
            reset_sig();
            std::size_t produced = 0;
            for (std::size_t k = 0; k < in.size(); k += chunk)
            {
              const std::size_t n = std::min(chunk, in.size() - k);
              const std::size_t ni = itp.process(in.subspan(k, n), b0.span()).produced;
              (void)lo.mix_up(b0.span().first(ni), b1.span().first(ni));
              for (std::size_t i = 0; i < ni; ++i)
              {
                b1[i] *= TX_GAIN;
              }
              (void)conv.process(b1.span().first(ni), out_blk.span().subspan(produced, ni));
              produced += ni;
            }
            b.produced = produced;
          },
          TOTAL);
    }
    cell_t f;
    {
      auto chain =
          (itp | sig::mix_up_stage(lo) | sig::scale_stage(TX_GAIN) | sig::cf32_to_ci16_stage()).buffered<cf>();
      f = run_buffered(chain, in, out_buf.span(), chunk);
    }

    worst = std::max(worst, p.produced == b.produced && f.produced >= b.produced ? 0.0 : 1.0);
    for (std::size_t i = 0; i < p.produced && i < b.produced; ++i)
    {
      for (const iq16_t x : {out_pipe[i], out_buf[i]})
      {
        if (x.i != out_blk[i].i || x.q != out_blk[i].q)
        {
          worst = std::max(worst, 1.0 / 32768.0 * std::max(std::abs(x.i - out_blk[i].i), std::abs(x.q - out_blk[i].q)));
        }
      }
    }

    cell_t lb;
    cell_t lf;
#if SIGCPP_HAVE_LIQUID
    {
      auto hr = h;
      std::reverse(hr.begin(), hr.end());
      // sigcpp's interpolator scales by the factor by default, so liquid's
      // taps are scaled to match: the same output amplitude for both.
      for (auto& t : hr)
      {
        t *= static_cast<float>(TX_INTERP);
      }
      firinterp_crcf li = firinterp_crcf_create(TX_INTERP, hr.data(), TX_TAPS);
      nco_crcf ln = nco_crcf_create(LIQUID_NCO);
      const auto reset_lq = [&]
      {
        firinterp_crcf_reset(li);
        nco_crcf_reset(ln);
        nco_crcf_set_frequency(ln, 2.0F * static_cast<float>(sig::PI<double>) * TX_LO);
      };
      aligned_buffer_t<cf> b0(chunk_out);
      aligned_buffer_t<cf> b1(chunk_out);
      lb.us = best_us(
          [&]
          {
            reset_lq();
            std::size_t produced = 0;
            for (std::size_t k = 0; k < in.size(); k += chunk)
            {
              const std::size_t n = std::min(chunk, in.size() - k);
              firinterp_crcf_execute_block(li, const_cast<cf*>(in.data() + k), static_cast<unsigned>(n), b0.data());
              const std::size_t ni = n * TX_INTERP;
              nco_crcf_mix_block_up(ln, b0.data(), b1.data(), static_cast<unsigned>(ni));
              for (std::size_t i = 0; i < ni; ++i)
              {
                out_lq[produced + i] = to_i16(b1[i] * TX_GAIN);
              }
              produced += ni;
            }
            lb.produced = produced;
          },
          TOTAL);
      lf.us = best_us(
          [&]
          {
            reset_lq();
            std::size_t produced = 0;
            for (std::size_t k = 0; k < in.size(); k += chunk)
            {
              const std::size_t n = std::min(chunk, in.size() - k);
              for (std::size_t s = 0; s < n; ++s)
              {
                cf y[TX_INTERP];
                firinterp_crcf_execute(li, in[k + s], y);
                for (std::size_t j = 0; j < TX_INTERP; ++j)
                {
                  cf m;
                  nco_crcf_mix_up(ln, y[j], &m);
                  nco_crcf_step(ln);
                  out_lq[produced++] = to_i16(m * TX_GAIN);
                }
              }
            }
            lf.produced = produced;
          },
          TOTAL);
      firinterp_crcf_destroy(li);
      nco_crcf_destroy(ln);
    }
#endif
    print_row(chunk_out, p, f, b, lb, lf);
  }
  std::printf("sig pipe and buffered vs sig blocks, same objects: max difference %.1e of full scale%s\n", worst,
              worst == 0.0 ? " (bit-identical)" : "");
}

// ------------------------------------------------------------ FM broadcast

// Broadcast FM: wire samples at 1 MS/s with the station 200 kHz up -> mix to
// baseband -> FIR decimate by 4 to 250 kS/s -> FM demodulate (75 kHz
// deviation, kf 0.3) -> 75 us de-emphasis -> resample to 48 kHz audio. The
// demodulator turns the stream real halfway through, so the last two stages
// run on float.
constexpr float FM_LO = 0.2F;
constexpr double FM_KF = 0.3;
constexpr double FM_AUDIO_RATE = 48'000.0 / 250'000.0;

auto fm_wire_input() -> std::vector<iq16_t>
{
  std::vector<iq16_t> v(TOTAL);
  sig::prng_t rng(41);
  double phi = 0.0;
  for (std::size_t i = 0; i < TOTAL; ++i)
  {
    const auto t = static_cast<double>(i);
    const double m = 0.6 * std::sin(sig::TWO_PI<double> * 0.001 * t) + 0.3 * std::sin(sig::TWO_PI<double> * 0.007 * t);
    phi += sig::TWO_PI<double> * (FM_KF / RX_DECIM * m + FM_LO);
    const cf x = 0.5F * cf(static_cast<float>(std::cos(phi)), static_cast<float>(std::sin(phi))) +
                 0.02F * rng.complex_normal_unit<float>();
    v[i] = iq16_t::from_cf32(x);
  }
  return v;
}

struct sig_fm_t
{
  sig::nco_t<float> lo = sig::nco_t<float>::from_normalized(FM_LO);
  sig::fir_decimator_t<cf, float> dec;
  sig::fm_demodulator_t<float> dem{FM_KF};
  sig::biquad_t<float> deemph;
  sig::arbitrary_resampler_t<float> rs;

  sig_fm_t()
  {
    const auto h = rx_taps();
    (void)dec.configure(h, RX_DECIM);
    deemph = sig::biquad_t<float>(*sig::design_fm_deemphasis<float>(75e-6, 250'000.0));
    (void)rs.configure(FM_AUDIO_RATE, 16, 64, 60.0);
  }

  auto reset() -> void
  {
    lo.reset();
    dec.reset();
    dem.reset();
    deemph.reset();
    rs.reset();
  }
};

auto bench_fm() -> void
{
  const auto in_vec = fm_wire_input();
  const std::span<const iq16_t> in(in_vec);
  const std::size_t cap = static_cast<std::size_t>(static_cast<double>(TOTAL / RX_DECIM) * FM_AUDIO_RATE) + 1024;
  aligned_buffer_t<float> out_pipe(cap);
  aligned_buffer_t<float> out_buf(cap);
  aligned_buffer_t<float> out_blk(cap);
  aligned_buffer_t<float> out_lq(cap);
  sig_fm_t r;
  auto buffered =
      (sig::ci16_to_cf32_stage() | sig::mix_down_stage(r.lo) | r.dec | r.dem | r.deemph | r.rs).buffered<iq16_t>();

  print_header("FM broadcast receiver: ci16 1 MS/s -> mix -> decimate x4 (65 taps) -> FM demod -> 75 us de-emphasis "
               "-> resample to 48 kHz",
               "1M input samples; the last two stages run on real float audio");
  double worst = 0.0;
  for (const std::size_t chunk : CHUNKS)
  {
    cell_t p;
    {
      auto chain = sig::ci16_to_cf32_stage() | sig::mix_down_stage(r.lo) | r.dec | r.dem | r.deemph | r.rs;
      p.us = best_us(
          [&]
          {
            chain.reset();
            std::size_t produced = 0;
            for (std::size_t k = 0; k < in.size(); k += chunk)
            {
              produced += chain.process(in.subspan(k, std::min(chunk, in.size() - k)), out_pipe.span().subspan(produced))
                              .produced;
            }
            p.produced = produced;
          },
          TOTAL);
    }

    cell_t b;
    {
      aligned_buffer_t<cf> b0(chunk);
      aligned_buffer_t<cf> b1(chunk);
      aligned_buffer_t<cf> b2(chunk / RX_DECIM);
      aligned_buffer_t<float> b3(chunk / RX_DECIM);
      aligned_buffer_t<float> b4(chunk / RX_DECIM);
      const auto conv = sig::ci16_to_cf32_stage();
      b.us = best_us(
          [&]
          {
            r.reset();
            std::size_t produced = 0;
            for (std::size_t k = 0; k < in.size(); k += chunk)
            {
              const std::size_t n = std::min(chunk, in.size() - k);
              (void)conv.process(in.subspan(k, n), b0.span().first(n));
              (void)r.lo.mix_down(b0.span().first(n), b1.span().first(n));
              const std::size_t nd = r.dec.process(b1.span().first(n), b2.span()).produced;
              (void)r.dem.process(b2.span().first(nd), b3.span().first(nd));
              (void)r.deemph.process(b3.span().first(nd), b4.span().first(nd));
              produced += r.rs.process(b4.span().first(nd), out_blk.span().subspan(produced)).produced;
            }
            b.produced = produced;
          },
          TOTAL);
    }
    worst = std::max(worst, p.produced == b.produced
                                ? [&]
                                  {
                                    double w = 0.0;
                                    for (std::size_t i = 0; i < p.produced; ++i)
                                    {
                                      w = std::max(w, static_cast<double>(std::abs(out_pipe[i] - out_blk[i])));
                                    }
                                    return w;
                                  }()
                                : 1.0);

    const cell_t f = run_buffered(buffered, in, out_buf.span(), chunk);
    worst = std::max(worst, f.produced >= b.produced
                                ? [&]
                                  {
                                    double w = 0.0;
                                    for (std::size_t i = 0; i < b.produced; ++i)
                                    {
                                      w = std::max(w, static_cast<double>(std::abs(out_buf[i] - out_blk[i])));
                                    }
                                    return w;
                                  }()
                                : 1.0);

    cell_t lb;
    cell_t lf;
#if SIGCPP_HAVE_LIQUID
    {
      auto h = rx_taps();
      std::reverse(h.begin(), h.end());
      const auto de = *sig::design_fm_deemphasis<float>(75e-6, 250'000.0);
      float bcoef[2] = {de.b0, de.b1};
      float acoef[2] = {1.0F, de.a1};
      nco_crcf lo = nco_crcf_create(LIQUID_NCO);
      firdecim_crcf dec = firdecim_crcf_create(RX_DECIM, h.data(), RX_TAPS);
      freqdem dem = freqdem_create(static_cast<float>(FM_KF));
      iirfilt_rrrf deemph = iirfilt_rrrf_create(bcoef, 2, acoef, 2);
      resamp_rrrf rs = resamp_rrrf_create(static_cast<float>(FM_AUDIO_RATE), 8,
                                          0.45F * static_cast<float>(FM_AUDIO_RATE), 60.0F, 64);
      const auto reset_lq = [&]
      {
        nco_crcf_reset(lo);
        nco_crcf_set_frequency(lo, 2.0F * static_cast<float>(sig::PI<double>) * FM_LO);
        firdecim_crcf_reset(dec);
        freqdem_reset(dem);
        iirfilt_rrrf_reset(deemph);
        resamp_rrrf_reset(rs);
      };
      aligned_buffer_t<cf> b0(chunk);
      aligned_buffer_t<cf> b1(chunk);
      aligned_buffer_t<cf> b2(chunk / RX_DECIM);
      aligned_buffer_t<float> b3(chunk / RX_DECIM);
      aligned_buffer_t<float> b4(chunk / RX_DECIM);
      lb.us = best_us(
          [&]
          {
            reset_lq();
            std::size_t produced = 0;
            for (std::size_t k = 0; k < in.size(); k += chunk)
            {
              const std::size_t n = std::min(chunk, in.size() - k);
              for (std::size_t i = 0; i < n; ++i)
              {
                b0[i] = to_cf(in[k + i]);
              }
              nco_crcf_mix_block_down(lo, b0.data(), b1.data(), static_cast<unsigned>(n));
              const auto nd = static_cast<unsigned>(n / RX_DECIM);
              firdecim_crcf_execute_block(dec, b1.data(), nd, b2.data());
              freqdem_demodulate_block(dem, b2.data(), nd, b3.data());
              iirfilt_rrrf_execute_block(deemph, b3.data(), nd, b4.data());
              unsigned nw = 0;
              resamp_rrrf_execute_block(rs, b4.data(), nd, out_lq.data() + produced, &nw);
              produced += nw;
            }
            lb.produced = produced;
          },
          TOTAL);
      lf.us = best_us(
          [&]
          {
            reset_lq();
            std::size_t produced = 0;
            for (std::size_t k = 0; k < in.size(); k += chunk)
            {
              const std::size_t n = std::min(chunk, in.size() - k);
              for (std::size_t i = 0; i + RX_DECIM <= n; i += RX_DECIM)
              {
                cf grp[RX_DECIM];
                for (std::size_t j = 0; j < RX_DECIM; ++j)
                {
                  nco_crcf_mix_down(lo, to_cf(in[k + i + j]), &grp[j]);
                  nco_crcf_step(lo);
                }
                cf d;
                float m;
                float a;
                firdecim_crcf_execute(dec, grp, &d);
                freqdem_demodulate(dem, d, &m);
                iirfilt_rrrf_execute(deemph, m, &a);
                unsigned nw = 0;
                resamp_rrrf_execute(rs, a, out_lq.data() + produced, &nw);
                produced += nw;
              }
            }
            lf.produced = produced;
          },
          TOTAL);
      nco_crcf_destroy(lo);
      firdecim_crcf_destroy(dec);
      freqdem_destroy(dem);
      iirfilt_rrrf_destroy(deemph);
      resamp_rrrf_destroy(rs);
    }
#endif
    print_row(chunk, p, f, b, lb, lf);
  }
  std::printf("sig pipe and buffered vs sig blocks, same objects: max difference %.1e of audio full scale (%s)\n",
              worst,
              worst < 1e-4 ? "rounding only" : "MISMATCH");
}

// The tile is the pipe's one tuning knob; this shows what it does to the
// receiver with the whole megasample handed over at once.
auto bench_tile_sweep() -> void
{
  const auto in = wire_input();
  const std::size_t cap = static_cast<std::size_t>(static_cast<double>(TOTAL / RX_DECIM) * RX_RATE) + 1024;
  aligned_buffer_t<cf> out(cap);
  sig_rx_t r(64);
  std::printf("\nReceiver pipe, tile size sweep (whole 1M input in one call, AGC block gain)\n");
  std::printf("%-8s %10s\n", "tile", "time");
  std::printf("%s\n", std::string(20, '-').c_str());
  const auto run = [&]<std::size_t Tile>()
  {
    auto chain = sig::make_pipeline<Tile>(sig::ci16_to_cf32_stage(), sig::mix_down_stage(r.lo), r.dec, r.agc, r.rs);
    const double us = best_us(
        [&]
        {
          chain.reset();
          (void)chain.process(std::span<const iq16_t>(in), out.span());
        },
        TOTAL);
    std::printf("%-8zu %7.2f ms\n", Tile, us / 1000.0);
  };
  run.template operator()<64>();
  run.template operator()<128>();
  run.template operator()<256>();
  run.template operator()<512>();
  run.template operator()<1024>();
  run.template operator()<2048>();
  run.template operator()<4096>();
}

} // namespace

auto bench_chains() -> void
{
  bench_rx(64, "Receiver: ci16 -> cf32 -> mix down -> FIR decimate x4 (65 taps) -> AGC -> resample x0.7183, 1M samples in",
           "(a) sigcpp AGC in block-gain mode (one gain update per 64 samples); liquid's AGC per sample");
  bench_rx(1, "Receiver, same chain",
           "(b) sigcpp AGC per sample, the same update rate as liquid's");
  bench_tx();
  bench_fm();
  bench_tile_sweep();
}

} // namespace sig_bench
