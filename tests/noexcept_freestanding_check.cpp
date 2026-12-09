// SPDX-License-Identifier: MIT
#include "sig/sig.hpp"

#include <cmath>
#include <complex>

namespace
{

constexpr auto STATIC_HANN = sig::make_window<float, 64>(sig::window_e::hann);
static_assert(STATIC_HANN[0] == 0.0f);
static_assert(STATIC_HANN[32] > 0.999f);

} // namespace

auto main() -> int
{
  sig::static_buffer_t<std::complex<float>, 64> iq_in;
  sig::static_buffer_t<std::complex<float>, 64> iq_win;
  sig::static_buffer_t<std::complex<float>, 64> iq_out;

  sig::nco_t<float> lo(0.125f);
  lo.generate(iq_in.span());

  sig::simd::apply_window(iq_in.span(), STATIC_HANN, iq_win.span());

  sig::nco_t<float> down(0.125f);
  (void)down.mix_down(iq_win.span(), iq_out.span());

  sig::mirrored_delay_t<float, 8> delay;
  for (int i = 1; i <= 10; ++i)
  {
    delay.push(static_cast<float>(i));
  }
  if (delay.window()[0] != 3.0f || delay.window()[7] != 10.0f)
  {
    return 1;
  }

  const float pwr = sig::simd::energy(iq_out.span());
  if (!(pwr > 20.0f && pwr < 28.0f))
  {
    return 2;
  }

  const sig::llr8_t neg_max{-200};
  if ((-neg_max).raw != 127)
  {
    return 3;
  }

  constexpr sig::static_fft_t<float, 64> fft64;
  sig::static_buffer_t<std::complex<float>, 64> spec;
  if (!fft64.forward(iq_in.span(), spec.span()))
  {
    return 4;
  }

  sig::goertzel_t<float> g(0.125f, 1.0f);
  const auto g_bin = g.evaluate<std::complex<float>>(iq_in.span());
  if (std::abs(g_bin.real() - spec[8].real()) > 1e-2f)
  {
    return 5;
  }

  constexpr auto rrc_taps = sig::design_rrc<float, 33>(4.0, 0.35);
  sig::fir_t<std::complex<float>, float, 33> mf(rrc_taps);
  (void)mf.process(iq_in.span(), iq_out.span());

  sig::biquad_sos_t<float, 4> sos;
  if (!sig::design_butterworth_lowpass<float, 4>(4, 0.1, sos))
  {
    return 6;
  }
  if (std::abs(sos.step(1.0f)) <= 0.0f)
  {
    return 7;
  }

  constexpr sig::qam_modem_t<float, 16> qam16;
  const auto sym = qam16.modulate_symbol(0b1011U);
  if (qam16.slice_symbol(sym) != 0b1011U)
  {
    return 8;
  }

  sig::agc_t<std::complex<float>> agc(1.0f, 0.05f);
  sig::costas_loop_t<float> costas(sig::costas_mode_e::qpsk, 0.02);
  const auto tracked = costas.step(agc.step(sym));
  if (!std::isfinite(tracked.real()))
  {
    return 9;
  }

  static constexpr std::array<uint8_t, 9> CHECK_ASCII = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  static_assert(sig::crc32_t::compute(CHECK_ASCII) == 0xCBF43926U);
  if (sig::crc32_t::compute(CHECK_ASCII) != 0xCBF43926U || sig::crc32c_t::compute(CHECK_ASCII) != 0xE3069283U)
  {
    return 10;
  }

  sig::static_buffer_t<uint8_t, 255> rs_cw{};
  if (!sig::rs_255_239_t::encode(CHECK_ASCII, rs_cw.span()))
  {
    return 11;
  }
  rs_cw[3] ^= 0x5AU;
  const auto rs_fixed = sig::rs_255_239_t::decode(rs_cw.span().first(9 + sig::rs_255_239_t::PARITY_LEN));
  if (!rs_fixed || *rs_fixed != 1U || rs_cw[3] != '4')
  {
    return 12;
  }

  sig::conv_encoder_t cenc(sig::conv_presets::wlan_k7_r12());
  sig::viterbi_decoder_t vdec(sig::conv_presets::wlan_k7_r12(), 64);
  sig::static_buffer_t<uint8_t, 32> info_bits{};
  sig::static_buffer_t<uint8_t, 80> coded_bits{};
  sig::static_buffer_t<uint8_t, 32> dec_bits{};
  info_bits[0] = 1U;
  info_bits[5] = 1U;
  info_bits[19] = 1U;
  const auto c_res = cenc.encode(info_bits.span(), coded_bits.span());
  if (!c_res || !vdec.decode_hard(coded_bits.span().first(*c_res), dec_bits.span()) ||
      sig::count_bit_errors(info_bits.span(), dec_bits.span()) != 0U)
  {
    return 13;
  }

  sig::nco_t<float> fe_lo(0.125f);
  sig::fir_t<std::complex<float>, float, 33> fe_fir(rrc_taps);
  sig::agc_t<std::complex<float>> fe_agc(1.0f, 0.05f);
  auto fe_pipe = sig::mix_down_stage(fe_lo) | fe_fir | fe_agc | sig::scale_stage(0.5f);
  const auto pipe_io = fe_pipe.process(iq_in.span(), iq_out.span());
  if (pipe_io.produced != 64U)
  {
    return 14;
  }

  return 0;
}
