# Filters & multirate processing

Header: `<sig/filter.hpp>` (or individual headers under `<sig/filter/...>`).

All digital frequencies in `<sig/filter.hpp>` are specified in **normalized cycles/sample** $f_{\text{norm}} = f_{\text{Hz}} / f_{s,\text{Hz}} \in (0, 0.5)$, where $0.5$ is the Nyquist frequency ($f_s / 2$).

---

## Compile-time & runtime FIR filter design (`<sig/filter/fir_design.hpp>`)

### Kaiser automatic tap-count & $\beta$ estimation

Rather than guessing FIR filter orders by trial and error, `sig::kaiser_estimate(atten_db, transition_norm)` computes the odd tap count and Kaiser $\beta$ required to achieve a target stopband attenuation across a normalized transition bandwidth $\Delta f / f_s$:

```cpp
// 80 dB stopband attenuation across a 20 kHz transition at 1 MSPS (0.02 cycles/sample):
constexpr auto SPEC = sig::kaiser_estimate(80.0, 20'000.0 / 1'000'000.0);
// SPEC.num_taps == 225, SPEC.beta == 7.857
```

### Windowed-sinc linear-phase FIRs

Every designer comes in both a `constexpr` fixed-size helper returning `std::array<T, NumTaps>` (for `.rodata` embedding) and a span-based `fill_*` function for dynamic orders:

* `sig::design_fir_lowpass<T, N>(cutoff_norm, window, param)` / `sig::fill_fir_lowpass(...)`
* `sig::design_fir_highpass<T, N>(cutoff_norm, window, param)` / `sig::fill_fir_highpass(...)` *(odd N)*
* `sig::design_fir_bandpass<T, N>(low_norm, high_norm, window, param)` / `sig::fill_fir_bandpass(...)`
* `sig::fill_fir_bandstop(taps_out, low_norm, high_norm, window, param)` *(odd N)*
* `sig::fill_fir_hilbert(taps_out, window, param)` *(Type-III odd-tap quadrature Hilbert FIR)*

### Digital communications pulse-shaping filters

* **Root-Raised-Cosine (`sig::design_rrc<T, N>(sps, rolloff)` / `sig::fill_rrc`)**: normalized to unit energy ($\sum h[n]^2 = 1$) so cascading a TX RRC with an RX matched RRC yields an exact Nyquist Raised-Cosine zero-ISI pulse ($h_{RC}[0] = 1, h_{RC}[k \cdot \text{sps}] = 0$). Handles both $t = 0$ and $t = \pm T_s / (4\alpha)$ removable singularities cleanly.
* **Raised-Cosine (`sig::fill_rc(taps_out, sps, rolloff)`)**: peak-normalized to $1.0$ at center tap.
* **Gaussian (`sig::fill_gaussian(taps_out, sps, bt_product)`)**: DC-normalized ($\sum h[n] = 1$) pulse shaper for GFSK / GMSK modems (Bluetooth, GSM, AIS).

```cpp
// Compile-time 65-tap RRC matched filter (4 samples/symbol, alpha = 0.35):
constexpr auto RRC_65 = sig::design_rrc<float, 65>(4.0, 0.35);
```

### Parks-McClellan (Remez) optimal equiripple FIR (`sig::design_remez`)

Designs minimax optimal Type-I (odd tap count) multi-band FIR filters via barycentric Remez exchange, returning the converged equiripple deviation $\delta$:

```cpp
constexpr std::array<sig::remez_band_t, 2> BANDS = {{
  {.low_norm = 0.00, .high_norm = 0.15, .desired = 1.0, .weight = 1.0},
  {.low_norm = 0.20, .high_norm = 0.50, .desired = 0.0, .weight = 10.0},
}};

sig::aligned_buffer_t<float> equiripple_taps(63);
auto delta = sig::design_remez<float>(BANDS, equiripple_taps.span());
```

---

## What `process()` returns

Every streaming block follows one of two contracts:

* **Blocks that keep the rate** (`fir_t`, `fast_convolver_t`, `biquad_t`, `agc_t`, `pll_t`, the FM blocks, ...) take exactly as many inputs as they write outputs and return that count, `min(in.size(), out.size())`, or 0 when not configured.
* **Blocks that change the rate, or work in groups** (decimators, interpolators, resamplers, timing loops, PFB channelizer and synthesizer, pipes) return `sig::io_count_t { consumed, produced }`. A block stops early when `out` fills, and `consumed` says where to resume: offer `in.subspan(consumed)` on the next call.

Every one of them gives the same output however the input is split into calls, to the rounding of its SIMD body against its scalar edges.

## SIMD FIR engines, decimators & interpolators (`<sig/filter/fir.hpp>`)

`fir_t` and `fir_decimator_t` accept either a compile-time `Extent` (zero heap, freestanding-ready) or `std::dynamic_extent` (SIMD-aligned heap allocated once in `configure()`). Taps can be real (`float`) while filtering complex IQ (`std::complex<float>`), or complex-by-complex.

```cpp
// Freestanding zero-heap static FIR:
sig::fir_t<std::complex<float>, float, 65> matched_filter(RRC_65);
matched_filter.process(rx_iq_in, filtered_iq_out);

// 4x polyphase FIR decimator (evaluates SIMD dot product only once every 4 inputs):
sig::fir_decimator_t<std::complex<float>, float, 65> decim4(RRC_65, /*factor=*/4);
const sig::io_count_t d = decim4.process(rx_iq_in, decimated_out);  // d.consumed, d.produced

// 4x polyphase FIR interpolator (eliminates zero-stuffed multiplications):
sig::fir_interpolator_t<std::complex<float>, float> interp4(RRC_65, /*factor=*/4);
const sig::io_count_t u = interp4.process(symbols_in, upsampled_out); // u.produced == u.consumed * 4
```

---

## Rational & arbitrary-rate resamplers (`<sig/filter/resampler.hpp>`)

### Exact rational $L / M$ resampler (`sig::polyphase_resampler_t`)

Reduces $L / M$ by $\gcd(L, M)$, auto-designs a Kaiser anti-aliasing prototype (or accepts custom taps), and evaluates **one polyphase arm per output sample**:

```cpp
// Convert 48 kHz -> 44.1 kHz (147 / 160) or 2.4 MSPS -> 1.0 MSPS (5 / 12):
sig::polyphase_resampler_t<std::complex<float>> resamp(5, 12, /*taps_per_arm=*/16, /*atten_db=*/85.0);
auto counts = resamp.process(in_iq, out_iq);
// counts.consumed, counts.produced
```

### Continuous fractional resampler (`sig::arbitrary_resampler_t`) & Farrow (`sig::farrow_cubic_t`)

For irrational resampling ratios or closed-loop clock-drift tracking (`set_rate()`). Both resamplers run a SIMD block kernel for real and complex float samples; double precision runs per sample:

```cpp
sig::arbitrary_resampler_t<std::complex<float>> arb(/*rate=*/0.7182818, /*taps_per_arm=*/16, /*num_arms=*/64);
auto counts = arb.process(in_iq, out_iq);
arb.set_rate(0.7182850); // Smoothly track PPM sample-clock offset without resetting state
```

**Interpolated or nearest arm.** By default each output blends the two arms either side of its phase (`arm_blend_e::interpolated`). `set_arm_blend(arm_blend_e::nearest)` uses one arm, so the phase is quantized to the arm spacing. That costs far more accuracy than it saves time. Error of a resampled tone against the ideal one, 16 taps per arm, rate 0.7183:

| arms | interpolated | nearest | time saved by nearest |
|---:|---:|---:|---:|
| 32 | -91 dB | -51 dB | 19% |
| 64 | -92 dB | -57 dB | 20% |
| 128 | -92 dB | -63 dB | 20% |

Nearest gains 6 dB per doubling of the arm count, while interpolated is already at the prototype filter's floor with 32. Use nearest only where -50 to -60 dB is enough, such as audio monitoring; keep interpolated for anything that is demodulated afterwards.

For ultra-low-latency 4-tap cubic Lagrange interpolation inside symbol timing synchronizers, use freestanding `sig::farrow_cubic_t<SampleT>` (`push(x)` + `interpolate(mu)`).

---

## IIR biquads, Butterworth, Chebyshev & DC blocker (`<sig/filter/iir.hpp>`)

`sig::biquad_sos_t<SampleT, MaxSections>` cascades Direct-Form II Transposed second-order sections completely **inline with zero heap allocations** (supporting orders up to `2 * MaxSections` and `constexpr` evaluation):

```cpp
sig::biquad_sos_t<std::complex<float>, 8> lpf;
sig::design_butterworth_lowpass(6, /*cutoff_norm=*/0.125, lpf); // -3.01 dB at 0.125
lpf.process(iq_in, iq_out);

// Chebyshev Type-I (equiripple passband) & Type-II (monotonic passband, equiripple stopband):
sig::biquad_sos_t<float, 8> cheb1, cheb2;
sig::design_chebyshev1_lowpass(5, /*ripple_db=*/0.5, /*cutoff_norm=*/0.15, cheb1);
sig::design_chebyshev2_lowpass(6, /*atten_db=*/60.0, /*stopband_norm=*/0.22, cheb2);

// Single-section RBJ notch / peaking EQ / lowpass / highpass / bandpass:
sig::biquad_t<float> notch_50hz(sig::design_biquad_notch<float>(50.0 / 48000.0, /*Q=*/25.0));

// First-order recursive SDR DC spike canceller:
sig::dc_blocker_t<std::complex<float>> dc_cancel(/*pole=*/0.995f);
dc_cancel.process(iq_in, iq_out);
```

`design_fm_deemphasis<T>(tau_s, fs_hz)` gives the first-order de-emphasis lowpass that follows an FM demodulator (75 µs or 50 µs) as a `biquad_t` section. It is unity at DC and exactly −3 dB at $1/(2\pi\tau)$.

---

## CIC multirate filters & PFB channelizers (`<sig/filter/channelizer.hpp>`)

### Multiplier-free CIC (`sig::cic_decimator_t` & `sig::cic_interpolator_t`)

Uses exact 64-bit modular two's-complement integrator/comb arithmetic (supporting $R^{\text{Stages}} \le 2^{43}$) with automatic unity-DC scaling and zero heap memory:

```cpp
sig::cic_decimator_t<std::complex<float>, /*Stages=*/3> cic_dec(/*factor=*/64);
const sig::io_count_t c = cic_dec.process(high_rate_iq, decimated_iq);
```

### $M$-channel Polyphase Filterbank Channelizer & Synthesizer (`sig::pfb_channelizer_t` / `sig::pfb_synthesizer_t`)

Demultiplexes a wideband IQ stream of sample rate $f_s$ into $M$ simultaneous baseband channels of rate $f_s / M$ centered at $f_k = k \cdot (f_s / M)$ (and inversely multiplexes $M$ narrowband channels back onto a wideband stream):

```cpp
// Split an 8 MSPS stream into eight 1 MSPS baseband channels (> 80 dB adjacent-channel isolation):
sig::pfb_channelizer_t<float> channelizer(/*num_channels=*/8, /*taps_per_channel=*/16, /*atten_db=*/85.0);

// Whole blocks of M wideband samples -> row-major [block][channel] baseband outputs (0 heap allocs).
// A trailing partial block is left unconsumed: io.consumed says where the next call starts.
const sig::io_count_t io = channelizer.process(wideband_iq, channel_frames_out);

// And back: whole [block][channel] frames -> M wideband samples each.
sig::pfb_synthesizer_t<float> synthesizer(8, 16, 85.0);
(void)synthesizer.process(channel_frames_out, wideband_out);
```
