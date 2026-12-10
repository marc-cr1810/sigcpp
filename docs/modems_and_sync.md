# Digital modems & synchronization (`<sig/modem.hpp>`, `<sig/sync.hpp>`)

`sigcpp` provides complete, allocation-free digital modulation, soft-decision LLR demapping, multicarrier CP-OFDM, carrier/symbol synchronization, adaptive channel equalization, burst frame correlation, and deterministic RF channel impairment simulation.

Every steady-state processing entry point (`modulate_*`, `demodulate_*`, `step`, `process`, `find_best`, `apply`) executes with **zero dynamic heap allocations** and no exceptions.

---

## 1. Gray-coded M-PSK, M-QAM & soft LLR demapping (`<sig/modem/constellation.hpp>`)

### LLR sign convention

All soft demappers in `sigcpp` follow the standard log-likelihood ratio definition matching `sig::llr8_t`:

$$L(b_k) = \ln \frac{P(b_k = 0 \mid y)}{P(b_k = 1 \mid y)}$$

* **Positive LLR (`L > 0`)** indicates bit **`0`** (`llr.hard_bit() == 0`).
* **Negative LLR (`L < 0`)** indicates bit **`1`** (`llr.hard_bit() == 1`).
* `noise_variance` ($N_0 = \mathbb{E}[|w|^2] = 2\sigma_{\text{rail}}^2$) is the complex AWGN variance per symbol. Convert $E_b / N_0$ (in dB) to $N_0$ for unit-energy constellations via `sig::eb_n0_to_noise_variance(eb_n0_db, bits_per_symbol)`.

### `psk_modem_t<T, Order>` (`Order` = 2, 4, 8, 16, 32, 64)

`psk_modem_t` constructs unit-energy ($|s_k|^2 = 1$) Gray-mapped PSK constellations at `constexpr` compile time:

* **BPSK (`Order = 2`)**: `0 -> +1 + j0`, `1 -> -1 + j0`.
* **QPSK (`Order = 4`)**: $\pi/4$-rotated corners $(\pm 1 \pm j)/\sqrt{2}$ with strict 1-bit Gray adjacency across quadrants.
* **Higher-order PSK (`8..64`)**: `table[b] = exp(j * (2*pi*gray_decode(b)/M + pi/M))`, ensuring every adjacent geometric point around the unit circle differs by strictly 1 bit.

```cpp
#include <sig/modem.hpp>
#include <sig/sync.hpp>

sig::psk_modem_t<float, 4> qpsk; // constexpr-constructible, zero heap

sig::aligned_buffer_t<uint8_t> tx_bits(2048); // unpacked bits {0, 1}, MSB-first per symbol
sig::aligned_buffer_t<std::complex<float>> syms(1024);
sig::aligned_buffer_t<sig::llr8_t> llrs(2048);

// Modulate 2048 bits -> 1024 QPSK symbols:
(void)qpsk.modulate_bits(tx_bits.span(), syms.span());

// Add AWGN at Eb/N0 = 6.0 dB:
const float n0 = static_cast<float>(sig::eb_n0_to_noise_variance(6.0, 2.0));
sig::channel_sim_t<float> chan(42);
chan.set_noise_variance(n0);
(void)chan.apply(syms.span(), syms.span());

// Soft-demodulate directly to symmetric [-127, +127] int8 LLRs for FEC decoders:
(void)qpsk.demodulate_llr8(syms.span(), n0, /*llr_scale=*/8.0f, llrs.span());
```

### `qam_modem_t<T, Order>` (`Order` = 4, 16, 64, 256, 1024, 4096)

`qam_modem_t` implements unit-average-energy ($\mathbb{E}[|s|^2] = 1$) square Gray-mapped $M$-QAM constellations using **separable 1D $\sqrt{M}$-PAM rails**:

* **$\mathcal{O}(1)$ hard slicing (`slice_symbol`, `demodulate_hard`)**: direct clamped integer rail quantization + `gray_encode` without scanning all $M$ points.
* **$\mathcal{O}(\sqrt{M})$ soft demapping (`demodulate_llr`, `demodulate_llr8`)**: evaluates independent I and Q 1D PAM distances ($64$ real distances for 4096-QAM instead of $4096$ 2D Euclidean distances). Pass `log_map_e::max_log` (default) for fast Max-Log-MAP or `log_map_e::exact` for exact Jacobian-logarithm Log-MAP.

```cpp
sig::qam_modem_t<float, 64> qam64; // 6 bits/symbol (3 bits I rail, 3 bits Q rail)

sig::aligned_buffer_t<uint8_t> bits(6000);
sig::aligned_buffer_t<std::complex<float>> iq(1000);
sig::aligned_buffer_t<float> soft_llr(6000);

(void)qam64.modulate_bits(bits.span(), iq.span());
(void)qam64.demodulate_llr(iq.span(), /*noise_variance=*/0.02f, soft_llr.span(), sig::log_map_e::exact);
```

### Differential PSK (`dpsk_modem_t<T, Order>`)

`dpsk_modem_t` encodes bit words onto differential phase transitions $s_n = s_{n-1} \cdot \Delta(\text{word})$ and recovers symbols via $z_n = y_n y_{n-1}^*$, making non-coherent reception immune to static carrier phase offsets without a Costas loop.

---

## 2. Continuous-phase FSK, MSK & GFSK (`<sig/modem/fsk.hpp>`)

`gfsk_modulator_t<T>` and `gfsk_demodulator_t<T>` provide constant-envelope continuous-phase frequency modulation and delay-and-multiply quadrature FM discrimination:

* Set `gaussian_bt = 0.0` (with modulation index `h = 0.5`) for **Minimum Shift Keying (MSK)** or continuous-phase **2-FSK**.
* Set `gaussian_bt > 0.0` (e.g. `0.5` for Bluetooth Basic Rate / BLE, `0.3` for GMSK/DECT) to shape NRZ pulses through an internal `fill_gaussian` FIR filter prior to phase integration.

```cpp
#include <sig/modem.hpp>

constexpr std::size_t SPS = 8;
sig::gfsk_modulator_t<float> tx_gfsk(SPS, /*modulation_index=*/0.5, /*gaussian_bt=*/0.5, /*filter_span_symbols=*/4);
sig::gfsk_demodulator_t<float> rx_gfsk(SPS, /*modulation_index=*/0.5);

sig::aligned_buffer_t<uint8_t> tx_bits(256);
sig::aligned_buffer_t<std::complex<float>> rf_iq(256 * SPS);
sig::aligned_buffer_t<float> soft_bits(256);

(void)tx_gfsk.modulate_bits(tx_bits.span(), rf_iq.span());
// Demodulate soft samples (>0 for bit 0, <0 for bit 1) or hard bits via demodulate_hard():
(void)rx_gfsk.demodulate_soft(rf_iq.span(), soft_bits.span());
```

---

## 2a. Analog FM (`<sig/modem/fm.hpp>`)

`fm_demodulator_t<T>` and `fm_modulator_t<T>` are streaming analog FM blocks for broadcast audio, NBFM voice, and any other continuous message. Deviation is set either as a fraction of the sample rate or in hertz:

* $k_f$ is the peak deviation in cycles per sample, so a message $m = \pm 1$ swings the carrier by $\pm k_f f_s$. It must lie in $(0, 0.5]$.
* `from_hz(75'000.0, 250'000.0)` gives $k_f = 0.3$, which is broadcast FM at a 250 kHz baseband.

**Demodulator.** It is a quadrature discriminator: $m[n] = \arg(x[n]\,x^*[n-1]) / (2\pi k_f)$.

* The output does not depend on the input level, so it needs no AGC in front of it.
* Silence demodulates to 0.
* The previous sample is carried between calls, so any chunking gives the same output. The SIMD body and its scalar tail may differ in the last bit.
* After `reset()` there is no previous sample, so the first output is 0.
* The float path runs a dispatched kernel (SSE4.1, AVX2, AVX-512 and NEON). Its polynomial atan2 is accurate to 2e-6 rad, or 1e-6 of full-scale message at $k_f = 0.3$.

**Modulator.** It keeps its phase in a 32-bit integer accumulator.

* Over any length of run, the phase is the exact wrapped sum of the quantized steps, so it does not drift.
* The float path computes sin and cos from the integer phase in a vectorized pass, accurate to 3e-7. `step()` and `process()` give the same bits.

**De-emphasis.** `design_fm_deemphasis<T>(tau_s, fs_hz)` designs the matching first-order lowpass as a `biquad_t`:

* Use 75 µs for the Americas and 50 µs for Europe.
* It is a bilinear transform prewarped at $1/(2\pi\tau)$, so it is exactly −3 dB at the corner and unity at DC.

All three are 1:1 pipe stages. The demodulator turns the stream from complex to real partway through a chain:

```cpp
#include <sig/filter.hpp>
#include <sig/modem.hpp>
#include <sig/pipe.hpp>

// 1 MS/s wire samples with the station at +200 kHz, demodulated to 48 kHz audio.
sig::nco_t<float> lo = sig::nco_t<float>::from_normalized(0.2);
constexpr auto taps = sig::design_fir_lowpass<float, 65>(0.1, sig::window_e::blackman_harris_4);
sig::fir_decimator_t<std::complex<float>, float, 65> dec(taps, 4);
auto dem = sig::fm_demodulator_t<float>::from_hz(75'000.0, 250'000.0);
sig::biquad_t<float> deemph(*sig::design_fm_deemphasis<float>(75e-6, 250'000.0));
sig::arbitrary_resampler_t<float> to_audio(48'000.0 / 250'000.0);

auto rx = sig::ci16_to_cf32_stage() | sig::mix_down_stage(lo) | dec | dem | deemph | to_audio;
const auto io = rx.process(wire_samples, audio);   // audio: std::span<float>
```

For a one-shot measurement on a finished frame (a Hilbert transform's output, say), `instantaneous_frequency()` in `<sig/spectral/hilbert.hpp>` runs the same kernel without state.

---

## 3. Cyclic-prefix OFDM transceiver (`<sig/modem/ofdm.hpp>`)

`ofdm_transceiver_t<T>` packages a complete multicarrier physical layer backed by `fft_plan_t<T>` with pre-allocated scratch buffers so `modulate()` and `demodulate()` run with zero heap allocations:

* Configurable FFT size `n_fft`, cyclic prefix length `cp_len`, nulled DC & guard-band edges, and deterministic BPSK comb pilot subcarriers (either via `configure_standard(...)` or an arbitrary `std::span<const subcarrier_e>` DC-centered carrier map).
* Automatic LS pilot channel estimation, piecewise-linear complex channel interpolation across data subcarriers, and 1-tap **MMSE** (`noise_variance > 0`) or **Zero-Forcing** (`noise_variance == 0`) frequency-domain equalization.

```cpp
#include <sig/modem.hpp>

// 64-subcarrier OFDM with 16-sample CP, 6 guard carriers per edge, pilot every 8 carriers:
sig::ofdm_transceiver_t<float> ofdm(/*n_fft=*/64, /*cp_len=*/16, /*guard_band_each_side=*/6, /*pilot_spacing=*/8);

const std::size_t n_syms = 20;
sig::aligned_buffer_t<std::complex<float>> tx_qam(n_syms * ofdm.num_data_carriers());
sig::aligned_buffer_t<std::complex<float>> td_iq(n_syms * ofdm.symbol_samples());
sig::aligned_buffer_t<std::complex<float>> rx_qam(n_syms * ofdm.num_data_carriers());

(void)ofdm.modulate(tx_qam.span(), td_iq.span());
(void)ofdm.demodulate(td_iq.span(), rx_qam.span(), /*mmse_noise_variance=*/0.01f);
```

---

## Configuration

Every loop and block here is set up the same way: the constructor calls `configure()`, which returns `result_t<void>` and rejects a setting it cannot honour (a loop bandwidth outside (0, 0.25], a non-positive damping or target level, fewer than 2 samples per symbol for Gardner) instead of clamping it to something else. A rejected block reports `valid() == false` and its `process()` handles nothing.

## 4. Automatic gain control (`<sig/sync/agc.hpp>`)

`agc_t<SampleT>` updates gain in the **logarithmic (neper) domain** rather than linear amplitude space, ensuring settling time is invariant across $> 80\text{ dB}$ input step jumps (unlike linear AGCs that stall on weak signals and overshoot on strong bursts).

```cpp
#include <sig/sync.hpp>

sig::agc_t<std::complex<float>> agc(/*target_level=*/1.0f, /*bandwidth=*/0.02f, /*max_gain=*/10'000.0f);
(void)agc.process(rx_iq.span(), norm_iq.span());

float rssi = agc.rssi_db(); // calibrated input level estimate in dBFS
bool ok = agc.locked();
```

With `set_gain_interval(n)` the AGC holds one gain per block of `n` samples, which makes it a scale and a reduction instead of a per-sample loop. A block that straddles two calls is finished in the second, so the output does not depend on how the stream is split.

**What block gain costs.** It is about 30× cheaper than the per-sample loop, and it holds a level as well as long as the signal changes slowly against the block. It cannot follow fades that change within a block: keep `n` well below the loop's time constant, about `1 / bandwidth` samples. Output level error on a tone with a ±10 dB sinusoidal fade, bandwidth 0.01:

| fade rate (cycles/sample) | per-sample | `n` = 64 | `n` = 256 |
|---|---:|---:|---:|
| 1e-5 | 0.04 dB | 0.06 dB | 0.23 dB |
| 1e-4 | 0.44 dB | 0.57 dB | 2.24 dB |
| 1e-3 | 3.77 dB | 4.95 dB | 8.68 dB |

Use per-sample gain where the envelope moves within a few hundred samples (bursts, fast fading); use block gain for a steady channel.

---

## 5. Carrier phase & frequency recovery (`<sig/sync/pll.hpp>`)

* **`pll_t<T>`**: Type-2 2nd-order Proportional-Integral phase-locked loop for unmodulated pilot tones and residual carrier tracking. Loop gains $(\alpha, \beta)$ are computed analytically from normalized loop bandwidth `loop_bw` and damping factor $\zeta$ (default $1/\sqrt{2}$).
* **`costas_loop_t<T>`**: Suppressed-carrier **Decision-Directed Costas Loop** (`costas_mode_e::bpsk`, `costas_mode_e::qpsk`, `costas_mode_e::psk8`). Avoids $M$-th power squaring noise amplification at low-to-moderate SNR.

Frequencies are in cycles/sample, as everywhere in sigcpp; only phases are in radians. `set_frequency_limit(f)` bounds the tracked offset (default 0.5 for `pll_t`, $1/2\pi$ for `costas_loop_t`), and `reset(phase_rad)` followed by `set_normalized_frequency(f)` seeds a loop from an acquisition estimate.

```cpp
sig::costas_loop_t<float> costas(sig::costas_mode_e::qpsk, /*loop_bw=*/0.02);
(void)costas.set_frequency_limit(0.05f);
costas.set_normalized_frequency(coarse_cfo_cycles_per_sample);

for (std::size_t i = 0; i < syms.size(); ++i)
{
  syms[i] = costas.step(syms[i]);
}
float cfo_cycles_per_sample = costas.normalized_frequency();
```

---

## 6. Symbol timing recovery (`<sig/sync/timing.hpp>`)

Both symbol synchronizers combine an internal **4-tap Farrow cubic fractional delay interpolator** (`farrow_cubic_t`) with a 2nd-order PI clock-recovery loop that tracks both static fractional timing offset and sample-clock PPM drift:

* **`symbol_sync_gardner_t<T>`**: Non-data-aided **Gardner** timing error detector ($\text{Re}\{(y_k - y_{k-1})^* y_{k-1/2}\}$). Independent of carrier phase — can run **upstream** of `costas_loop_t` during acquisition (`sps >= 2.0`).
* **`symbol_sync_mm_t<T>`**: Decision-directed **Mueller & Muller** timing error detector ($\text{Re}\{\hat{d}_{k-1}^* y_k - \hat{d}_k^* y_{k-1}\}$). Operates down to `sps >= 1.5` once carrier frequency offset is small or locked.

```cpp
// Recover 1 symbol/output from a 4-samples/symbol matched-filtered RRC stream:
sig::symbol_sync_gardner_t<float> timing(/*sps=*/4.0, /*loop_bw=*/0.015);
const auto res = timing.process(matched_filtered_iq.span(), recovered_symbols.span());
// res.consumed input samples -> res.produced 1-SPS symbol decisions
```

---

## 7. Adaptive channel equalization (`<sig/sync/equalizer.hpp>`)

* **`nlms_equalizer_t<T>`**: Energy-normalized Least Mean Squares FIR equalizer backed by `mirrored_delay_t` + `sig::simd::dot_product`. Supports pilot-trained updates (`step_train(rx, desired)`), decision-directed updates (`step_dd(rx, slicer_fn)`), frozen filtering (`filter_only(rx)`), and dynamic step-size gear-shifting (`set_step_size(mu)`).
* **`cma_equalizer_t<T>`**: Blind Normalized Constant Modulus Algorithm (Godard $p = 2$, $R_2 = \mathbb{E}[|s|^4]/\mathbb{E}[|s|^2] = 1.0$ for PSK, $1.32$ for unit-energy 16-QAM). Follow `cma_equalizer_t` with `costas_loop_t` to resolve phase rotation.

```cpp
sig::cma_equalizer_t<float> cma(/*num_taps=*/25, /*step_size=*/0.20f, /*modulus_r2=*/1.0f);
sig::costas_loop_t<float> costas(sig::costas_mode_e::qpsk, 0.02);

for (std::size_t n = 0; n < rx_syms.size(); ++n)
{
  if (n == 4000)
  {
    cma.set_step_size(0.05f); // gear-shift from fast acquisition to low-misadjustment tracking
  }
  out_syms[n] = costas.step(cma.step(rx_syms[n]));
}
```

---

## 8. Preamble generation & burst frame detection (`<sig/sync/frame_sync.hpp>`)

### Sync sequence generators (`constexpr`-capable)

* **`fill_barker<T>(length, out)`**: Exact optimal Barker BPSK codes for lengths `2, 3, 4, 5, 7, 11, 13`.
* **`fill_m_sequence_bits(degree, out_bits)`**: Maximal-length LFSR PN sequences of length $2^m - 1$ for degrees $m \in [2, 16]$.
* **`fill_gold_sequence<T>(degree, shift_b, out_bpsk)`**: Low-cross-correlation Gold BPSK spreading/preamble codes.
* **`fill_zadoff_chu<T>(root_u, out_iq)`**: Constant-Amplitude Zero-Autocorrelation (**CAZAC**) Zadoff-Chu complex sequences (used in LTE/5G NR PRACH, PSS, and precision burst timing/CFO estimation; `std::gcd(root_u, N) == 1`).

### `frame_correlator_t<T>`

`frame_correlator_t<T>` evaluates the Cauchy-Schwarz energy-normalized inner product:

$$\text{score}[n] = \frac{\left|\sum_{k=0}^{L-1} w_n[k]\,p^*[k]\right|^2}{\|w_n\|^2\,\|p\|^2} \in [0, 1]$$

using `mirrored_delay_t` + `sig::simd::dot_conj_product` and `sig::simd::energy`. Because the score is normalized by instantaneous receive window energy, a fixed detection threshold (e.g. `0.75f`) works reliably even before AGC settles, and `hit.channel_gain()` directly yields the complex Least-Squares channel tap $\hat{h} = \langle w, p\rangle / \|p\|^2$ for immediate amplitude/phase derotation.

```cpp
sig::aligned_buffer_t<std::complex<float>> zc_preamble(63);
(void)sig::fill_zadoff_chu<float>(/*root_u=*/1, zc_preamble.span());

sig::frame_correlator_t<float> detector(zc_preamble.span(), /*threshold=*/0.75f);
const auto hit = detector.find_best(rx_burst.span());
if (hit.detected)
{
  const std::size_t payload_offset = hit.end_sample_index + 1;
  const std::complex<float> h_est = hit.channel_gain();
}
```

---

## 9. Deterministic channel impairment simulator (`<sig/sync/channel.hpp>`)

For reproducible BER regression tests and link-budget validation without `<random>` standard-library implementation drift across platforms:

* **`prng_t`**: Freestanding `constexpr` **Xoshiro256\*\*** PRNG with SplitMix64 seeding and exact Box-Muller unit-variance complex Gaussian generation (`complex_normal_unit<T>()`).
* **`channel_sim_t<T>`**: Chains tapped-delay-line **multipath ISI**, drift-free **CFO + initial carrier phase**, **IQ amplitude/phase imbalance + DC offset**, and calibrated **complex AWGN** in a single zero-allocation `apply(in, out)` pass.
