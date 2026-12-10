# Spectral analysis

Header: `<sig/spectral.hpp>` (or individual headers under `<sig/spectral/...>`).

## Calibrated Welch PSD (`sig::welch_psd_t<SampleT>`)

`welch_psd_t` computes averaged modified periodograms over overlapping windowed segments with zero heap allocations during `estimate()` / `estimate_db()`.

* **Real inputs (`float`, `double`)**: produces a **one-sided** spectrum of `n_fft / 2 + 1` bins covering $[0, f_s / 2]$, folding negative-frequency energy ($+3\text{ dB}$) onto interior bins $0 < k < N/2$ while leaving DC and Nyquist un-doubled.
* **Complex IQ inputs (`std::complex<T>`)**: produces a **two-sided** spectrum of `n_fft` bins, DC-centered onto $[-f_s / 2, +f_s / 2)$ by default (`fft_shift_complex = true`).

### Density vs. power spectrum scaling (`sig::psd_scaling_e`)

* `sig::psd_scaling_e::density` *(default, $\text{units}^2 / \text{Hz}$)* — normalized by $\frac{1}{f_s \sum w[n]^2}$. Parseval-exact for noise and wideband signals: integrating `sum(psd) * (fs / n_fft)` yields the signal's true time-domain variance $\sigma^2$.
* `sig::psd_scaling_e::spectrum` *($\text{units}^2$ per bin)* — normalized by $\frac{1}{(\sum w[n])^2}$. Calibrated for discrete tones: a bin-centered complex tone $A e^{j\omega t}$ reads $|A|^2$ and a real sinusoid $A\cos(\omega t)$ reads $A^2 / 2$.

```cpp
#include <sig/spectral.hpp>

sig::welch_psd_t<float> psd_est({
  .segment_len = 1024,
  .overlap_len = 512,
  .n_fft = 1024,
  .sample_rate_hz = 48'000.0,
  .window = sig::window_e::hann,
  .scaling = sig::psd_scaling_e::density,
  .detrend = sig::psd_detrend_e::mean,
});

sig::aligned_buffer_t<float> freqs(psd_est.num_bins());
sig::aligned_buffer_t<float> psd_db(psd_est.num_bins());

psd_est.frequencies(freqs.span());
psd_est.estimate_db(audio_samples, psd_db.span(), /*floor_db=*/-160.0f);
```

---

## Short-Time Fourier Transform (`sig::stft_t` & `sig::istft_t`)

`stft_t` and `istft_t` perform forward time-frequency analysis and **weighted overlap-add** synthesis:

$$\hat{x}[n] = \frac{\sum_m w[n - m H] \, y_m[n - m H]}{\sum_m w^2[n - m H]}$$

`istft_t::configure()` verifies the Nonzero Overlap-Add condition (`sig::check_nola(window, hop_len)`) up front so valid overlapped windows (such as periodic Hann at 50% or 75% overlap) reconstruct to floating-point machine precision.

```cpp
sig::stft_options_t opts{
  .win_len = 256,
  .hop_len = 64,
  .n_fft = 512, // Optional zero-padded frequency oversampling
  .window = sig::window_e::hann,
  .symmetry = sig::window_symmetry_e::periodic,
};

sig::stft_t<float> stft(opts);
sig::istft_t<float> istft(opts);

const std::size_t frames = stft.num_frames(signal.size());
sig::aligned_buffer_t<std::complex<float>> spectrogram(frames * stft.num_bins());

// Row-major [frame][bin] spectrogram (0 heap allocations):
stft.analyze(signal.span(), spectrogram.span());

// Modify spectrogram bins here (e.g., spectral gating / masking), then resynthesize:
const std::size_t out_len = istft.output_length(frames);
sig::aligned_buffer_t<float> reconstructed(out_len);
sig::aligned_buffer_t<float> norm_scratch(out_len);

istft.synthesize(spectrogram.span(), frames, reconstructed.span(), norm_scratch.span());
```

For low-latency streaming spectrograms / waterfalls, call `stft.analyze_frame(window_span, bins_out)` frame by frame.

---

## Hilbert analytic signal (`sig::hilbert_t<T>`)

Transforms a real frame $x[n]$ into its complex analytic representation $z[n] = x[n] + j \mathcal{H}\{x\}[n]$, enabling instantaneous AM envelope and FM frequency extraction:

```cpp
sig::hilbert_t<float> hilbert(512);
sig::aligned_buffer_t<std::complex<float>> analytic(512);
sig::aligned_buffer_t<float> envelope(512);
sig::aligned_buffer_t<float> inst_freq_hz(511);

hilbert.process(real_frame, analytic.span());
sig::instantaneous_envelope<float>(analytic.span(), envelope.span());
sig::instantaneous_frequency<float>(analytic.span(), sample_rate_hz, inst_freq_hz.span());
```

`instantaneous_frequency()` writes one value fewer than its input, because each value is the phase step between two neighboring samples. It runs on the same SIMD discriminator kernel as `fm_demodulator_t`. It is one-shot: nothing carries into the next call. To demodulate a stream, use `fm_demodulator_t` from `<sig/modem/fm.hpp>` (see [modems](modems_and_sync.md#2a-analog-fm-sigmodemfmhpp)).

---

## Goertzel single-tone resonator (`sig::goertzel_t<T>`)

Evaluates $X(f_{\text{target}}) = \sum_{n=0}^{N-1} x[n] e^{-j 2\pi (f_{\text{target}} / f_s) n}$ for a single tone (DTMF, CTCSS, pilot tones) at **1 real MAC per real sample** with zero heap memory. Supports arbitrary **fractional** frequencies that do not fall on an integer FFT bin:

```cpp
// Detect 697 Hz DTMF tone at 8 kHz sample rate over a 205-sample block:
sig::goertzel_t<float> tone_697(697.0f, 8000.0f);

std::complex<float> phasor = tone_697.evaluate<float>(pcm_block);
float power = std::norm(phasor);
```
