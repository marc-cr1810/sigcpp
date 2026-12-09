# Math, windows & NCO

Headers: `<sig/core/math.hpp>`, `<sig/core/window.hpp>`, `<sig/core/nco.hpp>`.

## Mathematical constants & `constexpr` math (`sig::cx`)

Typed constants are templated on `float` or `double` (`sig::PI<float>`, `sig::TWO_PI<double>`, `sig::HALF_PI<T>`, `sig::INV_PI<T>`, `sig::INV_TWO_PI<T>`, `sig::SQRT2<T>`, `sig::INV_SQRT2<T>`, `sig::LN2<T>`, `sig::LN10<T>`).

Because standard `<cmath>` `constexpr` coverage varies across toolchains and C standard libraries, `sig::cx` provides portable, full-double-precision `constexpr` implementations for compile-time filter, window, and FFT table generation:

* `sig::cx::sin(rad)`, `sig::cx::cos(rad)`, `sig::cx::sincos(rad)`
* `sig::cx::sinc(x)` — normalized $\operatorname{sinc}(x) = \frac{\sin(\pi x)}{\pi x}$ with $\operatorname{sinc}(0) = 1$
* `sig::cx::sqrt(x)`, `sig::cx::exp(x)`, `sig::cx::abs(x)`
* `sig::cx::bessel_i0(x)` — modified Bessel function $I_0(x)$ for Kaiser windows

---

## Fast runtime approximations & CORDIC

For real-time demodulators, PLL phase detectors, AGC loops, and spectrum displays:

| Function | Accuracy (`float`) | Typical use |
| :--- | :--- | :--- |
| `sig::fast_sincos(rad)` | $< 5 \times 10^{-7}$ across $[-6000, 6000]\text{ rad}$ | Carrier recovery, local oscillators |
| `sig::fast_atan2(y, x)` | $< 2 \times 10^{-6}\text{ rad}$ across all 4 quadrants | FM discriminators, PLL error detectors |
| `sig::fast_log2(x)` / `fast_log10(x)` | $< 1.5 \times 10^{-5}$ | Log-domain AGC, dB power displays |
| `sig::linear_to_db10(pwr, floor_db)` | $< 1.5 \times 10^{-3}\text{ dB}$ | Power to $10\log_{10}(P)$ clamped at `floor_db` |
| `sig::linear_to_db20(amp, floor_db)` | $< 3.0 \times 10^{-3}\text{ dB}$ | Amplitude to $20\log_{10}(A)$ |
| `sig::db10_to_linear(db)` / `db20_to_linear(db)` | Exact double series | Gain and SNR threshold setup |
| `sig::wrap_phase_pi(rad)` | Exact modular fold | Wrap phase errors into $[-\pi, \pi)$ |

`sig::cordic::sincos(rad)` and `sig::cordic::vector_to_polar(i, q)` provide a 24-stage shift-and-add CORDIC reference ($< 2 \times 10^{-6}\text{ rad}$ error) matching hardware FPGA/ASIC CORDIC blocks.

---

## Window functions (`<sig/core/window.hpp>`)

`sigcpp` distinguishes between the two window symmetries required in DSP:

* `sig::window_symmetry_e::periodic` *(default)* — denominator $N$ (DFT-even). Use for **FFT, STFT, and Welch PSD** analysis so overlapped frames satisfy Constant/Nonzero Overlap-Add without duplicating endpoints.
* `sig::window_symmetry_e::symmetric` — denominator $N - 1$. Use for **linear-phase FIR filter design** so $w[n] = w[N - 1 - n]$.

Supported tapers (`sig::window_e`): `rectangular`, `hann`, `hamming`, `blackman`, `blackman_harris_4` ($-92\text{ dB}$ sidelobes), `blackman_harris_7` ($\approx -180\text{ dB}$ sidelobes), `flattop` ($< 0.01\text{ dB}$ amplitude scalloping error), `bartlett`, `welch`, `kaiser` (`param = beta`), and `tukey` (`param = alpha` in $[0, 1]$).

```cpp
#include <sig/core/window.hpp>

// Compile-time window table placed directly into .rodata (0 startup cost, 0 heap):
constexpr auto KAISER_65 = sig::make_window<float, 65>(
    sig::window_e::kaiser,
    sig::window_symmetry_e::symmetric,
    /*beta=*/8.6f);

// Or fill a runtime span and inspect calibration metrics (coherent gain, ENBW):
sig::aligned_buffer_t<float> win(1024);
sig::fill_window<float>(win.span(), sig::window_e::hann, sig::window_symmetry_e::periodic);
const auto metrics = sig::compute_window_metrics<float>(win.span());
// metrics.coherent_gain == 0.5, metrics.enbw_bins == 1.5
```

---

## Numerically Controlled Oscillator (`sig::nco_t`)

`sig::nco_t<T>` synthesizes complex carriers $e^{j \phi[k]}$ and translates signals in frequency without floating-point phase drift. Internally, phase is accumulated as an exact 64-bit unsigned turn fraction (`uint64_t`), achieving $2^{-64}$ cycles/sample ($\approx 5.4 \times 10^{-20}$) resolution with zero cumulative drift over arbitrarily long uptimes.

```cpp
#include <sig/core/nco.hpp>

// Construct from physical Hz and sample rate (with optional initial phase in radians):
sig::nco_t<float> rx_lo(250'000.0f, /*sample_rate_hz=*/2'000'000.0f);

// Or construct from normalized frequency in cycles/sample [-0.5, +0.5):
auto norm_lo = sig::nco_t<float>::from_normalized(0.125f);

// Vectorized block mixing (single memory pass, ~860+ MSPS on AVX2, 0 heap allocations):
rx_lo.mix_down(rf_iq_in, baseband_iq_out); // in[k] * exp(-j * phi[k])
rx_lo.mix_up(baseband_iq_in, rf_iq_out);   // in[k] * exp(+j * phi[k])
rx_lo.generate(carrier_out);               // exp(+j * phi[k])

// Sample-by-sample stepping & fine closed-loop phase/frequency nudging (for PLL / Costas loops):
auto sample = rx_lo.mix_down_step(rf_iq_in[0]);
rx_lo.adjust_phase(phase_err_rad * alpha);
rx_lo.adjust_angular_frequency(phase_err_rad * beta);
```
