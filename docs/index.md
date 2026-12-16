# sigcpp

`sigcpp` (`namespace sig`) is a modern **C++23** digital signal processing, spectral analysis, digital communications, and forward error correction (FEC) library distributed under the **MIT License**.

It is designed as a clean, permissive-licensed alternative to GPL-encumbered libraries (such as FFTW, GNU Radio, VOLK, and TurboFEC), combining ergonomic `std::span` / `constexpr` C++23 APIs with multi-ISA SIMD dispatch and strict zero-allocation real-time guarantees.

## Core guarantees

* **MIT licensed & zero required dependencies** — drop into commercial, embedded, or open-source software without viral licensing or Boost/Python bloat.
* **Zero-heap, `-fno-exceptions -fno-rtti` hot paths** — every `step()`, `process()`, `forward()`, `inverse()`, and `estimate()` call executes with **zero dynamic allocations**, no exceptions, and no global planner locks.
* **Freestanding to server scale** — fixed-extent blocks (`static_buffer_t`, `mirrored_delay_t<T, N>`, `static_fft_t<T, N>`, `make_window`) evaluate at `constexpr` compile time and live in `.rodata` or stack memory on bare-metal MCUs, while hosted plans exploit AVX2, AVX-512, and ARM64 NEON.
* **Differential multi-ISA testing** — every SIMD kernel (`sse41`, `avx2`, `avx512`, `neon64`) is verified against the portable `scalar` oracle across prime and unaligned buffer sizes.

## Documentation index

* **[Getting started](getting_started.md)** — Toolchain requirements, building, CMake / `pkg-config` integration, and build options.
* **[Core types, buffers & errors](core_and_types.md)** — Sample concepts, fixed-point (`q15_t`, `q31_t`), SDR IQ wire formats (`iq16_t`, `iqu8_t`), `llr8_t`, aligned buffers, and `mirrored_delay_t`.
* **[Math, windows & NCO](math_windows_nco.md)** — `constexpr` math (`sig::cx::*`), fast trig/log/dB approximations, CORDIC, spectral/FIR windows, and drift-free 64-bit `nco_t` mixers.
* **[SIMD dispatch & vector kernels](simd_dispatch.md)** — Runtime CPU detection, `SIGCPP_FORCE_ARCH`, and direct `sig::simd::*` vector primitives.
* **[FFT, fast convolution & correlation](fft_and_transforms.md)** — `static_fft_t`, thread-safe arbitrary-length `fft_plan_t` (straight-line kernels for short lengths, decimation in time for lengths divisible by 4, Stockham for odd and twice-odd, prime factors up to 97 in either, Bluestein for the rest), `rfft_plan_t`, streaming overlap-save `fast_convolver_t`, and cross-correlation (`xcorr_plan_t`, `autocorr`, GCC-PHAT delay estimation, `matched_filter_t`).
* **[Spectral analysis](spectral_analysis.md)** — Calibrated `welch_psd_t`, `stft_t` / `istft_t` weighted overlap-add, `hilbert_t` analytic signals, and `goertzel_t` tone detectors.
* **[Filters & multirate processing](filters_and_multirate.md)** — `constexpr` windowed-sinc / Kaiser / RRC / Parks-McClellan Remez FIR design, SIMD `fir_t`, rational & arbitrary polyphase resamplers, Butterworth/Chebyshev `biquad_sos_t`, CIC, and $M$-channel PFB channelizers.
* **[Digital modems & synchronization](modems_and_sync.md)** — Gray PSK/QAM (up to 4096-QAM) with Max-Log & exact Log-MAP soft LLR demapping, DPSK, MSK/GFSK, analog FM modulator/demodulator with de-emphasis, CP-OFDM, log-domain `agc_t`, `pll_t`/`costas_loop_t`, Gardner & M&M timing sync, NLMS & blind CMA equalizers, Barker/Gold/Zadoff-Chu `frame_correlator_t`, and `channel_sim_t`.
* **[Forward error correction & framing](fec_and_framing.md)** — Bit-packers, `constexpr` + PCLMULQDQ/SSE4.2 `crc_t`, additive & multiplicative LFSR scramblers, Block/Forney/QPP interleavers, SIMD `viterbi_decoder_t` ($K=3..9$, puncturing, WAVA tail-biting), `GF(2^m)` Reed-Solomon & BCH, 3GPP LTE BCJR Turbo, IEEE 802.11 Layered Min-Sum QC-LDPC, and 5G-style CA-SCL Polar codes.
* **[Pipelines, lock-free runtime & file I/O](pipelines_and_io.md)** — Layer 2 tiled `operator|` pipeline fusion, Layer 3 POSIX `memfd`/`mmap` double-mapped virtual ring buffers (`vm_ring_buffer_t`), typed `stream_tag_t`, multi-threaded `flowgraph_t`, raw IQ (`cf32`, `ci16`, `cu8`), RIFF/WAVE, and dependency-free SigMF archive I/O.
* **[Stability & production readiness](stability.md)** — What is tested on which compilers and ISAs, stable vs evolving modules, versioning, and the allocation, exception, thread and numeric guarantees.
* **[Benchmarks](benchmarks.md)** — Every block with a counterpart in FFTW, pocketfft, liquid-dsp or turbofec, checked for agreement and timed in one harness; whole receiver and transmitter chains as `sig::pipe`, as blocks called one by one, and in liquid-dsp.

## At a glance

```cpp
#include <cstdio>
#include <sig/sig.hpp>

auto main() -> int
{
  constexpr std::size_t N = 4096;
  constexpr float FS_HZ = 1'000'000.0f;

  // 1. Allocate 64-byte SIMD-aligned IQ buffers once at startup.
  sig::aligned_buffer_t<std::complex<float>> iq(N);
  sig::aligned_buffer_t<float> psd_db(1024);
  sig::aligned_buffer_t<float> freqs(1024);

  // 2. Synthesize a +125 kHz complex carrier with a drift-free 64-bit NCO.
  sig::nco_t<float> lo(125'000.0f, FS_HZ);
  lo.generate(iq.span());

  // 3. Estimate a calibrated DC-centered Welch PSD in dB (0 heap allocations in estimate_db).
  sig::welch_psd_t<std::complex<float>> welch({
    .segment_len = 1024,
    .overlap_len = 512,
    .n_fft = 1024,
    .sample_rate_hz = FS_HZ,
    .window = sig::window_e::blackman_harris_4,
    .scaling = sig::psd_scaling_e::spectrum,
  });

  if (welch.estimate_db(iq.span(), psd_db.span()) && welch.frequencies(freqs.span()))
  {
    std::printf("Bin 640 (%.0f Hz): %.2f dBFS\n", freqs[640], psd_db[640]);
  }
  return 0;
}
```
