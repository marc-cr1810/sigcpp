# Benchmarks against reference libraries

How sigcpp compares with FFTW, pocketfft, liquid-dsp and turbofec, block by block. Then whole chains, built as `sig::pipe` chains, as sigcpp blocks called one at a time, and as the same chains in liquid-dsp. Section 4 repeats the blocks on a Cortex-A53, the ARM deployment core.

Everything here is produced by `sigcpp-bench-ref` (`tools/bench_ref*.cpp`), which checks that the two implementations agree before it reports a time:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DSIGCPP_BENCH_REFERENCE=ON
cmake --build build --target sigcpp-bench-ref
taskset -c 2 ./build/sigcpp-bench-ref                 # everything
taskset -c 2 ./build/sigcpp-bench-ref blocks chains   # or any of: fft resampler blocks chains turbo
```

**Machine and method.** Intel Core Ultra 7 155H, one P-core pinned, AVX2 (no AVX-512), GCC 15 at `-O3`. The references are FFTW 3.3.10 (AVX2 build), pocketfft (header only, built with `-march=native`), liquid-dsp 1.7.0 and turbofec. Each figure is the best of five timed rounds after warm-up, with the clock spun up first. Ratios are **reference time / sigcpp time**, so above 1.0× means sigcpp is faster. The numbers move by a few percent from run to run, and the tables were filled over several runs: rows for blocks that changed were re-measured with their reference in the same run, other rows were left as they were. The rational and arbitrary resamplers, the per-sample AGC and the QAM rows are from 2026-12-15. For a version-against-version comparison with spreads and raw data, see [performance_evidence.md](performance_evidence.md).

## 1. Blocks

### FFT (complex float, forward, µs per transform)

| N | class | sigcpp | FFTW measure | ratio | FFTW estimate | pocketfft |
|---|---|---:|---:|---:|---:|---:|
| 64 | pow2 | 0.072 | 0.060 | 0.83× | 1.43× | 6.6× |
| 256 | pow2 | 0.238 | 0.215 | 0.90× | 1.56× | 9.1× |
| 1024 | pow2 | 1.10 | 1.03 | 0.93× | 1.66× | 8.1× |
| 4096 | pow2 | 5.29 | 5.43 | 1.03× | 1.92× | 9.3× |
| 16384 | pow2 | 33.5 | 33.9 | 1.01× | 2.45× | 7.4× |
| 65536 | pow2 | 159 | 183 | 1.15× | 2.36× | 7.6× |
| 240 | 5-smooth | 0.268 | 0.228 | 0.85× | 2.44× | 6.2× |
| 1200 | 5-smooth | 1.72 | 1.81 | 1.05× | 2.85× | 4.4× |
| 1536 | 5-smooth | 1.84 | 2.16 | 1.17× | 3.00× | 8.9× |
| 3840 | 5-smooth | 5.87 | 6.54 | 1.12× | 2.36× | 6.1× |
| 6144 | 5-smooth | 12.1 | 11.6 | 0.96× | 2.04× | 6.4× |
| 7500 | 5-smooth | 15.8 | 17.1 | 1.08× | 2.21× | 1.8× |
| 1400 | 7-smooth | 1.83 | 2.44 | 1.33× | 2.85× | 5.5× |
| 1408 | 11-smooth | 1.90 | 3.42 | 1.80× | 2.41× | 7.2× |
| 2016 | 7-smooth | 2.89 | 3.60 | 1.24× | 2.22× | 4.9× |
| 2156 | 11-smooth | 3.53 | 6.15 | 1.74× | 2.38× | 5.9× |
| 4032 | 7-smooth | 6.09 | 7.75 | 1.27× | 2.20× | 6.8× |
| 6300 | 7-smooth | 13.7 | 14.2 | 1.04× | 1.95× | 2.1× |
| 1183 | odd, 13-smooth | 2.71 | 5.86 | 2.17× | 2.2× | 3.8× |
| 1009 | prime | 6.50 | 21.1 | 3.25× | 3.31× | 2.2× |
| 2039 | prime | 13.4 | 20.1 | 1.50× | 2.45× | 7.2× |
| 4093 | prime | 36.8 | 50.4 | 1.37× | 2.42× | 5.6× |

The "FFTW estimate" and "pocketfft" columns are ratios against sigcpp. In short:
- Against FFTW's `MEASURE` plans, sigcpp is 7–17% behind on small powers of two.
- It is level from 4096 up, and ahead on most lengths with factors of 7, 11 and 13.
- It is 1.4–3.3× faster on primes.
- It is 2.1–4.6× faster on lengths with a prime factor from 17 to 97 (table below).
- It is 1.1–2.3× faster on odd and twice-odd lengths from 45 points up (table below).
- Against FFTW's `ESTIMATE` plans, which need no planning time, it is ahead everywhere from 45 points up.

**Odd and twice-odd lengths.** These go through the Stockham path. Until 0.2 it ran the first stage of every odd length, and the columns past the last whole vector of every other stage, in scalar code, and NEON had no vector Stockham kernel at all. Now one kernel vectorizes every stage on every target, and pairs of 3s run as one radix-9 stage. µs per transform:

| N | 45 | 125 | 243 | 486 | 729 | 1183 | 1890 | 2187 | 3125 | 4374 | 19683 | 59049 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sigcpp before | 0.163 | 0.391 | 1.14 | 2.35 | 3.55 | 8.66 | 7.57 | 11.5 | 11.4 | 25.1 | 127 | 412 |
| sigcpp now | 0.099 | 0.209 | 0.503 | 0.960 | 1.34 | 2.71 | 3.96 | 4.77 | 6.88 | 10.9 | 53.2 | 170 |
| FFTW measure | 0.112 | 0.358 | 0.820 | 1.50 | 2.71 | 5.86 | 6.11 | 10.1 | 14.8 | 17.7 | 116 | 373 |
| FFTW / sigcpp | 1.13× | 1.72× | 1.63× | 1.56× | 2.02× | 2.17× | 1.55× | 2.13× | 2.15× | 1.61× | 2.18× | 2.19× |

**Short lengths.** Below 64 points the cost was per call, not per butterfly, and FFTW was up to 3× faster (N = 6: 0.030 against 0.015 µs). Most lengths to 60 now have a straight-line kernel of their own, with the plan's call cost cut to about 4 ns. µs per transform:

| N | 3 | 5 | 7 | 8 | 9 | 12 | 13 | 16 | 17 | 24 | 26 | 34 | 39 | 48 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sigcpp before | 0.013 | 0.019 | 0.029 | 0.022 | 0.042 | 0.030 | 0.096 | 0.021 | 0.148 | 0.052 | 0.183 | 0.238 | 0.271 | 0.056 |
| sigcpp now | 0.006 | 0.007 | 0.010 | 0.007 | 0.012 | 0.010 | 0.029 | 0.012 | 0.048 | 0.024 | 0.047 | 0.073 | 0.114 | 0.049 |
| FFTW measure | 0.009 | 0.014 | 0.022 | 0.017 | 0.027 | 0.026 | 0.038 | 0.033 | 0.104 | 0.027 | 0.059 | 0.233 | 0.108 | 0.044 |
| FFTW / sigcpp | 1.50× | 2.00× | 2.20× | 2.43× | 2.25× | 2.60× | 1.31× | 2.75× | 2.17× | 1.12× | 1.26× | 3.19× | 0.95× | 0.90× |

From 2 to 64 points sigcpp now runs at 0.89–3.2× FFTW's speed, below 1× only at 23, 39, 48, 54, 56, 63 and 64. In double precision lengths 2 to 24 (but 19 and 23) run on SSE2 or NEON registers, one complex each. Built with `-march=native`, sigcpp is level with or ahead of FFTW at every one of those lengths (1.0–2.65×, 17 points the most); with the compiler's default x86-64 flags FFTW is up to 1.4× ahead from 10 points (13: 0.72×), and sigcpp ahead at 9, 17, 18 and 21.

**Prime factors from 17 to 97.** Until 0.2 any such length went to Bluestein, a convolution at least twice as long: 4352 = 17 · 256 cost 9× a 4096-point transform, and FFTW was 1.5× faster. Now each such prime is one stage of a runtime-radix butterfly inside the decimation-in-time or Stockham path. µs per transform:

| N | 68 | 272 | 1088 | 1530 | 2432 | 3904 | 4352 | 6208 | 17408 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| factors | 4·17 | 16·17 | 64·17 | 90·17 | 128·19 | 64·61 | 256·17 | 64·97 | 1024·17 |
| sigcpp before | 0.461 | 1.94 | 7.24 | 11.1 | 21.7 | 37.4 | 49.1 | 63.4 | 237 |
| sigcpp now | 0.111 | 0.451 | 2.06 | 3.94 | 5.49 | 15.0 | 9.18 | 28.4 | 44.2 |
| FFTW measure | 0.502 | 1.89 | 8.57 | 12.8 | 18.8 | 68.8 | 32.5 | 77.5 | 154 |
| FFTW / sigcpp | 4.52× | 4.19× | 4.16× | 3.25× | 3.42× | 4.58× | 3.54× | 2.73× | 3.49× |

Lengths below four times the prime and above the short kernels (23 to 97, 51, 57, and in double 46 to 94) are a direct DFT, below; primes above 97 stay on Bluestein (see `MAX_PRIME_RADIX` in `sig/fft/fft_dit.hpp`).

**Two passes of codelets, and direct DFTs.** From 64 to 768 points, a length that splits as $N_1 N_2$ with both from 4 to 19 or 23 (or one of seventeen fixed splits, up to 64 points a pass) runs as two passes of codelets, FFTW's own structure there; primes and other lengths to 100 with a factor above 13 run as one matrix-vector product. Double precision runs every path on the vector kernels, as float does. µs per transform, measured on one quiet core, best of three runs:

| N | 23 | 37 | 61 | 97 | 64 | 77 | 128 | 240 | 384 | 512 | 768 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| path | direct | direct | direct | direct | 8 × 8 | 7 × 11 | 8 × 16 | 15 × 16 | 12 × 32 | 8 × 64 | 12 × 64 | DIT |
| float, sigcpp | 0.049 | 0.091 | 0.161 | 0.316 | 0.025 | 0.059 | 0.056 | 0.137 | 0.206 | 0.261 | 0.447 | 0.631 |
| float, FFTW | 0.082 | 0.186 | 0.692 | 0.584 | 0.030 | 0.134 | 0.061 | 0.122 | 0.195 | 0.266 | 0.427 | 0.589 |
| float, FFTW / sigcpp | 1.67× | 2.04× | 4.30× | 1.85× | 1.20× | 2.27× | 1.09× | 0.89× | 0.95× | 1.02× | 0.96× | 0.93× |
| double, sigcpp before | 0.266 | 0.410 | 0.612 | 1.05 | 0.060 | 0.147 | 0.145 | 0.352 | 0.543 | 0.580 | 1.19 | 1.53 |
| double, sigcpp | 0.056 | 0.130 | 0.227 | 0.494 | 0.044 | 0.102 | 0.094 | 0.253 | 0.360 | 0.481 | 0.829 | 1.38 |
| double, FFTW | 0.109 | 0.262 | 0.673 | 0.779 | 0.047 | 0.133 | 0.101 | 0.223 | 0.358 | 0.480 | 0.812 | 1.18 |
| double, FFTW / sigcpp | 1.95× | 2.02× | 2.96× | 1.58× | 1.07× | 1.30× | 1.07× | 0.88× | 0.99× | 1.00× | 0.98× | 0.86× |

("Double, before" is this release before these paths, with double already on the vector kernels; before that, double ran in scalar code at 0.1–0.3× FFTW from 64 points.) Over 675 lengths from 2 to 1048576, float is level with or ahead of FFTW at 657 and more than 3% behind at 15: 72, 160, 240, 384, 640, 768 and 1024 (0.89–0.96×), and non-power-of-two lengths from 92160 up (0.72–0.94×). Double is level or ahead at 489 and more than 3% behind at 113, most of them at 0.85–0.96× between 100 and 20000 points, and 0.68–0.9× above 65536. FFTW's codelets for those lengths are 32 and 64 points wide, scheduled by its generator; ours have about the same operation count (536 against 528 for 64 points) but more passes or more spills.

**Buffers off a 64-byte boundary.** A sub-span of a larger capture, or a `std::vector`, is often only 8- or 16-byte aligned. With input and output 8 bytes off a boundary (FFTW planned with `FFTW_UNALIGNED` on the same offset arrays):

| N | 256 | 1024 | 4096 | 65536 | 1200 | 1408 | 3584 | 6144 | 1009 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sigcpp aligned, µs | 0.237 | 1.11 | 5.33 | 158 | 1.59 | 1.90 | 4.73 | 11.1 | 6.40 |
| sigcpp +8 B, µs | 0.264 | 1.23 | 6.46 | 194 | 1.75 | 2.08 | 5.76 | 12.7 | 6.49 |
| cost of misalignment | 11% | 11% | 21% | 23% | 10% | 10% | 22% | 15% | 1% |
| FFTW measure +8 B, µs | 1.32 | 4.73 | 25.3 | 517 | 7.94 | 11.6 | 25.3 | 40.6 | 20.8 |
| FFTW / sigcpp, both +8 B | 5.0× | 3.8× | 3.9× | 2.7× | 4.5× | 5.6× | 4.4× | 3.2× | 3.2× |

Misalignment costs sigcpp 1–23%. Before 0.2 it cost 15–40%: the decimation-in-time path uses the output as its working buffer for every pass. Plans of 512 points or more now run in aligned scratch and copy out once, so what remains is mostly the copy. FFTW's unaligned plans give up its aligned SIMD codelets: on the same buffers they are 2.7–6.6× slower than sigcpp for powers of two and smooth lengths, and 1.4–1.5× for primes and odd lengths. Bluestein lengths (1009) barely notice, since they work in scratch anyway.

Real-input FFT (`rfft_plan_t` against FFTW r2c `MEASURE`): sigcpp runs at 0.88–0.94× from 256 to 16384 points and 1.17× at 65536. The output agrees to 2e-7.

### Filters and multirate (complex float, µs per 65536 input samples, liquid-dsp as reference)

| block | parameters | sigcpp | liquid | ratio | check |
|---|---|---:|---:|---:|---|
| FIR | 16 taps | 292 | 2062 | 7.1× | same taps, 1e-7 |
| FIR | 33 taps | 507 | 1233 | 2.4× | same taps, 1e-7 |
| FIR | 65 taps | 861 | 1387 | 1.6× | same taps, 1e-7 |
| FIR | 129 taps | 1566 | 2026 | 1.3× | same taps, 2e-7 |
| FFT convolution (overlap-save) | 257 taps | 257 | 4904 | 19× | same taps, 4e-7 |
| FFT convolution (overlap-save) | 1025 taps | 386 | 4908 | 13× | same taps, 4e-7 |
| FIR decimator | ×4, 65 taps | 208 | 472 | 2.3× | same taps, 1e-7 |
| FIR interpolator | ×4, 65 taps | 1484 | 3515 | 2.4× | same taps, 1e-7 |
| rational resampler | 3/2, 16 taps/arm | 339 | 1628 | 4.8× | own designs |
| arbitrary resampler | rate 1.2345 | 532 | 1668 | 3.1× | see below |
| NCO mix down | | 76 | 847 | 11× | error vs exact: sigcpp 3e-7, liquid 3e-3 |
| IIR Butterworth | order 6 | 337 | 3356 | 10× | each designs its own, 6e-7 |
| DC blocker | pole 0.995 | 223 | 1550 | 7.0× | |

The arbitrary resampler is 2.5–6.8× faster than liquid's `resamp` across ratios 1/3 to 2. Its fixed-ratio classes are faster still (`halfband_interpolator_t` at ratio 2: 324 µs against liquid's 3349).

### Gain, channelization, equalization, spectral estimation (µs per 65536 samples)

| block | parameters | sigcpp | liquid | ratio | note |
|---|---|---:|---:|---:|---|
| AGC | gain updated every sample | 557 | 1881 | 3.4× | see below |
| AGC | `set_gain_interval(64)` | 112 | 3327 | 30× | settles at RMS 1.00 |
| PFB channelizer | 16 channels, 12 taps/ch | 575 | 1590 | 2.8× | own prototypes |
| PFB channelizer | 64 channels, 12 taps/ch | 463 | 1805 | 3.9× | own prototypes |
| CMA equalizer | 11 taps | 1512 | 5133 | 3.4× | own update rules |
| Welch PSD | 1024, 50% overlap, Hann | 234 | 3303 | 14× | spectra agree to 0.09 dB |

The two AGC loops regulate different things. sigcpp's per-sample loop works in the log domain, so it holds the geometric mean of |y| at the target. On complex Gaussian noise that puts the RMS at e^(γ/2) ≈ 1.33. liquid regulates power. On a constant-envelope signal both settle at the same level. The block-gain mode regulates mean power.

### Modems (µs per 65536 symbols)

| | sigcpp | liquid | ratio |
|---|---:|---:|---:|
| QPSK modulate / hard / soft (8-bit) | 27 / 5 / 23 | 476 / 988 / 1102 | 18× / 207× / 47× |
| 16-QAM modulate / hard / soft | 32 / 53 / 94 | 91 / 1678 / 4384 | 2.8× / 32× / 47× |
| 64-QAM modulate / hard / soft | 41 / 52 / 238 | 90 / 2118 / 5381 | 2.2× / 41× / 23× |
| GMSK (h = 0.5, BT 0.3, 4 sps) modulate / demodulate | 408 / 287 | 810 / 847 | 2.0× / 3.0× |
| Analog FM (k<sub>f</sub> 0.3) modulate / demodulate, per sample | 200 / 69 | 266 / 988 | 1.3× / 14× |

The two FM implementations make different accuracy trade-offs:
- **liquid's `freqmod`** looks up a 1024-entry table. Demodulated exactly, its output is off by 3.2e-3 of full scale.
- **sigcpp's modulator** computes sin and cos from its integer phase, and its output is off by 1.0e-7.
- **The demodulators** agree to 1.0e-6 on the same signal. liquid calls `cargf` per sample; sigcpp runs a vectorized polynomial atan2.

sigcpp works on unpacked bits and liquid on symbol indices; each is timed on its native format. Both round-trip their own data with zero errors. The QPSK, QAM and GMSK rows come from a later run than the rest of this page, with the clock running faster: times on both sides are about 0.6× the earlier run's. Compare within those rows. In that run the modulators are the ones described in [section 4](#4-cortex-a53-arduino-uno-q): QAM modulation 1.9-2.0× faster than before, QPSK 1.2×, and GMSK, now block FIR plus the FM modulator kernel, 2.0× liquid where it was 0.94×.

### Integrity and coding

| block | sigcpp | reference | ratio |
|---|---:|---:|---:|
| CRC-32, 64 × 1500 bytes | 8.5 µs (11 GB/s) | liquid 1293 µs | 152× |
| Viterbi, K = 7, rate 1/2, 2048 bits | 73 µs (28 Mb/s) | turbofec 38 µs | **0.52×** |
| LTE turbo decode, K = 6144, 6 iterations | 16.4–19.0 Mb/s (int16 batch) | turbofec 7.2–7.4 Mb/s | 2.2–2.6× |

- **Viterbi:** both encoders produce bit-identical output, and both decoders make the same six bit errors at 4 dB, so this is a straight speed gap.
- **Turbo encoder:** it matches turbofec bit for bit on all 188 LTE block sizes.
- **Turbo decoder:** it is also far stronger at low SNR. At K = 6144 and 0.5 dB its BLER is 0.25 against turbofec's 0.98. The float batch decoder, not in this table, keeps the float decoder's coding gain exactly at about three quarters of the int16 batch decoder's speed. This row comes from a later run than the rest of the table, with turbofec 0.9× as fast as before, so the clock was slower: compare within the row. The five sigcpp decoders trade speed, latency and coding gain differently; [Choosing a turbo decoder](fec_and_framing.md#choosing-a-turbo-decoder) has their error rates side by side.

## 2. Chains: `sig::pipe` vs block by block vs liquid

The same three chains, run five ways on one megasample:

- **sig pipe:** the blocks composed with `operator|`, with the tile size the chain picks (2048 samples for all three chains).
- **sig buffered:** the same pipe made `.buffered<In>()`, so it keeps its tiles between calls ([Buffered pipes](pipelines_and_io.md#buffered-pipes-buffered)). Its run ends with `flush()`, so it does the work the others do on what its tiles still hold.
- **sig blocks:** the same block objects, called one after another over each chunk, with chunk-sized buffers in between.
- **liquid blocks:** liquid's equivalent objects, called the same way.
- **liquid fused:** liquid's streaming idiom. Each sample goes through every object before the next sample starts.

Every variant receives the input one chunk at a time, and the chunk size is the table's row. The three sigcpp variants run the identical objects, and their outputs agree to 4e-7 (the transmitter's 3.1e-5 is the ci16 quantization step). This run's absolute times are higher than earlier sections' on the same machine; compare within a table.

**Receiver.** ci16 → cf32 → mix down → FIR decimate ×4 (65 taps) → AGC (gain updated every 64 samples) → arbitrary resample ×0.7183. Times are in ms per 1M samples in:

| chunk | sig pipe | sig buffered | sig blocks | liquid blocks | liquid fused | buffered vs blocks |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 23.6 | 9.05 | 23.0 | 57.9 | 73.9 | 2.54× |
| 256 | 12.4 | 8.83 | 12.3 | 57.6 | 73.9 | 1.39× |
| 1024 | 9.28 | 8.63 | 9.24 | 57.8 | 73.9 | 1.07× |
| 4096 | 8.78 | 8.63 | 8.59 | 57.8 | 73.8 | 1.00× |
| 16384 | 8.56 | 8.50 | 8.31 | 57.7 | 73.9 | 0.98× |
| 65536 | 8.70 | 8.62 | 8.45 | 60.1 | 75.3 | 0.98× |
| all at once | 8.77 | 8.60 | 8.98 | 60.1 | 73.8 | 1.04× |

With the AGC updating its gain every sample, the same rate as liquid's:

| chunk | sig pipe | sig buffered | sig blocks | liquid blocks | liquid fused | buffered vs blocks |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 37.0 | 23.1 | 36.7 | 57.9 | 73.8 | 1.58× |
| 256 | 26.4 | 23.0 | 27.4 | 57.6 | 73.9 | 1.19× |
| 1024 | 23.6 | 22.9 | 23.9 | 58.1 | 73.8 | 1.05× |
| 4096 | 22.9 | 22.6 | 25.1 | 57.8 | 73.9 | 1.11× |
| 16384 | 22.8 | 22.8 | 22.9 | 57.8 | 73.8 | 1.01× |
| 65536 | 22.8 | 22.7 | 22.9 | 58.8 | 73.9 | 1.01× |
| all at once | 22.8 | 22.6 | 23.6 | 60.0 | 73.8 | 1.04× |

**Transmitter.** QPSK symbols → RRC interpolate ×4 (33 taps) → mix up → scale → ci16. Times are in ms per 1M samples out:

| chunk (output samples) | sig pipe | sig buffered | sig blocks | liquid blocks | liquid fused | buffered vs blocks |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 17.0 | 6.98 | 16.1 | 35.1 | 37.5 | 2.31× |
| 256 | 9.15 | 6.79 | 8.91 | 35.2 | 37.6 | 1.31× |
| 1024 | 6.95 | 6.74 | 6.89 | 35.0 | 37.6 | 1.02× |
| 4096 | 6.59 | 6.73 | 6.40 | 34.9 | 37.7 | 0.95× |
| 16384 | 6.58 | 6.58 | 6.35 | 34.9 | 37.7 | 0.97× |
| 65536 | 6.58 | 6.57 | 6.33 | 34.9 | 37.4 | 0.96× |
| all at once | 6.57 | 6.58 | 7.07 | 35.2 | 37.8 | 1.07× |

**FM broadcast receiver.** ci16 at 1 MS/s → mix down 200 kHz → FIR decimate ×4 (65 taps) → FM demodulate (75 kHz deviation) → 75 µs de-emphasis → arbitrary resample to 48 kHz. The last two stages run on real float audio, through the real-float resampler kernel. Times are in ms per 1M samples in:

| chunk | sig pipe | sig buffered | sig blocks | liquid blocks | liquid fused | buffered vs blocks |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 17.2 | 8.53 | 16.5 | 46.4 | 60.8 | 1.94× |
| 256 | 10.5 | 8.37 | 10.3 | 46.2 | 60.8 | 1.23× |
| 1024 | 8.40 | 8.38 | 8.66 | 46.4 | 60.8 | 1.03× |
| 4096 | 8.27 | 8.16 | 8.07 | 46.3 | 60.8 | 0.99× |
| 16384 | 8.24 | 8.15 | 7.95 | 46.4 | 60.8 | 0.98× |
| 65536 | 8.06 | 8.11 | 7.55 | 47.7 | 60.8 | 0.93× |
| all at once | 8.30 | 8.93 | 8.65 | 48.5 | 60.8 | 0.97× |

What this shows:
- **sigcpp is 2–8× faster than liquid for a whole chain,** in either of liquid's styles. The gain comes from the blocks themselves.
- **A plain pipe runs level with calling the blocks yourself,** a few percent either way at every chunk size. It finishes each call within the call, so below its 2048-sample tile every stage runs on each chunk as delivered, exactly as block by block does.
- **A buffered pipe is flat.** Its stages run on full tiles whatever the chunk, so 64 samples a call costs what a megasample does: 2.5× faster than block by block on the receiver, 2.3× on the transmitter and 1.9× on the FM receiver at 64, 1.2–1.4× at 256, and level from 1024 up. No arrangement of block-by-block calls can do this, because it has nowhere to keep a partial tile.

Until 0.2 the pipe was 8–20% behind. Two things closed the gap:

- **Tile size.** Every stage pays its per-call setup once per tile, so larger tiles are faster. The tiles live on the stack, one per stage boundary, and the default was a fixed 512 samples. A chain now picks the largest power of two, up to 4096, whose tiles fit in 64 KB (16 KB in freestanding builds). This is the receiver pipe with the whole input in one call:

| tile | 64 | 128 | 256 | 512 (old default) | 1024 | 2048 (now) | 4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ms | 17.0 | 13.6 | 11.0 | 9.79 | 8.94 | 8.58 | 8.50 |

- **Tiles are no longer cleared.** `std::complex`'s default constructor zeroes, so declaring the tiles cleared all of them on every `process()` call. With 512-sample tiles that was hidden; at 2048 it made 256-sample calls 50% slower than block by block. The tiles are now raw storage, and small calls cost the same whatever the tile size.

A stage after a decimator still gets full tiles: the pipe runs a stage only once its input tile is full, so a ×4 decimator does not hand every later stage a quarter tile.

The pipe's other advantages are unaffected by this:
- no intermediate buffers to size or allocate;
- sample positions, delay and rate tracking through the whole chain;
- `step()` evaluation in registers;
- a fixed memory footprint for freestanding builds.

## 3. Bugs this found

The first chain run disagreed with itself: pipe and block-by-block output diverged at every chunk boundary. The cause was `fir_decimator_t` (both forms) and `cic_decimator_t`. Handed an output buffer with room for exactly the outputs an input yields, they stopped reading at the last kept sample. The M − 1 inputs after it, which produce no output, were silently dropped from the stream.

`process()` returns only the produced count, so nothing told the caller. The pipe never triggered the bug because it caps a decimator's input to what fits with room to spare. Any code sizing its buffers as `in.size() / M` did trigger it.

A decimator now stops only at an input that needs an output slot it does not have. The chunking test in `tests/filter_test.cpp` now runs every chunk size a second time with exactly sized output buffers. It fails without the fix.

The FM chain found a second bug. `arbitrary_resampler_t` and `polyphase_resampler_t` run a per-sample prologue until their filter window lies inside the current call's input, then hand over to a SIMD block kernel. That kernel exists only for complex float. For real or double samples, the prologue still stopped at the hand-over point. Each call produced a few outputs, and `consumed` reported the rest of the input as unread.

A caller that loops on `consumed` got the right output slowly. A pipe, or a caller that assumes all input is consumed, lost most of the signal. Types without a block kernel now run per sample to the end of the call. A test in `tests/multirate_test.cpp` resamples whole buffers as float, double and complex double, and holds each to the complex-float result.

The same consistency pass found three more:
- **Rate changers did not say where to resume.** Decimators and interpolators returned only the outputs they wrote. Given too small an `out`, a decimator stopped partway through its input and the caller could not tell which inputs to offer again. Every block that changes the rate now returns `io_count_t { consumed, produced }`, the same struct the resamplers, timing loops and pipes return. A test resumes each one from `consumed` with output buffers as small as one sample and matches a single large call.
- **The block-gain AGC depended on how its input was split.** With `set_gain_interval(64)` it updated its gain at the end of every call, even partway through a block. The pipe used to call it in multiples of 64 and hid this; the new full-tile scheduler exposed it as a 4.5% pipe-vs-blocks mismatch. A gain block now carries across calls, and a test runs five chunkings against one call bit for bit.
- **`agc_t` could not be default-constructed.** Two constructors both accepted no arguments, so `agc_t<...> a;` did not compile. The level is now a required argument of the second.

## 4. Cortex-A53 (Arduino UNO Q)

The ARM boards sigcpp is deployed on run quad Cortex-A53s at 1.2 GHz. The figures here come from an Arduino UNO Q (Qualcomm QRB2210, four Cortex-A53s at up to 2.016 GHz, Debian): the same core, in-order and dual-issue, issuing each 128-bit NEON operation as two 64-bit halves.

**Method.** sigcpp and `sigcpp-bench-ref` are cross-built statically with `cmake/toolchains/aarch64-linux-gnu.cmake` and `-mcpu=cortex-a53`. The references are cross-built for the same core: FFTW 3.3.10 with NEON, liquid-dsp 1.7.0, and turbofec through sse2neon, since it has no ARM kernels of its own. The run is pinned to core 2 with the desktop, Arduino, docker, ModemManager and Bluetooth services stopped and the performance governor holding 2016 MHz; nothing throttled (40–44 °C). Times are at 2.016 GHz, so at 1.2 GHz expect both sides to take about 1.7× as long, a little less where memory is the limit. The ratios are reference time / sigcpp time, as above.

### FFT (complex float, forward, µs per transform)

On this core FFTW's `FFTW_MEASURE` plans ran slower than its `FFTW_ESTIMATE` ones at most lengths (16384: 1055 against 669 µs), so the estimate plans are the bar here.

| N | class | sigcpp | FFTW estimate | ratio |
|---|---|---:|---:|---:|
| 64 | pow2 | 0.456 | 0.549 | 1.20× |
| 256 | pow2 | 2.27 | 2.45 | 1.08× |
| 512 | pow2 | 5.69 | 5.89 | 1.03× |
| 1024 | pow2 | 16.5 | 16.1 | 0.98× |
| 4096 | pow2 | 91.4 | 117 | 1.28× |
| 16384 | pow2 | 582 | 666 | 1.14× |
| 65536 | pow2 | 6691 | 7760 | 1.16× |
| 240 | 5-smooth | 2.43 | 2.40 | 0.99× |
| 1200 | 5-smooth | 23.6 | 26.0 | 1.10× |
| 6144 | 5-smooth | 165 | 231 | 1.40× |
| 1183 | 7-13-smooth | 24.8 | 35.2 | 1.42× |
| 1408 | 7-13-smooth | 26.5 | 33.7 | 1.27× |
| 2016 | 7-13-smooth | 40.0 | 39.1 | 0.98× |
| 1009 | prime | 91.7 | 142 | 1.55× |
| 4093 | prime | 605 | 639 | 1.06× |

The power-of-two tables store each twiddle once on AArch64, half the x86 layout. With the full table, 16384 and 65536 points were behind FFTW (0.88× and 0.93×): perf counted 1718 L2 refills per 16384-point transform, against 599 now and FFTW's 242. FFTW's time at 65536 varies by about 15% from run to run (7283–8431 µs), so that ratio ranges from 1.10× to 1.26×. 512 points runs as two passes of 16 and 32 points, and 240 as 12 and 20: the 8 × 64 and 15 × 16 splits they had (tuned on AVX2) took 6.87 and 2.72 µs here, and the 64-point codelet spills on this core. 1183 and 2016 were the lengths behind FFTW (0.87× and 0.83×). 1183 = 7 · 13 · 13 had its radix-13 butterflies left as loops by GCC, computing each constant's index (k u mod 13) and loading the constant at run time in one chain through all the outputs; written as compile-time folds, 1183 went from 39.9 to 24.8 µs. 2016 = 4 · 9 · 7 · 8 now runs its two factors of 3 as one radix-9 stage, and the radix-3 and radix-5 stages take two vectors of columns a pass: 47.3 to 40.0 µs, level with FFTW, whose time at 2016 varies from run to run (39.1 and 53.4 µs in this run's two rows).

### Blocks (µs per 65536 samples or symbols, liquid-dsp as reference)

| block | sigcpp | liquid | ratio | before the NEON kernels |
|---|---:|---:|---:|---:|
| FIR, 16 taps | 1120 | 5822 | 5.20× | 1.88× |
| FIR, 65 taps | 4257 | 10768 | 2.53× | 1.05× |
| FIR, 129 taps | 8317 | 17215 | 2.07× | **0.92×** |
| FIR decimator ×4, 65 taps | 1361 | 3814 | 2.80× | 1.48× |
| FIR interpolator ×4, 65 taps | 7269 | 26800 | 3.69× | 1.77× |
| rational resampler 3/2 | 4104 | 11488 | 2.80× | 1.53× |
| PFB channelizer, 16 / 64 ch | 3625 / 3512 | 7613 / 9966 | 2.10× / 2.84× | 1.59× / 2.13× |
| IIR, 6th-order Butterworth | 1231 | 5758 | 4.68× | 3.45× |
| DC blocker | 566 | 4514 | 7.98× | |
| NCO mix down | 854 | 3773 | 4.42× | |
| AGC, gain every sample | 2737 | 12123 | 4.43× | |
| AGC, block gain | 687 | 12123 | 17.6× | |
| CMA equalizer, 11 taps | 10510 | 47033 | 4.47× | 2.61× |
| Welch PSD, 1024 | 3245 | 14234 | 4.39× | |
| real FFT, 1024 / 65536 | 9.0 / 3369 | 17.6 / 3735 | 1.96× / 1.11× | |
| 16-QAM / 64-QAM hard demod | 535 / 648 | 4185 / 5004 | 7.82× / 7.72× | 2.33× / 2.60× |
| QPSK / 16-QAM / 64-QAM soft demod (8-bit) | 374 / 1215 / 2345 | 2855 / 25342 / 32510 | 7.6× / 20.9× / 13.9× | |
| FM modulator | 604 | 785 | 1.30× | **0.69×** |
| QPSK / 16-QAM / 64-QAM modulate | 279 / 217 / 334 | 1178 / 848 / 849 | 4.22× / 3.92× / 2.54× | 2.40× / 3.88× / 1.18× |
| GMSK modulate, 4 sps, BT 0.3 | 1576 | 8525 | 5.41× | 1.24× |
| FM demodulator | 1211 | 6566 | 5.42× | |
| GMSK demodulate, 4 sps | 3053 | 8789 | 2.88× | |
| CRC-32, 64 × 1500 bytes | 21.2 (4.5 GB/s) | 2053 | 97× | 4.8× |

### Coding (Mb/s, 6 iterations, 0.5 dB, against turbofec through sse2neon)

| decoder | K = 1408 | K = 6144 | BLER at K = 6144 |
|---|---:|---:|---:|
| sigcpp int16, 16 windows | 3.66 (was 2.16) | 3.41 (was 2.06) | 0.32 |
| sigcpp int16, 16 frames | 2.70 (was 1.32) | 2.00 (was 1.04) | 0.25 |
| sigcpp float, 1 frame | 1.29 (was 0.96) | 1.22 (was 0.91) | 0.25 |
| sigcpp float, exact log-map | 0.76 (was 0.04) | 0.70 (was 0.04) | 0.017 |
| turbofec int8, 1 frame | 1.54 | 1.55 | 0.98 |

Every sigcpp decoder gives the same bit and block error rates as before its NEON kernel. Viterbi (K = 7, rate 1/2, 2048 bits) runs at 99 µs against turbofec's 200 µs, 2.02×, with the same six bit errors at 4 dB; it was 205 µs (0.97×) before its 64-state NEON kernel.

**The modulators.** QPSK and QAM modulation looked each symbol up through a chain of byte loads, shifts and ors, then a table load waiting on it and a store waiting on that: 15 cycles a QPSK symbol and 22 a 64-QAM one, which an in-order core cannot overlap. A symbol's bits now come from one load and one multiply, four symbols a pass. GMSK modulation ran a FIR step, a phase wrap and a sine/cosine per sample, 200 cycles each; it now runs the Gaussian pulse through the block FIR and the phase through the FM modulator's NEON kernel. The real-valued block FIR under it was the generic one-output-at-a-time loop: now sixteen outputs a pass, 4.7× faster at 17 taps, 3.4× at 33, 2.7× at 65.

**The per-sample AGC, the QAM soft demapper and the element-wise kernels** (2026-12-15; version-against-version numbers with spreads in [performance_evidence.md](performance_evidence.md)):
- **AGC, gain every sample.** Each sample's gain update waited on the previous sample's multiply, log2 and exp2, about 190 cycles a sample on this in-order core. The loop now measures the output level as the input's log2 power plus the log2 gain it holds, so the serial part is a few adds and compares, and the levels and gains are computed four samples at a time around it: 5933 to 2737 µs per 65536 samples (2.2×). The output moves by float rounding only (2.9e-7 of its RMS).
- **QAM soft demod.** 64-QAM and up now run four rails at a time on distances rather than negated metrics, with the same LLRs bit for bit: 64-QAM 3618 to 2345 µs (1.54×). 16-QAM was already vectorized by GCC: at 16384 symbols it gained 5%, and at 65536 an interleaved run of both versions measures no difference. The 1156 and 1215 µs in the two nightly runs are run-to-run variation.
- **Element-wise kernels.** Complex multiply, conjugate multiply, |x|², scale and window do two vectors a pass, and the complex dot products keep two accumulator pairs: 1.16× to 1.58× at 1024 points.

**The resamplers and the CMA equalizer.**
- **Resamplers.** NEON ran the generic block kernel, which compiled to one output at a time with separate multiplies and adds. A NEON kernel now computes two outputs at once with fused multiply-adds, and the rational resampler's scheduler compares where it used to divide (an integer divide per output, tens of cycles here). Rational 3/2 went from 6771 to 4105 µs, and the arbitrary resampler is 1.3x faster at every ratio (1.2345: 7225 to 5560 µs). What limits it now is a property of this core: a 128-bit load does not issue alongside NEON arithmetic, so the inner loop costs its loads plus its FMAs rather than the larger of the two (measured in a steady-state loop: 17.5 cycles for the 8 loads, 11.3 for the 4 FMAs, 33.6 together). Alignment makes no difference: windows all 16-byte aligned, all 8 bytes off, or mixed as a real run gives them all take 32 ns an output at 16 taps. Two-register `ld1` loads shorten a long loop by 15%, but for 16 taps the loop runs four times an output pair, and the saving is lost in the per-output setup and reduction.
- **CMA equalizer.** Its tap update multiplied `std::complex` values, and without `-ffast-math` each product carries a NaN check and a library call for that case, which cost more than the update and kept it from vectorizing. Written out in real arithmetic, with the output and window energy summed in one inline pass instead of a dispatched call per sample, it runs 1.72x faster (18090 to 10510 µs).

**The IIR cascade, the QAM slicer and the frame correlator.** These are header code, faster on x86 too, and none needed a NEON kernel:
- **IIR.** `biquad_sos_t` ran its sections one after another on each sample, with the state stored and reloaded every sample and the section count known only at run time: about 100 cycles a complex sample for three sections. With the count fixed at compile time, the state in registers, a complex sample's I and Q as the two lanes of one vector, and the sections skewed so section i filters sample t - i, it is 2.5x faster (21.5 to 54 MS/s in `sigcpp-bench`). The output is bit for bit `step()`'s.
- **QAM hard demod.** Each rail went through two compare-and-branch steps, a third of the samples stalled on the compares, then the bits were unpacked one at a time. Now four rails at a time get their grid position with no branches, and each position's bits come from a table as one 8-byte store: 3.0-3.4x (16-QAM 1797 to 535 µs).
- **Frame correlator.** `find_best` made two passes over the 63-sample window for every sample, the correlation and the window energy. Long blocks are now correlated by overlap-save FFT, and the energy is a running sum: 2.7 to 15.5 MS/s (`ZC63-Corr`), with the same detections as stepping sample by sample.

**Exact log-map turbo decoding** ran in scalar code here, 30× slower than the max-log decoder. It now runs the recursion on probabilities rather than their logarithms (the normalized MAP form, where max* is an addition), with the same BER and BLER at every point: 0.70 Mb/s at K = 6144, 58% of max-log's speed. turbofec has no exact mode to compare with. The float batch decoder (`decode_batch`, not in this table) had spilled every state metric to the stack here and ran at a third of `decode`'s speed. It now runs as groups of 4 frames whose metrics fit the registers. At 0.5 dB, 16 frames: max-log 1.3 Mb/s at K = 1408, level with `decode`, and 0.75 Mb/s at K = 6144 (was 0.45), where 16 frames' data outgrows the L2. Exact runs at 0.92 and 0.59 Mb/s (was 0.038 before the normalized MAP form).
