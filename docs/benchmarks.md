# Benchmarks against reference libraries

How sigcpp compares with FFTW, pocketfft, liquid-dsp and turbofec, block by block. Then whole chains, built as `sig::pipe` chains, as sigcpp blocks called one at a time, and as the same chains in liquid-dsp.

Everything here is produced by `sigcpp-bench-ref` (`tools/bench_ref*.cpp`), which checks that the two implementations agree before it reports a time:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DSIGCPP_BENCH_REFERENCE=ON
cmake --build build --target sigcpp-bench-ref
taskset -c 2 ./build/sigcpp-bench-ref                 # everything
taskset -c 2 ./build/sigcpp-bench-ref blocks chains   # or any of: fft resampler blocks chains turbo
```

**Machine and method.** Intel Core Ultra 7 155H, one P-core pinned, AVX2 (no AVX-512), GCC 15 at `-O3`. The references are FFTW 3.3.10 (AVX2 build), pocketfft (header only, built with `-march=native`), liquid-dsp 1.7.0 and turbofec. Each figure is the best of five timed rounds after warm-up, with the clock spun up first. Ratios are **reference time / sigcpp time**, so above 1.0× means sigcpp is faster. The numbers move by a few percent from run to run.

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
| 1183 | odd, 13-smooth | 8.70 | 5.89 | **0.68×** | 0.68× | 1.2× |
| 1009 | prime | 6.50 | 21.1 | 3.25× | 3.31× | 2.2× |
| 2039 | prime | 13.4 | 20.1 | 1.50× | 2.45× | 7.2× |
| 4093 | prime | 36.8 | 50.4 | 1.37× | 2.42× | 5.6× |

The "FFTW estimate" and "pocketfft" columns are ratios against sigcpp. In short:
- Against FFTW's `MEASURE` plans, sigcpp is 7–17% behind on small powers of two.
- It is level from 4096 up, and ahead on most lengths with factors of 7, 11 and 13.
- It is 1.4–3.3× faster on primes.
- It is behind on odd composite lengths (1183), which still go through the Stockham path.
- Against FFTW's `ESTIMATE` plans, which need no planning time, it is ahead everywhere except odd lengths.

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
| rational resampler | 3/2, 16 taps/arm | 1275 | 2553 | 2.0× | own designs |
| arbitrary resampler | rate 1.2345 | 1153 | 2929 | 2.5× | see below |
| NCO mix down | | 76 | 847 | 11× | error vs exact: sigcpp 3e-7, liquid 3e-3 |
| IIR Butterworth | order 6 | 577 | 6173 | 11× | each designs its own, 6e-7 |
| DC blocker | pole 0.995 | 223 | 1550 | 7.0× | |

The arbitrary resampler is 1.8–5.8× faster than liquid's `resamp` across ratios 1/3 to 2. Its fixed-ratio classes are faster still (`halfband_interpolator_t` at ratio 2: 324 µs against liquid's 3349).

### Gain, channelization, equalization, spectral estimation (µs per 65536 samples)

| block | parameters | sigcpp | liquid | ratio | note |
|---|---|---:|---:|---:|---|
| AGC | gain updated every sample | 3090 | 3327 | 1.08× | see below |
| AGC | `set_gain_interval(64)` | 112 | 3327 | 30× | settles at RMS 1.00 |
| PFB channelizer | 16 channels, 12 taps/ch | 575 | 1590 | 2.8× | own prototypes |
| PFB channelizer | 64 channels, 12 taps/ch | 463 | 1805 | 3.9× | own prototypes |
| CMA equalizer | 11 taps | 4160 | 9385 | 2.3× | own update rules |
| Welch PSD | 1024, 50% overlap, Hann | 234 | 3303 | 14× | spectra agree to 0.09 dB |

The two AGC loops regulate different things. sigcpp's per-sample loop works in the log domain, so it holds the geometric mean of |y| at the target. On complex Gaussian noise that puts the RMS at e^(γ/2) ≈ 1.33. liquid regulates power. On a constant-envelope signal both settle at the same level. The block-gain mode regulates mean power.

### Modems (µs per 65536 symbols)

| | sigcpp | liquid | ratio |
|---|---:|---:|---:|
| QPSK modulate / hard / soft (8-bit) | 57 / 9 / 962 | 919 / 1685 / 1897 | 16× / 192× / 2.0× |
| 16-QAM modulate / hard / soft | 99 / 592 / 2273 | 150 / 3038 / 7766 | 1.5× / 5.1× / 3.4× |
| 64-QAM modulate / hard / soft | 141 / 312 / 4340 | 150 / 3838 / 10000 | 1.07× / 12× / 2.3× |
| GMSK (h = 0.5, BT 0.3, 4 sps) modulate / demodulate | 1556 / 438 | 1468 / 1237 | **0.94×** / 2.8× |
| Analog FM (k<sub>f</sub> 0.3) modulate / demodulate, per sample | 199 / 69 | 266 / 985 | 1.3× / 14× |

The two FM implementations make different accuracy trade-offs:
- **liquid's `freqmod`** looks up a 1024-entry table. Demodulated exactly, its output is off by 3.2e-3 of full scale.
- **sigcpp's modulator** computes sin and cos from its integer phase, and its output is off by 1.0e-7.
- **The demodulators** agree to 1.0e-6 on the same signal. liquid calls `cargf` per sample; sigcpp runs a vectorized polynomial atan2.

sigcpp works on unpacked bits and liquid on symbol indices; each is timed on its native format. Both round-trip their own data with zero errors. The 16-QAM hard demapper measures 290 µs when compiled on its own; the 590 µs here comes from how it inlines into this benchmark.

### Integrity and coding

| block | sigcpp | reference | ratio |
|---|---:|---:|---:|
| CRC-32, 64 × 1500 bytes | 8.5 µs (11 GB/s) | liquid 1293 µs | 152× |
| Viterbi, K = 7, rate 1/2, 2048 bits | 73 µs (28 Mb/s) | turbofec 38 µs | **0.52×** |
| LTE turbo decode, K = 6144, 6 iterations | 10.3–11.5 Mb/s (int16) | turbofec 8.2 Mb/s | 1.3–1.4× |

- **Viterbi:** both encoders produce bit-identical output, and both decoders make the same six bit errors at 4 dB, so this is a straight speed gap.
- **Turbo encoder:** it matches turbofec bit for bit on all 188 LTE block sizes.
- **Turbo decoder:** it is also far stronger at low SNR. At 0.5 dB its BLER is 0.24 against turbofec's 0.98.

## 2. Chains: `sig::pipe` vs block by block vs liquid

The same three chains, run four ways on one megasample:

- **sig pipe:** the blocks composed with `operator|`, using the chain's 512-sample L1 tile.
- **sig blocks:** the same block objects, called one after another over each chunk, with chunk-sized buffers in between.
- **liquid blocks:** liquid's equivalent objects, called the same way.
- **liquid fused:** liquid's streaming idiom. Each sample goes through every object before the next sample starts.

Every variant receives the input one chunk at a time, and the chunk size is the table's row. The two sigcpp variants run the identical objects, and their outputs agree to 2.5e-7.

**Receiver.** ci16 → cf32 → mix down → FIR decimate ×4 (65 taps) → AGC (gain updated every 64 samples) → arbitrary resample ×0.7183. Times are in ms per 1M samples in:

| chunk | sig pipe | sig blocks | liquid blocks | liquid fused | sig blocks vs pipe | liquid vs pipe |
|---|---:|---:|---:|---:|---:|---:|
| 256 | 12.5 | 11.9 | 44.0 | 50.2 | 1.05× faster | 3.5× / 4.0× slower |
| 1024 | 10.1 | 9.0 | 45.8 | 54.6 | 1.12× faster | 4.6× / 5.4× slower |
| 4096 | 9.95 | 8.09 | 43.9 | 49.8 | 1.23× faster | 4.4× / 5.0× slower |
| 65536 | 9.92 | 8.04 | 44.2 | 49.9 | 1.23× faster | 4.5× / 5.0× slower |
| all at once | 9.94 | 8.75 | 44.8 | 54.4 | 1.14× faster | 4.5× / 5.5× slower |

With the AGC updating its gain every sample, the same rate as liquid's, sigcpp takes 21.5–25.8 ms and is 1.7–2.3× faster than liquid.

**Transmitter.** QPSK symbols → RRC interpolate ×4 (33 taps) → mix up → scale → ci16. Times are in ms per 1M samples out:

| chunk (output samples) | sig pipe | sig blocks | liquid blocks | liquid fused |
|---|---:|---:|---:|---:|
| 256 | 9.31 | 8.93 | 29.6 | 29.4 |
| 4096 | 7.58 | 6.41 | 29.7 | 29.4 |
| 65536 | 7.55 | 6.33 | 30.5 | 29.6 |

**FM broadcast receiver.** ci16 at 1 MS/s → mix down 200 kHz → FIR decimate ×4 (65 taps) → FM demodulate (75 kHz deviation) → 75 µs de-emphasis → arbitrary resample to 48 kHz. The last two stages run on real float audio. Times are in ms per 1M samples in:

| chunk | sig pipe | sig blocks | liquid blocks | liquid fused |
|---|---:|---:|---:|---:|
| 256 | 10.6 | 10.8 | 32.5 | 35.9 |
| 1024 | 9.20 | 9.19 | 32.5 | 35.7 |
| 4096 | 9.10 | 8.79 | 32.4 | 35.7 |
| 65536 | 9.07 | 8.80 | 32.9 | 35.6 |
| all at once | 9.07 | 9.87 | 33.2 | 35.7 |

Here the pipe is within 3% of block by block, because after the decimator the stages are cheap per sample. The pipe and block-by-block outputs agree to 2.4e-7.

What this shows:
- **sigcpp is 3–5× faster than liquid for a whole chain,** in either of liquid's styles. The gain comes from the blocks themselves.
- **Fusing a chain into a pipe does not currently beat calling the blocks yourself.** At any chunk of 1024 samples or more, block by block is 10–23% faster.

The cache footprint the pipe saves does not matter much on this machine: even 8 MB intermediate buffers ("all at once") cost block by block only about 9%. Call overhead matters more. The pipe sizes its tile by the first stage. After a ×4 decimator, every downstream stage gets 128 samples per call, and the AGC and resampler pay their per-call setup on each one. A larger tile closes the gap. This is the receiver pipe with the whole input in one call:

| tile | 64 | 128 | 256 | 512 (default) | 1024 | 2048 | 4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ms | 23.6 | 16.6 | 12.1 | 9.96 | 9.00 | 8.47 | 8.30 |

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
