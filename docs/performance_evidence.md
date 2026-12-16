# Performance evidence, 2026-12-15

What the optimisation work did to speed and to output, measured version
against version with one benchmark source, on the two deployment targets: an
x86-64 laptop core and the Cortex-A53 of an Arduino UNO Q. Every number below
comes from the raw data in [evidence/2026-12-15](evidence/2026-12-15), and the
harness that produced it is in [tools/evidence](../tools/evidence).

## Summary

Three versions:

| version | what it is |
|---|---|
| `04ef71d` | 2026-12-12, before the Cortex-A53 work began |
| `88c06c6` | 2026-12-15 01:13, the start of the night's work |
| `1a51332` | 2026-12-15, the end of it |

Speedups of `1a51332` over each, as the median of 7 interleaved rounds, with
the range the worst and best rounds give. Only modes whose range excludes 1.00
count as a change; every other mode below measured as no change.

| mode | A53, tonight | A53, since 04ef71d | x86, tonight | x86, since 04ef71d |
|---|---|---|---|---|
| per-sample AGC | 2.25× | 2.25× | 4.14× | 4.13× |
| 64-QAM soft demod (8-bit) | 1.75× | 1.75× | 2.17× | 2.16× |
| 16-QAM soft demod (8-bit) | 1.05× | 1.05× | 1.09× | 1.09× |
| complex resampler 3/2 | no change | 1.65× | 1.28× | 2.13× |
| complex resampler 3/4 | no change | 1.66× | 1.27× | 2.14× |
| arbitrary resampler ×1.5 | no change | 1.33× | 1.26× | 1.26× |
| complex multiply, 1k / 16k | 1.39× / 1.30× | 1.38× / 1.27× | no change | no change |
| conjugate multiply, 1k | 1.41× | 1.40× | no change | no change |
| \|x\|², scale, window, 1k | 1.31×, 1.58×, 1.19× | same | no change | no change |
| complex dot products, 1k | 1.16×–1.24× | same | **0.97× (conj)**, else no change | 0.97× (conj) |
| CMA equalizer, 11 taps | no change | 1.68× | no change | 1.58× |
| IIR, 6th order | no change | 2.06× | no change | 1.08× |
| QAM hard demod | no change | 2.32×–2.48× | no change | 3.02×–3.26× |
| FM modulator | no change | 1.88× | no change | no change |
| ZC-63 frame correlator | no change | 5.77× | no change | 5.78× |
| FFT 4096 / 65536 | no change | 1.07× / 1.44× | no change | no change |
| Costas, Gardner | no change | no change | no change | no change |

- **What did not move:** Costas and Gardner loops, and on x86 the FFTs, the
  FM modulator and the element-wise kernels (no x86 code for them changed).
- **The one slowdown** is x86 `dot_conj_product` at 1024 points, 0.97×
  [0.94–1.00]. Its x86 code did not change. Most likely the AVX2 resampler
  kernel, added to the same object file, moved it in the binary. That is a
  guess about the cause, not a measurement; the slowdown itself is reported
  as measured.
- **On larger blocks the gains shrink.** At 65536 symbols (0.8–0.9 MB of
  input and output, four times the harness's block), 64-QAM soft demodulation
  on the A53 is 1.51× (3550 to 2347 µs), not 1.75×. 16-QAM shows no difference
  there: 1188–1196 µs against 1187–1207, interleaved runs of both versions.
  That fits the data falling out of cache, though the board does not report
  its L2 size.
- **Outputs.** QAM LLRs and hard decisions, FFTs, Costas, Gardner, the FM
  modulator, the element-wise kernels and the correlator give the same bits in
  all three versions. The AGC, the resamplers, CMA, the IIR (A53 only) and the
  NEON dot products changed their arithmetic and differ by float rounding: at
  most 2.4e-6 of the output's RMS (a 1024-term dot product summed in another
  order), the rest at or below 1.05e-6. See [Output](#output).

## Second round: CMA and the large FFT (b5f6c01)

Two more changes the same night, the top two items of
[Where the remaining time goes](#where-the-remaining-time-goes):

| commit | change |
|---|---|
| `818560f` | CMA equalizer for float: the output from weights one update old plus a correction from the input alone, so the weight update is off the chain from one sample to the next; four taps to a vector |
| `b5f6c01` | FFT, float, powers of two from 65536 points, ARM only: four steps (column transforms 16 columns at a time, twiddles, row transforms), two passes through memory instead of six |

Same harness, same method, 7 interleaved rounds of `04ef71d`, `1a51332`
and `b5f6c01` on each machine (raw data in
[evidence/2026-12-15b](evidence/2026-12-15b); `tools/evidence/rounds.sh`
ran `run.sh` a round at a time and logged clock and temperatures). The
A53 held 2016 MHz at 36-41 °C throughout.

| mode | A53, 1a51332 → b5f6c01 | x86, 1a51332 → b5f6c01 |
|---|---|---|
| CMA equalizer, 11 taps | 163.1 → 84.0 ns, **1.94×** [1.93–1.95] | 26.1 → 14.9 ns, **1.76×** [1.70–1.77] |
| FFT 65536 | 102.8 → 66.7 ns/point, **1.54×** [1.45–2.05] in the 7 rounds; see below | no change (x86 keeps the DIT path) |
| every other mode | no change | no change |

Every other mode's range includes 1.00 on both machines, as it should:
nothing else changed. Since `04ef71d` the CMA equalizer is now 3.26× on
the A53 and 2.78× on x86, the 65536-point FFT 1.97× on the A53.

**FFT 65536, launch by launch.** The old version runs at one of two speeds
per process, so its 7-round median depends on how many slow launches the
rounds drew. Fifteen launches of each, interleaved
(`raw-a53-fft64k.txt`), median of each launch's five batches:

| version | ns/point, 15 launches sorted |
|---|---|
| `1a51332` | 102 102 103 103 103 103 104 118 119 120 120 120 120 121 122 |
| `b5f6c01` | 63 64 64 64 65 66 66 66 66 66 66 67 68 69 70 |

Against the old version's fast launches that is 1.55×, against its slow
ones 1.8×. The new path shows no second mode.

**Counters (A53, per item).**

| mode | version | cycles | instructions | IPC | L1D refills | L2 refills | mispredicts |
|---|---|---:|---:|---:|---:|---:|---:|
| cma_11 | `1a51332` | 329.90 | 267.64 | 0.81 | 0.055 | 0.005 | 0.111 |
| cma_11 | `b5f6c01` | 169.16 | 119.80 | 0.71 | 0.080 | 0.000 | 0.387 |
| fft_65536 | `1a51332` | 238.83 | 41.92 | 0.18 | 2.311 | 0.886 | 0.009 |
| fft_65536 | `b5f6c01` | 133.22 | 50.43 | 0.38 | 0.815 | 0.263 | 0.011 |

CMA: instructions per sample from 268 to 120. What remains is mostly the 24
four-lane multiply-adds that 11 complex taps need for the dot product and
the update, which this core issues at about one per two cycles; the
mispredicts went up (0.11 to 0.39 a sample); the clamp's compare-and-branch
is the likely source, not confirmed. FFT: L2 refills from 0.89 to 0.26 a
point, and IPC from 0.18 to 0.38. It still waits on memory: gathering the
strided columns costs about 43 cycles a point, because 256 rows 2 KB apart
defeat the prefetcher, and software prefetching did not help.

**Accuracy.** Both changes alter the output by float rounding
(`cmp-*-tonight.txt`: CMA by up to 5.8e-6 of the output RMS, FFT 65536 by up
to 9.2e-7, every other mode bit-identical). Against the same computation in
double, with the same float input:

| | old | new |
|---|---|---|
| CMA, 5 / 11 / 21 taps, RMS error | 3.4e-7 / 4.3e-7 / 7.0e-7 | 4.8e-7 / 7.0e-7 / 9.8e-7 |
| CMA, 11 taps, largest error | 2.3e-6 | 3.8e-6 |
| FFT 65536 / 262144 / 1M, RMS error | 1.42e-7 / 1.52e-7 / 1.62e-7 | 1.50e-7 / 1.62e-7 / 1.66e-7 |

(relative to the output RMS; A53, the x86 CMA figures agree to two
digits.) The CMA's error is about 1.6× larger than before: its output is
now a sum of two terms, each rounded. Both are still at the level of float
rounding.

**Tap counts other than 11** (A53, ns a sample, best of 40 blocks of
16384, one process each; not interleaved):

| taps | 3 | 7 | 11 | 16 | 21 | 33 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1a51332` | 98.4 | 136.2 | 155.0 | 150.4 | 216.1 | 329.2 | 530.1 |
| `b5f6c01` | 53.8 | 67.4 | 83.6 | 107.3 | 136.4 | 329.7 | 529.7 |

Past 32 taps the A53 keeps the old code, because the new one measured 2-9%
slower there. On x86 the new code is used at every length (64 taps: 55 to
37 ns).

**FFT length threshold** (A53, ns a point, four launches each of four-step
and DIT forced, best of repeated transforms): 8192 30.3 against 30.1-32.7,
16384 30.6-33.1 against 32.2-35.0, 32768 42.5-51.5 against 44.9-65.3,
65536 64-65 against 102-109, 262144 86-89 against 170-173, 1M 116-123
against 166-175. Below 65536 the two are level within the noise, so the
planner starts at 65536. On x86, `sigcpp-tune-headroom` timed the
four-step route at 2.1× slower than DIT at 65536 and 3.1× at 262144.

Full tables of this round:

<details><summary>A53, 7 rounds</summary>

{a53}

</details>

<details><summary>x86, 7 rounds</summary>

{x86}

</details>

## Third round: resampler schedule, LDPC, FFT at 1024 and beyond L2 (ddad538)

| commit | change |
|---|---|
| `f104934` | Rational resampler: the output schedule (arm, input step) for one period of L outputs is a table made at `configure`, and blocks are filled from it a whole number of periods at a time |
| `f14b791` | Single-frame QC-LDPC: each layer's rows a whole number of vectors apart (802.11's z = 27 padded to 28 on ARM, 32 on x86), so the layer kernel has no scalar tail |
| `970d9dc` | FFT, 1024 points on x86: two passes of 16- and 64-point codelets instead of decimation in time; NEON keeps decimation in time |
| `ddad538` | Four-step FFT (ARM): block columns padded by one cache line, 8 columns a block instead of 16; four steps from 32768 points instead of 65536 |

Same harness, 7 interleaved rounds of `22c84fc` (the code of the second
round) and `ddad538` on each machine, with five modes added for these
changes (`1f847fb`): `fft_240`, `fft_1024`, `fft_262144`,
`resamp_160_147` and `ldpc_648_10it` (802.11 rate 1/2 on noise, so every
call runs all 10 iterations). Raw data in
[evidence/2026-12-15c](evidence/2026-12-15c). The A53 held 2016 MHz at
36-39 °C.

| mode | A53 | x86 |
|---|---|---|
| rational resampler 3/4, 3/2, 160/147 | **1.13×, 1.13×, 1.12×** | **1.44×, 1.46×, 1.42×** |
| LDPC 802.11 N = 648, 10 iterations | 54.8 → 47.3 ns/item, **1.16×** [1.16–1.16] | 4.22 → 3.68, **1.15×** [1.12–1.18] |
| FFT 1024 | no change (keeps decimation in time) | 0.653 → 0.604 ns/point, **1.08×** [1.04–1.10] |
| FFT 65536 | 65.6 → 61.8, **1.06×** [1.03–1.17] | no change |
| FFT 262144 | 96.4 → 79.9, **1.21×** [1.17–1.24] | no change |
| every other mode | no change | no change |

The 65536-point gain is smaller than a separate sweep found (71.2 → 63.5,
six launches each, `fourstep-pad-sweep-a53.txt`): the old version's
median came out lower in these rounds, the bimodal behaviour the second
round describes. The harness figure is the one to quote.

**Output.** On the A53 every mode's output is bit-identical between the two
versions, the FFTs included: the padding moves where the block's columns
sit, not what is computed. The resampler and LDPC outputs are identical on
x86 too, and a further check streamed 15 ratios, 4 tap counts and random
chunkings through the old and new resampler with identical bits and
consumed/produced counts (x86 and A53, -O3). Only x86's 1024-point FFT
changed, being a different algorithm: by up to 4.6e-7 of the output RMS;
its error against a double transform is 1.08e-7 of the RMS (was 1.06e-7) on
AVX2 and 1.16e-7 (was 1.13e-7) on SSE4.1.

**Costs.** The forced-scalar build decodes LDPC 6-10% slower, as it now
works the padding rows too (the scalar target is a fallback; every target
this library ships on has vectors). The 16 x 64 split adds its codelets to
each vector target's code.

**Against FFTW** (`sigcpp-bench-ref fft`, two runs each, the worse ratio
shown where they differ; raw lines in `fft-vs-fftw-*.txt`):

| length | x86 vs MEASURE | A53 vs ESTIMATE |
|---|---|---|
| 240 | **0.91-0.96×** | **0.98×** |
| 512 | 1.04-1.06× | 1.03-1.04× |
| 1024 | 1.00-1.07× (was 0.95×) | **0.98×** |
| 2016 | 1.42-1.51× | **0.97×** in one row, 1.36× in the other |
| 65536 | 1.06-1.15× | 1.78× |

Every other length in the run is ahead on both. On the A53 FFTW's MEASURE
plans are slower than its ESTIMATE ones, so ESTIMATE is the bar there.
2016's two rows differ because FFTW's own time there varies from run to run
(39.0 and 54.1 µs in this run). Still behind: 240 on x86 by 4-9% and on the
A53 by 2%, 1024 and 2016 on the A53 by 2-3%. For each of those the planner
already takes the fastest route sigcpp has (on the A53, 1024: decimation in
time 16.5 µs against 18.5 for both 16 x 64 and 32 x 32; 240: 12 x 20 at
2.46 against 2.83 or more for 15 x 16, 16 x 15; on x86 240 no other split
of nine tried was faster, 20 x 12 tied). Closing them needs faster kernels:
on AVX2, a fifth of 240's row pass is register spills and moves inside the
20-point codelet (25 stack moves and 21 register moves of 250 instructions a
block).

<details><summary>A53, 7 rounds</summary>

| mode | 22c84fc ns/item | 22c84fc ns/item | ddad538 ns/item | spread ddad538 | 22c84fc->ddad538 | 22c84fc->ddad538 | rounds |
|---|---|---|---|---|---|---|---|
| agc | 41.042 | 41.042 | 41.015 | ±0.2% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| cconjmul_1k | 2.387 | 2.387 | 2.386 | ±2.6% | 1.00x [0.96-1.10] (no change) | 1.00x [0.96-1.10] (no change) | 7 |
| cma_11 | 83.951 | 83.951 | 83.802 | ±0.4% | 1.00x [1.00-1.01] (no change) | 1.00x [1.00-1.01] (no change) | 7 |
| cmagsq_1k | 1.616 | 1.616 | 1.616 | ±0.0% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| cmul_16k | 2.749 | 2.749 | 2.700 | ±5.6% | 1.02x [0.95-1.12] (no change) | 1.02x [0.95-1.12] (no change) | 7 |
| cmul_1k | 2.406 | 2.406 | 2.362 | ±8.4% | 1.02x [0.92-1.12] (no change) | 1.02x [0.92-1.12] (no change) | 7 |
| costas_qpsk | 77.067 | 77.067 | 77.072 | ±0.2% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| cscale_1k | 1.504 | 1.504 | 1.502 | ±0.8% | 1.00x [0.99-1.00] (no change) | 1.00x [0.99-1.00] (no change) | 7 |
| dot_cc_1k | 2.013 | 2.013 | 2.010 | ±10.3% | 1.00x [0.91-1.01] (no change) | 1.00x [0.91-1.01] (no change) | 7 |
| dot_cf_1k | 1.508 | 1.508 | 1.510 | ±0.2% | 1.00x [1.00-1.01] (no change) | 1.00x [1.00-1.01] (no change) | 7 |
| dot_conj_1k | 2.009 | 2.009 | 2.021 | ±8.2% | 0.99x [0.92-1.07] (no change) | 0.99x [0.92-1.07] (no change) | 7 |
| fft_1024 | 16.331 | 16.331 | 16.409 | ±8.4% | 1.00x [0.91-1.04] (no change) | 1.00x [0.91-1.04] (no change) | 7 |
| fft_240 | 10.578 | 10.578 | 10.599 | ±1.5% | 1.00x [0.98-1.06] (no change) | 1.00x [0.98-1.06] (no change) | 7 |
| fft_262144 | 96.398 | 96.398 | 79.900 | ±0.7% | 1.21x [1.17-1.24] | 1.21x [1.17-1.24] | 7 |
| fft_4096 | 22.314 | 22.314 | 22.559 | ±10.7% | 0.99x [0.87-1.04] (no change) | 0.99x [0.87-1.04] (no change) | 7 |
| fft_65536 | 65.581 | 65.581 | 61.803 | ±2.9% | 1.06x [1.03-1.17] | 1.06x [1.03-1.17] | 7 |
| fm_modulate | 9.187 | 9.187 | 9.182 | ±1.7% | 1.00x [0.98-1.00] (no change) | 1.00x [0.98-1.00] (no change) | 7 |
| gardner | 37.593 | 37.593 | 37.582 | ±0.0% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| iir_sos6 | 24.477 | 24.477 | 24.474 | ±0.2% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| ldpc_648_10it | 54.848 | 54.848 | 47.263 | ±0.1% | 1.16x [1.16-1.16] | 1.16x [1.16-1.16] | 7 |
| qam16_hard | 11.397 | 11.397 | 11.395 | ±0.1% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| qam16_llr8 | 17.617 | 17.617 | 17.622 | ±1.1% | 1.00x [0.99-1.00] (no change) | 1.00x [0.99-1.00] (no change) | 7 |
| qam64_hard | 11.498 | 11.498 | 11.481 | ±0.2% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| qam64_llr8 | 35.159 | 35.159 | 35.160 | ±0.1% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| resamp_160_147 | 47.239 | 47.239 | 42.071 | ±4.8% | 1.12x [1.06-1.13] | 1.12x [1.06-1.13] | 7 |
| resamp_3_2 | 60.696 | 60.696 | 53.544 | ±0.2% | 1.13x [1.13-1.14] | 1.13x [1.13-1.14] | 7 |
| resamp_3_4 | 30.408 | 30.408 | 26.827 | ±0.1% | 1.13x [1.13-1.13] | 1.13x [1.13-1.13] | 7 |
| resamp_arb_x1p5 | 95.726 | 95.726 | 95.954 | ±0.4% | 1.00x [0.99-1.01] (no change) | 1.00x [0.99-1.01] (no change) | 7 |
| window_1k | 1.709 | 1.709 | 1.706 | ±3.4% | 1.00x [0.95-1.09] (no change) | 1.00x [0.95-1.09] (no change) | 7 |
| zc63_correlate | 63.083 | 63.083 | 63.134 | ±1.7% | 1.00x [0.98-1.00] (no change) | 1.00x [0.98-1.00] (no change) | 7 |

</details>

<details><summary>x86, 7 rounds</summary>

| mode | 22c84fc ns/item | 22c84fc ns/item | ddad538 ns/item | spread ddad538 | 22c84fc->ddad538 | 22c84fc->ddad538 | rounds |
|---|---|---|---|---|---|---|---|
| agc | 7.202 | 7.202 | 7.170 | ±2.1% | 1.00x [0.98-1.03] (no change) | 1.00x [0.98-1.03] (no change) | 7 |
| cconjmul_1k | 0.141 | 0.141 | 0.141 | ±1.9% | 1.00x [0.97-1.02] (no change) | 1.00x [0.97-1.02] (no change) | 7 |
| cma_11 | 14.900 | 14.900 | 15.007 | ±2.9% | 0.99x [0.96-1.01] (no change) | 0.99x [0.96-1.01] (no change) | 7 |
| cmagsq_1k | 0.099 | 0.099 | 0.099 | ±1.1% | 0.99x [0.98-1.02] (no change) | 0.99x [0.98-1.02] (no change) | 7 |
| cmul_16k | 0.187 | 0.187 | 0.187 | ±1.4% | 1.00x [0.98-1.02] (no change) | 1.00x [0.98-1.02] (no change) | 7 |
| cmul_1k | 0.150 | 0.150 | 0.150 | ±6.3% | 1.00x [0.92-1.02] (no change) | 1.00x [0.92-1.02] (no change) | 7 |
| costas_qpsk | 23.951 | 23.951 | 24.062 | ±0.8% | 1.00x [0.99-1.01] (no change) | 1.00x [0.99-1.01] (no change) | 7 |
| cscale_1k | 0.071 | 0.071 | 0.070 | ±0.9% | 1.01x [0.99-1.02] (no change) | 1.01x [0.99-1.02] (no change) | 7 |
| dot_cc_1k | 0.148 | 0.148 | 0.148 | ±1.1% | 1.00x [0.98-1.02] (no change) | 1.00x [0.98-1.02] (no change) | 7 |
| dot_cf_1k | 0.116 | 0.116 | 0.116 | ±1.2% | 1.00x [0.98-1.02] (no change) | 1.00x [0.98-1.02] (no change) | 7 |
| dot_conj_1k | 0.153 | 0.153 | 0.153 | ±2.8% | 1.00x [0.96-1.02] (no change) | 1.00x [0.96-1.02] (no change) | 7 |
| fft_1024 | 0.653 | 0.653 | 0.604 | ±2.4% | 1.08x [1.04-1.10] | 1.08x [1.04-1.10] | 7 |
| fft_240 | 0.594 | 0.594 | 0.595 | ±7.1% | 1.00x [0.93-1.03] (no change) | 1.00x [0.93-1.03] (no change) | 7 |
| fft_262144 | 1.828 | 1.828 | 1.854 | ±2.3% | 0.99x [0.96-1.07] (no change) | 0.99x [0.96-1.07] (no change) | 7 |
| fft_4096 | 0.775 | 0.775 | 0.782 | ±2.4% | 0.99x [0.96-1.13] (no change) | 0.99x [0.96-1.13] (no change) | 7 |
| fft_65536 | 1.435 | 1.435 | 1.429 | ±1.5% | 1.00x [0.98-1.01] (no change) | 1.00x [0.98-1.01] (no change) | 7 |
| fm_modulate | 1.283 | 1.283 | 1.288 | ±1.9% | 1.00x [0.98-1.03] (no change) | 1.00x [0.98-1.03] (no change) | 7 |
| gardner | 17.219 | 17.219 | 17.366 | ±1.1% | 0.99x [0.98-1.01] (no change) | 0.99x [0.98-1.01] (no change) | 7 |
| iir_sos6 | 5.105 | 5.105 | 5.104 | ±0.5% | 1.00x [0.99-1.01] (no change) | 1.00x [0.99-1.01] (no change) | 7 |
| ldpc_648_10it | 4.220 | 4.220 | 3.683 | ±1.3% | 1.15x [1.12-1.18] | 1.15x [1.12-1.18] | 7 |
| qam16_hard | 0.838 | 0.838 | 0.825 | ±2.9% | 1.02x [0.97-1.04] (no change) | 1.02x [0.97-1.04] (no change) | 7 |
| qam16_llr8 | 4.061 | 4.061 | 4.078 | ±1.7% | 1.00x [0.98-1.03] (no change) | 1.00x [0.98-1.03] (no change) | 7 |
| qam64_hard | 0.842 | 0.842 | 0.833 | ±2.1% | 1.01x [0.97-1.03] (no change) | 1.01x [0.97-1.03] (no change) | 7 |
| qam64_llr8 | 4.939 | 4.939 | 4.946 | ±1.1% | 1.00x [0.98-1.02] (no change) | 1.00x [0.98-1.02] (no change) | 7 |
| resamp_160_147 | 3.749 | 3.749 | 2.638 | ±1.4% | 1.42x [1.40-1.48] | 1.42x [1.40-1.48] | 7 |
| resamp_3_2 | 5.087 | 5.087 | 3.490 | ±0.9% | 1.46x [1.43-1.50] | 1.46x [1.43-1.50] | 7 |
| resamp_3_4 | 2.524 | 2.524 | 1.747 | ±1.5% | 1.44x [1.42-1.50] | 1.44x [1.42-1.50] | 7 |
| resamp_arb_x1p5 | 9.778 | 9.778 | 9.772 | ±1.5% | 1.00x [0.98-1.02] (no change) | 1.00x [0.98-1.02] (no change) | 7 |
| window_1k | 0.088 | 0.088 | 0.087 | ±1.6% | 1.01x [0.98-1.02] (no change) | 1.01x [0.98-1.02] (no change) | 7 |
| zc63_correlate | 4.104 | 4.104 | 4.102 | ±0.8% | 1.00x [0.99-1.03] (no change) | 1.00x [0.99-1.03] (no change) | 7 |

</details>

## Fourth round: FFT parity with FFTW at 240 and 1024 (a8f7c05)

| commit | change |
|---|---|
| `f4bace9` | Small FFT codelets of two coprime factors that each have a butterfly (6, 10, 12, 14, 15, 20, 21, 28, ...) use the prime factor algorithm: index permutations instead of twiddles between the two stages |
| `a8f7c05` | ARM only: decimation-in-time FFTs of 2^(3k+1) points (1024, 8192, 3072, 1408, ...) start with a radix-16 pass, 16 x 8 x 8 instead of 4 x 4 x 8 x 8 |

The goal was the remaining lengths where sigcpp was behind FFTW: 240 on both
machines, 1024 and 2016 on the A53. Same harness, 7 interleaved rounds of
`ddad538` (the third round's code), `f4bace9` and `a8f7c05` on each machine.
Raw data in [evidence/2026-12-15d](evidence/2026-12-15d). The A53 held
2016 MHz at 41-43 °C.

| mode | A53 | x86 |
|---|---|---|
| FFT 240 | 10.60 → 8.42 ns/point, **1.26×** [1.24–1.27] | 0.609 → 0.517, **1.18×** [1.14–1.23] |
| FFT 1024 | 16.32 → 12.93, **1.26×** [1.15–1.35] | no change (x86 does not take the radix-16 pass) |
| LDPC 802.11 N = 648 | **0.99×** [0.99–1.00] | no change |
| `dot_conj_1k` | no change | **1.05×** [1.01–1.09] |
| every other mode | no change | no change |

Neither commit touches the LDPC decoder or the dot products, so those two
results come from code moving within the binary when the FFT code
around it grew or shrank. That is an inference, not a measurement; the
numbers are reported as measured.

**Beyond the harness.** `sigcpp-tune-headroom` swept every length to 4096 whose
factors are all at most 23 (849 lengths, AVX2 and SSE4.1, float) with and
without the prime factor codelets. The median length was 1% faster; the
lengths that first looked slower were retimed alternating the two builds,
and none stayed more than 2% slower except 51 and 69. Those two run the
direct DFT, which uses no codelets, and stayed 2-4% apart even with the
prime factor split turned off for them, so the cause is again where the
code sits, not the change. On the A53 the radix-16 pass was swept over all 114 lengths it
affects up to 16384, two rounds each, float and double: median 1.16× in
float (102 lengths faster by more than 3%, none slower) and 1.12× in double
(100 faster). One length is slower: **16016 in double, 5%** (1.79 → 1.88 ms
best of five, all five runs of the new version slower than all five of the
old). Its 16 input streams are 16 KB apart and most likely collide in the
L1 cache; in float the same length is 1.10× faster.

**Output.** Only `fft_240` (both machines) and `fft_1024` (A53) changed, by
at most 4.7e-7 of the output RMS; every other mode's output is
bit-identical to `ddad538`. Against a double transform, the prime factor
codelets are slightly more accurate (240 points, AVX2: 9.18e-8 of the RMS,
was 9.81e-8; SSE4.1 9.72e-8, was 1.04e-7) and the radix-16 pass slightly
less (A53, 1024 points: 1.12e-7, was 1.09e-7; 8192: 1.29e-7, was 1.26e-7).

**Against FFTW** (`sigcpp-bench-ref fft` on `a8f7c05`; raw lines in
`fft-vs-fftw-*.txt`; the bar is MEASURE on x86 and ESTIMATE on the A53,
where FFTW's MEASURE plans are slower):

| length | x86 vs MEASURE | A53 vs ESTIMATE |
|---|---|---|
| 240 | **1.10×** (was 0.91-0.96×) | **1.26×** (was 0.98×) |
| 512 | 1.02× | 1.02× |
| 1024 | 1.01× (0.98-1.05× over three runs) | **1.23×** (was 0.98×) |
| 1408 | 1.98× | 1.59× (was 1.28×) |
| 2016 | 1.46×, 1.54× | **0.99×**, 1.37× |
| 65536 | 1.13× | 1.88× |

Every other length in the run is ahead on both machines. Still not ahead:

- **2016 on the A53** is level, not ahead. FFTW's own time there moves
  between 38.9 and 54.6 µs from run to run, and sigcpp's 39.7-40.3 µs sits
  at the bottom of that range. It runs 4 x 9 x 7 x 8 points, in L1. A
  radix-8 first pass with a radix-4 last stage (8 x 9 x 7 x 4) was tried
  and not kept: 2016 gained 0.3% in float and 1.7% in double, while double
  lost 8-23% at 2048, 16224 and 16384 (79 lengths swept).
- **1024 on x86** is within noise of FFTW's MEASURE plan: 0.98-1.05× over
  three runs.
- **512 on both** is ahead by only 2%.

<details><summary>A53, 7 rounds</summary>

| mode | ddad538 ns/item | f4bace9 ns/item | a8f7c05 ns/item | spread a8f7c05 | f4bace9->a8f7c05 | ddad538->a8f7c05 | rounds |
|---|---|---|---|---|---|---|---|
| agc | 41.027 | 41.024 | 41.019 | ±0.1% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| cconjmul_1k | 2.375 | 2.384 | 2.387 | ±3.8% | 1.00x [0.96-1.04] (no change) | 0.99x [0.96-1.06] (no change) | 7 |
| cma_11 | 83.922 | 84.014 | 83.953 | ±0.7% | 1.00x [0.99-1.01] (no change) | 1.00x [0.99-1.01] (no change) | 7 |
| cmagsq_1k | 1.616 | 1.617 | 1.616 | ±0.1% | 1.00x [1.00-1.01] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| cmul_16k | 2.731 | 2.724 | 2.723 | ±2.7% | 1.00x [0.97-1.02] (no change) | 1.00x [0.95-1.05] (no change) | 7 |
| cmul_1k | 2.404 | 2.377 | 2.374 | ±0.8% | 1.00x [0.99-1.11] (no change) | 1.01x [0.99-1.09] (no change) | 7 |
| costas_qpsk | 77.118 | 77.083 | 77.062 | ±0.6% | 1.00x [0.99-1.04] (no change) | 1.00x [0.99-1.01] (no change) | 7 |
| cscale_1k | 1.503 | 1.503 | 1.503 | ±0.1% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| dot_cc_1k | 2.018 | 2.013 | 2.014 | ±0.6% | 1.00x [0.99-1.08] (no change) | 1.00x [0.99-1.01] (no change) | 7 |
| dot_cf_1k | 1.509 | 1.512 | 1.508 | ±0.4% | 1.00x [1.00-1.01] (no change) | 1.00x [1.00-1.01] (no change) | 7 |
| dot_conj_1k | 2.012 | 2.013 | 2.014 | ±0.9% | 1.00x [0.99-1.01] (no change) | 1.00x [0.99-1.01] (no change) | 7 |
| fft_1024 | 16.323 | 16.711 | 12.930 | ±8.9% | 1.29x [1.15-1.39] | 1.26x [1.15-1.35] | 7 |
| fft_240 | 10.598 | 8.420 | 8.417 | ±1.8% | 1.00x [0.98-1.00] (no change) | 1.26x [1.24-1.27] | 7 |
| fft_262144 | 79.921 | 80.155 | 80.046 | ±0.7% | 1.00x [0.99-1.01] (no change) | 1.00x [0.99-1.02] (no change) | 7 |
| fft_4096 | 22.831 | 22.512 | 22.450 | ±3.0% | 1.00x [0.95-1.10] (no change) | 1.02x [0.97-1.17] (no change) | 7 |
| fft_65536 | 61.987 | 63.702 | 63.001 | ±2.4% | 1.01x [0.97-1.05] (no change) | 0.98x [0.96-1.04] (no change) | 7 |
| fm_modulate | 9.185 | 9.179 | 9.179 | ±0.2% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| gardner | 37.583 | 37.584 | 37.584 | ±0.0% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| iir_sos6 | 24.478 | 24.464 | 24.475 | ±0.3% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| ldpc_648_10it | 47.295 | 48.088 | 47.635 | ±0.7% | 1.01x [1.00-1.02] | 0.99x [0.99-1.00] | 7 |
| qam16_hard | 11.400 | 11.396 | 11.395 | ±0.0% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| qam16_llr8 | 17.617 | 17.612 | 17.623 | ±0.2% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| qam64_hard | 11.487 | 11.481 | 11.482 | ±0.4% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.02] (no change) | 7 |
| qam64_llr8 | 35.182 | 35.163 | 35.161 | ±0.1% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| resamp_160_147 | 42.038 | 42.150 | 42.083 | ±0.8% | 1.00x [0.99-1.02] (no change) | 1.00x [0.99-1.02] (no change) | 7 |
| resamp_3_2 | 53.512 | 53.576 | 53.725 | ±0.7% | 1.00x [0.99-1.01] (no change) | 1.00x [0.99-1.00] (no change) | 7 |
| resamp_3_4 | 26.825 | 26.833 | 26.823 | ±0.2% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| resamp_arb_x1p5 | 95.674 | 95.720 | 95.683 | ±0.5% | 1.00x [0.99-1.00] (no change) | 1.00x [0.99-1.01] (no change) | 7 |
| window_1k | 1.695 | 1.716 | 1.682 | ±8.9% | 1.02x [0.93-1.08] (no change) | 1.01x [0.89-1.07] (no change) | 7 |
| zc63_correlate | 63.032 | 63.531 | 63.121 | ±1.7% | 1.01x [0.99-1.02] (no change) | 1.00x [0.98-1.00] (no change) | 7 |

</details>

<details><summary>x86, 7 rounds</summary>

| mode | ddad538 ns/item | f4bace9 ns/item | a8f7c05 ns/item | spread a8f7c05 | f4bace9->a8f7c05 | ddad538->a8f7c05 | rounds |
|---|---|---|---|---|---|---|---|
| agc | 7.345 | 7.300 | 7.296 | ±3.7% | 1.00x [0.95-1.04] (no change) | 1.01x [0.95-1.06] (no change) | 7 |
| cconjmul_1k | 0.145 | 0.145 | 0.144 | ±2.5% | 1.00x [0.96-1.03] (no change) | 1.00x [0.96-1.02] (no change) | 7 |
| cma_11 | 15.341 | 15.322 | 15.287 | ±1.5% | 1.00x [0.98-1.04] (no change) | 1.00x [0.97-1.03] (no change) | 7 |
| cmagsq_1k | 0.101 | 0.102 | 0.101 | ±2.4% | 1.01x [0.98-1.02] (no change) | 1.00x [0.97-1.04] (no change) | 7 |
| cmul_16k | 0.192 | 0.191 | 0.191 | ±4.2% | 1.00x [0.95-1.03] (no change) | 1.00x [0.95-1.04] (no change) | 7 |
| cmul_1k | 0.154 | 0.153 | 0.154 | ±1.8% | 0.99x [0.97-1.03] (no change) | 1.00x [0.97-1.04] (no change) | 7 |
| costas_qpsk | 24.587 | 24.521 | 24.488 | ±2.3% | 1.00x [0.97-1.02] (no change) | 1.00x [0.97-1.02] (no change) | 7 |
| cscale_1k | 0.071 | 0.071 | 0.071 | ±2.1% | 1.00x [0.97-1.03] (no change) | 1.00x [0.97-1.04] (no change) | 7 |
| dot_cc_1k | 0.152 | 0.151 | 0.152 | ±2.7% | 0.99x [0.98-1.06] (no change) | 1.00x [0.98-1.07] (no change) | 7 |
| dot_cf_1k | 0.119 | 0.119 | 0.119 | ±2.1% | 1.00x [0.97-1.03] (no change) | 1.00x [0.97-1.05] (no change) | 7 |
| dot_conj_1k | 0.158 | 0.151 | 0.151 | ±2.9% | 1.00x [0.97-1.04] (no change) | 1.05x [1.01-1.09] | 7 |
| fft_1024 | 0.624 | 0.622 | 0.616 | ±3.5% | 1.01x [0.96-1.04] (no change) | 1.01x [0.96-1.06] (no change) | 7 |
| fft_240 | 0.609 | 0.514 | 0.517 | ±2.3% | 0.99x [0.97-1.04] (no change) | 1.18x [1.14-1.23] | 7 |
| fft_262144 | 1.912 | 1.868 | 1.912 | ±3.5% | 0.98x [0.93-1.06] (no change) | 1.00x [0.94-1.06] (no change) | 7 |
| fft_4096 | 0.803 | 0.808 | 0.795 | ±3.2% | 1.02x [0.96-1.05] (no change) | 1.01x [0.97-1.06] (no change) | 7 |
| fft_65536 | 1.471 | 1.462 | 1.462 | ±1.8% | 1.00x [0.96-1.03] (no change) | 1.01x [0.96-1.04] (no change) | 7 |
| fm_modulate | 1.318 | 1.325 | 1.323 | ±2.3% | 1.00x [0.97-1.05] (no change) | 1.00x [0.96-1.05] (no change) | 7 |
| gardner | 17.664 | 17.683 | 17.666 | ±1.0% | 1.00x [0.99-1.02] (no change) | 1.00x [0.99-1.01] (no change) | 7 |
| iir_sos6 | 5.111 | 5.111 | 5.119 | ±1.7% | 1.00x [0.98-1.03] (no change) | 1.00x [0.98-1.03] (no change) | 7 |
| ldpc_648_10it | 3.791 | 3.806 | 3.777 | ±2.7% | 1.01x [0.96-1.06] (no change) | 1.00x [0.97-1.04] (no change) | 7 |
| qam16_hard | 0.843 | 0.852 | 0.849 | ±3.9% | 1.00x [0.95-1.03] (no change) | 0.99x [0.95-1.04] (no change) | 7 |
| qam16_llr8 | 4.159 | 4.141 | 4.163 | ±2.5% | 0.99x [0.97-1.02] (no change) | 1.00x [0.97-1.03] (no change) | 7 |
| qam64_hard | 0.864 | 0.852 | 0.859 | ±4.9% | 0.99x [0.94-1.05] (no change) | 1.01x [0.93-1.03] (no change) | 7 |
| qam64_llr8 | 5.071 | 5.048 | 5.070 | ±1.7% | 1.00x [0.97-1.02] (no change) | 1.00x [0.98-1.02] (no change) | 7 |
| resamp_160_147 | 2.698 | 2.691 | 2.687 | ±2.7% | 1.00x [0.97-1.04] (no change) | 1.00x [0.96-1.03] (no change) | 7 |
| resamp_3_2 | 3.608 | 3.606 | 3.611 | ±2.2% | 1.00x [0.98-1.03] (no change) | 1.00x [0.97-1.03] (no change) | 7 |
| resamp_3_4 | 1.797 | 1.794 | 1.791 | ±2.6% | 1.00x [0.96-1.02] (no change) | 1.00x [0.96-1.04] (no change) | 7 |
| resamp_arb_x1p5 | 10.030 | 9.986 | 9.982 | ±2.4% | 1.00x [0.96-1.03] (no change) | 1.00x [0.97-1.03] (no change) | 7 |
| window_1k | 0.090 | 0.090 | 0.090 | ±2.1% | 1.00x [0.97-1.20] (no change) | 0.99x [0.97-1.04] (no change) | 7 |
| zc63_correlate | 4.204 | 4.182 | 4.224 | ±2.8% | 0.99x [0.95-1.04] (no change) | 1.00x [0.95-1.04] (no change) | 7 |

</details>

## Fifth round: the whole length range against FFTW, float and double (2026-12-15)

The earlier rounds compared sigcpp to FFTW at a few dozen float lengths. This
round swept 286 lengths from 2 to 1048576 in float and in double on both
machines, with a new tool, `tools/fft_vs_fftw.cpp` (`sigcpp-fft-vs-fftw`):
every 7-smooth length to 1024, 7-smooth lengths at least 6% apart above that
with every power of two, and 36 primes and lengths with a factor from 11 to
97. Each length is timed forward, out of place, as the best of five batches
(about 20 ms each on x86, 40 ms on the A53), sigcpp and FFTW alternating batch
by batch. On x86 the bar is the faster of FFTW's ESTIMATE and MEASURE plans,
on the A53 its ESTIMATE plan (faster there than MEASURE, as before). The tool
builds with the compiler's default flags, not `-march=native`, so sigcpp's
header-only code gets what a user's build would.

### What the first sweep found

Lengths more than 3% behind FFTW, of 286:

| | float | double |
|---|---:|---:|
| x86 (Core Ultra 7 155H, AVX2) | 8 | 76 |
| Cortex-A53 | 33 | 122 |

The worst were on the A53: long lengths built from 3s and 5s, at 0.44-0.6x
FFTW (13122 = 2 x 3^8 in double 0.44x, 42525 0.45x, 54675 0.47x). Lengths not
divisible by 4 ran the Stockham stages, one pass over the whole array per
radix stage, and above the 512 KB L2 each pass went to memory.

### What changed

- On ARM, four steps for long lengths of any shape, in float and double
  (they were float powers of two only). The thresholds and the split rule
  come from `sigcpp-tune-headroom`, which times every route and the four
  splits nearest the square root in one process; the comment above
  `fft_prefers_fourstep` in `src/simd/dispatch.cpp` lists the measurements.
- 1280 points as a 20 x 64 two-pass split on x86.

### After

The same sweep with the finished code, A53 in quiet mode both times:

| | float behind | double behind |
|---|---:|---:|
| x86 | 8 -> 7 | 76 -> 67 |
| Cortex-A53 | 33 -> 18 | 122 -> 80 |

From 16384 points up (73 lengths), ratio of FFTW's time to sigcpp's:

| | median before | median after | worst before | worst after | behind before | behind after |
|---|---:|---:|---:|---:|---:|---:|
| A53 float | 1.06 | 1.62 | 0.54 | 0.81 | 17 | 4 |
| A53 double | 0.91 | 1.89 | 0.45 | 0.67 | 52 | 1 |
| x86 float | 1.21 | 1.21 | 0.82 | 0.81 | 5 | 6 |
| x86 double | 0.95 | 0.94 | 0.60 | 0.56 | 45 | 42 |

On x86 nothing but 1280 changed route, so the x86 rows show how far one sweep
moves from the next: up to 30% at single lengths between 450k and 720k points,
where the time is memory traffic. Within a sweep FFTW and sigcpp alternate, so
their ratio holds better than either time. A third x86 sweep was discarded: a
QEMU run of the aarch64 tests had been left on the same core.

The A53 also moved between runs at lengths whose route did not change (float
65536 0.88x, 44352 0.87x, 8192 0.91x of the first run), so a difference under
about 15% at one length is not resolved by one sweep. The route timings that
set the thresholds were taken route against route in one process.

### Still behind

- **Double on the A53 below 16384 points** (79 lengths, mostly 0.7-0.95x;
  32 points 0.71x, 300 0.69x, 6561 0.69x) and **the primes 97 and 101 in
  double** (0.56-0.58x). These are the short and mid-length kernels, not
  memory traffic: with two doubles a vector and the A53 issuing 128-bit
  double operations at half rate, FFTW's generated codelets schedule better.
- **Double on x86 against FFTW's MEASURE plans**: ahead of its ESTIMATE plans
  at most lengths, but 3-21% behind MEASURE at 21 lengths from 200 to
  4000 points, and 6-44% behind at most lengths from 100000 up. x86's four steps lost to its whole-array
  passes, so the long lengths need a different approach (vectorized
  transposes and twiddles, or buffered passes like FFTW's).
- **Float**: 18 lengths on the A53 (200 0.80x, 28000 0.81x, 280 0.85x),
  7 on x86 (860160 0.81x, 720 0.92x).

The raw sweeps are in `docs/evidence/2026-12-15e/`: `{x86,a53}-{before,after}-{float,double}.csv`,
columns n, sigcpp ns, FFTW ESTIMATE ns, FFTW MEASURE ns (0 when not run),
FFTW's faster time over sigcpp's, and sigcpp's peak error against FFTW
relative to the peak magnitude.

## Sixth round: double-precision FFTs on the A53 below 16384 points (2026-12-16)

After the fifth round, 79 double lengths below 16384 points were behind FFTW
on the A53. Timing every route at each of them (`sigcpp-tune-headroom`)
showed the planner already picked the fastest route, or one within 10%, at
nearly all: the kernels themselves were behind, in every route family.

The A53 issues 128-bit NEON operations through a 64-bit datapath, so
`fadd v.2d` takes the time of two scalar `fadd d`. A register of one complex
double therefore does no more arithmetic per cycle than scalar code, and
complex arithmetic on it adds swaps and sign flips (`ext`, `eor`) that
scalar code with separate real and imaginary parts does not need. Sweeping
214 double lengths to 16384 with the NEON kernels and with the scalar
target's, twice each (`a53-double-to16k-{vector,scalar}-{1,2}.csv`; the two
NEON sweeps agree to a median of 0.999):

- decimation in time: scalar 1.05-1.39x faster at nearly every length from
  200 up (2048 1.30x, 3840 1.28x, 11520 1.39x);
- but 0.77-0.94x where a radix-11 to -19 stage runs (352, 1408, 2156, 6528,
  9728), whose NEON butterflies keep their lead;
- below 200, the NEON two-pass, direct and short kernels 1.2-1.8x faster
  than any scalar route.

So on A53-class cores (`narrow_neon_core()` in `src/simd/dispatch.cpp`)
double decimation-in-time passes now run scalar unless the layout has a
prime stage of 11 or more, and everything else stays NEON. Every double
length to 1280 was then timed route by route in that mode
(`a53-double-routes-to1280-dit-mode.csv`): the planner was within 5% of the
best route at 1260 of 1287, and of the rest, the 16 two-pass splits that
lost to decimation in time or Stockham are now skipped, lengths 79-100 go to
Bluestein, and the Stockham preference stops below 500.

### Result

The same binary, swept with the new default and with `SIGCPP_NEON_F64=vector`
(`a53-double-default.csv`, `a53-double-vector.csv`), quiet mode, against
FFTW's ESTIMATE plans:

| lengths | count | median vs FFTW, all NEON | new default | behind, all NEON | new default |
|---|---:|---:|---:|---:|---:|
| 2-199 | 77 | 1.05 | 1.06 | 25 | 24 |
| 200-16383 | 136 | 1.04 | 1.14 | 47 | 34 |
| 16384 up | 73 | 1.88 | 1.98 | 1 | 0 |
| all | 286 | | | 74 | 58 |

111 lengths ran more than 5% faster. Three looked slower (the primes 97,
2039, 4093); retimed three times in each mode they were not: Bluestein
lengths move by up to 30% between runs in either mode (2039: 377-501 us in
the new mode, 450-516 in the old).

### Still behind in double on the A53

24 lengths below 200 (32 0.61x, 30 0.69x, 27 0.70x, 36 0.71x; 97 and 101,
primes, 0.54-0.63x), all on NEON short, two-pass or direct kernels; and 34
from 200 to 16383, most of them odd or twice odd with 3s, 5s and 7s on the
Stockham path (294 0.76x, 490 0.78x, 686 0.77x, 12250 0.71x). Those
kernels still use one complex per register. Separate real and imaginary
registers, two complex values a pair, would remove the swaps there too.

## Seventh round: regression check, split Stockham stages, four-step thresholds (2026-12-16)

Data in `docs/evidence/2026-12-16b/`. The harness gained nine double FFT
modes (`fftd_*`) and three mixed-length float ones, and was built against
`7757972` (before the fifth round), `efba545` (fifth) and `4a39530` (sixth).

### What the regression check found

Seven interleaved rounds (`first-round-analysis-a53.txt`) showed the sixth
round had made some short double transforms slower on the A53, with no doubt
about it (round-to-round spread under 3%):

| mode | `7757972` | `4a39530` | |
|---|---:|---:|---|
| `fftd_30` | 22.8 ns/pt | 26.0 | 0.88x |
| `fftd_32` | 21.7 | 23.8 | 0.91x |
| `fftd_97` | 113.3 | 121.9 | 0.93x |

Two causes:

- **The mode check cost 120 instructions a call.** `f64_mode()` held its
  value in a function-local static, so each read was a call and a guard
  check. A short transform reads it several times; 32 points went from 1094
  to 1229 instructions (`perf stat`, A53 PMU). It is now an atomic read once
  and inlined.
- **97 points left the direct DFT.** The sixth round moved 79-100 to
  Bluestein. Timed again, best of seven passes, every length 67-100
  (`a53-double-direct-vs-bluestein-67-100.csv`): Bluestein won 1.04-1.20x at
  79, 82, 83, 86, 87, 89, 91, 93, 94 and 99, and lost only at 97 (0.91x),
  which goes back to the direct DFT.

The fix also stopped `fft_plan_t` asking the dispatcher for a short kernel on
every call when the lookup at configure had already found none (at 30
points in double on NEON, twice per `forward()`).

x86 showed nothing outside noise in any mode (`raw-x86.txt`).

### Split real and imaginary registers for the Stockham stages

A new set of NEON double operations holds two complex values in a register
pair, real parts in one register and imaginary parts in the other (`ld2` /
`st2` split and join them), so a twiddle multiply and a multiply by +-i need
no lane shuffles. The four-way sweep to 600 points
(`a53-double-modes-to600.csv`; its `split` and `dit+split` modes were
experimental settings of that build, since removed) and a build with the split
stages switched off, five passes each in one session
(`a53-double-split-stockham-off-on.csv`), showed:

- Stockham stages: split 1.03-1.19x faster from 147 points (243 1.12x,
  294 1.15x, 378 1.18x, 450 1.18x, 486 1.19x, 750 1.15x, 1458 1.14x);
- but 0.87-0.94x below 64 points (25, 35, 45, 49, 63), 0.97x at 81, and 0.72x
  at 1183 = 7 x 13 x 13, whose radix-13 butterflies need more registers than
  the split form leaves;
- decimation-in-time passes: split lost to the scalar passes by 4-17% (288
  0.83x, 324 0.92x, 500 0.89x) and to the interleaved NEON prime stages
  (176 0.82x), so it is not used there.

Each Stockham stage reads and writes interleaved memory, so the choice is
per stage: split for radix 9 or less in a transform of at least 128 points,
interleaved otherwise, on A53-class cores only. With that rule
(`a53-double-split-stage-rule.csv`) 1183 ran 1.04x, 3549 1.09x, and 25-63
1.00-1.02x.

### Four-step thresholds

Faster scalar passes and Stockham stages moved where four steps pay. Every
route timed for every 7-smooth double length from 64 to 32768, the odd ones
from 2000 to 40000, and 46 lengths to 1M
(`a53-double-routes-*.csv`, gain of the best four-step split over the
whole-array route):

- Stockham: 0.71-0.98 below 6615 (103 KB); 1.13 at 7203, 1.75 at 7875, then
  1.5-3.1. The threshold moved from 128 KB to 112 KB.
- Decimation in time: 0.6-0.99 at most lengths to 28000 (20000 0.73, 22500
  0.69, where the planner had been taking four steps from 256 KB); mixed from
  28672 (448 KB); 1.0-2.3 from 32768 to 1M. The threshold moved from 256 KB
  to 448 KB.
- Multiples of 4096 lead from 8192 (1.15; 20480 1.22, 24576 1.37; 16384
  0.98), so they keep 64 KB, as powers of two had it.
- A layout with a radix-11 or larger stage keeps its passes in NEON, so it
  keeps the all-NEON thresholds: 26624 = 13 x 2048 had fallen from 1.37x
  FFTW to 0.88x under the 448 KB rule.

### Result

Harness, seven rounds against `7757972` (`analysis-a53.txt`): no mode
slower. Double FFTs: 30 points 1.04x, 32 1.11x, 97 1.01x, 300 1.09x,
490 1.09x, 1024 1.19x, 3840 1.27x, 12250 1.41x, 65536 1.71x. Against
`4a39530`: 30 1.18x, 32 1.22x, 97 1.08x, 490 1.09x, the rest unchanged. On
x86 (`analysis-x86.txt`) every mode is unchanged except 1280 points (1.06x,
the fifth round's 20 x 64 split).

Outputs (`cmp-*.txt`): the double FFTs differ from `7757972` by at most
4.7e-15 of the signal's RMS, rounding only; 97 points is bit-identical to
`7757972` again.

FFTW sweep, 286 double lengths, best of two passes (`a53-double-{1,2}.csv`),
against the sixth round's sweep:

| lengths | median vs FFTW, sixth round | now | behind, sixth round | now |
|---|---:|---:|---:|---:|
| 2-199 | 1.06 | 1.08 | 24 | 20 |
| 200-16383 | 1.14 | 1.18 | 34 | 28 |
| 16384 up | 1.98 | 2.00 | 0 | 0 |
| all | 1.22 | 1.24 | 58 | 48 |

The two sweeps ran in different sessions, so some lengths that looked slower
were retimed against a `4a39530` build, alternating, five passes each
(`a53-retime-4a39530-vs-new.csv`, `x86-retime-4a39530-vs-new.csv`).
Most were noise: 13312, 3072, 3584, 6561, 13122 and 65521 in double, and
2048, 13122, 21504 and 23040 in float, all 0.99-1.07x by median, and all ten
x86 lengths, which ran 0.99-1.02x. Three moved by a small, steady amount, with
no change in the code they run:

- 35-point float, 0.92x, spread 1.00. Fewer instructions than before, but
  L1 instruction-cache refills rose from 0.3M to 18M over the run. In this
  tool FFTW's code is hot in the same process, and the library's grown code
  now maps onto the same cache sets.
- 2-point double, 0.97x: the same instruction count, 1.5% more cycles.
- 343-point double, 0.98x: 5% fewer instructions, the same cycles.

The same effect shows in the harness as 1% at `fft_240` and
`zc63_correlate`: identical instruction counts in every version, and more
instruction-cache refills (240: 0.2 to 3.7 a call). Where functions land
in a user's binary depends on that binary, so these were not tuned for.
10000 and 10752 points in double (0.89-0.93x, but with 1.12-1.26x spread)
take the same route, with the same scalar passes, in both builds.

### Still behind in double on the A53

20 lengths below 200 (27 0.74x, 32 0.73x, 30 0.80x, 36 0.79x; the primes 97
and 101 0.58-0.62x) and 28 from 200 to 16383 (251 0.79x, 300 0.76x, 686
0.82x, 6561 0.80x, 12250 0.77x, 13312 0.74x). The short ones run the NEON
two-pass, direct and short kernels, which still hold one complex value per
register.

## Eighth round: cross-correlation against FFTW, pocketfft, liquid-dsp, SciPy and NumPy (2026-12-16)

`<sig/fft/correlate.hpp>` is new in this round (see
[FFT, fast convolution & correlation](fft_and_transforms.md)). It was measured
with `sigcpp-xcorr-vs-ref` (`tools/xcorr_vs_ref.cpp`) against:

- **FFTW 3.3.10**, MEASURE plans, the faster of two layouts for each case:
  one transform of a fast length (5-smooth and power of two tried) or
  overlap-save blocks of every power of two from 2 ny; plans made outside the
  timing, as a user who keeps them would.
- **pocketfft** (SciPy's FFT engine, header-only, C++): SciPy's method, a
  full correlation of `next_fast_len(nx + ny - 1)` cut to the lags asked for.
- **liquid-dsp 1.7.0** `dotprod`, one call per lag, where every lag has the
  same length (`valid`, float only).
- **SciPy 1.16.3 / NumPy 2.3.5** on x86 only (`tools/xcorr_scipy.py`): the
  fastest of `scipy.signal.correlate` with `method="auto"` and `"fft"`, and
  `numpy.correlate`. Their times include Python's call overhead, a few µs,
  which is part of using them; the board has no Python.

Cases (100 per sample type, 400 in all): `full` and autocorrelation from 8 to
524288 samples; `maxlag`, ±16 and ±256 lags of 4096, 65536 and 1M-sample
inputs; `valid` and `ref` (y's spectrum kept between calls), x of 4096, 65536
and 1M samples against y of 4 to 2048. Each is the best of five batches of
10 ms, sigcpp and the references alternating; every output is checked against
FFTW in double before it is timed. One core: `taskset -c 2`; the A53 in
`sigcpp-bench-mode` (performance governor, 2.016 GHz).

### Choosing the method

The plan predicts the time of direct sums, one transform and overlap-save
blocks from a model with eight constants per sample type and target, fitted
(`tools/xcorr_fit.py`) to `sigcpp-xcorr-vs-ref --tune`, which times every
method at 105 cases a type. Against the faster of the two methods measured
at each case, the fitted choice's worst cost (`*-tune.csv`):

| target | f32 | cf32 | f64 | cf64 | before fitting |
|---|---:|---:|---:|---:|---:|
| x86 AVX2 | 1.01 | 1.09 | 1.04 | 1.17 | 1.28-1.87 |
| x86 SSE4.1 | 1.28 | 1.08 | 1.17 | 1.10 | 1.24-2.42 |
| x86 scalar | 1.03 | 1.10 | 1.28 | 1.10 | 1.27-3.51 |
| Cortex-A53 | 1.15 | 1.18 | 1.08 | 1.13 | 1.65-1.89 |

The worst picks are autocorrelations of 12 to 48 samples (under 4 µs on the
A53) and ±32 lags of 16384 samples, where the two methods are within a few
percent of each other. AVX-512 could not be measured here and uses the AVX2
constants.

### x86 (Core Ultra 7 155H)

Speedup is the fastest reference's time over sigcpp's (`x86-report.md`, from
`x86-cmp.csv` and `x86-scipy.csv`):

| type | kind | cases | speedup vs best C/C++ ref: geomean | min | max | vs best of SciPy/NumPy: geomean | min |
|---|---|---|---|---|---|---|---|
| f32r | full | 17 | 1.28x | 1.00x | 2.75x | 6.3x | 3.2x |
| f32r | auto | 17 | 1.15x | 0.98x | 1.98x | 8.3x | 4.7x |
| f32r | maxlag | 6 | 1.96x | 1.06x | 4.00x | 12.0x | 6.2x |
| f32r | valid | 30 | 2.04x | 1.04x | 11.92x | 8.0x | 4.5x |
| f32r | ref | 30 | 2.03x | 1.03x | 11.88x | 8.7x | 4.6x |
| f32c | full | 17 | 1.32x | 1.17x | 2.11x | 9.3x | 3.4x |
| f32c | auto | 17 | 1.25x | 1.06x | 2.10x | 13.9x | 5.2x |
| f32c | maxlag | 6 | 1.79x | 0.98x | 3.55x | 14.9x | 8.1x |
| f32c | valid | 30 | 1.71x | 1.16x | 4.89x | 14.9x | 8.2x |
| f32c | ref | 30 | 1.68x | 1.13x | 4.68x | 16.3x | 8.4x |
| f64r | full | 17 | 1.10x | 0.81x | 2.25x | 4.7x | 2.1x |
| f64r | auto | 17 | 1.01x | 0.77x | 1.58x | 6.5x | 3.1x |
| f64r | maxlag | 6 | 1.60x | 0.82x | 3.90x | 9.9x | 5.0x |
| f64r | valid | 30 | 1.55x | 0.89x | 6.37x | 5.1x | 2.1x |
| f64r | ref | 30 | 1.54x | 0.88x | 6.37x | 5.3x | 2.1x |
| f64c | full | 17 | 1.07x | 0.83x | 1.31x | 4.2x | 1.6x |
| f64c | auto | 17 | 1.09x | 0.91x | 1.29x | 6.6x | 2.6x |
| f64c | maxlag | 6 | 1.61x | 0.90x | 5.03x | 7.6x | 3.9x |
| f64c | valid | 30 | 1.43x | 1.04x | 3.10x | 5.8x | 3.4x |
| f64c | ref | 30 | 1.44x | 1.00x | 3.19x | 6.2x | 3.5x |

sigcpp is behind the fastest reference in 52 of 400 cases: two float cases at
0.98x (real autocorrelation of 524288 samples, complex ±256 lags of 1M), and
50 in double, all on the FFT path, at 0.77-0.99x (real autocorrelation and
full correlation from 256 samples up, overlap-save of 65536 and 1M samples).
Examples:

| case | sigcpp | FFTW | pocketfft | liquid | SciPy/NumPy |
|---|---:|---:|---:|---:|---:|
| f32 valid, 1M x 8 | 0.31 ms direct | 1.92 ms | 18.4 ms | 3.67 ms | 1.39 ms |
| f32 valid, 1M x 512 | 2.12 ms blocks 8192 | 2.39 ms | 18.6 ms | 201 ms | 29.5 ms |
| cf32 valid, 65536 x 128 | 115 µs blocks 1024 | 177 µs | 1.22 ms | 8.20 ms | 1.75 ms |
| f32 ±16 lags, 1M x 1M | 2.02 ms direct | 7.95 ms | 39.6 ms | | 54.9 ms |
| cf32 full, 65536 | 854 µs | 1003 µs | 4.68 ms | | |
| f64 full, 524288 | 16.9 ms | **13.7 ms** | 25.6 ms | | 35.8 ms |

### Cortex-A53 (UNO Q)

Speedup over the fastest reference (`a53-report.md`, from `a53-cmp.csv`; no
SciPy on the board):

| type | kind | cases | speedup vs best C/C++ ref: geomean | min | max |
|---|---|---|---|---|---|
| f32r | full | 17 | 2.04x | 1.35x | 3.27x |
| f32r | auto | 17 | 2.01x | 1.02x | 3.87x |
| f32r | maxlag | 6 | 2.75x | 1.20x | 11.51x |
| f32r | valid | 30 | 2.30x | 1.32x | 6.39x |
| f32r | ref | 30 | 2.30x | 1.34x | 6.44x |
| f32c | full | 17 | 2.19x | 1.51x | 3.47x |
| f32c | auto | 17 | 2.17x | 1.42x | 3.52x |
| f32c | maxlag | 6 | 2.92x | 1.60x | 8.76x |
| f32c | valid | 30 | 2.26x | 1.39x | 4.86x |
| f32c | ref | 30 | 2.26x | 1.42x | 4.73x |
| f64r | full | 17 | 1.59x | 0.78x | 3.53x |
| f64r | auto | 17 | 1.46x | 0.57x | 3.83x |
| f64r | maxlag | 6 | 2.56x | 1.26x | 8.75x |
| f64r | valid | 30 | 1.45x | 0.93x | 4.95x |
| f64r | ref | 30 | 1.45x | 0.91x | 4.75x |
| f64c | full | 17 | 1.70x | 1.14x | 2.79x |
| f64c | auto | 17 | 1.65x | 0.83x | 3.07x |
| f64c | maxlag | 6 | 2.28x | 1.27x | 5.28x |
| f64c | valid | 30 | 1.32x | 0.86x | 2.69x |
| f64c | ref | 30 | 1.35x | 0.97x | 2.82x |

Examples, at 2.016 GHz:

| case | sigcpp | FFTW | pocketfft | liquid |
|---|---:|---:|---:|---:|
| f32 valid, 1M x 8 | 6.27 ms direct | 34.6 ms | 451 ms | 27.6 ms |
| f32 valid, 1M x 512 | 41.6 ms blocks 4096 | 57.8 ms | 447 ms | 463 ms |
| cf32 valid, 65536 x 128 | 3.15 ms blocks 1024 | 5.82 ms | 35.3 ms | 23.7 ms |
| f32 ±16 lags, 1M x 1M | 37.9 ms direct | 436 ms | 1245 ms | |
| cf32 full, 65536 | 31.7 ms | 118 ms | 85.1 ms | |
| f64 full, 524288 | 253 ms | 892 ms | 1077 ms | |
| cf64 valid, 4096 x 512 | 0.707 ms | **0.605 ms** | 0.907 ms | |

sigcpp is behind the fastest reference, always FFTW, in 27 of 400 cases, all
double (19 real, 8 complex), down from 38 in the first run. Every float case
is ahead (1.02-11.5x). Of the 27:

- 21 are overlap-save or single-transform cases of 4096 samples and up at
  0.86-1.00x, most 0.93-0.97x, nearly all in FFTW's own layout, so the
  transform. The exception and the worst of them, complex 4096 x 512 at
  0.86x, takes one 4096-point transform where FFTW's blocks of 1024 win.
- 6 are correlations of 8 to 128 samples (0.57-0.99x). The A53's short
  double FFTs are behind FFTW (sixth and seventh rounds), and direct sums of
  8 samples take 470-610 ns against FFTW's 400-540.

The worst, a 32-sample real autocorrelation at 0.57x (2917 ns against
1656), did not repeat: three reruns of the real double cases, in quiet mode
the same way, gave 1947-1948 ns for it against FFTW's 1650-1663
(`a53-rerun-f64r-small.txt`), 0.85x, close to the 1974 ns of the first
comparison. At a few microseconds a single case moves by that much between
runs; the table above keeps the run as measured.

### What changed during the round

The first full comparison (`*-cmp-before-fixes.csv`) found two things in
sigcpp's own code, fixed before the runs above:

- **Float error over long sums.** A direct lag summed its products in one
  running float total, so ±16 lags of 1M-sample inputs were 2.0e-5 of the
  peak off (FFTW: 3.2e-7). The kernel now sums 512 products at a time and
  adds the chunks: 1.0e-6 for real, 1.1e-6 for complex, at 0-13% more time
  on the longest sums (complex ±16 lags of 1M samples 4.07 to 4.59 ms, still
  3.1x the fastest reference). A test fails without the chunks.
- **Double spectra multiplied through `__muldc3`.** `std::complex<double>`'s
  operator* calls the library's NaN-handling routine unless a user builds with
  `-ffast-math`; the double cross-spectrum, reference product and GCC-PHAT
  loops now spell the product out. x86 double cases behind FFTW: 74 to 50.

### What remains: real double FFTs

The double cases still behind take the same transform lengths and layouts as
FFTW (`fftw_how` in the CSV), so the difference is the transform.
`rfft_double_vs_fftw.cpp` times sigcpp's real double FFT against FFTW's
MEASURE r2c and c2r plans, and the half-length complex FFT inside it
(`x86-rfft-double-split.csv`):

- forward 0.74-0.97x and inverse 0.71-1.02x of FFTW from 256 points up;
- from 131072 points up the half-length complex FFT alone takes as long as
  sigcpp's whole real transform, and longer than FFTW's: the long double
  complex FFT gap listed in the fifth round;
- from 512 to 4096 points the separate pass that unpacks the half-length
  result is 20-30% of the time; FFTW folds it into its last butterflies.

A first run of this split showed a much larger unpacking cost in the inverse
at 32768 points and up; the rerun on an idle core did not, so that is not
claimed. The scalar odd-radix Stockham stages (radix 3 to 13) also still
call `__muldc3` in double. These are FFT-core work, for every user of
`rfft_plan_t<double>`, and are left for their own round.

## Ninth round: the FFT core in double, the real-FFT twist and the long x86 transform (2026-12-16)

The eighth round left the correlation module behind FFTW only where it runs
a double FFT, and traced that to the FFT itself. This round works on the
transform; every user of `fft_plan_t` and `rfft_plan_t` gets it. Files:
[docs/evidence/2026-12-16d](evidence/2026-12-16d).

What changed:

- **No `__muldc3` / `__mulsc3` left.** The scalar Stockham stages (radix 3 to
  13, every target's fallback and the A53's double odd radices) and three
  products in `convolve.hpp` multiplied through `std::complex`'s operator*,
  which calls the library's NaN-handling routine. `libsigcpp.a` had about 1260
  calls to them; it has none.
- **The real FFT's twist is a dispatched SIMD kernel**
  (`src/simd/rfft_kernels.hpp`). It pairs bin k with m - k by loading the
  mirrored vector and reversing its lanes. It replaces a header loop that ran
  scalar under the user's flags. On NEON, float takes a planar version
  (`vld2q`/`vst2q`): the interleaved one ran up to 19% behind the old loop
  forward on the A53, because GCC had auto-vectorised that loop
  (`a53-twist-run1..3`, which also tried scalar). Half-lengths up to 16 keep
  the inline loop: through the kernel, 16 points took 17.6 ns against 13.5.
- **The four-step route's data movement is vectorised**
  (`src/simd/fourstep_kernels.hpp`): K x K register transposes, and the
  twiddle multiply between the passes. The first version walked the long
  side in its inner loop and ran 1M points 1.7x slower than the scalar
  copies; the loop order now follows the shape.
- **Long double transforms on AVX2 take a column pass**
  (`src/simd/fft_colpass_simd.hpp`). From 240000 points the whole-array
  passes spill L2, and x86 had no four-step route: it lost 2-3x there in
  earlier rounds, because one plan call per column cost more than the cache
  saved. The column pass runs the two-pass codelets (4-19, 23 points) with
  adjacent columns in the lanes, so it gathers nothing and stores straight
  into rows. It builds twiddles per group of 8 columns from tables of a few
  KB. The rows, padded 8 elements apart, then run as contiguous
  transforms. The padding took the pass at 16 x 65536 from 2.0 to 1.6 ms.
  Prefetching, streaming stores and a staging buffer each made it slower
  (`x86-colpass-parts.txt`). The column length was chosen from a scan of
  every codelet split at every sweep length from 150000
  (`x86-colpass-scan*.csv`, `colpass_scan.cpp`). SSE4.1 gained nothing
  there (`x86-sse41-colpass-scan.csv`) and keeps its routes, as does float
  (not measured).
- `sigcpp-fft-vs-fftw --real` times `rfft_plan_t` against FFTW's r2c and
  c2r MEASURE plans. The c2r reference is the faster of `PRESERVE_INPUT` and
  the default plan, which destroys its input; for the default plan the input
  is copied back before each call and that copy's time is subtracted.

Method: `sigcpp-fft-vs-fftw` over its whole length list (286 complex
lengths, 223 even real ones, both directions), built from the committed tree
(`5b656aa`) and from this one with the same flags. Best of five batches of
10 ms, one core (`taskset -c 2`). Each build sweeps every length in turn, so
a single length can differ by up to 10% between two sweeps of one binary.
The 30 cases that looked slowest were rerun three times with the two builds
alternating (`x86-rerun-slowest.txt`, `a53-rerun-cf64-6075.txt`); every one
came out level or faster at the median (0.965-1.20x).

### x86 (Core Ultra 7 155H, AVX2)

Speedup is the committed build's time over this one's (geomean, min-max);
"behind" counts lengths more than 3% slower than FFTW
(`x86-{double,doublereal,float,floatreal}-{base,new}.csv`):

| transform | < 1000 | 1000 - 100000 | 100000 - 240000 | from 240000 | behind FFTW: before -> after | worst vs FFTW after |
|---|---:|---:|---:|---:|---:|---:|
| complex double | 0.96 | 0.96 | 1.00 | **1.35** (1.00-1.65) | 73 -> 64 | 0.74 (205800) |
| real double, fwd + inv | 1.13 | 1.08 | 1.01 | 1.15 | fwd 121 -> 71, inv 144 -> 58 | 0.58 (8, inverse) |
| complex float | 0.99 | 0.99 | 1.02 | 0.97 | 12 -> 11 | 0.63 (716800) |
| real float, fwd + inv | **1.37** | **1.44** | **1.24** | 1.12 | fwd 35 -> 9, inv 21 -> 4 | 0.63 (12, inverse) |

The complex float and short complex double paths did not change. Their
0.96-0.99 is the sweep-to-sweep spread described above: the reruns of their
slowest cases (2 to 65521 points in double; 864, 1183, 2500, 317520-917504
in float) came out 0.965-1.10x. The long-length float worst cases differ
between sweeps (716800 at 0.63 here, 860160 at 0.79 before).

### Cortex-A53 (Uno Q, 2.016 GHz, quiet mode)

`a53-final-*.csv`. The full test suite passes in all four modes (vector,
decimation in time, scalar double, scalar target; 163 test cases each,
`a53-final-tests.txt`).

- Real float inverse: 1.15-1.31x from 64 to 16384 points (512: 4.19 to
  3.30 us); forward level (0.96-1.10x, 30000 at 0.90).
- Real double: inverse 0.98-1.08x (most 1.02-1.08); forward 0.92-1.05x,
  with 64 points 1-8% slower in each of this round's four runs (774 to 839
  ns in the last) and 4096 0.94x.
- Complex float: 1.18-1.19x at 524288 and 1M, 1.14x at 18750 (the
  vectorised four-step moves), level elsewhere.
- Complex double: 1.00-1.04x (18750 0.996x). 6075 measured 0.80x once; in five alternating
  reruns both builds took 434-485 us (`a53-rerun-cf64-6075.txt`).

### What remains

Double precision is still short of the library's parity requirement on x86:
64 complex lengths more than 3% behind FFTW (most at 0.83-0.97; 205800,
337500, 430080, 716800 and 917504 at 0.74-0.89), and 71 real lengths
forward and 58 inverse. Not done this round:

- folding the twist into the half-length transform's last pass, as FFTW does;
- spectra left in transform order for convolution and correlation (no
  transpose or digit reversal on the way out and back);
- the column pass in float on x86, unmeasured;
- a second column level for 1M-class lengths, so that the rows fit in L1/L2
  rather than L2/L3: at 16 x 57344, row transforms are 3.4 of the 5.2 ms
  row pass (`x86-colpass-parts.txt`).

## Method

- **One harness, three libraries.** `tools/evidence/evidence.cpp` is compiled
  unchanged against each version. `build.sh` exports each commit with
  `git archive` and builds its library with that commit's own CMake, the same
  settings for all three. The harness is built with the flags of a user's
  CMake Release build: `-O3 -DNDEBUG -std=gnu++23`, plus `-mcpu=cortex-a53` for
  the board. It is not built with the library's private `-ffp-contract=off`,
  so header code is compiled as a user's would be.
- **Steady state.** Each mode runs on the same seeded input in every version.
  Stateful blocks (loops, filters) keep their state between calls, as in a
  stream. One process per round, mode and version: 0.1 s of warm-up, then five
  50 ms batches, each reported as ns per item. An item is a sample, a symbol or
  an FFT point.
- **Interleaving.** Every round runs every mode on every version, the versions
  in a new random order for each mode, so a drift in clock or temperature hits
  all three alike. A round's value is the median of its five batches. The
  figure reported is the median over 7 rounds. "Spread" is the furthest round
  from that median. A speedup's range compares the worst round of one version
  with the best of the other.
- **x86:** Intel Core Ultra 7 155H, P-core 2, `powersave` governor with
  turbo; the clock cannot be pinned without root, which is why the rounds are
  interleaved. GCC 15.
- **Cortex-A53:** Arduino UNO Q, core 2, `performance` governor at 2016 MHz
  with services stopped (`sigcpp-bench-mode`). It stayed at 2016 MHz and
  33–39 °C through every round (`env-a53.txt`). GCC 14 cross, static.
- **Outputs.** `evidence dump` writes each mode's output after three calls on
  fresh objects. `compare.py` reports whether the outputs are identical, how
  many values differ, and the largest difference relative to the old output's
  RMS.
- **Counters (A53 only).** `survey.sh` runs each mode for about 3M items under
  `perf stat` and subtracts a zero-call run, which leaves only the measured
  calls. On the x86 machine `perf_event_paranoid` is 4, so there are no
  counters there and the x86 analysis rests on timings.
- **Not shown.** Pipelines that stream from DRAM, other compilers, other x86
  cores. The chains section of `sigcpp-bench-ref` covers the first; its x86
  output from the same night is in the raw data.

## Cortex-A53

ns per item, lower is better (`raw-a53.txt`).

| mode | 04ef71d ns/item | 88c06c6 ns/item | 1a51332 ns/item | spread 1a51332 | 88c06c6->1a51332 | 04ef71d->1a51332 | rounds |
|---|---|---|---|---|---|---|---|
| agc | 92.248 | 92.230 | 41.040 | ±0.1% | 2.25x [2.24-2.25] | 2.25x [2.24-2.26] | 7 |
| cconjmul_1k | 3.289 | 3.309 | 2.352 | ±6.6% | 1.41x [1.30-1.44] | 1.40x [1.30-1.59] | 7 |
| cma_11 | 273.711 | 163.057 | 163.106 | ±0.3% | 1.00x [1.00-1.00] (no change) | 1.68x [1.67-1.69] | 7 |
| cmagsq_1k | 2.110 | 2.110 | 1.617 | ±0.4% | 1.31x [1.30-1.31] | 1.31x [1.30-1.31] | 7 |
| cmul_16k | 3.441 | 3.520 | 2.705 | ±5.5% | 1.30x [1.20-1.36] | 1.27x [1.20-1.41] | 7 |
| cmul_1k | 3.297 | 3.320 | 2.381 | ±13.7% | 1.39x [1.20-1.54] | 1.38x [1.17-1.43] | 7 |
| costas_qpsk | 77.080 | 77.083 | 77.079 | ±1.7% | 1.00x [0.98-1.03] (no change) | 1.00x [0.98-1.01] (no change) | 7 |
| cscale_1k | 2.370 | 2.369 | 1.502 | ±0.0% | 1.58x [1.58-1.62] | 1.58x [1.58-1.63] | 7 |
| dot_cc_1k | 2.498 | 2.498 | 2.010 | ±0.6% | 1.24x [1.23-1.33] | 1.24x [1.24-1.25] | 7 |
| dot_cf_1k | 1.752 | 1.751 | 1.508 | ±0.9% | 1.16x [1.15-1.16] | 1.16x [1.15-1.16] | 7 |
| dot_conj_1k | 2.509 | 2.497 | 2.019 | ±6.2% | 1.24x [1.16-1.24] | 1.24x [1.17-1.31] | 7 |
| fft_4096 | 24.231 | 23.039 | 22.694 | ±2.8% | 1.02x [0.98-1.19] (no change) | 1.07x [1.01-1.09] | 7 |
| fft_65536 | 137.419 | 100.515 | 116.908 | ±13.8% | 0.86x [0.85-1.18] (no change) | 1.18x [1.09-1.46] | 7 |
| fm_modulate | 17.249 | 9.177 | 9.178 | ±0.1% | 1.00x [1.00-1.00] (no change) | 1.88x [1.88-1.88] | 7 |
| gardner | 37.584 | 37.583 | 37.586 | ±0.1% | 1.00x [1.00-1.00] (no change) | 1.00x [1.00-1.00] (no change) | 7 |
| iir_sos6 | 50.395 | 24.467 | 24.464 | ±0.2% | 1.00x [1.00-1.01] (no change) | 2.06x [2.05-2.06] | 7 |
| qam16_hard | 26.422 | 11.389 | 11.393 | ±0.1% | 1.00x [1.00-1.00] (no change) | 2.32x [2.32-2.32] | 7 |
| qam16_llr8 | 18.491 | 18.480 | 17.614 | ±0.2% | 1.05x [1.05-1.05] | 1.05x [1.05-1.05] | 7 |
| qam64_hard | 28.427 | 11.489 | 11.485 | ±0.2% | 1.00x [1.00-1.00] (no change) | 2.48x [2.47-2.48] | 7 |
| qam64_llr8 | 61.552 | 61.555 | 35.161 | ±0.1% | 1.75x [1.75-1.75] | 1.75x [1.75-1.75] | 7 |
| resamp_3_2 | 100.172 | 60.761 | 60.724 | ±1.0% | 1.00x [0.99-1.01] (no change) | 1.65x [1.63-1.66] | 7 |
| resamp_3_4 | 50.427 | 30.413 | 30.430 | ±0.2% | 1.00x [1.00-1.00] (no change) | 1.66x [1.65-1.66] | 7 |
| resamp_arb_x1p5 | 127.357 | 95.659 | 95.986 | ±0.6% | 1.00x [0.99-1.00] (no change) | 1.33x [1.32-1.34] | 7 |
| window_1k | 2.003 | 2.002 | 1.689 | ±3.3% | 1.19x [1.15-1.20] | 1.19x [1.15-1.20] | 7 |
| zc63_correlate | 363.846 | 64.034 | 63.071 | ±2.4% | 1.02x [0.99-1.02] (no change) | 5.77x [5.63-5.78] | 7 |

`fft_65536` spreads ±14% in this table because the same binary runs at one of
two speeds depending on the process: about 101 ns a point in two launches out
of three and 118 ns in the third, steady within a process. Both `88c06c6` and
`1a51332` show this. The 64k transform's 1 MB of buffers misses L2 (0.84 L2
refills a point in the counters below), and a physically indexed L2 makes its
conflict misses depend on where the process's pages land. That is the likely
cause; it was not isolated. Thirty interleaved launches per version (`raw-a53-fft64k.txt`):

| mode | 04ef71d ns/item | 88c06c6 ns/item | 1a51332 ns/item | spread 1a51332 | 88c06c6->1a51332 | 04ef71d->1a51332 | rounds |
|---|---|---|---|---|---|---|---|
| fft_65536 | 146.175 | 102.392 | 101.669 | ±18.5% | 1.01x [0.83-1.20] (no change) | 1.44x [1.07-1.71] | 30 |

## x86-64

ns per item (`raw-x86.txt`). The harness is built without `-march`, as a
default user build: the dispatched kernels run AVX2, header code SSE2.

| mode | 04ef71d ns/item | 88c06c6 ns/item | 1a51332 ns/item | spread 1a51332 | 88c06c6->1a51332 | 04ef71d->1a51332 | rounds |
|---|---|---|---|---|---|---|---|
| agc | 29.350 | 29.400 | 7.105 | ±1.3% | 4.14x [4.04-4.18] | 4.13x [4.06-4.20] | 7 |
| cconjmul_1k | 0.139 | 0.138 | 0.140 | ±1.5% | 0.99x [0.97-1.03] (no change) | 1.00x [0.97-1.02] (no change) | 7 |
| cma_11 | 41.492 | 26.178 | 26.229 | ±2.1% | 1.00x [0.97-1.01] (no change) | 1.58x [1.54-1.60] | 7 |
| cmagsq_1k | 0.098 | 0.097 | 0.098 | ±0.9% | 1.00x [0.98-1.02] (no change) | 1.00x [0.99-1.02] (no change) | 7 |
| cmul_16k | 0.184 | 0.182 | 0.185 | ±1.4% | 0.98x [0.97-1.01] (no change) | 1.00x [0.98-1.02] (no change) | 7 |
| cmul_1k | 0.145 | 0.147 | 0.147 | ±2.0% | 1.00x [0.97-1.02] (no change) | 0.99x [0.96-1.01] (no change) | 7 |
| costas_qpsk | 23.937 | 23.905 | 23.980 | ±0.5% | 1.00x [0.99-1.02] (no change) | 1.00x [0.99-1.01] (no change) | 7 |
| cscale_1k | 0.069 | 0.070 | 0.070 | ±0.7% | 1.00x [0.98-1.01] (no change) | 1.00x [0.98-1.01] (no change) | 7 |
| dot_cc_1k | 0.146 | 0.146 | 0.146 | ±1.5% | 1.00x [0.97-1.03] (no change) | 1.00x [0.98-1.03] (no change) | 7 |
| dot_cf_1k | 0.116 | 0.116 | 0.116 | ±1.0% | 1.00x [0.99-1.01] (no change) | 1.00x [0.99-1.02] (no change) | 7 |
| dot_conj_1k | 0.146 | 0.146 | 0.150 | ±2.3% | 0.97x [0.94-1.00] | 0.97x [0.94-0.99] | 7 |
| fft_4096 | 0.775 | 0.768 | 0.773 | ±2.5% | 0.99x [0.96-1.04] (no change) | 1.00x [0.98-1.05] (no change) | 7 |
| fft_65536 | 1.398 | 1.400 | 1.394 | ±3.3% | 1.00x [0.96-1.03] (no change) | 1.00x [0.95-1.02] (no change) | 7 |
| fm_modulate | 1.275 | 1.273 | 1.270 | ±1.3% | 1.00x [0.98-1.02] (no change) | 1.00x [0.98-1.02] (no change) | 7 |
| gardner | 17.070 | 17.134 | 17.101 | ±1.9% | 1.00x [0.98-1.03] (no change) | 1.00x [0.98-1.02] (no change) | 7 |
| iir_sos6 | 5.513 | 5.109 | 5.125 | ±1.0% | 1.00x [0.99-1.00] (no change) | 1.08x [1.06-1.10] | 7 |
| qam16_hard | 2.469 | 0.813 | 0.817 | ±1.4% | 0.99x [0.98-1.02] (no change) | 3.02x [3.00-3.09] | 7 |
| qam16_llr8 | 4.392 | 4.387 | 4.030 | ±0.9% | 1.09x [1.07-1.11] | 1.09x [1.08-1.11] | 7 |
| qam64_hard | 2.692 | 0.826 | 0.826 | ±1.5% | 1.00x [0.98-1.03] (no change) | 3.26x [3.19-3.31] | 7 |
| qam64_llr8 | 10.534 | 10.615 | 4.888 | ±2.2% | 2.17x [2.10-2.21] | 2.16x [2.10-2.20] | 7 |
| resamp_3_2 | 10.632 | 6.387 | 5.002 | ±2.1% | 1.28x [1.24-1.32] | 2.13x [2.07-2.16] | 7 |
| resamp_3_4 | 5.329 | 3.168 | 2.496 | ±2.5% | 1.27x [1.23-1.30] | 2.14x [2.06-2.17] | 7 |
| resamp_arb_x1p5 | 12.327 | 12.288 | 9.754 | ±0.7% | 1.26x [1.25-1.29] | 1.26x [1.25-1.30] | 7 |
| window_1k | 0.086 | 0.086 | 0.087 | ±1.2% | 1.00x [0.97-1.02] (no change) | 0.99x [0.98-1.11] (no change) | 7 |
| zc63_correlate | 23.395 | 4.060 | 4.046 | ±1.4% | 1.00x [0.98-1.03] (no change) | 5.78x [5.63-5.97] | 7 |

## Output

Each version's output after three calls on fresh objects, against
`04ef71d`'s. Modes not listed are bit-identical (`cmp-*.txt` has every mode).

| mode | target | values | differ | largest difference / RMS | why |
|---|---|---:|---:|---:|---|
| agc | A53 | 32768 | 9616 | 2.86e-07 | loop measures level as input power plus log2 gain; own exp2/log2 |
| cma_11 | A53 | 32768 | 24042 | 5.91e-07 | complex products written out in real arithmetic |
| dot_cc_1k | A53 | 2 | 2 | 2.39e-06 | two accumulator pairs: another summation order |
| dot_cf_1k | A53 | 2 | 2 | 4.55e-07 | two accumulator pairs |
| dot_conj_1k | A53 | 2 | 2 | 4.26e-07 | two accumulator pairs |
| iir_sos6 | A53 | 32768 | 25327 | 1.05e-06 | skewed cascade; GCC fuses multiply-adds differently in this user-flag build (bit-identical under -ffp-contract=off, which its test checks) |
| resamp_3_2 | A53 | 49152 | 29504 | 4.98e-07 | two-output kernels (NEON 88c06c6, AVX2 1a51332) |
| resamp_3_4 | A53 | 24576 | 15381 | 5.85e-07 | same |
| resamp_arb_x1p5 | A53 | 49024 | 24710 | 4.98e-07 | same |
| agc | x86 | 32768 | 10009 | 2.86e-07 | loop measures level as input power plus log2 gain; own exp2/log2 |
| cma_11 | x86 | 32768 | 24033 | 7.88e-07 | complex products written out in real arithmetic |
| resamp_3_2 | x86 | 49152 | 28636 | 4.98e-07 | two-output kernels (NEON 88c06c6, AVX2 1a51332) |
| resamp_3_4 | x86 | 24576 | 14850 | 4.39e-07 | same |
| resamp_arb_x1p5 | x86 | 49024 | 26674 | 4.98e-07 | same |

## Against independent libraries

`sigcpp-bench-ref` compares against FFTW, liquid-dsp, pocketfft and turbofec
and checks that both implementations agree before it reports a time. Its
complete output for `1a51332` from the same night is in the raw data:
`benchref-a53.log` (UNO Q, all sections), `benchref-x86-*.txt` (with turbofec).
Each of its figures is one run's best of five, so single rows move by a few
percent between runs: the A53's 16-QAM soft demod read 1162 µs one night and
1215 the next on code an interleaved test measures as equal.

Where sigcpp is behind or level on these machines:

| block | sigcpp | reference | ratio |
|---|---:|---:|---:|
| x86 FFT 1024 | 0.651 µs | FFTW MEASURE 0.610 | 0.94× |
| x86 FFT 240 | 0.137 µs | FFTW MEASURE 0.127 | 0.93× |
| A53 FFT 1024, 240, 2016 | | FFTW ESTIMATE | 0.98× each (ahead of MEASURE) |

Everything else in both runs is ahead of its reference.

## Where the remaining time goes

Cortex-A53 counters per item for `1a51332` (`survey-a53.txt`; 2016 MHz; the
counter runs are separate from the timing runs, so throughput differs from the
tables above by a few percent):

| mode | cycles/item | instr/item | IPC | L1D refill/item | L2 refill/item | mispredicts/item | L1D access/item | M items/s at 2016 MHz |
|---|---|---|---|---|---|---|---|---|
| agc | 84.02 | 43.14 | 0.51 | 0.022 | 0.014 | 0.518 | 6.36 | 24.0 |
| cconjmul_1k | 4.22 | 2.84 | 0.67 | 0.000 | 0.000 | 0.002 | 2.52 | 477.4 |
| cma_11 | 329.83 | 267.53 | 0.81 | 0.045 | 0.026 | 0.112 | 85.14 | 6.1 |
| cmagsq_1k | 3.26 | 1.42 | 0.44 | 0.001 | 0.001 | 0.002 | 1.26 | 617.6 |
| cmul_16k | 6.20 | 3.15 | 0.51 | 0.035 | 0.001 | 0.002 | 2.66 | 325.4 |
| cmul_1k | 5.56 | 3.38 | 0.61 | 0.004 | 0.001 | 0.004 | 2.72 | 362.3 |
| costas_qpsk | 156.93 | 97.74 | 0.62 | 0.037 | 0.081 | 0.513 | 4.06 | 12.8 |
| cscale_1k | 1.82 | 1.62 | 0.89 | 0.000 | 0.000 | 0.000 | 1.26 | 1108.1 |
| dot_cc_1k | 3.53 | 2.18 | 0.62 | 0.002 | 0.001 | 0.000 | 1.96 | 570.8 |
| dot_cf_1k | 2.98 | 1.43 | 0.48 | 0.001 | 0.002 | 0.001 | 1.51 | 677.6 |
| dot_conj_1k | 4.55 | 2.73 | 0.60 | 0.002 | 0.002 | 0.003 | 2.16 | 443.2 |
| fft_4096 | 47.20 | 29.05 | 0.62 | 0.805 | 0.001 | 0.006 | 9.29 | 42.7 |
| fft_65536 | 225.04 | 42.12 | 0.19 | 2.343 | 0.837 | 0.010 | 13.92 | 9.0 |
| fm_modulate | 18.34 | 15.57 | 0.85 | 0.006 | 0.000 | 0.000 | 2.48 | 109.9 |
| gardner | 74.78 | 63.55 | 0.85 | 0.016 | 0.000 | 0.036 | 22.38 | 27.0 |
| iir_sos6 | 49.86 | 30.32 | 0.61 | 0.030 | 0.003 | 0.002 | 2.13 | 40.4 |
| qam16_hard | 21.79 | 13.36 | 0.61 | 0.021 | 0.002 | 0.034 | 7.57 | 92.5 |
| qam16_llr8 | 34.74 | 30.91 | 0.89 | 0.016 | 0.000 | 0.036 | 4.24 | 58.0 |
| qam64_hard | 22.69 | 13.62 | 0.60 | 0.026 | 0.002 | 0.036 | 7.80 | 88.8 |
| qam64_llr8 | 70.94 | 70.78 | 1.00 | 0.031 | 0.001 | 0.038 | 10.69 | 28.4 |
| resamp_3_2 | 123.42 | 113.10 | 0.92 | 0.074 | 0.010 | 0.019 | 60.56 | 16.3 |
| resamp_3_4 | 60.81 | 56.00 | 0.92 | 0.051 | 0.000 | 0.007 | 30.08 | 33.2 |
| resamp_arb_x1p5 | 192.38 | 153.56 | 0.80 | 0.093 | 0.014 | 0.015 | 87.25 | 10.5 |
| window_1k | 1.95 | 1.28 | 0.66 | 0.000 | 0.000 | 0.000 | 1.78 | 1033.3 |
| zc63_correlate | 127.90 | 93.84 | 0.73 | 0.124 | 0.000 | 0.044 | 33.39 | 15.8 |

Ranked by what the counters point to and what a fix would plausibly buy:

1. **Done in the second round above** (1.5-1.8×). **FFT beyond L2 (A53).** `fft_65536` runs at IPC 0.19 with 0.84 L2 refills
   and 2.3 L1 refills a point: it waits on DRAM. In cache, 4096 points cost
   47 cycles a point. At 65536 the transform does a third more work per point
   and takes 225. A transform blocked to fit L2 (four-step/six-step with
   transposes) addresses this. The process-to-process difference above is
   worth 17% on its own; if page placement is its cause, as it appears to be,
   huge pages or buffers laid out against L2 set conflicts would remove it.
   Plausible: 1.3–2×.
2. **Done in the second round above** (A53 1.94×, x86 1.76×). **CMA equalizer (both).** 330 cycles and 268 instructions a sample at 11
   taps: the evaluation and the tap update are scalar. Each sample's update
   depends on the previous one, but within a sample all 11 taps are
   independent, so both loops vectorize across taps. Plausible: 1.5–2.5×.
3. **Done in the third round** (x86 1.42-1.46×, A53 1.12-1.13×). **x86 rational resampler scheduler.** The AVX2 kernel alone takes 1.8 ns an
   output (`al` probe), the whole resampler 3.35 ns: the per-output scheduling
   (where each window starts, which arm) is about 45% and is a serial chain.
   For a rational ratio the schedule repeats every `interp` outputs and can be
   generated from a table. Plausible: 1.3–1.5× at 16 taps.
4. **Done in the third and fourth rounds**: 1024 on x86 level with FFTW, 240 ahead on both machines and 1024 ahead on the A53; 2016 on the A53 is level, see the fourth round. **x86 FFT at 1024 and 240.** `sigcpp-tune-headroom` finds the planner
   already picks the fastest route the library has at these lengths (gap
   1.00×), so beating FFTW there needs a new kernel, not a planner change.
   About 6%.
5. **Mispredicted decisions in two loops (A53).** The per-sample AGC and the
   QPSK Costas loop both mispredict about 0.5 branches a sample: GCC turned
   the attack/decay choice and the sign decisions into branches, and on noise
   they go either way. On an 8-cycle penalty that is about 4 cycles of AGC's
   84 and of Costas' 157: 5% and 3%.
6. **Serial loops (both).** Beyond that, Costas (157 cycles a sample), Gardner
   (75), the AGC (84) and the arbitrary resampler's interpolated taps are
   dependency chains: each sample needs the previous one's result. Faster
   means a shorter chain, which reorders floating-point arithmetic and changes
   results, so it was not done without a decision on that.
7. **64-QAM soft demod (both).** Now compute-bound at IPC 1.00 and 71
   instructions a symbol. Going lower means a closed form for Gray-coded PAM,
   which no longer reproduces the current LLRs bit for bit.
8. **Partly done in the third round** (the scalar tail: A53 1.16×, x86 1.15×; the copies, tried inline, did not get faster). **LDPC (A53, from a profile of the decoder):** 61% in the layer kernel,
   whose 802.11 lift of 27 leaves 3 of every 27 rows to a scalar tail, and 12%
   in the copies that rotate the layer. Padding rows to a multiple of 4 and
   rotating by index rather than copying would recover part of that. Plausible:
   1.1–1.2×.
9. **Resampler inner loop (A53).** Measured last night: a 128-bit load does not
   dual-issue with NEON arithmetic on this core, so the 16-tap loop costs its
   loads plus its FMAs. Alignment makes no difference. What is left is the
   per-output setup and reduction; a version specialised for fixed tap counts
   could take 30–40% off the kernel.

The "plausible" figures are estimates from the counts above, not
measurements.
