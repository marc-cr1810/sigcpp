# FFT, fast convolution & correlation

Header: `<sig/fft.hpp>` (or individual headers under `<sig/fft/...>`).

Unlike FFTW, `sigcpp` uses **zero global planner state**. Plans can be constructed concurrently on any thread without locks, and executing a plan performs **zero heap allocations**.

## Normalization modes (`sig::fft_norm_e`)

All FFT classes accept an optional `sig::fft_norm_e` parameter:

* `sig::fft_norm_e::backward` *(default)* — forward transform is unscaled; inverse transform divides by $N$, so **`inverse(forward(x)) == x`** out of the box.
* `sig::fft_norm_e::none` — both forward and inverse transforms are unscaled.
* `sig::fft_norm_e::ortho` — both forward and inverse divide by $\sqrt{N}$ (unitary / Parseval energy-preserving).

---

## Compile-time fixed-size FFT (`sig::static_fft_t<T, N>`)

For power-of-two sizes known at compile time, `static_fft_t<T, N>` requires **zero heap memory** and can even execute inside `constexpr` expressions. It runs the same algorithm, tables and SIMD kernels as a power-of-two `fft_plan_t`, so the two give the same results:

```cpp
#include <sig/fft.hpp>

// First-pass destinations and stage twiddles live in .rodata:
constexpr sig::static_fft_t<float, 256> FFT_256;

sig::static_buffer_t<std::complex<float>, 256> time_iq;
sig::static_buffer_t<std::complex<float>, 256> freq_bins;

// Out-of-place or in-place (pass the same span twice); 0 scratch, thread-safe `const`:
FFT_256.forward(time_iq.span(), freq_bins.span());
FFT_256.inverse(freq_bins.span(), time_iq.span());
```

---

## Arbitrary-length complex FFT (`sig::fft_plan_t<T>`)

`fft_plan_t<T>` handles **any length $N \ge 1$**, automatically selecting the fastest exact algorithm at `configure(n)`:

0. **Short lengths (most up to 60 points)** have a kernel of their own (`sig/fft/fft_small.hpp`): one straight-line function per length, generated at compile time as a mixed-radix decimation in time unrolled down to the butterflies, every twiddle a constant and every value in a register from the first load to the last store. On AVX2, AVX-512 and NEON a register holds two complex values: the first pass pairs adjacent sub-transforms, the last pairs adjacent outputs. They cover every length from 2 to 22, every multiple of 4 to 60, and 25, 27, 33, 39 and twice each odd one (to 54); the scalar target and SSE4.1 have scalar kernels for 2 to 24 except 19 and 23. Double precision has the same sets, two complex values per register on AVX2 and AVX-512 and one on SSE4.1 and NEON. The plan looks its kernel up once and calls it directly for as long as the active target is the one it came from (`sig::simd::arch_epoch()`). A short transform's cost is then mostly the call: 2 points take about 7 cycles, 16 points 29.
1. **Two passes of codelets (64 to 768 points, when $N = N_1 N_2$ with both from 4 to 19 or 23, e.g. `64`, `77`, `120`, `240`, `512`)**: the structure FFTW picks for these lengths. The first pass runs an $N_1$-point codelet down each column of the input and multiplies by the twiddles; the second runs an $N_2$-point codelet along each row into natural order. The codelets are the short kernels' generator run lane by lane, one transform per lane, so a pass does as many transforms at once as a register holds, and every value stays in a register from load to store. Seventeen common splits (those of 64, 72, 80, 96, 120, 128, 144, 160, 192, 240, 256, 320, 384, 400, 512, 640 and 768 points) are compiled with both lengths fixed, which removes the address arithmetic of run-time strides; 320 to 768 use 20-, 32- and 64-point codelets that no other split has (`src/simd/fft_twopass_simd.hpp`).
2. **Direct DFT (lengths up to 100 with a prime factor above 13 and no split above, e.g. primes `23` to `97`, `51` = 3 · 17, and in double `46` = 2 · 23)**: a matrix-vector product with the inputs paired, $x_j \pm x_{N-j}$, so that about $(N/2)^2 / W$ multiply-adds on $W$-lane registers compute every output (`src/simd/fft_direct_simd.hpp`).
3. **Decimation in time ($N$ divisible by 4, other prime factors up to 97 — e.g. `1024`, `1200`, `1536`, `3840` for LTE / 5G NR / 48 kHz audio, or `4352` = 17 · 256)**: a digit-reversing radix-4 or radix-8 first pass, the odd-radix stages, then radix-8 stages with one radix-4 stage when the factors of two do not divide into threes. Twiddles are stored pre-duplicated for interleaved complex vectors, and past 16384 points the stages that fit run block by block in cache. Powers of two need no scratch; other lengths need $N$ elements, used only in place. On AVX2 a 1024-point forward transform takes ~1.1 µs (~930 MSPS) and a 1200-point one ~1.6 µs. The algorithm is in `sig/fft/fft_dit.hpp`.
4. **Other factorable lengths (odd or twice odd, e.g. `243`, `1183`, `1890`, `1615` = 5 · 17 · 19)**: auto-sorting Stockham stages of radix 2, 3, 5, 7, 9, 11 and 13, with pairs of 3s run as one radix-9 stage from 28 points up. The first stage vectorizes across butterfly groups, the rest along the sub-transform, with the last vector overlapping the one before rather than leaving columns to scalar code. One kernel serves every target, NEON included (`src/simd/fft_stockham_simd.hpp`).
5. **Any other length (e.g. primes `101`, `1009`)**: exact modular-$(2N)$ Bluestein chirp-z, a cyclic convolution over the shortest length $M \ge 2N - 1$ that path 3 runs with radices up to 7, with SIMD chirp multiplication.

**Long lengths.** Once the passes over the whole array spill the cache, paths 3 and 4 hand over to a split $N = N_1 N_2$: column transforms, a twiddle multiply, then row transforms written out transposed. On the Cortex-A53 that starts from 64-448 KB depending on the length's factors, with blocks of 8 columns gathered and transformed one plan call each. On AVX2 and AVX-512 in double it starts from 240000 points, and $N_1$ is a codelet length (16, 12, 18, 15, 8, ...): the column pass then runs the codelet on adjacent columns in the lanes of each register, as path 1's first pass does, so nothing is gathered, and builds its twiddles per group of 8 columns from tables of a few KB rather than one as large as the data. The rows are then contiguous transforms that fit in L2. Both need a little over $N$ elements of scratch (`staged_scratch_size()`) and run path 3 or 4 instead when a caller gives less.

**Prime factors from 17 to 97.** Both paths 3 and 4 run each such prime as one stage of a butterfly that takes its radix at run time: the symmetric odd-radix butterfly, $O(P^2)$ per $P$ points, on a table of cos/sin values precomputed per plan and read in order. Paths 3 and 4 take a length only when the rest of it is at least 4, so the stage always vectorizes. $N = P$, $2P$ and $3P$ up to 100 go to the direct DFT (path 2), except 17, 19, 34 and 38, which have short kernels (path 0); a prime above 97, and in float twice a prime from 23 to 47, stays on the Stockham stage or Bluestein, which measured faster there.

Against FFTW 3.3.10 (AVX2 build, `FFTW_MEASURE`) on a Core Ultra 7 155H, forward complex float, over 675 lengths from 2 to 1048576: level or faster at 657. The median length is 1.85x faster to 60 points, 2.1x from 61 to 1024 (primes to 97: 1.7–4.3x; 77: 2.3x; 512: 1.02x) and 1.5x to 20000; 72, 160, 240, 384, 640, 768 and 1024 points run at 0.89–0.96x, and non-power-of-two lengths from 92160 up at 0.72–0.94x. Double precision is level or faster at 489 of the 675 (primes to 97: 1.6–3x) and at 0.85–0.96x at most of the rest. [Benchmarks](benchmarks.md#1-blocks) has the tables; `tools/bench_ref.cpp` reproduces the comparison.

```cpp
// Works for 1024 (pow2), 1200 (LTE/5G mixed radix), or 1009 (prime Bluestein):
sig::fft_plan_t<float> plan(1200);

sig::aligned_buffer_t<std::complex<float>> x(1200);
sig::aligned_buffer_t<std::complex<float>> X(1200);

plan.forward(x.span(), X.span());
plan.inverse(X.span(), x.span()); // Reconstructs x
```

### Sharing a `const fft_plan_t` across worker threads

Power-of-two plans need zero scratch (`plan.scratch_size() == 0`), while other lengths use scratch storage. To share a single immutable `const fft_plan_t` concurrently across threads without locks, give each worker thread a scratch buffer of length `plan.scratch_size()`:

```cpp
const sig::fft_plan_t<float> shared_plan(1200);

// Inside each worker thread (allocated once when thread starts):
sig::aligned_buffer_t<std::complex<float>> thread_scratch(shared_plan.scratch_size());

// Lock-free, zero-allocation concurrent execution:
shared_plan.forward(in_span, out_span, thread_scratch.span());
```

### Buffers that are not 64-byte aligned

Any alignment works, but `out` matters: the decimation-in-time path uses it as its working buffer for every pass, so an output that is not 64-byte aligned slowed transforms by 15–40%. An input that is not aligned costs a few percent; it is read once.

A plan of 512 points or more now runs such a transform in aligned scratch and copies the result out once. That costs one copy instead of a misaligned load and store on every pass. Plans' own scratch includes the room, so `plan.forward(in, out)` stages on its own. With caller scratch (the shared `const` plan above), pass `plan.staged_scratch_size()` elements to get staging; `plan.scratch_size()` still works, without it. Results are bit for bit the same either way. Aligned buffers, `aligned_buffer_t` or `static_buffer_t`, remain the fast path.

---

## Real half-spectrum FFT (`sig::rfft_plan_t<T>`)

For real-valued inputs $x[n] \in \mathbb{R}$, conjugate symmetry makes negative frequency bins redundant. `rfft_plan_t<T>` transforms $N$ real samples into $\lfloor N/2 \rfloor + 1$ complex bins covering $[0, f_s / 2]$ (packing even lengths $N = 2M$ into an $M$-point complex transform at ~559 MSPS on AVX2):

```cpp
sig::rfft_plan_t<float> rfft(1024); // rfft.num_bins() == 513

sig::aligned_buffer_t<float> audio(1024);
sig::aligned_buffer_t<std::complex<float>> half_spec(rfft.num_bins());

rfft.forward(audio.span(), half_spec.span());
rfft.inverse(half_spec.span(), audio.span());
```

---

## FFT frequency & shift utilities (`<sig/fft/fft_util.hpp>`)

* `sig::next_fast_fft_size(n)` — smallest 5-smooth length $2^a 3^b 5^c \ge n$ (e.g., `next_fast_fft_size(1025) == 1080` rather than jumping all the way to `2048`).
* `sig::fft_shift(span)` / `sig::ifft_shift(span)` — zero-allocation DC-centering for both even and odd lengths (in-place or out-of-place).
* `sig::fft_freqs(out_span, sample_rate_hz, freq_order_e::centered)` & `sig::rfft_freqs(out_span, n_fft, sample_rate_hz)` — populate bin center frequencies in Hz.

---

## Streaming fast convolution (`sig::fast_convolver_t<SampleT>`)

For long FIR filters (~64 to 65,536+ taps), `fast_convolver_t` implements streaming **Overlap-Save** frequency-domain convolution in $\mathcal{O}(\log_2 N_{\text{fft}})$ operations per sample. It preserves seamless state across arbitrarily sized streaming input chunks with **zero runtime heap allocations**:

```cpp
#include <sig/fft/convolve.hpp>

// Precompute filter spectrum once at startup (works for float or std::complex<float>):
sig::fast_convolver_t<std::complex<float>> conv(fir_taps_span);

// Stream arbitrary-length SDR chunks seamlessly:
conv.process(rx_chunk_in, filtered_chunk_out);
```

It keeps `fir_t`'s streaming contract -- `process()` returns the count, `group_delay()` and `input_position()` match -- so the two are interchangeable, in a pipe or out of it. A call too short to be worth an FFT frame (about $2 N_{\text{fft}} \log_2 N_{\text{fft}} / M$ samples or fewer) is summed directly instead, so feeding it small chunks costs no more than a time-domain FIR.

For one-shot offline full linear convolution of length `a.size() + b.size() - 1`, use `sig::convolve_fft(a, b, out)`.

---

## Cross-correlation and autocorrelation (`sig::xcorr_plan_t<SampleT>`)

`<sig/fft/correlate.hpp>` (included by `<sig/fft.hpp>`) computes

$$r[k] = \sum_n x[n+k]\,\overline{y[n]}$$

the convention of NumPy, SciPy and MATLAB: a peak at lag $k > 0$ means x is y delayed by $k$ samples. Lags run from $-(n_y-1)$ to $n_x-1$; a lag outside that range is zero. Real and complex samples, float and double.

```cpp
#include <sig/fft.hpp>

// One-shot, like scipy.signal.correlate(x, y, mode): plans and allocates per call.
std::vector<float> r(sig::xcorr_lags(x.size(), y.size(), sig::xcorr_mode_e::full).count);
auto n = sig::xcorr<float>(x, y, r, sig::xcorr_mode_e::full);

// Reusable: configure once, then correlate() never allocates.
sig::xcorr_plan_t<std::complex<float>> plan(rx.size(), preamble.size(), sig::xcorr_mode_e::valid);
plan.set_reference(preamble);                 // transform y once
plan.correlate_ref(rx, out);                  // each block of received samples
auto peak = sig::xcorr_peak<std::complex<float>>(out, plan.lags().first);
// peak.lag, peak.delay (sub-sample), peak.magnitude, peak.value (its phase)
```

* **Lags.** `xcorr_mode_e::full` (every lag with overlap, $n_x+n_y-1$), `same` ($n_x$ outputs centred, as SciPy's `mode="same"`), `valid` (the shorter input wholly inside the longer: $|n_x-n_y|+1$), or any run of lags as `xcorr_lags_t{first, count}`; `xcorr_lags_within(L)` gives $-L \dots L$, as MATLAB's `xcorr(x, y, L)`.
* **Scaling** (`xcorr_scale_e`): `none`; `biased` ($1/\max(n_x,n_y)$); `unbiased` ($1/(\max(n_x,n_y)-|k|)$, as MATLAB); `coeff` ($1/\sqrt{E_x E_y}$, so an autocorrelation is 1 at lag 0); `local` (each lag divided by the root of the energies of x and y where they overlap at that lag: normalised cross-correlation, $|r| \le 1$, for template matching).
* **Autocorrelation.** `sig::autocorr(x, out, lags)`, or a plan from `configure_autocorr(n, lags)` called as `correlate(x, x, out)`: the FFT method then needs one transform fewer, and the planner knows it.
* **Method.** The plan predicts the time of three ways and takes the fastest: direct sums (one SIMD kernel call that computes every lag, vectorised across lags), one FFT product of the smallest length that holds every requested lag without wrap-around (for `valid` lags that is about $n_x$, not $n_x+n_y$), or overlap-save blocks when x is much longer than y. The time model is fitted per target (AVX2, SSE4.1, scalar, Cortex-A53) by `sigcpp-xcorr-vs-ref --tune` and `tools/xcorr_fit.py`; `method()`, `fft_size()`, `uses_blocks()` and `cost_terms()` show what it chose. `xcorr_method_e::direct` or `fft` forces one.
* **Accuracy.** The direct sums are exact to rounding at every lag. The FFT method's rounding is relative to the whole signals, about $\epsilon\sqrt{E_x E_y}$ at every lag; scalings that divide some lags by a small number (`unbiased` at the far lags, `local` where the overlap is short or quiet) enlarge it there by the same factor. Force the direct method, or keep to the valid lags, where those must be exact.

### Delay estimation (`sig::xcorr_peak`, `sig::gcc_phat_t<SampleT>`)

`xcorr_peak(r, first_lag)` returns the lag of the largest $|r|$, refined between samples by a parabola through its neighbours, with the magnitude and the complex value there (its phase is the carrier phase offset).

`gcc_phat_t` is the generalised cross-correlation with phase transform, for the time difference of arrival between two recordings of one source: every cross-spectrum bin is divided by its magnitude, so a coloured or reverberant source still gives one sharp peak.

```cpp
sig::gcc_phat_t<float> gcc(n, n, /*max_lag=*/200);
auto d = gcc.estimate(mic_a, mic_b);   // d->delay: samples by which mic_a lags mic_b
```

### Streaming matched filter (`sig::matched_filter_t<SampleT>`)

A `fast_convolver_t` with the reference reversed and conjugated: output $n$ is the correlation of the reference with the input samples ending at $n$, so a copy of the reference arriving at sample $s$ peaks at output $s + $ `latency()`. It streams with no allocation, like `fir_t`. For normalised preamble detection with a threshold, see `frame_correlator_t` in [Modems & sync](modems_and_sync.md).

Performance against FFTW, pocketfft (SciPy's FFT), SciPy, NumPy and liquid-dsp on both targets is in [Performance evidence](performance_evidence.md).

