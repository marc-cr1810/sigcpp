# FFT & fast convolution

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

0. **Short lengths (most up to 60 points)** have a kernel of their own (`sig/fft/fft_small.hpp`): one straight-line function per length, generated at compile time as a mixed-radix decimation in time unrolled down to the butterflies, every twiddle a constant and every value in a register from the first load to the last store. On AVX2, AVX-512 and NEON a register holds two complex values: the first pass pairs adjacent sub-transforms, the last pairs adjacent outputs. They cover every length from 2 to 22, every multiple of 4 to 60, and 25, 27, 33, 39 and twice each odd one (to 54); the scalar target and SSE4.1 have scalar kernels for 2 to 24 except 19 and 23, and double precision has the same set with one complex per SSE2 or NEON register. Elsewhere the paths below run. A short transform's cost is then mostly the call: 5 ns for 8 points, 12 ns for 16.
1. **Decimation in time ($N$ divisible by 4, other prime factors up to 97 — e.g. `1024`, `1200`, `1536`, `3840` for LTE / 5G NR / 48 kHz audio, or `4352` = 17 · 256)**: a digit-reversing radix-4 or radix-8 first pass, the odd-radix stages, then radix-8 stages with one radix-4 stage when the factors of two do not divide into threes. Twiddles are stored pre-duplicated for interleaved complex vectors, and past 16384 points the stages that fit run block by block in cache. Powers of two need no scratch; other lengths need $N$ elements, used only in place. On AVX2 a 1024-point forward transform takes ~1.1 µs (~930 MSPS) and a 1200-point one ~1.6 µs. The algorithm is in `sig/fft/fft_dit.hpp`.
2. **Other factorable lengths (odd or twice odd, e.g. `243`, `1183`, `1890`, `1615` = 5 · 17 · 19)**: auto-sorting Stockham stages of radix 2, 3, 5, 7, 9, 11 and 13, with pairs of 3s run as one radix-9 stage from 28 points up. The first stage vectorizes across butterfly groups, the rest along the sub-transform, with the last vector overlapping the one before rather than leaving columns to scalar code. One kernel serves every target, NEON included (`src/simd/fft_stockham_simd.hpp`).
3. **Any other length (e.g. primes `97`, `1009`)**: exact modular-$(2N)$ Bluestein chirp-z, a cyclic convolution over the shortest length $M \ge 2N - 1$ that path 1 runs with radices up to 7, with SIMD chirp multiplication.

**Prime factors from 17 to 97.** Both paths 1 and 2 run each such prime as one stage of a butterfly that takes its radix at run time: the symmetric odd-radix butterfly, $O(P^2)$ per $P$ points, on a table of cos/sin values precomputed per plan and read in order. Paths 1 and 2 take a length only when the rest of it is at least 4, so the stage always vectorizes. $N = P$, $2P$ and $3P$ would leave it to scalar code, which loses to Bluestein, and so does a prime above 97 on targets narrower than AVX2. Those go to path 3, except 17, 19, 34 and 38, which have short kernels (path 0).

Against FFTW 3.3.10 (AVX2 build, `FFTW_MEASURE`) on a Core Ultra 7 155H, forward complex float: 1.3–2.8x faster from 2 to 22 points and 1.1–3.2x on most lengths to 60 (8: 2.4x, 17: 2.2x, 34: 3.2x), with 39, 48 and 56 at 0.90–0.95x; within 5–10% from 64 to 2048 points and level or faster above for powers of two; 3–80% faster on most mixed-radix lengths that path 1 covers (1200, 1408, 1536, 2016, 3840); 1.3–3.3x faster on primes; 1.1–2.3x faster on odd and twice-odd lengths from 45 points up (1183: 2.2x); 2.1–4.6x faster on lengths with a prime factor from 17 to 97 (4352 = 17 · 256: 3.5x). `tools/bench_ref.cpp` reproduces the comparison.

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
