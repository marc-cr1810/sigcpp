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

1. **Power-of-two ($N = 2^k$)**: a bit-reversing radix-4 or radix-8 first pass, then radix-8 decimation-in-time stages, with one radix-4 stage when $k$ is not a multiple of three (`scratch_size() == 0`). Twiddles are stored pre-duplicated for interleaved complex vectors, and past 16384 points the stages that fit run block by block in cache. On AVX2 a 1024-point forward transform takes ~1.1 µs (~930 MSPS); against FFTW 3.3.10 with `FFTW_MEASURE` it is within 5–8% from 64 to 2048 points and level or faster from 4096 up (11% faster at 65536, ~25% at 262144). The algorithm is in `sig/fft/fft_pow2.hpp`.
2. **5-smooth composite ($N = 2^a 3^b 5^c$, e.g. `1200`, `1536`, `1920`, `3840` for LTE / 5G NR / 48 kHz audio)**: auto-sorting Stockham mixed-radix `{4, 5, 3, 2}` stages with planar leg twiddles and SIMD `fft_stockham_stage` (~200 MSPS at 1200-pt on AVX2).
3. **Arbitrary prime / general $N$ (e.g. `97`, `257`, `1009`)**: exact modular-$(2N)$ Bluestein Chirp-Z convolution with SIMD chirp multiplication.

```cpp
// Works for 1024 (pow2), 1200 (LTE/5G Stockham), or 1009 (prime Bluestein):
sig::fft_plan_t<float> plan(1200);

sig::aligned_buffer_t<std::complex<float>> x(1200);
sig::aligned_buffer_t<std::complex<float>> X(1200);

plan.forward(x.span(), X.span());
plan.inverse(X.span(), x.span()); // Reconstructs x
```

### Sharing a `const fft_plan_t` across worker threads

Power-of-two plans need zero scratch (`plan.scratch_size() == 0`), while Stockham and Bluestein plans use scratch storage. To share a single immutable `const fft_plan_t` concurrently across threads without locks, give each worker thread a scratch buffer of length `plan.scratch_size()`:

```cpp
const sig::fft_plan_t<float> shared_plan(1200);

// Inside each worker thread (allocated once when thread starts):
sig::aligned_buffer_t<std::complex<float>> thread_scratch(shared_plan.scratch_size());

// Lock-free, zero-allocation concurrent execution:
shared_plan.forward(in_span, out_span, thread_scratch.span());
```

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
* `sig::fft_freqs(out_span, sample_rate_hz, shifted)` & `sig::rfft_freqs(out_span, n_fft, sample_rate_hz)` — populate bin center frequencies in Hz.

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

For one-shot offline full linear convolution of length `a.size() + b.size() - 1`, use `sig::convolve_fft(a, b, out)`.
