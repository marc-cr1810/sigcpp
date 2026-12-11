# Core types, buffers & errors

Header: `<sig/core.hpp>` (or individual headers under `<sig/core/...>`).

## Error handling without exceptions

`sigcpp` never throws exceptions. Fallible configuration or buffer-size checks return `sig::result_t<T>`, an alias for `std::expected<T, sig::error_e>`:

```cpp
#include <sig/core/error.hpp>
#include <sig/fft.hpp>

sig::fft_plan_t<float> plan;
if (const auto res = plan.configure(1024); !res)
{
  // Inspect sig::to_string(res.error())
}
```

| `sig::error_e` value | Meaning |
| :--- | :--- |
| `ok` | Operation succeeded |
| `invalid_argument` | Parameter out of domain (e.g., overlap >= segment length, non-NOLA window) |
| `invalid_size` | Zero length or unconfigured plan/filter |
| `buffer_too_small` | Input, output, or scratch `std::span` is shorter than required |
| `out_of_memory` | Over-aligned heap allocation failed during `configure()` / `resize()` |
| `not_converged` | Iterative solver or FEC decoder did not converge within iteration cap |
| `numerical_singular` | Singular matrix or degenerate numerical condition |
| `unsupported_operation` | Requested mode is not supported |
| `overflow` | Arithmetic overflow |
| `io_error` | File or stream I/O failure |

Every `configure()` returns `result_t<void>` and rejects a setting it cannot honour rather than clamping it; the block then reports `valid() == false`, and a streaming block that is not valid processes nothing (`process()` returns 0, or an empty `io_count_t`). Constructors that take settings call `configure()` and keep the result in `valid()`.

### Checked construction (`sig::create`)

A constructor cannot return an error. `sig::create<T>(args...)` default-constructs a `T`, calls `configure(args...)`, and returns the block, or `configure`'s error:

```cpp
auto fir = sig::create<sig::fir_t<std::complex<float>, float>>(taps.span());
if (!fir) { return std::unexpected(fir.error()); }
fir->process(in, out);

// Blocks configured by a named member: pass the member.
auto dec = sig::create<&sig::turbo_decoder_t::configure_lte>(6144, sig::batch_e::enabled);
```

It works for every block with a `configure` returning `result_t<void>`, except `channel_t`, which cannot be moved. Use it wherever settings come from outside the program; the constructors remain for `constexpr` and static use. A constructor given settings its `configure()` rejects stops compilation in a `constexpr` object and asserts in a build with assertions; in a release build the block reports `valid() == false`.

### Named settings instead of booleans

Where a call used to take a bare `bool`, it takes an enum from `<sig/core/types.hpp>`, so a call site says what it chooses:

| enum | values | used by |
|---|---|---|
| `log_map_e` | `max_log`, `exact` | turbo `decode*`, `demodulate_llr` |
| `batch_e` | `disabled`, `enabled` | turbo and LDPC `configure` (batched int16 decoders) |
| `combine_e` | `overwrite`, `accumulate` | rate `dematch` (HARQ soft combining) |
| `interleave_dir_e` | `interleave`, `deinterleave` | `convolutional_interleaver_t` |
| `tap_gain_e` | `unity`, `as_given` | `fill_fir_lowpass`, FIR and polyphase interpolators |
| `freq_order_e` | `natural`, `centered` | `fft_freqs` |

## Stream counts (`sig::io_count_t`)

A streaming block that keeps the sample rate returns the number of samples it wrote, which is also the number it read. One that changes the rate, or works in whole groups, returns `sig::io_count_t { consumed, produced }` from `<sig/core/types.hpp>`: decimators, interpolators, resamplers, timing loops, the PFB channelizer and synthesizer, and pipes. It may stop early when `out` fills; `consumed` is where the next call resumes.

---

## Sample concepts & traits

Generic DSP blocks constrain template parameters with three C++20/23 concepts from `<sig/core/types.hpp>`:

* `sig::real_sample_c<T>` — `float` or `double` (cv-unqualified floating-point).
* `sig::complex_sample_c<T>` — `std::complex<float>` or `std::complex<double>`.
* `sig::sample_c<T>` — either `real_sample_c<T>` or `complex_sample_c<T>`.
* `sig::real_of_t<T>` — extracts the underlying scalar (`float` from `std::complex<float>` or `float`).
* `sig::complex_of_t<T>` — lifts scalar `T` to `std::complex<T>`.

---

## Fixed-point, SDR wire IQ, and soft-decision LLR types

### `sig::q15_t` and `sig::q31_t`

Signed Q1.15 (`int16_t`) and Q1.31 (`int32_t`) fractional fixed-point types with symmetric rounding and hardware-safe saturation:

```cpp
auto a = sig::q15_t::from_float(0.75f);
auto b = sig::q15_t::from_float(-1.0f);

// Safe against the classic -32768 * -32768 overflow: saturates to +32767 (+0.99997f).
auto prod = sig::q15_t::sat_mul(b, b);
float back = prod.to_float();
```

### Hardware SDR wire formats (`iq16_t`, `iq8_t`, `iqu8_t`)

* `sig::iq16_t` (`int16_t i, q`) — 16-bit signed interleaved IQ (`sc16` / `ci16` used by USRP, BladeRF, PlutoSDR).
* `sig::iq8_t` (`int8_t i, q`) — 8-bit signed interleaved IQ (`cs8` used by HackRF).
* `sig::iqu8_t` (`uint8_t i, q`) — 8-bit unsigned offset-binary IQ (`cu8` used by RTL-SDR, midpoint `127.5f`).

For bulk wire-speed conversions, use [`sig::simd::ci16_to_cf32`](simd_dispatch.md), `sig::simd::cf32_to_ci16`, and `sig::simd::cu8_to_cf32`.

### Soft-decision log-likelihood ratios (`sig::llr8_t`)

`llr8_t` stores an 8-bit quantized LLR symmetrically clamped to **`[-127, +127]`** (deliberately excluding `INT8_MIN = -128`):

* Positive values favour bit `0`; negative values favour bit `1` (`llr.hard_bit()`).
* Excluding `-128` makes unary negation (`-llr`) and SIMD sign-flip instructions (`pshufb`/`psignb`) algebraically closed without `-128` wrapping onto itself.
* `llr8_t::quantize(llr, scale)` saturates `llr * scale` to `[-127, +127]` and rounds half away from zero; a NaN gives `0`, an erasure. The block kernel `sig::simd::quantize_llr8` rounds half to even, so at exact halves the two differ by one.

```cpp
auto soft = sig::llr8_t::quantize(-3.2f, /*scale=*/16.0f);
uint8_t bit = soft.hard_bit(); // 1
auto flipped = -soft;          // always valid in [-127, +127]
auto combined = sig::llr8_t::sat_add(soft, sig::llr8_t{-100}); // saturates at -127
```

---

## SIMD-aligned buffers & delay lines (`<sig/core/buffer.hpp>`)

`std::vector<float>` only aligns to `alignof(float) == 4` bytes, whereas cache lines and AVX-512 registers are `64` bytes (`sig::SIMD_ALIGN_BYTES`).

### `sig::static_buffer_t<T, N>` (freestanding, zero-heap)

```cpp
sig::static_buffer_t<std::complex<float>, 256> frame;
frame.fill({0.0f, 0.0f});
std::span<std::complex<float>> view = frame.span();
```

### `sig::aligned_buffer_t<T>` (hosted, 64-byte aligned RAII)

Move-only buffer allocated once via C++17 over-aligned `operator new(..., std::align_val_t{64}, std::nothrow)` — never implicitly reallocates:

```cpp
sig::aligned_buffer_t<std::complex<float>> rx_buf(16384);
if (rx_buf.empty())
{
  // Handle allocation failure without exceptions
}
```

### `sig::mirrored_delay_t<T, Extent>`

Double-written circular history buffer supporting both compile-time (`Extent = N`, zero heap) and runtime (`Extent = std::dynamic_extent`) tap lengths. Each `push(x)` writes `x` at both `pos` and `pos + N`, so `window()` **always returns a single contiguous `std::span<const T>`** ordered from oldest (`[0]`) to newest (`[N - 1]`) with zero `memmove` and zero wrap-around branches inside SIMD FIR dot-products:

```cpp
// Stack-allocated 65-tap delay line (0 heap):
sig::mirrored_delay_t<std::complex<float>, 65> delay;
delay.push(sample);
auto history = delay.window(); // contiguous span<const complex<float>, 65>
```
