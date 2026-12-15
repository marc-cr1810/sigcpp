# SIMD dispatch & vector kernels

Headers: `<sig/simd/dispatch.hpp>`, `<sig/simd/kernels.hpp>`.

## Runtime CPU dispatch architecture

`sigcpp` compiles each instruction-set target (`scalar`, `sse41`, `avx2`, `avx512`, `neon64`) in an isolated translation unit with ISA flags scoped strictly to that file. That guarantees:

1. One binary runs portably across older and newer CPUs without risking `SIGILL` from leaked auto-vectorized instructions.
2. Indirect dispatch happens **once per `std::span` call** through a whole-buffer kernel table rather than per sample. Each target fills its table with designated initializers (`.fm_modulate_cf32 = avx2_fm_modulate_cf32`), and the library builds with `-Werror=missing-field-initializers`, so a kernel missing from one target is a compile error rather than a null pointer on that ISA.
3. On startup, `sigcpp` probes both CPUID feature bits and OS register-state save support (`XGETBV` for YMM/ZMM) and selects the widest supported target automatically.

### Environment & programmatic override

For differential testing, debugging, or benchmarking on a single machine, you can override the active target via environment variable:

```sh
SIGCPP_FORCE_ARCH=scalar ./my_app
SIGCPP_FORCE_ARCH=sse41  ./my_app
SIGCPP_FORCE_ARCH=avx2   ./my_app
```

A name the CPU cannot run (or the binary was built without) is ignored, and the best available target runs instead. The test suite fails in that case, so a CI job that forces a target cannot pass while testing a different one.

#### Double-precision FFTs on A53-class cores

On an in-order core with a 64-bit NEON datapath (Arm Cortex-A53 and A35, and
Qualcomm's A53-based Kryo "Silver" cores, recognised from MIDR_EL1 through
Linux sysfs), a 128-bit double operation costs as much as two scalar ones, so
one complex double per register gains nothing and pays for the swaps and sign
flips complex arithmetic needs. There the `neon64` target runs double-precision
decimation-in-time FFT passes in scalar code, unless a stage has a prime
radix of 11 or more. The Stockham stages (odd and twice-odd lengths) stay in
NEON but hold two complex values in a register pair, real parts in one
register and imaginary parts in the other, so a twiddle multiply needs no
lane shuffles. The two-pass, direct and short kernels stay as they are,
which win there. The planner's four-step thresholds follow the mode. `SIGCPP_NEON_F64` overrides the choice on
any NEON machine:

```sh
SIGCPP_NEON_F64=vector ./my_app   # every double FFT kernel in NEON
SIGCPP_NEON_F64=dit    ./my_app   # the A53 default above
SIGCPP_NEON_F64=scalar ./my_app   # every double kernel but Stockham scalar (for measurement)
```

It is read once, like `SIGCPP_FORCE_ARCH`. The modes differ in speed and, by
rounding, in their output; every mode passes the same tests.

Or inspect and switch targets programmatically:

```cpp
#include <sig/simd/dispatch.hpp>

auto current = sig::simd::active_arch();
for (const auto arch : sig::simd::supported_archs())
{
  sig::simd::select_arch(arch);
  // Run kernel or benchmark under `arch`
}
sig::simd::reset_arch(); // Restore fastest supported ISA
```

---

## Vector kernel reference (`sig::simd::*`)

All `sig::simd` functions accept arbitrary buffer lengths (handling non-multiple vector tails automatically) and perform **zero heap allocations**.

### Complex & real arithmetic

* `sig::simd::complex_mul(a, b, out)` — $a[k] \cdot b[k]$ (in-place allowed).
* `sig::simd::complex_conj_mul(a, b, out)` — $a[k] \cdot b[k]^*$ (cross-correlation, delay-and-multiply discriminators).
* `sig::simd::complex_mag_sq(in, out_f32)` — $\operatorname{Re}(x[k])^2 + \operatorname{Im}(x[k])^2$.
* `sig::simd::complex_scale(in, gain_f32, out)` — real scalar gain on complex IQ.
* `sig::simd::apply_window(in, window_f32, out)` — real taper applied to `float` or `std::complex<float>`.

### Dot products & signal energy

* `sig::simd::dot_product(a_f32, b_f32) -> float` — 4-way FMA unrolled real inner product.
* `sig::simd::dot_product(iq_cf32, taps_f32) -> std::complex<float>` — complex IQ convolved with real FIR taps (~5 GSPS on AVX2).
* `sig::simd::dot_product(a_cf32, b_cf32) -> std::complex<float>` — complex-by-complex inner product.
* `sig::simd::dot_conj_product(a_cf32, b_cf32) -> std::complex<float>` — Hermitian inner product $\sum_k a[k] b[k]^*$.
* `sig::simd::energy(span) -> float` — $\sum_k |x[k]|^2$ for real or complex spans.

### AoS $\leftrightarrow$ SoA shuffles & SDR wire conversions

* `sig::simd::deinterleave_iq(in_cf32, out_i, out_q)` — interleaved `cf32` $\rightarrow$ split planar `I` and `Q`.
* `sig::simd::interleave_iq(in_i, in_q, out_cf32)` — split planar `I` and `Q` $\rightarrow$ interleaved `cf32`.
* `sig::simd::ci16_to_cf32(in_iq16, out_cf32)` — 16-bit signed SDR ADC samples $\rightarrow$ normalized `[-1, +1)` complex float.
* `sig::simd::cf32_to_ci16(in_cf32, out_iq16)` — normalized complex float $\rightarrow$ saturating `iq16_t` DAC samples.
* `sig::simd::cu8_to_cf32(in_iqu8, out_cf32)` — 8-bit unsigned RTL-SDR samples $\rightarrow$ normalized `[-1, +1]` complex float.

### Soft-decision FEC primitives

* `sig::simd::quantize_llr8(llr_f32, scale, out_llr8)` — scales, rounds, and clamps soft LLRs into `[-127, +127]`.
* `sig::simd::llr8_sat_add(a_llr8, b_llr8, out_llr8)` — 16/32/64-way parallel saturating `llr8_t` addition clamped to `[-127, +127]`.
