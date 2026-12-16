# Stability and production readiness

What is tested, on what, what each part of the library promises, and which parts may still change. If you are deciding whether to ship sigcpp, read this page first. It claims nothing that has not been run.

## Versioning

The version is in `include/sig/core/version.hpp` (`sig::VERSION`, `SIG_VERSION_MAJOR/MINOR/PATCH`); the CMake project and the shared library's SONAME read it from there. The [changelog](../CHANGELOG.md) lists every release.

* **Before 1.0**, a minor release (0.x.0) may break source compatibility. Every break is listed in the changelog with what to change. Where possible a break is a compile error at the old call site, not a silent change of meaning. A patch release (0.x.y) never breaks source compatibility.
* **From 1.0**, [semantic versioning](https://semver.org) applies.
* **ABI**: none is promised before 1.0. The shared library's SONAME is `MAJOR.MINOR` while the major is 0, so a program built against 0.2 will not load 0.3 by mistake. Most of the library is templates in headers, so rebuild against the version you ship.

## Stable and evolving areas

| area | status | what that means |
|---|---|---|
| core types, buffers, errors, `create` | stable | changes only with a changelog entry |
| math, windows, NCO | stable | |
| FFT, RFFT, fast convolution | stable | |
| correlation and delay estimation (`sig/fft/correlate.hpp`) | evolving | new in 0.2; the planner's time model is refitted as targets are measured |
| spectral analysis | stable | |
| filters and multirate | stable | |
| modems and synchronization | stable | |
| FEC and framing | stable | |
| file I/O (raw IQ, WAV, SigMF) | stable | |
| SIMD primitives in `sig::simd` | evolving | kernels are added and their signatures follow the blocks that use them |
| pipes (`sig/pipe`) | evolving | the stage contract is settled; tile sizing, flush/preroll, `tee_stage`, profiling and buffered pipes are new in 0.2 |
| runtime (`sig/runtime`: channels, tags, flowgraph) | evolving | scheduling, worker pools and the node API may change |

"Stable" here means the API changes only when the changelog says so, with a migration note. It does not mean frozen: 0.2 renamed and retyped parts of every stable area to make them consistent with each other.

## What is tested, and on what

| | tested | how |
|---|---|---|
| GCC 15.2, Linux x86-64 | yes | full build at `-Wall -Wextra -Wpedantic` with no warnings, all tests |
| Clang 21.1 with libstdc++ 15 | yes | full build with no warnings, all tests on scalar, SSE4.1 and AVX2 |
| x86-64 scalar, SSE4.1, AVX2 | yes | the whole test suite under each, forced with `SIGCPP_FORCE_ARCH` |
| x86-64 AVX-512 | compiles | not run: the test machine has no AVX-512 |
| AArch64 NEON | yes, emulated | cross-built with GCC, the whole suite run under QEMU user mode |
| freestanding, `-fno-exceptions -fno-rtti` | yes | a gate program built with both flags (`noexcept_freestanding_gate`) |
| Debug with assertions | yes | the whole suite |
| GCC 14, Clang with libc++, macOS (Apple silicon), MSVC | in CI, not yet required | CI builds and tests each; they report without failing the run until they pass |
| GCC 13, Clang 17–20 | no | the [requirements](getting_started.md#requirements) list what should work |
| macOS, Windows | no | the ring buffer and file I/O have code for them; it has not been compiled |
| install, then `find_package(sigcpp)` from another project | yes | `tests/install_consumer`, in CI |
| real ARM hardware | no | NEON timings in [benchmarks](benchmarks.md) are not yet measured on hardware |

QEMU checks that the NEON kernels compute the right answers. It says nothing about their speed.

[CI](../.github/workflows/ci.yml) repeats the GCC rows on every push and pull request: the whole suite on the scalar, SSE4.1 and AVX2 targets and on the best one the runner has, under AddressSanitizer and UBSan, and on NEON and scalar AArch64 under QEMU, with warnings as errors. When a runner offers AVX-512 that target runs too, but runners are not guaranteed to have it, so AVX-512 stays "compiles" above. CI does not track performance: shared runners vary too much from run to run for a threshold to mean anything.

### How results are checked

* **Every SIMD kernel against the scalar one**, on prime and unaligned sizes, by running the suite under each ISA.
* **Golden vectors** in `tests/vectors/`, checked by every `make test` with no reference library installed: turbofec's LTE turbo encoder on all 188 block sizes, its rate matcher at every redundancy version from heavy puncturing to repetition, and noisy frames that its decoder recovers. The 802.11 and CCSDS scrambler sequences are checked against the sequences printed in the standards. Inputs come from `std::mt19937_64`, whose output the C++ standard fixes, so they are the same everywhere.
* **Reference libraries** (`SIGCPP_BENCH_REFERENCE=ON`): every block with a counterpart in FFTW, pocketfft, liquid-dsp or turbofec is checked for agreement before it is timed. See [Benchmarks](benchmarks.md).
* **Known-answer tests** throughout: filter responses, constellation LLRs, CRC check values, BER curves against theory.

The DVB and ITU-T O.150 presets are checked against independent models of their standards' generators (those standards print no sequence), and the O.150 ones also against the run lengths O.150 specifies.

## Guarantees

**Allocation.** `configure()`, `create()` and constructors may allocate (hosted builds). `process()`, `step()`, `forward()`, `inverse()`, `decode()` and the other per-sample and per-block calls do not, with these exceptions: flowgraph construction (`add_*`, `start`) allocates, and so do file readers when opened. The tests check this with an allocation guard around the hot calls.

**Exceptions.** None are thrown. Errors are returned as `sig::result_t<T>` (`std::expected<T, sig::error_e>`). Every per-block call is `noexcept`. The library builds and runs with `-fno-exceptions -fno-rtti`.

**Construction.** `sig::create<T>(args...)` returns the block only if `configure(args...)` accepted the settings, and the error otherwise. The constructors that take settings remain, for `constexpr` and static use. They cannot return an error, so they make it visible where they can: settings a `constexpr` or `constinit` object's constructor rejects stop compilation, and in a build with assertions (no `NDEBUG`) they assert. In a release build the block exists and reports `valid() == false`. Use `create`, or check what `configure` returns, wherever settings come from outside the program.

**Validation.** `configure()` rejects settings it cannot honour (`error_e::invalid_argument`, `error_e::out_of_range`) instead of clamping them. Per-block calls check their arguments only as far as memory safety needs: a span too small for the output gives a short write, reported in the returned count, or an error, never an overrun.

**Streams.** Blocks that keep 1:1 return the number of samples processed. Blocks that change the rate or work in groups return `sig::io_count_t {consumed, produced}` and keep any partial group as state, so the output does not depend on how the input is split into calls. The tests check it by running the same input in different chunkings against one call.

**Threads.** A block object is not thread-safe: one thread at a time. A `const fft_plan_t` may be shared between threads if each passes its own scratch. Channels are single-producer, single- or multi-consumer and lock-free. Flowgraph workers synchronise through the channels.

**Real time.** No per-block call takes a lock, makes a system call or allocates. The flowgraph's idle workers sleep on a condition variable, which is a system call, but only when they have nothing to do.

**Numerics.** Results match across ISAs to rounding, not bit for bit: SIMD kernels sum in a different order. The library builds with `-ffp-contract=off`: a multiply-add is fused only where the code asks for one, so GCC and Clang produce the same results. Fixed-point and integer paths (int16 turbo, Viterbi, CRCs, scramblers, packed bits) are exact and match across ISAs.

## Known limitations

* The pipe runs a stage only when its tiles allow; a stage of your own that takes no input while it has room to write stalls the chain. A Debug build asserts on it.
* `channel_t` cannot be moved: it is shared between threads by address. Build it in place.
* The flowgraph is a fixed graph: nodes cannot be added while it runs.
* The turbo code is LTE's (TS 36.212) only.
