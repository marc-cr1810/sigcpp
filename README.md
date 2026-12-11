# sigcpp (`sig::`)

Modern **C++23** digital signal processing, spectral analysis, digital communications, and forward error correction (FEC) library under the **MIT License**.

## Core Design Goals

- **Permissive & zero-dependency**: MIT-licensed from the ground up, with native multi-ISA SIMD dispatch (`scalar`, `sse41`, `avx2`, `avx512`, `neon64`).
- **Zero-heap, `-fno-exceptions -fno-rtti` hot paths**: Every `step()` and `process()` entry point executes with zero dynamic allocations and touches no global mutable state. The one process-wide setting is the active SIMD target, chosen once at startup (or by `simd::select_arch()` / `SIGCPP_FORCE_ARCH`) and only read on the hot path.
- **Compile-time & runtime parity**: `constexpr` math, window functions, filter design, and fixed-extent buffers (`static_buffer_t`, `mirrored_delay_t<T, N>`) live in `.rodata`/stack for bare-metal/RT targets, alongside cache-line-aligned `aligned_buffer_t<T>` for hosted workloads.
- **Differential SIMD verification**: Every architecture target is compiled in its own isolated translation unit and tested against the scalar oracle across arbitrary unaligned/prime buffer lengths using **Catch2**.

## Documentation

Full user guides and API walkthroughs live under [`docs/`](docs/index.md):

- [Documentation Index](docs/index.md)
- [Getting Started & CMake Integration](docs/getting_started.md)
- [Core Types, Fixed-Point, LLR & Aligned Buffers](docs/core_and_types.md)
- [Math, Windows & Drift-Free 64-Bit NCO](docs/math_windows_nco.md)
- [Multi-ISA SIMD Dispatch & Vector Kernels](docs/simd_dispatch.md)
- [FFT, RFFT & Overlap-Save Fast Convolution](docs/fft_and_transforms.md)
- [Spectral Analysis (Welch PSD, STFT/ISTFT, Hilbert, Goertzel)](docs/spectral_analysis.md)
- [Filters & Multirate Processing (FIR/Remez/RRC, Polyphase Resamplers, IIR SOS, CIC, PFB Channelizer)](docs/filters_and_multirate.md)
- [Digital Modems & Synchronization (PSK/QAM Soft LLR, GFSK/MSK, Analog FM, CP-OFDM, AGC, PLL/Costas, Timing Sync, NLMS/CMA Equalizers, Frame Sync)](docs/modems_and_sync.md)
- [Forward Error Correction & Framing (CLMUL CRC, Scramblers, Interleavers, SIMD Viterbi, Reed-Solomon/BCH, BCJR Turbo, QC-LDPC, CA-SCL Polar)](docs/fec_and_framing.md)
- [Pipelines, Lock-Free Runtime & I/O (`operator|` Tiled Fusion, Double-Mapped VM Ring Buffers, Stream Tags, Flowgraphs, Raw IQ, WAV, SigMF)](docs/pipelines_and_io.md)
- [Stability & Production Readiness (Tested Platforms, Versioning, Guarantees)](docs/stability.md)
- [Benchmarks Against FFTW, pocketfft, liquid-dsp & turbofec (Blocks and Whole Chains)](docs/benchmarks.md)

## Building & Testing

```bash
make release
make test
make bench
```

To force a specific SIMD target at runtime (for debugging or cross-ISA benchmarking):

```bash
SIGCPP_FORCE_ARCH=scalar ./build/release/sigcpp-bench
SIGCPP_FORCE_ARCH=sse41  ./build/release/sigcpp-bench
SIGCPP_FORCE_ARCH=avx2   ./build/release/sigcpp-bench
```

To build for 64-bit ARM and run the tests under QEMU (needs `g++-aarch64-linux-gnu` and `qemu-user`):

```bash
cmake -S . -B build/arm -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/aarch64-linux-gnu.cmake
cmake --build build/arm
qemu-aarch64 -L /usr/aarch64-linux-gnu build/arm/sigcpp-tests
```

[CI](.github/workflows/ci.yml) runs all of this on every push: the suite on each x86 target, under AddressSanitizer and UBSan, and on NEON under QEMU, plus a project built against an installed copy.
