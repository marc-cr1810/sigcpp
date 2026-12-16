# Getting started

## Requirements

* A **C++23** compiler:
  * **GCC 13+** (tested with GCC 15.2)
  * **Clang 17+** (Clang 21 checked)
  * **MSVC 19.38+** (Visual Studio 2022 17.8+), not yet built

  Only GCC 15.2 is built and tested in full; see [Stability](stability.md#what-is-tested-and-on-what) for what has been run where.
* **CMake 3.28** or newer.
* **Ninja** (recommended by the convenience `Makefile`, though any CMake generator works).
* Optional: **Catch2 v3.4+** for unit tests (automatically fetched via CMake `FetchContent` or picked up from `submodules/Catch2` if `SIGCPP_BUILD_TESTS=ON`).

The `sigcpp` library itself has **zero external dependencies**.

## Building from source

```sh
git clone https://github.com/your-org/sigcpp.git
cd sigcpp
make release      # configure + build Release in build/release
make test         # run Catch2 unit tests + -fno-exceptions -fno-rtti gate
make bench        # run multi-ISA throughput benchmarks
sudo make install # install headers, library, CMake config, and sigcpp.pc
```

Common `Makefile` overrides:

```sh
make debug
make PREFIX=$HOME/.local install
make CMAKE_ARGS="-DSIGCPP_BUILD_TESTS=OFF" release
make format
```

Or invoke CMake directly:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Consuming `sigcpp` in your project

### Option 1: Installed package (`find_package`)

After `cmake --install`, link against the imported `sig::sigcpp` target:

```cmake
find_package(sigcpp REQUIRED)
target_link_libraries(my_sdr_app PRIVATE sig::sigcpp)
```

### Option 2: In-tree (`add_subdirectory` or `FetchContent`)

```cmake
set(SIGCPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(SIGCPP_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(external/sigcpp)

target_link_libraries(my_sdr_app PRIVATE sig::sigcpp)
```

### Option 3: `pkg-config`

```sh
g++ -std=c++23 -O3 app.cpp $(pkg-config --cflags --libs sigcpp) -o app
```

## Header organization

You can include the entire library or only the subsystem you need:

| Header | Contents |
| :--- | :--- |
| `<sig/sig.hpp>` | Umbrella header including all available `sigcpp` modules |
| `<sig/core.hpp>` | Sample concepts, fixed-point/IQ/LLR types, buffers, math, windows, `nco_t`, and `sig::simd` |
| `<sig/fft.hpp>` | `static_fft_t`, `fft_plan_t`, `rfft_plan_t`, `fast_convolver_t`, `convolve_fft`, `fft_shift`, `xcorr_plan_t`, `xcorr`, `autocorr`, `xcorr_peak`, `gcc_phat_t`, `matched_filter_t` |
| `<sig/spectral.hpp>` | `welch_psd_t`, `stft_t`, `istft_t`, `hilbert_t`, `goertzel_t` |
| `<sig/filter.hpp>` | FIR/IIR designers (Kaiser, RRC, Remez, Butterworth, Chebyshev), `fir_t`, resamplers, CIC, PFB channelizer |
| `<sig/modem.hpp>` | Gray `psk_modem_t`, `qam_modem_t` (up to 4096-QAM, soft LLR/`llr8_t`), `dpsk_modem_t`, `gfsk_modulator_t`/`demodulator_t`, `ofdm_transceiver_t` |
| `<sig/sync.hpp>` | Log-domain `agc_t`, `pll_t`, `costas_loop_t`, Gardner & M&M symbol timing sync, `nlms_equalizer_t`, `cma_equalizer_t`, Barker/Gold/Zadoff-Chu `frame_correlator_t`, `channel_sim_t` |
| `<sig/fec.hpp>` | Bit-packers, `constexpr`/CLMUL `crc_t`, LFSR scramblers, Block/Forney/QPP interleavers, SIMD `viterbi_decoder_t`, Reed-Solomon & BCH, BCJR Turbo, Layered Min-Sum QC-LDPC, CA-SCL Polar |

## CMake configuration options

| Option | Default | Description |
| :--- | :--- | :--- |
| `SIGCPP_BUILD_TESTS` | `ON` | Build Catch2 unit tests and the `-fno-exceptions -fno-rtti` compile gate |
| `SIGCPP_BUILD_BENCHMARKS` | `ON` | Build the `sigcpp-bench` multi-ISA throughput benchmark executable |
| `SIGCPP_INSTALL` | `ON` | Generate CMake package export and `sigcpp.pc` installation rules |
