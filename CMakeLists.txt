cmake_minimum_required(VERSION 3.28)

# The version lives in one place, include/sig/core/version.hpp.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/include/sig/core/version.hpp" _sig_version_lines
     REGEX "^#define SIG_VERSION_(MAJOR|MINOR|PATCH) [0-9]+$")
foreach(_line IN LISTS _sig_version_lines)
  string(REGEX MATCH "SIG_VERSION_(MAJOR|MINOR|PATCH) ([0-9]+)" _ "${_line}")
  set(_sig_version_${CMAKE_MATCH_1} ${CMAKE_MATCH_2})
endforeach()

project(sigcpp
  VERSION      ${_sig_version_MAJOR}.${_sig_version_MINOR}.${_sig_version_PATCH}
  DESCRIPTION  "Modern C++23 DSP, spectral, communications, and FEC library"
  LANGUAGES    CXX C
)

set(CMAKE_CXX_STANDARD          23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS        OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# No C++20 modules here: skip CMake's module dependency scan, which costs a
# scan step per file and puts GCC-only flags in compile_commands.json.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(CheckCXXCompilerFlag)
include(CMakePackageConfigHelpers)
include(GNUInstallDirs)
include(FetchContent)

option(SIGCPP_BUILD_TESTS       "Build unit tests and freestanding/noexcept gates" ON)
option(SIGCPP_BUILD_BENCHMARKS  "Build throughput micro-benchmarks"                ON)
option(SIGCPP_INSTALL           "Generate CMake and pkg-config install rules"      ON)
# Off by default: it needs third-party libraries, and a fresh clone must
# configure without them.
option(SIGCPP_BENCH_REFERENCE   "Build the reference-library comparison benchmark"  OFF)

set(SIGCPP_PUBLIC_HEADERS
  include/sig/sig.hpp
  include/sig/core.hpp
  include/sig/fft.hpp
  include/sig/spectral.hpp
  include/sig/filter.hpp
  include/sig/modem.hpp
  include/sig/sync.hpp
  include/sig/fec.hpp
  include/sig/pipe.hpp
  include/sig/runtime.hpp
  include/sig/io.hpp
  include/sig/core/config.hpp
  include/sig/core/error.hpp
  include/sig/core/types.hpp
  include/sig/core/buffer.hpp
  include/sig/core/math.hpp
  include/sig/core/window.hpp
  include/sig/core/nco.hpp
  include/sig/core/sample_pos.hpp
  include/sig/core/create.hpp
  include/sig/core/version.hpp
  include/sig/simd/dispatch.hpp
  include/sig/simd/kernels.hpp
  include/sig/fft/fft_util.hpp
  include/sig/fft/fft_dit.hpp
  include/sig/fft/fft_small.hpp
  include/sig/fft/static_fft.hpp
  include/sig/fft/fft_plan.hpp
  include/sig/fft/rfft_plan.hpp
  include/sig/fft/convolve.hpp
  include/sig/spectral/hilbert.hpp
  include/sig/spectral/goertzel.hpp
  include/sig/spectral/stft.hpp
  include/sig/spectral/psd.hpp
  include/sig/filter/fir_design.hpp
  include/sig/filter/fir.hpp
  include/sig/filter/resampler.hpp
  include/sig/filter/iir.hpp
  include/sig/filter/channelizer.hpp
  include/sig/modem/constellation.hpp
  include/sig/modem/fsk.hpp
  include/sig/modem/ofdm.hpp
  include/sig/modem/fm.hpp
  include/sig/sync/agc.hpp
  include/sig/sync/pll.hpp
  include/sig/sync/timing.hpp
  include/sig/sync/equalizer.hpp
  include/sig/sync/frame_sync.hpp
  include/sig/sync/channel.hpp
  include/sig/fec/bits.hpp
  include/sig/fec/crc.hpp
  include/sig/fec/scrambler.hpp
  include/sig/fec/interleaver.hpp
  include/sig/fec/viterbi.hpp
  include/sig/fec/reed_solomon.hpp
  include/sig/fec/turbo.hpp
  include/sig/fec/ldpc.hpp
  include/sig/fec/polar.hpp
  include/sig/fec/rate_match.hpp
  include/sig/pipe/concepts.hpp
  include/sig/pipe/stages.hpp
  include/sig/pipe/chain.hpp
  include/sig/runtime/stream_tags.hpp
  include/sig/runtime/vm_ring_buffer.hpp
  include/sig/runtime/flowgraph.hpp
  include/sig/io/iq_file.hpp
  include/sig/io/wav.hpp
  include/sig/io/sigmf.hpp
)

set(SIGCPP_SOURCES
  src/simd/dispatch.cpp
  src/simd/target_scalar.cpp
)

set(SIGCPP_TARGET_DEFS "")

# Each SIMD target lives in its own translation unit with ISA flags scoped only
# to that file. That prevents the compiler from emitting wider instructions in
# generic code paths (which would fault with SIGILL on older CPUs at runtime).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|i[3-6]86)$")
  if(MSVC)
    list(APPEND SIGCPP_SOURCES
      src/simd/target_sse41.cpp
      src/simd/target_avx2.cpp
      src/simd/target_avx512.cpp
    )
    set_source_files_properties(src/simd/target_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/simd/target_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    list(APPEND SIGCPP_TARGET_DEFS SIG_HAVE_X86=1 SIG_HAVE_SSE41=1 SIG_HAVE_AVX2=1 SIG_HAVE_AVX512=1)
  else()
    list(APPEND SIGCPP_TARGET_DEFS SIG_HAVE_X86=1)

    check_cxx_compiler_flag("-msse4.1" SIG_COMPILER_HAS_SSE41)
    if(SIG_COMPILER_HAS_SSE41)
      list(APPEND SIGCPP_SOURCES src/simd/target_sse41.cpp)
      set_source_files_properties(src/simd/target_sse41.cpp PROPERTIES COMPILE_OPTIONS "-msse4.1")
      list(APPEND SIGCPP_TARGET_DEFS SIG_HAVE_SSE41=1)
    endif()

    check_cxx_compiler_flag("-mavx2 -mfma -msse4.2 -mpclmul" SIG_COMPILER_HAS_AVX2)
    if(SIG_COMPILER_HAS_AVX2)
      list(APPEND SIGCPP_SOURCES src/simd/target_avx2.cpp)
      set_source_files_properties(src/simd/target_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-msse4.2;-mpclmul")
      list(APPEND SIGCPP_TARGET_DEFS SIG_HAVE_AVX2=1)
    endif()

    check_cxx_compiler_flag("-mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -msse4.2 -mpclmul" SIG_COMPILER_HAS_AVX512)
    if(SIG_COMPILER_HAS_AVX512)
      list(APPEND SIGCPP_SOURCES src/simd/target_avx512.cpp)
      set_source_files_properties(src/simd/target_avx512.cpp PROPERTIES
        COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mfma;-msse4.2;-mpclmul")
      list(APPEND SIGCPP_TARGET_DEFS SIG_HAVE_AVX512=1)
    endif()
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|ARM64|arm64)$")
  list(APPEND SIGCPP_SOURCES src/simd/target_neon64.cpp)
  list(APPEND SIGCPP_TARGET_DEFS SIG_HAVE_NEON64=1)
endif()

add_library(sigcpp ${SIGCPP_SOURCES})
add_library(sig::sigcpp ALIAS sigcpp)

# `#pragma omp simd` only, with no OpenMP runtime and no libgomp link: the batch
# FEC kernels are short fixed-width lane loops that GCC's cost model otherwise
# declines to vectorize, scalarizing them instead.
if(NOT MSVC)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-fopenmp-simd SIGCPP_HAS_OPENMP_SIMD)
  if(SIGCPP_HAS_OPENMP_SIMD)
    target_compile_options(sigcpp PRIVATE -fopenmp-simd)
  endif()
endif()

target_sources(sigcpp PUBLIC
  FILE_SET HEADERS
  BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
  FILES ${SIGCPP_PUBLIC_HEADERS}
)

target_include_directories(sigcpp
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_features(sigcpp PUBLIC cxx_std_23)
target_compile_definitions(sigcpp PRIVATE ${SIGCPP_TARGET_DEFS})
find_package(Threads REQUIRED)
target_link_libraries(sigcpp PUBLIC Threads::Threads)

# While the major version is 0, every minor release may change the ABI.
if(PROJECT_VERSION_MAJOR EQUAL 0)
  set(SIGCPP_SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})
else()
  set(SIGCPP_SOVERSION ${PROJECT_VERSION_MAJOR})
endif()
set_target_properties(sigcpp PROPERTIES
  VERSION   ${PROJECT_VERSION}
  SOVERSION ${SIGCPP_SOVERSION}
)

set(SIGCPP_WARNING_TARGETS sigcpp)

if(SIGCPP_BUILD_BENCHMARKS)
  add_executable(sigcpp-bench tools/bench_m1.cpp)
  target_link_libraries(sigcpp-bench PRIVATE sigcpp)
  list(APPEND SIGCPP_WARNING_TARGETS sigcpp-bench)

  # How far the FFT planner's route is from the fastest at each length.
  add_executable(sigcpp-tune-headroom tools/tune_headroom.cpp)
  target_link_libraries(sigcpp-tune-headroom PRIVATE sigcpp)
  list(APPEND SIGCPP_WARNING_TARGETS sigcpp-tune-headroom)
endif()

# Comparison against established implementations. Every reference is optional
# and probed independently, so this target builds with any subset of them --
# including none, in which case it reports sigcpp alone and names what was
# missing. Nothing here is a hard dependency and nothing is downloaded.
if(SIGCPP_BENCH_REFERENCE)
  add_executable(sigcpp-bench-ref tools/bench_ref.cpp tools/bench_ref_blocks.cpp tools/bench_ref_chains.cpp)
  target_link_libraries(sigcpp-bench-ref PRIVATE sigcpp)
  # pocketfft is header-only and leans on the auto-vectorizer rather than
  # intrinsics, so without this it is held to baseline SSE2 while sigcpp's
  # kernels get AVX2 from their own per-target translation units -- that
  # measures the flags, not the libraries. FFTW is a prebuilt shared library
  # with its own runtime dispatch and is unaffected. A cross build has no
  # "native" (the aarch64 compiler rejects it): there the toolchain's flags,
  # -mcpu=cortex-a53 say, already name the target.
  if(NOT MSVC AND NOT CMAKE_CROSSCOMPILING)
    target_compile_options(sigcpp-bench-ref PRIVATE -march=native)
  endif()
  list(APPEND SIGCPP_WARNING_TARGETS sigcpp-bench-ref)

  set(SIGCPP_REF_FOUND "")
  set(SIGCPP_REF_MISSING "")

  # FFTW 3, single precision. Also used as a correctness oracle, not only a
  # speed reference.
  find_path(FFTW3_INCLUDE_DIR fftw3.h)
  find_library(FFTW3F_LIBRARY NAMES fftw3f)
  if(FFTW3_INCLUDE_DIR AND FFTW3F_LIBRARY)
    target_include_directories(sigcpp-bench-ref SYSTEM PRIVATE "${FFTW3_INCLUDE_DIR}")
    target_link_libraries(sigcpp-bench-ref PRIVATE "${FFTW3F_LIBRARY}")
    target_compile_definitions(sigcpp-bench-ref PRIVATE SIGCPP_HAVE_FFTW=1)
    list(APPEND SIGCPP_REF_FOUND "fftw3f")
    # Double precision too: the FFT length sweep times both.
    find_library(FFTW3_LIBRARY NAMES fftw3)
    if(FFTW3_LIBRARY)
      add_executable(sigcpp-fft-vs-fftw tools/fft_vs_fftw.cpp)
      target_link_libraries(sigcpp-fft-vs-fftw PRIVATE sigcpp "${FFTW3F_LIBRARY}" "${FFTW3_LIBRARY}")
      target_include_directories(sigcpp-fft-vs-fftw SYSTEM PRIVATE "${FFTW3_INCLUDE_DIR}")
      list(APPEND SIGCPP_WARNING_TARGETS sigcpp-fft-vs-fftw)
      list(APPEND SIGCPP_REF_FOUND "fftw3")
    endif()
  else()
    target_compile_definitions(sigcpp-bench-ref PRIVATE SIGCPP_HAVE_FFTW=0)
    list(APPEND SIGCPP_REF_MISSING "fftw3f (libfftw3-dev)")
  endif()

  # pocketfft is header-only and not packaged, so point POCKETFFT_INCLUDE_DIR at
  # a checkout: -DPOCKETFFT_INCLUDE_DIR=/path/to/pocketfft
  find_path(POCKETFFT_INCLUDE_DIR pocketfft_hdronly.h)
  if(POCKETFFT_INCLUDE_DIR)
    target_include_directories(sigcpp-bench-ref SYSTEM PRIVATE "${POCKETFFT_INCLUDE_DIR}")
    target_compile_definitions(sigcpp-bench-ref PRIVATE SIGCPP_HAVE_POCKETFFT=1)
    list(APPEND SIGCPP_REF_FOUND "pocketfft")
  else()
    target_compile_definitions(sigcpp-bench-ref PRIVATE SIGCPP_HAVE_POCKETFFT=0)
    list(APPEND SIGCPP_REF_MISSING "pocketfft (-DPOCKETFFT_INCLUDE_DIR=...)")
  endif()

  # liquid-dsp, for the resampler, block and chain comparisons; turbofec for
  # the turbo and Viterbi decoders.
  find_path(LIQUID_INCLUDE_DIR liquid/liquid.h)
  find_library(LIQUID_LIBRARY NAMES liquid)
  find_path(TURBOFEC_INCLUDE_DIR turbofec/turbo.h)
  find_library(TURBOFEC_LIBRARY NAMES turbofec)
  if(TURBOFEC_INCLUDE_DIR AND TURBOFEC_LIBRARY)
    target_include_directories(sigcpp-bench-ref SYSTEM PRIVATE "${TURBOFEC_INCLUDE_DIR}")
    target_link_libraries(sigcpp-bench-ref PRIVATE "${TURBOFEC_LIBRARY}")
    target_compile_definitions(sigcpp-bench-ref PRIVATE SIGCPP_HAVE_TURBOFEC=1)
    list(APPEND SIGCPP_REF_FOUND turbofec)
    # Regenerates tests/vectors/ from turbofec; see the tool's header.
    add_executable(sigcpp-gen-vectors tools/gen_reference_vectors.cpp)
    target_include_directories(sigcpp-gen-vectors SYSTEM PRIVATE "${TURBOFEC_INCLUDE_DIR}")
    target_link_libraries(sigcpp-gen-vectors PRIVATE "${TURBOFEC_LIBRARY}")
  else()
    target_compile_definitions(sigcpp-bench-ref PRIVATE SIGCPP_HAVE_TURBOFEC=0)
    list(APPEND SIGCPP_REF_MISSING turbofec)
  endif()

  if(LIQUID_INCLUDE_DIR AND LIQUID_LIBRARY)
    target_include_directories(sigcpp-bench-ref SYSTEM PRIVATE "${LIQUID_INCLUDE_DIR}")
    target_link_libraries(sigcpp-bench-ref PRIVATE "${LIQUID_LIBRARY}")
    target_compile_definitions(sigcpp-bench-ref PRIVATE SIGCPP_HAVE_LIQUID=1)
    list(APPEND SIGCPP_REF_FOUND "liquid")
  else()
    target_compile_definitions(sigcpp-bench-ref PRIVATE SIGCPP_HAVE_LIQUID=0)
    list(APPEND SIGCPP_REF_MISSING "liquid (libliquid-dev)")
  endif()

  # Cross-correlation against FFTW, pocketfft (SciPy's FFT) and liquid-dsp.
  if(TARGET sigcpp-fft-vs-fftw)
    add_executable(sigcpp-xcorr-vs-ref tools/xcorr_vs_ref.cpp)
    target_link_libraries(sigcpp-xcorr-vs-ref PRIVATE sigcpp "${FFTW3F_LIBRARY}" "${FFTW3_LIBRARY}")
    target_include_directories(sigcpp-xcorr-vs-ref SYSTEM PRIVATE "${FFTW3_INCLUDE_DIR}")
    if(POCKETFFT_INCLUDE_DIR)
      target_include_directories(sigcpp-xcorr-vs-ref SYSTEM PRIVATE "${POCKETFFT_INCLUDE_DIR}")
      target_compile_definitions(sigcpp-xcorr-vs-ref PRIVATE SIGCPP_HAVE_POCKETFFT=1)
    else()
      target_compile_definitions(sigcpp-xcorr-vs-ref PRIVATE SIGCPP_HAVE_POCKETFFT=0)
    endif()
    if(LIQUID_INCLUDE_DIR AND LIQUID_LIBRARY)
      target_include_directories(sigcpp-xcorr-vs-ref SYSTEM PRIVATE "${LIQUID_INCLUDE_DIR}")
      target_link_libraries(sigcpp-xcorr-vs-ref PRIVATE "${LIQUID_LIBRARY}")
      target_compile_definitions(sigcpp-xcorr-vs-ref PRIVATE SIGCPP_HAVE_LIQUID=1)
    else()
      target_compile_definitions(sigcpp-xcorr-vs-ref PRIVATE SIGCPP_HAVE_LIQUID=0)
    endif()
    list(APPEND SIGCPP_WARNING_TARGETS sigcpp-xcorr-vs-ref)
  endif()

  if(SIGCPP_REF_FOUND)
    message(STATUS "sigcpp reference bench: found ${SIGCPP_REF_FOUND}")
  endif()
  if(SIGCPP_REF_MISSING)
    message(STATUS "sigcpp reference bench: not found ${SIGCPP_REF_MISSING}")
  endif()
endif()

if(SIGCPP_BUILD_TESTS)
  enable_testing()

  # Zero-exceptions / zero-RTTI verification binary: guarantees core DSP paths
  # compile and execute cleanly under embedded/RT constraints.
  add_executable(sigcpp-noexcept-gate tests/noexcept_freestanding_check.cpp)
  target_link_libraries(sigcpp-noexcept-gate PRIVATE sigcpp)
  if(NOT MSVC)
    target_compile_options(sigcpp-noexcept-gate PRIVATE -fno-exceptions -fno-rtti)
  endif()
  add_test(NAME noexcept_freestanding_gate COMMAND sigcpp-noexcept-gate)
  list(APPEND SIGCPP_WARNING_TARGETS sigcpp-noexcept-gate)

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/submodules/Catch2/CMakeLists.txt")
    set(CATCH_INSTALL_DOCS   OFF CACHE BOOL "" FORCE)
    set(CATCH_INSTALL_EXTRAS OFF CACHE BOOL "" FORCE)
    add_subdirectory(submodules/Catch2 EXCLUDE_FROM_ALL SYSTEM)
    list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/submodules/Catch2/extras")
  else()
    set(CATCH_INSTALL_DOCS   OFF CACHE BOOL "" FORCE)
    set(CATCH_INSTALL_EXTRAS OFF CACHE BOOL "" FORCE)
    # FIND_PACKAGE_ARGS swallows every remaining argument and forwards it to
    # find_package, so it has to stay last: with SYSTEM after it, a tree without
    # a cached Catch2 fails to configure with
    # `find_package called with invalid argument "SYSTEM"`.
    FetchContent_Declare(
      Catch2
      GIT_REPOSITORY https://github.com/catchorg/Catch2.git
      GIT_TAG        v3.15.0
      GIT_SHALLOW    TRUE
      SYSTEM
      FIND_PACKAGE_ARGS 3.4
    )
    FetchContent_MakeAvailable(Catch2)
    if(DEFINED Catch2_SOURCE_DIR)
      list(APPEND CMAKE_MODULE_PATH "${Catch2_SOURCE_DIR}/extras")
    endif()
  endif()

  add_executable(sigcpp-tests
    tests/alloc_guard.hpp
    tests/core_types_test.cpp
    tests/create_test.cpp
    tests/reference_vectors_test.cpp
    tests/math_window_test.cpp
    tests/nco_test.cpp
    tests/simd_kernels_test.cpp
    tests/fft_test.cpp
    tests/correlate_test.cpp
    tests/spectral_test.cpp
    tests/filter_test.cpp
    tests/multirate_test.cpp
    tests/modem_test.cpp
    tests/sync_test.cpp
    tests/fec_framing_test.cpp
    tests/fec_modern_test.cpp
    tests/pipe_runtime_test.cpp
    tests/position_test.cpp
    tests/io_transceiver_test.cpp
  )
  target_link_libraries(sigcpp-tests PRIVATE sigcpp Catch2::Catch2WithMain)
  # Golden vectors from independent implementations; see tests/vectors/.
  target_compile_definitions(sigcpp-tests PRIVATE SIGCPP_VECTORS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/vectors")
  list(APPEND SIGCPP_WARNING_TARGETS sigcpp-tests)

  include(Catch)
  catch_discover_tests(sigcpp-tests)
endif()

foreach(target ${SIGCPP_WARNING_TARGETS})
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    # Fuse a * b + c into one FMA only where the code asks for it (the SIMD
    # kernels use FMA intrinsics). GCC already does this in ISO mode, but Clang
    # contracts on its own wherever the target has FMA, which changes rounding
    # between compilers and between ISAs of one build, and breaks the kernels
    # that promise bit-identical results to their scalar steps.
    target_compile_options(${target} PRIVATE -ffp-contract=off)
  endif()
endforeach()

# A dispatch table that leaves a kernel out would hold a null pointer that only
# crashes on that ISA; the tables use designated initializers, so make a
# missing one a build error rather than a warning.
if(NOT MSVC)
  target_compile_options(sigcpp PRIVATE -Werror=missing-field-initializers)
  # The batched turbo kernel passes AVX-wide lane vectors between always-inlined
  # helpers inside the scalar and SSE targets; GCC notes the ABI such a call
  # would have, though none is ever made (src/simd/turbo_batch_kernels.hpp).
  target_compile_options(sigcpp PRIVATE -Wno-psabi)
endif()

if(SIGCPP_INSTALL)
  install(TARGETS sigcpp
    EXPORT  sigcppTargets
    FILE_SET HEADERS
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  )

  install(EXPORT sigcppTargets
    FILE        sigcppTargets.cmake
    NAMESPACE   sig::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sigcpp
  )

  configure_package_config_file(
    cmake/sigcppConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/sigcppConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sigcpp
  )

  # Before 1.0 a minor release may break source compatibility, so a request
  # for 0.2 must not be satisfied by 0.3 (docs/stability.md).
  if(PROJECT_VERSION_MAJOR EQUAL 0)
    set(SIGCPP_COMPATIBILITY SameMinorVersion)
  else()
    set(SIGCPP_COMPATIBILITY SameMajorVersion)
  endif()
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/sigcppConfigVersion.cmake"
    VERSION       ${PROJECT_VERSION}
    COMPATIBILITY ${SIGCPP_COMPATIBILITY}
  )

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/sigcpp.pc.in"
    "${CMAKE_CURRENT_BINARY_DIR}/sigcpp.pc"
    @ONLY
  )

  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/sigcppConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/sigcppConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sigcpp
  )

  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/sigcpp.pc"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
  )
endif()
