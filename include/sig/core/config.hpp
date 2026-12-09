// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>

#if defined(_MSC_VER)
#define SIG_ALWAYS_INLINE __forceinline
#define SIG_NOINLINE __declspec(noinline)
#define SIG_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define SIG_ALWAYS_INLINE inline __attribute__((always_inline))
// For a cold branch of an otherwise hot, force-inlined kernel: inlining it would
// grow the caller for a path that rarely runs and evict the hot loops from the
// instruction cache.
#define SIG_NOINLINE __attribute__((noinline))
#define SIG_RESTRICT __restrict__
#else
#define SIG_ALWAYS_INLINE inline
#define SIG_NOINLINE
#define SIG_RESTRICT
#endif

#if !defined(SIG_HOSTED)
#if defined(__STDC_HOSTED__) && (__STDC_HOSTED__ == 0)
#define SIG_HOSTED 0
#else
#define SIG_HOSTED 1
#endif
#endif

#if defined(__cpp_exceptions) && (__cpp_exceptions >= 199711L)
#define SIG_HAS_EXCEPTIONS 1
#else
#define SIG_HAS_EXCEPTIONS 0
#endif

namespace sig
{

// 64-byte alignment satisfies both L1d cache lines and AVX-512 zmm loads.
inline constexpr std::size_t CACHE_LINE_BYTES = 64;
inline constexpr std::size_t SIMD_ALIGN_BYTES = 64;

} // namespace sig
