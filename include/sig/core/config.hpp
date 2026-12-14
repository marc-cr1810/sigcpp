// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>

#if defined(_MSC_VER)
#define SIG_ALWAYS_INLINE __forceinline
#define SIG_NOINLINE __declspec(noinline)
#define SIG_RESTRICT __restrict
#define SIG_ALWAYS_INLINE_LAMBDA
#elif defined(__GNUC__) || defined(__clang__)
#define SIG_ALWAYS_INLINE inline __attribute__((always_inline))
// For a cold branch of an otherwise hot, force-inlined kernel: inlining it would
// grow the caller for a path that rarely runs and evict the hot loops from the
// instruction cache.
#define SIG_NOINLINE __attribute__((noinline))
#define SIG_RESTRICT __restrict__
// After a lambda's introducer (and template parameters), before its
// parameters: the hot loops built from small lambdas rely on them being
// inlined, which GCC does not promise on its own past a size.
#define SIG_ALWAYS_INLINE_LAMBDA [[gnu::always_inline]]
#else
#define SIG_ALWAYS_INLINE inline
#define SIG_NOINLINE
#define SIG_RESTRICT
#define SIG_ALWAYS_INLINE_LAMBDA
#endif

// GCC and Clang vector extensions (vector_size, __builtin_convertvector): a
// few header kernels use them for lanes the compiler would not form itself,
// with a scalar form for other compilers and for constant evaluation.
#if !defined(SIG_VECTOR_EXT)
#if defined(__GNUC__) || defined(__clang__)
#define SIG_VECTOR_EXT 1
#else
#define SIG_VECTOR_EXT 0
#endif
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
