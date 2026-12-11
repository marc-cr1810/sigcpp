// SPDX-License-Identifier: MIT
#pragma once

#include "sig/core/config.hpp"

#include <cmath>

namespace sig::simd::detail
{

// Internal linkage: every per-ISA target compiles this with its own
// instruction set (tools/check_target_symbols.sh).
namespace
{

// a * b + c, as one fused multiply-add where the target has FMA and as a
// multiply then an add where it does not.
//
// The library builds with -ffp-contract=off, so the compiler never fuses on its
// own (Clang would, differently from GCC, and per ISA). A kernel compiled once
// per target from plain C++ therefore asks for fusion here, where it wants it
// and where its result is promised only to a tolerance, not bit for bit
// against a scalar step. std::fma vectorizes to vfmadd / fmla under these
// macros; without them it would be a libm call, hence the plain form.
SIG_ALWAYS_INLINE auto madd(float a, float b, float c) noexcept -> float
{
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
  return std::fma(a, b, c);
#else
  return a * b + c;
#endif
}

} // namespace

} // namespace sig::simd::detail
