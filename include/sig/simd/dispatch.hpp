// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <span>
#include <string_view>

namespace sig::simd
{

enum class arch_e : uint8_t
{
  scalar = 0,
  sse41,
  avx2,
  avx512,
  neon64,
};

[[nodiscard]] constexpr auto to_string(arch_e arch) noexcept -> std::string_view
{
  switch (arch)
  {
  case arch_e::scalar:
    return "scalar";
  case arch_e::sse41:
    return "sse41";
  case arch_e::avx2:
    return "avx2";
  case arch_e::avx512:
    return "avx512";
  case arch_e::neon64:
    return "neon64";
  }
  return "unknown";
}

// Active architecture chosen at startup (respecting SIGCPP_FORCE_ARCH if set).
[[nodiscard]] auto active_arch() noexcept -> arch_e;

// True when the binary compiled support for `arch` AND the running CPU/OS can execute it.
[[nodiscard]] auto is_supported(arch_e arch) noexcept -> bool;

// Ordered list of all architectures executable on this CPU (from scalar up to widest SIMD).
[[nodiscard]] auto supported_archs() noexcept -> std::span<const arch_e>;

// Override the active target table (used by cross-ISA differential tests and benchmarks).
// Returns false without changing state if `arch` is not supported on this CPU.
auto select_arch(arch_e arch) noexcept -> bool;

// Restore automatic best-available architecture selection.
auto reset_arch() noexcept -> arch_e;

} // namespace sig::simd
