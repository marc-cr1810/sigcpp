// SPDX-License-Identifier: MIT
#include "sig/simd/dispatch.hpp"
#include "sig/simd/kernels.hpp"
#include "simd/target_table.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <cstring>

#if defined(SIG_HAVE_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#include "turbo_batch_i16_kernels.hpp"

namespace sig::simd
{

namespace
{

struct cpu_inventory_t
{
  std::array<arch_e, 5> list{};
  std::size_t count = 0;
  const detail::target_table_t* best = nullptr;
};

#if defined(SIG_HAVE_X86)

[[nodiscard]] auto xgetbv_xcr0() noexcept -> uint64_t
{
#if defined(_MSC_VER)
  return _xgetbv(0);
#else
  uint32_t eax = 0;
  uint32_t edx = 0;
  __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
  return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}

struct x86_caps_t
{
  bool sse41 = false;
  bool avx2_fma = false;
  bool avx512 = false;
};

[[nodiscard]] auto probe_x86_caps() noexcept -> x86_caps_t
{
  x86_caps_t caps{};
#if defined(_MSC_VER)
  int info[4] = {0, 0, 0, 0};
  __cpuid(info, 0);
  const int max_leaf = info[0];
  if (max_leaf < 1)
  {
    return caps;
  }
  __cpuid(info, 1);
  const auto ecx1 = static_cast<uint32_t>(info[2]);
  caps.sse41 = (ecx1 & (1U << 19)) != 0U;
  const bool pclmul_sse42 = (ecx1 & ((1U << 1) | (1U << 20))) == ((1U << 1) | (1U << 20));
  const bool osxsave = (ecx1 & (1U << 27)) != 0U;
  const bool avx = (ecx1 & (1U << 28)) != 0U;
  const bool fma = (ecx1 & (1U << 12)) != 0U;
  if (!osxsave || !avx || max_leaf < 7)
  {
    return caps;
  }
  const uint64_t xcr0 = xgetbv_xcr0();
  const bool ymm_os = (xcr0 & 0x06ULL) == 0x06ULL;
  int info7[4] = {0, 0, 0, 0};
  __cpuidex(info7, 7, 0);
  const auto ebx7 = static_cast<uint32_t>(info7[1]);
  if (ymm_os && fma && pclmul_sse42 && ((ebx7 & (1U << 5)) != 0U))
  {
    caps.avx2_fma = true;
  }
  const bool zmm_os = (xcr0 & 0xE6ULL) == 0xE6ULL;
  // F | DQ | BW | VL, and AVX2: the AVX-512 target also runs the 256-bit FFT kernels.
  const uint32_t avx512_need = (1U << 5) | (1U << 16) | (1U << 17) | (1U << 30) | (1U << 31);
  if (zmm_os && fma && pclmul_sse42 && ((ebx7 & avx512_need) == avx512_need))
  {
    caps.avx512 = true;
  }
#else
  unsigned int eax = 0;
  unsigned int ebx = 0;
  unsigned int ecx = 0;
  unsigned int edx = 0;
  if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0)
  {
    return caps;
  }
  caps.sse41 = (ecx & (1U << 19)) != 0U;
  const bool pclmul_sse42 = (ecx & ((1U << 1) | (1U << 20))) == ((1U << 1) | (1U << 20));
  const bool osxsave = (ecx & (1U << 27)) != 0U;
  const bool avx = (ecx & (1U << 28)) != 0U;
  const bool fma = (ecx & (1U << 12)) != 0U;
  if (!osxsave || !avx)
  {
    return caps;
  }
  const uint64_t xcr0 = xgetbv_xcr0();
  const bool ymm_os = (xcr0 & 0x06ULL) == 0x06ULL;
  unsigned int eax7 = 0;
  unsigned int ebx7 = 0;
  unsigned int ecx7 = 0;
  unsigned int edx7 = 0;
  if (__get_cpuid_count(7, 0, &eax7, &ebx7, &ecx7, &edx7) != 0)
  {
    if (ymm_os && fma && pclmul_sse42 && ((ebx7 & (1U << 5)) != 0U))
    {
      caps.avx2_fma = true;
    }
    const bool zmm_os = (xcr0 & 0xE6ULL) == 0xE6ULL;
    const uint32_t avx512_need = (1U << 5) | (1U << 16) | (1U << 17) | (1U << 30) | (1U << 31);
    if (zmm_os && fma && pclmul_sse42 && ((ebx7 & avx512_need) == avx512_need))
    {
      caps.avx512 = true;
    }
  }
#endif
  return caps;
}

#endif // SIG_HAVE_X86

[[nodiscard]] auto table_for_arch(arch_e arch) noexcept -> const detail::target_table_t*
{
  switch (arch)
  {
  case arch_e::scalar:
    return &detail::get_scalar_table();
  case arch_e::sse41:
#if defined(SIG_HAVE_SSE41)
    return &detail::get_sse41_table();
#else
    return nullptr;
#endif
  case arch_e::avx2:
#if defined(SIG_HAVE_AVX2)
    return &detail::get_avx2_table();
#else
    return nullptr;
#endif
  case arch_e::avx512:
#if defined(SIG_HAVE_AVX512)
    return &detail::get_avx512_table();
#else
    return nullptr;
#endif
  case arch_e::neon64:
#if defined(SIG_HAVE_NEON64)
    return &detail::get_neon64_table();
#else
    return nullptr;
#endif
  }
  return nullptr;
}

[[nodiscard]] auto build_inventory() noexcept -> cpu_inventory_t
{
  cpu_inventory_t inv{};
  inv.list[inv.count++] = arch_e::scalar;
  inv.best = &detail::get_scalar_table();

#if defined(SIG_HAVE_X86)
  const auto caps = probe_x86_caps();
#if defined(SIG_HAVE_SSE41)
  if (caps.sse41)
  {
    inv.list[inv.count++] = arch_e::sse41;
    inv.best = &detail::get_sse41_table();
  }
#endif
#if defined(SIG_HAVE_AVX2)
  if (caps.avx2_fma)
  {
    inv.list[inv.count++] = arch_e::avx2;
    inv.best = &detail::get_avx2_table();
  }
#endif
#if defined(SIG_HAVE_AVX512)
  if (caps.avx512)
  {
    inv.list[inv.count++] = arch_e::avx512;
    inv.best = &detail::get_avx512_table();
  }
#endif
#endif // SIG_HAVE_X86

#if defined(SIG_HAVE_NEON64)
  inv.list[inv.count++] = arch_e::neon64;
  inv.best = &detail::get_neon64_table();
#endif

  if (const char* forced = std::getenv("SIGCPP_FORCE_ARCH"); forced != nullptr && forced[0] != '\0')
  {
    for (std::size_t i = 0; i < inv.count; ++i)
    {
      if (to_string(inv.list[i]) == forced)
      {
        if (const auto* tbl = table_for_arch(inv.list[i]); tbl != nullptr)
        {
          inv.best = tbl;
        }
        break;
      }
    }
  }

  return inv;
}

[[nodiscard]] auto inventory() noexcept -> const cpu_inventory_t&
{
  static const cpu_inventory_t inv = build_inventory();
  return inv;
}

[[nodiscard]] auto active_table_slot() noexcept -> std::atomic<const detail::target_table_t*>&
{
  static std::atomic<const detail::target_table_t*> slot{inventory().best};
  return slot;
}

[[nodiscard]] SIG_ALWAYS_INLINE auto active_table() noexcept -> const detail::target_table_t&
{
  return *active_table_slot().load(std::memory_order_relaxed);
}

// Whether this is an in-order core with a 64-bit NEON datapath: Arm's
// Cortex-A53 and A35, and Qualcomm's A53-based Kryo "Silver" cores (the
// Arduino UNO Q's QRB2210 reports implementer 0x51, part 0x801). There a
// 128-bit double operation takes two cycles, the work of two scalar ones, so
// a register of one complex double buys no throughput, and the swaps and sign
// flips interleaved complex arithmetic needs are pure cost. Read from the
// Linux sysfs copy of MIDR_EL1 for CPU 0; false wherever that is missing.
[[nodiscard]] auto narrow_neon_core() noexcept -> bool
{
#if defined(SIG_HAVE_NEON64) && defined(__linux__)
  std::FILE* f = std::fopen("/sys/devices/system/cpu/cpu0/regs/identification/midr_el1", "r");
  if (f == nullptr)
  {
    return false;
  }
  unsigned long long midr = 0;
  const int got = std::fscanf(f, "%llx", &midr);
  std::fclose(f);
  if (got != 1)
  {
    return false;
  }
  const auto implementer = static_cast<unsigned>((midr >> 24) & 0xFFU);
  const auto part = static_cast<unsigned>((midr >> 4) & 0xFFFU);
  return (implementer == 0x41 && (part == 0xD03 || part == 0xD04)) || (implementer == 0x51 && part == 0x801);
#else
  return false;
#endif
}

// How double-precision FFTs run on NEON:
//   0 (vector)  every kernel in NEON;
//   1 (dit)     decimation-in-time passes in the scalar target's code unless
//               the layout has a prime stage of 11 or more, the rest in NEON;
//               and the Stockham stages with real and imaginary parts in
//               separate registers (fft_neon_f64_planar_stockham);
//   2 (scalar)  every kernel but the Stockham stages scalar, planned as on
//               the scalar target (for measurement).
// The default is 1 on a narrow_neon_core(), else 0; SIGCPP_NEON_F64=
// vector|dit|scalar overrides it. Measured on the UNO Q (Cortex-A53 at
// 2.016 GHz), double, 214 lengths to 16384, best of two sweeps each: scalar
// decimation in time ran 1.05-1.39x faster than NEON at nearly every length
// from 200 up (3840 1.28x, 11520 1.39x), but 0.77-0.94x where a radix-11 to
// -19 stage runs (352, 1408, 2156, 6528, 9728); below 200 the NEON two-pass,
// direct and short kernels ran 1.2-1.8x faster than any scalar route.
[[nodiscard]] SIG_NOINLINE auto f64_mode_init() noexcept -> int
{
  int mode = narrow_neon_core() ? 1 : 0;
  if (const char* e = std::getenv("SIGCPP_NEON_F64"); e != nullptr && e[0] != '\0')
  {
    const std::string_view v(e);
    mode = v == "scalar" ? 2 : v == "dit" ? 1 : 0;
  }
  return mode;
}

// Read on every double-precision call, several times for a short transform
// (32 points is about 1200 instructions on a Cortex-A53), so one relaxed load
// and a compare rather than a function-local static's guarded call: the
// guarded call cost 120 instructions a transform at 30 and 32 points, 10%.
// Racing first calls compute the same value.
inline std::atomic<int> g_f64_mode{-1};

[[nodiscard]] SIG_ALWAYS_INLINE auto f64_mode() noexcept -> int
{
  int m = g_f64_mode.load(std::memory_order_relaxed);
  if (m < 0) [[unlikely]]
  {
    m = f64_mode_init();
    g_f64_mode.store(m, std::memory_order_relaxed);
  }
  return m;
}

[[nodiscard]] SIG_ALWAYS_INLINE auto f64_uses_scalar() noexcept -> bool
{
  return f64_mode() == 2;
}

// Decimation in time scalar except at prime stages (mode 1).
[[nodiscard]] SIG_ALWAYS_INLINE auto f64_scalar_dit() noexcept -> bool
{
  return f64_mode() == 1;
}

[[nodiscard]] SIG_ALWAYS_INLINE auto f64_table() noexcept -> const detail::target_table_t&
{
  const auto& t = active_table();
  if (f64_uses_scalar() && t.arch == arch_e::neon64) [[unlikely]]
  {
    if (const auto* s = table_for_arch(arch_e::scalar); s != nullptr)
    {
      return *s;
    }
  }
  return t;
}

} // namespace

namespace detail
{
// Measured on the UNO Q, double, every length to 600, three passes of each
// mode in one binary: the split Stockham stages ran 1.07-1.19x faster than
// the interleaved ones at 189, 225, 243, 250, 294, 350, 375, 378, 450, 486,
// 490. Split decimation-in-time passes were also tried, and lost to the
// scalar ones by 4-17% (288 0.83x, 324 0.92x, 500 0.89x) and to the
// interleaved NEON prime stages (176, a radix-11 stage, 0.82x), so they
// were not kept.
auto fft_neon_f64_planar_stockham() noexcept -> bool
{
  return f64_mode() == 1;
}
} // namespace detail

auto active_arch() noexcept -> arch_e
{
  return active_table().arch;
}

auto is_supported(arch_e arch) noexcept -> bool
{
  const auto& inv = inventory();
  for (std::size_t i = 0; i < inv.count; ++i)
  {
    if (inv.list[i] == arch)
    {
      return true;
    }
  }
  return false;
}

auto supported_archs() noexcept -> std::span<const arch_e>
{
  const auto& inv = inventory();
  return {inv.list.data(), inv.count};
}

namespace detail
{
std::atomic<std::uint32_t> g_arch_epoch{0};
} // namespace detail

auto select_arch(arch_e arch) noexcept -> bool
{
  if (!is_supported(arch))
  {
    return false;
  }
  const auto* tbl = table_for_arch(arch);
  if (tbl == nullptr)
  {
    return false;
  }
  active_table_slot().store(tbl, std::memory_order_relaxed);
  detail::g_arch_epoch.fetch_add(1, std::memory_order_relaxed);
  return true;
}

auto reset_arch() noexcept -> arch_e
{
  const auto* best = inventory().best;
  active_table_slot().store(best, std::memory_order_relaxed);
  detail::g_arch_epoch.fetch_add(1, std::memory_order_relaxed);
  return best->arch;
}

auto complex_mul(
    std::span<const std::complex<float>> a,
    std::span<const std::complex<float>> b,
    std::span<std::complex<float>> out) noexcept -> void
{
  const std::size_t n = std::min({a.size(), b.size(), out.size()});
  if (n > 0)
  {
    active_table().complex_mul_cf32(a.data(), b.data(), out.data(), n);
  }
}

auto complex_conj_mul(
    std::span<const std::complex<float>> a,
    std::span<const std::complex<float>> b,
    std::span<std::complex<float>> out) noexcept -> void
{
  const std::size_t n = std::min({a.size(), b.size(), out.size()});
  if (n > 0)
  {
    active_table().complex_conj_mul_cf32(a.data(), b.data(), out.data(), n);
  }
}

auto complex_mag_sq(
    std::span<const std::complex<float>> in,
    std::span<float> out) noexcept -> void
{
  const std::size_t n = std::min(in.size(), out.size());
  if (n > 0)
  {
    active_table().complex_mag_sq_cf32(in.data(), out.data(), n);
  }
}

auto complex_scale(
    std::span<const std::complex<float>> in,
    float gain,
    std::span<std::complex<float>> out) noexcept -> void
{
  const std::size_t n = std::min(in.size(), out.size());
  if (n > 0)
  {
    active_table().complex_scale_cf32(in.data(), gain, out.data(), n);
  }
}

auto apply_window(
    std::span<const std::complex<float>> in,
    std::span<const float> window,
    std::span<std::complex<float>> out) noexcept -> void
{
  const std::size_t n = std::min({in.size(), window.size(), out.size()});
  if (n > 0)
  {
    active_table().apply_window_cf32(in.data(), window.data(), out.data(), n);
  }
}

auto apply_window(
    std::span<const float> in,
    std::span<const float> window,
    std::span<float> out) noexcept -> void
{
  const std::size_t n = std::min({in.size(), window.size(), out.size()});
  if (n > 0)
  {
    active_table().apply_window_f32(in.data(), window.data(), out.data(), n);
  }
}

auto dot_product(
    std::span<const float> a,
    std::span<const float> b) noexcept -> float
{
  const std::size_t n = std::min(a.size(), b.size());
  return n > 0 ? active_table().dot_f32(a.data(), b.data(), n) : 0.0f;
}

auto dot_product(
    std::span<const std::complex<float>> iq,
    std::span<const float> real_taps) noexcept -> std::complex<float>
{
  const std::size_t n = std::min(iq.size(), real_taps.size());
  return n > 0 ? active_table().dot_cf32_f32(iq.data(), real_taps.data(), n) : std::complex<float>{0.0f, 0.0f};
}

auto dot_product(
    std::span<const std::complex<float>> a,
    std::span<const std::complex<float>> b) noexcept -> std::complex<float>
{
  const std::size_t n = std::min(a.size(), b.size());
  return n > 0 ? active_table().dot_cf32(a.data(), b.data(), n) : std::complex<float>{0.0f, 0.0f};
}

auto dot_conj_product(
    std::span<const std::complex<float>> a,
    std::span<const std::complex<float>> b) noexcept -> std::complex<float>
{
  const std::size_t n = std::min(a.size(), b.size());
  return n > 0 ? active_table().dot_conj_cf32(a.data(), b.data(), n) : std::complex<float>{0.0f, 0.0f};
}

auto energy(std::span<const float> in) noexcept -> float
{
  return !in.empty() ? active_table().energy_f32(in.data(), in.size()) : 0.0f;
}

auto energy(std::span<const std::complex<float>> in) noexcept -> float
{
  return !in.empty() ? active_table().energy_cf32(in.data(), in.size()) : 0.0f;
}

auto deinterleave_iq(
    std::span<const std::complex<float>> in,
    std::span<float> out_i,
    std::span<float> out_q) noexcept -> void
{
  const std::size_t n = std::min({in.size(), out_i.size(), out_q.size()});
  if (n > 0)
  {
    active_table().deinterleave_cf32(in.data(), out_i.data(), out_q.data(), n);
  }
}

auto interleave_iq(
    std::span<const float> in_i,
    std::span<const float> in_q,
    std::span<std::complex<float>> out) noexcept -> void
{
  const std::size_t n = std::min({in_i.size(), in_q.size(), out.size()});
  if (n > 0)
  {
    active_table().interleave_cf32(in_i.data(), in_q.data(), out.data(), n);
  }
}

auto ci16_to_cf32(
    std::span<const iq16_t> in,
    std::span<std::complex<float>> out) noexcept -> void
{
  const std::size_t n = std::min(in.size(), out.size());
  if (n > 0)
  {
    active_table().ci16_to_cf32(in.data(), out.data(), n);
  }
}

auto cf32_to_ci16(
    std::span<const std::complex<float>> in,
    std::span<iq16_t> out) noexcept -> void
{
  const std::size_t n = std::min(in.size(), out.size());
  if (n > 0)
  {
    active_table().cf32_to_ci16(in.data(), out.data(), n);
  }
}

auto cu8_to_cf32(
    std::span<const iqu8_t> in,
    std::span<std::complex<float>> out) noexcept -> void
{
  const std::size_t n = std::min(in.size(), out.size());
  if (n > 0)
  {
    active_table().cu8_to_cf32(in.data(), out.data(), n);
  }
}

auto quantize_llr8(
    std::span<const float> llr_in,
    float scale,
    std::span<llr8_t> llr_out) noexcept -> void
{
  const std::size_t n = std::min(llr_in.size(), llr_out.size());
  if (n > 0)
  {
    active_table().quantize_llr8_f32(llr_in.data(), scale, llr_out.data(), n);
  }
}

auto llr8_sat_add(
    std::span<const llr8_t> a,
    std::span<const llr8_t> b,
    std::span<llr8_t> out) noexcept -> void
{
  const std::size_t n = std::min({a.size(), b.size(), out.size()});
  if (n > 0)
  {
    active_table().llr8_sat_add(a.data(), b.data(), out.data(), n);
  }
}

auto nco_mix_or_generate(
    const std::complex<float>* in_nullable,
    std::complex<float>* out,
    std::size_t count,
    uint64_t& phase_inout,
    uint64_t phase_inc,
    float sign) noexcept -> void
{
  if (count > 0 && out != nullptr)
  {
    active_table().nco_mix_cf32(in_nullable, out, count, phase_inout, phase_inc, sign);
  }
}

auto fft_dit(
    const std::complex<float>* in,
    std::complex<float>* out,
    const sig::detail::fft_dit::layout_t& layout,
    const uint32_t* first_dest,
    const float* tw,
    std::complex<float>* scratch,
    bool inverse) noexcept -> void
{
  const bool tables_ok = layout.first_radix < 4 || (first_dest != nullptr && tw != nullptr);
  const bool scratch_ok = layout.pow2 || in != out || scratch != nullptr;
  if (in != nullptr && out != nullptr && layout.first_radix != 0 && tables_ok && scratch_ok)
  {
    active_table().fft_dit_cf32(in, out, layout, first_dest, tw, scratch, inverse);
  }
}

auto fft_dit(
    const std::complex<double>* in,
    std::complex<double>* out,
    const sig::detail::fft_dit::layout_t& layout,
    const uint32_t* first_dest,
    const double* tw,
    std::complex<double>* scratch,
    bool inverse) noexcept -> void
{
  const bool tables_ok = layout.first_radix < 4 || (first_dest != nullptr && tw != nullptr);
  const bool scratch_ok = layout.pow2 || in != out || scratch != nullptr;
  if (in != nullptr && out != nullptr && layout.first_radix != 0 && tables_ok && scratch_ok)
  {
    const auto* tbl = &f64_table();
    if (tbl->arch == arch_e::neon64 && f64_scalar_dit())
    {
      bool prime_stage = false;
      for (std::size_t i = 0; i < layout.stage_count; ++i)
      {
        prime_stage = prime_stage || layout.stages[i].radix >= 11;
      }
      if (!prime_stage)
      {
        if (const auto* sc = table_for_arch(arch_e::scalar); sc != nullptr)
        {
          tbl = sc;
        }
      }
    }
    tbl->fft_dit_cf64(in, out, layout, first_dest, tw, scratch, inverse);
  }
}

namespace
{

// The split of n into two codelet lengths: the most nearly square, the
// shorter first. Every target has the same codelet lengths, all at least the
// widest vector, so a plan's split runs on any target the process switches
// to.
auto twopass_split(std::size_t n) noexcept -> std::array<std::size_t, 2>
{
  for (const auto& fixed : detail::TWOPASS_FIXED)
  {
    if (fixed[0] * fixed[1] == n)
    {
      return fixed;
    }
  }
  std::array<std::size_t, 2> best{0, 0};
  using detail::TWOPASS_MAX_M;
  using detail::twopass_codelet;
  for (std::size_t n1 = 4; n1 <= TWOPASS_MAX_M; ++n1)
  {
    if (n % n1 != 0)
    {
      continue;
    }
    const std::size_t n2 = n / n1;
    if (twopass_codelet(n1) && n2 <= TWOPASS_MAX_M && twopass_codelet(n2) && n1 <= n2)
    {
      best = {n1, n2};
    }
  }
  return best;
}

} // namespace

// Float lengths whose split ran 3-19% slower on AVX2 than the
// decimation-in-time path they would otherwise take (multiples of 4 with a 13-
// or 14-point pass, but not 112 = 8 x 14, 5% faster). In double every split
// measured faster. Only AVX2 and AVX-512 skip them: on SSE4.1 the split won at
// all seven, by 1.09-1.47x, and on a Cortex-A53 by 1.06-1.42x
// (sigcpp-tune-headroom).
constexpr std::array<std::size_t, 7> TWOPASS_FLOAT_SKIP = {104, 140, 168, 196, 208, 224, 252};

// Double lengths whose split ran 8-38% slower on a Cortex-A53 than the
// Stockham or decimation-in-time path they would otherwise take
// (sigcpp-tune-headroom, NEON at 1 GHz). With two doubles a vector, a pass does
// half the work per instruction it does in float, and the 32- and 64-point
// codelets of 512, 640 and 768 spill. The 11-, 13- and 14-point codelets and
// odd squares of small primes lost too. Other splits held up: 384 = 12 x 32
// ran 1.21x faster than decimation in time.
// 1024 = 16 x 64 lost there too, by 31% (43.3 us against 33.0), and 1280 =
// 20 x 64 by 37% (59.0 us against 43.0, at 2 GHz).
constexpr std::array<std::size_t, 20> TWOPASS_NEON_DOUBLE_SKIP = {
    25, 36, 44, 49, 63, 77, 81, 121, 143, 169, 196, 224, 225, 252, 324, 512, 640, 768, 1024, 1280};

// With decimation in time scalar in double (f64_mode() 1), the splits that
// ran 5-18% behind it or the Stockham stages on the Cortex-A53, every double
// length to 1280 timed by sigcpp-tune-headroom.
constexpr std::array<std::size_t, 16> TWOPASS_NARROW_DOUBLE_SKIP = {
    28, 35, 40, 45, 55, 56, 91, 99, 117, 176, 208, 256, 288, 299, 320, 400};

// Float lengths whose split ran slower on a Cortex-A53 than decimation in
// time: 1024 = 16 x 64, by 6% (17.5 us against 16.5), and 1280 = 20 x 64 by
// 14% (24.3 us against 21.4, at 2 GHz), the 64-point codelet spilling as it
// does for 8 x 64.
constexpr std::array<std::size_t, 2> TWOPASS_NEON_FLOAT_SKIP = {1024, 1280};

template <std::size_t N>
[[nodiscard]] constexpr auto listed(const std::array<std::size_t, N>& list, std::size_t n) noexcept -> bool
{
  return std::find(list.begin(), list.end(), n) != list.end();
}

// The two-pass codelets pay by running one transform per vector lane. The
// scalar target has one lane, and there they lost to the path a plan takes
// otherwise at 99 of the 130 float lengths with a split (0.56x geometric mean;
// 0.13x to 0.25x at those with a 19- or 23-point pass) and at 80 of 137 in
// double (0.69x), where SSE4.1 and AVX2 won at all but a handful (1.33x to
// 1.39x). So a plan made while the scalar target is active takes no split. A
// plan made on another target keeps its split if the process later switches to
// scalar: the scalar codelets still run it, just not fast.
namespace
{
auto twopass_pays() noexcept -> bool
{
  return active_arch() != arch_e::scalar;
}
} // namespace

auto fft_twopass_split(std::size_t n, float) noexcept -> std::array<std::size_t, 2>
{
  const arch_e arch = active_arch();
  if (!twopass_pays() || ((arch == arch_e::avx2 || arch == arch_e::avx512) && listed(TWOPASS_FLOAT_SKIP, n)) ||
      (arch == arch_e::neon64 && listed(TWOPASS_NEON_FLOAT_SKIP, n)))
  {
    return {0, 0};
  }
  return twopass_split(n);
}

auto fft_twopass_split(std::size_t n, double) noexcept -> std::array<std::size_t, 2>
{
  const arch_e arch = f64_table().arch;
  if (arch == arch_e::scalar ||
      (arch == arch_e::neon64 &&
       (listed(TWOPASS_NEON_DOUBLE_SKIP, n) || (f64_scalar_dit() && listed(TWOPASS_NARROW_DOUBLE_SKIP, n)))))
  {
    return {0, 0};
  }
  return twopass_split(n);
}

namespace
{

// The prime factorization's exponents of 2 and 3.
struct factors_t
{
  unsigned twos = 0;
  unsigned threes = 0;
};

[[nodiscard]] constexpr auto factor_23(std::size_t n) noexcept -> factors_t
{
  factors_t f{};
  for (; n != 0 && n % 2 == 0; n /= 2)
  {
    ++f.twos;
  }
  for (; n != 0 && n % 3 == 0; n /= 3)
  {
    ++f.threes;
  }
  return f;
}

} // namespace

// How long a direct DFT pays, by target. Measured against the paths the plan
// would take otherwise (sigcpp-tune-headroom), at lengths with a prime factor
// above 13:
// - NEON (Cortex-A53): ahead at every such length to 100 in float, odd or
//   even (1.03-1.57x at the even ones, which go to Bluestein otherwise), and
//   in double but for a few within 7%.
// - SSE4.1 and AVX2, float: the odd lengths from 71 up lost to Bluestein by
//   11-23% (71, 73, 79, 93) or tied with it; the even ones tied or lost.
// - Scalar: from 37 up in float Bluestein, Stockham or decimation in time
//   won, by up to 3.8x where n is composite (85, 95); in double only the
//   composites lost.
auto fft_direct_pays(std::size_t n, float) noexcept -> bool
{
  switch (active_arch())
  {
  case arch_e::neon64:
    return true;
  case arch_e::scalar:
    return n <= 36;
  default:
    return n % 2 != 0 && n <= 70;
  }
}

auto fft_direct_pays(std::size_t n, double) noexcept -> bool
{
  // With scalar decimation in time on NEON, Bluestein (whose convolution runs
  // it) beat the direct DFT from 79 up, by up to 1.20x (93, 94), except at
  // 97, where it ran 0.91x (best of seven passes, every length 67-100).
  if (f64_table().arch == arch_e::neon64 && f64_scalar_dit())
  {
    return n <= 78 || n == 97;
  }
  if (f64_table().arch != arch_e::scalar || n <= 66)
  {
    return true;
  }
  // Past 66 on the scalar target, only where the rest of n after its largest
  // prime is below 4, so the plan has no Stockham or decimation-in-time route
  // and would go to Bluestein: x86 kept 1.03-1.3x there; the composites (68,
  // 76, 85, 92, 95) lost 2-3.8x.
  std::size_t rest = n;
  std::size_t largest = 1;
  for (std::size_t p = 2; p * p <= rest; ++p)
  {
    for (; rest % p == 0; rest /= p)
    {
      largest = p;
    }
  }
  largest = std::max(largest, rest);
  return n / largest < 4;
}

// On a Cortex-A53 Stockham stages beat decimation in time at four times an
// odd number: measured with sigcpp-tune-headroom, NEON at 1 GHz, 1.04-1.14x at
// 45 such lengths in float to 1012 and 1.04-1.15x in double to 476 (36, 44,
// 124-476). Not where the odd part has 27 or more as a factor (540, 756, 972:
// 0.91-0.96x), nor a single 3 beside a 5 or a 7 (300, 420, 588, 660:
// 0.93-0.96x), nor in double past 500 (900: 0.94x). With more factors of 2
// decimation in time won, by up to 1.3x (648, 792, 864). On SSE4.1 and AVX2
// decimation in time won at all but a handful of lengths. A Stockham plan
// needs 2n points of scratch where decimation in time needs n.
namespace
{
[[nodiscard]] auto neon_prefers_stockham(std::size_t n, std::size_t max_n) noexcept -> bool
{
  const factors_t f = factor_23(n);
  if (n > max_n || f.twos != 2 || n == 4 || f.threes > 2)
  {
    return false;
  }
  return !(f.threes == 1 && (n % 5 == 0 || n % 7 == 0));
}
} // namespace

auto fft_prefers_stockham(std::size_t n, float) noexcept -> bool
{
  return active_arch() == arch_e::neon64 && neon_prefers_stockham(n, 1024);
}

auto fft_prefers_stockham(std::size_t n, double) noexcept -> bool
{
  // With scalar decimation in time (f64_mode() 1) 500 ran 1.17x faster by
  // it; the rest of the lengths the rule picks were within 5% either way.
  return active_arch() == arch_e::neon64 && neon_prefers_stockham(n, f64_scalar_dit() ? 496 : 500);
}

// Bytes of array from which four steps beat the whole-array passes, measured
// with tools/tune_headroom.cpp, every split near the square root tried.
//
// Cortex-A53 (32 KB L1, 512 KB L2 shared by four cores), 2.016 GHz, gain of
// the best four-step split over the route the planner took:
//   float,  DIT:      45360 (354 KB) 1.00, 61440 (480 KB) 1.48, 90720 1.58,
//                     160000 1.89, 405000 1.56
//   float,  Stockham: 9375 (73 KB) 1.00, 12250 (96 KB) 1.00, 13122 (103 KB)
//                     0.96-1.09 over runs, 18750 1.40, 42525 1.85, 54675
//                     2.21, 109350 2.32
//   double, DIT:      10000 (156 KB) 1.00, 12288 (192 KB) 1.01, 16384 (256
//                     KB) 1.27, 20000 1.39, 32000 1.59, 65536 1.73, 1M 3.0;
//                     powers of two from 4096 (64 KB) 1.10, 8192 1.18
//   double, Stockham: 6561 (103 KB) 1.00, 9375 (146 KB) 1.48, 12250 1.52,
//                     13122 1.99, 54675 3.27
// With scalar decimation in time and split Stockham stages (f64_mode() 1,
// the Cortex-A53 default), double, every 7-smooth length from 4096 to 32768
// and 46 to 1M: four steps over Stockham 0.71-0.98 below 6615 (103 KB), then
// 1.13 at 7203, 1.75 at 7875, 1.5-3.1 beyond; over decimation in time
// 0.6-0.99 to 28000 at most lengths (20000 0.73, 22500 0.69), mixed from
// 28672 (448 KB, 0.80-1.44, most above 1.05), 1.0-2.3 from 32768 to 1M.
// Multiples of 4096 lead from 8192 (1.15; 20480 1.22, 24576 1.37;
// 16384 0.98).
// Intel Core Ultra 7 155H (2 MB L2 a P-core), AVX2: none in float to 1M;
// in double none to 430080, and from 917504 (14 MB) only some splits win
// (1M: 512 x 2048 1.25, but 1024 x 1024, the planner's split, 0.85), so x86
// keeps its whole-array passes.
namespace
{
[[nodiscard]] auto largest_prime_factor(std::size_t n) noexcept -> std::size_t
{
  std::size_t largest = 1;
  for (std::size_t p = 2; p * p <= n; ++p)
  {
    for (; n % p == 0; n /= p)
    {
      largest = p;
    }
  }
  return std::max(largest, n);
}
} // namespace

auto fft_prefers_fourstep(std::size_t n, bool via_stockham, float) noexcept -> bool
{
  const std::size_t bytes = n * 8;
  if (active_arch() == arch_e::neon64)
  {
    return bytes >= (via_stockham ? std::size_t{128} << 10 : std::size_t{384} << 10);
  }
  return false;
}

auto fft_prefers_fourstep(std::size_t n, bool via_stockham, double) noexcept -> bool
{
  const std::size_t bytes = n * 16;
  if (active_arch() == arch_e::neon64 && f64_scalar_dit())
  {
    if (via_stockham)
    {
      return bytes >= (std::size_t{112} << 10);
    }
    if (largest_prime_factor(n) < 11)
    {
      return bytes >= ((n % 4096 == 0) ? std::size_t{64} << 10 : std::size_t{448} << 10);
    }
    // A radix-11 or larger stage keeps its passes in NEON (fft_dit), so the
    // all-NEON thresholds below hold: 26624 = 13 x 2048 (416 KB) ran 1.37x
    // as fast as FFTW by four steps and 0.88x by the whole-array passes.
  }
  if (active_arch() == arch_e::neon64)
  {
    if (via_stockham)
    {
      return bytes >= (std::size_t{128} << 10);
    }
    const bool pow2 = (n & (n - 1)) == 0;
    return bytes >= (pow2 ? std::size_t{64} << 10 : std::size_t{256} << 10);
  }
  return false;
}

auto fft_twopass(
    const std::complex<float>* in,
    std::complex<float>* out,
    std::size_t n1,
    std::size_t n2,
    const float* tw,
    std::complex<float>* tmp,
    bool inverse) noexcept -> void
{
  const auto fn = active_table().fft_twopass_cf32;
  if (fn != nullptr && in != nullptr && out != nullptr && tw != nullptr && tmp != nullptr)
  {
    fn(in, out, n1, n2, tw, tmp, inverse);
  }
}

auto fft_twopass(
    const std::complex<double>* in,
    std::complex<double>* out,
    std::size_t n1,
    std::size_t n2,
    const double* tw,
    std::complex<double>* tmp,
    bool inverse) noexcept -> void
{
  const auto fn = f64_table().fft_twopass_cf64;
  if (fn != nullptr && in != nullptr && out != nullptr && tw != nullptr && tmp != nullptr)
  {
    fn(in, out, n1, n2, tw, tmp, inverse);
  }
}

auto fft_direct(
    const std::complex<float>* in,
    std::complex<float>* out,
    std::size_t n,
    const float* c,
    const float* s,
    std::size_t hp,
    bool inverse) noexcept -> void
{
  if (in != nullptr && out != nullptr && c != nullptr && s != nullptr && n <= detail::DIRECT_MAX_N)
  {
    active_table().fft_direct_cf32(in, out, n, c, s, hp, inverse);
  }
}

auto fft_direct(
    const std::complex<double>* in,
    std::complex<double>* out,
    std::size_t n,
    const double* c,
    const double* s,
    std::size_t hp,
    bool inverse) noexcept -> void
{
  if (in != nullptr && out != nullptr && c != nullptr && s != nullptr && n <= detail::DIRECT_MAX_N)
  {
    f64_table().fft_direct_cf64(in, out, n, c, s, hp, inverse);
  }
}

auto fft_small_kernel(std::size_t n, float) noexcept
    -> void (*)(const std::complex<float>* in, std::complex<float>* out, bool inverse) noexcept
{
  return n <= sig::detail::fft_small::MAX_N ? (*active_table().fft_small_cf32)[n] : nullptr;
}

auto fft_small_kernel(std::size_t n, double) noexcept
    -> void (*)(const std::complex<double>* in, std::complex<double>* out, bool inverse) noexcept
{
  return n <= sig::detail::fft_small::MAX_N ? (*f64_table().fft_small_cf64)[n] : nullptr;
}

auto fft_small(const std::complex<float>* in, std::complex<float>* out, std::size_t n, bool inverse) noexcept -> bool
{
  if (in == nullptr || out == nullptr || n > sig::detail::fft_small::MAX_N)
  {
    return false;
  }
  const auto kernel = (*active_table().fft_small_cf32)[n];
  if (kernel == nullptr)
  {
    return false;
  }
  kernel(in, out, inverse);
  return true;
}

auto fft_small(const std::complex<double>* in, std::complex<double>* out, std::size_t n, bool inverse) noexcept -> bool
{
  if (in == nullptr || out == nullptr || n > sig::detail::fft_small::MAX_N)
  {
    return false;
  }
  const auto kernel = (*f64_table().fft_small_cf64)[n];
  if (kernel == nullptr)
  {
    return false;
  }
  kernel(in, out, inverse);
  return true;
}

auto fft_stockham_stage(
    const std::complex<float>* src,
    std::complex<float>* dst,
    const std::complex<float>* twiddles,
    std::size_t radix,
    std::size_t sub_len,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  if (src != nullptr && dst != nullptr && twiddles != nullptr && sub_len > 0 && next_stride > 0)
  {
    active_table().fft_stockham_stage_cf32(src, dst, twiddles, radix, sub_len, next_stride, inverse);
  }
}

auto fft_stockham_stage(
    const std::complex<double>* src,
    std::complex<double>* dst,
    const std::complex<double>* twiddles,
    std::size_t radix,
    std::size_t sub_len,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  if (src != nullptr && dst != nullptr && twiddles != nullptr && sub_len > 0 && next_stride > 0)
  {
    active_table().fft_stockham_stage_cf64(src, dst, twiddles, radix, sub_len, next_stride, inverse);
  }
}

auto ldpc_qc_layer_f32(
    float* post_rot,
    float* c2v_base,
    std::size_t deg,
    std::size_t z,
    float norm_factor,
    float offset_beta) noexcept -> void
{
  if (post_rot != nullptr && c2v_base != nullptr && deg > 0 && z > 0)
  {
    active_table().ldpc_qc_layer_f32(post_rot, c2v_base, deg, z, norm_factor, offset_beta);
  }
}

auto turbo_lte_siso_f32(
    const float* sys,
    const float* apriori,
    const float* par,
    const float* tail6,
    std::size_t k,
    float ext_scale,
    bool exact_log_map,
    float* alpha_scratch,
    float* ext_out,
    float* app_out) noexcept -> void
{
  if (sys != nullptr && apriori != nullptr && par != nullptr && tail6 != nullptr && k > 0 &&
      alpha_scratch != nullptr && ext_out != nullptr && app_out != nullptr)
  {
    active_table().turbo_lte_siso_f32(sys, apriori, par, tail6, k, ext_scale, exact_log_map, alpha_scratch, ext_out, app_out);
  }
}

auto polar_batch_hard(const float* llr, uint8_t* psum, std::size_t count) noexcept -> void
{
  if (count > 0)
  {
    active_table().polar_batch_hard_u8(llr, psum, count);
  }
}

auto polar_batch_llr_sum(const float* llr, std::size_t len, std::size_t batch, float* sums) noexcept -> void
{
  if (batch > 0)
  {
    active_table().polar_batch_llr_sum_f32(llr, len, batch, sums);
  }
}

auto polar_batch_spc(
    const float* llr,
    uint8_t* psum,
    std::size_t len,
    std::size_t batch,
    uint8_t* parity,
    uint32_t* argmin) noexcept -> void
{
  if (len > 0 && batch > 0 && batch <= 16)
  {
    active_table().polar_batch_spc_u8(llr, psum, len, batch, parity, argmin);
  }
}

auto turbo_lte_siso_batch_f32(
    const float* sys,
    const float* apriori,
    const float* par,
    const float* tail6,
    std::size_t k,
    std::size_t batch,
    float ext_scale,
    bool exact_log_map,
    float* alpha_scratch,
    float* ext_out,
    float* app_out) noexcept -> void
{
  if (k > 0 && batch > 0 && batch <= 16)
  {
    active_table().turbo_lte_siso_batch_f32(
        sys, apriori, par, tail6, k, batch, ext_scale, exact_log_map, alpha_scratch, ext_out, app_out);
  }
}

auto adaptive_fir_eval_cf32(
    const std::complex<float>* win,
    const std::complex<float>* weights,
    std::size_t n,
    std::complex<float>* y_out,
    float* energy_out) noexcept -> void
{
  if (n > 0)
  {
    active_table().adaptive_fir_eval_cf32(win, weights, n, y_out, energy_out);
  }
  else
  {
    *y_out = {};
    *energy_out = 0.0F;
  }
}

auto fir_block_cf32(
    const std::complex<float>* in,
    const float* taps_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t in_stride,
    std::size_t out_stride,
    std::complex<float>* out) noexcept -> void
{
  if (count > 0 && n_taps > 0 && in_stride > 0 && out_stride > 0)
  {
    active_table().fir_block_cf32(in, taps_dup, n_taps, count, in_stride, out_stride, out);
  }
}

auto fir_block_gather_cf32(
    const std::complex<float>* const* windows,
    const float* bank_dup,
    std::size_t n_taps,
    std::size_t count,
    std::size_t arm_stride,
    std::complex<float>* out) noexcept -> void
{
  if (count > 0 && n_taps > 0)
  {
    active_table().fir_block_gather_cf32(windows, bank_dup, n_taps, count, arm_stride, out);
  }
}

auto fir_block_f32(
    const float* in,
    const float* taps,
    std::size_t n_taps,
    std::size_t count,
    std::size_t in_stride,
    std::size_t out_stride,
    float* out) noexcept -> void
{
  if (count > 0 && n_taps > 0 && in_stride > 0 && out_stride > 0)
  {
    active_table().fir_block_f32(in, taps, n_taps, count, in_stride, out_stride, out);
  }
}

// xcorr_plan_t's time model, fitted by tools/xcorr_fit.py to
// `sigcpp-xcorr-vs-ref --tune` (docs/evidence/2026-12-16c/): x86 on a Core
// Ultra 7 155H, one core, each target forced in turn; NEON on the Uno Q's
// Cortex-A53 at 2.016 GHz. AVX-512 was not available to measure and uses the
// AVX2 figures; other NEON cores use the A53's. Order: f32, cf32, f64, cf64.
namespace
{

using xc = xcorr_cost_t;

constexpr xc XCORR_COST_AVX2[4] = {
    {.mac_ns = 0.02936, .lag_ns = 0.0467, .call_ns = 28.26, .fft_ns = 0.07431, .point_ns = 0.8498,
     .transform_ns = 16.63, .edge_ns = 0.2909, .fft_big_ns = 0.05903, .big_bytes = 131072},
    {.mac_ns = 0.07753, .lag_ns = 0.1462, .call_ns = 37.33, .fft_ns = 0.08333, .point_ns = 0, .transform_ns = 11.14,
     .edge_ns = 0.6263, .fft_big_ns = 0.07753, .big_bytes = 262144},
    {.mac_ns = 0.0573, .lag_ns = 0.09509, .call_ns = 27.98, .fft_ns = 0.2132, .point_ns = 0.5015,
     .transform_ns = 15.56, .edge_ns = 0.5563, .fft_big_ns = 0.1691, .big_bytes = 262144},
    {.mac_ns = 0.1423, .lag_ns = 0.3518, .call_ns = 36.18, .fft_ns = 0.194, .point_ns = 0, .transform_ns = 14.5,
     .edge_ns = 1.179, .fft_big_ns = 0.2499, .big_bytes = 524288},
};

constexpr xc XCORR_COST_SSE41[4] = {
    {.mac_ns = 0.05097, .lag_ns = 0.08286, .call_ns = 35.58, .fft_ns = 0.148, .point_ns = 0.6993,
     .transform_ns = 14.44, .edge_ns = 0.05097, .fft_big_ns = 0.08903, .big_bytes = 131072},
    {.mac_ns = 0.1857, .lag_ns = 0.3207, .call_ns = 24.48, .fft_ns = 0.1455, .point_ns = 0, .transform_ns = 10.79,
     .edge_ns = 0.1857, .fft_big_ns = 0.06418, .big_bytes = 32768},
    {.mac_ns = 0.08774, .lag_ns = 0.2783, .call_ns = 26.07, .fft_ns = 0.3537, .point_ns = 0.2964,
     .transform_ns = 13.58, .edge_ns = 0.08774, .fft_big_ns = 0.2243, .big_bytes = 262144},
    {.mac_ns = 0.333, .lag_ns = 0.7422, .call_ns = 29.01, .fft_ns = 0.3129, .point_ns = 0, .transform_ns = 6.014,
     .edge_ns = 0.333, .fft_big_ns = 0.3492, .big_bytes = 524288},
};

constexpr xc XCORR_COST_SCALAR[4] = {
    {.mac_ns = 0.2204, .lag_ns = 0.121, .call_ns = 25.04, .fft_ns = 0.4638, .point_ns = 0.6024, .transform_ns = 12.1,
     .edge_ns = 1.314, .fft_big_ns = 0.1391, .big_bytes = 131072},
    {.mac_ns = 0.9426, .lag_ns = 0.4399, .call_ns = 28.03, .fft_ns = 0.4535, .point_ns = 0, .transform_ns = 4.561,
     .edge_ns = 7.696, .fft_big_ns = 0.1758, .big_bytes = 262144},
    {.mac_ns = 0.1313, .lag_ns = 0.2723, .call_ns = 28.47, .fft_ns = 0.578, .point_ns = 0.0745, .transform_ns = 9.705,
     .edge_ns = 0.1313, .fft_big_ns = 0.184, .big_bytes = 262144},
    {.mac_ns = 0.7321, .lag_ns = 0.6141, .call_ns = 31.88, .fft_ns = 0.5094, .point_ns = 0, .transform_ns = 0,
     .edge_ns = 0.7321, .fft_big_ns = 0.2973, .big_bytes = 524288},
};

constexpr xc XCORR_COST_A53[4] = {
    {.mac_ns = 0.6539, .lag_ns = 0.7, .call_ns = 285.4, .fft_ns = 2.243, .point_ns = 0, .transform_ns = 164.2,
     .edge_ns = 2.41, .fft_big_ns = 4.13, .big_bytes = 131072},
    {.mac_ns = 1.492, .lag_ns = 2.852, .call_ns = 205.3, .fft_ns = 1.626, .point_ns = 0, .transform_ns = 71.56,
     .edge_ns = 1.492, .fft_big_ns = 4.341, .big_bytes = 262144},
    {.mac_ns = 1.241, .lag_ns = 1.481, .call_ns = 223.9, .fft_ns = 3.741, .point_ns = 2.469, .transform_ns = 132.7,
     .edge_ns = 1.241, .fft_big_ns = 3.898, .big_bytes = 65536},
    {.mac_ns = 2.999, .lag_ns = 5.086, .call_ns = 199.7, .fft_ns = 3.25, .point_ns = 0, .transform_ns = 63.82,
     .edge_ns = 2.999, .fft_big_ns = 4.884, .big_bytes = 131072},
};

} // namespace

auto xcorr_cost(bool is_double, bool is_complex) noexcept -> xcorr_cost_t
{
  const std::size_t i = (is_double ? 2U : 0U) + (is_complex ? 1U : 0U);
  if (active_arch() == arch_e::neon64)
  {
    return XCORR_COST_A53[i];
  }
  switch ((is_double ? f64_table() : active_table()).arch)
  {
  case arch_e::avx512:
  case arch_e::avx2:
    return XCORR_COST_AVX2[i];
  case arch_e::sse41:
    return XCORR_COST_SSE41[i];
  default:
    return XCORR_COST_SCALAR[i];
  }
}

auto fft_colpass(
    const std::complex<float>* in,
    std::complex<float>* out,
    std::size_t n1,
    std::size_t n2,
    std::size_t ld,
    const std::complex<float>* hi,
    const std::complex<float>* lo,
    unsigned lo_bits,
    const std::complex<float>* wl,
    bool inverse) noexcept -> void
{
  active_table().fft_colpass_cf32(in, out, n1, n2, ld, hi, lo, lo_bits, wl, inverse);
}

auto fft_colpass(
    const std::complex<double>* in,
    std::complex<double>* out,
    std::size_t n1,
    std::size_t n2,
    std::size_t ld,
    const std::complex<double>* hi,
    const std::complex<double>* lo,
    unsigned lo_bits,
    const std::complex<double>* wl,
    bool inverse) noexcept -> void
{
  f64_table().fft_colpass_cf64(in, out, n1, n2, ld, hi, lo, lo_bits, wl, inverse);
}

auto fft_colpass_split(std::size_t /*n*/, float) noexcept -> std::size_t
{
  return 0;
}

// AVX2 (and AVX-512, which runs the AVX2 FFT kernels) in double, from 240000
// points: there the whole-array passes of the decimation-in-time and Stockham
// routes spill the 2 MB L2, and against them the column pass plus contiguous
// rows ran 1.07-1.35x as fast at 18 of the 19 lengths of the sweep from
// 248832 to 1M with n2 a multiple of 8 (Core Ultra 7 155H; 233280 0.98x,
// 181440 1.02x, below that slower), and 1.12-1.29x at 337500, 405000, 595350
// and 675000 once the last group could overlap. The column length is the
// first of 16, 12, 18, 15, 8, 10, 9, 14, 6 that divides n: at each length of
// that sweep within 11% of the best codelet length (the planner's split and
// the forced ones were timed separately, a few percent apart even for one
// split; docs/evidence/2026-12-16d). SSE4.1 gained nothing (0.4-0.6x of FFTW
// either way), the Cortex-A53 has its own four-step thresholds, and float is
// not measured.
auto fft_colpass_split(std::size_t n, double) noexcept -> std::size_t
{
  const arch_e a = f64_table().arch;
  if ((a != arch_e::avx2 && a != arch_e::avx512) || n < 240000)
  {
    return 0;
  }
  for (const std::size_t n1 : {16, 12, 18, 15, 8, 10, 9, 14, 6})
  {
    if (n % n1 == 0)
    {
      return n1;
    }
  }
  return 0;
}

auto fs_transpose(
    const std::complex<float>* src,
    std::size_t src_stride,
    std::complex<float>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void
{
  active_table().fs_transpose_cf32(src, src_stride, dst, dst_stride, rows, cols);
}

auto fs_twiddle(
    const std::complex<float>* in,
    std::complex<float>* out,
    const std::complex<float>* hi,
    const std::complex<float>* lo,
    std::size_t n,
    std::size_t low,
    bool inverse) noexcept -> void
{
  active_table().fs_twiddle_cf32(in, out, hi, lo, n, low, inverse);
}

auto fs_transpose(
    const std::complex<double>* src,
    std::size_t src_stride,
    std::complex<double>* dst,
    std::size_t dst_stride,
    std::size_t rows,
    std::size_t cols) noexcept -> void
{
  f64_table().fs_transpose_cf64(src, src_stride, dst, dst_stride, rows, cols);
}

auto fs_twiddle(
    const std::complex<double>* in,
    std::complex<double>* out,
    const std::complex<double>* hi,
    const std::complex<double>* lo,
    std::size_t n,
    std::size_t low,
    bool inverse) noexcept -> void
{
  f64_table().fs_twiddle_cf64(in, out, hi, lo, n, low, inverse);
}

auto rfft_twist(
    const std::complex<float>* in,
    const std::complex<float>* tw,
    std::complex<float>* out,
    std::size_t m,
    std::size_t k_end,
    bool inverse) noexcept -> void
{
  active_table().rfft_twist_cf32(in, tw, out, m, k_end, inverse);
}

auto rfft_twist(
    const std::complex<double>* in,
    const std::complex<double>* tw,
    std::complex<double>* out,
    std::size_t m,
    std::size_t k_end,
    bool inverse) noexcept -> void
{
  f64_table().rfft_twist_cf64(in, tw, out, m, k_end, inverse);
}

auto xcorr_direct_shape(bool is_double, bool is_complex) noexcept -> xcorr_direct_shape_t
{
  const auto& t = is_double ? f64_table() : active_table();
  const std::size_t i = (is_double ? 2U : 0U) + (is_complex ? 1U : 0U);
  return {.block_lags = t.xcorr_block_lags[i], .edge_pad = static_cast<std::size_t>(detail::XCORR_EDGE_PAD)};
}

auto xcorr_direct(
    const float* x,
    std::size_t nx,
    const float* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    float* out) noexcept -> void
{
  if (count > 0)
  {
    active_table().xcorr_direct_f32(x, nx, y, ny, lo, count, out);
  }
}

auto xcorr_direct(
    const std::complex<float>* x,
    std::size_t nx,
    const std::complex<float>* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    std::complex<float>* out) noexcept -> void
{
  if (count > 0)
  {
    active_table().xcorr_direct_cf32(x, nx, y, ny, lo, count, out);
  }
}

auto xcorr_direct(
    const double* x,
    std::size_t nx,
    const double* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    double* out) noexcept -> void
{
  if (count > 0)
  {
    f64_table().xcorr_direct_f64(x, nx, y, ny, lo, count, out);
  }
}

auto xcorr_direct(
    const std::complex<double>* x,
    std::size_t nx,
    const std::complex<double>* y,
    std::size_t ny,
    std::ptrdiff_t lo,
    std::size_t count,
    std::complex<double>* out) noexcept -> void
{
  if (count > 0)
  {
    f64_table().xcorr_direct_cf64(x, nx, y, ny, lo, count, out);
  }
}

auto resamp_arb_block(
    const std::complex<float>* in,
    const float* bank_rev,
    const float* diff_rev,
    const uint32_t* pos,
    const uint32_t* arm,
    const float* frac,
    std::size_t count,
    std::size_t taps,
    bool interpolated,
    std::complex<float>* out) noexcept -> void
{
  if (count > 0 && taps > 0)
  {
    active_table().resamp_arb_block_cf32(in, bank_rev, diff_rev, pos, arm, frac, count, taps, interpolated, out);
  }
}

auto resamp_arb_block(
    const float* in,
    const float* bank_rev,
    const float* diff_rev,
    const uint32_t* pos,
    const uint32_t* arm,
    const float* frac,
    std::size_t count,
    std::size_t taps,
    bool interpolated,
    float* out) noexcept -> void
{
  if (count > 0 && taps > 0)
  {
    active_table().resamp_arb_block_f32(in, bank_rev, diff_rev, pos, arm, frac, count, taps, interpolated, out);
  }
}

auto fm_discriminate(
    std::span<const std::complex<float>> in,
    std::complex<float> prev,
    float gain,
    std::span<float> out) noexcept -> void
{
  const std::size_t n = std::min(in.size(), out.size());
  if (n > 0)
  {
    active_table().fm_discriminate_cf32(in.data(), prev, gain, out.data(), n);
  }
}

auto fm_modulate(std::span<const float> in, float scale, uint32_t& phase_inout,
                 std::span<std::complex<float>> out) noexcept -> void
{
  const std::size_t n = std::min(in.size(), out.size());
  if (n > 0)
  {
    active_table().fm_modulate_cf32(in.data(), scale, phase_inout, out.data(), n);
  }
}

auto turbo_lte_tail_beta_i16(const int16_t* tail6, std::size_t batch, int16_t* beta_out) noexcept -> void
{
  // Three trellis steps over eight states: no ISA variant would pay for itself,
  // and the windowed decoder calls this once per half-iteration pair, not per
  // symbol.
  if (batch == TURBO_BATCH_I16)
  {
    detail::turbo_tail_beta_i16<TURBO_BATCH_I16>(tail6, beta_out);
  }
}

auto turbo_lte_siso_batch_i16(
    const int16_t* sys,
    const int16_t* apriori,
    const int16_t* par,
    const int16_t* tail6,
    std::size_t k,
    std::size_t batch,
    int16_t* alpha_scratch,
    int16_t* ext_out,
    int16_t* app_out,
    const turbo_window_bounds_t* bounds) noexcept -> void
{
  // Only the one width is instantiated; anything else would silently do nothing,
  // so reject it here rather than in the kernel.
  if (k > 0 && batch == 16)
  {
    active_table().turbo_lte_siso_batch_i16(
        sys, apriori, par, tail6, k, batch, alpha_scratch, ext_out, app_out, bounds);
  }
}

auto polar_batch_interleave(
    const float* src,
    std::size_t src_stride,
    float* dst,
    std::size_t n,
    std::size_t batch,
    std::size_t rows) noexcept -> void
{
  if (n > 0 && batch > 0 && rows <= batch)
  {
    active_table().polar_batch_interleave_f32(src, src_stride, dst, n, batch, rows);
  }
}

auto polar_batch_transform(uint8_t* bits, std::size_t n, std::size_t batch) noexcept -> void
{
  if (n > 1 && batch > 0)
  {
    active_table().polar_batch_transform_u8(bits, n, batch);
  }
}

auto fft_stockham_l1(
    const std::complex<float>* src,
    std::complex<float>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  // Upper bound is the largest radix the stage kernels implement; a radix past
  // it would otherwise be dropped here and leave the stage's output untouched.
  if (next_stride > 0 && radix >= 2 && radix <= 13)
  {
    active_table().fft_stockham_l1_cf32(src, dst, radix, next_stride, inverse);
  }
}

auto fft_stockham_l1(
    const std::complex<double>* src,
    std::complex<double>* dst,
    std::size_t radix,
    std::size_t next_stride,
    bool inverse) noexcept -> void
{
  // Upper bound is the largest radix the stage kernels implement; a radix past
  // it would otherwise be dropped here and leave the stage's output untouched.
  if (next_stride > 0 && radix >= 2 && radix <= 13)
  {
    active_table().fft_stockham_l1_cf64(src, dst, radix, next_stride, inverse);
  }
}

auto polar_f_minsum(
    const float* parent,
    float* child,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  if (count > 0)
  {
    active_table().polar_f_minsum_f32(parent, child, half, count);
  }
}

auto polar_g_step(
    const float* parent,
    const uint8_t* left_psum,
    float* child,
    uint8_t* parent_psum,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  if (count > 0)
  {
    active_table().polar_g_step_f32(parent, left_psum, child, parent_psum, half, count);
  }
}

auto polar_node_metrics(
    const float* llr,
    std::size_t len,
    float& p0_out,
    float& p1_out) noexcept -> void
{
  p0_out = 0.0f;
  p1_out = 0.0f;
  if (len > 0)
  {
    active_table().polar_node_metrics_f32(llr, len, &p0_out, &p1_out);
  }
}

auto polar_hard_decide(
    const float* llr,
    uint8_t* psum,
    float* mag,
    std::size_t len) noexcept -> uint32_t
{
  if (len == 0)
  {
    return 0U;
  }
  return active_table().polar_hard_decide_f32(llr, psum, mag, len);
}

auto polar_psum_combine(
    const uint8_t* child,
    uint8_t* parent,
    std::size_t half,
    std::size_t count) noexcept -> void
{
  if (count > 0)
  {
    active_table().polar_psum_combine_u8(child, parent, half, count);
  }
}

auto polar_transform_bytes(uint8_t* bits, std::size_t n) noexcept -> void
{
  if (n > 1)
  {
    active_table().polar_transform_u8(bits, n);
  }
}

auto viterbi_forward(
    const viterbi_trellis_t& trellis,
    std::span<const llr8_t> llrs,
    int16_t* metrics,
    int16_t* scratch,
    uint8_t* decisions,
    std::size_t row_bytes) noexcept -> int16_t*
{
  if (trellis.half_states == 0 || trellis.rate_inv < 2 || trellis.rate_inv > 4)
  {
    return metrics;
  }
  return active_table().viterbi_forward_i16(trellis, llrs.data(), llrs.size() / trellis.rate_inv, metrics, scratch, decisions, row_bytes);
}

auto crc32_ieee_update(
    uint32_t state,
    std::span<const uint8_t> bytes) noexcept -> uint32_t
{
  return bytes.empty() ? state : active_table().crc32_ieee(state, bytes.data(), bytes.size());
}

auto crc32c_update(
    uint32_t state,
    std::span<const uint8_t> bytes) noexcept -> uint32_t
{
  return bytes.empty() ? state : active_table().crc32c(state, bytes.data(), bytes.size());
}

} // namespace sig::simd
