// SPDX-License-Identifier: MIT
#include "sig/simd/dispatch.hpp"
#include "sig/simd/kernels.hpp"
#include "simd/target_table.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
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

} // namespace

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
    active_table().fft_dit_cf64(in, out, layout, first_dest, tw, scratch, inverse);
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
// measured faster.
constexpr std::array<std::size_t, 7> TWOPASS_FLOAT_SKIP = {104, 140, 168, 196, 208, 224, 252};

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
  if (!twopass_pays())
  {
    return {0, 0};
  }
  for (const std::size_t skip : TWOPASS_FLOAT_SKIP)
  {
    if (n == skip)
    {
      return {0, 0};
    }
  }
  return twopass_split(n);
}

auto fft_twopass_split(std::size_t n, double) noexcept -> std::array<std::size_t, 2>
{
  if (!twopass_pays())
  {
    return {0, 0};
  }
  return twopass_split(n);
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
  const auto fn = active_table().fft_twopass_cf64;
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
    active_table().fft_direct_cf64(in, out, n, c, s, hp, inverse);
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
  return n <= sig::detail::fft_small::MAX_N ? (*active_table().fft_small_cf64)[n] : nullptr;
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
  const auto kernel = (*active_table().fft_small_cf64)[n];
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

auto viterbi_acs_step(
    const int16_t* prev_metrics,
    const int8_t* sym_lut16,
    const uint8_t* out_lo_u0,
    const uint8_t* out_hi_u0,
    const uint8_t* out_lo_u1,
    const uint8_t* out_hi_u1,
    int16_t* next_metrics,
    uint8_t* decisions,
    std::size_t half_states) noexcept -> void
{
  if (half_states > 0)
  {
    active_table().viterbi_acs_i16(prev_metrics, sym_lut16, out_lo_u0, out_hi_u0, out_lo_u1, out_hi_u1, next_metrics, decisions, half_states);
  }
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
