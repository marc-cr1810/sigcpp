// SPDX-License-Identifier: MIT
#pragma once

#include "sig/core/config.hpp"

#if SIG_HOSTED

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>

#include "sig/core/error.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#endif

namespace sig
{

namespace detail
{

#if defined(__unix__) || defined(__APPLE__)

[[nodiscard]] inline auto create_anonymous_shm_fd(std::size_t byte_len) noexcept -> int
{
  int fd = -1;
#if defined(__linux__)
#if defined(MFD_CLOEXEC)
  fd = ::memfd_create("sigcpp_vmring", MFD_CLOEXEC);
#elif defined(SYS_memfd_create)
  fd = static_cast<int>(::syscall(SYS_memfd_create, "sigcpp_vmring", 1U));
#endif
#endif

#if !defined(__linux__)
  static std::atomic<uint64_t> s_shm_seq{1};
#endif
  if (fd < 0)
  {
    // POSIX `shm_open` fallback (macOS / BSD / older kernels), unlinked immediately.
    static std::atomic<uint64_t> s_fallback_seq{1};
    const uint64_t seq = s_fallback_seq.fetch_add(1, std::memory_order_relaxed);
    const auto pid = static_cast<uint64_t>(::getpid());

    std::array<char, 64> name{};
    // Format "/sigcpp_<pid>_<seq>" without snprintf locale overhead.
    std::size_t pos = 0;
    constexpr std::string_view PREFIX = "/sigcpp_";
    for (char c : PREFIX)
    {
      name[pos++] = c;
    }
    auto append_u64 = [&](uint64_t v) noexcept
    {
      std::array<char, 24> rev{};
      std::size_t rlen = 0;
      do
      {
        rev[rlen++] = static_cast<char>('0' + (v % 10));
        v /= 10;
      } while (v > 0);
      while (rlen > 0)
      {
        name[pos++] = rev[--rlen];
      }
    };
    append_u64(pid);
    name[pos++] = '_';
    append_u64(seq);
    name[pos] = '\0';

    fd = ::shm_open(name.data(), O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd >= 0)
    {
      (void)::shm_unlink(name.data());
    }
  }

  if (fd < 0)
  {
    return -1;
  }

  if (::ftruncate(fd, static_cast<off_t>(byte_len)) != 0)
  {
    (void)::close(fd);
    return -1;
  }
  return fd;
}

[[nodiscard]] inline auto map_mirrored_region(std::size_t min_bytes, std::size_t elem_size, std::size_t& out_byte_cap) noexcept -> void*
{
  const long raw_page = ::sysconf(_SC_PAGESIZE);
  const std::size_t page_bytes = (raw_page > 0) ? static_cast<std::size_t>(raw_page) : 4096U;

  // Using lcm(page_bytes, elem_size) guarantees `byte_cap` is simultaneously an
  // integer multiple of the OS MMU page size AND an exact integer multiple of
  // `sizeof(T)` (even for non-power-of-two structs like 12-byte or 24-byte frames).
  const std::size_t quantum = std::lcm(page_bytes, elem_size);
  const std::size_t target = std::max(min_bytes, quantum);
  const std::size_t rem = target % quantum;
  const std::size_t byte_cap = (rem == 0) ? target : (target + (quantum - rem));

  const int fd = create_anonymous_shm_fd(byte_cap);
  if (fd < 0)
  {
    return nullptr;
  }

  // Reserve a contiguous `2 * byte_cap` virtual address range, then overlay two
  // adjacent `MAP_SHARED | MAP_FIXED` views pointing at offset 0 of `fd`.
  void* base = ::mmap(nullptr, 2 * byte_cap, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (base == MAP_FAILED)
  {
    (void)::close(fd);
    return nullptr;
  }

  void* first = ::mmap(base, byte_cap, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
  if (first == MAP_FAILED)
  {
    (void)::munmap(base, 2 * byte_cap);
    (void)::close(fd);
    return nullptr;
  }

  auto* second_addr = static_cast<uint8_t*>(base) + byte_cap;
  void* second = ::mmap(second_addr, byte_cap, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);

  // Close `fd` immediately: the kernel retains the underlying pages for as long
  // as the two `mmap` VMAs remain mapped, avoiding open-fd exhaustion in large graphs.
  (void)::close(fd);

  if (second == MAP_FAILED)
  {
    (void)::munmap(base, 2 * byte_cap);
    return nullptr;
  }

  out_byte_cap = byte_cap;
  return base;
}

inline auto unmap_mirrored_region(void* base, std::size_t byte_cap) noexcept -> void
{
  if (base != nullptr && byte_cap > 0)
  {
    (void)::munmap(base, 2 * byte_cap);
  }
}

#endif // POSIX

} // namespace detail

// Lock-free POSIX double-mapped virtual memory circular buffer (SPSC & 1-to-N SPMC).
//
// Maps two adjacent virtual page ranges `[base, base + B)` and `[base + B, base + 2B)`
// onto the same physical memory pages. Consequently, BOTH `write_span()` and
// `read_span()` ALWAYS return a single contiguous `std::span<T>` of the entire
// available space/data — even across wrap-around boundaries — enabling direct
// zero-copy SIMD / FFT / FIR execution without split-chunk loops or bounce buffers.
template <typename T>
class vm_ring_buffer_t
{
  static_assert(std::is_trivially_copyable_v<T>, "vm_ring_buffer_t requires trivially copyable sample types");

public:
  static constexpr std::size_t MAX_READERS = 8;

  vm_ring_buffer_t() noexcept = default;

  explicit vm_ring_buffer_t(std::size_t min_capacity_elements, std::size_t num_readers = 1) noexcept
  {
    sig::detail::check_constructor_settings(configure(min_capacity_elements, num_readers));
  }

  [[nodiscard]] static auto create(
      std::size_t min_capacity_elements,
      std::size_t num_readers = 1) noexcept -> result_t<vm_ring_buffer_t>
  {
    vm_ring_buffer_t ring;
    const auto status = ring.configure(min_capacity_elements, num_readers);
    if (!status)
    {
      return std::unexpected(status.error());
    }
    return ring;
  }

  ~vm_ring_buffer_t() noexcept
  {
    release();
  }

  vm_ring_buffer_t(const vm_ring_buffer_t&) = delete;
  auto operator=(const vm_ring_buffer_t&) -> vm_ring_buffer_t& = delete;

  vm_ring_buffer_t(vm_ring_buffer_t&& other) noexcept
  {
    move_from(std::move(other));
  }

  auto operator=(vm_ring_buffer_t&& other) noexcept -> vm_ring_buffer_t&
  {
    if (this != &other)
    {
      release();
      move_from(std::move(other));
    }
    return *this;
  }

  [[nodiscard]] auto configure(
      std::size_t min_capacity_elements,
      std::size_t num_readers = 1) noexcept -> result_t<void>
  {
    if (min_capacity_elements == 0 || num_readers == 0 || num_readers > MAX_READERS)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    release();

#if defined(__unix__) || defined(__APPLE__)
    std::size_t byte_cap = 0;
    void* base = detail::map_mirrored_region(min_capacity_elements * sizeof(T), sizeof(T), byte_cap);
    if (base == nullptr)
    {
      return std::unexpected(error_e::out_of_memory);
    }

    m_ptr = static_cast<T*>(base);
    m_byte_cap = byte_cap;
    m_capacity = byte_cap / sizeof(T);
    m_num_readers = num_readers;
    reset();
    return {};
#else
    return std::unexpected(error_e::unsupported_operation);
#endif
  }

  // Register an additional independent fan-out reader cursor before streaming starts.
  [[nodiscard]] auto add_reader() noexcept -> result_t<std::size_t>
  {
    if (!valid())
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (m_num_readers >= MAX_READERS)
    {
      return std::unexpected(error_e::overflow);
    }
    const std::size_t id = m_num_readers++;
    const uint64_t cur_w = m_write_pos.load(std::memory_order_relaxed);
    m_readers[id].pos.store(cur_w, std::memory_order_relaxed);
    return id;
  }

  auto reset() noexcept -> void
  {
    m_write_pos.store(0, std::memory_order_relaxed);
    m_cached_min_read = 0;
    for (auto& r : m_readers)
    {
      r.pos.store(0, std::memory_order_relaxed);
    }
  }

  [[nodiscard]] auto valid() const noexcept -> bool
  {
    return m_ptr != nullptr && m_capacity > 0;
  }

  [[nodiscard]] auto capacity() const noexcept -> std::size_t
  {
    return m_capacity;
  }

  [[nodiscard]] auto byte_capacity() const noexcept -> std::size_t
  {
    return m_byte_cap;
  }

  [[nodiscard]] auto num_readers() const noexcept -> std::size_t
  {
    return m_num_readers;
  }

  [[nodiscard]] auto write_offset() const noexcept -> uint64_t
  {
    return m_write_pos.load(std::memory_order_acquire);
  }

  [[nodiscard]] auto read_offset(std::size_t reader_id = 0) const noexcept -> uint64_t
  {
    assert(reader_id < m_num_readers);
    return m_readers[reader_id].pos.load(std::memory_order_acquire);
  }

  [[nodiscard]] auto min_read_offset() const noexcept -> uint64_t
  {
    uint64_t min_r = m_readers[0].pos.load(std::memory_order_acquire);
    for (std::size_t i = 1; i < m_num_readers; ++i)
    {
      const uint64_t ri = m_readers[i].pos.load(std::memory_order_acquire);
      if (ri < min_r)
      {
        min_r = ri;
      }
    }
    return min_r;
  }

  // Producer: returns a single contiguous span covering all currently writable slots
  // (up to `capacity()` elements), transparently spanning physical wrap-around.
  [[nodiscard]] auto write_span() noexcept -> std::span<T>
  {
    if (!valid())
    {
      return {};
    }
    const uint64_t w = m_write_pos.load(std::memory_order_relaxed);
    if (m_cached_min_read < w)
    {
      m_cached_min_read = min_read_offset();
    }
    const std::size_t used = static_cast<std::size_t>(w - m_cached_min_read);
    const std::size_t avail = (used < m_capacity) ? (m_capacity - used) : 0U;
    const std::size_t idx = static_cast<std::size_t>(w % m_capacity);
    return {m_ptr + idx, avail};
  }

  // Producer: publish `count` samples previously written into `write_span()`.
  auto commit_write(std::size_t count) noexcept -> void
  {
    if (count == 0)
    {
      return;
    }
    const uint64_t w = m_write_pos.load(std::memory_order_relaxed);
    assert(count <= m_capacity - static_cast<std::size_t>(w - min_read_offset()));
    m_write_pos.store(w + count, std::memory_order_release);
  }

  // Convenience producer helper: copy as many items from `src` as fit and commit.
  auto push(std::span<const T> src) noexcept -> std::size_t
  {
    auto dst = write_span();
    const std::size_t n = std::min(src.size(), dst.size());
    if (n > 0)
    {
      std::copy_n(src.data(), n, dst.data());
      commit_write(n);
    }
    return n;
  }

  // Consumer `reader_id`: returns a single contiguous span covering all unread
  // samples available to this reader, transparently spanning physical wrap-around.
  [[nodiscard]] auto read_span(std::size_t reader_id = 0) const noexcept -> std::span<const T>
  {
    if (!valid() || reader_id >= m_num_readers)
    {
      return {};
    }
    const uint64_t r = m_readers[reader_id].pos.load(std::memory_order_relaxed);
    const uint64_t w = m_write_pos.load(std::memory_order_acquire);
    const std::size_t avail = (w >= r) ? static_cast<std::size_t>(w - r) : 0U;
    const std::size_t idx = static_cast<std::size_t>(r % m_capacity);
    return {m_ptr + idx, avail};
  }

  // Consumer `reader_id`: release `count` samples consumed from `read_span(reader_id)`.
  auto commit_read(std::size_t count, std::size_t reader_id = 0) noexcept -> void
  {
    if (count == 0)
    {
      return;
    }
    assert(reader_id < m_num_readers);
    const uint64_t r = m_readers[reader_id].pos.load(std::memory_order_relaxed);
    assert(r + count <= m_write_pos.load(std::memory_order_acquire));
    m_readers[reader_id].pos.store(r + count, std::memory_order_release);
  }

  // Convenience consumer helper: copy up to `dst.size()` items out and commit.
  auto pop(std::span<T> dst, std::size_t reader_id = 0) noexcept -> std::size_t
  {
    const auto src = read_span(reader_id);
    const std::size_t n = std::min(src.size(), dst.size());
    if (n > 0)
    {
      std::copy_n(src.data(), n, dst.data());
      commit_read(n, reader_id);
    }
    return n;
  }

private:
  struct alignas(CACHE_LINE_BYTES) reader_cursor_t
  {
    std::atomic<uint64_t> pos{0};
  };

  auto release() noexcept -> void
  {
#if defined(__unix__) || defined(__APPLE__)
    if (m_ptr != nullptr)
    {
      detail::unmap_mirrored_region(m_ptr, m_byte_cap);
    }
#endif
    m_ptr = nullptr;
    m_byte_cap = 0;
    m_capacity = 0;
    m_num_readers = 0;
  }

  auto move_from(vm_ring_buffer_t&& other) noexcept -> void
  {
    m_ptr = std::exchange(other.m_ptr, nullptr);
    m_byte_cap = std::exchange(other.m_byte_cap, 0);
    m_capacity = std::exchange(other.m_capacity, 0);
    m_num_readers = std::exchange(other.m_num_readers, 0);

    const uint64_t w = other.m_write_pos.load(std::memory_order_relaxed);
    m_write_pos.store(w, std::memory_order_relaxed);
    m_cached_min_read = other.m_cached_min_read;
    other.m_write_pos.store(0, std::memory_order_relaxed);
    other.m_cached_min_read = 0;

    for (std::size_t i = 0; i < MAX_READERS; ++i)
    {
      const uint64_t r = other.m_readers[i].pos.load(std::memory_order_relaxed);
      m_readers[i].pos.store(r, std::memory_order_relaxed);
      other.m_readers[i].pos.store(0, std::memory_order_relaxed);
    }
  }

  T* m_ptr = nullptr;
  std::size_t m_byte_cap = 0;
  std::size_t m_capacity = 0;
  std::size_t m_num_readers = 0;

  alignas(CACHE_LINE_BYTES) std::atomic<uint64_t> m_write_pos{0};
  uint64_t m_cached_min_read = 0;
  std::array<reader_cursor_t, MAX_READERS> m_readers{};
};

} // namespace sig

#endif // SIG_HOSTED
