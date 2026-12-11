// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <new>
#include <span>
#include <type_traits>
#include <utility>

#include "sig/core/config.hpp"
#include "sig/core/error.hpp"

namespace sig
{

// Freestanding, zero-heap, SIMD-aligned fixed buffer.
template <typename T, std::size_t N, std::size_t Align = SIMD_ALIGN_BYTES>
class alignas(Align) static_buffer_t
{
  static_assert(std::is_trivially_copyable_v<T>, "DSP sample buffers require trivially copyable element types");
  static_assert((Align & (Align - 1)) == 0 && Align >= alignof(T), "Alignment must be a power of two >= alignof(T)");

public:
  constexpr static_buffer_t() noexcept = default;

  [[nodiscard]] static constexpr auto size() noexcept -> std::size_t
  {
    return N;
  }

  [[nodiscard]] static constexpr auto alignment() noexcept -> std::size_t
  {
    return Align;
  }

  [[nodiscard]] constexpr auto data() noexcept -> T*
  {
    return m_data.data();
  }

  [[nodiscard]] constexpr auto data() const noexcept -> const T*
  {
    return m_data.data();
  }

  [[nodiscard]] constexpr auto span() noexcept -> std::span<T, N>
  {
    return std::span<T, N>{m_data};
  }

  [[nodiscard]] constexpr auto span() const noexcept -> std::span<const T, N>
  {
    return std::span<const T, N>{m_data};
  }

  constexpr operator std::span<T>() noexcept
  {
    return m_data;
  }

  constexpr operator std::span<const T>() const noexcept
  {
    return m_data;
  }

  [[nodiscard]] constexpr auto operator[](std::size_t idx) noexcept -> T&
  {
    return m_data[idx];
  }

  [[nodiscard]] constexpr auto operator[](std::size_t idx) const noexcept -> const T&
  {
    return m_data[idx];
  }

  constexpr auto fill(const T& value) noexcept -> void
  {
    m_data.fill(value);
  }

  [[nodiscard]] constexpr auto begin() noexcept -> T*
  {
    return m_data.data();
  }

  [[nodiscard]] constexpr auto end() noexcept -> T*
  {
    return m_data.data() + N;
  }

  [[nodiscard]] constexpr auto begin() const noexcept -> const T*
  {
    return m_data.data();
  }

  [[nodiscard]] constexpr auto end() const noexcept -> const T*
  {
    return m_data.data() + N;
  }

private:
  std::array<T, N> m_data{};
};

#if SIG_HOSTED

// Hosted RAII buffer with guaranteed cache-line / AVX-512 alignment.
//
// std::vector<float> only guarantees alignof(float) == 4 bytes, forcing
// unaligned vector loads/stores or alignment prologues. aligned_buffer_t
// allocates once via C++17 over-aligned operator new (nothrow) and never
// reallocates implicitly.
template <typename T, std::size_t Align = SIMD_ALIGN_BYTES>
class aligned_buffer_t
{
  static_assert(std::is_trivially_copyable_v<T>, "DSP sample buffers require trivially copyable element types");
  static_assert((Align & (Align - 1)) == 0 && Align >= alignof(T), "Alignment must be a power of two >= alignof(T)");

public:
  aligned_buffer_t() noexcept = default;

  explicit aligned_buffer_t(std::size_t count, const T& init = T{}) noexcept
  {
    if (resize(count))
    {
      fill(init);
    }
  }

  ~aligned_buffer_t() noexcept
  {
    release();
  }

  aligned_buffer_t(aligned_buffer_t&& other) noexcept
      : m_ptr(std::exchange(other.m_ptr, nullptr)),
        m_size(std::exchange(other.m_size, 0))
  {
  }

  auto operator=(aligned_buffer_t&& other) noexcept -> aligned_buffer_t&
  {
    if (this != &other)
    {
      release();
      m_ptr = std::exchange(other.m_ptr, nullptr);
      m_size = std::exchange(other.m_size, 0);
    }
    return *this;
  }

  aligned_buffer_t(const aligned_buffer_t&) = delete;
  auto operator=(const aligned_buffer_t&) -> aligned_buffer_t& = delete;

  [[nodiscard]] auto resize(std::size_t count, const T& init = T{}) noexcept -> bool
  {
    if (count == m_size)
    {
      return true;
    }
    if (count == 0)
    {
      release();
      return true;
    }

    const std::size_t bytes = count * sizeof(T);
    void* raw = ::operator new(bytes, std::align_val_t{Align}, std::nothrow);
    if (raw == nullptr)
    {
      return false;
    }

    T* next = static_cast<T*>(raw);
    const std::size_t keep = (m_ptr != nullptr) ? std::min(m_size, count) : 0;
    if (keep > 0)
    {
      std::copy_n(m_ptr, keep, next);
    }
    if (count > keep)
    {
      std::fill_n(next + keep, count - keep, init);
    }

    release();
    m_ptr = next;
    m_size = count;
    return true;
  }

  [[nodiscard]] auto empty() const noexcept -> bool
  {
    return m_size == 0;
  }

  [[nodiscard]] auto size() const noexcept -> std::size_t
  {
    return m_size;
  }

  [[nodiscard]] static constexpr auto alignment() noexcept -> std::size_t
  {
    return Align;
  }

  [[nodiscard]] auto data() noexcept -> T*
  {
    return m_ptr;
  }

  [[nodiscard]] auto data() const noexcept -> const T*
  {
    return m_ptr;
  }

  [[nodiscard]] auto span() noexcept -> std::span<T>
  {
    return {m_ptr, m_size};
  }

  [[nodiscard]] auto span() const noexcept -> std::span<const T>
  {
    return {m_ptr, m_size};
  }

  operator std::span<T>() noexcept
  {
    return {m_ptr, m_size};
  }

  operator std::span<const T>() const noexcept
  {
    return {m_ptr, m_size};
  }

  [[nodiscard]] auto operator[](std::size_t idx) noexcept -> T&
  {
    assert(idx < m_size);
    return m_ptr[idx];
  }

  [[nodiscard]] auto operator[](std::size_t idx) const noexcept -> const T&
  {
    assert(idx < m_size);
    return m_ptr[idx];
  }

  auto fill(const T& value) noexcept -> void
  {
    std::fill_n(m_ptr, m_size, value);
  }

  [[nodiscard]] auto begin() noexcept -> T*
  {
    return m_ptr;
  }

  [[nodiscard]] auto end() noexcept -> T*
  {
    return m_ptr + m_size;
  }

  [[nodiscard]] auto begin() const noexcept -> const T*
  {
    return m_ptr;
  }

  [[nodiscard]] auto end() const noexcept -> const T*
  {
    return m_ptr + m_size;
  }

private:
  auto release() noexcept -> void
  {
    if (m_ptr != nullptr)
    {
      ::operator delete(m_ptr, m_size * sizeof(T), std::align_val_t{Align});
      m_ptr = nullptr;
      m_size = 0;
    }
  }

  T* m_ptr = nullptr;
  std::size_t m_size = 0;
};

#endif // SIG_HOSTED

// Mirrored (double-written) delay line for FIR filters, timing synchronizers,
// and correlators.
//
// Writing each incoming sample at both m_buf[pos] and m_buf[pos + N] ensures
// that the most recent N samples always occupy a single contiguous span
// [pos + 1, pos + 1 + N) in chronological order (oldest first, newest at end).
// That eliminates both memmove() shifts and modulo wrap-around inside SIMD
// dot-product kernels, at the cost of one extra scalar store per input sample.
template <typename T, std::size_t Extent = std::dynamic_extent>
class mirrored_delay_t
{
  static_assert(Extent > 0, "Static mirrored_delay_t extent must be > 0");

public:
  constexpr mirrored_delay_t() noexcept = default;

  [[nodiscard]] static constexpr auto size() noexcept -> std::size_t
  {
    return Extent;
  }

  constexpr auto reset(const T& value = T{}) noexcept -> void
  {
    m_buf.fill(value);
    m_pos = Extent - 1;
  }

  SIG_ALWAYS_INLINE constexpr auto push(const T& x) noexcept -> void
  {
    m_pos = (m_pos + 1 == Extent) ? 0 : (m_pos + 1);
    m_buf[m_pos] = x;
    m_buf[m_pos + Extent] = x;
  }

  // Chronological window of length Extent: oldest at [0], newest at [Extent - 1].
  [[nodiscard]] SIG_ALWAYS_INLINE constexpr auto window() const noexcept -> std::span<const T, Extent>
  {
    return std::span<const T, Extent>{m_buf.data() + m_pos + 1, Extent};
  }

private:
  alignas(SIMD_ALIGN_BYTES) std::array<T, 2 * Extent> m_buf{};
  std::size_t m_pos = Extent - 1;
};

#if SIG_HOSTED

template <typename T>
class mirrored_delay_t<T, std::dynamic_extent>
{
public:
  mirrored_delay_t() noexcept = default;

  explicit mirrored_delay_t(std::size_t length, const T& init = T{}) noexcept
  {
    sig::detail::check_constructor_settings(configure(length, init));
  }

  [[nodiscard]] auto configure(std::size_t length, const T& init = T{}) noexcept -> result_t<void>
  {
    if (length == 0)
    {
      return std::unexpected(error_e::invalid_size);
    }
    if (!m_buf.resize(2 * length))
    {
      return std::unexpected(error_e::out_of_memory);
    }
    m_len = length;
    reset(init);
    return {};
  }

  [[nodiscard]] auto size() const noexcept -> std::size_t
  {
    return m_len;
  }

  auto reset(const T& value = T{}) noexcept -> void
  {
    if (m_len > 0)
    {
      m_buf.fill(value);
      m_pos = m_len - 1;
    }
  }

  SIG_ALWAYS_INLINE auto push(const T& x) noexcept -> void
  {
    assert(m_len > 0);
    m_pos = (m_pos + 1 == m_len) ? 0 : (m_pos + 1);
    m_buf[m_pos] = x;
    m_buf[m_pos + m_len] = x;
  }

  // Chronological window of length size(): oldest at [0], newest at [size() - 1].
  [[nodiscard]] SIG_ALWAYS_INLINE auto window() const noexcept -> std::span<const T>
  {
    return {m_buf.data() + m_pos + 1, m_len};
  }

private:
  aligned_buffer_t<T> m_buf;
  std::size_t m_len = 0;
  std::size_t m_pos = 0;
};

#endif // SIG_HOSTED

} // namespace sig
