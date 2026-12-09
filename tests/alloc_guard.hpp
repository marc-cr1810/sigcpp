// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>

namespace sig::test
{

inline thread_local std::size_t g_thread_alloc_count = 0;

class alloc_guard_t
{
public:
  alloc_guard_t() noexcept : m_start(g_thread_alloc_count)
  {
  }

  [[nodiscard]] auto allocations() const noexcept -> std::size_t
  {
    return g_thread_alloc_count - m_start;
  }

private:
  std::size_t m_start = 0;
};

} // namespace sig::test

// Inline weak definitions in one translation unit (core_types_test.cpp defines
// SIG_DEFINE_ALLOC_HOOKS) count every heap allocation across default, nothrow,
// and over-aligned operator new overloads.
#if defined(SIG_DEFINE_ALLOC_HOOKS)

void* operator new(std::size_t size)
{
  ++sig::test::g_thread_alloc_count;
  if (size == 0)
  {
    size = 1;
  }
  if (void* p = std::malloc(size))
  {
    return p;
  }
  throw std::bad_alloc{};
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept
{
  ++sig::test::g_thread_alloc_count;
  if (size == 0)
  {
    size = 1;
  }
  return std::malloc(size);
}

void* operator new(std::size_t size, std::align_val_t align)
{
  ++sig::test::g_thread_alloc_count;
  const std::size_t a = static_cast<std::size_t>(align) < sizeof(void*) ? sizeof(void*) : static_cast<std::size_t>(align);
  const std::size_t padded = ((size == 0 ? 1 : size) + a - 1) & ~(a - 1);
  if (void* p = std::aligned_alloc(a, padded))
  {
    return p;
  }
  throw std::bad_alloc{};
}

void* operator new(std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept
{
  ++sig::test::g_thread_alloc_count;
  const std::size_t a = static_cast<std::size_t>(align) < sizeof(void*) ? sizeof(void*) : static_cast<std::size_t>(align);
  const std::size_t padded = ((size == 0 ? 1 : size) + a - 1) & ~(a - 1);
  return std::aligned_alloc(a, padded);
}

void operator delete(void* ptr) noexcept
{
  std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept
{
  std::free(ptr);
}

void operator delete(void* ptr, std::align_val_t) noexcept
{
  std::free(ptr);
}

void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept
{
  std::free(ptr);
}

#endif // SIG_DEFINE_ALLOC_HOOKS
