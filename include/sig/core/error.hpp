// SPDX-License-Identifier: MIT
#pragma once

#include <cassert>
#include <cstdint>
#include <expected>
#include <string_view>

namespace sig
{

enum class error_e : uint8_t
{
  ok = 0,
  invalid_argument,
  invalid_size,
  buffer_too_small,
  out_of_memory,
  not_converged,
  numerical_singular,
  unsupported_operation,
  overflow,
  io_error,
};

[[nodiscard]] constexpr auto to_string(error_e err) noexcept -> std::string_view
{
  switch (err)
  {
  case error_e::ok:
    return "ok";
  case error_e::invalid_argument:
    return "invalid argument";
  case error_e::invalid_size:
    return "invalid size";
  case error_e::buffer_too_small:
    return "buffer too small";
  case error_e::out_of_memory:
    return "out of memory";
  case error_e::not_converged:
    return "did not converge";
  case error_e::numerical_singular:
    return "numerically singular";
  case error_e::unsupported_operation:
    return "unsupported operation";
  case error_e::overflow:
    return "arithmetic overflow";
  case error_e::io_error:
    return "I/O error";
  }
  return "unknown error";
}

template <typename T>
using result_t = std::expected<T, error_e>;

namespace detail
{

// Never defined as constexpr: calling it is what makes a rejected setting a
// compile error in constant evaluation, under a name that says why.
inline auto constructor_settings_rejected_use_sig_create() noexcept -> void
{
}

// A constructor that takes settings cannot return configure()'s error, so it
// passes it here to make the failure visible where it can: in a constexpr or
// constinit object the settings stop compilation, and in a build with
// assertions (no NDEBUG) they assert. A release build keeps the object, which
// then reports itself invalid. sig::create returns the error instead.
constexpr auto check_constructor_settings(const result_t<void>& res) noexcept -> void
{
  if (!res)
  {
    if consteval
    {
      constructor_settings_rejected_use_sig_create();
    }
    assert(false && "sig: a constructor was given settings its configure() rejected; use sig::create to get the error");
  }
}

} // namespace detail

} // namespace sig

// Checked construction, sig::create<T>(...), for every block that returns
// result_t from configure().
#include "sig/core/create.hpp"
