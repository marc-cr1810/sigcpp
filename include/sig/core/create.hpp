// SPDX-License-Identifier: MIT
#pragma once

#include <concepts>
#include <expected>
#include <type_traits>
#include <utility>

#include "sig/core/error.hpp"

namespace sig
{

// Checked construction for every configurable block.
//
// A block's settings constructor calls `configure()` and keeps the outcome in
// `valid()`, which is convenient but lets a bad setting go unnoticed until a
// later call does nothing. `create` returns the block only if it configured:
//
//   auto fir = sig::create<sig::fir_t<cf, float>>(taps);        // configure(taps)
//   if (!fir) { report(fir.error()); }
//
//   auto enc = sig::create<&sig::turbo_encoder_t::configure_lte>(k);
//
// The first form calls `configure(args...)`; the second calls the named
// configure member, for blocks with more than one way to be set up. A block
// that is returned is valid; reconfiguring it later still goes through
// `configure()`, which can fail and invalidate it as before.
//
// Works for any default-constructible, movable type whose configure member
// returns `result_t<void>`, the library's own and yours.

namespace detail
{

template <typename F>
struct configure_member_class;

template <typename C, typename R, typename... A>
struct configure_member_class<R (C::*)(A...) noexcept>
{
  using type = C;
};

template <typename C, typename R, typename... A>
struct configure_member_class<R (C::*)(A...)>
{
  using type = C;
};

} // namespace detail

template <typename T, typename... Args>
  requires std::default_initializable<T> && std::move_constructible<T> &&
           requires(T& block, Args&&... args) {
             { block.configure(std::forward<Args>(args)...) } -> std::same_as<result_t<void>>;
           }
[[nodiscard]] constexpr auto create(Args&&... args) noexcept(std::is_nothrow_move_constructible_v<T>) -> result_t<T>
{
  T block{};
  if (const auto res = block.configure(std::forward<Args>(args)...); !res)
  {
    return std::unexpected(res.error());
  }
  return result_t<T>{std::in_place, std::move(block)};
}

template <auto Configure, typename... Args>
  requires std::is_member_function_pointer_v<decltype(Configure)> &&
           std::default_initializable<typename detail::configure_member_class<decltype(Configure)>::type> &&
           std::move_constructible<typename detail::configure_member_class<decltype(Configure)>::type> &&
           std::is_invocable_r_v<result_t<void>, decltype(Configure),
                                 typename detail::configure_member_class<decltype(Configure)>::type&, Args&&...>
[[nodiscard]] constexpr auto create(Args&&... args) noexcept(
    std::is_nothrow_move_constructible_v<typename detail::configure_member_class<decltype(Configure)>::type>)
    -> result_t<typename detail::configure_member_class<decltype(Configure)>::type>
{
  using block_t = typename detail::configure_member_class<decltype(Configure)>::type;
  block_t block{};
  if (const auto res = (block.*Configure)(std::forward<Args>(args)...); !res)
  {
    return std::unexpected(res.error());
  }
  return result_t<block_t>{std::in_place, std::move(block)};
}

} // namespace sig
