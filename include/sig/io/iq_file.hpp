// SPDX-License-Identifier: MIT
#pragma once

#include "sig/core/config.hpp"

#if SIG_HOSTED

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <string_view>

#include "sig/core/buffer.hpp"
#include "sig/core/error.hpp"
#include "sig/core/types.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

// Standard SDR & SigMF binary sample wire formats (little-endian host native).
enum class wire_format_e : uint8_t
{
  cf32_le = 0, // Interleaved complex<float>  (8 B/sample)
  cf64_le,     // Interleaved complex<double> (16 B/sample)
  ci16_le,     // Interleaved int16 I/Q       (4 B/sample, USRP sc16 / PlutoSDR / BladeRF)
  ci8,         // Interleaved int8 I/Q        (2 B/sample, HackRF cs8)
  cu8,         // Interleaved uint8 I/Q       (2 B/sample, RTL-SDR offset binary [0..255])
  rf32_le,     // Real float32                (4 B/sample)
  rf64_le,     // Real float64                (8 B/sample)
  ri16_le,     // Real int16 (Q1.15)          (2 B/sample)
  ri8,         // Real int8                   (1 B/sample)
  ru8,         // Real uint8 offset binary    (1 B/sample)
};

[[nodiscard]] constexpr auto bytes_per_sample(wire_format_e fmt) noexcept -> std::size_t
{
  switch (fmt)
  {
  case wire_format_e::cf32_le:
    return 8;
  case wire_format_e::cf64_le:
    return 16;
  case wire_format_e::ci16_le:
    return 4;
  case wire_format_e::ci8:
    return 2;
  case wire_format_e::cu8:
    return 2;
  case wire_format_e::rf32_le:
    return 4;
  case wire_format_e::rf64_le:
    return 8;
  case wire_format_e::ri16_le:
    return 2;
  case wire_format_e::ri8:
    return 1;
  case wire_format_e::ru8:
    return 1;
  }
  return 0;
}

[[nodiscard]] constexpr auto is_complex_wire_format(wire_format_e fmt) noexcept -> bool
{
  switch (fmt)
  {
  case wire_format_e::cf32_le:
  case wire_format_e::cf64_le:
  case wire_format_e::ci16_le:
  case wire_format_e::ci8:
  case wire_format_e::cu8:
    return true;
  case wire_format_e::rf32_le:
  case wire_format_e::rf64_le:
  case wire_format_e::ri16_le:
  case wire_format_e::ri8:
  case wire_format_e::ru8:
    return false;
  }
  return false;
}

[[nodiscard]] constexpr auto sigmf_datatype_string(wire_format_e fmt) noexcept -> std::string_view
{
  switch (fmt)
  {
  case wire_format_e::cf32_le:
    return "cf32_le";
  case wire_format_e::cf64_le:
    return "cf64_le";
  case wire_format_e::ci16_le:
    return "ci16_le";
  case wire_format_e::ci8:
    return "ci8";
  case wire_format_e::cu8:
    return "cu8";
  case wire_format_e::rf32_le:
    return "rf32_le";
  case wire_format_e::rf64_le:
    return "rf64_le";
  case wire_format_e::ri16_le:
    return "ri16_le";
  case wire_format_e::ri8:
    return "ri8";
  case wire_format_e::ru8:
    return "ru8";
  }
  return "cf32_le";
}

[[nodiscard]] constexpr auto parse_sigmf_datatype(std::string_view dt) noexcept -> result_t<wire_format_e>
{
  if (dt == "cf32_le" || dt == "cf32")
  {
    return wire_format_e::cf32_le;
  }
  if (dt == "cf64_le" || dt == "cf64")
  {
    return wire_format_e::cf64_le;
  }
  if (dt == "ci16_le" || dt == "ci16")
  {
    return wire_format_e::ci16_le;
  }
  if (dt == "ci8")
  {
    return wire_format_e::ci8;
  }
  if (dt == "cu8")
  {
    return wire_format_e::cu8;
  }
  if (dt == "rf32_le" || dt == "rf32")
  {
    return wire_format_e::rf32_le;
  }
  if (dt == "rf64_le" || dt == "rf64")
  {
    return wire_format_e::rf64_le;
  }
  if (dt == "ri16_le" || dt == "ri16")
  {
    return wire_format_e::ri16_le;
  }
  if (dt == "ri8")
  {
    return wire_format_e::ri8;
  }
  if (dt == "ru8")
  {
    return wire_format_e::ru8;
  }
  return std::unexpected(error_e::unsupported_operation);
}

namespace detail
{

[[nodiscard]] inline auto open_c_file(std::string_view path, const char* mode) noexcept -> std::FILE*
{
  if (path.empty())
  {
    return nullptr;
  }
  std::array<char, 1024> stack_buf{};
  if (path.size() < stack_buf.size())
  {
    std::memcpy(stack_buf.data(), path.data(), path.size());
    stack_buf[path.size()] = '\0';
    return std::fopen(stack_buf.data(), mode);
  }
  const std::string heap_path{path};
  return std::fopen(heap_path.c_str(), mode);
}

inline auto seek_file_64(std::FILE* fp, uint64_t byte_offset) noexcept -> bool
{
#if defined(_WIN32)
  return ::_fseeki64(fp, static_cast<long long>(byte_offset), SEEK_SET) == 0;
#else
  return ::fseeko(fp, static_cast<off_t>(byte_offset), SEEK_SET) == 0;
#endif
}

[[nodiscard]] inline auto tell_file_64(std::FILE* fp) noexcept -> uint64_t
{
#if defined(_WIN32)
  const long long p = ::_ftelli64(fp);
  return (p >= 0) ? static_cast<uint64_t>(p) : 0ULL;
#else
  const off_t p = ::ftello(fp);
  return (p >= 0) ? static_cast<uint64_t>(p) : 0ULL;
#endif
}

} // namespace detail

// Streaming raw binary IQ / real sample file reader with zero-heap steady-state
// SIMD wire-format conversion (`ci16_le`, `cu8`, `ci8`, `cf64_le`, `ri16_le`, etc.).
class iq_file_reader_t
{
public:
  static constexpr std::size_t SCRATCH_SAMPLES = 8192;

  iq_file_reader_t() noexcept = default;

  ~iq_file_reader_t() noexcept
  {
    close();
  }

  iq_file_reader_t(const iq_file_reader_t&) = delete;
  auto operator=(const iq_file_reader_t&) -> iq_file_reader_t& = delete;

  iq_file_reader_t(iq_file_reader_t&& other) noexcept
      : m_fp(std::exchange(other.m_fp, nullptr)),
        m_format(other.m_format),
        m_total_samples(std::exchange(other.m_total_samples, 0)),
        m_scratch(std::move(other.m_scratch))
  {
  }

  auto operator=(iq_file_reader_t&& other) noexcept -> iq_file_reader_t&
  {
    if (this != &other)
    {
      close();
      m_fp = std::exchange(other.m_fp, nullptr);
      m_format = other.m_format;
      m_total_samples = std::exchange(other.m_total_samples, 0);
      m_scratch = std::move(other.m_scratch);
    }
    return *this;
  }

  [[nodiscard]] auto open(std::string_view path, wire_format_e format = wire_format_e::cf32_le) noexcept -> result_t<void>
  {
    close();
    const std::size_t bps = bytes_per_sample(format);
    if (bps == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    if (!m_scratch.resize(SCRATCH_SAMPLES * 16))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    std::FILE* fp = detail::open_c_file(path, "rb");
    if (fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }

    if (std::fseek(fp, 0, SEEK_END) != 0)
    {
      (void)std::fclose(fp);
      return std::unexpected(error_e::io_error);
    }
    const uint64_t total_bytes = detail::tell_file_64(fp);
    if (!detail::seek_file_64(fp, 0))
    {
      (void)std::fclose(fp);
      return std::unexpected(error_e::io_error);
    }

    m_fp = fp;
    m_format = format;
    m_total_samples = total_bytes / bps;
    return {};
  }

  auto close() noexcept -> void
  {
    if (m_fp != nullptr)
    {
      (void)std::fclose(m_fp);
      m_fp = nullptr;
    }
    m_total_samples = 0;
  }

  [[nodiscard]] auto is_open() const noexcept -> bool
  {
    return m_fp != nullptr;
  }

  [[nodiscard]] auto format() const noexcept -> wire_format_e
  {
    return m_format;
  }

  [[nodiscard]] auto total_samples() const noexcept -> uint64_t
  {
    return m_total_samples;
  }

  [[nodiscard]] auto tell_sample() const noexcept -> uint64_t
  {
    if (m_fp == nullptr)
    {
      return 0;
    }
    return detail::tell_file_64(m_fp) / bytes_per_sample(m_format);
  }

  [[nodiscard]] auto seek_sample(uint64_t sample_index) noexcept -> result_t<void>
  {
    if (m_fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    const uint64_t byte_off = sample_index * bytes_per_sample(m_format);
    if (!detail::seek_file_64(m_fp, byte_off))
    {
      return std::unexpected(error_e::io_error);
    }
    return {};
  }

  [[nodiscard]] auto eof() const noexcept -> bool
  {
    return m_fp == nullptr || std::feof(m_fp) != 0 || tell_sample() >= m_total_samples;
  }

  template <typename WireT>
  [[nodiscard]] auto read_raw(std::span<WireT> out) noexcept -> result_t<std::size_t>
  {
    static_assert(std::is_trivially_copyable_v<WireT>);
    if (m_fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    if (sizeof(WireT) != bytes_per_sample(m_format))
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (out.empty())
    {
      return std::size_t{0};
    }
    const std::size_t got = std::fread(out.data(), sizeof(WireT), out.size(), m_fp);
    if (got == 0 && std::ferror(m_fp) != 0)
    {
      return std::unexpected(error_e::io_error);
    }
    return got;
  }

  // Stream any complex or real wire format directly into normalized `std::complex<float>`
  // (real formats populate I with Q = 0.0f). Performs 0 dynamic allocations.
  [[nodiscard]] auto read_cf32(std::span<std::complex<float>> out) noexcept -> result_t<std::size_t>
  {
    if (m_fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    if (out.empty())
    {
      return std::size_t{0};
    }

    if (m_format == wire_format_e::cf32_le)
    {
      const std::size_t got = std::fread(out.data(), sizeof(std::complex<float>), out.size(), m_fp);
      if (got == 0 && std::ferror(m_fp) != 0)
      {
        return std::unexpected(error_e::io_error);
      }
      return got;
    }

    const std::size_t bps = bytes_per_sample(m_format);
    std::size_t total_got = 0;

    while (total_got < out.size())
    {
      const std::size_t chunk = std::min(out.size() - total_got, SCRATCH_SAMPLES);
      const std::size_t got = std::fread(m_scratch.data(), bps, chunk, m_fp);
      if (got == 0)
      {
        if (std::ferror(m_fp) != 0)
        {
          return std::unexpected(error_e::io_error);
        }
        break;
      }

      auto dst = out.subspan(total_got, got);
      switch (m_format)
      {
      case wire_format_e::ci16_le:
      {
        const auto* src = reinterpret_cast<const iq16_t*>(m_scratch.data());
        simd::ci16_to_cf32(std::span<const iq16_t>{src, got}, dst);
        break;
      }
      case wire_format_e::cu8:
      {
        const auto* src = reinterpret_cast<const iqu8_t*>(m_scratch.data());
        simd::cu8_to_cf32(std::span<const iqu8_t>{src, got}, dst);
        break;
      }
      case wire_format_e::ci8:
      {
        const auto* src = reinterpret_cast<const iq8_t*>(m_scratch.data());
        constexpr float SCALE = 1.0f / 128.0f;
        for (std::size_t i = 0; i < got; ++i)
        {
          dst[i] = {static_cast<float>(src[i].i) * SCALE, static_cast<float>(src[i].q) * SCALE};
        }
        break;
      }
      case wire_format_e::cf64_le:
      {
        const auto* src = reinterpret_cast<const std::complex<double>*>(m_scratch.data());
        for (std::size_t i = 0; i < got; ++i)
        {
          dst[i] = {static_cast<float>(src[i].real()), static_cast<float>(src[i].imag())};
        }
        break;
      }
      case wire_format_e::rf32_le:
      {
        const auto* src = reinterpret_cast<const float*>(m_scratch.data());
        for (std::size_t i = 0; i < got; ++i)
        {
          dst[i] = {src[i], 0.0f};
        }
        break;
      }
      case wire_format_e::rf64_le:
      {
        const auto* src = reinterpret_cast<const double*>(m_scratch.data());
        for (std::size_t i = 0; i < got; ++i)
        {
          dst[i] = {static_cast<float>(src[i]), 0.0f};
        }
        break;
      }
      case wire_format_e::ri16_le:
      {
        const auto* src = reinterpret_cast<const int16_t*>(m_scratch.data());
        for (std::size_t i = 0; i < got; ++i)
        {
          dst[i] = {q15_t{src[i]}.to_float(), 0.0f};
        }
        break;
      }
      case wire_format_e::ri8:
      {
        const auto* src = reinterpret_cast<const int8_t*>(m_scratch.data());
        constexpr float SCALE = 1.0f / 128.0f;
        for (std::size_t i = 0; i < got; ++i)
        {
          dst[i] = {static_cast<float>(src[i]) * SCALE, 0.0f};
        }
        break;
      }
      case wire_format_e::ru8:
      {
        const auto* src = m_scratch.data();
        constexpr float SCALE = 1.0f / 127.5f;
        for (std::size_t i = 0; i < got; ++i)
        {
          dst[i] = {(static_cast<float>(src[i]) - 127.5f) * SCALE, 0.0f};
        }
        break;
      }
      case wire_format_e::cf32_le:
        break;
      }

      total_got += got;
      if (got < chunk)
      {
        break;
      }
    }

    return total_got;
  }

  // Stream real wire formats (`rf32_le`, `rf64_le`, `ri16_le`, `ri8`, `ru8`) into `float`.
  [[nodiscard]] auto read_f32(std::span<float> out) noexcept -> result_t<std::size_t>
  {
    if (m_fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    if (is_complex_wire_format(m_format))
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (out.empty())
    {
      return std::size_t{0};
    }

    if (m_format == wire_format_e::rf32_le)
    {
      const std::size_t got = std::fread(out.data(), sizeof(float), out.size(), m_fp);
      if (got == 0 && std::ferror(m_fp) != 0)
      {
        return std::unexpected(error_e::io_error);
      }
      return got;
    }

    const std::size_t bps = bytes_per_sample(m_format);
    std::size_t total_got = 0;

    while (total_got < out.size())
    {
      const std::size_t chunk = std::min(out.size() - total_got, SCRATCH_SAMPLES);
      const std::size_t got = std::fread(m_scratch.data(), bps, chunk, m_fp);
      if (got == 0)
      {
        if (std::ferror(m_fp) != 0)
        {
          return std::unexpected(error_e::io_error);
        }
        break;
      }

      auto dst = out.subspan(total_got, got);
      if (m_format == wire_format_e::rf64_le)
      {
        const auto* src = reinterpret_cast<const double*>(m_scratch.data());
        for (std::size_t i = 0; i < got; ++i)
        {
          dst[i] = static_cast<float>(src[i]);
        }
      }
      else if (m_format == wire_format_e::ri16_le)
      {
        const auto* src = reinterpret_cast<const int16_t*>(m_scratch.data());
        for (std::size_t i = 0; i < got; ++i)
        {
          dst[i] = q15_t{src[i]}.to_float();
        }
      }
      else if (m_format == wire_format_e::ri8)
      {
        const auto* src = reinterpret_cast<const int8_t*>(m_scratch.data());
        constexpr float SCALE = 1.0f / 128.0f;
        for (std::size_t i = 0; i < got; ++i)
        {
          dst[i] = static_cast<float>(src[i]) * SCALE;
        }
      }
      else if (m_format == wire_format_e::ru8)
      {
        const auto* src = m_scratch.data();
        constexpr float SCALE = 1.0f / 127.5f;
        for (std::size_t i = 0; i < got; ++i)
        {
          dst[i] = (static_cast<float>(src[i]) - 127.5f) * SCALE;
        }
      }

      total_got += got;
      if (got < chunk)
      {
        break;
      }
    }

    return total_got;
  }

private:
  std::FILE* m_fp = nullptr;
  wire_format_e m_format = wire_format_e::cf32_le;
  uint64_t m_total_samples = 0;
  aligned_buffer_t<uint8_t> m_scratch;
};

// Streaming raw binary IQ / real sample file writer with zero-heap steady-state
// SIMD quantization (`cf32 -> ci16_le`, `cu8`, `ci8`, `cf64_le`, `ri16_le`, etc.).
class iq_file_writer_t
{
public:
  static constexpr std::size_t SCRATCH_SAMPLES = 8192;

  iq_file_writer_t() noexcept = default;

  ~iq_file_writer_t() noexcept
  {
    close();
  }

  iq_file_writer_t(const iq_file_writer_t&) = delete;
  auto operator=(const iq_file_writer_t&) -> iq_file_writer_t& = delete;

  iq_file_writer_t(iq_file_writer_t&& other) noexcept
      : m_fp(std::exchange(other.m_fp, nullptr)),
        m_format(other.m_format),
        m_samples_written(std::exchange(other.m_samples_written, 0)),
        m_scratch(std::move(other.m_scratch))
  {
  }

  auto operator=(iq_file_writer_t&& other) noexcept -> iq_file_writer_t&
  {
    if (this != &other)
    {
      close();
      m_fp = std::exchange(other.m_fp, nullptr);
      m_format = other.m_format;
      m_samples_written = std::exchange(other.m_samples_written, 0);
      m_scratch = std::move(other.m_scratch);
    }
    return *this;
  }

  [[nodiscard]] auto open(std::string_view path, wire_format_e format = wire_format_e::cf32_le) noexcept -> result_t<void>
  {
    close();
    if (bytes_per_sample(format) == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (!m_scratch.resize(SCRATCH_SAMPLES * 16))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    std::FILE* fp = detail::open_c_file(path, "wb");
    if (fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }

    m_fp = fp;
    m_format = format;
    m_samples_written = 0;
    return {};
  }

  auto close() noexcept -> void
  {
    if (m_fp != nullptr)
    {
      (void)std::fflush(m_fp);
      (void)std::fclose(m_fp);
      m_fp = nullptr;
    }
  }

  [[nodiscard]] auto flush() noexcept -> result_t<void>
  {
    if (m_fp == nullptr || std::fflush(m_fp) != 0)
    {
      return std::unexpected(error_e::io_error);
    }
    return {};
  }

  [[nodiscard]] auto is_open() const noexcept -> bool
  {
    return m_fp != nullptr;
  }

  [[nodiscard]] auto format() const noexcept -> wire_format_e
  {
    return m_format;
  }

  [[nodiscard]] auto samples_written() const noexcept -> uint64_t
  {
    return m_samples_written;
  }

  template <typename WireT>
  [[nodiscard]] auto write_raw(std::span<const WireT> in) noexcept -> result_t<std::size_t>
  {
    static_assert(std::is_trivially_copyable_v<WireT>);
    if (m_fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    if (sizeof(WireT) != bytes_per_sample(m_format))
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (in.empty())
    {
      return std::size_t{0};
    }
    const std::size_t put = std::fwrite(in.data(), sizeof(WireT), in.size(), m_fp);
    m_samples_written += put;
    if (put != in.size())
    {
      return std::unexpected(error_e::io_error);
    }
    return put;
  }

  [[nodiscard]] auto write_cf32(std::span<const std::complex<float>> in) noexcept -> result_t<std::size_t>
  {
    if (m_fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    if (!is_complex_wire_format(m_format))
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (in.empty())
    {
      return std::size_t{0};
    }

    if (m_format == wire_format_e::cf32_le)
    {
      const std::size_t put = std::fwrite(in.data(), sizeof(std::complex<float>), in.size(), m_fp);
      m_samples_written += put;
      if (put != in.size())
      {
        return std::unexpected(error_e::io_error);
      }
      return put;
    }

    const std::size_t bps = bytes_per_sample(m_format);
    std::size_t total_put = 0;

    while (total_put < in.size())
    {
      const std::size_t chunk = std::min(in.size() - total_put, SCRATCH_SAMPLES);
      const auto src = in.subspan(total_put, chunk);

      switch (m_format)
      {
      case wire_format_e::ci16_le:
      {
        auto* dst = reinterpret_cast<iq16_t*>(m_scratch.data());
        simd::cf32_to_ci16(src, std::span<iq16_t>{dst, chunk});
        break;
      }
      case wire_format_e::cu8:
      {
        auto* dst = reinterpret_cast<iqu8_t*>(m_scratch.data());
        for (std::size_t i = 0; i < chunk; ++i)
        {
          const float ri = std::clamp(src[i].real() * 127.5f + 127.5f, 0.0f, 255.0f);
          const float rq = std::clamp(src[i].imag() * 127.5f + 127.5f, 0.0f, 255.0f);
          dst[i] = {static_cast<uint8_t>(ri + 0.5f), static_cast<uint8_t>(rq + 0.5f)};
        }
        break;
      }
      case wire_format_e::ci8:
      {
        auto* dst = reinterpret_cast<iq8_t*>(m_scratch.data());
        for (std::size_t i = 0; i < chunk; ++i)
        {
          const float ri = std::clamp(src[i].real() * 128.0f, -128.0f, 127.0f);
          const float rq = std::clamp(src[i].imag() * 128.0f, -128.0f, 127.0f);
          const auto qi = static_cast<int8_t>(ri >= 0.0f ? (ri + 0.5f) : (ri - 0.5f));
          const auto qq = static_cast<int8_t>(rq >= 0.0f ? (rq + 0.5f) : (rq - 0.5f));
          dst[i] = {qi, qq};
        }
        break;
      }
      case wire_format_e::cf64_le:
      {
        auto* dst = reinterpret_cast<std::complex<double>*>(m_scratch.data());
        for (std::size_t i = 0; i < chunk; ++i)
        {
          dst[i] = {static_cast<double>(src[i].real()), static_cast<double>(src[i].imag())};
        }
        break;
      }
      default:
        break;
      }

      const std::size_t put = std::fwrite(m_scratch.data(), bps, chunk, m_fp);
      m_samples_written += put;
      total_put += put;
      if (put != chunk)
      {
        return std::unexpected(error_e::io_error);
      }
    }

    return total_put;
  }

  [[nodiscard]] auto write_f32(std::span<const float> in) noexcept -> result_t<std::size_t>
  {
    if (m_fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    if (is_complex_wire_format(m_format))
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (in.empty())
    {
      return std::size_t{0};
    }

    if (m_format == wire_format_e::rf32_le)
    {
      const std::size_t put = std::fwrite(in.data(), sizeof(float), in.size(), m_fp);
      m_samples_written += put;
      if (put != in.size())
      {
        return std::unexpected(error_e::io_error);
      }
      return put;
    }

    const std::size_t bps = bytes_per_sample(m_format);
    std::size_t total_put = 0;

    while (total_put < in.size())
    {
      const std::size_t chunk = std::min(in.size() - total_put, SCRATCH_SAMPLES);
      const auto src = in.subspan(total_put, chunk);

      if (m_format == wire_format_e::rf64_le)
      {
        auto* dst = reinterpret_cast<double*>(m_scratch.data());
        for (std::size_t i = 0; i < chunk; ++i)
        {
          dst[i] = static_cast<double>(src[i]);
        }
      }
      else if (m_format == wire_format_e::ri16_le)
      {
        auto* dst = reinterpret_cast<int16_t*>(m_scratch.data());
        for (std::size_t i = 0; i < chunk; ++i)
        {
          dst[i] = q15_t::from_float(src[i]).raw;
        }
      }
      else if (m_format == wire_format_e::ri8)
      {
        auto* dst = reinterpret_cast<int8_t*>(m_scratch.data());
        for (std::size_t i = 0; i < chunk; ++i)
        {
          const float r = std::clamp(src[i] * 128.0f, -128.0f, 127.0f);
          dst[i] = static_cast<int8_t>(r >= 0.0f ? (r + 0.5f) : (r - 0.5f));
        }
      }
      else if (m_format == wire_format_e::ru8)
      {
        auto* dst = m_scratch.data();
        for (std::size_t i = 0; i < chunk; ++i)
        {
          const float r = std::clamp(src[i] * 127.5f + 127.5f, 0.0f, 255.0f);
          dst[i] = static_cast<uint8_t>(r + 0.5f);
        }
      }

      const std::size_t put = std::fwrite(m_scratch.data(), bps, chunk, m_fp);
      m_samples_written += put;
      total_put += put;
      if (put != chunk)
      {
        return std::unexpected(error_e::io_error);
      }
    }

    return total_put;
  }

private:
  std::FILE* m_fp = nullptr;
  wire_format_e m_format = wire_format_e::cf32_le;
  uint64_t m_samples_written = 0;
  aligned_buffer_t<uint8_t> m_scratch;
};

} // namespace sig

#endif // SIG_HOSTED
