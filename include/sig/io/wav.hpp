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
#include <string_view>
#include <utility>

#include "sig/core/buffer.hpp"
#include "sig/core/error.hpp"
#include "sig/core/types.hpp"
#include "sig/io/iq_file.hpp"
#include "sig/simd/kernels.hpp"

namespace sig
{

enum class wav_encoding_e : uint8_t
{
  pcm16 = 0,     // Signed 16-bit PCM (WAVE_FORMAT_PCM = 1, 16-bit)
  pcm32,         // Signed 32-bit PCM (WAVE_FORMAT_PCM = 1, 32-bit)
  ieee_float32,  // IEEE 754 32-bit float (WAVE_FORMAT_IEEE_FLOAT = 3, 32-bit)
};

struct wav_info_t
{
  uint32_t sample_rate_hz = 48000;
  uint16_t num_channels = 1;
  wav_encoding_e encoding = wav_encoding_e::pcm16;
  uint64_t num_frames = 0;
};

namespace detail
{

[[nodiscard]] constexpr auto wav_bytes_per_sample(wav_encoding_e enc) noexcept -> std::size_t
{
  switch (enc)
  {
  case wav_encoding_e::pcm16:
    return 2;
  case wav_encoding_e::pcm32:
    return 4;
  case wav_encoding_e::ieee_float32:
    return 4;
  }
  return 2;
}

[[nodiscard]] inline auto read_u16_le(const uint8_t* p) noexcept -> uint16_t
{
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

[[nodiscard]] inline auto read_u32_le(const uint8_t* p) noexcept -> uint32_t
{
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

inline auto write_u16_le(uint8_t* p, uint16_t v) noexcept -> void
{
  p[0] = static_cast<uint8_t>(v & 0xFFU);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
}

inline auto write_u32_le(uint8_t* p, uint32_t v) noexcept -> void
{
  p[0] = static_cast<uint8_t>(v & 0xFFU);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
}

} // namespace detail

// Dependency-free RIFF/WAVE reader for audio and stereo I/Q baseband recordings
// (compatible with Gqrx, SDR#, HDSDR, Audacity, and standard PCM/float32 WAV files).
class wav_reader_t
{
public:
  static constexpr std::size_t SCRATCH_FRAMES = 4096;

  wav_reader_t() noexcept = default;

  ~wav_reader_t() noexcept
  {
    close();
  }

  wav_reader_t(const wav_reader_t&) = delete;
  auto operator=(const wav_reader_t&) -> wav_reader_t& = delete;

  wav_reader_t(wav_reader_t&& other) noexcept
      : m_fp(std::exchange(other.m_fp, nullptr)),
        m_info(other.m_info),
        m_data_offset(std::exchange(other.m_data_offset, 0)),
        m_frames_read(std::exchange(other.m_frames_read, 0)),
        m_scratch(std::move(other.m_scratch))
  {
  }

  auto operator=(wav_reader_t&& other) noexcept -> wav_reader_t&
  {
    if (this != &other)
    {
      close();
      m_fp = std::exchange(other.m_fp, nullptr);
      m_info = other.m_info;
      m_data_offset = std::exchange(other.m_data_offset, 0);
      m_frames_read = std::exchange(other.m_frames_read, 0);
      m_scratch = std::move(other.m_scratch);
    }
    return *this;
  }

  [[nodiscard]] auto open(std::string_view path) noexcept -> result_t<void>
  {
    close();
    std::FILE* fp = detail::open_c_file(path, "rb");
    if (fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }

    std::array<uint8_t, 12> riff_hdr{};
    if (std::fread(riff_hdr.data(), 1, 12, fp) != 12)
    {
      (void)std::fclose(fp);
      return std::unexpected(error_e::io_error);
    }
    if (std::memcmp(riff_hdr.data(), "RIFF", 4) != 0 || std::memcmp(riff_hdr.data() + 8, "WAVE", 4) != 0)
    {
      (void)std::fclose(fp);
      return std::unexpected(error_e::invalid_argument);
    }

    bool have_fmt = false;
    bool have_data = false;
    wav_info_t parsed{};
    uint64_t data_off = 0;
    uint32_t data_bytes = 0;

    while (!have_data)
    {
      std::array<uint8_t, 8> chunk_hdr{};
      if (std::fread(chunk_hdr.data(), 1, 8, fp) != 8)
      {
        break;
      }
      const uint32_t chunk_len = detail::read_u32_le(chunk_hdr.data() + 4);
      const uint64_t chunk_body_off = detail::tell_file_64(fp);

      if (std::memcmp(chunk_hdr.data(), "fmt ", 4) == 0)
      {
        if (chunk_len < 16)
        {
          (void)std::fclose(fp);
          return std::unexpected(error_e::invalid_argument);
        }
        std::array<uint8_t, 40> fmt_buf{};
        const std::size_t to_read = std::min<std::size_t>(chunk_len, fmt_buf.size());
        if (std::fread(fmt_buf.data(), 1, to_read, fp) != to_read)
        {
          (void)std::fclose(fp);
          return std::unexpected(error_e::io_error);
        }

        uint16_t format_tag = detail::read_u16_le(fmt_buf.data());
        const uint16_t channels = detail::read_u16_le(fmt_buf.data() + 2);
        const uint32_t sample_rate = detail::read_u32_le(fmt_buf.data() + 4);
        const uint16_t bits_per_sample = detail::read_u16_le(fmt_buf.data() + 14);

        // Support WAVE_FORMAT_EXTENSIBLE (0xFFFE) subformat GUID first 16-bit word.
        if (format_tag == 0xFFFEU && to_read >= 26)
        {
          format_tag = detail::read_u16_le(fmt_buf.data() + 24);
        }

        if (channels == 0 || sample_rate == 0)
        {
          (void)std::fclose(fp);
          return std::unexpected(error_e::invalid_argument);
        }

        if (format_tag == 1U && bits_per_sample == 16U)
        {
          parsed.encoding = wav_encoding_e::pcm16;
        }
        else if (format_tag == 1U && bits_per_sample == 32U)
        {
          parsed.encoding = wav_encoding_e::pcm32;
        }
        else if (format_tag == 3U && bits_per_sample == 32U)
        {
          parsed.encoding = wav_encoding_e::ieee_float32;
        }
        else
        {
          (void)std::fclose(fp);
          return std::unexpected(error_e::unsupported_operation);
        }

        parsed.num_channels = channels;
        parsed.sample_rate_hz = sample_rate;
        have_fmt = true;
      }
      else if (std::memcmp(chunk_hdr.data(), "data", 4) == 0)
      {
        if (!have_fmt)
        {
          (void)std::fclose(fp);
          return std::unexpected(error_e::invalid_argument);
        }
        data_off = chunk_body_off;
        data_bytes = chunk_len;
        have_data = true;
        break;
      }

      // Advance to next RIFF chunk (RIFF chunks are padded to even byte boundaries).
      const uint64_t padded_len = static_cast<uint64_t>(chunk_len) + (chunk_len & 1U);
      if (!detail::seek_file_64(fp, chunk_body_off + padded_len))
      {
        break;
      }
    }

    if (!have_fmt || !have_data)
    {
      (void)std::fclose(fp);
      return std::unexpected(error_e::invalid_argument);
    }

    const std::size_t frame_bytes = static_cast<std::size_t>(parsed.num_channels) *
                                    detail::wav_bytes_per_sample(parsed.encoding);
    parsed.num_frames = data_bytes / frame_bytes;

    if (!m_scratch.resize(SCRATCH_FRAMES * frame_bytes))
    {
      (void)std::fclose(fp);
      return std::unexpected(error_e::out_of_memory);
    }

    if (!detail::seek_file_64(fp, data_off))
    {
      (void)std::fclose(fp);
      return std::unexpected(error_e::io_error);
    }

    m_fp = fp;
    m_info = parsed;
    m_data_offset = data_off;
    m_frames_read = 0;
    return {};
  }

  auto close() noexcept -> void
  {
    if (m_fp != nullptr)
    {
      (void)std::fclose(m_fp);
      m_fp = nullptr;
    }
    m_info = {};
    m_data_offset = 0;
    m_frames_read = 0;
  }

  [[nodiscard]] auto is_open() const noexcept -> bool
  {
    return m_fp != nullptr;
  }

  [[nodiscard]] auto info() const noexcept -> const wav_info_t&
  {
    return m_info;
  }

  [[nodiscard]] auto tell_frame() const noexcept -> uint64_t
  {
    return m_frames_read;
  }

  [[nodiscard]] auto frames_remaining() const noexcept -> uint64_t
  {
    return (m_frames_read < m_info.num_frames) ? (m_info.num_frames - m_frames_read) : 0ULL;
  }

  [[nodiscard]] auto seek_frame(uint64_t frame_idx) noexcept -> result_t<void>
  {
    if (m_fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    const uint64_t clamped = std::min(frame_idx, m_info.num_frames);
    const std::size_t frame_bytes = static_cast<std::size_t>(m_info.num_channels) *
                                    detail::wav_bytes_per_sample(m_info.encoding);
    if (!detail::seek_file_64(m_fp, m_data_offset + clamped * frame_bytes))
    {
      return std::unexpected(error_e::io_error);
    }
    m_frames_read = clamped;
    return {};
  }

  // Read interleaved `float` samples (`num_frames_to_read = interleaved_out.size() / num_channels`).
  // Returns number of FRAMES read. Zero heap allocations.
  [[nodiscard]] auto read_f32(std::span<float> interleaved_out) noexcept -> result_t<std::size_t>
  {
    if (m_fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    const std::size_t ch = m_info.num_channels;
    const std::size_t max_req_frames = interleaved_out.size() / ch;
    const std::size_t avail_frames = static_cast<std::size_t>(
        std::min<uint64_t>(max_req_frames, frames_remaining()));
    if (avail_frames == 0)
    {
      return std::size_t{0};
    }

    const std::size_t bps = detail::wav_bytes_per_sample(m_info.encoding);
    const std::size_t frame_bytes = ch * bps;

    if (m_info.encoding == wav_encoding_e::ieee_float32)
    {
      const std::size_t got = std::fread(interleaved_out.data(), frame_bytes, avail_frames, m_fp);
      m_frames_read += got;
      if (got == 0 && std::ferror(m_fp) != 0)
      {
        return std::unexpected(error_e::io_error);
      }
      return got;
    }

    std::size_t total_frames = 0;
    while (total_frames < avail_frames)
    {
      const std::size_t chunk_frames = std::min(avail_frames - total_frames, SCRATCH_FRAMES);
      const std::size_t got = std::fread(m_scratch.data(), frame_bytes, chunk_frames, m_fp);
      if (got == 0)
      {
        if (std::ferror(m_fp) != 0)
        {
          return std::unexpected(error_e::io_error);
        }
        break;
      }

      const std::size_t num_samples = got * ch;
      float* dst = interleaved_out.data() + total_frames * ch;

      if (m_info.encoding == wav_encoding_e::pcm16)
      {
        const auto* src = reinterpret_cast<const int16_t*>(m_scratch.data());
        for (std::size_t i = 0; i < num_samples; ++i)
        {
          dst[i] = q15_t{src[i]}.to_float();
        }
      }
      else if (m_info.encoding == wav_encoding_e::pcm32)
      {
        const auto* src = reinterpret_cast<const int32_t*>(m_scratch.data());
        for (std::size_t i = 0; i < num_samples; ++i)
        {
          dst[i] = static_cast<float>(q31_t{src[i]}.to_double());
        }
      }

      m_frames_read += got;
      total_frames += got;
      if (got < chunk_frames)
      {
        break;
      }
    }

    return total_frames;
  }

  // Read stereo (2-channel) I/Q baseband WAV directly into `std::complex<float>`.
  [[nodiscard]] auto read_iq_cf32(std::span<std::complex<float>> iq_out) noexcept -> result_t<std::size_t>
  {
    if (m_fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    if (m_info.num_channels != 2)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (iq_out.empty())
    {
      return std::size_t{0};
    }

    if (m_info.encoding == wav_encoding_e::pcm16)
    {
      const std::size_t avail_frames = static_cast<std::size_t>(
          std::min<uint64_t>(iq_out.size(), frames_remaining()));
      std::size_t total = 0;
      while (total < avail_frames)
      {
        const std::size_t chunk = std::min(avail_frames - total, SCRATCH_FRAMES);
        const std::size_t got = std::fread(m_scratch.data(), sizeof(iq16_t), chunk, m_fp);
        if (got == 0)
        {
          if (std::ferror(m_fp) != 0)
          {
            return std::unexpected(error_e::io_error);
          }
          break;
        }
        const auto* src = reinterpret_cast<const iq16_t*>(m_scratch.data());
        simd::ci16_to_cf32(std::span<const iq16_t>{src, got}, iq_out.subspan(total, got));
        m_frames_read += got;
        total += got;
        if (got < chunk)
        {
          break;
        }
      }
      return total;
    }

    auto* as_floats = reinterpret_cast<float*>(iq_out.data());
    return read_f32(std::span<float>{as_floats, iq_out.size() * 2});
  }

private:
  std::FILE* m_fp = nullptr;
  wav_info_t m_info{};
  uint64_t m_data_offset = 0;
  uint64_t m_frames_read = 0;
  aligned_buffer_t<uint8_t> m_scratch;
};

// Dependency-free RIFF/WAVE writer supporting PCM16, PCM32, and IEEE Float32.
// Automatically finalizes RIFF and `data` chunk byte sizes on `close()` / destruction.
class wav_writer_t
{
public:
  static constexpr std::size_t SCRATCH_FRAMES = 4096;

  wav_writer_t() noexcept = default;

  ~wav_writer_t() noexcept
  {
    close();
  }

  wav_writer_t(const wav_writer_t&) = delete;
  auto operator=(const wav_writer_t&) -> wav_writer_t& = delete;

  wav_writer_t(wav_writer_t&& other) noexcept
      : m_fp(std::exchange(other.m_fp, nullptr)),
        m_info(other.m_info),
        m_frames_written(std::exchange(other.m_frames_written, 0)),
        m_scratch(std::move(other.m_scratch))
  {
  }

  auto operator=(wav_writer_t&& other) noexcept -> wav_writer_t&
  {
    if (this != &other)
    {
      close();
      m_fp = std::exchange(other.m_fp, nullptr);
      m_info = other.m_info;
      m_frames_written = std::exchange(other.m_frames_written, 0);
      m_scratch = std::move(other.m_scratch);
    }
    return *this;
  }

  [[nodiscard]] auto open(
      std::string_view path,
      uint32_t sample_rate_hz,
      uint16_t num_channels = 1,
      wav_encoding_e encoding = wav_encoding_e::pcm16) noexcept -> result_t<void>
  {
    close();
    if (sample_rate_hz == 0 || num_channels == 0)
    {
      return std::unexpected(error_e::invalid_argument);
    }

    const std::size_t frame_bytes = static_cast<std::size_t>(num_channels) *
                                    detail::wav_bytes_per_sample(encoding);
    if (!m_scratch.resize(SCRATCH_FRAMES * frame_bytes))
    {
      return std::unexpected(error_e::out_of_memory);
    }

    std::FILE* fp = detail::open_c_file(path, "wb");
    if (fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }

    m_info.sample_rate_hz = sample_rate_hz;
    m_info.num_channels = num_channels;
    m_info.encoding = encoding;
    m_info.num_frames = 0;
    m_frames_written = 0;
    m_fp = fp;

    if (!write_header(0))
    {
      (void)std::fclose(m_fp);
      m_fp = nullptr;
      return std::unexpected(error_e::io_error);
    }
    return {};
  }

  auto close() noexcept -> void
  {
    if (m_fp != nullptr)
    {
      const std::size_t frame_bytes = static_cast<std::size_t>(m_info.num_channels) *
                                      detail::wav_bytes_per_sample(m_info.encoding);
      const uint64_t raw_bytes = m_frames_written * frame_bytes;
      const uint32_t clamped_bytes = (raw_bytes > 0xFFFFFFFFULL)
                                         ? 0xFFFFFFFFU
                                         : static_cast<uint32_t>(raw_bytes);
      if (detail::seek_file_64(m_fp, 0))
      {
        (void)write_header(clamped_bytes);
      }
      (void)std::fflush(m_fp);
      (void)std::fclose(m_fp);
      m_fp = nullptr;
    }
  }

  [[nodiscard]] auto is_open() const noexcept -> bool
  {
    return m_fp != nullptr;
  }

  [[nodiscard]] auto frames_written() const noexcept -> uint64_t
  {
    return m_frames_written;
  }

  // Write interleaved `float` samples (`frames = interleaved_in.size() / num_channels`).
  [[nodiscard]] auto write_f32(std::span<const float> interleaved_in) noexcept -> result_t<std::size_t>
  {
    if (m_fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    const std::size_t ch = m_info.num_channels;
    if (interleaved_in.size() % ch != 0)
    {
      return std::unexpected(error_e::invalid_size);
    }
    const std::size_t total_frames = interleaved_in.size() / ch;
    if (total_frames == 0)
    {
      return std::size_t{0};
    }

    const std::size_t frame_bytes = ch * detail::wav_bytes_per_sample(m_info.encoding);
    if (m_info.encoding == wav_encoding_e::ieee_float32)
    {
      const std::size_t put = std::fwrite(interleaved_in.data(), frame_bytes, total_frames, m_fp);
      m_frames_written += put;
      m_info.num_frames = m_frames_written;
      if (put != total_frames)
      {
        return std::unexpected(error_e::io_error);
      }
      return put;
    }

    std::size_t written = 0;
    while (written < total_frames)
    {
      const std::size_t chunk_frames = std::min(total_frames - written, SCRATCH_FRAMES);
      const std::size_t num_samples = chunk_frames * ch;
      const float* src = interleaved_in.data() + written * ch;

      if (m_info.encoding == wav_encoding_e::pcm16)
      {
        auto* dst = reinterpret_cast<int16_t*>(m_scratch.data());
        for (std::size_t i = 0; i < num_samples; ++i)
        {
          dst[i] = q15_t::from_float(src[i]).raw;
        }
      }
      else if (m_info.encoding == wav_encoding_e::pcm32)
      {
        auto* dst = reinterpret_cast<int32_t*>(m_scratch.data());
        for (std::size_t i = 0; i < num_samples; ++i)
        {
          dst[i] = q31_t::from_double(static_cast<double>(src[i])).raw;
        }
      }

      const std::size_t put = std::fwrite(m_scratch.data(), frame_bytes, chunk_frames, m_fp);
      m_frames_written += put;
      m_info.num_frames = m_frames_written;
      written += put;
      if (put != chunk_frames)
      {
        return std::unexpected(error_e::io_error);
      }
    }

    return written;
  }

  // Write stereo (2-channel) I/Q baseband `std::complex<float>` frames.
  [[nodiscard]] auto write_iq_cf32(std::span<const std::complex<float>> iq_in) noexcept -> result_t<std::size_t>
  {
    if (m_fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    if (m_info.num_channels != 2)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    if (iq_in.empty())
    {
      return std::size_t{0};
    }

    if (m_info.encoding == wav_encoding_e::pcm16)
    {
      std::size_t written = 0;
      while (written < iq_in.size())
      {
        const std::size_t chunk = std::min(iq_in.size() - written, SCRATCH_FRAMES);
        auto* dst = reinterpret_cast<iq16_t*>(m_scratch.data());
        simd::cf32_to_ci16(iq_in.subspan(written, chunk), std::span<iq16_t>{dst, chunk});
        const std::size_t put = std::fwrite(dst, sizeof(iq16_t), chunk, m_fp);
        m_frames_written += put;
        m_info.num_frames = m_frames_written;
        written += put;
        if (put != chunk)
        {
          return std::unexpected(error_e::io_error);
        }
      }
      return written;
    }

    const auto* as_floats = reinterpret_cast<const float*>(iq_in.data());
    return write_f32(std::span<const float>{as_floats, iq_in.size() * 2});
  }

private:
  [[nodiscard]] auto write_header(uint32_t data_bytes) noexcept -> bool
  {
    const uint16_t format_tag = (m_info.encoding == wav_encoding_e::ieee_float32) ? 3U : 1U;
    const auto bps = static_cast<uint16_t>(detail::wav_bytes_per_sample(m_info.encoding) * 8U);
    const auto block_align = static_cast<uint16_t>(m_info.num_channels * (bps / 8U));
    const uint32_t byte_rate = m_info.sample_rate_hz * static_cast<uint32_t>(block_align);
    const uint32_t riff_size = 36U + data_bytes;

    std::array<uint8_t, 44> hdr{};
    std::memcpy(hdr.data(), "RIFF", 4);
    detail::write_u32_le(hdr.data() + 4, riff_size);
    std::memcpy(hdr.data() + 8, "WAVE", 4);
    std::memcpy(hdr.data() + 12, "fmt ", 4);
    detail::write_u32_le(hdr.data() + 16, 16U);
    detail::write_u16_le(hdr.data() + 20, format_tag);
    detail::write_u16_le(hdr.data() + 22, m_info.num_channels);
    detail::write_u32_le(hdr.data() + 24, m_info.sample_rate_hz);
    detail::write_u32_le(hdr.data() + 28, byte_rate);
    detail::write_u16_le(hdr.data() + 32, block_align);
    detail::write_u16_le(hdr.data() + 34, bps);
    std::memcpy(hdr.data() + 36, "data", 4);
    detail::write_u32_le(hdr.data() + 40, data_bytes);

    return std::fwrite(hdr.data(), 1, hdr.size(), m_fp) == hdr.size();
  }

  std::FILE* m_fp = nullptr;
  wav_info_t m_info{};
  uint64_t m_frames_written = 0;
  aligned_buffer_t<uint8_t> m_scratch;
};

} // namespace sig

#endif // SIG_HOSTED
