// SPDX-License-Identifier: MIT
#pragma once

#include "sig/core/config.hpp"

#if SIG_HOSTED

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sig/core/error.hpp"
#include "sig/io/iq_file.hpp"

namespace sig
{

// SigMF v1.x `global` metadata object.
struct sigmf_global_t
{
  wire_format_e datatype = wire_format_e::cf32_le;
  double sample_rate_hz = 0.0;
  std::string version = "1.2.0";
  uint32_t num_channels = 1;
  uint64_t offset = 0;
  std::string description;
  std::string author;
  std::string hw;
  std::string recorder;
  std::string license;
};

// SigMF v1.x `captures` array entry.
struct sigmf_capture_t
{
  uint64_t sample_start = 0;
  double frequency_hz = 0.0;
  bool has_frequency = false;
  std::string datetime;
};

// SigMF v1.x `annotations` array entry.
struct sigmf_annotation_t
{
  uint64_t sample_start = 0;
  uint64_t sample_count = 0;
  double freq_lower_edge_hz = 0.0;
  double freq_upper_edge_hz = 0.0;
  bool has_freq_bounds = false;
  std::string label;
  std::string comment;
};

struct sigmf_paths_t
{
  std::string meta_path;
  std::string data_path;
};

// Resolve `<stem>`, `<stem>.sigmf-meta`, or `<stem>.sigmf-data` into paired paths.
[[nodiscard]] inline auto resolve_sigmf_paths(std::string_view base_or_file) -> sigmf_paths_t
{
  constexpr std::string_view META_EXT = ".sigmf-meta";
  constexpr std::string_view DATA_EXT = ".sigmf-data";

  std::string_view stem = base_or_file;
  if (stem.size() > META_EXT.size() &&
      stem.substr(stem.size() - META_EXT.size()) == META_EXT)
  {
    stem = stem.substr(0, stem.size() - META_EXT.size());
  }
  else if (stem.size() > DATA_EXT.size() &&
           stem.substr(stem.size() - DATA_EXT.size()) == DATA_EXT)
  {
    stem = stem.substr(0, stem.size() - DATA_EXT.size());
  }

  sigmf_paths_t out;
  out.meta_path = std::string{stem} + std::string{META_EXT};
  out.data_path = std::string{stem} + std::string{DATA_EXT};
  return out;
}

namespace detail
{

inline auto append_json_escaped(std::string& out, std::string_view s) -> void
{
  out.push_back('"');
  for (const unsigned char c : s)
  {
    switch (c)
    {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\b':
      out += "\\b";
      break;
    case '\f':
      out += "\\f";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (c < 0x20U)
      {
        constexpr std::string_view HEX = "0123456789abcdef";
        out += "\\u00";
        out.push_back(HEX[(c >> 4) & 0x0FU]);
        out.push_back(HEX[c & 0x0FU]);
      }
      else
      {
        out.push_back(static_cast<char>(c));
      }
      break;
    }
  }
  out.push_back('"');
}

inline auto append_json_u64(std::string& out, uint64_t v) -> void
{
  std::array<char, 24> buf{};
  const auto [ptr, ec] = std::to_chars(buf.data(), buf.data() + buf.size(), v);
  if (ec == std::errc{})
  {
    out.append(buf.data(), static_cast<std::size_t>(ptr - buf.data()));
  }
  else
  {
    out.push_back('0');
  }
}

inline auto append_json_f64(std::string& out, double v) -> void
{
  if (!std::isfinite(v))
  {
    out += "0.0";
    return;
  }
  std::array<char, 48> buf{};
  const auto [ptr, ec] = std::to_chars(buf.data(), buf.data() + buf.size(), v, std::chars_format::general, 15);
  if (ec == std::errc{})
  {
    out.append(buf.data(), static_cast<std::size_t>(ptr - buf.data()));
  }
  else
  {
    out += "0.0";
  }
}

// Minimal, zero-exception RFC 8259 recursive-descent JSON reader tailored for SigMF metadata.
class sigmf_json_cursor_t
{
public:
  explicit constexpr sigmf_json_cursor_t(std::string_view src) noexcept : m_src(src)
  {
  }

  constexpr auto skip_ws() noexcept -> void
  {
    while (m_pos < m_src.size())
    {
      const char c = m_src[m_pos];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
      {
        ++m_pos;
      }
      else
      {
        break;
      }
    }
  }

  [[nodiscard]] constexpr auto eof() const noexcept -> bool
  {
    return m_pos >= m_src.size();
  }

  [[nodiscard]] constexpr auto peek() const noexcept -> char
  {
    return (m_pos < m_src.size()) ? m_src[m_pos] : '\0';
  }

  [[nodiscard]] constexpr auto consume(char expected) noexcept -> bool
  {
    skip_ws();
    if (m_pos < m_src.size() && m_src[m_pos] == expected)
    {
      ++m_pos;
      return true;
    }
    return false;
  }

  [[nodiscard]] auto parse_string(std::string& out) noexcept -> bool
  {
    skip_ws();
    if (peek() != '"')
    {
      return false;
    }
    ++m_pos;
    out.clear();

    while (m_pos < m_src.size())
    {
      const char c = m_src[m_pos++];
      if (c == '"')
      {
        return true;
      }
      if (c == '\\')
      {
        if (m_pos >= m_src.size())
        {
          return false;
        }
        const char esc = m_src[m_pos++];
        switch (esc)
        {
        case '"':
        case '\\':
        case '/':
          out.push_back(esc);
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u':
        {
          if (m_pos + 4 > m_src.size())
          {
            return false;
          }
          uint32_t code = 0;
          for (std::size_t k = 0; k < 4; ++k)
          {
            const char hc = m_src[m_pos++];
            code <<= 4;
            if (hc >= '0' && hc <= '9')
            {
              code |= static_cast<uint32_t>(hc - '0');
            }
            else if (hc >= 'a' && hc <= 'f')
            {
              code |= static_cast<uint32_t>(10 + (hc - 'a'));
            }
            else if (hc >= 'A' && hc <= 'F')
            {
              code |= static_cast<uint32_t>(10 + (hc - 'A'));
            }
            else
            {
              return false;
            }
          }
          if (code < 0x80U)
          {
            out.push_back(static_cast<char>(code));
          }
          else
          {
            out.push_back('?');
          }
          break;
        }
        default:
          return false;
        }
      }
      else
      {
        out.push_back(c);
      }
    }
    return false;
  }

  [[nodiscard]] auto parse_f64(double& out) noexcept -> bool
  {
    skip_ws();
    const std::size_t start = m_pos;
    while (m_pos < m_src.size())
    {
      const char c = m_src[m_pos];
      if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E')
      {
        ++m_pos;
      }
      else
      {
        break;
      }
    }
    if (m_pos == start)
    {
      return false;
    }
    const auto [ptr, ec] = std::from_chars(m_src.data() + start, m_src.data() + m_pos, out);
    return ec == std::errc{} && ptr == (m_src.data() + m_pos);
  }

  [[nodiscard]] auto parse_u64(uint64_t& out) noexcept -> bool
  {
    skip_ws();
    const std::size_t start = m_pos;
    while (m_pos < m_src.size())
    {
      const char c = m_src[m_pos];
      if (c >= '0' && c <= '9')
      {
        ++m_pos;
      }
      else
      {
        break;
      }
    }
    if (m_pos > start)
    {
      const auto [ptr, ec] = std::from_chars(m_src.data() + start, m_src.data() + m_pos, out);
      if (ec == std::errc{} && ptr == (m_src.data() + m_pos))
      {
        return true;
      }
    }
    // Some SigMF exporters emit integer sample counts in scientific notation (e.g. `1e6`).
    m_pos = start;
    double dv = 0.0;
    if (parse_f64(dv) && dv >= 0.0)
    {
      out = static_cast<uint64_t>(dv + 0.5);
      return true;
    }
    return false;
  }

  // Skip an arbitrary unknown JSON value (object, array, string, number, true, false, null)
  // so custom vendor extension namespaces (`usrp:*`, `antenna:*`) never break parsing.
  [[nodiscard]] auto skip_value(std::size_t depth = 0) noexcept -> bool
  {
    if (depth > 64)
    {
      return false;
    }
    skip_ws();
    const char c = peek();
    if (c == '"')
    {
      std::string dummy;
      return parse_string(dummy);
    }
    if (c == '{')
    {
      ++m_pos;
      skip_ws();
      if (peek() == '}')
      {
        ++m_pos;
        return true;
      }
      while (true)
      {
        std::string key;
        if (!parse_string(key) || !consume(':') || !skip_value(depth + 1))
        {
          return false;
        }
        skip_ws();
        if (consume('}'))
        {
          return true;
        }
        if (!consume(','))
        {
          return false;
        }
      }
    }
    if (c == '[')
    {
      ++m_pos;
      skip_ws();
      if (peek() == ']')
      {
        ++m_pos;
        return true;
      }
      while (true)
      {
        if (!skip_value(depth + 1))
        {
          return false;
        }
        skip_ws();
        if (consume(']'))
        {
          return true;
        }
        if (!consume(','))
        {
          return false;
        }
      }
    }
    if (c == 't')
    {
      if (m_src.substr(m_pos, 4) == "true")
      {
        m_pos += 4;
        return true;
      }
      return false;
    }
    if (c == 'f')
    {
      if (m_src.substr(m_pos, 5) == "false")
      {
        m_pos += 5;
        return true;
      }
      return false;
    }
    if (c == 'n')
    {
      if (m_src.substr(m_pos, 4) == "null")
      {
        m_pos += 4;
        return true;
      }
      return false;
    }
    double num = 0.0;
    return parse_f64(num);
  }

private:
  std::string_view m_src;
  std::size_t m_pos = 0;
};

} // namespace detail

// Complete SigMF v1.x `.sigmf-meta` document with zero-dependency JSON serialization and parsing.
struct sigmf_metadata_t
{
  sigmf_global_t global{};
  std::vector<sigmf_capture_t> captures{};
  std::vector<sigmf_annotation_t> annotations{};

  [[nodiscard]] auto to_json() const -> std::string
  {
    std::string out;
    out.reserve(512);
    out += "{\n  \"global\": {\n";
    out += "    \"core:datatype\": ";
    detail::append_json_escaped(out, sigmf_datatype_string(global.datatype));
    out += ",\n    \"core:version\": ";
    detail::append_json_escaped(out, global.version.empty() ? "1.2.0" : global.version);

    if (global.sample_rate_hz > 0.0)
    {
      out += ",\n    \"core:sample_rate\": ";
      detail::append_json_f64(out, global.sample_rate_hz);
    }
    if (global.num_channels > 1)
    {
      out += ",\n    \"core:num_channels\": ";
      detail::append_json_u64(out, global.num_channels);
    }
    if (global.offset > 0)
    {
      out += ",\n    \"core:offset\": ";
      detail::append_json_u64(out, global.offset);
    }
    if (!global.description.empty())
    {
      out += ",\n    \"core:description\": ";
      detail::append_json_escaped(out, global.description);
    }
    if (!global.author.empty())
    {
      out += ",\n    \"core:author\": ";
      detail::append_json_escaped(out, global.author);
    }
    if (!global.hw.empty())
    {
      out += ",\n    \"core:hw\": ";
      detail::append_json_escaped(out, global.hw);
    }
    if (!global.recorder.empty())
    {
      out += ",\n    \"core:recorder\": ";
      detail::append_json_escaped(out, global.recorder);
    }
    if (!global.license.empty())
    {
      out += ",\n    \"core:license\": ";
      detail::append_json_escaped(out, global.license);
    }
    out += "\n  },\n";

    out += "  \"captures\": [";
    for (std::size_t i = 0; i < captures.size(); ++i)
    {
      const auto& cap = captures[i];
      out += (i == 0) ? "\n    {\n" : ",\n    {\n";
      out += "      \"core:sample_start\": ";
      detail::append_json_u64(out, cap.sample_start);
      if (cap.has_frequency)
      {
        out += ",\n      \"core:frequency\": ";
        detail::append_json_f64(out, cap.frequency_hz);
      }
      if (!cap.datetime.empty())
      {
        out += ",\n      \"core:datetime\": ";
        detail::append_json_escaped(out, cap.datetime);
      }
      out += "\n    }";
    }
    out += captures.empty() ? "],\n" : "\n  ],\n";

    out += "  \"annotations\": [";
    for (std::size_t i = 0; i < annotations.size(); ++i)
    {
      const auto& ann = annotations[i];
      out += (i == 0) ? "\n    {\n" : ",\n    {\n";
      out += "      \"core:sample_start\": ";
      detail::append_json_u64(out, ann.sample_start);
      out += ",\n      \"core:sample_count\": ";
      detail::append_json_u64(out, ann.sample_count);
      if (ann.has_freq_bounds)
      {
        out += ",\n      \"core:freq_lower_edge\": ";
        detail::append_json_f64(out, ann.freq_lower_edge_hz);
        out += ",\n      \"core:freq_upper_edge\": ";
        detail::append_json_f64(out, ann.freq_upper_edge_hz);
      }
      if (!ann.label.empty())
      {
        out += ",\n      \"core:label\": ";
        detail::append_json_escaped(out, ann.label);
      }
      if (!ann.comment.empty())
      {
        out += ",\n      \"core:comment\": ";
        detail::append_json_escaped(out, ann.comment);
      }
      out += "\n    }";
    }
    out += annotations.empty() ? "]\n}\n" : "\n  ]\n}\n";
    return out;
  }

  [[nodiscard]] static auto from_json(std::string_view json_text) noexcept -> result_t<sigmf_metadata_t>
  {
    detail::sigmf_json_cursor_t cur(json_text);
    if (!cur.consume('{'))
    {
      return std::unexpected(error_e::invalid_argument);
    }

    sigmf_metadata_t meta{};
    bool saw_global = false;

    cur.skip_ws();
    if (cur.consume('}'))
    {
      return std::unexpected(error_e::invalid_argument);
    }

    while (true)
    {
      std::string top_key;
      if (!cur.parse_string(top_key) || !cur.consume(':'))
      {
        return std::unexpected(error_e::invalid_argument);
      }

      if (top_key == "global")
      {
        if (!parse_global(cur, meta.global))
        {
          return std::unexpected(error_e::invalid_argument);
        }
        saw_global = true;
      }
      else if (top_key == "captures")
      {
        if (!parse_captures(cur, meta.captures))
        {
          return std::unexpected(error_e::invalid_argument);
        }
      }
      else if (top_key == "annotations")
      {
        if (!parse_annotations(cur, meta.annotations))
        {
          return std::unexpected(error_e::invalid_argument);
        }
      }
      else
      {
        if (!cur.skip_value())
        {
          return std::unexpected(error_e::invalid_argument);
        }
      }

      cur.skip_ws();
      if (cur.consume('}'))
      {
        break;
      }
      if (!cur.consume(','))
      {
        return std::unexpected(error_e::invalid_argument);
      }
    }

    if (!saw_global)
    {
      return std::unexpected(error_e::invalid_argument);
    }
    return meta;
  }

  [[nodiscard]] auto save_file(std::string_view meta_path) const noexcept -> result_t<void>
  {
    std::FILE* fp = detail::open_c_file(meta_path, "wb");
    if (fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    const std::string text = to_json();
    const std::size_t put = std::fwrite(text.data(), 1, text.size(), fp);
    (void)std::fclose(fp);
    if (put != text.size())
    {
      return std::unexpected(error_e::io_error);
    }
    return {};
  }

  [[nodiscard]] static auto load_file(std::string_view meta_path) noexcept -> result_t<sigmf_metadata_t>
  {
    std::FILE* fp = detail::open_c_file(meta_path, "rb");
    if (fp == nullptr)
    {
      return std::unexpected(error_e::io_error);
    }
    if (std::fseek(fp, 0, SEEK_END) != 0)
    {
      (void)std::fclose(fp);
      return std::unexpected(error_e::io_error);
    }
    const uint64_t len = detail::tell_file_64(fp);
    if (len == 0 || len > (64ULL * 1024ULL * 1024ULL) || !detail::seek_file_64(fp, 0))
    {
      (void)std::fclose(fp);
      return std::unexpected(error_e::io_error);
    }

    std::string text(static_cast<std::size_t>(len), '\0');
    const std::size_t got = std::fread(text.data(), 1, text.size(), fp);
    (void)std::fclose(fp);
    if (got != text.size())
    {
      return std::unexpected(error_e::io_error);
    }
    return from_json(text);
  }

private:
  [[nodiscard]] static auto parse_global(detail::sigmf_json_cursor_t& cur, sigmf_global_t& g) noexcept -> bool
  {
    if (!cur.consume('{'))
    {
      return false;
    }
    cur.skip_ws();
    if (cur.consume('}'))
    {
      return false;
    }

    bool saw_datatype = false;
    while (true)
    {
      std::string k;
      if (!cur.parse_string(k) || !cur.consume(':'))
      {
        return false;
      }

      if (k == "core:datatype")
      {
        std::string dt;
        if (!cur.parse_string(dt))
        {
          return false;
        }
        const auto fmt = parse_sigmf_datatype(dt);
        if (!fmt)
        {
          return false;
        }
        g.datatype = *fmt;
        saw_datatype = true;
      }
      else if (k == "core:sample_rate")
      {
        if (!cur.parse_f64(g.sample_rate_hz))
        {
          return false;
        }
      }
      else if (k == "core:version")
      {
        if (!cur.parse_string(g.version))
        {
          return false;
        }
      }
      else if (k == "core:num_channels")
      {
        uint64_t v = 1;
        if (!cur.parse_u64(v))
        {
          return false;
        }
        g.num_channels = static_cast<uint32_t>(v);
      }
      else if (k == "core:offset")
      {
        if (!cur.parse_u64(g.offset))
        {
          return false;
        }
      }
      else if (k == "core:description")
      {
        if (!cur.parse_string(g.description))
        {
          return false;
        }
      }
      else if (k == "core:author")
      {
        if (!cur.parse_string(g.author))
        {
          return false;
        }
      }
      else if (k == "core:hw")
      {
        if (!cur.parse_string(g.hw))
        {
          return false;
        }
      }
      else if (k == "core:recorder")
      {
        if (!cur.parse_string(g.recorder))
        {
          return false;
        }
      }
      else if (k == "core:license")
      {
        if (!cur.parse_string(g.license))
        {
          return false;
        }
      }
      else
      {
        if (!cur.skip_value())
        {
          return false;
        }
      }

      cur.skip_ws();
      if (cur.consume('}'))
      {
        break;
      }
      if (!cur.consume(','))
      {
        return false;
      }
    }
    return saw_datatype;
  }

  [[nodiscard]] static auto parse_captures(
      detail::sigmf_json_cursor_t& cur,
      std::vector<sigmf_capture_t>& out) noexcept -> bool
  {
    if (!cur.consume('['))
    {
      return false;
    }
    out.clear();
    cur.skip_ws();
    if (cur.consume(']'))
    {
      return true;
    }

    while (true)
    {
      if (!cur.consume('{'))
      {
        return false;
      }
      sigmf_capture_t cap{};
      cur.skip_ws();
      if (!cur.consume('}'))
      {
        while (true)
        {
          std::string k;
          if (!cur.parse_string(k) || !cur.consume(':'))
          {
            return false;
          }
          if (k == "core:sample_start")
          {
            if (!cur.parse_u64(cap.sample_start))
            {
              return false;
            }
          }
          else if (k == "core:frequency")
          {
            if (!cur.parse_f64(cap.frequency_hz))
            {
              return false;
            }
            cap.has_frequency = true;
          }
          else if (k == "core:datetime")
          {
            if (!cur.parse_string(cap.datetime))
            {
              return false;
            }
          }
          else
          {
            if (!cur.skip_value())
            {
              return false;
            }
          }
          cur.skip_ws();
          if (cur.consume('}'))
          {
            break;
          }
          if (!cur.consume(','))
          {
            return false;
          }
        }
      }
      out.push_back(std::move(cap));
      cur.skip_ws();
      if (cur.consume(']'))
      {
        return true;
      }
      if (!cur.consume(','))
      {
        return false;
      }
    }
  }

  [[nodiscard]] static auto parse_annotations(
      detail::sigmf_json_cursor_t& cur,
      std::vector<sigmf_annotation_t>& out) noexcept -> bool
  {
    if (!cur.consume('['))
    {
      return false;
    }
    out.clear();
    cur.skip_ws();
    if (cur.consume(']'))
    {
      return true;
    }

    while (true)
    {
      if (!cur.consume('{'))
      {
        return false;
      }
      sigmf_annotation_t ann{};
      bool has_lo = false;
      bool has_hi = false;
      cur.skip_ws();
      if (!cur.consume('}'))
      {
        while (true)
        {
          std::string k;
          if (!cur.parse_string(k) || !cur.consume(':'))
          {
            return false;
          }
          if (k == "core:sample_start")
          {
            if (!cur.parse_u64(ann.sample_start))
            {
              return false;
            }
          }
          else if (k == "core:sample_count")
          {
            if (!cur.parse_u64(ann.sample_count))
            {
              return false;
            }
          }
          else if (k == "core:freq_lower_edge")
          {
            if (!cur.parse_f64(ann.freq_lower_edge_hz))
            {
              return false;
            }
            has_lo = true;
          }
          else if (k == "core:freq_upper_edge")
          {
            if (!cur.parse_f64(ann.freq_upper_edge_hz))
            {
              return false;
            }
            has_hi = true;
          }
          else if (k == "core:label")
          {
            if (!cur.parse_string(ann.label))
            {
              return false;
            }
          }
          else if (k == "core:comment")
          {
            if (!cur.parse_string(ann.comment))
            {
              return false;
            }
          }
          else
          {
            if (!cur.skip_value())
            {
              return false;
            }
          }
          cur.skip_ws();
          if (cur.consume('}'))
          {
            break;
          }
          if (!cur.consume(','))
          {
            return false;
          }
        }
      }
      ann.has_freq_bounds = has_lo && has_hi;
      out.push_back(std::move(ann));
      cur.skip_ws();
      if (cur.consume(']'))
      {
        return true;
      }
      if (!cur.consume(','))
      {
        return false;
      }
    }
  }
};

// Streaming SigMF dataset reader pairing `.sigmf-meta` + `.sigmf-data`.
class sigmf_reader_t
{
public:
  sigmf_reader_t() = default;

  [[nodiscard]] auto open(std::string_view base_or_meta_path) noexcept -> result_t<void>
  {
    close();
    const sigmf_paths_t paths = resolve_sigmf_paths(base_or_meta_path);
    auto parsed = sigmf_metadata_t::load_file(paths.meta_path);
    if (!parsed)
    {
      return std::unexpected(parsed.error());
    }
    const auto st = m_data.open(paths.data_path, parsed->global.datatype);
    if (!st)
    {
      return std::unexpected(st.error());
    }
    m_meta = std::move(*parsed);
    return {};
  }

  auto close() noexcept -> void
  {
    m_data.close();
    m_meta = {};
  }

  [[nodiscard]] auto is_open() const noexcept -> bool
  {
    return m_data.is_open();
  }

  [[nodiscard]] auto metadata() const noexcept -> const sigmf_metadata_t&
  {
    return m_meta;
  }

  [[nodiscard]] auto sample_rate_hz() const noexcept -> double
  {
    return m_meta.global.sample_rate_hz;
  }

  [[nodiscard]] auto datatype() const noexcept -> wire_format_e
  {
    return m_meta.global.datatype;
  }

  [[nodiscard]] auto total_samples() const noexcept -> uint64_t
  {
    return m_data.total_samples();
  }

  [[nodiscard]] auto tell_sample() const noexcept -> uint64_t
  {
    return m_data.tell_sample();
  }

  [[nodiscard]] auto seek_sample(uint64_t sample_index) noexcept -> result_t<void>
  {
    return m_data.seek_sample(sample_index);
  }

  [[nodiscard]] auto read_cf32(std::span<std::complex<float>> out) noexcept -> result_t<std::size_t>
  {
    return m_data.read_cf32(out);
  }

  [[nodiscard]] auto read_f32(std::span<float> out) noexcept -> result_t<std::size_t>
  {
    return m_data.read_f32(out);
  }

private:
  sigmf_metadata_t m_meta{};
  iq_file_reader_t m_data{};
};

// Streaming SigMF dataset writer pairing `.sigmf-data` streaming with `.sigmf-meta` emission.
// Supports appending captures and signal annotations dynamically during recording.
class sigmf_writer_t
{
public:
  sigmf_writer_t() = default;

  ~sigmf_writer_t() noexcept
  {
    (void)close();
  }

  sigmf_writer_t(const sigmf_writer_t&) = delete;
  auto operator=(const sigmf_writer_t&) -> sigmf_writer_t& = delete;

  sigmf_writer_t(sigmf_writer_t&&) noexcept = default;
  auto operator=(sigmf_writer_t&&) noexcept -> sigmf_writer_t& = default;

  [[nodiscard]] auto open(std::string_view base_or_meta_path, sigmf_metadata_t initial_meta) noexcept -> result_t<void>
  {
    (void)close();
    m_paths = resolve_sigmf_paths(base_or_meta_path);
    const auto st = m_data.open(m_paths.data_path, initial_meta.global.datatype);
    if (!st)
    {
      return std::unexpected(st.error());
    }
    m_meta = std::move(initial_meta);
    if (m_meta.global.recorder.empty())
    {
      m_meta.global.recorder = "sigcpp";
    }
    return {};
  }

  auto add_capture(const sigmf_capture_t& cap) -> void
  {
    m_meta.captures.push_back(cap);
  }

  auto add_annotation(const sigmf_annotation_t& ann) -> void
  {
    m_meta.annotations.push_back(ann);
  }

  [[nodiscard]] auto metadata() noexcept -> sigmf_metadata_t&
  {
    return m_meta;
  }

  [[nodiscard]] auto metadata() const noexcept -> const sigmf_metadata_t&
  {
    return m_meta;
  }

  [[nodiscard]] auto samples_written() const noexcept -> uint64_t
  {
    return m_data.samples_written();
  }

  [[nodiscard]] auto write_cf32(std::span<const std::complex<float>> in) noexcept -> result_t<std::size_t>
  {
    return m_data.write_cf32(in);
  }

  [[nodiscard]] auto write_f32(std::span<const float> in) noexcept -> result_t<std::size_t>
  {
    return m_data.write_f32(in);
  }

  auto close() noexcept -> result_t<void>
  {
    if (!m_data.is_open())
    {
      return {};
    }
    m_data.close();
    if (m_meta.captures.empty())
    {
      sigmf_capture_t default_cap{};
      default_cap.sample_start = 0;
      m_meta.captures.push_back(std::move(default_cap));
    }
    return m_meta.save_file(m_paths.meta_path);
  }

private:
  sigmf_paths_t m_paths{};
  sigmf_metadata_t m_meta{};
  iq_file_writer_t m_data{};
};

} // namespace sig

#endif // SIG_HOSTED
