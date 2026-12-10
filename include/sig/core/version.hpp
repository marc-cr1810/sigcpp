// SPDX-License-Identifier: MIT
#pragma once

// The library version, and the single place it is set: CMake reads these
// three lines for project(VERSION), the shared library's version and the
// pkg-config file.
//
// Versioning follows semver from 1.0. Before that, a minor release (0.x.0)
// may break source compatibility and says how in CHANGELOG.md; a patch release
// (0.x.y) does not. The shared library's SOVERSION is MAJOR.MINOR while MAJOR
// is 0, so a 0.x build is never loaded in place of another.
#define SIG_VERSION_MAJOR 0
#define SIG_VERSION_MINOR 2
#define SIG_VERSION_PATCH 0

namespace sig
{

struct version_t
{
  int major;
  int minor;
  int patch;
};

inline constexpr version_t VERSION{SIG_VERSION_MAJOR, SIG_VERSION_MINOR, SIG_VERSION_PATCH};

} // namespace sig
