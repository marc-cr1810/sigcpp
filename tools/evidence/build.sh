#!/bin/sh
# build.sh <commit> <work dir>
#
# Exports <commit> with git archive, builds its library for x86-64 and for the
# Cortex-A53 (the same CMake settings for every commit), then builds the
# evidence harness against it with the flags a user's CMake Release build has
# (-O3 -DNDEBUG -std=gnu++23; -mcpu=cortex-a53 for the board). Produces
# <work dir>/ev-x86-<commit> and <work dir>/ev-a53-<commit>.
set -e
C=$1; W=$2
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
T=$W/trees/$C
rm -rf "$T"; mkdir -p "$T/src"
git -C "$REPO" archive "$C" | tar -x -C "$T/src"
cmake -S "$T/src" -B "$T/a53" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$T/src/cmake/toolchains/aarch64-linux-gnu.cmake" \
  "-DCMAKE_CXX_FLAGS=-mcpu=cortex-a53 -mfix-cortex-a53-835769" \
  "-DCMAKE_EXE_LINKER_FLAGS=-static -Wl,--fix-cortex-a53-843419" \
  -DSIGCPP_BUILD_TESTS=OFF -DSIGCPP_BUILD_BENCHMARKS=OFF > "$T/a53.log" 2>&1
cmake --build "$T/a53" --target sigcpp -j16 >> "$T/a53.log" 2>&1
cmake -S "$T/src" -B "$T/x86" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSIGCPP_BUILD_TESTS=OFF -DSIGCPP_BUILD_BENCHMARKS=OFF > "$T/x86.log" 2>&1
cmake --build "$T/x86" --target sigcpp -j16 >> "$T/x86.log" 2>&1
g++ -std=gnu++23 -O3 -DNDEBUG -I"$T/src/include" -include sig/sig.hpp "$HERE/evidence.cpp" \
  "$T/x86/libsigcpp.a" -o "$W/ev-x86-$C"
aarch64-linux-gnu-g++ -std=gnu++23 -O3 -DNDEBUG -mcpu=cortex-a53 -mfix-cortex-a53-835769 \
  -I"$T/src/include" -include sig/sig.hpp "$HERE/evidence.cpp" "$T/a53/libsigcpp.a" \
  -static -Wl,--fix-cortex-a53-843419 -o "$W/ev-a53-$C"
echo "$C built"
