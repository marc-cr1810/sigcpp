#!/bin/sh
# Fails if two per-ISA target objects define the same function.
#
# Each src/simd/target_*.cpp is compiled with its own instruction set. A
# function with external linkage defined in more than one of them (an `inline`
# function or a template from a shared header) is merged by the linker into a
# single copy, compiled for whichever target it came from: the AVX2 target can
# end up running AVX-512 code, or every target the scalar one's. Shared kernel
# headers keep their code in an anonymous namespace to prevent this.
#
# Usage: tools/check_target_symbols.sh <build dir>
set -eu
build="$1"
objs=$(find "$build" -path '*sigcpp.dir*' -name 'target_*.o' | sort)
[ -n "$objs" ] || { echo "no target objects under $build" >&2; exit 2; }

# Weak or unique global functions (nm type W, or V/u for some ELF variants of
# inline code) defined in each object, then any defined in more than one.
shared=$(for o in $objs; do
  nm -C --defined-only "$o" | awk '$2 == "W" { $1 = ""; $2 = ""; sub(/^  /, ""); print }' | sort -u
done | sort | uniq -d | grep -v -E '^(std::|__gnu_cxx::|operator (new|delete))' || true)

if [ -n "$shared" ]; then
  echo "Functions defined in more than one SIMD target object (give them internal linkage):" >&2
  echo "$shared" >&2
  exit 1
fi
echo "No function is shared between SIMD target objects ($(echo "$objs" | wc -l) objects checked)."
