#!/bin/sh
# run.sh <binary prefix> <rounds> <cpu> <version>...
#
# Times every mode of the evidence harness on every version: one process per
# (round, mode, version), the versions in a fresh random order for each mode,
# so slow drift (clock, temperature) falls on all versions alike. Each line:
#   round version mode ns/item for each of 5 batches of 50 ms
# Binaries are <prefix>-<version>, built by build.sh.
P=$1; ROUNDS=$2; CPU=$3; shift 3
MODES=$(./${P}-$1 list | awk '{print $1}')
r=1
while [ "$r" -le "$ROUNDS" ]; do
  for m in $MODES; do
    for v in $(for x in "$@"; do echo "$x"; done | shuf); do
      printf "%s %s " "$r" "$v"
      taskset -c "$CPU" "./${P}-$v" time "$m" 50 5
    done
  done
  r=$((r + 1))
done
