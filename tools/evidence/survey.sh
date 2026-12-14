#!/bin/sh
# survey.sh <binary> <items>: Cortex-A53 PMU totals for each mode over about
# <items> items, with a 0-call run subtracted so setup and warm-up drop out.
# Each line: mode items | counts of the timed run | counts of the 0-call run,
# events: cycles instructions l1d_cache_refill l2d_cache_refill br_mis_pred l1d_cache
B=$1; T=$2
EV=cycles,instructions,l1d_cache_refill,l2d_cache_refill,br_mis_pred,l1d_cache
for m in $($B list | awk '{print $1}'); do
  items=$($B list | awk -v m="$m" '$1==m{print $2}')
  calls=$((T / items)); [ "$calls" -lt 50 ] && calls=50
  a=$(perf stat -x, -e $EV taskset -c 2 "$B" run "$m" $calls 2>&1 >/dev/null | awk -F, '{printf "%s ", $1}')
  z=$(perf stat -x, -e $EV taskset -c 2 "$B" run "$m" 0 2>&1 >/dev/null | awk -F, '{printf "%s ", $1}')
  echo "$m $((calls * items)) | $a| $z"
done
