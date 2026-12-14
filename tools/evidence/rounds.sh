#!/bin/sh
# rounds.sh <prefix> <rounds> <cpu> <raw> <env> <versions>...: run.sh one round at a time, logging clock and temperatures before each.
P=$1; N=$2; CPU=$3; RAW=$4; ENV=$5; shift 5
: > "$RAW"; : > "$ENV"
r=1
while [ "$r" -le "$N" ]; do
  f=$(cat /sys/devices/system/cpu/cpu$CPU/cpufreq/scaling_cur_freq 2>/dev/null)
  g=$(cat /sys/devices/system/cpu/cpu$CPU/cpufreq/scaling_governor 2>/dev/null)
  t=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | tr '\n' ' ')
  echo "round $r start $(date +%T) cpu$CPU $f kHz gov $g temps $t" >> "$ENV"
  ./run.sh "$P" 1 "$CPU" "$@" | sed "s/^1 /$r /" >> "$RAW"
  r=$((r + 1))
done
