#!/usr/bin/env bash
# Cold Tail — Windows physical-disk counters while the profile run is active.
# usage: ct-windisk.sh <out.csv> <stopfile>
# Get-Counter -SampleInterval 1 -MaxSamples 1 takes ~1.6 s per call, so the cadence is ~2 s.
set -u
OUT=$1; STOP=$2
echo "ts_epoch read_bytes_per_sec write_bytes_per_sec" > "$OUT"
PS_CMD="(Get-Counter -Counter '\PhysicalDisk(_Total)\Disk Read Bytes/sec','\PhysicalDisk(_Total)\Disk Write Bytes/sec' -SampleInterval 1 -MaxSamples 1).CounterSamples | ForEach-Object { \$_.CookedValue }"
while [ ! -f "$STOP" ]; do
  ts=$(date +%s)
  vals=$(powershell.exe -NoProfile -Command "$PS_CMD" 2>/dev/null | tr -d '\r' | tr '\n' ' ')
  set -- $vals
  echo "$ts ${1:-} ${2:-}" >> "$OUT"
done
