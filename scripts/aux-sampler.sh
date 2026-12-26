#!/usr/bin/env bash
OUT=${COLDTAIL_ROOT:-$HOME/coldtail}/runs/baseline_p01_dialogue_s42/sampler-proc.log
echo "ts_epoch pid RssAnon_kB VmHWM_kB VmRSS_kB read_bytes write_bytes" > "$OUT"
while true; do
  ts=$(date +%s)
  for p in /proc/[0-9]*; do
    if grep -aq 'baseline_p01_dialogue_s42' "$p/cmdline" 2>/dev/null; then
      pid=${p#/proc/}
      [ -r "/proc/$pid/status" ] || continue
      rss=$(awk '/RssAnon/{print $2}' "/proc/$pid/status")
      hwm=$(awk '/VmHWM/{print $2}' "/proc/$pid/status")
      vmr=$(awk '/VmRSS/{print $2}' "/proc/$pid/status")
      io=$(awk '/read_bytes/{r=$2}/write_bytes/{w=$2}END{print r+0, w+0}' "/proc/$pid/io" 2>/dev/null)
      echo "$ts $pid $rss $hwm $vmr $io" >> "$OUT"
    fi
  done
  sleep 5
done
