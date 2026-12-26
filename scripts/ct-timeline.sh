#!/usr/bin/env bash
# Cold Tail — 1 Hz timeline sampler for the 20-step profile run.
# usage: ct-timeline.sh <attempt-root-dir> <out.csv> <stopfile>
#
# Picks the newest <root>/attempts/*/ directory each tick and samples:
#   ts_epoch gpu_util gpu_mem_mib tree_cpu_ticks read_bytes write_bytes worker_rss_kb step phase
# (tree_* = the worker process tree: wgp parent + the child that holds the model)
set -u
ROOT=$1; OUT=$2; STOP=$3
echo "ts_epoch gpu_util gpu_mem_mib tree_cpu_ticks read_bytes write_bytes worker_rss_kb step phase" > "$OUT"

tree_of() { # $1 root pid -> root plus descendants
  awk -v root="$1" '{pid=$1; line=$0; sub(/^.*\) /,"",line); split(line,a," "); par[pid]=a[2]}
    END{out=root; printf "%s", root; ch=1
        while(ch){ch=0; for(p in par){ if(p==root||(p in seen))continue; if(index(" " out " ", " " par[p] " ")>0){seen[p]=1; out=out " " p; printf " %s", p; ch=1}}}
        print ""}' /proc/[0-9]*/stat 2>/dev/null
}

while [ ! -f "$STOP" ]; do
  ts=$(date +%s)
  gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  gu=${gpu%,*}; gm=${gpu#*,}
  [ -n "$gu" ] || gu=-1
  [ -n "$gm" ] || gm=-1

  A=$(ls -dt "$ROOT"/attempts/*/ 2>/dev/null | head -1)
  cpu=-1; rb=-1; wb=-1; rss=-1
  if [ -n "$A" ] && [ -r "$A/worker.pid" ]; then
    root=$(cat "$A/worker.pid" 2>/dev/null || true)
    if [ -n "$root" ] && [ -r "/proc/$root/status" ]; then
      cpu=0; rb=0; wb=0; rss=0
      for q in $(tree_of "$root"); do
        read -r u s <<<"$(awk '{line=$0; sub(/^.*\) /,"",line); split(line,a," "); print a[12]+a[13]}' "/proc/$q/stat" 2>/dev/null)"
        cpu=$(( cpu + ${u:-0} + ${s:-0} ))
        read -r r w <<<"$(awk '$1=="read_bytes:"{r=$2} $1=="write_bytes:"{w=$2} END{print r+0, w+0}' "/proc/$q/io" 2>/dev/null)"
        rb=$(( rb + ${r:-0} )); wb=$(( wb + ${w:-0} ))
        read -r an <<<"$(awk '$1=="RssAnon:"{print $2}' "/proc/$q/status" 2>/dev/null)"
        rss=$(( rss + ${an:-0} ))
      done
    fi
  fi

  step=-1; phase=none
  if [ -n "$A" ] && [ -r "$A/baseline.log" ]; then
    line=$(tr '\r' '\n' < "$A/baseline.log" | grep -E '^ *\[[0-9]+/[0-9]+\]' | tail -1)
    if [ -n "$line" ]; then
      step=$(printf '%s' "$line" | sed -E 's/^ *\[([0-9]+)\/[0-9]+\].*/\1/')
      phase=$(printf '%s' "$line" | sed -E 's/^ *\[[0-9]+\/[0-9]+\] *([^|]*).*/\1/' | tr ' ' '_' | tr -d ',')
    fi
  fi
  echo "$ts $gu $gm $cpu $rb $wb $rss $step $phase" >> "$OUT"
  sleep 1
done
