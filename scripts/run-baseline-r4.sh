#!/usr/bin/env bash
# Cold Tail — baseline run 4: determinism repeat of p01_dialogue s42 with the Phase 2 route hook.
# Same job/settings as run 3. Hook is passive unless COLDTAIL_DUMP_DIR is set.
set -u
RUN=${COLDTAIL_ROOT:-$HOME/coldtail}/runs/determinism_p01_dialogue_s42_hook
JOB=${COLDTAIL_ROOT:-$HOME/coldtail}/jobs/p01_dialogue-s42.json
DUMP=$RUN/routes
mkdir -p "$RUN" "$DUMP"
cd ${COLDTAIL_ROOT:-$HOME/coldtail}/WanGP

# Dump call = 2*step + branch (0 conditional, 1 unconditional). Steps: 0,1,2,8,33,66,99 (7 steps, 14 calls, all 36 layers).
DUMP_CALLS="0,1,2,3,4,5,16,17,66,67,132,133,198,199"

# ---- pre-start gate: VM-wide memory and swap (from inside Ubuntu) ----
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
swap=$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo)
anon=$(awk '/AnonPages/{print int($2/1048576)}' /proc/meminfo)
gpu_idle=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader | head -1)
{
  echo "date=$(date -u +%FT%TZ)"
  echo "mem_available_gib=$avail"
  echo "swap_used_mib=$swap"
  echo "anon_pages_gib=$anon"
  echo "loadavg=$(cat /proc/loadavg)"
  echo "gpu_idle=$gpu_idle"
  echo "job=$JOB"
  echo "job_sha256=$(sha256sum "$JOB" | awk '{print $1}')"
  echo "wgp_commit=$(git -C ${COLDTAIL_ROOT:-$HOME/coldtail}/WanGP rev-parse HEAD)"
  echo "wgp_dirty=$(git -C ${COLDTAIL_ROOT:-$HOME/coldtail}/WanGP status --short | head -10 | tr '\n' ' ')"
  echo "wgp_diff_sha256=$(git -C ${COLDTAIL_ROOT:-$HOME/coldtail}/WanGP diff | sha256sum | awk '{print $1}')"
  echo "COLDTAIL_DUMP_DIR=$DUMP"
  echo "COLDTAIL_DUMP_CALLS=$DUMP_CALLS"
  echo "COLDTAIL_DUMP_KEYS=(all 36)"
  echo "profile=$(grep -o '\"profile\": [0-9]*' ${COLDTAIL_ROOT:-$HOME/coldtail}/WanGP/wgp_config.json | head -1)"
  echo "perc_reserved_mem_max=default(0.6 on Linux)"
} > "$RUN/preflight.txt"

if [ "$avail" -lt 36 ] || [ "$swap" -ge 256 ]; then
  echo "REFUSED_VM_BUSY avail=${avail}G swap=${swap}M" >> "$RUN/preflight.txt"
  echo "3" > "$RUN/exit-code.txt"
  exit 3
fi

echo "ts_epoch MemAvailable_kB AnonPages_kB SwapFree_kB Cached_kB python_pid RssAnon_kB VmHWM_kB read_bytes write_bytes" > "$RUN/sampler.log"
(
  while true; do
    ts=$(date +%s)
    mem=$(awk '/MemAvailable/{a=$2}/AnonPages/{b=$2}/SwapFree/{c=$2}/Cached/{d=$2}END{printf "%d %d %d %d", a,b,c,d}' /proc/meminfo)
    pid=""
    for p in /proc/[0-9]*; do
      if tr '\0' ' ' < "$p/cmdline" 2>/dev/null | grep -q 'wgp.py'; then pid=${p#/proc/}; break; fi
    done
    if [ -n "$pid" ] && [ -r "/proc/$pid/io" ] && [ -r "/proc/$pid/status" ]; then
      rss=$(awk '/RssAnon/{print $2}' "/proc/$pid/status")
      hwm=$(awk '/VmHWM/{print $2}' "/proc/$pid/status")
      io=$(awk '/read_bytes/{r=$2}/write_bytes/{w=$2}END{print r+0, w+0}' "/proc/$pid/io" 2>/dev/null)
      [ -z "$io" ] && io="-1 -1"
    else
      pid="-1"; rss="-1"; hwm="-1"; io="-1 -1"
    fi
    echo "$ts $mem $pid $rss $hwm $io" >> "$RUN/sampler.log"
    sleep 5
  done
) &
MON=$!
( while true; do nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader; sleep 5; done ) > "$RUN/nvidia-smi.csv" 2>&1 &
MON2=$!

export COLDTAIL_DUMP_DIR="$DUMP"
export COLDTAIL_DUMP_CALLS="$DUMP_CALLS"
unset COLDTAIL_DUMP_KEYS

/usr/bin/time -v ${COLDTAIL_ROOT:-$HOME/coldtail}/venv/bin/python -u wgp.py --offline --process "$JOB" --output-dir "$RUN" > "$RUN/baseline.log" 2> "$RUN/stderr-time.log" < /dev/null
RC=$?
echo "$RC" > "$RUN/exit-code.txt"
kill $MON $MON2 2>/dev/null
free -m > "$RUN/swap-after.log"
{
  echo "pt_files=$(ls "$DUMP"/*.pt 2>/dev/null | wc -l)"
  echo "du=$(du -sm "$DUMP" | cut -f1) MB"
} > "$RUN/dump-size.txt"
exit $RC
