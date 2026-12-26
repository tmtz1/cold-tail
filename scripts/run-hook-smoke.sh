#!/usr/bin/env bash
# Cold Tail — 4-step hook smoke: proves the route hook runs and measures dump size.
# Dumps calls 0,1 (step 0, both CFG branches) across all 36 MoE layers.
set -u
RUN=${COLDTAIL_ROOT:-$HOME/coldtail}/runs/smoke4-hook
JOB=${COLDTAIL_ROOT:-$HOME/coldtail}/smoke-settings.json
DUMP=$RUN/routes
mkdir -p "$RUN" "$DUMP"
cd ${COLDTAIL_ROOT:-$HOME/coldtail}/WanGP

{
  echo "date=$(date -u +%FT%TZ)"
  echo "mem_available_gib=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
  echo "swap_used_mib=$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo)"
  echo "gpu_idle=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader | head -1)"
  echo "job=$JOB"
  echo "job_sha256=$(sha256sum "$JOB" | awk '{print $1}')"
  echo "wgp_commit=$(git -C ${COLDTAIL_ROOT:-$HOME/coldtail}/WanGP rev-parse HEAD)"
  echo "wgp_dirty=$(git -C ${COLDTAIL_ROOT:-$HOME/coldtail}/WanGP status --short | head -5 | tr '\n' ' ')"
  echo "COLDTAIL_DUMP_DIR=$DUMP"
  echo "COLDTAIL_DUMP_CALLS=0,1"
  echo "COLDTAIL_DUMP_KEYS=(all)"
} > "$RUN/preflight.txt"

export COLDTAIL_DUMP_DIR="$DUMP"
export COLDTAIL_DUMP_CALLS="0,1"
unset COLDTAIL_DUMP_KEYS

/usr/bin/time -v ${COLDTAIL_ROOT:-$HOME/coldtail}/venv/bin/python -u wgp.py --offline --process "$JOB" --output-dir "$RUN" > "$RUN/smoke.log" 2> "$RUN/stderr-time.log" < /dev/null
RC=$?
echo "$RC" > "$RUN/exit-code.txt"
{
  echo "files=$(ls "$DUMP" | wc -l)"
  echo "pt_files=$(ls "$DUMP"/*.pt 2>/dev/null | wc -l)"
  echo "du=$(du -sm "$DUMP" | cut -f1) MB"
  ls -la "$DUMP" | head -6
} > "$RUN/dump-size.txt"
exit $RC
