#!/usr/bin/env bash
# Cold Tail — Phase 1 baseline extension runner.
#
# usage: run-baseline-set.sh [--repeat] <job.json> [<job.json> ...]
#
#   --repeat (or COLDTAIL_ALLOW_REPEAT=1) is required to re-run a job that already has
#   a complete attempt. A repeat gets a new attempt directory; earlier attempts are
#   never deleted or overwritten.
#
# Each attempt writes runs/baseline_<name>/attempts/<attempt_id>/ with:
#   attempt.json preflight.txt worker.pid sampler.log nvidia-smi.csv baseline.log
#   stderr-time.log exit-code.txt and (on success) the verified clip.
# Chain state goes to runs/baseline_set/status.tsv and exit-code.txt (written at the end).
set -u
SELF_DIR=$(cd "$(dirname "$0")" && pwd)
. "$SELF_DIR/ctlib.sh"

REPEAT="${COLDTAIL_ALLOW_REPEAT:-0}"
if [ "${1:-}" = "--repeat" ]; then REPEAT=1; shift; fi
[ $# -ge 1 ] || { echo "usage: run-baseline-set.sh [--repeat] <job> [<job>...]" >&2; exit 2; }

CHAIN="$CT/runs/baseline_set"
mkdir -p "$CHAIN"
STATUS="$CHAIN/status.tsv"
rm -f "$CHAIN/exit-code.txt"   # written at the end only — no optimistic success

# Resolve every job path to absolute BEFORE the loop cds into WanGP (23 Dec bug:
# a relative path resolved to "" and wgp.py idled for hours).
ARGS=()
for J in "$@"; do
  A=$(realpath "$J" 2>/dev/null) && [ -f "$A" ] || {
    ct_status "$STATUS" chain failed "job file not found: $J"
    echo 2 > "$CHAIN/exit-code.txt"
    echo "FATAL: job file not found: $J" >&2
    exit 2
  }
  ARGS+=("$A")
done
set -- "${ARGS[@]}"

if ! ct_lock_acquire; then
  ct_status "$STATUS" chain refused "chain lock held: $CT_LOCK_FILE"
  echo "REFUSED: another experiment chain is active ($CT_LOCK_FILE)" >&2
  exit 4
fi

CHAIN_ID=$(ct_new_attempt_id chain)
CHAIN_START=$(date +%s)
ct_status "$STATUS" chain running "chain_id=$CHAIN_ID jobs=$*"

BATCH_RC=0
for JOB in "$@"; do
  NAME=$(basename "$JOB" .json)
  RUNBASE="$CT/runs/baseline_$NAME"

  if [ "$REPEAT" != 1 ] && ct_job_already_complete "$RUNBASE"; then
    ct_status "$STATUS" "$NAME" refused "already complete; pass --repeat to re-run"
    echo "REFUSED: $NAME already has a complete attempt; use --repeat" >&2
    BATCH_RC=5
    break
  fi

  ATTEMPT=$(ct_new_attempt_id "$NAME")
  RUN="$RUNBASE/attempts/$ATTEMPT"
  mkdir -p "$RUN"
  ct_status "$STATUS" "$NAME/$ATTEMPT" running "job=$JOB"
  ct_preflight_write "$RUN/preflight.txt" "$JOB"

  avail=$(awk '$1=="MemAvailable:"{print int($2/1048576)}' /proc/meminfo)
  swap=$(ct_swap_used_mib)
  if [ "$avail" -lt "$CT_MIN_AVAIL_GIB" ] || [ "$swap" -ge "$CT_MAX_SWAP_MIB" ]; then
    echo "REFUSED_VM_BUSY avail=${avail}G swap=${swap}M" >> "$RUN/preflight.txt"
    ct_status "$STATUS" "$NAME/$ATTEMPT" failed "preflight_refused avail=${avail}G swap=${swap}M"
    CT_LAST_START_UTC=$(ct_utc); CT_LAST_END_UTC=$CT_LAST_START_UTC; CT_LAST_WALL=0
    CT_LAST_WORKER_PID=-1; CT_LAST_CLIP=""
    ct_write_attempt_json "$RUN" "$ATTEMPT" "$JOB" failed preflight_refused 3
    echo 3 > "$RUN/exit-code.txt"
    BATCH_RC=3
    break
  fi

  GPUMON=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    ( while true; do nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader; sleep "$CT_SAMPLER_INTERVAL"; done ) > "$RUN/nvidia-smi.csv" 2>&1 &
    GPUMON=$!
  fi

  unset COLDTAIL_PRUNE_MASK COLDTAIL_DUMP_DIR COLDTAIL_DUMP_CALLS COLDTAIL_DUMP_KEYS
  ct_run_worker "$JOB" "$RUN" baseline
  RC=$?
  [ -n "$GPUMON" ] && kill "$GPUMON" 2>/dev/null
  echo "$RC" > "$RUN/exit-code.txt"
  grep -E 'MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree' /proc/meminfo > "$RUN/swap-after.log"
  ct_write_attempt_json "$RUN" "$ATTEMPT" "$JOB" "$CT_LAST_STATE" "$CT_LAST_REASON" "$RC"
  ct_status "$STATUS" "$NAME/$ATTEMPT" "$CT_LAST_STATE" "reason=$CT_LAST_REASON rc=$RC"
  echo "$NAME attempt=$ATTEMPT exit=$RC state=$CT_LAST_STATE at $(ct_utc)" >> "$CHAIN/progress.log"

  if [ "$RC" -ne 0 ]; then BATCH_RC=$RC; break; fi
done

echo "$BATCH_RC" > "$CHAIN/exit-code.txt"
CHAIN_END=$(date +%s)
if [ "$BATCH_RC" = 0 ]; then
  ct_status "$STATUS" chain complete "chain_id=$CHAIN_ID rc=0 wall=$(( CHAIN_END - CHAIN_START ))s"
  echo "ALL DONE at $(ct_utc)" >> "$CHAIN/progress.log"
else
  ct_status "$STATUS" chain failed "chain_id=$CHAIN_ID rc=$BATCH_RC wall=$(( CHAIN_END - CHAIN_START ))s"
fi
exit "$BATCH_RC"
