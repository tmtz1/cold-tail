#!/usr/bin/env bash
# Cold Tail — Phase 4 pruning screen runner.
#
# usage: run-screen.sh [--repeat] <TAG> <mask.npy|none>
#
# Runs the two screening jobs (p05_short-20, p03_texture-20, seed 42) in order, each
# in its own attempt directory: runs/screen_<TAG>/<job>/attempts/<attempt_id>/.
# A failing job fails the whole batch: per-job state goes to runs/screen_<TAG>/status.tsv
# and the batch exit code is runs/screen_<TAG>/exit-code.txt (nonzero on any failure).
set -u
SELF_DIR=$(cd "$(dirname "$0")" && pwd)
. "$SELF_DIR/ctlib.sh"

REPEAT="${COLDTAIL_ALLOW_REPEAT:-0}"
if [ "${1:-}" = "--repeat" ]; then REPEAT=1; shift; fi
TAG="${1:?usage: run-screen.sh [--repeat] <TAG> <mask.npy|none>}"
MASK="${2:-none}"

RUN="$CT/runs/screen_$TAG"
mkdir -p "$RUN"
STATUS="$RUN/status.tsv"
rm -f "$RUN/exit-code.txt"

if [ "$MASK" != none ] && [ ! -f "$MASK" ]; then
  ct_status "$STATUS" batch failed "mask not found: $MASK"
  echo "FATAL: mask not found: $MASK" >&2
  echo 2 > "$RUN/exit-code.txt"
  exit 2
fi

if ! ct_lock_acquire; then
  ct_status "$STATUS" batch refused "chain lock held: $CT_LOCK_FILE"
  echo "REFUSED: another experiment chain is active ($CT_LOCK_FILE)" >&2
  exit 4
fi

BATCH_RC=0
for JOB in "$CT/jobs/screen/p05_short-s42-20.json" "$CT/jobs/screen/p03_texture-s42-20.json"; do
  NAME=$(basename "$JOB" .json)
  RUNBASE="$RUN/$NAME"

  if [ "$REPEAT" != 1 ] && ct_job_already_complete "$RUNBASE"; then
    ct_status "$STATUS" "$NAME" refused "already complete; pass --repeat to re-run"
    echo "REFUSED: $NAME already has a complete attempt; use --repeat" >&2
    BATCH_RC=5
    break
  fi

  ATTEMPT=$(ct_new_attempt_id "$NAME")
  OUT="$RUNBASE/attempts/$ATTEMPT"
  mkdir -p "$OUT"
  ct_status "$STATUS" "$NAME/$ATTEMPT" running "job=$JOB"
  ct_preflight_write "$OUT/preflight.txt" "$JOB"
  echo "tag=$TAG" >> "$OUT/preflight.txt"
  echo "mask=$MASK" >> "$OUT/preflight.txt"
  if [ "$MASK" != none ]; then
    echo "mask_sha256=$(sha256sum "$MASK" | awk '{print $1}')" >> "$OUT/preflight.txt"
  fi

  avail=$(awk '$1=="MemAvailable:"{print int($2/1048576)}' /proc/meminfo)
  swap=$(ct_swap_used_mib)
  if [ "$avail" -lt "$CT_MIN_AVAIL_GIB" ] || [ "$swap" -ge "$CT_MAX_SWAP_MIB" ]; then
    echo "REFUSED_VM_BUSY avail=${avail}G swap=${swap}M" >> "$OUT/preflight.txt"
    ct_status "$STATUS" "$NAME/$ATTEMPT" failed "preflight_refused avail=${avail}G swap=${swap}M"
    echo 3 > "$OUT/exit-code.txt"
    BATCH_RC=3
    break
  fi

  GPUMON=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    ( while true; do nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader; sleep "$CT_SAMPLER_INTERVAL"; done ) > "$OUT/nvidia-smi.csv" 2>&1 &
    GPUMON=$!
  fi

  if [ "$MASK" != none ]; then export COLDTAIL_PRUNE_MASK="$MASK"; else unset COLDTAIL_PRUNE_MASK; fi
  ct_run_worker "$JOB" "$OUT" run
  RC=$?
  [ -n "$GPUMON" ] && kill "$GPUMON" 2>/dev/null
  echo "$RC" > "$OUT/exit-code.txt"
  echo "$RC" > "$OUT/$NAME.exit"
  ct_write_attempt_json "$OUT" "$ATTEMPT" "$JOB" "$CT_LAST_STATE" "$CT_LAST_REASON" "$RC"
  ct_status "$STATUS" "$NAME/$ATTEMPT" "$CT_LAST_STATE" "reason=$CT_LAST_REASON rc=$RC"

  if [ "$RC" -ne 0 ]; then BATCH_RC=$RC; break; fi
done

echo "$BATCH_RC" > "$RUN/exit-code.txt"
if [ "$BATCH_RC" = 0 ]; then
  ct_status "$STATUS" batch complete "rc=0"
else
  ct_status "$STATUS" batch failed "rc=$BATCH_RC"
fi
exit "$BATCH_RC"
