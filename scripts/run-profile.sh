#!/usr/bin/env bash
# Cold Tail — 20-step profile run (p01_dialogue, seed 42, 896x512), matching the clean controls.
# Adds, on top of the same runner settings:
#   * 1 Hz timeline sampler (GPU util/mem, worker-tree CPU ticks/read+write bytes/RSS, step, phase)
#   * Windows physical-disk counters (~2 s cadence)
#   * torch profiler chrome trace + key-averages table on steps 0, 9, 19 (both guidance branches)
set -u
CT=${COLDTAIL_ROOT:-$HOME/coldtail}
RUNROOT=$CT/runs/baseline_p01_dialogue-s42-20-profile
mkdir -p "$RUNROOT"
STOP=$RUNROOT/.stop-samplers
rm -f "$STOP"

export COLDTAIL_PROFILE_DIR="$RUNROOT/prof"
export COLDTAIL_PROFILE_STEPS="0,9,19"
export COLDTAIL_LAUNCH_SOURCE="scheduled-task:ColdTailProfile"

cd "$CT" || exit 1
"$CT/ct-timeline.sh" "$RUNROOT" "$RUNROOT/timeline.csv" "$STOP" &
TL=$!
"$CT/ct-windisk.sh" "$RUNROOT/windisk.csv" "$STOP" &
WD=$!

./run-baseline-set.sh "$CT/jobs/p01_dialogue-s42-20-profile.json" >> "$RUNROOT/run-profile.log" 2>&1
RC=$?

touch "$STOP"
sleep 3
kill "$TL" "$WD" 2>/dev/null
exit "$RC"
