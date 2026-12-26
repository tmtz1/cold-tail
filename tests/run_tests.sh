#!/usr/bin/env bash
# Cold Tail — runner regression tests (P0.1–P0.5). No GPU: a fake wgp.py worker.
# usage: tests/run_tests.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
SCRIPTS="$REPO/scripts"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/coldtail-tests.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

PASS=0; FAIL=0
ok()  { PASS=$((PASS + 1)); echo "PASS  $1"; }
bad() { FAIL=$((FAIL + 1)); echo "FAIL  $1"; }
check() { if [ "$2" = "$3" ]; then ok "$1"; else bad "$1 (got '$2', want '$3')"; fi; }
contains() { case "$2" in *"$3"*) ok "$1" ;; *) bad "$1 (missing '$3' in '$2')" ;; esac; }

# --- fixtures ----------------------------------------------------------------------------
gen_clip() { # $1 out, $2 seconds
  ffmpeg -y -v error -f lavfi -i "color=c=gray:s=896x512:r=12.5" \
    -f lavfi -i "sine=frequency=440:sample_rate=44100" -t "$2" \
    -c:v libx264 -pix_fmt yuv420p -preset ultrafast \
    -c:a aac -ac 2 -ar 44100 -b:a 64k "$1"
}
gen_clip "$TMP/valid.mp4" 10
gen_clip "$TMP/trunc.mp4" 2

mkroot() { # $1 root
  mkdir -p "$1/venv/bin" "$1/WanGP" "$1/jobs/screen"
  ln -sf "$(command -v python3)" "$1/venv/bin/python"
  cp "$HERE/fake_wgp.py" "$1/WanGP/wgp.py"
}
mkjob() { # $1 path, $2 name, $3 mode
  printf '{"name": "%s", "fake_mode": "%s"}\n' "$2" "$3" > "$1"
}

# common env for every runner invocation (preflight gates relaxed for the sandbox)
envbase() { # $1 root
  echo "COLDTAIL_ROOT=$1 CT_SAMPLER_INTERVAL=1 CT_PROGRESS_TIMEOUT=${CT_PROGRESS_TIMEOUT:-600} CT_MAX_SECONDS=600 CT_MIN_AVAIL_GIB=0 CT_MAX_SWAP_MIB=999999 CT_FFPROBE=ffprobe CT_FFMPEG=ffmpeg FAKE_CLIP=$TMP/valid.mp4 FAKE_TRUNCATED=$TMP/trunc.mp4"
}

# surfaces: runs/baseline_<job>/attempts/<id>/attempt.json
attempt_field() { python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]))" "$1" "$2"; }
first_attempt() { ls -d "$1"/runs/*/attempts/*/ 2>/dev/null | head -1; }
count_attempts() { ls -d "$1"/runs/*/attempts/*/ 2>/dev/null | wc -l | tr -d ' '; }

echo "== P0.1 run-screen.sh failure propagation"
for case in failfirst failsecond both; do
  R="$TMP/p01-$case"; mkroot "$R"
  case "$case" in
    failfirst)  mkjob "$R/jobs/screen/p05_short-s42-20.json" p05_short-s42-20 fail
                mkjob "$R/jobs/screen/p03_texture-s42-20.json" p03_texture-s42-20 ok ;;
    failsecond) mkjob "$R/jobs/screen/p05_short-s42-20.json" p05_short-s42-20 ok
                mkjob "$R/jobs/screen/p03_texture-s42-20.json" p03_texture-s42-20 fail ;;
    both)       mkjob "$R/jobs/screen/p05_short-s42-20.json" p05_short-s42-20 fail
                mkjob "$R/jobs/screen/p03_texture-s42-20.json" p03_texture-s42-20 fail ;;
  esac
  env $(envbase "$R") bash "$SCRIPTS/run-screen.sh" "$case" none > "$TMP/p01-$case.out" 2>&1
  rc=$?
  [ "$rc" -ne 0 ] && ok "P0.1 $case: batch exit nonzero ($rc)" || bad "P0.1 $case: batch exit was 0"
  filesrc=$(cat "$R/runs/screen_$case/exit-code.txt" 2>/dev/null || echo missing)
  check "P0.1 $case: exit-code.txt matches batch exit" "$filesrc" "$rc"
  contains "P0.1 $case: status.tsv has a failed job" "$(cat "$R/runs/screen_$case/status.tsv" 2>/dev/null)" "failed"
  contains "P0.1 $case: status.tsv marks the batch failed" "$(cat "$R/runs/screen_$case/status.tsv" 2>/dev/null)" $'batch\tfailed'
  if [ "$case" = failfirst ]; then
    n=$(ls -d "$R"/runs/screen_$case/p03_texture-s42-20/attempts/*/ 2>/dev/null | wc -l | tr -d ' ')
    check "P0.1 failfirst: second job never launched" "$n" "0"
  fi
done

echo "== P0.2 run-baseline-set.sh missing job path"
R="$TMP/p02"; mkroot "$R"
env $(envbase "$R") bash "$SCRIPTS/run-baseline-set.sh" "$R/jobs/nope.json" > "$TMP/p02.out" 2>&1
rc=$?
check "P0.2 missing path exits 2" "$rc" "2"
contains "P0.2 status file records failed" "$(cat "$R/runs/baseline_set/status.tsv" 2>/dev/null)" "failed"
check "P0.2 no attempt dir (no worker launch)" "$(count_attempts "$R")" "0"
check "P0.2 no worker.pid anywhere" "$(find "$R/runs" -name worker.pid 2>/dev/null | wc -l | tr -d ' ')" "0"
check "P0.2 no worker output" "$(find "$R/runs" -name 'fake.pid' 2>/dev/null | wc -l | tr -d ' ')" "0"
check "P0.2 exit-code.txt is 2" "$(cat "$R/runs/baseline_set/exit-code.txt" 2>/dev/null)" "2"

echo "== P0.3 clip validation and progress timeout"
for mode in ok zero_no_clip zero_stale zero_truncated; do
  R="$TMP/p03-$mode"; mkroot "$R"
  mkjob "$R/jobs/job.json" job "$mode"
  env $(envbase "$R") bash "$SCRIPTS/run-baseline-set.sh" "$R/jobs/job.json" > "$TMP/p03-$mode.out" 2>&1
  rc=$?
  A=$(first_attempt "$R")
  case "$mode" in
    ok)
      check "P0.3 ok: exit 0" "$rc" "0"
      check "P0.3 ok: status complete" "$(attempt_field "$A/attempt.json" status)" "complete"
      check "P0.3 ok: 125 frames recorded" "$(python3 -c "import json;print(json.load(open('$A/attempt.json'))['outputs'][0]['frames'])")" "125" ;;
    zero_no_clip)
      [ "$rc" -ne 0 ] && ok "P0.3 zero_exit/no clip rejected (rc=$rc)" || bad "P0.3 zero_exit/no clip accepted"
      contains "P0.3 no clip: reason" "$(attempt_field "$A/attempt.json" reason)" "no_fresh_clip" ;;
    zero_stale)
      [ "$rc" -ne 0 ] && ok "P0.3 zero_exit/stale clip rejected (rc=$rc)" || bad "P0.3 stale clip accepted"
      contains "P0.3 stale: reason" "$(attempt_field "$A/attempt.json" reason)" "no_fresh_clip" ;;
    zero_truncated)
      [ "$rc" -ne 0 ] && ok "P0.3 zero_exit/truncated clip rejected (rc=$rc)" || bad "P0.3 truncated clip accepted"
      contains "P0.3 truncated: reason" "$(attempt_field "$A/attempt.json" reason)" "clip_invalid:frames_25" ;;
  esac
done

R="$TMP/p03-stall"; mkroot "$R"
mkjob "$R/jobs/job.json" job stall
env $(envbase "$R") CT_PROGRESS_TIMEOUT=5 bash "$SCRIPTS/run-baseline-set.sh" "$R/jobs/job.json" > "$TMP/p03-stall.out" 2>&1
rc=$?
A=$(first_attempt "$R")
check "P0.3 stall: exit 124" "$rc" "124"
check "P0.3 stall: status timeout" "$(attempt_field "$A/attempt.json" status)" "timeout"
contains "P0.3 stall: reason mentions no_progress" "$(attempt_field "$A/attempt.json" reason)" "no_progress"
left=$(awk 'NR>1 && $7 != "-1" && $7 != "" {n++} END{print n+0}' "$A/sampler.log")
[ "$left" -gt 0 ] && ok "P0.3 stall: stale worker pid rows in sampler" || bad "P0.3 stall: no sampler rows"

printf '2026/12/24 11:12:02.971, 434 MiB, 12227 MiB, 0 %%\n2026/12/24 11:13:02.971, 6390 MiB, 12227 MiB, 97 %%\n' > "$TMP/nvsmi.csv"
v=$( . "$SCRIPTS/ctlib.sh"; ct_peak_vram_mib "$TMP/nvsmi.csv" )
check "nvidia-smi.csv peak parses (6390 MiB)" "$v" "6390"

echo "== P0.4 worker PID capture and exact /proc counter names"
# unit: parsers on synthetic files (Cached vs SwapCached, write_bytes vs cancelled_write_bytes)
printf 'MemTotal: 1000 kB\nMemFree: 100 kB\nMemAvailable: 40000 kB\nCached: 123456 kB\nSwapCached: 42 kB\nSwapTotal: 500 kB\nSwapFree: 100 kB\n' > "$TMP/meminfo"
printf 'rchar: 1\nwchar: 2\nread_bytes: 111\nwrite_bytes: 222\ncancelled_write_bytes: 333\n' > "$TMP/io"
( . "$SCRIPTS/ctlib.sh"; echo "MEM $(ct_meminfo_parse "$TMP/meminfo")"; echo "IO $(ct_io_parse "$TMP/io")" ) > "$TMP/p04-unit.out" 2>&1
contains "P0.4 meminfo parser: Cached 123456 vs SwapCached 42" "$(cat "$TMP/p04-unit.out")" "MEM 40000 0 100 123456 42"
contains "P0.4 io parser: write_bytes 222 vs cancelled_write_bytes 333" "$(cat "$TMP/p04-unit.out")" "IO 111 222 333"

R="$TMP/p04"; mkroot "$R"
mkjob "$R/jobs/job.json" job ok
env $(envbase "$R") bash "$SCRIPTS/run-baseline-set.sh" "$R/jobs/job.json" > "$TMP/p04.out" 2>&1
A=$(first_attempt "$R")
wp=$(cat "$A/worker.pid" 2>/dev/null)
fp=$(cat "$A/fake.pid" 2>/dev/null)
check "P0.4 worker.pid is the python worker (== fake.pid)" "$wp" "$fp"
hdr=$(head -1 "$A/sampler.log")
contains "P0.4 sampler has SwapCached_kB column" "$hdr" "SwapCached_kB"
contains "P0.4 sampler has cancelled_write_bytes column" "$hdr" "cancelled_write_bytes"
rows=$(awk -v p="$wp" 'NR>1 && $7 == p {n++} END{print n+0}' "$A/sampler.log")
[ "$rows" -gt 0 ] && ok "P0.4 sampler rows read the worker pid ($rows rows)" || bad "P0.4 sampler never saw worker pid $wp"
peak=$(awk 'NR>1 && $7 != "-1" && $9 > 0 {n++} END{print n+0}' "$A/sampler.log")
[ "$peak" -gt 0 ] && ok "P0.4 sampler got VmHWM from the worker" || bad "P0.4 no VmHWM"

echo "== P0.5 single chain lock, unique attempts, repeat guard"
R="$TMP/p05"; mkroot "$R"
mkjob "$R/jobs/job.json" job slow
( env $(envbase "$R") CT_PROGRESS_TIMEOUT=120 FAKE_SLOW_SECONDS=10 bash "$SCRIPTS/run-baseline-set.sh" "$R/jobs/job.json" > "$TMP/p05-first.out" 2>&1; echo $? > "$TMP/p05-first.rc" ) &
bg=$!
sleep 3
env $(envbase "$R") bash "$SCRIPTS/run-baseline-set.sh" "$R/jobs/job.json" > "$TMP/p05-second.out" 2>&1
rc2=$?
check "P0.5 concurrent launch blocked (exit 4)" "$rc2" "4"
contains "P0.5 refused recorded in status" "$(cat "$R/runs/baseline_set/status.tsv" 2>/dev/null)" "refused"
wait $bg
check "P0.5 first chain finished 0" "$(cat "$TMP/p05-first.rc")" "0"
check "P0.5 exactly one attempt after concurrent attempt" "$(count_attempts "$R")" "1"
clip1=$(ls "$R"/runs/baseline_job/attempts/*/*.mp4 2>/dev/null | head -1)
sha1=$(sha256sum "$clip1" | awk '{print $1}')
env $(envbase "$R") bash "$SCRIPTS/run-baseline-set.sh" "$R/jobs/job.json" > "$TMP/p05-replay.out" 2>&1
rc3=$?
check "P0.5 silent replay of completed job blocked (exit 5)" "$rc3" "5"
check "P0.5 replay created no new attempt" "$(count_attempts "$R")" "1"
env $(envbase "$R") bash "$SCRIPTS/run-baseline-set.sh" --repeat "$R/jobs/job.json" > "$TMP/p05-repeat.out" 2>&1
rc4=$?
check "P0.5 authorized repeat runs (exit 0)" "$rc4" "0"
check "P0.5 repeat made a second attempt dir" "$(count_attempts "$R")" "2"
[ -f "$clip1" ] && [ "$(sha256sum "$clip1" | awk '{print $1}')" = "$sha1" ] \
  && ok "P0.5 repeat preserved the first attempt's clip" || bad "P0.5 first clip changed/missing"
ids=$(ls -d "$R"/runs/baseline_job/attempts/*/ | xargs -n1 basename | sort -u | wc -l | tr -d ' ')
check "P0.5 attempt ids unique" "$ids" "2"

echo
echo "TOTAL: PASS=$PASS FAIL=$FAIL"
[ "$FAIL" = 0 ]
