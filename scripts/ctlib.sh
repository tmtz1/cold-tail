#!/usr/bin/env bash
# Cold Tail — shared runner library. Source from run-baseline-set.sh / run-screen.sh.
#
# Test overrides (env): COLDTAIL_ROOT, CT_PYTHON, CT_FFPROBE, CT_FFMPEG, CT_TIME,
# CT_PROGRESS_TIMEOUT, CT_MAX_SECONDS, CT_SAMPLER_INTERVAL, CT_LOCK_FILE,
# COLDTAIL_LAUNCH_SOURCE.
#
# Conventions:
#   * exit codes: 2 bad args, 3 preflight refused, 4 chain lock held,
#                 5 repeat of a completed job blocked, 124 timeout, other = worker rc
#   * every attempt has a unique id and its own fresh directory under
#     runs/<run>/attempts/<attempt_id>/ — nothing is ever overwritten.

CT="${COLDTAIL_ROOT:-${COLDTAIL_ROOT:-$HOME/coldtail}}"
CT_PYTHON="${CT_PYTHON:-$CT/venv/bin/python}"
CT_WAN_DIR="${CT_WAN_DIR:-$CT/WanGP}"
CT_TIME="${CT_TIME:-/usr/bin/time}"
CT_PROGRESS_TIMEOUT="${CT_PROGRESS_TIMEOUT:-1800}"   # s with no log growth -> timeout
CT_MAX_SECONDS="${CT_MAX_SECONDS:-21600}"            # s hard cap (6 h)
CT_SAMPLER_INTERVAL="${CT_SAMPLER_INTERVAL:-5}"
CT_LOCK_FILE="${CT_LOCK_FILE:-$CT/.chain.lock}"
CT_LAUNCH_SOURCE="${COLDTAIL_LAUNCH_SOURCE:-interactive}"
CT_MIN_AVAIL_GIB="${CT_MIN_AVAIL_GIB:-36}"   # preflight gate (tests set 0)
CT_MAX_SWAP_MIB="${CT_MAX_SWAP_MIB:-256}"     # preflight gate (tests set high)

# Expected clip contract (896x512, 125 frames @ 12.5 fps = 10 s, AAC stereo 44.1 kHz).
CT_EXPECT_FRAMES=125
CT_EXPECT_WIDTH=896
CT_EXPECT_HEIGHT=512
CT_EXPECT_FPS="25/2"
CT_EXPECT_DURATION_MS=10000
CT_EXPECT_AUDIO_CODEC=aac
CT_EXPECT_AUDIO_CHANNELS=2
CT_EXPECT_AUDIO_RATE=44100

if [ -z "${CT_FFPROBE:-}" ]; then
  if [ -x "$CT_WAN_DIR/ffmpeg_bins/ffprobe" ]; then
    CT_FFBIN="$CT_WAN_DIR/ffmpeg_bins"
    export LD_LIBRARY_PATH="$CT_FFBIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    CT_FFPROBE="$CT_FFBIN/ffprobe"
    CT_FFMPEG="$CT_FFBIN/ffmpeg"
  else
    CT_FFPROBE=ffprobe
    CT_FFMPEG=ffmpeg
  fi
fi
[ -n "${CT_FFMPEG:-}" ] || CT_FFMPEG=$(dirname "$CT_FFPROBE")/ffmpeg

ct_utc() { date -u +%FT%TZ; }

ct_status() { # $1 status file, $2 scope, $3 state, rest detail
  local f=$1 scope=$2 state=$3
  shift 3
  printf '%s\t%s\t%s\t%s\n' "$(ct_utc)" "$scope" "$state" "$*" >> "$f"
}

ct_lock_acquire() {
  # One active experiment chain at a time. Non-blocking flock on fd 9.
  exec 9>"$CT_LOCK_FILE" || return 1
  flock -n 9 || return 4
  return 0
}

ct_new_attempt_id() { # $1 job name
  printf '%s__%s__%s' "$1" "$(date -u +%Y%m%dT%H%M%SZ)" "$(od -An -N2 -tx1 /dev/urandom | tr -d ' \n')"
}

# --- /proc parsers (exact counter names, trailing colon included) ----------------------

ct_meminfo_parse() { # $1 meminfo file; -> MemAvailable AnonPages SwapFree Cached SwapCached (kB)
  awk '$1=="MemAvailable:"{a=$2}
       $1=="AnonPages:"{b=$2}
       $1=="SwapFree:"{c=$2}
       $1=="Cached:"{d=$2}
       $1=="SwapCached:"{e=$2}
       END{printf "%d %d %d %d %d\n", a+0, b+0, c+0, d+0, e+0}' "${1:-/proc/meminfo}"
}

ct_io_parse() { # $1 /proc/<pid>/io file; -> read_bytes write_bytes cancelled_write_bytes
  awk '$1=="read_bytes:"{r=$2}
       $1=="write_bytes:"{w=$2}
       $1=="cancelled_write_bytes:"{c=$2}
       END{print r+0, w+0, c+0}' "${1:-/dev/null}"
}

ct_swap_used_mib() {
  awk '$1=="SwapTotal:"{t=$2} $1=="SwapFree:"{f=$2} END{print int((t-f)/1024)}' /proc/meminfo
}

ct_preflight_write() { # $1 out file, $2 job path
  local out=$1 job=$2 avail anon swapfree cached swapcached swap
  read -r avail anon swapfree cached swapcached <<<"$(ct_meminfo_parse /proc/meminfo)"
  swap=$(ct_swap_used_mib)
  {
    echo "date=$(ct_utc)"
    echo "mem_available_gib=$(( avail / 1048576 ))"
    echo "swap_used_mib=$swap"
    echo "anon_pages_gib=$(( anon / 1048576 ))"
    echo "cached_kb=$cached"
    echo "swapcached_kb=$swapcached"
    echo "loadavg=$(cat /proc/loadavg)"
    echo "gpu_idle=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null | head -1)"
    echo "job=$job"
    echo "job_sha256=$(sha256sum "$job" 2>/dev/null | awk '{print $1}')"
    echo "wgp_commit=$(git -C "$CT_WAN_DIR" rev-parse HEAD 2>/dev/null)"
    echo "wgp_dirty=$(git -C "$CT_WAN_DIR" status --short 2>/dev/null | head -10 | tr '\n' ' ')"
    echo "launch_source=$CT_LAUNCH_SOURCE"
  } > "$out"
}

# --- sampler ----------------------------------------------------------------------------

ct_tree_pids() { # $1 root pid -> root plus all descendants, space separated
  awk -v root="$1" '
    { pid=$1; line=$0; sub(/^.*\) /, "", line); split(line, a, " "); parent[pid]=a[2] }
    END {
      out=root; printf "%s", root; changed=1
      while (changed) {
        changed=0
        for (p in parent) {
          if (p == root || (p in seen)) continue
          if (index(" " out " ", " " parent[p] " ") > 0) { seen[p]=1; out=out " " p; printf " %s", p; changed=1 }
        }
      }
      print ""
    }' /proc/[0-9]*/stat 2>/dev/null
}

ct_start_sampler() { # $1 pidfile, $2 sampler.log -> prints background pid
  local pidfile=$1 out=$2
  echo "ts_epoch MemAvailable_kB AnonPages_kB SwapFree_kB Cached_kB SwapCached_kB python_pid RssAnon_kB VmHWM_kB read_bytes write_bytes cancelled_write_bytes python_tree_n" > "$out"
  (
    exec >/dev/null 9>&-   # keep the command-substitution pipe and chain lock out of the sampler
    while true; do
      ts=$(date +%s)
      mem=$(ct_meminfo_parse /proc/meminfo)
      root=$(cat "$pidfile" 2>/dev/null || true)
      if [ -n "$root" ] && [ -r "/proc/$root/status" ]; then
        # wgp.py re-execs itself: the launched PID is the parent, a child holds the model.
        # Sample the whole worker tree so memory and I/O are not undercounted.
        pids=$(ct_tree_pids "$root")
        n=0; rss=0; hwm=0; rb=0; wb=0; cwb=0
        for q in $pids; do
          n=$(( n + 1 ))
          read -r r h <<<"$(awk '$1=="RssAnon:"{r=$2} $1=="VmHWM:"{h=$2} END{print r+0, h+0}' "/proc/$q/status" 2>/dev/null)"
          rss=$(( rss + r ))
          [ "${h:-0}" -gt "$hwm" ] && hwm=$h
          read -r a b c <<<"$(ct_io_parse "/proc/$q/io" 2>/dev/null)"
          rb=$(( rb + ${a:-0} )); wb=$(( wb + ${b:-0} )); cwb=$(( cwb + ${c:-0} ))
        done
        pid="$root"
      else
        pid="-1"; rss="-1"; hwm="-1"; rb=-1; wb=-1; cwb=-1; n=0
      fi
      echo "$ts $mem $pid $rss $hwm $rb $wb $cwb $n" >> "$out"
      sleep "$CT_SAMPLER_INTERVAL"
    done
  ) &
  echo $!
}

# --- clip validation ---------------------------------------------------------------------

ct_probe_video() { # $1 clip -> "width height fps num den frames"
  "$CT_FFPROBE" -v error -count_frames -select_streams v:0 \
      -show_entries stream=width,height,r_frame_rate,nb_read_frames \
      -of default=nw=1 "$1" 2>/dev/null | awk -F= '
        $1=="width"{w=$2} $1=="height"{h=$2} $1=="r_frame_rate"{split($2,a,"/"); fr=a[1]; fd=a[2]}
        $1=="nb_read_frames"{n=$2}
        END{print w+0, h+0, fr+0, fd+0, n+0}'
}

ct_probe_audio() { # $1 clip -> "codec channels sample_rate"
  "$CT_FFPROBE" -v error -select_streams a:0 \
      -show_entries stream=codec_name,channels,sample_rate -of default=nw=1 "$1" 2>/dev/null | awk -F= '
        $1=="codec_name"{c=$2} $1=="channels"{n=$2} $1=="sample_rate"{r=$2}
        END{printf "%s %d %d\n", c, n+0, r+0}'
}

ct_validate_clip() { # $1 clip, $2 start epoch -> sets CT_CLIP_VERDICT (OK|<reason>) and CT_CLIP_*; rc 0/1
  local f=$1 start=${2:-0}
  CT_CLIP_FRAMES=""; CT_CLIP_FPS=""; CT_CLIP_WIDTH=""; CT_CLIP_HEIGHT=""; CT_CLIP_DURATION_MS=""
  CT_CLIP_VERDICT=""
  if [ ! -f "$f" ]; then CT_CLIP_VERDICT="clip_missing"; return 1; fi
  local mt; mt=$(stat -c %Y "$f" 2>/dev/null || echo 0)
  if [ "$mt" -lt "$start" ]; then CT_CLIP_VERDICT="clip_stale_mtime_$mt"; return 1; fi

  local probe w h fr fd n
  probe=$(ct_probe_video "$f")
  read -r w h fr fd n <<<"$probe"
  CT_CLIP_WIDTH=$w; CT_CLIP_HEIGHT=$h; CT_CLIP_FRAMES=$n
  if [ "$fr" -le 0 ] || [ "$fd" -le 0 ]; then CT_CLIP_VERDICT="video_unreadable"; return 1; fi
  if [ "$n" -ne "$CT_EXPECT_FRAMES" ]; then CT_CLIP_VERDICT="frames_$n"; return 1; fi
  if [ "$w" -ne "$CT_EXPECT_WIDTH" ]; then CT_CLIP_VERDICT="width_$w"; return 1; fi
  if [ "$h" -ne "$CT_EXPECT_HEIGHT" ]; then CT_CLIP_VERDICT="height_$h"; return 1; fi
  # 12.5 fps: cross-multiply instead of floating point
  if [ $(( fr * 2 )) -ne $(( fd * 25 )) ]; then CT_CLIP_VERDICT="fps_${fr}_${fd}"; return 1; fi
  CT_CLIP_FPS="12.5"

  local dur_ms
  dur_ms=$("$CT_FFPROBE" -v error -show_entries format=duration -of default=nw=1:nk=1 "$f" 2>/dev/null \
            | awk '{printf "%d", $1*1000+0.5}')
  CT_CLIP_DURATION_MS=$dur_ms
  if [ "$dur_ms" -lt $(( CT_EXPECT_DURATION_MS - 100 )) ] || [ "$dur_ms" -gt $(( CT_EXPECT_DURATION_MS + 100 )) ]; then
    CT_CLIP_VERDICT="duration_${dur_ms}ms"; return 1
  fi

  local ac an ar
  read -r ac an ar <<<"$(ct_probe_audio "$f")"
  if [ "$ac" != "$CT_EXPECT_AUDIO_CODEC" ]; then CT_CLIP_VERDICT="audio_codec_${ac:-none}"; return 1; fi
  if [ "$an" -ne "$CT_EXPECT_AUDIO_CHANNELS" ]; then CT_CLIP_VERDICT="audio_channels_$an"; return 1; fi
  if [ "$ar" -ne "$CT_EXPECT_AUDIO_RATE" ]; then CT_CLIP_VERDICT="audio_rate_$ar"; return 1; fi

  # Decodable end to end: decode every stream to null, no decoder errors, rc 0.
  local derr
  derr=$("$CT_FFMPEG" -v error -i "$f" -f null - 2>&1) || { CT_CLIP_VERDICT="decode_failed"; return 1; }
  if [ -n "$derr" ]; then CT_CLIP_VERDICT="decode_errors"; return 1; fi

  CT_CLIP_VERDICT="OK"
  return 0
}

ct_find_new_clip() { # $1 outdir, $2 before-list file, $3 start epoch -> path or ""
  find "$1" -maxdepth 1 -name '*.mp4' -newermt "@$3" -printf '%T@ %p\n' 2>/dev/null \
    | sort -n | awk 'NR==1{first=$0} {last=$0} END{if (last!="") sub(/^[^ ]+ /,"",last); print last}'
}

# --- worker execution --------------------------------------------------------------------

ct_write_fallback_time() { # $1 outdir, $2 wall seconds (used when /usr/bin/time is absent)
  local out=$1 wall=$2 peak
  peak=$(awk 'NR>1 && $9 ~ /^[0-9]+$/ {if ($9>m) m=$9} END{print m+0}' "$out/sampler.log" 2>/dev/null)
  {
    printf 'Elapsed (wall clock) time (h:mm:ss or m:ss): %d:%02d:%02d\n' $(( wall / 3600 )) $(( (wall % 3600) / 60 )) $(( wall % 60 ))
    echo "Maximum resident set size (kbytes): $peak"
  } > "$out/stderr-time.log"
}

ct_peak_vram_mib() { # $1 nvidia-smi.csv -> peak used MiB
  [ -f "$1" ] || { echo 0; return 0; }
  awk -F, '{gsub(/MiB/,"",$2); gsub(/ /,"",$2); if ($2 ~ /^[0-9.]+$/ && $2+0>m) m=$2+0} END{print m+0}' "$1" 2>/dev/null
}

ct_peak_vmhwm_kb() { # $1 sampler.log
  [ -f "$1" ] || { echo 0; return 0; }
  awk 'NR>1 && $9 ~ /^[0-9]+$/ {if ($9>m) m=$9} END{print m+0}' "$1" 2>/dev/null
}

ct_run_worker() { # $1 job json, $2 out dir, $3 log prefix
  # globals after: CT_LAST_STATE CT_LAST_RC CT_LAST_REASON CT_LAST_CLIP
  #                CT_LAST_WORKER_PID CT_LAST_START_* CT_LAST_END_* CT_LAST_WALL
  local job=$1 out=$2 pfx=$3
  mkdir -p "$out"
  CT_LAST_START_EPOCH=$(date +%s)
  CT_LAST_START_UTC=$(ct_utc)
  echo "$CT_LAST_START_EPOCH" > "$out/start-epoch.txt"
  local pidfile="$out/worker.pid"
  rm -f "$pidfile" "$out/.clips-before"
  find "$out" -maxdepth 1 -name '*.mp4' -printf '%f\n' 2>/dev/null | sort > "$out/.clips-before" || true

  local sampler
  sampler=$(ct_start_sampler "$pidfile" "$out/sampler.log")

  cd "$CT_WAN_DIR" || { CT_LAST_STATE=failed; CT_LAST_REASON="no_wan_dir"; CT_LAST_RC=1; return 1; }
  local -a launch=( "$CT_PYTHON" -u wgp.py --offline --process "$job" --output-dir "$out" )

  if [ -x "$CT_TIME" ]; then
    "$CT_TIME" -v -o "$out/stderr-time.log" \
      bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$pidfile" "${launch[@]}" \
      > "$out/$pfx.log" 2> "$out/$pfx.stderr" < /dev/null 9>&- &
  else
    bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$pidfile" "${launch[@]}" \
      > "$out/$pfx.log" 2> "$out/$pfx.stderr" < /dev/null 9>&- &
  fi
  local tpid=$!

  local now size last_size=-1 last_change=$CT_LAST_START_EPOCH timed_out=0 timeout_reason=""
  local deadline=$(( CT_LAST_START_EPOCH + CT_MAX_SECONDS ))
  while kill -0 "$tpid" 2>/dev/null; do
    now=$(date +%s)
    size=$(stat -c %s "$out/$pfx.log" 2>/dev/null || echo 0)
    if [ "$size" != "$last_size" ]; then last_size=$size; last_change=$now; fi
    if [ $(( now - last_change )) -ge "$CT_PROGRESS_TIMEOUT" ]; then
      timed_out=1; timeout_reason="no_progress_${CT_PROGRESS_TIMEOUT}s"; break
    fi
    if [ "$now" -ge "$deadline" ]; then
      timed_out=1; timeout_reason="max_wall_${CT_MAX_SECONDS}s"; break
    fi
    sleep 2
  done

  if [ "$timed_out" = 1 ]; then
    local wp; wp=$(cat "$pidfile" 2>/dev/null || true)
    if [ -n "$wp" ]; then
      command -v pkill >/dev/null 2>&1 && pkill -TERM -P "$wp" 2>/dev/null
      kill -TERM "$wp" 2>/dev/null
      sleep 3
      command -v pkill >/dev/null 2>&1 && pkill -KILL -P "$wp" 2>/dev/null
      kill -KILL "$wp" 2>/dev/null
    fi
    kill -KILL "$tpid" 2>/dev/null
  fi

  wait "$tpid" 2>/dev/null
  local rc=$?
  kill "$sampler" 2>/dev/null
  CT_LAST_END_EPOCH=$(date +%s)
  CT_LAST_END_UTC=$(ct_utc)
  CT_LAST_WALL=$(( CT_LAST_END_EPOCH - CT_LAST_START_EPOCH ))
  CT_LAST_WORKER_PID=$(cat "$pidfile" 2>/dev/null || echo "")
  [ -x "$CT_TIME" ] || ct_write_fallback_time "$out" "$CT_LAST_WALL"
  CT_LAST_CLIP=""

  if [ "$timed_out" = 1 ]; then
    CT_LAST_STATE=timeout; CT_LAST_RC=124; CT_LAST_REASON="$timeout_reason"
    return 124
  fi
  if [ "$rc" -ne 0 ]; then
    CT_LAST_STATE=failed; CT_LAST_RC=$rc; CT_LAST_REASON="worker_exit_$rc"
    return "$rc"
  fi

  local clip verdict
  clip=$(ct_find_new_clip "$out" "$out/.clips-before" "$CT_LAST_START_EPOCH")
  if [ -z "$clip" ]; then
    CT_LAST_STATE=failed; CT_LAST_RC=1; CT_LAST_REASON="no_fresh_clip"
    return 1
  fi
  CT_LAST_CLIP=$clip
  ct_validate_clip "$clip" "$CT_LAST_START_EPOCH"
  verdict="$CT_CLIP_VERDICT"
  if [ "$verdict" = "OK" ]; then
    CT_LAST_STATE=complete; CT_LAST_RC=0; CT_LAST_REASON=ok
    return 0
  fi
  CT_LAST_STATE=failed; CT_LAST_RC=1; CT_LAST_REASON="clip_invalid:$verdict"
  return 1
}

# --- attempt record (JSON, one per attempt) ----------------------------------------------

ct_json_escape() { printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g'; }

ct_write_attempt_json() { # $1 out, $2 attempt_id, $3 job, $4 state, $5 reason, $6 rc
  local out=$1 id=$2 job=$3 state=$4 reason=$5 rc=$6
  local jobsha=""; [ -f "$job" ] && jobsha=$(sha256sum "$job" 2>/dev/null | awk '{print $1}')
  local outputs="null"
  if [ -n "${CT_LAST_CLIP:-}" ] && [ -f "${CT_LAST_CLIP}" ]; then
    outputs=$(printf '[{"path": "%s", "sha256": "%s", "bytes": %s, "frames": %s, "fps": %s}]' \
      "$(ct_json_escape "$CT_LAST_CLIP")" \
      "$(sha256sum "$CT_LAST_CLIP" | awk '{print $1}')" \
      "$(stat -c %s "$CT_LAST_CLIP")" \
      "${CT_CLIP_FRAMES:-0}" "${CT_CLIP_FPS:-0}")
  fi
  local vram; vram=$(ct_peak_vram_mib "$out/nvidia-smi.csv")
  local hwm; hwm=$(ct_peak_vmhwm_kb "$out/sampler.log")
  local rb=0 wb=0 cwb=0
  if [ -s "$out/sampler.log" ]; then
    read -r rb wb cwb < <(awk 'NR>1 && $10 ~ /^[0-9]+$/ {if ($10>r) r=$10; if ($11>w) w=$11; if ($12>c) c=$12} END{print r+0, w+0, c+0}' "$out/sampler.log")
  fi
  cat > "$out/attempt.json" <<EOF
{
  "attempt_id": "$id",
  "run_id": "$(basename "$(dirname "$(dirname "$out")")")",
  "job": "$(ct_json_escape "$job")",
  "job_sha256": "$jobsha",
  "launch_source": "$(ct_json_escape "$CT_LAUNCH_SOURCE")",
  "runner": "$(ct_json_escape "$0")",
  "started_utc": "${CT_LAST_START_UTC:-}",
  "ended_utc": "${CT_LAST_END_UTC:-}",
  "wall_seconds": ${CT_LAST_WALL:-0},
  "worker_pid": ${CT_LAST_WORKER_PID:--1},
  "exit_code": $rc,
  "status": "$state",
  "reason": "$(ct_json_escape "$reason")",
  "progress_timeout_seconds": $CT_PROGRESS_TIMEOUT,
  "max_seconds": $CT_MAX_SECONDS,
  "measurements": {
    "vram_peak_sampled_mib": $vram,
    "ram_peak_vmhwm_kib": $hwm,
    "disk_read_bytes": ${rb:--1},
    "disk_write_bytes": ${wb:--1},
    "disk_cancelled_write_bytes": ${cwb:--1}
  },
  "outputs": $outputs
}
EOF
}

ct_job_already_complete() { # $1 run base dir (runs/baseline_<name>)
  local base=$1 d
  for d in "$base"/attempts/*/; do
    [ -f "$d/attempt.json" ] || continue
    grep -q '"status": "complete"' "$d/attempt.json" && return 0
  done
  # legacy single-dir runs (pre-attempt layout)
  if [ -f "$base/exit-code.txt" ] && [ "$(cat "$base/exit-code.txt" 2>/dev/null)" = "0" ] \
     && ls "$base"/*.mp4 >/dev/null 2>&1; then
    return 0
  fi
  return 1
}
