# Baseline 100-step — two failed runs (pipe, then OOM)

**Date:** 22 Dec 2026 · **Author:** Quill · **Status:** no baseline clip yet

Both runs used the frozen `configs/baseline-settings.json` (MAGI-2 preview, 896×512, 125 frames,
100 steps, seed 42) on the test machine / Ubuntu WSL (user `coldtail`), WanGP at `~/coldtail/WanGP`,
40 GB WSL memory cap. Outputs live on the test machine under `~/coldtail/runs/`.

## Run 1 — 2026-12-21 19:49 → 22:14 (2h25m)

- **Failed at step 98/100**: `BrokenPipeError` in `wgp.py`'s progress writer (the reader end of the
  logging pipe went away), exit 250. No clip written.
- **Cause / fix:** stdout had been piped to a reader that could die. Now stdout goes straight to a
  file (`> baseline.log 2> stderr-time.log`), no pipe.
- **Timing:** steady 88.1 s/step (app estimate 2h27).
- **Memory:** flat ~29.2 GB peak of 40 GB WSL; swap untouched; `RSS` max ~37 GB.
- Artifacts: `~/coldtail/runs/baseline-100step/` — `baseline.log`, `stderr-time.log`,
  `memory-samples.log`, `nvidia-smi.csv`, `exit-code.txt` (250).

## Run 2 — 2026-12-22 09:53 → 11:34 (1h24m, step 46/100)

- **Killed by the kernel OOM killer**, exit 247 (`/usr/bin/time` reports "exited with non-zero
  status 247"). `dmesg`: `Out of memory: Killed process 25270 (python) total-vm:357403884kB,
  anon-rss:24778496kB`; the OOM killer re-fired several times against the same dead pid.
- **Memory trace** (`memory-samples.log`, free -m every 5 s):
  - step 1–44: ~27 GB used + ~13 GB page cache, 2.5–2.9 GB swap — same as run 1.
  - from 11:14:50 (inside step 46): used 27.6 → 31.2 → 34.4 → 37.2 → 39.7 GB; **page cache
    collapsed to ~0**; swap went 3.9 → 10 GB (full).
  - step time: 94 s → 116 s → 165 s as swap filled.
    (step 44 finished at 1h17m10s, 45 at 1h19m58s, 46 at 1h24m37s).
- **OOM dump clue — explained (Claude review, 22 Dec):** the thread that tripped the allocation failure
  was `cuda-EvtHandlr`, with a **v9fs (9p) read in the stack**
  (`netfs_read_to_pagecache → v9fs_issue_read → p9_client_read`). `/usr/lib/wsl/drivers` is a 9p mount
  holding the NVIDIA user-mode driver; with page cache at ~0 the CUDA driver had to re-read its own code
  pages from that share. It is a victim of the memory pressure, not the model reading files — the open
  question about a 9p model read is closed. `anon_thp: 21653504 kB` in an OOM report is a node-wide system
  counter, not a per-process one (THP is in `madvise` mode); it does not show python doubling.
- **Difference from run 1:** same command, same settings, same 40 GB cap — but run 1 peaked at
  29.2 GB with no swap for 98 steps, run 2 started with 2.5–2.9 GB in swap from step 1. At the kill,
  python's `anon-rss` was 24.7 GB while VM-wide "used" was 39.7 GB — about 15 GB was outside the process.
  The 40 GB `memory=` cap is per VM; Ubuntu, the ComfyUI WSL distribution and a second WSL distribution share one kernel and
  one pool. **Which distro/process holds that memory is not yet identified** (not proven to be one distro;
  kernel accounting and other processes can contribute). The kernel killed the biggest process, ours.
- Artifacts: `~/coldtail/runs/baseline-100step-r2/` (same file set; `exit-code.txt` = 247).

## What the review changed (22 Dec)

Claude's review is `docs/2026-12-22-claude-review.md`; Mike's review agrees with the pre-start check and the
whole-VM lease, with three cautions carried into the protocol:

- **Whole-VM lease needs coordination.** Mike confirms the window and pauses the ComfyUI WSL distribution and Salad;
  `wsl --shutdown` stops every distro and is only done during that window with his sign-off.
- **Measure before naming the owner.** Inspect the running distros and their processes during the lease
  window. The per-process sampler inside Ubuntu would miss it: other distros are in separate PID namespaces.
  Sample VM-wide `MemAvailable` / `AnonPages` / `SwapFree` alongside the process's `RssAnon`.
- **36 GiB free / <256 MB swap is a starting guard, not a guarantee.** Check it against a quiet-VM baseline
  before run 3.

Other fixes in `docs/phase1-baseline-protocol.md`: commit the settings file that actually ran (the the test machine
copy differs from the repo's draft), freeze the sample set before run 3, determinism by decoded frames/audio
(mp4 container bytes differ), record `RssAnon` + cap instead of relying on `VmHWM`, subtract idle GPU use
from `nvidia-smi`, record `memory_profile` / `perc_reserved_mem_max`, and sample disk I/O during the run. The
Phase 2 hook in `docs/how-to-make-a-route-dump.md` was rewritten to fix its crash, layer identity, call
filter, probabilities, modality sizes and lowmem format.

## Run 3 — 2026-12-22 18:11 → 20:39 UTC (2h28m25s) — **PASSED, first baseline clip**

Whole-VM lease window held by Mike (the ComfyUI WSL distribution stopped, the GPU-leasing app paused, only Ubuntu running). Pre-start
gate: MemAvailable 38 GiB, swap 0 MiB, AnonPages 0 GiB, GPU idle 256 MiB, load 0.11. Ran the committed
`configs/baseline-settings.json` (job sha256 `0e818b8a…`, WanGP `57dacc4`), p01_dialogue seed 42, 100 steps,
stdout straight to file, held SSH session so WSL could not idle-shutdown.

- **Exit 0.** Clip: `runs/baseline_p01_dialogue_s42/2026-12-22-14h39m32s_seed42_….mp4`, 5.4 MB (5,558,529 B),
  896×512, 125 frames. Queue: 1/1 in 2h28m25s → ~88 s/step steady.
- **VRAM peak 6,301 MiB** / 12,227 MiB; **process VmHWM 38.5 GB**, RssAnon peak 29.3 GB; **VM MemAvailable
  min 10.5 GB** (from 38 GB at start). Swap stayed at ~1 MiB used.
- **Disk: read_bytes 7.96 TB** over the run (~0.9 GB/s average). Write 5.4 MB (the mp4).
- Model load log: 24,064 of 110,592 experts pinned to reserved RAM (9,978 MB), 1 of its blocks unpinned
  ("reserved RAM is short"); 126 of 338 expert groups in file cache, 212 read from the checkpoint each pass.
  Text encoder: 49 of 64 parts kept in file cache, 15 read straight to GPU each use.
- Artifacts: `preflight.txt`, `baseline.log`, `stderr-time.log`, `nvidia-smi.csv`, `sampler.log`
  (VM-wide), `sampler-proc.log` (per-pid), `swap-after.log`, `exit-code.txt` (0).
- Lease released; Mike confirmed the GPU-leasing app back on Automatic. the ComfyUI WSL distribution stayed stopped (it was stopped
  before the window).

## Next

1. Second baseline clip (same prompt/seed, for determinism noise band), then the rest of the frozen
   6×2 sample set at 100 steps (~30 h GPU at ~2.5 h/clip) — agree scheduling with Mike.
2. Phase 2: routing hook collection now that a clean full-length run is proven.
3. Phase 1 report: memory / time / disk / determinism numbers from runs 1–3, including the 7.96 TB read figure
   (that is the stat the whole study is about).
4. Worth an A/B later: whether the 40 GB `.wslconfig` cap helps at all — both completed 4-step controls showed
   no steady-state gain over 23 GiB, and run 1 (40 GB) was no faster than the 23 GiB smoke.
