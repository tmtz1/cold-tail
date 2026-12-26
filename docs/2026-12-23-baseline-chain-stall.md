# 23 Dec 2026 — baseline extension: p02 done, chain stalled 5 h on an empty job path, resumed

**TL;DR** p02_camera passed (exit 0, 2h28m, 6.3 MB clip at 12:01 CST). The chain then silently stalled
for ~5 hours: `run-baseline-set.sh` resolved `jobs/p03_texture-s42-100.json` to an empty string on the
second job (it had already `cd`ed into WanGP), so `wgp.py --process ""` started and sat idle (GPU 0 %,
638 MiB, RSS 1.3 GB). the owner's 17:10 check-in caught it. Killed, relaunched the two remaining jobs
(absolute paths) via a new Scheduled Task `ColdTailChain2` at 17:11 CST; verified loading + 100 % GPU.

## What happened, in order

- 09:32 CST — `ColdTailChain` (Scheduled Task → attached `wsl.exe`) launched `run-chain.sh` with three
  relative job paths. p02_camera ran normally (preflight clean, 38 GiB avail, 2h28m, exit 0).
- 12:01 CST — p02 wrote its clip; the loop moved to job 2. `JOB=$(realpath "$JOB")` now ran with cwd
  `~/coldtail/WanGP`, where `jobs/` does not exist → `realpath` printed nothing → `NAME=""` →
  `RUN=runs/baseline_` → `wgp.py --offline --process "" --output-dir .../runs/baseline_`.
  wgp started its web UI, never got a task, and idled. `preflight.txt` in that dir shows the tell:
  `job=` and `job_sha256=` empty.
- 17:10 CST — caught on a status check. GPU idle, no p03 clip, no progress line.
- 17:11 CST — killed the chain + stuck wgp; `ColdTailChain2` → `run-chain2.sh` with ABSOLUTE job paths.

## Fix in the repo

`scripts/run-baseline-set.sh` now resolves and validates every argument (`realpath`, `[ -f ]`) BEFORE
the loop changes directory, and exits 2 with `FATAL: job file not found: <arg>` instead of running wgp
with an empty path. Deployed copy on the test machine keeps the old bytes while the current chain runs; the
fixed version goes live when the chain finishes.

## State after the fix (17:15 CST)

- p03_texture-s42-100 running in `runs/baseline_p03_texture-s42-100` (loaded: 126/338 expert groups
  in VRAM, 6.4 GB used, ~100 % GPU). ETA ~19:40 CST.
- p05_short-s42-100 queued behind it. ETA ~22:10 CST.
- Watcher `proc_f7eb541bf886` (watch_baseline_set.py) still running on `runs/baseline_set/progress.log`,
  will print `CHAIN_DONE` at ALL DONE.
- Mike: Salad stays paused until ALL DONE is confirmed.
- Junk dir to delete afterwards: `runs/baseline_` (the empty-job idle run).

## Lesson

Never pass a relative path across a `cd` in a chained script. Resolve to absolute up front and fail
loudly on an empty resolution. A silent `""` job path turns into an idle GPU and an invisible stall.
