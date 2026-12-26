# 24 Dec 2026 — duplicate baseline chain: what relaunched it, and what survived

**TL;DR** The p03_texture and p05_short 100-step jobs each ran **twice** on 24 Dec. Nothing in the repo
relaunched them: the `ColdTailChain2` Windows Scheduled Task was registered with a **one-time trigger at
23:59 CST (05:59 UTC) on 23 Dec** and was also started by hand at 17:11 CST. The manual start ran the chain
(01:40 UTC / 04:09 UTC completions); the 23:59 trigger fired the same task a second time (08:27 UTC / 10:56 UTC
completions). The two passes are 6 h 47 min apart on both jobs, which is the start-to-start offset of the two
launches (17:11 CST vs 23:59 CST = 6 h 48 min).

## Evidence

- `schtasks /query /TN ColdTailChain2 /FO LIST /V` → Schedule Type: **One Time Only**, Start Time
  **11:59:00 PM**, Start Date **12/23/2026**, Last Run Time **12/23/2026 11:59:00 PM**, Last Result 0,
  *Stop If Still Running: Disabled*.
- `runs/baseline_set/progress.log` has two passes:

  | line | completion (UTC) |
  |---|---|
  | p02_camera-s42-100 exit=0 | 2026-12-23T18:01:03Z |
  | p03_texture-s42-100 exit=0 | 2026-12-24T01:40:03Z |
  | p05_short-s42-100 exit=0 | 2026-12-24T04:09:50Z |
  | ALL DONE | 2026-12-24T04:09:50Z |
  | p03_texture-s42-100 exit=0 | 2026-12-24T08:27:12Z |
  | p05_short-s42-100 exit=0 | 2026-12-24T10:56:55Z |
  | ALL DONE | 2026-12-24T10:56:55Z |

- Second-pass `preflight.txt` (p03) is `date=2026-12-24T05:59:03Z` — exactly 23:59 CST, the task trigger time.
  The first-pass preflight was overwritten by the second pass; its timestamp came from the 17:11 CST launch.

## What survived

The clip writer never overwrites: each attempt wrote its own timestamped `.mp4`, so **both attempts' clips
are on disk**. Only the per-attempt logs (`baseline.log`, `sampler.log`, `nvidia-smi.csv`, `stderr-time.log`,
`preflight.txt`, `exit-code.txt`) were replaced by the second pass.

| job | attempt | started (UTC) | completed (UTC) | clip file | sha256 | bytes |
|---|---|---|---|---:|---:|---:|
| p03_texture | 1 (17:11 CST launch) | 23 Dec 17:10 | 24 Dec 01:40:03 | `runs/baseline_p03_texture-s42-100/2026-12-23-19h39m57s_…mp4` | `c03a0c5a4a5b6ae3bad5996108bd02d331ebb3bdd807cbb3e1736973f382c001` | 5,189,807 |
| p03_texture | 2 (23:59 CST trigger) | 24 Dec 05:59 | 24 Dec 08:27:12 | `runs/baseline_p03_texture-s42-100/2026-12-24-02h27m07s_…mp4` | `c577e33785b7fd10a8e58def95ff78e3498429f7d4dee58e291511becdeef135` | 5,189,807 |
| p05_short | 1 (17:11 CST launch) | 24 Dec 01:40 | 24 Dec 04:09:50 | `runs/baseline_p05_short-s42-100/2026-12-23-22h09m38s_…mp4` | `f33ea1f90cadc44289d9d11fe979aa7d5678c999c37c503c9f88edbf12db75c7` | 6,837,350 |
| p05_short | 2 (23:59 CST trigger) | 24 Dec 08:27 | 24 Dec 10:56:55 | `runs/baseline_p05_short-s42-100/2026-12-24-04h56m45s_…mp4` | `f2d32112a43021eeebadd016eea367ffd33708935151da68e2f30efcc74f7340` | 6,837,350 |

**Media properties (all four, `ffprobe`):** h264 video 896 × 512, `r_frame_rate=25/2` (12.5 fps), 125 frames,
`format.duration=10.000000` s; audio aac, 44100 Hz, 2 channels, 432 frames (10.0 s). Bitrate 4,151,845 (p03)
and 5,469,880 (p05).

**Decoded content is bit-identical between the two attempts** — the mp4 hashes differ only in container
metadata (`creation_date`, `creation_timestamp`, `generation_time` in the `comment` tag):

| job | decoded video md5 | decoded audio md5 |
|---|---|---|
| p03_texture | `e4e71bc58ac86a26d78936834322ee44` | `d21cd90f8d6a45fea72f17a3f599d529` |
| p05_short | `782854ce1dd10fdc25b1d1ce3eb871f7` | `722a8dc83c95dd5c344a417dd4f8b877` |

That is the determinism noise band = 0 result repeating, independent of the earlier run 3 / run 4 check.

## Attribution and gaps

- **Attribution is by filename timestamp** (the writer stamps local time into the name) and matches the
  two `progress.log` completion times. Attempt 1 = the `2026-12-23-…` files, attempt 2 = the `2026-12-24-…`
  files. Confidence: high.
- **Attempt 1 logs are gone** — overwritten by attempt 2, same paths. Only its clip, its `generation_time`
  tag (p03: 8904 s; attempt 2: 8861 s) and the `progress.log` completion line remain. Its per-attempt
  sampler/memory/IO data is **unavailable** and must be recorded as such in the ledger.
- The `preflight.txt` now on disk belongs to attempt 2 only.
- Attempt 2's `stderr-time.log` gives elapsed 2:28:08 (p03) / 2:29:42 (p05); peak RSS 39,067,352 KiB /
  37,909,264 KiB.

## Fix (in this commit series)

- Runner acquires a single chain lock (`flock -n` on `coldtail/.chain.lock`, exit 4 on a second concurrent
  launch) — see `scripts/ctlib.sh`, `scripts/run-baseline-set.sh`, `scripts/run-screen.sh`.
- Every attempt gets a unique ID and fresh directory under `runs/<run>/attempts/<attempt_id>/`; completed
  jobs refuse to re-run unless `--repeat` (or `COLDTAIL_ALLOW_REPEAT=1`) is passed, and a repeat never
  deletes earlier artifacts.
- Operational rule: a Scheduled Task used for a launch must be **deleted after it is started**, or its trigger
  time must be left unset (`schtasks /create` with a far-future date) — never a one-time trigger that can
  fire again while the task is still registrable. `Stop If Still Running` was Disabled, so a second
  trigger ran the chain again even though the first had finished.
