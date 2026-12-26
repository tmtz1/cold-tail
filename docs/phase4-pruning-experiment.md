# Phase 4 — experiment 1: bottom-q expert pruning (screening protocol)

**Date:** 22 Dec 2026 · **Author:** Quill · **Status:** built and staged, waiting for a lease window

## What this tests

Phase 3 found no hot set (a call touches 90–98 % of all 110,592 expert units) but a thin tail:
**bottom 25 % of experts by routing mass carry 0.3–2.6 % of a call's mass, bottom 50 % carry 3.8–13.9 %.**
Experiment 1: mask the bottom q of each (layer, head)'s 256 experts before the top-6 choice, renormalise over the
survivors, and ask whether the clip survives.

Plan's rule: one lever per experiment; the original checkpoint stays untouched (runtime mask only); the same
frozen prompts/seeds; memory, disk, time and quality recorded.

## Masks

`make_prune_masks.py` reads `route_stats.npz` (run 4 dump: routing mass over 14 calls = steps 0,1,2,8,33,66,99 ×
cond/uncond, all 36 layers × 12 heads), pools per (layer, head), ranks the 256 experts, and keeps the top
(1-q)·256. Bool array `[36, 12, 256]`, True = keep. Masks live at
`~/coldtail/masks/keep_q25.npy`, `keep_q50.npy` (and `keep_q10.npy` for reference).

| q | experts kept | pooled mass kept (mean / min over 432 (l,h)) |
|---:|---:|---|
| 10 % | 230 | 0.9950 / 0.9860 |
| 25 % | 192 | 0.9623 / 0.9273 |
| 50 % | 128 | 0.8409 / 0.7619 |

**Leakage caveat:** the mask is derived from p01_dialogue's routing (the only prompt we have dumps for). It must
not be evaluated on p01_dialogue. The screen uses p05_short and p03_texture instead (different prompt types from
the frozen set). A final Phase-4 mask should pool routing over the full Phase-2 dataset (≥3 prompts × 2 seeds)
when that exists.

## Code change

`instrumentation/wangp-57dacc4-route-hook-and-prune.diff` — the run 4 hook plus an env-gated mask:
`COLDTAIL_PRUNE_MASK=<path.npy>`. In `MultiHeadMoE.forward`, the pruned experts are set to −inf on the selection
score (`scores + expert_bias`) before `topk(6)`; the surviving 6 keep their original sigmoid scores, L1-normalised
exactly as before. Env unset → the only cost is one `_ct_keep_mask()` call returning None (passive; the run 4
baseline behaviour).

## Screening protocol (reduced steps, this is the new §10 protocol written down)

The full frozen-set evaluation is 12 clips × ~2.5 h = ~30 h per config — too much to spend before knowing
whether a lever is dead. So:

**Screen = 2 prompts × 1 seed (42) × 20 steps** — p05_short (plain sentence) and p03_texture (close-up texture).
20 steps ≈ 30 min per clip (88–89 s/step measured) → **~1 h per config**. Three configs:

1. `screen_base` — do not set mask (baseline screen reference)
2. `screen_q25` — COLDTAIL_PRUNE_MASK=masks/keep_q25.npy
3. `screen_q50` — COLDTAIL_PRUNE_MASK=masks/keep_q50.npy

Jobs: `configs/screen-jobs/*-s42-20.json` (all other settings identical to the baseline settings). Runner:
`scripts/run-screen.sh <TAG> <mask.npy|none>` — writes `runs/screen_<TAG>/preflight.txt`, per-job `.log`,
`.stderr`, `.exit`, and the clip(s). Preflight gate as for the baseline: MemAvailable ≥36 GiB, swap <256 MiB.

**Gate (screen → full):** each pruned screen clip is compared with the same-config baseline screen clip
(p05: base vs q25/q50, same seed/steps):
- objective: per-frame PSNR/SSIM, LPIPS; audio waveform/spectral difference (clips are same-seed same-steps, so
  any difference is the pruning; the determinism band is 0 from runs 3 vs 4);
- subject: does the clip still show the prompted content (fox in snow; cloth on walnut)? visual + VLM check.
- A config that collapses at 20 steps is dead. A config that survives goes to 100-step full evaluation
  (frozen set 6×2) and blind A/B.

**Cost:** 3 configs × ~1 h = ~3 h GPU + one lease window. If both survive, full evaluation is 2 × 30 h.

## Run list for the lease window

- [ ] baseline screen: `run-screen.sh base none`
- [ ] q25: `run-screen.sh q25 ~/coldtail/masks/keep_q25.npy`
- [ ] q50: `run-screen.sh q50 ~/coldtail/masks/keep_q50.npy`

Expected: ~3 h. Run sequentially so gate at start of each catches VM busy.

## Staged pointers

- masks: `~/coldtail/masks/keep_q25.npy` (sha256 f42a969f…), `keep_q50.npy` (3b7ebbc1…),
  `keep_q10.npy` (a69b54c8…)
- jobs: `~/coldtail/jobs/screen/{p05_short,p03_texture}-s42-20.json`
- runner: `~/coldtail/run-screen.sh`
- code: `preview_model.py` patched (hook + prune) on the test machine; local diff in `instrumentation/`
