# Phase 4 experiment 1 — bottom-q pruning screen, results

**Date:** 23 Dec 2026 · **Author:** Quill · **Status:** screen complete (3 configs, 2 prompts × 20 steps)

All three screens ran on the test machine (Ubuntu WSL), sequentially, exit 0, ~30.5 min per clip (~61 min per config):
`screen_base` 01:11→02:23Z, `screen_q25` 02:23→03:24Z, `screen_q50` 03:24→04:27Z. Preflight clean each time (MemAvailable 38 GiB,
swap ≤26 MiB, GPU 228 MiB at start). Masks sha256 verified in preflight. GPU idle after.

## Objective difference vs base (same prompt, seed 42, 20 steps; determinism band is 0)

| prompt | config | PSNR avg | SSIM all |
|---|---|---:|---:|
| p03_texture | q25 | 18.36 | 0.720 |
| p03_texture | q50 | 18.39 | 0.723 |
| p05_short | q25 | 20.80 | 0.791 |
| p05_short | q50 | 19.79 | 0.805 |

q25 vs q50 also differ at the same level (p03 PSNR 20.7, p05 23.2) — expected: a routing change at step 0 diverges the
trajectory, so pixel metrics only say "different sample from the same distribution", not "degraded". Quality call is
visual.

## Visual gate (contact sheets, rows = base/q25/q50, cols = t=1/5/9 s)

- **p03_texture (walnut tabletop / cloth wipe):** all three rows coherent; walnut grain, sawdust, cloth and hand all present
  at every timestamp. No collapse or artifacts at q25 or q50. Base's t=9 s frame is a near-black occlusion (cloth over lens);
  q25/q50 keep the tabletop readable. **Pass.**
- **p05_short (red fox in snow at dawn):** subject survives in both, but fidelity degrades with q.
  - q25: fox present, motion flattens (trot → standing), slightly blobby body/legs by t=9 s. Mild artifacts, no collapse.
  - q50: clear degradation by t=5–9 s — smeared/doubled face, indistinct legs, lumpy body, heavy blur. **Fails the quality gate**
    on this prompt.

Contact sheets: `cold-tail/screen/screen_grid_p03.png`, `screen_grid_p05.png` (local sandbox; clips also in `screen/`).

## Read

- q25 survives; q50 does not hold up on the moving-subject prompt. Gate (as written) is per-config across both prompts, so
  **q25 advances to the 100-step full evaluation** (frozen set 6×2) if we want to spend ~30 h on it; **q50 is dead** and
  q10 is not worth running (tiny tail, q25 already shows motion flattening).
- Caveat repeated from the protocol: masks were derived from p01_dialogue routing; a final mask should pool the full Phase-2
  dataset, and the frozen-set evaluation should use a fresh mask.
- Question for the owner: does q25 earn a 30 h full evaluation (12 clips) plus blind A/B, or is "bottom 25 % costs moving-subject
  fidelity" already the write-up-worthy answer? Memory/time winner at q25 is small anyway: the 12 GB fit never depended on
  pruning (it fits at base, ~6.3 GB VRAM).
