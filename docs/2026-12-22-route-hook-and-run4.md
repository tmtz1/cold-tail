# Phase 2 route hook applied — run 4 staged (determinism + first routing dump)

**Date:** 22 Dec 2026 · **Author:** Quill · **Status:** staged on the test machine, waiting for a lease window

## What changed

Hook applied to `~/coldtail/WanGP/models/magi2/preview_model.py` (the exact diff:
`instrumentation/wangp-57dacc4-route-hook.diff`; original saved as
`~/coldtail/preview_model.py.orig-57dacc4`). WanGP is at `57dacc4` + this one modified file.
The hook is **env-gated and passive**: with `COLDTAIL_DUMP_DIR` unset, `_ct_wants()` is False and the only cost is
a list append that never happens. `_ct_call` still increments (one int per forward).

Changes: `import os/json`; module-level `COLDTAIL_DUMP_DIR` / `COLDTAIL_DUMP_CALLS` / `COLDTAIL_DUMP_KEYS` read
once at import; `_ct_layer` (0..35) assigned in `Magi2PreviewTransformer.__init__` by enumerating
`layer.mlp.moe_mlp` in `self.block.layers`; `_ct_seq_sizes` stashed by `MultiHeadMoELayer.forward` before the
`moe_mlp` call; per-head `choice`/`probs` copied to CPU (uint8 / float32) when the call is selected, and one
`torch.save` per layer-call after the head loop; a `call{c:04d}.meta.json` sidecar (seq_sizes) written when
`moe_key == 0`; `_ct_call += 1` at the end of `MultiHeadMoE.forward`.

- Call index `call = 2*step + branch` (0 = conditional, 1 = unconditional): in this port `joint_pass` was
  false in run 3 ("Boost off … the predictions run one after the other"), so `_predict` calls the transformer
  once per branch, in `[prompt, negative]` order; each MoE layer instance is therefore called twice per step.
- File format = what `nvfp4_probe.py routes` loads: `topk_indices` uint8 `[12, n, 6]`, `topk_probs` float32
  `[12, n, 6]` (after L1-normalisation × route_scale), plus `moe_key` and `call`.
- `py_compile` passes in the the test machine venv.

## Run 4 plan

- **Smoke first:** 4-step smoke (`scripts/run-hook-smoke.sh`) with `COLDTAIL_DUMP_CALLS=0,1` (step 0, both
  branches, all 36 layers) → checks the hook runs, measures dump size per layer-call and per-call write time,
  and the clip is compared frame-for-frame with the existing 4-step smoke clip (hook-neutrality check).
- **Then baseline run 4** (`scripts/run-baseline-r4.sh`): same job as run 3 (p01_dialogue, seed 42, 100 steps,
  `0e818b8a…`), stdout to file, VM-wide + per-process samplers, plus
  `COLDTAIL_DUMP_CALLS=0,1,2,3,4,5,16,17,66,67,132,133,198,199` = steps 0,1,2,8,33,66,99 (14 calls × 36
  layers). Expected dump ≈ 14 × 36 × ~21 MB ≈ 10.4 GB (to confirm from the smoke); C: had 48 GB free.
  Timing from run 4 is NOT a baseline number (hook writes inflate it); run 3 is the timing baseline.
- **What run 4 answers:** (a) determinism noise band — decoded frames of run 3 vs run 4, same seed/settings;
  (b) hook neutrality — same comparison, since a neutral hook must not change the frames; (c) first full-length
  routing dataset: 7 timesteps × 2 CFG branches × 36 MoE layers × 12 heads × 256 experts.

## Status / blocker

Run 4 is staged but **not started**: waiting on a whole-VM lease window from Mike. At 15:00 CST Mike found
the GPU-leasing app stopped and disabled (it was verified running/automatic after run 3); Quill did not change it.
Window unconfirmed until that is reconciled.

## Result (22 Dec, 17:44 CST)

Run 4 completed: exit 0, 2h30m14s, clip saved (5,558,529 bytes), route dump 10,030 MB —
504 `.pt` files (14 calls × 36 layers) + 14 `.meta.json` sidecars. GPU released and lease returned to Salad.

**Determinism + hook neutrality:** decoded frames of run 3 and run 4 are bit-identical
(per-frame md5 sequence hash `19c33ccd7b3b3d886d8f61eba0605727` for both; the mp4 container bytes differ
only in mux metadata — different sha256, same frames). Same seed, same settings, 100 steps, hook active.
So: zero frame-level noise band under identical conditions, and the route hook changes nothing.

Next: pull/analyse the routing dataset (working-set size, top-K coverage, cross-timestep overlap).
