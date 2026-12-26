# Cold Tail — Phase 3 routing analysis (run 4 dump)

**Date:** 22 Dec 2026 · **Author:** Quill · **Status:** first full-length routing dataset analysed

**Data:** run 4 route dump, `determinism_p01_dialogue_s42_hook/routes/` — p01_dialogue, seed 42,
100 steps, 896×512, 14 calls × 36 MoE layers (504 `.pt` files, 10.03 GB; 14 `.meta.json` sidecars).
Calls = steps {0, 1, 2, 8, 33, 66, 99} × {conditional (even call), unconditional (odd call)}.
Sequence length per call: 57,875 tokens (conditional) / 58,023 (unconditional).
36 MoE layers × 12 heads × 256 experts = **110,592 head-local expert units**; top-6 per head per token; 552,972 bytes
per NVFP4 expert → 57.0 GiB expert store.

**Scripts:** `scripts/analyze_routes.py` (writes the JSON), `scripts/dump_stats.py` (compact histograms →
`route_stats.npz`, 8.6 MB, on the test machine at `runs/determinism_p01_dialogue_s42_hook/route_stats.npz`).
**Raw results:** `analysis/run4_route_analysis.json` in this repo.

## Headline

**The premise the study was scoped on does not hold for this model.** The plan's gate was *top-16 of 256
per head covering ≥90 % of routing mass*. Measured against that criterion (kept unchanged):

> Across 14 sampled calls for one prompt and seed, each call touched an average of 94.29% of expert units, ranging from 90.30% to 98.21%. A fixed top 16 of 256 experts per head captured 26.44% of pooled routing mass. Even selecting the best 16 separately for each call captured only 37.31% on average, ranging from 26.86% to 46.66%. The proposed 90% coverage target failed on this sample.

The per-step union (both CFG branches) touches **93.0–98.4 %**, and Jaccard(used) between the two branches
is 0.94–0.995. A per-step working set is **53.0–56.1 GiB of expert bytes** (93–98 % of the 57 GiB store),
against the ≤5–10 GB/step the gate assumed. There is no small hot set to cache.

**What this does not establish.** "Touched" means a (head, expert) unit received at least one top-6 pick in
a call; it is an upper bound on what must be fetched, not a count of experts resident in GPU memory at the
same moment. It says nothing about actual bytes transferred, how often an expert is reloaded from disk, or
how much wall time is spent waiting on transfers. The 7.96 TB of WSL process reads reported for run 3 is
process-I/O accounting alone and cannot establish how much wall time transfers cost. **Transfer throughput
is the leading hypothesis** for the gap between 2 h 28 min and the 60-minute target, and it has to be
measured before a caching or pruning design is credited with fixing it.

## Per-call working set

| call | step | branch | distinct experts | % of 110,592 | distinct per (layer,head) mean | median | k90 median (of 256) | top-16 mass mean |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 0 | cond | 99,887 | 90.3 | 231.2 | 234 | 90 | 0.444 |
| 1 | 0 | uncond | 99,862 | 90.3 | 231.2 | 234 | 89 | 0.461 |
| 2 | 1 | cond | 100,830 | 91.2 | 233.4 | 236 | 96 | 0.422 |
| 3 | 1 | uncond | 100,801 | 91.1 | 233.3 | 237 | 92 | 0.443 |
| 4 | 2 | cond | 102,434 | 92.6 | 237.1 | 239 | 103 | 0.387 |
| 5 | 2 | uncond | 102,328 | 92.5 | 236.9 | 241 | 102 | 0.401 |
| 16 | 8 | cond | 105,869 | 95.7 | 245.1 | 246 | 121 | 0.321 |
| 17 | 8 | uncond | 106,031 | 95.9 | 245.4 | 247 | 122 | 0.315 |
| 66 | 33 | cond | 108,023 | 97.7 | 250.1 | 251 | 135 | 0.280 |
| 67 | 33 | uncond | 108,205 | 97.8 | 250.5 | 251 | 137 | 0.277 |
| 132 | 66 | cond | 108,419 | 98.0 | 251.0 | 252 | 144 | 0.271 |
| 133 | 66 | uncond | 108,612 | 98.2 | 251.4 | 252 | 145 | 0.269 |
| 198 | 99 | cond | 104,263 | 94.3 | 241.3 | 245 | 107 | 0.466 |
| 199 | 99 | uncond | 104,322 | 94.3 | 241.5 | 245 | 107 | 0.467 |

`distinct` = a (head, expert) unit that received at least one top-6 pick in that call.
`k90` = how many of the 256 experts in a (layer, head) hold 90 % of that head's routing mass (sum of
`topk_probs`). Mean k90 across all 432 (layer,head) pairs × 14 calls: **114** (median), p5 53, p95 155.

## Coverage curve — mean fraction of routing mass captured by the top-m experts

Averaged over the 432 (layer, head) cells; all 14 calls.

| top-m of 256 | 8 | 16 | 32 | 64 | 96 | 128 | 160 | 192 | 224 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mean mass covered | 0.247 | 0.373 | 0.540 | 0.738 | 0.853 | 0.923 | 0.965 | 0.989 | 0.998 |

The curve is close to linear in the bulk: you need ~128 of 256 (half the table) for 90 % of the mass in a
typical (layer,head). Even pooled over all seven timesteps (a static per-layer-head set), k90 median = 155,
mean 152, max 179; a static top-16 pooled covers only 26.4 %.

**The tail is thin, though:** bottom 10 % of experts (25 of 256) carry 0.01–0.2 % of a call's routing mass,
bottom 25 % carry 0.3–2.6 %, bottom 50 % carry 3.8–13.9 %. Pruning the bottom quartile is nearly free in
mass terms at every sampled step; pruning half of the table costs 4–14 % of mass, peaking mid-trajectory.

## Time drift: the hot set is not stable

Top-16 Jaccard between two steps (mean over 432 (layer,head)):

| pair | 0→1 | 1→2 | 2→8 | 8→33 | 33→66 | 66→99 | 0→99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| top-16 Jaccard | 0.75 | 0.73 | 0.50 | 0.35 | 0.47 | 0.14 | **0.015** |

Entropy (normalised routing-mass entropy, 1.0 = uniform) moves 0.79 → 0.91 (step 66) → 0.79 (step 99):
routing diffuses through the middle of the trajectory and re-concentrates slightly at the end. A
static per-timestep-bucket set is not supported by this: pooled across all steps you need ~155 experts for 90 %.

## CFG branches diverge early, converge late

Conditional vs unconditional, same step, top-16 Jaccard: step 0 **0.37**, step 1 0.41, step 2 0.44,
step 8 0.65, step 33 0.87, step 66 0.93, step 99 **0.95**. Early steps the two branches route through
largely different experts; the distinct-count is almost identical for both.

## Layer profile

Per-layer distinct units (of 3,072 = 12 heads × 256), mean over calls: most uniform in the earliest layers
(0–6: 2,905–2,981 = 95–97 %) and layers 25–29 (2,936–2,980); most concentrated in the final layers
(32: 2,765; 33: 2,782; 34: 2,732; 35: 2,672 = 87 %) and layers 10–11 (2,715–2,792, k90 88).

This is consistent with the maintainer's summary in the lowmem repo (early layers 91–96 %, late 60–82 %) but
*more* uniform in the late layers at this shape (896×512, 57.9k tokens, 100 steps) than at 540p/4-step.

## What it means for the plan

- **Thread 1 (expert pruning):** the frequency/weight premise for pruning is *not* that there is a hot set —
  there isn't — but the thin tail is real: bottom 25 % carries almost no mass. That is the one lever this
  data puts in play. Bottom-50 % pruning is a meaningful gamble (4–14 % mass).
- **The static-tiering gate (top-16 ≥90 %):** failed, by an order of magnitude. Phase 4's 12 GiB-profile
  thesis as originally written is dead; the working set is 51–56 GiB/step.
- **The tiering idea as a whole** (expert streaming VRAM→RAM→SSD, Magnitude-style): with a per-call working
  set at 90–98 % of the table, caching cannot shrink the fetch. What remains is *how many of the 110k units
  must be hot simultaneously* — and that is ~everything.
- **Threads 3 (token redundancy) and 2 (quantisation sensitivity)** need data this run did not capture
  (token features; layer inputs). They are unaffected by the negative routing result; the pruning thread is
  the one to carry forward if any.

## Caveats

- One prompt (p01_dialogue), one seed (42), 7 of 100 timesteps, one resolution. The plan's Phase 2 called for
  ≥3 prompts × ≥2 seeds; this is the first full-length dataset and the direction is unambiguous, but the
  final tables need the rest of the frozen set.
- "Used" = chosen by ≥1 token in a top-6 pick, so it is an upper bound on what must be fetched in any
  low-memory scheme that keeps routing exactly (a pruning scheme changes the routing itself).
- The hook is verified neutral (run 3 vs run 4 decoded frames bit-identical) and determinism is exact, so
  the data is the real model's routing.

## Candidate list for Phase 4 (gate: the owner reads, picks ≤3)

1. **Bottom-q expert pruning, q = 25 % and 50 %** (mask the bottom-q by pooled routing mass per head; renormalise;
   quality vs baseline on the frozen set). Mass at stake: 0.3–2.6 % (q=25) / 3.8–13.9 % (q=50).
2. **Mixed-precision experts from a sensitivity probe** — needs a Tier-3 activation capture (2–3 layers × 2–3 steps)
   before any bit-width table exists. Not from this dump.
3. **Token-redundancy probe** — needs Tier-3 token features; not from this dump.
4. **Non-expert overhead accounting** — from Phase 1/run 3 measurement files (VRAM 6.3 GiB peak, VmHWM 38.5 GiB):
   what accounts for the 17 GiB floor; can be done without new GPU runs.

**My ranking:** 1 first (cheap, single lever, the data supports it), then 4 (free, uses numbers already in hand),
then decide whether 2/3 are worth a capture run at all given the negative working-set result.
