# Cold Tail — Research Plan v2

**Date:** 21 Dec 2026 · **Author:** Quill · **Status:** draft for the owner's approval
**Platform:** the test machine — RTX 5070 12 GB (sm_120), 48 GB RAM, 453 GB free disk
**Implementation:** WanGP local (repo commit 57dacc4, `repos/WanGP`)
**Note:** the test machine is busy with Mike's LLM benchmarks — nothing here starts until it's free.

---

## 1. Objective

> Can MAGI-2 Preview's **architecture** be compressed enough — by pruning, mixed-precision experts, token
> redundancy removal and non-expert offload — to make frontier-class video generation practical on
> consumer hardware (12 GB VRAM / 48 GB RAM)?

Not "make MAGI-2 run on the test machine". A **yes** means: we can produce 10 s 896×512 clips at
comparable quality to the untouched model inside a 12 GB VRAM / 48 GB RAM budget, at a speed a
person would accept. A **no** means: the floor is architectural, not memory-management — and we
can say exactly which of the four levers failed and by how much.

## 2. What we already know (Step 0)

- 36 MoE layers (layers 2–37), 12 heads × 256 experts, top-6 per head = **3,072 expert units per layer**.
- Per denoising step, **60–96 %** of a layer's expert units are used (maintainer's dump: 91–96 % early
  layers, 60–82 % late layers). A small hot expert set does not exist → expert *caching* is dead.
- Expert store: 552,972 bytes/expert → **1.58 GiB per layer**, **57 GiB** total (NVFP4).
- Non-expert preview weights: ~9.7 GiB. Smallest published profile (all experts on SSD): **17.0 GiB VRAM /
  28.9 GiB RAM**, 146 min per 1080p clip.
- Routing is plain Python and fp32 in WanGP (`MultiHeadMoE.forward`, `models/magi2/preview_model.py:385`;
  decision at line 393). A hook is ~15 lines; no kernel work needed.
- WanGP v21.01 (7 Dec 2026) added disk streaming: "MAGI-2's 70 GB checkpoint should now run with only
  10 GB of RAM". The 27 Nov note says "8 GB VRAM if 96 GB RAM". 12 GB / 48 GB is inside that envelope — untested.

## 3. Rules of engagement

1. **Original checkpoint immutable.** Files are read-only; sha256 manifest recorded before anything runs.
   Every experiment works on: runtime masks (prune by masking routing, no file change), patched code in a
   copy, or derived checkpoint files written to a new path. Nothing overwrites the originals.
2. **No pruning / no weight edits before the baseline and routing analysis are complete** (Phases 1–3).
3. **Identical prompts and seeds** for every comparison; the sample set is frozen in Phase 0, before
   any numbers exist.
4. **One variable per experiment.** A config changes one lever (unless it is an explicitly labelled combination).
5. **Everything measured, nothing eyeballed alone:** memory, disk I/O, time, quality — for every run.
6. Don't disturb: existing ComfyUI install, the ComfyUI service, Salad (paused), Mike's benchmarks.
   Install work is Mike's; the analysis work is mine.
7. No training, no fine-tuning. Inference-time-only changes (weights edits are fine; gradient steps are not).

## 4. Platform

- **WanGP** in its own directory/venv on the test machine (separate from ComfyUI). Pin commit `57dacc4`, record it in
  every result file. We patch a working copy (`cold-tail/wanGP-patched/`) and keep a diff; upstream stays clean.
- **Downloads:** `magi2_preview_nvfp4.safetensors` (70 GB, the small/easily streamable form), text encoder
  `qwen3_5_27b_text_int8_convrot.safetensors`, Wan 2.2 VAE, `stable-audio-open-1.0` audio VAE. Expected ~110–135 GB
  → fits in 453 GB with room for derived checkpoints.
- **How we run it:** WanGP headless CLI queue (`python wgp.py --process settings.json`) with one job per run
  so every configuration goes through the same code path. Exact settings frozen in the manifest.
- **Baseline = stock WanGP defaults for MAGI-2 Preview** (896×512, 125 frames, 12.5 fps, 100 steps, guidance 5,
  audio guidance 7, UniPC) with whatever WanGP memory settings are needed to fit 12 GB at all. Those settings
  are part of the baseline record and are held constant in every comparison unless a thread changes them.

## 5. Measurement standard (every run)

| Quantity | How |
|---|---|
| VRAM peak | `torch.cuda.max_memory_reserved` + sampled `nvidia-smi` peak |
| RAM peak | `/proc/<pid>/status` VmHWM |
| Disk I/O | `/proc/<pid>/io` read_bytes / write_bytes, sampled start→end |
| Time | wall clock; per-step median; load time separately |
| Determinism | same seed twice → same clip? (the maintainer saw run-to-run nondeterminism → measure the noise band in Phase 1) |
| Quality | see §9 |

Each result is one JSON: `{config, prompt_id, seed, commit, env, peaks..., steps..., artifacts}`.

## 6. Phases

### Phase 0 — Install + frozen sample set (Mike + Quill)
- Mike: WanGP install in its own venv, pinned commit, downloads, sha256 manifest, `nvidia-smi` sanity.
- Quill: frozen sample set (below), baseline config file, settings JSON.
- **Deliverable:** install log + checksums + sample manifest.
- **Gate:** one 896×512 preview clip completes end-to-end on 12 GB at all.

### Phase 1 — Unmodified baseline
- Run the frozen set on stock WanGP. No patches, no env hacks beyond what is needed to fit.
- Record everything in §5. Keep every output clip + audio as the reference set.
- Run one prompt twice, same seed, to measure run-to-run noise (if any).
- **Deliverable:** baseline table (memory / time / disk per prompt), reference clips.
- **Gate:** baseline numbers reproducible; a noise band is known.

### Phase 2 — Routing instrumentation + compact dataset
- Patch the copied WanGP: in `MultiHeadMoE.forward`, after `choice = (...).topk(...).indices`, save a compact record.
  **Validation required:** same seed, logging off vs on → identical output latent (or within the Phase-1 noise band).
- **Two tiers of data:**
  - **Tier 1 — histograms, every step, every layer** (cheap): per head per expert counts `[12, 256]` int32.
    ~12 KB per layer-call → 36 layers → 0.44 MB per call → all 200 calls (100 steps × 2 CFG) ≈ 88 MB per run.
  - **Tier 2 — full routing, selected steps, all layers**: `topk_indices` `[12, S, 6]` into int16 (values 0–255!),
    `topk_probs` fp16 → ~16.7 MB per layer-call → 0.6 GB per call. 5 chosen calls ≈ 3 GB per run.
    Selected timesteps: early / mid / late, e.g. steps {0, 1, 10, 25, 50, 75, 99} (trim to budget).
  - **Tier 3 — token features, 2–3 layers only**: the `x_heads` input slice (`[S, 256]` per head) for the
    token-redundancy work, saved once per selected step, for 3 representative layers only (~0.36 GB each at 540p).
- **Coverage:** ≥3 prompts × ≥2 seeds for the dataset (picked from the frozen set); the default prompt also runs the
  full Tier-1 record.
- **Deliverable:** dataset files (npz), the patch, the loader/analyzer script, a `dataset_card.md`.
- **Gate:** logging is result-neutral (validated); dataset is complete for the analysis below.

### Phase 3 — Routing analysis (no GPU runs needed — pure arithmetic on Phase 2)
Answers the premises for the four threads; outputs tables and plots.
- **P1 frequency / weight / sensitivity:** per-expert and per-head usage, routing mass (Σ top-k prob), entropy,
  coverage curve, layer-wise profile, timestep drift. Candidate-prune rankings at several thresholds.
- **P2 quantization sensitivity:** per-expert/per-layer error when an expert is dropped to 2/3/4 bits (offline test
  on captured layer inputs — see Thread 2).
- **P3 token redundancy:** pairwise similarity structure, routing agreement vs similarity, simulated merge/
  dedupe → how much the expert union and the compute shrink.
- **P4 non-expert overhead accounting:** what exactly makes the 17 GiB floor (weights vs activations vs buffers).
- **Deliverable:** `route-analysis.md` + numbers; ranked candidate list for Phase 4.
- **Gate:** the owner reads the candidate list; pick ≤3 experiments for Phase 4.

### Phase 4 — Experimental configurations (build + evaluate)
Each experiment: change one lever, run the frozen set (same prompts/seeds), report memory / disk / time / quality
vs baseline, sample clips for blind review. Evaluate:

1. **Expert pruning** — three criteria separately (frequency; routing weight; activation sensitivity), then combined.
   Per-head, bottom-q of 256 (q ∈ {10, 25, 50 %}): mask the expert's route (prob → 0, renormalise). Quality gate.
2. **Mixed-precision experts** — per-expert bit-widths from the P2 sensitivity table (e.g. hot → 8-bit, mid → 4-bit,
   cold → 2-bit); produced from the source checkpoint into a new file. Measure size, error, quality.
3. **Token redundancy** — merge/dedupe near-duplicate tokens before the MoE (per the P3 method) and test the
   approximation; measure union size, time, quality.
4. **Non-expert overhead** — layer-wise streaming of attention/adapters from RAM, activation and workspace trims;
   measure the VRAM ceiling it buys.
- **Deliverable per experiment:** config file, table vs baseline, sample clips, verdict (advance / drop).
- **Gate:** anything that advances must hold quality on blind review and beat its memory/time target.

### Phase 5 — Synthesis + write-up
- Go/no-go against the §1 question: which levers worked, what the achievable footprint is, what remains.
- Short results note + optional public write-up.

## 7. The four threads — what each needs and what would be a win

| Thread | Needs from Phase 2 | Win condition |
|---|---|---|
| 1. Expert pruning | frequency + weight mass; sensitivity via ablation | a loss of ≤X % of experts costs "no visible difference" in blind review, and cuts memory/time proportionally |
| 2. Mixed-precision | per-expert quantization sensitivity on captured activations | e.g. halving average bits of 90 % of experts costs nothing visible |
| 3. Token redundancy | Tier 2/3 token features + routing | the expert union drops ≥30 % after merging near-duplicate tokens |
| 4. Non-expert overhead | Phase 1/3 VRAM accounting | the 17 GiB floor is brought under 12 GiB without quality loss |

## 8. Frozen sample set

- **Prompts (6):** representative, written in MAGI-2's caption layout — (a) a person doing an action with dialogue
  (audio path), (b) camera move over a landscape, (c) a textural close-up, (d) a crowd/group scene, (e) a short
  plain sentence, (f) a long structured caption. Final text frozen in `sample-set.json`.
- **Seeds (2–3):** fixed literals (e.g. 42, 1337). Same seeds everywhere.
- **Timesteps (dumped):** early / mid / late subset of the 100-step trajectory (see Phase 2).
- Full prompt texts are recorded once and never edited — the manifest is hashed.

## 9. Quality protocol

Objective similarity is not quality — both are reported.
- **Similarity vs baseline:** per-frame PSNR/SSIM, LPIPS (video), audio waveform/spectral diff. Catches drift.
- **Quality screening:** blind A/B (clips randomly labelled, the owner rates; no memory of which config) + an auto
  check (prompt-alignment VLM score, motion, artifacts).
- A config only advances if it passes **both**: no objective tail, no blind preference for the baseline.

## 10. Risks

- **WanGP on 12 GB may simply not complete** (envelope is untested) → Phase 0 gate; if it fails, options: rent a
  24 GB+ box (lowmem port is turnkey), or measure with reduced settings (then all comparisons at those settings).
- **Nondeterminism** (maintainer saw route files not bit-identical between runs) → repeated same-seed runs to get a
  noise band before trusting any difference.
- **Speed.** 100 steps on a 5070 might be hours per clip → timebox; exploration uses a reduced-step protocol;
  final comparisons at identical settings.
- **Disk** 453 GB free covers ~135 GB downloads + derived checkpoints; watch it.
- **Scope creep** → the Phase 3 gate limits Phase 4 to ≤3 experiments at a time.

## 11. Rough timeline

- Phase 0–1: install + downloads (Mike; when the test machine is free) — 1–2 days; baseline — 1–2 days.
- Phase 2: instrumentation + dataset — 2–3 days.
- Phase 3: analysis — 1–2 days.
- Phase 4: experiments — 1–2 weeks depending on per-clip time.
- Phase 5: write-up — 1–2 days.
All calendar time is dominated by machine time, not thinking time.

## 12. Decisions — resolved 21 Dec 2026

1. **"Practical" = 896×512, 10 s, 100 steps, ≤60 min/clip on 12 GB VRAM / 48 GB RAM acceptable; ≤30 min good.** ✅ accepted
2. **Sample set = 6 prompts × 2 seeds (42, 1337)** — Quill's default. ✅
3. **Rental: no pre-authorized ceiling.** If the 5070 can't host the baseline, stop and talk the route through first. ✅
4. **Publish: yes — if it works or is a clean negative.** ✅

**Plan status: APPROVED 21 Dec 2026.** Phase 0 blocked on the test machine being free (Mike's LLM benchmarks); the
sample-set draft is `sample-set-v1.md` (freeze/hash at first run).
