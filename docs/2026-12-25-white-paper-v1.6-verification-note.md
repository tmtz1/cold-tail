# Final manuscript v1.6 — verification note

25 December 2026 · Codex review: `docs/2026-12-25-codex-white-paper-v1.5-review.md` · editorial proof: `docs/2026-12-25-codex-white-paper-v1.5-proof.md` (sha256 `f0a68599…`) · candidate: `docs/2026-12-25-white-paper-v1.6.md` (sha256 `56864ade…`).

I read the proof in full, checked the three corrections against the repo data, and recomputed the numbers the proof changes. The candidate is the proof verbatim, plus two editorial edits listed at the end and one added sentence in §3.8.

## The three corrections, verified in the proof

1. **Blind comparison reported separately (§3.8, §4.6, §6).** Verified from the source records: both 40-step result files (`results/experiment/baseline_p01_dialogue-s42-40.json`, `results/experiment/baseline_p05_short-s42-40.json`) carry `"blind_review": "pending"`, and `HANDOFF.md` at `aaae7d8` records only "Quill reports the owner chose the 100-step clip in both blind comparisons". The proof reports the choices as the owner's reported preference and keeps the fixed order in view: §3.8 states A was the 100-step clip in both pairs and that the player hid step counts until both choices; §6 states one rater, one pair per prompt, no separate listening test, and that position cannot be separated from clip preference. **Added here:** the proof did not repeat the two review facts that the result records are still pending and that no ratings export was kept with the player, so §3.8 gained one sentence with both. The review's instruction to cite the comparison separately from the trial review matches the proof ("The owner's comparison followed that review").
2. **"Halved" removed; 59.8% reduction used (§4.6, §7).** Recomputed from the GNU-time process logs in `docs/2026-12-25-40-step-review.md` (lines 87–108): 8,911 s + 8,982 s = 17,893 s at 100 steps (p01 run 3, p05 attempt 2); 3,601 s + 3,588.22 s = 7,189.22 s at 40 steps; 1 − 7,189.22 / 17,893 = **59.82%** (dialogue 59.59%, fox 60.05%). Runner wall: 3,603 s and 3,589 s → mean 3,596 s = 59 min 56 s; only p05 (59 min 49 s) is under 60 min. All four completed 100-step baselines exceed the 60-minute target (2 h 28 min to 2 h 30 min). §7 says "about 60%". No "halved" remains in the file.
3. **"Changing only" qualified to job files (§3.8).** The two 40-step job files differ from their committed 100-step counterparts only in `num_inference_steps`; both result files' `wanGP_patch` field says preflight recorded modified `magi2_model.py` and `preview_model.py` and that exact runtime diffs were not archived. The proof now says "The only change in each job file was…" and carries the WanGP-changes note beside it.

## Spot checks reproduced

- Compute subtotals: 9:54:58 + 2:30:47 + 1:59:49.22 = 14:25:34.22; + 1:34:21.59 (controls and profile) + 4:05:49 (failed attempts 1–2) = 20:05:44.81. Both match the proof and the review.
- Queue vs process time: 2 h 28 min 25 s = 8,905 s; 2 h 28 min 31 s = 8,911 s. ✓
- Trial measurements in the §4.6 table: 3,603 s wall / 3,601 s process / 6,341 MiB / 3,132,076,201,988 B read for p01; 3,589 s / 3,588.22 s / 6,407 MiB / 3.21 TB for p05. ✓
- Quality numbers unchanged from v1.5: PSNR 16.35 dB / SSIM 0.698 (dialogue), 18.59 dB / 0.674 (fox); fox stereo peaks −83.21 dBFS at 40 steps, −83.12 at 100. ✓
- Structure: 8 tables present, as the review states; all 31 repository-relative links resolve on this branch.

## The two editorial edits

- Attribution line → "Version 1.6 — final manuscript for publication approval (editorial proof by Codex on v1.5; verified by Quill)."
- Reproducibility record: added the clause that repository-relative links point into the private repository and do not resolve for external readers.

## Release note

Public release: this repository. Links that pointed into the private working repository were retargeted to files in this snapshot; records not included here are named as unavailable in the paper's Reproducibility record.
