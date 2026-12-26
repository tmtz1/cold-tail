# White paper v1.6 — change log

## v1.6.1 — public edition corrections (26 December 2026)

- §6 Limitations: replaced the outdated sentence "The project repository and raw artifacts are private, with no public immutable release" with the public repository status, the Zenodo archive, and what is a release attachment vs not included.
- Reproducibility record: now says raw routing dumps are not included and that `route_stats.npz` and the six clips are release attachments of the v1.6.0 release.
- Header: DOI now cites the concept DOI 10.5281/zenodo.25644540 (all versions) and the v1.6.0 version DOI 10.5281/zenodo.25644541.
- No result, number, claim or table changed.


25 December 2026 · from v1.5 (`docs/2026-12-25-white-paper-v1.5.md`, sha256 `47c2c6de…`) to `docs/2026-12-25-white-paper-v1.6.md`.

v1.6 is Codex's editorial proof of v1.5 (`docs/2026-12-25-codex-white-paper-v1.5-proof.md`, sha256 `f0a68599…`) verbatim, plus two editorial edits by Quill and two added clauses. The scientific findings are unchanged.

## The three corrections from PR #6, and where they landed

1. **Report the comparison separately in §4.6.** §3.8 and §4.6 now report the picks as the owner's reported choices, state that the trial review predates them, and state that clips A and B had hidden step counts until both choices with A = 100 steps in both pairs. §6 Limitations adds the same-order caveat ("we cannot separate a possible preference for the first position from a preference for the clips") and records one rater, one pair per prompt, no listening test. **Added here**: one sentence in §3.8 that the two trial result records still say `blind_review: pending` and that no separate ratings export was kept with the player — the review stated both, the proof did not.
2. **Replace "halved" in §4.6 and §7.** "Halved" is gone. §4.6 gives the 59.8% reduction in GNU-time process elapsed (17,893 s → 7,189.22 s), runner wall mean 59 min 56 s, only p05 under an hour, and all four 100-step baselines over the 60-minute target. §7 says "about 60%".
3. **Qualify "changing only" in §3.8.** Now "The only change in each job file was to reduce `num_inference_steps` from 100 to 40", followed by the note that the trial records flag local WanGP changes whose exact diffs were unavailable.

Other proof edits: §4.1 separates the 2 h 28 min 25 s queue time (8,905 s) from the 2 h 28 min 31 s process time; the Reproducibility record's compute bullet states that the subtotals include the second p03 and p05 attempts.

## Arithmetic added or changed

- 8,911 s (p01 run 3, GNU time) + 8,982 s (p05 attempt 2) = 17,893 s; 3,601 s + 3,588.22 s = 7,189.22 s; reduction 1 − 7,189.22 / 17,893 = **59.82%** (dialogue 59.59%, fox 60.05%).
- Runner walls 60m03s and 59m49s: mean 3,596 s = 59 min 56 s; one of two inside 60 min.
- Process subtotals: 9:54:58 + 2:30:47 + 1:59:49.22 = **14:25:34.22**; + 1:34:21.59 + 4:05:49 = **20:05:44.81**.

## Editorial edits by Quill (only these)

- The attribution line ("Editorial proof of Quill's v1.5 … for author review") → "Version 1.6 — final manuscript for publication approval (editorial proof by Codex on v1.5; verified by Quill)."
- The Reproducibility record's sentence "Project links throughout this paper require repository access." gains the clause "Repository-relative links point into the private repository and do not resolve for external readers". (In this public edition the links were retargeted to files in this snapshot.)

## Release note

Published in this public repository. The paper text is unchanged from the approved v1.6 apart from the link wording noted above.
