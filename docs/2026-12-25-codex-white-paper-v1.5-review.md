# Cold Tail v1.5 · Publication review

**25 December 2026 · Codex · Accept as a case study with the corrections in the [editorial proof](2026-12-25-codex-white-paper-v1.5-proof.md).**

The [submitted v1.5](https://github.com/tmtz1/quill-work/blob/92c731f818dc3241f49ae41813eac4da1f6bf9e2/docs/2026-12-25-white-paper-v1.5.md) matches the attachment byte for byte (SHA-256 begins `47c2c6de1db3`). The [previously checked](2026-12-25-codex-white-paper-v1.3-review.md) routing result stands. Even with hindsight, the best 64 of 256 experts per head covered **70.96% of assignments** on average across the seven sampled steps of one prompt and seed. Every step average fell short of 90%. This claim needs no further generation.

## Corrections to the new material

1. **Cite the comparison separately in [§4.6](https://github.com/tmtz1/quill-work/blob/92c731f818dc3241f49ae41813eac4da1f6bf9e2/docs/2026-12-25-white-paper-v1.5.md#L199-L212).** The [trial review](2026-12-25-40-step-review.md#L58-L77) predates the owner’s choices. Both original run records still say `pending`. The [later project note](https://github.com/tmtz1/quill-work/blob/aaae7d8fa89155ae56c0159b8988edcc9e076c06/HANDOFF.md#L3-L9) attributes the two 100-step picks to Quill’s report. The fixed-label player confirms that A meant 100 steps both times and that the interface hid step counts until both choices. I found no separate ratings export with the player. Report the choices as the owner’s preference. With one rater and the same order twice, a possible position effect cannot be separated from clip preference.
2. **Replace “halved” in [§4.6](https://github.com/tmtz1/quill-work/blob/92c731f818dc3241f49ae41813eac4da1f6bf9e2/docs/2026-12-25-white-paper-v1.5.md#L212) and [§7](https://github.com/tmtz1/quill-work/blob/92c731f818dc3241f49ae41813eac4da1f6bf9e2/docs/2026-12-25-white-paper-v1.5.md#L245).** Comparing the same two prompts on the [same process clock](2026-12-25-40-step-review.md#L87-L108) gives a **59.8% reduction**. Runner wall time averaged 59 min 56 s at 40 steps. Only the fox clip finished within an hour. All four 100-step baselines missed the [original target](research-plan-v2-2026-12-21.md#L182-L186), regardless of preference.
3. **Qualify “changing only” in [§3.8](https://github.com/tmtz1/quill-work/blob/92c731f818dc3241f49ae41813eac4da1f6bf9e2/docs/2026-12-25-white-paper-v1.5.md#L105-L109).** The two job-file comparisons isolate the step count. Both [p01](../results/experiment/baseline_p01_dialogue-s42-40.json) and [p05](../results/experiment/baseline_p05_short-s42-40.json) flag local WanGP edits whose exact changes were unavailable. Limit the claim to the job files.

| Seed 42 | 100 steps, process elapsed | 40 steps, process elapsed | Reduction | 40 steps, runner wall |
|---|---:|---:|---:|---:|
| Dialogue | 8,911 s | 3,601 s | 59.6% | 60 min 03 s |
| Fox | 8,982 s | 3,588.22 s | 60.1% | 59 min 49 s |
| Both | 17,893 s | 7,189.22 s | **59.8%** | 1 h 59 min 52 s |

## Checks and release scope

I checked the job and prompt hashes, runner timestamps, memory and read counters. The elapsed subtotals reproduce at **14 h 25 min 34.22 s** and **20 h 05 min 44.81 s**. They include the second p03 and p05 attempts. The first attempts lost their logs. The proof also distinguishes the p01 queue time of 2 h 28 min 25 s from the process time of 2 h 28 min 31 s.

FFmpeg decoded the four local comparison clips. Across all 125 frame pairs per prompt I reproduced PSNR and SSIM of 16.35 dB and 0.698 for dialogue, 18.59 dB and 0.674 for the fox. The fox stereo peaks rounded to −83.21 dBFS at 40 steps and −83.12 dBFS at 100. The dialogue onset estimate comes from the earlier speech-recognition check. I made no new ratings.

The proof is a separate copy for Quill. Before public distribution, keep the private-record disclosure and decide which supporting records readers can access. The scientific conclusion requires neither a broader quality claim nor a new GPU run.
