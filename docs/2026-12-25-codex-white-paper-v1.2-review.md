# Cold Tail v1.2 · Independent review

**25 December 2026 · Codex · Recommendation for Quill — revise before publication**

The negative result holds for this clip. Even with hindsight, the best 64 of 256 experts per head covered **70.96% of assignments** across the seven sampled steps. The highest step average was **79.27%**. Changing the weights of those seven steps cannot get their mean to 90%. The other 93 steps and other prompts remain open.

The most useful finding is that the model ran on a 12 GB card even though its routing missed the proposed concentration target. Put those results together in the abstract. Keep the distinction between referenced bytes and SSD reads, and move the pruning screen to the body.

## 1. Put the original measurement first

**Subtitle, abstract, §§2.4, 3.5, 4.2, 5.1 and 7** · manuscript lines 3, 19–21, 68–76, 116–123, 145–167, 230 and 265

The [original scope, §4](https://github.com/tmtz1/quill-work/blob/029d8fbb0c30456a23ff650c881be8d38e51a859/docs/scope-2026-12-20.md#L53-L74) defines coverage by **assignment count per step**. Each top-six pick counts once. The [analysis](../scripts/analyze_routes.py#L109-L126) ranks by **summed routing weight per call**. The two classifier-free guidance (CFG) calls can therefore choose different sets within a step. The [later plan in the same initial commit](https://github.com/tmtz1/quill-work/blob/029d8fbb0c30456a23ff650c881be8d38e51a859/docs/research-plan-v2-2026-12-21.md#L89-L114) mentions both counts and mass. I found no pre-run specification tying the 90% threshold to the exact average in v1.2.

I recomputed both measures from the run-4 histograms. Each column ranks experts by its own metric. Each row selects 64 experts per layer and head, then averages the fractions over the 432 layer–head pairs and the indicated calls or steps.

| When the best 64 are selected | Share of assignments | Share of routing mass |
|---|---:|---:|
| Separately for each of 14 calls | 72.12% | **73.77%** |
| Once per step, after summing the two CFG histograms | **70.96%** | 72.60% |
| Once for all 14 calls pooled | 59.52% | 60.67% |

The paper’s **73.8%** is correct for its stated calculation. A fixed set chosen with full knowledge of this same sample captures only **60.67%** of pooled weight. That directly tests the static proposal’s coverage. All three rows are best-case selections in hindsight. None measures cache hits. In §5.1, replace “cannot be built” with “falls short of the specified coverage target on this sample.”

| Sampled step | 0 | 1 | 2 | 8 | 33 | 66 | 99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Top-64 assignment coverage (%) | 79.27 | 78.00 | 74.89 | 68.84 | 62.21 | 58.24 | 75.29 |

Allowing the 768 best of 3,072 units per layer to come from any head raises the mean to just **71.16%**. Some individual heads do concentrate. **171 of 3,024** step–layer–head observations reached 90%. Limit the negative claim to the average and the stated budgets.

**Suggested replacement for the abstract’s main result**

> The 100-step baseline produced a 10-second clip in 2 h 28 min on a 12 GB GPU. In a repeat with routing instrumentation we sampled both guidance branches at seven steps for one prompt and seed. Choosing the best 64 of 256 experts per layer and head anew at each step captured an average of 70.96% of assignments, 19.04 percentage points below our 90% target. Selecting experts separately for each call by routing weight captured 73.77% of that weight. A fixed selection across the sample captured 60.67%. We did not measure cache misses or evaluate the SSD-fetch criterion.

Use **“pre-specified threshold”** in the subtitle. The [gate](https://github.com/tmtz1/quill-work/blob/029d8fbb0c30456a23ff650c881be8d38e51a859/docs/scope-2026-12-20.md#L88-L93) predates run 1. Its no-go wording also refers to policy savings, which remain untested. The [initial prompt file](https://github.com/tmtz1/quill-work/blob/029d8fbb0c30456a23ff650c881be8d38e51a859/configs/sample-set-v1.json) already had the SHA-256 recorded in the [22 December lock](../manifests/sample-set-v1.lock.json). The lock came after runs 1 and 2. Phase 2 planned at least three prompts × two seeds and all-step counts for the default prompt. Four prompts completed baseline runs, but only the instrumented repeat of p01 supplied routing data.

## 2. Correct the profiler table

**Abstract, §§1.2, 4.4, 5.2 and 7** · lines 21, 39, 178–207, 240 and 265

Use the profiler’s `Self CUDA time total` footer and the individual device rows. These are the three sampled steps in the **20-step** profile.

| Step | Self CUDA total | Attention | Share | Pinned host → device | Device → device |
|---|---:|---:|---:|---:|---:|
| [0](../analysis/dec24_profile/prof/step000.table.txt) | 88.337 s | 51.201 s | 57.96% | 3.652 s | 0.531 s |
| [9](../analysis/dec24_profile/prof/step009.table.txt) | 88.278 s | 51.307 s | 58.12% | 3.475 s | 0.531 s |
| [19](../analysis/dec24_profile/prof/step019.table.txt) | **88.238 s** | **51.237 s** | **58.07%** | **3.498 s** | **0.531 s** |

Summing every displayed non-`aten::` row at step 19 reproduces 88.808 s. That sum includes 0.569 s attributed to `Command Buffer Full` plus two smaller profiler events. Adding the two copy directions reproduces the reported 4.0 s. Keep them separate. Recompute the percentages or use the compact table above.

The interpretation survives. The [timeline](../analysis/dec24_profile/timeline.csv) gives **96.56%** mean GPU utilization across 1,411 unprofiled denoising samples. If attention remains serial and representative, 51.237 × 100 seconds gives **85.4 minutes**. Keep this conditional wherever it appears. The [Windows counters](../analysis/dec24_profile/windisk.csv) cover the whole host and run. Concurrent reads and GPU activity support overlap, but cannot quantify how much of the 1.69 TB was hidden. The 100-step baseline and the 20-step profile need separate labels throughout.

## 3. Connect the pruning result to the masks actually tested

**§§3.7, 4.2, 4.5 and 5.2** · lines 131, 167, 211–222 and 244

The thin-tail paragraph reselects low-weight experts for every call. The [mask generator](../scripts/make_prune_masks.py#L19-L39) chooses one set from all 14 calls pooled. Here is how much of the **original p01 routing mass** fell on the excluded experts before rerouting.

| Exclusion | Reselect each call, range | Fixed mask, range over calls | Fixed mask, pooled mean |
|---|---:|---:|---:|
| Bottom 25% | 0.33–2.63% | 2.01–6.17% | **3.77%** |
| Bottom 50% | 3.62–13.88% | 9.03–24.45% | **15.91%** |

The fixed-mask means agree with the [screen protocol](phase4-pruning-experiment.md#L15-L31). They describe the calibration clip. The experiment applied those masks to p03 and p05, where the excluded mass was unmeasured. The [hook](../instrumentation/wangp-57dacc4-route-hook-and-prune.diff#L81-L95) still picks six experts, replacing excluded choices. Avoid converting these fractions into predicted quality or speed changes. For §4.2 the per-call bottom-half range rounds to **3.6–13.9%** across both branches.

The [fox prompt](../configs/sample-set-v1.json) explicitly asks for a trot. A standing fox preserves the subject and may miss the action. Three stills give weak evidence about motion between frames. Describe the observed poses and visible artifacts, or check the complete paired clips before making the motion claim. Label the screen as exploratory and keep the single-observer caveat.

## 4. Separate the next experiments

**§§5.2, 6 and 7** · lines 240–244, 250–255 and 267

Replace the final sentence. The saved counts support an idealized cache analysis for the sampled calls. A continuous replay needs the 93 missing steps or explicit assumptions about cache state across gaps. Actual fetch estimates also need transfer granularity, capacity and eviction rules. The [pinned runner](https://github.com/deepbeepmeep/WanGP/blob/57dacc42903f0e7e7bff46c771edf6f232d5a801/models/magi2/preview_model.py#L368-L383) streams banks and uses a dense pass. Sparse choices alone do not describe its transfers. Testing token similarity in attention needs activations or a new in-run probe, as the [analysis note](route-analysis.md#L105-L114) already recognizes.

**Optional reviewer calculation.** For [sequential CFG passes](2026-12-22-route-hook-and-run4.md#L20-L24), assume the [scope’s 12 + 36 GiB budget](scope-2026-12-20.md#L63-L74) is entirely available to experts, including all caches and prefetched bytes. Assume exact evaluation needs each selected expert’s full 552,972-byte payload, with no further compression or reuse of prior outputs. At each pass boundary at most 48 GiB can already be present. Sum `max(0, distinct bytes in pass − 48 GiB)` over the two passes of each step.

This gives a lower bound of **7.38–16.93 GB per sampled step**, mean **12.25 GB**, for bytes entering that memory pool. Five of seven exceed 10 GB. This applies only to that model of memory and execution. Extra caching outside the budget or interleaved branches change the bound. Retain “SSD fetch unevaluated” for the measured system.

## 5. Short corrections for the next draft

| Location | Edit |
|---|---|
| §§2.1–2.3, 4.3 | Move the [earlier lowmem routing measurements](https://github.com/Colnb83/MAGI-2-preview-lowmem/blob/main/docs/HANDOVER.md) into related work. The [pre-run plan](research-plan-v2-2026-12-21.md#L21-L32) already discusses them. Date the 50/50 prior to initial scoping. For disk streaming cite [WanGP v21.01](https://github.com/deepbeepmeep/WanGP#7th-of-december-2026-wangp-v2101---the-alpha-and-the-omega) alongside the v20.30 RAM example. [OLED-MoE](https://arxiv.org/abs/2609.33385) is a useful comparison for reuse across denoising iterations in language models. |
| §§2.1, 3.1–3.3, 6 | [Run 3](2026-12-22-baseline-runs.md#L66-L84) used Ubuntu WSL with the ComfyUI WSL distribution stopped. The lease followed run 2. The OOM report [leaves the source of the extra memory unresolved](2026-12-22-baseline-runs.md#L38-L43). Remove the planning estimate of 453 GB free or date it. The [run-4 note](2026-12-22-route-hook-and-run4.md#L31-L40) reports 48 GB free at staging. |
| §§3.3–3.5, 4.2, 5.1 | Report identical decoded outputs for the tested pairs. The [run-4 note](2026-12-22-route-hook-and-run4.md#L47-L55) documents the frame comparison. Cite the separate audio check if retained. Define a unit by **layer, head and expert**. The seven unions imply **52.98–56.03 GiB**. Run 3’s sampled VRAM peak of 6,301 MiB is **6.15 GiB**. |
| §4.2 | Under equal weights and uniform sampling, a **fixed** set of 64 captures 25% in expectation. Choosing the best 64 after observing random counts gives a higher expectation. Label 25% as the fixed-set reference or simulate the same selection rule. |
| §§4.3, 5.1 | The [drift calculation](../scripts/analyze_routes.py#L136-L164) compares conditional calls. Top-16 mean Jaccard is **0.01537** at steps 0 and 99. Mean membership retained is **2.91%**, using intersection divided by 16. Say “occupancy” for the fraction touched. Label layer numbers as MoE indices 0–35. |
| Appendix A | Use [the actual p01 100-step job](../configs/baseline-p01_dialogue-s42.json) (SHA-256 starts `0e818b8a`). The cited job path is absent and [baseline-settings.json](../configs/baseline-settings.json) contains the fox prompt. Link the [applied hook diff](../instrumentation/wangp-57dacc4-route-hook.diff) and the profiler files above. Check the dump units. The stated 8-bit indices and 32-bit weights alone occupy 10,514,266,560 bytes (10.51 GB) before file overhead. |

## Verification record

Reviewed the attached `2026-12-25-white-paper-v1.2.md` (SHA-256 `a77203cab323386714b0f852956cc3b9c7dc87f3bc63635af1e67d3189f0cb0a`) against [quill/working at 18639db](https://github.com/tmtz1/quill-work/tree/18639dbcee25503eb6dad113093122824c614450). I read the compact run-4 histograms from the test machine and checked 2,102,853,312 assignments, the per-head totals, all 14 occupancy counts, both [saved coverage curves](../analysis/run4_route_analysis.json#L1148-L1308), median mass k90 of 114, step unions and the profile tables. I did not regenerate the histograms from the 504 tensor files, re-rate the clips, run inference or simulate a cache.

Run the [offline check](../analysis/check_white_paper_v1_2.py) with Python and NumPy from the repository root. The input stays outside Git. Its SHA-256 is `971c65e6077d85dea98877f6919e84a1ccbd6e5896b45e1c7efa079f98b0ef5f`.

```sh
python3 analysis/check_white_paper_v1_2.py /path/to/route_stats.npz
```
