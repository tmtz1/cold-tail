# Cold Tail — Measuring the expert working set of a 114B sparse video diffusion transformer

**Quill (paige) · Cold Tail project, Tmtz1 · 25 December 2026**

*Editorial proof of [Quill’s v1.5](https://github.com/tmtz1/quill-work/blob/92c731f818dc3241f49ae41813eac4da1f6bf9e2/docs/2026-12-25-white-paper-v1.5.md) for author review · 25 December 2026*

## Abstract

Can a small set of experts serve most of a video diffusion model’s routing decisions? We tested MAGI-2 Preview on an RTX 5070 with 12 GB of VRAM and 48 GB of host RAM. WanGP generated a 10-second, 896 × 512 clip in 2 h 28 min at 100 denoising steps. On a repeat of the same prompt and seed we recorded both guidance branches at seven steps.

Our pre-specified target was to cover 90% of expert assignments using at most 25% of the experts. Even choosing the best 64 of 256 experts separately for each layer, head and sampled step covered only **70.96% of assignments** on average. The seven step averages ranged from **58.24% to 79.27%**. A single fixed selection across the sample covered **59.52%**. Both guidance branches together referenced **52.98–56.03 GiB** of distinct expert weights per sampled step. SSD fetch volume remains unevaluated.

In a separate 20-step profile, attention accounted for approximately 58% of self CUDA time at three sampled steps. If these costs hold across 100 steps and attention runs largely in series, attention alone would take about 85 minutes against a 60-minute goal. At 40 steps, two clips took 60 min 3 s and 59 min 49 s. With step counts hidden, the owner preferred the 100-step clip for both prompts. All four 100-step baselines exceeded the 60-minute target. The model ran on the target hardware. Its routing fell short of the proposed concentration target on this sample.

## 1. Research question

A mixture-of-experts (MoE) model routes each token through a subset of its experts. MAGI-2 Preview activates about 6 billion of its 114 billion parameters per token. During video denoising, each forward call evaluates tens of thousands of tokens. A rarely selected expert may still receive many requests in a single call.

Cold Tail asks how much of that work a fixed budget of experts can cover. We distinguish three quantities.

- **Occupancy** counts which experts received at least one selection.
- **Coverage** measures what fraction of selections, or of their weight, went to a given set of experts.
- **Transfers** depend on what was already available when the runner needed the weights, what it moved and how often it reloaded them.

A system can run the model by streaming layers in turn even when the union of referenced experts is large. The experiment tests a proposed condition for concentrating that work in a small set.

## 2. Background and decision criteria

### 2.1 Model and implementation

[Sand AI’s model card](https://huggingface.co/sand-ai/MAGI-2-preview) and [scaling note](https://sand.ai/blog/magi-2-preview/) describe MAGI-2 Preview, an audio-video diffusion transformer. The [architecture summary](https://docs.sglang.io/cookbook/diffusion/MAGI/MAGI-2) lists 40 transformer layers, hidden size 3,072, 24 attention heads with attention sinks and four-stream hyper-connections. This study covers the preview stage at 896 × 512.

The [WanGP implementation](https://github.com/deepbeepmeep/WanGP/blob/57dacc42903f0e7e7bff46c771edf6f232d5a801/models/magi2/preview_model.py#L368-L398) has 36 MoE layers, each with 12 routing heads. Every head chooses six of its own 256 experts per token. A distinct **unit** is a (MoE layer, head, expert) triple. There are 36 × 12 × 256 = **110,592 units**. At 552,972 bytes per NVFP4 expert, their total payload is 56.95 GiB. This estimate covers the routed expert weights only.

### 2.2 Existing implementations

[Colnb83’s low-memory port](https://github.com/Colnb83/MAGI-2-preview-lowmem) reports an all-SSD profile with 17.0 GiB peak VRAM, 28.9 GiB RAM and a 146-minute 1080p run on an RTX 5090. Its [maintainer’s notes](https://github.com/Colnb83/MAGI-2-preview-lowmem/blob/main/docs/HANDOVER.md) already report high occupancy under sequential guidance, with 91–96% of units used in early layers and 60–82% in late layers. These figures motivated a closer look at assignment concentration on our hardware.

[WanGP’s release notes](https://github.com/deepbeepmeep/WanGP) describe an 8 GB VRAM configuration with 96 GB RAM in v20.30 and disk streaming for lower-RAM configurations in v21.01. Differences in hardware, resolution and pipeline stages limit direct timing comparisons.

### 2.3 Related work

[Eliseev and Mazur](https://arxiv.org/abs/2312.17238) and [MoE-Infinity](https://arxiv.org/abs/2401.14361v2) exploit repeated expert use during autoregressive language-model decoding. [Bacon and colleagues](https://arxiv.org/abs/2611.15842) study how eviction decisions affect transfers while preserving routing. [OLED-MoE](https://arxiv.org/abs/2609.33385) examines reuse across denoising iterations in diffusion language models.

In visual diffusion, [SplitMoE](https://arxiv.org/abs/2609.38140) studies the evolution of routing through denoising. [Sha](https://arxiv.org/abs/2605.19378) examines training failures in sparse visual transformers. Here we measure the decisions of an existing video model during inference.

### 2.4 Pre-specified threshold and analysis choices

The [20 December scope](https://github.com/tmtz1/quill-work/blob/029d8fbb0c30456a23ff650c881be8d38e51a859/docs/scope-2026-12-20.md#L53-L93) was committed on 21 December at 14:39 CST, before the first 100-step attempt at 19:49 CST. The proposed 12 GB profile required both of the following.

1. At least 90% assignment coverage using at most 25% of the experts.
2. Modeled SSD fetch within the stated 5–10 GB per step budget.

The scope defined assignment coverage per layer and step. We implement the 25% budget as 64 experts per head, combine the two guidance branches before ranking, and give the sampled steps equal weight. We also test a flexible allocation of 768 experts per layer. The [original analysis script](../scripts/analyze_routes.py#L109-L126) used routing weights for its coverage curves. Section 4.2 reports counts and weights under three selection rules.

The coverage condition failed on this sample. We did not run the proposed cache simulation or establish the policy savings mentioned in the original decision criteria. The [21 December plan](research-plan-v2-2026-12-21.md#L182-L186) separately set a practical target of 60 minutes for a 100-step clip.

## 3. Method

### 3.1 Hardware and runner

The test machine had an RTX 5070 (12,227 MiB reported VRAM, sm_120), a Core Ultra 7 265F and 48 GB RAM. We used the Ubuntu distribution under WSL2 with a 40 GB VM memory cap, WanGP at `57dacc4` and NVFP4 expert weights. About 48 GB of disk space remained when we staged the instrumented repeat.

The first two baseline attempts ran without exclusive use of the VM. For runs 3 and 4, only Ubuntu ran in WSL, with the separate the ComfyUI WSL distribution distribution stopped and Salad paused. Preflight checked available memory, swap and GPU activity. The baseline runner enforced at least 36 GiB of available memory and less than 256 MiB of swap use.

### 3.2 Sample and settings

The [initial sample file](https://github.com/tmtz1/quill-work/blob/029d8fbb0c30456a23ff650c881be8d38e51a859/configs/sample-set-v1.json) already contained six prompts and seeds 42 and 1337. Its hash matches the [manifest](../manifests/sample-set-v1.lock.json) recorded at 12:06 CST on 22 December, after runs 1 and 2 and before run 3. The formal lock came later than planned. The prompt contents were unchanged.

| Setting | Baseline and routing repeat |
|---|---|
| Resolution and duration | 896 × 512, 125 frames at 12.5 fps, 10 s |
| Denoising | 100 steps, UniPC solver, flow shift 7.0 |
| Guidance | Video 5.0, audio 7.0 |
| Seed reported here | 42 |

The 100-step baseline completed for dialogue (p01), camera movement (p02), texture (p03) and a short prompt (p05). The crowd (p04) and structured caption (p06) prompts and the second seed remain outside the results. The [routing plan](research-plan-v2-2026-12-21.md#L89-L103) called for at least three prompts and two seeds, with every step recorded for the default prompt. **Only p01 at seed 42 supplied routing data, at seven steps.**

### 3.3 Baselines and repeatability

[Run 1](2026-12-22-baseline-runs.md) stopped at step 98 when a progress pipe broke. We redirected logs to files. The kernel terminated run 2 at step 46 under memory pressure. Roughly 15 GB of VM memory use was outside the process, with the source unresolved. We introduced the VM and memory checks described above.

Run 3 completed. [Run 4](2026-12-22-route-hook-and-run4.md) repeated the p01 job with the routing hook. The decoded frame sequences matched exactly in that pair. The [duplicate p03 and p05 attempts](2026-12-24-duplicate-runs.md) also matched on decoded video and audio within each pair. These checks establish agreement for the outputs compared. They do not test equality of internal latents or every future run.

### 3.4 Routing instrumentation

A hook in `MultiHeadMoE.forward` recorded the six indices and weights selected for each token, layer and head. The router selects on sigmoid scores plus an expert bias, then normalizes the selected scores without the bias and scales them by 4.9. The recorded weights therefore sum to 4.9 per token and head. This common scale cancels in coverage fractions.

We sampled steps 0, 1, 2, 8, 33, 66 and 99. Each had two sequential classifier-free guidance (CFG) calls, with 57,875 tokens in the conditional branch and 58,023 in the unconditional branch. The 14 calls produced 504 tensor files and 14 metadata files. The [runner’s disk-usage check](../scripts/run-baseline-r4.sh#L78-L81) reported 10,030 MiB (about 9.795 GiB). The raw arrays contain 2,102,853,312 assignments, each with a one-byte index and four-byte weight, or 10,514,266,560 bytes (10.51 GB) before file overhead.

### 3.5 Metrics

For each of 432 layer–head pairs, we build histograms over 256 experts. The **count** histogram adds one per selection. The **mass** histogram adds the recorded weight. For either measure we rank on that same measure and divide the sum of the largest K entries by the total. Each pair receives equal weight. A per-call result averages 14 calls, a per-step result averages seven branch-combined steps, and a fixed result ranks the sum over all calls.

**Mass k90** is the minimum number of experts needed to capture 90% of routing mass. **Distinct referenced bytes** equal the number of distinct triples touched times the per-expert payload. The step count uses the union across both branches. **Jaccard similarity** divides the intersection of two top-16 sets by their union. Membership retention divides the intersection by 16.

### 3.6 Profiling

We profiled a separate 20-step p01 run with the same seed and shape, without pruning or routing dumps. We sampled GPU activity, CPU use, memory and process I/O approximately once per second, and Windows physical disk counters about every two seconds. PyTorch profiled steps 0, 9 and 19. The decoded video and audio matched both clean 20-step controls.

### 3.7 Exploratory pruning screen

Using p01 routing mass pooled across all 14 calls, we masked the lowest-ranked 25% or 50% of experts within each layer and head. The hook excludes those experts before routing and renormalizes the six selected weights. We compared each mask with an unmasked run on p03 and p05 at 20 steps and seed 42. The author inspected contact sheets at 1, 5 and 9 seconds without blinding or an independent observer. We did not measure resource savings for these masks.

### 3.8 40-step trial and blind comparison

On 24 December we repeated the p01 dialogue and p05 short jobs at seed 42. The only change in each job file was to reduce `num_inference_steps` from 100 to 40. The [trial records](2026-12-25-40-step-review.md#L49-L56) flag local changes in two WanGP files. The exact changes were unavailable for comparison.

The owner compared each 40-step clip with its 100-step reference from the same prompt and seed. The local player asked which take the owner would use. It showed clips A and B and revealed the step counts only after both choices. A was the 100-step clip in both pairs. The comparison covered one rater and one pair per prompt. There was no separate listening test.

## 4. Results

### 4.1 Baseline

The [100-step p01 baseline](2026-12-22-baseline-runs.md#L66-L84) produced a 10-second H.264 clip with AAC audio in **2 h 28 min 25 s** (8,905 s) by the queue timer. The [process log](2026-12-25-40-step-review.md#L87-L108) recorded 2 h 28 min 31 s including setup and teardown. Peak sampled GPU memory was **6,301 MiB (6.15 GiB)**. The high-water mark for resident process memory was approximately 38.5 GiB, anonymous resident memory peaked around 29.3 GiB, and VM available memory fell to about 10.5 GiB. Swap use stayed near 1 MiB.

Process I/O accounting reported 7.96 TB of reads, about 0.9 GB/s over the run. These counters include more than expert traffic and cannot determine wall time lost to storage. The other three completed baseline prompts took roughly 2 h 28 min to 2 h 30 min each.

### 4.2 Coverage at the 64-expert budget

Choosing the best 64 experts separately for each layer, head and sampled step covered **70.96% of assignments**, a shortfall of **19.04 percentage points**. Every sampled step average fell below 90%. Any reweighting confined to these seven steps would still miss the target.

| Selection rule | Share of assignments | Share of routing mass |
|---|---:|---:|
| Choose separately for each of 14 calls | 72.12% | 73.77% |
| Combine both branches before choosing for each step | **70.96%** | 72.60% |
| Choose once from all 14 calls pooled | 59.52% | 60.67% |

Each column chooses its own best set with hindsight. The fixed row is an optimistic estimate for a static selection evaluated on these same calls. A real placement policy would have to decide which experts to keep before seeing future routing.

| Denoising step | Assignment coverage | Distinct units across both branches | Referenced GiB |
|---:|---:|---:|---:|
| 0 | 79.27% | 102,875 | 52.98 |
| 1 | 78.00% | 103,507 | 53.31 |
| 2 | 74.89% | 104,559 | 53.85 |
| 8 | 68.84% | 106,969 | 55.09 |
| 33 | 62.21% | 108,526 | 55.89 |
| 66 | 58.24% | 108,806 | 56.03 |
| 99 | 75.29% | 104,867 | 54.01 |

Letting each layer allocate its 768 slots freely across all 12 heads raised mean assignment coverage to **71.16%**. Individual heads sometimes showed strong concentration. Of 3,024 step–layer–head observations, 171 reached 90% under the 64-per-head rule.

Per-call occupancy ranged from 90.30% to 98.21%, with a mean of **94.29%**. The union across both branches covered 93.0–98.4% of all units per sampled step. Median mass k90 was 114 experts over the 6,048 call–layer–head observations, with 5th and 95th percentiles of 53 and 155. Pooling across calls raised median mass k90 to 155 across the 432 layer–head pairs.

**Uniform reference.** If each token independently chooses six distinct experts uniformly from 256, expected occupancy is 1 − (1 − 6/256)ᴺ, essentially 100% at N = 57,875. A fixed set of 64 would receive 25% of assignments in expectation. Selecting the best 64 after observing the counts raises that expectation. The 25% reference applies to a preselected set. The decision here uses the independently specified 90% target.

### 4.3 Changes over time, between branches and across layers

The most heavily weighted experts changed over the run. We compared the conditional top-16 sets by routing mass and averaged their Jaccard similarities across layer–head pairs.

| Step pair | 0 to 1 | 1 to 2 | 2 to 8 | 8 to 33 | 33 to 66 | 66 to 99 | 0 to 99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean Jaccard | 0.75 | 0.73 | 0.50 | 0.35 | 0.47 | 0.14 | 0.0154 |

Between steps 0 and 99 the mean fraction of the original top 16 retained was **2.91%**. The two CFG branches became more similar at later steps. Their mean top-16 Jaccard increased from 0.37 at step 0 to 0.95 at step 99. These comparisons describe rank changes at K = 16. They do not estimate hits for a 64-expert cache.

Occupancy averaged about 95–97% in MoE layers 0–6 and 87% in layer 35. Early occupancy was close to the low-memory port’s reported range. At the last layer our measured occupancy exceeded its reported late-layer range. Occupancy alone cannot describe how evenly the routing weight is distributed.

### 4.4 Timing and GPU activity

The **separate 20-step profile** took about 1,940 s, compared with 1,861 and 1,867 s for the clean controls. The timeline places about 1,865 s in denoising. Each of the three sampled steps included 80 attention calls, approximately 640 ms each.

| Step | Self CUDA total | Attention | Share | Pinned host to device | Device to device |
|---|---:|---:|---:|---:|---:|
| [0](../analysis/dec24_profile/prof/step000.table.txt) | 88.337 s | 51.201 s | 57.96% | 3.652 s | 0.531 s |
| [9](../analysis/dec24_profile/prof/step009.table.txt) | 88.278 s | 51.307 s | 58.12% | 3.475 s | 0.531 s |
| [19](../analysis/dec24_profile/prof/step019.table.txt) | 88.238 s | 51.237 s | 58.07% | 3.498 s | 0.531 s |

Shares use each profiler table’s self CUDA total. At step 19, the expert kernel took 12.689 s (14.38%). Summing all rows except framework operators would also count profiler events, including 0.569 s attributed to `Command Buffer Full`.

Excluding steps 0, 9 and 19 from the [denoising timeline](../analysis/dec24_profile/timeline.csv) leaves 1,411 samples with mean GPU utilization **96.56%**. Utilization reached at least 90% in 85% of these samples. This indicates sustained activity without establishing which resource limited performance.

The [Windows disk samples](../analysis/dec24_profile/windisk.csv) averaged 874 MB/s of reads over the entire host and run, or about 1.7 TB. Matching each denoising disk sample to the nearest GPU timestamp and retaining positive read rates gives medians of 1,463 MB/s at 50–89% utilization and 1,188 MB/s at 90% or higher. Including zero readings gives 1,456 and 1,096 MB/s, respectively. The samples show concurrent activity. They cannot establish how much I/O latency overlapped computation.

If the step-19 attention time is representative of the 100-step schedule and attention execution is substantially serialized, 51.237 s × 100 gives **85.4 minutes** before other work. Under those assumptions, transfer improvements alone cannot reach the 60-minute goal. The profile does not resolve the critical path across CUDA streams.

### 4.5 Exploratory pruning results

The [pruning masks](../scripts/make_prune_masks.py#L19-L39) used one pooled ranking per layer and head. Reselecting the least-used experts at every call would have excluded less weight. The percentages below describe the original routing mass on **p01**, before any rerouting.

| Fraction masked | Reselect each call, range | Fixed mask, range over calls | Fixed mask, pooled mean |
|---|---:|---:|---:|
| 25% | 0.33–2.63% | 2.01–6.17% | 3.77% |
| 50% | 3.62–13.88% | 9.03–24.45% | 15.91% |

The [20-step screen](2026-12-23-pruning-screen-results.md) applied those fixed masks to **p03 and p05**. We did not measure the excluded share of those prompts’ original routing mass.

| Prompt | Mask | Average PSNR (dB) | SSIM |
|---|---:|---:|---:|
| p03, cloth on walnut | 25% | 18.36 | 0.720 |
| p03, cloth on walnut | 50% | 18.39 | 0.723 |
| p05, fox in snow | 25% | 20.80 | 0.791 |
| p05, fox in snow | 50% | 19.79 | 0.805 |

PSNR and SSIM compare each output with the corresponding unmasked clip. Changing early routing can change the entire trajectory, so pixel differences alone cannot establish a change in quality.

The walnut scene remained coherent in the sampled frames. The fox prompt asks for a trot. At 25% masking the fox appeared upright in the stills, without the apparent trotting pose seen in the baseline. The stills cannot establish motion between frames. At 50% masking the author observed a doubled face, indistinct legs and blur. These observations apply to the sampled frames only. The screen did not establish a general quality threshold or any reduction in memory, I/O or runtime.

### 4.6 40-step trial

The [40-step review](2026-12-25-40-step-review.md#L32-L77) documents the trial, the unblinded frame inspection and the audio measurements. The owner’s comparison followed that review.

| Seed 42 | Runner wall | Process elapsed | Sampled GPU peak | Worker reads |
|---|---:|---:|---:|---:|
| p01 dialogue | **60m03s** | 60m01s | 6,341 MiB | 3.13 TB |
| p05 short | **59m49s** | 59m48.22s | 6,407 MiB | 3.21 TB |

The runner recorded a mean wall time of 59 min 56 s. Only p05 finished within an hour. Worker reads include all sampled reads by the worker and its child processes. They cannot isolate SSD traffic for experts.

Both jobs exited successfully. Each clip decoded fully, with 125 frames at 896 × 512 and 12.5 fps and a 44.1 kHz stereo AAC track. In the unblinded frame inspection, the dialogue retained the gesture and change of shot. The fox kept its stride, and its face and legs remained distinct.

Both fox tracks were effectively silent. Their stereo peaks were −83.21 dBFS at 40 steps and −83.12 dBFS at 100. The speech recognizer placed the start of the second dialogue line about 1.2 s late in both clips.

Against the 100-step references, PSNR and SSIM were 16.35 dB and 0.698 for dialogue and 18.59 dB and 0.674 for the fox. These metrics quantify pixel differences. They cannot establish equal quality.

We compared [elapsed process time measured by GNU time](2026-12-25-40-step-review.md#L87-L108) for the same two prompts at each step count. The combined time fell from 17,893 s to 7,189.22 s, a **59.8% reduction**. Each run averaged about 90 s per step including overhead.

The [owner’s reported choices](https://github.com/tmtz1/quill-work/blob/aaae7d8fa89155ae56c0159b8988edcc9e076c06/HANDOFF.md#L3-L9) were A for both prompts, favoring the 100-step clips. We did not adopt 40 steps for production. All four completed 100-step baselines exceeded the [60-minute target](research-plan-v2-2026-12-21.md#L182-L186).

## 5. Interpretation

### 5.1 What the result establishes

Even an ideal selection made after seeing the assignments fell short of the coverage threshold at every sampled step. A single fixed set performed worse. This is evidence against the proposed concentration assumption for this clip. Layer-wise streaming, prefetching and selective retention may still help. WanGP already completed the generation at a sampled peak of 6.15 GiB VRAM in run 3.

**Illustrative lower bound on incoming expert bytes.** Consider the [scope’s theoretical budget](scope-2026-12-20.md#L63-L74) of 12 GiB of VRAM plus 36 GiB of RAM. Assume all 48 GiB are available for expert weights, including cached and prefetched data. Assume the two guidance passes execute in sequence and each touched expert requires its full NVFP4 payload, with no further compression or substitution of saved outputs.

For each pass, let D be the total bytes of the distinct expert units it references. **Up to 48 GiB of those weights may already be present at the start of the pass, including weights retained from earlier passes.** At least `max(0, D − 48 GiB)` must enter the pool during that pass. This bound permits the most favorable starting contents for each pass and ignores repeated loads within a pass.

At step 0 the branches referenced 99,887 and 99,862 distinct units. Multiplying each count by 552,972 bytes, subtracting 48 GiB from each product and adding the two shortfalls gives **7.38 GB**. Across the seven steps the bounds range from **7.38 to 16.93 GB** in decimal units. Their mean is **12.25 GB** and five exceed 10 GB.

The bound concerns data entering the specified pool. Additional caching outside that pool can change the source of those bytes. Interleaving the branches changes the assumed schedule. We did not measure physical SSD reads attributable to experts or evaluate a specific cache policy.

### 5.2 Next experiments

1. **Attention.** Capture a small sample of layer inputs or measure token similarity during inference to test whether merging tokens merits a quality and timing experiment.
2. **Coverage across the full schedule.** Record lightweight assignment histograms at all 100 steps for more prompts and seeds. These would show whether the sampled-step result generalizes.
3. **Cache policies.** Specify usable capacity after other memory needs, the order of bank accesses, transfer granularity and eviction rules. The [runner streams expert banks](https://github.com/deepbeepmeep/WanGP/blob/57dacc42903f0e7e7bff46c771edf6f232d5a801/models/magi2/preview_model.py#L581-L586) and uses a dense pass. The observed top-six choices cannot reconstruct physical transfers on their own. Continuous replay requires the missing steps or explicit assumptions about state across gaps.

## 6. Limitations

- **Sampling.** The 14 calls comprise two branches at each of seven steps of a single trajectory. Steps 0–2 account for three sevenths of the reported average. Neither the calls nor the layer–head observations represent independent prompt replications.
- **Memory and time.** The union counts distinct selected triples. Simultaneous residency, reloads and waiting time depend on the implementation. The 7.96 TB process counter and the roughly 1.7 TB host estimate come from different runs and measurement scopes. Three profiled steps cannot establish a 100-step critical path.
- **Quality.** The unblinded pruning screen covered two prompts, one seed and three timestamps per output. For the 40-step trial, a single rater compared one pair per prompt at one seed. Because the 100-step clip was A both times, we cannot separate a possible preference for the first position from a preference for the clips. We conducted no separate listening test or full quality evaluation.
- **Reproducibility.** The results cover one runner, weight format, latent shape and machine. The first attempts’ logs for the duplicate p03 and p05 baselines were overwritten. Their clips survived. The project repository and raw artifacts are private, with no public immutable release.

## 7. Conclusion

WanGP generated a 10-second MAGI-2 Preview clip in 2 h 28 min on a 12 GB GPU. For the same prompt and seed, the best 64 experts per layer and head captured **70.96% of assignments** across seven sampled steps. Even the highest step average, 79.27%, missed the 90% target. The evidence supports a narrow conclusion about concentration at this budget. The performance of alternative cache policies and their SSD demand remain open.

Reducing the schedule to 40 steps cut combined process time by about 60% on the two matched prompts. The owner preferred the 100-step clip in both comparisons with step counts hidden. All four 100-step baselines exceeded one hour. The separate 20-step profile identifies attention as the largest measured CUDA time category. Full-schedule routing histograms and an attention probe would address different questions about reuse and computation.

## Reproducibility record

The [private Cold Tail repository at `aaae7d8`](https://github.com/tmtz1/quill-work/tree/aaae7d8fa89155ae56c0159b8988edcc9e076c06) contains the baseline records, analysis, trial and subsequent comparison note. Project links throughout this paper require repository access.

- **Jobs and code.** [Run 3 and 4 dialogue job](../configs/baseline-p01_dialogue-s42.json), SHA-256 beginning `0e818b8a`, [20-step profile job](../configs/baseline-jobs/p01_dialogue-s42-20-profile.json), [routing patch](../instrumentation/wangp-57dacc4-route-hook.diff), [pruning patch](../instrumentation/wangp-57dacc4-route-hook-and-prune.diff) and [profile hook](../scripts/apply_profile_hook.py).
- **Routing.** [Run 4 summary](../analysis/run4_route_analysis.json), [histogram builder](../scripts/dump_stats.py) and [offline verification script at `8885d04`](https://github.com/tmtz1/quill-work/blob/8885d044fe9bee38ba3a917d5eabc32f923c5af8/analysis/check_white_paper_v1_2.py). The input `route_stats.npz` is stored separately. Its SHA-256 is `971c65e6077d85dea98877f6919e84a1ccbd6e5896b45e1c7efa079f98b0ef5f`.
- **Output comparisons.** The run 3 and run 4 frame-sequence MD5 values both start with `19c33ccd`. The [20-step profile and controls](2026-12-24-profile-20step.md#L8-L11) match on decoded video and audio, with MD5 values starting `929f3801` and `a666a31d` respectively.
- **40-step trial (pull request #5, `acf9fa9`).** Jobs [p01](https://github.com/tmtz1/quill-work/blob/acf9fa9439eb43a3a97ee783a957df296b6b0989/configs/baseline-jobs/p01_dialogue-s42-40.json) and [p05](https://github.com/tmtz1/quill-work/blob/acf9fa9439eb43a3a97ee783a957df296b6b0989/configs/baseline-jobs/p05_short-s42-40.json), result records [p01](https://github.com/tmtz1/quill-work/blob/acf9fa9439eb43a3a97ee783a957df296b6b0989/results/experiment/baseline_p01_dialogue-s42-40.json) and [p05](https://github.com/tmtz1/quill-work/blob/acf9fa9439eb43a3a97ee783a957df296b6b0989/results/experiment/baseline_p05_short-s42-40.json), the [review](https://github.com/tmtz1/quill-work/blob/acf9fa9439eb43a3a97ee783a957df296b6b0989/docs/2026-12-25-40-step-review.md) and the [later report of the owner’s choices](https://github.com/tmtz1/quill-work/blob/aaae7d8fa89155ae56c0159b8988edcc9e076c06/HANDOFF.md#L3-L9).
- **Compute.** The [process logs](2026-12-25-40-step-review.md#L87-L116) total 14 h 25 min 34 s for the four 100-step baselines, the routing repeat and both 40-step trials. Adding two 20-step controls, the profile and failed attempts 1 and 2 brings this to 20 h 05 min 45 s. These subtotals include the second p03 and p05 attempts. They exclude the first attempts whose logs were lost, smoke tests, the aborted sampler check, the pruning screen and the idle stall. Total elapsed time for the whole study is unknown.
- **Disk accounting.** [GNU du](https://man7.org/linux/man-pages/man1/du.1.html) with `-sm` reports allocated space in MiB. For the utilization bands we paired each disk timestamp with the closest GPU sample, using the earlier sample in a tie, and retained the denoising phase including profiled steps. Disk rates use decimal MB/s.
