# Cold Tail — 20-step profile, 24 Dec 2026

**Run:** `runs/baseline_p01_dialogue-s42-20-profile/attempts/p01_dialogue-s42-20-profile__20261224T181559Z__9c32/`
(p01_dialogue, seed 42, 896×512, 20 steps, same job settings as the two clean controls; pruning and route dumps off).
**Instrumentation:** 1 Hz timeline (GPU util/mem, worker-tree CPU ticks/read+write bytes/RSS, step, phase),
Windows `\PhysicalDisk(_Total)` read/write counters (~2 s), torch profiler traces on steps 0, 9, 19
(`COLDTAIL_PROFILE_DIR`, `COLDTAIL_PROFILE_STEPS`, hook in `models/magi2/magi2_model.py::_ct_predict`).

**Output check:** decoded video md5 `929f380167e0355be7e6cb8a6f01e714`, audio md5
`a666a31d8824b2c99bb031817bc7f96f` — identical to both clean controls. The hook is neutral to the clip;
only the wall time of the three profiled steps changes.

## Phase split (timeline, 1 s resolution)

| phase | seconds |
|---|---:|
| start/prep | 6 |
| loading (warm file cache) | 22 |
| text encoding | 8 |
| **denoising (20 steps)** | **1864** |
| VAE/audio decode | 24 |
| saving | 16 |
| **total** | **1940** (profiled run) |

Clean controls: 1867 s and 1861 s wall. Step time clean = 88–89 s; the three profiled steps took
121 s, 120 s, ~118 s — the +31 s is trace export, not the model.

## Kernel time per step (torch profiler, sampled steps, CUDA seconds; `aten::` wrapper rows excluded)

| kernel category | step 0 | step 9 | step 19 | share (step 19) |
|---|---:|---:|---:|---:|
| cuDNN flash attention (`cudnn_generated_fort_native_sdpa_sm120_flash_fprop`) | 51.2 | 51.3 | 51.2 | **57.7 %** |
| gemm (`cutlass Kernel2` bf16 mm, gemv, magma) | 13.1 | 13.1 | 13.1 | 14.8 % |
| `_experts_kernel` | 12.7 | 12.7 | 12.7 | 14.3 % |
| Memcpy HtoD (Pinned→Device) | 4.2 | 4.0 | 4.0 | 4.5 % |
| topk (routing gather) | 1.2 | 1.1 | 1.1 | 1.3 % |
| `_nvfp4_columns_kernel` | 1.0 | 1.0 | 1.0 | 1.1 % |
| other (elementwise, norm, hyper-connect, launch) | 9.5 | 6.2 | 5.6 | 6.3 % |
| **total kernel time** | **92.8** | **89.5** | **88.8** | |

Attention is 80 calls per step at ~640 ms each (both guidance branches, all layers).
Total kernel time ≈ clean step wall (88.5 s) — the GPU is busy for essentially the whole step.

## GPU utilisation and I/O timeline

- Clean steps (0, 9, 19 excluded): mean GPU util **96.6 %**, 85 % of samples ≥ 90 %, 0.1 % below 50 %.
  The only sustained dips are inside the three profiled steps (trace export) — a profiler artifact.
- Windows physical disk: mean read **874 MB/s** across the run (median 1,097 MB/s, p90 1,600 MB/s),
  total **1.69 TB** — matches the worker tree's own 1.64 TB `read_bytes`. Writes ~3 MB/s.
- By GPU-util bucket the host read rate is highest when util is 50–89 % (median 1,463 MB/s) and
  1,188 MB/s when util ≥ 90 %. Streaming is running concurrently with compute; there is no
  "GPU idle waiting on storage" bucket to recover.
- No CPU-bound phase: worker tree CPU (utime+stime) stays modest through the step; topk + host
  dispatch are ~1–2 s per step.

## What it means

1. **The delay is GPU compute, not I/O.** Transfers (HtoD 4 s/step, 1.69 TB of host reads) overlap
   the compute almost completely: ≥ 96 % SM utilisation in clean steps.
2. **Attention is the single largest cost:** 51.2 s of an 88.5 s step (57.7 % of CUDA time).
3. **60-minute target:** 100 steps in ≤ 3,600 s = 36 s/step including load/decode. Now 88.5 s/step.
   Even deleting every non-attention kernel leaves 51.2 s/step → 100 steps ≈ 85 min (5,120 s) + ~1 min of
   load/decode — still over 60. **No transfer optimisation can close this gap; attention must shrink.**
   Halving attention → ~63 s/step → ~1 h 46 min for 100 steps.
4. **First optimisation to test:** token redundancy in attention (57,875 tokens per conditional call;
   attention is quadratic in token count). Probe a few layers for mergeable tokens before building
   anything. Only if that fails should mixed precision / attention-kernel work be considered.

## Caveats

- One prompt, one seed, 20 steps, three sampled steps (0, 9, 19), 1 Hz sampling, warm file cache on load.
- Profiler adds ~31 s to each profiled step; kernel times from the profiler may carry a small overhead too.
- Raw artifacts: `analysis/dec24_profile/` (timeline.csv, windisk.csv, `prof/step00{0,9,19}.table.txt`);
  the ~300 MB traces stay on the test machine (`runs/baseline_p01_dialogue-s42-20-profile/prof/`).
