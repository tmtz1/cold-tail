# Cold Tail

An experimental study of expert routing in MAGI-2 Preview on limited-memory hardware. The [paper](docs/white-paper-v1.5.md) describes the methods, results, and limitations. This is a curated public snapshot; the operational workspace remains private.

The measured 90% coverage target was **not met** in the sampled trajectory. The experiment is not a claim that sparse video models cannot be optimized, nor a completed cache-policy evaluation.

## What is included

- The v1.5 paper, selected job files and prompts, aggregate results, and profiling tables.
- An environment-gated instrumentation patch for WanGP revision `57dacc42903f0e7e7bff46c771edf6f232d5a801`.
- Scripts to convert trusted routing dumps to histograms and analyze them, plus the original offline numeric review script.

The original raw routing dumps, histogram archive, output videos, some experiment records, model weights, and WanGP itself are **not included**. Consequently the original results cannot be independently recomputed from this repository alone. You can collect new data with the patch and compare your results; exact reproduction is not guaranteed.

## Repeating the routing experiment

This is a research workflow, not a one-command installer. It requires a working Linux CUDA environment, sufficient disk, supported NVIDIA hardware, an independently installed and configured [WanGP](https://github.com/deepbeepmeep/WanGP) at the exact revision above, and access to MAGI-2 Preview weights under the applicable model terms. Consult WanGP's own installation and model instructions. The reported setup used a 12 GB GPU and 48 GB host RAM; requirements and performance vary. Back up your own working copy before applying a patch.

1. In a **clean, separate** checkout of WanGP at the specified revision, run `git apply --check /path/to/cold-tail/instrumentation/wangp-57dacc4-route-hook.diff`, then apply it with `git apply` if the check succeeds. The patch affects WanGP's model implementation; its use and distribution are subject to the accompanying upstream license notice.
2. Configure WanGP and its weights according to its documentation. The measured job is `configs/baseline-p01_dialogue-s42.json`. Output capture can consume substantial storage: the reported seven-step capture used approximately 10 GiB. Start with a short smoke job first.
3. Before starting the configured WanGP process, set `COLDTAIL_DUMP_DIR` to an empty output directory and `COLDTAIL_DUMP_CALLS=0,1,2,3,4,5,16,17,66,67,132,133,198,199`. Leave `COLDTAIL_DUMP_KEYS` unset to capture every MoE layer. For the recorded sequential-guidance configuration, call index is `2 * step + branch`. Confirm your runner uses the same guidance order and settings; different configurations may not.
4. Run the job using WanGP's documented headless process interface (`wgp.py --offline --process JOB --output-dir OUTPUT`), after verifying your environment is ready. `--offline` requires previously installed models and dependencies. Save the produced dumps separately.
5. In a Python environment with NumPy and PyTorch installed, run:

   ```sh
   python scripts/dump_stats.py /path/to/routes /path/to/route_stats.npz
   python scripts/analyze_routes.py /path/to/routes /path/to/route_analysis.json
   python analysis/check_white_paper_v1_2.py /path/to/route_stats.npz
   ```

   The review script checks the original run's specific call list, token counts and aggregate values. A new run with different outputs may legitimately fail those checks; it is not a general-purpose validation tool. `torch.load` in the analysis scripts uses pickle: **only process dumps you trust**.

Capture alone does not reproduce the paper's profiling, pruning tests, visual evaluation, or full quality study. See the paper's limitations before drawing conclusions. Do not infer physical SSD traffic from routing selections alone.

## Attribution and licensing

The project is presented by **Tmtz1**. It used AI-assisted research and review; roles and model versions should only be attributed when supported by the project record. Publication preparation used the Hermes harness with the model identified by the current runtime as `gpt-6.1-terra`; this is not a claim that this model conducted the original experiments.

WanGP and the model are separate third-party works, with their own licenses and terms. The patch contains context from WanGP; the applicable upstream license is included in `LICENSES/WanGP-LICENSE.txt`. This snapshot does not grant rights to model weights or third-party dependencies. Project-original material is provided under the MIT license in `LICENSE`; third-party terms remain separate.
