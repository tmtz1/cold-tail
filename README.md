# Cold Tail

An experimental study of expert routing in MAGI-2 Preview on limited-memory hardware. The [paper (v1.6.1)](docs/white-paper.md) describes the methods, results, and limitations. This is a public snapshot of the study; the private working records are not included.

**DOI:** [10.5281/zenodo.25644540](https://doi.org/10.5281/zenodo.25644540) (all versions) · v1.6.0: [10.5281/zenodo.25644541](https://doi.org/10.5281/zenodo.25644541) · release [v1.6.1](https://github.com/tmtz1/cold-tail/releases/tag/v1.6.1) · [v1.6.0](https://github.com/tmtz1/cold-tail/releases/tag/v1.6.0)

The measured 90% coverage target was **not met** in the sampled trajectory. The experiment is not a claim that sparse video models cannot be optimized, nor a completed cache-policy evaluation.

## What is included

- The v1.6 paper with its change log and verification note, plus the review records (`docs/`).
- Both instrumentation patches for WanGP revision `57dacc42903f0e7e7bff46c771edf6f232d5a801`: the routing hook and the exploratory pruning hook.
- Job files, prompt set and manifest (`configs/`, `manifests/`), the runner and analysis scripts (`scripts/`), and the runner smoke tests (`tests/`).
- Analysis records: the run-4 route summary, the 20-step profile tables and timelines (`analysis/`).
- The two 40-step trial result records (`results/experiment/`).

The original raw routing dumps, model weights, and WanGP itself are **not included**. The histogram archive (`route_stats.npz`) and the six generated clips are release attachments rather than repository files. Consequently the original results cannot be independently recomputed from this repository alone; you can collect new data with the patch and compare your results, and exact reproduction is not guaranteed.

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

The project is presented by **Tmtz1**. The paper was written by Quill (paige) and independently reviewed by Codex (OpenAI, via the Hermes harness).

WanGP and the model are separate third-party works, with their own licenses and terms. The patch contains context from WanGP; the applicable upstream license is included in `LICENSES/WanGP-LICENSE.txt`. This snapshot does not grant rights to model weights or third-party dependencies. Project-original code is provided under the MIT license in `LICENSE`; the paper and docs in `docs/` are under CC BY 4.0 (see `LICENSES/CC-BY-4.0.txt`); third-party terms remain separate.
