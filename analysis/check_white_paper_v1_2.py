"""Offline review of Cold Tail v1.2. Run with the run-4 route_stats.npz and NumPy."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STEPS = np.array([0, 1, 2, 8, 33, 66, 99])
EXPERT_BYTES = 552_972  # assumed NVFP4 payload in the paper


def top_share(values, k):
    """Rank and evaluate within each row, with experts on the last axis."""
    return np.sort(values, axis=-1)[..., -k:].sum(-1) / values.sum(-1)


def by_step(values):
    # Sum both sequential CFG calls BEFORE choosing the best experts for each step.
    return values[::2] + values[1::2]


def review_routes(path):
    print("Run-4 histogram SHA-256", hashlib.sha256(path.read_bytes()).hexdigest())
    with np.load(path, allow_pickle=False) as data:
        counts = data["counts"].astype(np.int64)
        mass = data["mass"].astype(np.float64)
        tokens = data["ntok"]
        np.testing.assert_array_equal(data["calls"], (2 * STEPS[:, None] + [0, 1]).ravel())
        np.testing.assert_array_equal(data["layers"], np.arange(36))
        np.testing.assert_array_equal(tokens, np.tile([57875, 58023], len(STEPS)))
    np.testing.assert_equal(counts.shape, (14, 36, 12, 256))
    np.testing.assert_equal(mass.shape, counts.shape)
    np.testing.assert_array_equal(counts > 0, mass > 0)
    np.testing.assert_array_equal(
        counts.sum(-1), np.broadcast_to(6 * tokens[:, None, None], counts.shape[:-1])
    )
    np.testing.assert_allclose(mass.sum(-1) / tokens[:, None, None], 4.9, rtol=1e-6)
    print(f"{counts.sum():,} assignments. All histograms match 6 × tokens and 4.9 × tokens.")

    touched = np.count_nonzero(counts, axis=(1, 2, 3))
    saved = json.loads((HERE / "run4_route_analysis.json").read_text())
    np.testing.assert_array_equal(
        touched, [saved["per_call"][str(i)]["distinct_total"] for i in saved["meta"]["calls"]]
    )
    for k, result in saved["coverage_by_m"].items():
        np.testing.assert_allclose(top_share(mass, int(k)).mean(), result["mean"], atol=1e-6)
        np.testing.assert_allclose(
            top_share(mass.sum(0), int(k)).mean(), saved["pooled_static"][k]["mean_cov"], atol=1e-6
        )

    print("K=64    per call    per step    fixed across all calls")
    for label, values in (("picks", counts), ("mass", mass)):
        scores = [top_share(v, 64).mean() for v in (values, by_step(values), values.sum(0))]
        print(label, *(f"{s:11.4%}" for s in scores))
    step_counts = by_step(counts)
    step_mass = by_step(mass)
    step_share = top_share(step_counts, 64)
    flex = top_share(step_counts.reshape(7, 36, -1), 12 * 64)
    print(f"Step × layer × head above or at 90% by count: {(step_share >= 0.9).sum()}/{step_share.size}")
    print(f"Best 768 of 3,072 per layer per step: {flex.mean():.4%}")
    occupancy = touched / np.prod(counts.shape[1:])
    print(f"Per-call occupancy: {occupancy.min():.4%}–{occupancy.max():.4%}, mean {occupancy.mean():.4%}")
    ordered = np.sort(mass)[..., ::-1]
    k90 = (ordered.cumsum(-1) < 0.90 * ordered.sum(-1, keepdims=True)).sum(-1) + 1
    print("Per-call mass k90 (p5 / median / p95)", np.percentile(k90, [5, 50, 95]))

    union = np.count_nonzero(step_counts, axis=(1, 2, 3))
    # Conditional bound for the scoped 12+36 GiB ideal cache, only for sequential passes.
    shortfall = np.maximum(0, touched * EXPERT_BYTES - 48 * 2**30)
    lower_gb = by_step(shortfall) / 1e9
    print("Step   picks     mass      union    GiB       48 GiB model lower bound (GB)")
    for i, step in enumerate(STEPS):
        print(
            f"{step:3}  {step_share[i].mean():8.3%} {top_share(step_mass[i], 64).mean():8.3%}"
            f"  {union[i]:7}  {union[i] * EXPERT_BYTES / 2**30:7.3f}    {lower_gb[i]:7.3f}"
        )
    print(f"Mean conditional lower bound: {lower_gb.mean():.5f} GB")

    # Match the stable pooled rank in scripts/make_prune_masks.py.
    order = np.argsort(mass.sum(0), axis=-1, kind="stable")
    for removed in (64, 128):
        selected = np.take_along_axis(mass, order[None, ..., :removed], axis=-1)
        fixed = (selected.sum(-1) / mass.sum(-1)).mean((1, 2))
        dynamic = 1 - top_share(mass, 256 - removed).mean((1, 2))
        pooled = 1 - top_share(mass.sum(0), 256 - removed).mean()
        print(
            f"Bottom {removed}: per-call rank {dynamic.min():.4%}–{dynamic.max():.4%}, "
            f"fixed rank {fixed.min():.4%}–{fixed.max():.4%}, pooled {pooled:.4%}"
        )

    endpoints = mass[[0, -2]]  # conditional calls at steps 0 and 99
    top16 = endpoints >= np.sort(endpoints)[..., [-16]]
    np.testing.assert_array_equal(top16.sum(-1), 16)
    first, last = top16
    shared = (first & last).sum(-1)
    print(f"Mean Jaccard {(shared / (32 - shared)).mean():.6f}, retained {(shared / 16).mean():.4%}")


def review_profile():
    directory = HERE / "dec24_profile"
    with (directory / "timeline.csv").open() as stream:
        clean = [
            int(r["gpu_util"])
            for r in csv.DictReader(stream, delimiter=" ")
            if r["phase"].startswith("Denoising") and int(r["step"]) not in (0, 9, 19)
        ]
    print(f"Clean denoising: {len(clean)} samples, mean GPU utilization {np.mean(clean):.3f}%")
    for step in (0, 9, 19):
        lines = (directory / "prof" / f"step{step:03}.table.txt").read_text().splitlines()
        total = next(line.split()[-1] for line in lines if line.startswith("Self CUDA time total"))
        print(f"Step {step}, self CUDA time total {total}")
        for prefix in (
            "cudnn_generated",
            "Memcpy HtoD (Pinned -> Device)",
            "Memcpy DtoD",
            "Command Buffer Full",
        ):
            fields = next(line.split() for line in lines if line.lstrip().startswith(prefix))
            # Last five fields are self CUDA, share, total CUDA, average CUDA and calls.
            print(f"  {prefix:<30} {fields[-5]:>11} {fields[-4]:>7}")

        # Reproduce the inflated sum to show why excluding aten:: alone is insufficient.
        units = {"us": 1e-6, "ms": 1e-3, "s": 1.0}
        rows = [line.split() for line in lines if line.rstrip()[-1:].isdigit()]
        durations = [row[-5] for row in rows if not row[0].startswith("aten::")]
        seconds = sum(float(d.rstrip("ums")) * units[d.lstrip("0123456789.")] for d in durations)
        print(f"  Sum including profiler events: {seconds:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "histogram", type=Path, help="Run 4 route_stats.npz, produced by scripts/dump_stats.py"
    )
    review_routes(parser.parse_args().histogram)
    review_profile()
