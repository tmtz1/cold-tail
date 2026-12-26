#!/usr/bin/env python3
"""Build keep-masks for Cold Tail Phase 4 expert pruning (bottom-q by pooled routing mass).

Reads route_stats.npz (from the run 4 route dump: counts/mass [calls, 36, 12, 256]) and writes
  prune_masks/keep_q10.npy, keep_q25.npy, keep_q50.npy  -- bool [36, 12, 256], True = keep.
Per (layer, head): rank the 256 experts by pooled routing mass over all dumped calls, keep the top
(1-q)*256. A masked-out expert is excluded from the top-k choice (see preview_model.py
COLDTAIL_PRUNE_MASK).
"""
import os
import sys

import numpy as np

stats = sys.argv[1] if len(sys.argv) > 1 else "route_stats.npz"
outdir = sys.argv[2] if len(sys.argv) > 2 else "prune_masks"
os.makedirs(outdir, exist_ok=True)

z = np.load(stats)
mass = z["mass"].astype(np.float64)           # [calls, 36, 12, 256]
calls = z["calls"]
pooled = mass.sum(axis=0)                     # [36, 12, 256]
NL, NH, NE = pooled.shape
print(f"calls pooled: {[int(c) for c in calls]}  shape {pooled.shape}")

for q in (0.10, 0.25, 0.50):
    keep_n = int(round((1.0 - q) * NE))
    keep = np.zeros((NL, NH, NE), dtype=bool)
    # rank by mass ascending (stable, so ties break by expert index)
    order = np.argsort(pooled, axis=-1, kind="stable")   # [NL, NH, NE] ascending by mass
    for l in range(NL):
        for h in range(NH):
            keep[l, h, order[l, h, -keep_n:]] = True
    path = os.path.join(outdir, f"keep_q{int(round(q * 100)):02d}.npy")
    np.save(path, keep)
    # sanity: mass of kept experts per (l,h)
    kept_frac = (pooled * keep).sum(-1) / np.maximum(pooled.sum(-1), 1e-12)
    print(f"q={q:.2f} keep {keep_n}/256 -> {path}  pooled kept mass frac: mean {kept_frac.mean():.4f} "
          f"min {kept_frac.min():.4f}")
