#!/usr/bin/env python3
"""Second pass over the run 4 route dump: save compact per-call histograms to .npz
so later analyses need not re-read the 10 GB of .pt files."""
import glob
import os
import re
import sys

import numpy as np
import torch

if len(sys.argv) != 3:
    raise SystemExit(f"Usage: {sys.argv[0]} ROUTES_DIR OUTPUT")
ROUTES_DIR, OUT = sys.argv[1:3]

pat = re.compile(r"moe_key(\d+)_call(\d+)\.pt$")
files = {}
for p in glob.glob(os.path.join(ROUTES_DIR, "*.pt")):
    m = pat.search(os.path.basename(p))
    if m:
        files.setdefault(int(m.group(2)), {})[int(m.group(1))] = p
calls = sorted(files)
layers = sorted(files[calls[0]])
NH, NE = 12, 256
NL = len(layers)

counts = np.zeros((len(calls), NL, NH, NE), np.int32)
mass = np.zeros((len(calls), NL, NH, NE), np.float32)
ntok = np.zeros(len(calls), np.int64)
for ci, c in enumerate(calls):
    for li, l in enumerate(layers):
        d = torch.load(files[c][l], map_location="cpu", weights_only=False)
        idx = d["topk_indices"].long().reshape(NH, -1)
        pr = d["topk_probs"].float().reshape(NH, -1)
        ntok[ci] = d["topk_indices"].shape[1]
        for h in range(NH):
            ii = idx[h].numpy()
            counts[ci, li, h] = np.bincount(ii, minlength=NE)[:NE]
            mass[ci, li, h] = np.bincount(ii, weights=pr[h].numpy(), minlength=NE)[:NE]
        del d, idx, pr
    print("call", c, flush=True)

np.savez_compressed(OUT, calls=np.array(calls), counts=counts, mass=mass, ntok=ntok,
                    layers=np.array(layers))
print("wrote", OUT, counts.shape, os.path.getsize(OUT))
