#!/usr/bin/env python3
"""Cold Tail — Phase 3 analysis of the run 4 route dump.

Reads moe_key{k:02d}_call{c:04d}.pt from ROUTES_DIR and writes a JSON report.
Call index: call = 2*step + branch (even = conditional, odd = unconditional).
"""
import glob
import json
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
print(f"calls={calls} layers={layers[0]}..{layers[-1]} ({len(layers)})", flush=True)

NH, NE, K = 12, 256, 6
NL = len(layers)
ncalls = len(calls)

# counts[call_i, layer_i, head, expert] int32 ; mass float32 (sum of top-k prob)
counts = np.zeros((ncalls, NL, NH, NE), np.int32)
mass = np.zeros((ncalls, NL, NH, NE), np.float32)
ntok = np.zeros(ncalls, np.int64)

for ci, c in enumerate(calls):
    for li, l in enumerate(layers):
        d = torch.load(files[c][l], map_location="cpu", weights_only=False)
        idx = d["topk_indices"]          # uint8 [12, n, 6]
        probs = d["topk_probs"].float()  # float32 [12, n, 6]
        n = idx.shape[1]
        ntok[ci] = n
        idx_l = idx.long().reshape(NH, -1)          # [12, n*6]
        pr_l = probs.reshape(NH, -1)
        for h in range(NH):
            counts[ci, li, h] = np.bincount(idx_l[h].numpy(), minlength=NE)[:NE]
            mass[ci, li, h] = np.bincount(idx_l[h].numpy(), weights=pr_l[h].numpy(),
                                          minlength=NE)[:NE]
        del d, idx, probs, idx_l, pr_l
    print(f"call {c}: n={ntok[ci]} done", flush=True)

tot_mass = mass.sum(axis=-1)                       # [c, l, h]
used = counts > 0                                 # bool [c, l, h, e]
distinct = used.sum(axis=-1)                      # [c, l, h]

def k_cover(vals, frac):
    """minimal number of experts (sorted by val desc) to reach frac of sum."""
    s = np.sort(vals)[::-1]
    cs = np.cumsum(s)
    if cs[-1] <= 0:
        return None
    return int(np.searchsorted(cs, frac * cs[-1]) + 1)

out = {
    "meta": {"calls": [int(c) for c in calls], "layers": NL, "heads": NH,
             "experts": NE, "topk": K, "tokens_per_call": {int(c): int(ntok[i]) for i, c in enumerate(calls)}},
    "per_call": {},
}

# ---------- per call summaries ----------
for ci, c in enumerate(calls):
    k90 = [k_cover(mass[ci, l, h], 0.9) for l in range(NL) for h in range(NH)]
    k95 = [k_cover(mass[ci, l, h], 0.95) for l in range(NL) for h in range(NH)]
    agg_mass_lh = mass[ci].reshape(NL, NH, NE)
    top16 = np.sort(agg_mass_lh, axis=-1)[..., -16:].sum(-1) / np.maximum(agg_mass_lh.sum(-1), 1e-12)
    layer_distinct = used[ci].reshape(NL, NH * NE).sum(-1)  # union across heads (distinct (head,expert) per layer)
    lh_distinct = distinct[ci].ravel()
    out["per_call"][str(int(c))] = {
        "step": int(c // 2), "branch": "cond" if c % 2 == 0 else "uncond",
        "tokens": int(ntok[ci]),
        "distinct_total": int(lh_distinct.sum()),
        "distinct_total_frac": float(lh_distinct.sum() / (NL * NH * NE)),
        "distinct_per_lh": {"mean": float(lh_distinct.mean()), "median": float(np.median(lh_distinct)),
                            "p5": float(np.percentile(lh_distinct, 5)),
                            "p95": float(np.percentile(lh_distinct, 95)),
                            "min": int(lh_distinct.min()), "max": int(lh_distinct.max())},
        "distinct_per_layer": {"mean": float(layer_distinct.mean()), "median": float(np.median(layer_distinct)),
                               "min": int(layer_distinct.min()), "max": int(layer_distinct.max()),
                               "per_layer": [int(x) for x in layer_distinct]},
        "k90": {"mean": float(np.mean(k90)), "median": float(np.median(k90)),
                "p5": float(np.percentile(k90, 5)), "p95": float(np.percentile(k90, 95)),
                "max": int(np.max(k90))},
        "k95": {"mean": float(np.mean(k95)), "median": float(np.median(k95)),
                "p95": float(np.percentile(k95, 95)), "max": int(np.max(k95))},
        "top16_mass_frac": {"mean": float(top16.mean()), "min": float(top16.min()),
                            "p5": float(np.percentile(top16, 5)),
                            "frac_lh_ge_90": float((top16 >= 0.90).mean())},
        "coverage_curve_mean": None,
    }
    # mean coverage curve: fraction of total mass captured by top-m experts, averaged over (l,h)
    srt = np.sort(mass[ci].reshape(NL * NH, NE), axis=-1)[:, ::-1]
    cs = np.cumsum(srt, axis=-1) / np.maximum(srt.sum(-1, keepdims=True), 1e-12)
    out["per_call"][str(int(c))]["coverage_curve_mean"] = "see top-level coverage_by_m"

ms = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256]
allc = mass.reshape(ncalls * NL * NH, NE)
srt = np.sort(allc, axis=-1)[:, ::-1]
cs = np.cumsum(srt, axis=-1) / np.maximum(srt.sum(-1, keepdims=True), 1e-12)
out["coverage_by_m"] = {str(m): {"mean": float(cs[:, m - 1].mean()),
                                  "p5": float(np.percentile(cs[:, m - 1], 5)),
                                  "p95": float(np.percentile(cs[:, m - 1], 95)),
                                  "min": float(cs[:, m - 1].min())} for m in ms}

# pool across all calls per (layer, head): static-per-lh top-K coverage
pool = mass.sum(axis=0)                     # [l,h,e]
pool_srt = np.sort(pool.reshape(NL * NH, NE), axis=-1)[:, ::-1]
pool_cs = np.cumsum(pool_srt, axis=-1) / np.maximum(pool_srt.sum(-1, keepdims=True), 1e-12)
out["pooled_static"] = {str(m): {"mean_cov": float(pool_cs[:, m - 1].mean()),
                                  "frac_lh_ge_90": float((pool_cs[:, m - 1] >= 0.9).mean())} for m in ms}
pk = [k_cover(pool.reshape(NL * NH, NE)[i], 0.9) for i in range(NL * NH)]
out["pooled_static"]["k90"] = {"mean": float(np.mean(pk)), "median": float(np.median(pk)),
                                "p95": float(np.percentile(pk, 95)), "max": int(np.max(pk))}
pooled_used = (counts.sum(axis=0) > 0)
out["pooled_static"]["distinct_ever"] = int(pooled_used.sum())
out["pooled_static"]["distinct_ever_frac"] = float(pooled_used.mean())

# ---------- cross-step overlap (top-16 by mass per (l,h), and used sets) ----------
def topset(call_i, m):
    v = mass[call_i].reshape(NL * NH, NE)
    return np.argsort(v, axis=-1)[:, -m:]

steps = sorted(set(c // 2 for c in calls))
step_rep = {}
for s in steps:
    ci = calls.index(2 * s)
    step_rep[s] = ci

def jacc(a, b):
    return len(a & b) / max(len(a | b), 1)

ov = []
for i, s1 in enumerate(steps):
    for s2 in steps[i + 1:]:
        a = topset(step_rep[s1], 16); b = topset(step_rep[s2], 16)
        js = [jacc(set(a[j]), set(b[j])) for j in range(NL * NH)]
        ua = used[step_rep[s1]].reshape(NL * NH, NE); ub = used[step_rep[s2]].reshape(NL * NH, NE)
        ju = [jacc(set(np.nonzero(ua[j])[0].tolist()), set(np.nonzero(ub[j])[0].tolist())) for j in range(NL * NH)]
        ov.append({"s1": s1, "s2": s2,
                   "top16_jaccard_mean": float(np.mean(js)), "top16_jaccard_median": float(np.median(js)),
                   "used_jaccard_mean": float(np.mean(ju))})
out["cross_step_overlap"] = ov

# adjacent steps + early->late
adj = []
for i in range(len(steps) - 1):
    s1, s2 = steps[i], steps[i + 1]
    a = topset(step_rep[s1], 16); b = topset(step_rep[s2], 16)
    js = [jacc(set(a[j]), set(b[j])) for j in range(NL * NH)]
    adj.append({"s1": s1, "s2": s2, "top16_jaccard_mean": float(np.mean(js))})
out["adjacent_step_top16_jaccard"] = adj

# ---------- CFG branch similarity (cond vs uncond, same step) ----------
cfg = []
for s in steps:
    ci, uj = step_rep[s], step_rep[s] + 1
    a = topset(ci, 16); b = topset(uj, 16)
    js = [jacc(set(a[j]), set(b[j])) for j in range(NL * NH)]
    cfg.append({"step": s, "top16_jaccard_mean": float(np.mean(js)),
                "top16_jaccard_median": float(np.median(js)),
                "distinct_cond": int(distinct[ci].sum()), "distinct_uncond": int(distinct[uj].sum())})
out["cfg_branch_similarity"] = cfg

# ---------- layer profile (mean over calls of distinct (h,e) per layer, 90% top-k) ----------
out["layer_profile"] = []
for l in range(NL):
    ld = distinct[:, l, :].sum(-1)
    k90l = [k_cover(mass[ci, l, h], 0.9) for ci in range(ncalls) for h in range(NH)]
    out["layer_profile"].append({"layer": l, "distinct_lh_mean": float(ld.mean()),
                                 "k90_mean": float(np.mean(k90l))})

# per-step total distinct summary
out["distinct_total_by_step"] = {str(s): {"cond": int(distinct[step_rep[s]].sum()),
                                           "uncond": int(distinct[step_rep[s] + 1].sum())} for s in steps}

with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
print("wrote", OUT, flush=True)
print(json.dumps(out["per_call"], indent=1)[:2000])
