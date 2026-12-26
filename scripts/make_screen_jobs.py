#!/usr/bin/env python3
"""Emit reduced-step screening jobs from the frozen sample set (Phase 4 screen protocol).

Usage: make_screen_jobs.py <sample-set.json> <outdir> <steps> <prompt_id>[,<prompt_id>...] [seed]

Writes <outdir>/<prompt_id>-s<seed>-<steps>.json with the sample set's settings except
num_inference_steps.  Only the job JSON is generated; nothing is run.
"""
import json
import os
import sys

sample = json.load(open(sys.argv[1]))
outdir = sys.argv[2]
steps = int(sys.argv[3])
ids = sys.argv[4].split(",")
seed = int(sys.argv[5]) if len(sys.argv) > 5 else sample["seeds"][0]

settings = sample["settings"]
os.makedirs(outdir, exist_ok=True)
pmap = {p["id"]: p for p in sample["prompts"]}

for pid in ids:
    p = pmap[pid]
    job = {
        "model_type": "magi2",
        "prompt": p["text"],
        "seed": seed,
        "num_inference_steps": steps,
        "guidance_scale": settings["guidance_scale"],
        "audio_guidance_scale": settings["audio_guidance_scale"],
        "flow_shift": settings["flow_shift"],
        "sample_solver": settings["sample_solver"],
        "video_length": settings["video_length"],
        "resolution": settings["resolution"],
        "image_mode": 0,
        "image_prompt_type": "",
        "prompt_enhancer": "",
    }
    path = os.path.join(outdir, f"{pid}-s{seed}-{steps}.json")
    with open(path, "w") as f:
        json.dump(job, f, indent=2)
    print("wrote", path)
