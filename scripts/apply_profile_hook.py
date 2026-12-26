#!/usr/bin/env python3
"""Apply the Cold Tail profile hook to WanGP models/magi2/magi2_model.py (idempotent).

usage: python3 apply_profile_hook.py ~/coldtail/WanGP
"""
import os
import sys

base = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/coldtail/WanGP")
path = os.path.join(base, "models/magi2/magi2_model.py")
src = open(path).read()

if "_ct_predict(" in src:
    print("already patched")
    sys.exit(0)

anchor = "from .refiner_model import Magi2RefinerTransformer, refiner_sequence, refiner_tokens\n"
assert anchor in src, "anchor 1 not found"
src = src.replace(anchor, anchor + '''# Cold Tail profile hook (env-gated): torch profiler traces on selected denoising steps.
_CT_PROF_DIR = os.environ.get("COLDTAIL_PROFILE_DIR", "")
_CT_PROF_STEPS = {int(x) for x in os.environ.get("COLDTAIL_PROFILE_STEPS", "").split(",") if x.strip()}
''', 1)

call = "            outputs = self._predict(branches, latent, audio_latent, float(t) / 1000.0, joint_pass)\n"
assert src.count(call) == 1, "anchor 2 not found or duplicated"
src = src.replace(call, "            outputs = _ct_predict(self, branches, latent, audio_latent, float(t) / 1000.0, joint_pass, step)\n")

src += '''

def _ct_predict(model, branches, latent, audio_latent, t_norm, joint_pass, step):
    """model._predict, wrapped in a torch profiler trace when step is in COLDTAIL_PROFILE_STEPS."""
    if _CT_PROF_DIR and step in _CT_PROF_STEPS:
        from torch.profiler import profile, ProfilerActivity
        os.makedirs(_CT_PROF_DIR, exist_ok=True)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     record_shapes=False, with_stack=False, profile_memory=False) as prof:
            out = model._predict(branches, latent, audio_latent, t_norm, joint_pass)
        torch.cuda.synchronize()
        prof.export_chrome_trace(os.path.join(_CT_PROF_DIR, "step%03d.trace.json" % step))
        with open(os.path.join(_CT_PROF_DIR, "step%03d.table.txt" % step), "w") as fh:
            fh.write(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=100))
        return out
    return model._predict(branches, latent, audio_latent, t_norm, joint_pass)
'''
open(path, "w").write(src)
print("patched", path)
