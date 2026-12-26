#!/usr/bin/env python3
"""Fake WanGP worker used by the Cold Tail runner regression tests.

Reads the job JSON passed via --process and acts out the requested fake_mode:
  ok              valid clip, exit 0
  slow            valid clip after FAKE_SLOW_SECONDS (lock test)
  fail            nonzero exit
  stall           no output, never exits (progress-timeout test)
  zero_no_clip    exit 0, writes nothing
  zero_stale      exit 0, writes a clip whose mtime is 2 h old
  zero_truncated  exit 0, writes a 2 s (25-frame) clip
"""
import json
import os
import shutil
import sys
import time


def arg(name, default=None):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else default


job = arg("--process")
out = arg("--output-dir")
mode = "ok"
jobname = "fake"
try:
    with open(job) as f:
        d = json.load(f)
    mode = d.get("fake_mode", "ok")
    jobname = d.get("name", os.path.basename(job).rsplit(".", 1)[0])
except Exception as e:  # malformed job: a real worker would fail too
    print("fake: cannot read job", job, e, flush=True)
    sys.exit(2)


def emit(i=1, n=100):
    print(f"[{i}/{n}] Denoising First Phase | 1m 00s / 2h 28m 00s", flush=True)


def write_clip(src=None, name=None):
    src = src or os.environ["FAKE_CLIP"]
    dst = os.path.join(out, name or ("2099-01-01-00h00m00s_seed42_%s_fake.mp4" % jobname))
    shutil.copyfile(src, dst)
    return dst


if out:
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "fake.pid"), "w") as f:
        f.write(str(os.getpid()))

emit()
if mode == "ok":
    time.sleep(float(os.environ.get("FAKE_OK_SLEEP", "1")))
    write_clip()
    emit(2)
elif mode == "slow":
    time.sleep(float(os.environ.get("FAKE_SLOW_SECONDS", "12")))
    write_clip()
elif mode == "fail":
    print("CUDA out of memory (simulated)", flush=True)
    sys.exit(3)
elif mode == "stall":
    while True:
        time.sleep(5)
elif mode == "zero_no_clip":
    pass
elif mode == "zero_stale":
    p = write_clip(name="1999-01-01-00h00m00s_seed42_stale.mp4")
    old = time.time() - 7200
    os.utime(p, (old, old))
elif mode == "zero_truncated":
    write_clip(os.environ["FAKE_TRUNCATED"])
else:
    print("fake: unknown mode", mode, flush=True)
    sys.exit(2)
sys.exit(0)
