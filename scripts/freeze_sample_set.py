#!/usr/bin/env python3
"""Freeze the sample set at the first baseline run.

Writes a lock file with the file hash + per-prompt hashes so later edits are detected.

Usage:
  python3 scripts/freeze_sample_set.py [--path configs/sample-set-v1.json] \
      [--out manifests/sample-set-v1.lock.json] [--now 2026-12-21T15:00:00Z]
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=str(ROOT / "configs" / "sample-set-v1.json"))
    ap.add_argument("--out", default=str(ROOT / "manifests" / "sample-set-v1.lock.json"))
    ap.add_argument("--now", default=None, help="ISO timestamp (default: now, UTC)")
    args = ap.parse_args()

    src = Path(args.path)
    raw = src.read_bytes()
    data = json.loads(raw)
    file_sha = sha256_bytes(raw)

    prompt_hashes = {}
    for p in data.get("prompts", []):
        text = p.get("text", "")
        prompt_hashes[p["id"]] = sha256_bytes(text.encode("utf-8"))

    lock = {
        "name": data.get("name"),
        "frozen_at": args.now or __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": str(src.relative_to(ROOT)) if str(src).startswith(str(ROOT)) else str(src),
        "file_sha256": file_sha,
        "seeds": data.get("seeds"),
        "settings": data.get("settings"),
        "prompt_sha256": prompt_hashes,
    }

    out = Path(args.out)
    if out.exists():
        old = json.loads(out.read_text())
        if old.get("file_sha256") != file_sha:
            print(f"REFUSING: sample set changed since freeze ({old.get('file_sha256')} -> {file_sha})", file=sys.stderr)
            return 2
        print(f"already frozen: {out} ({file_sha})")
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    print(json.dumps(lock, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
