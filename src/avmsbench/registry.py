"""results/registry.jsonl: one line per experiment run (including failed/abandoned ones)."""
from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_VERSION = "v2"  # v1: obs without discharge/served telemetry (superseded 2026-12-08 22:30)
import os
# AVMSBENCH_REGISTRY redirects new records to another registry file
REG = Path(os.environ["AVMSBENCH_REGISTRY"]) if os.environ.get("AVMSBENCH_REGISTRY") else ROOT / "results" / "registry.jsonl"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool:
    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "src"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
        return bool(out.strip())
    except Exception:
        return True


def append(exp_id, method, system, seed, config_hash, metrics, path, status="ok", note="", **extra):
    rec = dict(exp_id=exp_id, method=method, system=system, seed=seed, config_hash=config_hash,
               git_commit=git_commit() + ("+dirty" if git_dirty() else ""), metrics=metrics, path=str(path),
               status=status, note=note, env_version=ENV_VERSION, time=dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    rec.update(extra)
    REG.parent.mkdir(parents=True, exist_ok=True)
    with open(REG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def load(filter_fn=None):
    if not REG.exists():
        return []
    out = []
    for line in REG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if filter_fn is None or filter_fn(r):
            out.append(r)
    return out
