"""Shared helper for the entry points: repo root on sys.path and system selection before the package is imported."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = {"ieee33_siouxfalls": "s1", "ieee69_ema": "s2", "s1": "s1", "s2": "s2"}


def setup(system=None):
    """Select the system (ieee33_siouxfalls or ieee69_ema) through AVMSBENCH_SYSTEM and put src/ on sys.path.
    Must be called before importing avmsbench."""
    if system is not None:
        os.environ["AVMSBENCH_SYSTEM"] = SYSTEMS[system]
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    return ROOT


def system_arg(argv=None):
    """Read --system before argparse runs, so the package is imported with the right system."""
    argv = sys.argv if argv is None else argv
    for i, a in enumerate(argv):
        if a == "--system" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--system="):
            return a.split("=", 1)[1]
    return "ieee33_siouxfalls"
