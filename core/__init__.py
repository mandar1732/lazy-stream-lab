"""Core Direct-NVMe engines, speculative decoders, profilers, and packers."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
for _sub in (
    REPO_ROOT,
    REPO_ROOT / "core",
    REPO_ROOT / "benchmarks",
    REPO_ROOT / "tests",
    REPO_ROOT / "scripts",
    REPO_ROOT / "archive",
):
    if str(_sub) not in sys.path:
        sys.path.insert(0, str(_sub))
