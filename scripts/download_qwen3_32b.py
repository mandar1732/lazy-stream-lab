"""Check disk space (>= 45 GiB) and download unsloth/Qwen3-32B-bnb-4bit locally."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from pathlib import Path
import shutil
from huggingface_hub import snapshot_download


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    local_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"

    usage = shutil.disk_usage(str(base_dir))
    free_gib = usage.free / (1024 ** 3)
    print(f"Drive C: free disk space: {free_gib:.2f} GiB ({usage.free / (1000 ** 3):.2f} GB)")
    assert free_gib >= 45.0, (
        f"Insufficient disk space: need >= 45.00 GiB free, found {free_gib:.2f} GiB"
    )

    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded_path = snapshot_download(
        repo_id="unsloth/Qwen3-32B-bnb-4bit",
        local_dir=str(local_dir),
        ignore_patterns=[
            ".gitattributes",
            "README*",
            "*.md",
            "*.png",
            "*.jpg",
            "*.jpeg",
            "*.webp",
            "*.gif",
            "*.svg",
        ],
    )
    print(f"Downloaded snapshot to: {downloaded_path}")
    total_bytes = 0
    files = sorted(p for p in local_dir.rglob("*") if p.is_file() and ".cache" not in p.parts)
    for f in files:
        size = f.stat().st_size
        total_bytes += size
        rel = f.relative_to(local_dir)
        print(f"  {rel}: {size / (1024 ** 2):.2f} MiB ({size / (1024 ** 3):.3f} GiB)")
    print(
        f"Total downloaded size: {total_bytes / (1024 ** 2):.2f} MiB "
        f"({total_bytes / (1024 ** 3):.2f} GiB) across {len(files)} files"
    )


if __name__ == "__main__":
    main()
