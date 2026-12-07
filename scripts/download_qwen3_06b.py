"""Download unsloth/Qwen3-0.6B-bnb-4bit locally using huggingface_hub.snapshot_download."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from pathlib import Path
from huggingface_hub import snapshot_download


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    local_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    local_dir.mkdir(parents=True, exist_ok=True)

    downloaded_path = snapshot_download(
        repo_id="unsloth/Qwen3-0.6B-bnb-4bit",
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
        print(f"  {rel}: {size / (1024 ** 2):.2f} MiB ({size} bytes)")
    print(f"Total downloaded size: {total_bytes / (1024 ** 2):.2f} MiB ({len(files)} files)")


if __name__ == "__main__":
    main()
