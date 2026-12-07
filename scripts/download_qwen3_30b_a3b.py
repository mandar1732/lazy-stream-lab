"""Path B Phase 1 Step 2: Download unsloth/Qwen3-30B-A3B-bnb-4bit cleanly via HTTPS."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import os
from pathlib import Path
import shutil

os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import snapshot_download


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    recon_path = base_dir / "results" / "recon_moe_30b.json"
    recon = json.loads(recon_path.read_text(encoding="utf-8"))
    assert recon["gate"]["PASS"], f"Format gate failed: {recon['gate']}"

    repo_id = str(recon["chosen_repo"])
    local_dir = base_dir / "models" / "qwen3-30b-a3b-bnb-4bit"
    local_dir.mkdir(parents=True, exist_ok=True)

    free_before = shutil.disk_usage(base_dir).free / (1024 ** 3)
    print(f"Free space on C: before download: {free_before:.2f} GiB")
    print(f"Downloading {repo_id} -> {local_dir} ...")

    downloaded_path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        ignore_patterns=[".gitattributes", "README*", "*.md", "*.png", "*.jpg", "*.webp"],
    )
    print(f"Downloaded snapshot to: {downloaded_path}")

    total_bytes = 0
    files = sorted(p for p in local_dir.rglob("*") if p.is_file() and ".cache" not in p.parts)
    for f in files:
        sz = f.stat().st_size
        total_bytes += sz
        rel = f.relative_to(local_dir)
        print(f"  {rel}: {sz / (1024 ** 2):.2f} MiB ({sz / (1024 ** 3):.3f} GiB)")

    free_after = shutil.disk_usage(base_dir).free / (1024 ** 3)
    print(
        f"Total downloaded: {total_bytes / (1024 ** 3):.3f} GiB ({len(files)} files) | "
        f"Remaining free on C:: {free_after:.2f} GiB"
    )


if __name__ == "__main__":
    main()
