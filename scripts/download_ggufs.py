"""Path A Step 2 (Part 2): Download Qwen3-32B-Q4_K_M.gguf and Qwen3-0.6B-Q4_K_M.gguf."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import os
from pathlib import Path
import shutil

os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import hf_hub_download


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    gguf_dir = base_dir / "models" / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)

    free_gib = shutil.disk_usage(base_dir).free / (1024 ** 3)
    print(f"Free disk space on {base_dir.drive} before download: {free_gib:.2f} GiB")
    assert free_gib >= 40.0, f"Need >= 40 GiB free on {base_dir.drive}, found {free_gib:.2f} GiB"

    targets = [
        ("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf"),
        ("unsloth/Qwen3-32B-GGUF", "Qwen3-32B-Q4_K_M.gguf"),
    ]
    for repo_id, filename in targets:
        print(f"Downloading {repo_id} / {filename} -> {gguf_dir} ...")
        local_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(gguf_dir),
            )
        )
        size_bytes = local_path.stat().st_size
        print(
            f"  Saved: {local_path} | "
            f"{size_bytes / (1024 ** 2):.2f} MiB ({size_bytes / (1024 ** 3):.3f} GiB)"
        )

    rem_gib = shutil.disk_usage(base_dir).free / (1024 ** 3)
    print(f"Remaining free disk space on {base_dir.drive}: {rem_gib:.2f} GiB")


if __name__ == "__main__":
    main()
