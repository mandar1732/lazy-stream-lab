"""Slice a safetensors checkpoint lazily into per-layer safetensors files."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from collections import defaultdict
from pathlib import Path
import re
import statistics

from safetensors import safe_open
from safetensors.torch import save_file

LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    src_dir = base_dir / "models" / "qwen3-4b-bnb-4bit"
    out_dir = base_dir / "sliced" / "qwen3-4b"
    out_dir.mkdir(parents=True, exist_ok=True)

    src_files = sorted(src_dir.glob("*.safetensors"))
    if not src_files:
        raise FileNotFoundError(f"No .safetensors files found in {src_dir}")

    original_bytes = sum(p.stat().st_size for p in src_files)

    # Map each key to its source file and target slice group without loading weights
    grouped_keys: dict[str, list[tuple[Path, str]]] = defaultdict(list)
    original_keys: set[str] = set()

    for sf_path in src_files:
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in original_keys:
                    raise ValueError(f"Duplicate key found in source checkpoint: {key}")
                original_keys.add(key)
                m = LAYER_RE.match(key)
                group = f"layer_{int(m.group(1)):02d}" if m else "embed_and_norm"
                grouped_keys[group].append((sf_path, key))

    # Open source handles lazily; extract one group at a time to keep RAM low
    handles = {p: safe_open(str(p), framework="pt", device="cpu") for p in src_files}
    saved_files: list[Path] = []
    try:
        ordered_groups = sorted(
            grouped_keys.keys(),
            key=lambda g: (0, -1) if g == "embed_and_norm" else (1, int(g.split("_")[1])),
        )
        for group in ordered_groups:
            tensors = {}
            for sf_path, key in grouped_keys[group]:
                tensors[key] = handles[sf_path].get_tensor(key)
            out_path = out_dir / f"{group}.safetensors"
            save_file(tensors, str(out_path))
            saved_files.append(out_path)
            del tensors
    finally:
        del handles

    # Verify 100% key preservation across all sliced files
    saved_keys: set[str] = set()
    total_saved_key_count = 0
    for out_path in saved_files:
        with safe_open(str(out_path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            total_saved_key_count += len(keys)
            saved_keys.update(keys)

    if total_saved_key_count != len(original_keys) or saved_keys != original_keys:
        missing = original_keys - saved_keys
        extra = saved_keys - original_keys
        raise RuntimeError(
            f"Key verification failed! original={len(original_keys)}, "
            f"saved={total_saved_key_count}, missing={len(missing)}, extra={len(extra)}"
        )

    sliced_bytes = sum(p.stat().st_size for p in saved_files)
    embed_path = out_dir / "embed_and_norm.safetensors"
    layer_paths = sorted(p for p in saved_files if p.name.startswith("layer_"))
    layer_sizes_mib = [p.stat().st_size / (1024 ** 2) for p in layer_paths]

    print("=== LAYER SLICER COMPLETE ===")
    print(f"Source files: {len(src_files)} | Sliced files: {len(saved_files)} ({len(layer_paths)} layers + embed_and_norm)")
    print(f"Key Verification: {total_saved_key_count} / {len(original_keys)} keys preserved (0 dropped)")
    print(f"Total Original Size: {original_bytes / (1024 ** 2):.2f} MiB ({original_bytes} bytes)")
    print(f"Total Sliced Size:   {sliced_bytes / (1024 ** 2):.2f} MiB ({sliced_bytes} bytes)")
    print(f"embed_and_norm.safetensors Size: {embed_path.stat().st_size / (1024 ** 2):.2f} MiB")
    print(
        f"layer_XX.safetensors Sizes (Min / Avg / Max): "
        f"{min(layer_sizes_mib):.2f} / {statistics.mean(layer_sizes_mib):.2f} / {max(layer_sizes_mib):.2f} MiB"
    )

    for inspect_name in ["embed_and_norm.safetensors", "layer_00.safetensors"]:
        target_path = out_dir / inspect_name
        print(f"\n--- KEYS IN {inspect_name} ---")
        with safe_open(str(target_path), framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                t = f.get_tensor(k)
                print(f"{k} | shape={tuple(t.shape)} | dtype={t.dtype}")


if __name__ == "__main__":
    main()
