"""Pack .slab files directly from HF safetensors shards (no intermediate sliced/ dir)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import shutil

import psutil
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from pack_slabs import (
    CANONICAL_SUFFIXES,
    LINEAR_SUBMODULES,
    align_up,
)

LAYER_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")


def _load_keys_from_shards(
    model_dir: Path, shard_to_keys: dict[str, list[str]]
) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for shard_name, keys in shard_to_keys.items():
        shard_path = model_dir / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys:
                tensors[k] = f.get_tensor(k)
    return tensors


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pack .slab files directly from HuggingFace safetensors shards."
    )
    parser.add_argument("--model-dir", required=True, help="HF model directory")
    parser.add_argument("--out-dir", required=True, help="Output slab directory")
    args = parser.parse_args()

    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    proc = psutil.Process(os.getpid())
    peak_rss_mib = proc.memory_info().rss / (1024 ** 2)

    def update_peak_rss() -> float:
        nonlocal peak_rss_mib
        cur = proc.memory_info().rss / (1024 ** 2)
        if cur > peak_rss_mib:
            peak_rss_mib = cur
        return cur

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data["weight_map"]
    else:
        single_sf = model_dir / "model.safetensors"
        if not single_sf.exists():
            raise FileNotFoundError(
                f"Neither model.safetensors.index.json nor model.safetensors found in {model_dir}"
            )
        with safe_open(str(single_sf), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}

    all_keys = set(weight_map.keys())
    embed_shards: dict[str, list[str]] = defaultdict(list)
    layer_shards: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    layer_suffix_map: dict[int, dict[str, str]] = defaultdict(dict)

    for key, shard_name in weight_map.items():
        m = LAYER_KEY_RE.match(key)
        if m:
            layer_idx = int(m.group(1))
            suffix = m.group(2)
            layer_shards[layer_idx][shard_name].append(key)
            layer_suffix_map[layer_idx][suffix] = key
        else:
            embed_shards[shard_name].append(key)

    num_layers = len(layer_shards)
    assert sorted(layer_shards.keys()) == list(range(num_layers)), (
        f"Non-contiguous layer indices: {sorted(layer_shards.keys())}"
    )

    # Step 2A: Extract embed_and_norm.safetensors & layer_00.safetensors
    accounted_keys: set[str] = set()

    embed_tensors = _load_keys_from_shards(model_dir, embed_shards)
    accounted_keys.update(embed_tensors.keys())
    embed_out_path = out_dir / "embed_and_norm.safetensors"
    save_file(embed_tensors, str(embed_out_path))
    embed_info = [
        (k, tuple(t.shape), str(t.dtype))
        for k, t in sorted(embed_tensors.items())
    ]
    update_peak_rss()
    del embed_tensors

    layer0_tensors = _load_keys_from_shards(model_dir, layer_shards[0])
    template_layer_path = out_dir / "layer_00.safetensors"
    save_file(layer0_tensors, str(template_layer_path))
    update_peak_rss()

    # Build canonical 256-byte aligned layout from layer 0
    tensor_layout: list[dict[str, object]] = []
    cur_offset = 0
    for suf in CANONICAL_SUFFIXES:
        t = layer0_tensors[f"model.layers.0.{suf}"].contiguous()
        nbytes = int(t.numel() * t.element_size())
        cur_offset = align_up(cur_offset, 256)
        tensor_layout.append(
            {
                "suffix": suf,
                "offset": cur_offset,
                "nbytes": nbytes,
                "shape": list(t.shape),
                "dtype": str(t.dtype),
            }
        )
        cur_offset += nbytes

    slab_bytes = align_up(cur_offset, 4096)
    assert slab_bytes % 4096 == 0

    # Reference quant_map & nested_quant_map from layer 0
    ref_maps: dict[str, torch.Tensor] = {}
    for sub in LINEAR_SUBMODULES:
        for map_suf in ("quant_map", "nested_quant_map"):
            ref_maps[f"{sub}.weight.{map_suf}"] = layer0_tensors[
                f"model.layers.0.{sub}.weight.{map_suf}"
            ].clone()
    del layer0_tensors

    # Step 2B: Pack layer_00.slab .. layer_{N-1}.slab and verify all layers
    layer_offsets: list[dict[str, float]] = []
    total_slab_bytes = 0
    ref_mutable_specs = {
        str(e["suffix"]): (tuple(e["shape"]), str(e["dtype"]))  # type: ignore[arg-type]
        for e in tensor_layout
    }

    for layer_idx in range(num_layers):
        prefix = f"model.layers.{layer_idx}."
        lt = _load_keys_from_shards(model_dir, layer_shards[layer_idx])
        accounted_keys.update(lt.keys())

        # Verify quant_map & nested_quant_map are 100% bit-identical to layer 0
        for map_key_suf, ref_t in ref_maps.items():
            cur_t = lt[prefix + map_key_suf]
            if cur_t.shape != ref_t.shape or cur_t.dtype != ref_t.dtype or not torch.equal(cur_t, ref_t):
                raise RuntimeError(
                    f"CRITICAL: {prefix}{map_key_suf} differs from layer 0!"
                )

        # Pack 25 mutable tensors into 4096-aligned slab
        slab_buf = bytearray(slab_bytes)
        for entry in tensor_layout:
            suf = str(entry["suffix"])
            off = int(entry["offset"])  # type: ignore[arg-type]
            nbytes = int(entry["nbytes"])  # type: ignore[arg-type]
            t = lt[prefix + suf].contiguous()
            exp_shape, exp_dtype = ref_mutable_specs[suf]
            if tuple(t.shape) != exp_shape or str(t.dtype) != exp_dtype:
                raise RuntimeError(
                    f"Shape/dtype mismatch at layer {layer_idx} {suf}: "
                    f"got {(tuple(t.shape), str(t.dtype))}, expected {(exp_shape, exp_dtype)}"
                )
            raw = t.view(torch.uint8).numpy().tobytes()
            assert len(raw) == nbytes
            slab_buf[off : off + nbytes] = raw

        # Extract 7 nested_offset floats
        offsets_i: dict[str, float] = {}
        for sub in LINEAR_SUBMODULES:
            qs_raw = bytes(
                lt[f"{prefix}{sub}.weight.quant_state.bitsandbytes__nf4"].tolist()
            ).decode("utf-8")
            qs_meta = json.loads(qs_raw)
            offsets_i[sub] = float(qs_meta.get("nested_offset", 0.0))

        slab_path = out_dir / f"layer_{layer_idx:02d}.slab"
        slab_path.write_bytes(slab_buf)
        total_slab_bytes += len(slab_buf)
        layer_offsets.append(offsets_i)

        update_peak_rss()
        del slab_buf, lt

    if accounted_keys != all_keys:
        missing = all_keys - accounted_keys
        extra = accounted_keys - all_keys
        raise RuntimeError(
            f"Key coverage check failed: total={len(all_keys)}, accounted={len(accounted_keys)}, "
            f"missing={len(missing)}, extra={len(extra)}"
        )

    manifest = {
        "num_layers": num_layers,
        "slab_bytes": slab_bytes,
        "alignment_tensor_bytes": 256,
        "alignment_slab_bytes": 4096,
        "source_model_dir": str(model_dir),
        "embed_and_norm_file": str(embed_out_path.resolve()),
        "template_layer_file": str(template_layer_path.resolve()),
        "tensor_layout": tensor_layout,
        "layer_offsets": layer_offsets,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    free_after_gib = shutil.disk_usage(str(out_dir)).free / (1024 ** 3)

    print("=== DIRECT-FROM-HF SLAB PACKER COMPLETE ===")
    print(f"Model Dir: {model_dir}")
    print(f"Out Dir:   {out_dir}")
    print(f"num_layers: {num_layers} | Keys accounted: {len(accounted_keys)} / {len(all_keys)} (0 dropped)")
    print(f"64-Layer Uniformity (shapes/dtypes across all 25 mutable tensors): PASS")
    print(f"64-Layer quant_map & nested_quant_map Bit-Identity: PASS")
    print(f"slab_bytes: {slab_bytes} bytes ({slab_bytes / (1024 ** 2):.4f} MiB) | slab_bytes % 4096 == {slab_bytes % 4096}")
    print(f"Total Packed .slab Size: {total_slab_bytes / (1024 ** 3):.2f} GiB ({total_slab_bytes / (1024 ** 2):.2f} MiB)")
    print(f"embed_and_norm.safetensors Size: {embed_out_path.stat().st_size / (1024 ** 3):.2f} GiB ({embed_out_path.stat().st_size / (1024 ** 2):.2f} MiB)")
    for k, sh, dt in embed_info:
        print(f"  {k} | shape={sh} | dtype={dt}")
    print(f"Peak RAM RSS during packing: {peak_rss_mib:.2f} MiB")
    print(f"Free SSD remaining on drive: {free_after_gib:.2f} GiB")


if __name__ == "__main__":
    main()
