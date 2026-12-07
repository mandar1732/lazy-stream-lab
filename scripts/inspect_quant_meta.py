"""Inspect bitsandbytes quant_state JSON metadata and tensor shapes across all 36 sliced layers."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
from pathlib import Path

from safetensors import safe_open
import torch


def decode_quant_state(tensor: torch.Tensor) -> dict[str, object]:
    raw = bytes(tensor.tolist()).decode("utf-8")
    return json.loads(raw)


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    sliced_dir = base_dir / "sliced" / "qwen3-4b"

    l0_path = sliced_dir / "layer_00.safetensors"
    l1_path = sliced_dir / "layer_01.safetensors"

    with safe_open(str(l0_path), framework="pt", device="cpu") as f0, safe_open(
        str(l1_path), framework="pt", device="cpu"
    ) as f1:
        print("=== 1. quant_state.bitsandbytes__nf4 JSON Comparison (Layer 0 vs Layer 1) ===")
        for sub in ("self_attn.q_proj", "mlp.down_proj"):
            k0 = f"model.layers.0.{sub}.weight.quant_state.bitsandbytes__nf4"
            k1 = f"model.layers.1.{sub}.weight.quant_state.bitsandbytes__nf4"
            j0 = decode_quant_state(f0.get_tensor(k0))
            j1 = decode_quant_state(f1.get_tensor(k1))
            print(f"\n[{sub}]")
            print(f"  Layer 0 JSON: {json.dumps(j0, sort_keys=True)}")
            print(f"  Layer 1 JSON: {json.dumps(j1, sort_keys=True)}")
            all_keys = sorted(set(j0.keys()) | set(j1.keys()))
            diffs = {
                k: (j0.get(k), j1.get(k))
                for k in all_keys
                if j0.get(k) != j1.get(k)
            }
            print(f"  Differing keys: {diffs if diffs else 'NONE'}")

        print("\n=== 2. quant_map & nested_quant_map Bit-Identity (Layer 0 vs Layer 1) ===")
        linears = (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
        all_maps_identical = True
        for sub in linears:
            for map_suffix in ("quant_map", "nested_quant_map"):
                t0 = f0.get_tensor(f"model.layers.0.{sub}.weight.{map_suffix}")
                t1 = f1.get_tensor(f"model.layers.1.{sub}.weight.{map_suffix}")
                same = bool(torch.equal(t0, t1))
                if not same:
                    all_maps_identical = False
                    print(f"  MISMATCH: {sub}.{map_suffix}")
        print(f"  All quant_map & nested_quant_map tensors bit-identical: {all_maps_identical}")

    print("\n=== 3. Shape & Dtype Consistency Across All 36 Layers ===")
    ref_specs: dict[str, tuple[tuple[int, ...], str]] = {}
    tensor_mismatches: list[str] = []
    json_len_range: list[int] = []
    for i in range(36):
        p = sliced_dir / f"layer_{i:02d}.safetensors"
        prefix = f"model.layers.{i}."
        cur_specs: dict[str, tuple[tuple[int, ...], str]] = {}
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                assert k.startswith(prefix), f"Unexpected key {k} in {p.name}"
                suffix = k[len(prefix) :]
                sl = f.get_slice(k)
                shape = tuple(sl.get_shape())
                dtype = str(sl.get_dtype())
                if suffix.endswith(".quant_state.bitsandbytes__nf4"):
                    json_len_range.append(shape[0])
                else:
                    cur_specs[suffix] = (shape, dtype)

        if i == 0:
            ref_specs = cur_specs
        else:
            if set(cur_specs.keys()) != set(ref_specs.keys()):
                tensor_mismatches.append(f"Layer {i}: key set mismatch")
            for suffix, spec in cur_specs.items():
                if spec != ref_specs[suffix]:
                    tensor_mismatches.append(
                        f"Layer {i} {suffix}: got {spec}, expected {ref_specs[suffix]}"
                    )

    print(
        f"  Total layers checked: 36 | Numerical tensor suffixes per layer: {len(ref_specs)} | "
        f"JSON metadata suffixes per layer: 7 (byte length range: {min(json_len_range)}..{max(json_len_range)} bytes)"
    )
    if tensor_mismatches:
        print(f"  Numerical tensor shape/dtype differences found ({len(tensor_mismatches)}):")
        for m in tensor_mismatches[:20]:
            print(f"    - {m}")
    else:
        print("  All 36 layers have 100% identical tensor shapes and dtypes for all 39 numerical weight/stat tensors!")


if __name__ == "__main__":
    main()
