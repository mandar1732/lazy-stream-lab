"""Path B Phase 1 Step 3: Pack Qwen3-30B-A3B-bnb-4bit into Per-Expert Sector-Aligned Direct-NVMe Slabs."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import re
import shutil
import time

import psutil
from safetensors import safe_open
from safetensors.torch import save_file
import torch

EXPERT_LINEAR_SUBMODULES = ("gate_proj", "up_proj", "down_proj")
CANONICAL_EXPERT_SUFFIXES = [
    f"{sub}.{t_suf}"
    for sub in EXPERT_LINEAR_SUBMODULES
    for t_suf in ("weight", "weight.absmax", "weight.nested_absmax")
]

LAYER_EXPERT_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)$")
LAYER_NONEXPERT_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")


def align_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def _load_keys_from_shards(
    model_dir: Path, shard_to_keys: dict[str, list[str]]
) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for shard_name, keys in shard_to_keys.items():
        with safe_open(str(model_dir / shard_name), framework="pt", device="cpu") as f:
            for k in keys:
                tensors[k] = f.get_tensor(k).clone()
    return tensors


def main() -> None:
    t0 = time.perf_counter()
    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "models" / "qwen3-30b-a3b-bnb-4bit"
    out_dir = base_dir / "slabs" / "qwen3-30b-a3b"
    out_dir.mkdir(parents=True, exist_ok=True)

    proc = psutil.Process(os.getpid())
    peak_rss_mib = proc.memory_info().rss / (1024 ** 2)

    def update_peak_rss() -> float:
        nonlocal peak_rss_mib
        cur = proc.memory_info().rss / (1024 ** 2)
        if cur > peak_rss_mib:
            peak_rss_mib = cur
        return cur

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    num_layers = int(config["num_hidden_layers"])
    num_experts = int(config["num_experts"])

    index_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]
    all_keys = set(weight_map.keys())

    embed_shards: dict[str, list[str]] = defaultdict(list)
    nonexpert_layer_shards: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    expert_layer_shards: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))

    for key, shard_name in weight_map.items():
        me = LAYER_EXPERT_KEY_RE.match(key)
        if me:
            l_idx = int(me.group(1))
            expert_layer_shards[l_idx][shard_name].append(key)
        else:
            ml = LAYER_NONEXPERT_KEY_RE.match(key)
            if ml:
                l_idx = int(ml.group(1))
                nonexpert_layer_shards[l_idx][shard_name].append(key)
            else:
                embed_shards[shard_name].append(key)

    accounted_keys: set[str] = set()

    # 1. embed_and_norm.safetensors
    embed_tensors = _load_keys_from_shards(model_dir, embed_shards)
    accounted_keys.update(embed_tensors.keys())
    embed_out_path = out_dir / "embed_and_norm.safetensors"
    save_file(embed_tensors, str(embed_out_path))
    embed_info = [(k, tuple(t.shape), str(t.dtype)) for k, t in sorted(embed_tensors.items())]
    update_peak_rss()
    del embed_tensors
    gc.collect()

    # 2. attn_and_routers.safetensors (all non-expert weights across all 48 layers)
    attn_router_tensors: dict[str, torch.Tensor] = {}
    for l_idx in range(num_layers):
        lt_nonexp = _load_keys_from_shards(model_dir, nonexpert_layer_shards[l_idx])
        accounted_keys.update(lt_nonexp.keys())
        attn_router_tensors.update(lt_nonexp)
        del lt_nonexp
    attn_out_path = out_dir / "attn_and_routers.safetensors"
    save_file(attn_router_tensors, str(attn_out_path))
    attn_count = len(attn_router_tensors)
    update_peak_rss()
    del attn_router_tensors
    gc.collect()

    # 3. Inspect layer 0, expert 0 for canonical layout, expert_template.safetensors, and reference quant_maps
    l0_expert_tensors = _load_keys_from_shards(model_dir, expert_layer_shards[0])
    e0_prefix = "model.layers.0.mlp.experts.0."
    e0_template = {k: v for k, v in l0_expert_tensors.items() if k.startswith(e0_prefix)}
    template_out_path = out_dir / "expert_template.safetensors"
    save_file(e0_template, str(template_out_path))

    tensor_layout: list[dict[str, object]] = []
    cur_offset = 0
    for suf in CANONICAL_EXPERT_SUFFIXES:
        t = e0_template[e0_prefix + suf].contiguous()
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

    expert_slab_bytes = align_up(cur_offset, 4096)
    assert expert_slab_bytes % 4096 == 0

    ref_maps: dict[str, torch.Tensor] = {}
    for sub in EXPERT_LINEAR_SUBMODULES:
        for msuf in ("quant_map", "nested_quant_map"):
            ref_maps[f"{sub}.weight.{msuf}"] = e0_template[f"{e0_prefix}{sub}.weight.{msuf}"].clone()

    ref_mutable_specs = {
        str(e["suffix"]): (tuple(e["shape"]), str(e["dtype"]))  # type: ignore[arg-type]
        for e in tensor_layout
    }
    del e0_template
    update_peak_rss()

    # 4. Pack 48 contiguous expert slab files (layer_00.experts.slab .. layer_47.experts.slab)
    layer_slab_bytes = num_experts * expert_slab_bytes
    slab_buf = bytearray(layer_slab_bytes)
    layer_expert_offsets: list[list[list[float]]] = []  # [48][128][3]
    total_slab_bytes = 0

    for l_idx in range(num_layers):
        lt_exp = l0_expert_tensors if l_idx == 0 else _load_keys_from_shards(model_dir, expert_layer_shards[l_idx])
        if l_idx == 0:
            l0_expert_tensors = {}  # release ref after packing layer 0
        accounted_keys.update(lt_exp.keys())

        layer_offs: list[list[float]] = []
        for e_idx in range(num_experts):
            ep = f"model.layers.{l_idx}.mlp.experts.{e_idx}."
            base_off = e_idx * expert_slab_bytes

            # Verify quant_map & nested_quant_map bit-identity
            for msuf_key, ref_t in ref_maps.items():
                cur_t = lt_exp[ep + msuf_key]
                if cur_t.shape != ref_t.shape or cur_t.dtype != ref_t.dtype or not torch.equal(cur_t, ref_t):
                    raise RuntimeError(
                        f"CRITICAL: {ep}{msuf_key} differs from (layer 0, expert 0)!"
                    )

            # Pack 9 mutable tensors at 256-byte alignment within expert_slab_bytes
            for entry in tensor_layout:
                suf = str(entry["suffix"])
                rel_off = int(entry["offset"])  # type: ignore[arg-type]
                nbytes = int(entry["nbytes"])  # type: ignore[arg-type]
                t = lt_exp[ep + suf].contiguous()
                exp_shape, exp_dtype = ref_mutable_specs[suf]
                if tuple(t.shape) != exp_shape or str(t.dtype) != exp_dtype:
                    raise RuntimeError(
                        f"Shape/dtype mismatch at L{l_idx}.E{e_idx} {suf}: "
                        f"got {(tuple(t.shape), str(t.dtype))}, expected {(exp_shape, exp_dtype)}"
                    )
                raw = t.view(torch.uint8).numpy().tobytes()
                assert len(raw) == nbytes
                dst_off = base_off + rel_off
                slab_buf[dst_off : dst_off + nbytes] = raw

            # Extract 3 nested_offset floats [gate_proj, up_proj, down_proj]
            exp_offs: list[float] = []
            for sub in EXPERT_LINEAR_SUBMODULES:
                qs_raw = bytes(
                    lt_exp[f"{ep}{sub}.weight.quant_state.bitsandbytes__nf4"].tolist()
                ).decode("utf-8")
                qs_meta = json.loads(qs_raw)
                exp_offs.append(float(qs_meta.get("nested_offset", 0.0)))
            layer_offs.append(exp_offs)

        slab_path = out_dir / f"layer_{l_idx:02d}.experts.slab"
        slab_path.write_bytes(slab_buf)
        total_slab_bytes += len(slab_buf)
        layer_expert_offsets.append(layer_offs)

        del lt_exp
        gc.collect()
        cur_rss = update_peak_rss()
        if (l_idx + 1) % 8 == 0 or l_idx == num_layers - 1:
            print(
                f"  Packed layer {l_idx:02d}/{num_layers-1}: {slab_path.name} "
                f"({len(slab_buf)/(1024**2):.2f} MiB) | rss={cur_rss:.1f} MiB"
            )

    if accounted_keys != all_keys:
        missing = all_keys - accounted_keys
        extra = accounted_keys - all_keys
        raise RuntimeError(
            f"Key coverage check failed: total={len(all_keys)}, accounted={len(accounted_keys)}, "
            f"missing={len(missing)}, extra={len(extra)}"
        )

    manifest = {
        "architecture": "Qwen3MoeForCausalLM",
        "num_layers": num_layers,
        "num_experts": num_experts,
        "num_experts_per_tok": int(config["num_experts_per_tok"]),
        "expert_slab_bytes": expert_slab_bytes,
        "layer_slab_bytes": layer_slab_bytes,
        "alignment_tensor_bytes": 256,
        "alignment_slab_bytes": 4096,
        "source_model_dir": str(model_dir),
        "embed_and_norm_file": str(embed_out_path.resolve()),
        "attn_and_routers_file": str(attn_out_path.resolve()),
        "expert_template_file": str(template_out_path.resolve()),
        "expert_linear_submodules": list(EXPERT_LINEAR_SUBMODULES),
        "tensor_layout": tensor_layout,
        "layer_expert_offsets": layer_expert_offsets,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    elapsed_s = time.perf_counter() - t0
    free_after_gib = shutil.disk_usage(out_dir).free / (1024 ** 3)
    embed_mib = embed_out_path.stat().st_size / (1024 ** 2)
    attn_mib = attn_out_path.stat().st_size / (1024 ** 2)
    tmpl_mib = template_out_path.stat().st_size / (1024 ** 2)

    print("\n=== MOE DIRECT-NVME SLAB PACKING SUMMARY ===")
    print(f"Elapsed: {elapsed_s:.2f} s | Keys accounted: {len(accounted_keys)} / {len(all_keys)} (0 dropped)")
    print(f"6,144-Expert Uniformity (shapes/dtypes + quant_map/nested_quant_map bit-identity): PASS")
    print(f"embed_and_norm.safetensors: {embed_mib:.2f} MiB ({len(embed_info)} tensors)")
    print(f"attn_and_routers.safetensors: {attn_mib:.2f} MiB ({attn_count} tensors)")
    print(f"expert_template.safetensors: {tmpl_mib:.2f} MiB")
    print(
        f"expert_slab_bytes: {expert_slab_bytes} bytes ({expert_slab_bytes / (1024 ** 2):.4f} MiB) | "
        f"% 4096 == {expert_slab_bytes % 4096}"
    )
    print(
        f"Total 48-layer .experts.slab size: {total_slab_bytes / (1024 ** 3):.3f} GiB "
        f"({total_slab_bytes / (1024 ** 2):.2f} MiB)"
    )
    print(f"Peak RAM RSS during packing: {peak_rss_mib:.2f} MiB")
    print(f"Free SSD remaining on C:: {free_after_gib:.2f} GiB")

    summary_out = base_dir / "results" / "pack_moe_30b_summary.json"
    summary_out.write_text(
        json.dumps(
            {
                "elapsed_s": elapsed_s,
                "keys_accounted": len(accounted_keys),
                "keys_total": len(all_keys),
                "embed_and_norm_mib": embed_mib,
                "attn_and_routers_mib": attn_mib,
                "expert_template_mib": tmpl_mib,
                "expert_slab_bytes": expert_slab_bytes,
                "expert_slab_mib": expert_slab_bytes / (1024 ** 2),
                "total_experts_slab_gib": total_slab_bytes / (1024 ** 3),
                "total_experts_slab_mib": total_slab_bytes / (1024 ** 2),
                "peak_rss_mib": peak_rss_mib,
                "free_after_gib": free_after_gib,
                "manifest_bytes": manifest_path.stat().st_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
