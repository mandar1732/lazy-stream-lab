"""Universal Model-Agnostic CLI for Direct-NVMe 4-Bit Inference (`pack`, `chat`, `bench`)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

_ROOT = Path(__file__).resolve().parent
for _sub in (_ROOT, _ROOT / "core", _ROOT / "benchmarks", _ROOT / "tests", _ROOT / "scripts"):
    if str(_sub) not in sys.path:
        sys.path.insert(0, str(_sub))

import psutil
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from core.adaptive_dijkstra_spec import generate_adaptive_dijkstra_spec
from benchmarks.bench_llamacpp_32b import CoResidencyMonitor
from benchmarks.bench_moe_phase6_final import collect_pld_chains_p6
from core.chat_engine import _LiveStreamPrinter, _generate_moe_turn, _sample_next_token
from core.lazy_moe_engine import LazyMoEEngine
from core.lazy_streamer_v3 import LazyStreamEngineV3
from scripts.pack_slabs import align_up
from core.profiles import (
    DenseProfilePlan,
    MoEProfilePlan,
    detect_slab_architecture,
    get_hardware_snapshot,
    resolve_dense_profile_plan,
    resolve_moe_profile_plan,
)

LAYER_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
LAYER_EXPERT_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)$")


def _load_keys_from_shards(
    model_dir: Path, shard_to_keys: dict[str, list[str]]
) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for shard_name, keys in shard_to_keys.items():
        with safe_open(str(model_dir / shard_name), framework="pt", device="cpu") as f:
            for k in keys:
                tensors[k] = f.get_tensor(k).clone()
    return tensors


def _resolve_source_model_dir(model_arg: str) -> Path:
    p = Path(model_arg)
    if p.exists():
        return p.resolve()
    from huggingface_hub import snapshot_download

    print(f"[pack] Local path not found; resolving via HuggingFace Hub: {model_arg}")
    local = snapshot_download(repo_id=model_arg)
    return Path(local).resolve()


def _validate_bnb_4bit_config(config: dict[str, Any]) -> None:
    qcfg = config.get("quantization_config") or {}
    qmethod = str(qcfg.get("quant_method", "")).lower()
    is_4bit = bool(qcfg.get("load_in_4bit") or qcfg.get("_load_in_4bit"))
    qtype = str(qcfg.get("bnb_4bit_quant_type", "")).lower()
    if qmethod != "bitsandbytes" or not is_4bit:
        raise ValueError(
            "Unsupported quantization format. Direct-NVMe slab packing requires a uniform "
            "bitsandbytes 4-bit NF4 checkpoint (quant_method='bitsandbytes', load_in_4bit=True). "
            f"Got quant_method={qmethod!r}, load_in_4bit={is_4bit!r}, quant_type={qtype!r}."
        )
    if qtype and qtype != "nf4":
        raise ValueError(
            f"Unsupported bnb_4bit_quant_type={qtype!r}. Only uniform 'nf4' double-quantized layers are supported."
        )
    # Reject Unsloth dynamic / mixed-precision skip lists beyond embed/lm_head/vision projectors
    skip_mods = set(qcfg.get("llm_int8_skip_modules") or [])
    non_io_skips = [
        m
        for m in skip_mods
        if any(tok in m for tok in ("layers.", "self_attn", "mlp.", "experts"))
    ]
    if non_io_skips:
        raise ValueError(
            "Checkpoint contains mixed-precision per-layer overrides in llm_int8_skip_modules: "
            f"{non_io_skips}. Only uniform bnb-4bit checkpoints are supported."
        )


def _pack_dense(
    model_dir: Path,
    out_dir: Path,
    config: dict[str, Any],
    weight_map: dict[str, str],
    embed_shards: dict[str, list[str]],
    layer_shards: dict[int, dict[str, list[str]]],
) -> None:
    all_keys = set(weight_map.keys())
    num_layers = len(layer_shards)
    if sorted(layer_shards.keys()) != list(range(num_layers)) or num_layers == 0:
        raise ValueError(f"Non-contiguous or empty layer indices: {sorted(layer_shards.keys())}")

    accounted_keys: set[str] = set()
    embed_tensors = _load_keys_from_shards(model_dir, embed_shards)
    accounted_keys.update(embed_tensors.keys())
    embed_out_path = out_dir / "embed_and_norm.safetensors"
    save_file(embed_tensors, str(embed_out_path))
    del embed_tensors

    layer0_tensors = _load_keys_from_shards(model_dir, layer_shards[0])
    template_layer_path = out_dir / "layer_00.safetensors"
    save_file(layer0_tensors, str(template_layer_path))

    # Dynamically discover quantized linears & norm weights in layer 0
    l0_prefix = "model.layers.0."
    l0_suffixes = {
        k[len(l0_prefix) :] for k in layer0_tensors if k.startswith(l0_prefix)
    }
    linear_subs = sorted(
        s[: -len(".weight.quant_state.bitsandbytes__nf4")]
        for s in l0_suffixes
        if s.endswith(".weight.quant_state.bitsandbytes__nf4")
    )
    if not linear_subs:
        raise ValueError(
            "Layer 0 has no '.weight.quant_state.bitsandbytes__nf4' metadata tensors; "
            "cannot pack non-NF4 dense checkpoint."
        )

    norm_subs = sorted(
        s[: -len(".weight")]
        for s in l0_suffixes
        if s.endswith(".weight")
        and f"{s}.quant_state.bitsandbytes__nf4" not in l0_suffixes
    )
    canonical_suffixes: list[str] = [f"{sub}.weight" for sub in norm_subs]
    for sub in linear_subs:
        for req in (f"{sub}.weight", f"{sub}.weight.absmax", f"{sub}.weight.nested_absmax"):
            if req not in l0_suffixes:
                raise ValueError(
                    f"Layer 0 linear '{sub}' is missing double-quant tensor '{req}'."
                )
            canonical_suffixes.append(req)

    tensor_layout: list[dict[str, object]] = []
    cur_offset = 0
    for suf in canonical_suffixes:
        t = layer0_tensors[l0_prefix + suf].contiguous()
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

    ref_maps: dict[str, torch.Tensor] = {}
    for sub in linear_subs:
        for map_suf in ("quant_map", "nested_quant_map"):
            ref_maps[f"{sub}.weight.{map_suf}"] = layer0_tensors[
                f"{l0_prefix}{sub}.weight.{map_suf}"
            ].clone()
    del layer0_tensors
    gc.collect()

    ref_specs = {
        str(e["suffix"]): (tuple(e["shape"]), str(e["dtype"]))  # type: ignore[arg-type]
        for e in tensor_layout
    }

    layer_offsets: list[dict[str, float]] = []
    total_slab_bytes = 0
    for layer_idx in range(num_layers):
        prefix = f"model.layers.{layer_idx}."
        lt = _load_keys_from_shards(model_dir, layer_shards[layer_idx])
        accounted_keys.update(lt.keys())

        for map_key_suf, ref_t in ref_maps.items():
            cur_t = lt.get(prefix + map_key_suf)
            if cur_t is None or cur_t.shape != ref_t.shape or cur_t.dtype != ref_t.dtype or not torch.equal(cur_t, ref_t):
                raise RuntimeError(
                    f"Non-uniform quantization map at layer {layer_idx}: {prefix}{map_key_suf}"
                )

        slab_buf = bytearray(slab_bytes)
        for entry in tensor_layout:
            suf = str(entry["suffix"])
            off = int(entry["offset"])  # type: ignore[arg-type]
            nbytes = int(entry["nbytes"])  # type: ignore[arg-type]
            if (prefix + suf) not in lt:
                raise RuntimeError(f"Missing expected tensor {prefix}{suf} at layer {layer_idx}")
            t = lt[prefix + suf].contiguous()
            exp_shape, exp_dtype = ref_specs[suf]
            if tuple(t.shape) != exp_shape or str(t.dtype) != exp_dtype:
                raise RuntimeError(
                    f"Non-uniform layer {layer_idx} {suf}: got {(tuple(t.shape), str(t.dtype))}, "
                    f"expected {(exp_shape, exp_dtype)}"
                )
            raw = t.view(torch.uint8).numpy().tobytes()
            slab_buf[off : off + nbytes] = raw

        offsets_i: dict[str, float] = {}
        for sub in linear_subs:
            qs_raw = bytes(
                lt[f"{prefix}{sub}.weight.quant_state.bitsandbytes__nf4"].tolist()
            ).decode("utf-8")
            offsets_i[sub] = float(json.loads(qs_raw).get("nested_offset", 0.0))

        (out_dir / f"layer_{layer_idx:02d}.slab").write_bytes(slab_buf)
        total_slab_bytes += len(slab_buf)
        layer_offsets.append(offsets_i)
        del slab_buf, lt
        if (layer_idx + 1) % 8 == 0 or layer_idx == num_layers - 1:
            print(f"  [Dense Pack] layer {layer_idx:02d}/{num_layers - 1} ({slab_bytes / (1024 ** 2):.2f} MiB)")

    if accounted_keys != all_keys:
        raise RuntimeError(
            f"Key accounting mismatch: accounted={len(accounted_keys)} vs total={len(all_keys)}"
        )

    manifest = {
        "architecture_type": "dense",
        "model_type": str(config.get("model_type", "unknown")),
        "architectures": config.get("architectures", []),
        "num_layers": num_layers,
        "slab_bytes": slab_bytes,
        "layer_slab_bytes": slab_bytes,
        "alignment_tensor_bytes": 256,
        "alignment_slab_bytes": 4096,
        "rmsnorm_submodules": norm_subs,
        "linear_submodules": linear_subs,
        "source_model_dir": str(model_dir),
        "embed_and_norm_file": str(embed_out_path.resolve()),
        "template_layer_file": str(template_layer_path.resolve()),
        "tensor_layout": tensor_layout,
        "layer_offsets": layer_offsets,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    free_gib = shutil.disk_usage(out_dir).free / (1024 ** 3)
    print(
        f"[pack] Dense pack complete: {num_layers} layers x {slab_bytes / (1024 ** 2):.2f} MiB = "
        f"{total_slab_bytes / (1024 ** 3):.2f} GiB | Free disk: {free_gib:.2f} GiB"
    )


def _pack_moe(
    model_dir: Path,
    out_dir: Path,
    config: dict[str, Any],
    weight_map: dict[str, str],
) -> None:
    num_layers = int(config["num_hidden_layers"])
    num_experts = int(config.get("num_experts") or config.get("num_local_experts"))
    all_keys = set(weight_map.keys())

    embed_shards: dict[str, list[str]] = defaultdict(list)
    nonexpert_layer_shards: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    expert_layer_shards: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))

    for key, shard_name in weight_map.items():
        me = LAYER_EXPERT_KEY_RE.match(key)
        if me:
            expert_layer_shards[int(me.group(1))][shard_name].append(key)
        else:
            ml = LAYER_KEY_RE.match(key)
            if ml:
                nonexpert_layer_shards[int(ml.group(1))][shard_name].append(key)
            else:
                embed_shards[shard_name].append(key)

    if len(expert_layer_shards) != num_layers:
        raise ValueError(
            "MoE checkpoint does not contain per-expert tensors for all layers "
            "(fused 3D expert weights are unsupported)."
        )

    accounted_keys: set[str] = set()
    embed_tensors = _load_keys_from_shards(model_dir, embed_shards)
    accounted_keys.update(embed_tensors.keys())
    embed_out_path = out_dir / "embed_and_norm.safetensors"
    save_file(embed_tensors, str(embed_out_path))
    del embed_tensors
    gc.collect()

    attn_router_tensors: dict[str, torch.Tensor] = {}
    for l_idx in range(num_layers):
        lt_nonexp = _load_keys_from_shards(model_dir, nonexpert_layer_shards[l_idx])
        accounted_keys.update(lt_nonexp.keys())
        attn_router_tensors.update(lt_nonexp)
        del lt_nonexp
    attn_out_path = out_dir / "attn_and_routers.safetensors"
    save_file(attn_router_tensors, str(attn_out_path))
    del attn_router_tensors
    gc.collect()

    l0_exp = _load_keys_from_shards(model_dir, expert_layer_shards[0])
    e0_prefix = "model.layers.0.mlp.experts.0."
    e0_template = {k: v for k, v in l0_exp.items() if k.startswith(e0_prefix)}
    template_out_path = out_dir / "expert_template.safetensors"
    save_file(e0_template, str(template_out_path))

    # Discover expert projection names (e.g. gate_proj/up_proj/down_proj)
    e0_sufs = {k[len(e0_prefix) :] for k in e0_template}
    detected_lin = [
        s[: -len(".weight.quant_state.bitsandbytes__nf4")]
        for s in e0_sufs
        if s.endswith(".weight.quant_state.bitsandbytes__nf4")
    ]
    preferred = [s for s in ("gate_proj", "up_proj", "down_proj") if s in detected_lin]
    expert_subs = preferred if len(preferred) == len(detected_lin) else sorted(detected_lin)
    if not expert_subs:
        raise ValueError("Expert 0 has no bitsandbytes__nf4 quant_state metadata.")

    canonical_expert_sufs = [
        f"{sub}.{ts}"
        for sub in expert_subs
        for ts in ("weight", "weight.absmax", "weight.nested_absmax")
    ]
    tensor_layout: list[dict[str, object]] = []
    cur_offset = 0
    for suf in canonical_expert_sufs:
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

    ref_maps = {
        f"{sub}.weight.{msuf}": e0_template[f"{e0_prefix}{sub}.weight.{msuf}"].clone()
        for sub in expert_subs
        for msuf in ("quant_map", "nested_quant_map")
    }
    ref_specs = {
        str(e["suffix"]): (tuple(e["shape"]), str(e["dtype"]))  # type: ignore[arg-type]
        for e in tensor_layout
    }
    del e0_template

    layer_slab_bytes = num_experts * expert_slab_bytes
    slab_buf = bytearray(layer_slab_bytes)
    layer_expert_offsets: list[list[list[float]]] = []
    total_slab_bytes = 0

    for l_idx in range(num_layers):
        lt_exp = l0_exp if l_idx == 0 else _load_keys_from_shards(model_dir, expert_layer_shards[l_idx])
        if l_idx == 0:
            l0_exp = {}
        accounted_keys.update(lt_exp.keys())
        layer_offs: list[list[float]] = []

        for e_idx in range(num_experts):
            ep = f"model.layers.{l_idx}.mlp.experts.{e_idx}."
            base_off = e_idx * expert_slab_bytes
            for msuf_key, ref_t in ref_maps.items():
                cur_t = lt_exp.get(ep + msuf_key)
                if cur_t is None or cur_t.shape != ref_t.shape or cur_t.dtype != ref_t.dtype or not torch.equal(cur_t, ref_t):
                    raise RuntimeError(f"Non-uniform expert quant_map at {ep}{msuf_key}")
            for entry in tensor_layout:
                suf = str(entry["suffix"])
                rel_off = int(entry["offset"])  # type: ignore[arg-type]
                nbytes = int(entry["nbytes"])  # type: ignore[arg-type]
                t = lt_exp[ep + suf].contiguous()
                exp_shape, exp_dtype = ref_specs[suf]
                if tuple(t.shape) != exp_shape or str(t.dtype) != exp_dtype:
                    raise RuntimeError(f"Shape/dtype mismatch at L{l_idx}.E{e_idx} {suf}")
                raw = t.view(torch.uint8).numpy().tobytes()
                slab_buf[base_off + rel_off : base_off + rel_off + nbytes] = raw
            exp_offs: list[float] = []
            for sub in expert_subs:
                qs_raw = bytes(
                    lt_exp[f"{ep}{sub}.weight.quant_state.bitsandbytes__nf4"].tolist()
                ).decode("utf-8")
                exp_offs.append(float(json.loads(qs_raw).get("nested_offset", 0.0)))
            layer_offs.append(exp_offs)

        (out_dir / f"layer_{l_idx:02d}.experts.slab").write_bytes(slab_buf)
        total_slab_bytes += len(slab_buf)
        layer_expert_offsets.append(layer_offs)
        del lt_exp
        gc.collect()
        if (l_idx + 1) % 8 == 0 or l_idx == num_layers - 1:
            print(f"  [MoE Pack] layer {l_idx:02d}/{num_layers - 1} ({layer_slab_bytes / (1024 ** 2):.2f} MiB)")

    if accounted_keys != all_keys:
        raise RuntimeError(
            f"Key accounting mismatch: accounted={len(accounted_keys)} vs total={len(all_keys)}"
        )

    manifest = {
        "architecture_type": "moe",
        "model_type": str(config.get("model_type", "unknown")),
        "architecture": (config.get("architectures") or ["Qwen3MoeForCausalLM"])[0],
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
        "expert_linear_submodules": expert_subs,
        "tensor_layout": tensor_layout,
        "layer_expert_offsets": layer_expert_offsets,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    free_gib = shutil.disk_usage(out_dir).free / (1024 ** 3)
    print(
        f"[pack] MoE pack complete: {num_layers} layers x {num_experts} experts = "
        f"{total_slab_bytes / (1024 ** 3):.2f} GiB | Free disk: {free_gib:.2f} GiB"
    )


def cmd_pack(args: argparse.Namespace) -> None:
    model_dir = _resolve_source_model_dir(args.model)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    config: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    _validate_bnb_4bit_config(config)

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single_sf = model_dir / "model.safetensors"
        if not single_sf.exists():
            raise FileNotFoundError(
                f"Neither model.safetensors.index.json nor model.safetensors found in {model_dir}"
            )
        with safe_open(str(single_sf), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}

    all_keys = list(weight_map.keys())
    has_fused_moe = any(
        ("experts.gate_up_proj" in k or "experts.w1" in k or "experts.down_proj" in k)
        and LAYER_EXPERT_KEY_RE.match(k) is None
        for k in all_keys
    )
    if has_fused_moe:
        raise ValueError(
            "Unsupported fused 3D MoE tensor layout detected (e.g., experts.gate_up_proj). "
            "Per-expert NF4 safetensors keys ('mlp.experts.<id>.{gate_proj,up_proj,down_proj}') are required."
        )

    has_per_expert = any(LAYER_EXPERT_KEY_RE.match(k) is not None for k in all_keys)
    model_type = str(config.get("model_type", "unknown"))
    if has_per_expert:
        print(f"[pack] Detected Per-Expert MoE architecture (model_type={model_type})")
        _pack_moe(model_dir, out_dir, config, weight_map)
    else:
        print(f"[pack] Detected Dense architecture (model_type={model_type})")
        embed_shards: dict[str, list[str]] = defaultdict(list)
        layer_shards: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for k, shard in weight_map.items():
            m = LAYER_KEY_RE.match(k)
            if m:
                layer_shards[int(m.group(1))][shard].append(k)
            else:
                embed_shards[shard].append(k)
        _pack_dense(model_dir, out_dir, config, weight_map, embed_shards, layer_shards)


def _resolve_runtime_paths_and_draft(
    slab_dir: Path,
    model_dir_arg: str | None,
    draft_arg: str | None,
) -> tuple[Path, Path | None]:
    manifest = json.loads((slab_dir / "manifest.json").read_text(encoding="utf-8"))
    model_dir = Path(model_dir_arg) if model_dir_arg else Path(str(manifest["source_model_dir"]))
    if not model_dir.exists():
        raise FileNotFoundError(f"Source model directory not found: {model_dir} (pass --model-dir)")

    if draft_arg is not None and draft_arg.lower() == "none":
        return model_dir, None
    if draft_arg is not None:
        return model_dir, Path(draft_arg)

    default_draft = Path(__file__).resolve().parent / "models" / "qwen3-0.6b-bnb-4bit"
    return model_dir, (default_draft if default_draft.exists() else None)


def _format_prompt_ids(tok: Any, messages: list[dict[str, str]]) -> list[int]:
    try:
        out = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )
        return out["input_ids"][0].tolist()
    except TypeError:
        out = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        return out[0].tolist() if isinstance(out, torch.Tensor) else out["input_ids"][0].tolist()


def _print_banner(arch: str, plan: DenseProfilePlan | MoEProfilePlan) -> None:
    if isinstance(plan, MoEProfilePlan):
        print(
            f"[Profile: {plan.profile} | GPU: {plan.total_vram_mb:.0f} MiB "
            f"({plan.free_vram_mb:.0f} MiB free) | Target: {plan.target_vram_mb:.0f} MiB | "
            f"MoE L1: {plan.vram_slots_per_layer} slots/layer ({plan.l1_vram_mb:.0f} MiB) | "
            f"lm_head_chunks={plan.lm_head_chunks}]"
        )
    else:
        print(
            f"[Profile: {plan.profile} | GPU: {plan.total_vram_mb:.0f} MiB "
            f"({plan.free_vram_mb:.0f} MiB free) | Target: {plan.target_vram_mb:.0f} MiB | "
            f"Dense Pinned: {plan.vram_pinned_layers}/{plan.num_layers} layers ({plan.pinned_vram_mb:.0f} MiB) | "
            f"K*={plan.k_star}, eb={plan.expand_batch}, lm_head_chunks={plan.lm_head_chunks}]"
        )


def _init_engine_for_run(
    args: argparse.Namespace,
) -> tuple[
    str,
    Any,
    LazyMoEEngine | None,
    LazyStreamEngineV3 | None,
    AutoModelForCausalLM | None,
    DenseProfilePlan | MoEProfilePlan,
]:
    slab_dir = Path(args.slab_dir).resolve()
    arch = detect_slab_architecture(slab_dir)
    model_dir, draft_dir = _resolve_runtime_paths_and_draft(
        slab_dir, args.model_dir, getattr(args, "draft_model", None)
    )
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    device = "cuda:0"
    vram_budget = getattr(args, "vram_budget_mb", None)

    if arch == "moe":
        moe_mode = getattr(args, "moe_mode", "champa")
        plan = resolve_moe_profile_plan(
            profile=args.profile,
            slab_dir=slab_dir,
            moe_mode=moe_mode,
            vram_budget_mb=vram_budget,
        )
        _print_banner(arch, plan)
        moe_engine = LazyMoEEngine(
            model_dir=model_dir,
            slab_dir=slab_dir,
            lm_head_chunks=plan.lm_head_chunks,
            vram_slots_per_layer=plan.vram_slots_per_layer,
            ram_slots_per_layer=0,
            cache_policy="lru",
            device=device,
        )
        draft_model = None
        if moe_mode == "champb" and draft_dir is not None:
            draft_model = AutoModelForCausalLM.from_pretrained(
                str(draft_dir), dtype=torch.bfloat16, device_map=device
            )
            draft_model.eval()
        return arch, tok, moe_engine, None, draft_model, plan

    has_draft = draft_dir is not None
    plan_d = resolve_dense_profile_plan(
        profile=args.profile,
        slab_dir=slab_dir,
        has_draft_model=has_draft,
        vram_budget_mb=vram_budget,
    )
    _print_banner(arch, plan_d)
    dense_engine = LazyStreamEngineV3(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=plan_d.lm_head_chunks,
        device=device,
        ram_cache_layers=0,
        vram_pinned_layers=plan_d.vram_pinned_layers,
    )
    draft_model = None
    if draft_dir is not None:
        draft_model = AutoModelForCausalLM.from_pretrained(
            str(draft_dir), dtype=torch.bfloat16, device_map=device
        )
        draft_model.eval()
    return arch, tok, None, dense_engine, draft_model, plan_d


def _run_dense_nospec(
    engine: LazyStreamEngineV3,
    tok: Any,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    stream_printer: _LiveStreamPrinter | None = None,
    device: str = "cuda:0",
) -> list[int]:
    eos_id = tok.eos_token_id
    cache = DynamicCache()
    out, _ = engine.forward_tokens(
        torch.tensor([prompt_ids], device=device, dtype=torch.long),
        cache,
        return_all_logits=False,
        return_argmax_only=(temperature <= 0.0),
    )
    cur = int(out[0, 0].item()) if temperature <= 0.0 else _sample_next_token(out[0, -1], temperature)
    gen = [cur]
    if stream_printer:
        stream_printer.push(gen)
    while len(gen) < max_new_tokens and cur != eos_id:
        out, _ = engine.forward_tokens(
            torch.tensor([[cur]], device=device, dtype=torch.long),
            cache,
            return_all_logits=False,
            return_argmax_only=(temperature <= 0.0),
        )
        cur = int(out[0, 0].item()) if temperature <= 0.0 else _sample_next_token(out[0, -1], temperature)
        gen.append(cur)
        if stream_printer:
            stream_printer.push(gen)
    del cache
    return gen


def cmd_chat(args: argparse.Namespace) -> None:
    arch, tok, moe_engine, dense_engine, draft_model, plan = _init_engine_for_run(args)
    temperature = 0.0 if args.mode == "greedy" else float(args.temp)
    max_tokens = int(args.max_tokens)
    moe_mode = getattr(args, "moe_mode", "champa")
    messages: list[dict[str, str]] = []

    print("Commands: /reset, /mode greedy, /mode stoch, /max <N>, /profile, /quit")
    try:
        while True:
            try:
                user_text = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text:
                continue
            if user_text == "/quit":
                break
            if user_text == "/profile":
                _print_banner(arch, plan)
                hw = get_hardware_snapshot()
                print(
                    f"[Host RAM: {hw.avail_ram_gb:.2f}/{hw.total_ram_gb:.2f} GiB free | "
                    f"GPU Free: {hw.free_vram_mb:.0f}/{hw.total_vram_mb:.0f} MiB]"
                )
                continue
            if user_text == "/reset":
                messages.clear()
                if moe_engine is not None:
                    moe_engine.reset_cache()
                gc.collect()
                torch.cuda.empty_cache()
                print("[Conversation & caches reset]")
                continue
            if user_text == "/mode greedy":
                temperature = 0.0
                print("[Mode: greedy (temp=0.0)]")
                continue
            if user_text == "/mode stoch":
                temperature = float(args.temp)
                print(f"[Mode: stochastic (temp={temperature})]")
                continue
            if user_text.startswith("/max "):
                try:
                    max_tokens = max(1, int(user_text.split(maxsplit=1)[1]))
                    print(f"[Max new tokens set to {max_tokens}]")
                except ValueError:
                    print("[Usage: /max <positive int>]")
                continue

            messages.append({"role": "user", "content": user_text})
            prompt_ids = _format_prompt_ids(tok, messages)

            print("Assistant> ", end="", flush=True)
            mon = CoResidencyMonitor(target_pid=os.getpid(), interval_s=0.2)
            mon.start()
            t0 = time.perf_counter()

            if moe_engine is not None:
                gen_ids = _generate_moe_turn(
                    engine=moe_engine,
                    draft_model=draft_model,
                    tok=tok,
                    prompt_ids=prompt_ids,
                    moe_mode=moe_mode,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    device="cuda:0",
                )
            else:
                assert dense_engine is not None and isinstance(plan, DenseProfilePlan)
                printer = _LiveStreamPrinter(tok)
                if draft_model is not None:
                    res_d = generate_adaptive_dijkstra_spec(
                        draft_model=draft_model,
                        target_engine=dense_engine,
                        prompt_ids=prompt_ids,
                        k_star=plan.k_star,
                        max_new_tokens=max_tokens,
                        expand_batch=plan.expand_batch,
                        branch_top_k=8,
                        max_depth=24,
                        use_pld=True,
                        temperature=temperature,
                        device="cuda:0",
                        on_sweep=lambda _idx, _new, all_toks, _ms: printer.push(all_toks),
                    )
                    gen_ids = list(res_d["generated_token_ids"])
                else:
                    gen_ids = _run_dense_nospec(
                        dense_engine, tok, prompt_ids, max_tokens, temperature, stream_printer=printer
                    )

            torch.cuda.synchronize(0)
            wall_s = time.perf_counter() - t0
            mon.stop()
            tel = mon.summarize(wall_s)

            reply_text = tok.decode(gen_ids, skip_special_tokens=True)
            messages.append({"role": "assistant", "content": reply_text})
            tok_s = len(gen_ids) / max(1e-6, wall_s)
            vram_mib = float(tel["vram_peak_mib"] or 0.0)
            vram_pct = 100.0 * vram_mib / max(1.0, plan.total_vram_mb)
            avail_gib = float(tel["avail_ram_floor_mib"] or (psutil.virtual_memory().available / (1024 ** 2))) / 1024.0
            pf_s = float(tel["page_faults_per_sec"] or 0.0)
            print(
                f"\n[Summary | {len(gen_ids)} tok | {tok_s:.3f} tok/s | "
                f"VRAM: {vram_mib:.0f} MiB ({vram_pct:.1f}%) | "
                f"Host Avail RAM: {avail_gib:.2f} GiB | Page Faults: {pf_s:.1f}/s]"
            )
    finally:
        if moe_engine is not None:
            moe_engine.close()
        if dense_engine is not None:
            dense_engine.close()


def cmd_bench(args: argparse.Namespace) -> None:
    arch, tok, moe_engine, dense_engine, draft_model, plan = _init_engine_for_run(args)
    prompt_text = args.prompt
    prompt_ids = _format_prompt_ids(tok, [{"role": "user", "content": prompt_text}])
    max_tokens = int(args.tokens)
    moe_mode = getattr(args, "moe_mode", "champa")

    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        mon = CoResidencyMonitor(target_pid=os.getpid(), interval_s=0.2)
        mon.start()
        t0 = time.perf_counter()

        if moe_engine is not None:
            gen_ids = _generate_moe_turn(
                engine=moe_engine,
                draft_model=draft_model,
                tok=tok,
                prompt_ids=prompt_ids,
                moe_mode=moe_mode,
                max_new_tokens=max_tokens,
                temperature=0.0,
                device="cuda:0",
            )
        else:
            assert dense_engine is not None and isinstance(plan, DenseProfilePlan)
            if draft_model is not None:
                res_d = generate_adaptive_dijkstra_spec(
                    draft_model=draft_model,
                    target_engine=dense_engine,
                    prompt_ids=prompt_ids,
                    k_star=plan.k_star,
                    max_new_tokens=max_tokens,
                    expand_batch=plan.expand_batch,
                    branch_top_k=8,
                    max_depth=24,
                    use_pld=True,
                    temperature=0.0,
                    device="cuda:0",
                )
                gen_ids = list(res_d["generated_token_ids"])
            else:
                gen_ids = _run_dense_nospec(dense_engine, tok, prompt_ids, max_tokens, 0.0)

        torch.cuda.synchronize(0)
        wall_s = time.perf_counter() - t0
        mon.stop()
        tel = mon.summarize(wall_s)

        tok_s = len(gen_ids) / max(1e-6, wall_s)
        vram_mib = float(tel["vram_peak_mib"] or 0.0)
        vram_pct = 100.0 * vram_mib / max(1.0, plan.total_vram_mb)
        pt_res = torch.cuda.max_memory_reserved(0) / (1024 ** 2)
        avail_mib = float(tel["avail_ram_floor_mib"] or 0.0)
        pf_s = float(tel["page_faults_per_sec"] or 0.0)

        print("\n| Metric | Value |")
        print("| --- | ---: |")
        print(f"| Architecture | {arch} |")
        print(f"| Profile | {plan.profile} |")
        print(f"| Generated Tokens | {len(gen_ids)} |")
        print(f"| Wall Time (s) | {wall_s:.2f} |")
        print(f"| Decode Throughput (tok/s) | {tok_s:.4f} |")
        print(f"| Live nvidia-smi Peak VRAM | {vram_mib:.0f} MiB ({vram_pct:.1f}%) |")
        print(f"| PyTorch Peak Reserved VRAM | {pt_res:.1f} MiB |")
        print(f"| Host Available RAM Floor | {avail_mib:.1f} MiB |")
        print(f"| Page Faults / sec | {pf_s:.1f} |")
    finally:
        if moe_engine is not None:
            moe_engine.close()
        if dense_engine is not None:
            dense_engine.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lazystream.py",
        description="Model-Agnostic Direct-NVMe 4-Bit Inference CLI (Dense & Per-Expert MoE)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser(
        "pack",
        help="Pack a uniform bnb-4bit HF model (local dir or HF repo ID) into 4096-aligned NVMe slabs",
    )
    p_pack.add_argument("model", help="Local model directory or HuggingFace repo ID")
    p_pack.add_argument("--out", required=True, help="Output slab directory")

    p_chat = sub.add_parser(
        "chat",
        help="Launch interactive multi-turn CLI chat from a packed slab directory",
    )
    p_chat.add_argument("slab_dir", help="Packed slab directory containing manifest.json")
    p_chat.add_argument("--model-dir", default=None, help="Optional override for source model config/tokenizer dir")
    p_chat.add_argument("--profile", choices=["eco", "balanced", "nitro"], default="eco", help="VRAM auto-sizing profile")
    p_chat.add_argument("--vram-budget-mb", type=float, default=None, help="Custom VRAM budget override in MiB")
    p_chat.add_argument("--moe-mode", choices=["champa", "champb"], default="champa", help="MoE decoding mode")
    p_chat.add_argument("--mode", choices=["greedy", "stoch"], default="greedy", help="Sampling mode")
    p_chat.add_argument("--temp", type=float, default=0.6, help="Temperature when --mode stoch is active")
    p_chat.add_argument("--max-tokens", type=int, default=256, help="Default max new tokens per turn")
    p_chat.add_argument("--draft-model", default=None, help="Draft model path (or 'none' to disable)")

    p_bench = sub.add_parser(
        "bench",
        help="Run a 1-prompt benchmark from a packed slab directory",
    )
    p_bench.add_argument("slab_dir", help="Packed slab directory containing manifest.json")
    p_bench.add_argument("--model-dir", default=None, help="Optional override for source model config/tokenizer dir")
    p_bench.add_argument("--profile", choices=["eco", "balanced", "nitro"], default="eco", help="VRAM auto-sizing profile")
    p_bench.add_argument("--vram-budget-mb", type=float, default=None, help="Custom VRAM budget override in MiB")
    p_bench.add_argument("--moe-mode", choices=["champa", "champb"], default="champa", help="MoE decoding mode")
    p_bench.add_argument("--tokens", type=int, default=64, help="New tokens to generate")
    p_bench.add_argument("--draft-model", default=None, help="Draft model path (or 'none' to disable)")
    p_bench.add_argument(
        "--prompt",
        default="Explain how multi-level page tables and TLBs work together in modern CPUs, and why huge pages reduce TLB misses.",
        help="Benchmark prompt text",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "pack":
        cmd_pack(args)
    elif args.command == "chat":
        cmd_chat(args)
    elif args.command == "bench":
        cmd_bench(args)


if __name__ == "__main__":
    main()
