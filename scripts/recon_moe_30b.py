"""Path B Phase 1 Step 1: Zero-Download Metadata Recon & transformers v5 Qwen3Moe Inspection."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import inspect
import json
import os
from pathlib import Path
import shutil
from typing import Any

os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import HfApi, hf_hub_download
from transformers.models.qwen3_moe import modeling_qwen3_moe


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    meta_dir = base_dir / "models" / "qwen3-30b-a3b-meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    out_path = base_dir / "results" / "recon_moe_30b.json"

    # 1. Disk space & redundant Path A file sizes (read-only)
    free_gib = shutil.disk_usage(base_dir).free / (1024 ** 3)
    gguf_32b = base_dir / "models" / "gguf" / "Qwen3-32B-Q4_K_M.gguf"
    gguf_32b_gib = gguf_32b.stat().st_size / (1024 ** 3) if gguf_32b.exists() else 0.0
    bnb_32b_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"
    bnb_32b_shards = sorted(bnb_32b_dir.glob("*.safetensors")) if bnb_32b_dir.exists() else []
    bnb_32b_gib = sum(p.stat().st_size for p in bnb_32b_shards) / (1024 ** 3)

    print(f"Drive C: free disk space: {free_gib:.2f} GiB")
    print(f"Redundant Path A sizes (kept intact):")
    print(f"  models\\gguf\\Qwen3-32B-Q4_K_M.gguf: {gguf_32b_gib:.3f} GiB")
    print(f"  models\\qwen3-32b-bnb-4bit\\*.safetensors ({len(bnb_32b_shards)} files): {bnb_32b_gib:.3f} GiB")

    # 2. Query HfApi() for candidate 4-bit repos
    api = HfApi()
    candidates = [
        "unsloth/Qwen3-30B-A3B-Instruct-2507-bnb-4bit",
        "unsloth/Qwen3-30B-A3B-bnb-4bit",
    ]
    chosen_repo: str | None = None
    repo_files: list[dict[str, object]] = []
    total_repo_bytes = 0

    for repo_id in candidates:
        try:
            info = api.repo_info(repo_id=repo_id, files_metadata=True)
            siblings = info.siblings or []
            print(f"\nFound repo: {repo_id} ({len(siblings)} files)")
            files_list: list[dict[str, object]] = []
            tot_b = 0
            for s in siblings:
                sz = int(getattr(s, "size", 0) or 0)
                tot_b += sz
                files_list.append({"rfilename": s.rfilename, "size_bytes": sz})
            chosen_repo = repo_id
            repo_files = files_list
            total_repo_bytes = tot_b
            break
        except Exception as exc:
            print(f"Repo unavailable {repo_id}: {exc}")

    assert chosen_repo is not None, "No candidate Qwen3-30B-A3B-bnb-4bit repo found!"
    print(f"Chosen repo: {chosen_repo} | Total size: {total_repo_bytes / (1024 ** 3):.3f} GiB")
    for rf in repo_files:
        sz_b = int(rf["size_bytes"])  # type: ignore[arg-type]
        print(f"  {rf['rfilename']}: {sz_b / (1024 ** 2):.2f} MiB ({sz_b / (1024 ** 3):.3f} GiB)")

    # 3. Download ONLY config.json and model.safetensors.index.json
    cfg_path = Path(
        hf_hub_download(repo_id=chosen_repo, filename="config.json", local_dir=str(meta_dir))
    )
    idx_path = Path(
        hf_hub_download(
            repo_id=chosen_repo, filename="model.safetensors.index.json", local_dir=str(meta_dir)
        )
    )
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    index = json.loads(idx_path.read_text(encoding="utf-8"))

    arch_fields = {
        "architectures": config.get("architectures"),
        "model_type": config.get("model_type"),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "hidden_size": config.get("hidden_size"),
        "num_attention_heads": config.get("num_attention_heads"),
        "num_key_value_heads": config.get("num_key_value_heads"),
        "head_dim": config.get("head_dim"),
        "num_experts": config.get("num_experts"),
        "num_experts_per_tok": config.get("num_experts_per_tok"),
        "moe_intermediate_size": config.get("moe_intermediate_size"),
        "intermediate_size": config.get("intermediate_size"),
        "tie_word_embeddings": config.get("tie_word_embeddings"),
        "norm_topk_prob": config.get("norm_topk_prob"),
        "quantization_config": config.get("quantization_config"),
    }
    print("\n=== config.json Architecture & Quantization ===")
    print(json.dumps(arch_fields, indent=2))

    weight_map: dict[str, str] = index["weight_map"]
    print(f"\nTotal keys in model.safetensors.index.json weight_map: {len(weight_map)}")

    l0_attn_keys = sorted(k for k in weight_map if k.startswith("model.layers.0.self_attn."))
    l0_norm_keys = sorted(
        k
        for k in weight_map
        if k.startswith("model.layers.0.")
        and "self_attn" not in k
        and "mlp" not in k
    )
    l0_router_keys = sorted(
        k for k in weight_map if k.startswith("model.layers.0.mlp.") and "experts" not in k
    )
    l0_e0_keys = sorted(
        k for k in weight_map if k.startswith("model.layers.0.mlp.experts.0.")
    )
    l0_fused_expert_keys = sorted(
        k
        for k in weight_map
        if k.startswith("model.layers.0.mlp.experts.")
        and not k.startswith("model.layers.0.mlp.experts.0.")
    )[:12]
    top_non_layer_keys = sorted(k for k in weight_map if not k.startswith("model.layers."))

    print("Top-level non-layer keys:", top_non_layer_keys)
    print("Layer 0 norms:", l0_norm_keys)
    print("Layer 0 self_attn:", l0_attn_keys)
    print("Layer 0 router/mlp non-expert:", l0_router_keys)
    print("Layer 0 expert 0:", l0_e0_keys)
    if not l0_e0_keys:
        print("Layer 0 sample expert keys:", l0_fused_expert_keys)

    num_layers = int(config.get("num_hidden_layers") or 0)
    num_experts = int(config.get("num_experts") or 0)
    num_experts_per_tok = int(config.get("num_experts_per_tok") or 0)

    expected_expert_suffixes = {
        "gate_proj.weight",
        "gate_proj.weight.absmax",
        "gate_proj.weight.nested_absmax",
        "gate_proj.weight.quant_map",
        "gate_proj.weight.nested_quant_map",
        "gate_proj.weight.quant_state.bitsandbytes__nf4",
        "up_proj.weight",
        "up_proj.weight.absmax",
        "up_proj.weight.nested_absmax",
        "up_proj.weight.quant_map",
        "up_proj.weight.nested_quant_map",
        "up_proj.weight.quant_state.bitsandbytes__nf4",
        "down_proj.weight",
        "down_proj.weight.absmax",
        "down_proj.weight.nested_absmax",
        "down_proj.weight.quant_map",
        "down_proj.weight.nested_quant_map",
        "down_proj.weight.quant_state.bitsandbytes__nf4",
    }

    import re
    expert_re = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)$")
    grouped: dict[tuple[int, int], set[str]] = {}
    for k in weight_map:
        m = expert_re.match(k)
        if m:
            grouped.setdefault((int(m.group(1)), int(m.group(2))), set()).add(m.group(3))

    all_experts_uniform = True
    mismatch_examples: list[str] = []
    suffix_sets_seen: set[tuple[str, ...]] = set()
    for l_idx in range(num_layers):
        for e_idx in range(num_experts):
            found = grouped.get((l_idx, e_idx), set())
            suffix_sets_seen.add(tuple(sorted(found)))
            if found != expected_expert_suffixes:
                all_experts_uniform = False
                if len(mismatch_examples) < 5:
                    mismatch_examples.append(
                        f"L{l_idx}.E{e_idx}: count={len(found)}, sample={sorted(found)[:4]}"
                    )
    print(f"Expert key uniformity across {num_layers}x{num_experts}={num_layers*num_experts}: {all_experts_uniform}")

    # 4. Inspect transformers 5.20.2 Qwen3Moe internals
    cls_list = [
        ("Qwen3MoeDecoderLayer", modeling_qwen3_moe.Qwen3MoeDecoderLayer),
        ("Qwen3MoeSparseMoeBlock", modeling_qwen3_moe.Qwen3MoeSparseMoeBlock),
        ("Qwen3MoeAttention", modeling_qwen3_moe.Qwen3MoeAttention),
    ]
    if hasattr(modeling_qwen3_moe, "Qwen3MoeExperts"):
        cls_list.append(("Qwen3MoeExperts", modeling_qwen3_moe.Qwen3MoeExperts))

    v5_info: dict[str, Any] = {}
    print("\n=== transformers v5 Qwen3Moe Internals ===")
    for cname, cls in cls_list:
        sig = str(inspect.signature(cls.forward))
        src = inspect.getsource(cls)
        v5_info[cname] = {"forward_signature": sig, "source_lines": len(src.splitlines()), "source": src}
        print(f"\n--- {cname}.forward{sig} ---")
        print(src)

    # Gate evaluation
    qcfg = config.get("quantization_config") or {}
    is_dynamic_skip = bool(qcfg.get("llm_int8_skip_modules")) and len(qcfg.get("llm_int8_skip_modules", [])) > 1
    gate_a = free_gib >= 55.0
    gate_b = all_experts_uniform and (qcfg.get("bnb_4bit_quant_type") == "nf4")
    gate_c = (num_experts == 128) and (num_experts_per_tok == 8)
    gate_pass = gate_a and gate_b and gate_c

    print("\n=== FORMAT GATE EVALUATION ===")
    print(f"  Gate A (free C: >= 55 GiB): {gate_a} ({free_gib:.2f} GiB)")
    print(f"  Gate B (uniform per-expert bnb NF4 keys): {gate_b} (is_dynamic_skip={is_dynamic_skip}, mismatches={mismatch_examples})")
    print(f"  Gate C (num_experts==128 & num_experts_per_tok==8): {gate_c} ({num_experts}, {num_experts_per_tok})")
    print(f"  OVERALL FORMAT GATE: {'PASS' if gate_pass else 'FAIL'}")

    payload = {
        "free_disk_gib": free_gib,
        "redundant_path_a_gib": {"gguf_32b": gguf_32b_gib, "bnb_32b_shards": bnb_32b_gib},
        "chosen_repo": chosen_repo,
        "total_repo_gib": total_repo_bytes / (1024 ** 3),
        "repo_files": repo_files,
        "arch_fields": arch_fields,
        "weight_map_count": len(weight_map),
        "top_non_layer_keys": top_non_layer_keys,
        "l0_norm_keys": l0_norm_keys,
        "l0_attn_keys": l0_attn_keys,
        "l0_router_keys": l0_router_keys,
        "l0_e0_keys": l0_e0_keys,
        "l0_fused_expert_sample": l0_fused_expert_keys,
        "all_experts_uniform": all_experts_uniform,
        "mismatch_examples": mismatch_examples,
        "gate": {"A": gate_a, "B": gate_b, "C": gate_c, "PASS": gate_pass},
        "v5_signatures": {k: v["forward_signature"] for k, v in v5_info.items()},
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved recon JSON: {out_path}")


if __name__ == "__main__":
    main()
