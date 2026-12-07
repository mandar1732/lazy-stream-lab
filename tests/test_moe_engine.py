"""Path B Phase 2 Step 3: Exact Numerical, LRU Bit-Identity, and 7-Node Tree Verification for LazyMoEEngine."""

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
from pathlib import Path
import time

from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeAttention,
    Qwen3MoeRMSNorm,
    Qwen3MoeRotaryEmbedding,
)

from lazy_moe_engine import LazyMoEEngine, _make_bnb_linear
from test_tree_attn import build_tree_mask_and_pos, compact_cache, get_path_to_root


@torch.no_grad()
def reference_layer0_forward(
    model_dir: Path, prompt_10: list[int], device: torch.device
) -> tuple[torch.Tensor, list[int]]:
    """Direct un-slabbed Layer-0 reference forward from raw HF shards."""
    config = AutoConfig.from_pretrained(str(model_dir))
    config._attn_implementation = "sdpa"
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]

    shard_keys: dict[str, list[str]] = defaultdict(list)
    for k, sh in weight_map.items():
        if k == "model.embed_tokens.weight" or k.startswith("model.layers.0."):
            shard_keys[sh].append(k)

    raw: dict[str, torch.Tensor] = {}
    for sh, keys in shard_keys.items():
        with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
            for k in keys:
                raw[k] = f.get_tensor(k).clone()

    hidden = raw["model.embed_tokens.weight"][prompt_10].unsqueeze(0).to(device)
    q_len = len(prompt_10)
    pos_ids = torch.arange(0, q_len, device=device, dtype=torch.long).unsqueeze(0)
    rotary = Qwen3MoeRotaryEmbedding(config=config).to(device)
    pos_emb = rotary(hidden, pos_ids)
    mask = torch.full((1, 1, q_len, q_len), torch.finfo(torch.bfloat16).min, device=device, dtype=torch.bfloat16)
    mask = torch.triu(mask, diagonal=1)

    p = "model.layers.0."
    h_dim = int(config.hidden_size)
    head_dim = int(getattr(config, "head_dim", h_dim // config.num_attention_heads))
    q_out = int(config.num_attention_heads) * head_dim
    kv_out = int(config.num_key_value_heads) * head_dim

    in_norm = Qwen3MoeRMSNorm(h_dim, eps=float(config.rms_norm_eps))
    in_norm.weight = nn.Parameter(raw[f"{p}input_layernorm.weight"].to(device), requires_grad=False)
    post_norm = Qwen3MoeRMSNorm(h_dim, eps=float(config.rms_norm_eps))
    post_norm.weight = nn.Parameter(raw[f"{p}post_attention_layernorm.weight"].to(device), requires_grad=False)

    with torch.device("meta"):
        attn = Qwen3MoeAttention(config, layer_idx=0)
    attn.q_norm.weight = nn.Parameter(raw[f"{p}self_attn.q_norm.weight"].to(device), requires_grad=False)
    attn.k_norm.weight = nn.Parameter(raw[f"{p}self_attn.k_norm.weight"].to(device), requires_grad=False)
    for sub, dims in (
        ("q_proj", (h_dim, q_out)),
        ("k_proj", (h_dim, kv_out)),
        ("v_proj", (h_dim, kv_out)),
        ("o_proj", (q_out, h_dim)),
    ):
        setattr(attn, sub, _make_bnb_linear(raw, f"{p}self_attn.{sub}.weight", *dims, device))
    attn.eval()

    router = _make_bnb_linear(raw, f"{p}mlp.gate.weight", h_dim, int(config.num_experts), device)
    router.eval()

    ref_cache = DynamicCache()
    res1 = hidden
    attn_out, _ = attn(
        hidden_states=in_norm(hidden),
        attention_mask=mask,
        position_ids=pos_ids,
        past_key_values=ref_cache,
        use_cache=True,
        position_embeddings=pos_emb,
    )
    hidden = res1 + attn_out

    res2 = hidden
    norm_h = post_norm(hidden).view(-1, h_dim)
    r_logits = router(norm_h)
    r_probs = F.softmax(r_logits, dtype=torch.float32, dim=-1)
    r_weights, r_indices = torch.topk(r_probs, int(config.num_experts_per_tok), dim=-1)
    r_weights = (r_weights / r_weights.sum(dim=-1, keepdim=True)).to(r_logits.dtype)

    expert_mask = F.one_hot(r_indices, num_classes=int(config.num_experts)).permute(2, 1, 0)
    active = sorted(torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().view(-1).tolist())

    moe_out = torch.zeros_like(norm_h)
    moe_inter = int(config.moe_intermediate_size)
    for e_id in active:
        ep = f"{p}mlp.experts.{e_id}."
        g = _make_bnb_linear(raw, f"{ep}gate_proj.weight", h_dim, moe_inter, device)
        u = _make_bnb_linear(raw, f"{ep}up_proj.weight", h_dim, moe_inter, device)
        d = _make_bnb_linear(raw, f"{ep}down_proj.weight", moe_inter, h_dim, device)
        top_k_pos, token_idx = torch.where(expert_mask[e_id])
        x_e = norm_h[token_idx]
        eo = d(F.silu(g(x_e)) * u(x_e)) * r_weights[token_idx, top_k_pos, None]
        moe_out.index_add_(0, token_idx, eo.to(moe_out.dtype))
        del g, u, d

    ref_out = res2 + moe_out.view(1, q_len, h_dim)
    del raw, ref_cache, attn, router
    torch.cuda.empty_cache()
    return ref_out, active


@torch.no_grad()
def greedy_16_tokens(engine: LazyMoEEngine, prompt_ids: list[int]) -> list[int]:
    c = DynamicCache()
    cur = torch.tensor([prompt_ids], device="cuda:0", dtype=torch.long)
    out_ids: list[int] = []
    for _ in range(16):
        nxt, _ = engine.forward_tokens(
            cur, c, return_all_logits=False, return_argmax_only=True
        )
        out_ids.append(int(nxt[0, 0].item()))
        cur = nxt
    del c
    return out_ids


@torch.no_grad()
def verify_7node_tree(engine: LazyMoEEngine, prompt_10: list[int]) -> tuple[float, float, int, bool]:
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    past_len = len(prompt_10)
    # Match the exact 7-node branching tree from test_tree_attn.py
    tree_tokens = [12, 3070, 4286, 4938, 1119, 8356, 7174]
    parents = [-1, 0, 0, 1, 1, 2, 2]
    branch = [0, 2, 5]

    tree_cache = DynamicCache()
    prompt_t = torch.tensor([prompt_10], device=device, dtype=torch.long)
    _, _ = engine.forward_tokens(prompt_t, tree_cache, return_all_logits=False)

    mask, pos_ids = build_tree_mask_and_pos(parents, past_len, device, dtype)
    tree_t = torch.tensor([tree_tokens], device=device, dtype=torch.long)
    tree_logits_b, _ = engine.forward_tokens(
        tree_t,
        tree_cache,
        attention_mask=mask,
        position_ids=pos_ids,
        return_all_logits=True,
    )
    tree_logits = tree_logits_b[0]

    max_abs_diff = 0.0
    mean_abs_diff = 0.0
    argmax_matches = 0
    for i in range(len(tree_tokens)):
        path = get_path_to_root(parents, i)
        path_toks = [tree_tokens[idx] for idx in path]
        seq_cache = DynamicCache()
        _, _ = engine.forward_tokens(prompt_t, seq_cache, return_all_logits=False)
        seq_logits, _ = engine.forward_tokens(
            torch.tensor([path_toks], device=device, dtype=torch.long),
            seq_cache,
            return_all_logits=True,
        )
        ref_logit = seq_logits[0, -1]
        abs_err = (tree_logits[i] - ref_logit).abs()
        max_abs_diff = max(max_abs_diff, float(abs_err.max().item()))
        mean_abs_diff = max(mean_abs_diff, float(abs_err.mean().item()))
        if int(tree_logits[i].argmax().item()) == int(ref_logit.argmax().item()):
            argmax_matches += 1
        del seq_cache

    assert argmax_matches == 7, f"7-node tree argmax mismatch: {argmax_matches}/7"

    compact_cache(tree_cache, past_len, branch)
    cont_tok = int(tree_logits[branch[-1]].argmax().item())
    next_in = torch.tensor([[cont_tok]], device=device, dtype=torch.long)
    compact_next_t, _ = engine.forward_tokens(
        next_in, tree_cache, return_all_logits=False, return_argmax_only=True
    )
    compact_next = int(compact_next_t[0, 0].item())

    seq_b_cache = DynamicCache()
    _, _ = engine.forward_tokens(prompt_t, seq_b_cache, return_all_logits=False)
    _, _ = engine.forward_tokens(
        torch.tensor([[tree_tokens[idx] for idx in branch]], device=device, dtype=torch.long),
        seq_b_cache,
        return_all_logits=False,
    )
    seq_next_t, _ = engine.forward_tokens(
        next_in, seq_b_cache, return_all_logits=False, return_argmax_only=True
    )
    seq_next = int(seq_next_t[0, 0].item())
    branch_match = compact_next == seq_next
    assert branch_match, f"Compacted branch mismatch: {compact_next} vs {seq_next}"

    del tree_cache, seq_b_cache
    return max_abs_diff, mean_abs_diff, argmax_matches, branch_match


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "models" / "qwen3-30b-a3b-bnb-4bit"
    slab_dir = base_dir / "slabs" / "qwen3-30b-a3b"
    out_path = base_dir / "results" / "test_moe_engine.json"

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    prompt_ids: list[int] = tok.apply_chat_template(
        [
            {
                "role": "user",
                "content": "Explain how multi-level page tables and TLBs work together in modern CPUs, and why huge pages reduce TLB misses.",
            }
        ],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )["input_ids"][0].tolist()
    prompt_10 = prompt_ids[:10]

    # Check 1: Reference Layer-0 vs LazyMoEEngine Layer-0
    print("=== Check 1: Layer-0 Numerical Reference ===")
    ref_l0, ref_experts = reference_layer0_forward(model_dir, prompt_10, torch.device("cuda:0"))
    gc.collect()
    torch.cuda.empty_cache()

    engine = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_cache_experts=128,
        device="cuda:0",
    )
    c0 = DynamicCache()
    _, info0 = engine.forward_tokens(
        torch.tensor([prompt_10], device="cuda:0", dtype=torch.long),
        c0,
        return_all_logits=False,
        return_argmax_only=True,
        debug_layer0_out=True,
    )
    eng_l0 = info0["layer0_hidden_out"]
    eng_experts = info0["layer0_active_experts"]
    l0_max_diff = float((eng_l0 - ref_l0).abs().max().item())
    l0_mean_diff = float((eng_l0 - ref_l0).abs().mean().item())
    experts_match = eng_experts == ref_experts
    print(
        f"  Active experts match: {experts_match} ({len(eng_experts)} experts) | "
        f"max_abs_diff={l0_max_diff:.6f} | mean_abs_diff={l0_mean_diff:.6f}"
    )
    assert experts_match, f"Expert IDs mismatch: {eng_experts} vs {ref_experts}"
    assert l0_max_diff < 1e-2, f"Layer-0 diff too high: {l0_max_diff}"
    del c0, ref_l0, eng_l0
    gc.collect()
    torch.cuda.empty_cache()

    # Check 2: VRAM LRU Cache Bit-Identity (cache=0 vs cache=128)
    print("\n=== Check 2: VRAM LRU Cache Bit-Identity (16 tokens) ===")
    engine.reset_cache()
    ids_c128 = greedy_16_tokens(engine, prompt_ids)
    engine.close()
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    engine0 = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_cache_experts=0,
        device="cuda:0",
    )
    ids_c0 = greedy_16_tokens(engine0, prompt_ids)
    lru_matches = sum(1 for a, b in zip(ids_c0, ids_c128) if a == b)
    print(f"  LRU=0 vs LRU=128 exact token match: {lru_matches}/16")
    print(f"  Decoded 16 tokens: {tok.decode(ids_c0, skip_special_tokens=True)!r}")
    assert ids_c0 == ids_c128, f"LRU bit-identity failed! c0={ids_c0} vs c128={ids_c128}"

    # Check 3: 7-Node Branching Tree & KV-Compaction Check
    print("\n=== Check 3: 7-Node Branching Tree & KV Compaction ===")
    max_t_diff, mean_t_diff, arg_matches, br_match = verify_7node_tree(engine0, prompt_10)
    print(
        f"  7-node tree argmax match: {arg_matches}/7 | compacted branch [0,2,5] match: {br_match} | "
        f"max_logit_diff={max_t_diff:.4f}, mean_logit_diff={mean_t_diff:.4f}"
    )
    engine0.close()

    out_path.write_text(
        json.dumps(
            {
                "layer0_experts_count": len(eng_experts),
                "layer0_experts_match": experts_match,
                "layer0_max_abs_diff": l0_max_diff,
                "layer0_mean_abs_diff": l0_mean_diff,
                "lru_16tok_match": lru_matches,
                "tree_7node_argmax_match": arg_matches,
                "tree_branch_compact_match": br_match,
                "tree_max_logit_diff": max_t_diff,
                "tree_mean_logit_diff": mean_t_diff,
                "decoded_16_sample": tok.decode(ids_c0, skip_special_tokens=True),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nALL STEP 3 VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
