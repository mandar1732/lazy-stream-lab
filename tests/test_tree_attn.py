"""Step 2 Unit Test: Tree Attention Mask, Position IDs, and KV Compaction on 0.6B & 8B."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

from lazy_streamer_v3 import LazyStreamEngineV3


def build_tree_mask_and_pos(
    parents: list[int],
    past_len: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = len(parents)
    assert m >= 1 and parents[0] == -1
    depths = [0] * m
    for i in range(1, m):
        assert 0 <= parents[i] < i, f"parents must be topological: {parents}"
        depths[i] = depths[parents[i]] + 1

    position_ids = torch.tensor(
        [[past_len + d for d in depths]], device=device, dtype=torch.long
    )
    mask = torch.full(
        (1, 1, m, past_len + m),
        torch.finfo(dtype).min,
        device=device,
        dtype=dtype,
    )
    if past_len > 0:
        mask[:, :, :, :past_len] = 0.0
    for i in range(m):
        u = i
        while u != -1:
            mask[0, 0, i, past_len + u] = 0.0
            u = parents[u]
    return mask, position_ids


def compact_cache(
    cache: DynamicCache,
    past_len: int,
    accepted_node_indices: list[int],
) -> None:
    if not cache.layers or cache.layers[0].keys is None:
        return
    dev = cache.layers[0].keys.device
    keep_idx = torch.tensor(
        list(range(past_len)) + [past_len + idx for idx in accepted_node_indices],
        device=dev,
        dtype=torch.long,
    )
    for layer in cache.layers:
        if layer.keys is not None:
            layer.keys = layer.keys.index_select(-2, keep_idx)
            layer.values = layer.values.index_select(-2, keep_idx)
    expected_len = past_len + len(accepted_node_indices)
    assert cache.get_seq_length() == expected_len, (
        f"compact_cache mismatch: expected {expected_len}, got {cache.get_seq_length()}"
    )


def get_path_to_root(parents: list[int], node_idx: int) -> list[int]:
    path: list[int] = []
    u = node_idx
    while u != -1:
        path.append(u)
        u = parents[u]
    path.reverse()
    return path


@torch.no_grad()
def verify_hf_model_tree(
    model: AutoModelForCausalLM,
    prompt_10: list[int],
    tree_tokens: list[int],
    parents: list[int],
    branch: list[int],
) -> tuple[float, bool, bool]:
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    past_len = len(prompt_10)

    # 1. Batched tree forward pass
    tree_cache = DynamicCache()
    prompt_t = torch.tensor([prompt_10], device=device, dtype=torch.long)
    _ = model(input_ids=prompt_t, past_key_values=tree_cache, use_cache=True)

    mask, pos_ids = build_tree_mask_and_pos(parents, past_len, device, dtype)
    tree_t = torch.tensor([tree_tokens], device=device, dtype=torch.long)
    tree_out = model(
        input_ids=tree_t,
        attention_mask=mask,
        position_ids=pos_ids,
        past_key_values=tree_cache,
        use_cache=True,
    )
    tree_logits = tree_out.logits[0]  # (7, vocab)

    # 2. Sequential forward pass along each root->node path
    max_abs_diff = 0.0
    mean_abs_diff = 0.0
    all_argmax_match = True
    for i in range(len(tree_tokens)):
        path = get_path_to_root(parents, i)
        path_toks = [tree_tokens[idx] for idx in path]
        seq_cache = DynamicCache()
        _ = model(input_ids=prompt_t, past_key_values=seq_cache, use_cache=True)
        seq_out = model(
            input_ids=torch.tensor([path_toks], device=device, dtype=torch.long),
            past_key_values=seq_cache,
            use_cache=True,
        )
        ref_logit = seq_out.logits[0, -1]
        abs_err = (tree_logits[i] - ref_logit).abs()
        diff = float(abs_err.max().item())
        mdiff = float(abs_err.mean().item())
        if diff > max_abs_diff:
            max_abs_diff = diff
        if mdiff > mean_abs_diff:
            mean_abs_diff = mdiff
        if int(tree_logits[i].argmax().item()) != int(ref_logit.argmax().item()):
            all_argmax_match = False
        del seq_cache

    assert all_argmax_match, "0.6B tree argmax mismatch vs sequential!"
    assert mean_abs_diff < 0.1 and max_abs_diff < 0.5, (
        f"0.6B tree diff too large: mean={mean_abs_diff}, max={max_abs_diff}"
    )

    # 3. Compact cache along branch [0, 2, 5] and verify next-token argmax
    compact_cache(tree_cache, past_len, branch)
    cont_tok = int(tree_logits[branch[-1]].argmax().item())
    next_tok_in = torch.tensor([[cont_tok]], device=device, dtype=torch.long)
    compact_next = int(
        model(input_ids=next_tok_in, past_key_values=tree_cache, use_cache=True)
        .logits[0, -1]
        .argmax()
        .item()
    )

    seq_branch_cache = DynamicCache()
    _ = model(input_ids=prompt_t, past_key_values=seq_branch_cache, use_cache=True)
    branch_toks = [tree_tokens[idx] for idx in branch]
    _ = model(
        input_ids=torch.tensor([branch_toks], device=device, dtype=torch.long),
        past_key_values=seq_branch_cache,
        use_cache=True,
    )
    seq_next = int(
        model(input_ids=next_tok_in, past_key_values=seq_branch_cache, use_cache=True)
        .logits[0, -1]
        .argmax()
        .item()
    )
    branch_next_match = compact_next == seq_next
    assert branch_next_match, f"0.6B compacted branch next-token mismatch: {compact_next} vs {seq_next}"

    del tree_cache, seq_branch_cache
    return max_abs_diff, mean_abs_diff, all_argmax_match, branch_next_match


@torch.no_grad()
def verify_v3_engine_tree(
    engine: LazyStreamEngineV3,
    prompt_10: list[int],
    tree_tokens: list[int],
    parents: list[int],
    branch: list[int],
) -> tuple[float, bool, bool]:
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    past_len = len(prompt_10)

    tree_cache = DynamicCache()
    prompt_t = torch.tensor([prompt_10], device=device, dtype=torch.long)
    _, _ = engine.forward_tokens(prompt_t, tree_cache, return_all_logits=False)

    mask, pos_ids = build_tree_mask_and_pos(parents, past_len, device, dtype)
    tree_t = torch.tensor([tree_tokens], device=device, dtype=torch.long)
    tree_logits_b, _ = engine.forward_tokens(
        tree_t,
        tree_cache,
        return_all_logits=True,
        attention_mask=mask,
        position_ids=pos_ids,
    )
    tree_logits = tree_logits_b[0]

    max_abs_diff = 0.0
    mean_abs_diff = 0.0
    all_argmax_match = True
    for i in range(len(tree_tokens)):
        path = get_path_to_root(parents, i)
        path_toks = [tree_tokens[idx] for idx in path]
        seq_cache = DynamicCache()
        _, _ = engine.forward_tokens(prompt_t, seq_cache, return_all_logits=False)
        seq_logits_b, _ = engine.forward_tokens(
            torch.tensor([path_toks], device=device, dtype=torch.long),
            seq_cache,
            return_all_logits=True,
        )
        ref_logit = seq_logits_b[0, -1]
        abs_err = (tree_logits[i] - ref_logit).abs()
        diff = float(abs_err.max().item())
        mdiff = float(abs_err.mean().item())
        if diff > max_abs_diff:
            max_abs_diff = diff
        if mdiff > mean_abs_diff:
            mean_abs_diff = mdiff
        if int(tree_logits[i].argmax().item()) != int(ref_logit.argmax().item()):
            all_argmax_match = False
        del seq_cache

    assert all_argmax_match, "8B EngineV3 tree argmax mismatch vs sequential!"
    assert mean_abs_diff < 0.1 and max_abs_diff < 0.5, (
        f"8B EngineV3 tree diff too large: mean={mean_abs_diff}, max={max_abs_diff}"
    )

    compact_cache(tree_cache, past_len, branch)
    cont_tok = int(tree_logits[branch[-1]].argmax().item())
    next_tok_in = torch.tensor([[cont_tok]], device=device, dtype=torch.long)
    compact_next = int(
        engine.forward_tokens(next_tok_in, tree_cache, return_all_logits=False)[0][0, -1]
        .argmax()
        .item()
    )

    seq_branch_cache = DynamicCache()
    _, _ = engine.forward_tokens(prompt_t, seq_branch_cache, return_all_logits=False)
    branch_toks = [tree_tokens[idx] for idx in branch]
    _, _ = engine.forward_tokens(
        torch.tensor([branch_toks], device=device, dtype=torch.long),
        seq_branch_cache,
        return_all_logits=False,
    )
    seq_next = int(
        engine.forward_tokens(next_tok_in, seq_branch_cache, return_all_logits=False)[0][0, -1]
        .argmax()
        .item()
    )
    branch_next_match = compact_next == seq_next
    assert branch_next_match, f"8B EngineV3 compacted branch next-token mismatch: {compact_next} vs {seq_next}"

    del tree_cache, seq_branch_cache
    return max_abs_diff, mean_abs_diff, all_argmax_match, branch_next_match


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    baseline_4b = json.loads((base_dir / "results" / "baseline_qwen3_4b.json").read_text(encoding="utf-8"))
    prompt_10 = baseline_4b["prompt_token_ids"][:10]
    parents = [-1, 0, 0, 1, 1, 2, 2]
    tree_tokens = [12, 3070, 4286, 4938, 1119, 8356, 7174]
    branch = [0, 2, 5]

    draft_model = AutoModelForCausalLM.from_pretrained(
        str(base_dir / "models" / "qwen3-0.6b-bnb-4bit"), device_map={"": 0}
    )
    draft_model.eval()
    d06_diff, d06_mdiff, d06_arg, d06_br = verify_hf_model_tree(
        draft_model, prompt_10, tree_tokens, parents, branch
    )
    print(
        f"[Qwen3-0.6B HF] PASS | 7/7 argmax match={d06_arg} | "
        f"max_abs_logit_diff={d06_diff:.6f} | mean_abs_logit_diff={d06_mdiff:.6f} | "
        f"compacted_branch_[0,2,5]_match={d06_br}"
    )
    del draft_model
    torch.cuda.empty_cache()

    engine_8b = LazyStreamEngineV3(
        model_dir=base_dir / "models" / "qwen3-8b-bnb-4bit",
        slab_dir=base_dir / "slabs" / "qwen3-8b",
        lm_head_chunks=8,
        device="cuda:0",
    )
    e8_diff, e8_mdiff, e8_arg, e8_br = verify_v3_engine_tree(
        engine_8b, prompt_10, tree_tokens, parents, branch
    )
    engine_8b.close()
    print(
        f"[Qwen3-8B LazyStreamEngineV3] PASS | 7/7 argmax match={e8_arg} | "
        f"max_abs_logit_diff={e8_diff:.6f} | mean_abs_logit_diff={e8_mdiff:.6f} | "
        f"compacted_branch_[0,2,5]_match={e8_br}"
    )


if __name__ == "__main__":
    main()
