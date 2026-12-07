"""Path B Phase 3 Step 2: Strict Lossless Unit Test for EBAT Mid-Sweep Branch Shedding."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import gc
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from lazy_moe_engine import (
    LazyMoEEngine,
    build_tree_mask_and_pos_fast,
    compact_moe_cache,
)

TREE32_WIDTHS = [4, 7, 8, 7, 5]


@torch.no_grad()
def draft_tree_with_scores(
    draft_model: AutoModelForCausalLM,
    draft_cache: DynamicCache,
    cur_tok: int,
    old_len: int,
    widths: list[int],
    top_b: int = 8,
    device: str = "cuda:0",
) -> tuple[list[int], list[int], list[float], int]:
    """Build priority-frontier tree returning (tokens, parents, cum_logps, num_cached)."""
    tree_tokens: list[int] = [cur_tok]
    parents: list[int] = [-1]
    depths: list[int] = [0]
    cum_logps: list[float] = [0.0]

    root_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
    root_pos = torch.tensor([[old_len]], device=device, dtype=torch.long)
    out = draft_model(
        input_ids=root_in,
        position_ids=root_pos,
        past_key_values=draft_cache,
        use_cache=True,
    )
    frontier_indices = [0]
    frontier_logits = out.logits[0]
    num_cached_in_draft = 1

    num_levels = len(widths)
    for lvl_idx, w in enumerate(widths):
        per_node_k = max(top_b, w) if len(frontier_indices) == 1 else top_b
        log_probs = torch.log_softmax(frontier_logits.float(), dim=-1)

        candidates: list[tuple[float, int, int]] = []
        for local_i, u in enumerate(frontier_indices):
            top_lps, top_ids = torch.topk(log_probs[local_i], k=per_node_k)
            base_lp = cum_logps[u]
            for r in range(per_node_k):
                candidates.append(
                    (base_lp + float(top_lps[r].item()), u, int(top_ids[r].item()))
                )

        candidates.sort(key=lambda x: x[0], reverse=True)
        chosen = candidates[:w]

        new_indices: list[int] = []
        for score, p_idx, tok_id in chosen:
            new_idx = len(tree_tokens)
            tree_tokens.append(tok_id)
            parents.append(p_idx)
            depths.append(depths[p_idx] + 1)
            cum_logps.append(score)
            new_indices.append(new_idx)

        if lvl_idx + 1 < num_levels and new_indices:
            total_kv_len = old_len + num_cached_in_draft + len(new_indices)
            b_len = len(new_indices)
            b_mask = torch.full(
                (1, 1, b_len, total_kv_len),
                torch.finfo(torch.bfloat16).min,
                device=device,
                dtype=torch.bfloat16,
            )
            if old_len > 0:
                b_mask[:, :, :, :old_len] = 0.0
            for r, n_idx in enumerate(new_indices):
                u = n_idx
                while u != -1:
                    b_mask[0, 0, r, old_len + u] = 0.0
                    u = parents[u]
            b_ids = torch.tensor(
                [[tree_tokens[idx] for idx in new_indices]],
                device=device,
                dtype=torch.long,
            )
            b_pos = torch.tensor(
                [[old_len + depths[idx] for idx in new_indices]],
                device=device,
                dtype=torch.long,
            )
            out = draft_model(
                input_ids=b_ids,
                attention_mask=b_mask,
                position_ids=b_pos,
                past_key_values=draft_cache,
                use_cache=True,
            )
            frontier_logits = out.logits[0]
            num_cached_in_draft += b_len
            frontier_indices = new_indices

    return tree_tokens, parents, cum_logps, num_cached_in_draft


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "models" / "qwen3-30b-a3b-bnb-4bit"
    slab_dir = base_dir / "slabs" / "qwen3-30b-a3b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    out_path = base_dir / "results" / "test_moe_shedding.json"
    device = "cuda:0"

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    prompt_text = (
        "Explain how multi-level page tables and TLBs work together in modern CPUs, "
        "and why huge pages reduce TLB misses."
    )
    prompt_ids: list[int] = tok.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )["input_ids"][0].tolist()

    engine = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_slots_per_layer=3,
        ram_slots_per_layer=16,
        device=device,
    )
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), dtype=torch.bfloat16, device_map="cuda:0"
    )
    draft_model.eval()

    prompt_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    shed_cache = DynamicCache()
    draft_cache = DynamicCache()

    first_t, _ = engine.forward_tokens(
        prompt_t, shed_cache, return_all_logits=False, return_argmax_only=True
    )
    first_tok = int(first_t[0, 0].item())
    draft_model(input_ids=prompt_t, past_key_values=draft_cache, use_cache=True)
    old_len = shed_cache.get_seq_length()

    tree_tokens, parents, cum_logps, _ = draft_tree_with_scores(
        draft_model,
        draft_cache,
        cur_tok=first_tok,
        old_len=old_len,
        widths=TREE32_WIDTHS,
        top_b=8,
        device=device,
    )
    assert len(tree_tokens) == 32, f"Expected 32 tree nodes, got {len(tree_tokens)}"
    node_priorities = [float("inf")] + cum_logps[1:]

    # Test 1: Run forward_tokens_shedding
    preds_shed_t, surviving_ids, layer_kv_orig_ids, info = engine.forward_tokens_shedding(
        input_ids=torch.tensor([tree_tokens], device=device, dtype=torch.long),
        past_key_values=shed_cache,
        parents=parents,
        node_priorities=node_priorities,
        cold_budget_per_layer=14,
        min_spine_nodes=3,
        return_argmax_only=True,
    )
    preds_shed = preds_shed_t[0].tolist()
    surv_set = set(surviving_ids)

    print("=== Test 2a: Structural & Pruning Checks ===")
    print(f"  Original nodes: {len(tree_tokens)} -> Surviving Keep_47: {len(surviving_ids)}")
    print(f"  Surviving by layer [L0, L12, L24, L47]: {info['surviving_by_layer']}")
    print(f"  Free-riders kept across 48 layers: {info['free_riders_kept']}")
    print(f"  Keep_47 IDs: {surviving_ids}")

    assert len(surviving_ids) < 32, f"Expected pruning < 32, got {len(surviving_ids)}"
    assert 0 in surv_set, "Root 0 missing from surviving_ids"
    for u in surviving_ids:
        if u != 0:
            assert parents[u] in surv_set, f"Prefix-closure violated for {u} (parent {parents[u]})"

    # Test 2: Extract exact pruned subtree and run unpruned forward_tokens
    old_to_new = {orig_u: new_i for new_i, orig_u in enumerate(surviving_ids)}
    sub_tokens = [tree_tokens[u] for u in surviving_ids]
    sub_parents = [-1 if u == 0 else old_to_new[parents[u]] for u in surviving_ids]

    unpruned_cache = DynamicCache()
    _ = engine.forward_tokens(
        prompt_t, unpruned_cache, return_all_logits=False, return_argmax_only=True
    )
    sub_mask, sub_pos = build_tree_mask_and_pos_fast(
        sub_parents, old_len, device, torch.bfloat16
    )
    preds_unpruned_t, _ = engine.forward_tokens(
        torch.tensor([sub_tokens], device=device, dtype=torch.long),
        unpruned_cache,
        attention_mask=sub_mask,
        position_ids=sub_pos,
        return_all_logits=True,
        return_argmax_only=True,
    )
    preds_unpruned = preds_unpruned_t[0].tolist()

    matches = sum(1 for a, b in zip(preds_shed, preds_unpruned) if int(a) == int(b))
    print("\n=== Test 2b: Lossless Subtree Equivalence ===")
    print(f"  preds_shed vs unpruned subtree argmax: {matches}/{len(surviving_ids)}")
    assert matches == len(surviving_ids), (
        f"Shedding output mismatch vs unpruned subtree: {matches}/{len(surviving_ids)}\n"
        f"  shed={preds_shed}\n  unpruned={preds_unpruned}"
    )

    # Test 3: Compact shed_cache along multi-token accepted/surviving path + 1 decode step
    children_surv: dict[int, list[int]] = {u: [] for u in surviving_ids}
    for u in surviving_ids:
        if u != 0:
            children_surv[parents[u]].append(u)

    # Trace greedy accepted path on surviving subtree
    accepted_orig = [0]
    u = 0
    while True:
        pred = int(preds_shed[old_to_new[u]])
        matched_child = None
        for c in children_surv[u]:
            if tree_tokens[c] == pred:
                matched_child = c
                break
        if matched_child is not None:
            accepted_orig.append(matched_child)
            u = matched_child
        else:
            break

    # Guarantee multi-token path (at least 3 nodes) for KV-compaction stress test
    test_path = list(accepted_orig)
    cur = test_path[-1]
    while len(test_path) < 3 and children_surv[cur]:
        cur = max(children_surv[cur], key=lambda c: node_priorities[c])
        test_path.append(cur)
    assert len(test_path) >= 2, f"Expected multi-token surviving path, got {test_path}"

    compact_moe_cache(shed_cache, old_len, test_path, layer_kv_orig_ids)
    cont_tok = int(preds_shed[old_to_new[test_path[-1]]])
    next_in = torch.tensor([[cont_tok]], device=device, dtype=torch.long)
    compact_next_t, _ = engine.forward_tokens(
        next_in, shed_cache, return_all_logits=False, return_argmax_only=True
    )
    compact_next = int(compact_next_t[0, 0].item())

    # Compare against clean sequential decode of [prompt] -> [test_path tokens] -> [cont_tok]
    seq_cache = DynamicCache()
    _ = engine.forward_tokens(prompt_t, seq_cache, return_all_logits=False, return_argmax_only=True)
    path_toks_in = torch.tensor(
        [[tree_tokens[idx] for idx in test_path]], device=device, dtype=torch.long
    )
    _ = engine.forward_tokens(
        path_toks_in, seq_cache, return_all_logits=False, return_argmax_only=True
    )
    seq_next_t, _ = engine.forward_tokens(
        next_in, seq_cache, return_all_logits=False, return_argmax_only=True
    )
    seq_next = int(seq_next_t[0, 0].item())

    print("\n=== Test 2c: compact_moe_cache Multi-Token Next-Step Bit-Identity ===")
    print(f"  Greedy accepted orig IDs: {accepted_orig} | Tested multi-token path: {test_path}")
    print(f"  compact_next={compact_next} vs seq_next={seq_next} -> match={compact_next == seq_next}")
    assert compact_next == seq_next, (
        f"compact_moe_cache next-token mismatch: {compact_next} vs {seq_next}"
    )

    out_path.write_text(
        json.dumps(
            {
                "orig_nodes": len(tree_tokens),
                "surviving_ids": surviving_ids,
                "surviving_count": len(surviving_ids),
                "surviving_by_layer": info["surviving_by_layer"],
                "free_riders_kept": info["free_riders_kept"],
                "subtree_argmax_match": matches,
                "subtree_argmax_total": len(surviving_ids),
                "greedy_accepted_orig": accepted_orig,
                "tested_compaction_path": test_path,
                "compact_next_token": compact_next,
                "seq_next_token": seq_next,
                "kv_compaction_match": compact_next == seq_next,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    del shed_cache, unpruned_cache, seq_cache, draft_cache, draft_model
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()
    print("\nALL STEP 2 LOSSLESS SHEDDING UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
