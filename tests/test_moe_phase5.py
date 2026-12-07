"""Path B Phase 5 Step 2: Verify LFU-Probation (L1=8) & Subtree Sunk-Cost EV-EBAT."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import gc
import json
import math
import os
from pathlib import Path
import time
import traceback

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from bench_llamacpp_32b import CoResidencyMonitor
from lazy_moe_engine import (
    LazyMoEEngine,
    build_tree_mask_and_pos_fast,
    compact_moe_cache,
)
from test_moe_shedding import TREE32_WIDTHS, draft_tree_with_scores


@torch.no_grad()
def greedy_16(engine: LazyMoEEngine, prompt_ids: list[int], device: str = "cuda:0") -> list[int]:
    cache = DynamicCache()
    cur = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    out: list[int] = []
    for _ in range(16):
        nxt, _ = engine.forward_tokens(
            cur, cache, return_all_logits=False, return_argmax_only=True
        )
        out.append(int(nxt[0, 0].item()))
        cur = nxt
    del cache
    return out


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "models" / "qwen3-30b-a3b-bnb-4bit"
    slab_dir = base_dir / "slabs" / "qwen3-30b-a3b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    out_path = base_dir / "results" / "test_moe_phase5.json"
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

    # Check 1a: Run L1=8/layer LFU-Probation (16 greedy tokens + VRAM check)
    print("=== Check 1: L1=8/layer LFU-Probation vs L1=3/layer LRU (16 tokens) ===")
    gc.collect()
    torch.cuda.empty_cache()
    mon8 = CoResidencyMonitor(target_pid=os.getpid(), interval_s=0.2)
    mon8.start()
    t0 = time.perf_counter()
    eng8 = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_slots_per_layer=8,
        ram_slots_per_layer=0,
        cache_policy="lfu_probation",
        device=device,
    )
    ids_lfu8 = greedy_16(eng8, prompt_ids, device=device)
    torch.cuda.synchronize(0)
    wall8 = time.perf_counter() - t0
    mon8.stop()
    tel8 = mon8.summarize(wall8)
    print(
        f"  [L1=8 lfu_probation] smi_vram={tel8['vram_peak_mib']:.0f} MiB "
        f"({tel8['vram_peak_pct_4096']:.2f}%) | avail={tel8['avail_ram_floor_mib']:.0f} MiB | wall={wall8:.2f}s"
    )
    assert tel8["vram_peak_mib"] < 2048.0, f"L1=8 exceeded 2048 MiB VRAM: {tel8['vram_peak_mib']}"
    eng8.close()
    del eng8
    gc.collect()
    torch.cuda.empty_cache()

    # Check 1b & Check 2 on L1=3/layer LRU + 0.6B Draft Model
    eng3 = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_slots_per_layer=3,
        ram_slots_per_layer=0,
        cache_policy="lru",
        device=device,
    )
    ids_lru3 = greedy_16(eng3, prompt_ids, device=device)
    lfu_matches = sum(1 for a, b in zip(ids_lfu8, ids_lru3) if a == b)
    print(f"  Exact 16-token match (L1=8 lfu_probation vs L1=3 lru): {lfu_matches}/16")
    assert ids_lfu8 == ids_lru3, f"LFU-Probation token mismatch: {ids_lfu8} vs {ids_lru3}"

    print("\n=== Check 2: Subtree Sunk-Cost EV-EBAT Losslessness (ev_lambda=0.25, max_cold_cap=24) ===")
    eng3.reset_cache()
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), dtype=torch.bfloat16, device_map="cuda:0"
    )
    draft_model.eval()

    prompt_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    shed_cache = DynamicCache()
    draft_cache = DynamicCache()

    first_t, _ = eng3.forward_tokens(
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
    node_probs = [1.0] + [math.exp(lp) for lp in cum_logps[1:]]
    node_priorities = [float("inf")] + cum_logps[1:]

    preds_shed_t, surviving_ids, layer_kv_orig_ids, info = eng3.forward_tokens_shedding(
        input_ids=torch.tensor([tree_tokens], device=device, dtype=torch.long),
        past_key_values=shed_cache,
        parents=parents,
        node_priorities=node_priorities,
        ev_lambda=0.25,
        node_probs=node_probs,
        min_spine_nodes=2,
        max_cold_cap=24,
        subtree_ev=True,
        sunk_cost_decay=True,
        return_argmax_only=True,
    )
    preds_shed = preds_shed_t[0].tolist()
    surv_set = set(surviving_ids)
    print(f"  Original nodes: {len(tree_tokens)} -> Surviving Keep_47: {len(surviving_ids)}")
    print(f"  Surviving by layer [L0, L12, L24, L47]: {info['surviving_by_layer']}")
    print(f"  Free-riders kept: {info['free_riders_kept']} | Keep_47 IDs: {surviving_ids}")

    assert 0 in surv_set
    for u in surviving_ids:
        if u != 0:
            assert parents[u] in surv_set, f"Prefix-closure violated for {u}"

    old_to_new = {orig_u: new_i for new_i, orig_u in enumerate(surviving_ids)}
    sub_tokens = [tree_tokens[u] for u in surviving_ids]
    sub_parents = [-1 if u == 0 else old_to_new[parents[u]] for u in surviving_ids]

    unpruned_cache = DynamicCache()
    _ = eng3.forward_tokens(
        prompt_t, unpruned_cache, return_all_logits=False, return_argmax_only=True
    )
    sub_mask, sub_pos = build_tree_mask_and_pos_fast(
        sub_parents, old_len, device, torch.bfloat16
    )
    preds_unpruned_t, _ = eng3.forward_tokens(
        torch.tensor([sub_tokens], device=device, dtype=torch.long),
        unpruned_cache,
        attention_mask=sub_mask,
        position_ids=sub_pos,
        return_all_logits=True,
        return_argmax_only=True,
    )
    preds_unpruned = preds_unpruned_t[0].tolist()
    sub_matches = sum(1 for a, b in zip(preds_shed, preds_unpruned) if int(a) == int(b))
    print(f"  preds_shed vs unpruned subtree argmax: {sub_matches}/{len(surviving_ids)}")
    assert sub_matches == len(surviving_ids), (
        f"Subtree mismatch: {sub_matches}/{len(surviving_ids)}"
    )

    children_surv: dict[int, list[int]] = {u: [] for u in surviving_ids}
    for u in surviving_ids:
        if u != 0:
            children_surv[parents[u]].append(u)
    test_path = [0]
    u = 0
    while True:
        pred = int(preds_shed[old_to_new[u]])
        matched_child = None
        for c in children_surv[u]:
            if tree_tokens[c] == pred:
                matched_child = c
                break
        if matched_child is not None:
            test_path.append(matched_child)
            u = matched_child
        else:
            break
    while len(test_path) < 2 and children_surv[test_path[-1]]:
        nxt_c = max(children_surv[test_path[-1]], key=lambda c: node_probs[c])
        test_path.append(nxt_c)

    compact_moe_cache(shed_cache, old_len, test_path, layer_kv_orig_ids)
    cont_tok = int(preds_shed[old_to_new[test_path[-1]]])
    next_in = torch.tensor([[cont_tok]], device=device, dtype=torch.long)
    compact_next_t, _ = eng3.forward_tokens(
        next_in, shed_cache, return_all_logits=False, return_argmax_only=True
    )
    compact_next = int(compact_next_t[0, 0].item())

    seq_cache = DynamicCache()
    _ = eng3.forward_tokens(prompt_t, seq_cache, return_all_logits=False, return_argmax_only=True)
    _ = eng3.forward_tokens(
        torch.tensor([[tree_tokens[idx] for idx in test_path]], device=device, dtype=torch.long),
        seq_cache,
        return_all_logits=False,
        return_argmax_only=True,
    )
    seq_next_t, _ = eng3.forward_tokens(
        next_in, seq_cache, return_all_logits=False, return_argmax_only=True
    )
    seq_next = int(seq_next_t[0, 0].item())
    print(
        f"  compact_moe_cache path={test_path}: compact_next={compact_next} vs seq_next={seq_next} "
        f"(match={compact_next == seq_next})"
    )
    assert compact_next == seq_next, f"Compaction mismatch: {compact_next} vs {seq_next}"

    out_path.write_text(
        json.dumps(
            {
                "l1_8_lfu_vram_peak_mib": tel8["vram_peak_mib"],
                "l1_8_lfu_vram_peak_pct": tel8["vram_peak_pct_4096"],
                "l1_8_lfu_avail_ram_floor_mib": tel8["avail_ram_floor_mib"],
                "lfu8_vs_lru3_16tok_match": lfu_matches,
                "subtree_ev_orig_nodes": len(tree_tokens),
                "subtree_ev_surviving_ids": surviving_ids,
                "subtree_ev_surviving_by_layer": info["surviving_by_layer"],
                "subtree_ev_free_riders_kept": info["free_riders_kept"],
                "subtree_argmax_match": sub_matches,
                "subtree_argmax_total": len(surviving_ids),
                "tested_compaction_path": test_path,
                "compact_next_token": compact_next,
                "seq_next_token": seq_next,
                "kv_compaction_match": compact_next == seq_next,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    del draft_model, draft_cache, shed_cache, unpruned_cache, seq_cache
    eng3.close()
    del eng3
    gc.collect()
    torch.cuda.empty_cache()
    print("\nALL STEP 2 PHASE 5 VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
