"""Path B Phase 4 Step 2: Verify Zero-D2H Overlapped L1+L2 Cache Fix & EV-EBAT Losslessness."""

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
import statistics
import time
import traceback
from typing import Any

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
def run_no_spec(
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    max_new_tokens: int = 64,
    device: str = "cuda:0",
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    mon = CoResidencyMonitor(target_pid=os.getpid(), interval_s=0.2)
    mon.start()
    t0 = time.perf_counter()

    cache = DynamicCache()
    cur = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    generated: list[int] = []
    sweeps: list[dict[str, Any]] = []
    for _ in range(max_new_tokens):
        nxt, info = engine.forward_tokens(
            cur, cache, return_all_logits=False, return_argmax_only=True
        )
        generated.append(int(nxt[0, 0].item()))
        sweeps.append(info)
        cur = nxt

    torch.cuda.synchronize(0)
    wall_s = time.perf_counter() - t0
    mon.stop()
    tel = mon.summarize(wall_s)
    del cache

    n_sw = len(sweeps)
    tot_l1 = sum(int(s["l1_hits"]) for s in sweeps)
    tot_l2 = sum(int(s["l2_hits"]) for s in sweeps)
    tot_cold = sum(int(s["ssd_cold_reads"]) for s in sweeps)
    tot_acc = tot_l1 + tot_l2 + tot_cold

    res = {
        "generated_token_ids": generated,
        "wall_time_s": wall_s,
        "throughput_tok_s": max_new_tokens / wall_s,
        "l1_hit_rate_pct": (tot_l1 / tot_acc * 100.0) if tot_acc else 0.0,
        "l2_hit_rate_pct": (tot_l2 / tot_acc * 100.0) if tot_acc else 0.0,
        "mean_cold_ssd_experts_per_layer": tot_cold / (engine.num_hidden_layers * n_sw),
        "avg_attn_router_ms": statistics.mean(float(s["attn_router_ms"]) for s in sweeps),
        "avg_moe_l1_ms": statistics.mean(float(s["moe_l1_ms"]) for s in sweeps),
        "avg_moe_l2_ms": statistics.mean(float(s["moe_l2_ms"]) for s in sweeps),
        "avg_moe_ssd_ms": statistics.mean(float(s["moe_ssd_ms"]) for s in sweeps),
        "avg_moe_compute_ms": statistics.mean(float(s["moe_compute_ms"]) for s in sweeps),
        "avg_lm_head_ms": statistics.mean(float(s["lm_head_ms"]) for s in sweeps),
        **tel,
    }
    return res, wall_s, tel


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "models" / "qwen3-30b-a3b-bnb-4bit"
    slab_dir = base_dir / "slabs" / "qwen3-30b-a3b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    out_path = base_dir / "results" / "test_moe_phase4.json"
    device = "cuda:0"

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    prompts = [
        {
            "id": "p1_prose",
            "prompt": (
                "Explain how multi-level page tables and TLBs work together in modern CPUs, "
                "and why huge pages reduce TLB misses."
            ),
        },
        {
            "id": "p2_code",
            "prompt": (
                "Write a clean, well-typed Python implementation of an LRU cache with O(1) get "
                "and put using a doubly linked list and hash map. Output ONLY the Python code."
            ),
        },
    ]
    for p in prompts:
        p["prompt_ids"] = tok.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )["input_ids"][0].tolist()

    # 1. Compare No-Spec L1=3, L2=0 vs Zero-D2H Overlapped Inclusive L1=3, L2=16
    print("=== Step 2.1a: No-Spec (L1=3, L2=0) ===")
    eng_l1 = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_slots_per_layer=3,
        ram_slots_per_layer=0,
        device=device,
    )
    wc = DynamicCache()
    eng_l1.forward_tokens(
        torch.tensor([prompts[0]["prompt_ids"][:8]], device=device, dtype=torch.long),
        wc,
        return_all_logits=False,
        return_argmax_only=True,
    )
    del wc

    res_l1: dict[str, Any] = {}
    for p in prompts:
        pid = p["id"]
        eng_l1.reset_cache()
        r, _, _ = run_no_spec(eng_l1, p["prompt_ids"], max_new_tokens=64, device=device)  # type: ignore[arg-type]
        res_l1[pid] = r
        print(
            f"  [L1=3,L2=0 | {pid}] tok/s={r['throughput_tok_s']:.4f} | "
            f"L1={r['l1_hit_rate_pct']:.1f}% L2={r['l2_hit_rate_pct']:.1f}% | cold_e/L={r['mean_cold_ssd_experts_per_layer']:.2f} | "
            f"ms(ar/l1/l2/ssd/comp/lm)={r['avg_attn_router_ms']:.1f}/{r['avg_moe_l1_ms']:.1f}/"
            f"{r['avg_moe_l2_ms']:.1f}/{r['avg_moe_ssd_ms']:.1f}/{r['avg_moe_compute_ms']:.1f}/{r['avg_lm_head_ms']:.1f} | "
            f"vram={r['vram_peak_mib']:.0f} MiB ({r['vram_peak_pct_4096']:.2f}%) | avail={r['avail_ram_floor_mib']:.0f} MiB"
        )
    eng_l1.close()
    del eng_l1
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Step 2.1b: Zero-D2H Overlapped Inclusive (L1=3, L2=16) ===")
    eng_l12 = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_slots_per_layer=3,
        ram_slots_per_layer=16,
        min_free_ram_gib=2.2,
        device=device,
    )
    wc = DynamicCache()
    eng_l12.forward_tokens(
        torch.tensor([prompts[0]["prompt_ids"][:8]], device=device, dtype=torch.long),
        wc,
        return_all_logits=False,
        return_argmax_only=True,
    )
    del wc

    res_l12: dict[str, Any] = {}
    for p in prompts:
        pid = p["id"]
        eng_l12.reset_cache()
        r, _, _ = run_no_spec(eng_l12, p["prompt_ids"], max_new_tokens=64, device=device)  # type: ignore[arg-type]
        res_l12[pid] = r
        ex_m = sum(1 for a, b in zip(r["generated_token_ids"], res_l1[pid]["generated_token_ids"]) if a == b)
        r["exact_match_vs_l1"] = ex_m
        print(
            f"  [L1=3,L2=16 | {pid}] match={ex_m}/64 | tok/s={r['throughput_tok_s']:.4f} | "
            f"L1={r['l1_hit_rate_pct']:.1f}% L2={r['l2_hit_rate_pct']:.1f}% | cold_e/L={r['mean_cold_ssd_experts_per_layer']:.2f} | "
            f"ms(ar/l1/l2/ssd/comp/lm)={r['avg_attn_router_ms']:.1f}/{r['avg_moe_l1_ms']:.1f}/"
            f"{r['avg_moe_l2_ms']:.1f}/{r['avg_moe_ssd_ms']:.1f}/{r['avg_moe_compute_ms']:.1f}/{r['avg_lm_head_ms']:.1f} | "
            f"vram={r['vram_peak_mib']:.0f} MiB ({r['vram_peak_pct_4096']:.2f}%) | avail={r['avail_ram_floor_mib']:.0f} MiB"
        )

    assert res_l12["p1_prose"]["exact_match_vs_l1"] == 64, (
        f"p1_prose mismatch: {res_l12['p1_prose']['exact_match_vs_l1']}/64"
    )
    l12_faster_p1 = res_l12["p1_prose"]["throughput_tok_s"] > res_l1["p1_prose"]["throughput_tok_s"]
    l12_faster_p2 = res_l12["p2_code"]["throughput_tok_s"] > res_l1["p2_code"]["throughput_tok_s"]
    print(f"\n  L1+L2 faster than L1-only? p1_prose={l12_faster_p1}, p2_code={l12_faster_p2}")

    # 2. Lossless Equivalence Unit Test for EV-EBAT (ev_lambda=0.08, min_spine_nodes=2, max_cold_cap=24)
    print("\n=== Step 2.2: EV-EBAT Lossless Unit Test (ev_lambda=0.08, spine=2, max_cold_cap=24) ===")
    eng_l12.reset_cache()
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), dtype=torch.bfloat16, device_map="cuda:0"
    )
    draft_model.eval()

    prompt_t = torch.tensor([prompts[0]["prompt_ids"]], device=device, dtype=torch.long)  # type: ignore[arg-type]
    shed_cache = DynamicCache()
    draft_cache = DynamicCache()

    first_t, _ = eng_l12.forward_tokens(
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

    preds_shed_t, surviving_ids, layer_kv_orig_ids, info = eng_l12.forward_tokens_shedding(
        input_ids=torch.tensor([tree_tokens], device=device, dtype=torch.long),
        past_key_values=shed_cache,
        parents=parents,
        node_priorities=node_priorities,
        ev_lambda=0.08,
        node_probs=node_probs,
        min_spine_nodes=2,
        max_cold_cap=24,
        return_argmax_only=True,
    )
    preds_shed = preds_shed_t[0].tolist()
    surv_set = set(surviving_ids)

    print(f"  Original nodes: {len(tree_tokens)} -> Surviving Keep_47: {len(surviving_ids)}")
    print(f"  Surviving by layer [L0, L12, L24, L47]: {info['surviving_by_layer']}")
    print(f"  Free-riders kept across 48 layers: {info['free_riders_kept']}")
    print(f"  Keep_47 IDs: {surviving_ids}")

    assert 0 in surv_set, "Root 0 missing from surviving_ids"
    for u in surviving_ids:
        if u != 0:
            assert parents[u] in surv_set, f"Prefix-closure violated for {u}"

    old_to_new = {orig_u: new_i for new_i, orig_u in enumerate(surviving_ids)}
    sub_tokens = [tree_tokens[u] for u in surviving_ids]
    sub_parents = [-1 if u == 0 else old_to_new[parents[u]] for u in surviving_ids]

    unpruned_cache = DynamicCache()
    _ = eng_l12.forward_tokens(
        prompt_t, unpruned_cache, return_all_logits=False, return_argmax_only=True
    )
    sub_mask, sub_pos = build_tree_mask_and_pos_fast(
        sub_parents, old_len, device, torch.bfloat16
    )
    preds_unpruned_t, _ = eng_l12.forward_tokens(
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
        f"EV-EBAT subtree mismatch: {sub_matches}/{len(surviving_ids)}"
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
    compact_next_t, _ = eng_l12.forward_tokens(
        next_in, shed_cache, return_all_logits=False, return_argmax_only=True
    )
    compact_next = int(compact_next_t[0, 0].item())

    seq_cache = DynamicCache()
    _ = eng_l12.forward_tokens(prompt_t, seq_cache, return_all_logits=False, return_argmax_only=True)
    _ = eng_l12.forward_tokens(
        torch.tensor([[tree_tokens[idx] for idx in test_path]], device=device, dtype=torch.long),
        seq_cache,
        return_all_logits=False,
        return_argmax_only=True,
    )
    seq_next_t, _ = eng_l12.forward_tokens(
        next_in, seq_cache, return_all_logits=False, return_argmax_only=True
    )
    seq_next = int(seq_next_t[0, 0].item())
    print(
        f"  compact_moe_cache path={test_path}: compact_next={compact_next} vs seq_next={seq_next} "
        f"(match={compact_next == seq_next})"
    )
    assert compact_next == seq_next, f"Compaction mismatch: {compact_next} vs {seq_next}"

    ev_test_rec = {
        "orig_nodes": len(tree_tokens),
        "surviving_ids": surviving_ids,
        "surviving_count": len(surviving_ids),
        "surviving_by_layer": info["surviving_by_layer"],
        "free_riders_kept": info["free_riders_kept"],
        "subtree_argmax_match": sub_matches,
        "subtree_argmax_total": len(surviving_ids),
        "tested_compaction_path": test_path,
        "compact_next_token": compact_next,
        "seq_next_token": seq_next,
        "kv_compaction_match": compact_next == seq_next,
    }
    out_path.write_text(
        json.dumps(
            {
                "l1_only": res_l1,
                "zero_d2h_l1_l2": res_l12,
                "l12_faster_p1": l12_faster_p1,
                "l12_faster_p2": l12_faster_p2,
                "ev_ebat_unit_test": ev_test_rec,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    del draft_model, draft_cache, shed_cache, unpruned_cache, seq_cache
    eng_l12.close()
    del eng_l12
    gc.collect()
    torch.cuda.empty_cache()
    print("\nSTEP 2 VERIFICATION COMPLETE!")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
