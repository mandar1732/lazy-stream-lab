"""Path B Phase 3 Benchmark: Per-Layer 3-Tier Expert Cache + Exact Lossless Mid-Sweep Branch Shedding (EBAT)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import gc
import json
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
from test_moe_shedding import draft_tree_with_scores
from test_tree_attn import compact_cache

TREE32_WIDTHS = [4, 7, 8, 7, 5]


def match_stats(ids: list[int], ref: list[int]) -> tuple[int, int]:
    prefix = 0
    for a, b in zip(ids, ref):
        if a == b:
            prefix += 1
        else:
            break
    exact = sum(1 for a, b in zip(ids, ref) if a == b)
    return prefix, exact


def graft_pld_competitive(
    tree_tokens: list[int],
    parents: list[int],
    node_priorities: list[float],
    node_source: list[str],
    history: list[int],
    remaining: int,
    max_matches: int = 2,
    max_cont_len: int = 16,
    max_graft_nodes: int = 16,
) -> int:
    """Graft up to max_graft_nodes PLD tokens onto root 0 with competitive priorities."""
    if remaining <= 1 or len(history) < 3 or max_graft_nodes <= 0:
        return 0

    children_map: dict[tuple[int, int], int] = {}
    for idx in range(1, len(tree_tokens)):
        children_map[(parents[idx], tree_tokens[idx])] = idx

    hist_prefix = history[:-1]
    cont_cap = min(max_cont_len, remaining - 1)
    chains: list[tuple[int, list[int]]] = []
    seen_conts: set[tuple[int, ...]] = set()

    for n in (6, 5, 4, 3, 2):
        if len(history) < n + 1:
            continue
        needle = history[-n:]
        for pos in range(len(hist_prefix) - 1, n - 2, -1):
            if history[pos - n + 1 : pos + 1] == needle:
                cont = history[pos + 1 : pos + 1 + cont_cap]
                if not cont:
                    continue
                key = tuple(cont)
                if key not in seen_conts:
                    seen_conts.add(key)
                    chains.append((n, cont))
                    if len(chains) >= max_matches:
                        break
        if len(chains) >= max_matches:
            break

    grafted = 0
    for match_n, cont in chains:
        step_cost = 0.04 if match_n >= 4 else (0.12 if match_n == 3 else 0.30)
        u = 0
        cum_prio = 0.0
        for tok_id in cont:
            cum_prio -= step_cost
            existing = children_map.get((u, tok_id))
            if existing is not None:
                if cum_prio > node_priorities[existing]:
                    node_priorities[existing] = cum_prio
                u = existing
            else:
                if grafted >= max_graft_nodes:
                    break
                new_idx = len(tree_tokens)
                tree_tokens.append(tok_id)
                parents.append(u)
                node_priorities.append(cum_prio)
                node_source.append("pld")
                children_map[(u, tok_id)] = new_idx
                grafted += 1
                u = new_idx
    return grafted


@torch.no_grad()
def run_moe_no_spec_v2(
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    max_new_tokens: int = 64,
    device: str = "cuda:0",
) -> dict[str, Any]:
    cache = DynamicCache()
    cur = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    generated: list[int] = []
    sweeps: list[dict[str, float | int]] = []

    for _ in range(max_new_tokens):
        nxt, info = engine.forward_tokens(
            cur, cache, return_all_logits=False, return_argmax_only=True
        )
        generated.append(int(nxt[0, 0].item()))
        sweeps.append(info)
        cur = nxt

    del cache
    n_sw = len(sweeps)
    tot_uniq = sum(int(s["total_unique_experts"]) for s in sweeps)
    tot_l1 = sum(int(s["l1_hits"]) for s in sweeps)
    tot_l2 = sum(int(s["l2_hits"]) for s in sweeps)
    tot_cold = sum(int(s["ssd_cold_reads"]) for s in sweeps)
    tot_acc = tot_l1 + tot_l2 + tot_cold

    return {
        "generated_token_ids": generated,
        "total_ssd_sweeps": n_sw,
        "verify_sweeps": n_sw,
        "avg_accepted_per_sweep_with_bonus": 1.0,
        "mean_uniq_experts_per_layer": tot_uniq / (engine.num_hidden_layers * n_sw),
        "mean_cold_ssd_experts_per_layer": tot_cold / (engine.num_hidden_layers * n_sw),
        "l1_hit_rate_pct": (tot_l1 / tot_acc * 100.0) if tot_acc else 0.0,
        "l2_hit_rate_pct": (tot_l2 / tot_acc * 100.0) if tot_acc else 0.0,
        "ssd_mib_per_sweep": sum(float(s["ssd_mib_read"]) for s in sweeps) / n_sw,
        "avg_draft_ms": 0.0,
        "avg_verify_ms": statistics.mean(float(s["sweep_ms"]) for s in sweeps),
        "avg_attn_router_ms": statistics.mean(float(s["attn_router_ms"]) for s in sweeps),
        "avg_moe_l1_ms": statistics.mean(float(s["moe_l1_ms"]) for s in sweeps),
        "avg_moe_l2_ms": statistics.mean(float(s["moe_l2_ms"]) for s in sweeps),
        "avg_moe_ssd_ms": statistics.mean(float(s["moe_ssd_ms"]) for s in sweeps),
        "avg_moe_compute_ms": statistics.mean(float(s["moe_compute_ms"]) for s in sweeps),
        "avg_lm_head_ms": statistics.mean(float(s["lm_head_ms"]) for s in sweeps),
    }


@torch.no_grad()
def run_moe_naive_tree32(
    draft_model: AutoModelForCausalLM,
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    max_new_tokens: int = 64,
    device: str = "cuda:0",
) -> dict[str, Any]:
    prompt_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    target_cache = DynamicCache()
    draft_cache = DynamicCache()

    t_pre0 = time.perf_counter()
    first_t, _ = engine.forward_tokens(
        prompt_t, target_cache, return_all_logits=False, return_argmax_only=True
    )
    first_tok = int(first_t[0, 0].item())
    draft_model(input_ids=prompt_t, past_key_values=draft_cache, use_cache=True)
    torch.cuda.synchronize(0)
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    generated = [first_tok]
    cur_tok = first_tok
    rounds: list[dict[str, Any]] = []

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        assert draft_cache.get_seq_length() == old_len
        remaining = max_new_tokens - len(generated)
        eff_widths = TREE32_WIDTHS[: max(0, remaining - 1)]

        torch.cuda.synchronize(0)
        t_d0 = time.perf_counter()
        if eff_widths:
            tree_tokens, parents, _, num_cached = draft_tree_with_scores(
                draft_model,
                draft_cache,
                cur_tok=cur_tok,
                old_len=old_len,
                widths=eff_widths,
                top_b=8,
                device=device,
            )
        else:
            draft_model(
                input_ids=torch.tensor([[cur_tok]], device=device, dtype=torch.long),
                past_key_values=draft_cache,
                use_cache=True,
            )
            tree_tokens, parents, num_cached = [cur_tok], [-1], 1
        torch.cuda.synchronize(0)
        draft_ms = (time.perf_counter() - t_d0) * 1000.0
        m = len(tree_tokens)

        t_v0 = time.perf_counter()
        tree_mask, tree_pos = build_tree_mask_and_pos_fast(
            parents, old_len, device, torch.bfloat16
        )
        t_preds_t, info = engine.forward_tokens(
            torch.tensor([tree_tokens], device=device, dtype=torch.long),
            target_cache,
            attention_mask=tree_mask,
            position_ids=tree_pos,
            return_all_logits=True,
            return_argmax_only=True,
        )
        t_preds = t_preds_t[0].tolist()
        verify_ms = (time.perf_counter() - t_v0) * 1000.0

        children: list[list[int]] = [[] for _ in range(m)]
        for idx in range(1, m):
            children[parents[idx]].append(idx)

        accepted_nodes = [0]
        accepted_tokens: list[int] = []
        u = 0
        while True:
            pred = int(t_preds[u])
            matched = None
            for c in children[u]:
                if tree_tokens[c] == pred:
                    matched = c
                    break
            if matched is not None:
                accepted_tokens.append(pred)
                accepted_nodes.append(matched)
                u = matched
            else:
                bonus_tok = pred
                break

        emitted = accepted_tokens + [bonus_tok]
        tokens_emitted = min(len(emitted), remaining)
        generated.extend(emitted[:tokens_emitted])
        cur_tok = bonus_tok

        if len(generated) < max_new_tokens:
            compact_cache(target_cache, old_len, accepted_nodes)
            draft_cached_set = set(range(num_cached))
            cached_prefix: list[int] = []
            for idx in accepted_nodes:
                if idx in draft_cached_set:
                    cached_prefix.append(idx)
                else:
                    break
            uncached_suffix = accepted_nodes[len(cached_prefix) :]
            compact_cache(draft_cache, old_len, cached_prefix)
            if uncached_suffix:
                rem_ids = torch.tensor(
                    [[tree_tokens[idx] for idx in uncached_suffix]],
                    device=device,
                    dtype=torch.long,
                )
                draft_model(input_ids=rem_ids, past_key_values=draft_cache, use_cache=True)
            assert target_cache.get_seq_length() == old_len + len(accepted_nodes)
            assert draft_cache.get_seq_length() == old_len + len(accepted_nodes)

        rounds.append(
            {
                "tokens_emitted": tokens_emitted,
                "draft_ms": draft_ms,
                "verify_ms": verify_ms,
                "init_nodes": m,
                "surviving_by_layer": [m, m, m, m],
                "free_riders_kept": 0,
                **info,
            }
        )

    del target_cache, draft_cache
    return _summarize_rounds(engine, generated, prefill_ms, rounds)


@torch.no_grad()
def run_moe_ebat_spec(
    draft_model: AutoModelForCausalLM,
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    mode: str,
    cold_budget_per_layer: int,
    min_spine_nodes: int,
    max_new_tokens: int = 64,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run EBAT Shedding Tree-32 + PLD or Linear-K8 + PLD."""
    prompt_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    target_cache = DynamicCache()
    draft_cache = DynamicCache()

    t_pre0 = time.perf_counter()
    first_t, _ = engine.forward_tokens(
        prompt_t, target_cache, return_all_logits=False, return_argmax_only=True
    )
    first_tok = int(first_t[0, 0].item())
    draft_model(input_ids=prompt_t, past_key_values=draft_cache, use_cache=True)
    torch.cuda.synchronize(0)
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    generated = [first_tok]
    cur_tok = first_tok
    rounds: list[dict[str, Any]] = []
    pld_accepted_total = 0
    neural_accepted_total = 0

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        assert draft_cache.get_seq_length() == old_len
        remaining = max_new_tokens - len(generated)

        torch.cuda.synchronize(0)
        t_d0 = time.perf_counter()

        if mode == "tree32":
            eff_widths = TREE32_WIDTHS[: max(0, remaining - 1)]
            if eff_widths:
                tree_tokens, parents, cum_logps, num_cached = draft_tree_with_scores(
                    draft_model,
                    draft_cache,
                    cur_tok=cur_tok,
                    old_len=old_len,
                    widths=eff_widths,
                    top_b=8,
                    device=device,
                )
            else:
                draft_model(
                    input_ids=torch.tensor([[cur_tok]], device=device, dtype=torch.long),
                    past_key_values=draft_cache,
                    use_cache=True,
                )
                tree_tokens, parents, cum_logps, num_cached = [cur_tok], [-1], [0.0], 1
        elif mode == "linear_k8":
            k_now = min(8, max(0, remaining - 1))
            tree_tokens = [cur_tok]
            parents = [-1]
            cum_logps = [0.0]
            d_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
            cur_lp = 0.0
            for step in range(k_now):
                d_out = draft_model(
                    input_ids=d_in, past_key_values=draft_cache, use_cache=True
                )
                step_lp = torch.log_softmax(d_out.logits[0, -1].float(), dim=-1)
                top_val, top_id = step_lp.max(dim=-1)
                nxt_d = int(top_id.item())
                cur_lp += float(top_val.item())
                tree_tokens.append(nxt_d)
                parents.append(step)
                cum_logps.append(cur_lp)
                d_in = torch.tensor([[nxt_d]], device=device, dtype=torch.long)
            if k_now == 0:
                draft_model(
                    input_ids=torch.tensor([[cur_tok]], device=device, dtype=torch.long),
                    past_key_values=draft_cache,
                    use_cache=True,
                )
                num_cached = 1
            else:
                # k_now sequential calls appended cur_tok + tree_tokens[1..k_now-1]
                num_cached = k_now
        else:
            raise ValueError(f"Unknown mode: {mode}")

        node_priorities = [float("inf")] + list(cum_logps[1:])
        node_source = ["root"] + ["neural"] * (len(tree_tokens) - 1)
        grafted_now = graft_pld_competitive(
            tree_tokens=tree_tokens,
            parents=parents,
            node_priorities=node_priorities,
            node_source=node_source,
            history=prompt_ids + generated,
            remaining=remaining,
            max_matches=2,
            max_cont_len=16,
            max_graft_nodes=16,
        )
        torch.cuda.synchronize(0)
        draft_ms = (time.perf_counter() - t_d0) * 1000.0
        m = len(tree_tokens)

        t_v0 = time.perf_counter()
        t_preds_t, surviving_ids, layer_kv_orig_ids, info = engine.forward_tokens_shedding(
            input_ids=torch.tensor([tree_tokens], device=device, dtype=torch.long),
            past_key_values=target_cache,
            parents=parents,
            node_priorities=node_priorities,
            cold_budget_per_layer=cold_budget_per_layer,
            min_spine_nodes=min_spine_nodes,
            return_argmax_only=True,
        )
        t_preds = t_preds_t[0].tolist()
        verify_ms = (time.perf_counter() - t_v0) * 1000.0

        surv_to_pos = {orig_u: pos for pos, orig_u in enumerate(surviving_ids)}
        children_surv: dict[int, list[int]] = {orig_u: [] for orig_u in surviving_ids}
        for orig_u in surviving_ids:
            if orig_u != 0:
                children_surv[parents[orig_u]].append(orig_u)

        accepted_nodes = [0]
        accepted_tokens: list[int] = []
        u = 0
        while True:
            pred = int(t_preds[surv_to_pos[u]])
            matched = None
            for c in children_surv[u]:
                if tree_tokens[c] == pred:
                    matched = c
                    break
            if matched is not None:
                accepted_tokens.append(pred)
                accepted_nodes.append(matched)
                if node_source[matched] == "pld":
                    pld_accepted_total += 1
                else:
                    neural_accepted_total += 1
                u = matched
            else:
                bonus_tok = pred
                break

        emitted = accepted_tokens + [bonus_tok]
        tokens_emitted = min(len(emitted), remaining)
        generated.extend(emitted[:tokens_emitted])
        cur_tok = bonus_tok

        if len(generated) < max_new_tokens:
            compact_moe_cache(target_cache, old_len, accepted_nodes, layer_kv_orig_ids)
            draft_cached_set = set(range(num_cached))
            cached_prefix: list[int] = []
            for idx in accepted_nodes:
                if idx in draft_cached_set:
                    cached_prefix.append(idx)
                else:
                    break
            uncached_suffix = accepted_nodes[len(cached_prefix) :]
            compact_cache(draft_cache, old_len, cached_prefix)
            if uncached_suffix:
                rem_ids = torch.tensor(
                    [[tree_tokens[idx] for idx in uncached_suffix]],
                    device=device,
                    dtype=torch.long,
                )
                draft_model(input_ids=rem_ids, past_key_values=draft_cache, use_cache=True)
            assert target_cache.get_seq_length() == old_len + len(accepted_nodes)
            assert draft_cache.get_seq_length() == old_len + len(accepted_nodes)

        rounds.append(
            {
                "tokens_emitted": tokens_emitted,
                "draft_ms": draft_ms,
                "verify_ms": verify_ms,
                "init_nodes": m,
                "grafted_pld": grafted_now,
                **info,
            }
        )

    del target_cache, draft_cache
    res = _summarize_rounds(engine, generated, prefill_ms, rounds)
    res["pld_accepted_total"] = pld_accepted_total
    res["neural_accepted_total"] = neural_accepted_total
    return res


def _summarize_rounds(
    engine: LazyMoEEngine,
    generated: list[int],
    prefill_ms: float,
    rounds: list[dict[str, Any]],
) -> dict[str, Any]:
    n_r = len(rounds)
    tot_uniq = sum(int(r["total_unique_experts"]) for r in rounds)
    tot_l1 = sum(int(r["l1_hits"]) for r in rounds)
    tot_l2 = sum(int(r["l2_hits"]) for r in rounds)
    tot_cold = sum(int(r["ssd_cold_reads"]) for r in rounds)
    tot_acc = tot_l1 + tot_l2 + tot_cold

    s_l0 = statistics.mean(int(r["surviving_by_layer"][0]) for r in rounds)
    s_l12 = statistics.mean(int(r["surviving_by_layer"][1]) for r in rounds)
    s_l24 = statistics.mean(int(r["surviving_by_layer"][2]) for r in rounds)
    s_l47 = statistics.mean(int(r["surviving_by_layer"][3]) for r in rounds)

    return {
        "generated_token_ids": generated,
        "prefill_ms": prefill_ms,
        "verify_sweeps": n_r,
        "total_ssd_sweeps": 1 + n_r,
        "avg_accepted_per_sweep_with_bonus": sum(int(r["tokens_emitted"]) for r in rounds) / n_r,
        "avg_init_nodes": statistics.mean(int(r["init_nodes"]) for r in rounds),
        "avg_surviving_l0": s_l0,
        "avg_surviving_l12": s_l12,
        "avg_surviving_l24": s_l24,
        "avg_surviving_l47": s_l47,
        "total_free_riders_kept": sum(int(r["free_riders_kept"]) for r in rounds),
        "avg_free_riders_per_sweep": statistics.mean(int(r["free_riders_kept"]) for r in rounds),
        "mean_uniq_experts_per_layer": tot_uniq / (engine.num_hidden_layers * n_r),
        "mean_cold_ssd_experts_per_layer": tot_cold / (engine.num_hidden_layers * n_r),
        "l1_hit_rate_pct": (tot_l1 / tot_acc * 100.0) if tot_acc else 0.0,
        "l2_hit_rate_pct": (tot_l2 / tot_acc * 100.0) if tot_acc else 0.0,
        "ssd_mib_per_sweep": sum(float(r["ssd_mib_read"]) for r in rounds) / n_r,
        "avg_draft_ms": statistics.mean(float(r["draft_ms"]) for r in rounds),
        "avg_verify_ms": statistics.mean(float(r["verify_ms"]) for r in rounds),
        "avg_attn_router_ms": statistics.mean(float(r["attn_router_ms"]) for r in rounds),
        "avg_moe_l1_ms": statistics.mean(float(r["moe_l1_ms"]) for r in rounds),
        "avg_moe_l2_ms": statistics.mean(float(r["moe_l2_ms"]) for r in rounds),
        "avg_moe_ssd_ms": statistics.mean(float(r["moe_ssd_ms"]) for r in rounds),
        "avg_moe_compute_ms": statistics.mean(float(r["moe_compute_ms"]) for r in rounds),
        "avg_lm_head_ms": statistics.mean(float(r["lm_head_ms"]) for r in rounds),
    }


def _run_monitored(fn: Any) -> tuple[dict[str, Any], float, dict[str, Any]]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    mon = CoResidencyMonitor(target_pid=os.getpid(), interval_s=0.2)
    mon.start()
    t0 = time.perf_counter()
    res = fn()
    torch.cuda.synchronize(0)
    wall_s = time.perf_counter() - t0
    mon.stop()
    tel = mon.summarize(wall_s)
    return res, wall_s, tel


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "models" / "qwen3-30b-a3b-bnb-4bit"
    slab_dir = base_dir / "slabs" / "qwen3-30b-a3b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    out_path = base_dir / "results" / "path_b_phase3_ebat.json"
    phase2_path = base_dir / "results" / "path_b_phase2_fanout_wall.json"

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    prompts = [
        {
            "id": "p1_prose",
            "label": "P1: Prose",
            "prompt": (
                "Explain how multi-level page tables and TLBs work together in modern CPUs, "
                "and why huge pages reduce TLB misses."
            ),
        },
        {
            "id": "p2_code",
            "label": "P2: Code",
            "prompt": (
                "Write a clean, well-typed Python implementation of an LRU cache with O(1) get "
                "and put using a doubly linked list and hash map. Output ONLY the Python code."
            ),
        },
        {
            "id": "p3_edit",
            "label": "P3: Grounded Edit",
            "prompt": (
                "Update ONLY port to 9090 and max_connections to 512 in this JSON config, "
                "keeping every other field identical. Output ONLY the JSON:\n\n"
                '{"service": "edge-router", "host": "0.0.0.0", "port": 8080, '
                '"tls_enabled": true, "max_connections": 128, "idle_timeout_sec": 45, "log_level": "info"}'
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

    phase2_ref = (
        json.loads(phase2_path.read_text(encoding="utf-8"))
        if phase2_path.exists()
        else None
    )

    part_a: dict[str, dict[str, Any]] = {}
    nospec_ref: dict[str, list[int]] = {}
    nospec_l12_toks: dict[str, float] = {}

    # ================= PART A: No-Spec Cache Fix Ablation (P1 & P2) =================
    # 1. L1=3/layer VRAM, L2=0 RAM
    print("=== Part A1: No-Spec (L1=3/layer VRAM, L2=0 RAM) ===")
    engine_l1 = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_slots_per_layer=3,
        ram_slots_per_layer=0,
        device="cuda:0",
    )
    wc = DynamicCache()
    w_in = torch.tensor([prompts[0]["prompt_ids"][:8]], device="cuda:0", dtype=torch.long)  # type: ignore[arg-type]
    engine_l1.forward_tokens(w_in, wc, return_all_logits=False, return_argmax_only=True)
    del wc, w_in

    part_a["nospec_l1_only"] = {}
    for p in prompts[:2]:
        pid = p["id"]
        engine_l1.reset_cache()
        res, wall_s, tel = _run_monitored(
            lambda pids=p["prompt_ids"]: run_moe_no_spec_v2(engine_l1, pids, max_new_tokens=64)  # type: ignore[misc]
        )
        tok_s = 64.0 / wall_s
        gen_ids = res["generated_token_ids"]
        if pid not in nospec_ref:
            nospec_ref[pid] = gen_ids
        pref_m, ex_m = match_stats(gen_ids, nospec_ref[pid])
        assert tel["vram_peak_mib"] < 2048.0, f"VRAM exceeded 2048 MiB: {tel['vram_peak_mib']}"
        part_a["nospec_l1_only"][pid] = {
            "wall_time_s": wall_s,
            "throughput_tok_s": tok_s,
            "prefix_match": pref_m,
            "exact_match": ex_m,
            "decoded_text": tok.decode(gen_ids, skip_special_tokens=True),
            **tel,
            **res,
        }
        print(
            f"  [L1=3,L2=0 | {pid}] match={ex_m}/64 | tok/s={tok_s:.4f} | "
            f"L1={res['l1_hit_rate_pct']:.1f}% L2={res['l2_hit_rate_pct']:.1f}% | "
            f"cold_e/L={res['mean_cold_ssd_experts_per_layer']:.2f} | "
            f"ms(ar/l1/l2/ssd/comp/lm)={res['avg_attn_router_ms']:.1f}/{res['avg_moe_l1_ms']:.1f}/"
            f"{res['avg_moe_l2_ms']:.1f}/{res['avg_moe_ssd_ms']:.1f}/{res['avg_moe_compute_ms']:.1f}/{res['avg_lm_head_ms']:.1f} | "
            f"vram={tel['vram_peak_mib']:.0f} MiB ({tel['vram_peak_pct_4096']:.2f}%) | avail={tel['avail_ram_floor_mib']:.0f} MiB"
        )
    engine_l1.close()
    del engine_l1
    gc.collect()
    torch.cuda.empty_cache()

    # 2. L1=3/layer VRAM, L2=16/layer RAM (keep open for Part B!)
    print("\n=== Part A2 & Part B Baseline: No-Spec (L1=3/layer VRAM, L2=16/layer RAM) ===")
    engine = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_slots_per_layer=3,
        ram_slots_per_layer=16,
        min_free_ram_gib=2.2,
        device="cuda:0",
    )
    print(
        f"  Allocated L1={engine.vram_slots_per_layer}/L ({engine.vram_cache_experts} total) | "
        f"L2={engine.actual_ram_slots_per_layer}/L ({engine.actual_ram_slots_per_layer * engine.num_hidden_layers} total)"
    )
    wc = DynamicCache()
    w_in = torch.tensor([prompts[0]["prompt_ids"][:8]], device="cuda:0", dtype=torch.long)  # type: ignore[arg-type]
    engine.forward_tokens(w_in, wc, return_all_logits=False, return_argmax_only=True)
    del wc, w_in

    part_a["nospec_l1_l2"] = {}
    part_b: dict[str, dict[str, Any]] = {"nospec_l1_l2": {}}
    for p in prompts:
        pid = p["id"]
        engine.reset_cache()
        res, wall_s, tel = _run_monitored(
            lambda pids=p["prompt_ids"]: run_moe_no_spec_v2(engine, pids, max_new_tokens=64)  # type: ignore[misc]
        )
        tok_s = 64.0 / wall_s
        gen_ids = res["generated_token_ids"]
        if pid not in nospec_ref:
            nospec_ref[pid] = gen_ids
        pref_m, ex_m = match_stats(gen_ids, nospec_ref[pid])
        nospec_l12_toks[pid] = tok_s
        assert tel["vram_peak_mib"] < 2048.0, f"VRAM exceeded 2048 MiB: {tel['vram_peak_mib']}"
        rec = {
            "wall_time_s": wall_s,
            "throughput_tok_s": tok_s,
            "speedup_vs_nospec_l12": 1.0,
            "prefix_match": pref_m,
            "exact_match": ex_m,
            "decoded_text": tok.decode(gen_ids, skip_special_tokens=True),
            **tel,
            **res,
        }
        if pid in ("p1_prose", "p2_code"):
            part_a["nospec_l1_l2"][pid] = rec
        part_b["nospec_l1_l2"][pid] = rec
        print(
            f"  [L1=3,L2=16 | {pid}] match={ex_m}/64 | tok/s={tok_s:.4f} | "
            f"L1={res['l1_hit_rate_pct']:.1f}% L2={res['l2_hit_rate_pct']:.1f}% | "
            f"cold_e/L={res['mean_cold_ssd_experts_per_layer']:.2f} | "
            f"ms(ar/l1/l2/ssd/comp/lm)={res['avg_attn_router_ms']:.1f}/{res['avg_moe_l1_ms']:.1f}/"
            f"{res['avg_moe_l2_ms']:.1f}/{res['avg_moe_ssd_ms']:.1f}/{res['avg_moe_compute_ms']:.1f}/{res['avg_lm_head_ms']:.1f} | "
            f"vram={tel['vram_peak_mib']:.0f} MiB ({tel['vram_peak_pct_4096']:.2f}%) | avail={tel['avail_ram_floor_mib']:.0f} MiB"
        )

    # ================= PART B: Cracking the MoE Fan-Out Wall =================
    print("\n=== Loading Qwen3-0.6B Draft Model on GPU ===")
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), dtype=torch.bfloat16, device_map="cuda:0"
    )
    draft_model.eval()

    configs = [
        ("naive_tree32", "Naive Unpruned Tree-32 (L1+L2)", "naive_tree32", 0, 0),
        ("ebat_tree32_pld_b14", "EBAT Tree-32 + PLD (B_cold=14, spine=3)", "tree32", 14, 3),
        ("ebat_tree32_pld_b18", "EBAT Tree-32 + PLD (B_cold=18, spine=4)", "tree32", 18, 4),
        ("ebat_lin_k8_pld_b14", "EBAT Linear-K8 + PLD (B_cold=14, spine=3)", "linear_k8", 14, 3),
    ]

    for cfg_key, label, mode, b_cold, spine_n in configs:
        print(f"\n=== Part B: {label} ===")
        part_b[cfg_key] = {}
        for p in prompts:
            pid = p["id"]
            engine.reset_cache()
            if mode == "naive_tree32":
                res, wall_s, tel = _run_monitored(
                    lambda pids=p["prompt_ids"]: run_moe_naive_tree32(  # type: ignore[misc]
                        draft_model, engine, pids, max_new_tokens=64
                    )
                )
            else:
                res, wall_s, tel = _run_monitored(
                    lambda pids=p["prompt_ids"], m=mode, bc=b_cold, sp=spine_n: run_moe_ebat_spec(  # type: ignore[misc]
                        draft_model,
                        engine,
                        pids,
                        mode=m,
                        cold_budget_per_layer=bc,
                        min_spine_nodes=sp,
                        max_new_tokens=64,
                    )
                )
            tok_s = 64.0 / wall_s
            speedup = tok_s / nospec_l12_toks[pid]
            gen_ids = res["generated_token_ids"]
            pref_m, ex_m = match_stats(gen_ids, nospec_ref[pid])
            assert tel["vram_peak_mib"] < 2048.0, f"VRAM exceeded 2048 MiB: {tel['vram_peak_mib']}"
            part_b[cfg_key][pid] = {
                "label": label,
                "wall_time_s": wall_s,
                "throughput_tok_s": tok_s,
                "speedup_vs_nospec_l12": speedup,
                "prefix_match": pref_m,
                "exact_match": ex_m,
                "decoded_text": tok.decode(gen_ids, skip_special_tokens=True),
                **tel,
                **res,
            }
            print(
                f"  [{cfg_key} | {pid}] match={ex_m}/64 | tok/s={tok_s:.4f} ({speedup:.2f}x) | "
                f"acc={res['avg_accepted_per_sweep_with_bonus']:.2f} | "
                f"surv(L0->L47)={res['avg_surviving_l0']:.1f}->{res['avg_surviving_l47']:.1f} | "
                f"fr={res['avg_free_riders_per_sweep']:.1f} | "
                f"cold_e/L={res['mean_cold_ssd_experts_per_layer']:.2f} | "
                f"L1={res['l1_hit_rate_pct']:.1f}% L2={res['l2_hit_rate_pct']:.1f}% | "
                f"ssd={res['ssd_mib_per_sweep']:.1f} MiB | "
                f"d={res['avg_draft_ms']:.1f}ms v={res['avg_verify_ms']:.1f}ms | "
                f"vram={tel['vram_peak_mib']:.0f} MiB ({tel['vram_peak_pct_4096']:.2f}%) | "
                f"avail={tel['avail_ram_floor_mib']:.0f} MiB"
            )

    payload = {
        "phase2_global_lru_ref": (
            {
                "nospec_cache_128": {
                    pid: {
                        "throughput_tok_s": phase2_ref["part_a"]["nospec_cache_128"][pid][
                            "throughput_tok_s"
                        ],
                        "vram_hit_rate_pct": phase2_ref["part_a"]["nospec_cache_128"][pid][
                            "vram_hit_rate_pct"
                        ],
                        "mean_cold_ssd_experts_per_layer": phase2_ref["part_a"][
                            "nospec_cache_128"
                        ][pid]["mean_cold_ssd_experts_per_layer"],
                        "vram_peak_mib": phase2_ref["part_a"]["nospec_cache_128"][pid][
                            "vram_peak_mib"
                        ],
                        "vram_peak_pct_4096": phase2_ref["part_a"]["nospec_cache_128"][pid][
                            "vram_peak_pct_4096"
                        ],
                        "avail_ram_floor_mib": phase2_ref["part_a"]["nospec_cache_128"][pid][
                            "avail_ram_floor_mib"
                        ],
                    }
                    for pid in ("p1_prose", "p2_code")
                }
            }
            if phase2_ref
            else None
        ),
        "engine_cache_config": {
            "vram_slots_per_layer": engine.vram_slots_per_layer,
            "actual_ram_slots_per_layer": engine.actual_ram_slots_per_layer,
            "total_l1_slots": engine.vram_cache_experts,
            "total_l2_slots": engine.actual_ram_slots_per_layer * engine.num_hidden_layers,
        },
        "part_a": part_a,
        "part_b": part_b,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {out_path}")

    del draft_model
    engine.close()
    del engine
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
