"""Path B Phase 4 Step 3: Zero-D2H Engine + EV-EBAT + Confidence-Gated / PLD Fast-Path Benchmark."""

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

from adaptive_dijkstra_spec import compact_cache_positions
from bench_llamacpp_32b import CoResidencyMonitor
from bench_moe_phase3 import TREE32_WIDTHS, graft_pld_competitive, match_stats
from lazy_moe_engine import (
    LazyMoEEngine,
    build_tree_mask_and_pos_fast,
    compact_moe_cache,
)
from test_moe_shedding import draft_tree_with_scores
from test_tree_attn import compact_cache


def collect_pld_chains_p4(
    history: list[int],
    remaining: int,
    max_matches: int = 2,
    max_cont_len: int = 16,
) -> list[tuple[int, list[int]]]:
    """~0.1 ms Prompt-Lookup (PLD) n-gram suffix scan for n = 5, 4, 3."""
    if remaining <= 1 or len(history) < 4:
        return []
    cont_cap = min(max_cont_len, remaining - 1)
    hist_prefix = history[:-1]
    chains: list[tuple[int, list[int]]] = []
    seen_first: set[int] = set()

    for n in (5, 4, 3):
        if len(history) < n + 1:
            continue
        needle = history[-n:]
        for pos in range(len(hist_prefix) - 1, n - 2, -1):
            if history[pos - n + 1 : pos + 1] == needle:
                cont = history[pos + 1 : pos + 1 + cont_cap]
                if not cont:
                    continue
                f_tok = int(cont[0])
                if f_tok in seen_first:
                    continue
                seen_first.add(f_tok)
                chains.append((n, cont))
                if len(chains) >= max_matches:
                    return chains
    return chains


@torch.no_grad()
def draft_conf_gated_or_pld(
    draft_model: AutoModelForCausalLM,
    draft_cache: DynamicCache,
    cur_tok: int,
    old_len: int,
    history: list[int],
    remaining: int,
    tau_stop: float = 0.45,
    max_steps: int = 8,
    device: str = "cuda:0",
) -> tuple[
    list[int],
    list[int],
    list[float],
    list[str],
    dict[int, int],
    str,
]:
    """Confidence-Gated Narrow Tree + 2-Pass PLD Fast-Path Drafter."""
    tree_tokens: list[int] = [cur_tok]
    parents: list[int] = [-1]
    depths: list[int] = [0]
    node_probs: list[float] = [1.0]
    node_source: list[str] = ["root"]
    draft_cache_pos: dict[int, int] = {}

    # Always run at least root forward pass to keep draft_cache synchronized
    root_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
    root_pos = torch.tensor([[old_len]], device=device, dtype=torch.long)
    out0 = draft_model(
        input_ids=root_in,
        position_ids=root_pos,
        past_key_values=draft_cache,
        use_cache=True,
    )
    draft_cache_pos[0] = old_len

    if remaining <= 1:
        return tree_tokens, parents, node_probs, node_source, draft_cache_pos, "tail"

    pld_chains = collect_pld_chains_p4(
        history=history, remaining=remaining, max_matches=2, max_cont_len=16
    )
    has_strong_pld = any(n >= 3 and len(cont) >= 4 for n, cont in pld_chains)

    probs0 = torch.softmax(out0.logits[0, 0].float(), dim=-1)

    if has_strong_pld:
        # Mode A: PLD Fast-Path (ONLY 2 0.6B passes total -> top-2 depth-1 + top-2 depth-2 fallback)
        top2_p, top2_id = torch.topk(probs0, k=2)
        d1_nodes: list[int] = []
        for r in range(2):
            nid = len(tree_tokens)
            tree_tokens.append(int(top2_id[r].item()))
            parents.append(0)
            depths.append(1)
            node_probs.append(float(top2_p[r].item()))
            node_source.append("neural")
            d1_nodes.append(nid)

        if remaining >= 3 and d1_nodes:
            cur_cache_len = draft_cache.get_seq_length()
            b_len = len(d1_nodes)
            b_mask = torch.full(
                (1, 1, b_len, cur_cache_len + b_len),
                torch.finfo(torch.bfloat16).min,
                device=device,
                dtype=torch.bfloat16,
            )
            if old_len > 0:
                b_mask[:, :, :, :old_len] = 0.0
            for r, nid in enumerate(d1_nodes):
                b_mask[0, 0, r, draft_cache_pos[0]] = 0.0
                b_mask[0, 0, r, cur_cache_len + r] = 0.0
            out1 = draft_model(
                input_ids=torch.tensor(
                    [[tree_tokens[nid] for nid in d1_nodes]],
                    device=device,
                    dtype=torch.long,
                ),
                attention_mask=b_mask,
                position_ids=torch.tensor(
                    [[old_len + 1] * b_len], device=device, dtype=torch.long
                ),
                past_key_values=draft_cache,
                use_cache=True,
            )
            cands: list[tuple[float, int, int]] = []
            probs1 = torch.softmax(out1.logits[0].float(), dim=-1)
            for r, nid in enumerate(d1_nodes):
                draft_cache_pos[nid] = cur_cache_len + r
                cp, cid = torch.topk(probs1[r], k=2)
                for j in range(2):
                    cands.append(
                        (
                            node_probs[nid] * float(cp[j].item()),
                            nid,
                            int(cid[j].item()),
                        )
                    )
            cands.sort(key=lambda x: x[0], reverse=True)
            for p_cum, p_nid, tok_id in cands[:2]:
                tree_tokens.append(tok_id)
                parents.append(p_nid)
                depths.append(2)
                node_probs.append(p_cum)
                node_source.append("neural")

        # Graft PLD chains onto root 0 with calibrated priors: 0.90 * (0.96 ** (depth - 1))
        children_map: dict[tuple[int, int], int] = {
            (parents[idx], tree_tokens[idx]): idx for idx in range(1, len(tree_tokens))
        }
        grafted = 0
        for _, cont in pld_chains:
            u = 0
            for step_i, tok_id in enumerate(cont):
                depth = step_i + 1
                pld_prob = 0.90 * (0.96 ** (depth - 1))
                existing = children_map.get((u, tok_id))
                if existing is not None:
                    if pld_prob > node_probs[existing]:
                        node_probs[existing] = pld_prob
                    u = existing
                else:
                    if grafted >= 16:
                        break
                    new_idx = len(tree_tokens)
                    tree_tokens.append(tok_id)
                    parents.append(u)
                    depths.append(depth)
                    node_probs.append(pld_prob)
                    node_source.append("pld")
                    children_map[(u, tok_id)] = new_idx
                    grafted += 1
                    u = new_idx
        return tree_tokens, parents, node_probs, node_source, draft_cache_pos, "pld_fast"

    # Mode B: Confidence-Gated Narrow Tree
    top3_p, top3_id = torch.topk(probs0, k=3)
    cond_probs: dict[int, float] = {}
    frontier: list[int] = []
    max_depth = remaining - 1

    # Step 0: always keep rank-1; rank-2 if >= 0.15; rank-3 if >= 0.12
    thresholds = (0.0, 0.15, 0.12)
    for r in range(3):
        p_r = float(top3_p[r].item())
        if p_r >= thresholds[r]:
            nid = len(tree_tokens)
            tree_tokens.append(int(top3_id[r].item()))
            parents.append(0)
            depths.append(1)
            node_probs.append(p_r)
            node_source.append("neural")
            cond_probs[nid] = p_r
            if 1 < max_depth:
                frontier.append(nid)

    steps_done = 1
    while steps_done < max_steps and frontier:
        if steps_done >= 2 and max(cond_probs[u] for u in frontier) < tau_stop:
            break

        frontier.sort(key=lambda u: node_probs[u], reverse=True)
        expand_nodes = frontier[:2]

        cur_cache_len = draft_cache.get_seq_length()
        b_len = len(expand_nodes)
        b_mask = torch.full(
            (1, 1, b_len, cur_cache_len + b_len),
            torch.finfo(torch.bfloat16).min,
            device=device,
            dtype=torch.bfloat16,
        )
        if old_len > 0:
            b_mask[:, :, :, :old_len] = 0.0
        for r, nid in enumerate(expand_nodes):
            anc = parents[nid]
            while anc != -1:
                b_mask[0, 0, r, draft_cache_pos[anc]] = 0.0
                anc = parents[anc]
            b_mask[0, 0, r, cur_cache_len + r] = 0.0

        out_step = draft_model(
            input_ids=torch.tensor(
                [[tree_tokens[nid] for nid in expand_nodes]],
                device=device,
                dtype=torch.long,
            ),
            attention_mask=b_mask,
            position_ids=torch.tensor(
                [[old_len + depths[nid] for nid in expand_nodes]],
                device=device,
                dtype=torch.long,
            ),
            past_key_values=draft_cache,
            use_cache=True,
        )
        steps_done += 1

        step_probs = torch.softmax(out_step.logits[0].float(), dim=-1)
        new_frontier: list[int] = []
        for r, nid in enumerate(expand_nodes):
            draft_cache_pos[nid] = cur_cache_len + r
            cp, cid = torch.topk(step_probs[r], k=2)
            p1 = float(cp[0].item())
            p2 = float(cp[1].item())
            child_d = depths[nid] + 1

            c1 = len(tree_tokens)
            tree_tokens.append(int(cid[0].item()))
            parents.append(nid)
            depths.append(child_d)
            node_probs.append(node_probs[nid] * p1)
            node_source.append("neural")
            cond_probs[c1] = p1
            if child_d < max_depth:
                new_frontier.append(c1)

            if p1 < 0.75 and p2 >= 0.12:
                c2 = len(tree_tokens)
                tree_tokens.append(int(cid[1].item()))
                parents.append(nid)
                depths.append(child_d)
                node_probs.append(node_probs[nid] * p2)
                node_source.append("neural")
                cond_probs[c2] = p2
                if child_d < max_depth:
                    new_frontier.append(c2)

        frontier = new_frontier

    return tree_tokens, parents, node_probs, node_source, draft_cache_pos, "conf_gated"


@torch.no_grad()
def run_no_spec(
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    max_new_tokens: int = 64,
    device: str = "cuda:0",
) -> dict[str, Any]:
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
    del cache

    n_sw = len(sweeps)
    tot_l1 = sum(int(s["l1_hits"]) for s in sweeps)
    tot_l2 = sum(int(s["l2_hits"]) for s in sweeps)
    tot_cold = sum(int(s["ssd_cold_reads"]) for s in sweeps)
    tot_acc = tot_l1 + tot_l2 + tot_cold
    return {
        "generated_token_ids": generated,
        "verify_sweeps": n_sw,
        "total_ssd_sweeps": n_sw,
        "avg_accepted_per_sweep_with_bonus": 1.0,
        "avg_init_nodes": 1.0,
        "avg_surviving_l0": 1.0,
        "avg_surviving_l47": 1.0,
        "total_free_riders_kept": 0,
        "mean_cold_ssd_experts_per_layer": tot_cold / (engine.num_hidden_layers * n_sw),
        "l1_hit_rate_pct": (tot_l1 / tot_acc * 100.0) if tot_acc else 0.0,
        "l2_hit_rate_pct": (tot_l2 / tot_acc * 100.0) if tot_acc else 0.0,
        "ssd_mib_per_sweep": sum(float(s["ssd_mib_read"]) for s in sweeps) / n_sw,
        "avg_draft_ms": 0.0,
        "avg_verify_ms": statistics.mean(float(s["sweep_ms"]) for s in sweeps),
    }


def _summarize_spec(
    engine: LazyMoEEngine,
    generated: list[int],
    prefill_ms: float,
    rounds: list[dict[str, Any]],
) -> dict[str, Any]:
    n_r = len(rounds)
    tot_l1 = sum(int(r["l1_hits"]) for r in rounds)
    tot_l2 = sum(int(r["l2_hits"]) for r in rounds)
    tot_cold = sum(int(r["ssd_cold_reads"]) for r in rounds)
    tot_acc = tot_l1 + tot_l2 + tot_cold
    return {
        "generated_token_ids": generated,
        "prefill_ms": prefill_ms,
        "verify_sweeps": n_r,
        "total_ssd_sweeps": 1 + n_r,
        "avg_accepted_per_sweep_with_bonus": sum(int(r["tokens_emitted"]) for r in rounds) / n_r,
        "avg_init_nodes": statistics.mean(int(r["init_nodes"]) for r in rounds),
        "avg_surviving_l0": statistics.mean(int(r["surviving_by_layer"][0]) for r in rounds),
        "avg_surviving_l12": statistics.mean(int(r["surviving_by_layer"][1]) for r in rounds),
        "avg_surviving_l24": statistics.mean(int(r["surviving_by_layer"][2]) for r in rounds),
        "avg_surviving_l47": statistics.mean(int(r["surviving_by_layer"][3]) for r in rounds),
        "total_free_riders_kept": sum(int(r["free_riders_kept"]) for r in rounds),
        "mean_cold_ssd_experts_per_layer": tot_cold / (engine.num_hidden_layers * n_r),
        "l1_hit_rate_pct": (tot_l1 / tot_acc * 100.0) if tot_acc else 0.0,
        "l2_hit_rate_pct": (tot_l2 / tot_acc * 100.0) if tot_acc else 0.0,
        "ssd_mib_per_sweep": sum(float(r["ssd_mib_read"]) for r in rounds) / n_r,
        "avg_draft_ms": statistics.mean(float(r["draft_ms"]) for r in rounds),
        "avg_verify_ms": statistics.mean(float(r["verify_ms"]) for r in rounds),
    }


@torch.no_grad()
def run_naive_or_hardcap_tree32(
    draft_model: AutoModelForCausalLM,
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    use_hardcap: bool,
    cold_budget: int = 14,
    min_spine_nodes: int = 3,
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

        node_priorities = [float("inf")] + cum_logps[1:]
        node_source = ["root"] + ["neural"] * (len(tree_tokens) - 1)
        if use_hardcap:
            graft_pld_competitive(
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
        if use_hardcap:
            t_preds_t, surviving_ids, layer_kv_orig_ids, info = engine.forward_tokens_shedding(
                torch.tensor([tree_tokens], device=device, dtype=torch.long),
                target_cache,
                parents=parents,
                node_priorities=node_priorities,
                cold_budget_per_layer=cold_budget,
                min_spine_nodes=min_spine_nodes,
                return_argmax_only=True,
            )
        else:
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
            surviving_ids = list(range(m))
            layer_kv_orig_ids = []
            info["surviving_by_layer"] = [m, m, m, m]
            info["free_riders_kept"] = 0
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
                u = matched
            else:
                bonus_tok = pred
                break

        emitted = accepted_tokens + [bonus_tok]
        tokens_emitted = min(len(emitted), remaining)
        generated.extend(emitted[:tokens_emitted])
        cur_tok = bonus_tok

        if len(generated) < max_new_tokens:
            if use_hardcap:
                compact_moe_cache(target_cache, old_len, accepted_nodes, layer_kv_orig_ids)
            else:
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
                draft_model(
                    input_ids=torch.tensor(
                        [[tree_tokens[idx] for idx in uncached_suffix]],
                        device=device,
                        dtype=torch.long,
                    ),
                    past_key_values=draft_cache,
                    use_cache=True,
                )
            assert target_cache.get_seq_length() == old_len + len(accepted_nodes)
            assert draft_cache.get_seq_length() == old_len + len(accepted_nodes)

        rounds.append(
            {
                "tokens_emitted": tokens_emitted,
                "draft_ms": draft_ms,
                "verify_ms": verify_ms,
                "init_nodes": m,
                **info,
            }
        )

    del target_cache, draft_cache
    return _summarize_spec(engine, generated, prefill_ms, rounds)


@torch.no_grad()
def run_ev_ebat_spec(
    draft_model: AutoModelForCausalLM,
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    ev_lambda: float,
    max_cold_cap: int = 24,
    min_spine_nodes: int = 2,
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
    pld_rounds = 0
    conf_rounds = 0
    pld_accepted = 0
    neural_accepted = 0

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        assert draft_cache.get_seq_length() == old_len
        remaining = max_new_tokens - len(generated)

        torch.cuda.synchronize(0)
        t_d0 = time.perf_counter()
        (
            tree_tokens,
            parents,
            node_probs,
            node_source,
            draft_cache_pos,
            draft_mode,
        ) = draft_conf_gated_or_pld(
            draft_model=draft_model,
            draft_cache=draft_cache,
            cur_tok=cur_tok,
            old_len=old_len,
            history=prompt_ids + generated,
            remaining=remaining,
            tau_stop=0.45,
            max_steps=8,
            device=device,
        )
        torch.cuda.synchronize(0)
        draft_ms = (time.perf_counter() - t_d0) * 1000.0
        if draft_mode == "pld_fast":
            pld_rounds += 1
        elif draft_mode == "conf_gated":
            conf_rounds += 1

        m = len(tree_tokens)
        node_priorities = [float("inf")] + [math.log(max(p, 1e-12)) for p in node_probs[1:]]

        t_v0 = time.perf_counter()
        t_preds_t, surviving_ids, layer_kv_orig_ids, info = engine.forward_tokens_shedding(
            torch.tensor([tree_tokens], device=device, dtype=torch.long),
            target_cache,
            parents=parents,
            node_priorities=node_priorities,
            min_spine_nodes=min_spine_nodes,
            return_argmax_only=True,
            ev_lambda=ev_lambda,
            node_probs=node_probs,
            max_cold_cap=max_cold_cap,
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
                    pld_accepted += 1
                else:
                    neural_accepted += 1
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
            cached_kv_positions: list[int] = []
            cached_prefix_len = 0
            for nid in accepted_nodes:
                if nid in draft_cache_pos:
                    cached_kv_positions.append(draft_cache_pos[nid])
                    cached_prefix_len += 1
                else:
                    break
            uncached_suffix = accepted_nodes[cached_prefix_len:]
            compact_cache_positions(draft_cache, old_len, cached_kv_positions)
            if uncached_suffix:
                draft_model(
                    input_ids=torch.tensor(
                        [[tree_tokens[nid] for nid in uncached_suffix]],
                        device=device,
                        dtype=torch.long,
                    ),
                    past_key_values=draft_cache,
                    use_cache=True,
                )
            assert target_cache.get_seq_length() == old_len + len(accepted_nodes)
            assert draft_cache.get_seq_length() == old_len + len(accepted_nodes)

        rounds.append(
            {
                "tokens_emitted": tokens_emitted,
                "draft_ms": draft_ms,
                "verify_ms": verify_ms,
                "init_nodes": m,
                **info,
            }
        )

    del target_cache, draft_cache
    res = _summarize_spec(engine, generated, prefill_ms, rounds)
    res["pld_fast_path_rounds"] = pld_rounds
    res["conf_gated_rounds"] = conf_rounds
    res["pld_accepted_total"] = pld_accepted
    res["neural_accepted_total"] = neural_accepted
    return res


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
    out_path = base_dir / "results" / "path_b_phase4_ev_ebat.json"
    step2_path = base_dir / "results" / "test_moe_phase4.json"
    device = "cuda:0"

    # Decide L1=3, L2=0 vs L1=3, L2=16 empirically based on Step 2 winner
    step2_data = json.loads(step2_path.read_text(encoding="utf-8"))
    l12_won = bool(step2_data["l12_faster_p1"] and step2_data["l12_faster_p2"])
    chosen_ram_slots = 16 if l12_won else 0
    cache_desc = "L1=3, L2=16" if l12_won else "L1=3, L2=0 (Step 2 Winner)"
    print(f"Using cache config from Step 2 winner: {cache_desc}")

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

    engine = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_slots_per_layer=3,
        ram_slots_per_layer=chosen_ram_slots,
        min_free_ram_gib=2.2,
        device=device,
    )
    wc = DynamicCache()
    engine.forward_tokens(
        torch.tensor([prompts[0]["prompt_ids"][:8]], device=device, dtype=torch.long),
        wc,
        return_all_logits=False,
        return_argmax_only=True,
    )
    del wc

    results: dict[str, dict[str, Any]] = {}
    nospec_ref: dict[str, list[int]] = {}
    nospec_toks_s: dict[str, float] = {}

    # 1. No-Spec Baseline
    print(f"\n=== Config 1: No-Spec ({cache_desc}) ===")
    results["nospec"] = {}
    for p in prompts:
        pid = p["id"]
        engine.reset_cache()
        res, wall_s, tel = _run_monitored(
            lambda pids=p["prompt_ids"]: run_no_spec(engine, pids, max_new_tokens=64, device=device)  # type: ignore[misc]
        )
        tok_s = 64.0 / wall_s
        gen_ids = res["generated_token_ids"]
        nospec_ref[pid] = gen_ids
        nospec_toks_s[pid] = tok_s
        assert tel["vram_peak_mib"] < 2048.0
        assert tel["avail_ram_floor_mib"] > 2560.0
        results["nospec"][pid] = {
            "label": f"No-Spec ({cache_desc})",
            "wall_time_s": wall_s,
            "throughput_tok_s": tok_s,
            "speedup_vs_nospec": 1.0,
            "prefix_match": 64,
            "exact_match": 64,
            "decoded_text": tok.decode(gen_ids, skip_special_tokens=True),
            **tel,
            **res,
        }
        print(
            f"  [nospec | {pid}] tok/s={tok_s:.4f} | cold_e/L={res['mean_cold_ssd_experts_per_layer']:.2f} | "
            f"L1={res['l1_hit_rate_pct']:.1f}% L2={res['l2_hit_rate_pct']:.1f}% | "
            f"v={res['avg_verify_ms']:.1f}ms | vram={tel['vram_peak_mib']:.0f} MiB ({tel['vram_peak_pct_4096']:.2f}%) | "
            f"avail={tel['avail_ram_floor_mib']:.0f} MiB"
        )

    print("\n=== Loading Qwen3-0.6B Draft Model ===")
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), dtype=torch.bfloat16, device_map="cuda:0"
    )
    draft_model.eval()

    spec_configs = [
        ("naive_tree32", "Naive Unpruned Tree-32", "naive", 0.0),
        ("hardcap_ebat_b14", "Hard-Cap EBAT Tree-32+PLD (B_cold=14)", "hardcap", 14.0),
        ("ev_ebat_008", "EV-EBAT + Conf-Gated + PLD (lambda=0.08)", "ev_ebat", 0.08),
        ("ev_ebat_012", "EV-EBAT + Conf-Gated + PLD (lambda=0.12)", "ev_ebat", 0.12),
    ]

    for cfg_key, label, kind, param in spec_configs:
        print(f"\n=== Config: {label} ===")
        results[cfg_key] = {}
        for p in prompts:
            pid = p["id"]
            engine.reset_cache()
            if kind == "naive":
                res, wall_s, tel = _run_monitored(
                    lambda pids=p["prompt_ids"]: run_naive_or_hardcap_tree32(  # type: ignore[misc]
                        draft_model, engine, pids, use_hardcap=False, max_new_tokens=64, device=device
                    )
                )
            elif kind == "hardcap":
                res, wall_s, tel = _run_monitored(
                    lambda pids=p["prompt_ids"], b=int(param): run_naive_or_hardcap_tree32(  # type: ignore[misc]
                        draft_model,
                        engine,
                        pids,
                        use_hardcap=True,
                        cold_budget=b,
                        min_spine_nodes=3,
                        max_new_tokens=64,
                        device=device,
                    )
                )
            else:
                res, wall_s, tel = _run_monitored(
                    lambda pids=p["prompt_ids"], lam=float(param): run_ev_ebat_spec(  # type: ignore[misc]
                        draft_model,
                        engine,
                        pids,
                        ev_lambda=lam,
                        max_cold_cap=24,
                        min_spine_nodes=2,
                        max_new_tokens=64,
                        device=device,
                    )
                )
            tok_s = 64.0 / wall_s
            speedup = tok_s / nospec_toks_s[pid]
            gen_ids = res["generated_token_ids"]
            pref_m, ex_m = match_stats(gen_ids, nospec_ref[pid])
            assert tel["vram_peak_mib"] < 2048.0, f"VRAM exceeded 2048 MiB: {tel['vram_peak_mib']}"
            assert tel["avail_ram_floor_mib"] > 2560.0, f"RAM floor < 2.5 GiB: {tel['avail_ram_floor_mib']}"
            results[cfg_key][pid] = {
                "label": label,
                "wall_time_s": wall_s,
                "throughput_tok_s": tok_s,
                "speedup_vs_nospec": speedup,
                "prefix_match": pref_m,
                "exact_match": ex_m,
                "decoded_text": tok.decode(gen_ids, skip_special_tokens=True),
                **tel,
                **res,
            }
            print(
                f"  [{cfg_key} | {pid}] match={ex_m}/64 | tok/s={tok_s:.4f} ({speedup:.2f}x) | "
                f"acc={res['avg_accepted_per_sweep_with_bonus']:.2f} | "
                f"init={res['avg_init_nodes']:.1f} surv(L0->L47)={res['avg_surviving_l0']:.1f}->{res['avg_surviving_l47']:.1f} | "
                f"cold_e/L={res['mean_cold_ssd_experts_per_layer']:.2f} | "
                f"L1={res['l1_hit_rate_pct']:.1f}% L2={res['l2_hit_rate_pct']:.1f}% | "
                f"ssd={res['ssd_mib_per_sweep']:.1f} MiB | d={res['avg_draft_ms']:.1f}ms v={res['avg_verify_ms']:.1f}ms | "
                f"vram={tel['vram_peak_mib']:.0f} MiB ({tel['vram_peak_pct_4096']:.2f}%) | avail={tel['avail_ram_floor_mib']:.0f} MiB"
            )

    payload = {
        "cache_config": {
            "vram_slots_per_layer": engine.vram_slots_per_layer,
            "actual_ram_slots_per_layer": engine.actual_ram_slots_per_layer,
            "step2_l12_won": l12_won,
            "cache_desc": cache_desc,
        },
        "step2_summary": {
            "l1_only_tok_s": {k: step2_data["l1_only"][k]["throughput_tok_s"] for k in ("p1_prose", "p2_code")},
            "zero_d2h_l1_l2_tok_s": {k: step2_data["zero_d2h_l1_l2"][k]["throughput_tok_s"] for k in ("p1_prose", "p2_code")},
            "ev_ebat_unit_test": step2_data["ev_ebat_unit_test"],
        },
        "benchmarks": results,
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
