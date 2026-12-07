"""Path B Phase 5 Step 3: Two-Track MoE Showdown on Qwen3-30B-A3B-bnb-4bit."""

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
from bench_moe_phase3 import match_stats
from bench_moe_phase4_ev_ebat import collect_pld_chains_p4, draft_conf_gated_or_pld
from lazy_moe_engine import LazyMoEEngine, compact_moe_cache
from test_tree_attn import compact_cache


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


def _summarize_sweeps(
    engine: LazyMoEEngine,
    generated: list[int],
    prefill_ms: float,
    rounds: list[dict[str, Any]],
    include_prefill_sweep: bool = False,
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
        "total_ssd_sweeps": n_r if include_prefill_sweep else 1 + n_r,
        "avg_accepted_per_sweep_with_bonus": sum(int(r["tokens_emitted"]) for r in rounds) / n_r,
        "avg_init_nodes": statistics.mean(int(r["init_nodes"]) for r in rounds),
        "avg_surviving_l0": statistics.mean(int(r["surviving_l0"]) for r in rounds),
        "avg_surviving_l47": statistics.mean(int(r["surviving_l47"]) for r in rounds),
        "total_free_riders_kept": sum(int(r["free_riders_kept"]) for r in rounds),
        "mean_cold_ssd_experts_per_layer": tot_cold / (engine.num_hidden_layers * n_r),
        "l1_hit_rate_pct": (tot_l1 / tot_acc * 100.0) if tot_acc else 0.0,
        "l2_hit_rate_pct": (tot_l2 / tot_acc * 100.0) if tot_acc else 0.0,
        "ssd_mib_per_sweep": sum(float(r["ssd_mib_read"]) for r in rounds) / n_r,
        "avg_draft_ms": statistics.mean(float(r["draft_ms"]) for r in rounds),
        "avg_verify_ms": statistics.mean(float(r["verify_ms"]) for r in rounds),
    }


@torch.no_grad()
def run_no_spec(
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    max_new_tokens: int,
    device: str = "cuda:0",
) -> dict[str, Any]:
    cache = DynamicCache()
    cur = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    generated: list[int] = []
    rounds: list[dict[str, Any]] = []
    for _ in range(max_new_tokens):
        nxt, info = engine.forward_tokens(
            cur, cache, return_all_logits=False, return_argmax_only=True
        )
        generated.append(int(nxt[0, 0].item()))
        rounds.append(
            {
                "tokens_emitted": 1,
                "draft_ms": 0.0,
                "verify_ms": float(info["sweep_ms"]),
                "init_nodes": 1,
                "surviving_l0": 1,
                "surviving_l47": 1,
                "free_riders_kept": 0,
                **info,
            }
        )
        cur = nxt
    del cache
    return _summarize_sweeps(engine, generated, 0.0, rounds, include_prefill_sweep=True)


@torch.no_grad()
def run_zero_draft_pld(
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    max_new_tokens: int,
    device: str = "cuda:0",
) -> dict[str, Any]:
    prompt_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    target_cache = DynamicCache()
    t_pre0 = time.perf_counter()
    first_t, _ = engine.forward_tokens(
        prompt_t, target_cache, return_all_logits=False, return_argmax_only=True
    )
    first_tok = int(first_t[0, 0].item())
    torch.cuda.synchronize(0)
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    generated = [first_tok]
    cur_tok = first_tok
    rounds: list[dict[str, Any]] = []
    pld_triggers = 0
    pld_accepted = 0

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        remaining = max_new_tokens - len(generated)

        t_d0 = time.perf_counter()
        chains = (
            collect_pld_chains_p4(
                history=prompt_ids + generated,
                remaining=remaining,
                max_matches=1,
                max_cont_len=12,
            )
            if remaining >= 2
            else []
        )
        valid_chain = chains[0][1] if (chains and chains[0][0] >= 3 and len(chains[0][1]) >= 3) else None
        draft_ms = (time.perf_counter() - t_d0) * 1000.0

        t_v0 = time.perf_counter()
        if valid_chain is None:
            nxt, info = engine.forward_tokens(
                torch.tensor([[cur_tok]], device=device, dtype=torch.long),
                target_cache,
                return_all_logits=False,
                return_argmax_only=True,
            )
            verify_ms = (time.perf_counter() - t_v0) * 1000.0
            bonus_tok = int(nxt[0, 0].item())
            generated.append(bonus_tok)
            cur_tok = bonus_tok
            rounds.append(
                {
                    "tokens_emitted": 1,
                    "draft_ms": draft_ms,
                    "verify_ms": verify_ms,
                    "init_nodes": 1,
                    "surviving_l0": 1,
                    "surviving_l47": 1,
                    "free_riders_kept": 0,
                    **info,
                }
            )
        else:
            pld_triggers += 1
            seq = [cur_tok] + valid_chain
            t_preds_t, info = engine.forward_tokens(
                torch.tensor([seq], device=device, dtype=torch.long),
                target_cache,
                return_all_logits=True,
                return_argmax_only=True,
            )
            verify_ms = (time.perf_counter() - t_v0) * 1000.0
            t_preds = t_preds_t[0].tolist()
            n_acc = 0
            for j in range(len(valid_chain)):
                if int(t_preds[j]) == seq[j + 1]:
                    n_acc += 1
                else:
                    break
            bonus_tok = int(t_preds[n_acc])
            accepted_nodes = list(range(n_acc + 1))
            emitted = seq[1 : 1 + n_acc] + [bonus_tok]
            tokens_emitted = min(len(emitted), remaining)
            generated.extend(emitted[:tokens_emitted])
            pld_accepted += min(n_acc, remaining)
            cur_tok = bonus_tok

            if len(generated) < max_new_tokens:
                compact_cache(target_cache, old_len, accepted_nodes)
                assert target_cache.get_seq_length() == old_len + len(accepted_nodes)

            m = len(seq)
            rounds.append(
                {
                    "tokens_emitted": tokens_emitted,
                    "draft_ms": draft_ms,
                    "verify_ms": verify_ms,
                    "init_nodes": m,
                    "surviving_l0": m,
                    "surviving_l47": m,
                    "free_riders_kept": 0,
                    **info,
                }
            )

    del target_cache
    res = _summarize_sweeps(engine, generated, prefill_ms, rounds)
    res["pld_trigger_sweeps"] = pld_triggers
    res["pld_tokens_accepted"] = pld_accepted
    return res


@torch.no_grad()
def run_linear_k8_no_shed(
    draft_model: AutoModelForCausalLM,
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    max_new_tokens: int,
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
        k_now = min(8, max(0, remaining - 1))

        torch.cuda.synchronize(0)
        t_d0 = time.perf_counter()
        draft_seq = [cur_tok]
        d_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
        for _ in range(k_now):
            d_out = draft_model(input_ids=d_in, past_key_values=draft_cache, use_cache=True)
            nxt_d = int(d_out.logits[0, -1].argmax().item())
            draft_seq.append(nxt_d)
            d_in = torch.tensor([[nxt_d]], device=device, dtype=torch.long)
        if k_now == 0:
            draft_model(input_ids=d_in, past_key_values=draft_cache, use_cache=True)
        torch.cuda.synchronize(0)
        draft_ms = (time.perf_counter() - t_d0) * 1000.0

        t_v0 = time.perf_counter()
        t_preds_t, info = engine.forward_tokens(
            torch.tensor([draft_seq], device=device, dtype=torch.long),
            target_cache,
            return_all_logits=True,
            return_argmax_only=True,
        )
        t_preds = t_preds_t[0].tolist()
        verify_ms = (time.perf_counter() - t_v0) * 1000.0

        n_acc = 0
        for j in range(k_now):
            if int(t_preds[j]) == draft_seq[j + 1]:
                n_acc += 1
            else:
                break
        bonus_tok = int(t_preds[n_acc])
        accepted_nodes = list(range(n_acc + 1))
        emitted = draft_seq[1 : 1 + n_acc] + [bonus_tok]
        tokens_emitted = min(len(emitted), remaining)
        generated.extend(emitted[:tokens_emitted])
        cur_tok = bonus_tok

        if len(generated) < max_new_tokens:
            compact_cache(target_cache, old_len, accepted_nodes)
            keep_d = min(len(accepted_nodes), draft_cache.get_seq_length() - old_len)
            compact_cache(draft_cache, old_len, list(range(keep_d)))
            if keep_d < len(accepted_nodes):
                draft_model(
                    input_ids=torch.tensor(
                        [[draft_seq[idx] for idx in accepted_nodes[keep_d:]]],
                        device=device,
                        dtype=torch.long,
                    ),
                    past_key_values=draft_cache,
                    use_cache=True,
                )
            assert target_cache.get_seq_length() == old_len + len(accepted_nodes)
            assert draft_cache.get_seq_length() == old_len + len(accepted_nodes)

        m = len(draft_seq)
        rounds.append(
            {
                "tokens_emitted": tokens_emitted,
                "draft_ms": draft_ms,
                "verify_ms": verify_ms,
                "init_nodes": m,
                "surviving_l0": m,
                "surviving_l47": m,
                "free_riders_kept": 0,
                **info,
            }
        )

    del target_cache, draft_cache
    return _summarize_sweeps(engine, generated, prefill_ms, rounds)


@torch.no_grad()
def run_subtree_ev_ebat(
    draft_model: AutoModelForCausalLM,
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    drafter_mode: str,
    max_new_tokens: int,
    ev_lambda: float = 0.25,
    max_cold_cap: int = 28,
    min_spine_nodes: int = 2,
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
    pld_accepted = 0
    neural_accepted = 0

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        assert draft_cache.get_seq_length() == old_len
        remaining = max_new_tokens - len(generated)

        torch.cuda.synchronize(0)
        t_d0 = time.perf_counter()
        if drafter_mode == "conf_tree_pld":
            (
                tree_tokens,
                parents,
                node_probs,
                node_source,
                draft_cache_pos,
                _,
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
        elif drafter_mode == "linear_k8_pld":
            tree_tokens = [cur_tok]
            parents = [-1]
            node_probs = [1.0]
            node_source = ["root"]
            draft_cache_pos: dict[int, int] = {}

            k_now = min(8, max(0, remaining - 1))
            d_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
            cur_p = 1.0
            if k_now == 0:
                draft_model(input_ids=d_in, past_key_values=draft_cache, use_cache=True)
                draft_cache_pos[0] = old_len
            else:
                for step in range(k_now):
                    cur_len = draft_cache.get_seq_length()
                    d_out = draft_model(
                        input_ids=d_in, past_key_values=draft_cache, use_cache=True
                    )
                    draft_cache_pos[step] = cur_len
                    probs = torch.softmax(d_out.logits[0, -1].float(), dim=-1)
                    top_p, top_id = probs.max(dim=-1)
                    cur_p *= float(top_p.item())
                    nxt_d = int(top_id.item())
                    tree_tokens.append(nxt_d)
                    parents.append(step)
                    node_probs.append(cur_p)
                    node_source.append("neural")
                    d_in = torch.tensor([[nxt_d]], device=device, dtype=torch.long)

            pld_chains = (
                collect_pld_chains_p4(
                    history=prompt_ids + generated,
                    remaining=remaining,
                    max_matches=1,
                    max_cont_len=16,
                )
                if remaining >= 2
                else []
            )
            if pld_chains:
                children_map = {
                    (parents[idx], tree_tokens[idx]): idx
                    for idx in range(1, len(tree_tokens))
                }
                u = 0
                grafted = 0
                for step_i, tok_id in enumerate(pld_chains[0][1]):
                    pld_prob = 0.90 * (0.96 ** step_i)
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
                        node_probs.append(pld_prob)
                        node_source.append("pld")
                        children_map[(u, tok_id)] = new_idx
                        grafted += 1
                        u = new_idx
        else:
            raise ValueError(f"Unknown drafter_mode: {drafter_mode}")

        torch.cuda.synchronize(0)
        draft_ms = (time.perf_counter() - t_d0) * 1000.0
        m = len(tree_tokens)
        node_priorities = [float("inf")] + [
            math.log(max(p, 1e-12)) for p in node_probs[1:]
        ]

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
            subtree_ev=True,
            sunk_cost_decay=True,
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
                "surviving_l0": info["surviving_by_layer"][0],
                "surviving_l47": info["surviving_by_layer"][3],
                "free_riders_kept": info["free_riders_kept"],
                **info,
            }
        )

    del target_cache, draft_cache
    res = _summarize_sweeps(engine, generated, prefill_ms, rounds)
    res["pld_accepted_total"] = pld_accepted
    res["neural_accepted_total"] = neural_accepted
    return res


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "models" / "qwen3-30b-a3b-bnb-4bit"
    slab_dir = base_dir / "slabs" / "qwen3-30b-a3b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    phase4_path = base_dir / "results" / "path_b_phase4_ev_ebat.json"
    out_path = base_dir / "results" / "path_b_phase5_showdown.json"
    device = "cuda:0"

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    prompts = [
        {
            "id": "p1_prose",
            "label": "P1: Prose (64)",
            "max_new_tokens": 64,
            "prompt": (
                "Explain how multi-level page tables and TLBs work together in modern CPUs, "
                "and why huge pages reduce TLB misses."
            ),
        },
        {
            "id": "p2_code",
            "label": "P2: Code (64)",
            "max_new_tokens": 64,
            "prompt": (
                "Write a clean, well-typed Python implementation of an LRU cache with O(1) get "
                "and put using a doubly linked list and hash map. Output ONLY the Python code."
            ),
        },
        {
            "id": "p3_edit",
            "label": "P3: JSON Edit (64)",
            "max_new_tokens": 64,
            "prompt": (
                "Update ONLY port to 9090 and max_connections to 512 in this JSON config, "
                "keeping every other field identical. Output ONLY the JSON:\n\n"
                '{"service": "edge-router", "host": "0.0.0.0", "port": 8080, '
                '"tls_enabled": true, "max_connections": 128, "idle_timeout_sec": 45, "log_level": "info"}'
            ),
        },
        {
            "id": "p4_code_refactor",
            "label": "P4: Code Refactor (128)",
            "max_new_tokens": 128,
            "prompt": (
                "Refactor the Python module below to add full type annotations, input "
                "validation, explicit error messages, and clean docstrings while preserving "
                "all function names, parameter names, and dictionary keys. Output ONLY the "
                "refactored Python code inside a single ```python code block with no preamble:\n\n"
                "```python\n"
                "def normalize_readings(sensor_readings, scale_factor=1.0, offset=0.0):\n"
                "    results = []\n"
                "    for reading in sensor_readings:\n"
                "        adjusted = (reading * scale_factor) + offset\n"
                "        results.append(adjusted)\n"
                "    return results\n\n"
                "def summarize_readings(sensor_readings, scale_factor=1.0, offset=0.0):\n"
                "    normalized = normalize_readings(sensor_readings, scale_factor, offset)\n"
                "    total = sum(normalized)\n"
                "    count = len(normalized)\n"
                "    return {\n"
                "        'count': count,\n"
                "        'mean': total / count,\n"
                "        'min': min(normalized),\n"
                "        'max': max(normalized),\n"
                "    }\n"
                "```"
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

    p4_data = json.loads(phase4_path.read_text(encoding="utf-8"))
    phase4_baseline_tok_s: dict[str, float] = {
        pid: float(p4_data["benchmarks"]["nospec"][pid]["throughput_tok_s"])
        for pid in ("p1_prose", "p2_code", "p3_edit")
    }

    results: dict[str, dict[str, Any]] = {}
    ref_ids: dict[str, list[int]] = {}

    def _record_and_print(
        cfg_key: str,
        p: dict[str, Any],
        res: dict[str, Any],
        wall_s: float,
        tel: dict[str, Any],
        is_ref: bool = False,
    ) -> None:
        pid = str(p["id"])
        max_toks = int(p["max_new_tokens"])
        tok_s = max_toks / wall_s
        gen_ids = res["generated_token_ids"]
        if is_ref:
            ref_ids[pid] = gen_ids
        pref_m, ex_m = match_stats(gen_ids, ref_ids[pid])
        base_s = phase4_baseline_tok_s.get(pid)
        speedup = (tok_s / base_s) if base_s else 1.0
        assert tel["vram_peak_mib"] < 2048.0, f"VRAM >= 2048 MiB: {tel['vram_peak_mib']}"
        assert tel["avail_ram_floor_mib"] > 3072.0, f"Avail RAM <= 3 GiB: {tel['avail_ram_floor_mib']}"
        results.setdefault(cfg_key, {})[pid] = {
            "max_new_tokens": max_toks,
            "wall_time_s": wall_s,
            "throughput_tok_s": tok_s,
            "speedup_vs_phase4_nospec_l1_3": speedup,
            "prefix_match": pref_m,
            "exact_match": ex_m,
            "decoded_text": tok.decode(gen_ids, skip_special_tokens=True),
            **tel,
            **res,
        }
        print(
            f"  [{cfg_key} | {pid}] match={ex_m}/{max_toks} | tok/s={tok_s:.4f} ({speedup:.2f}x) | "
            f"acc={res['avg_accepted_per_sweep_with_bonus']:.2f} | "
            f"L1={res['l1_hit_rate_pct']:.1f}% | cold_e/L={res['mean_cold_ssd_experts_per_layer']:.2f} | "
            f"ssd={res['ssd_mib_per_sweep']:.1f} MiB | d={res['avg_draft_ms']:.1f}ms v={res['avg_verify_ms']:.1f}ms | "
            f"vram={tel['vram_peak_mib']:.0f} MiB ({tel['vram_peak_pct_4096']:.2f}%) | avail={tel['avail_ram_floor_mib']:.0f} MiB"
        )

    # ================= TRACK A: Zero-Draft L1=8 =================
    # 1. TrackA_NoSpec_L1_8_LRU
    print("=== Track A1: TrackA_NoSpec_L1_8_LRU (L1=8, L2=0, policy=lru) ===")
    eng_a_lru = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_slots_per_layer=8,
        ram_slots_per_layer=0,
        cache_policy="lru",
        device=device,
    )
    wc = DynamicCache()
    eng_a_lru.forward_tokens(
        torch.tensor([prompts[0]["prompt_ids"][:8]], device=device, dtype=torch.long),
        wc,
        return_all_logits=False,
        return_argmax_only=True,
    )
    del wc
    for p in prompts:
        eng_a_lru.reset_cache()
        res, w, tel = _run_monitored(
            lambda pr=p: run_no_spec(eng_a_lru, pr["prompt_ids"], pr["max_new_tokens"], device)  # type: ignore[misc]
        )
        pid = str(p["id"])
        # Populate ref_ids first so Phase 4 baseline can also run below for P4
        ref_ids[pid] = res["generated_token_ids"]
        if pid not in phase4_baseline_tok_s:
            # Measure Phase 4 No-Spec L1=3 on P4 after closing Track A, fill placeholder now & patch later
            phase4_baseline_tok_s[pid] = float("nan")
        _record_and_print("TrackA_NoSpec_L1_8_LRU", p, res, w, tel, is_ref=True)

    eng_a_lru.close()
    del eng_a_lru
    gc.collect()
    torch.cuda.empty_cache()

    # 2 & 3. TrackA_NoSpec_L1_8_LFU & TrackA_ZeroDraft_PLD_L1_8_LFU
    eng_a_lfu = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_slots_per_layer=8,
        ram_slots_per_layer=0,
        cache_policy="lfu_probation",
        device=device,
    )
    wc = DynamicCache()
    eng_a_lfu.forward_tokens(
        torch.tensor([prompts[0]["prompt_ids"][:8]], device=device, dtype=torch.long),
        wc,
        return_all_logits=False,
        return_argmax_only=True,
    )
    del wc

    print("\n=== Track A2: TrackA_NoSpec_L1_8_LFU (L1=8, L2=0, policy=lfu_probation) ===")
    for p in prompts:
        eng_a_lfu.reset_cache()
        res, w, tel = _run_monitored(
            lambda pr=p: run_no_spec(eng_a_lfu, pr["prompt_ids"], pr["max_new_tokens"], device)  # type: ignore[misc]
        )
        _record_and_print("TrackA_NoSpec_L1_8_LFU", p, res, w, tel)

    print("\n=== Track A3: TrackA_ZeroDraft_PLD_L1_8_LFU ===")
    for p in prompts:
        eng_a_lfu.reset_cache()
        res, w, tel = _run_monitored(
            lambda pr=p: run_zero_draft_pld(eng_a_lfu, pr["prompt_ids"], pr["max_new_tokens"], device)  # type: ignore[misc]
        )
        _record_and_print("TrackA_ZeroDraft_PLD_L1_8_LFU", p, res, w, tel)

    eng_a_lfu.close()
    del eng_a_lfu
    gc.collect()
    torch.cuda.empty_cache()

    # ================= Measure Phase 4 L1=3 LRU baseline on P4 before loading 0.6B =================
    print("\n=== Measuring Phase 4 No-Spec L1=3 Baseline on P4 (128 tokens) ===")
    eng_b_lru_ref = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_slots_per_layer=3,
        ram_slots_per_layer=0,
        cache_policy="lru",
        device=device,
    )
    p4_prompt = prompts[3]
    res_p4, w_p4, tel_p4 = _run_monitored(
        lambda: run_no_spec(eng_b_lru_ref, p4_prompt["prompt_ids"], p4_prompt["max_new_tokens"], device)  # type: ignore[arg-type]
    )
    p4_tok_s = 128.0 / w_p4
    phase4_baseline_tok_s["p4_code_refactor"] = p4_tok_s
    print(
        f"  [Phase4_NoSpec_L1_3_LRU | p4_code_refactor] tok/s={p4_tok_s:.4f} | "
        f"L1={res_p4['l1_hit_rate_pct']:.1f}% | cold_e/L={res_p4['mean_cold_ssd_experts_per_layer']:.2f} | "
        f"vram={tel_p4['vram_peak_mib']:.0f} MiB"
    )
    # Retroactively update speedup_vs_phase4_nospec_l1_3 for P4 in Track A results
    for cfg_key in ("TrackA_NoSpec_L1_8_LRU", "TrackA_NoSpec_L1_8_LFU", "TrackA_ZeroDraft_PLD_L1_8_LFU"):
        r_rec = results[cfg_key]["p4_code_refactor"]
        r_rec["speedup_vs_phase4_nospec_l1_3"] = r_rec["throughput_tok_s"] / p4_tok_s
    eng_b_lru_ref.close()
    del eng_b_lru_ref
    gc.collect()
    torch.cuda.empty_cache()

    # ================= TRACK B: 0.6B Draft + L1=3 LFU-Probation =================
    print("\n=== Initializing Track B: L1=3/layer LFU-Probation + Qwen3-0.6B ===")
    eng_b = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=4,
        vram_slots_per_layer=3,
        ram_slots_per_layer=0,
        cache_policy="lfu_probation",
        device=device,
    )
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), dtype=torch.bfloat16, device_map="cuda:0"
    )
    draft_model.eval()
    wc = DynamicCache()
    eng_b.forward_tokens(
        torch.tensor([prompts[0]["prompt_ids"][:8]], device=device, dtype=torch.long),
        wc,
        return_all_logits=False,
        return_argmax_only=True,
    )
    del wc

    print("\n=== Track B4: TrackB_Fast_Linear_K8 ===")
    for p in prompts:
        eng_b.reset_cache()
        res, w, tel = _run_monitored(
            lambda pr=p: run_linear_k8_no_shed(draft_model, eng_b, pr["prompt_ids"], pr["max_new_tokens"], device)  # type: ignore[misc]
        )
        _record_and_print("TrackB_Fast_Linear_K8", p, res, w, tel)

    print("\n=== Track B5: TrackB_Subtree_SunkCost_EV_EBAT_LinearK8_PLD ===")
    for p in prompts:
        eng_b.reset_cache()
        res, w, tel = _run_monitored(
            lambda pr=p: run_subtree_ev_ebat(
                draft_model,
                eng_b,
                pr["prompt_ids"],  # type: ignore[arg-type]
                drafter_mode="linear_k8_pld",
                max_new_tokens=pr["max_new_tokens"],  # type: ignore[arg-type]
                ev_lambda=0.25,
                max_cold_cap=28,
                min_spine_nodes=2,
                device=device,
            )
        )
        _record_and_print("TrackB_Subtree_SunkCost_EV_EBAT_LinearK8_PLD", p, res, w, tel)

    print("\n=== Track B6: TrackB_Subtree_SunkCost_EV_EBAT_ConfTree_PLD ===")
    for p in prompts:
        eng_b.reset_cache()
        res, w, tel = _run_monitored(
            lambda pr=p: run_subtree_ev_ebat(
                draft_model,
                eng_b,
                pr["prompt_ids"],  # type: ignore[arg-type]
                drafter_mode="conf_tree_pld",
                max_new_tokens=pr["max_new_tokens"],  # type: ignore[arg-type]
                ev_lambda=0.25,
                max_cold_cap=28,
                min_spine_nodes=2,
                device=device,
            )
        )
        _record_and_print("TrackB_Subtree_SunkCost_EV_EBAT_ConfTree_PLD", p, res, w, tel)

    step2_path = base_dir / "results" / "test_moe_phase5.json"
    step2_rec = json.loads(step2_path.read_text(encoding="utf-8")) if step2_path.exists() else None

    payload = {
        "phase4_nospec_l1_3_baselines": phase4_baseline_tok_s,
        "phase4_p4_extra_details": {
            "throughput_tok_s": p4_tok_s,
            "l1_hit_rate_pct": res_p4["l1_hit_rate_pct"],
            "mean_cold_ssd_experts_per_layer": res_p4["mean_cold_ssd_experts_per_layer"],
            "ssd_mib_per_sweep": res_p4["ssd_mib_per_sweep"],
            "avg_verify_ms": res_p4["avg_verify_ms"],
            "vram_peak_mib": tel_p4["vram_peak_mib"],
            "vram_peak_pct_4096": tel_p4["vram_peak_pct_4096"],
            "avail_ram_floor_mib": tel_p4["avail_ram_floor_mib"],
            "exact_match": match_stats(res_p4["generated_token_ids"], ref_ids["p4_code_refactor"])[1],
        },
        "step2_verification": step2_rec,
        "showdown": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {out_path}")

    del draft_model
    eng_b.close()
    del eng_b
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
