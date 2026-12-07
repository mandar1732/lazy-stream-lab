"""Path B Phase 2 Step 4: No-Spec Zipfian VRAM Cache Curve & Empirical MoE SSD Fan-Out Wall."""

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
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from bench_llamacpp_32b import CoResidencyMonitor
from bench_tree_scale_32b import draft_tree_priority_frontier
from lazy_moe_engine import LazyMoEEngine
from test_tree_attn import build_tree_mask_and_pos, compact_cache

TREE_WIDTHS = {
    "tree_16": [3, 5, 4, 3],
    "tree_32": [4, 7, 8, 7, 5],
    "tree_64": [6, 10, 11, 10, 9, 7, 6, 4],
}


@torch.no_grad()
def run_moe_no_spec(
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
        sweeps.append(
            {
                "sweep_ms": float(info["sweep_ms"]),
                "total_unique_experts": int(info["total_unique_experts"]),
                "vram_cache_hits": int(info["vram_cache_hits"]),
                "ssd_cold_reads": int(info["ssd_cold_reads"]),
                "ssd_mib_read": float(info["ssd_mib_read"]),
            }
        )
        cur = nxt

    del cache
    n_sw = len(sweeps)
    tot_uniq = sum(s["total_unique_experts"] for s in sweeps)
    tot_hits = sum(s["vram_cache_hits"] for s in sweeps)
    tot_cold = sum(s["ssd_cold_reads"] for s in sweeps)
    tot_hm = tot_hits + tot_cold
    return {
        "generated_token_ids": generated,
        "total_ssd_sweeps": n_sw,
        "verify_sweeps": n_sw,
        "avg_accepted_per_sweep_with_bonus": 1.0,
        "mean_uniq_experts_per_layer": tot_uniq / (engine.num_hidden_layers * n_sw),
        "mean_cold_ssd_experts_per_layer": tot_cold / (engine.num_hidden_layers * n_sw),
        "vram_hit_rate_pct": (tot_hits / tot_hm * 100.0) if tot_hm else 0.0,
        "ssd_mib_per_sweep": sum(s["ssd_mib_read"] for s in sweeps) / n_sw,
        "avg_draft_ms": 0.0,
        "avg_verify_ms": statistics.mean(s["sweep_ms"] for s in sweeps),
    }


@torch.no_grad()
def run_moe_linear_spec(
    draft_model: AutoModelForCausalLM,
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    k_draft: int,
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
    rounds: list[dict[str, float | int]] = []

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        assert draft_cache.get_seq_length() == old_len
        remaining = max_new_tokens - len(generated)
        k_now = min(k_draft, max(0, remaining - 1))

        torch.cuda.synchronize(0)
        t_d0 = time.perf_counter()
        draft_seq = [cur_tok]
        d_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
        for _ in range(k_now):
            d_out = draft_model(input_ids=d_in, past_key_values=draft_cache, use_cache=True)
            nxt_d = int(d_out.logits[0, -1].argmax().item())
            draft_seq.append(nxt_d)
            d_in = torch.tensor([[nxt_d]], device=device, dtype=torch.long)
        torch.cuda.synchronize(0)
        draft_ms = (time.perf_counter() - t_d0) * 1000.0

        t_v0 = time.perf_counter()
        v_in = torch.tensor([draft_seq], device=device, dtype=torch.long)
        t_preds_t, info = engine.forward_tokens(
            v_in, target_cache, return_all_logits=True, return_argmax_only=True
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
            # Draft cache only stored k_now nodes (root + k_now - 1), or up to n_acc if n_acc < k_now
            keep_d = min(len(accepted_nodes), draft_cache.get_seq_length() - old_len)
            compact_cache(draft_cache, old_len, list(range(keep_d)))
            if keep_d < len(accepted_nodes):
                rem_ids = torch.tensor(
                    [[draft_seq[idx] for idx in accepted_nodes[keep_d:]]],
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
                "total_unique_experts": int(info["total_unique_experts"]),
                "vram_cache_hits": int(info["vram_cache_hits"]),
                "ssd_cold_reads": int(info["ssd_cold_reads"]),
                "ssd_mib_read": float(info["ssd_mib_read"]),
            }
        )

    del target_cache, draft_cache
    n_r = len(rounds)
    tot_uniq = sum(r["total_unique_experts"] for r in rounds)
    tot_hits = sum(r["vram_cache_hits"] for r in rounds)
    tot_cold = sum(r["ssd_cold_reads"] for r in rounds)
    tot_hm = tot_hits + tot_cold
    return {
        "generated_token_ids": generated,
        "prefill_ms": prefill_ms,
        "verify_sweeps": n_r,
        "total_ssd_sweeps": 1 + n_r,
        "avg_accepted_per_sweep_with_bonus": sum(r["tokens_emitted"] for r in rounds) / n_r,
        "mean_uniq_experts_per_layer": tot_uniq / (engine.num_hidden_layers * n_r),
        "mean_cold_ssd_experts_per_layer": tot_cold / (engine.num_hidden_layers * n_r),
        "vram_hit_rate_pct": (tot_hits / tot_hm * 100.0) if tot_hm else 0.0,
        "ssd_mib_per_sweep": sum(r["ssd_mib_read"] for r in rounds) / n_r,
        "avg_draft_ms": statistics.mean(r["draft_ms"] for r in rounds),
        "avg_verify_ms": statistics.mean(r["verify_ms"] for r in rounds),
    }


@torch.no_grad()
def run_moe_tree_spec(
    draft_model: AutoModelForCausalLM,
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    widths: list[int],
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
    rounds: list[dict[str, float | int]] = []

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        assert draft_cache.get_seq_length() == old_len
        remaining = max_new_tokens - len(generated)
        eff_widths = widths[: max(0, remaining - 1)]

        torch.cuda.synchronize(0)
        t_d0 = time.perf_counter()
        tree_tokens, parents, _, num_cached = draft_tree_priority_frontier(
            draft_model,
            draft_cache,
            cur_tok=cur_tok,
            old_len=old_len,
            widths=eff_widths,
            top_b=8,
            device=device,
        )
        torch.cuda.synchronize(0)
        draft_ms = (time.perf_counter() - t_d0) * 1000.0
        m = len(tree_tokens)

        t_v0 = time.perf_counter()
        tree_mask, tree_pos = build_tree_mask_and_pos(
            parents, old_len, device, torch.bfloat16
        )
        tree_ids = torch.tensor([tree_tokens], device=device, dtype=torch.long)
        t_preds_t, info = engine.forward_tokens(
            tree_ids,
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
                "total_unique_experts": int(info["total_unique_experts"]),
                "vram_cache_hits": int(info["vram_cache_hits"]),
                "ssd_cold_reads": int(info["ssd_cold_reads"]),
                "ssd_mib_read": float(info["ssd_mib_read"]),
            }
        )

    del target_cache, draft_cache
    n_r = len(rounds)
    tot_uniq = sum(r["total_unique_experts"] for r in rounds)
    tot_hits = sum(r["vram_cache_hits"] for r in rounds)
    tot_cold = sum(r["ssd_cold_reads"] for r in rounds)
    tot_hm = tot_hits + tot_cold
    return {
        "generated_token_ids": generated,
        "prefill_ms": prefill_ms,
        "verify_sweeps": n_r,
        "total_ssd_sweeps": 1 + n_r,
        "avg_accepted_per_sweep_with_bonus": sum(r["tokens_emitted"] for r in rounds) / n_r,
        "mean_uniq_experts_per_layer": tot_uniq / (engine.num_hidden_layers * n_r),
        "mean_cold_ssd_experts_per_layer": tot_cold / (engine.num_hidden_layers * n_r),
        "vram_hit_rate_pct": (tot_hits / tot_hm * 100.0) if tot_hm else 0.0,
        "ssd_mib_per_sweep": sum(r["ssd_mib_read"] for r in rounds) / n_r,
        "avg_draft_ms": statistics.mean(r["draft_ms"] for r in rounds),
        "avg_verify_ms": statistics.mean(r["verify_ms"] for r in rounds),
    }


def match_stats(ids: list[int], ref: list[int]) -> tuple[int, int]:
    prefix = 0
    for a, b in zip(ids, ref):
        if a == b:
            prefix += 1
        else:
            break
    exact = sum(1 for a, b in zip(ids, ref) if a == b)
    return prefix, exact


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "models" / "qwen3-30b-a3b-bnb-4bit"
    slab_dir = base_dir / "slabs" / "qwen3-30b-a3b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    out_path = base_dir / "results" / "path_b_phase2_fanout_wall.json"

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    prompts = [
        {
            "id": "p1_prose",
            "label": "P1: Prose",
            "prompt": "Explain how multi-level page tables and TLBs work together in modern CPUs, and why huge pages reduce TLB misses.",
        },
        {
            "id": "p2_code",
            "label": "P2: Code",
            "prompt": "Write a clean, well-typed Python implementation of an LRU cache with O(1) get and put using a doubly linked list and hash map. Output ONLY the Python code.",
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

    part_a: dict[str, dict[str, Any]] = {}
    nospec_ref: dict[str, list[int]] = {}
    nospec_128_toks_s: dict[str, float] = {}

    # Part A: No-Spec + Zipfian VRAM Cache Curve (0, 256, 128 — leave 128 loaded for Part B!)
    for cache_n in (0, 256, 128):
        print(f"\n=== Part A: No-Spec (vram_cache_experts={cache_n}) ===")
        engine = LazyMoEEngine(
            model_dir=model_dir,
            slab_dir=slab_dir,
            lm_head_chunks=4,
            vram_cache_experts=cache_n,
            device="cuda:0",
        )
        # 2-token warmup then reset_cache
        wc = DynamicCache()
        w_in = torch.tensor([prompts[0]["prompt_ids"][:8]], device="cuda:0", dtype=torch.long)  # type: ignore[arg-type]
        wn, _ = engine.forward_tokens(w_in, wc, return_all_logits=False, return_argmax_only=True)
        _, _ = engine.forward_tokens(wn, wc, return_all_logits=False, return_argmax_only=True)
        del wc, w_in, wn
        engine.reset_cache()
        gc.collect()
        torch.cuda.empty_cache()

        cfg_key = f"nospec_cache_{cache_n}"
        part_a[cfg_key] = {}
        for p in prompts:
            pid = p["id"]
            engine.reset_cache()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)

            mon = CoResidencyMonitor(target_pid=os.getpid(), interval_s=0.2)
            mon.start()
            t0 = time.perf_counter()
            res = run_moe_no_spec(engine, p["prompt_ids"], max_new_tokens=64)  # type: ignore[arg-type]
            torch.cuda.synchronize(0)
            wall_s = time.perf_counter() - t0
            mon.stop()
            tel = mon.summarize(wall_s)

            tok_s = 64.0 / wall_s
            gen_ids: list[int] = res["generated_token_ids"]
            if pid not in nospec_ref:
                nospec_ref[pid] = gen_ids
            pref_m, ex_m = match_stats(gen_ids, nospec_ref[pid])
            if cache_n == 128:
                nospec_128_toks_s[pid] = tok_s

            part_a[cfg_key][pid] = {
                "vram_cache_experts": cache_n,
                "wall_time_s": wall_s,
                "throughput_tok_s": tok_s,
                "prefix_match": pref_m,
                "exact_match": ex_m,
                "decoded_text": tok.decode(gen_ids, skip_special_tokens=True),
                **tel,
                **res,
            }
            print(
                f"  [{cfg_key} | {pid}] match={ex_m}/64 | tok/s={tok_s:.4f} | wall={wall_s:.2f}s | "
                f"cold_e/L={res['mean_cold_ssd_experts_per_layer']:.2f}/8 | "
                f"hit={res['vram_hit_rate_pct']:.1f}% | ssd_mib/sw={res['ssd_mib_per_sweep']:.2f} | "
                f"vram={tel['vram_peak_mib']} MiB ({tel['vram_peak_pct_4096']:.2f}%) | "
                f"avail_floor={tel['avail_ram_floor_mib']:.1f} MiB | pf/s={tel['page_faults_per_sec']:.1f}"
            )

        if cache_n != 128:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()

    # Keep cache=128 engine open for Part B!
    assert engine.vram_cache_experts == 128

    # Part B: Naive Unpruned Speculative Fan-Out Wall (0.6B draft on GPU + vram_cache=128)
    print("\n=== Part B: Loading Qwen3-0.6B Draft on GPU (with vram_cache=128) ===")
    draft_model = AutoModelForCausalLM.from_pretrained(str(draft_dir), device_map={"": 0})
    draft_model.eval()

    # Short warmup
    _ = run_moe_linear_spec(draft_model, engine, prompts[0]["prompt_ids"], k_draft=4, max_new_tokens=4)  # type: ignore[arg-type]
    engine.reset_cache()
    gc.collect()
    torch.cuda.empty_cache()

    part_b_configs = [
        ("linear_k4", "Naive Linear Spec (K=4)", "linear", 4),
        ("linear_k8", "Naive Linear Spec (K=8)", "linear", 8),
        ("tree_16", "Naive Tree-16", "tree", TREE_WIDTHS["tree_16"]),
        ("tree_32", "Naive Tree-32", "tree", TREE_WIDTHS["tree_32"]),
        ("tree_64", "Naive Tree-64", "tree", TREE_WIDTHS["tree_64"]),
    ]

    part_b: dict[str, dict[str, Any]] = {}
    for cid, label, kind, param in part_b_configs:
        print(f"\n=== Part B: {label} ===")
        part_b[cid] = {}
        for p in prompts:
            pid = p["id"]
            engine.reset_cache()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)

            mon = CoResidencyMonitor(target_pid=os.getpid(), interval_s=0.2)
            mon.start()
            t0 = time.perf_counter()
            if kind == "linear":
                res = run_moe_linear_spec(
                    draft_model, engine, p["prompt_ids"], k_draft=int(param), max_new_tokens=64  # type: ignore[arg-type]
                )
            else:
                res = run_moe_tree_spec(
                    draft_model, engine, p["prompt_ids"], widths=list(param), max_new_tokens=64  # type: ignore[arg-type]
                )
            torch.cuda.synchronize(0)
            wall_s = time.perf_counter() - t0
            mon.stop()
            tel = mon.summarize(wall_s)

            tok_s = 64.0 / wall_s
            speedup = tok_s / nospec_128_toks_s[pid]
            gen_ids = res["generated_token_ids"]
            pref_m, ex_m = match_stats(gen_ids, nospec_ref[pid])

            part_b[cid][pid] = {
                "label": label,
                "wall_time_s": wall_s,
                "throughput_tok_s": tok_s,
                "speedup_vs_nospec_cache128": speedup,
                "prefix_match": pref_m,
                "exact_match": ex_m,
                **tel,
                **res,
            }
            print(
                f"  [{cid} | {pid}] match={pref_m}/64 (ex={ex_m}/64) | tok/s={tok_s:.4f} ({speedup:.2f}x) | "
                f"avg_acc={res['avg_accepted_per_sweep_with_bonus']:.2f} | "
                f"K_uniq={res['mean_uniq_experts_per_layer']:.2f} | K_cold={res['mean_cold_ssd_experts_per_layer']:.2f} | "
                f"hit={res['vram_hit_rate_pct']:.1f}% | draft={res['avg_draft_ms']:.1f}ms | verify={res['avg_verify_ms']:.1f}ms | "
                f"vram={tel['vram_peak_mib']} MiB ({tel['vram_peak_pct_4096']:.2f}%) | "
                f"avail_floor={tel['avail_ram_floor_mib']:.1f} MiB"
            )

    engine.close()

    out_path.write_text(
        json.dumps({"part_a": part_a, "part_b": part_b}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved JSON: {out_path}")


if __name__ == "__main__":
    main()
