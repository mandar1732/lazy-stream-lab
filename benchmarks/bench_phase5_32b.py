"""Phase 5 Benchmark: 3-Tier Memory Pyramid + Hybrid PLD+Tree-64 across a 3-Task Real-World Suite."""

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

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from baseline_bench import TelemetryMonitor
from bench_qwen3_8b import generate_no_spec_v2
from bench_tree_scale_32b import draft_tree_priority_frontier
from lazy_streamer_v3 import LazyStreamEngineV3
from test_tree_attn import build_tree_mask_and_pos, compact_cache

TREE64_WIDTHS = [6, 10, 11, 10, 9, 7, 6, 4]


def graft_pld_branches(
    tree_tokens: list[int],
    parents: list[int],
    node_source: list[str],
    history: list[int],
    remaining: int,
    max_matches: int = 2,
    max_cont_len: int = 12,
    max_graft_nodes: int = 24,
) -> int:
    """Graft Prompt-Lookup (PLD) continuation chains onto root node 0 without duplicate siblings."""
    if remaining <= 1 or len(history) < 2:
        return 0

    children_map: dict[tuple[int, int], int] = {}
    for idx in range(1, len(tree_tokens)):
        children_map[(parents[idx], tree_tokens[idx])] = idx

    hist_prefix = history[:-1]
    match_continuations: list[list[int]] = []
    seen_conts: set[tuple[int, ...]] = set()

    # Search n = 4, 3, 2 (fallback n = 1 only if none found)
    for n_list in ([4, 3, 2], [1]):
        for n in n_list:
            if len(history) < n + 1:
                continue
            needle = history[-n:]
            for pos in range(len(hist_prefix) - 1, n - 2, -1):
                if history[pos - n + 1 : pos + 1] == needle:
                    cont_len = min(max_cont_len, remaining - 1)
                    cont = history[pos + 1 : pos + 1 + cont_len]
                    if not cont:
                        continue
                    key = tuple(cont)
                    if key not in seen_conts:
                        seen_conts.add(key)
                        match_continuations.append(cont)
                        if len(match_continuations) >= max_matches:
                            break
            if len(match_continuations) >= max_matches:
                break
        if match_continuations:
            break

    grafted = 0
    for cont in match_continuations:
        u = 0
        for tok_id in cont:
            existing = children_map.get((u, tok_id))
            if existing is not None:
                u = existing
            else:
                if grafted >= max_graft_nodes:
                    break
                new_idx = len(tree_tokens)
                tree_tokens.append(tok_id)
                parents.append(u)
                children_map[(u, tok_id)] = new_idx
                node_source.append("pld")
                grafted += 1
                u = new_idx
    return grafted


@torch.no_grad()
def generate_hybrid_tree_spec(
    draft_model: AutoModelForCausalLM,
    target_engine: LazyStreamEngineV3,
    prompt_ids: list[int],
    max_new_tokens: int = 48,
    use_pld: bool = False,
    device: str = "cuda:0",
) -> dict[str, object]:
    prompt_tensor = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    target_cache = DynamicCache()
    draft_cache = DynamicCache()

    t_pre0 = time.perf_counter()
    t_logits, _ = target_engine.forward_tokens(
        prompt_tensor, target_cache, return_all_logits=False
    )
    first_tok = int(t_logits[0, -1].argmax().item())
    draft_model(input_ids=prompt_tensor, past_key_values=draft_cache, use_cache=True)
    torch.cuda.synchronize(0)
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    generated: list[int] = [first_tok]
    cur_tok = first_tok
    rounds: list[dict[str, float | int]] = []
    accepted_per_sweep_dist: list[int] = []

    neural_draft_accepted = 0
    pld_draft_accepted = 0
    bonus_accepted = 0
    total_grafted_nodes = 0

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        assert draft_cache.get_seq_length() == old_len

        remaining = max_new_tokens - len(generated)
        effective_widths = TREE64_WIDTHS[: max(0, remaining - 1)]

        torch.cuda.synchronize(0)
        t_d0 = time.perf_counter()
        tree_tokens, parents, _, num_cached_in_draft = draft_tree_priority_frontier(
            draft_model,
            draft_cache,
            cur_tok=cur_tok,
            old_len=old_len,
            widths=effective_widths,
            top_b=8,
            device=device,
        )
        draft_cached_nodes = set(range(num_cached_in_draft))
        node_source = ["root"] + ["neural"] * (len(tree_tokens) - 1)

        grafted_now = 0
        if use_pld:
            history = prompt_ids + generated
            grafted_now = graft_pld_branches(
                tree_tokens=tree_tokens,
                parents=parents,
                node_source=node_source,
                history=history,
                remaining=remaining,
                max_matches=2,
                max_cont_len=12,
                max_graft_nodes=24,
            )
            total_grafted_nodes += grafted_now

        torch.cuda.synchronize(0)
        draft_ms = (time.perf_counter() - t_d0) * 1000.0
        m = len(tree_tokens)

        t_v0 = time.perf_counter()
        tree_mask, tree_pos = build_tree_mask_and_pos(
            parents, old_len, device, torch.bfloat16
        )
        tree_ids = torch.tensor([tree_tokens], device=device, dtype=torch.long)
        t_logits, _ = target_engine.forward_tokens(
            tree_ids,
            target_cache,
            return_all_logits=True,
            attention_mask=tree_mask,
            position_ids=tree_pos,
        )
        t_preds = t_logits[0].argmax(dim=-1).tolist()
        verify_ms = (time.perf_counter() - t_v0) * 1000.0

        children: list[list[int]] = [[] for _ in range(m)]
        for idx in range(1, m):
            children[parents[idx]].append(idx)

        accepted_nodes: list[int] = [0]
        accepted_tokens: list[int] = []
        u = 0
        while True:
            pred = int(t_preds[u])
            matched_child = None
            for c in children[u]:
                if tree_tokens[c] == pred:
                    matched_child = c
                    break
            if matched_child is not None:
                accepted_tokens.append(pred)
                accepted_nodes.append(matched_child)
                if len(generated) + len(accepted_tokens) <= max_new_tokens:
                    if node_source[matched_child] == "pld":
                        pld_draft_accepted += 1
                    else:
                        neural_draft_accepted += 1
                u = matched_child
            else:
                bonus_tok = pred
                break

        emitted = accepted_tokens + [bonus_tok]
        tokens_emitted = min(len(emitted), remaining)
        if len(accepted_tokens) < tokens_emitted:
            bonus_accepted += 1
        generated.extend(emitted[:tokens_emitted])
        accepted_per_sweep_dist.append(tokens_emitted)
        cur_tok = bonus_tok

        # Unified lossless draft_cache sync
        crop_ms = 0.0
        if len(generated) < max_new_tokens:
            t_c0 = time.perf_counter()
            compact_cache(target_cache, old_len, accepted_nodes)

            cached_prefix: list[int] = []
            for idx in accepted_nodes:
                if idx in draft_cached_nodes:
                    cached_prefix.append(idx)
                else:
                    break
            uncached_suffix = accepted_nodes[len(cached_prefix) :]

            compact_cache(draft_cache, old_len, cached_prefix)
            if uncached_suffix:
                suffix_ids = torch.tensor(
                    [[tree_tokens[idx] for idx in uncached_suffix]],
                    device=device,
                    dtype=torch.long,
                )
                draft_model(
                    input_ids=suffix_ids, past_key_values=draft_cache, use_cache=True
                )
            torch.cuda.synchronize(0)
            crop_ms = (time.perf_counter() - t_c0) * 1000.0

            expected_len = old_len + len(accepted_nodes)
            assert target_cache.get_seq_length() == expected_len
            assert draft_cache.get_seq_length() == expected_len

        rounds.append(
            {
                "tree_nodes": m,
                "grafted_nodes": grafted_now,
                "n_draft_accepted": len(accepted_tokens),
                "tokens_emitted": tokens_emitted,
                "draft_ms": draft_ms,
                "verify_ms": verify_ms,
                "crop_ms": crop_ms,
            }
        )

    del target_cache, draft_cache, t_logits
    n_rounds = len(rounds)
    total_drafted_acc = neural_draft_accepted + pld_draft_accepted
    return {
        "generated_token_ids": generated,
        "prefill_ms": prefill_ms,
        "verify_sweeps": n_rounds,
        "total_ssd_sweeps": 1 + n_rounds,
        "total_grafted_nodes": total_grafted_nodes,
        "neural_draft_accepted": neural_draft_accepted,
        "pld_draft_accepted": pld_draft_accepted,
        "bonus_accepted": bonus_accepted,
        "pld_share_of_accepted_drafts_pct": (
            pld_draft_accepted / total_drafted_acc * 100.0 if total_drafted_acc else 0.0
        ),
        "neural_share_of_accepted_drafts_pct": (
            neural_draft_accepted / total_drafted_acc * 100.0 if total_drafted_acc else 0.0
        ),
        "avg_accepted_per_sweep_with_bonus": (
            sum(r["tokens_emitted"] for r in rounds) / n_rounds if n_rounds else 0.0
        ),
        "max_single_sweep_accept_with_bonus": (
            max(r["tokens_emitted"] for r in rounds) if rounds else 0
        ),
        "accepted_per_sweep_dist": accepted_per_sweep_dist,
        "avg_draft_ms": statistics.mean(r["draft_ms"] for r in rounds) if rounds else 0.0,
        "avg_verify_ms": statistics.mean(r["verify_ms"] for r in rounds) if rounds else 0.0,
        "avg_crop_ms": statistics.mean(r["crop_ms"] for r in rounds) if rounds else 0.0,
        "rounds": rounds,
    }


def benchmark_ram_cache_sweep(
    model_32b_dir: Path, slab_32b_dir: Path, prompt_ids: list[int], ram_cache_layers: int
) -> tuple[LazyStreamEngineV3 | None, dict[str, object]]:
    engine = LazyStreamEngineV3(
        model_dir=model_32b_dir,
        slab_dir=slab_32b_dir,
        lm_head_chunks=10,
        device="cuda:0",
        ram_cache_layers=ram_cache_layers,
        min_free_ram_gib=1.5,
    )
    prompt_tensor = torch.tensor([prompt_ids], device="cuda:0", dtype=torch.long)

    # 2-token warmup
    w_cache = DynamicCache()
    w_logits, _ = engine.forward_tokens(prompt_tensor, w_cache, return_all_logits=False)
    w_next = w_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    _, _ = engine.forward_tokens(w_next, w_cache, return_all_logits=False)
    del w_cache, w_logits, w_next
    torch.cuda.synchronize(0)
    gc.collect()
    torch.cuda.empty_cache()

    scache = DynamicCache()
    _, _ = engine.forward_tokens(prompt_tensor, scache, return_all_logits=False)
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    spec_toks = torch.full((1, 64), prompt_ids[-1], device="cuda:0", dtype=torch.long)
    monitor = TelemetryMonitor(interval_s=0.1)
    monitor.start()
    t0 = time.perf_counter()
    _, info = engine.forward_tokens(spec_toks, scache, return_all_logits=True)
    torch.cuda.synchronize(0)
    sweep_ms = (time.perf_counter() - t0) * 1000.0
    monitor.stop()

    tel = monitor.summarize()
    ssd_layers_read = int(info["ssd_layers_read"])  # type: ignore[arg-type]
    ram_layers_read = int(info["ram_layers_read"])  # type: ignore[arg-type]
    ssd_mib_read = ssd_layers_read * engine.slab_bytes / (1024 ** 2)
    rss_mib = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)

    summary = {
        "requested_ram_cache_layers": ram_cache_layers,
        "actual_ram_layers": engine.actual_ram_layers,
        "ram_layers_read": ram_layers_read,
        "ssd_layers_read": ssd_layers_read,
        "ssd_mib_read_per_sweep": ssd_mib_read,
        "sweep_ms": sweep_ms,
        "lm_head_ms": float(info["lm_head_ms"]),  # type: ignore[arg-type]
        "peak_vram_alloc_mib": torch.cuda.max_memory_allocated(0) / (1024 ** 2),
        "smi_vram_peak_mib": tel["vram_peak_mib"],
        "ram_rss_mib": max(rss_mib, float(tel["ram_rss_peak_mib"] or rss_mib)),
    }

    del scache, spec_toks
    gc.collect()
    torch.cuda.empty_cache()

    if ram_cache_layers == 0:
        engine.close()
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        return None, summary
    return engine, summary


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_32b_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"
    slab_32b_dir = base_dir / "slabs" / "qwen3-32b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    baseline_4b_path = base_dir / "results" / "baseline_qwen3_4b.json"
    out_path = base_dir / "results" / "phase5_32b_suite.json"

    baseline_4b = json.loads(baseline_4b_path.read_text(encoding="utf-8"))
    prompt_ids_t1: list[int] = baseline_4b["prompt_token_ids"]

    # Step 1: Verify 3-Tier RAM Cache Speedup on 1 Sweep (q_len = 64, past_len = 30)
    print("=== Step 1: 3-Tier RAM Cache Sweep Check (q_len=64) ===")
    _, rc0 = benchmark_ram_cache_sweep(model_32b_dir, slab_32b_dir, prompt_ids_t1, 0)
    print(
        f"[ram_cache=0]  actual={rc0['actual_ram_layers']} | sweep={rc0['sweep_ms']:.2f} ms | "
        f"ssd_mib={rc0['ssd_mib_read_per_sweep']:.2f} MiB | smi_vram={rc0['smi_vram_peak_mib']} MiB | "
        f"ram_rss={rc0['ram_rss_mib']:.2f} MiB"
    )
    target_engine, rc10 = benchmark_ram_cache_sweep(model_32b_dir, slab_32b_dir, prompt_ids_t1, 10)
    assert target_engine is not None
    print(
        f"[ram_cache=10] actual={rc10['actual_ram_layers']} | sweep={rc10['sweep_ms']:.2f} ms | "
        f"ssd_mib={rc10['ssd_mib_read_per_sweep']:.2f} MiB | smi_vram={rc10['smi_vram_peak_mib']} MiB | "
        f"ram_rss={rc10['ram_rss_mib']:.2f} MiB"
    )

    # Step 2: Load 0.6B draft model & run 3-Task Real-World Suite
    tokenizer_32b = AutoTokenizer.from_pretrained(str(model_32b_dir))
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), device_map={"": 0}
    )
    draft_model.eval()

    # Short warmup
    _ = generate_hybrid_tree_spec(
        draft_model, target_engine, prompt_ids=prompt_ids_t1, max_new_tokens=4, use_pld=True
    )
    torch.cuda.synchronize(0)
    gc.collect()
    torch.cuda.empty_cache()

    tasks = [
        {
            "id": "task1_prose",
            "label": "Task 1: Technical Prose",
            "prompt": "Explain in 3 concise bullet points how virtual memory paging works in modern operating systems.",
        },
        {
            "id": "task2_code",
            "label": "Task 2: Python Code Refactor",
            "prompt": (
                "Refactor this Python function to add type hints, input validation, and return a dict "
                "with keys 'mean', 'min', and 'max' without changing the function name or variable names:\n\n"
                "```python\n"
                "def compute_metrics(sensor_readings, scale_factor=1.0):\n"
                "    scaled = [x * scale_factor for x in sensor_readings]\n"
                "    total = sum(scaled)\n"
                "    return total / len(scaled)\n"
                "```"
            ),
        },
        {
            "id": "task3_json",
            "label": "Task 3: Grounded JSON Edit",
            "prompt": (
                "Update ONLY the timeout_ms to 5000 and max_retries to 5 in the JSON config below, "
                "keeping every other key and value identical, and output ONLY the updated JSON:\n\n"
                '{"service_name": "lazy_stream_gateway", "model_id": "qwen3-32b-bnb-4bit", '
                '"nvme_direct_io": true, "ram_cache_layers": 10, "timeout_ms": 1500, '
                '"max_retries": 2, "vram_budget_mib": 1800}'
            ),
        },
    ]

    suite_results: dict[str, object] = {}
    for task in tasks:
        tid = task["id"]
        print(f"\n=== {task['label']} ===")
        inputs = tokenizer_32b.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )
        p_ids = inputs["input_ids"][0].tolist()
        print(f"Prompt tokens: {len(p_ids)}")

        # 16-token No-Spec exact baseline check
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        t_ns0 = time.perf_counter()
        ns16 = generate_no_spec_v2(target_engine, p_ids, max_new_tokens=16, device="cuda:0")
        torch.cuda.synchronize(0)
        ns16_wall = time.perf_counter() - t_ns0
        golden_16: list[int] = ns16["generated_token_ids"]  # type: ignore[assignment]
        ns16_tok_s = 16.0 / ns16_wall
        print(f"  [No-Spec 16] wall={ns16_wall:.3f} s | tok/s={ns16_tok_s:.3f}")

        # 48-token Tree-64 (Neural Only, RAM-Cached)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        mon_t = TelemetryMonitor(interval_s=0.1)
        mon_t.start()
        t_tr0 = time.perf_counter()
        res_tree = generate_hybrid_tree_spec(
            draft_model, target_engine, prompt_ids=p_ids, max_new_tokens=48, use_pld=False
        )
        torch.cuda.synchronize(0)
        wall_tree = time.perf_counter() - t_tr0
        mon_t.stop()
        tel_tree = mon_t.summarize()
        ids_tree: list[int] = res_tree["generated_token_ids"]  # type: ignore[assignment]
        assert ids_tree[:16] == golden_16, f"{tid} Tree-64 first 16 mismatch vs No-Spec!"
        tok_s_tree = 48.0 / wall_tree
        decoded_tree = tokenizer_32b.decode(ids_tree, skip_special_tokens=True)

        # 48-token PLD + Tree-64 (Hybrid Lookup + Neural, RAM-Cached)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        mon_p = TelemetryMonitor(interval_s=0.1)
        mon_p.start()
        t_pl0 = time.perf_counter()
        res_pld = generate_hybrid_tree_spec(
            draft_model, target_engine, prompt_ids=p_ids, max_new_tokens=48, use_pld=True
        )
        torch.cuda.synchronize(0)
        wall_pld = time.perf_counter() - t_pl0
        mon_p.stop()
        tel_pld = mon_p.summarize()
        ids_pld: list[int] = res_pld["generated_token_ids"]  # type: ignore[assignment]
        assert ids_pld == ids_tree, f"{tid} PLD+Tree-64 48-token mismatch vs Tree-64!"
        assert ids_pld[:16] == golden_16, f"{tid} PLD+Tree-64 first 16 mismatch vs No-Spec!"
        tok_s_pld = 48.0 / wall_pld
        decoded_pld = tokenizer_32b.decode(ids_pld, skip_special_tokens=True)

        tree_entry = {
            "exact_48_match": 48,
            "exact_16_nospec_match": 16,
            "wall_time_s": wall_tree,
            "throughput_tok_s": tok_s_tree,
            "speedup_vs_0152_nospec": tok_s_tree / 0.152,
            "speedup_vs_task_nospec16": tok_s_tree / ns16_tok_s,
            "decoded_text": decoded_tree,
            **tel_tree,
            **res_tree,
        }
        pld_entry = {
            "exact_48_match": 48,
            "exact_16_nospec_match": 16,
            "wall_time_s": wall_pld,
            "throughput_tok_s": tok_s_pld,
            "speedup_vs_0152_nospec": tok_s_pld / 0.152,
            "speedup_vs_task_nospec16": tok_s_pld / ns16_tok_s,
            "decoded_text": decoded_pld,
            **tel_pld,
            **res_pld,
        }
        suite_results[tid] = {
            "label": task["label"],
            "prompt_token_count": len(p_ids),
            "no_spec_16_wall_s": ns16_wall,
            "no_spec_16_tok_s": ns16_tok_s,
            "tree64": tree_entry,
            "pld_tree64": pld_entry,
        }

        print(
            f"  [Tree-64]     48/48 | wall={wall_tree:.3f} s | tok/s={tok_s_tree:.3f} "
            f"({tok_s_tree / 0.152:.2f}x vs 0.152) | sweeps={res_tree['total_ssd_sweeps']} | "
            f"avg_acc={res_tree['avg_accepted_per_sweep_with_bonus']:.2f} | max={res_tree['max_single_sweep_accept_with_bonus']} | "
            f"smi_vram={tel_tree['vram_peak_mib']} MiB | ram_rss={tel_tree['ram_rss_peak_mib']:.2f} MiB"
        )
        print(
            f"  [PLD+Tree-64] 48/48 | wall={wall_pld:.3f} s | tok/s={tok_s_pld:.3f} "
            f"({tok_s_pld / 0.152:.2f}x vs 0.152) | sweeps={res_pld['total_ssd_sweeps']} | "
            f"avg_acc={res_pld['avg_accepted_per_sweep_with_bonus']:.2f} | max={res_pld['max_single_sweep_accept_with_bonus']} | "
            f"pld_share={res_pld['pld_share_of_accepted_drafts_pct']:.1f}% | "
            f"smi_vram={tel_pld['vram_peak_mib']} MiB | ram_rss={tel_pld['ram_rss_peak_mib']:.2f} MiB"
        )

    target_engine.close()

    payload = {
        "ram_cache_sweep_comparison": {"ram_cache_0": rc0, "ram_cache_10": rc10},
        "suite": suite_results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {out_path}")


if __name__ == "__main__":
    main()
