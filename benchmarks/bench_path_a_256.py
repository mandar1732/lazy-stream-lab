"""Path A Step 4: Sustained 256-Token Benchmarks & NVMe Thermal Check on Qwen3-32B-bnb-4bit."""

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
import statistics
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from adaptive_dijkstra_spec import generate_adaptive_dijkstra_spec
from baseline_bench import TelemetryMonitor
from bench_tree_scale_32b import draft_tree_priority_frontier
from lazy_streamer_v3 import LazyStreamEngineV3
from test_tree_attn import build_tree_mask_and_pos, compact_cache

TREE64_WIDTHS = [6, 10, 11, 10, 9, 7, 6, 4]


@torch.no_grad()
def generate_no_spec_argmax(
    engine: LazyStreamEngineV3,
    prompt_ids: list[int],
    max_new_tokens: int = 16,
    device: str = "cuda:0",
) -> dict[str, Any]:
    cache = DynamicCache()
    cur_input = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    generated_ids: list[int] = []
    sweep_times_ms: list[float] = []
    lm_head_times_ms: list[float] = []

    for _ in range(max_new_tokens):
        next_tok, t_dict = engine.forward_tokens(
            cur_input,
            past_key_values=cache,
            return_all_logits=False,
            return_argmax_only=True,
        )
        generated_ids.append(int(next_tok[0, 0].item()))
        sweep_times_ms.append(float(t_dict["sweep_ms"]))  # type: ignore[arg-type]
        lm_head_times_ms.append(float(t_dict["lm_head_ms"]))  # type: ignore[arg-type]
        cur_input = next_tok

    del cache, cur_input
    return {
        "generated_token_ids": generated_ids,
        "sweep_times_ms": sweep_times_ms,
        "lm_head_times_ms": lm_head_times_ms,
    }


@torch.no_grad()
def generate_fixed_tree64(
    draft_model: AutoModelForCausalLM,
    target_engine: LazyStreamEngineV3,
    prompt_ids: list[int],
    max_new_tokens: int = 256,
    device: str = "cuda:0",
) -> dict[str, Any]:
    prompt_tensor = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    target_cache = DynamicCache()
    draft_cache = DynamicCache()

    t_pre0 = time.perf_counter()
    first_tok_t, _ = target_engine.forward_tokens(
        prompt_tensor, target_cache, return_all_logits=False, return_argmax_only=True
    )
    first_tok = int(first_tok_t[0, 0].item())
    draft_model(input_ids=prompt_tensor, past_key_values=draft_cache, use_cache=True)
    torch.cuda.synchronize(0)
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    generated: list[int] = [first_tok]
    cur_tok = first_tok
    rounds: list[dict[str, float | int]] = []
    accepted_per_sweep_dist: list[int] = []
    neural_draft_accepted = 0
    bonus_accepted = 0
    max_accepted_depth = 0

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
        torch.cuda.synchronize(0)
        draft_ms = (time.perf_counter() - t_d0) * 1000.0
        m = len(tree_tokens)

        node_depths = [0] * m
        for idx in range(1, m):
            node_depths[idx] = node_depths[parents[idx]] + 1

        t_v0 = time.perf_counter()
        tree_mask, tree_pos = build_tree_mask_and_pos(
            parents, old_len, device, torch.bfloat16
        )
        tree_ids = torch.tensor([tree_tokens], device=device, dtype=torch.long)
        t_preds_t, info = target_engine.forward_tokens(
            tree_ids,
            target_cache,
            return_all_logits=True,
            attention_mask=tree_mask,
            position_ids=tree_pos,
            return_argmax_only=True,
        )
        t_preds = t_preds_t[0].tolist()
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
                if node_depths[matched_child] > max_accepted_depth:
                    max_accepted_depth = node_depths[matched_child]
                if len(generated) + len(accepted_tokens) <= max_new_tokens:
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

        crop_ms = 0.0
        if len(generated) < max_new_tokens:
            t_c0 = time.perf_counter()
            compact_cache(target_cache, old_len, accepted_nodes)

            draft_cached_nodes = set(range(num_cached_in_draft))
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
                "n_draft_accepted": len(accepted_tokens),
                "tokens_emitted": tokens_emitted,
                "max_tree_depth": max(node_depths),
                "draft_ms": draft_ms,
                "verify_ms": verify_ms,
                "lm_head_ms": float(info["lm_head_ms"]),  # type: ignore[arg-type]
                "crop_ms": crop_ms,
            }
        )

    del target_cache, draft_cache
    n_rounds = len(rounds)
    return {
        "generated_token_ids": generated,
        "prefill_ms": prefill_ms,
        "verify_sweeps": n_rounds,
        "total_ssd_sweeps": 1 + n_rounds,
        "total_grafted_nodes": 0,
        "neural_draft_accepted": neural_draft_accepted,
        "pld_draft_accepted": 0,
        "bonus_accepted": bonus_accepted,
        "pld_share_of_accepted_drafts_pct": 0.0,
        "neural_share_of_accepted_drafts_pct": 100.0 if neural_draft_accepted else 0.0,
        "avg_neural_budget": sum(r["tree_nodes"] for r in rounds) / n_rounds if n_rounds else 0.0,
        "avg_grafted_pld_nodes": 0.0,
        "max_tree_depth_reached": max(r["max_tree_depth"] for r in rounds) if rounds else 0,
        "max_accepted_depth": max_accepted_depth,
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


def compute_thermal_metrics(
    rounds: list[dict[str, float | int]], temp_peak_c: float | None
) -> dict[str, float | None]:
    verify_list = [float(r["verify_ms"]) for r in rounds]
    if not verify_list:
        return {
            "first_5_sweeps_avg_verify_ms": None,
            "last_5_sweeps_avg_verify_ms": None,
            "verify_drift_ms": None,
            "verify_drift_pct": None,
            "max_verify_ms": None,
            "peak_gpu_temp_c": temp_peak_c,
        }
    k = min(5, len(verify_list))
    first_5 = statistics.mean(verify_list[:k])
    last_5 = statistics.mean(verify_list[-k:])
    drift_ms = last_5 - first_5
    drift_pct = (drift_ms / first_5 * 100.0) if first_5 > 0 else 0.0
    return {
        "first_5_sweeps_avg_verify_ms": first_5,
        "last_5_sweeps_avg_verify_ms": last_5,
        "verify_drift_ms": drift_ms,
        "verify_drift_pct": drift_pct,
        "max_verify_ms": max(verify_list),
        "peak_gpu_temp_c": temp_peak_c,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_32b_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"
    slab_32b_dir = base_dir / "slabs" / "qwen3-32b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    crossover_path = base_dir / "results" / "crossover_32b.json"
    out_path = base_dir / "results" / "path_a_step1_256.json"

    crossover = json.loads(crossover_path.read_text(encoding="utf-8"))
    k_star = int(crossover["selected_k_star"])
    print(f"Loaded selected_k_star = {k_star} from {crossover_path}")

    tokenizer_32b = AutoTokenizer.from_pretrained(str(model_32b_dir))
    target_engine = LazyStreamEngineV3(
        model_dir=model_32b_dir,
        slab_dir=slab_32b_dir,
        lm_head_chunks=10,
        device="cuda:0",
        ram_cache_layers=0,
    )
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), device_map={"": 0}
    )
    draft_model.eval()

    # Warmup
    warm_ids = tokenizer_32b.apply_chat_template(
        [{"role": "user", "content": "Warmup"}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )["input_ids"][0].tolist()
    _ = generate_adaptive_dijkstra_spec(
        draft_model=draft_model,
        target_engine=target_engine,
        prompt_ids=warm_ids,
        k_star=k_star,
        max_new_tokens=4,
        use_pld=True,
    )
    torch.cuda.synchronize(0)
    gc.collect()
    torch.cuda.empty_cache()

    tasks = [
        {
            "id": "task_a_prose",
            "label": "Task A: Sustained Technical Prose (256 tokens)",
            "prompt": (
                "Write a thorough, multi-paragraph technical explanation of how modern "
                "operating systems implement virtual memory paging, multi-level page tables, "
                "TLB caching, page faults, and copy-on-write fork optimization."
            ),
        },
        {
            "id": "task_b_code",
            "label": "Task B: Sustained Code-Only Refactoring (256 tokens)",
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

    suite: dict[str, Any] = {}
    for task in tasks:
        tid = task["id"]
        print(f"\n=== {task['label']} ===")
        p_ids: list[int] = tokenizer_32b.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )["input_ids"][0].tolist()
        print(f"Prompt token count: {len(p_ids)}")

        # 1. No-Spec 16-token anchor
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        t_ns0 = time.perf_counter()
        ns16 = generate_no_spec_argmax(
            target_engine, p_ids, max_new_tokens=16, device="cuda:0"
        )
        torch.cuda.synchronize(0)
        ns16_wall = time.perf_counter() - t_ns0
        ns16_tok_s = 16.0 / ns16_wall
        golden_16: list[int] = ns16["generated_token_ids"]
        print(f"[No-Spec 16] wall={ns16_wall:.3f} s | tok/s={ns16_tok_s:.4f}")

        # 2. Fixed Tree-64 (256 tokens)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        mon_f = TelemetryMonitor(interval_s=0.1)
        mon_f.start()
        t_f0 = time.perf_counter()
        res_f = generate_fixed_tree64(
            draft_model=draft_model,
            target_engine=target_engine,
            prompt_ids=p_ids,
            max_new_tokens=256,
            device="cuda:0",
        )
        torch.cuda.synchronize(0)
        wall_f = time.perf_counter() - t_f0
        mon_f.stop()
        tel_f = mon_f.summarize()
        ids_f: list[int] = res_f["generated_token_ids"]
        assert len(ids_f) == 256
        fixed_16_match = sum(1 for a, b in zip(ids_f[:16], golden_16) if a == b)
        tok_s_f = 256.0 / wall_f
        therm_f = compute_thermal_metrics(res_f["rounds"], tel_f["temp_peak_c"])  # type: ignore[arg-type]
        decoded_f = tokenizer_32b.decode(ids_f, skip_special_tokens=True)

        # 3. Adaptive Dijkstra + Multi-Span PLD (K*, 256 tokens)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        mon_a = TelemetryMonitor(interval_s=0.1)
        mon_a.start()
        t_a0 = time.perf_counter()
        res_a = generate_adaptive_dijkstra_spec(
            draft_model=draft_model,
            target_engine=target_engine,
            prompt_ids=p_ids,
            k_star=k_star,
            max_new_tokens=256,
            expand_batch=20,
            branch_top_k=8,
            max_depth=28,
            use_pld=True,
            device="cuda:0",
        )
        torch.cuda.synchronize(0)
        wall_a = time.perf_counter() - t_a0
        mon_a.stop()
        tel_a = mon_a.summarize()
        ids_a: list[int] = res_a["generated_token_ids"]
        assert len(ids_a) == 256
        adaptive_16_match = sum(1 for a, b in zip(ids_a[:16], golden_16) if a == b)

        prefix_exact_match_len = 0
        for a, b in zip(ids_f, ids_a):
            if a == b:
                prefix_exact_match_len += 1
            else:
                break
        total_pos_match = sum(1 for a, b in zip(ids_f, ids_a) if a == b)

        first_divergence: dict[str, object] | None = None
        if prefix_exact_match_len < 256:
            div_idx = prefix_exact_match_len
            first_divergence = {
                "index": div_idx,
                "fixed_tok_id": int(ids_f[div_idx]),
                "fixed_tok_text": tokenizer_32b.decode([ids_f[div_idx]]),
                "adaptive_tok_id": int(ids_a[div_idx]),
                "adaptive_tok_text": tokenizer_32b.decode([ids_a[div_idx]]),
            }
            print(
                f"  [Tie Divergence @ idx={div_idx}] Fixed={first_divergence['fixed_tok_id']} "
                f"({first_divergence['fixed_tok_text']!r}) vs Adaptive={first_divergence['adaptive_tok_id']} "
                f"({first_divergence['adaptive_tok_text']!r}) | prefix={prefix_exact_match_len}/256 | "
                f"pos_match={total_pos_match}/256"
            )

        tok_s_a = 256.0 / wall_a
        therm_a = compute_thermal_metrics(res_a["rounds"], tel_a["temp_peak_c"])  # type: ignore[arg-type]
        decoded_a = tokenizer_32b.decode(ids_a, skip_special_tokens=True)
        decoded_a_first80 = tokenizer_32b.decode(ids_a[:80], skip_special_tokens=True)

        fixed_entry = {
            "first_16_match_vs_nospec": fixed_16_match,
            "prefix_exact_match_len": prefix_exact_match_len,
            "total_pos_match": total_pos_match,
            "first_divergence": first_divergence,
            "wall_time_s": wall_f,
            "throughput_tok_s": tok_s_f,
            "speedup_vs_task_nospec16": tok_s_f / ns16_tok_s,
            "decoded_text": decoded_f,
            **tel_f,
            **therm_f,
            **res_f,
        }
        adaptive_entry = {
            "first_16_match_vs_nospec": adaptive_16_match,
            "prefix_exact_match_len": prefix_exact_match_len,
            "total_pos_match": total_pos_match,
            "first_divergence": first_divergence,
            "wall_time_s": wall_a,
            "throughput_tok_s": tok_s_a,
            "speedup_vs_task_nospec16": tok_s_a / ns16_tok_s,
            "decoded_text": decoded_a,
            "decoded_first_80_tokens": decoded_a_first80,
            **tel_a,
            **therm_a,
            **res_a,
        }
        suite[tid] = {
            "label": task["label"],
            "prompt_token_count": len(p_ids),
            "no_spec_16_wall_s": ns16_wall,
            "no_spec_16_tok_s": ns16_tok_s,
            "fixed_tree64": fixed_entry,
            "adaptive_dijkstra_pld": adaptive_entry,
        }

        print(
            f"[Fixed Tree-64]        16={fixed_16_match}/16 | prefix={prefix_exact_match_len}/256 | "
            f"pos={total_pos_match}/256 | wall={wall_f:.2f}s | tok/s={tok_s_f:.4f} ({tok_s_f/ns16_tok_s:.2f}x) | "
            f"sweeps={res_f['total_ssd_sweeps']} | avg_acc={res_f['avg_accepted_per_sweep_with_bonus']:.2f} | "
            f"max_acc={res_f['max_single_sweep_accept_with_bonus']} | max_d={res_f['max_accepted_depth']} | "
            f"smi_vram={tel_f['vram_peak_mib']} MiB | ram_rss={tel_f['ram_rss_peak_mib']:.2f} MiB | "
            f"thermal_drift={therm_f['verify_drift_ms']:.1f} ms"
        )
        print(
            f"[Adaptive Dijkstra {k_star}] 16={adaptive_16_match}/16 | prefix={prefix_exact_match_len}/256 | "
            f"pos={total_pos_match}/256 | wall={wall_a:.2f}s | tok/s={tok_s_a:.4f} ({tok_s_a/ns16_tok_s:.2f}x) | "
            f"sweeps={res_a['total_ssd_sweeps']} | avg_acc={res_a['avg_accepted_per_sweep_with_bonus']:.2f} | "
            f"max_acc={res_a['max_single_sweep_accept_with_bonus']} | max_d={res_a['max_accepted_depth']} | "
            f"pld_share={res_a['pld_share_of_accepted_drafts_pct']:.1f}% | "
            f"smi_vram={tel_a['vram_peak_mib']} MiB | ram_rss={tel_a['ram_rss_peak_mib']:.2f} MiB | "
            f"thermal_drift={therm_a['verify_drift_ms']:.1f} ms"
        )

    target_engine.close()

    payload = {
        "k_star": k_star,
        "crossover_probe": crossover,
        "suite": suite,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {out_path}")


if __name__ == "__main__":
    main()
