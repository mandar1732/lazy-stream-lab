"""Phase 4B Benchmark: Scaling Tree-Spec-Lazy (Tree-64, Tree-128, Tree-192) on Qwen3-32B-bnb-4bit."""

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

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from baseline_bench import TelemetryMonitor
from lazy_streamer_v3 import LazyStreamEngineV3
from test_tree_attn import build_tree_mask_and_pos, compact_cache


@torch.no_grad()
def draft_tree_priority_frontier(
    draft_model: AutoModelForCausalLM,
    draft_cache: DynamicCache,
    cur_tok: int,
    old_len: int,
    widths: list[int],
    top_b: int = 8,
    device: str = "cuda:0",
) -> tuple[list[int], list[int], list[int], int]:
    """Global Log-Prob Priority Frontier tree drafter.

    Returns (tree_tokens, parents, draft_ranks, num_cached_in_draft).
    draft_ranks[0] = 0 (root); for i > 0, draft_ranks[i] is the 1-based local rank at its parent.
    """
    tree_tokens: list[int] = [cur_tok]
    parents: list[int] = [-1]
    depths: list[int] = [0]
    cum_logps: list[float] = [0.0]
    draft_ranks: list[int] = [0]

    # Depth 0
    root_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
    root_pos = torch.tensor([[old_len]], device=device, dtype=torch.long)
    out = draft_model(
        input_ids=root_in,
        position_ids=root_pos,
        past_key_values=draft_cache,
        use_cache=True,
    )
    frontier_indices = [0]
    frontier_logits = out.logits[0]  # (1, vocab)
    num_cached_in_draft = 1

    num_levels = len(widths)
    for lvl_idx, w in enumerate(widths):
        # Ensure we always have enough candidates even at depth 0 if w > top_b
        per_node_k = max(top_b, w) if len(frontier_indices) == 1 else top_b
        log_probs = torch.log_softmax(frontier_logits.float(), dim=-1)

        candidates: list[tuple[float, int, int, int]] = []  # (score, parent_idx, tok_id, local_rank)
        for local_i, u in enumerate(frontier_indices):
            top_lps, top_ids = torch.topk(log_probs[local_i], k=per_node_k)
            base_lp = cum_logps[u]
            for r in range(per_node_k):
                candidates.append(
                    (
                        base_lp + float(top_lps[r].item()),
                        u,
                        int(top_ids[r].item()),
                        r + 1,
                    )
                )

        candidates.sort(key=lambda x: x[0], reverse=True)
        chosen = candidates[:w]

        new_indices: list[int] = []
        for score, p_idx, tok_id, rank in chosen:
            new_idx = len(tree_tokens)
            tree_tokens.append(tok_id)
            parents.append(p_idx)
            depths.append(depths[p_idx] + 1)
            cum_logps.append(score)
            draft_ranks.append(rank)
            new_indices.append(new_idx)

        if lvl_idx + 1 < num_levels:
            total_kv_len = old_len + num_cached_in_draft + len(new_indices)
            b_len = len(new_indices)
            b_mask = torch.full(
                (1, 1, b_len, total_kv_len),
                torch.finfo(torch.bfloat16).min,
                device=device,
                dtype=torch.bfloat16,
            )
            b_mask[:, :, :, :old_len] = 0.0
            for r, n_idx in enumerate(new_indices):
                u = n_idx
                while u != -1:
                    col = old_len + u
                    b_mask[0, 0, r, col] = 0.0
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

    assert draft_cache.get_seq_length() == old_len + num_cached_in_draft
    return tree_tokens, parents, draft_ranks, num_cached_in_draft


@torch.no_grad()
def generate_large_tree_spec(
    draft_model: AutoModelForCausalLM,
    target_engine: LazyStreamEngineV3,
    prompt_ids: list[int],
    widths: list[int],
    max_new_tokens: int = 32,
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
    rank_hist: dict[str, int] = {
        "Rank 1": 0,
        "Rank 2": 0,
        "Rank 3": 0,
        "Rank 4": 0,
        "Rank 5-8": 0,
        "Rank 9+": 0,
    }

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        assert draft_cache.get_seq_length() == old_len

        remaining = max_new_tokens - len(generated)
        effective_widths = widths[: max(0, remaining - 1)]

        torch.cuda.synchronize(0)
        t_d0 = time.perf_counter()
        tree_tokens, parents, draft_ranks, num_cached_in_draft = draft_tree_priority_frontier(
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
                r = draft_ranks[matched_child]
                if r == 1:
                    rank_hist["Rank 1"] += 1
                elif r == 2:
                    rank_hist["Rank 2"] += 1
                elif r == 3:
                    rank_hist["Rank 3"] += 1
                elif r == 4:
                    rank_hist["Rank 4"] += 1
                elif r <= 8:
                    rank_hist["Rank 5-8"] += 1
                else:
                    rank_hist["Rank 9+"] += 1
                u = matched_child
            else:
                bonus_tok = pred
                break

        emitted = accepted_tokens + [bonus_tok]
        tokens_emitted = min(len(emitted), remaining)
        generated.extend(emitted[:tokens_emitted])
        accepted_per_sweep_dist.append(tokens_emitted)
        cur_tok = bonus_tok

        crop_ms = 0.0
        if len(generated) < max_new_tokens:
            t_c0 = time.perf_counter()
            compact_cache(target_cache, old_len, accepted_nodes)

            draft_keep = [idx for idx in accepted_nodes if idx < num_cached_in_draft]
            compact_cache(draft_cache, old_len, draft_keep)
            for idx in accepted_nodes:
                if idx >= num_cached_in_draft:
                    leaf_in = torch.tensor(
                        [[tree_tokens[idx]]], device=device, dtype=torch.long
                    )
                    draft_model(
                        input_ids=leaf_in, past_key_values=draft_cache, use_cache=True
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
                "draft_ms": draft_ms,
                "verify_ms": verify_ms,
                "crop_ms": crop_ms,
            }
        )

    del target_cache, draft_cache, t_logits
    n_rounds = len(rounds)
    return {
        "generated_token_ids": generated,
        "prefill_ms": prefill_ms,
        "verify_sweeps": n_rounds,
        "total_ssd_sweeps": 1 + n_rounds,
        "total_draft_accepted": sum(r["n_draft_accepted"] for r in rounds),
        "avg_accepted_per_sweep_with_bonus": (
            sum(r["tokens_emitted"] for r in rounds) / n_rounds if n_rounds else 0.0
        ),
        "max_single_sweep_accept_with_bonus": (
            max(r["tokens_emitted"] for r in rounds) if rounds else 0
        ),
        "accepted_per_sweep_dist": accepted_per_sweep_dist,
        "draft_rank_histogram": rank_hist,
        "avg_draft_ms": statistics.mean(r["draft_ms"] for r in rounds) if rounds else 0.0,
        "avg_verify_ms": statistics.mean(r["verify_ms"] for r in rounds) if rounds else 0.0,
        "avg_crop_ms": statistics.mean(r["crop_ms"] for r in rounds) if rounds else 0.0,
        "rounds": rounds,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_32b_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"
    slab_32b_dir = base_dir / "slabs" / "qwen3-32b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    v3_32b_path = base_dir / "results" / "spec_v3_qwen3_32b.json"
    tree_32b_path = base_dir / "results" / "tree_spec_qwen3_32b.json"
    baseline_4b_path = base_dir / "results" / "baseline_qwen3_4b.json"
    out_path = base_dir / "results" / "tree_scale_qwen3_32b.json"

    v3_32b_ref = json.loads(v3_32b_path.read_text(encoding="utf-8"))
    tree_32b_ref = json.loads(tree_32b_path.read_text(encoding="utf-8"))
    baseline_4b = json.loads(baseline_4b_path.read_text(encoding="utf-8"))

    prompt_ids: list[int] = baseline_4b["prompt_token_ids"]
    golden_32b_ids: list[int] = v3_32b_ref["no_spec"]["generated_token_ids"]
    max_new_tokens = len(golden_32b_ids)
    no_spec_tok_s = float(v3_32b_ref["no_spec"]["throughput_tok_s"])

    tokenizer_32b = AutoTokenizer.from_pretrained(str(model_32b_dir))
    target_engine = LazyStreamEngineV3(
        model_dir=model_32b_dir,
        slab_dir=slab_32b_dir,
        lm_head_chunks=10,
        device="cuda:0",
    )

    # Warmup 2 tokens
    prompt_tensor = torch.tensor([prompt_ids], device="cuda:0", dtype=torch.long)
    w_cache = DynamicCache()
    w_logits, _ = target_engine.forward_tokens(prompt_tensor, w_cache, return_all_logits=False)
    w_next = w_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    _, _ = target_engine.forward_tokens(w_next, w_cache, return_all_logits=False)
    del w_cache, w_logits, w_next
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()

    # Part 1: 32B Batch-Size Compute-Knee Sweep (q_len = 32, 64, 128, 192)
    print("Running Part 1: 32B Batch-Size Compute-Knee Sweep (q_len = 32, 64, 128, 192)...")
    compute_knee: list[dict[str, object]] = []
    skip_tree_192 = False

    for q_len in (32, 64, 128, 192):
        scache = DynamicCache()
        _, _ = target_engine.forward_tokens(prompt_tensor, scache, return_all_logits=False)
        torch.cuda.synchronize(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

        spec_toks = torch.full(
            (1, q_len), prompt_ids[-1], device="cuda:0", dtype=torch.long
        )
        try:
            t_s0 = time.perf_counter()
            _, s_timings = target_engine.forward_tokens(
                spec_toks, scache, return_all_logits=True
            )
            torch.cuda.synchronize(0)
            sweep_ms = (time.perf_counter() - t_s0) * 1000.0
            peak_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
            peak_res_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)

            if q_len == 192 and peak_alloc_mib > 1100.0:
                print(
                    f"  [q_len={q_len}] Exceeded 1100 MiB ({peak_alloc_mib:.2f} MiB) -> marked skipped"
                )
                compute_knee.append(
                    {
                        "q_len": q_len,
                        "status": f"SKIPPED (alloc {peak_alloc_mib:.2f} MiB > 1100 MiB)",
                        "peak_vram_alloc_mib": peak_alloc_mib,
                    }
                )
                skip_tree_192 = True
            else:
                eff_tok_s = q_len / (sweep_ms / 1000.0) if sweep_ms > 0 else 0.0
                compute_knee.append(
                    {
                        "q_len": q_len,
                        "status": "OK",
                        "total_sweep_ms": sweep_ms,
                        "lm_head_ms": float(s_timings["lm_head_ms"]),  # type: ignore[arg-type]
                        "effective_tok_s_if_all_accept": eff_tok_s,
                        "peak_vram_alloc_mib": peak_alloc_mib,
                        "peak_vram_reserved_mib": peak_res_mib,
                    }
                )
                print(
                    f"  [q_len={q_len}] sweep={sweep_ms:.2f} ms | lm_head={s_timings['lm_head_ms']:.2f} ms | "
                    f"eff_tok_s={eff_tok_s:.2f} | alloc={peak_alloc_mib:.2f} MiB | res={peak_res_mib:.2f} MiB"
                )
                if q_len == 192 and sweep_ms > 8500.0:
                    skip_tree_192 = True
        except RuntimeError as exc:
            print(f"  [q_len={q_len}] SKIPPED due to RuntimeError: {exc}")
            compute_knee.append({"q_len": q_len, "status": f"SKIPPED ({exc})"})
            if q_len == 192:
                skip_tree_192 = True
        finally:
            del scache, spec_toks
            gc.collect()
            torch.cuda.empty_cache()

    # Part 2: Large-Tree Tree-Spec-Lazy Benchmark
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), device_map={"": 0}
    )
    draft_model.eval()

    # Warmup
    _ = generate_large_tree_spec(
        draft_model, target_engine, prompt_ids=prompt_ids, widths=[4, 6], max_new_tokens=4
    )
    torch.cuda.synchronize(0)
    gc.collect()
    torch.cuda.empty_cache()

    tree_configs = [
        {"name": "v3 Tree-64", "widths": [6, 10, 11, 10, 9, 7, 6, 4]},
        {"name": "v3 Tree-128", "widths": [8, 16, 18, 18, 16, 14, 12, 10, 8, 7]},
        {"name": "v3 Tree-192", "widths": [10, 20, 24, 24, 22, 20, 18, 16, 13, 10, 8, 6]},
    ]

    large_tree_runs: dict[str, dict[str, object]] = {}
    for cfg in tree_configs:
        name = str(cfg["name"])
        if name == "v3 Tree-192" and skip_tree_192:
            print(f"[{name}] SKIPPED based on Part 1 threshold.")
            large_tree_runs[name] = {"name": name, "status": "SKIPPED"}
            continue

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize(0)

        monitor = TelemetryMonitor(interval_s=0.1)
        monitor.start()
        t0 = time.perf_counter()
        res = generate_large_tree_spec(
            draft_model,
            target_engine,
            prompt_ids=prompt_ids,
            widths=list(cfg["widths"]),  # type: ignore[arg-type]
            max_new_tokens=max_new_tokens,
        )
        torch.cuda.synchronize(0)
        wall_time_s = time.perf_counter() - t0
        monitor.stop()

        gen_ids: list[int] = res["generated_token_ids"]  # type: ignore[assignment]
        exact_matches = sum(1 for a, b in zip(gen_ids, golden_32b_ids) if a == b)
        assert exact_matches == max_new_tokens, (
            f"{name} greedy fidelity mismatch: {exact_matches}/{max_new_tokens}"
        )
        decoded_text = tokenizer_32b.decode(gen_ids, skip_special_tokens=True)
        tok_s = len(gen_ids) / wall_time_s if wall_time_s > 0 else 0.0
        speedup = tok_s / no_spec_tok_s

        peak_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
        peak_res_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)
        telemetry = monitor.summarize()

        large_tree_runs[name] = {
            **cfg,
            "status": "OK",
            "total_nodes": 1 + sum(cfg["widths"]),  # type: ignore[arg-type]
            "exact_token_matches": exact_matches,
            "decoded_text": decoded_text,
            "wall_time_s": wall_time_s,
            "throughput_tok_s": tok_s,
            "speedup_vs_no_spec": speedup,
            "torch_max_memory_allocated_mib": peak_alloc_mib,
            "torch_max_memory_reserved_mib": peak_res_mib,
            **telemetry,
            **res,
        }
        print(
            f"[{name}] match={exact_matches}/{max_new_tokens} | wall={wall_time_s:.3f} s | "
            f"tok/s={tok_s:.3f} ({speedup:.2f}x vs No-Spec) | sweeps={res['total_ssd_sweeps']} | "
            f"avg_acc_w_bonus={res['avg_accepted_per_sweep_with_bonus']:.2f} | "
            f"max_acc={res['max_single_sweep_accept_with_bonus']} | "
            f"dist={res['accepted_per_sweep_dist']} | rank_hist={res['draft_rank_histogram']} | "
            f"draft={res['avg_draft_ms']:.1f}ms | verify={res['avg_verify_ms']:.1f}ms | "
            f"alloc={peak_alloc_mib:.2f} MiB | smi_vram={telemetry['vram_peak_mib']} MiB ({telemetry['vram_peak_pct_4096']:.2f}%) | "
            f"ram_rss={telemetry['ram_rss_peak_mib']:.2f} MiB ({telemetry['ram_rss_peak_pct_16107']:.2f}%)"
        )

        gc.collect()
        torch.cuda.empty_cache()

    target_engine.close()

    payload = {
        "batch_scaling_phase3_ref": v3_32b_ref["batch_scaling"],
        "compute_knee_part1": compute_knee,
        "v3_no_spec_ref": v3_32b_ref["no_spec"],
        "v3_linear_dyn_ref": v3_32b_ref["spec_runs"]["v3 Spec Dyn tau=0.50"],
        "v3_tree16_ref": tree_32b_ref["tree_runs"]["v3 Tree-16"],
        "v3_tree28_ref": tree_32b_ref["tree_runs"]["v3 Tree-28"],
        "large_tree_runs": large_tree_runs,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved JSON: {out_path}")


if __name__ == "__main__":
    main()
