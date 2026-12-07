"""Phase 4 Benchmark: Tree-Spec-Lazy + Logit-Lens Early-Exit Probe on Qwen3-32B-bnb-4bit."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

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
def run_logit_lens_probe(
    engine: LazyStreamEngineV3,
    prompt_ids: list[int],
    golden_32b_ids: list[int],
    probe_layers: list[int],
    num_tokens: int = 10,
    device: str = "cuda:0",
) -> list[dict[str, object]]:
    cache = DynamicCache()
    cur_input = torch.tensor([prompt_ids], device=device, dtype=torch.long)

    per_layer_records: dict[int, list[dict[str, float | bool]]] = {
        L: [] for L in probe_layers
    }

    for step in range(num_tokens):
        logits, info = engine.forward_tokens(
            cur_input,
            past_key_values=cache,
            return_all_logits=False,
            probe_layers=probe_layers,
        )
        final_tok = int(logits[0, -1].argmax().item())
        assert final_tok == golden_32b_ids[step], (
            f"Logit-lens step {step} mismatch: {final_tok} vs {golden_32b_ids[step]}"
        )
        probes: dict[int, tuple[int, float, float]] = info["probes"]  # type: ignore[assignment]
        for L in probe_layers:
            p_tok, p_prob, p_margin = probes[L]
            per_layer_records[L].append(
                {
                    "correct": (p_tok == final_tok),
                    "top1_prob": p_prob,
                    "margin": p_margin,
                }
            )
        cur_input = torch.tensor([[final_tok]], device=device, dtype=torch.long)

    del cache, cur_input
    torch.cuda.empty_cache()

    summary: list[dict[str, object]] = []
    for L in probe_layers:
        recs = per_layer_records[L]
        right = [r for r in recs if r["correct"]]
        wrong = [r for r in recs if not r["correct"]]
        summary.append(
            {
                "layer": L,
                "agree_count": len(right),
                "total": len(recs),
                "agree_pct": len(right) / len(recs) * 100.0,
                "avg_prob_right": (
                    statistics.mean(float(r["top1_prob"]) for r in right) if right else None
                ),
                "avg_prob_wrong": (
                    statistics.mean(float(r["top1_prob"]) for r in wrong) if wrong else None
                ),
                "avg_margin_right": (
                    statistics.mean(float(r["margin"]) for r in right) if right else None
                ),
                "avg_margin_wrong": (
                    statistics.mean(float(r["margin"]) for r in wrong) if wrong else None
                ),
            }
        )
    return summary


@torch.no_grad()
def draft_tree_batched_clean(
    draft_model: AutoModelForCausalLM,
    draft_cache: DynamicCache,
    cur_tok: int,
    old_len: int,
    level_widths: list[int],
    device: str = "cuda:0",
) -> tuple[list[int], list[int], int]:
    """Build a token tree depth-by-depth with batched draft_model forward passes."""
    tree_tokens: list[int] = [cur_tok]
    parents: list[int] = [-1]
    depths: list[int] = [0]
    cum_logprobs: list[float] = [0.0]

    # Depth 0
    root_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
    root_pos = torch.tensor([[old_len]], device=device, dtype=torch.long)
    out = draft_model(
        input_ids=root_in,
        position_ids=root_pos,
        past_key_values=draft_cache,
        use_cache=True,
    )
    cur_batch_indices = [0]
    cur_batch_logits = out.logits[0]  # (1, vocab)
    num_cached_in_draft = 1

    num_levels = len(level_widths)
    for lvl_idx, width in enumerate(level_widths):
        candidates: list[tuple[float, int, int]] = []
        per_parent_k = min(width, 6)
        log_probs_batch = torch.log_softmax(cur_batch_logits.float(), dim=-1)

        for local_i, node_idx in enumerate(cur_batch_indices):
            top_lps, top_ids = torch.topk(log_probs_batch[local_i], k=per_parent_k)
            base_lp = cum_logprobs[node_idx]
            for r in range(per_parent_k):
                candidates.append(
                    (
                        base_lp + float(top_lps[r].item()),
                        node_idx,
                        int(top_ids[r].item()),
                    )
                )

        candidates.sort(key=lambda x: x[0], reverse=True)
        chosen = candidates[:width]

        new_indices: list[int] = []
        for lp, p_idx, tok_id in chosen:
            new_idx = len(tree_tokens)
            tree_tokens.append(tok_id)
            parents.append(p_idx)
            depths.append(depths[p_idx] + 1)
            cum_logprobs.append(lp)
            new_indices.append(new_idx)

        # Only run draft_model on this level if there is another deeper level to expand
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
                    if u < num_cached_in_draft:
                        col = old_len + u
                    else:
                        # u is inside new_indices
                        col = old_len + num_cached_in_draft + (u - num_cached_in_draft)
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
            cur_batch_logits = out.logits[0]
            num_cached_in_draft += b_len
            cur_batch_indices = new_indices

    assert draft_cache.get_seq_length() == old_len + num_cached_in_draft
    return tree_tokens, parents, num_cached_in_draft


@torch.no_grad()
def generate_tree_speculative(
    draft_model: AutoModelForCausalLM,
    target_engine: LazyStreamEngineV3,
    prompt_ids: list[int],
    level_widths: list[int],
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

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        assert draft_cache.get_seq_length() == old_len

        remaining = max_new_tokens - len(generated)
        effective_widths = level_widths[: max(0, remaining - 1)]

        # A. Batched depth-by-depth tree drafting on 0.6B GPU
        torch.cuda.synchronize(0)
        t_d0 = time.perf_counter()
        tree_tokens, parents, num_cached_in_draft = draft_tree_batched_clean(
            draft_model,
            draft_cache,
            cur_tok=cur_tok,
            old_len=old_len,
            level_widths=effective_widths,
            device=device,
        )
        torch.cuda.synchronize(0)
        draft_ms = (time.perf_counter() - t_d0) * 1000.0
        m = len(tree_tokens)

        # B. Single-sweep 32B tree verification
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

        # C. Lossless greedy tree walk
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
                u = matched_child
            else:
                bonus_tok = pred
                break

        emitted = accepted_tokens + [bonus_tok]
        tokens_emitted = min(len(emitted), remaining)
        generated.extend(emitted[:tokens_emitted])
        cur_tok = bonus_tok

        # D. Exact KV cache compaction (skip if complete)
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

    del target_cache, draft_cache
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
    baseline_4b_path = base_dir / "results" / "baseline_qwen3_4b.json"
    out_path = base_dir / "results" / "tree_spec_qwen3_32b.json"

    v3_32b_ref = json.loads(v3_32b_path.read_text(encoding="utf-8"))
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

    # Part A: Logit-Lens Early-Exit Diagnostic (10 tokens on 32B No-Spec)
    probe_layers = [32, 40, 48, 52, 56, 60]
    print("Running Part A: 32B Logit-Lens Early-Exit Diagnostic (10 tokens)...")
    probe_summary = run_logit_lens_probe(
        target_engine,
        prompt_ids=prompt_ids,
        golden_32b_ids=golden_32b_ids,
        probe_layers=probe_layers,
        num_tokens=10,
    )
    for row in probe_summary:
        print(
            f"  Layer {row['layer']}: agree={row['agree_count']}/{row['total']} ({row['agree_pct']:.0f}%) | "
            f"prob_right={row['avg_prob_right']} | prob_wrong={row['avg_prob_wrong']} | "
            f"margin_right={row['avg_margin_right']} | margin_wrong={row['avg_margin_wrong']}"
        )

    # Part B: Load 0.6B draft model & run 1-round tree warmup
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), device_map={"": 0}
    )
    draft_model.eval()

    _ = generate_tree_speculative(
        draft_model,
        target_engine,
        prompt_ids=prompt_ids,
        level_widths=[3, 5],
        max_new_tokens=4,
    )
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()

    tree_configs = [
        {"name": "v3 Tree-16", "level_widths": [3, 5, 4, 3]},
        {"name": "v3 Tree-28", "level_widths": [4, 7, 7, 5, 4]},
    ]

    tree_runs: dict[str, dict[str, object]] = {}
    for cfg in tree_configs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize(0)

        monitor = TelemetryMonitor(interval_s=0.1)
        monitor.start()
        t0 = time.perf_counter()
        res = generate_tree_speculative(
            draft_model,
            target_engine,
            prompt_ids=prompt_ids,
            level_widths=list(cfg["level_widths"]),  # type: ignore[arg-type]
            max_new_tokens=max_new_tokens,
        )
        torch.cuda.synchronize(0)
        wall_time_s = time.perf_counter() - t0
        monitor.stop()

        gen_ids: list[int] = res["generated_token_ids"]  # type: ignore[assignment]
        exact_matches = sum(1 for a, b in zip(gen_ids, golden_32b_ids) if a == b)
        assert exact_matches == max_new_tokens, (
            f"{cfg['name']} greedy fidelity mismatch: {exact_matches}/{max_new_tokens}"
        )
        decoded_text = tokenizer_32b.decode(gen_ids, skip_special_tokens=True)
        tok_s = len(gen_ids) / wall_time_s if wall_time_s > 0 else 0.0
        speedup = tok_s / no_spec_tok_s

        peak_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
        peak_res_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)
        telemetry = monitor.summarize()

        name = str(cfg["name"])
        tree_runs[name] = {
            **cfg,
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
            f"max_accept={res['max_single_sweep_accept_with_bonus']} | "
            f"draft={res['avg_draft_ms']:.1f}ms | verify={res['avg_verify_ms']:.1f}ms | "
            f"alloc={peak_alloc_mib:.2f} MiB | smi_vram={telemetry['vram_peak_mib']} MiB ({telemetry['vram_peak_pct_4096']:.2f}%) | "
            f"ram_rss={telemetry['ram_rss_peak_mib']:.2f} MiB ({telemetry['ram_rss_peak_pct_16107']:.2f}%)"
        )

    target_engine.close()

    payload = {
        "probe_summary": probe_summary,
        "v3_no_spec_ref": v3_32b_ref["no_spec"],
        "v3_linear_dyn_ref": v3_32b_ref["spec_runs"]["v3 Spec Dyn tau=0.50"],
        "tree_runs": tree_runs,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved JSON: {out_path}")


if __name__ == "__main__":
    main()
