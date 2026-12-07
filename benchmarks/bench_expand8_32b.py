"""Mission 16 Step 2: expand_batch = 8 Sweep on Qwen3-32B (K* = 128, 9 Prompts Greedy + 3 Stochastic)."""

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

from adaptive_dijkstra_spec import generate_adaptive_dijkstra_spec
from bench_llamacpp_32b import CoResidencyMonitor
from bench_minieval_32b import mem_snapshot
from bench_path_a_256 import generate_no_spec_argmax
from lazy_streamer_v3 import LazyStreamEngineV3


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_32b_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"
    slab_32b_dir = base_dir / "slabs" / "qwen3-32b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    step3_path = base_dir / "results" / "path_a_step3_minieval_32b.json"
    out_path = base_dir / "results" / "path_a_expand8_32b.json"

    step3_data = json.loads(step3_path.read_text(encoding="utf-8"))
    ns16_tok_s = float(step3_data["no_spec_16_anchor"]["tok_s"])
    print(f"Using Step 3 No-Spec 16 anchor: {ns16_tok_s:.4f} tok/s")

    _ = mem_snapshot("Startup")
    tokenizer_32b = AutoTokenizer.from_pretrained(str(model_32b_dir))
    target_engine = LazyStreamEngineV3(
        model_dir=model_32b_dir,
        slab_dir=slab_32b_dir,
        lm_head_chunks=10,
        device="cuda:0",
        ram_cache_layers=0,
    )
    draft_model = AutoModelForCausalLM.from_pretrained(str(draft_dir), device_map={"": 0})
    draft_model.eval()

    prompts: list[dict[str, str]] = [
        {
            "id": "d1_p1_paging",
            "domain": "prose_reasoning",
            "prompt": "Explain how multi-level page tables and TLBs work together in modern CPUs, and why huge pages reduce TLB misses.",
        },
        {
            "id": "d1_p2_btree_lsm",
            "domain": "prose_reasoning",
            "prompt": "Compare B-Trees and LSM-Trees for write-heavy database storage engines across write amplification, read latency, and compaction overhead.",
        },
        {
            "id": "d1_p3_cap",
            "domain": "prose_reasoning",
            "prompt": "Explain the CAP theorem with a concrete distributed key-value store failure scenario showing why you must choose between consistency and availability during a network partition.",
        },
        {
            "id": "d2_p4_lru",
            "domain": "code_generation",
            "prompt": "Write a clean, well-typed Python implementation of an LRU cache with O(1) get and put using a doubly linked list and hash map. Output ONLY the Python code.",
        },
        {
            "id": "d2_p5_refactor",
            "domain": "code_generation",
            "prompt": (
                "Refactor this Python function to add full type hints, validation, and return a dict with keys 'count', 'mean', 'min', 'max'. Output ONLY the Python code:\n\n"
                "```python\n"
                "def process_batch(values, factor=1.0):\n"
                "    out = [v * factor for v in values]\n"
                "    return sum(out) / len(out)\n"
                "```"
            ),
        },
        {
            "id": "d2_p6_ratelimit",
            "domain": "code_generation",
            "prompt": "Write a Python async rate limiter class using a token bucket algorithm with configurable rate_per_sec and burst_capacity. Output ONLY the Python code.",
        },
        {
            "id": "d3_p7_json",
            "domain": "grounded_editing",
            "prompt": (
                "Update ONLY port to 9090 and max_connections to 512 in this JSON config, keeping every other field identical. Output ONLY the JSON:\n\n"
                '{"service": "edge-router", "host": "0.0.0.0", "port": 8080, "tls_enabled": true, "max_connections": 128, "idle_timeout_sec": 45, "log_level": "info"}'
            ),
        },
        {
            "id": "d3_p8_yaml",
            "domain": "grounded_editing",
            "prompt": (
                "Update ONLY replicas from 2 to 5 and memory_limit from 2Gi to 4Gi in this YAML manifest, keeping all other lines identical. Output ONLY the YAML:\n\n"
                "apiVersion: apps/v1\n"
                "kind: Deployment\n"
                "metadata:\n"
                "  name: inference-worker\n"
                "  namespace: prod\n"
                "spec:\n"
                "  replicas: 2\n"
                "  template:\n"
                "    spec:\n"
                "      containers:\n"
                "        - name: worker\n"
                "          image: registry.local/worker:v3.2\n"
                "          resources:\n"
                "            limits:\n"
                "              memory_limit: 2Gi\n"
                '              cpu_limit: "2"'
            ),
        },
        {
            "id": "d3_p9_prose_edit",
            "domain": "grounded_editing",
            "prompt": (
                "Rewrite the paragraph below replacing ONLY 'PostgreSQL 15' with 'PostgreSQL 17' and '250 ms' with '85 ms', keeping every other word and punctuation mark identical:\n\n"
                "In our Q3 latency audit, migrating the analytics cluster to PostgreSQL 15 reduced p99 query latency from 250 ms under peak ingestion load while keeping storage IOPS within budget across all three availability zones."
            ),
        },
    ]

    for p in prompts:
        p["prompt_ids"] = tokenizer_32b.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )["input_ids"][0].tolist()

    # Warmup
    _ = generate_adaptive_dijkstra_spec(
        draft_model=draft_model,
        target_engine=target_engine,
        prompt_ids=prompts[0]["prompt_ids"],  # type: ignore[arg-type]
        k_star=128,
        max_new_tokens=4,
        expand_batch=8,
        use_pld=True,
        temperature=0.0,
    )
    torch.cuda.synchronize(0)
    gc.collect()
    torch.cuda.empty_cache()

    # 1. All 9 prompts under K*=128, expand_batch=8, Greedy
    print("\n=== Running All 9 Prompts: K*=128, expand_batch=8, Greedy ===")
    greedy_runs: dict[str, Any] = {}
    for idx_p, p in enumerate(prompts):
        pid = p["id"]
        p_ids: list[int] = p["prompt_ids"]  # type: ignore[assignment]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

        mon = CoResidencyMonitor(target_pid=os.getpid(), interval_s=0.2)
        mon.start()
        t0 = time.perf_counter()
        res = generate_adaptive_dijkstra_spec(
            draft_model=draft_model,
            target_engine=target_engine,
            prompt_ids=p_ids,
            k_star=128,
            max_new_tokens=128,
            expand_batch=8,
            branch_top_k=8,
            max_depth=28,
            use_pld=True,
            temperature=0.0,
            seed=42 + idx_p,
            device="cuda:0",
        )
        torch.cuda.synchronize(0)
        wall_s = time.perf_counter() - t0
        mon.stop()
        tel = mon.summarize(wall_s)

        gen_toks: list[int] = res["generated_token_ids"]
        tok_s = len(gen_toks) / wall_s
        speedup = tok_s / ns16_tok_s
        decoded = tokenizer_32b.decode(gen_toks, skip_special_tokens=True)

        assert float(tel["vram_peak_mib"] or 0) < 2048.0, f"VRAM exceeded 2048 MiB on {pid}: {tel['vram_peak_mib']}"

        greedy_runs[pid] = {
            "domain": p["domain"],
            "prompt_token_count": len(p_ids),
            "tokens_generated": len(gen_toks),
            "wall_time_s": wall_s,
            "throughput_tok_s": tok_s,
            "speedup_vs_nospec16": speedup,
            "decoded_preview": decoded[:300],
            **tel,
            **{k: v for k, v in res.items() if k != "rounds"},
        }
        print(
            f"  [eb8_greedy | {pid}] tok/s={tok_s:.4f} ({speedup:.2f}x) | sweeps={res['total_ssd_sweeps']} | "
            f"avg_acc={res['avg_accepted_per_sweep_with_bonus']:.2f} | max_acc={res['max_single_sweep_accept_with_bonus']} | "
            f"max_depth={res['max_accepted_depth']} | pld={res['pld_share_of_accepted_drafts_pct']:.1f}% | "
            f"draft={res['avg_draft_ms']:.1f}ms | verify={res['avg_verify_ms']:.1f}ms | "
            f"vram={tel['vram_peak_mib']} MiB ({tel['vram_peak_pct_4096']:.2f}%) | "
            f"avail_floor={tel['avail_ram_floor_mib']:.1f} MiB | pf/s={tel['page_faults_per_sec']:.1f}"
        )

    # Aggregate greedy domain summaries
    greedy_summary: dict[str, Any] = {}
    for dom_name in ("prose_reasoning", "code_generation", "grounded_editing", "overall"):
        subset = (
            list(greedy_runs.values())
            if dom_name == "overall"
            else [v for v in greedy_runs.values() if v["domain"] == dom_name]
        )
        greedy_summary[dom_name] = {
            "count": len(subset),
            "mean_tok_s": statistics.mean(x["throughput_tok_s"] for x in subset),
            "mean_speedup_vs_nospec16": statistics.mean(x["speedup_vs_nospec16"] for x in subset),
            "mean_avg_accepted_per_sweep": statistics.mean(
                x["avg_accepted_per_sweep_with_bonus"] for x in subset
            ),
            "max_single_sweep_accept": max(
                x["max_single_sweep_accept_with_bonus"] for x in subset
            ),
            "max_accepted_depth": max(x["max_accepted_depth"] for x in subset),
            "mean_pld_share_pct": statistics.mean(
                x["pld_share_of_accepted_drafts_pct"] for x in subset
            ),
            "mean_draft_ms": statistics.mean(x["avg_draft_ms"] for x in subset),
            "mean_verify_ms": statistics.mean(x["avg_verify_ms"] for x in subset),
            "peak_vram_mib": max(float(x["vram_peak_mib"]) for x in subset if x["vram_peak_mib"] is not None),
            "peak_vram_pct_4096": max(float(x["vram_peak_pct_4096"]) for x in subset if x["vram_peak_pct_4096"] is not None),
            "min_avail_ram_floor_mib": min(
                float(x["avail_ram_floor_mib"]) for x in subset if x["avail_ram_floor_mib"] is not None
            ),
            "mean_page_faults_per_sec": statistics.mean(
                float(x["page_faults_per_sec"]) for x in subset if x["page_faults_per_sec"] is not None
            ),
        }

    # 2. 3 domain-anchor prompts under K*=128, expand_batch=8, Stochastic (temp=0.6)
    print("\n=== Running 3 Domain-Anchor Prompts: K*=128, expand_batch=8, Stochastic (temp=0.6) ===")
    anchor_indices = {"d1_p1_paging": 0, "d2_p4_lru": 3, "d3_p9_prose_edit": 8}
    stoch_runs: dict[str, Any] = {}
    for pid, idx_p in anchor_indices.items():
        p = prompts[idx_p]
        p_ids = p["prompt_ids"]  # type: ignore[assignment]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

        mon = CoResidencyMonitor(target_pid=os.getpid(), interval_s=0.2)
        mon.start()
        t0 = time.perf_counter()
        res = generate_adaptive_dijkstra_spec(
            draft_model=draft_model,
            target_engine=target_engine,
            prompt_ids=p_ids,  # type: ignore[arg-type]
            k_star=128,
            max_new_tokens=128,
            expand_batch=8,
            branch_top_k=8,
            max_depth=28,
            use_pld=True,
            temperature=0.6,
            seed=42 + idx_p,
            device="cuda:0",
        )
        torch.cuda.synchronize(0)
        wall_s = time.perf_counter() - t0
        mon.stop()
        tel = mon.summarize(wall_s)

        gen_toks = res["generated_token_ids"]
        tok_s = len(gen_toks) / wall_s
        speedup = tok_s / ns16_tok_s
        decoded = tokenizer_32b.decode(gen_toks, skip_special_tokens=True)
        assert float(tel["vram_peak_mib"] or 0) < 2048.0, f"VRAM exceeded 2048 MiB on {pid}: {tel['vram_peak_mib']}"

        stoch_runs[pid] = {
            "domain": p["domain"],
            "prompt_token_count": len(p_ids),
            "tokens_generated": len(gen_toks),
            "wall_time_s": wall_s,
            "throughput_tok_s": tok_s,
            "speedup_vs_nospec16": speedup,
            "decoded_preview": decoded[:300],
            **tel,
            **{k: v for k, v in res.items() if k != "rounds"},
        }
        print(
            f"  [eb8_stoch | {pid}] tok/s={tok_s:.4f} ({speedup:.2f}x) | sweeps={res['total_ssd_sweeps']} | "
            f"avg_acc={res['avg_accepted_per_sweep_with_bonus']:.2f} | max_acc={res['max_single_sweep_accept_with_bonus']} | "
            f"max_depth={res['max_accepted_depth']} | pld={res['pld_share_of_accepted_drafts_pct']:.1f}% | "
            f"draft={res['avg_draft_ms']:.1f}ms | verify={res['avg_verify_ms']:.1f}ms | "
            f"vram={tel['vram_peak_mib']} MiB ({tel['vram_peak_pct_4096']:.2f}%) | "
            f"avail_floor={tel['avail_ram_floor_mib']:.1f} MiB | pf/s={tel['page_faults_per_sec']:.1f}"
        )

    target_engine.close()

    payload = {
        "k_star": 128,
        "expand_batch": 8,
        "max_new_tokens": 128,
        "no_spec_16_tok_s": ns16_tok_s,
        "greedy_summary": greedy_summary,
        "greedy_runs": greedy_runs,
        "stochastic_anchor_runs": stoch_runs,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {out_path}")


if __name__ == "__main__":
    main()
