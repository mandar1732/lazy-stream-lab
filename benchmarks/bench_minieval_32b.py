"""Path A Step 3 (Part 3 & 4): 9-Prompt Multi-Domain Mini-Eval + Startup-Commit Breakdown on Qwen3-32B."""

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

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adaptive_dijkstra_spec import generate_adaptive_dijkstra_spec
from bench_llamacpp_32b import CoResidencyMonitor
from bench_path_a_256 import generate_no_spec_argmax
from lazy_streamer_v3 import LazyStreamEngineV3


def mem_snapshot(label: str) -> dict[str, object]:
    mi = psutil.Process(os.getpid()).memory_info()
    rss_mib = mi.rss / (1024 ** 2)
    vms_mib = mi.vms / (1024 ** 2)
    priv_mib = getattr(mi, "private", mi.vms) / (1024 ** 2)
    pf_mib = getattr(mi, "pagefile", mi.vms) / (1024 ** 2)
    line = (
        f"[Startup Commit | {label}] rss={rss_mib:.2f} MiB | vms={vms_mib:.2f} MiB | "
        f"private={priv_mib:.2f} MiB | pagefile={pf_mib:.2f} MiB"
    )
    print(line)
    return {
        "stage": label,
        "rss_mib": rss_mib,
        "vms_mib": vms_mib,
        "private_mib": priv_mib,
        "pagefile_mib": pf_mib,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_32b_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"
    slab_32b_dir = base_dir / "slabs" / "qwen3-32b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    out_path = base_dir / "results" / "path_a_step3_minieval_32b.json"

    # Step 4: Startup-Commit Diagnostic (a) Python + torch import
    commit_stages = [mem_snapshot("(a) Python + torch import")]

    tokenizer_32b = AutoTokenizer.from_pretrained(str(model_32b_dir))
    target_engine = LazyStreamEngineV3(
        model_dir=model_32b_dir,
        slab_dir=slab_32b_dir,
        lm_head_chunks=10,
        device="cuda:0",
        ram_cache_layers=0,
    )
    # Step 4: (b) LazyStreamEngineV3 init
    commit_stages.append(mem_snapshot("(b) LazyStreamEngineV3 init"))

    draft_model = AutoModelForCausalLM.from_pretrained(str(draft_dir), device_map={"": 0})
    draft_model.eval()
    # Step 4: (c) Qwen3-0.6B load
    commit_stages.append(mem_snapshot("(c) Qwen3-0.6B load"))

    prompts: list[dict[str, str]] = [
        # Domain 1: Prose / Reasoning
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
        # Domain 2: Code Generation / Refactoring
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
        # Domain 3: Grounded Config / Context Editing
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
        expand_batch=20,
        use_pld=True,
        temperature=0.0,
    )
    torch.cuda.synchronize(0)
    gc.collect()
    torch.cuda.empty_cache()

    # No-Spec 16-token anchor on Prompt 1 (Prose)
    print("\n=== No-Spec 16-Token Anchor (Prompt 1) ===")
    t_ns0 = time.perf_counter()
    ns16 = generate_no_spec_argmax(
        target_engine, prompts[0]["prompt_ids"], max_new_tokens=16, device="cuda:0"  # type: ignore[arg-type]
    )
    torch.cuda.synchronize(0)
    ns16_wall = time.perf_counter() - t_ns0
    ns16_tok_s = 16.0 / ns16_wall
    print(f"[No-Spec 16] wall={ns16_wall:.3f} s | tok/s={ns16_tok_s:.4f}")

    configs = [
        {"id": "k128_greedy", "label": "K*=128 Greedy", "temperature": 0.0},
        {"id": "k128_stochastic_t06", "label": "K*=128 Stochastic (temp=0.6)", "temperature": 0.6},
    ]

    all_runs: dict[str, dict[str, Any]] = {}
    domain_summaries: dict[str, dict[str, Any]] = {}

    for cfg in configs:
        cid = str(cfg["id"])
        temp = float(cfg["temperature"])
        print(f"\n=== Running 9-Prompt Mini-Eval: {cfg['label']} ===")
        per_prompt: dict[str, Any] = {}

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
                expand_batch=20,
                branch_top_k=8,
                max_depth=28,
                use_pld=True,
                temperature=temp,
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

            entry = {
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
            per_prompt[pid] = entry
            print(
                f"  [{cid} | {pid}] tok/s={tok_s:.4f} ({speedup:.2f}x) | sweeps={res['total_ssd_sweeps']} | "
                f"avg_acc={res['avg_accepted_per_sweep_with_bonus']:.2f} | max_acc={res['max_single_sweep_accept_with_bonus']} | "
                f"pld={res['pld_share_of_accepted_drafts_pct']:.1f}% | "
                f"vram={tel['vram_peak_mib']} MiB ({tel['vram_peak_pct_4096']:.2f}%) | "
                f"avail_floor={tel['avail_ram_floor_mib']:.1f} MiB | pf/s={tel['page_faults_per_sec']:.1f}"
            )

        all_runs[cid] = per_prompt

        # Aggregate per-domain + overall means
        dom_agg: dict[str, Any] = {}
        for dom_name in ("prose_reasoning", "code_generation", "grounded_editing", "overall"):
            subset = (
                list(per_prompt.values())
                if dom_name == "overall"
                else [v for v in per_prompt.values() if v["domain"] == dom_name]
            )
            dom_agg[dom_name] = {
                "count": len(subset),
                "mean_tok_s": statistics.mean(x["throughput_tok_s"] for x in subset),
                "mean_speedup_vs_nospec16": statistics.mean(x["speedup_vs_nospec16"] for x in subset),
                "mean_avg_accepted_per_sweep": statistics.mean(
                    x["avg_accepted_per_sweep_with_bonus"] for x in subset
                ),
                "max_single_sweep_accept": max(
                    x["max_single_sweep_accept_with_bonus"] for x in subset
                ),
                "mean_pld_share_pct": statistics.mean(
                    x["pld_share_of_accepted_drafts_pct"] for x in subset
                ),
                "peak_vram_mib": max(float(x["vram_peak_mib"]) for x in subset if x["vram_peak_mib"] is not None),
                "peak_vram_pct_4096": max(float(x["vram_peak_pct_4096"]) for x in subset if x["vram_peak_pct_4096"] is not None),
                "mean_peak_vram_mib": statistics.mean(
                    float(x["vram_peak_mib"]) for x in subset if x["vram_peak_mib"] is not None
                ),
                "mean_peak_vram_pct_4096": statistics.mean(
                    float(x["vram_peak_pct_4096"]) for x in subset if x["vram_peak_pct_4096"] is not None
                ),
                "min_avail_ram_floor_mib": min(
                    float(x["avail_ram_floor_mib"]) for x in subset if x["avail_ram_floor_mib"] is not None
                ),
                "mean_page_faults_per_sec": statistics.mean(
                    float(x["page_faults_per_sec"]) for x in subset if x["page_faults_per_sec"] is not None
                ),
            }
        domain_summaries[cid] = dom_agg

    target_engine.close()

    payload = {
        "k_star": 128,
        "max_new_tokens": 128,
        "startup_commit_stages": commit_stages,
        "no_spec_16_anchor": {
            "prompt_id": prompts[0]["id"],
            "wall_s": ns16_wall,
            "tok_s": ns16_tok_s,
            "generated_token_ids": ns16["generated_token_ids"],
        },
        "domain_summaries": domain_summaries,
        "per_prompt_runs": all_runs,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {out_path}")


if __name__ == "__main__":
    main()
