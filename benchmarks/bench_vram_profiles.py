"""Mission 23 Step 3: Empirical Eco vs Balanced vs Nitro Benchmark on 4 GB RTX 3050 Ti."""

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
from bench_moe_phase3 import match_stats
from bench_moe_phase6_final import _run_monitored, run_champ_a_fast_pld
from lazy_moe_engine import LazyMoEEngine
from lazy_streamer_v3 import LazyStreamEngineV3
from profiles import resolve_dense_profile_plan, resolve_moe_profile_plan

PROMPTS: list[dict[str, str]] = [
    {
        "id": "d1_p1_paging",
        "domain": "Prose",
        "prompt": (
            "Explain how multi-level page tables and TLBs work together in modern CPUs, "
            "and why huge pages reduce TLB misses."
        ),
    },
    {
        "id": "d2_p4_lru",
        "domain": "Code",
        "prompt": (
            "Write a clean, well-typed Python implementation of an LRU cache with O(1) "
            "get and put using a doubly linked list and hash map. Output ONLY the Python code."
        ),
    },
]

MAX_NEW_TOKENS = 64
PROFILES = ("eco", "balanced", "nitro")


def _encode_prompt(tok: Any, prompt_text: str) -> list[int]:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )["input_ids"][0].tolist()


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def run_moe_suite(base_dir: Path) -> dict[str, Any]:
    model_dir = base_dir / "models" / "qwen3-30b-a3b-bnb-4bit"
    slab_dir = base_dir / "slabs" / "qwen3-30b-a3b"
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    encoded = {p["id"]: _encode_prompt(tok, p["prompt"]) for p in PROMPTS}

    results: dict[str, Any] = {}
    ref_tokens: dict[str, list[int]] = {}
    eco_mean_tok_s = None

    for prof in PROFILES:
        plan = resolve_moe_profile_plan(prof, slab_dir, moe_mode="champa")
        slots = plan.vram_slots_per_layer
        requested_slots = slots

        while slots >= 1:
            engine: LazyMoEEngine | None = None
            try:
                print(
                    f"\n=== [MoE 30B-A3B | {prof}] Trying L1={slots}/layer "
                    f"(resolved={requested_slots}, target={plan.target_vram_mb:.0f} MiB) ==="
                )
                engine = LazyMoEEngine(
                    model_dir=model_dir,
                    slab_dir=slab_dir,
                    lm_head_chunks=plan.lm_head_chunks,
                    vram_slots_per_layer=slots,
                    ram_slots_per_layer=0,
                    cache_policy="lru",
                    device="cuda:0",
                )
                per_prompt: dict[str, Any] = {}
                for p in PROMPTS:
                    pid = p["id"]
                    engine.reset_cache()
                    res, wall_s, tel, pt_res, pt_alloc = _run_monitored(
                        lambda pid=pid: run_champ_a_fast_pld(
                            engine=engine,
                            prompt_ids=encoded[pid],
                            max_new_tokens=MAX_NEW_TOKENS,
                            device="cuda:0",
                        )
                    )
                    gen_ids = list(res["generated_token_ids"])
                    if prof == "eco":
                        ref_tokens[pid] = gen_ids
                    exact, pref = match_stats(gen_ids, ref_tokens[pid])
                    tok_s = len(gen_ids) / max(1e-6, wall_s)
                    vram_mib = float(tel["vram_peak_mib"] or 0.0)
                    vram_pct = 100.0 * vram_mib / 4096.0
                    avail_mib = float(tel["avail_ram_floor_mib"] or 0.0)
                    per_prompt[pid] = {
                        "wall_time_s": wall_s,
                        "throughput_tok_s": tok_s,
                        "l1_hit_rate_pct": float(res["l1_hit_rate_pct"]),
                        "mean_cold_ssd_experts_per_layer": float(
                            res["mean_cold_ssd_experts_per_layer"]
                        ),
                        "ssd_mib_per_sweep": float(res["ssd_mib_per_sweep"]),
                        "avg_verify_ms": float(res["avg_verify_ms"]),
                        "avg_accepted_per_sweep": float(
                            res["avg_accepted_per_sweep_with_bonus"]
                        ),
                        "vram_peak_mib": vram_mib,
                        "vram_peak_pct_4096": vram_pct,
                        "pytorch_peak_reserved_mib": pt_res,
                        "pytorch_peak_alloc_mib": pt_alloc,
                        "avail_ram_floor_mib": avail_mib,
                        "page_faults_per_sec": float(tel["page_faults_per_sec"] or 0.0),
                        "exact_match": exact,
                        "prefix_match": pref,
                        "generated_token_ids": gen_ids,
                    }
                    print(
                        f"  [MoE {prof} | {pid}] {tok_s:.4f} tok/s | L1={per_prompt[pid]['l1_hit_rate_pct']:.1f}% | "
                        f"cold={per_prompt[pid]['mean_cold_ssd_experts_per_layer']:.2f}/L | "
                        f"ssd={per_prompt[pid]['ssd_mib_per_sweep']:.1f} MiB | "
                        f"VRAM={vram_mib:.0f} MiB ({vram_pct:.1f}%) | "
                        f"AvailRAM={avail_mib:.0f} MiB | match={exact}/{MAX_NEW_TOKENS}"
                    )

                mean_tok_s = statistics.mean(
                    per_prompt[p["id"]]["throughput_tok_s"] for p in PROMPTS
                )
                if eco_mean_tok_s is None:
                    eco_mean_tok_s = mean_tok_s

                results[prof] = {
                    "profile": prof,
                    "requested_slots_per_layer": requested_slots,
                    "actual_slots_per_layer": slots,
                    "l1_vram_mib": slots * plan.num_layers * plan.expert_slab_mb,
                    "lm_head_chunks": plan.lm_head_chunks,
                    "target_vram_mib": plan.target_vram_mb,
                    "mean_tok_s": mean_tok_s,
                    "speedup_vs_eco": mean_tok_s / eco_mean_tok_s,
                    "mean_l1_hit_rate_pct": statistics.mean(
                        per_prompt[p["id"]]["l1_hit_rate_pct"] for p in PROMPTS
                    ),
                    "mean_cold_ssd_experts_per_layer": statistics.mean(
                        per_prompt[p["id"]]["mean_cold_ssd_experts_per_layer"]
                        for p in PROMPTS
                    ),
                    "mean_ssd_mib_per_sweep": statistics.mean(
                        per_prompt[p["id"]]["ssd_mib_per_sweep"] for p in PROMPTS
                    ),
                    "mean_verify_ms": statistics.mean(
                        per_prompt[p["id"]]["avg_verify_ms"] for p in PROMPTS
                    ),
                    "peak_vram_mib": max(
                        per_prompt[p["id"]]["vram_peak_mib"] for p in PROMPTS
                    ),
                    "peak_vram_pct_4096": max(
                        per_prompt[p["id"]]["vram_peak_pct_4096"] for p in PROMPTS
                    ),
                    "min_avail_ram_floor_mib": min(
                        per_prompt[p["id"]]["avail_ram_floor_mib"] for p in PROMPTS
                    ),
                    "min_exact_match": min(
                        per_prompt[p["id"]]["exact_match"] for p in PROMPTS
                    ),
                    "per_prompt": per_prompt,
                }
                break
            except Exception as exc:
                if not _is_oom(exc) or slots <= 1:
                    raise
                print(
                    f"[OOM Fallback] MoE {prof} L1={slots}/layer hit CUDA OOM ({exc}); "
                    f"stepping back to L1={slots - 1}/layer"
                )
                slots -= 1
            finally:
                if engine is not None:
                    engine.close()
                    del engine
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(0)

    return results


def run_dense_suite(base_dir: Path) -> dict[str, Any]:
    model_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"
    slab_dir = base_dir / "slabs" / "qwen3-32b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    encoded = {p["id"]: _encode_prompt(tok, p["prompt"]) for p in PROMPTS}

    results: dict[str, Any] = {}
    ref_tokens: dict[str, list[int]] = {}
    eco_mean_tok_s = None

    for prof in PROFILES:
        plan = resolve_dense_profile_plan(prof, slab_dir, has_draft_model=True)
        pinned = plan.vram_pinned_layers
        requested_pinned = pinned

        while pinned >= 0:
            engine: LazyStreamEngineV3 | None = None
            draft_model: AutoModelForCausalLM | None = None
            try:
                print(
                    f"\n=== [Dense 32B | {prof}] Trying pinned_layers={pinned}/64 "
                    f"(resolved={requested_pinned}, K*={plan.k_star}, eb={plan.expand_batch}, "
                    f"target={plan.target_vram_mb:.0f} MiB) ==="
                )
                engine = LazyStreamEngineV3(
                    model_dir=model_dir,
                    slab_dir=slab_dir,
                    lm_head_chunks=plan.lm_head_chunks,
                    device="cuda:0",
                    ram_cache_layers=0,
                    vram_pinned_layers=pinned,
                )
                draft_model = AutoModelForCausalLM.from_pretrained(
                    str(draft_dir), dtype=torch.bfloat16, device_map="cuda:0"
                )
                draft_model.eval()

                ssd_gib_per_sweep = (
                    (engine.num_hidden_layers - pinned) * engine.slab_bytes
                ) / (1024 ** 3)
                per_prompt: dict[str, Any] = {}
                for p in PROMPTS:
                    pid = p["id"]
                    res, wall_s, tel, pt_res, pt_alloc = _run_monitored(
                        lambda pid=pid: generate_adaptive_dijkstra_spec(
                            draft_model=draft_model,
                            target_engine=engine,
                            prompt_ids=encoded[pid],
                            k_star=plan.k_star,
                            max_new_tokens=MAX_NEW_TOKENS,
                            expand_batch=plan.expand_batch,
                            branch_top_k=8,
                            max_depth=24,
                            use_pld=True,
                            temperature=0.0,
                            device="cuda:0",
                        )
                    )
                    gen_ids = list(res["generated_token_ids"])
                    if prof == "eco":
                        ref_tokens[pid] = gen_ids
                    exact, pref = match_stats(gen_ids, ref_tokens[pid])
                    tok_s = len(gen_ids) / max(1e-6, wall_s)
                    avg_verify_ms = statistics.mean(
                        float(r["verify_ms"]) for r in res["rounds"]
                    )
                    vram_mib = float(tel["vram_peak_mib"] or 0.0)
                    vram_pct = 100.0 * vram_mib / 4096.0
                    avail_mib = float(tel["avail_ram_floor_mib"] or 0.0)
                    per_prompt[pid] = {
                        "wall_time_s": wall_s,
                        "throughput_tok_s": tok_s,
                        "avg_verify_ms": avg_verify_ms,
                        "avg_accepted_per_sweep": float(res["avg_accepted_per_sweep_with_bonus"]),
                        "ssd_gib_per_sweep": ssd_gib_per_sweep,
                        "vram_peak_mib": vram_mib,
                        "vram_peak_pct_4096": vram_pct,
                        "pytorch_peak_reserved_mib": pt_res,
                        "pytorch_peak_alloc_mib": pt_alloc,
                        "avail_ram_floor_mib": avail_mib,
                        "page_faults_per_sec": float(tel["page_faults_per_sec"] or 0.0),
                        "exact_match": exact,
                        "prefix_match": pref,
                        "generated_token_ids": gen_ids,
                    }
                    print(
                        f"  [Dense {prof} | {pid}] {tok_s:.4f} tok/s | verify={avg_verify_ms:.1f} ms | "
                        f"ssd={ssd_gib_per_sweep:.2f} GiB/swp | "
                        f"VRAM={vram_mib:.0f} MiB ({vram_pct:.1f}%) | "
                        f"AvailRAM={avail_mib:.0f} MiB | pref={pref}/{MAX_NEW_TOKENS} exact={exact}/{MAX_NEW_TOKENS}"
                    )

                mean_tok_s = statistics.mean(
                    per_prompt[p["id"]]["throughput_tok_s"] for p in PROMPTS
                )
                if eco_mean_tok_s is None:
                    eco_mean_tok_s = mean_tok_s

                results[prof] = {
                    "profile": prof,
                    "requested_pinned_layers": requested_pinned,
                    "actual_pinned_layers": pinned,
                    "pinned_vram_mib": pinned * plan.layer_slab_mb,
                    "k_star": plan.k_star,
                    "expand_batch": plan.expand_batch,
                    "lm_head_chunks": plan.lm_head_chunks,
                    "target_vram_mib": plan.target_vram_mb,
                    "ssd_gib_per_sweep": ssd_gib_per_sweep,
                    "mean_tok_s": mean_tok_s,
                    "speedup_vs_eco": mean_tok_s / eco_mean_tok_s,
                    "mean_verify_ms": statistics.mean(
                        per_prompt[p["id"]]["avg_verify_ms"] for p in PROMPTS
                    ),
                    "peak_vram_mib": max(
                        per_prompt[p["id"]]["vram_peak_mib"] for p in PROMPTS
                    ),
                    "peak_vram_pct_4096": max(
                        per_prompt[p["id"]]["vram_peak_pct_4096"] for p in PROMPTS
                    ),
                    "min_avail_ram_floor_mib": min(
                        per_prompt[p["id"]]["avail_ram_floor_mib"] for p in PROMPTS
                    ),
                    "min_prefix_match": min(
                        per_prompt[p["id"]]["prefix_match"] for p in PROMPTS
                    ),
                    "min_exact_match": min(
                        per_prompt[p["id"]]["exact_match"] for p in PROMPTS
                    ),
                    "per_prompt": per_prompt,
                }
                break
            except Exception as exc:
                if not _is_oom(exc) or pinned <= 0:
                    raise
                print(
                    f"[OOM Fallback] Dense {prof} pinned_layers={pinned} hit CUDA OOM ({exc}); "
                    f"stepping back to pinned_layers={pinned - 1}"
                )
                pinned -= 1
            finally:
                if draft_model is not None:
                    del draft_model
                if engine is not None:
                    engine.close()
                    del engine
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(0)

    return results


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    out_path = base_dir / "results" / "vram_profiles_eco_vs_nitro.json"

    t0 = time.perf_counter()
    moe_res = run_moe_suite(base_dir)
    dense_res = run_dense_suite(base_dir)
    elapsed_s = time.perf_counter() - t0

    payload = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompts": [p["id"] for p in PROMPTS],
        "elapsed_s": elapsed_s,
        "moe_30b_a3b": moe_res,
        "dense_32b": dense_res,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({elapsed_s:.1f} s)")


if __name__ == "__main__":
    main()
