"""Step 4 Benchmark: Engine v3 (Direct-NVMe Slab Streamer) vs Engine v2 on Qwen3-8B-bnb-4bit."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from baseline_bench import TelemetryMonitor
from bench_qwen3_8b import generate_no_spec_v2
from bench_spec_v2 import generate_speculative_v2
from lazy_streamer_v3 import LazyStreamEngineV3


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_8b_dir = base_dir / "models" / "qwen3-8b-bnb-4bit"
    slab_8b_dir = base_dir / "slabs" / "qwen3-8b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    baseline_4b_path = base_dir / "results" / "baseline_qwen3_4b.json"
    v2_path = base_dir / "results" / "spec_v2_qwen3_8b.json"
    out_path = base_dir / "results" / "spec_v3_qwen3_8b.json"

    baseline_4b = json.loads(baseline_4b_path.read_text(encoding="utf-8"))
    v2_data = json.loads(v2_path.read_text(encoding="utf-8"))
    golden_8b_ids: list[int] = v2_data["no_spec"]["generated_token_ids"]
    max_new_tokens = len(golden_8b_ids)

    tokenizer_8b = AutoTokenizer.from_pretrained(str(model_8b_dir))
    messages = [
        {
            "role": "user",
            "content": "Explain in 3 concise bullet points how virtual memory paging works in modern operating systems.",
        }
    ]
    inputs_8b = tokenizer_8b.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )
    prompt_ids = inputs_8b["input_ids"][0].tolist()
    assert prompt_ids == baseline_4b["prompt_token_ids"]

    t_init0 = time.perf_counter()
    target_engine = LazyStreamEngineV3(
        model_dir=model_8b_dir,
        slab_dir=slab_8b_dir,
        lm_head_chunks=8,
        device="cuda:0",
    )
    engine_init_s = time.perf_counter() - t_init0
    print(
        f"8B Engine v3 init: {engine_init_s:.3f} s | tied_lm_head={target_engine.tied_lm_head} | "
        f"lm_head_pinned={target_engine.lm_head_pinned} | slab_bytes={target_engine.slab_bytes}"
    )

    # 2-token warmup (excluded from metrics)
    prompt_tensor = torch.tensor([prompt_ids], device="cuda:0", dtype=torch.long)
    w_cache = DynamicCache()
    w_logits, _ = target_engine.forward_tokens(prompt_tensor, w_cache, return_all_logits=False)
    w_next = w_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    _, _ = target_engine.forward_tokens(w_next, w_cache, return_all_logits=False)
    del w_cache, w_logits, w_next
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()

    # 1. Standalone 8B Batch-Scaling Micro-Benchmark (q_len = 1, 8, 16)
    batch_scaling: list[dict[str, float | int]] = []
    for q_len in (1, 8, 16):
        scache = DynamicCache()
        _, _ = target_engine.forward_tokens(prompt_tensor, scache, return_all_logits=False)
        torch.cuda.synchronize(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

        spec_toks = torch.full(
            (1, q_len), prompt_ids[-1], device="cuda:0", dtype=torch.long
        )
        t_s0 = time.perf_counter()
        _, s_timings = target_engine.forward_tokens(
            spec_toks, scache, return_all_logits=True
        )
        torch.cuda.synchronize(0)
        sweep_ms = (time.perf_counter() - t_s0) * 1000.0
        peak_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
        peak_reserved_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)
        eff_tok_s = q_len / (sweep_ms / 1000.0) if sweep_ms > 0 else 0.0
        batch_scaling.append(
            {
                "q_len": q_len,
                "sweep_ms": sweep_ms,
                "lm_head_ms": s_timings["lm_head_ms"],
                "effective_tok_s_if_all_accept": eff_tok_s,
                "peak_vram_alloc_mib": peak_alloc_mib,
                "peak_vram_reserved_mib": peak_reserved_mib,
            }
        )
        print(
            f"[8B v3 Batch q_len={q_len}] sweep={sweep_ms:.2f} ms | lm_head={s_timings['lm_head_ms']:.2f} ms | "
            f"eff_tok_s={eff_tok_s:.2f} | alloc={peak_alloc_mib:.2f} MiB | res={peak_reserved_mib:.2f} MiB"
        )
        del scache, spec_toks
        torch.cuda.empty_cache()

    # 2. 8B No-Spec Ground Truth Verification (64 greedy tokens)
    v2_no_spec_tok_s = float(v2_data["no_spec"]["throughput_tok_s"])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    torch.cuda.synchronize(0)

    ns_monitor = TelemetryMonitor(interval_s=0.1)
    ns_monitor.start()
    t_ns0 = time.perf_counter()
    ns_res = generate_no_spec_v2(
        target_engine, prompt_ids, max_new_tokens=max_new_tokens, device="cuda:0"
    )
    torch.cuda.synchronize(0)
    ns_wall_s = time.perf_counter() - t_ns0
    ns_monitor.stop()

    ns_ids: list[int] = ns_res["generated_token_ids"]  # type: ignore[assignment]
    ns_matches = sum(1 for a, b in zip(ns_ids, golden_8b_ids) if a == b)
    assert ns_matches == max_new_tokens, f"v3 No-Spec mismatch: {ns_matches}/{max_new_tokens}"
    ns_decoded = tokenizer_8b.decode(ns_ids, skip_special_tokens=True)
    ns_tok_s = len(ns_ids) / ns_wall_s if ns_wall_s > 0 else 0.0
    ns_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
    ns_res_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)
    ns_tel = ns_monitor.summarize()
    ns_sweep_times: list[float] = ns_res["sweep_times_ms"]  # type: ignore[assignment]
    ns_avg_verify_ms = sum(ns_sweep_times) / len(ns_sweep_times)

    v3_no_spec_summary = {
        "name": "v3 No-Spec",
        "exact_token_matches": ns_matches,
        "generated_token_ids": ns_ids,
        "decoded_text": ns_decoded,
        "wall_time_s": ns_wall_s,
        "throughput_tok_s": ns_tok_s,
        "speedup_vs_v2_no_spec": ns_tok_s / v2_no_spec_tok_s,
        "total_ssd_sweeps": max_new_tokens,
        "avg_draft_ms": None,
        "avg_verify_ms": ns_avg_verify_ms,
        "torch_max_memory_allocated_mib": ns_alloc_mib,
        "torch_max_memory_reserved_mib": ns_res_mib,
        **ns_tel,
    }
    print(
        f"[v3 No-Spec] match={ns_matches}/{max_new_tokens} | wall={ns_wall_s:.3f} s | "
        f"tok/s={ns_tok_s:.2f} ({ns_tok_s / v2_no_spec_tok_s:.2f}x vs v2) | "
        f"avg_sweep={ns_avg_verify_ms:.1f} ms | alloc={ns_alloc_mib:.2f} MiB | "
        f"smi_vram={ns_tel['vram_peak_mib']} MiB ({ns_tel['vram_peak_pct_4096']:.2f}%) | "
        f"ram_rss={ns_tel['ram_rss_peak_mib']:.2f} MiB ({ns_tel['ram_rss_peak_pct_16107']:.2f}%)"
    )
    torch.cuda.empty_cache()

    # 3. Load 0.6B draft model & run 1-round warmup
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), device_map={"": 0}
    )
    draft_model.eval()

    _ = generate_speculative_v2(
        draft_model,
        target_engine,
        prompt_ids,
        max_new_tokens=4,
        min_k=2,
        max_k=4,
        tau=0.50,
    )
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()

    configs = [
        {"name": "v3 Spec K=6", "min_k": 6, "max_k": 6, "tau": None},
        {"name": "v3 Spec K=8", "min_k": 8, "max_k": 8, "tau": None},
        {"name": "v3 Spec Dyn tau=0.50", "min_k": 2, "max_k": 12, "tau": 0.50},
    ]

    spec_runs: dict[str, dict[str, object]] = {}
    for cfg in configs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize(0)

        monitor = TelemetryMonitor(interval_s=0.1)
        monitor.start()
        t0 = time.perf_counter()
        res = generate_speculative_v2(
            draft_model,
            target_engine,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            min_k=int(cfg["min_k"]),
            max_k=int(cfg["max_k"]),
            tau=cfg["tau"],  # type: ignore[arg-type]
        )
        torch.cuda.synchronize(0)
        wall_time_s = time.perf_counter() - t0
        monitor.stop()

        gen_ids: list[int] = res["generated_token_ids"]  # type: ignore[assignment]
        exact_matches = sum(1 for a, b in zip(gen_ids, golden_8b_ids) if a == b)
        assert exact_matches == max_new_tokens, (
            f"v3 fidelity mismatch on {cfg['name']}: {exact_matches}/{max_new_tokens}"
        )
        decoded_text = tokenizer_8b.decode(gen_ids, skip_special_tokens=True)
        tok_s = len(gen_ids) / wall_time_s if wall_time_s > 0 else 0.0
        speedup_vs_v2_ns = tok_s / v2_no_spec_tok_s

        peak_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
        peak_res_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)
        telemetry = monitor.summarize()

        name = str(cfg["name"])
        spec_runs[name] = {
            **cfg,
            "exact_token_matches": exact_matches,
            "decoded_text": decoded_text,
            "wall_time_s": wall_time_s,
            "throughput_tok_s": tok_s,
            "speedup_vs_v2_no_spec": speedup_vs_v2_ns,
            "torch_max_memory_allocated_mib": peak_alloc_mib,
            "torch_max_memory_reserved_mib": peak_res_mib,
            **telemetry,
            **res,
        }
        print(
            f"[{name}] match={exact_matches}/{max_new_tokens} | wall={wall_time_s:.3f} s | "
            f"tok/s={tok_s:.2f} ({speedup_vs_v2_ns:.2f}x vs v2 No-Spec) | sweeps={res['total_ssd_sweeps']} | "
            f"draft={res['avg_draft_ms']:.1f}ms | verify={res['avg_verify_ms']:.1f}ms | "
            f"alloc={peak_alloc_mib:.2f} MiB | smi_vram={telemetry['vram_peak_mib']} MiB ({telemetry['vram_peak_pct_4096']:.2f}%) | "
            f"ram_rss={telemetry['ram_rss_peak_mib']:.2f} MiB ({telemetry['ram_rss_peak_pct_16107']:.2f}%)"
        )

    target_engine.close()

    payload = {
        "engine_v3_init_s": engine_init_s,
        "slab_bytes": target_engine.slab_bytes,
        "batch_scaling_v3": batch_scaling,
        "batch_scaling_v2_ref": v2_data["batch_scaling"],
        "v2_no_spec_ref": v2_data["no_spec"],
        "v2_spec_k8_ref": v2_data["spec_runs"]["Spec-Lazy v2 Fixed K=8"],
        "v3_no_spec": v3_no_spec_summary,
        "v3_spec_runs": spec_runs,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved JSON: {out_path}")


if __name__ == "__main__":
    main()
