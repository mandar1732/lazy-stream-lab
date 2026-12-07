"""Benchmark and fidelity verification for Phase 1B 1-Layer Lazy Streaming Engine."""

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
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from baseline_bench import TelemetryMonitor
from lazy_streamer import LazyStreamEngine


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "models" / "qwen3-4b-bnb-4bit"
    sliced_dir = base_dir / "sliced" / "qwen3-4b"
    baseline_path = base_dir / "results" / "baseline_qwen3_4b.json"
    out_path = base_dir / "results" / "stream_v1_qwen3_4b.json"

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    prompt_token_ids: list[int] = baseline["prompt_token_ids"]
    golden_gen_ids: list[int] = baseline["generated_token_ids"]
    target_new_tokens = len(golden_gen_ids)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    t_init0 = time.perf_counter()
    engine = LazyStreamEngine(
        model_dir=model_dir,
        sliced_dir=sliced_dir,
        lm_head_chunks=4,
        device="cuda:0",
    )
    init_time_s = time.perf_counter() - t_init0

    layer0_quant_ok = engine.verify_layer0_quant_state()
    if not layer0_quant_ok:
        raise RuntimeError("Layer 0 Params4bit.quant_state check failed!")

    # 2-token warmup (excluded from metrics)
    warmup_cache = DynamicCache()
    warmup_ids = torch.tensor([prompt_token_ids[:2]], device="cuda:0", dtype=torch.long)
    w_logits, _ = engine.forward_tokens(warmup_ids, warmup_cache, return_all_logits=False)
    w_next = w_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    _, _ = engine.forward_tokens(w_next, warmup_cache, return_all_logits=False)
    del warmup_cache, warmup_ids, w_logits, w_next
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    # Greedy 64-token generation benchmark with 100 ms telemetry polling
    cache = DynamicCache()
    cur_input = torch.tensor([prompt_token_ids], device="cuda:0", dtype=torch.long)
    generated_ids: list[int] = []
    step_timings: list[dict[str, float]] = []

    monitor = TelemetryMonitor(interval_s=0.1)
    monitor.start()
    t_gen0 = time.perf_counter()

    for _ in range(target_new_tokens):
        logits, t_dict = engine.forward_tokens(
            cur_input, past_key_values=cache, return_all_logits=False
        )
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated_ids.append(int(next_tok.item()))
        step_timings.append(t_dict)
        cur_input = next_tok

    torch.cuda.synchronize(0)
    wall_time_s = time.perf_counter() - t_gen0
    monitor.stop()

    del cache, cur_input, logits, next_tok
    torch.cuda.empty_cache()

    exact_matches = sum(
        1 for a, b in zip(generated_ids, golden_gen_ids) if a == b
    )
    decoded_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    throughput_tok_s = len(generated_ids) / wall_time_s if wall_time_s > 0 else 0.0

    avg_io_ms = statistics.mean(t["io_load_ms"] for t in step_timings)
    avg_compute_ms = statistics.mean(t["compute_ms"] for t in step_timings)
    avg_lm_head_ms = statistics.mean(t["lm_head_ms"] for t in step_timings)
    avg_total_ms = statistics.mean(t["total_ms"] for t in step_timings)

    torch_peak_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
    torch_peak_reserved_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)
    telemetry = monitor.summarize()

    # Batch-size scaling micro-benchmark (q_len = 1, 8, 16)
    prompt_tensor = torch.tensor([prompt_token_ids], device="cuda:0", dtype=torch.long)
    batch_scaling: list[dict[str, float | int]] = []

    for q_len in (1, 8, 16):
        scale_cache = DynamicCache()
        _, _ = engine.forward_tokens(
            prompt_tensor, past_key_values=scale_cache, return_all_logits=False
        )
        torch.cuda.synchronize(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

        spec_tokens = torch.full(
            (1, q_len), prompt_token_ids[-1], device="cuda:0", dtype=torch.long
        )
        t_s0 = time.perf_counter()
        _, s_timings = engine.forward_tokens(
            spec_tokens, past_key_values=scale_cache, return_all_logits=True
        )
        torch.cuda.synchronize(0)
        sweep_ms = (time.perf_counter() - t_s0) * 1000.0
        sweep_peak_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
        sweep_peak_reserved_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)

        effective_tok_s = q_len / (sweep_ms / 1000.0) if sweep_ms > 0 else 0.0
        batch_scaling.append(
            {
                "q_len": q_len,
                "sweep_ms": sweep_ms,
                "io_load_ms": s_timings["io_load_ms"],
                "compute_ms": s_timings["compute_ms"],
                "lm_head_ms": s_timings["lm_head_ms"],
                "effective_tok_s_if_all_accept": effective_tok_s,
                "peak_vram_alloc_mib": sweep_peak_alloc_mib,
                "peak_vram_reserved_mib": sweep_peak_reserved_mib,
            }
        )
        del scale_cache, spec_tokens
        torch.cuda.empty_cache()

    engine.close()

    payload = {
        "engine_init_time_s": init_time_s,
        "embed_pinned": engine.embed_pinned,
        "layer0_quant_state_ok": layer0_quant_ok,
        "prompt_token_count": len(prompt_token_ids),
        "generated_token_count": len(generated_ids),
        "generated_token_ids": generated_ids,
        "exact_token_matches": exact_matches,
        "decoded_text": decoded_text,
        "metrics": {
            "wall_time_s": wall_time_s,
            "throughput_tok_s": throughput_tok_s,
            "avg_io_load_ms": avg_io_ms,
            "avg_compute_ms": avg_compute_ms,
            "avg_lm_head_ms": avg_lm_head_ms,
            "avg_step_total_ms": avg_total_ms,
            "torch_max_memory_allocated_mib": torch_peak_alloc_mib,
            "torch_max_memory_reserved_mib": torch_peak_reserved_mib,
            **telemetry,
        },
        "step_timings": step_timings,
        "batch_scaling": batch_scaling,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    b_m = baseline["metrics"]
    print("=== LAZY-STREAM V1 BENCHMARK COMPLETE ===")
    print(f"Saved JSON: {out_path}")
    print(f"Engine Init: {init_time_s:.3f} s | embed_pinned={engine.embed_pinned} | layer0_quant_ok={layer0_quant_ok}")
    print(f"Token Fidelity: {exact_matches} / {target_new_tokens} exact match")
    print(f"Baseline:  {b_m['wall_time_s']:.3f} s | {b_m['throughput_tok_s']:.2f} tok/s | max_alloc={b_m['torch_max_memory_allocated_mib']:.2f} MiB | smi_peak={b_m['vram_peak_mib']:.1f} MiB")
    print(f"Stream v1: {wall_time_s:.3f} s | {throughput_tok_s:.2f} tok/s | max_alloc={torch_peak_alloc_mib:.2f} MiB | smi_peak={telemetry['vram_peak_mib']:.1f} MiB")
    print(
        f"Per-token avg breakdown: io_load={avg_io_ms:.2f} ms | compute={avg_compute_ms:.2f} ms | "
        f"lm_head={avg_lm_head_ms:.2f} ms | total={avg_total_ms:.2f} ms"
    )
    print(
        f"Telemetry: VRAM Peak/Avg={telemetry['vram_peak_mib']}/{telemetry['vram_avg_mib']:.2f} MiB "
        f"({telemetry['vram_peak_pct_4096']:.2f}%/{telemetry['vram_avg_pct_4096']:.2f}%) | "
        f"GPU Util Peak/Avg={telemetry['gpu_util_peak_pct']}%/{telemetry['gpu_util_avg_pct']:.1f}% | "
        f"Power Peak/Avg={telemetry['power_peak_w']}W/{telemetry['power_avg_w']:.2f}W | "
        f"Temp Peak={telemetry['temp_peak_c']}C | "
        f"RAM Peak={telemetry['ram_rss_peak_mib']:.2f} MiB ({telemetry['ram_rss_peak_pct_16107']:.2f}%)"
    )
    print("\n--- DECODED TEXT ---")
    print(decoded_text)
    print("\n--- BATCH SCALING ---")
    for row in batch_scaling:
        print(
            f"q_len={row['q_len']}: sweep={row['sweep_ms']:.2f} ms | io={row['io_load_ms']:.2f} ms | "
            f"compute={row['compute_ms']:.2f} ms | lm_head={row['lm_head_ms']:.2f} ms | "
            f"eff_tok_s={row['effective_tok_s_if_all_accept']:.2f} | "
            f"peak_alloc={row['peak_vram_alloc_mib']:.2f} MiB | peak_res={row['peak_vram_reserved_mib']:.2f} MiB"
        )


if __name__ == "__main__":
    main()
