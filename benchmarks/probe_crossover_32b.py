"""Path A Step 2: Probe Qwen3-32B Compute-I/O Crossover K* with Zero-Spike Streaming Argmax."""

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
import time

import torch
from transformers.cache_utils import DynamicCache

from baseline_bench import TelemetryMonitor
from lazy_streamer_v3 import LazyStreamEngineV3


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_32b_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"
    slab_32b_dir = base_dir / "slabs" / "qwen3-32b"
    baseline_4b_path = base_dir / "results" / "baseline_qwen3_4b.json"
    out_path = base_dir / "results" / "crossover_32b.json"

    baseline_4b = json.loads(baseline_4b_path.read_text(encoding="utf-8"))
    base_ids: list[int] = baseline_4b["prompt_token_ids"]
    prompt_64 = (base_ids * ((64 + len(base_ids) - 1) // len(base_ids)))[:64]
    assert len(prompt_64) == 64

    t_init0 = time.perf_counter()
    engine = LazyStreamEngineV3(
        model_dir=model_32b_dir,
        slab_dir=slab_32b_dir,
        lm_head_chunks=10,
        device="cuda:0",
        ram_cache_layers=0,
    )
    init_s = time.perf_counter() - t_init0
    print(f"Engine v3 init: {init_s:.3f} s | slab_bytes={engine.slab_bytes}")

    # Warmup 2 sweeps (1 prefill + 1 argmax decode)
    p_tensor = torch.tensor([prompt_64], device="cuda:0", dtype=torch.long)
    w_cache = DynamicCache()
    w_next, _ = engine.forward_tokens(
        p_tensor, w_cache, return_all_logits=False, return_argmax_only=True
    )
    _, _ = engine.forward_tokens(
        w_next, w_cache, return_all_logits=True, return_argmax_only=True
    )
    del w_cache, w_next
    torch.cuda.synchronize(0)
    gc.collect()
    torch.cuda.empty_cache()

    q_lens = [64, 128, 256, 384, 512]
    rows: list[dict[str, object]] = []

    for q_len in q_lens:
        scache = DynamicCache()
        spec_toks = torch.full((1, q_len), prompt_64[-1], device="cuda:0", dtype=torch.long)
        out_ids = None
        monitor = TelemetryMonitor(interval_s=0.1)
        try:
            _, _ = engine.forward_tokens(
                p_tensor, scache, return_all_logits=False, return_argmax_only=True
            )
            assert scache.get_seq_length() == 64
            torch.cuda.synchronize(0)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)

            monitor.start()
            t0 = time.perf_counter()
            out_ids, info = engine.forward_tokens(
                spec_toks,
                scache,
                return_all_logits=True,
                return_argmax_only=True,
            )
            torch.cuda.synchronize(0)
            total_sweep_ms = (time.perf_counter() - t0) * 1000.0
            monitor.stop()

            assert out_ids.shape == (1, q_len) and out_ids.dtype == torch.long
            tel = monitor.summarize()
            peak_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
            peak_reserved_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)
            smi_vram_peak = tel["vram_peak_mib"]
            lm_head_ms = float(info["lm_head_ms"])  # type: ignore[arg-type]

            row = {
                "q_len": q_len,
                "status": "OK",
                "total_sweep_ms": total_sweep_ms,
                "lm_head_ms": lm_head_ms,
                "peak_alloc_mib": peak_alloc_mib,
                "peak_reserved_mib": peak_reserved_mib,
                "smi_vram_peak_mib": smi_vram_peak,
                "ram_rss_peak_mib": tel["ram_rss_peak_mib"],
            }
            rows.append(row)
            print(
                f"[q_len={q_len:3d}] sweep={total_sweep_ms:.2f} ms | lm_head={lm_head_ms:.2f} ms | "
                f"alloc={peak_alloc_mib:.2f} MiB | reserved={peak_reserved_mib:.2f} MiB | "
                f"smi_vram={smi_vram_peak} MiB"
            )
        except RuntimeError as exc:
            monitor.stop()
            if "out of memory" in str(exc).lower():
                print(f"[q_len={q_len:3d}] CUDA OOM: {exc}")
                rows.append({"q_len": q_len, "status": "OOM", "error": str(exc)})
            else:
                raise
        finally:
            del out_ids, scache, spec_toks
            gc.collect()
            torch.cuda.empty_cache()

        if rows[-1]["status"] == "OOM":
            break

    engine.close()

    # Select K_star: largest tested q_len (preferring <= 256 if draft_ms would dominate, or 256/384 if safe)
    # where target_peak_nvidia_smi + 650 MiB < 2048 MiB AND total_sweep_ms < 6800 ms
    candidates = [
        r
        for r in rows
        if r["status"] == "OK"
        and r["smi_vram_peak_mib"] is not None
        and (float(r["smi_vram_peak_mib"]) + 650.0 < 2048.0)  # type: ignore[arg-type]
        and float(r["total_sweep_ms"]) < 6800.0  # type: ignore[arg-type]
    ]
    # Cap at 256 unless higher q_len stays fast and well within limits; follow prompt rule:
    # "capped at 256 if draft_ms would dominate, or 256/384 if VRAM stays safe"
    eligible_le_256 = [r for r in candidates if int(r["q_len"]) <= 256]  # type: ignore[arg-type]
    chosen = max(eligible_le_256 or candidates, key=lambda r: int(r["q_len"])) if candidates else None
    k_star = int(chosen["q_len"]) if chosen is not None else 128

    payload = {
        "engine_init_s": init_s,
        "past_len": 64,
        "lm_head_chunks": 10,
        "rows": rows,
        "selected_k_star": k_star,
        "selection_rule": "max q_len (capped at 256 for Step 4 draft latency balance) with smi_vram_peak_mib + 650 < 2048 and total_sweep_ms < 6800",
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Selected K_star = {k_star} | Saved: {out_path}")


if __name__ == "__main__":
    main()
