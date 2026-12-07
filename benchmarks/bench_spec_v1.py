"""Phase 1C: Speculative Lazy-Stream benchmark (Qwen3-0.6B draft + Qwen3-4B 1-layer streamed target)."""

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
from lazy_streamer import LazyStreamEngine


def crop_cache(cache: DynamicCache, new_len: int) -> None:
    cur_len = cache.get_seq_length()
    if cur_len > new_len:
        try:
            cache.crop(-(cur_len - new_len))
        except Exception:
            for layer in cache.layers:
                if getattr(layer, "keys", None) is not None:
                    layer.keys = layer.keys[..., :new_len, :]
                    layer.values = layer.values[..., :new_len, :]
    if cache.get_seq_length() != new_len:
        for layer in cache.layers:
            if getattr(layer, "keys", None) is not None:
                layer.keys = layer.keys[..., :new_len, :]
                layer.values = layer.values[..., :new_len, :]
    assert cache.get_seq_length() == new_len, (
        f"crop_cache mismatch: expected {new_len}, got {cache.get_seq_length()}"
    )


@torch.no_grad()
def generate_speculative(
    draft_model: AutoModelForCausalLM,
    target_engine: LazyStreamEngine,
    prompt_ids: list[int],
    max_new_tokens: int = 64,
    draft_k: int = 8,
    device: str = "cuda:0",
) -> dict[str, object]:
    prompt_tensor = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    target_cache = DynamicCache()
    draft_cache = DynamicCache()

    # Prefill both models on prompt_ids (length P)
    t_pre0 = time.perf_counter()
    t_logits, _ = target_engine.forward_tokens(
        prompt_tensor, target_cache, return_all_logits=False, profile_layers=False
    )
    first_tok = int(t_logits[0, -1].argmax().item())
    draft_model(input_ids=prompt_tensor, past_key_values=draft_cache, use_cache=True)
    torch.cuda.synchronize(0)
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    generated: list[int] = [first_tok]
    cur_tok = first_tok

    rounds: list[dict[str, float | int]] = []
    total_drafted = 0
    total_accepted = 0

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        assert draft_cache.get_seq_length() == old_len, (
            f"Cache length mismatch before draft: target={old_len}, draft={draft_cache.get_seq_length()}"
        )

        remaining = max_new_tokens - len(generated)
        K = min(draft_k, remaining)

        # A. Draft K tokens with 0.6B model on GPU
        torch.cuda.synchronize(0)
        t_d0 = time.perf_counter()
        draft_tokens: list[int] = []
        d_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
        for _ in range(K):
            out = draft_model(input_ids=d_in, past_key_values=draft_cache, use_cache=True)
            nxt = int(out.logits[0, -1].argmax().item())
            draft_tokens.append(nxt)
            d_in = torch.tensor([[nxt]], device=device, dtype=torch.long)
        torch.cuda.synchronize(0)
        draft_ms = (time.perf_counter() - t_d0) * 1000.0

        # B. Target parallel verify [cur_tok] + draft_tokens (length K + 1) in ONE SSD sweep
        t_v0 = time.perf_counter()
        verify_ids = torch.tensor(
            [[cur_tok] + draft_tokens], device=device, dtype=torch.long
        )
        t_logits, _ = target_engine.forward_tokens(
            verify_ids, target_cache, return_all_logits=True, profile_layers=False
        )
        t_preds = t_logits[0].argmax(dim=-1).tolist()
        verify_ms = (time.perf_counter() - t_v0) * 1000.0

        # C. Greedy accept + bonus token
        n_accepted = 0
        bonus_tok: int | None = None
        for j in range(K):
            if t_preds[j] == draft_tokens[j]:
                n_accepted += 1
            else:
                bonus_tok = int(t_preds[j])
                break
        if bonus_tok is None:
            bonus_tok = int(t_preds[K])

        accepted_batch = draft_tokens[:n_accepted] + [bonus_tok]
        generated.extend(accepted_batch)
        if len(generated) > max_new_tokens:
            generated = generated[:max_new_tokens]
        cur_tok = bonus_tok

        total_drafted += K
        total_accepted += n_accepted

        # D. Exact KV cache sync (skip if generation complete)
        crop_ms = 0.0
        if len(generated) < max_new_tokens:
            t_c0 = time.perf_counter()
            new_cached_len = old_len + 1 + n_accepted
            crop_cache(target_cache, new_cached_len)
            if n_accepted == K:
                last_draft = torch.tensor(
                    [[draft_tokens[-1]]], device=device, dtype=torch.long
                )
                draft_model(
                    input_ids=last_draft, past_key_values=draft_cache, use_cache=True
                )
            else:
                crop_cache(draft_cache, new_cached_len)
            torch.cuda.synchronize(0)
            crop_ms = (time.perf_counter() - t_c0) * 1000.0
            assert target_cache.get_seq_length() == new_cached_len
            assert draft_cache.get_seq_length() == new_cached_len

        rounds.append(
            {
                "k_drafted": K,
                "n_accepted": n_accepted,
                "tokens_emitted": min(len(accepted_batch), remaining),
                "draft_ms": draft_ms,
                "verify_ms": verify_ms,
                "crop_ms": crop_ms,
            }
        )

    del target_cache, draft_cache
    return {
        "generated_token_ids": generated,
        "prefill_ms": prefill_ms,
        "verify_sweeps": len(rounds),
        "total_ssd_sweeps": 1 + len(rounds),
        "total_drafted": total_drafted,
        "total_accepted": total_accepted,
        "acceptance_rate_pct": (total_accepted / total_drafted * 100.0) if total_drafted else 0.0,
        "avg_accepted_per_sweep": (total_accepted / len(rounds)) if rounds else 0.0,
        "avg_tokens_per_verify_sweep": ((len(generated) - 1) / len(rounds)) if rounds else 0.0,
        "avg_draft_ms": statistics.mean(r["draft_ms"] for r in rounds) if rounds else 0.0,
        "avg_verify_ms": statistics.mean(r["verify_ms"] for r in rounds) if rounds else 0.0,
        "avg_crop_ms": statistics.mean(r["crop_ms"] for r in rounds) if rounds else 0.0,
        "rounds": rounds,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    target_dir = base_dir / "models" / "qwen3-4b-bnb-4bit"
    sliced_dir = base_dir / "sliced" / "qwen3-4b"
    baseline_path = base_dir / "results" / "baseline_qwen3_4b.json"
    stream_v1_path = base_dir / "results" / "stream_v1_qwen3_4b.json"
    out_path = base_dir / "results" / "spec_v1_qwen3_4b.json"

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    stream_v1 = json.loads(stream_v1_path.read_text(encoding="utf-8"))
    prompt_ids: list[int] = baseline["prompt_token_ids"]
    golden_ids: list[int] = baseline["generated_token_ids"]
    max_new_tokens = len(golden_ids)

    tokenizer = AutoTokenizer.from_pretrained(str(target_dir))
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), device_map={"": 0}
    )
    draft_model.eval()

    target_engine = LazyStreamEngine(
        model_dir=target_dir,
        sliced_dir=sliced_dir,
        lm_head_chunks=4,
        device="cuda:0",
    )

    # 1-round warmup (excluded from metrics)
    _ = generate_speculative(
        draft_model, target_engine, prompt_ids, max_new_tokens=4, draft_k=3
    )
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()

    runs: dict[str, dict[str, object]] = {}

    for draft_k in (6, 8, 12):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize(0)

        monitor = TelemetryMonitor(interval_s=0.1)
        monitor.start()
        t0 = time.perf_counter()
        res = generate_speculative(
            draft_model,
            target_engine,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            draft_k=draft_k,
        )
        torch.cuda.synchronize(0)
        wall_time_s = time.perf_counter() - t0
        monitor.stop()

        gen_ids: list[int] = res["generated_token_ids"]  # type: ignore[assignment]
        exact_matches = sum(1 for a, b in zip(gen_ids, golden_ids) if a == b)
        decoded_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        throughput_tok_s = len(gen_ids) / wall_time_s if wall_time_s > 0 else 0.0
        speedup_vs_stream_v1 = (
            throughput_tok_s / stream_v1["metrics"]["throughput_tok_s"]
        )

        peak_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
        peak_reserved_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)
        telemetry = monitor.summarize()

        runs[f"K={draft_k}"] = {
            "draft_k": draft_k,
            "exact_token_matches": exact_matches,
            "decoded_text": decoded_text,
            "wall_time_s": wall_time_s,
            "throughput_tok_s": throughput_tok_s,
            "speedup_vs_stream_v1": speedup_vs_stream_v1,
            "torch_max_memory_allocated_mib": peak_alloc_mib,
            "torch_max_memory_reserved_mib": peak_reserved_mib,
            **telemetry,
            **res,
        }

        print(
            f"[K={draft_k}] match={exact_matches}/{max_new_tokens} | "
            f"wall={wall_time_s:.3f} s | tok/s={throughput_tok_s:.2f} ({speedup_vs_stream_v1:.2f}x vs v1) | "
            f"sweeps={res['total_ssd_sweeps']} (verify={res['verify_sweeps']}) | "
            f"accept={res['total_accepted']}/{res['total_drafted']} ({res['acceptance_rate_pct']:.1f}%) | "
            f"avg_acc/sweep={res['avg_accepted_per_sweep']:.2f} | "
            f"alloc={peak_alloc_mib:.2f} MiB | smi_vram={telemetry['vram_peak_mib']} MiB | "
            f"draft={res['avg_draft_ms']:.1f}ms | verify={res['avg_verify_ms']:.1f}ms | crop={res['avg_crop_ms']:.1f}ms"
        )

    target_engine.close()

    best_key = max(runs.keys(), key=lambda k: runs[k]["throughput_tok_s"])  # type: ignore[arg-type, return-value]
    payload = {
        "baseline_ref": baseline["metrics"],
        "stream_v1_ref": stream_v1["metrics"],
        "winning_config": best_key,
        "runs": runs,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved JSON: {out_path} | Winner: {best_key}")
    print(f"Winner decoded text:\n{runs[best_key]['decoded_text']}")


if __name__ == "__main__":
    main()
