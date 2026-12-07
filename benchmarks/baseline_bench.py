"""Full-GPU baseline benchmark for unsloth/Qwen3-4B-bnb-4bit."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class TelemetryMonitor:
    """Polls nvidia-smi and process RSS every 100 ms in a background thread."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self.proc = psutil.Process(os.getpid())
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, float | None]] = []

    @staticmethod
    def _parse_float(val: str) -> float | None:
        val = val.strip()
        if not val or "N/A" in val or "Not Supported" in val:
            return None
        try:
            return float(val)
        except ValueError:
            return None

    def _sample_once(self) -> None:
        rss_mib = self.proc.memory_info().rss / (1024 ** 2)
        vram_used: float | None = None
        gpu_util: float | None = None
        power_w: float | None = None
        temp_c: float | None = None

        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = res.stdout.strip().splitlines()[0].split(",")
                if len(parts) >= 4:
                    vram_used = self._parse_float(parts[0])
                    gpu_util = self._parse_float(parts[1])
                    power_w = self._parse_float(parts[2])
                    temp_c = self._parse_float(parts[3])
        except Exception:
            pass

        self.samples.append(
            {
                "rss_mib": rss_mib,
                "vram_used_mib": vram_used,
                "gpu_util_pct": gpu_util,
                "power_w": power_w,
                "temp_c": temp_c,
            }
        )

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._sample_once()
            self._stop_event.wait(self.interval_s)

    def start(self) -> None:
        self.samples.clear()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._sample_once()

    def summarize(self) -> dict[str, float | int | None]:
        def stats(key: str) -> tuple[float | None, float | None]:
            vals = [s[key] for s in self.samples if s[key] is not None]
            if not vals:
                return None, None
            return max(vals), statistics.mean(vals)  # type: ignore[arg-type]

        vram_peak, vram_avg = stats("vram_used_mib")
        util_peak, util_avg = stats("gpu_util_pct")
        power_peak, power_avg = stats("power_w")
        temp_peak, _ = stats("temp_c")
        ram_peak, ram_avg = stats("rss_mib")

        return {
            "num_samples": len(self.samples),
            "vram_peak_mib": vram_peak,
            "vram_avg_mib": vram_avg,
            "vram_peak_pct_4096": (vram_peak / 4096.0 * 100.0) if vram_peak is not None else None,
            "vram_avg_pct_4096": (vram_avg / 4096.0 * 100.0) if vram_avg is not None else None,
            "gpu_util_peak_pct": util_peak,
            "gpu_util_avg_pct": util_avg,
            "power_peak_w": power_peak,
            "power_avg_w": power_avg,
            "temp_peak_c": temp_peak,
            "ram_rss_peak_mib": ram_peak,
            "ram_rss_avg_mib": ram_avg,
            "ram_rss_peak_pct_16107": (ram_peak / 16107.0 * 100.0) if ram_peak is not None else None,
        }


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    local_dir = base_dir / "models" / "qwen3-4b-bnb-4bit"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    config_json = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    quant_config = config_json.get("quantization_config")

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(local_dir))
    model = AutoModelForCausalLM.from_pretrained(str(local_dir), device_map={"": 0})
    torch.cuda.synchronize()
    load_time_s = time.perf_counter() - t_load0

    messages = [
        {
            "role": "user",
            "content": "Explain in 3 concise bullet points how virtual memory paging works in modern operating systems.",
        }
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
    prompt_token_ids = inputs["input_ids"][0].tolist()

    # 5-token warmup (excluded from metrics)
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=5, do_sample=False, use_cache=True)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats(0)
    torch.cuda.synchronize()

    monitor = TelemetryMonitor(interval_s=0.1)
    monitor.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    wall_time_s = time.perf_counter() - t0
    monitor.stop()

    gen_token_ids = output_ids[0, len(prompt_token_ids) :].tolist()
    tokens_generated = len(gen_token_ids)
    throughput_tok_s = tokens_generated / wall_time_s if wall_time_s > 0 else 0.0
    decoded_text = tokenizer.decode(gen_token_ids, skip_special_tokens=True)

    torch_peak_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
    torch_peak_reserved_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)
    telemetry = monitor.summarize()

    layer0_sig = str(inspect.signature(model.model.layers[0].forward))
    rotary_sig = str(inspect.signature(model.model.rotary_emb.forward))
    tie_word_embeddings = bool(model.config.tie_word_embeddings)

    payload = {
        "model_dir": str(local_dir),
        "load_time_s": load_time_s,
        "prompt_token_count": len(prompt_token_ids),
        "prompt_token_ids": prompt_token_ids,
        "generated_token_count": tokens_generated,
        "generated_token_ids": gen_token_ids,
        "decoded_text": decoded_text,
        "metrics": {
            "wall_time_s": wall_time_s,
            "tokens_generated": tokens_generated,
            "throughput_tok_s": throughput_tok_s,
            "torch_max_memory_allocated_mib": torch_peak_alloc_mib,
            "torch_max_memory_reserved_mib": torch_peak_reserved_mib,
            **telemetry,
        },
        "introspection": {
            "layer0_forward_signature": layer0_sig,
            "rotary_emb_forward_signature": rotary_sig,
            "tie_word_embeddings": tie_word_embeddings,
            "quantization_config": quant_config,
        },
    }

    out_path = results_dir / "baseline_qwen3_4b.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== BASELINE BENCHMARK COMPLETE ===")
    print(f"Saved JSON: {out_path}")
    print(f"Load Time: {load_time_s:.3f} s")
    print(f"Prompt Tokens: {len(prompt_token_ids)} | Generated Tokens: {tokens_generated}")
    print(f"Wall Time: {wall_time_s:.3f} s | Throughput: {throughput_tok_s:.2f} tok/s")
    print(f"torch.cuda.max_memory_allocated: {torch_peak_alloc_mib:.2f} MiB")
    print(f"torch.cuda.max_memory_reserved: {torch_peak_reserved_mib:.2f} MiB")
    print(
        f"nvidia-smi VRAM Peak / Avg: {telemetry['vram_peak_mib']} MiB ({telemetry['vram_peak_pct_4096']:.2f}%) / "
        f"{telemetry['vram_avg_mib']:.2f} MiB ({telemetry['vram_avg_pct_4096']:.2f}%)"
    )
    print(
        f"GPU Util Peak / Avg: {telemetry['gpu_util_peak_pct']}% / {telemetry['gpu_util_avg_pct']:.1f}%"
    )
    print(f"Power Peak / Avg: {telemetry['power_peak_w']} W / {telemetry['power_avg_w']} W")
    print(f"Peak Temp: {telemetry['temp_peak_c']} C")
    print(
        f"Process RAM RSS Peak: {telemetry['ram_rss_peak_mib']:.2f} MiB ({telemetry['ram_rss_peak_pct_16107']:.2f}%)"
    )
    print("\n--- DECODED TEXT ---")
    print(decoded_text)
    print("\n--- INTROSPECTION ---")
    print(f"1. model.model.layers[0].forward: {layer0_sig}")
    print(f"2. model.model.rotary_emb.forward: {rotary_sig}")
    print(f"3. model.config.tie_word_embeddings: {tie_word_embeddings}")
    print("4. quantization_config:")
    print(json.dumps(quant_config, indent=2))


if __name__ == "__main__":
    main()
