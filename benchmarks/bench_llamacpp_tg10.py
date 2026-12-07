"""Path A Step 3 (Part 1): Unaborted llama.cpp Pure-Decode (tg10) Sanity Check."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
from pathlib import Path
import subprocess
import time
from typing import Any
import urllib.request

from transformers import AutoTokenizer

from bench_llamacpp_32b import (
    CoResidencyMonitor,
    launch_llamacpp_with_fallback,
    stop_server_cleanly,
)


def run_completion_unaborted(
    port: int, prompt_str: str, target_pid: int, n_predict: int = 10
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "prompt": prompt_str,
            "temperature": 0.0,
            "n_predict": n_predict,
            "cache_prompt": False,
            "stream": False,
        }
    ).encode("utf-8")

    mon = CoResidencyMonitor(target_pid=target_pid, interval_s=0.2)
    mon.start()
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.perf_counter() - t0
    mon.stop()
    tel = mon.summarize(wall_s)

    timings = data.get("timings", {}) or {}
    return {
        "status": "OK",
        "wall_time_s": wall_s,
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": timings.get("predicted_ms"),
        "predicted_per_second": timings.get("predicted_per_second"),
        "draft_n": timings.get("draft_n"),
        "draft_n_accepted": timings.get("draft_n_accepted"),
        "timings_full": timings,
        "decoded_text": data.get("content", ""),
        **tel,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    server_exe = base_dir / "tools" / "llama-cpp" / "llama-server.exe"
    gguf_32b = base_dir / "models" / "gguf" / "Qwen3-32B-Q4_K_M.gguf"
    gguf_06b = base_dir / "models" / "gguf" / "Qwen3-0.6B-Q4_K_M.gguf"
    model_32b_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"
    out_path = base_dir / "results" / "llamacpp_tg10_verify.json"

    tokenizer_32b = AutoTokenizer.from_pretrained(str(model_32b_dir))
    task_a_prompt = (
        "Write a thorough, multi-paragraph technical explanation of how modern "
        "operating systems implement virtual memory paging, multi-level page tables, "
        "TLB caching, page faults, and copy-on-write fork optimization."
    )
    prompt_str = tokenizer_32b.apply_chat_template(
        [{"role": "user", "content": task_a_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    common_flags = ["-lm", "mmap", "-c", "1024", "-np", "1", "-fit", "off", "-fa", "on", "--port", "8089"]
    configs = [
        {
            "id": "llamacpp_mmap_ngl0_tg10",
            "label": "llama.cpp mmap (ngl=0)",
            "ngl_candidates": [0],
            "extra_flags": common_flags,
        },
        {
            "id": "llamacpp_spec_06b_mmap_tg10",
            "label": "llama.cpp Speculative 0.6B + mmap (ngl=4, ngld=99)",
            "ngl_candidates": [4, 2, 0],
            "extra_flags": [
                *common_flags,
                "-md",
                str(gguf_06b),
                "-ngld",
                "99",
                "--spec-draft-n-max",
                "8",
            ],
        },
    ]

    results: dict[str, Any] = {}
    for cfg in configs:
        cid = str(cfg["id"])
        log_path = base_dir / "results" / f"{cid}.log"
        print(f"\n=== Running {cfg['label']} (n_predict=10, timeout=600s) ===")
        proc: subprocess.Popen[str] | None = None
        try:
            proc, actual_ngl, _ = launch_llamacpp_with_fallback(
                server_exe=server_exe,
                model_path=gguf_32b,
                base_flags=list(cfg["extra_flags"]),  # type: ignore[arg-type]
                ngl_candidates=list(cfg["ngl_candidates"]),  # type: ignore[arg-type]
                log_path=log_path,
                port=8089,
            )
            res = run_completion_unaborted(
                port=8089, prompt_str=prompt_str, target_pid=proc.pid, n_predict=10
            )
            res["actual_ngl"] = actual_ngl
            res["active_flags"] = f"-ngl {actual_ngl} " + " ".join(cfg["extra_flags"])  # type: ignore[arg-type]
            results[cid] = res
            print(
                f"[{cid}] wall={res['wall_time_s']:.2f}s | pp={res['prompt_per_second']:.4f} tok/s "
                f"(prompt_n={res['prompt_n']}, prompt_ms={res['prompt_ms']:.1f}) | "
                f"tg={res['predicted_per_second']:.4f} tok/s "
                f"(predicted_n={res['predicted_n']}, predicted_ms={res['predicted_ms']:.1f}) | "
                f"draft_n={res['draft_n']}, draft_acc={res['draft_n_accepted']} | "
                f"avail_floor={res['avail_ram_floor_mib']:.1f} MiB | pf/s={res['page_faults_per_sec']:.1f}"
            )
            print("  timings_full:", res["timings_full"])
        finally:
            stop_server_cleanly(proc)

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {out_path}")


if __name__ == "__main__":
    main()
