"""llama.cpp Pure-Decode (tg10) Baseline on Qwen3-30B-A3B-Q4_K_M.gguf."""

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
from typing import Any

from transformers import AutoTokenizer

from bench_llamacpp_32b import launch_llamacpp_with_fallback, stop_server_cleanly
from bench_llamacpp_tg10 import run_completion_unaborted


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    server_exe = base_dir / "tools" / "llama-cpp" / "llama-server.exe"
    gguf_moe = base_dir / "models" / "gguf" / "Qwen3-30B-A3B-Q4_K_M.gguf"
    model_dir = base_dir / "models" / "qwen3-30b-a3b-bnb-4bit"
    out_path = base_dir / "results" / "llamacpp_moe_tg10.json"
    log_path = base_dir / "results" / "llamacpp_moe_tg10.log"

    if not gguf_moe.exists():
        raise FileNotFoundError(
            f"Required local GGUF not found: {gguf_moe} "
            "(Do NOT download new models; place Qwen3-30B-A3B-Q4_K_M.gguf in models\\gguf\\ to run.)"
        )

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    task_a_prompt = (
        "Write a thorough, multi-paragraph technical explanation of how modern "
        "operating systems implement virtual memory paging, multi-level page tables, "
        "TLB caching, page faults, and copy-on-write fork optimization."
    )
    prompt_str = tok.apply_chat_template(
        [{"role": "user", "content": task_a_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    flags = [
        "-lm",
        "mmap",
        "-c",
        "1024",
        "-np",
        "1",
        "-fit",
        "off",
        "-fa",
        "on",
        "--metrics",
        "--port",
        "8089",
    ]
    proc: subprocess.Popen[str] | None = None
    try:
        proc, actual_ngl, _ = launch_llamacpp_with_fallback(
            server_exe=server_exe,
            model_path=gguf_moe,
            base_flags=flags,
            ngl_candidates=[4],
            log_path=log_path,
            port=8089,
        )
        res: dict[str, Any] = run_completion_unaborted(
            port=8089, prompt_str=prompt_str, target_pid=proc.pid, n_predict=10
        )
        res["actual_ngl"] = actual_ngl
        res["active_flags"] = f"-ngl {actual_ngl} " + " ".join(flags)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"[llamacpp_moe_tg10] pp={res['prompt_per_second']:.4f} tok/s | "
            f"tg={res['predicted_per_second']:.4f} tok/s | "
            f"vram={res['vram_peak_mib']} MiB ({res['vram_peak_pct_4096']:.2f}%) | "
            f"rss={res['ram_rss_peak_mib']:.1f} MiB | avail={res['avail_ram_floor_mib']:.1f} MiB | "
            f"pf/s={res['page_faults_per_sec']:.1f} (hard={res['hard_page_reads_avg_per_sec']:.1f}/s)"
        )
    finally:
        stop_server_cleanly(proc)


if __name__ == "__main__":
    main()
