"""Mission 16 Step 1: Apples-to-Apples llama.cpp Grounded Edit tg10 + -lm dio Verification."""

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
    wait_for_server_ready,
)
from bench_llamacpp_tg10 import run_completion_unaborted


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    server_exe = base_dir / "tools" / "llama-cpp" / "llama-server.exe"
    gguf_32b = base_dir / "models" / "gguf" / "Qwen3-32B-Q4_K_M.gguf"
    gguf_06b = base_dir / "models" / "gguf" / "Qwen3-0.6B-Q4_K_M.gguf"
    model_32b_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"
    out_path = base_dir / "results" / "llamacpp_edit_and_dio.json"

    tokenizer_32b = AutoTokenizer.from_pretrained(str(model_32b_dir))

    edit_prompts = [
        {
            "id": "d3_p7_json_edit",
            "prompt": (
                "Update ONLY port to 9090 and max_connections to 512 in this JSON config, keeping every other field identical. Output ONLY the JSON:\n\n"
                '{"service": "edge-router", "host": "0.0.0.0", "port": 8080, "tls_enabled": true, "max_connections": 128, "idle_timeout_sec": 45, "log_level": "info"}'
            ),
        },
        {
            "id": "d3_p9_prose_edit",
            "prompt": (
                "Rewrite the paragraph below replacing ONLY 'PostgreSQL 15' with 'PostgreSQL 17' and '250 ms' with '85 ms', keeping every other word and punctuation mark identical:\n\n"
                "In our Q3 latency audit, migrating the analytics cluster to PostgreSQL 15 reduced p99 query latency from 250 ms under peak ingestion load while keeping storage IOPS within budget across all three availability zones."
            ),
        },
    ]
    for p in edit_prompts:
        p["prompt_str"] = tokenizer_32b.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    prompt1_str = tokenizer_32b.apply_chat_template(
        [
            {
                "role": "user",
                "content": "Explain how multi-level page tables and TLBs work together in modern CPUs, and why huge pages reduce TLB misses.",
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    # 1. Grounded Edit tg10 on llama.cpp Speculative 0.6B + mmap (ngl=4, ngld=99)
    print("=== Part 1: llama.cpp Speculative 0.6B + mmap Grounded Edit tg10 ===")
    spec_flags = [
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
        "--port",
        "8089",
        "-md",
        str(gguf_06b),
        "-ngld",
        "99",
        "--spec-draft-n-max",
        "8",
    ]
    spec_log_path = base_dir / "results" / "llamacpp_edit_spec_tg10.log"
    edit_results: dict[str, Any] = {}
    proc: subprocess.Popen[str] | None = None
    try:
        proc, actual_ngl, _ = launch_llamacpp_with_fallback(
            server_exe=server_exe,
            model_path=gguf_32b,
            base_flags=spec_flags,
            ngl_candidates=[4, 2, 0],
            log_path=spec_log_path,
            port=8089,
        )
        active_flags = f"-ngl {actual_ngl} " + " ".join(spec_flags)
        print(f"Ready on :8089 | active_flags={active_flags}")
        for p in edit_prompts:
            pid = p["id"]
            print(f"  Running {pid} (n_predict=10, timeout=600s) ...")
            res = run_completion_unaborted(
                port=8089,
                prompt_str=p["prompt_str"],
                target_pid=proc.pid,
                n_predict=10,
            )
            res["actual_ngl"] = actual_ngl
            res["active_flags"] = active_flags
            edit_results[pid] = res
            print(
                f"  [{pid}] wall={res['wall_time_s']:.2f}s | "
                f"pp={float(res['prompt_per_second'] or 0):.4f} tok/s (n={res['prompt_n']}) | "
                f"tg={float(res['predicted_per_second'] or 0):.4f} tok/s (n={res['predicted_n']}) | "
                f"vram={res['vram_peak_mib']} MiB | avail_floor={res['avail_ram_floor_mib']:.1f} MiB | "
                f"pf/s={res['page_faults_per_sec']:.1f}"
            )
    finally:
        stop_server_cleanly(proc)

    # 2. Quick -lm dio Empirical Verification (60s startup guard)
    print("\n=== Part 2: llama.cpp -lm dio Startup Check (60s guard) ===")
    dio_log_path = base_dir / "results" / "llamacpp_dio_probe.log"
    dio_cmd = [
        str(server_exe),
        "-m",
        str(gguf_32b),
        "-ngl",
        "4",
        "-lm",
        "dio",
        "-c",
        "1024",
        "-np",
        "1",
        "-fit",
        "off",
        "-fa",
        "on",
        "--port",
        "8089",
    ]
    dio_result: dict[str, Any] = {"command": " ".join(dio_cmd)}
    proc_dio: subprocess.Popen[str] | None = None
    try:
        with dio_log_path.open("w", encoding="utf-8", errors="ignore") as lf:
            proc_dio = subprocess.Popen(
                dio_cmd,
                stdout=lf,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=str(server_exe.parent),
            )
        mon_dio = CoResidencyMonitor(target_pid=proc_dio.pid, interval_s=0.2)
        mon_dio.start()
        t_d0 = time.perf_counter()
        ready = wait_for_server_ready(proc_dio, port=8089, timeout_s=60.0)
        startup_wall = time.perf_counter() - t_d0
        mon_dio.stop()
        dio_tel = mon_dio.summarize(startup_wall)
        rc = proc_dio.poll()

        if ready:
            print(f"  -lm dio loaded within {startup_wall:.2f}s! Running n_predict=4 check...")
            run_dio = run_completion_unaborted(
                port=8089, prompt_str=prompt1_str, target_pid=proc_dio.pid, n_predict=4
            )
            dio_result.update(
                {
                    "status": "LOADED_AND_RAN",
                    "startup_wall_s": startup_wall,
                    "startup_telemetry": dio_tel,
                    "tg4_run": run_dio,
                }
            )
            print(
                f"  [-lm dio tg4] pp={float(run_dio['prompt_per_second'] or 0):.4f} | "
                f"tg={float(run_dio['predicted_per_second'] or 0):.4f} | "
                f"avail_floor={run_dio['avail_ram_floor_mib']:.1f} MiB | "
                f"commit={run_dio['commit_peak_mib']:.1f} MiB | pf/s={run_dio['page_faults_per_sec']:.1f}"
            )
        else:
            status_str = f"EXITED_RC_{rc}" if rc is not None else "STARTUP_TIMEOUT_60S"
            dio_result.update(
                {
                    "status": status_str,
                    "returncode": rc,
                    "startup_wall_s": startup_wall,
                    "startup_telemetry": dio_tel,
                }
            )
            print(
                f"  -lm dio did NOT become ready ({status_str}, {startup_wall:.2f}s) | "
                f"rss_peak={dio_tel['ram_rss_peak_mib']:.1f} MiB | "
                f"commit_peak={dio_tel['commit_peak_mib']:.1f} MiB | "
                f"avail_floor={dio_tel['avail_ram_floor_mib']:.1f} MiB | "
                f"swap_delta={dio_tel['swap_used_peak_delta_mib']:.1f} MiB"
            )
    finally:
        stop_server_cleanly(proc_dio)

    dio_log_tail = dio_log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:]
    dio_result["log_tail"] = dio_log_tail
    print("  -lm dio log tail:")
    for ln in dio_log_tail[-10:]:
        print("   ", ln)

    payload = {
        "grounded_edit_tg10": edit_results,
        "dio_probe": dio_result,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {out_path}")


if __name__ == "__main__":
    main()
