"""Path A Step 2 (Part 3): Head-to-Head Throughput & Co-Residency Benchmark vs llama.cpp on Qwen3-32B."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import ctypes
from ctypes import wintypes
import gc
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time
from typing import Any
import urllib.error
import urllib.request

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adaptive_dijkstra_spec import generate_adaptive_dijkstra_spec
from lazy_streamer_v3 import LazyStreamEngineV3

# Windows PDH helper for \Memory\Page Reads/sec (hard page faults)
_PDH_FMT_DOUBLE = 0x00000200


class _PDH_FMT_COUNTERVALUE(ctypes.Structure):
    class _VALUE(ctypes.Union):
        _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double)]

    _fields_ = [("CStatus", wintypes.DWORD), ("u", _VALUE)]


class WindowsHardFaultCounter:
    def __init__(self) -> None:
        self.ok = False
        try:
            self.pdh = ctypes.WinDLL("pdh")
            self.hq = ctypes.c_void_p()
            self.hc = ctypes.c_void_p()
            if (
                self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.hq)) == 0
                and self.pdh.PdhAddEnglishCounterW(
                    self.hq, r"\Memory\Page Reads/sec", 0, ctypes.byref(self.hc)
                )
                == 0
            ):
                self.pdh.PdhCollectQueryData(self.hq)
                self.ok = True
        except Exception:
            self.ok = False

    def sample(self) -> float | None:
        if not self.ok:
            return None
        try:
            if self.pdh.PdhCollectQueryData(self.hq) != 0:
                return None
            val = _PDH_FMT_COUNTERVALUE()
            rc = self.pdh.PdhGetFormattedCounterValue(
                self.hc, _PDH_FMT_DOUBLE, None, ctypes.byref(val)
            )
            if rc == 0 and val.CStatus == 0:
                return float(val.u.doubleValue)
        except Exception:
            return None
        return None

    def close(self) -> None:
        if self.ok:
            try:
                self.pdh.PdhCloseQuery(self.hq)
            except Exception:
                pass
            self.ok = False


class CoResidencyMonitor:
    """200 ms GPU/OS/Pagefile/Fault monitor + 50 ms UI responsiveness jitter probe."""

    def __init__(self, target_pid: int, interval_s: float = 0.2) -> None:
        self.target_pid = int(target_pid)
        self.interval_s = interval_s
        self._stop_event = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self._jitter_thread: threading.Thread | None = None
        self.samples: list[dict[str, float | int | None]] = []
        self.jitter_samples_ms: list[float] = []
        self._start_time = 0.0
        self._swap_start_mib = 0.0
        self._faults_start: int | None = None
        self._hard_counter = WindowsHardFaultCounter()

    @staticmethod
    def _parse_float(val: str) -> float | None:
        s = val.strip()
        if not s or "N/A" in s or "Not Supported" in s:
            return None
        try:
            return float(s)
        except ValueError:
            return None

    def _sample_once(self) -> None:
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

        rss_mib: float | None = None
        commit_mib: float | None = None
        faults: int | None = None
        try:
            proc = psutil.Process(self.target_pid)
            mi = proc.memory_info()
            rss_mib = mi.rss / (1024 ** 2)
            commit_bytes = getattr(mi, "private", getattr(mi, "pagefile", mi.vms))
            commit_mib = commit_bytes / (1024 ** 2)
            faults = int(getattr(mi, "num_page_faults", 0))
            if self._faults_start is None:
                self._faults_start = faults
        except Exception:
            pass

        avail_mib = psutil.virtual_memory().available / (1024 ** 2)
        swap_mib = psutil.swap_memory().used / (1024 ** 2)
        hard_reads_s = self._hard_counter.sample()

        self.samples.append(
            {
                "vram_used_mib": vram_used,
                "gpu_util_pct": gpu_util,
                "power_w": power_w,
                "temp_c": temp_c,
                "rss_mib": rss_mib,
                "commit_mib": commit_mib,
                "num_page_faults": faults,
                "avail_ram_mib": avail_mib,
                "swap_used_mib": swap_mib,
                "hard_page_reads_s": hard_reads_s,
            }
        )

    def _run_poll(self) -> None:
        while not self._stop_event.is_set():
            self._sample_once()
            self._stop_event.wait(self.interval_s)

    def _run_jitter(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            time.sleep(0.05)
            jitter = max(0.0, (time.perf_counter() - t0 - 0.05) * 1000.0)
            self.jitter_samples_ms.append(jitter)

    def start(self) -> None:
        self.samples.clear()
        self.jitter_samples_ms.clear()
        self._stop_event.clear()
        self._start_time = time.perf_counter()
        self._swap_start_mib = psutil.swap_memory().used / (1024 ** 2)
        try:
            mi = psutil.Process(self.target_pid).memory_info()
            self._faults_start = int(getattr(mi, "num_page_faults", 0))
        except Exception:
            self._faults_start = None
        self._sample_once()
        self._poll_thread = threading.Thread(target=self._run_poll, daemon=True)
        self._jitter_thread = threading.Thread(target=self._run_jitter, daemon=True)
        self._poll_thread.start()
        self._jitter_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=5)
        if self._jitter_thread is not None:
            self._jitter_thread.join(timeout=5)
        self._sample_once()
        self._hard_counter.close()

    def summarize(self, elapsed_s: float) -> dict[str, float | int | None]:
        def stats(key: str) -> tuple[float | None, float | None, float | None]:
            vals = [float(s[key]) for s in self.samples if s[key] is not None]  # type: ignore[arg-type]
            if not vals:
                return None, None, None
            return min(vals), max(vals), statistics.mean(vals)

        _, vram_peak, vram_avg = stats("vram_used_mib")
        _, _, util_avg = stats("gpu_util_pct")
        _, _, power_avg = stats("power_w")
        _, temp_peak, _ = stats("temp_c")
        _, rss_peak, _ = stats("rss_mib")
        _, commit_peak, _ = stats("commit_mib")
        avail_floor, _, avail_avg = stats("avail_ram_mib")
        _, swap_peak, _ = stats("swap_used_mib")
        _, hard_peak, hard_avg = stats("hard_page_reads_s")

        swap_vals = [float(s["swap_used_mib"]) for s in self.samples if s["swap_used_mib"] is not None]  # type: ignore[arg-type]
        swap_end_delta = (swap_vals[-1] - self._swap_start_mib) if swap_vals else None
        swap_peak_delta = (swap_peak - self._swap_start_mib) if swap_peak is not None else None

        fault_vals = [int(s["num_page_faults"]) for s in self.samples if s["num_page_faults"] is not None]  # type: ignore[arg-type]
        faults_delta = (
            max(0, fault_vals[-1] - self._faults_start)
            if (fault_vals and self._faults_start is not None)
            else None
        )
        faults_per_sec = (
            faults_delta / elapsed_s if (faults_delta is not None and elapsed_s > 0) else None
        )

        jit_sorted = sorted(self.jitter_samples_ms)
        if jit_sorted:
            p95_idx = min(len(jit_sorted) - 1, int(0.95 * len(jit_sorted)))
            jitter_p95 = jit_sorted[p95_idx]
            jitter_max = jit_sorted[-1]
            jitter_mean = statistics.mean(jit_sorted)
        else:
            jitter_p95 = jitter_max = jitter_mean = None

        return {
            "num_samples": len(self.samples),
            "vram_peak_mib": vram_peak,
            "vram_avg_mib": vram_avg,
            "vram_peak_pct_4096": (vram_peak / 4096.0 * 100.0) if vram_peak is not None else None,
            "gpu_util_avg_pct": util_avg,
            "power_avg_w": power_avg,
            "temp_peak_c": temp_peak,
            "ram_rss_peak_mib": rss_peak,
            "ram_rss_peak_pct_16107": (rss_peak / 16107.0 * 100.0) if rss_peak is not None else None,
            "commit_peak_mib": commit_peak,
            "avail_ram_floor_mib": avail_floor,
            "avail_ram_avg_mib": avail_avg,
            "swap_used_end_delta_mib": swap_end_delta,
            "swap_used_peak_delta_mib": swap_peak_delta,
            "page_faults_delta": faults_delta,
            "page_faults_per_sec": faults_per_sec,
            "hard_page_reads_avg_per_sec": hard_avg,
            "hard_page_reads_peak_per_sec": hard_peak,
            "jitter_samples": len(jit_sorted),
            "jitter_mean_ms": jitter_mean,
            "jitter_p95_ms": jitter_p95,
            "jitter_max_ms": jitter_max,
        }


def get_slot_progress(port: int = 8089) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=1.5) as resp:
            slots = json.loads(resp.read().decode("utf-8"))
        if isinstance(slots, list) and slots:
            s0 = slots[0]
            nt = s0.get("next_token") or []
            n_decoded = int(nt[0].get("n_decoded", 0)) if nt else 0
            return {
                "n_decoded": n_decoded,
                "n_prompt_tokens": int(s0.get("n_prompt_tokens", 0)),
                "n_prompt_tokens_processed": int(s0.get("n_prompt_tokens_processed", 0)),
                "speculative": bool(s0.get("speculative", False)),
            }
    except Exception:
        return None
    return None


def wait_for_server_ready(
    proc: subprocess.Popen[str], port: int = 8089, timeout_s: float = 180.0
) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def stop_server_cleanly(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    # Double-check no orphaned llama-server.exe remains
    for p in psutil.process_iter(["name", "pid"]):
        try:
            if p.info["name"] and p.info["name"].lower() == "llama-server.exe":
                p.kill()
        except Exception:
            pass


def run_completion_with_guard(
    port: int,
    prompt_str: str,
    target_pid: int,
    n_predict: int = 256,
    max_wait_s: float = 300.0,
    slow_threshold_s_per_tok: float = 12.0,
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

    result_box: dict[str, Any] = {}
    err_box: dict[str, Exception] = {}

    def _worker() -> None:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                result_box["data"] = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            err_box["exc"] = exc

    mon = CoResidencyMonitor(target_pid=target_pid, interval_s=0.2)
    mon.start()
    t0 = time.perf_counter()
    th = threading.Thread(target=_worker, daemon=True)
    th.start()

    abort_reason: str | None = None
    last_pred_seen = 0
    speculative_seen = False
    last_prompt_proc = 0
    last_prompt_tot = 0
    while th.is_alive():
        th.join(timeout=2.0)
        if not th.is_alive():
            break
        elapsed = time.perf_counter() - t0
        sp = get_slot_progress(port)
        if sp is not None:
            last_pred_seen = max(last_pred_seen, int(sp["n_decoded"]))
            speculative_seen = speculative_seen or bool(sp["speculative"])
            last_prompt_proc = max(last_prompt_proc, int(sp["n_prompt_tokens_processed"]))
            last_prompt_tot = max(last_prompt_tot, int(sp["n_prompt_tokens"]))

        if elapsed >= max_wait_s:
            abort_reason = f"timeout_{int(max_wait_s)}s"
            break
        if elapsed >= 60.0 and last_pred_seen >= 2:
            s_per_tok = elapsed / last_pred_seen
            if s_per_tok > slow_threshold_s_per_tok:
                abort_reason = f"slow_gt_{slow_threshold_s_per_tok}s_per_tok ({s_per_tok:.2f} s/tok)"
                break

    wall_s = time.perf_counter() - t0
    mon.stop()
    tel = mon.summarize(wall_s)

    if abort_reason is not None:
        sp = get_slot_progress(port)
        if sp is not None:
            last_pred_seen = max(last_pred_seen, int(sp["n_decoded"]))
            speculative_seen = speculative_seen or bool(sp["speculative"])
        tok_s = (last_pred_seen / wall_s) if wall_s > 0 else 0.0
        return {
            "status": abort_reason,
            "tokens_generated": last_pred_seen,
            "prompt_tokens_processed": last_prompt_proc,
            "prompt_tokens_total": last_prompt_tot,
            "speculative_slot_active": speculative_seen,
            "wall_time_s": wall_s,
            "throughput_tok_s": tok_s,
            "timings": None,
            "decoded_preview": None,
            **tel,
        }

    if "exc" in err_box:
        return {
            "status": f"error: {err_box['exc']}",
            "tokens_generated": last_pred_seen,
            "wall_time_s": wall_s,
            "throughput_tok_s": 0.0,
            "timings": None,
            "decoded_preview": None,
            **tel,
        }

    data = result_box["data"]
    timings = data.get("timings", {}) or {}
    pred_n = int(timings.get("predicted_n") or data.get("tokens_predicted") or n_predict)
    pred_ms = float(timings.get("predicted_ms") or (wall_s * 1000.0))
    pred_per_sec = float(
        timings.get("predicted_per_second") or (pred_n / (pred_ms / 1000.0) if pred_ms > 0 else 0.0)
    )
    end_to_end_tok_s = pred_n / wall_s if wall_s > 0 else 0.0
    content = str(data.get("content", ""))

    return {
        "status": "OK",
        "tokens_generated": pred_n,
        "speculative_slot_active": speculative_seen,
        "wall_time_s": wall_s,
        "throughput_tok_s": end_to_end_tok_s,
        "llama_predicted_tok_s": pred_per_sec,
        "prompt_eval_ms": timings.get("prompt_ms"),
        "predicted_ms": pred_ms,
        "timings": timings,
        "decoded_preview": content[:400],
        **tel,
    }


def launch_llamacpp_with_fallback(
    server_exe: Path,
    model_path: Path,
    base_flags: list[str],
    ngl_candidates: list[int],
    log_path: Path,
    port: int = 8089,
) -> tuple[subprocess.Popen[str], int, str]:
    """Start llama-server trying ngl_candidates in order if VRAM OOM occurs."""
    last_err = ""
    for ngl in ngl_candidates:
        cmd = [str(server_exe), "-m", str(model_path), "-ngl", str(ngl), *base_flags]
        with log_path.open("w", encoding="utf-8", errors="ignore") as lf:
            proc = subprocess.Popen(
                cmd,
                stdout=lf,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=str(server_exe.parent),
            )
        if wait_for_server_ready(proc, port=port, timeout_s=180.0):
            log_text = log_path.read_text(encoding="utf-8", errors="ignore")
            return proc, ngl, log_text
        stop_server_cleanly(proc)
        log_text = log_path.read_text(encoding="utf-8", errors="ignore")
        last_err = log_text[-1500:]
        print(f"  [llama-server -ngl {ngl} failed to start, trying fallback] tail:\n{last_err[-400:]}")
    raise RuntimeError(f"All ngl candidates {ngl_candidates} failed! Last log:\n{last_err}")


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    server_exe = base_dir / "tools" / "llama-cpp" / "llama-server.exe"
    gguf_32b = base_dir / "models" / "gguf" / "Qwen3-32B-Q4_K_M.gguf"
    gguf_06b = base_dir / "models" / "gguf" / "Qwen3-0.6B-Q4_K_M.gguf"
    model_32b_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"
    slab_32b_dir = base_dir / "slabs" / "qwen3-32b"
    draft_bnb_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    out_path = base_dir / "results" / "head_to_head_llamacpp_32b.json"

    assert server_exe.exists(), f"Missing {server_exe}"
    assert gguf_32b.exists(), f"Missing {gguf_32b}"
    assert gguf_06b.exists(), f"Missing {gguf_06b}"

    tokenizer_32b = AutoTokenizer.from_pretrained(str(model_32b_dir))
    tasks = [
        {
            "id": "task_a_prose",
            "label": "Task A: Sustained Technical Prose (256 tokens)",
            "prompt": (
                "Write a thorough, multi-paragraph technical explanation of how modern "
                "operating systems implement virtual memory paging, multi-level page tables, "
                "TLB caching, page faults, and copy-on-write fork optimization."
            ),
        },
        {
            "id": "task_b_code",
            "label": "Task B: Sustained Code-Only Refactoring (256 tokens)",
            "prompt": (
                "Refactor the Python module below to add full type annotations, input "
                "validation, explicit error messages, and clean docstrings while preserving "
                "all function names, parameter names, and dictionary keys. Output ONLY the "
                "refactored Python code inside a single ```python code block with no preamble:\n\n"
                "```python\n"
                "def normalize_readings(sensor_readings, scale_factor=1.0, offset=0.0):\n"
                "    results = []\n"
                "    for reading in sensor_readings:\n"
                "        adjusted = (reading * scale_factor) + offset\n"
                "        results.append(adjusted)\n"
                "    return results\n\n"
                "def summarize_readings(sensor_readings, scale_factor=1.0, offset=0.0):\n"
                "    normalized = normalize_readings(sensor_readings, scale_factor, offset)\n"
                "    total = sum(normalized)\n"
                "    count = len(normalized)\n"
                "    return {\n"
                "        'count': count,\n"
                "        'mean': total / count,\n"
                "        'min': min(normalized),\n"
                "        'max': max(normalized),\n"
                "    }\n"
                "```"
            ),
        },
    ]

    for t in tasks:
        t["prompt_str"] = tokenizer_32b.apply_chat_template(
            [{"role": "user", "content": t["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        t["prompt_ids"] = tokenizer_32b.apply_chat_template(
            [{"role": "user", "content": t["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )["input_ids"][0].tolist()

    common_flags = ["-lm", "mmap", "-c", "1024", "-np", "1", "-fit", "off", "-fa", "on", "--metrics", "--port", "8089"]
    llama_configs = [
        {
            "id": "llamacpp_mmap_ngl0",
            "label": "llama.cpp mmap (ngl=0)",
            "ngl_candidates": [0],
            "extra_flags": common_flags,
        },
        {
            "id": "llamacpp_hybrid_ngl6",
            "label": "llama.cpp Hybrid GPU+mmap (ngl=6)",
            "ngl_candidates": [6, 4],
            "extra_flags": common_flags,
        },
        {
            "id": "llamacpp_spec_06b_mmap",
            "label": "llama.cpp Speculative 0.6B + mmap",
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

    llamacpp_results: dict[str, Any] = {}
    for cfg in llama_configs:
        cid = str(cfg["id"])
        log_path = base_dir / "results" / f"{cid}.log"
        print(f"\n=== Starting {cfg['label']} ===")
        proc: subprocess.Popen[str] | None = None
        try:
            proc, actual_ngl, startup_log = launch_llamacpp_with_fallback(
                server_exe=server_exe,
                model_path=gguf_32b,
                base_flags=list(cfg["extra_flags"]),  # type: ignore[arg-type]
                ngl_candidates=list(cfg["ngl_candidates"]),  # type: ignore[arg-type]
                log_path=log_path,
                port=8089,
            )
            active_cmd = f"-ngl {actual_ngl} " + " ".join(cfg["extra_flags"])  # type: ignore[arg-type]
            print(f"Ready on :8089 | active_flags={active_cmd}")

            task_runs: dict[str, Any] = {}
            for t in tasks:
                tid = str(t["id"])
                print(f"  Running {t['label']} ...")
                res = run_completion_with_guard(
                    port=8089,
                    prompt_str=str(t["prompt_str"]),
                    target_pid=proc.pid,
                    n_predict=256,
                    max_wait_s=300.0,
                    slow_threshold_s_per_tok=12.0,
                )
                task_runs[tid] = res
                print(
                    f"  [{cid} | {tid}] status={res['status']} | tok={res['tokens_generated']}/256 | "
                    f"wall={res['wall_time_s']:.2f}s | tok/s={res['throughput_tok_s']:.4f} | "
                    f"vram={res['vram_peak_mib']} MiB | rss={res['ram_rss_peak_mib']:.1f} MiB | "
                    f"avail_floor={res['avail_ram_floor_mib']:.1f} MiB | commit={res['commit_peak_mib']:.1f} MiB | "
                    f"pf/s={res['page_faults_per_sec']:.1f} | jit_p95={res['jitter_p95_ms']:.2f} ms | "
                    f"jit_max={res['jitter_max_ms']:.2f} ms"
                )
                if res["status"] != "OK":
                    # Restart cleanly if aborted mid-request before next task
                    stop_server_cleanly(proc)
                    proc = None
                    if t is not tasks[-1]:
                        proc, actual_ngl, _ = launch_llamacpp_with_fallback(
                            server_exe=server_exe,
                            model_path=gguf_32b,
                            base_flags=list(cfg["extra_flags"]),  # type: ignore[arg-type]
                            ngl_candidates=[actual_ngl],
                            log_path=log_path,
                            port=8089,
                        )
        finally:
            stop_server_cleanly(proc)

        full_log = log_path.read_text(encoding="utf-8", errors="ignore")
        spec_lines = [
            ln.strip()
            for ln in full_log.splitlines()
            if any(k in ln.lower() for k in ("spec", "draft", "offloaded"))
        ][-12:]
        llamacpp_results[cid] = {
            "label": cfg["label"],
            "actual_ngl": actual_ngl,
            "active_flags": active_cmd,
            "server_log_highlights": spec_lines,
            "tasks": task_runs,
        }

    # Now run OUR Direct-NVMe Adaptive Dijkstra + PLD (K* = 192) with the exact same CoResidencyMonitor!
    print("\n=== Starting Ours: Direct-NVMe Adaptive Dijkstra + PLD (K*=192) ===")
    target_engine = LazyStreamEngineV3(
        model_dir=model_32b_dir,
        slab_dir=slab_32b_dir,
        lm_head_chunks=10,
        device="cuda:0",
        ram_cache_layers=0,
    )
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_bnb_dir), device_map={"": 0}
    )
    draft_model.eval()

    warm_ids = tokenizer_32b.apply_chat_template(
        [{"role": "user", "content": "Warmup"}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )["input_ids"][0].tolist()
    _ = generate_adaptive_dijkstra_spec(
        draft_model=draft_model,
        target_engine=target_engine,
        prompt_ids=warm_ids,
        k_star=192,
        max_new_tokens=4,
        expand_batch=20,
        use_pld=True,
    )
    torch.cuda.synchronize(0)
    gc.collect()
    torch.cuda.empty_cache()

    ours_k192_tasks: dict[str, Any] = {}
    for t in tasks:
        tid = str(t["id"])
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

        mon = CoResidencyMonitor(target_pid=os.getpid(), interval_s=0.2)
        mon.start()
        t0 = time.perf_counter()
        res_o = generate_adaptive_dijkstra_spec(
            draft_model=draft_model,
            target_engine=target_engine,
            prompt_ids=list(t["prompt_ids"]),  # type: ignore[arg-type]
            k_star=192,
            max_new_tokens=256,
            expand_batch=20,
            branch_top_k=8,
            max_depth=28,
            use_pld=True,
            device="cuda:0",
        )
        torch.cuda.synchronize(0)
        wall_s = time.perf_counter() - t0
        mon.stop()
        tel = mon.summarize(wall_s)

        tok_s = 256.0 / wall_s
        decoded = tokenizer_32b.decode(res_o["generated_token_ids"], skip_special_tokens=True)
        ours_k192_tasks[tid] = {
            "status": "OK",
            "tokens_generated": 256,
            "wall_time_s": wall_s,
            "throughput_tok_s": tok_s,
            "decoded_preview": decoded[:400],
            **tel,
            **res_o,
        }
        print(
            f"  [ours_k192 | {tid}] wall={wall_s:.2f}s | tok/s={tok_s:.4f} | "
            f"sweeps={res_o['total_ssd_sweeps']} | avg_acc={res_o['avg_accepted_per_sweep_with_bonus']:.2f} | "
            f"vram={tel['vram_peak_mib']} MiB ({tel['vram_peak_pct_4096']:.2f}%) | "
            f"rss={tel['ram_rss_peak_mib']:.1f} MiB | avail_floor={tel['avail_ram_floor_mib']:.1f} MiB | "
            f"commit={tel['commit_peak_mib']:.1f} MiB | pf/s={tel['page_faults_per_sec']:.1f} | "
            f"jit_p95={tel['jitter_p95_ms']:.2f} ms | jit_max={tel['jitter_max_ms']:.2f} ms"
        )

    target_engine.close()

    payload = {
        "llamacpp": llamacpp_results,
        "ours_k192": ours_k192_tasks,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {out_path}")


if __name__ == "__main__":
    main()
