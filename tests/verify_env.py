"""Verify isolated .venv PyTorch CUDA 12.8 and bitsandbytes 4-bit environment."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import torch
import bitsandbytes as bnb
import transformers
import safetensors
import accelerate
import huggingface_hub


def query_nvidia_smi(pid: int) -> dict[str, str]:
    info: dict[str, str] = {}
    try:
        gpu_q = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if gpu_q.returncode == 0 and gpu_q.stdout.strip():
            parts = [p.strip() for p in gpu_q.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 3:
                info["gpu_total_mib"] = parts[0]
                info["gpu_used_mib"] = parts[1]
                info["gpu_free_mib"] = parts[2]
    except Exception as exc:
        info["gpu_error"] = str(exc)

    try:
        app_q = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if app_q.returncode == 0:
            for line in app_q.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3 and parts[0] == str(pid):
                    info["proc_used_mib"] = parts[2]
                    break
            if "proc_used_mib" not in info:
                info["proc_used_mib"] = "Not reported by nvidia-smi (compute app list empty or N/A)"
    except Exception as exc:
        info["proc_error"] = str(exc)

    return info


def main() -> None:
    exe_path = Path(sys.executable).resolve()
    in_venv = ".venv" in exe_path.parts
    pid = os.getpid()
    proc = psutil.Process(pid)

    torch_ver = torch.__version__
    torch_cuda_ver = torch.version.cuda
    cuda_avail = torch.cuda.is_available()
    if not cuda_avail:
        raise RuntimeError("torch.cuda.is_available() returned False")

    gpu_name = torch.cuda.get_device_name(0)

    # Tiny 1-element CUDA tensor baseline
    tiny = torch.ones(1, device="cuda")
    torch.cuda.synchronize()

    alloc_bytes = int(torch.cuda.memory_allocated(0))
    alloc_mib = alloc_bytes / (1024 ** 2)
    reserved_mib = torch.cuda.memory_reserved(0) / (1024 ** 2)
    smi_baseline = query_nvidia_smi(pid)
    ram_baseline_mib = proc.memory_info().rss / (1024 ** 2)

    # Live 4-bit CUDA forward pass test (1024 -> 1024, fp16 input)
    layer = bnb.nn.Linear4bit(
        1024,
        1024,
        bias=False,
        compute_dtype=torch.float16,
        quant_type="nf4",
    ).to("cuda")
    x = torch.randn(1, 1024, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        y_first = layer(x)
    torch.cuda.synchronize()
    first_pass_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    with torch.no_grad():
        y_second = layer(x)
    torch.cuda.synchronize()
    warm_pass_ms = (time.perf_counter() - t1) * 1000.0

    is_finite = bool(torch.isfinite(y_first).all().item() and torch.isfinite(y_second).all().item())
    if not is_finite:
        raise RuntimeError("Linear4bit forward pass produced non-finite values")

    ram_after_mib = proc.memory_info().rss / (1024 ** 2)
    vram_after_alloc_mib = torch.cuda.memory_allocated(0) / (1024 ** 2)
    _ = tiny  # keep tensor alive through baseline check

    lines = [
        "# Environment Verification Report (`lazy-stream-lab/.venv`)",
        "",
        "## 1. Python & PyTorch CUDA Status",
        f"- **Python Executable:** `{exe_path}`",
        f"- **Inside `.venv`:** `{in_venv}`",
        f"- **PyTorch Version:** `{torch_ver}`",
        f"- **PyTorch CUDA Version:** `{torch_cuda_ver}`",
        f"- **CUDA Available (`torch.cuda.is_available()`):** `{cuda_avail}`",
        f"- **Active GPU:** `{gpu_name}`",
        "",
        "## 2. Baseline Memory Footprint (1-Element CUDA Tensor)",
        f"- **PyTorch Allocated VRAM (`torch.cuda.memory_allocated`):** {alloc_mib:.6f} MiB ({alloc_bytes} bytes)",
        f"- **PyTorch Reserved VRAM (`torch.cuda.memory_reserved`):** {reserved_mib:.2f} MiB",
        f"- **`nvidia-smi` Process VRAM (PID {pid}):** {smi_baseline.get('proc_used_mib', 'Unavailable')} MiB"
        if str(smi_baseline.get("proc_used_mib", "")).replace(".", "", 1).isdigit()
        else f"- **`nvidia-smi` Process VRAM (PID {pid}):** {smi_baseline.get('proc_used_mib', smi_baseline.get('proc_error', 'Unavailable'))}",
        f"- **`nvidia-smi` Total GPU Used / Free:** {smi_baseline.get('gpu_used_mib', '?')} MiB used / {smi_baseline.get('gpu_free_mib', '?')} MiB free (of {smi_baseline.get('gpu_total_mib', '?')} MiB total)",
        f"- **Process RAM Usage (`psutil` RSS at baseline):** {ram_baseline_mib:.2f} MiB",
        "",
        "## 3. Live 4-Bit CUDA Kernel Test (`bitsandbytes.nn.Linear4bit`)",
        "- **Layer Config:** `Linear4bit(1024, 1024, bias=False, compute_dtype=torch.float16, quant_type='nf4')` on `cuda`",
        f"- **Input / Output Shape & Dtype:** `{tuple(x.shape)}` (`{x.dtype}`) -> `{tuple(y_second.shape)}` (`{y_second.dtype}`)",
        f"- **Output Finite Check (`torch.isfinite`):** `PASS` (`{is_finite}`)",
        f"- **Execution Time (first pass / warm pass):** {first_pass_ms:.3f} ms / {warm_pass_ms:.3f} ms",
        f"- **PyTorch Allocated VRAM After 4-Bit Layer:** {vram_after_alloc_mib:.2f} MiB",
        f"- **Process RAM Usage (`psutil` RSS after kernel test):** {ram_after_mib:.2f} MiB",
        "",
        "## 4. Installed Package Versions",
        "| Package | Version |",
        "| :--- | :--- |",
        f"| `torch` | `{torch.__version__}` |",
        f"| `transformers` | `{transformers.__version__}` |",
        f"| `safetensors` | `{safetensors.__version__}` |",
        f"| `accelerate` | `{accelerate.__version__}` |",
        f"| `bitsandbytes` | `{bnb.__version__}` |",
        f"| `huggingface_hub` | `{huggingface_hub.__version__}` |",
        f"| `psutil` | `{psutil.__version__}` |",
    ]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
