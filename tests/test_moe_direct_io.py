"""Path B Phase 1 Step 3.5: Direct-NVMe Random-Expert Read Micro-Benchmark."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import random
import time

import psutil
import torch

_GENERIC_READ = 0x80000000
_FILE_SHARE_READ = 0x00000001
_OPEN_EXISTING = 3
_FILE_FLAG_NO_BUFFERING = 0x20000000
_INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
_FILE_BEGIN = 0

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.CreateFileW.argtypes = [
    wintypes.LPCWSTR,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.LPVOID,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.HANDLE,
]
_kernel32.CreateFileW.restype = wintypes.HANDLE
_kernel32.SetFilePointerEx.argtypes = [
    wintypes.HANDLE,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
    wintypes.DWORD,
]
_kernel32.SetFilePointerEx.restype = wintypes.BOOL
_kernel32.ReadFile.argtypes = [
    wintypes.HANDLE,
    wintypes.LPVOID,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
    wintypes.LPVOID,
]
_kernel32.ReadFile.restype = wintypes.BOOL
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.CloseHandle.restype = wintypes.BOOL


def read_expert_unbuffered(
    handle: int, offset_bytes: int, dst_ptr: int, nbytes: int
) -> None:
    new_pos = ctypes.c_int64(0)
    ok_seek = _kernel32.SetFilePointerEx(
        handle, ctypes.c_int64(offset_bytes), ctypes.byref(new_pos), _FILE_BEGIN
    )
    if not ok_seek:
        err = ctypes.get_last_error()
        raise OSError(err, f"SetFilePointerEx failed at {offset_bytes} (winerror={err})")
    read_dw = wintypes.DWORD(0)
    ok_read = _kernel32.ReadFile(
        handle, ctypes.c_void_p(dst_ptr), nbytes, ctypes.byref(read_dw), None
    )
    if not ok_read:
        err = ctypes.get_last_error()
        raise OSError(err, f"ReadFile failed at {offset_bytes} (winerror={err})")
    if read_dw.value != nbytes:
        raise IOError(f"Short read: expected {nbytes}, got {read_dw.value}")


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    slab_dir = base_dir / "slabs" / "qwen3-30b-a3b"
    out_path = base_dir / "results" / "moe_direct_io_bench.json"

    manifest = json.loads((slab_dir / "manifest.json").read_text(encoding="utf-8"))
    num_layers = int(manifest["num_layers"])
    num_experts = int(manifest["num_experts"])
    expert_slab_bytes = int(manifest["expert_slab_bytes"])
    assert expert_slab_bytes % 4096 == 0

    # Open all 48 unbuffered handles
    handles: list[int] = []
    try:
        for l_idx in range(num_layers):
            p = str((slab_dir / f"layer_{l_idx:02d}.experts.slab").resolve())
            h = _kernel32.CreateFileW(
                p,
                _GENERIC_READ,
                _FILE_SHARE_READ,
                None,
                _OPEN_EXISTING,
                _FILE_FLAG_NO_BUFFERING,
                None,
            )
            if h == _INVALID_HANDLE_VALUE:
                err = ctypes.get_last_error()
                raise OSError(err, f"CreateFileW failed on {p} (winerror={err})")
            handles.append(int(h))

        # 4096-aligned CUDA-pinned reusable buffer holding up to 96 experts (or 1 expert reused cleanly)
        # Allocate 96 * expert_slab_bytes + 4096 so each read hits distinct slice (simulating loading a layer batch)
        max_k = 96
        raw_buf = torch.empty(
            max_k * expert_slab_bytes + 4096, dtype=torch.uint8, pin_memory=True
        )
        pad = (4096 - (raw_buf.data_ptr() % 4096)) % 4096
        aligned_buf = raw_buf[pad : pad + max_k * expert_slab_bytes]
        base_ptr = int(aligned_buf.data_ptr())
        assert base_ptr % 4096 == 0

        # Warmup read
        read_expert_unbuffered(handles[0], 0, base_ptr, expert_slab_bytes)

        proc = psutil.Process(os.getpid())
        rng = random.Random(42)
        rows: list[dict[str, object]] = []

        for k_uniq in (8, 24, 48, 96):
            # Pre-generate sorted unique experts per layer so offsets are ascending
            schedule = [sorted(rng.sample(range(num_experts), k_uniq)) for _ in range(num_layers)]
            rss_before_mib = proc.memory_info().rss / (1024 ** 2)

            t0 = time.perf_counter()
            for l_idx in range(num_layers):
                h = handles[l_idx]
                for slot_idx, e_idx in enumerate(schedule[l_idx]):
                    read_expert_unbuffered(
                        h,
                        e_idx * expert_slab_bytes,
                        base_ptr + slot_idx * expert_slab_bytes,
                        expert_slab_bytes,
                    )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            rss_after_mib = proc.memory_info().rss / (1024 ** 2)

            total_mib = (num_layers * k_uniq * expert_slab_bytes) / (1024 ** 2)
            bw_mib_s = total_mib / (wall_ms / 1000.0)
            rss_delta_mib = rss_after_mib - rss_before_mib

            row = {
                "k_uniq": k_uniq,
                "total_experts_read": num_layers * k_uniq,
                "total_mib_read": total_mib,
                "wall_ms": wall_ms,
                "effective_bw_mib_s": bw_mib_s,
                "rss_before_mib": rss_before_mib,
                "rss_after_mib": rss_after_mib,
                "rss_delta_mib": rss_delta_mib,
            }
            rows.append(row)
            print(
                f"[K_uniq={k_uniq:2d}] experts={num_layers * k_uniq:4d} | "
                f"total={total_mib:8.2f} MiB | wall={wall_ms:8.2f} ms | "
                f"bw={bw_mib_s:7.2f} MiB/s | rss_delta={rss_delta_mib:+.2f} MiB"
            )

        out_path.write_text(
            json.dumps(
                {
                    "num_layers": num_layers,
                    "num_experts": num_experts,
                    "expert_slab_bytes": expert_slab_bytes,
                    "rows": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved I/O benchmark JSON: {out_path}")
    finally:
        for h in handles:
            _kernel32.CloseHandle(h)


if __name__ == "__main__":
    main()
