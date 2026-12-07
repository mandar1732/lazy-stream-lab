"""Step 2 sanity test: Unbuffered Windows FILE_FLAG_NO_BUFFERING direct-to-pinned-RAM DMA."""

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
import time

import psutil
from safetensors import safe_open
import torch

GENERIC_READ = 0x80000000
FILE_SHARE_READ = 0x00000001
OPEN_EXISTING = 3
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
MEM_COMMIT = 0x1000
MEM_RESERVE = 0x2000
MEM_RELEASE = 0x8000
PAGE_READWRITE = 0x04
INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.CreateFileW.argtypes = [
    wintypes.LPCWSTR,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.LPVOID,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.HANDLE,
]
kernel32.CreateFileW.restype = wintypes.HANDLE
kernel32.ReadFile.argtypes = [
    wintypes.HANDLE,
    wintypes.LPVOID,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
    wintypes.LPVOID,
]
kernel32.ReadFile.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL
kernel32.VirtualAlloc.argtypes = [
    wintypes.LPVOID,
    ctypes.c_size_t,
    wintypes.DWORD,
    wintypes.DWORD,
]
kernel32.VirtualAlloc.restype = wintypes.LPVOID
kernel32.VirtualFree.argtypes = [
    wintypes.LPVOID,
    ctypes.c_size_t,
    wintypes.DWORD,
]
kernel32.VirtualFree.restype = wintypes.BOOL


def read_slab_direct(path: Path, dst_ptr: int, slab_bytes: int, chunk_bytes: int = 16 * 1024 * 1024) -> None:
    handle = kernel32.CreateFileW(
        str(path),
        GENERIC_READ,
        FILE_SHARE_READ,
        None,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN,
        None,
    )
    if handle == INVALID_HANDLE_VALUE:
        err = ctypes.get_last_error()
        raise OSError(err, f"CreateFileW failed on {path} (winerror={err})")

    try:
        offset = 0
        read_dw = wintypes.DWORD(0)
        while offset < slab_bytes:
            to_read = min(chunk_bytes, slab_bytes - offset)
            ok = kernel32.ReadFile(
                handle,
                ctypes.c_void_p(dst_ptr + offset),
                to_read,
                ctypes.byref(read_dw),
                None,
            )
            if not ok:
                err = ctypes.get_last_error()
                raise OSError(err, f"ReadFile failed on {path} at offset {offset} (winerror={err})")
            if read_dw.value != to_read:
                raise IOError(f"Short read on {path}: expected {to_read}, got {read_dw.value}")
            offset += read_dw.value
    finally:
        kernel32.CloseHandle(handle)


def verify_layer00_bytes(aligned_buf: torch.Tensor, manifest: dict[str, object]) -> None:
    l0_sf = Path(str(manifest["template_layer_file"]))
    layout = manifest["tensor_layout"]
    with safe_open(str(l0_sf), framework="pt", device="cpu") as f:
        for entry in layout:  # type: ignore[attr-defined]
            suf = str(entry["suffix"])
            off = int(entry["offset"])
            nbytes = int(entry["nbytes"])
            expected = (
                f.get_tensor(f"model.layers.0.{suf}")
                .contiguous()
                .view(torch.uint8)
                .reshape(-1)
            )
            actual = aligned_buf[off : off + nbytes]
            if not torch.equal(actual, expected):
                raise AssertionError(f"Byte mismatch on layer_00 tensor: {suf}")


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    slab_dir = base_dir / "slabs" / "qwen3-8b"
    manifest = json.loads((slab_dir / "manifest.json").read_text(encoding="utf-8"))
    slab_bytes = int(manifest["slab_bytes"])
    num_layers = int(manifest["num_layers"])
    slab_paths = [slab_dir / f"layer_{i:02d}.slab" for i in range(num_layers)]

    # Allocate ONE 4096-byte aligned CUDA-pinned buffer
    raw = torch.empty(slab_bytes + 4096, dtype=torch.uint8, pin_memory=True)
    pad = (4096 - (raw.data_ptr() % 4096)) % 4096
    aligned = raw[pad : pad + slab_bytes]
    assert aligned.data_ptr() % 4096 == 0, "Aligned pointer not 4096-byte aligned"

    proc = psutil.Process(os.getpid())
    print(f"Slab Size: {slab_bytes} bytes ({slab_bytes / (1024 ** 2):.2f} MiB)")
    print(f"Aligned Pinned Ptr: 0x{aligned.data_ptr():x} (mod 4096 == {aligned.data_ptr() % 4096})")

    direct_ok = False
    try:
        # Byte-level test on layer_00
        read_slab_direct(slab_paths[0], aligned.data_ptr(), slab_bytes)
        verify_layer00_bytes(aligned, manifest)
        print("layer_00.slab Direct-to-Pinned Byte Verification: PASS (100% bit-identical)")

        rss_before = proc.memory_info().rss / (1024 ** 2)
        t0 = time.perf_counter()
        for p in slab_paths:
            read_slab_direct(p, aligned.data_ptr(), slab_bytes)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rss_after = proc.memory_info().rss / (1024 ** 2)

        total_bytes = slab_bytes * num_layers
        mib_s = (total_bytes / (1024 ** 2)) / (elapsed_ms / 1000.0)
        mb_s = (total_bytes / 1_000_000) / (elapsed_ms / 1000.0)

        print(f"Method: Direct-to-CUDA-Pinned ReadFile (FILE_FLAG_NO_BUFFERING)")
        print(f"36 Slabs Total Read: {total_bytes / (1024 ** 2):.2f} MiB ({total_bytes / 1e6:.2f} MB) in {elapsed_ms:.2f} ms")
        print(f"Achieved Cold NVMe Bandwidth: {mib_s:.1f} MiB/s ({mb_s:.1f} MB/s)")
        print(f"Process RSS Before -> After 36 reads: {rss_before:.2f} MiB -> {rss_after:.2f} MiB (delta: {rss_after - rss_before:+.2f} MiB)")
        direct_ok = True
    except OSError as exc:
        print(f"Direct ReadFile onto CUDA-pinned memory FAILED: {exc} (winerror={exc.winerror})")

    if not direct_ok:
        print("\nTesting Fallback: VirtualAlloc staging + ctypes.memmove -> CUDA-pinned RAM")
        va_ptr = kernel32.VirtualAlloc(None, slab_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        if not va_ptr:
            raise OSError(ctypes.get_last_error(), "VirtualAlloc failed")
        try:
            read_slab_direct(slab_paths[0], va_ptr, slab_bytes)
            ctypes.memmove(aligned.data_ptr(), va_ptr, slab_bytes)
            verify_layer00_bytes(aligned, manifest)
            print("layer_00.slab VirtualAlloc+memcpy Byte Verification: PASS (100% bit-identical)")

            rss_before = proc.memory_info().rss / (1024 ** 2)
            t0 = time.perf_counter()
            for p in slab_paths:
                read_slab_direct(p, va_ptr, slab_bytes)
                ctypes.memmove(aligned.data_ptr(), va_ptr, slab_bytes)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rss_after = proc.memory_info().rss / (1024 ** 2)

            total_bytes = slab_bytes * num_layers
            mib_s = (total_bytes / (1024 ** 2)) / (elapsed_ms / 1000.0)
            mb_s = (total_bytes / 1_000_000) / (elapsed_ms / 1000.0)
            print(f"VirtualAlloc+memcpy 36 Slabs: {elapsed_ms:.2f} ms | {mib_s:.1f} MiB/s ({mb_s:.1f} MB/s)")
            print(f"Process RSS Before -> After: {rss_before:.2f} MiB -> {rss_after:.2f} MiB (delta: {rss_after - rss_before:+.2f} MiB)")
        finally:
            kernel32.VirtualFree(va_ptr, 0, MEM_RELEASE)


if __name__ == "__main__":
    main()
