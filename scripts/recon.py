"""Read-only hardware and environment reconnaissance for LLM layer-streaming."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import ctypes
from ctypes import wintypes
import importlib
import importlib.metadata
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

TARGET_PACKAGES = [
    "torch",
    "transformers",
    "safetensors",
    "accelerate",
    "bitsandbytes",
]


def format_bytes_gib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GiB ({num_bytes / (1000 ** 3):.2f} GB)"


def get_windows_cpu_model() -> str | None:
    if platform.system() != "Windows":
        return None
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(val).strip()
    except Exception:
        return None


def get_physical_cores() -> int | None:
    try:
        import psutil  # type: ignore

        count = psutil.cpu_count(logical=False)
        if count is not None:
            return int(count)
    except Exception:
        pass

    if platform.system() == "Windows":
        try:
            class _ProcessorCore(ctypes.Structure):
                _fields_ = [("Flags", ctypes.c_byte)]

            class _NumaNode(ctypes.Structure):
                _fields_ = [("NodeNumber", wintypes.DWORD)]

            class _CacheDescriptor(ctypes.Structure):
                _fields_ = [
                    ("Level", ctypes.c_byte),
                    ("Associativity", ctypes.c_byte),
                    ("LineSize", wintypes.WORD),
                    ("Size", wintypes.DWORD),
                    ("Type", ctypes.c_int),
                ]

            class _RelationshipUnion(ctypes.Union):
                _fields_ = [
                    ("ProcessorCore", _ProcessorCore),
                    ("NumaNode", _NumaNode),
                    ("Cache", _CacheDescriptor),
                    ("Reserved", ctypes.c_uint64 * 2),
                ]

            class SYSTEM_LOGICAL_PROCESSOR_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("ProcessorMask", ctypes.c_size_t),
                    ("Relationship", ctypes.c_int),
                    ("Info", _RelationshipUnion),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            buf_len = wintypes.DWORD(0)
            kernel32.GetLogicalProcessorInformation(None, ctypes.byref(buf_len))
            if buf_len.value > 0:
                entry_size = ctypes.sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION)
                count = buf_len.value // entry_size
                buf = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION * count)()
                if kernel32.GetLogicalProcessorInformation(buf, ctypes.byref(buf_len)):
                    # Relationship == 0 is RelationProcessorCore
                    phys = sum(1 for item in buf if item.Relationship == 0)
                    if phys > 0:
                        return phys
        except Exception:
            pass

        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            out = proc.stdout.strip()
            if proc.returncode == 0 and out.isdigit():
                return int(out)
        except Exception:
            pass
    elif Path("/proc/cpuinfo").exists():
        try:
            physical_ids: set[tuple[str, str]] = set()
            phys_id = "0"
            core_id = ""
            for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
                if not line.strip():
                    if core_id:
                        physical_ids.add((phys_id, core_id))
                    phys_id = "0"
                    core_id = ""
                elif line.startswith("physical id"):
                    phys_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core_id = line.split(":", 1)[1].strip()
            if core_id:
                physical_ids.add((phys_id, core_id))
            if physical_ids:
                return len(physical_ids)
        except Exception:
            pass
    return None


def get_ram_info() -> tuple[int | None, int | None]:
    if platform.system() == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("sullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return int(mem.ullTotalPhys), int(mem.ullAvailPhys)

    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except Exception:
        pass

    if Path("/proc/meminfo").exists():
        try:
            info: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(errors="ignore").splitlines():
                parts = line.split(":")
                if len(parts) == 2:
                    num_part = parts[1].strip().split()[0]
                    if num_part.isdigit():
                        info[parts[0].strip()] = int(num_part) * 1024
            return info.get("MemTotal"), info.get("MemAvailable")
        except Exception:
            pass
    return None, None


def get_windows_os_edition() -> str:
    if platform.system() != "Windows":
        return platform.platform()
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Windows NT\CurrentVersion",
        ) as key:
            product, _ = winreg.QueryValueEx(key, "ProductName")
            build, _ = winreg.QueryValueEx(key, "CurrentBuildNumber")
            try:
                display_ver, _ = winreg.QueryValueEx(key, "DisplayVersion")
            except OSError:
                display_ver = ""
            # Windows 11 reports "Windows 10 ..." in ProductName registry key; clarify with build >= 22000
            product_str = str(product)
            if build.isdigit() and int(build) >= 22000 and "Windows 10" in product_str:
                product_str = product_str.replace("Windows 10", "Windows 11", 1)
            ver_part = f" {display_ver}" if display_ver else ""
            return f"{product_str}{ver_part} (Build {build}, {platform.machine()})"
    except Exception:
        return platform.platform()


def get_gpu_info() -> dict[str, object]:
    result: dict[str, object] = {
        "nvidia_smi_found": False,
        "gpus": [],
        "driver_cuda_version": None,
        "error": None,
    }
    try:
        smi_plain = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if smi_plain.returncode == 0:
            result["nvidia_smi_found"] = True
            m = re.search(r"CUDA Version:\s*([\d.]+)", smi_plain.stdout)
            if m:
                result["driver_cuda_version"] = m.group(1)

        smi_query = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,memory.used,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if smi_query.returncode == 0:
            result["nvidia_smi_found"] = True
            gpus = []
            for line in smi_query.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 6:
                    gpus.append(
                        {
                            "index": parts[0],
                            "name": parts[1],
                            "total_mib": float(parts[2]),
                            "free_mib": float(parts[3]),
                            "used_mib": float(parts[4]),
                            "driver_version": parts[5],
                        }
                    )
            result["gpus"] = gpus
        elif smi_plain.returncode != 0:
            result["error"] = (smi_query.stderr or smi_plain.stderr or "nvidia-smi failed").strip()
    except FileNotFoundError:
        result["error"] = "nvidia-smi not found on PATH"
    except Exception as exc:
        result["error"] = str(exc)

    return result


def inspect_packages() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for pkg in TARGET_PACKAGES:
        dist_ver: str | None = None
        try:
            dist_ver = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            dist_ver = None

        notes = "-"
        installed = dist_ver is not None
        version_str = dist_ver if dist_ver else "Not installed"

        if installed:
            try:
                mod = importlib.import_module(pkg)
                mod_ver = getattr(mod, "__version__", dist_ver)
                version_str = str(mod_ver)
                if pkg == "torch":
                    cuda_avail = bool(mod.cuda.is_available())
                    cuda_ver = getattr(mod.version, "cuda", None)
                    if cuda_avail:
                        dev_name = mod.cuda.get_device_name(0)
                        free_b, total_b = mod.cuda.mem_get_info(0)
                        notes = (
                            f"CUDA enabled (torch CUDA {cuda_ver}; "
                            f"device 0: {dev_name}, "
                            f"free {free_b / (1024 ** 2):.0f}/{total_b / (1024 ** 2):.0f} MiB)"
                        )
                    else:
                        notes = f"CUDA NOT available (torch.version.cuda={cuda_ver})"
            except Exception as exc:
                notes = f"Metadata present, import error: {type(exc).__name__}: {exc}"

        rows.append(
            {
                "package": pkg,
                "status": "Installed" if installed else "Not installed",
                "version": version_str,
                "notes": notes,
            }
        )
    return rows


def get_disk_media_type(drive_letter: str) -> str | None:
    if platform.system() != "Windows" or not drive_letter:
        return None
    letter = drive_letter.rstrip(":\\")
    if len(letter) != 1:
        return None
    try:
        cmd = (
            f"$p = Get-Partition -DriveLetter '{letter}' -ErrorAction SilentlyContinue; "
            "if ($p) { "
            "$d = Get-PhysicalDisk | Where-Object { $_.DeviceId -eq $p.DiskNumber }; "
            "if (-not $d) { $d = $p | Get-Disk | Get-PhysicalDisk -ErrorAction SilentlyContinue }; "
            "if ($d) { \"$($d.FriendlyName) | $($d.MediaType) | $($d.BusType)\" } "
            "}"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        out = proc.stdout.strip()
        if proc.returncode == 0 and out:
            return out.splitlines()[0].strip()
    except Exception:
        pass
    return None


def benchmark_ssd_cold_read_windows(
    temp_path: Path, total_bytes: int, chunk_bytes: int
) -> dict[str, object]:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    GENERIC_READ = 0x80000000
    GENERIC_WRITE = 0x40000000
    CREATE_ALWAYS = 2
    OPEN_EXISTING = 3
    FILE_FLAG_NO_BUFFERING = 0x20000000
    FILE_FLAG_WRITE_THROUGH = 0x80000000
    FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
    MEM_COMMIT = 0x1000
    MEM_RESERVE = 0x2000
    MEM_RELEASE = 0x8000
    PAGE_READWRITE = 0x04
    INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value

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
    kernel32.WriteFile.argtypes = [
        wintypes.HANDLE,
        wintypes.LPCVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    ]
    kernel32.WriteFile.restype = wintypes.BOOL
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

    num_chunks = total_bytes // chunk_bytes
    buf = kernel32.VirtualAlloc(None, chunk_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
    if not buf:
        raise OSError(ctypes.get_last_error(), "VirtualAlloc failed")

    try:
        # Fill buffer with non-compressible pseudo-random pattern (repeat 1 MiB urandom block)
        seed_block = os.urandom(1024 * 1024)
        seed_len = len(seed_block)
        for offset in range(0, chunk_bytes, seed_len):
            ctypes.memmove(buf + offset, seed_block, seed_len)

        # Write 512 MiB directly to disk bypassing OS file cache
        w_handle = kernel32.CreateFileW(
            str(temp_path),
            GENERIC_WRITE,
            0,
            None,
            CREATE_ALWAYS,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH,
            None,
        )
        if w_handle == INVALID_HANDLE_VALUE:
            raise OSError(ctypes.get_last_error(), "CreateFileW (write) failed")

        try:
            written_dw = wintypes.DWORD(0)
            t_w0 = time.perf_counter()
            for _ in range(num_chunks):
                ok = kernel32.WriteFile(
                    w_handle, buf, chunk_bytes, ctypes.byref(written_dw), None
                )
                if not ok or written_dw.value != chunk_bytes:
                    raise OSError(ctypes.get_last_error(), "WriteFile failed")
            write_elapsed = time.perf_counter() - t_w0
        finally:
            kernel32.CloseHandle(w_handle)

        # Clear buffer before readback
        ctypes.memset(buf, 0, chunk_bytes)

        # Read 512 MiB in 64 MiB chunks with FILE_FLAG_NO_BUFFERING (true cold unbuffered SSD read)
        r_handle = kernel32.CreateFileW(
            str(temp_path),
            GENERIC_READ,
            0,
            None,
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN,
            None,
        )
        if r_handle == INVALID_HANDLE_VALUE:
            raise OSError(ctypes.get_last_error(), "CreateFileW (read) failed")

        chunk_times: list[float] = []
        try:
            read_dw = wintypes.DWORD(0)
            t_r0 = time.perf_counter()
            for _ in range(num_chunks):
                tc0 = time.perf_counter()
                ok = kernel32.ReadFile(
                    r_handle, buf, chunk_bytes, ctypes.byref(read_dw), None
                )
                tc1 = time.perf_counter()
                if not ok or read_dw.value != chunk_bytes:
                    raise OSError(ctypes.get_last_error(), "ReadFile failed")
                chunk_times.append(tc1 - tc0)
            read_elapsed = time.perf_counter() - t_r0
        finally:
            kernel32.CloseHandle(r_handle)

        chunk_mib_s = [(chunk_bytes / (1024 * 1024)) / dt for dt in chunk_times]
        chunk_mb_s = [(chunk_bytes / 1_000_000) / dt for dt in chunk_times]
        return {
            "cache_mode": "Unbuffered / Cold Read (`FILE_FLAG_NO_BUFFERING` + `VirtualAlloc` page-aligned buffer; OS file cache bypassed on both write & read)",
            "total_bytes": total_bytes,
            "chunk_bytes": chunk_bytes,
            "num_chunks": num_chunks,
            "write_elapsed": write_elapsed,
            "read_elapsed": read_elapsed,
            "avg_mib_s": (total_bytes / (1024 * 1024)) / read_elapsed,
            "avg_mb_s": (total_bytes / 1_000_000) / read_elapsed,
            "chunk_mib_s": chunk_mib_s,
            "chunk_mb_s": chunk_mb_s,
        }
    finally:
        kernel32.VirtualFree(buf, 0, MEM_RELEASE)


def benchmark_ssd_cold_read_fallback(
    temp_path: Path, total_bytes: int, chunk_bytes: int
) -> dict[str, object]:
    num_chunks = total_bytes // chunk_bytes
    seed_block = os.urandom(1024 * 1024)
    chunk_data = seed_block * (chunk_bytes // len(seed_block))

    t_w0 = time.perf_counter()
    with open(temp_path, "wb") as f:
        for _ in range(num_chunks):
            f.write(chunk_data)
        f.flush()
        os.fsync(f.fileno())
    write_elapsed = time.perf_counter() - t_w0

    cache_mode = "OS-cached fallback (standard buffered I/O)"
    chunk_times: list[float] = []

    if hasattr(os, "O_DIRECT"):
        try:
            import mmap

            fd = os.open(temp_path, os.O_RDONLY | os.O_DIRECT)
            try:
                mm = mmap.mmap(-1, chunk_bytes)
                try:
                    t_r0 = time.perf_counter()
                    for _ in range(num_chunks):
                        tc0 = time.perf_counter()
                        # Fallback to pread/read if needed
                        data = os.read(fd, chunk_bytes)
                        tc1 = time.perf_counter()
                        if len(data) != chunk_bytes:
                            raise OSError("Short O_DIRECT read")
                        chunk_times.append(tc1 - tc0)
                    read_elapsed = time.perf_counter() - t_r0
                finally:
                    mm.close()
                cache_mode = "Unbuffered / Cold Read (`O_DIRECT`)"
            finally:
                os.close(fd)
        except Exception:
            chunk_times = []

    if not chunk_times:
        t_r0 = time.perf_counter()
        with open(temp_path, "rb", buffering=0) as f:
            for _ in range(num_chunks):
                tc0 = time.perf_counter()
                data = f.read(chunk_bytes)
                tc1 = time.perf_counter()
                if len(data) != chunk_bytes:
                    raise OSError("Short read")
                chunk_times.append(tc1 - tc0)
        read_elapsed = time.perf_counter() - t_r0

    chunk_mib_s = [(chunk_bytes / (1024 * 1024)) / dt for dt in chunk_times]
    chunk_mb_s = [(chunk_bytes / 1_000_000) / dt for dt in chunk_times]
    return {
        "cache_mode": cache_mode,
        "total_bytes": total_bytes,
        "chunk_bytes": chunk_bytes,
        "num_chunks": num_chunks,
        "write_elapsed": write_elapsed,
        "read_elapsed": read_elapsed,
        "avg_mib_s": (total_bytes / (1024 * 1024)) / read_elapsed,
        "avg_mb_s": (total_bytes / 1_000_000) / read_elapsed,
        "chunk_mib_s": chunk_mib_s,
        "chunk_mb_s": chunk_mb_s,
    }


def run_ssd_benchmark(work_dir: Path) -> dict[str, object]:
    total_bytes = 512 * 1024 * 1024  # 512 MiB
    chunk_bytes = 64 * 1024 * 1024   # 64 MiB
    temp_path = work_dir / f".ssd_bench_{os.getpid()}.bin"
    cleanup_status = "Not run"
    bench: dict[str, object] = {}

    try:
        if platform.system() == "Windows":
            try:
                bench = benchmark_ssd_cold_read_windows(temp_path, total_bytes, chunk_bytes)
            except Exception as win_exc:
                bench = benchmark_ssd_cold_read_fallback(temp_path, total_bytes, chunk_bytes)
                bench["cache_mode"] = f"{bench['cache_mode']} (Win32 direct I/O failed: {win_exc})"
        else:
            bench = benchmark_ssd_cold_read_fallback(temp_path, total_bytes, chunk_bytes)
    finally:
        if temp_path.exists():
            temp_path.unlink()
        cleanup_status = (
            "Verified deleted (0 MB remaining)"
            if not temp_path.exists()
            else f"WARNING: {temp_path} still exists"
        )

    bench["cleanup_status"] = cleanup_status
    return bench


def main() -> None:
    work_dir = Path(__file__).resolve().parent.parent

    # 1. System / CPU / RAM
    os_desc = get_windows_os_edition()
    cpu_model = get_windows_cpu_model() or platform.processor() or "Unknown"
    logical_cores = os.cpu_count()
    physical_cores = get_physical_cores()
    total_ram, avail_ram = get_ram_info()

    # 2. GPU
    gpu_info = get_gpu_info()

    # 3. Python & Packages
    py_ver = platform.python_version()
    py_arch = platform.architecture()[0]
    py_exe = sys.executable
    pkg_rows = inspect_packages()

    # 4. Disk
    disk_usage = shutil.disk_usage(work_dir)
    drive_str = os.path.splitdrive(str(work_dir))[0] or str(work_dir.anchor)
    media_info = get_disk_media_type(drive_str)

    # 5. SSD Benchmark
    bench = run_ssd_benchmark(work_dir)
    chunk_mib_s: list[float] = bench["chunk_mib_s"]  # type: ignore[assignment]
    chunk_mb_s: list[float] = bench["chunk_mb_s"]    # type: ignore[assignment]

    lines: list[str] = []
    lines.append("# Hardware & Environment Reconnaissance Report (`lazy-stream-lab`)")
    lines.append("")
    lines.append("## 1. Host System, CPU & Memory")
    lines.append(f"- **OS:** {os_desc}")
    lines.append(f"- **CPU Model:** {cpu_model}")
    phys_str = str(physical_cores) if physical_cores is not None else "Unknown"
    log_str = str(logical_cores) if logical_cores is not None else "Unknown"
    lines.append(f"- **CPU Cores:** {phys_str} physical / {log_str} logical")
    lines.append(
        f"- **Total RAM:** {format_bytes_gib(total_ram) if total_ram is not None else 'Unknown'}"
    )
    lines.append(
        f"- **Available RAM:** {format_bytes_gib(avail_ram) if avail_ram is not None else 'Unknown'}"
    )
    lines.append("")

    lines.append("## 2. GPU & CUDA")
    gpus: list[dict[str, object]] = gpu_info["gpus"]  # type: ignore[assignment]
    if gpus:
        driver_cuda = gpu_info.get("driver_cuda_version") or "Unknown"
        for g in gpus:
            tot_mib = float(g["total_mib"])  # type: ignore[arg-type]
            free_mib = float(g["free_mib"])  # type: ignore[arg-type]
            used_mib = float(g["used_mib"])  # type: ignore[arg-type]
            lines.append(f"- **GPU {g['index']} Model:** {g['name']}")
            lines.append(
                f"- **Total VRAM:** {tot_mib:.0f} MiB ({tot_mib / 1024:.2f} GiB)"
            )
            lines.append(
                f"- **Free VRAM:** {free_mib:.0f} MiB ({free_mib / 1024:.2f} GiB) — {used_mib:.0f} MiB currently in use"
            )
            lines.append(f"- **NVIDIA Driver Version:** {g['driver_version']}")
            lines.append(f"- **CUDA Version (Driver / `nvidia-smi`):** {driver_cuda}")
    else:
        lines.append(f"- **GPU Detection:** Unavailable ({gpu_info.get('error')})")
    lines.append("")

    lines.append("## 3. Python Environment & ML Libraries")
    lines.append(f"- **Python Version:** {py_ver} ({py_arch})")
    lines.append(f"- **Executable:** `{py_exe}`")
    lines.append("")
    lines.append("| Package | Status | Version | Details |")
    lines.append("| :--- | :--- | :--- | :--- |")
    for r in pkg_rows:
        lines.append(f"| `{r['package']}` | {r['status']} | `{r['version']}` | {r['notes']} |")
    lines.append("")

    lines.append("## 4. Storage Capacity")
    lines.append(f"- **Drive / Mount:** `{drive_str}` (Workspace: `{work_dir}`)")
    if media_info:
        lines.append(f"- **Physical Disk:** {media_info}")
    lines.append(f"- **Total Disk Space:** {format_bytes_gib(disk_usage.total)}")
    lines.append(
        f"- **Free Disk Space:** {format_bytes_gib(disk_usage.free)} ({disk_usage.free / disk_usage.total * 100:.1f}% free)"
    )
    lines.append("")

    lines.append("## 5. SSD Cold Read Benchmark (64 MiB Chunk Streaming)")
    lines.append(f"- **Method:** {bench['cache_mode']}")
    lines.append(
        f"- **Test Payload:** 512 MiB (536.87 MB) read sequentially in {bench['num_chunks']} x 64 MiB (67.11 MB) chunks"
    )
    lines.append(
        f"- **Average Cold Read Speed:** **{bench['avg_mb_s']:.1f} MB/s** (**{bench['avg_mib_s']:.1f} MiB/s**) in {bench['read_elapsed']:.3f} s"
    )
    lines.append(
        f"- **Per-Chunk Speeds (Min / Median / Max):** "
        f"{min(chunk_mb_s):.1f} / {statistics.median(chunk_mb_s):.1f} / {max(chunk_mb_s):.1f} MB/s "
        f"({min(chunk_mib_s):.1f} / {statistics.median(chunk_mib_s):.1f} / {max(chunk_mib_s):.1f} MiB/s)"
    )
    lines.append(
        f"- **Estimated Time per 100 MB Layer:** {100.0 / float(bench['avg_mb_s']) * 1000:.1f} ms"
    )
    lines.append(f"- **Temp File Cleanup:** {bench['cleanup_status']}")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
