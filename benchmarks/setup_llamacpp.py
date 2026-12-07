"""Path A Step 2 (Part 1): Download prebuilt Windows CUDA 12.4 llama.cpp binaries & inspect flags."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
from pathlib import Path
import re
import shutil
import subprocess
import urllib.request
import zipfile


def download_file(url: str, dst: Path) -> None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "lazy-stream-lab/1.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        read_bytes = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            read_bytes += len(chunk)
        print(f"Downloaded {dst.name}: {read_bytes / (1024 ** 2):.2f} MiB (expected {total / (1024 ** 2):.2f} MiB)")


def pick_cuda_pair(assets: list[dict[str, object]]) -> tuple[str, dict[str, object], dict[str, object]]:
    by_name = {str(a["name"]): a for a in assets}
    # Collect candidate CUDA versions from llama-*-bin-win-cuda-<ver>-x64.zip
    candidates: list[tuple[tuple[int, int], str, dict[str, object], dict[str, object]]] = []
    for name, asset in by_name.items():
        m = re.match(r"^llama-.*-bin-win-cuda-(\d+)\.(\d+)-x64\.zip$", name)
        if not m:
            continue
        ver = (int(m.group(1)), int(m.group(2)))
        if ver > (13, 1):
            continue
        ver_str = f"{ver[0]}.{ver[1]}"
        cudart_name = f"cudart-llama-bin-win-cuda-{ver_str}-x64.zip"
        if cudart_name in by_name:
            candidates.append((ver, ver_str, asset, by_name[cudart_name]))

    if not candidates:
        win_assets = [n for n in by_name if "win" in n.lower()]
        raise RuntimeError(f"No compatible CUDA <=13.1 Windows x64 pair found! Windows assets: {win_assets}")

    # Prefer exact 12.4 first, else highest 12.*, else highest <=13.1
    exact_124 = [c for c in candidates if c[0] == (12, 4)]
    if exact_124:
        chosen = exact_124[0]
    else:
        c12 = [c for c in candidates if c[0][0] == 12]
        chosen = max(c12, key=lambda x: x[0]) if c12 else max(candidates, key=lambda x: x[0])
    return chosen[1], chosen[2], chosen[3]


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    tools_dir = base_dir / "tools" / "llama-cpp"
    dl_dir = tools_dir / "_downloads"
    tools_dir.mkdir(parents=True, exist_ok=True)
    dl_dir.mkdir(parents=True, exist_ok=True)

    usage = shutil.disk_usage(base_dir)
    print(f"Free disk space on {base_dir.drive}: {usage.free / (1024 ** 3):.2f} GiB")

    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "lazy-stream-lab/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        rel = json.loads(resp.read().decode("utf-8"))

    tag_name = str(rel["tag_name"])
    assets: list[dict[str, object]] = rel["assets"]
    try:
        cuda_ver, llama_asset, cudart_asset = pick_cuda_pair(assets)
    except RuntimeError:
        rels_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
        req2 = urllib.request.Request(
            rels_url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "lazy-stream-lab/1.0",
            },
        )
        with urllib.request.urlopen(req2, timeout=30) as resp2:
            rels = json.loads(resp2.read().decode("utf-8"))
        chosen_rel = None
        for r in rels:
            try:
                cuda_ver, llama_asset, cudart_asset = pick_cuda_pair(r["assets"])
                chosen_rel = r
                break
            except RuntimeError:
                continue
        if chosen_rel is None:
            raise
        tag_name = str(chosen_rel["tag_name"])
        assets = chosen_rel["assets"]
    print(f"Latest llama.cpp release: {tag_name} | Selected CUDA: {cuda_ver}")
    print(f"  Asset 1: {llama_asset['name']} ({int(llama_asset['size']) / (1024 ** 2):.2f} MiB)")  # type: ignore[arg-type]
    print(f"  Asset 2: {cudart_asset['name']} ({int(cudart_asset['size']) / (1024 ** 2):.2f} MiB)")  # type: ignore[arg-type]

    z1 = dl_dir / str(llama_asset["name"])
    z2 = dl_dir / str(cudart_asset["name"])
    if not z1.exists() or z1.stat().st_size != int(llama_asset["size"]):  # type: ignore[arg-type]
        download_file(str(llama_asset["browser_download_url"]), z1)
    else:
        print(f"Using cached {z1.name}")
    if not z2.exists() or z2.stat().st_size != int(cudart_asset["size"]):  # type: ignore[arg-type]
        download_file(str(cudart_asset["browser_download_url"]), z2)
    else:
        print(f"Using cached {z2.name}")

    for zp in (z1, z2):
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(tools_dir)
        print(f"Extracted {zp.name} -> {tools_dir}")

    server_exe = tools_dir / "llama-server.exe"
    if not server_exe.exists():
        found = list(tools_dir.rglob("llama-server.exe"))
        if not found:
            raise FileNotFoundError(f"llama-server.exe not found under {tools_dir}")
        server_exe = found[0]
    print(f"Verified binary: {server_exe}")

    # Run --list-devices
    dev_res = subprocess.run(
        [str(server_exe), "--list-devices"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    print("\n=== llama-server.exe --list-devices ===")
    print(dev_res.stdout.strip())
    if dev_res.stderr.strip():
        print("[stderr]", dev_res.stderr.strip())
    assert dev_res.returncode == 0, f"--list-devices failed with rc={dev_res.returncode}"
    assert "CUDA0" in dev_res.stdout or "CUDA" in dev_res.stdout, "CUDA device not detected!"

    # Run --help and print relevant flags
    help_res = subprocess.run(
        [str(server_exe), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    help_text = help_res.stdout + "\n" + help_res.stderr
    print("\n=== llama-server.exe --help (relevant flags) ===")
    target_patterns = [
        r"-lm\b", r"--load-mode", r"-fit\b", r"--fit", r"-ngl\b", r"--n-gpu-layers",
        r"-md\b", r"--model-draft", r"-ngld\b", r"--n-gpu-layers-draft",
        r"--spec-draft", r"--draft-max", r"--draft-min", r"-c\b", r"--ctx-size",
        r"-fa\b", r"--flash-attn", r"--port",
    ]
    combined_re = re.compile("|".join(target_patterns))
    lines = help_text.splitlines()
    matched_blocks: list[str] = []
    for idx, line in enumerate(lines):
        if combined_re.search(line):
            matched_blocks.append(line)
            if idx + 1 < len(lines) and lines[idx + 1].startswith("  ") and not lines[idx + 1].lstrip().startswith("-"):
                matched_blocks.append(lines[idx + 1])
    for mb in matched_blocks:
        print(mb)

    out_meta = base_dir / "results" / "llamacpp_setup.json"
    out_meta.write_text(
        json.dumps(
            {
                "release_tag": tag_name,
                "cuda_version": cuda_ver,
                "llama_asset": llama_asset["name"],
                "cudart_asset": cudart_asset["name"],
                "server_exe": str(server_exe),
                "list_devices_stdout": dev_res.stdout,
                "relevant_help_lines": matched_blocks,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved setup metadata: {out_meta}")


if __name__ == "__main__":
    main()
