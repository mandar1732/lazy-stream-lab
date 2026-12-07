"""Mission 23 Step 4: Generate Chart 6 (Eco vs Balanced vs Nitro Scaling) & Chart 7 (Architecture Pipeline)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


def make_chart6(results_dir: Path, out_dir: Path) -> None:
    data = json.loads((results_dir / "vram_profiles_eco_vs_nitro.json").read_text(encoding="utf-8"))
    profiles = ["eco", "balanced", "nitro"]
    moe = data["moe_30b_a3b"]
    dense = data["dense_32b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.2), dpi=200)
    fig.patch.set_facecolor("white")

    # Left Panel: Sparse Qwen3-30B-A3B
    x1 = np.arange(len(profiles))
    moe_tps = [float(moe[p]["mean_tok_s"]) for p in profiles]
    moe_sp = [float(moe[p]["speedup_vs_eco"]) for p in profiles]
    moe_l1 = [float(moe[p]["mean_l1_hit_rate_pct"]) for p in profiles]
    moe_slots = [int(moe[p]["actual_slots_per_layer"]) for p in profiles]
    moe_vram = [float(moe[p]["peak_vram_mib"]) for p in profiles]
    moe_vpct = [float(moe[p]["peak_vram_pct_4096"]) for p in profiles]
    moe_lbls = [
        f"{p.capitalize()}\n(L1={s}/layer)" for p, s in zip(profiles, moe_slots)
    ]

    bars1 = ax1.bar(
        x1,
        moe_tps,
        width=0.46,
        color=["#4393c3", "#2166ac", "#053061"],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(moe_lbls, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Mean Decode Throughput (tok/s)", fontsize=10, fontweight="bold", color="#053061")
    ax1.set_title(
        "Sparse Qwen3-30B-A3B (Zero-Draft FastPLD)\nEco vs. Balanced vs. Nitro on 4 GB RTX 3050 Ti",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylim(0, max(moe_tps) * 1.46)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    ax1_r = ax1.twinx()
    line1 = ax1_r.plot(
        x1,
        moe_l1,
        color="#d95f02",
        marker="o",
        markersize=7.5,
        linewidth=2.3,
        label="L1 Expert Hit Rate (%)",
        zorder=5,
    )
    ax1_r.set_ylabel("L1 VRAM Expert Hit Rate (%)", fontsize=10, fontweight="bold", color="#d95f02")
    ax1_r.set_ylim(0, 118)
    ax1_r.tick_params(axis="y", colors="#d95f02")
    ax1.legend([bars1, line1[0]], ["Throughput (tok/s)", "L1 Hit Rate (%)"], loc="upper left", fontsize=8.3, frameon=True)

    for i, (b, tps, sp, vmb, vpct, l1p) in enumerate(
        zip(bars1, moe_tps, moe_sp, moe_vram, moe_vpct, moe_l1)
    ):
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            tps + max(moe_tps) * 0.04,
            f"{tps:.3f} tok/s ({sp:.2f}x)\nVRAM: {vmb:.0f} MiB ({vpct:.1f}%)\nL1 Hit: {l1p:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#102a43",
        )

    # Right Panel: Dense Qwen3-32B
    x2 = np.arange(len(profiles))
    d_tps = [float(dense[p]["mean_tok_s"]) for p in profiles]
    d_sp = [float(dense[p]["speedup_vs_eco"]) for p in profiles]
    d_ver = [float(dense[p]["mean_verify_ms"]) for p in profiles]
    d_pin = [int(dense[p]["actual_pinned_layers"]) for p in profiles]
    d_vram = [float(dense[p]["peak_vram_mib"]) for p in profiles]
    d_vpct = [float(dense[p]["peak_vram_pct_4096"]) for p in profiles]
    d_lbls = [
        f"{p.capitalize()}\n(Pin={pin}/64)" for p, pin in zip(profiles, d_pin)
    ]

    bars2 = ax2.bar(
        x2,
        d_tps,
        width=0.46,
        color=["#74c476", "#238b45", "#00441b"],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(d_lbls, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Mean Decode Throughput (tok/s)", fontsize=10, fontweight="bold", color="#00441b")
    ax2.set_title(
        "Dense Qwen3-32B (Dijkstra K*=128 + Pinned Layers)\nEco vs. Balanced vs. Nitro on 4 GB RTX 3050 Ti",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_ylim(0, max(d_tps) * 1.48)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    ax2_r = ax2.twinx()
    line2 = ax2_r.plot(
        x2,
        d_ver,
        color="#7570b3",
        marker="s",
        markersize=7.0,
        linewidth=2.3,
        linestyle="-.",
        label="Sweep Verify Time (ms)",
        zorder=5,
    )
    ax2_r.set_ylabel("Sweep Verify Latency (ms)", fontsize=10, fontweight="bold", color="#54278f")
    ax2_r.set_ylim(min(d_ver) * 0.72, max(d_ver) * 1.38)
    ax2_r.tick_params(axis="y", colors="#54278f")
    ax2.legend([bars2, line2[0]], ["Throughput (tok/s)", "Sweep Verify (ms)"], loc="upper left", fontsize=8.3, frameon=True)

    for i, (b, tps, sp, vmb, vpct, vms) in enumerate(
        zip(bars2, d_tps, d_sp, d_vram, d_vpct, d_ver)
    ):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            tps + max(d_tps) * 0.05,
            f"{tps:.3f} tok/s ({sp:.2f}x)\nVRAM: {vmb:.0f} MiB ({vpct:.1f}%)\nVerify: {vms:.0f} ms",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#102a43",
        )

    plt.tight_layout()
    out_path = out_dir / "chart6_vram_profiles_eco_vs_nitro.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    fc: str,
    ec: str,
    title_color: str = "#102a43",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.8,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h - 0.045,
        title,
        ha="center",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )
    body = "\n".join(lines)
    ax.text(
        x + w / 2.0,
        y + (h - 0.065) * 0.48,
        body,
        ha="center",
        va="center",
        fontsize=8.3,
        color="#243b53",
        linespacing=1.42,
        zorder=3,
    )


def _draw_arrow(ax: plt.Axes, p1: tuple[float, float], p2: tuple[float, float], label: str = "") -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_width=0.35,head_length=0.55",
        color="#334e68",
        linewidth=1.8,
        mutation_scale=12,
        zorder=4,
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (p1[0] + p2[0])
        my = 0.5 * (p1[1] + p2[1]) + 0.025
        ax.text(mx, my, label, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#334e68")


def make_chart7(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(16.5, 7.6), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.96,
        "Lazy-Stream Lab: Two-Tier Direct-NVMe Inference Architecture (Dense 32B & Sparse 30B-A3B on 4 GB VRAM)",
        ha="center",
        va="top",
        fontsize=13.0,
        fontweight="bold",
        color="#102a43",
    )
    ax.text(
        0.5,
        0.922,
        "Zero OS Page-Cache Thrashing  |  Auto-Sized VRAM Profiles (Eco 45% / Balanced 68% / Nitro 88% with >=350 MiB WDDM Safety Margin)",
        ha="center",
        va="top",
        fontsize=9.5,
        color="#486581",
    )

    # Tier 1: Direct NVMe Slabs
    _draw_box(
        ax,
        0.02,
        0.24,
        0.19,
        0.59,
        "1. Sector-Aligned NVMe Slabs",
        [
            "4096-byte Slab Alignment",
            "256-byte Tensor Offsets",
            "",
            "Win32 CreateFileW / ReadFile",
            "FILE_FLAG_NO_BUFFERING",
            "(Bypasses Windows Page Cache)",
            "",
            "Host Free RAM: 3.9 - 5.8 GiB",
            "Page Faults: 64 - 247 PF/s",
            "(vs 253k PF/s in mmap)",
        ],
        fc="#f0f4f8",
        ec="#334e68",
    )

    # Tier 2: Ping-Pong Pinned Host DMA
    _draw_box(
        ax,
        0.27,
        0.32,
        0.17,
        0.43,
        "2. Pinned DMA Buffers",
        [
            "Dual 4096-Aligned",
            "CUDA Pin-Memory Buffers",
            "cpu_slabs[0 / 1]",
            "",
            "Single-DMA Async H2D",
            "Dedicated copy_stream",
            "Overlapped with Compute",
        ],
        fc="#e6f2ff",
        ec="#2b6cb0",
        title_color="#1a365d",
    )

    # Tier 3: GPU Slots + Auto-Sized VRAM Cache
    _draw_box(
        ax,
        0.50,
        0.23,
        0.19,
        0.61,
        "3. GPU Slots & Auto-VRAM Tier",
        [
            "Dual Persistent NF4 Slots",
            "gpu_slabs[0 / 1] (Zero-Copy)",
            "",
            "Auto-Sizing Profile Resolver:",
            "  eco (45%): 0-Pin / L1=8",
            "  balanced (68%): 3-Pin / L1=16",
            "  nitro (88%): 6-Pin / L1=20",
            "",
            "Streaming Chunked lm_head",
            "(2-Pass Online logsumexp,",
            "Zero (1, M, 151k) Logit Blowup)",
        ],
        fc="#fff8e6",
        ec="#b7791f",
        title_color="#744210",
    )

    # Tier 4 Top: Path A Dense
    _draw_box(
        ax,
        0.75,
        0.54,
        0.23,
        0.32,
        "4A. Path A: Dense (Qwen3-32B)",
        [
            "64 Layers (239.9 MiB/layer)",
            "Pinned Hot Layers + NVMe Rest",
            "Adaptive Dijkstra Tree (K*=128)",
            "0.6B Draft + 0.1 ms Fast PLD",
            "Up to 1.98 tok/s (28.6x vs mmap)",
        ],
        fc="#ebf8f2",
        ec="#1b7837",
        title_color="#1b7837",
    )

    # Tier 4 Bottom: Path B Sparse MoE
    _draw_box(
        ax,
        0.75,
        0.16,
        0.23,
        0.33,
        "4B. Path B: Sparse MoE (30B-A3B)",
        [
            "Permanent GPU Attn/Routers (453 MiB)",
            "Per-Layer L1 Expert Cache (2.32 MiB/exp)",
            "ChampA: Zero-Draft + Fast PLD (1.78+ t/s)",
            "ChampB: ROI-Gated Linear + PLD (2.50 t/s)",
            "Nitro L1=20/L cuts cold SSD reads -37%",
        ],
        fc="#eef2ff",
        ec="#4338ca",
        title_color="#312e81",
    )

    _draw_arrow(ax, (0.21, 0.54), (0.27, 0.54), "DMA")
    _draw_arrow(ax, (0.44, 0.54), (0.50, 0.54), "Async H2D")
    _draw_arrow(ax, (0.69, 0.65), (0.75, 0.70), "Dense")
    _draw_arrow(ax, (0.69, 0.41), (0.75, 0.33), "MoE")

    # Footer box
    ax.text(
        0.5,
        0.06,
        "Both paths preserve 100% lossless NF4 target verification across all layers, operating safely on a 4 GB Laptop GPU + 16 GB Host.",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#243b53",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    plt.tight_layout()
    out_path = out_dir / "chart7_architecture_pipeline.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    results_dir = base_dir / "results"
    out_dir = base_dir / "docs" / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    make_chart6(results_dir, out_dir)
    make_chart7(out_dir)


if __name__ == "__main__":
    main()
