"""Mission 16 Step 3: Generate 4 Publication-Grade Charts (200 DPI) from Verified Results JSONs."""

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
import numpy as np


def make_chart1(results_dir: Path, out_dir: Path) -> None:
    tg10 = json.loads((results_dir / "llamacpp_tg10_verify.json").read_text(encoding="utf-8"))
    edit_dio = json.loads((results_dir / "llamacpp_edit_and_dio.json").read_text(encoding="utf-8"))
    step3 = json.loads((results_dir / "path_a_step3_minieval_32b.json").read_text(encoding="utf-8"))

    # Pure decode tok/s: Prose (3-prompt Prose domain mean / tg10 same-domain) & Grounded Edit (d3_p7 + d3_p9 mean)
    prose_ngl0_tg = float(tg10["llamacpp_mmap_ngl0_tg10"]["predicted_per_second"])
    prose_spec_tg = float(tg10["llamacpp_spec_06b_mmap_tg10"]["predicted_per_second"])
    prose_ours = float(step3["domain_summaries"]["k128_greedy"]["prose_reasoning"]["mean_tok_s"])

    edit_p7_tg = float(edit_dio["grounded_edit_tg10"]["d3_p7_json_edit"]["predicted_per_second"])
    edit_p9_tg = float(edit_dio["grounded_edit_tg10"]["d3_p9_prose_edit"]["predicted_per_second"])
    edit_spec_tg_mean = 0.5 * (edit_p7_tg + edit_p9_tg)
    edit_ours_p7 = float(step3["per_prompt_runs"]["k128_greedy"]["d3_p7_json"]["throughput_tok_s"])
    edit_ours_p9 = float(step3["per_prompt_runs"]["k128_greedy"]["d3_p9_prose_edit"]["throughput_tok_s"])
    edit_ours_mean = 0.5 * (edit_ours_p7 + edit_ours_p9)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200)
    fig.patch.set_facecolor("white")

    # Left panel: Pure decode tok/s on same-domain workloads
    groups = ["Technical Prose\n(Prose Domain)", "Grounded Edit\n(JSON + Prose Edit Mean)"]
    x = np.arange(len(groups))
    w = 0.25

    bars_ngl0 = ax1.bar(x - w, [prose_ngl0_tg, 0.0], w, label="llama.cpp mmap (ngl=0, tg10)", color="#8c96a5")
    bars_spec = ax1.bar(x, [prose_spec_tg, edit_spec_tg_mean], w, label="llama.cpp Spec 0.6B + mmap (ngl=4, tg10)", color="#d95f02")
    bars_ours = ax1.bar(x + w, [prose_ours, edit_ours_mean], w, label="Ours: Direct-NVMe Dijkstra+PLD (K*=128, eb=20)", color="#1b7837")

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Decode Throughput (tok/s)", fontsize=10, fontweight="bold")
    ax1.set_title("Apples-to-Apples Same-Domain Decode (Qwen3-32B, 4-bit)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(prose_ours, edit_ours_mean) * 1.25)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    for b, lbl in [
        (bars_ngl0[0], f"{prose_ngl0_tg:.3f}"),
        (bars_spec[0], f"{prose_spec_tg:.3f}"),
        (bars_ours[0], f"{prose_ours:.3f}\n({prose_ours / prose_spec_tg:.1f}x)"),
        (bars_spec[1], f"{edit_spec_tg_mean:.3f}"),
        (bars_ours[1], f"{edit_ours_mean:.2f}\n({edit_ours_mean / edit_spec_tg_mean:.1f}x)"),
    ]:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.03, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.text(bars_ngl0[1].get_x() + bars_ngl0[1].get_width() / 2, 0.03, "N/A\n(not run)", ha="center", va="bottom", fontsize=7.5, color="#666666")

    # Right panel: Host Available RAM Floor (MiB) + Page Faults/sec annotated
    cfg_labels = [
        "llama.cpp\nmmap (ngl=0)\n[Prose tg10]",
        "llama.cpp Spec\n0.6B+mmap\n[Prose tg10]",
        "llama.cpp Spec\n0.6B+mmap\n[Edit tg10]",
        "Ours eb=20\nDirect-NVMe\n[9-Prompt Floor]",
    ]
    avail_vals = [
        float(tg10["llamacpp_mmap_ngl0_tg10"]["avail_ram_floor_mib"]),
        float(tg10["llamacpp_spec_06b_mmap_tg10"]["avail_ram_floor_mib"]),
        min(
            float(edit_dio["grounded_edit_tg10"]["d3_p7_json_edit"]["avail_ram_floor_mib"]),
            float(edit_dio["grounded_edit_tg10"]["d3_p9_prose_edit"]["avail_ram_floor_mib"]),
        ),
        float(step3["domain_summaries"]["k128_greedy"]["overall"]["min_avail_ram_floor_mib"]),
    ]
    pf_vals = [
        float(tg10["llamacpp_mmap_ngl0_tg10"]["page_faults_per_sec"]),
        float(tg10["llamacpp_spec_06b_mmap_tg10"]["page_faults_per_sec"]),
        0.5 * (
            float(edit_dio["grounded_edit_tg10"]["d3_p7_json_edit"]["page_faults_per_sec"])
            + float(edit_dio["grounded_edit_tg10"]["d3_p9_prose_edit"]["page_faults_per_sec"])
        ),
        float(step3["domain_summaries"]["k128_greedy"]["overall"]["mean_page_faults_per_sec"]),
    ]
    colors_r = ["#8c96a5", "#d95f02", "#e7298a", "#1b7837"]
    x2 = np.arange(len(cfg_labels))
    bars2 = ax2.bar(x2, avail_vals, 0.55, color=colors_r)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cfg_labels, fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Host Available RAM Floor (MiB)", fontsize=10, fontweight="bold")
    ax2.set_title("OS Co-Residency Health (16 GB Windows 11 Host)", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, max(avail_vals) * 1.24)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    for b, av, pf in zip(bars2, avail_vals, pf_vals):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            av + 80,
            f"{av:.0f} MiB free\n({pf:,.0f} PF/s)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(out_dir / "chart1_llamacpp_vs_direct_nvme.png", dpi=200)
    plt.close(fig)


def make_chart2(results_dir: Path, out_dir: Path) -> None:
    spec32 = json.loads((results_dir / "spec_v3_qwen3_32b.json").read_text(encoding="utf-8"))
    ts32 = json.loads((results_dir / "tree_scale_qwen3_32b.json").read_text(encoding="utf-8"))
    cross = json.loads((results_dir / "crossover_32b.json").read_text(encoding="utf-8"))

    points: dict[int, dict[str, float | None]] = {}
    for r in spec32["batch_scaling"]:
        q = int(r["q_len"])
        points[q] = {
            "sweep_ms": float(r["sweep_ms"]),
            "reserved_mib": float(r["peak_vram_reserved_mib"]),
            "smi_mib": None,
        }
    for r in ts32["compute_knee_part1"]:
        q = int(r["q_len"])
        points[q] = {
            "sweep_ms": float(r["total_sweep_ms"]),
            "reserved_mib": float(r["peak_vram_reserved_mib"]),
            "smi_mib": None,
        }
    for r in cross["rows"]:
        q = int(r["q_len"])
        points[q] = {
            "sweep_ms": float(r["total_sweep_ms"]),
            "reserved_mib": float(r["peak_reserved_mib"]),
            "smi_mib": float(r["smi_vram_peak_mib"]) if r.get("smi_vram_peak_mib") is not None else None,
        }

    qs = sorted(points.keys())
    sweeps = [float(points[q]["sweep_ms"]) for q in qs]
    reserved = [float(points[q]["reserved_mib"]) for q in qs]
    smi_qs = [q for q in qs if points[q]["smi_mib"] is not None]
    smi_vals = [float(points[q]["smi_mib"]) for q in smi_qs]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.2), dpi=200, sharex=False)
    fig.patch.set_facecolor("white")
    x = np.arange(len(qs))

    ax1.plot(x, sweeps, marker="o", linewidth=2.4, color="#2b5c8f", label="Single 64-Layer NVMe Sweep Latency (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(q) for q in qs], fontsize=9.5)
    ax1.set_ylabel("Sweep Latency (ms)", fontsize=10, fontweight="bold")
    ax1.set_title("Qwen3-32B-bnb-4bit Compute-I/O Knee & Streaming Argmax VRAM Scaling", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(5000, 6800)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=9)
    for xi, ms in zip(x, sweeps):
        ax1.text(xi, ms + 85, f"{ms:.0f}", ha="center", va="bottom", fontsize=8)

    ax2.plot(x, reserved, marker="s", linewidth=2.2, color="#1b7837", label="Target PyTorch Peak Reserved VRAM (MiB)")
    smi_x = [qs.index(q) for q in smi_qs]
    ax2.plot(smi_x, smi_vals, marker="^", linewidth=2.2, linestyle="-.", color="#7570b3", label="Target-Only Live nvidia-smi Peak VRAM (MiB)")
    ax2.axhline(2048.0, color="#cb181d", linestyle="--", linewidth=1.8, label="2,048 MiB Ceiling (50% of 4 GB RTX 3050 Ti)")

    ax2.set_xticks(x)
    ax2.set_xticklabels([str(q) for q in qs], fontsize=9.5)
    ax2.set_xlabel("Tree / Speculation Batch Size (q_len tokens)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Peak VRAM (MiB)", fontsize=10, fontweight="bold")
    ax2.set_ylim(400, 2300)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.8)

    for xi, rv in zip(x, reserved):
        ax2.text(xi, rv - 95, f"{rv:.0f}", ha="center", va="top", fontsize=7.8, color="#1b7837")
    for xi, sv in zip(smi_x, smi_vals):
        ax2.text(xi, sv + 55, f"{sv:.0f}", ha="center", va="bottom", fontsize=8, color="#54278f", fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_dir / "chart2_compute_knee_and_vram.png", dpi=200)
    plt.close(fig)


def make_chart3(results_dir: Path, out_dir: Path) -> None:
    step3 = json.loads((results_dir / "path_a_step3_minieval_32b.json").read_text(encoding="utf-8"))
    eb8 = json.loads((results_dir / "path_a_expand8_32b.json").read_text(encoding="utf-8"))

    ns_tok_s = float(step3["no_spec_16_anchor"]["tok_s"])
    domains = ["prose_reasoning", "code_generation", "grounded_editing", "overall"]
    dom_labels = ["Prose / Reasoning\n(3 prompts)", "Code Gen / Refactor\n(3 prompts)", "Grounded Editing\n(3 prompts)", "Overall Mean\n(9 prompts)"]

    y_nospec = [ns_tok_s] * len(domains)
    y_stoch = [float(step3["domain_summaries"]["k128_stochastic_t06"][d]["mean_tok_s"]) for d in domains]
    y_eb20 = [float(step3["domain_summaries"]["k128_greedy"][d]["mean_tok_s"]) for d in domains]
    y_eb8 = [float(eb8["greedy_summary"][d]["mean_tok_s"]) for d in domains]

    fig, ax = plt.subplots(figsize=(12.2, 5.5), dpi=200)
    fig.patch.set_facecolor("white")

    x = np.arange(len(domains))
    w = 0.19
    b1 = ax.bar(x - 1.5 * w, y_nospec, w, label="No-Spec Baseline (Prompt 1 Anchor)", color="#8c96a5")
    b2 = ax.bar(x - 0.5 * w, y_stoch, w, label="K*=128 Stochastic (temp=0.6, eb=20)", color="#7570b3")
    b3 = ax.bar(x + 0.5 * w, y_eb20, w, label="K*=128 Greedy (eb=20)", color="#2b8cbe")
    b4 = ax.bar(x + 1.5 * w, y_eb8, w, label="K*=128 Greedy (eb=8, Depth<=28)", color="#1b7837")

    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Mean Throughput (tok/s)", fontsize=10.5, fontweight="bold")
    ax.set_title("Qwen3-32B 9-Prompt Multi-Domain Mini-Eval (128 tokens/prompt, <45% VRAM)", fontsize=11.5, fontweight="bold")
    ax.set_ylim(0, max(max(y_eb20), max(y_eb8)) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=9)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_dir / "chart3_minieval_domains.png", dpi=200)
    plt.close(fig)


def make_chart4(results_dir: Path, out_dir: Path) -> None:
    d256 = json.loads((results_dir / "path_a_step1_256.json").read_text(encoding="utf-8"))
    prose_adp = d256["suite"]["task_a_prose"]["adaptive_dijkstra_pld"]
    rounds = prose_adp["rounds"]
    sweeps = np.arange(1, len(rounds) + 1)
    verify_ms = [float(r["verify_ms"]) for r in rounds]
    first5 = float(prose_adp["first_5_sweeps_avg_verify_ms"])
    last5 = float(prose_adp["last_5_sweeps_avg_verify_ms"])
    drift_pct = float(prose_adp["verify_drift_pct"])
    wall_s = float(prose_adp["wall_time_s"])
    peak_temp = float(prose_adp["temp_peak_c"])

    fig, ax = plt.subplots(figsize=(11.2, 4.8), dpi=200)
    fig.patch.set_facecolor("white")

    ax.plot(sweeps, verify_ms, marker="o", markersize=4.2, linewidth=1.8, color="#2b5c8f", label="Per-Sweep Verify Time (ms)")
    ax.axhline(first5, color="#1b7837", linestyle="--", linewidth=1.7, label=f"First-5 Sweeps Mean: {first5:.1f} ms")
    ax.axhline(last5, color="#d95f02", linestyle="-.", linewidth=1.7, label=f"Last-5 Sweeps Mean: {last5:.1f} ms (Drift: {drift_pct:+.2f}%)")

    ax.set_xlabel("Verify Sweep Index (50 Sweeps = 256 Generated Tokens)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Verify Time (ms)", fontsize=10, fontweight="bold")
    ax.set_title(
        f"NVMe Direct-I/O Thermal Stability Across {wall_s/60:.1f} Minutes Continuous Streaming (Peak GPU {peak_temp:.0f}°C)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_ylim(min(verify_ms) - 180, max(verify_ms) + 220)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    fig.savefig(out_dir / "chart4_thermal_stability.png", dpi=200)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    results_dir = base_dir / "results"
    out_dir = base_dir / "docs" / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)

    make_chart1(results_dir, out_dir)
    make_chart2(results_dir, out_dir)
    make_chart3(results_dir, out_dir)
    make_chart4(results_dir, out_dir)
    for fn in (
        "chart1_llamacpp_vs_direct_nvme.png",
        "chart2_compute_knee_and_vram.png",
        "chart3_minieval_domains.png",
        "chart4_thermal_stability.png",
    ):
        p = out_dir / fn
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
