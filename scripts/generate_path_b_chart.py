"""Path B Phase 6 Step 2: Generate Chart 5 (MoE Fan-Out Wall & Dense 32B vs Sparse 30B-A3B)."""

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


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    res_dir = base_dir / "results"
    out_dir = base_dir / "docs" / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "chart5_moe_vs_dense_showdown.png"

    p4 = json.loads((res_dir / "path_b_phase4_ev_ebat.json").read_text(encoding="utf-8"))
    p6 = json.loads((res_dir / "path_b_phase6_final.json").read_text(encoding="utf-8"))
    pa = json.loads((res_dir / "path_a_step3_minieval_32b.json").read_text(encoding="utf-8"))

    # Print exact Phase 6 summary for log verification
    print("=== Phase 6 Final Showdown Summary ===")
    for ck, pmap in p6["showdown"].items():
        for pid, r in pmap.items():
            print(
                f"{ck}|{pid}|tok_s={r['throughput_tok_s']:.4f}|sp={r['speedup_vs_l1_3_nospec']:.2f}x|"
                f"acc={r['avg_accepted_per_sweep_with_bonus']:.2f}|l1={r['l1_hit_rate_pct']:.1f}%|"
                f"cold={r['mean_cold_ssd_experts_per_layer']:.2f}|"
                f"d={r['avg_draft_ms']:.1f}|v={r['avg_verify_ms']:.1f}|"
                f"split={r['pld_sweeps']}/{r['bypass_nospec_sweeps']}/{r['neural_draft_sweeps']}|"
                f"pt={r['pytorch_peak_reserved_mib']:.1f}|smi={r['vram_peak_mib']:.0f}({r['vram_peak_pct_4096']:.2f}%)|"
                f"avail={r['avail_ram_floor_mib']:.1f}|match={r['exact_match']}/{r['max_new_tokens']}"
            )

    domains = ["p1_prose", "p2_code", "p3_edit"]
    domain_labels = ["Prose\n(Page Tables)", "Code\n(LRU Cache)", "JSON Edit\n(Grounded)"]

    # Left Panel: Cracking the MoE SSD Fan-Out Wall (5 configs across Prose, Code, JSON Edit)
    left_series = [
        ("No-Spec (L1=3)", "#7f8c8d", [p4["benchmarks"]["nospec"][d]["throughput_tok_s"] for d in domains]),
        ("Naive Tree-32", "#c0392b", [p4["benchmarks"]["naive_tree32"][d]["throughput_tok_s"] for d in domains]),
        ("EV-EBAT (lam=0.08)", "#e67e22", [p4["benchmarks"]["ev_ebat_008"][d]["throughput_tok_s"] for d in domains]),
        (
            "ChampA Zero-Draft L1=8 + FastPLD",
            "#2980b9",
            [p6["showdown"]["ChampA_ZeroDraft_FastPLD_L1_8_LRU"][d]["throughput_tok_s"] for d in domains],
        ),
        (
            "ChampB ROI-Gated Linear + FastPLD",
            "#1b7837",
            [p6["showdown"]["ChampB_ROI_Gated_Linear_PLD_LRU"][d]["throughput_tok_s"] for d in domains],
        ),
    ]

    # Right Panel: Dense 32B (Path A K*=128 Greedy) vs Sparse 30B-A3B (ChampA & ChampB)
    pa_doms = ["prose_reasoning", "code_generation", "grounded_editing"]
    pa_k128 = pa["domain_summaries"]["k128_greedy"]

    dense_vals = [float(pa_k128[pd]["mean_tok_s"]) for pd in pa_doms]
    dense_vram = [float(pa_k128[pd]["peak_vram_pct_4096"]) for pd in pa_doms]
    dense_ram_gib = [float(pa_k128[pd]["min_avail_ram_floor_mib"]) / 1024.0 for pd in pa_doms]

    ca_vals = [float(p6["showdown"]["ChampA_ZeroDraft_FastPLD_L1_8_LRU"][d]["throughput_tok_s"]) for d in domains]
    ca_vram = [float(p6["showdown"]["ChampA_ZeroDraft_FastPLD_L1_8_LRU"][d]["vram_peak_pct_4096"]) for d in domains]
    ca_ram_gib = [float(p6["showdown"]["ChampA_ZeroDraft_FastPLD_L1_8_LRU"][d]["avail_ram_floor_mib"]) / 1024.0 for d in domains]

    cb_vals = [float(p6["showdown"]["ChampB_ROI_Gated_Linear_PLD_LRU"][d]["throughput_tok_s"]) for d in domains]
    cb_vram = [float(p6["showdown"]["ChampB_ROI_Gated_Linear_PLD_LRU"][d]["vram_peak_pct_4096"]) for d in domains]
    cb_ram_gib = [float(p6["showdown"]["ChampB_ROI_Gated_Linear_PLD_LRU"][d]["avail_ram_floor_mib"]) / 1024.0 for d in domains]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 6.4), dpi=200)
    fig.patch.set_facecolor("white")

    # Render Left Panel
    x1 = np.arange(len(domains))
    w1 = 0.165
    offsets1 = np.linspace(-2 * w1, 2 * w1, len(left_series))
    nospec_vals = left_series[0][2]

    for s_idx, ((label, color, vals), off) in enumerate(zip(left_series, offsets1)):
        bars = ax1.bar(x1 + off, vals, w1, label=label, color=color, edgecolor="white", linewidth=0.6)
        for i, b in enumerate(bars):
            h = b.get_height()
            sp = h / nospec_vals[i]
            txt = f"{h:.2f}\n({sp:.2f}x)" if label != "No-Spec (L1=3)" else f"{h:.2f}"
            y_pad = 0.14 if (i == 1 and s_idx == 2) else 0.04
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                h + y_pad,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                color="#1f2933",
            )

    ax1.annotate(
        "0.72x Prose\nFan-Out Cliff",
        xy=(x1[0] + offsets1[1], left_series[1][2][0]),
        xytext=(x1[0] - 0.10, 2.25),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color="#c0392b",
        arrowprops={"arrowstyle": "->", "color": "#c0392b", "lw": 1.2},
    )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(domain_labels, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Decode Throughput (tok/s)", fontsize=10, fontweight="bold")
    ax1.set_title("Cracking the MoE SSD Fan-Out Wall (Qwen3-30B-A3B, 4-bit)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 3.05)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Render Right Panel
    x2 = np.arange(len(domains))
    w2 = 0.27
    right_series = [
        ("Dense 32B (Path A K*=128 Greedy)", "#5e3c99", dense_vals, dense_vram, dense_ram_gib),
        ("Sparse 30B ChampA (0-Draft L1=8+PLD)", "#2980b9", ca_vals, ca_vram, ca_ram_gib),
        ("Sparse 30B ChampB (ROI-Gated+PLD)", "#1b7837", cb_vals, cb_vram, cb_ram_gib),
    ]
    offsets2 = [-w2, 0.0, w2]
    for s_idx, ((label, color, vals, vrams, rams), off) in enumerate(zip(right_series, offsets2)):
        bars = ax2.bar(x2 + off, vals, w2, label=label, color=color, edgecolor="white", linewidth=0.7)
        for i, (b, v, vr, rm) in enumerate(zip(bars, vals, vrams, rams)):
            y_pad = 0.22 if (i == 2 and s_idx == 2) else 0.04
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                v + y_pad,
                f"{v:.2f} t/s\n{vr:.1f}% VR\n{rm:.1f}G",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color="#1f2933",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Technical Prose", "Code Generation", "Grounded Edit"], fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Decode Throughput (tok/s)", fontsize=10, fontweight="bold")
    ax2.set_title("Dense 32B (Path A) vs. Sparse 30B-A3B (Path B)\nStrictly < 50% VRAM on 4 GB RTX 3050 Ti", fontsize=10.8, fontweight="bold")
    ax2.set_ylim(0, 3.15)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


if __name__ == "__main__":
    main()
