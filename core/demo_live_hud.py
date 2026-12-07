"""Live Recording CLI Demo with Inline VRAM / Host RAM / Page-Fault HUD."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import os
from pathlib import Path
import subprocess
import time

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adaptive_dijkstra_spec import generate_adaptive_dijkstra_spec
from lazy_streamer_v3 import LazyStreamEngineV3


def query_vram_mib() -> float:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return float(res.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Direct-NVMe Qwen3-32B Live Speculative Streaming Demo with Telemetry HUD"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "Explain how multi-level page tables and TLBs work together in modern CPUs, "
            "and why huge pages reduce TLB misses."
        ),
    )
    parser.add_argument("--mode", choices=["greedy", "stochastic"], default="greedy")
    parser.add_argument("--temp", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--k-star", type=int, default=128)
    parser.add_argument("--expand-batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    temp = 0.0 if args.mode == "greedy" else float(args.temp)
    base_dir = Path(__file__).resolve().parent.parent
    model_32b_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"
    slab_32b_dir = base_dir / "slabs" / "qwen3-32b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"

    print(
        f"Loading Qwen3-32B (Direct-NVMe Slabs) + Qwen3-0.6B Draft | "
        f"mode={args.mode} (temp={temp}) | K*={args.k_star} | expand_batch={args.expand_batch}"
    )
    tokenizer_32b = AutoTokenizer.from_pretrained(str(model_32b_dir))
    target_engine = LazyStreamEngineV3(
        model_dir=model_32b_dir,
        slab_dir=slab_32b_dir,
        lm_head_chunks=10,
        device="cuda:0",
        ram_cache_layers=0,
    )
    draft_model = AutoModelForCausalLM.from_pretrained(str(draft_dir), device_map={"": 0})
    draft_model.eval()

    prompt_ids: list[int] = tokenizer_32b.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )["input_ids"][0].tolist()

    proc = psutil.Process(os.getpid())
    state = {
        "printed_chars": 0,
        "t_start": time.perf_counter(),
        "prev_t": time.perf_counter(),
        "prev_faults": int(getattr(proc.memory_info(), "num_page_faults", 0)),
    }

    print(f"\n=== Prompt ({len(prompt_ids)} tokens) ===\n{args.prompt}\n\n=== Live Output ===")

    def on_sweep(sweep_idx: int, new_toks: list[int], all_toks: list[int], step_ms: float) -> None:
        now = time.perf_counter()
        full_text = tokenizer_32b.decode(all_toks, skip_special_tokens=True)
        delta_text = full_text[state["printed_chars"] :]
        state["printed_chars"] = len(full_text)

        mi = proc.memory_info()
        cur_faults = int(getattr(mi, "num_page_faults", 0))
        dt = max(1e-6, now - state["prev_t"])
        pf_s = max(0.0, (cur_faults - state["prev_faults"]) / dt)
        state["prev_t"] = now
        state["prev_faults"] = cur_faults

        vram_mib = query_vram_mib()
        vram_pct = vram_mib / 4096.0 * 100.0
        avail_gib = psutil.virtual_memory().available / (1024 ** 3)
        inst_tok_s = len(new_toks) / max(1e-3, step_ms / 1000.0)
        tag = "Prefill" if sweep_idx == 0 else f"Sweep {sweep_idx}"
        print(delta_text, end="", flush=True)
        print(
            f"\n[{tag} | +{len(new_toks)} tok | {inst_tok_s:.2f} tok/s | "
            f"VRAM: {vram_mib:.0f} MiB ({vram_pct:.1f}%) | "
            f"Host Free RAM: {avail_gib:.2f} GiB | Page Faults: {pf_s:.0f}/s]",
            flush=True,
        )

    t0 = time.perf_counter()
    res = generate_adaptive_dijkstra_spec(
        draft_model=draft_model,
        target_engine=target_engine,
        prompt_ids=prompt_ids,
        k_star=args.k_star,
        max_new_tokens=args.max_tokens,
        expand_batch=args.expand_batch,
        branch_top_k=8,
        max_depth=28,
        use_pld=True,
        temperature=temp,
        seed=args.seed,
        device="cuda:0",
        on_sweep=on_sweep,
    )
    torch.cuda.synchronize(0)
    wall_s = time.perf_counter() - t0
    target_engine.close()

    n_gen = len(res["generated_token_ids"])
    print(
        f"\n=== Summary: {n_gen} tok in {wall_s:.2f}s ({n_gen / wall_s:.3f} tok/s) | "
        f"SSD Sweeps: {res['total_ssd_sweeps']} | Avg Acc: {res['avg_accepted_per_sweep_with_bonus']:.2f} | "
        f"Max Acc: {res['max_single_sweep_accept_with_bonus']} | PLD Share: {res['pld_share_of_accepted_drafts_pct']:.1f}% ==="
    )


if __name__ == "__main__":
    main()
