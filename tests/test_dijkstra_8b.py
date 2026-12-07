"""Step 3 Unit Test: AdaptiveDijkstraSpec + Multi-Span PLD on Qwen3-8B (K* = 128, 32 tokens)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import gc
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adaptive_dijkstra_spec import (
    AdaptiveBudgetController,
    collect_pld_chains,
    generate_adaptive_dijkstra_spec,
)
from baseline_bench import TelemetryMonitor
from lazy_streamer_v3 import LazyStreamEngineV3


def test_pld_unit() -> None:
    # Synthetic multi-span history test
    hist = [10, 20, 30, 40, 50, 60, 1, 2, 3, 20, 30, 70, 80, 99, 20, 30]
    chains = collect_pld_chains(hist, remaining=20, max_matches=3, max_pld_len=48)
    assert len(chains) == 2
    assert chains[0][0] == 70  # Most recent n=2 match first
    assert chains[1][0] == 40  # Earlier n=2 match with distinct first token

    ctrl = AdaptiveBudgetController(k_star=128)
    nb, pb, ch = ctrl.plan_budgets(hist, remaining=20)
    assert nb + pb == 128 and pb > 0 and len(ch) == 2
    nb0, pb0, ch0 = ctrl.plan_budgets([1, 2, 3, 4], remaining=20)
    assert nb0 == 128 and pb0 == 0 and ch0 == []


def main() -> None:
    test_pld_unit()
    print("[Unit] collect_pld_chains & AdaptiveBudgetController: PASS")

    base_dir = Path(__file__).resolve().parent.parent
    model_8b_dir = base_dir / "models" / "qwen3-8b-bnb-4bit"
    slab_8b_dir = base_dir / "slabs" / "qwen3-8b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    ref_8b_path = base_dir / "results" / "spec_v3_qwen3_8b.json"

    ref_8b = json.loads(ref_8b_path.read_text(encoding="utf-8"))
    golden_32: list[int] = ref_8b["v2_no_spec_ref"]["generated_token_ids"][:32]
    assert len(golden_32) == 32

    tokenizer_8b = AutoTokenizer.from_pretrained(str(model_8b_dir))
    messages = [
        {
            "role": "user",
            "content": "Explain in 3 concise bullet points how virtual memory paging works in modern operating systems.",
        }
    ]
    inputs_8b = tokenizer_8b.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )
    prompt_ids: list[int] = inputs_8b["input_ids"][0].tolist()

    target_engine = LazyStreamEngineV3(
        model_dir=model_8b_dir,
        slab_dir=slab_8b_dir,
        lm_head_chunks=8,
        device="cuda:0",
    )
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), device_map={"": 0}
    )
    draft_model.eval()

    # Short warmup
    _ = generate_adaptive_dijkstra_spec(
        draft_model=draft_model,
        target_engine=target_engine,
        prompt_ids=prompt_ids,
        k_star=128,
        max_new_tokens=4,
        use_pld=True,
    )
    torch.cuda.synchronize(0)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    mon = TelemetryMonitor(interval_s=0.1)
    mon.start()
    t0 = time.perf_counter()
    res = generate_adaptive_dijkstra_spec(
        draft_model=draft_model,
        target_engine=target_engine,
        prompt_ids=prompt_ids,
        k_star=128,
        max_new_tokens=32,
        expand_batch=16,
        branch_top_k=8,
        max_depth=28,
        use_pld=True,
    )
    torch.cuda.synchronize(0)
    wall_s = time.perf_counter() - t0
    mon.stop()
    tel = mon.summarize()

    target_engine.close()

    gen_ids: list[int] = res["generated_token_ids"]
    matches = sum(1 for a, b in zip(gen_ids, golden_32) if a == b)
    decoded = tokenizer_8b.decode(gen_ids, skip_special_tokens=True)

    print(
        f"[8B Unit Test] match={matches}/32 | wall={wall_s:.3f} s | tok/s={32.0 / wall_s:.3f} | "
        f"sweeps={res['total_ssd_sweeps']} | avg_acc={res['avg_accepted_per_sweep_with_bonus']:.2f} | "
        f"max_acc={res['max_single_sweep_accept_with_bonus']} | max_depth={res['max_accepted_depth']} | "
        f"pld_share={res['pld_share_of_accepted_drafts_pct']:.1f}% | "
        f"smi_vram={tel['vram_peak_mib']} MiB | ram_rss={tel['ram_rss_peak_mib']:.2f} MiB"
    )
    print(f"Per-sweep accepted: {res['accepted_per_sweep_dist']}")
    print(f"Decoded 32 tokens:\n{decoded}")

    assert gen_ids == golden_32, (
        f"8B mismatch! got={gen_ids[:10]}... vs golden={golden_32[:10]}..."
    )
    print("UNIT TEST RESULT: PASS (32/32 exact greedy match)")


if __name__ == "__main__":
    main()
