"""Path B Phase 6: Final MoE Architecture Lock Showdown (Zero-Draft L1=8+PLD vs ROI-Gated Linear+PLD)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import gc
import json
import os
from pathlib import Path
import statistics
import time
import traceback
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from bench_llamacpp_32b import CoResidencyMonitor
from bench_moe_phase3 import match_stats
from bench_moe_phase5 import run_linear_k8_no_shed, run_no_spec
from lazy_moe_engine import LazyMoEEngine
from test_tree_attn import compact_cache


def collect_pld_chains_p6(
    history: list[int],
    remaining: int,
    max_matches: int = 1,
    max_cont_len: int = 20,
    min_cont_len: int = 5,
) -> list[tuple[int, list[int]]]:
    """Tightened ~0.1 ms PLD scan requiring n >= 4 (6, 5, 4) and len >= 5."""
    if remaining <= min_cont_len or len(history) < 5:
        return []
    cont_cap = min(max_cont_len, remaining - 1)
    if cont_cap < min_cont_len:
        return []
    hist_prefix = history[:-1]
    chains: list[tuple[int, list[int]]] = []
    seen_first: set[int] = set()

    for n in (6, 5, 4):
        if len(history) < n + 1:
            continue
        needle = history[-n:]
        for pos in range(len(hist_prefix) - 1, n - 2, -1):
            if history[pos - n + 1 : pos + 1] == needle:
                cont = history[pos + 1 : pos + 1 + cont_cap]
                if len(cont) < min_cont_len:
                    continue
                f_tok = int(cont[0])
                if f_tok in seen_first:
                    continue
                seen_first.add(f_tok)
                chains.append((n, cont))
                if len(chains) >= max_matches:
                    return chains
    return chains


def _run_monitored(fn: Any) -> tuple[dict[str, Any], float, dict[str, Any], float, float]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    mon = CoResidencyMonitor(target_pid=os.getpid(), interval_s=0.2)
    mon.start()
    t0 = time.perf_counter()
    res = fn()
    torch.cuda.synchronize(0)
    wall_s = time.perf_counter() - t0
    mon.stop()
    tel = mon.summarize(wall_s)
    pt_reserved_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)
    pt_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
    return res, wall_s, tel, pt_reserved_mib, pt_alloc_mib


def _summarize_sweeps(
    engine: LazyMoEEngine,
    generated: list[int],
    prefill_ms: float,
    rounds: list[dict[str, Any]],
    include_prefill_sweep: bool = False,
) -> dict[str, Any]:
    n_r = len(rounds)
    tot_l1 = sum(int(r["l1_hits"]) for r in rounds)
    tot_l2 = sum(int(r["l2_hits"]) for r in rounds)
    tot_cold = sum(int(r["ssd_cold_reads"]) for r in rounds)
    tot_acc = tot_l1 + tot_l2 + tot_cold
    return {
        "generated_token_ids": generated,
        "prefill_ms": prefill_ms,
        "verify_sweeps": n_r,
        "total_ssd_sweeps": n_r if include_prefill_sweep else 1 + n_r,
        "avg_accepted_per_sweep_with_bonus": sum(int(r["tokens_emitted"]) for r in rounds) / n_r,
        "mean_cold_ssd_experts_per_layer": tot_cold / (engine.num_hidden_layers * n_r),
        "l1_hit_rate_pct": (tot_l1 / tot_acc * 100.0) if tot_acc else 0.0,
        "l2_hit_rate_pct": (tot_l2 / tot_acc * 100.0) if tot_acc else 0.0,
        "ssd_mib_per_sweep": sum(float(r["ssd_mib_read"]) for r in rounds) / n_r,
        "avg_draft_ms": statistics.mean(float(r["draft_ms"]) for r in rounds),
        "avg_verify_ms": statistics.mean(float(r["verify_ms"]) for r in rounds),
    }


@torch.no_grad()
def run_champ_a_fast_pld(
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    max_new_tokens: int,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """ChampA_ZeroDraft_FastPLD_L1_8_LRU: 0.1 ms PLD (n>=4, len>=5, max_len=20) or 1-token No-Spec."""
    prompt_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    target_cache = DynamicCache()
    t_pre0 = time.perf_counter()
    first_t, _ = engine.forward_tokens(
        prompt_t, target_cache, return_all_logits=False, return_argmax_only=True
    )
    first_tok = int(first_t[0, 0].item())
    torch.cuda.synchronize(0)
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    generated = [first_tok]
    cur_tok = first_tok
    rounds: list[dict[str, Any]] = []
    pld_sweeps = 0
    bypass_sweeps = 0

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        remaining = max_new_tokens - len(generated)

        t_d0 = time.perf_counter()
        chains = collect_pld_chains_p6(
            history=prompt_ids + generated,
            remaining=remaining,
            max_matches=1,
            max_cont_len=20,
            min_cont_len=5,
        )
        valid_chain = chains[0][1] if chains else None
        draft_ms = (time.perf_counter() - t_d0) * 1000.0

        t_v0 = time.perf_counter()
        if valid_chain is None:
            bypass_sweeps += 1
            nxt, info = engine.forward_tokens(
                torch.tensor([[cur_tok]], device=device, dtype=torch.long),
                target_cache,
                return_all_logits=False,
                return_argmax_only=True,
            )
            verify_ms = (time.perf_counter() - t_v0) * 1000.0
            bonus_tok = int(nxt[0, 0].item())
            generated.append(bonus_tok)
            cur_tok = bonus_tok
            rounds.append(
                {
                    "tokens_emitted": 1,
                    "draft_ms": draft_ms,
                    "verify_ms": verify_ms,
                    **info,
                }
            )
        else:
            pld_sweeps += 1
            seq = [cur_tok] + valid_chain
            t_preds_t, info = engine.forward_tokens(
                torch.tensor([seq], device=device, dtype=torch.long),
                target_cache,
                return_all_logits=True,
                return_argmax_only=True,
            )
            verify_ms = (time.perf_counter() - t_v0) * 1000.0
            t_preds = t_preds_t[0].tolist()
            n_acc = 0
            for j in range(len(valid_chain)):
                if int(t_preds[j]) == seq[j + 1]:
                    n_acc += 1
                else:
                    break
            bonus_tok = int(t_preds[n_acc])
            accepted_nodes = list(range(n_acc + 1))
            emitted = seq[1 : 1 + n_acc] + [bonus_tok]
            tokens_emitted = min(len(emitted), remaining)
            generated.extend(emitted[:tokens_emitted])
            cur_tok = bonus_tok

            if len(generated) < max_new_tokens:
                compact_cache(target_cache, old_len, accepted_nodes)
                assert target_cache.get_seq_length() == old_len + len(accepted_nodes)

            rounds.append(
                {
                    "tokens_emitted": tokens_emitted,
                    "draft_ms": draft_ms,
                    "verify_ms": verify_ms,
                    **info,
                }
            )

    del target_cache
    res = _summarize_sweeps(engine, generated, prefill_ms, rounds)
    res["pld_sweeps"] = pld_sweeps
    res["bypass_nospec_sweeps"] = bypass_sweeps
    res["neural_draft_sweeps"] = 0
    res["avg_draft_k"] = 0.0
    return res


@torch.no_grad()
def run_champ_b_roi_gated_linear_pld(
    draft_model: AutoModelForCausalLM,
    engine: LazyMoEEngine,
    prompt_ids: list[int],
    max_new_tokens: int,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """ChampB_ROI_Gated_Linear_PLD_LRU: Tightened PLD (n>=4, len>=5) + Pre-Sweep Online Breakeven."""
    prompt_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    target_cache = DynamicCache()
    draft_cache = DynamicCache()

    t_pre0 = time.perf_counter()
    first_t, _ = engine.forward_tokens(
        prompt_t, target_cache, return_all_logits=False, return_argmax_only=True
    )
    first_tok = int(first_t[0, 0].item())
    draft_model(input_ids=prompt_t, past_key_values=draft_cache, use_cache=True)
    torch.cuda.synchronize(0)
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    generated = [first_tok]
    cur_tok = first_tok
    unsynced_tokens: list[int] = []
    ema_acc = 4.5
    bypass_left = 0

    pld_sweeps = 0
    bypass_nospec_sweeps = 0
    neural_draft_sweeps = 0
    neural_k_list: list[int] = []
    rounds: list[dict[str, Any]] = []

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        assert draft_cache.get_seq_length() + len(unsynced_tokens) == old_len
        remaining = max_new_tokens - len(generated)

        # Rule 1: 0.1 ms Zero-Draft PLD Fast-Path (n >= 4, len >= 5)
        t_d0 = time.perf_counter()
        pld_chains = collect_pld_chains_p6(
            history=prompt_ids + generated,
            remaining=remaining,
            max_matches=1,
            max_cont_len=20,
            min_cont_len=5,
        )
        valid_pld = pld_chains[0][1] if pld_chains else None

        if valid_pld is not None:
            draft_ms = (time.perf_counter() - t_d0) * 1000.0
            pld_sweeps += 1
            seq = [cur_tok] + valid_pld

            t_v0 = time.perf_counter()
            t_preds_t, info = engine.forward_tokens(
                torch.tensor([seq], device=device, dtype=torch.long),
                target_cache,
                return_all_logits=True,
                return_argmax_only=True,
            )
            verify_ms = (time.perf_counter() - t_v0) * 1000.0
            t_preds = t_preds_t[0].tolist()

            n_acc = 0
            for j in range(len(valid_pld)):
                if int(t_preds[j]) == seq[j + 1]:
                    n_acc += 1
                else:
                    break
            bonus_tok = int(t_preds[n_acc])
            accepted_nodes = list(range(n_acc + 1))
            emitted = seq[1 : 1 + n_acc] + [bonus_tok]
            tokens_emitted = min(len(emitted), remaining)
            generated.extend(emitted[:tokens_emitted])
            cur_tok = bonus_tok

            if len(generated) < max_new_tokens:
                compact_cache(target_cache, old_len, accepted_nodes)
                unsynced_tokens.extend(seq[: n_acc + 1])
                assert target_cache.get_seq_length() == old_len + len(accepted_nodes)
                assert (
                    draft_cache.get_seq_length() + len(unsynced_tokens)
                    == target_cache.get_seq_length()
                )

            rounds.append(
                {
                    "tokens_emitted": tokens_emitted,
                    "draft_ms": draft_ms,
                    "verify_ms": verify_ms,
                    **info,
                }
            )
            continue

        # Rule 2: Pre-Sweep Online Breakeven Bypass
        if bypass_left > 0 or remaining == 1:
            draft_ms = (time.perf_counter() - t_d0) * 1000.0
            if bypass_left > 0:
                bypass_left -= 1
            bypass_nospec_sweeps += 1

            t_v0 = time.perf_counter()
            nxt, info = engine.forward_tokens(
                torch.tensor([[cur_tok]], device=device, dtype=torch.long),
                target_cache,
                return_all_logits=False,
                return_argmax_only=True,
            )
            verify_ms = (time.perf_counter() - t_v0) * 1000.0
            bonus_tok = int(nxt[0, 0].item())
            generated.append(bonus_tok)
            if len(generated) < max_new_tokens:
                unsynced_tokens.append(cur_tok)
            cur_tok = bonus_tok

            rounds.append(
                {
                    "tokens_emitted": 1,
                    "draft_ms": draft_ms,
                    "verify_ms": verify_ms,
                    **info,
                }
            )
            continue

        # Rule 3: Confidence-Extended Linear Drafting (K = 2..10)
        neural_draft_sweeps += 1
        torch.cuda.synchronize(0)
        if unsynced_tokens:
            draft_model(
                input_ids=torch.tensor([unsynced_tokens], device=device, dtype=torch.long),
                past_key_values=draft_cache,
                use_cache=True,
            )
            unsynced_tokens.clear()
        assert draft_cache.get_seq_length() == old_len

        max_k = min(10, max(1, remaining - 1))
        draft_seq = [cur_tok]
        d_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
        cum_p = 1.0
        for step in range(1, max_k + 1):
            d_out = draft_model(input_ids=d_in, past_key_values=draft_cache, use_cache=True)
            probs = torch.softmax(d_out.logits[0, -1].float(), dim=-1)
            p_step_t, nxt_t = probs.max(dim=-1)
            p_step = float(p_step_t.item())
            nxt_d = int(nxt_t.item())
            cum_p *= p_step
            draft_seq.append(nxt_d)
            d_in = torch.tensor([[nxt_d]], device=device, dtype=torch.long)
            if step == 2 and cum_p < 0.30:
                break
            if step >= 3 and (p_step < 0.45 or cum_p < 0.12):
                break
        k_used = len(draft_seq) - 1
        neural_k_list.append(k_used)
        torch.cuda.synchronize(0)
        draft_ms = (time.perf_counter() - t_d0) * 1000.0

        t_v0 = time.perf_counter()
        t_preds_t, info = engine.forward_tokens(
            torch.tensor([draft_seq], device=device, dtype=torch.long),
            target_cache,
            return_all_logits=True,
            return_argmax_only=True,
        )
        t_preds = t_preds_t[0].tolist()
        verify_ms = (time.perf_counter() - t_v0) * 1000.0

        n_acc = 0
        for j in range(k_used):
            if int(t_preds[j]) == draft_seq[j + 1]:
                n_acc += 1
            else:
                break
        bonus_tok = int(t_preds[n_acc])
        accepted_nodes = list(range(n_acc + 1))
        emitted = draft_seq[1 : 1 + n_acc] + [bonus_tok]
        tokens_emitted = min(len(emitted), remaining)
        generated.extend(emitted[:tokens_emitted])
        cur_tok = bonus_tok

        if len(generated) < max_new_tokens:
            compact_cache(target_cache, old_len, accepted_nodes)
            keep_d = min(n_acc + 1, k_used)
            compact_cache(draft_cache, old_len, list(range(keep_d)))
            if keep_d < n_acc + 1:
                draft_model(
                    input_ids=torch.tensor(
                        [[draft_seq[k_used]]], device=device, dtype=torch.long
                    ),
                    past_key_values=draft_cache,
                    use_cache=True,
                )
            assert target_cache.get_seq_length() == old_len + len(accepted_nodes)
            assert draft_cache.get_seq_length() == old_len + len(accepted_nodes)

        ema_acc = 0.65 * ema_acc + 0.35 * tokens_emitted
        if ema_acc < 3.6:
            bypass_left = 6

        rounds.append(
            {
                "tokens_emitted": tokens_emitted,
                "draft_ms": draft_ms,
                "verify_ms": verify_ms,
                **info,
            }
        )

    del target_cache, draft_cache
    res = _summarize_sweeps(engine, generated, prefill_ms, rounds)
    res["pld_sweeps"] = pld_sweeps
    res["bypass_nospec_sweeps"] = bypass_nospec_sweeps
    res["neural_draft_sweeps"] = neural_draft_sweeps
    res["avg_draft_k"] = statistics.mean(neural_k_list) if neural_k_list else 0.0
    res["final_ema_acc"] = ema_acc
    return res


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "models" / "qwen3-30b-a3b-bnb-4bit"
    slab_dir = base_dir / "slabs" / "qwen3-30b-a3b"
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    phase4_path = base_dir / "results" / "path_b_phase4_ev_ebat.json"
    out_path = base_dir / "results" / "path_b_phase6_final.json"
    device = "cuda:0"

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    prompts = [
        {
            "id": "p1_prose",
            "label": "P1: Prose (64)",
            "max_new_tokens": 64,
            "prompt": (
                "Explain how multi-level page tables and TLBs work together in modern CPUs, "
                "and why huge pages reduce TLB misses."
            ),
        },
        {
            "id": "p2_code",
            "label": "P2: Code (64)",
            "max_new_tokens": 64,
            "prompt": (
                "Write a clean, well-typed Python implementation of an LRU cache with O(1) get "
                "and put using a doubly linked list and hash map. Output ONLY the Python code."
            ),
        },
        {
            "id": "p3_edit",
            "label": "P3: JSON Edit (64)",
            "max_new_tokens": 64,
            "prompt": (
                "Update ONLY port to 9090 and max_connections to 512 in this JSON config, "
                "keeping every other field identical. Output ONLY the JSON:\n\n"
                '{"service": "edge-router", "host": "0.0.0.0", "port": 8080, '
                '"tls_enabled": true, "max_connections": 128, "idle_timeout_sec": 45, "log_level": "info"}'
            ),
        },
        {
            "id": "p4_code_refactor",
            "label": "P4: Code Refactor (128)",
            "max_new_tokens": 128,
            "prompt": (
                "Refactor the Python module below to add full type annotations, input "
                "validation, explicit error messages, and clean docstrings while preserving "
                "all function names, parameter names, and dictionary keys. Output ONLY the "
                "refactored Python code inside a single ```python code block with no preamble:\n\n"
                "```python\n"
                "def normalize_readings(sensor_readings, scale_factor=1.0, offset=0.0):\n"
                "    results = []\n"
                "    for reading in sensor_readings:\n"
                "        adjusted = (reading * scale_factor) + offset\n"
                "        results.append(adjusted)\n"
                "    return results\n\n"
                "def summarize_readings(sensor_readings, scale_factor=1.0, offset=0.0):\n"
                "    normalized = normalize_readings(sensor_readings, scale_factor, offset)\n"
                "    total = sum(normalized)\n"
                "    count = len(normalized)\n"
                "    return {\n"
                "        'count': count,\n"
                "        'mean': total / count,\n"
                "        'min': min(normalized),\n"
                "        'max': max(normalized),\n"
                "    }\n"
                "```"
            ),
        },
    ]
    for p in prompts:
        p["prompt_ids"] = tok.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )["input_ids"][0].tolist()

    p4_data = json.loads(phase4_path.read_text(encoding="utf-8"))
    l1_3_nospec_tok_s: dict[str, float] = {
        pid: float(p4_data["benchmarks"]["nospec"][pid]["throughput_tok_s"])
        for pid in ("p1_prose", "p2_code", "p3_edit")
    }

    # Measure L1=3 LRU No-Spec baseline for P4 BEFORE running ChampA/ChampB so speedups have zero NaNs
    print("=== Baseline Calibration: L1=3 LRU No-Spec on P4 (128 tokens) ===")
    eng_ref = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=8,
        vram_slots_per_layer=3,
        ram_slots_per_layer=0,
        cache_policy="lru",
        device=device,
    )
    wc = DynamicCache()
    eng_ref.forward_tokens(
        torch.tensor([prompts[0]["prompt_ids"][:8]], device=device, dtype=torch.long),
        wc,
        return_all_logits=False,
        return_argmax_only=True,
    )
    del wc
    eng_ref.reset_cache()
    p4_prompt = prompts[3]
    res_p4, w_p4, tel_p4, pt_res_p4, pt_alloc_p4 = _run_monitored(
        lambda: run_no_spec(eng_ref, p4_prompt["prompt_ids"], p4_prompt["max_new_tokens"], device)  # type: ignore[arg-type]
    )
    p4_l1_3_tok_s = 128.0 / w_p4
    l1_3_nospec_tok_s["p4_code_refactor"] = p4_l1_3_tok_s
    print(
        f"  [L1=3_NoSpec_LRU | p4_code_refactor] tok/s={p4_l1_3_tok_s:.4f} | "
        f"L1={res_p4['l1_hit_rate_pct']:.1f}% | cold_e/L={res_p4['mean_cold_ssd_experts_per_layer']:.2f} | "
        f"pt_res={pt_res_p4:.1f} MiB | smi={tel_p4['vram_peak_mib']:.0f} MiB"
    )
    eng_ref.close()
    del eng_ref
    gc.collect()
    torch.cuda.empty_cache()

    results: dict[str, dict[str, Any]] = {}
    ref_ids: dict[str, list[int]] = {}

    def _record_and_print(
        cfg_key: str,
        p: dict[str, Any],
        res: dict[str, Any],
        wall_s: float,
        tel: dict[str, Any],
        pt_reserved_mib: float,
        pt_alloc_mib: float,
        is_ref: bool = False,
    ) -> None:
        pid = str(p["id"])
        max_toks = int(p["max_new_tokens"])
        tok_s = max_toks / wall_s
        gen_ids = res["generated_token_ids"]
        if is_ref:
            ref_ids[pid] = gen_ids
        pref_m, ex_m = match_stats(gen_ids, ref_ids[pid])
        base_s = l1_3_nospec_tok_s[pid]
        speedup = tok_s / base_s
        assert pt_reserved_mib < 1750.0, (
            f"PyTorch peak reserved >= 1750 MiB: {pt_reserved_mib:.1f}"
        )
        under_50pct = bool(tel["vram_peak_mib"] < 2048.0)
        if not under_50pct:
            print(
                f"  [WARN] Global nvidia-smi VRAM reached {tel['vram_peak_mib']:.0f} MiB "
                f"(>= 2048 MiB) during {cfg_key} | {pid} (PyTorch reserved={pt_reserved_mib:.1f} MiB)"
            )

        results.setdefault(cfg_key, {})[pid] = {
            "max_new_tokens": max_toks,
            "wall_time_s": wall_s,
            "throughput_tok_s": tok_s,
            "speedup_vs_l1_3_nospec": speedup,
            "prefix_match": pref_m,
            "exact_match": ex_m,
            "pytorch_peak_reserved_mib": pt_reserved_mib,
            "pytorch_peak_alloc_mib": pt_alloc_mib,
            "under_50pct_global_vram": under_50pct,
            "decoded_text": tok.decode(gen_ids, skip_special_tokens=True),
            **tel,
            **res,
        }
        split_str = (
            f"{res.get('pld_sweeps', 0)}/{res.get('bypass_nospec_sweeps', 0)}/{res.get('neural_draft_sweeps', 0)}"
        )
        print(
            f"  [{cfg_key} | {pid}] match={ex_m}/{max_toks} | tok/s={tok_s:.4f} ({speedup:.2f}x) | "
            f"acc={res['avg_accepted_per_sweep_with_bonus']:.2f} | L1={res['l1_hit_rate_pct']:.1f}% | "
            f"cold_e/L={res['mean_cold_ssd_experts_per_layer']:.2f} | split={split_str} | "
            f"d={res['avg_draft_ms']:.1f}ms v={res['avg_verify_ms']:.1f}ms | "
            f"pt_res={pt_reserved_mib:.0f} MiB | smi={tel['vram_peak_mib']:.0f} MiB ({tel['vram_peak_pct_4096']:.2f}%) | "
            f"avail={tel['avail_ram_floor_mib']:.0f} MiB"
        )

    # ================= CHAMPION A: Zero-Draft L1=8/layer LRU =================
    print("\n=== Champion A: Zero-Draft Co-Resident Engine (L1=8/layer LRU, lm_head_chunks=8, L2=0) ===")
    eng_a = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=8,
        vram_slots_per_layer=8,
        ram_slots_per_layer=0,
        cache_policy="lru",
        device=device,
    )
    wc = DynamicCache()
    eng_a.forward_tokens(
        torch.tensor([prompts[0]["prompt_ids"][:8]], device=device, dtype=torch.long),
        wc,
        return_all_logits=False,
        return_argmax_only=True,
    )
    del wc

    print("\n--- 1. ChampA_NoSpec_L1_8_LRU ---")
    for p in prompts:
        eng_a.reset_cache()
        res, w, tel, pt_res, pt_alloc = _run_monitored(
            lambda pr=p: run_no_spec(eng_a, pr["prompt_ids"], pr["max_new_tokens"], device)  # type: ignore[misc]
        )
        res["pld_sweeps"] = 0
        res["bypass_nospec_sweeps"] = int(res["verify_sweeps"])
        res["neural_draft_sweeps"] = 0
        res["avg_draft_k"] = 0.0
        _record_and_print("ChampA_NoSpec_L1_8_LRU", p, res, w, tel, pt_res, pt_alloc, is_ref=True)

    print("\n--- 2. ChampA_ZeroDraft_FastPLD_L1_8_LRU (n>=4, len>=5) ---")
    for p in prompts:
        eng_a.reset_cache()
        res, w, tel, pt_res, pt_alloc = _run_monitored(
            lambda pr=p: run_champ_a_fast_pld(eng_a, pr["prompt_ids"], pr["max_new_tokens"], device)  # type: ignore[misc]
        )
        _record_and_print("ChampA_ZeroDraft_FastPLD_L1_8_LRU", p, res, w, tel, pt_res, pt_alloc)

    eng_a.close()
    del eng_a
    gc.collect()
    torch.cuda.empty_cache()

    # ================= CHAMPION B: L1=2/layer LRU + Qwen3-0.6B =================
    print("\n=== Champion B: L1=2/layer LRU (lm_head_chunks=8) + Qwen3-0.6B ===")
    eng_b = LazyMoEEngine(
        model_dir=model_dir,
        slab_dir=slab_dir,
        lm_head_chunks=8,
        vram_slots_per_layer=2,
        ram_slots_per_layer=0,
        cache_policy="lru",
        device=device,
    )
    draft_model = AutoModelForCausalLM.from_pretrained(
        str(draft_dir), dtype=torch.bfloat16, device_map="cuda:0"
    )
    draft_model.eval()
    wc = DynamicCache()
    eng_b.forward_tokens(
        torch.tensor([prompts[0]["prompt_ids"][:8]], device=device, dtype=torch.long),
        wc,
        return_all_logits=False,
        return_argmax_only=True,
    )
    del wc

    print("\n--- 3. ChampB_Linear_K8_LRU (L1=2) ---")
    for p in prompts:
        eng_b.reset_cache()
        res, w, tel, pt_res, pt_alloc = _run_monitored(
            lambda pr=p: run_linear_k8_no_shed(
                draft_model, eng_b, pr["prompt_ids"], pr["max_new_tokens"], device  # type: ignore[arg-type]
            )
        )
        res["pld_sweeps"] = 0
        res["bypass_nospec_sweeps"] = 0
        res["neural_draft_sweeps"] = int(res["verify_sweeps"])
        res["avg_draft_k"] = 8.0
        _record_and_print("ChampB_Linear_K8_LRU", p, res, w, tel, pt_res, pt_alloc)

    print("\n--- 4. ChampB_ROI_Gated_Linear_PLD_LRU (L1=2, n>=4, len>=5) ---")
    for p in prompts:
        eng_b.reset_cache()
        res, w, tel, pt_res, pt_alloc = _run_monitored(
            lambda pr=p: run_champ_b_roi_gated_linear_pld(
                draft_model, eng_b, pr["prompt_ids"], pr["max_new_tokens"], device  # type: ignore[arg-type]
            )
        )
        _record_and_print("ChampB_ROI_Gated_Linear_PLD_LRU", p, res, w, tel, pt_res, pt_alloc)

    payload = {
        "l1_3_nospec_baselines": l1_3_nospec_tok_s,
        "l1_3_p4_details": {
            "throughput_tok_s": p4_l1_3_tok_s,
            "l1_hit_rate_pct": res_p4["l1_hit_rate_pct"],
            "mean_cold_ssd_experts_per_layer": res_p4["mean_cold_ssd_experts_per_layer"],
            "ssd_mib_per_sweep": res_p4["ssd_mib_per_sweep"],
            "avg_verify_ms": res_p4["avg_verify_ms"],
            "pytorch_peak_reserved_mib": pt_res_p4,
            "pytorch_peak_alloc_mib": pt_alloc_p4,
            "vram_peak_mib": tel_p4["vram_peak_mib"],
            "vram_peak_pct_4096": tel_p4["vram_peak_pct_4096"],
            "avail_ram_floor_mib": tel_p4["avail_ram_floor_mib"],
            "exact_match": match_stats(res_p4["generated_token_ids"], ref_ids["p4_code_refactor"])[1],
        },
        "showdown": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {out_path}")

    del draft_model
    eng_b.close()
    del eng_b
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
