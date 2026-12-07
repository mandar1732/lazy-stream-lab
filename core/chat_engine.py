"""Interactive Multi-Turn CLI Chat Engine for Sparse Qwen3-30B-A3B & Dense Qwen3-32B."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import gc
import os
from pathlib import Path
import time
from typing import Any

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from adaptive_dijkstra_spec import generate_adaptive_dijkstra_spec
from bench_llamacpp_32b import CoResidencyMonitor
from bench_moe_phase6_final import collect_pld_chains_p6
from lazy_moe_engine import LazyMoEEngine
from lazy_streamer_v3 import LazyStreamEngineV3
from test_tree_attn import compact_cache


def _sample_next_token(
    logits_1d: torch.Tensor, temperature: float, top_p: float = 0.95
) -> int:
    if temperature <= 0.0:
        return int(logits_1d.argmax(dim=-1).item())
    scaled = logits_1d.float() / float(temperature)
    probs = torch.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        remove = cdf - sorted_probs > top_p
        sorted_probs = torch.where(remove, torch.zeros_like(sorted_probs), sorted_probs)
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
        pick = int(torch.multinomial(sorted_probs, num_samples=1).item())
        return int(sorted_idx[pick].item())
    return int(torch.multinomial(probs, num_samples=1).item())


class _LiveStreamPrinter:
    def __init__(self, tok: AutoTokenizer) -> None:
        self.tok = tok
        self.printed_chars = 0

    def push(self, all_toks: list[int]) -> None:
        full_text = self.tok.decode(all_toks, skip_special_tokens=True)
        delta = full_text[self.printed_chars :]
        self.printed_chars = len(full_text)
        if delta:
            print(delta, end="", flush=True)


@torch.no_grad()
def _generate_moe_turn(
    engine: LazyMoEEngine,
    draft_model: AutoModelForCausalLM | None,
    tok: AutoTokenizer,
    prompt_ids: list[int],
    moe_mode: str,
    max_new_tokens: int,
    temperature: float,
    device: str = "cuda:0",
) -> list[int]:
    eos_id = tok.eos_token_id
    printer = _LiveStreamPrinter(tok)
    prompt_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    target_cache = DynamicCache()

    if temperature > 0.0 or (moe_mode == "champa" and draft_model is None):
        # Zero-draft streaming (FastPLD when greedy, or stochastic 1-token streaming)
        first_out, _ = engine.forward_tokens(
            prompt_t,
            target_cache,
            return_all_logits=False,
            return_argmax_only=(temperature <= 0.0),
        )
        first_tok = (
            int(first_out[0, 0].item())
            if temperature <= 0.0
            else _sample_next_token(first_out[0, -1], temperature)
        )
        generated = [first_tok]
        printer.push(generated)
        if first_tok == eos_id or max_new_tokens <= 1:
            del target_cache
            return generated

        cur_tok = first_tok
        while len(generated) < max_new_tokens:
            old_len = target_cache.get_seq_length()
            remaining = max_new_tokens - len(generated)
            chains = (
                collect_pld_chains_p6(
                    history=prompt_ids + generated,
                    remaining=remaining,
                    max_matches=1,
                    max_cont_len=20,
                    min_cont_len=5,
                )
                if (temperature <= 0.0)
                else []
            )
            if not chains:
                nxt_out, _ = engine.forward_tokens(
                    torch.tensor([[cur_tok]], device=device, dtype=torch.long),
                    target_cache,
                    return_all_logits=False,
                    return_argmax_only=(temperature <= 0.0),
                )
                nxt_tok = (
                    int(nxt_out[0, 0].item())
                    if temperature <= 0.0
                    else _sample_next_token(nxt_out[0, -1], temperature)
                )
                generated.append(nxt_tok)
                printer.push(generated)
                if nxt_tok == eos_id:
                    break
                cur_tok = nxt_tok
            else:
                valid_chain = chains[0][1]
                seq = [cur_tok] + valid_chain
                t_preds_t, _ = engine.forward_tokens(
                    torch.tensor([seq], device=device, dtype=torch.long),
                    target_cache,
                    return_all_logits=True,
                    return_argmax_only=True,
                )
                t_preds = t_preds_t[0].tolist()
                n_acc = 0
                for j in range(len(valid_chain)):
                    if int(t_preds[j]) == seq[j + 1]:
                        n_acc += 1
                    else:
                        break
                bonus_tok = int(t_preds[n_acc])
                accepted_nodes = list(range(n_acc + 1))
                emitted = (seq[1 : 1 + n_acc] + [bonus_tok])[:remaining]
                hit_eos = False
                for tok_i in emitted:
                    generated.append(tok_i)
                    if tok_i == eos_id:
                        hit_eos = True
                        break
                printer.push(generated)
                if hit_eos or len(generated) >= max_new_tokens:
                    break
                compact_cache(target_cache, old_len, accepted_nodes)
                cur_tok = bonus_tok
        del target_cache
        return generated

    # ChampB ROI-Gated Linear + FastPLD (greedy)
    assert draft_model is not None
    draft_cache = DynamicCache()
    first_t, _ = engine.forward_tokens(
        prompt_t, target_cache, return_all_logits=False, return_argmax_only=True
    )
    first_tok = int(first_t[0, 0].item())
    draft_model(input_ids=prompt_t, past_key_values=draft_cache, use_cache=True)
    generated = [first_tok]
    printer.push(generated)
    if first_tok == eos_id or max_new_tokens <= 1:
        del target_cache, draft_cache
        return generated

    cur_tok = first_tok
    unsynced: list[int] = []
    ema_acc = 4.5
    bypass_left = 0

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        remaining = max_new_tokens - len(generated)
        chains = collect_pld_chains_p6(
            history=prompt_ids + generated,
            remaining=remaining,
            max_matches=1,
            max_cont_len=20,
            min_cont_len=5,
        )
        if chains:
            valid_pld = chains[0][1]
            seq = [cur_tok] + valid_pld
            t_preds_t, _ = engine.forward_tokens(
                torch.tensor([seq], device=device, dtype=torch.long),
                target_cache,
                return_all_logits=True,
                return_argmax_only=True,
            )
            t_preds = t_preds_t[0].tolist()
            n_acc = 0
            for j in range(len(valid_pld)):
                if int(t_preds[j]) == seq[j + 1]:
                    n_acc += 1
                else:
                    break
            bonus_tok = int(t_preds[n_acc])
            accepted_nodes = list(range(n_acc + 1))
            emitted = (seq[1 : 1 + n_acc] + [bonus_tok])[:remaining]
            hit_eos = False
            for tok_i in emitted:
                generated.append(tok_i)
                if tok_i == eos_id:
                    hit_eos = True
                    break
            printer.push(generated)
            if hit_eos or len(generated) >= max_new_tokens:
                break
            compact_cache(target_cache, old_len, accepted_nodes)
            unsynced.extend(seq[: n_acc + 1])
            cur_tok = bonus_tok
            continue

        if bypass_left > 0 or remaining == 1:
            if bypass_left > 0:
                bypass_left -= 1
            nxt_t, _ = engine.forward_tokens(
                torch.tensor([[cur_tok]], device=device, dtype=torch.long),
                target_cache,
                return_all_logits=False,
                return_argmax_only=True,
            )
            bonus_tok = int(nxt_t[0, 0].item())
            generated.append(bonus_tok)
            printer.push(generated)
            if bonus_tok == eos_id or len(generated) >= max_new_tokens:
                break
            unsynced.append(cur_tok)
            cur_tok = bonus_tok
            continue

        if unsynced:
            draft_model(
                input_ids=torch.tensor([unsynced], device=device, dtype=torch.long),
                past_key_values=draft_cache,
                use_cache=True,
            )
            unsynced.clear()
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

        t_preds_t, _ = engine.forward_tokens(
            torch.tensor([draft_seq], device=device, dtype=torch.long),
            target_cache,
            return_all_logits=True,
            return_argmax_only=True,
        )
        t_preds = t_preds_t[0].tolist()
        n_acc = 0
        for j in range(k_used):
            if int(t_preds[j]) == draft_seq[j + 1]:
                n_acc += 1
            else:
                break
        bonus_tok = int(t_preds[n_acc])
        accepted_nodes = list(range(n_acc + 1))
        emitted = (draft_seq[1 : 1 + n_acc] + [bonus_tok])[:remaining]
        hit_eos = False
        for tok_i in emitted:
            generated.append(tok_i)
            if tok_i == eos_id:
                hit_eos = True
                break
        printer.push(generated)
        if hit_eos or len(generated) >= max_new_tokens:
            break
        compact_cache(target_cache, old_len, accepted_nodes)
        keep_d = min(n_acc + 1, k_used)
        compact_cache(draft_cache, old_len, list(range(keep_d)))
        if keep_d < n_acc + 1:
            draft_model(
                input_ids=torch.tensor([[draft_seq[k_used]]], device=device, dtype=torch.long),
                past_key_values=draft_cache,
                use_cache=True,
            )
        ema_acc = 0.65 * ema_acc + 0.35 * len(emitted)
        if ema_acc < 3.6:
            bypass_left = 6
        cur_tok = bonus_tok

    del target_cache, draft_cache
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive Multi-Turn CLI Chat Engine (Qwen3-30B-A3B MoE & Qwen3-32B Dense)"
    )
    parser.add_argument(
        "--model",
        choices=["moe30b", "dense32b"],
        default="moe30b",
        help="Target Direct-NVMe model backend (default: moe30b)",
    )
    parser.add_argument(
        "--moe-mode",
        choices=["champa", "champb"],
        default="champa",
        help="MoE strategy: champa (Zero-Draft L1=8 + FastPLD) or champb (L1=2 + 0.6B ROI-Gated)",
    )
    parser.add_argument(
        "--mode",
        choices=["greedy", "stoch"],
        default="greedy",
        help="Initial decoding mode (default: greedy)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Initial max new tokens per turn (default: 128)",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    draft_dir = base_dir / "models" / "qwen3-0.6b-bnb-4bit"
    device = "cuda:0"
    temperature = 0.0 if args.mode == "greedy" else 0.6
    max_tokens = int(args.max_tokens)

    moe_engine: LazyMoEEngine | None = None
    dense_engine: LazyStreamEngineV3 | None = None
    draft_model: AutoModelForCausalLM | None = None

    if args.model == "moe30b":
        model_dir = base_dir / "models" / "qwen3-30b-a3b-bnb-4bit"
        slab_dir = base_dir / "slabs" / "qwen3-30b-a3b"
        tok = AutoTokenizer.from_pretrained(str(model_dir))
        l1_slots = 8 if args.moe_mode == "champa" else 2
        moe_engine = LazyMoEEngine(
            model_dir=model_dir,
            slab_dir=slab_dir,
            lm_head_chunks=8,
            vram_slots_per_layer=l1_slots,
            ram_slots_per_layer=0,
            cache_policy="lru",
            device=device,
        )
        if args.moe_mode == "champb":
            draft_model = AutoModelForCausalLM.from_pretrained(
                str(draft_dir), dtype=torch.bfloat16, device_map="cuda:0"
            )
            draft_model.eval()
    else:
        model_dir = base_dir / "models" / "qwen3-32b-bnb-4bit"
        slab_dir = base_dir / "slabs" / "qwen3-32b"
        tok = AutoTokenizer.from_pretrained(str(model_dir))
        dense_engine = LazyStreamEngineV3(
            model_dir=model_dir,
            slab_dir=slab_dir,
            lm_head_chunks=10,
            device=device,
            ram_cache_layers=0,
        )
        draft_model = AutoModelForCausalLM.from_pretrained(
            str(draft_dir), dtype=torch.bfloat16, device_map="cuda:0"
        )
        draft_model.eval()

    print(
        f"Ready: model={args.model}"
        + (f" ({args.moe_mode})" if args.model == "moe30b" else " (K*=128 Dijkstra)")
        + f" | mode={args.mode} (temp={temperature}) | max={max_tokens}"
    )
    print("Commands: /reset, /mode greedy, /mode stoch, /max <N>, /quit")

    messages: list[dict[str, str]] = []
    try:
        while True:
            try:
                user_text = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text:
                continue
            if user_text == "/quit":
                break
            if user_text == "/reset":
                messages.clear()
                if moe_engine is not None:
                    moe_engine.reset_cache()
                gc.collect()
                torch.cuda.empty_cache()
                print("[Conversation & caches reset]")
                continue
            if user_text == "/mode greedy":
                temperature = 0.0
                print("[Mode set to greedy (temp=0.0)]")
                continue
            if user_text == "/mode stoch":
                temperature = 0.6
                print("[Mode set to stoch (temp=0.6)]")
                continue
            if user_text.startswith("/max "):
                try:
                    max_tokens = max(1, int(user_text.split(maxsplit=1)[1]))
                    print(f"[Max new tokens set to {max_tokens}]")
                except ValueError:
                    print("[Usage: /max <positive int>]")
                continue

            messages.append({"role": "user", "content": user_text})
            prompt_ids: list[int] = tok.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            )["input_ids"][0].tolist()

            print("Assistant> ", end="", flush=True)
            mon = CoResidencyMonitor(target_pid=os.getpid(), interval_s=0.2)
            mon.start()
            t0 = time.perf_counter()

            if moe_engine is not None:
                gen_ids = _generate_moe_turn(
                    engine=moe_engine,
                    draft_model=draft_model,
                    tok=tok,
                    prompt_ids=prompt_ids,
                    moe_mode=args.moe_mode,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    device=device,
                )
            else:
                assert dense_engine is not None and draft_model is not None
                printer = _LiveStreamPrinter(tok)
                res_d: dict[str, Any] = generate_adaptive_dijkstra_spec(
                    draft_model=draft_model,
                    target_engine=dense_engine,
                    prompt_ids=prompt_ids,
                    k_star=128,
                    max_new_tokens=max_tokens,
                    expand_batch=8,
                    branch_top_k=8,
                    max_depth=28,
                    use_pld=True,
                    temperature=temperature,
                    device=device,
                    on_sweep=lambda _idx, _new, all_toks, _ms: printer.push(all_toks),
                )
                gen_ids = list(res_d["generated_token_ids"])

            torch.cuda.synchronize(0)
            wall_s = time.perf_counter() - t0
            mon.stop()
            tel = mon.summarize(wall_s)

            reply_text = tok.decode(gen_ids, skip_special_tokens=True)
            messages.append({"role": "assistant", "content": reply_text})
            tok_s = len(gen_ids) / max(1e-6, wall_s)
            vram_mib = float(tel["vram_peak_mib"] or 0.0)
            vram_pct = float(tel["vram_peak_pct_4096"] or 0.0)
            avail_gib = float(tel["avail_ram_floor_mib"] or (psutil.virtual_memory().available / (1024 ** 2))) / 1024.0
            pf_s = float(tel["page_faults_per_sec"] or 0.0)
            print(
                f"\n[Summary | {len(gen_ids)} tok | {tok_s:.3f} tok/s | "
                f"VRAM: {vram_mib:.0f} MiB ({vram_pct:.1f}%) | "
                f"Host Avail RAM: {avail_gib:.2f} GiB | Page Faults: {pf_s:.1f}/s]"
            )
    finally:
        if moe_engine is not None:
            moe_engine.close()
        if dense_engine is not None:
            dense_engine.close()


if __name__ == "__main__":
    main()
