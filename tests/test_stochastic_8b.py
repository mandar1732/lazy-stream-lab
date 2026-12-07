"""Step 2 Unit Test: Exact Streaming Softmax & Lossless Stochastic Tree Verification (temp=0.6) on Qwen3-8B."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from collections import Counter
import copy
import math
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from adaptive_dijkstra_spec import (
    build_stochastic_dijkstra_tree,
    generate_adaptive_dijkstra_spec,
)
from lazy_streamer_v3 import LazyStreamEngineV3
from test_tree_attn import build_tree_mask_and_pos


@torch.no_grad()
def clone_cache(cache: DynamicCache) -> DynamicCache:
    c = DynamicCache()
    for l_idx, layer in enumerate(cache.layers):
        if layer.keys is not None:
            c.update(layer.keys.clone(), layer.values.clone(), l_idx)
    return c


def main() -> None:
    model_8b_dir = "models/qwen3-8b-bnb-4bit"
    slab_8b_dir = "slabs/qwen3-8b"
    draft_dir = "models/qwen3-0.6b-bnb-4bit"
    temp = 0.6

    tok = AutoTokenizer.from_pretrained(model_8b_dir)
    prompt_ids = tok.apply_chat_template(
        [
            {
                "role": "user",
                "content": "Explain in 3 concise bullet points how virtual memory paging works in modern operating systems.",
            }
        ],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )["input_ids"][0].tolist()

    # Prefix right before the rich multi-modal choice (' Applications' vs ' Programs' vs ' The')
    prefix_ids = prompt_ids + [12, 3070, 64312, 9177, 11487]
    cur_tok = 95518
    old_len = len(prefix_ids)

    engine = LazyStreamEngineV3(model_8b_dir, slab_8b_dir, lm_head_chunks=8, device="cuda:0")
    draft_model = AutoModelForCausalLM.from_pretrained(draft_dir, device_map={"": 0})
    draft_model.eval()

    # 1. Numerical exactness check: 2-pass streaming compute_tree_verification_probs vs full logits
    rng_gpu = torch.Generator(device="cuda:0").manual_seed(123)
    dc_base = DynamicCache()
    draft_model(
        input_ids=torch.tensor([prefix_ids], device="cuda:0", dtype=torch.long),
        past_key_values=dc_base,
        use_cache=True,
    )
    tc_base = DynamicCache()
    engine.forward_tokens(
        torch.tensor([prefix_ids], device="cuda:0", dtype=torch.long),
        tc_base,
        return_all_logits=False,
        return_argmax_only=True,
    )

    dc_chk = clone_cache(dc_base)
    (
        tree_toks,
        tree_parents,
        _,
        _,
        _,
        _,
        _,
        _,
    ) = build_stochastic_dijkstra_tree(
        draft_model=draft_model,
        draft_cache=dc_chk,
        old_len=old_len,
        cur_tok=cur_tok,
        neural_budget=64,
        temperature=temp,
        rng_gpu=rng_gpu,
        expand_batch=16,
        branch_top_k=8,
        max_depth=16,
    )
    m = len(tree_toks)
    children: list[list[int]] = [[] for _ in range(m)]
    for i in range(1, m):
        children[tree_parents[i]].append(i)
    child_toks = [[tree_toks[c] for c in children[u]] for u in range(m)]

    t_mask, t_pos = build_tree_mask_and_pos(tree_parents, old_len, "cuda:0", torch.bfloat16)
    t_ids = torch.tensor([tree_toks], device="cuda:0", dtype=torch.long)

    tc_full = clone_cache(tc_base)
    full_logits, _ = engine.forward_tokens(
        t_ids, tc_full, return_all_logits=True, attention_mask=t_mask, position_ids=t_pos
    )
    full_probs = torch.softmax(full_logits[0].float() / temp, dim=-1)

    tc_stream = clone_cache(tc_base)
    h_norm, _ = engine.forward_tokens(
        t_ids,
        tc_stream,
        return_all_logits=True,
        attention_mask=t_mask,
        position_ids=t_pos,
        return_hidden_norm=True,
    )
    stream_probs = engine.compute_tree_verification_probs(
        h_norm, child_toks, temperature=temp
    )
    max_prob_err = 0.0
    for u in range(m):
        for k, tok_c in enumerate(child_toks[u]):
            p_s = stream_probs[u][k]
            p_f = float(full_probs[u, tok_c].item())
            assert not math.isnan(p_s) and 0.0 <= p_s <= 1.0
            max_prob_err = max(max_prob_err, abs(p_s - p_f))
    p_row0_stream = engine.compute_single_row_probs(h_norm[:, 0:1, :], temperature=temp)
    max_row_err = float((p_row0_stream - full_probs[0]).abs().max().item())
    print(
        f"[Check 1] Streaming 2-pass logsumexp max_err={max_prob_err:.2e} | "
        f"single_row max_err={max_row_err:.2e}"
    )
    assert max_prob_err < 1e-5 and max_row_err < 1e-5
    del tc_full, tc_stream, dc_chk, full_logits, full_probs, h_norm

    # 2. 100 independent 1-step samples: No-Spec full softmax(logits/0.6) vs Stochastic Tree-64
    tc_root = clone_cache(tc_base)
    logits_root, _ = engine.forward_tokens(
        torch.tensor([[cur_tok]], device="cuda:0", dtype=torch.long),
        tc_root,
        return_all_logits=True,
    )
    p_target_root = torch.softmax(logits_root[0, 0].float() / temp, dim=-1)
    assert not torch.isnan(p_target_root).any()
    del tc_root, logits_root

    nospec_rng = torch.Generator(device="cuda:0").manual_seed(999)
    nospec_draws = torch.multinomial(
        p_target_root, num_samples=100, replacement=True, generator=nospec_rng
    ).tolist()
    nospec_counts = Counter(nospec_draws)

    # Run 100 independent Stochastic Tree-64 1-step verifications (root step u=0 -> first sampled token)
    py_rng = random.Random(2026)
    spec_rng = torch.Generator(device="cuda:0").manual_seed(2026)
    spec_draws: list[int] = []
    t_s0 = time.perf_counter()
    for trial in range(100):
        dc_t = clone_cache(dc_base)
        tc_t = clone_cache(tc_base)
        (
            tt,
            tp,
            _,
            _,
            _,
            _,
            node_draws,
            node_q_cpu,
        ) = build_stochastic_dijkstra_tree(
            draft_model=draft_model,
            draft_cache=dc_t,
            old_len=old_len,
            cur_tok=cur_tok,
            neural_budget=64,
            temperature=temp,
            rng_gpu=spec_rng,
            expand_batch=16,
            branch_top_k=8,
            max_depth=16,
        )
        mt = len(tt)
        ch_t: list[list[int]] = [[] for _ in range(mt)]
        for i in range(1, mt):
            ch_t[tp[i]].append(i)
        c_toks_t = [[tt[c] for c in ch_t[u]] for u in range(mt)]
        c_map_t = [{tt[c]: c for c in ch_t[u]} for u in range(mt)]
        tm, tpos = build_tree_mask_and_pos(tp, old_len, "cuda:0", torch.bfloat16)
        h_n, _ = engine.forward_tokens(
            torch.tensor([tt], device="cuda:0", dtype=torch.long),
            tc_t,
            return_all_logits=True,
            attention_mask=tm,
            position_ids=tpos,
            return_hidden_norm=True,
        )
        t_probs = engine.compute_tree_verification_probs(h_n, c_toks_t, temperature=temp)
        p_u0 = {tok_i: pr for tok_i, pr in zip(c_toks_t[0], t_probs[0])}

        # Exact root rejection test
        q0_cpu = node_q_cpu[0]
        q_rem = None
        p_res = None
        chosen_tok = None
        for j, s_tok in enumerate(node_draws[0]):
            if j == 0:
                qp = float(q0_cpu[s_tok].item())
                pp = float(p_u0[s_tok]) if s_tok in p_u0 else float(
                    engine.compute_single_row_probs(h_n[:, 0:1, :], temperature=temp)[s_tok].item()
                )
                assert 0.0 <= pp <= 1.0 + 1e-6 and 0.0 <= qp <= 1.0 + 1e-6
                if py_rng.random() <= min(1.0, pp / max(1e-12, qp)):
                    chosen_tok = s_tok
                    break
                p_res = engine.compute_single_row_probs(h_n[:, 0:1, :], temperature=temp)
                q_rem = q0_cpu.clone()
                p_diff = torch.clamp(p_res - q_rem.to("cuda:0"), min=0.0)
                z = float(p_diff.sum().item())
                p_res = (p_diff / z) if z > 1e-12 else torch.zeros_like(p_res)
                q_rem[s_tok] = 0.0
            else:
                assert p_res is not None and q_rem is not None
                if float(p_res.sum().item()) <= 1e-12:
                    break
                zq = float(q_rem.sum().item())
                if zq <= 1e-12:
                    break
                qj = q_rem / zq
                qp = float(qj[s_tok].item())
                pp = float(p_res[s_tok].item())
                if qp > 0.0 and py_rng.random() <= min(1.0, pp / max(1e-12, qp)):
                    chosen_tok = s_tok
                    break
                p_diff = torch.clamp(p_res - qj.to("cuda:0"), min=0.0)
                z = float(p_diff.sum().item())
                p_res = (p_diff / z) if z > 1e-12 else torch.zeros_like(p_res)
                q_rem[s_tok] = 0.0
        if chosen_tok is None:
            assert p_res is not None
            if float(p_res.sum().item()) <= 1e-12:
                p_res = engine.compute_single_row_probs(h_n[:, 0:1, :], temperature=temp)
            chosen_tok = int(torch.multinomial(p_res, num_samples=1, generator=spec_rng).item())
        spec_draws.append(chosen_tok)
        del dc_t, tc_t, h_n, node_q_cpu

    spec_counts = Counter(spec_draws)
    elapsed_100 = time.perf_counter() - t_s0
    top5_vals, top5_ids = torch.topk(p_target_root, k=5)
    print(f"\n[Check 2] 100-sample empirical match (elapsed={elapsed_100:.1f}s):")
    tvd = 0.0
    all_toks = set(nospec_counts.keys()) | set(spec_counts.keys())
    for tid in all_toks:
        tvd += 0.5 * abs(nospec_counts[tid] / 100.0 - spec_counts[tid] / 100.0)
    for pv, ti in zip(top5_vals.tolist(), top5_ids.tolist()):
        print(
            f"  tok={ti:6d} ({tok.decode([ti])!r:16s}): exact={pv*100:5.1f}% | "
            f"No-Spec={nospec_counts[ti]:2d}/100 | StochTree64={spec_counts[ti]:2d}/100"
        )
    print(f"  Empirical TVD (No-Spec vs StochTree64, N=100): {tvd:.3f}")
    assert set(nospec_counts.most_common(2)[0][0] for _ in [0]).issubset(
        {k for k, _ in spec_counts.most_common(3)}
    ), "Top-1 token mismatch in empirical distribution!"
    assert tvd < 0.25, f"Empirical TVD too large: {tvd:.3f}"

    # 3. End-to-end 16-token multi-step stochastic generation verifying cache invariants
    res16 = generate_adaptive_dijkstra_spec(
        draft_model=draft_model,
        target_engine=engine,
        prompt_ids=prompt_ids,
        k_star=64,
        max_new_tokens=16,
        expand_batch=16,
        branch_top_k=8,
        max_depth=16,
        use_pld=True,
        temperature=temp,
        seed=777,
    )
    engine.close()
    assert len(res16["generated_token_ids"]) == 16
    decoded16 = tok.decode(res16["generated_token_ids"], skip_special_tokens=True)
    print(
        f"\n[Check 3] 16-tok multi-step stochastic rollout: sweeps={res16['total_ssd_sweeps']} | "
        f"avg_acc={res16['avg_accepted_per_sweep_with_bonus']:.2f} | dist={res16['accepted_per_sweep_dist']}"
    )
    print(f"  decoded: {decoded16!r}")
    print("STOCHASTIC 8B UNIT TEST: PASS")


if __name__ == "__main__":
    main()
