"""Adaptive Dijkstra Dynamic Tree + Multi-Span PLD Speculative Decoding Engine (Path A)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import heapq
import math
import random
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

from lazy_streamer_v3 import LazyStreamEngineV3
from test_tree_attn import build_tree_mask_and_pos, compact_cache


def collect_pld_chains(
    history: list[int],
    remaining: int,
    max_matches: int = 3,
    max_pld_len: int = 48,
) -> list[list[int]]:
    """Multi-span suffix lookup across prompt + generated history.

    Scans backwards in history[:-1] trying n-gram lengths n = 6, 5, 4, 3, 2
    (preferring longest matches first), collecting up to max_matches chains whose
    immediate next tokens are distinct.
    """
    if remaining <= 1 or len(history) < 3:
        return []

    cont_cap = min(max_pld_len, remaining)
    chains: list[list[int]] = []
    seen_first_tokens: set[int] = set()
    hist_len_minus_1 = len(history) - 1

    for n in (6, 5, 4, 3, 2):
        if len(history) < n + 1:
            continue
        needle = history[-n:]
        for pos in range(hist_len_minus_1 - 1, n - 2, -1):
            if history[pos - n + 1 : pos + 1] == needle:
                cont = history[pos + 1 : pos + 1 + cont_cap]
                if not cont:
                    continue
                first_tok = int(cont[0])
                if first_tok in seen_first_tokens:
                    continue
                seen_first_tokens.add(first_tok)
                chains.append(cont)
                if len(chains) >= max_matches:
                    return chains
    return chains


class AdaptiveBudgetController:
    """Online EMA-based controller splitting sweep budget K* between Neural Tree and PLD."""

    def __init__(self, k_star: int, init_ema: float = 0.20) -> None:
        self.k_star = int(k_star)
        self.pld_ema = float(init_ema)
        self.history: list[dict[str, float | int]] = []

    def plan_budgets(
        self, history: list[int], remaining: int
    ) -> tuple[int, int, list[list[int]]]:
        chains = collect_pld_chains(
            history=history,
            remaining=remaining,
            max_matches=3,
            max_pld_len=48,
        )
        if not chains:
            return self.k_star, 0, []

        pld_target = int(round(self.k_star * (0.15 + 0.45 * self.pld_ema)))
        pld_upper = min(96, self.k_star // 2)
        pld_lower = min(24, pld_upper)
        pld_target = max(pld_lower, min(pld_upper, pld_target))

        avail_nodes = sum(len(c) for c in chains)
        planned_pld_nodes = min(pld_target, avail_nodes)
        neural_budget = max(1, self.k_star - planned_pld_nodes)
        return neural_budget, planned_pld_nodes, chains

    def update(
        self,
        neural_budget: int,
        planned_pld_nodes: int,
        grafted_pld_nodes: int,
        neural_accepted: int,
        pld_accepted: int,
    ) -> None:
        total_accepted_drafts = neural_accepted + pld_accepted
        observed_share = pld_accepted / max(1, total_accepted_drafts)
        self.pld_ema = 0.6 * self.pld_ema + 0.4 * observed_share
        self.history.append(
            {
                "neural_budget": neural_budget,
                "planned_pld_nodes": planned_pld_nodes,
                "grafted_pld_nodes": grafted_pld_nodes,
                "neural_accepted": neural_accepted,
                "pld_accepted": pld_accepted,
                "pld_ema_after": self.pld_ema,
            }
        )


def compact_cache_positions(
    cache: DynamicCache,
    old_len: int,
    kv_positions: list[int],
) -> None:
    """Compact DynamicCache keeping [:old_len] followed by exact kv_positions."""
    if not cache.layers or cache.layers[0].keys is None:
        return
    dev = cache.layers[0].keys.device
    keep_idx = torch.tensor(
        list(range(old_len)) + kv_positions,
        device=dev,
        dtype=torch.long,
    )
    for layer in cache.layers:
        if layer.keys is not None:
            layer.keys = layer.keys.index_select(-2, keep_idx)
            layer.values = layer.values.index_select(-2, keep_idx)
    expected_len = old_len + len(kv_positions)
    assert cache.get_seq_length() == expected_len, (
        f"compact_cache_positions mismatch: expected {expected_len}, got {cache.get_seq_length()}"
    )


@torch.no_grad()
def build_dijkstra_tree(
    draft_model: AutoModelForCausalLM,
    draft_cache: DynamicCache,
    old_len: int,
    cur_tok: int,
    neural_budget: int,
    expand_batch: int = 16,
    branch_top_k: int = 8,
    max_depth: int = 28,
    device: str = "cuda:0",
) -> tuple[list[int], list[int], list[int], list[float], list[str], dict[int, int]]:
    """Build a best-first Dijkstra probability tree using batched draft expansion."""
    tree_tokens: list[int] = [cur_tok]
    tree_parents: list[int] = [-1]
    tree_depths: list[int] = [0]
    tree_cum_logp: list[float] = [0.0]
    node_origin: list[str] = ["root"]
    draft_cache_pos: dict[int, int] = {}

    if neural_budget <= 1 or max_depth <= 0:
        return (
            tree_tokens,
            tree_parents,
            tree_depths,
            tree_cum_logp,
            node_origin,
            draft_cache_pos,
        )

    # Root forward pass (1 node at old_len)
    root_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
    root_pos = torch.tensor([[old_len]], device=device, dtype=torch.long)
    out = draft_model(
        input_ids=root_in,
        position_ids=root_pos,
        past_key_values=draft_cache,
        use_cache=True,
    )
    draft_cache_pos[0] = old_len

    root_logp = torch.log_softmax(out.logits[0, 0].float(), dim=-1)
    k_root = min(16, neural_budget)
    top_lps, top_ids = torch.topk(root_logp, k=k_root)
    top_lps_l = top_lps.tolist()
    top_ids_l = top_ids.tolist()

    heap: list[tuple[float, int, int, int]] = []
    for k_i in range(k_root):
        heapq.heappush(
            heap,
            (-float(top_lps_l[k_i]), int(top_ids_l[k_i]), 0, 1),
        )

    while len(tree_tokens) < neural_budget and heap:
        n_pop = min(expand_batch, neural_budget - len(tree_tokens))
        popped_nids: list[int] = []
        for _ in range(n_pop):
            if not heap:
                break
            neg_lp, tok, p_id, depth = heapq.heappop(heap)
            nid = len(tree_tokens)
            tree_tokens.append(tok)
            tree_parents.append(p_id)
            tree_depths.append(depth)
            tree_cum_logp.append(-neg_lp)
            node_origin.append("neural")
            popped_nids.append(nid)

        if len(tree_tokens) < neural_budget:
            expand_ids = [nid for nid in popped_nids if tree_depths[nid] < max_depth]
            if expand_ids:
                cur_cache_len = draft_cache.get_seq_length()
                b_len = len(expand_ids)
                draft_mask = torch.full(
                    (1, 1, b_len, cur_cache_len + b_len),
                    torch.finfo(torch.bfloat16).min,
                    device=device,
                    dtype=torch.bfloat16,
                )
                if old_len > 0:
                    draft_mask[:, :, :, :old_len] = 0.0
                for r, nid in enumerate(expand_ids):
                    p = tree_parents[nid]
                    while p != -1:
                        draft_mask[0, 0, r, draft_cache_pos[p]] = 0.0
                        p = tree_parents[p]
                    draft_mask[0, 0, r, cur_cache_len + r] = 0.0

                draft_ids = torch.tensor(
                    [[tree_tokens[nid] for nid in expand_ids]],
                    device=device,
                    dtype=torch.long,
                )
                draft_pos = torch.tensor(
                    [[old_len + tree_depths[nid] for nid in expand_ids]],
                    device=device,
                    dtype=torch.long,
                )
                out = draft_model(
                    input_ids=draft_ids,
                    attention_mask=draft_mask,
                    position_ids=draft_pos,
                    past_key_values=draft_cache,
                    use_cache=True,
                )
                step_logps = torch.log_softmax(out.logits[0].float(), dim=-1)
                c_lps, c_ids = torch.topk(step_logps, k=branch_top_k, dim=-1)
                c_lps_l = c_lps.tolist()
                c_ids_l = c_ids.tolist()

                for r, nid in enumerate(expand_ids):
                    draft_cache_pos[nid] = cur_cache_len + r
                    base_lp = tree_cum_logp[nid]
                    child_depth = tree_depths[nid] + 1
                    for k_i in range(branch_top_k):
                        heapq.heappush(
                            heap,
                            (
                                -(base_lp + float(c_lps_l[r][k_i])),
                                int(c_ids_l[r][k_i]),
                                nid,
                                child_depth,
                            ),
                        )

    return (
        tree_tokens,
        tree_parents,
        tree_depths,
        tree_cum_logp,
        node_origin,
        draft_cache_pos,
    )


@torch.no_grad()
def build_stochastic_dijkstra_tree(
    draft_model: AutoModelForCausalLM,
    draft_cache: DynamicCache,
    old_len: int,
    cur_tok: int,
    neural_budget: int,
    temperature: float,
    rng_gpu: torch.Generator,
    expand_batch: int = 16,
    branch_top_k: int = 8,
    max_depth: int = 28,
    device: str = "cuda:0",
) -> tuple[
    list[int],
    list[int],
    list[int],
    list[float],
    list[str],
    dict[int, int],
    dict[int, list[int]],
    dict[int, torch.Tensor],
]:
    """Build a best-first Dijkstra tree with exact without-replacement draft sampling."""
    tree_tokens: list[int] = [cur_tok]
    tree_parents: list[int] = [-1]
    tree_depths: list[int] = [0]
    tree_cum_logp: list[float] = [0.0]
    node_origin: list[str] = ["root"]
    draft_cache_pos: dict[int, int] = {}
    node_draft_samples: dict[int, list[int]] = {}
    node_draft_vec_cpu: dict[int, torch.Tensor] = {}

    if neural_budget <= 1 or max_depth <= 0:
        return (
            tree_tokens,
            tree_parents,
            tree_depths,
            tree_cum_logp,
            node_origin,
            draft_cache_pos,
            node_draft_samples,
            node_draft_vec_cpu,
        )

    root_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
    root_pos = torch.tensor([[old_len]], device=device, dtype=torch.long)
    out = draft_model(
        input_ids=root_in,
        position_ids=root_pos,
        past_key_values=draft_cache,
        use_cache=True,
    )
    draft_cache_pos[0] = old_len

    q_root = torch.softmax(out.logits[0, 0].float() / float(temperature), dim=-1)
    q_root_cpu = q_root.cpu()
    node_draft_vec_cpu[0] = q_root_cpu
    num_nz = int((q_root > 0).sum().item())
    k_root = min(16, max(1, neural_budget - 1), num_nz)
    drawn_root = torch.multinomial(
        q_root, num_samples=k_root, replacement=False, generator=rng_gpu
    ).tolist()
    node_draft_samples[0] = [int(t) for t in drawn_root]

    heap: list[tuple[float, int, int, int]] = []
    for t in node_draft_samples[0]:
        lp = math.log(max(1e-12, float(q_root_cpu[t].item())))
        heapq.heappush(heap, (-lp, t, 0, 1))

    while len(tree_tokens) < neural_budget and heap:
        n_pop = min(expand_batch, neural_budget - len(tree_tokens))
        popped_nids: list[int] = []
        for _ in range(n_pop):
            if not heap:
                break
            neg_lp, tok, p_id, depth = heapq.heappop(heap)
            nid = len(tree_tokens)
            tree_tokens.append(tok)
            tree_parents.append(p_id)
            tree_depths.append(depth)
            tree_cum_logp.append(-neg_lp)
            node_origin.append("neural")
            popped_nids.append(nid)

        if len(tree_tokens) < neural_budget:
            expand_ids = [nid for nid in popped_nids if tree_depths[nid] < max_depth]
            if expand_ids:
                cur_cache_len = draft_cache.get_seq_length()
                b_len = len(expand_ids)
                draft_mask = torch.full(
                    (1, 1, b_len, cur_cache_len + b_len),
                    torch.finfo(torch.bfloat16).min,
                    device=device,
                    dtype=torch.bfloat16,
                )
                if old_len > 0:
                    draft_mask[:, :, :, :old_len] = 0.0
                for r, nid in enumerate(expand_ids):
                    p = tree_parents[nid]
                    while p != -1:
                        draft_mask[0, 0, r, draft_cache_pos[p]] = 0.0
                        p = tree_parents[p]
                    draft_mask[0, 0, r, cur_cache_len + r] = 0.0

                draft_ids = torch.tensor(
                    [[tree_tokens[nid] for nid in expand_ids]],
                    device=device,
                    dtype=torch.long,
                )
                draft_pos = torch.tensor(
                    [[old_len + tree_depths[nid] for nid in expand_ids]],
                    device=device,
                    dtype=torch.long,
                )
                out = draft_model(
                    input_ids=draft_ids,
                    attention_mask=draft_mask,
                    position_ids=draft_pos,
                    past_key_values=draft_cache,
                    use_cache=True,
                )
                step_probs = torch.softmax(
                    out.logits[0].float() / float(temperature), dim=-1
                )
                for r, nid in enumerate(expand_ids):
                    draft_cache_pos[nid] = cur_cache_len + r
                    q_row = step_probs[r]
                    q_row_cpu = q_row.cpu()
                    node_draft_vec_cpu[nid] = q_row_cpu
                    nz = int((q_row > 0).sum().item())
                    k_draw = min(branch_top_k, max(1, nz))
                    drawn = torch.multinomial(
                        q_row, num_samples=k_draw, replacement=False, generator=rng_gpu
                    ).tolist()
                    node_draft_samples[nid] = [int(t) for t in drawn]
                    base_lp = tree_cum_logp[nid]
                    child_depth = tree_depths[nid] + 1
                    for t in node_draft_samples[nid]:
                        lp_t = math.log(max(1e-12, float(q_row_cpu[t].item())))
                        heapq.heappush(heap, (-(base_lp + lp_t), t, nid, child_depth))

    return (
        tree_tokens,
        tree_parents,
        tree_depths,
        tree_cum_logp,
        node_origin,
        draft_cache_pos,
        node_draft_samples,
        node_draft_vec_cpu,
    )


def graft_pld_chains(
    tree_tokens: list[int],
    tree_parents: list[int],
    tree_depths: list[int],
    tree_cum_logp: list[float],
    node_origin: list[str],
    pld_chains: list[list[int]],
    total_budget: int,
) -> int:
    """Graft multi-span PLD chains onto existing tree, deduplicating siblings."""
    children_map: dict[tuple[int, int], int] = {
        (tree_parents[i], tree_tokens[i]): i for i in range(1, len(tree_tokens))
    }
    grafted = 0
    for chain in pld_chains:
        u = 0
        for tok in chain:
            existing = children_map.get((u, tok))
            if existing is not None:
                u = existing
            else:
                if len(tree_tokens) >= total_budget:
                    break
                new_id = len(tree_tokens)
                tree_tokens.append(tok)
                tree_parents.append(u)
                tree_depths.append(tree_depths[u] + 1)
                tree_cum_logp.append(0.0)
                node_origin.append("pld")
                children_map[(u, tok)] = new_id
                grafted += 1
                u = new_id
    return grafted


@torch.no_grad()
def generate_adaptive_dijkstra_spec(
    draft_model: AutoModelForCausalLM,
    target_engine: LazyStreamEngineV3,
    prompt_ids: list[int],
    k_star: int,
    max_new_tokens: int = 32,
    expand_batch: int = 16,
    branch_top_k: int = 8,
    max_depth: int = 28,
    use_pld: bool = True,
    temperature: float = 0.0,
    seed: int = 42,
    device: str = "cuda:0",
    on_sweep: Any = None,
) -> dict[str, Any]:
    """Lossless Adaptive Dijkstra + Multi-Span PLD Speculative Decoding (Greedy & Stochastic)."""
    prompt_tensor = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    target_cache = DynamicCache()
    draft_cache = DynamicCache()
    stochastic = float(temperature) > 0.0
    rng_gpu = torch.Generator(device=device).manual_seed(seed)
    py_rng = random.Random(seed)

    t_pre0 = time.perf_counter()
    if stochastic:
        h_norm0, _ = target_engine.forward_tokens(
            prompt_tensor, target_cache, return_all_logits=False, return_hidden_norm=True
        )
        p0 = target_engine.compute_single_row_probs(h_norm0, temperature=temperature)
        assert not torch.isnan(p0).any()
        first_tok = int(torch.multinomial(p0, num_samples=1, generator=rng_gpu).item())
        del h_norm0, p0
    else:
        first_tok_t, _ = target_engine.forward_tokens(
            prompt_tensor, target_cache, return_all_logits=False, return_argmax_only=True
        )
        first_tok = int(first_tok_t[0, 0].item())
    draft_model(input_ids=prompt_tensor, past_key_values=draft_cache, use_cache=True)
    torch.cuda.synchronize(0)
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    generated: list[int] = [first_tok]
    cur_tok = first_tok
    controller = AdaptiveBudgetController(k_star=k_star, init_ema=0.20)
    if on_sweep is not None:
        on_sweep(0, [first_tok], generated, prefill_ms)

    rounds: list[dict[str, float | int]] = []
    accepted_per_sweep_dist: list[int] = []
    neural_draft_accepted = 0
    pld_draft_accepted = 0
    bonus_accepted = 0
    total_grafted_nodes = 0
    max_accepted_depth = 0

    while len(generated) < max_new_tokens:
        old_len = target_cache.get_seq_length()
        assert draft_cache.get_seq_length() == old_len

        remaining = max_new_tokens - len(generated)
        effective_depth = min(max_depth, max(0, remaining - 1))

        torch.cuda.synchronize(0)
        t_d0 = time.perf_counter()
        if effective_depth <= 0:
            neural_budget, planned_pld, pld_chains = 1, 0, []
        elif use_pld:
            history = prompt_ids + generated
            neural_budget, planned_pld, pld_chains = controller.plan_budgets(
                history=history, remaining=remaining
            )
        else:
            neural_budget, planned_pld, pld_chains = k_star, 0, []

        node_draft_samples: dict[int, list[int]] = {}
        node_draft_vec_cpu: dict[int, torch.Tensor] = {}
        if stochastic:
            (
                tree_tokens,
                tree_parents,
                tree_depths,
                tree_cum_logp,
                node_origin,
                draft_cache_pos,
                node_draft_samples,
                node_draft_vec_cpu,
            ) = build_stochastic_dijkstra_tree(
                draft_model=draft_model,
                draft_cache=draft_cache,
                old_len=old_len,
                cur_tok=cur_tok,
                neural_budget=neural_budget,
                temperature=temperature,
                rng_gpu=rng_gpu,
                expand_batch=expand_batch,
                branch_top_k=branch_top_k,
                max_depth=effective_depth,
                device=device,
            )
        else:
            (
                tree_tokens,
                tree_parents,
                tree_depths,
                tree_cum_logp,
                node_origin,
                draft_cache_pos,
            ) = build_dijkstra_tree(
                draft_model=draft_model,
                draft_cache=draft_cache,
                old_len=old_len,
                cur_tok=cur_tok,
                neural_budget=neural_budget,
                expand_batch=expand_batch,
                branch_top_k=branch_top_k,
                max_depth=effective_depth,
                device=device,
            )

        grafted_now = 0
        if use_pld and pld_chains:
            grafted_now = graft_pld_chains(
                tree_tokens=tree_tokens,
                tree_parents=tree_parents,
                tree_depths=tree_depths,
                tree_cum_logp=tree_cum_logp,
                node_origin=node_origin,
                pld_chains=pld_chains,
                total_budget=k_star,
            )
            total_grafted_nodes += grafted_now

        # Strict topological order invariant check
        m = len(tree_tokens)
        for idx in range(1, m):
            assert 0 <= tree_parents[idx] < idx, f"Topological invariant violated at {idx}"

        torch.cuda.synchronize(0)
        draft_ms = (time.perf_counter() - t_d0) * 1000.0

        children: list[list[int]] = [[] for _ in range(m)]
        for idx in range(1, m):
            children[tree_parents[idx]].append(idx)

        t_v0 = time.perf_counter()
        tree_mask, tree_pos = build_tree_mask_and_pos(
            tree_parents, old_len, device, torch.bfloat16
        )
        tree_ids = torch.tensor([tree_tokens], device=device, dtype=torch.long)

        accepted_nodes: list[int] = [0]
        accepted_tokens: list[int] = []
        round_neural_acc = 0
        round_pld_acc = 0

        if stochastic:
            h_norm, info = target_engine.forward_tokens(
                tree_ids,
                target_cache,
                return_all_logits=True,
                attention_mask=tree_mask,
                position_ids=tree_pos,
                return_hidden_norm=True,
            )
            children_toks_per_node = [[tree_tokens[c] for c in children[u]] for u in range(m)]
            children_id_map = [{tree_tokens[c]: c for c in children[u]} for u in range(m)]
            tree_target_probs = target_engine.compute_tree_verification_probs(
                h_norm, children_toks_per_node, temperature=temperature
            )
            p_target_child: list[dict[int, float]] = [
                {tok: float(p) for tok, p in zip(children_toks_per_node[u], tree_target_probs[u])}
                for u in range(m)
            ]

            u = 0
            while True:
                neural_draws = node_draft_samples.get(u, [])
                pld_children = [c for c in children[u] if node_origin[c] == "pld"]
                if not neural_draws and not pld_children:
                    p_u = target_engine.compute_single_row_probs(
                        h_norm[:, u : u + 1, :], temperature=temperature
                    )
                    assert not torch.isnan(p_u).any()
                    bonus_tok = int(
                        torch.multinomial(p_u, num_samples=1, generator=rng_gpu).item()
                    )
                    del p_u
                    break

                p_res_gpu: torch.Tensor | None = None
                q_rem_cpu: torch.Tensor | None = None
                accepted_next: tuple[int, int, str] | None = None

                q_vec_cpu = node_draft_vec_cpu.get(u)
                for j, s_tok in enumerate(neural_draws):
                    assert q_vec_cpu is not None
                    if j == 0:
                        q_prob = float(q_vec_cpu[s_tok].item())
                        c_nid = children_id_map[u].get(s_tok, -1)
                        if c_nid != -1:
                            p_prob = float(p_target_child[u][s_tok])
                        else:
                            p_res_gpu = target_engine.compute_single_row_probs(
                                h_norm[:, u : u + 1, :], temperature=temperature
                            )
                            p_prob = float(p_res_gpu[s_tok].item())

                        assert 0.0 <= p_prob <= 1.0 + 1e-6 and 0.0 <= q_prob <= 1.0 + 1e-6
                        alpha = min(1.0, p_prob / max(1e-12, q_prob))
                        if py_rng.random() <= alpha:
                            accepted_next = (s_tok, c_nid, "neural")
                            break

                        if p_res_gpu is None:
                            p_res_gpu = target_engine.compute_single_row_probs(
                                h_norm[:, u : u + 1, :], temperature=temperature
                            )
                        q_rem_cpu = q_vec_cpu.clone()
                        q_cur_gpu = q_rem_cpu.to(device=device)
                        p_diff = torch.clamp(p_res_gpu - q_cur_gpu, min=0.0)
                        z_diff = float(p_diff.sum().item())
                        p_res_gpu = (
                            (p_diff / z_diff)
                            if z_diff > 1e-12
                            else torch.zeros_like(p_res_gpu)
                        )
                        q_rem_cpu[s_tok] = 0.0
                        del q_cur_gpu, p_diff
                    else:
                        assert p_res_gpu is not None and q_rem_cpu is not None
                        if float(p_res_gpu.sum().item()) <= 1e-12:
                            break
                        z_q = float(q_rem_cpu.sum().item())
                        if z_q <= 1e-12:
                            break
                        q_j_cpu = q_rem_cpu / z_q
                        q_prob = float(q_j_cpu[s_tok].item())
                        p_prob = float(p_res_gpu[s_tok].item())
                        alpha = (
                            min(1.0, p_prob / max(1e-12, q_prob))
                            if q_prob > 0.0
                            else 0.0
                        )
                        if py_rng.random() <= alpha:
                            c_nid = children_id_map[u].get(s_tok, -1)
                            accepted_next = (s_tok, c_nid, "neural")
                            break
                        q_cur_gpu = q_j_cpu.to(device=device)
                        p_diff = torch.clamp(p_res_gpu - q_cur_gpu, min=0.0)
                        z_diff = float(p_diff.sum().item())
                        p_res_gpu = (
                            (p_diff / z_diff)
                            if z_diff > 1e-12
                            else torch.zeros_like(p_res_gpu)
                        )
                        q_rem_cpu[s_tok] = 0.0
                        del q_cur_gpu, p_diff

                if accepted_next is not None:
                    tok_acc, c_nid, orig = accepted_next
                    if c_nid != -1:
                        accepted_tokens.append(tok_acc)
                        accepted_nodes.append(c_nid)
                        if tree_depths[c_nid] > max_accepted_depth:
                            max_accepted_depth = tree_depths[c_nid]
                        if len(generated) + len(accepted_tokens) <= max_new_tokens:
                            neural_draft_accepted += 1
                            round_neural_acc += 1
                        u = c_nid
                        continue
                    bonus_tok = tok_acc
                    break

                if p_res_gpu is None:
                    p_res_gpu = target_engine.compute_single_row_probs(
                        h_norm[:, u : u + 1, :], temperature=temperature
                    )
                for c_pld in pld_children:
                    if float(p_res_gpu.sum().item()) <= 1e-12:
                        break
                    t_pld = tree_tokens[c_pld]
                    p_pld = float(p_res_gpu[t_pld].item())
                    if py_rng.random() <= p_pld:
                        accepted_next = (t_pld, c_pld, "pld")
                        break
                    p_res_gpu[t_pld] = 0.0
                    z_rem = float(p_res_gpu.sum().item())
                    if z_rem > 1e-12:
                        p_res_gpu = p_res_gpu / z_rem

                if accepted_next is not None:
                    tok_acc, c_nid, orig = accepted_next
                    accepted_tokens.append(tok_acc)
                    accepted_nodes.append(c_nid)
                    if tree_depths[c_nid] > max_accepted_depth:
                        max_accepted_depth = tree_depths[c_nid]
                    if len(generated) + len(accepted_tokens) <= max_new_tokens:
                        pld_draft_accepted += 1
                        round_pld_acc += 1
                    u = c_nid
                    continue

                if float(p_res_gpu.sum().item()) <= 1e-12:
                    p_res_gpu = target_engine.compute_single_row_probs(
                        h_norm[:, u : u + 1, :], temperature=temperature
                    )
                assert not torch.isnan(p_res_gpu).any()
                bonus_tok = int(
                    torch.multinomial(p_res_gpu, num_samples=1, generator=rng_gpu).item()
                )
                del p_res_gpu
                break

            del h_norm, node_draft_vec_cpu
            torch.cuda.synchronize(0)
            verify_ms = (time.perf_counter() - t_v0) * 1000.0
        else:
            t_preds_t, info = target_engine.forward_tokens(
                tree_ids,
                target_cache,
                return_all_logits=True,
                attention_mask=tree_mask,
                position_ids=tree_pos,
                return_argmax_only=True,
            )
            t_preds = t_preds_t[0].tolist()
            verify_ms = (time.perf_counter() - t_v0) * 1000.0

            u = 0
            while True:
                pred = int(t_preds[u])
                matched_child = None
                for c in children[u]:
                    if tree_tokens[c] == pred:
                        matched_child = c
                        break
                if matched_child is not None:
                    accepted_tokens.append(pred)
                    accepted_nodes.append(matched_child)
                    if tree_depths[matched_child] > max_accepted_depth:
                        max_accepted_depth = tree_depths[matched_child]
                    if len(generated) + len(accepted_tokens) <= max_new_tokens:
                        if node_origin[matched_child] == "pld":
                            pld_draft_accepted += 1
                            round_pld_acc += 1
                        else:
                            neural_draft_accepted += 1
                            round_neural_acc += 1
                    u = matched_child
                else:
                    bonus_tok = pred
                    break

        emitted = accepted_tokens + [bonus_tok]
        tokens_emitted = min(len(emitted), remaining)
        if len(accepted_tokens) < tokens_emitted:
            bonus_accepted += 1
        generated.extend(emitted[:tokens_emitted])
        accepted_per_sweep_dist.append(tokens_emitted)
        cur_tok = bonus_tok

        if use_pld and effective_depth > 0:
            controller.update(
                neural_budget=neural_budget,
                planned_pld_nodes=planned_pld,
                grafted_pld_nodes=grafted_now,
                neural_accepted=round_neural_acc,
                pld_accepted=round_pld_acc,
            )

        crop_ms = 0.0
        if len(generated) < max_new_tokens:
            t_c0 = time.perf_counter()
            compact_cache(target_cache, old_len, accepted_nodes)

            cached_prefix: list[int] = []
            for nid in accepted_nodes:
                if nid in draft_cache_pos:
                    cached_prefix.append(nid)
                else:
                    break
            uncached_suffix = accepted_nodes[len(cached_prefix) :]

            compact_cache_positions(
                draft_cache,
                old_len,
                [draft_cache_pos[nid] for nid in cached_prefix],
            )
            if uncached_suffix:
                suffix_ids = torch.tensor(
                    [[tree_tokens[nid] for nid in uncached_suffix]],
                    device=device,
                    dtype=torch.long,
                )
                draft_model(
                    input_ids=suffix_ids, past_key_values=draft_cache, use_cache=True
                )
            torch.cuda.synchronize(0)
            crop_ms = (time.perf_counter() - t_c0) * 1000.0

            expected_len = old_len + len(accepted_nodes)
            assert target_cache.get_seq_length() == expected_len
            assert draft_cache.get_seq_length() == expected_len

        rounds.append(
            {
                "tree_nodes": m,
                "neural_budget": neural_budget,
                "planned_pld_nodes": planned_pld,
                "grafted_nodes": grafted_now,
                "n_draft_accepted": len(accepted_tokens),
                "round_neural_accepted": round_neural_acc,
                "round_pld_accepted": round_pld_acc,
                "tokens_emitted": tokens_emitted,
                "max_tree_depth": max(tree_depths),
                "draft_ms": draft_ms,
                "verify_ms": verify_ms,
                "lm_head_ms": float(info["lm_head_ms"]),  # type: ignore[arg-type]
                "crop_ms": crop_ms,
            }
        )
        if on_sweep is not None:
            on_sweep(
                len(rounds),
                emitted[:tokens_emitted],
                generated,
                draft_ms + verify_ms + crop_ms,
            )

    del target_cache, draft_cache
    n_rounds = len(rounds)
    total_drafted_acc = neural_draft_accepted + pld_draft_accepted
    return {
        "generated_token_ids": generated,
        "prefill_ms": prefill_ms,
        "verify_sweeps": n_rounds,
        "total_ssd_sweeps": 1 + n_rounds,
        "total_grafted_nodes": total_grafted_nodes,
        "neural_draft_accepted": neural_draft_accepted,
        "pld_draft_accepted": pld_draft_accepted,
        "bonus_accepted": bonus_accepted,
        "pld_share_of_accepted_drafts_pct": (
            pld_draft_accepted / total_drafted_acc * 100.0 if total_drafted_acc else 0.0
        ),
        "neural_share_of_accepted_drafts_pct": (
            neural_draft_accepted / total_drafted_acc * 100.0 if total_drafted_acc else 0.0
        ),
        "avg_neural_budget": (
            sum(r["neural_budget"] for r in rounds) / n_rounds if n_rounds else 0.0
        ),
        "avg_grafted_pld_nodes": (
            sum(r["grafted_nodes"] for r in rounds) / n_rounds if n_rounds else 0.0
        ),
        "max_tree_depth_reached": (
            max(r["max_tree_depth"] for r in rounds) if rounds else 0
        ),
        "max_accepted_depth": max_accepted_depth,
        "avg_accepted_per_sweep_with_bonus": (
            sum(r["tokens_emitted"] for r in rounds) / n_rounds if n_rounds else 0.0
        ),
        "max_single_sweep_accept_with_bonus": (
            max(r["tokens_emitted"] for r in rounds) if rounds else 0
        ),
        "accepted_per_sweep_dist": accepted_per_sweep_dist,
        "avg_draft_ms": sum(r["draft_ms"] for r in rounds) / n_rounds if n_rounds else 0.0,
        "avg_verify_ms": sum(r["verify_ms"] for r in rounds) / n_rounds if n_rounds else 0.0,
        "avg_crop_ms": sum(r["crop_ms"] for r in rounds) / n_rounds if n_rounds else 0.0,
        "rounds": rounds,
        "controller_history": controller.history,
    }
