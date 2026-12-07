"""Phase 1B 1-layer SSD-to-GPU streaming inference engine for Qwen3-4B (BNB 4-bit)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import time
from typing import Any

import bitsandbytes as bnb
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer,
    Qwen3RotaryEmbedding,
)

LINEAR_SUBMODULES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

RMSNORM_SUBMODULES = (
    "input_layernorm",
    "post_attention_layernorm",
    "self_attn.q_norm",
    "self_attn.k_norm",
)


def _get_submodule(root: nn.Module, dotted_name: str) -> nn.Module:
    cur: nn.Module = root
    for part in dotted_name.split("."):
        cur = getattr(cur, part)
    return cur


def _set_submodule(root: nn.Module, dotted_name: str, new_mod: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


class LazyStreamEngine:
    """Streams one quantized decoder layer at a time from SSD into a single reusable GPU slot."""

    def __init__(
        self,
        model_dir: str | Path,
        sliced_dir: str | Path,
        lm_head_chunks: int = 4,
        device: str = "cuda:0",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.sliced_dir = Path(sliced_dir)
        self.lm_head_chunks = lm_head_chunks
        self.device = torch.device(device)

        self.config = AutoConfig.from_pretrained(str(self.model_dir))
        self.config._attn_implementation = "sdpa"
        self.num_hidden_layers = int(self.config.num_hidden_layers)
        self.rms_eps = float(self.config.rms_norm_eps)

        # Load embeddings & final RMSNorm from embed_and_norm.safetensors
        embed_state = load_file(
            str(self.sliced_dir / "embed_and_norm.safetensors"), device="cpu"
        )
        embed_w = embed_state["model.embed_tokens.weight"]
        try:
            embed_w = embed_w.pin_memory()
            self.embed_pinned = True
        except RuntimeError:
            self.embed_pinned = False
        self.embed_weight = embed_w
        self.embed_chunks = torch.chunk(self.embed_weight, self.lm_head_chunks, dim=0)

        self.norm_weight = embed_state["model.norm.weight"].to(self.device)
        del embed_state

        # Single shared RoPE module on GPU
        self.rotary_emb = Qwen3RotaryEmbedding(config=self.config).to(self.device)

        # Single reusable decoder layer slot constructed on meta device
        with torch.device("meta"):
            layer = Qwen3DecoderLayer(self.config, layer_idx=0)

        for subname in LINEAR_SUBMODULES:
            orig_mod = _get_submodule(layer, subname)
            bnb_mod = bnb.nn.Linear4bit(
                orig_mod.in_features,
                orig_mod.out_features,
                bias=False,
                compute_dtype=torch.bfloat16,
                compress_statistics=True,
                quant_type="nf4",
            )
            _set_submodule(layer, subname, bnb_mod)

        self.layer_slot = layer
        self.layer_slot.eval()

        # Pre-resolve layer file paths and background prefetch executor
        self.layer_paths = [
            self.sliced_dir / f"layer_{i:02d}.safetensors"
            for i in range(self.num_hidden_layers)
        ]
        self.executor = ThreadPoolExecutor(max_workers=1)

        # Pre-cache submodule references for fast per-layer slot assignment
        self._norm_mods = [
            (subname, _get_submodule(self.layer_slot, subname))
            for subname in RMSNORM_SUBMODULES
        ]
        self._linear_mods = [
            (subname, _get_submodule(self.layer_slot, subname))
            for subname in LINEAR_SUBMODULES
        ]

    def _load_layer_file(self, layer_idx: int) -> dict[str, torch.Tensor]:
        return load_file(str(self.layer_paths[layer_idx]), device="cpu")

    def _load_layer_into_slot(
        self, layer_idx: int, state_dict: dict[str, torch.Tensor]
    ) -> None:
        prefix = f"model.layers.{layer_idx}."
        self.layer_slot.self_attn.layer_idx = layer_idx

        for subname, mod in self._norm_mods:
            w = state_dict[f"{prefix}{subname}.weight"].to(
                self.device, non_blocking=True
            )
            mod.weight = nn.Parameter(w, requires_grad=False)

        for subname, mod in self._linear_mods:
            w_key = f"{prefix}{subname}.weight"
            w_data = state_dict[w_key]
            stat_prefix = w_key + "."
            stat_offset = len(stat_prefix)
            stats = {
                k[stat_offset:]: v
                for k, v in state_dict.items()
                if k.startswith(stat_prefix)
            }
            mod.weight = bnb.nn.Params4bit.from_prequantized(
                data=w_data,
                quantized_stats=stats,
                requires_grad=False,
                device=self.device,
                module=mod,
            )

    @torch.no_grad()
    def forward_tokens(
        self,
        input_ids: torch.Tensor,
        past_key_values: DynamicCache,
        return_all_logits: bool = False,
        profile_layers: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        t_sweep0 = time.perf_counter()
        past_len = past_key_values.get_seq_length()
        q_len = int(input_ids.shape[1])

        hidden = F.embedding(input_ids.cpu(), self.embed_weight).to(
            self.device, non_blocking=True
        )
        position_ids = torch.arange(
            past_len, past_len + q_len, device=self.device, dtype=torch.long
        ).unsqueeze(0)
        position_embeddings = self.rotary_emb(hidden, position_ids)

        if q_len > 1:
            kv_len = past_len + q_len
            attention_mask = torch.full(
                (1, 1, q_len, kv_len),
                torch.finfo(torch.bfloat16).min,
                device=self.device,
                dtype=torch.bfloat16,
            )
            attention_mask = torch.triu(attention_mask, diagonal=past_len + 1)
        else:
            attention_mask = None

        io_load_ms = 0.0
        compute_ms = 0.0

        future: Future[dict[str, torch.Tensor]] | None = self.executor.submit(
            self._load_layer_file, 0
        )

        for i in range(self.num_hidden_layers):
            if profile_layers:
                t_io0 = time.perf_counter()
            assert future is not None
            state_dict = future.result()

            if i + 1 < self.num_hidden_layers:
                next_future: Future[dict[str, torch.Tensor]] | None = (
                    self.executor.submit(self._load_layer_file, i + 1)
                )
            else:
                next_future = None

            self._load_layer_into_slot(i, state_dict)
            del state_dict
            if profile_layers:
                torch.cuda.synchronize(self.device)
                io_load_ms += (time.perf_counter() - t_io0) * 1000.0

            if profile_layers:
                t_cmp0 = time.perf_counter()
            out = self.layer_slot(
                hidden,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                position_embeddings=position_embeddings,
            )
            hidden = out[0] if isinstance(out, tuple) else out
            if profile_layers:
                torch.cuda.synchronize(self.device)
                compute_ms += (time.perf_counter() - t_cmp0) * 1000.0

            future = next_future

        t_lm0 = time.perf_counter()
        h = hidden if return_all_logits else hidden[:, -1:, :]
        h_fp32 = h.to(torch.float32)
        h_norm = (
            h_fp32 * torch.rsqrt(h_fp32.pow(2).mean(-1, keepdim=True) + self.rms_eps)
        ).to(h.dtype) * self.norm_weight

        logit_chunks: list[torch.Tensor] = []
        for chunk_cpu in self.embed_chunks:
            chunk_gpu = chunk_cpu.to(self.device, non_blocking=True)
            logit_chunks.append(F.linear(h_norm, chunk_gpu))
            del chunk_gpu
        logits = torch.cat(logit_chunks, dim=-1)
        del logit_chunks
        torch.cuda.synchronize(self.device)
        lm_head_ms = (time.perf_counter() - t_lm0) * 1000.0
        sweep_ms = (time.perf_counter() - t_sweep0) * 1000.0

        return logits, {
            "io_load_ms": io_load_ms,
            "compute_ms": compute_ms,
            "lm_head_ms": lm_head_ms,
            "total_ms": sweep_ms if not profile_layers else (io_load_ms + compute_ms + lm_head_ms),
            "sweep_ms": sweep_ms,
        }

    def verify_layer0_quant_state(self) -> bool:
        sd = self._load_layer_file(0)
        self._load_layer_into_slot(0, sd)
        del sd
        torch.cuda.synchronize(self.device)
        return all(
            getattr(mod.weight, "quant_state", None) is not None
            for _, mod in self._linear_mods
        )

    def close(self) -> None:
        self.executor.shutdown(wait=True)
