"""Phase 2 Zero-Alloc Ping-Pong CUDA Streaming Engine (LazyStreamEngineV2)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
import time

import bitsandbytes as bnb
from safetensors import safe_open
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


class LazyStreamEngineV2:
    """Zero-allocation ping-pong GPU slot streamer with dedicated CUDA copy stream."""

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

        # Memory-map embed_and_norm.safetensors so embed_tokens stays out of RAM on untied models
        embed_and_norm_path = self.sliced_dir / "embed_and_norm.safetensors"
        self._embed_file = safe_open(str(embed_and_norm_path), framework="pt", device="cpu")
        self._embed_file.__enter__()
        self._embed_slice = self._embed_file.get_slice("model.embed_tokens.weight")

        embed_keys = set(self._embed_file.keys())
        if "lm_head.weight" in embed_keys:
            lm_head_cpu = self._embed_file.get_tensor("lm_head.weight")
            self.tied_lm_head = False
        else:
            lm_head_cpu = self._embed_file.get_tensor("model.embed_tokens.weight")
            self.tied_lm_head = True

        try:
            self.lm_head_weight = lm_head_cpu.pin_memory()
            self.lm_head_pinned = True
        except RuntimeError:
            self.lm_head_weight = lm_head_cpu
            self.lm_head_pinned = False

        self.lm_head_chunk_views = torch.chunk(
            self.lm_head_weight, self.lm_head_chunks, dim=0
        )
        self.norm_weight = self._embed_file.get_tensor("model.norm.weight").to(self.device)

        self.rotary_emb = Qwen3RotaryEmbedding(config=self.config).to(self.device)
        self.layer_paths = [
            self.sliced_dir / f"layer_{i:02d}.safetensors"
            for i in range(self.num_hidden_layers)
        ]

        # Pre-scan per-layer quant_state nested_offset metadata (tiny pinned scalars, <10 KB)
        self.layer_offsets: list[dict[str, torch.Tensor]] = []
        for i in range(self.num_hidden_layers):
            prefix = f"model.layers.{i}."
            offsets_i: dict[str, torch.Tensor] = {}
            with safe_open(str(self.layer_paths[i]), framework="pt", device="cpu") as f:
                for sub in LINEAR_SUBMODULES:
                    raw_bytes = bytes(
                        f.get_tensor(
                            f"{prefix}{sub}.weight.quant_state.bitsandbytes__nf4"
                        ).tolist()
                    ).decode("utf-8")
                    meta = json.loads(raw_bytes)
                    val = float(meta.get("nested_offset", 0.0))
                    t = torch.tensor(val, dtype=torch.float32)
                    try:
                        t = t.pin_memory()
                    except RuntimeError:
                        pass
                    offsets_i[sub] = t
            self.layer_offsets.append(offsets_i)

        # Build 2 persistent GPU decoder layer slots initialized from layer_00.safetensors
        layer0_state = load_file(str(self.layer_paths[0]), device="cpu")
        self.slots: list[Qwen3DecoderLayer] = []
        self._slot_copy_pairs_meta: list[
            tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]]
        ] = []

        for _ in range(2):
            slot = self._build_initialized_slot(layer0_state)
            self.slots.append(slot)

        # Pre-allocate 2 reusable pinned CPU staging buffers (25 mutable tensors each)
        self.cpu_buffers: list[dict[str, torch.Tensor]] = []
        mutable_specs: list[tuple[str, torch.Size, torch.dtype]] = []
        p0 = "model.layers.0."
        for sub in RMSNORM_SUBMODULES:
            suf = f"{sub}.weight"
            t = layer0_state[p0 + suf]
            mutable_specs.append((suf, t.shape, t.dtype))
        for sub in LINEAR_SUBMODULES:
            for suf in (
                f"{sub}.weight",
                f"{sub}.weight.absmax",
                f"{sub}.weight.nested_absmax",
            ):
                t = layer0_state[p0 + suf]
                mutable_specs.append((suf, t.shape, t.dtype))

        for _ in range(2):
            buf: dict[str, torch.Tensor] = {}
            for suf, shape, dtype in mutable_specs:
                buf[suf] = torch.empty(shape, dtype=dtype, pin_memory=True)
            self.cpu_buffers.append(buf)

        # Pre-resolve direct (gpu_dst_tensor, suffix_key) mappings for each slot
        self._slot_tensor_targets: list[list[tuple[torch.Tensor, str]]] = []
        self._slot_offset_targets: list[list[tuple[torch.Tensor, str]]] = []
        for slot in self.slots:
            t_targets: list[tuple[torch.Tensor, str]] = []
            o_targets: list[tuple[torch.Tensor, str]] = []
            for sub in RMSNORM_SUBMODULES:
                mod = _get_submodule(slot, sub)
                t_targets.append((mod.weight.data, f"{sub}.weight"))
            for sub in LINEAR_SUBMODULES:
                mod = _get_submodule(slot, sub)
                qs = mod.weight.quant_state
                t_targets.append((mod.weight.data, f"{sub}.weight"))
                t_targets.append((qs.absmax, f"{sub}.weight.absmax"))
                t_targets.append((qs.state2.absmax, f"{sub}.weight.nested_absmax"))
                o_targets.append((qs.offset, sub))
            self._slot_tensor_targets.append(t_targets)
            self._slot_offset_targets.append(o_targets)

        del layer0_state
        torch.cuda.synchronize(self.device)

        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.compute_stream = torch.cuda.current_stream(self.device)
        self.copy_done_events = [torch.cuda.Event(), torch.cuda.Event()]
        self.compute_done_events = [torch.cuda.Event(), torch.cuda.Event()]
        self.executor = ThreadPoolExecutor(max_workers=1)
        self._worker_device_set = False

    def _build_initialized_slot(
        self, layer0_state: dict[str, torch.Tensor]
    ) -> Qwen3DecoderLayer:
        with torch.device("meta"):
            layer = Qwen3DecoderLayer(self.config, layer_idx=0)

        for sub in LINEAR_SUBMODULES:
            orig = _get_submodule(layer, sub)
            bnb_mod = bnb.nn.Linear4bit(
                orig.in_features,
                orig.out_features,
                bias=False,
                compute_dtype=torch.bfloat16,
                compress_statistics=True,
                quant_type="nf4",
            )
            _set_submodule(layer, sub, bnb_mod)

        p0 = "model.layers.0."
        for sub in RMSNORM_SUBMODULES:
            mod = _get_submodule(layer, sub)
            mod.weight = nn.Parameter(
                layer0_state[f"{p0}{sub}.weight"].to(self.device), requires_grad=False
            )

        for sub in LINEAR_SUBMODULES:
            mod = _get_submodule(layer, sub)
            wk = f"{p0}{sub}.weight"
            stat_prefix = wk + "."
            stat_offset = len(stat_prefix)
            stats = {
                k[stat_offset:]: v
                for k, v in layer0_state.items()
                if k.startswith(stat_prefix)
            }
            mod.weight = bnb.nn.Params4bit.from_prequantized(
                data=layer0_state[wk],
                quantized_stats=stats,
                requires_grad=False,
                device=self.device,
                module=mod,
            )

        layer.eval()
        return layer

    def _read_layer_into_cpu_buf(
        self, layer_idx: int, buf_idx: int, wait_copy_event: bool
    ) -> int:
        if not self._worker_device_set:
            torch.cuda.set_device(self.device)
            self._worker_device_set = True
        if wait_copy_event:
            self.copy_done_events[buf_idx].synchronize()

        prefix = f"model.layers.{layer_idx}."
        buf = self.cpu_buffers[buf_idx]
        with safe_open(str(self.layer_paths[layer_idx]), framework="pt", device="cpu") as f:
            for suf, dst in buf.items():
                dst.copy_(f.get_tensor(prefix + suf))
        return buf_idx

    @torch.no_grad()
    def forward_tokens(
        self,
        input_ids: torch.Tensor,
        past_key_values: DynamicCache,
        return_all_logits: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        t_sweep0 = time.perf_counter()
        past_len = past_key_values.get_seq_length()
        q_len = int(input_ids.shape[1])

        ids = input_ids[0].tolist()
        hidden = (
            torch.stack([self._embed_slice[int(tid)] for tid in ids], dim=0)
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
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

        future: Future[int] | None = self.executor.submit(
            self._read_layer_into_cpu_buf, 0, 0, False
        )

        for i in range(self.num_hidden_layers):
            assert future is not None
            s = future.result()

            # Submit SSD prefetch for layer i+1 into buffer (1 - s)
            if i + 1 < self.num_hidden_layers:
                next_s = 1 - s
                next_future: Future[int] | None = self.executor.submit(
                    self._read_layer_into_cpu_buf,
                    i + 1,
                    next_s,
                    (i + 1) >= 2,
                )
            else:
                next_future = None

            # Wait on compute_stream only if slot s was used by layer i - 2
            with torch.cuda.stream(self.copy_stream):
                if i >= 2:
                    self.copy_stream.wait_event(self.compute_done_events[s])
                buf = self.cpu_buffers[s]
                for dst, suf in self._slot_tensor_targets[s]:
                    dst.copy_(buf[suf], non_blocking=True)
                offsets_i = self.layer_offsets[i]
                for dst_off, sub in self._slot_offset_targets[s]:
                    dst_off.copy_(offsets_i[sub], non_blocking=True)
                self.copy_done_events[s].record(self.copy_stream)

            # Compute layer i on default compute stream once H2D copy into slot s finishes
            self.compute_stream.wait_event(self.copy_done_events[s])
            slot = self.slots[s]
            slot.self_attn.layer_idx = i
            out = slot(
                hidden,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                position_embeddings=position_embeddings,
            )
            hidden = out[0] if isinstance(out, tuple) else out
            self.compute_done_events[s].record(self.compute_stream)

            future = next_future

        t_lm0 = time.perf_counter()
        h = hidden if return_all_logits else hidden[:, -1:, :]
        h_fp32 = h.to(torch.float32)
        h_norm = (
            h_fp32 * torch.rsqrt(h_fp32.pow(2).mean(-1, keepdim=True) + self.rms_eps)
        ).to(h.dtype) * self.norm_weight

        logit_chunks: list[torch.Tensor] = []
        for chunk_cpu in self.lm_head_chunk_views:
            chunk_gpu = chunk_cpu.to(self.device, non_blocking=True)
            logit_chunks.append(F.linear(h_norm, chunk_gpu))
            del chunk_gpu
        logits = torch.cat(logit_chunks, dim=-1)
        del logit_chunks
        torch.cuda.synchronize(self.device)
        lm_head_ms = (time.perf_counter() - t_lm0) * 1000.0
        sweep_ms = (time.perf_counter() - t_sweep0) * 1000.0

        return logits, {
            "sweep_ms": sweep_ms,
            "lm_head_ms": lm_head_ms,
        }

    def close(self) -> None:
        self.executor.shutdown(wait=True)
        self._embed_slice = None
        if self._embed_file is not None:
            try:
                self._embed_file.__exit__(None, None, None)
            except Exception:
                pass
            self._embed_file = None
