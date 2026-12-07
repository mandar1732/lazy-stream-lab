"""Engine v3: Direct-NVMe Unbuffered Single-DMA Slab Streamer (LazyStreamEngineV3)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
from ctypes import wintypes
import gc
import json
import math
from pathlib import Path
import sys
import time

import bitsandbytes as bnb
import psutil
from safetensors import safe_open
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.cache_utils import DynamicCache
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer,
    Qwen3RMSNorm,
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

_DTYPE_MAP: dict[str, torch.dtype] = {
    "torch.bfloat16": torch.bfloat16,
    "BF16": torch.bfloat16,
    "torch.float16": torch.float16,
    "F16": torch.float16,
    "torch.float32": torch.float32,
    "F32": torch.float32,
    "torch.uint8": torch.uint8,
    "U8": torch.uint8,
    "torch.int8": torch.int8,
    "I8": torch.int8,
}

# Win32 API bindings for unbuffered FILE_FLAG_NO_BUFFERING NVMe reads
_GENERIC_READ = 0x80000000
_FILE_SHARE_READ = 0x00000001
_OPEN_EXISTING = 3
_FILE_FLAG_NO_BUFFERING = 0x20000000
_FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
_INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.CreateFileW.argtypes = [
    wintypes.LPCWSTR,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.LPVOID,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.HANDLE,
]
_kernel32.CreateFileW.restype = wintypes.HANDLE
_kernel32.ReadFile.argtypes = [
    wintypes.HANDLE,
    wintypes.LPVOID,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
    wintypes.LPVOID,
]
_kernel32.ReadFile.restype = wintypes.BOOL
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.CloseHandle.restype = wintypes.BOOL


def _read_slab_unbuffered(
    path_str: str, dst_ptr: int, slab_bytes: int, chunk_bytes: int = 16 * 1024 * 1024
) -> None:
    handle = _kernel32.CreateFileW(
        path_str,
        _GENERIC_READ,
        _FILE_SHARE_READ,
        None,
        _OPEN_EXISTING,
        _FILE_FLAG_NO_BUFFERING | _FILE_FLAG_SEQUENTIAL_SCAN,
        None,
    )
    if handle == _INVALID_HANDLE_VALUE:
        err = ctypes.get_last_error()
        raise OSError(err, f"CreateFileW failed on {path_str} (winerror={err})")

    try:
        offset = 0
        read_dw = wintypes.DWORD(0)
        while offset < slab_bytes:
            to_read = min(chunk_bytes, slab_bytes - offset)
            ok = _kernel32.ReadFile(
                handle,
                ctypes.c_void_p(dst_ptr + offset),
                to_read,
                ctypes.byref(read_dw),
                None,
            )
            if not ok:
                err = ctypes.get_last_error()
                raise OSError(
                    err, f"ReadFile failed on {path_str} at {offset} (winerror={err})"
                )
            if read_dw.value != to_read:
                raise IOError(
                    f"Short read on {path_str}: expected {to_read}, got {read_dw.value}"
                )
            offset += read_dw.value
    finally:
        _kernel32.CloseHandle(handle)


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


def _resolve_dense_arch_classes(
    config: object,
) -> tuple[type[nn.Module], type[nn.Module], type[nn.Module]]:
    """Resolve (DecoderLayer, RotaryEmbedding, RMSNorm) dynamically via transformers registry."""
    try:
        causal_cls = MODEL_FOR_CAUSAL_LM_MAPPING.get(type(config))
        if causal_cls is not None:
            mod = sys.modules.get(causal_cls.__module__)
            if mod is not None:
                decoder_cls = None
                rotary_cls = None
                norm_cls = None
                for attr_name in dir(mod):
                    obj = getattr(mod, attr_name, None)
                    if not isinstance(obj, type):
                        continue
                    if attr_name.endswith("DecoderLayer") and decoder_cls is None:
                        decoder_cls = obj
                    elif attr_name.endswith("RotaryEmbedding") and rotary_cls is None:
                        rotary_cls = obj
                    elif attr_name.endswith("RMSNorm") and norm_cls is None:
                        norm_cls = obj
                if decoder_cls is not None and rotary_cls is not None:
                    return decoder_cls, rotary_cls, norm_cls or Qwen3RMSNorm
    except Exception:
        pass
    return Qwen3DecoderLayer, Qwen3RotaryEmbedding, Qwen3RMSNorm


class LazyStreamEngineV3:
    """Direct-NVMe unbuffered slab-to-GPU single-DMA ping-pong streaming engine."""

    def __init__(
        self,
        model_dir: str | Path,
        slab_dir: str | Path,
        lm_head_chunks: int = 8,
        device: str = "cuda:0",
        ram_cache_layers: int = 0,
        min_free_ram_gib: float = 1.5,
        vram_pinned_layers: int = 0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.slab_dir = Path(slab_dir)
        self.lm_head_chunks = lm_head_chunks
        self.device = torch.device(device)

        manifest = json.loads((self.slab_dir / "manifest.json").read_text(encoding="utf-8"))
        self.num_hidden_layers = int(manifest["num_layers"])
        self.slab_bytes = int(manifest["slab_bytes"])
        assert self.slab_bytes % 4096 == 0, "slab_bytes must be 4096-byte aligned"

        self.config = AutoConfig.from_pretrained(str(self.model_dir))
        self.config._attn_implementation = "sdpa"
        self.rms_eps = float(getattr(self.config, "rms_norm_eps", 1e-6))

        tensor_layout: list[dict[str, object]] = manifest["tensor_layout"]
        layout_lin = [
            str(e["suffix"])[: -len(".weight.absmax")]
            for e in tensor_layout
            if str(e["suffix"]).endswith(".weight.absmax")
        ]
        self.linear_submodules: tuple[str, ...] = (
            tuple(layout_lin) if layout_lin else LINEAR_SUBMODULES
        )
        lin_w_set = {f"{sub}.weight" for sub in self.linear_submodules}
        layout_norm = [
            str(e["suffix"])[: -len(".weight")]
            for e in tensor_layout
            if str(e["suffix"]).endswith(".weight")
            and str(e["suffix"]) not in lin_w_set
        ]
        self.rmsnorm_submodules: tuple[str, ...] = (
            tuple(layout_norm) if layout_norm else RMSNORM_SUBMODULES
        )

        self._decoder_layer_cls, self._rotary_emb_cls, _ = _resolve_dense_arch_classes(
            self.config
        )

        # Memory-map embed_and_norm.safetensors so embed_tokens stays out of RAM on untied models
        embed_and_norm_path = Path(str(manifest["embed_and_norm_file"]))
        self._embed_file = safe_open(str(embed_and_norm_path), framework="pt", device="cpu")
        self._embed_file.__enter__()
        self._embed_slice = self._embed_file.get_slice("model.embed_tokens.weight")

        embed_keys = set(self._embed_file.keys())
        if "lm_head.weight" in embed_keys:
            lm_key = "lm_head.weight"
            self.tied_lm_head = False
        else:
            lm_key = "model.embed_tokens.weight"
            self.tied_lm_head = True

        # Clean Startup RAM: allocate ONE pinned tensor and copy in 8 row chunks
        lm_slice = self._embed_file.get_slice(lm_key)
        lm_shape = tuple(int(d) for d in lm_slice.get_shape())
        lm_dtype = _DTYPE_MAP[str(lm_slice.get_dtype())]
        try:
            self.lm_head_weight = torch.empty(lm_shape, dtype=lm_dtype, pin_memory=True)
            self.lm_head_pinned = True
        except RuntimeError:
            self.lm_head_weight = torch.empty(lm_shape, dtype=lm_dtype)
            self.lm_head_pinned = False

        n_rows = lm_shape[0]
        row_step = max(1, (n_rows + 7) // 8)
        for r0 in range(0, n_rows, row_step):
            r1 = min(r0 + row_step, n_rows)
            self.lm_head_weight[r0:r1].copy_(lm_slice[r0:r1])
        gc.collect()

        self.lm_head_chunk_views = torch.chunk(
            self.lm_head_weight, self.lm_head_chunks, dim=0
        )
        self.norm_weight = self._embed_file.get_tensor("model.norm.weight").to(self.device)

        self.rotary_emb = self._rotary_emb_cls(config=self.config).to(self.device)

        self.slab_paths = [
            str((self.slab_dir / f"layer_{i:02d}.slab").resolve())
            for i in range(self.num_hidden_layers)
        ]

        # Pre-create per-layer 0-D float32 CUDA tensors for the nested_offset scalars
        raw_offsets: list[dict[str, float]] = manifest["layer_offsets"]
        self.gpu_layer_offsets: list[dict[str, torch.Tensor]] = []
        for i in range(self.num_hidden_layers):
            self.gpu_layer_offsets.append(
                {
                    sub: torch.tensor(
                        float(raw_offsets[i][sub]),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    for sub in self.linear_submodules
                }
            )

        # Allocate 2 contiguous GPU byte slabs + 2 persistent GPU decoder slots
        template_layer_path = Path(str(manifest["template_layer_file"]))
        layer0_state = load_file(str(template_layer_path), device="cpu")

        self.gpu_slabs = [
            torch.empty(self.slab_bytes, dtype=torch.uint8, device=self.device)
            for _ in range(2)
        ]
        self.slots: list[nn.Module] = []
        self._slot_quant_states: list[list[tuple[object, str]]] = []

        for s in range(2):
            slot = self._build_initialized_slot(layer0_state)
            self._rebind_slot_to_gpu_slab(slot, self.gpu_slabs[s], tensor_layout)
            self.slots.append(slot)
            qs_list: list[tuple[object, str]] = []
            for sub in self.linear_submodules:
                mod = _get_submodule(slot, sub)
                qs_list.append((mod.weight.quant_state, sub))
            self._slot_quant_states.append(qs_list)

        del layer0_state
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

        # Allocate 2 reusable 4096-byte aligned CUDA-pinned CPU slabs for unbuffered NVMe DMA
        self._cpu_slab_raws = [
            torch.empty(self.slab_bytes + 4096, dtype=torch.uint8, pin_memory=True)
            for _ in range(2)
        ]
        self.cpu_slabs: list[torch.Tensor] = []
        self._cpu_slab_ptrs: list[int] = []
        for raw in self._cpu_slab_raws:
            pad = (4096 - (raw.data_ptr() % 4096)) % 4096
            aligned = raw[pad : pad + self.slab_bytes]
            assert aligned.data_ptr() % 4096 == 0
            self.cpu_slabs.append(aligned)
            self._cpu_slab_ptrs.append(int(aligned.data_ptr()))

        # Optional VRAM-Pinned Hot Layers (pre-loaded ONCE into GPU byte slabs)
        self.pinned_vram_slabs: list[torch.Tensor] = []
        target_pin = min(max(0, int(vram_pinned_layers)), self.num_hidden_layers)
        for i in range(target_pin):
            _read_slab_unbuffered(
                self.slab_paths[i],
                self._cpu_slab_ptrs[0],
                self.slab_bytes,
            )
            v_slab = torch.empty(self.slab_bytes, dtype=torch.uint8, device=self.device)
            v_slab.copy_(self.cpu_slabs[0])
            self.pinned_vram_slabs.append(v_slab)
        self.actual_pinned_vram_layers = len(self.pinned_vram_slabs)
        if self.actual_pinned_vram_layers > 0:
            torch.cuda.synchronize(self.device)

        # Safe RAM Hot-Layer Cache (normal pageable CPU RAM, leaving >= min_free_ram_gib free)
        self.ram_layer_cache: dict[int, torch.Tensor] = {}
        self.actual_ram_layers = 0
        if ram_cache_layers > 0:
            avail_bytes = int(psutil.virtual_memory().available)
            min_free_bytes = int(min_free_ram_gib * (1024 ** 3))
            headroom = max(0, avail_bytes - min_free_bytes)
            max_safe_layers = headroom // self.slab_bytes
            start_l = self.actual_pinned_vram_layers
            target_layers = min(
                int(ram_cache_layers),
                max(0, self.num_hidden_layers - start_l),
                int(max_safe_layers),
            )
            for i in range(start_l, start_l + target_layers):
                _read_slab_unbuffered(
                    self.slab_paths[i],
                    self._cpu_slab_ptrs[0],
                    self.slab_bytes,
                )
                buf = torch.empty(self.slab_bytes, dtype=torch.uint8)
                buf.copy_(self.cpu_slabs[0])
                self.ram_layer_cache[i] = buf
            self.actual_ram_layers = len(self.ram_layer_cache)

        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.compute_stream = torch.cuda.current_stream(self.device)
        self.copy_done_events = [torch.cuda.Event(), torch.cuda.Event()]
        self.compute_done_events = [torch.cuda.Event(), torch.cuda.Event()]
        self.executor = ThreadPoolExecutor(max_workers=1)
        self._worker_device_set = False

    def _build_initialized_slot(
        self, layer0_state: dict[str, torch.Tensor]
    ) -> nn.Module:
        with torch.device("meta"):
            layer = self._decoder_layer_cls(self.config, layer_idx=0)

        for sub in self.linear_submodules:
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
        for sub in self.rmsnorm_submodules:
            mod = _get_submodule(layer, sub)
            mod.weight = nn.Parameter(
                layer0_state[f"{p0}{sub}.weight"].to(self.device), requires_grad=False
            )

        for sub in self.linear_submodules:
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

    def _rebind_slot_to_gpu_slab(
        self,
        slot: nn.Module,
        gpu_slab: torch.Tensor,
        tensor_layout: list[dict[str, object]],
    ) -> None:
        views: dict[str, tuple[torch.Tensor, int]] = {}
        slab_base = gpu_slab.data_ptr()

        for entry in tensor_layout:
            suf = str(entry["suffix"])
            off = int(entry["offset"])  # type: ignore[arg-type]
            nbytes = int(entry["nbytes"])  # type: ignore[arg-type]
            shape = tuple(int(d) for d in entry["shape"])  # type: ignore[attr-defined]
            dtype = _DTYPE_MAP[str(entry["dtype"])]
            view_t = gpu_slab[off : off + nbytes].view(dtype).reshape(shape)
            assert view_t.data_ptr() == slab_base + off, (
                f"Zero-copy view ptr mismatch for {suf}"
            )
            views[suf] = (view_t, off)

        for sub in self.rmsnorm_submodules:
            mod = _get_submodule(slot, sub)
            v, _ = views[f"{sub}.weight"]
            mod.weight = nn.Parameter(v, requires_grad=False)

        for sub in self.linear_submodules:
            mod = _get_submodule(slot, sub)
            w_view, w_off = views[f"{sub}.weight"]
            abs_view, abs_off = views[f"{sub}.weight.absmax"]
            nabs_view, nabs_off = views[f"{sub}.weight.nested_absmax"]

            mod.weight.data = w_view
            mod.weight.quant_state.absmax = abs_view
            mod.weight.quant_state.state2.absmax = nabs_view

            assert mod.weight.data.data_ptr() == slab_base + w_off
            assert mod.weight.quant_state.absmax.data_ptr() == slab_base + abs_off
            assert mod.weight.quant_state.state2.absmax.data_ptr() == slab_base + nabs_off

    def _read_slab_worker(
        self, layer_idx: int, buf_idx: int, wait_copy_event: bool
    ) -> int:
        if not self._worker_device_set:
            torch.cuda.set_device(self.device)
            self._worker_device_set = True
        if wait_copy_event:
            self.copy_done_events[buf_idx].synchronize()

        if layer_idx in self.ram_layer_cache:
            self.cpu_slabs[buf_idx].copy_(self.ram_layer_cache[layer_idx])
        else:
            _read_slab_unbuffered(
                self.slab_paths[layer_idx],
                self._cpu_slab_ptrs[buf_idx],
                self.slab_bytes,
            )
        return buf_idx

    def compute_h_norm(self, h: torch.Tensor) -> torch.Tensor:
        h_fp32 = h.to(torch.float32)
        return (
            h_fp32 * torch.rsqrt(h_fp32.pow(2).mean(-1, keepdim=True) + self.rms_eps)
        ).to(h.dtype) * self.norm_weight

    def _compute_lm_head(
        self, h: torch.Tensor, return_argmax_only: bool = False
    ) -> torch.Tensor:
        h_norm = self.compute_h_norm(h)

        if return_argmax_only:
            best_vals = torch.full(
                h_norm.shape[:2], float("-inf"), device=self.device, dtype=h_norm.dtype
            )
            best_ids = torch.zeros(
                h_norm.shape[:2], device=self.device, dtype=torch.long
            )
            v_start = 0
            for chunk_cpu in self.lm_head_chunk_views:
                v_size = int(chunk_cpu.shape[0])
                chunk_gpu = chunk_cpu.to(self.device, non_blocking=True)
                chunk_logits = F.linear(h_norm, chunk_gpu)
                c_vals, c_idx = chunk_logits.max(dim=-1)
                mask = c_vals > best_vals
                best_vals = torch.where(mask, c_vals, best_vals)
                best_ids = torch.where(mask, c_idx + v_start, best_ids)
                del chunk_logits, chunk_gpu
                v_start += v_size
            return best_ids

        logit_chunks: list[torch.Tensor] = []
        for chunk_cpu in self.lm_head_chunk_views:
            chunk_gpu = chunk_cpu.to(self.device, non_blocking=True)
            logit_chunks.append(F.linear(h_norm, chunk_gpu))
            del chunk_gpu
        logits = torch.cat(logit_chunks, dim=-1)
        del logit_chunks
        return logits

    @torch.no_grad()
    def compute_tree_verification_probs(
        self,
        h_norm: torch.Tensor,
        child_token_ids_per_node: list[list[int]],
        temperature: float = 0.6,
        top_p: float = 1.0,
    ) -> list[list[float]]:
        """2-pass streaming chunked softmax extracting exact p_target(c | u) (<160 MiB VRAM)."""
        assert temperature > 0.0
        h2d = h_norm[0] if h_norm.dim() == 3 else h_norm
        m_nodes = int(h2d.shape[0])
        assert len(child_token_ids_per_node) == m_nodes

        row_max = torch.empty((m_nodes,), device=self.device, dtype=torch.float32)
        row_sum_exp = torch.zeros((m_nodes,), device=self.device, dtype=torch.float32)
        child_scaled: dict[tuple[int, int], float] = {}

        inv_temp = 1.0 / float(temperature)
        v_start = 0
        for chunk_cpu in self.lm_head_chunk_views:
            v_size = int(chunk_cpu.shape[0])
            v_end = v_start + v_size
            chunk_gpu = chunk_cpu.to(self.device, non_blocking=True)
            chunk_logits = F.linear(h2d, chunk_gpu).float()
            chunk_logits.mul_(inv_temp)

            c_max = chunk_logits.max(dim=-1).values
            if v_start == 0:
                row_max.copy_(c_max)
                row_sum_exp = torch.exp(chunk_logits - row_max.unsqueeze(-1)).sum(dim=-1)
            else:
                new_max = torch.maximum(row_max, c_max)
                row_sum_exp = row_sum_exp * torch.exp(row_max - new_max) + torch.exp(
                    chunk_logits - new_max.unsqueeze(-1)
                ).sum(dim=-1)
                row_max = new_max

            u_idx: list[int] = []
            c_idx: list[int] = []
            pairs: list[tuple[int, int]] = []
            for u, c_toks in enumerate(child_token_ids_per_node):
                for k, tok in enumerate(c_toks):
                    if v_start <= tok < v_end:
                        u_idx.append(u)
                        c_idx.append(tok - v_start)
                        pairs.append((u, k))
            if pairs:
                vals = chunk_logits[
                    torch.tensor(u_idx, device=self.device, dtype=torch.long),
                    torch.tensor(c_idx, device=self.device, dtype=torch.long),
                ].tolist()
                for pair, val in zip(pairs, vals):
                    child_scaled[pair] = float(val)

            del chunk_logits, chunk_gpu
            v_start = v_end

        row_max_l = row_max.tolist()
        row_sum_l = row_sum_exp.tolist()
        probs_out: list[list[float]] = []
        for u, c_toks in enumerate(child_token_ids_per_node):
            rm = float(row_max_l[u])
            rse = float(row_sum_l[u])
            probs_out.append(
                [math.exp(child_scaled[(u, k)] - rm) / rse for k in range(len(c_toks))]
            )
        return probs_out

    @torch.no_grad()
    def compute_single_row_probs(
        self, h_norm_row: torch.Tensor, temperature: float = 0.6
    ) -> torch.Tensor:
        """Compute exact full-vocab float32 softmax probabilities for 1 node (~600 KB VRAM)."""
        assert temperature > 0.0
        row_in = h_norm_row.reshape(1, 1, -1)
        chunks: list[torch.Tensor] = []
        for chunk_cpu in self.lm_head_chunk_views:
            chunk_gpu = chunk_cpu.to(self.device, non_blocking=True)
            chunks.append(F.linear(row_in, chunk_gpu).float().view(-1))
            del chunk_gpu
        logits_1d = torch.cat(chunks, dim=0)
        del chunks
        logits_1d.mul_(1.0 / float(temperature))
        return torch.softmax(logits_1d, dim=-1)

    @torch.no_grad()
    def forward_tokens(
        self,
        input_ids: torch.Tensor,
        past_key_values: DynamicCache,
        return_all_logits: bool = False,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        probe_layers: set[int] | list[int] | tuple[int, ...] | None = None,
        return_argmax_only: bool = False,
        return_hidden_norm: bool = False,
    ) -> tuple[torch.Tensor, dict[str, object]]:
        t_sweep0 = time.perf_counter()
        past_len = past_key_values.get_seq_length()
        q_len = int(input_ids.shape[1])

        ids = input_ids[0].tolist()
        hidden = (
            torch.stack([self._embed_slice[int(tid)] for tid in ids], dim=0)
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
        )
        if position_ids is None:
            position_ids = torch.arange(
                past_len, past_len + q_len, device=self.device, dtype=torch.long
            ).unsqueeze(0)
        else:
            position_ids = position_ids.to(device=self.device, dtype=torch.long)

        position_embeddings = self.rotary_emb(hidden, position_ids)

        if attention_mask is None and q_len > 1:
            kv_len = past_len + q_len
            attention_mask = torch.full(
                (1, 1, q_len, kv_len),
                torch.finfo(torch.bfloat16).min,
                device=self.device,
                dtype=torch.bfloat16,
            )
            attention_mask = torch.triu(attention_mask, diagonal=past_len + 1)

        probe_set = set(probe_layers) if probe_layers is not None else set()
        probes: dict[int, tuple[int, float, float]] = {}

        n_pinned = self.actual_pinned_vram_layers
        future: Future[int] | None = None
        if n_pinned == 0:
            future = self.executor.submit(self._read_slab_worker, 0, 0, False)

        for i in range(self.num_hidden_layers):
            if i < n_pinned:
                s = i % 2
                if i == n_pinned - 1 and n_pinned < self.num_hidden_layers:
                    future = self.executor.submit(
                        self._read_slab_worker, n_pinned, n_pinned % 2, False
                    )
                self.gpu_slabs[s].copy_(self.pinned_vram_slabs[i])
            else:
                assert future is not None
                s = future.result()

                if i + 1 < self.num_hidden_layers:
                    next_s = 1 - s
                    next_future: Future[int] | None = self.executor.submit(
                        self._read_slab_worker,
                        i + 1,
                        next_s,
                        (i + 1) >= (n_pinned + 2),
                    )
                else:
                    next_future = None

                with torch.cuda.stream(self.copy_stream):
                    if i >= 2:
                        self.copy_stream.wait_event(self.compute_done_events[s])
                    self.gpu_slabs[s].copy_(self.cpu_slabs[s], non_blocking=True)
                    self.copy_done_events[s].record(self.copy_stream)

                self.compute_stream.wait_event(self.copy_done_events[s])
                future = next_future

            # Update scalar nested_offset references (pre-allocated CUDA tensors)
            offsets_i = self.gpu_layer_offsets[i]
            for qs, sub in self._slot_quant_states[s]:
                qs.offset = offsets_i[sub]  # type: ignore[attr-defined]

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

            if i in probe_set:
                p_logits = self._compute_lm_head(hidden[:, -1:, :])[0, 0].float()
                p_probs = torch.softmax(p_logits, dim=-1)
                top2_v, top2_i = torch.topk(p_probs, k=2)
                probes[i] = (
                    int(top2_i[0].item()),
                    float(top2_v[0].item()),
                    float((top2_v[0] - top2_v[1]).item()),
                )
                del p_logits, p_probs

        t_lm0 = time.perf_counter()
        h = hidden if return_all_logits else hidden[:, -1:, :]
        if return_hidden_norm:
            out_tensor = self.compute_h_norm(h)
        else:
            out_tensor = self._compute_lm_head(h, return_argmax_only=return_argmax_only)
        torch.cuda.synchronize(self.device)
        lm_head_ms = (time.perf_counter() - t_lm0) * 1000.0
        sweep_ms = (time.perf_counter() - t_sweep0) * 1000.0

        ram_layers_read = sum(
            1 for idx in range(n_pinned, self.num_hidden_layers) if idx in self.ram_layer_cache
        )
        ssd_layers_read = self.num_hidden_layers - n_pinned - ram_layers_read
        timing_dict: dict[str, object] = {
            "sweep_ms": sweep_ms,
            "lm_head_ms": lm_head_ms,
            "pinned_vram_layers_read": n_pinned,
            "ram_layers_read": ram_layers_read,
            "ssd_layers_read": ssd_layers_read,
        }
        if probe_layers is not None:
            timing_dict["probes"] = probes
        return out_tensor, timing_dict

    def close(self) -> None:
        self.executor.shutdown(wait=True)
        self.pinned_vram_slabs.clear()
        self.ram_layer_cache.clear()
        self._embed_slice = None
        if self._embed_file is not None:
            try:
                self._embed_file.__exit__(None, None, None)
            except Exception:
                pass
            self._embed_file = None
