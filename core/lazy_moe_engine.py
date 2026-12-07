"""Path B Phase 5: Frequency-Aware L1 Cache (lfu_probation) + Subtree Sunk-Cost EV-EBAT Engine."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
from ctypes import wintypes
import gc
import json
from pathlib import Path
import time
from typing import Any

import bitsandbytes as bnb
import psutil
from safetensors import safe_open
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeAttention,
    Qwen3MoeRMSNorm,
    Qwen3MoeRotaryEmbedding,
)

EXPERT_LINEAR_SUBMODULES = ("gate_proj", "up_proj", "down_proj")
ATTN_LINEAR_SUBMODULES = ("q_proj", "k_proj", "v_proj", "o_proj")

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

# Win32 API bindings for unbuffered random-offset NVMe reads
_GENERIC_READ = 0x80000000
_FILE_SHARE_READ = 0x00000001
_OPEN_EXISTING = 3
_FILE_FLAG_NO_BUFFERING = 0x20000000
_INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
_FILE_BEGIN = 0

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
_kernel32.SetFilePointerEx.argtypes = [
    wintypes.HANDLE,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
    wintypes.DWORD,
]
_kernel32.SetFilePointerEx.restype = wintypes.BOOL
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


def _read_expert_unbuffered(
    handle: int, offset_bytes: int, dst_ptr: int, nbytes: int
) -> None:
    new_pos = ctypes.c_int64(0)
    if not _kernel32.SetFilePointerEx(
        handle, ctypes.c_int64(offset_bytes), ctypes.byref(new_pos), _FILE_BEGIN
    ):
        err = ctypes.get_last_error()
        raise OSError(err, f"SetFilePointerEx failed at {offset_bytes} (winerror={err})")
    read_dw = wintypes.DWORD(0)
    if not _kernel32.ReadFile(
        handle, ctypes.c_void_p(dst_ptr), nbytes, ctypes.byref(read_dw), None
    ):
        err = ctypes.get_last_error()
        raise OSError(err, f"ReadFile failed at {offset_bytes} (winerror={err})")
    if read_dw.value != nbytes:
        raise IOError(f"Short read at {offset_bytes}: expected {nbytes}, got {read_dw.value}")


def _make_bnb_linear(
    state: dict[str, torch.Tensor],
    weight_key: str,
    in_features: int,
    out_features: int,
    device: torch.device,
) -> bnb.nn.Linear4bit:
    mod = bnb.nn.Linear4bit(
        in_features,
        out_features,
        bias=False,
        compute_dtype=torch.bfloat16,
        compress_statistics=True,
        quant_type="nf4",
    )
    stat_prefix = weight_key + "."
    stat_offset = len(stat_prefix)
    stats = {
        k[stat_offset:]: v for k, v in state.items() if k.startswith(stat_prefix)
    }
    mod.weight = bnb.nn.Params4bit.from_prequantized(
        data=state[weight_key],
        quantized_stats=stats,
        requires_grad=False,
        device=device,
        module=mod,
    )
    return mod


class _ExpertSlot(nn.Module):
    """Reusable 3-linear NF4 MoE expert slot."""

    def __init__(
        self,
        gate_proj: bnb.nn.Linear4bit,
        up_proj: bnb.nn.Linear4bit,
        down_proj: bnb.nn.Linear4bit,
    ) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj


def build_tree_mask_and_pos_fast(
    parents: list[int],
    past_len: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = len(parents)
    assert m >= 1 and parents[0] == -1
    depths = [0] * m
    for i in range(1, m):
        assert 0 <= parents[i] < i, f"parents must be topological: {parents}"
        depths[i] = depths[parents[i]] + 1

    position_ids = torch.tensor(
        [[past_len + d for d in depths]], device=device, dtype=torch.long
    )
    mask = torch.full(
        (1, 1, m, past_len + m),
        torch.finfo(dtype).min,
        device=device,
        dtype=dtype,
    )
    if past_len > 0:
        mask[:, :, :, :past_len] = 0.0
    for i in range(m):
        u = i
        while u != -1:
            mask[0, 0, i, past_len + u] = 0.0
            u = parents[u]
    return mask, position_ids


def compact_moe_cache(
    cache: DynamicCache,
    old_len: int,
    accepted_orig_ids: list[int],
    layer_kv_orig_ids: list[list[int]],
) -> None:
    """Per-layer KV cache compaction for mid-sweep branch shedding."""
    if not cache.layers or cache.layers[0].keys is None:
        return
    num_layers = len(layer_kv_orig_ids)
    assert len(cache.layers) >= num_layers
    dev = cache.layers[0].keys.device
    prefix_idx = list(range(old_len))
    for l_idx in range(num_layers):
        layer = cache.layers[l_idx]
        if layer.keys is None:
            continue
        pos_map = {orig_id: pos for pos, orig_id in enumerate(layer_kv_orig_ids[l_idx])}
        keep_list = prefix_idx + [old_len + pos_map[oid] for oid in accepted_orig_ids]
        keep_idx = torch.tensor(keep_list, device=dev, dtype=torch.long)
        layer.keys = layer.keys.index_select(-2, keep_idx)
        layer.values = layer.values.index_select(-2, keep_idx)
    expected_len = old_len + len(accepted_orig_ids)
    assert cache.get_seq_length() == expected_len, (
        f"compact_moe_cache mismatch: expected {expected_len}, got {cache.get_seq_length()}"
    )


class LazyMoEEngine:
    """Permanent GPU Attn/Routers + Frequency-Aware L1 + Direct NVMe + Subtree Sunk-Cost EV-EBAT."""

    def __init__(
        self,
        model_dir: str | Path,
        slab_dir: str | Path,
        lm_head_chunks: int = 4,
        vram_cache_experts: int | None = None,
        vram_slots_per_layer: int | None = 3,
        ram_slots_per_layer: int = 16,
        min_free_ram_gib: float = 2.2,
        cache_policy: str = "lru",
        device: str = "cuda:0",
    ) -> None:
        assert cache_policy in ("lru", "lfu_probation"), (
            f"Unsupported cache_policy: {cache_policy}"
        )
        self.model_dir = Path(model_dir)
        self.slab_dir = Path(slab_dir)
        self.lm_head_chunks = lm_head_chunks
        self.cache_policy = cache_policy
        self.device = torch.device(device)

        manifest = json.loads((self.slab_dir / "manifest.json").read_text(encoding="utf-8"))
        self.num_hidden_layers = int(manifest["num_layers"])
        self.num_experts = int(manifest["num_experts"])
        self.num_experts_per_tok = int(manifest["num_experts_per_tok"])
        self.expert_slab_bytes = int(manifest["expert_slab_bytes"])
        assert self.expert_slab_bytes % 4096 == 0

        self.config = AutoConfig.from_pretrained(str(self.model_dir))
        self.config._attn_implementation = "sdpa"
        self.rms_eps = float(self.config.rms_norm_eps)
        self.norm_topk_prob = bool(getattr(self.config, "norm_topk_prob", True))
        self.hidden_size = int(self.config.hidden_size)
        self.moe_intermediate_size = int(self.config.moe_intermediate_size)
        self.head_dim = int(
            getattr(self.config, "head_dim", self.hidden_size // self.config.num_attention_heads)
        )

        # Cache configuration: per-layer segmented (default) vs legacy global mode
        if vram_slots_per_layer is None:
            self.segmented_cache = False
            self.vram_slots_per_layer = 0
            self.ram_slots_per_layer = 0
            self.actual_ram_slots_per_layer = 0
            self.vram_cache_experts = int(128 if vram_cache_experts is None else vram_cache_experts)
        else:
            self.segmented_cache = True
            self.vram_slots_per_layer = max(0, int(vram_slots_per_layer))
            self.ram_slots_per_layer = max(0, int(ram_slots_per_layer))
            self.vram_cache_experts = self.vram_slots_per_layer * self.num_hidden_layers
            self.actual_ram_slots_per_layer = 0

        # 1. Mmap embed_tokens + clean 4-slice pinned lm_head + GPU norm
        embed_path = Path(str(manifest["embed_and_norm_file"]))
        self._embed_file = safe_open(str(embed_path), framework="pt", device="cpu")
        self._embed_file.__enter__()
        self._embed_slice = self._embed_file.get_slice("model.embed_tokens.weight")

        embed_keys = set(self._embed_file.keys())
        lm_key = "lm_head.weight" if "lm_head.weight" in embed_keys else "model.embed_tokens.weight"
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
        row_step = max(1, (n_rows + 3) // 4)
        for r0 in range(0, n_rows, row_step):
            r1 = min(r0 + row_step, n_rows)
            self.lm_head_weight[r0:r1].copy_(lm_slice[r0:r1])
        gc.collect()

        self.lm_head_chunk_views = torch.chunk(
            self.lm_head_weight, self.lm_head_chunks, dim=0
        )
        self.norm_weight = self._embed_file.get_tensor("model.norm.weight").to(self.device)

        # 2. Permanent GPU Attention + Routers across all 48 layers (~453 MiB VRAM)
        self.rotary_emb = Qwen3MoeRotaryEmbedding(config=self.config).to(self.device)
        attn_state = load_file(str(manifest["attn_and_routers_file"]), device="cpu")

        self.input_norms: nn.ModuleList = nn.ModuleList()
        self.post_norms: nn.ModuleList = nn.ModuleList()
        self.attns: nn.ModuleList = nn.ModuleList()
        self.routers: nn.ModuleList = nn.ModuleList()

        q_out = int(self.config.num_attention_heads) * self.head_dim
        kv_out = int(self.config.num_key_value_heads) * self.head_dim
        attn_dims = {
            "q_proj": (self.hidden_size, q_out),
            "k_proj": (self.hidden_size, kv_out),
            "v_proj": (self.hidden_size, kv_out),
            "o_proj": (q_out, self.hidden_size),
        }

        for l_idx in range(self.num_hidden_layers):
            p = f"model.layers.{l_idx}."
            in_norm = Qwen3MoeRMSNorm(self.hidden_size, eps=self.rms_eps)
            in_norm.weight = nn.Parameter(
                attn_state[f"{p}input_layernorm.weight"].to(self.device), requires_grad=False
            )
            self.input_norms.append(in_norm)

            post_norm = Qwen3MoeRMSNorm(self.hidden_size, eps=self.rms_eps)
            post_norm.weight = nn.Parameter(
                attn_state[f"{p}post_attention_layernorm.weight"].to(self.device),
                requires_grad=False,
            )
            self.post_norms.append(post_norm)

            with torch.device("meta"):
                attn_mod = Qwen3MoeAttention(self.config, layer_idx=l_idx)
            attn_mod.q_norm.weight = nn.Parameter(
                attn_state[f"{p}self_attn.q_norm.weight"].to(self.device), requires_grad=False
            )
            attn_mod.k_norm.weight = nn.Parameter(
                attn_state[f"{p}self_attn.k_norm.weight"].to(self.device), requires_grad=False
            )
            for sub, (in_f, out_f) in attn_dims.items():
                setattr(
                    attn_mod,
                    sub,
                    _make_bnb_linear(
                        attn_state, f"{p}self_attn.{sub}.weight", in_f, out_f, self.device
                    ),
                )
            attn_mod.eval()
            self.attns.append(attn_mod)

            router_mod = _make_bnb_linear(
                attn_state,
                f"{p}mlp.gate.weight",
                self.hidden_size,
                self.num_experts,
                self.device,
            )
            router_mod.eval()
            self.routers.append(router_mod)

        del attn_state
        gc.collect()

        # 3. Dual ping-pong GPU expert slots + zero-copy slab views
        tmpl_state = load_file(str(manifest["expert_template_file"]), device="cpu")
        tensor_layout: list[dict[str, object]] = manifest["tensor_layout"]

        self.gpu_expert_slabs = [
            torch.empty(self.expert_slab_bytes, dtype=torch.uint8, device=self.device)
            for _ in range(2)
        ]
        self.expert_slots: list[_ExpertSlot] = []
        self._slot_quant_states: list[list[tuple[object, int]]] = []

        e0_p = "model.layers.0.mlp.experts.0."
        exp_dims = {
            "gate_proj": (self.hidden_size, self.moe_intermediate_size),
            "up_proj": (self.hidden_size, self.moe_intermediate_size),
            "down_proj": (self.moe_intermediate_size, self.hidden_size),
        }
        for s in range(2):
            gate_m = _make_bnb_linear(
                tmpl_state, f"{e0_p}gate_proj.weight", *exp_dims["gate_proj"], self.device
            )
            up_m = _make_bnb_linear(
                tmpl_state, f"{e0_p}up_proj.weight", *exp_dims["up_proj"], self.device
            )
            down_m = _make_bnb_linear(
                tmpl_state, f"{e0_p}down_proj.weight", *exp_dims["down_proj"], self.device
            )
            slot = _ExpertSlot(gate_m, up_m, down_m)
            slot.eval()
            self._rebind_expert_slot(slot, self.gpu_expert_slabs[s], tensor_layout)
            self.expert_slots.append(slot)
            self._slot_quant_states.append(
                [
                    (getattr(slot, sub).weight.quant_state, j)
                    for j, sub in enumerate(EXPERT_LINEAR_SUBMODULES)
                ]
            )

        del tmpl_state
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

        # Single 73 KB GPU tensor holding all [48, 128, 3] nested_offset scalars
        raw_offs = manifest["layer_expert_offsets"]
        self._offsets_gpu_buf = torch.tensor(
            raw_offs, dtype=torch.float32, device=self.device
        )
        self.gpu_expert_offsets = [
            [
                [self._offsets_gpu_buf[l_idx, e_idx, j] for j in range(3)]
                for e_idx in range(self.num_experts)
            ]
            for l_idx in range(self.num_hidden_layers)
        ]

        # 4. Dual 4096-byte aligned CUDA-pinned CPU expert slabs + 48 Win32 Direct-NVMe handles
        self._cpu_slab_raws = [
            torch.empty(self.expert_slab_bytes + 4096, dtype=torch.uint8, pin_memory=True)
            for _ in range(2)
        ]
        self.cpu_expert_slabs: list[torch.Tensor] = []
        self._cpu_slab_ptrs: list[int] = []
        for raw in self._cpu_slab_raws:
            pad = (4096 - (raw.data_ptr() % 4096)) % 4096
            aligned = raw[pad : pad + self.expert_slab_bytes]
            assert aligned.data_ptr() % 4096 == 0
            self.cpu_expert_slabs.append(aligned)
            self._cpu_slab_ptrs.append(int(aligned.data_ptr()))

        self._layer_handles: list[int] = []
        for l_idx in range(self.num_hidden_layers):
            p_str = str((self.slab_dir / f"layer_{l_idx:02d}.experts.slab").resolve())
            h = _kernel32.CreateFileW(
                p_str,
                _GENERIC_READ,
                _FILE_SHARE_READ,
                None,
                _OPEN_EXISTING,
                _FILE_FLAG_NO_BUFFERING,
                None,
            )
            if h == _INVALID_HANDLE_VALUE:
                err = ctypes.get_last_error()
                raise OSError(err, f"CreateFileW failed on {p_str} (winerror={err})")
            self._layer_handles.append(int(h))

        # 5. Per-Layer L1 (LRU or LFU-Probation) + Inclusive L2 Pools (or Legacy Global Pool)
        self.vram_cache_pool: torch.Tensor | None = None
        self.lru: OrderedDict[tuple[int, int], int] = OrderedDict()
        self._free_cache_slots: list[int] = []

        self.l1_pool: torch.Tensor | None = None
        self.l1_lru: list[OrderedDict[int, int]] = [
            OrderedDict() for _ in range(self.num_hidden_layers)
        ]
        self._l1_free: list[list[int]] = [[] for _ in range(self.num_hidden_layers)]
        self.l1_hot: list[OrderedDict[int, int]] = [
            OrderedDict() for _ in range(self.num_hidden_layers)
        ]
        self.l1_probation: list[tuple[int, int] | None] = [
            None for _ in range(self.num_hidden_layers)
        ]
        self.l1_freq: list[dict[int, float]] = [
            {} for _ in range(self.num_hidden_layers)
        ]

        self.l2_pool: torch.Tensor | None = None
        self.l2_lru: list[OrderedDict[int, int]] = [
            OrderedDict() for _ in range(self.num_hidden_layers)
        ]
        self._l2_free: list[list[int]] = [[] for _ in range(self.num_hidden_layers)]

        if self.segmented_cache:
            if self.vram_slots_per_layer > 0:
                self.l1_pool = torch.empty(
                    (self.num_hidden_layers, self.vram_slots_per_layer, self.expert_slab_bytes),
                    dtype=torch.uint8,
                    device=self.device,
                )
            if self.ram_slots_per_layer > 0:
                gc.collect()
                avail_bytes = int(psutil.virtual_memory().available)
                min_free_bytes = int(min_free_ram_gib * (1024 ** 3))
                budget_bytes = max(0, avail_bytes - min_free_bytes)
                bytes_per_layer_slot = self.num_hidden_layers * self.expert_slab_bytes
                max_slots = budget_bytes // bytes_per_layer_slot
                self.actual_ram_slots_per_layer = min(self.ram_slots_per_layer, int(max_slots))
                if self.actual_ram_slots_per_layer > 0:
                    self.l2_pool = torch.empty(
                        (
                            self.num_hidden_layers,
                            self.actual_ram_slots_per_layer,
                            self.expert_slab_bytes,
                        ),
                        dtype=torch.uint8,
                    )
            self.reset_cache()
        else:
            if self.vram_cache_experts > 0:
                self.vram_cache_pool = torch.empty(
                    (self.vram_cache_experts, self.expert_slab_bytes),
                    dtype=torch.uint8,
                    device=self.device,
                )
            self._free_cache_slots = list(range(self.vram_cache_experts - 1, -1, -1))

        # 6. CUDA Streams, Pre-allocated Timing Events, & Background Worker Thread
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.compute_stream = torch.cuda.current_stream(self.device)
        self.copy_done_events = [torch.cuda.Event(), torch.cuda.Event()]
        self.compute_done_events = [torch.cuda.Event(), torch.cuda.Event()]
        self._gpu_slot_busy = [False, False]
        self._cpu_buf_copy_pending = [False, False]
        self._comp_ev_pool = [
            (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for _ in range(self.num_experts)
        ]
        self._h2d_ev_pool = [
            (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for _ in range(self.num_experts)
        ]
        self.executor = ThreadPoolExecutor(max_workers=1)
        self._worker_device_set = False

    def reset_cache(self) -> None:
        if self.segmented_cache:
            for l_idx in range(self.num_hidden_layers):
                self.l1_lru[l_idx].clear()
                self._l1_free[l_idx] = list(range(self.vram_slots_per_layer - 1, -1, -1))
                self.l1_hot[l_idx].clear()
                self.l1_probation[l_idx] = None
                self.l1_freq[l_idx].clear()
                self.l2_lru[l_idx].clear()
                self._l2_free[l_idx] = list(
                    range(self.actual_ram_slots_per_layer - 1, -1, -1)
                )
        else:
            self.lru.clear()
            self._free_cache_slots = list(range(self.vram_cache_experts - 1, -1, -1))

    def _decay_l1_frequencies(self) -> None:
        if not self.segmented_cache:
            return
        for l_idx in range(self.num_hidden_layers):
            freqs = self.l1_freq[l_idx]
            for e_id in list(freqs.keys()):
                freqs[e_id] *= 0.97

    def _use_probation_policy(self) -> bool:
        return (
            self.segmented_cache
            and self.cache_policy == "lfu_probation"
            and self.vram_slots_per_layer >= 3
        )

    def _rebind_expert_slot(
        self,
        slot: _ExpertSlot,
        gpu_slab: torch.Tensor,
        tensor_layout: list[dict[str, object]],
    ) -> None:
        slab_base = gpu_slab.data_ptr()
        views: dict[str, tuple[torch.Tensor, int]] = {}
        for entry in tensor_layout:
            suf = str(entry["suffix"])
            off = int(entry["offset"])  # type: ignore[arg-type]
            nbytes = int(entry["nbytes"])  # type: ignore[arg-type]
            shape = tuple(int(d) for d in entry["shape"])  # type: ignore[attr-defined]
            dtype = _DTYPE_MAP[str(entry["dtype"])]
            view_t = gpu_slab[off : off + nbytes].view(dtype).reshape(shape)
            assert view_t.data_ptr() == slab_base + off
            views[suf] = (view_t, off)

        for sub in EXPERT_LINEAR_SUBMODULES:
            mod = getattr(slot, sub)
            w_view, w_off = views[f"{sub}.weight"]
            abs_view, abs_off = views[f"{sub}.weight.absmax"]
            nabs_view, nabs_off = views[f"{sub}.weight.nested_absmax"]
            mod.weight.data = w_view
            mod.weight.quant_state.absmax = abs_view
            mod.weight.quant_state.state2.absmax = nabs_view
            assert mod.weight.data.data_ptr() == slab_base + w_off
            assert mod.weight.quant_state.absmax.data_ptr() == slab_base + abs_off
            assert mod.weight.quant_state.state2.absmax.data_ptr() == slab_base + nabs_off

    def _host_worker(
        self,
        layer_idx: int,
        kind: str,
        expert_idx: int,
        l2_slot: int,
        buf_idx: int,
        wait_copy: bool,
    ) -> tuple[int, float]:
        if not self._worker_device_set:
            torch.cuda.set_device(self.device)
            self._worker_device_set = True
        if wait_copy:
            self.copy_done_events[buf_idx].synchronize()
        t0 = time.perf_counter()
        if kind == "l2":
            assert self.l2_pool is not None
            self.cpu_expert_slabs[buf_idx].copy_(self.l2_pool[layer_idx, l2_slot])
        else:
            _read_expert_unbuffered(
                self._layer_handles[layer_idx],
                expert_idx * self.expert_slab_bytes,
                self._cpu_slab_ptrs[buf_idx],
                self.expert_slab_bytes,
            )
            if self.l2_pool is not None and l2_slot >= 0:
                self.l2_pool[layer_idx, l2_slot].copy_(self.cpu_expert_slabs[buf_idx])
        return buf_idx, (time.perf_counter() - t0) * 1000.0

    def _run_expert_slot(
        self,
        slot_idx: int,
        layer_idx: int,
        expert_idx: int,
        norm_h: torch.Tensor,
        token_idx: torch.Tensor,
        top_k_pos: torch.Tensor,
        routing_weights: torch.Tensor,
        moe_out: torch.Tensor,
    ) -> None:
        offs = self.gpu_expert_offsets[layer_idx][expert_idx]
        for qs, j in self._slot_quant_states[slot_idx]:
            qs.offset = offs[j]  # type: ignore[attr-defined]

        slot = self.expert_slots[slot_idx]
        x_e = norm_h[token_idx]
        h_mid = F.silu(slot.gate_proj(x_e)) * slot.up_proj(x_e)
        exp_out = slot.down_proj(h_mid)
        exp_out = exp_out * routing_weights[token_idx, top_k_pos, None]
        moe_out.index_add_(0, token_idx, exp_out.to(moe_out.dtype))

    def _reserve_l2_slot_for_miss(
        self, layer_idx: int, expert_idx: int, protected_eids: set[int]
    ) -> int:
        if self.l2_pool is None:
            return -1
        l2_map = self.l2_lru[layer_idx]
        if expert_idx in l2_map:
            l2_map.move_to_end(expert_idx)
            return l2_map[expert_idx]
        free_list = self._l2_free[layer_idx]
        if free_list:
            slot = free_list.pop()
        else:
            slot = -1
            for k in l2_map:
                if k not in protected_eids:
                    slot = l2_map.pop(k)
                    break
            if slot < 0:
                _, slot = l2_map.popitem(last=False)
        l2_map[expert_idx] = slot
        return slot

    def _touch_l1_hit(self, layer_idx: int, expert_idx: int) -> None:
        self.l1_lru[layer_idx].move_to_end(expert_idx)
        if not self._use_probation_policy():
            return
        hot_map = self.l1_hot[layer_idx]
        if expert_idx in hot_map:
            hot_map.move_to_end(expert_idx)
            return
        prob = self.l1_probation[layer_idx]
        if prob is not None and prob[0] == expert_idx:
            p_slot = prob[1]
            hot_cap = self.vram_slots_per_layer - 1
            if len(hot_map) < hot_cap:
                self.l1_probation[layer_idx] = None
                hot_map[expert_idx] = p_slot
            else:
                freqs = self.l1_freq[layer_idx]
                e_min = min(hot_map, key=lambda k: freqs.get(k, 0.0))
                if freqs.get(expert_idx, 0.0) > freqs.get(e_min, 0.0):
                    h_slot = hot_map.pop(e_min)
                    hot_map[expert_idx] = p_slot
                    self.l1_probation[layer_idx] = (e_min, h_slot)

    def _l1_promote_gpu_only(
        self,
        layer_idx: int,
        expert_idx: int,
        src_gpu_slab: torch.Tensor,
    ) -> None:
        """Zero-D2H GPU->GPU L1 VRAM promotion (supports LRU or LFU-Probation)."""
        if self.l1_pool is None:
            return
        l1_map = self.l1_lru[layer_idx]
        if expert_idx in l1_map:
            self._touch_l1_hit(layer_idx, expert_idx)
            return

        if not self._use_probation_policy():
            if self._l1_free[layer_idx]:
                l1_slot = self._l1_free[layer_idx].pop()
            else:
                _, l1_slot = l1_map.popitem(last=False)
            self.l1_pool[layer_idx, l1_slot].copy_(src_gpu_slab)
            l1_map[expert_idx] = l1_slot
            return

        hot_map = self.l1_hot[layer_idx]
        hot_cap = self.vram_slots_per_layer - 1
        if self._l1_free[layer_idx]:
            l1_slot = self._l1_free[layer_idx].pop()
            self.l1_pool[layer_idx, l1_slot].copy_(src_gpu_slab)
            l1_map[expert_idx] = l1_slot
            if len(hot_map) < hot_cap:
                hot_map[expert_idx] = l1_slot
            else:
                self.l1_probation[layer_idx] = (expert_idx, l1_slot)
            return

        prob = self.l1_probation[layer_idx]
        assert prob is not None
        prob_e, prob_slot = prob
        freqs = self.l1_freq[layer_idx]
        e_min = min(hot_map, key=lambda k: freqs.get(k, 0.0))

        del l1_map[prob_e]
        self.l1_pool[layer_idx, prob_slot].copy_(src_gpu_slab)
        l1_map[expert_idx] = prob_slot

        if freqs.get(expert_idx, 0.0) > freqs.get(e_min, 0.0):
            h_slot = hot_map.pop(e_min)
            hot_map[expert_idx] = prob_slot
            self.l1_probation[layer_idx] = (e_min, h_slot)
        else:
            self.l1_probation[layer_idx] = (expert_idx, prob_slot)

    def _legacy_cache_insert_on_compute(
        self, layer_idx: int, expert_idx: int, src_gpu_slab: torch.Tensor
    ) -> None:
        if self.vram_cache_pool is None:
            return
        key = (layer_idx, expert_idx)
        if key in self.lru:
            self.lru.move_to_end(key)
            return
        if self._free_cache_slots:
            pool_slot = self._free_cache_slots.pop()
        else:
            _, pool_slot = self.lru.popitem(last=False)
        self.vram_cache_pool[pool_slot].copy_(src_gpu_slab)
        self.lru[key] = pool_slot

    def _execute_moe_layer(
        self,
        l_idx: int,
        expert_hit_ids: list[int],
        tok_lists: dict[int, list[int]],
        k_lists: dict[int, list[int]],
        norm_h: torch.Tensor,
        routing_weights: torch.Tensor,
        moe_out: torch.Tensor,
    ) -> dict[str, float | int]:
        # Increment aging frequency scores for every expert routed in this layer
        if self.segmented_cache:
            freqs = self.l1_freq[l_idx]
            for e_id in expert_hit_ids:
                freqs[e_id] = freqs.get(e_id, 0.0) + 1.0

        all_t: list[int] = []
        all_k: list[int] = []
        slices: dict[int, tuple[int, int]] = {}
        cur_pos = 0
        for e_id in expert_hit_ids:
            ts = tok_lists[e_id]
            ks = k_lists[e_id]
            n_items = len(ts)
            all_t.extend(ts)
            all_k.extend(ks)
            slices[e_id] = (cur_pos, cur_pos + n_items)
            cur_pos += n_items

        coords_gpu = torch.tensor(
            [all_t, all_k], dtype=torch.long
        ).to(self.device, non_blocking=True)
        tok_all = coords_gpu[0]
        k_all = coords_gpu[1]

        l1_hits: list[tuple[int, int]] = []
        l2_hits: list[tuple[int, int]] = []
        ssd_misses: list[int] = []

        if self.segmented_cache:
            l1_map = self.l1_lru[l_idx]
            l2_map = self.l2_lru[l_idx]
            for e_id in expert_hit_ids:
                s1 = l1_map.get(e_id)
                if s1 is not None:
                    l1_hits.append((e_id, s1))
                else:
                    s2 = l2_map.get(e_id) if self.l2_pool is not None else None
                    if s2 is not None:
                        l2_hits.append((e_id, s2))
                    else:
                        ssd_misses.append(e_id)
            l2_hit_eids = {e for e, _ in l2_hits}
            for e_id in l2_hit_eids:
                l2_map.move_to_end(e_id)
            host_queue: list[tuple[str, int, int]] = [
                ("l2", e_id, s2) for e_id, s2 in l2_hits
            ]
            for e_id in ssd_misses:
                new_l2_slot = self._reserve_l2_slot_for_miss(l_idx, e_id, l2_hit_eids)
                host_queue.append(("l3", e_id, new_l2_slot))
        else:
            for e_id in expert_hit_ids:
                sp = self.lru.get((l_idx, e_id))
                if sp is not None:
                    l1_hits.append((e_id, sp))
                else:
                    ssd_misses.append(e_id)
            host_queue = [("l3", e_id, -1) for e_id in ssd_misses]

        host_future: Future[tuple[int, float]] | None = None
        if host_queue:
            kind0, e0_id, slot0 = host_queue[0]
            wait_cp = self._cpu_buf_copy_pending[0]
            host_future = self.executor.submit(
                self._host_worker, l_idx, kind0, e0_id, slot0, 0, wait_cp
            )
            self._cpu_buf_copy_pending[0] = False

        ev_idx = 0
        h2d_idx = 0
        l1_ev_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = []
        host_ev_pairs: list[
            tuple[
                str,
                torch.cuda.Event,
                torch.cuda.Event,
                torch.cuda.Event,
                torch.cuda.Event,
                torch.cuda.Event,
                torch.cuda.Event,
            ]
        ] = []
        l2_wait_ms = 0.0
        ssd_wait_ms = 0.0

        # Tier 1: L1 VRAM Hits
        if l1_hits:
            for e_id, pool_slot in l1_hits:
                e0, e1, e2, _ = self._comp_ev_pool[ev_idx]
                ev_idx += 1
                a, b = slices[e_id]
                src_slab = (
                    self.l1_pool[l_idx, pool_slot]
                    if self.segmented_cache
                    else self.vram_cache_pool[pool_slot]  # type: ignore[index]
                )
                e0.record(self.compute_stream)
                self.gpu_expert_slabs[0].copy_(src_slab)
                e1.record(self.compute_stream)
                self._run_expert_slot(
                    0, l_idx, e_id, norm_h, tok_all[a:b], k_all[a:b], routing_weights, moe_out
                )
                e2.record(self.compute_stream)
                l1_ev_pairs.append((e0, e1, e2))
                if self.segmented_cache:
                    self._touch_l1_hit(l_idx, e_id)
                else:
                    self.lru.move_to_end((l_idx, e_id))
            self.compute_done_events[0].record(self.compute_stream)
            self._gpu_slot_busy[0] = True

        # Unified Background-Overlapped Host Queue (L2 RAM hits + L3 NVMe misses)
        n_hq = len(host_queue)
        for k, (kind, e_id, _) in enumerate(host_queue):
            assert host_future is not None
            c0, c1 = self._h2d_ev_pool[h2d_idx]
            h2d_idx += 1
            e0, e1, e2, e3 = self._comp_ev_pool[ev_idx]
            ev_idx += 1

            t_w0 = time.perf_counter()
            s, _ = host_future.result()
            exposed_w = (time.perf_counter() - t_w0) * 1000.0
            if kind == "l2":
                l2_wait_ms += exposed_w
            else:
                ssd_wait_ms += exposed_w

            if k + 1 < n_hq:
                next_s = 1 - s
                n_kind, n_eid, n_slot = host_queue[k + 1]
                wait_next = self._cpu_buf_copy_pending[next_s]
                host_future = self.executor.submit(
                    self._host_worker, l_idx, n_kind, n_eid, n_slot, next_s, wait_next
                )
                self._cpu_buf_copy_pending[next_s] = False
            else:
                host_future = None

            with torch.cuda.stream(self.copy_stream):
                if self._gpu_slot_busy[s]:
                    self.copy_stream.wait_event(self.compute_done_events[s])
                c0.record(self.copy_stream)
                self.gpu_expert_slabs[s].copy_(self.cpu_expert_slabs[s], non_blocking=True)
                c1.record(self.copy_stream)
                self.copy_done_events[s].record(self.copy_stream)
                self._cpu_buf_copy_pending[s] = True

            self.compute_stream.wait_event(self.copy_done_events[s])
            a, b = slices[e_id]
            e0.record(self.compute_stream)
            self._run_expert_slot(
                s, l_idx, e_id, norm_h, tok_all[a:b], k_all[a:b], routing_weights, moe_out
            )
            e1.record(self.compute_stream)
            e2.record(self.compute_stream)
            if self.segmented_cache:
                self._l1_promote_gpu_only(l_idx, e_id, self.gpu_expert_slabs[s])
            elif self.vram_cache_experts > 0:
                self._legacy_cache_insert_on_compute(l_idx, e_id, self.gpu_expert_slabs[s])
            e3.record(self.compute_stream)
            self.compute_done_events[s].record(self.compute_stream)
            self._gpu_slot_busy[s] = True
            host_ev_pairs.append((kind, c0, c1, e0, e1, e2, e3))

        self.compute_stream.synchronize()

        moe_l1_ms = 0.0
        moe_compute_ms = 0.0
        moe_l2_ms = l2_wait_ms
        moe_ssd_ms = ssd_wait_ms

        for e0, e1, e2 in l1_ev_pairs:
            moe_l1_ms += e0.elapsed_time(e1)
            moe_compute_ms += e1.elapsed_time(e2)
        for kind, c0, c1, e0, e1, e2, e3 in host_ev_pairs:
            xfer_ms = c0.elapsed_time(c1) + e2.elapsed_time(e3)
            if kind == "l2":
                moe_l2_ms += xfer_ms
            else:
                moe_ssd_ms += xfer_ms
            moe_compute_ms += e0.elapsed_time(e1)

        return {
            "l1_hits": len(l1_hits),
            "l2_hits": len(l2_hits),
            "ssd_cold_reads": len(ssd_misses),
            "moe_l1_ms": moe_l1_ms,
            "moe_l2_ms": moe_l2_ms,
            "moe_ssd_ms": moe_ssd_ms,
            "moe_compute_ms": moe_compute_ms,
        }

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

    @staticmethod
    def _group_selected_experts(
        sel_lists: list[list[int]],
    ) -> tuple[list[int], dict[int, list[int]], dict[int, list[int]]]:
        tok_lists: dict[int, list[int]] = {}
        k_lists: dict[int, list[int]] = {}
        for t_i, row in enumerate(sel_lists):
            for k_i, e_id in enumerate(row):
                if e_id not in tok_lists:
                    tok_lists[e_id] = [t_i]
                    k_lists[e_id] = [k_i]
                else:
                    tok_lists[e_id].append(t_i)
                    k_lists[e_id].append(k_i)
        hit_ids = sorted(tok_lists.keys())
        return hit_ids, tok_lists, k_lists

    @torch.no_grad()
    def forward_tokens(
        self,
        input_ids: torch.Tensor,
        past_key_values: DynamicCache,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        return_all_logits: bool = False,
        return_argmax_only: bool = False,
        debug_layer0_out: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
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

        total_unique_experts = 0
        total_l1_hits = 0
        total_l2_hits = 0
        total_ssd_reads = 0
        attn_router_ms = 0.0
        moe_ms = 0.0
        moe_l1_ms = 0.0
        moe_l2_ms = 0.0
        moe_ssd_ms = 0.0
        moe_compute_ms = 0.0
        layer0_hidden_out: torch.Tensor | None = None
        layer0_active_experts: list[int] = []

        for l_idx in range(self.num_hidden_layers):
            t_ar0 = time.perf_counter()
            residual = hidden
            norm_attn = self.input_norms[l_idx](hidden)
            attn_out, _ = self.attns[l_idx](
                hidden_states=norm_attn,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                position_embeddings=position_embeddings,
            )
            hidden = residual + attn_out

            residual = hidden
            norm_h = self.post_norms[l_idx](hidden).view(-1, self.hidden_size)
            router_logits = self.routers[l_idx](norm_h)
            router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
            routing_weights, selected_experts = torch.topk(
                router_probs, self.num_experts_per_tok, dim=-1
            )
            if self.norm_topk_prob:
                routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
            routing_weights = routing_weights.to(router_logits.dtype)

            sel_lists = selected_experts.tolist()
            expert_hit_ids, tok_lists, k_lists = self._group_selected_experts(sel_lists)
            if l_idx == 0:
                layer0_active_experts = list(expert_hit_ids)

            total_unique_experts += len(expert_hit_ids)
            attn_router_ms += (time.perf_counter() - t_ar0) * 1000.0

            t_m0 = time.perf_counter()
            moe_out = torch.zeros_like(norm_h)
            layer_stats = self._execute_moe_layer(
                l_idx=l_idx,
                expert_hit_ids=expert_hit_ids,
                tok_lists=tok_lists,
                k_lists=k_lists,
                norm_h=norm_h,
                routing_weights=routing_weights,
                moe_out=moe_out,
            )
            hidden = residual + moe_out.view(1, q_len, self.hidden_size)
            moe_ms += (time.perf_counter() - t_m0) * 1000.0

            total_l1_hits += int(layer_stats["l1_hits"])
            total_l2_hits += int(layer_stats["l2_hits"])
            total_ssd_reads += int(layer_stats["ssd_cold_reads"])
            moe_l1_ms += float(layer_stats["moe_l1_ms"])
            moe_l2_ms += float(layer_stats["moe_l2_ms"])
            moe_ssd_ms += float(layer_stats["moe_ssd_ms"])
            moe_compute_ms += float(layer_stats["moe_compute_ms"])

            if debug_layer0_out and l_idx == 0:
                layer0_hidden_out = hidden.clone()

        self._decay_l1_frequencies()

        t_lm0 = time.perf_counter()
        h = hidden if return_all_logits else hidden[:, -1:, :]
        out_tensor = self._compute_lm_head(h, return_argmax_only=return_argmax_only)
        torch.cuda.synchronize(self.device)
        lm_head_ms = (time.perf_counter() - t_lm0) * 1000.0
        sweep_ms = (time.perf_counter() - t_sweep0) * 1000.0

        total_accesses = total_l1_hits + total_l2_hits + total_ssd_reads
        timing_dict: dict[str, Any] = {
            "sweep_ms": sweep_ms,
            "attn_router_ms": attn_router_ms,
            "moe_ms": moe_ms,
            "moe_l1_ms": moe_l1_ms,
            "moe_l2_ms": moe_l2_ms,
            "moe_ssd_ms": moe_ssd_ms,
            "moe_compute_ms": moe_compute_ms,
            "lm_head_ms": lm_head_ms,
            "total_unique_experts": total_unique_experts,
            "mean_uniq_per_layer": total_unique_experts / self.num_hidden_layers,
            "l1_hits": total_l1_hits,
            "l2_hits": total_l2_hits,
            "ssd_cold_reads": total_ssd_reads,
            "l1_hit_rate": total_l1_hits / total_accesses if total_accesses else 0.0,
            "l2_hit_rate": total_l2_hits / total_accesses if total_accesses else 0.0,
            "vram_cache_hits": total_l1_hits,
            "vram_hit_rate": total_l1_hits / total_accesses if total_accesses else 0.0,
            "ssd_mib_read": (total_ssd_reads * self.expert_slab_bytes) / (1024 ** 2),
        }
        if debug_layer0_out:
            timing_dict["layer0_hidden_out"] = layer0_hidden_out
            timing_dict["layer0_active_experts"] = layer0_active_experts
        return out_tensor, timing_dict

    @torch.no_grad()
    def forward_tokens_shedding(
        self,
        input_ids: torch.Tensor,
        past_key_values: DynamicCache,
        parents: list[int],
        node_priorities: list[float],
        cold_budget_per_layer: int = 14,
        min_spine_nodes: int = 3,
        return_argmax_only: bool = True,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        ev_lambda: float | None = None,
        node_probs: list[float] | None = None,
        max_cold_cap: int = 24,
        subtree_ev: bool = False,
        sunk_cost_decay: bool = False,
    ) -> tuple[torch.Tensor, list[int], list[list[int]], dict[str, Any]]:
        """Exact Lossless Mid-Sweep Branch Shedding (Hard-Cap EBAT or Subtree Sunk-Cost EV-EBAT)."""
        t_sweep0 = time.perf_counter()
        past_len = past_key_values.get_seq_length()
        m = int(input_ids.shape[1])
        assert len(parents) == m and len(node_priorities) == m
        assert m >= 1 and parents[0] == -1
        use_ev = ev_lambda is not None and node_probs is not None
        if use_ev:
            assert len(node_probs) == m  # type: ignore[arg-type]

        ids = input_ids[0].tolist()
        hidden = (
            torch.stack([self._embed_slice[int(tid)] for tid in ids], dim=0)
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
        )
        if attention_mask is None or position_ids is None:
            auto_mask, auto_pos = build_tree_mask_and_pos_fast(
                parents, past_len, self.device, torch.bfloat16
            )
            if attention_mask is None:
                attention_mask = auto_mask
            if position_ids is None:
                position_ids = auto_pos
        else:
            position_ids = position_ids.to(device=self.device, dtype=torch.long)

        position_embeddings = self.rotary_emb(hidden, position_ids)

        spine_scores = node_probs if use_ev else node_priorities
        assert spine_scores is not None
        has_child = [False] * m
        for u in range(1, m):
            has_child[parents[u]] = True
        leaves = [u for u in range(m) if not has_child[u]]
        best_path: list[int] = [0]
        best_path_key: tuple[int, float, float] = (1, float("-inf"), float("-inf"))
        for leaf in leaves:
            path: list[int] = []
            cur = leaf
            while cur != -1:
                path.append(cur)
                cur = parents[cur]
            path.reverse()
            eff_len = min(len(path), max(1, min_spine_nodes))
            anchor_prio = float(spine_scores[path[eff_len - 1]])
            leaf_prio = float(spine_scores[leaf])
            key = (eff_len, anchor_prio, leaf_prio)
            if key > best_path_key:
                best_path_key = key
                best_path = path
        spine_set = set(best_path[: max(1, min_spine_nodes)])
        assert 0 in spine_set

        active_orig_ids: list[int] = list(range(m))
        layer_kv_orig_ids: list[list[int]] = []

        total_unique_experts = 0
        total_l1_hits = 0
        total_l2_hits = 0
        total_ssd_reads = 0
        free_riders_kept = 0
        attn_router_ms = 0.0
        moe_ms = 0.0
        moe_l1_ms = 0.0
        moe_l2_ms = 0.0
        moe_ssd_ms = 0.0
        moe_compute_ms = 0.0
        surviving_counts: dict[int, int] = {}

        for l_idx in range(self.num_hidden_layers):
            t_ar0 = time.perf_counter()
            residual = hidden
            norm_attn = self.input_norms[l_idx](hidden)
            attn_out, _ = self.attns[l_idx](
                hidden_states=norm_attn,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                position_embeddings=position_embeddings,
            )
            layer_kv_orig_ids.append(list(active_orig_ids))
            hidden = residual + attn_out

            residual = hidden
            norm_h = self.post_norms[l_idx](hidden).view(-1, self.hidden_size)
            router_logits = self.routers[l_idx](norm_h)
            router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
            routing_weights, selected_experts = torch.topk(
                router_probs, self.num_experts_per_tok, dim=-1
            )
            if self.norm_topk_prob:
                routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
            routing_weights = routing_weights.to(router_logits.dtype)

            sel_lists = selected_experts.tolist()
            if self.segmented_cache:
                l1_map = self.l1_lru[l_idx]
                l2_map = self.l2_lru[l_idx]
                cold_sets: dict[int, set[int]] = {
                    orig_u: {
                        e for e in sel_lists[local_i] if (e not in l1_map) and (e not in l2_map)
                    }
                    for local_i, orig_u in enumerate(active_orig_ids)
                }
            else:
                cold_sets = {
                    orig_u: {e for e in sel_lists[local_i] if (l_idx, e) not in self.lru}
                    for local_i, orig_u in enumerate(active_orig_ids)
                }

            # Bottom-up Subtree Expected Value V[u] + Sunk-Cost Decayed Lambda
            sub_vals: dict[int, float] | None = None
            eff_lambda = float(ev_lambda) if use_ev else 0.0
            if use_ev and subtree_ev:
                sub_vals = {
                    orig_u: float(node_probs[orig_u])  # type: ignore[index]
                    for orig_u in active_orig_ids
                }
                for orig_u in reversed(active_orig_ids):
                    if orig_u != 0:
                        sub_vals[parents[orig_u]] += sub_vals[orig_u]
            if use_ev and sunk_cost_decay:
                eff_lambda = float(ev_lambda) * (  # type: ignore[arg-type]
                    (1.0 - (l_idx / float(self.num_hidden_layers))) ** 2
                )

            kept_orig: set[int] = {0}
            cold_union: set[int] = set(cold_sets[0])
            for orig_u in active_orig_ids:
                if orig_u != 0 and orig_u in spine_set:
                    kept_orig.add(orig_u)
                    cold_union |= cold_sets[orig_u]

            remaining_nodes = [orig_u for orig_u in active_orig_ids if orig_u not in kept_orig]
            while remaining_nodes:
                added_any = False
                still_rem: list[int] = []
                best_paid: tuple[float, float, int, int] | None = None
                for orig_u in remaining_nodes:
                    if parents[orig_u] not in kept_orig:
                        still_rem.append(orig_u)
                        continue
                    delta = len(cold_sets[orig_u] - cold_union)
                    if delta == 0:
                        kept_orig.add(orig_u)
                        free_riders_kept += 1
                        added_any = True
                    else:
                        still_rem.append(orig_u)
                        if use_ev:
                            val_u = (
                                sub_vals[orig_u]
                                if sub_vals is not None
                                else float(node_probs[orig_u])  # type: ignore[index]
                            )
                            ev_ratio = val_u / delta
                            if (
                                ev_ratio >= eff_lambda
                                and (len(cold_union) + delta) <= max_cold_cap
                            ):
                                cand_key = (val_u, ev_ratio, -delta, -orig_u)
                                if best_paid is None or cand_key > best_paid:
                                    best_paid = cand_key
                        else:
                            if len(cold_union) + delta <= cold_budget_per_layer:
                                cand_key = (
                                    float(node_priorities[orig_u]),
                                    0.0,
                                    -delta,
                                    -orig_u,
                                )
                                if best_paid is None or cand_key > best_paid:
                                    best_paid = cand_key

                if added_any:
                    remaining_nodes = still_rem
                    continue
                if best_paid is not None:
                    chosen_u = -best_paid[3]
                    kept_orig.add(chosen_u)
                    cold_union |= cold_sets[chosen_u]
                    remaining_nodes = [orig_u for orig_u in still_rem if orig_u != chosen_u]
                else:
                    break

            keep_local = [
                local_i for local_i, orig_u in enumerate(active_orig_ids) if orig_u in kept_orig
            ]
            if len(keep_local) < len(active_orig_ids):
                q_keep = torch.tensor(keep_local, device=self.device, dtype=torch.long)
                kv_keep = torch.tensor(
                    list(range(past_len)) + [past_len + local_i for local_i in keep_local],
                    device=self.device,
                    dtype=torch.long,
                )
                hidden = hidden.index_select(1, q_keep)
                residual = residual.index_select(1, q_keep)
                norm_h = norm_h.index_select(0, q_keep)
                routing_weights = routing_weights.index_select(0, q_keep)
                position_ids = position_ids.index_select(1, q_keep)
                position_embeddings = (
                    position_embeddings[0].index_select(1, q_keep),
                    position_embeddings[1].index_select(1, q_keep),
                )
                if attention_mask is not None:
                    attention_mask = attention_mask.index_select(-2, q_keep).index_select(
                        -1, kv_keep
                    )
                sel_lists = [sel_lists[local_i] for local_i in keep_local]
                active_orig_ids = [active_orig_ids[local_i] for local_i in keep_local]

            if l_idx in (0, 12, 24, 47):
                surviving_counts[l_idx] = len(active_orig_ids)

            expert_hit_ids, tok_lists, k_lists = self._group_selected_experts(sel_lists)
            total_unique_experts += len(expert_hit_ids)
            attn_router_ms += (time.perf_counter() - t_ar0) * 1000.0

            t_m0 = time.perf_counter()
            moe_out = torch.zeros_like(norm_h)
            layer_stats = self._execute_moe_layer(
                l_idx=l_idx,
                expert_hit_ids=expert_hit_ids,
                tok_lists=tok_lists,
                k_lists=k_lists,
                norm_h=norm_h,
                routing_weights=routing_weights,
                moe_out=moe_out,
            )
            hidden = residual + moe_out.view(1, len(active_orig_ids), self.hidden_size)
            moe_ms += (time.perf_counter() - t_m0) * 1000.0

            total_l1_hits += int(layer_stats["l1_hits"])
            total_l2_hits += int(layer_stats["l2_hits"])
            total_ssd_reads += int(layer_stats["ssd_cold_reads"])
            moe_l1_ms += float(layer_stats["moe_l1_ms"])
            moe_l2_ms += float(layer_stats["moe_l2_ms"])
            moe_ssd_ms += float(layer_stats["moe_ssd_ms"])
            moe_compute_ms += float(layer_stats["moe_compute_ms"])

        self._decay_l1_frequencies()

        t_lm0 = time.perf_counter()
        out_tensor = self._compute_lm_head(hidden, return_argmax_only=return_argmax_only)
        torch.cuda.synchronize(self.device)
        lm_head_ms = (time.perf_counter() - t_lm0) * 1000.0
        sweep_ms = (time.perf_counter() - t_sweep0) * 1000.0

        total_accesses = total_l1_hits + total_l2_hits + total_ssd_reads
        surv_list = [
            surviving_counts.get(0, m),
            surviving_counts.get(12, len(active_orig_ids)),
            surviving_counts.get(24, len(active_orig_ids)),
            surviving_counts.get(47, len(active_orig_ids)),
        ]
        timing_dict: dict[str, Any] = {
            "sweep_ms": sweep_ms,
            "attn_router_ms": attn_router_ms,
            "moe_ms": moe_ms,
            "moe_l1_ms": moe_l1_ms,
            "moe_l2_ms": moe_l2_ms,
            "moe_ssd_ms": moe_ssd_ms,
            "moe_compute_ms": moe_compute_ms,
            "lm_head_ms": lm_head_ms,
            "total_unique_experts": total_unique_experts,
            "mean_uniq_per_layer": total_unique_experts / self.num_hidden_layers,
            "l1_hits": total_l1_hits,
            "l2_hits": total_l2_hits,
            "ssd_cold_reads": total_ssd_reads,
            "l1_hit_rate": total_l1_hits / total_accesses if total_accesses else 0.0,
            "l2_hit_rate": total_l2_hits / total_accesses if total_accesses else 0.0,
            "vram_cache_hits": total_l1_hits,
            "vram_hit_rate": total_l1_hits / total_accesses if total_accesses else 0.0,
            "ssd_mib_read": (total_ssd_reads * self.expert_slab_bytes) / (1024 ** 2),
            "surviving_by_layer": surv_list,
            "free_riders_kept": free_riders_kept,
            "spine_size": len(spine_set),
        }
        return out_tensor, active_orig_ids, layer_kv_orig_ids, timing_dict

    def close(self) -> None:
        self.executor.shutdown(wait=True)
        for h in self._layer_handles:
            try:
                _kernel32.CloseHandle(h)
            except Exception:
                pass
        self._layer_handles.clear()
        self.lru.clear()
        for l_idx in range(len(self.l1_lru)):
            self.l1_lru[l_idx].clear()
            self.l1_hot[l_idx].clear()
            self.l1_probation[l_idx] = None
            self.l1_freq[l_idx].clear()
        for l_idx in range(len(self.l2_lru)):
            self.l2_lru[l_idx].clear()
        self.l1_pool = None
        self.l2_pool = None
        self._embed_slice = None
        if self._embed_file is not None:
            try:
                self._embed_file.__exit__(None, None, None)
            except Exception:
                pass
            self._embed_file = None
