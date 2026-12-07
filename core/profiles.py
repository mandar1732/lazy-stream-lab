"""Hardware inspection and auto-sizing VRAM profile resolver (eco / balanced / nitro / custom)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from dataclasses import dataclass
import json
from pathlib import Path

import psutil
import torch

PROFILE_RATIOS: dict[str, float] = {
    "eco": 0.45,       # Co-resident laptop mode: <50% VRAM + >4 GiB RAM free
    "balanced": 0.68,  # Balanced speed & desktop headroom
    "nitro": 0.88,     # Max throughput (~350 MiB WDDM/CUDA safety margin)
}

CUDA_DRIVER_SAFETY_MB = 350.0


@dataclass(frozen=True)
class HardwareSnapshot:
    gpu_name: str
    total_vram_mb: float
    free_vram_mb: float
    total_ram_gb: float
    avail_ram_gb: float


@dataclass(frozen=True)
class DenseProfilePlan:
    profile: str
    total_vram_mb: float
    free_vram_mb: float
    target_vram_mb: float
    num_layers: int
    layer_slab_mb: float
    vram_pinned_layers: int
    pinned_vram_mb: float
    k_star: int
    expand_batch: int
    lm_head_chunks: int


@dataclass(frozen=True)
class MoEProfilePlan:
    profile: str
    moe_mode: str
    total_vram_mb: float
    free_vram_mb: float
    target_vram_mb: float
    num_layers: int
    num_experts: int
    expert_slab_mb: float
    attn_routers_mb: float
    vram_slots_per_layer: int
    l1_vram_mb: float
    lm_head_chunks: int


def get_hardware_snapshot(device: str | int = 0) -> HardwareSnapshot:
    """Query live CUDA VRAM (total & free) and host system RAM."""
    dev_idx = (
        int(str(device).split(":")[-1])
        if isinstance(device, str) and ":" in device
        else (0 if isinstance(device, str) else int(device))
    )
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(dev_idx)
        gpu_name = torch.cuda.get_device_name(dev_idx)
        total_vram_mb = total_b / (1024 ** 2)
        free_vram_mb = free_b / (1024 ** 2)
    else:
        gpu_name = "CPU-only"
        total_vram_mb = 0.0
        free_vram_mb = 0.0

    vm = psutil.virtual_memory()
    return HardwareSnapshot(
        gpu_name=gpu_name,
        total_vram_mb=total_vram_mb,
        free_vram_mb=free_vram_mb,
        total_ram_gb=vm.total / (1024 ** 3),
        avail_ram_gb=vm.available / (1024 ** 3),
    )


def compute_target_vram_mb(
    profile: str,
    total_vram_mb: float,
    vram_budget_mb: float | None = None,
) -> tuple[str, float]:
    """Compute effective VRAM ceiling in MiB, honoring the >=350 MiB WDDM driver safety cap."""
    prof_key = str(profile).lower().strip()
    if vram_budget_mb is not None:
        raw_target = float(vram_budget_mb)
        resolved_name = "custom" if prof_key not in PROFILE_RATIOS else prof_key
    else:
        if prof_key not in PROFILE_RATIOS:
            raise ValueError(
                f"Unknown profile {profile!r}. Choose one of {list(PROFILE_RATIOS)} or pass vram_budget_mb."
            )
        raw_target = PROFILE_RATIOS[prof_key] * total_vram_mb
        resolved_name = prof_key

    safe_ceiling = max(0.0, total_vram_mb - CUDA_DRIVER_SAFETY_MB)
    target_mb = min(raw_target, safe_ceiling) if safe_ceiling > 0.0 else raw_target
    return resolved_name, target_mb


def _load_manifest(slab_dir: str | Path) -> dict[str, object]:
    m_path = Path(slab_dir) / "manifest.json"
    if not m_path.exists():
        raise FileNotFoundError(f"manifest.json not found in {slab_dir}")
    return json.loads(m_path.read_text(encoding="utf-8"))


def detect_slab_architecture(slab_dir: str | Path) -> str:
    """Detect whether a packed slab directory is 'dense' or 'moe'."""
    manifest = _load_manifest(slab_dir)
    arch_type = str(manifest.get("architecture_type", "")).lower().strip()
    if arch_type in ("dense", "moe"):
        return arch_type
    if "expert_slab_bytes" in manifest or "num_experts" in manifest:
        return "moe"
    return "dense"


def resolve_dense_profile_plan(
    profile: str,
    slab_dir: str | Path,
    has_draft_model: bool = True,
    vram_budget_mb: float | None = None,
    device: str | int = 0,
) -> DenseProfilePlan:
    """Resolve full Dense streaming allocation plan from live GPU state + manifest.json."""
    manifest = _load_manifest(slab_dir)
    num_layers = int(manifest["num_layers"])  # type: ignore[arg-type]
    slab_bytes = int(manifest.get("layer_slab_bytes") or manifest["slab_bytes"])  # type: ignore[arg-type]
    layer_slab_mb = slab_bytes / (1024 ** 2)

    hw = get_hardware_snapshot(device=device)
    resolved_name, target_mb = compute_target_vram_mb(
        profile=profile,
        total_vram_mb=hw.total_vram_mb,
        vram_budget_mb=vram_budget_mb,
    )

    # Empirical RTX 3050 Ti / WDDM Dense footprint:
    # - Dual GPU ping-pong slabs: 2 * layer_slab_mb (~480 MiB on 32B)
    # - Optional draft model (0.6B NF4): ~480 MiB
    # - Runtime/KV/lm_head-chunk/PyTorch CUDA ctx + WDDM overhead: ~990 MiB in nvidia-smi (~490 MiB in PyTorch)
    dual_slots_mb = 2.0 * layer_slab_mb
    draft_mb = 480.0 if has_draft_model else 0.0
    base_smi_mb = dual_slots_mb + draft_mb + 990.0
    base_torch_mb = dual_slots_mb + draft_mb + 490.0

    headroom_from_target = max(0.0, target_mb - base_smi_mb)
    # Cap against currently free CUDA memory minus 240 MiB runtime/KV safety cushion
    headroom_from_free = max(0.0, hw.free_vram_mb - base_torch_mb - 240.0)
    usable_pin_mb = min(headroom_from_target, headroom_from_free)
    vram_pinned_layers = min(num_layers, max(0, int(usable_pin_mb // layer_slab_mb)))

    if target_mb <= 5000.0:
        k_star, expand_batch, lm_head_chunks = 128, 20, 10
    elif target_mb <= 8500.0:
        k_star, expand_batch, lm_head_chunks = 192, 20, 8
    else:
        k_star, expand_batch, lm_head_chunks = 256, 20, 4

    return DenseProfilePlan(
        profile=resolved_name,
        total_vram_mb=hw.total_vram_mb,
        free_vram_mb=hw.free_vram_mb,
        target_vram_mb=target_mb,
        num_layers=num_layers,
        layer_slab_mb=layer_slab_mb,
        vram_pinned_layers=vram_pinned_layers,
        pinned_vram_mb=vram_pinned_layers * layer_slab_mb,
        k_star=k_star,
        expand_batch=expand_batch,
        lm_head_chunks=lm_head_chunks,
    )


def resolve_dense_profile(
    profile: str,
    slab_dir: str | Path,
    has_draft_model: bool = True,
    vram_budget_mb: float | None = None,
    device: str | int = 0,
) -> tuple[int, int, int, int]:
    """Return (vram_pinned_layers, k_star, expand_batch, lm_head_chunks)."""
    plan = resolve_dense_profile_plan(
        profile=profile,
        slab_dir=slab_dir,
        has_draft_model=has_draft_model,
        vram_budget_mb=vram_budget_mb,
        device=device,
    )
    return (
        plan.vram_pinned_layers,
        plan.k_star,
        plan.expand_batch,
        plan.lm_head_chunks,
    )


def resolve_moe_profile_plan(
    profile: str,
    slab_dir: str | Path,
    moe_mode: str = "champa",
    vram_budget_mb: float | None = None,
    device: str | int = 0,
) -> MoEProfilePlan:
    """Resolve full MoE L1 cache allocation plan from live GPU state + manifest.json."""
    manifest = _load_manifest(slab_dir)
    num_layers = int(manifest["num_layers"])  # type: ignore[arg-type]
    num_experts = int(manifest["num_experts"])  # type: ignore[arg-type]
    expert_slab_bytes = int(manifest["expert_slab_bytes"])  # type: ignore[arg-type]
    expert_slab_mb = expert_slab_bytes / (1024 ** 2)
    slot_cost_all_layers_mb = num_layers * expert_slab_mb

    attn_path = Path(str(manifest["attn_and_routers_file"]))
    attn_routers_mb = attn_path.stat().st_size / (1024 ** 2)

    hw = get_hardware_snapshot(device=device)
    resolved_name, target_mb = compute_target_vram_mb(
        profile=profile,
        total_vram_mb=hw.total_vram_mb,
        vram_budget_mb=vram_budget_mb,
    )

    draft_mb = 480.0 if str(moe_mode).lower().strip() == "champb" else 0.0
    # Empirical MoE base overhead (attn+routers + ping-pong slots + KV + lm_head chunk + CUDA ctx + WDDM):
    # At L1=8 (892.5 MiB), live nvidia-smi was 1,827 MiB => non-L1 nvidia-smi ~ 935 MiB (~453 + 482)
    base_smi_mb = attn_routers_mb + draft_mb + 490.0
    # In PyTorch mem_get_info(), CUDA ctx is already deducted; remaining fixed tensor overhead is attn+draft+~210 MiB
    base_torch_mb = attn_routers_mb + draft_mb + 210.0

    headroom_from_target = max(0.0, target_mb - base_smi_mb)
    headroom_from_free = max(0.0, hw.free_vram_mb - base_torch_mb - 240.0)
    usable_l1_mb = min(headroom_from_target, headroom_from_free)

    vram_slots_per_layer = min(
        num_experts,
        max(1, int(usable_l1_mb // slot_cost_all_layers_mb)),
    )
    lm_head_chunks = 8 if hw.total_vram_mb <= 5000.0 else 4

    return MoEProfilePlan(
        profile=resolved_name,
        moe_mode=str(moe_mode).lower().strip(),
        total_vram_mb=hw.total_vram_mb,
        free_vram_mb=hw.free_vram_mb,
        target_vram_mb=target_mb,
        num_layers=num_layers,
        num_experts=num_experts,
        expert_slab_mb=expert_slab_mb,
        attn_routers_mb=attn_routers_mb,
        vram_slots_per_layer=vram_slots_per_layer,
        l1_vram_mb=vram_slots_per_layer * slot_cost_all_layers_mb,
        lm_head_chunks=lm_head_chunks,
    )


def resolve_moe_profile(
    profile: str,
    slab_dir: str | Path,
    moe_mode: str = "champa",
    vram_budget_mb: float | None = None,
    device: str | int = 0,
) -> tuple[int, int]:
    """Return (vram_slots_per_layer, lm_head_chunks)."""
    plan = resolve_moe_profile_plan(
        profile=profile,
        slab_dir=slab_dir,
        moe_mode=moe_mode,
        vram_budget_mb=vram_budget_mb,
        device=device,
    )
    return plan.vram_slots_per_layer, plan.lm_head_chunks
