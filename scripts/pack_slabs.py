"""Pack sliced per-layer safetensors into 4096-aligned contiguous .slab files for Direct-NVMe DMA."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "benchmarks", _REPO_ROOT / "tests", _REPO_ROOT / "scripts", _REPO_ROOT / "archive"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
from pathlib import Path
import re

from safetensors import safe_open
import torch

RMSNORM_SUBMODULES = (
    "input_layernorm",
    "post_attention_layernorm",
    "self_attn.q_norm",
    "self_attn.k_norm",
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

CANONICAL_SUFFIXES: list[str] = [f"{sub}.weight" for sub in RMSNORM_SUBMODULES]
for sub in LINEAR_SUBMODULES:
    CANONICAL_SUFFIXES.extend(
        (
            f"{sub}.weight",
            f"{sub}.weight.absmax",
            f"{sub}.weight.nested_absmax",
        )
    )

LAYER_FILE_RE = re.compile(r"^layer_(\d+)\.safetensors$")


def align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack sliced safetensors layers into .slab files.")
    parser.add_argument("--sliced-dir", required=True, help="Input directory with layer_XX.safetensors")
    parser.add_argument("--out-dir", required=True, help="Output directory for layer_XX.slab and manifest.json")
    args = parser.parse_args()

    sliced_dir = Path(args.sliced_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    layer_files: list[tuple[int, Path]] = []
    for p in sliced_dir.iterdir():
        m = LAYER_FILE_RE.match(p.name)
        if m:
            layer_files.append((int(m.group(1)), p))
    layer_files.sort(key=lambda x: x[0])

    if not layer_files:
        raise FileNotFoundError(f"No layer_XX.safetensors files found in {sliced_dir}")
    num_layers = len(layer_files)
    assert [idx for idx, _ in layer_files] == list(range(num_layers)), "Non-contiguous layer indices"

    # Build canonical 256-byte aligned layout from layer_00.safetensors
    tensor_layout: list[dict[str, object]] = []
    cur_offset = 0
    with safe_open(str(layer_files[0][1]), framework="pt", device="cpu") as f0:
        for suf in CANONICAL_SUFFIXES:
            t = f0.get_tensor(f"model.layers.0.{suf}").contiguous()
            nbytes = int(t.numel() * t.element_size())
            cur_offset = align_up(cur_offset, 256)
            tensor_layout.append(
                {
                    "suffix": suf,
                    "offset": cur_offset,
                    "nbytes": nbytes,
                    "shape": list(t.shape),
                    "dtype": str(t.dtype),
                }
            )
            cur_offset += nbytes

    slab_bytes = align_up(cur_offset, 4096)
    assert slab_bytes % 4096 == 0

    layer_offsets: list[dict[str, float]] = []
    total_written_bytes = 0

    for layer_idx, sf_path in layer_files:
        prefix = f"model.layers.{layer_idx}."
        slab_buf = bytearray(slab_bytes)
        offsets_i: dict[str, float] = {}

        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for entry in tensor_layout:
                suf = str(entry["suffix"])
                off = int(entry["offset"])  # type: ignore[arg-type]
                nbytes = int(entry["nbytes"])  # type: ignore[arg-type]
                t = f.get_tensor(prefix + suf).contiguous()
                raw = t.view(torch.uint8).numpy().tobytes()
                assert len(raw) == nbytes, f"Byte size mismatch for {prefix}{suf}"
                slab_buf[off : off + nbytes] = raw

            for sub in LINEAR_SUBMODULES:
                qs_raw = bytes(
                    f.get_tensor(f"{prefix}{sub}.weight.quant_state.bitsandbytes__nf4").tolist()
                ).decode("utf-8")
                qs_meta = json.loads(qs_raw)
                offsets_i[sub] = float(qs_meta.get("nested_offset", 0.0))

        slab_path = out_dir / f"layer_{layer_idx:02d}.slab"
        slab_path.write_bytes(slab_buf)
        total_written_bytes += len(slab_buf)
        layer_offsets.append(offsets_i)
        del slab_buf

    manifest = {
        "num_layers": num_layers,
        "slab_bytes": slab_bytes,
        "alignment_tensor_bytes": 256,
        "alignment_slab_bytes": 4096,
        "source_sliced_dir": str(sliced_dir),
        "embed_and_norm_file": str((sliced_dir / "embed_and_norm.safetensors").resolve()),
        "template_layer_file": str((sliced_dir / "layer_00.safetensors").resolve()),
        "tensor_layout": tensor_layout,
        "layer_offsets": layer_offsets,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=== SLAB PACKER COMPLETE ===")
    print(f"Sliced Dir: {sliced_dir}")
    print(f"Out Dir:    {out_dir}")
    print(f"Num Layers: {num_layers} | Tensors per slab: {len(tensor_layout)}")
    print(f"slab_bytes: {slab_bytes} bytes ({slab_bytes / (1024 ** 2):.4f} MiB) | slab_bytes % 4096 == {slab_bytes % 4096}")
    print(f"Total Packed Disk Size: {total_written_bytes / (1024 ** 2):.2f} MiB ({total_written_bytes} bytes)")
    print(f"Manifest saved: {manifest_path}")


if __name__ == "__main__":
    main()
