# Lazy-Stream Lab

[![Windows 11](https://img.shields.io/badge/OS-Windows%2011%20%2F%2010-0078D6?logo=windows&logoColor=white)](https://github.com/mandar1732/lazy-stream-lab)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-downloads)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/mandar1732/lazy-stream-lab?style=social)](https://github.com/mandar1732/lazy-stream-lab)

Running a 30B–32B parameter AI on a normal laptop shouldn't be possible on paper: a 4-bit `Qwen3-32B` or `Qwen3-30B-A3B` model is around `16–18 GB` on disk, while an RTX 3050 Ti laptop GPU only has `4 GB` of VRAM. When you force existing tools like `llama.cpp` with memory-mapped files (`mmap`) onto a `4 GB` GPU + `16 GB` Windows machine, Windows panics, drains available RAM down to `~74–88 MiB`, fires ~200,000+ page faults per second, freezes your desktop, and crawls at roughly **15 to 20 seconds per word** (`0.049–0.069 tok/s`).

**Lazy-Stream Lab** solves this by cutting Windows out of the weight-streaming loop. It packs 4-bit models into disk-sector-aligned `.slab` files and streams weights straight from your NVMe SSD into reusable GPU slots using Windows unbuffered Direct I/O (`FILE_FLAG_NO_BUFFERING`). Because weights never flood your system RAM cache, Windows stays cool and responsive with `~4–6 GiB` of host RAM free (`60–247 PF/s` greedy; `695–1,189 PF/s` stochastic), while lossless speculative decoding pushes real throughput to **`1.7–2.5 tok/s` on Sparse 30B MoE** and **`0.65–1.98 tok/s` on Dense 32B** (`9.8x–28.6x` faster than `llama.cpp` same-domain decode, with zero accuracy shortcuts).

> *If you've ever watched Windows freeze trying to run a giant local model on a laptop GPU, consider dropping a ⭐ on this repo!*

---

## Live Demo & Task Manager Proof

> **Media Drop-In:** Commit lightweight screenshots under `docs/media/*.png`. Because `.gitignore` blocks large `.mp4` binaries, drag-and-drop screencast `.mp4` clips directly into GitHub's README web editor to generate an inline `https://github.com/user-attachments/assets/...` video player.

- **Screencast Demo:** `<!-- Drag-and-drop your .mp4 here in GitHub's web editor (https://github.com/user-attachments/assets/...) -->`
- **Task Manager & `nvidia-smi` Co-Residency Proof:**

![Task Manager and CLI Co-Residency Proof](docs/media/task_manager_30b.png)

---

## Supported Models & Honest Compatibility

If a new open-weight model drops tomorrow, will it work here? Here is the honest breakdown:

- **Works out of the box (Green):** Standard text-only **Dense Transformers** (`Qwen2.5`, `Qwen3`, `Llama 3 / 3.1 / 3.3`, `Mistral`, `Gemma 2`, `Phi-3 / 4`) and uniform **Per-Expert MoE** models (`Qwen3-30B-A3B`) published on Hugging Face as uniform `bitsandbytes` 4-bit (`NF4`) checkpoints.
- **Needs a small adapter PR (Yellow):** Newer fused-3D MoE checkpoints, hybrid architectures (Mamba / MLA / heterogeneous layer shapes), and vision/multimodal models (`lazystream.py pack` inspects every tensor upfront and rejects incompatible layouts cleanly).
- **Not supported yet (Red):** `GGUF`, `AWQ`, `GPTQ`, or `FP8` weights, and **Linux / macOS** (`FILE_FLAG_NO_BUFFERING` is Windows-only right now; Linux `O_DIRECT` / `io_uring` is planned).

> **FAQ — "Do I always need a small draft AI?"**
> **No!** Sparse MoE (`Qwen3-30B-A3B`) runs fast (`~1.7–2.35 tok/s`) with **zero** draft model via built-in Prompt Lookup Decoding (`FastPLD`). A small matching-family draft model (`Qwen3-0.6B`) is only needed for fast speculative trees on **Dense 32B** (or optional extra coding speedups via `ChampB` on MoE).

---

## Beginner's Step-by-Step Guide

### What You Need
- **OS:** Windows 10 or Windows 11 (`64-bit`)
- **GPU:** NVIDIA GPU with `4 GB+` VRAM (`RTX 3050 Ti` `4 GB`, `RTX 4060` `8 GB`, `RTX 3060 / 4070` `12 GB`, etc.)
- **Storage:** Fast NVMe SSD (`~35–40 GB` free temporarily while packing; once packed into `slabs/`, you can delete the source `models/` weights except config/tokenizer JSONs if tight on disk)
- **Software:** Python `3.10+` and CUDA `12.8`-compatible NVIDIA driver

### Step 1 — Clone & create a clean environment

```powershell
git clone https://github.com/mandar1732/lazy-stream-lab.git
cd lazy-stream-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2 — Install PyTorch (CUDA 12.8) & packages

```powershell
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### Step 3 — Download a 4-bit NF4 model

For beginners, **start with `Qwen3-30B-A3B`** — it is faster (`~1.6–2.35 tok/s`) and needs **no draft model**:

```powershell
# Recommended starter: Sparse 30B MoE (no draft model required)
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('unsloth/Qwen3-30B-A3B-bnb-4bit', local_dir='models/qwen3-30b-a3b-bnb-4bit')"

# Optional: Dense 32B + 0.6B draft pair (for speculative decoding on Dense 32B)
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('unsloth/Qwen3-32B-bnb-4bit', local_dir='models/qwen3-32b-bnb-4bit'); snapshot_download('unsloth/Qwen3-0.6B-bnb-4bit', local_dir='models/qwen3-0.6b-bnb-4bit')"
```

*(You can also use `huggingface-cli download ...` or pass any compatible Hugging Face repo ID straight to `lazystream.py pack` in Step 4.)*

### Step 4 — Pack the model once into fast NVMe slabs

```powershell
# Packs into 4096-byte sector-aligned .slab files + manifest.json
.\.venv\Scripts\python.exe lazystream.py pack models/qwen3-30b-a3b-bnb-4bit --out slabs/qwen3-30b-a3b

# Optional Dense 32B packing:
.\.venv\Scripts\python.exe lazystream.py pack models/qwen3-32b-bnb-4bit --out slabs/qwen3-32b
```

### Step 5 — Start chatting!

```powershell
# Sparse 30B MoE (co-resident Eco mode, <50% VRAM on a 4 GB laptop)
.\.venv\Scripts\python.exe lazystream.py chat slabs/qwen3-30b-a3b --profile eco

# Dense 32B with 0.6B draft model (or run a quick 64-token benchmark via `bench`)
.\.venv\Scripts\python.exe lazystream.py chat slabs/qwen3-32b --draft-model models/qwen3-0.6b-bnb-4bit --profile balanced
.\.venv\Scripts\python.exe lazystream.py bench slabs/qwen3-30b-a3b --profile balanced --tokens 64
```

**Choosing a VRAM Profile:**
- `--profile eco` (`45%` VRAM): Co-resident laptop mode — leaves half your GPU free so Chrome, VS Code, and Windows compositing stay smooth.
- `--profile balanced` (`68%` VRAM): The throughput sweet spot for everyday work on `4 GB` laptops while still leaving desktop headroom.
- `--profile nitro` (`88%` VRAM, `>=350 MiB` driver safety margin): Dedicates almost all GPU memory to expert caching or pinned layers — scales dramatically on `8 GB` and `12 GB` cards.
- `--vram-budget-mb N`: Set an exact custom MiB target.

**In-Chat Commands:** `/max 512` (change max reply tokens), `/mode stoch` (enable creative sampling, `temp=0.6`), `/mode greedy` (deterministic mode), `/profile` (show active GPU/RAM allocation), `/reset` (clear conversation & KV cache), `/quit`.

---

## How It Works (Visual Pipeline)

![Two-Tier Direct-NVMe Inference Architecture](docs/charts/chart7_architecture_pipeline.png)

1. **Direct-NVMe Ping-Pong Pipeline:** Layer weights are read in `4096`-aligned chunks via Win32 `FILE_FLAG_NO_BUFFERING` into two CUDA-pinned CPU buffers (`cpu_slabs[0/1]`), overlapping background SSD reads with asynchronous GPU host-to-device DMA (`copy_stream`) and compute on dual reusable GPU NF4 slots (`gpu_slabs[0/1]`).
2. **Dense Offloading (`core/lazy_streamer_v3.py`):** Pins as many hot layers (`0..N-1`) in VRAM as your chosen profile allows (`0` on `eco`, `3` on `balanced`, `6` on `nitro` on 4 GB VRAM) and streams remaining layers from NVMe. Verification uses **Adaptive Dijkstra Speculative Trees** (`K* = 128`, `0.6B` draft + `0.1 ms` Fast PLD) plus an exact **2-Pass Streaming-Softmax** over `lm_head` (`max_err = 1.41e-07`) so `temp > 0` never allocates a giant `(1, M, 151936)` logits tensor in VRAM.
3. **Sparse MoE Offloading (`core/lazy_moe_engine.py`):** Keeps all `48` attention blocks and routers permanently in GPU memory (`~453 MiB`) and only reads the `8` active NF4 experts (`2.32 MiB` each) routed at each token, backed by a **per-layer segmented L1 VRAM expert cache** and ROI-gated speculation to avoid the MoE SSD fan-out cliff.

---

## Verified Benchmarks & Charts (For Systems Engineers)

### 1. Auto-Sizing VRAM Profile Scaling (`Eco` vs. `Balanced` vs. `Nitro`)

![Eco vs Balanced vs Nitro Scaling](docs/charts/chart6_vram_profiles_eco_vs_nitro.png)

#### Hardware Allocation Scaling (`core/profiles.py`)

| Profile | Target VRAM Share | 4 GB GPU (Measured) | 8 GB GPU (Projected) | 12 GB GPU (Projected) | Role |
| --- | ---: | --- | --- | --- | --- |
| `eco` | `45%` | Dense `0/64` pin (`K*=128`) · MoE `L1=8/L` (`892 MiB`) | Dense `7/64` pin (`K*=128`) · MoE `L1=24/L` (`2,678 MiB`) | Dense `14/64` pin (`K*=192`) · MoE `L1=41/L` (`4,574 MiB`) | Co-resident laptop mode (`<50%` VRAM) |
| `balanced` | `68%` | Dense `3/64` pin (`720 MiB`) · MoE `L1=16/L` (`1,785 MiB`) | Dense `15/64` pin (`K*=192`) · MoE `L1=41/L` (`4,574 MiB`) | Dense `26/64` pin (`K*=192`) · MoE `L1=66/L` (`7,363 MiB`) | Everyday speed + desktop apps |
| `nitro` | `88%` (capped) | Dense `6/64` pin (`1,439 MiB`) · MoE `L1=20/L` (`2,231 MiB`) | Dense `21/64` pin (`K*=192`) · MoE `L1=56/L` (`6,248 MiB`) | Dense `36/64` pin (`K*=256`) · MoE `L1=88/L` (`9,818 MiB`) | Maximum cache / layer pinning |
| `custom` | `--vram-budget-mb N` | Dynamically solved | Dynamically solved | Dynamically solved | Explicit MiB ceiling |

#### Empirical Scaling on 4 GB RTX 3050 Ti (`64` Greedy Tokens, Prose `d1_p1_paging` + Code `d2_p4_lru`)

| Model & Strategy | Profile | Allocated Tier | Mean `tok/s` | Speedup vs `eco` | L1 Hit % / Verify Latency | NVMe Read / Sweep | Peak `nvidia-smi` VRAM | Host Free RAM Floor | Match vs `eco` |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| **Sparse `30B-A3B`** (`ChampA`) | `eco` | `L1 = 8/L` (`892.5 MiB`) | `1.5959` | `1.00x` | `39.5%` (`5.18` cold/L) | `577.9 MiB` | `1,816 MiB` (`44.3%`) | `5,420 MiB` | `64/64` |
| **Sparse `30B-A3B`** (`ChampA`) | `balanced` | `L1 = 16/L` (`1,785.0 MiB`) | **`1.7097`** | **`1.07x`** | `55.7%` (`3.81` cold/L) | `425.4 MiB` | `2,705 MiB` (`66.0%`) | `5,405 MiB` | `64/64` Prose · `14/64` Code* |
| **Sparse `30B-A3B`** (`ChampA`) | `nitro` | `L1 = 20/L` (`2,231.3 MiB`) | `1.6753` | `1.05x` | **`62.1%`** (`3.25` cold/L) | **`362.4 MiB`** (`-37.3%`) | `3,256 MiB` (`79.5%`) | `5,247 MiB` | `64/64` |
| **Dense `32B`** (`K*=128, eb=20`) | `eco` | `0/64` pinned | `0.7553` | `1.00x` | `7,178.3 ms` verify | `14.99 GiB` | `1,673 MiB` (`40.8%`) | `1,407 MiB` | `64/64` |
| **Dense `32B`** (`K*=128, eb=20`) | `balanced` | `3/64` (`719.7 MiB`) | `0.7746` | `1.03x` | `7,007.3 ms` (`-2.4%`) | `14.29 GiB` | `2,386 MiB` (`58.3%`) | `1,628 MiB` | `64/64` |
| **Dense `32B`** (`K*=128, eb=20`) | `nitro` | `6/64` (`1,439.4 MiB`) | **`0.8212`** | **`1.09x`** | **`6,600.4 ms` (`-8.1%`)** | **`13.59 GiB`** (`-9.4%`) | `3,106 MiB` (`75.8%`) | `1,935 MiB` | `64/64` |

*\*`14/64 Code*`: diverges at token 14 due to a single `bfloat16` 1-ULP tie-break shift under GPU L1 cache placement changes (see [Limitation #4](#honest-limitations--what-this-is-not)); `nitro` (`L1=20`) matched `64/64` across both prompts. On `4 GB` WDDM, `nitro` MoE trades ~`2%` throughput against desktop compositing even while cutting NVMe reads `-37.3%`; on `8 GB / 12 GB` cards, `L1=41..88` avoids WDDM contention altogether.*

### 2. Dense `Qwen3-32B` vs. `llama.cpp b13024` (Strictly Same-Domain `tg10`)

![llama.cpp vs Direct-NVMe Comparison](docs/charts/chart1_llamacpp_vs_direct_nvme.png)

All `llama.cpp` runs used official CUDA `12.4` `b13024` (`-c 1024 -np 1 -fit off -fa on`, `n_predict = 10`, `600 s` timeout) on `Qwen3-32B-Q4_K_M.gguf` (`18.405 GiB`) and `Qwen3-0.6B-Q4_K_M.gguf` (`0.369 GiB`):

| Engine & Config | Same-Domain Workload | Pure Decode (`tok/s`) | Speedup vs `llama.cpp Spec` | Peak VRAM (`MiB` / `%`) | Host Free RAM Floor (`MiB`) | Page Faults/sec |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `llama.cpp mmap (ngl=0)` | Prose (`d1_p1`, `tg10`) | `0.0486` | — | `548.0` (`13.38%`) | `74.2` | `191,584` |
| `llama.cpp Spec 0.6B + mmap (ngl=4, ngld=99)` | Prose (`d1_p1`, `tg10`) | `0.0660` | `1.0x` | `2,039.0` (`49.78%`) | `88.0` | `239,180` |
| **Ours (`K*=128, eb=20`, Stoch `temp=0.6`)** | **Prose Domain Mean (`3` prompts, `128` tok)** | **`0.4642`** | **`7.0x`** | **`1,817.0` (`44.36%`)** | **`4,063.3`** | **`836.7`** |
| **Ours (`K*=128, eb=20`, Greedy)** | **Prose Domain Mean (`3` prompts, `128` tok)** | **`0.6459`** | **`9.8x`** | **`1,821.0` (`44.46%`)** | **`3,990.6`** | **`114.8`** |
| `llama.cpp Spec 0.6B + mmap (ngl=4, ngld=99)` | Grounded Edit (`d3_p7` / `d3_p9`, `tg10`) | `0.0656` / `0.0691` | `1.0x` | `2,075.0` (`50.66%`) | `175.0` | `246,815`–`253,172` |
| **Ours (`K*=128, eb=20`, Greedy)** | **JSON Edit (`d3_p7`) / JSON + Prose Edit 2-Prompt Mean (`d3_p7, d3_p9`)** | **`1.0127`** / **`1.4597`** | **`15.4x`** / **`21.7x`** | **`1,765.0` (`43.09%`)** | **`3,932.9`** | **`69.5` / `69.1`** |
| **Ours (`K*=128, eb=8`, Greedy)** | **Prose Edit (`d3_p9`, `128` tok)** | **`1.9764`** | **`28.6x`** | **`1,718.0` (`41.94%`)** | **`3,252.2`** | **`65.5`** |

> **Why `-lm dio` fails on 16 GB Windows:** `llama-server.exe -ngl 4 -lm dio -c 1024 -np 1 -fit off -fa on` timed out at `60.33 s` before serving `/health`, driving Process Commit to `19,937.0 MiB` (`+7,987.7 MiB` swap delta) and dropping Host Available RAM to `22.0 MiB`.

### 3. Compute-I/O Crossover (`q_len = 1..512`), 9-Prompt Mini-Eval & Thermal Stability

| Compute-I/O Knee & Streaming Argmax VRAM | 9-Prompt Multi-Domain Mini-Eval (`128` tok/prompt) |
| :---: | :---: |
| ![Compute-I/O Knee](docs/charts/chart2_compute_knee_and_vram.png) | ![9-Prompt Mini-Eval](docs/charts/chart3_minieval_domains.png) |

![NVMe Thermal Stability](docs/charts/chart4_thermal_stability.png)

- **9-Prompt Dense Mean (`K*=128, eb=20`, Greedy):** **`0.9714 tok/s`** (**`5.80x`** vs `No-Spec`), avg **`6.88`** accepted/sweep (`max=41`), Peak VRAM **`1,821 MiB` (`44.46%`)**, Host RAM floor **`3,932.9 MiB`** (`82.9 PF/s`). *(Includes `d3_p8` YAML alongside `d3_p7` and `d3_p9`, giving `1.28 tok/s` across all 3 Grounded Editing prompts.)*
- **9-Prompt Dense Mean (`K*=128, eb=20`, Stoch `temp=0.6`):** **`0.6793 tok/s`** (**`4.06x`** vs `No-Spec`), avg **`5.80`** accepted/sweep (`max=34`), Peak VRAM **`1,817 MiB` (`44.36%`)**.
- **Sustained `256`-Token / `6.4`-Minute Thermal Stability (`K*=256`):** `verify_ms` averaged `6,353.4 ms` (first 5 sweeps) vs `6,389.6 ms` (last 5 sweeps), **`+0.57%` drift** at peak GPU `87°C`.

### 4. Sparse `Qwen3-30B-A3B` MoE Fan-Out Wall & Dense vs. Sparse Showdown

![MoE vs Dense Showdown](docs/charts/chart5_moe_vs_dense_showdown.png)

- Naive multi-branch MoE tree speculation (`Tree-32`) hits a **`0.72x` Prose slowdown cliff** because distinct active experts per layer fan out from `~8` to `~28–47`.
- **`ChampA` (`L1=8/layer` Zero-Draft + FastPLD):** **`1.7843 tok/s`** (`NoSpec L1=8` Prose, `44.6%` VRAM), **`1.7824 tok/s`** (Code, `1.16x`), **`2.3511 tok/s`** (JSON Edit, `1.57x`), keeping **`5.71–5.83 GiB`** host RAM free.
- **`ChampB` (`L1=2/layer` ROI-Gated Linear + FastPLD):** **`2.3769 tok/s`** (Code, `1.55x`, `40.8%` VRAM) and **`2.4960 tok/s`** (JSON Edit, `1.67x`, `41.1%` VRAM, `6,176.3 MiB` host RAM free).

---

## Honest Limitations & What This Is Not

1. **Windows-Only Direct-I/O Backend Today:** Unbuffered NVMe slab reads use Win32 `CreateFileW` / `ReadFile` with `FILE_FLAG_NO_BUFFERING`. Linux `O_DIRECT` / `io_uring` support is planned but not implemented yet.
2. **Uniform `bitsandbytes` NF4 Only (Not a GGUF Runtime):** Requires uniform `bitsandbytes` 4-bit NF4 double-quantized weights (`quant_map` / `nested_quant_map` identical across layers). Mixed-precision dynamic quants, GGUF, AWQ, GPTQ, and fused 3D MoE tensors are rejected cleanly by `lazystream.py pack`.
3. **Startup Virtual Commit (`~9.6 GiB` on Dense 32B):** Initializing `LazyStreamEngineV3` commits `~9,597 MiB` virtual memory (`~1.45 GiB` pinned `lm_head.weight` at `151,936 × 5,120` `bfloat16` — paired with `~1.45 GiB` mmapped `embed_tokens.weight` inside the `2.90 GiB` `embed_and_norm.safetensors` file — plus dual `240 MiB` pinned DMA slabs and PyTorch host buffers) before steady-state streaming keeps host available RAM steady (`3.9–5.8 GiB` free on a clean boot; `1.4–1.9 GiB` free if heavy host apps are already resident before startup).
4. **`bfloat16` 1-ULP Greedy Tie-Break Sensitivity:** Near-tie logits (`< 0.1` in `float32`) across `bfloat16` ULP boundaries occasionally diverge between batched `M > 1` GEMM and `M = 1` GEMV (or GPU L1 cache placement in `balanced` MoE `d2_p4_lru` at token 14). Lossless stochastic verification (`temp > 0`) eliminates greedy argmax discontinuities.
5. **Single-User Interactive Decode Only:** Optimized for batch-1 local chat, not multi-tenant server batching. `DynamicCache` grows linearly with context (`~0.25 MiB/token` on Dense 32B), so multi-thousand-token (`2K–8K+`) sessions require dropping from `nitro` to `balanced`/`eco` or offloading KV.
6. **Baseline Scope Disclosure:** Head-to-head `llama.cpp` (`b13024`, `-fit off`) comparisons were measured on `Qwen3-32B-Q4_K_M.gguf` (`results/llamacpp_tg10_verify.json`, `results/llamacpp_edit_and_dio.json`), whereas Sparse `Qwen3-30B-A3B` is benchmarked against internal `No-Spec` (`L1=3`) and Dense 32B baselines (no local `Qwen3-30B-A3B-Q4_K_M.gguf` was present). Also, training-free logit-lens early exit on `Qwen3-32B` layers `32..52` yielded `0/10` exact agreement with layer 63 and was abandoned — all reported engines verify every layer losslessly.

---

## Project Map

```text
lazy-stream-lab/
├── lazystream.py           # Main model-agnostic CLI (pack / chat / bench)
├── requirements.txt        # Verified Python package versions (CUDA 12.8)
├── LICENSE                 # MIT License
├── core/                   # Streaming engines, Dijkstra tree speculator, VRAM profiles, packers
├── benchmarks/             # Reproducible throughput, co-residency, thermal & llama.cpp baselines
├── tests/                  # Direct DMA, stochastic softmax, tree attention & MoE unit tests
├── scripts/                # Model downloaders, chart generators & safetensors recon scripts
├── archive/                # Early v1/v2 layer-streaming prototypes (kept for reference)
├── docs/
│   ├── charts/             # Publication-grade 200-dpi PNG charts (chart1..chart7)
│   └── media/              # Drop-in folder for Task Manager / terminal screenshots
└── results/                # Saved JSON telemetry & benchmark artifacts
```

---

## License

Released under the [MIT License](LICENSE).
