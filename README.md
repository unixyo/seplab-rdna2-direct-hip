# seplab-rdna2-direct-hip (`v2.1` Universal Wave32 Suite)

[한국어 README](README.ko.md) · [**`v2` Technical & Benchmark Report (`REPORT_SEPLAB_V2.md`)**](REPORT_SEPLAB_V2.md) · [RDNA2 AI Handbook](https://github.com/unixyo/rdna2-gfx1030-ai-handbook)

Custom **Wave32 Direct HIP inference kernel suite (`20` kernels per target across `gfx1030;gfx1031;gfx1032` universal fat binary = `60` code-object kernels, `0` VGPR/SGPR spills / `0` scratch / `0` warnings / `≤ 32 KiB` LDS)** + **PyTorch C++ extension shim & ABI-free `ctypes` fallback (`ABI v201`)** for **BS-Roformer**, **PolarFormer (`PoPE` asymmetric `D_qk=128, D_v=64`)**, **Mel-Band Roformer**, and hybrid CPU/GPU MIR pipelines on **AMD RDNA2 (`gfx1030`, Linux ROCm)**.

Drop-in runtime patching (`install_seplab_hip` / `install_audio_separator_hook`) accelerates both [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) (`MSST` + [PoPE-pytorch](https://github.com/lucidrains/PoPE-pytorch)) and [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (`uvr_lib_v5` Roformer, even across mismatched Python/PyTorch virtualenvs via pure `extern "C"` `librdna2_seplab.so`) without modifying upstream model files.

---

## Measured Results (`RX 6900 XT` `gfx1030` 80-CU, PyTorch `2.11.0+rocm10.0.0`)

### 1. Process-Isolated Full-Song Separation (`226.40 s` stereo 44.1 kHz, `v1 → v2 → v2 → v1` ABBA)

Each arm runs in a fresh process with 30 s warmup followed by synchronized full-song `demix`. SNR is measured against an independent unpatched FP16 chunked-SDPA reference process (with explicit PoPE transformation on `solovoice_pope`). Raw model outputs are inspected prior to `demix` NaN sanitization (`raw_nonfinite == 0` across every run).

| Workload (`BS-Roformer` / `PoPE`) | Unoptimized Baseline | `v1` Direct HIP | **`v2` Direct HIP** | `v1 → v2` Delta | Total Speedup vs Baseline | SNR vs FP16 SDPA | `logMel` Cosine | Peak Alloc (`v1 → v2` MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`deeffect`** (`D=256`, RoPE) | `51.70 s` (SDPA) / `37.40 s` (Triton) | `17.8204 s` | **`14.9960 s`** | **`-15.85%`** (`1.188×`) | **`3.45×`** vs SDPA (`2.49×` vs Triton) | **`68.71 dB`** | `0.99999998` | `1,554.7 → 1,637.4` |
| **`karaoke_fb`** (`D=256`, fullband `ov=4`) | `87.80 s` (SDPA) / `78.10 s` (Triton) | `37.6515 s` | **`31.4058 s`** | **`-16.59%`** (`1.199×`) | **`2.80×`** vs SDPA (`2.49×` vs Triton) | **`72.50 dB`** | `0.99999999` | `2,609.6 → 2,638.6` |
| **`solovoice_pope`** (`BS-PF-SV_V2`, `D_qk=128, D_v=64`) | `62.34 s` (SDPA) / `41.92 s` (Triton PoPE) | `17.9664 s` | **`14.8615 s`** | **`-17.28%`** (`1.209×`) | **`4.19×`** vs SDPA (`2.82×` vs Triton) | **`70.58 dB`** | `0.99999998` | `1,392.1 → 1,456.3` |

- **Determinism:** `0.0` max absolute difference and identical SHA-256 across repeated `v2` full-song runs on all three checkpoints.
- **Honest scope note:** All three models cleared the required latency targets (`≤ 17.50 / 36.80 / 17.55 s`) and `≥ 68 dB` SNR goals, while missing the optional stretch targets (`≤ 14.50 / 29.50 / 14.50 s`). Whole-model PyTorch peak allocation increased modestly (`+29` to `+83 MiB`) on `D=256` checkpoints due to FFN/rocBLAS workspace caching.

Source: [`results/v1_vs_v2_fullsong_abba.json`](results/v1_vs_v2_fullsong_abba.json), [`REPORT_SEPLAB_V2.md`](REPORT_SEPLAB_V2.md).

### 2. Multi-Stem (`D=384`), Mel-Band CSR & Hybrid MIR Pipeline (`ABBA`)

| Workload | Baseline | `v1` Direct HIP | **`v2` Direct HIP** | `v1 → v2` Delta | Peak Alloc (`v1 → v2` MiB) | Quality / Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`BS-Roformer` 6-stem** (`D=384`, 11 s chunk) | `0.9384 s` (SDPA) | `0.3374 s` | **`0.2597 s`** | **`-23.02%`** (`1.299×`) | **`4,297.6 → 2,572.5` (`-40.14%`)** | `57.30 dB` (random-init gate `≥ 57 dB`), `0` repeat diff |
| **`Mel-Band Roformer`** (`D=384`, 60-band, 11 s) | `0.6660 s` (SDPA) | `0.2302 s` | **`0.1734 s`** | **`-24.67%`** (`1.328×`) | `1,243.1 → 1,285.6` (`+42.5 MiB`) | `57.01 dB` (random-init), CSR stage `4.40×` (`150.4 dB`) |
| **314.5 s Track MIR CLI (`midside` CPU)** | `19.60 s` | `13.2484 s` | **`10.6444 s`** | **`-19.66%`** (`1.245×`) | CPU-only | All 9 DSP sections + 3 plots + 19 MP3s exact |
| **314.5 s Track MIR CLI (`hip` PoPE + DSP)** | — | `41.8544 s` | **`29.6397 s`** | **`-29.18%`** (`1.412×`) | `1,530.2 MiB` | `73.28 dB` SNR vs `v1`, `logMel` `0.99999999`, `0` repeat diff |

Source: [`results/v1_vs_v2_mcv_abba.json`](results/v1_vs_v2_mcv_abba.json).

---

## Architecture Highlights (`20` Kernels × `3` RDNA2 Targets)

1. **Asymmetric PolarFormer (`PoPE`) & RoPE Wave32 FlashAttention (`hip/rdna2_seplab.hip`):**
   - Native asymmetric `D_qk=128, D_v=64` online-softmax FlashAttention (`flash_asym_64x64_fwd`) alongside symmetric `BM128×BN64` `D=64` Flash (`flash_d64_128x64_swz_fwd`), plus single-tile zero-rescaling fast paths (`SINGLE_KV=true`) for `N ≤ 64` 62-band frequency attention.
   - **Aligned `128-bit` XOR-Swizzled LDS Vector Loads (`v2`):** Exploits the half2 bank-swizzle identity $s(r, c) = c \oplus ((r \mathbin{\&} 7) \ll 2)$ at `4`-aligned column groups ($c = 4t \implies s(r, c+i) = s(r, c)+i$ for $i \in \{0,1,2,3\}$) to issue aligned 16-byte `int4` LDS reads while preserving exact `v_dot2_f32_f16` accumulation order (`1.20×` time attention, `1.294×` asymmetric PoPE microbench, `0-bit` diff vs `v1`).
2. **Fused Prologue / Epilogue & Strided Axial `RMSNorm` (`hip/seplab_v2_norm.hip`, `hip/seplab_v2_projection.hip`):**
   - Fused `QKV + RoPE` and `QKV + PoPE (D64 → D128 polar expansion)` split kernels, fused `Sigmoid Gate × Attn + Transpose`, and strided rank-3 `RMSNorm` (`D ∈ {192, 256, 384, 512}`) that folds axial layout conversion directly into normalization while bypassing singleton `einops.pack` copies.
3. **FFN `mm → In-Place Bias+GELU` & Validated 80-CU `rocBLAS TunableOp` (`hip/seplab_v2_aux.hip`, `hip/tuning/gfx1030_80cu.csv`):**
   - `D ∈ {192, 256, 512}` uses `beta=0` `torch.mm` + in-place Wave32 `half2` `bias_gelu_fp16` (with strict storage-disjointness, even-width, and BF16-autocast guards). `D=384` keeps native biased FFN (`57.30 dB` vs `56.96 dB` on 6-stem random-init) paired with 5 offline-validated `gfx1030` 80-CU `rocBLAS` FF1 solutions (`2.20–2.30×` GEMM microbench; auto-disabled on other SKUs or library versions).
4. **Zero-Atomic `Mel-Band` CSR Gather-Average + Complex Mask (`hip/seplab_v2_aux.hip`, `src/seplab_v2_masks.py`):**
   - Replaces `scatter_add_` overlap-average + complex STFT multiply with a deterministic CSR gather-average kernel (`0.285 → 0.065 ms`, `4.40×` faster, `73.5 → 15.2 MiB` stage workspace, `150.44 dB` SNR).
   - **Bounded 6-Stem `MaskEstimator`:** Evaluates multi-stem heads in bounded stem microbatches (`SEPLAB_ME_STEM_CHUNK=1`) with in-place `tanh`, cutting whole-model 6-stem peak allocation by **`40.14%`** (`4,297.6 → 2,572.5 MiB`).
5. **Dual Binding (`seplab_hip_cpp` + ABI-Free `ctypes` `v201`) & Process-Safe MIR Overlap (`src/mcv_fast_pipeline.py`):**
   - Works natively via PyTorch C++ extension or across foreign virtualenvs (`audio-separator`) via `ctypes` `librdna2_seplab.so` (`seplab_abi_version() == 201`), and overlaps isolated GPU vocal extraction (`start_new_session` + Linux `PR_SET_PDEATHSIG` + wall-clock timeout) with vectorized CPU MIR DSP.

---

## Quick Start

### 1. Build (`0` Spills / `0` Scratch / `0` Warnings / `≤ 32 KiB` LDS Gate)

```bash
# Point PYTHON_BIN to your ROCm PyTorch virtualenv:
PYTHON_BIN=/path/to/venv/bin/python ./build.sh
```

### 2. Run Unit & Boundary Verification Suites

For full `BSRoformer` / `PolarFormer` / `MelBandRoformer` module tests, point `MSST_ROOT` and `POPE_ROOT` to checkouts of [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) and [PoPE-pytorch](https://github.com/lucidrains/PoPE-pytorch) (or clone them into `src/msst-main` and `src/PoPE-pytorch`):

```bash
MSST_ROOT=/path/to/Music-Source-Separation-Training \
POPE_ROOT=/path/to/PoPE-pytorch \
  /path/to/venv/bin/python -B bench/test_seplab_ops.py

MSST_ROOT=/path/to/Music-Source-Separation-Training \
POPE_ROOT=/path/to/PoPE-pytorch \
  /path/to/venv/bin/python -B bench/test_v2_new_ops.py
```

### 3. Use in Python (`MSST` or `python-audio-separator`)

```python
import sys
sys.path.insert(0, "/path/to/seplab-rdna2-direct-hip/src")
import seplab_rdna2_ops as sops

# Option A: Patch an instantiated MSST / PolarFormer / MelBandRoformer model in-place
info = sops.install_seplab_hip(model)

# Option B: Auto-hook python-audio-separator's RoformerLoader before loading models
sops.install_audio_separator_hook()
```

### 4. Run Full-Song CLI (`run_msst_rdna2.py` / `sep.sh`)

```bash
# Default Wave32 Direct HIP backend (1-env rollback via SEP_BACKEND=triton or SEP_BACKEND=sdpa):
MSST_ROOT=/path/to/Music-Source-Separation-Training \
POPE_ROOT=/path/to/PoPE-pytorch \
PYTHON_BIN=/path/to/venv/bin/python \
  ./sep.sh solovoice bs_roformer /path/to/input_wavs /path/to/output_wavs
```

---

## Scope & Repository Notes

- Universal fat binary compiles cleanly for `gfx1030;gfx1031;gfx1032`; all runtime timings were measured on a single **AMD Radeon RX 6900 XT (`gfx1030`, 80 CUs, 16 GiB)** on Ubuntu Linux. Non-80-CU RDNA2 cards automatically run the universal HIP kernels without replaying 80-CU `rocBLAS TunableOp` rows.
- Upstream third-party trees (`Music-Source-Separation-Training`, `PoPE-pytorch`), model checkpoints, and test audio files are excluded to keep this repository purely MIT-licensed and lightweight. Local filesystem paths and test track names inside `REPORT_SEPLAB_V2.md` and `results/*.json` have been sanitized (`~`, `<worktree>`, `test_song_226s_44k.wav`), while all measured timings, SNRs, and kernel/binary hashes remain verbatim.

## Related RDNA2 (`gfx1030`) Repositories

- [rdna2-gfx1030-ai-handbook](https://github.com/unixyo/rdna2-gfx1030-ai-handbook) — Operator-by-operator RDNA2 (`gfx1030`) measurement catalog & optimization guide
- [applio-rdna2-direct-hip](https://github.com/unixyo/applio-rdna2-direct-hip) — `213`-kernel Wave32 Direct HIP training & arbitrary-length Coset Winograd suite for Applio RVC (`v6.2`–`v10`)
- [rdna2-diffusion-sage-hip](https://github.com/unixyo/rdna2-diffusion-sage-hip) — `330`-kernel Wave32 Direct HIP Flash/Sage Attention, `70.1 TOPS` INT8 GEMM & VAE lowering for Qwen-Image, MOSS & Idol (`v4.0`)
- [strata-rdna2-gfx1030-recipe](https://github.com/unixyo/strata-rdna2-gfx1030-recipe) — Strata (`Qwen3.8-Flash-Next`) RDNA2 `native_mmvq_il`, `DFlash2` & MoE prefill optimization recipes

## License

MIT ([`LICENSE`](LICENSE)).
