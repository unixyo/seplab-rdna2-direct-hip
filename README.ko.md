# seplab-rdna2-direct-hip (`v2.1` RDNA2 Wave32 음원 분리 커널 스위트)

[English README](README.md) · [**`v2` 상세 기술·벤치마크 보고서 (`REPORT_SEPLAB_V2.md`)**](REPORT_SEPLAB_V2.md) · [RDNA2 AI 핸드북](https://github.com/unixyo/rdna2-gfx1030-ai-handbook)

AMD RDNA2(`gfx1030`, Linux ROCm)에서 **BS-Roformer**, **PolarFormer (`PoPE` 비대칭 `D_qk=128, D_v=64`)**, **Mel-Band Roformer**, 그리고 하이브리드 CPU/GPU MIR 분석 파이프라인을 가속하는 **Wave32 Direct HIP 커널 스위트(`gfx1030;gfx1031;gfx1032` 타깃당 `20`개 = 총 `60`개 코드 오브젝트, `VGPR/SGPR spill 0` / `scratch 0` / `warning 0` / `LDS ≤ 32 KiB`)** 및 **PyTorch C++ 확장 + ABI-free `ctypes` 브리지(`ABI v201`)** 입니다.

업스트림 모델 코드를 수정하지 않고 런타임 훅(`install_seplab_hip` / `install_audio_separator_hook`)만으로 [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)(`MSST` + [PoPE-pytorch](https://github.com/lucidrains/PoPE-pytorch))과 [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator)(`uvr_lib_v5` Roformer, 다른 Python/PyTorch 버전 가상환경에서도 순수 `extern "C"` `librdna2_seplab.so`로 동작)를 모두 가속합니다.

---

## 실측 요약 (`RX 6900 XT` `gfx1030` 80-CU, PyTorch `2.11.0+rocm10.0.0`)

### 1. 독립 프로세스 전곡 분리 ABBA (`226.40초` 44.1 kHz 스테레오, `v1 → v2 → v2 → v1`)

매 실행을 새 프로세스에서 30초 웜업 후 전곡 동기 `demix`로 측정했습니다. SNR 기준선은 별도 무패치 FP16 chunked-SDPA 프로세스 출력이며, `demix` 내부 보정 전 원시 출력 유한성(`raw_nonfinite == 0`)과 반복 실행 바이트 일치(`0-bit diff`)를 확인했습니다.

| 모델 (`BS-Roformer` / `PoPE`) | 기존 기준선 (SDPA / Triton) | `v1` Direct HIP | **`v2` Direct HIP** | `v1 → v2` 단축 | 기준선 대비 배속 | FP16 SDPA 대비 SNR | 피크 할당 (`v1 → v2` MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`deeffect`** (`D=256`, RoPE) | `51.70 s` / `37.40 s` | `17.8204 s` | **`14.9960 s`** | **`-15.85%`** | **`3.45×`** (SDPA) | **`68.71 dB`** | `1,554.7 → 1,637.4` |
| **`karaoke_fb`** (`D=256`, `ov=4`) | `87.80 s` / `78.10 s` | `37.6515 s` | **`31.4058 s`** | **`-16.59%`** | **`2.80×`** (SDPA) | **`72.50 dB`** | `2,609.6 → 2,638.6` |
| **`solovoice_pope`** (`BS-PF-SV_V2`, `D_qk=128, D_v=64`) | `62.34 s` / `41.92 s` | `17.9664 s` | **`14.8615 s`** | **`-17.28%`** | **`4.19×`** (SDPA) | **`70.58 dB`** | `1,392.1 → 1,456.3` |

### 2. 6-Stem(`D=384`), Mel-Band CSR 재구성 & 314.5초 트랙 MIR 파이프라인 (`ABBA`)

| 작업 | 기존 기준선 | `v1` Direct HIP | **`v2` Direct HIP** | `v1 → v2` 단축 | 피크 할당 (`v1 → v2` MiB) | 품질 / 일치성 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`BS-Roformer` 6-stem** (`D=384`, 11초 청크) | `0.9384 s` (SDPA) | `0.3374 s` | **`0.2597 s`** | **`-23.02%`** | **`4,297.6 → 2,572.5` (`-40.14%`)** | `57.30 dB` (랜덤 초기화 기준 `≥ 57 dB`), 반복 오차 `0` |
| **`Mel-Band Roformer`** (`D=384`, 60밴드, 11초) | `0.6660 s` (SDPA) | `0.2302 s` | **`0.1734 s`** | **`-24.67%`** | `1,243.1 → 1,285.6` (`+42.5 MiB`) | `57.01 dB`, CSR 재구성 단독 `4.40×` (`150.4 dB`) |
| **314.5초 트랙 MIR CLI (`midside` CPU)** | `19.60 s` | `13.2484 s` | **`10.6444 s`** | **`-19.66%`** | CPU 전용 | 핵심 DSP 9개 섹션·플롯 3개·MP3 19개 일치 |
| **314.5초 트랙 MIR CLI (`hip` PoPE + DSP)** | — | `41.8544 s` | **`29.6397 s`** | **`-29.18%`** | `1,530.2 MiB` | `v1` 대비 `73.28 dB` SNR, 반복 오차 `0` |

원자료: [`results/v1_vs_v2_fullsong_abba.json`](results/v1_vs_v2_fullsong_abba.json), [`results/v1_vs_v2_mcv_abba.json`](results/v1_vs_v2_mcv_abba.json), [`REPORT_SEPLAB_V2.md`](REPORT_SEPLAB_V2.md).

---

## 핵심 설계 (`20` 커널 × `3` RDNA2 타깃)

1. **비대칭 PolarFormer(`PoPE`) & RoPE Wave32 FlashAttention (`hip/rdna2_seplab.hip`):**
   - `D_qk=128, D_v=64` 비대칭 온라인 소프트맥스 FlashAttention(`flash_asym_64x64_fwd`)과 `BM128×BN64` `D=64` Flash, `N ≤ 64`(62밴드 주파수 축) 무재스케일링 단일 타일 패스(`SINGLE_KV=true`).
   - **`XOR swizzle` 연속성 기반 정렬 `128-bit` LDS 벡터 로드 (`v2`):** 열 시작점이 `c = 4t`일 때 성립하는 $s(r, c+i) = s(r, c)+i\ (i=0..3)$ 성질을 이용해 스와즐된 LDS에서도 16바이트 연속 벡터 읽기를 수행하며 `dot2` 누산 순서를 그대로 보존합니다(`v1`과 바이트 일치, 시간 어텐션 `1.20×` · 비대칭 PoPE `1.294×`).
2. **프롤로그/에필로그 융합 & Strided Axial `RMSNorm` (`hip/seplab_v2_norm.hip`, `hip/seplab_v2_projection.hip`):**
   - `QKV + RoPE` 및 `QKV + PoPE(D64 → D128 극좌표 확장)` 융합 커널, `Gate × Attn + Transpose` 에필로그, 그리고 단일 배치 `einops.pack` 복사를 건너뛰고 비연속 뷰를 바로 정규화하는 strided `RMSNorm`(`D ∈ {192, 256, 384, 512}`).
3. **FFN `mm → In-Place Bias+GELU` & 80-CU `rocBLAS TunableOp` (`hip/seplab_v2_aux.hip`, `hip/tuning/gfx1030_80cu.csv`):**
   - `D ∈ {192, 256, 512}`는 `beta=0` `mm` + 제자리 `bias_gelu_fp16`을 사용하며, `D=384`는 6-stem 품질·메모리 균형을 위해 기본 biased FFN + 검증된 80-CU `rocBLAS` 오프라인 솔버 5종(`2.20~2.30×` 마이크로벤치, 타 SKU·버전에서는 자동 비활성화)을 조합합니다.
4. **무원자 `Mel-Band` CSR 재구성 & 6-Stem 메모리 상한 (`src/seplab_v2_masks.py`):**
   - `scatter_add_` 기반 주파수 중첩 평균과 복소 마스크 곱을 원자 연산 없는 CSR gather-average 커널로 합쳤고(`4.40×`, `150.4 dB`), 6-stem `MaskEstimator` 마이크로배치(`SEPLAB_ME_STEM_CHUNK=1`) + 제자리 `tanh`로 전체 모델 피크 VRAM을 **`40.14%`** 줄였습니다.
5. **이중 바인딩(`seplab_hip_cpp` + ABI-Free `ctypes` `v201`) & 프로세스 안전성:**
   - PyTorch 버전이 다른 `audio-separator` 가상환경에서도 `ctypes`로 즉시 로드되며(`seplab_abi_version() == 201`), 하이브리드 MIR 파이프라인의 GPU 자식 워커는 세션 분리 + 리눅스 `PR_SET_PDEATHSIG` + 타임아웃으로 좀비 프로세스를 방지합니다.

---

## 빠른 시작

### 1. 빌드 (`spill 0 / scratch 0 / warning 0 / LDS ≤ 32 KiB` 자동 검증)

```bash
PYTHON_BIN=/path/to/venv/bin/python ./build.sh
```

### 2. 단위 연산 & 경계 조건 검증

[Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)과 [PoPE-pytorch](https://github.com/lucidrains/PoPE-pytorch) 경로를 `MSST_ROOT` / `POPE_ROOT`로 지정하거나 `src/msst-main`, `src/PoPE-pytorch` 아래에 클론해 실행합니다:

```bash
MSST_ROOT=/path/to/Music-Source-Separation-Training \
POPE_ROOT=/path/to/PoPE-pytorch \
  /path/to/venv/bin/python -B bench/test_seplab_ops.py

MSST_ROOT=/path/to/Music-Source-Separation-Training \
POPE_ROOT=/path/to/PoPE-pytorch \
  /path/to/venv/bin/python -B bench/test_v2_new_ops.py
```

### 3. Python 코드에서 1줄 적용 (`MSST` 및 `python-audio-separator`)

```python
import sys
sys.path.insert(0, "/path/to/seplab-rdna2-direct-hip/src")
import seplab_rdna2_ops as sops

# A: 생성된 MSST / PolarFormer / MelBandRoformer 모델 인스턴스 패치
info = sops.install_seplab_hip(model)

# B: python-audio-separator RoformerLoader 자동 후킹
sops.install_audio_separator_hook()
```

---

## 관련 RDNA2 (`gfx1030`) 리포

- [rdna2-gfx1030-ai-handbook](https://github.com/unixyo/rdna2-gfx1030-ai-handbook) — RX 6900 XT 연산 카탈로그 및 실측 최적화 핸드북
- [applio-rdna2-direct-hip](https://github.com/unixyo/applio-rdna2-direct-hip) — Applio RVC 학습·추론용 213-커널 Direct HIP & Coset Winograd 스위트 (`v6.2`–`v10`)
- [rdna2-diffusion-sage-hip](https://github.com/unixyo/rdna2-diffusion-sage-hip) — Qwen-Image·MOSS·Idol 3DGS용 330-커널 Wave32 Flash/Sage Attention & INT8 GEMM (`v4.0`)
- [strata-rdna2-gfx1030-recipe](https://github.com/unixyo/strata-rdna2-gfx1030-recipe) — Strata (`Qwen3.8-Flash-Next`) RDNA2 `native_mmvq_il`·`DFlash2`·프리필 레시피

## 라이선스

MIT ([`LICENSE`](LICENSE)).
