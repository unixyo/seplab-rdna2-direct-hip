# sep-lab + Music Craft Vault: RDNA2 v2

Date: **2026-11-29 (Asia/Seoul)**
Branch: **perf/gpt6pro-seplab-v2**
Starting point: **perf/karung-seplab-v1, 09c0d28**
Cumulative patch base: **cf2c4b4**
Working tree: **<worktree>/seplab-rdna2-direct-hip**

## Outcome and scope

The production selection improves the three trained full-song workloads and both Music Craft Vault architecture/pipeline workloads in fresh-process **v1 -> v2 -> v2 -> v1** comparisons. The tables below are measured v1/v2 comparisons from this run; older v1 report figures are not substituted for the current A arms.

All trained full-song comparisons meet SNR >=65 dB, logMel cosine >=0.9998, zero raw nonfinite values and deterministic repetition. SNR >=68 dB is a target reported separately from the acceptance floor. The random-initialized architecture regression tests use their separately defined >=57 dB criterion; their numbers are not represented as trained-checkpoint quality.

Production HIP compilation covers gfx1030, gfx1031 and gfx1032. Actual GPU execution and timing were performed on **RX 6900 XT, gfx1030, 80 physical CUs**. gfx1031/1032 execution on separate physical boards was not tested.

## 1. Trained full-song process-isolated ABBA

Input: 226.40-second stereo track, 44.1 kHz. A1/B1/B2/A2 are four fresh processes. Each process loads its own root's operators and model code, loads the same trained checkpoint, disables checkpointing consistently, uses the YAML batch size, warms 30 seconds, then measures synchronized full-song demix. Only one model-bearing process occupies the GPU at a time.

After each ABBA, a separate unpatched FP16 chunked-SDPA process supplies an independent waveform reference; PoPE is applied explicitly before SDPA. This reference differs from the Triton reference used by parts of the historical v1 report, so current quality values should be compared within the current experiment.

| Model | v1 A1 / A2 (s) | v2 B1 / B2 (s) | Means v1 -> v2 (s) | Speedup | Runtime reduction | SNR vs reference / v1 (dB) | logMel cosine | v1 / v2 peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| deeffect | 17.8014 / 17.8393 | 14.9951 / 14.9969 | 17.8204 -> 14.9960 | 1.1883x | 15.85% | 68.7099 / 68.8090 | 0.9999999828 | 1554.7 / 1637.4 |
| karaoke_fb | 37.6475 / 37.6555 | 31.4161 / 31.3955 | 37.6515 -> 31.4058 | 1.1989x | 16.59% | 72.4995 / 72.5981 | 0.9999999920 | 2609.6 / 2638.6 |
| solovoice_pope | 17.9767 / 17.9561 | 14.8778 / 14.8452 | 17.9664 -> 14.8615 | 1.2089x | 17.28% | 70.5768 / 70.9969 | 0.9999999802 | 1392.1 / 1456.3 |

- **deeffect:** raw nonfinite [0, 0, 0, 0]; repeat max absolute difference 0.0; repeat SHA identical True; >=68 dB target met.
- **karaoke_fb:** raw nonfinite [0, 0, 0, 0]; repeat max absolute difference 0.0; repeat SHA identical True; >=68 dB target met.
- **solovoice_pope:** raw nonfinite [0, 0, 0, 0]; repeat max absolute difference 0.0; repeat SHA identical True; >=68 dB target met.

Required latency ceilings and optional stretch goals: deeffect: required <= 17.50s met, stretch <= 14.50s not met; karaoke_fb: required <= 36.80s met, stretch <= 29.50s not met; solovoice_pope: required <= 17.55s met, stretch <= 14.50s not met.

The hook counts raw model output before demix can sanitize it. Source bundles, actual imported model/demix/PoPE files, checkpoint/config hashes, library hashes, process IDs and execution flags are recorded per leg and checked again before release.

Evidence: [full-song ABBA](results/v1_vs_v2_fullsong_abba.json), [worker](bench/fullsong_v2_worker.py), [harness](bench/run_fullsong_abba_and_listen.py).

## 2. Music Craft Vault process-isolated ABBA

### Architecture chunks

Identical CPU-seeded model weights and input are reconstructed in each fresh process. Each leg performs a warmup and uses the median of three synchronized 11-second forwards. A separate FP16 SDPA process supplies the random-init reference. This is distinct from the trained full-song experiment.

| Architecture | v1 mean (s) | v2 mean (s) | Speedup | v1 / v2 peak MiB | Minimum SNR vs FP16 SDPA (dB) | Repeat max diff |
|---|---:|---:|---:|---:|---:|---:|
| bs_roformer_6stem_d384 | 0.337431 | 0.259743 | 1.2991x | 4297.6 / 2572.5 | 57.3042 | 0.0 |
| mel_band_roformer_d384 | 0.230157 | 0.173366 | 1.3276x | 1243.1 / 1285.6 | 57.0097 | 0.0 |

The six-stem memory reduction is evaluated at complete-model level. Mel reconstruction-stage workspace and complete-model peak are separate quantities: the final table also reports any whole-model peak increase explicitly; only the six-stem workload has the handoff's lower-peak acceptance gate.

### Track 036 complete pipeline

Input: 314.471-second stereo Track 036. Timing includes a fresh CLI, file decoding, model startup where applicable, GPU work, CPU DSP, plots, MP3 generation and output writes. Both versions receive identical whole-CLI warmups for filesystem/JIT caches; no child model persists between timed CLI legs.

| Mode | v1 A1 / A2 (s) | v2 B1 / B2 (s) | Means v1 -> v2 (s) | Speedup | Runtime reduction | Target |
|---|---:|---:|---:|---:|---:|---:|
| midside | 13.2776 / 13.2192 | 10.7668 / 10.5220 | 13.2484 -> 10.6444 | 1.2446x | 19.66% | <= 12.5 s |
| hip | 42.3127 / 41.3962 | 29.6643 / 29.6151 | 41.8544 -> 29.6397 | 1.4121x | 29.18% | <= 31.0 s |

The HIP Track 036 candidate has minimum v1-relative SNR **73.2755 dB**, minimum logMel cosine **0.9999999889**, repeat max difference **0.0**, and candidate raw nonfinite **0**. v1 does not expose a pre-demix raw hook in this pipeline; those unobserved values remain null rather than being invented as zero.

For both modes, all nine core DSP sections match exactly across four legs: duration, sample rate, loudness, stereo metrics, tempo, harmony, low-end forensics, six-band spectrum and structural boundaries. Each run produces all **3 plots + 12 mix MP3 clips + 7 vocal MP3 clips**; HIP also produces float vocal/instrumental WAVs and instrumental harmony analysis.

Candidate HIP peak allocation: **1530.2 MiB**. Phase timings, actual import/library provenance, patch dispatches, inference mode and thread configuration are recorded in every candidate vocal_forensics entry. The broad historical field inference_elapsed_sec includes import/load/setup/cleanup as well as cold demix and is not pure warmed GPU time.

One pipeline cohort was excluded after an unrelated release build started during ABBA: v1 itself degraded from 13.10s to 30.13s while CPU pressure rose. The affected pipeline sections were rerun after the competing build ended, preserving the already-complete chunk cohort from before contention under the same source/binary fingerprints. Details and the excluded timings are retained in results/v2_mcv_external_contention.json.

Evidence: [MCV ABBA](results/v1_vs_v2_mcv_abba.json), [worker](bench/mcv_v2_worker.py), [harness](bench/bench_mcv_e2e.py).

### Representative HIP critical path

In timed B1, imports take 1.154s, model/config/checkpoint setup 2.090s, patch installation 0.007s, input preparation 0.055s and cold demix 21.246s. The helper interval is 24.566s; the complete vocal subprocess stage is 26.730s, inside a 29.664s total pipeline. Roughly 2.934s remains outside that vocal stage. These phases are wall times with the existing synchronization boundaries, not isolated GPU-event timings. All 20 recorded source imports and both loaded libraries resolve inside the chosen clone. The candidate performs 50 raw forward checks with zero nonfinite values.

## 3. Chosen production configuration

| Feature | Default and decision |
|---|---|
| Time/frequency attention | Explicit aligned 128-bit LDS vector loads; existing accumulation order, barriers and dispatch retained |
| Packed QKV + gates | Implemented and tested, **off by default**: SEPLAB_QKVG=0 |
| Attention output residual | addmm path enabled when its FP16/no-bias contract holds |
| FF1 / FFN selection | D192/256/512 use mm + in-place Wave32 Bias+GELU; D384 defaults to native biased FFN for the measured quality/memory tradeoff; explicit SEPLAB_FFN_MODE overrides remain available |
| FF2 residual | Native biased Linear plus residual; SEPLAB_FFN_ADDMM=0 |
| Offline rocBLAS | Five exact FF1 signatures, enabled only on actual gfx1030/80-CU hardware with matching validators |
| Six-stem MaskEstimator | One stem per bounded group by default; SEPLAB_ME_STEM_CHUNK=1 |
| Mel reconstruction | Zero-atomic CSR gather-average + complex multiply |
| Axial layout | Singleton pack view plus strided RMSNorm; SEPLAB_AXIAL_PACK=1, SEPLAB_AXIAL_NORM=1 |
| MCV | Asynchronous isolated HIP child overlapping CPU work; inference_mode during demix |

### Attention: preserve arithmetic, reduce LDS instruction work

For the existing half2 LDS layout, a half2 occupies four bytes. The column group begins at c=4t and the bank swizzle is

    s(r,c) = c XOR ((r & 7) << 2).

The XOR mask has zero low two bits, so s(r,c+i)=s(r,c)+i for i=0,1,2,3. These four half2 values remain a contiguous 16-byte group after swizzling. Explicit 16-byte array alignment and row strides of 256 bytes (512 bytes for BM128 Q) preserve the vector-load alignment. The half8 components are fed into the original dot2 sequence, preserving FP32 accumulation and online-softmax order.

This is a source-level aligned 128-bit load optimization. No separate ISA-disassembly claim is made.

| Shape [BH,NQ,NK,Dqk,Dv] | v1 ms | selected wide-load ms | Speedup |
|---|---:|---:|---:|
| [496,1723,1723,64,64] | 24.150285 | 20.015896 | 1.206555x |
| [496,948,948,64,64] | 7.794255 | 6.470021 | 1.204672x |
| [496,1151,1151,128,64] | 17.207416 | 13.294831 | 1.294294x |
| [9208,62,62,64,64] | 0.785182 | 0.653817 | 1.200920x |
| [9208,62,62,128,64] | 1.119771 | 0.976034 | 1.147266x |

All seven microbenchmark shapes, including unequal NQ/NK edges, were bitwise identical to v1. These are same-process CUDA-event ablations, not substitutes for the process-isolated full-song results.

BM128 asymmetric PoPE was implemented experimentally. Q alone would occupy 128*128*2=32768 bytes, so the prototype stages Q in 64-feature pieces and keeps the other half in registers: Q16KiB + KV8KiB + P8KiB fits the budget. The extra register/staging cost made it less attractive than selected BM64 wide loads. BM128 slab_u4 gave 15.716782ms with 184 VGPR max; slab_wide_u4 gave 13.586644ms with 195 VGPR; the selected wide implementation gave 13.294831ms with a build-wide maximum of 138 VGPR (the selected PoPE kernel itself uses 120 VGPR). Small-N performance also regressed for the slab version.

Unroll4 alone was effectively flat. Unroll8 spilled 25 VGPRs with 104 bytes/lane scratch and was rejected before timing. Removing scheduling barriers regressed the tested shapes. P-transposed BM128 reached 13.226289ms in one comparison, but the tiny difference, greater register use and short-shape regression did not justify replacing the simpler selection.

Evidence: results/v2_attention_wide.json, v2_attention_ablations.json, v2_attention_pope128.json and v2_attention_pt.json; reproduction: bench/bench_v2_attention.py.

### FFN and numerical freedom

The fused FF1 path used by the D256 production checkpoints is mm -> fused Bias+GELU in place. Moving bias into the activation allows the faster beta=0 GEMM path; in-place activation also avoids a separate output allocation. It does not imply that an arbitrary fused GEMM is always faster.

The five retained offline (M,K,N) signatures are:

| Signature | mm default -> tuned (ms) | Speedup | addmm speedup |
|---|---:|---:|---:|
| (106826,256,1024) | 3.712983 -> 1.669493 | 2.225137x | 1.699219x |
| (213652,256,1024) | 7.339995 -> 3.333811 | 2.203276x | 1.526152x |
| (71362,256,1024) | 2.491573 -> 1.101234 | 2.263026x | 1.694133x |
| (58776,384,1536) | 4.540376 -> 2.008978 | 2.260043x | 1.595833x |
| (56880,384,1536) | 4.455482 -> 1.935689 | 2.296467x | 1.578973x |

The native signature omits alpha/beta, so both beta=0 and beta=1 were tested before retaining a row. FF2 candidates gave only about 0.994-1.017x and were excluded. Two accepted solutions differ numerically: worst absolute difference 0.001953125, minimum synthetic GEMM SNR 98.9431dB; all repeats were deterministic and finite. Useful numerical drift was accepted, then tested through the trained checkpoints.

The final per-solution profile limit was five iterations/10ms; the installed native tuner also performs preliminary screening. Production never runs online tuning or recording. Validators are GCN_ARCH_NAME=gfx1030, HIPBLASLT_VERSION=100401-8d1ae90e, HIP_VERSION=715, PT_VERSION=2.11.0 and ROCBLAS_VERSION=5.6.0.8d1ae90e. Other hardware, library versions or shapes use their normal GEMM path.

Runtime defaults select rocBLAS and disable hipBLASLt candidate registration before enabling TunableOp. This avoids an observed unsupported gfx1030 hipBLASLt catalog lookup even for untuned baddbmm shapes. Explicit conflicting user flags are preserved by declining this optimization. Actual FP16 and FP32 strided baddbmm were tested unchanged. The validated lifecycle is a fresh process.

The combined QKV+gates projection and FF2 addmm reassociation remain reproducible options. In the 30-second trained diagnostic, all-fused+tuned took 3.1263s at 67.132dB; separate QKV with native FF2 residual took 3.0247s at 68.994dB. FF2 reassociation also retains a residual+bias add, so it is not represented as eliminating every epilogue pass. Measured end-to-end behavior selected the defaults.

Amdahl's law limits the claim: even doubling an entire 24%-of-runtime FFN would yield only 1/(0.76+0.24/2)=1.136x overall. The measured GEMM speedups are not advertised as whole-model speedups.

The first formal six-stem run exposed a D384-specific quality failure: fused FFN produced 56.9573dB vs the random-init SDPA reference, below the required 57dB, despite 0.249574s latency. The actual v1 reference score was 57.3304dB. Bias rounding and disabling attention addmm did not repair it. Native biased FFN restored 57.3042dB; its output was bitwise identical to the cached linear+GELU candidate, and avoiding the separate FFN cache lowered measured peak memory by another 41.08MiB. The diagnostic native path took 0.259886s at 2572.46MiB, versus the cached linear path's 0.259529s at 2613.55MiB. Therefore D384 defaults to the native FFN while keeping offline rocBLAS acceleration. The corrected production selection was then rerun through formal ABBA. D256 keeps the faster fused path.

Evidence: results/v2_tunable_ffn.json, v2_tunable_runtime_check.json, v2_fusion_ablations.json, v2_6stem_snr_diagnostic.json; table: hip/tuning/gfx1030_80cu.csv.

### Mel CSR and bounded stem memory

For frequency f, CSR stores the ordered contributing mask indices I_f. Each output thread computes

    average_mask[f,t] = sum(mask[j,t] for j in I_f) / len(I_f)
    output[f,t] = stft[f,t] * average_mask[f,t].

A fixed summation order needs no scatter atomic. Averaging, complex multiplication and output layout are fused; an empty frequency has zero output. Construction validates the declared overlap counts, and kernel guards prevent invalid CSR accesses.

At stereo/T948, reconstruction fell from 0.28460ms to 0.06464ms (4.403x), with workspace 73.454 -> 15.173MiB. SNR was 150.443dB, C++/ctypes were bitwise identical, and repeated output matched. These are reconstruction-stage numbers. Installed audio-separator ignores its stored zero_dc/skip_connection fields in its original forward; v2 preserves that actual behavior, while MSST keeps its own supported flags.

Six-stem batching reduces the hidden activation workspace from scaling with all S stems to the chosen group size. In-place tanh avoids a second full hidden activation. A D384/S6/F62/T948 diagnostic measured:

| Group | MaskEstimator median ms | Additional workspace MiB | Diagnostic peak MiB |
|---|---:|---:|---:|
| v1, all 6 | 36.741 | 2326.293 | 4221.764 |
| v2, 1 | 37.645 | 309.942 | 2294.392 |
| v2, 2 | 38.270 | 576.090 | 2560.546 |
| v2, 3 | 37.501 | 841.413 | 2825.873 |
| v2, 6 + in-place tanh | 37.042 | 1638.386 | 3622.846 |

All outputs were bitwise equal to v1. Default group1 cuts workspace 86.68% while the isolated estimator is 2.46% slower; it is a memory tradeoff, not an estimator-only speed win. Diagnostic peaks include live test tensors, so the actual complete-model peak must be taken from the formal MCV table above.

Evidence: results/v2_masks_ablation.json, v2_cross_venv_mel.json.

### Axial layout and CPU/GPU overlap

A singleton einops pack still concatenated and materialized the axial input. A per-model forward wrapper replaces only that singleton pack with a view/reshape; it does not monkeypatch module-global einops. The new D192/256/384/512 RMSNorm reads the strided rank-3 view directly into contiguous output, combining layout conversion with normalization. Multi-batch cases may still require a reshape copy where strides demand one.

MCV starts its isolated HIP worker while full-mix DSP, loudness, MP3 and plotting work run on CPU. It joins before vocal-dependent work, then overlaps vocal MP3 with instrumental CQT. Full-mix and instrumental CQT data stay separate. Shared STFT-derived features preserve the original DSP arithmetic.

The serial dependency approximates T_GPU+T_CPU. The new dependency approximates max(T_GPU,T_pre-vocal_CPU)+T_post-vocal_CPU, subject to real resource contention and startup costs. Process creation, model loading and output files remain inside the E2E measurement.

The GPU idle gate now distinguishes a confirmed runtime-suspended discrete GPU from an absent one. It accepts suspended-before-and-after with runtime_usage=0; active/unreadable, pending use and high utilization remain rejected. The unchanged v1 gate cannot read the suspended sensor, so formal pipeline measurements use one empty parent GPU context outside all timed windows, equally for both arms, and verify a real readable idle sensor. No model occupies that parent context.

## 4. Build, ABI and correctness coverage

- Universal fat binary: **20 kernels per target, 60 total**; gfx1030/gfx1031/gfx1032.
- **0 VGPR spills, 0 SGPR spills, 0 scratch, 0 compiler warnings; max LDS 32768 bytes.**
- C++ seplab_hip_cpp and pure extern-C librdna2_seplab.so / _CtypesSeplabExt expose matching new operators and rejection contracts.
- D192/256/384/512 RoPE and PoPE Transformer outputs are finite and bitwise identical between C++ and ctypes. Tests require real HIP dispatch, so fallback cannot satisfy the comparison.
- Packed RoPE/PoPE prologues are tested at H=1/4/8; D is the model embedding width, not PoPE's Dqk=128 and Dv=64.
- Existing unequal-NQ/NK, edge lengths, large-grid chunking, nondefault stream, mutation invalidation, training/autograd fallbacks and cross-venv regression tests pass.
- Actual protected .venv-vr audio-separator runs both its BSR smoke and a forced pure-ctypes Mel smoke. The latter CSR-on/off comparison has SNR136.5638dB, finite deterministic output; it is a feature smoke, not a trained full-song quality claim.
- Included source files participate in extension staleness checks; both bindings reject aliasing x/bias storage for in-place Bias+GELU.

Evidence: [build manifest](results/hip_build_manifest.json), [new ops](results/v2_new_ops_verification.json), [regression](results/v2_unit_ops_verification.json), [cross-venv](results/v2_cross_venv_mel.json), [lifecycle](results/v2_mcv_lifecycle_validation.json), [idle gate](results/v2_mcv_gate_validation.json).

Compiler resource table (maximum register/LDS use and minimum reported occupancy across all three targets):

| Kernel | VGPR | SGPR | LDS bytes | Compiler waves/SIMD |
|---|---:|---:|---:|---:|
| `l2norm_scale_d256_fp16` | 24 | 9 | 0 | 16 |
| `qkv_rope_split_d64_fp16` | 28 | 16 | 0 | 16 |
| `qkv_pope_split_d64_to_d128_fp16` | 39 | 22 | 0 | 16 |
| `attn_gate_transpose_d64_fp16` | 15 | 14 | 0 | 16 |
| `flash_d64_128x64_swz_fwd` | 138 | 22 | 32768 | 7 |
| `qkvg_rope_split_fp16` | 28 | 20 | 0 | 16 |
| `qkvg_pope_split_fp16` | 39 | 24 | 0 | 16 |
| `bias_gelu_fp16` | 13 | 22 | 0 | 16 |
| `mel_mask_csr_fp16` | 24 | 28 | 0 | 16 |
| `l2norm_scale_fp16<192>` | 20 | 9 | 0 | 16 |
| `l2norm_scale_fp16<384>` | 32 | 9 | 0 | 16 |
| `l2norm_scale_fp16<512>` | 41 | 9 | 0 | 16 |
| `flash_asym_64x64_fwd<64,64,true>` | 56 | 22 | 24576 | 8 |
| `flash_asym_64x64_fwd<64,64,false>` | 120 | 21 | 24576 | 8 |
| `flash_asym_64x64_fwd<128,64,true>` | 56 | 20 | 32768 | 8 |
| `flash_asym_64x64_fwd<128,64,false>` | 120 | 21 | 32768 | 8 |
| `l2norm_strided_fp16<192>` | 20 | 14 | 0 | 16 |
| `l2norm_strided_fp16<256>` | 24 | 14 | 0 | 16 |
| `l2norm_strided_fp16<384>` | 32 | 14 | 0 | 16 |
| `l2norm_strided_fp16<512>` | 42 | 14 | 0 | 16 |

Library SHA256:

    fd6070c92bc608c126facedb90ecedfa24038d7c539c213814b70ce6faf96b39

## 5. Isolation, artifacts and release checks

All implementation changes are inside the isolated clone. The four named upstream trees were kept read-only. The requested immutable manifest check reported **532 verified files, mismatches=0** at the start and again after the work. Its manifest covers 532 listed files; it has no applio-lab entries, so it is not described as a hash audit of every file in all four trees.

The v1 worktree uses 09c0d28. An existing unanchored models ignore rule also excluded src/msst-main/models from v1 git tracking. bench/prepare_v1_floor.py materialized 121 unchanged architecture source dependencies and verified their hashes, allowing each benchmark arm to import within its own root. No upstream architecture file was edited.

Delivered files:

- REPORT_SEPLAB_V2.md
- PATCH_SEPLAB_V2_FROM_MAIN.diff (cf2c4b4 -> final v2)
- PATCH_SEPLAB_V2_INCREMENTAL.diff (09c0d28 -> final v2)
- results/v2_final_validation.json
- results/v2_cache/v2_release_receipt.json (post-commit patch hashes, commit identity, clean status and final telemetry)

The patch receipt is outside the patch itself to avoid circular self-hashing. Both patches are checked forward against a private index of their exact baseline and in reverse against the final working tree, using git apply --check --whitespace=error. The final receipt also checks a clean git status. The temporary /tmp/seplab_v1_floor is removed after those checks.

Final acceptance telemetry before packaging: **16.39 MiB VRAM**, busy **0%** (confirmed_runtime_suspended). Post-commit telemetry is in the release receipt.

Blind 60-120s v1/v2 pairs are under results/listen_hip/v2_ab_<model>_X.wav and _Y.wav, with a mode-0600 .v2.key.json. They are level-matched listening aids; numerical quality uses the original full waveforms. No human listening verdict is claimed, and no audio was uploaded externally.

## 6. Reproduction

Use the existing isolated clone and its read-only model/data/venv links. Recreate the temporary baseline at the exact v1 commit before rerunning the final validator; it intentionally verifies live baseline provenance.

    git worktree add --detach /tmp/seplab_v1_floor 09c0d28
    ln -s <worktree>/seplab-rdna2-direct-hip/.venv /tmp/seplab_v1_floor/.venv
    ln -s <worktree>/seplab-rdna2-direct-hip/models /tmp/seplab_v1_floor/models
    ln -s <worktree>/seplab-rdna2-direct-hip/data /tmp/seplab_v1_floor/data
    ./.venv/bin/python -B bench/prepare_v1_floor.py
    bash /tmp/seplab_v1_floor/hip/build.sh
    bash hip/build.sh --update-manifest
    ./.venv/bin/python -B bench/test_seplab_ops.py
    ./.venv/bin/python -B bench/test_v2_new_ops.py
    ./.venv/bin/python -B bench/run_fullsong_abba_and_listen.py --compare-root /tmp/seplab_v1_floor
    ./.venv/bin/python -B bench/bench_mcv_e2e.py --compare-root /tmp/seplab_v1_floor
    ./.venv/bin/python -B bench/verify_upstream_immutability.py
    ./.venv/bin/python -B bench/validate_v2_release.py

Run GPU jobs serially. Set PYTHONDONTWRITEBYTECODE=1 and keep NUMBA_CACHE_DIR, MPLCONFIGDIR, XDG_CACHE_HOME and MIOpen caches under the clone; the formal MCV child environments do this explicitly. Rebuilding on a different toolchain changes the binary hash and requires fresh benchmark evidence. The optional offline tuner is not needed for ordinary use.

After committing the intended final tree, packaging and read-only release verification are:

    ./.venv/bin/python -B bench/validate_v2_release.py --check-only --create-patches --require-patches --require-clean --receipt
    git worktree remove --force /tmp/seplab_v1_floor

### Deployment commands for a separately approved installation

These commands are documentation only; they were not executed. The current task keeps the production vault read-only. After a separate installation decision:

    bash mcv/deploy_to_vault.sh ~/DevSpace/music-craft-vault/scripts
    SEPLAB_HIP_ROOT=<worktree>/seplab-rdna2-direct-hip ./.venv/bin/python -B ~/DevSpace/music-craft-vault/scripts/analyze_track.py --audio ~/DevSpace/music-craft-vault/tracks/track_036_314s.wav --out results/deploy_smoke --vocal-mode hip

Set SEPLAB_HIP_ROOT explicitly for the installed command so it uses the accepted v2 clone. The deploy helper copies the two MCV scripts and keeps original backups; it does not install the kernel library into another tree.

No deployment or write-back to sep-lab, music-craft-vault, forgem/rdna2-hip-kernels or applio-lab was performed.
