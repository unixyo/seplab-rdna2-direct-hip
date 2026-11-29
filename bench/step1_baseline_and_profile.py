#!/usr/bin/env python3
"""Step 1: Unlock BS-PF-SV_V2, capture 30s golden references, and profile exact stage breakdown."""
from __future__ import annotations

import collections
import json
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parent.parent
# Strict local isolation: prepend local PoPE-pytorch and msst-main BEFORE .venv editable links!
sys.path.insert(0, str(REPO / "src" / "msst-main"))
sys.path.insert(0, str(REPO / "src" / "PoPE-pytorch"))

os.environ.setdefault("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1", "0")
os.environ.setdefault("MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_USER_DB_PATH", str(REPO / "miopen" / "db"))
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", str(REPO / "miopen" / "cache"))
os.environ.setdefault("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from utils.settings import get_model_from_config
from utils.model_utils import demix, prefer_target_instrument, strip_compile_prefix
from models.bs_roformer import attend as msst_attend
from models.bs_roformer import bs_roformer as bsr_mod
import PoPE_pytorch.attention as pope_attn_mod


def snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    ref64 = ref.astype(np.float64)
    diff64 = ref64 - est.astype(np.float64)
    p_sig = float(np.sum(ref64 * ref64))
    p_err = float(np.sum(diff64 * diff64))
    if p_err <= 1e-30:
        return 120.0
    return 10.0 * math.log10(p_sig / p_err)


def load_msst_model(cfg_path: Path, ckpt_path: Path, device: torch.device):
    model, config = get_model_from_config("bs_roformer", str(cfg_path))
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    for k in ("state", "state_dict", "model_state_dict"):
        if isinstance(ckpt, dict) and k in ckpt:
            ckpt = ckpt[k]
    model.load_state_dict(strip_compile_prefix(ckpt))
    model.eval().to(device)
    return model, config


def run_demix_timed(model, config, mix_np: np.ndarray, device: torch.device, warmup: int = 1, repeats: int = 2):
    target_inst = prefer_target_instrument(config)[0]
    for _ in range(warmup):
        _ = demix(config, model, mix_np, device, model_type="bs_roformer", pbar=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    out_wav = None
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = demix(config, model, mix_np, device, model_type="bs_roformer", pbar=False)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        out_wav = res[target_inst]
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return out_wav, times, peak_mib


def profile_single_chunk_stages(model, chunk_gpu: torch.Tensor, use_pope: bool):
    """Synchronized CUDA event stage breakdown on a single [B, 2, chunk_size] input."""
    timings_ms = collections.defaultdict(float)
    counts = collections.Counter()

    def wrap_module(mod, name):
        orig_fwd = mod.forward
        def wrapped(*a, **kw):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            out = orig_fwd(*a, **kw)
            ev1.record()
            ev1.synchronize()
            timings_ms[name] += ev0.elapsed_time(ev1)
            counts[name] += 1
            return out
        mod.forward = wrapped
        return orig_fwd

    restores = []
    restores.append((model.band_split, "forward", wrap_module(model.band_split, "band_split_62loop")))
    restores.append((model.final_norm, "forward", wrap_module(model.final_norm, "final_norm")))
    for m_idx, me in enumerate(model.mask_estimators):
        restores.append((me, "forward", wrap_module(me, "mask_estimator_62loop")))
    for l_idx, blk in enumerate(model.layers):
        t_tr, f_tr = blk[-2], blk[-1]
        t_attn, t_ff = t_tr.layers[0]
        f_attn, f_ff = f_tr.layers[0]
        restores.append((t_attn, "forward", wrap_module(t_attn, "time_attention_total")))
        restores.append((t_ff, "forward", wrap_module(t_ff, "time_ffn")))
        restores.append((f_attn, "forward", wrap_module(f_attn, "freq_attention_total")))
        restores.append((f_ff, "forward", wrap_module(f_ff, "freq_ffn")))

    try:
        with torch.cuda.amp.autocast(enabled=True), torch.no_grad():
            _ = model(chunk_gpu)
            torch.cuda.synchronize()
            timings_ms.clear()
            counts.clear()
            ev_all0 = torch.cuda.Event(enable_timing=True)
            ev_all1 = torch.cuda.Event(enable_timing=True)
            ev_all0.record()
            _ = model(chunk_gpu)
            ev_all1.record()
            ev_all1.synchronize()
            total_ms = ev_all0.elapsed_time(ev_all1)
    finally:
        for obj, attr, orig in restores:
            setattr(obj, attr, orig)

    accounted = sum(timings_ms.values())
    timings_ms["stft_istft_and_rearrange_other"] = max(0.0, total_ms - accounted)
    timings_ms["chunk_forward_total"] = total_ms
    return {
        "ms": {k: round(v, 3) for k, v in sorted(timings_ms.items(), key=lambda kv: -kv[1])},
        "pct": {k: round(100.0 * v / total_ms, 2) for k, v in sorted(timings_ms.items(), key=lambda kv: -kv[1]) if k != "chunk_forward_total"},
        "calls": dict(counts),
    }


def main():
    device = torch.device("cuda:0")
    wav_path = REPO / "data" / "in_ex" / "mix_120_150.wav"
    mix_np, sr = librosa.load(str(wav_path), sr=44100, mono=False)
    print(f"Loaded 30s excerpt: shape={mix_np.shape}, sr={sr}, device={torch.cuda.get_device_name(0)}")

    orig_attend_fa = msst_attend.Attend.flash_attn
    orig_pope_fa = bsr_mod.flash_attn_with_pope

    # Patch Attend.flash_attn so unrestricted SDPA works on gfx1030 (which reports cc 10.3 without ROCm FLASH backend)
    def sdpa_unrestricted(self, q, k, v):
        if self.scale is not None:
            q = q * (self.scale / (q.shape[-1] ** -0.5))
        drop = self.dropout if self.training else 0.0
        return F.scaled_dot_product_attention(q, k, v, dropout_p=drop)

    # Also prepare old Triton FA wrapper for exact baseline comparison
    os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE")
    sys.path.insert(0, os.environ.get("TRITON_FA_ROOT", str(Path.home() / "DevSpace" / "rdna2-fa-lab01" / "src" / "flash-attention")))
    from flash_attn import flash_attn_func

    def triton_fa_wrapper(self, q, k, v):
        if self.scale is not None:
            q = q * (self.scale / (q.shape[-1] ** -0.5))
        drop = self.dropout if self.training else 0.0
        if q.is_cuda and q.dtype == torch.float16 and q.shape[-1] <= 128 and drop == 0.0:
            return flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v, dropout_p=drop)

    summary = {"sr": sr, "excerpt_sec": round(mix_np.shape[-1] / sr, 3), "models": {}}
    golden_dir = REPO / "results" / "golden_30s"

    # 1. deeffect (BS-Roformer)
    print("\n=== [1/3] deeffect (BS-Roformer) ===")
    m_de, cfg_de = load_msst_model(
        REPO / "models/deeffect/gilliaan_bsroformer_deeffect_v1beta.yaml",
        REPO / "models/deeffect/gilliaan_bsroformer_deeffect_v1beta.ckpt",
        device,
    )
    msst_attend.Attend.flash_attn = sdpa_unrestricted
    ref_de, t_de_sdpa, vram_de_sdpa = run_demix_timed(m_de, cfg_de, mix_np, device, warmup=1, repeats=2)
    sf.write(str(golden_dir / "deeffect_sdpa_golden.wav"), ref_de.T, sr, subtype="FLOAT")

    msst_attend.Attend.flash_attn = triton_fa_wrapper
    tri_de, t_de_tri, vram_de_tri = run_demix_timed(m_de, cfg_de, mix_np, device, warmup=1, repeats=2)
    snr_de_tri = snr_db(ref_de, tri_de)
    print(f"  deeffect SDPA={min(t_de_sdpa):.3f}s ({vram_de_sdpa:.0f} MiB) | TritonFA={min(t_de_tri):.3f}s ({vram_de_tri:.0f} MiB) | SNR={snr_de_tri:.2f} dB")

    cs_de = cfg_de.inference.chunk_size if "chunk_size" in cfg_de.inference else cfg_de.audio.chunk_size
    chunk_de = torch.randn(1, 2, cs_de, device=device, dtype=torch.float32)
    prof_de = profile_single_chunk_stages(m_de, chunk_de, use_pope=False)
    print("  deeffect stage pct (with TritonFA):", prof_de["pct"])
    summary["models"]["deeffect"] = {
        "sdpa_30s_sec": t_de_sdpa,
        "triton_30s_sec": t_de_tri,
        "triton_vs_sdpa_snr_db": round(snr_de_tri, 3),
        "max_abs_diff": float(np.max(np.abs(ref_de - tri_de))),
        "peak_vram_mib_triton": round(vram_de_tri, 1),
        "single_chunk_profile_triton": prof_de,
    }
    del m_de, chunk_de
    torch.cuda.empty_cache()

    # 2. karaoke_fb (BS-Roformer, batch_size=2, overlap=4)
    print("\n=== [2/3] karaoke_fb (BS-Roformer) ===")
    m_ka, cfg_ka = load_msst_model(
        REPO / "models/karaoke_fb/config_karaoke_frazer_becruily.yaml",
        REPO / "models/karaoke_fb/bs_roformer_karaoke_frazer_becruily.ckpt",
        device,
    )
    msst_attend.Attend.flash_attn = sdpa_unrestricted
    ref_ka, t_ka_sdpa, vram_ka_sdpa = run_demix_timed(m_ka, cfg_ka, mix_np, device, warmup=1, repeats=1)
    sf.write(str(golden_dir / "karaoke_fb_sdpa_golden.wav"), ref_ka.T, sr, subtype="FLOAT")

    msst_attend.Attend.flash_attn = triton_fa_wrapper
    tri_ka, t_ka_tri, vram_ka_tri = run_demix_timed(m_ka, cfg_ka, mix_np, device, warmup=1, repeats=2)
    snr_ka_tri = snr_db(ref_ka, tri_ka)
    print(f"  karaoke_fb SDPA={min(t_ka_sdpa):.3f}s | TritonFA={min(t_ka_tri):.3f}s ({vram_ka_tri:.0f} MiB) | SNR={snr_ka_tri:.2f} dB")
    summary["models"]["karaoke_fb"] = {
        "sdpa_30s_sec": t_ka_sdpa,
        "triton_30s_sec": t_ka_tri,
        "triton_vs_sdpa_snr_db": round(snr_ka_tri, 3),
        "max_abs_diff": float(np.max(np.abs(ref_ka - tri_ka))),
        "peak_vram_mib_triton": round(vram_ka_tri, 1),
    }
    del m_ka
    torch.cuda.empty_cache()

    # 3. BS-PF-SV_V2 (PolarFormer / PoPE — FIRST EVER GPU UNLOCK!)
    print("\n=== [3/3] BS-PF-SV_V2 (PolarFormer / PoPE) ===")
    m_pf, cfg_pf = load_msst_model(
        REPO / "models/solovoice/BS-PF-SV_V2.yaml",
        REPO / "models/solovoice/BS-PF-SV_V2.ckpt",
        device,
    )

    def pope_nonfused_ref(*a, **kw):
        kw["fused"] = False
        return orig_pope_fa(*a, **kw)

    bsr_mod.flash_attn_with_pope = pope_nonfused_ref
    ref_pf, t_pf_fp32, vram_pf_fp32 = run_demix_timed(m_pf, cfg_pf, mix_np, device, warmup=1, repeats=2)
    assert np.isfinite(ref_pf).all(), "Non-finite samples in BS-PF-SV_V2 reference!"
    sf.write(str(golden_dir / "solovoice_pope_fp32_golden.wav"), ref_pf.T, sr, subtype="FLOAT")
    print(f"  BS-PF-SV_V2 UNLOCKED! FP32 non-fused 30s={min(t_pf_fp32):.3f}s ({vram_pf_fp32:.0f} MiB), peak={np.max(np.abs(ref_pf)):.4f}, rms={np.sqrt(np.mean(ref_pf**2)):.4f}")

    cs_pf = cfg_pf.inference.chunk_size if "chunk_size" in cfg_pf.inference else cfg_pf.audio.chunk_size
    chunk_pf = torch.randn(1, 2, cs_pf, device=device, dtype=torch.float32)
    prof_pf = profile_single_chunk_stages(m_pf, chunk_pf, use_pope=True)
    print("  BS-PF-SV_V2 stage pct (FP32 non-fused):", prof_pf["pct"])

    # Probe upstream Triton PoPE (fused=True) to document exact behavior/speed/error on gfx1030
    triton_pope_info = {}
    try:
        bsr_mod.flash_attn_with_pope = orig_pope_fa
        tri_pf, t_pf_tri, vram_pf_tri = run_demix_timed(m_pf, cfg_pf, mix_np, device, warmup=1, repeats=2)
        triton_pope_info = {
            "status": "ok",
            "triton_pope_30s_sec": t_pf_tri,
            "snr_vs_fp32_db": round(snr_db(ref_pf, tri_pf), 3),
            "max_abs_diff": float(np.max(np.abs(ref_pf - tri_pf))),
            "peak_vram_mib": round(vram_pf_tri, 1),
        }
        print(f"  Upstream Triton PoPE: {min(t_pf_tri):.3f}s | SNR={triton_pope_info['snr_vs_fp32_db']} dB")
    except Exception as exc:
        triton_pope_info = {"status": "failed", "error": repr(exc)}
        print(f"  Upstream Triton PoPE failed as expected: {exc!r}")

    summary["models"]["solovoice_pope"] = {
        "fp32_nonfused_30s_sec": t_pf_fp32,
        "peak_vram_mib_fp32": round(vram_pf_fp32, 1),
        "rms": float(np.sqrt(np.mean(ref_pf ** 2))),
        "single_chunk_profile_fp32_nonfused": prof_pf,
        "upstream_triton_pope_probe": triton_pope_info,
    }

    out_json = REPO / "results" / "step1_30s_baselines_and_profile.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out_json}")


if __name__ == "__main__":
    main()
