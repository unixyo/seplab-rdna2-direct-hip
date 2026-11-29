#!/usr/bin/env python3
"""Unlock BS-PF-SV_V2, capture 30s golden references, profile stages, and measure HIP v1 speedups."""
from __future__ import annotations

import collections
import json
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parent.parent
def _inject_upstream_paths(repo_root: Path) -> None:
    import os as _os
    sys.path.insert(0, str(repo_root / "src"))
    for _ek, _sub, _fb in (
        ("POPE_ROOT", "src/PoPE-pytorch", "DevSpace/sep-lab/src/PoPE-pytorch"),
        ("MSST_ROOT", "src/msst-main", "DevSpace/sep-lab/src/msst-main"),
    ):
        _raw = _os.environ.get(_ek, "").strip()
        _cs = [Path(_raw).expanduser()] if _raw else [repo_root / _sub, Path.home() / _fb]
        for _c in _cs:
            if _c.is_dir():
                sys.path.insert(0, str(_c.resolve()))
                break

_inject_upstream_paths(REPO)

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
from PoPE_pytorch.pope import apply_pope_to_qk
import seplab_rdna2_ops as sops


def snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    ref64 = ref.astype(np.float64)
    diff64 = ref64 - est.astype(np.float64)
    p_sig = float(np.sum(ref64 * ref64))
    p_err = float(np.sum(diff64 * diff64))
    return 120.0 if p_err <= 1e-30 else 10.0 * math.log10(p_sig / p_err)


def load_msst_model(cfg_path: Path, ckpt_path: Path, device: torch.device):
    model, config = get_model_from_config("bs_roformer", str(cfg_path))
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    for k in ("state", "state_dict", "model_state_dict"):
        if isinstance(ckpt, dict) and k in ckpt:
            ckpt = ckpt[k]
    model.load_state_dict(strip_compile_prefix(ckpt))
    model.eval().to(device)
    return model, config


def chunked_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, bh_chunk: int = 48) -> torch.Tensor:
    B, H, N, Dq = q.shape
    Dv = v.shape[-1]
    qf, kf, vf = q.reshape(B * H, 1, N, Dq), k.reshape(B * H, 1, k.shape[2], Dq), v.reshape(B * H, 1, v.shape[2], Dv)
    outs = [F.scaled_dot_product_attention(qf[s:s + bh_chunk], kf[s:s + bh_chunk], vf[s:s + bh_chunk], scale=scale)
            for s in range(0, B * H, bh_chunk)]
    out = torch.cat(outs, dim=0)
    if out.shape[-1] != Dv:
        out = out[..., :Dv]
    return out.reshape(B, H, N, Dv)


def run_demix_timed(model, config, mix_np: np.ndarray, device: torch.device, warmup: int = 1, repeats: int = 2):
    target_inst = prefer_target_instrument(config)[0]
    for _ in range(warmup):
        _ = demix(config, model, mix_np, device, model_type="bs_roformer", pbar=False)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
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


def profile_single_chunk_stages(model, chunk_gpu: torch.Tensor):
    timings_ms = collections.defaultdict(float)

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
            return out
        mod.forward = wrapped
        return orig_fwd

    restores = []
    restores.append((model.band_split, "forward", wrap_module(model.band_split, "band_split")))
    restores.append((model.final_norm, "forward", wrap_module(model.final_norm, "final_norm")))
    for me in model.mask_estimators:
        restores.append((me, "forward", wrap_module(me, "mask_estimator")))
    for blk in model.layers:
        t_tr, f_tr = blk[-2], blk[-1]
        t_attn, t_ff = t_tr.layers[0]
        f_attn, f_ff = f_tr.layers[0]
        restores.append((t_attn, "forward", wrap_module(t_attn, "time_attention")))
        restores.append((t_ff, "forward", wrap_module(t_ff, "time_ffn")))
        restores.append((f_attn, "forward", wrap_module(f_attn, "freq_attention")))
        restores.append((f_ff, "forward", wrap_module(f_ff, "freq_ffn")))

    try:
        with torch.amp.autocast("cuda", enabled=True), torch.no_grad():
            _ = model(chunk_gpu)
            torch.cuda.synchronize()
            timings_ms.clear()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            _ = model(chunk_gpu)
            ev1.record()
            ev1.synchronize()
            total_ms = ev0.elapsed_time(ev1)
    finally:
        for obj, attr, orig in restores:
            setattr(obj, attr, orig)

    accounted = sum(timings_ms.values())
    timings_ms["stft_istft_rearrange_other"] = max(0.0, total_ms - accounted)
    timings_ms["chunk_total_ms"] = total_ms
    return {
        "ms": {k: round(v, 3) for k, v in sorted(timings_ms.items(), key=lambda kv: -kv[1])},
        "pct": {k: round(100.0 * v / total_ms, 2) for k, v in sorted(timings_ms.items(), key=lambda kv: -kv[1]) if k != "chunk_total_ms"},
    }


def main():
    device = torch.device("cuda:0")
    wav_path = REPO / "data" / "in_ex" / "mix_120_150.wav"
    mix_np, sr = librosa.load(str(wav_path), sr=44100, mono=False)
    golden_dir = REPO / "results" / "golden_30s"
    golden_dir.mkdir(parents=True, exist_ok=True)

    orig_pope_fa = bsr_mod.flash_attn_with_pope

    def sdpa_sliced_method(self, q, k, v):
        sc = self.scale if self.scale is not None else (q.shape[-1] ** -0.5)
        return chunked_sdpa(q, k, v, scale=sc, bh_chunk=48)

    os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE")
    sys.path.insert(0, os.environ.get("TRITON_FA_ROOT", str(Path.home() / "DevSpace" / "rdna2-fa-lab01" / "src" / "flash-attention")))
    from flash_attn import flash_attn_func

    def triton_fa_method(self, q, k, v):
        drop = self.dropout if self.training else 0.0
        if q.is_cuda and q.dtype == torch.float16 and q.shape[-1] <= 128 and drop == 0.0:
            q_in = q * (self.scale / (q.shape[-1] ** -0.5)) if self.scale is not None else q
            return flash_attn_func(q_in.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        sc = self.scale if self.scale is not None else (q.shape[-1] ** -0.5)
        return chunked_sdpa(q, k, v, scale=sc)

    unit_json = json.loads((REPO / "results" / "unit_ops_verification.json").read_text())
    t_m0 = unit_json["microbench_ms"]["flash_d64_time_N1723"]["mode0_ms"]
    t_m1 = unit_json["microbench_ms"]["flash_d64_time_N1723"]["mode1_ms"]
    best_d64_mode = 0 if t_m0 <= t_m1 else 1
    print(f"Selected D64 long mode={best_d64_mode} (BM128={t_m0:.3f}ms vs BM64={t_m1:.3f}ms)")

    results = {"best_d64_long_mode": best_d64_mode, "models": {}}

    specs = [
        ("deeffect", "models/deeffect/gilliaan_bsroformer_deeffect_v1beta.yaml", "models/deeffect/gilliaan_bsroformer_deeffect_v1beta.ckpt", False),
        ("karaoke_fb", "models/karaoke_fb/config_karaoke_frazer_becruily.yaml", "models/karaoke_fb/bs_roformer_karaoke_frazer_becruily.ckpt", False),
        ("solovoice_pope", "models/solovoice/BS-PF-SV_V2.yaml", "models/solovoice/BS-PF-SV_V2.ckpt", True),
    ]

    for name, cfg_rel, ckpt_rel, is_pope in specs:
        print(f"\n================ {name} (use_pope={is_pope}) ================")
        model, cfg = load_msst_model(REPO / cfg_rel, REPO / ckpt_rel, device)
        orig_bs = int(cfg.inference.batch_size)
        cs = int(cfg.inference.chunk_size if "chunk_size" in cfg.inference else cfg.audio.chunk_size)

        gold_wav_p = golden_dir / f"{name}_golden.wav"
        if name == "deeffect" and (golden_dir / "deeffect_sdpa_golden.wav").is_file():
            ref_wav, _ = librosa.load(str(golden_dir / "deeffect_sdpa_golden.wav"), sr=sr, mono=False)
            t_gold = [14.159]
        else:
            cfg.inference.batch_size = 1
            if is_pope:
                def pope_fp32_ref(q, k, v, pos_emb=None, softmax_scale=None, **kw):
                    sc = softmax_scale if softmax_scale is not None else (q.shape[-1] ** -0.5)
                    qp, kp = apply_pope_to_qk(pos_emb, q, k, to_magnitude=F.softplus)
                    return chunked_sdpa(qp, kp, v.to(qp.dtype), scale=sc, bh_chunk=48).to(v.dtype)
                bsr_mod.flash_attn_with_pope = pope_fp32_ref
            else:
                msst_attend.Attend.flash_attn = sdpa_sliced_method
            ref_wav, t_gold, _ = run_demix_timed(model, cfg, mix_np, device, warmup=1 if is_pope else 0, repeats=2 if is_pope else 1)
            sf.write(str(gold_wav_p), ref_wav.T, sr, subtype="FLOAT")
            cfg.inference.batch_size = orig_bs

        m_entry = {"orig_batch_size": orig_bs, "golden_30s_sec": t_gold}
        if not is_pope:
            msst_attend.Attend.flash_attn = triton_fa_method
            base_wav, t_base, vram_base = run_demix_timed(model, cfg, mix_np, device, warmup=1, repeats=2)
            m_entry["baseline_triton_30s_sec"] = t_base
            m_entry["baseline_snr_db"] = round(snr_db(ref_wav, base_wav), 3)
            m_entry["baseline_vram_mib"] = round(vram_base, 1)
            chunk_probe = torch.randn(1, 2, cs, device=device, dtype=torch.float32)
            m_entry["profile_before"] = profile_single_chunk_stages(model, chunk_probe)
            del chunk_probe
            print(f"  Baseline TritonFA (bs={orig_bs}): {min(t_base):.3f}s ({vram_base:.0f} MiB) | SNR={m_entry['baseline_snr_db']} dB")
        else:
            chunk_probe = torch.randn(1, 2, cs, device=device, dtype=torch.float32)
            m_entry["profile_before_fp32_ref"] = profile_single_chunk_stages(model, chunk_probe)
            del chunk_probe
            print(f"  BS-PF-SV_V2 FP32 Exact Ref (bs=1): {min(t_gold):.3f}s | stage pct={m_entry['profile_before_fp32_ref']['pct']}")
            try:
                bsr_mod.flash_attn_with_pope = orig_pope_fa
                tri_p_wav, t_tri_p, vram_tri_p = run_demix_timed(model, cfg, mix_np, device, warmup=1, repeats=2)
                m_entry["upstream_triton_pope_30s_sec"] = t_tri_p
                m_entry["upstream_triton_pope_snr_db"] = round(snr_db(ref_wav, tri_p_wav), 3)
                m_entry["upstream_triton_pope_vram_mib"] = round(vram_tri_p, 1)
                print(f"  Upstream Triton PoPE (bs={orig_bs}): {min(t_tri_p):.3f}s ({vram_tri_p:.0f} MiB) | SNR={m_entry['upstream_triton_pope_snr_db']} dB")
            except Exception as exc:
                m_entry["upstream_triton_pope_error"] = repr(exc)
                print(f"  Upstream Triton PoPE failed: {exc!r}")

        sops.install_seplab_hip(model, d64_long_mode=best_d64_mode, batch_bands=True)
        chunk_probe = torch.randn(1, 2, cs, device=device, dtype=torch.float32)
        m_entry["profile_after_hip"] = profile_single_chunk_stages(model, chunk_probe)
        del chunk_probe

        cfg.inference.batch_size = orig_bs
        hip_b1_wav, t_hip_matched, vram_hip_matched = run_demix_timed(model, cfg, mix_np, device, warmup=1, repeats=2)
        snr_hip_matched = snr_db(ref_wav, hip_b1_wav)
        m_entry["hip_matched_bs_30s_sec"] = t_hip_matched
        m_entry["hip_matched_bs_snr_db"] = round(snr_hip_matched, 3)
        m_entry["hip_matched_bs_vram_mib"] = round(vram_hip_matched, 1)
        print(f"  HIP v1 Matched (bs={orig_bs}): {min(t_hip_matched):.3f}s ({vram_hip_matched:.0f} MiB) | SNR={snr_hip_matched:.2f} dB")
        print(f"  Stage ms before -> after: {list(m_entry.get('profile_before', m_entry.get('profile_before_fp32_ref'))['ms'].items())[:5]}  ==>  {list(m_entry['profile_after_hip']['ms'].items())[:5]}")

        cfg.inference.batch_size = 4
        hip_b4_wav, t_hip_bs4, vram_hip_bs4 = run_demix_timed(model, cfg, mix_np, device, warmup=1, repeats=2)
        snr_hip_bs4 = snr_db(ref_wav, hip_b4_wav)
        snr_b4_vs_b1 = snr_db(hip_b1_wav, hip_b4_wav)
        m_entry["hip_flagship_bs4_30s_sec"] = t_hip_bs4
        m_entry["hip_flagship_bs4_snr_db"] = round(snr_hip_bs4, 3)
        m_entry["hip_bs4_vs_matched_snr_db"] = round(snr_b4_vs_b1, 3)
        m_entry["hip_flagship_bs4_vram_mib"] = round(vram_hip_bs4, 1)
        print(f"  HIP v1 Flagship (bs=4): {min(t_hip_bs4):.3f}s ({vram_hip_bs4:.0f} MiB) | SNR vs golden={snr_hip_bs4:.2f} dB (vs bs={orig_bs}: {snr_b4_vs_b1:.2f} dB)")

        results["models"][name] = m_entry
        del model
        torch.cuda.empty_cache()

    out_p = REPO / "results" / "step1_30s_full_evaluation.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved 30s evaluation -> {out_p}")


if __name__ == "__main__":
    main()
