#!/usr/bin/env python3
"""Formal Full-Song (226.40s) Symmetric ABBA Benchmark + Blind Listening Bundle Generator.

Audit-hardened properties:
  1. Matched `use_torch_checkpoint=False` across BOTH Baseline and HIP arms in the primary ABBA
     (plus a separate `raw_yaml_ckpt_on_base_sec` measurement when YAML had `use_torch_checkpoint=True`).
  2. Single-arm GPU residency during each timed leg (`offload_other_arm`), so neither `max_memory_allocated`
     nor `Base_2` carries live weights/caches from the opposite arm.
  3. Pre-`nan_to_num` raw model output hook counting non-finite elements across all 4 ABBA legs (`assert == 0`).
  4. Dedicated 30s warmup before `upstream_triton_pope` reference measurement and reproducible JSON fields.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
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


def gpu_telemetry_snapshot() -> dict:
    snap = {}
    for card in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")):
        base = Path(card).parent
        try:
            tot = int((base / "mem_info_vram_total").read_text().strip())
            if tot < 4 * (1024 ** 3):
                continue  # skip small iGPU aperture; select the discrete RX 6900 XT (16 GiB)
            snap["vram_used_mib"] = round(int(Path(card).read_text().strip()) / (1024 ** 2), 2)
        except Exception:
            continue
        for hw in glob.glob(str(base / "hwmon" / "hwmon*" / "temp1_input")):
            try:
                snap["edge_temp_c"] = round(int(Path(hw).read_text().strip()) / 1000.0, 1)
            except Exception:
                pass
        sclk_p = base / "pp_dpm_sclk"
        if sclk_p.is_file():
            try:
                active = [ln.strip() for ln in sclk_p.read_text().splitlines() if "*" in ln]
                if active:
                    snap["active_sclk"] = active[0]
            except Exception:
                pass
        break
    return snap


def snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    r = ref.astype(np.float64)
    d = r - est.astype(np.float64)
    ps = float(np.sum(r * r))
    pe = float(np.sum(d * d))
    if ps <= 1e-30:
        raise ValueError("Reference waveform has near-zero energy!")
    return 120.0 if pe <= 1e-30 else 10.0 * math.log10(ps / pe)


def logmel_cosine(ref: np.ndarray, est: np.ndarray, sr: int = 44100) -> float:
    r_mono = np.mean(ref, axis=0, dtype=np.float32)
    e_mono = np.mean(est, axis=0, dtype=np.float32)
    mr = np.log1p(librosa.feature.melspectrogram(y=r_mono, sr=sr, n_fft=2048, hop_length=512, n_mels=128)).ravel().astype(np.float64)
    me = np.log1p(librosa.feature.melspectrogram(y=e_mono, sr=sr, n_fft=2048, hop_length=512, n_mels=128)).ravel().astype(np.float64)
    nr = float(np.linalg.norm(mr))
    ne = float(np.linalg.norm(me))
    if nr <= 1e-15 or ne <= 1e-15:
        return 1.0 if (nr <= 1e-15 and ne <= 1e-15) else 0.0
    return float(np.dot(mr, me) / (nr * ne))


def match_active_rms(wav: np.ndarray, target_rms: float = 0.08) -> np.ndarray:
    mono = np.mean(wav.astype(np.float64), axis=0)
    frame = 2205  # 50 ms at 44.1 kHz
    n_frames = len(mono) // frame
    if n_frames > 0:
        frames = mono[: n_frames * frame].reshape(n_frames, frame)
        frms = np.sqrt(np.mean(frames * frames, axis=1))
        med = float(np.median(frms))
        active = frms[frms >= med]
        cur_rms = float(np.sqrt(np.mean(active * active))) if len(active) else float(np.sqrt(np.mean(mono * mono)))
    else:
        cur_rms = float(np.sqrt(np.mean(mono * mono)))
    gain = target_rms / max(cur_rms, 1e-8)
    out = (wav.astype(np.float64) * gain).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > 0.99:
        out = (out * (0.99 / peak)).astype(np.float32)
    return out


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


def load_fresh_model(cfg_path: Path, ckpt_path: Path, device: torch.device):
    model, config = get_model_from_config("bs_roformer", str(cfg_path))
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    for k in ("state", "state_dict", "model_state_dict"):
        if isinstance(ckpt, dict) and k in ckpt:
            ckpt = ckpt[k]
    model.load_state_dict(strip_compile_prefix(ckpt))
    model.eval().to(device)
    return model, config


def count_nonfinite_gpu_async(obj, acc_gpu: torch.Tensor) -> None:
    if isinstance(obj, torch.Tensor) and obj.is_cuda:
        acc_gpu.add_((~torch.isfinite(obj)).sum())
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            count_nonfinite_gpu_async(x, acc_gpu)
    elif isinstance(obj, dict):
        for v in obj.values():
            count_nonfinite_gpu_async(v, acc_gpu)


def timed_run_isolated(model, cfg, mix_np: np.ndarray, device: torch.device):
    """Run demix while accumulating pre-nan_to_num non-finite count on GPU WITHOUT host sync inside timer."""
    inst = prefer_target_instrument(cfg)[0]
    raw_calls = {"n": 0}
    acc_gpu = torch.zeros((), device=device, dtype=torch.int64)

    def _raw_hook(_mod, _inp, out):
        raw_calls["n"] += 1
        count_nonfinite_gpu_async(out, acc_gpu)
        return None

    handle = model.register_forward_hook(_raw_hook)
    try:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        out = demix(cfg, model, mix_np, device, model_type="bs_roformer", pbar=False)[inst]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        vram_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        raw_nf = int(acc_gpu.item())
    finally:
        handle.remove()

    assert raw_calls["n"] > 0, "Forward hook did not fire!"
    return out, dt, vram_mib, raw_nf


def run_worktree_v1_vs_v2(v1_root: Path, models_filter: list, seconds: float = 0) -> dict:
    """Four fresh processes per model, matched warmup, quality and blind outputs."""
    import subprocess
    py_bin = REPO / ".venv" / "bin" / "python"
    worker = REPO / "bench" / "fullsong_v2_worker.py"
    artifacts = REPO / "results" / ("v2_fullsong" if not seconds else "v2_screen")
    artifacts.mkdir(parents=True, exist_ok=True)
    listen_dir = REPO / "results" / "listen_hip"
    if len(models_filter) != 3:
        listen_dir = listen_dir / ("partial_" + "_".join(sorted(models_filter)))
    listen_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "deeffect": ("models/deeffect/gilliaan_bsroformer_deeffect_v1beta.yaml", "models/deeffect/gilliaan_bsroformer_deeffect_v1beta.ckpt"),
        "karaoke_fb": ("models/karaoke_fb/config_karaoke_frazer_becruily.yaml", "models/karaoke_fb/bs_roformer_karaoke_frazer_becruily.ckpt"),
        "solovoice_pope": ("models/solovoice/BS-PF-SV_V2.yaml", "models/solovoice/BS-PF-SV_V2.ckpt"),
    }
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = ""
    env["NUMBA_CACHE_DIR"] = str(REPO / "results" / "v2_cache" / "numba")
    for key, sub in (("MIOPEN_USER_DB_PATH","db"),("MIOPEN_CUSTOM_CACHE_DIR","cache")):
        env[key] = str(REPO / "miopen" / sub)
    def leg(rt, name, label, backend="hip"):
        cfg, ck = specs[name]
        dest = artifacts / name / label
        cmd = [str(py_bin), "-B", str(worker), "--root", str(rt), "--config", cfg,
               "--checkpoint", ck, "--output", str(dest), "--backend", backend]
        if seconds:
            cmd.extend(["--seconds", str(seconds)])
        p = subprocess.run(cmd, env=env, cwd=str(REPO), text=True, capture_output=True)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "run.log").write_text(p.stdout + "\n" + p.stderr)
        if p.returncode:
            raise RuntimeError(f"{name}/{label} exited {p.returncode}: {p.stderr[-4000:]}")
        meta = json.loads((dest / "metadata.json").read_text())
        print(f"  {name}/{label}: {meta['sec']:.4f}s, {meta['peak_vram_mib']:.1f}MiB, raw_nonfinite={meta['raw_nonfinite']}", flush=True)
        return meta, np.load(dest / "waveform.npy")

    output_file = REPO / "results" / ("v1_vs_v2_fullsong_abba.json" if not seconds else "v2_fullsong_screen.json")
    results = {"order": ["v1_A1","v2_B1","v2_B2","v1_A2"], "process_isolated": True, "seconds_override": seconds, "models": {}}
    if not seconds and set(models_filter) != set(specs):
        output_file = output_file.with_name(output_file.stem + "_" + "_".join(sorted(models_filter)) + ".json")
    blind = {"pairs": {}, "created": "2026-11-29"}
    rng = random.Random(20261129)
    for name in models_filter:
        a1,ya1 = leg(v1_root,name,"v1_A1")
        b1,yb1 = leg(REPO,name,"v2_B1")
        b2,yb2 = leg(REPO,name,"v2_B2")
        a2,ya2 = leg(v1_root,name,"v1_A2")
        assert a1["source_bundle_sha256"] == a2["source_bundle_sha256"], "v1 source changed during ABBA"
        assert b1["source_bundle_sha256"] == b2["source_bundle_sha256"], "v2 source changed during ABBA"
        assert a1["library_sha256"] == a2["library_sha256"] and b1["library_sha256"] == b2["library_sha256"]
        assert all(x["execution_flags"] == a1["execution_flags"] for x in (b1,b2,a2))
        assert len({x["checkpoint_sha256"] for x in (a1,b1,b2,a2)}) == 1
        assert len({x["config_sha256"] for x in (a1,b1,b2,a2)}) == 1
        # Independent unpatched checkpoint reference measures accumulated numerical error.
        ref,yr = leg(v1_root,name,"reference","reference")
        mean_a = statistics.mean([a1["sec"],a2["sec"]])
        mean_b = statistics.mean([b1["sec"],b2["sec"]])
        snr = min(snr_db(ya1,yb1),snr_db(ya2,yb2))
        snr_ref = min(snr_db(yr,yb1),snr_db(yr,yb2))
        mel = min(logmel_cosine(yr,yb1),logmel_cosine(yr,yb2))
        repeat_diff = float(np.max(np.abs(yb1-yb2)))
        row = {
            "v1_sec": [a1["sec"],a2["sec"]], "v2_sec": [b1["sec"],b2["sec"]],
            "v1_mean_sec":mean_a, "v2_mean_sec":mean_b, "speedup_v2_over_v1":mean_a/mean_b,
            "runtime_reduction_pct":100*(1-mean_b/mean_a),
            "v1_peak_vram_mib":max(a1["peak_vram_mib"],a2["peak_vram_mib"]),
            "v2_peak_vram_mib":max(b1["peak_vram_mib"],b2["peak_vram_mib"]),
            "snr_db_vs_v1":snr, "full_song_snr_db_vs_reference":snr_ref,
            "v1_snr_db_vs_reference":snr_db(yr,ya1), "logMel_cos":mel,
            "raw_nonfinite":[a1["raw_nonfinite"],b1["raw_nonfinite"],b2["raw_nonfinite"],a2["raw_nonfinite"]],
            "repeat_max_abs_diff":repeat_diff,
            "repeat_sha256_identical":b1["waveform_sha256"]==b2["waveform_sha256"],
            "quality_pass":snr_ref>=65 and mel>=0.9998 and repeat_diff<=1e-6,
            "speed_goal_pass":mean_b<=0.98*mean_a,
            "legs":[a1,b1,b2,a2], "reference":ref,
        }
        results["models"][name] = row
        output_file.write_text(json.dumps(results,indent=2))
        print(f"  {name}: {mean_a:.3f}s -> {mean_b:.3f}s ({mean_a/mean_b:.3f}x), SNR={snr_ref:.3f}dB vs reference; vs v1={snr:.3f}dB",flush=True)
        if not seconds:
            sl = slice(60*44100,min(yb1.shape[-1],120*44100))
            first,second=match_active_rms(ya1[:,sl]),match_active_rms(yb1[:,sl])
            flip=rng.choice([False,True])
            if flip: first,second=second,first
            sf.write(str(listen_dir/f"v2_ab_{name}_X.wav"),first.T,44100,subtype="FLOAT")
            sf.write(str(listen_dir/f"v2_ab_{name}_Y.wav"),second.T,44100,subtype="FLOAT")
            blind["pairs"][name]={"X":"v2" if flip else "v1","Y":"v1" if flip else "v2"}
        assert row["quality_pass"], f"{name} quality gate failed: {row}"
    if not seconds:
        key_file=listen_dir/".v2.key.json"
        key_file.write_text(json.dumps(blind,indent=2))
        key_file.chmod(0o600)
        assert all(results["models"][name]["speed_goal_pass"] for name in models_filter), "Formal full-song speedup is below 2%"
    return results


def main():
    valid_models = ("deeffect", "karaoke_fb", "solovoice_pope")
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=valid_models, default=list(valid_models))
    parser.add_argument("--compare-root", help="Optional v1 worktree path to run process-isolated v1->v2->v2->v1 full-song ABBA")
    parser.add_argument("--seconds", type=float, default=0, help="Diagnostic excerpt only; 0 is the formal full-song run")
    args = parser.parse_args()

    if args.compare_root:
        res = run_worktree_v1_vs_v2(Path(args.compare_root).resolve(), args.models, args.seconds)
        print("Saved complete comparison evidence under results/", flush=True)
        return

    device = torch.device("cuda:0")
    full_wav_path = REPO / "data" / os.environ.get("SEPLAB_FULLSONG_WAV_NAME", "test_song_226s_44k.wav")
    excerpt_path = REPO / "data" / "in_ex" / "mix_120_150.wav"
    mix_full, sr = librosa.load(str(full_wav_path), sr=44100, mono=False)
    mix_30s, _ = librosa.load(str(excerpt_path), sr=44100, mono=False)
    dur_sec = mix_full.shape[-1] / sr
    print(f"Loaded full track ({dur_sec:.2f}s, sr={sr}) | Initial GPU: {gpu_telemetry_snapshot()}")

    os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE")
    sys.path.insert(0, os.environ.get("TRITON_FA_ROOT", str(Path.home() / "DevSpace" / "rdna2-fa-lab01" / "src" / "flash-attention")))
    from flash_attn import flash_attn_func
    orig_pope_fa = bsr_mod.flash_attn_with_pope

    def triton_fa_method(self, q, k, v):
        drop = self.dropout if self.training else 0.0
        if q.is_cuda and q.dtype == torch.float16 and q.shape[-1] <= 128 and drop == 0.0:
            q_in = q * (self.scale / (q.shape[-1] ** -0.5)) if self.scale is not None else q
            return flash_attn_func(q_in.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        sc = self.scale if self.scale is not None else (q.shape[-1] ** -0.5)
        return chunked_sdpa(q, k, v, scale=sc)

    def pope_amp_nonfused_ref(q, k, v, pos_emb=None, softmax_scale=None, **kw):
        sc = softmax_scale if softmax_scale is not None else (q.shape[-1] ** -0.5)
        qp, kp = apply_pope_to_qk(pos_emb, q, k, to_magnitude=F.softplus)
        return chunked_sdpa(qp, kp, v.to(qp.dtype), scale=sc, bh_chunk=48).to(v.dtype)

    eval30 = json.loads((REPO / "results" / "step1_30s_full_evaluation.json").read_text())
    best_d64_mode = int(eval30["best_d64_long_mode"])

    listen_dir = REPO / "results" / "listen_hip"
    listen_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261128)

    out_json = REPO / "results" / "fullsong_abba_summary.json"
    summary = {
        "track_duration_sec": round(dur_sec, 3),
        "sample_rate": sr,
        "tier": sops.get_tier_info(),
        "initial_gpu_telemetry": gpu_telemetry_snapshot(),
        "models": {},
    }
    if out_json.is_file() and set(args.models) != {"deeffect", "karaoke_fb", "solovoice_pope"}:
        prev = json.loads(out_json.read_text())
        summary["models"] = prev.get("models", {})

    blind_key = {"created": "2026-11-28", "pairs": {}, "model_comparison": {}}

    specs = [
        ("deeffect", "models/deeffect/gilliaan_bsroformer_deeffect_v1beta.yaml", "models/deeffect/gilliaan_bsroformer_deeffect_v1beta.ckpt", False),
        ("karaoke_fb", "models/karaoke_fb/config_karaoke_frazer_becruily.yaml", "models/karaoke_fb/bs_roformer_karaoke_frazer_becruily.ckpt", False),
        ("solovoice_pope", "models/solovoice/BS-PF-SV_V2.yaml", "models/solovoice/BS-PF-SV_V2.ckpt", True),
    ]

    hip_vocals_full = {}

    for name, cfg_rel, ckpt_rel, is_pope in specs:
        if name not in args.models:
            continue
        print(f"\n==================== FULL-SONG ISOLATED SYMMETRIC ABBA: {name} ====================")
        e30 = eval30["models"][name]
        orig_bs = int(e30["orig_batch_size"])
        use_bs4 = (min(e30["hip_flagship_bs4_30s_sec"]) < min(e30["hip_matched_bs_30s_sec"])) and (e30["hip_flagship_bs4_snr_db"] >= 68.0)
        prod_bs = 4 if use_bs4 else orig_bs

        # Optional reference: raw YAML with use_torch_checkpoint=True if present in YAML (e.g. deeffect)
        raw_yaml_ckpt_on_sec = None
        m_probe, cfg_probe = load_fresh_model(REPO / cfg_rel, REPO / ckpt_rel, device)
        yaml_had_ckpt = bool(getattr(m_probe, "use_torch_checkpoint", False))
        if yaml_had_ckpt and not is_pope:
            msst_attend.Attend.flash_attn = triton_fa_method
            _ = demix(cfg_probe, m_probe, mix_30s, device, model_type="bs_roformer", pbar=False)
            _, raw_yaml_ckpt_on_sec, _, raw_nf_probe = timed_run_isolated(m_probe, cfg_probe, mix_full, device)
            assert raw_nf_probe == 0
            print(f"  [Raw YAML Ref (use_torch_checkpoint=True)] {name}: {raw_yaml_ckpt_on_sec:.3f}s")
        del m_probe
        torch.cuda.empty_cache()

        # Prepare CPU-staged Base and HIP models with MATCHED use_torch_checkpoint=False
        m_base, cfg_base = load_fresh_model(REPO / cfg_rel, REPO / ckpt_rel, torch.device("cpu"))
        if hasattr(m_base, "use_torch_checkpoint"):
            m_base.use_torch_checkpoint = False

        m_hip, cfg_hip = load_fresh_model(REPO / cfg_rel, REPO / ckpt_rel, torch.device("cpu"))
        cfg_hip.inference.batch_size = prod_bs

        def run_base_leg(label: str):
            if is_pope:
                bsr_mod.flash_attn_with_pope = pope_amp_nonfused_ref
            else:
                msst_attend.Attend.flash_attn = triton_fa_method
            m_base.to(device)
            _ = demix(cfg_base, m_base, mix_30s, device, model_type="bs_roformer", pbar=False)
            wav, dt, vram, raw_nf = timed_run_isolated(m_base, cfg_base, mix_full, device)
            m_base.cpu()
            torch.cuda.empty_cache()
            print(f"  [{label}] Base (matched ckpt=False, bs={orig_bs}): {dt:.3f}s ({vram:.1f} MiB, raw_nonfinite={raw_nf})")
            return wav, dt, vram, raw_nf

        def run_hip_leg(label: str, warm: bool):
            m_hip.to(device)
            sops.install_seplab_hip(m_hip, d64_long_mode=best_d64_mode, batch_bands=True, disable_checkpoint=True)
            if warm:
                _ = demix(cfg_hip, m_hip, mix_30s, device, model_type="bs_roformer", pbar=False)
            key_attn = "hip_pope_flash_multi" if is_pope else "hip_d64_flash_multi"
            before_cnt = sops.STATS[key_attn]
            wav, dt, vram, raw_nf = timed_run_isolated(m_hip, cfg_hip, mix_full, device)
            delta_cnt = sops.STATS[key_attn] - before_cnt
            assert delta_cnt > 0, f"Silent fallback detected on {name}: {key_attn} delta={delta_cnt}"
            print(f"  [{label}] HIP v1 (ckpt=False, bs={prod_bs}): {dt:.3f}s ({vram:.1f} MiB, raw_nonfinite={raw_nf}, {key_attn}={delta_cnt})")
            return wav, dt, vram, raw_nf

        pre_gpu = gpu_telemetry_snapshot()
        # Symmetric ABBA with single-model GPU residency: Base_1 -> HIP_1 -> HIP_2 -> Base_2
        wav_b1, t_b1, v_b1, nf_b1 = run_base_leg("A1")
        wav_h1, t_h1, v_h1, nf_h1 = run_hip_leg("B1", warm=True)
        wav_h2, t_h2, v_h2, nf_h2 = run_hip_leg("B2", warm=False)
        sops.invalidate_seplab_caches(m_hip)
        m_hip.cpu()
        torch.cuda.empty_cache()
        wav_b2, t_b2, v_b2, nf_b2 = run_base_leg("A2")
        post_gpu = gpu_telemetry_snapshot()

        # Dedicated warmed Upstream Triton PoPE full-song reference if applicable
        upstream_triton_full_sec = None
        upstream_triton_vram = None
        if is_pope:
            bsr_mod.flash_attn_with_pope = orig_pope_fa
            m_base.to(device)
            _ = demix(cfg_base, m_base, mix_30s, device, model_type="bs_roformer", pbar=False)
            _, upstream_triton_full_sec, upstream_triton_vram, nf_tp = timed_run_isolated(m_base, cfg_base, mix_full, device)
            assert nf_tp == 0
            m_base.cpu()
            torch.cuda.empty_cache()
            print(f"  [Ref] Warmed Upstream Triton PoPE full-song: {upstream_triton_full_sec:.3f}s ({upstream_triton_vram:.1f} MiB)")

        total_raw_nonfinite = nf_b1 + nf_h1 + nf_h2 + nf_b2
        assert total_raw_nonfinite == 0, f"Pre-nan_to_num non-finite detected in {name}: {(nf_b1, nf_h1, nf_h2, nf_b2)}"
        assert np.isfinite(wav_h1).all() and np.isfinite(wav_h2).all() and np.isfinite(wav_b1).all() and np.isfinite(wav_b2).all()

        repro_max_abs = float(np.max(np.abs(wav_h1 - wav_h2)))
        repro_sha_eq = hashlib.sha256(wav_h1.tobytes()).hexdigest() == hashlib.sha256(wav_h2.tobytes()).hexdigest()
        snr_1 = snr_db(wav_b1, wav_h1)
        snr_2 = snr_db(wav_b2, wav_h2)
        full_snr = min(snr_1, snr_2)
        mel_1 = logmel_cosine(wav_b1, wav_h1, sr=sr)
        mel_2 = logmel_cosine(wav_b2, wav_h2, sr=sr)
        full_mel_cos = min(mel_1, mel_2)

        base_mean = statistics.mean([t_b1, t_b2])
        hip_mean = statistics.mean([t_h1, t_h2])
        speedup = base_mean / hip_mean

        print(
            f"  ==> {name}: Matched Base={base_mean:.3f}s -> HIP v1={hip_mean:.3f}s ({speedup:.3f}x) | "
            f"SNR={full_snr:.3f} dB | logMel_cos={full_mel_cos:.8f} | deterministic_0bit={repro_sha_eq} | raw_nonfinite=0"
        )
        assert full_snr >= 65.0, f"SNR below 65 dB on {name}: {full_snr}"
        assert full_mel_cos >= 0.9998, f"logMel_cos below 0.9998 on {name}: {full_mel_cos}"
        assert repro_sha_eq and repro_max_abs == 0.0, f"Non-deterministic output on {name}: {repro_max_abs}"

        summary["models"][name] = {
            "base_label": "amp_nonfused_pope_chunked_sdpa" if is_pope else "triton_flash_rdna2_matched_no_ckpt",
            "matched_use_torch_checkpoint": False,
            "yaml_had_use_torch_checkpoint": yaml_had_ckpt,
            "raw_yaml_ckpt_on_base_sec": round(raw_yaml_ckpt_on_sec, 4) if raw_yaml_ckpt_on_sec is not None else None,
            "speedup_vs_raw_yaml_base": round(raw_yaml_ckpt_on_sec / hip_mean, 4) if raw_yaml_ckpt_on_sec is not None else None,
            "base_batch_size": orig_bs,
            "hip_batch_size": prod_bs,
            "abba_base_sec": [round(t_b1, 4), round(t_b2, 4)],
            "abba_hip_sec": [round(t_h1, 4), round(t_h2, 4)],
            "base_mean_sec": round(base_mean, 4),
            "hip_mean_sec": round(hip_mean, 4),
            "hip_matched_bs_sec": round(hip_mean, 4),
            "upstream_triton_pope_full_sec": round(upstream_triton_full_sec, 4) if upstream_triton_full_sec is not None else None,
            "upstream_triton_pope_peak_vram_mib": round(upstream_triton_vram, 1) if upstream_triton_vram is not None else None,
            "speedup_vs_upstream_triton_pope": round(upstream_triton_full_sec / hip_mean, 4) if upstream_triton_full_sec is not None else None,
            "speedup_vs_base": round(speedup, 4),
            "speedup_vs_historical_readme": round((51.7 if name == "deeffect" else 87.8) / hip_mean, 4) if not is_pope else None,
            "realtime_factor": round(dur_sec / hip_mean, 2),
            "full_song_snr_db_pair1": round(snr_1, 3),
            "full_song_snr_db_pair2": round(snr_2, 3),
            "full_song_snr_db": round(full_snr, 3),
            "full_song_logmel_cos": round(full_mel_cos, 8),
            "raw_pre_nan_to_num_nonfinite_counts": [nf_b1, nf_h1, nf_h2, nf_b2],
            "repeat_bitwise_identical": repro_sha_eq,
            "repeat_max_abs_diff": repro_max_abs,
            "isolated_base_peak_vram_mib": round(max(v_b1, v_b2), 1),
            "isolated_hip_peak_vram_mib": round(max(v_h1, v_h2), 1),
            "gpu_telemetry_before": pre_gpu,
            "gpu_telemetry_after": post_gpu,
        }

        s0, s1 = 60 * sr, min(mix_full.shape[-1], 120 * sr)
        norm_base = match_active_rms(wav_b1[:, s0:s1])
        norm_hip = match_active_rms(wav_h1[:, s0:s1])
        flip = rng.choice([False, True])
        wx, wy = (norm_hip, norm_base) if flip else (norm_base, norm_hip)
        sf.write(str(listen_dir / f"ab_{name}_X.wav"), wx.T, sr, subtype="FLOAT")
        sf.write(str(listen_dir / f"ab_{name}_Y.wav"), wy.T, sr, subtype="FLOAT")
        blind_key["pairs"][name] = {"X": "hip_v1" if flip else "baseline", "Y": "baseline" if flip else "hip_v1"}

        hip_vocals_full[name] = match_active_rms(wav_h1)
        del m_base, m_hip
        torch.cuda.empty_cache()

    if set(hip_vocals_full.keys()) == {"deeffect", "karaoke_fb", "solovoice_pope"}:
        order = ["deeffect", "karaoke_fb", "solovoice_pope"]
        rng.shuffle(order)
        for idx, mname in enumerate(order, 1):
            tag = f"vocal_candidate_{idx}"
            sf.write(str(listen_dir / f"{tag}.wav"), hip_vocals_full[mname].T, sr, subtype="FLOAT")
            blind_key["model_comparison"][tag] = mname
        key_path = listen_dir / ".key.json"
        key_path.write_text(json.dumps(blind_key, indent=2))
        os.chmod(key_path, 0o600)

    summary["final_gpu_telemetry"] = gpu_telemetry_snapshot()
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nALL FULL-SONG ABBA GATES PASSED! Saved -> {out_json} and blind bundle -> {listen_dir}")


if __name__ == "__main__":
    main()
