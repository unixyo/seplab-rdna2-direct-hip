#!/usr/bin/env python3
"""Music Craft Vault (m-c-v) Accelerated DSP + RDNA2 Direct HIP Vocal/Stem Bridge.

Canonical single-source implementation consumed by `mcv/analyze_track.py` and `mcv/run_v2_deep_mir.py`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import glob
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Optional, Tuple

import librosa
import numpy as np
import scipy.signal as signal
import soundfile as sf

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJ_PROF = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN_PROF = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

PRODUCTION_SEPLAB_ROOT = Path.home() / "DevSpace" / "sep-lab"


def resolve_seplab_hip_root(colocated_root: Optional[Path] = None, require_venv: bool = True) -> Optional[Path]:
    """Resolve the active sep-lab Direct HIP root with fail-closed validation on explicit SEPLAB_HIP_ROOT."""
    def _valid(cand: Path) -> bool:
        if not (cand / "hip" / "librdna2_seplab.so").is_file():
            return False
        if require_venv and not (cand / ".venv" / "bin" / "python").is_file():
            return False
        return True

    env_raw = os.environ.get("SEPLAB_HIP_ROOT", "").strip()
    if env_raw:
        explicit = Path(env_raw).expanduser().resolve()
        if not _valid(explicit):
            raise RuntimeError(
                f"Explicit SEPLAB_HIP_ROOT={explicit} is missing hip/librdna2_seplab.so"
                + (" or .venv/bin/python" if require_venv else "")
            )
        return explicit

    cands = []
    if colocated_root is not None:
        cands.append(Path(colocated_root).resolve())
    cands.append(Path(__file__).resolve().parent.parent)
    cands.append(PRODUCTION_SEPLAB_ROOT)
    seen = set()
    for c in cands:
        if c not in seen:
            seen.add(c)
            if _valid(c):
                return c
    return None


DEFAULT_SEPLAB_ROOT = Path(os.environ.get("SEPLAB_HIP_ROOT", "").strip() or str(Path(__file__).resolve().parent.parent))


def check_rdna2_idle_sysfs(max_vram_pct: float = 15.0, max_gpu_busy: int = 20) -> Tuple[bool, dict]:
    errors = []
    for card_dir in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        device = Path(card_dir)
        # DRM connectors (card1-DP-1, etc.) also match the glob but are not cards.
        if not device.parent.name.removeprefix("card").isdigit():
            continue
        try:
            if (device / "vendor").read_text().strip().lower() != "0x1002":
                continue
            total = int((device / "mem_info_vram_total").read_text())
            if total < 4 * (1024 ** 3):
                continue
            used = int((device / "mem_info_vram_used").read_text())
        except (OSError, ValueError) as exc:
            errors.append({"card": device.parent.name, "error": repr(exc)})
            continue

        used_pct = used / total * 100.0
        info = {"card": device.parent.name, "used_mib": round(used / (1024 ** 2), 2),
                "used_pct": round(used_pct, 2)}
        try:
            runtime_before = (device / "power" / "runtime_status").read_text().strip()
        except OSError:
            runtime_before = "unknown"
        info["runtime_status"] = runtime_before
        try:
            busy = int((device / "gpu_busy_percent").read_text())
            info["gpu_busy_source"] = "gpu_busy_percent"
        except (OSError, ValueError) as exc:
            # amdgpu can reject the utilization read with EBUSY while in D3hot.
            # Confirm suspension on both sides of that read; never treat an
            # unreadable active device as idle.
            try:
                runtime_after = (device / "power" / "runtime_status").read_text().strip()
                runtime_usage = int((device / "power" / "runtime_usage").read_text())
            except (OSError, ValueError):
                runtime_after, runtime_usage = "unknown", None
            info.update({"runtime_status_after": runtime_after, "runtime_usage": runtime_usage,
                         "gpu_busy_read_error": repr(exc)})
            if runtime_before == runtime_after == "suspended" and runtime_usage == 0:
                busy = 0
                info["gpu_busy_source"] = "confirmed_runtime_suspended"
            else:
                info["reason"] = "gpu_busy_telemetry_unreadable"
                return False, info
        info["gpu_busy_pct"] = busy
        return used_pct <= max_vram_pct and busy <= max_gpu_busy, info
    return False, {"reason": "gpu_telemetry_unreadable" if errors else "no_discrete_amd_gpu_sysfs",
                   "errors": errors}


def fft_autocorr_norm(seg: np.ndarray) -> np.ndarray:
    x = seg.astype(np.float64) - float(np.mean(seg))
    n = len(x)
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:n]
    ac /= ac[0] + 1e-12
    return ac


def exact_bpm_peaks_fast(oenv: np.ndarray, fps: float, t0: float, t1: float, top_n: int = 5, precomputed_ac: Optional[np.ndarray] = None):
    s, e = int(t0 * fps), int(t1 * fps)
    if e - s < int(2.0 * fps):
        return []
    ac = precomputed_ac if precomputed_ac is not None else fft_autocorr_norm(oenv[s:e])
    lag_min = int(60 * fps / 245)
    lag_max = min(len(ac) - 2, int(60 * fps / 65))
    if lag_max <= lag_min + 5:
        return []
    sub = ac[lag_min:lag_max]
    pks, _ = signal.find_peaks(sub, distance=5, prominence=0.03)
    top = sorted(pks, key=lambda p: sub[p], reverse=True)[:top_n]
    res = []
    for p in top:
        lag = p + lag_min
        if 0 < p < len(sub) - 1:
            y0, y1, y2 = sub[p - 1], sub[p], sub[p + 1]
            delta = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
            lag_exact = lag + delta
        else:
            lag_exact = float(lag)
        res.append({"bpm": round(float(60.0 * fps / lag_exact), 2), "strength": round(float(sub[p]), 4)})
    return res


def estimate_key(chroma_slice: np.ndarray):
    mean_c = np.mean(chroma_slice, axis=1)
    scores = []
    for i in range(12):
        scores.append((float(np.corrcoef(mean_c, np.roll(MAJ_PROF, i))[0, 1]), f"{NOTE_NAMES[i]} Major"))
        scores.append((float(np.corrcoef(mean_c, np.roll(MIN_PROF, i))[0, 1]), f"{NOTE_NAMES[i]} Minor"))
    scores.sort(reverse=True)
    return scores[:4], mean_c


def vectorized_timeline_05s(L: np.ndarray, R: np.ndarray, Mid: np.ndarray, Side: np.ndarray, sr: int):
    w = int(0.5 * sr)
    nb = len(Mid) // w
    t05 = np.arange(nb) * 0.5 + 0.25
    n_tot = nb * w
    m_b = Mid[:n_tot].reshape(nb, w).astype(np.float32)
    l_b = L[:n_tot].reshape(nb, w).astype(np.float32)
    r_b = R[:n_tot].reshape(nb, w).astype(np.float32)
    s_b = Side[:n_tot].reshape(nb, w).astype(np.float32)

    rm = np.sqrt(np.mean(m_b ** 2, axis=1) + 1e-12)
    pk = np.max(np.abs(m_b), axis=1) + 1e-12
    rms_db = 20.0 * np.log10(rm)
    crest_db = 20.0 * np.log10(pk) - rms_db
    corr_lr = np.sum(l_b * r_b, axis=1) / (np.sqrt(np.sum(l_b ** 2, axis=1) * np.sum(r_b ** 2, axis=1)) + 1e-12)
    me = np.mean(m_b ** 2, axis=1) + 1e-12
    se = np.mean(s_b ** 2, axis=1) + 1e-12
    side_pct = se / (me + se) * 100.0
    return t05, rms_db, crest_db, corr_lr, side_pct


def vectorized_spectral_novelty(S_mel_db: np.ndarray, sr: int) -> list:
    win_f = int(2.5 * sr / 512)
    T = S_mel_db.shape[1]
    nov = np.zeros(T, dtype=np.float64)
    if T > 2 * win_f:
        cs = np.pad(np.cumsum(S_mel_db.astype(np.float64), axis=1), ((0, 0), (1, 0)))
        idx = np.arange(win_f, T - win_f)
        right_mean = (cs[:, idx + win_f] - cs[:, idx]) / win_f
        left_mean = (cs[:, idx] - cs[:, idx - win_f]) / win_f
        nov[idx] = np.linalg.norm(right_mean - left_mean, axis=0)
    nov_pks, _ = signal.find_peaks(nov, distance=int(7.0 * sr / 512), prominence=float(np.percentile(nov, 70)) * 0.35)
    return [round(float(librosa.frames_to_time(p, sr=sr, hop_length=512)), 2) for p in nov_pks]


def shared_spectral_features(mid: np.ndarray, sr: int) -> tuple:
    """Reuse the exact hop-512 STFT for tuning, novelty and chart features.

    The two Mel projections retain their original filter banks and reduction
    order. Instrumental chroma is deliberately separate: its signal differs.
    """
    magnitude = np.abs(librosa.stft(mid, n_fft=2048, hop_length=512))
    tuning = float(librosa.estimate_tuning(S=magnitude, sr=sr, n_fft=2048))
    power = magnitude ** 2
    del magnitude
    novelty_mel_db = librosa.power_to_db(
        librosa.feature.melspectrogram(S=power, sr=sr, n_fft=2048, n_mels=40)
    )
    chart_mel_db = librosa.power_to_db(
        librosa.feature.melspectrogram(
            S=power, sr=sr, n_fft=2048, n_mels=128, fmin=25, fmax=20000
        ),
        ref=np.max,
    )
    return tuning, novelty_mel_db, chart_mel_db


def encode_mp3_batch_parallel(tasks: list, max_workers: int = 8) -> None:
    def _worker(item):
        cmd, tmp_path = item
        try:
            subprocess.run(cmd, check=True)
        finally:
            if tmp_path is not None and Path(tmp_path).exists():
                Path(tmp_path).unlink()

    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, os.cpu_count() or 4))) as pool:
        list(pool.map(_worker, tasks))


def _checked_import_paths(root: Path, names) -> dict:
    """Reject an already-imported source from another sep-lab checkout."""
    root = Path(root).resolve()
    paths = {}
    for name in sorted(set(names)):
        module = sys.modules[name]
        source = getattr(module, "__file__", None)
        if source is None:
            raise RuntimeError(f"Cannot establish sep-lab import provenance: {name}")
        path = Path(source).resolve()
        if not path.is_relative_to(root):
            raise RuntimeError(f"sep-lab import escaped requested root {root}: {name} -> {path}")
        paths[name] = path
    return paths


def isolate_vocals_seplab_hip(
    L: np.ndarray,
    R: np.ndarray,
    sr: int,
    seplab_root: Path = DEFAULT_SEPLAB_ROOT,
    model_subdir: str = "solovoice",
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Run sep-lab Wave32 Direct HIP (`BS-PF-SV_V2` or `deeffect`) and return (lead_vocal_st, residual_inst_st, info)."""
    t0 = time.perf_counter()
    seplab_root = Path(seplab_root).resolve()
    flags_before = {k: v for k, v in sorted(os.environ.items())
                    if k.startswith(("SEPLAB_", "PYTORCH_TUNABLEOP_", "SEP_RDNA2_"))}
    for p in (str(seplab_root / "src" / "PoPE-pytorch"), str(seplab_root / "src" / "msst-main"), str(seplab_root / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch
    from utils.settings import get_model_from_config
    from utils.model_utils import demix, prefer_target_instrument, strip_compile_prefix
    import seplab_rdna2_ops as sops

    source_names = {__name__, sops.__name__, get_model_from_config.__module__, demix.__module__}
    _checked_import_paths(seplab_root, source_names)
    t_imports = time.perf_counter()
    m_dir = seplab_root / "models" / model_subdir
    cf_list = sorted(m_dir.glob("*.yaml"))
    ck_list = sorted(list(m_dir.glob("*.ckpt")) + list(m_dir.glob("*.pth")))
    if not cf_list or not ck_list:
        raise FileNotFoundError(f"Missing yaml/ckpt in {m_dir}")
    cf, ck = cf_list[0], ck_list[0]

    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    model = None
    try:
        model, config = get_model_from_config("bs_roformer", str(cf))
        source_names.add(model.__class__.__module__)
        _checked_import_paths(seplab_root, source_names)
        ckpt = torch.load(str(ck), map_location="cpu", weights_only=False)
        for k in ("state", "state_dict", "model_state_dict"):
            if isinstance(ckpt, dict) and k in ckpt:
                ckpt = ckpt[k]
        model.load_state_dict(strip_compile_prefix(ckpt))
        model.eval().to(device)
        t_load = time.perf_counter()
        patch_info = sops.install_seplab_hip(model, d64_long_mode=0, batch_bands=True, disable_checkpoint=True)
        t_patch = time.perf_counter()
        source_names.update(name for name in sys.modules
                            if name.startswith(("seplab_", "models.bs_roformer", "PoPE_pytorch")))
        imported_paths = _checked_import_paths(seplab_root, source_names)
        library_paths = {"pure_hip": (Path(sops.HIP_DIR) / "librdna2_seplab.so").resolve()}
        ext_file = getattr(getattr(sops, "_EXT", None), "__file__", None)
        if ext_file is not None:
            library_paths["cpp_binding"] = Path(ext_file).resolve()
        if not all(path.is_relative_to(seplab_root) for path in library_paths.values()):
            raise RuntimeError(f"sep-lab HIP library escaped requested root: {library_paths}")
        dispatch_before = dict(sops.STATS)

        mix_st = np.stack([L, R], axis=0).astype(np.float32)
        inst_name = prefer_target_instrument(config)[0]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        raw_nonfinite = torch.zeros((), device=device, dtype=torch.int64)
        raw_forward_calls = 0
        caller_inference_mode = torch.is_inference_mode_enabled()

        def count_raw_output(_module, _inputs, output):
            nonlocal raw_forward_calls
            raw_forward_calls += 1

            def count(value):
                if isinstance(value, torch.Tensor):
                    raw_nonfinite.add_((~torch.isfinite(value)).sum())
                elif isinstance(value, dict):
                    for item in value.values():
                        count(item)
                elif isinstance(value, (tuple, list)):
                    for item in value:
                        count(item)
            count(output)

        raw_handle = model.register_forward_hook(count_raw_output)
        t_demix_begin = time.perf_counter()
        try:
            # This helper is inference-only; caches are destroyed before returning.
            with torch.inference_mode():
                effective_inference_mode = torch.is_inference_mode_enabled()
                voc_st = demix(config, model, mix_st, device, model_type="bs_roformer", pbar=False)[inst_name].astype(np.float32)
        finally:
            raw_handle.remove()
        torch.cuda.synchronize()
        t_demix_end = time.perf_counter()
        raw_nonfinite_count = int(raw_nonfinite.item())
        if raw_forward_calls == 0 or raw_nonfinite_count != 0:
            raise RuntimeError(
                f"HIP vocal raw-output gate failed: calls={raw_forward_calls}, nonfinite={raw_nonfinite_count}"
            )
        vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        dispatch_counts = {k: v - dispatch_before.get(k, 0) for k, v in sops.STATS.items()}
        t_checks = time.perf_counter()
    finally:
        if model is not None:
            sops.invalidate_seplab_caches(model)
            del model
        torch.cuda.empty_cache()
    t_cleanup = time.perf_counter()

    n = min(mix_st.shape[-1], voc_st.shape[-1])
    voc_st = voc_st[:, :n]
    residual_inst_st = mix_st[:, :n] - voc_st
    t_total_end = time.perf_counter()
    elapsed = round(t_total_end - t0, 3)
    # Hash source and binary evidence after the historical helper timer stops.
    # The enclosing pipeline wall timer still includes this reporting cost.
    import hashlib
    def evidence(paths):
        return {name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for name, path in paths.items()}
    default_ffn_mode = "original" if int(config.model.dim) == 384 else "fused"
    switch_defaults = {
        "SEPLAB_FORCE_CTYPES": "0", "SEP_RDNA2_TIER": "auto",
        "SEPLAB_QKVG": "0", "SEPLAB_QKVG_ALIGN": "64",
        "SEPLAB_FFN_MODE": default_ffn_mode, "SEPLAB_GELU_ROUND_BIAS": "0",
        "SEPLAB_FFN_ADDMM": "0", "SEPLAB_ATTN_ADDMM": "1",
        "SEPLAB_AXIAL_PACK": "1", "SEPLAB_AXIAL_NORM": "1",
        "SEPLAB_ME_STEM_CHUNK": "1", "SEPLAB_MEL_CSR": "1", "SEPLAB_TUNABLE": "1",
    }
    phases = (
        ("imports_and_path_setup", t_imports - t0),
        ("model_config_load_and_to_device", t_load - t_imports),
        ("install_patch", t_patch - t_load),
        ("input_prepare_and_existing_sync", t_demix_begin - t_patch),
        ("demix_cold", t_demix_end - t_demix_begin),
        ("raw_check_and_peak", t_checks - t_demix_end),
        ("cleanup_and_empty_cache", t_cleanup - t_checks),
        ("residual_subtraction", t_total_end - t_cleanup),
    )
    voc_energy = float(np.mean(voc_st ** 2))
    inst_energy = float(np.mean(residual_inst_st ** 2)) + 1e-12
    info = {
        "backend": f"seplab_hip_{model_subdir}",
        "model_checkpoint": ck.name,
        "inference_elapsed_sec": elapsed,
        "phase_elapsed_sec": {name: round(value, 6) for name, value in phases},
        "phase_timing_note": "Wall-clock phases; no added GPU sync. Model transfer may finish in input_prepare_and_existing_sync. demix_cold includes first-use caches.",
        "peak_vram_mib": vram_mib,
        "raw_nonfinite": raw_nonfinite_count,
        "raw_forward_calls": raw_forward_calls,
        "vocal_to_residual_inst_db": round(10.0 * np.log10((voc_energy + 1e-12) / inst_energy), 2),
        "residual_note": "mix_minus_lead_vocal_estimate",
        "tier": patch_info["tier_info"]["effective_tier"],
        "patch_info": patch_info,
        "dispatch_counts": dispatch_counts,
        "provenance": {
            "requested_root": str(seplab_root), "pid": os.getpid(),
            "python_executable": sys.executable, "python_prefix": sys.prefix,
            "imported_sources": evidence(imported_paths), "loaded_libraries": evidence(library_paths),
            "config": evidence({"config": cf.resolve()})["config"],
            "checkpoint_path": str(ck.resolve()),
            "sys_path_head": sys.path[:6],
            "execution_flags_before_install": flags_before,
            "execution_flags_after_install": {k: v for k, v in sorted(os.environ.items())
                                             if k.startswith(("SEPLAB_", "PYTORCH_TUNABLEOP_", "SEP_RDNA2_"))},
            "configured_switches": {key: os.environ.get(key, value) for key, value in switch_defaults.items()},
        },
        "inference_config": {
            "model_dim": int(config.model.dim), "model_depth": int(config.model.depth),
            "use_pope": bool(getattr(config.model, "use_pope", False)),
            "batch_size": int(config.inference.batch_size),
            "chunk_size": int(getattr(config.inference, "chunk_size", config.audio.chunk_size)),
            "num_overlap": int(config.inference.num_overlap),
            "sample_rate": int(sr), "model_sample_rate": int(config.audio.sample_rate),
            "channels": int(mix_st.shape[0]), "samples": int(mix_st.shape[-1]),
            "use_amp": bool(getattr(config.training, "use_amp", True)),
            "warmup_calls": 0, "caller_inference_mode": bool(caller_inference_mode),
            "effective_inference_mode": bool(effective_inference_mode),
            "torch_num_threads": int(torch.get_num_threads()),
            "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        },
    }
    return voc_st, residual_inst_st, info


def run_stage1_roformer_hip(
    input_wav: Path,
    output_dir: Path,
    model_filename: str = "BS-Roformer-SW.ckpt",
    overlap: int = 2,
    seplab_root: Path = DEFAULT_SEPLAB_ROOT,
) -> dict:
    src_dir = str(seplab_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    import seplab_rdna2_ops as sops

    sops.STATS.clear()
    hook_ok = sops.install_audio_separator_hook(d64_long_mode=0, batch_bands=True)
    from audio_separator.separator import Separator

    output_dir.mkdir(parents=True, exist_ok=True)
    sep = Separator(
        output_dir=str(output_dir),
        output_format="WAV",
        use_autocast=True,
        mdxc_params={"overlap": overlap, "batch_size": 1},
    )
    sep.load_model(model_filename=model_filename)
    out_files = sep.separate(str(input_wav))
    hip_calls = sum(
        v for k, v in sops.STATS.items()
        if k.startswith(("hip_rmsnorm", "hip_axial_norm", "hip_d64_flash", "hip_pope_flash", "hip_ffn_bias_gelu", "hip_mel_csr"))
    )
    return {"hook_installed": bool(hook_ok), "hip_kernel_calls": int(hip_calls), "all_dispatch_counts": dict(sops.STATS), "outputs": out_files}
