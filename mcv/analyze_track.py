#!/usr/bin/env python3
"""
Music Craft Vault — Accelerated Track Forensic Analyzer CLI (RDNA2 Direct HIP + Vectorized DSP)

Drop-in replacement for `music-craft-vault/scripts/analyze_track.py` sharing canonical helpers
from `src/mcv_fast_pipeline.py` when colocated, with standalone fallback so `uv run` works anywhere.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import glob
import json
import os
import re
import subprocess
import sys
import time
import threading
from pathlib import Path

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
import soundfile as sf
import signal as _os_signal

REPO_CANDIDATE = Path(__file__).resolve().parent.parent
PRODUCTION_SEPLAB_ROOT = Path.home() / "DevSpace" / "sep-lab"


def find_seplab_hip_root(require_venv: bool = True):
    """Resolve the active sep-lab Direct HIP root (production-first, fail-closed on explicit SEPLAB_HIP_ROOT)."""
    def _valid(cand: Path) -> bool:
        if not (cand / "hip" / "librdna2_seplab.so").is_file():
            return False
        if require_venv and not (cand / ".venv" / "bin" / "python").is_file():
            return False
        return True

    env_root = os.environ.get("SEPLAB_HIP_ROOT", "").strip()
    if env_root:
        explicit = Path(env_root).expanduser().resolve()
        if not _valid(explicit):
            raise RuntimeError(
                f"Explicit SEPLAB_HIP_ROOT={explicit} is invalid (missing hip/librdna2_seplab.so"
                + (" or .venv/bin/python)" if require_venv else ")")
            )
        return explicit

    for cand in (REPO_CANDIDATE, PRODUCTION_SEPLAB_ROOT):
        if _valid(cand):
            return cand
    return None


# Ensure `_mcv_core` (`mcv_fast_pipeline.py`) is imported BOTH inside sep-lab and when deployed in music-craft-vault/scripts!
for _src_cand in [REPO_CANDIDATE / "src", PRODUCTION_SEPLAB_ROOT / "src"]:
    _env_sr = os.environ.get("SEPLAB_HIP_ROOT", "").strip()
    if _env_sr:
        _src_cand = Path(_env_sr).expanduser().resolve() / "src"
    if (_src_cand / "mcv_fast_pipeline.py").is_file() and str(_src_cand) not in sys.path:
        sys.path.insert(0, str(_src_cand))
        break

try:
    import mcv_fast_pipeline as _mcv_core
except Exception:
    _mcv_core = None

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJ_PROF = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN_PROF = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def check_rdna2_idle_sysfs(max_vram_pct: float = 15.0, max_gpu_busy: int = 20):
    if _mcv_core is not None:
        return _mcv_core.check_rdna2_idle_sysfs(max_vram_pct=max_vram_pct, max_gpu_busy=max_gpu_busy)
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


def run_cmd(cmd, capture=False):
    res = subprocess.run(cmd, check=True, text=True, capture_output=capture)
    return res.stdout + "\n" + res.stderr if capture else ""


def encode_mp3_parallel(tasks):
    if _mcv_core is not None:
        return _mcv_core.encode_mp3_batch_parallel(tasks)
    def _one(item):
        cmd, cleanup = item
        try:
            subprocess.run(cmd, check=True)
        finally:
            if cleanup is not None and Path(cleanup).exists():
                Path(cleanup).unlink()
    with ThreadPoolExecutor(max_workers=min(8, max(1, os.cpu_count() or 4))) as pool:
        list(pool.map(_one, tasks))


def parse_ebur128(wav_path: Path) -> dict:
    proc = subprocess.run(
        ["ffmpeg", "-i", str(wav_path), "-af", "ebur128=peak=true", "-f", "null", "-"],
        text=True, capture_output=True, check=True,
    )
    txt = proc.stderr
    def grab(pattern):
        m = re.search(pattern, txt)
        return float(m.group(1)) if m else None
    return {
        "integrated_lufs": grab(r"Integrated loudness:\s+I:\s+([-\d.]+)\s+LUFS"),
        "lra_lu": grab(r"Loudness range:\s+LRA:\s+([-\d.]+)\s+LU"),
        "lra_low_lufs": grab(r"LRA low:\s+([-\d.]+)\s+LUFS"),
        "lra_high_lufs": grab(r"LRA high:\s+([-\d.]+)\s+LUFS"),
        "true_peak_dbfs": grab(r"True peak:\s+Peak:\s+([-\d.]+)\s+dBFS"),
    }


def estimate_key(chroma_slice: np.ndarray):
    mean_c = np.mean(chroma_slice, axis=1)
    scores = []
    for i in range(12):
        scores.append((float(np.corrcoef(mean_c, np.roll(MAJ_PROF, i))[0, 1]), f"{NOTE_NAMES[i]} Major"))
        scores.append((float(np.corrcoef(mean_c, np.roll(MIN_PROF, i))[0, 1]), f"{NOTE_NAMES[i]} Minor"))
    scores.sort(reverse=True)
    return scores[:4], mean_c


def fft_autocorr_norm(seg: np.ndarray) -> np.ndarray:
    if _mcv_core is not None:
        return _mcv_core.fft_autocorr_norm(seg)
    x = seg.astype(np.float64) - float(np.mean(seg))
    n = len(x)
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:n]
    ac /= ac[0] + 1e-12
    return ac


def exact_bpm_peaks(oenv: np.ndarray, fps: float, t0: float, t1: float, top_n: int = 5, pre_ac=None):
    if _mcv_core is not None:
        return _mcv_core.exact_bpm_peaks_fast(oenv, fps, t0, t1, top_n=top_n, precomputed_ac=pre_ac)
    s, e = int(t0 * fps), int(t1 * fps)
    if e - s < int(2.0 * fps):
        return []
    ac = pre_ac if pre_ac is not None else fft_autocorr_norm(oenv[s:e])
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


def low_end_psd_peaks(y_sig: np.ndarray, sr: int, f_lo=35, f_hi=180, nperseg=32768):
    nperseg = min(nperseg, len(y_sig))
    f, Pxx = signal.welch(y_sig, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    mask = (f >= f_lo) & (f <= f_hi)
    fs, dbs = f[mask], 10 * np.log10(Pxx[mask] + 1e-18)
    pks, _ = signal.find_peaks(dbs, distance=3, prominence=1.2)
    top = sorted(pks, key=lambda idx: dbs[idx], reverse=True)[:8]
    out = []
    for idx in top:
        freq = float(fs[idx])
        midi = 69 + 12 * np.log2(freq / 440.0)
        ni = int(round(midi)) % 12
        octv = int(round(midi)) // 12 - 1
        cents = (midi - round(midi)) * 100.0
        out.append({
            "freq_hz": round(freq, 2),
            "note": f"{NOTE_NAMES[ni]}{octv}",
            "cents": round(float(cents), 1),
            "psd_db": round(float(dbs[idx]), 2),
        })
    return out, f, Pxx


def export_listening_slices(wav_path: Path, slices_dir: Path, slice_sec: int, overlap_sec: int, duration: float):
    slices_dir.mkdir(parents=True, exist_ok=True)
    step = max(5, slice_sec - overlap_sec)
    idx, t = 0, 0
    tasks = []
    while t < duration - 1:
        out_mp3 = slices_dir / f"slice_{idx:02d}_{int(t)}s.mp3"
        cmd = ["ffmpeg", "-y", "-ss", str(t), "-t", str(slice_sec), "-i", str(wav_path), "-b:a", "192k", str(out_mp3), "-loglevel", "error"]
        tasks.append((cmd, None))
        t += step
        idx += 1
    encode_mp3_parallel(tasks)
    return idx


def run_seplab_hip_vocal_extract(wav_path: Path, work_dir: Path, seplab_root: Path,
                                  force_subprocess=False, cancel_event=None):
    """Run BS-PF-SV_V2, with an isolated process for overlapped CLI execution."""
    voc_wav = work_dir / "vocal_hip.wav"
    inst_wav = work_dir / "inst_hip.wav"
    info_json = work_dir / "vocal_hip_info.json"
    t_wall0 = time.perf_counter()

    seplab_py = seplab_root / ".venv" / "bin" / "python"
    if not force_subprocess and Path(sys.prefix).resolve() == (seplab_root / ".venv").resolve() and _mcv_core is not None:
        y, sr = sf.read(str(wav_path))
        if y.ndim == 1:
            y = np.stack([y, y], axis=1)
        voc_st, inst_st, info = _mcv_core.isolate_vocals_seplab_hip(
            y[:, 0].astype(np.float32), y[:, 1].astype(np.float32), sr, seplab_root=seplab_root
        )
        sf.write(str(voc_wav), voc_st.T, sr, subtype="FLOAT")
        sf.write(str(inst_wav), inst_st.T, sr, subtype="FLOAT")
        info["total_stage_wall_sec"] = round(time.perf_counter() - t_wall0, 3)
        info_json.write_text(json.dumps(info, indent=2))
        return 0.5 * (voc_st[0] + voc_st[1]), 0.5 * (inst_st[0] + inst_st[1]), info

    helper_code = f"""
import json, sys, numpy as np, soundfile as sf
sys.path.insert(0, {str(seplab_root / 'src')!r})
import mcv_fast_pipeline as mcv
y, sr = sf.read({str(wav_path)!r})
if y.ndim == 1: y = np.stack([y, y], axis=1)
voc_st, inst_st, info = mcv.isolate_vocals_seplab_hip(y[:,0].astype(np.float32), y[:,1].astype(np.float32), sr, seplab_root=mcv.Path({str(seplab_root)!r}))
sf.write({str(voc_wav)!r}, voc_st.T, sr, subtype='FLOAT')
sf.write({str(inst_wav)!r}, inst_st.T, sr, subtype='FLOAT')
open({str(info_json)!r}, 'w').write(json.dumps(info))
"""
    child_env = dict(os.environ)
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    child_env["SEPLAB_HIP_ROOT"] = str(seplab_root)
    max_vocal_sec = float(os.environ.get("SEPLAB_VOCAL_TIMEOUT_SEC", "600"))
    deadline = time.monotonic() + max_vocal_sec

    def _set_pdeathsig():
        # Linux PR_SET_PDEATHSIG = 1: kernel delivers SIGTERM to GPU child even if parent dies via SIGKILL/OOM
        if sys.platform.startswith("linux"):
            try:
                libc = ctypes.CDLL("libc.so.6")
                libc.prctl(1, _os_signal.SIGTERM, 0, 0, 0)
            except Exception:
                pass

    def _terminate_pgroup(p: subprocess.Popen):
        if p.poll() is not None:
            return
        try:
            os.killpg(p.pid, _os_signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, _os_signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass

    proc = subprocess.Popen(
        [str(seplab_py), "-B", "-c", helper_code],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=child_env,
        start_new_session=True, preexec_fn=_set_pdeathsig,
    )
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Vocal extraction cancelled after pipeline failure")
            if time.monotonic() > deadline:
                raise TimeoutError(f"seplab HIP vocal subprocess exceeded {max_vocal_sec:.0f}s timeout")
            try:
                _stdout, stderr = proc.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                continue
        if proc.returncode != 0:
            raise RuntimeError(f"seplab HIP subprocess failed (rc={proc.returncode}): {stderr[-600:]}")
    except BaseException:
        _terminate_pgroup(proc)
        raise
    finally:
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass
    yv, _ = sf.read(str(voc_wav), dtype="float32")
    yi, _ = sf.read(str(inst_wav), dtype="float32")
    info = json.loads(info_json.read_text())
    info["total_stage_wall_sec"] = round(time.perf_counter() - t_wall0, 3)
    return 0.5 * (yv[:, 0] + yv[:, 1]), 0.5 * (yi[:, 0] + yi[:, 1]), info


def prepare_vocals_hybrid(wav_path: Path, L: np.ndarray, R: np.ndarray, sr: int,
                          work_dir: Path, vocal_mode: str = "auto",
                          force_subprocess=False, cancel_event=None):
    seplab_root = find_seplab_hip_root()
    use_hip = False
    ok_gate, gate_info = check_rdna2_idle_sysfs()
    if vocal_mode == "hip":
        if seplab_root is None:
            raise RuntimeError("--vocal-mode hip requested, but no compiled sep-lab HIP root found.")
        if not ok_gate:
            raise RuntimeError(f"--vocal-mode hip aborted by RDNA2 safety gate: {gate_info}")
        use_hip = True
    elif vocal_mode == "auto":
        if seplab_root is None:
            print("[mcv:auto] Note: compiled sep-lab HIP root not found; falling back to CPU spectral Mid/Side.", file=sys.stderr, flush=True)
        else:
            use_hip = ok_gate

    inst_mid = None
    hip_fallback_err = None
    if use_hip:
        try:
            y_voc, inst_mid, v_info = run_seplab_hip_vocal_extract(
                wav_path, work_dir, seplab_root, force_subprocess=force_subprocess,
                cancel_event=cancel_event,
            )
            y_voc = y_voc.astype(np.float32)
            y_voc = y_voc / (np.max(np.abs(y_voc)) + 1e-8) * 0.95
            v_info["sysfs_gate"] = gate_info
        except Exception as exc:
            if vocal_mode == "hip" or (cancel_event is not None and cancel_event.is_set()):
                raise
            use_hip = False
            hip_fallback_err = str(exc)

    if not use_hip:
        for stale in ("vocal_hip.wav", "inst_hip.wav", "vocal_hip_info.json"):
            sp = work_dir / stale
            if sp.exists():
                sp.unlink()
        n_fft, hop = 2048, 512
        SL = librosa.stft(L, n_fft=n_fft, hop_length=hop)
        SR = librosa.stft(R, n_fft=n_fft, hop_length=hop)
        SM, SS = 0.5 * (SL + SR), 0.5 * (SL - SR)
        mag_m, mag_s = np.abs(SM), np.abs(SS)
        mask_c = np.clip((mag_m - 1.15 * mag_s) / (mag_m + 1e-8), 0.0, 1.0) ** 1.4
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        f_mask = ((freqs >= 180) & (freqs <= 7500)).astype(np.float32)[:, None]
        y_voc = librosa.istft(SM * mask_c * f_mask, hop_length=hop)
        y_voc = y_voc / (np.max(np.abs(y_voc)) + 1e-8) * 0.95
        v_info = {
            "backend": "midside_fallback_after_hip_error" if hip_fallback_err else "spectral_midside_cpu",
            "sysfs_gate": gate_info,
        }
        if hip_fallback_err:
            v_info["hip_error"] = hip_fallback_err

    return y_voc, inst_mid, v_info


def export_vocal_clips(y_voc: np.ndarray, sr: int, voc_dir: Path, chunk_sec: int = 45):
    voc_dir.mkdir(parents=True, exist_ok=True)
    duration = len(y_voc) / sr
    idx = 0
    tasks = []
    for t0 in range(0, int(duration), chunk_sec):
        t1 = min(duration, t0 + chunk_sec + 2)
        wav_tmp = voc_dir / f"center_vocal_{idx:02d}_{t0}s.wav"
        mp3_out = voc_dir / f"center_vocal_{idx:02d}_{t0}s.mp3"
        sf.write(str(wav_tmp), y_voc[int(t0 * sr):int(t1 * sr)], sr, subtype="FLOAT")
        cmd = ["ffmpeg", "-y", "-i", str(wav_tmp), "-b:a", "192k", str(mp3_out), "-loglevel", "error"]
        tasks.append((cmd, wav_tmp))
        idx += 1
    encode_mp3_parallel(tasks)
    return idx


def export_vocals_hybrid(wav_path: Path, L: np.ndarray, R: np.ndarray, sr: int,
                         voc_dir: Path, work_dir: Path, vocal_mode: str = "auto",
                         chunk_sec: int = 45):
    """Compatibility wrapper for callers requiring a synchronous result."""
    y_voc, inst_mid, info = prepare_vocals_hybrid(
        wav_path, L, R, sr, work_dir, vocal_mode=vocal_mode
    )
    return export_vocal_clips(y_voc, sr, voc_dir, chunk_sec), inst_mid, info


def prepare_and_schedule_vocals(pool, wav_path, L, R, sr, voc_dir, work_dir,
                               vocal_mode, cancel_event):
    y_voc, inst_mid, info = prepare_vocals_hybrid(
        wav_path, L, R, sr, work_dir, vocal_mode=vocal_mode,
        force_subprocess=True, cancel_event=cancel_event,
    )
    # This task never waits for another executor task: no nested-pool deadlock.
    clips_future = pool.submit(export_vocal_clips, y_voc, sr, voc_dir)
    return clips_future, inst_mid, info


def safe_plot_title(raw_title: str, fallback: str) -> str:
    cleaned = raw_title.replace("東方", "Touhou")
    cleaned = re.sub(r"[^\x20-\x7E]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or fallback


def generate_charts(
    out_fig_dir: Path, title: str, sr: int, L: np.ndarray, R: np.ndarray, Mid: np.ndarray, Side: np.ndarray,
    t05: np.ndarray, rms_db: np.ndarray, crest_db: np.ndarray, corr_lr: np.ndarray, side_pct: np.ndarray,
    chroma: np.ndarray, oenv_fine: np.ndarray, ac_global: np.ndarray, fps_fine: float, loudness: dict,
    top_bpm: float, global_key: str, novelty_times: list, low_mid_psd: tuple, low_side_psd: tuple,
    chart_mel_db=None,
):
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    title = safe_plot_title(title, out_fig_dir.parent.name)
    duration = len(Mid) / sr
    plt.rcParams.update({
        "figure.facecolor": "#0d1117", "axes.facecolor": "#161b22", "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#e6edf3", "text.color": "#e6edf3", "xtick.color": "#8b949e",
        "ytick.color": "#8b949e", "grid.color": "#21262d", "font.size": 9.5,
    })
    xticks = np.arange(0, duration + 1, max(10, int(duration // 12 // 5 * 5) or 15))

    def mark_novelty(ax):
        for nt in novelty_times:
            ax.axvline(nt, color="#484f58", ls="--", lw=0.8, alpha=0.7)

    fig = plt.figure(figsize=(15, 10.2), dpi=150)
    gs = gridspec.GridSpec(4, 1, height_ratios=[1.0, 1.1, 1.5, 1.1], hspace=0.28)
    ax1 = fig.add_subplot(gs[0])
    step = max(1, len(Mid) // 45000)
    t_wav = np.arange(0, len(Mid), step) / sr
    ax1.fill_between(t_wav, Mid[::step], color="#58a6ff", alpha=0.55, lw=0)
    ax1.plot(t_wav, np.abs(Side[::step]), color="#f778ba", alpha=0.35, lw=0.4)
    mark_novelty(ax1)
    ax1.set_xlim(0, duration)
    ax1.set_ylim(-1.05, 1.05)
    ax1.set_ylabel("Amplitude")
    ax1.set_title(f"{title} | Macro Telemetry ({duration:.1f}s, ~{top_bpm:.1f} BPM, {global_key})", fontsize=12, fontweight="bold")
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.plot(t05, rms_db, color="#ff7b72", lw=1.5, label="Short-term RMS (0.5s, dBFS)")
    if loudness.get("integrated_lufs") is not None:
        ax2.axhline(loudness["integrated_lufs"], color="#ffd33d", ls=":", lw=1.3,
                    label=f"Integrated: {loudness['integrated_lufs']:.1f} LUFS (TP {loudness.get('true_peak_dbfs', 0):+.1f} dBFS)")
    ax2.set_ylim(max(-45, float(np.percentile(rms_db, 2)) - 5), -2)
    ax2.set_ylabel("RMS (dBFS)", color="#ff7b72")
    ax2_r = ax2.twinx()
    ax2_r.plot(t05, np.clip(crest_db, 4, 24), color="#7ee787", lw=1.1, alpha=0.85, label="Crest (dB)")
    ax2_r.set_ylabel("Crest (dB)", color="#7ee787")
    ax2_r.set_ylim(4, 24)
    mark_novelty(ax2)
    ax2.grid(True, alpha=0.3)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower center", ncol=3, fontsize=8, facecolor="#0d1117", framealpha=0.85)

    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    if chart_mel_db is None:
        S_mel = librosa.feature.melspectrogram(y=Mid, sr=sr, n_fft=2048, hop_length=512, n_mels=128, fmin=25, fmax=20000)
        chart_mel_db = librosa.power_to_db(S_mel, ref=np.max)
    librosa.display.specshow(chart_mel_db, sr=sr, hop_length=512,
                             x_axis="time", y_axis="mel", fmin=25, fmax=20000, cmap="magma", ax=ax3)
    mark_novelty(ax3)
    ax3.set_ylabel("Frequency (Hz)")
    ax3.set_xlabel("")

    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    ax4.plot(t05, corr_lr, color="#79c0ff", lw=1.5, label="L/R Phase Correlation")
    ax4.axhline(0.0, color="#f85149", ls="--", lw=1.0, alpha=0.8)
    ax4.set_ylim(-0.3, 1.05)
    ax4.set_ylabel("L/R Corr", color="#79c0ff")
    ax4_r = ax4.twinx()
    ax4_r.plot(t05, side_pct, color="#f778ba", lw=1.4, alpha=0.85, label="Side Energy (%)")
    ax4_r.set_ylim(0, 65)
    ax4_r.set_ylabel("Side (%)", color="#f778ba")
    mark_novelty(ax4)
    ax4.set_xlabel("Time (mm:ss)")
    ax4.set_xticks(xticks)
    ax4.set_xticklabels([f"{int(x)//60}:{int(x)%60:02d}" for x in xticks])
    ax4.grid(True, alpha=0.3)
    l1, lb1 = ax4.get_legend_handles_labels()
    l2, lb2 = ax4_r.get_legend_handles_labels()
    ax4.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=8, facecolor="#0d1117", framealpha=0.85)
    plt.savefig(out_fig_dir / "fig1_macro_structure.png", bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)

    fig = plt.figure(figsize=(15, 9.2), dpi=150)
    gs = gridspec.GridSpec(3, 2, height_ratios=[1.2, 1.1, 1.1], hspace=0.38, wspace=0.22)
    ax_ch = fig.add_subplot(gs[0, :])
    librosa.display.specshow(chroma, sr=sr, hop_length=512, x_axis="time", y_axis="chroma", cmap="inferno", ax=ax_ch)
    mark_novelty(ax_ch)
    ax_ch.set_xlim(0, duration)
    ax_ch.set_xticks(xticks)
    ax_ch.set_xticklabels([f"{int(x)//60}:{int(x)%60:02d}" for x in xticks])
    ax_ch.set_xlabel("")
    ax_ch.set_title(f"Harmony, Low-End Mid/Side & Rhythm Forensics ({global_key} | ~{top_bpm:.1f} BPM)", fontsize=12, fontweight="bold")

    ax_low = fig.add_subplot(gs[1, 0])
    fm, Pm = low_mid_psd
    fs, Ps = low_side_psd
    mm, ms = (fm >= 35) & (fm <= 180), (fs >= 35) & (fs <= 180)
    ax_low.plot(fm[mm], 10 * np.log10(Pm[mm] + 1e-18), color="#ff7b72", lw=1.3, label="Mid (Kick + Bass)")
    ax_low.plot(fs[ms], 10 * np.log10(Ps[ms] + 1e-18), color="#79c0ff", lw=1.5, label="Side (Hard-Panned Instruments)")
    ax_low.set_xlim(35, 180)
    ax_low.set_xlabel("Frequency (Hz)")
    ax_low.set_ylabel("PSD (dB/Hz)")
    ax_low.set_title("Low-End Mid vs Side Spectrum (Tuning & Grid Comb)", fontsize=10, fontweight="bold")
    ax_low.grid(True, alpha=0.3)
    ax_low.legend(loc="lower right", fontsize=8, facecolor="#0d1117")

    ax_pc = fig.add_subplot(gs[1, 1])
    pc_mean = np.mean(chroma, axis=1)
    pc_norm = pc_mean / (np.sum(pc_mean) + 1e-12) * 100.0
    bars = ax_pc.bar(NOTE_NAMES, pc_norm, color="#79c0ff", edgecolor="#0d1117")
    for b, v in zip(bars, pc_norm):
        ax_pc.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax_pc.set_title("Global Pitch-Class Energy Share (%)", fontsize=10, fontweight="bold")
    ax_pc.set_ylabel("Share (%)")
    ax_pc.grid(True, axis="y", alpha=0.3)

    ax_tm = fig.add_subplot(gs[2, 0])
    lags = np.arange(int(60 * fps_fine / 245), min(len(ac_global) - 1, int(60 * fps_fine / 65)))
    ax_tm.plot(60.0 * fps_fine / lags, ac_global[lags], color="#ffa657", lw=1.6, label="Global Onset Autocorrelation")
    ax_tm.set_xlim(65, 240)
    ax_tm.set_xlabel("Tempo / Pulse Rate (BPM)")
    ax_tm.set_ylabel("Autocorrelation")
    ax_tm.set_title("Tempo & Polymetric Pulse Autocorrelation", fontsize=10, fontweight="bold")
    ax_tm.grid(True, alpha=0.3)
    ax_tm.legend(loc="upper right", fontsize=8, facecolor="#0d1117")

    ax_on = fig.add_subplot(gs[2, 1])
    on_frames = librosa.onset.onset_detect(onset_envelope=oenv_fine, sr=sr, hop_length=128)
    on_times = librosa.frames_to_time(on_frames, sr=sr, hop_length=128)
    bins = np.arange(0, duration + 10, 10)
    hist, edges = np.histogram(on_times, bins=bins)
    dens = hist / np.diff(edges)
    ax_on.bar(edges[:-1] + 5, dens, width=8.5, color="#56d364", edgecolor="#0d1117")
    ax_on.set_xlim(0, duration)
    ax_on.set_xlabel("Time (seconds)")
    ax_on.set_ylabel("Onsets / sec")
    ax_on.set_title("Rhythmic Event Density (10s Windows)", fontsize=10, fontweight="bold")
    ax_on.grid(True, axis="y", alpha=0.3)

    plt.savefig(out_fig_dir / "fig2_harmony_rhythm.png", bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)

    fig = plt.figure(figsize=(15, 5.8), dpi=150)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.3, 1.0], wspace=0.22)
    ax_sp = fig.add_subplot(gs[0])
    q = duration / 4.0
    quarters = [
        (f"Q1 (0:00-{int(q)//60}:{int(q)%60:02d})", 0, q, "#79c0ff"),
        (f"Q2 ({int(q)//60}:{int(q)%60:02d}-{int(2*q)//60}:{int(2*q)%60:02d})", q, 2 * q, "#ffa657"),
        (f"Q3 ({int(2*q)//60}:{int(2*q)%60:02d}-{int(3*q)//60}:{int(3*q)%60:02d})", 2 * q, 3 * q, "#56d364"),
        (f"Q4 ({int(3*q)//60}:{int(3*q)%60:02d}-{int(duration)//60}:{int(duration)%60:02d})", 3 * q, duration, "#f778ba"),
    ]
    q_psds = []
    for lbl, t0, t1, col in quarters:
        f, Pxx = signal.welch(Mid[int(t0 * sr):int(t1 * sr)], fs=sr, nperseg=8192)
        q_psds.append((lbl, f, Pxx))
        m = (f >= 25) & (f <= 20000)
        db_sm = signal.savgol_filter(10 * np.log10(Pxx[m] + 1e-18), 15, 2)
        ax_sp.semilogx(f[m], db_sm, color=col, lw=1.8, label=lbl)
    ax_sp.set_xlim(25, 20000)
    ax_sp.set_xticks([30, 60, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
    ax_sp.set_xticklabels(["30", "60", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"])
    ax_sp.set_xlabel("Frequency (Hz)")
    ax_sp.set_ylabel("PSD (dB/Hz)")
    ax_sp.set_title("Spectral Envelopes Across Track Quarters", fontsize=10.5, fontweight="bold")
    ax_sp.grid(True, which="both", alpha=0.25)
    ax_sp.legend(loc="lower left", fontsize=8.2, facecolor="#0d1117")

    ax_st = fig.add_subplot(gs[1])
    bands = [
        ("Sub 20-60", 20, 60, "#f85149"), ("Bass 60-150", 60, 150, "#ffa657"),
        ("LowMid 150-500", 150, 500, "#ffd33d"), ("Mid 500-2k", 500, 2000, "#56d364"),
        ("HiMid 2k-6k", 2000, 6000, "#79c0ff"), ("Air 6k-20k", 6000, 20000, "#d2a8ff"),
    ]
    f_full, P_full = signal.welch(Mid, fs=sr, nperseg=8192)
    psd_rows = [("Full Track", f_full, P_full)] + q_psds
    mat = np.zeros((len(psd_rows), len(bands)))
    for r_i, (_, f, Pxx) in enumerate(psd_rows):
        df = f[1] - f[0]
        tot = np.sum(P_all := Pxx[(f >= 20) & (f <= 20000)]) * df + 1e-18
        for c_i, (_, fl, fh, _) in enumerate(bands):
            mat[r_i, c_i] = np.sum(Pxx[(f >= fl) & (f < fh)]) * df / tot * 100.0
    lefts = np.zeros(len(psd_rows))
    y_idx = np.arange(len(psd_rows))
    for c_i, (blbl, _, _, bcol) in enumerate(bands):
        ax_st.barh(y_idx, mat[:, c_i], left=lefts, color=bcol, edgecolor="#0d1117", height=0.65, label=blbl)
        for r_i in range(len(psd_rows)):
            if mat[r_i, c_i] >= 8.0:
                ax_st.text(lefts[r_i] + mat[r_i, c_i] / 2, r_i, f"{mat[r_i, c_i]:.0f}%",
                           ha="center", va="center", fontsize=8, color="#0d1117", fontweight="bold")
        lefts += mat[:, c_i]
    ax_st.set_yticks(y_idx)
    ax_st.set_yticklabels([r[0] for r in psd_rows], fontsize=8.5)
    ax_st.invert_yaxis()
    ax_st.set_xlim(0, 100)
    ax_st.set_xlabel("Spectral Energy Share (%)")
    ax_st.set_title("6-Band Energy Distribution", fontsize=10.5, fontweight="bold")
    ax_st.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=7.8, facecolor="#0d1117")
    plt.savefig(out_fig_dir / "fig3_mix_comparison.png", bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Music Craft Vault Track Forensic Analyzer (RDNA2 Direct HIP + Fast DSP)")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--url", help="YouTube / YouTube Music URL")
    grp.add_argument("--audio", help="Local audio file path (wav/mp3/flac/ogg)")
    ap.add_argument("--out", required=True, help="Output track directory (e.g., tracks/002_slug)")
    ap.add_argument("--slice-sec", type=int, default=30, help="Listening slice length in seconds (default: 30)")
    ap.add_argument("--overlap-sec", type=int, default=2, help="Listening slice overlap in seconds (default: 2)")
    ap.add_argument("--skip-slices", action="store_true", help="Skip generating listening/vocal mp3 slices")
    ap.add_argument("--vocal-mode", default="auto", choices=["auto", "hip", "midside"],
                    help="Vocal isolation backend: auto (RDNA2 Direct HIP BS-PF-SV_V2 when GPU idle, else midside), hip, or midside")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    work_dir = out_dir / "_work"
    fig_dir = out_dir / "figures"
    work_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta = {}
    wav_path = work_dir / "orig.wav"
    if args.url:
        print(f"[1/6] Fetching metadata & best audio from {args.url} ...")
        meta_json_str = subprocess.run(["yt-dlp", "--dump-json", args.url], text=True, capture_output=True, check=True).stdout
        raw_meta = json.loads(meta_json_str)
        meta = {
            "title": raw_meta.get("title"),
            "uploader": raw_meta.get("uploader"),
            "upload_date": raw_meta.get("upload_date"),
            "duration": raw_meta.get("duration"),
            "tags": raw_meta.get("tags"),
            "description": raw_meta.get("description"),
            "webpage_url": raw_meta.get("webpage_url"),
        }
        (work_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        run_cmd(["yt-dlp", "-f", "bestaudio", "-o", str(work_dir / "orig_src.%(ext)s"), args.url])
        src_files = sorted(work_dir.glob("orig_src.*"))
        if not src_files:
            sys.exit("Failed to download audio source.")
        run_cmd(["ffmpeg", "-y", "-i", str(src_files[0]), "-ar", "44100", "-ac", "2", str(wav_path), "-loglevel", "error"])
    else:
        src_path = Path(args.audio).resolve()
        meta = {"title": src_path.stem, "source_file": str(src_path)}
        print(f"[1/6] Decoding local audio {src_path} to 44.1kHz stereo PCM ...")
        run_cmd(["ffmpeg", "-y", "-i", str(src_path), "-ar", "44100", "-ac", "2", str(wav_path), "-loglevel", "error"])

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="mcv-v2") as pool:
        cancel_event = threading.Event()
        try:
            analyze_decoded_track(args, meta, wav_path, out_dir, work_dir, fig_dir, pool, cancel_event)
        except BaseException:
            cancel_event.set()
            raise


def analyze_decoded_track(args, meta, wav_path, out_dir, work_dir, fig_dir, pool, cancel_event):
    print("[2/6] Measuring EBU R128 loudness & loading PCM ...")
    loudness_future = pool.submit(parse_ebur128, wav_path)
    y_st, sr = sf.read(str(wav_path))
    if y_st.ndim == 1:
        y_st = np.stack([y_st, y_st], axis=1)
    L, R = y_st[:, 0].astype(np.float32), y_st[:, 1].astype(np.float32)
    Mid, Side = 0.5 * (L + R), 0.5 * (L - R)
    duration = len(Mid) / sr

    inst_mid = None
    vocal_info = {"backend": "skipped"}
    vocals_future = slices_future = None
    if not args.skip_slices:
        print(f"[3/6] Starting vocals + listening slices alongside full-mix DSP (mode={args.vocal_mode}) ...")
        vocals_future = pool.submit(
            prepare_and_schedule_vocals, pool, wav_path, L, R, sr,
            work_dir / "vocals", work_dir, args.vocal_mode, cancel_event,
        )
        slices_future = pool.submit(
            export_listening_slices, wav_path, work_dir / "slices",
            args.slice_sec, args.overlap_sec, duration,
        )
        if os.environ.get("MCV_V2_OVERLAP", "1") == "0":
            # Reproducible scheduling-only ablation with unchanged DSP math.
            vocals_future.result()[0].result()
            slices_future.result()
    else:
        print("[3/6] Skipping slices/vocals (--skip-slices).")

    print("[4/6] Running vectorized precision DSP telemetry ...")
    hop_fine = 128
    fps_fine = sr / hop_fine
    onset_future = pool.submit(librosa.onset.onset_strength, y=Mid, sr=sr, hop_length=hop_fine)
    chart_mel_db = novelty_mel_db = None
    if _mcv_core is not None:
        tuning_bins, novelty_mel_db, chart_mel_db = _mcv_core.shared_spectral_features(Mid, sr)
    else:
        mag_stft = np.abs(librosa.stft(Mid, n_fft=2048, hop_length=512))
        tuning_bins = float(librosa.estimate_tuning(S=mag_stft, sr=sr, n_fft=2048))
        pow_stft = mag_stft ** 2
        del mag_stft
        novelty_mel_db = librosa.power_to_db(librosa.feature.melspectrogram(S=pow_stft, sr=sr, n_fft=2048, n_mels=40))
        chart_mel_db = librosa.power_to_db(librosa.feature.melspectrogram(S=pow_stft, sr=sr, n_fft=2048, n_mels=128, fmin=25, fmax=20000), ref=np.max)
        del pow_stft
    chroma_future = pool.submit(librosa.feature.chroma_cqt, y=Mid, sr=sr, hop_length=512, tuning=tuning_bins)
    oenv_fine = onset_future.result()
    ac_global = fft_autocorr_norm(oenv_fine)
    global_bpms = exact_bpm_peaks(oenv_fine, fps_fine, 0, duration, top_n=6, pre_ac=ac_global)
    window_bpms = []
    for t0 in range(0, int(duration), 15):
        t1 = min(duration, t0 + 15)
        if t1 - t0 >= 5:
            window_bpms.append({"t0": t0, "t1": round(t1, 1), "peaks": exact_bpm_peaks(oenv_fine, fps_fine, t0, t1, 3)})

    chroma = chroma_future.result()
    top_keys, global_pc = estimate_key(chroma)
    t_ch = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=512)
    window_keys = []
    for t0 in range(0, int(duration), 15):
        t1 = min(duration, t0 + 15)
        m = (t_ch >= t0) & (t_ch < t1)
        if np.sum(m) > 10:
            sk, _ = estimate_key(chroma[:, m])
            window_keys.append({"t0": t0, "t1": round(t1, 1), "top_key": sk[0][1], "r": round(sk[0][0], 3)})

    mid_low_peaks, fm_low, Pm_low = low_end_psd_peaks(Mid, sr, 35, 180, 65536)
    side_low_peaks, fs_low, Ps_low = low_end_psd_peaks(Side, sr, 35, 180, 32768)

    if _mcv_core is not None:
        t05, rms_db, crest_db, corr_lr, side_pct = _mcv_core.vectorized_timeline_05s(L, R, Mid, Side, sr)
        novelty_times = _mcv_core.vectorized_spectral_novelty(novelty_mel_db, sr)
    else:
        w = int(0.5 * sr)
        nb = len(Mid) // w
        t05 = np.arange(nb) * 0.5 + 0.25
        n_tot = nb * w
        m_b, l_b, r_b, sd_b = Mid[:n_tot].reshape(nb, w), L[:n_tot].reshape(nb, w), R[:n_tot].reshape(nb, w), Side[:n_tot].reshape(nb, w)
        rm = np.sqrt(np.mean(m_b ** 2, axis=1) + 1e-12)
        pk = np.max(np.abs(m_b), axis=1) + 1e-12
        rms_db = 20 * np.log10(rm)
        crest_db = 20 * np.log10(pk) - rms_db
        corr_lr = np.sum(l_b * r_b, axis=1) / (np.sqrt(np.sum(l_b ** 2, axis=1) * np.sum(r_b ** 2, axis=1)) + 1e-12)
        me, se = np.mean(m_b ** 2, axis=1) + 1e-12, np.mean(sd_b ** 2, axis=1) + 1e-12
        side_pct = se / (me + se) * 100.0
        S_mel_db = novelty_mel_db if novelty_mel_db is not None else librosa.power_to_db(librosa.feature.melspectrogram(y=Mid, sr=sr, n_fft=2048, hop_length=512, n_mels=40))
        win_f = int(2.5 * sr / 512)
        T_mel = S_mel_db.shape[1]
        nov = np.zeros(T_mel, dtype=np.float64)
        if T_mel > 2 * win_f:
            cs = np.pad(np.cumsum(S_mel_db.astype(np.float64), axis=1), ((0, 0), (1, 0)))
            idx_arr = np.arange(win_f, T_mel - win_f)
            nov[idx_arr] = np.linalg.norm((cs[:, idx_arr + win_f] - cs[:, idx_arr]) / win_f - (cs[:, idx_arr] - cs[:, idx_arr - win_f]) / win_f, axis=0)
        nov_pks, _ = signal.find_peaks(nov, distance=int(7.0 * sr / 512), prominence=float(np.percentile(nov, 70)) * 0.35)
        novelty_times = [round(float(librosa.frames_to_time(p, sr=sr, hop_length=512)), 2) for p in nov_pks]

    f_all, P_all = signal.welch(Mid, fs=sr, nperseg=8192)
    df = f_all[1] - f_all[0]
    tot = np.sum(P_all[(f_all >= 20) & (f_all <= 20000)]) * df + 1e-18
    band_defs = [("sub", 20, 60), ("bass", 60, 150), ("low_mid", 150, 500),
                 ("mid", 500, 2000), ("hi_mid", 2000, 6000), ("air", 6000, 20000)]
    full_6band = {bn: round(float(np.sum(P_all[(f_all >= fl) & (f_all < fh)]) * df / tot * 100.0), 2) for bn, fl, fh in band_defs}

    loudness = loudness_future.result()

    print("[5/6] Rendering 3 dark-theme forensic charts ...")
    top_bpm_val = global_bpms[0]["bpm"] if global_bpms else 0.0
    generate_charts(
        fig_dir, meta.get("title") or out_dir.name, sr, L, R, Mid, Side,
        t05, rms_db, crest_db, corr_lr, side_pct, chroma, oenv_fine, ac_global, fps_fine,
        loudness, top_bpm_val, top_keys[0][1], novelty_times, (fm_low, Pm_low), (fs_low, Ps_low),
        chart_mel_db=chart_mel_db,
    )

    # All full-mix telemetry and charts are independent of the vocal worker.
    # Only residual-instrument harmony waits for its actual separated waveform.
    clips_future = None
    if vocals_future is not None:
        clips_future, inst_mid, vocal_info = vocals_future.result()
        n_sl = slices_future.result()

    harmony_inst_only = None
    if inst_mid is not None:
        ch_inst = librosa.feature.chroma_cqt(y=inst_mid.astype(np.float32), sr=sr, hop_length=512, tuning=tuning_bins)
        ik, ipc = estimate_key(ch_inst)
        ti_ch = librosa.frames_to_time(np.arange(ch_inst.shape[1]), sr=sr, hop_length=512)
        iw_keys = []
        for t0 in range(0, int(duration), 15):
            t1 = min(duration, t0 + 15)
            m = (ti_ch >= t0) & (ti_ch < t1)
            if np.sum(m) > 10:
                sk, _ = estimate_key(ch_inst[:, m])
                iw_keys.append({"t0": t0, "t1": round(t1, 1), "top_key": sk[0][1], "r": round(sk[0][0], 3)})
        harmony_inst_only = {
            "source": "residual_inst_mix_minus_lead_vocal",
            "global_key_candidates": [{"key": k, "r": round(r, 4)} for r, k in ik],
            "pitch_class_energy": {NOTE_NAMES[i]: round(float(ipc[i]), 3) for i in range(12)},
            "windowed_15s": iw_keys,
        }

    if clips_future is not None:
        n_vc = clips_future.result()
        print(f"      -> {n_sl} listening slices, {n_vc} vocal clips ({vocal_info['backend']}).")

    metrics = {
        "meta": meta,
        "duration_sec": round(duration, 3),
        "sample_rate": sr,
        "loudness": loudness,
        "stereo_overall": {
            "mean_corr_lr": round(float(np.mean(corr_lr)), 3),
            "mean_side_pct": round(float(np.mean(side_pct)), 2),
        },
        "tempo": {
            "global_candidates": global_bpms,
            "windowed_15s": window_bpms,
        },
        "harmony": {
            "tuning_offset_cents": round(tuning_bins * 100.0, 2),
            "global_key_candidates": [{"key": k, "r": round(r, 4)} for r, k in top_keys],
            "pitch_class_energy": {NOTE_NAMES[i]: round(float(global_pc[i]), 3) for i in range(12)},
            "windowed_15s": window_keys,
        },
        "low_end_forensics": {
            "mid_peaks_35_180hz": mid_low_peaks,
            "side_peaks_35_180hz": side_low_peaks,
        },
        "spectral_6band_pct": full_6band,
        "structural_boundary_candidates_sec": novelty_times,
        "vocal_forensics": vocal_info,
    }
    if harmony_inst_only is not None:
        metrics["harmony_inst_only"] = harmony_inst_only

    (out_dir / "dsp_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))

    print("[6/6] Done!")
    print(f"  Output Dir : {out_dir}")
    print(f"  Global Key : {top_keys[0][1]} (r={top_keys[0][0]:.3f}) | Tuning: {tuning_bins*100:+.1f}c")
    if harmony_inst_only is not None:
        ik0 = harmony_inst_only["global_key_candidates"][0]
        print(f"  Inst Key   : {ik0['key']} (r={ik0['r']:.3f}) [residual mix-minus-vocal via Direct HIP]")
    print(f"  Top BPMs   : {[(b['bpm'], b['strength']) for b in global_bpms[:4]]}")
    print(f"  Loudness   : {loudness['integrated_lufs']} LUFS | LRA {loudness['lra_lu']} LU | TP {loudness['true_peak_dbfs']} dBFS")
    print(f"  Boundaries : {novelty_times}")


if __name__ == "__main__":
    main()
