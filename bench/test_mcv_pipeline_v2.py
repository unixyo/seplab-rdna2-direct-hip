#!/usr/bin/env python3
"""CPU-only parity and process-isolated MCV scheduling verification."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]



def verify_runtime_suspend_gate(result_dir):
    """Regression for unreadable utilization: only confirmed suspension is idle."""
    from unittest.mock import patch
    import mcv_fast_pipeline as core
    device = result_dir / "gate_fixture" / "card9" / "device"
    (device / "power").mkdir(parents=True, exist_ok=True)
    for name, value in (("vendor", "0x1002"), ("mem_info_vram_total", str(16 * 1024 ** 3)),
                        ("mem_info_vram_used", str(16 * 1024 ** 2)), ("gpu_busy_percent", "95"),
                        ("power/runtime_status", "suspended"), ("power/runtime_usage", "0")):
        (device / name).write_text(value)
    real_read = Path.read_text

    def unreadable_utilization(path, *args, **kwargs):
        if path == device / "gpu_busy_percent":
            raise OSError(16, "Device or resource busy")
        return real_read(path, *args, **kwargs)

    with patch.object(core.glob, "glob", return_value=[str(device)]):
        with patch.object(Path, "read_text", new=unreadable_utilization):
            suspended_ok, suspended_info = core.check_rdna2_idle_sysfs()
            assert suspended_ok and suspended_info["gpu_busy_source"] == "confirmed_runtime_suspended"
            (device / "power/runtime_status").write_text("active")
            active_ok, active_info = core.check_rdna2_idle_sysfs()
            assert not active_ok and active_info["reason"] == "gpu_busy_telemetry_unreadable"
            (device / "power/runtime_status").write_text("suspended")
            (device / "power/runtime_usage").write_text("1")
            transition_ok, _ = core.check_rdna2_idle_sysfs()
            assert not transition_ok
        (device / "power/runtime_status").write_text("active")
        busy_ok, busy_info = core.check_rdna2_idle_sysfs()
        assert not busy_ok and busy_info["gpu_busy_pct"] == 95
    return {"confirmed_suspended_idle_accepted": True, "active_unreadable_rejected": True,
            "pending_runtime_usage_rejected": True, "active_busy_rejected": True}


def verify_subprocess_lifecycle(result_dir):
    """Cancel a real sleeping subprocess and verify reaping, without touching a GPU."""
    spec = importlib.util.spec_from_file_location("mcv_analyzer_v2", ROOT / "mcv" / "analyze_track.py")
    analyzer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyzer)
    fake = result_dir / "lifecycle_fixture"
    (fake / "src").mkdir(parents=True, exist_ok=True)
    venv = fake / ".venv"
    if not venv.is_symlink():
        venv.symlink_to(ROOT / ".venv", target_is_directory=True)
    started = fake / "child.started"
    started.unlink(missing_ok=True)
    (fake / "src" / "mcv_fast_pipeline.py").write_text(
        "from pathlib import Path\nimport sys,time\n"
        "def isolate_vocals_seplab_hip(*args, **kwargs):\n"
        "    (Path(__file__).parents[1] / 'child.started').write_text(sys.prefix)\n"
        "    time.sleep(30)\n"
    )
    import numpy as np
    import soundfile as sf
    sample = fake / "sample.wav"
    sf.write(sample, np.zeros((4096, 2), np.float32), 44100)
    real_popen = subprocess.Popen
    children = []

    def record_popen(*args, **kwargs):
        child = real_popen(*args, **kwargs)
        children.append(child)
        return child

    event = threading.Event()
    analyzer.subprocess.Popen = record_popen
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(analyzer.run_seplab_hip_vocal_extract,
                                 sample, fake, fake, True, event)
            deadline = time.monotonic() + 10
            while not started.exists() and not future.done() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert started.exists(), "Fixture child did not reach the controlled sleep"
            assert Path(started.read_text()).resolve() == (ROOT / ".venv").resolve()
            event.set()
            try:
                future.result(timeout=5)
                raise AssertionError("Cancellation should raise")
            except RuntimeError as exc:
                assert "cancelled" in str(exc), str(exc)
            assert len(children) == 1 and children[0].poll() is not None
    finally:
        event.set()
        analyzer.subprocess.Popen = real_popen
    return {"cancelled_child_reaped": True, "child_preserves_virtualenv": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-root", type=Path)
    parser.add_argument("--features-only", action="store_true")
    parser.add_argument("--lifecycle-only", action="store_true")
    parser.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    result_dir = ROOT / "results" / "v2_mcv_pipeline"
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / ".gitignore").write_text("*\n")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               NUMBA_CACHE_DIR=str(result_dir / "numba"),
               MPLCONFIGDIR=str(result_dir / "matplotlib"),
               SEPLAB_HIP_ROOT=str(ROOT))
    os.environ.update({k: env[k] for k in ("NUMBA_CACHE_DIR", "MPLCONFIGDIR")})
    sys.path.insert(0, str(ROOT / "src"))
    if args.gate_only:
        gate = verify_runtime_suspend_gate(result_dir)
        (ROOT / "results" / "v2_mcv_gate_validation.json").write_text(json.dumps(gate, indent=2))
        print("MCV runtime-suspend gate:", gate, flush=True)
        return
    if args.lifecycle_only:
        lifecycle = verify_subprocess_lifecycle(result_dir)
        (ROOT / "results" / "v2_mcv_lifecycle_validation.json").write_text(json.dumps(lifecycle, indent=2))
        print("MCV subprocess lifecycle:", lifecycle, flush=True)
        return
    sys.path.insert(0, str(ROOT / "src"))
    import librosa
    import numpy as np
    import mcv_fast_pipeline as core

    rng = np.random.default_rng(20261129)
    sr = 44100
    t = np.arange(sr * 3, dtype=np.float32) / sr
    mid = (0.4 * np.sin(2 * np.pi * 442 * t) + 0.05 * rng.standard_normal(t.shape)).astype(np.float32)
    tuning, novelty, chart = core.shared_spectral_features(mid, sr)
    old_tuning = float(librosa.estimate_tuning(y=mid, sr=sr))
    old_novelty = librosa.power_to_db(librosa.feature.melspectrogram(
        y=mid, sr=sr, n_fft=2048, hop_length=512, n_mels=40))
    old_chart = librosa.power_to_db(librosa.feature.melspectrogram(
        y=mid, sr=sr, n_fft=2048, hop_length=512, n_mels=128, fmin=25, fmax=20000), ref=np.max)
    features = {
        "tuning_equal": tuning == old_tuning,
        "novelty_mel_bitwise_equal": np.array_equal(novelty, old_novelty),
        "chart_mel_bitwise_equal": np.array_equal(chart, old_chart),
    }
    assert all(features.values()), features
    print("Shared STFT exact parity:", features, flush=True)
    if args.features_only:
        return

    floor = (args.compare_root or ROOT).resolve()
    source = Path(os.environ.get("SEPLAB_MCV_WAV", str(Path("data/track_314s.wav"))))
    assert source.is_file()
    versions = {"v1": floor, "v2": ROOT}

    def run(label, iteration):
        root = versions[label]
        out = result_dir / f"{label}_{iteration}"
        e = dict(env, SEPLAB_HIP_ROOT=str(root))
        start = time.perf_counter()
        p = subprocess.run(
            [str(ROOT / ".venv" / "bin" / "python"), "-B", str(root / "mcv" / "analyze_track.py"),
             "--audio", str(source), "--out", str(out), "--vocal-mode", "midside"],
            env=e, text=True, capture_output=True, check=True,
        )
        sec = time.perf_counter() - start
        (result_dir / f"{label}_{iteration}.log").write_text(p.stdout + p.stderr)
        metrics = json.loads((out / "dsp_metrics.json").read_text())
        artifact_counts = {
            "figures": len(list((out / "figures").glob("*.png"))),
            "listening_mp3": len(list((out / "_work" / "slices").glob("*.mp3"))),
            "vocal_mp3": len(list((out / "_work" / "vocals").glob("*.mp3"))),
        }
        assert artifact_counts == {"figures": 3, "listening_mp3": 12, "vocal_mp3": 7}, artifact_counts
        print(label, iteration, round(sec, 4), artifact_counts, flush=True)
        return sec, metrics

    run("v1", "warm")
    run("v2", "warm")
    a1, ma1 = run("v1", "a1")
    b1, mb1 = run("v2", "b1")
    b2, mb2 = run("v2", "b2")
    a2, ma2 = run("v1", "a2")
    core_keys = ("duration_sec", "sample_rate", "loudness", "stereo_overall", "tempo",
                 "harmony", "low_end_forensics", "spectral_6band_pct",
                 "structural_boundary_candidates_sec")
    parity = {k: ma1[k] == mb1[k] == mb2[k] == ma2[k] for k in core_keys}
    assert all(parity.values()), parity
    report = {
        "features": features, "strict_core_dsp_parity": parity,
        "v1_abba_sec": [a1, a2], "v2_abba_sec": [b1, b2],
        "v1_mean_sec": statistics.mean([a1, a2]), "v2_mean_sec": statistics.mean([b1, b2]),
        "speedup": statistics.mean([a1, a2]) / statistics.mean([b1, b2]),
        "track_seconds": ma1["duration_sec"],
        "notes": "CPU-only preliminary ABBA; formal unified benchmark remains bench_mcv_e2e.py.",
    }
    (ROOT / "results" / "v2_mcv_cpu_validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
