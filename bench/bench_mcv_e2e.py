#!/usr/bin/env python3
"""Music Craft Vault (m-c-v) Architecture Chunk ABBA + Track 036 E2E Symmetric ABBA Benchmark.

Supports BOTH:
  1. Default mode: measures Base (`flash_attn=True` PyTorch SDPA / original `analyze_track.py`) vs current `HIP + Fast MCV`
     using the in-repo `mcv/analyze_track.py` (NEVER calling out-of-tree scripts unless explicitly reading the read-only original baseline).
  2. `--compare-root /path/to/v1_worktree`: runs true process-isolated **`v1 -> v2 -> v2 -> v1`** symmetric ABBA
     comparing `v1` HIP binaries/scripts against `v2` HIP binaries/scripts!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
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

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

import seplab_rdna2_ops as sops
from models.bs_roformer import attend as msst_attend
from models.bs_roformer.bs_roformer import BSRoformer
from models.bs_roformer.mel_band_roformer import MelBandRoformer

VAULT_ROOT = Path(os.environ.get("MCV_VAULT_ROOT", str(Path.home() / "DevSpace" / "music-craft-vault")))


def _chunked_sdpa_fa(self, q, k, v):
    sc = self.scale if self.scale is not None else (q.shape[-1] ** -0.5)
    B, H, N, D = q.shape
    qf, kf, vf = q.reshape(B * H, 1, N, D), k.reshape(B * H, 1, k.shape[2], D), v.reshape(B * H, 1, v.shape[2], D)
    outs = [F.scaled_dot_product_attention(qf[s:s + 64], kf[s:s + 64], vf[s:s + 64], scale=sc) for s in range(0, B * H, 64)]
    return torch.cat(outs, dim=0).reshape(B, H, N, D)


def timed_isolated_chunk_abba(make_model, x_in: torch.Tensor) -> dict:
    """Isolated single-model-on-GPU symmetric ABBA against fair PyTorch SDPA (`flash_attn=True`)."""
    dev = x_in.device
    msst_attend.Attend.flash_attn = _chunked_sdpa_fa

    m_base = make_model().eval()
    sd_cpu = {k: v.detach().cpu().clone() for k, v in m_base.state_dict().items()}

    def run_base():
        m = make_model().eval().to(dev)
        m.load_state_dict(sd_cpu, strict=True)
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=True):
            _ = m(x_in)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            y = m(x_in)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            vram = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
            y_cpu = y.detach().float().cpu()
        del m, y
        torch.cuda.empty_cache()
        return y_cpu, dt, vram

    def run_hip_pair():
        m = make_model().eval().to(dev)
        m.load_state_dict(sd_cpu, strict=True)
        sops.install_seplab_hip(m)
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=True):
            _ = m(x_in)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            y1 = m(x_in)
            torch.cuda.synchronize()
            dt1 = time.perf_counter() - t0
            y1_bytes = hashlib.sha256(y1.detach().cpu().numpy().tobytes()).hexdigest()
            y1_cpu = y1.detach().float().cpu()
            del y1
            torch.cuda.empty_cache()

            t0 = time.perf_counter()
            y2 = m(x_in)
            torch.cuda.synchronize()
            dt2 = time.perf_counter() - t0
            y2_bytes = hashlib.sha256(y2.detach().cpu().numpy().tobytes()).hexdigest()
            vram = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
        sops.invalidate_seplab_caches(m)
        del m, y2
        torch.cuda.empty_cache()
        return y1_cpu, dt1, dt2, vram, (y1_bytes == y2_bytes)

    yb1, tb1, vb1 = run_base()
    yh1, th1, th2, vh, sha_eq = run_hip_pair()
    _, tb2, vb2 = run_base()

    r, d = yb1.double(), yb1.double() - yh1.double()
    snr = 10.0 * float(torch.log10((r * r).sum() / ((d * d).sum() + 1e-30)).item())
    b_mean = statistics.mean([tb1, tb2])
    h_mean = statistics.mean([th1, th2])
    return {
        "benchmark_type": "synthetic_11s_chunk_isolated_abba_vs_sdpa",
        "abba_base_sec": [round(tb1, 4), round(tb2, 4)],
        "abba_hip_sec": [round(th1, 4), round(th2, 4)],
        "base_mean_sec": round(b_mean, 4),
        "hip_mean_sec": round(h_mean, 4),
        "speedup": round(b_mean / h_mean, 3),
        "isolated_base_peak_vram_mib": round(max(vb1, vb2), 1),
        "isolated_hip_peak_vram_mib": round(vh, 1),
        "snr_db_vs_fp16_sdpa": round(snr, 2),
        "repeat_sha256_identical": sha_eq,
    }


def verify_dsp_core_parity(m_a: dict, m_b: dict) -> bool:
    if m_a["stereo_overall"] != m_b["stereo_overall"]:
        return False
    if m_a["spectral_6band_pct"] != m_b["spectral_6band_pct"]:
        return False
    if m_a["structural_boundary_candidates_sec"] != m_b["structural_boundary_candidates_sec"]:
        return False
    if m_a["harmony"]["global_key_candidates"] != m_b["harmony"]["global_key_candidates"]:
        return False
    if m_a["low_end_forensics"] != m_b["low_end_forensics"]:
        return False
    bpms_a = [x["bpm"] for x in m_a["tempo"]["global_candidates"]]
    bpms_b = [x["bpm"] for x in m_b["tempo"]["global_candidates"]]
    return np.allclose(bpms_a, bpms_b, atol=0.05)


def run_cli_timed(py_bin: Path, script: Path, wav: Path, out_dir: Path, extra_args: list, env_root: Path) -> float:
    env = dict(os.environ)
    env["SEPLAB_HIP_ROOT"] = str(env_root)
    t0 = time.perf_counter()
    subprocess.run([str(py_bin), "-B", str(script), "--audio", str(wav), "--out", str(out_dir), *extra_args], env=env, check=True)
    return time.perf_counter() - t0



def _compare_snapshot(root: Path) -> dict:
    paths = [
        "src/seplab_rdna2_ops.py", "src/mcv_fast_pipeline.py",
        "mcv/analyze_track.py", "hip/librdna2_seplab.so",
        "src/msst-main/models/bs_roformer/bs_roformer.py",
        "src/msst-main/models/bs_roformer/mel_band_roformer.py",
    ]
    paths.extend(str(p.relative_to(root)) for p in sorted((root / "src").glob("seplab*.py")))
    paths.extend(str(p.relative_to(root)) for p in sorted((root / "hip").glob("seplab_hip_cpp*.so")))
    paths.extend(str(p.relative_to(root)) for p in sorted((root / "hip" / "tuning").glob("*.csv")))
    return {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths if (root / p).is_file()}


def _compare_env(root: Path, artifacts: Path) -> dict:
    cache = artifacts / "cache"
    for sub in ("numba", "matplotlib", "xdg", "torch", "miopen_db", "miopen_cache", "tmp"):
        (cache / sub).mkdir(parents=True, exist_ok=True)
    return dict(
        os.environ, SEPLAB_HIP_ROOT=str(root), PYTHONDONTWRITEBYTECODE="1",
        NUMBA_CACHE_DIR=str(cache / "numba"), MPLCONFIGDIR=str(cache / "matplotlib"),
        XDG_CACHE_HOME=str(cache / "xdg"), TORCH_HOME=str(cache / "torch"),
        MIOPEN_USER_DB_PATH=str(cache / "miopen_db"),
        MIOPEN_CUSTOM_CACHE_DIR=str(cache / "miopen_cache"), TMPDIR=str(cache / "tmp"),
    )


def _run_logged(command: list, root: Path, destination: Path, env: dict) -> float:
    destination.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    result = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True)
    sec = time.perf_counter() - t0
    (destination / "stdout.log").write_text(result.stdout)
    (destination / "stderr.log").write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(
            f"Isolated leg failed rc={result.returncode}: {command}\n"
            f"{result.stderr[-3000:]}\nLogs: {destination}"
        )
    return sec


def _array_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    assert reference.shape == candidate.shape, (reference.shape, candidate.shape)
    assert np.isfinite(reference).all() and np.isfinite(candidate).all()
    r = reference.astype(np.float64)
    delta = r - candidate.astype(np.float64)
    # Epsilon only defines a finite numeric lower bound when the error is exactly zero.
    snr = 10.0 * np.log10((np.sum(r * r) + 1e-30) / (np.sum(delta * delta) + 1e-30))
    return {
        "snr_db": float(snr), "max_abs_diff": float(np.max(np.abs(delta))),
        "bitwise_identical": bool(np.array_equal(reference, candidate)),
    }


def _logmel_cosine(reference: np.ndarray, candidate: np.ndarray, sr: int) -> float:
    import librosa
    def features(wav):
        mono = wav.mean(axis=1).astype(np.float32)
        mel = librosa.feature.melspectrogram(
            y=mono, sr=sr, n_fft=2048, hop_length=512, n_mels=128,
        )
        return librosa.power_to_db(mel, ref=1.0, top_db=None).astype(np.float64).ravel()
    a, b = features(reference), features(candidate)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def _pipeline_artifacts(directory: Path, duration: float) -> dict:
    figures = sorted((directory / "figures").glob("*.png"))
    slices = sorted((directory / "_work" / "slices").glob("*.mp3"))
    vocals = sorted((directory / "_work" / "vocals").glob("*.mp3"))
    expected_slices = len(np.arange(0, max(0.0, duration - 1.0), 28))
    expected_vocals = len(range(0, int(duration), 45))
    return {
        "figures": len(figures), "listening_mp3": len(slices), "vocal_mp3": len(vocals),
        "all_nonempty": all(path.stat().st_size > 0 for path in figures + slices + vocals),
        "counts_match": len(figures) == 3 and len(slices) == expected_slices and len(vocals) == expected_vocals,
    }


def run_v1_vs_v2_compare(v1_root: Path, sample_wav: Path, sections=None) -> dict:
    """Process-isolated A1(v1), B1(v2), B2(v2), A2(v1) for both studios' workloads.

    Every architecture leg constructs identical CPU-seeded weights and input in a
    fresh process. Pipeline legs each run a fresh CLI. Quality gates fail loudly;
    performance goals are recorded so a slow section does not hide later evidence.
    """
    sections = list(sections or ("chunks", "midside", "hip"))
    v1_root, v2_root = v1_root.resolve(), REPO.resolve()
    assert v1_root != v2_root, "A and B must use different roots"
    py_bin = v2_root / ".venv" / "bin" / "python"
    worker = v2_root / "bench" / "mcv_v2_worker.py"
    for root in (v1_root, v2_root):
        assert (root / "mcv" / "analyze_track.py").is_file()
        assert (root / "hip" / "librdna2_seplab.so").is_file()

    artifact_base = REPO / "results" / "v2_mcv_abba_artifacts"
    artifact_base.mkdir(parents=True, exist_ok=True)
    (artifact_base / ".gitignore").write_text("*\n")
    artifacts = artifact_base / f"run_{time.time_ns()}"
    artifacts.mkdir()
    report_path = REPO / "results" / "v1_vs_v2_mcv_abba.json"
    snapshots = {"v1": _compare_snapshot(v1_root), "v2": _compare_snapshot(v2_root)}
    identity = {
        "v1_root": str(v1_root), "v2_root": str(v2_root),
        "source_snapshots": snapshots,
        "worker_sha256": hashlib.sha256(worker.read_bytes()).hexdigest(),
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "track_sha256": hashlib.sha256(sample_wav.read_bytes()).hexdigest(),
        "execution_flags_sha256": hashlib.sha256(json.dumps({
            key: value for key, value in os.environ.items()
            if key != "SEPLAB_HIP_ROOT" and (
                key.startswith(("SEPLAB_", "MCV_", "PYTORCH_TUNABLEOP_", "ROCBLAS_"))
                or key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                           "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
            )
        }, sort_keys=True).encode()).hexdigest(),
    }
    report = {"schema_version": 2, "identity": identity, "sections": {}}
    if report_path.is_file():
        old = json.loads(report_path.read_text())
        if old.get("identity") == identity:
            report = old
        else:
            (artifacts / "previous_report.json").write_text(json.dumps(old, indent=2))
    report["last_requested_sections"] = sections
    report["run_artifact_dir"] = str(artifacts)
    report["leg_order"] = ["A1:v1", "B1:v2", "B2:v2", "A2:v1"]
    report["timing_policy"] = "fresh processes; architecture warmup then median of 3 synchronized forwards; pipeline warmed OS/JIT caches"
    roots = {"v1": v1_root, "v2": v2_root}
    order = (("A1", "v1"), ("B1", "v2"), ("B2", "v2"), ("A2", "v1"))

    def checkpoint():
        report["completed_sections"] = [key for key in ("chunks", "midside", "hip")
                                        if report["sections"].get(key, {}).get("complete")]
        report["all_sections_complete"] = len(report["completed_sections"]) == 3
        report["all_completed_quality_gates_pass"] = all(
            report["sections"][key].get("quality_pass", False) for key in report["completed_sections"]
        )
        temporary = report_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
        temporary.replace(report_path)

    def assert_sources_stable():
        assert _compare_snapshot(v1_root) == snapshots["v1"], "v1 sources or binary changed during ABBA"
        assert _compare_snapshot(v2_root) == snapshots["v2"], "v2 sources or binary changed during ABBA"

    checkpoint()
    if "chunks" in sections:
        chunk_section = {"architectures": {}, "complete": False}
        report["sections"]["chunks"] = chunk_section
        checkpoint()
        for architecture, target in (("bs_roformer_6stem_d384", 0.328), ("mel_band_roformer_d384", 0.215)):
            records = {}

            def chunk_leg(label, version, backend="hip"):
                root = roots[version]
                destination = artifacts / "chunks" / architecture / label
                env = _compare_env(root, artifact_base)
                _run_logged(
                    [str(py_bin), "-B", str(worker), "--root", str(root),
                     "--architecture", architecture, "--backend", backend, "--out", str(destination),
                     "--seed", "20261129", "--timed-runs", "3"],
                    root, destination, env,
                )
                leg = json.loads((destination / "leg.json").read_text())
                leg.update({"label": label, "version": version, "output_path": str(destination / "output.npy")})
                print(f"[MCV chunk {architecture}] {label} {version}: {leg['sec']:.6f}s, "
                      f"{leg['peak_vram_mib']:.1f} MiB, raw_nonfinite={leg['raw_nonfinite']}", flush=True)
                return leg

            for label, version in order:
                records[label] = chunk_leg(label, version)
            reference = chunk_leg("reference_fp16_sdpa", "v2", "fp16_sdpa")
            all_legs = list(records.values()) + [reference]
            input_identity = len({leg["input_sha256"] for leg in all_legs}) == 1
            weights_identity = len({leg["model_state_sha256"] for leg in all_legs}) == 1
            output = {label: np.load(leg["output_path"], mmap_mode="r") for label, leg in records.items()}
            ref_output = np.load(reference["output_path"], mmap_mode="r")
            pairs = [_array_metrics(output["A1"], output["B1"]), _array_metrics(output["A2"], output["B2"])]
            vs_reference = [_array_metrics(ref_output, output["B1"]), _array_metrics(ref_output, output["B2"])]
            repeat_v1 = _array_metrics(output["A1"], output["A2"])
            repeat_v2 = _array_metrics(output["B1"], output["B2"])
            repeat_v1["sha256_identical"] = records["A1"]["output_sha256"] == records["A2"]["output_sha256"]
            repeat_v2["sha256_identical"] = records["B1"]["output_sha256"] == records["B2"]["output_sha256"]
            v1_times = [records[key]["sec"] for key in ("A1", "A2")]
            v2_times = [records[key]["sec"] for key in ("B1", "B2")]
            v1_mean, v2_mean = statistics.mean(v1_times), statistics.mean(v2_times)
            v1_vram = max(records[key]["peak_vram_mib"] for key in ("A1", "A2"))
            v2_vram = max(records[key]["peak_vram_mib"] for key in ("B1", "B2"))
            quality = {
                "identical_seeded_inputs": input_identity,
                "identical_seeded_weights": weights_identity,
                "raw_nonfinite_zero": all(leg["raw_nonfinite"] == leg["warm_raw_nonfinite"] == leg["output_nonfinite"] == 0 for leg in all_legs),
                "raw_hooks_fired": all(leg["raw_forward_calls"] > 0 and leg["warm_raw_calls"] > 0 for leg in all_legs),
                "within_process_deterministic": all(leg["within_process_repeat_max_abs"] <= 1e-6 for leg in all_legs),
                "v1_process_repeat_deterministic": repeat_v1["max_abs_diff"] <= 1e-6,
                "v2_process_repeat_deterministic": repeat_v2["max_abs_diff"] <= 1e-6,
                "v2_snr_vs_v1_ge_57db": min(pair["snr_db"] for pair in pairs) >= 57.0,
                "v2_snr_vs_fp16_sdpa_ge_57db": min(pair["snr_db"] for pair in vs_reference) >= 57.0,
            }
            perf = {
                "v2_faster_than_v1": v2_mean < v1_mean,
                "v2_at_least_2pct_faster": v2_mean <= v1_mean * 0.98,
                "v2_latency_target_sec": target, "v2_latency_target_met": v2_mean < target,
                "v2_peak_vram_lower_than_v1": v2_vram < v1_vram,
            }
            if architecture == "bs_roformer_6stem_d384":
                perf.update({"v2_peak_vram_below_4319mib": v2_vram < 4319.0,
                             "v2_peak_vram_below_2600mib": v2_vram < 2600.0})
            result = {
                "legs": records, "fp16_sdpa_reference": reference,
                "v1_abba_sec": v1_times, "v2_abba_sec": v2_times,
                "v1_mean_sec": v1_mean, "v2_mean_sec": v2_mean, "speedup_v2_over_v1": v1_mean / v2_mean,
                "v1_peak_vram_mib": v1_vram, "v2_peak_vram_mib": v2_vram,
                "v1_vs_v2_pairs": pairs, "fp16_sdpa_vs_v2_pairs": vs_reference,
                "repeat_v1": repeat_v1, "repeat_v2": repeat_v2,
                "quality_gates": quality, "quality_pass": all(quality.values()), "performance_goals": perf,
            }
            chunk_section["architectures"][architecture] = result
            assert_sources_stable()
            checkpoint()
            assert result["quality_pass"], f"{architecture} numeric/finite/repeat gate failed: {quality}"
        chunk_section["quality_pass"] = all(item["quality_pass"] for item in chunk_section["architectures"].values())
        chunk_section["complete"] = True
        checkpoint()

    core_fields = ("duration_sec", "sample_rate", "loudness", "stereo_overall", "tempo",
                   "harmony", "low_end_forensics", "spectral_6band_pct", "structural_boundary_candidates_sec")
    runtime_awake_token = None
    for mode in ("midside", "hip"):
        if mode not in sections:
            continue
        result = {"complete": False, "legs": {}}
        report["sections"][mode] = result
        checkpoint()

        def pipeline_leg(label, version):
            root = roots[version]
            destination = artifacts / mode / label
            elapsed = _run_logged(
                [str(py_bin), "-B", str(root / "mcv" / "analyze_track.py"),
                 "--audio", str(sample_wav), "--out", str(destination), "--vocal-mode", mode],
                root, destination, _compare_env(root, artifact_base),
            )
            metrics = json.loads((destination / "dsp_metrics.json").read_text())
            counts = _pipeline_artifacts(destination, metrics["duration_sec"])
            vocal = metrics.get("vocal_forensics", {})
            entry = {
                "label": label, "version": version, "sec": elapsed,
                "metrics_path": str(destination / "dsp_metrics.json"), "artifact_counts": counts,
                "vocal_forensics": vocal,
                "raw_nonfinite_available": "raw_nonfinite" in vocal,
                "raw_nonfinite": vocal.get("raw_nonfinite"), "raw_forward_calls": vocal.get("raw_forward_calls"),
                "peak_vram_mib": vocal.get("peak_vram_mib"),
            }
            if mode == "hip":
                vocal_path = destination / "_work" / "vocal_hip.wav"
                inst_path = destination / "_work" / "inst_hip.wav"
                voc, sr = sf.read(str(vocal_path), dtype="float32")
                inst, sr_inst = sf.read(str(inst_path), dtype="float32")
                assert sr == sr_inst == metrics["sample_rate"]
                entry.update({
                    "vocal_path": str(vocal_path), "inst_path": str(inst_path),
                    "vocal_sha256": hashlib.sha256(voc.tobytes()).hexdigest(),
                    "inst_sha256": hashlib.sha256(inst.tobytes()).hexdigest(),
                    "output_nonfinite": int((~np.isfinite(voc)).sum() + (~np.isfinite(inst)).sum()),
                    "harmony_inst_only_present": "harmony_inst_only" in metrics,
                })
            print(f"[MCV {mode}] {label} {version}: {elapsed:.4f}s, "
                  f"backend={vocal.get('backend')}, artifacts={counts}", flush=True)
            return entry, metrics

        if mode == "hip" and runtime_awake_token is None:
            from mcv_fast_pipeline import check_rdna2_idle_sysfs
            before_ok, before_info = check_rdna2_idle_sysfs()
            if not before_ok:
                raise RuntimeError(f"GPU is not idle before HIP pipeline comparison: {before_info}")
            # v1's unchanged gate cannot read amdgpu utilization while runtime-suspended.
            # Hold only an empty parent runtime context, equally for both timed arms,
            # to make the real utilization sensor readable. No model lives here.
            runtime_awake_token = torch.zeros(1, device="cuda", dtype=torch.float32)
            torch.cuda.synchronize()
            after_ok, after_info = check_rdna2_idle_sysfs()
            for _ in range(5):
                if after_ok and after_info.get("gpu_busy_source") == "gpu_busy_percent":
                    break
                time.sleep(0.05)
                after_ok, after_info = check_rdna2_idle_sysfs()
            report["pipeline_runtime_awake_guard"] = {
                "no_model_resident": True, "outside_timed_windows": True,
                "parent_allocated_bytes": torch.cuda.memory_allocated(),
                "parent_reserved_bytes": torch.cuda.memory_reserved(),
                "before": before_info, "after": after_info,
            }
            checkpoint()
            assert after_ok and after_info.get("gpu_busy_source") == "gpu_busy_percent", (
                "Real utilization telemetry must be readable and idle before v1/v2 legs", after_info)
        # Warm each entire CLI equally before the timed symmetric four-process sequence.
        result["warmups"] = {}
        for version in ("v1", "v2"):
            entry, _ = pipeline_leg(f"warm_{version}", version)
            result["warmups"][version] = entry
        metrics_by_leg = {}
        for label, version in order:
            entry, metrics = pipeline_leg(label, version)
            result["legs"][label] = entry
            metrics_by_leg[label] = metrics
        legs = result["legs"]
        v1_times, v2_times = [legs[k]["sec"] for k in ("A1", "A2")], [legs[k]["sec"] for k in ("B1", "B2")]
        v1_mean, v2_mean = statistics.mean(v1_times), statistics.mean(v2_times)
        exact_parity = {field: all(metrics_by_leg[label][field] == metrics_by_leg["A1"][field]
                                  for label in ("B1", "B2", "A2")) for field in core_fields}
        legacy_parity = all(verify_dsp_core_parity(metrics_by_leg["A1"], metrics_by_leg[label])
                            for label in ("B1", "B2", "A2"))
        quality = {
            "dsp_core_metrics_parity": bool(legacy_parity),
            "strict_all_core_fields_equal": all(exact_parity.values()),
            "all_expected_artifacts_present": all(leg["artifact_counts"]["counts_match"] and leg["artifact_counts"]["all_nonempty"]
                                                 for leg in list(legs.values()) + list(result["warmups"].values())),
        }
        result.update({
            "v1_abba_sec": v1_times, "v2_abba_sec": v2_times,
            "v1_mean_sec": v1_mean, "v2_mean_sec": v2_mean, "speedup_v2_over_v1": v1_mean / v2_mean,
            "strict_core_parity_by_field": exact_parity, f"dsp_core_metrics_parity_{mode}": bool(legacy_parity),
            "performance_goals": {
                "v2_faster_than_v1": v2_mean < v1_mean,
                "v2_at_least_2pct_faster": v2_mean <= v1_mean * 0.98,
                "v2_latency_target_sec": 31.0 if mode == "hip" else 12.5,
                "v2_latency_target_met": v2_mean <= (31.0 if mode == "hip" else 12.5),
            },
        })
        if mode == "hip":
            vocals = {label: sf.read(leg["vocal_path"], dtype="float32")[0] for label, leg in legs.items()}
            sample_rate = metrics_by_leg["A1"]["sample_rate"]
            pairs = [_array_metrics(vocals["A1"], vocals["B1"]), _array_metrics(vocals["A2"], vocals["B2"])]
            mel_cos = [_logmel_cosine(vocals["A1"], vocals["B1"], sample_rate),
                       _logmel_cosine(vocals["A2"], vocals["B2"], sample_rate)]
            repeat_v1, repeat_v2 = _array_metrics(vocals["A1"], vocals["A2"]), _array_metrics(vocals["B1"], vocals["B2"])
            repeat_v1["sha256_identical"] = legs["A1"]["vocal_sha256"] == legs["A2"]["vocal_sha256"]
            repeat_v2["sha256_identical"] = legs["B1"]["vocal_sha256"] == legs["B2"]["vocal_sha256"]
            result.update({"v1_vs_v2_vocal_pairs": pairs, "v1_vs_v2_logmel_cosine": mel_cos,
                           "repeat_v1": repeat_v1, "repeat_v2": repeat_v2,
                           "v1_peak_vram_mib": max(legs[k]["peak_vram_mib"] for k in ("A1", "A2")),
                           "v2_peak_vram_mib": max(legs[k]["peak_vram_mib"] for k in ("B1", "B2")),
                           "v1_raw_finite_note": "v1 does not expose a pre-demix hook; missing values remain null, not assumed zero"})
            candidate_legs = [legs[k] for k in ("B1", "B2")] + [result["warmups"]["v2"]]
            quality.update({
                "hip_backend_used_all_legs": all(leg["vocal_forensics"].get("backend", "").startswith("seplab_hip_")
                                               for leg in list(legs.values()) + list(result["warmups"].values())),
                "v2_raw_nonfinite_zero": all(leg["raw_nonfinite_available"] and leg["raw_nonfinite"] == 0
                                            and (leg["raw_forward_calls"] or 0) > 0 for leg in candidate_legs),
                "saved_waveforms_finite": all(leg["output_nonfinite"] == 0 for leg in legs.values()),
                "instrumental_harmony_present": all(leg["harmony_inst_only_present"] for leg in legs.values()),
                "v1_repeat_deterministic": repeat_v1["max_abs_diff"] <= 1e-6,
                "v2_repeat_deterministic": repeat_v2["max_abs_diff"] <= 1e-6,
                "fullsong_snr_ge_65db": min(pair["snr_db"] for pair in pairs) >= 65.0,
                "fullsong_logmel_cos_ge_0_9998": min(mel_cos) >= 0.9998,
            })
        result["quality_gates"] = quality
        result["quality_pass"] = all(quality.values())
        result["complete"] = True
        assert_sources_stable()
        checkpoint()
        assert result["quality_pass"], f"MCV {mode} numeric/parity/finite/repeat gate failed: {quality}"

    checkpoint()
    print(f"Saved process-isolated MCV comparison -> {report_path}", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare-root", help="Optional v1 worktree path to run process-isolated v1->v2->v2->v1 ABBA")
    ap.add_argument("--sections", nargs="+", choices=("chunks", "midside", "hip"),
                    default=["chunks", "midside", "hip"], help="Subset of compare-root sections for diagnostics")
    args = ap.parse_args()

    sample_wav = Path(os.environ.get("SEPLAB_MCV_WAV", str(REPO / "data" / "track_314s.wav")))
    if not sample_wav.exists():
        sample_wav = REPO / "data" / os.environ.get("SEPLAB_FULLSONG_WAV_NAME", "test_song_226s_44k.wav")

    if args.compare_root:
        cmp_res = run_v1_vs_v2_compare(Path(args.compare_root).resolve(), sample_wav, args.sections)
        compact = {}
        for section, result in cmp_res["sections"].items():
            if section == "chunks":
                compact[section] = {
                    name: {key: item[key] for key in ("v1_mean_sec", "v2_mean_sec", "speedup_v2_over_v1",
                                                       "v2_peak_vram_mib", "quality_pass", "performance_goals")}
                    for name, item in result.get("architectures", {}).items()
                }
            else:
                compact[section] = {key: result[key] for key in ("v1_mean_sec", "v2_mean_sec",
                                                                 "speedup_v2_over_v1", "quality_pass",
                                                                 "performance_goals") if key in result}
        print("v1 vs v2 MCV ABBA summary:", json.dumps(compact, indent=2))
        return

    torch.manual_seed(20261129)
    dev = torch.device("cuda:0")
    lib_sha = hashlib.sha256((REPO / "hip" / "librdna2_seplab.so").read_bytes()).hexdigest()
    results = {"librdna2_seplab_sha256": lib_sha, "mcv_v2_stage1_synthetic_chunk_abba": {}, "mcv_v1_analyze_track_abba": {}}

    print("=== [1/2] MCV v2 Stage-1 Synthetic 11s Chunk Isolated ABBA (vs FP16 PyTorch SDPA) ===")
    chunk_wav = torch.randn(1, 2, 485100, device=dev, dtype=torch.float32) * 0.25

    res_6stem = timed_isolated_chunk_abba(
        lambda: BSRoformer(dim=384, depth=8, stereo=True, num_stems=6, time_transformer_depth=1, freq_transformer_depth=1, flash_attn=True),
        chunk_wav,
    )
    print("  6-Stem BS-Roformer (D=384, depth=8, stems=6):", res_6stem)
    assert res_6stem["snr_db_vs_fp16_sdpa"] >= 57.0 and res_6stem["repeat_sha256_identical"] is True

    res_melband = timed_isolated_chunk_abba(
        lambda: MelBandRoformer(dim=384, depth=6, stereo=True, num_stems=1, num_bands=60, time_transformer_depth=1, freq_transformer_depth=1, flash_attn=True),
        chunk_wav,
    )
    print("  Mel-Band Roformer (D=384, depth=6, bands=60, stems=1):", res_melband)
    assert res_melband["snr_db_vs_fp16_sdpa"] >= 57.0 and res_melband["repeat_sha256_identical"] is True

    results["mcv_v2_stage1_synthetic_chunk_abba"]["bs_roformer_6stem_d384"] = res_6stem
    results["mcv_v2_stage1_synthetic_chunk_abba"]["mel_band_roformer_d384"] = res_melband
    del chunk_wav
    torch.cuda.empty_cache()

    print("\n=== [2/2] MCV v1 In-Repo `mcv/analyze_track.py` Warmed Symmetric ABBA (Track 036) ===")
    orig_script = VAULT_ROOT / "scripts" / "analyze_track.py"
    fast_script = REPO / "mcv" / "analyze_track.py"
    assert orig_script.is_file() and fast_script.is_file()
    assert orig_script.resolve() != fast_script.resolve(), "Baseline and candidate scripts must be distinct files!"
    py_bin = REPO / ".venv" / "bin" / "python"

    with tempfile.TemporaryDirectory(prefix="mcv_abba_") as tmpd:
        tr = Path(tmpd)
        # Warmup page cache, librosa/numba JIT, and ROCm HIP allocator equally before timing!
        _ = run_cli_timed(py_bin, orig_script, sample_wav, tr / "warm_orig", ["--skip-slices"], REPO)
        _ = run_cli_timed(py_bin, fast_script, sample_wav, tr / "warm_hip", ["--vocal-mode", "hip"], REPO)

        # Symmetric ABBA: Orig_1 -> FastMidSide_1 -> FastMidSide_2 -> Orig_2
        t_o1 = run_cli_timed(py_bin, orig_script, sample_wav, tr / "o1", [], REPO)
        t_fm1 = run_cli_timed(py_bin, fast_script, sample_wav, tr / "fm1", ["--vocal-mode", "midside"], REPO)
        t_fm2 = run_cli_timed(py_bin, fast_script, sample_wav, tr / "fm2", ["--vocal-mode", "midside"], REPO)
        t_o2 = run_cli_timed(py_bin, orig_script, sample_wav, tr / "o2", [], REPO)

        # Two warmed HIP E2E runs on the exact same in-repo `mcv/analyze_track.py`
        t_fh1 = run_cli_timed(py_bin, fast_script, sample_wav, tr / "fh1", ["--vocal-mode", "hip"], REPO)
        t_fh2 = run_cli_timed(py_bin, fast_script, sample_wav, tr / "fh2", ["--vocal-mode", "hip"], REPO)

        m_orig = json.loads((tr / "o1" / "dsp_metrics.json").read_text())
        m_fcpu = json.loads((tr / "fm1" / "dsp_metrics.json").read_text())
        m_fhip = json.loads((tr / "fh1" / "dsp_metrics.json").read_text())

        core_parity_midside = verify_dsp_core_parity(m_orig, m_fcpu)
        core_parity_hip = verify_dsp_core_parity(m_orig, m_fhip)
        assert core_parity_midside and core_parity_hip, "Core DSP metric parity check failed!"
        assert "harmony_inst_only" in m_fhip and "vocal_forensics" in m_fhip

        orig_mean = statistics.mean([t_o1, t_o2])
        fcpu_mean = statistics.mean([t_fm1, t_fm2])
        fhip_mean = statistics.mean([t_fh1, t_fh2])

        results["mcv_v1_analyze_track_abba"] = {
            "track_duration_sec": m_orig["duration_sec"],
            "abba_orig_midside_sec": [round(t_o1, 3), round(t_o2, 3)],
            "abba_fast_midside_sec": [round(t_fm1, 3), round(t_fm2, 3)],
            "orig_midside_mean_sec": round(orig_mean, 3),
            "fast_midside_mean_sec": round(fcpu_mean, 3),
            "fast_midside_speedup_vs_orig": round(orig_mean / fcpu_mean, 3),
            "fast_hip_pope_runs_sec": [round(t_fh1, 3), round(t_fh2, 3)],
            "fast_hip_pope_mean_sec": round(fhip_mean, 3),
            "hip_net_delta_vs_fast_midside_sec": round(fhip_mean - fcpu_mean, 3),
            "hip_vocal_inference_sec": m_fhip["vocal_forensics"]["inference_elapsed_sec"],
            "hip_vocal_stage_wall_sec": m_fhip["vocal_forensics"]["total_stage_wall_sec"],
            "hip_vocal_peak_vram_mib": m_fhip["vocal_forensics"]["peak_vram_mib"],
            "dsp_core_metrics_parity_midside": core_parity_midside,
            "dsp_core_metrics_parity_hip": core_parity_hip,
            "full_mix_top_key": m_fhip["harmony"]["global_key_candidates"][0],
            "residual_inst_top_key": m_fhip["harmony_inst_only"]["global_key_candidates"][0],
        }
        print("  MCV v1 ABBA summary:", json.dumps(results["mcv_v1_analyze_track_abba"], indent=2))

    out_path = REPO / "results" / "mcv_integration_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved MCV benchmark -> {out_path}")


if __name__ == "__main__":
    main()
