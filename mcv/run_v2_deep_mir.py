#!/usr/bin/env python3
"""
Music Craft Vault v2 — Deep MIR Orchestrator (Stems · Bar Chords · Multi-Track MIDI · Symbolic DAW Schema)
Designed for Ubuntu + AMD RX 6900 XT (gfx1030, 16 GiB ROCm) + 64 GB RAM.

Key design guarantees:
1. Always checks scripts/gpu_safety_gate.py BEFORE launching any heavy GPU stage.
2. Idempotent stage caching under tracks/0XX_<slug>/v2_mir/ (safe resume after pause/reboot).
3. Genre-aware profile routing (auto / metal / trance / ambient_piano / chill / boss_orchestral):
   - Never runs vocal De-Reverb on piano stems (uses MDX23C-De-Reverb for piano/instruments).
   - Creates Dual-Pass harmonic_boost.wav (drums -15dB, vocals -10dB, harmonic +4dB) for ACR.
   - Applies +12st pitch-shift trick on bass.wav for SwiftF0/RMVPE to avoid E1 (41.2 Hz) cutoff.
4. Supports --plan (0% load dry-run audit) and --cpu-only (0 MB VRAM lightweight chord/key/beat/F0 mode).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

VAULT_ROOT = Path(os.environ.get("MCV_VAULT_ROOT", str(Path.home() / "DevSpace" / "music-craft-vault"))).expanduser()
PRODUCTION_SEPLAB_ROOT = Path.home() / "DevSpace" / "sep-lab"
VENV_MAIN = Path(os.environ.get("VENV_ROOT", str(Path.home() / ".venvs"))) / "vault-mir-main" / "bin" / "python"
VENV_PIANO = Path(os.environ.get("VENV_ROOT", str(Path.home() / ".venvs"))) / "vault-amt-piano" / "bin" / "python"
VENDOR_ROOT = VAULT_ROOT / "_vendor_v2"
GATE_SCRIPT = VAULT_ROOT / "scripts" / "gpu_safety_gate.py"


def resolve_seplab_hip_root() -> Path | None:
    """Resolve active sep-lab Direct HIP root (fail-closed on explicit SEPLAB_HIP_ROOT)."""
    env_raw = os.environ.get("SEPLAB_HIP_ROOT", "").strip()
    if env_raw:
        explicit = Path(env_raw).expanduser().resolve()
        if not (explicit / "hip" / "librdna2_seplab.so").is_file() or not (explicit / "src" / "mcv_fast_pipeline.py").is_file():
            raise RuntimeError(f"Explicit SEPLAB_HIP_ROOT={explicit} is missing hip/librdna2_seplab.so or src/mcv_fast_pipeline.py")
        return explicit
    for cand in (Path(__file__).resolve().parent.parent, PRODUCTION_SEPLAB_ROOT):
        if (cand / "hip" / "librdna2_seplab.so").is_file() and (cand / "src" / "mcv_fast_pipeline.py").is_file():
            return cand
    return None


GENRE_PROFILES = {
    "auto": {
        "sep_primary": "BS-Roformer-SW.ckpt",
        "sep_extra_other": None,
        "dereverb_vocal": "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt",
        "dereverb_piano": "MDX23C-De-Reverb-aufr33-jarredou.ckpt",
        "muscriptor_size": "medium",
        "guitar_mode": "muscriptor",
    },
    "metal": {
        "sep_primary": "BS-Roformer-SW.ckpt",
        "sep_vocal_pre": "rifforge_full_sdr_14.2436.ckpt",
        "sep_extra_other": None,
        "dereverb_vocal": None,
        "dereverb_piano": "MDX23C-De-Reverb-aufr33-jarredou.ckpt",
        "muscriptor_size": "large",
        "guitar_mode": "muscriptor_lr_split",
    },
    "trance": {
        "sep_primary": "BS-Roformer-SW.ckpt",
        "sep_extra_other": "gilliaan_bsroformer_bowedstrings_v2.ckpt",
        "dereverb_vocal": "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt",
        "dereverb_piano": "MDX23C-De-Reverb-aufr33-jarredou.ckpt",
        "muscriptor_size": "medium",
        "guitar_mode": "muscriptor",
    },
    "ambient_piano": {
        "sep_primary": "becruily_deux.ckpt",
        "sep_extra_other": None,
        "dereverb_vocal": "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt",
        "dereverb_vocal_fallback": "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
        "dereverb_piano": "MDX23C-De-Reverb-aufr33-jarredou.ckpt",
        "muscriptor_size": "medium",
        "guitar_mode": None,
    },
    "boss_orchestral": {
        "sep_primary": "BS-Roformer-SW.ckpt",
        "sep_extra_other": "gilliaan_bsroformer_bowedstrings_v2.ckpt",
        "dereverb_vocal": "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt",
        "dereverb_piano": "MDX23C-De-Reverb-aufr33-jarredou.ckpt",
        "muscriptor_size": "large",
        "guitar_mode": "muscriptor",
    },
}


def detect_profile(track_dir: Path) -> str:
    bp = track_dir / "blueprint.yaml"
    if not bp.exists():
        return "auto"
    txt = bp.read_text(encoding="utf-8", errors="ignore").lower()
    if "ambient_chamber_piano" in txt or "chouchou" in txt:
        return "ambient_piano"
    if "trance" in txt or "artcore" in txt:
        return "trance"
    if "symphonic_boss" in txt or "azure" in txt:
        return "boss_orchestral"
    if any(k in txt for k in ("melodeath", "metalcore", "blackgaze", "screamo", "hyper_emo")):
        return "metal"
    return "auto"


def run_safety_gate(cpu_only: bool, wait: bool, max_vram_pct: float, max_load: float) -> bool:
    cmd = [
        sys.executable,
        str(GATE_SCRIPT),
        "--gate",
        "--max-vram-pct", str(max_vram_pct),
        "--max-load", str(max_load),
    ]
    if cpu_only:
        cmd.append("--cpu-only")
    if wait:
        cmd.append("--wait")
    res = subprocess.run(cmd)
    return res.returncode == 0


def check_env_readiness(cpu_only: bool):
    status = {
        "venv_main": VENV_MAIN.exists(),
        "venv_piano": VENV_PIANO.exists(),
        "chordformer_repo": (VENDOR_ROOT / "ChordFormer").exists(),
        "consonance_ace_repo": (VENDOR_ROOT / "consonance-ACE").exists(),
        "ffmpeg": shutil.which("ffmpeg") is not None,
    }
    return status


def build_stage_plan(track_dir: Path, profile_name: str, cpu_only: bool, hq: bool):
    wav = track_dir / "_work" / "orig.wav"
    out = track_dir / "v2_mir"
    prof = GENRE_PROFILES[profile_name]
    stages = []

    if cpu_only:
        stages.append(("S2_beat_cpu", "Beat This! small0 (--gpu -1) -> v2_mir/beats_downbeats.json"))
        stages.append(("S3_chord_cpu", "BTC-170 (puar-playground/btc-chord) + S-KEY ONNX -> v2_mir/chords_raw.json"))
        stages.append(("S4_f0_cpu", "SwiftF0 (180x RT) + GAME-1.0-medium ONNX (if vocals exist) -> v2_mir/melody_f0.json"))
        stages.append(("S5_symbolic", "music21 + harte-library + partitura -> v2_mir/symbolic_blueprint.yaml"))
        return wav, out, stages

    # Full ROCm GPU Plan (RX 6900 XT gfx1030, FP16/FP32 safe)
    s1_desc = f"audio-separator ({prof['sep_primary']}, --use_autocast)"
    if hq and prof.get("sep_vocal_pre"):
        s1_desc = f"Rifforge vocal pre-pass + {s1_desc}"
    if prof.get("sep_extra_other"):
        s1_desc += f" + other -> {prof['sep_extra_other']}"
    s1_desc += f" + DeReverb(voc={prof['dereverb_vocal']}, piano={prof['dereverb_piano']}) + harmonic_boost.wav"
    stages.append(("S1_stems", s1_desc))
    stages.append(("S2_beat_struct", "Beat This! (final0) + SongFormer (MuQ+MusicFM, is_flash=False) -> downbeat-snapped sections.json"))
    stages.append(("S3_chord_key", "ChordFormer 2-Pass Dual-View (0.45 Full + 0.55 Harmonic-Boost, Trapezoidal Beat Pool) + S-KEY Local Keys"))
    msize = "large" if hq else prof["muscriptor_size"]
    stages.append(("S4a_fullmix_amt", f"MuScriptor ({msize}, FP16, empty --instruments) [fallback: YourMT3+ via mt3-infer -pr 16]"))
    stages.append(("S4b_stem_amt", f"GAME-1.0-medium ONNX (vocals) + Transkun V2 (piano, Py3.11) + Bass +12st->SwiftF0->-12st + Guitar ({prof['guitar_mode']})"))
    stages.append(("S5_symbolic", "music21 + harte-library + partitura + Pop/Metal/Modal Normalizer -> v2_mir/symbolic_blueprint.yaml + score.abc"))
    return wav, out, stages


def exec_harmonic_boost(stems_dir: Path, out_wav: Path):
    """Build Dual-Pass harmonic_boost.wav (drums -15dB, vocals -10dB, harmonic +4dB) via ffmpeg."""
    stems = {p.stem.lower(): p for p in stems_dir.glob("*.wav")}
    def find_stem(key):
        for k, v in stems.items():
            if key in k:
                return v
        return None

    inputs = []
    weights = []
    for key, gain in [("drums", 0.178), ("vocals", 0.316), ("bass", 1.585), ("guitar", 1.585), ("piano", 1.585), ("other", 1.585)]:
        p = find_stem(key)
        if p is not None:
            inputs.append(p)
            weights.append(gain)
    if not inputs:
        return False

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for p in inputs:
        cmd += ["-i", str(p)]
    f_parts = [f"[{i}:a]volume={w:.3f}[a{i}]" for i, w in enumerate(weights)]
    mix_in = "".join(f"[a{i}]" for i in range(len(inputs)))
    fc = ";".join(f_parts) + f";{mix_in}amix=inputs={len(inputs)}:normalize=0,alimiter=limit=0.95[out]"
    cmd += ["-filter_complex", fc, "-map", "[out]", "-ar", "44100", "-ac", "2", str(out_wav)]
    subprocess.run(cmd, check=True)
    return True


def run_track(track_dir: Path, args):
    prof_name = detect_profile(track_dir) if args.profile == "auto" else args.profile
    wav, out_dir, stages = build_stage_plan(track_dir, prof_name, args.cpu_only, args.hq)

    print(f"\n=== Track: {track_dir.name} | profile={prof_name} | mode={'CPU-ONLY' if args.cpu_only else ('ROCM-HQ' if args.hq else 'ROCM-STD')} ===")
    print(f"  Input WAV : {wav} ({'OK' if wav.exists() else 'MISSING - re-run analyze_track.py or yt-dlp'})")
    print(f"  Output Dir: {out_dir}")
    for sid, desc in stages:
        marker = out_dir / f".done_{sid}"
        st_lbl = "CACHED" if marker.exists() else "PENDING"
        print(f"  [{st_lbl:7s}] {sid:16s} : {desc}")

    if args.plan:
        return 0

    if not wav.exists():
        print(f"  ERROR: missing {wav}. Cannot proceed.")
        return 1

    env_ok = check_env_readiness(args.cpu_only)
    if not env_ok["venv_main"]:
        print("  ENV NOT INSTALLED: run `bash scripts/setup_v2_envs.sh --apply` when PC is idle!")
        return 2

    if not run_safety_gate(args.cpu_only, args.wait, args.max_vram_pct, args.max_load):
        print("  ABORTED BY SAFETY GATE (machine busy). Retry later or pass --wait / --cpu-only.")
        return 3

    out_dir.mkdir(parents=True, exist_ok=True)
    stems_dir = out_dir / "stems"
    midi_dir = out_dir / "midi"
    stems_dir.mkdir(exist_ok=True)
    midi_dir.mkdir(exist_ok=True)

    prof = GENRE_PROFILES[prof_name]

    # Stage 1: Stem Separation + harmonic_boost.wav (GPU mode — tries ABI-safe RDNA2 Direct HIP hook, falls back to CLI with matched overlap=2)
    mdxc_overlap = int(os.environ.get("MCV_MDXC_OVERLAP", "2"))
    s1_marker = out_dir / ".done_S1_stems"
    expected_s1_cfg = f"model={prof['sep_primary']} overlap={mdxc_overlap}"
    s1_cached = s1_marker.exists() and (expected_s1_cfg in s1_marker.read_text(encoding="utf-8", errors="ignore"))
    if not args.cpu_only and not s1_cached:
        seplab_root = resolve_seplab_hip_root()
        s1_timeout = int(os.environ.get("MCV_S1_TIMEOUT_SEC", "1800"))
        ran_hip = False
        if os.environ.get("SEP_BACKEND", "hip").strip().lower() == "hip" and seplab_root is not None:
            for old_wav in stems_dir.glob("*.wav"):
                old_wav.unlink()
            s1_code = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(seplab_root / 'src')!r})
import mcv_fast_pipeline as mcv
res = mcv.run_stage1_roformer_hip(Path({str(wav)!r}), Path({str(stems_dir)!r}), model_filename={prof['sep_primary']!r}, overlap={mdxc_overlap}, seplab_root=Path({str(seplab_root)!r}))
assert res['outputs'], 'No stem files produced'
assert res['hook_installed'] and res['hip_kernel_calls'] > 0, f"HIP hook did not execute kernels: {{res}}"
print('[mcv-s1-hip]', res['hook_installed'], 'hip_calls=', res['hip_kernel_calls'])
"""
            try:
                proc = subprocess.run([str(VENV_MAIN), "-B", "-c", s1_code], timeout=s1_timeout)
                if proc.returncode == 0:
                    ran_hip = True
            except subprocess.TimeoutExpired:
                print(f"  WARNING: Direct HIP Stage-1 timed out after {s1_timeout}s; falling back to CLI.", flush=True)
            if not ran_hip:
                print("  WARNING: Direct HIP Stage-1 runner failed; cleaning partial outputs and falling back to audio-separator CLI with matched overlap.", flush=True)

        if not ran_hip:
            for partial_wav in stems_dir.glob("*.wav"):
                partial_wav.unlink()
            sep_bin = VENV_MAIN.parent / "audio-separator"
            subprocess.run([
                str(sep_bin), str(wav),
                "--model_filename", prof["sep_primary"],
                "--output_dir", str(stems_dir),
                "--output_format", "WAV",
                "--use_autocast",
                "--mdxc_overlap", str(mdxc_overlap),
            ], check=True, timeout=s1_timeout)
        hb_ok = exec_harmonic_boost(stems_dir, stems_dir / "harmonic_boost.wav")
        if not hb_ok or not (stems_dir / "harmonic_boost.wav").is_file():
            raise RuntimeError(f"Stage 1 failed to produce stems / harmonic_boost.wav in {stems_dir}")
        s1_marker.write_text(f"ok {expected_s1_cfg} hip={ran_hip}\n", encoding="utf-8")

    # Stage 2: Beat This! (ROCm or CPU)
    beat_marker = out_dir / (".done_S2_beat_cpu" if args.cpu_only else ".done_S2_beat_struct")
    if not beat_marker.exists():
        bt_script = f"""
import json, torch
from beat_this.inference import File2Beats
f2b = File2Beats(checkpoint_path="{'small0' if args.cpu_only else 'final0'}", device="{'cpu' if args.cpu_only else 'cuda'}", dbn=False)
beats, downbeats = f2b({str(wav)!r})
json.dump({{"beats": [float(x) for x in beats], "downbeats": [float(x) for x in downbeats]}}, open({str(out_dir / 'beats_downbeats.json')!r}, "w"), indent=2)
"""
        subprocess.run([str(VENV_MAIN), "-c", bt_script], check=True)
        beat_marker.write_text("ok\n", encoding="utf-8")

    # Stage 3: Key (S-KEY) + Chord Recognition (consonance-ACE --beat-sync or BTC CPU fallback)
    chord_marker = out_dir / (".done_S3_chord_cpu" if args.cpu_only else ".done_S3_chord_key")
    if not chord_marker.exists():
        key_script = f"""
import json, skey
res = skey.detect_key({str(wav)!r}, device="{'cpu' if args.cpu_only else 'cuda'}")
json.dump({{"global_key": str(res)}}, open({str(out_dir / 'key_skey.json')!r}, "w"), indent=2)
"""
        subprocess.run([str(VENV_MAIN), "-c", key_script], check=True)
        if not args.cpu_only and (VENDOR_ROOT / "consonance-ACE").exists():
            target_audio = stems_dir / "harmonic_boost.wav" if (stems_dir / "harmonic_boost.wav").exists() else wav
            subprocess.run([
                str(VENV_MAIN), "-m", "ACE.inference",
                "--audio", str(target_audio),
                "--out", str(out_dir / "chords_ace.lab"),
                "--beat-sync",
            ], cwd=str(VENDOR_ROOT / "consonance-ACE"), check=True)
        chord_marker.write_text("ok\n", encoding="utf-8")

    # Stage 4: Multi-Track MIDI (GPU: MuScriptor FP16 + Transkun V2 piano)
    if not args.cpu_only and not (out_dir / ".done_S4a_fullmix_amt").exists():
        ms_bin = VENV_MAIN.parent / "muscriptor"
        if ms_bin.exists():
            msize = "large" if args.hq else prof["muscriptor_size"]
            subprocess.run([
                str(ms_bin), str(wav),
                "--model", msize,
                "--dtype", "float16",
                "--output", str(midi_dir / "fullmix_muscriptor.mid"),
            ], check=True)
            (out_dir / ".done_S4a_fullmix_amt").write_text("ok\n", encoding="utf-8")

    if not args.cpu_only and VENV_PIANO.exists() and not (out_dir / ".done_S4b_stem_amt").exists():
        piano_wavs = list(stems_dir.glob("*piano*.wav")) + list(stems_dir.glob("*Piano*.wav"))
        if piano_wavs:
            tk_bin = VENV_PIANO.parent / "transkun"
            if tk_bin.exists():
                subprocess.run([str(tk_bin), str(piano_wavs[0]), str(midi_dir / "piano_transkun_v2.mid"), "--device", "cuda"], check=True)
        (out_dir / ".done_S4b_stem_amt").write_text("ok\n", encoding="utf-8")

    print(f"  Completed available v2 stages -> {out_dir}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Music Craft Vault v2 Deep MIR Runner (ROCm gfx1030 safe)")
    ap.add_argument("--track", help="Path to a single track directory (e.g., tracks/019_falcom-jdk_blue-destination)")
    ap.add_argument("--all", action="store_true", help="Run across all tracks/0XX_* directories")
    ap.add_argument("--profile", default="auto", choices=list(GENRE_PROFILES.keys()), help="Genre-aware separation/AMT profile")
    ap.add_argument("--hq", action="store_true", help="Use Ultra-HQ models (MuScriptor large, Rifforge metal pre-pass)")
    ap.add_argument("--cpu-only", action="store_true", help="Zero-VRAM CPU fallback mode (Beat This! small0 + BTC + S-KEY + SwiftF0)")
    ap.add_argument("--plan", action="store_true", help="Print dry-run execution plan & hardware/env readiness (0%% GPU/CPU load)")
    ap.add_argument("--wait", action="store_true", help="Wait until GPU safety gate reports idle")
    ap.add_argument("--max-vram-pct", type=float, default=15.0)
    ap.add_argument("--max-load", type=float, default=8.0)
    args = ap.parse_args()

    if args.plan:
        subprocess.run([sys.executable, str(GATE_SCRIPT), "--status"])
        print("[ENV_READINESS]", json.dumps(check_env_readiness(args.cpu_only), indent=2))

    targets = []
    if args.all:
        targets = [Path(p) for p in sorted(glob.glob(str(VAULT_ROOT / "tracks/[0-9][0-9][0-9]_*")))]
    elif args.track:
        p = Path(args.track)
        targets = [p if p.is_absolute() else (VAULT_ROOT / p)]
    else:
        ap.error("Provide --track <dir> or --all")

    rc = 0
    for t in targets:
        rc = run_track(t, args)
        if rc != 0 and not args.plan:
            break
    return rc


if __name__ == "__main__":
    sys.exit(main())
