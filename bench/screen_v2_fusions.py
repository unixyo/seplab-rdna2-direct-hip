#!/usr/bin/env python3
"""Diagnostic full-checkpoint 30s ablations; formal acceptance uses separate ABBA."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"bench"))
from run_fullsong_abba_and_listen import snr_db,logmel_cosine

ap=argparse.ArgumentParser()
ap.add_argument("--names",nargs="+")
args=ap.parse_args()
base={"SEPLAB_TUNABLE":"1","SEPLAB_QKVG":"1","SEPLAB_FFN_MODE":"fused",
      "SEPLAB_ATTN_ADDMM":"1","SEPLAB_FFN_ADDMM":"1","SEPLAB_AXIAL_PACK":"1","SEPLAB_AXIAL_NORM":"1"}
variants={
 "wide_only":{"SEPLAB_TUNABLE":"0","SEPLAB_QKVG":"0","SEPLAB_FFN_MODE":"original","SEPLAB_ATTN_ADDMM":"0","SEPLAB_FFN_ADDMM":"0","SEPLAB_AXIAL_PACK":"0"},
 "wide_axial":{"SEPLAB_TUNABLE":"0","SEPLAB_QKVG":"0","SEPLAB_FFN_MODE":"original","SEPLAB_ATTN_ADDMM":"0","SEPLAB_FFN_ADDMM":"0"},
 "all_fused_tuned":{},
 "separate_qkv":{"SEPLAB_QKVG":"0"},
 "native_bias_gelu":{"SEPLAB_FFN_MODE":"linear"},
 "native_ffn_residual":{"SEPLAB_FFN_ADDMM":"0"},
 "separate_qkv_native_residual":{"SEPLAB_QKVG":"0","SEPLAB_FFN_ADDMM":"0"},
 "native_bias_native_residual":{"SEPLAB_FFN_MODE":"linear","SEPLAB_FFN_ADDMM":"0"},
 "aligned8_projection":{"SEPLAB_QKVG_ALIGN":"8"},
}
reference=np.load(ROOT/"results"/"v2_screen"/"deeffect"/"reference"/"waveform.npy")
out_file=ROOT/"results"/"v2_fusion_ablations.json"
summary=json.loads(out_file.read_text()) if out_file.is_file() else {}
for name in (args.names or variants):
    env={**os.environ,**base,**variants[name]}
    env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1",PYTHONPATH="",
               NUMBA_CACHE_DIR=str(ROOT/"results"/"v2_cache"/"numba"),
               MIOPEN_USER_DB_PATH=str(ROOT/"miopen"/"db"),MIOPEN_CUSTOM_CACHE_DIR=str(ROOT/"miopen"/"cache"))
    dest=ROOT/"results"/"v2_screen"/"ablations"/name
    dest.mkdir(parents=True,exist_ok=True)
    cmd=[str(ROOT/".venv"/"bin"/"python"),"-B",str(ROOT/"bench"/"fullsong_v2_worker.py"),
         "--root",str(ROOT),"--config","models/deeffect/gilliaan_bsroformer_deeffect_v1beta.yaml",
         "--checkpoint","models/deeffect/gilliaan_bsroformer_deeffect_v1beta.ckpt",
         "--output",str(dest),"--seconds","30"]
    p=subprocess.run(cmd,env=env,cwd=ROOT,text=True,capture_output=True)
    (dest/"run.log").write_text(p.stdout+"\n"+p.stderr)
    if p.returncode:
        raise RuntimeError(f"{name}: {p.stderr[-4000:]}")
    row=json.loads((dest/"metadata.json").read_text())
    wave=np.load(dest/"waveform.npy")
    row["snr_db_vs_reference"]=snr_db(reference,wave)
    row["logMel_cos"]=logmel_cosine(reference,wave)
    row["ablation_flags"]={**base,**variants[name]}
    row["quality_pass"]=row["snr_db_vs_reference"]>=65 and row["logMel_cos"]>=0.9998 and row["raw_nonfinite"]==0
    summary[name]=row
    out_file.write_text(json.dumps(summary,indent=2))
    print(f"{name}: {row['sec']:.4f}s; SNR={row['snr_db_vs_reference']:.3f}dB; VRAM={row['peak_vram_mib']:.1f}MiB; gates={row['quality_pass']}; counts={row['dispatch_counts']}",flush=True)
