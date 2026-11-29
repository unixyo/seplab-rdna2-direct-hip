#!/usr/bin/env bash
# Usage: sep.sh <model_subdir> [model_type] <input_folder> <output_folder>
# Examples:
#   ./sep.sh deeffect bs_roformer ./data/in_ex ./results/out_deeffect
#   ./sep.sh solovoice bs_roformer ./data/in_ex ./results/out_solovoice
#   SEP_BACKEND=triton ./sep.sh deeffect bs_roformer ./data/in_ex ./results/out_triton  # 1-env rollback
set -euo pipefail

if [ $# -lt 3 ] || [ $# -gt 4 ]; then
    echo "Usage: $0 <model_subdir> [model_type] <input_folder> <output_folder>" >&2
    exit 1
fi

L="$(cd "$(dirname "$0")" && pwd)"
MODEL_NAME="$1"
if [ $# -eq 3 ]; then
    MODEL_TYPE="bs_roformer"
    IN_DIR="$2"
    OUT_DIR="$3"
else
    MODEL_TYPE="$2"
    IN_DIR="$3"
    OUT_DIR="$4"
fi

M="$L/models/$MODEL_NAME"
if [ ! -d "$M" ]; then
    echo "ERROR: Model directory not found: $M" >&2
    exit 1
fi

CK="$(find -L "$M" -maxdepth 1 \( -name '*.ckpt' -o -name '*.pth' \) | sort | head -n 1)"
CF="$(find -L "$M" -maxdepth 1 -name '*.yaml' | sort | head -n 1)"

if [ -z "$CK" ] || [ ! -f "$CK" ]; then
    echo "ERROR: No checkpoint (.ckpt/.pth) found in $M" >&2
    exit 1
fi
if [ -z "$CF" ] || [ ! -f "$CF" ]; then
    echo "ERROR: No config (.yaml) found in $M" >&2
    exit 1
fi

export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0
export MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0
export MIOPEN_FIND_MODE=FAST
export MIOPEN_USER_DB_PATH="$L/miopen/db"
export MIOPEN_CUSTOM_CACHE_DIR="$L/miopen/cache"
export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1

mkdir -p "$L/miopen/db" "$L/miopen/cache" "$OUT_DIR"
/usr/bin/time -f "wall %e s, maxrss %M KB" "${PYTHON_BIN:-$L/.venv/bin/python}" -B "$L/run_msst_rdna2.py" \
    --model_type "$MODEL_TYPE" \
    --config_path "$CF" \
    --start_check_point "$CK" \
    --input_folder "$IN_DIR" \
    --store_dir "$OUT_DIR" \
    --pcm_type FLOAT
