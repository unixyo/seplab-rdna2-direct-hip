#!/usr/bin/env bash
# Deploy verified sep-lab + MCV Direct HIP scripts into ${HOME}/DevSpace/music-craft-vault/scripts/
# Preserves pristine .orig_bak plus timestamped backups, and verifies production sep-lab readiness.
set -euo pipefail
MCV_SRC="$(cd "$(dirname "$0")" && pwd)"
VAULT_SCRIPTS="${1:-${HOME}/DevSpace/music-craft-vault/scripts}"
PROD_SEPLAB="${SEPLAB_HIP_ROOT:-${HOME}/DevSpace/sep-lab}"
TS="$(date +%Y%m%d-%H%M%S)"

if [ ! -f "$PROD_SEPLAB/hip/librdna2_seplab.so" ] || [ ! -f "$PROD_SEPLAB/src/mcv_fast_pipeline.py" ]; then
    echo "ERROR: Production sep-lab root ($PROD_SEPLAB) is missing hip/librdna2_seplab.so or src/mcv_fast_pipeline.py!" >&2
    echo "       Install & build sep-lab Direct HIP into $PROD_SEPLAB first (or set SEPLAB_HIP_ROOT)." >&2
    exit 1
fi

for f in analyze_track.py run_v2_deep_mir.py; do
    if [ -f "$VAULT_SCRIPTS/$f" ]; then
        if [ ! -f "$VAULT_SCRIPTS/${f}.orig_bak" ]; then
            cp -p "$VAULT_SCRIPTS/$f" "$VAULT_SCRIPTS/${f}.orig_bak"
        fi
        cp -p "$VAULT_SCRIPTS/$f" "$VAULT_SCRIPTS/${f}.${TS}.bak"
    fi
    cp -p "$MCV_SRC/$f" "$VAULT_SCRIPTS/$f"
    chmod +x "$VAULT_SCRIPTS/$f"
done
echo "Deployed $MCV_SRC/{analyze_track.py,run_v2_deep_mir.py} -> $VAULT_SCRIPTS (verified production sep-lab: $PROD_SEPLAB)"
