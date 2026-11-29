#!/usr/bin/env bash
set -euo pipefail

HIP_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$HIP_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
GPU_ARCH="${GPU_ARCH:-gfx1030;gfx1031;gfx1032}"
BUILD_DIR="$HIP_DIR/build"
UPDATE_TRACKED_MANIFEST=0
for arg in "$@"; do
    case "$arg" in
        --update-manifest) UPDATE_TRACKED_MANIFEST=1 ;;
        *) echo "ERROR: unknown argument $arg (supported: --update-manifest)" >&2; exit 2 ;;
    esac
done
mkdir -p "$BUILD_DIR"

if [ ! -x "$PYTHON_BIN" ]; then
    echo "ERROR: Python binary not found at $PYTHON_BIN (set PYTHON_BIN)" >&2
    exit 1
fi

IFS=';' read -r -a ARCHES <<< "${GPU_ARCH//,/;}"
ARCH_FLAGS=()
for arch in "${ARCHES[@]}"; do
    case "$arch" in
        gfx1030|gfx1031|gfx1032) ARCH_FLAGS+=("--offload-arch=$arch") ;;
        *) echo "ERROR: unsupported RDNA2 architecture: $arch" >&2; exit 1 ;;
    esac
done

HIP_LOG="$BUILD_DIR/hip_build.log"
CPP_LOG="$BUILD_DIR/cpp_build.log"

echo "=== [1/3] Compiling Universal RDNA2 fat kernel library ($GPU_ARCH) ==="
hipcc -O3 -fno-strict-aliasing "${ARCH_FLAGS[@]}" -shared -fPIC \
    -Wall -Wextra -Wno-unused-parameter \
    -Rpass-analysis=kernel-resource-usage \
    "$HIP_DIR/rdna2_seplab.hip" \
    -o "$BUILD_DIR/librdna2_seplab.so" \
    2>&1 | tee "$HIP_LOG"

echo "=== [2/3] Compiling PyTorch C++ extension shim ==="
EXT_SUFFIX="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
PY_INC="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
TORCH_INCLUDES="$("$PYTHON_BIN" -c 'from torch.utils.cpp_extension import include_paths; print(" ".join("-I"+p for p in include_paths(device_type="cuda")))')"
TORCH_LIB="$("$PYTHON_BIN" -c 'from torch.utils.cpp_extension import library_paths; print(library_paths(device_type="cuda")[0])')"
TORCH_CXX11_ABI="$("$PYTHON_BIN" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"

ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
if [ -z "${ROCM_INC:-}" ]; then
    if [ -d "$ROCM_PATH/include/hip" ]; then ROCM_INC="$ROCM_PATH/include"; else ROCM_INC="/usr/include"; fi
fi
ROCM_LIB_FLAGS=()
if [ -d "$ROCM_PATH/lib" ]; then
    ROCM_LIB_FLAGS=("-L$ROCM_PATH/lib" "-Wl,-rpath,$ROCM_PATH/lib")
fi

# Put $ORIGIN and $TORCH_LIB BEFORE /opt/rocm/lib so PyTorch's bundled HIP runtime always wins!
# shellcheck disable=SC2086
g++ -O3 -fno-strict-aliasing -shared -fPIC -std=c++17 \
    -D__HIP_PLATFORM_AMD__ -DUSE_ROCM \
    -D_GLIBCXX_USE_CXX11_ABI="$TORCH_CXX11_ABI" \
    -DTORCH_EXTENSION_NAME=seplab_hip_cpp \
    -Wall -Wextra -Werror -Wno-unused-parameter \
    -I"$PY_INC" $TORCH_INCLUDES -I"$ROCM_INC" \
    "$HIP_DIR/seplab_hip_cpp.cpp" \
    -L"$BUILD_DIR" -lrdna2_seplab \
    -L"$TORCH_LIB" -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"$TORCH_LIB" "${ROCM_LIB_FLAGS[@]}" \
    -ltorch -ltorch_python -lc10 -lc10_hip -lamdhip64 \
    -o "$BUILD_DIR/seplab_hip_cpp${EXT_SUFFIX}" \
    2>&1 | tee "$CPP_LOG"

echo "=== [3/3] Enforcing Strict Zero-Spill / Zero-Scratch / Zero-Warning / <=32KiB LDS Gate ==="
BUILD_MANIFEST="$BUILD_DIR/hip_build_manifest.json"
TRACKED_MANIFEST="$REPO_DIR/results/hip_build_manifest.json"
"$PYTHON_BIN" - "$HIP_LOG" "$CPP_LOG" "${GPU_ARCH//,/;}" "$BUILD_DIR/librdna2_seplab.so" "$BUILD_MANIFEST" "$HIP_DIR" <<'PY'
import hashlib, json, re, sys
from pathlib import Path
hip_log = open(sys.argv[1]).read()
cpp_log = open(sys.argv[2]).read()
arches = [a for a in sys.argv[3].split(";") if a]
n_arches = len(arches)
lib_so_path = sys.argv[4]
out_manifest = sys.argv[5]

blocks = re.split(r"(?=[^\n]*remark: Function Name: )", hip_log)
rows = []
for b in blocks:
    m = re.search(r"Function Name: (\S+)", b)
    if not m:
        continue
    sym = m.group(1)
    def req(pat: str, label: str) -> int:
        mm = re.search(pat, b)
        assert mm is not None, f"Missing required resource remark {label!r} in kernel {sym}"
        return int(mm.group(1))
    rows.append({
        "symbol": sym,
        "sgprs": req(r"TotalSGPRs: (\d+)", "TotalSGPRs"),
        "vgprs": req(r"VGPRs: (\d+)", "VGPRs"),
        "vgpr_spill": req(r"VGPRs Spill: (\d+)", "VGPRs Spill"),
        "sgpr_spill": req(r"SGPRs Spill: (\d+)", "SGPRs Spill"),
        "scratch": req(r"ScratchSize \[bytes/lane\]: (\d+)", "ScratchSize"),
        "lds": req(r"LDS Size \[bytes/block\]: (\d+)", "LDS Size"),
        "occ": req(r"Occupancy \[waves/SIMD\]: (\d+)", "Occupancy"),
    })

warns = re.findall(r"(?i)warning:", hip_log + "\n" + cpp_log)
assert len(rows) == 20 * n_arches, f"Expected {20 * n_arches} kernel entries, got {len(rows)}"
per_arch = len(rows) // n_arches
for a_idx, arch_name in enumerate(arches):
    for r in rows[a_idx * per_arch:(a_idx + 1) * per_arch]:
        r["target_arch"] = arch_name
base_syms = [r["symbol"] for r in rows[:per_arch]]
assert len(set(base_syms)) == 20, f"Expected 20 distinct kernels per target, got {len(set(base_syms))}"
for a_idx in range(1, n_arches):
    cur_syms = [r["symbol"] for r in rows[a_idx * per_arch:(a_idx + 1) * per_arch]]
    assert set(cur_syms) == set(base_syms), f"Target {a_idx} kernel symbol mismatch"

print(f"Compiled code-object kernels: {len(rows)} across {arches} ({per_arch} per target)")
for r in rows[:per_arch]:
    print(f"  {r['symbol'][:48]:48s} | VGPR={r['vgprs']:3d} SGPR={r['sgprs']:2d} LDS={r['lds']:5d}B occ={r['occ']} spill={r['vgpr_spill']}/{r['sgpr_spill']}")

assert all(r["vgpr_spill"] == 0 and r["sgpr_spill"] == 0 and r["scratch"] == 0 for r in rows), "Register spill or scratch > 0!"
assert all(r["lds"] <= 32768 for r in rows), f"LDS exceeded 32 KiB budget: {[r for r in rows if r['lds'] > 32768]}"
assert len(warns) == 0, f"Compiler warnings detected: {warns}"

lib_sha = hashlib.sha256(open(lib_so_path, "rb").read()).hexdigest()
hip_dir = Path(sys.argv[6])
source_sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(list(hip_dir.glob("*.hip")) + list(hip_dir.glob("*.cpp")) + list(hip_dir.glob("*.inc")))}
with open(out_manifest, "w") as fp:
    json.dump({"source_sha256": source_sha, "targets": arches, "kernels_per_target": per_arch, "warnings": 0, "max_lds_bytes": max(r["lds"] for r in rows), "librdna2_seplab_sha256": lib_sha, "kernels": rows}, fp, indent=2)
print("GATE PASS: 0 spills, 0 scratch, 0 warnings, max LDS <= 32,768 B!")
PY

if [ "$UPDATE_TRACKED_MANIFEST" -eq 1 ] || [ ! -f "$TRACKED_MANIFEST" ]; then
    cp "$BUILD_MANIFEST" "$TRACKED_MANIFEST"
fi

cp "$BUILD_DIR/librdna2_seplab.so" "$HIP_DIR/.librdna2_seplab.so.tmp.$$"
cp "$BUILD_DIR/seplab_hip_cpp${EXT_SUFFIX}" "$HIP_DIR/.seplab_hip_cpp${EXT_SUFFIX}.tmp.$$"
mv -f "$HIP_DIR/.librdna2_seplab.so.tmp.$$" "$HIP_DIR/librdna2_seplab.so"
mv -f "$HIP_DIR/.seplab_hip_cpp${EXT_SUFFIX}.tmp.$$" "$HIP_DIR/seplab_hip_cpp${EXT_SUFFIX}"
chmod +x "$HIP_DIR/build.sh"
ls -lh "$HIP_DIR/librdna2_seplab.so" "$HIP_DIR/seplab_hip_cpp${EXT_SUFFIX}"
