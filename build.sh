#!/usr/bin/env bash
# Build the standalone vspaero-gpu solver on Linux (including Google Colab GPU runtimes).
# Requires: git, cmake, g++ (with OpenMP), python3. No CUDA Toolkit needed: the NVIDIA driver's
# libcuda.so.1 and an NVRTC library (libnvrtc.so.13 or .12) are loaded at run time.
#
# usage: build.sh [OUT_DIR] [--skip-core-fix] [--upstream-reference]
#   --skip-core-fix       do not apply the optional vortex-core modes (patches/apply_core_fix.py)
#   --upstream-reference  build the UNMODIFIED upstream solver with the same compiler settings
#                         (reference binary for the parity tests, VSPAERO_UPSTREAM_BIN)
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKIP_CORE_FIX="${VSPAERO_SKIP_CORE_FIX:-0}"
UPSTREAM_REFERENCE=0
OUT_DIR=""
for arg in "$@"; do
    case "$arg" in
        --skip-core-fix) SKIP_CORE_FIX=1 ;;
        --upstream-reference) UPSTREAM_REFERENCE=1 ;;
        -*) echo "unknown option: $arg" >&2; exit 2 ;;
        *)
            if [ -n "$OUT_DIR" ]; then echo "more than one output directory given" >&2; exit 2; fi
            OUT_DIR="$arg" ;;
    esac
done
if [ "$UPSTREAM_REFERENCE" = "1" ]; then
    OUT_DIR="${OUT_DIR:-$PKG_ROOT/dist_upstream}"
else
    OUT_DIR="${OUT_DIR:-$PKG_ROOT/dist}"
fi
TAG="${VSPAERO_UPSTREAM_TAG:-OpenVSP_3.57.1}"
EXPECTED_COMMIT="${VSPAERO_EXPECTED_COMMIT:-db456f703b28991c9fe269a393a297ef12c030aa}"
OPEN_VSP_SRC="${OPENVSP_SRC:-}"

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
if [ -n "$OPEN_VSP_SRC" ]; then
    SRC_DIR="$(cd "$OPEN_VSP_SRC" && pwd)"
else
    SRC_DIR="$OUT_DIR/OpenVSP"
fi
if [ ! -d "$SRC_DIR" ]; then
    git clone -q --depth 1 --branch "$TAG" --filter=blob:none --sparse https://github.com/OpenVSP/OpenVSP.git "$SRC_DIR"
    git -C "$SRC_DIR" sparse-checkout set src/vsp_aero
fi

COMMIT="$(git -C "$SRC_DIR" rev-parse HEAD)"
if [ -n "$EXPECTED_COMMIT" ] && [ "$COMMIT" != "$EXPECTED_COMMIT" ]; then
    echo "Source commit mismatch: got $COMMIT, expected $EXPECTED_COMMIT" >&2
    exit 1
fi

SOLVER_DIR="$OUT_DIR/solver_patched"
rm -rf "$SOLVER_DIR"
cp -r "$SRC_DIR/src/vsp_aero/Solver" "$SOLVER_DIR"

PATCHES=()
if [ "$UPSTREAM_REFERENCE" != "1" ]; then
    if [ "$SKIP_CORE_FIX" != "1" ]; then
        PATCHES+=("apply_core_fix.py")
    fi
    PATCHES+=("apply_gpu_accelerator.py" "apply_list_optimizations.py")
fi
for p in "${PATCHES[@]+"${PATCHES[@]}"}"; do
    python3 "$PKG_ROOT/patches/$p" "$SOLVER_DIR"
done

# GpuMatvec.C uses dlopen/dlsym, so link against libdl where needed.
if [ "$UPSTREAM_REFERENCE" != "1" ] && ! grep -q 'CMAKE_DL_LIBS' "$SOLVER_DIR/CMakeLists.txt"; then
    cat >> "$SOLVER_DIR/CMakeLists.txt" << 'EOF'
if(UNIX AND NOT APPLE)
  target_link_libraries(vspaero PRIVATE ${CMAKE_DL_LIBS})
endif()
EOF
fi

BUILD_DIR="$OUT_DIR/build"
rm -rf "$BUILD_DIR"
EXTRA_CMAKE=()
if [ "$SKIP_CORE_FIX" = "1" ] && [ "$UPSTREAM_REFERENCE" != "1" ]; then
    EXTRA_CMAKE+=("-DVSPAERO_NO_CORE_FIX=ON")
fi
cmake -S "$PKG_ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSOLVER_DIR="$SOLVER_DIR" \
    "${EXTRA_CMAKE[@]+"${EXTRA_CMAKE[@]}"}"
cmake --build "$BUILD_DIR" --target vspaero -j"$(nproc)"

cp "$BUILD_DIR/solver/vspaero" "$OUT_DIR/vspaero"
chmod +x "$OUT_DIR/vspaero"

SHA="$(sha256sum "$OUT_DIR/vspaero" | awk '{print $1}')"
if [ "$UPSTREAM_REFERENCE" = "1" ]; then VARIANT="upstream-reference"
elif [ "$SKIP_CORE_FIX" = "1" ]; then VARIANT="skip-core-fix"
else VARIANT="default"; fi

python3 - "$OUT_DIR/build.json" "$PKG_ROOT" "$VARIANT" "$TAG" "$COMMIT" "$SHA" "$SKIP_CORE_FIX" "$UPSTREAM_REFERENCE" \
    "$(cmake --version | head -n 1)" "$(g++ --version | head -n 1)" "${PATCHES[@]+"${PATCHES[@]}"}" << 'PYEOF'
import datetime, hashlib, json, pathlib, sys
out, root, variant, tag, commit, sha, skip, upstream, cmake_v, cxx_v, *patches = sys.argv[1:]
root = pathlib.Path(root)
sources = {}
for rel in ('CMakeLists.txt', 'patches/apply_core_fix.py', 'patches/apply_gpu_accelerator.py',
            'patches/apply_list_optimizations.py', 'src/GpuMatvec.C', 'src/GpuMatvec.H'):
    sources[rel] = hashlib.sha256((root / rel).read_bytes()).hexdigest()
nvrtc = ('not applicable (unmodified upstream reference build)' if upstream == '1' else
         'loaded at run time from the system (libnvrtc.so.13, then .12); see the VSPAERO_GPU banner of each run')
pathlib.Path(out).write_text(json.dumps({
    'project': 'vspaero-gpu', 'variant': variant, 'upstream_tag': tag, 'upstream_commit': commit,
    'patches_applied': ['patches/' + p for p in patches], 'skip_core_fix': skip == '1',
    'upstream_reference': upstream == '1', 'sources_sha256': sources, 'nvrtc': nvrtc,
    'cmake': cmake_v, 'compiler': cxx_v, 'vspaero_sha256': sha,
    'built_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
}, indent=2) + '\n', encoding='utf-8')
PYEOF

echo "Built $OUT_DIR/vspaero ($VARIANT, $SHA)"
