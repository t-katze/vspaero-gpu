# vspaero-gpu

> **Experimental Software — Validation in Progress**
>
> This project is an independent, experimental GPU-accelerated build of the OpenVSP VSPAERO
> solver (derived from **OpenVSP 3.57.1**, NASA Open Source Agreement v1.3).
>
> Preliminary benchmarks on steady subsonic fixed-wake cases show substantial speed and memory
> improvements, but numerical verification and validation are still ongoing. Equivalence with
> upstream VSPAERO has **not** been established for all analysis configurations.
>
> This software is **not** intended for safety-critical or production engineering
> applications. Verify your results against the upstream CPU solver.
>
> Contributions, reproducible benchmarks, independent validation results, and bug reports are
> welcome.

---

## Overview

`vspaero-gpu` adds FP64 NVIDIA GPU acceleration and host-memory optimizations to
**OpenVSP 3.57.1 VSPAERO** without requiring the CUDA Toolkit at build time.

### Two Clearly Separated Layers

1. **GPU & memory acceleration of the upstream equations** (default `VSPAERO_CORE_MODE=0`, or a
   `--skip-core-fix` / `-SkipCoreFix` build)
   - **Mode 1 (`VSPAERO_GPU_MODE=1`)**: FP64 matrix-free GPU product with `--fmad=false` and the
     CPU operation order.
   - **Mode 2 (`VSPAERO_GPU_MODE=2`)**: FP64 matrix-free GPU product with precomputed edge geometry.
   - **Mode 4 (`VSPAERO_GPU_MODE=4`)**: FP64 dense influence-matrix cache + `double2` DGEMV for
     steady subsonic fixed-wake solves, plus GPU final loop/edge velocities and QuadTree survey.
   - **Host RAM reduction (`VSPAERO_EDGE_LIST_OPT=1`)**: omits the permanent $O(E^2)$
     `ForwardInteractionEdgeList` in fixed-wake non-adjoint runs (edge velocities on the fly),
     FastMatrix list speedups, identical-geometry `-stab` list reuse, and OpenMP preconditioner
     assembly. This is what reduces the host memory, with or without a GPU.
   - **No CUDA Toolkit at build time**: MSVC (Windows) or `g++` (Linux / Google Colab); the CUDA
     driver API and NVRTC are loaded at run time, compiled kernels are cached per user, and the
     solver falls back to the CPU when no usable GPU/NVRTC is found or a GPU call fails.

2. **Optional vortex-core regularization (`VSPAERO_CORE_MODE=2`, opt-in only)**
   - Smooth core $h^2 / (h^2 + r_c^2)$ (`patches/apply_core_fix.py`), a standard vortex-filament
     regularization, to remove the dependence of upstream's core cut-off on how a straight
     vortex line is split. It does not make a solution grid-converged and depends on the core
     radius (see [docs/LIMITATIONS.md](docs/LIMITATIONS.md), caveat 7). It is used to reduce mesh-partition
     sensitivity. **This changes the aerodynamic model** (~0.3–1.4% on the bundled wing-tail
     cases). It is off by default, absent from `--skip-core-fix` builds, and refused for adjoint
     and optimization runs (their gradient integrals keep the upstream core).

---

## Same-Machine Benchmarks (Open Cases)

All runs of a table were made on one machine with the open meshes in
[benchmarks/cases/](benchmarks/cases/), the 0.1.0-alpha.2 sources and `-omp 12`. "Upstream" is an
unmodified OpenVSP 3.57.1 solver built with the same compiler (`build.sh --upstream-reference` /
`build.ps1 -UpstreamReference`). Every GPU run used the requested product path (Mode 4: dense
matrix), and every `.polar` is identical to the upstream one.

### Google Colab, NVIDIA L4 (Linux)

NVIDIA L4 23 GiB `sm_89` (driver 580.82, CUDA 13.0, NVRTC 13.0), 12 vCPU, 52 GiB RAM, Ubuntu GCC
13.3; log: [benchmarks/results/colab_l4.json](benchmarks/results/colab_l4.json).

| Open case (surface loops) | Upstream CPU | This build, GPU off, `edge_opt=0` | GPU off, `edge_opt=1` | GPU Mode 1 | **GPU Mode 4** | Mode 4 vs upstream | Peak host RAM: upstream → GPU off `edge_opt=1` → Mode 4 |
|---|---:|---:|---:|---:|---:|---:|---|
| `rect_wing_small` (112) | `0.052 s` | `0.047 s` | `0.077 s` | `0.429 s` | `0.361 s` | *(init-bound)* | `32` → `27` → `152 MiB` |
| `wing_tail_medium` (3,562) | `13.03 s` | `12.18 s` | `7.80 s` | `6.30 s` | **`2.23 s`** | **`5.8×`** | `4,454` → `1,487` → `1,486 MiB` |
| `wing_tail_large` (8,078) | `56.48 s` | `47.17 s` | `37.22 s` | `21.58 s` | **`7.38 s`** | **`7.7×`** | `16,104` → `5,073` → `5,058 MiB` |

The memory reduction comes from `VSPAERO_EDGE_LIST_OPT=1` (edge-list omission), not from the GPU.

### Workstation, RTX 4080 SUPER (Windows)

NVIDIA GeForce RTX 4080 SUPER, Windows 11, MSVC (Visual Studio 2026), NVRTC 12.8; log:
[benchmarks/results/windows_rtx4080super.json](benchmarks/results/windows_rtx4080super.json)
(peak memory is not measured on Windows).

| Open case (surface loops) | Upstream CPU | This build, GPU off, `edge_opt=0` | GPU off, `edge_opt=1` | GPU Mode 1 | **GPU Mode 4** | Mode 4 vs upstream |
|---|---:|---:|---:|---:|---:|---:|
| `rect_wing_small` (112) | `0.065 s` | `0.054 s` | `0.045 s` | `0.227 s` | `0.169 s` | *(init-bound)* |
| `wing_tail_medium` (3,562) | `9.30 s` | `9.44 s` | `3.48 s` | `3.10 s` | **`1.51 s`** | **`6.2×`** |
| `wing_tail_large` (8,078) | `42.01 s` | `40.00 s` | `13.63 s` | `9.66 s` | **`4.02 s`** | **`10.4×`** |

### Model difference vs GPU parity (`wing_tail_large`, same on both machines)

| Configuration | `CLtot` | `CMytot` | Note |
|---|---:|---:|---|
| CPU, `core_mode=0` | `0.501146598877` | `-0.158032788784` | upstream vortex-core equations (= upstream build) |
| GPU Mode 1 & 4, `core_mode=0` | `0.501146598877` | `-0.158032788784` | same printed `.polar` as the CPU |
| CPU, `core_mode=2` | `0.504103014624` | `-0.160252677500` | different model: coefficients differ by up to `3.27e-03` from `core_mode=0` |
| GPU Mode 1 & 4, `core_mode=2` | `0.504103014624` | `-0.160252677500` | same printed `.polar` as the `core_mode=2` CPU |

### Parity with unmodified upstream

`build.sh --upstream-reference` / `build.ps1 -UpstreamReference` builds the unmodified OpenVSP
3.57.1 solver with the same compiler settings. `tests/regression` (with `VSPAERO_UPSTREAM_BIN`)
requires byte-identical `.polar` files from this build with the GPU off (`edge_opt=0` and `1`) on
the fixed-wake cases, wake iterations (explicit and `-implicit`) and the ground-effect case. With
the current sources this holds on Windows (MSVC) and Linux (GCC 15.2); see
[docs/VALIDATION.md](docs/VALIDATION.md).

> **Caveats**:
> - FP64 does **not** guarantee bit-for-bit equality. Mode 4 uses `--fmad=true` and parallel
>   reductions; identical printed `.polar` text does not prove identical internal values,
>   especially in `-stab` finite differences.
> - Speedups depend on mesh size, CPU cores, GPU FP64/memory bandwidth, and wake iterations. Tiny
>   meshes are slower on the GPU (~0.2 s CUDA/NVRTC initialization).
> - The bundled cases are thin-surface difference tests: they show that the GPU and memory work
>   reproduce upstream VSPAERO, not that VSPAERO's model is accurate for a given aircraft (grid
>   convergence, thick bodies, stall and absolute drag are not tested). See
>   [docs/LIMITATIONS.md](docs/LIMITATIONS.md#what-the-tests-and-benchmarks-show-and-what-they-do-not).
> - See [docs/VALIDATION.md](docs/VALIDATION.md), [docs/LIMITATIONS.md](docs/LIMITATIONS.md) and
>   [KNOWN_ISSUES.md](KNOWN_ISSUES.md) before drawing engineering conclusions.

---

## Directory Structure

```text
vspaero-gpu/
├── README.md                       # Overview, benchmarks, usage
├── LICENSE                         # NASA Open Source Agreement (NOSA) v1.3 (identical to upstream)
├── NOTICE                          # NOSA v1.3 Section 3.B/3.C/3.D/3.E notices & copyrights
├── THIRD_PARTY_NOTICES.md          # External runtime dependencies (OpenVSP, NVIDIA NVRTC, Colab CLI)
├── CHANGELOG.md                    # NOSA v1.3 Section 3.C modification & date log
├── CONTRIBUTING.md                 # Contribution & numerical verification guidelines
├── CITATION.cff                    # Citation metadata (upstream OpenVSP + vspaero-gpu)
├── KNOWN_ISSUES.md                 # Known limitations and workarounds
├── CMakeLists.txt                  # Out-of-tree CMake wrapper (-DVSPAERO_NO_CORE_FIX=ON)
├── build.ps1                       # Windows MSVC build (-SkipCoreFix, -UpstreamReference)
├── build.sh                        # Linux / Colab build (--skip-core-fix, --upstream-reference)
├── get_nvrtc.ps1                   # SHA-256 verified Windows NVRTC 12.8 runtime fetcher
├── src/GpuMatvec.H, GpuMatvec.C    # CUDA/NVRTC loader, CUBIN cache, FP64 kernels
├── patches/
│   ├── apply_core_fix.py           # Optional vortex-core modes (omitted with --skip-core-fix)
│   ├── apply_gpu_accelerator.py    # Solver integration, dense cache, list reuse, FastMatrix fixes
│   └── apply_list_optimizations.py # FastMatrix list-construction speedups
├── benchmarks/                     # Open cases, generator script, runner, recorded results
├── tests/
│   ├── integration/                # No solver needed: Colab inputs/run scripts, .polar checks, cases
│   ├── regression/                 # CPU: fallbacks, implicit wake, upstream parity
│   └── numerical/                  # GPU: parity, dense reuse, failure injection, symmetry
├── colab/                          # Google Colab CLI wrapper and guide
├── docs/                           # ARCHITECTURE, VALIDATION, LIMITATIONS
└── .github/                        # CI workflow, issue templates
```

---

## Quick Start

### Windows (MSVC)

Requirements: Git, CMake, Visual Studio 2022/2026 (C++ workload), Python 3. No CUDA Toolkit.

```powershell
# Default build (core_mode=0 by default; optional core modes selectable at run time)
powershell -ExecutionPolicy Bypass -File build.ps1 -OutDir .\dist

# Build without the optional vortex-core modes
powershell -ExecutionPolicy Bypass -File build.ps1 -OutDir .\dist_nocorefix -SkipCoreFix

# Unmodified upstream solver for the parity tests
powershell -ExecutionPolicy Bypass -File build.ps1 -OutDir .\dist_upstream -UpstreamReference
```

This fetches `OpenVSP_3.57.1` (sparse checkout of `src/vsp_aero`, commit-pinned), applies the
patches, builds `vspaero.exe`, installs the NVRTC 12.8 DLLs from the SHA-256 verified wheel next
to it (skip with `-SkipNvrtc`), and writes `build.json` (variant, applied patches, source hashes,
NVRTC record). Use `-OpenVspSrc C:\path\to\OpenVSP` to reuse a checkout and `-OpenVspToolsDir` to
copy `vspviewer.exe`/`vsploads.exe` from an OpenVSP install of the same version.

### Linux (and Google Colab)

Requirements: `git`, `cmake`, `g++` (with OpenMP), `python3`, NVIDIA driver (`libcuda.so.1`) and
NVRTC (`libnvrtc.so.13` or `.12`).

```bash
bash build.sh ./dist
bash build.sh ./dist_nocorefix --skip-core-fix
bash build.sh ./dist_upstream --upstream-reference
```

### Tests and benchmarks

```bash
python3 -m unittest discover -s tests/integration -v
VSPAERO_BIN=./dist/vspaero VSPAERO_UPSTREAM_BIN=./dist_upstream/vspaero \
  python3 -m unittest discover -s tests/regression -v
VSPAERO_BIN=./dist/vspaero VSPAERO_TEST_REQUIRE_GPU=1 python3 -m unittest discover -s tests/numerical -v

python3 benchmarks/run_benchmarks.py --vspaero ./dist/vspaero --upstream-vspaero ./dist_upstream/vspaero \
  --omp 8 --cases rect_wing_small wing_tail_medium wing_tail_large --require-gpu \
  --out-json benchmarks/results/local.json
```

### Google Colab CLI

See [colab/README.md](colab/README.md).

---

## Runtime Environment Variables

Legacy `VSPAERO_DIAG_*` names are accepted as aliases where listed.

| Variable | Legacy alias | Default | Description |
|---|---|---|---|
| `VSPAERO_GPU_MODE` | `VSPAERO_DIAG_GPU` | `0` | `0` CPU only; `1` FP64 matrix-free (`--fmad=false`); `2` FP64 matrix-free (vector form); `3` FP32 diagnostic only; **`4` FP64 dense matrix + DGEMV (steady subsonic fixed wake)** |
| `VSPAERO_CORE_MODE` | `VSPAERO_DIAG_CORE_MODE` | `0` | `0` upstream vortex core; `2` optional smooth core (changes the model; not in `--skip-core-fix` builds; refused for `-adjoint`/optimization) |
| `VSPAERO_EDGE_LIST_OPT` | `VSPAERO_DIAG_EDGE_LIST_MERGE` | `0` | `1` edge-list omission (host RAM), list speedups and identical-geometry list reuse |
| `VSPAERO_GPU_CHECK` | `VSPAERO_DIAG_GPU_CHECK` | `0` | `1` compare the first 3 GPU products with the CPU and print the error |
| `VSPAERO_GPU_DEVICE` | `VSPAERO_DIAG_GPU_DEVICE` | `0` | CUDA device index |
| `VSPAERO_TIMING` | `VSPAERO_DIAG_TIMING` | `0` | `1` print per-phase timing at exit (includes `gpu_dense_build` / `gpu_dense_cache_hit` counts) |
| `VSPAERO_GPU_QUADTREE` | — | `1` | `0` keep the upstream CPU QuadTree survey (the GPU survey sums all edges directly instead of the multipole lists, so far-field survey values differ slightly) |
| `VSPAERO_GPU_CACHE` | — | `1` | `0` disable the CUBIN cache |
| `VSPAERO_GPU_CACHE_DIR` | — | per user | CUBIN cache directory (Linux default `$XDG_CACHE_HOME/vspaero-gpu` or `~/.cache/vspaero-gpu`; must be private to the user) |
| `VSPAERO_NVRTC_LIBRARY` | — | — | absolute path of an NVRTC library to try first |
| `VSPAERO_GPU_TEST_FAIL` | — | — | **testing only**: `<operation>:<n>` makes the n-th GPU call fail (fallback tests) |

```bash
VSPAERO_CORE_MODE=0 VSPAERO_GPU_MODE=4 VSPAERO_EDGE_LIST_OPT=1 VSPAERO_TIMING=1 ./dist/vspaero -omp 8 case
```

```powershell
$env:VSPAERO_GPU_MODE = '4'; $env:VSPAERO_EDGE_LIST_OPT = '1'; .\dist\vspaero.exe -omp 8 case
```

---

## Fallback Behavior

- **Insufficient VRAM for the dense matrix (Mode 4)**: logs free vs required VRAM and uses the
  matrix-free GPU product (Mode 2).
- **Implicit wake (`-implicit`)**: the dense matrix is not used; the surface-vorticity part of
  each GMRES product stays on the GPU (matrix-free), the wake/stall terms run on the CPU.
- **Supersonic ($M \ge 1$), ground effect (`-groundheight`), time-accurate, adjoint**: CPU.
- **No NVIDIA GPU or usable NVRTC, or a GPU call fails**: CPU for the rest of the run. Results of
  a partially completed GPU step are discarded, never combined with the CPU result.

---

## License, Copyright & Legal Notices

- **License**: NASA Open Source Agreement (NOSA) Version 1.3, as a Modification of
  [OpenVSP](https://github.com/OpenVSP/OpenVSP) (`OpenVSP_3.57.1`, `src/vsp_aero/Solver`). See [LICENSE](LICENSE).
- **Copyright & attribution**: upstream notices and the NOSA 3.C modification statement are in
  [NOTICE](NOTICE); the modification log is [CHANGELOG.md](CHANGELOG.md).
- **Non-endorsement (NOSA 3.E)**: independent community derivative, not affiliated with, sponsored
  by, or endorsed by NASA, the United States Government, or the upstream OpenVSP/VSPAERO authors.
- **Third-party runtime dependencies**: no NVIDIA binaries are stored in this repository. The
  CUDA driver and NVRTC (NVIDIA CUDA Toolkit EULA) and the optional `google-colab-cli`
  (Apache-2.0) are loaded or invoked externally; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **NASA notification request (NOSA 3.F)**: NASA requests that recipients who publish a
  Modification tell the NASA point of contact in [LICENSE](LICENSE) how to access it.
- **No warranty** (NOSA Section 4).
