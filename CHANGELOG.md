# Changelog

All notable modifications to upstream OpenVSP VSPAERO (`OpenVSP_3.57.1`, commit
`db456f703b28991c9fe269a393a297ef12c030aa`) are documented in this file in
accordance with Section 3.C of the NASA Open Source Agreement (NOSA) Version 1.3.

## [Unreleased]

### Fixed
- `colab/colab_vspaero.py init`: the build ran inside one `colab exec` connection, and a connection
  that dropped during the several-minute build stopped it (seen on an L4 runtime, 2026-12-11). The
  build now runs detached on the VM with its own status file; `init` starts it idempotently and
  waits for it with a separate, reconnecting script (`--reuse-session` resumes after an interrupted
  command). Integration tests run the new scripts against a fake build.

- `tests/regression/test_cpu_fallback.py`: the supersonic CPU-fallback test compared one CPU run
  with the GPU request's CPU fallback bit for bit; on GitHub Actions the Mach 1.4 CPU solution
  itself varied from run to run (CLtot 0.2672-0.2723), and the test failed although the solver code
  had not changed. It now accepts a match with any of three CPU runs, and otherwise fails only if
  unmodified upstream repeats exactly while vspaero-gpu does not (else it skips with the counts).

### Documentation
- `colab/README.md`: detached build, unavailable GPU types, idle runtimes being deleted with their
  files, sessions belonging to the client that created them, upload size.
- `KNOWN_ISSUES.md`: run-to-run variation of a supersonic case on GitHub Actions; Colab runtimes.

## [0.1.0-alpha.2] - 2026-12-11

**Status**: Experimental Pre-Release (Validation in Progress); first public release
**Originator**: `t-katze` (vspaero-gpu contributors)
**Derived from**: NASA OpenVSP `OpenVSP_3.57.1` (`src/vsp_aero/Solver`)

### Fixed
- `FastMatrix.C` (`patches/apply_gpu_accelerator.py`): the constructor now initializes the forward
  edge-list count, pointer and loop-list capacity, and `DeleteForwardEdgeList` resets pointer,
  capacity and count together. The interaction-list rebuild between wake iterations (any
  WakeIters > 1, explicit or `-implicit`) previously freed the same array twice and crashed, also
  with the GPU and the list optimizations off.
- `VSP_Solver.C` (`patches/apply_gpu_accelerator.py`): GPU final loop/edge velocities and the
  QuadTree survey stage their results and apply them only after every GPU batch succeeded; a
  failure part-way previously double-counted the completed batches with the CPU fallback.
- Mode 4 dense-matrix cache: core widths are updated on every product (as upstream) and the key
  includes every edge's core width and Kármán–Tsien factor. Timing reports `gpu_dense_cache_hit`.
- `colab/colab_vspaero.py`: uploads only the exact solver inputs (control-surface tags resolved
  from `case.ControlSurfaces.taglist`, dependencies checked before upload, local `.vkey` path
  removed), and uses one remote directory and a detached, status-tracked job per run so that a
  dropped connection reattaches instead of starting the solver again (`collect --run-id`).
- `benchmarks/run_benchmarks.py`: validates every `.polar` and fails on missing columns, NaN or
  different flight conditions; records whether GPU runs really used the GPU; measures the
  `edge_opt=0` baseline and an optional upstream reference.
- `benchmarks/cases/generate_cases.py`: runs OpenVSP in a temporary directory and no longer deletes
  `.vsp3` files in the case tree; bundled `case.vspaero` use `Symmetry = 0` and drop the unused
  `KTCorrection` line (same parsed input).
- Tests: ground effect via `-groundheight` (the old test never enabled it), implicit wake,
  upstream parity (`VSPAERO_UPSTREAM_BIN`), GPU activity checks, dense reuse counts, failure
  injection, symmetry case, Colab packaging and run scripts.
- `get_nvrtc.ps1`: the PyPI URL and SHA-256 of the `nvidia-cuda-nvrtc-cu12` 12.8.93 wheel were
  wrong (the download failed with `NoSuchKey`); they now match PyPI's published values
  (`7a4b6b29…ae909`). Earlier builds only worked where the DLLs were already present.
- `benchmarks/run_benchmarks.py`: the ratio columns `L/D`, `E`, `LoDw`, `Ew` may hold the same
  non-finite value in both runs (upstream writes `Ew = inf` at Mach 1.4); MSVC `-nan(ind)` is
  read as NaN; `-stab` runs require `case.stab` instead of `case.polar` (upstream writes none);
  `adb_comparable()` clears the undefined padding of the `.adb` surface-name fields (upstream
  writes them from an uninitialized buffer, so two CPU runs differ there); the result JSON
  records binary names and SHA-256 instead of absolute paths; model differences are also reported
  over the coefficient columns only (`max_abs_coefficients`).
- `benchmarks/results/windows_rtx4080super.json`: benchmark of the current sources (RTX 4080 SUPER,
  Windows) with an unmodified upstream build as reference.

- `src/GpuMatvec.C`: Mode 3 (FP32 diagnostic) now applies the selected `VSPAERO_CORE_MODE`; it
  always used the smooth core of mode 2 before (21% product difference with core mode 0).
- `VSP_Solver.C` (`patches/apply_gpu_accelerator.py`): the `.adb` surface-name fields are cleared
  before they are written (upstream writes 100 bytes from an uninitialized stack buffer).
- `benchmarks/run_benchmarks.py`: records the product path that really ran (`matvec_path`:
  dense / matrix_free / cpu) and, with `--require-gpu`, fails a Mode 4 run that fell back to
  matrix-free products; `adb_header_length()`.
- Tests: Mode 3 against the CPU for every core mode; `.adb` header reproducible; the whole `.adb`
  compared with upstream where upstream itself is reproducible (MSVC; with GCC's OpenMP even
  upstream's `.adb` varies in the last bits from run to run).
- Documentation: what the bundled tests and benchmarks show and do not show; scope of
  `VSPAERO_CORE_MODE=2`; measured QuadTree survey differences; symmetry-plane case.
- `benchmarks/results/colab_l4.json` re-recorded with these sources (Google Colab NVIDIA L4).

### Added
- `src/GpuMatvec.C`: per-user CUBIN cache with ownership/permission checks on Linux, checksummed
  entries and atomic writes (`VSPAERO_GPU_CACHE`, `VSPAERO_GPU_CACHE_DIR`); Windows DLL loading
  restricted to the application directory and System32; NVRTC fallback list
  (`VSPAERO_NVRTC_LIBRARY`); test hook `VSPAERO_GPU_TEST_FAIL`.
- `VSPAERO_GPU_QUADTREE=0` keeps the upstream QuadTree survey algorithm.
- `patches/apply_core_fix.py`: core modes other than 0 are refused for adjoint/optimization runs.
- `build.sh --upstream-reference`, `build.ps1 -UpstreamReference`; `build.json` records the
  variant, applied patches and NVRTC state; `get_nvrtc.ps1` verifies existing DLLs against
  `nvrtc.sha256.json`. `build.ps1` no longer guesses a Python environment or an OpenVSP install
  in the parent folder, and copies OpenVSP tools only when `-OpenVspToolsDir` is given.
- CI: builds the upstream reference and runs the parity tests; read-only token.
- `benchmarks/cases/rect_half_wing`: half of `rect_wing_small` solved with `Symmetry = 1`
  (mesh exported with OpenVSP 3.55.0, which also reproduces the three other bundled meshes
  byte for byte).

### Removed
- `patches/vspaero_core_fix.patch` (stale diff of an earlier version, not used by the build).

## [0.1.0-alpha.1] - 2026-12-10

**Status**: Experimental Pre-Release (Validation in Progress); not published
**Originator**: `t-katze` (vspaero-gpu contributors)
**Derived from**: NASA OpenVSP `OpenVSP_3.57.1` (`src/vsp_aero/Solver`)

### Added
- **Decoupled vortex-core model & pure-upstream GPU execution**:
  - `src/GpuMatvec.H`, `src/GpuMatvec.C`: Added compile-time NVRTC
    specialization (`-DVSPAERO_CORE_MODE=<0|1|2|3>`, included in CUBIN cache
    key) so GPU acceleration works directly on **unmodified upstream OpenVSP
    3.57.1 equations (`VSPAERO_CORE_MODE=0`, default)** as well as optional
    modes `1`–`3`.
  - `build.ps1`, `build.sh`, `CMakeLists.txt`: Added `-SkipCoreFix` /
    `--skip-core-fix` build option (`VSPAERO_NO_CORE_FIX`) to compile GPU
    acceleration without applying the optional vortex-core patch at all.
- **Open reproducible benchmarks & automated test suites**:
  - `benchmarks/cases/`: Bundled official OpenVSP VSPGEOM v3 analytical test
    cases (`rect_wing_small`, `wing_tail_medium`, `wing_tail_large`) generated
    from `generate_cases.vspscript` + `generate_cases.py`.
  - `benchmarks/run_benchmarks.py`: Same-machine 3-way runner comparing
    upstream `core_mode=0` CPU/GPU and optional `core_mode=2` CPU/GPU with
    wall time, Peak RSS, `.polar` text identity, and numeric diffs.
  - `benchmarks/results/`: Machine-readable benchmark logs recorded on Google
    Colab GPUs.
  - `tests/numerical/`, `tests/regression/`, `tests/integration/`: Automated
    parity tests (`core_mode=0`, `core_mode=2`, `FarAway=3` general rows,
    `-stab` list/matrix reuse & invalidation), CPU fallback tests (supersonic,
    ground effect, `edge_opt`), and packaging/parser unit tests.
- **Public OSS metadata, documentation & CI**:
  - `CITATION.cff`, `KNOWN_ISSUES.md`, `docs/VALIDATION.md`,
    `docs/LIMITATIONS.md`, `.github/workflows/ci.yml`,
    `.github/ISSUE_TEMPLATE/{bug_report,validation_report}.md`.
- **Core GPU & memory accelerator (initial implementation)**:
  - `src/GpuMatvec.H`, `src/GpuMatvec.C`: Runtime-loaded NVIDIA CUDA Driver API
    + NVRTC FP64 GPU acceleration module with disk CUBIN caching (Windows &
    Linux, CUDA 12/13 NVRTC support, Pascal `sm_61` through Ada `sm_89`+,
    automatic CPU fallback):
    - Mode 1: FP64 matrix-free forward product (`--fmad=false`, CPU summation order).
    - Mode 2: FP64 vector-form matrix-free forward product with precomputed
      static edge geometry.
    - Mode 4: FP64 dense influence-matrix cache with `ActiveSlot` compression,
      L2-friendly strip contraction, Nearly-FullMG sparse-diff assembly,
      2D-grid general CSR fallback, and `double2` warp-reduced DGEMV.
    - Shared-memory tiled + sparse-diff GPU kernels for final loop velocities,
      final edge velocities, and QuadTree velocity survey.
  - `build.ps1`, `build.sh`, `CMakeLists.txt`, `get_nvrtc.ps1`: Standalone
    out-of-tree build scripts for Windows (MSVC) and Linux / Google Colab (`g++`).
  - `colab/colab_vspaero.py`, `colab/README.md`: Automation wrapper for running
    prepared cases on Google Colab GPUs via `google-colab-cli` (defaults to
    `--core-mode 0`).
  - `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `CONTRIBUTING.md`,
    `docs/ARCHITECTURE.md`, `README.md`.

### Modified (patched at build time onto `OpenVSP_3.57.1` `src/vsp_aero/Solver`)
- `VSP_Edge.C` (`patches/apply_core_fix.py`, **optional**, omitted with `--skip-core-fix`):
  Added `VSPAERO_CORE_MODE` (alias `VSPAERO_DIAG_CORE_MODE`, default `0` =
  unmodified upstream equations) with opt-in partition-invariant smooth vortex
  core regularization $h^2 / (h^2 + r_c^2)$ (mode 2).
- `VSP_Edge.H` (`patches/apply_gpu_accelerator.py`): Exposed read-only static
  edge packing helpers (`VspGpuPackStatic`, `VspGpuTol1`, `VspGpuTol2`).
- `VSP_Solver.H`, `VSP_Solver.C` (`patches/apply_core_fix.py`,
  `patches/apply_gpu_accelerator.py`):
  - Propagated `CoreSizeFactor` to wake cores when
    `VSPAERO_APPLY_CORE_SIZE_FACTOR=1`.
  - Integrated GPU dense-matrix cache (mode 4), matrix-free GPU matvec
    (modes 1–3), GPU final loop/edge velocities, zero-$\Gamma$ skip, GPU
    QuadTree velocity survey, fixed-wake `ForwardInteractionEdgeList` omission
    with CPU on-the-fly fallback, identical-geometry list & matrix reuse across
    `-stab` perturbations, and thread-safe OpenMP parallelization of
    `CreateVortexLoopMatrixPreconditioners`.
- `FastMatrix.C` (`patches/apply_list_optimizations.py`): Added bounding-box
  early skip and distance-first pre-filter in `MergeForwardList`, plus parallel
  direct deduplication in `CreateForwardEdgeList`.
- `CMakeLists.txt` (`patches/apply_gpu_accelerator.py`, `build.sh`): Added
  `GpuMatvec.C` to `vspaero_lib` and `PRIVATE ${CMAKE_DL_LIBS}` on Linux.
