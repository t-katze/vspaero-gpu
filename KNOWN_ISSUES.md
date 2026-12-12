# Known Issues

This project is **experimental software**. Review these issues before using results in any study.

## 0. Fixed on 2026-12-11 (after `v0.1.0-alpha.1`)
Verified on 2026-12-11 with the current sources (Windows MSVC + RTX 4080 SUPER, Linux GCC 15.2);
see [docs/VALIDATION.md](docs/VALIDATION.md).
- **Every run with WakeIters > 1 crashed** (explicit wake iterations as well as `-implicit`, also
  with the GPU and the list optimizations off): the forward edge interaction list was freed twice
  when the lists were rebuilt for the next wake iteration. `FastMatrix.C` is now patched to
  initialize and reset the list state; the CPU result is byte-identical to upstream again.
- **A GPU step failing part-way double-counted velocities**: results of completed GPU batches were
  already added when the CPU recomputed everything. GPU results are now staged and applied only
  after all batches succeed (final loop/edge velocities, QuadTree survey).
- **Ground-effect regression test did not enable ground effect** (it used a `.vspaero` keyword that
  upstream does not read; upstream uses `-groundheight`).
- **Colab packaging** sent `case.*` files that are not solver inputs and missed control-surface tag
  files not named `case.*`; concurrent or reconnected runs shared one remote directory.
- **CUBIN cache** used a shared temporary directory on Linux; the Windows NVRTC DLL could be
  picked up from the current directory.
- **`get_nvrtc.ps1` could not download NVRTC** (wrong PyPI URL and SHA-256); the Windows build
  failed on any machine without the DLLs already in place.
- **Mode 3 (FP32 diagnostic) ignored `VSPAERO_CORE_MODE`** and always used the smooth core of
  mode 2 in its products (a 21% product difference with the default core mode 0).
- **The benchmark runner counted a Mode 4 run that fell back to matrix-free products (not enough
  VRAM) as a Mode 4 measurement**; it now records the product path (`matvec_path`) and, with
  `--require-gpu`, fails such runs.

## 1a. `.adb` header padding (upstream) is cleared since 0.1.0-alpha.2
- Upstream writes each surface name into a fixed 100-byte field from an uninitialized stack
  buffer, so the bytes after the name differ from run to run (and could carry whatever was on the
  stack). vspaero-gpu clears that buffer, so its `.adb` headers are the same from run to run. To
  compare with `.adb` files written by upstream (or by earlier versions), use
  `benchmarks/run_benchmarks.adb_comparable()`, which clears only that padding.
- The solution part of the `.adb` is reproducible bit for bit only where the OpenMP reductions
  keep a fixed order. With MSVC (Windows) two runs gave identical files; with GCC's libgomp
  (Linux) even two runs of unmodified upstream differed in the last bits of some doubles
  (circulations, edge forces, loop velocities), while the `.polar` stayed identical. The tests
  compare the `.adb` bit for bit only where upstream itself is reproducible. Other upstream
  binary outputs with fixed-size text fields (e.g. the WOPWOP acoustics files) were not checked.
- Supersonic cases can amplify that last-bit variation into the printed coefficients. On GitHub
  Actions (2026-12-12), two CPU runs of the bundled `rect_wing_small` case at Mach 1.4 gave
  CLtot 0.272330 and 0.272333, and in a rerun 0.267238 and 0.269172; on a Windows (MSVC) machine and
  on a WSL2 Ubuntu (GCC 15.2) machine the same case repeated to every digit (CLtot 0.272332833051 in
  more than 100 runs at 1-8 threads, unmodified upstream and vspaero-gpu alike, also with different heap/stack
  fill patterns and environment sizes). The CPU regression test therefore accepts the GPU request's
  CPU fallback when it matches any of three CPU runs; if it matches none, it reruns unmodified
  upstream and fails only if upstream repeats exactly while vspaero-gpu does not (otherwise it
  skips with the counts). On GitHub Actions (run 48948832941) unmodified upstream also gave three
  different results in three runs, so the variation is an upstream property of that machine.
- With Mode 4, values that are zero in theory (e.g. side force of a symmetric wing) can print as
  `-0.000000000000` instead of `0.000000000000`; the numbers are equal.

## 1. Non-bit-identical rounding in Mode 4 (expected)
- `VSPAERO_GPU_MODE=4` uses `--fmad=true`, dense assembly ($M = W B$) and warp-reduced DGEMV in
  FP64. Printed `.polar` tables match on the tested cases, while `-stab` finite differences can
  differ by about $10^{-6}$–$10^{-4}$ (upstream `-stab` itself varies slightly from run to run).
- Use `VSPAERO_GPU_MODE=1` or `VSPAERO_GPU_CHECK=1` to audit parity with the CPU.

## 2. Scope of GPU acceleration
- Steady, subsonic ($M < 1$), no ground effect. Supersonic, ground effect, time-accurate and
  adjoint solves run on the CPU. Implicit wake uses matrix-free GPU products, not the dense matrix.

## 3. Dense-matrix VRAM limit in Mode 4
- $\approx 8 N_{\text{surf}}^2$ bytes (~1.7 GiB for 15k loops, ~3.7 GiB for 22k, ~7.5 GiB for 31k).
  Without enough free VRAM the solver uses Mode 2 (log: `matrix-free fallback`); the results are
  correct, but the run is then not a Mode 4 timing.

## 4. QuadTree survey algorithm on the GPU
- The GPU survey (Modes 2 and 4) sums all edges directly; upstream uses multipole interaction
  lists. Far-field survey values differ slightly: on `wing_tail_medium` (988 survey points,
  100 m/s) by up to 0.0017 m/s (RMS 0.0003 m/s, Cp up to 3.3e-5) with FarAway=100, and not at all
  in the printed digits with FarAway=1000. `VSPAERO_GPU_QUADTREE=0` keeps the upstream survey.
  Aerodynamic coefficients are not affected. These numbers come from one case; they are not a
  bound for other geometries.

## 5. Optional vortex-core regularization (`VSPAERO_CORE_MODE=2`)
- Changes the vortex-core model; results intentionally differ from upstream `core_mode=0`.
- Adjoint and optimization runs refuse core modes other than 0.

## 6. Linux NVRTC selection
- NVRTC 13 is tried first; if it cannot build kernels for the GPU (CUDA 13 dropped sm_5x/6x/70),
  NVRTC 12 is tried next. `VSPAERO_NVRTC_LIBRARY` selects a library explicitly.

## 7. Google Colab CLI
- `google-colab-cli` can drop its websocket. `colab/colab_vspaero.py` reconnects to the same run
  (the solver runs as a detached job with its own status file) instead of starting it again;
  `collect --run-id` downloads a finished run later. Since the change after 0.1.0-alpha.2 the
  build in `init` runs the same way (before, a dropped connection stopped the build).
- An idle Colab runtime is deleted with its disk (build, runs, unfetched results); a session is
  visible only to the `colab` client that created it (native Windows `colab.exe` or WSL2).
- Headless Linux / WSL2 needs a keyring backend such as `keyrings.alt`
  (`uv tool install google-colab-cli --with keyrings.alt`) to keep the OAuth token.
