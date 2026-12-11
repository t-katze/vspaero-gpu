# vspaero-gpu Architecture

This document describes the numerical and systems architecture of `vspaero-gpu` (derivative of OpenVSP 3.57.1 `src/vsp_aero/Solver`).

## 1. Design Principles

1. **Preserve FP64 Numerical Fidelity & Separate Model Changes**: Never trade away aerodynamic fidelity via FP32 Biot–Savart kernels. Mode 1 (`--fmad=false`) matches CPU summation order; Mode 4 performs FP64 dense operator assembly and FP64 `double2` DGEMV (`--fmad=true`). All four vortex-core modes (`VSPAERO_CORE_MODE=0..3`, with upstream `core_mode=0` as the default) are supported directly on GPU via compile-time `-DVSPAERO_CORE_MODE=<m>` NVRTC specialization (and `--skip-core-fix` / `-SkipCoreFix` builds omit the optional vortex-core patch entirely).
2. **Zero Build-Time CUDA Dependency**: `GpuMatvec.C` dynamically loads `nvcuda.dll` / `libcuda.so.1` and `nvrtc64_120_0.dll` / `libnvrtc.so.13` / `libnvrtc.so.12` at runtime, compiles embedded CUDA C++ kernels via NVRTC for the exact `sm_XY` of the active GPU, and caches the resulting CUBIN on disk keyed by `(arch, core_mode, fmad, nvrtc_version, kernel_source_hash)`.
3. **Attack Every Phase (Amdahl's Law)**: Once GMRES matvec is accelerated on GPU, previously secondary phases dominate total runtime: interaction list construction, edge-velocity evaluation, QuadTree velocity survey, and block-LU preconditioner assembly. `vspaero-gpu` addresses all of them.

## 2. Core Optimizations

### 2.1 Exact FP64 Dense Influence-Matrix Cache (Mode 4)

For steady subsonic fixed-wake solves, VSPAERO's `DoForwardMatrixMultiply(vec_in, vec_out)` is a pure linear operator on surface loop circulations $x \in \mathbb{R}^{N_{\text{surf}}}$:

1. **Linear Edge-Strength Map $B$**:
   - Fine surface loops map directly to themselves ($x_l$).
   - Wake loops inherit $\pm(x_{\text{LoopL}} - x_{\text{LoopR}})$ from their parent trailing edge.
   - Coarse multigrid loops average their descendant fine loops.
   - Each vortex edge $e$ takes a linear combination of its left/right loop circulations (scaled by `StallFactor * VortexStretchingRatio` for wake edges).
   - Building $B^T$ (`NSurf` sparse rows over compressed `ActiveSlot` indices `0..NumActive-1`) takes <0.1 s on CPU.
2. **ActiveSlot Compression & L2-Friendly Strip Contraction**:
   - Only active edges with non-zero rows in $B$ are gathered into a dense GPU array `dEfAct` (`16 doubles` per edge, precomputing $\beta = \sqrt{1 - (K_T M)^2}$, $u_y = \beta v$, $u_z = \beta w$, $r_c^2 |\mathbf{u}|^2$, unit $C_G$, and tolerance thresholds).
   - For each strip of `strip` surface rows (`16`–`32`), the GPU builds row-slices $W_{\text{strip}} \in \mathbb{R}^{\text{strip} \times N_{\text{active}}}$ and contracts $M_{\text{strip}} = W_{\text{strip}} B$ via `contract_w_to_m_f64`.
3. **Nearly-FullMG Sparse-Diff Representation**:
   - When `FarAway` is large (common in high-accuracy panel analyses), each fine loop interacts with >99% of all `MGLevel` edges.
   - Instead of transferring gigabytes of CSR column indices over PCIe, `VspEnsureSlots` records only the tiny sorted list of omitted MG edges (`MissSlot`, typically ~100–200 ints/row) and extra coarse edges (`ExtraSlot`, typically ~5–30 ints/row) for any row covering $\ge 75\%$ of `MGLevel` edges (with duplicate-free verification).
   - `AddDenseNearFullMGRows` uploads all row metadata and diff lists **once**, then pipelines strips back-to-back with zero host-device sync inside the loop:
     1. `build_w_full_strip_f64`: loads edge constants once into registers, target/normal strips into `__shared__` memory, and writes 100% coalesced `WStrip`.
     2. `patch_w_diff_strip_f64`: zeros `MissAct` entries and computes `ExtraAct` entries (after zeroing the coarse tail if needed).
     3. `contract_w_to_m_f64`: accumulates into $M$.
   - Rows below the 75% threshold (e.g., small `FarAway` aggressive multipole) use `build_w_general_strip_f64` with a 2D CUDA grid `(blocksPerRow, nr)` to saturate all SMs.
4. **Vectorized `double2` DGEMV**:
   - Each row of $M$ is padded to even pitch (`16`-byte aligned). `dgemv_f64` assigns 1 warp (32 lanes) per row, 4 warps per block, loading `double2` pairs with FMA and warp-shuffle reduction (`__shfl_down_sync`).
   - On tested large meshes (8k–22k loops), GMRES DGEMV becomes bandwidth-bound and completes in a small fraction of a second per solve on modern GPUs.
5. **Multi-Solve Caching (`-stab`)**:
   - The dense matrix is keyed by a 64-bit FNV-1a hash of `NSurf`, `ns`, `DoSymmetryPlaneSolve`, `Mach`, `MGLevel`, `gListGeomHash`, the list generation, control-surface deflections, wake-sheet core widths, node coordinates, loop centroids/normals/surface IDs, stall/stretching factors, and the core width and Kármán–Tsien factor of every edge. The core widths are updated on every product, as upstream does.
   - Stability perturbations with identical geometry/wake/Mach (e.g., $p, q, r$) reuse the cached GPU matrix; `VSPAERO_TIMING=1` reports the number of builds (`gpu_dense_build`) and reuses (`gpu_dense_cache_hit`).

### 2.2 Fixed-Wake Memory Reduction & On-the-Fly Edge Velocities

- Upstream VSPAERO builds both `ForwardInteractionLoopList` and `ForwardInteractionEdgeList`. The edge list consumes $O(E^2)$ memory (~18 GiB at 22k loops) yet in fixed-wake non-adjoint runs is only read once by `CalculateEdgeVelocities`.
- With `VSPAERO_EDGE_LIST_OPT=1`, `CreateForwardEdgeList` is skipped for fixed-wake non-adjoint runs, cutting peak host RAM by **50–65%**.
- `VspGpuFinalEdgeVelocities` reconstructs per-edge adjacent loop topology (`First[g]`, `Second[g]`) in <0.1 s:
  - When both adjacent loops are `NearFullMG`, the edge's omitted MG set is the sorted **intersection** of the two tiny `MissSlot` vectors and its extra set is the sorted **union** of the two `ExtraSlot` vectors.
  - `EvalAllEdgesEdgeWithDiffBatch` evaluates all fine edges via shared-memory tiled `eval_all_edges_edge_f64` (128-edge tiles) and applies `patch_edge_diff_f64` in-place on GPU.
  - On tested open cases (`wing_tail_large`, 8,078 loops), `final_edge_velocities` drops from ~5.7 s on 12-core CPU to ~0.35 s on NVIDIA L4.
- If GPU is disabled, a CPU OpenMP on-the-fly fallback computes exact per-edge velocities without ever materializing `ForwardInteractionEdgeList`.
- Initial zero-$\Gamma$ residual passes skip both loop and edge velocity evaluations identically.
- GPU results of the final loop/edge velocities and of the QuadTree survey are kept in staging arrays and added to the solver data only after every GPU batch succeeded. If a batch fails, the GPU is disabled and the upstream CPU code computes the complete result from untouched data.

### 2.3 GPU QuadTree Velocity Survey

- Upstream `CalculateQuadTreeVelocitySurvey` builds a multipole interaction list for every survey point (`CreateInteractionList`: fine edges nearby, agglomerated coarse edges far away) and replaces the velocity by an average of the neighbouring loop velocities for points close to the surface.
- `VspGpuQuadTreeSurvey` keeps the near-surface rule (evaluated over the level-1 surface edges) but sums **every** `MGLevel` edge directly for the other points, batched through `EvalAllEdgesLoopBatch` (shared-memory tiled FP64). This is not the upstream algorithm: far-field survey values differ slightly (no multipole approximation). `VSPAERO_GPU_QUADTREE=0` keeps the upstream survey. On `wing_tail_large` the survey went from ~3.0 s on a 12-core CPU to ~0.08 s on an NVIDIA L4.

### 2.4 FastMatrix & Preconditioner Optimizations

- **`MergeForwardList`**: adds $O(1)$ bounding-box overlap check and distance-first pre-filter before allocating/scanning edge lists.
- **`CreateForwardEdgeList`** (when needed for implicit wake or adjoint): replaced sequential list merging with parallel direct deduplication using per-thread timestamp arrays.
- **`VspTryReuseInteractionLists`**: hashes loop/edge geometry, `FarAway`, `MGLevel`, and supersonic `Mach` to reuse interaction lists unchanged across identical-geometry `-stab` perturbations.
- **`CreateVortexLoopMatrixPreconditioners`**: replaced thread-unsafe mutation of `Edge.Gamma() = ±1` with `pVelocity_pGamma`, enabling bit-identical `#pragma omp parallel for` assembly across all preconditioner blocks.
- **`FAST_MATRIX` list state**: the constructor initializes the forward edge-list count/pointer, and `DeleteForwardEdgeList` resets pointer, capacity and count together. Upstream left the capacity set, so the rebuild of the interaction lists (every implicit-wake iteration) freed the same array twice.

## 3. Runtime loading and caching

- **Windows**: `nvcuda.dll` and `nvrtc64_120_0.dll` are loaded with `LoadLibraryExA` restricted to the application directory and System32 (never the current directory or `PATH`); other NVRTC locations are loaded only by absolute path (`VSPAERO_NVRTC_LIBRARY`, `%CUDA_PATH%\bin`).
- **Linux**: `libcuda.so.1`; NVRTC 13, then 12, then the unversioned library. If one NVRTC cannot build the kernels for the GPU, the next is tried.
- **CUBIN cache**: per user (`%LOCALAPPDATA%\VspAeroGpuCache`; Linux `$XDG_CACHE_HOME/vspaero-gpu` or `~/.cache/vspaero-gpu`, mode 0700, used only if owned by the user and not group/other writable). Entries carry a checksummed header and are written via a temporary file and rename. Keyed by architecture, core mode, FMA setting, NVRTC version and kernel-source hash.
