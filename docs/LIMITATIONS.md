# Limitations and Scope

`vspaero-gpu` is **experimental software** for research, evaluation, and community
verification. It is **not** certified or validated for safety-critical or production design.

## What the tests and benchmarks show, and what they do not

- They show that this build solves the **same equations as upstream VSPAERO**: with the GPU off,
  the `.polar` matches an unmodified upstream build byte for byte (and, with MSVC, the whole
  `.adb` apart from the header padding; with GCC upstream's own `.adb` varies in the last bits
  from run to run), and the GPU modes match the CPU to the printed digits, on the bundled cases.
- The bundled cases are **thin lifting surfaces** (rectangular wing, half wing, wing + tails) at
  Mach 0.3 and 4° angle of attack, used as **difference tests** between configurations. They are
  not an aerodynamic validation: grid, GMRES and wake convergence, thick bodies and wing–body
  junctions, wind-tunnel data, stall and post-stall behaviour, and absolute drag are outside what
  they test. VSPAERO's own accuracy and limits apply unchanged; see the
  [OpenVSP V&V studies](https://github.com/OpenVSP/OpenVSP/blob/main/examples/scripts/python_scripts/report.md)
  and [NASA's VSPAERO overview](https://www.nasa.gov/reference/openvsp-vspaero-basics/).
- "Steady subsonic ($M < 1$)" is where the GPU path runs, not a range in which accuracy is
  guaranteed (transonic flow, separation and high angles of attack are not modelled by the
  GPU work and are only as good as upstream VSPAERO).
- The benchmark runner compares coefficients; it does not read residual histories or check wake
  or stall-model convergence. Two unconverged runs can agree.

## Where the GPU is used

| Analysis feature | GPU Mode 1 | GPU Mode 2 | GPU Mode 4 | Notes |
|---|---|---|---|---|
| Steady subsonic ($M < 1$), fixed wake | GPU | GPU | GPU (dense matrix) | Primary tested path |
| Symmetry plane (`Symmetry = 1` in `.vspaero`; 3.57.1 reads an integer) | GPU | GPU | GPU | Mirror evaluation in the kernels; tested with `benchmarks/cases/rect_half_wing` (GPU vs CPU and vs upstream). Upstream itself gives about 0.3–0.8% less CL and a small side force for the half wing than for the full wing, so the half-wing case is compared with itself, not with the full wing |
| Stability derivatives (`-stab`), subsonic | GPU | GPU | GPU | Lists reused for identical geometry; dense matrix reused only when its key (geometry, wake, Mach, core widths, KT factors, stall factors) is unchanged |
| QuadTree velocity survey | CPU (upstream) | GPU | GPU | **Different algorithm**: the GPU sums every edge directly, upstream uses the multipole interaction lists; far-field survey values differ slightly (`wing_tail_medium`, 988 survey points: with FarAway=100 up to 0.0017 m/s at 100 m/s, Cp up to 3.3e-5; with FarAway=1000 equal to the printed digits). `VSPAERO_GPU_QUADTREE=0` keeps the upstream survey. Coefficients are not affected. |
| Optional smooth core (`VSPAERO_CORE_MODE=2`) | GPU | GPU | GPU | Opt-in model change (see caveat 7); refused for adjoint/optimization runs |
| Implicit wake (`-implicit`, WakeIters > 1) | GPU (surface vorticity part) | GPU (surface vorticity part) | Mode 2 products | No dense matrix; wake and stall terms on the CPU |
| Supersonic ($M \ge 1$) | CPU | CPU | CPU | |
| Ground effect (`-groundheight`) | CPU | CPU | CPU | Upstream enables ground effect only with this command-line option |
| Time-accurate unsteady | CPU | CPU | CPU | |
| Adjoint / optimization | CPU | CPU | CPU | `ForwardInteractionEdgeList` kept |

## Numerical caveats

1. **FP64 is not bit identity**: Mode 4 uses `--fmad=true`, dense contraction and parallel
   reductions; identical printed `.polar` text does not prove identical internal values. Use
   `VSPAERO_GPU_CHECK=1`, Mode 1, or the CPU to audit a configuration.
2. **Mode 1 and the CPU**: Mode 1 follows the CPU operation order without FMA. The CPU build may
   itself contract to FMA (e.g. GCC on aarch64 or with `-march=native`), in which case the two
   differ in the last bits.
3. **VRAM**: Mode 4 needs about $8 N_{\text{surf}}^2$ bytes; without enough free VRAM it uses
   Mode 2.
4. **Compilers**: MSVC and GCC builds can differ at ULP level in the CPU math library.
5. **OpenVSP version**: targets `OpenVSP_3.57.1` (`src/vsp_aero/Solver`, byte-identical in
   3.55.0–3.57.1). Later upstream releases may need patch updates; the patch scripts stop if an
   expected source line is not found exactly once.
6. **`VSPAERO_CORE_MODE` 1–3** change only the forward Biot–Savart integral (`Fint`); the
   gradient integrals are upstream. Adjoint and optimization runs therefore refuse these modes.
7. **What `VSPAERO_CORE_MODE=2` does and does not do**: the factor $h^2/(h^2+r_c^2)$ (the
   $n=1$ Vatistas / Scully-type regularization) is the same for every collinear piece of a straight
   vortex line with one core radius, so splitting such a line no longer changes the induced
   velocity, and on a scaled rectangular wing the coefficients no longer depend on the scale.
   It does not make a solution grid-converged: the wake core radius itself follows the spanwise
   discretization, surface edges keep upstream's numerical thresholds, and the result depends on
   the radius (on a 480-loop rectangular AR=6 wing at 4°, scaling the radius by 0.5–2 with
   `VSPAERO_APPLY_CORE_SIZE_FACTOR=1` changed CDiw by about 4%). There is no evidence that this
   radius represents the viscous core of a real wake. Mode 0 (upstream) stays the default.
8. **Mode 3 (FP32)** is a diagnostic mode for the GMRES products only (final velocities use FP64).
   Since 0.1.0-alpha.2 it uses the selected `VSPAERO_CORE_MODE` (earlier versions always used the
   smooth core in FP32). Do not use it for results.
