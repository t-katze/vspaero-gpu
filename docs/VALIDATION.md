# Verification & Validation Status

`vspaero-gpu` is **experimental software (`v0.1.0-alpha.2`)**.
Verification against upstream OpenVSP VSPAERO (`OpenVSP_3.57.1`) and validation are ongoing.

Three questions are kept apart:
1. **Upstream parity of this build without the GPU**: with `VSPAERO_GPU_MODE=0`, does this build
   write the same results as an *unmodified* upstream binary (`--upstream-reference`)?
2. **GPU vs CPU parity for the same equations**: do GPU modes 1, 2, 4 match `VSPAERO_GPU_MODE=0`?
3. **Model change**: `VSPAERO_CORE_MODE=2` intentionally changes the vortex-core model and gives
   different coefficients from upstream; it is never mixed into 1 or 2.

---

## Alpha Pre-Release Checklist

Status: **[x]** done with recorded evidence for the current sources, **[~]** done for an earlier
build or only partly, **[ ]** not done.

| # | Check | Status | Evidence / notes |
|---|---|---|---|
| 1 | Upstream parity without GPU (fixed wake, implicit wake, ground effect) | [x] | 2026-12-11, current sources, `VSPAERO_GPU_MODE=0`, `edge_opt=0` and `1`: the `.polar` is byte-identical to an unmodified upstream build of the same compiler. Windows MSVC (default and `-SkipCoreFix`): all three fixed-wake cases, implicit wake, ground effect. Linux GCC 15.2 (default): `rect_wing_small`, `wing_tail_medium`, implicit wake, ground effect (`tests/regression`, `UpstreamParityTests`; set `VSPAERO_UPSTREAM_CASES` to add `wing_tail_large`). |
| 2 | Wake iterations (WakeIters > 1, explicit and `-implicit`) | [x] | `v0.1.0-alpha.1` crashed in both (forward edge list freed twice on the list rebuild), also on the CPU. Current sources, `rect_wing_small`, WakeIters=3: CPU (`edge_opt=0/1`) and GPU Mode 1 write a `.polar` byte-identical to upstream (CLtot 0.464186854613 explicit, 0.464077004035 implicit); Mode 4 rebuilds the dense matrix every wake iteration and matches to the printed digits (only the sign of zeros differs). |
| 3 | GPU vs CPU parity, core modes 0 and 2 | [x] | Current sources on NVIDIA L4 (Linux, NVRTC 13.0) and RTX 4080 SUPER (Windows, NVRTC 12.8): Modes 1 and 4 vs CPU on the bundled cases (core modes 0 and 2), `rect_half_wing`, FarAway=3, wake iterations; Mode 4 on every benchmark case gives a `.polar` identical to the upstream CPU build; Mode 3 (FP32) products within 4e-6 of the CPU for every core mode. |
| 4 | GPU failure part-way does not double-count | [x] | Defect found 2026-12-11 (+35.7% induced velocity sum after a failed 2nd batch); fixed by staging GPU results. With `VSPAERO_GPU_TEST_FAIL=loop_chunk:2` / `edge_chunk:2` (Mode 1, `wing_tail_medium`, FarAway=3) the `.adb` equals the CPU run byte for byte (surface-name padding excluded, see `run_benchmarks.adb_comparable`). RTX 4080 SUPER, Windows. |
| 5 | Dense-matrix reuse and invalidation (`-stab`) | [x] | `rect_wing_small -stab`, Mode 4: `gpu_dense_build` ≥ 2 and `gpu_dense_cache_hit` ≥ 1; every column (Total, Alpha, Beta, p, q, r, Mach) of CL, CD, CMx, CMy, CMz matches the CPU without list reuse. No control-surface case is bundled, so invalidation by a deflection is not tested. |
| 6 | CPU fallback (supersonic, ground effect) | [x] | The ground-effect test of `v0.1.0-alpha.1` never enabled ground effect (upstream reads only `-groundheight`). The current tests check that Mach 1.4 and `-groundheight 2.0` take effect and that a GPU request falls back to the CPU with a byte-identical `.polar`. |
| 7 | Symmetry plane | [x] | `benchmarks/cases/rect_half_wing` (`Symmetry = 1`): GPU Modes 1 and 4 match the CPU and the upstream build (identical `.polar`). Upstream itself gives 0.78% less CL for the half wing than for the full wing. |
| 8 | Official OpenVSP V&V suite comparison | [ ] | Not started; see the references below. |
| 9 | Same-machine CPU vs GPU speed comparison | [x] | Current sources on two machines, each with an unmodified upstream build as reference: Google Colab NVIDIA L4 (`benchmarks/results/colab_l4.json`, with peak RAM) and RTX 4080 SUPER on Windows (`benchmarks/results/windows_rtx4080super.json`). |
| 10 | Benchmark comparison rejects missing / NaN data | [x] | `benchmarks/run_benchmarks.py` validates every `.polar`; unit tests in `tests/integration`. |
| 11 | Colab upload limited to solver inputs, one directory per run | [x] | `colab/colab_vspaero.py`; unit tests in `tests/integration` (run locally with a fake solver; no real Colab run of the current version). |
| 12 | Release history without personal data | [ ] | The release repository must be created with a fresh history and a public (noreply) author address before it is made public. |
| 13 | License & third-party dependency review | [x] | NOSA 1.3 [LICENSE](../LICENSE) identical to upstream, [NOTICE](../NOTICE), [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). |
| 14 | Clean builds, Windows (MSVC) and Linux (GCC) | [x] | 2026-12-11, current sources: Visual Studio 2026 (default, `-SkipCoreFix`, `-UpstreamReference`, NVRTC fetched and verified), Ubuntu GCC 15.2 under WSL2 and GCC 13.3 on Google Colab (default, `--skip-core-fix`, `--upstream-reference`). |
| 15 | GitHub Actions CI | [~] | [.github/workflows/ci.yml](../.github/workflows/ci.yml) builds upstream reference, default and `--skip-core-fix` and runs the CPU and parity tests (GPU tests need a GPU runner). Not yet run for the current sources. |

---

## Recorded results (0.1.0-alpha.2)

Speed and memory tables for both machines are in the [README](../README.md#same-machine-benchmarks-open-cases).

### Google Colab, NVIDIA L4 (Linux, GCC 13.3, CUDA 13.0 / NVRTC 13.0)

- Benchmark ([benchmarks/results/colab_l4.json](../benchmarks/results/colab_l4.json)): four cases,
  core modes 0 and 2, GPU modes 0/1/4, unmodified upstream build as reference, `--require-gpu`.
  Every `.polar` is identical to the upstream one (core mode 0) or to the same-core CPU run (core
  mode 2); every Mode 4 run used the dense-matrix path.
- Tests on the same machine: no-solver 17/17; GPU-required 9/10 passed and 1 skipped (the
  partial-failure test compares `.adb` files bit for bit, which GCC builds do not reproduce, see
  [KNOWN_ISSUES.md](../KNOWN_ISSUES.md)); CPU regression: every `.polar` comparison with upstream
  passed, and the `.adb` comparisons failed because upstream's own `.adb` differs from run to run
  with GCC. The regression tests were then changed to compare `.adb` files only where upstream is
  reproducible and rerun with GCC 15.2 under WSL2: 11/11 passed (6 `.adb` sub-comparisons skipped
  for that reason).

### Workstation, RTX 4080 SUPER (Windows, MSVC, NVRTC 12.8)

- Benchmark ([benchmarks/results/windows_rtx4080super.json](../benchmarks/results/windows_rtx4080super.json)):
  same result as on the L4 (all `.polar` identical to upstream / same-core CPU).
- Tests: no-solver 17/17, CPU regression 11/11 (including the whole `.adb` against upstream,
  apart from the header padding), GPU-required 10/10, for the default and `-SkipCoreFix` builds.

### GPU vs CPU and model difference (both machines)

| Case (loops) | Model | CPU `CLtot` | CPU `CMytot` | GPU Mode 1 / Mode 4 vs CPU | `core2` vs `core0` (coefficients) |
|---|---|---:|---:|---|---|
| `rect_wing_small` (112) | `core_mode=0` | `0.465084763422` | `-0.031378888906` | identical `.polar` | — |
| `rect_wing_small` (112) | `core_mode=2` | `0.466445484291` | `-0.031478859396` | identical `.polar` | up to `1.36e-03` |
| `wing_tail_medium` (3,562) | `core_mode=0` | `0.500000680097` | `-0.157923583587` | identical `.polar` | — |
| `wing_tail_medium` (3,562) | `core_mode=2` | `0.504203474129` | `-0.162498253522` | identical `.polar` | up to `4.58e-03` |
| `wing_tail_large` (8,078) | `core_mode=0` | `0.501146598877` | `-0.158032788784` | identical `.polar` | — |
| `wing_tail_large` (8,078) | `core_mode=2` | `0.504103014624` | `-0.160252677500` | identical `.polar` | up to `3.27e-03` |

Identical printed `.polar` text does not imply bit-identical internal values in Mode 4
(`--fmad=true`, parallel reductions).

### Other observations (not archived as logs)

- **Google Colab Tesla T4** (`sm_75`, 2 vCPU, 12 GiB RAM), `v0.1.0-alpha.1`: the then-current tests
  passed; `wing_tail_medium` baseline `44.86 s` / `3,909 MiB` → Mode 4 `6.52 s` / `1,563 MiB`;
  `wing_tail_large` baseline ran out of memory (`rc=-9`), Mode 4 finished in `21.22 s` / `5,037 MiB`.
- **GTX 1070** (`sm_61`, Windows MSVC, NVRTC 12.8): Modes 1/4, CUBIN caching and `-stab` reuse ran on
  private models that are not part of this repository; with the 0.1.0-alpha.2 sources a private
  full-aircraft case gave a `.polar` identical to the earlier run on the same machine. Not
  reproducible here.

---

## Automated test suites

```bash
# 1. No solver needed: Colab inputs and run scripts, .polar validation, bundled cases
python3 -m unittest discover -s tests/integration -v

# 2. CPU regression, fallbacks, implicit wake, and parity with an unmodified upstream build
VSPAERO_BIN=./dist/vspaero VSPAERO_UPSTREAM_BIN=./dist_upstream/vspaero \
  python3 -m unittest discover -s tests/regression -v

# 3. GPU: parity, dense reuse, implicit wake, failure injection, symmetry (needs a GPU)
VSPAERO_BIN=./dist/vspaero VSPAERO_TEST_REQUIRE_GPU=1 python3 -m unittest discover -s tests/numerical -v
```

---

## Official OpenVSP V&V references

Validation against OpenVSP's official V&V studies is the main remaining milestone before leaving
`alpha`. Results can be submitted with the
[Validation Report issue template](../.github/ISSUE_TEMPLATE/validation_report.md):

- [OpenVSP V&V studies (`report.md`)](https://github.com/OpenVSP/OpenVSP/blob/main/examples/scripts/python_scripts/report.md)
- [OpenVSP master V&V script (`Master_VSP_VV_Script.vspscript`)](https://github.com/OpenVSP/OpenVSP/blob/main/examples/scripts/Master_VSP_VV_Script.vspscript)
- [NASA: OpenVSP VSPAERO basics](https://www.nasa.gov/reference/openvsp-vspaero-basics/)
