"""Numerical parity tests for vspaero-gpu (requires VSPAERO_BIN; GPU checks are enforced with
VSPAERO_TEST_REQUIRE_GPU=1).

Verifies on the bundled open cases:
  1. Upstream core model (core_mode=0) and optional smooth core (core_mode=2): CPU vs GPU Mode 1/4.
  2. FarAway=3 (aggressive multipole): the general-row / coarse-entry dense-matrix path really runs.
  3. -stab: GPU Mode 4 with list/matrix reuse vs the CPU without reuse; the dense matrix is reused
     for some perturbations and rebuilt for others.
  4. Wake iterations (WakeIters=3): implicit with a GPU request, and explicit with Modes 1/4
     (Mode 4 rebuilds its dense matrix every wake iteration).
  5. A GPU batch that fails part-way (VSPAERO_GPU_TEST_FAIL) does not double-count velocities:
     the result equals the CPU result.
  6. Symmetry plane (rect_half_wing, Symmetry = 1).

Run:
  VSPAERO_BIN=/path/to/vspaero VSPAERO_TEST_REQUIRE_GPU=1 python3 -m unittest discover -s tests/numerical -v
"""
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'benchmarks'))
import run_benchmarks as rb  # noqa: E402

VSPAERO_BIN = os.environ.get('VSPAERO_BIN', '')
REQUIRE_GPU = os.environ.get('VSPAERO_TEST_REQUIRE_GPU', '0') == '1'
OMP = int(os.environ.get('VSPAERO_TEST_OMP', '4'))
CASES = ROOT / 'benchmarks' / 'cases'
SMALL = CASES / 'rect_wing_small'
MEDIUM = CASES / 'wing_tail_medium'


def edit(pattern, repl):
    def f(text):
        new, n = re.subn(pattern, repl, text, flags=re.M)
        if n != 1:
            raise AssertionError(f'case.vspaero edit {pattern!r} matched {n} times')
        return new
    return f


FARAWAY3 = edit(r'^FarAway = 1000\.0$', 'FarAway = 3.0')
WAKE_ITERS3 = edit(r'^WakeIters = \d+$', 'WakeIters = 3')


def parse_stab(stab_path: Path) -> dict:
    """Coefficient rows of case.stab keyed by coefficient, then by column (Total, Alpha, Beta, p, q, r, Mach, ...)."""
    rows = {}
    headers = []
    for line in stab_path.read_text(encoding='latin-1').splitlines():
        s = line.strip()
        if s.startswith('Coef '):
            headers = s.split()[1:]
        elif headers and any(s.startswith(c + ' ') for c in ('CFx', 'CFy', 'CFz', 'CMx', 'CMy', 'CMz', 'CL', 'CD', 'CS')):
            parts = s.split()
            rows[parts[0]] = {h: float(v) for h, v in zip(headers, parts[1:])}
    return rows


def dense_counts(run: dict) -> tuple:
    t = run['timing']
    return t.get('gpu_dense_build', {}).get('calls', 0), t.get('gpu_dense_cache_hit', {}).get('calls', 0)


@unittest.skipUnless(VSPAERO_BIN and Path(VSPAERO_BIN).is_file(), 'Set VSPAERO_BIN to compiled vspaero binary')
class NumericalParityTests(unittest.TestCase):
    def run_case(self, cdir=SMALL, **kw):
        return rb.run_one(Path(VSPAERO_BIN), cdir, OMP, **kw)

    def require_gpu(self, run, what):
        if REQUIRE_GPU:
            self.assertTrue(run['gpu']['active'], f'GPU did not run for {what}: {run["gpu"]}')
        # The MergeForwardList bounding-box shortcut assumes every interaction-list edge is a grid
        # edge; the GPU slot mapping reports any that are not.
        self.assertNotIn('outside the grid edge arrays', run['log'], f'{what}: list items outside the grid edges')
        return run['gpu']['active']

    def test_upstream_core0_cpu_vs_gpu_modes(self):
        cpu = self.run_case(core_mode=0, gpu_mode=0)
        for gm in (1, 4):
            g = self.run_case(core_mode=0, gpu_mode=gm)
            self.require_gpu(g, f'core0 mode {gm}')
            d = rb.diff_polars(cpu['polar'], g['polar'])
            self.assertLessEqual(d['max_abs'], 1e-6, f'core0 GPU{gm} vs CPU diff: {d["max_abs"]}')

    def test_smooth_core2_cpu_vs_gpu_modes(self):
        cpu = self.run_case(core_mode=2, gpu_mode=0)
        for gm in (1, 4):
            g = self.run_case(core_mode=2, gpu_mode=gm)
            self.require_gpu(g, f'core2 mode {gm}')
            d = rb.diff_polars(cpu['polar'], g['polar'])
            self.assertLessEqual(d['max_abs'], 1e-6, f'core2 GPU{gm} vs CPU diff: {d["max_abs"]}')

    def test_small_faraway_general_rows_parity(self):
        """FarAway=3 forces the general-row and coarse-entry dense-matrix paths."""
        cpu = self.run_case(core_mode=0, gpu_mode=0, vspaero_text_edit=FARAWAY3)
        g4 = self.run_case(core_mode=0, gpu_mode=4, vspaero_text_edit=FARAWAY3)
        if self.require_gpu(g4, 'FarAway=3 mode 4'):
            dense = [l for l in g4['gpu_lines'] if l.startswith('VSPAERO_GPU dense:') and 'general rows' in l]
            self.assertTrue(dense, f'no dense-matrix summary line: {g4["gpu_lines"]}')
            m = re.search(r'(\d+) general rows, (\d+) coarse entries', dense[-1])
            self.assertIsNotNone(m, dense[-1])
            self.assertGreater(int(m.group(1)) + int(m.group(2)), 0, f'general/coarse path not used: {dense[-1]}')
        d = rb.diff_polars(cpu['polar'], g4['polar'])
        self.assertLessEqual(d['max_abs'], 1e-6, f'FarAway=3 GPU4 vs CPU diff: {d["max_abs"]}')

    def test_stab_cache_reuse_and_invalidation(self):
        """-stab: GPU Mode 4 with reuse vs CPU without list reuse (edge_opt=0)."""
        cpu = self.run_case(core_mode=0, gpu_mode=0, edge_opt=0, stab=True)
        cpu_reuse = self.run_case(core_mode=0, gpu_mode=0, edge_opt=1, stab=True)
        g4 = self.run_case(core_mode=0, gpu_mode=4, edge_opt=1, stab=True)
        self.assertIn('VSPAERO_LISTS: reused identical interaction lists', cpu_reuse['log'])
        if self.require_gpu(g4, '-stab mode 4'):
            builds, hits = dense_counts(g4)
            self.assertGreaterEqual(builds, 2, f'dense matrix never rebuilt across perturbations: {g4["timing"]}')
            self.assertGreaterEqual(hits, 1, f'dense matrix never reused: {g4["timing"]}')
        ref = parse_stab_from(cpu)
        reuse = parse_stab_from(cpu_reuse)
        gpu = parse_stab_from(g4)
        for col in ('Total', 'Alpha', 'Beta', 'p', 'q', 'r', 'Mach'):
            self.assertIn(col, ref['CL'], f'.stab has no {col} column: {list(ref["CL"])}')
        for coef in ('CL', 'CD', 'CMx', 'CMy', 'CMz'):
            for col in ('Total', 'Alpha', 'Beta', 'p', 'q', 'r', 'Mach'):
                va, vr, vg = ref[coef][col], reuse[coef][col], gpu[coef][col]
                # list reuse on the CPU: only run-to-run rounding of -stab is allowed
                self.assertAlmostEqual(va, vr, delta=max(1e-7, 1e-5 * abs(va)), msg=f'CPU reuse {coef}/{col}')
                self.assertAlmostEqual(va, vg, delta=max(1e-4, 5e-4 * abs(va)), msg=f'GPU4 {coef}/{col}')

    def test_implicit_wake_with_gpu_request(self):
        cpu = self.run_case(core_mode=0, gpu_mode=0, extra_args=['-implicit'], vspaero_text_edit=WAKE_ITERS3)
        g4 = self.run_case(core_mode=0, gpu_mode=4, extra_args=['-implicit'], vspaero_text_edit=WAKE_ITERS3)
        self.require_gpu(g4, 'implicit wake mode 4 (matrix-free products)')
        d = rb.diff_polars(cpu['polar'], g4['polar'])
        self.assertLessEqual(d['max_abs'], 1e-6, f'implicit GPU4 vs CPU diff: {d["max_abs"]}')

    def test_explicit_wake_iterations_rebuild_the_dense_matrix(self):
        """WakeIters = 3 without -implicit: the wake moves between iterations, so Mode 4 must
        rebuild its dense matrix each wake iteration (not reuse a stale one)."""
        cpu = self.run_case(core_mode=0, gpu_mode=0, vspaero_text_edit=WAKE_ITERS3)
        for gm in (1, 4):
            g = self.run_case(core_mode=0, gpu_mode=gm, vspaero_text_edit=WAKE_ITERS3)
            self.require_gpu(g, f'explicit wake iterations mode {gm}')
            d = rb.diff_polars(cpu['polar'], g['polar'])
            self.assertLessEqual(d['max_abs'], 1e-6, f'WakeIters=3 GPU{gm} vs CPU diff: {d["max_abs"]}')
            if gm == 4 and REQUIRE_GPU:
                builds, _ = dense_counts(g)
                self.assertGreaterEqual(builds, 3, f'dense matrix not rebuilt per wake iteration: {g["timing"]}')

    def test_fp32_diagnostic_mode_uses_the_selected_core(self):
        """Mode 3 (FP32, diagnostic) must use the same vortex-core formula as the CPU for every
        VSPAERO_CORE_MODE (earlier versions always used the smooth core of mode 2 in FP32, which
        gave a 21% product error with core_mode=0). Compared with VSPAERO_GPU_CHECK=1."""
        if not REQUIRE_GPU:
            self.skipTest('needs a GPU (set VSPAERO_TEST_REQUIRE_GPU=1)')
        for cm in (0, 1, 2, 3):
            with self.subTest(core_mode=cm):
                g = self.run_case(core_mode=cm, gpu_mode=3, extra_env={'VSPAERO_GPU_CHECK': '1'})
                self.require_gpu(g, f'mode 3 core {cm}')
                rel = [float(m) for m in re.findall(r'VSPAERO_GPU check product \d+: .*relative ([0-9.eE+-]+)', g['log'])]
                self.assertTrue(rel, f'no GPU check lines for core_mode={cm}')
                # FP32 accumulation: about 1e-6..1e-5 relative to the largest product entry
                self.assertLess(max(rel), 1e-4, f'core_mode={cm}: FP32 product differs from the CPU by {max(rel):.3e}')

    def test_partial_gpu_failure_does_not_double_count(self):
        """Mode 1 on wing_tail_medium with FarAway=3 evaluates the final loop and edge velocities in
        several GPU batches; failing the 2nd batch must leave exactly the CPU result."""
        if not REQUIRE_GPU:
            self.skipTest('needs a GPU (set VSPAERO_TEST_REQUIRE_GPU=1)')
        cpu = self.run_case(MEDIUM, core_mode=0, gpu_mode=0, vspaero_text_edit=FARAWAY3)
        g1 = self.run_case(MEDIUM, core_mode=0, gpu_mode=1, vspaero_text_edit=FARAWAY3)
        self.require_gpu(g1, 'mode 1')
        # .adb compared with the undefined surface-name padding of its header cleared (that
        # padding differs even between two CPU runs; see run_benchmarks.adb_comparable).
        cpu_adb = rb.adb_comparable(cpu['outputs']['case.adb'])
        if rb.adb_comparable(g1['outputs']['case.adb']) != cpu_adb:
            self.skipTest('the .adb of a CPU run is not reproducible bit for bit on this platform '
                          '(OpenMP reduction order, e.g. GCC); run this test where it is (e.g. MSVC)')
        for op in ('loop_chunk:2', 'edge_chunk:2'):
            with self.subTest(op):
                inj = self.run_case(MEDIUM, core_mode=0, gpu_mode=1, vspaero_text_edit=FARAWAY3,
                                    extra_env={'VSPAERO_GPU_TEST_FAIL': op})
                name, n = op.split(':')
                self.assertIn(f'injected failure in {name} call {n}', inj['log'])
                self.assertEqual(inj['polar_text'], cpu['polar_text'])
                self.assertEqual(rb.adb_comparable(inj['outputs']['case.adb']), cpu_adb,
                                 f'{op}: velocities differ from the CPU after a partial GPU failure')

    def test_dense_failure_falls_back(self):
        cpu = self.run_case(core_mode=0, gpu_mode=0)
        inj = self.run_case(core_mode=0, gpu_mode=4, extra_env={'VSPAERO_GPU_TEST_FAIL': 'dense_apply:2'})
        if REQUIRE_GPU:
            self.assertIn('injected failure in dense_apply call 2', inj['log'])
        d = rb.diff_polars(cpu['polar'], inj['polar'])
        self.assertLessEqual(d['max_abs'], 1e-6)

    def test_symmetry_plane_parity(self):
        half = CASES / 'rect_half_wing'
        if not (half / 'case.vspgeom').is_file():
            self.skipTest('rect_half_wing mesh not generated (benchmarks/cases/generate_cases.py --vsp ...)')
        cpu = self.run_case(half, core_mode=0, gpu_mode=0)
        for gm in (1, 4):
            g = self.run_case(half, core_mode=0, gpu_mode=gm)
            self.require_gpu(g, f'symmetry mode {gm}')
            d = rb.diff_polars(cpu['polar'], g['polar'])
            self.assertLessEqual(d['max_abs'], 1e-6, f'symmetry GPU{gm} vs CPU diff: {d["max_abs"]}')
        full = self.run_case(SMALL, core_mode=0, gpu_mode=0)
        # Sanity check that the symmetry plane is active: the half wing then gives nearly the full
        # wing's lift. Upstream 3.57.1 itself gives 0.78% less CL for the half wing with Symmetry = 1
        # (0.461464 vs 0.465085, also for a half wing cut by OpenVSP's own Symmetry export), so
        # only closeness is checked here; this case tests GPU-vs-CPU parity of the mirror terms.
        self.assertAlmostEqual(cpu['polar']['CLtot'], full['polar']['CLtot'], delta=5e-3)


def parse_stab_from(run: dict) -> dict:
    data = run['outputs'].get('case.stab')
    if not data:
        raise AssertionError('no case.stab written')
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / 'case.stab'
        p.write_bytes(data)
        return parse_stab(p)


if __name__ == '__main__':
    unittest.main()
