"""CPU regression and fallback tests (safe on CPU-only CI runners; GPU checks run when a GPU is present).

Verifies, on the bundled open cases:
  1. VSPAERO_EDGE_LIST_OPT=1 matches VSPAERO_EDGE_LIST_OPT=0 on the CPU.
  2. Supersonic (Mach 1.4) and ground effect (`-groundheight`, the only switch upstream 3.57.1
     reads) really change the solution, and a GPU request falls back to the CPU with the same .polar.
  3. Implicit wake with WakeIters=3 (`-implicit`), which rebuilds the interaction lists every wake
     iteration, finishes on the CPU with and without the list optimizations.
  4. With VSPAERO_UPSTREAM_BIN (an unmodified OpenVSP 3.57.1 vspaero, e.g. from
     `build.sh --upstream-reference`), this build with the GPU off writes byte-identical .polar
     files on the fixed-wake cases and on the implicit-wake case.

Run:
  VSPAERO_BIN=/path/to/vspaero [VSPAERO_UPSTREAM_BIN=/path/to/upstream/vspaero] \\
      python3 -m unittest discover -s tests/regression -v
"""
import os
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'benchmarks'))
import run_benchmarks as rb  # noqa: E402

VSPAERO_BIN = os.environ.get('VSPAERO_BIN', '')
UPSTREAM_BIN = os.environ.get('VSPAERO_UPSTREAM_BIN', '')
OMP = int(os.environ.get('VSPAERO_TEST_OMP', '2'))
CASES = ROOT / 'benchmarks' / 'cases'
SMALL = CASES / 'rect_wing_small'


def edit(pattern, repl):
    """case.vspaero edit that fails the test if the pattern is not found exactly once."""
    def f(text):
        new, n = re.subn(pattern, repl, text, flags=re.M)
        if n != 1:
            raise AssertionError(f'case.vspaero edit {pattern!r} matched {n} times')
        return new
    return f


WAKE_ITERS3_EDIT = edit(r'^WakeIters = \d+$', 'WakeIters = 3')


@unittest.skipUnless(VSPAERO_BIN and Path(VSPAERO_BIN).is_file(), 'Set VSPAERO_BIN to compiled vspaero binary')
class CpuFallbackRegressionTests(unittest.TestCase):
    def run_case(self, cdir=SMALL, **kw):
        return rb.run_one(Path(VSPAERO_BIN), cdir, OMP, **kw)

    def assert_fell_back(self, gpu_run):
        """If this machine has a GPU, a GPU request must log the CPU fallback (no GPU phases)."""
        g = gpu_run['gpu']
        self.assertFalse(g['gpu_phases'], f'GPU phases ran in a CPU-only regime: {g}')
        if g['banner']:
            self.assertTrue(g['cpu_fallback_logged'], f'GPU banner without the CPU-fallback message: {g["lines"]}')

    def test_edge_list_opt_matches_upstream_list_on_cpu(self):
        for cdir in (SMALL, CASES / 'wing_tail_medium'):
            with self.subTest(cdir.name):
                ref = self.run_case(cdir, core_mode=0, gpu_mode=0, edge_opt=0)
                opt = self.run_case(cdir, core_mode=0, gpu_mode=0, edge_opt=1)
                self.assertEqual(ref['polar_text'], opt['polar_text'], rb.diff_polars(ref['polar'], opt['polar']))

    def test_supersonic_falls_back_to_cpu_cleanly(self):
        mach = edit(r'^Mach = 0\.300000$', 'Mach = 1.400000')
        cpu = [self.run_case(core_mode=0, gpu_mode=0, vspaero_text_edit=mach)]
        g4 = self.run_case(core_mode=0, gpu_mode=4, vspaero_text_edit=mach)
        self.assertEqual(cpu[0]['polar']['Mach'], 1.4)
        self.assert_fell_back(g4)
        if g4['polar_text'] == cpu[0]['polar_text']:
            return
        # The GPU request falls back to the very same CPU code, so a difference means the CPU solution
        # itself is not reproducible on this machine. On GitHub Actions (2026-12-12) two CPU runs of this
        # Mach 1.4 case gave CLtot 0.272330 and 0.272333, then 0.267238 and 0.269172; on other Linux and
        # Windows machines it repeats to every digit. Tell an upstream property from a vspaero-gpu one:
        cpu += [self.run_case(core_mode=0, gpu_mode=0, vspaero_text_edit=mach) for _ in range(2)]
        if g4['polar_text'] in {c['polar_text'] for c in cpu}:
            return
        ours = {c['polar_text'] for c in cpu}
        if len(ours) == 1:
            self.fail('the GPU request (CPU fallback) differs from three identical CPU runs:\n'
                      + rb.diff_polars(cpu[0]['polar'], g4['polar']))
        if not UPSTREAM_BIN:
            self.skipTest(f'the CPU solution of this supersonic case is not reproducible here ({len(ours)} different '
                          'results in 3 runs); set VSPAERO_UPSTREAM_BIN to check whether upstream behaves the same')
        upstream = {rb.run_one(Path(UPSTREAM_BIN), SMALL, OMP, core_mode=0, gpu_mode=0, edge_opt=0,
                               vspaero_text_edit=mach)['polar_text'] for _ in range(3)}
        if len(upstream) == 1:
            self.fail(f'vspaero-gpu gives {len(ours)} different results in 3 CPU runs of this supersonic case '
                      'while unmodified upstream repeats exactly')
        self.skipTest(f'the supersonic CPU solution is not reproducible on this machine, also with unmodified '
                      f'upstream ({len(ours)} and {len(upstream)} different results in 3 runs each)')

    def test_ground_effect_changes_the_solution_and_falls_back_to_cpu(self):
        free = self.run_case(core_mode=0, gpu_mode=0)
        cpu = self.run_case(core_mode=0, gpu_mode=0, extra_args=['-groundheight', '2.0'])
        g4 = self.run_case(core_mode=0, gpu_mode=4, extra_args=['-groundheight', '2.0'])
        self.assertNotEqual(free['polar_text'], cpu['polar_text'], 'ground effect was not enabled')
        self.assertGreater(abs(cpu['polar']['CLtot'] - free['polar']['CLtot']), 1e-4)
        self.assertEqual(cpu['polar_text'], g4['polar_text'])
        self.assert_fell_back(g4)

    def test_implicit_wake_rebuilds_lists_without_crashing(self):
        results = {}
        for eo in (0, 1):
            results[eo] = self.run_case(core_mode=0, gpu_mode=0, edge_opt=eo,
                                        extra_args=['-implicit'], vspaero_text_edit=WAKE_ITERS3_EDIT)
        self.assertEqual(results[0]['polar_text'], results[1]['polar_text'])
        # Reference from an unmodified OpenVSP 3.57.1 build (Windows MSVC, OMP 4):
        # CLtot 0.464077004035, CDtot 0.022932733474, CMytot -0.030733289362. The tolerance only
        # allows for compiler/thread-count rounding; exact parity is checked by UpstreamParityTests.
        self.assertAlmostEqual(results[0]['polar']['CLtot'], 0.464077004035, delta=1e-6)
        self.assertAlmostEqual(results[0]['polar']['CDtot'], 0.022932733474, delta=1e-6)
        self.assertAlmostEqual(results[0]['polar']['CMytot'], -0.030733289362, delta=1e-6)

    def test_explicit_wake_iterations_rebuild_lists_without_crashing(self):
        """WakeIters = 3 without -implicit also rebuilds the interaction lists every wake
        iteration; v0.1.0-alpha.1 crashed there too (double free), also on the CPU."""
        results = {}
        for eo in (0, 1):
            results[eo] = self.run_case(core_mode=0, gpu_mode=0, edge_opt=eo, vspaero_text_edit=WAKE_ITERS3_EDIT)
        self.assertEqual(results[0]['polar_text'], results[1]['polar_text'])
        # Unmodified OpenVSP 3.57.1 (Windows MSVC): CLtot 0.464186854613; tolerance as above.
        self.assertAlmostEqual(results[0]['polar']['CLtot'], 0.464186854613, delta=1e-6)

    def test_adb_header_is_deterministic(self):
        """vspaero-gpu clears the surface-name fields of the .adb header (upstream leaves stack
        bytes after the name), so the header is the same from run to run and its padding is zero.
        The solution part is not compared here: with GCC's OpenMP, upstream's parallel reductions
        change the last bits of some doubles from run to run (seen with unmodified upstream too)."""
        a = self.run_case(CASES / 'wing_tail_medium', core_mode=0, gpu_mode=0)['outputs']['case.adb']
        b = self.run_case(CASES / 'wing_tail_medium', core_mode=0, gpu_mode=0)['outputs']['case.adb']
        h = rb.adb_header_length(a)
        self.assertEqual(a[:h], b[:h], '.adb headers differ between two runs')
        self.assertEqual(a[:h], rb.adb_comparable(a)[:h], 'surface-name padding is not zero')

    def test_core_mode_is_refused_for_adjoint_runs(self):
        """core_mode != 0 changes only the forward integral; adjoint/gradient runs must refuse it."""
        try:
            self.run_case(core_mode=0, gpu_mode=0, extra_args=['-adjoint'])
        except (RuntimeError, rb.PolarError) as exc:
            self.skipTest(f'-adjoint does not run on this case: {str(exc)[:200]}')
        try:
            self.run_case(core_mode=2, gpu_mode=0, extra_args=['-adjoint'])
        except RuntimeError as exc:
            self.assertIn('VSPAERO_CORE_MODE=2 changes only the forward vortex-core model', str(exc))
            return
        # --skip-core-fix builds have no core modes: VSPAERO_CORE_MODE is ignored there.
        a = self.run_case(core_mode=0, gpu_mode=0)
        b = self.run_case(core_mode=2, gpu_mode=0)
        self.assertEqual(a['polar_text'], b['polar_text'],
                         'core_mode=2 changed the result but the adjoint run was not refused')


@unittest.skipUnless(VSPAERO_BIN and Path(VSPAERO_BIN).is_file() and UPSTREAM_BIN and Path(UPSTREAM_BIN).is_file(),
                     'Set VSPAERO_BIN and VSPAERO_UPSTREAM_BIN (unmodified upstream vspaero)')
class UpstreamParityTests(unittest.TestCase):
    """This build with the GPU off must write the same .polar bytes as unmodified upstream."""

    def compare(self, cdir, **kw):
        up = rb.run_one(Path(UPSTREAM_BIN), cdir, OMP, core_mode=0, gpu_mode=0, edge_opt=0, **kw)
        for eo in (0, 1):
            with self.subTest(case=cdir.name, edge_opt=eo):
                mine = rb.run_one(Path(VSPAERO_BIN), cdir, OMP, core_mode=0, gpu_mode=0, edge_opt=eo, **kw)
                self.assertEqual(up['polar_text'], mine['polar_text'], rb.diff_polars(up['polar'], mine['polar']))
                # The whole .adb (loop velocities, Cp, ...) also matches, apart from the padding
                # of the surface-name fields that upstream fills from an uninitialized buffer.
                # Where upstream itself is not deterministic (GCC's OpenMP reductions change the
                # last bits of some doubles from run to run), only the .polar is compared.
                if 'case.adb' in up['outputs']:
                    ua = rb.adb_comparable(up['outputs']['case.adb'])
                    ma = rb.adb_comparable(mine['outputs']['case.adb'])
                    if ua != ma:
                        up2 = rb.run_one(Path(UPSTREAM_BIN), cdir, OMP, core_mode=0, gpu_mode=0, edge_opt=0, **kw)
                        if rb.adb_comparable(up2['outputs']['case.adb']) != ua:
                            self.skipTest(f'{cdir.name}: upstream .adb differs between two runs on this platform '
                                          '(OpenMP reduction order); .polar compared only')
                        self.fail('.adb differs from upstream although upstream is deterministic here')

    def test_fixed_wake_cases_match_upstream(self):
        cases = os.environ.get('VSPAERO_UPSTREAM_CASES', 'rect_wing_small wing_tail_medium').split()
        for name in cases:
            self.compare(CASES / name)

    def test_implicit_wake_matches_upstream(self):
        self.compare(SMALL, extra_args=['-implicit'], vspaero_text_edit=WAKE_ITERS3_EDIT)

    def test_explicit_wake_iterations_match_upstream(self):
        self.compare(SMALL, vspaero_text_edit=WAKE_ITERS3_EDIT)

    def test_ground_effect_matches_upstream(self):
        self.compare(SMALL, extra_args=['-groundheight', '2.0'])


if __name__ == '__main__':
    unittest.main()
