"""Unit tests that need no solver binary: Colab input selection and run scripts, .polar parsing
and comparison, bundled benchmark cases, and the case generator's file handling."""
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'colab'))
sys.path.insert(0, str(ROOT / 'benchmarks'))
sys.path.insert(0, str(ROOT / 'benchmarks' / 'cases'))
import colab_vspaero as cv  # noqa: E402
import generate_cases  # noqa: E402
import run_benchmarks as rb  # noqa: E402

HEADER = ('Beta Mach AoA Re/1e6 CLo CLi CLtot CDo CDi CDtot CMxtot CMytot CMztot CLiw CDiw')
ROW = '0.0 0.30 4.0 6.0 0.0 0.501 0.501 0.012 0.016 0.028 0.0 -0.123 0.0 0.499 0.015'


def write(p: Path, text: str = 'dummy'):
    p.write_text(text, encoding='utf-8')
    return p


class PolarParsingTests(unittest.TestCase):
    def polar(self, tmp, body):
        p = Path(tmp) / 'case.polar'
        p.write_text(body, encoding='utf-8')
        return p

    def test_valid_polar_skips_banner_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.polar(tmp, '   Surface Integration Forces and Moments -->\n   Surf-Surf-Surf\n'
                                f'{HEADER}\n{ROW}\n')
            parsed = rb.parse_polar(p)
            self.assertAlmostEqual(parsed['CLtot'], 0.501)
            self.assertAlmostEqual(parsed['CMytot'], -0.123)
            d = rb.diff_polars(parsed, parsed)
            self.assertEqual(len(d['fields']), len(HEADER.split()) - 3)
            self.assertEqual(d['max_abs'], 0.0)

    def test_nan_short_row_and_missing_columns_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_rows = {
                'nan': ROW.replace('0.501 0.501', 'nan nan', 1),
                'msvc_nan': ROW.replace('0.501 0.501', '-nan(ind) -nan(ind)', 1),
                'short': ' '.join(ROW.split()[:-2]),
            }
            for label, row in bad_rows.items():
                with self.subTest(label):
                    with self.assertRaises(rb.PolarError):
                        rb.parse_polar(self.polar(tmp, f'{HEADER}\n{row}\n'))
            with self.assertRaises(rb.PolarError):
                rb.parse_polar(self.polar(tmp, HEADER.replace(' CMytot', '') + '\n' + ' '.join(ROW.split()[:-1]) + '\n'))
            with self.assertRaises(rb.PolarError):
                rb.parse_polar(self.polar(tmp, f'{HEADER}\n'))

    def test_diff_rejects_nan_missing_columns_and_other_flight_conditions(self):
        ref = dict(zip(HEADER.split(), map(float, ROW.split())))
        with self.assertRaises(rb.PolarError):
            rb.diff_polars(ref, dict(ref, CLtot=float('nan')))
        cand = dict(ref)
        del cand['CDiw']
        with self.assertRaises(rb.PolarError):
            rb.diff_polars(ref, cand)
        with self.assertRaises(rb.PolarError):
            rb.diff_polars(ref, dict(ref, AoA=5.0))
        self.assertGreater(rb.diff_polars(ref, dict(ref, CLtot=0.6))['max_abs'], 0.09)
        # model-difference reporting: coefficient columns separately from ratio columns
        ref2 = dict(ref, LoDw=17.0)
        d = rb.diff_polars(ref2, dict(ref2, CLtot=0.502, LoDw=18.0))
        self.assertAlmostEqual(d['max_abs'], 1.0)
        self.assertAlmostEqual(d['max_abs_coefficients'], 0.001)

    def test_ratio_columns_may_hold_the_same_nonfinite_value(self):
        # Upstream writes Ew = inf at Mach 1.4 (zero wake-induced drag); that row is valid, and two
        # runs agree if both hold the same non-finite value. A coefficient column stays strict.
        header = HEADER + ' LoDw Ew'
        with tempfile.TemporaryDirectory() as tmp:
            for token in ('inf', '-nan(ind)', 'nan'):
                with self.subTest(token):
                    row = rb.parse_polar(self.polar(tmp, f'{header}\n{ROW} 12.5 {token}\n'))
                    d = rb.diff_polars(row, dict(row))
                    self.assertEqual(d['max_abs'], 0.0)
            ref = rb.parse_polar(self.polar(tmp, f'{header}\n{ROW} 12.5 inf\n'))
        with self.assertRaises(rb.PolarError):
            rb.diff_polars(ref, dict(ref, Ew=1.0))
        with self.assertRaises(rb.PolarError):
            rb.diff_polars(ref, dict(ref, Ew=float('-inf')))

    def test_adb_comparison_ignores_only_the_surface_name_padding(self):
        import struct

        def adb(names, padding, payload):
            head = struct.pack('<8i6fi', rb.ADB_VERSION3_MAGIC, 0, 0, 0, 1, 2, 3, 4, 1, 1, 1, 0, 0, 0, len(names))
            for i, (name, pad) in enumerate(zip(names, padding), start=1):
                field = name.encode() + b'\0' + pad
                head += struct.pack('<i', i) + field.ljust(100, b'\0')[:100] + struct.pack('<i', 0)
            return head + payload

        a = adb(['Wing', 'Tail'], [b'\x11\x22', b'\x33'], b'\x01\x02\x03')
        b = adb(['Wing', 'Tail'], [b'\x99\x88', b'\x77'], b'\x01\x02\x03')
        self.assertNotEqual(a, b)
        self.assertEqual(rb.adb_comparable(a), rb.adb_comparable(b))
        self.assertNotEqual(rb.adb_comparable(a), rb.adb_comparable(adb(['Wing', 'Tail'], [b'', b''], b'\x01\x02\x04')))
        self.assertNotEqual(rb.adb_comparable(a), rb.adb_comparable(adb(['Wing', 'Fin'], [b'', b''], b'\x01\x02\x03')))
        with self.assertRaises(rb.PolarError):
            rb.adb_comparable(b'\0' * 80)

    def test_gpu_status_requires_banner_phases_and_no_fallback(self):
        log = 'VSPAERO_GPU mode 4 (core_mode=0) on X\nVSPAERO_TIMING gpu_dense_dgemv 0.1 9\n'
        self.assertTrue(rb.gpu_status(log, {'gpu_dense_dgemv': {}}, 4)['active'])
        self.assertFalse(rb.gpu_status(log, {}, 4)['active'])
        fb = 'VSPAERO_GPU mode 4 (core_mode=0) on X\nVSPAERO_GPU: only steady subsonic cases ... using the CPU\n'
        self.assertFalse(rb.gpu_status(fb, {'gpu_dense_dgemv': {}}, 4)['active'])
        # Mode 4 that fell back to matrix-free products (not enough VRAM): the GPU ran, but this is
        # not a Mode 4 (dense) measurement.
        vram = ('VSPAERO_GPU mode 4 (core_mode=0) on X\n'
                'VSPAERO_GPU dense: matrix needs 9.00 GiB (+workspace 0.06 GiB), free 4.00 GiB -> matrix-free fallback\n')
        s = rb.gpu_status(vram, {'gpu_kernel_and_copy': {}}, 4)
        self.assertTrue(s['active'])
        self.assertEqual(s['matvec_path'], 'matrix_free')
        self.assertTrue(s['dense_fallback_logged'])
        self.assertFalse(s['as_requested'])
        ok = rb.gpu_status(log, {'gpu_dense_dgemv': {}}, 4)
        self.assertEqual((ok['matvec_path'], ok['as_requested']), ('dense', True))
        m2 = rb.gpu_status(log.replace('mode 4', 'mode 2'), {'gpu_kernel_and_copy': {}}, 2)
        self.assertEqual((m2['matvec_path'], m2['as_requested']), ('matrix_free', True))


class ColabInputTests(unittest.TestCase):
    def test_only_exact_input_names_are_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name in ('case.vspgeom', 'case.vkey', 'case.vspaero', 'case.csf', 'case.group.0',
                         'case.group.notes.txt', 'case.notes.vspaero', 'case.private.vkey',
                         'case.vsp3', 'case.native.vspgeom', 'model.stl', 'model.blend', 'secret.txt'):
                write(d / name)
            selected = sorted(f.name for f in cv.select_case_inputs(d))
            self.assertEqual(selected, ['case.vkey', 'case.vspaero', 'case.vspgeom'])

    def test_control_surface_tags_follow_the_taglist(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name in ('case.vspgeom', 'case.vspaero', 'case.csf', 'flap_L.tag', 'Aileron.tag', 'unused.tag'):
                write(d / name)
            write(d / 'case.ControlSurfaces.taglist', '2\nflap_L\nAileron\n')
            selected = sorted(f.name for f in cv.select_case_inputs(d))
            self.assertEqual(selected, ['Aileron.tag', 'case.ControlSurfaces.taglist', 'case.csf',
                                        'case.vspaero', 'case.vspgeom', 'flap_L.tag'])

    def test_missing_dependencies_are_reported_before_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write(d / 'case.vspgeom')
            write(d / 'case.vspaero')
            write(d / 'case.ControlSurfaces.taglist', '1\nflap_L\n')
            with self.assertRaises(cv.CaseInputError) as ctx:
                cv.select_case_inputs(d)
            self.assertIn('flap_L.tag', str(ctx.exception))
            self.assertIn('case.csf', str(ctx.exception))
            write(d / 'case.ControlSurfaces.taglist', '2\nflap_L\n')
            with self.assertRaises(cv.CaseInputError):
                cv.select_case_inputs(d)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write(d / 'case.vspaero')
            with self.assertRaises(cv.CaseInputError):
                cv.select_case_inputs(d)

    def test_tag_names_cannot_leave_the_case_directory(self):
        for bad in ('../outside', 'sub/flap', 'C:flap', '..'):
            with self.subTest(bad):
                with tempfile.TemporaryDirectory() as tmp:
                    d = Path(tmp)
                    for name in ('case.vspgeom', 'case.vspaero', 'case.csf'):
                        write(d / name)
                    write(d / 'case.ControlSurfaces.taglist', f'1\n{bad}\n')
                    with self.assertRaises(cv.CaseInputError):
                        cv.select_case_inputs(d)

    def test_degengeom_and_extra_inputs_need_explicit_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name in ('case.vspgeom', 'case.vspaero', 'case_DegenGeom.csv', 'case.restart', 'case.vsp3'):
                write(d / name)
            self.assertNotIn('case_DegenGeom.csv', [f.name for f in cv.select_case_inputs(d)])
            names = [f.name for f in cv.select_case_inputs(d, include_degengeom=True, extra_inputs=['case.restart'])]
            self.assertIn('case_DegenGeom.csv', names)
            self.assertIn('case.restart', names)
            with self.assertRaises(cv.CaseInputError):
                cv.select_case_inputs(d, extra_inputs=['case.vsp3'])
            with self.assertRaises(cv.CaseInputError):
                cv.select_case_inputs(d, extra_inputs=['../case.restart'])

    def test_archive_contains_only_inputs_and_no_local_vkey_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / 'case_dir'
            d.mkdir()
            write(d / 'case.vspgeom', '# vspgeom v3\n')
            write(d / 'case.vspaero', 'Mach = 0.3\n')
            write(d / 'case.vkey', '# VSPGEOM v3 Tag Key File\nD:\\private\\project\\case.vspgeom\n2\n')
            write(d / 'case.notes.vspaero')
            tar = Path(tmp) / 'in.tar.gz'
            cv.pack_case(d, tar)
            with tarfile.open(tar, 'r:gz') as tf:
                names = sorted(tf.getnames())
                vkey = tf.extractfile('case.vkey').read().decode('utf-8')
            self.assertEqual(names, ['case.vkey', 'case.vspaero', 'case.vspgeom'])
            self.assertEqual(vkey.splitlines()[1], 'case.vspgeom')
            self.assertNotIn('private', vkey)

    def test_run_ids_are_unique_and_validated(self):
        ids = {cv.new_run_id() for _ in range(50)}
        self.assertEqual(len(ids), 50)
        for rid in ids:
            self.assertEqual(cv.check_run_id(rid), rid)
        for bad in ('', 'x', "20261211-153000-1a2b3c4d'; import os", '../20261211-153000-1a2b3c4d'):
            with self.assertRaises(SystemExit):
                cv.check_run_id(bad)


FAKE_SOLVER = textwrap.dedent('''
    import pathlib, sys, time
    work = pathlib.Path.cwd()
    with open(work / 'solver_starts.txt', 'a') as f:
        f.write('start\\n')
    time.sleep(0.5)
    (work / 'case.polar').write_text('Beta Mach AoA\\n0 0.3 4\\n')
    print('VSPAERO_GPU mode 4 (fake)')
    sys.exit(int(sys.argv[-1] == 'fail'))
''')


FAKE_BUILD = textwrap.dedent('''
    import pathlib, sys, time
    root = pathlib.Path.cwd()
    (root / 'build_starts.txt').open('a').write('start\\n')
    if sys.argv[1] == 'fail':
        print('error: something broke'); raise SystemExit(2)
    time.sleep(0.5)
    (root / 'dist').mkdir(exist_ok=True)
    (root / 'dist' / 'vspaero').write_text('binary')
    print('Built ' + str(root / 'dist' / 'vspaero'))
''')


class ColabRemoteScriptTests(unittest.TestCase):
    """Runs the generated remote scripts locally against a fake solver (no Colab, no network)."""

    def run_py(self, text, cwd):
        script = Path(cwd) / 'remote_script.py'
        script.write_text(text, encoding='utf-8')
        return subprocess.run([sys.executable, str(script)], cwd=cwd, capture_output=True, text=True, timeout=120)

    def test_start_is_idempotent_and_wait_collects_one_run(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            case = tmp / 'case_dir'
            case.mkdir()
            write(case / 'case.vspgeom', '# vspgeom v3\n')
            write(case / 'case.vspaero', 'Mach = 0.3\n')
            in_tar = tmp / 'in.tar.gz'
            cv.pack_case(case, in_tar)
            solver = write(tmp / 'fake_solver.py', FAKE_SOLVER)
            root = tmp / 'runs'
            rid = cv.new_run_id()
            start = cv.make_remote_start_py(rid, str(in_tar), [sys.executable, str(solver), 'case'], {'X': '1'}, root=str(root))
            r1 = self.run_py(start, tmp)
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            r2 = self.run_py(start, tmp)   # reconnect after a dropped connection: must not start again
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertIn('already started', r2.stdout)
            wait = cv.make_remote_wait_py(rid, root=str(root), poll_s=0.1)
            w = self.run_py(wait, tmp)
            self.assertEqual(w.returncode, 0, w.stdout + w.stderr)
            self.assertIn(f'Finished run {rid}: rc=0', w.stdout)
            run = root / rid
            self.assertEqual((run / 'work' / 'solver_starts.txt').read_text().count('start'), 1)
            self.assertEqual(json.loads((run / 'status.json').read_text())['state'], 'done')
            with tarfile.open(run / 'case_out.tar.gz', 'r:gz') as tf:
                names = tf.getnames()
            self.assertIn('case.polar', names)
            self.assertIn('run.log', names)
            self.assertNotIn('case.vspgeom', names)
            self.assertFalse(in_tar.exists())
            # a second wait (reconnect) reports the same finished run
            self.assertEqual(self.run_py(wait, tmp).returncode, 0)

    def build_package(self, tmp):
        """A stand-in for /content/vspaero-gpu.tar.gz (the start script unpacks it)."""
        pkg = tmp / 'pkg.tar.gz'
        with tarfile.open(pkg, 'w:gz') as tf:
            data = b'#!/bin/bash\n'
            info = tarfile.TarInfo('vspaero-gpu/build.sh')
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        return pkg

    def test_build_is_detached_idempotent_and_waitable(self):
        # 2026-12-11: a build inside one `colab exec` died with the dropped connection. The build now
        # runs detached; a second start (reconnect) must not build again, and the wait reports it.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            root = tmp / 'work'
            fake = write(tmp / 'fake_build.py', FAKE_BUILD)
            start = cv.make_remote_build_start_py(str(root), str(self.build_package(tmp)), [sys.executable, str(fake), 'ok'])
            r1 = self.run_py(start, tmp)
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            self.assertIn('build started', r1.stdout)
            r2 = self.run_py(start, tmp)
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertRegex(r2.stdout, 'build already running|already built')
            w = self.run_py(cv.make_remote_build_wait_py(str(root), poll_s=0.1), tmp)
            self.assertEqual(w.returncode, 0, w.stdout + w.stderr)
            self.assertIn('vspaero-gpu built in', w.stdout)
            self.assertTrue((root / 'dist' / 'vspaero').exists())
            r3 = self.run_py(start, tmp)   # after it finished: nothing to do
            self.assertIn('already built', r3.stdout)
            self.assertEqual((root / 'build_starts.txt').read_text().count('start'), 1)

    def test_failed_build_propagates_and_is_started_again(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            root = tmp / 'work'
            fake = write(tmp / 'fake_build.py', FAKE_BUILD)
            pkg = str(self.build_package(tmp))
            self.assertEqual(self.run_py(cv.make_remote_build_start_py(str(root), pkg, [sys.executable, str(fake), 'fail']), tmp).returncode, 0)
            w = self.run_py(cv.make_remote_build_wait_py(str(root), poll_s=0.1), tmp)
            self.assertEqual(w.returncode, 2, w.stdout + w.stderr)
            self.assertIn('something broke', w.stdout)
            again = self.run_py(cv.make_remote_build_start_py(str(root), pkg, [sys.executable, str(fake), 'ok']), tmp)
            self.assertIn('starting again', again.stdout)
            self.assertEqual(self.run_py(cv.make_remote_build_wait_py(str(root), poll_s=0.1), tmp).returncode, 0)

    @unittest.skipIf(sys.platform.startswith('win'), 'process liveness via /proc (the VM is Linux)')
    def test_build_whose_process_is_gone_is_started_again(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            root = tmp / 'work'
            root.mkdir()
            (root / 'build_status.json').write_text(json.dumps({'state': 'running', 'pid': 2 ** 22 + 12345}))
            fake = write(tmp / 'fake_build.py', FAKE_BUILD)
            r = self.run_py(cv.make_remote_build_start_py(str(root), str(self.build_package(tmp)), [sys.executable, str(fake), 'ok']), tmp)
            self.assertIn('starting again', r.stdout)
            self.assertEqual(self.run_py(cv.make_remote_build_wait_py(str(root), poll_s=0.1), tmp).returncode, 0)

    def test_two_runs_do_not_share_paths_and_failures_propagate(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            case = tmp / 'case_dir'
            case.mkdir()
            write(case / 'case.vspgeom')
            write(case / 'case.vspaero')
            solver = write(tmp / 'fake_solver.py', FAKE_SOLVER)
            root = tmp / 'runs'
            rids = []
            for arg in ('case', 'fail'):
                in_tar = tmp / f'in_{arg}.tar.gz'
                cv.pack_case(case, in_tar)
                rid = cv.new_run_id()
                rids.append(rid)
                r = self.run_py(cv.make_remote_start_py(rid, str(in_tar), [sys.executable, str(solver), arg], {}, root=str(root)), tmp)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            ok = self.run_py(cv.make_remote_wait_py(rids[0], root=str(root), poll_s=0.1), tmp)
            bad = self.run_py(cv.make_remote_wait_py(rids[1], root=str(root), poll_s=0.1), tmp)
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            self.assertNotEqual(bad.returncode, 0)
            self.assertNotEqual(rids[0], rids[1])
            self.assertTrue((root / rids[0] / 'case_out.tar.gz').is_file())
            self.assertTrue((root / rids[1] / 'case_out.tar.gz').is_file())


class BundledCaseTests(unittest.TestCase):
    def test_bundled_open_cases_are_valid_sanitized_vspgeom_v3(self):
        cases_root = ROOT / 'benchmarks' / 'cases'
        self.assertEqual(sorted(generate_cases.CASES),
                         sorted(p.name for p in cases_root.iterdir() if p.is_dir() and p.name != '__pycache__'))
        for cname, spec in generate_cases.CASES.items():
            cdir = cases_root / cname
            self.assertTrue((cdir / 'case.vspgeom').is_file(), f'Missing {cname}/case.vspgeom')
            self.assertTrue((cdir / 'case.vkey').is_file(), f'Missing {cname}/case.vkey')
            self.assertTrue((cdir / 'case.vspaero').is_file(), f'Missing {cname}/case.vspaero')
            hdr, nn, nl = generate_cases.inspect_vspgeom(cdir / 'case.vspgeom')
            self.assertEqual(hdr, '# vspgeom v3')
            self.assertGreater(nn, 50)
            self.assertGreater(nl, 50)
            vkey_lines = (cdir / 'case.vkey').read_text(encoding='utf-8').splitlines()
            self.assertEqual(vkey_lines[1].strip(), 'case.vspgeom', f'Unsanitized local path in {cname}/case.vkey')
            cfg = (cdir / 'case.vspaero').read_text(encoding='utf-8')
            self.assertIn(f"Symmetry = {spec['symmetry']}\n", cfg)   # 3.57.1 reads an integer
            self.assertNotIn('KTCorrection', cfg)        # not read by 3.57.1
            for f in cdir.iterdir():                     # no local paths in any bundled file
                text = f.read_bytes().decode('latin-1')
                for marker in ('C:\\', 'D:\\', '/home/', '/Users/', '/mnt/', 'AppData'):
                    self.assertNotIn(marker, text, f'{cname}/{f.name} contains a local path ({marker})')

    def test_generator_copies_only_mesh_files_and_keeps_other_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            work, cases = tmp / 'work', tmp / 'cases'
            (work / 'rect_wing_small').mkdir(parents=True)
            for name in ('case.vspgeom', 'case.vkey', 'case.csf', 'case.vsp3', 'case_DegenGeom.csv'):
                write(work / 'rect_wing_small' / name)
            (cases / 'rect_wing_small').mkdir(parents=True)
            keep = write(cases / 'rect_wing_small' / 'my_edits.vsp3', 'user model')
            keep2 = write(cases / 'my_other_model.vsp3', 'user model')
            copied = sorted(p.name for p in generate_cases.copy_generated_meshes(work, cases))
            self.assertEqual(copied, ['case.csf', 'case.vkey', 'case.vspgeom'])
            self.assertTrue(keep.is_file())
            self.assertTrue(keep2.is_file())
            self.assertFalse((cases / 'rect_wing_small' / 'case.vsp3').exists())


if __name__ == '__main__':
    unittest.main()
