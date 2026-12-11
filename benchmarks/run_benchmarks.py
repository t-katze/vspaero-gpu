"""Reproducible same-machine benchmark & accuracy runner for vspaero-gpu.

Runs, on the SAME machine and with the same thread count:
  - this build with the GPU off and VSPAERO_EDGE_LIST_OPT=0 ("this build, GPU=0, edge_opt=0":
    the reference for speed and memory; it is NOT an unmodified upstream binary),
  - this build with the GPU off and edge_opt=1, and with each requested GPU mode,
  - optionally an unmodified upstream OpenVSP 3.57.1 vspaero (--upstream-vspaero), built e.g. with
    `build.sh --upstream-reference` / `build.ps1 -UpstreamReference`, as the reference for results.

Every .polar is validated (header, column count, required columns, finite values, flight
condition); comparisons fail loudly instead of reporting max_abs = 0 for missing or NaN values.
For GPU runs the log is checked for the GPU banner and for a CPU fallback, and the GPU phases
that actually ran are recorded.

Usage:
  python benchmarks/run_benchmarks.py --vspaero ./dist/vspaero --omp 8 \\
      --cases rect_wing_small wing_tail_medium --upstream-vspaero ./dist_upstream/vspaero
"""
import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES_DIR = ROOT / 'benchmarks' / 'cases'

CONDITION_COLUMNS = ('Beta', 'Mach', 'AoA')
REQUIRED_POLAR_COLUMNS = CONDITION_COLUMNS + ('CLtot', 'CDtot', 'CMytot')
# Ratio columns that divide by a drag term; upstream VSPAERO legitimately writes inf/nan there
# (e.g. Ew at Mach 1.4, where the wake-induced drag is zero). Every other column must be finite.
NONFINITE_OK_COLUMNS = ('L/D', 'E', 'LoDw', 'Ew')
# GPU phases recorded by VSPAERO_TIMING; at least one must appear when a GPU mode really ran.
GPU_TIMING_PHASES = ('gpu_dense_dgemv', 'gpu_kernel_and_copy', 'gpu_dense_build', 'gpu_upload_lists')


class PolarError(ValueError):
    pass


def _to_float(token: str) -> float:
    """float() that also reads the MSVC spellings of NaN ('-nan(ind)', 'nan(snan)')."""
    try:
        return float(token)
    except ValueError:
        t = token.lower().lstrip('+-')
        if t.startswith('nan'):
            return float('nan')
        raise


def _is_number(token: str) -> bool:
    try:
        _to_float(token)
        return True
    except ValueError:
        return False


def parse_polar_rows(path: Path):
    """Return (headers, rows) of a VSPAERO .polar file; rows are dicts of floats.

    Raises PolarError if the header is missing, a data row has a different number of values,
    a value is not a finite number (except in NONFINITE_OK_COLUMNS), a required column is missing,
    or there is no data row."""
    lines = [l.strip() for l in Path(path).read_text(encoding='latin-1').splitlines() if l.strip()]
    header_idx = None
    for idx, line in enumerate(lines):
        cols = line.split()
        if all(c in cols for c in CONDITION_COLUMNS) and not _is_number(cols[0]):
            header_idx = idx
            break
    if header_idx is None:
        raise PolarError(f'{path}: no .polar header row with {CONDITION_COLUMNS}')
    headers = lines[header_idx].split()
    if len(set(headers)) != len(headers):
        raise PolarError(f'{path}: duplicate column names in the header')
    missing = [c for c in REQUIRED_POLAR_COLUMNS if c not in headers]
    if missing:
        raise PolarError(f'{path}: missing required columns {missing}')
    rows = []
    for n, line in enumerate(lines[header_idx + 1:], start=header_idx + 2):
        values = line.split()
        if not all(_is_number(v) for v in values):
            raise PolarError(f'{path}: non-numeric data row {n}: {line[:80]!r}')
        if len(values) != len(headers):
            raise PolarError(f'{path}: row {n} has {len(values)} values for {len(headers)} columns')
        row = {h: _to_float(v) for h, v in zip(headers, values)}
        bad = [h for h, v in row.items() if not math.isfinite(v) and h not in NONFINITE_OK_COLUMNS]
        if bad:
            raise PolarError(f'{path}: non-finite values in row {n}: {bad[:6]}')
        rows.append(row)
    if not rows:
        raise PolarError(f'{path}: no data rows')
    return headers, rows


def parse_polar(path: Path, expected_rows: int = None) -> dict:
    """Validated last data row of a .polar file (see parse_polar_rows)."""
    _, rows = parse_polar_rows(path)
    if expected_rows is not None and len(rows) != expected_rows:
        raise PolarError(f'{path}: {len(rows)} data rows, expected {expected_rows}')
    return rows[-1]


def diff_polars(ref: dict, cand: dict) -> dict:
    """Compare two validated .polar rows over every coefficient column of `ref`.

    Raises PolarError if the flight conditions differ, a column of `ref` is missing in `cand`,
    or a compared value is not finite (so NaN or missing data can never look like a match). In the
    ratio columns of NONFINITE_OK_COLUMNS a non-finite value is accepted only if both rows hold the
    same one (e.g. both inf); such columns are then left out of max_abs / max_rel."""
    if not ref or not cand:
        raise PolarError('empty .polar row')
    for c in CONDITION_COLUMNS:
        if c not in ref or c not in cand:
            raise PolarError(f'flight condition column {c} missing')
        if ref[c] != cand[c]:
            raise PolarError(f'flight conditions differ: {c} ref={ref[c]} cand={cand[c]}')
    keys = [k for k in ref if k not in CONDITION_COLUMNS]
    missing = [k for k in keys if k not in cand]
    if missing:
        raise PolarError(f'columns missing in the candidate: {missing[:8]}')
    extra = [k for k in cand if k not in ref]
    if extra:
        raise PolarError(f'columns missing in the reference: {extra[:8]}')
    diffs = {}
    max_abs = 0.0
    max_rel = 0.0
    for k in keys:
        a, b = ref[k], cand[k]
        if not (math.isfinite(a) and math.isfinite(b)):
            same_nonfinite = (math.isnan(a) and math.isnan(b)) or (math.isinf(a) and a == b)
            if k in NONFINITE_OK_COLUMNS and same_nonfinite:
                diffs[k] = {'ref': a, 'val': b, 'diff': 0.0, 'rel': 0.0, 'nonfinite': True}
                continue
            raise PolarError(f'non-finite value in column {k}: ref={a} cand={b}')
        d = b - a
        ad = abs(d)
        rel = ad / abs(a) if abs(a) > 1e-12 else ad
        diffs[k] = {'ref': a, 'val': b, 'diff': d, 'rel': rel}
        max_abs = max(max_abs, ad)
        max_rel = max(max_rel, rel)
    # max_abs / max_rel cover every compared column (strict, for parity checks). For reporting a
    # model difference, the force/moment coefficient columns (names starting with 'C') are given
    # separately: ratios such as L/D or LoDw change by O(1) when the drag changes slightly.
    coeff = [v for k, v in diffs.items() if k.startswith('C') and not v.get('nonfinite')]
    return {'max_abs': max_abs, 'max_rel': max_rel,
            'max_abs_coefficients': max((abs(v['diff']) for v in coeff), default=0.0),
            'max_rel_coefficients': max((v['rel'] for v in coeff), default=0.0),
            'fields': diffs}


ADB_VERSION3_MAGIC = -123789456 + 3


def adb_comparable(data: bytes) -> bytes:
    """The .adb bytes with the undefined padding of the surface-name fields cleared.

    Upstream WriteOutAerothermalDatabaseHeader() writes each surface name as a fixed 100-byte
    field from an uninitialized stack buffer, so the bytes after the name's NUL terminator differ
    from run to run (even between two CPU runs of the same binary). Everything else in the file is
    deterministic on platforms whose OpenMP reductions keep a fixed order (seen with MSVC); with
    GCC's libgomp, upstream's parallel reductions change the last bits of some solution doubles
    from run to run, so there only the header (and the .polar) is reproducible.
    Header (ADB version 3): 4 ints, 4 ints, 6 floats, int NumberOfSurfaces, then per surface
    int, char[100] name, int. Raises PolarError if the header does not look like version 3."""
    import struct
    if len(data) < 60:
        raise PolarError('.adb shorter than its header')
    magic = struct.unpack_from('<i', data, 0)[0]
    if magic != ADB_VERSION3_MAGIC:
        raise PolarError(f'.adb is not ADB version 3 (first int {magic})')
    nsurf = struct.unpack_from('<i', data, 56)[0]
    if nsurf < 0 or 60 + 108 * nsurf > len(data):
        raise PolarError(f'.adb header has an implausible surface count {nsurf}')
    out = bytearray(data)
    for i in range(nsurf):
        start = 60 + 108 * i + 4
        field = out[start:start + 100]
        end = field.find(0)
        if end >= 0:
            out[start + end:start + 100] = bytes(100 - end)
    return bytes(out)


def adb_header_length(data: bytes) -> int:
    """Length in bytes of the version-3 .adb header (60 bytes + 108 per surface)."""
    import struct
    adb_comparable(data)                      # validates the header
    return 60 + 108 * struct.unpack_from('<i', data, 56)[0]


def gpu_status(out_text: str, timing: dict, gpu_mode: int) -> dict:
    """What the log says about the GPU: banner, CPU fallback, the GPU phases that ran, and which
    product path the GMRES matrix-vector products really took.

    matvec_path: 'dense' (Mode 4 dense matrix, gpu_dense_dgemv ran), 'matrix_free' (GPU products
    without the dense matrix, e.g. Mode 1/2/3 or Mode 4 after a VRAM fallback), or 'cpu'.
    as_requested: the GPU ran and, for Mode 4, the dense path was used; a Mode 4 run that fell
    back to matrix-free products is active but NOT as requested (its timing is not a Mode 4
    timing)."""
    lines = [l.strip() for l in out_text.splitlines() if l.startswith(('VSPAERO_GPU', 'VSPAERO_LISTS'))]
    banner = any(l.startswith('VSPAERO_GPU mode') for l in lines)
    fallback = any('using the CPU' in l or 'cannot load' in l or 'cannot build' in l for l in lines)
    dense_fallback = any('matrix-free fallback' in l for l in lines)
    phases = sorted(p for p in GPU_TIMING_PHASES if p in timing)
    if 'gpu_dense_dgemv' in timing:
        path = 'dense'
    elif 'gpu_kernel_and_copy' in timing:
        path = 'matrix_free'
    else:
        path = 'cpu'
    active = bool(gpu_mode) and banner and not fallback and bool(phases)
    return {
        'requested_mode': gpu_mode,
        'banner': banner,
        'cpu_fallback_logged': fallback,
        'dense_fallback_logged': dense_fallback,
        'gpu_phases': phases,
        'matvec_path': path,
        'active': active,
        'as_requested': active and (gpu_mode != 4 or path == 'dense'),
        'lines': lines[:40],
    }


def run_one(vspaero: Path, case_dir: Path, omp: int, core_mode: int, gpu_mode: int,
            edge_opt: int = 1, stab: bool = False, extra_args=(), extra_env=None,
            vspaero_text_edit=None) -> dict:
    """Run one case in a temporary copy of `case_dir` and return timing, memory, log and .polar.

    vspaero_text_edit: optional function str -> str applied to case.vspaero (the caller must
    check that its edit took effect)."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for f in Path(case_dir).iterdir():
            if f.is_file():
                shutil.copy2(f, work / f.name)
        if vspaero_text_edit is not None:
            p = work / 'case.vspaero'
            p.write_text(vspaero_text_edit(p.read_text(encoding='utf-8')), encoding='utf-8')
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(('VSPAERO_DIAG_', 'VSPAERO_GPU_'))
               and k not in ('VSPAERO_CORE_MODE', 'VSPAERO_EDGE_LIST_OPT', 'VSPAERO_TIMING')}
        env['VSPAERO_CORE_MODE'] = str(core_mode)
        env['VSPAERO_GPU_MODE'] = str(gpu_mode)
        env['VSPAERO_EDGE_LIST_OPT'] = str(edge_opt)
        env['VSPAERO_TIMING'] = '1'
        env.update(extra_env or {})
        cmd = [str(vspaero), '-omp', str(omp)] + (['-stab'] if stab else []) + list(extra_args) + ['case']
        t0 = time.perf_counter()
        peak_rss_mib = None
        if hasattr(os, 'wait4'):
            p = subprocess.Popen(cmd, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
            assert p.stdout is not None
            out_text = p.stdout.read()
            _, status, ru = os.wait4(p.pid, 0)
            rc = os.waitstatus_to_exitcode(status)
            p.returncode = rc          # reaped by wait4; tell Popen so it does not warn
            p.stdout.close()
            # Linux ru_maxrss is in KiB; macOS is in bytes
            rss_div = (1024.0 * 1024.0) if platform.system() == 'Darwin' else 1024.0
            peak_rss_mib = round(ru.ru_maxrss / rss_div, 1)
            err_text = ''
        else:
            proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, errors='replace')
            rc, out_text, err_text = proc.returncode, proc.stdout, proc.stderr
        elapsed = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f'Command failed (rc={rc}): {cmd}\n{out_text[-2000:]}\n{err_text[-1000:]}')
        timing = {}
        for l in out_text.splitlines():
            if l.startswith('VSPAERO_TIMING ') and not l.startswith('VSPAERO_TIMING phase'):
                parts = l.split()
                if len(parts) >= 4:
                    timing[parts[1]] = {'seconds': float(parts[2]), 'calls': int(parts[3])}
        # A -stab run writes case.stab and no case.polar (upstream behaviour); every other run
        # must write a valid case.polar.
        polar = None
        polar_path = work / 'case.polar'
        if stab:
            if not (work / 'case.stab').is_file():
                raise PolarError(f'{cmd}: no case.stab written')
            if polar_path.is_file():
                polar = parse_polar(polar_path)
        else:
            if not polar_path.is_file():
                raise PolarError(f'{cmd}: no case.polar written')
            polar = parse_polar(polar_path)
        outputs = {}
        for name in ('case.polar', 'case.stab', 'case.adb', 'case.lod'):
            f = work / name
            if f.is_file():
                outputs[name] = f.read_bytes()
        return {
            'elapsed_s': round(elapsed, 3),
            'peak_rss_mib': peak_rss_mib,
            'core_mode': core_mode,
            'gpu_mode': gpu_mode,
            'edge_opt': edge_opt,
            'stab': stab,
            'extra_args': list(extra_args),
            'gpu': gpu_status(out_text, timing, gpu_mode),
            'gpu_lines': [l.strip() for l in out_text.splitlines() if l.startswith(('VSPAERO_GPU', 'VSPAERO_LISTS'))][:40],
            'log': out_text,
            'timing': timing,
            'polar': polar,
            'polar_text': outputs.get('case.polar', b'').decode('latin-1', errors='replace'),
            'outputs': outputs,
        }


def binary_identity(path: Path) -> dict:
    """File name and SHA-256 of a solver binary (no directory), for shareable result files."""
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return {'name': Path(path).name, 'sha256': h.hexdigest()}


def _strip_for_json(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ('polar_text', 'outputs', 'log')}


def _compare(ref: dict, cand: dict) -> dict:
    d = diff_polars(ref['polar'], cand['polar'])
    d['polar_text_identical'] = (ref['polar_text'] == cand['polar_text'])
    d['speedup'] = round(ref['elapsed_s'] / max(cand['elapsed_s'], 1e-6), 2)
    return d


def main():
    p = argparse.ArgumentParser(description='Run same-machine vspaero-gpu benchmarks.')
    p.add_argument('--vspaero', required=True, help='Path to the vspaero-gpu binary')
    p.add_argument('--upstream-vspaero', default='', help='Optional unmodified upstream vspaero for result comparison')
    p.add_argument('--omp', type=int, default=os.cpu_count() or 4)
    p.add_argument('--cases', nargs='+', default=['rect_wing_small', 'wing_tail_medium'])
    p.add_argument('--core-modes', nargs='+', type=int, default=[0, 2])
    p.add_argument('--gpu-modes', nargs='+', type=int, default=[0, 1, 4])
    p.add_argument('--no-edge-opt0-baseline', action='store_true',
                   help='Skip the GPU=0, edge_opt=0 run of this build (it needs the most memory)')
    p.add_argument('--require-gpu', action='store_true', help='Fail if a requested GPU mode did not actually run on the GPU')
    p.add_argument('--out-json', default='')
    a = p.parse_args()

    vspaero = Path(a.vspaero).resolve()
    upstream = Path(a.upstream_vspaero).resolve() if a.upstream_vspaero else None
    report = {
        'platform': platform.platform(),
        'cpu_count': os.cpu_count(),
        'omp': a.omp,
        # File name and SHA-256 only: the JSON is meant to be shared, and an absolute path would
        # carry the user's local directory names.
        'vspaero': binary_identity(vspaero),
        'upstream_vspaero': binary_identity(upstream) if upstream else None,
        'baseline_note': 'core0_gpu0_edgeopt0 is this build with the GPU off and edge_opt=0, not an unmodified upstream binary',
        'cases': {},
    }
    failures = []

    for cname in a.cases:
        cdir = CASES_DIR / cname
        if not (cdir / 'case.vspgeom').is_file():
            raise SystemExit(f'Case {cname} not found in {CASES_DIR}.')
        print(f'\n=== Case: {cname} ===', flush=True)
        cres = {}

        def record(key, r):
            cres[key] = r
            g = r['gpu']
            print(f'  {key:22s}: {r["elapsed_s"]:8.3f} s  RSS={r["peak_rss_mib"]} MiB  '
                  f'CLtot={r["polar"]["CLtot"]}  CMytot={r["polar"]["CMytot"]}'
                  + (f'  gpu_active={g["active"]} path={g["matvec_path"]} phases={g["gpu_phases"]}'
                     if r['gpu_mode'] else ''), flush=True)
            if r['gpu_mode'] and not g['as_requested']:
                msg = (f'{cname}/{key}: GPU mode {r["gpu_mode"]} requested but the products ran on the '
                       f'{g["matvec_path"]} path (active={g["active"]}, cpu_fallback={g["cpu_fallback_logged"]}, '
                       f'dense_fallback={g["dense_fallback_logged"]})')
                print('  WARNING:', msg, flush=True)
                failures.append(msg)

        if upstream:
            record('upstream_cpu', run_one(upstream, cdir, a.omp, 0, 0, edge_opt=0))
        if not a.no_edge_opt0_baseline:
            record('core0_gpu0_edgeopt0', run_one(vspaero, cdir, a.omp, 0, 0, edge_opt=0))
        for cm in a.core_modes:
            for gm in a.gpu_modes:
                record(f'core{cm}_gpu{gm}', run_one(vspaero, cdir, a.omp, cm, gm, edge_opt=1))

        summary = {}
        for cm in a.core_modes:
            ref_key = f'core{cm}_gpu0'
            if ref_key not in cres:
                continue
            for gm in a.gpu_modes:
                if gm == 0:
                    continue
                k = f'core{cm}_gpu{gm}'
                summary[f'{k}_vs_{ref_key}'] = _compare(cres[ref_key], cres[k])
        if 'core0_gpu0_edgeopt0' in cres:
            for gm in a.gpu_modes:
                k = f'core0_gpu{gm}'
                if k in cres:
                    summary[f'{k}_vs_core0_gpu0_edgeopt0'] = _compare(cres['core0_gpu0_edgeopt0'], cres[k])
        if 'upstream_cpu' in cres:
            for k in [k for k in cres if k.startswith('core0_')]:
                summary[f'{k}_vs_upstream_cpu'] = _compare(cres['upstream_cpu'], cres[k])
        if 'core0_gpu0' in cres and 'core2_gpu0' in cres:
            summary['core2_cpu_vs_core0_cpu'] = diff_polars(cres['core0_gpu0']['polar'], cres['core2_gpu0']['polar'])
        for name, d in summary.items():
            if 'polar_text_identical' in d:
                print(f'  DIFF {name}: text_identical={d["polar_text_identical"]} '
                      f'max_abs={d["max_abs"]:.2e} max_rel={d["max_rel"]:.2e} speedup={d["speedup"]}x', flush=True)
            else:
                print(f'  MODEL DIFF {name}: coefficients max_abs={d["max_abs_coefficients"]:.2e} '
                      f'max_rel={d["max_rel_coefficients"]:.2e} (all columns incl. L/D ratios: '
                      f'max_abs={d["max_abs"]:.2e})', flush=True)
        report['cases'][cname] = {'runs': {k: _strip_for_json(v) for k, v in cres.items()}, 'comparisons': summary}

    report['failures'] = failures
    if a.out_json:
        out_p = Path(a.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(f'\nWrote {out_p}')
    if failures and a.require_gpu:
        raise SystemExit('GPU was not active in: ' + '; '.join(failures))


if __name__ == '__main__':
    main()
