"""Regenerate and sanitize the open OpenVSP benchmark cases.

Runs OpenVSP (`vsp -script generate_cases.vspscript`) in a private temporary directory to export
VSPGEOM v3 thin-surface meshes of simple analytical wings (no proprietary data), copies only the
expected solver inputs (case.vspgeom, case.vkey, case.csf) into each case directory, writes the matching
`case.vspaero`, and sanitizes `case.vkey` line 2 to the relative name `case.vspgeom` so that no
local filesystem path enters version control. Nothing else in the case tree is touched (earlier
versions deleted every *.vsp3 under the case tree).

The wings are analysed as thin surfaces (ThinGeomSet), so only the NACA 4-digit mean line
matters: 2% camber at 40% chord (NACA 24xx) for the main wings, a flat plate for the tails.

All four cases (`rect_wing_small`, `wing_tail_medium`, `wing_tail_large`, and `rect_half_wing`, the
half span solved with Symmetry = 1) are bundled pre-generated; they were exported with OpenVSP
3.55.0, which reproduces them byte for byte from this script.

Usage:
  python benchmarks/cases/generate_cases.py --vsp /path/to/vsp
  python benchmarks/cases/generate_cases.py --configs-only
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

CASES_DIR = Path(__file__).resolve().parent
SCRIPT = CASES_DIR / 'generate_cases.vspscript'
MESH_FILES = ('case.vspgeom', 'case.vkey', 'case.csf')

CASES = {
    'rect_wing_small':  dict(sref=6.0, cref=1.0, bref=6.0, xcg=0.25, quadtrees=0, symmetry=0),
    'wing_tail_medium': dict(sref=15.0, cref=1.555556, bref=10.0, xcg=1.15, quadtrees=1, symmetry=0),
    'wing_tail_large':  dict(sref=15.0, cref=1.555556, bref=10.0, xcg=1.15, quadtrees=1, symmetry=0),
    # Half span (y >= 0) of rect_wing_small; reference values are those of the full wing.
    'rect_half_wing':   dict(sref=6.0, cref=1.0, bref=6.0, xcg=0.25, quadtrees=0, symmetry=1),
}


def write_vspaero(
    path: Path,
    sref: float,
    cref: float,
    bref: float,
    xcg: float,
    mach: float = 0.3,
    aoa: float = 4.0,
    beta: float = 0.0,
    wake_iters: int = 1,
    wake_nodes: int = 16,
    far_away: float = 1000.0,
    quadtrees: int = 0,
    symmetry: int = 0,
):
    # OpenVSP 3.57.1 vspaero reads Symmetry as an integer (0 or 1).
    text = f"""Sref = {sref:.6f}
Cref = {cref:.6f}
Bref = {bref:.6f}
X_cg = {xcg:.6f}
Y_cg = 0.000000
Z_cg = 0.000000
Mach = {mach:.6f}
AoA = {aoa:.6f}
Beta = {beta:.6f}
Vinf = 100.000000
Rho = 1.225000
ReCref = 6000000.000000
ClMax = -1.000000
MaxTurningAngle = -1.000000
Symmetry = {int(symmetry)}
FarDist = -1.000000
NumWakeNodes = {wake_nodes}
WakeIters = {wake_iters}
NumberOfRotors = 0
NumberOfControlGroups = 0
Preconditioner = Matrix
FarAway = {far_away:.1f}
NumberOfQuadTrees = {quadtrees}
"""
    if quadtrees > 0:
        text += "1 2 0.000000\n"
    path.write_text(text, encoding='utf-8', newline='\n')


def sanitize_vkey(vkey_path: Path):
    """Replace the absolute path on line 2 of .vkey with the relative `case.vspgeom`."""
    lines = vkey_path.read_text(encoding='utf-8').splitlines()
    if len(lines) >= 2:
        lines[1] = 'case.vspgeom'
    vkey_path.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')


def inspect_vspgeom(vspgeom_path: Path) -> tuple:
    """Return (header, num_nodes, num_loops) from a VSPGEOM v3 file."""
    with vspgeom_path.open('r', encoding='utf-8', errors='replace') as f:
        header = f.readline().strip()
        _flag = f.readline().strip()
        counts = f.readline().strip().split()
        n_nodes = int(counts[0])
        n_loops = int(counts[1])
    return header, n_nodes, n_loops


def write_all_configs():
    for name, cfg in CASES.items():
        d = CASES_DIR / name
        d.mkdir(parents=True, exist_ok=True)
        write_vspaero(d / 'case.vspaero', wake_iters=1, wake_nodes=16, far_away=1000.0, **cfg)


def run_openvsp(vsp_bin: str, cases_dir: Path = CASES_DIR, script: Path = SCRIPT):
    """Run the OpenVSP script in a temporary directory and copy back only the mesh files."""
    with tempfile.TemporaryDirectory(prefix='vspaero_gpu_cases_') as tmp:
        work = Path(tmp)
        shutil.copy2(script, work / script.name)
        for name in CASES:
            (work / name).mkdir()
        subprocess.run([vsp_bin, '-script', script.name], cwd=work, check=True)
        copy_generated_meshes(work, cases_dir)


def copy_generated_meshes(work: Path, cases_dir: Path):
    """Copy case.vspgeom / case.vkey / case.csf of every known case from `work` to `cases_dir`."""
    copied = []
    for name in CASES:
        src_dir = work / name
        if not (src_dir / 'case.vspgeom').is_file():
            continue
        dst_dir = cases_dir / name
        dst_dir.mkdir(parents=True, exist_ok=True)
        for f in MESH_FILES:
            if (src_dir / f).is_file():
                shutil.copy2(src_dir / f, dst_dir / f)
                copied.append(dst_dir / f)
    return copied


def main():
    p = argparse.ArgumentParser(description='Regenerate open OpenVSP v3 benchmark cases.')
    p.add_argument('--vsp', default='', help='Path to OpenVSP `vsp` executable (optional if on PATH)')
    p.add_argument('--configs-only', action='store_true', help='Only write case.vspaero and sanitize existing .vkey files')
    a = p.parse_args()

    write_all_configs()
    if not a.configs_only:
        vsp_bin = a.vsp or shutil.which('vsp')
        if not vsp_bin:
            raise SystemExit('OpenVSP `vsp` not found. Pass --vsp /path/to/vsp or --configs-only.')
        run_openvsp(vsp_bin)

    for cname in CASES:
        cdir = CASES_DIR / cname
        vkey = cdir / 'case.vkey'
        vgeom = cdir / 'case.vspgeom'
        if vkey.is_file():
            sanitize_vkey(vkey)
        if vgeom.is_file():
            hdr, nn, nl = inspect_vspgeom(vgeom)
            sz_kb = vgeom.stat().st_size / 1024.0
            print(f'{cname:18s}: {hdr} | nodes={nn:6d} | loops={nl:6d} | {sz_kb:7.1f} KB')
        else:
            print(f'{cname:18s}: no mesh yet (run with --vsp to generate)')


if __name__ == '__main__':
    main()
