"""Run a prepared VSPAERO case on a Google Colab GPU via google-colab-cli.

Usage (Linux / macOS / WSL, or Windows with the colab CLI installed in WSL2):
  # 1. Start a Colab GPU session and build vspaero-gpu once on the VM:
  python colab_vspaero.py init --session vspaero --gpu T4

  # 2. Run one prepared case directory. Only the solver inputs are uploaded (see below):
  python colab_vspaero.py run --session vspaero --case-dir ./my_case --out-dir ./my_case_out \\
      --gpu-mode 4 --core-mode 0 --omp 4

  # 3. Stop the Colab session when done (releases the VM and stops compute-unit billing):
  python colab_vspaero.py stop --session vspaero

Uploaded inputs (exact names, case name `case`, as read by OpenVSP 3.57.1 vspaero):
  case.vspgeom, case.vspaero                      required
  case.vkey                                       if present (line 2 is replaced by `case.vspgeom`,
                                                  so no local path leaves the machine)
  case.ControlSurfaces.taglist                    if present; then also case.csf and every
                                                  `<name>.tag` listed in it (same directory only)
  case.groups                                     if present
  case_DegenGeom.csv                              only with --include-degengeom (rotor disks)
  --extra-input NAME                              explicit additional files of the case directory
Nothing else is uploaded: no .vsp3, CAD, mesh exports or solver outputs (case.group.N are outputs).

Each `run` uses its own run ID on the VM (/content/vspaero_runs/<run-id>/). The solver runs as a
detached job that records its own status, so a dropped Colab connection never starts a second
solver: the script reconnects and waits for the same run (or use `collect --run-id`).

Requires `google-colab-cli` (`colab` command in PATH on Linux/macOS/WSL). On Windows, if `colab`
is not found natively, this script calls it inside WSL2 (`wsl.exe`) and converts drive paths
such as C:\\x to /mnt/c/x.
"""
import argparse
import io
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
CASE = 'case'
REQUIRED_INPUTS = (f'{CASE}.vspgeom', f'{CASE}.vspaero')
OPTIONAL_INPUTS = (f'{CASE}.vkey', f'{CASE}.groups')
TAGLIST = f'{CASE}.ControlSurfaces.taglist'
CSF = f'{CASE}.csf'
DEGENGEOM = f'{CASE}_DegenGeom.csv'
FORBIDDEN_SUFFIXES = ('.vsp3', '.stl', '.blend', '.obj', '.fbx', '.step', '.stp', '.igs', '.iges')
REMOTE_ROOT = '/content/vspaero_runs'
REMOTE_SOLVER = '/content/vspaero_work/dist/vspaero'


class CaseInputError(SystemExit):
    """Raised (before anything is uploaded) when the case inputs are incomplete or unsafe."""


def is_wsl_bridge():
    if shutil.which('colab') or shutil.which('colab.exe'):
        return False
    if os.name == 'nt' and shutil.which('wsl.exe'):
        return True
    raise SystemExit(
        'google-colab-cli (`colab`) was not found in PATH.\n'
        'Install it in Linux/macOS/WSL with:  uv tool install google-colab-cli\n'
        'or:  pip install google-colab-cli'
    )


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ':':
        drive = s[0].lower()
        rest = s[2:].replace('\\', '/')
        return f'/mnt/{drive}{rest}'
    return s.replace('\\', '/')


def run_colab(args, use_wsl=None, retry_conn_lost=False):
    """Run one colab CLI command. With retry_conn_lost, a dropped websocket re-runs the same
    command; only use it for idempotent remote scripts (the run/wait scripts below are)."""
    if use_wsl is None:
        use_wsl = is_wsl_bridge()
    if use_wsl:
        cmdline = 'colab ' + ' '.join(shlex.quote(a) for a in args)
        cmd = ['wsl.exe', 'bash', '-lc', cmdline]
    else:
        colab_bin = shutil.which('colab') or shutil.which('colab.exe')
        cmd = [colab_bin, *args]
    attempts = 3 if retry_conn_lost else 1
    for attempt in range(1, attempts + 1):
        print('>', ' '.join(cmd), flush=True)
        if not retry_conn_lost:
            r = subprocess.run(cmd)
            if r.returncode != 0:
                raise SystemExit(r.returncode)
            return
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
        lost = False
        assert p.stdout is not None
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if 'Connection was lost.' in line:
                lost = True
                break
        if lost:
            p.kill()
            p.wait(timeout=10)
            if attempt < attempts:
                print(f'[colab_vspaero] Colab connection dropped (attempt {attempt}/{attempts}); '
                      'reconnecting to the same run in 3 s...', flush=True)
                time.sleep(3)
                continue
            raise SystemExit(1)
        rc = p.wait()
        if rc != 0:
            raise SystemExit(rc)
        return


def pack_vspaero_gpu(dst_tar: Path):
    include = [
        'CMakeLists.txt', 'build.sh', 'LICENSE', 'NOTICE',
        'src/GpuMatvec.H', 'src/GpuMatvec.C',
        'patches/apply_core_fix.py',
        'patches/apply_gpu_accelerator.py', 'patches/apply_list_optimizations.py',
    ]
    with tarfile.open(dst_tar, 'w:gz') as tf:
        for rel in include:
            full = PKG_ROOT / rel
            if not full.is_file():
                raise FileNotFoundError(full)
            tf.add(full, arcname=f'vspaero-gpu/{rel}')


def is_plain_file_name(name: str) -> bool:
    """True for a bare file name: no directory part, no drive, not '.'/'..'."""
    if not name or name in ('.', '..'):
        return False
    if any(c in name for c in ('/', '\\', ':', '\0')):
        return False
    return True


def read_taglist(path: Path) -> list:
    """Control-surface names as upstream reads them: an integer N, then N whitespace-separated names."""
    tokens = path.read_text(encoding='utf-8', errors='replace').split()
    if not tokens:
        raise CaseInputError(f'{path.name} is empty')
    try:
        n = int(tokens[0])
    except ValueError:
        raise CaseInputError(f'{path.name}: the first entry must be the number of control surfaces, got {tokens[0]!r}')
    names = tokens[1:1 + n]
    if n < 0 or len(names) != n:
        raise CaseInputError(f'{path.name} declares {n} control surfaces but lists {len(names)} names')
    return names


def select_case_inputs(case_dir: Path, include_degengeom: bool = False, extra_inputs=()):
    """Return the exact solver input files of `case_dir` (see the module docstring).

    Raises CaseInputError, before anything is uploaded, if a required file or a control-surface
    dependency is missing, or if a name would read outside the case directory."""
    case_dir = Path(case_dir)
    root = case_dir.resolve()
    selected = []
    missing = []

    def add(name: str, required: bool):
        f = case_dir / name
        if f.is_file():
            if f not in selected:
                selected.append(f)
        elif required:
            missing.append(name)

    for name in REQUIRED_INPUTS:
        add(name, True)
    for name in OPTIONAL_INPUTS:
        add(name, False)

    taglist = case_dir / TAGLIST
    if taglist.is_file():
        add(TAGLIST, True)
        add(CSF, True)   # upstream exits without case.csf when control surfaces are defined
        for tag in read_taglist(taglist):
            if not is_plain_file_name(tag):
                raise CaseInputError(f'{TAGLIST}: control-surface name {tag!r} is not a plain file name '
                                     '(only tags in the case directory are uploaded)')
            tag_file = case_dir / f'{tag}.tag'
            if tag_file.is_file() and tag_file.resolve().parent != root:
                raise CaseInputError(f'{tag_file.name} resolves outside the case directory')
            add(f'{tag}.tag', True)

    degen = case_dir / DEGENGEOM
    if degen.is_file():
        if include_degengeom:
            add(DEGENGEOM, True)
        else:
            print(f'Note: {DEGENGEOM} exists but is not uploaded (rotor disks defined in it are '
                  'ignored on Colab); pass --include-degengeom to send it.', flush=True)

    for name in extra_inputs:
        if not is_plain_file_name(name):
            raise CaseInputError(f'--extra-input {name!r} must be a file name in the case directory')
        if name.lower().endswith(FORBIDDEN_SUFFIXES):
            raise CaseInputError(f'--extra-input {name!r} is a model/CAD file and is never uploaded')
        add(name, True)

    if missing:
        raise CaseInputError(f'{case_dir}: missing solver input(s): ' + ', '.join(missing))
    return selected


def sanitized_bytes(f: Path) -> bytes:
    """File contents as uploaded: case.vkey gets line 2 (the local .vspgeom path) replaced."""
    data = f.read_bytes()
    if f.name == f'{CASE}.vkey':
        text = data.decode('utf-8', errors='replace')
        lines = text.splitlines()
        if len(lines) >= 2:
            lines[1] = f'{CASE}.vspgeom'
        data = ('\n'.join(lines) + '\n').encode('utf-8')
    return data


def pack_case(case_dir: Path, dst_tar: Path, include_degengeom: bool = False, extra_inputs=()):
    files = select_case_inputs(case_dir, include_degengeom, extra_inputs)
    print('Packing solver inputs:', ', '.join(f.name for f in files), flush=True)
    with tarfile.open(dst_tar, 'w:gz') as tf:
        for f in files:
            data = sanitized_bytes(f)
            info = tarfile.TarInfo(name=f.name)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(data))
    return files


RUN_ID_RE = re.compile(r'^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}$')


def new_run_id() -> str:
    return time.strftime('%Y%m%d-%H%M%S') + '-' + secrets.token_hex(4)


def check_run_id(run_id: str) -> str:
    """Run IDs are embedded in the generated remote scripts, so only the generated format is accepted."""
    if not RUN_ID_RE.match(run_id or ''):
        raise SystemExit(f'invalid run ID {run_id!r} (expected e.g. 20261211-153000-1a2b3c4d)')
    return run_id


REMOTE_WORK = '/content/vspaero_work'
REMOTE_PKG_TAR = '/content/vspaero-gpu.tar.gz'


# The build takes minutes; a Colab connection often drops in that time, and a build run inside the
# `colab exec` connection dies with it (seen 2026-12-11). So, like the solver runs, the build runs
# detached on the VM and records its own state; `init` starts it (idempotent) and then waits for it
# with a separate script that can reconnect.
BUILD_JOB_PY = r'''
import json, os, pathlib, subprocess, sys, time
root = pathlib.Path(__file__).resolve().parent
spec = json.loads((root / 'build_job.json').read_text(encoding='utf-8'))
def write_status(state):
    tmp = root / 'build_status.json.tmp'
    tmp.write_text(json.dumps(state), encoding='utf-8')
    os.replace(tmp, root / 'build_status.json')
t0 = time.time()
with (root / 'build.log').open('wb') as log:
    for cmd in (['nvidia-smi', '--query-gpu=name,memory.total,compute_cap,driver_version', '--format=csv'],
                ['bash', '-lc', 'echo "CPU: $(nproc) threads"; free -h | head -n 2']):
        try:
            log.write(subprocess.run(cmd, capture_output=True).stdout); log.flush()
        except OSError:
            pass
    try:
        rc = subprocess.call(spec['cmd'], cwd=root, stdout=log, stderr=subprocess.STDOUT)
    except OSError as exc:
        log.write(f'cannot start the build: {exc}\n'.encode()); rc = 127
write_status({'state': 'done', 'rc': rc, 'seconds': time.time() - t0, 'pid': os.getpid()})
'''


def make_remote_build_start_py(root: str = REMOTE_WORK, package_tar: str = REMOTE_PKG_TAR, build_cmd=None) -> str:
    """Unpack the uploaded package and start the build detached. Idempotent: reports a finished or
    running build instead of starting another; a build whose process is gone (or that failed) is
    started again."""
    if build_cmd is None:
        build_cmd = ['bash', f'{root}/vspaero-gpu/build.sh', f'{root}/dist']
    return f'''
import json, os, pathlib, subprocess, sys, tarfile
root = pathlib.Path({root!r})
status = root / 'build_status.json'
def alive(pid):
    return pid is not None and os.path.exists(f'/proc/{{pid}}') if os.name != 'nt' else False
if status.exists():
    s = json.loads(status.read_text(encoding='utf-8'))
    if s.get('state') == 'done' and s.get('rc') == 0:
        print('vspaero-gpu already built:', s, flush=True); raise SystemExit(0)
    if s.get('state') == 'running' and (alive(s.get('pid')) or os.name == 'nt'):
        print('build already running:', s, flush=True); raise SystemExit(0)
    print('previous build did not finish (', s, '); starting again', flush=True)
root.mkdir(parents=True, exist_ok=True)
with tarfile.open({package_tar!r}, 'r:gz') as tf:
    tf.extractall(root, filter='data')
(root / 'build_job.py').write_text({BUILD_JOB_PY!r}, encoding='utf-8')
(root / 'build_job.json').write_text(json.dumps({{'cmd': {list(build_cmd)!r}}}), encoding='utf-8')
kw = {{'start_new_session': True}} if os.name != 'nt' else {{}}
with (root / 'build_job.err').open('wb') as err:
    p = subprocess.Popen([sys.executable, str(root / 'build_job.py')], cwd=root,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, **kw)
tmp = root / 'build_status.json.tmp'
tmp.write_text(json.dumps({{'state': 'running', 'pid': p.pid}}), encoding='utf-8')
os.replace(tmp, status)
print('build started (pid', p.pid, ')', flush=True)
'''


def make_remote_build_wait_py(root: str = REMOTE_WORK, poll_s: float = 15.0) -> str:
    """Wait for the detached build and print its summary (idempotent; safe to rerun after a drop)."""
    return f'''
import json, pathlib, time
root = pathlib.Path({root!r})
status = root / 'build_status.json'
if not status.exists():
    raise SystemExit('no build was started on this VM')
t0 = time.time()
while True:
    try:
        s = json.loads(status.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        time.sleep(0.1); continue
    if s.get('state') == 'done':
        break
    print(f'  ... building ({{time.time() - t0:.0f}} s)', flush=True)
    time.sleep({float(poll_s)!r})
log = root / 'build.log'
txt = log.read_text(encoding='utf-8', errors='replace') if log.exists() else ''
for line in txt.splitlines():
    if any(k in line for k in ('patched ', 'Built ', 'Found OpenMP', 'CXX compiler', 'CPU:', 'Mem:', 'NVIDIA')):
        print(line, flush=True)
if s['rc'] != 0:
    print('--- Last 60 lines of build.log ---')
    for line in txt.splitlines()[-60:]:
        print(line)
    raise SystemExit(s['rc'])
print(f"vspaero-gpu built in {{s['seconds']:.1f}} s -> {{root}}/dist/vspaero", flush=True)
'''


# Runs detached on the VM (started by the start script); writes its own status so that the
# local side can always reattach to the same run instead of starting the solver again.
REMOTE_JOB_PY = r'''
import json, os, pathlib, subprocess, tarfile, time
run = pathlib.Path(__file__).resolve().parent
job = json.loads((run / 'job.json').read_text(encoding='utf-8'))
work = run / 'work'

def write_status(state):
    tmp = run / 'status.json.tmp'
    tmp.write_text(json.dumps(state), encoding='utf-8')
    for attempt in range(50):
        try:
            os.replace(tmp, run / 'status.json')
            return
        except PermissionError:   # Windows: a reader has the file open for a moment
            time.sleep(0.1)
    os.replace(tmp, run / 'status.json')

env = os.environ.copy()
env.update(job['env'])
ld = env.get('LD_LIBRARY_PATH', '')
env['LD_LIBRARY_PATH'] = '/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu' + (':' + ld if ld else '')
t0 = time.time()
try:
    with (work / 'run.log').open('wb') as log:
        rc = subprocess.call(job['cmd'], cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
except OSError as exc:
    (work / 'run.log').write_text(f'cannot start solver: {exc}\n', encoding='utf-8')
    rc = 127
seconds = time.time() - t0
peak = None
try:
    import resource
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1024.0 * 1024.0)
except Exception:
    pass
tmp_tar = run / 'case_out.tar.gz.tmp'
with tarfile.open(tmp_tar, 'w:gz') as tf:
    for f in sorted(work.iterdir()):
        if f.is_file() and f.suffix.lower() not in ('.vspgeom', '.vsp3'):
            tf.add(f, arcname=f.name)
os.replace(tmp_tar, run / 'case_out.tar.gz')
write_status({'state': 'done', 'rc': rc, 'seconds': seconds, 'peak_rss_gib': peak})
'''


def make_remote_start_py(run_id: str, input_tar: str, cmd: list, env_map: dict,
                         root: str = REMOTE_ROOT) -> str:
    """Script that unpacks the inputs into <root>/<run_id>/work and starts the detached job.
    Idempotent: if the run already exists it only reports its state."""
    check_run_id(run_id)
    return f'''
import json, os, pathlib, subprocess, sys, tarfile
run = pathlib.Path({root!r}) / {run_id!r}
status = run / 'status.json'
if status.exists():
    print('run {run_id} already started:', status.read_text(encoding='utf-8'), flush=True)
    raise SystemExit(0)
work = run / 'work'
work.mkdir(parents=True, exist_ok=True)
with tarfile.open({input_tar!r}, 'r:gz') as tf:
    tf.extractall(work, filter='data')
(run / 'job.py').write_text({REMOTE_JOB_PY!r}, encoding='utf-8')
(run / 'job.json').write_text(json.dumps({{'cmd': {list(cmd)!r}, 'env': {dict(env_map)!r}}}), encoding='utf-8')
tmp = run / 'status.json.tmp'
tmp.write_text(json.dumps({{'state': 'running'}}), encoding='utf-8')
os.replace(tmp, status)
with (run / 'job.err').open('wb') as err:
    kw = {{'start_new_session': True}} if os.name != 'nt' else {{}}
    p = subprocess.Popen([sys.executable, str(run / 'job.py')], cwd=run,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, **kw)
try:
    os.remove({input_tar!r})
except OSError:
    pass
print('started run {run_id} (job pid', p.pid, ')', flush=True)
'''


def make_remote_wait_py(run_id: str, root: str = REMOTE_ROOT, poll_s: float = 10.0) -> str:
    """Script that waits for the run to finish and prints its summary (idempotent)."""
    check_run_id(run_id)
    return f'''
import json, pathlib, time
run = pathlib.Path({root!r}) / {run_id!r}
status = run / 'status.json'
if not status.exists():
    raise SystemExit('run {run_id} was not found on this VM')
t0 = time.time()
while True:
    try:
        s = json.loads(status.read_text(encoding='utf-8'))
    except (OSError, ValueError):   # being replaced at this moment
        time.sleep(0.1)
        continue
    if s.get('state') == 'done':
        break
    print(f'  ... run {run_id} running ({{time.time() - t0:.0f}} s)', flush=True)
    time.sleep({float(poll_s)!r})
log = run / 'work' / 'run.log'
txt = log.read_text(encoding='latin-1', errors='replace') if log.exists() else ''
for line in txt.splitlines():
    if any(k in line for k in ('VSPAERO_GPU', 'VSPAERO_LISTS', 'VSPAERO_TIMING', 'Total setup', 'Forward Mode:')):
        print(line, flush=True)
peak = s.get('peak_rss_gib')
print(f"Finished run {run_id}: rc={{s['rc']}} in {{s['seconds']:.2f}} s" + (f', peak child RSS {{peak:.2f}} GiB' if peak is not None else ''), flush=True)
if s['rc'] != 0:
    print('--- Last 40 lines of run.log ---')
    for line in txt.splitlines()[-40:]:
        print(line)
    raise SystemExit(s['rc'])
'''


def _path_arg(p: Path, use_wsl: bool) -> str:
    return win_to_wsl(p) if use_wsl else str(p)


def _exec_script(session: str, text: str, use_wsl: bool, retry: bool):
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / 'remote.py'
        script.write_text(text, encoding='utf-8')
        run_colab(['exec', '-s', session, '--timeout', '0', '-f', _path_arg(script, use_wsl)],
                  use_wsl=use_wsl, retry_conn_lost=retry)


def _download_results(session: str, run_id: str, out_dir: Path, use_wsl: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        out_tar = Path(tmp) / 'case_out.tar.gz'
        run_colab(['download', '-s', session, f'{REMOTE_ROOT}/{run_id}/case_out.tar.gz',
                   _path_arg(out_tar, use_wsl)], use_wsl=use_wsl)
        with tarfile.open(out_tar, 'r:gz') as tf:
            tf.extractall(out_dir, filter='data')
    print(f'Results of run {run_id} extracted to {out_dir}')


def cmd_init(a):
    use_wsl = is_wsl_bridge()
    if not a.reuse_session:
        new_args = ['new', '-s', a.session]
        if a.gpu and a.gpu.upper() != 'NONE':
            new_args += ['--gpu', a.gpu]
        if a.high_mem:
            new_args.append('--high-mem')
        run_colab(new_args, use_wsl=use_wsl)
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / 'vspaero-gpu.tar.gz'
        pack_vspaero_gpu(tar)
        run_colab(['upload', '-s', a.session, _path_arg(tar, use_wsl), REMOTE_PKG_TAR], use_wsl=use_wsl)
    time.sleep(2)
    # Detached and idempotent, so a dropped connection reconnects to the same build (retry=True).
    _exec_script(a.session, make_remote_build_start_py(), use_wsl, retry=True)
    _exec_script(a.session, make_remote_build_wait_py(), use_wsl, retry=True)


def cmd_run(a):
    case_dir = Path(a.case_dir).resolve()
    out_dir = Path(a.out_dir).resolve()
    run_id = new_run_id()
    input_remote = f'/content/vspaero_in_{run_id}.tar.gz'
    env_map = {
        'VSPAERO_CORE_MODE': str(a.core_mode),
        'VSPAERO_GPU_MODE': str(a.gpu_mode),
        'VSPAERO_EDGE_LIST_OPT': str(a.edge_list_opt),
        'VSPAERO_TIMING': '1',
    }
    if a.gpu_check:
        env_map['VSPAERO_GPU_CHECK'] = '1'
    cmd = [REMOTE_SOLVER, '-omp', str(a.omp)] + (['-stab'] if a.stab else []) + list(a.extra_arg or []) + [CASE]
    with tempfile.TemporaryDirectory() as tmp:
        in_tar = Path(tmp) / 'case_in.tar.gz'
        pack_case(case_dir, in_tar, a.include_degengeom, a.extra_input or [])   # validates before any upload
        use_wsl = is_wsl_bridge()
        print(f'Run ID: {run_id} (use `collect --run-id {run_id}` if this command is interrupted)', flush=True)
        run_colab(['upload', '-s', a.session, _path_arg(in_tar, use_wsl), input_remote], use_wsl=use_wsl)
    time.sleep(2)
    _exec_script(a.session, make_remote_start_py(run_id, input_remote, cmd, env_map), use_wsl, retry=True)
    _exec_script(a.session, make_remote_wait_py(run_id), use_wsl, retry=True)
    _download_results(a.session, run_id, out_dir, use_wsl)


def cmd_collect(a):
    check_run_id(a.run_id)
    use_wsl = is_wsl_bridge()
    _exec_script(a.session, make_remote_wait_py(a.run_id), use_wsl, retry=True)
    _download_results(a.session, a.run_id, Path(a.out_dir).resolve(), use_wsl)


def cmd_stop(a):
    use_wsl = is_wsl_bridge()
    if a.all:
        run_colab(['stop', '--all'], use_wsl=use_wsl)
    else:
        run_colab(['stop', '-s', a.session], use_wsl=use_wsl)


def cmd_status(a):
    use_wsl = is_wsl_bridge()
    run_colab(['sessions'], use_wsl=use_wsl)
    run_colab(['usage'], use_wsl=use_wsl)


def main():
    p = argparse.ArgumentParser(description='Run vspaero-gpu on a Google Colab GPU via google-colab-cli.')
    sub = p.add_subparsers(dest='cmd', required=True)

    p_init = sub.add_parser('init', help='Start a Colab GPU session and build vspaero-gpu')
    p_init.add_argument('--session', default='vspaero')
    p_init.add_argument('--gpu', default='T4', help='Colab GPU type: T4, L4, A100, H100, or NONE')
    p_init.add_argument('--high-mem', action='store_true', help='Request high-RAM VM shape (Colab Pro/Pro+)')
    p_init.add_argument('--reuse-session', action='store_true', help='Build on an already-running session')
    p_init.set_defaults(fn=cmd_init)

    p_run = sub.add_parser('run', help='Upload the solver inputs, solve on the Colab GPU, download the outputs')
    p_run.add_argument('--session', default='vspaero')
    p_run.add_argument('--case-dir', required=True)
    p_run.add_argument('--out-dir', required=True)
    p_run.add_argument('--omp', type=int, default=4)
    p_run.add_argument('--stab', action='store_true')
    p_run.add_argument('--gpu-mode', type=int, default=4, choices=(0, 1, 2, 3, 4))
    p_run.add_argument('--core-mode', type=int, default=0, choices=(0, 1, 2, 3),
                       help='Vortex core model: 0=upstream OpenVSP (default), 1=cutoff, 2=smooth core, 3=none')
    p_run.add_argument('--edge-list-opt', type=int, default=1, choices=(0, 1))
    p_run.add_argument('--gpu-check', action='store_true')
    p_run.add_argument('--include-degengeom', action='store_true', help=f'Also upload {DEGENGEOM} (rotor disks)')
    p_run.add_argument('--extra-input', action='append', default=[],
                       help='Additional input file name in the case directory to upload (repeatable)')
    p_run.add_argument('--extra-arg', action='append', default=[], help='Extra CLI argument passed to vspaero')
    p_run.set_defaults(fn=cmd_run)

    p_col = sub.add_parser('collect', help='Wait for an earlier run and download its outputs')
    p_col.add_argument('--session', default='vspaero')
    p_col.add_argument('--run-id', required=True)
    p_col.add_argument('--out-dir', required=True)
    p_col.set_defaults(fn=cmd_collect)

    p_stop = sub.add_parser('stop', help='Stop the Colab GPU session')
    p_stop.add_argument('--session', default='vspaero')
    p_stop.add_argument('--all', action='store_true', help='Stop ALL active Colab sessions of the account')
    p_stop.set_defaults(fn=cmd_stop)

    p_st = sub.add_parser('status', help='Show active Colab sessions and compute unit usage')
    p_st.set_defaults(fn=cmd_status)

    a = p.parse_args()
    a.fn(a)


if __name__ == '__main__':
    main()
