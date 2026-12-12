# Running `vspaero-gpu` on Google Colab CLI

`colab_vspaero.py` builds and runs `vspaero-gpu` (OpenVSP 3.57.1 base) on Google Colab GPUs
(`T4`, `L4`, `A100`, `H100`) from the command line with Google's
[`google-colab-cli`](https://github.com/googlecolab/google-colab-cli).

> **Data privacy**: only upload case files that you are allowed to send to Google's servers.
> `colab_vspaero.py` uploads **only the solver inputs, by exact name** (case name `case`):
> `case.vspgeom`, `case.vspaero`, `case.vkey` (its line 2, a local path, is replaced by
> `case.vspgeom` in the upload), `case.groups`, and — only when `case.ControlSurfaces.taglist`
> exists — the taglist, `case.csf` and the `<name>.tag` files it lists (same directory only).
> `case_DegenGeom.csv` is sent only with `--include-degengeom`, other files only with
> `--extra-input NAME`. Missing dependencies are reported **before** anything is uploaded.
> Nothing else is sent (no `.vsp3`, CAD, mesh exports or solver outputs). Google Drive is not
> mounted. Run `stop` when finished to delete the VM.

## 1. Prerequisites

Install `google-colab-cli` on Linux, macOS, or **WSL2 (Ubuntu)** on Windows:

```bash
# On WSL2 / headless Linux, include keyrings.alt so the OAuth login persists across commands
uv tool install google-colab-cli --with keyrings.alt
# or: pip install google-colab-cli keyrings.alt
```

> **WSL2 note**: headless Ubuntu in WSL2 normally has no SecretService/KWallet daemon. Without
> `keyrings.alt` (or `gnome-keyring`), `colab` cannot save its token (`Failed to save token to keyring`).

Authenticate once with `colab usage` and follow the printed OAuth URL.

On Windows the script uses a native `colab.exe` if one is on `PATH`, otherwise it calls `colab`
inside WSL2 and converts drive paths such as `C:\x` to `/mnt/c/x`.

## 2. Start a GPU session and build `vspaero-gpu`

```bash
python3 colab_vspaero.py init --session vspaero --gpu L4   # add --high-mem for a high-RAM VM
```

This starts the runtime, uploads the `vspaero-gpu` sources (no model files), and builds
`/content/vspaero_work/dist/vspaero` with `build.sh`, then prints the GPU/CPU/RAM resources and the
build summary. Compiled CUDA kernels are cached per user on the VM (`~/.cache/vspaero-gpu`).

The build takes a few minutes. It runs **detached** on the VM and records its own state
(`/content/vspaero_work/build_status.json`, log `build.log`), so a dropped Colab connection does not
stop it: the script reconnects and keeps waiting. If the command itself is interrupted, run it again
on the same session; it does not start a second build:

```bash
python3 colab_vspaero.py init --session vspaero --reuse-session
```

If the requested GPU type is not available, `colab new` fails (for example HTTP 503 for `A100`);
try another type. Some accounts can hold only one GPU session at a time.

## 3. Run a prepared case

```bash
python3 colab_vspaero.py run \
  --session vspaero \
  --case-dir ./my_prepared_case \
  --out-dir ./my_case_results \
  --gpu-mode 4 \
  --core-mode 0 \
  --omp 8
```

Each run gets its own run ID and remote directory (`/content/vspaero_runs/<run-id>/`). The solver
runs as a detached job that writes its own status; if the Colab connection drops, the script
reconnects to the **same** run and waits (the solver is never started twice). If the command
itself is interrupted, collect the run later:

```bash
python3 colab_vspaero.py collect --session vspaero --run-id 20261211-153000-1a2b3c4d --out-dir ./my_case_results
```

Useful flags:
- `--stab`: stability derivatives (`-stab`).
- `--core-mode 0`: upstream vortex core (default); `--core-mode 2`: optional smooth core (changes the model).
- `--gpu-mode 1`: FP64 matrix-free, CPU operation order; `--gpu-mode 4`: FP64 dense matrix (default).
- `--gpu-check`: compare the first 3 GPU products with the CPU.
- `--extra-arg <arg>`: extra `vspaero` argument (repeatable), e.g. `--extra-arg=-implicit`.
- `--include-degengeom`, `--extra-input NAME`: send additional inputs explicitly.

Results (`.polar`, `.lod`, `.stab`, `.adb`, `run.log`, …) are downloaded into `--out-dir`.

## 4. Things to know about Colab runtimes

- A runtime that stays idle for a while is deleted by Colab, **with everything on its disk**
  (solver build, run directories, unfetched results). Download results soon after a run finishes
  (`run` does this itself; `collect` after an interrupted command) and `stop` when done.
- Sessions are known only to the `colab` client that created them: a session started with a native
  Windows `colab.exe` is not listed by `colab` inside WSL2, and the other way round.
- Uploads of tens of megabytes can time out; `run` sends one case at a time.

## 5. Check usage and stop the session

```bash
python3 colab_vspaero.py status
python3 colab_vspaero.py stop --session vspaero     # --all stops every Colab session of the account
```
