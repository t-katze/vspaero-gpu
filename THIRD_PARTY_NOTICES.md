# Third-Party Notices

This repository contains only original patch scripts, GPU acceleration source
files (`src/GpuMatvec.H`, `src/GpuMatvec.C`), build wrappers, and documentation
licensed under the **NASA Open Source Agreement (NOSA) Version 1.3** (see
[LICENSE](LICENSE) and [NOTICE](NOTICE)).

No proprietary or third-party binary libraries are bundled in this repository.
The following external components are fetched or loaded dynamically at build or
run time and remain subject to their respective licenses:

## 1. OpenVSP (`src/vsp_aero/Solver`)

- **Upstream**: https://github.com/OpenVSP/OpenVSP (`OpenVSP_3.57.1`, commit `db456f703b28991c9fe269a393a297ef12c030aa`)
- **License**: NASA Open Source Agreement (NOSA) Version 1.3
- **Usage**: Cloned on demand by `build.ps1` / `build.sh` (sparse checkout of `src/vsp_aero`), patched in the build output directory, and compiled locally.
- **Note**: If you redistribute compiled binaries (`vspaero` / `vspaero.exe`), NOSA v1.3 Section 3.A.2 requires that you include `LICENSE` and make the complete corresponding source code freely available.

## 2. NVIDIA CUDA Driver API and NVRTC

- **Components**:
  - Windows: `nvcuda.dll` (from installed NVIDIA display driver) and `nvrtc64_120_0.dll` / `nvrtc-builtins64_128.dll` (from PyPI package `nvidia-cuda-nvrtc-cu12 == 12.8.93`, optionally downloaded with SHA-256 verification by `get_nvrtc.ps1`).
  - Linux / Google Colab: `libcuda.so.1` and `libnvrtc.so.13` / `libnvrtc.so.12` (from the system NVIDIA driver / CUDA runtime).
- **License**: NVIDIA CUDA Toolkit End User License Agreement (EULA) — https://docs.nvidia.com/cuda/eula/index.html
- **Usage**: Dynamically loaded at run time (`LoadLibraryExA` restricted to the application directory and System32 on Windows, `dlopen` on Linux). No NVIDIA headers, static libraries, or DLLs are stored in this repository. `get_nvrtc.ps1` extracts the DLLs only from the SHA-256 verified wheel and records their hashes in `nvrtc.sha256.json`.
- **Redistribution Warning**: Do **not** commit or redistribute NVIDIA NVRTC DLLs unless permitted by the NVIDIA CUDA Toolkit EULA. Have users fetch them locally with `get_nvrtc.ps1` or use their system CUDA installation.

## 3. Google Colab CLI (`google-colab-cli`, optional)

- **Upstream**: https://github.com/googlecolab/google-colab-cli
- **License**: Apache License 2.0
- **Usage**: Optional external CLI invoked as a subprocess by `colab/colab_vspaero.py`. Not bundled in this repository.

## 4. Export Control Notice (NOSA v1.3, Section 3.J)

Recipients are advised that export of software or technical data may be subject
to applicable export control laws and regulations (including U.S. export
control regulations referenced in NOSA v1.3 Section 3.J). Users are solely
responsible for compliance with all applicable laws.
