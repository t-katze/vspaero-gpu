---
name: Bug Report
about: Report a build failure, runtime crash, or numerical discrepancy
labels: bug
---

### Summary
Describe the bug or numerical discrepancy clearly.

### Environment
- OS & Compiler (e.g., Windows 11 MSVC 2022 / Ubuntu 24.04 GCC 13):
- GPU & Driver (e.g., NVIDIA L4, Driver 580.82, CUDA 13.0):
- `vspaero-gpu` commit / tag:
- Upstream OpenVSP tag (`OpenVSP_3.57.1`, etc.):
- Build flags (`default` or `--skip-core-fix`):

### Environment Variables & Command
```bash
VSPAERO_CORE_MODE=0 VSPAERO_GPU_MODE=4 VSPAERO_EDGE_LIST_OPT=1 ./dist/vspaero -omp 8 case
```

### Comparison Against CPU (`VSPAERO_GPU_MODE=0`)
Please include CPU vs GPU `.polar` / `.stab` differences and the `VSPAERO_GPU` lines from `run.log`.
