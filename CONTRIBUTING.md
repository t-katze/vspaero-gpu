# Contributing to `vspaero-gpu`

Contributions are welcome! Because `vspaero-gpu` is a derivative work of NASA
OpenVSP distributed under the **NASA Open Source Agreement (NOSA) Version 1.3**,
all contributions must comply with NOSA v1.3:

1. **License & Originality (NOSA v1.3, Section 3.G)**:
   - By submitting a pull request or patch, you represent that your contribution
     is your original creation (or that you have sufficient rights to contribute
     it) and agree to license it under the terms of NOSA v1.3 ([LICENSE](LICENSE)).
   - Do **not** submit proprietary aircraft geometries, third-party binary DLLs
     (such as NVIDIA NVRTC binaries), or copyrighted files from external
     projects.
2. **Numerical Accuracy Standard**:
   - All production optimizations must operate in FP64 (`double`).
   - Mode 1 (`VSPAERO_GPU_MODE=1`) must keep the CPU operation order without FMA
     (`--fmad=false`), so that it reproduces the CPU bits on CPU builds that do not
     contract to FMA.
   - Mode 4 (`VSPAERO_GPU_MODE=4`) must preserve printed `.polar` accuracy (no
     FP32 Biot–Savart approximations in production paths) and fall back cleanly
     to Mode 2 or CPU when VRAM or GPU features are unavailable.
   - A GPU step must never leave partial results behind: stage GPU results and
     apply them only after every batch succeeded, so the CPU fallback starts from
     untouched data (see `VSPAERO_GPU_TEST_FAIL` in the tests).
   - With the GPU off, the build must keep writing the same `.polar` bytes as the
     unmodified upstream solver (`build.sh --upstream-reference`,
     `tests/regression`).
3. **Modification Tracking (NOSA v1.3, Section 3.C)**:
   - Document any changes to upstream VSPAERO solver files in `CHANGELOG.md`
     with the date and summary of modifications.
