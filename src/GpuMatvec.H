// vspaero-gpu: GPU acceleration and memory-optimized solver module for OpenVSP VSPAERO.
// Derived from OpenVSP 3.57.1 (NASA Open Source Agreement v1.3).
//
// Runtime-loaded NVIDIA CUDA Driver API (nvcuda.dll / libcuda.so) + NVRTC (nvrtc64_120_0.dll,
// libnvrtc.so.13 / .12) with a per-user disk CUBIN cache, so no CUDA Toolkit is required at build
// time and CPU fallback is automatic when no compatible GPU or NVRTC library is present.
//
// Environment variables (standard name / legacy compatibility alias):
//   VSPAERO_GPU_MODE  (alias: VSPAERO_DIAG_GPU)
//     0: CPU only
//     1: FP64, CPU operation order (--fmad=false); intended to reproduce the CPU bits on x86-64
//        builds that do not contract to FMA (MSVC /fp:precise, GCC without -march/FMA)
//     2: FP64 matrix-free vector form (precomputed static edges + chunked final velocities)
//     3: FP32 diagnostic mode (not for production)
//     4: FP64 exact dense influence-matrix cache + double2 DGEMV (fixed wake, subsonic)
//        with L2-aware active-slot strip contraction, Shared-Memory tiled FullMG kernels,
//        GPU final loop/edge velocities and GPU QuadTree velocity survey. Automatically falls
//        back to mode 2 if the dense matrix does not fit in free GPU memory.
//   VSPAERO_GPU_CHECK  (alias: VSPAERO_DIAG_GPU_CHECK)   verify first 3 products vs CPU
//   VSPAERO_GPU_DEVICE (alias: VSPAERO_DIAG_GPU_DEVICE)  CUDA device index (default 0)
//   VSPAERO_TIMING     (alias: VSPAERO_DIAG_TIMING)      print phase wall-clock totals at exit
//   VSPAERO_GPU_QUADTREE=0     keep the upstream CPU QuadTree survey (the GPU survey sums all
//                              MGLevel edges directly instead of the multipole lists)
//   VSPAERO_GPU_CACHE=0        disable the CUBIN disk cache; VSPAERO_GPU_CACHE_DIR overrides its
//                              directory (must be private to the user on Linux)
//   VSPAERO_NVRTC_LIBRARY      absolute path of an NVRTC library to try first
//   VSPAERO_GPU_TEST_FAIL      test hook only: <operation>:<n> fails the n-th GPU call

#ifndef VSPAERO_GPU_MATVEC_H
#define VSPAERO_GPU_MATVEC_H

#include <cstdint>

namespace VSPAERO_GPU {

    // Static edge geometry arrays (excluding Gamma/dGamma):
    //   0:X1 1:Y1 2:Z1 3:u 4:v 5:w 6:Length 7:KTFact 8:CoreWidth 9:Mach 10:Kappa
    const int NumStaticEdgeArrays = 11;
    const int NumEdgeArrays = 12;

    extern int ListGeneration;

    int Mode(void);
    int CoreMode(void);
    int Check(void);
    int Timing(void);
    double Now(void);
    void AddTime(const char *Name, double Seconds);

    // Initialize CUDA context and compile/load cached kernels; returns false if unavailable.
    bool Ready(void);
    int DeviceL2CacheBytes(void);

    // Upload static edge geometry + flags once per geometry hash.
    // Flags: bit 0 wake edge, bit 1 concave TE, bit 2 symmetry-plane edge, bit 3 SurfaceID()==0.
    bool UploadStaticEdges(uint64_t GeomHash, int NumSlots, const double *EdgeStatic11,
                           const int *Flags, double Tol1, double Tol2);

    // Upload edge strengths (Gamma or dGamma, NumSlots doubles).
    bool UploadEdgeStrengths(int NumSlots, const double *Strengths);

    // Full CSR list & target upload for matrix-free modes (1, 2, 3).
    bool UploadLists(int NumEntries, const long long *RowPtr, const int *Col, int NumSlots);
    bool UploadTargets(uint64_t TargetHash, int NumEntries, const double *Target, const int *Active);
    bool ApplyMatrixFree(int NumEntries, int NumSlots, const double *Strengths,
                         double Tol1, double Tol2, int Symmetry, double *Out, int ForceMode = 0);

    // Chunked general CSR velocity evaluations (modes 1/2/4).
    bool EvalLoopChunk(int NumChunk, const long long *RowPtr, const int *Col,
                       const double *Target, const int *Active, int NumSlots,
                       double Tol1, double Tol2, int Symmetry, double *Out3, int ForceMode = 0);
    bool EvalEdgeChunk(int NumChunk, const long long *RowPtr, const int *Col,
                       const double *Target, int NumSlots,
                       double Tol1, double Tol2, int Symmetry, double *Out6, int ForceMode = 0);

    // Shared-Memory tiled direct evaluations over a contiguous range of edge slots
    // [SlotBegin, SlotBegin + NumEdges), with optional sparse miss/extra diff patch
    // (zero full-CSR transfer, zero CPU deduplication).
    bool EvalAllEdgesLoopBatch(int NumPts, const double *Target3, int SlotBegin, int NumEdges,
                               int Symmetry, double *Out3);
    bool EvalAllEdgesEdgeBatch(int NumPts, const double *Target3, int SlotBegin, int NumEdges,
                               int Symmetry, double *Out6);
    bool EvalAllEdgesLoopWithDiffBatch(int NumPts, const double *Target3, int SlotBegin, int NumEdges,
                                       const long long *MissRowPtr, const int *MissSlots,
                                       const long long *ExtraRowPtr, const int *ExtraSlots,
                                       int Symmetry, double *Out3);
    bool EvalAllEdgesEdgeWithDiffBatch(int NumPts, const double *Target3, int SlotBegin, int NumEdges,
                                       const long long *MissRowPtr, const int *MissSlots,
                                       const long long *ExtraRowPtr, const int *ExtraSlots,
                                       int Symmetry, double *Out6);

    // Dense FP64 influence-matrix cache (mode 4): y = M * x for surface loops 0..NSurf-1.
    // Uses ActiveSlot compression (0..NumActive-1) so WStrip stays L2-cache resident.
    bool HasDenseMatrix(uint64_t Key, int NSurf);
    bool BeginDenseMatrix(uint64_t Key, int NSurf, int NumSlots,
                          int NumActive, const int *ActiveToSlot,
                          const int *BtRowPtr, const int *BtActiveSlot, const double *BtVal, int BtNnz,
                          int &OutStripRows);
    // Nearly-FullMG rows: rows interacting with most of active slots [0 .. ActiveMGCount-1]
    // plus sparse omitted MG active slots (MissAct) and extra coarse active slots (ExtraAct).
    bool AddDenseNearFullMGRows(int NumRows, const int *RowIndices, const double *Target3, const double *Normal3,
                                const long long *MissRowPtr, const int *MissAct,
                                const long long *ExtraRowPtr, const int *ExtraAct,
                                int ActiveMGCount, int Symmetry);
    // General CSR rows: Col contains compressed active slot indices [0 .. NumActive-1].
    bool AddDenseGeneralStrip(int NumRows, const int *RowIndices, const long long *RowPtr, const int *ColActive,
                              const double *Target3, const double *Normal3, int Symmetry);
    // Coarse multipole entry: ColActive contains compressed active slot indices [0 .. NumActive-1].
    bool AddDenseCoarseEntry(const int *ColActive, int NumCol, const double *Target3, int Symmetry,
                             const int *DescLoops, const double *DescNormals, int NumDesc);
    bool FinishDenseMatrix(void);
    bool ApplyDenseMatrix(int NSurf, const double *X, double *Y);

}

#endif
