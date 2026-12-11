"""Patch OpenVSP 3.57.1 VSPAERO solver sources to integrate vspaero-gpu acceleration.

usage: apply_gpu_accelerator.py SOLVER_DIR
SOLVER_DIR is a copy of OpenVSP 3.57.1 src/vsp_aero/Solver (apply_core_fix.py is optional and,
when used, is applied first).
Applies:
  - Copies src/GpuMatvec.C/.H and registers GpuMatvec.C in CMakeLists.txt
  - FastMatrix.C: initializes the forward edge-list members and makes DeleteForwardEdgeList()
    reset the pointer, capacity and size together (the rebuild of the interaction lists in
    implicit-wake iterations otherwise freed the same array twice)
  - GPU final loop/edge velocities and the QuadTree survey stage their results and apply them
    only after every GPU batch succeeded, so a failed batch never double-counts with the CPU path
  - Mode 4: FP64 exact dense influence-matrix cache + double2 DGEMV with ActiveSlot compression,
    L2-aware strip sizing, and FullMG direct zero-CSR-transfer assembly
  - Modes 1/2/3: cached static edge geometry (strength-only per-iteration upload)
  - Shared-Memory tiled GPU final_loop_velocities, final_edge_velocities, and QuadTree survey
  - Zero-Gamma fast skip for initial residual velocity evaluation (bit-identical)
  - Fixed-wake ForwardInteractionEdgeList omission (saving ~50-70% RAM) with GPU & CPU fallbacks
  - Identical-geometry interaction list reuse across multi-solve runs (e.g. -stab)
  - Thread-safe OpenMP parallelization of CreateVortexLoopMatrixPreconditioners (bit-identical)
  - Phase wall-clock timing instrumentation
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
root = Path(sys.argv[1])
for name in ('GpuMatvec.C', 'GpuMatvec.H'):
    shutil.copyfile(HERE / 'src' / name, root / name)


def patch(name, edits):
    p = root / name
    raw = p.read_bytes().decode('latin-1')
    crlf = '\r\n' in raw
    s = raw.replace('\r\n', '\n')
    for old, new in edits:
        assert s.count(old) == 1, (name, old[:80], s.count(old))
        s = s.replace(old, new)
    p.write_bytes((s.replace('\n', '\r\n') if crlf else s).encode('latin-1'))
    print('patched', p)


patch('CMakeLists.txt', [('WakeEdgeData.C\n', 'WakeEdgeData.C\nGpuMatvec.C\n')])

# Upstream FAST_MATRIX leaves NumberOfForwardInteractionEdges_ / ForwardInteractionEdgeList_ (and
# MaxNumberOfForwardInteractionLoops_) uninitialized, and DeleteForwardEdgeList() frees the array
# but keeps the pointer and MaxNumberOfForwardInteractionEdges_. The patched list rebuild calls
# DeleteForwardEdgeList() before CreateForwardEdgeList(); SizeForwardEdgeList() then saw the old
# capacity and freed the same array again (crash in implicit-wake runs with WakeIters > 1, also
# with the GPU and the list optimizations switched off).
patch('FastMatrix.C', [
    ('    MaxNumberOfForwardInteractionEdges_[0] = 0;\n    MaxNumberOfForwardInteractionEdges_[1] = 0;\n',
     '    MaxNumberOfForwardInteractionEdges_[0] = 0;\n    MaxNumberOfForwardInteractionEdges_[1] = 0;\n\n'
     '    // vspaero-gpu: initialize the members that upstream leaves undefined.\n'
     '    NumberOfForwardInteractionEdges_[0] = 0;\n    NumberOfForwardInteractionEdges_[1] = 0;\n\n'
     '    ForwardInteractionEdgeList_[0] = NULL;\n    ForwardInteractionEdgeList_[1] = NULL;\n\n'
     '    MaxNumberOfForwardInteractionLoops_[0] = 0;\n    MaxNumberOfForwardInteractionLoops_[1] = 0;\n'),
    ('void FAST_MATRIX::DeleteForwardEdgeList(int LoopType)\n{\n\n'
     '    if ( NumberOfForwardInteractionEdges_[LoopType] != 0 ) delete [] ForwardInteractionEdgeList_[LoopType];\n\n'
     '    NumberOfForwardInteractionEdges_[LoopType] = 0;\n',
     'void FAST_MATRIX::DeleteForwardEdgeList(int LoopType)\n{\n\n'
     '    // vspaero-gpu: free the owned array once and reset pointer, capacity and size together, so a\n'
     '    // later SizeForwardEdgeList() (which frees when the capacity is > 0) cannot free it again.\n'
     '    if ( ForwardInteractionEdgeList_[LoopType] != NULL ) delete [] ForwardInteractionEdgeList_[LoopType];\n\n'
     '    ForwardInteractionEdgeList_[LoopType] = NULL;\n\n'
     '    MaxNumberOfForwardInteractionEdges_[LoopType] = 0;\n\n'
     '    NumberOfForwardInteractionEdges_[LoopType] = 0;\n'),
])

patch('VSP_Edge.H', [('    double &KTFact(void) { return KTFact_; };\n',
    '    double &KTFact(void) { return KTFact_; };\n\n'
    '    /** vspaero-gpu: pack static edge geometry (excluding Gamma/dGamma) **/\n'
    '    void VspGpuPackStatic(double *P, int Stride, int Slot, int &Flags) {\n'
    '       double v[11] = { X1_, Y1_, Z1_, u_, v_, w_, Length_, KTFact_, CoreWidth_, Mach_, Kappa_ };\n'
    '       for ( int k = 0 ; k < 11 ; k++ ) P[(size_t)k*Stride + Slot] = v[k];\n'
    '       Flags = ( IsWakeEdge_ ? 1 : 0 ) | ( IsConcaveTrailingEdge_ ? 2 : 0 ) | ( IsSymmetryPlaneEdge_ ? 4 : 0 ) | ( SurfaceID_ == 0 ? 8 : 0 );\n'
    '    };\n'
    '    static double VspGpuTol1(void) { return Tolerance_1_; };\n'
    '    static double VspGpuTol2(void) { return Tolerance_2_; };\n')])

patch('VSP_Solver.H', [
    ('    void DoForwardMatrixMultiply(double *vec_in, double *vec_out);    \n',
     '    void DoForwardMatrixMultiply(double *vec_in, double *vec_out);    \n'
     '    int VspGpuDenseMatvec(double *vec_in, double *vec_out);\n'),
    ('    void CalculateGammaPerturbationLoopVelocities(void);\n',
     '    void CalculateGammaPerturbationLoopVelocities(void);\n'
     '    int VspGpuLoopVelocities(void);\n'
     '    int VspGpuFinalLoopVelocities(void);\n'
     '    int VspGpuFinalEdgeVelocities(void);\n'
     '    int VspCpuEdgeVelocitiesOnTheFly(void);\n'
     '    int VspGpuQuadTreeSurvey(void);\n'
     '    int VspTryReuseInteractionLists(void);\n'),
])

GPU_METHODS = r'''
/*##############################################################################
#                                                                              #
#   vspaero-gpu acceleration & memory optimization helpers                     #
#                                                                              #
##############################################################################*/

namespace {

inline uint64_t VspFnv1a(const void *Data, size_t Bytes, uint64_t H)
{
    const unsigned char *p = (const unsigned char *)Data;
    for ( size_t i = 0; i < Bytes; i++ ) { H ^= (uint64_t)p[i]; H *= 1099511628211ULL; }
    return H;
}

template <class T> inline uint64_t VspHashVal(const T &v, uint64_t H)
{
    return VspFnv1a(&v, sizeof(T), H);
}

static int VspEdgeListOptMode(void)
{
    static const int m = [] {
        const char *e = getenv("VSPAERO_EDGE_LIST_OPT");
        if ( !e || !e[0] ) e = getenv("VSPAERO_DIAG_EDGE_LIST_MERGE");
        return e ? atoi(e) : 0;
    }();
    return m;
}

static int VspCoreModeEnv(void)
{
    const char *e = getenv("VSPAERO_CORE_MODE");
    if ( !e || !e[0] ) e = getenv("VSPAERO_DIAG_CORE_MODE");
    return e ? atoi(e) : 0;
}

struct VspSlotIndex {
    int Generation = -1;
    LOOP_INTERACTION_ENTRY *ListUsed = 0;
    int NumEntries = -1;
    int Levels = 0;
    int NumSlots = 0;
    std::vector<VSP_EDGE *> Base;
    std::vector<int> Count, Offset;
    std::vector<VSP_EDGE *> Slot;
    std::map<VSP_EDGE *, int> Extra;
    // Per forward-loop-list entry: 1 if its list has no duplicates and covers >= 75% of MGLevel edges
    // (1..Count[MGLevel]). EntryMissSlot stores sorted omitted MG slots; EntryExtraSlot stores sorted
    // unique non-MG slots (coarse / outside). Enables tiled FullMG + sparse diff on GPU!
    std::vector<unsigned char> EntryIsNearFullMG;
    std::vector<std::vector<int>> EntryMissSlot;
    std::vector<std::vector<int>> EntryExtraSlot;

    void BuildBase(VSP_GEOM &Geom)
    {
        Levels = Geom.NumberOfGridLevels();
        Base.resize(Levels + 1);
        Count.resize(Levels + 1);
        Offset.resize(Levels + 1);
        NumSlots = 0;
        for ( int Lv = 0; Lv <= Levels; Lv++ ) {
            Base[Lv] = Geom.Grid(Lv).EdgeList();
            Count[Lv] = Geom.Grid(Lv).NumberOfEdges();
            Offset[Lv] = NumSlots;
            NumSlots += Count[Lv] + 1;
        }
        Slot.assign(NumSlots, (VSP_EDGE *)0);
        for ( int Lv = 0; Lv <= Levels; Lv++ ) {
            for ( int e = 0; e <= Count[Lv]; e++ ) Slot[Offset[Lv] + e] = &(Geom.Grid(Lv).EdgeList(e));
        }
        Extra.clear();
    }

    inline int FindGridSlot(VSP_EDGE *E, int &Guess) const
    {
        if ( Guess >= 0 && Guess <= Levels && E >= Base[Guess] && E <= Base[Guess] + Count[Guess] ) {
            return Offset[Guess] + (int)(E - Base[Guess]);
        }
        for ( int Lv = 0; Lv <= Levels; Lv++ ) {
            if ( E >= Base[Lv] && E <= Base[Lv] + Count[Lv] ) {
                Guess = Lv;
                return Offset[Lv] + (int)(E - Base[Lv]);
            }
        }
        return -1;
    }

    int ResolveExtra(VSP_EDGE *E)
    {
        auto it = Extra.find(E);
        if ( it != Extra.end() ) return it->second;
        int id = NumSlots++;
        Extra[E] = id;
        Slot.push_back(E);
        return id;
    }
};

static VspSlotIndex gSlots;
static uint64_t gListGeomHash = 0;
static int gListValid = 0;

static void VspEnsureSlots(VSP_GEOM &Geom, FAST_MATRIX &FM, int MGLevel, int NumberOfThreads)
{
    int n = FM.NumberOfForwardInteractionLoops(0);
    LOOP_INTERACTION_ENTRY *List = FM.ForwardInteractionLoopList(0);
    if ( gSlots.Generation == VSPAERO_GPU::ListGeneration && gSlots.ListUsed == List && gSlots.NumEntries == n ) return;

    gSlots.BuildBase(Geom);
    gSlots.EntryIsNearFullMG.assign(n + 1, 0);
    gSlots.EntryMissSlot.assign(n + 1, std::vector<int>());
    gSlots.EntryExtraSlot.assign(n + 1, std::vector<int>());
    VSP_EDGE *mgBase = gSlots.Base[MGLevel];
    int mgCount = gSlots.Count[MGLevel];
    int mgOff = gSlots.Offset[MGLevel];
    int maxDiff = mgCount / 4;
    int maxThr = NumberOfThreads;
#ifdef VSPAERO_OPENMP
    if ( omp_get_max_threads() > maxThr ) maxThr = omp_get_max_threads();
#endif
    if ( maxThr < 1 ) maxThr = 1;
    std::vector<std::vector<VSP_EDGE *>> Outside(maxThr + 1);
    std::vector<std::vector<int>> Mark(maxThr + 1, std::vector<int>(mgCount + 1, 0));
    std::vector<std::vector<VSP_EDGE *>> RowOutside(n + 1);

#pragma omp parallel for schedule(dynamic)
    for ( int i = 1; i <= n; i++ ) {
#ifdef VSPAERO_OPENMP
        int cpu = omp_get_thread_num();
#else
        int cpu = 0;
#endif
        int *mk = Mark[cpu].data();
        int Guess = MGLevel;
        int ne = List[i].NumberOfVortexEdges();
        VSP_EDGE **arr = List[i].SurfaceVortexEdgeInteractionList();
        int mgHits = 0, hasDup = 0;
        std::vector<int> extras;
        for ( int j = 1; j <= ne; j++ ) {
            VSP_EDGE *E = arr[j];
            if ( E > mgBase && E <= mgBase + mgCount ) {
                int idx = (int)(E - mgBase);
                if ( mk[idx] == i ) { hasDup = 1; }
                else { mk[idx] = i; mgHits++; }
            } else {
                int s = gSlots.FindGridSlot(E, Guess);
                if ( s < 0 ) {
                    Outside[cpu].push_back(E);
                    RowOutside[i].push_back(E);
                } else {
                    extras.push_back(s);
                }
            }
        }
        int nMiss = mgCount - mgHits;
        int nExtraTotal = (int)extras.size() + (int)RowOutside[i].size();
        if ( !hasDup && mgCount > 0 && (nMiss + nExtraTotal) <= maxDiff ) {
            std::vector<int> miss;
            miss.reserve((size_t)nMiss);
            for ( int idx = 1; idx <= mgCount; idx++ ) {
                if ( mk[idx] != i ) miss.push_back(mgOff + idx);
            }
            gSlots.EntryIsNearFullMG[i] = 1;
            gSlots.EntryMissSlot[i].swap(miss);
            gSlots.EntryExtraSlot[i].swap(extras);
        }
    }

    long long NumOutside = 0;
    for ( auto &v : Outside ) {
        for ( VSP_EDGE *E : v ) { gSlots.ResolveExtra(E); NumOutside++; }
        v.clear();
    }
    for ( int i = 1; i <= n; i++ ) {
        if ( !gSlots.EntryIsNearFullMG[i] ) continue;
        auto &ex = gSlots.EntryExtraSlot[i];
        for ( VSP_EDGE *E : RowOutside[i] ) {
            auto it = gSlots.Extra.find(E);
            if ( it != gSlots.Extra.end() ) ex.push_back(it->second);
        }
        if ( ex.size() > 1 ) {
            std::sort(ex.begin(), ex.end());
            bool dup = false;
            for ( size_t k = 1; k < ex.size(); k++ ) {
                if ( ex[k] == ex[k - 1] ) { dup = true; break; }
            }
            if ( dup ) {
                gSlots.EntryIsNearFullMG[i] = 0;
                gSlots.EntryMissSlot[i].clear();
                ex.clear();
            }
        }
    }
    if ( NumOutside > 0 ) {
        printf("VSPAERO_GPU: %lld list items (%zu distinct pointers) are outside the grid edge arrays \n",
               NumOutside, gSlots.Extra.size());
    }
    gSlots.Generation = VSPAERO_GPU::ListGeneration;
    gSlots.ListUsed = List;
    gSlots.NumEntries = n;
}

static bool VspPackAndUploadStaticEdges(VSP_GEOM &Geom, FAST_MATRIX &FM, int MGLevel, int NumberOfThreads)
{
    VspEnsureSlots(Geom, FM, MGLevel, NumberOfThreads);
    int ns = gSlots.NumSlots;
    static std::vector<double> Static11;
    static std::vector<int> Flags;
    Static11.assign((size_t)VSPAERO_GPU::NumStaticEdgeArrays * (size_t)ns, 0.);
    Flags.assign((size_t)ns, 0);
#pragma omp parallel for
    for ( int s = 1; s < ns; s++ ) {
        if ( gSlots.Slot[s] ) gSlots.Slot[s]->VspGpuPackStatic(Static11.data(), ns, s, Flags[s]);
    }
    uint64_t h = 14695981039346656037ULL;
    h = VspHashVal(ns, h);
    h = VspFnv1a(Static11.data(), Static11.size() * sizeof(double), h);
    h = VspFnv1a(Flags.data(), Flags.size() * sizeof(int), h);
    double t1 = VSP_EDGE::VspGpuTol1(), t2 = VSP_EDGE::VspGpuTol2();
    h = VspHashVal(t1, h); h = VspHashVal(t2, h);
    return VSPAERO_GPU::UploadStaticEdges(h, ns, Static11.data(), Flags.data(), t1, t2);
}

static bool VspCanUseGpu(int DoGround, int TimeAccurate, double Mach)
{
    if ( VSPAERO_GPU::Mode() == 0 ) return false;
    if ( DoGround || TimeAccurate || Mach >= 1. ) return false;
    return VSPAERO_GPU::Ready();
}

static void VspCollectDescendantSurfaceLoops(VSP_GEOM &Geom, int Level, int Loop, int MGLevel, int NSurf, std::vector<int> &Out)
{
    if ( Level == MGLevel ) {
        if ( Loop >= 1 && Loop <= NSurf ) Out.push_back(Loop - 1);
        return;
    }
    int nf = Geom.Grid(Level).LoopList(Loop).NumberOfFineGridLoops();
    for ( int j = 1; j <= nf; j++ ) {
        int child = Geom.Grid(Level).LoopList(Loop).FineGridLoop(j);
        VspCollectDescendantSurfaceLoops(Geom, Level - 1, child, MGLevel, NSurf, Out);
    }
}

static void VspBuildEdgeTopologyForFinal(VSP_GEOM &Geom, FAST_MATRIX &FM,
                                         std::vector<int> &First, std::vector<int> &Second,
                                         std::vector<int> &EdgeOf, std::vector<int> &LevelOf,
                                         std::vector<int> &Map, int &MaxInteractionEdges)
{
    MaxInteractionEdges = 0;
    for ( int Lv = 1; Lv <= Geom.NumberOfGridLevels(); Lv++ ) MaxInteractionEdges += Geom.Grid(Lv).NumberOfEdges();
    First.assign(MaxInteractionEdges + 1, 0);
    Second.assign(MaxInteractionEdges + 1, 0);
    EdgeOf.assign(MaxInteractionEdges + 1, 0);
    LevelOf.assign(MaxInteractionEdges + 1, 0);
    int nLoops = FM.NumberOfForwardInteractionLoops(0);
    LOOP_INTERACTION_ENTRY *List = FM.ForwardInteractionLoopList(0);
    for ( int i = 1; i <= nLoops; i++ ) {
        int Loop = List[i].Loop();
        int Lv = List[i].Level();
        if ( Lv <= 0 || Loop <= 0 ) continue;
        int ne = Geom.Grid(Lv).LoopList(Loop).NumberOfEdges();
        for ( int k = 1; k <= ne; k++ ) {
            int Edge = Geom.Grid(Lv).LoopList(Loop).Edge(k);
            int g = Geom.Grid(Lv).EdgeList(Edge).VortexEdge();
            if ( First[g] == 0 ) { First[g] = i; EdgeOf[g] = Edge; LevelOf[g] = Lv; }
            else if ( Second[g] == 0 ) { Second[g] = i; }
            else { printf("How did we get here! An edge should only show up twice! \n"); fflush(NULL); exit(1); }
        }
    }
    Map.clear();
    Map.push_back(0);
    for ( int g = 1; g <= MaxInteractionEdges; g++ ) if ( First[g] ) Map.push_back(g);
}

} // anonymous namespace

int VSP_SOLVER::VspTryReuseInteractionLists(void)
{
    if ( !VspEdgeListOptMode() || TimeAccurate_ ) { gListValid = 0; return 0; }
    int Levels = VSPGeom().NumberOfGridLevels();
    uint64_t h = 14695981039346656037ULL;
    h = VspHashVal(MGLevel_, h);
    h = VspHashVal(Levels, h);
    int isSuper = ( Mach_ > 1. ) ? 1 : 0;
    h = VspHashVal(isSuper, h);
    if ( isSuper ) h = VspHashVal(Mach_, h);
    h = VspHashVal(FarAway_, h);
    for ( int Lv = 1; Lv <= Levels; Lv++ ) {
        int nl = VSPGeom().Grid(Lv).NumberOfLoops();
        int ne = VSPGeom().Grid(Lv).NumberOfEdges();
        h = VspHashVal(nl, h);
        h = VspHashVal(ne, h);
        for ( int l = 1; l <= nl; l++ ) {
            VSP_LOOP &L = VSPGeom().Grid(Lv).LoopList(l);
            double v[5] = { L.Xc(), L.Yc(), L.Zc(), L.Length(), L.CentroidOffSet() };
            h = VspFnv1a(v, sizeof(v), h);
            h = VspHashVal(L.BoundBox(), h);
            int cid = L.ComponentID();
            h = VspHashVal(cid, h);
            int nf = L.NumberOfFineGridLoops();
            h = VspHashVal(nf, h);
            for ( int j = 1; j <= nf; j++ ) { int fl = L.FineGridLoop(j); h = VspHashVal(fl, h); }
        }
        for ( int e = 1; e <= ne; e++ ) {
            VSP_EDGE &E = VSPGeom().Grid(Lv).EdgeList(e);
            double v[4] = { E.Xc(), E.Yc(), E.Zc(), E.Length() };
            h = VspFnv1a(v, sizeof(v), h);
            int ve = E.VortexEdge();
            h = VspHashVal(ve, h);
        }
    }
    if ( gListValid && h == gListGeomHash && FastMatrix_.NumberOfForwardInteractionLoops(0) > 0 ) {
        int needEdgeList = ( ImplicitWake_ || DoAdjointSolve_ || OptimizationSolve_ ) ? 1 : 0;
        if ( needEdgeList && FastMatrix_.NumberOfForwardInteractionEdges(0) == 0 ) {
            double Tts = VSPAERO_GPU::Now();
            FastMatrix_.CreateForwardEdgeList(NumberOfThreads_, MGLevel_, 0, VSPGeom_);
            VSPAERO_GPU::AddTime("lists_create_edge_lists", VSPAERO_GPU::Now() - Tts);
        }
        if ( CurrentWakeIteration_ == 0 ) {
            printf("VSPAERO_LISTS: reused identical interaction lists (speed up ratio: %Lf)\n", FastMatrix_.ForwardSpeedRatio());
            fflush(NULL);
        }
        VSPAERO_GPU::AddTime("lists_reused", 0.);
        return 1;
    }
    gListGeomHash = h;
    gListValid = 0;
    return 0;
}

int VSP_SOLVER::VspGpuDenseMatvec(double *vec_in, double *vec_out)
{
    static int Disabled = 0;
    static int DenseUnavailableGen = -1;
    static int DenseChecks = 0;

    if ( Disabled || VSPAERO_GPU::Mode() != 4 ) return 0;
    if ( ImplicitWake_ && CurrentWakeIteration_ >= ImplicitWakeStartIteration_ ) return 0;
    if ( Mach_ > 1. ) return 0;
    if ( !VspCanUseGpu(DoGroundEffectsAnalysis(), TimeAccurate_, Mach_) ) {
        if ( VSPAERO_GPU::Mode() == 4 && !Disabled ) {
            printf("VSPAERO_GPU: only steady subsonic cases without ground effect... using the CPU \n");
            Disabled = 1;
        }
        return 0;
    }
    if ( DenseUnavailableGen == VSPAERO_GPU::ListGeneration ) return 0;

    double t0 = VSPAERO_GPU::Now();
    int NSurf = VSPGeom().Grid(MGLevel_).NumberOfSurfaceLoops();
    if ( NSurf <= 0 ) return 0;

    // Update the vortex core widths exactly as upstream DoForwardMatrixMultiply() does on every
    // product, so the edge core widths hashed into the key below are always current.
    UpdateVortexCoreWidths(MGLevel_, ALL_WAKE_GAMMAS);
    for ( int Lv = MGLevel_; Lv < NumberOfMGLevels_; Lv++ ) {
        RestrictVortexCoreWidthFromGrid(Lv);
        UpdateVortexCoreWidths(Lv + 1, ALL_WAKE_GAMMAS);
    }

    VspEnsureSlots(VSPGeom(), FastMatrix_, MGLevel_, NumberOfThreads_);
    int ns = gSlots.NumSlots;

    uint64_t key = 14695981039346656037ULL;
    key = VspHashVal(NSurf, key);
    key = VspHashVal(ns, key);
    key = VspHashVal(DoSymmetryPlaneSolve_, key);
    key = VspHashVal(Mach_, key);
    key = VspHashVal(MGLevel_, key);
    key = VspHashVal(NumberOfMGLevels_, key);
    key = VspHashVal(gListGeomHash, key);
    key = VspHashVal(VSPAERO_GPU::ListGeneration, key);
    for ( int k = 1; k <= VSPGeom().NumberOfControlSurfaces(); k++ ) {
        double da = VSPGeom().ControlSurface(k).DeflectionAngle();
        key = VspHashVal(da, key);
    }
    for ( int k = 1; k <= VSPGeom().NumberOfVortexSheets(); k++ ) {
        double cw = VSPGeom().VortexSheet(k).CoreWidth();
        key = VspHashVal(cw, key);
    }
    int nNodes = VSPGeom().Grid(MGLevel_).NumberOfNodes();
    key = VspHashVal(nNodes, key);
    for ( int i = 1; i <= nNodes; i++ ) {
        VSP_NODE &N = VSPGeom().Grid(MGLevel_).NodeList(i);
        double v[3] = { N.x(), N.y(), N.z() };
        key = VspFnv1a(v, sizeof(v), key);
    }
    for ( int i = 1; i <= NSurf; i++ ) {
        VSP_LOOP &L = VSPGeom().Grid(MGLevel_).LoopList(i);
        key = VspFnv1a(L.xyz_c(), 3 * sizeof(double), key);
        key = VspFnv1a(L.Normal(), 3 * sizeof(double), key);
        int sid = L.SurfaceID();
        key = VspHashVal(sid, key);
    }
    for ( int Lv = MGLevel_; Lv <= NumberOfMGLevels_; Lv++ ) {
        int nl = VSPGeom().Grid(Lv).NumberOfLoops();
        for ( int l = 1; l <= nl; l++ ) {
            double sf = VSPGeom().Grid(Lv).LoopList(l).StallFactor();
            double sr = VSPGeom().Grid(Lv).LoopList(l).VortexStretchingRatio();
            key = VspHashVal(sf, key);
            key = VspHashVal(sr, key);
        }
    }
    // Per-edge core width and Karman-Tsien factor enter Biot-Savart directly (Beta2 uses KTFact).
    for ( int Lv = MGLevel_; Lv <= NumberOfMGLevels_; Lv++ ) {
        int ne = VSPGeom().Grid(Lv).NumberOfEdges();
        for ( int e = 1; e <= ne; e++ ) {
            double cv[2] = { VSPGeom().Grid(Lv).EdgeList(e).CoreWidth(), VSPGeom().Grid(Lv).EdgeList(e).KTFact() };
            key = VspFnv1a(cv, sizeof(cv), key);
        }
    }

    bool DenseCached = VSPAERO_GPU::HasDenseMatrix(key, NSurf);
    if ( DenseCached ) VSPAERO_GPU::AddTime("gpu_dense_cache_hit", 0.);
    if ( !DenseCached ) {
        if ( !VspPackAndUploadStaticEdges(VSPGeom(), FastMatrix_, MGLevel_, NumberOfThreads_) ) {
            Disabled = 1; return 0;
        }

        // 1. Build exact linear map B: edge slot s -> sum_k (c_k * x[l_k]) and transpose B^T.
        int MaxLv = NumberOfMGLevels_;
        std::vector<std::vector<std::vector<std::pair<int, double>>>> LoopExpr(MaxLv + 1);
        LoopExpr[MGLevel_].resize(VSPGeom().Grid(MGLevel_).NumberOfLoops() + 1);
        for ( int l = 1; l <= NSurf; l++ ) {
            LoopExpr[MGLevel_][l].push_back(std::make_pair(l - 1, 1.0));
        }
        for ( int k = 1; k <= VSPGeom().NumberOfVortexSheets(); k++ ) {
            int nw = VSPGeom().VortexSheet(k).NumberOfWakeLoops();
            for ( int i = 1; i <= nw; i++ ) {
                int Edge = ABS(VSPGeom().VortexSheet(k).WakeLoopList(i).GlobalTrailingEdge());
                int Sign = SGN(VSPGeom().VortexSheet(k).WakeLoopList(i).GlobalTrailingEdge());
                int Loop = VSPGeom().VortexSheet(k).WakeLoopList(i).GlobalLoop();
                int LoopL = VSPGeom().Grid(MGLevel_).EdgeList(Edge).LoopL();
                int LoopR = VSPGeom().Grid(MGLevel_).EdgeList(Edge).LoopR();
                auto &dst = LoopExpr[MGLevel_][Loop];
                dst.clear();
                if ( LoopL >= 1 && LoopL <= NSurf ) dst.push_back(std::make_pair(LoopL - 1, (double)Sign));
                if ( LoopR >= 1 && LoopR <= NSurf ) {
                    if ( LoopR == LoopL ) dst.clear();
                    else dst.push_back(std::make_pair(LoopR - 1, -(double)Sign));
                }
            }
        }
        for ( int Lv = MGLevel_; Lv < MaxLv; Lv++ ) {
            int g_f = Lv, g_c = Lv + 1;
            int nlc = VSPGeom().Grid(g_c).NumberOfLoops();
            LoopExpr[g_c].resize(nlc + 1);
            int nlf = VSPGeom().Grid(g_f).NumberOfLoops();
            for ( int i_f = 1; i_f <= nlf; i_f++ ) {
                int i_c = VSPGeom().Grid(g_f).LoopList(i_f).CoarseGridLoop();
                if ( i_c < 1 || i_c > nlc ) continue;
                auto &dst = LoopExpr[g_c][i_c];
                for ( const auto &term : LoopExpr[g_f][i_f] ) dst.push_back(term);
            }
            for ( int i_c = 1; i_c <= nlc; i_c++ ) {
                auto &dst = LoopExpr[g_c][i_c];
                int nfine = VSPGeom().Grid(g_c).LoopList(i_c).NumberOfFineGridLoops();
                if ( dst.empty() || nfine <= 0 ) { dst.clear(); continue; }
                double inv = 1.0 / (double)nfine;
                std::sort(dst.begin(), dst.end(), [](const std::pair<int,double> &a, const std::pair<int,double> &b){ return a.first < b.first; });
                size_t w = 0;
                for ( size_t r = 0; r < dst.size(); ) {
                    int col = dst[r].first;
                    double sum = 0.;
                    while ( r < dst.size() && dst[r].first == col ) { sum += dst[r].second; r++; }
                    sum *= inv;
                    if ( sum != 0. ) dst[w++] = std::make_pair(col, sum);
                }
                dst.resize(w);
            }
        }

        // Build B^T and compact ActiveSlot mapping (0..ActiveMGCount-1 for MGLevel, ActiveMGCount..NumActive-1 for coarser).
        std::vector<std::vector<std::pair<int, double>>> BtCols(NSurf);
        std::vector<int> SlotToActive(ns, -1);
        std::vector<int> ActiveToSlot;
        int ActiveMGCount = 0;
        std::vector<std::pair<int, double>> tmp;
        for ( int Lv = MGLevel_; Lv <= MaxLv; Lv++ ) {
            int ne = VSPGeom().Grid(Lv).NumberOfEdges();
            int nse = VSPGeom().Grid(Lv).NumberOfSurfaceEdges();
            int off = gSlots.Offset[Lv];
            for ( int e = 1; e <= ne; e++ ) {
                int LoopL = VSPGeom().Grid(Lv).EdgeList(e).LoopL();
                int LoopR = VSPGeom().Grid(Lv).EdgeList(e).LoopR();
                double wL = 1.0, wR = -1.0;
                if ( e > nse ) {
                    wL =  VSPGeom().Grid(Lv).LoopList(LoopL).StallFactor() * VSPGeom().Grid(Lv).LoopList(LoopL).VortexStretchingRatio();
                    wR = -VSPGeom().Grid(Lv).LoopList(LoopR).StallFactor() * VSPGeom().Grid(Lv).LoopList(LoopR).VortexStretchingRatio();
                }
                tmp.clear();
                if ( LoopL > 0 && wL != 0. ) {
                    for ( const auto &t : LoopExpr[Lv][LoopL] ) tmp.push_back(std::make_pair(t.first, wL * t.second));
                }
                if ( LoopR > 0 && wR != 0. ) {
                    for ( const auto &t : LoopExpr[Lv][LoopR] ) tmp.push_back(std::make_pair(t.first, wR * t.second));
                }
                if ( tmp.empty() ) continue;
                std::sort(tmp.begin(), tmp.end(), [](const std::pair<int,double> &a, const std::pair<int,double> &b){ return a.first < b.first; });
                int slot = off + e;
                int act = -1;
                for ( size_t r = 0; r < tmp.size(); ) {
                    int col = tmp[r].first;
                    double sum = 0.;
                    while ( r < tmp.size() && tmp[r].first == col ) { sum += tmp[r].second; r++; }
                    if ( sum != 0. ) {
                        if ( act < 0 ) {
                            act = (int)ActiveToSlot.size();
                            SlotToActive[slot] = act;
                            ActiveToSlot.push_back(slot);
                        }
                        BtCols[col].push_back(std::make_pair(act, sum));
                    }
                }
            }
            if ( Lv == MGLevel_ ) ActiveMGCount = (int)ActiveToSlot.size();
        }
        int NumActive = (int)ActiveToSlot.size();
        std::vector<int> BtRowPtr(NSurf + 1, 0);
        for ( int l = 0; l < NSurf; l++ ) BtRowPtr[l + 1] = BtRowPtr[l] + (int)BtCols[l].size();
        int BtNnz = BtRowPtr[NSurf];
        std::vector<int> BtAct(BtNnz);
        std::vector<double> BtVal(BtNnz);
        for ( int l = 0; l < NSurf; l++ ) {
            int p = BtRowPtr[l];
            for ( const auto &it : BtCols[l] ) { BtAct[p] = it.first; BtVal[p] = it.second; p++; }
        }

        // 2. Allocate dense matrix M on GPU with L2-aware strip sizing.
        int stripRows = 8;
        if ( !VSPAERO_GPU::BeginDenseMatrix(key, NSurf, ns, NumActive, ActiveToSlot.data(),
                                            BtRowPtr.data(), BtAct.data(), BtVal.data(), BtNnz, stripRows) ) {
            DenseUnavailableGen = VSPAERO_GPU::ListGeneration;
            return 0;
        }

        // 3. Classify rows into FullMG (zero CSR transfer!), General fine rows, and Coarse multipole entries.
        int nEntries = FastMatrix_.NumberOfForwardInteractionLoops(0);
        LOOP_INTERACTION_ENTRY *List = FastMatrix_.ForwardInteractionLoopList(0);
        std::vector<int> FineEntryForRow(NSurf, 0);
        std::vector<int> CoarseEntries;
        for ( int i = 1; i <= nEntries; i++ ) {
            int Lv = List[i].Level(), Lp = List[i].Loop();
            if ( Lv <= 0 || Lp <= 0 || List[i].NumberOfVortexEdges() <= 0 ) continue;
            if ( VSPGeom().Grid(Lv).LoopList(Lp).SurfaceID() <= 0 ) continue;
            if ( Lv == MGLevel_ && Lp <= NSurf && FineEntryForRow[Lp - 1] == 0 ) {
                FineEntryForRow[Lp - 1] = i;
            } else {
                CoarseEntries.push_back(i);
            }
        }

        std::vector<int> NearFullRowIdx, NearFullEntryIdx, GenRowIdx, GenEntryIdx;
        std::vector<double> NearFullTgt, NearFullNrm;
        NearFullRowIdx.reserve(NSurf);
        NearFullEntryIdx.reserve(NSurf);
        NearFullTgt.reserve(3 * (size_t)NSurf);
        NearFullNrm.reserve(3 * (size_t)NSurf);
        for ( int row = 0; row < NSurf; row++ ) {
            int idx = FineEntryForRow[row];
            if ( idx <= 0 ) continue;
            if ( gSlots.EntryIsNearFullMG[idx] ) {
                NearFullRowIdx.push_back(row);
                NearFullEntryIdx.push_back(idx);
                VSP_LOOP &L = VSPGeom().Grid(MGLevel_).LoopList(row + 1);
                NearFullTgt.push_back(L.xyz_c()[0]); NearFullTgt.push_back(L.xyz_c()[1]); NearFullTgt.push_back(L.xyz_c()[2]);
                NearFullNrm.push_back(L.Normal()[0]); NearFullNrm.push_back(L.Normal()[1]); NearFullNrm.push_back(L.Normal()[2]);
            } else {
                GenRowIdx.push_back(row);
                GenEntryIdx.push_back(idx);
            }
        }

        // 3a. Fast Nearly-FullMG rows (single HtoD, coalesced FullMG + sparse miss/extra patch!)
        long long totalDenseMiss = 0, totalDenseExtra = 0;
        if ( !NearFullRowIdx.empty() ) {
            int nf = (int)NearFullRowIdx.size();
            std::vector<long long> mRowPtr(nf + 1, 0), eRowPtr(nf + 1, 0);
            std::vector<int> mAct, eAct;
            for ( int r = 0; r < nf; r++ ) {
                int idx = NearFullEntryIdx[r];
                for ( int s : gSlots.EntryMissSlot[idx] ) {
                    int a = SlotToActive[s];
                    if ( a >= 0 && a < ActiveMGCount ) mAct.push_back(a);
                }
                for ( int s : gSlots.EntryExtraSlot[idx] ) {
                    int a = SlotToActive[s];
                    if ( a >= 0 ) eAct.push_back(a);
                }
                mRowPtr[r + 1] = (long long)mAct.size();
                eRowPtr[r + 1] = (long long)eAct.size();
            }
            totalDenseMiss = mRowPtr[nf];
            totalDenseExtra = eRowPtr[nf];
            if ( !VSPAERO_GPU::AddDenseNearFullMGRows(nf, NearFullRowIdx.data(),
                                                      NearFullTgt.data(), NearFullNrm.data(),
                                                      mRowPtr.data(), mAct.data(),
                                                      eRowPtr.data(), eAct.data(),
                                                      ActiveMGCount, DoSymmetryPlaneSolve_) ) {
                DenseUnavailableGen = VSPAERO_GPU::ListGeneration;
                return 0;
            }
        }

        // 3b. General fine rows (only rows with pruned/coarse edges; compressed ActiveSlot indices)
        if ( !GenRowIdx.empty() ) {
            std::vector<long long> gRowPtr(stripRows + 1);
            std::vector<int> gCol;
            std::vector<double> gTgt(3 * stripRows), gNrm(3 * stripRows);
            std::vector<std::vector<int>> tmpCols(stripRows);
            int nGen = (int)GenRowIdx.size();
            for ( int g0 = 0; g0 < nGen; g0 += stripRows ) {
                int nr = ( g0 + stripRows <= nGen ) ? stripRows : ( nGen - g0 );
#pragma omp parallel for schedule(dynamic)
                for ( int r = 0; r < nr; r++ ) {
                    int idx = GenEntryIdx[g0 + r];
                    auto &tc = tmpCols[r];
                    tc.clear();
                    int Guess = MGLevel_;
                    int ne = List[idx].NumberOfVortexEdges();
                    VSP_EDGE **arr = List[idx].SurfaceVortexEdgeInteractionList();
                    tc.reserve(ne);
                    for ( int j = 1; j <= ne; j++ ) {
                        int s = gSlots.FindGridSlot(arr[j], Guess);
                        if ( s >= 0 ) {
                            int a = SlotToActive[s];
                            if ( a >= 0 ) tc.push_back(a);
                        }
                    }
                }
                gRowPtr[0] = 0;
                for ( int r = 0; r < nr; r++ ) {
                    int row = GenRowIdx[g0 + r];
                    VSP_LOOP &L = VSPGeom().Grid(MGLevel_).LoopList(row + 1);
                    gTgt[3*r  ] = L.xyz_c()[0]; gTgt[3*r+1] = L.xyz_c()[1]; gTgt[3*r+2] = L.xyz_c()[2];
                    gNrm[3*r  ] = L.Normal()[0]; gNrm[3*r+1] = L.Normal()[1]; gNrm[3*r+2] = L.Normal()[2];
                    gRowPtr[r + 1] = gRowPtr[r] + (long long)tmpCols[r].size();
                }
                gCol.resize((size_t)gRowPtr[nr]);
                for ( int r = 0; r < nr; r++ ) {
                    if ( !tmpCols[r].empty() ) memcpy(gCol.data() + gRowPtr[r], tmpCols[r].data(), tmpCols[r].size() * sizeof(int));
                }
                if ( !VSPAERO_GPU::AddDenseGeneralStrip(nr, GenRowIdx.data() + g0, gRowPtr.data(), gCol.data(),
                                                        gTgt.data(), gNrm.data(), DoSymmetryPlaneSolve_) ) {
                    DenseUnavailableGen = VSPAERO_GPU::ListGeneration;
                    return 0;
                }
            }
        }

        // 4. Fold coarse multipole entries into M via descendant surface loops.
        std::vector<int> descLoops, cCol;
        std::vector<double> descNrm;
        for ( int idx : CoarseEntries ) {
            int Lv = List[idx].Level(), Lp = List[idx].Loop();
            descLoops.clear();
            VspCollectDescendantSurfaceLoops(VSPGeom(), Lv, Lp, MGLevel_, NSurf, descLoops);
            if ( descLoops.empty() ) continue;
            int ne = List[idx].NumberOfVortexEdges();
            cCol.clear();
            cCol.reserve(ne);
            int Guess = MGLevel_;
            VSP_EDGE **arr = List[idx].SurfaceVortexEdgeInteractionList();
            for ( int j = 1; j <= ne; j++ ) {
                int s = gSlots.FindGridSlot(arr[j], Guess);
                if ( s >= 0 ) {
                    int a = SlotToActive[s];
                    if ( a >= 0 ) cCol.push_back(a);
                }
            }
            if ( cCol.empty() ) continue;
            descNrm.resize(3 * descLoops.size());
            for ( size_t d = 0; d < descLoops.size(); d++ ) {
                double *nm = VSPGeom().Grid(MGLevel_).LoopList(descLoops[d] + 1).Normal();
                descNrm[3*d  ] = nm[0]; descNrm[3*d+1] = nm[1]; descNrm[3*d+2] = nm[2];
            }
            double *tgt = VSPGeom().Grid(Lv).LoopList(Lp).xyz_c();
            if ( !VSPAERO_GPU::AddDenseCoarseEntry(cCol.data(), (int)cCol.size(), tgt, DoSymmetryPlaneSolve_,
                                                   descLoops.data(), descNrm.data(), (int)descLoops.size()) ) {
                DenseUnavailableGen = VSPAERO_GPU::ListGeneration;
                return 0;
            }
        }

        if ( !VSPAERO_GPU::FinishDenseMatrix() ) {
            DenseUnavailableGen = VSPAERO_GPU::ListGeneration;
            return 0;
        }
        double avgM = NearFullRowIdx.empty() ? 0. : (double)totalDenseMiss / (double)NearFullRowIdx.size();
        double avgE = NearFullRowIdx.empty() ? 0. : (double)totalDenseExtra / (double)NearFullRowIdx.size();
        printf("VSPAERO_GPU dense: %zu NearFullMG rows (avg %.1f miss, %.1f extra), %zu general rows, %zu coarse entries\n",
               NearFullRowIdx.size(), avgM, avgE, GenRowIdx.size(), CoarseEntries.size());
        fflush(NULL);
        VSPAERO_GPU::AddTime("gpu_dense_build", VSPAERO_GPU::Now() - t0);
    }

    // 5. Bandwidth-bound FP64 DGEMV on GPU
    double t1 = VSPAERO_GPU::Now();
    if ( !VSPAERO_GPU::ApplyDenseMatrix(NSurf, vec_in + 1, vec_out + 1) ) {
        Disabled = 1;
        return 0;
    }
    VSPAERO_GPU::AddTime("gpu_dense_dgemv", VSPAERO_GPU::Now() - t1);

    if ( VSPAERO_GPU::Check() && DenseChecks < 3 ) {
        dGamma(0) = 0.;
        for ( int i = 1; i <= NSurf; i++ ) dGamma(i) = vec_in[i];
        UpdatePerturbationVortexEdgeStrengths(MGLevel_);
        for ( int Lv = MGLevel_; Lv < NumberOfMGLevels_; Lv++ ) {
            RestrictPerturbationSolutionFromGrid(Lv);
            UpdatePerturbationVortexEdgeStrengths(Lv + 1);
        }
        ZeroLoopPerturbationVelocities();
        CalculateGammaPerturbationLoopVelocities();
        ProlongateLoopPerturbationVelocity();
        double MaxRef = 0., MaxDiff = 0.;
        for ( int i = 1; i <= NSurf; i++ ) {
            double ref = vector_dot(VSPGeom().Grid(MGLevel_).LoopList(i).Normal(), VSPGeom().Grid(MGLevel_).LoopList(i).dVelocity_dGamma());
            MaxRef = MAX(MaxRef, ABS(ref));
            MaxDiff = MAX(MaxDiff, ABS(vec_out[i] - ref));
        }
        printf("VSPAERO_GPU dense check product %d: max|gpu-cpu| %.3e, max|cpu| %.3e, relative %.3e \n",
               DenseChecks + 1, MaxDiff, MaxRef, MaxRef > 0. ? MaxDiff/MaxRef : 0.);
        fflush(NULL);
        DenseChecks++;
    }

    vec_out[0] = vec_in[0];
    if ( VSPGeom().NumberOfWakeResidualEquations() > 0 ) {
        for ( int i = NSurf + 1; i <= NumberOfEquations_; i++ ) vec_out[i] = vec_in[i];
    }
    if ( VSPGeom().ModelType() == PANEL_MODEL ) {
        for ( int i = 1; i <= VSPGeom().Grid(MGLevel_).NumberOfLoops(); i++ ) {
            if ( LoopIsOnBaseRegion_[i] ) vec_out[i] = vec_in[i];
        }
    }
    if ( NumberOfKelvinConstraints_ > 0 ) {
        for ( int k = 0; k <= NumberOfKelvinConstraints_; k++ ) KelvinGroupSum_[k] = 0.;
        for ( int i = 1; i <= NSurf; i++ ) {
            if ( LoopInKelvinConstraintGroup_[i] > 0 ) KelvinGroupSum_[LoopInKelvinConstraintGroup_[i]] += KelvinLambda_ * Vref_ * vec_in[i];
        }
        for ( int i = 1; i <= NSurf; i++ ) {
            if ( LoopInKelvinConstraintGroup_[i] > 0 ) vec_out[i] += KelvinGroupSum_[LoopInKelvinConstraintGroup_[i]];
        }
    }
    return 1;
}

int VSP_SOLVER::VspGpuLoopVelocities(void)
{
    static int Disabled = 0;
    static int Generation = -1, NumEntries = -1, Products = 0;
    static LOOP_INTERACTION_ENTRY *ListUsed = 0;
    static std::vector<double> Target, Strengths, Out, Ref;
    static std::vector<int> Active;

    if ( Disabled || VSPAERO_GPU::Mode() == 0 ) return 0;
    if ( !VspCanUseGpu(DoGroundEffectsAnalysis(), TimeAccurate_, Mach_) ) {
        printf("VSPAERO_GPU: only steady subsonic cases without ground effect... using the CPU \n");
        Disabled = 1;
        return 0;
    }

    int LoopType = 0;
    int n = FastMatrix_.NumberOfForwardInteractionLoops(LoopType);
    LOOP_INTERACTION_ENTRY *List = FastMatrix_.ForwardInteractionLoopList(LoopType);

    if ( Generation != VSPAERO_GPU::ListGeneration || ListUsed != List || NumEntries != n ) {
        double t0 = VSPAERO_GPU::Now();
        VspEnsureSlots(VSPGeom(), FastMatrix_, MGLevel_, NumberOfThreads_);
        std::vector<long long> RowPtr(n + 1);
        RowPtr[0] = 0;
        for ( int i = 1; i <= n; i++ ) RowPtr[i] = RowPtr[i-1] + List[i].NumberOfVortexEdges();
        std::vector<int> Col((size_t)RowPtr[n]);
#pragma omp parallel for schedule(dynamic)
        for ( int i = 1; i <= n; i++ ) {
            long long k = RowPtr[i-1];
            int Guess = MGLevel_;
            int ne = List[i].NumberOfVortexEdges();
            VSP_EDGE **arr = List[i].SurfaceVortexEdgeInteractionList();
            for ( int j = 1; j <= ne; j++ ) {
                int s = gSlots.FindGridSlot(arr[j], Guess);
                if ( s < 0 ) { auto it = gSlots.Extra.find(arr[j]); s = (it != gSlots.Extra.end()) ? it->second : 0; }
                Col[k++] = s;
            }
        }
        if ( !VSPAERO_GPU::UploadLists(n, RowPtr.data(), Col.data(), gSlots.NumSlots) ) { Disabled = 1; return 0; }
        Generation = VSPAERO_GPU::ListGeneration;
        ListUsed = List;
        NumEntries = n;
        VSPAERO_GPU::AddTime("gpu_upload_lists", VSPAERO_GPU::Now() - t0);
    }

    double t1 = VSPAERO_GPU::Now();
    if ( !VspPackAndUploadStaticEdges(VSPGeom(), FastMatrix_, MGLevel_, NumberOfThreads_) ) { Disabled = 1; return 0; }
    int ns = gSlots.NumSlots;
    Strengths.assign((size_t)ns, 0.);
#pragma omp parallel for
    for ( int s = 1; s < ns; s++ ) {
        if ( gSlots.Slot[s] ) Strengths[s] = gSlots.Slot[s]->dGamma();
    }

    Target.resize(3 * (size_t)n);
    Active.resize((size_t)n);
    Out.resize(3 * (size_t)n);
    for ( int i = 0; i < n; i++ ) {
        int Lv = List[i+1].Level(), Lp = List[i+1].Loop();
        if ( Lv > 0 && Lp > 0 ) {
            double *c = VSPGeom().Grid(Lv).LoopList(Lp).xyz_c();
            Target[3*i] = c[0]; Target[3*i+1] = c[1]; Target[3*i+2] = c[2];
            Active[i] = VSPGeom().Grid(Lv).LoopList(Lp).SurfaceID() > 0;
        } else {
            Target[3*i] = Target[3*i+1] = Target[3*i+2] = 0.;
            Active[i] = 0;
        }
    }
    uint64_t th = 14695981039346656037ULL;
    th = VspHashVal(n, th);
    th = VspFnv1a(Target.data(), Target.size() * sizeof(double), th);
    th = VspFnv1a(Active.data(), Active.size() * sizeof(int), th);
    if ( !VSPAERO_GPU::UploadTargets(th, n, Target.data(), Active.data()) ) { Disabled = 1; return 0; }

    double t2 = VSPAERO_GPU::Now();
    int forceMode = ( VSPAERO_GPU::Mode() == 4 ) ? 2 : 0;
    if ( !VSPAERO_GPU::ApplyMatrixFree(n, ns, Strengths.data(), VSP_EDGE::VspGpuTol1(), VSP_EDGE::VspGpuTol2(),
                                       DoSymmetryPlaneSolve_, Out.data(), forceMode) ) {
        printf("VSPAERO_GPU: product failed... using the CPU from now on \n");
        Disabled = 1;
        return 0;
    }
    double t3 = VSPAERO_GPU::Now();
    VSPAERO_GPU::AddTime("gpu_pack", t2 - t1);
    VSPAERO_GPU::AddTime("gpu_kernel_and_copy", t3 - t2);

    if ( VSPAERO_GPU::Check() && Products < 3 ) {
        Ref.assign(3 * (size_t)n, 0.);
#pragma omp parallel for schedule(dynamic)
        for ( int i = 1; i <= n; i++ ) {
            int Lv = List[i].Level(), Lp = List[i].Loop();
            double dU = 0., dV = 0., dW = 0., q[3], xyz[3];
            if ( Lv > 0 && Lp > 0 && VSPGeom().Grid(Lv).LoopList(Lp).SurfaceID() > 0 ) {
                for ( int j = 1; j <= List[i].NumberOfVortexEdges(); j++ ) {
                    VSP_EDGE *VE = List[i].SurfaceVortexEdgeInteractionList(j);
                    VE->dInducedVelocity_dGamma(VSPGeom().Grid(Lv).LoopList(Lp).xyz_c(), q);
                    dU += q[0]; dV += q[1]; dW += q[2];
                    if ( DoSymmetryPlaneSolve_ ) {
                        xyz[0] = VSPGeom().Grid(Lv).LoopList(Lp).xyz_c()[0];
                        xyz[1] = -VSPGeom().Grid(Lv).LoopList(Lp).xyz_c()[1];
                        xyz[2] = VSPGeom().Grid(Lv).LoopList(Lp).xyz_c()[2];
                        VE->dInducedVelocity_dGamma(xyz, q);
                        q[1] *= -1.;
                        dU += q[0]; dV += q[1]; dW += q[2];
                    }
                }
            }
            Ref[3*(i-1)] = dU; Ref[3*(i-1)+1] = dV; Ref[3*(i-1)+2] = dW;
        }
        double MaxRef = 0., MaxDiff = 0.;
        long long Same = 0;
        for ( size_t k = 0; k < Ref.size(); k++ ) {
            MaxRef = MAX(MaxRef, ABS(Ref[k]));
            MaxDiff = MAX(MaxDiff, ABS(Out[k] - Ref[k]));
            if ( Out[k] == Ref[k] ) Same++;
        }
        printf("VSPAERO_GPU check product %d: max|gpu-cpu| %.3e, max|cpu| %.3e, relative %.3e, bit-identical %lld of %zu \n",
               Products + 1, MaxDiff, MaxRef, MaxRef > 0. ? MaxDiff/MaxRef : 0., Same, Ref.size());
        fflush(NULL);
    }
    Products++;

    for ( int i = 0; i < n; i++ ) {
        int Lv = List[i+1].Level(), Lp = List[i+1].Loop();
        if ( Lv > 0 && Lp > 0 ) {
            VSPGeom().Grid(Lv).LoopList(Lp).dU_dGamma() += Out[3*i  ];
            VSPGeom().Grid(Lv).LoopList(Lp).dV_dGamma() += Out[3*i+1];
            VSPGeom().Grid(Lv).LoopList(Lp).dW_dGamma() += Out[3*i+2];
        }
    }
    return 1;
}

int VSP_SOLVER::VspGpuFinalLoopVelocities(void)
{
    int Levels = VSPGeom().NumberOfGridLevels();
    int anyNonZero = 0;
    for ( int Lv = MGLevel_; Lv <= Levels && !anyNonZero; Lv++ ) {
        int ne = VSPGeom().Grid(Lv).NumberOfEdges();
        for ( int e = 1; e <= ne; e++ ) {
            if ( VSPGeom().Grid(Lv).EdgeList(e).Gamma() != 0. ) { anyNonZero = 1; break; }
        }
    }
    if ( !anyNonZero ) return 1;

    if ( !VspCanUseGpu(DoGroundEffectsAnalysis(), TimeAccurate_, Mach_) ) return 0;
    if ( !VspPackAndUploadStaticEdges(VSPGeom(), FastMatrix_, MGLevel_, NumberOfThreads_) ) return 0;

    int ns = gSlots.NumSlots;
    std::vector<double> Gam((size_t)ns, 0.);
#pragma omp parallel for
    for ( int s = 1; s < ns; s++ ) {
        if ( gSlots.Slot[s] ) Gam[s] = gSlots.Slot[s]->Gamma();
    }
    if ( !VSPAERO_GPU::UploadEdgeStrengths(ns, Gam.data()) ) return 0;

    int n = FastMatrix_.NumberOfForwardInteractionLoops(0);
    LOOP_INTERACTION_ENTRY *List = FastMatrix_.ForwardInteractionLoopList(0);
    int forceMode = ( VSPAERO_GPU::Mode() == 1 ) ? 1 : 2;

    // Stage every GPU contribution per interaction-list entry and add it to the loops only after
    // all batches succeeded. If a batch fails, the loops are untouched and the CPU path that the
    // caller runs next produces the complete result (no double counting).
    std::vector<double> Stage(3 * (size_t)(n + 1), 0.);
    std::vector<unsigned char> Staged((size_t)(n + 1), 0);

    // Fast Shared-Memory tiled path for all Nearly-FullMG loops (+ sparse miss/extra diff!) in modes 2/4
    std::vector<int> FullIdx, GenIdx;
    if ( forceMode != 1 ) {
        FullIdx.reserve(n);
        for ( int i = 1; i <= n; i++ ) {
            int Lv = List[i].Level(), Lp = List[i].Loop();
            if ( Lv <= 0 || Lp <= 0 || VSPGeom().Grid(Lv).LoopList(Lp).SurfaceID() <= 0 ) continue;
            if ( gSlots.EntryIsNearFullMG[i] ) FullIdx.push_back(i);
            else GenIdx.push_back(i);
        }
        if ( !FullIdx.empty() ) {
            int nf = (int)FullIdx.size();
            std::vector<double> Tgt(3 * (size_t)nf), Out(3 * (size_t)nf);
            std::vector<long long> mRowPtr(nf + 1, 0), eRowPtr(nf + 1, 0);
            std::vector<int> mSlots, eSlots;
            for ( int r = 0; r < nf; r++ ) {
                int i = FullIdx[r];
                double *c = VSPGeom().Grid(List[i].Level()).LoopList(List[i].Loop()).xyz_c();
                Tgt[3*r] = c[0]; Tgt[3*r+1] = c[1]; Tgt[3*r+2] = c[2];
                const auto &ms = gSlots.EntryMissSlot[i];
                const auto &es = gSlots.EntryExtraSlot[i];
                mSlots.insert(mSlots.end(), ms.begin(), ms.end());
                eSlots.insert(eSlots.end(), es.begin(), es.end());
                mRowPtr[r + 1] = (long long)mSlots.size();
                eRowPtr[r + 1] = (long long)eSlots.size();
            }
            if ( !VSPAERO_GPU::EvalAllEdgesLoopWithDiffBatch(nf, Tgt.data(), gSlots.Offset[MGLevel_] + 1,
                                                             gSlots.Count[MGLevel_],
                                                             mRowPtr.data(), mSlots.data(),
                                                             eRowPtr.data(), eSlots.data(),
                                                             DoSymmetryPlaneSolve_, Out.data()) ) return 0;
            for ( int r = 0; r < nf; r++ ) {
                int i = FullIdx[r];
                Stage[3*(size_t)i  ] = Out[3*r  ];
                Stage[3*(size_t)i+1] = Out[3*r+1];
                Stage[3*(size_t)i+2] = Out[3*r+2];
                Staged[i] = 1;
            }
        }
    } else {
        GenIdx.reserve(n);
        for ( int i = 1; i <= n; i++ ) {
            int Lv = List[i].Level(), Lp = List[i].Loop();
            if ( Lv > 0 && Lp > 0 && VSPGeom().Grid(Lv).LoopList(Lp).SurfaceID() > 0 ) GenIdx.push_back(i);
        }
    }

    if ( !GenIdx.empty() ) {
        const int CHUNK = 1024;
        std::vector<long long> RowPtr(CHUNK + 1);
        std::vector<int> Col, Active(CHUNK, 1);
        std::vector<double> Tgt(3 * CHUNK), Out(3 * CHUNK);
        int ng = (int)GenIdx.size();
        for ( int start = 0; start < ng; start += CHUNK ) {
            int nc = ( start + CHUNK <= ng ) ? CHUNK : ( ng - start );
            RowPtr[0] = 0;
            for ( int r = 0; r < nc; r++ ) {
                int i = GenIdx[start + r];
                double *c = VSPGeom().Grid(List[i].Level()).LoopList(List[i].Loop()).xyz_c();
                Tgt[3*r] = c[0]; Tgt[3*r+1] = c[1]; Tgt[3*r+2] = c[2];
                RowPtr[r + 1] = RowPtr[r] + List[i].NumberOfVortexEdges();
            }
            Col.resize((size_t)RowPtr[nc]);
#pragma omp parallel for schedule(dynamic)
            for ( int r = 0; r < nc; r++ ) {
                int i = GenIdx[start + r];
                long long pos = RowPtr[r];
                int Guess = MGLevel_;
                int ne = List[i].NumberOfVortexEdges();
                VSP_EDGE **arr = List[i].SurfaceVortexEdgeInteractionList();
                for ( int j = 1; j <= ne; j++ ) {
                    int s = gSlots.FindGridSlot(arr[j], Guess);
                    if ( s < 0 ) { auto it = gSlots.Extra.find(arr[j]); s = (it != gSlots.Extra.end()) ? it->second : 0; }
                    Col[pos++] = s;
                }
            }
            if ( !VSPAERO_GPU::EvalLoopChunk(nc, RowPtr.data(), Col.data(), Tgt.data(), Active.data(), ns,
                                             VSP_EDGE::VspGpuTol1(), VSP_EDGE::VspGpuTol2(), DoSymmetryPlaneSolve_,
                                             Out.data(), forceMode) ) return 0;
            for ( int r = 0; r < nc; r++ ) {
                int i = GenIdx[start + r];
                Stage[3*(size_t)i  ] = Out[3*r  ];
                Stage[3*(size_t)i+1] = Out[3*r+1];
                Stage[3*(size_t)i+2] = Out[3*r+2];
                Staged[i] = 1;
            }
        }
    }

    // All GPU batches succeeded: apply the staged contributions (one addition per entry, as the
    // upstream CPU loop does).
    for ( int i = 1; i <= n; i++ ) {
        if ( !Staged[i] ) continue;
        int Lv = List[i].Level(), Lp = List[i].Loop();
        VSPGeom().Grid(Lv).LoopList(Lp).U() += Stage[3*(size_t)i  ];
        VSPGeom().Grid(Lv).LoopList(Lp).V() += Stage[3*(size_t)i+1];
        VSPGeom().Grid(Lv).LoopList(Lp).W() += Stage[3*(size_t)i+2];
    }
    return 1;
}

int VSP_SOLVER::VspGpuFinalEdgeVelocities(void)
{
    int Levels = VSPGeom().NumberOfGridLevels();
    int anyNonZero = 0;
    for ( int Lv = MGLevel_; Lv <= Levels && !anyNonZero; Lv++ ) {
        int ne = VSPGeom().Grid(Lv).NumberOfEdges();
        for ( int e = 1; e <= ne; e++ ) {
            if ( VSPGeom().Grid(Lv).EdgeList(e).Gamma() != 0. ) { anyNonZero = 1; break; }
        }
    }
    if ( !anyNonZero ) return 1;

    if ( !VspCanUseGpu(DoGroundEffectsAnalysis(), TimeAccurate_, Mach_) ) return 0;
    if ( !VspPackAndUploadStaticEdges(VSPGeom(), FastMatrix_, MGLevel_, NumberOfThreads_) ) return 0;

    int ns = gSlots.NumSlots;
    std::vector<double> Gam((size_t)ns, 0.);
#pragma omp parallel for
    for ( int s = 1; s < ns; s++ ) {
        if ( gSlots.Slot[s] ) Gam[s] = gSlots.Slot[s]->Gamma();
    }
    if ( !VSPAERO_GPU::UploadEdgeStrengths(ns, Gam.data()) ) return 0;

    const int CHUNK = 1024;
    std::vector<long long> RowPtr(CHUNK + 1);
    std::vector<int> Col;
    std::vector<double> Tgt(3 * CHUNK), Out6(6 * CHUNK);
    int forceMode = ( VSPAERO_GPU::Mode() == 1 ) ? 1 : 2;

    // As for the loops: stage the GPU results and add them to the edges only after every batch
    // succeeded, so the CPU fallback never adds a second contribution.
    int nPrebuilt = FastMatrix_.NumberOfForwardInteractionEdges(0);
    if ( nPrebuilt > 0 ) {
        LOOP_INTERACTION_ENTRY *EList = FastMatrix_.ForwardInteractionEdgeList(0);
        std::vector<double> EStage(6 * (size_t)(nPrebuilt + 1), 0.);
        for ( int start = 1; start <= nPrebuilt; start += CHUNK ) {
            int nc = ( start + CHUNK - 1 <= nPrebuilt ) ? CHUNK : ( nPrebuilt - start + 1 );
            RowPtr[0] = 0;
            for ( int r = 0; r < nc; r++ ) {
                int i = start + r;
                double *c = VSPGeom().Grid(EList[i].Level()).EdgeList(EList[i].Edge()).xyz_c();
                Tgt[3*r] = c[0]; Tgt[3*r+1] = c[1]; Tgt[3*r+2] = c[2];
                RowPtr[r + 1] = RowPtr[r] + EList[i].NumberOfVortexEdges();
            }
            Col.resize((size_t)RowPtr[nc]);
#pragma omp parallel for schedule(dynamic)
            for ( int r = 0; r < nc; r++ ) {
                int i = start + r;
                long long pos = RowPtr[r];
                int Guess = MGLevel_;
                int ne = EList[i].NumberOfVortexEdges();
                VSP_EDGE **arr = EList[i].SurfaceVortexEdgeInteractionList();
                for ( int j = 1; j <= ne; j++ ) {
                    int s = gSlots.FindGridSlot(arr[j], Guess);
                    if ( s < 0 ) { auto it = gSlots.Extra.find(arr[j]); s = (it != gSlots.Extra.end()) ? it->second : 0; }
                    Col[pos++] = s;
                }
            }
            if ( !VSPAERO_GPU::EvalEdgeChunk(nc, RowPtr.data(), Col.data(), Tgt.data(), ns,
                                             VSP_EDGE::VspGpuTol1(), VSP_EDGE::VspGpuTol2(), DoSymmetryPlaneSolve_,
                                             Out6.data(), forceMode) ) return 0;
            for ( int r = 0; r < nc; r++ ) {
                for ( int c = 0; c < 6; c++ ) EStage[6*(size_t)(start + r) + c] = Out6[6*r + c];
            }
        }
        for ( int i = 1; i <= nPrebuilt; i++ ) {
            int Lv = EList[i].Level(), Ed = EList[i].Edge();
            const double *o = &EStage[6*(size_t)i];
            VSPGeom().Grid(Lv).EdgeList(Ed).U() += o[0];
            VSPGeom().Grid(Lv).EdgeList(Ed).V() += o[1];
            VSPGeom().Grid(Lv).EdgeList(Ed).W() += o[2];
            VSPGeom().Grid(Lv).EdgeList(Ed).DownWash_U() += o[3];
            VSPGeom().Grid(Lv).EdgeList(Ed).DownWash_V() += o[4];
            VSPGeom().Grid(Lv).EdgeList(Ed).DownWash_W() += o[5];
        }
        return 1;
    }

    // On-the-fly edge velocities without ForwardInteractionEdgeList
    std::vector<int> First, Second, EdgeOf, LevelOf, Map;
    int MaxInteractionEdges = 0;
    VspBuildEdgeTopologyForFinal(VSPGeom(), FastMatrix_, First, Second, EdgeOf, LevelOf, Map, MaxInteractionEdges);
    int NumberOfEdges = (int)Map.size() - 1;
    LOOP_INTERACTION_ENTRY *LList = FastMatrix_.ForwardInteractionLoopList(0);
    std::vector<double> EStage(6 * (size_t)(NumberOfEdges + 1), 0.);
    std::vector<unsigned char> EStaged((size_t)(NumberOfEdges + 1), 0);

    // Split into Nearly-FullMG edges (both adjacent loops are NearFullMG -> sorted miss intersection & extra union!)
    // vs General edges. Eliminates billions of CPU pointer scans and tens of GB of PCIe CSR traffic!
    std::vector<int> FullEdgeIdx, GenEdgeIdx;
    if ( forceMode != 1 ) {
        FullEdgeIdx.reserve(NumberOfEdges);
        for ( int e = 1; e <= NumberOfEdges; e++ ) {
            int g = Map[e];
            int f1 = First[g], f2 = Second[g];
            if ( gSlots.EntryIsNearFullMG[f1] && ( f2 == 0 || gSlots.EntryIsNearFullMG[f2] ) ) FullEdgeIdx.push_back(e);
            else GenEdgeIdx.push_back(e);
        }
        if ( !FullEdgeIdx.empty() ) {
            int nf = (int)FullEdgeIdx.size();
            std::vector<double> fTgt(3 * (size_t)nf), fOut6(6 * (size_t)nf);
            std::vector<std::vector<int>> eMiss(nf), eExtra(nf);
#pragma omp parallel for schedule(static)
            for ( int r = 0; r < nf; r++ ) {
                int g = Map[FullEdgeIdx[r]];
                double *c = VSPGeom().Grid(LevelOf[g]).EdgeList(EdgeOf[g]).xyz_c();
                fTgt[3*r] = c[0]; fTgt[3*r+1] = c[1]; fTgt[3*r+2] = c[2];
                int f1 = First[g], f2 = Second[g];
                if ( f2 == 0 ) {
                    eMiss[r] = gSlots.EntryMissSlot[f1];
                    eExtra[r] = gSlots.EntryExtraSlot[f1];
                } else {
                    // Intersection of sorted Miss lists: an MG edge is missing from (L1 U L2) iff missing from BOTH.
                    const auto &m1 = gSlots.EntryMissSlot[f1];
                    const auto &m2 = gSlots.EntryMissSlot[f2];
                    auto &mo = eMiss[r];
                    size_t i1 = 0, i2 = 0;
                    while ( i1 < m1.size() && i2 < m2.size() ) {
                        if ( m1[i1] == m2[i2] ) { mo.push_back(m1[i1]); i1++; i2++; }
                        else if ( m1[i1] < m2[i2] ) i1++;
                        else i2++;
                    }
                    // Sorted unique union of Extra lists: non-MG edges present in EITHER L1 or L2.
                    const auto &x1 = gSlots.EntryExtraSlot[f1];
                    const auto &x2 = gSlots.EntryExtraSlot[f2];
                    auto &xo = eExtra[r];
                    xo.reserve(x1.size() + x2.size());
                    i1 = 0; i2 = 0;
                    while ( i1 < x1.size() && i2 < x2.size() ) {
                        if ( x1[i1] == x2[i2] ) { xo.push_back(x1[i1]); i1++; i2++; }
                        else if ( x1[i1] < x2[i2] ) { xo.push_back(x1[i1++]); }
                        else { xo.push_back(x2[i2++]); }
                    }
                    while ( i1 < x1.size() ) xo.push_back(x1[i1++]);
                    while ( i2 < x2.size() ) xo.push_back(x2[i2++]);
                }
            }
            std::vector<long long> mRowPtr(nf + 1, 0), eRowPtr(nf + 1, 0);
            for ( int r = 0; r < nf; r++ ) {
                mRowPtr[r + 1] = mRowPtr[r] + (long long)eMiss[r].size();
                eRowPtr[r + 1] = eRowPtr[r] + (long long)eExtra[r].size();
            }
            std::vector<int> mSlots((size_t)mRowPtr[nf]), eSlots((size_t)eRowPtr[nf]);
#pragma omp parallel for schedule(static)
            for ( int r = 0; r < nf; r++ ) {
                if ( !eMiss[r].empty() ) memcpy(mSlots.data() + mRowPtr[r], eMiss[r].data(), sizeof(int) * eMiss[r].size());
                if ( !eExtra[r].empty() ) memcpy(eSlots.data() + eRowPtr[r], eExtra[r].data(), sizeof(int) * eExtra[r].size());
            }
            if ( !VSPAERO_GPU::EvalAllEdgesEdgeWithDiffBatch(nf, fTgt.data(), gSlots.Offset[MGLevel_] + 1,
                                                             gSlots.Count[MGLevel_],
                                                             mRowPtr.data(), mSlots.data(),
                                                             eRowPtr.data(), eSlots.data(),
                                                             DoSymmetryPlaneSolve_, fOut6.data()) ) return 0;
            for ( int r = 0; r < nf; r++ ) {
                int e = FullEdgeIdx[r];
                for ( int c = 0; c < 6; c++ ) EStage[6*(size_t)e + c] = fOut6[6*r + c];
                EStaged[e] = 1;
            }
        }
    } else {
        GenEdgeIdx.reserve(NumberOfEdges);
        for ( int e = 1; e <= NumberOfEdges; e++ ) GenEdgeIdx.push_back(e);
    }

    if ( !GenEdgeIdx.empty() ) {
        std::vector<std::vector<int>> Mark(NumberOfThreads_ + 1, std::vector<int>(MaxInteractionEdges + 1, 0));
        std::vector<int> Counts(CHUNK);
        int ng = (int)GenEdgeIdx.size();
        for ( int start = 0; start < ng; start += CHUNK ) {
            int nc = ( start + CHUNK <= ng ) ? CHUNK : ( ng - start );
#pragma omp parallel for schedule(dynamic)
            for ( int r = 0; r < nc; r++ ) {
#ifdef VSPAERO_OPENMP
                int cpu = omp_get_thread_num();
#else
                int cpu = 0;
#endif
                int e = GenEdgeIdx[start + r];
                int g = Map[e];
                LOOP_INTERACTION_ENTRY *Part[2] = { &LList[First[g]], Second[g] ? &LList[Second[g]] : NULL };
                int stamp = start + r + 1;
                int cnt = 0;
                for ( int p = 0; p < 2 && Part[p]; p++ ) {
                    int ne = Part[p]->NumberOfVortexEdges();
                    VSP_EDGE **arr = Part[p]->SurfaceVortexEdgeInteractionList();
                    for ( int j = 1; j <= ne; j++ ) {
                        int id = arr[j]->VortexEdge();
                        if ( Mark[cpu][id] != stamp ) { Mark[cpu][id] = stamp; cnt++; }
                    }
                }
                Counts[r] = cnt;
            }
            RowPtr[0] = 0;
            for ( int r = 0; r < nc; r++ ) {
                int g = Map[GenEdgeIdx[start + r]];
                double *c = VSPGeom().Grid(LevelOf[g]).EdgeList(EdgeOf[g]).xyz_c();
                Tgt[3*r] = c[0]; Tgt[3*r+1] = c[1]; Tgt[3*r+2] = c[2];
                RowPtr[r + 1] = RowPtr[r] + Counts[r];
            }
            Col.resize((size_t)RowPtr[nc]);
#pragma omp parallel for schedule(dynamic)
            for ( int r = 0; r < nc; r++ ) {
#ifdef VSPAERO_OPENMP
                int cpu = omp_get_thread_num();
#else
                int cpu = 0;
#endif
                int e = GenEdgeIdx[start + r];
                int g = Map[e];
                LOOP_INTERACTION_ENTRY *Part[2] = { &LList[First[g]], Second[g] ? &LList[Second[g]] : NULL };
                int stamp = ng + start + r + 2;
                long long pos = RowPtr[r];
                int Guess = MGLevel_;
                for ( int p = 0; p < 2 && Part[p]; p++ ) {
                    int ne = Part[p]->NumberOfVortexEdges();
                    VSP_EDGE **arr = Part[p]->SurfaceVortexEdgeInteractionList();
                    for ( int j = 1; j <= ne; j++ ) {
                        int id = arr[j]->VortexEdge();
                        if ( Mark[cpu][id] != stamp ) {
                            Mark[cpu][id] = stamp;
                            int s = gSlots.FindGridSlot(arr[j], Guess);
                            if ( s < 0 ) { auto it = gSlots.Extra.find(arr[j]); s = (it != gSlots.Extra.end()) ? it->second : 0; }
                            Col[pos++] = s;
                        }
                    }
                }
            }
            if ( !VSPAERO_GPU::EvalEdgeChunk(nc, RowPtr.data(), Col.data(), Tgt.data(), ns,
                                             VSP_EDGE::VspGpuTol1(), VSP_EDGE::VspGpuTol2(), DoSymmetryPlaneSolve_,
                                             Out6.data(), forceMode) ) return 0;
            for ( int r = 0; r < nc; r++ ) {
                int e = GenEdgeIdx[start + r];
                for ( int c = 0; c < 6; c++ ) EStage[6*(size_t)e + c] = Out6[6*r + c];
                EStaged[e] = 1;
            }
        }
    }

    // All GPU batches succeeded: apply the staged edge velocities and downwash.
    for ( int e = 1; e <= NumberOfEdges; e++ ) {
        if ( !EStaged[e] ) continue;
        int g = Map[e];
        int Lv = LevelOf[g], Ed = EdgeOf[g];
        const double *o = &EStage[6*(size_t)e];
        VSPGeom().Grid(Lv).EdgeList(Ed).U() += o[0];
        VSPGeom().Grid(Lv).EdgeList(Ed).V() += o[1];
        VSPGeom().Grid(Lv).EdgeList(Ed).W() += o[2];
        VSPGeom().Grid(Lv).EdgeList(Ed).DownWash_U() += o[3];
        VSPGeom().Grid(Lv).EdgeList(Ed).DownWash_V() += o[4];
        VSPGeom().Grid(Lv).EdgeList(Ed).DownWash_W() += o[5];
    }
    return 1;
}

int VSP_SOLVER::VspCpuEdgeVelocitiesOnTheFly(void)
{
    if ( FastMatrix_.NumberOfForwardInteractionEdges(0) > 0 ) return 0;
    std::vector<int> First, Second, EdgeOf, LevelOf, Map;
    int MaxInteractionEdges = 0;
    VspBuildEdgeTopologyForFinal(VSPGeom(), FastMatrix_, First, Second, EdgeOf, LevelOf, Map, MaxInteractionEdges);
    int NumberOfEdges = (int)Map.size() - 1;
    LOOP_INTERACTION_ENTRY *LList = FastMatrix_.ForwardInteractionLoopList(0);
    std::vector<std::vector<int>> Mark(NumberOfThreads_ + 1, std::vector<int>(MaxInteractionEdges + 1, 0));

#pragma omp parallel for schedule(dynamic)
    for ( int e = 1; e <= NumberOfEdges; e++ ) {
#ifdef VSPAERO_OPENMP
        int cpu = omp_get_thread_num();
#else
        int cpu = 0;
#endif
        int g = Map[e];
        int Lv = LevelOf[g], Ed = EdgeOf[g];
        double *xc = VSPGeom().Grid(Lv).EdgeList(Ed).xyz_c();
        LOOP_INTERACTION_ENTRY *Part[2] = { &LList[First[g]], Second[g] ? &LList[Second[g]] : NULL };
        double U = 0., V = 0., W = 0., Uw = 0., Vw = 0., Ww = 0.;
        double q[3], xyz[3];
        for ( int p = 0; p < 2 && Part[p]; p++ ) {
            int ne = Part[p]->NumberOfVortexEdges();
            VSP_EDGE **arr = Part[p]->SurfaceVortexEdgeInteractionList();
            for ( int j = 1; j <= ne; j++ ) {
                VSP_EDGE *VE = arr[j];
                int id = VE->VortexEdge();
                if ( Mark[cpu][id] == e ) continue;
                Mark[cpu][id] = e;
                double dU = 0., dV = 0., dW = 0.;
                VE->InducedVelocity(xc, q);
                dU += q[0]; dV += q[1]; dW += q[2];
                if ( DoGroundEffectsAnalysis() ) {
                    xyz[0] = xc[0]; xyz[1] = xc[1]; xyz[2] = -xc[2];
                    VE->InducedVelocity(xyz, q);
                    q[2] *= -1.;
                    dU += q[0]; dV += q[1]; dW += q[2];
                }
                if ( DoSymmetryPlaneSolve_ ) {
                    xyz[0] = xc[0]; xyz[1] = -xc[1]; xyz[2] = xc[2];
                    VE->InducedVelocity(xyz, q);
                    q[1] *= -1.;
                    dU += q[0]; dV += q[1]; dW += q[2];
                    if ( DoGroundEffectsAnalysis() ) {
                        xyz[2] *= -1.;
                        VE->InducedVelocity(xyz, q);
                        q[1] *= -1.; q[2] *= -1.;
                        dU += q[0]; dV += q[1]; dW += q[2];
                    }
                }
                U += dU; V += dV; W += dW;
                if ( VE->SurfaceID() == 0 ) { Uw += dU; Vw += dV; Ww += dW; }
            }
        }
        VSPGeom().Grid(Lv).EdgeList(Ed).U() += U;
        VSPGeom().Grid(Lv).EdgeList(Ed).V() += V;
        VSPGeom().Grid(Lv).EdgeList(Ed).W() += W;
        VSPGeom().Grid(Lv).EdgeList(Ed).DownWash_U() += Uw;
        VSPGeom().Grid(Lv).EdgeList(Ed).DownWash_V() += Vw;
        VSPGeom().Grid(Lv).EdgeList(Ed).DownWash_W() += Ww;
    }
    return 1;
}

int VSP_SOLVER::VspGpuQuadTreeSurvey(void)
{
    // Offload off-body QuadTree velocity survey to GPU (Shared-Memory tiled direct Biot-Savart
    // over all MGLevel edges + exact OpenMP NearBody surface interpolation).
    // NOTE: this is not the upstream algorithm. Upstream sums the multipole interaction list of
    // each survey point (coarse agglomerated edges far away); the GPU path sums every MGLevel edge
    // directly, so far-field survey velocities differ slightly from upstream. VSPAERO_GPU_QUADTREE=0
    // keeps the upstream CPU survey.
    static const int QuadTreeOnGpu = [] {
        const char *e = getenv("VSPAERO_GPU_QUADTREE");
        return ( e && e[0] ) ? atoi(e) : 1;
    }();
    if ( !QuadTreeOnGpu ) return 0;
    if ( VSPAERO_GPU::Mode() < 2 || FarAway_ < 100. ) return 0;
    if ( !VspCanUseGpu(DoGroundEffectsAnalysis(), TimeAccurate_, Mach_) ) return 0;
    if ( !VspPackAndUploadStaticEdges(VSPGeom(), FastMatrix_, MGLevel_, NumberOfThreads_) ) return 0;

    int ns = gSlots.NumSlots;
    std::vector<double> Gam((size_t)ns, 0.);
#pragma omp parallel for
    for ( int s = 1; s < ns; s++ ) {
        if ( gSlots.Slot[s] ) Gam[s] = gSlots.Slot[s]->Gamma();
    }
    if ( !VSPAERO_GPU::UploadEdgeStrengths(ns, Gam.data()) ) return 0;

    std::vector<std::pair<int, int>> Pts;
    for ( int j = 1; j <= NumberOfQuadTrees_; j++ ) {
        int nn = QuadTreeList_[j].NumberOfNodes();
        for ( int i = 1; i <= nn; i++ ) {
            if ( !QuadTreeList_[j].NodeInsideBody(i) ) Pts.push_back(std::make_pair(j, i));
        }
    }
    if ( Pts.empty() ) return 1;

    int nPts = (int)Pts.size();
    std::vector<int> IsNear(nPts, 0);
    // Near-body and far-field results are staged and written to the QuadTree only after the GPU
    // batch succeeded; on failure the caller's CPU survey starts from untouched velocities.
    std::vector<double> NearVel(3 * (size_t)nPts, 0.);
    int nSurfEdges = VSPGeom().Grid(MGLevel_).NumberOfSurfaceEdges();
    // Collect surface edges on Level 1 (exact condition from CalculateSurfaceInducedVelocityAtOffBodyPoint)
    struct SurfEdgeInfo { double xc, yc, zc, len2, uAvg, vAvg, wAvg; };
    std::vector<SurfEdgeInfo> SE;
    SE.reserve(nSurfEdges);
    for ( int e = 1; e <= nSurfEdges; e++ ) {
        VSP_EDGE &E = VSPGeom().Grid(MGLevel_).EdgeList(e);
        if ( E.Level() == 1 && E.SurfaceID() > 0 ) {
            int l1 = E.Loop1(), l2 = E.Loop2();
            SurfEdgeInfo info;
            info.xc = E.Xc(); info.yc = E.Yc(); info.zc = E.Zc();
            info.len2 = E.Length() * E.Length();
            info.uAvg = 0.5 * (VSPGeom().Grid(MGLevel_).LoopList(l1).U() + VSPGeom().Grid(MGLevel_).LoopList(l2).U());
            info.vAvg = 0.5 * (VSPGeom().Grid(MGLevel_).LoopList(l1).V() + VSPGeom().Grid(MGLevel_).LoopList(l2).V());
            info.wAvg = 0.5 * (VSPGeom().Grid(MGLevel_).LoopList(l1).W() + VSPGeom().Grid(MGLevel_).LoopList(l2).W());
            SE.push_back(info);
        }
    }
    int nSE = (int)SE.size();

#pragma omp parallel for schedule(dynamic)
    for ( int p = 0; p < nPts; p++ ) {
        int j = Pts[p].first, i = Pts[p].second;
        double px = QuadTreeList_[j].x(i), py = QuadTreeList_[j].y(i), pz = QuadTreeList_[j].z(i);
        int hits = 0;
        double u2 = 0., v2 = 0., w2 = 0., tw = 0.;
        for ( int k = 0; k < nSE; k++ ) {
            double dx = px - SE[k].xc, dy = py - SE[k].yc, dz = pz - SE[k].zc;
            double d2 = dx*dx + dy*dy + dz*dz;
            if ( d2 <= SE[k].len2 ) {
                double dist = sqrt(d2);
                double w = 1. / MAX(1.e-7, dist);
                u2 += w * SE[k].uAvg;
                v2 += w * SE[k].vAvg;
                w2 += w * SE[k].wAvg;
                tw += w;
                hits++;
            }
        }
        if ( hits > 0 ) {
            if ( DoSymmetryPlaneSolve_ && ABS(py) <= 0.001 ) v2 = 0.;
            NearVel[3*(size_t)p  ] = u2 / tw;
            NearVel[3*(size_t)p+1] = v2 / tw;
            NearVel[3*(size_t)p+2] = w2 / tw;
            IsNear[p] = 1;
        }
    }

    std::vector<int> FarIdx;
    std::vector<double> FarTgt;
    FarIdx.reserve(nPts);
    FarTgt.reserve(3 * (size_t)nPts);
    for ( int p = 0; p < nPts; p++ ) {
        if ( IsNear[p] ) continue;
        int j = Pts[p].first, i = Pts[p].second;
        FarIdx.push_back(p);
        FarTgt.push_back(QuadTreeList_[j].x(i));
        FarTgt.push_back(QuadTreeList_[j].y(i));
        FarTgt.push_back(QuadTreeList_[j].z(i));
    }
    std::vector<double> FarOut;
    if ( !FarIdx.empty() ) {
        int nf = (int)FarIdx.size();
        FarOut.assign(3 * (size_t)nf, 0.);
        if ( !VSPAERO_GPU::EvalAllEdgesLoopBatch(nf, FarTgt.data(), gSlots.Offset[MGLevel_] + 1,
                                                 gSlots.Count[MGLevel_], DoSymmetryPlaneSolve_, FarOut.data()) ) return 0;
    }

    // The GPU batch succeeded: write the near-body values (upstream replaces the velocity there)
    // and add the far-field induced velocities to the free-stream/rotor values set by the caller.
    for ( int p = 0; p < nPts; p++ ) {
        if ( !IsNear[p] ) continue;
        int j = Pts[p].first, i = Pts[p].second;
        QuadTreeList_[j].velocity(i)[0] = NearVel[3*(size_t)p  ];
        QuadTreeList_[j].velocity(i)[1] = NearVel[3*(size_t)p+1];
        QuadTreeList_[j].velocity(i)[2] = NearVel[3*(size_t)p+2];
    }
    for ( size_t r = 0; r < FarIdx.size(); r++ ) {
        int p = FarIdx[r];
        int j = Pts[p].first, i = Pts[p].second;
        QuadTreeList_[j].velocity(i)[0] += FarOut[3*r  ];
        QuadTreeList_[j].velocity(i)[1] += FarOut[3*r+1];
        QuadTreeList_[j].velocity(i)[2] += FarOut[3*r+2];
    }
    return 1;
}
'''

PRECON_OLD = '''    for ( k = 1 ; k <= NumberOfVortexLoopMatrixPreconditioners_ ; k++ ) {
      
       Neq = VortexLoopMatrixPreconditionerList_[k].NumberOfVortexLoops();
       
       for ( i = 1 ; i <= Neq ; i++ ) {
          
          for ( j = 1 ; j <= Neq ; j++ ) {
          
             VortexLoopMatrixPreconditionerList_[k].A()(i,j) = 0.;
             
             if ( DoAdjointSolve_ ) VortexLoopMatrixPreconditionerList_[k].AT()(i,j) = 0.;
             
          }
          
       }
      
       // Surface loops
       
       for ( i = 1 ; i <= Neq ; i++ ) {
         
          iLoop = VortexLoopMatrixPreconditionerList_[k].VortexLoopList(i);

          if ( !LoopIsOnBaseRegion_[iLoop] ) {

             for ( j = 1 ; j <= Neq ; j++ ) {
                
                jLoop = VortexLoopMatrixPreconditionerList_[k].VortexLoopList(j);
 
                for ( m = 1 ; m <= VSPGeom().Grid(MGLevel_).LoopList(jLoop).NumberOfEdges() ; m++ ) {
                   
                    Edge = VSPGeom().Grid(MGLevel_).LoopList(jLoop).Edge(m);
   
                    GammaSave = VSPGeom().Grid(MGLevel_).EdgeList(Edge).Gamma();
                    
                    VSPGeom().Grid(MGLevel_).EdgeList(Edge).Gamma() = 1.;
                  
                    if ( VSPGeom().Grid(MGLevel_).EdgeList(Edge).LoopL() != jLoop ) VSPGeom().Grid(MGLevel_).EdgeList(Edge).Gamma() = -1.;
                    
                    VSPGeom().Grid(MGLevel_).EdgeList(Edge).InducedVelocity(VSPGeom().Grid(MGLevel_).LoopList(iLoop).xyz_c(), q);
                    
                    aij = vector_dot(VSPGeom().Grid(MGLevel_).LoopList(iLoop).Normal(), q);
                    
                    VortexLoopMatrixPreconditionerList_[k].A()(i,j) += aij;
                    
                    if ( DoAdjointSolve_ ) VortexLoopMatrixPreconditionerList_[k].AT()(j,i) += aij;
                    
                    VSPGeom().Grid(MGLevel_).EdgeList(Edge).Gamma() = GammaSave;
                    
                }
                   
             }

          }
          
          else {
  
             for ( j = 1 ; j <= Neq ; j++ ) {
                
                VortexLoopMatrixPreconditionerList_[k].A()(i,j) = 0.;
         
                if ( DoAdjointSolve_ ) VortexLoopMatrixPreconditionerList_[k].AT()(j,i) = 0.;
                
             }
             
             VortexLoopMatrixPreconditionerList_[k].A()(i,i) = 1.;
                
             if ( DoAdjointSolve_ ) VortexLoopMatrixPreconditionerList_[k].AT()(i,i) = 1.;
                
          }

       }

       // Wake loops
    
       for ( i = 1 ; i <= Neq ; i++ ) {
         
          iLoop = VortexLoopMatrixPreconditionerList_[k].VortexLoopList(i);
       
          for ( m = 1 ; m <= VSPGeom().Grid(MGLevel_).LoopList(iLoop).NumberOfEdges() ; m++ ) {
             
             EdgeI = VSPGeom().Grid(MGLevel_).LoopList(iLoop).Edge(m);
             
             // If this loop has a trailing edge ... edge, then we need to add in wake contributions
             
             if ( VSPGeom().Grid(MGLevel_).EdgeList(EdgeI).IsTrailingEdge() ) {
                
                // Find the wake TE 
                
                for ( p = 1 ; p <= VSPGeom().NumberOfVortexSheets() ; p++ ) {
       
                   for ( t = 1 ; t <= VSPGeom().VortexSheet(p).NumberOfWakeLoops() ; t++ ) {
                     
                      // If this wake loop trails from the correct kutta edge... add in it's contribution
                      
                      EdgeJ = ABS(VSPGeom().VortexSheet(p).WakeLoopList(t).GlobalTrailingEdge());
                      
                      if ( EdgeJ == EdgeI ) {
                         
                         KuttaLoop1 = VSPGeom().Grid(MGLevel_).EdgeList(EdgeJ).LoopL();
                         
                         KuttaLoop2 = VSPGeom().Grid(MGLevel_).EdgeList(EdgeJ).LoopR();
                         
                         Sign = SGN(VSPGeom().VortexSheet(p).WakeLoopList(t).GlobalTrailingEdge());
                         
                         Loop = VSPGeom().VortexSheet(p).WakeLoopList(t).GlobalLoop();
                                
                         if ( iLoop == KuttaLoop1 ) Sign *=  1;
                         if ( iLoop == KuttaLoop2 ) Sign *= -1;
             
                         for ( r = 1 ; r <= VSPGeom().Grid(MGLevel_).LoopList(Loop).NumberOfEdges() ; r++ ) {
                   
                            Edge = VSPGeom().Grid(MGLevel_).LoopList(Loop).Edge(r); 
                            
                            GammaSave = VSPGeom().Grid(MGLevel_).EdgeList(Edge).Gamma();
                            
                            VSPGeom().Grid(MGLevel_).EdgeList(Edge).Gamma() = 1.;
                            
                            if ( VSPGeom().Grid(MGLevel_).EdgeList(Edge).LoopL() != Loop ) VSPGeom().Grid(MGLevel_).EdgeList(Edge).Gamma() = -1.;
                            
                            for ( j = 1 ; j <= Neq ; j++ ) {
                              
                               jLoop = VortexLoopMatrixPreconditionerList_[k].VortexLoopList(j);
                                   
                               VSPGeom().Grid(MGLevel_).EdgeList(Edge).InducedVelocity(VSPGeom().Grid(MGLevel_).LoopList(jLoop).xyz_c(), q);
                               
                               aij = vector_dot(VSPGeom().Grid(MGLevel_).LoopList(jLoop).Normal(), q);
                               
                               VortexLoopMatrixPreconditionerList_[k].A()(j,i) += Sign * aij;
                               
                               if ( DoAdjointSolve_ ) VortexLoopMatrixPreconditionerList_[k].AT()(i,j) += Sign * aij;
                               
                            }
                            
                            VSPGeom().Grid(MGLevel_).EdgeList(Edge).Gamma() = GammaSave;
                            
                         }
                      
                      }
                
                   }
                
                }
             
             }
              
          }
       
       }
                
    }'''

PRECON_NEW = '''#pragma omp parallel for private(i,j,m,p,r,t,Neq,iLoop,jLoop,Edge,EdgeI,EdgeJ,KuttaLoop1,KuttaLoop2,Sign,Loop,q,aij) schedule(dynamic)
    for ( k = 1 ; k <= NumberOfVortexLoopMatrixPreconditioners_ ; k++ ) {
      
       Neq = VortexLoopMatrixPreconditionerList_[k].NumberOfVortexLoops();
       
       for ( i = 1 ; i <= Neq ; i++ ) {
          for ( j = 1 ; j <= Neq ; j++ ) {
             VortexLoopMatrixPreconditionerList_[k].A()(i,j) = 0.;
             if ( DoAdjointSolve_ ) VortexLoopMatrixPreconditionerList_[k].AT()(i,j) = 0.;
          }
       }
      
       // Surface loops (thread-safe: uses pVelocity_pGamma without mutating Edge.Gamma())
       for ( i = 1 ; i <= Neq ; i++ ) {
          iLoop = VortexLoopMatrixPreconditionerList_[k].VortexLoopList(i);
          if ( !LoopIsOnBaseRegion_[iLoop] ) {
             for ( j = 1 ; j <= Neq ; j++ ) {
                jLoop = VortexLoopMatrixPreconditionerList_[k].VortexLoopList(j);
                for ( m = 1 ; m <= VSPGeom().Grid(MGLevel_).LoopList(jLoop).NumberOfEdges() ; m++ ) {
                    Edge = VSPGeom().Grid(MGLevel_).LoopList(jLoop).Edge(m);
                    VSPGeom().Grid(MGLevel_).EdgeList(Edge).pVelocity_pGamma(VSPGeom().Grid(MGLevel_).LoopList(iLoop).xyz_c(), q);
                    double esgn = ( VSPGeom().Grid(MGLevel_).EdgeList(Edge).LoopL() != jLoop ) ? -1. : 1.;
                    aij = esgn * vector_dot(VSPGeom().Grid(MGLevel_).LoopList(iLoop).Normal(), q);
                    VortexLoopMatrixPreconditionerList_[k].A()(i,j) += aij;
                    if ( DoAdjointSolve_ ) VortexLoopMatrixPreconditionerList_[k].AT()(j,i) += aij;
                }
             }
          }
          else {
             for ( j = 1 ; j <= Neq ; j++ ) {
                VortexLoopMatrixPreconditionerList_[k].A()(i,j) = 0.;
                if ( DoAdjointSolve_ ) VortexLoopMatrixPreconditionerList_[k].AT()(j,i) = 0.;
             }
             VortexLoopMatrixPreconditionerList_[k].A()(i,i) = 1.;
             if ( DoAdjointSolve_ ) VortexLoopMatrixPreconditionerList_[k].AT()(i,i) = 1.;
          }
       }

       // Wake loops (thread-safe)
       for ( i = 1 ; i <= Neq ; i++ ) {
          iLoop = VortexLoopMatrixPreconditionerList_[k].VortexLoopList(i);
          for ( m = 1 ; m <= VSPGeom().Grid(MGLevel_).LoopList(iLoop).NumberOfEdges() ; m++ ) {
             EdgeI = VSPGeom().Grid(MGLevel_).LoopList(iLoop).Edge(m);
             if ( VSPGeom().Grid(MGLevel_).EdgeList(EdgeI).IsTrailingEdge() ) {
                for ( p = 1 ; p <= VSPGeom().NumberOfVortexSheets() ; p++ ) {
                   for ( t = 1 ; t <= VSPGeom().VortexSheet(p).NumberOfWakeLoops() ; t++ ) {
                      EdgeJ = ABS(VSPGeom().VortexSheet(p).WakeLoopList(t).GlobalTrailingEdge());
                      if ( EdgeJ == EdgeI ) {
                         KuttaLoop1 = VSPGeom().Grid(MGLevel_).EdgeList(EdgeJ).LoopL();
                         KuttaLoop2 = VSPGeom().Grid(MGLevel_).EdgeList(EdgeJ).LoopR();
                         Sign = SGN(VSPGeom().VortexSheet(p).WakeLoopList(t).GlobalTrailingEdge());
                         Loop = VSPGeom().VortexSheet(p).WakeLoopList(t).GlobalLoop();
                         if ( iLoop == KuttaLoop1 ) Sign *=  1;
                         if ( iLoop == KuttaLoop2 ) Sign *= -1;
                         for ( r = 1 ; r <= VSPGeom().Grid(MGLevel_).LoopList(Loop).NumberOfEdges() ; r++ ) {
                            Edge = VSPGeom().Grid(MGLevel_).LoopList(Loop).Edge(r);
                            double esgn = ( VSPGeom().Grid(MGLevel_).EdgeList(Edge).LoopL() != Loop ) ? -1. : 1.;
                            for ( j = 1 ; j <= Neq ; j++ ) {
                               jLoop = VortexLoopMatrixPreconditionerList_[k].VortexLoopList(j);
                               VSPGeom().Grid(MGLevel_).EdgeList(Edge).pVelocity_pGamma(VSPGeom().Grid(MGLevel_).LoopList(jLoop).xyz_c(), q);
                               aij = esgn * vector_dot(VSPGeom().Grid(MGLevel_).LoopList(jLoop).Normal(), q);
                               VortexLoopMatrixPreconditionerList_[k].A()(j,i) += Sign * aij;
                               if ( DoAdjointSolve_ ) VortexLoopMatrixPreconditionerList_[k].AT()(i,j) += Sign * aij;
                            }
                         }
                      }
                   }
                }
             }
          }
       }
    }'''

patch('VSP_Solver.C', [
    ('#include "VSP_Solver.H"\n', '#include "VSP_Solver.H"\n#include "GpuMatvec.H"\n#include <algorithm>\n#include <cstdint>\n#include <cstring>\n#include <map>\n#include <vector>\n'),
    ('    CreateVortexLoopMatrixPreconditioners();\n',
     '    double VgpuTp = VSPAERO_GPU::Now();\n    CreateVortexLoopMatrixPreconditioners();\n    VSPAERO_GPU::AddTime("precon_build_and_lu", VSPAERO_GPU::Now() - VgpuTp);\n'),
    (PRECON_OLD, PRECON_NEW),
    ('    DoForwardMatrixMultiply(vec_in,vec_out);\n',
     '    double VgpuT0 = VSPAERO_GPU::Now();\n    DoForwardMatrixMultiply(vec_in,vec_out);\n    VSPAERO_GPU::AddTime("forward_matrix_multiply_total", VSPAERO_GPU::Now() - VgpuT0);\n'),
    ('    DoForwardSolvePrecondition(vec_out);\n',
     '    VgpuT0 = VSPAERO_GPU::Now();\n    DoForwardSolvePrecondition(vec_out);\n    VSPAERO_GPU::AddTime("forward_precondition", VSPAERO_GPU::Now() - VgpuT0);\n'),
    ('void VSP_SOLVER::DoForwardMatrixMultiply(double *vec_in, double *vec_out)\n{\n',
     'void VSP_SOLVER::DoForwardMatrixMultiply(double *vec_in, double *vec_out)\n{\n'
     '    if ( VSPAERO_GPU::Mode() == 4 ) {\n'
     '       zero_double_array(vec_out,NumberOfEquations_);\n'
     '       if ( VspGpuDenseMatvec(vec_in, vec_out) ) return;\n'
     '    }\n'),
    ('    CalculateGammaPerturbationLoopVelocities();\n',
     '    double VgpuTv = VSPAERO_GPU::Now();\n'
     '    if ( VspGpuLoopVelocities() ) {\n       VSPAERO_GPU::AddTime("loop_velocities_gpu_path", VSPAERO_GPU::Now() - VgpuTv);\n    }\n'
     '    else {\n       CalculateGammaPerturbationLoopVelocities();\n       VSPAERO_GPU::AddTime("loop_velocities_cpu", VSPAERO_GPU::Now() - VgpuTv);\n    }\n'),
    ('void VSP_SOLVER::CalculateGammaPerturbationLoopVelocities(void)\n{\n',
     GPU_METHODS.lstrip('\n') + '\n/*##############################################################################\n#                                                                              #\n#   CalculateGammaPerturbationLoopVelocities (upstream)                        #\n#                                                                              #\n##############################################################################*/\n\nvoid VSP_SOLVER::CalculateGammaPerturbationLoopVelocities(void)\n{\n'),
    ('    CalculateLoopVelocities();\n    \n    CalculateEdgeVelocities();\n',
     '    double VgpuTc = VSPAERO_GPU::Now();\n    CalculateLoopVelocities();\n    VSPAERO_GPU::AddTime("final_loop_velocities", VSPAERO_GPU::Now() - VgpuTc);\n    \n'
     '    VgpuTc = VSPAERO_GPU::Now();\n    CalculateEdgeVelocities();\n    VSPAERO_GPU::AddTime("final_edge_velocities", VSPAERO_GPU::Now() - VgpuTc);\n'),
    ('    // Surface vortex induced velocities\n\n    MaxLoopTypes = 0;\n    \n    U = V = W = 0.;\n    \n    MaxLoopTypes = 0;\n\n    for ( LoopType = 0 ; LoopType <= MaxLoopTypes ; LoopType++ ) {',
     '    // Surface vortex induced velocities\n\n    MaxLoopTypes = 0;\n    \n    U = V = W = 0.;\n    \n    MaxLoopTypes = 0;\n\n    if ( !VspGpuFinalLoopVelocities() )\n    for ( LoopType = 0 ; LoopType <= MaxLoopTypes ; LoopType++ ) {'),
    ('       // Surface vortex induced velocities\n   \n       MaxLoopTypes = 0;\n  \n       for ( LoopType = 0 ; LoopType <= MaxLoopTypes ; LoopType++ ) {',
     '       // Surface vortex induced velocities\n   \n       MaxLoopTypes = 0;\n  \n       if ( !VspGpuFinalEdgeVelocities() && !VspCpuEdgeVelocitiesOnTheFly() )\n       for ( LoopType = 0 ; LoopType <= MaxLoopTypes ; LoopType++ ) {'),
    ('    // Surface vortex induced velocities\n\n    for ( j = 1 ; j <= NumberOfQuadTrees_ ; j++ ) {',
     '    // Surface vortex induced velocities\n\n    double VgpuTq = VSPAERO_GPU::Now();\n    if ( !VspGpuQuadTreeSurvey() )\n    for ( j = 1 ; j <= NumberOfQuadTrees_ ; j++ ) {'),
    ('    // Calculate pressures\n\n    double gamma, gm1, gm2, gm3, q2, qmax, rho, pinf;',
     '    VSPAERO_GPU::AddTime("quadtree_velocity_survey", VSPAERO_GPU::Now() - VgpuTq);\n\n    // Calculate pressures\n\n    double gamma, gm1, gm2, gm3, q2, qmax, rho, pinf;'),
    ('    LoopType = 0;\n    \n    // Forward loop list\n    \n    FastMatrix_.SizeForwardLoopList(LoopType,MaxInteractionEdges);',
     '    LoopType = 0;\n    \n    if ( VspTryReuseInteractionLists() ) return;\n    \n    FastMatrix_.DeleteForwardEdgeList(LoopType);\n    \n    // Forward loop list\n    \n    FastMatrix_.SizeForwardLoopList(LoopType,MaxInteractionEdges);'),
    ('    if ( CurrentWakeIteration_ == 0 && LoopType == FIXED_LOOPS ) printf("Forward sweep... \\n");\n',
     '    if ( CurrentWakeIteration_ == 0 && LoopType == FIXED_LOOPS ) printf("Forward sweep... \\n");\n\n    double VgpuTs = VSPAERO_GPU::Now();\n'),
    ('    FastMatrix_.MergeForwardList(NumberOfThreads_, MGLevel_, LoopType, VSPGeom_, Mach_, FarAway_);\n',
     '    VSPAERO_GPU::AddTime("lists_forward_sweep", VSPAERO_GPU::Now() - VgpuTs);\n    VgpuTs = VSPAERO_GPU::Now();\n'
     '    FastMatrix_.MergeForwardList(NumberOfThreads_, MGLevel_, LoopType, VSPGeom_, Mach_, FarAway_);\n'
     '    VSPAERO_GPU::AddTime("lists_merge_forward", VSPAERO_GPU::Now() - VgpuTs);\n'),
    ('    FastMatrix_.CreateForwardEdgeList(NumberOfThreads_, MGLevel_, LoopType, VSPGeom_);\n',
     '    if ( VspEdgeListOptMode() && !ImplicitWake_ && !DoAdjointSolve_ && !OptimizationSolve_ ) {\n'
     '       FastMatrix_.DeleteForwardEdgeList(LoopType);\n'
     '       VSPAERO_GPU::AddTime("lists_create_edge_lists", 0.);\n'
     '    } else {\n'
     '       VgpuTs = VSPAERO_GPU::Now();\n'
     '       FastMatrix_.CreateForwardEdgeList(NumberOfThreads_, MGLevel_, LoopType, VSPGeom_);\n'
     '       VSPAERO_GPU::AddTime("lists_create_edge_lists", VSPAERO_GPU::Now() - VgpuTs);\n'
     '    }\n'
     '    gListValid = 1;\n'
     '    VSPAERO_GPU::ListGeneration++;\n'),
    # .adb header: upstream writes each surface name as a fixed 100-byte field from an
    # uninitialized stack buffer, so the bytes after the name differ from run to run (and carry
    # whatever was on the stack). Clear the buffer first; the name itself is unchanged.
    ('       snprintf(DumChar,sizeof(DumChar)*sizeof(char),"%s",VSPGeom().SurfaceNameList(i));\n'
     '       \n'
     '       fwrite(DumChar, c_size, 100, ADBFile_);\n',
     '       memset(DumChar, 0, sizeof(DumChar));  // vspaero-gpu: no stack bytes after the name\n'
     '       snprintf(DumChar,sizeof(DumChar)*sizeof(char),"%s",VSPGeom().SurfaceNameList(i));\n'
     '       \n'
     '       fwrite(DumChar, c_size, 100, ADBFile_);\n'),
])
