"""List-construction speedups and memory reductions for OpenVSP 3.57.1 FastMatrix.C.

usage: apply_list_optimizations.py SOLVER_DIR
Controlled by VSPAERO_EDGE_LIST_OPT (legacy alias: VSPAERO_DIAG_EDGE_LIST_MERGE):
  - In FAST_MATRIX::MergeForwardList:
      (1) O(1) bounding-box early skip when FarAway*(Length + CentroidOffSet) > Dmax;
      (2) Distance-first pre-filter on the 1st child list BEFORE searching the other child
          lists (for FarAway=1000, skips >99.5% of edges with a squared-distance test, while
          keeping the exact Test <= Distance test on surviving candidates -> bit-identical!).
  - In FAST_MATRIX::CreateForwardEdgeList:
      Builds the deduplicated per-edge lists directly in parallel without the 2xE^2
      concatenated intermediate (used when edge lists are required, e.g. implicit wake/adjoint).
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])
p = root / 'FastMatrix.C'
raw = p.read_bytes().decode('latin-1')
crlf = '\r\n' in raw
s = raw.replace('\r\n', '\n')

UNFILLED_DECL = '''
// vspaero-gpu: diagnostic counter for unfilled MergeForwardList slots and opt switch
static long long VgpuUnfilledSlots = 0, VgpuUnfilledLists = 0;

static int VspAeroEdgeListOpt(void)
{
    static const int Mode = [] {
        const char *e = getenv("VSPAERO_EDGE_LIST_OPT");
        if ( !e || !e[0] ) e = getenv("VSPAERO_DIAG_EDGE_LIST_MERGE");
        return e ? atoi(e) : 0;
    }();
    return Mode;
}
'''

BBOX_PREP = '''    NewHits = 0;

    // vspaero-gpu (bit-identical): bounding box of all grid edges (VortexEdge > 0).
    double VgpuBMinX = 1.e30, VgpuBMaxX = -1.e30;
    double VgpuBMinY = 1.e30, VgpuBMaxY = -1.e30;
    double VgpuBMinZ = 1.e30, VgpuBMaxZ = -1.e30;
    const int VgpuOptMerge = VspAeroEdgeListOpt();
    if ( VgpuOptMerge ) {
       for ( int Lv = 0 ; Lv <= MaxLevels ; Lv++ ) {
          int ne = VSPGeom.Grid(Lv).NumberOfEdges();
          for ( int ee = 1 ; ee <= ne ; ee++ ) {
             double ex = VSPGeom.Grid(Lv).EdgeList(ee).Xc();
             double ey = VSPGeom.Grid(Lv).EdgeList(ee).Yc();
             double ez = VSPGeom.Grid(Lv).EdgeList(ee).Zc();
             if ( ex < VgpuBMinX ) VgpuBMinX = ex;
             if ( ex > VgpuBMaxX ) VgpuBMaxX = ex;
             if ( ey < VgpuBMinY ) VgpuBMinY = ey;
             if ( ey > VgpuBMaxY ) VgpuBMaxY = ey;
             if ( ez < VgpuBMinZ ) VgpuBMinZ = ez;
             if ( ez > VgpuBMaxZ ) VgpuBMaxZ = ez;
          }
       }
    }'''

DISTANCE_FIRST_CHECK = '''          CommonEdges = 0;

          int VgpuSkipPositive = 0;
          double VgpuLx = VSPGeom.Grid(Level).LoopList(Loop).Xc();
          double VgpuLy = VSPGeom.Grid(Level).LoopList(Loop).Yc();
          double VgpuLz = VSPGeom.Grid(Level).LoopList(Loop).Zc();
          double VgpuTestLoop = FarAway * ( VSPGeom.Grid(Level).LoopList(Loop).Length() + VSPGeom.Grid(Level).LoopList(Loop).CentroidOffSet() );
          double VgpuSupScale = ( Mach > 1. ) ? (1. / (Mach*Mach - 1.)) : 1.;
          if ( VgpuOptMerge && VSPGeom.Grid(Level).LoopList(Loop).NumberOfFineGridLoops() > 1 ) {
             double dx = MAX(ABS(VgpuLx - VgpuBMinX), ABS(VgpuLx - VgpuBMaxX)) * VgpuSupScale;
             double dy = MAX(ABS(VgpuLy - VgpuBMinY), ABS(VgpuLy - VgpuBMaxY));
             double dz = MAX(ABS(VgpuLz - VgpuBMinZ), ABS(VgpuLz - VgpuBMaxZ));
             double Dmax = sqrt(dx*dx + dy*dy + dz*dz);
             if ( VgpuTestLoop > Dmax * (1. + 1.e-12) + 1.e-12 ) VgpuSkipPositive = 1;
          }

          while ( CommonEdgeList[cpu][1].NextEdge <= CommonEdgeList[cpu][1].NumberOfVortexEdges ) {
   
             VSP_EDGE *VgpuCand = CommonEdgeList[cpu][1].Edge[CommonEdgeList[cpu][1].NextEdge];
             TestEdge = VgpuCand->VortexEdge();
             if ( VgpuSkipPositive && TestEdge > 0 ) break;
             if ( VgpuOptMerge ) {
                double vx = (VgpuCand->Xc() - VgpuLx) * VgpuSupScale;
                double vy =  VgpuCand->Yc() - VgpuLy;
                double vz =  VgpuCand->Zc() - VgpuLz;
                double need = VgpuTestLoop + 0.5 * VgpuCand->Length();
                if ( need > 0. && (vx*vx + vy*vy + vz*vz) < need * need * (1. - 1.e-12) ) {
                   CommonEdgeList[cpu][1].NextEdge++;
                   continue;
                }
             }'''

MERGED = r'''/*##############################################################################
#                                                                              #
#   vspaero-gpu: VspAeroCreateForwardEdgeListMerged                            #
#                                                                              #
#   Builds CreateForwardEdgeList + CleanForwardEdgeList directly in parallel   #
#   without the 2*E^2 concatenated intermediate (bit-identical output).        #
#                                                                              #
##############################################################################*/

static void VspAeroCreateForwardEdgeListMerged(FAST_MATRIX &FM, int NumberOfThreads, int LoopType, VSP_GEOM &VSPGeom)
{
    int MaxInteractionEdges = 0;
    for ( int Level = 1 ; Level <= VSPGeom.NumberOfGridLevels() ; Level++ ) MaxInteractionEdges += VSPGeom.Grid(Level).NumberOfEdges();

    std::vector<int> First(MaxInteractionEdges + 1, 0), Second(MaxInteractionEdges + 1, 0);
    std::vector<int> EdgeOf(MaxInteractionEdges + 1, 0), LevelOf(MaxInteractionEdges + 1, 0);

    for ( int i = 1 ; i <= FM.NumberOfForwardInteractionLoops(LoopType) ; i++ ) {
       int Loop = FM.ForwardInteractionLoopList(LoopType)[i].Loop();
       int Level = FM.ForwardInteractionLoopList(LoopType)[i].Level();
       if ( Level <= 0 || Loop <= 0 ) continue;
       for ( int k = 1 ; k <= VSPGeom.Grid(Level).LoopList(Loop).NumberOfEdges() ; k++ ) {
          int Edge = VSPGeom.Grid(Level).LoopList(Loop).Edge(k);
          int GlobalEdge = VSPGeom.Grid(Level).EdgeList(Edge).VortexEdge();
          if ( First[GlobalEdge] == 0 ) {
             First[GlobalEdge] = i;
             EdgeOf[GlobalEdge] = Edge;
             LevelOf[GlobalEdge] = Level;
          }
          else if ( Second[GlobalEdge] == 0 ) {
             Second[GlobalEdge] = i;
          }
          else {
             printf("How did we get here! An edge should only show up twice! \n");
             fflush(NULL); exit(1);
          }
       }
    }

    std::vector<int> Map(1, 0);
    for ( int g = 1 ; g <= MaxInteractionEdges ; g++ ) if ( First[g] ) Map.push_back(g);
    int NumberOfEdges = (int) Map.size() - 1;
    FM.SizeForwardEdgeList(LoopType, NumberOfEdges);
    std::vector<std::vector<int>> Mark(NumberOfThreads + 1, std::vector<int>(MaxInteractionEdges + 1, 0));

#pragma omp parallel for schedule(dynamic)
    for ( int e = 1 ; e <= NumberOfEdges ; e++ ) {
#ifdef VSPAERO_OPENMP
       int cpu = omp_get_thread_num();
#else
       int cpu = 0;
#endif
       int g = Map[e];
       LOOP_INTERACTION_ENTRY *Part[2];
       Part[0] = &(FM.ForwardInteractionLoopList(LoopType)[First[g]]);
       Part[1] = Second[g] ? &(FM.ForwardInteractionLoopList(LoopType)[Second[g]]) : NULL;

       int Count = 0;
       for ( int p = 0 ; p < 2 && Part[p] ; p++ ) {
          for ( int j = 1 ; j <= Part[p]->NumberOfVortexEdges() ; j++ ) {
             int Id = Part[p]->SurfaceVortexEdgeInteractionList(j)->VortexEdge();
             if ( Mark[cpu][Id] != e ) { Mark[cpu][Id] = e; Count++; }
          }
       }

       LOOP_INTERACTION_ENTRY &Out = FM.ForwardInteractionEdgeList(LoopType)[e];
       Out.Edge() = EdgeOf[g];
       Out.Level() = LevelOf[g];
       Out.SizeEdgeList(Count);

       int m = 0;
       for ( int p = 0 ; p < 2 && Part[p] ; p++ ) {
          for ( int j = 1 ; j <= Part[p]->NumberOfVortexEdges() ; j++ ) {
             int Id = Part[p]->SurfaceVortexEdgeInteractionList(j)->VortexEdge();
             if ( Mark[cpu][Id] == e ) {
                Out.SurfaceVortexEdgeInteractionList()[++m] = Part[p]->SurfaceVortexEdgeInteractionList(j);
                Mark[cpu][Id] = 0;
             }
          }
       }
    }
}

/*##############################################################################
#                                                                              #
#                      FAST_MATRIX CreateForwardEdgeList                       #
#                                                                              #
##############################################################################*/

void FAST_MATRIX::CreateForwardEdgeList(int NumberOfThreads, int MGLevel, int LoopType, VSP_GEOM &VSPGeom)
{
    if ( VspAeroEdgeListOpt() ) {
       VspAeroCreateForwardEdgeListMerged(*this, NumberOfThreads, LoopType, VSPGeom);
       return;
    }
'''

# Patch MergeForwardList only (not MergeAdjointList)
m_start = s.index('void FAST_MATRIX::MergeForwardList(')
m_end = s.index('void FAST_MATRIX::MergeAdjointList(')
mf = s[m_start:m_end]
for old, new in [
    ('    NewHits = 0;\n', BBOX_PREP + '\n'),
    ('          CommonEdges = 0;\n              \n          while ( CommonEdgeList[cpu][1].NextEdge <= CommonEdgeList[cpu][1].NumberOfVortexEdges ) {\n   \n             TestEdge = CommonEdgeList[cpu][1].Edge[CommonEdgeList[cpu][1].NextEdge]->VortexEdge();', DISTANCE_FIRST_CHECK),
]:
    assert mf.count(old) == 1, old[:70]
    mf = mf.replace(old, new)
s = s[:m_start] + mf + s[m_end:]

for old, new in [
    ('#include "FastMatrix.H"\n', '#include "FastMatrix.H"\n#include <vector>\n'),
    ('#include "START_NAME_SPACE.H"\n', '#include "START_NAME_SPACE.H"\n' + UNFILLED_DECL),
    ('                   ForwardInteractionLoopList(LoopType)[j].UseEdgeList(NumberOfEdges, TempEdgeInteractionList);\n',
     '                   if ( k < NumberOfEdges ) {\n'
     '#pragma omp atomic\n'
     '                      VgpuUnfilledSlots += NumberOfEdges - k;\n'
     '#pragma omp atomic\n'
     '                      VgpuUnfilledLists += 1;\n'
     '                   }\n'
     '                   ForwardInteractionLoopList(LoopType)[j].UseEdgeList(NumberOfEdges, TempEdgeInteractionList);\n'),
    ('    ForwardSpeedRatio_ = 1./ForwardSpeedRatio_;\n',
     '    ForwardSpeedRatio_ = 1./ForwardSpeedRatio_;\n\n'
     '    if ( VgpuUnfilledSlots > 0 ) {\n'
     '       printf("VSPAERO_LISTS: MergeForwardList left %lld entries in %lld lists unfilled \\n", VgpuUnfilledSlots, VgpuUnfilledLists);\n'
     '       fflush(NULL);\n'
     '    }\n'
     '    VgpuUnfilledSlots = VgpuUnfilledLists = 0;\n'),
    ('void FAST_MATRIX::CreateForwardEdgeList(int NumberOfThreads, int MGLevel, int LoopType, VSP_GEOM &VSPGeom)\n{\n', MERGED),
]:
    assert s.count(old) == 1, old[:70]
    s = s.replace(old, new)

p.write_bytes((s.replace('\n', '\r\n') if crlf else s).encode('latin-1'))
print('patched', p)
