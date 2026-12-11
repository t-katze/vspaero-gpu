"""Apply the partition-invariant vortex-core fix to OpenVSP 3.57.1 src/vsp_aero/Solver.

usage: apply_core_fix.py SOLVER_DIR
Edits VSP_Edge.C (VSP_EDGE::Fint core modes via VSPAERO_CORE_MODE / VSPAERO_DIAG_CORE_MODE)
and VSP_Solver.C (propagate CoreSizeFactor to wake cores when VSPAERO_APPLY_CORE_SIZE_FACTOR=1
or VSPAERO_DIAG_APPLY_CORE_SIZE_FACTOR=1). Each edit must match exactly once; line endings are kept.
Modes 1-3 change only the forward integral Fint; VSP_Solver.C therefore stops with an error when a
mode other than 0 is combined with an adjoint or optimization solve (their gradient integrals keep
the upstream core).
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def edit(name, pairs):
    p = root / name
    raw = p.read_bytes().decode('latin-1')
    crlf = '\r\n' in raw
    s = raw.replace('\r\n', '\n')
    for old, new in pairs:
        assert s.count(old) == 1, (name, old[:60], s.count(old))
        s = s.replace(old, new)
    p.write_bytes((s.replace('\n', '\r\n') if crlf else s).encode('latin-1'))


edit('VSP_Edge.C', [
    ('#include "VSP_Edge.H"\n', '''#include "VSP_Edge.H"
#include <cstdlib>

// vspaero-gpu: VSPAERO_CORE_MODE (alias: VSPAERO_DIAG_CORE_MODE) selects the vortex core
// treatment in VSP_EDGE::Fint: 0 upstream, 1 partition-invariant cut-off, 2 smooth core, 3 none.
static int VSPAERO_DiagCoreMode(void)
{
    static const int Mode = [] {
        const char *e = std::getenv("VSPAERO_CORE_MODE");
        if ( !e || !e[0] ) e = std::getenv("VSPAERO_DIAG_CORE_MODE");
        int m = e ? std::atoi(e) : 0;
        return ( m >= 0 && m <= 3 ) ? m : 0;
    }();
    return Mode;
}
'''),
    ('''    R = a + b*s + c*s*s;

    if ( !IsWakeEdge_ && ( ABS(d) <= Tolerance_2_*Length_*Length_ || R < Tolerance_1_*Length_ ) ) return 0.;
    
    if ( ABS(d) <= CoreWidth_*CoreWidth_ || R < CoreWidth_ ) return 0.;

    Denom = d * sqrt(R);

    return 2.*(2.*c*s + b)*Denom/(Denom*Denom);''', '''    R = a + b*s + c*s*s;

    if ( !IsWakeEdge_ && ( ABS(d) <= Tolerance_2_*Length_*Length_ || R < Tolerance_1_*Length_ ) ) return 0.;

    // vspaero-gpu: d = 4 h^2 c, h = (Prandtl-Glauert) perpendicular distance from the vortex line.
    double Factor = 1.;

    switch ( VSPAERO_DiagCoreMode() ) {

       case 1:  // cut-off at h <= CoreWidth: invariant under collinear segment subdivision
          if ( ABS(d) <= 4.*c*CoreWidth_*CoreWidth_ || R < CoreWidth_*CoreWidth_ ) return 0.;
          break;

       case 2:  // smooth core h^2/(h^2+CoreWidth^2): partition-invariant and additive
          if ( d == 0. || R <= 0. ) return 0.;
          if ( CoreWidth_ > 0. ) { double h2 = ABS(d)/(4.*c); Factor = h2/(h2 + CoreWidth_*CoreWidth_); }
          break;

       case 3:  // no core, only the on-line guard
          if ( d == 0. || R <= 0. ) return 0.;
          break;

       default: // upstream: excludes h <= CoreWidth/(2 L), which depends on segment length L
          if ( ABS(d) <= CoreWidth_*CoreWidth_ || R < CoreWidth_ ) return 0.;

    }

    Denom = d * sqrt(R);

    return Factor*2.*(2.*c*s + b)*Denom/(Denom*Denom);''')
])

edit('VSP_Solver.C', [
    ('''void VSP_SOLVER::UpdateVortexCoreWidths(int Level, int UpdateType)
{

    int i, j, k, Loop;
''', '''void VSP_SOLVER::UpdateVortexCoreWidths(int Level, int UpdateType)
{

    int i, j, k, Loop;

    // vspaero-gpu: propagate CoreSizeFactor to wake cores when VSPAERO_APPLY_CORE_SIZE_FACTOR=1
    // (or legacy VSPAERO_DIAG_APPLY_CORE_SIZE_FACTOR=1), and log the active widths once.
    static const bool DiagApply = [] {
        const char *e = getenv("VSPAERO_APPLY_CORE_SIZE_FACTOR");
        if ( !e || !e[0] ) e = getenv("VSPAERO_DIAG_APPLY_CORE_SIZE_FACTOR");
        return e && atoi(e) == 1;
    }();
    double DiagCoreFactor = DiagApply ? CoreSizeFactor_ : 1.;
    static bool DiagLogged = false;

    // vspaero-gpu: modes 1-3 change only VSP_EDGE::Fint (forward model). The adjoint/gradient
    // integrals (GradientFint, Gint, GradientGint) keep the upstream core, so the gradients would
    // not belong to the forward model. Refuse that combination instead of returning them.
    static const int DiagCoreModeUsed = [] {
        const char *e = getenv("VSPAERO_CORE_MODE");
        if ( !e || !e[0] ) e = getenv("VSPAERO_DIAG_CORE_MODE");
        int m = e ? atoi(e) : 0;
        return ( m >= 0 && m <= 3 ) ? m : 0;
    }();
    if ( DiagCoreModeUsed != 0 && ( DoAdjointSolve_ || OptimizationSolve_ ) ) {
       printf("vspaero-gpu: VSPAERO_CORE_MODE=%d changes only the forward vortex-core model; the adjoint and gradient terms still use the upstream core. Use VSPAERO_CORE_MODE=0 for adjoint or optimization runs. %c", DiagCoreModeUsed, 10);
       fflush(NULL);
       exit(1);
    }

    if ( !DiagLogged && Level == MGLevel_ ) {
       DiagLogged = true;
       const char *e = getenv("VSPAERO_CORE_MODE");
       if ( !e || !e[0] ) e = getenv("VSPAERO_DIAG_CORE_MODE");
       printf("VSPAERO_DIAG core mode=%s apply_core_size_factor=%d factor=%f %c", e ? e : "0", DiagApply ? 1 : 0, DiagCoreFactor, 10);
       for ( k = 1 ; k <= VSPGeom().NumberOfVortexSheets() ; k++ ) {
          printf("VSPAERO_DIAG sheet %d wake core width used %f (sheet %f) %c", k, VSPGeom().VortexSheet(k).CoreWidth() * DiagCoreFactor, VSPGeom().VortexSheet(k).CoreWidth(), 10);
       }
       fflush(NULL);
    }
'''),
    ('''                VSPGeom().Grid(Level).LoopList(Loop).CoreWidth() = VSPGeom().VortexSheet(k).CoreWidth();''',
     '''                VSPGeom().Grid(Level).LoopList(Loop).CoreWidth() = VSPGeom().VortexSheet(k).CoreWidth() * DiagCoreFactor;''')
])
print('patched', root)
