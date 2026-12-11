// vspaero-gpu: GPU acceleration and memory-optimized solver module for OpenVSP VSPAERO.
// Derived from OpenVSP 3.57.1 (NASA Open Source Agreement v1.3). See GpuMatvec.H.

#include "GpuMatvec.H"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#include <process.h>
// Search only the application directory and System32 (never the current working directory or
// PATH), so a DLL with the same name placed in a case directory is never loaded.
#ifndef LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR
#define LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR 0x00000100
#endif
#ifndef LOAD_LIBRARY_SEARCH_APPLICATION_DIR
#define LOAD_LIBRARY_SEARCH_APPLICATION_DIR 0x00000200
#endif
#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif
#define VGPU_LOAD(name) ((void *)LoadLibraryExA(name, NULL, LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32))
#define VGPU_SYM(lib, name) ((void *)GetProcAddress((HMODULE)(lib), name))
#else
#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#define VGPU_LOAD(name) dlopen(name, RTLD_NOW)
#define VGPU_SYM(lib, name) dlsym(lib, name)
#endif

namespace VSPAERO_GPU {

int ListGeneration = 0;

static int EnvInt2(const char *Primary, const char *Legacy)
{
    const char *e = getenv(Primary);
    if ( !e || !e[0] ) e = getenv(Legacy);
    return e ? atoi(e) : 0;
}

int Mode(void)   { static const int m = EnvInt2("VSPAERO_GPU_MODE", "VSPAERO_DIAG_GPU"); return ( m >= 1 && m <= 4 ) ? m : 0; }
int CoreMode(void)
{
#ifdef VSPAERO_NO_CORE_FIX
    return 0;
#else
    static const int c = EnvInt2("VSPAERO_CORE_MODE", "VSPAERO_DIAG_CORE_MODE");
    return ( c >= 0 && c <= 3 ) ? c : 0;
#endif
}
int Check(void)  { static const int c = EnvInt2("VSPAERO_GPU_CHECK", "VSPAERO_DIAG_GPU_CHECK"); return c; }
int Timing(void) { static const int t = EnvInt2("VSPAERO_TIMING", "VSPAERO_DIAG_TIMING"); return t; }

double Now(void)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::map<std::string, std::pair<double, long long>> &Timers(void)
{
    static std::map<std::string, std::pair<double, long long>> t;
    return t;
}

static void PrintTimers(void)
{
    if ( Timers().empty() ) return;
    printf("VSPAERO_TIMING phase seconds calls\n");
    for ( auto &t : Timers() ) printf("VSPAERO_TIMING %-34s %12.3f %8lld\n", t.first.c_str(), t.second.first, t.second.second);
    fflush(NULL);
}

void AddTime(const char *Name, double Seconds)
{
    if ( !Timing() && !Mode() ) return;
    auto &Map = Timers();
    static bool Registered = false;
    if ( !Registered ) { Registered = true; atexit(PrintTimers); }
    auto &t = Map[Name];
    t.first += Seconds;
    t.second++;
}

static uint64_t HashBytes(const void *Data, size_t Len, uint64_t Seed = 14695981039346656037ULL)
{
    const unsigned char *p = (const unsigned char *)Data;
    uint64_t h = Seed;
    for ( size_t i = 0; i < Len; i++ ) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// ----------------------------------------------------------------------------------------------
// Minimal CUDA driver API and NVRTC declarations (zero toolkit build dependency)

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;
typedef void *nvrtcProgram;
typedef int nvrtcResult;

static CUresult (*cuInit)(unsigned);
static CUresult (*cuDeviceGet)(CUdevice *, int);
static CUresult (*cuDeviceGetName)(char *, int, CUdevice);
static CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
static CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
static CUresult (*cuCtxSetCurrent)(CUcontext);
static CUresult (*cuCtxSynchronize)(void);
static CUresult (*cuModuleLoadData)(CUmodule *, const void *);
static CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
static CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
static CUresult (*cuMemFree)(CUdeviceptr);
static CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
static CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
static CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
static CUresult (*cuMemGetInfo)(size_t *, size_t *);
static CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
static CUresult (*cuGetErrorString)(CUresult, const char **);
static CUresult (*cuDriverGetVersion)(int *);

static nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
static nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char *const *);
static nvrtcResult (*nvrtcGetCUBINSize)(nvrtcProgram, size_t *);
static nvrtcResult (*nvrtcGetCUBIN)(nvrtcProgram, char *);
static nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t *);
static nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char *);
static nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram *);
static nvrtcResult (*nvrtcVersion)(int *, int *);

static bool Failed = false;
static int CachedL2Bytes = 2 * 1024 * 1024;

// Test hook, not for production runs: VSPAERO_GPU_TEST_FAIL=<operation>:<n> makes the n-th call of
// <operation> fail as if a CUDA call had failed (the GPU is then disabled for the rest of the run,
// exactly as after a real error), so the CPU fallback paths can be tested. Operations: matvec,
// loop_chunk, edge_chunk, all_loop, all_edge, dense_build, dense_apply.
static bool TestFail(const char *Operation)
{
    static bool Parsed = false;
    static std::string Name;
    static long long Target = 0;
    static std::map<std::string, long long> Counts;
    if ( !Parsed ) {
        Parsed = true;
        const char *e = getenv("VSPAERO_GPU_TEST_FAIL");
        if ( e && e[0] ) {
            std::string s(e);
            size_t c = s.find(':');
            Name = s.substr(0, c);
            Target = ( c == std::string::npos ) ? 1 : atoll(s.c_str() + c + 1);
        }
    }
    if ( Target < 1 || Name != Operation ) return false;
    if ( ++Counts[Name] != Target ) return false;
    printf("VSPAERO_GPU test: injected failure in %s call %lld\n", Operation, Target);
    fflush(NULL);
    Failed = true;
    return true;
}

static bool Ok(CUresult r, const char *What)
{
    if ( r == 0 ) return true;
    const char *s = "?";
    if ( cuGetErrorString ) cuGetErrorString(r, &s);
    printf("VSPAERO_GPU error %d (%s) in %s\n", r, s, What);
    fflush(NULL);
    Failed = true;
    return false;
}

template <class F> static bool Bind(void *Lib, F &Fn, const char *Name)
{
    Fn = (F)VGPU_SYM(Lib, Name);
    if ( !Fn ) printf("VSPAERO_GPU missing symbol %s\n", Name);
    return Fn != 0;
}

// ----------------------------------------------------------------------------------------------
// CUDA Kernels
//   Exact module (--fmad=false): same operation order as upstream VSP_EDGE::BoundVortex/Fint
//     (core modes 0..3 selected at compile time with -DVSPAERO_CORE_MODE).
//   Fast module  (--fmad=true):  FP64 vector form with precomputed edge constants, L2-aware
//     active-slot dense matrix assembly, Shared-Memory tiled FullMG kernels, and double2 DGEMV.

static const char *KernelSource = R"CUDA(
#define VGPU_PI 3.141592

__device__ __forceinline__ double vabs(double a) { return a > 0. ? a : -a; }

__device__ __forceinline__ double warp_reduce_sum(double v)
{
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

// EdgeExact layout (16 doubles/slot, --fmad=false):
//   0:X1 1:Y1 2:Z1 3:uu 4:vv 5:ww 6:L 7:Beta2 8:u 9:v 10:w 11:c_unit 12:c_final 13:L4 14:CW 15:two_pi_kappa
extern "C" __global__ void prep_edges_exact(int ns, const double * __restrict__ S, double * __restrict__ Ex)
{
    int e = blockIdx.x*blockDim.x + threadIdx.x;
    if ( e >= ns ) return;
    double X1 = S[e], Y1 = S[ns+e], Z1 = S[2*ns+e];
    double uu = S[3*ns+e], vv = S[4*ns+e], ww = S[5*ns+e];
    double L = S[6*ns+e], KT = S[7*ns+e], CW = S[8*ns+e], Mach = S[9*ns+e], Kappa = S[10*ns+e];
    double Beta2 = 1. - (KT*Mach)*(KT*Mach);
    double u = uu/L, v = vv/L, w = ww/L;
    double c_unit = u*u + Beta2*( v*v + w*w );
    double L2 = L*L;
    double c_final = c_unit * L2;
    double L4 = L*L*L*L;
    double two_pi_kappa = 2.*VGPU_PI*Kappa;
    double *o = Ex + (size_t)e * 16;
    o[0] = X1; o[1] = Y1; o[2] = Z1;
    o[3] = uu; o[4] = vv; o[5] = ww;
    o[6] = L;  o[7] = Beta2;
    o[8] = u;  o[9] = v;  o[10] = w;
    o[11] = c_unit; o[12] = c_final; o[13] = L4;
    o[14] = CW; o[15] = two_pi_kappa;
}

// EdgeFast layout (16 doubles/slot, --fmad=true):
//   0:X1 1:Y1 2:Z1 3:beta 4:uu 5:vv 6:ww 7:uy 8:uz 9:cw_param 10:cg_unit 11:tol1_L 12:tol2_L2_4 13:r_core_cut 14..15:0
extern "C" __global__ void prep_edges_fast(int ns, const double * __restrict__ S,
                                           double Tol1, double Tol2, double * __restrict__ Ef)
{
    int e = blockIdx.x*blockDim.x + threadIdx.x;
    if ( e >= ns ) return;
    double X1 = S[e], Y1 = S[ns+e], Z1 = S[2*ns+e];
    double uu = S[3*ns+e], vv = S[4*ns+e], ww = S[5*ns+e];
    double L = S[6*ns+e], KT = S[7*ns+e], CW = S[8*ns+e], Mach = S[9*ns+e], Kappa = S[10*ns+e];
    double Beta2 = 1. - (KT*Mach)*(KT*Mach);
    double beta = ( Beta2 > 0. ) ? sqrt(Beta2) : 0.;
    double uy = beta*vv, uz = beta*ww;
    double UU = uu*uu + uy*uy + uz*uz;
#if VSPAERO_CORE_MODE == 2
    double cw_param = ( CW > 0. ) ? (CW*CW*UU) : 0.;
    double r_cut = 0.;
#elif VSPAERO_CORE_MODE == 1
    double cw_param = ( CW > 0. ) ? (CW*CW*UU) : 0.;
    double r_cut = ( CW > 0. ) ? (CW*CW) : 0.;
#elif VSPAERO_CORE_MODE == 3
    double cw_param = 0.;
    double r_cut = 0.;
#else // VSPAERO_CORE_MODE == 0 (unmodified upstream OpenVSP: |4X| <= CW^2 || R < CW)
    double cw_param = 0.25*CW*CW;
    double r_cut = CW;
#endif
    double cg_unit = ( Kappa != 0. ) ? (Beta2 / (2.*VGPU_PI*Kappa)) : 0.;
    double *o = Ef + (size_t)e * 16;
    o[0] = X1; o[1] = Y1; o[2] = Z1; o[3] = beta;
    o[4] = uu; o[5] = vv; o[6] = ww; o[7] = uy;
    o[8] = uz; o[9] = cw_param; o[10] = cg_unit; o[11] = Tol1*L;
    o[12] = 0.25*Tol2*L*L; o[13] = r_cut; o[14] = 0.; o[15] = 0.;
}

// Compact active edges into a dense 0..na-1 table for L2-friendly dense matrix assembly.
extern "C" __global__ void gather_active_edges(int na, const int * __restrict__ active_to_slot,
    const double * __restrict__ EfAll, const int * __restrict__ FAll,
    double * __restrict__ EfAct, int * __restrict__ FAct)
{
    int a = blockIdx.x*blockDim.x + threadIdx.x;
    if ( a >= na ) return;
    int s = active_to_slot[a];
    const double *src = EfAll + (size_t)s * 16;
    double *dst = EfAct + (size_t)a * 16;
    for ( int k = 0; k < 16; k++ ) dst[k] = src[k];
    FAct[a] = FAll[s];
}

__device__ __forceinline__ double fint_exact(double a, double b, double c, double d, double s,
                                             double L, double CW, int wake, double Tol1, double Tol2)
{
    double R = a + b*s + c*s*s;
    if ( !wake && ( vabs(d) <= Tol2*L*L || R < Tol1*L ) ) return 0.;
#if VSPAERO_CORE_MODE == 1
    if ( vabs(d) <= 4.*c*CW*CW || R < CW*CW ) return 0.;
    double Denom = d * sqrt(R);
    return 2.*(2.*c*s + b)*Denom/(Denom*Denom);
#elif VSPAERO_CORE_MODE == 2
    double Factor = 1.;
    if ( d == 0. || R <= 0. ) return 0.;
    if ( CW > 0. ) { double h2 = vabs(d)/(4.*c); Factor = h2/(h2 + CW*CW); }
    double Denom = d * sqrt(R);
    return Factor*2.*(2.*c*s + b)*Denom/(Denom*Denom);
#elif VSPAERO_CORE_MODE == 3
    if ( d == 0. || R <= 0. ) return 0.;
    double Denom = d * sqrt(R);
    return 2.*(2.*c*s + b)*Denom/(Denom*Denom);
#else // VSPAERO_CORE_MODE == 0 (unmodified upstream OpenVSP)
    if ( vabs(d) <= CW*CW || R < CW ) return 0.;
    double Denom = d * sqrt(R);
    return 2.*(2.*c*s + b)*Denom/(Denom*Denom);
#endif
}

__device__ __forceinline__ void bound_exact_cached(const double * __restrict__ Ex, const double * __restrict__ Gam,
    int e, int fl, double px, double py, double pz, double Tol1, double Tol2,
    double &q0, double &q1, double &q2)
{
    double G = Gam[e];
    if ( G == 0. || ( fl & 2 ) ) { q0 = q1 = q2 = 0.; return; }
    const double *p = Ex + (size_t)e * 16;
    double X1 = p[0], Y1 = p[1], Z1 = p[2];
    double uu = p[3], vv = p[4], ww = p[5];
    double L = p[6], Beta2 = p[7];
    double u = p[8], v = p[9], w = p[10];
    double c_unit = p[11], c = p[12], L4 = p[13], CW = p[14], two_pi_kappa = p[15];
    double dx = X1 - px, dy = Y1 - py, dz = Z1 - pz;
    dx /= L; dy /= L; dz /= L;
    double a = dx*dx + Beta2*( dy*dy + dz*dz );
    double b = 2.*( u*dx + Beta2*( v*dy + w*dz ) );
    double d = 4.*a*c_unit - b*b;
    double L2 = L*L;
    a *= L2; b *= L2; d *= L4;
    dx *= L; dy *= L; dz *= L;
    double CG = G * Beta2 / two_pi_kappa;
    int wake = fl & 1;
    double F1 = fint_exact(a, b, c, d, 0., L, CW, wake, Tol1, Tol2);
    double F2 = fint_exact(a, b, c, d, 1., L, CW, wake, Tol1, Tol2);
    double F = F2 - F1;
    double U2 =  vv *     dz * F;
    double U4 =     -ww * dy * F;
    q0 = -CG*(U2 + U4);
    double V2 =  uu *     dz * F;
    double V4 =     -ww * dx * F;
    q1 =  CG*(V2 + V4);
    double W2 =  uu *     dy * F;
    double W4 =     -vv * dx * F;
    q2 = -CG*(W2 + W4);
    if ( fl & 4 ) q1 = 0.;
}

extern "C" __global__ void loopvel_exact_cached(int n, const long long * __restrict__ rowptr, const int * __restrict__ col,
    const double * __restrict__ tgt, const int * __restrict__ active,
    const double * __restrict__ Ex, const double * __restrict__ Gam, const int * __restrict__ F,
    double Tol1, double Tol2, int sym, double * __restrict__ out)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if ( i >= n ) return;
    double su = 0., sv = 0., sw = 0.;
    if ( active[i] ) {
        double px = tgt[3*i], py = tgt[3*i+1], pz = tgt[3*i+2];
        for ( long long k = rowptr[i]; k < rowptr[i+1]; k++ ) {
            int e = col[k], fl = F[e];
            double q0, q1, q2;
            bound_exact_cached(Ex, Gam, e, fl, px, py, pz, Tol1, Tol2, q0, q1, q2);
            su += q0; sv += q1; sw += q2;
            if ( sym ) {
                bound_exact_cached(Ex, Gam, e, fl, px, -py, pz, Tol1, Tol2, q0, q1, q2);
                q1 *= -1.;
                su += q0; sv += q1; sw += q2;
            }
        }
    }
    out[3*i] = su; out[3*i+1] = sv; out[3*i+2] = sw;
}

extern "C" __global__ void edgevel_exact_cached(int n, const long long * __restrict__ rowptr, const int * __restrict__ col,
    const double * __restrict__ tgt, const double * __restrict__ Ex, const double * __restrict__ Gam,
    const int * __restrict__ F, double Tol1, double Tol2, int sym, double * __restrict__ out6)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if ( i >= n ) return;
    double su = 0., sv = 0., sw = 0., suw = 0., svw = 0., sww = 0.;
    double px = tgt[3*i], py = tgt[3*i+1], pz = tgt[3*i+2];
    for ( long long k = rowptr[i]; k < rowptr[i+1]; k++ ) {
        int e = col[k], fl = F[e];
        double q0, q1, q2, du = 0., dv = 0., dw = 0.;
        bound_exact_cached(Ex, Gam, e, fl, px, py, pz, Tol1, Tol2, q0, q1, q2);
        du += q0; dv += q1; dw += q2;
        if ( sym ) {
            bound_exact_cached(Ex, Gam, e, fl, px, -py, pz, Tol1, Tol2, q0, q1, q2);
            q1 *= -1.;
            du += q0; dv += q1; dw += q2;
        }
        su += du; sv += dv; sw += dw;
        if ( fl & 8 ) { suw += du; svw += dv; sww += dw; }
    }
    out6[6*i] = su; out6[6*i+1] = sv; out6[6*i+2] = sw;
    out6[6*i+3] = suw; out6[6*i+4] = svw; out6[6*i+5] = sww;
}

// Fast FP64 vector form from precomputed registers (unit circulation).
__device__ __forceinline__ void bound_fast_unit_regs(
    double ex1, double ey1, double ez1, double beta,
    double uu, double vv, double ww, double uy, double uz,
    double cw_param, double cg_unit, double tol1_L, double tol2_L2_4, double r_core_cut, int fl,
    double px, double py, double pz, double &q0, double &q1, double &q2)
{
    double X1 = ex1 - px, Y1 = ey1 - py, Z1 = ez1 - pz;
    double ry = beta*Y1, rz = beta*Z1;
    double cx = ry*uz - rz*uy;
    double cy = rz*uu - X1*uz;
    double cz = X1*uy - ry*uu;
    double X = cx*cx + cy*cy + cz*cz;
    int wake = fl & 1;
#if VSPAERO_CORE_MODE == 0 || VSPAERO_CORE_MODE == 1
    if ( X == 0. || X <= cw_param || ( !wake && X <= tol2_L2_4 ) ) { q0 = q1 = q2 = 0.; return; }
    double R1 = X1*X1 + ry*ry + rz*rz;
    double sx = X1 + uu, sy = ry + uy, sz = rz + uz;
    double R2 = sx*sx + sy*sy + sz*sz;
    double rcut = wake ? r_core_cut : ( ( tol1_L > r_core_cut ) ? tol1_L : r_core_cut );
    double t1 = ( R1 > 0. && !( R1 < rcut ) ) ? ( uu*X1 + uy*ry + uz*rz ) * rsqrt(R1) : 0.;
    double t2 = ( R2 > 0. && !( R2 < rcut ) ) ? ( uu*sx + uy*sy + uz*sz ) * rsqrt(R2) : 0.;
    double s = -cg_unit * ( t2 - t1 ) / X;
#elif VSPAERO_CORE_MODE == 3
    if ( X == 0. || ( !wake && X <= tol2_L2_4 ) ) { q0 = q1 = q2 = 0.; return; }
    double R1 = X1*X1 + ry*ry + rz*rz;
    double sx = X1 + uu, sy = ry + uy, sz = rz + uz;
    double R2 = sx*sx + sy*sy + sz*sz;
    double t1 = ( R1 > 0. && ( wake || !( R1 < tol1_L ) ) ) ? ( uu*X1 + uy*ry + uz*rz ) * rsqrt(R1) : 0.;
    double t2 = ( R2 > 0. && ( wake || !( R2 < tol1_L ) ) ) ? ( uu*sx + uy*sy + uz*sz ) * rsqrt(R2) : 0.;
    double s = -cg_unit * ( t2 - t1 ) / X;
#else // VSPAERO_CORE_MODE == 2 (smooth core h^2 / (h^2 + r_c^2))
    if ( X == 0. || ( !wake && X <= tol2_L2_4 ) ) { q0 = q1 = q2 = 0.; return; }
    double R1 = X1*X1 + ry*ry + rz*rz;
    double sx = X1 + uu, sy = ry + uy, sz = rz + uz;
    double R2 = sx*sx + sy*sy + sz*sz;
    double t1 = ( R1 > 0. && ( wake || !( R1 < tol1_L ) ) ) ? ( uu*X1 + uy*ry + uz*rz ) * rsqrt(R1) : 0.;
    double t2 = ( R2 > 0. && ( wake || !( R2 < tol1_L ) ) ) ? ( uu*sx + uy*sy + uz*sz ) * rsqrt(R2) : 0.;
    double s = -cg_unit * ( t2 - t1 ) / ( X + cw_param );
#endif
    q0 = s*( vv*Z1 - ww*Y1 );
    q1 = s*( ww*X1 - uu*Z1 );
    q2 = s*( uu*Y1 - vv*X1 );
    if ( fl & 4 ) q1 = 0.;
}

__device__ __forceinline__ void bound_fast_unit(const double * __restrict__ Ef, int e, int fl,
    double px, double py, double pz, double &q0, double &q1, double &q2)
{
    if ( fl & 2 ) { q0 = q1 = q2 = 0.; return; }
    const double *p = Ef + (size_t)e * 16;
    bound_fast_unit_regs(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
                         p[9], p[10], p[11], p[12], p[13], fl, px, py, pz, q0, q1, q2);
}

// General CSR FP64 vector form (matrix-free mode 2 and non-FullMG chunks).
extern "C" __global__ void loopvel_fast_cached(int n, const long long * __restrict__ rowptr, const int * __restrict__ col,
    const double * __restrict__ tgt, const int * __restrict__ active,
    const double * __restrict__ Ef, const double * __restrict__ Gam, const int * __restrict__ F,
    int sym, double * __restrict__ out)
{
    __shared__ double red[3][8];
    int i = blockIdx.x;
    double su = 0., sv = 0., sw = 0.;
    if ( i < n && active[i] ) {
        double px = tgt[3*i], py = tgt[3*i+1], pz = tgt[3*i+2];
        for ( long long k = rowptr[i] + threadIdx.x; k < rowptr[i+1]; k += blockDim.x ) {
            int e = col[k];
            double G = Gam[e];
            if ( G == 0. ) continue;
            int fl = F[e];
            double q0, q1, q2;
            bound_fast_unit(Ef, e, fl, px, py, pz, q0, q1, q2);
            su = fma(G, q0, su); sv = fma(G, q1, sv); sw = fma(G, q2, sw);
            if ( sym ) {
                bound_fast_unit(Ef, e, fl, px, -py, pz, q0, q1, q2);
                su = fma(G, q0, su); sv = fma(-G, q1, sv); sw = fma(G, q2, sw);
            }
        }
    }
    su = warp_reduce_sum(su); sv = warp_reduce_sum(sv); sw = warp_reduce_sum(sw);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if ( lane == 0 ) { red[0][warp] = su; red[1][warp] = sv; red[2][warp] = sw; }
    __syncthreads();
    if ( warp == 0 ) {
        su = warp_reduce_sum(( lane < 8 ) ? red[0][lane] : 0.);
        sv = warp_reduce_sum(( lane < 8 ) ? red[1][lane] : 0.);
        sw = warp_reduce_sum(( lane < 8 ) ? red[2][lane] : 0.);
        if ( lane == 0 && i < n ) { out[3*i] = su; out[3*i+1] = sv; out[3*i+2] = sw; }
    }
}

extern "C" __global__ void edgevel_fast_cached(int n, const long long * __restrict__ rowptr, const int * __restrict__ col,
    const double * __restrict__ tgt, const double * __restrict__ Ef, const double * __restrict__ Gam,
    const int * __restrict__ F, int sym, double * __restrict__ out6)
{
    __shared__ double red[6][8];
    int i = blockIdx.x;
    double su = 0., sv = 0., sw = 0., suw = 0., svw = 0., sww = 0.;
    if ( i < n ) {
        double px = tgt[3*i], py = tgt[3*i+1], pz = tgt[3*i+2];
        for ( long long k = rowptr[i] + threadIdx.x; k < rowptr[i+1]; k += blockDim.x ) {
            int e = col[k];
            double G = Gam[e];
            if ( G == 0. ) continue;
            int fl = F[e];
            double q0, q1, q2;
            bound_fast_unit(Ef, e, fl, px, py, pz, q0, q1, q2);
            double du = G*q0, dv = G*q1, dw = G*q2;
            if ( sym ) {
                bound_fast_unit(Ef, e, fl, px, -py, pz, q0, q1, q2);
                du = fma(G, q0, du); dv = fma(-G, q1, dv); dw = fma(G, q2, dw);
            }
            su += du; sv += dv; sw += dw;
            if ( fl & 8 ) { suw += du; svw += dv; sww += dw; }
        }
    }
    su = warp_reduce_sum(su); sv = warp_reduce_sum(sv); sw = warp_reduce_sum(sw);
    suw = warp_reduce_sum(suw); svw = warp_reduce_sum(svw); sww = warp_reduce_sum(sww);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if ( lane == 0 ) {
        red[0][warp] = su; red[1][warp] = sv; red[2][warp] = sw;
        red[3][warp] = suw; red[4][warp] = svw; red[5][warp] = sww;
    }
    __syncthreads();
    if ( warp == 0 ) {
        double v[6];
        for ( int c = 0; c < 6; c++ ) v[c] = warp_reduce_sum(( lane < 8 ) ? red[c][lane] : 0.);
        if ( lane == 0 && i < n ) for ( int c = 0; c < 6; c++ ) out6[6*i + c] = v[c];
    }
}

// ----------------------------------------------------------------------------------------------
// Shared-Memory tiled direct evaluations over all contiguous MGLevel edges [slot_begin .. +num_edges).
// Zero CSR transfer, 1/128 global memory edge reads! Used for final_loop, final_edge, and QuadTree survey.

extern "C" __global__ void eval_all_edges_loop_f64(int n_pts, const double * __restrict__ tgt,
    const double * __restrict__ Ef, const double * __restrict__ Gam, const int * __restrict__ F,
    int slot_begin, int num_edges, int sym, double * __restrict__ out3)
{
    __shared__ double sE[128][15];
    __shared__ int sF[128];
    int i = blockIdx.x * 128 + threadIdx.x;
    double px = 0., py = 0., pz = 0.;
    if ( i < n_pts ) { px = tgt[3*i]; py = tgt[3*i+1]; pz = tgt[3*i+2]; }
    double su = 0., sv = 0., sw = 0.;
    for ( int base = 0; base < num_edges; base += 128 ) {
        int tile = num_edges - base;
        if ( tile > 128 ) tile = 128;
        if ( threadIdx.x < tile ) {
            int s = slot_begin + base + threadIdx.x;
            const double *p = Ef + (size_t)s * 16;
            for ( int k = 0; k < 14; k++ ) sE[threadIdx.x][k] = p[k];
            sE[threadIdx.x][14] = Gam[s];
            sF[threadIdx.x] = F[s];
        }
        __syncthreads();
        if ( i < n_pts ) {
            for ( int k = 0; k < tile; k++ ) {
                double G = sE[k][14];
                int fl = sF[k];
                if ( G == 0. || ( fl & 2 ) ) continue;
                double q0, q1, q2;
                bound_fast_unit_regs(sE[k][0], sE[k][1], sE[k][2], sE[k][3],
                                     sE[k][4], sE[k][5], sE[k][6], sE[k][7], sE[k][8],
                                     sE[k][9], sE[k][10], sE[k][11], sE[k][12], sE[k][13], fl,
                                     px, py, pz, q0, q1, q2);
                su = fma(G, q0, su); sv = fma(G, q1, sv); sw = fma(G, q2, sw);
                if ( sym ) {
                    bound_fast_unit_regs(sE[k][0], sE[k][1], sE[k][2], sE[k][3],
                                         sE[k][4], sE[k][5], sE[k][6], sE[k][7], sE[k][8],
                                         sE[k][9], sE[k][10], sE[k][11], sE[k][12], sE[k][13], fl,
                                         px, -py, pz, q0, q1, q2);
                    su = fma(G, q0, su); sv = fma(-G, q1, sv); sw = fma(G, q2, sw);
                }
            }
        }
        __syncthreads();
    }
    if ( i < n_pts ) { out3[3*i] = su; out3[3*i+1] = sv; out3[3*i+2] = sw; }
}

extern "C" __global__ void eval_all_edges_edge_f64(int n_pts, const double * __restrict__ tgt,
    const double * __restrict__ Ef, const double * __restrict__ Gam, const int * __restrict__ F,
    int slot_begin, int num_edges, int sym, double * __restrict__ out6)
{
    __shared__ double sE[128][15];
    __shared__ int sF[128];
    int i = blockIdx.x * 128 + threadIdx.x;
    double px = 0., py = 0., pz = 0.;
    if ( i < n_pts ) { px = tgt[3*i]; py = tgt[3*i+1]; pz = tgt[3*i+2]; }
    double su = 0., sv = 0., sw = 0., suw = 0., svw = 0., sww = 0.;
    for ( int base = 0; base < num_edges; base += 128 ) {
        int tile = num_edges - base;
        if ( tile > 128 ) tile = 128;
        if ( threadIdx.x < tile ) {
            int s = slot_begin + base + threadIdx.x;
            const double *p = Ef + (size_t)s * 16;
            for ( int k = 0; k < 14; k++ ) sE[threadIdx.x][k] = p[k];
            sE[threadIdx.x][14] = Gam[s];
            sF[threadIdx.x] = F[s];
        }
        __syncthreads();
        if ( i < n_pts ) {
            for ( int k = 0; k < tile; k++ ) {
                double G = sE[k][14];
                int fl = sF[k];
                if ( G == 0. || ( fl & 2 ) ) continue;
                double q0, q1, q2;
                bound_fast_unit_regs(sE[k][0], sE[k][1], sE[k][2], sE[k][3],
                                     sE[k][4], sE[k][5], sE[k][6], sE[k][7], sE[k][8],
                                     sE[k][9], sE[k][10], sE[k][11], sE[k][12], sE[k][13], fl,
                                     px, py, pz, q0, q1, q2);
                double du = G*q0, dv = G*q1, dw = G*q2;
                if ( sym ) {
                    bound_fast_unit_regs(sE[k][0], sE[k][1], sE[k][2], sE[k][3],
                                         sE[k][4], sE[k][5], sE[k][6], sE[k][7], sE[k][8],
                                         sE[k][9], sE[k][10], sE[k][11], sE[k][12], sE[k][13], fl,
                                         px, -py, pz, q0, q1, q2);
                    du = fma(G, q0, du); dv = fma(-G, q1, dv); dw = fma(G, q2, dw);
                }
                su += du; sv += dv; sw += dw;
                if ( fl & 8 ) { suw += du; svw += dv; sww += dw; }
            }
        }
        __syncthreads();
    }
    if ( i < n_pts ) {
        out6[6*i] = su; out6[6*i+1] = sv; out6[6*i+2] = sw;
        out6[6*i+3] = suw; out6[6*i+4] = svw; out6[6*i+5] = sww;
    }
}

// Sparse diff patchers for Nearly-FullMG final loop/edge velocities:
// subtracts omitted MG edges (miss_slots) and adds extra non-MG edges (extra_slots) in-place.
extern "C" __global__ void patch_loop_diff_f64(int n_pts, const double * __restrict__ tgt,
    const double * __restrict__ Ef, const double * __restrict__ Gam, const int * __restrict__ F,
    const long long * __restrict__ miss_rowptr, const int * __restrict__ miss_slots,
    const long long * __restrict__ extra_rowptr, const int * __restrict__ extra_slots,
    int sym, double * __restrict__ out3)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i >= n_pts ) return;
    long long m0 = miss_rowptr[i], m1 = miss_rowptr[i+1];
    long long e0 = extra_rowptr[i], e1 = extra_rowptr[i+1];
    if ( m0 >= m1 && e0 >= e1 ) return;
    double px = tgt[3*i], py = tgt[3*i+1], pz = tgt[3*i+2];
    double du = 0., dv = 0., dw = 0.;
    for ( long long k = m0; k < m1; k++ ) {
        int s = miss_slots[k];
        double G = Gam[s];
        int fl = F[s];
        if ( G == 0. || ( fl & 2 ) ) continue;
        double q0, q1, q2;
        bound_fast_unit(Ef, s, fl, px, py, pz, q0, q1, q2);
        du = fma(-G, q0, du); dv = fma(-G, q1, dv); dw = fma(-G, q2, dw);
        if ( sym ) {
            bound_fast_unit(Ef, s, fl, px, -py, pz, q0, q1, q2);
            du = fma(-G, q0, du); dv = fma(G, q1, dv); dw = fma(-G, q2, dw);
        }
    }
    for ( long long k = e0; k < e1; k++ ) {
        int s = extra_slots[k];
        double G = Gam[s];
        int fl = F[s];
        if ( G == 0. || ( fl & 2 ) ) continue;
        double q0, q1, q2;
        bound_fast_unit(Ef, s, fl, px, py, pz, q0, q1, q2);
        du = fma(G, q0, du); dv = fma(G, q1, dv); dw = fma(G, q2, dw);
        if ( sym ) {
            bound_fast_unit(Ef, s, fl, px, -py, pz, q0, q1, q2);
            du = fma(G, q0, du); dv = fma(-G, q1, dv); dw = fma(G, q2, dw);
        }
    }
    out3[3*i] += du; out3[3*i+1] += dv; out3[3*i+2] += dw;
}

extern "C" __global__ void patch_edge_diff_f64(int n_pts, const double * __restrict__ tgt,
    const double * __restrict__ Ef, const double * __restrict__ Gam, const int * __restrict__ F,
    const long long * __restrict__ miss_rowptr, const int * __restrict__ miss_slots,
    const long long * __restrict__ extra_rowptr, const int * __restrict__ extra_slots,
    int sym, double * __restrict__ out6)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i >= n_pts ) return;
    long long m0 = miss_rowptr[i], m1 = miss_rowptr[i+1];
    long long e0 = extra_rowptr[i], e1 = extra_rowptr[i+1];
    if ( m0 >= m1 && e0 >= e1 ) return;
    double px = tgt[3*i], py = tgt[3*i+1], pz = tgt[3*i+2];
    double su = 0., sv = 0., sw = 0., suw = 0., svw = 0., sww = 0.;
    for ( long long k = m0; k < m1; k++ ) {
        int s = miss_slots[k];
        double G = Gam[s];
        int fl = F[s];
        if ( G == 0. || ( fl & 2 ) ) continue;
        double q0, q1, q2;
        bound_fast_unit(Ef, s, fl, px, py, pz, q0, q1, q2);
        double du = G*q0, dv = G*q1, dw = G*q2;
        if ( sym ) {
            bound_fast_unit(Ef, s, fl, px, -py, pz, q0, q1, q2);
            du = fma(G, q0, du); dv = fma(-G, q1, dv); dw = fma(G, q2, dw);
        }
        su -= du; sv -= dv; sw -= dw;
        if ( fl & 8 ) { suw -= du; svw -= dv; sww -= dw; }
    }
    for ( long long k = e0; k < e1; k++ ) {
        int s = extra_slots[k];
        double G = Gam[s];
        int fl = F[s];
        if ( G == 0. || ( fl & 2 ) ) continue;
        double q0, q1, q2;
        bound_fast_unit(Ef, s, fl, px, py, pz, q0, q1, q2);
        double du = G*q0, dv = G*q1, dw = G*q2;
        if ( sym ) {
            bound_fast_unit(Ef, s, fl, px, -py, pz, q0, q1, q2);
            du = fma(G, q0, du); dv = fma(-G, q1, dv); dw = fma(G, q2, dw);
        }
        su += du; sv += dv; sw += dw;
        if ( fl & 8 ) { suw += du; svw += dv; sww += dw; }
    }
    out6[6*i] += su; out6[6*i+1] += sv; out6[6*i+2] += sw;
    out6[6*i+3] += suw; out6[6*i+4] += svw; out6[6*i+5] += sww;
}

// ----------------------------------------------------------------------------------------------
// Dense FP64 influence matrix M assembly (mode 4): ActiveSlot-compressed + L2-resident strips!

// FullMG direct strip builder: 1 thread per active MG edge a in [0..na_mg-1].
// Loads edge constants ONCE into registers and targets/normals into shared memory (num_rows <= 32),
// writing 100% coalesced WStrip[r * na + a]. Zero Col HtoD transfer, zero memset needed!
extern "C" __global__ void build_w_full_strip_f64(int num_rows, int na_mg, int na,
    const double * __restrict__ tgt, const double * __restrict__ nrm,
    const double * __restrict__ EfAct, const int * __restrict__ FAct,
    int sym, double * __restrict__ WStrip)
{
    __shared__ double sTgt[96];
    __shared__ double sNrm[96];
    if ( threadIdx.x < 3 * num_rows ) {
        sTgt[threadIdx.x] = tgt[threadIdx.x];
        sNrm[threadIdx.x] = nrm[threadIdx.x];
    }
    __syncthreads();
    int a = blockIdx.x*blockDim.x + threadIdx.x;
    if ( a >= na_mg ) return;
    int fl = FAct[a];
    if ( fl & 2 ) {
        for ( int r = 0; r < num_rows; r++ ) WStrip[(size_t)r * (size_t)na + (size_t)a] = 0.;
        return;
    }
    const double *p = EfAct + (size_t)a * 16;
    double ex1 = p[0], ey1 = p[1], ez1 = p[2], beta = p[3];
    double uu = p[4], vv = p[5], ww = p[6], uy = p[7], uz = p[8];
    double cw_param = p[9], cg_unit = p[10], tol1_L = p[11], tol2_L2_4 = p[12], r_core_cut = p[13];
    for ( int r = 0; r < num_rows; r++ ) {
        double px = sTgt[3*r], py = sTgt[3*r+1], pz = sTgt[3*r+2];
        double nx = sNrm[3*r], ny = sNrm[3*r+1], nz = sNrm[3*r+2];
        double q0, q1, q2;
        bound_fast_unit_regs(ex1, ey1, ez1, beta, uu, vv, ww, uy, uz,
                             cw_param, cg_unit, tol1_L, tol2_L2_4, r_core_cut, fl,
                             px, py, pz, q0, q1, q2);
        double w = nx*q0 + ny*q1 + nz*q2;
        if ( sym ) {
            bound_fast_unit_regs(ex1, ey1, ez1, beta, uu, vv, ww, uy, uz,
                                 cw_param, cg_unit, tol1_L, tol2_L2_4, r_core_cut, fl,
                                 px, -py, pz, q0, q1, q2);
            w += nx*q0 - ny*q1 + nz*q2;
        }
        WStrip[(size_t)r * (size_t)na + (size_t)a] = w;
    }
}

// Zero coarse tail [na_mg .. na-1] of WStrip for strips containing extra coarse edges.
extern "C" __global__ void zero_w_tail_f64(int num_rows, int na_mg, int na, double * __restrict__ WStrip)
{
    int a = na_mg + blockIdx.x*blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if ( a >= na || r >= num_rows ) return;
    WStrip[(size_t)r * (size_t)na + (size_t)a] = 0.;
}

// Patch WStrip for Nearly-FullMG rows: zero omitted MG active slots and compute extra coarse active slots.
extern "C" __global__ void patch_w_diff_strip_f64(int num_rows, int na,
    const long long * __restrict__ miss_rowptr, const int * __restrict__ miss_act,
    const long long * __restrict__ extra_rowptr, const int * __restrict__ extra_act,
    const double * __restrict__ tgt, const double * __restrict__ nrm,
    const double * __restrict__ EfAct, const int * __restrict__ FAct,
    int sym, double * __restrict__ WStrip)
{
    int r = blockIdx.x;
    if ( r >= num_rows ) return;
    double *wrow = WStrip + (size_t)r * (size_t)na;
    long long m0 = miss_rowptr[r], m1 = miss_rowptr[r+1];
    for ( long long k = m0 + threadIdx.x; k < m1; k += blockDim.x ) {
        wrow[miss_act[k]] = 0.;
    }
    long long e0 = extra_rowptr[r], e1 = extra_rowptr[r+1];
    if ( e0 < e1 ) {
        double px = tgt[3*r], py = tgt[3*r+1], pz = tgt[3*r+2];
        double nx = nrm[3*r], ny = nrm[3*r+1], nz = nrm[3*r+2];
        for ( long long k = e0 + threadIdx.x; k < e1; k += blockDim.x ) {
            int a = extra_act[k];
            int fl = FAct[a];
            double q0, q1, q2;
            bound_fast_unit(EfAct, a, fl, px, py, pz, q0, q1, q2);
            double w = nx*q0 + ny*q1 + nz*q2;
            if ( sym ) {
                bound_fast_unit(EfAct, a, fl, px, -py, pz, q0, q1, q2);
                w += nx*q0 - ny*q1 + nz*q2;
            }
            wrow[a] = w;
        }
    }
}

// General CSR strip builder (2D grid: blocksX per row x num_rows) for full GPU SM saturation
// even on small-FarAway multipole cases with arbitrary sparse interaction lists.
extern "C" __global__ void build_w_general_strip_f64(int num_rows, const long long * __restrict__ rowptr,
    const int * __restrict__ col_act, const double * __restrict__ tgt, const double * __restrict__ nrm,
    const double * __restrict__ EfAct, const int * __restrict__ FAct,
    int na, int sym, double * __restrict__ WStrip)
{
    int r = blockIdx.y;
    if ( r >= num_rows ) return;
    double px = tgt[3*r], py = tgt[3*r+1], pz = tgt[3*r+2];
    double nx = nrm[3*r], ny = nrm[3*r+1], nz = nrm[3*r+2];
    double *wrow = WStrip + (size_t)r * (size_t)na;
    long long k0 = rowptr[r], k1 = rowptr[r+1];
    long long stride = (long long)gridDim.x * (long long)blockDim.x;
    long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    for ( long long k = k0 + tid; k < k1; k += stride ) {
        int a = col_act[k];
        int fl = FAct[a];
        double q0, q1, q2;
        bound_fast_unit(EfAct, a, fl, px, py, pz, q0, q1, q2);
        double w = nx*q0 + ny*q1 + nz*q2;
        if ( sym ) {
            bound_fast_unit(EfAct, a, fl, px, -py, pz, q0, q1, q2);
            w += nx*q0 - ny*q1 + nz*q2;
        }
        wrow[a] = w;
    }
}

// Contract L2-resident WStrip[r, a] with B^T into M[row_indices[r], l].
// active_limit = na_mg for FullMG rows (skips coarse edges without zeroing), or na for general rows.
extern "C" __global__ void contract_w_to_m_f64(int num_rows, const int * __restrict__ row_indices,
    int n_surf, int pitch, int na, int active_limit,
    const double * __restrict__ WStrip, const int * __restrict__ bt_rowptr,
    const int * __restrict__ bt_act, const double * __restrict__ bt_val,
    double * __restrict__ M)
{
    int l = blockIdx.x*blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if ( l >= n_surf || r >= num_rows ) return;
    const double *wrow = WStrip + (size_t)r * (size_t)na;
    int p0 = bt_rowptr[l], p1 = bt_rowptr[l+1];
    double sum = 0.;
    for ( int p = p0; p < p1; p++ ) {
        int a = bt_act[p];
        if ( a < active_limit ) sum = fma(bt_val[p], wrow[a], sum);
    }
    int row = row_indices[r];
    M[(size_t)row * (size_t)pitch + (size_t)l] += sum;
}

// Coarse multipole entry stage 1 & 2 (over compressed ActiveSlots).
extern "C" __global__ void build_w_coarse_f64(int num_col, const int * __restrict__ col_act,
    double px, double py, double pz, const double * __restrict__ EfAct, const int * __restrict__ FAct,
    int na, int sym, double * __restrict__ W3)
{
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    if ( k >= num_col ) return;
    int a = col_act[k];
    int fl = FAct[a];
    double q0, q1, q2;
    bound_fast_unit(EfAct, a, fl, px, py, pz, q0, q1, q2);
    if ( sym ) {
        double s0, s1, s2;
        bound_fast_unit(EfAct, a, fl, px, -py, pz, s0, s1, s2);
        q0 += s0; q1 -= s1; q2 += s2;
    }
    W3[a] = q0;
    W3[(size_t)na + (size_t)a] = q1;
    W3[(size_t)2*(size_t)na + (size_t)a] = q2;
}

extern "C" __global__ void contract_coarse_to_m_f64(int n_surf, int pitch, int na,
    const double * __restrict__ W3, const int * __restrict__ bt_rowptr,
    const int * __restrict__ bt_act, const double * __restrict__ bt_val,
    int num_desc, const int * __restrict__ desc_loops, const double * __restrict__ desc_nrm,
    double * __restrict__ M)
{
    int l = blockIdx.x*blockDim.x + threadIdx.x;
    if ( l >= n_surf ) return;
    const double *wx = W3, *wy = W3 + na, *wz = W3 + (size_t)2*(size_t)na;
    int p0 = bt_rowptr[l], p1 = bt_rowptr[l+1];
    double cx = 0., cy = 0., cz = 0.;
    for ( int p = p0; p < p1; p++ ) {
        int a = bt_act[p];
        double c = bt_val[p];
        cx = fma(c, wx[a], cx);
        cy = fma(c, wy[a], cy);
        cz = fma(c, wz[a], cz);
    }
    for ( int d = 0; d < num_desc; d++ ) {
        int row = desc_loops[d];
        double nx = desc_nrm[3*d], ny = desc_nrm[3*d+1], nz = desc_nrm[3*d+2];
        M[(size_t)row * (size_t)pitch + (size_t)l] += nx*cx + ny*cy + nz*cz;
    }
}

// Bandwidth-bound FP64 DGEMV: 1 warp per row, 4 warps (128 threads) per block, 16-byte double2 loads.
extern "C" __global__ void dgemv_f64(int n_surf, int pitch, const double * __restrict__ M,
    const double * __restrict__ X, double * __restrict__ Y)
{
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_in_block;
    if ( row >= n_surf ) return;
    const double2 *m2 = (const double2 *)(M + (size_t)row * (size_t)pitch);
    const double2 *x2 = (const double2 *)X;
    int np2 = pitch >> 1;
    double sum = 0.;
    for ( int j = lane; j < np2; j += 32 ) {
        double2 mv = m2[j];
        double2 xv = x2[j];
        sum = fma(mv.x, xv.x, sum);
        sum = fma(mv.y, xv.y, sum);
    }
    sum = warp_reduce_sum(sum);
    if ( lane == 0 ) Y[row] = sum;
}

// Legacy FP32 diagnostic kernel (mode 3, kept for reference/comparison only).
__device__ __forceinline__ void bound_fast_f32(const float * __restrict__ E, int ns, int e, int fl,
    float px, float py, float pz, float Tol1, float Tol2, float &q0, float &q1, float &q2)
{
    float Mach = E[10*ns+e], Kappa = E[11*ns+e];
    float X1 = E[e] - px, Y1 = E[ns+e] - py, Z1 = E[2*ns+e] - pz;
    float uu = E[3*ns+e], vv = E[4*ns+e], ww = E[5*ns+e];
    float L = E[6*ns+e], KT = E[7*ns+e], CW = E[8*ns+e], G = E[9*ns+e];
    float Beta2 = 1.f - (KT*Mach)*(KT*Mach);
    float beta = sqrtf(Beta2);
    float ry = beta*Y1, rz = beta*Z1, uy = beta*vv, uz = beta*ww;
    float cx = ry*uz - rz*uy, cy = rz*uu - X1*uz, cz = X1*uy - ry*uu;
    float X = cx*cx + cy*cy + cz*cz;
    float UU = uu*uu + uy*uy + uz*uz;
    float R1 = X1*X1 + ry*ry + rz*rz;
    float sx = X1 + uu, sy = ry + uy, sz = rz + uz;
    float R2 = sx*sx + sy*sy + sz*sz;
    int wake = fl & 1;
    q0 = q1 = q2 = 0.f;
    if ( X == 0.f || ( fl & 2 ) ) return;
    if ( !wake && 4.f*X <= Tol2*L*L ) return;
    // Same vortex-core treatment as the FP64 kernels (bound_fast_unit_regs) for the compiled
    // VSPAERO_CORE_MODE; earlier versions always used the smooth core of mode 2 here.
#if VSPAERO_CORE_MODE == 0 || VSPAERO_CORE_MODE == 1
#if VSPAERO_CORE_MODE == 0
    float cw_param = 0.25f*CW*CW, r_core_cut = CW;          // upstream: |4X| <= CW^2 || R < CW
#else
    float cw_param = ( CW > 0.f ) ? CW*CW*UU : 0.f;         // cut-off at h <= CW
    float r_core_cut = ( CW > 0.f ) ? CW*CW : 0.f;
#endif
    if ( X <= cw_param ) return;
    float rcut = wake ? r_core_cut : fmaxf(Tol1*L, r_core_cut);
    float t1 = ( R1 > 0.f && !( R1 < rcut ) ) ? ( uu*X1 + uy*ry + uz*rz ) / sqrtf(R1) : 0.f;
    float t2 = ( R2 > 0.f && !( R2 < rcut ) ) ? ( uu*sx + uy*sy + uz*sz ) / sqrtf(R2) : 0.f;
    float F = ( t2 - t1 ) / X;
#else
    float t1 = ( R1 > 0.f && ( wake || !( R1 < Tol1*L ) ) ) ? ( uu*X1 + uy*ry + uz*rz ) / sqrtf(R1) : 0.f;
    float t2 = ( R2 > 0.f && ( wake || !( R2 < Tol1*L ) ) ) ? ( uu*sx + uy*sy + uz*sz ) / sqrtf(R2) : 0.f;
#if VSPAERO_CORE_MODE == 2
    float F = ( t2 - t1 ) / ( X + CW*CW*UU );               // smooth core h^2/(h^2+CW^2)
#else
    float F = ( t2 - t1 ) / X;                              // mode 3: no core
#endif
#endif
    float CG = G * Beta2 / (2.f*(float)VGPU_PI*Kappa);
    float s = -CG*F;
    q0 = s*( vv*Z1 - ww*Y1 );
    q1 = s*( ww*X1 - uu*Z1 );
    q2 = s*( uu*Y1 - vv*X1 );
    if ( fl & 4 ) q1 = 0.f;
}

extern "C" __global__ void loopvel_f32(int n, const long long * __restrict__ rowptr, const int * __restrict__ col,
    const float * __restrict__ tgt, const int * __restrict__ active, const float * __restrict__ E,
    const int * __restrict__ F, int ns, float Tol1, float Tol2, int sym, double * __restrict__ out)
{
    __shared__ double red[3][256];
    int i = blockIdx.x;
    double su = 0., sv = 0., sw = 0.;
    if ( i < n && active[i] ) {
        float px = tgt[3*i], py = tgt[3*i+1], pz = tgt[3*i+2];
        float au = 0, av = 0, aw = 0;
        int m = 0;
        for ( long long k = rowptr[i] + threadIdx.x; k < rowptr[i+1]; k += blockDim.x ) {
            int e = col[k], fl = F[e];
            float q0, q1, q2;
            bound_fast_f32(E, ns, e, fl, px, py, pz, Tol1, Tol2, q0, q1, q2);
            au += q0; av += q1; aw += q2;
            if ( sym ) {
                bound_fast_f32(E, ns, e, fl, px, -py, pz, Tol1, Tol2, q0, q1, q2);
                au += q0; av -= q1; aw += q2;
            }
            if ( ++m == 16 ) { su += au; sv += av; sw += aw; au = av = aw = 0; m = 0; }
        }
        su += au; sv += av; sw += aw;
    }
    red[0][threadIdx.x] = su; red[1][threadIdx.x] = sv; red[2][threadIdx.x] = sw;
    __syncthreads();
    for ( int s = blockDim.x/2; s > 0; s >>= 1 ) {
        if ( threadIdx.x < s ) for ( int c = 0; c < 3; c++ ) red[c][threadIdx.x] += red[c][threadIdx.x + s];
        __syncthreads();
    }
    if ( threadIdx.x == 0 && i < n ) { out[3*i] = red[0][0]; out[3*i+1] = red[1][0]; out[3*i+2] = red[2][0]; }
}
)CUDA";

// ----------------------------------------------------------------------------------------------

static CUcontext Context = 0;
static CUfunction KPrepExact = 0, KPrepFast = 0, KGatherAct = 0;
static CUfunction KLoopExact = 0, KEdgeExact = 0;
static CUfunction KLoopFast = 0, KEdgeFast = 0;
static CUfunction KAllLoop = 0, KAllEdge = 0, KPatchLoopDiff = 0, KPatchEdgeDiff = 0;
static CUfunction KBuildWFull = 0, KZeroWTail = 0, KPatchWDiff = 0, KBuildWGen = 0, KContractM = 0;
static CUfunction KBuildWCoarse = 0, KContractCoarse = 0, KDgemv = 0;
static CUfunction KF32 = 0;

// Cached static edge buffers
static CUdeviceptr dStatic11 = 0, dEdgeExact = 0, dEdgeFast = 0, dFlags = 0, dGam = 0;
static size_t CapStatic11 = 0, CapEdgeExact = 0, CapEdgeFast = 0, CapFlags = 0, CapGam = 0;
static uint64_t CachedEdgeHash = 0;
static int CachedEdgeSlots = 0;
static std::vector<double> HostStatic11;

// Full-list matrix-free buffers (modes 1, 2, 3)
static CUdeviceptr dRow = 0, dCol = 0, dTgt = 0, dAct = 0, dOut = 0;
static size_t CapTgt = 0, CapAct = 0, CapOut = 0;
static uint64_t CachedTargetHash = 0;
static int ListEntries = 0, ListSlots = 0;

// Legacy FP32 buffers
static CUdeviceptr dTgtF32 = 0, dEdgeF32 = 0;
static size_t CapTgtF32 = 0, CapEdgeF32 = 0;
static std::vector<double> HostTargets;
static std::vector<int> HostActive;

// Chunk / strip / batch / sparse-diff buffers
static CUdeviceptr dCRow = 0, dCCol = 0, dCTgt = 0, dCNrm = 0, dCAct = 0, dCRowIdx = 0, dCOut = 0;
static size_t CapCRow = 0, CapCCol = 0, CapCTgt = 0, CapCNrm = 0, CapCAct = 0, CapCRowIdx = 0, CapCOut = 0;
static CUdeviceptr dDiffMRow = 0, dDiffMIdx = 0, dDiffERow = 0, dDiffEIdx = 0;
static size_t CapDiffMRow = 0, CapDiffMIdx = 0, CapDiffERow = 0, CapDiffEIdx = 0;

// Dense matrix cache buffers (mode 4)
static CUdeviceptr dM = 0, dWStrip = 0, dActToSlot = 0, dEfAct = 0, dFAct = 0;
static CUdeviceptr dBtRow = 0, dBtAct = 0, dBtVal = 0, dX = 0, dY = 0;
static CUdeviceptr dDescLoops = 0, dDescNrm = 0;
static size_t CapM = 0, CapWStrip = 0, CapActToSlot = 0, CapEfAct = 0, CapFAct = 0;
static size_t CapBtRow = 0, CapBtAct = 0, CapBtVal = 0, CapX = 0, CapY = 0;
static size_t CapDescLoops = 0, CapDescNrm = 0;
static uint64_t DenseKey = 0, PendingDenseKey = 0;
static int DenseNSurf = 0, DensePitch = 0, DenseNumActive = 0, DenseStripRows = 0;
static bool DenseValid = false;

static bool Grow(CUdeviceptr &p, size_t &cap, size_t bytes, const char *what)
{
    if ( bytes <= cap && p ) return true;
    if ( p ) cuMemFree(p);
    p = 0; cap = 0;
    if ( !Ok(cuMemAlloc(&p, bytes > 0 ? bytes : 8), what) ) return false;
    cap = bytes;
    return true;
}

static void FreeBuf(CUdeviceptr &p, size_t &cap)
{
    if ( p ) cuMemFree(p);
    p = 0; cap = 0;
}

// ----------------------------------------------------------------------------------------------
// CUBIN disk cache.
//   - The directory must be private to the current user. Linux: $VSPAERO_GPU_CACHE_DIR, else
//     $XDG_CACHE_HOME/vspaero-gpu, else $HOME/.cache/vspaero-gpu (never a shared temporary
//     directory); created with mode 0700 and used only if it is a real directory (not a symlink)
//     owned by the effective user without group/other write permission. Windows:
//     $VSPAERO_GPU_CACHE_DIR, else %LOCALAPPDATA%\VspAeroGpuCache (per-user profile).
//   - VSPAERO_GPU_CACHE=0 disables the cache (kernels are compiled on every run).
//   - Entries carry a header (magic, payload size, FNV-1a checksum) and are written to a
//     temporary file that is then renamed, so truncated or corrupted entries are rejected and
//     recompiled, and concurrent runs never read a half-written file.

static const char CacheMagic[8] = { 'V', 'G', 'P', 'U', 'C', 'B', '0', '2' };

#ifndef _WIN32
static bool PrivateCacheDirOk(const std::string &Dir)
{
    struct stat st;
    if ( lstat(Dir.c_str(), &st) != 0 ) return false;
    if ( !S_ISDIR(st.st_mode) ) return false;
    if ( st.st_uid != geteuid() ) return false;
    if ( st.st_mode & ( S_IWGRP | S_IWOTH ) ) return false;
    return true;
}
#endif

static std::string CacheDir(void)
{
    static bool Warned = false;
    const char *off = getenv("VSPAERO_GPU_CACHE");
    if ( off && off[0] == '0' ) return "";
    const char *o = getenv("VSPAERO_GPU_CACHE_DIR");
    std::string dir;
#ifdef _WIN32
    if ( o && o[0] ) dir = o;
    else {
        const char *base = getenv("LOCALAPPDATA");
        if ( !base || !base[0] ) return "";
        dir = std::string(base) + "\\VspAeroGpuCache";
    }
    _mkdir(dir.c_str());
    return dir;
#else
    if ( o && o[0] ) dir = o;
    else {
        const char *x = getenv("XDG_CACHE_HOME");
        if ( x && x[0] == '/' ) {
            mkdir(x, 0700);
            dir = std::string(x) + "/vspaero-gpu";
        }
        else {
            const char *h = getenv("HOME");
            if ( !h || h[0] != '/' ) return "";
            std::string base = std::string(h) + "/.cache";
            mkdir(base.c_str(), 0700);
            dir = base + "/vspaero-gpu";
        }
    }
    mkdir(dir.c_str(), 0700);
    if ( !PrivateCacheDirOk(dir) ) {
        if ( !Warned ) {
            Warned = true;
            printf("VSPAERO_GPU: %s is not a private directory of this user; the CUBIN cache is disabled\n", dir.c_str());
            fflush(NULL);
        }
        return "";
    }
    return dir;
#endif
}

static std::string CachePath(const char *Arch, bool Fmad, int rmaj, int rmin)
{
    std::string dir = CacheDir();
    if ( dir.empty() ) return "";
#ifdef _WIN32
    const char sep = '\\';
#else
    const char sep = '/';
#endif
    uint64_t h = HashBytes(KernelSource, strlen(KernelSource));
    char name[160];
    snprintf(name, sizeof(name), "%cvspaero_gpu_%s_cm%d_%d_%d_%d_%016llx.cubin",
             sep, Arch, CoreMode(), Fmad ? 1 : 0, rmaj, rmin, (unsigned long long)h);
    return dir + name;
}

// Returns true and the CUBIN payload if the entry exists and its header and checksum are valid.
static bool ReadCacheEntry(const std::string &Path, std::vector<char> &Cubin)
{
    std::ifstream f(Path, std::ios::binary | std::ios::ate);
    if ( !f.good() ) return false;
    std::streamsize sz = f.tellg();
    const std::streamsize hdr = (std::streamsize)( sizeof(CacheMagic) + 2 * sizeof(uint64_t) );
    if ( sz <= hdr + 64 ) return false;
    std::vector<char> buf((size_t)sz);
    f.seekg(0);
    if ( !f.read(buf.data(), sz) ) return false;
    if ( memcmp(buf.data(), CacheMagic, sizeof(CacheMagic)) != 0 ) return false;
    uint64_t n = 0, h = 0;
    memcpy(&n, buf.data() + sizeof(CacheMagic), sizeof(uint64_t));
    memcpy(&h, buf.data() + sizeof(CacheMagic) + sizeof(uint64_t), sizeof(uint64_t));
    if ( n != (uint64_t)( sz - hdr ) ) return false;
    if ( HashBytes(buf.data() + hdr, (size_t)n) != h ) return false;
    Cubin.assign(buf.begin() + hdr, buf.end());
    return true;
}

// Writes the entry to a temporary file in the same directory and renames it into place.
static void WriteCacheEntry(const std::string &Path, const std::vector<char> &Cubin)
{
#ifdef _WIN32
    int pid = (int)_getpid();
#else
    int pid = (int)getpid();
#endif
    std::string tmp = Path + ".tmp." + std::to_string(pid);
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if ( !f.good() ) return;
        uint64_t n = (uint64_t)Cubin.size();
        uint64_t h = HashBytes(Cubin.data(), Cubin.size());
        f.write(CacheMagic, sizeof(CacheMagic));
        f.write((const char *)&n, sizeof(n));
        f.write((const char *)&h, sizeof(h));
        f.write(Cubin.data(), (std::streamsize)Cubin.size());
        if ( !f.good() ) { f.close(); remove(tmp.c_str()); return; }
    }
#ifdef _WIN32
    if ( !MoveFileExA(tmp.c_str(), Path.c_str(), MOVEFILE_REPLACE_EXISTING) ) remove(tmp.c_str());
#else
    if ( rename(tmp.c_str(), Path.c_str()) != 0 ) remove(tmp.c_str());
#endif
}

static bool Compile(const char *Arch, bool Fmad, int rmaj, int rmin, CUmodule &Module, bool &FromCache)
{
    FromCache = false;
    std::string cpath = CachePath(Arch, Fmad, rmaj, rmin);
    if ( !cpath.empty() ) {
        std::vector<char> cached;
        if ( ReadCacheEntry(cpath, cached) && cuModuleLoadData(&Module, cached.data()) == 0 ) {
            FromCache = true;
            return true;
        }
    }
    nvrtcProgram prog;
    if ( nvrtcCreateProgram(&prog, KernelSource, "vspaero_gpu_kernels.cu", 0, 0, 0) != 0 ) {
        printf("VSPAERO_GPU nvrtcCreateProgram failed\n"); return false;
    }
    std::string a = std::string("--gpu-architecture=") + Arch;
    std::string cm = std::string("-DVSPAERO_CORE_MODE=") + std::to_string(CoreMode());
    const char *opts[] = { a.c_str(), cm.c_str(), Fmad ? "--fmad=true" : "--fmad=false", "--std=c++17" };
    nvrtcResult r = nvrtcCompileProgram(prog, 4, opts);
    size_t n = 0;
    nvrtcGetProgramLogSize(prog, &n);
    if ( n > 1 && r != 0 ) {
        std::vector<char> log(n); nvrtcGetProgramLog(prog, log.data());
        printf("VSPAERO_GPU nvrtc log (%s):\n%s\n", Arch, log.data());
    }
    if ( r != 0 ) { printf("VSPAERO_GPU nvrtc compile failed %d\n", r); nvrtcDestroyProgram(&prog); return false; }
    nvrtcGetCUBINSize(prog, &n);
    std::vector<char> cubin(n);
    nvrtcGetCUBIN(prog, cubin.data());
    nvrtcDestroyProgram(&prog);
    if ( !Ok(cuModuleLoadData(&Module, cubin.data()), "cuModuleLoadData") ) return false;
    if ( !cpath.empty() ) WriteCacheEntry(cpath, cubin);
    return true;
}

int DeviceL2CacheBytes(void) { return CachedL2Bytes; }

// NVRTC libraries to try, in order. VSPAERO_NVRTC_LIBRARY (an absolute path) is tried first.
// Windows: the NVRTC 12 DLL beside vspaero.exe or in System32, then %CUDA_PATH%\bin (absolute
// paths only; the current directory and PATH are never searched).
// Linux: NVRTC 13, then 12 (CUDA 13 dropped sm_5x/6x/70, so an NVRTC 13 that cannot build for the
// installed GPU falls through to NVRTC 12), then the unversioned name.
static std::vector<std::string> NvrtcCandidates(void)
{
    std::vector<std::string> c;
    const char *o = getenv("VSPAERO_NVRTC_LIBRARY");
    if ( o && o[0] ) c.push_back(o);
#ifdef _WIN32
    c.push_back("nvrtc64_120_0.dll");
    const char *cp = getenv("CUDA_PATH");
    if ( cp && cp[0] ) c.push_back(std::string(cp) + "\\bin\\nvrtc64_120_0.dll");
#else
    const char *names[] = { "libnvrtc.so.13", "/usr/local/cuda/lib64/libnvrtc.so.13",
                            "libnvrtc.so.12", "/usr/local/cuda/lib64/libnvrtc.so.12",
                            "libnvrtc.so",    "/usr/local/cuda/lib64/libnvrtc.so" };
    for ( const char *n : names ) c.push_back(n);
#endif
    return c;
}

static void *LoadNvrtcLibrary(const std::string &Name)
{
#ifdef _WIN32
    bool absolute = ( Name.size() > 2 && Name[1] == ':' && ( Name[2] == '\\' || Name[2] == '/' ) )
                 || ( Name.size() > 1 && Name[0] == '\\' && Name[1] == '\\' );
    if ( absolute ) return (void *)LoadLibraryExA(Name.c_str(), NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if ( Name.find_first_of("\\/") != std::string::npos ) return 0;   // relative paths are never loaded
    return VGPU_LOAD(Name.c_str());
#else
    return dlopen(Name.c_str(), RTLD_NOW);
#endif
}

static bool BindNvrtc(void *nvrtc)
{
    return Bind(nvrtc, nvrtcCreateProgram, "nvrtcCreateProgram") && Bind(nvrtc, nvrtcCompileProgram, "nvrtcCompileProgram")
        && Bind(nvrtc, nvrtcGetCUBINSize, "nvrtcGetCUBINSize") && Bind(nvrtc, nvrtcGetCUBIN, "nvrtcGetCUBIN")
        && Bind(nvrtc, nvrtcGetProgramLogSize, "nvrtcGetProgramLogSize") && Bind(nvrtc, nvrtcGetProgramLog, "nvrtcGetProgramLog")
        && Bind(nvrtc, nvrtcDestroyProgram, "nvrtcDestroyProgram") && Bind(nvrtc, nvrtcVersion, "nvrtcVersion");
}

bool Ready(void)
{
    static int State = 0;
    if ( State ) { if ( State > 0 ) cuCtxSetCurrent(Context); return State > 0 && !Failed; }
    State = -1;
    double t0 = Now();
#ifdef _WIN32
    void *cuda = VGPU_LOAD("nvcuda.dll");
#else
    void *cuda = VGPU_LOAD("libcuda.so.1");
    if ( !cuda ) cuda = VGPU_LOAD("libcuda.so");
#endif
    if ( !cuda ) { printf("VSPAERO_GPU cannot load the CUDA driver\n"); fflush(NULL); return false; }
    bool b = Bind(cuda, cuInit, "cuInit") && Bind(cuda, cuDeviceGet, "cuDeviceGet") && Bind(cuda, cuDeviceGetName, "cuDeviceGetName")
          && Bind(cuda, cuDeviceGetAttribute, "cuDeviceGetAttribute") && Bind(cuda, cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain")
          && Bind(cuda, cuCtxSetCurrent, "cuCtxSetCurrent") && Bind(cuda, cuCtxSynchronize, "cuCtxSynchronize")
          && Bind(cuda, cuModuleLoadData, "cuModuleLoadData") && Bind(cuda, cuModuleGetFunction, "cuModuleGetFunction")
          && Bind(cuda, cuMemAlloc, "cuMemAlloc_v2") && Bind(cuda, cuMemFree, "cuMemFree_v2")
          && Bind(cuda, cuMemsetD8, "cuMemsetD8_v2")
          && Bind(cuda, cuMemcpyHtoD, "cuMemcpyHtoD_v2") && Bind(cuda, cuMemcpyDtoH, "cuMemcpyDtoH_v2")
          && Bind(cuda, cuMemGetInfo, "cuMemGetInfo_v2") && Bind(cuda, cuLaunchKernel, "cuLaunchKernel")
          && Bind(cuda, cuGetErrorString, "cuGetErrorString") && Bind(cuda, cuDriverGetVersion, "cuDriverGetVersion");
    if ( !b ) return false;
    CUdevice dev;
    int devno = EnvInt2("VSPAERO_GPU_DEVICE", "VSPAERO_DIAG_GPU_DEVICE");
    if ( !Ok(cuInit(0), "cuInit") || !Ok(cuDeviceGet(&dev, devno), "cuDeviceGet") ) return false;
    char name[256] = {0};
    int major = 0, minor = 0, drv = 0, rmaj = 0, rmin = 0, l2 = 0;
    cuDeviceGetName(name, 255, dev);
    cuDeviceGetAttribute(&major, 75, dev);
    cuDeviceGetAttribute(&minor, 76, dev);
    if ( cuDeviceGetAttribute(&l2, 38, dev) == 0 && l2 > 0 ) CachedL2Bytes = l2;
    cuDriverGetVersion(&drv);
    if ( !Ok(cuDevicePrimaryCtxRetain(&Context, dev), "cuDevicePrimaryCtxRetain") || !Ok(cuCtxSetCurrent(Context), "cuCtxSetCurrent") ) return false;
    char arch[32];
    snprintf(arch, sizeof(arch), "sm_%d%d", major, minor);
    CUmodule mExact = 0, mFast = 0;
    bool c1 = false, c2 = false, compiled = false, anyNvrtc = false;
    for ( const std::string &cand : NvrtcCandidates() ) {
        void *nvrtc = LoadNvrtcLibrary(cand);
        if ( !nvrtc ) continue;
        if ( !BindNvrtc(nvrtc) ) continue;
        anyNvrtc = true;
        rmaj = rmin = 0;
        nvrtcVersion(&rmaj, &rmin);
        Failed = false;
        if ( Compile(arch, false, rmaj, rmin, mExact, c1) && Compile(arch, true, rmaj, rmin, mFast, c2) ) { compiled = true; break; }
        printf("VSPAERO_GPU: NVRTC %d.%d (%s) could not build the kernels for %s; trying the next NVRTC library\n",
               rmaj, rmin, cand.c_str(), arch);
        fflush(NULL);
    }
    if ( !compiled ) {
        printf("VSPAERO_GPU cannot %s NVRTC for %s; using the CPU\n", anyNvrtc ? "build the kernels with any" : "load", arch);
        fflush(NULL);
        Failed = true;
        return false;
    }
    Failed = false;
    if ( !Ok(cuModuleGetFunction(&KPrepExact, mExact, "prep_edges_exact"), "get prep_edges_exact")
      || !Ok(cuModuleGetFunction(&KLoopExact, mExact, "loopvel_exact_cached"), "get loopvel_exact_cached")
      || !Ok(cuModuleGetFunction(&KEdgeExact, mExact, "edgevel_exact_cached"), "get edgevel_exact_cached")
      || !Ok(cuModuleGetFunction(&KPrepFast, mFast, "prep_edges_fast"), "get prep_edges_fast")
      || !Ok(cuModuleGetFunction(&KGatherAct, mFast, "gather_active_edges"), "get gather_active_edges")
      || !Ok(cuModuleGetFunction(&KLoopFast, mFast, "loopvel_fast_cached"), "get loopvel_fast_cached")
      || !Ok(cuModuleGetFunction(&KEdgeFast, mFast, "edgevel_fast_cached"), "get edgevel_fast_cached")
      || !Ok(cuModuleGetFunction(&KAllLoop, mFast, "eval_all_edges_loop_f64"), "get eval_all_edges_loop_f64")
      || !Ok(cuModuleGetFunction(&KAllEdge, mFast, "eval_all_edges_edge_f64"), "get eval_all_edges_edge_f64")
      || !Ok(cuModuleGetFunction(&KPatchLoopDiff, mFast, "patch_loop_diff_f64"), "get patch_loop_diff_f64")
      || !Ok(cuModuleGetFunction(&KPatchEdgeDiff, mFast, "patch_edge_diff_f64"), "get patch_edge_diff_f64")
      || !Ok(cuModuleGetFunction(&KBuildWFull, mFast, "build_w_full_strip_f64"), "get build_w_full_strip_f64")
      || !Ok(cuModuleGetFunction(&KZeroWTail, mFast, "zero_w_tail_f64"), "get zero_w_tail_f64")
      || !Ok(cuModuleGetFunction(&KPatchWDiff, mFast, "patch_w_diff_strip_f64"), "get patch_w_diff_strip_f64")
      || !Ok(cuModuleGetFunction(&KBuildWGen, mFast, "build_w_general_strip_f64"), "get build_w_general_strip_f64")
      || !Ok(cuModuleGetFunction(&KContractM, mFast, "contract_w_to_m_f64"), "get contract_w_to_m_f64")
      || !Ok(cuModuleGetFunction(&KBuildWCoarse, mFast, "build_w_coarse_f64"), "get build_w_coarse_f64")
      || !Ok(cuModuleGetFunction(&KContractCoarse, mFast, "contract_coarse_to_m_f64"), "get contract_coarse_to_m_f64")
      || !Ok(cuModuleGetFunction(&KDgemv, mFast, "dgemv_f64"), "get dgemv_f64")
      || !Ok(cuModuleGetFunction(&KF32, mFast, "loopvel_f32"), "get loopvel_f32") ) return false;
    size_t freeb = 0, totalb = 0;
    cuMemGetInfo(&freeb, &totalb);
    printf("VSPAERO_GPU mode %d (core_mode=%d) on %s (%s, L2 %.0f MiB), driver CUDA %d.%d, NVRTC %d.%d%s, %.2f of %.2f GiB free, init %.2f s\n",
           Mode(), CoreMode(), name, arch, CachedL2Bytes/1048576., drv/1000, (drv%1000)/10, rmaj, rmin,
           (c1 && c2) ? " (cached)" : "", freeb/1073741824., totalb/1073741824., Now() - t0);
    fflush(NULL);
    State = 1;
    return true;
}

bool UploadStaticEdges(uint64_t GeomHash, int NumSlots, const double *EdgeStatic11,
                       const int *Flags, double Tol1, double Tol2)
{
    if ( !Ready() ) return false;
    if ( CachedEdgeHash == GeomHash && CachedEdgeSlots == NumSlots && dEdgeFast && dEdgeExact && dFlags ) return true;
    size_t s11 = sizeof(double) * (size_t)NumStaticEdgeArrays * (size_t)NumSlots;
    size_t s16 = sizeof(double) * 16ULL * (size_t)NumSlots;
    if ( !Grow(dStatic11, CapStatic11, s11, "alloc static11")
      || !Grow(dEdgeExact, CapEdgeExact, s16, "alloc edge_exact")
      || !Grow(dEdgeFast, CapEdgeFast, s16, "alloc edge_fast")
      || !Grow(dFlags, CapFlags, sizeof(int)*(size_t)NumSlots, "alloc flags") ) return false;
    if ( !Ok(cuMemcpyHtoD(dStatic11, EdgeStatic11, s11), "copy static11")
      || !Ok(cuMemcpyHtoD(dFlags, Flags, sizeof(int)*(size_t)NumSlots), "copy flags") ) return false;
    int ns = NumSlots;
    int blocks = (ns + 255) / 256;
    void *argsEx[] = { &ns, &dStatic11, &dEdgeExact };
    void *argsFa[] = { &ns, &dStatic11, &Tol1, &Tol2, &dEdgeFast };
    if ( !Ok(cuLaunchKernel(KPrepExact, blocks, 1, 1, 256, 1, 1, 0, 0, argsEx, 0), "launch prep_exact")
      || !Ok(cuLaunchKernel(KPrepFast, blocks, 1, 1, 256, 1, 1, 0, 0, argsFa, 0), "launch prep_fast")
      || !Ok(cuCtxSynchronize(), "sync prep") ) return false;
    if ( Mode() == 3 ) {
        HostStatic11.assign(EdgeStatic11, EdgeStatic11 + (size_t)NumStaticEdgeArrays * (size_t)NumSlots);
    }
    CachedEdgeHash = GeomHash;
    CachedEdgeSlots = NumSlots;
    return true;
}

bool UploadEdgeStrengths(int NumSlots, const double *Strengths)
{
    if ( !Ready() ) return false;
    if ( !Grow(dGam, CapGam, sizeof(double)*(size_t)NumSlots, "alloc gam") ) return false;
    return Ok(cuMemcpyHtoD(dGam, Strengths, sizeof(double)*(size_t)NumSlots), "copy gam");
}

bool UploadLists(int NumEntries, const long long *RowPtr, const int *Col, int NumSlots)
{
    if ( !Ready() ) return false;
    if ( dRow ) cuMemFree(dRow);
    if ( dCol ) cuMemFree(dCol);
    dRow = dCol = 0;
    size_t nnz = (size_t)RowPtr[NumEntries];
    if ( !Ok(cuMemAlloc(&dRow, sizeof(long long)*(size_t)(NumEntries + 1)), "alloc rowptr")
      || !Ok(cuMemAlloc(&dCol, sizeof(int)*(nnz > 0 ? nnz : 1)), "alloc col")
      || !Ok(cuMemcpyHtoD(dRow, RowPtr, sizeof(long long)*(size_t)(NumEntries + 1)), "copy rowptr")
      || !Ok(cuMemcpyHtoD(dCol, Col, sizeof(int)*nnz), "copy col") ) return false;
    ListEntries = NumEntries;
    ListSlots = NumSlots;
    size_t freeb = 0, totalb = 0;
    cuMemGetInfo(&freeb, &totalb);
    printf("VSPAERO_GPU lists: %d entries, %d edge slots, %zu pairs (%.2f GiB on the GPU), %.2f GiB free\n",
           NumEntries, NumSlots, nnz, (sizeof(int)*nnz + sizeof(long long)*(size_t)(NumEntries + 1))/1073741824., freeb/1073741824.);
    fflush(NULL);
    return true;
}

bool UploadTargets(uint64_t TargetHash, int NumEntries, const double *Target, const int *Active)
{
    if ( !Ready() ) return false;
    if ( CachedTargetHash == TargetHash && dTgt && dAct && CapTgt >= sizeof(double)*3*(size_t)NumEntries ) return true;
    if ( !Grow(dTgt, CapTgt, sizeof(double)*3*(size_t)NumEntries, "alloc targets")
      || !Grow(dAct, CapAct, sizeof(int)*(size_t)NumEntries, "alloc active") ) return false;
    if ( !Ok(cuMemcpyHtoD(dTgt, Target, sizeof(double)*3*(size_t)NumEntries), "copy targets")
      || !Ok(cuMemcpyHtoD(dAct, Active, sizeof(int)*(size_t)NumEntries), "copy active") ) return false;
    if ( Mode() == 3 ) {
        HostTargets.assign(Target, Target + 3*(size_t)NumEntries);
        HostActive.assign(Active, Active + (size_t)NumEntries);
    }
    CachedTargetHash = TargetHash;
    return true;
}

bool ApplyMatrixFree(int NumEntries, int NumSlots, const double *Strengths,
                     double Tol1, double Tol2, int Symmetry, double *Out, int ForceMode)
{
    if ( !Ready() || NumEntries != ListEntries || NumSlots != ListSlots || NumSlots != CachedEdgeSlots ) return false;
    if ( TestFail("matvec") ) return false;
    int mode = ForceMode ? ForceMode : Mode();
    if ( !Grow(dOut, CapOut, sizeof(double)*3*(size_t)NumEntries, "alloc out") ) return false;
    int n = NumEntries, sym = Symmetry;
    if ( mode == 3 ) {
        static std::vector<float> ft, fe;
        double c[3] = { 0., 0., 0. };
        int m = 0;
        for ( int i = 0; i < NumEntries; i++ ) if ( HostActive[i] ) { for ( int k = 0; k < 3; k++ ) c[k] += HostTargets[3*i+k]; m++; }
        if ( m ) for ( int k = 0; k < 3; k++ ) c[k] /= m;
        c[1] = 0.;
        ft.resize(3*(size_t)NumEntries);
        fe.resize((size_t)NumEdgeArrays*(size_t)NumSlots);
        for ( int i = 0; i < NumEntries; i++ ) for ( int k = 0; k < 3; k++ ) ft[3*i+k] = (float)(HostTargets[3*i+k] - c[k]);
        for ( int e = 0; e < NumSlots; e++ ) {
            for ( int k = 0; k < 3; k++ ) fe[(size_t)k*NumSlots + e] = (float)(HostStatic11[(size_t)k*NumSlots + e] - c[k]);
            for ( int k = 3; k < 9; k++ ) fe[(size_t)k*NumSlots + e] = (float)HostStatic11[(size_t)k*NumSlots + e];
            fe[(size_t)9*NumSlots + e] = (float)Strengths[e];
            fe[(size_t)10*NumSlots + e] = (float)HostStatic11[(size_t)9*NumSlots + e];
            fe[(size_t)11*NumSlots + e] = (float)HostStatic11[(size_t)10*NumSlots + e];
        }
        if ( !Grow(dTgtF32, CapTgtF32, sizeof(float)*3*(size_t)NumEntries, "alloc tgt32")
          || !Grow(dEdgeF32, CapEdgeF32, sizeof(float)*(size_t)NumEdgeArrays*(size_t)NumSlots, "alloc edge32") ) return false;
        if ( !Ok(cuMemcpyHtoD(dTgtF32, ft.data(), sizeof(float)*3*(size_t)NumEntries), "copy tgt32")
          || !Ok(cuMemcpyHtoD(dEdgeF32, fe.data(), sizeof(float)*(size_t)NumEdgeArrays*(size_t)NumSlots), "copy edge32") ) return false;
        int ns = NumSlots;
        float fT1 = (float)Tol1, fT2 = (float)Tol2;
        void *argsF[] = { &n, &dRow, &dCol, &dTgtF32, &dAct, &dEdgeF32, &dFlags, &ns, &fT1, &fT2, &sym, &dOut };
        if ( !Ok(cuLaunchKernel(KF32, n, 1, 1, 256, 1, 1, 0, 0, argsF, 0), "launch f32")
          || !Ok(cuCtxSynchronize(), "sync f32") ) return false;
        return Ok(cuMemcpyDtoH(Out, dOut, sizeof(double)*3*(size_t)NumEntries), "copy out");
    }
    if ( !UploadEdgeStrengths(NumSlots, Strengths) ) return false;
    CUresult r;
    if ( mode == 1 ) {
        void *args[] = { &n, &dRow, &dCol, &dTgt, &dAct, &dEdgeExact, &dGam, &dFlags, &Tol1, &Tol2, &sym, &dOut };
        r = cuLaunchKernel(KLoopExact, (n + 127)/128, 1, 1, 128, 1, 1, 0, 0, args, 0);
    } else {
        void *args[] = { &n, &dRow, &dCol, &dTgt, &dAct, &dEdgeFast, &dGam, &dFlags, &sym, &dOut };
        r = cuLaunchKernel(KLoopFast, n, 1, 1, 256, 1, 1, 0, 0, args, 0);
    }
    if ( !Ok(r, "launch matrix_free") || !Ok(cuCtxSynchronize(), "sync matrix_free") ) return false;
    return Ok(cuMemcpyDtoH(Out, dOut, sizeof(double)*3*(size_t)NumEntries), "copy out");
}

bool EvalLoopChunk(int NumChunk, const long long *RowPtr, const int *Col,
                   const double *Target, const int *Active, int NumSlots,
                   double Tol1, double Tol2, int Symmetry, double *Out3, int ForceMode)
{
    if ( NumChunk <= 0 ) return true;
    if ( !Ready() || NumSlots != CachedEdgeSlots || !dGam ) return false;
    if ( TestFail("loop_chunk") ) return false;
    size_t nnz = (size_t)RowPtr[NumChunk];
    if ( !Grow(dCRow, CapCRow, sizeof(long long)*(size_t)(NumChunk + 1), "alloc crow")
      || !Grow(dCCol, CapCCol, sizeof(int)*(nnz > 0 ? nnz : 1), "alloc ccol")
      || !Grow(dCTgt, CapCTgt, sizeof(double)*3*(size_t)NumChunk, "alloc ctgt")
      || !Grow(dCAct, CapCAct, sizeof(int)*(size_t)NumChunk, "alloc cact")
      || !Grow(dCOut, CapCOut, sizeof(double)*3*(size_t)NumChunk, "alloc cout") ) return false;
    if ( !Ok(cuMemcpyHtoD(dCRow, RowPtr, sizeof(long long)*(size_t)(NumChunk + 1)), "copy crow")
      || ( nnz > 0 && !Ok(cuMemcpyHtoD(dCCol, Col, sizeof(int)*nnz), "copy ccol") )
      || !Ok(cuMemcpyHtoD(dCTgt, Target, sizeof(double)*3*(size_t)NumChunk), "copy ctgt")
      || !Ok(cuMemcpyHtoD(dCAct, Active, sizeof(int)*(size_t)NumChunk), "copy cact") ) return false;
    int mode = ForceMode ? ForceMode : Mode();
    int n = NumChunk, sym = Symmetry;
    CUresult r;
    if ( mode == 1 ) {
        void *args[] = { &n, &dCRow, &dCCol, &dCTgt, &dCAct, &dEdgeExact, &dGam, &dFlags, &Tol1, &Tol2, &sym, &dCOut };
        r = cuLaunchKernel(KLoopExact, (n + 127)/128, 1, 1, 128, 1, 1, 0, 0, args, 0);
    } else {
        void *args[] = { &n, &dCRow, &dCCol, &dCTgt, &dCAct, &dEdgeFast, &dGam, &dFlags, &sym, &dCOut };
        r = cuLaunchKernel(KLoopFast, n, 1, 1, 256, 1, 1, 0, 0, args, 0);
    }
    if ( !Ok(r, "launch loop_chunk") || !Ok(cuCtxSynchronize(), "sync loop_chunk") ) return false;
    return Ok(cuMemcpyDtoH(Out3, dCOut, sizeof(double)*3*(size_t)NumChunk), "copy loop_chunk_out");
}

bool EvalEdgeChunk(int NumChunk, const long long *RowPtr, const int *Col,
                   const double *Target, int NumSlots,
                   double Tol1, double Tol2, int Symmetry, double *Out6, int ForceMode)
{
    if ( NumChunk <= 0 ) return true;
    if ( !Ready() || NumSlots != CachedEdgeSlots || !dGam ) return false;
    if ( TestFail("edge_chunk") ) return false;
    size_t nnz = (size_t)RowPtr[NumChunk];
    if ( !Grow(dCRow, CapCRow, sizeof(long long)*(size_t)(NumChunk + 1), "alloc ecrow")
      || !Grow(dCCol, CapCCol, sizeof(int)*(nnz > 0 ? nnz : 1), "alloc eccol")
      || !Grow(dCTgt, CapCTgt, sizeof(double)*3*(size_t)NumChunk, "alloc ectgt")
      || !Grow(dCOut, CapCOut, sizeof(double)*6*(size_t)NumChunk, "alloc ecout") ) return false;
    if ( !Ok(cuMemcpyHtoD(dCRow, RowPtr, sizeof(long long)*(size_t)(NumChunk + 1)), "copy ecrow")
      || ( nnz > 0 && !Ok(cuMemcpyHtoD(dCCol, Col, sizeof(int)*nnz), "copy eccol") )
      || !Ok(cuMemcpyHtoD(dCTgt, Target, sizeof(double)*3*(size_t)NumChunk), "copy ectgt") ) return false;
    int mode = ForceMode ? ForceMode : Mode();
    int n = NumChunk, sym = Symmetry;
    CUresult r;
    if ( mode == 1 ) {
        void *args[] = { &n, &dCRow, &dCCol, &dCTgt, &dEdgeExact, &dGam, &dFlags, &Tol1, &Tol2, &sym, &dCOut };
        r = cuLaunchKernel(KEdgeExact, (n + 127)/128, 1, 1, 128, 1, 1, 0, 0, args, 0);
    } else {
        void *args[] = { &n, &dCRow, &dCCol, &dCTgt, &dEdgeFast, &dGam, &dFlags, &sym, &dCOut };
        r = cuLaunchKernel(KEdgeFast, n, 1, 1, 256, 1, 1, 0, 0, args, 0);
    }
    if ( !Ok(r, "launch edge_chunk") || !Ok(cuCtxSynchronize(), "sync edge_chunk") ) return false;
    return Ok(cuMemcpyDtoH(Out6, dCOut, sizeof(double)*6*(size_t)NumChunk), "copy edge_chunk_out");
}

bool EvalAllEdgesLoopBatch(int NumPts, const double *Target3, int SlotBegin, int NumEdges,
                           int Symmetry, double *Out3)
{
    if ( NumPts <= 0 || NumEdges <= 0 ) return true;
    if ( !Ready() || !dEdgeFast || !dGam || !dFlags ) return false;
    if ( TestFail("all_loop") ) return false;
    if ( !Grow(dCTgt, CapCTgt, sizeof(double)*3*(size_t)NumPts, "alloc all_ltgt")
      || !Grow(dCOut, CapCOut, sizeof(double)*3*(size_t)NumPts, "alloc all_lout") ) return false;
    if ( !Ok(cuMemcpyHtoD(dCTgt, Target3, sizeof(double)*3*(size_t)NumPts), "copy all_ltgt") ) return false;
    int np = NumPts, sb = SlotBegin, ne = NumEdges, sym = Symmetry;
    void *args[] = { &np, &dCTgt, &dEdgeFast, &dGam, &dFlags, &sb, &ne, &sym, &dCOut };
    if ( !Ok(cuLaunchKernel(KAllLoop, (np + 127)/128, 1, 1, 128, 1, 1, 0, 0, args, 0), "launch all_loop")
      || !Ok(cuCtxSynchronize(), "sync all_loop") ) return false;
    return Ok(cuMemcpyDtoH(Out3, dCOut, sizeof(double)*3*(size_t)NumPts), "copy all_lout");
}

bool EvalAllEdgesEdgeBatch(int NumPts, const double *Target3, int SlotBegin, int NumEdges,
                           int Symmetry, double *Out6)
{
    if ( NumPts <= 0 || NumEdges <= 0 ) return true;
    if ( !Ready() || !dEdgeFast || !dGam || !dFlags ) return false;
    if ( TestFail("all_edge") ) return false;
    if ( !Grow(dCTgt, CapCTgt, sizeof(double)*3*(size_t)NumPts, "alloc all_etgt")
      || !Grow(dCOut, CapCOut, sizeof(double)*6*(size_t)NumPts, "alloc all_eout") ) return false;
    if ( !Ok(cuMemcpyHtoD(dCTgt, Target3, sizeof(double)*3*(size_t)NumPts), "copy all_etgt") ) return false;
    int np = NumPts, sb = SlotBegin, ne = NumEdges, sym = Symmetry;
    void *args[] = { &np, &dCTgt, &dEdgeFast, &dGam, &dFlags, &sb, &ne, &sym, &dCOut };
    if ( !Ok(cuLaunchKernel(KAllEdge, (np + 127)/128, 1, 1, 128, 1, 1, 0, 0, args, 0), "launch all_edge")
      || !Ok(cuCtxSynchronize(), "sync all_edge") ) return false;
    return Ok(cuMemcpyDtoH(Out6, dCOut, sizeof(double)*6*(size_t)NumPts), "copy all_eout");
}

bool EvalAllEdgesLoopWithDiffBatch(int NumPts, const double *Target3, int SlotBegin, int NumEdges,
                                   const long long *MissRowPtr, const int *MissSlots,
                                   const long long *ExtraRowPtr, const int *ExtraSlots,
                                   int Symmetry, double *Out3)
{
    if ( NumPts <= 0 || NumEdges <= 0 ) return true;
    if ( !Ready() || !dEdgeFast || !dGam || !dFlags ) return false;
    if ( TestFail("all_loop") ) return false;
    size_t nMiss = (size_t)MissRowPtr[NumPts], nExtra = (size_t)ExtraRowPtr[NumPts];
    if ( !Grow(dCTgt, CapCTgt, sizeof(double)*3*(size_t)NumPts, "alloc all_ltgt")
      || !Grow(dCOut, CapCOut, sizeof(double)*3*(size_t)NumPts, "alloc all_lout") ) return false;
    if ( !Ok(cuMemcpyHtoD(dCTgt, Target3, sizeof(double)*3*(size_t)NumPts), "copy all_ltgt") ) return false;
    int np = NumPts, sb = SlotBegin, ne = NumEdges, sym = Symmetry;
    void *args[] = { &np, &dCTgt, &dEdgeFast, &dGam, &dFlags, &sb, &ne, &sym, &dCOut };
    if ( !Ok(cuLaunchKernel(KAllLoop, (np + 127)/128, 1, 1, 128, 1, 1, 0, 0, args, 0), "launch all_loop") ) return false;
    if ( nMiss > 0 || nExtra > 0 ) {
        if ( !Grow(dDiffMRow, CapDiffMRow, sizeof(long long)*(size_t)(NumPts + 1), "alloc dm_row")
          || !Grow(dDiffMIdx, CapDiffMIdx, sizeof(int)*(nMiss > 0 ? nMiss : 1), "alloc dm_idx")
          || !Grow(dDiffERow, CapDiffERow, sizeof(long long)*(size_t)(NumPts + 1), "alloc de_row")
          || !Grow(dDiffEIdx, CapDiffEIdx, sizeof(int)*(nExtra > 0 ? nExtra : 1), "alloc de_idx") ) return false;
        if ( !Ok(cuMemcpyHtoD(dDiffMRow, MissRowPtr, sizeof(long long)*(size_t)(NumPts + 1)), "copy dm_row")
          || ( nMiss > 0 && !Ok(cuMemcpyHtoD(dDiffMIdx, MissSlots, sizeof(int)*nMiss), "copy dm_idx") )
          || !Ok(cuMemcpyHtoD(dDiffERow, ExtraRowPtr, sizeof(long long)*(size_t)(NumPts + 1)), "copy de_row")
          || ( nExtra > 0 && !Ok(cuMemcpyHtoD(dDiffEIdx, ExtraSlots, sizeof(int)*nExtra), "copy de_idx") ) ) return false;
        void *argsP[] = { &np, &dCTgt, &dEdgeFast, &dGam, &dFlags, &dDiffMRow, &dDiffMIdx, &dDiffERow, &dDiffEIdx, &sym, &dCOut };
        if ( !Ok(cuLaunchKernel(KPatchLoopDiff, (np + 127)/128, 1, 1, 128, 1, 1, 0, 0, argsP, 0), "launch patch_loop") ) return false;
    }
    if ( !Ok(cuCtxSynchronize(), "sync all_loop_diff") ) return false;
    return Ok(cuMemcpyDtoH(Out3, dCOut, sizeof(double)*3*(size_t)NumPts), "copy all_lout");
}

bool EvalAllEdgesEdgeWithDiffBatch(int NumPts, const double *Target3, int SlotBegin, int NumEdges,
                                   const long long *MissRowPtr, const int *MissSlots,
                                   const long long *ExtraRowPtr, const int *ExtraSlots,
                                   int Symmetry, double *Out6)
{
    if ( NumPts <= 0 || NumEdges <= 0 ) return true;
    if ( !Ready() || !dEdgeFast || !dGam || !dFlags ) return false;
    if ( TestFail("all_edge") ) return false;
    size_t nMiss = (size_t)MissRowPtr[NumPts], nExtra = (size_t)ExtraRowPtr[NumPts];
    if ( !Grow(dCTgt, CapCTgt, sizeof(double)*3*(size_t)NumPts, "alloc all_etgt")
      || !Grow(dCOut, CapCOut, sizeof(double)*6*(size_t)NumPts, "alloc all_eout") ) return false;
    if ( !Ok(cuMemcpyHtoD(dCTgt, Target3, sizeof(double)*3*(size_t)NumPts), "copy all_etgt") ) return false;
    int np = NumPts, sb = SlotBegin, ne = NumEdges, sym = Symmetry;
    void *args[] = { &np, &dCTgt, &dEdgeFast, &dGam, &dFlags, &sb, &ne, &sym, &dCOut };
    if ( !Ok(cuLaunchKernel(KAllEdge, (np + 127)/128, 1, 1, 128, 1, 1, 0, 0, args, 0), "launch all_edge") ) return false;
    if ( nMiss > 0 || nExtra > 0 ) {
        if ( !Grow(dDiffMRow, CapDiffMRow, sizeof(long long)*(size_t)(NumPts + 1), "alloc edm_row")
          || !Grow(dDiffMIdx, CapDiffMIdx, sizeof(int)*(nMiss > 0 ? nMiss : 1), "alloc edm_idx")
          || !Grow(dDiffERow, CapDiffERow, sizeof(long long)*(size_t)(NumPts + 1), "alloc ede_row")
          || !Grow(dDiffEIdx, CapDiffEIdx, sizeof(int)*(nExtra > 0 ? nExtra : 1), "alloc ede_idx") ) return false;
        if ( !Ok(cuMemcpyHtoD(dDiffMRow, MissRowPtr, sizeof(long long)*(size_t)(NumPts + 1)), "copy edm_row")
          || ( nMiss > 0 && !Ok(cuMemcpyHtoD(dDiffMIdx, MissSlots, sizeof(int)*nMiss), "copy edm_idx") )
          || !Ok(cuMemcpyHtoD(dDiffERow, ExtraRowPtr, sizeof(long long)*(size_t)(NumPts + 1)), "copy ede_row")
          || ( nExtra > 0 && !Ok(cuMemcpyHtoD(dDiffEIdx, ExtraSlots, sizeof(int)*nExtra), "copy ede_idx") ) ) return false;
        void *argsP[] = { &np, &dCTgt, &dEdgeFast, &dGam, &dFlags, &dDiffMRow, &dDiffMIdx, &dDiffERow, &dDiffEIdx, &sym, &dCOut };
        if ( !Ok(cuLaunchKernel(KPatchEdgeDiff, (np + 127)/128, 1, 1, 128, 1, 1, 0, 0, argsP, 0), "launch patch_edge") ) return false;
    }
    if ( !Ok(cuCtxSynchronize(), "sync all_edge_diff") ) return false;
    return Ok(cuMemcpyDtoH(Out6, dCOut, sizeof(double)*6*(size_t)NumPts), "copy all_eout");
}

// ----------------------------------------------------------------------------------------------
// Dense FP64 influence matrix cache (mode 4)

bool HasDenseMatrix(uint64_t Key, int NSurf)
{
    return DenseValid && DenseKey == Key && DenseNSurf == NSurf && dM != 0;
}

bool BeginDenseMatrix(uint64_t Key, int NSurf, int NumSlots,
                      int NumActive, const int *ActiveToSlot,
                      const int *BtRowPtr, const int *BtActiveSlot, const double *BtVal, int BtNnz,
                      int &OutStripRows)
{
    if ( !Ready() || NSurf <= 0 || NumActive <= 0 || NumSlots != CachedEdgeSlots ) return false;
    DenseValid = false;
    if ( TestFail("dense_build") ) return false;
    if ( dRow ) { cuMemFree(dRow); dRow = 0; }
    if ( dCol ) { cuMemFree(dCol); dCol = 0; }
    ListEntries = ListSlots = 0;

    // Strip height balances edge-constant register reuse (build_w_full_strip_f64) with
    // per-row L2 cache locality during contraction and low workspace VRAM (<= 64 MiB).
    size_t rowBytes = sizeof(double) * (size_t)NumActive;
    int strip = ( CachedL2Bytes >= 16 * 1024 * 1024 ) ? 32 : 16;
    while ( strip > 4 && (size_t)strip * rowBytes > 64ULL * 1024ULL * 1024ULL ) strip >>= 1;
    if ( strip < 4 ) strip = 4;
    if ( strip > 32 ) strip = 32;
    OutStripRows = strip;

    int pitch = (NSurf + 1) & ~1;
    size_t bytesM = sizeof(double) * (size_t)NSurf * (size_t)pitch;
    int wrows = strip > 3 ? strip : 3;
    size_t bytesW = sizeof(double) * (size_t)wrows * (size_t)NumActive;
    size_t bytesActE = sizeof(double) * 16ULL * (size_t)NumActive;
    size_t need = (bytesM > CapM ? bytesM - CapM : 0) + (bytesW > CapWStrip ? bytesW - CapWStrip : 0)
                + (bytesActE > CapEfAct ? bytesActE - CapEfAct : 0) + (size_t)128 * 1024 * 1024;
    size_t freeb = 0, totalb = 0;
    cuMemGetInfo(&freeb, &totalb);
    if ( need > (size_t)(0.88 * (double)freeb) ) {
        printf("VSPAERO_GPU dense: matrix needs %.2f GiB (+workspace %.2f GiB), free %.2f GiB -> matrix-free fallback\n",
               bytesM/1073741824., bytesW/1073741824., freeb/1073741824.);
        fflush(NULL);
        return false;
    }

    if ( !Grow(dM, CapM, bytesM, "alloc dM")
      || !Grow(dWStrip, CapWStrip, bytesW, "alloc dWStrip")
      || !Grow(dActToSlot, CapActToSlot, sizeof(int)*(size_t)NumActive, "alloc act_to_slot")
      || !Grow(dEfAct, CapEfAct, bytesActE, "alloc ef_act")
      || !Grow(dFAct, CapFAct, sizeof(int)*(size_t)NumActive, "alloc f_act")
      || !Grow(dBtRow, CapBtRow, sizeof(int)*(size_t)(NSurf + 1), "alloc bt_row")
      || !Grow(dBtAct, CapBtAct, sizeof(int)*(size_t)(BtNnz > 0 ? BtNnz : 1), "alloc bt_act")
      || !Grow(dBtVal, CapBtVal, sizeof(double)*(size_t)(BtNnz > 0 ? BtNnz : 1), "alloc bt_val")
      || !Grow(dX, CapX, sizeof(double)*(size_t)pitch, "alloc dX")
      || !Grow(dY, CapY, sizeof(double)*(size_t)NSurf, "alloc dY") ) return false;

    if ( !Ok(cuMemsetD8(dM, 0, bytesM), "zero dM")
      || !Ok(cuMemsetD8(dX, 0, sizeof(double)*(size_t)pitch), "zero dX")
      || !Ok(cuMemcpyHtoD(dActToSlot, ActiveToSlot, sizeof(int)*(size_t)NumActive), "copy act_to_slot")
      || !Ok(cuMemcpyHtoD(dBtRow, BtRowPtr, sizeof(int)*(size_t)(NSurf + 1)), "copy bt_row")
      || ( BtNnz > 0 && !Ok(cuMemcpyHtoD(dBtAct, BtActiveSlot, sizeof(int)*(size_t)BtNnz), "copy bt_act") )
      || ( BtNnz > 0 && !Ok(cuMemcpyHtoD(dBtVal, BtVal, sizeof(double)*(size_t)BtNnz), "copy bt_val") ) ) return false;

    int na = NumActive;
    void *argsG[] = { &na, &dActToSlot, &dEdgeFast, &dFlags, &dEfAct, &dFAct };
    if ( !Ok(cuLaunchKernel(KGatherAct, (na + 255)/256, 1, 1, 256, 1, 1, 0, 0, argsG, 0), "launch gather_act") ) return false;

    PendingDenseKey = Key;
    DenseNSurf = NSurf;
    DensePitch = pitch;
    DenseNumActive = NumActive;
    DenseStripRows = wrows;
    return true;
}

bool AddDenseNearFullMGRows(int NumRows, const int *RowIndices, const double *Target3, const double *Normal3,
                            const long long *MissRowPtr, const int *MissAct,
                            const long long *ExtraRowPtr, const int *ExtraAct,
                            int ActiveMGCount, int Symmetry)
{
    if ( NumRows <= 0 || ActiveMGCount <= 0 ) return true;
    if ( !Ready() || !dM || !dWStrip ) return false;
    size_t nMiss = (size_t)MissRowPtr[NumRows], nExtra = (size_t)ExtraRowPtr[NumRows];
    if ( !Grow(dCRowIdx, CapCRowIdx, sizeof(int)*(size_t)NumRows, "alloc fridx")
      || !Grow(dCTgt, CapCTgt, sizeof(double)*3*(size_t)NumRows, "alloc ftgt")
      || !Grow(dCNrm, CapCNrm, sizeof(double)*3*(size_t)NumRows, "alloc fnrm")
      || !Grow(dDiffMRow, CapDiffMRow, sizeof(long long)*(size_t)(NumRows + 1), "alloc fm_row")
      || !Grow(dDiffMIdx, CapDiffMIdx, sizeof(int)*(nMiss > 0 ? nMiss : 1), "alloc fm_idx")
      || !Grow(dDiffERow, CapDiffERow, sizeof(long long)*(size_t)(NumRows + 1), "alloc fe_row")
      || !Grow(dDiffEIdx, CapDiffEIdx, sizeof(int)*(nExtra > 0 ? nExtra : 1), "alloc fe_idx") ) return false;
    if ( !Ok(cuMemcpyHtoD(dCRowIdx, RowIndices, sizeof(int)*(size_t)NumRows), "copy fridx")
      || !Ok(cuMemcpyHtoD(dCTgt, Target3, sizeof(double)*3*(size_t)NumRows), "copy ftgt")
      || !Ok(cuMemcpyHtoD(dCNrm, Normal3, sizeof(double)*3*(size_t)NumRows), "copy fnrm")
      || !Ok(cuMemcpyHtoD(dDiffMRow, MissRowPtr, sizeof(long long)*(size_t)(NumRows + 1)), "copy fm_row")
      || ( nMiss > 0 && !Ok(cuMemcpyHtoD(dDiffMIdx, MissAct, sizeof(int)*nMiss), "copy fm_idx") )
      || !Ok(cuMemcpyHtoD(dDiffERow, ExtraRowPtr, sizeof(long long)*(size_t)(NumRows + 1)), "copy fe_row")
      || ( nExtra > 0 && !Ok(cuMemcpyHtoD(dDiffEIdx, ExtraAct, sizeof(int)*nExtra), "copy fe_idx") ) ) return false;

    int strip = DenseStripRows;
    int na = DenseNumActive, na_mg = ActiveMGCount, sym = Symmetry, nsurf = DenseNSurf, pitch = DensePitch;
    int blocksE = (na_mg + 255) / 256;
    int blocksL = (nsurf + 255) / 256;
    int tailLen = na - na_mg;
    int blocksTail = (tailLen > 0) ? ((tailLen + 255) / 256) : 0;

    for ( int off = 0; off < NumRows; off += strip ) {
        int nr = ( off + strip <= NumRows ) ? strip : ( NumRows - off );
        CUdeviceptr pRowIdx = dCRowIdx + sizeof(int) * (size_t)off;
        CUdeviceptr pTgt = dCTgt + sizeof(double) * 3 * (size_t)off;
        CUdeviceptr pNrm = dCNrm + sizeof(double) * 3 * (size_t)off;
        CUdeviceptr pMRow = dDiffMRow + sizeof(long long) * (size_t)off;
        CUdeviceptr pERow = dDiffERow + sizeof(long long) * (size_t)off;

        void *argsW[] = { &nr, &na_mg, &na, &pTgt, &pNrm, &dEfAct, &dFAct, &sym, &dWStrip };
        if ( !Ok(cuLaunchKernel(KBuildWFull, blocksE, 1, 1, 256, 1, 1, 0, 0, argsW, 0), "launch build_w_full") ) return false;

        bool hasMiss = ( MissRowPtr[off + nr] > MissRowPtr[off] );
        bool hasExtra = ( ExtraRowPtr[off + nr] > ExtraRowPtr[off] );
        if ( hasExtra && blocksTail > 0 ) {
            void *argsZ[] = { &nr, &na_mg, &na, &dWStrip };
            if ( !Ok(cuLaunchKernel(KZeroWTail, blocksTail, nr, 1, 256, 1, 1, 0, 0, argsZ, 0), "launch zero_w_tail") ) return false;
        }
        if ( hasMiss || hasExtra ) {
            void *argsP[] = { &nr, &na, &pMRow, &dDiffMIdx, &pERow, &dDiffEIdx, &pTgt, &pNrm, &dEfAct, &dFAct, &sym, &dWStrip };
            if ( !Ok(cuLaunchKernel(KPatchWDiff, nr, 1, 1, 128, 1, 1, 0, 0, argsP, 0), "launch patch_w_diff") ) return false;
        }
        int actLim = hasExtra ? na : na_mg;
        void *argsC[] = { &nr, &pRowIdx, &nsurf, &pitch, &na, &actLim, &dWStrip, &dBtRow, &dBtAct, &dBtVal, &dM };
        if ( !Ok(cuLaunchKernel(KContractM, blocksL, nr, 1, 256, 1, 1, 0, 0, argsC, 0), "launch contract_full") ) return false;
    }
    return true;
}

bool AddDenseGeneralStrip(int NumRows, const int *RowIndices, const long long *RowPtr, const int *ColActive,
                          const double *Target3, const double *Normal3, int Symmetry)
{
    if ( NumRows <= 0 ) return true;
    if ( !Ready() || NumRows > DenseStripRows || !dM || !dWStrip ) return false;
    size_t nnz = (size_t)RowPtr[NumRows];
    long long maxLen = 0;
    for ( int r = 0; r < NumRows; r++ ) {
        long long d = RowPtr[r + 1] - RowPtr[r];
        if ( d > maxLen ) maxLen = d;
    }
    int blocksX = (int)((maxLen + 255) / 256);
    if ( blocksX < 1 ) blocksX = 1;
    if ( blocksX > 64 ) blocksX = 64;

    if ( !Grow(dCRow, CapCRow, sizeof(long long)*(size_t)(NumRows + 1), "alloc grow")
      || !Grow(dCCol, CapCCol, sizeof(int)*(nnz > 0 ? nnz : 1), "alloc gcol")
      || !Grow(dCRowIdx, CapCRowIdx, sizeof(int)*(size_t)NumRows, "alloc gridx")
      || !Grow(dCTgt, CapCTgt, sizeof(double)*3*(size_t)NumRows, "alloc gtgt")
      || !Grow(dCNrm, CapCNrm, sizeof(double)*3*(size_t)NumRows, "alloc gnrm") ) return false;
    if ( !Ok(cuMemcpyHtoD(dCRow, RowPtr, sizeof(long long)*(size_t)(NumRows + 1)), "copy grow")
      || ( nnz > 0 && !Ok(cuMemcpyHtoD(dCCol, ColActive, sizeof(int)*nnz), "copy gcol") )
      || !Ok(cuMemcpyHtoD(dCRowIdx, RowIndices, sizeof(int)*(size_t)NumRows), "copy gridx")
      || !Ok(cuMemcpyHtoD(dCTgt, Target3, sizeof(double)*3*(size_t)NumRows), "copy gtgt")
      || !Ok(cuMemcpyHtoD(dCNrm, Normal3, sizeof(double)*3*(size_t)NumRows), "copy gnrm") ) return false;

    size_t bytesW = sizeof(double) * (size_t)NumRows * (size_t)DenseNumActive;
    if ( !Ok(cuMemsetD8(dWStrip, 0, bytesW), "zero dWStrip") ) return false;

    int nr = NumRows, na = DenseNumActive, sym = Symmetry, nsurf = DenseNSurf, pitch = DensePitch;
    void *argsW[] = { &nr, &dCRow, &dCCol, &dCTgt, &dCNrm, &dEfAct, &dFAct, &na, &sym, &dWStrip };
    void *argsC[] = { &nr, &dCRowIdx, &nsurf, &pitch, &na, &na, &dWStrip, &dBtRow, &dBtAct, &dBtVal, &dM };
    if ( !Ok(cuLaunchKernel(KBuildWGen, blocksX, nr, 1, 256, 1, 1, 0, 0, argsW, 0), "launch build_w_gen")
      || !Ok(cuLaunchKernel(KContractM, (nsurf + 255)/256, nr, 1, 256, 1, 1, 0, 0, argsC, 0), "launch contract_gen") ) return false;
    return true;
}

bool AddDenseCoarseEntry(const int *ColActive, int NumCol, const double *Target3, int Symmetry,
                         const int *DescLoops, const double *DescNormals, int NumDesc)
{
    if ( NumCol <= 0 || NumDesc <= 0 ) return true;
    if ( !Ready() || !dM || !dWStrip || DenseStripRows < 3 ) return false;
    if ( !Grow(dCCol, CapCCol, sizeof(int)*(size_t)NumCol, "alloc ccol_coarse")
      || !Grow(dDescLoops, CapDescLoops, sizeof(int)*(size_t)NumDesc, "alloc desc_loops")
      || !Grow(dDescNrm, CapDescNrm, sizeof(double)*3*(size_t)NumDesc, "alloc desc_nrm") ) return false;
    if ( !Ok(cuMemcpyHtoD(dCCol, ColActive, sizeof(int)*(size_t)NumCol), "copy ccol_coarse")
      || !Ok(cuMemcpyHtoD(dDescLoops, DescLoops, sizeof(int)*(size_t)NumDesc), "copy desc_loops")
      || !Ok(cuMemcpyHtoD(dDescNrm, DescNormals, sizeof(double)*3*(size_t)NumDesc), "copy desc_nrm") ) return false;

    size_t bytesW3 = sizeof(double) * 3ULL * (size_t)DenseNumActive;
    if ( !Ok(cuMemsetD8(dWStrip, 0, bytesW3), "zero dW3") ) return false;

    int nc = NumCol, na = DenseNumActive, sym = Symmetry, nsurf = DenseNSurf, pitch = DensePitch, nd = NumDesc;
    double px = Target3[0], py = Target3[1], pz = Target3[2];
    void *argsW[] = { &nc, &dCCol, &px, &py, &pz, &dEfAct, &dFAct, &na, &sym, &dWStrip };
    void *argsC[] = { &nsurf, &pitch, &na, &dWStrip, &dBtRow, &dBtAct, &dBtVal, &nd, &dDescLoops, &dDescNrm, &dM };
    if ( !Ok(cuLaunchKernel(KBuildWCoarse, (nc + 255)/256, 1, 1, 256, 1, 1, 0, 0, argsW, 0), "launch build_w_coarse")
      || !Ok(cuLaunchKernel(KContractCoarse, (nsurf + 255)/256, 1, 1, 256, 1, 1, 0, 0, argsC, 0), "launch contract_coarse") ) return false;
    return true;
}

bool FinishDenseMatrix(void)
{
    if ( !Ready() || !dM ) return false;
    if ( !Ok(cuCtxSynchronize(), "sync dense_finish") ) return false;
    FreeBuf(dWStrip, CapWStrip);
    FreeBuf(dEfAct, CapEfAct);
    FreeBuf(dFAct, CapFAct);
    FreeBuf(dDiffMRow, CapDiffMRow);
    FreeBuf(dDiffMIdx, CapDiffMIdx);
    FreeBuf(dDiffERow, CapDiffERow);
    FreeBuf(dDiffEIdx, CapDiffEIdx);
    DenseKey = PendingDenseKey;
    DenseValid = true;
    size_t freeb = 0, totalb = 0;
    cuMemGetInfo(&freeb, &totalb);
    double gib = sizeof(double) * (size_t)DenseNSurf * (size_t)DensePitch / 1073741824.;
    printf("VSPAERO_GPU lists: dense FP64 matrix %d x %d (%.2f GiB on GPU, %d active edges, strip %d), %.2f GiB free\n",
           DenseNSurf, DenseNSurf, gib, DenseNumActive, DenseStripRows, freeb/1073741824.);
    fflush(NULL);
    return true;
}

bool ApplyDenseMatrix(int NSurf, const double *X, double *Y)
{
    if ( !Ready() || !DenseValid || NSurf != DenseNSurf || !dM ) return false;
    if ( TestFail("dense_apply") ) return false;
    if ( !Ok(cuMemcpyHtoD(dX, X, sizeof(double)*(size_t)NSurf), "copy dX") ) return false;
    int nsurf = DenseNSurf, pitch = DensePitch;
    int blocks = (nsurf + 3) / 4;
    void *args[] = { &nsurf, &pitch, &dM, &dX, &dY };
    if ( !Ok(cuLaunchKernel(KDgemv, blocks, 1, 1, 128, 1, 1, 0, 0, args, 0), "launch dgemv")
      || !Ok(cuCtxSynchronize(), "sync dgemv") ) return false;
    return Ok(cuMemcpyDtoH(Y, dY, sizeof(double)*(size_t)NSurf), "copy dY");
}

}
