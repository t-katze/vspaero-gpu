# Build the standalone vspaero-gpu solver from OpenVSP 3.57.1 src/vsp_aero/Solver plus:
#   1. Optional vortex-core modes (patches/apply_core_fix.py; omitted with -SkipCoreFix)
#   2. Runtime-loaded CUDA/NVRTC GPU accelerator and solver fixes (patches/apply_gpu_accelerator.py, src/)
#   3. List construction speedups and memory reduction (patches/apply_list_optimizations.py)
# -UpstreamReference builds the unmodified upstream solver with the same compiler settings, as the
# reference binary for the parity tests (tests/regression, VSPAERO_UPSTREAM_BIN).
# Requires: git (unless -OpenVspSrc is given), CMake, Visual Studio C++ (MSVC), Python 3.
param(
    [string]$OutDir = '',
    [string]$Tag = 'OpenVSP_3.57.1',
    [string]$ExpectedCommit = 'db456f703b28991c9fe269a393a297ef12c030aa',
    [string]$OpenVspSrc = '',
    [string]$Python = 'python',
    [string]$Generator = '',
    [string]$GeneratorInstance = '',
    # Optional folder of an OpenVSP install of the SAME version whose vspviewer.exe / vsploads.exe
    # should be copied next to vspaero.exe. Nothing is copied unless this is given.
    [string]$OpenVspToolsDir = '',
    [switch]$SkipCoreFix,
    [switch]$UpstreamReference,
    [switch]$SkipNvrtc
)
$ErrorActionPreference = 'Stop'
$pkgRoot = $PSScriptRoot
if (-not $OutDir) { $OutDir = Join-Path $pkgRoot $(if ($UpstreamReference) { 'dist_upstream' } else { 'dist' }) }
New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
$src = if ($OpenVspSrc) { (Resolve-Path $OpenVspSrc).Path } else { Join-Path $OutDir 'OpenVSP' }
if (-not (Test-Path $src)) {
    git clone -q --depth 1 --branch $Tag --filter=blob:none --sparse https://github.com/OpenVSP/OpenVSP.git $src
    if ($LASTEXITCODE -ne 0) { throw 'git clone failed' }
    git -C $src sparse-checkout set src/vsp_aero
    if ($LASTEXITCODE -ne 0) { throw 'sparse checkout failed' }
}
$commit = (git -C $src rev-parse HEAD).Trim()
if ($ExpectedCommit -and $commit -ne $ExpectedCommit) { throw "Source is $commit, expected $Tag $ExpectedCommit" }

$solver = Join-Path $OutDir 'solver_patched'
if (Test-Path $solver) { Remove-Item -Recurse -Force $solver }
Copy-Item -Recurse (Join-Path $src 'src\vsp_aero\Solver') $solver

$patchList = @()
if (-not $UpstreamReference) {
    if (-not $SkipCoreFix) { $patchList += 'patches\apply_core_fix.py' }
    $patchList += @('patches\apply_gpu_accelerator.py', 'patches\apply_list_optimizations.py')
}
foreach ($patch in $patchList) {
    & $Python (Join-Path $pkgRoot $patch) $solver
    if ($LASTEXITCODE -ne 0) { throw "$patch failed" }
}

$spec = Join-Path $OutDir 'buildspec'
New-Item -ItemType Directory -Force $spec | Out-Null
Copy-Item (Join-Path $pkgRoot 'CMakeLists.txt') (Join-Path $spec 'CMakeLists.txt') -Force

if (-not $Generator) {
    $Generator = if ((cmake --help) -match 'Visual Studio 18 2026') { 'Visual Studio 18 2026' } else { 'Visual Studio 17 2022' }
}
if (-not $GeneratorInstance -and $Generator -eq 'Visual Studio 18 2026') {
    # Some CMake versions need the instance of Visual Studio 2026 spelled out.
    foreach ($edition in 'Community', 'Professional', 'Enterprise', 'BuildTools') {
        $vs18 = Join-Path ${env:ProgramFiles} "Microsoft Visual Studio\18\$edition"
        $ini = Join-Path $vs18 'Common7\IDE\devenv.isolation.ini'
        if (Test-Path $ini) {
            $verLine = Select-String -Path $ini -Pattern '^InstallationVersion=(.+)$' | Select-Object -First 1
            if ($verLine) { $GeneratorInstance = ($vs18 -replace '\\','/') + ',version=' + $verLine.Matches[0].Groups[1].Value.Trim(); break }
        }
    }
}

$build = Join-Path $OutDir 'build'
if (Test-Path $build) { Remove-Item -Recurse -Force $build }
$cmakeArgs = @('-S', $spec, '-B', $build, '-G', $Generator, '-A', 'x64', "-DSOLVER_DIR=$($solver -replace '\\','/')")
if ($SkipCoreFix -and -not $UpstreamReference) { $cmakeArgs += '-DVSPAERO_NO_CORE_FIX=ON' }
if ($GeneratorInstance) { $cmakeArgs += "-DCMAKE_GENERATOR_INSTANCE=$GeneratorInstance" }
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }
cmake --build $build --config Release --target vspaero -- /m /v:minimal
if ($LASTEXITCODE -ne 0) { throw 'build failed' }

$exe = Join-Path $OutDir 'vspaero.exe'
Copy-Item (Join-Path $build 'solver\Release\vspaero.exe') $exe -Force

$tools = [ordered]@{}
if ($OpenVspToolsDir) {
    foreach ($tool in 'vspviewer.exe', 'vsploads.exe') {
        $tpath = Join-Path $OpenVspToolsDir $tool
        if (Test-Path $tpath) {
            Copy-Item $tpath (Join-Path $OutDir $tool) -Force
            $tools[$tool] = [ordered]@{ source = (Resolve-Path $tpath).Path; sha256 = (Get-FileHash $tpath -Algorithm SHA256).Hash.ToLower() }
        }
    }
}

$nvrtc = 'not installed (-SkipNvrtc); the solver uses an NVRTC 12 DLL found beside vspaero.exe or in System32, else the CPU'
if ($UpstreamReference) {
    $nvrtc = 'not applicable (unmodified upstream reference build)'
} elseif (-not $SkipNvrtc) {
    & (Join-Path $pkgRoot 'get_nvrtc.ps1') -Destination $OutDir
    $manifest = Join-Path $OutDir 'nvrtc.sha256.json'
    $nvrtc = Get-Content -Raw $manifest | ConvertFrom-Json
}

$sha = (Get-FileHash $exe -Algorithm SHA256).Hash.ToLower()
$sources = [ordered]@{}
foreach ($f in 'CMakeLists.txt', 'patches\apply_core_fix.py', 'patches\apply_gpu_accelerator.py', 'patches\apply_list_optimizations.py', 'src\GpuMatvec.C', 'src\GpuMatvec.H') {
    $sources[$f.Replace('\', '/')] = (Get-FileHash (Join-Path $pkgRoot $f) -Algorithm SHA256).Hash.ToLower()
}
$variant = if ($UpstreamReference) { 'upstream-reference' } elseif ($SkipCoreFix) { 'skip-core-fix' } else { 'default' }
[ordered]@{
    project = 'vspaero-gpu'
    variant = $variant
    upstream_tag = $Tag
    upstream_commit = $commit
    patches_applied = @($patchList | ForEach-Object { $_.Replace('\', '/') })
    skip_core_fix = [bool]$SkipCoreFix
    upstream_reference = [bool]$UpstreamReference
    sources_sha256 = $sources
    nvrtc = $nvrtc
    openvsp_tools = $tools
    generator = $Generator
    vspaero_sha256 = $sha
    built_utc = (Get-Date).ToUniversalTime().ToString('o')
} | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 (Join-Path $OutDir 'build.json')

"Built $exe ($variant, $sha)"
