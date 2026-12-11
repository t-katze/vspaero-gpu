# Place NVIDIA's NVRTC 12.8 runtime DLLs (nvrtc64_120_0.dll, nvrtc-builtins64_128.dll) beside
# vspaero.exe so the GPU solver compiles its kernels at run time without a CUDA Toolkit install.
# NVRTC 12.x supports Pascal (sm_61) through Blackwell (CUDA 13 dropped sm_5x/6x/70).
# Wheel source: PyPI nvidia-cuda-nvrtc-cu12 12.8.93 (NVIDIA CUDA Toolkit EULA), SHA-256 verified.
# The DLLs are extracted only from the verified wheel. nvrtc.sha256.json (written next to them)
# records the wheel and the DLL hashes; DLLs already in -Destination are reused only if they match
# that record, otherwise they are replaced from the verified wheel.
param(
    [Parameter(Mandatory = $true)][string]$Destination,
    [string]$CacheDir = ''
)
$ErrorActionPreference = 'Stop'
$wheelName = 'nvidia_cuda_nvrtc_cu12-12.8.93-py3-none-win_amd64.whl'
# URL and SHA-256 as published by PyPI (https://pypi.org/pypi/nvidia-cuda-nvrtc-cu12/12.8.93/json).
$url = 'https://files.pythonhosted.org/packages/45/51/52a3d84baa2136cc8df15500ad731d74d3a1114d4c123e043cb608d4a32b/' + $wheelName
$sha256 = '7a4b6b2904850fe78e0bd179c4b655c404d4bb799ef03ddc60804247099ae909'
$need = @('nvrtc64_120_0.dll', 'nvrtc-builtins64_128.dll')
New-Item -ItemType Directory -Force $Destination | Out-Null
$manifest = Join-Path $Destination 'nvrtc.sha256.json'

function Test-Installed {
    if (-not (Test-Path $manifest)) { return $false }
    $m = Get-Content -Raw $manifest | ConvertFrom-Json
    if ($m.wheel_sha256 -ne $sha256) { return $false }
    foreach ($f in $need) {
        $p = Join-Path $Destination $f
        if (-not (Test-Path $p)) { return $false }
        if ((Get-FileHash $p -Algorithm SHA256).Hash.ToLower() -ne $m.dll_sha256.$f) { return $false }
    }
    return $true
}

if (Test-Installed) {
    "NVRTC 12.8 already present in $Destination (verified against nvrtc.sha256.json)"
    exit 0
}

if (-not $CacheDir) { $CacheDir = Join-Path $env:LOCALAPPDATA 'vspaero-gpu-nvrtc-cache' }
New-Item -ItemType Directory -Force $CacheDir | Out-Null
$whl = Join-Path $CacheDir $wheelName
if (-not (Test-Path $whl)) {
    "Downloading nvidia-cuda-nvrtc-cu12 12.8.93..."
    Invoke-WebRequest -Uri $url -OutFile $whl
}
$got = (Get-FileHash $whl -Algorithm SHA256).Hash.ToLower()
if ($got -ne $sha256) {
    Remove-Item $whl -Force -ErrorAction SilentlyContinue
    throw "NVRTC wheel SHA-256 mismatch: got $got, expected $sha256"
}
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::OpenRead($whl)
try {
    foreach ($entry in $zip.Entries) {
        if ($entry.FullName -match '^nvidia/cuda_nvrtc/bin/([^/]+\.dll)$') {
            $dst = Join-Path $Destination $Matches[1]
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dst, $true)
        }
    }
} finally { $zip.Dispose() }
$hashes = [ordered]@{}
foreach ($f in $need) {
    $p = Join-Path $Destination $f
    if (-not (Test-Path $p)) { throw "Missing $f after extracting NVRTC wheel" }
    $hashes[$f] = (Get-FileHash $p -Algorithm SHA256).Hash.ToLower()
}
[ordered]@{
    package = 'nvidia-cuda-nvrtc-cu12 12.8.93'
    wheel = $wheelName
    wheel_sha256 = $sha256
    dll_sha256 = $hashes
} | ConvertTo-Json | Set-Content -Encoding utf8 $manifest
"Installed NVRTC 12.8 DLLs into $Destination (from the verified wheel)"
