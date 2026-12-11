# tuned/win-build.ps1 <variant> -Toolkit cu134 [-Msvc 14.44] [-Step build|test] -- the Windows
# launcher for tuned/build.py (-Step build, the default) and tuned/full_test.py (-Step test):
# sets up the toolchain, then runs the Python step. All decisions (variant, toolkit, flags,
# label) are the Python's; this file only builds the environment.
#
#   pwsh -File tuned/win-build.ps1 rtx50-win -Toolkit cu134
#   pwsh -File tuned/win-build.ps1 rtx50-win -Toolkit cu134 -Step test
#
# For -Step test, an unset HF_TOKEN is loaded from ~/.secrets/env/huggingface.env with the
# dotfiles' Use-Secret (the pwsh side of bash's `hf enable`), so the model downloads are
# authenticated; without that file they run anonymously.
#
# Toolchain: the dotfiles env profile's `envon msvc:<ver>,cuda:<x.y>` (cl, link, INCLUDE, LIB,
# nvcc), plus the CMake and Ninja bundled with the same Visual Studio that holds that MSVC
# (found from cl.exe's path; neither is otherwise on PATH). MSVC 14.44 by default: the
# 14.50 toolset of VS 2026 is avoided, as for the other native-Windows builds.
param(
    [Parameter(Mandatory)][string]$Variant,
    [Parameter(Mandatory)][string]$Toolkit,
    [string]$Msvc = '14.44',
    [ValidateSet('build', 'test')][string]$Step = 'build'
)
$ErrorActionPreference = 'Stop'

if ($Toolkit -notmatch '^cu(\d+)(\d)$') { throw "toolkit '$Toolkit' is not cu<major><minor> (e.g. cu134)" }
$cudaVer = "$($Matches[1]).$($Matches[2])"

. "$HOME\gh\dotfiles\windows\profile.d\10-envprofile.ps1"
envon "msvc:$Msvc,cuda:$cudaVer" | Out-Null

$cl = (Get-Command cl.exe -ErrorAction Stop).Source
$vsRoot = $cl -replace '\\VC\\Tools\\MSVC\\.*$', ''
# nvcc takes its host STL headers from the Visual Studio install's DEFAULT toolset unless
# VCToolsInstallDir/VCToolsVersion name one, even when cl.exe on PATH and INCLUDE are 14.44
# (envon sets neither). Under VS 2026 that mixed 14.50's <algorithm> into the .cu objects and
# the 14.44 link failed on __std_rotate (2026-12-09). vcvars sets both; so must we.
$toolsDir = $cl -replace '\\bin\\Host[^\\]+\\[^\\]+\\cl\.exe$', ''
$env:VCToolsInstallDir = "$toolsDir\"
$env:VCToolsVersion = Split-Path $toolsDir -Leaf
$cmakeDir = Join-Path $vsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake'
foreach ($d in "$cmakeDir\CMake\bin", "$cmakeDir\Ninja") {
    if (-not (Test-Path -LiteralPath $d)) { throw "$d not found (CMake/Ninja of $vsRoot)" }
}
$env:PATH = "$cmakeDir\CMake\bin;$cmakeDir\Ninja;$env:PATH"
$env:CUDA_TAG = $Toolkit
$env:CUDA_HOME = $null

Write-Host "[tuned/win-build] cl=$cl"
Write-Host "[tuned/win-build] cmake=$((Get-Command cmake.exe).Source) ninja=$((Get-Command ninja.exe).Source)"
if ($Step -eq 'test') {
    $hfEnv = Join-Path $HOME '.secrets\env\huggingface.env'
    if (-not $env:HF_TOKEN -and (Test-Path -LiteralPath $hfEnv)) {
        . "$HOME\gh\dotfiles\windows\profile.d\01-env.ps1"
        Use-Secret huggingface
    }
    & python3 (Join-Path $PSScriptRoot 'full_test.py') $Variant
} else {
    & python3 (Join-Path $PSScriptRoot 'build.py') $Variant
}
exit $LASTEXITCODE
