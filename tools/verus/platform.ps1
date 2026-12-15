# Dot-sourced by setup.ps1 and check.ps1: which Verus build this machine runs and where it lives.
# RuntimeInformation, not $IsWindows, so Windows PowerShell 5.1 works too.
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$cache = Join-Path $root 'cache/verus'
$runtime = [Runtime.InteropServices.RuntimeInformation]
$arch = if ($runtime::OSArchitecture -eq 'Arm64') { 'arm64' } else { 'x86' }
$os = if ($runtime::IsOSPlatform([Runtime.InteropServices.OSPlatform]::Windows)) { 'win' }
    elseif ($runtime::IsOSPlatform([Runtime.InteropServices.OSPlatform]::OSX)) { 'macos' }
    else { 'linux' }
$platform = "$arch-$os"
$verusDir = Join-Path $cache "verus-$platform"

# The Rust toolchain this Verus build was compiled against, as its version.json records it.
function Get-VerusToolchain {
    $info = Get-Content -Raw (Join-Path $verusDir 'version.json') | ConvertFrom-Json
    return ($info.verus.toolchain -split ' ')[0]
}
