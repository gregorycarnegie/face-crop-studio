#requires -Version 7.3
# Run from any directory. CUDA is explicit so a requested GPU check cannot silently skip.
[CmdletBinding()]
param([switch] $Cuda)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    Write-Host 'Checking the application CUDA fingerprint'
    zig run tools/cuda/build_kernels.zig -- --check

    Write-Host 'Checking training PTX against the Zig sources'
    foreach ($model in 'refiner', 'scrfd') {
        $base = "tools/dataset/gpu/${model}_kernels"
        $artifact = New-TemporaryFile
        try {
            zig build-obj -target nvptx64-cuda '-mcpu=sm_80' -O ReleaseFast "$base.zig" -fno-emit-bin "-femit-asm=$($artifact.FullName)"
            # Windows checkouts can have CRLF even when the compiler emits LF.
            $expected = Get-Content -LiteralPath "$base.ptx" -Raw
            $actual = Get-Content -LiteralPath $artifact.FullName -Raw
            if (!$actual -or $actual.Replace("`r`n", "`n") -cne $expected.Replace("`r`n", "`n")) {
                throw "Stale $base.ptx. Rebuild it using the command at the top of $base.zig."
            }
        } finally {
            Remove-Item -LiteralPath $artifact.FullName
        }
    }

    Write-Host 'Running dataset and Rust safety tests'
    $link = @()
    if (!$IsWindows) { $link += '-lc' }
    zig test @link tools/dataset/tests.zig
    cargo test --locked --manifest-path tools/safety/Cargo.toml --lib --quiet

    if ($Cuda) {
        Write-Host 'Running CUDA gradient and training regressions'
        zig test @link tools/dataset/check_scrfd_grads.zig -O ReleaseSafe
        zig test @link tools/dataset/check_scrfd_training.zig -O ReleaseSafe
    } else {
        Write-Host 'Type-checking CUDA tests and running the CPU gradient comparator'
        zig test @link tools/dataset/check_scrfd_grads.zig -O ReleaseSafe -fno-emit-bin
        zig test @link tools/dataset/check_scrfd_training.zig -O ReleaseSafe -fno-emit-bin
        zig test @link tools/dataset/check_scrfd_grads.zig -O ReleaseSafe --test-filter 'gradient comparison'
        Write-Host 'CPU checks passed. Use -Cuda to also run the NVIDIA tests.'
    }
} finally {
    Pop-Location
}
