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

    Write-Host 'Checking which jobs the CUDA runner accepts'
    $payload = New-TemporaryFile
    $before = $env:GITHUB_REPOSITORY, $env:GITHUB_EVENT_NAME, $env:GITHUB_EVENT_PATH
    try {
        $own = 'gregorycarnegie/face-crop-studio'
        foreach ($case in @(
            @($own, 'push', $own, 0), @($own, 'workflow_dispatch', $own, 0), @($own, 'pull_request', $own, 0),
            @($own, 'pull_request', 'someone/face-crop-studio', 1), @($own, 'pull_request', $null, 1),
            @($own, 'pull_request_target', $own, 1), @('someone/face-crop-studio', 'push', $own, 1)
        )) {
            @{ pull_request = @{ head = @{ repo = @{ full_name = $case[2] } } } } | ConvertTo-Json -Depth 5 | Set-Content $payload
            $code = & {
                $PSNativeCommandUseErrorActionPreference = $false
                $env:GITHUB_REPOSITORY, $env:GITHUB_EVENT_NAME, $env:GITHUB_EVENT_PATH = $case[0], $case[1], $payload.FullName
                pwsh -NoProfile -File tools/cuda/runner/job-started.ps1 | Out-Null
                $LASTEXITCODE
            }
            if ($code -ne $case[3]) { throw "The runner's hook gave $code, not $($case[3]), for: $case" }
        }
    } finally {
        $env:GITHUB_REPOSITORY, $env:GITHUB_EVENT_NAME, $env:GITHUB_EVENT_PATH = $before
        Remove-Item -LiteralPath $payload
    }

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
    $dataset = @('build', '--build-file', 'tools/dataset/build.zig')
    zig @dataset test
    cargo test --locked --manifest-path tools/safety/Cargo.toml --lib --quiet

    if ($Cuda) {
        Write-Host 'Running CUDA gradient and training regressions'
        zig @dataset test-cuda -Doptimize=ReleaseSafe
    } else {
        Write-Host 'Type-checking CUDA tests and running the CPU gradient comparator'
        zig @dataset test-cuda-build -Doptimize=ReleaseSafe
        zig @dataset test-cuda -Doptimize=ReleaseSafe '-Dtest-filter=gradient comparison'
        Write-Host 'CPU checks passed. Use -Cuda to also run the NVIDIA tests.'
    }
} finally {
    Pop-Location
}
