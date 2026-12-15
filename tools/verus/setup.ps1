$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'platform.ps1')
$version = '0.2026.12.13.c2ee748'
# SHA-256 of each platform's archive, as the release page lists them.
$hashes = @{
    'x86-win'     = '71f396cb014bce5a5dbe5cc90e23ad04974131c6d4e3560389dab24e2e3e35d1'
    'arm64-win'   = 'c4637739e21106e192ebb88d8f3eb8544b9930ca2621b1698a041a1872f0d32a'
    'x86-linux'   = '89abcab3d7c28414c3f6b8a438e67a5d1f45d4432e67a6f565130be60d76e865'
    'arm64-linux' = '5911851bd2a2083bf4072359f14d06c57f92c31ab17237f6e75506f3d4dfc5ac'
    'x86-macos'   = '70042d176161d91590d1fc5ba785dcc510ae02ffeec040948108c99a96d2c4ef'
    'arm64-macos' = 'cd4dadc450ecead8bc9b52a7e14f8da43d9d38d4fc57f157a23fc06a08afa6e3'
}
New-Item -ItemType Directory -Force $cache | Out-Null
# Versioned, so a bumped $version downloads afresh instead of failing the old archive's checksum.
$archive = Join-Path $cache "verus-$version-$platform.zip"
if (!(Test-Path $archive)) {
    Invoke-WebRequest "https://github.com/verus-lang/verus/releases/download/release/$version/verus-$version-$platform.zip" -OutFile $archive
}
if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne $hashes[$platform]) {
    throw "Verus archive checksum mismatch: $archive"
}
# Start clean, so files dropped by a newer release do not linger beside it.
if (Test-Path $verusDir) { Remove-Item -Recurse -Force $verusDir }
Expand-Archive -LiteralPath $archive -DestinationPath $cache -Force
if ($os -ne 'win') {
    # Expand-Archive need not keep the archive's execute bits.
    & chmod +x (Join-Path $verusDir 'verus') (Join-Path $verusDir 'rust_verify') (Join-Path $verusDir 'z3') (Join-Path $verusDir 'cargo-verus')
    if ($LASTEXITCODE -ne 0) { throw 'Could not mark the Verus binaries executable' }
}

$toolchain = Get-VerusToolchain
$previousRustupHome = $env:RUSTUP_HOME
try {
    $env:RUSTUP_HOME = Join-Path $cache 'rustup'
    & rustup toolchain install $toolchain --profile minimal --no-self-update
    if ($LASTEXITCODE -ne 0) { throw 'Verus Rust toolchain installation failed' }
} finally {
    $env:RUSTUP_HOME = $previousRustupHome
}
