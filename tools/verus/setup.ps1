$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$cache = Join-Path $root 'cache/verus'
$version = '0.2026.12.13.c2ee748'
$hash = '71f396cb014bce5a5dbe5cc90e23ad04974131c6d4e3560389dab24e2e3e35d1'
New-Item -ItemType Directory -Force $cache | Out-Null
# Versioned, so a bumped $version downloads afresh instead of failing the old archive's checksum.
$archive = Join-Path $cache "verus-$version.zip"
if (!(Test-Path $archive)) {
    Invoke-WebRequest "https://github.com/verus-lang/verus/releases/download/release/$version/verus-$version-x86-win.zip" -OutFile $archive
}
if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne $hash) {
    throw "Verus archive checksum mismatch: $archive"
}
Expand-Archive -LiteralPath $archive -DestinationPath $cache -Force

$previousRustupHome = $env:RUSTUP_HOME
try {
    $env:RUSTUP_HOME = Join-Path $cache 'rustup'
    & rustup toolchain install 1.100.1-x86_64-pc-windows-msvc --profile minimal --no-self-update
    if ($LASTEXITCODE -ne 0) { throw 'Verus Rust toolchain installation failed' }
} finally {
    $env:RUSTUP_HOME = $previousRustupHome
}
