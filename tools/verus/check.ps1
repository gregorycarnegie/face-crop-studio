# -Only checks just the files it names, with their mutants.
param([string[]] $Only)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'platform.ps1')
$verus = Join-Path $verusDir $(if ($os -eq 'win') { 'verus.exe' } else { 'verus' })
if (!(Test-Path $verus)) { throw 'Run tools/verus/setup.ps1 first' }

function Update-SourceOnce([string] $source, [string] $before, [string] $after) {
    if (($source.Split(@($before), [StringSplitOptions]::None).Length - 1) -ne 1) {
        throw "Expected exactly one source anchor: $before"
    }
    return $source.Replace($before, $after)
}

# Production files Verus checks, each in a wrapper crate that holds it, and the files its
# `crate::` paths name, at the module paths they have in their own crate.
$files = [ordered]@{
    output = 'fcs-core/src/cpu/output.rs'
    unpack = 'fcs-utils/src/image_utils/unpack.rs'
    avif_boxes = 'fcs-utils/src/image_utils/avif_boxes.rs'
    laplacian = 'fcs-utils/src/quality/laplacian.rs'
    turn = 'fcs-video/src/turn.rs'
}
if ($Only) {
    # pwsh -File passes a,b as one string; an unknown name must fail, not check nothing.
    $wanted = foreach ($one in $Only -split ',') {
        $found = @($files.Keys | Where-Object { $_ -eq $one })
        if (!$found) { throw "Unknown Verus file: $one" }
        $found
    }
    foreach ($name in @($files.Keys)) { if ($wanted -notcontains $name) { $files.Remove($name) } }
}

# The files a source's `crate::` paths name outside its tests and comments, and those they
# name in turn.
function Add-Used([string] $src, [string] $file, [Collections.Specialized.OrderedDictionary] $modules) {
    $source = ([IO.File]::ReadAllText($file) -split '#\[cfg\(test\)\]')[0] -replace '//.*'
    foreach ($use in [regex]::Matches($source, '\bcrate::([\w:]+)')) {
        $parts = @($use.Groups[1].Value -split '::' | Where-Object { $_ })
        for ($n = $parts.Count; $n -gt 0; $n--) {
            $module = $parts[0..($n - 1)] -join '/'
            $path = "$src/$module.rs"
            if (!(Test-Path $path)) { continue }
            if (!$modules.Contains($module)) {
                $modules[$module] = $path
                Add-Used $src $path $modules
            }
            break
        }
    }
}
# The nested `mod` lines for module paths below $prefix.
function Get-ModuleTree([Collections.Specialized.OrderedDictionary] $modules, [string] $prefix) {
    $below = @($modules.Keys | Where-Object { $_.StartsWith($prefix) })
    foreach ($name in $below | ForEach-Object { $_.Substring($prefix.Length).Split('/')[0] } | Select-Object -Unique) {
        $path = $modules["$prefix$name"]
        if ($path) { "#[path = `"$($path.Replace('\', '/'))`"]`npub(crate) mod $name;" }
        else { "pub(crate) mod $name {`n$(Get-ModuleTree $modules "$prefix$name/")`n}" }
    }
}
function Write-Wrapper([string] $name, [string] $modulePath) {
    $crate, $module = $files[$name] -split '/src/'
    $modules = [ordered]@{ ($module -replace '\.rs$') = $modulePath }
    Add-Used (Join-Path $root "$crate/src") $modulePath $modules
    $wrapperPath = Join-Path $cache "$name-wrapper.rs"
    [IO.File]::WriteAllText($wrapperPath, ((Get-ModuleTree $modules '') -join "`n"))
    return $wrapperPath
}

$previousRustupHome = $env:RUSTUP_HOME
$previousToolchain = $env:RUSTUP_TOOLCHAIN
try {
    $env:RUSTUP_HOME = Join-Path $cache 'rustup'
    $env:RUSTUP_TOOLCHAIN = Get-VerusToolchain
    foreach ($name in $files.Keys) {
        & $verus --crate-type lib --no-cheating (Write-Wrapper $name (Join-Path $root $files[$name]))
        if ($LASTEXITCODE -ne 0) { throw "Production verification failed: $($files[$name])" }
    }

    # Each broken function must fail verification, not merely produce a Rust syntax error.
    $mutants = @(
        @('output', '        x += 1;', '        x += 2;', 'upsampled row that skips output slots'),
        @('output', 'e += 1;', 'e += 2;', 'indexed writer that skips output slots'),
        @('output', 'ox += 4;', 'ox += 5;', 'tiled row that skips output slots'),
        @('output', 'while 4 <= hi - ox', 'while ox < hi', 'tiled row that calls quad outside the interior'),
        @('output', 'p += 1;', 'p += 2;', 'dense tile that skips output columns'),
        @('output', 'while ox < len', 'while ox + 1 < len', 'dense row that skips its last column'),
        @('output', 'while P <= hi - ox', 'while ox < hi', 'dense row that tiles outside the interior'),
        @('output', 'while ox < hi', 'while ox < len', 'dense row that runs unchecked pixels outside the interior'),
        @('unpack', 'if stride < row_bytes {', 'if false {', 'row copy that lets rows overlap'),
        @('unpack', 'if height == 0 {', 'if height <= 1 {', 'row copy that skips a one-row image'),
        @('unpack', 'y += 1;', 'y += 2;', 'row copy that skips rows'),
        @('unpack', 'let at = y * stride;', 'let at = y * row_bytes;', 'row copy that ignores the stride'),
        @('laplacian', 'let p_d = raw[idx + width] as i16;', 'let p_d = raw[idx + 1] as i16;', 'Laplacian that reads the wrong neighbour'),
        @('laplacian', '            x += 1;', '            x += 2;', 'Laplacian that skips pixels'),
        @('laplacian', 'if width < 3 || height < 3 || raw.len() > u32::MAX as usize {', 'if width < 3 || height < 3 {', 'Laplacian that accepts images too large for exact sums'),
        @('avif_boxes', 'if size < header || size > to - at {', 'if size > to - at {', 'box parser that accepts a size smaller than its header'),
        @('avif_boxes', 'if te - at < id_len + 1 {', 'if te - at < id_len {', 'association reader that reads past the ipma box'),
        @('avif_boxes', 'if n * entry_len > te - start {', 'if n * entry_len > len - start {', 'association sort that writes past the ipma box'),
        @('avif_boxes', 'while r < 4', 'while r < 3', 'association sort that drops the last rank'),
        @('avif_boxes', 'out.push(b[a + 1]);', 'out.push(b[a]);', 'association sort that splits two-byte entries'),
        @('turn', '            (sy, h - 1 - tx)', '            (h - 1 - tx, sy)', 'quarter turn that reads the wrong pixel'),
        @('turn', 'let tx = if mirror { sw - 1 - sx } else { sx };', 'let tx = sx;', 'turn that ignores the mirror'),
        @('turn', 'copy_from_slice(&rows[sy][0..rw])', 'copy_from_slice(&rows[0][0..rw])', 'unturned copy that repeats the first row'),
        @('turn', 'if out.len() != w * h * 4 {', 'if out.len() < w * h * 4 {', 'frame fill that accepts an output of the wrong size'),
        @('turn', '        sy += 1;', '        sy += 2;', 'frame fill that skips rows')
    )
    foreach ($m in $mutants) {
        if (!$files.Contains($m[0])) { continue }
        $source = [IO.File]::ReadAllText((Join-Path $root $files[$m[0]])).Replace("`r`n", "`n")
        $mutantPath = Join-Path $cache "$($m[0])-mutant.rs"
        # Its own, so that runs for different files can go side by side.
        $log = Join-Path $cache "$($m[0])-mutation.log"
        [IO.File]::WriteAllText($mutantPath, (Update-SourceOnce $source $m[1] $m[2]))
        $mutantWrapperPath = Write-Wrapper $m[0] $mutantPath
        $ErrorActionPreference = 'Continue'
        & $verus --crate-type lib --no-cheating $mutantWrapperPath *> $log
        $ErrorActionPreference = 'Stop'
        if ($LASTEXITCODE -eq 0) { throw "Verus accepted a $($m[3])" }
        if (!(Select-String -Path $log -Pattern 'invariant not satisfied|postcondition not satisfied|precondition not satisfied|precondition not met: index in bounds|assertion failed|requires not satisfied|callee\.requires|decreases not satisfied' -Quiet)) {
            Get-Content $log
            throw "Mutation failed for an unexpected reason: $($m[3])"
        }
        Write-Output "Verus rejected the $($m[3])"
    }
} finally {
    $env:RUSTUP_HOME = $previousRustupHome
    $env:RUSTUP_TOOLCHAIN = $previousToolchain
}
# The expected mutant failure must not become the calling CI shell's exit code.
exit 0
