# -Only checks just the files it names, or those under a path it gives (`fcs-raw/`, for
# fcs-raw's own CI), with their mutants.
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
    tiff_reads = 'fcs-raw/src/tiff/reads.rs'
    msb_bits = 'fcs-raw/src/bits/msb.rs'
    huffman = 'fcs-raw/src/bits/huffman.rs'
    packed = 'fcs-raw/src/bits/packed.rs'
    words = 'fcs-raw/src/bits/words.rs'
    rows = 'fcs-raw/src/bits/rows.rs'
    cursor = 'fcs-raw/src/bits/cursor.rs'
    chain_runs = 'fcs-raw/src/bits/chain_runs.rs'
    tiles = 'fcs-raw/src/codecs/tiles.rs'
    jpeg_lines = 'fcs-raw/src/codecs/jpeg_lines.rs'
    bwt = 'fcs-raw/src/codecs/bwt.rs'
    vc5_lines = 'fcs-raw/src/codecs/vc5_lines.rs'
    vc5_wavelet = 'fcs-raw/src/codecs/vc5_wavelet.rs'
    cr3_lines = 'fcs-raw/src/camera/canon/cr3_lines.rs'
    cr3_wavelet = 'fcs-raw/src/camera/canon/cr3_wavelet.rs'
    crw_lines = 'fcs-raw/src/camera/canon/crw_lines.rs'
    raf_lines = 'fcs-raw/src/camera/fuji/raf_lines.rs'
    kodak_lines = 'fcs-raw/src/camera/kodak/lines.rs'
    radc_lines = 'fcs-raw/src/camera/kodak/radc_lines.rs'
    nikon_lines = 'fcs-raw/src/camera/nikon/lines.rs'
    olympus_lines = 'fcs-raw/src/camera/olympus/lines.rs'
    pana_lines = 'fcs-raw/src/camera/panasonic/lines.rs'
    panasonic_v8 = 'fcs-raw/src/camera/panasonic/v8_lines.rs'
    pentax_lines = 'fcs-raw/src/camera/pentax/lines.rs'
    phaseone_lines = 'fcs-raw/src/camera/phaseone/lines.rs'
    samsung_lines = 'fcs-raw/src/camera/samsung/lines.rs'
    x3f_lines = 'fcs-raw/src/camera/sigma/lines.rs'
    sony_lines = 'fcs-raw/src/camera/sony/lines.rs'
}
if ($Only) {
    # pwsh -File passes a,b as one string; an unknown name must fail, not check nothing.
    $wanted = foreach ($one in $Only -split ',') {
        $found = @($files.Keys | Where-Object { $_ -eq $one -or ($one.EndsWith('/') -and $files[$_].StartsWith($one)) })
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
        @('tiles', 'if src_stride < cols || dst_stride < cols {', 'if src_stride < cols {', 'tile copy whose rows run into the next'),
        @('tiles', '        r += 1;', '        r += 2;', 'tile copy that skips rows'),
        @('tiles', 'let at = offset + r * dst_stride;', 'let at = r * dst_stride;', 'tile copy that ignores its offset'),
        @('tiles', '-((b - a + 1) / 2)', '-((b - a) / 2)', 'prediction that halves toward zero'),
        @('tiles', 'let c = out[i - stride - n] as i32;', 'let c = out[i - stride] as i32;', 'prediction that reads the wrong corner sample'),
        @('tiles', 'let a = out[i - n] as i32;', 'let a = out[i - 1] as i32;', 'prediction that takes its left sample from another component'),
        @('tiles', '% 65536) as u16;', '% 65535) as u16;', 'reconstruction that wraps at the wrong modulus'),
        @('laplacian', 'let p_d = raw[idx + width] as i16;', 'let p_d = raw[idx + 1] as i16;', 'Laplacian that reads the wrong neighbour'),
        @('laplacian', '            x += 1;', '            x += 2;', 'Laplacian that skips pixels'),
        @('laplacian', 'if width < 3 || height < 3 || raw.len() > u32::MAX as usize {', 'if width < 3 || height < 3 {', 'Laplacian that accepts images too large for exact sums'),
        @('tiff_reads', 'let b = if little { bytes[at + width - 1 - k] } else { bytes[at + k] };', 'let b = if little { bytes[at + k] } else { bytes[at + width - 1 - k] };', 'TIFF read in the wrong byte order'),
        @('tiff_reads', 'let at = start + i * width;', 'let at = start + i;', 'TIFF array read whose values overlap'),
        @('huffman', 'self.pos += 2;', 'self.pos += 1;', 'bit reader that keeps the stuffed zero byte'),
        @('huffman', '&= (1u64 << (k as u64)) - 1;', '&= 1u64 << (k as u64);', 'bit reader that keeps the wrong bits'),
        @('huffman', 'if code + count > limit {', 'if code + count > limit * 2 {', 'Huffman table whose codes overflow their lengths'),
        @('huffman', 'if code <= self.max_code[len as usize] {', 'if code < self.max_code[len as usize] {', 'Huffman decoder that skips the last code of a length'),
        @('huffman', 'Some((len, symbol)) if len <= 11 =>', 'Some((len, symbol)) if len <= 12 =>', 'Huffman prefix table holding a code longer than its prefix'),
        @('huffman', 'if f != 0 && s <= 15 {', 'if f != 0 && s <= 16 {', 'step whose bits after its code are not counted'),
        @('jpeg_lines', 'if e != 0 && e % 64 <= 16 {', 'if e != 0 {', 'difference taking more bits than were peeked'),
        @('huffman', 'let i = (window >> 5u16) as usize;', 'let i = (window >> 4u16) as usize;', 'Huffman prefix lookup on too many bits'),
        @('packed', 'let b1: u32 = if row.len() - i > 1 {', 'let b1: u32 = if true {', 'bit unpacker that reads past its row'),
        @('packed', 'let step = (bits / 2) as usize;', 'let step = (bits / 4) as usize;', 'bit unpacker that reads its fours twice over'),
        @('packed', 'if row_bits > row_capacity {', 'if false {', 'bit unpacker that accepts rows too short for their samples'),
        @('packed', 'let s2 = ((w >> (64 - 3 * n))', 'let s2 = ((w >> (63 - 3 * n))', 'bit unpacker a bit off in its third sample'),
        @('packed', 'if bits == 0 || bits > 16 {', 'if bits > 16 {', 'bit unpacker that takes a depth of 0'),
        @('bwt', 'start.set(b, at + 1);', 'start.set(b, at);', 'counting sort that puts equal bytes on one row'),
        @('bwt', 'sum += count[b];', 'sum += count[b] / 2;', 'counting sort whose byte values overlap'),
        @('bwt', '        p = next[p] as usize;', '        p = next[origin] as usize;', 'walk that restarts at every step'),
        @('bwt', 'if origin >= last.len() ||', 'if origin > last.len() ||', 'transform that starts on a row past the column'),
        @('cr3_lines', 'if self.at < self.data.len() + SLACK {', 'if true {', 'bit reader whose position grows without bound'),
        @('cr3_lines', '        } else if next < 15 {', '        } else if true {', 'high-pass Rice parameter left unclamped'),
        @('cr3_lines', '        cur[from + i] = v;', '        cur[from + i + 1] = v;', 'run fill that writes one past the run'),
        @('cr3_lines', 'let c0 = if y == 0 || qw == 0 { 0 } else { prev[1] };', 'let c0 = if y == 0 { 0 } else { prev[1] };', 'QP map that reads past a row no values wide'),
        @('cr3_lines', 'if width > usize::MAX / 4 {', 'if false {', 'line decoder whose padded rows can overflow'),
        @('msb_bits', 'if self.pos < self.data.len() + SLACK {', 'if true {', 'shared bit reader whose position grows without bound'),
        @('msb_bits', 'let k = (56 - c) / 8 + 1;', 'let k = (56 - c) / 8 + 2;', 'shared bit reader that loads more bytes than its buffer holds'),
        @('msb_bits', 'let v = (buf >> ((64 - n) as u64)) as u32;', 'let v = (buf >> ((63 - n) as u64)) as u32;', 'shared bit reader that returns one bit too many'),
        @('msb_bits', 'w - top })', 'w - top - top })', 'Nikon difference offset twice'),
        @('nikon_lines', 'let kept = if v < top { v } else { top };', 'let kept = v;', 'Nikon sample written past its curve'),
        @('nikon_lines', 'if m.is_empty() || m.len() > 65537 {', 'if m.is_empty() {', 'Nikon decoder that takes a curve too long to index'),
        @('nikon_lines', 'if (step as u64) * (gaps as u64) > 65536 {', 'if (step as u64) * (gaps as u64) > 131074 {', 'Nikon curve longer than its samples can reach'),
        @('nikon_lines', 'let at = if v <= top { v } else { top };', 'let at = v;', 'Nikon row rebuilt past its curve'),
        @('panasonic_v8', 'lut[codes.len() * 16]', 'lut[codes.len() * 17]', 'Panasonic prefixes read past the table'),
        @('panasonic_v8', 'if b == -32768 && w < wide.len() {', 'if b == -32768 && w <= wide.len() {', 'Panasonic wide difference past the last'),
        @('panasonic_v8', 'diffs.len() / 2 > x', 'diffs.len() / 2 >= x', 'Panasonic pair past its differences'),
        @('pana_lines', 'if at == 0 && out.len() - i >= per_word {', 'if at == 0 {', 'Panasonic word written past the image'),
        @('tiles', 'last[j] = last[j].wrapping_add(row[k + j]);', 'last[j] = last[j].wrapping_add(row[k]);', 'sums that add another component'),
        @('cr3_lines', 'if have < 64 && at + 8 <= data.len() {', 'if have < 64 && at + 7 <= data.len() {', 'CR3 word loaded past its data'),
        @('pentax_lines', 'let first = (code >> free << free) as usize;', 'let first = code as usize;', 'Pentax table that fills past its end'),
        @('msb_bits', 'let fits = 1 <= len && len <= 12 && s <= 15;', 'let fits = 1 <= len && len <= 12;', 'step whose bits after its code are not counted'),
        @('chain_runs', 'if have < 2 * STEP {', 'if have < STEP {', 'bulk decoder that takes bits it has not buffered'),
        @('chain_runs', 'at + 8 <= data.len()', 'at + 7 <= data.len()', 'bulk decoder that loads past its data'),
        @('chain_runs', 'let pairs = out.len() / 2 * 2;', 'let pairs = out.len();', 'bulk decoder that writes past its output'),
        @('olympus_lines', '    if bits.count < 32 {', '    if bits.count < 16 {', 'Olympus code that takes bits it has not buffered'),
        @('sony_lines', 'out.set(row * w + col, sum as u16);', 'out.set(row * w + col + 1, sum as u16);', 'Sony column decoder that writes past its column'),
        @('panasonic_v8', 'if sw < 2 || sw % 2 != 0 || sw > width - sum {', 'if sw < 2 || sw % 2 != 0 {', 'Panasonic strips that overrun the image width'),
        @('panasonic_v8', 'if l == len && code >> len == 0 {', 'if l == len {', 'Panasonic code that fills past its table'),
        @('x3f_lines', 'let first = ((code & ((1u32 << l) - 1)) << spare) as usize;', 'let first = (code << spare) as usize;', 'X3F short code that fills past its table'),
        @('cursor', 'if n > self.data.len() * 8 - self.at {', 'if n > self.data.len() * 8 {', 'X3F reader that skips past its data'),
        @('x3f_lines', 'let (len, value) = self.short[(next >> 20u32) as usize];', 'let (len, value) = self.short[(next >> 19u32) as usize];', 'X3F lookup on a 13-bit prefix'),
        @('x3f_lines', 'if first >= out.len() || at >= out.len() - first {', 'if first >= out.len() {', 'X3F plane that writes past its image'),
        @('x3f_lines', 'if dst < size {', 'if dst <= size {', 'X3F CAMF packer that writes past its block'),
        @('x3f_lines', 'if b.len() < 2 || m > b.len() - 2 {', 'if b.len() < 2 {', 'X3F mapping that reads past its table'),
        @('radc_lines', 'self.pos = if self.pos + 4 <= self.data.len() + SLACK {', 'self.pos = if true {', 'RADC reader that runs on past its slack'),
        @('radc_lines', '(a[up + x] as i32 + a[here + x + 1] as i32) / 2', '(a[up + x] as i32 + a[here + x + 2] as i32) / 2', 'RADC chroma prediction that reads past its row'),
        @('radc_lines', 'let n = if col > 2 { (rd.sym(lut, 9) + 1).max(1) } else { 1 };', 'let n = if col > 2 { rd.sym(lut, 9) + 1 } else { 1 };', 'RADC run of length 0 that never ends'),
        @('radc_lines', 'let x = col + 1 - k % 2;', 'let x = col + 2 - k % 2;', 'RADC cell past its column pair'),
        @('radc_lines', 'while i < h', 'while i <= h', 'RADC line that writes one sample too many'),
        @('radc_lines', 'let b = if x + 1 < width { x + 1 } else { x - 1 };', 'let b = x + 1;', 'RADC interpolation that reads past its row'),
        @('radc_lines', 'if width < 4 || width > 768 || width % 2 != 0 || height > 512 || height % 4 != 0 {', 'if width < 4 || width % 2 != 0 || height > 512 || height % 4 != 0 {', 'RADC decoder that takes rows wider than its planes'),
        @('vc5_lines', 'if code >> len != 0 {', 'if false {', 'VC-5 codebook that takes a codeword wider than its bits'),
        @('vc5_wavelet', '|| ow > 2 * w || 2 * w > ow + 1 {', '|| ow > 2 * w || 2 * w > ow + 3 {', 'VC-5 level narrower than the one below it'),
        @('vc5_wavelet', '(r, r - 1, r - 2)', '(r, r - 1, r + 1)', 'VC-5 filter that reads past its last row'),
        @('vc5_wavelet', 'if w < 3 || high.len() != w', 'if w < 2 || high.len() != w', 'VC-5 level too narrow for its filter'),
        @('cr3_wavelet', '    if m == 0 || lw < m - m / 2 || hw < skip {', '    if m == 0 || hw < skip {', 'CR3 line that reads past short low-pass values'),
        @('cr3_wavelet', '        high[start + n - 1]', '        high[start + n]', 'CR3 line that clamps one past its high-pass values'),
        @('cr3_wavelet', '        bottom - 1', '        bottom', 'CR3 column pass that mirrors past the last row'),
        @('cr3_wavelet', 'while i < m / 2 && i + 1 < lw && i + 1 < n', 'while i < m / 2 && i + 1 < lw && i < n', 'CR3 line that takes a neighbour value it was not given'),
        @('cr3_wavelet', '    if low.len() != w || above.len() != w || below.len() != w {', '    if above.len() != w || below.len() != w {', 'CR3 even row that trusts its low row to be long enough'),
        @('vc5_wavelet', 'if 2 * c + 1 < ow {', 'if 2 * c + 1 <= ow {', 'VC-5 odd column past its row'),
        @('vc5_wavelet', 'while x < w', 'while x <= w', 'VC-5 vertical filter past its row'),
        @('vc5_lines', 'let (size, count, value) = self.short[(next >> 20u32) as usize];', 'let (size, count, value) = self.short[(next >> 19u32) as usize];', 'VC-5 lookup on a 13-bit prefix'),
        @('vc5_lines', 'if samples > band.len() - filled {', 'if samples > band.len() {', 'VC-5 run that passes the end of its band'),
        @('vc5_lines', 'if count > band.len() - filled {', 'if count > band.len() {', 'VC-5 run of a loaded word that passes the end of its band'),
        @('vc5_lines', 'if bits.at / 8 + 8 <= bits.data.len() {', 'if bits.at / 8 + 7 <= bits.data.len() {', 'VC-5 word loaded past the end of its tile'),
        @('vc5_lines', 'book.signed[(word >> 52u64) as usize]', 'book.signed[(word >> 51u64) as usize]', 'VC-5 signed lookup on a 13-bit prefix'),
        @('vc5_lines', '} else if size <= 32 {', '} else if size <= 33 {', 'VC-5 codebook that takes a 33-bit codeword'),
        @('vc5_lines', 'while i < band.len()', 'while i <= band.len()', 'VC-5 lowpass band that writes one past its end'),
        @('words', 'self.at = if self.at + 4 <= len + SLACK { self.at + 4 } else { len + SLACK };', 'self.at = self.at + 4;', 'word reader that runs on past its slack'),
        @('words', 'if self.at <= len && len - self.at >= 4 {', 'if self.at <= len {', 'word reader that reads a partial word past the end'),
        @('samsung_lines', 'let i = row * w + col + c;', 'let i = row * w + col + c + 16;', 'Samsung 32770 sample past the slack'),
        @('samsung_lines', 'if c >> l != 0 {', 'if false {', 'Samsung 32772 code that fills past its table'),
        @('samsung_lines', 'while tab + 16 <= w', 'while tab + 15 <= w', 'Samsung 32773 block past the row'),
        @('samsung_lines', 'if i < out.len() { out[i] as i64 } else { 0 }', 'if i <= out.len() { out[i] as i64 } else { 0 }', 'Samsung 32773 predictor past the image'),
        @('jpeg_lines', 'return Ok(32768);', 'return Ok(32769);', 'lossless JPEG difference past 32768'),
        @('jpeg_lines', 'if n == 0 || stride < n {', 'if n == 0 {', 'lossless JPEG rows narrower than a pixel'),
        @('jpeg_lines', 'out[i - stride]', 'out[i + stride]', 'subsampled JPEG prediction from below'),
        @('jpeg_lines', 'let k = col % n;', 'let k = col % (n + 1);', 'subsampled JPEG component past its tables'),
        @('raf_lines', 'if code > coding.range {', 'if code > 2 * coding.range {', 'RAF residual past the sample range'),
        @('raf_lines', 'if zeros < SHORT {', 'if zeros < SHORT + 8 {', 'RAF code past the eight bytes it was read from'),
        @('raf_lines', 'limit: 4 * sample_bits - bits - 1,', 'limit: 4 * sample_bits - bits + 1,', 'RAF escape past 63 zeros'),
        @('raf_lines', 'let (pos, states) = (even - 7, states + CONTEXTS);', 'let (pos, states) = (even - 7, states + 2 * CONTEXTS);', 'RAF context past its state table'),
        @('raf_lines', 'let row = 2 + if colour == 1 { y } else { y / 2 };', 'let row = 2 + y;', 'RAF sample past its colour rows'),
        @('raf_lines', '(16 * stride, 13 * stride)', '(17 * stride, 13 * stride)', 'RAF row copy past the buffer'),
        @('raf_lines', 'if self.count == 64 {', 'if self.count == 65 {', 'RAF state count past 64'),
        @('raf_lines', 'let first = 41 + 5 * precision as i32;', 'let first = 41 + 6 * precision as i32;', 'RAF smooth context past its line''s'),
        @('raf_lines', 'shift[i] = if inside { 1 } else { 2 };', 'shift[i] = 1;', 'RAF odd prediction past 16 bits'),
        @('pana_lines', 'let byte = ((at >> 3u32) ^ 0x3ff0) as usize;', 'let byte = ((at >> 3u32) ^ 0x7ff0) as usize;', 'Panasonic byte past its block'),
        @('pana_lines', '            if i == 0 {', '            if i == 1 {', 'Panasonic predictor never reset'),
        @('pana_lines', 'let per_word = (128 / bits.max(1)) as usize;', 'let per_word = (129 / bits.max(1)) as usize;', 'Panasonic samples past their word'),
        @('pana_lines', 'if bits == 12 { (8, 4) } else { (10, 3) };', 'if bits == 12 { (8, 5) } else { (10, 3) };', 'Panasonic format 6 block past 128 bits'),
        @('pana_lines', 'while k < out.len() / 14', 'while k <= out.len() / 14', 'Panasonic group written past the image'),
        @('pana_lines', 'let word = whole_word(data, b * 16);', 'let word = whole_word(data, b * 16 + 1);', 'Panasonic format 6 byte past the data'),
        @('phaseone_lines', 'len[c] = LENGTHS[(zeros - 1) * 2 + b as usize];', 'len[c] = LENGTHS[zeros * 2 + b as usize];', 'Phase One length past its table'),
        @('phaseone_lines', 'return (last + bit(bits)).min(SV2_LITERAL);', 'return last + bit(bits);', 'Phase One Sv2 range past literal'),
        @('phaseone_lines', 'if zeros >= 6 || bit(bits) != 0 {', 'if zeros >= 7 || bit(bits) != 0 {', 'Phase One Sv2 prefix past its table'),
        @('phaseone_lines', 'let (p, n) = (i % 2, range[i % 2]);', 'let (p, n) = (i % 2, range[i % 3]);', 'Phase One Sv2 parity past its ranges'),
        @('phaseone_lines', 'if x + k < w {', 'if x + k <= w {', 'Hasselblad sample past its row'),
        @('kodak_lines', 'if size / 2 > data.len() - at {', 'if size / 2 > data.len() {', 'Kodak lengths past the data'),
        @('kodak_lines', 'if lens[i] > 12 {', 'if lens[i] > 13 {', 'Kodak difference past 12 bits'),
        @('kodak_lines', '                    e += 8;', '                    e += 9;', 'Kodak stored block short of its samples'),
        @('kodak_lines', 'if 4 > data.len() - at {', 'if 3 > data.len() - at {', 'Kodak word past the data'),
        @('crw_lines', 'if len == 0 {', 'if len == 1 {', 'CRW zero-length code consumed'),
        @('crw_lines', 'if len > 0 {', 'if len >= 0 {', 'CRW zero-bit difference read'),
        @('crw_lines', 'if i < 64 {', 'if i < 65 {', 'CRW difference past its block'),
        @('crw_lines', 'let nb = m * w / 64;', 'let nb = m * w / 63;', 'CRW block past its strip'),
        @('crw_lines', 'let p = k % 2;', 'let p = k % 3;', 'CRW parity past its bases'),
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
