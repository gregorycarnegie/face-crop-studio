//! Samsung's three compressed SRW line loops, checked by tools/verus: every sample read or
//! written lies in the image, the readers never leave the file, and nothing overflows; sums
//! wrap as the release build did.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(
    clippy::manual_range_contains,
    clippy::question_mark,
    clippy::manual_is_multiple_of
)]

use crate::bits::words::Words;
#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Why the image could not be decoded.
#[derive(Debug, PartialEq, Eq)]
pub enum Fault {
    /// Fewer row starts than rows.
    Table,
    /// A row starting past the end of the file.
    Outside,
    /// The data ends before the image does.
    Short,
    /// A code the table lacks.
    Code,
    /// Sizes too large to count.
    Size,
}

/// `n` copies of `v`.
fn filled<T: Copy>(n: usize, v: T) -> (out: Vec<T>)
    ensures
        out.len() == n,
        forall|i: int| 0 <= i < n ==> #[trigger] out[i] == v,
{
    let mut out = Vec::with_capacity(n);
    while out.len() < n
        invariant
            out.len() <= n,
            forall|i: int| 0 <= i < out.len() ==> #[trigger] out[i] == v,
        decreases n - out.len(),
    {
        out.push(v);
    }
    out
}

/// `w * h`, when it and a few rows' slack can be counted.
pub fn area(w: usize, h: usize) -> (a: Option<usize>)
    ensures
        a matches Some(a) ==> a == w * h && w <= usize::MAX / 8 && a <= usize::MAX - 64,
{
    if w > usize::MAX / 8 {
        return None;
    }
    let room = usize::MAX - 64;
    if w > 0 && h > room / w {
        return None;
    }
    proof {
        if w > 0 {
            assert(w * h <= room) by (nonlinear_arith) requires w > 0, h <= room / w;
        } else {
            assert(w * h == 0) by (nonlinear_arith) requires w == 0;
        }
    }
    Some(w * h)
}

/// The `n`-bit two's-complement number in the low bits of `v`.
fn signed(v: u32, n: u32) -> i32
    requires
        1 <= n <= 32,
{
    ((v << (32 - n)) as i32) >> (32 - n)
}

/// Compression 32770 (see `samsung::decode_v1`): `w * h + 16` samples, the last sixteen the
/// slack a row's last group runs into.
pub fn v1(data: &[u8], starts: &[u32], w: usize, h: usize) -> (r: Result<Vec<u16>, Fault>)
    ensures
        r matches Ok(out) ==> out.len() == w * h + 16,
{
    if starts.len() < h {
        return Err(Fault::Table);
    }
    let n = match area(w, h) {
        Some(n) => n,
        None => return Err(Fault::Size),
    };
    let mut out = filled(n + 16, 0u16);
    let mut row: usize = 0;
    while row < h
        invariant
            out.len() == n + 16,
            n == w * h,
            w <= usize::MAX / 8,
            n <= usize::MAX - 64,
            starts.len() >= h,
            row <= h,
        decreases h - row,
    {
        let start = starts[row] as usize;
        if start > data.len() {
            return Err(Fault::Outside);
        }
        let coded = vstd::slice::slice_subrange(data, start, data.len());
        let mut bits = Words::new(coded);
        let mut len = [if row < 2 { 7u32 } else { 4 }; 4];
        assert(row * w + w <= n) by (nonlinear_arith) requires row < h, n == w * h;
        let mut col: usize = 0;
        while col < w
            invariant
                out.len() == n + 16,
                row * w + w <= n,
                w <= usize::MAX / 8,
                n <= usize::MAX - 64,
                bits.wf(),
                col % 16 == 0,
                col < w + 16,
            decreases w + 16 - col,
        {
            let up = bits.take(1) == 1;
            let ops = [bits.take(2), bits.take(2), bits.take(2), bits.take(2)];
            let mut k: usize = 0;
            while k < 4
                invariant
                    bits.wf(),
                decreases 4 - k,
            {
                if ops[k] == 3 {
                    len[k] = bits.take(4);
                } else if ops[k] == 2 {
                    len[k] = len[k].wrapping_sub(1);
                } else if ops[k] == 1 {
                    len[k] = len[k].wrapping_add(1);
                }
                k += 1;
            }
            // The eight even columns, then the eight odd.
            let mut j: usize = 0;
            while j < 16
                invariant
                    out.len() == n + 16,
                    row * w + w <= n,
                    col < w,
                    col % 16 == 0,
                    w <= usize::MAX / 8,
                    n <= usize::MAX - 64,
                    bits.wf(),
                decreases 16 - j,
            {
                let c = if j < 8 { 2 * j } else { 2 * (j - 8) + 1 };
                let l = len[((c % 2) * 2) + c / 8];
                let m = if l < 32 { l } else { 32 };
                let diff = if m == 0 { 0 } else { signed(bits.take(m), m) };
                let i = row * w + col + c;
                let pred: u16 = if up {
                    let back = if c % 2 == 0 { w } else { 2 * w };
                    if i >= back { out[i - back] } else { 0 }
                } else if col > 0 {
                    out[row * w + col - if c % 2 == 0 { 2 } else { 1 }]
                } else {
                    128
                };
                out.set(i, (pred as i32).wrapping_add(diff) as u16);
                j += 1;
            }
            col += 16;
        }
        let read = bits.read();
        if read > coded.len() && read - coded.len() > 8 {
            return Err(Fault::Short);
        }
        row += 1;
    }
    // Each 2x2 block's top-right and bottom-left samples trade places.
    if w < 2 {
        return Ok(out);
    }
    assert(h <= usize::MAX / 2) by (nonlinear_arith) requires w >= 2, n == w * h, n <= usize::MAX - 64;
    let mut row: usize = 0;
    while row + 1 < h
        invariant
            out.len() == n + 16,
            n == w * h,
            row <= h,
            h <= usize::MAX / 2,
            w <= usize::MAX / 8,
        decreases h - row,
    {
        assert(row * w + w <= n && (row + 1) * w + w <= n) by (nonlinear_arith)
            requires row + 1 < h, n == w * h;
        let mut col: usize = 0;
        while col + 1 < w
            invariant
                out.len() == n + 16,
                row * w + w <= n,
                (row + 1) * w + w <= n,
                col <= w,
                w <= usize::MAX / 8,
            decreases w - col,
        {
            assert(row * w + w + col < n && (row + 1) * w == row * w + w) by (nonlinear_arith)
                requires (row + 1) * w + w <= n, col + 1 < w;
            let a = row * w + col + 1;
            let b = a + w - 1;
            let t = out[a];
            let v = out[b];
            out.set(a, v);
            out.set(b, t);
            col += 2;
        }
        row += 2;
    }
    Ok(out)
}

/// Compression 32772's lookup on the next 10 bits: (code length, difference length) from
/// each length's (code, code length), or `None` for a code that does not fit its length.
pub fn v2_lut(codes: &[(u16, u8)]) -> (lut: Option<Vec<(u8, u8)>>)
    ensures
        lut matches Some(l) ==> l.len() == 1024,
{
    let mut lut = filled(1024, (0u8, 0u8));
    let mut cat: usize = 0;
    while cat < codes.len()
        invariant
            lut.len() == 1024,
        decreases codes.len() - cat,
    {
        let (code, len) = codes[cat];
        if len > 10 || cat > 255 {
            return None;
        }
        let l = len as u32;
        let c = code as u32;
        if c >> l != 0 {
            return None;
        }
        let spare = 10 - l;
        proof {
            assert((c << spare) + (1u32 << spare) <= 1024) by (bit_vector)
                requires c >> l == 0, l <= 10, spare == 10 - l;
        }
        let first = (c << spare) as usize;
        let span = (1u32 << spare) as usize;
        let mut f = first;
        while f < first + span
            invariant
                lut.len() == 1024,
                first + span <= 1024,
                first <= f <= first + span,
            decreases first + span - f,
        {
            lut.set(f, (len, cat as u8));
            f += 1;
        }
        cat += 1;
    }
    Some(lut)
}

/// The `n` (at most 12) bits from bit `at` of `data` on, zeros past the end.
fn peek(data: &[u8], at: usize, n: u32) -> (v: u32)
    requires
        n <= 12,
        at / 8 + 4 <= usize::MAX,
    ensures
        v < 1u32 << n,
{
    let byte = at / 8;
    let mut window: u32 = 0;
    let mut i: usize = 0;
    while i < 4
        invariant
            i <= 4,
            byte + 4 <= usize::MAX,
        decreases 4 - i,
    {
        let b: u8 = if byte + i < data.len() { data[byte + i] } else { 0 };
        window = (window << 8u32) | (b as u32);
        i += 1;
    }
    let s = (at % 8) as u64;
    proof {
        assert(1 <= (1u32 << n)) by (bit_vector) requires n <= 12;
        assert(((((window as u64) << s) >> ((32 - n) as u64)) as u32 & (((1u32 << n) - 1) as u32))
            < (1u32 << n)) by (bit_vector)
            requires n <= 12;
    }
    (((window as u64) << s) >> ((32 - n) as u64)) as u32 & ((1u32 << n) - 1)
}

/// Compression 32772 (see `samsung::decode_v2`), its codes looked up in `lut` (from
/// [`v2_lut`]).
pub fn v2(data: &[u8], w: usize, h: usize, lut: &[(u8, u8)]) -> (r: Result<Vec<u16>, Fault>)
    requires
        lut.len() == 1024,
{
    let n = match area(w, h) {
        Some(n) => n,
        None => return Err(Fault::Size),
    };
    if data.len() > usize::MAX / 16 {
        return Err(Fault::Size);
    }
    // Past here every read is of zeros and the row ends with the data overrun, so the
    // position stops here without changing a sample or a verdict.
    let cap = data.len() * 8 + 65;
    let mut at: usize = 0;
    let mut out: Vec<u16> = Vec::with_capacity(n);
    let mut first = [0i32; 4];
    let mut last = [0i32; 2];
    let mut row: usize = 0;
    while row < h
        invariant
            lut.len() == 1024,
            at <= cap,
            cap == data.len() * 8 + 65,
            data.len() <= usize::MAX / 16,
        decreases h - row,
    {
        let mut col: usize = 0;
        while col < w
            invariant
                lut.len() == 1024,
                at <= cap,
                cap == data.len() * 8 + 65,
                data.len() <= usize::MAX / 16,
            decreases w - col,
        {
            assert((1u32 << 10u32) == 1024) by (bit_vector);
            let (len, cat) = lut[peek(data, at, 10) as usize];
            if len == 0 {
                return Err(Fault::Code);
            }
            let len = len as usize;
            let cat = if cat <= 12 { cat as u32 } else { 12 };
            let v = peek(data, if at + len <= cap { at + len } else { cap }, cat) as i32;
            at = if at + len + cat as usize <= cap { at + len + cat as usize } else { cap };
            proof {
                assert((1u32 << cat) <= 4096) by (bit_vector) requires cat <= 12;
            }
            let full = (1u32 << cat) as i32;
            let diff = if cat > 0 && (v as u32) < (1u32 << (cat - 1)) { v - full + 1 } else { v };
            if col < 2 {
                let k = (row % 2) * 2 + col;
                first[k] = first[k].wrapping_add(diff);
                last[col] = first[k];
            } else {
                last[col % 2] = last[col % 2].wrapping_add(diff);
            }
            out.push(last[col % 2] as u16);
            col += 1;
        }
        if at > data.len() * 8 + 64 {
            return Err(Fault::Short);
        }
        row += 1;
    }
    Ok(out)
}

/// The two columns (relative to the sample) whose mean predictor `mode` (0 to 6) takes.
fn picks(mode: usize) -> (r: (i32, i32))
    ensures
        -4 <= r.0 <= 4,
        -4 <= r.1 <= 4,
{
    if mode == 0 {
        (-4, -4)
    } else if mode == 1 {
        (-2, -2)
    } else if mode == 2 {
        (-2, 0)
    } else if mode == 3 {
        (0, 0)
    } else if mode == 4 {
        (0, 2)
    } else if mode == 5 {
        (2, 2)
    } else {
        (4, 4)
    }
}

/// The sample `d` columns from `base`, 0 off either end of `out`.
fn around(out: &[u16], base: usize, d: i32) -> (v: i64)
    requires
        -4 <= d <= 4,
    ensures
        0 <= v <= 65535,
{
    let i = if d < 0 {
        if base < (-d) as usize { return 0; }
        base - (-d) as usize
    } else {
        if base > usize::MAX - 4 { return 0; }
        base + d as usize
    };
    if i < out.len() { out[i] as i64 } else { 0 }
}

/// Compression 32773's header (see `samsung::decode_v3`): its option bits, starting value
/// and the largest sample `depth` bits hold.
pub fn v3_header(data: &[u8], depth: u32) -> (r: Result<(u8, i64, i64), Fault>)
    ensures
        r matches Ok((_, init, top)) ==> 0 <= init <= 65535 && 0 <= top <= 65535
            && 14 <= data.len() <= usize::MAX / 4,
{
    let k: u32 = if depth < 16 { depth } else { 16 };
    proof {
        assert(1 <= (1u32 << k) && (1u32 << k) <= 65536) by (bit_vector) requires k <= 16;
    }
    let top = ((1u32 << k) - 1) as i64;
    if data.len() < 14 {
        return Err(Fault::Short);
    }
    if data.len() > usize::MAX / 4 {
        return Err(Fault::Size);
    }
    Ok((data[9], data[12] as i64 + data[13] as i64 * 256, top))
}

/// Compression 32773's rows `first..first + rows`, `w` wide, from byte `at` of `data` on:
/// what each sample adds to its prediction into `adds`, and its block's predictor into
/// `modes`. Gives where the row after begins.
#[allow(clippy::too_many_arguments)]
pub fn v3_lines(
    data: &[u8],
    at: usize,
    opt: u8,
    w: usize,
    first: usize,
    rows: usize,
    adds: &mut Vec<i64>,
    modes: &mut Vec<u8>,
) -> (r: Result<usize, Fault>)
    requires
        data.len() <= usize::MAX / 4,
        at <= data.len() + 16,
        w <= usize::MAX / 8,
        first + rows <= usize::MAX,
        old(adds).len() == rows * w,
        old(modes).len() == rows * w,
    ensures
        final(adds).len() == old(adds).len(),
        final(modes).len() == old(modes).len(),
        r matches Ok(next) ==> next <= data.len() + 16,
{
    let mut at = at;
    let mut k: usize = 0;
    while k < rows
        invariant
            adds.len() == rows * w,
            modes.len() == rows * w,
            adds.len() == old(adds).len(),
            modes.len() == old(modes).len(),
            w <= usize::MAX / 8,
            first + rows <= usize::MAX,
            at <= data.len() + 16,
            data.len() <= usize::MAX / 4,
            k <= rows,
        decreases rows - k,
    {
        let row = first + k;
        at = at + (16 - at % 16) % 16;
        if at > data.len() {
            return Err(Fault::Short);
        }
        let coded = vstd::slice::slice_subrange(data, at, data.len());
        let mut bits = Words::new(coded);
        let mut step: i64 = 0;
        let mut mode: usize = 7;
        // The last two lengths given to each of three kinds of quarter.
        let mut history = [if row < 2 { 7u32 } else { 4 }; 6];
        let mut len = [history[0]; 4];
        assert(k * w + w <= rows * w) by (nonlinear_arith) requires k < rows;
        let base = k * w;
        let mut tab: usize = 0;
        while tab + 16 <= w
            invariant
                adds.len() == rows * w,
                modes.len() == rows * w,
                adds.len() == old(adds).len(),
                modes.len() == old(modes).len(),
                base + w <= rows * w,
                w <= usize::MAX / 8,
                bits.wf(),
                tab <= w,
                tab % 16 == 0,
                mode <= 7,
            decreases w - tab,
        {
            if opt & 4 == 0 && tab % 64 == 0 {
                let code = bits.take(2);
                step = if code == 0 {
                    step
                } else if code == 1 {
                    step.wrapping_sub(2)
                } else if code == 2 {
                    step.wrapping_add(2)
                } else {
                    bits.take(12) as i64
                };
            }
            if opt & 2 != 0 {
                mode = if bits.take(1) == 1 { 3 } else { 7 };
            } else if bits.take(1) == 0 {
                proof {
                    assert((1u32 << 3u32) == 8) by (bit_vector);
                }
                mode = bits.take(3) as usize;
            }
            if opt & 1 != 0 || bits.take(1) == 0 {
                let codes = [bits.take(2), bits.take(2), bits.take(2), bits.take(2)];
                let mut c: usize = 0;
                while c < 4
                    invariant
                        bits.wf(),
                    decreases 4 - c,
                {
                    let kind = ((row % 2) * 2 + c % 2) % 3;
                    let was = history[kind * 2];
                    len[c] = if codes[c] == 0 {
                        was
                    } else if codes[c] == 1 {
                        was.wrapping_add(1)
                    } else if codes[c] == 2 {
                        was.wrapping_sub(1)
                    } else {
                        bits.take(4)
                    };
                    history[kind * 2] = history[kind * 2 + 1];
                    history[kind * 2 + 1] = len[c];
                    c += 1;
                }
            }
            let mut c: usize = 0;
            while c < 16
                invariant
                    adds.len() == rows * w,
                    modes.len() == rows * w,
                    adds.len() == old(adds).len(),
                    modes.len() == old(modes).len(),
                    base + w <= rows * w,
                    tab + 16 <= w,
                    w <= usize::MAX / 8,
                    bits.wf(),
                    mode <= 7,
                decreases 16 - c,
            {
                let (lo, hi, par) = ((c % 8) * 2, c / 8, row % 2);
                let lane = lo ^ hi ^ par;
                assert(lane < 16) by (bit_vector)
                    requires lane == lo ^ hi ^ par, lo <= 14, hi <= 1, par <= 1;
                let col = tab + lane;
                let l = len[c / 4];
                let m = if l < 32 { l } else { 32 };
                // Sign-extended from bit m - 1 by shifts: a branch on the sign mispredicts.
                // A 0-bit read is 0, so extending it from bit 0 changes nothing.
                let raw = bits.take(m) as u64;
                let back = 64 - if m == 0 { 1 } else { m };
                let diff = ((raw << back) as i64) >> back;
                adds.set(base + col, diff.wrapping_mul(step.wrapping_mul(2).wrapping_add(1))
                    .wrapping_add(step));
                modes.set(base + col, mode as u8);
                c += 1;
            }
            tab += 16;
        }
        at += bits.read();
        if at > data.len() + 16 {
            return Err(Fault::Short);
        }
        k += 1;
    }
    Ok(at)
}

/// Predicts compression 32773's rows `first..first + rows` of the `w`-wide `out` from what
/// [`v3_lines`] read for them: each sample its prediction plus its addition, held to `top`.
#[allow(clippy::too_many_arguments)]
pub fn v3_place(
    out: &mut Vec<u16>,
    w: usize,
    first: usize,
    rows: usize,
    init: i64,
    top: i64,
    adds: &[i64],
    modes: &[u8],
)
    requires
        w * (first + rows) <= old(out).len(),
        first + rows <= usize::MAX,
        w <= usize::MAX / 8,
        adds.len() == rows * w,
        modes.len() == rows * w,
        0 <= init <= 65535,
        0 <= top <= 65535,
    ensures
        final(out).len() == old(out).len(),
{
    let ghost n = out.len();
    let mut k: usize = 0;
    while k < rows
        invariant
            out.len() == n,
            w * (first + rows) <= n,
            first + rows <= usize::MAX,
            w <= usize::MAX / 8,
            adds.len() == rows * w,
            modes.len() == rows * w,
            0 <= init <= 65535,
            0 <= top <= 65535,
            k <= rows,
        decreases rows - k,
    {
        let row = first + k;
        assert(k * w + w <= rows * w && row * w + w <= w * (first + rows)) by (nonlinear_arith)
            requires k < rows, row == first + k;
        let base = k * w;
        let mut tab: usize = 0;
        while tab + 15 < w
            invariant
                out.len() == n,
                row * w + w <= n,
                base + w <= rows * w,
                adds.len() == rows * w,
                modes.len() == rows * w,
                w <= usize::MAX / 8,
                tab <= w,
                tab % 16 == 0,
                0 <= init <= 65535,
                0 <= top <= 65535,
            decreases w - tab,
        {
            let mut c: usize = 0;
            while c < 16
                invariant
                    out.len() == n,
                    row * w + w <= n,
                    base + w <= rows * w,
                    adds.len() == rows * w,
                    modes.len() == rows * w,
                    tab + 16 <= w,
                    tab % 16 == 0,
                    w <= usize::MAX / 8,
                    0 <= init <= 65535,
                    0 <= top <= 65535,
                decreases 16 - c,
            {
                let (lo, hi, par) = ((c % 8) * 2, c / 8, row % 2);
                let lane = lo ^ hi ^ par;
                assert(lane < 16) by (bit_vector)
                    requires lane == lo ^ hi ^ par, lo <= 14, hi <= 1, par <= 1;
                let col = tab + lane;
                let mode = modes[base + col] as usize;
                let pred: i64 = if mode == 7 || row < 2 {
                    if tab > 0 { out[row * w + tab - 2 + col % 2] as i64 } else { init }
                } else {
                    // A green's neighbours are in the row above, the next column over on
                    // even rows and the previous on odd ones; red and blue's two rows up.
                    assert((row - 1) * w + w == row * w && (row - 2) * w + 2 * w == row * w)
                        by (nonlinear_arith)
                        requires row >= 2;
                    let at = if col % 2 == row % 2 {
                        (row - 1) * w + col + 1 - 2 * (row % 2)
                    } else {
                        (row - 2) * w + col
                    };
                    let (da, db) = picks(mode);
                    (around(out, at, da) + around(out, at, db) + 1) >> 1u32
                };
                // The lossy modes overshoot: held to the bit depth, as LibRaw holds them.
                let v = pred.wrapping_add(adds[base + col]);
                out.set(row * w + col, if v < 0 { 0 } else if v > top { top as u16 } else { v as u16 });
                c += 1;
            }
            tab += 16;
        }
        k += 1;
    }
}

} // verus!
