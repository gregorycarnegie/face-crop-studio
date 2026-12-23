//! Kodak RADC's bit reader and band loop, checked by tools/verus: every read and write stays
//! in its plane, row or image, and nothing overflows. Sums truncate to 16 bits as before.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(
    clippy::manual_range_contains,
    clippy::manual_is_multiple_of,
    clippy::too_many_arguments
)]

#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Columns of a working row: up to 384 samples and the edge value past them.
pub const COLS: usize = 386;
/// A plane's three working rows.
pub const PLANE: usize = 3 * COLS;
/// Bytes the reader may run past the end of its data, reading zeros.
pub const SLACK: usize = 16;

/// Why the image could not be decoded.
#[derive(Debug, PartialEq, Eq)]
pub enum Fault {
    /// A size RADC does not code.
    Size,
    /// A band multiplier of 0.
    Corrupt,
    /// The data ends before the image does.
    Short,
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

/// MSB-first bit reader with zero padding past the end; counts the bits it supplied.
pub struct Bits<'a> {
    /// The coded bytes.
    pub data: &'a [u8],
    /// Bytes taken into `acc` (past the end it stops sixteen on).
    pub pos: usize,
    /// The bits taken, the unread ones lowest.
    pub acc: u64,
    /// How many bits of `acc` are unread.
    pub nb: u32,
}

impl<'a> Bits<'a> {
    /// The position stays near the data and never counts fewer bits taken than unread.
    pub open spec fn wf(&self) -> bool {
        &&& self.data.len() <= usize::MAX / 16
        &&& self.pos <= self.data.len() + SLACK
        &&& self.nb <= 47
        &&& self.nb <= self.pos * 8
    }

    /// A reader at the start of `data`; data too long to count the bits of reads as empty.
    pub fn new(data: &'a [u8]) -> (b: Self)
        ensures
            b.wf(),
    {
        let data: &'a [u8] = if data.len() <= usize::MAX / 16 { data } else { &[] };
        Bits { data, pos: 0, acc: 0, nb: 0 }
    }

    /// At least 16 unread bits.
    fn fill(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).nb >= 16,
            final(self).data == old(self).data,
    {
        if self.nb < 16 {
            let mut w: u32 = 0;
            let mut i: usize = 0;
            while i < 4
                invariant
                    i <= 4,
                    self.wf(),
                decreases 4 - i,
            {
                let b: u8 = if self.pos + i < self.data.len() { self.data[self.pos + i] } else { 0 };
                w = (w << 8u32) | (b as u32);
                i += 1;
            }
            self.acc = (self.acc << 32u64) | (w as u64);
            self.nb += 32;
            self.pos = if self.pos + 4 <= self.data.len() + SLACK {
                self.pos + 4
            } else {
                self.data.len() + SLACK
            };
        }
    }

    /// The next `n` bits as a number.
    pub fn bits(&mut self, n: u32) -> (v: u32)
        requires
            old(self).wf(),
            n <= 16,
        ensures
            final(self).wf(),
            final(self).data == old(self).data,
            v < 1u32 << n,
    {
        self.fill();
        self.nb -= n;
        let acc = self.acc;
        let sh = self.nb as u64;
        let w = n as u64;
        proof {
            assert(1u64 <= (1u64 << w)) by (bit_vector) requires w <= 16;
            assert(((acc >> sh) & (((1u64 << w) - 1) as u64)) < (1u32 << n)) by (bit_vector)
                requires w <= 16, w == n;
        }
        ((acc >> sh) & ((1u64 << w) - 1)) as u32
    }

    /// The next symbol of `tree`, looked up from its next eight bits.
    pub fn sym(&mut self, lut: &[[u16; 256]; 18], tree: usize) -> (r: i32)
        requires
            old(self).wf(),
            tree < 18,
        ensures
            final(self).wf(),
            final(self).data == old(self).data,
            -128 <= r <= 127,
    {
        self.fill();
        let acc = self.acc;
        let sh = (self.nb - 8) as u64;
        proof {
            assert((acc >> sh) & 0xff < 256) by (bit_vector);
        }
        let e = lut[tree][((acc >> sh) & 0xff) as usize];
        // The table's codes are at most 8 bits: the bound only proves it.
        self.nb -= ((e >> 8u16) as u32).min(self.nb);
        (e as u8) as i8 as i32
    }

    /// True when more than 64 bits beyond the end of the data have been supplied.
    pub fn overrun(&self) -> bool
        requires
            self.wf(),
    {
        self.pos * 8 - self.nb as usize > self.data.len() * 8 + 64
    }
}

/// The prediction for row `y`, column `x` of the plane at `base`.
fn pred(a: &[i16], base: usize, y: usize, x: usize, luma: bool) -> (p: i32)
    requires
        base + PLANE <= a.len(),
        1 <= y <= 2,
        x + 1 < COLS,
    ensures
        -32768 <= p <= 32767,
{
    let up = base + (y - 1) * COLS;
    let here = base + y * COLS;
    if luma {
        (a[up + x + 1] as i32 + 2 * a[up + x] as i32 + a[here + x + 1] as i32) / 4
    } else {
        (a[up + x] as i32 + a[here + x + 1] as i32) / 2
    }
}

/// Where cell `k` of a column pair starting at `col` lies: rows 1 and 2, right then left.
fn cell(base: usize, col: usize, k: usize) -> (r: (usize, usize, usize))
    requires
        k < 4,
        col + 2 < COLS,
        base + PLANE <= usize::MAX,
    ensures
        1 <= r.0 <= 2,
        r.1 + 1 < COLS,
        r.2 == base + r.0 * COLS + r.1,
{
    let y = 1 + k / 2;
    let x = col + 1 - k % 2;
    (y, x, base + y * COLS + x)
}

/// Decode one pass of the plane at `base`: fills rows 1 and 2 over columns `0..h`.
pub fn pass(
    rd: &mut Bits,
    lut: &[[u16; 256]; 18],
    a: &mut Vec<i16>,
    base: usize,
    h: usize,
    m: i32,
    lit_shift: u32,
    luma: bool,
)
    requires
        old(rd).wf(),
        base + PLANE <= old(a).len(),
        h + 2 <= COLS,
        1 <= m < 64,
        2 <= lit_shift <= 3,
    ensures
        final(rd).wf(),
        final(rd).data == old(rd).data,
        final(a).len() == old(a).len(),
{
    let mut col: usize = h;
    let mut s: usize = 1;
    while col > 0
        invariant
            rd.wf(),
            rd.data == old(rd).data,
            a.len() == old(a).len(),
            base + PLANE <= a.len(),
            h + 2 <= COLS,
            col <= h,
            s <= 8,
            1 <= m < 64,
            2 <= lit_shift <= 3,
        decreases col,
    {
        let ghost start = col;
        let t = rd.sym(lut, s);
        s = if t < 0 || t > 8 { 8 } else { t as usize };
        if 1 <= s && s <= 7 {
            if col < 2 {
                break;
            }
            col -= 2;
            let mut k: usize = 0;
            while k < 4
                invariant
                    rd.wf(),
                    rd.data == old(rd).data,
                    a.len() == old(a).len(),
                    base + PLANE <= a.len(),
                    col + 2 <= h,
                    h + 2 <= COLS,
                    1 <= s <= 7,
                decreases 4 - k,
            {
                let (y, x, at) = cell(base, col, k);
                let r = rd.sym(lut, 10 + s);
                let v = r * 16 + pred(a, base, y, x, luma);
                a.set(at, v as i16);
                k += 1;
            }
        } else if s == 8 {
            if col < 2 {
                break;
            }
            col -= 2;
            let mut k: usize = 0;
            while k < 4
                invariant
                    rd.wf(),
                    rd.data == old(rd).data,
                    a.len() == old(a).len(),
                    base + PLANE <= a.len(),
                    col + 2 <= h,
                    h + 2 <= COLS,
                    1 <= m < 64,
                    2 <= lit_shift <= 3,
                decreases 4 - k,
            {
                let (_, _, at) = cell(base, col, k);
                let v = rd.bits(8 - lit_shift);
                proof {
                    let ls = lit_shift;
                    assert((v << ls) | (1u32 << ((ls - 1) as u32)) < 256) by (bit_vector)
                        requires v < (1u32 << ((8 - ls) as u32)), 2 <= ls <= 3;
                }
                let lit = ((v << lit_shift) | (1u32 << (lit_shift - 1))) as i32;
                assert(lit * m < 256 * 64) by (nonlinear_arith) requires 0 <= lit < 256, 1 <= m < 64;
                a.set(at, (lit * m) as i16);
                k += 1;
            }
        } else {
            loop
                invariant
                    rd.wf(),
                    rd.data == old(rd).data,
                    a.len() == old(a).len(),
                    base + PLANE <= a.len(),
                    h + 2 <= COLS,
                    col <= h,
                    0 < start,
                    col <= start,
                ensures
                    col < start,
                decreases col,
            {
                let ghost before = col;
                // The table's runs are 1 to 9 long: the bound only proves the loop ends.
                let n = if col > 2 { (rd.sym(lut, 9) + 1).max(1) } else { 1 };
                let mut k: i32 = 0;
                while k < 8 && k < n && col > 0
                    invariant
                        rd.wf(),
                        rd.data == old(rd).data,
                        a.len() == old(a).len(),
                        base + PLANE <= a.len(),
                        h + 2 <= COLS,
                        col <= h,
                        0 <= k <= 8,
                        col < before || (k == 0 && col == before),
                        1 <= n,
                    ensures
                        col < before || col == 0,
                    decreases 8 - k,
                {
                    if col < 2 {
                        col = 0;
                        break;
                    }
                    col -= 2;
                    let mut j: usize = 0;
                    while j < 4
                        invariant
                            a.len() == old(a).len(),
                            base + PLANE <= a.len(),
                            col + 2 <= h,
                            h + 2 <= COLS,
                        decreases 4 - j,
                    {
                        let (y, x, at) = cell(base, col, j);
                        let p = pred(a, base, y, x, luma);
                        a.set(at, p as i16);
                        j += 1;
                    }
                    if k % 2 == 1 {
                        let d = (rd.sym(lut, 10) * 16) as i16;
                        let mut j: usize = 0;
                        while j < 4
                            invariant
                                a.len() == old(a).len(),
                                base + PLANE <= a.len(),
                                col + 2 <= h,
                                h + 2 <= COLS,
                            decreases 4 - j,
                        {
                            let (_, _, at) = cell(base, col, j);
                            let c = a[at];
                            a.set(at, c.wrapping_add(d));
                            j += 1;
                        }
                    }
                    k += 1;
                }
                proof {
                    assert(before > 0 ==> col < before);
                }
                if n != 9 {
                    break;
                }
            }
        }
    }
}

/// Scale the three working rows of the plane at `base` from multiplier `last` to `m`.
fn rescale(a: &mut Vec<i16>, base: usize, h: usize, last: i32, m: i32)
    requires
        base + PLANE <= old(a).len(),
        h + 2 <= COLS,
        1 <= last < 64,
        1 <= m < 64,
    ensures
        final(a).len() == old(a).len(),
{
    let d = 16_777_216i64 / last as i64;
    assert(0 < d <= 16_777_216) by (nonlinear_arith) requires d == 16_777_216int / (last as int), 1 <= last < 64;
    let x = d + 2047;
    let q = x >> 12u32;
    assert(0 <= q <= 8192) by (bit_vector) requires q == x >> 12u32, 0 <= x <= 16_779_263i64;
    assert(q * (m as i64) <= 8192 * 64) by (nonlinear_arith) requires 0 <= q <= 8192, 1 <= m < 64;
    let v = q * m as i64;
    let (s, v, add) = if v > 65564 { (10u32, v * 4, 511i64) } else { (12u32, v, 2047i64) };
    let mut row: usize = 0;
    while row < 3
        invariant
            a.len() == old(a).len(),
            base + PLANE <= a.len(),
            h + 2 <= COLS,
            0 <= v <= 8192 * 64 * 4,
            s == 10 || s == 12,
            add == 511 || add == 2047,
        decreases 3 - row,
    {
        let mut e: usize = 0;
        while e <= h
            invariant
                a.len() == old(a).len(),
                base + PLANE <= a.len(),
                h + 2 <= COLS,
                row < 3,
                0 <= v <= 8192 * 64 * 4,
                s == 10 || s == 12,
                add == 511 || add == 2047,
            decreases h + 1 - e,
        {
            let at = base + row * COLS + e;
            let x = a[at] as i64;
            assert(-32768 * (8192 * 64 * 4) <= x * v <= 32767 * (8192 * 64 * 4)) by (nonlinear_arith)
                requires -32768 <= x <= 32767, 0 <= v <= 8192 * 64 * 4;
            let t = (x * v + add).min(i32::MAX as i64);
            a.set(at, (t >> s) as i16);
            e += 1;
        }
        row += 1;
    }
}

/// Write the two lines of a decoded pass into the mosaic: line `y` of the plane at `base` to
/// mosaic row `rows[y]` from column `offs[y]`, every other column, as `A * 16 / m` floored
/// at zero.
fn emit(
    a: &[i16],
    base: usize,
    h: usize,
    m: i32,
    out: &mut Vec<u16>,
    width: usize,
    rows: [usize; 2],
    offs: [usize; 2],
)
    requires
        base + PLANE <= a.len(),
        h + 2 <= COLS,
        1 <= m < 64,
        1 <= h,
        width == 2 * h,
        offs[0] <= 1,
        offs[1] <= 1,
        (rows[0] + 1) * width <= old(out).len(),
        (rows[1] + 1) * width <= old(out).len(),
    ensures
        final(out).len() == old(out).len(),
{
    let recip = 1_099_511_627_776u64 / m as u64 + 1;
    let mut y: usize = 0;
    while y < 2
        invariant
            out.len() == old(out).len(),
            base + PLANE <= a.len(),
            h + 2 <= COLS,
            1 <= h,
            width == 2 * h,
            offs[0] <= 1,
            offs[1] <= 1,
            (rows[0] + 1) * width <= out.len(),
            (rows[1] + 1) * width <= out.len(),
            1 <= recip <= 1_099_511_627_777u64,
        decreases 2 - y,
    {
        let row = rows[y];
        let off = offs[y];
        assert(off <= 1 && width >= 2);
        assert(row * width + width <= out.len() && row * width + off < out.len())
            by (nonlinear_arith)
            requires (row + 1) * width <= out.len(), off <= 1, width >= 2;
        let start = row * width + off;
        let mut i: usize = 0;
        while i < h
            invariant
                out.len() == old(out).len(),
                base + PLANE <= a.len(),
                h + 2 <= COLS,
                width == 2 * h,
                y < 2,
                start + 2 * h <= out.len() + 1,
                start + 1 <= out.len() || h == 0,
                1 <= recip <= 1_099_511_627_777u64,
            decreases h - i,
        {
            let v = a[base + (y + 1) * COLS + i];
            let d: u16 = if v < 0 {
                0
            } else {
                assert((v as u64) * 16 * recip <= 32767 * 16 * 1_099_511_627_777u64)
                    by (nonlinear_arith)
                    requires 0 <= v <= 32767, recip <= 1_099_511_627_777u64;
                ((v as u64 * 16 * recip) >> 40u64) as u16
            };
            out.set(start + 2 * i, d);
            i += 1;
        }
        y += 1;
    }
}

/// Replace the chroma positions of rows `r0..r0+4` by their interpolation and apply the curve.
fn finish_band(out: &mut Vec<u16>, width: usize, r0: usize, curve: &[u16; 4096])
    requires
        4 <= width <= 768,
        (r0 + 4) * width <= old(out).len(),
    ensures
        final(out).len() == old(out).len(),
{
    assert(r0 + 4 <= out.len()) by (nonlinear_arith)
        requires (r0 + 4) * width <= out.len(), width >= 4;
    let mut y = r0;
    while y < r0 + 4
        invariant
            out.len() == old(out).len(),
            4 <= width <= 768,
            (r0 + 4) * width <= out.len(),
            r0 + 4 <= out.len(),
            r0 <= y,
        decreases r0 + 4 - y,
    {
        assert(y * width + width <= out.len()) by (nonlinear_arith)
            requires y < r0 + 4, (r0 + 4) * width <= out.len(), width >= 4;
        let rs = y * width;
        let mut x = (y + 1) % 2;
        while x < width
            invariant
                out.len() == old(out).len(),
                4 <= width <= 768,
                rs + width <= out.len(),
                x <= width + 1,
            decreases width + 2 - x,
        {
            let a = if x > 0 { x - 1 } else { x + 1 };
            let b = if x + 1 < width { x + 1 } else { x - 1 };
            let p = out[rs + x] as i32;
            let l = out[rs + a] as i32;
            let r = out[rs + b] as i32;
            assert(0 <= p <= 65535 && 0 <= l <= 65535 && 0 <= r <= 65535);
            let lr = l + r;
            let half = lr >> 1u32;
            assert(0 <= half <= 65535) by (bit_vector) requires half == lr >> 1u32, 0 <= lr <= 131070i32;
            let v = (p - 2048) * 2 + half;
            out.set(rs + x, if v > 0 { v } else { 0 } as u16);
            x += 2;
        }
        let mut x: usize = 0;
        while x < width
            invariant
                out.len() == old(out).len(),
                rs + width <= out.len(),
            decreases width - x,
        {
            let v = out[rs + x] as usize;
            out.set(rs + x, curve[if v < 4095 { v } else { 4095 }]);
            x += 1;
        }
        y += 1;
    }
}

/// `width` x `height` samples coded in `data`, literals one bit wider when `wide`, symbols
/// looked up in `lut` and the result mapped through `curve`.
pub fn samples(
    data: &[u8],
    width: usize,
    height: usize,
    wide: bool,
    lut: &[[u16; 256]; 18],
    curve: &[u16; 4096],
) -> (r: Result<Vec<u16>, Fault>)
    ensures
        r matches Ok(out) ==> out.len() == width * height,
{
    if width < 4 || width > 768 || width % 2 != 0 || height > 512 || height % 4 != 0 {
        return Err(Fault::Size);
    }
    assert(width * height <= 768 * 512) by (nonlinear_arith) requires width <= 768, height <= 512;
    let mut out = filled(width * height, 0u16);
    let h = width / 2;
    let lit_shift: u32 = if wide { 2 } else { 3 };
    let mut rd = Bits::new(data);
    let mut planes = filled(3 * PLANE, 2048i16);
    let mut last = [16i32; 3];
    let mut r0: usize = 0;
    while r0 < height
        invariant
            rd.wf(),
            out.len() == width * height,
            planes.len() == 3 * PLANE,
            4 <= width <= 768,
            width == 2 * h,
            height <= 512,
            height % 4 == 0,
            r0 % 4 == 0,
            2 <= lit_shift <= 3,
            forall|i: int| 0 <= i < 3 ==> 1 <= #[trigger] last[i] < 64,
        decreases height - r0,
    {
        let m0 = rd.bits(6);
        let m1 = rd.bits(6);
        let m2 = rd.bits(6);
        assert((1u32 << 6u32) == 64) by (bit_vector);
        if m0 == 0 || m1 == 0 || m2 == 0 {
            return Err(Fault::Corrupt);
        }
        let m = [m0 as i32, m1 as i32, m2 as i32];
        assert((r0 + 4) * width <= width * height) by (nonlinear_arith)
            requires r0 < height, r0 % 4 == 0, height % 4 == 0, width >= 4;
        let mut c: usize = 0;
        while c < 3
            invariant
                rd.wf(),
                out.len() == width * height,
                planes.len() == 3 * PLANE,
                4 <= width <= 768,
                width == 2 * h,
                (r0 + 4) * width <= out.len(),
                r0 + 4 <= height,
                height <= 512,
                2 <= lit_shift <= 3,
                forall|i: int| 0 <= i < 3 ==> 1 <= #[trigger] m[i] < 64,
                forall|i: int| 0 <= i < 3 ==> 1 <= #[trigger] last[i] < 64,
            decreases 3 - c,
        {
            let base = c * PLANE;
            rescale(&mut planes, base, h, last[c], m[c]);
            last[c] = m[c];
            let passes: usize = if c == 0 { 2 } else { 1 };
            let mut r: usize = 0;
            while r < passes
                invariant
                    rd.wf(),
                    out.len() == width * height,
                    planes.len() == 3 * PLANE,
                    base + PLANE <= planes.len(),
                    4 <= width <= 768,
                    width == 2 * h,
                    (r0 + 4) * width <= out.len(),
                    r0 + 4 <= height,
                    height <= 512,
                    c < 3,
                    2 <= lit_shift <= 3,
                    1 <= m[c as int] < 64,
                    passes <= 2,
                    c == 0 || passes == 1,
                decreases passes - r,
            {
                planes.set(base + COLS + h, (m[c] << 7u32) as i16);
                planes.set(base + 2 * COLS + h, (m[c] << 7u32) as i16);
                if c == 0 {
                    pass(&mut rd, lut, &mut planes, base, h, m[c], lit_shift, true);
                    let rows = [r0 + 2 * r, r0 + 2 * r + 1];
                    assert((rows[0] + 1) * width <= out.len() && (rows[1] + 1) * width <= out.len())
                        by (nonlinear_arith)
                        requires r < 2, rows[0] == r0 + 2 * r, rows[1] == r0 + 2 * r + 1,
                            (r0 + 4) * width <= out.len();
                    emit(&planes, base, h, m[c], &mut out, width, rows, [0, 1]);
                    let mut j = h;
                    while j >= 1
                        invariant
                            planes.len() == 3 * PLANE,
                            base + PLANE <= planes.len(),
                            j <= h,
                            h + 2 <= COLS,
                        decreases j,
                    {
                        let v = planes[base + 2 * COLS + j - 1];
                        planes.set(base + j, v);
                        j -= 1;
                    }
                } else {
                    pass(&mut rd, lut, &mut planes, base, h, m[c], lit_shift, false);
                    let (rows, offs) = if c == 1 {
                        ([r0, r0 + 2], [1, 1])
                    } else {
                        ([r0 + 1, r0 + 3], [0, 0])
                    };
                    assert((rows[0] + 1) * width <= out.len() && (rows[1] + 1) * width <= out.len())
                        by (nonlinear_arith)
                        requires r0 <= rows[0] <= r0 + 1, rows[1] == rows[0] + 2,
                            (r0 + 4) * width <= out.len();
                    emit(&planes, base, h, m[c], &mut out, width, rows, offs);
                    let mut j: usize = 0;
                    while j <= h
                        invariant
                            planes.len() == 3 * PLANE,
                            base + PLANE <= planes.len(),
                            h + 2 <= COLS,
                        decreases h + 1 - j,
                    {
                        let v = planes[base + 2 * COLS + j];
                        planes.set(base + j, v);
                        j += 1;
                    }
                }
                if rd.overrun() {
                    return Err(Fault::Short);
                }
                r += 1;
            }
            c += 1;
        }
        finish_band(&mut out, width, r0, curve);
        r0 += 4;
    }
    Ok(out)
}

} // verus!
