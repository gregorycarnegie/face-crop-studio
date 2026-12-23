//! Lossless JPEG's line loops, checked by tools/verus: every Huffman-coded difference lies in
//! (-32768, 32768], as `tiles::reconstruct_row` requires, and the subsampled scans' predictors
//! read only samples inside the image.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(clippy::manual_range_contains, clippy::question_mark)]

use crate::bits::huffman::{Bits, Huffman};
use crate::bits::msb::extend;
use crate::codecs::tiles;
#[allow(unused_imports)]
use vstd::arithmetic::div_mod::*;
#[allow(unused_imports)]
use vstd::arithmetic::power2::*;
#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Why a difference could not be decoded.
#[derive(Debug, PartialEq, Eq)]
pub enum Fault {
    /// A code the table lacks.
    Code,
    /// A category past 16.
    Category(u8),
}

/// One Huffman-coded difference, as T.81 Annex H codes it, or with DNG 1.0's 16 bits after
/// the 32768 difference.
pub fn difference(table: &Huffman, bits: &mut Bits, dng_1_0: bool) -> (r: Result<i32, Fault>)
    requires
        table.wf(),
        old(bits).inv(),
    ensures
        final(bits).inv(),
        r matches Ok(d) ==> -32768 < d <= 32768,
{
    // Most differences fit 16 bits, code and extra bits together.
    let window = bits.peek16();
    assert((window >> 4u16) < 4096) by (bit_vector);
    let e = table.steps()[(window >> 4u16) as usize];
    if e != 0 && e % 64 <= 16 {
        bits.consume((e % 64) as u32);
        let rest = (window as u64) << 48u64 << ((e / 1024) as u64);
        return Ok(extend(rest, ((e / 64) % 16) as u32));
    }
    let symbol = match table.decode_symbol(bits) {
        Some(s) => s,
        None => return Err(Fault::Code),
    };
    if symbol == 0 {
        return Ok(0);
    }
    if symbol == 16 {
        if dng_1_0 {
            bits.take(16);
        }
        return Ok(32768);
    }
    if symbol > 15 {
        return Err(Fault::Category(symbol));
    }
    let s = symbol as u32;
    let v = bits.take(s);
    proof {
        lemma_pow2_pos(s as nat);
        if s < 15 {
            lemma_pow2_strictly_increases(s as nat, 15);
        }
        lemma2_to64();
        assert(1 <= (1u32 << s) <= 32768 && (1u32 << ((s - 1) as u32)) <= 16384) by (bit_vector)
            requires 1 <= s <= 15;
    }
    let v = v as i32;
    if (v as u32) < (1u32 << (s - 1)) {
        Ok(v - (1u32 << s) as i32 + 1)
    } else {
        Ok(v)
    }
}

/// The differences of as many `stride`-sample rows as `diffs` holds, read in turn from
/// `bits`: component `k` of a pixel from `tables[k % n]`. An image without columns has none.
pub fn diff_rows(
    bits: &mut Bits,
    tables: &[&Huffman],
    diffs: &mut Vec<i32>,
    stride: usize,
    dng_1_0: bool,
) -> (r: Result<(), Fault>)
    requires
        old(bits).inv(),
        forall|i: int| 0 <= i < tables.len() ==> (#[trigger] tables[i]).wf(),
        forall|k: int| 0 <= k < old(diffs).len() ==> -32768 < #[trigger] old(diffs)[k] <= 32768,
    ensures
        final(bits).inv(),
        final(diffs).len() == old(diffs).len(),
        forall|k: int| 0 <= k < final(diffs).len() ==> -32768 < #[trigger] final(diffs)[k] <= 32768,
{
    let n = tables.len();
    if n == 0 || stride < n {
        return Ok(());
    }
    let count = diffs.len() / stride;
    let mut row: usize = 0;
    let mut base: usize = 0;
    while row < count
        invariant
            bits.inv(),
            forall|i: int| 0 <= i < tables.len() ==> (#[trigger] tables[i]).wf(),
            1 <= n <= stride,
            n == tables.len(),
            diffs.len() == old(diffs).len(),
            forall|k: int| 0 <= k < diffs.len() ==> -32768 < #[trigger] diffs[k] <= 32768,
            count == diffs.len() / stride,
            row <= count,
            base == row * stride,
        decreases count - row,
    {
        proof {
            lemma_fundamental_div_mod(diffs.len() as int, stride as int);
            assert(base + stride <= diffs.len()) by (nonlinear_arith)
                requires row < count, count == diffs.len() / stride, stride > 0, base == row * stride,
                    diffs.len() == stride * (diffs.len() / stride) + diffs.len() % stride,
                    diffs.len() % stride >= 0;
        }
        let mut k: usize = 0;
        // Component `k % n`, counted rather than divided for on every sample.
        let mut c: usize = 0;
        while k < stride
            invariant
                bits.inv(),
                forall|i: int| 0 <= i < tables.len() ==> (#[trigger] tables[i]).wf(),
                1 <= n <= stride,
                n == tables.len(),
                c < n,
                base + stride <= diffs.len(),
                diffs.len() == old(diffs).len(),
                forall|j: int| 0 <= j < diffs.len() ==> -32768 < #[trigger] diffs[j] <= 32768,
            decreases stride - k,
        {
            let d = match difference(tables[c], bits, dng_1_0) {
                Ok(d) => d,
                Err(e) => return Err(e),
            };
            diffs.set(base + k, d);
            k += 1;
            c = if c + 1 == n { 0 } else { c + 1 };
        }
        proof {
            assert((row + 1) * stride == base + stride) by (nonlinear_arith)
                requires base == row * stride;
        }
        row += 1;
        base += stride;
    }
    Ok(())
}

/// Rebuild the rows of `out` from row `first` on, as many as `diffs` holds differences for,
/// `n` components to a pixel.
pub fn reconstruct_rows(
    out: &mut [u16],
    first: usize,
    stride: usize,
    n: usize,
    predictor: u8,
    initial: u16,
    diffs: &Vec<i32>,
)
    requires
        forall|k: int| 0 <= k < diffs.len() ==> -32768 < #[trigger] diffs[k] <= 32768,
    ensures
        final(out).len() == old(out).len(),
{
    if stride < n || n == 0 {
        return;
    }
    let count = diffs.len() / stride;
    let rows = out.len() / stride;
    if first > rows || count > rows - first {
        return;
    }
    let mut r: usize = 0;
    while r < count
        invariant
            1 <= n <= stride,
            out.len() == old(out).len(),
            rows == out.len() / stride,
            first + count <= rows,
            count == diffs.len() / stride,
            forall|k: int| 0 <= k < diffs.len() ==> -32768 < #[trigger] diffs[k] <= 32768,
            r <= count,
        decreases count - r,
    {
        proof {
            lemma_fundamental_div_mod(diffs.len() as int, stride as int);
            lemma_fundamental_div_mod(out.len() as int, stride as int);
            assert(r * stride + stride <= diffs.len() && 0 <= r * stride) by (nonlinear_arith)
                requires r < count, count == diffs.len() / stride, stride > 0,
                    diffs.len() == stride * (diffs.len() / stride) + diffs.len() % stride,
                    diffs.len() % stride >= 0;
            assert((first + r + 1) * stride <= out.len()) by (nonlinear_arith)
                requires first + r < rows, rows == out.len() / stride, stride > 0,
                    out.len() == stride * (out.len() / stride) + out.len() % stride,
                    out.len() % stride >= 0;
        }
        let at = r * stride;
        tiles::reconstruct_row(out, first + r, stride, n, predictor, initial, diffs.as_slice(), at);
        r += 1;
    }
}

/// Decode a subsampled scan predicted from the left (predictor 1): each MCU is `luma` luma
/// samples (2 x 1 or 2 x 2, in raster order) then one of each chroma, the luma predicted as
/// Canon has it (from the luma sample before) or, `sony`, as T.81 does but a row's first from
/// the MCU above; chroma from the previous MCU's, a row's first from the one above, and the
/// very first sample of each from `initial`.
pub fn sampled(
    bits: &mut Bits,
    tables: &[&Huffman],
    out: &mut [u16],
    stride: usize,
    luma: usize,
    sony: bool,
    initial: u16,
) -> (r: Result<(), Fault>)
    requires
        old(bits).inv(),
        forall|i: int| 0 <= i < tables.len() ==> (#[trigger] tables[i]).wf(),
        1 <= luma <= tables.len(),
    ensures
        final(bits).inv(),
        final(out).len() == old(out).len(),
{
    let n = tables.len();
    // An image without columns has no samples to decode.
    if stride == 0 {
        return Ok(());
    }
    let mut i: usize = 0;
    while i < out.len()
        invariant
            bits.inv(),
            forall|j: int| 0 <= j < tables.len() ==> (#[trigger] tables[j]).wf(),
            1 <= luma <= n,
            n == tables.len(),
            stride > 0,
            out.len() == old(out).len(),
        decreases out.len() - i,
    {
        let row = i / stride;
        let col = i % stride;
        let k = col % n;
        proof {
            lemma_fundamental_div_mod(i as int, stride as int);
            lemma_mod_bound(i as int, stride as int);
            lemma_mod_bound(col as int, n as int);
            lemma_fundamental_div_mod(col as int, n as int);
            assert(col <= i && k <= col && (row > 0 ==> i >= stride)) by (nonlinear_arith)
                requires i == stride * row + col, 0 <= col < stride, col == n * (col / n) + k,
                    0 <= k < n, row == i / stride, stride > 0, n > 0;
        }
        let first = col < n;
        let diff = match difference(tables[k], bits, false) {
            Ok(d) => d,
            Err(e) => return Err(e),
        };
        let (dx, dy) = (k % 2, k / 2);
        let predicted = if k >= luma && !first {
            out[i - n]
        } else if !sony && k > 0 && k < luma {
            out[i - 1]
        } else if !sony && k == 0 && !first {
            out[i - n + luma - 1]
        } else if sony && k < luma && dx == 1 {
            out[i - 1]
        } else if sony && k < luma && !first {
            out[i - n + 1]
        } else if sony && k < luma && dy == 1 {
            out[i - 2]
        } else if row > 0 {
            out[i - stride]
        } else {
            initial
        };
        out[i] = (predicted as i32 + diff) as u16;
        i += 1;
    }
    Ok(())
}

} // verus!
