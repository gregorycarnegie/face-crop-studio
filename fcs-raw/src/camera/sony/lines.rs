//! Sony's older column format, checked by tools/verus with the bit reader and
//! Huffman tables it calls. Codes, counts and sizes come from the file: every read and
//! write stays in its buffer and no sum overflows. Running sums wrap, as a release build's always did.

// Verus reads explicit comparisons, clamps and `&Vec` contracts more easily than their sugar.
#![allow(
    clippy::manual_range_contains,
    clippy::manual_clamp,
    clippy::manual_is_multiple_of,
    clippy::ptr_arg
)]

use crate::bits::huffman::Huffman;
use crate::bits::msb::Bits;
use crate::bits::rows::{Fault, area, filled};
#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Sony's older compression 32767: Huffman-coded differences down each column from the
/// right, the even rows then the odd ones, under one running sum kept to 12 bits. The
/// stream holds `rows` rows.
pub fn sony_columns(data: &[u8], w: usize, rows: usize, table: &Huffman) -> (r: Result<Vec<u16>, Fault>)
    requires
        table.wf(),
    ensures
        r matches Ok(v) ==> v.len() == w * rows,
{
    let Some(total) = area(w, rows) else {
        return Err(Fault::Size);
    };
    let mut out: Vec<u16> = filled(total, 0u16);
    let mut stream = Bits::new(data);
    let mut sum: i32 = 0;
    let mut col = w;
    while col > 0
        invariant
            table.wf(),
            stream.wf(),
            total == w * rows,
            out.len() == total,
            col <= w,
            0 <= sum <= 4095,
        decreases col,
    {
        col -= 1;
        // The even rows, then the odd ones.
        let mut pass: usize = 0;
        while pass < 2
            invariant
                table.wf(),
                stream.wf(),
                total == w * rows,
                out.len() == total,
                col < w,
                pass <= 2,
                0 <= sum <= 4095,
            decreases 2 - pass,
        {
            let mut row = pass;
            while row < rows
                invariant
                    table.wf(),
                    stream.wf(),
                    total == w * rows,
                    out.len() == total,
                    col < w,
                    0 <= sum <= 4095,
                decreases rows - row,
            {
                let window = stream.peek16();
                let Some((len, cat)) = table.decode_window(!window) else {
                    return Err(Fault::Code);
                };
                stream.consume(len);
                let n = cat as u32;
                if n > 16 {
                    return Err(Fault::Code);
                }
                let raw = stream.take(n);
                let mut diff: i32 = raw as i32;
                proof {
                    assert(raw <= 65536) by (bit_vector)
                        requires n <= 16, n < 32 ==> raw < (1u32 << n);
                }
                if n > 0 {
                    let n1 = n - 1;
                    proof {
                        assert((1u32 << n1) <= 32768 && 1 <= (1u32 << n) <= 65536) by (bit_vector)
                            requires 1 <= n <= 16, n1 + 1 == n;
                    }
                    let half = (1u32 << n1) as i32;
                    let span = ((1u32 << n) - 1) as i32;
                    if diff < half {
                        diff -= span;
                    }
                }
                let s = sum + diff;
                sum = if s < 0 { 0 } else if s > 4095 { 4095 } else { s };
                proof {
                    crate::bits::rows::lemma_row(row as int, w as int, rows as int, total as int);
                }
                out.set(row * w + col, sum as u16);
                if rows - row < 2 {
                    break;
                }
                row += 2;
            }
            pass += 1;
        }
        if stream.overran() && col > w / 4 {
            return Err(Fault::Short);
        }
    }
    Ok(out)
}

} // verus!
