//! Nikon's compressed NEF samples and its lossy curve, checked by tools/verus with the bit
//! reader (bits/msb.rs) and Huffman tables (bits/huffman.rs) they call. The codes and differences
//! come from the file: every write stays in the image, no sum overflows, and every sample
//! looks up a curve entry that exists.

use crate::bits::huffman::Huffman;
use crate::bits::msb::{Bits, difference};
use vstd::prelude::*;

verus! {

/// The curve of a lossy file: `points` every `step` raw values, where `step` is the first
/// gap (the curve starts as the identity), joined by straight lines. `None` for fewer than
/// two points, a first gap of zero, or a curve longer than 65537 entries.
pub fn curve(points: &[u16]) -> (out: Option<Vec<u16>>)
    ensures
        out matches Some(v) ==> 2 <= v.len() <= 65537,
{
    if points.len() < 2 || points[1] <= points[0] {
        return None;
    }
    let step = (points[1] - points[0]) as usize;
    let gaps = points.len() - 1;
    if gaps > 65536 {
        return None;
    }
    proof {
        assert(step as u64 * gaps as u64 <= 65535 * 65536) by (nonlinear_arith)
            requires step <= 65535, gaps <= 65536;
    }
    if (step as u64) * (gaps as u64) > 65536 {
        return None;
    }
    let mut out: Vec<u16> = Vec::with_capacity(step * gaps + 1);
    let mut i: usize = 0;
    while i < gaps
        invariant
            1 <= step <= 65535,
            gaps == points.len() - 1,
            step * gaps <= 65536,
            i <= gaps,
            out.len() == i * step,
        decreases gaps - i,
    {
        let a = points[i] as u64;
        let b = points[i + 1] as u64;
        let mut f: usize = 0;
        while f < step
            invariant
                1 <= step <= 65535,
                f <= step,
                a <= 65535,
                b <= 65535,
                out.len() == i * step + f,
            decreases step - f,
        {
            let d = (step - f) as u64;
            let e = f as u64;
            proof {
                assert(a * d <= 65535 * 65535) by (nonlinear_arith)
                    requires a <= 65535, d <= 65535;
                assert(b * e <= 65535 * 65535) by (nonlinear_arith)
                    requires b <= 65535, e <= 65535;
            }
            let num = a * d + b * e;
            proof {
                assert(num as int <= 65535 * (step as int)) by (nonlinear_arith)
                    requires a <= 65535, b <= 65535, f <= step,
                        num as int == a as int * d as int + b as int * e as int,
                        d as int + e as int == step as int;
            }
            let mix = num / (step as u64);
            proof {
                assert(mix <= 65535) by (nonlinear_arith)
                    requires num as int <= 65535 * (step as int), step >= 1,
                        mix as int == num as int / step as int;
            }
            out.push(mix as u16);
            f += 1;
        }
        proof {
            assert((i + 1) * step == i * step + step) by (nonlinear_arith);
            assert((i + 1) * step <= gaps * step) by (nonlinear_arith)
                requires i < gaps;
        }
        i += 1;
    }
    proof {
        assert(1 <= gaps * step <= 65536) by (nonlinear_arith)
            requires 1 <= gaps, 1 <= step, step * gaps <= 65536;
    }
    out.push(points[points.len() - 1]);
    Some(out)
}

/// `w` x `h` samples of `bits` depth, the stream switching from `first` to `after` at row
/// `split` (never when 0), each column pair starting from `vpred` (even rows' two, then odd
/// rows'), passed through `map` if a lossy curve is given; and how many rows came before the
/// damage. The stream has no markers to resync at, so damage shows as a code the table
/// lacks or a sample past the depth, which no camera writes: rows from there on are zeros.
/// `None` for an image too large to count.
#[allow(clippy::too_many_arguments)]
pub fn samples(
    data: &[u8],
    w: usize,
    h: usize,
    bits: u32,
    first: &Huffman,
    after: &Huffman,
    split: usize,
    vpred: [i32; 4],
    map: Option<&[u16]>,
) -> (r: Option<(Vec<u16>, usize)>)
    requires
        first.wf(),
        after.wf(),
        bits == 12 || bits == 14,
        forall|i: int| 0 <= i < 4 ==> -32768 <= #[trigger] vpred[i] < 32768,
    ensures
        r matches Some((out, good)) ==> out.len() == w * h && good <= h,
{
    if h > usize::MAX / 4 || (w > 0 && h > usize::MAX / w) {
        return None;
    }
    proof {
        if w > 0 {
            assert(w * h <= usize::MAX) by (nonlinear_arith)
                requires w > 0, h <= usize::MAX / w;
        } else {
            assert(w * h == 0) by (nonlinear_arith)
                requires w == 0;
        }
    }
    let total = w * h;
    let depth: i32 = if bits == 12 { 4096 } else { 16384 };
    let top: i32 = match map {
        Some(m) => {
            if m.is_empty() || m.len() > 65537 {
                return None;
            }
            (m.len() - 1) as i32
        },
        None => depth - 1,
    };
    let mut out: Vec<u16> = Vec::with_capacity(total);
    while out.len() < total
        invariant
            out.len() <= total,
            forall|i: int| 0 <= i < out.len() ==> #[trigger] out[i] == 0,
        decreases total - out.len(),
    {
        out.push(0);
    }
    let mut stream = Bits::new(data);
    let mut vp = vpred;
    let mut good = h;
    let mut y: usize = 0;
    while y < h
        invariant
            first.wf(),
            after.wf(),
            stream.wf(),
            total == w * h,
            h <= usize::MAX / 4,
            out.len() == total,
            0 <= top <= 65536,
            depth == 4096 || depth == 16384,
            y <= h,
            good <= h,
            forall|i: int| 0 <= i < 4 ==> -65536 < #[trigger] vp[i] < 65536,
            forall|i: int| 0 <= i < out.len() ==> #[trigger] out[i] <= top,
        decreases h - y,
    {
        let table = if y < split || split == 0 { first } else { after };
        let mut hpred: [i32; 2] = [0, 0];
        let mut damaged = false;
        proof {
            assert(y * w + w <= h * w) by (nonlinear_arith)
                requires y < h;
            assert(h * w == w * h) by (nonlinear_arith);
        }
        let row = y * w;
        let mut x: usize = 0;
        while x < w
            invariant
                first.wf(),
                after.wf(),
                table.wf(),
                stream.wf(),
                total == w * h,
                out.len() == total,
                row + w <= total,
                0 <= top <= 65536,
                depth == 4096 || depth == 16384,
                x <= w,
                forall|i: int| 0 <= i < 4 ==> -65536 < #[trigger] vp[i] < 65536,
                forall|i: int| 0 <= i < 2 ==> -65536 < #[trigger] hpred[i] < 65536,
                forall|i: int| 0 <= i < out.len() ==> #[trigger] out[i] <= top,
            decreases w - x,
        {
            // A category without dropped bits is JPEG's difference.
            let diff = if let Some(d) = stream.difference(table.steps()) {
                Some(d)
            } else {
                let window = stream.peek16();
                match table.decode_window(window) {
                    None => None,
                    Some((len, symbol)) => {
                        stream.consume(len);
                        let (n, shift) = ((symbol & 15) as u32, (symbol >> 4) as u32);
                        proof {
                            assert((symbol & 15) <= 15 && (symbol >> 4) <= 15) by (bit_vector);
                        }
                        difference(&mut stream, n, shift)
                    },
                }
            };
            let Some(diff) = diff else {
                damaged = true;
                break;
            };
            let v = if x < 2 {
                let at = (y % 2) * 2 + x;
                let s = vp[at] + diff;
                vp[at] = if 0 <= s && s < depth { s } else { 0 };
                hpred[x] = vp[at];
                s
            } else {
                let s = hpred[x % 2] + diff;
                hpred[x % 2] = if 0 <= s && s < depth { s } else { 0 };
                s
            };
            if v < 0 || v >= depth {
                damaged = true;
                break;
            }
            let kept = if v < top { v } else { top };
            out.set(row + x, kept as u16);
            x += 1;
        }
        if damaged || (stream.overran() && y < h * 3 / 4) {
            good = y;
            break;
        }
        y += 1;
    }
    if let Some(m) = map {
        let mut i: usize = 0;
        while i < total
            invariant
                out.len() == total,
                m.len() == top + 1,
                0 <= top <= 65536,
                i <= total,
                forall|k: int| i <= k < out.len() ==> #[trigger] out[k] <= top,
            decreases total - i,
        {
            let v = m[out[i] as usize];
            out.set(i, v);
            i += 1;
        }
    }
    proof {
        assert(good * w <= h * w) by (nonlinear_arith)
            requires good <= h;
        assert(h * w == w * h) by (nonlinear_arith);
    }
    let mut i = good * w;
    while i < total
        invariant
            out.len() == total,
            i <= total,
        decreases total - i,
    {
        out.set(i, 0);
        i += 1;
    }
    Some((out, good))
}

/// [`samples`]' row from its differences, given 16 bits each in `row`: the first two samples
/// are `start`, every other one the sample two to its left plus its difference. False when a
/// sample leaves the depth, as damage makes it.
pub fn row_from(row: &mut [u16], start: [u16; 2], depth: i32, map: Option<&[u16]>) -> (sound: bool)
    requires
        1 <= depth <= 65536,
    ensures
        final(row).len() == old(row).len(),
{
    let top: i32 = match map {
        Some(m) => {
            if m.is_empty() || 65537 < m.len() {
                return false;
            }
            (m.len() - 1) as i32
        },
        None => depth - 1,
    };
    let mut left: [i32; 2] = [start[0] as i32, start[1] as i32];
    let mut x: usize = 0;
    while x < row.len()
        invariant
            row.len() == old(row).len(),
            1 <= depth <= 65536,
            top >= 0,
            map matches Some(m) ==> m.len() == top + 1,
            0 <= left[0] <= 65535,
            0 <= left[1] <= 65535,
        decreases row.len() - x,
    {
        let c = x % 2;
        let v = if x < 2 { left[c] } else { left[c] + (row[x] as i16) as i32 };
        if v < 0 || v >= depth {
            return false;
        }
        left[c] = v;
        let at = if v <= top { v } else { top };
        row[x] = match map {
            Some(m) => m[at as usize],
            None => at as u16,
        };
        x += 1;
    }
    true
}

}
