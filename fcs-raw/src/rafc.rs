// Ported from craft-libs (<https://github.com/storytold/craft-libs>, crates/raw/src/rafc.rs at
// a72d6f398c5857551f483750cafea9fe45b44de8), under its MIT licence (it is MIT OR Apache-2.0).
// Modified for fcs-raw (2026): its error and limit types, and no header-only mode.
//
// MIT License
//
// Copyright (c) 2026 ArtCraft Team and the craft-libs contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Fujifilm's striped predictive RAW compression.
//!
//! Clean-room implementation: Fabian's prose description of lossless RAF compression
//! (<https://capnfabs.net/posts/fuji-raf-compression-algorithm/>) supplied the broad structure;
//! headers, colour-vector placement, predictors, contexts and adaptation were recovered
//! from sample bytes and black-box comparisons of decoded sensor arrays. No other RAW
//! decoder's source was consulted. See craft-libs' crates/raw/docs/raf-compression.md for its
//! verification.

use crate::{Error, Result};

const BLOCK: usize = 768;
pub(crate) const XTRANS: [[usize; 6]; 6] = [
    [1, 1, 0, 1, 1, 2],
    [1, 1, 2, 1, 1, 0],
    [2, 0, 1, 0, 2, 1],
    [1, 1, 2, 1, 1, 0],
    [1, 1, 0, 1, 1, 2],
    [0, 2, 1, 2, 0, 1],
];
const MASKS: [[u8; 2]; 6] = [[10, 15], [15, 10], [14, 10], [15, 11], [11, 15], [10, 14]];

fn corrupt(why: &str) -> Error {
    Error::from(format!("Fujifilm compressed RAF: {why}"))
}

fn be16(src: &[u8], at: usize) -> Result<usize> {
    let s = src
        .get(at..at.saturating_add(2))
        .ok_or_else(|| corrupt("truncated header"))?;
    let [a, b] = s else {
        return Err(corrupt("truncated header"));
    };
    Ok(u16::from_be_bytes([*a, *b]) as usize)
}

struct Stripe<'a> {
    bytes: &'a [u8],
    quantizers: Option<&'a [u8]>,
    width: usize,
}

pub(crate) fn decode(
    src: &[u8],
    width: usize,
    height: usize,
    bits: u32,
    xtrans: bool,
) -> Result<(Vec<u16>, bool)> {
    let h = src.get(..16).ok_or_else(|| corrupt("truncated header"))?;
    if !h.starts_with(b"IS") {
        return Err(corrupt("missing compression signature"));
    }
    let flag = h
        .get(2)
        .copied()
        .ok_or_else(|| corrupt("truncated header"))?;
    if flag > 1 {
        return Err(corrupt("invalid compression flag"));
    }
    let sensor = h
        .get(3)
        .copied()
        .ok_or_else(|| corrupt("truncated header"))?;
    if sensor != if xtrans { 16 } else { 0 } {
        return Err(corrupt("compression sensor type disagrees with CFA"));
    }
    if !matches!(bits, 12 | 14 | 16) {
        return Err(format!("Fujifilm compressed RAF at {bits} bits is not supported").into());
    }
    let count = h
        .get(13)
        .copied()
        .ok_or_else(|| corrupt("truncated header"))? as usize;
    if h.get(4).copied() != Some(bits as u8)
        || be16(h, 5)? != height
        || be16(h, 9)? != width
        || count == 0
        || count != width.div_ceil(BLOCK)
        || be16(h, 7)? != count * BLOCK
        || be16(h, 11)? != BLOCK
        || height == 0
        || !height.is_multiple_of(6)
        || be16(h, 14)? != height / 6
    {
        return Err(corrupt("inconsistent compression dimensions"));
    }
    let n = width
        .checked_mul(height)
        .ok_or_else(|| corrupt("image too large"))?;
    let table_end = 16 + count * 4;
    let mut offset = table_end.div_ceil(16) * 16;
    let quantizer_start = offset;
    let quantizer_stride = (height / 6).div_ceil(16) * 16;
    if flag == 0 {
        offset += quantizer_stride * count;
        if src.get(quantizer_start..offset).is_none() {
            return Err(corrupt("truncated quantizer tables"));
        }
    }
    let mut stripes = Vec::with_capacity(count);
    for i in 0..count {
        let entry = src
            .get(16 + i * 4..20 + i * 4)
            .ok_or_else(|| corrupt("truncated stripe size table"))?;
        let [a, b, c, d] = entry else {
            return Err(corrupt("truncated stripe size table"));
        };
        let size = u32::from_be_bytes([*a, *b, *c, *d]) as usize;
        let end = offset
            .checked_add(size)
            .ok_or_else(|| corrupt("stripe size overflow"))?;
        // A file cut short leaves its last stripes short or empty: damage, as below.
        let bytes = &src[offset.min(src.len())..end.min(src.len())];
        let quantizers = if flag == 0 {
            Some(
                src.get(
                    quantizer_start + i * quantizer_stride
                        ..quantizer_start + i * quantizer_stride + height / 6,
                )
                .ok_or_else(|| corrupt("truncated quantizer table"))?,
            )
        } else {
            None
        };
        stripes.push(Stripe {
            bytes,
            quantizers,
            width: (width - i * BLOCK).min(BLOCK),
        });
        offset = end;
    }
    // The stripes are independent: a thread each (a few to a dozen).
    let decoded: Vec<(Vec<u16>, usize)> = std::thread::scope(|scope| {
        let jobs: Vec<_> = stripes
            .iter()
            .map(|s| scope.spawn(move || decode_stripe(s, height, bits, xtrans)))
            .collect();
        jobs.into_iter()
            .map(|j| j.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect::<Result<_>>()
    })?;
    if decoded.iter().all(|(_, rows)| *rows == 0) {
        return Err(corrupt("no stripe decodes"));
    }
    let partial = decoded.iter().any(|(_, rows)| *rows < height);
    let mut output = vec![0; n];
    for (i, (stripe, (data, _))) in stripes.iter().zip(&decoded).enumerate() {
        for (row, samples) in output
            .chunks_exact_mut(width)
            .zip(data.chunks_exact(stripe.width))
        {
            row.get_mut(i * BLOCK..i * BLOCK + stripe.width)
                .ok_or_else(|| corrupt("invalid stripe placement"))?
                .copy_from_slice(samples);
        }
    }
    Ok((output, partial))
}

struct Bits<'a> {
    src: &'a [u8],
    pos: usize,
    acc: u64,
    available: u32,
}

impl<'a> Bits<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            pos: 0,
            acc: 0,
            available: 0,
        }
    }

    /// Tops the accumulator up to at least 57 bits, or to every remaining byte near the end of the stream.
    #[inline]
    fn refill(&mut self) {
        while self.available <= 56 {
            let Some(&b) = self.src.get(self.pos) else {
                return;
            };
            self.pos += 1;
            self.acc = (self.acc << 8) | u64::from(b);
            self.available += 8;
        }
    }

    #[inline]
    fn get(&mut self, n: u32) -> Result<u32> {
        if self.available < n {
            self.refill();
            if self.available < n {
                return Err(corrupt("truncated entropy stream"));
            }
        }
        self.available -= n;
        Ok(((self.acc >> self.available) & ((1u64 << n) - 1)) as u32)
    }

    /// Reads the unary prefix: the zeros before the next one bit, which is consumed. Errors exactly where reading
    /// bit by bit would: more than `limit` zeros, or a stream that ends first.
    #[inline]
    fn zeros(&mut self, limit: u32) -> Result<u32> {
        let mut zeros = 0;
        loop {
            if self.available == 0 {
                self.refill();
                if self.available == 0 {
                    return Err(corrupt("truncated entropy stream"));
                }
            }
            // the unread bits, left-aligned; the zeros shifted in below them are cut off by `min`
            let run = (self.acc << (64 - self.available))
                .leading_zeros()
                .min(self.available);
            if zeros + run > limit {
                return Err(corrupt("invalid residual escape"));
            }
            zeros += run;
            if run < self.available {
                self.available -= run + 1;
                return Ok(zeros);
            }
            self.available = 0;
        }
    }

    fn residual(&mut self, k: u32, bits: u32, range: u32, limit: u32) -> Result<i32> {
        let zeros = self.zeros(limit)?;
        let code = if zeros == limit {
            self.get(bits)? + 1
        } else {
            (zeros << k) | self.get(k)?
        };
        if code > range {
            return Err(corrupt(&format!(
                "residual {code} outside sample range {range} (k={k}, prefix={zeros}, bits={bits}, position={})",
                self.pos * 8 - self.available as usize
            )));
        }
        Ok(if code & 1 == 0 {
            (code / 2) as i32
        } else {
            -((code / 2) as i32) - 1
        })
    }
}

#[derive(Clone, Copy)]
struct State {
    sum: u32,
    count: u32,
}

impl State {
    /// The smallest `k` with `count << k >= sum`. `count << k0` has the bit length of `sum` (for `k0` the bit-length
    /// difference), so it is at most one step short.
    #[inline]
    fn k(self) -> u32 {
        let k = self
            .count
            .leading_zeros()
            .saturating_sub(self.sum.leading_zeros());
        k + u32::from(self.count << k < self.sum)
    }

    #[inline]
    fn update(&mut self, delta: i32) {
        self.sum += delta.unsigned_abs();
        if self.count == 64 {
            self.sum >>= 1;
            self.count >>= 1;
        }
        self.count += 1;
    }
}

#[inline]
fn quant(v: i32, near: u32, t: &[u32; 3]) -> i32 {
    let a = v.unsigned_abs();
    let bucket = if a <= near {
        0
    } else if a < t[0] {
        1
    } else if a < t[1] {
        2
    } else if a < t[2] {
        3
    } else {
        4
    };
    if v < 0 { -bucket } else { bucket }
}

#[inline]
fn even_prediction(nw: i32, n: i32, ne: i32, nn: i32) -> i32 {
    let (a, b, c) = ((nw - n).abs(), (ne - n).abs(), (nn - n).abs());
    let pair = if a > b && a > c {
        ne + nn
    } else if b > a && b > c {
        nw + nn
    } else {
        nw + ne
    };
    (pair + 2 * n) >> 2
}

/// Residual coding parameters of one precision (`2 * precision + 1` is the quantizer step).
#[derive(Clone, Copy)]
struct Coding {
    range: u32,
    bits: u32,
    limit: u32,
    step: i32,
}

impl Coding {
    fn new(max: u32, sample_bits: u32, precision: u32) -> Self {
        let range = (max + 2 * precision) / (2 * precision + 1) + 1;
        let bits = 32 - (range - 1).leading_zeros();
        Self {
            range,
            bits,
            limit: 4 * sample_bits - bits - 1,
            step: (2 * precision + 1) as i32,
        }
    }
}

/// Everything that depends only on a six-row group's quantizer, computed when the quantizer changes.
struct Group {
    near: u32,
    thresholds: [u32; 3],
    main: Coding,
    /// Precisions 0, 1 and 2 for the low-gradient sites.
    fine: [Coding; 3],
}

impl Group {
    fn new(near: u32, max: u32, sample_bits: u32) -> Self {
        Self {
            near,
            thresholds: [18 + 3 * near, 67 + 5 * near, 276 + 7 * near],
            main: Coding::new(max, sample_bits, near),
            fine: [0, 1, 2].map(|p| Coding::new(max, sample_bits, p)),
        }
    }
}

fn seed(max: u32, near: u32) -> State {
    let range = (max + 2 * near) / (2 * near + 1) + 1;
    State {
        sum: ((range + 32) / 64).max(2),
        count: 1,
    }
}

/// Colour vectors of one stripe, kept for the rows of a six-row group plus the two rows above it. Red and blue get
/// three rows per group, green six; they are stored one after the other in one buffer of rows `stride` wide.
const ROWS: [usize; 3] = [5, 8, 5];
const BASE: [usize; 3] = [0, 5, 13];
const TOTAL_ROWS: usize = 18;

/// The three lines a sample is predicted from: the two above and the one being decoded. Each line has one edge
/// cell on both sides, which the new line takes from the line above.
struct Lines<'a> {
    above2: &'a [i32],
    above: &'a [i32],
    current: &'a mut [i32],
}

impl<'a> Lines<'a> {
    fn new(plane: &'a mut [i32], y: usize, stride: usize) -> Self {
        let (done, rest) = plane.split_at_mut(y * stride);
        let done: &[i32] = done;
        let current = &mut rest[..stride];
        let above = &done[(y - 1) * stride..];
        let above2 = &done[(y - 2) * stride..(y - 1) * stride];
        current[0] = above[1];
        current[stride - 1] = above[stride - 2];
        Self {
            above2,
            above,
            current,
        }
    }
}

struct Coder<'a> {
    reader: Bits<'a>,
    states: [[[State; 41]; 2]; 3],
    /// Smooth regions retain finer precision and independent state across block quantizer changes.
    fine: [[[[State; 5]; 2]; 3]; 3],
    max: u32,
    xtrans: bool,
}

impl Coder<'_> {
    /// Decodes one sample's residual with the context its gradients select and applies it to the prediction.
    #[inline]
    fn residual(
        &mut self,
        g: &Group,
        pair: usize,
        odd: usize,
        (d1, d2): (i32, i32),
        predict: i32,
    ) -> Result<i32> {
        let near = g.near;
        let contrast = d1.unsigned_abs() + d2.unsigned_abs();
        let precision = match contrast {
            0..=5 => 0,
            6 => near.min(1),
            7 => near.min(2),
            _ => near,
        };
        let (context, state, coding) = if precision < near {
            let sign = |v: i32| {
                if v.unsigned_abs() <= precision {
                    0
                } else {
                    v.signum()
                }
            };
            let context = 3 * sign(d1) + sign(d2);
            (
                context,
                &mut self.fine[precision as usize][pair % 3][odd][context.unsigned_abs() as usize],
                g.fine[precision as usize],
            )
        } else {
            let context = 9 * quant(d1, near, &g.thresholds) + quant(d2, near, &g.thresholds);
            (
                context,
                &mut self.states[pair % 3][odd][context.unsigned_abs() as usize],
                g.main,
            )
        };
        let mut delta = self
            .reader
            .residual(state.k(), coding.bits, coding.range, coding.limit)?;
        state.update(delta);
        if context < 0 {
            delta = -delta;
        }
        let mut value = predict + delta * coding.step;
        if value < -(precision as i32) {
            value += coding.range as i32 * coding.step;
        } else if value > (self.max + precision) as i32 {
            value -= coding.range as i32 * coding.step;
        }
        Ok(value.clamp(0, self.max as i32))
    }

    /// One position of the two colour lines of a pair: the even column (`odd == 0`) or the one seven behind it.
    #[inline]
    fn position(
        &mut self,
        g: &Group,
        pair: usize,
        odd: usize,
        pos: usize,
        lines: &mut [Lines<'_>; 2],
    ) -> Result<()> {
        let x = pos + 1;
        for (which, l) in lines.iter_mut().enumerate() {
            let (nw, north, ne) = (l.above[x - 1], l.above[x], l.above[x + 1]);
            let real = !self.xtrans || (MASKS[pair][which] >> (pos % 4)) & 1 != 0;
            l.current[x] = if odd == 0 {
                let nn = l.above2[x];
                let predict = even_prediction(nw, north, ne, nn);
                if real {
                    self.residual(g, pair, 0, (north - nn, nw - north), predict)?
                } else {
                    predict
                }
            } else {
                let (west, east) = (l.current[x - 1], l.current[x + 1]);
                let predict = if (nw.min(ne)..=nw.max(ne)).contains(&north) {
                    (west + east) >> 1
                } else {
                    (west + east + 2 * north) >> 2
                };
                if real {
                    self.residual(g, pair, 1, (north - nw, nw - west), predict)?
                } else {
                    predict
                }
            };
        }
        Ok(())
    }

    /// Decodes the six colour-vector pairs of one group into `buf`.
    fn group(&mut self, g: &Group, buf: &mut [i32], size: usize) -> Result<()> {
        let stride = size + 2;
        let (red, rest) = buf.split_at_mut(ROWS[0] * stride);
        let (green, blue) = rest.split_at_mut(ROWS[1] * stride);
        for pair in 0..6 {
            let mut lines = if pair % 2 == 0 {
                [
                    Lines::new(&mut *red, 2 + pair / 2, stride),
                    Lines::new(&mut *green, 2 + pair, stride),
                ]
            } else {
                [
                    Lines::new(&mut *green, 2 + pair, stride),
                    Lines::new(&mut *blue, 2 + pair / 2, stride),
                ]
            };
            for even in (0..size + 8).step_by(2) {
                if even < size {
                    self.position(g, pair, 0, even, &mut lines)?;
                }
                if even >= 7 && even - 7 < size {
                    self.position(g, pair, 1, even - 7, &mut lines)?;
                }
            }
        }
        Ok(())
    }
}

/// For each of the six rows of a group, where each output sample sits in the colour-vector buffer.
fn placement(xtrans: bool, width: usize, stride: usize) -> [Vec<usize>; 6] {
    std::array::from_fn(|y| {
        (0..width)
            .map(|x| {
                let colour = if xtrans {
                    XTRANS[y][x % 6]
                } else {
                    match (y % 2, x % 2) {
                        (0, 0) => 0,
                        (1, 1) => 2,
                        _ => 1,
                    }
                };
                let row = 2 + if colour == 1 { y } else { y / 2 };
                let col = 1 + if xtrans {
                    2 * (x / 3) + (x % 3).min(1)
                } else {
                    x / 2
                };
                (BASE[colour] + row) * stride + col
            })
            .collect()
    })
}

/// A stripe's samples and how many of its rows they are: on damage, the rows decoded
/// before it (each six-row group is checked only as a whole).
fn decode_stripe(
    stripe: &Stripe<'_>,
    height: usize,
    bits: u32,
    xtrans: bool,
) -> Result<(Vec<u16>, usize)> {
    let size = if xtrans { BLOCK * 2 / 3 } else { BLOCK / 2 };
    let stride = size + 2;
    let max = (1u32 << bits) - 1;
    let mut coder = Coder {
        reader: Bits::new(stripe.bytes),
        states: [[[seed(max, 0); 41]; 2]; 3],
        fine: [
            [[[seed(max, 0); 5]; 2]; 3],
            [[[seed(max, 1); 5]; 2]; 3],
            [[[seed(max, 2); 5]; 2]; 3],
        ],
        max,
        xtrans,
    };
    let mut last_near = None;
    let mut group = Group::new(0, max, bits);
    let n = height
        .checked_mul(stripe.width)
        .ok_or_else(|| corrupt("image too large"))?;
    // a capacity hint only: the stripe's declared height is the file's word, so the reservation is capped at a sample
    // per bit of the stripe's real bytes (all stripes reserve in parallel; a one-byte stripe must not take 2 GiB)
    let mut output = Vec::with_capacity(n.min(stripe.bytes.len().saturating_mul(8)));
    let place = placement(xtrans, stripe.width, stride);
    let mut buf = vec![0i32; TOTAL_ROWS * stride];
    for index in 0..height / 6 {
        let near = match stripe.quantizers {
            Some(q) => u32::from(
                *q.get(index)
                    .ok_or_else(|| corrupt("truncated quantizer table"))?,
            ),
            None => 0,
        };
        if last_near != Some(near) {
            coder.states = [[[seed(max, near); 41]; 2]; 3];
            group = Group::new(near, max, bits);
            last_near = Some(near);
        }
        if coder.group(&group, &mut buf, size).is_err() {
            return Ok((output, index * 6));
        }
        for row in &place {
            output.extend(row.iter().map(|&at| buf[at] as u16));
        }
        // the last two rows of each colour are the next group's rows above
        for (base, rows) in BASE.iter().zip(ROWS) {
            buf.copy_within(
                (base + rows - 2) * stride..(base + rows) * stride,
                base * stride,
            );
        }
    }
    Ok((output, height))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// A one-byte stripe declaring the tallest height the header can carry fails as corrupt (its capacity hint is
    /// capped at the stripe's bits, not the declared height × 768 samples).
    #[test]
    fn a_tiny_stripe_with_a_huge_height_decodes_nothing() {
        let stripe = Stripe {
            bytes: &[0],
            quantizers: None,
            width: BLOCK,
        };
        for xtrans in [false, true] {
            let (samples, rows) = decode_stripe(&stripe, 65532, 14, xtrans).unwrap();
            assert_eq!((samples.len(), rows), (0, 0), "xtrans {xtrans}");
        }
    }

    /// Procedural zero residuals: no camera media or encoder dependency.
    fn zero_stream(bits: u32, xtrans: bool, quantizers: Option<&[u8]>) -> Vec<u8> {
        let groups = quantizers.map_or(3, <[u8]>::len);
        let mut main = [[(1u32 << (bits - 6), 1u32); 2]; 3];
        let mut fine = main;
        let mut previous = None;
        let mut stream = Vec::new();
        for group in 0..groups {
            let q = quantizers.map_or(0, |q| q[group]);
            if previous != Some(q) {
                main = [[(1u32 << (bits - 6), 1u32); 2]; 3];
                previous = Some(q);
            }
            for (pair, masks) in MASKS.iter().enumerate() {
                let width = if xtrans { 512 } else { 384 };
                for even in (0usize..width + 8).step_by(2) {
                    for (parity, column) in [(0, Some(even)), (1, even.checked_sub(7))] {
                        let Some(column) = column.filter(|&x| x < width) else {
                            continue;
                        };
                        for mask in masks {
                            if xtrans && (mask >> (column % 4)) & 1 == 0 {
                                continue;
                            }
                            let (sum, count) =
                                &mut if q == 0 { &mut main } else { &mut fine }[pair % 3][parity];
                            let k = 32 - (sum.saturating_sub(1) / *count).leading_zeros();
                            stream.push(true);
                            stream.extend(std::iter::repeat_n(false, k as usize));
                            if *count == 64 {
                                *sum /= 2;
                                *count /= 2;
                            }
                            *count += 1;
                        }
                    }
                }
            }
        }
        stream
            .chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0, |b, (i, bit)| b | (u8::from(*bit) << (7 - i)))
            })
            .collect()
    }

    fn compressed(bits: u32, xtrans: bool, quantizers: Option<&[u8]>) -> Vec<u8> {
        let groups = quantizers.map_or(3, <[u8]>::len);
        let stream = zero_stream(bits, xtrans, quantizers);
        // Two stripes; the second is mostly padding, which must never enter the output.
        let mut out = b"IS".to_vec();
        out.extend_from_slice(&[
            u8::from(quantizers.is_none()),
            if xtrans { 16 } else { 0 },
            bits as u8,
        ]);
        for v in [groups as u16 * 6, 1536, 780, 768] {
            out.extend_from_slice(&v.to_be_bytes());
        }
        out.push(2);
        out.extend_from_slice(&(groups as u16).to_be_bytes());
        for _ in 0..2 {
            out.extend_from_slice(&(stream.len() as u32).to_be_bytes());
        }
        out.resize(32, 0);
        if let Some(q) = quantizers {
            for _ in 0..2 {
                out.extend_from_slice(q);
                out.resize(out.len() + q.len().div_ceil(16) * 16 - q.len(), 0);
            }
        }
        out.extend_from_slice(&stream);
        out.extend_from_slice(&stream);
        out
    }

    #[test]
    fn lossless_and_lossy_bayer_and_xtrans_stripes() {
        for bits in [12, 14, 16] {
            for xtrans in [false, true] {
                for q in [None, Some([2, 0, 5].as_slice())] {
                    let src = compressed(bits, xtrans, q);
                    let out = decode(&src, 780, 18, bits, xtrans).unwrap();
                    assert_eq!(out, (vec![0; 780 * 18], false));
                }
            }
        }
    }

    #[test]
    fn malformed_headers_and_truncated_entropy_are_errors() {
        let valid = compressed(14, true, Some(&[1, 2, 0]));
        for len in 0..96 {
            assert!(
                decode(&valid[..len], 780, 18, 14, true).is_err(),
                "length {len}"
            );
        }
        for at in [2, 3, 4, 5, 7, 9, 11, 13, 14] {
            let mut src = valid.clone();
            src[at] ^= 0xff;
            assert!(decode(&src, 780, 18, 14, true).is_err(), "header byte {at}");
        }
        // A stripe size past the end of the file reads as the file cut short.
        let mut src = valid.clone();
        src[16] ^= 0xff;
        assert!(decode(&src, 780, 18, 14, true).unwrap().1);
        assert!(decode(&valid, usize::MAX, usize::MAX, 14, true).is_err());
        let mut reader = Bits::new(&[0; 64]);
        assert!(reader.residual(0, 14, 16384, 41).is_err());
    }

    #[test]
    fn damage_keeps_the_groups_before_it() {
        let valid = compressed(14, false, Some(&[1, 2, 0]));
        let (full, partial) = decode(&valid, 780, 18, 14, false).unwrap();
        assert!(!partial);
        // The second stripe cut short by the end of the file: flagged, the first intact.
        let stream = (valid.len() - 96) / 2;
        let (out, partial) =
            decode(&valid[..valid.len() - stream / 2], 780, 18, 14, false).unwrap();
        assert!(partial);
        assert_eq!(out, full);
        // Ones where the first stripe's codes should be: an escape out of range at once.
        let mut damaged = valid.clone();
        damaged[96..96 + stream / 2].fill(0);
        let (_, partial) = decode(&damaged, 780, 18, 14, false).unwrap();
        assert!(partial);
        // With no stripe left there is no image.
        assert!(decode(&valid[..96], 780, 18, 14, false).is_err());
    }

    #[test]
    fn residual_sign_wrap_and_escape() {
        // Ordinary codes 0, 1, 2, 3 with k=2; then the escape for -8192.
        let mut stream = vec![
            true, false, false, true, false, true, true, true, false, true, true, true,
        ];
        stream.extend(std::iter::repeat_n(false, 41));
        stream.push(true);
        let escaped = 16382u32;
        stream.extend((0..14).rev().map(|i| (escaped >> i) & 1 != 0));
        let bytes: Vec<u8> = stream
            .chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0, |b, (i, bit)| b | (u8::from(*bit) << (7 - i)))
            })
            .collect();
        let mut reader = Bits::new(&bytes);
        for delta in [0, -1, 1, -2, -8192] {
            assert_eq!(reader.residual(2, 14, 16384, 41).unwrap(), delta);
        }
        assert_eq!(even_prediction(1112, 858, 1104, 1152), 983);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]
        #[test]
        fn malformed_streams_never_panic(data in prop::collection::vec(any::<u8>(), 0..2048), quantizer in any::<u8>(), bits in prop::sample::select(vec![12,14,16]), xtrans in any::<bool>()) {
            let mut src = compressed(bits, xtrans, Some(&[quantizer]));
            let start = 64;
            src.truncate(start);
            for i in [16, 20] { src[i..i+4].copy_from_slice(&(data.len() as u32).to_be_bytes()); }
            src.extend_from_slice(&data);
            src.extend_from_slice(&data);
            let _ = decode(&src, 780, 6, bits, xtrans);
        }

        /// The word-at-a-time reader returns what reading bit by bit returns, and fails where it fails: long zero
        /// runs, the escape limit and the end of the stream included.
        #[test]
        fn bit_reader_matches_reading_bit_by_bit(
            data in prop::collection::vec(prop_oneof![3 => Just(0u8), 1 => any::<u8>()], 0..64),
            reads in prop::collection::vec((any::<bool>(), 0u32..=24, 0u32..=63), 1..200),
        ) {
            let bit = |i: usize| data.get(i / 8).map(|b| (b >> (7 - i % 8)) & 1 == 1);
            let mut at = 0usize;
            let mut reader = Bits::new(&data);
            for (prefix, n, limit) in reads {
                let expected = if prefix {
                    let mut zeros = 0;
                    loop {
                        let Some(b) = bit(at) else { break Err("truncated") };
                        at += 1;
                        if b {
                            break Ok(zeros);
                        }
                        zeros += 1;
                        if zeros > limit {
                            break Err("escape");
                        }
                    }
                } else if at + n as usize > data.len() * 8 {
                    Err("truncated")
                } else {
                    let value = (0..n as usize).fold(0, |v, i| (v << 1) | u32::from(bit(at + i) == Some(true)));
                    at += n as usize;
                    Ok(value)
                };
                let actual = if prefix { reader.zeros(limit) } else { reader.get(n) };
                match (expected, actual) {
                    (Ok(want), Ok(got)) => prop_assert_eq!(want, got),
                    (Err(want), Err(got)) => {
                        prop_assert!(got.to_string().contains(want), "{got}");
                        break;
                    }
                    (want, got) => prop_assert!(false, "expected {want:?}, got {got:?}"),
                }
            }
        }
    }
}
