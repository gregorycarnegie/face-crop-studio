//! Panasonic's 2007-2017 compressor, its packed 128-bit words and RawFormat 6, checked by
//! tools/verus: every byte read lies in its block or word, every shift is narrower than its
//! word, and no predictor or sum overflows.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(
    clippy::manual_range_contains,
    clippy::question_mark,
    clippy::manual_div_ceil
)]

// Lemmas the proofs call; normal builds erase the proofs.
#[allow(unused_imports)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// The compressor's block size.
pub const BLOCK: usize = 0x4000;

/// The bit reader of Panasonic's 2007-2017 compressor: the data is cut into 16 KiB blocks,
/// each stored with its two parts swapped at `split`, and read as one little-endian
/// bitstream addressed backwards from the block's end, in 16-byte groups read forwards.
pub struct Bits<'a> {
    /// The coded data.
    pub data: &'a [u8],
    /// Where the next block starts in `data`.
    pub next: usize,
    /// Where each block's parts are swapped.
    pub split: usize,
    /// The current block, unswapped, with two bytes of slack.
    pub block: Vec<u8>,
    /// Bit position in the block, counting down; 0 when the next read needs a new block.
    pub at: u32,
}

impl<'a> Bits<'a> {
    /// The block keeps its slack and the split lies in it.
    pub open spec fn wf(&self) -> bool {
        &&& self.block.len() == BLOCK + 2
        &&& self.split <= BLOCK
    }

    /// A reader at the start of `data`.
    pub fn new(data: &'a [u8], split: usize) -> (b: Self)
        ensures
            b.wf(),
    {
        let mut block = Vec::with_capacity(BLOCK + 2);
        while block.len() < BLOCK + 2
            invariant
                block.len() <= BLOCK + 2,
            decreases BLOCK + 2 - block.len(),
        {
            block.push(0u8);
        }
        Bits { data, next: 0, split: if split < BLOCK { split } else { BLOCK }, block, at: 0 }
    }

    /// `len` bytes of `data` from `from` into the block from `to`, as many as there are.
    fn fill(&mut self, from: usize, len: usize, to: usize)
        requires
            old(self).wf(),
            to + len <= BLOCK,
        ensures
            final(self).wf(),
            final(self).data == old(self).data,
            final(self).split == old(self).split,
    {
        let mut i: usize = 0;
        while i < len
            invariant
                self.wf(),
                self.data == old(self).data,
                self.split == old(self).split,
                to + len <= BLOCK,
            decreases len - i,
        {
            if from > self.data.len() || i >= self.data.len() - from {
                return;
            }
            let b = self.data[from + i];
            self.block.set(to + i, b);
            i += 1;
        }
    }

    /// The next `n` bits, at most 9 (two bytes less the bit offset; the format reads 2, 4
    /// and 8); zeros past the end of the data.
    pub fn take(&mut self, n: u32) -> (v: u32)
        requires
            old(self).wf(),
            n <= 9,
        ensures
            final(self).wf(),
            n == 2 ==> v < 4,
            n == 4 ==> v < 16,
            n == 8 ==> v < 256,
    {
        if self.at == 0 {
            let (head, tail) = (BLOCK - self.split, self.split);
            let mut i: usize = 0;
            while i < BLOCK + 2
                invariant
                    self.wf(),
                decreases BLOCK + 2 - i,
            {
                self.block.set(i, 0);
                i += 1;
            }
            let next = self.next;
            self.fill(next, head, tail);
            if next <= usize::MAX - head {
                self.fill(next + head, tail, 0);
            }
            self.next = self.next.saturating_add(BLOCK);
        }
        let back = self.at.wrapping_sub(n);
        let at = back & (BLOCK as u32 * 8 - 1);
        self.at = at;
        let byte = ((at >> 3u32) ^ 0x3ff0) as usize;
        proof {
            assert(back & 0x1ffffu32 <= 0x1ffff) by (bit_vector);
            assert(((at >> 3u32) ^ 0x3ff0u32) < 0x4000u32 && at & 7 <= 7) by (bit_vector)
                requires at <= 0x1ffffu32;
        }
        let word = self.block[byte] as u32 | (self.block[byte + 1] as u32) << 8u32;
        let low = at & 7;
        proof {
            assert(1u32 <= (1u32 << n)) by (bit_vector) requires n <= 9u32;
            let v = (word >> low) & (((1u32 << n) - 1) as u32);
            assert((n == 2 ==> v < 4) && (n == 4 ==> v < 16) && (n == 8 ==> v < 256)) by (bit_vector)
                requires v == (word >> low) & (((1u32 << n) - 1) as u32), n <= 9u32;
        }
        (word >> low) & ((1u32 << n) - 1)
    }
}

/// The sample after `p0` in its channel: a step in units of `1 << sh`, 0 for no change.
#[inline(always)]
fn step_v4(p0: i32, step: i32, sh: u32) -> (p: i32)
    requires
        0 <= p0 <= 4096 * 14,
        0 <= step < 256,
        sh <= 4,
    ensures
        0 <= p <= p0 + 4096,
{
    proof {
        assert(0 <= (0x80i32 << sh) <= 2048 && 0 <= (step << sh) <= 4080 && 1i32 <= (1i32 << sh))
            by (bit_vector)
            requires sh <= 4u32, 0 <= step < 256i32;
    }
    let p1 = p0 - (0x80i32 << sh);
    let p2 = if p1 < 0 || sh == 4 { p1 & ((1i32 << sh) - 1) } else { p1 };
    proof {
        assert((p1 < 0 || sh == 4) ==> 0 <= (p1 & (((1i32 << sh) - 1) as i32))
            && (p1 & (((1i32 << sh) - 1) as i32)) <= 15) by (bit_vector)
            requires sh <= 4u32, -2048 <= p1;
    }
    if step == 0 { p0 } else { p2 + (step << sh) }
}

/// The shift that the 2-bit code `s` sets.
#[inline(always)]
fn shift_v4(s: u32) -> (sh: u32)
    requires
        s < 4,
    ensures
        sh <= 4,
{
    assert(s < 4u32 ==> (4u32 >> ((3 - s) as u32)) <= 4) by (bit_vector);
    4u32 >> (3 - s)
}

/// [`decode_v4`] of rows that are whole groups, from group number `from` on: a group takes 128
/// bits whatever it holds, so each is a word that stands alone.
pub fn groups_v4(data: &[u8], from: usize, split: usize, out: &mut [u16])
    requires
        from + old(out).len() <= usize::MAX / 32,
{
    let split = if split < BLOCK { split } else { BLOCK };
    let mut k: usize = 0;
    while k < out.len() / 14
        invariant
            split <= BLOCK,
            out.len() == old(out).len(),
            from + out.len() <= usize::MAX / 32,
        decreases out.len() / 14 - k,
    {
        let word = word(data, from + k, split);
        group_v4(word, &mut out[14 * k..14 * k + 14]);
        k += 1;
    }
}

/// A group of [`groups_v4`], its fields from the word's top bit down.
#[inline]
fn group_v4(word: u128, out: &mut [u16])
    requires
        old(out).len() == 14,
{
    let first = (word >> 116u128) as u32 & 0xfff;
    let second = (word >> 104u128) as u32 & 0xfff;
    assert(first & 0xfff <= 0xfff && ((word >> 116u128) as u32 & 0xfff) <= 0xfff
        && ((word >> 104u128) as u32 & 0xfff) <= 0xfff) by (bit_vector);
    if first < 16 || second < 16 {
        late_v4(word, out);
        return;
    }
    // Both channels start at once, as nearly all do, and every field has its place: four times
    // a shift and three steps.
    let mut pred: [i32; 2] = [first as i32, second as i32];
    out[0] = first as u16;
    out[1] = second as u16;
    let mut t: usize = 0;
    while t < 4
        invariant
            t <= 4,
            out.len() == 14,
            forall|c: int| 0 <= c < 2 ==> 0 <= #[trigger] pred[c] <= 4096 * (2 + 3 * t),
        decreases 4 - t,
    {
        let three = (word >> ((78 - 26 * t) as u128)) as u32;
        assert((three >> 24u32) & 3 < 4) by (bit_vector);
        let shift = shift_v4((three >> 24u32) & 3);
        let mut j: usize = 0;
        while j < 3
            invariant
                t < 4,
                j <= 3,
                shift <= 4,
                out.len() == 14,
                forall|c: int| 0 <= c < 2 ==> 0 <= #[trigger] pred[c] <= 4096 * (2 + 3 * t + j),
            decreases 3 - j,
        {
            let i = 2 + 3 * t + j;
            let step = (three >> ((16 - 8 * j) as u32)) & 0xff;
            assert((three >> ((16 - 8 * j) as u32)) & 0xff <= 0xff) by (bit_vector);
            let p = step_v4(pred[i % 2], step as i32, shift);
            pred[i % 2] = p;
            out[i] = p as u16;
            j += 1;
        }
        t += 1;
    }
}

/// [`group_v4`] whatever its fields: a channel starts at its first eight bits that are not 0.
#[inline(never)]
fn late_v4(word: u128, out: &mut [u16])
    requires
        old(out).len() == 14,
{
    let mut at: u32 = 128;
    let (mut pred, mut started) = ([0i32; 2], [0u32; 2]);
    let mut shift: u32 = 0;
    let mut i: usize = 0;
    while i < 14
        invariant
            out.len() == 14,
            at <= 128,
            shift <= 4,
            i <= 14,
            forall|c: int| 0 <= c < 2 ==> 0 <= #[trigger] pred[c] <= 4096 * i,
        decreases 14 - i,
    {
        let c = i % 2;
        if i % 3 == 2 && at >= 2 {
            shift = shift_v4(take(word, &mut at, 2));
        }
        let eight = if at >= 8 { take(word, &mut at, 8) } else { 0 };
        if started[c] != 0 {
            pred[c] = step_v4(pred[c], eight as i32, shift);
        } else {
            started[c] = eight;
            if (eight != 0 || i > 11) && at >= 4 {
                let low = take(word, &mut at, 4);
                assert((eight << 4u32 | low) < 4096u32) by (bit_vector)
                    requires eight < 256u32, low < 16u32;
                pred[c] = (eight << 4u32 | low) as i32;
            }
        }
        out[i] = pred[c] as u16;
        i += 1;
    }
}

/// Decode `width` x `height` samples of the 2007-2017 compressor (RawFormat 1 to 4): in
/// groups of 14 pixels, two interleaved channels each start with a 12-bit value and then
/// change by 8-bit steps scaled by a shift that every third pixel sets.
pub fn decode_v4(data: &[u8], width: usize, height: usize, split: usize) -> (out: Vec<u16>)
    requires
        width * height <= usize::MAX,
{
    let mut bits = Bits::new(data, split);
    let mut out = Vec::with_capacity(width * height);
    let mut shift = 0u32;
    let mut row: usize = 0;
    while row < height
        invariant
            bits.wf(),
            shift <= 4,
        decreases height - row,
    {
        let (mut pred, mut started) = ([0i32; 2], [0u32; 2]);
        let mut col: usize = 0;
        while col < width
            invariant
                bits.wf(),
                shift <= 4,
                forall|c: int| 0 <= c < 2 ==> 0 <= #[trigger] pred[c] <= 4096 * (if col % 14 == 0 {
                    14int
                } else {
                    (col % 14) as int
                }),
            decreases width - col,
        {
            let i = col % 14;
            let c = i % 2;
            if i == 0 {
                pred = [0; 2];
                started = [0; 2];
            }
            if i % 3 == 2 {
                let s = bits.take(2);
                shift = shift_v4(s);
            }
            if started[c] != 0 {
                let step = bits.take(8) as i32;
                pred[c] = step_v4(pred[c], step, shift);
            } else {
                started[c] = bits.take(8);
                if started[c] != 0 || i > 11 {
                    let low = bits.take(4);
                    let s = started[c];
                    proof {
                        assert((s << 4u32 | low) < 4096u32) by (bit_vector)
                            requires s < 256u32, low < 16u32;
                    }
                    pred[c] = (s << 4u32 | low) as i32;
                }
            }
            let p = pred[c];
            out.push(if p < 0 { 0 } else if p > 0xFFFF { 0xFFFFu16 } else { p as u16 });
            col += 1;
        }
        row += 1;
    }
    out
}

/// The file offset of byte `q` of the logical stream whose 16 KiB blocks are stored with
/// their parts swapped at `split`.
fn byte_at(q: usize, split: usize) -> (at: usize)
    requires
        split <= BLOCK,
        q <= usize::MAX - BLOCK,
{
    let (block, within) = (q / BLOCK, q % BLOCK);
    block * BLOCK + if within >= split { within - split } else { within + BLOCK - split }
}

/// Little-endian 128-bit word `k` of the logical stream; zeros past the end of the data.
fn word(data: &[u8], k: usize, split: usize) -> u128
    requires
        split <= BLOCK,
        k <= (usize::MAX - BLOCK) / 16 - 1,
{
    // Its bytes are apart only where the swapped parts meet.
    let first = byte_at(k * 16, split);
    if first < data.len() && data.len() - first >= 16 && byte_at(k * 16 + 15, split) == first + 15 {
        return whole_word(data, first);
    }
    let mut w: u128 = 0;
    let mut i: usize = 0;
    while i < 16
        invariant
            split <= BLOCK,
            k <= (usize::MAX - BLOCK) / 16 - 1,
        decreases 16 - i,
    {
        let at = byte_at(k * 16 + i, split);
        let b = if at < data.len() { data[at] } else { 0 };
        w |= (b as u128) << ((8 * i) as u128);
        i += 1;
    }
    w
}

/// The 16 bytes from `at` as a little-endian word.
#[inline]
fn whole_word(data: &[u8], at: usize) -> u128
    requires
        at + 16 <= data.len(),
{
    half_word(data, at) as u128 | (half_word(data, at + 8) as u128) << 64u128
}

/// The 8 bytes from `at` as a little-endian word.
#[inline]
fn half_word(data: &[u8], at: usize) -> u64
    requires
        at + 8 <= data.len(),
{
    // Of a slice of eight and by halves, as the compiler sees one load in that.
    let d = &data[at..at + 8];
    let low = d[0] as u32 | (d[1] as u32) << 8u32 | (d[2] as u32) << 16u32 | (d[3] as u32) << 24u32;
    let high = d[4] as u32 | (d[5] as u32) << 8u32 | (d[6] as u32) << 16u32 | (d[7] as u32) << 24u32;
    low as u64 | (high as u64) << 32u64
}

/// Samples packed whole into little-endian 128-bit words, low bits first: ten of 12 bits
/// or nine of 14 a word (the RAW files around 2007 and RawFormat 5). `split` swaps each
/// 16 KiB block's parts as [`Bits`] does (0 for none). Fills `out` with the samples from
/// number `from` of the stream on.
pub fn unpack_words(data: &[u8], from: usize, bits: u32, split: usize, out: &mut [u16])
    requires
        1 <= bits <= 16,
        from + old(out).len() <= usize::MAX / 32,
{
    // Compiled apart for each depth, whose samples then lie at known places in a word.
    match bits {
        12 => unpack_depth(data, from, 12, split, out),
        14 => unpack_depth(data, from, 14, split, out),
        _ => unpack_depth(data, from, bits, split, out),
    }
}

#[inline(always)]
fn unpack_depth(data: &[u8], from: usize, bits: u32, split: usize, out: &mut [u16])
    requires
        1 <= bits <= 16,
        from + old(out).len() <= usize::MAX / 32,
{
    let per_word = (128 / bits.max(1)) as usize;
    let split = if split < BLOCK { split } else { BLOCK };
    proof {
        let b = bits as int;
        lemma_fundamental_div_mod(128, b);
        lemma_mod_bound(128, b);
        lemma_div_is_ordered_by_denominator(128, b, 16);
        assert(per_word * bits <= 128) by (nonlinear_arith)
            requires 128int == b * (128int / b) + 128int % b, 0 <= 128int % b,
                per_word as int == 128int / b, b == bits as int;
        assert(8 <= per_word <= 128);
    }
    let wide = bits as u128;
    proof {
        assert(1 <= (1u128 << wide)) by (bit_vector) requires wide <= 16u128;
    }
    let mask = (1u128 << wide) - 1;
    let mut i: usize = 0;
    while i < out.len()
        invariant
            1 <= bits <= 16,
            8 <= per_word <= 128,
            per_word * bits <= 128,
            split <= BLOCK,
            out.len() == old(out).len(),
            from + out.len() <= usize::MAX / 32,
        decreases out.len() - i,
    {
        let mut at = (from + i) % per_word;
        let word = word(data, (from + i) / per_word, split);
        let ghost before = i;
        if at == 0 && out.len() - i >= per_word {
            let whole = &mut out[i..i + per_word];
            let mut k: usize = 0;
            while k < per_word
                invariant
                    1 <= bits <= 16,
                    per_word * bits <= 128,
                    whole.len() == per_word,
                decreases per_word - k,
            {
                assert(bits * k <= 128 - bits) by (nonlinear_arith)
                    requires k < per_word, per_word * bits <= 128;
                whole[k] = (word >> ((bits as usize * k) as u128) & mask) as u16;
                k += 1;
            }
            i += per_word;
            continue;
        }
        while at < per_word && i < out.len()
            invariant
                before <= i,
                before == i ==> at < per_word && i < out.len(),
                1 <= bits <= 16,
                per_word * bits <= 128,
                out.len() == old(out).len(),
                from + out.len() <= usize::MAX / 32,
                i <= out.len(),
            ensures
                before < i <= out.len(),
            decreases per_word - at,
        {
            proof {
                assert(bits * at <= 128 - bits) by (nonlinear_arith)
                    requires at < per_word, per_word * bits <= 128;
            }
            out[i] = (word >> ((bits as usize * at) as u128) & mask) as u16;
            at += 1;
            i += 1;
        }
    }
}

/// One field of `n` bits, read from `word` below bit `at`.
#[inline(always)]
fn take(word: u128, at: &mut u32, n: u32) -> (v: u32)
    requires
        n <= *old(at) <= 128,
        1 <= n <= 16,
    ensures
        *final(at) == *old(at) - n,
        n == 2 ==> v < 4,
        n == 4 ==> v < 16,
        n == 8 ==> v < 256,
        n == 10 ==> v < 1024,
        n <= 14 ==> v < 16384,
{
    *at -= n;
    let shifted = (word >> (*at as u128)) as u32;
    proof {
        let v = shifted & (((1u32 << n) - 1) as u32);
        assert(1 <= (1u32 << n) && (n == 2 ==> v < 4) && (n == 4 ==> v < 16) && (n == 8 ==> v < 256) && (n == 10 ==> v
            < 1024) && (n <= 14 ==> v < 16384)) by (bit_vector)
            requires v == shifted & (((1u32 << n) - 1) as u32), 1 <= n <= 16u32;
    }
    shifted & ((1u32 << n) - 1)
}

/// RawFormat 6: 16-byte blocks read from their top bit down, of 11 samples at 14 bits or
/// 14 at 12. Two whole samples open a block, one per filter colour of the row; then come
/// groups of a 2-bit scale and three values. Scale 3 marks values that are whole samples
/// over 16; otherwise a value is shifted up by the scale, and when the last sample of its
/// colour lies above the scale's midpoint, the value is a step from that sample. Samples
/// are stored 15 above zero. (Measured against LibRaw's output on the corpus.) Fills `out`,
/// zeros past the end of the data.
pub fn decode_v6(data: &[u8], bits: u32, out: &mut [u16])
    requires
        bits == 12 || bits == 14,
        old(out).len() <= usize::MAX / 2,
{
    // Compiled apart for each depth, whose fields then have known places.
    if bits == 12 {
        blocks_v6(data, 12, out);
    } else {
        blocks_v6(data, 14, out);
    }
}

/// `v`, stored 15 above zero, as sample `i` of `out`, when it has one.
#[inline(always)]
fn put_v6(out: &mut [u16], i: usize, v: u32)
    ensures
        final(out).len() == old(out).len(),
{
    if i < out.len() {
        let d = v.saturating_sub(15);
        out[i] = if d > 0xffff { 0xffffu16 } else { d as u16 };
    }
}

#[inline(always)]
fn blocks_v6(data: &[u8], bits: u32, out: &mut [u16])
    requires
        bits == 12 || bits == 14,
        old(out).len() <= usize::MAX / 2,
{
    let (value_bits, groups): (u32, usize) = if bits == 12 { (8, 4) } else { (10, 3) };
    let mut n: usize = 0;
    let mut b: usize = 0;
    while b < data.len() / 16 && n < out.len()
        invariant
            bits == 12 || bits == 14,
            value_bits == (if bits == 12 { 8u32 } else { 10u32 }),
            groups == (if bits == 12 { 4usize } else { 3usize }),
            out.len() == old(out).len(),
            out.len() <= usize::MAX / 2,
        decreases data.len() / 16 - b,
    {
        let word = whole_word(data, b * 16);
        let mut at: u32 = 128;
        let mut last = [take(word, &mut at, bits), take(word, &mut at, bits)];
        put_v6(out, n, last[0]);
        put_v6(out, n + 1, last[1]);
        n += 2;
        let ghost start = n;
        let mut g: usize = 0;
        while g < groups
            invariant
                bits == 12 || bits == 14,
                value_bits == (if bits == 12 { 8u32 } else { 10u32 }),
                groups == (if bits == 12 { 4usize } else { 3usize }),
                g <= groups,
                bits == 12 ==> at == 104 - 26 * g,
                bits == 14 ==> at == 100 - 32 * g,
                forall|c: int| 0 <= c < 2 ==> #[trigger] last[c] < 16384 * (1 + 3 * g),
                out.len() == old(out).len(),
                out.len() <= usize::MAX / 2,
                n == start + 3 * g,
                start <= usize::MAX / 2 + 2,
            decreases groups - g,
        {
            let code = take(word, &mut at, 2);
            let shift: u32 = if code == 3 { 4 } else { code };
            let mid = 1u32 << (value_bits - 1 + shift);
            let mut j: usize = 0;
            while j < 3
                invariant
                    bits == 12 || bits == 14,
                    value_bits == (if bits == 12 { 8u32 } else { 10u32 }),
                    groups == (if bits == 12 { 4usize } else { 3usize }),
                    g < groups,
                    j <= 3,
                    shift <= 4,
                    bits == 12 ==> at == 102 - 26 * g - 8 * j,
                    bits == 14 ==> at == 98 - 32 * g - 10 * j,
                    forall|c: int| 0 <= c < 2 ==> #[trigger] last[c] < 16384 * (1 + 3 * g + j),
                    out.len() == old(out).len(),
                    out.len() <= usize::MAX / 2,
                    n == start + 3 * g + j,
                    start <= usize::MAX / 2 + 2,
                decreases 3 - j,
            {
                let c = (g * 3 + j) % 2;
                let t = take(word, &mut at, value_bits);
                proof {
                    assert((t << shift) < 16384) by (bit_vector) requires t < 1024u32, shift <= 4u32;
                }
                let mut v = t << shift;
                if code != 3 && last[c] > mid {
                    v += last[c] - mid;
                }
                last[c] = v;
                put_v6(out, n, v);
                n += 1;
                j += 1;
            }
            g += 1;
        }
        b += 1;
    }
    while n < out.len()
        invariant
            out.len() == old(out).len(),
        decreases out.len() - n,
    {
        out[n] = 0;
        n += 1;
    }
}

} // verus!
