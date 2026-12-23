//! Uncompressed rows of bit-packed samples, checked by tools/verus. TIFF packs samples of 1 to
//! 16 bits most significant bit first whatever the file's byte order, and starts every row on
//! a byte. The file is untrusted: a sample past its row's bytes is refused, not read.

use vstd::prelude::*;

verus! {

/// Byte `j` of a row; zero past the row.
pub open spec fn byte_at(row: Seq<u8>, j: int) -> u32 {
    if 0 <= j < row.len() {
        row[j] as u32
    } else {
        0
    }
}

/// The 24 bits from byte `i`: enough to hold any sample of up to 16 bits starting in it.
pub open spec fn window(row: Seq<u8>, i: int) -> u32 {
    (byte_at(row, i) << 16u32) | (byte_at(row, i + 1) << 8u32) | byte_at(row, i + 2)
}

/// The low `bits` bits.
pub open spec fn low_bits(bits: u32) -> u32 {
    ((1u32 << bits) - 1u32) as u32
}

/// Sample `k` of a row of `bits`-bit samples.
pub open spec fn sample(row: Seq<u8>, k: int, bits: u32) -> u16 {
    let bit = k * bits;
    ((window(row, bit / 8) >> ((24 - bit % 8 - bits) as u32)) & low_bits(bits)) as u16
}

/// Unpack the first `out.len()` samples of `bits` bits of `row`. False when `bits` is not 1 to
/// 16 or the samples do not fit the row.
pub fn unpack_row(row: &[u8], bits: u32, out: &mut [u16]) -> (ok: bool)
    ensures
        final(out).len() == old(out).len(),
        ok ==> 1 <= bits <= 16 && old(out).len() * bits <= row.len() * 8,
        ok ==> forall|k: int| 0 <= k < old(out).len() ==> #[trigger] final(out)[k] == sample(row@, k, bits),
{
    // A TIFF can state any depth, 0 included.
    if bits == 0 || bits > 16 {
        return false;
    }
    let (Some(row_bits), Some(row_capacity)) = (
        out.len().checked_mul(bits as usize),
        row.len().checked_mul(8),
    ) else {
        return false;
    };
    if row_bits > row_capacity {
        return false;
    }
    let mut k = if bits == 10 || bits == 12 || bits == 14 { fours(row, bits, out) } else { 0 };
    proof {
        assert(1u32 << bits >= 1) by (bit_vector)
            requires 1 <= bits <= 16;
    }
    let mask: u32 = (1u32 << bits) - 1;
    while k < out.len()
        invariant
            1 <= bits <= 16,
            mask == low_bits(bits),
            out.len() == old(out).len(),
            out.len() * bits <= row.len() * 8,
            row.len() * 8 <= usize::MAX,
            k <= out.len(),
            forall|j: int| 0 <= j < k ==> #[trigger] out[j] == sample(row@, j, bits),
        decreases out.len() - k,
    {
        proof {
            assert(k * bits + bits <= out.len() * bits) by (nonlinear_arith)
                requires k < out.len(), bits >= 1;
        }
        let bit = k * (bits as usize);
        let i = bit / 8;
        // `i` is in the row always; the next two bytes may lie past it, where they read as 0.
        let b0: u32 = row[i] as u32;
        let b1: u32 = if row.len() - i > 1 { row[i + 1] as u32 } else { 0 };
        let b2: u32 = if row.len() - i > 2 { row[i + 2] as u32 } else { 0 };
        let shift: u32 = 24 - (bit % 8) as u32 - bits;
        let s = (((b0 << 16u32) | (b1 << 8u32) | b2) >> shift) & mask;
        proof {
            assert(s <= 0xFFFF) by (bit_vector)
                requires s == (((b0 << 16u32) | (b1 << 8u32) | b2) >> shift) & mask,
                    mask == ((1u32 << bits) - 1u32) as u32, 1 <= bits <= 16;
        }
        out[k] = s as u16;
        k += 1;
    }
    true
}

/// Unpack samples of 10, 12 or 14 bits four at a time while eight bytes are left to read them
/// from; how many were unpacked.
fn fours(row: &[u8], bits: u32, out: &mut [u16]) -> (k: usize)
    requires
        bits == 10 || bits == 12 || bits == 14,
    ensures
        final(out).len() == old(out).len(),
        k <= old(out).len(),
        forall|j: int| 0 <= j < k ==> #[trigger] final(out)[j] == sample(row@, j, bits),
{
    let step = (bits / 2) as usize;
    let mask: u64 = if bits == 10 { 0x3FF } else if bits == 12 { 0xFFF } else { 0x3FFF };
    let mut k: usize = 0;
    let mut i: usize = 0;
    while out.len() - k >= 4 && row.len() - i >= 8
        invariant
            bits == 10 || bits == 12 || bits == 14,
            step == bits / 2,
            mask == (if bits == 10 { 0x3FFu64 } else if bits == 12 { 0xFFFu64 } else { 0x3FFFu64 }),
            out.len() == old(out).len(),
            k <= out.len(),
            i <= row.len(),
            8 * i == k * bits,
            k % 4 == 0,
            forall|j: int| 0 <= j < k ==> #[trigger] out[j] == sample(row@, j, bits),
        decreases out.len() - k,
    {
        let (b0, b1, b2, b3) = (row[i] as u64, row[i + 1] as u64, row[i + 2] as u64, row[i + 3] as u64);
        let (b4, b5, b6, b7) = (row[i + 4] as u64, row[i + 5] as u64, row[i + 6] as u64, row[i + 7] as u64);
        let w: u64 = b0 << 56u64 | b1 << 48u64 | b2 << 40u64 | b3 << 32u64 | b4 << 24u64 | b5 << 16u64
            | b6 << 8u64 | b7;
        let n = bits as u64;
        let s0 = ((w >> (64 - n)) & mask) as u16;
        let s1 = ((w >> (64 - 2 * n)) & mask) as u16;
        let s2 = ((w >> (64 - 3 * n)) & mask) as u16;
        let s3 = ((w >> (64 - 4 * n)) & mask) as u16;
        proof {
            four_samples(row@, i as int, k as int, bits, w, mask);
        }
        out[k] = s0;
        out[k + 1] = s1;
        out[k + 2] = s2;
        out[k + 3] = s3;
        k += 4;
        i += step;
    }
    k
}

/// The four samples that start at bit 0 of byte `i` are the top four fields of the eight bytes
/// there, read as one big-endian word.
proof fn four_samples(row: Seq<u8>, i: int, k: int, bits: u32, w: u64, mask: u64)
    requires
        bits == 10 || bits == 12 || bits == 14,
        mask == (if bits == 10 { 0x3FFu64 } else if bits == 12 { 0xFFFu64 } else { 0x3FFFu64 }),
        0 <= k,
        0 <= i,
        i + 8 <= row.len(),
        8 * i == k * bits,
        w == (row[i] as u64) << 56u64 | (row[i + 1] as u64) << 48u64 | (row[i + 2] as u64) << 40u64
            | (row[i + 3] as u64) << 32u64 | (row[i + 4] as u64) << 24u64 | (row[i + 5] as u64)
            << 16u64 | (row[i + 6] as u64) << 8u64 | row[i + 7] as u64,
    ensures
        ((w >> ((64 - bits) as u64)) & mask) as u16 == sample(row, k, bits),
        ((w >> ((64 - 2 * bits) as u64)) & mask) as u16 == sample(row, k + 1, bits),
        ((w >> ((64 - 3 * bits) as u64)) & mask) as u16 == sample(row, k + 2, bits),
        ((w >> ((64 - 4 * bits) as u64)) & mask) as u16 == sample(row, k + 3, bits),
{
    let (b0, b1, b2, b3) = (row[i], row[i + 1], row[i + 2], row[i + 3]);
    let (b4, b5, b6, b7) = (row[i + 4], row[i + 5], row[i + 6], row[i + 7]);
    assert((k + 1) * bits == 8 * i + bits && (k + 2) * bits == 8 * i + 2 * bits && (k + 3) * bits
        == 8 * i + 3 * bits) by (nonlinear_arith)
        requires 8 * i == k * bits;
    if bits == 10 {
        assert(((w >> 54u64) & 0x3FF) as u16 == ((((b0 as u32) << 16u32 | (b1 as u32) << 8u32
            | b2 as u32) >> 14u32) & (((1u32 << 10u32) - 1u32) as u32)) as u16
            && ((w >> 44u64) & 0x3FF) as u16 == ((((b1 as u32) << 16u32 | (b2 as u32) << 8u32
            | b3 as u32) >> 12u32) & (((1u32 << 10u32) - 1u32) as u32)) as u16
            && ((w >> 34u64) & 0x3FF) as u16 == ((((b2 as u32) << 16u32 | (b3 as u32) << 8u32
            | b4 as u32) >> 10u32) & (((1u32 << 10u32) - 1u32) as u32)) as u16
            && ((w >> 24u64) & 0x3FF) as u16 == ((((b3 as u32) << 16u32 | (b4 as u32) << 8u32
            | b5 as u32) >> 8u32) & (((1u32 << 10u32) - 1u32) as u32)) as u16) by (bit_vector)
            requires w == (b0 as u64) << 56u64 | (b1 as u64) << 48u64 | (b2 as u64) << 40u64
                | (b3 as u64) << 32u64 | (b4 as u64) << 24u64 | (b5 as u64) << 16u64
                | (b6 as u64) << 8u64 | b7 as u64;
    } else if bits == 12 {
        assert(((w >> 52u64) & 0xFFF) as u16 == ((((b0 as u32) << 16u32 | (b1 as u32) << 8u32
            | b2 as u32) >> 12u32) & (((1u32 << 12u32) - 1u32) as u32)) as u16
            && ((w >> 40u64) & 0xFFF) as u16 == ((((b1 as u32) << 16u32 | (b2 as u32) << 8u32
            | b3 as u32) >> 8u32) & (((1u32 << 12u32) - 1u32) as u32)) as u16
            && ((w >> 28u64) & 0xFFF) as u16 == ((((b3 as u32) << 16u32 | (b4 as u32) << 8u32
            | b5 as u32) >> 12u32) & (((1u32 << 12u32) - 1u32) as u32)) as u16
            && ((w >> 16u64) & 0xFFF) as u16 == ((((b4 as u32) << 16u32 | (b5 as u32) << 8u32
            | b6 as u32) >> 8u32) & (((1u32 << 12u32) - 1u32) as u32)) as u16) by (bit_vector)
            requires w == (b0 as u64) << 56u64 | (b1 as u64) << 48u64 | (b2 as u64) << 40u64
                | (b3 as u64) << 32u64 | (b4 as u64) << 24u64 | (b5 as u64) << 16u64
                | (b6 as u64) << 8u64 | b7 as u64;
    } else {
        assert(((w >> 50u64) & 0x3FFF) as u16 == ((((b0 as u32) << 16u32 | (b1 as u32) << 8u32
            | b2 as u32) >> 10u32) & (((1u32 << 14u32) - 1u32) as u32)) as u16
            && ((w >> 36u64) & 0x3FFF) as u16 == ((((b1 as u32) << 16u32 | (b2 as u32) << 8u32
            | b3 as u32) >> 4u32) & (((1u32 << 14u32) - 1u32) as u32)) as u16
            && ((w >> 22u64) & 0x3FFF) as u16 == ((((b3 as u32) << 16u32 | (b4 as u32) << 8u32
            | b5 as u32) >> 6u32) & (((1u32 << 14u32) - 1u32) as u32)) as u16
            && ((w >> 8u64) & 0x3FFF) as u16 == ((((b5 as u32) << 16u32 | (b6 as u32) << 8u32
            | b7 as u32) >> 8u32) & (((1u32 << 14u32) - 1u32) as u32)) as u16) by (bit_vector)
            requires w == (b0 as u64) << 56u64 | (b1 as u64) << 48u64 | (b2 as u64) << 40u64
                | (b3 as u64) << 32u64 | (b4 as u64) << 24u64 | (b5 as u64) << 16u64
                | (b6 as u64) << 8u64 | b7 as u64;
    }
}

}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;

    /// A bit-packer written from the TIFF rule, independent of the unpacker.
    fn pack(samples: &[u16], cols: usize, bits: u32) -> (Vec<u8>, usize) {
        let row_bytes = (cols * bits as usize).div_ceil(8);
        let mut out = Vec::new();
        for row in samples.chunks(cols) {
            let mut bytes = vec![0u8; row_bytes];
            for (k, &s) in row.iter().enumerate() {
                for b in 0..bits as usize {
                    if s >> (bits as usize - 1 - b) & 1 == 1 {
                        let at = k * bits as usize + b;
                        bytes[at / 8] |= 0x80 >> (at % 8);
                    }
                }
            }
            out.extend(bytes);
        }
        (out, row_bytes)
    }

    fn unpack(row: &[u8], cols: usize, bits: u32) -> Option<Vec<u16>> {
        let mut out = vec![0; cols];
        unpack_row(row, bits, &mut out).then_some(out)
    }

    #[test]
    fn twelve_bit_pairs_unpack_from_three_bytes() {
        // 0xABC and 0xDEF pack to AB CD EF.
        let got = unpack(&[0xAB, 0xCD, 0xEF], 2, 12);
        assert_that!(got, some(elements_are![eq(&0xABC), eq(&0xDEF)]));
    }

    #[gtest]
    fn refuses_rows_that_do_not_fit() {
        expect_that!(unpack(&[0; 3], 3, 12), none()); // 36 bits in 24
        expect_that!(unpack(&[0; 2], 2, 12), none());
    }

    #[gtest]
    fn refuses_depths_outside_one_to_sixteen() {
        // A zero depth fits any row in no bytes, which used to index past them.
        expect_that!(unpack(&[], 4, 0), none());
        expect_that!(unpack(&[0xAB; 16], 4, 17), none());
    }

    proptest! {
        #[test]
        fn round_trips_any_width_and_depth(
            bits in 1u32..=16,
            cols in 1usize..40,
            rows in 1usize..5,
            seed in any::<u64>(),
        ) {
            let mut state = seed | 1;
            let samples: Vec<u16> = (0..rows * cols)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state % (1u64 << bits)) as u16
                })
                .collect();
            let (bytes, row_bytes) = pack(&samples, cols, bits);
            let got: Option<Vec<_>> = bytes.chunks(row_bytes).map(|r| unpack(r, cols, bits)).collect();
            prop_assert_eq!(got.map(|rows| rows.concat()), Some(samples));
        }
    }
}
