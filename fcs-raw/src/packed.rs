//! Uncompressed DNG rows of bit-packed samples, checked by tools/verus. TIFF packs samples
//! of 1 to 16 bits most significant bit first whatever the file's byte order, and starts
//! every row on a byte. The file is untrusted: no read leaves the sample's own row.

use vstd::prelude::*;

verus! {

/// Byte `j` of a row that ends at `end`; zero past the row, so a sample never reads the next.
pub open spec fn byte_at(src: Seq<u8>, j: int, end: int) -> u32 {
    if 0 <= j < end && j < src.len() {
        src[j] as u32
    } else {
        0
    }
}

/// The 24 bits from byte `i`: enough to hold any sample of up to 16 bits starting in it.
pub open spec fn window(src: Seq<u8>, i: int, end: int) -> u32 {
    (byte_at(src, i, end) << 16u32) | (byte_at(src, i + 1, end) << 8u32) | byte_at(src, i + 2, end)
}

/// The low `bits` bits.
pub open spec fn low_bits(bits: u32) -> u32 {
    ((1u32 << bits) - 1u32) as u32
}

/// Sample `k` of a row of `bits`-bit samples that occupies bytes `start..end`.
pub open spec fn sample(src: Seq<u8>, start: int, end: int, k: int, bits: u32) -> u16 {
    let bit = k * bits;
    ((window(src, start + bit / 8, end) >> ((24 - bit % 8 - bits) as u32)) & low_bits(bits)) as u16
}

/// Unpack `rows` rows of `cols` samples of `bits` bits, each row `row_bytes` long, from the
/// start of `src`. `None` when `bits` is not 1 to 16, a row's samples do not fit its bytes or
/// `src` is too short.
pub fn unpack(src: &[u8], row_bytes: usize, rows: usize, cols: usize, bits: u32) -> (out: Option<Vec<u16>>)
    ensures
        out is Some ==> 1 <= bits <= 16,
        out is Some ==> cols * bits <= row_bytes * 8 && rows * row_bytes <= src.len(),
        out matches Some(v) ==> v.len() == rows * cols && forall|r: int, k: int|
            0 <= r < rows && 0 <= k < cols ==> #[trigger] v[r * cols + k]
                == sample(src@, r * row_bytes, (r + 1) * row_bytes, k, bits),
{
    // A TIFF can state any depth, 0 included.
    if bits == 0 || bits > 16 {
        return None;
    }
    let row_bits = cols.checked_mul(bits as usize)?;
    let row_capacity = row_bytes.checked_mul(8)?;
    if row_bits > row_capacity {
        return None;
    }
    let total = rows.checked_mul(row_bytes)?;
    if total > src.len() {
        return None;
    }
    let count = rows.checked_mul(cols)?;
    let mut v: Vec<u16> = Vec::with_capacity(count);
    proof {
        assert(1u32 << bits >= 1) by (bit_vector)
            requires 1 <= bits <= 16;
    }
    let mask: u32 = (1u32 << bits) - 1;
    let mut r: usize = 0;
    while r < rows
        invariant
            1 <= bits <= 16,
            mask == low_bits(bits),
            cols * bits <= row_bytes * 8,
            row_bytes * 8 <= usize::MAX,
            rows * row_bytes <= src.len(),
            count == rows * cols,
            r <= rows,
            v.len() == r * cols,
            forall|q: int, k: int| 0 <= q < r && 0 <= k < cols ==> #[trigger] v[q * cols + k]
                == sample(src@, q * row_bytes, (q + 1) * row_bytes, k, bits),
        decreases rows - r,
    {
        proof {
            assert((r + 1) * row_bytes <= rows * row_bytes) by (nonlinear_arith)
                requires r < rows;
            assert((r + 1) * row_bytes == r * row_bytes + row_bytes) by (nonlinear_arith);
            assert((r + 1) * cols == r * cols + cols) by (nonlinear_arith);
        }
        let start = r * row_bytes;
        let end = start + row_bytes;
        let mut k: usize = 0;
        while k < cols
            invariant
                1 <= bits <= 16,
                mask == low_bits(bits),
                cols * bits <= row_bytes * 8,
                row_bytes * 8 <= usize::MAX,
                start == r * row_bytes,
                end == start + row_bytes,
                end <= src.len(),
                r < rows,
                k <= cols,
                v.len() == r * cols + k,
                forall|q: int, j: int| 0 <= q < r && 0 <= j < cols ==> #[trigger] v[q * cols + j]
                    == sample(src@, q * row_bytes, (q + 1) * row_bytes, j, bits),
                forall|j: int| 0 <= j < k ==> #[trigger] v[r * cols + j]
                    == sample(src@, start as int, end as int, j, bits),
            decreases cols - k,
        {
            proof {
                assert(k * bits + bits <= cols * bits) by (nonlinear_arith)
                    requires k < cols, bits >= 1;
            }
            let bit = k * (bits as usize);
            proof {
                assert(bit / 8 < row_bytes as int) by (nonlinear_arith)
                    requires bit < row_bytes * 8;
            }
            let i = start + bit / 8;
            // `i < end` always; the next two bytes may lie past the row, where they read as 0.
            let b0: u32 = src[i] as u32;
            let b1: u32 = if end - i > 1 { src[i + 1] as u32 } else { 0 };
            let b2: u32 = if end - i > 2 { src[i + 2] as u32 } else { 0 };
            let shift: u32 = 24 - (bit % 8) as u32 - bits;
            let s = (((b0 << 16u32) | (b1 << 8u32) | b2) >> shift) & mask;
            proof {
                assert(s <= 0xFFFF) by (bit_vector)
                    requires s == (((b0 << 16u32) | (b1 << 8u32) | b2) >> shift) & mask,
                        mask == ((1u32 << bits) - 1u32) as u32, 1 <= bits <= 16;
            }
            let ghost before = v@;
            v.push(s as u16);
            proof {
                assert(s as u16 == sample(src@, start as int, end as int, k as int, bits));
                assert forall|q: int, j: int| 0 <= q < r && 0 <= j < cols implies #[trigger] v[q * cols + j]
                    == sample(src@, q * row_bytes, (q + 1) * row_bytes, j, bits) by {
                    assert(q * cols + j < r * cols) by (nonlinear_arith)
                        requires q < r, j < cols;
                    assert(v[q * cols + j] == before[q * cols + j]);
                }
                assert forall|j: int| 0 <= j < k + 1 implies #[trigger] v[r * cols + j]
                    == sample(src@, start as int, end as int, j, bits) by {
                    if j < k {
                        assert(v[r * cols + j] == before[r * cols + j]);
                    }
                }
            }
            k += 1;
        }
        proof {
            assert forall|q: int, j: int| 0 <= q < r + 1 && 0 <= j < cols implies #[trigger] v[q * cols + j]
                == sample(src@, q * row_bytes, (q + 1) * row_bytes, j, bits) by {
                if q == r {
                    assert(v[r * cols + j] == sample(src@, start as int, end as int, j, bits));
                }
            }
        }
        r += 1;
    }
    Some(v)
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

    #[test]
    fn twelve_bit_pairs_unpack_from_three_bytes() {
        // 0xABC and 0xDEF pack to AB CD EF.
        let got = unpack(&[0xAB, 0xCD, 0xEF], 3, 1, 2, 12);
        assert_that!(got, some(elements_are![eq(&0xABC), eq(&0xDEF)]));
    }

    #[gtest]
    fn refuses_rows_that_do_not_fit() {
        expect_that!(unpack(&[0; 3], 3, 1, 3, 12), none()); // 36 bits in 24
        expect_that!(unpack(&[0; 5], 3, 2, 2, 12), none()); // second row missing a byte
        expect_that!(unpack(&[0; 3], usize::MAX, 1, 1, 8), none());
    }

    #[gtest]
    fn refuses_depths_outside_one_to_sixteen() {
        // A zero depth fits any row in no bytes, which used to index past them.
        expect_that!(unpack(&[0xAB; 16], 0, 1, 4, 0), none());
        expect_that!(unpack(&[0xAB; 16], 16, 1, 4, 17), none());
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
            prop_assert_eq!(unpack(&bytes, row_bytes, rows, cols, bits), Some(samples));
        }
    }
}
