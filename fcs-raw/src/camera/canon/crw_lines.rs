//! Canon CRW's 64-sample blocks of Huffman-coded differences, checked by tools/verus: every
//! lookup, difference and store lies in its slice and nothing overflows. The block carry
//! and the row bases wrap, as release builds always did: the carry is never reset across
//! the image, so a crafted file could overflow it in debug builds.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(clippy::manual_range_contains, clippy::question_mark)]

use crate::bits::huffman::Bits;
// Lemmas the proofs call; normal builds erase the proofs.
#[allow(unused_imports)]
use vstd::arithmetic::div_mod::*;
#[allow(unused_imports)]
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// A prefix no code begins.
#[derive(Debug, PartialEq, Eq)]
pub struct BadCode;

/// A lookup over the next 16 bits: no code is longer than 16 (a length of 0 marks no code).
pub open spec fn table(lut: &[(u8, u8)]) -> bool {
    &&& lut.len() == 65536
    &&& forall|i: int| 0 <= i < 65536 ==> (#[trigger] lut[i]).0 <= 16
}

proof fn lemma_bits_below(s: Seq<u8>, c: nat, n: nat)
    ensures
        crate::bits::huffman::bits_of(s, c, n) < pow2(n),
{
    lemma_pow2_pos(n);
    lemma_pow2_pos((8 * s.len() - c - n) as nat);
    lemma_mod_pos_bound(
        (crate::bits::huffman::be(s) / pow2((8 * s.len() - c - n) as nat)) as int,
        pow2(n) as int,
    );
}

/// The next symbol, by `lut`.
fn symbol(bits: &mut Bits, lut: &[(u8, u8)]) -> (r: Result<u8, BadCode>)
    requires
        old(bits).inv(),
        table(lut),
    ensures
        final(bits).inv(),
{
    let (len, sym) = lut[bits.peek16() as usize];
    if len == 0 {
        return Err(BadCode);
    }
    bits.consume(len as u32);
    Ok(sym)
}

/// The samples' top 10 bits: in 8-row strips, 64 samples a block. A block's first
/// difference comes from `first` and the rest from `rest`, as JPEG codes them (a run of
/// zeros and a length; 0 ends the block, 0xFF skips one); its first difference carries on
/// from the previous block's. Each adds to the last sample of its parity in the row, 512 at
/// a row's start. A strip's samples past its last whole block stay 0.
pub fn blocks(data: &[u8], w: usize, h: usize, first: &[(u8, u8)], rest: &[(u8, u8)]) -> (r:
    Result<Vec<u16>, BadCode>)
    requires
        w * h <= usize::MAX,
        table(first),
        table(rest),
    ensures
        r matches Ok(out) ==> out.len() == w * h,
{
    let mut bits = Bits::new(data);
    let total = w * h;
    let mut out: Vec<u16> = Vec::with_capacity(total);
    let (mut carry, mut base, mut count) = (0i32, [512i32; 2], 0usize);
    let mut row: usize = 0;
    while row < h
        invariant
            bits.inv(),
            total == w * h,
            row <= h,
            out.len() == row * w,
            count <= out.len(),
            table(first),
            table(rest),
        decreases h - row,
    {
        let m = if h - row < 8 {
            h - row
        } else {
            8
        };
        proof {
            assert((row + m) * w <= total) by (nonlinear_arith)
                requires
                    row + m <= h,
                    total == w * h,
            ;
            assert((row + m) * w == row * w + m * w) by (nonlinear_arith);
        }
        let end = (row + m) * w;
        proof {
            assert(row * w <= end) by (nonlinear_arith)
                requires
                    end == (row + m) * w,
            ;
        }
        let nb = m * w / 64;
        let mut block: usize = 0;
        while block < nb
            invariant
                bits.inv(),
                end <= total,
                end == row * w + m * w,
                nb == m * w / 64,
                block <= nb,
                out.len() == row * w + block * 64,
                out.len() <= end,
                count <= out.len(),
                table(first),
                table(rest),
            decreases nb - block,
        {
            proof {
                assert(block * 64 + 64 <= m * w) by (nonlinear_arith)
                    requires
                        block < nb,
                        nb == m * w / 64,
                ;
                assert(w > 0) by (nonlinear_arith)
                    requires
                        block < nb,
                        nb == m * w / 64,
                ;
            }
            let mut diff = [0i32; 64];
            let mut i: usize = 0;
            while i < 64
                invariant
                    bits.inv(),
                    i <= 79,
                    table(first),
                    table(rest),
                decreases 80 - i,
            {
                let leaf = match symbol(
                    &mut bits,
                    if i == 0 {
                        first
                    } else {
                        rest
                    },
                ) {
                    Ok(s) => s,
                    Err(e) => return Err(e),
                };
                if leaf == 0 && i > 0 {
                    break;
                }
                if leaf != 0xFF {
                    proof {
                        assert(leaf >> 4u8 <= 15 && leaf & 15 <= 15) by (bit_vector);
                    }
                    i += (leaf >> 4u8) as usize;
                    let len = (leaf & 15) as u32;
                    if len > 0 {
                        let raw = bits.take(len);
                        proof {
                            lemma_bits_below(
                                bits.stream(),
                                (bits.consumed() - len) as nat,
                                len as nat,
                            );
                            lemma2_to64();
                            if len < 15 {
                                lemma_pow2_strictly_increases(len as nat, 15);
                            }
                            assert(1 <= (1i32 << len) <= 32768) by (bit_vector)
                                requires
                                    1 <= len <= 15u32,
                            ;
                        }
                        let mut d = raw as i32;
                        if d >> (len - 1) == 0 {
                            d -= (1i32 << len) - 1;
                        }
                        if i < 64 {
                            diff[i] = d;
                        }
                    }
                }
                i += 1;
            }
            diff[0] = diff[0].wrapping_add(carry);
            carry = diff[0];
            let mut k: usize = 0;
            while k < 64
                invariant
                    w > 0,
                    block * 64 + 64 <= m * w,
                    end == row * w + m * w,
                    end <= total,
                    k <= 64,
                    out.len() == row * w + block * 64 + k,
                    count <= out.len(),
                decreases 64 - k,
            {
                if count % w == 0 {
                    base = [512; 2];
                }
                count += 1;
                let p = k % 2;
                base[p] = base[p].wrapping_add(diff[k]);
                out.push(base[p] as u16);
                k += 1;
            }
            block += 1;
        }
        while out.len() < end
            invariant
                bits.inv(),
                total == w * h,
                row + m <= h,
                end == (row + m) * w,
                out.len() <= end,
                count <= out.len(),
                table(first),
                table(rest),
            decreases end - out.len(),
        {
            out.push(0);
        }
        row += m;
    }
    proof {
        assert(row * w == w * h) by (nonlinear_arith)
            requires
                row == h,
        ;
    }
    Ok(out)
}

} // verus!
