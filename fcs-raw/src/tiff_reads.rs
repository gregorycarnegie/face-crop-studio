//! Bounds-checked integer reads for the linear-DNG decoder's TIFF parser, checked by
//! tools/verus. The file is untrusted: every read is inside it or refused.

use vstd::prelude::*;

verus! {

/// The unsigned integer stored in the `width` bytes at `at`, little- or big-endian.
pub open spec fn word_value(bytes: Seq<u8>, at: int, width: int, little: bool) -> int
    decreases width,
{
    if width <= 0 {
        0
    } else if little {
        bytes[at] as int + 256 * word_value(bytes, at + 1, width - 1, little)
    } else {
        word_value(bytes, at, width - 1, little) * 256 + bytes[at + width - 1] as int
    }
}

/// 256 to the power `k`.
pub open spec fn pow256(k: int) -> int
    decreases k,
{
    if k <= 0 {
        1
    } else {
        256 * pow256(k - 1)
    }
}

/// Big-endian words grow by one byte at the end; little-endian ones by one byte at the
/// start, as `word` reads them from the most significant byte down.
proof fn lemma_little_step(bytes: Seq<u8>, at: int, k: int)
    requires
        0 <= k,
    ensures
        word_value(bytes, at, k + 1, true)
            == bytes[at] as int + 256 * word_value(bytes, at + 1, k, true),
{
}

/// The `width`-byte (1 to 4) word at `at`, or `None` if it does not lie inside `bytes`.
pub fn word(bytes: &[u8], at: usize, width: usize, little: bool) -> (w: Option<u32>)
    requires
        1 <= width <= 4,
    ensures
        w is Some <==> at + width <= bytes.len(),
        w matches Some(v) ==> v == word_value(bytes@, at as int, width as int, little),
{
    if at > bytes.len() || width > bytes.len() - at {
        return None;
    }
    let mut v: u32 = 0;
    let mut k: usize = 0;
    while k < width
        invariant
            1 <= width <= 4,
            at + width <= bytes.len(),
            k <= width,
            little ==> v == word_value(bytes@, (at + width - k) as int, k as int, true),
            !little ==> v == word_value(bytes@, at as int, k as int, false),
            v < pow256(k as int),
        decreases width - k,
    {
        // Most significant byte first: the last one for little-endian, the first for big.
        let b = if little { bytes[at + width - 1 - k] } else { bytes[at + k] };
        proof {
            assert(pow256(k + 1) == 256 * pow256(k as int));
            assert(pow256(4) == 0x1_0000_0000) by (compute);
            if k + 1 < 4 {
                assert(pow256(k + 1) <= pow256(4)) by {
                    assert(pow256(2) == 65536) by (compute);
                    assert(pow256(3) == 16777216) by (compute);
                }
            }
            if little {
                lemma_little_step(bytes@, (at + width - 1 - k) as int, k as int);
            }
        }
        v = v * 256 + b as u32;
        k += 1;
    }
    Some(v)
}

/// `count` words of `width` (1 to 4) bytes each, back to back from `start`, or `None`
/// unless all of them lie inside `bytes`.
pub fn words(bytes: &[u8], start: usize, width: usize, count: usize, little: bool) -> (ws: Option<Vec<u32>>)
    requires
        1 <= width <= 4,
    ensures
        ws is Some <==> start + width * count <= bytes.len(),
        ws matches Some(v) ==> v.len() == count && forall|i: int| 0 <= i < count ==>
            #[trigger] v[i] == word_value(bytes@, start + i * width, width as int, little),
{
    let Some(len) = width.checked_mul(count) else {
        proof {
            assert(width * count >= 0) by (nonlinear_arith)
                requires width >= 1;
        }
        return None;
    };
    if start > bytes.len() || len > bytes.len() - start {
        return None;
    }
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < count
        invariant
            1 <= width <= 4,
            len == width * count,
            start + len <= bytes.len(),
            i <= count,
            out.len() == i,
            forall|j: int| 0 <= j < i ==>
                #[trigger] out[j] == word_value(bytes@, start + j * width, width as int, little),
        decreases count - i,
    {
        proof {
            assert(i * width + width <= count * width) by (nonlinear_arith)
                requires i < count;
            assert(width * count == count * width) by (nonlinear_arith);
        }
        let at = start + i * width;
        let Some(w) = word(bytes, at, width, little) else {
            return None; // unreachable: the span was checked above
        };
        out.push(w);
        i += 1;
    }
    Some(out)
}

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_read_both_byte_orders_and_refuse_overruns() {
        let bytes = [0x12, 0x34, 0x56, 0x78, 0x9A];
        assert_eq!(word(&bytes, 0, 4, true), Some(0x7856_3412));
        assert_eq!(word(&bytes, 0, 4, false), Some(0x1234_5678));
        assert_eq!(word(&bytes, 3, 2, true), Some(0x9A78));
        assert_eq!(word(&bytes, 4, 1, false), Some(0x9A));
        assert_eq!(word(&bytes, 4, 2, true), None, "runs past the end");
        assert_eq!(
            word(&bytes, usize::MAX, 4, true),
            None,
            "overflowing offset"
        );

        assert_eq!(words(&bytes, 1, 2, 2, false), Some(vec![0x3456, 0x789A]));
        assert_eq!(words(&bytes, 1, 2, 0, false), Some(vec![]));
        assert_eq!(
            words(&bytes, 2, 2, 2, false),
            None,
            "last word past the end"
        );
        assert_eq!(
            words(&bytes, 0, 4, usize::MAX, false),
            None,
            "overflowing length"
        );
    }
}
