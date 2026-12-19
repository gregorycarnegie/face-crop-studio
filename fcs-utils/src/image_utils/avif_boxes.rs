//! AVIF container fix-ups for the `image` crate's decoder, checked by tools/verus. That decoder
//! ignores the primary image's rotation (`irot`) and mirror (`imir`) and, through mp4parse's
//! normal strictness, refuses a file that associates them before the image size (`ispe`), as
//! some encoders write. [`prepare`] reorders the associations in place and returns the
//! transforms for the loader to apply.
//!
//! The file is untrusted. Verus proves that for any bytes nothing is read out of bounds or
//! overflows, that only the body of the `ipma` box can change, and that each association list
//! in it becomes exactly its entries stably sorted by rank.

use vstd::prelude::*;

verus! {

/// One of the primary image's transforms, applied in the order the file lists them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transform {
    /// Quarter turns anticlockwise.
    Rotate(u8),
    /// 0 swaps top and bottom, 1 swaps left and right (ISO/IEC 23008-12:2022 6.5.12; Exif
    /// orientations 4 and 2).
    Mirror(u8),
}

// Box types, as their four ASCII bytes read big-endian.
const META: u32 = 0x6D65_7461;
const PITM: u32 = 0x7069_746D;
const IPRP: u32 = 0x6970_7270;
const IPCO: u32 = 0x6970_636F;
const IPMA: u32 = 0x6970_6D61;
const CLAP: u32 = 0x636C_6170;
const IROT: u32 = 0x6972_6F74;
const IMIR: u32 = 0x696D_6972;

/// A box's type and the bounds of its body.
struct Bx {
    kind: u32,
    start: usize,
    end: usize,
}

fn read_u16(b: &[u8], at: usize) -> u32
    requires
        at + 2 <= b.len(),
{
    b[at] as u32 * 256 + b[at + 1] as u32
}

fn read_u32(b: &[u8], at: usize) -> u32
    requires
        at + 4 <= b.len(),
{
    ((b[at] as u32 * 256 + b[at + 1] as u32) * 256 + b[at + 2] as u32) * 256 + b[at + 3] as u32
}

/// The boxes laid end to end in `b[from..to]`, up to the first malformed one.
#[verifier::loop_isolation(false)]
fn boxes(b: &[u8], from: usize, to: usize) -> (out: Vec<Bx>)
    requires
        from <= to <= b.len(),
    ensures
        forall|i: int| #![trigger out@[i]] 0 <= i < out.len()
            ==> from <= out@[i].start <= out@[i].end <= to,
{
    let mut out: Vec<Bx> = Vec::new();
    let mut at = from;
    while to - at >= 8
        invariant
            from <= at <= to,
            forall|i: int| #![trigger out@[i]] 0 <= i < out.len()
                ==> from <= out@[i].start <= out@[i].end <= to,
        decreases to - at,
    {
        let size32 = read_u32(b, at);
        let kind = read_u32(b, at + 4);
        let mut size = size32 as usize;
        let mut header: usize = 8;
        if size32 == 0 {
            size = to - at; // the box runs to the end
        } else if size32 == 1 {
            // A 64-bit size; past 4 GiB is no AVIF worth reading.
            if to - at < 16 || read_u32(b, at + 8) != 0 {
                return out;
            }
            size = read_u32(b, at + 12) as usize;
            header = 16;
        }
        if size < header || size > to - at {
            return out;
        }
        out.push(Bx { kind, start: at + header, end: at + size });
        at += size;
    }
    out
}

/// The body of the first box of `kind` in `list`.
#[verifier::loop_isolation(false)]
fn find(list: &[Bx], kind: u32, Ghost(lo): Ghost<int>, Ghost(hi): Ghost<int>) -> (r: Option<
    (usize, usize),
>)
    requires
        forall|i: int| #![trigger list@[i]] 0 <= i < list.len()
            ==> lo <= list@[i].start <= list@[i].end <= hi,
    ensures
        r matches Some((s, e)) ==> lo <= s <= e <= hi,
{
    let mut i: usize = 0;
    while i < list.len()
        invariant
            i <= list.len(),
        decreases list.len() - i,
    {
        if list[i].kind == kind {
            return Some((list[i].start, list[i].end));
        }
        i += 1;
    }
    None
}

/// Where mp4parse wants a property: `ispe` and everything else first, then `clap`, `irot` and
/// `imir`.
fn rank(kind: u32) -> (r: u8)
    ensures
        r < 4,
{
    if kind == CLAP {
        1
    } else if kind == IROT {
        2
    } else if kind == IMIR {
        3
    } else {
        0
    }
}

/// Entry `k` of the `w`-byte entries in `s`.
pub open spec fn entry(s: Seq<u8>, w: int, k: int) -> Seq<u8> {
    s.subrange(k * w, k * w + w)
}

/// The entries before `k` whose rank is `r`, in order.
pub open spec fn picked(s: Seq<u8>, w: int, ranks: Seq<u8>, r: int, k: int) -> Seq<u8>
    decreases k,
{
    if k <= 0 {
        Seq::empty()
    } else if ranks[k - 1] as int == r {
        picked(s, w, ranks, r, k - 1) + entry(s, w, k - 1)
    } else {
        picked(s, w, ranks, r, k - 1)
    }
}

/// Every entry ranked below `r`, rank by rank: with `r` 4, the entries stably sorted by rank.
pub open spec fn by_rank(s: Seq<u8>, w: int, ranks: Seq<u8>, r: int) -> Seq<u8>
    decreases r,
{
    if r <= 0 {
        Seq::empty()
    } else {
        by_rank(s, w, ranks, r - 1) + picked(s, w, ranks, r - 1, ranks.len() as int)
    }
}

/// Each entry has one of the four ranks, so the four picks hold `k` entries between them.
proof fn lemma_picked_len(s: Seq<u8>, w: int, ranks: Seq<u8>, k: int)
    requires
        1 <= w,
        0 <= k <= ranks.len(),
        s.len() == ranks.len() * w,
        forall|j: int| 0 <= j < ranks.len() ==> #[trigger] ranks[j] < 4,
    ensures
        picked(s, w, ranks, 0, k).len() + picked(s, w, ranks, 1, k).len() + picked(s, w, ranks, 2, k).len()
            + picked(s, w, ranks, 3, k).len() == k * w,
    decreases k,
{
    if k > 0 {
        lemma_picked_len(s, w, ranks, k - 1);
        assert((k - 1) * w + w == k * w) by (nonlinear_arith);
        assert(0 <= (k - 1) * w) by (nonlinear_arith)
            requires
                k >= 1,
                w >= 1,
        ;
        assert(k * w <= ranks.len() * w) by (nonlinear_arith)
            requires
                k <= ranks.len(),
                w >= 1,
        ;
        assert(entry(s, w, k - 1).len() == w);
        let x = ranks[k - 1] as int;
        assert(0 <= x < 4);
        assert forall|r: int| 0 <= r < 4 implies #[trigger] picked(s, w, ranks, r, k).len()
            == picked(s, w, ranks, r, k - 1).len() + if r == x {
            w
        } else {
            0
        } by {}
        let (p0, p1, p2, p3) = (
            picked(s, w, ranks, 0, k - 1).len(),
            picked(s, w, ranks, 1, k - 1).len(),
            picked(s, w, ranks, 2, k - 1).len(),
            picked(s, w, ranks, 3, k - 1).len(),
        );
        assert(p0 + p1 + p2 + p3 == (k - 1) * w);
        assert(picked(s, w, ranks, 0, k).len() + picked(s, w, ranks, 1, k).len() + picked(
            s,
            w,
            ranks,
            2,
            k,
        ).len() + picked(s, w, ranks, 3, k).len() == p0 + p1 + p2 + p3 + w);
    } else {
        assert(k * w == 0) by (nonlinear_arith)
            requires
                k == 0,
        ;
    }
}

/// Stably sort the `n` entries of `w` bytes at `start` by `ranks`, touching nothing else.
#[verifier::loop_isolation(false)]
fn sort_entries(b: &mut [u8], start: usize, n: usize, w: usize, ranks: &[u8])
    requires
        1 <= w <= 2,
        n <= 255,
        start + n * w <= old(b).len(),
        ranks.len() == n,
        forall|j: int| 0 <= j < n ==> #[trigger] ranks@[j] < 4,
    ensures
        final(b).len() == old(b).len(),
        forall|i: int| 0 <= i < old(b).len() && !(start <= i < start + n * w)
            ==> #[trigger] final(b)[i] == old(b)[i],
        final(b)@.subrange(start as int, start + n * w) == by_rank(
            old(b)@.subrange(start as int, start + n * w),
            w as int,
            ranks@,
            4,
        ),
{
    let len = n * w;
    let ghost s = b@.subrange(start as int, start + len);
    let mut out: Vec<u8> = Vec::new();
    let mut r: u8 = 0;
    while r < 4
        invariant
            r <= 4,
            b@ == old(b)@,
            out@ == by_rank(s, w as int, ranks@, r as int),
        decreases 4 - r,
    {
        let mut k: usize = 0;
        while k < n
            invariant
                k <= n,
                b@ == old(b)@,
                out@ == by_rank(s, w as int, ranks@, r as int) + picked(
                    s,
                    w as int,
                    ranks@,
                    r as int,
                    k as int,
                ),
            decreases n - k,
        {
            if ranks[k] == r {
                proof {
                    assert(k * w + w <= n * w) by (nonlinear_arith)
                        requires
                            k < n,
                            1 <= w,
                    ;
                    assert(0 <= k * w) by (nonlinear_arith)
                        requires
                            0 <= k,
                            1 <= w,
                    ;
                }
                let a = start + k * w;
                let ghost before = out@;
                out.push(b[a]);
                if w == 2 {
                    out.push(b[a + 1]);
                }
                assert(out@ =~= before + entry(s, w as int, k as int));
            }
            k += 1;
        }
        r += 1;
    }
    proof {
        reveal_with_fuel(by_rank, 5);
        lemma_picked_len(s, w as int, ranks@, n as int);
    }
    let mut i: usize = 0;
    while i < len
        invariant
            i <= len,
            out.len() == len,
            b.len() == old(b).len(),
            forall|j: int| 0 <= j < old(b).len() && !(start <= j < start + i)
                ==> #[trigger] b[j] == old(b)[j],
            forall|j: int| 0 <= j < i ==> #[trigger] b[start + j] == out@[j],
        decreases len - i,
    {
        b[start + i] = out[i];
        i += 1;
    }
    assert forall|j: int| 0 <= j < len implies #[trigger] b@.subrange(
        start as int,
        start + len,
    )[j] == out@[j] by {
        assert(b[start + j] == out@[j]);
    }
    assert(b@.subrange(start as int, start + len) =~= out@);
}

/// Moves each item's `ispe` association ahead of its transforms, in place (the bytes keep
/// their size, so no offset changes), and returns the primary image's transforms. The ghost
/// range is the `ipma` body: no byte outside it changes.
#[verifier::loop_isolation(false)]
pub fn prepare(b: &mut [u8]) -> (r: (Vec<Transform>, Ghost<(int, int)>))
    ensures
        final(b).len() == old(b).len(),
        0 <= r.1@.0 <= r.1@.1 <= old(b).len(),
        forall|i: int| 0 <= i < old(b).len() && !(r.1@.0 <= i < r.1@.1)
            ==> #[trigger] final(b)[i] == old(b)[i],
{
    let mut transforms: Vec<Transform> = Vec::new();
    let none = Ghost((0int, 0int));
    let len = b.len();
    let top = boxes(b, 0, len);
    let (ms, me) = match find(&top, META, Ghost(0), Ghost(len as int)) {
        Some(x) => x,
        None => return (transforms, none),
    };
    if me - ms < 4 {
        return (transforms, none);
    }
    let meta = boxes(b, ms + 4, me);  // a FullBox: version and flags first
    let mut primary: u32 = 0;
    let mut has_primary = false;
    if let Some((s, e)) = find(&meta, PITM, Ghost(ms + 4), Ghost(me as int)) {
        if e - s >= 6 && b[s] == 0 {
            primary = read_u16(b, s + 4);
            has_primary = true;
        } else if e - s >= 8 && b[s] != 0 {
            primary = read_u32(b, s + 4);
            has_primary = true;
        }
    }
    let (ps, pe) = match find(&meta, IPRP, Ghost(ms + 4), Ghost(me as int)) {
        Some(x) => x,
        None => return (transforms, none),
    };
    let iprp = boxes(b, ps, pe);
    let (cs, ce) = match find(&iprp, IPCO, Ghost(ps as int), Ghost(pe as int)) {
        Some(x) => x,
        None => return (transforms, none),
    };
    let (ts, te) = match find(&iprp, IPMA, Ghost(ps as int), Ghost(pe as int)) {
        Some(x) => x,
        None => return (transforms, none),
    };
    let props = boxes(b, cs, ce);
    if te - ts < 8 {
        return (transforms, none);
    }
    let id_len: usize = if b[ts] == 0 { 2 } else { 4 };
    let wide = b[ts + 3] & 1 != 0;
    let entry_len: usize = if wide { 2 } else { 1 };
    let count = read_u32(b, ts + 4);
    let mut at = ts + 8;
    let mut i: u32 = 0;
    while i < count
        invariant
            ts + 8 <= at <= te <= len,
            b.len() == len,
            len == old(b).len(),
            forall|j: int| 0 <= j < len && !(ts <= j < te) ==> #[trigger] b[j] == old(b)[j],
        decreases count - i,
    {
        if te - at < id_len + 1 {
            return (transforms, Ghost((ts as int, te as int)));
        }
        let id = if id_len == 2 { read_u16(b, at) } else { read_u32(b, at) };
        let n = b[at + id_len] as usize;
        let start = at + id_len + 1;
        assert(n * entry_len <= 510) by (nonlinear_arith)
            requires
                n <= 255,
                entry_len <= 2,
        ;
        if n * entry_len > te - start {
            return (transforms, Ghost((ts as int, te as int)));
        }
        let mut ranks: Vec<u8> = Vec::new();
        let mut k: usize = 0;
        while k < n
            invariant
                k <= n,
                ranks.len() == k,
                forall|j: int| 0 <= j < k ==> #[trigger] ranks@[j] < 4,
            decreases n - k,
        {
            proof {
                assert(k * entry_len + entry_len <= n * entry_len) by (nonlinear_arith)
                    requires
                        k < n,
                        1 <= entry_len,
                ;
                assert(0 <= k * entry_len) by (nonlinear_arith)
                    requires
                        0 <= k,
                        1 <= entry_len,
                ;
            }
            let e = start + k * entry_len;
            // The property this entry names: 1-based, after the essential bit.
            let index: usize = if wide {
                (b[e] & 0x7F) as usize * 256 + b[e + 1] as usize
            } else {
                (b[e] & 0x7F) as usize
            };
            let mut kind: u32 = 0;
            if 1 <= index && index <= props.len() {
                kind = props[index - 1].kind;
                let (bs, be) = (props[index - 1].start, props[index - 1].end);
                if has_primary && primary == id && bs < be {
                    if kind == IROT {
                        transforms.push(Transform::Rotate(b[bs] & 3));
                    } else if kind == IMIR {
                        transforms.push(Transform::Mirror(b[bs] & 1));
                    }
                }
            }
            ranks.push(rank(kind));
            k += 1;
        }
        sort_entries(b, start, n, entry_len, &ranks);
        at = start + n * entry_len;
        i += 1;
    }
    (transforms, Ghost((ts as int, te as int)))
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;

    fn bx(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = ((body.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        out
    }

    /// An AVIF `meta` with properties pasp, irot, imir, ispe and associations `order` for
    /// the primary item 1 (and the same for item 2).
    fn avif(irot: u8, imir: u8, order: &[u8]) -> Vec<u8> {
        let ipco = [
            bx(b"pasp", &[0; 8]),
            bx(b"irot", &[irot]),
            bx(b"imir", &[imir]),
            bx(b"ispe", &[0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 2, 0]),
        ]
        .concat();
        let mut ipma = vec![0, 0, 0, 0, 0, 0, 0, 2];
        for item in [1u8, 2] {
            ipma.extend_from_slice(&[0, item, order.len() as u8]);
            ipma.extend_from_slice(order);
        }
        let iprp = bx(b"iprp", &[bx(b"ipco", &ipco), bx(b"ipma", &ipma)].concat());
        let pitm = bx(b"pitm", &[0, 0, 0, 0, 0, 1]);
        let meta = bx(b"meta", &[&[0, 0, 0, 0][..], &pitm, &iprp].concat());
        [bx(b"ftyp", b"avifmif1"), meta, bx(b"mdat", &[1, 2, 3])].concat()
    }

    #[test]
    fn transforms_are_read_in_order_and_moved_after_the_size() {
        // Rotation (essential, index 2), mirror (essential, 3), then ispe (4), as the
        // encoder behind the failing file wrote them.
        let mut bytes = avif(1, 0, &[1, 0x82, 0x83, 4]);
        let (transforms, _) = prepare(&mut bytes);
        assert_eq!(transforms, [Transform::Rotate(1), Transform::Mirror(0)]);
        assert_eq!(
            bytes,
            avif(1, 0, &[1, 4, 0x82, 0x83]),
            "both items reordered"
        );

        // Mirror listed first is still applied first.
        let mut bytes = avif(3, 1, &[0x83, 0x82, 4]);
        assert_eq!(
            prepare(&mut bytes).0,
            [Transform::Mirror(1), Transform::Rotate(3)]
        );
        assert_eq!(bytes, avif(3, 1, &[4, 0x82, 0x83]));
    }

    #[test]
    fn conformant_and_malformed_files_are_left_alone() {
        let mut bytes = avif(1, 0, &[1, 4]);
        assert!(prepare(&mut bytes).0.is_empty());
        assert_eq!(bytes, avif(1, 0, &[1, 4]));

        // Truncated anywhere, nothing panics.
        let whole = avif(2, 1, &[0x82, 0x83, 4]);
        for len in 0..whole.len() {
            let mut cut = whole[..len].to_vec();
            prepare(&mut cut);
        }
        // An association naming a property that does not exist is kept and ignored.
        let mut bytes = avif(2, 1, &[9, 0x82, 4]);
        assert_eq!(prepare(&mut bytes).0, [Transform::Rotate(2)]);
        assert_eq!(bytes, avif(2, 1, &[9, 4, 0x82]));
    }
}
