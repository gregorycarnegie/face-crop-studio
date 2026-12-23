//! Huffman decoding for the linear-DNG decoder's lossless JPEG, checked by tools/verus: a
//! bit reader that undoes JPEG byte stuffing, and canonical Huffman tables (T.81 Annex C)
//! that decode exactly the code the bits begin with.

// Lemmas the proofs call; normal builds erase the proofs.
#[allow(unused_imports)]
use vstd::arithmetic::div_mod::*;
#[allow(unused_imports)]
use vstd::arithmetic::power2::*;
#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

// ---- The bit stream -------------------------------------------------------------------

/// One de-stuffed byte of entropy-coded data at `pos`, and where the next one starts. An
/// 0xFF 0x00 pair is a literal 0xFF; a marker (0xFF then anything else) or the end of the
/// data stops the stream, which then reads as zeros without moving.
pub open spec fn step(data: Seq<u8>, pos: int) -> (u8, int) {
    if 0 <= pos < data.len() && data[pos] != 0xFF {
        (data[pos], pos + 1)
    } else if 0 <= pos && pos + 1 < data.len() && data[pos] == 0xFF && data[pos + 1] == 0 {
        (0xFF, pos + 2)
    } else {
        (0, pos)
    }
}

/// The first `k` de-stuffed bytes of `data`, and the position after them.
pub open spec fn prefix(data: Seq<u8>, k: nat) -> (Seq<u8>, int)
    decreases k,
{
    if k == 0 {
        (Seq::empty(), 0)
    } else {
        let (s, p) = prefix(data, (k - 1) as nat);
        let (b, q) = step(data, p);
        (s.push(b), q)
    }
}

/// `s` read as one big-endian number.
pub open spec fn be(s: Seq<u8>) -> nat
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        be(s.drop_last()) * 256 + s.last() as nat
    }
}

/// The `n` bits of `s` starting at bit `c`, most significant first, as a number.
pub open spec fn bits_of(s: Seq<u8>, c: nat, n: nat) -> nat {
    (be(s) / pow2((8 * s.len() - c - n) as nat)) % pow2(n)
}

proof fn lemma_prefix(data: Seq<u8>, k: nat)
    ensures
        prefix(data, k).0.len() == k,
        0 <= prefix(data, k).1 <= data.len(),
    decreases k,
{
    if k > 0 {
        lemma_prefix(data, (k - 1) as nat);
    }
}

/// Appending a byte: `(x * 256 + b) mod (p * 256) == (x mod p) * 256 + b`.
proof fn lemma_mod_append(x: nat, b: nat, p: nat)
    requires
        p > 0,
        b < 256,
    ensures
        (x * 256 + b) % (p * 256) == (x % p) * 256 + b,
{
    lemma_fundamental_div_mod(x as int, p as int);
    lemma_mod_pos_bound(x as int, p as int);
    let (q, r) = (x / p, x % p);
    assert(x * 256 + b == q * (p * 256) + (r * 256 + b)) by (nonlinear_arith)
        requires x == p * q + r;
    assert(r * 256 + b < p * 256) by (nonlinear_arith)
        requires r < p, b < 256;
    lemma_fundamental_div_mod_converse((x * 256 + b) as int, (p * 256) as int, q as int,
        (r * 256 + b) as int);
}

/// The top `n` of the low `a` bits: `(x mod 2^a) / 2^(a-n) == (x / 2^(a-n)) mod 2^n`.
proof fn lemma_top_bits(x: nat, a: nat, n: nat)
    requires
        n <= a,
    ensures
        (x % pow2(a)) / pow2((a - n) as nat) == (x / pow2((a - n) as nat)) % pow2(n),
{
    let m = (a - n) as nat;
    lemma_pow2_pos(m);
    lemma_pow2_pos(n);
    lemma_pow2_adds(m, n);
    lemma_mod_breakdown(x as int, pow2(m) as int, pow2(n) as int);
    lemma_mod_pos_bound(x as int, pow2(m) as int);
    lemma_mod_pos_bound((x / pow2(m)) as int, pow2(n) as int);
    lemma_fundamental_div_mod_converse((x % pow2(a)) as int, pow2(m) as int,
        ((x / pow2(m)) % pow2(n)) as int, (x % pow2(m)) as int);
}

/// Reads the entropy-coded bits of a lossless JPEG scan, most significant first, from the
/// de-stuffed stream that [`step`] defines.
pub struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    /// The next `count` bits of the stream, in the low bits.
    buffer: u64,
    count: u32,
    /// How many stream bytes have been read into `buffer`, and how many bits taken out.
    delivered: Ghost<nat>,
    consumed: Ghost<nat>,
}

impl<'a> Bits<'a> {
    /// The stream bytes read so far.
    pub closed spec fn stream(&self) -> Seq<u8> {
        prefix(self.data@, self.delivered@).0
    }

    /// How many bits have been taken.
    pub closed spec fn consumed(&self) -> nat {
        self.consumed@
    }

    pub closed spec fn data(&self) -> Seq<u8> {
        self.data@
    }

    /// How many bits are buffered.
    pub closed spec fn buffered(&self) -> nat {
        self.count as nat
    }

    pub closed spec fn inv(&self) -> bool {
        &&& self.count <= 64
        &&& self.consumed@ + self.count == 8 * self.delivered@
        &&& prefix(self.data@, self.delivered@).1 == self.pos
        &&& self.buffer == be(self.stream()) % pow2(self.count as nat)
    }

    pub fn new(data: &'a [u8]) -> (bits: Self)
        ensures
            bits.inv(),
            bits.consumed() == 0,
            bits.data() == data@,
    {
        let bits = Bits { data, pos: 0, buffer: 0, count: 0, delivered: Ghost(0), consumed: Ghost(0) };
        proof {
            lemma2_to64();
        }
        bits
    }

    /// Read stream bytes until at least 57 bits are buffered.
    fn refill(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).buffered() >= 57,
            final(self).consumed() == old(self).consumed(),
            final(self).data() == old(self).data(),
            old(self).stream().len() <= final(self).stream().len(),
            final(self).stream().subrange(0, old(self).stream().len() as int) == old(self).stream(),
    {
        let ghost start = self.delivered@;
        proof {
            lemma_prefix(self.data@, start);
            assert(prefix(self.data@, start).0.subrange(0, start as int) =~= prefix(self.data@, start).0);
        }
        while self.count <= 56
            invariant
                self.inv(),
                self.consumed() == old(self).consumed(),
                self.data() == old(self).data(),
                start == old(self).delivered@,
                start <= self.delivered@,
                prefix(self.data@, self.delivered@).0.subrange(0, start as int)
                    == prefix(self.data@, start).0,
            decreases 64 - self.count,
        {
            proof {
                lemma_prefix(self.data@, self.delivered@);
            }
            let mut byte: u8 = 0;
            if self.pos < self.data.len() {
                let b = self.data[self.pos];
                if b != 0xFF {
                    byte = b;
                    self.pos += 1;
                } else if self.pos + 1 < self.data.len() && self.data[self.pos + 1] == 0 {
                    byte = 0xFF;
                    self.pos += 2;
                }
            }
            let ghost s = self.stream();
            proof {
                lemma2_to64();
                lemma_pow2_pos(self.count as nat);
                lemma_pow2_adds(self.count as nat, 8);
                if self.count < 56 {
                    lemma_pow2_strictly_increases(self.count as nat, 56);
                }
                lemma_mod_pos_bound(be(s) as int, pow2(self.count as nat) as int);
                lemma_mod_append(be(s), byte as nat, pow2(self.count as nat));
                let t = prefix(self.data@, (self.delivered@ + 1) as nat).0;
                assert(t == s.push(byte));
                assert(t.drop_last() =~= s);
                assert(t.subrange(0, start as int) =~= s.subrange(0, start as int));
                assert(self.buffer < pow2(self.count as nat));
                assert(pow2(self.count as nat) <= pow2(56));
                assert(pow2(56) == 0x100_0000_0000_0000) by { lemma2_to64_rest(); }
                assert(self.buffer < 0x100_0000_0000_0000);
                assert(self.buffer * 256 + 255 < 0x1_0000_0000_0000_0000) by (nonlinear_arith)
                    requires self.buffer < 0x100_0000_0000_0000;
            }
            self.buffer = self.buffer * 256 + byte as u64;
            self.count += 8;
            self.delivered = Ghost((self.delivered@ + 1) as nat);
        }
        proof {
            lemma_prefix(self.data@, self.delivered@);
            lemma_prefix(self.data@, start);
        }
    }

    /// The next 16 bits, without taking them. The buffer is refilled only once it runs short,
    /// so a code and its extra bits usually come out of one refill.
    pub fn peek16(&mut self) -> (w: u16)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).buffered() >= 16,
            final(self).consumed() == old(self).consumed(),
            final(self).data() == old(self).data(),
            final(self).stream().subrange(0, old(self).stream().len() as int) == old(self).stream(),
            old(self).stream().len() <= final(self).stream().len(),
            w == bits_of(final(self).stream(), final(self).consumed(), 16),
    {
        if self.count < 16 {
            self.refill();
        }
        let shift = self.count - 16;
        proof {
            lemma_prefix(self.data@, self.delivered@);
            lemma_pow2_pos(16);
            lemma_pow2_pos(shift as nat);
            lemma2_to64();
            lemma_u64_shr_is_div(self.buffer, shift as u64);
            lemma_top_bits(be(self.stream()), self.count as nat, 16);
            lemma_mod_pos_bound((be(self.stream()) / pow2(shift as nat)) as int, pow2(16) as int);
        }
        (self.buffer >> (shift as u64)) as u16
    }

    /// Take `n` (1 to 64) bits that are already buffered.
    pub fn consume(&mut self, n: u32)
        requires
            old(self).inv(),
            1 <= n <= old(self).buffered(),
        ensures
            final(self).inv(),
            final(self).consumed() == old(self).consumed() + n,
            final(self).stream() == old(self).stream(),
            final(self).data() == old(self).data(),
            final(self).buffered() == old(self).buffered() - n,
    {
        let k = self.count - n;
        proof {
            lemma_u64_pow2_no_overflow(k as nat);
            lemma_u64_shl_is_mul(1, k as u64);
            lemma_u64_low_bits_mask_is_mod(self.buffer, k as nat);
            lemma_pow2_pos(k as nat);
            lemma_pow2_pos(n as nat);
            lemma_pow2_adds(k as nat, n as nat);
            lemma_mod_mod(be(self.stream()) as int, pow2(k as nat) as int, pow2(n as nat) as int);
        }
        self.buffer &= (1u64 << (k as u64)) - 1;
        self.count = k;
        self.consumed = Ghost((self.consumed@ + n) as nat);
    }

    /// Take the next `n` (1 to 16) bits.
    pub fn take(&mut self, n: u32) -> (v: u32)
        requires
            old(self).inv(),
            1 <= n <= 16,
        ensures
            final(self).inv(),
            final(self).consumed() == old(self).consumed() + n,
            final(self).data() == old(self).data(),
            final(self).stream().subrange(0, old(self).stream().len() as int) == old(self).stream(),
            old(self).stream().len() <= final(self).stream().len(),
            v == bits_of(final(self).stream(), old(self).consumed(), n as nat),
    {
        if self.count < n {
            self.refill();
        }
        let shift = self.count - n;
        proof {
            lemma_prefix(self.data@, self.delivered@);
            lemma_pow2_pos(n as nat);
            lemma_pow2_pos(shift as nat);
            lemma_u64_shr_is_div(self.buffer, shift as u64);
            lemma_top_bits(be(self.stream()), self.count as nat, n as nat);
            lemma_pow2_strictly_increases(n as nat, 32);
            lemma2_to64();
            lemma_mod_pos_bound((be(self.stream()) / pow2(shift as nat)) as int, pow2(n as nat) as int);
        }
        let v = (self.buffer >> (shift as u64)) as u32;
        self.consume(n);
        v
    }
}

// ---- Canonical Huffman tables ---------------------------------------------------------

/// T.81 Annex C: the first code of length `len`, given how many codes each length has.
/// Codes count up within a length and gain a zero bit at each longer one.
pub open spec fn first(counts: Seq<u8>, len: int) -> int
    decreases len,
{
    if len <= 1 {
        0
    } else {
        (first(counts, len - 1) + counts[len - 2] as int) * 2
    }
}

/// How many codes are shorter than `len`: the index of the first symbol of that length.
pub open spec fn before(counts: Seq<u8>, len: int) -> int
    decreases len,
{
    if len <= 1 {
        0
    } else {
        before(counts, len - 1) + counts[len - 2] as int
    }
}

/// `code` is one of the table's codes of length `len`.
pub open spec fn is_code(counts: Seq<u8>, len: int, code: int) -> bool {
    first(counts, len) <= code < first(counts, len) + counts[len - 1] as int
}

/// The `len`-bit code a 16-bit window begins with.
pub open spec fn code_at(window: int, len: int) -> int {
    window / pow2((16 - len) as nat) as int
}

/// A canonical Huffman table (T.81 Annex C), searched by code length as Annex F does.
pub struct Huffman {
    /// How many codes each length 1..=16 has; only the proofs read it.
    #[allow(dead_code)]
    counts: Ghost<Seq<u8>>,
    /// Per code length 1..=16: its largest code (or -1 when it has none), and the index
    /// into `symbols` minus its first code.
    max_code: [i32; 17],
    offset: [i32; 17],
    symbols: Vec<u8>,
    /// Per 11-bit prefix: `len * 256 + symbol` for the code of at most that many
    /// bits the prefix begins with, or 0 when its code is longer (or there is none).
    fast: Vec<u16>,
    /// Per 12-bit prefix: a lossless JPEG difference that the prefix holds whole, its code
    /// and extra bits together, as [`diff_ok`] packs it, or 0 when they run longer.
    diffs: Vec<u16>,
}

/// A packed difference `e`: 0, or `(d + 2048) * 16` plus how many bits (1 to 12) code
/// and extra bits take, for a difference `d` in (-2048, 2048).
pub open spec fn diff_ok(e: u16) -> bool {
    e != 0 ==> 1 <= e % 16 <= 12 && 1 <= e / 16 <= 4095
}

/// How many 11-bit prefixes [`Huffman::decode_window`] looks codes up by.
pub open spec fn fast_size() -> int {
    2048
}

/// The `len`-bit codes of two windows agree when the windows share their first
/// 11 bits and `len` is no longer than that.
proof fn lemma_same_prefix(w: int, v: int, len: int)
    requires
        0 <= w,
        0 <= v,
        1 <= len <= 11,
        w / 32 == v / 32,
    ensures
        code_at(w, len) == code_at(v, len),
{
    lemma_pow2_adds(5, (11 - len) as nat);
    lemma_pow2_pos(5);
    lemma_pow2_pos((11 - len) as nat);
    assert(pow2(5) == 32) by { lemma2_to64(); }
    lemma_div_denominator(w, 32, pow2((11 - len) as nat) as int);
    lemma_div_denominator(v, 32, pow2((11 - len) as nat) as int);
}

impl Huffman {
    pub closed spec fn counts(&self) -> Seq<u8> {
        self.counts@
    }

    pub closed spec fn symbols(&self) -> Seq<u8> {
        self.symbols@
    }

    pub closed spec fn wf(&self) -> bool {
        &&& self.core_wf()
        &&& self.fast@.len() == fast_size()
        &&& forall|i: int| 0 <= i < fast_size() ==> #[trigger] self.entry_ok(i, self.fast@[i])
        &&& self.diffs@.len() == 4096
        &&& forall|i: int| 0 <= i < 4096 ==> diff_ok(#[trigger] self.diffs@[i])
    }

    /// Entry `e` for prefix `i` is a miss, or the length (at most 11) and symbol
    /// of the code a window beginning with `i` decodes to.
    pub closed spec fn entry_ok(&self, i: int, e: u16) -> bool {
        e != 0 ==> 1 <= e / 256 <= 11 && self.decodes(i * 32, (e / 256) as int, (e % 256) as u8)
    }

    /// The table searched by code length, without its prefix lookup.
    pub closed spec fn core_wf(&self) -> bool {
        &&& forall|len: int| 1 <= len <= 16 ==> #[trigger] self.max_code[len] == if self.counts@[len - 1] == 0 {
            -1
        } else {
            first(self.counts@, len) + self.counts@[len - 1] - 1
        }
        &&& forall|len: int| 1 <= len <= 16 ==> #[trigger] self.offset[len]
            == before(self.counts@, len) - first(self.counts@, len)
        &&& forall|len: int| 1 <= len <= 16 ==> #[trigger] first(self.counts@, len)
            + self.counts@[len - 1] <= pow2(len as nat)
        &&& self.counts@.len() == 16
        &&& self.symbols@.len() == before(self.counts@, 17)
    }

    /// `window` begins with the code of length `len` for `symbol`, and with no shorter code.
    pub open spec fn decodes(&self, window: int, len: int, symbol: u8) -> bool {
        &&& 1 <= len <= 16
        &&& is_code(self.counts(), len, code_at(window, len))
        &&& forall|l: int| 1 <= l < len ==> !is_code(self.counts(), l, #[trigger] code_at(window, l))
        &&& symbol == self.symbols()[before(self.counts(), len) + code_at(window, len)
            - first(self.counts(), len)]
    }

    /// Build the table for `counts[l]` codes of length `l + 1` and their `symbols`, or
    /// `None` when the codes do not fit their lengths (as libjpeg also refuses) or there
    /// are fewer symbols than codes.
    pub fn new(counts: &[u8; 16], symbols: &[u8]) -> (table: Option<Self>)
        ensures
            table matches Some(t) ==> t.wf() && t.counts() == counts@
                && t.symbols() == symbols@.subrange(0, t.symbols().len() as int),
    {
        let mut max_code = [-1i32; 17];
        let mut offset = [0i32; 17];
        let mut code: u32 = 0;
        let mut index: u32 = 0;
        let mut limit: u32 = 2;
        let mut len: usize = 1;
        proof {
            lemma2_to64();
        }
        while len <= 16
            invariant
                1 <= len <= 17,
                code == first(counts@, len as int),
                index == before(counts@, len as int),
                limit == pow2(len as nat),
                code <= limit,
                index <= 255 * (len - 1),
                forall|l: int| 1 <= l < len ==> #[trigger] max_code[l] == if counts@[l - 1] == 0 {
                    -1
                } else {
                    first(counts@, l) + counts@[l - 1] - 1
                },
                forall|l: int| 1 <= l < len ==> #[trigger] offset[l]
                    == before(counts@, l) - first(counts@, l),
                forall|l: int| 1 <= l < len ==> #[trigger] first(counts@, l) + counts@[l - 1]
                    <= pow2(l as nat),
            decreases 17 - len,
        {
            proof {
                lemma_pow2_strictly_increases(len as nat, 17);
                lemma_pow2_unfold((len + 1) as nat);
                lemma2_to64();
            }
            let count = counts[len - 1] as u32;
            if code + count > limit {
                return None;
            }
            offset[len] = index as i32 - code as i32;
            max_code[len] = if count > 0 { (code + count - 1) as i32 } else { -1 };
            code = (code + count) * 2;
            index += count;
            limit *= 2;
            len += 1;
        }
        if symbols.len() < index as usize {
            return None;
        }
        let mut kept: Vec<u8> = Vec::new();
        let mut i: usize = 0;
        while i < index as usize
            invariant
                i <= index,
                index <= symbols.len(),
                kept@ == symbols@.subrange(0, i as int),
            decreases index - i,
        {
            kept.push(symbols[i]);
            i += 1;
        }
        let core = Huffman { counts: Ghost(counts@), max_code, offset, symbols: kept, fast: Vec::new(), diffs: Vec::new() };
        let mut fast: Vec<u16> = Vec::new();
        let mut i: usize = 0;
        while i < 2048
            invariant
                core.core_wf(),
                i <= 2048,
                fast@.len() == i,
                forall|j: int| 0 <= j < i ==> #[trigger] core.entry_ok(j, fast@[j]),
            decreases 2048 - i,
        {
            assert((i << 5usize) == i * 32 && i * 32 < 65536) by (bit_vector)
                requires i < 2048;
            let window = (i << 5usize) as u16;
            let e: u16 = match core.search(window) {
                Some((len, symbol)) if len <= 11 => {
                    let e = (len as u16) * 256 + symbol as u16;
                    assert(e / 256 == len && e % 256 == symbol) by (nonlinear_arith)
                        requires e == len * 256 + symbol, 1 <= len <= 11, symbol < 256;
                    e
                },
                _ => 0,
            };
            fast.push(e);
            i += 1;
        }
        // T.81's difference for a code and its extra bits within a 12-bit prefix: `s` bits
        // after a code for category `s`, the lower half of them negative. The code comes from
        // the prefix's first 11 bits, so 12-bit codes are left to the search.
        let mut diffs: Vec<u16> = Vec::new();
        let mut i: usize = 0;
        while i < 4096
            invariant
                fast@.len() == 2048,
                i <= 4096,
                diffs@.len() == i,
                forall|j: int| 0 <= j < i ==> diff_ok(#[trigger] diffs@[j]),
            decreases 4096 - i,
        {
            let f = fast[i / 2];
            let len = (f / 256) as u32;
            let s = (f % 256) as u32;
            let mut e: u16 = 0;
            if 1 <= len && s <= 15 && len + s <= 12 {
                assert((i << 4usize) == i * 16 && i * 16 < 65536) by (bit_vector)
                    requires i < 4096;
                let window = (i << 4usize) as u32;
                let d: i32 = if s == 0 {
                    0
                } else {
                    assert(1 <= (1u32 << s) <= 2048 && 1 <= (1u32 << ((s - 1) as u32))
                        && (1u32 << ((s - 1) as u32)) < (1u32 << s)) by (bit_vector)
                        requires 1 <= s <= 11;
                    let mask = (1u32 << s) - 1;
                    let shift = 16 - len - s;
                    let v = (window >> shift) & mask;
                    assert(v <= mask) by (bit_vector)
                        requires v == (window >> shift) & mask;
                    if v < (1u32 << (s - 1)) {
                        v as i32 - (1u32 << s) as i32 + 1
                    } else {
                        v as i32
                    }
                };
                let taken = len + s;
                proof {
                    assert((d + 2048) * 16 + taken < 65536) by (nonlinear_arith)
                        requires 1 <= taken <= 12, -2048 < d < 2048;
                }
                e = ((d + 2048) as u32 * 16 + taken) as u16;
                assert(e % 16 == taken && e / 16 == d + 2048) by (nonlinear_arith)
                    requires e == (d + 2048) * 16 + taken, 1 <= taken <= 12, -2048 < d < 2048;
            }
            diffs.push(e);
            i += 1;
        }
        let table = Huffman { fast, diffs, ..core };
        assert forall|j: int| 0 <= j < fast_size() implies #[trigger] table.entry_ok(j, table.fast@[j]) by {
            assert(core.entry_ok(j, table.fast@[j]));
        }
        Some(table)
    }

    /// The length and symbol of the code that `window` begins with, or `None` if it begins
    /// with none of the table's codes.
    pub fn decode_window(&self, window: u16) -> (r: Option<(u32, u8)>)
        requires
            self.wf(),
        ensures
            r matches Some((len, symbol)) ==> self.decodes(window as int, len as int, symbol),
            r is None ==> forall|l: int| 1 <= l <= 16 ==> !is_code(self.counts(), l,
                #[trigger] code_at(window as int, l)),
    {
        proof {
            lemma_u16_shr_is_div(window, 5u16);
            lemma2_to64();
        }
        let i = (window >> 5u16) as usize;
        let e = self.fast[i];
        if e != 0 {
            proof {
                assert(self.entry_ok(i as int, e));
                let (len, symbol) = ((e / 256) as int, (e % 256) as u8);
                let base = i as int * 32;
                assert(base / 32 == window as int / 32) by (nonlinear_arith)
                    requires base == i * 32, i == window as int / 32;
                lemma_same_prefix(window as int, base, len);
                assert forall|l: int| 1 <= l < len implies
                    !is_code(self.counts(), l, #[trigger] code_at(window as int, l)) by {
                    lemma_same_prefix(window as int, base, l);
                }
            }
            return Some(((e / 256) as u32, (e % 256) as u8));
        }
        self.search(window)
    }

    /// The difference packed for `window`'s first 12 bits, as [`diff_ok`] describes.
    pub fn diff_entry(&self, window: u16) -> (e: u16)
        requires
            self.wf(),
        ensures
            diff_ok(e),
    {
        proof {
            lemma_u16_shr_is_div(window, 4u16);
            lemma2_to64();
        }
        let prefix = (window >> 4u16) as usize;
        assert(prefix < 4096);
        let e = self.diffs[prefix];
        assert(diff_ok(self.diffs@[prefix as int]));
        e
    }

    /// [`Huffman::decode_window`] by searching code lengths in turn, as T.81 Annex F does.
    fn search(&self, window: u16) -> (r: Option<(u32, u8)>)
        requires
            self.core_wf(),
        ensures
            r matches Some((len, symbol)) ==> self.decodes(window as int, len as int, symbol),
            r is None ==> forall|l: int| 1 <= l <= 16 ==> !is_code(self.counts(), l,
                #[trigger] code_at(window as int, l)),
    {
        let mut len: u32 = 1;
        proof {
            lemma2_to64();
        }
        while len <= 16
            invariant
                self.core_wf(),
                1 <= len <= 17,
                forall|l: int| 1 <= l < len ==> !is_code(self.counts(), l,
                    #[trigger] code_at(window as int, l)),
                // Shorter lengths not matching keeps the window's code at or above the first
                // code of this length, so `code <= max_code` alone picks out a real code.
                len <= 16 ==> code_at(window as int, len as int) >= first(self.counts(), len as int),
            decreases 17 - len,
        {
            proof {
                lemma_u16_shr_is_div(window, (16 - len) as u16);
                lemma_pow2_pos((16 - len) as nat);
            }
            let code = (window >> ((16 - len) as u16)) as i32;
            if code <= self.max_code[len as usize] {
                proof {
                    lemma_table_bounds(self.counts(), len as int);
                    lemma_pow2_strictly_increases(len as nat, 17);
                    assert(pow2(17) == 0x20000) by { lemma2_to64(); }
                }
                let index = code + self.offset[len as usize];
                proof {
                    assert(before(self.counts(), len as int + 1) <= before(self.counts(), 17)) by {
                        lemma_before_grows(self.counts(), len as int + 1, 17);
                    }
                }
                return Some((len, self.symbols[index as usize]));
            }
            proof {
                if len < 16 {
                    let d = pow2((15 - len) as nat);
                    lemma_pow2_pos((15 - len) as nat);
                    lemma_pow2_unfold((16 - len) as nat);
                    lemma_div_denominator(window as int, d as int, 2);
                    lemma_fundamental_div_mod((window as int) / (d as int), 2);
                    lemma_mod_pos_bound((window as int) / (d as int), 2);
                    assert(code_at(window as int, len as int + 1)
                        >= 2 * code_at(window as int, len as int));
                }
            }
            len += 1;
        }
        None
    }

    /// Decode the next symbol from `bits`, taking exactly its code's bits; `None`, taking
    /// nothing, when the bits begin with none of the table's codes.
    pub fn decode_symbol(&self, bits: &mut Bits) -> (r: Option<u8>)
        requires
            self.wf(),
            old(bits).inv(),
        ensures
            final(bits).inv(),
            final(bits).data() == old(bits).data(),
            final(bits).stream().subrange(0, old(bits).stream().len() as int) == old(bits).stream(),
            old(bits).stream().len() <= final(bits).stream().len(),
            // The code's length is exactly how many bits were taken.
            r matches Some(symbol) ==> self.decodes(bits_of(final(bits).stream(),
                old(bits).consumed(), 16) as int, final(bits).consumed() - old(bits).consumed(), symbol),
            r is None ==> final(bits).consumed() == old(bits).consumed(),
    {
        let window = bits.peek16();
        match self.decode_window(window) {
            Some((len, symbol)) => {
                bits.consume(len);
                Some(symbol)
            },
            None => None,
        }
    }
}

/// Codes and symbol indexes are never negative, and there are at most 255 codes per length.
proof fn lemma_table_bounds(counts: Seq<u8>, len: int)
    requires
        1 <= len,
        counts.len() == 16,
    ensures
        first(counts, len) >= 0,
        0 <= before(counts, len) <= 255 * (len - 1),
    decreases len,
{
    if len > 1 {
        lemma_table_bounds(counts, len - 1);
    }
}

/// `before` only grows with the length.
proof fn lemma_before_grows(counts: Seq<u8>, a: int, b: int)
    requires
        1 <= a <= b,
    ensures
        before(counts, a) <= before(counts, b),
    decreases b - a,
{
    if a < b {
        lemma_before_grows(counts, a, b - 1);
    }
}

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_packed_difference_is_the_code_and_extra_bits_read_in_turn() {
        // T.81's luma DC table: codes of 2 to 9 bits for categories 0 to 11.
        let counts = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
        let table = Huffman::new(&counts, &(0..12).collect::<Vec<u8>>()).unwrap();
        for w in 0..=u16::MAX {
            let data = [(w >> 8) as u8, w as u8, 0x5A, 0xC3, 0x5A];
            if data.contains(&0xFF) {
                continue;
            }
            let mut got = Bits::new(&data);
            let d = crate::jpeg_lines::difference(&table, &mut got, false).ok();
            let mut want = Bits::new(&data);
            let expect = table.decode_symbol(&mut want).map(|s| match u32::from(s) {
                0 => 0,
                s => {
                    let v = want.take(s) as i32;
                    if v < 1 << (s - 1) {
                        v - (1 << s) + 1
                    } else {
                        v
                    }
                }
            });
            assert_eq!(d, expect, "window {w:#06x}");
            assert_eq!(
                got.take(16),
                want.take(16),
                "bits left after window {w:#06x}"
            );
        }
    }

    #[test]
    fn bits_undo_stuffing_and_read_zeros_past_a_marker() {
        // 0xFF 0x00 is a literal 0xFF; 0xFF 0xD9 is a marker, after which zeros follow.
        let data = [0b1010_0000, 0xFF, 0x00, 0x0F, 0xFF, 0xD9];
        let mut bits = Bits::new(&data);
        assert_eq!(bits.take(3), 0b101);
        assert_eq!(bits.peek16(), 0b0000_0111_1111_1000);
        assert_eq!(bits.take(5), 0);
        assert_eq!(bits.take(8), 0xFF);
        assert_eq!(bits.take(8), 0x0F);
        assert_eq!(bits.take(16), 0, "the marker is not read as data");
    }

    #[test]
    fn huffman_decodes_canonical_codes_and_refuses_oversubscribed_tables() {
        // Two codes of length 2 (00, 01), one of length 3 (100): symbols 7, 8, 9.
        let mut counts = [0u8; 16];
        counts[1] = 2;
        counts[2] = 1;
        let table = Huffman::new(&counts, &[7, 8, 9]).unwrap();
        assert_eq!(table.decode_window(0b00 << 14), Some((2, 7)));
        assert_eq!(table.decode_window(0b01 << 14), Some((2, 8)));
        assert_eq!(table.decode_window(0b100 << 13), Some((3, 9)));
        assert_eq!(table.decode_window(0b101 << 13), None, "not a code");

        let mut bits = Bits::new(&[0b0110_0000]);
        assert_eq!(table.decode_symbol(&mut bits), Some(8));
        assert_eq!(table.decode_symbol(&mut bits), Some(9));

        assert!(
            Huffman::new(&counts, &[7, 8]).is_none(),
            "fewer symbols than codes"
        );
        counts[0] = 3; // three 1-bit codes cannot exist
        assert!(Huffman::new(&counts, &[1, 2, 3, 7, 8, 9]).is_none());
    }
}
