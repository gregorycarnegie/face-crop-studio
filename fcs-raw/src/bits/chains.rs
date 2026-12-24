//! One Huffman-coded stream of differences decoded on every core. The stream is cut into
//! pieces, each read from its first byte as if a code began there. That guess is usually
//! wrong, but Huffman codes fall back into step within a few dozen, so the true chain, walked
//! on from the piece before, soon meets a code the piece also found, and what the piece read
//! from there on is right. Where it does not, the piece is read again. The differences are
//! exactly those one pass would read; anything else, damage included, is left to that pass.
//!
//! [`rows`] goes through the stream a window of pieces at a time, through the same few buffers:
//! fresh memory costs more than the reading, as every core waits for the system to hand it out.

use crate::bits::chain_runs::{Codes, Run, join, run};
use rayon::prelude::*;
use std::sync::Mutex;

/// Coded bytes to a piece: enough that joining costs little, few enough to share out evenly.
/// The fuzzer's inputs are small, and must fill several.
pub(crate) const PIECE: usize = if cfg!(fuzzing) { 1 << 8 } else { 1 << 16 };

/// Units a piece notes the start of. Real files join within a few hundred.
const MARKS: usize = 2048;

/// Pieces to a window of [`rows`]: a few for every core.
const WINDOW: usize = if cfg!(fuzzing) { 4 } else { 64 };

/// Bytes of the next piece that one also has, for its last unit to end in.
const AHEAD: usize = 64;

/// Set by the fuzzer to have every stream decoded in one pass, whose image must be that of
/// decoding it on every core.
#[cfg(fuzzing)]
pub static ONE_PASS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether streams are to be decoded in one pass: never, but in a fuzzer that asks.
pub(crate) fn one_pass() -> bool {
    #[cfg(fuzzing)]
    return ONE_PASS.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(fuzzing))]
    false
}

/// How a stream's bytes are stored.
#[derive(Clone, Copy)]
pub(crate) enum Stored<'a> {
    Plain(&'a [u8]),
    /// With JPEG's byte stuffing, up to the first marker.
    Stuffed(&'a [u8]),
    /// In little-endian words of four bytes, whole ones.
    Words(&'a [u8]),
    /// With each byte's bits the other way round.
    Reversed(&'a [u8]),
}

impl<'a> Stored<'a> {
    /// How many pieces there are, at least one.
    fn pieces(self) -> usize {
        let (Self::Plain(d) | Self::Stuffed(d) | Self::Words(d) | Self::Reversed(d)) = self;
        d.len().div_ceil(PIECE).max(1)
    }

    /// Put piece `k` in `buffer` if it is not stored plainly: how many bytes are the piece's own,
    /// and whether they are the stream's last.
    fn read(self, k: usize, buffer: &mut Vec<u8>) -> (usize, bool) {
        let from = k * PIECE;
        match self {
            Self::Plain(d) => (PIECE.min(d.len() - from), d.len() - from <= PIECE),
            Self::Stuffed(d) => unstuff(d, from, d.len().min(from + PIECE), buffer),
            Self::Words(d) => {
                let words = &d.as_chunks::<4>().0[from / 4..];
                buffer.clear();
                let near = &words[..words.len().min((PIECE + AHEAD) / 4)];
                buffer.extend(near.iter().flat_map(|&[a, b, c, d]| [d, c, b, a]));
                (PIECE.min(words.len() * 4), words.len() * 4 <= PIECE)
            }
            Self::Reversed(d) => {
                let d = &d[from..];
                buffer.clear();
                let near = &d[..d.len().min(PIECE + AHEAD)];
                buffer.extend(near.iter().map(|b| b.reverse_bits()));
                (PIECE.min(d.len()), d.len() <= PIECE)
            }
        }
    }

    /// The bytes of piece `k` and those after it, which [`Stored::read`] put in `buffer`.
    fn bytes<'b>(self, k: usize, buffer: &'b [u8]) -> &'b [u8]
    where
        'a: 'b,
    {
        match self {
            Self::Plain(d) => &d[k * PIECE..],
            _ => buffer,
        }
    }
}

/// `coded` without JPEG's byte stuffing, up to its first marker: the bytes
/// [`crate::bits::huffman::Bits`] reads, which gives zeros from the marker on.
pub(crate) fn unstuffed(coded: &[u8]) -> Vec<u8> {
    let pieces = |len: usize| (0..len.div_ceil(PIECE)).into_par_iter();
    // A marker is an 0xFF not followed by a zero; at the very end nothing follows it.
    let marks = |from: usize| {
        let here = &coded[from..coded.len().min(from + PIECE + 1)];
        let found = here
            .windows(2)
            .map(|w| u32::from(w[0] == 0xFF && w[1] != 0));
        (found.sum::<u32>() > 0)
            .then(|| here.windows(2).position(|w| w[0] == 0xFF && w[1] != 0))
            .flatten()
            .map(|at| from + at)
    };
    let end = pieces(coded.len())
        .find_map_first(|k| marks(k * PIECE))
        .unwrap_or(coded.len() - usize::from(coded.last() == Some(&0xFF)));
    let coded = &coded[..end];
    // Up to there every byte after an 0xFF is a stuffed zero, dropped by the piece it lies in.
    let after = |from: usize| from > 0 && coded[from - 1] == 0xFF;
    let kept: Vec<usize> = pieces(end)
        .map(|k| {
            let here = &coded[k * PIECE..end.min((k + 1) * PIECE)];
            let inside: u32 = here[..here.len() - 1]
                .iter()
                .map(|&b| u32::from(b == 0xFF))
                .sum();
            here.len() - inside as usize - usize::from(after(k * PIECE))
        })
        .collect();
    let mut out = vec![0u8; kept.iter().sum()];
    let mut rest = &mut out[..];
    let mut jobs = Vec::with_capacity(kept.len());
    for (k, &n) in kept.iter().enumerate() {
        let (piece, later) = rest.split_at_mut(n);
        rest = later;
        jobs.push((k * PIECE, piece));
    }
    jobs.into_par_iter().for_each(|(from, piece)| {
        let mut stuffed = after(from);
        let mut at = 0;
        for &b in &coded[from..end.min(from + PIECE)] {
            if let Some(o) = piece.get_mut(at) {
                *o = b;
            }
            at += usize::from(!stuffed);
            stuffed = b == 0xFF;
        }
    });
    out
}

/// The bytes `from..to` of `coded` without JPEG's byte stuffing, up to its first marker, into
/// `out`, and [`AHEAD`] more after them: how many are from the range, and whether they are the
/// last there are.
pub(crate) fn unstuff(coded: &[u8], from: usize, to: usize, out: &mut Vec<u8>) -> (usize, bool) {
    out.clear();
    out.reserve(to - from + AHEAD);
    // The zero stuffed after an 0xFF in the range before is that range's.
    let mut at = from + usize::from(from > 0 && coded[from - 1] == 0xFF);
    let mut own = None;
    while at < coded.len() {
        if at >= to {
            let own = *own.get_or_insert(out.len());
            if out.len() >= own + AHEAD {
                break;
            }
        }
        // Most runs hold no 0xFF, and that test is a vector one.
        let run = &coded[at..];
        if at + 32 <= to
            && let Some(run) = run.first_chunk::<32>()
            && run.iter().fold(true, |plain, &b| plain & (b != 0xFF))
        {
            out.extend_from_slice(run);
            at += 32;
            continue;
        }
        let end = coded.len().min(at + 32);
        while at < end {
            if at >= to {
                own.get_or_insert(out.len());
            }
            let byte = coded[at];
            if byte == 0xFF && coded.get(at + 1) != Some(&0) {
                // The end of the range's own bytes, unless it lies beyond them.
                return own.map_or((out.len(), true), |own| (own, false));
            }
            out.push(byte);
            at += 1 + usize::from(byte == 0xFF);
        }
    }
    let all = to == coded.len();
    (own.unwrap_or(out.len()), all)
}

/// A scan's restart intervals: the parts of `entropy` between its RSTn markers.
pub(crate) fn intervals(entropy: &[u8]) -> Vec<&[u8]> {
    let marks: Vec<usize> = (0..entropy.len().div_ceil(PIECE))
        .into_par_iter()
        .flat_map_iter(|k| {
            let from = k * PIECE;
            entropy[from..entropy.len().min(from + PIECE + 1)]
                .windows(2)
                .enumerate()
                .filter(|(_, w)| w[0] == 0xFF && (0xD0..=0xD7).contains(&w[1]))
                .map(move |(at, _)| from + at)
        })
        .collect();
    let mut from = 0;
    let mut out = Vec::with_capacity(marks.len() + 1);
    for at in marks {
        out.push(&entropy[from..at]);
        from = at + 2;
    }
    out.push(&entropy[from..]);
    out
}

/// A stream's differences, in the parts they were read in, or those of a window of it.
#[derive(Default)]
pub(crate) struct Chain {
    /// Each part's differences, and how many of them come before the true chain joins it.
    parts: Vec<(Vec<u16>, usize)>,
    /// The numbers and values of the differences that 16 bits do not hold, in order.
    wide: Vec<(usize, i32)>,
    /// The bits the units began at, when asked for.
    units: Vec<usize>,
    /// How many differences come before each part.
    starts: Vec<usize>,
    /// How many differences there are.
    len: usize,
}

/// The first `total` differences of `data` under `codes`, zeros following its last byte as in
/// every serial reader, and the bit each unit begins at; `None` when the data runs out or a bad
/// code comes before them.
pub(crate) fn units<C: Codes + Sync>(
    codes: &C,
    data: &[u8],
    total: usize,
) -> Option<(Chain, Vec<usize>)> {
    let mut stream = Stream::new(codes, Stored::Plain(data), total)?;
    stream.marks = usize::MAX;
    let mut chain = stream.window(Chain::default(), usize::MAX)?;
    let units = std::mem::take(&mut chain.units);
    (stream.whole == total).then_some((chain, units))
}

/// The first `total` differences of a stream, a few rows of `stride` at a time: `each` is given
/// how many and a chain that starts with the first of them, and says whether to go on. Returns
/// how many differences were read before the data ran out, zeros following it as in every serial
/// reader; `None` when a bad code comes before the total, though `each` may have been given rows.
pub(crate) fn rows<C: Codes + Sync>(
    codes: &C,
    stored: Stored<'_>,
    total: usize,
    stride: usize,
    each: impl FnMut(usize, &Chain) -> Option<()> + Send,
) -> Option<usize> {
    rows_by(WINDOW, codes, stored, total, stride, each)
}

/// [`rows`] by windows of so many pieces.
fn rows_by<C: Codes + Sync>(
    window: usize,
    codes: &C,
    stored: Stored<'_>,
    total: usize,
    stride: usize,
    mut each: impl FnMut(usize, &Chain) -> Option<()> + Send,
) -> Option<usize> {
    let mut stream = Stream::new(codes, stored, total)?;
    let mut now = stream.window(Chain::default(), window)?;
    loop {
        let count = now.len / stride;
        if stream.count >= total {
            each(count, &now)?;
            return Some(stream.whole);
        }
        // The next window is read while this one's rows are made.
        let rest = now.after(count * stride);
        let (next, made) = rayon::join(|| stream.window(rest, window), || each(count, &now));
        made?;
        let used = std::mem::replace(&mut now, next?);
        let used = used.parts.into_iter().map(|(diffs, _)| diffs);
        stream.diffs.lock().ok()?.extend(used);
    }
}

/// A stream on its way through [`Stream::window`].
struct Stream<'a, C> {
    codes: &'a C,
    stored: Stored<'a>,
    pieces: usize,
    /// The next piece, and the bit of it the true chain comes to it at.
    next: usize,
    start: usize,
    /// The differences read so far, of how many.
    count: usize,
    total: usize,
    /// How many were read before the data ran out.
    whole: usize,
    /// Units a piece notes the start of; every one, when they are asked for.
    marks: usize,
    /// Buffers not in use.
    diffs: Mutex<Vec<Vec<u16>>>,
    bytes: Mutex<Vec<Vec<u8>>>,
}

/// A piece as read from a guess.
struct Piece {
    buffer: Vec<u8>,
    /// Its bits, not those of the next piece it also has.
    bits: usize,
    last: bool,
    run: Run,
}

impl<'a, C: Codes + Sync> Stream<'a, C> {
    fn new(codes: &'a C, stored: Stored<'a>, total: usize) -> Option<Self> {
        let pieces = stored.pieces();
        (!one_pass() && pieces <= usize::MAX / 16 / PIECE).then(|| Self {
            codes,
            stored,
            pieces,
            next: 0,
            start: 0,
            count: 0,
            total,
            whole: total,
            marks: MARKS,
            diffs: Mutex::default(),
            bytes: Mutex::default(),
        })
    }

    /// Room for a piece's differences.
    fn room(&self) -> Vec<u16> {
        let spare = self.diffs.lock().ok().and_then(|mut spare| spare.pop());
        let mut room = spare.unwrap_or_default();
        room.clear();
        // A piece's share and an eighth over.
        let share = self.total / self.pieces;
        room.reserve((share + share / 8 + 64).min(self.total));
        room
    }

    /// Read piece `k`, from where the true chain comes to it if that is known.
    fn piece(&self, k: usize) -> Piece {
        let spare = self.bytes.lock().ok().and_then(|mut spare| spare.pop());
        let mut buffer = spare.unwrap_or_default();
        let (own, last) = self.stored.read(k, &mut buffer);
        let data = self.stored.bytes(k, &buffer);
        let (bits, wanted) = (own * 8, self.total - self.count);
        let from =
            |at: usize, room: Vec<u16>| run(self.codes, data, at, bits, wanted, self.marks, room);
        let found = |run: &Run| run.sound || run.marks.len() >= MARKS;
        let run = if k == self.next {
            from(self.start, self.room())
        } else {
            // A guess that comes to a bad code before it can have fallen into step tries again
            // from the next byte.
            let first = from(0, self.room());
            if found(&first) {
                first
            } else {
                let mut tries = (1..16).map(|t| from(8 * t, Vec::new()));
                tries.find(found).unwrap_or(first)
            }
        };
        Piece {
            buffer,
            bits,
            last,
            run,
        }
    }

    /// Add what the next `pieces` hold to `chain`; `None` when a bad code comes before the total.
    fn window(&mut self, mut chain: Chain, pieces: usize) -> Option<Chain> {
        let (first, wanted) = (self.next, self.total - self.count);
        let past = self.pieces.min(first.saturating_add(pieces));
        let found: Vec<Piece> = (first..past)
            .into_par_iter()
            .map(|k| self.piece(k))
            .collect();
        let (codes, stored) = (self.codes, self.stored);
        for (k, piece) in (first..).zip(found) {
            if self.count >= self.total {
                break;
            }
            let (mut read, mut mark) = (piece.run, 0);
            let data = stored.bytes(k, &piece.buffer);
            if k > first {
                if let Some((lead, m)) = join(codes, data, self.start, &read.marks, wanted) {
                    self.add(&mut chain, k, lead, 0);
                    mark = m;
                } else {
                    let mut room = read.diffs;
                    room.clear();
                    read = run(
                        codes, data, self.start, piece.bits, wanted, self.marks, room,
                    );
                }
            }
            let (end, sound) = (read.end, read.sound);
            let read = self.count + self.add(&mut chain, k, read, mark);
            if !sound && self.count < self.total {
                return None;
            }
            if piece.last {
                // The last unit may have needed bits the data does not have.
                let beyond = if end > piece.bits { codes.size() } else { 0 };
                self.whole = (read - beyond).min(self.total);
                if self.count < self.total {
                    let more = self.total - self.count;
                    let rest = run(codes, data, end, usize::MAX, more, 0, self.room());
                    if !rest.sound {
                        return None;
                    }
                    self.add(&mut chain, k, rest, 0);
                }
            }
            self.start = end.saturating_sub(piece.bits);
            self.bytes.lock().ok()?.push(piece.buffer);
        }
        self.next = past;
        Some(chain)
    }

    /// Add what `run` read of piece `k` from its mark number `mark` on to `chain`: how many
    /// differences, those past the total too.
    fn add(&mut self, chain: &mut Chain, k: usize, run: Run, mark: usize) -> usize {
        if self.marks == usize::MAX {
            let units = run.marks[mark..].iter();
            chain.units.extend(units.map(|at| k * PIECE * 8 + at));
        }
        let skip = mark * self.codes.size();
        let more = run.diffs.len() - skip;
        // Past the total there may be the rest of a unit.
        let kept = more.min(self.total - self.count);
        let wide = run.wide.iter().filter(|(at, _)| *at >= skip);
        let first = chain.len;
        chain
            .wide
            .extend(wide.map(|&(at, v)| (first + at - skip, v)));
        chain.starts.push(first);
        chain.parts.push((run.diffs, skip));
        chain.len += kept;
        self.count += kept;
        more
    }
}

impl Chain {
    /// The differences from number `at` on, on their own.
    fn after(&self, at: usize) -> Self {
        let mut diffs = vec![0; self.len - at];
        self.copy(at, &mut diffs);
        let wide = self.wide.iter().filter(|(i, _)| *i >= at);
        Self {
            wide: wide.map(|&(i, v)| (i - at, v)).collect(),
            len: diffs.len(),
            parts: vec![(diffs, 0)],
            starts: vec![0],
            units: Vec::new(),
        }
    }

    /// Of the `n` differences from number `at` on, those that 16 bits do not hold (-32768 in
    /// [`Chain::copy`]).
    pub(crate) fn wide(&self, at: usize, n: usize) -> impl Iterator<Item = i32> + '_ {
        let first = self.wide.partition_point(|&(i, _)| i < at);
        let wide = self.wide[first..].iter();
        wide.take_while(move |&&(i, _)| i < at + n).map(|&(_, v)| v)
    }

    /// Copy the differences from number `at` on into `out`, as many as it holds.
    pub(crate) fn copy(&self, at: usize, out: &mut [u16]) {
        if out.is_empty() {
            return;
        }
        let mut k = self.starts.partition_point(|&s| s <= at) - 1;
        let mut from = at - self.starts[k];
        let mut rest = out;
        while !rest.is_empty() {
            let (diffs, skip) = &self.parts[k];
            let have = &diffs[skip + from..];
            let n = have.len().min(rest.len());
            let (now, later) = rest.split_at_mut(n);
            now.copy_from_slice(&have[..n]);
            rest = later;
            (k, from) = (k + 1, 0);
        }
    }

    /// Every difference in turn, and past the total those of its last unit.
    pub(crate) fn iter(&self) -> impl Iterator<Item = i16> + '_ {
        let ends = self.starts.iter().skip(1).copied().chain([usize::MAX]);
        let parts = self.parts.iter().zip(&self.starts).zip(ends);
        parts.flat_map(|(((diffs, skip), start), end)| {
            let diffs = &diffs[*skip..];
            diffs[..diffs.len().min(end - start)]
                .iter()
                .map(|&d| d as i16)
        })
    }

    /// The first `n` differences of each of `rows` rows of `stride`.
    pub(crate) fn columns(&self, rows: usize, stride: usize, n: usize) -> Vec<i16> {
        let mut out = vec![0u16; rows * n];
        for (y, first) in out.chunks_exact_mut(n).enumerate() {
            self.copy(y * stride, first);
        }
        out.into_iter().map(|d| d as i16).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::chain_runs::Steps;
    use crate::bits::huffman::{Bits, Huffman};
    use googletest::prelude::*;
    use proptest::prelude::*;

    fn stuff(bytes: &[u8]) -> Vec<u8> {
        bytes
            .iter()
            .flat_map(|&b| [b, 0].into_iter().take(1 + usize::from(b == 0xFF)))
            .collect()
    }

    /// Bytes thick with 0xFF and 0, and long enough to cross pieces.
    fn noise(seed: u32, len: usize) -> Vec<u8> {
        let mut x = seed | 1;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                match x >> 24 & 7 {
                    0 => 0xFF,
                    1 => 0,
                    _ => x as u8,
                }
            })
            .collect()
    }

    /// Codes of 2 to 11 bits for categories 0 to 14, as cameras' tables run, and complete: no
    /// bits are a bad code.
    fn table() -> Huffman {
        let counts = [0, 2, 2, 3, 1, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0];
        Huffman::new(&counts, &[4, 5, 3, 6, 2, 7, 1, 8, 0, 9, 10, 11, 12, 13, 14]).unwrap()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        #[test]
        fn unstuffing_undoes_stuffing_up_to_a_marker(
            seed: u32,
            len in prop_oneof![0usize..40, PIECE - 9..PIECE + 9, 2 * PIECE - 9..3 * PIECE],
            marker in prop::option::of(1u8..=255),
        ) {
            let plain = noise(seed, len);
            let mut coded = stuff(&plain);
            if let Some(m) = marker {
                coded.extend([0xFF, m]);
                coded.extend(noise(seed ^ 77, 50));
            }
            let mut one = vec![1; 3];
            prop_assert_eq!(unstuff(&coded, 0, coded.len(), &mut one), (plain.len(), true));
            prop_assert!(one == plain);
            // Piece by piece: each its own bytes, and the start of what follows.
            let mut at = 0;
            for k in 0..Stored::Stuffed(&coded).pieces() {
                let (own, last) = Stored::Stuffed(&coded).read(k, &mut one);
                prop_assert!(one == plain[at..plain.len().min(at + one.len())]);
                prop_assert!(last || one.len() >= (own + AHEAD).min(plain.len() - at));
                at += own;
                if last {
                    prop_assert_eq!(one.len(), own);
                    break;
                }
            }
            prop_assert_eq!(at, plain.len());
            prop_assert_eq!(unstuffed(&coded), plain);
        }

        /// The chain is what one pass over the stream reads, wherever its pieces fall, and on
        /// into the zeros past its end.
        #[test]
        fn a_chain_reads_what_one_pass_does(
            seed: u32,
            len in 1usize..6 * PIECE,
            n in 1usize..4,
            part in 1usize..12,
            window in 1usize..5,
            stride in 1usize..9000,
        ) {
            let (a, plain) = (table(), noise(seed, len));
            let codes = Steps::jpeg(&vec![&a; n], false);
            // About as many differences as the bytes hold, or fewer, or more.
            let total = (len * part / 8).max(1);
            let want = run(&codes, &plain, 0, usize::MAX, total, 0, Vec::new()).diffs;
            let coded = stuff(&plain);
            let bits = &mut Bits::new(&coded);
            for &d in want.iter().take(5000) {
                let one = crate::codecs::jpeg_lines::difference(&a, bits, false).unwrap();
                prop_assert_eq!(d, one as u16);
            }
            let mut stream = Stream::new(&codes, Stored::Plain(&plain), total).unwrap();
            let chain = stream.window(Chain::default(), usize::MAX).expect("a sound stream has a chain");
            let whole = stream.whole;
            prop_assert!(chain.iter().take(total).eq(want[..total].iter().map(|&d| d as i16)));
            for at in [0, total / 3, total - 1] {
                let mut out = vec![0u16; total - at];
                chain.copy(at, &mut out);
                let want: Vec<u16> = want[at..total].to_vec();
                prop_assert!(out == want, "from {}", at);
            }
            let inside = run(&codes, &plain, 0, len * 8, total, 0, Vec::new());
            let short = if inside.end > len * 8 { n } else { 0 };
            prop_assert_eq!(whole, (inside.diffs.len() - short).min(total));
            // The same by windows, however the bytes are stored.
            let words: Vec<u8> = plain.as_chunks::<4>().0.iter().flat_map(|w| [w[3], w[2], w[1], w[0]]).collect();
            let turned: Vec<u8> = plain.iter().map(|b| b.reverse_bits()).collect();
            for stored in [
                Stored::Plain(&plain),
                Stored::Stuffed(&coded),
                Stored::Words(&words),
                Stored::Reversed(&turned),
            ] {
                if matches!(stored, Stored::Words(_)) && !len.is_multiple_of(4) {
                    continue;
                }
                let mut got = Vec::new();
                let read = rows_by(window, &codes, stored, total, stride, |count, chain| {
                    let mut rows = vec![0u16; count * stride];
                    chain.copy(0, &mut rows);
                    got.extend(rows);
                    Some(())
                });
                prop_assert_eq!(read, Some(whole));
                prop_assert!(got[..] == want[..total / stride * stride]);
            }
        }
    }

    #[gtest]
    fn a_bad_code_before_the_total_leaves_the_stream_to_one_pass() {
        // Only the code 0 exists; ones are no code.
        let counts = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let a = Huffman::new(&counts, &[0]).unwrap();
        let codes = Steps::jpeg(&[&a], false);
        let mut data = vec![0u8; 3 * PIECE];
        let bad = 2 * PIECE + 100;
        data[bad] = 0x80;
        expect_that!(units(&codes, &data, bad * 8).is_some(), eq(true));
        expect_that!(units(&codes, &data, bad * 8 + 1).is_none(), eq(true));
    }
}
