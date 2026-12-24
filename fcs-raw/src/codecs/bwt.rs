//! bzip2's inverse Burrows-Wheeler transform, checked by tools/verus. The last column and
//! the start row come from the file: every index stays in bounds, and the output is the
//! transform's inverse, a stable counting sort of the column and then a walk through it.

use vstd::prelude::*;

verus! {

/// How many of the first `n` bytes of `s` are `b`.
pub open spec fn occ(s: Seq<u8>, b: int, n: int) -> nat
    decreases n,
{
    if n <= 0 || n > s.len() {
        0
    } else {
        occ(s, b, n - 1) + if s[n - 1] as int == b { 1nat } else { 0nat }
    }
}

/// How many of the first `n` bytes of `s` are below `b`.
pub open spec fn below(s: Seq<u8>, b: int, n: int) -> nat
    decreases n,
{
    if n <= 0 || n > s.len() {
        0
    } else {
        below(s, b, n - 1) + if (s[n - 1] as int) < b { 1nat } else { 0nat }
    }
}

/// The row of the sorted (first) column that byte `i` of the last column lands on: after
/// every smaller byte, and after the equal bytes before it.
pub open spec fn first_at(s: Seq<u8>, i: int) -> int {
    (below(s, s[i] as int, s.len() as int) + occ(s, s[i] as int, i)) as int
}

/// The row reached after `k + 1` steps from `origin` through `next`.
pub open spec fn walk(next: Seq<u32>, origin: int, k: nat) -> int
    decreases k,
{
    if k == 0 {
        next[origin] as int
    } else {
        next[walk(next, origin, (k - 1) as nat)] as int
    }
}

proof fn lemma_split(s: Seq<u8>, b: int, n: int)
    requires
        0 <= n <= s.len(),
    ensures
        below(s, b + 1, n) == below(s, b, n) + occ(s, b, n),
        below(s, b, n) + occ(s, b, n) <= n,
    decreases n,
{
    if n > 0 {
        lemma_split(s, b, n - 1);
    }
}

proof fn lemma_none_below_zero(s: Seq<u8>, n: int)
    ensures
        below(s, 0, n) == 0,
    decreases n,
{
    if n > 0 {
        lemma_none_below_zero(s, n - 1);
    }
}

proof fn lemma_occ_grows(s: Seq<u8>, b: int, m: int, n: int)
    requires
        0 <= m <= n <= s.len(),
    ensures
        occ(s, b, m) <= occ(s, b, n),
    decreases n - m,
{
    if m < n {
        lemma_occ_grows(s, b, m, n - 1);
    }
}

proof fn lemma_below_grows(s: Seq<u8>, b: int, c: int, n: int)
    requires
        b <= c,
        0 <= n <= s.len(),
    ensures
        below(s, b, n) <= below(s, c, n),
    decreases n,
{
    if n > 0 {
        lemma_below_grows(s, b, c, n - 1);
    }
}

/// Bytes of a smaller value all land before any row of a larger one.
proof fn lemma_apart(s: Seq<u8>, i: int, j: int)
    requires
        0 <= j < s.len(),
        0 <= i < s.len(),
        s[j] < s[i],
    ensures
        first_at(s, j) < first_at(s, i),
{
    let n = s.len() as int;
    let (b, c) = (s[j] as int, s[i] as int);
    lemma_split(s, b, n);
    lemma_below_grows(s, b + 1, c, n);
    lemma_occ_grows(s, b, j + 1, n);
}

/// `next`, as bzip2 decoders call it: for every byte of the last column, where its row
/// goes in the sorted one. A ghost copy of it comes back so callers can state the walk.
fn successors(last: &[u8]) -> (next: Vec<u32>)
    requires
        0 < last.len() <= u32::MAX,
    ensures
        next.len() == last.len(),
        forall|k: int| 0 <= k < next.len() ==> (#[trigger] next[k]) < last.len(),
        forall|i: int| 0 <= i < last.len() ==> next[first_at(last@, i)] == i,
{
    let n = last.len();
    let ghost s = last@;
    let mut count: Vec<usize> = Vec::new();
    while count.len() < 256
        invariant
            count.len() <= 256,
            forall|b: int| 0 <= b < count.len() ==> #[trigger] count[b] == 0,
        decreases 256 - count.len(),
    {
        count.push(0);
    }
    let mut i: usize = 0;
    while i < n
        invariant
            n == last.len(),
            s == last@,
            i <= n,
            count.len() == 256,
            forall|b: int| 0 <= b < 256 ==> #[trigger] count[b] == occ(s, b, i as int),
        decreases n - i,
    {
        let b = last[i] as usize;
        proof {
            lemma_split(s, b as int, i as int);
        }
        count.set(b, count[b] + 1);
        i += 1;
    }
    // Rows of each byte value start after every smaller one.
    let mut start: Vec<usize> = Vec::new();
    let mut sum: usize = 0;
    proof {
        lemma_none_below_zero(s, n as int);
    }
    while start.len() < 256
        invariant
            n == last.len(),
            s == last@,
            count.len() == 256,
            forall|b: int| 0 <= b < 256 ==> #[trigger] count[b] == occ(s, b, n as int),
            start.len() <= 256,
            sum == below(s, start.len() as int, n as int),
            forall|b: int| 0 <= b < start.len() ==> #[trigger] start[b] == below(s, b, n as int),
        decreases 256 - start.len(),
    {
        let b = start.len();
        proof {
            lemma_split(s, b as int, n as int);
            lemma_split(s, b as int + 1, n as int);
            lemma_below_grows(s, b as int + 1, b as int + 1, n as int);
        }
        start.push(sum);
        sum += count[b];
    }
    let mut next: Vec<u32> = Vec::new();
    while next.len() < n
        invariant
            next.len() <= n,
            forall|k: int| 0 <= k < next.len() ==> #[trigger] next[k] == 0,
        decreases n - next.len(),
    {
        next.push(0);
    }
    let mut i: usize = 0;
    while i < n
        invariant
            n == last.len(),
            s == last@,
            0 < n <= u32::MAX,
            i <= n,
            start.len() == 256,
            next.len() == n,
            forall|b: int| 0 <= b < 256 ==> #[trigger] start[b]
                == below(s, b, n as int) + occ(s, b, i as int),
            forall|k: int| 0 <= k < n ==> (#[trigger] next[k]) < n,
            forall|j: int| 0 <= j < i ==> next[first_at(s, j)] == j,
        decreases n - i,
    {
        let b = last[i] as usize;
        let ghost before = next@;
        proof {
            lemma_split(s, b as int, n as int);
            lemma_split(s, b as int, i as int + 1);
            lemma_occ_grows(s, b as int, i as int + 1, n as int);
            assert(first_at(s, i as int) == start[b as int]);
        }
        let at = start[b];
        next.set(at, i as u32);
        start.set(b, at + 1);
        proof {
            assert forall|j: int| 0 <= j < i + 1 implies next[first_at(s, j)] == j by {
                if j < i {
                    if s[j] == s[i as int] {
                        lemma_split(s, b as int, j + 1);
                        lemma_occ_grows(s, b as int, j + 1, i as int);
                    } else if s[j] < s[i as int] {
                        lemma_apart(s, i as int, j);
                    } else {
                        lemma_apart(s, j, i as int);
                    }
                    assert(next[first_at(s, j)] == before[first_at(s, j)]);
                }
            }
            assert forall|c: int| 0 <= c < 256 implies #[trigger] start[c]
                == below(s, c, n as int) + occ(s, c, i as int + 1) by {
                lemma_split(s, c, i as int + 1);
            }
        }
        i += 1;
    }
    next
}

/// The block before the transform, from its last column and the row the original sits on;
/// `None` when that row is outside the column. The ghost `next` is the column's successor
/// map, the output its walk from `origin`.
pub fn inverse(last: &[u8], origin: usize) -> (out: Option<(Vec<u8>, Ghost<Seq<u32>>)>)
    ensures
        out is Some <==> origin < last.len() <= u32::MAX,
        out matches Some((t, next)) ==> {
            &&& next@.len() == last.len()
            &&& forall|i: int| 0 <= i < last.len() ==> next@[first_at(last@, i)] == i
            &&& t.len() == last.len()
            &&& forall|k: int| 0 <= k < t.len() ==> #[trigger] t[k]
                == last[walk(next@, origin as int, k as nat)]
        },
{
    if origin >= last.len() || last.len() > u32::MAX as usize {
        return None;
    }
    let next = successors(last);
    let n = last.len();
    let mut t: Vec<u8> = Vec::with_capacity(n);
    let mut p = next[origin] as usize;
    while t.len() < n
        invariant
            n == last.len(),
            next.len() == n,
            origin < n,
            forall|k: int| 0 <= k < n ==> (#[trigger] next[k]) < n,
            t.len() <= n,
            p < n,
            p == walk(next@, origin as int, t.len() as nat),
            forall|k: int| 0 <= k < t.len() ==> #[trigger] t[k]
                == last[walk(next@, origin as int, k as nat)],
        decreases n - t.len(),
    {
        t.push(last[p]);
        p = next[p] as usize;
    }
    Some((t, Ghost(next@)))
}

}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;

    /// The forward transform the slow way: sort every rotation, keep their last bytes.
    fn forward(block: &[u8]) -> (Vec<u8>, usize) {
        let n = block.len();
        let mut rows: Vec<usize> = (0..n).collect();
        rows.sort_by_key(|&r| (0..n).map(|k| block[(r + k) % n]).collect::<Vec<_>>());
        let last = rows.iter().map(|&r| block[(r + n - 1) % n]).collect();
        (last, rows.iter().position(|&r| r == 0).unwrap())
    }

    #[gtest]
    fn banana_comes_back() {
        let (last, origin) = forward(b"banana");
        expect_that!(last, eq(&b"nnbaaa".to_vec()));
        let (t, _) = inverse(&last, origin).unwrap();
        expect_that!(t, eq(&b"banana".to_vec()));
    }

    #[gtest]
    fn a_start_row_outside_the_column_is_refused() {
        expect_that!(inverse(b"abc", 3).is_none(), eq(true));
        expect_that!(inverse(b"", 0).is_none(), eq(true));
    }

    proptest! {
        #[test]
        fn any_block_round_trips(block in prop::collection::vec(0u8..4, 1..40)) {
            // Only blocks no rotation of which repeats it have one start row.
            let n = block.len();
            prop_assume!((1..n).all(|r| (0..n).any(|k| block[(r + k) % n] != block[k])));
            let (last, origin) = forward(&block);
            prop_assert_eq!(inverse(&last, origin).unwrap().0, block);
        }
    }
}
