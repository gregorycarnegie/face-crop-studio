//! Turning a decoded frame's pixels upright, checked by tools/verus: every shown pixel is the
//! stored pixel [`stored_at`] names, read in bounds, and [`lemma_each_pixel_once`] proves that
//! map a bijection, so each stored pixel is shown exactly once and none is lost.

use vstd::prelude::*;

verus! {

/// The largest picture, in pixels, [`orient`] turns: `MAX_PIXELS`, so sizes cannot overflow.
pub const LIMIT: usize = 64 * 1024 * 1024;

/// The shown picture's width after `turns` clockwise quarter turns of a `w`×`h` one.
pub open spec fn shown_width(w: int, h: int, turns: int) -> int {
    if turns % 2 == 1 { h } else { w }
}

pub open spec fn shown_height(w: int, h: int, turns: int) -> int {
    if turns % 2 == 1 { w } else { h }
}

/// Where stored pixel (x, y) is shown: turned `turns` quarter turns clockwise, then mirrored
/// left to right if `mirror`.
pub open spec fn shown_at(w: int, h: int, turns: int, mirror: bool, x: int, y: int) -> (int, int) {
    let (tx, ty) = if turns == 0 {
        (x, y)
    } else if turns == 1 {
        (h - 1 - y, x)
    } else if turns == 2 {
        (w - 1 - x, h - 1 - y)
    } else {
        (y, w - 1 - x)
    };
    (if mirror { shown_width(w, h, turns) - 1 - tx } else { tx }, ty)
}

/// The stored pixel shown at (sx, sy).
pub open spec fn stored_at(w: int, h: int, turns: int, mirror: bool, sx: int, sy: int) -> (int, int) {
    let tx = if mirror { shown_width(w, h, turns) - 1 - sx } else { sx };
    if turns == 0 {
        (tx, sy)
    } else if turns == 1 {
        (sy, h - 1 - tx)
    } else if turns == 2 {
        (w - 1 - tx, h - 1 - sy)
    } else {
        (w - 1 - sy, tx)
    }
}

/// `shown_at` and `stored_at` undo each other between the stored and the shown picture: each
/// stored pixel is shown exactly once, and each shown pixel is a stored one.
pub proof fn lemma_each_pixel_once(w: int, h: int, turns: int, mirror: bool)
    requires
        0 <= turns < 4,
    ensures
        forall|x: int, y: int| #![trigger shown_at(w, h, turns, mirror, x, y)]
            0 <= x < w && 0 <= y < h ==> {
                let (sx, sy) = shown_at(w, h, turns, mirror, x, y);
                &&& 0 <= sx < shown_width(w, h, turns)
                &&& 0 <= sy < shown_height(w, h, turns)
                &&& stored_at(w, h, turns, mirror, sx, sy) == (x, y)
            },
        forall|sx: int, sy: int| #![trigger stored_at(w, h, turns, mirror, sx, sy)]
            0 <= sx < shown_width(w, h, turns) && 0 <= sy < shown_height(w, h, turns) ==> {
                let (x, y) = stored_at(w, h, turns, mirror, sx, sy);
                &&& 0 <= x < w
                &&& 0 <= y < h
                &&& shown_at(w, h, turns, mirror, x, y) == (sx, sy)
            },
{
}

/// The stored pixel `rows` holds at (x, y), channel `c`.
pub open spec fn sample(rows: Seq<&[u8]>, x: int, y: int, c: int) -> u8 {
    rows[y]@[x * 4 + c]
}

/// Fill shown row `sy`, which starts at `o` in `out`: `sw` pixels, each the stored pixel
/// `stored_at` names. Nothing outside the row changes.
#[verifier::loop_isolation(false)]
#[allow(clippy::too_many_arguments)] // the frame's shape and the row: grouping them only hides them
fn fill_row(
    out: &mut [u8],
    o: usize,
    rows: &[&[u8]],
    w: usize,
    h: usize,
    turns: u32,
    mirror: bool,
    sw: usize,
    sy: usize,
)
    requires
        turns < 4,
        rows.len() == h,
        sw == shown_width(w as int, h as int, turns as int),
        sy < shown_height(w as int, h as int, turns as int),
        forall|y: int| 0 <= y < h ==> #[trigger] rows@[y]@.len() >= w * 4,
        w <= LIMIT,
        h <= LIMIT,
        o + sw * 4 <= old(out).len(),
    ensures
        final(out).len() == old(out).len(),
        forall|i: int| 0 <= i < old(out).len() && !(o <= i < o + sw * 4) ==> #[trigger] final(out)@[i]
            == old(out)@[i],
        forall|px: int, c: int| 0 <= px < sw && 0 <= c < 4 ==> #[trigger] final(out)@[o + px * 4 + c]
            == sample(
            rows@,
            stored_at(w as int, h as int, turns as int, mirror, px, sy as int).0,
            stored_at(w as int, h as int, turns as int, mirror, px, sy as int).1,
            c,
        ),
{
    let ghost (wi, hi, ti) = (w as int, h as int, turns as int);
    if turns == 0 && !mirror {
        // Shown as stored: the row is one copy.
        let rw = w * 4;
        out[o..o + rw].copy_from_slice(&rows[sy][0..rw]);
        assert forall|px: int, c: int| 0 <= px < sw && 0 <= c < 4 implies #[trigger] out@[o + px * 4
            + c] == sample(
            rows@,
            stored_at(wi, hi, ti, mirror, px, sy as int).0,
            stored_at(wi, hi, ti, mirror, px, sy as int).1,
            c,
        ) by {
            assert(out@[o + (px * 4 + c)] == rows@[sy as int]@[px * 4 + c]);
        }
        return;
    }
    let mut sx: usize = 0;
    while sx < sw
        invariant
            sx <= sw,
            out.len() == old(out).len(),
            forall|i: int| 0 <= i < old(out).len() && !(o <= i < o + sx * 4) ==> #[trigger] out@[i]
                == old(out)@[i],
            forall|px: int, c: int| 0 <= px < sx && 0 <= c < 4 ==> #[trigger] out@[o + px * 4 + c]
                == sample(
                rows@,
                stored_at(wi, hi, ti, mirror, px, sy as int).0,
                stored_at(wi, hi, ti, mirror, px, sy as int).1,
                c,
            ),
        decreases sw - sx,
    {
        // The stored pixel shown here: undo the mirror, then the turn.
        let tx = if mirror { sw - 1 - sx } else { sx };
        let (x, y) = if turns == 0 {
            (tx, sy)
        } else if turns == 1 {
            (sy, h - 1 - tx)
        } else if turns == 2 {
            (w - 1 - tx, h - 1 - sy)
        } else {
            (w - 1 - sy, tx)
        };
        assert((x as int, y as int) == stored_at(wi, hi, ti, mirror, sx as int, sy as int));
        let row = rows[y];
        let (at, i) = (x * 4, o + sx * 4);
        out[i..i + 4].copy_from_slice(&row[at..at + 4]);
        sx += 1;
    }
}

/// Fill `out` with the packed RGBA of the `w`×`h` picture whose row `y` begins `rows[y]`,
/// shown turned `turns` quarter turns clockwise and then mirrored left to right if `mirror`.
/// False, writing nothing, unless `turns` is below 4, there is a row of at least `w` pixels
/// for each of the `h` rows, the picture is at most [`LIMIT`] pixels, and `out` holds
/// exactly its `w * h * 4` bytes.
#[verifier::loop_isolation(false)]
pub fn orient_into(out: &mut [u8], rows: &[&[u8]], w: usize, h: usize, turns: u32, mirror: bool) -> (ok: bool)
    ensures
        final(out).len() == old(out).len(),
        ok ==> {
            &&& turns < 4
            &&& rows.len() == h
            &&& old(out).len() == w * h * 4
            &&& forall|sx: int, sy: int, c: int|
                0 <= sx < shown_width(w as int, h as int, turns as int) && 0 <= sy < shown_height(
                    w as int,
                    h as int,
                    turns as int,
                ) && 0 <= c < 4 ==> #[trigger] final(out)@[(sy * shown_width(
                    w as int,
                    h as int,
                    turns as int,
                ) + sx) * 4 + c] == sample(
                    rows@,
                    stored_at(w as int, h as int, turns as int, mirror, sx, sy).0,
                    stored_at(w as int, h as int, turns as int, mirror, sx, sy).1,
                    c,
                )
        },
        !ok ==> final(out)@ == old(out)@,
        turns < 4 && rows.len() == h && w * h <= LIMIT && old(out).len() == w * h * 4 && (forall|
            y: int,
        | 0 <= y < h ==> #[trigger] rows@[y]@.len() >= w * 4) ==> ok,
{
    proof {
        // `h > LIMIT / w` is exactly `w * h > LIMIT`.
        if w > 0 {
            let (q, r) = (LIMIT as int / w as int, LIMIT as int % w as int);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(LIMIT as int, w as int);
            vstd::arithmetic::div_mod::lemma_mod_pos_bound(LIMIT as int, w as int);
            assert(w * h <= LIMIT <==> h <= q) by (nonlinear_arith)
                requires
                    LIMIT == w * q + r,
                    0 <= r < w,
                    w > 0,
            ;
        }
    }
    if turns >= 4 || rows.len() != h || (w > 0 && h > LIMIT / w) {
        return false;
    }
    if w == 0 || h == 0 {
        return out.is_empty();
    }
    assert(w <= LIMIT && h <= LIMIT) by (nonlinear_arith)
        requires
            w * h <= LIMIT,
            w >= 1,
            h >= 1,
    ;
    if out.len() != w * h * 4 {
        return false;
    }
    let mut y: usize = 0;
    while y < h
        invariant
            y <= h,
            forall|j: int| 0 <= j < y ==> #[trigger] rows@[j]@.len() >= w * 4,
        decreases h - y,
    {
        if rows[y].len() < w * 4 {
            return false;
        }
        y += 1;
    }
    let ghost (wi, hi, ti) = (w as int, h as int, turns as int);
    let sw = if turns % 2 == 1 { h } else { w };
    let sh = if turns % 2 == 1 { w } else { h };
    assert(sw * sh == w * h) by (nonlinear_arith)
        requires
            (sw == w && sh == h) || (sw == h && sh == w),
    ;
    let mut sy: usize = 0;
    while sy < sh
        invariant
            sy <= sh,
            out.len() == w * h * 4,
            forall|px: int, py: int, c: int|
                0 <= px < sw && 0 <= py < sy && 0 <= c < 4 ==> #[trigger] out@[(py * sw + px) * 4 + c]
                    == sample(
                    rows@,
                    stored_at(wi, hi, ti, mirror, px, py).0,
                    stored_at(wi, hi, ti, mirror, px, py).1,
                    c,
                ),
        decreases sh - sy,
    {
        assert(sy * sw * 4 + sw * 4 <= sh * sw * 4) by (nonlinear_arith)
            requires
                sy < sh,
        ;
        assert(sh * sw * 4 == w * h * 4) by (nonlinear_arith)
            requires
                sw * sh == w * h,
        ;
        let o = sy * sw * 4;
        let ghost before = out@;
        fill_row(out, o, rows, w, h, turns, mirror, sw, sy);
        assert forall|px: int, py: int, c: int|
            0 <= px < sw && 0 <= py < sy + 1 && 0 <= c < 4 implies #[trigger] out@[(py * sw + px) * 4
                + c] == sample(
                rows@,
                stored_at(wi, hi, ti, mirror, px, py).0,
                stored_at(wi, hi, ti, mirror, px, py).1,
                c,
            ) by {
            if py < sy {
                assert((py * sw + px) * 4 + c < sy * sw * 4) by (nonlinear_arith)
                    requires
                        py < sy,
                        0 <= px < sw,
                        0 <= c < 4,
                ;
                assert(out@[(py * sw + px) * 4 + c] == before[(py * sw + px) * 4 + c]);
            } else {
                assert((py * sw + px) * 4 + c == sy * sw * 4 + px * 4 + c) by (nonlinear_arith)
                    requires
                        py == sy,
                ;
            }
        }
        sy += 1;
    }
    true
}

} // verus!
