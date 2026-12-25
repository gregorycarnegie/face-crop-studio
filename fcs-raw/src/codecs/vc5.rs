// Ported from the GPR SDK, under its MIT option:
//
// Copyright 2018 GoPro, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this
// software and associated documentation files (the "Software"), to deal in the Software
// without restriction, including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
// to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
// PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
// FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
// OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.

//! VC-5 (SMPTE ST 2073) wavelet tiles, as GoPro writes them into GPR files: DNG compression 9.
//!
//! Ported from GoPro's GPR SDK (<https://github.com/gopro/gpr>, `source/lib/vc5_decoder` and
//! `source/lib/vc5_common`), copyright 2018 GoPro Inc and licensed under Apache-2.0 OR MIT,
//! the same terms as fcs-raw. The codebook below is its `table17.inc`. The arithmetic, down
//! to the alignment and the clamps, follows the SDK step for step. No oracle decodes GPR
//! (LibRaw and rawler both refuse it), so the files were checked by eye.

use crate::bits::chains::one_pass;
use crate::bits::cursor::Bits;
use crate::codecs::vc5_lines::{self, Codebook, Fault};
use crate::codecs::vc5_wavelet::Inverse;
use crate::{Error, Result};
use rayon::prelude::*;

/// The DNG compression code of a VC-5 tile.
pub(crate) const COMPRESSION: u32 = 9;

const MAGIC: u32 = 0x5643_2d35; // "VC-5"
const CHANNELS: usize = 4;
const SUBBANDS: usize = 10;
const WAVELETS: usize = 3;
/// The wavelet, then the band within it, of each subband in stream order.
const SUBBAND_WAVELET: [usize; SUBBANDS] = [2, 2, 2, 2, 1, 1, 1, 0, 0, 0];
const SUBBAND_BAND: [usize; SUBBANDS] = [0, 1, 2, 3, 1, 2, 3, 1, 2, 3];

const IMAGE_WIDTH: u16 = 20;
const IMAGE_HEIGHT: u16 = 21;
const CHANNEL_COUNT: u16 = 12;
const SUBBAND_COUNT: u16 = 14;
const LOWPASS_PRECISION: u16 = 35;
const SUBBAND_NUMBER: u16 = 48;
const QUANTIZATION: u16 = 53;
const CHANNEL_NUMBER: u16 = 62;
const IMAGE_FORMAT: u16 = 84;
const BITS_PER_COMPONENT: u16 = 101;
const MAX_BITS_PER_COMPONENT: u16 = 102;
const PATTERN_WIDTH: u16 = 106;
const PATTERN_HEIGHT: u16 = 107;
const COMPONENTS_PER_SAMPLE: u16 = 108;
const PRESCALE_SHIFT: u16 = 109;
const SMALL_CHUNK: u16 = 0x4000;
const LARGE_CHUNK: u16 = 0x2000;
const LARGE_CODEBLOCK: u16 = 0x6000;
/// The inverse component permutation and transforms, which GPR files do not carry.
const COMPONENT_TRANSFORMS: [u16; 3] = [0x4001, 0x4002, 0x4003];
const RAW_FORMAT: u16 = 4;

/// GoPro's table 17: (bits in the codeword, codeword, samples it covers, magnitude).
#[rustfmt::skip]
const TABLE17: [(u8, u32, u16, u8); 264] = [
    (1, 0x0, 1, 0), (2, 0x2, 1, 1), (3, 0x7, 1, 2), (5, 0x19, 1, 3),
    (6, 0x30, 1, 4), (6, 0x36, 1, 5), (7, 0x6f, 1, 8), (7, 0x63, 1, 6),
    (7, 0x69, 12, 0), (7, 0x6b, 1, 7), (8, 0xd1, 20, 0), (8, 0xd4, 1, 9),
    (8, 0xdc, 1, 10), (9, 0x189, 1, 11), (9, 0x18a, 32, 0), (9, 0x1a0, 1, 12),
    (9, 0x1ab, 1, 13), (10, 0x377, 1, 18), (10, 0x310, 1, 14), (10, 0x316, 1, 15),
    (10, 0x343, 60, 0), (10, 0x354, 1, 16), (10, 0x375, 1, 17), (11, 0x623, 1, 19),
    (11, 0x684, 1, 20), (11, 0x685, 100, 0), (11, 0x6ab, 1, 21), (11, 0x6ec, 1, 22),
    (12, 0xddb, 1, 29), (12, 0xc5c, 1, 24), (12, 0xc5e, 1, 25), (12, 0xc44, 1, 23),
    (12, 0xd55, 1, 26), (12, 0xdd1, 1, 27), (12, 0xdd3, 1, 28), (13, 0x1bb5, 1, 35),
    (13, 0x188b, 1, 30), (13, 0x18bb, 1, 31), (13, 0x18bf, 180, 0), (13, 0x1aa8, 1, 32),
    (13, 0x1ba0, 1, 33), (13, 0x1ba5, 320, 0), (13, 0x1ba4, 1, 34), (14, 0x3115, 1, 36),
    (14, 0x3175, 1, 37), (14, 0x317d, 1, 38), (14, 0x3553, 1, 39), (14, 0x3768, 1, 40),
    (15, 0x6e87, 1, 46), (15, 0x6ed3, 1, 47), (15, 0x62e8, 1, 42), (15, 0x62f8, 1, 43),
    (15, 0x6228, 1, 41), (15, 0x6aa4, 1, 44), (15, 0x6e85, 1, 45), (16, 0xc453, 1, 48),
    (16, 0xc5d3, 1, 49), (16, 0xc5f3, 1, 50), (16, 0xdda4, 1, 53), (16, 0xdd08, 1, 51),
    (16, 0xdd0c, 1, 52), (17, 0x1bb4b, 1, 61), (17, 0x1bb4a, 1, 60), (17, 0x18ba5, 1, 55),
    (17, 0x18be5, 1, 56), (17, 0x1aa95, 1, 57), (17, 0x1aa97, 1, 58), (17, 0x188a4, 1, 54),
    (17, 0x1ba13, 1, 59), (18, 0x31748, 1, 62), (18, 0x317c8, 1, 63), (18, 0x35528, 1, 64),
    (18, 0x3552c, 1, 65), (18, 0x37424, 1, 66), (18, 0x37434, 1, 67), (18, 0x37436, 1, 68),
    (19, 0x62294, 1, 69), (19, 0x62e92, 1, 70), (19, 0x62f92, 1, 71), (19, 0x6aa52, 1, 72),
    (19, 0x6aa5a, 1, 73), (19, 0x6e86a, 1, 75), (19, 0x6e86e, 1, 76), (19, 0x6e84a, 1, 74),
    (20, 0xc452a, 1, 77), (20, 0xc5d27, 1, 78), (20, 0xc5f26, 1, 79), (20, 0xd54a6, 1, 80),
    (20, 0xd54b6, 1, 81), (20, 0xdd096, 1, 82), (20, 0xdd0d6, 1, 83), (20, 0xdd0de, 1, 84),
    (21, 0x188a56, 1, 85), (21, 0x18ba4d, 1, 86), (21, 0x18be4e, 1, 87), (21, 0x18be4f, 1, 88),
    (21, 0x1aa96e, 1, 89), (21, 0x1ba12e, 1, 90), (21, 0x1ba12f, 1, 91), (21, 0x1ba1af, 1, 92),
    (21, 0x1ba1bf, 1, 93), (22, 0x37435d, 1, 99), (22, 0x37437d, 1, 100), (22, 0x317498, 1, 94),
    (22, 0x35529c, 1, 95), (22, 0x35529d, 1, 96), (22, 0x3552de, 1, 97), (22, 0x3552df, 1, 98),
    (23, 0x62e933, 1, 102), (23, 0x62295d, 1, 101), (23, 0x6aa53d, 1, 103), (23, 0x6aa53f, 1, 105),
    (23, 0x6aa53e, 1, 104), (23, 0x6e86b9, 1, 106), (23, 0x6e86f8, 1, 107), (24, 0xd54a79, 1, 111),
    (24, 0xc5d265, 1, 109), (24, 0xc452b8, 1, 108), (24, 0xdd0d71, 1, 113), (24, 0xd54a78, 1, 110),
    (24, 0xdd0d70, 1, 112), (24, 0xdd0df2, 1, 114), (24, 0xdd0df3, 1, 115), (25, 0x188a5f6, 1, 225),
    (25, 0x188a5f5, 1, 189), (25, 0x188a5f4, 1, 188), (25, 0x188a5f3, 1, 203), (25, 0x188a5f2, 1, 202),
    (25, 0x188a5f1, 1, 197), (25, 0x188a5f0, 1, 207), (25, 0x188a5ef, 1, 169), (25, 0x188a5ee, 1, 223),
    (25, 0x188a5ed, 1, 159), (25, 0x188a5aa, 1, 235), (25, 0x188a5e3, 1, 152), (25, 0x188a5df, 1, 192),
    (25, 0x188a589, 1, 179), (25, 0x188a5dd, 1, 201), (25, 0x188a578, 1, 172), (25, 0x188a5e0, 1, 149),
    (25, 0x188a588, 1, 178), (25, 0x188a5d6, 1, 120), (25, 0x188a5db, 1, 219), (25, 0x188a5e1, 1, 150),
    (25, 0x188a587, 1, 127), (25, 0x188a59a, 1, 211), (25, 0x188a5c4, 1, 125), (25, 0x188a5ec, 1, 158),
    (25, 0x188a586, 1, 247), (25, 0x188a573, 1, 238), (25, 0x188a59c, 1, 163), (25, 0x188a5c8, 1, 228),
    (25, 0x188a5fb, 1, 183), (25, 0x188a5a1, 1, 217), (25, 0x188a5eb, 1, 168), (25, 0x188a5a8, 1, 122),
    (25, 0x188a584, 1, 128), (25, 0x188a5d2, 1, 249), (25, 0x188a599, 1, 187), (25, 0x188a598, 1, 186),
    (25, 0x188a583, 1, 136), (25, 0x18ba4c9, 1, 181), (25, 0x188a5d0, 1, 255), (25, 0x188a594, 1, 230),
    (25, 0x188a582, 1, 135), (25, 0x188a5cb, 1, 233), (25, 0x188a5d8, 1, 222), (25, 0x188a5e7, 1, 145),
    (25, 0x188a581, 1, 134), (25, 0x188a5ea, 1, 167), (25, 0x188a5a9, 1, 248), (25, 0x188a5a6, 1, 209),
    (25, 0x188a580, 1, 243), (25, 0x188a5a0, 1, 216), (25, 0x188a59d, 1, 164), (25, 0x188a5c3, 1, 140),
    (25, 0x188a57f, 1, 157), (25, 0x188a5c0, 1, 239), (25, 0x188a5de, 1, 191), (25, 0x188a5d4, 1, 251),
    (25, 0x188a57e, 1, 156), (25, 0x188a5c2, 1, 139), (25, 0x188a592, 1, 242), (25, 0x188a5cd, 1, 133),
    (25, 0x188a57d, 1, 162), (25, 0x188a5a3, 1, 213), (25, 0x188a5e8, 1, 165), (25, 0x188a5a2, 1, 212),
    (25, 0x188a57c, 1, 227), (25, 0x188a58e, 1, 198), (25, 0x188a5b3, 1, 236), (25, 0x188a5b2, 1, 234),
    (25, 0x188a5b1, 1, 117), (25, 0x188a5b0, 1, 215), (25, 0x188a5af, 1, 124), (25, 0x188a5ae, 1, 123),
    (25, 0x188a5ad, 1, 254), (25, 0x188a5ac, 1, 253), (25, 0x188a5ab, 1, 148), (25, 0x188a5da, 1, 218),
    (25, 0x188a5e4, 1, 146), (25, 0x188a5e5, 1, 147), (25, 0x188a5d9, 1, 224), (25, 0x188a5b5, 1, 143),
    (25, 0x188a5bc, 1, 184), (25, 0x188a5bd, 1, 185), (25, 0x188a5e9, 1, 166), (25, 0x188a5cc, 1, 132),
    (25, 0x188a585, 1, 129), (25, 0x188a5d3, 1, 250), (25, 0x188a5e2, 1, 151), (25, 0x188a595, 1, 119),
    (25, 0x188a596, 1, 193), (25, 0x188a5b8, 1, 176), (25, 0x188a590, 1, 245), (25, 0x188a5c9, 1, 229),
    (25, 0x188a5a4, 1, 206), (25, 0x188a5e6, 1, 144), (25, 0x188a5a5, 1, 208), (25, 0x188a5ce, 1, 137),
    (25, 0x188a5bf, 1, 241), (25, 0x188a572, 1, 237), (25, 0x188a59b, 1, 190), (25, 0x188a5be, 1, 240),
    (25, 0x188a5c7, 1, 131), (25, 0x188a5ca, 1, 232), (25, 0x188a5d5, 1, 252), (25, 0x188a57b, 1, 171),
    (25, 0x188a58d, 1, 205), (25, 0x188a58c, 1, 204), (25, 0x188a58b, 1, 118), (25, 0x188a58a, 1, 214),
    (25, 0x18ba4c8, 1, 180), (25, 0x188a5c5, 1, 126), (25, 0x188a5fa, 1, 182), (25, 0x188a5bb, 1, 175),
    (25, 0x188a5c1, 1, 141), (25, 0x188a5cf, 1, 138), (25, 0x188a5b9, 1, 177), (25, 0x188a5b6, 1, 153),
    (25, 0x188a597, 1, 194), (25, 0x188a5fe, 1, 160), (25, 0x188a5d7, 1, 121), (25, 0x188a5ba, 1, 174),
    (25, 0x188a591, 1, 246), (25, 0x188a5c6, 1, 130), (25, 0x188a5dc, 1, 200), (25, 0x188a57a, 1, 170),
    (25, 0x188a59f, 1, 221), (25, 0x188a5f9, 1, 196), (25, 0x188a5b4, 1, 142), (25, 0x188a5a7, 1, 210),
    (25, 0x188a58f, 1, 199), (25, 0x188a5fd, 1, 155), (25, 0x188a5b7, 1, 154), (25, 0x188a593, 1, 244),
    (25, 0x188a59e, 1, 220), (25, 0x188a5f8, 1, 195), (25, 0x188a5ff, 1, 161), (25, 0x188a5fc, 1, 231),
    (25, 0x188a579, 1, 173), (25, 0x188a5f7, 1, 226), (26, 0x3114ba2, 1, 116), (26, 0x3114ba3, 0, 1),
];

/// What a band fault means in a VC-5 tile.
fn fault(f: Fault) -> Error {
    match f {
        Fault::Short => "VC-5 tile ends early",
        Fault::Code => "VC-5 band holds a codeword outside its codebook",
        Fault::Run => "VC-5 run passes the end of its band",
        Fault::End => "VC-5 band does not end with its end marker",
    }
    .into()
}

/// The next `n` bits of the tile, most significant first.
fn get(bits: &mut Bits, n: u32) -> Result<u32> {
    bits.get(n).ok_or_else(|| fault(Fault::Short))
}

/// Decode a GPR tile of `width` x `height` Bayer samples. `red_first` picks the SDK's two
/// layouts: RGGB at 14 bits, otherwise GBRG at 12, the depths its DNGs' white levels state.
pub(crate) fn decode(
    tile: &[u8],
    width: usize,
    height: usize,
    red_first: bool,
) -> Result<Vec<u16>> {
    if !one_pass()
        && let Some(s) = on_every_core(tile, width, height)
    {
        return s.finish(width, height, red_first);
    }
    Stream::default()
        .read(tile, width, height)?
        .finish(width, height, red_first)
}

/// What [`Stream::read`] makes of an undamaged tile that has each band once and states their
/// sizes truly, the bands decoded in parallel; `None` for any other.
fn on_every_core(tile: &[u8], width: usize, height: usize) -> Option<Stream> {
    let later = Stream {
        later: Some(Vec::new()),
        ..Stream::default()
    };
    let mut s = later.read(tile, width, height).ok()?;
    let blocks = s.later.take()?;
    if blocks.len() != CHANNELS * SUBBANDS {
        return None;
    }
    let bands = blocks
        .par_iter()
        .map(|b| {
            let mut bits = Bits::new(tile);
            bits.skip(b.start).then_some(())?;
            let band = s.band(&b.block, &mut bits).ok()?;
            (bits.at == b.end).then_some(band)
        })
        .collect::<Option<Vec<_>>>()?;
    for (b, band) in blocks.iter().zip(bands) {
        s.keep(&b.block, band);
    }
    Some(s)
}

/// One level of a channel's wavelet tree: four bands of `width` x `height` coefficients.
#[derive(Clone, Default)]
struct Wavelet {
    width: usize,
    height: usize,
    /// Dequantised; empty until decoded.
    bands: [Vec<i16>; 4],
}

/// A band's place, and what the segments before its codeblock said of it.
struct Block {
    channel: usize,
    subband: usize,
    precision: u32,
    quant: i32,
}

/// A codeblock passed over to decode later: the bits it says it lies between.
struct Later {
    block: Block,
    start: usize,
    end: usize,
}

/// What the segments have said so far.
#[derive(Default)]
struct Stream {
    width: usize,
    height: usize,
    channels: usize,
    format: u16,
    pattern: (u16, u16),
    components: u16,
    precision: u32,
    quant: i32,
    prescale: [u8; WAVELETS],
    channel: usize,
    subband: usize,
    /// Each channel's wavelets, made at the first codeblock.
    wavelets: Vec<[Wavelet; WAVELETS]>,
    /// Each channel's decoded subbands, a bit apiece.
    decoded: Vec<u16>,
    book: Option<Codebook>,
    /// The codeblocks come to, when they are to be passed over.
    later: Option<Vec<Later>>,
}

impl Stream {
    /// The stream as `tile` leaves it.
    fn read(mut self, tile: &[u8], width: usize, height: usize) -> Result<Self> {
        let mut bits = Bits::new(tile);
        if get(&mut bits, 32)? != MAGIC {
            return Err("VC-5 tile does not start with its VC-5 tag".into());
        }
        while self.channel < self.channels.max(1) {
            let (tag, value) = (
                get(&mut bits, 16)? as u16 as i16,
                get(&mut bits, 16)? as u16,
            );
            self.segment(tag, value, &mut bits, width, height)?;
        }
        Ok(self)
    }

    fn segment(&mut self, tag: i16, value: u16, bits: &mut Bits, w: usize, h: usize) -> Result<()> {
        let optional = tag < 0;
        let tag = tag.unsigned_abs();
        let v = usize::from(value);
        match tag {
            CHANNEL_COUNT => self.channels = v,
            IMAGE_WIDTH => self.width = v,
            IMAGE_HEIGHT => self.height = v,
            SUBBAND_COUNT if v == SUBBANDS => {}
            SUBBAND_NUMBER => self.subband = v,
            QUANTIZATION => self.quant = value.into(),
            LOWPASS_PRECISION if (1..=16).contains(&value) => self.precision = value.into(),
            CHANNEL_NUMBER => self.channel = v,
            BITS_PER_COMPONENT | MAX_BITS_PER_COMPONENT => {}
            PRESCALE_SHIFT => {
                for (i, p) in self.prescale.iter_mut().enumerate() {
                    *p = (value >> (14 - 2 * i) & 3) as u8;
                }
            }
            IMAGE_FORMAT => self.format = value,
            PATTERN_WIDTH => self.pattern.0 = value,
            PATTERN_HEIGHT => self.pattern.1 = value,
            COMPONENTS_PER_SAMPLE => self.components = value,
            t if t & LARGE_CODEBLOCK == LARGE_CODEBLOCK => {
                // The size, in 32-bit words, spills into the tag's low byte.
                self.codeblock(bits, usize::from(t & 0xFF) << 16 | v, w, h)?
            }
            t if COMPONENT_TRANSFORMS.contains(&t) => {
                return Err(Error::Unsupported(
                    "VC-5 component transforms are not supported".into(),
                ));
            }
            // A section: its segments follow as they would outside it.
            t if t & LARGE_CHUNK != 0 => {}
            t if t & SMALL_CHUNK != 0 => {
                if !bits.skip(v * 32) {
                    return Err(fault(Fault::Short));
                }
            }
            _ if optional => {}
            t => return Err(Error::Unsupported(format!("VC-5 tag {t} is not supported"))),
        }
        Ok(())
    }

    /// The image the header describes, its wavelets made, or why it cannot be decoded.
    fn prepare(&mut self, w: usize, h: usize) -> Result<()> {
        if !self.wavelets.is_empty() {
            return Ok(());
        }
        let raw = (self.format, self.pattern, self.components) == (RAW_FORMAT, (2, 2), 1);
        if !raw || self.channels != CHANNELS {
            return Err(Error::Unsupported(
                "VC-5 tile is not a four-channel Bayer image".into(),
            ));
        }
        if (self.width, self.height) != (w, h) || !w.is_multiple_of(2) || !h.is_multiple_of(2) {
            return Err(format!(
                "VC-5 image of {}x{} does not fit its {w}x{h} tile",
                self.width, self.height
            )
            .into());
        }
        let (mut ww, mut wh) = (w / 2, h / 2);
        let mut levels: [Wavelet; WAVELETS] = Default::default();
        for level in &mut levels {
            (ww, wh) = (ww.div_ceil(2), wh.div_ceil(2));
            // The inverse filter reads three rows and three columns.
            if ww < 3 || wh < 3 {
                return Err("VC-5 image is too small for its wavelets".into());
            }
            *level = Wavelet {
                width: ww,
                height: wh,
                bands: Default::default(),
            };
        }
        self.wavelets = vec![levels; CHANNELS];
        self.decoded = vec![0; CHANNELS];
        self.book = Some(Codebook::new(&TABLE17).expect("Table 17 is well formed"));
        Ok(())
    }

    fn codeblock(&mut self, bits: &mut Bits, words: usize, w: usize, h: usize) -> Result<()> {
        self.prepare(w, h)?;
        let block = Block {
            channel: self.channel,
            subband: self.subband,
            precision: self.precision,
            quant: self.quant,
        };
        if block.channel >= CHANNELS || block.subband >= SUBBANDS {
            return Err("VC-5 codeblock is for a band the image does not have".into());
        }
        if let Some(later) = &mut self.later {
            let start = bits.at;
            if !bits.skip(words * 32) {
                return Err(fault(Fault::Short));
            }
            let end = bits.at;
            later.push(Later { block, start, end });
        } else {
            let band = self.band(&block, bits)?;
            self.keep(&block, band);
        }
        self.subband += 1;
        if self.subband == SUBBANDS {
            self.channel += 1;
            self.subband = 0;
        }
        Ok(())
    }

    /// Decode a band, dequantised, from the start of its codeblock.
    fn band(&self, block: &Block, bits: &mut Bits) -> Result<Vec<i16>> {
        let wavelet = &self.wavelets[block.channel][SUBBAND_WAVELET[block.subband]];
        let mut band = vec![0; wavelet.width * wavelet.height];
        if block.subband == 0 {
            if block.precision == 0 {
                return Err("VC-5 lowpass band has no precision".into());
            }
            vc5_lines::lowpass(bits, &mut band, block.precision).map_err(fault)?;
        } else {
            let book = self.book.as_ref().expect("made with the wavelets");
            let levels = std::array::from_fn(|i| dequantize(i as i16 - 255, block.quant));
            vc5_lines::highpass(bits, book, &levels, &mut band).map_err(fault)?;
        }
        Ok(band)
    }

    fn keep(&mut self, block: &Block, band: Vec<i16>) {
        let wavelet = &mut self.wavelets[block.channel][SUBBAND_WAVELET[block.subband]];
        wavelet.bands[SUBBAND_BAND[block.subband]] = band;
        self.decoded[block.channel] |= 1 << block.subband;
    }

    /// Invert each channel's wavelets and lay the four channels out as a Bayer mosaic.
    fn finish(self, w: usize, h: usize, red_first: bool) -> Result<Vec<u16>> {
        if self.decoded.iter().any(|&d| d != (1 << SUBBANDS) - 1) {
            return Err("VC-5 tile lacks some of its bands".into());
        }
        let descale = |level: usize| match self.prescale[level] {
            0 => Ok(false),
            2 => Ok(true),
            p => Err(Error::Unsupported(format!(
                "VC-5 prescale {p} is not supported"
            ))),
        };
        // The channels invert apart, in parallel, up to the last level; the first (in order) to
        // fail says why.
        let levels: Vec<Result<Wavelet>> = self
            .wavelets
            .into_par_iter()
            .map(|mut levels| {
                for level in (1..WAVELETS).rev() {
                    let out = (levels[level - 1].width, levels[level - 1].height);
                    let inverse = invert(&levels[level], out, descale(level)?)?;
                    levels[level - 1].bands[0] = inverse
                        .all()
                        .ok_or_else(|| Error::TooLarge("VC-5 image is too large".into()))?;
                }
                let [last, ..] = levels;
                Ok(last)
            })
            .collect();
        let levels = levels.into_iter().collect::<Result<Vec<_>>>()?;
        let descale = descale(0)?;
        let channels = levels
            .iter()
            .map(|level| invert(level, (w / 2, h / 2), descale))
            .collect::<Result<Vec<_>>>()?;
        let curve = curve(red_first);
        let mut out = vec![0u16; w * h];
        // The last level two rows of each channel at a time, while they are in the cache.
        out.par_chunks_mut(4 * w).enumerate().for_each_init(
            || (Vec::new(), vec![0i16; 4 * w]),
            |(lines, pairs), (r, out)| {
                for (channel, pair) in channels.iter().zip(pairs.chunks_exact_mut(w)) {
                    channel.pair(r, lines, pair);
                }
                for (y, rows) in out.chunks_exact_mut(2 * w).enumerate() {
                    let row = |c: usize| &pairs[c * w + y * w / 2..][..w / 2];
                    mosaic([0, 1, 2, 3].map(row), &curve, red_first, rows);
                }
            },
        );
        Ok(out)
    }
}

/// The SDK's `UncompandedValue` then the quantiser: the cubic curve its encoder companded
/// the coefficients with, undone.
fn dequantize(v: i16, quant: i32) -> i16 {
    let m = i64::from(v.unsigned_abs());
    let c = m as f64;
    let m = m + (c * c * c * 768.0 / (255.0 * 255.0 * 255.0)) as i64;
    let q = (i64::from(quant) * m).min(i64::from(i16::MAX) + 1);
    let q = if v < 0 { -q } else { q };
    q.clamp(i16::MIN.into(), i16::MAX.into()) as i16
}

/// The inverse of `wavelet`, `out` across and down.
fn invert(wavelet: &Wavelet, out: (usize, usize), descale: bool) -> Result<Inverse<'_>> {
    let bands = wavelet.bands.each_ref().map(|b| &b[..]);
    let size = (wavelet.width, wavelet.height);
    // `prepare` makes each level fit the one above.
    Inverse::new(bands, size, out, descale)
        .ok_or_else(|| "VC-5 wavelet levels do not fit each other".into())
}

/// The SDK's log curve, at the depth the DNG states.
fn curve(red_first: bool) -> [u16; 4096] {
    let shift = if red_first { 16 - 14 } else { 16 - 12 };
    std::array::from_fn(|i| {
        let v = (65535.0 * (113f64.powf(i as f64 / 4095.0) - 1.0) / 112.0) as f32;
        ((v as i32).min(65535) >> shift) as u16
    })
}

/// The SDK's `PackComponentsToRAW`: a row of each of the four channels (a green sum, red and
/// blue differences, a green difference) back to two rows of Bayer sites through its log curve.
fn mosaic(channels: [&[i16]; 4], curve: &[u16; 4096], red_first: bool, rows: &mut [u16]) {
    let level = |v: i32| curve[v.clamp(0, 4095) as usize];
    let (top, bottom) = rows.split_at_mut(rows.len() / 2);
    let sites = top
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(bottom.as_chunks_mut::<2>().0);
    let [gs, rg, bg, gd] = channels;
    for (((((top, bottom), &gs), &rg), &bg), &gd) in sites.zip(gs).zip(rg).zip(bg).zip(gd) {
        let gs = i32::from(gs);
        let [rg, bg, gd] = [rg, bg, gd].map(|c| i32::from(c) - 2048);
        let (r, b) = (level((rg << 1) + gs), level((bg << 1) + gs));
        let (g1, g2) = (level(gs + gd), level(gs - gd));
        (*top, *bottom) = if red_first {
            ([r, g1], [g2, b])
        } else {
            ([g1, b], [r, g2])
        };
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;
    use rstest::rstest;

    /// Bits written most significant first, as the decoder reads them.
    #[derive(Default)]
    pub(crate) struct Writer(Vec<bool>);

    impl Writer {
        fn put(&mut self, v: u32, n: u32) -> &mut Self {
            self.0.extend((0..n).rev().map(|i| v >> i & 1 == 1));
            self
        }
        fn segment(&mut self, tag: i16, value: u16) -> &mut Self {
            self.put(tag as u16 as u32, 16).put(value.into(), 16)
        }
        fn pad(&mut self) -> &mut Self {
            while !self.0.len().is_multiple_of(32) {
                self.0.push(false);
            }
            self
        }
        fn bytes(&self) -> Vec<u8> {
            self.0
                .chunks(8)
                .map(|b| b.iter().fold(0, |a, &bit| a << 1 | u8::from(bit)))
                .collect()
        }
    }

    /// The four channels of [`flat`]: a green sum, then red, blue and green differences
    /// about 2048. Even, so the descaled levels carry them through exactly.
    const COMPONENTS: [u32; 4] = [1000, 2148, 1848, 2098];
    pub(crate) const SIDE: usize = 48;

    /// A 48x48 stream whose lowpass bands hold four times each channel's value and whose
    /// highpass bands are zeros, written with a different codebook entry than `fill` says
    /// only when `fill` is given.
    pub(crate) fn flat(fill: impl Fn(&mut Writer, usize)) -> Vec<u8> {
        stream(fill, false)
    }

    /// [`flat`], its codeblocks stating their sizes if `sized`.
    fn stream(fill: impl Fn(&mut Writer, usize), sized: bool) -> Vec<u8> {
        let mut w = Writer::default();
        w.put(MAGIC, 32);
        for (tag, value) in [
            (CHANNEL_COUNT, 4),
            (IMAGE_WIDTH, SIDE as u16),
            (IMAGE_HEIGHT, SIDE as u16),
            (IMAGE_FORMAT, RAW_FORMAT),
            (PATTERN_WIDTH, 2),
            (PATTERN_HEIGHT, 2),
            (COMPONENTS_PER_SAMPLE, 1),
            (PRESCALE_SHIFT, 0x2800),
            (LOWPASS_PRECISION, 16),
        ] {
            w.segment(tag as i16, value);
        }
        // An optional small chunk, skipped.
        w.segment(-0x4004, 1).put(0xdead_beef, 32);
        let sizes = [12 * 12, 6 * 6, 3 * 3];
        for (c, &value) in COMPONENTS.iter().enumerate() {
            w.segment(CHANNEL_NUMBER as i16, c as u16);
            for subband in 0..SUBBANDS {
                w.segment(SUBBAND_NUMBER as i16, subband as u16);
                w.segment(QUANTIZATION as i16, 3);
                w.segment(LARGE_CODEBLOCK as i16, 0);
                let start = w.0.len();
                let n = sizes[SUBBAND_WAVELET[subband]];
                if subband == 0 {
                    for _ in 0..n {
                        w.put(4 * value, 16);
                    }
                } else {
                    fill(&mut w, n);
                }
                w.pad();
                if sized {
                    let words = (w.0.len() - start) / 32;
                    let bits = (0..16).rev().map(|i| words >> i & 1 == 1);
                    w.0.splice(start - 16..start, bits);
                }
            }
        }
        w.bytes()
    }

    /// Zeros one codeword apiece, then the band's end marker.
    pub(crate) fn zeros(w: &mut Writer, n: usize) {
        for _ in 0..n {
            w.put(0, 1);
        }
        w.put(0x0311_4ba3, 26);
    }

    fn level(v: u32, bits: u32) -> u16 {
        let v = (65535.0 * (113f64.powf(f64::from(v) / 4095.0) - 1.0) / 112.0) as f32;
        (v as u32 >> (16 - bits)) as u16
    }

    #[rstest]
    #[case::rggb(true, 14, [[1200, 1050], [950, 600]])]
    #[case::gbrg(false, 12, [[1050, 600], [1200, 950]])]
    fn a_flat_stream_decodes_to_its_four_colours_in_either_layout(
        #[case] red_first: bool,
        #[case] bits: u32,
        #[case] sites: [[u32; 2]; 2],
    ) {
        let out = decode(&flat(zeros), SIDE, SIDE, red_first).unwrap();
        assert_that!(out.len(), eq(SIDE * SIDE));
        for (y, row) in out.chunks(SIDE).enumerate() {
            for (x, &v) in row.iter().enumerate() {
                assert_that!(v, eq(level(sites[y % 2][x % 2], bits)), "at {x},{y}");
            }
        }
    }

    #[gtest]
    fn the_log_curve_spans_the_output_depth() {
        expect_that!(level(0, 14), eq(0));
        expect_that!(level(4095, 14), eq(16383));
        expect_that!(level(4095, 12), eq(4095));
    }

    #[gtest]
    fn every_codeword_in_table_17_reads_back_as_itself() {
        let book = Codebook::new(&TABLE17).unwrap();
        for &(size, code, count, value) in &TABLE17 {
            let mut w = Writer::default();
            w.put(code, size.into()).put(0b1010_1010, 8);
            let bytes = w.bytes();
            let mut bits = Bits::new(&bytes);
            expect_that!(book.rlv(&mut bits).unwrap(), eq((count, i32::from(value))));
            expect_that!(bits.at, eq(usize::from(size)), "codeword {code:#x}");
        }
    }

    /// A codeword for every value and sign now and then, the rest zeros, and an end marker.
    pub(crate) fn detail(w: &mut Writer, n: usize) {
        for i in 0..n {
            match TABLE17[i * 37 % 262] {
                (size, code, 1, value) if i % 3 == 0 => {
                    w.put(code, size.into());
                    if value != 0 {
                        w.put(i as u32 & 1, 1);
                    }
                }
                _ => {
                    w.put(0, 1);
                }
            }
        }
        w.put(0x0311_4ba3, 26);
    }

    #[gtest]
    fn bands_decoded_apart_are_those_decoded_in_turn() {
        let tile = stream(detail, true);
        let apart = on_every_core(&tile, SIDE, SIDE).unwrap();
        let in_turn = Stream::default().read(&tile, SIDE, SIDE).unwrap();
        for (a, b) in apart.wavelets.iter().zip(&in_turn.wavelets) {
            for (a, b) in a.iter().zip(b) {
                expect_that!(a.bands, eq(&b.bands));
            }
        }
        expect_that!(apart.decoded, eq(&in_turn.decoded));
        expect_that!(in_turn.wavelets[0][0].bands[1], contains(gt(&700)));
        // Sizes left out leave it to one pass.
        expect_true!(on_every_core(&stream(detail, false), SIDE, SIDE).is_none());
    }

    #[rstest]
    #[case::one(1, 3, 3)]
    #[case::negative(-2, 5, -10)]
    #[case::cubic(-255, 2, -2046)]
    #[case::saturates(255, 60, 32767)]
    fn coefficients_are_uncompanded_then_scaled(
        #[case] v: i16,
        #[case] quant: i32,
        #[case] want: i16,
    ) {
        assert_that!(dequantize(v, quant), eq(want));
    }

    proptest! {
        #[test]
        fn a_flat_lowpass_with_no_detail_stays_flat(a in -16384i32..16384, n in 3usize..40) {
            for r in 0..n {
                prop_assert_eq!(crate::codecs::vc5_wavelet::taps(a, a, a, 0, r, n), (a, a));
            }
        }
    }

    #[rstest]
    #[case::no_magic(vec![0; 64], "does not start")]
    #[case::cut_short(flat(zeros)[..600].to_vec(), "ends early")]
    #[case::no_end_marker(flat(|w, n| { for _ in 0..n { w.put(0, 1); } w.put(0x7, 3); }), "end marker")]
    #[case::run_too_long(flat(|w, _| { w.put(0x69, 7).put(0x69, 7).put(0x69, 7).put(0x69, 7); }), "passes the end")]
    fn broken_streams_are_refused(#[case] stream: Vec<u8>, #[case] why: &str) {
        let err = decode(&stream, SIDE, SIDE, true).err().unwrap();
        assert_that!(err.to_string(), contains_substring(why));
    }

    #[gtest]
    fn a_stream_for_another_size_or_with_component_transforms_is_refused() {
        let err = decode(&flat(zeros), SIDE, SIDE + 2, true).err().unwrap();
        expect_that!(err.to_string(), contains_substring("does not fit"));
        let mut w = Writer::default();
        w.put(MAGIC, 32).segment(0x4002, 0);
        let err = decode(&w.bytes(), SIDE, SIDE, true).err().unwrap();
        expect_that!(err.to_string(), contains_substring("component transforms"));
    }
}
