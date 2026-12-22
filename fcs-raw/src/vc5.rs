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

use crate::Result;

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

/// The codeword that closes every highpass band: no samples, special value 1.
const BAND_END: (u16, i32) = (0, 1);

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

/// Decode a GPR tile of `width` x `height` Bayer samples. `red_first` picks the SDK's two
/// layouts: RGGB at 14 bits, otherwise GBRG at 12, the depths its DNGs' white levels state.
pub(crate) fn decode(
    tile: &[u8],
    width: usize,
    height: usize,
    red_first: bool,
) -> Result<Vec<u16>> {
    let mut bits = Bits::new(tile);
    if bits.get(32)? != MAGIC {
        return Err("VC-5 tile does not start with its VC-5 tag".into());
    }
    let mut s = Stream::default();
    while s.channel < s.channels.max(1) {
        let (tag, value) = (bits.get(16)? as u16 as i16, bits.get(16)? as u16);
        s.segment(tag, value, &mut bits, width, height)?;
    }
    s.finish(width, height, red_first)
}

/// The bitstream as the SDK reads it: big-endian, most significant bit first, in 32-bit
/// words. Its segment alignment depends on where in the current word it stands.
struct Bits<'a> {
    bytes: &'a [u8],
    /// Bits consumed.
    at: usize,
}

impl<'a> Bits<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    /// The next 32 bits without consuming them, zeros past the end.
    fn peek32(&self) -> u32 {
        let byte = self.at / 8;
        let mut word = [0u8; 8];
        let tail = self.bytes.get(byte..).unwrap_or_default();
        let n = tail.len().min(8);
        word[..n].copy_from_slice(&tail[..n]);
        (u64::from_be_bytes(word) << (self.at % 8) >> 32) as u32
    }

    fn skip(&mut self, n: usize) -> Result<()> {
        self.at += n;
        if self.at > self.bytes.len() * 8 {
            return Err("VC-5 tile ends early".into());
        }
        Ok(())
    }

    fn get(&mut self, n: u32) -> Result<u32> {
        let v = if n == 0 { 0 } else { self.peek32() >> (32 - n) };
        self.skip(n as usize)?;
        Ok(v)
    }

    /// Bits left in the word the SDK has buffered.
    fn buffered(&self) -> usize {
        (32 - self.at % 32) % 32
    }

    /// The SDK's `AlignBitsWord`: drop the rest of a partly read word.
    fn align_word(&mut self) -> Result<()> {
        self.skip(self.buffered())
    }

    /// The SDK's `AlignBitsSegment`: to a byte, then whole bytes until the bytes buffered
    /// count to a multiple of four. Its encoder never leaves an odd number of bytes there.
    fn align_segment(&mut self) -> Result<()> {
        self.skip(self.buffered() % 8)?;
        let bytes = self.buffered() / 8;
        self.skip((4 - bytes) % 4 * 8)
    }
}

/// Table 17 as a lookup on the next 12 bits, with the longer codewords searched in order.
struct Codebook {
    /// (codeword bits, samples, magnitude) by the next 12 bits; 0 bits where no short
    /// codeword fits.
    short: Vec<(u8, u16, u8)>,
    long: Vec<(u8, u32, u16, u8)>,
}

impl Codebook {
    const SHORT: u8 = 12;

    fn new() -> Self {
        let mut short = vec![(0, 0, 0); 1 << Self::SHORT];
        let mut long = Vec::new();
        for &(size, code, count, value) in &TABLE17 {
            if size <= Self::SHORT {
                let spare = Self::SHORT - size;
                let first = (code << spare) as usize;
                // The table runs shortest first, and the SDK takes the first codeword that
                // matches, so an entry already filled stays.
                for e in &mut short[first..first + (1 << spare)] {
                    if e.0 == 0 {
                        *e = (size, count, value);
                    }
                }
            } else {
                long.push((size, code, count, value));
            }
        }
        Self { short, long }
    }

    /// The SDK's `GetRlv`: the samples a codeword covers and its unsigned value.
    fn rlv(&self, bits: &mut Bits) -> Result<(u16, i32)> {
        let next = bits.peek32();
        let (size, count, value) = self.short[(next >> (32 - Self::SHORT)) as usize];
        if size != 0 {
            bits.skip(size.into())?;
            return Ok((count, value.into()));
        }
        for &(size, code, count, value) in &self.long {
            if next >> (32 - size) == code {
                bits.skip(size.into())?;
                return Ok((count, value.into()));
            }
        }
        Err("VC-5 band holds a codeword outside its codebook".into())
    }

    /// The SDK's `GetRun`: a nonzero value is followed by its sign, 1 for negative.
    fn run(&self, bits: &mut Bits) -> Result<(u16, i32)> {
        let (count, value) = self.rlv(bits)?;
        if value != 0 && bits.get(1)? == 1 {
            return Ok((count, -value));
        }
        Ok((count, value))
    }
}

/// One level of a channel's wavelet tree: four bands of `width` x `height` coefficients.
#[derive(Clone, Default)]
struct Wavelet {
    width: usize,
    height: usize,
    bands: [Vec<i16>; 4],
    quant: [i32; 4],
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
}

impl Stream {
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
            t if t & LARGE_CODEBLOCK == LARGE_CODEBLOCK => self.codeblock(bits, w, h)?,
            t if COMPONENT_TRANSFORMS.contains(&t) => {
                return Err("VC-5 component transforms are not supported".into());
            }
            // A section: its segments follow as they would outside it.
            t if t & LARGE_CHUNK != 0 => {}
            t if t & SMALL_CHUNK != 0 => bits.skip(v * 32)?,
            _ if optional => {}
            t => return Err(format!("VC-5 tag {t} is not supported").into()),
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
            return Err("VC-5 tile is not a four-channel Bayer image".into());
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
                bands: std::array::from_fn(|_| vec![0; ww * wh]),
                quant: [1; 4],
            };
        }
        self.wavelets = vec![levels; CHANNELS];
        self.decoded = vec![0; CHANNELS];
        self.book = Some(Codebook::new());
        Ok(())
    }

    fn codeblock(&mut self, bits: &mut Bits, w: usize, h: usize) -> Result<()> {
        self.prepare(w, h)?;
        let (channel, subband) = (self.channel, self.subband);
        if channel >= CHANNELS || subband >= SUBBANDS {
            return Err("VC-5 codeblock is for a band the image does not have".into());
        }
        let book = self.book.as_ref().expect("made with the wavelets");
        let wavelet = &mut self.wavelets[channel][SUBBAND_WAVELET[subband]];
        let band = SUBBAND_BAND[subband];
        let data = &mut wavelet.bands[band];
        if subband == 0 {
            if self.precision == 0 {
                return Err("VC-5 lowpass band has no precision".into());
            }
            for v in data.iter_mut() {
                *v = bits.get(self.precision)? as u16 as i16;
            }
            bits.align_segment()?;
        } else {
            bits.align_segment()?;
            let mut filled = 0;
            while filled < data.len() {
                let (count, value) = book.run(bits)?;
                let end = filled + usize::from(count);
                data.get_mut(filled..end)
                    .ok_or("VC-5 run passes the end of its band")?
                    .fill(value as i16);
                filled = end;
            }
            let (count, value) = book.rlv(bits)?;
            if count != BAND_END.0 && value != BAND_END.1 {
                return Err("VC-5 band does not end with its end marker".into());
            }
            bits.align_word()?;
            bits.align_segment()?;
            wavelet.quant[band] = self.quant;
        }
        self.decoded[channel] |= 1 << subband;
        self.subband += 1;
        if self.subband == SUBBANDS {
            self.channel += 1;
            self.subband = 0;
        }
        Ok(())
    }

    /// Invert each channel's wavelets and lay the four channels out as a Bayer mosaic.
    fn finish(self, w: usize, h: usize, red_first: bool) -> Result<Vec<u16>> {
        if self.decoded.iter().any(|&d| d != (1 << SUBBANDS) - 1) {
            return Err("VC-5 tile lacks some of its bands".into());
        }
        let descale = |level: usize| match self.prescale[level] {
            0 => Ok(false),
            2 => Ok(true),
            p => Err(format!("VC-5 prescale {p} is not supported")),
        };
        let (cw, ch) = (w / 2, h / 2);
        let mut components = Vec::with_capacity(CHANNELS);
        for mut levels in self.wavelets {
            for level in (1..WAVELETS).rev() {
                let (ow, oh) = (levels[level - 1].width, levels[level - 1].height);
                levels[level - 1].bands[0] = invert(&levels[level], ow, oh, descale(level)?);
            }
            components.push(invert(&levels[0], cw, ch, descale(0)?));
        }
        Ok(mosaic(&components, cw, ch, red_first))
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

/// The even and odd outputs of the inverse three-tap filter at `r` of `n` lowpass values,
/// before the final halving: special formulas at the two ends.
fn taps(l: impl Fn(usize) -> i32, high: i32, r: usize, n: usize) -> (i32, i32) {
    if r == 0 {
        let (a, b, c) = (l(0), l(1), l(2));
        (
            ((11 * a - 4 * b + c + 4) >> 3) + high,
            ((5 * a + 4 * b - c + 4) >> 3) - high,
        )
    } else if r == n - 1 {
        let (a, b, c) = (l(r), l(r - 1), l(r - 2));
        (
            ((5 * a + 4 * b - c + 4) >> 3) + high,
            ((11 * a - 4 * b + c + 4) >> 3) - high,
        )
    } else {
        let (p, m, x) = (l(r - 1), l(r), l(r + 1));
        (((p - x + 4) >> 3) + m + high, ((x - p + 4) >> 3) + m - high)
    }
}

fn clamp_pixel(v: i32) -> i16 {
    v.clamp(i16::MIN.into(), i16::MAX.into()) as i16
}

/// The SDK's `InvertSpatialQuant16s` (or its `Descale` twin): the highpass bands
/// dequantised, then the vertical inverse, then the horizontal into `ow` x `oh`.
fn invert(wavelet: &Wavelet, ow: usize, oh: usize, descale: bool) -> Vec<i16> {
    let (w, h) = (wavelet.width, wavelet.height);
    let [ll, lh, hl, hh] = &wavelet.bands;
    let dq = |band: &[i16], q: i32| -> Vec<i32> {
        band.iter().map(|&v| dequantize(v, q).into()).collect()
    };
    let (lh, hl, hh) = (
        dq(lh, wavelet.quant[1]),
        dq(hl, wavelet.quant[2]),
        dq(hh, wavelet.quant[3]),
    );
    let mut out = vec![0i16; ow * oh];
    let mut rows = [vec![0i32; w], vec![0i32; w], vec![0i32; w], vec![0i32; w]];
    for r in 0..h {
        for c in 0..w {
            let (even, odd) = taps(|k| ll[k * w + c].into(), hl[r * w + c], r, h);
            rows[0][c] = clamp_pixel(even >> 1).into();
            rows[1][c] = clamp_pixel(odd >> 1).into();
            let (even, odd) = taps(|k| lh[k * w + c], hh[r * w + c], r, h);
            rows[2][c] = clamp_pixel(even >> 1).into();
            rows[3][c] = clamp_pixel(odd >> 1).into();
        }
        for (half, y) in [(0, 2 * r), (1, 2 * r + 1)] {
            if y >= oh {
                continue;
            }
            let (low, high) = (&rows[half], &rows[half + 2]);
            let line = &mut out[y * ow..(y + 1) * ow];
            for c in 0..w {
                let (even, odd) = taps(|k| low[k], high[c], c, w);
                let finish = |v: i32| {
                    if descale {
                        clamp_pixel(v << 1)
                    } else {
                        (v >> 1).clamp(0, 16383) as i16
                    }
                };
                line[2 * c] = finish(even);
                if 2 * c + 1 < ow {
                    line[2 * c + 1] = finish(odd);
                }
            }
        }
    }
    out
}

/// The SDK's `PackComponentsToRAW`: the four channels (a green sum, red and blue
/// differences, a green difference) back to Bayer sites through its log curve.
fn mosaic(components: &[Vec<i16>], cw: usize, ch: usize, red_first: bool) -> Vec<u16> {
    let shift = if red_first { 16 - 14 } else { 16 - 12 };
    let curve: Vec<u16> = (0..4096)
        .map(|i| {
            let v = (65535.0 * (113f64.powf(f64::from(i) / 4095.0) - 1.0) / 112.0) as f32;
            ((v as i32).min(65535) >> shift) as u16
        })
        .collect();
    let level = |v: i32| curve[v.clamp(0, 4095) as usize];
    let w = 2 * cw;
    let mut out = vec![0u16; w * 2 * ch];
    for y in 0..ch {
        for x in 0..cw {
            let i = y * cw + x;
            let gs = i32::from(components[0][i]);
            let [rg, bg, gd] = [1, 2, 3].map(|c| i32::from(components[c][i]) - 2048);
            let (r, b) = (level((rg << 1) + gs), level((bg << 1) + gs));
            let (g1, g2) = (level(gs + gd), level(gs - gd));
            let (top, bottom) = if red_first {
                ([r, g1], [g2, b])
            } else {
                ([g1, b], [r, g2])
            };
            let at = 2 * y * w + 2 * x;
            out[at..at + 2].copy_from_slice(&top);
            out[at + w..at + w + 2].copy_from_slice(&bottom);
        }
    }
    out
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
                let n = sizes[SUBBAND_WAVELET[subband]];
                if subband == 0 {
                    for _ in 0..n {
                        w.put(4 * value, 16);
                    }
                } else {
                    fill(&mut w, n);
                }
                w.pad();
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
        let book = Codebook::new();
        for &(size, code, count, value) in &TABLE17 {
            let mut w = Writer::default();
            w.put(code, size.into()).put(0b1010_1010, 8);
            let bytes = w.bytes();
            let mut bits = Bits::new(&bytes);
            expect_that!(book.rlv(&mut bits).unwrap(), eq((count, i32::from(value))));
            expect_that!(bits.at, eq(usize::from(size)), "codeword {code:#x}");
        }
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
                prop_assert_eq!(taps(|_| a, 0, r, n), (a, a));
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
