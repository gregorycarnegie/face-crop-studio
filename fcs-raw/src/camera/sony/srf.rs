// Ported from FlashRaw (<https://github.com/ybouane/flashraw>, crates/flashraw-formats/src/sony/
// crypt.rs and camera/sony/srf.rs at b589404090c992b051dc314d5cbe638a2c177187), under its MIT licence (it is
// MIT OR Apache-2.0). FlashRaw states no provenance for this cipher; see the README. The
// generator's recurrence was also found here independently, by black-box known-plaintext
// analysis. Modified for fcs-raw (2026): its error type, a plain stream, our own black level
// and development, and tests.
//
// MIT License
//
// Copyright (c) 2026 Yassine Bouanane and FlashRaw contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//! Sony's SRF (the DSC-F828): a TIFF whose IFD0 gives the size but not where the samples
//! are. They sit at a fixed offset, XORed with a key stream: a lagged generator over 32-bit
//! words (`x[i] = x[i - 127] ^ x[i - 63]`) seeded from a key by a linear congruential
//! sequence. A byte at a fixed offset picks a master key, which decrypts a short header that
//! holds the samples' key. The filter is red, green, blue and emerald.

use crate::camera::Image;
use crate::develop::cmyg;
use crate::{Error, Result};

/// Where the key material lies (absolute offsets).
const KEY_POINTER: usize = 200_896;
const HEADER: usize = 164_600;
const HEADER_LEN: usize = 40;
/// Bytes of the decrypted header that form the little-endian sample key.
const DATA_KEY_AT: usize = 22;
/// The first sample, two 14-bit samples to a big-endian word.
const DATA: usize = 862_144;
/// Measured: the F828 clips at 0x3ff0.
const WHITE: f32 = 16368.0;
/// A decrypted sample this high is implausible: a wrong key or damage.
const SAMPLE_LIMIT: u16 = 0x4000;
/// The visible columns, and the optical black at the right (the last 17 columns hold junk).
const VISIBLE: (u32, u32) = (6, 3287);
const BLACK_COLUMNS: std::ops::Range<usize> = 3293..3343;
/// The filter from the corner, row by row: emerald, red, blue, green.
const FILTER: [usize; 4] = [3, 0, 2, 1];

/// True for the cameras stored as SRF.
pub(crate) fn is_srf(model: &str) -> bool {
    model == "DSC-F828"
}

/// The generator's first 127 words for `key`.
fn seed(key: u32) -> [u32; 127] {
    let mut x = [0u32; 127];
    let mut k = key;
    for w in x.iter_mut().take(4) {
        k = k.wrapping_mul(48_828_125).wrapping_add(1);
        *w = k;
    }
    x[3] = (x[3] << 1) | ((x[0] ^ x[2]) >> 31);
    for p in 4..127 {
        x[p] = ((x[p - 4] ^ x[p - 2]) << 1) | ((x[p - 3] ^ x[p - 1]) >> 31);
    }
    x
}

/// The first `n` stream words for `key`: the generator's words from the 128th on.
fn keystream(key: u32, n: usize) -> Vec<u32> {
    let mut x = seed(key).to_vec();
    x.reserve(n);
    for i in 127..127 + n {
        x.push(x[i - 127] ^ x[i - 63]);
    }
    x.split_off(127)
}

/// XOR the stream for `key` into `data`, a big-endian word per whole 4-byte group.
fn decrypt(data: &mut [u8], key: u32) {
    let stream = keystream(key, data.len() / 4);
    for (g, k) in data.as_chunks_mut::<4>().0.iter_mut().zip(stream) {
        *g = (u32::from_be_bytes(*g) ^ k).to_be_bytes();
    }
}

/// The samples' key.
fn data_key(bytes: &[u8]) -> Option<u32> {
    let pointer = usize::from(*bytes.get(KEY_POINTER)?);
    let at = KEY_POINTER + 4 * pointer;
    let master = u32::from_be_bytes(bytes.get(at..at + 4)?.try_into().ok()?);
    let mut header: [u8; HEADER_LEN] = bytes.get(HEADER..HEADER + HEADER_LEN)?.try_into().ok()?;
    decrypt(&mut header, master);
    Some(u32::from_le_bytes(
        header[DATA_KEY_AT..DATA_KEY_AT + 4].try_into().ok()?,
    ))
}

/// The `w` x `h` image of an SRF file, developed to three samples a pixel.
pub(crate) fn image(bytes: &[u8], w: usize, h: usize, max_pixels: usize) -> Result<Image> {
    if w <= BLACK_COLUMNS.end || !w.is_multiple_of(2) || h == 0 || w.saturating_mul(h) > max_pixels
    {
        return Err(format!("SONY SRF has unsupported size {w}x{h}").into());
    }
    let key = data_key(bytes).ok_or("SONY SRF key lies outside the file")?;
    let mut words = bytes
        .get(DATA..DATA + w * h * 2)
        .ok_or("SONY SRF samples run past the end of the file")?
        .to_vec();
    decrypt(&mut words, key);
    let data: Vec<u16> = words
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| u16::from_be_bytes(b))
        .collect();
    if data.iter().filter(|&&v| v >= SAMPLE_LIMIT).count() > data.len() / 16 {
        return Err(Error::from(
            "SONY SRF samples do not decrypt (wrong key or damage)",
        ));
    }
    let (sum, n) = (0..h)
        .step_by(2)
        .flat_map(|y| BLACK_COLUMNS.map(move |x| y * w + x))
        .fold((0u64, 0u64), |(s, n), i| (s + u64::from(data[i]), n + 1));
    let black = sum as f32 / n as f32;
    let full = (0, 0, w as u32, h as u32);
    let image = Image {
        width: w,
        height: h,
        data,
        cfa: None,
        hint: None,
        area: full,
        crop: (VISIBLE.0, 0, VISIBLE.1.min(w as u32 - VISIBLE.0), h as u32),
        black: Some([black; 4]),
        white: Some(WHITE),
    };
    Ok(cmyg::emerald(image, FILTER))
}

#[cfg(test)]
/// The samples, keys and header of an SRF of `w` x `h` `samples` with the keys where the camera puts them.
pub(crate) fn test_file(w: usize, h: usize, samples: &[u16], key: u32) -> Vec<u8> {
    let mut bytes = vec![0u8; DATA + w * h * 2];
    let (pointer, master) = (5u8, 0x0bad_cafe_u32);
    bytes[KEY_POINTER] = pointer;
    let at = KEY_POINTER + 4 * usize::from(pointer);
    bytes[at..at + 4].copy_from_slice(&master.to_be_bytes());
    let mut header = [0u8; HEADER_LEN];
    header[DATA_KEY_AT..DATA_KEY_AT + 4].copy_from_slice(&key.to_le_bytes());
    decrypt(&mut header, master);
    bytes[HEADER..HEADER + HEADER_LEN].copy_from_slice(&header);
    let mut data: Vec<u8> = samples.iter().flat_map(|v| v.to_be_bytes()).collect();
    decrypt(&mut data, key);
    bytes[DATA..].copy_from_slice(&data);
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn the_stream_follows_its_recurrence_from_the_seed() {
        let x = seed(0x1234_5678);
        let ks = keystream(0x1234_5678, 300);
        // Stream word n is generator word 127 + n.
        expect_that!(ks[0], eq(x[0] ^ x[64]));
        expect_that!(ks[62], eq(x[62] ^ x[126]));
        expect_that!(ks[63], eq(x[63] ^ ks[0]));
        for m in 127..300 {
            expect_that!(ks[m], eq(ks[m - 127] ^ ks[m - 63]));
        }
    }

    #[gtest]
    fn decryption_undoes_itself_and_leaves_a_partial_word() {
        let plain: Vec<u8> = (0..1003u32).map(|i| (i * 7 + 3) as u8).collect();
        let mut d = plain.clone();
        decrypt(&mut d, 0xdead_beef);
        expect_that!(d[..1000], not(eq(&plain[..1000])));
        expect_that!(d[1000..], eq(&plain[1000..]));
        decrypt(&mut d, 0xdead_beef);
        expect_that!(d, eq(&plain));
    }

    #[gtest]
    fn samples_decrypt_under_the_header_s_key_and_develop() {
        let (w, h) = (3400, 4);
        // Emerald, red / blue, green, over a black of 500 in the masked columns.
        let level = [800u16, 2500, 1200, 3000];
        let samples: Vec<u16> = (0..w * h)
            .map(|i| match i % w {
                x if BLACK_COLUMNS.contains(&x) => 500,
                x => level[i / w % 2 * 2 + x % 2],
            })
            .collect();
        let image = image(&test_file(w, h, &samples, 0x1357_9bdf), w, h, 1 << 24).unwrap();
        expect_that!(image.crop, eq((6, 0, 3287, 4)));
        expect_that!(image.white, some(eq(256.0 + WHITE - 500.0)));
        // Red 2000, green (2500 + 300) / 2, blue 700, over the pedestal.
        let p = &image.data[(w + 10) * 3..][..3];
        expect_that!(p, eq(&[2256, 1656, 956]));
    }

    #[gtest]
    fn a_wrong_key_or_a_short_file_is_refused() {
        let (w, h) = (3400, 2);
        let mut bytes = test_file(w, h, &vec![1000; w * h], 7);
        // Another sample key in the header: the samples decrypt to noise.
        bytes[HEADER + DATA_KEY_AT] ^= 1;
        expect_true!(image(&bytes, w, h, 1 << 24).is_err());
        let bytes = test_file(w, h, &vec![1000; w * h], 7);
        expect_true!(image(&bytes[..bytes.len() - 1], w, h, 1 << 24).is_err());
        expect_true!(image(&bytes, 3000, h, 1 << 24).is_err());
    }
}
