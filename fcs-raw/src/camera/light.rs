//! Light's L16 (LRI files), worked out from a sample file alone. The file is a run of
//! blocks, each a 32-byte header ("LELR", the block's length as a little-endian u64, then
//! the offset and length of a protobuf message within it), the camera modules' sensor
//! data and the message. A message's field 12 describes one module; its field 9 says where
//! that module's mosaic lies: size (2: width 1, height 2), format (3), row stride in bytes
//! (4) and offset from the block's start (5). The L16 fires ten of its sixteen modules, each
//! 4160x3120 at 10 bits (format 7, packed least significant first); fcs-raw returns the
//! first, as the camera's own fusion of all ten is not something it reproduces. Another
//! block's field 16 characterises the sensor: its field 2 holds black (1) and white (2)
//! levels as 32-bit floats.
//! Another holds each module's colour calibrations under three illuminants; the module
//! returned takes its daylight one and the shot's white balance gains.
//!
//! The colour is experimental, checked by eye on one photo with no reference rendering.
//! Two readings are inferences: that the daylight illuminant is D65 (its matrix fits D65
//! best of the CIE daylights, to 3%), and the filter order, which no tag states. The order
//! is guessed from the samples (GRBG on the sample); the camera's gains balancing that
//! guess's sky supports it but does not establish it.

use crate::camera::{self, Image, Packing};
use crate::{Error, Raw, Result};

const MAGIC: &[u8] = b"LELR";

/// True for a Light LRI file.
pub(crate) fn is_lri(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC)
}

/// The first module's mosaic, refusing more than `max_pixels`.
pub(crate) fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let mut blocks = Vec::new();
    let mut at = 0;
    while let Some(header) = bytes.get(at..at + 32).filter(|h| h.starts_with(MAGIC)) {
        let word = |i: usize, n: usize| {
            header[i..i + n].iter().rev().fold(0usize, |v, &b| {
                v.saturating_mul(256).saturating_add(usize::from(b))
            })
        };
        let (len, message_at, message_len) = (word(4, 8), word(12, 8), word(20, 4));
        let block = bytes
            .get(at..at.saturating_add(len))
            .filter(|_| len >= 32)
            .ok_or("Light LRI block runs past the end of the file")?;
        let message = block
            .get(message_at..message_at.saturating_add(message_len))
            .unwrap_or_default();
        blocks.push((block, message));
        at += len;
    }
    let levels = blocks.iter().find_map(|(_, message)| {
        let levels = message_of(message_of(message, 16)?, 2)?;
        Some((float(levels, 1)?, float(levels, 2)?))
    });
    let (block, id, sensor) = blocks
        .iter()
        .find_map(|&(block, message)| {
            messages(message, 12)
                .find_map(|module| Some((block, int(module, 2), message_of(module, 9)?)))
        })
        .ok_or("Light LRI file holds no sensor image")?;
    let mut raw = module(block, sensor, levels, max_pixels)?;
    // Each module's calibrations are a field 13 of one message: the module's id (1) and, in a
    // field 2, an illuminant (1; 2 for daylight, 0 for tungsten), the neutral's red and blue
    // (4, 5) and XYZ to camera (3, nine floats). Daylight's matches D65 best: its matrix takes
    // D65 to within 3% of its neutral, D55 and D75 further.
    let daylight = blocks.iter().find_map(|(_, message)| {
        messages(message, 13)
            .filter(|c| id.is_some() && int(c, 1) == id)
            .flat_map(|c| messages(c, 2))
            .find(|c| int(c, 1) == Some(2))
    });
    if let Some(c) = daylight
        && let Some(m) = message_of(c, 3).and_then(|m| {
            let v: Vec<f32> = (1..=9).map_while(|n| float(m, n)).collect();
            (v.len() == 9 && v.iter().all(|x| x.is_finite()))
                .then(|| [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]])
        })
    {
        raw.xyz_to_cam = Some(m);
        // The shot's gains (field 15: red, two greens, blue), else daylight's neutral.
        let gains = blocks.iter().find_map(|(_, message)| {
            let g = message_of(message, 15)?;
            Some([float(g, 1)?, float(g, 2)?, float(g, 4)?])
        });
        raw.neutral = match (gains, float(c, 4), float(c, 5)) {
            (Some(g), _, _) if g.iter().all(|&g| g > 0.0 && g.is_finite()) => g.map(|g| g.recip()),
            (_, Some(r), Some(b)) if [r, b].iter().all(|&v| v > 0.0 && v.is_finite()) => {
                [r, 1.0, b]
            }
            _ => [1.0; 3],
        };
    }
    Ok(raw)
}

/// A module's mosaic from its sensor description, `block` being where its offset counts from,
/// at the sensor's black and white `levels` when the file gives them.
fn module(
    block: &[u8],
    sensor: &[u8],
    levels: Option<(f32, f32)>,
    max_pixels: usize,
) -> Result<Raw> {
    let bad = || "Light LRI sensor description is malformed";
    let size = message_of(sensor, 2).ok_or_else(bad)?;
    let field = |m, n| int(m, n).map(|v| v as usize).ok_or_else(bad);
    let (w, h) = (field(size, 1)?, field(size, 2)?);
    let (format, stride, offset) = (field(sensor, 3)?, field(sensor, 4)?, field(sensor, 5)?);
    if format != 7 {
        return Err(Error::Unsupported(format!(
            "Light LRI sensor format {format} is not supported"
        )));
    }
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(Error::size("Light LRI module", w, h, max_pixels));
    }
    let data = block
        .get(offset..)
        .ok_or("Light LRI module lies outside its block")?;
    let samples = camera::unpack_as(data, w, h, 10, Packing::Lsb, stride, "Light")?;
    let image = Image {
        width: w,
        height: h,
        data: samples,
        cfa: None,
        hint: None,
        area: (0, 0, w as u32, h as u32),
        crop: (0, 0, w as u32, h as u32),
        black: levels.map(|(black, _)| [black; 4]),
        white: Some(levels.map_or(1023.0, |(_, white)| white)),
    };
    Ok(camera::finish(image, &[], 1))
}

/// A protobuf field's value: a varint, a length-delimited field's bytes, a 32-bit float or
/// something 64 bits wide.
#[derive(Clone, Copy)]
enum Value<'a> {
    Int(u64),
    Bytes(&'a [u8]),
    Float(f32),
    Fixed64,
}

/// The fields of a protobuf message in order, stopping at anything malformed.
fn fields(message: &[u8]) -> impl Iterator<Item = (u64, Value<'_>)> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let key = varint(message, &mut at)?;
        let value = match key & 7 {
            0 => Value::Int(varint(message, &mut at)?),
            1 => {
                message.get(at..at + 8)?;
                at += 8;
                Value::Fixed64
            }
            5 => {
                let word = message.get(at..at + 4)?;
                at += 4;
                Value::Float(f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            }
            2 => {
                let n = usize::try_from(varint(message, &mut at)?).ok()?;
                let bytes = message.get(at..at.checked_add(n)?)?;
                at += n;
                Value::Bytes(bytes)
            }
            _ => return None,
        };
        Some((key >> 3, value))
    })
}

fn varint(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let b = *bytes.get(*at)?;
        *at += 1;
        v |= u64::from(b & 0x7f) << shift;
        if b < 0x80 {
            return Some(v);
        }
    }
    None
}

/// Every length-delimited field `number` of `message`.
fn messages(message: &[u8], number: u64) -> impl Iterator<Item = &[u8]> {
    fields(message).filter_map(move |(n, v)| match v {
        Value::Bytes(b) if n == number => Some(b),
        _ => None,
    })
}

fn message_of(message: &[u8], number: u64) -> Option<&[u8]> {
    messages(message, number).next()
}

fn float(message: &[u8], number: u64) -> Option<f32> {
    fields(message).find_map(|(n, v)| match v {
        Value::Float(f) if n == number => Some(f),
        _ => None,
    })
}

fn int(message: &[u8], number: u64) -> Option<u64> {
    fields(message).find_map(|(n, v)| match v {
        Value::Int(i) if n == number => Some(i),
        _ => None,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    pub(crate) fn fuzz_seeds() -> Vec<(&'static str, Vec<u8>)> {
        let samples: Vec<u16> = (0..32).map(|i| (i * 37 % 1024) as u16).collect();
        vec![("light.lri", lri(8, 4, &samples))]
    }

    use super::*;
    use googletest::prelude::*;

    fn varint_bytes(mut v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return out;
            }
            out.push(b | 0x80);
        }
    }

    fn int_field(n: u64, v: u64) -> Vec<u8> {
        [varint_bytes(n << 3), varint_bytes(v)].concat()
    }

    fn bytes_field(n: u64, b: &[u8]) -> Vec<u8> {
        [
            varint_bytes(n << 3 | 2),
            varint_bytes(b.len() as u64),
            b.to_vec(),
        ]
        .concat()
    }

    /// An LRI of one empty block, then a block holding a `w`x`h` module of `samples`.
    fn lri(w: usize, h: usize, samples: &[u16]) -> Vec<u8> {
        let mut data = vec![0u8; (w * h * 10).div_ceil(8)];
        for (i, &s) in samples.iter().enumerate() {
            for b in 0..10 {
                if s >> b & 1 == 1 {
                    let bit = i * 10 + b;
                    data[bit / 8] |= 1 << (bit % 8);
                }
            }
        }
        let size = [int_field(1, w as u64), int_field(2, h as u64)].concat();
        let sensor = [
            bytes_field(2, &size),
            int_field(3, 7),
            int_field(4, (w * 10 / 8) as u64),
            int_field(5, 32),
        ]
        .concat();
        // A fixed-width field and a module without sensor data come first.
        let message = [
            vec![0x0d, 1, 2, 3, 4],
            bytes_field(12, &int_field(2, 5)),
            bytes_field(12, &[int_field(2, 0), bytes_field(9, &sensor)].concat()),
        ]
        .concat();
        let block = |data: &[u8], message: &[u8]| {
            let len = 32 + data.len() + message.len();
            let mut out = MAGIC.to_vec();
            out.extend((len as u64).to_le_bytes());
            out.extend(((32 + data.len()) as u64).to_le_bytes());
            out.extend((message.len() as u32).to_le_bytes());
            out.resize(32, 0);
            out.extend(data);
            out.extend(message);
            out
        };
        // The sensor's levels, black 42 and white 1000, in a block of their own.
        let float = |n: u64, v: f32| [varint_bytes(n << 3 | 5), v.to_le_bytes().to_vec()].concat();
        let levels = bytes_field(2, &[float(1, 42.0), float(2, 1000.0)].concat());
        let levels = bytes_field(16, &[int_field(1, 2), levels].concat());
        [block(&[], &[]), block(&data, &message), block(&[], &levels)].concat()
    }

    #[gtest]
    fn the_first_module_with_sensor_data_is_unpacked() {
        let (w, h) = (8, 4);
        let samples: Vec<u16> = (0..w * h).map(|i| (i * 37 % 1024) as u16).collect();
        let file = lri(w, h, &samples);
        expect_that!(is_lri(&file), eq(true));
        let raw = decode_within(&file, 1 << 20).unwrap();
        expect_that!((raw.width, raw.height, raw.cpp), eq((w, h, 1)));
        expect_that!(raw.data, eq(&samples));
        expect_that!(raw.white, eq([1000.0; 3]));
        expect_that!(raw.black.levels, eq(&[42.0; 4]));
    }

    /// A block appended to an LRI file, holding `message`.
    fn with_block(mut file: Vec<u8>, message: &[u8]) -> Vec<u8> {
        file.extend(MAGIC);
        file.extend(((32 + message.len()) as u64).to_le_bytes());
        file.extend(32u64.to_le_bytes());
        file.extend((message.len() as u32).to_le_bytes());
        file.resize(file.len() + 8, 0);
        file.extend(message);
        file
    }

    #[gtest]
    fn the_module_takes_its_own_daylight_calibration_and_the_shots_gains() {
        let float = |n: u64, v: f32| [varint_bytes(n << 3 | 5), v.to_le_bytes().to_vec()].concat();
        let matrix =
            |base: f32| -> Vec<u8> { (1..=9).flat_map(|n| float(n, base + n as f32)).collect() };
        // Module `id` under `illuminant`, its neutral's red and blue, and XYZ to camera.
        let calibration = |id: u64, illuminant: u64, base: f32| {
            let c = [
                int_field(1, illuminant),
                bytes_field(3, &matrix(base)),
                float(4, 0.5),
                float(5, 0.7),
            ]
            .concat();
            bytes_field(13, &[int_field(1, id), bytes_field(2, &c)].concat())
        };
        let colours = [
            calibration(5, 2, 10.0),
            calibration(0, 0, 20.0),
            calibration(0, 2, 30.0),
        ]
        .concat();
        let file = with_block(lri(8, 4, &[1; 32]), &colours);
        let raw = decode_within(&file, 1 << 20).unwrap();
        expect_that!(
            raw.xyz_to_cam,
            some(eq([
                [31.0, 32.0, 33.0],
                [34.0, 35.0, 36.0],
                [37.0, 38.0, 39.0]
            ]))
        );
        expect_that!(raw.neutral, eq([0.5, 1.0, 0.7]));
        let gains = bytes_field(
            15,
            &[float(1, 2.0), float(2, 1.0), float(3, 1.0), float(4, 4.0)].concat(),
        );
        let raw = decode_within(&with_block(file, &gains), 1 << 20).unwrap();
        expect_that!(raw.neutral, eq([0.5, 1.0, 0.25]));
        // Without calibrations there is no matrix.
        expect_that!(
            decode_within(&lri(8, 4, &[1; 32]), 1 << 20)
                .unwrap()
                .xyz_to_cam,
            none()
        );
    }

    #[gtest]
    fn damaged_or_empty_files_are_refused() {
        let file = lri(8, 4, &[1; 32]);
        expect_true!(decode_within(&file, 31).is_err());
        expect_true!(decode_within(&file[..file.len() - 1], 1 << 20).is_err());
        // Without the levels' block, black is 0 and white the 10-bit top.
        let cut = file.len() - 32 - 17;
        let raw = decode_within(&file[..cut], 1 << 20).unwrap();
        expect_that!(raw.white, eq([1023.0; 3]));
        expect_that!(raw.black.levels, eq(&[0.0; 4]));
        expect_true!(decode_within(&file[..40], 1 << 20).is_err());
        let mut other = file.clone();
        let at = other.windows(2).rposition(|w| w == [3 << 3, 7]).unwrap();
        other[at + 1] = 6;
        expect_that!(
            decode_within(&other, 1 << 20).unwrap_err().to_string(),
            contains_substring("format 6")
        );
    }
}
