//! Metadata loading and injection helpers.

use crate::config::{MetadataMode, MetadataSettings};

use anyhow::Result;
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use crc32fast::Hasher as Crc32;
use log::warn;
use serde_json::{Map as JsonMap, Number as JsonNumber, Value as JsonValue};
use std::{fs, path::Path};

use super::types::{MetadataContext, NamedFace};

pub(super) fn load_png_exif_chunks(source: Option<&Path>) -> Vec<Vec<u8>> {
    let Some(path) = source else {
        return Vec::new();
    };
    if path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("png"))
        != Some(true)
    {
        return Vec::new();
    }

    let Ok(bytes) = fs::read(path) else {
        warn!("Failed to read source PNG metadata from {}", path.display());
        return Vec::new();
    };
    super::exif::png_exif_chunks(&bytes)
}

pub(super) fn load_jpeg_exif(source: Option<&Path>) -> Option<Vec<u8>> {
    let path = source?;
    if path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| matches!(ext.to_ascii_lowercase().as_str(), "jpg" | "jpeg"))
        != Some(true)
    {
        return None;
    }

    let bytes = fs::read(path).ok()?;
    super::exif::jpeg_exif(&bytes)
}

pub(super) fn inject_png_metadata(
    encoded: Vec<u8>,
    exif_chunks: &[Vec<u8>],
    custom_json: Option<&str>,
) -> Vec<u8> {
    if exif_chunks.is_empty() && custom_json.is_none() {
        return encoded;
    }
    // New chunks go straight after IHDR: signature (8), then IHDR's length, type, data and CRC.
    let Some(ihdr_len) = encoded
        .get(8..12)
        .map(|b| u32::from_be_bytes(b.try_into().unwrap()) as usize)
    else {
        return encoded;
    };
    let Some((_, _, ihdr_end)) = super::ranges::span(8, 8, ihdr_len, 4, encoded.len()) else {
        return encoded;
    };

    let mut inserted = exif_chunks.concat();
    if let Some(chunk) = custom_json.and_then(|json| build_png_text_chunk("IronCropper", json)) {
        inserted.extend_from_slice(&chunk);
    }
    let mut output = encoded;
    output.splice(ihdr_end..ihdr_end, inserted);
    output
}

pub(super) fn build_png_text_chunk(keyword: &str, value: &str) -> Option<Vec<u8>> {
    if keyword.is_empty() || keyword.len() > 79 {
        warn!("PNG text keyword '{keyword}' is invalid; skipping");
        return None;
    }
    if !keyword
        .chars()
        .all(|c| c.is_ascii() && c != '\0' && c != '\n' && c != '\r')
    {
        warn!("PNG text keyword '{keyword}' contains unsupported characters");
        return None;
    }

    png_text(b"tEXt", keyword, value)
}

/// An XMP `packet` as a PNG holds it: in an uncompressed `iTXt` chunk, which takes any letter.
fn build_png_xmp_chunk(packet: &str) -> Option<Vec<u8>> {
    // Not compressed, by method 0, in no language and with no translated keyword.
    png_text(b"iTXt", "XML:com.adobe.xmp", &format!("\0\0\0\0{packet}"))
}

fn png_text(kind: &[u8; 4], keyword: &str, value: &str) -> Option<Vec<u8>> {
    let (data_length, capacity) = super::ranges::png_text_layout(keyword.len(), value.len())?;
    let mut data = Vec::with_capacity(data_length);
    data.extend_from_slice(keyword.as_bytes());
    data.push(0);
    data.extend_from_slice(value.as_bytes());

    let length = data_length as u32;
    let mut chunk = Vec::with_capacity(capacity);
    chunk.extend_from_slice(&length.to_be_bytes());
    chunk.extend_from_slice(kind);
    chunk.extend_from_slice(&data);

    let mut hasher = Crc32::new();
    hasher.update(kind);
    hasher.update(&data);
    chunk.extend_from_slice(&hasher.finalize().to_be_bytes());
    Some(chunk)
}

/// `face` as the PNG chunk that holds it.
pub(super) fn png_face_chunk(face: &NamedFace<'_>, size: (u32, u32)) -> Option<Vec<u8>> {
    build_png_xmp_chunk(&with_face(None, face, size)?)
}

/// `face`, and `custom_json` if there is any, as the one XMP segment a JPEG may have.
pub(super) fn jpeg_face_segment(
    face: &NamedFace<'_>,
    size: (u32, u32),
    custom_json: Option<&str>,
) -> Option<Vec<u8>> {
    let packet = custom_json.map(custom_xmp_packet);
    jpeg_xmp_segment(&with_face(packet.as_deref(), face, size)?)
}

fn with_face(packet: Option<&str>, face: &NamedFace<'_>, size: (u32, u32)) -> Option<String> {
    #[cfg(feature = "raw")]
    return crate::face_names::xmp_with_face(packet, face, size)
        .inspect_err(|err| warn!("couldn't write a face's name: {err:#}"))
        .ok();
    // fcs-raw reads the names, so without it there are none to write.
    #[cfg(not(feature = "raw"))]
    {
        let _ = (packet, face, size);
        None
    }
}

pub(super) fn inject_jpeg_metadata(
    encoded: Vec<u8>,
    exif_segment: Option<Vec<u8>>,
    custom_json: Option<&str>,
) -> Vec<u8> {
    if encoded.len() < 2 || encoded[0] != 0xFF || encoded[1] != 0xD8 {
        return encoded;
    }
    if exif_segment.is_none() && custom_json.is_none() {
        return encoded;
    }

    let mut output = Vec::with_capacity(
        encoded.len()
            + exif_segment.as_ref().map(|s| s.len()).unwrap_or(0)
            + custom_json.map(|json| json.len() + 64).unwrap_or(0),
    );
    output.extend_from_slice(&encoded[..2]);

    if let Some(exif) = exif_segment {
        output.extend_from_slice(&exif);
    }
    if let Some(segment) = custom_json.and_then(build_jpeg_xmp_segment) {
        output.extend_from_slice(&segment);
    }

    output.extend_from_slice(&encoded[2..]);
    output
}

fn build_jpeg_xmp_segment(json: &str) -> Option<Vec<u8>> {
    jpeg_xmp_segment(&custom_xmp_packet(json))
}

fn custom_xmp_packet(json: &str) -> String {
    let encoded = BASE64.encode(json.as_bytes());
    format!(
        r#"<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description xmlns:iron="https://face-crop-studio.app/ns/1.0/">
   <iron:Metadata>{encoded}</iron:Metadata>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"#
    )
}

fn jpeg_xmp_segment(packet: &str) -> Option<Vec<u8>> {
    let header = b"http://ns.adobe.com/xap/1.0/\0";
    let payload = [header.as_ref(), packet.as_bytes()].concat();
    let Some(total_len) = super::ranges::jpeg_length(payload.len()) else {
        warn!("XMP payload too large; skipping metadata embed");
        return None;
    };

    let mut segment = Vec::with_capacity(total_len + 2);
    segment.extend_from_slice(&[0xFF, 0xE1]);
    segment.extend_from_slice(&(total_len as u16).to_be_bytes());
    segment.extend_from_slice(&payload);
    Some(segment)
}

pub(super) fn build_custom_metadata_payload(
    settings: &MetadataSettings,
    ctx: &MetadataContext<'_>,
) -> Result<Option<String>> {
    if matches!(settings.mode, MetadataMode::Strip) {
        return Ok(None);
    }

    let mut root = JsonMap::new();
    for (key, value) in &settings.custom_tags {
        root.insert(key.clone(), JsonValue::String(value.clone()));
    }

    if let Some(crop) = ctx.crop_settings.filter(|_| settings.include_crop_settings) {
        root.insert(
            "crop_settings".to_string(),
            JsonValue::Object({
                let mut crop_map = JsonMap::new();
                crop_map.insert("preset".into(), JsonValue::String(crop.preset.clone()));
                crop_map.insert(
                    "output_width".into(),
                    JsonValue::Number(JsonNumber::from(crop.output_width)),
                );
                crop_map.insert(
                    "output_height".into(),
                    JsonValue::Number(JsonNumber::from(crop.output_height)),
                );
                crop_map.insert(
                    "face_height_pct".into(),
                    JsonValue::Number(
                        JsonNumber::from_f64(crop.face_height_pct as f64)
                            .unwrap_or(JsonNumber::from(0)),
                    ),
                );
                crop_map.insert(
                    "positioning_mode".into(),
                    serde_json::to_value(crop.positioning_mode)
                        .unwrap_or(JsonValue::String("center".into())),
                );
                crop_map.insert(
                    "horizontal_offset".into(),
                    JsonValue::Number(
                        JsonNumber::from_f64(crop.horizontal_offset as f64)
                            .unwrap_or(JsonNumber::from(0)),
                    ),
                );
                crop_map.insert(
                    "vertical_offset".into(),
                    JsonValue::Number(
                        JsonNumber::from_f64(crop.vertical_offset as f64)
                            .unwrap_or(JsonNumber::from(0)),
                    ),
                );
                crop_map
            }),
        );
    }

    if settings.include_quality_metrics {
        if let Some(q) = ctx.quality {
            root.insert("quality".into(), serde_json::to_value(q)?);
        }
        if let Some(num) = ctx.quality_score.and_then(JsonNumber::from_f64) {
            root.insert("quality_score".into(), JsonValue::Number(num));
        }
        if let Some(num) = ctx
            .detection_score
            .and_then(|conf| JsonNumber::from_f64(conf as f64))
        {
            root.insert("face_confidence".into(), JsonValue::Number(num));
        }
    }

    if root.is_empty() {
        return Ok(None);
    }

    root.insert(
        "generator".into(),
        JsonValue::String("face-crop-studio".into()),
    );
    root.insert(
        "generator_version".into(),
        JsonValue::String(env!("CARGO_PKG_VERSION").into()),
    );

    Ok(Some(JsonValue::Object(root).to_string()))
}
