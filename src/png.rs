//! Minimal dependency-light RGBA8 PNG writer (no `image` crate).
//!
//! Used to save key-frame screenshots from a headless GPU render readback. Only writes the
//! 8-bit RGBA ("color type 6", bit depth 8) layout produced by the offscreen texture copy, so it
//! is intentionally small: IHDR + one zlib-compressed IDAT (filter 0 per scanline) + IEND.

use std::io::Write;

/// Write `rgba` (length >= `w*h*4`, row-major, straight alpha) as an 8-bit RGBA PNG.
pub fn write_rgba_png(path: &str, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    if rgba.len() < (w * h * 4) as usize {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("rgba too short for {}x{}: got {}, need {}", w, h, rgba.len(), (w * h * 4)),
        ));
    }

    let mut out: Vec<u8> = Vec::with_capacity(1024 + rgba.len() / 6);
    // PNG signature.
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr: Vec<u8> = Vec::new();
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(6); // color type: RGBA
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_chunk(&mut out, b"IHDR", &ihdr)?;

    // Raw scanlines with a leading filter byte (0 = None) per row.
    let mut raw: Vec<u8> = Vec::with_capacity((w * 4 + 1) as usize * h as usize);
    let row_bytes = (w * 4) as usize;
    for y in 0..h as usize {
        raw.push(0u8);
        let start = y * row_bytes;
        raw.extend_from_slice(&rgba[start..start + row_bytes]);
    }
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(&raw)?;
    let comp = enc.finish()?;
    push_chunk(&mut out, b"IDAT", &comp)?;
    push_chunk(&mut out, b"IEND", &[])?;

    std::fs::write(path, &out)
}

fn push_chunk(out: &mut Vec<u8>, type_: &[u8], data: &[u8]) -> std::io::Result<()> {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(type_);
    out.extend_from_slice(data);
    let mut crc_in = Vec::with_capacity(type_.len() + data.len());
    crc_in.extend_from_slice(type_);
    crc_in.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_in));
    Ok(())
}

fn crc32(data: &[u8]) -> [u8; 4] {
    let mut table = [0u32; 256];
    for i in 0..256 {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        table[i] = c;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = (crc >> 8) ^ table[((crc as u8) ^ b) as usize];
    }
    (crc ^ 0xFFFF_FFFF).to_be_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_signature_and_size() {
        let w = 4u32;
        let h = 3u32;
        let rgba: Vec<u8> = (0..(w * h * 4)).map(|i| (i % 251) as u8).collect();
        let p = std::env::temp_dir().join("pbz_png_test.png");
        write_rgba_png(p.to_str().unwrap(), w, h, &rgba).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(&bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        // IHDR width/height big-endian at offset 16..24.
        assert_eq!(u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]), w);
        assert_eq!(u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]), h);
        let _ = std::fs::remove_file(&p);
    }
}
