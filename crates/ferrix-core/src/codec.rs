//! Variable-Byte (VByte / LEB128) and delta encoding for inverted index posting lists.

use crate::error::{FerrixError, Result};

/// Encode a single `u32` into VByte (7 bits/byte, MSB=1 means continuation byte).
#[inline]
pub fn encode_vbyte(mut value: u32, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(((value as u8) & 0x7F) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// Decode a single `u32` from `data[*cursor..]`, advancing `*cursor`.
#[inline]
pub fn decode_vbyte(data: &[u8], cursor: &mut usize) -> Result<u32> {
    let mut result: u32 = 0;
    let mut shift: u32 = 0;
    loop {
        if *cursor >= data.len() {
            return Err(FerrixError::CorruptData("truncated vbyte integer".into()));
        }
        let byte = data[*cursor];
        *cursor += 1;

        let payload = (byte & 0x7F) as u32;
        if shift == 28 && payload > 0x0F {
            return Err(FerrixError::CorruptData("vbyte u32 overflow".into()));
        }
        result |= payload << shift;

        if byte & 0x80 == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift > 28 {
            return Err(FerrixError::CorruptData("vbyte exceeds 5 bytes".into()));
        }
    }
}

/// Encode strictly ascending `(doc_id, tf)` pairs using delta-encoded doc_ids and VByte compression.
pub fn encode_postings(postings: &[(u32, u32)], out: &mut Vec<u8>) -> Result<()> {
    let mut prev: Option<u32> = None;
    for &(doc_id, tf) in postings {
        let delta = match prev {
            None => doc_id,
            Some(p) => {
                if doc_id <= p {
                    return Err(FerrixError::InvalidArgument(format!(
                        "posting doc_ids must be strictly ascending: {doc_id} <= {p}"
                    )));
                }
                doc_id - p
            }
        };
        encode_vbyte(delta, out);
        encode_vbyte(tf, out);
        prev = Some(doc_id);
    }
    Ok(())
}

/// Decode all `(doc_id, tf)` pairs from a delta+VByte posting byte slice.
pub fn decode_postings(bytes: &[u8], expected_count: usize) -> Result<Vec<(u32, u32)>> {
    let mut out = Vec::with_capacity(expected_count);
    let mut cursor = 0usize;
    let mut prev: u32 = 0;
    for i in 0..expected_count {
        let delta = decode_vbyte(bytes, &mut cursor)?;
        let tf = decode_vbyte(bytes, &mut cursor)?;
        let doc_id = if i == 0 {
            delta
        } else {
            prev.checked_add(delta)
                .ok_or_else(|| FerrixError::CorruptData("posting doc_id overflow".into()))?
        };
        prev = doc_id;
        out.push((doc_id, tf));
    }
    if cursor != bytes.len() {
        return Err(FerrixError::CorruptData(format!(
            "trailing bytes in posting list: consumed {cursor}, len {}",
            bytes.len()
        )));
    }
    Ok(out)
}

/// Stream-decode `(doc_id, tf)` pairs without heap allocation, invoking `f(doc_id, tf)`.
#[inline]
pub fn for_each_posting<F>(bytes: &[u8], count: usize, mut f: F) -> Result<()>
where
    F: FnMut(u32, u32),
{
    let mut cursor = 0usize;
    let mut prev: u32 = 0;
    for i in 0..count {
        let delta = decode_vbyte(bytes, &mut cursor)?;
        let tf = decode_vbyte(bytes, &mut cursor)?;
        let doc_id = if i == 0 {
            delta
        } else {
            prev.checked_add(delta)
                .ok_or_else(|| FerrixError::CorruptData("posting doc_id overflow".into()))?
        };
        prev = doc_id;
        f(doc_id, tf);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vbyte_boundaries() {
        let cases = [0u32, 1, 127, 128, 16_383, 16_384, u32::MAX / 2, u32::MAX];
        let mut buf = Vec::new();
        for &v in &cases {
            buf.clear();
            encode_vbyte(v, &mut buf);
            let mut cursor = 0;
            let decoded = decode_vbyte(&buf, &mut cursor).unwrap();
            assert_eq!(decoded, v);
            assert_eq!(cursor, buf.len());
        }
    }

    #[test]
    fn postings_roundtrip() {
        let postings = vec![(0, 1), (3, 4), (1024, 2), (1025, 10), (500_000, 3)];
        let mut buf = Vec::new();
        encode_postings(&postings, &mut buf).unwrap();
        // Raw would be 40 bytes; delta+vbyte should be significantly smaller.
        assert!(buf.len() < postings.len() * 8);
        let decoded = decode_postings(&buf, postings.len()).unwrap();
        assert_eq!(decoded, postings);
    }

    #[test]
    fn rejects_unsorted_postings() {
        let mut buf = Vec::new();
        assert!(encode_postings(&[(5, 1), (5, 2)], &mut buf).is_err());
        assert!(encode_postings(&[(5, 1), (4, 2)], &mut buf).is_err());
    }
}
