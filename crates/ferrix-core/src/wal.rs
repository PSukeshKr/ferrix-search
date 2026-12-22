//! Append-only CRC32-framed Write-Ahead Log (WAL) with crash-safe tail truncation replay.
//!
//! Frame layout (little-endian):
//!   [0..4]  frame_len: u32  (bytes in `[op][payload]`)
//!   [4..8]  crc32:     u32  (IEEE CRC32 over `[op][payload]`)
//!   [8]     op:        u8   (1 = Upsert, 2 = Delete)
//!   [9..]   payload

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::crc32::crc32;
use crate::error::{FerrixError, Result};

const OP_UPSERT: u8 = 1;
const OP_DELETE: u8 = 2;
const FRAME_HEADER_LEN: usize = 8;

#[derive(Debug, Clone, PartialEq)]
pub enum WalOp {
    Upsert {
        doc_id: String,
        text: String,
        vector: Vec<f32>,
    },
    Delete {
        doc_id: String,
    },
}

pub struct WalWriter {
    path: PathBuf,
    file: File,
    sync_on_write: bool,
    pub entries: usize,
}

impl WalWriter {
    pub fn open(path: impl AsRef<Path>, sync_on_write: bool) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        Ok(Self {
            path,
            file,
            sync_on_write,
            entries: 0,
        })
    }

    pub fn append(&mut self, op: &WalOp) -> Result<()> {
        let frame = encode_frame(op);
        self.file.write_all(&frame)?;
        if self.sync_on_write {
            self.file.sync_data()?;
        } else {
            self.file.flush()?;
        }
        self.entries += 1;
        Ok(())
    }

    /// Truncate the WAL after a successful atomic segment checkpoint.
    pub fn reset(&mut self) -> Result<()> {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.path)?;
        file.sync_all()?;
        self.file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        self.entries = 0;
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Encode a single WAL operation into its framed byte representation.
pub fn encode_frame(op: &WalOp) -> Vec<u8> {
    let mut body = Vec::new();
    match op {
        WalOp::Upsert {
            doc_id,
            text,
            vector,
        } => {
            body.push(OP_UPSERT);
            body.extend_from_slice(&(doc_id.len() as u32).to_le_bytes());
            body.extend_from_slice(doc_id.as_bytes());
            body.extend_from_slice(&(text.len() as u32).to_le_bytes());
            body.extend_from_slice(text.as_bytes());
            body.extend_from_slice(&(vector.len() as u32).to_le_bytes());
            for &v in vector {
                body.extend_from_slice(&v.to_le_bytes());
            }
        }
        WalOp::Delete { doc_id } => {
            body.push(OP_DELETE);
            body.extend_from_slice(&(doc_id.len() as u32).to_le_bytes());
            body.extend_from_slice(doc_id.as_bytes());
        }
    }

    let checksum = crc32(&body);
    let mut frame = Vec::with_capacity(FRAME_HEADER_LEN + body.len());
    frame.extend_from_slice(&(body.len() as u32).to_le_bytes());
    frame.extend_from_slice(&checksum.to_le_bytes());
    frame.extend_from_slice(&body);
    frame
}

/// Replay valid WAL frames from raw bytes. Stops cleanly at a truncated or corrupted tail.
/// Returns `(valid_ops, valid_byte_len)`.
pub fn replay_bytes(bytes: &[u8]) -> (Vec<WalOp>, usize) {
    let mut ops = Vec::new();
    let mut cur = 0usize;

    while cur + FRAME_HEADER_LEN <= bytes.len() {
        let frame_len = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(bytes[cur + 4..cur + 8].try_into().unwrap());
        if frame_len == 0 {
            break;
        }
        let body_start = cur + FRAME_HEADER_LEN;
        let Some(body_end) = body_start.checked_add(frame_len) else {
            break;
        };
        if body_end > bytes.len() {
            // Torn/incomplete tail frame from a crash mid-write.
            break;
        }
        let body = &bytes[body_start..body_end];
        if crc32(body) != expected_crc {
            // Bit-flip or partial flush corruption at tail.
            break;
        }
        let Ok(op) = decode_body(body) else {
            break;
        };
        ops.push(op);
        cur = body_end;
    }

    (ops, cur)
}

/// Replay a WAL file from disk; truncates any torn/corrupted tail bytes in-place.
pub fn replay_and_repair(path: impl AsRef<Path>) -> Result<(Vec<WalOp>, usize)> {
    let path = path.as_ref();
    if !path.exists() {
        return Ok((Vec::new(), 0));
    }
    let mut data = Vec::new();
    File::open(path)?.read_to_end(&mut data)?;
    let (ops, valid_len) = replay_bytes(&data);
    let truncated = data.len().saturating_sub(valid_len);
    if truncated > 0 {
        let file = OpenOptions::new().write(true).open(path)?;
        file.set_len(valid_len as u64)?;
        file.sync_all()?;
    }
    Ok((ops, truncated))
}

fn decode_body(body: &[u8]) -> Result<WalOp> {
    if body.is_empty() {
        return Err(FerrixError::CorruptData("empty WAL body".into()));
    }
    let op = body[0];
    let mut cur = 1usize;

    let read_str = |c: &mut usize| -> Result<String> {
        if *c + 4 > body.len() {
            return Err(FerrixError::CorruptData("truncated WAL string len".into()));
        }
        let len = u32::from_le_bytes(body[*c..*c + 4].try_into().unwrap()) as usize;
        *c += 4;
        if *c + len > body.len() {
            return Err(FerrixError::CorruptData("truncated WAL string".into()));
        }
        let s = std::str::from_utf8(&body[*c..*c + len])
            .map_err(|_| FerrixError::CorruptData("invalid UTF-8 in WAL".into()))?
            .to_owned();
        *c += len;
        Ok(s)
    };

    match op {
        OP_UPSERT => {
            let doc_id = read_str(&mut cur)?;
            let text = read_str(&mut cur)?;
            if cur + 4 > body.len() {
                return Err(FerrixError::CorruptData("truncated WAL vec len".into()));
            }
            let vec_len = u32::from_le_bytes(body[cur..cur + 4].try_into().unwrap()) as usize;
            cur += 4;
            let vec_bytes = vec_len
                .checked_mul(4)
                .ok_or_else(|| FerrixError::CorruptData("WAL vec size overflow".into()))?;
            if cur + vec_bytes != body.len() {
                return Err(FerrixError::CorruptData(
                    "WAL upsert trailing/missing bytes".into(),
                ));
            }
            let mut vector = Vec::with_capacity(vec_len);
            for i in 0..vec_len {
                let start = cur + i * 4;
                vector.push(f32::from_le_bytes(
                    body[start..start + 4].try_into().unwrap(),
                ));
            }
            Ok(WalOp::Upsert {
                doc_id,
                text,
                vector,
            })
        }
        OP_DELETE => {
            let doc_id = read_str(&mut cur)?;
            if cur != body.len() {
                return Err(FerrixError::CorruptData("WAL delete trailing bytes".into()));
            }
            Ok(WalOp::Delete { doc_id })
        }
        other => Err(FerrixError::CorruptData(format!("unknown WAL op {other}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wal_survives_torn_tail_and_bitflip() {
        let op1 = WalOp::Upsert {
            doc_id: "d1".into(),
            text: "rust search".into(),
            vector: vec![0.1, 0.2, 0.3, 0.4],
        };
        let op2 = WalOp::Delete {
            doc_id: "d0".into(),
        };
        let mut buf = encode_frame(&op1);
        buf.extend_from_slice(&encode_frame(&op2));
        let full_len = buf.len();

        // Append torn bytes
        buf.extend_from_slice(&encode_frame(&op1)[..7]);
        let (ops, valid) = replay_bytes(&buf);
        assert_eq!(ops, vec![op1.clone(), op2.clone()]);
        assert_eq!(valid, full_len);

        // Flip a bit inside the second frame -> recovers only op1.
        let mut flipped = buf[..full_len].to_vec();
        flipped[full_len - 1] ^= 0xFF;
        let (ops2, _) = replay_bytes(&flipped);
        assert_eq!(ops2, vec![op1]);
    }
}
