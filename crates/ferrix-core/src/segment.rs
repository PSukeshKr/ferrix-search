//! Immutable binary segment format (`FRXS` v1) with CRC32 integrity checks and mmap loading.
//!
//! Layout (all little-endian, deterministic order for byte-identical reload):
//!   [0..4]   magic   = b"FRXS"
//!   [4..8]   version = 1u32
//!   [8..12]  flags   = 0u32
//!   [12..16] crc32   = IEEE CRC32 over bytes [16..end]
//!   [16..]   payload: config, docs (id + text), BM25 index, HNSW graph + vectors (f32 or SQ8)

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use crate::bm25::{Bm25Config, Bm25Index, TermEntry};
use crate::crc32::crc32;
use crate::error::{FerrixError, Result};
use crate::hnsw::{HnswConfig, HnswIndex, NodeLinks, QuantMode, VectorStore};
use crate::mmap::MmapFile;
use crate::quantize::Sq8Quantizer;

pub const SEGMENT_MAGIC: &[u8; 4] = b"FRXS";
pub const SEGMENT_VERSION: u32 = 1;
const HEADER_LEN: usize = 16;

/// Complete immutable snapshot stored inside a single `FRXS` binary segment.
pub struct SegmentData {
    pub doc_ids: Vec<String>,
    pub doc_texts: Vec<String>,
    pub doc_id_map: HashMap<String, u32>,
    pub bm25: Bm25Index,
    pub hnsw: HnswIndex,
    /// Optional mmap backing handle; when present, `posting_range` slices zero-copy bytes.
    mmap: Option<MmapFile>,
    posting_range: Option<(usize, usize)>,
}

impl SegmentData {
    pub fn from_in_memory(
        doc_ids: Vec<String>,
        doc_texts: Vec<String>,
        bm25: Bm25Index,
        hnsw: HnswIndex,
    ) -> Self {
        let mut doc_id_map = HashMap::with_capacity(doc_ids.len());
        for (i, id) in doc_ids.iter().enumerate() {
            doc_id_map.insert(id.clone(), i as u32);
        }
        Self {
            doc_ids,
            doc_texts,
            doc_id_map,
            bm25,
            hnsw,
            mmap: None,
            posting_range: None,
        }
    }

    /// Borrow compressed posting bytes directly from the OS mmap page cache if mmap-backed.
    #[inline]
    pub fn posting_bytes(&self) -> &[u8] {
        if let (Some(mmap), Some((start, end))) = (&self.mmap, self.posting_range) {
            &mmap.as_slice()[start..end]
        } else {
            self.bm25.posting_bytes()
        }
    }

    /// Run BM25 search using zero-copy mmap posting bytes when available.
    pub fn search_bm25(
        &self,
        query: &str,
        top_k: usize,
        deleted: Option<&[bool]>,
    ) -> Vec<(u32, f32)> {
        self.bm25
            .search_against_bytes(self.posting_bytes(), query, top_k, deleted)
    }

    /// Serialize this segment deterministically into raw `FRXS` bytes.
    pub fn serialize(&self) -> Vec<u8> {
        let mut payload = Vec::new();
        let num_docs = self.doc_ids.len() as u32;

        // Config block
        write_u32(&mut payload, self.hnsw.config.dim as u32);
        write_f32(&mut payload, self.bm25.config.k1);
        write_f32(&mut payload, self.bm25.config.b);
        write_u32(&mut payload, self.hnsw.config.m as u32);
        write_u32(&mut payload, self.hnsw.config.ef_construction as u32);
        write_u32(&mut payload, self.hnsw.config.ef_search as u32);
        write_u64(&mut payload, self.hnsw.config.seed);
        payload.push(self.hnsw.config.quant_mode as u8);

        // Documents block
        write_u32(&mut payload, num_docs);
        for id in &self.doc_ids {
            write_str(&mut payload, id);
        }
        for text in &self.doc_texts {
            write_str(&mut payload, text);
        }

        // BM25 block
        write_u64(&mut payload, self.bm25.total_len);
        for &dl in &self.bm25.doc_lens {
            write_u32(&mut payload, dl);
        }
        let terms = self.bm25.ordered_terms();
        write_u32(&mut payload, terms.len() as u32);
        for (term, entry) in terms {
            write_str(&mut payload, term);
            write_u64(&mut payload, entry.offset);
            write_u32(&mut payload, entry.byte_len);
            write_u32(&mut payload, entry.df);
        }
        let pbytes = self.posting_bytes();
        write_u64(&mut payload, pbytes.len() as u64);
        payload.extend_from_slice(pbytes);

        // HNSW graph block
        write_u32(&mut payload, self.hnsw.entry_point.unwrap_or(u32::MAX));
        write_u32(&mut payload, self.hnsw.max_level as u32);
        payload.extend_from_slice(&self.hnsw.levels);
        for node_layers in &self.hnsw.links {
            write_u8(&mut payload, node_layers.len() as u8);
            for adj in node_layers {
                write_u32(&mut payload, adj.len() as u32);
                for &nb in adj {
                    write_u32(&mut payload, nb);
                }
            }
        }

        // Vector store block
        match &self.hnsw.vectors {
            VectorStore::F32(buf) => {
                payload.push(QuantMode::F32 as u8);
                write_u64(&mut payload, buf.len() as u64);
                for &v in buf {
                    write_f32(&mut payload, v);
                }
            }
            VectorStore::Sq8 { quantizer, codes } => {
                payload.push(QuantMode::Sq8 as u8);
                write_u32(&mut payload, quantizer.dim as u32);
                for &m in &quantizer.mins {
                    write_f32(&mut payload, m);
                }
                for &s in &quantizer.scales {
                    write_f32(&mut payload, s);
                }
                write_u64(&mut payload, codes.len() as u64);
                payload.extend_from_slice(codes);
            }
        }

        let checksum = crc32(&payload);
        let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
        out.extend_from_slice(SEGMENT_MAGIC);
        write_u32(&mut out, SEGMENT_VERSION);
        write_u32(&mut out, 0);
        write_u32(&mut out, checksum);
        out.extend_from_slice(&payload);
        out
    }

    /// Atomically persist segment to `path` (`write tmp -> sync_all -> rename`).
    pub fn write_atomic(&self, path: impl AsRef<Path>) -> Result<u64> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let bytes = self.serialize();
        let tmp_path = path.with_extension("frxs.tmp");
        {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(bytes.len() as u64)
    }

    /// Open an immutable segment via read-only OS mmap, verifying magic, version, and CRC32.
    pub fn open_mmap(path: impl AsRef<Path>) -> Result<Self> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_slice();
        let (doc_ids, doc_texts, bm25, hnsw, posting_range) = parse_segment(bytes)?;
        let mut doc_id_map = HashMap::with_capacity(doc_ids.len());
        for (i, id) in doc_ids.iter().enumerate() {
            doc_id_map.insert(id.clone(), i as u32);
        }
        Ok(Self {
            doc_ids,
            doc_texts,
            doc_id_map,
            bm25,
            hnsw,
            mmap: Some(mmap),
            posting_range: Some(posting_range),
        })
    }

    /// Return the exact file size in bytes if mmap-backed, or serialized length otherwise.
    pub fn byte_len(&self) -> usize {
        if let Some(m) = &self.mmap {
            m.len()
        } else {
            self.serialize().len()
        }
    }
}

type ParsedSegment = (
    Vec<String>,
    Vec<String>,
    Bm25Index,
    HnswIndex,
    (usize, usize),
);

fn parse_segment(bytes: &[u8]) -> Result<ParsedSegment> {
    if bytes.len() < HEADER_LEN {
        return Err(FerrixError::CorruptData(
            "segment smaller than header".into(),
        ));
    }
    if &bytes[0..4] != SEGMENT_MAGIC {
        return Err(FerrixError::CorruptData("invalid segment magic".into()));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != SEGMENT_VERSION {
        return Err(FerrixError::CorruptData(format!(
            "unsupported segment version {version}"
        )));
    }
    let expected_crc = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let actual_crc = crc32(&bytes[HEADER_LEN..]);
    if expected_crc != actual_crc {
        return Err(FerrixError::CorruptData(format!(
            "segment CRC32 mismatch: expected {expected_crc:#x}, got {actual_crc:#x}"
        )));
    }

    let mut cur = HEADER_LEN;

    // Config block
    let dim = read_u32(bytes, &mut cur)? as usize;
    let k1 = read_f32(bytes, &mut cur)?;
    let b = read_f32(bytes, &mut cur)?;
    let m = read_u32(bytes, &mut cur)? as usize;
    let ef_construction = read_u32(bytes, &mut cur)? as usize;
    let ef_search = read_u32(bytes, &mut cur)? as usize;
    let seed = read_u64(bytes, &mut cur)?;
    let quant_mode = QuantMode::from_u8(read_u8(bytes, &mut cur)?)?;

    let num_docs = read_u32(bytes, &mut cur)? as usize;
    let mut doc_ids = Vec::with_capacity(num_docs);
    for _ in 0..num_docs {
        doc_ids.push(read_str(bytes, &mut cur)?);
    }
    let mut doc_texts = Vec::with_capacity(num_docs);
    for _ in 0..num_docs {
        doc_texts.push(read_str(bytes, &mut cur)?);
    }

    // BM25 block
    let total_len = read_u64(bytes, &mut cur)?;
    let mut doc_lens = Vec::with_capacity(num_docs);
    for _ in 0..num_docs {
        doc_lens.push(read_u32(bytes, &mut cur)?);
    }
    let num_terms = read_u32(bytes, &mut cur)? as usize;
    let mut ordered_terms = Vec::with_capacity(num_terms);
    for _ in 0..num_terms {
        let term = read_str(bytes, &mut cur)?;
        let offset = read_u64(bytes, &mut cur)?;
        let byte_len = read_u32(bytes, &mut cur)?;
        let df = read_u32(bytes, &mut cur)?;
        ordered_terms.push((
            term,
            TermEntry {
                offset,
                byte_len,
                df,
            },
        ));
    }
    let pbytes_len = read_u64(bytes, &mut cur)? as usize;
    let pbytes_start = cur;
    let pbytes_end = cur
        .checked_add(pbytes_len)
        .ok_or_else(|| FerrixError::CorruptData("posting length overflow".into()))?;
    if pbytes_end > bytes.len() {
        return Err(FerrixError::CorruptData("truncated posting bytes".into()));
    }
    cur = pbytes_end;

    // Zero-copy: leave `posting_bytes` empty in Bm25Index and read via mmap range instead.
    let bm25 = Bm25Index::from_parts(
        Bm25Config { k1, b },
        doc_lens,
        total_len,
        ordered_terms,
        Vec::new(),
    );

    // HNSW graph block
    let ep_raw = read_u32(bytes, &mut cur)?;
    let entry_point = if ep_raw == u32::MAX {
        None
    } else {
        Some(ep_raw)
    };
    let max_level = read_u32(bytes, &mut cur)? as usize;
    let levels = read_bytes(bytes, &mut cur, num_docs)?.to_vec();
    let mut links: Vec<NodeLinks> = Vec::with_capacity(num_docs);
    for _ in 0..num_docs {
        let n_layers = read_u8(bytes, &mut cur)? as usize;
        let mut node_layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let deg = read_u32(bytes, &mut cur)? as usize;
            let mut adj = Vec::with_capacity(deg);
            for _ in 0..deg {
                adj.push(read_u32(bytes, &mut cur)?);
            }
            node_layers.push(adj);
        }
        links.push(node_layers);
    }

    // Vector store block
    let store_mode = QuantMode::from_u8(read_u8(bytes, &mut cur)?)?;
    if store_mode != quant_mode {
        return Err(FerrixError::CorruptData(
            "vector quant mode mismatch".into(),
        ));
    }
    let vectors = match store_mode {
        QuantMode::F32 => {
            let count = read_u64(bytes, &mut cur)? as usize;
            let mut buf = Vec::with_capacity(count);
            for _ in 0..count {
                buf.push(read_f32(bytes, &mut cur)?);
            }
            VectorStore::F32(buf)
        }
        QuantMode::Sq8 => {
            let qdim = read_u32(bytes, &mut cur)? as usize;
            let mut mins = Vec::with_capacity(qdim);
            for _ in 0..qdim {
                mins.push(read_f32(bytes, &mut cur)?);
            }
            let mut scales = Vec::with_capacity(qdim);
            for _ in 0..qdim {
                scales.push(read_f32(bytes, &mut cur)?);
            }
            let code_len = read_u64(bytes, &mut cur)? as usize;
            let codes = read_bytes(bytes, &mut cur, code_len)?.to_vec();
            let quantizer = Sq8Quantizer::from_mins_scales(mins, scales)?;
            VectorStore::Sq8 { quantizer, codes }
        }
    };

    if cur != bytes.len() {
        return Err(FerrixError::CorruptData(format!(
            "trailing bytes in segment: consumed {cur}, len {}",
            bytes.len()
        )));
    }

    let hnsw = HnswIndex::from_parts(
        HnswConfig {
            dim,
            m,
            ef_construction,
            ef_search,
            seed,
            quant_mode,
        },
        vectors,
        levels,
        links,
        entry_point,
        max_level,
    );

    Ok((doc_ids, doc_texts, bm25, hnsw, (pbytes_start, pbytes_end)))
}

#[inline]
fn write_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}

#[inline]
fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_str(out: &mut Vec<u8>, s: &str) {
    write_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

#[inline]
fn read_bytes<'a>(buf: &'a [u8], cur: &mut usize, len: usize) -> Result<&'a [u8]> {
    let end = cur
        .checked_add(len)
        .ok_or_else(|| FerrixError::CorruptData("cursor overflow".into()))?;
    if end > buf.len() {
        return Err(FerrixError::CorruptData("unexpected EOF in segment".into()));
    }
    let slice = &buf[*cur..end];
    *cur = end;
    Ok(slice)
}

#[inline]
fn read_u8(buf: &[u8], cur: &mut usize) -> Result<u8> {
    Ok(read_bytes(buf, cur, 1)?[0])
}

#[inline]
fn read_u32(buf: &[u8], cur: &mut usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        read_bytes(buf, cur, 4)?.try_into().unwrap(),
    ))
}

#[inline]
fn read_u64(buf: &[u8], cur: &mut usize) -> Result<u64> {
    Ok(u64::from_le_bytes(
        read_bytes(buf, cur, 8)?.try_into().unwrap(),
    ))
}

#[inline]
fn read_f32(buf: &[u8], cur: &mut usize) -> Result<f32> {
    Ok(f32::from_le_bytes(
        read_bytes(buf, cur, 4)?.try_into().unwrap(),
    ))
}

#[inline]
fn read_str(buf: &[u8], cur: &mut usize) -> Result<String> {
    let len = read_u32(buf, cur)? as usize;
    let raw = read_bytes(buf, cur, len)?;
    std::str::from_utf8(raw)
        .map(|s| s.to_owned())
        .map_err(|_| FerrixError::CorruptData("invalid UTF-8 in segment".into()))
}
