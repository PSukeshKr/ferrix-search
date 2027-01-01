//! Thread-safe hybrid search engine combining mmap segments, WAL delta buffer, RwLock, and RRF.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use crate::bm25::{score_delta_doc, Bm25Builder, Bm25Config};
use crate::error::{FerrixError, Result};
use crate::hnsw::{HnswConfig, HnswIndex, QuantMode};
use crate::segment::SegmentData;
use crate::simd::{dot_f32, normalize_in_place};
use crate::tokenizer::tokenize;
use crate::wal::{replay_and_repair, WalOp, WalWriter};

const SEGMENT_FILENAME: &str = "segment.frxs";
const WAL_FILENAME: &str = "wal.log";

#[derive(Debug, Clone, Copy)]
pub struct EngineConfig {
    pub bm25: Bm25Config,
    pub hnsw: HnswConfig,
    pub rrf_k: f32,
    pub sync_wal: bool,
}

impl EngineConfig {
    pub fn new(dim: usize) -> Self {
        Self {
            bm25: Bm25Config::default(),
            hnsw: HnswConfig::new(dim),
            rrf_k: 60.0,
            sync_wal: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub doc_id: String,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct EngineStats {
    pub num_docs: usize,
    pub num_base_docs: usize,
    pub num_delta_docs: usize,
    pub num_terms: usize,
    pub compressed_posting_bytes: usize,
    pub raw_posting_bytes_est: usize,
    pub segment_bytes: usize,
    pub avx2_fma: bool,
}

#[derive(Debug, Clone)]
struct DeltaDoc {
    text: String,
    tf: HashMap<String, u32>,
    dl: u32,
    vector: Vec<f32>, // L2-normalized
}

struct EngineState {
    config: EngineConfig,
    dir: Option<PathBuf>,
    base: Option<SegmentData>,
    deleted_base: Vec<bool>,
    delta: HashMap<String, DeltaDoc>,
    wal: Option<WalWriter>,
}

/// Concurrent reader/writer hybrid search engine (`RwLock` over immutable mmap segment + WAL delta).
pub struct HybridEngine {
    state: RwLock<EngineState>,
}

impl HybridEngine {
    /// Create a new empty in-memory engine.
    pub fn new(config: EngineConfig) -> Result<Self> {
        if config.hnsw.dim == 0 {
            return Err(FerrixError::InvalidArgument("dim must be > 0".into()));
        }
        Ok(Self {
            state: RwLock::new(EngineState {
                config,
                dir: None,
                base: None,
                deleted_base: Vec::new(),
                delta: HashMap::new(),
                wal: None,
            }),
        })
    }

    /// Open a persistent engine directory: loads `segment.frxs` via mmap and replays `wal.log`.
    pub fn open(dir: impl AsRef<Path>, config: EngineConfig) -> Result<Self> {
        if config.hnsw.dim == 0 {
            return Err(FerrixError::InvalidArgument("dim must be > 0".into()));
        }
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;

        let seg_path = dir.join(SEGMENT_FILENAME);
        let base = if seg_path.exists() {
            Some(SegmentData::open_mmap(&seg_path)?)
        } else {
            None
        };
        let deleted_base = base
            .as_ref()
            .map(|s| vec![false; s.doc_ids.len()])
            .unwrap_or_default();

        let mut state = EngineState {
            config: base
                .as_ref()
                .map(|s| EngineConfig {
                    bm25: s.bm25.config,
                    hnsw: s.hnsw.config,
                    rrf_k: config.rrf_k,
                    sync_wal: config.sync_wal,
                })
                .unwrap_or(config),
            dir: Some(dir.clone()),
            base,
            deleted_base,
            delta: HashMap::new(),
            wal: None,
        };

        let wal_path = dir.join(WAL_FILENAME);
        let (ops, _truncated) = replay_and_repair(&wal_path)?;
        for op in ops {
            state.apply_in_memory(op)?;
        }
        let mut wal = WalWriter::open(&wal_path, state.config.sync_wal)?;
        wal.entries = state.delta.len();
        state.wal = Some(wal);

        Ok(Self {
            state: RwLock::new(state),
        })
    }

    /// Bulk-build an engine directly from parallel slices (fast path for indexing & benchmarks).
    pub fn build_bulk(
        config: EngineConfig,
        doc_ids: Vec<String>,
        doc_texts: Vec<String>,
        vectors: &[f32],
    ) -> Result<Self> {
        let seg = build_segment(&config, doc_ids, doc_texts, vectors)?;
        let n = seg.doc_ids.len();
        Ok(Self {
            state: RwLock::new(EngineState {
                config,
                dir: None,
                base: Some(seg),
                deleted_base: vec![false; n],
                delta: HashMap::new(),
                wal: None,
            }),
        })
    }

    /// Load a standalone immutable `FRXS` segment file directly via mmap.
    pub fn load_segment(path: impl AsRef<Path>, rrf_k: f32) -> Result<Self> {
        let seg = SegmentData::open_mmap(path)?;
        let config = EngineConfig {
            bm25: seg.bm25.config,
            hnsw: seg.hnsw.config,
            rrf_k,
            sync_wal: true,
        };
        let n = seg.doc_ids.len();
        Ok(Self {
            state: RwLock::new(EngineState {
                config,
                dir: None,
                base: Some(seg),
                deleted_base: vec![false; n],
                delta: HashMap::new(),
                wal: None,
            }),
        })
    }

    /// Save the current state (checkpointed if delta is non-empty) to a single `FRXS` file.
    pub fn save_segment(&self, path: impl AsRef<Path>) -> Result<u64> {
        let guard = self.state.read().expect("rwlock poisoned");
        let seg_owned;
        let seg_ref = if guard.delta.is_empty() && !guard.deleted_base.iter().any(|&d| d) {
            match guard.base.as_ref() {
                Some(b) => b,
                None => {
                    seg_owned = build_segment(&guard.config, Vec::new(), Vec::new(), &[])?;
                    &seg_owned
                }
            }
        } else {
            seg_owned = guard.compact_segment()?;
            &seg_owned
        };
        seg_ref.write_atomic(path)
    }

    /// Insert or update a single document (logged to WAL before mutating memory).
    pub fn upsert(&self, doc_id: String, text: String, vector: Vec<f32>) -> Result<()> {
        let mut guard = self.state.write().expect("rwlock poisoned");
        let dim = guard.config.hnsw.dim;
        if vector.len() != dim {
            return Err(FerrixError::DimensionMismatch {
                expected: dim,
                got: vector.len(),
            });
        }
        let op = WalOp::Upsert {
            doc_id,
            text,
            vector,
        };
        if let Some(wal) = guard.wal.as_mut() {
            wal.append(&op)?;
        }
        guard.apply_in_memory(op)
    }

    /// Delete a document by external ID (logged to WAL before tombstoning).
    pub fn delete(&self, doc_id: String) -> Result<bool> {
        let mut guard = self.state.write().expect("rwlock poisoned");
        let exists = guard.contains_live(&doc_id);
        let op = WalOp::Delete { doc_id };
        if let Some(wal) = guard.wal.as_mut() {
            wal.append(&op)?;
        }
        guard.apply_in_memory(op)?;
        Ok(exists)
    }

    /// Compact base segment + WAL delta into a fresh atomic mmap segment and truncate the WAL.
    pub fn checkpoint(&self) -> Result<u64> {
        let mut guard = self.state.write().expect("rwlock poisoned");
        let dir = guard
            .dir
            .clone()
            .ok_or_else(|| FerrixError::InvalidArgument("engine is not directory-backed".into()))?;
        let seg_path = dir.join(SEGMENT_FILENAME);
        // Fast path: avoid lossy SQ8 re-quantization and O(N) rebuild when nothing changed.
        if guard.delta.is_empty() && !guard.deleted_base.iter().any(|&d| d) && seg_path.exists() {
            if let Some(base) = guard.base.as_ref() {
                let existing_len = base.byte_len() as u64;
                if let Some(wal) = guard.wal.as_mut() {
                    if wal.entries > 0 {
                        wal.reset()?;
                    }
                }
                return Ok(existing_len);
            }
        }
        let new_seg = guard.compact_segment()?;
        let written = new_seg.write_atomic(&seg_path)?;
        // Reopen via OS mmap so subsequent reads stay zero-copy.
        let mapped = SegmentData::open_mmap(&seg_path)?;
        let n = mapped.doc_ids.len();
        guard.base = Some(mapped);
        guard.deleted_base = vec![false; n];
        guard.delta.clear();
        if let Some(wal) = guard.wal.as_mut() {
            wal.reset()?;
        }
        Ok(written)
    }

    /// Exact BM25 lexical search over compressed posting lists (+ live delta docs).
    pub fn search_bm25(&self, query: &str, top_k: usize) -> Vec<SearchHit> {
        let guard = self.state.read().expect("rwlock poisoned");
        guard.search_bm25_inner(query, top_k)
    }

    /// Approximate vector search via HNSW (+ exact scan over live delta docs).
    pub fn search_vector(
        &self,
        query_vec: &[f32],
        top_k: usize,
        ef_search: Option<usize>,
    ) -> Result<Vec<SearchHit>> {
        let guard = self.state.read().expect("rwlock poisoned");
        guard.search_vector_inner(query_vec, top_k, ef_search)
    }

    /// Hybrid search combining BM25 and HNSW rankings with Reciprocal Rank Fusion (RRF).
    pub fn search_hybrid(
        &self,
        query: &str,
        query_vec: &[f32],
        top_k: usize,
        ef_search: Option<usize>,
        rrf_k: Option<f32>,
    ) -> Result<Vec<SearchHit>> {
        let guard = self.state.read().expect("rwlock poisoned");
        if top_k == 0 {
            return Ok(Vec::new());
        }
        let k_rrf = rrf_k.unwrap_or(guard.config.rrf_k);
        let fetch_k = (top_k * 4).max(50);

        let bm25_hits = guard.search_bm25_inner(query, fetch_k);
        let vec_hits = guard.search_vector_inner(query_vec, fetch_k, ef_search)?;

        let mut fused: HashMap<String, f32> = HashMap::new();
        for (rank, hit) in bm25_hits.into_iter().enumerate() {
            *fused.entry(hit.doc_id).or_insert(0.0) += 1.0 / (k_rrf + (rank as f32 + 1.0));
        }
        for (rank, hit) in vec_hits.into_iter().enumerate() {
            *fused.entry(hit.doc_id).or_insert(0.0) += 1.0 / (k_rrf + (rank as f32 + 1.0));
        }

        let mut out: Vec<SearchHit> = fused
            .into_iter()
            .map(|(doc_id, score)| SearchHit { doc_id, score })
            .collect();
        out.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        out.truncate(top_k);
        Ok(out)
    }

    /// Update default `ef_search` for HNSW queries.
    pub fn set_ef_search(&self, ef_search: usize) {
        let mut guard = self.state.write().expect("rwlock poisoned");
        guard.config.hnsw.ef_search = ef_search;
        if let Some(base) = guard.base.as_mut() {
            base.hnsw.config.ef_search = ef_search;
        }
    }

    /// Retrieve current live document IDs (sorted deterministically).
    pub fn live_doc_ids(&self) -> Vec<String> {
        let guard = self.state.read().expect("rwlock poisoned");
        let mut ids = Vec::new();
        if let Some(base) = &guard.base {
            for (i, id) in base.doc_ids.iter().enumerate() {
                if !guard.deleted_base[i] {
                    ids.push(id.clone());
                }
            }
        }
        for id in guard.delta.keys() {
            ids.push(id.clone());
        }
        ids.sort();
        ids
    }

    pub fn stats(&self) -> EngineStats {
        let guard = self.state.read().expect("rwlock poisoned");
        let num_base_docs = guard
            .deleted_base
            .iter()
            .filter(|&&deleted| !deleted)
            .count();
        let num_delta_docs = guard.delta.len();
        let (num_terms, compressed_posting_bytes, raw_posting_bytes_est, segment_bytes) =
            match &guard.base {
                Some(b) => (
                    b.bm25.num_terms(),
                    b.posting_bytes().len(),
                    b.bm25.raw_posting_bytes_estimate(),
                    b.byte_len(),
                ),
                None => (0, 0, 0, 0),
            };
        EngineStats {
            num_docs: num_base_docs + num_delta_docs,
            num_base_docs,
            num_delta_docs,
            num_terms,
            compressed_posting_bytes,
            raw_posting_bytes_est,
            segment_bytes,
            avx2_fma: crate::simd::has_avx2_fma(),
        }
    }
}

impl EngineState {
    fn contains_live(&self, doc_id: &str) -> bool {
        if self.delta.contains_key(doc_id) {
            return true;
        }
        if let Some(base) = &self.base {
            if let Some(&idx) = base.doc_id_map.get(doc_id) {
                return !self.deleted_base[idx as usize];
            }
        }
        false
    }

    fn apply_in_memory(&mut self, op: WalOp) -> Result<()> {
        match op {
            WalOp::Upsert {
                doc_id,
                text,
                mut vector,
            } => {
                if vector.len() != self.config.hnsw.dim {
                    return Err(FerrixError::DimensionMismatch {
                        expected: self.config.hnsw.dim,
                        got: vector.len(),
                    });
                }
                if let Some(base) = &self.base {
                    if let Some(&idx) = base.doc_id_map.get(&doc_id) {
                        self.deleted_base[idx as usize] = true;
                    }
                }
                normalize_in_place(&mut vector);
                let tokens = tokenize(&text);
                let dl = tokens.len() as u32;
                let mut tf = HashMap::new();
                for t in tokens {
                    *tf.entry(t).or_insert(0) += 1;
                }
                self.delta.insert(
                    doc_id,
                    DeltaDoc {
                        text,
                        tf,
                        dl,
                        vector,
                    },
                );
            }
            WalOp::Delete { doc_id } => {
                self.delta.remove(&doc_id);
                if let Some(base) = &self.base {
                    if let Some(&idx) = base.doc_id_map.get(&doc_id) {
                        self.deleted_base[idx as usize] = true;
                    }
                }
            }
        }
        Ok(())
    }

    fn search_bm25_inner(&self, query: &str, top_k: usize) -> Vec<SearchHit> {
        if top_k == 0 {
            return Vec::new();
        }
        let mut hits: Vec<SearchHit> = Vec::new();
        let has_tombstones = self.deleted_base.iter().any(|&d| d);

        if let Some(base) = &self.base {
            let mask = if has_tombstones {
                Some(self.deleted_base.as_slice())
            } else {
                None
            };
            for (doc_id, score) in base.search_bm25(query, top_k, mask) {
                hits.push(SearchHit {
                    doc_id: base.doc_ids[doc_id as usize].clone(),
                    score,
                });
            }
        }

        if !self.delta.is_empty() {
            let q_tokens = tokenize(query);
            let base_n = self.base.as_ref().map(|b| b.doc_ids.len()).unwrap_or(0);
            let base_len = self.base.as_ref().map(|b| b.bm25.total_len).unwrap_or(0);
            let delta_len: u64 = self.delta.values().map(|d| d.dl as u64).sum();
            let total_docs = (base_n + self.delta.len()) as f64;
            let avgdl = (base_len + delta_len) as f64 / total_docs.max(1.0);

            for (doc_id, doc) in &self.delta {
                let s = score_delta_doc(
                    &q_tokens,
                    &doc.tf,
                    doc.dl,
                    total_docs,
                    avgdl,
                    |term| {
                        let base_df = self
                            .base
                            .as_ref()
                            .and_then(|b| b.bm25.term_entry(term))
                            .map(|e| e.df)
                            .unwrap_or(0);
                        let delta_df = self
                            .delta
                            .values()
                            .filter(|d| d.tf.contains_key(term))
                            .count() as u32;
                        base_df + delta_df
                    },
                    self.config.bm25,
                );
                if s > 0.0 {
                    hits.push(SearchHit {
                        doc_id: doc_id.clone(),
                        score: s,
                    });
                }
            }
        }

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        hits.truncate(top_k);
        hits
    }

    fn search_vector_inner(
        &self,
        query_vec: &[f32],
        top_k: usize,
        ef_search: Option<usize>,
    ) -> Result<Vec<SearchHit>> {
        if query_vec.len() != self.config.hnsw.dim {
            return Err(FerrixError::DimensionMismatch {
                expected: self.config.hnsw.dim,
                got: query_vec.len(),
            });
        }
        if top_k == 0 {
            return Ok(Vec::new());
        }

        let mut hits: Vec<SearchHit> = Vec::new();
        let has_tombstones = self.deleted_base.iter().any(|&d| d);

        if let Some(base) = &self.base {
            let mask = if has_tombstones {
                Some(self.deleted_base.as_slice())
            } else {
                None
            };
            for (doc_id, score) in base.hnsw.search(query_vec, top_k, ef_search, mask)? {
                hits.push(SearchHit {
                    doc_id: base.doc_ids[doc_id as usize].clone(),
                    score,
                });
            }
        }

        if !self.delta.is_empty() {
            let mut q = query_vec.to_vec();
            normalize_in_place(&mut q);
            for (doc_id, doc) in &self.delta {
                let score = dot_f32(&q, &doc.vector);
                hits.push(SearchHit {
                    doc_id: doc_id.clone(),
                    score,
                });
            }
        }

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        hits.truncate(top_k);
        Ok(hits)
    }

    fn compact_segment(&self) -> Result<SegmentData> {
        let dim = self.config.hnsw.dim;
        let mut records: Vec<(String, String, Vec<f32>)> = Vec::new();

        if let Some(base) = &self.base {
            for (i, id) in base.doc_ids.iter().enumerate() {
                if self.deleted_base[i] {
                    continue;
                }
                let vec = match &base.hnsw.vectors {
                    crate::hnsw::VectorStore::F32(buf) => buf[i * dim..(i + 1) * dim].to_vec(),
                    crate::hnsw::VectorStore::Sq8 { quantizer, codes } => {
                        quantizer.decode(&codes[i * dim..(i + 1) * dim])
                    }
                };
                records.push((id.clone(), base.doc_texts[i].clone(), vec));
            }
        }

        for (id, doc) in &self.delta {
            records.push((id.clone(), doc.text.clone(), doc.vector.clone()));
        }

        // Deterministic sort by external doc_id ensures byte-identical segment output after restart.
        records.sort_by(|a, b| a.0.cmp(&b.0));

        let mut doc_ids = Vec::with_capacity(records.len());
        let mut doc_texts = Vec::with_capacity(records.len());
        let mut vectors = Vec::with_capacity(records.len() * dim);
        for (id, text, vec) in records {
            doc_ids.push(id);
            doc_texts.push(text);
            vectors.extend_from_slice(&vec);
        }

        build_segment(&self.config, doc_ids, doc_texts, &vectors)
    }
}

fn build_segment(
    config: &EngineConfig,
    doc_ids: Vec<String>,
    doc_texts: Vec<String>,
    vectors: &[f32],
) -> Result<SegmentData> {
    if doc_ids.len() != doc_texts.len() {
        return Err(FerrixError::InvalidArgument(
            "doc_ids and doc_texts must have equal length".into(),
        ));
    }
    let dim = config.hnsw.dim;
    if vectors.len() != doc_ids.len() * dim {
        return Err(FerrixError::DimensionMismatch {
            expected: doc_ids.len() * dim,
            got: vectors.len(),
        });
    }

    let mut bm25_builder = Bm25Builder::new(config.bm25);
    for (i, text) in doc_texts.iter().enumerate() {
        bm25_builder.add_document(i as u32, text)?;
    }
    let bm25 = bm25_builder.build();
    let hnsw = HnswIndex::build(config.hnsw, vectors)?;
    Ok(SegmentData::from_in_memory(doc_ids, doc_texts, bm25, hnsw))
}

/// Helper to parse quantization mode string cleanly for bindings.
pub fn parse_quant_mode(s: &str) -> Result<QuantMode> {
    match s.to_ascii_lowercase().as_str() {
        "f32" | "fp32" | "none" => Ok(QuantMode::F32),
        "sq8" | "i8" | "u8" | "int8" => Ok(QuantMode::Sq8),
        other => Err(FerrixError::InvalidArgument(format!(
            "unsupported quantization mode '{other}' (expected 'f32' or 'sq8')"
        ))),
    }
}
