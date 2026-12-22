//! Zero-dependency hybrid search engine core library.
//!
//! Provides:
//! - Delta-encoded, VByte-compressed BM25 inverted index
//! - From-scratch HNSW graph index with SQ8 quantization and AVX2+FMA kernels
//! - Immutable CRC32-verified mmap-backed binary segments (`FRXS`)
//! - Crash-safe append-only Write-Ahead Log (WAL)
//! - Concurrent `RwLock`-protected `HybridEngine` with RRF fusion

pub mod bm25;
pub mod codec;
pub mod crc32;
pub mod engine;
pub mod error;
pub mod hnsw;
pub mod mmap;
pub mod quantize;
pub mod segment;
pub mod simd;
pub mod tokenizer;
pub mod wal;

pub use bm25::{Bm25Builder, Bm25Config, Bm25Index};
pub use engine::{parse_quant_mode, EngineConfig, EngineStats, HybridEngine, SearchHit};
pub use error::{FerrixError, Result};
pub use hnsw::{HnswConfig, HnswIndex, QuantMode};
pub use segment::SegmentData;
