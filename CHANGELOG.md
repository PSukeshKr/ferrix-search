# Changelog

All notable changes to this project will be documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-22
### Added
- Zero-dependency `ferrix-core` Rust crate implementing:
  - Delta-encoded, interleaved VByte-compressed inverted index with Lucene-style Okapi BM25 scoring.
  - From-scratch HNSW graph index (Malkov & Yashunin 2018) with Algorithm 4 heuristic pruning and tombstone filtering.
  - Asymmetric per-dimension scalar quantization (`SQ8`) for 4x vector compression.
  - AVX2+FMA `f32`, squared L2, asymmetric `f32 x u8`, and exact `i8` dot-product kernels with runtime dispatch and scalar fallback.
  - Cross-platform zero-dependency read-only `mmap` wrapper (Win32 + Unix).
  - Deterministic, CRC32-verified immutable `FRXS` binary segment format.
  - Append-only CRC32-framed WAL with torn-tail truncation replay.
  - `RwLock`-protected `HybridEngine` with Reciprocal Rank Fusion (RRF).
- `ferrix-py` PyO3 (`abi3-py39`) bindings releasing the GIL during build, checkpoint, and search.
- Typed `pydantic-settings` config, JSON structured logging with request IDs, and minimal `/health` + `/search` HTTP server.
- Property-based tests (`proptest`) covering codecs, SIMD parity, SQ8 error bounds, WAL crash recovery, and byte-identical segment reloads.
- Reproducible BEIR SciFact benchmark suite against `rank_bm25` and `faiss-cpu`, with Pareto plot and versioned `eval/results.json`.
- Multi-stage non-root `Dockerfile`, GitHub Actions CI, Dependabot, pre-commit config, ADRs, and community templates.
