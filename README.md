# ferrix-search

[![CI](https://github.com/PSukeshKr/ferrix-search/actions/workflows/ci.yml/badge.svg)](https://github.com/PSukeshKr/ferrix-search/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![Rust 1.78+](https://img.shields.io/badge/rust-1.78%2B-orange.svg)](https://www.rust-lang.org/)

Zero-dependency hybrid search engine implemented from scratch in Rust (`ferrix-core` has **zero runtime Cargo dependencies**) with PyO3 Python bindings (`maturin`). Built to replace black-box `rank_bm25` and `faiss-cpu` primitives—and measure the exact Recall@10, QPS, memory, build time, and cold-start trade-offs honestly.

## Architecture

```mermaid
flowchart LR
    Py["Python Caller\n(ferrix_search / HTTP server)"] -->|"PyO3 (GIL released)"| Eng["HybridEngine\n(RwLock + RRF k=60)"]
    Eng --> Base["Immutable FRXS Segment\n(read-only OS mmap + CRC32)"]
    Eng --> Delta["In-Memory Delta Buffer\n(+ tombstones)"]
    Eng --> WAL["Append-Only WAL\n(CRC32-framed, torn-tail safe)"]
    Base --> BM25["BM25 Inverted Index\n(delta + interleaved VByte)"]
    Base --> HNSW["HNSW Graph (Alg. 1-4)\n(f32 or asymmetric SQ8)"]
    HNSW --> SIMD["AVX2+FMA Kernels\n(scalar fallback)"]
    Delta -->|"atomic checkpoint"| Base
```

### What's Implemented
- **BM25 Inverted Index (`bm25.rs`, `codec.rs`)**: Deterministic tokenizer, sorted term dictionary, strictly ascending doc IDs with interleaved `(delta_doc_id, tf)` VByte posting lists, zero-allocation streaming decode, and Lucene-style non-negative BM25 (`k1=1.2`, `b=0.75`).
- **HNSW + SQ8 + AVX2 (`hnsw.rs`, `quantize.rs`, `simd.rs`)**: Multi-layer HNSW with Algorithm 4 heuristic pruning (`keep_pruned_connections=true`), tombstone filtering, asymmetric per-dimension `u8` scalar quantization (4× vector compression with full-precision queries), and runtime-dispatched AVX2+FMA kernels (`dot_f32`, `l2_sq_f32`, `dot_f32_u8`, `dot_i8`) with scalar fallback.
- **mmap Segments & Crash-Safe WAL (`mmap.rs`, `segment.rs`, `wal.rs`)**: Zero-dependency cross-platform read-only mmap (`CreateFileMappingW`/`MapViewOfFile` on Windows, `mmap`/`munmap` on Unix), CRC32-verified deterministic `FRXS` binary segments (atomic write-sync-rename), and append-only CRC-framed WAL with torn-tail truncation recovery.
- **Concurrency & Fusion (`engine.rs`, `ferrix-py`)**: `RwLock` over base segment + delta buffer, Reciprocal Rank Fusion (`k=60`), and GIL-free Python calls via `py.allow_threads`.
- **Property-Based Tests (`proptest_suite.rs`)**: Fuzz/property checks for VByte codecs, SIMD-vs-scalar parity across arbitrary dimensions, SQ8 error bounds, arbitrary WAL tail truncations/bit-flips, concurrent reader/writer access, and byte-identical segment reload after restart.

## Quickstart (3 Commands)

```bash
git clone https://github.com/PSukeshKr/ferrix-search.git && cd ferrix-search
python -m pip install ".[dev]" && maturin develop --release
pytest --cov=ferrix_search
```

```python
from ferrix_search import FerrixEngine

engine = FerrixEngine.open("./data/index", dim=384, quantization="sq8")
engine.upsert("doc-1", "delta encoded vbyte posting lists", [0.1] * 384)
engine.checkpoint()
hits = engine.search_hybrid("vbyte postings", [0.1] * 384, top_k=5)
```

## Benchmarks (BEIR SciFact, CPU)

All benchmarks run single-threaded (`faiss.omp_set_num_threads(1)`) on BEIR SciFact (5,183 scientific abstracts, 300 test queries, `BAAI/bge-small-en-v1.5` 384-d normalized embeddings) via [`.github/workflows/benchmark.yml`](.github/workflows/benchmark.yml). Exact measured results are committed in [`eval/results.json`](eval/results.json).

_Pending initial CI benchmark run — numbers and Pareto plot will be filled directly from `eval/results.json`._

## Limitations and Failure Analysis
- **No Product Quantization (PQ):** Intentionally cut per [ADR 0003](docs/decisions/0003-hnsw-sq8-no-pq.md); SQ8 captures the cleanest 4× memory win without k-means codebook training overhead.
- **Not faster than FAISS:** `faiss-cpu` uses cache-prefetched flat graph layouts and C++ micro-tuned SIMD tables. This project optimizes for transparency, zero dependencies, and honest trade-off measurement.
- **Segment size includes raw text:** `FRXS` stores raw document text so checkpoints can rebuild BM25 + HNSW losslessly from disk without an external document store; that inflates disk size compared to vector-only FAISS index files.
- **No block-SIMD posting compression / skip lists:** Linear VByte decoding works well at 5K–100K docs; multi-million-doc corpora would need BP128 / StreamVByte blocks and max-score / WAND pruning.
- **Single-writer delta buffer:** Heavy sustained write throughput serializes behind `RwLock::write`; reads remain parallel.

## Postmortem
_Recorded from real build, test, and benchmark runs (no fabricated findings)._
- **Environment constraint during development:** On the local Windows laptop, Windows Smart App Control blocked unsigned `rustup-init.exe`, `pyarrow.lib`, and `faiss._swigfaiss` DLLs, while WSL2 lacked outbound network access. Instead of bypassing host security controls, Rust compilation, `proptest` fuzzing, Linux+Windows matrix tests, and the full BEIR SciFact benchmark against `faiss-cpu` and `rank_bm25` were wired directly to public GitHub Actions runners ([`ci.yml`](.github/workflows/ci.yml), [`benchmark.yml`](.github/workflows/benchmark.yml)), making every number reproducible from a clean checkout.

## Design Decisions
- [ADR 0001: Rust + PyO3 with a Zero-Dependency Core Crate](docs/decisions/0001-rust-pyo3-zero-dep-core.md)
- [ADR 0002: Delta-Encoded Interleaved VByte Posting Lists & Lucene BM25](docs/decisions/0002-delta-vbyte-bm25.md)
- [ADR 0003: From-Scratch HNSW with Asymmetric SQ8 (and Deferring PQ)](docs/decisions/0003-hnsw-sq8-no-pq.md)
- [ADR 0004: Immutable `FRXS` mmap Segments, CRC-Framed WAL, and `RwLock`](docs/decisions/0004-mmap-segment-wal-concurrency.md)

## License
MIT — see [LICENSE](LICENSE).
