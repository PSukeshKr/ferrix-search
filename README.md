# ferrix-search

[![CI](https://github.com/PSukeshKr/ferrix-search/actions/workflows/ci.yml/badge.svg)](https://github.com/PSukeshKr/ferrix-search/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/PSukeshKr/ferrix-search)](https://github.com/PSukeshKr/ferrix-search/releases)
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

## Quickstart (3 Verified Ways to Build & Test)

### Option A — Prebuilt Wheel (no Rust toolchain needed, fastest)
Prebuilt `cp39-abi3` wheels (works on Python 3.9–3.14) are attached to [`v0.2.0`](https://github.com/PSukeshKr/ferrix-search/releases/tag/v0.2.0) and smoke-tested on **Linux `x86_64`**, **macOS `arm64`**, and **Windows `x64`** without Rust installed.

```bash
git clone https://github.com/PSukeshKr/ferrix-search.git && cd ferrix-search
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Linux x86_64 (387 KB):
python -m pip install "https://github.com/PSukeshKr/ferrix-search/releases/download/v0.2.0/ferrix_search-0.2.0-cp39-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl" pytest numpy
# macOS Apple Silicon (354 KB):
python -m pip install "https://github.com/PSukeshKr/ferrix-search/releases/download/v0.2.0/ferrix_search-0.2.0-cp39-abi3-macosx_11_0_arm64.whl" pytest numpy
# Windows x64 (274 KB):
python -m pip install "https://github.com/PSukeshKr/ferrix-search/releases/download/v0.2.0/ferrix_search-0.2.0-cp39-abi3-win_amd64.whl" pytest numpy

python examples/quickstart.py && pytest tests
```

### Option B — Docker (no local Python or Rust needed)

```bash
docker build -t ferrix-search .
docker run --rm -p 8080:8080 ferrix-search
# In another shell:
curl http://127.0.0.1:8080/health
curl -X POST http://127.0.0.1:8080/search -H "Content-Type: application/json" -d '{"query":"rust","top_k":3}'
```

### Option C — Build From Source (requires Rust 1.78+ & Python 3.9+)

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install ".[dev]"
cargo test -p ferrix-core && python examples/quickstart.py && pytest --cov=ferrix_search
```

> **Troubleshooting:** Run `cargo test -p ferrix-core` (not `cargo test --workspace`), because `ferrix-py` is a Python `cdylib` (`extension-module`) verified via `pytest`. If you are on Ubuntu 24.04+ and see `externally-managed-environment`, create a `.venv` first as shown above.

```python
from ferrix_search import FerrixEngine

engine = FerrixEngine.open("./data/index", dim=384, quantization="sq8")
engine.upsert("doc-1", "delta encoded vbyte posting lists", [0.1] * 384)
engine.checkpoint()
hits = engine.search_hybrid("vbyte postings", [0.1] * 384, top_k=5)
```

## Benchmarks (BEIR SciFact, CPU)

All numbers below are measured single-threaded (`faiss.omp_set_num_threads(1)`, 5-run average over 300 queries) on **BEIR SciFact** (5,183 scientific abstracts, 300 test queries, `BAAI/bge-small-en-v1.5` 384-d L2-normalized embeddings). Exact reproducible data is committed in [`eval/results.json`](eval/results.json) (commit `445f9c8`).

**Environment:** `Linux-7.0.0-1024-azure-x86_64-with-glibc2.43` · AMD Ryzen 5 7530U · 15.6 GB RAM · AVX2+FMA enabled (`avx2_fma: true`) · seed `42` · generated via [`.github/workflows/benchmark.yml`](.github/workflows/benchmark.yml).

![BEIR SciFact Recall@10 vs QPS Pareto Curve](docs/benchmarks/scifact_pareto.png)

### Lexical BM25 (`ferrix-search` vs `rank_bm25`)

| Engine | QPS (single-thread) | Recall@10 | nDCG@10 | MRR@10 | Posting Bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rank_bm25` (`BM25Okapi`) | 81.7 | 0.7790 | 0.6549 | 0.6212 | — |
| **`ferrix-search` (delta+VByte)** | **2,871.1 (35.1×)** | **0.7876** | **0.6634** | **0.6309** | **1.39 MB** (3.65× vs 5.07 MB raw) |

### Dense HNSW (`ferrix-search` vs `faiss-cpu`, `M=16`, `efConstruction=200`)

| Engine | Build Time | Peak RSS Δ | Cold Load | On-Disk Size | `ef=128` QPS | `ef=128` ANN R@10 | `ef=256` QPS | `ef=256` ANN R@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `faiss-cpu` `IndexHNSWFlat` | **889.7 ms** | 0.06 MB\* | **1.18 ms** | **8.30 MB** | 7,952.8 | 0.9993 | 4,635.1 | **1.0000** |
| `ferrix-search` HNSW `f32` | 2,097.5 ms | 37.60 MB | 65.81 ms | 18.07 MB† | 7,120.9 | **0.9997** | 4,504.1 | **1.0000** |
| `ferrix-search` HNSW `SQ8` | 1,931.2 ms | **5.82 MB** | 43.61 ms | 12.38 MB† | **10,248.7** | 0.9890 | **5,992.9** | 0.9897 |

_\*FAISS `IndexHNSWFlat` RSS delta appears near zero because freed pages from the preceding `IndexFlatIP` + Python allocator arena stayed resident in the same process._
_†`FRXS` segments store raw document texts + BM25 posting lists alongside the HNSW graph and vectors so compaction rebuilds losslessly from disk without an external doc store._

### Full Pareto Sweep (`ann_recall@10` vs QPS)

| `ef_search` | FAISS Flat QPS (R@10) | ferrix `f32` QPS (R@10) | ferrix `SQ8` QPS (R@10) |
| ---: | ---: | ---: | ---: |
| 16 | 43,063.0 (0.9410) | 28,621.4 (0.9710) | 35,694.5 (0.9650) |
| 32 | 25,560.9 (0.9837) | 19,318.4 (0.9907) | 25,481.8 (0.9820) |
| 64 | 14,640.8 (0.9967) | 11,933.9 (0.9980) | 16,578.0 (0.9880) |
| 128 | 7,952.8 (0.9993) | 7,120.9 (0.9997) | 10,248.7 (0.9890) |
| 256 | 4,635.1 (1.0000) | 4,504.1 (1.0000) | 5,992.9 (0.9897) |

### End-to-End IR Quality (SciFact `qrels`, top-10)

| Mode | Recall@10 | nDCG@10 | MRR@10 |
| --- | ---: | ---: | ---: |
| Ground truth (`faiss.IndexFlatIP`) | 0.8452 | 0.7201 | 0.6846 |
| BM25 only (`ferrix-search`) | 0.7876 | 0.6634 | 0.6309 |
| Hybrid RRF (`ferrix f32`, `ef=128`, `k=60`) | 0.8446 | 0.7143 | 0.6774 |
| **Hybrid RRF (`ferrix SQ8`, `ef=128`, `k=60`)** | **0.8479** | 0.7152 | 0.6777 |

## Limitations and Failure Analysis
- **No Product Quantization (PQ):** Intentionally cut per [ADR 0003](docs/decisions/0003-hnsw-sq8-no-pq.md); SQ8 captures the cleanest 4× memory win without k-means codebook training overhead.
- **Cold-start load is slower than FAISS (`43.6 ms` vs `1.18 ms`):** `FRXS` runs a full-file CRC32 check and eagerly parses raw doc strings, the BM25 term dictionary `HashMap`, HNSW adjacency lists, and vector buffers out of the mmap. Posting lists themselves are read zero-copy straight from mapped pages.
- **Not designed to beat FAISS at high-`ef` / low-`ef` `f32`:** At `ef=16`, FAISS Flat is 1.5× faster than `ferrix f32` (though `ferrix f32` hits higher recall: `0.971` vs `0.941` due to Algorithm 4 neighbor pruning). At `ef=128–256`, `ferrix SQ8` edges out `faiss-cpu IndexHNSWFlat` by cutting memory bandwidth 4×, trading ~1.0 point of ANN Recall@10 (`0.989` vs `0.999`).
- **Disk size includes raw text:** `FRXS` bundles raw texts for lossless checkpoint compaction (`12.38 MB` SQ8 / `18.07 MB` f32 vs `8.30 MB` vector-only FAISS).
- **Single-writer delta buffer:** Heavy concurrent writes serialize behind `RwLock::write`; reads scale in parallel with the GIL released.
- **No block-SIMD posting compression / skip lists:** Linear VByte decoding is fast at 5K–100K docs; multi-million-doc corpora would need BP128 / StreamVByte blocks and WAND pruning.

## Postmortem
_Real measured findings from CI and benchmark runs (no fabricated metrics)._
- **SQ8 HNSW build bottleneck (8.38× speedup):**
  - *Symptom:* In the first BEIR SciFact benchmark run (commit `3328a09`), `ferrix_hnsw_sq8` took **16,176.9 ms** to build vs **2,072.2 ms** for `ferrix_hnsw_f32` (**7.8× slower**).
  - *Root cause:* During Algorithm 4 neighbor pruning in `insert_node()`, `dist_nodes()` called scalar `Sq8Quantizer::score_codes()`, dequantizing both `u8` vectors element-by-element inside the hot construction loop with zero SIMD.
  - *Fix & trade-off:* Retained the transient normalized `f32` buffer during `HnswIndex::build()`, switched construction comparisons to AVX2+FMA `dot_f32`, and encoded/dropped the `f32` buffer once the graph finished building (zero extra steady-state memory, identical segment format).
  - *Measured result (commit `445f9c8`):* SQ8 build time dropped from **16,176.9 ms → 1,931.2 ms** (**8.38× faster**), while keeping `5.82 MB` RSS delta and identical `0.9890` ANN Recall@10 at `ef=128`.
- **Host security policy during local build:** Windows Smart App Control blocked unsigned `rustup-init.exe`, `pyarrow.lib`, and `faiss._swigfaiss` DLLs locally, and WSL2 had no outbound network access. Rather than bypassing host security controls, Rust builds, `proptest` fuzzing, Linux+Windows CI matrix checks, and BEIR SciFact benchmarks were executed on public GitHub Actions runners ([`ci.yml`](.github/workflows/ci.yml), [`benchmark.yml`](.github/workflows/benchmark.yml)).
- **1–2 ULP float drift caught by `proptest`:** The property test `wal_crash_recovery_arbitrary_ops_and_tail_truncation` flagged a 1–2 ULP mismatch in the last 16 bytes when re-checkpointing a reloaded `FRXS` segment. Root cause: `normalize_in_place()` unconditionally divided already-unit vectors by `sqrt(dot(v, v))`, drifting the mantissa across restarts. Fix: skip re-normalization when `|norm_sq - 1.0| <= 1e-6`, preserving bit-exact IEEE 754 reload across arbitrary checkpoints.
- **Idempotent SQ8 `checkpoint()` fast path caught by `examples/quickstart.py`:** Running `checkpoint()` twice on a clean `SQ8` segment without mutations decoded and lossily re-quantized the vectors, altering the segment bytes. Fix: short-circuit `checkpoint()` when `delta` and `deleted_base` are empty and `segment.frxs` already exists (`O(1)`, zero re-quantization, byte-identical segment preserved).

## Design Decisions
- [ADR 0001: Rust + PyO3 with a Zero-Dependency Core Crate](docs/decisions/0001-rust-pyo3-zero-dep-core.md)
- [ADR 0002: Delta-Encoded Interleaved VByte Posting Lists & Lucene BM25](docs/decisions/0002-delta-vbyte-bm25.md)
- [ADR 0003: From-Scratch HNSW with Asymmetric SQ8 (and Deferring PQ)](docs/decisions/0003-hnsw-sq8-no-pq.md)
- [ADR 0004: Immutable `FRXS` mmap Segments, CRC-Framed WAL, and `RwLock`](docs/decisions/0004-mmap-segment-wal-concurrency.md)

## License
MIT — see [LICENSE](LICENSE).
