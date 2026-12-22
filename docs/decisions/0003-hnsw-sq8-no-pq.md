# ADR 0003: From-Scratch HNSW with Asymmetric SQ8 (and Deferring PQ)

## Status
Accepted

## Context
Dense retrieval needs sub-linear ANN search with lower memory footprint than flat `f32`, plus AVX2 SIMD acceleration with safe scalar fallback.

## Decision
- Implement HNSW (Malkov & Yashunin 2018) with Algorithm 4 heuristic neighbor selection (`keep_pruned_connections = true`), generation-stamped visited buffers, and tombstone-aware search filtering.
- Implement asymmetric per-dimension scalar quantization (**SQ8**: `u8` codes with per-dim `mins` and `scales`), compressing vectors 4× while keeping queries in full `f32` precision (`dot(q, mins) + dot(q * scales, codes_u8)`).
- Dispatch `f32` dot product, squared L2, asymmetric `f32 × u8`, and exact `i8` dot product kernels to AVX2+FMA at runtime via `is_x86_feature_detected!`, falling back cleanly to 4-way unrolled scalar code.
- **Explicitly defer Product Quantization (PQ):** SQ8 captures the biggest clean memory win (4×) with minimal recall loss and zero k-means training complexity; PQ is only justified at multi-million vector scale where 8×–32× compression matters.

## Consequences
- Clean, reproducible build times without codebook training variance.
- Honest performance expectation: FAISS (`IndexHNSWFlat`) uses heavily tuned C++ cache-prefetching, flat contiguous graph storage, and SIMD distance tables, so `ferrix-search` focuses on measuring the real gap rather than claiming to beat FAISS.
