# ADR 0002: Delta-Encoded Interleaved VByte Posting Lists & Lucene BM25

## Status
Accepted

## Context
An inverted index needs compact posting storage without sacrificing single-pass scoring speed.

## Decision
- Store postings per term as strictly ascending doc IDs with interleaved `(delta_doc_id, tf)` pairs encoded with 7-bit continuation-bit VByte (LEB128-style).
- Sort the term dictionary lexicographically at segment build time for byte-identical serialization across restarts.
- Use Lucene-style non-negative IDF: `ln(1 + (N - df + 0.5) / (df + 0.5))` with `k1 = 1.2`, `b = 0.75`.

## Consequences
- Interleaving `delta` and `tf` keeps both values on the same cache line during term-at-a-time scoring, with zero heap allocation per posting decode.
- Unlike classic Robertson–Spärck Jones IDF in `rank_bm25` (which can go negative on terms appearing in >50% of documents), Lucene IDF stays strictly non-negative. This slightly changes raw score magnitudes and is documented in benchmark comparisons.
- Trade-off: no block-level SIMD compression (e.g., BP128 / StreamVByte) or skip pointers yet; linear posting decode is fast at 5K–100K docs.
