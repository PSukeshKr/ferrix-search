"""Runnable zero-extra-dependency demo: BM25, HNSW (SQ8), Hybrid RRF, WAL, and mmap reload."""

from __future__ import annotations

import tempfile
from pathlib import Path

from ferrix_search import FerrixEngine, cpu_has_avx2_fma

DOCS: list[tuple[str, str, list[float]]] = [
    (
        "doc-bm25",
        "delta encoded variable byte compressed posting lists with okapi bm25 scoring",
        [0.95, 0.25, 0.05, 0.05],
    ),
    (
        "doc-hnsw",
        "hierarchical navigable small world graph with scalar int8 quantization and avx2",
        [0.10, 0.95, 0.20, 0.05],
    ),
    (
        "doc-wal",
        "immutable memory mapped binary segment with crc32 checksum and write ahead log",
        [0.05, 0.15, 0.95, 0.10],
    ),
    (
        "doc-removed",
        "obsolete temporary document deleted before checkpoint compaction",
        [0.90, 0.10, 0.10, 0.90],
    ),
]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ferrix_demo_") as tmp:
        idx_dir = Path(tmp) / "index"
        engine = FerrixEngine.open(str(idx_dir), dim=4, quantization="sq8", sync_wal=False)

        for doc_id, text, vec in DOCS:
            engine.upsert(doc_id, text, vec)
        engine.delete("doc-removed")

        seg_bytes_1 = engine.checkpoint()
        seg_v1 = (idx_dir / "segment.frxs").read_bytes()

        # Reopen from immutable mmap segment to verify persistence and byte-identical reload.
        reloaded = FerrixEngine.open(str(idx_dir), dim=4, quantization="sq8", sync_wal=False)
        reloaded.checkpoint()
        seg_v2 = (idx_dir / "segment.frxs").read_bytes()
        assert seg_v1 == seg_v2, "segment reload was not byte-identical"

        bm25_hits = reloaded.search_bm25("bm25 posting lists", top_k=2)
        vec_hits = reloaded.search_vector([0.1, 0.95, 0.2, 0.0], top_k=2)
        hybrid_hits = reloaded.search_hybrid(
            "compressed graph wal",
            [0.4, 0.6, 0.4, 0.0],
            top_k=3,
        )
        stats = reloaded.stats()

        print(f"ferrix-search demo OK | avx2_fma={cpu_has_avx2_fma()} | segment={seg_bytes_1} B")
        print(f"Live docs: {reloaded.live_doc_ids()}")
        print(f"BM25 hits:   {bm25_hits}")
        print(f"HNSW hits:   {vec_hits}")
        print(f"Hybrid RRF:  {hybrid_hits}")
        print(
            f"Postings:    {stats['compressed_posting_bytes']} B compressed "
            f"(vs ~{stats['raw_posting_bytes_est']} B raw)"
        )
        assert "doc-removed" not in reloaded.live_doc_ids()
        assert bm25_hits[0][0] == "doc-bm25"
        assert vec_hits[0][0] == "doc-hnsw"


if __name__ == "__main__":
    main()
