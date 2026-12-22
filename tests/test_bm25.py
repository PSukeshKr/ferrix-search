import math

from ferrix_search import FerrixEngine


def test_bm25_basic_ranking() -> None:
    docs = [
        ("d0", "the quick brown fox jumps over the lazy dog"),
        ("d1", "rust inverted index delta vbyte compressed posting lists bm25"),
        ("d2", "hybrid search combining bm25 lexical scoring with hnsw vector graph"),
    ]
    eng = FerrixEngine.build_bulk(
        doc_ids=[d[0] for d in docs],
        texts=[d[1] for d in docs],
        vectors_flat=[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        dim=4,
    )
    hits = eng.search_bm25("rust vbyte bm25", top_k=3)
    assert len(hits) == 2
    assert hits[0][0] == "d1"
    assert hits[0][1] > hits[1][1]
    assert all(math.isfinite(s) and s > 0 for _, s in hits)


def test_bm25_empty_and_unknown_query() -> None:
    eng = FerrixEngine.build_bulk(
        doc_ids=["a", "b"],
        texts=["alpha beta", "gamma delta"],
        vectors_flat=[1.0, 0.0, 0.0, 1.0],
        dim=2,
    )
    assert eng.search_bm25("", top_k=5) == []
    assert eng.search_bm25("nonexistentterm", top_k=5) == []
    stats = eng.stats()
    assert stats["num_docs"] == 2
    assert stats["compressed_posting_bytes"] > 0
