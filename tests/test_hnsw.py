import numpy as np
import pytest

from ferrix_search import FerrixEngine, cpu_has_avx2_fma


@pytest.mark.parametrize("quantization", ["f32", "sq8"])
def test_hnsw_recall_and_dimension_validation(quantization: str) -> None:
    rng = np.random.default_rng(7)
    n, dim, nq = 250, 32, 20
    docs = rng.normal(size=(n, dim)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries = rng.normal(size=(nq, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    eng = FerrixEngine.build_bulk(
        doc_ids=[f"doc-{i}" for i in range(n)],
        texts=[f"item {i}" for i in range(n)],
        vectors_flat=docs.reshape(-1).tolist(),
        dim=dim,
        hnsw_m=16,
        ef_construction=128,
        ef_search=64,
        quantization=quantization,
    )

    sims = queries @ docs.T
    recalls = []
    batch = eng.search_vector_batch(queries.reshape(-1).tolist(), dim=dim, top_k=10, ef_search=64)
    for i, hits in enumerate(batch):
        exact = {f"doc-{idx}" for idx in np.argsort(-sims[i])[:10]}
        got = {doc_id for doc_id, _ in hits}
        recalls.append(len(exact & got) / 10.0)

    assert np.mean(recalls) >= 0.85
    assert isinstance(cpu_has_avx2_fma(), bool)

    with pytest.raises(ValueError, match="dimension mismatch"):
        eng.search_vector([1.0, 2.0], top_k=5)
