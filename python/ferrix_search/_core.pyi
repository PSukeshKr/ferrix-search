from typing import Any

class FerrixEngine:
    def __init__(
        self,
        dim: int,
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
        hnsw_m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        seed: int = 42,
        quantization: str = "f32",
        rrf_k: float = 60.0,
        sync_wal: bool = True,
    ) -> None: ...
    @staticmethod
    def open(
        path: str,
        dim: int,
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
        hnsw_m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        seed: int = 42,
        quantization: str = "sq8",
        rrf_k: float = 60.0,
        sync_wal: bool = True,
    ) -> FerrixEngine: ...
    @staticmethod
    def build_bulk(
        doc_ids: list[str],
        texts: list[str],
        vectors_flat: list[float],
        dim: int,
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
        hnsw_m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        seed: int = 42,
        quantization: str = "f32",
        rrf_k: float = 60.0,
    ) -> FerrixEngine: ...
    @staticmethod
    def load_segment(path: str, rrf_k: float = 60.0) -> FerrixEngine: ...
    def save_segment(self, path: str) -> int: ...
    def upsert(self, doc_id: str, text: str, vector: list[float]) -> None: ...
    def delete(self, doc_id: str) -> bool: ...
    def checkpoint(self) -> int: ...
    def search_bm25(self, query: str, top_k: int = 10) -> list[tuple[str, float]]: ...
    def search_vector(
        self,
        query_vector: list[float],
        top_k: int = 10,
        ef_search: int | None = None,
    ) -> list[tuple[str, float]]: ...
    def search_hybrid(
        self,
        query: str,
        query_vector: list[float],
        top_k: int = 10,
        ef_search: int | None = None,
        rrf_k: float | None = None,
    ) -> list[tuple[str, float]]: ...
    def search_vector_batch(
        self,
        queries_flat: list[float],
        dim: int,
        top_k: int = 10,
        ef_search: int | None = None,
    ) -> list[list[tuple[str, float]]]: ...
    def search_bm25_batch(
        self,
        queries: list[str],
        top_k: int = 10,
    ) -> list[list[tuple[str, float]]]: ...
    def set_ef_search(self, ef_search: int) -> None: ...
    def live_doc_ids(self) -> list[str]: ...
    def stats(self) -> dict[str, Any]: ...

def cpu_has_avx2_fma() -> bool: ...
