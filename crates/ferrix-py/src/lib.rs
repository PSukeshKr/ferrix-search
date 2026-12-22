// PyO3 0.22 `#[pymethods]` expands `?` into a redundant `PyErr::from` on modern clippy.
#![allow(clippy::useless_conversion)]

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use ferrix_core::bm25::Bm25Config;
use ferrix_core::engine::{parse_quant_mode, EngineConfig, HybridEngine};
use ferrix_core::error::FerrixError;
use ferrix_core::hnsw::HnswConfig;
use ferrix_core::simd::has_avx2_fma;

fn map_err(err: FerrixError) -> PyErr {
    match err {
        FerrixError::InvalidArgument(msg) => PyValueError::new_err(msg),
        FerrixError::DimensionMismatch { expected, got } => PyValueError::new_err(format!(
            "dimension mismatch: expected {expected}, got {got}"
        )),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

/// Zero-dependency Rust hybrid search engine exposed to Python (GIL released during build/search).
#[pyclass(name = "FerrixEngine")]
struct PyFerrixEngine {
    inner: HybridEngine,
}

#[pymethods]
impl PyFerrixEngine {
    #[new]
    #[pyo3(signature = (
        dim,
        bm25_k1 = 1.2,
        bm25_b = 0.75,
        hnsw_m = 16,
        ef_construction = 200,
        ef_search = 64,
        seed = 42,
        quantization = "f32",
        rrf_k = 60.0,
        sync_wal = true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        dim: usize,
        bm25_k1: f32,
        bm25_b: f32,
        hnsw_m: usize,
        ef_construction: usize,
        ef_search: usize,
        seed: u64,
        quantization: &str,
        rrf_k: f32,
        sync_wal: bool,
    ) -> PyResult<Self> {
        let quant_mode = parse_quant_mode(quantization).map_err(map_err)?;
        let cfg = EngineConfig {
            bm25: Bm25Config {
                k1: bm25_k1,
                b: bm25_b,
            },
            hnsw: HnswConfig {
                dim,
                m: hnsw_m,
                ef_construction,
                ef_search,
                seed,
                quant_mode,
            },
            rrf_k,
            sync_wal,
        };
        let inner = HybridEngine::new(cfg).map_err(map_err)?;
        Ok(Self { inner })
    }

    /// Open a persistent engine directory (loads mmap `segment.frxs` and replays `wal.log`).
    #[staticmethod]
    #[pyo3(signature = (
        path,
        dim,
        bm25_k1 = 1.2,
        bm25_b = 0.75,
        hnsw_m = 16,
        ef_construction = 200,
        ef_search = 64,
        seed = 42,
        quantization = "sq8",
        rrf_k = 60.0,
        sync_wal = true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn open(
        py: Python<'_>,
        path: String,
        dim: usize,
        bm25_k1: f32,
        bm25_b: f32,
        hnsw_m: usize,
        ef_construction: usize,
        ef_search: usize,
        seed: u64,
        quantization: &str,
        rrf_k: f32,
        sync_wal: bool,
    ) -> PyResult<Self> {
        let quant_mode = parse_quant_mode(quantization).map_err(map_err)?;
        let cfg = EngineConfig {
            bm25: Bm25Config {
                k1: bm25_k1,
                b: bm25_b,
            },
            hnsw: HnswConfig {
                dim,
                m: hnsw_m,
                ef_construction,
                ef_search,
                seed,
                quant_mode,
            },
            rrf_k,
            sync_wal,
        };
        let inner = py
            .allow_threads(|| HybridEngine::open(path, cfg))
            .map_err(map_err)?;
        Ok(Self { inner })
    }

    /// Bulk-build an engine from parallel lists and a flat `f32` vector buffer (`n * dim`).
    #[staticmethod]
    #[pyo3(signature = (
        doc_ids,
        texts,
        vectors_flat,
        dim,
        bm25_k1 = 1.2,
        bm25_b = 0.75,
        hnsw_m = 16,
        ef_construction = 200,
        ef_search = 64,
        seed = 42,
        quantization = "f32",
        rrf_k = 60.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn build_bulk(
        py: Python<'_>,
        doc_ids: Vec<String>,
        texts: Vec<String>,
        vectors_flat: Vec<f32>,
        dim: usize,
        bm25_k1: f32,
        bm25_b: f32,
        hnsw_m: usize,
        ef_construction: usize,
        ef_search: usize,
        seed: u64,
        quantization: &str,
        rrf_k: f32,
    ) -> PyResult<Self> {
        let quant_mode = parse_quant_mode(quantization).map_err(map_err)?;
        let cfg = EngineConfig {
            bm25: Bm25Config {
                k1: bm25_k1,
                b: bm25_b,
            },
            hnsw: HnswConfig {
                dim,
                m: hnsw_m,
                ef_construction,
                ef_search,
                seed,
                quant_mode,
            },
            rrf_k,
            sync_wal: true,
        };
        let inner = py
            .allow_threads(|| HybridEngine::build_bulk(cfg, doc_ids, texts, &vectors_flat))
            .map_err(map_err)?;
        Ok(Self { inner })
    }

    /// Load a standalone immutable `FRXS` binary segment via OS mmap.
    #[staticmethod]
    #[pyo3(signature = (path, rrf_k = 60.0))]
    fn load_segment(py: Python<'_>, path: String, rrf_k: f32) -> PyResult<Self> {
        let inner = py
            .allow_threads(|| HybridEngine::load_segment(path, rrf_k))
            .map_err(map_err)?;
        Ok(Self { inner })
    }

    /// Persist the engine into an immutable `FRXS` segment file.
    fn save_segment(&self, py: Python<'_>, path: String) -> PyResult<u64> {
        py.allow_threads(|| self.inner.save_segment(path))
            .map_err(map_err)
    }

    /// Insert or update a single document (WAL-logged when directory-backed).
    fn upsert(
        &self,
        py: Python<'_>,
        doc_id: String,
        text: String,
        vector: Vec<f32>,
    ) -> PyResult<()> {
        py.allow_threads(|| self.inner.upsert(doc_id, text, vector))
            .map_err(map_err)
    }

    /// Delete a document by ID (WAL-logged when directory-backed).
    fn delete(&self, py: Python<'_>, doc_id: String) -> PyResult<bool> {
        py.allow_threads(|| self.inner.delete(doc_id))
            .map_err(map_err)
    }

    /// Compact base segment + WAL delta atomically and truncate the WAL.
    fn checkpoint(&self, py: Python<'_>) -> PyResult<u64> {
        py.allow_threads(|| self.inner.checkpoint())
            .map_err(map_err)
    }

    /// BM25 lexical search returning `(doc_id, score)` tuples.
    #[pyo3(signature = (query, top_k = 10))]
    fn search_bm25(&self, py: Python<'_>, query: String, top_k: usize) -> Vec<(String, f32)> {
        py.allow_threads(|| {
            self.inner
                .search_bm25(&query, top_k)
                .into_iter()
                .map(|h| (h.doc_id, h.score))
                .collect()
        })
    }

    /// HNSW approximate vector search returning `(doc_id, cosine_similarity)` tuples.
    #[pyo3(signature = (query_vector, top_k = 10, ef_search = None))]
    fn search_vector(
        &self,
        py: Python<'_>,
        query_vector: Vec<f32>,
        top_k: usize,
        ef_search: Option<usize>,
    ) -> PyResult<Vec<(String, f32)>> {
        py.allow_threads(|| self.inner.search_vector(&query_vector, top_k, ef_search))
            .map(|hits| hits.into_iter().map(|h| (h.doc_id, h.score)).collect())
            .map_err(map_err)
    }

    /// Hybrid BM25 + HNSW search fused via Reciprocal Rank Fusion (RRF).
    #[pyo3(signature = (query, query_vector, top_k = 10, ef_search = None, rrf_k = None))]
    fn search_hybrid(
        &self,
        py: Python<'_>,
        query: String,
        query_vector: Vec<f32>,
        top_k: usize,
        ef_search: Option<usize>,
        rrf_k: Option<f32>,
    ) -> PyResult<Vec<(String, f32)>> {
        py.allow_threads(|| {
            self.inner
                .search_hybrid(&query, &query_vector, top_k, ef_search, rrf_k)
        })
        .map(|hits| hits.into_iter().map(|h| (h.doc_id, h.score)).collect())
        .map_err(map_err)
    }

    /// Batch vector search (single GIL release) for low-overhead Python benchmarking.
    #[pyo3(signature = (queries_flat, dim, top_k = 10, ef_search = None))]
    fn search_vector_batch(
        &self,
        py: Python<'_>,
        queries_flat: Vec<f32>,
        dim: usize,
        top_k: usize,
        ef_search: Option<usize>,
    ) -> PyResult<Vec<Vec<(String, f32)>>> {
        if dim == 0 || queries_flat.len() % dim != 0 {
            return Err(PyValueError::new_err(
                "queries_flat length must be divisible by dim",
            ));
        }
        let n_q = queries_flat.len() / dim;
        py.allow_threads(|| {
            let mut out = Vec::with_capacity(n_q);
            for i in 0..n_q {
                let q = &queries_flat[i * dim..(i + 1) * dim];
                let hits = self
                    .inner
                    .search_vector(q, top_k, ef_search)
                    .map_err(map_err)?;
                out.push(hits.into_iter().map(|h| (h.doc_id, h.score)).collect());
            }
            Ok(out)
        })
    }

    /// Batch BM25 search (single GIL release) for benchmarking.
    #[pyo3(signature = (queries, top_k = 10))]
    fn search_bm25_batch(
        &self,
        py: Python<'_>,
        queries: Vec<String>,
        top_k: usize,
    ) -> Vec<Vec<(String, f32)>> {
        py.allow_threads(|| {
            queries
                .iter()
                .map(|q| {
                    self.inner
                        .search_bm25(q, top_k)
                        .into_iter()
                        .map(|h| (h.doc_id, h.score))
                        .collect()
                })
                .collect()
        })
    }

    fn set_ef_search(&self, ef_search: usize) {
        self.inner.set_ef_search(ef_search);
    }

    fn live_doc_ids(&self) -> Vec<String> {
        self.inner.live_doc_ids()
    }

    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let s = self.inner.stats();
        let dict = pyo3::types::PyDict::new_bound(py);
        dict.set_item("num_docs", s.num_docs)?;
        dict.set_item("num_base_docs", s.num_base_docs)?;
        dict.set_item("num_delta_docs", s.num_delta_docs)?;
        dict.set_item("num_terms", s.num_terms)?;
        dict.set_item("compressed_posting_bytes", s.compressed_posting_bytes)?;
        dict.set_item("raw_posting_bytes_est", s.raw_posting_bytes_est)?;
        dict.set_item("segment_bytes", s.segment_bytes)?;
        dict.set_item("avx2_fma", s.avx2_fma)?;
        Ok(dict.into())
    }
}

#[pyfunction]
fn cpu_has_avx2_fma() -> bool {
    has_avx2_fma()
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFerrixEngine>()?;
    m.add_function(wrap_pyfunction!(cpu_has_avx2_fma, m)?)?;
    Ok(())
}
