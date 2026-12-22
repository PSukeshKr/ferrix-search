//! From-scratch HNSW (Hierarchical Navigable Small World) graph index.
//!
//! Reference: Malkov & Yashunin (2018), "Efficient and robust approximate nearest neighbor
//! search using Hierarchical Navigable Small World graphs".
//! Implements Algorithm 1 (insert), Algorithm 2 (search_layer), and Algorithm 4
//! (heuristic neighbor selection with `keep_pruned_connections = true`).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::error::{FerrixError, Result};
use crate::quantize::{Sq8Quantizer, Sq8Query};
use crate::simd::{dot_f32, normalize_in_place};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    F32 = 0,
    Sq8 = 1,
}

impl QuantMode {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::Sq8),
            _ => Err(FerrixError::CorruptData(format!("unknown QuantMode {v}"))),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HnswConfig {
    pub dim: usize,
    pub m: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub seed: u64,
    pub quant_mode: QuantMode,
}

impl HnswConfig {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            m: 16,
            ef_construction: 200,
            ef_search: 64,
            seed: 42,
            quant_mode: QuantMode::F32,
        }
    }

    #[inline]
    pub fn m_max0(&self) -> usize {
        self.m * 2
    }

    #[inline]
    pub fn level_mult(&self) -> f64 {
        if self.m <= 1 {
            1.0
        } else {
            1.0 / (self.m as f64).ln()
        }
    }
}

/// Minimal deterministic SplitMix64 PRNG (zero external dependencies).
#[derive(Debug, Clone)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64_open01(&mut self) -> f64 {
        // Strictly in (0, 1] to prevent ln(0).
        let bits = (self.next_u64() >> 11) + 1;
        bits as f64 / ((1u64 << 53) as f64 + 1.0)
    }

    fn sample_level(&mut self, level_mult: f64) -> usize {
        (-self.next_f64_open01().ln() * level_mult).floor() as usize
    }
}

/// Candidate ordered by similarity descending (or distance ascending).
/// Note: we use cosine similarity (dot product on unit vectors) and convert to distance `1.0 - dot`.
#[derive(Debug, Clone, Copy)]
struct MinCandidate {
    dist: f32,
    id: u32,
}

impl PartialEq for MinCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.id == other.id
    }
}
impl Eq for MinCandidate {}

impl Ord for MinCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed for min-heap behavior in Rust's max BinaryHeap.
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.id.cmp(&self.id))
    }
}
impl PartialOrd for MinCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, Copy)]
struct MaxCandidate {
    dist: f32,
    id: u32,
}

impl PartialEq for MaxCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.id == other.id
    }
}
impl Eq for MaxCandidate {}

impl Ord for MaxCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}
impl PartialOrd for MaxCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Immutable or mutable vector storage backing the HNSW graph.
#[derive(Debug, Clone)]
pub enum VectorStore {
    F32(Vec<f32>),
    Sq8 {
        quantizer: Sq8Quantizer,
        codes: Vec<u8>,
    },
}

/// Adjacency list storage for one node across layers `0..=level`.
/// `layers[l]` stores neighbor `u32` IDs at layer `l`.
pub type NodeLinks = Vec<Vec<u32>>;

/// HNSW graph index storing unit-normalized cosine vectors (f32 or SQ8).
#[derive(Debug, Clone)]
pub struct HnswIndex {
    pub config: HnswConfig,
    pub vectors: VectorStore,
    pub levels: Vec<u8>,
    /// `links[node][layer]` -> neighbor IDs.
    pub links: Vec<NodeLinks>,
    pub entry_point: Option<u32>,
    pub max_level: usize,
    rng: Rng,
}

impl HnswIndex {
    /// Build an HNSW index over a flattened row-major matrix (`n * dim` floats).
    /// Vectors are L2-normalized internally so inner product equals cosine similarity.
    pub fn build(config: HnswConfig, raw_vectors: &[f32]) -> Result<Self> {
        if config.dim == 0 {
            return Err(FerrixError::InvalidArgument("dim must be > 0".into()));
        }
        if config.m < 2 {
            return Err(FerrixError::InvalidArgument("m must be >= 2".into()));
        }
        if raw_vectors.len() % config.dim != 0 {
            return Err(FerrixError::InvalidArgument(format!(
                "vector buffer length {} is not divisible by dim {}",
                raw_vectors.len(),
                config.dim
            )));
        }
        let n = raw_vectors.len() / config.dim;
        let mut normalized = raw_vectors.to_vec();
        for i in 0..n {
            let start = i * config.dim;
            normalize_in_place(&mut normalized[start..start + config.dim]);
        }

        let mut index = Self {
            config,
            vectors: VectorStore::F32(Vec::new()),
            levels: Vec::with_capacity(n),
            links: Vec::with_capacity(n),
            entry_point: None,
            max_level: 0,
            rng: Rng::new(config.seed),
        };

        let level_mult = config.level_mult();
        for id in 0..n {
            let level = index.rng.sample_level(level_mult);
            index.levels.push(level as u8);
            index.links.push(vec![Vec::new(); level + 1]);
            index.insert_node(id as u32, level, &normalized);
        }

        index.vectors = match config.quant_mode {
            QuantMode::F32 => VectorStore::F32(normalized),
            QuantMode::Sq8 => {
                if n == 0 {
                    VectorStore::Sq8 {
                        quantizer: Sq8Quantizer::from_mins_scales(
                            vec![0.0; config.dim],
                            vec![0.0; config.dim],
                        )?,
                        codes: Vec::new(),
                    }
                } else {
                    let quantizer = Sq8Quantizer::fit(&normalized, config.dim)?;
                    let mut codes = vec![0u8; n * config.dim];
                    for i in 0..n {
                        let start = i * config.dim;
                        quantizer.encode_into(
                            &normalized[start..start + config.dim],
                            &mut codes[start..start + config.dim],
                        );
                    }
                    VectorStore::Sq8 { quantizer, codes }
                }
            }
        };

        Ok(index)
    }

    /// Reconstruct an `HnswIndex` from serialized segment parts.
    pub fn from_parts(
        config: HnswConfig,
        vectors: VectorStore,
        levels: Vec<u8>,
        links: Vec<NodeLinks>,
        entry_point: Option<u32>,
        max_level: usize,
    ) -> Self {
        Self {
            config,
            vectors,
            levels,
            links,
            entry_point,
            max_level,
            rng: Rng::new(config.seed),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.levels.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    #[inline]
    fn dist_f32_query(&self, query: &[f32], sq8_query: Option<&Sq8Query>, node: u32) -> f32 {
        let d = self.config.dim;
        let start = node as usize * d;
        match &self.vectors {
            VectorStore::F32(buf) => 1.0 - dot_f32(query, &buf[start..start + d]),
            VectorStore::Sq8 { quantizer, codes } => {
                let q = sq8_query.expect("sq8 query must be prepared for Sq8 store");
                1.0 - quantizer.score_query(q, &codes[start..start + d])
            }
        }
    }

    #[inline]
    fn dist_nodes_build(&self, build_vecs: &[f32], a: u32, b: u32) -> f32 {
        let d = self.config.dim;
        let sa = a as usize * d;
        let sb = b as usize * d;
        1.0 - dot_f32(&build_vecs[sa..sa + d], &build_vecs[sb..sb + d])
    }

    fn insert_node(&mut self, node_id: u32, node_level: usize, build_vecs: &[f32]) {
        let Some(mut curr_ep) = self.entry_point else {
            self.entry_point = Some(node_id);
            self.max_level = node_level;
            return;
        };

        // Use transient normalized f32 vectors during graph build so SQ8 construction
        // gets AVX2+FMA speed instead of scalar dequantization in Algorithm 4 pruning.
        let d = self.config.dim;
        let query_vec = &build_vecs[node_id as usize * d..(node_id as usize + 1) * d];
        let mut curr_dist = self.dist_nodes_build(build_vecs, node_id, curr_ep);

        // Phase 1: greedy descent from top layer down to node_level + 1.
        if self.max_level > node_level {
            for level in (node_level + 1..=self.max_level).rev() {
                let (next_ep, next_dist) = self
                    .greedy_search_layer_build(build_vecs, query_vec, curr_ep, curr_dist, level);
                curr_ep = next_ep;
                curr_dist = next_dist;
            }
        }

        // Phase 2: connect bidirectionally on layers min(node_level, max_level) down to 0.
        let mut visited = vec![0u32; node_id as usize + 1];
        let mut stamp = 1u32;
        let top_connect = node_level.min(self.max_level);
        for level in (0..=top_connect).rev() {
            let max_conn = if level == 0 {
                self.config.m_max0()
            } else {
                self.config.m
            };
            let candidates = self.search_layer_build(
                build_vecs,
                query_vec,
                curr_ep,
                self.config.ef_construction,
                level,
                &mut visited,
                &mut stamp,
            );
            if let Some(best) = candidates.first() {
                curr_ep = best.id;
            }

            let selected = self.select_neighbors_heuristic(build_vecs, &candidates, max_conn);
            self.links[node_id as usize][level] = selected.clone();

            for nb in selected {
                let should_prune = {
                    let adj = &mut self.links[nb as usize][level];
                    if !adj.contains(&node_id) {
                        adj.push(node_id);
                    }
                    adj.len() > max_conn
                };
                if should_prune {
                    let pruned = {
                        let adj = &self.links[nb as usize][level];
                        let mut cands: Vec<MinCandidate> = adj
                            .iter()
                            .map(|&other| MinCandidate {
                                dist: self.dist_nodes_build(build_vecs, nb, other),
                                id: other,
                            })
                            .collect();
                        cands.sort_by(|a, b| {
                            a.dist.total_cmp(&b.dist).then_with(|| a.id.cmp(&b.id))
                        });
                        self.select_neighbors_heuristic(build_vecs, &cands, max_conn)
                    };
                    self.links[nb as usize][level] = pruned;
                }
            }
        }

        if node_level > self.max_level {
            self.entry_point = Some(node_id);
            self.max_level = node_level;
        }
    }

    #[inline]
    fn greedy_search_layer_build(
        &self,
        build_vecs: &[f32],
        query: &[f32],
        mut ep: u32,
        mut ep_dist: f32,
        level: usize,
    ) -> (u32, f32) {
        let d = self.config.dim;
        loop {
            let mut improved = false;
            for &nb in &self.links[ep as usize][level] {
                let s = nb as usize * d;
                let dist = 1.0 - dot_f32(query, &build_vecs[s..s + d]);
                if dist < ep_dist {
                    ep_dist = dist;
                    ep = nb;
                    improved = true;
                }
            }
            if !improved {
                return (ep, ep_dist);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search_layer_build(
        &self,
        build_vecs: &[f32],
        query: &[f32],
        entry: u32,
        ef: usize,
        level: usize,
        visited: &mut [u32],
        stamp: &mut u32,
    ) -> Vec<MinCandidate> {
        *stamp = stamp.wrapping_add(1);
        if *stamp == 0 {
            visited.fill(0);
            *stamp = 1;
        }
        let s = *stamp;
        let dim = self.config.dim;

        let ef = ef.max(1);
        let mut candidates = BinaryHeap::with_capacity(ef * 2);
        let mut results = BinaryHeap::with_capacity(ef + 1);

        visited[entry as usize] = s;
        let es = entry as usize * dim;
        let entry_dist = 1.0 - dot_f32(query, &build_vecs[es..es + dim]);
        candidates.push(MinCandidate {
            dist: entry_dist,
            id: entry,
        });
        results.push(MaxCandidate {
            dist: entry_dist,
            id: entry,
        });

        while let Some(curr) = candidates.pop() {
            if let Some(worst) = results.peek() {
                if curr.dist > worst.dist && results.len() >= ef {
                    break;
                }
            }
            for &nb in &self.links[curr.id as usize][level] {
                let idx = nb as usize;
                if visited[idx] == s {
                    continue;
                }
                visited[idx] = s;
                let ns = idx * dim;
                let dist = 1.0 - dot_f32(query, &build_vecs[ns..ns + dim]);
                let worst_dist = results.peek().map_or(f32::INFINITY, |w| w.dist);
                if results.len() < ef || dist < worst_dist {
                    candidates.push(MinCandidate { dist, id: nb });
                    results.push(MaxCandidate { dist, id: nb });
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut out: Vec<MinCandidate> = results
            .into_iter()
            .map(|m| MinCandidate {
                dist: m.dist,
                id: m.id,
            })
            .collect();
        out.sort_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| a.id.cmp(&b.id)));
        out
    }

    #[inline]
    fn greedy_search_layer(
        &self,
        query: &[f32],
        sq8_query: Option<&Sq8Query>,
        mut ep: u32,
        mut ep_dist: f32,
        level: usize,
    ) -> (u32, f32) {
        loop {
            let mut improved = false;
            for &nb in &self.links[ep as usize][level] {
                let d = self.dist_f32_query(query, sq8_query, nb);
                if d < ep_dist {
                    ep_dist = d;
                    ep = nb;
                    improved = true;
                }
            }
            if !improved {
                return (ep, ep_dist);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search_layer(
        &self,
        query: &[f32],
        sq8_query: Option<&Sq8Query>,
        entry: u32,
        ef: usize,
        level: usize,
        visited: &mut [u32],
        stamp: &mut u32,
    ) -> Vec<MinCandidate> {
        *stamp = stamp.wrapping_add(1);
        if *stamp == 0 {
            visited.fill(0);
            *stamp = 1;
        }
        let s = *stamp;

        let ef = ef.max(1);
        let mut candidates = BinaryHeap::with_capacity(ef * 2);
        let mut results = BinaryHeap::with_capacity(ef + 1);

        visited[entry as usize] = s;
        let entry_dist = self.dist_f32_query(query, sq8_query, entry);
        candidates.push(MinCandidate {
            dist: entry_dist,
            id: entry,
        });
        results.push(MaxCandidate {
            dist: entry_dist,
            id: entry,
        });

        while let Some(curr) = candidates.pop() {
            if let Some(worst) = results.peek() {
                if curr.dist > worst.dist && results.len() >= ef {
                    break;
                }
            }
            for &nb in &self.links[curr.id as usize][level] {
                let idx = nb as usize;
                if visited[idx] == s {
                    continue;
                }
                visited[idx] = s;
                let d = self.dist_f32_query(query, sq8_query, nb);
                let worst_dist = results.peek().map_or(f32::INFINITY, |w| w.dist);
                if results.len() < ef || d < worst_dist {
                    candidates.push(MinCandidate { dist: d, id: nb });
                    results.push(MaxCandidate { dist: d, id: nb });
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut out: Vec<MinCandidate> = results
            .into_iter()
            .map(|m| MinCandidate {
                dist: m.dist,
                id: m.id,
            })
            .collect();
        out.sort_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| a.id.cmp(&b.id)));
        out
    }

    /// Algorithm 4 from Malkov & Yashunin (2018) with `keep_pruned_connections = true`.
    fn select_neighbors_heuristic(
        &self,
        build_vecs: &[f32],
        candidates: &[MinCandidate],
        max_m: usize,
    ) -> Vec<u32> {
        let mut selected: Vec<u32> = Vec::with_capacity(max_m);
        let mut discarded: Vec<u32> = Vec::new();

        for &cand in candidates {
            if selected.len() >= max_m {
                break;
            }
            let mut good = true;
            for &prev in &selected {
                if self.dist_nodes_build(build_vecs, cand.id, prev) < cand.dist {
                    good = false;
                    break;
                }
            }
            if good {
                selected.push(cand.id);
            } else {
                discarded.push(cand.id);
            }
        }

        for id in discarded {
            if selected.len() >= max_m {
                break;
            }
            selected.push(id);
        }
        selected
    }

    /// Approximate k-NN search returning `(doc_id, cosine_similarity)` sorted descending.
    ///
    /// Pass `ef_search = None` to use the index default. Deleted docs are filtered out
    /// while still serving as graph routing bridges.
    pub fn search(
        &self,
        raw_query: &[f32],
        top_k: usize,
        ef_search: Option<usize>,
        deleted: Option<&[bool]>,
    ) -> Result<Vec<(u32, f32)>> {
        if raw_query.len() != self.config.dim {
            return Err(FerrixError::DimensionMismatch {
                expected: self.config.dim,
                got: raw_query.len(),
            });
        }
        if top_k == 0 || self.levels.is_empty() {
            return Ok(Vec::new());
        }
        let Some(mut ep) = self.entry_point else {
            return Ok(Vec::new());
        };

        let mut query = raw_query.to_vec();
        normalize_in_place(&mut query);

        let sq8_query = match &self.vectors {
            VectorStore::F32(_) => None,
            VectorStore::Sq8 { quantizer, .. } => Some(quantizer.prepare_query(&query)),
        };

        let mut ep_dist = self.dist_f32_query(&query, sq8_query.as_ref(), ep);
        for level in (1..=self.max_level).rev() {
            let (next_ep, next_dist) =
                self.greedy_search_layer(&query, sq8_query.as_ref(), ep, ep_dist, level);
            ep = next_ep;
            ep_dist = next_dist;
        }

        // Expand ef slightly if tombstones are present so deleted hits don't starve top_k.
        let base_ef = ef_search.unwrap_or(self.config.ef_search).max(top_k);
        let extra = deleted
            .map(|m| m.iter().filter(|&&d| d).count().min(64))
            .unwrap_or(0);
        let ef = (base_ef + extra).min(self.levels.len().max(1));

        let mut visited = vec![0u32; self.levels.len()];
        let mut stamp = 1u32;
        let candidates = self.search_layer(
            &query,
            sq8_query.as_ref(),
            ep,
            ef,
            0,
            &mut visited,
            &mut stamp,
        );

        let mut out = Vec::with_capacity(top_k);
        for c in candidates {
            if let Some(mask) = deleted {
                if mask.get(c.id as usize).copied().unwrap_or(false) {
                    continue;
                }
            }
            out.push((c.id, 1.0 - c.dist));
            if out.len() == top_k {
                break;
            }
        }
        Ok(out)
    }

    /// Exact search over the raw vectors (f32 or reconstructed SQ8) for tests & diagnostics.
    pub fn exact_search(&self, raw_query: &[f32], top_k: usize) -> Result<Vec<(u32, f32)>> {
        if raw_query.len() != self.config.dim {
            return Err(FerrixError::DimensionMismatch {
                expected: self.config.dim,
                got: raw_query.len(),
            });
        }
        let mut query = raw_query.to_vec();
        normalize_in_place(&mut query);
        let sq8_query = match &self.vectors {
            VectorStore::F32(_) => None,
            VectorStore::Sq8 { quantizer, .. } => Some(quantizer.prepare_query(&query)),
        };

        let mut scored: Vec<(u32, f32)> = (0..self.len() as u32)
            .map(|id| {
                (
                    id,
                    1.0 - self.dist_f32_query(&query, sq8_query.as_ref(), id),
                )
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        Ok(scored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_vecs(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        (0..n * dim)
            .map(|_| (rng.next_f64_open01() as f32) * 2.0 - 1.0)
            .collect()
    }

    #[test]
    fn hnsw_f32_and_sq8_high_recall() {
        let n = 400;
        let dim = 32;
        let data = synthetic_vecs(n, dim, 123);
        let queries = synthetic_vecs(20, dim, 999);

        for mode in [QuantMode::F32, QuantMode::Sq8] {
            let mut cfg = HnswConfig::new(dim);
            cfg.m = 16;
            cfg.ef_construction = 128;
            cfg.ef_search = 64;
            cfg.quant_mode = mode;

            let idx = HnswIndex::build(cfg, &data).unwrap();
            let mut recall_sum = 0.0f64;
            for q in 0..20 {
                let qv = &queries[q * dim..(q + 1) * dim];
                let exact: Vec<u32> = idx
                    .exact_search(qv, 10)
                    .unwrap()
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect();
                let approx: Vec<u32> = idx
                    .search(qv, 10, Some(64), None)
                    .unwrap()
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect();
                let hits = approx.iter().filter(|id| exact.contains(id)).count();
                recall_sum += hits as f64 / 10.0;
            }
            let avg_recall = recall_sum / 20.0;
            assert!(
                avg_recall >= 0.88,
                "mode={mode:?} avg_recall={avg_recall:.3}"
            );
        }
    }
}
