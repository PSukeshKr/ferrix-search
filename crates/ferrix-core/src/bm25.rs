//! Inverted index using delta-encoded, VByte-compressed posting lists with Okapi BM25 scoring.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::codec::{encode_vbyte, for_each_posting};
use crate::error::{FerrixError, Result};
use crate::tokenizer::tokenize;

#[derive(Debug, Clone, Copy)]
pub struct Bm25Config {
    pub k1: f32,
    pub b: f32,
}

impl Default for Bm25Config {
    fn default() -> Self {
        Self { k1: 1.2, b: 0.75 }
    }
}

/// Metadata for a term's compressed posting list inside `posting_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermEntry {
    pub offset: u64,
    pub byte_len: u32,
    pub df: u32,
}

/// Builder for a compact, immutable delta+VByte BM25 inverted index.
pub struct Bm25Builder {
    config: Bm25Config,
    doc_lens: Vec<u32>,
    total_len: u64,
    postings: HashMap<String, Vec<(u32, u32)>>,
}

impl Bm25Builder {
    pub fn new(config: Bm25Config) -> Self {
        Self {
            config,
            doc_lens: Vec::new(),
            total_len: 0,
            postings: HashMap::new(),
        }
    }

    /// Add a document assigned internal sequential id `0, 1, 2, ...`.
    pub fn add_document(&mut self, doc_id: u32, text: &str) -> Result<()> {
        if doc_id as usize != self.doc_lens.len() {
            return Err(FerrixError::InvalidArgument(format!(
                "expected sequential doc_id {}, got {doc_id}",
                self.doc_lens.len()
            )));
        }
        let tokens = tokenize(text);
        let dl = tokens.len() as u32;
        self.doc_lens.push(dl);
        self.total_len += dl as u64;

        let mut tf_map: HashMap<String, u32> = HashMap::new();
        for tok in tokens {
            *tf_map.entry(tok).or_insert(0) += 1;
        }
        for (term, tf) in tf_map {
            self.postings.entry(term).or_default().push((doc_id, tf));
        }
        Ok(())
    }

    /// Finalize into a delta-encoded, VByte-compressed immutable `Bm25Index`.
    pub fn build(self) -> Bm25Index {
        let mut terms_sorted: Vec<(String, Vec<(u32, u32)>)> = self.postings.into_iter().collect();
        // Deterministic ordering guarantees byte-identical serialized segments.
        terms_sorted.sort_by(|a, b| a.0.cmp(&b.0));

        let mut term_dict = HashMap::with_capacity(terms_sorted.len());
        let mut ordered_terms = Vec::with_capacity(terms_sorted.len());
        let mut posting_bytes = Vec::new();

        for (term, list) in terms_sorted {
            let offset = posting_bytes.len() as u64;
            let mut prev = 0u32;
            for (i, &(doc_id, tf)) in list.iter().enumerate() {
                let delta = if i == 0 { doc_id } else { doc_id - prev };
                prev = doc_id;
                encode_vbyte(delta, &mut posting_bytes);
                encode_vbyte(tf, &mut posting_bytes);
            }
            let byte_len = (posting_bytes.len() as u64 - offset) as u32;
            let entry = TermEntry {
                offset,
                byte_len,
                df: list.len() as u32,
            };
            term_dict.insert(term.clone(), entry);
            ordered_terms.push((term, entry));
        }

        let avgdl = if self.doc_lens.is_empty() {
            0.0
        } else {
            self.total_len as f64 / self.doc_lens.len() as f64
        };

        Bm25Index {
            config: self.config,
            doc_lens: self.doc_lens,
            total_len: self.total_len,
            avgdl,
            term_dict,
            ordered_terms,
            posting_bytes,
        }
    }
}

/// Immutable inverted index backed by delta+VByte compressed posting lists.
#[derive(Debug, Clone)]
pub struct Bm25Index {
    pub config: Bm25Config,
    pub doc_lens: Vec<u32>,
    pub total_len: u64,
    pub avgdl: f64,
    term_dict: HashMap<String, TermEntry>,
    /// Sorted term dictionary for deterministic segment serialization.
    ordered_terms: Vec<(String, TermEntry)>,
    posting_bytes: Vec<u8>,
}

#[derive(Debug, Clone, Copy)]
struct HeapItem {
    doc_id: u32,
    score: f32,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.doc_id == other.doc_id && self.score.to_bits() == other.score.to_bits()
    }
}
impl Eq for HeapItem {}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by score; tie-break by larger doc_id so smaller doc_id wins.
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Bm25Index {
    /// Construct from pre-validated components (used by zero-copy/mmap segment loader).
    pub fn from_parts(
        config: Bm25Config,
        doc_lens: Vec<u32>,
        total_len: u64,
        ordered_terms: Vec<(String, TermEntry)>,
        posting_bytes: Vec<u8>,
    ) -> Self {
        let mut term_dict = HashMap::with_capacity(ordered_terms.len());
        for (term, entry) in &ordered_terms {
            term_dict.insert(term.clone(), *entry);
        }
        let avgdl = if doc_lens.is_empty() {
            0.0
        } else {
            total_len as f64 / doc_lens.len() as f64
        };
        Self {
            config,
            doc_lens,
            total_len,
            avgdl,
            term_dict,
            ordered_terms,
            posting_bytes,
        }
    }

    #[inline]
    pub fn num_docs(&self) -> usize {
        self.doc_lens.len()
    }

    #[inline]
    pub fn num_terms(&self) -> usize {
        self.ordered_terms.len()
    }

    #[inline]
    pub fn posting_bytes(&self) -> &[u8] {
        &self.posting_bytes
    }

    #[inline]
    pub fn ordered_terms(&self) -> &[(String, TermEntry)] {
        &self.ordered_terms
    }

    #[inline]
    pub fn term_entry(&self, term: &str) -> Option<TermEntry> {
        self.term_dict.get(term).copied()
    }

    /// Raw vs compressed byte estimate for reporting compression ratio.
    pub fn raw_posting_bytes_estimate(&self) -> usize {
        self.ordered_terms
            .iter()
            .map(|(_, e)| e.df as usize * 8) // 4B doc_id + 4B tf
            .sum()
    }

    /// Score query against the compressed posting lists using Lucene-style non-negative BM25.
    ///
    /// If `deleted` is provided, tombstoned internal doc_ids are skipped.
    /// Returns up to `top_k` `(doc_id, score)` sorted by descending score.
    pub fn search(&self, query: &str, top_k: usize, deleted: Option<&[bool]>) -> Vec<(u32, f32)> {
        self.search_against_bytes(&self.posting_bytes, query, top_k, deleted)
    }

    /// Score against an external posting byte slice (enables true zero-copy mmap segment search).
    pub fn search_against_bytes(
        &self,
        posting_bytes: &[u8],
        query: &str,
        top_k: usize,
        deleted: Option<&[bool]>,
    ) -> Vec<(u32, f32)> {
        if top_k == 0 || self.doc_lens.is_empty() {
            return Vec::new();
        }
        let tokens = tokenize(query);
        if tokens.is_empty() {
            return Vec::new();
        }
        let n = self.doc_lens.len() as f64;
        let avgdl = if self.avgdl > 0.0 { self.avgdl } else { 1.0 };
        let k1 = self.config.k1;
        let b = self.config.b;
        let k1_plus_1 = k1 + 1.0;
        let k1_one_minus_b = k1 * (1.0 - b);
        let k1_b_over_avgdl = k1 * b / (avgdl as f32);

        // Term-at-a-time accumulator over matched postings.
        let mut scores: HashMap<u32, f32> = HashMap::new();
        for tok in &tokens {
            let Some(entry) = self.term_dict.get(tok.as_str()) else {
                continue;
            };
            let start = entry.offset as usize;
            let end = start + entry.byte_len as usize;
            if end > posting_bytes.len() {
                continue;
            }
            let df = entry.df as f64;
            // Lucene-style non-negative IDF: ln(1 + (N - df + 0.5) / (df + 0.5)).
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln() as f32;
            let slice = &posting_bytes[start..end];
            let _ = for_each_posting(slice, entry.df as usize, |doc_id, tf| {
                let idx = doc_id as usize;
                if let Some(mask) = deleted {
                    if mask.get(idx).copied().unwrap_or(false) {
                        return;
                    }
                }
                let dl = self.doc_lens.get(idx).copied().unwrap_or(0) as f32;
                let tf_f = tf as f32;
                let denom = tf_f + k1_one_minus_b + k1_b_over_avgdl * dl;
                let contrib = idf * (tf_f * k1_plus_1) / denom;
                *scores.entry(doc_id).or_insert(0.0) += contrib;
            });
        }

        // Select top_k with a bounded min-heap.
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(top_k + 1);
        for (doc_id, score) in scores {
            let item = HeapItem { doc_id, score };
            if heap.len() < top_k {
                heap.push(item);
            } else if let Some(min) = heap.peek() {
                if item.score > min.score
                    || (item.score.to_bits() == min.score.to_bits() && item.doc_id < min.doc_id)
                {
                    heap.pop();
                    heap.push(item);
                }
            }
        }

        let mut results: Vec<(u32, f32)> = heap
            .into_iter()
            .map(|h| (h.doc_id, h.score))
            .collect();
        results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        results
    }
}

/// Score a single in-memory document against BM25 corpus statistics (used for WAL delta docs).
pub fn score_delta_doc(
    query_tokens: &[String],
    doc_tf: &HashMap<String, u32>,
    dl: u32,
    total_docs: f64,
    avgdl: f64,
    df_lookup: impl Fn(&str) -> u32,
    config: Bm25Config,
) -> f32 {
    if query_tokens.is_empty() || total_docs <= 0.0 {
        return 0.0;
    }
    let avg = if avgdl > 0.0 { avgdl } else { 1.0 };
    let mut total = 0.0f32;
    for tok in query_tokens {
        let Some(&tf) = doc_tf.get(tok) else {
            continue;
        };
        let df = df_lookup(tok).max(1) as f64;
        let idf = (1.0 + (total_docs - df + 0.5) / (df + 0.5)).ln() as f32;
        let tf_f = tf as f32;
        let denom = tf_f + config.k1 * (1.0 - config.b + config.b * (dl as f32 / avg as f32));
        total += idf * (tf_f * (config.k1 + 1.0)) / denom;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_ranks_relevant_first() {
        let mut b = Bm25Builder::new(Bm25Config::default());
        b.add_document(0, "the quick brown fox jumps over the lazy dog")
            .unwrap();
        b.add_document(1, "rust inverted index with vbyte compression and bm25")
            .unwrap();
        b.add_document(2, "bm25 scoring with rust search engine and hnsw graph")
            .unwrap();
        let idx = b.build();

        let hits = idx.search("rust bm25", 2, None);
        assert_eq!(hits.len(), 2);
        assert!(hits[0].0 == 1 || hits[0].0 == 2);
        assert!(hits[0].1 >= hits[1].1);

        let deleted = vec![false, true, false];
        let hits_del = idx.search("rust bm25", 3, Some(&deleted));
        assert_eq!(hits_del.len(), 1);
        assert_eq!(hits_del[0].0, 2);
    }
}
