//! Asymmetric per-dimension scalar int8/u8 quantization (SQ8).
//!
//! Each dimension `j` stores `min[j]` and `scale[j] = (max[j] - min[j]) / 255.0`.
//! Vectors compress 4x (`f32` -> `u8`) while queries stay full precision:
//!   dot(q, x) ≈ dot(q, mins) + dot(q * scales, x_codes_u8)

use crate::error::{FerrixError, Result};
use crate::simd::{dot_f32, dot_f32_u8};

#[derive(Debug, Clone)]
pub struct Sq8Quantizer {
    pub dim: usize,
    pub mins: Vec<f32>,
    pub scales: Vec<f32>,
    pub inv_scales: Vec<f32>,
}

/// Precomputed query state enabling zero-allocation asymmetric SQ8 dot products.
#[derive(Debug, Clone)]
pub struct Sq8Query {
    pub base: f32,
    pub q_scaled: Vec<f32>,
}

impl Sq8Quantizer {
    /// Fit per-dimension bounds on a flattened row-major matrix (`n * dim` floats).
    pub fn fit(vectors: &[f32], dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(FerrixError::InvalidArgument("dim must be > 0".into()));
        }
        if vectors.len() % dim != 0 {
            return Err(FerrixError::InvalidArgument(format!(
                "vector buffer length {} is not divisible by dim {dim}",
                vectors.len()
            )));
        }
        let n = vectors.len() / dim;
        if n == 0 {
            return Err(FerrixError::InvalidArgument(
                "cannot fit SQ8 quantizer on zero vectors".into(),
            ));
        }

        let mut mins = vec![f32::INFINITY; dim];
        let mut maxs = vec![f32::NEG_INFINITY; dim];
        for i in 0..n {
            let row = &vectors[i * dim..(i + 1) * dim];
            for j in 0..dim {
                let v = row[j];
                if v < mins[j] {
                    mins[j] = v;
                }
                if v > maxs[j] {
                    maxs[j] = v;
                }
            }
        }

        Self::from_bounds(mins, maxs)
    }

    /// Construct from precomputed per-dimension min/max arrays.
    pub fn from_bounds(mins: Vec<f32>, maxs: Vec<f32>) -> Result<Self> {
        if mins.len() != maxs.len() || mins.is_empty() {
            return Err(FerrixError::InvalidArgument("invalid SQ8 bounds".into()));
        }
        let dim = mins.len();
        let mut scales = Vec::with_capacity(dim);
        let mut inv_scales = Vec::with_capacity(dim);
        for j in 0..dim {
            let range = maxs[j] - mins[j];
            if range <= 1e-12 {
                scales.push(0.0);
                inv_scales.push(0.0);
            } else {
                let s = range / 255.0;
                scales.push(s);
                inv_scales.push(255.0 / range);
            }
        }
        Ok(Self {
            dim,
            mins,
            scales,
            inv_scales,
        })
    }

    /// Construct from serialized `(mins, scales)`.
    pub fn from_mins_scales(mins: Vec<f32>, scales: Vec<f32>) -> Result<Self> {
        if mins.len() != scales.len() || mins.is_empty() {
            return Err(FerrixError::InvalidArgument(
                "invalid SQ8 mins/scales".into(),
            ));
        }
        let inv_scales = scales
            .iter()
            .map(|&s| if s <= 1e-12 { 0.0 } else { 1.0 / s })
            .collect();
        Ok(Self {
            dim: mins.len(),
            mins,
            scales,
            inv_scales,
        })
    }

    /// Quantize one `f32` vector into `out` (`dim` bytes).
    #[inline]
    pub fn encode_into(&self, vec: &[f32], out: &mut [u8]) {
        debug_assert_eq!(vec.len(), self.dim);
        debug_assert_eq!(out.len(), self.dim);
        for j in 0..self.dim {
            let inv = self.inv_scales[j];
            if inv == 0.0 {
                out[j] = 0;
            } else {
                let scaled = (vec[j] - self.mins[j]) * inv;
                let clamped = scaled.round().clamp(0.0, 255.0);
                out[j] = clamped as u8;
            }
        }
    }

    /// Quantize a single vector and return an owned `Vec<u8>`.
    pub fn encode(&self, vec: &[f32]) -> Result<Vec<u8>> {
        if vec.len() != self.dim {
            return Err(FerrixError::DimensionMismatch {
                expected: self.dim,
                got: vec.len(),
            });
        }
        let mut out = vec![0u8; self.dim];
        self.encode_into(vec, &mut out);
        Ok(out)
    }

    /// Reconstruct an approximate `f32` vector from its quantized code.
    pub fn decode(&self, codes: &[u8]) -> Vec<f32> {
        debug_assert_eq!(codes.len(), self.dim);
        (0..self.dim)
            .map(|j| self.mins[j] + self.scales[j] * (codes[j] as f32))
            .collect()
    }

    /// Precompute query state for fast asymmetric dot products.
    pub fn prepare_query(&self, query: &[f32]) -> Sq8Query {
        debug_assert_eq!(query.len(), self.dim);
        let base = dot_f32(query, &self.mins);
        let q_scaled: Vec<f32> = (0..self.dim).map(|j| query[j] * self.scales[j]).collect();
        Sq8Query { base, q_scaled }
    }

    /// Asymmetric dot product between a prepared query and an encoded candidate.
    #[inline]
    pub fn score_query(&self, query: &Sq8Query, codes: &[u8]) -> f32 {
        query.base + dot_f32_u8(&query.q_scaled, codes)
    }

    /// Compute symmetric approximate dot product between two quantized codes (used during build).
    #[inline]
    pub fn score_codes(&self, a: &[u8], b: &[u8]) -> f32 {
        let mut acc = 0.0f32;
        for j in 0..self.dim {
            let va = self.mins[j] + self.scales[j] * (a[j] as f32);
            let vb = self.mins[j] + self.scales[j] * (b[j] as f32);
            acc += va * vb;
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sq8_roundtrip_and_dot_accuracy() {
        let dim = 16;
        let vecs: Vec<f32> = (0..(100 * dim))
            .map(|i| ((i as f32) * 0.07).sin() * 0.25)
            .collect();
        let qz = Sq8Quantizer::fit(&vecs, dim).unwrap();
        let a = &vecs[0..dim];
        let b = &vecs[dim..(2 * dim)];
        let ca = qz.encode(a).unwrap();
        let cb = qz.encode(b).unwrap();

        let exact = dot_f32(a, b);
        let approx = qz.score_query(&qz.prepare_query(a), &cb);
        assert!(
            (exact - approx).abs() < 0.02,
            "exact={exact}, approx={approx}"
        );

        let recon = qz.decode(&ca);
        for j in 0..dim {
            assert!((a[j] - recon[j]).abs() <= qz.scales[j] + 1e-6);
        }
    }
}
