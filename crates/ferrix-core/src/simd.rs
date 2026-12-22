//! Vector distance & dot-product kernels with runtime AVX2+FMA dispatch and scalar fallback.

/// Cosine-ready dot product for normalized `f32` vectors (dispatches to AVX2+FMA when supported).
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: runtime feature check guaranteed AVX2 and FMA support.
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

/// Scalar fallback `f32` dot product with 4-way unrolling for ILP.
#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = n / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        acc += a[i] * b[i];
    }
    acc
}

/// Squared L2 distance between `a` and `b` (AVX2+FMA dispatched).
#[inline]
pub fn l2_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: runtime feature check guaranteed AVX2 and FMA support.
            return unsafe { l2_sq_f32_avx2(a, b) };
        }
    }
    l2_sq_f32_scalar(a, b)
}

/// Scalar squared L2 distance.
#[inline]
pub fn l2_sq_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        let d = a[i] - b[i];
        acc += d * d;
    }
    acc
}

/// Asymmetric SQ8 dot product: `sum(q_scaled[i] * codes_u8[i] as f32)`.
///
/// Caller adds the precomputed `base = dot(query, mins)` once per comparison.
#[inline]
pub fn dot_f32_u8(q_scaled: &[f32], codes_u8: &[u8]) -> f32 {
    debug_assert_eq!(q_scaled.len(), codes_u8.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: runtime feature check guaranteed AVX2 and FMA support.
            return unsafe { dot_f32_u8_avx2(q_scaled, codes_u8) };
        }
    }
    dot_f32_u8_scalar(q_scaled, codes_u8)
}

/// Scalar fallback for asymmetric SQ8 dot product.
#[inline]
pub fn dot_f32_u8_scalar(q_scaled: &[f32], codes_u8: &[u8]) -> f32 {
    let n = q_scaled.len().min(codes_u8.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = n / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += q_scaled[base] * (codes_u8[base] as f32);
        s1 += q_scaled[base + 1] * (codes_u8[base + 1] as f32);
        s2 += q_scaled[base + 2] * (codes_u8[base + 2] as f32);
        s3 += q_scaled[base + 3] * (codes_u8[base + 3] as f32);
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        acc += q_scaled[i] * (codes_u8[i] as f32);
    }
    acc
}

/// Exact integer `i8` dot product (AVX2 dispatched, scalar fallback).
#[inline]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: runtime feature check guaranteed AVX2 support.
            return unsafe { dot_i8_avx2(a, b) };
        }
    }
    dot_i8_scalar(a, b)
}

/// Scalar fallback `i8` dot product.
#[inline]
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    let mut acc: i32 = 0;
    for i in 0..n {
        acc += (a[i] as i32) * (b[i] as i32);
    }
    acc
}

/// L2-normalize a vector in-place. Zero vectors are left unchanged.
pub fn normalize_in_place(v: &mut [f32]) {
    let norm_sq = dot_f32(v, v);
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Return whether the current CPU executes AVX2+FMA kernels.
pub fn has_avx2_fma() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(a_ptr.add(i));
        let vb0 = _mm256_loadu_ps(b_ptr.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

        let va1 = _mm256_loadu_ps(a_ptr.add(i + 8));
        let vb1 = _mm256_loadu_ps(b_ptr.add(i + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a_ptr.add(i));
        let vb = _mm256_loadu_ps(b_ptr.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }

    let mut total = hsum256_ps(acc0);
    while i < n {
        total += *a_ptr.add(i) * *b_ptr.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn l2_sq_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut acc = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a_ptr.add(i));
        let vb = _mm256_loadu_ps(b_ptr.add(i));
        let diff = _mm256_sub_ps(va, vb);
        acc = _mm256_fmadd_ps(diff, diff, acc);
        i += 8;
    }

    let mut total = hsum256_ps(acc);
    while i < n {
        let d = *a_ptr.add(i) - *b_ptr.add(i);
        total += d * d;
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_u8_avx2(q_scaled: &[f32], codes_u8: &[u8]) -> f32 {
    use std::arch::x86_64::*;

    let n = q_scaled.len().min(codes_u8.len());
    let q_ptr = q_scaled.as_ptr();
    let c_ptr = codes_u8.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 16 <= n {
        let bytes0 = _mm_loadl_epi64(c_ptr.add(i) as *const __m128i);
        let ints0 = _mm256_cvtepu8_epi32(bytes0);
        let floats0 = _mm256_cvtepi32_ps(ints0);
        let vq0 = _mm256_loadu_ps(q_ptr.add(i));
        acc0 = _mm256_fmadd_ps(vq0, floats0, acc0);

        let bytes1 = _mm_loadl_epi64(c_ptr.add(i + 8) as *const __m128i);
        let ints1 = _mm256_cvtepu8_epi32(bytes1);
        let floats1 = _mm256_cvtepi32_ps(ints1);
        let vq1 = _mm256_loadu_ps(q_ptr.add(i + 8));
        acc1 = _mm256_fmadd_ps(vq1, floats1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let bytes = _mm_loadl_epi64(c_ptr.add(i) as *const __m128i);
        let ints = _mm256_cvtepu8_epi32(bytes);
        let floats = _mm256_cvtepi32_ps(ints);
        let vq = _mm256_loadu_ps(q_ptr.add(i));
        acc0 = _mm256_fmadd_ps(vq, floats, acc0);
        i += 8;
    }

    let mut total = hsum256_ps(acc0);
    while i < n {
        total += *q_ptr.add(i) * (*c_ptr.add(i) as f32);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut acc = _mm256_setzero_si256();

    let mut i = 0usize;
    while i + 16 <= n {
        let va128 = _mm_loadu_si128(a_ptr.add(i) as *const __m128i);
        let vb128 = _mm_loadu_si128(b_ptr.add(i) as *const __m128i);
        let va16 = _mm256_cvtepi8_epi16(va128);
        let vb16 = _mm256_cvtepi8_epi16(vb128);
        // Multiply pairs of i16 and horizontally sum into i32 lanes (exact, no overflow for i8).
        let prod = _mm256_madd_epi16(va16, vb16);
        acc = _mm256_add_epi32(acc, prod);
        i += 16;
    }

    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let mut sum128 = _mm_add_epi32(lo, hi);
    sum128 = _mm_hadd_epi32(sum128, sum128);
    sum128 = _mm_hadd_epi32(sum128, sum128);
    let mut total = _mm_cvtsi128_si32(sum128);

    while i < n {
        total += (*a_ptr.add(i) as i32) * (*b_ptr.add(i) as i32);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let mut sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(sum, sum);
    sum = _mm_add_ss(sum, shuf2);
    _mm_cvtss_f32(sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_match_scalar() {
        let a: Vec<f32> = (0..37).map(|i| (i as f32 * 0.13).sin()).collect();
        let b: Vec<f32> = (0..37).map(|i| (i as f32 * 0.29).cos()).collect();
        let u: Vec<u8> = (0..37).map(|i| ((i * 7) % 256) as u8).collect();
        let ia: Vec<i8> = (0..37)
            .map(|i| (((i * 11) % 255) as i32 - 127) as i8)
            .collect();
        let ib: Vec<i8> = (0..37)
            .map(|i| (((i * 5) % 255) as i32 - 127) as i8)
            .collect();

        assert!((dot_f32(&a, &b) - dot_f32_scalar(&a, &b)).abs() < 1e-4);
        assert!((l2_sq_f32(&a, &b) - l2_sq_f32_scalar(&a, &b)).abs() < 1e-4);
        assert!((dot_f32_u8(&a, &u) - dot_f32_u8_scalar(&a, &u)).abs() < 1e-2);
        assert_eq!(dot_i8(&ia, &ib), dot_i8_scalar(&ia, &ib));
    }
}
