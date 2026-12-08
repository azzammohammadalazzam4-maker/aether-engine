//! CPU backend: quantized matrix-vector products, RoPE, SwiGLU and attention.
//!
//! Everything here is plain `std` code with explicit shapes; the loops are
//! written so LLVM can vectorize the dense inner products. Rows of a quantized
//! matrix are dequantized into a per-worker scratch buffer and dotted with the
//! activation vector.

use aether_core::{AetherError, Result};
use aether_tensor::{dot_f32, softmax_inplace, QuantMatrix};

/// Confidence marker used by the scheduler: which ops this backend implements.
pub const CAPABILITIES: &[&str] = &[
    "matvec",
    "rmsnorm",
    "rope",
    "attention",
    "swiglu",
    "sampling",
];

/// Threaded `out = M · x` where `M` is a quantized matrix.
///
/// Row-parallel: each worker owns a contiguous row range and its own scratch
/// buffer, so no locking is required and memory stays bounded by
/// `threads * row_len * 4` bytes.
pub fn matvec(m: &QuantMatrix, x: &[f32], out: &mut [f32], threads: usize) -> Result<()> {
    if x.len() != m.cols() {
        return Err(AetherError::Numeric(format!(
            "matvec: x has {} elements, columns are {}",
            x.len(),
            m.cols()
        )));
    }
    if out.len() != m.rows() {
        return Err(AetherError::Numeric(format!(
            "matvec: out has {} elements, rows are {}",
            out.len(),
            m.rows()
        )));
    }
    let workers = threads.clamp(1, m.rows().max(1));
    if workers == 1 || m.rows() < 8 {
        let mut scratch = vec![0f32; m.cols()];
        for r in 0..m.rows() {
            out[r] = m.dot_row(r, x, &mut scratch)?;
        }
        return Ok(());
    }

    let chunk = m.rows().div_ceil(workers);
    let mut error: Option<AetherError> = None;
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for (t, out_chunk) in out.chunks_mut(chunk).enumerate() {
            let start = t * chunk;
            handles.push(s.spawn(move || -> Result<()> {
                let mut scratch = vec![0f32; m.cols()];
                for (i, o) in out_chunk.iter_mut().enumerate() {
                    *o = m.dot_row(start + i, x, &mut scratch)?;
                }
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => error = Some(e),
                Err(_) => error = Some(AetherError::Numeric("worker thread panicked".into())),
            }
        }
    });
    match error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Batched `out[i] = M · xs[i]` for a chunk of activations.
///
/// Each weight row is dequantized exactly once and dotted against every vector
/// in the chunk, which is the entire point of batched prefill: dequantization
/// is amortised over the chunk instead of paid per token.
///
/// Workers own disjoint row ranges of a row-major scratch matrix, then the
/// result is transposed into the caller's `out[batch][row]` layout. The
/// transpose is O(rows × batch) against a matvec cost of O(rows × cols × batch).
pub fn matvec_batch(
    m: &QuantMatrix,
    xs: &[Vec<f32>],
    out: &mut [Vec<f32>],
    threads: usize,
) -> Result<()> {
    let batch = xs.len();
    if batch == 0 {
        return Ok(());
    }
    if out.len() != batch {
        return Err(AetherError::Numeric(format!(
            "matvec_batch: {} output vectors for {batch} inputs",
            out.len()
        )));
    }
    for (b, x) in xs.iter().enumerate() {
        if x.len() != m.cols() {
            return Err(AetherError::Numeric(format!(
                "matvec_batch: input {b} has {} elements, columns are {}",
                x.len(),
                m.cols()
            )));
        }
        if out[b].len() != m.rows() {
            return Err(AetherError::Numeric(format!(
                "matvec_batch: output {b} has {} elements, rows are {}",
                out[b].len(),
                m.rows()
            )));
        }
    }

    let rows = m.rows();
    let cols = m.cols();
    let mut tmp = vec![0f32; rows * batch];
    let workers = threads.clamp(1, rows.max(1));
    let chunk = rows.div_ceil(workers);
    let stride = (chunk * batch).min(tmp.len()).max(batch);
    let mut error: Option<AetherError> = None;

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for (t, slice) in tmp.chunks_mut(stride).enumerate() {
            if slice.is_empty() {
                continue;
            }
            let start_row = t * chunk;
            let nrows = slice.len() / batch;
            handles.push(s.spawn(move || -> Result<()> {
                let mut scratch = vec![0f32; cols];
                for r in 0..nrows {
                    m.row_into(start_row + r, &mut scratch)?;
                    let base = r * batch;
                    for b in 0..batch {
                        slice[base + b] = dot_f32(&scratch, &xs[b]);
                    }
                }
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => error = Some(e),
                Err(_) => error = Some(AetherError::Numeric("worker thread panicked".into())),
            }
        }
    });

    if let Some(e) = error {
        return Err(e);
    }
    for b in 0..batch {
        for r in 0..rows {
            out[b][r] = tmp[r * batch + b];
        }
    }
    Ok(())
}

/// Rotary position embedding, llama "NORM" convention: adjacent pairs are
/// rotated by `pos * theta^(-2i/rope_dim)`.
pub fn rope_inplace(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    theta: f32,
) {
    debug_assert_eq!(x.len(), n_heads * head_dim);
    let half = rope_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0 / theta.powf(2.0 * i as f32 / rope_dim as f32);
            let angle = pos as f32 * freq;
            let (s, c) = angle.sin_cos();
            let a = x[base + 2 * i];
            let b = x[base + 2 * i + 1];
            x[base + 2 * i] = a * c - b * s;
            x[base + 2 * i + 1] = a * s + b * c;
        }
    }
}

/// SiLU activation multiplied element-wise by the gate vector (SwiGLU).
pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) -> Result<()> {
    if gate.len() != up.len() {
        return Err(AetherError::Numeric(format!(
            "swiglu: gate {} vs up {}",
            gate.len(),
            up.len()
        )));
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let v = *g;
        *g = (v / (1.0 + (-v).exp())) * u;
    }
    Ok(())
}

/// Scaled dot-product attention for one query head against a cached slice.
///
/// `k_cache` and `v_cache` are laid out per position: `pos * kv_width + d`.
/// `out` receives `head_dim` values.
pub fn attention_head(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    kv_width: usize,
    kv_head: usize,
    head_dim: usize,
    positions: usize,
    scores: &mut Vec<f32>,
    out: &mut [f32],
) -> Result<()> {
    if q.len() != head_dim || out.len() != head_dim {
        return Err(AetherError::Numeric("attention: head size mismatch".into()));
    }
    scores.clear();
    scores.resize(positions, 0.0);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let kv_off = kv_head * head_dim;
    for t in 0..positions {
        let base = t * kv_width + kv_off;
        let k = &k_cache[base..base + head_dim];
        let mut acc = 0.0f32;
        for d in 0..head_dim {
            acc += q[d] * k[d];
        }
        scores[t] = acc * scale;
    }
    softmax_inplace(scores);
    for o in out.iter_mut() {
        *o = 0.0;
    }
    for t in 0..positions {
        let w = scores[t];
        let base = t * kv_width + kv_off;
        let v = &v_cache[base..base + head_dim];
        for d in 0..head_dim {
            out[d] += w * v[d];
        }
    }
    Ok(())
}

/// Dense dot product re-exported so callers do not need the tensor crate.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot_f32(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aether_quantization::GgmlType;

    fn f32_matrix(rows: usize, cols: usize, values: &[f32]) -> QuantMatrix {
        let mut data = Vec::new();
        for v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        QuantMatrix::new(GgmlType::F32, rows, cols, data).unwrap()
    }

    #[test]
    fn matvec_matches_manual_product() {
        // 2x3 matrix
        let m = f32_matrix(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let x = vec![1.0f32, 1.0, 2.0];
        let mut out = vec![0f32; 2];
        matvec(&m, &x, &mut out, 1).unwrap();
        // row0: 1*1 + 2*1 + 3*2 = 9; row1: 4*1 + 5*1 + 6*2 = 21
        assert_eq!(out, vec![9.0, 21.0]);
    }

    #[test]
    fn matvec_threaded_matches_single_threaded() {
        let rows = 37;
        let cols = 16;
        let mut vals = Vec::with_capacity(rows * cols);
        for i in 0..rows * cols {
            vals.push((i % 13) as f32 * 0.25 - 1.0);
        }
        let m = f32_matrix(rows, cols, &vals);
        let x: Vec<f32> = (0..cols).map(|i| i as f32 * 0.1).collect();
        let mut a = vec![0f32; rows];
        let mut b = vec![0f32; rows];
        matvec(&m, &x, &mut a, 1).unwrap();
        matvec(&m, &x, &mut b, 4).unwrap();
        for i in 0..rows {
            assert!((a[i] - b[i]).abs() < 1e-4, "row {i}: {} vs {}", a[i], b[i]);
        }
    }

    #[test]
    fn matvec_rejects_bad_shapes() {
        let m = f32_matrix(2, 3, &[0.0; 6]);
        let mut out = vec![0f32; 2];
        assert!(matvec(&m, &[1.0, 2.0], &mut out, 1).is_err());
        assert!(matvec(&m, &[1.0, 2.0, 3.0], &mut out[..1], 1).is_err());
    }

    #[test]
    fn rope_at_position_zero_is_identity() {
        let mut x = vec![0.3f32, -0.7, 1.1, 0.2];
        let orig = x.clone();
        rope_inplace(&mut x, 1, 4, 4, 0, 10000.0);
        for (a, b) in x.iter().zip(orig.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn rope_preserves_pair_norm() {
        let mut x = vec![1.0f32, 0.0, 0.5, -0.25];
        let before: Vec<f32> = vec![x[0].hypot(x[1]), x[2].hypot(x[3])];
        rope_inplace(&mut x, 1, 4, 4, 7, 10000.0);
        let after: Vec<f32> = vec![x[0].hypot(x[1]), x[2].hypot(x[3])];
        for i in 0..2 {
            assert!((before[i] - after[i]).abs() < 1e-5, "pair {i}");
        }
        // position 7 must actually rotate
        assert!((x[0] - 1.0).abs() > 1e-3);
    }

    #[test]
    fn silu_mul_matches_reference_formula() {
        let mut gate = vec![0.0f32, 1.0, -1.0];
        let up = vec![2.0f32, 3.0, 4.0];
        silu_mul_inplace(&mut gate, &up).unwrap();
        assert!((gate[0] - 0.0).abs() < 1e-6);
        // silu(1.0) * up = (1.0 / (1 + e^-1)) * 3.0
        assert!((gate[1] - (1.0 / (1.0 + (-1.0f32).exp())) * 3.0).abs() < 1e-6);
        // silu(-1.0) * up = (-1.0 / (1 + e^1)) * 4.0
        assert!((gate[2] - (-1.0 / (1.0 + 1.0f32.exp())) * 4.0).abs() < 1e-6);
    }

    #[test]
    fn attention_selects_the_matching_key() {
        // 1 kv head, head_dim 2, 2 positions
        let kv_width = 2;
        // key 0 aligns with the query (dot 4), key 1 is orthogonal (dot 0)
        let k = vec![4.0f32, 0.0, 0.0, 1.0];
        let v = vec![10.0f32, 0.0, 0.0, 20.0];
        let q = vec![1.0f32, 0.0];
        let mut scores = Vec::new();
        let mut out = vec![0f32; 2];
        attention_head(&q, &k, &v, kv_width, 0, 2, 2, &mut scores, &mut out).unwrap();
        // scores = [4/sqrt(2), 0] -> softmax weights ~ [0.944, 0.056]
        assert!(out[0] > 9.0, "{out:?}");
        assert!(out[1] < 1.5, "{out:?}");
        assert_eq!(scores.len(), 2);
        let sum: f32 = scores.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "softmax does not sum to 1: {scores:?}");
    }

    #[test]
    fn batched_matvec_matches_single_token_matvec() {
        let rows = 11;
        let cols = 8;
        let mut vals = Vec::with_capacity(rows * cols);
        for i in 0..rows * cols {
            vals.push(((i * 7) % 17) as f32 * 0.1 - 0.8);
        }
        let m = f32_matrix(rows, cols, &vals);
        let batch: Vec<Vec<f32>> = (0..3)
            .map(|b| (0..cols).map(|i| (i as f32 + b as f32) * 0.05 - 0.2).collect())
            .collect();
        let mut batched = vec![vec![0f32; rows]; batch.len()];
        matvec_batch(&m, &batch, &mut batched, 3).unwrap();
        for b in 0..batch.len() {
            let mut single = vec![0f32; rows];
            matvec(&m, &batch[b], &mut single, 1).unwrap();
            for r in 0..rows {
                assert!(
                    (single[r] - batched[b][r]).abs() < 1e-4,
                    "batch {b} row {r}: {} vs {}",
                    single[r],
                    batched[b][r]
                );
            }
        }
    }

    #[test]
    fn capabilities_list_is_non_empty() {
        assert!(CAPABILITIES.contains(&"matvec"));
    }
}
