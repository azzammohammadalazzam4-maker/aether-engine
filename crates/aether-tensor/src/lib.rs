//! Tensor primitives: dense f32 buffers plus quantized row-major matrices.
//!
//! The engine deliberately keeps the dense type simple (row-major `Vec<f32>`),
//! because the interesting representation is the *stored* one: model weights
//! live in their GGUF block format and are dequantized row by row at use time.

use aether_core::{AetherError, Result};
use aether_quantization::{dequantize, GgmlType};

/// Dense row-major f32 tensor.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
}

impl Tensor {
    pub fn zeros(shape: Vec<usize>) -> Self {
        let n: usize = shape.iter().product();
        Tensor { data: vec![0.0; n], shape }
    }

    pub fn from_vec(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(AetherError::Numeric(format!(
                "tensor shape {shape:?} needs {n} elements, got {}",
                data.len()
            )));
        }
        Ok(Tensor { data, shape })
    }

    pub fn from_row(data: Vec<f32>) -> Self {
        let shape = vec![data.len()];
        Tensor { data, shape }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Element-wise `self += other`.
    pub fn add_assign(&mut self, other: &Tensor) -> Result<()> {
        if self.data.len() != other.data.len() {
            return Err(AetherError::Numeric(format!(
                "add_assign length mismatch: {} vs {}",
                self.data.len(),
                other.data.len()
            )));
        }
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a += *b;
        }
        Ok(())
    }

    /// Dot product of equal-length tensors.
    pub fn dot(&self, other: &[f32]) -> Result<f32> {
        if self.data.len() != other.len() {
            return Err(AetherError::Numeric(format!(
                "dot length mismatch: {} vs {}",
                self.data.len(),
                other.len()
            )));
        }
        Ok(dot_f32(&self.data, other))
    }

    pub fn max_index(&self) -> Option<usize> {
        let mut best = None;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in self.data.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = Some(i);
            }
        }
        best
    }
}

/// Contiguous dot product; the compiler vectorizes this loop for f32 slices.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let j = i * 4;
        acc0 += a[j] * b[j];
        acc1 += a[j + 1] * b[j + 1];
        acc2 += a[j + 2] * b[j + 2];
        acc3 += a[j + 3] * b[j + 3];
    }
    let mut acc = acc0 + acc1 + acc2 + acc3;
    for i in chunks * 4..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Row-major matrix stored in a ggml block format.
///
/// `rows x cols` with `cols` elements per row, quantized in blocks. The payload
/// is the raw GGUF byte slice; nothing is dequantized until a row is needed.
#[derive(Clone)]
pub struct QuantMatrix {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    data: Vec<u8>,
}

impl QuantMatrix {
    pub fn new(ty: GgmlType, rows: usize, cols: usize, data: Vec<u8>) -> Result<Self> {
        let row_bytes = ty.row_bytes(cols)?;
        let expect = row_bytes
            .checked_mul(rows)
            .ok_or_else(|| AetherError::Numeric("matrix size overflow".into()))?;
        if data.len() != expect {
            return Err(AetherError::InvalidFormat(format!(
                "{} matrix {rows}x{cols}: expected {expect} bytes, got {}",
                ty.name(),
                data.len()
            )));
        }
        Ok(QuantMatrix { ty, rows, cols, row_bytes, data })
    }

    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// Stored payload bytes for detecting accidental relocation.
    pub fn raw(&self) -> &[u8] {
        &self.data
    }

    /// Dequantize one row into `out` (must be `cols` long).
    pub fn row_into(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if row >= self.rows {
            return Err(AetherError::Numeric(format!(
                "row {row} out of range (rows={})",
                self.rows
            )));
        }
        if out.len() != self.cols {
            return Err(AetherError::Numeric(format!(
                "row buffer has {} elements, expected {}",
                out.len(),
                self.cols
            )));
        }
        let start = row * self.row_bytes;
        dequantize(self.ty, &self.data[start..start + self.row_bytes], out)
    }

    /// Dot product of one stored row with a dense vector.
    pub fn dot_row(&self, row: usize, x: &[f32], scratch: &mut Vec<f32>) -> Result<f32> {
        if scratch.len() != self.cols {
            scratch.resize(self.cols, 0.0);
        }
        self.row_into(row, scratch)?;
        Ok(dot_f32(scratch, x))
    }

    /// Materialize the whole matrix as f32 (used by tests and by the F32 policy).
    pub fn to_dense(&self) -> Result<Tensor> {
        let mut data = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            let start = r * self.cols;
            self.row_into(r, &mut data[start..start + self.cols])?;
        }
        Tensor::from_vec(vec![self.rows, self.cols], data)
    }
}

/// RMSNorm with the epsilon convention used by llama-family models.
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    debug_assert_eq!(x.len(), weight.len());
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(weight).map(|(&v, &w)| v * scale * w).collect()
}

/// Numerically stable softmax over a slice, in place.
pub fn softmax_inplace(x: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in x.iter_mut() {
            *v /= sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_normalizes_to_unit_rms_before_weighting() {
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        let w = vec![1.0f32; 4];
        let y = rmsnorm(&x, &w, 1e-6);
        let ms: f32 = y.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((ms - 1.0).abs() < 1e-5, "rms={ms}");
    }

    #[test]
    fn rmsnorm_applies_weight() {
        let x = vec![3.0f32, 4.0];
        let w = vec![2.0f32, 0.5];
        let y = rmsnorm(&x, &w, 0.0);
        // rms = sqrt(12.5) 
        let s = (12.5f32).sqrt();
        assert!((y[0] - 3.0 / s * 2.0).abs() < 1e-5);
        assert!((y[1] - 4.0 / s * 0.5).abs() < 1e-5);
    }

    #[test]
    fn softmax_is_stable_for_large_values() {
        let mut x = vec![1000.0f32, 1001.0, 999.0];
        softmax_inplace(&mut x);
        let s: f32 = x.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert!(x[1] > x[0] && x[0] > x[2]);
    }

    #[test]
    fn dot_matches_naive_on_odd_lengths() {
        let a: Vec<f32> = (0..37).map(|i| i as f32 * 0.25).collect();
        let b: Vec<f32> = (0..37).map(|i| 1.0 - i as f32 * 0.1).collect();
        let naive: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot_f32(&a, &b) - naive).abs() < 1e-3);
    }

    #[test]
    fn quant_matrix_roundtrip_rows() {
        // F32 matrix: 2 rows x 4 cols
        let mut data = Vec::new();
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let m = QuantMatrix::new(GgmlType::F32, 2, 4, data).unwrap();
        let mut row = vec![0f32; 4];
        m.row_into(1, &mut row).unwrap();
        assert_eq!(row, vec![5.0, 6.0, 7.0, 8.0]);
        let x = vec![1.0f32, 0.0, 0.0, 1.0];
        let mut scratch = Vec::new();
        let d = m.dot_row(0, &x, &mut scratch).unwrap();
        assert!((d - 5.0).abs() < 1e-6);
        assert!(m.row_into(2, &mut row).is_err());
    }
}
