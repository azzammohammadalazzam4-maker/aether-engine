// The GGML type names (Q2_K, Q4_K, ...) are the on-disk format names from the
// GGUF specification; renaming them in Rust would make the mapping harder to
// audit against the spec, so the style lint is allowed deliberately.
#![allow(non_camel_case_types)]

//! ggml block formats: identification, sizes and dequantization to f32.
//!
//! The block layouts are ports of the reference `ggml-quants.c` decoders. Each
//! function documents the exact byte layout it consumes so the mapping can be
//! audited against the source format.
//!
//! Supported: F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K,
//! Q6_K. Q8_1/Q8_K/IQ* are recognised (so error messages are precise) but not
//! decoded yet — they report `Unsupported` instead of silently producing noise.

use aether_core::{AetherError, Result};

/// Tensor element type identifiers as stored in GGUF `ggml_type`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    Other(u32),
}

impl GgmlType {
    pub fn from_id(id: u32) -> GgmlType {
        match id {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            8 => GgmlType::Q8_0,
            9 => GgmlType::Q8_1,
            10 => GgmlType::Q2_K,
            11 => GgmlType::Q3_K,
            12 => GgmlType::Q4_K,
            13 => GgmlType::Q5_K,
            14 => GgmlType::Q6_K,
            15 => GgmlType::Q8_K,
            other => GgmlType::Other(other),
        }
    }

    pub fn id(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q4_1 => 3,
            GgmlType::Q5_0 => 6,
            GgmlType::Q5_1 => 7,
            GgmlType::Q8_0 => 8,
            GgmlType::Q8_1 => 9,
            GgmlType::Q2_K => 10,
            GgmlType::Q3_K => 11,
            GgmlType::Q4_K => 12,
            GgmlType::Q5_K => 13,
            GgmlType::Q6_K => 14,
            GgmlType::Q8_K => 15,
            GgmlType::Other(v) => v,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            GgmlType::F32 => "F32",
            GgmlType::F16 => "F16",
            GgmlType::Q4_0 => "Q4_0",
            GgmlType::Q4_1 => "Q4_1",
            GgmlType::Q5_0 => "Q5_0",
            GgmlType::Q5_1 => "Q5_1",
            GgmlType::Q8_0 => "Q8_0",
            GgmlType::Q8_1 => "Q8_1",
            GgmlType::Q2_K => "Q2_K",
            GgmlType::Q3_K => "Q3_K",
            GgmlType::Q4_K => "Q4_K",
            GgmlType::Q5_K => "Q5_K",
            GgmlType::Q6_K => "Q6_K",
            GgmlType::Q8_K => "Q8_K",
            GgmlType::Other(_) => "unknown",
        }
    }

    /// Elements per block.
    pub fn block_size(self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::F16 => 1,
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1
            | GgmlType::Q8_0 | GgmlType::Q8_1 => 32,
            GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::Q4_K | GgmlType::Q5_K
            | GgmlType::Q6_K | GgmlType::Q8_K => 256,
            GgmlType::Other(_) => 0,
        }
    }

    /// Bytes per block.
    pub fn type_size(self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 => 2,
            GgmlType::Q4_0 => 18,
            GgmlType::Q4_1 => 20,
            GgmlType::Q5_0 => 22,
            GgmlType::Q5_1 => 24,
            GgmlType::Q8_0 => 34,
            GgmlType::Q8_1 => 36,
            GgmlType::Q2_K => 84,
            GgmlType::Q3_K => 110,
            GgmlType::Q4_K => 144,
            GgmlType::Q5_K => 176,
            GgmlType::Q6_K => 210,
            GgmlType::Q8_K => 292,
            GgmlType::Other(_) => 0,
        }
    }

    /// Bytes required to store `n` elements (n must be a multiple of the block size).
    pub fn row_bytes(self, n: usize) -> Result<usize> {
        let bs = self.block_size();
        if bs == 0 {
            return Err(AetherError::Unsupported(format!(
                "quantization type id {} is not implemented",
                self.id()
            )));
        }
        if bs > 1 && n % bs != 0 {
            return Err(AetherError::InvalidFormat(format!(
                "{} row of {n} elements is not a multiple of block size {bs}",
                self.name()
            )));
        }
        Ok(n / bs * self.type_size())
    }

    pub fn is_decodable(self) -> bool {
        matches!(
            self,
            GgmlType::F32
                | GgmlType::F16
                | GgmlType::Q4_0
                | GgmlType::Q4_1
                | GgmlType::Q5_0
                | GgmlType::Q5_1
                | GgmlType::Q8_0
                | GgmlType::Q2_K
                | GgmlType::Q3_K
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
        )
    }

    /// Bits per weight, useful for memory estimates.
    pub fn bits_per_weight(self) -> f64 {
        let bs = self.block_size() as f64;
        if bs == 0.0 {
            return 0.0;
        }
        self.type_size() as f64 * 8.0 / bs
    }
}

/// Decode an IEEE-754 binary16 value.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // subnormal: normalize
            let mut e = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x0400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            (sign << 31) | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

#[inline]
fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// `get_scale_min_k4` from the reference Q4_K decoder.
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8], d: &mut u8, m: &mut u8) {
    if j < 4 {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/// Dequantize `src` (whole blocks) into `dst`, which must have exactly
/// `blocks * block_size` elements.
pub fn dequantize(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    let bs = ty.block_size();
    let ts = ty.type_size();
    if bs == 0 {
        return Err(AetherError::Unsupported(format!(
            "dequantization of {} is not implemented",
            ty.name()
        )));
    }
    if src.len() % ts != 0 {
        return Err(AetherError::InvalidFormat(format!(
            "{} payload length {} is not a multiple of block size {ts}",
            ty.name(),
            src.len()
        )));
    }
    let blocks = src.len() / ts;
    if dst.len() != blocks * bs {
        return Err(AetherError::Numeric(format!(
            "{} dequantize: dst has {} elements, blocks require {}",
            ty.name(),
            dst.len(),
            blocks * bs
        )));
    }
    for i in 0..blocks {
        let b = &src[i * ts..(i + 1) * ts];
        let out = &mut dst[i * bs..(i + 1) * bs];
        match ty {
            GgmlType::F32 => {
                for (k, o) in out.iter_mut().enumerate() {
                    *o = f32::from_le_bytes([
                        b[k * 4],
                        b[k * 4 + 1],
                        b[k * 4 + 2],
                        b[k * 4 + 3],
                    ]);
                }
            }
            GgmlType::F16 => {
                for (k, o) in out.iter_mut().enumerate() {
                    *o = f16_at(b, k * 2);
                }
            }
            GgmlType::Q4_0 => {
                let d = f16_at(b, 0);
                let qs = &b[2..18];
                for j in 0..16 {
                    out[j] = d * ((qs[j] & 0x0f) as i8 - 8) as f32;
                    out[j + 16] = d * ((qs[j] >> 4) as i8 - 8) as f32;
                }
            }
            GgmlType::Q4_1 => {
                let d = f16_at(b, 0);
                let m = f16_at(b, 2);
                let qs = &b[4..20];
                for j in 0..16 {
                    out[j] = d * (qs[j] & 0x0f) as f32 + m;
                    out[j + 16] = d * (qs[j] >> 4) as f32 + m;
                }
            }
            GgmlType::Q5_0 => {
                let d = f16_at(b, 0);
                let qh = u32_at(b, 2);
                let qs = &b[6..22];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    let v0 = ((qs[j] & 0x0f) as u32 | xh0) as i32 - 16;
                    let v1 = ((qs[j] >> 4) as u32 | xh1) as i32 - 16;
                    out[j] = d * v0 as f32;
                    out[j + 16] = d * v1 as f32;
                }
            }
            GgmlType::Q5_1 => {
                let d = f16_at(b, 0);
                let m = f16_at(b, 2);
                let qh = u32_at(b, 4);
                let qs = &b[8..24];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    let v0 = (qs[j] & 0x0f) as u32 | xh0;
                    let v1 = (qs[j] >> 4) as u32 | xh1;
                    out[j] = d * v0 as f32 + m;
                    out[j + 16] = d * v1 as f32 + m;
                }
            }
            GgmlType::Q8_0 => {
                let d = f16_at(b, 0);
                for j in 0..32 {
                    out[j] = d * (b[2 + j] as i8) as f32;
                }
            }
            GgmlType::Q2_K => {
                let d = f16_at(b, 0);
                let dmin = f16_at(b, 2);
                let scales = &b[4..20];
                let qs = &b[20..84];
                let mut is = 0usize;
                let mut oi = 0usize;
                for n in 0..2 {
                    let mut shift = 0u32;
                    let q = &qs[n * 32..n * 32 + 32];
                    for _j in 0..4 {
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0x0f) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for l in 0..16 {
                            out[oi + l] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                        }
                        oi += 16;
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0x0f) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for l in 0..16 {
                            out[oi + l] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                        }
                        oi += 16;
                        shift += 2;
                    }
                }
            }
            GgmlType::Q3_K => {
                let d_all = f16_at(b, 108);
                let hmask = &b[0..32];
                let qs = &b[32..96];
                let raw = &b[96..108];
                // Rebuild the 16 6-bit scales packed in the 12 scale bytes.
                let aux0 = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                let aux1 = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
                let tmp = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
                let kmask1 = 0x0303_0303u32;
                let kmask2 = 0x0f0f_0f0fu32;
                let a0 = (aux0 & kmask2) | (((tmp >> 0) & kmask1) << 4);
                let a1 = (aux1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
                let a2 = ((aux0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                let a3 = ((aux1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                let mut scales = [0i8; 16];
                for (k, w) in [a0, a1, a2, a3].iter().enumerate() {
                    for j in 0..4 {
                        scales[k * 4 + j] = ((w >> (8 * j)) & 0xff) as u8 as i8;
                    }
                }
                let mut is = 0usize;
                let mut oi = 0usize;
                for n in 0..2 {
                    let mut shift = 0u32;
                    let mut m = 1u8;
                    let q = &qs[n * 32..n * 32 + 32];
                    let hm = &hmask[n * 32..n * 32 + 32];
                    for _j in 0..4 {
                        let dl = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let bits = ((q[l] >> shift) & 3) as i32;
                            let off = if hm[l] & m != 0 { 0 } else { 4 };
                            out[oi + l] = dl * (bits - off) as f32;
                        }
                        oi += 16;
                        let dl2 = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let bits = ((q[l + 16] >> shift) & 3) as i32;
                            let off = if hm[l + 16] & m != 0 { 0 } else { 4 };
                            out[oi + l] = dl2 * (bits - off) as f32;
                        }
                        oi += 16;
                        shift += 2;
                        m <<= 1;
                    }
                }
            }
            GgmlType::Q4_K => {
                let d = f16_at(b, 0);
                let dmin = f16_at(b, 2);
                let scales = &b[4..16];
                let qs = &b[16..144];
                let mut is = 0usize;
                let mut oi = 0usize;
                for _j in 0..4 {
                    let (mut sc, mut m) = (0u8, 0u8);
                    get_scale_min_k4(is, scales, &mut sc, &mut m);
                    let d1 = d * sc as f32;
                    let m1 = dmin * m as f32;
                    get_scale_min_k4(is + 1, scales, &mut sc, &mut m);
                    let d2 = d * sc as f32;
                    let m2 = dmin * m as f32;
                    let q = &qs[is * 16..is * 16 + 32];
                    for l in 0..32 {
                        out[oi + l] = d1 * (q[l] & 0x0f) as f32 - m1;
                    }
                    oi += 32;
                    for l in 0..32 {
                        out[oi + l] = d2 * (q[l] >> 4) as f32 - m2;
                    }
                    oi += 32;
                    is += 2;
                }
            }
            GgmlType::Q5_K => {
                let d = f16_at(b, 0);
                let dmin = f16_at(b, 2);
                let scales = &b[4..16];
                let qh = &b[16..48];
                let ql_all = &b[48..176];
                let mut is = 0usize;
                let mut oi = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in 0..4 {
                    let ql = &ql_all[j * 32..j * 32 + 32];
                    let (mut sc, mut m) = (0u8, 0u8);
                    get_scale_min_k4(is, scales, &mut sc, &mut m);
                    let d1 = d * sc as f32;
                    let m1 = dmin * m as f32;
                    get_scale_min_k4(is + 1, scales, &mut sc, &mut m);
                    let d2 = d * sc as f32;
                    let m2 = dmin * m as f32;
                    for l in 0..32 {
                        let hi = if qh[l] & u1 != 0 { 16u32 } else { 0 };
                        out[oi + l] = d1 * ((ql[l] & 0x0f) as u32 + hi) as f32 - m1;
                    }
                    oi += 32;
                    for l in 0..32 {
                        let hi = if qh[l] & u2 != 0 { 16u32 } else { 0 };
                        out[oi + l] = d2 * ((ql[l] >> 4) as u32 + hi) as f32 - m2;
                    }
                    oi += 32;
                    is += 2;
                    u1 <<= 1;
                    u2 <<= 1;
                }
            }
            GgmlType::Q6_K => {
                let ql = &b[0..128];
                let qh = &b[128..192];
                let sc = &b[192..208];
                let d = f16_at(b, 208);
                let mut oi = 0usize;
                for n in 0..2 {
                    let ql_n = &ql[n * 64..n * 64 + 64];
                    let qh_n = &qh[n * 32..n * 32 + 32];
                    let sc_n = &sc[n * 8..n * 8 + 8];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql_n[l] & 0x0f) as i32) | (((qh_n[l] >> 0) & 3) as i32) << 4) - 32;
                        let q2 = (((ql_n[l + 32] & 0x0f) as i32) | (((qh_n[l] >> 2) & 3) as i32) << 4) - 32;
                        let q3 = (((ql_n[l] >> 4) as i32) | (((qh_n[l] >> 4) & 3) as i32) << 4) - 32;
                        let q4 = (((ql_n[l + 32] >> 4) as i32) | (((qh_n[l] >> 6) & 3) as i32) << 4) - 32;
                        // scales are signed 8-bit in Q6_K
                        out[oi + l] = d * sc_n[is] as i8 as f32 * q1 as f32;
                        out[oi + l + 32] = d * sc_n[is + 2] as i8 as f32 * q2 as f32;
                        out[oi + l + 64] = d * sc_n[is + 4] as i8 as f32 * q3 as f32;
                        out[oi + l + 96] = d * sc_n[is + 6] as i8 as f32 * q4 as f32;
                    }
                    oi += 128;
                }
            }
            GgmlType::Other(_) | GgmlType::Q8_1 | GgmlType::Q8_K => {
                return Err(AetherError::Unsupported(format!(
                    "dequantization of {} is not implemented",
                    ty.name()
                )))
            }
        }
    }
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    fn q8_0_block(d: f32, qs: [i8; 32]) -> Vec<u8> {
        let dh = f32_to_f16_bits(d);
        let mut v = Vec::with_capacity(34);
        v.extend_from_slice(&dh.to_le_bytes());
        for q in qs {
            v.push(q as u8);
        }
        v
    }

    /// Minimal round-trip helper: encode f32 as binary16 bits (test-only, exact
    /// for values that are representable in 11-bit precision).
    fn f32_to_f16_bits(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 31) & 1) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x7f_ffff;
        if exp == 0 {
            return sign << 15;
        }
        let e = exp - 127 + 15;
        if e <= 0 {
            return sign << 15;
        }
        if e >= 31 {
            return (sign << 15) | (0x1f << 10);
        }
        let m = (mant >> 13) as u16;
        (sign << 15) | ((e as u16) << 10) | m
    }

    #[test]
    fn f16_roundtrip_simple_values() {
        for v in [0.0f32, 1.0, 0.5, -2.0, 3.5, -0.25] {
            let h = f32_to_f16_bits(v);
            assert!((f16_to_f32(h) - v).abs() < 1e-6, "v={v}");
        }
    }

    #[test]
    fn f16_subnormal_and_special() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
        // smallest subnormal = 2^-24
        assert!((f16_to_f32(0x0001) - 2f32.powi(-24)).abs() < 1e-12);
    }

    #[test]
    fn q8_0_dequantizes_reference_block() {
        let mut qs = [0i8; 32];
        for (i, q) in qs.iter_mut().enumerate() {
            *q = (i as i8) - 16;
        }
        let bytes = q8_0_block(0.5, qs);
        let mut out = vec![0f32; 32];
        dequantize(GgmlType::Q8_0, &bytes, &mut out).unwrap();
        for i in 0..32 {
            assert!((out[i] - 0.5 * ((i as i32) - 16) as f32).abs() < 1e-6, "i={i}");
        }
    }

    #[test]
    fn q4_0_uses_signed_nibbles_with_offset() {
        // d = 1.0, all nibbles 0b1000 => low = 8-8 = 0, high = 8-8 = 0
        let d = f32_to_f16_bits(1.0).to_le_bytes();
        let mut bytes = vec![d[0], d[1]];
        bytes.extend_from_slice(&[0x88u8; 16]);
        let mut out = vec![9f32; 32];
        dequantize(GgmlType::Q4_0, &bytes, &mut out).unwrap();
        assert!(out.iter().all(|v| v.abs() < 1e-6), "{out:?}");
        // now nibble 0xF => 15-8 = 7
        bytes[2] = 0xff;
        dequantize(GgmlType::Q4_0, &bytes, &mut out).unwrap();
        assert!((out[0] - 7.0).abs() < 1e-6);
        assert!((out[16] - 7.0).abs() < 1e-6);
    }

    #[test]
    fn row_bytes_rejects_unaligned_rows() {
        let e = GgmlType::Q4_K.row_bytes(576).unwrap_err();
        assert!(format!("{e}").contains("not a multiple of block size 256"));
        assert_eq!(GgmlType::Q4_K.row_bytes(256).unwrap(), 144);
        assert_eq!(GgmlType::Q8_0.row_bytes(576).unwrap(), 612);
        assert_eq!(GgmlType::F32.row_bytes(576).unwrap(), 2304);
    }

    #[test]
    fn unsupported_type_is_reported_not_silently_corrupted() {
        let e = dequantize(GgmlType::Q8_K, &[0u8; 292], &mut [0f32; 256]).unwrap_err();
        assert!(format!("{e}").contains("not implemented"));
    }

    #[test]
    fn q6_k_and_q4_k_payload_sizes_match_layout() {
        assert_eq!(GgmlType::Q6_K.type_size(), 210);
        assert_eq!(GgmlType::Q4_K.type_size(), 144);
        assert_eq!(GgmlType::Q5_K.type_size(), 176);
        assert_eq!(GgmlType::Q3_K.type_size(), 110);
        assert_eq!(GgmlType::Q2_K.type_size(), 84);
    }
}
