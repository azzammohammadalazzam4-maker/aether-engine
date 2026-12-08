//! GGUF container reader (v2 and v3).
//!
//! Only the header, metadata and tensor table are parsed up front; tensor
//! payloads are read on demand with positioned reads, so opening a model costs
//! a few hundred kilobytes of I/O rather than the full file.
//!
//! Spec reference: the `gguf` container description from the ggml project
//! (little endian, length-prefixed strings, 32-byte aligned tensor data).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};

use aether_core::{invalid, AetherError, Result};
use aether_quantization::GgmlType;

/// A GGUF metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    pub fn type_name(&self) -> &'static str {
        match self {
            MetaValue::U8(_) => "u8",
            MetaValue::I8(_) => "i8",
            MetaValue::U16(_) => "u16",
            MetaValue::I16(_) => "i16",
            MetaValue::U32(_) => "u32",
            MetaValue::I32(_) => "i32",
            MetaValue::F32(_) => "f32",
            MetaValue::Bool(_) => "bool",
            MetaValue::Str(_) => "string",
            MetaValue::Array(_) => "array",
            MetaValue::U64(_) => "u64",
            MetaValue::I64(_) => "i64",
            MetaValue::F64(_) => "f64",
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            MetaValue::U8(v) => Some(v as u64),
            MetaValue::U16(v) => Some(v as u64),
            MetaValue::U32(v) => Some(v as u64),
            MetaValue::U64(v) => Some(v),
            MetaValue::I8(v) if v >= 0 => Some(v as u64),
            MetaValue::I16(v) if v >= 0 => Some(v as u64),
            MetaValue::I32(v) if v >= 0 => Some(v as u64),
            MetaValue::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            MetaValue::F32(v) => Some(v as f64),
            MetaValue::F64(v) => Some(v),
            MetaValue::U32(v) => Some(v as f64),
            MetaValue::I32(v) => Some(v as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_strings(&self) -> Option<Vec<&str>> {
        self.as_array().map(|a| a.iter().filter_map(|v| v.as_str()).collect())
    }
}

/// Tensor table entry.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub offset: u64,
}

impl TensorInfo {
    /// Elements per row (ggml ne[0]).
    pub fn row_len(&self) -> usize {
        self.dims.first().copied().unwrap_or(0) as usize
    }

    /// Number of rows (product of the remaining dims).
    pub fn rows(&self) -> usize {
        self.dims.iter().skip(1).map(|&d| d as usize).product::<usize>().max(1)
    }

    pub fn elements(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product()
    }

    pub fn byte_len(&self) -> Result<usize> {
        let row_bytes = self.ty.row_bytes(self.row_len())?;
        Ok(row_bytes * self.rows())
    }
}

/// Parsed GGUF file handle: metadata + tensor table + on-demand payload reads.
#[derive(Debug)]
pub struct GgufFile {
    path: PathBuf,
    version: u32,
    metadata: BTreeMap<String, MetaValue>,
    tensors: Vec<TensorInfo>,
    index: BTreeMap<String, usize>,
    data_offset: u64,
    file_size: u64,
    alignment: u64,
}

impl GgufFile {
    /// Open and parse only the container structures.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let file_size = file.metadata()?.len();
        let mut r = Reader::new(BufReader::new(file));

        let magic = r.fixed::<4>()?;
        if &magic != b"GGUF" {
            return Err(invalid(format!(
                "magic is {:?}, expected \"GGUF\" (not a GGUF file)",
                String::from_utf8_lossy(&magic)
            )));
        }
        let version = r.u32()?;
        if version < 2 || version > 3 {
            return Err(invalid(format!(
                "container version {version} is not supported (v2 and v3 are)"
            )));
        }
        let n_tensors = r.u64()? as usize;
        let n_kv = r.u64()? as usize;
        if n_tensors > 1_000_000 || n_kv > 1_000_000 {
            return Err(invalid(format!(
                "implausible header: {n_tensors} tensors, {n_kv} metadata entries"
            )));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            let vtype = r.u32()?;
            let value = read_value(&mut r, vtype, 0)?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(n_tensors);
        let mut index = BTreeMap::new();
        for i in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            if n_dims == 0 || n_dims > 4 {
                return Err(invalid(format!(
                    "tensor {name}: invalid dimension count {n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            if dims.iter().any(|&d| d == 0) {
                return Err(invalid(format!("tensor {name}: zero-sized dimension {dims:?}")));
            }
            let ty = GgmlType::from_id(r.u32()?);
            let offset = r.u64()?;
            index.insert(name.clone(), i);
            tensors.push(TensorInfo { name, dims, ty, offset });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(invalid(format!("general.alignment {alignment} is not a power of two")));
        }
        let header_end = r.pos;
        let data_offset = (header_end + alignment - 1) / alignment * alignment;

        // Validate every tensor fits inside the file.
        for t in &tensors {
            let len = t.byte_len()?;
            let end = data_offset
                .checked_add(t.offset)
                .and_then(|v| v.checked_add(len as u64))
                .ok_or_else(|| invalid(format!("tensor {}: offset overflow", t.name)))?;
            if end > file_size {
                return Err(invalid(format!(
                    "tensor {} claims bytes up to {end} but the file is {file_size} bytes",
                    t.name
                )));
            }
        }

        Ok(GgufFile {
            path,
            version,
            metadata,
            tensors,
            index,
            data_offset,
            file_size,
            alignment,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    pub fn metadata(&self) -> &BTreeMap<String, MetaValue> {
        &self.metadata
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.meta(key).and_then(|v| v.as_u64())
    }

    pub fn meta_f64(&self, key: &str) -> Option<f64> {
        self.meta(key).and_then(|v| v.as_f64())
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.meta(key).and_then(|v| v.as_str())
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    /// Read a tensor payload. Errors if the tensor is absent or unreadable.
    pub fn tensor_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let info = self
            .tensor(name)
            .ok_or_else(|| AetherError::NotFound(format!("tensor {name}")))?;
        let len = info.byte_len()?;
        self.read_at(self.data_offset + info.offset, len)
    }

    /// Positioned read of `len` bytes at absolute file offset.
    pub fn read_at(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; len];
        let f = File::open(&self.path)?;
        positioned_read(&f, &mut buf, offset)?;
        Ok(buf)
    }

    /// Total bytes the tensor payloads occupy, computed from the table.
    pub fn weight_bytes(&self) -> Result<u64> {
        let mut total = 0u64;
        for t in &self.tensors {
            total += t.byte_len()? as u64;
        }
        Ok(total)
    }

    /// Bytes per weight across the file (stored payload only).
    pub fn bits_per_weight(&self) -> f64 {
        let mut bits = 0f64;
        let mut elems = 0f64;
        for t in &self.tensors {
            let e = t.elements() as f64;
            bits += e * t.ty.bits_per_weight();
            elems += e;
        }
        if elems == 0.0 {
            0.0
        } else {
            bits / elems
        }
    }
}

#[cfg(windows)]
fn positioned_read(f: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        let n = f.seek_read(&mut buf[done..], offset + done as u64)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read"));
        }
        done += n;
    }
    Ok(())
}

#[cfg(unix)]
fn positioned_read(f: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        let n = f.read_at(&mut buf[done..], offset + done as u64)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read"));
        }
        done += n;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Low-level reader
// ---------------------------------------------------------------------------

struct Reader<R: Read> {
    inner: R,
    pos: u64,
}

impl<R: Read> Reader<R> {
    fn new(inner: R) -> Self {
        Reader { inner, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; n];
        self.inner.read_exact(&mut buf)?;
        self.pos += n as u64;
        Ok(buf)
    }

    fn fixed<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut buf = [0u8; N];
        self.inner.read_exact(&mut buf)?;
        self.pos += N as u64;
        Ok(buf)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.fixed::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.fixed::<2>()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.fixed::<4>()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.fixed::<8>()?))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.fixed::<4>()?))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.fixed::<8>()?))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        if len > 64 * 1024 * 1024 {
            return Err(invalid(format!("string length {len} exceeds 64 MiB limit")));
        }
        let bytes = self.take(len)?;
        String::from_utf8(bytes).map_err(|e| invalid(format!("metadata string is not UTF-8: {e}")))
    }
}

fn read_value<R: Read>(r: &mut Reader<R>, vtype: u32, depth: usize) -> Result<MetaValue> {
    if depth > 8 {
        return Err(invalid("metadata arrays nested too deeply"));
    }
    Ok(match vtype {
        0 => MetaValue::U8(r.u8()?),
        1 => MetaValue::I8(r.u8()? as i8),
        2 => MetaValue::U16(r.u16()?),
        3 => MetaValue::I16(r.u16()? as i16),
        4 => MetaValue::U32(r.u32()?),
        5 => MetaValue::I32(r.u32()? as i32),
        6 => MetaValue::F32(r.f32()?),
        7 => MetaValue::Bool(r.u8()? != 0),
        8 => MetaValue::Str(r.string()?),
        9 => {
            let etype = r.u32()?;
            let n = r.u64()? as usize;
            // Guard against absurd allocations before we start pushing.
            let per_elem = match etype {
                0 | 1 | 7 => 1,
                2 | 3 => 2,
                4 | 5 | 6 => 4,
                8 | 9 | 11 => 8,
                _ => 8,
            };
            if n.saturating_mul(per_elem) > 512 * 1024 * 1024 {
                return Err(invalid(format!(
                    "metadata array of {n} elements exceeds the 512 MiB parsing limit"
                )));
            }
            let mut items = Vec::with_capacity(n.min(1 << 20));
            for _ in 0..n {
                items.push(read_value(r, etype, depth + 1)?);
            }
            MetaValue::Array(items)
        }
        10 => MetaValue::U64(r.u64()?),
        11 => MetaValue::I64(r.u64()? as i64),
        12 => MetaValue::F64(r.f64()?),
        other => {
            return Err(invalid(format!("unknown metadata value type {other}")));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_gguf(entries: &[(&str, u32, &[u8])], tensors: &[(&str, Vec<u64>, u32, u64)], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for (k, ty, v) in entries {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(v);
        }
        for (name, dims, ty, off) in tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(payload);
        out
    }

    fn write_tmp(name: &str, bytes: &[u8]) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn parses_header_metadata_and_tensor_table() {
        let mut arch = Vec::new();
        arch.extend_from_slice(&(5u64).to_le_bytes());
        arch.extend_from_slice(b"llama");
        let mut align = Vec::new();
        align.extend_from_slice(&32u32.to_le_bytes());
        let mut f32row = Vec::new();
        for v in [1.0f32, 2.0] {
            f32row.extend_from_slice(&v.to_le_bytes());
        }
        let file = build_gguf(
            &[("general.architecture", 8, &arch), ("general.alignment", 4, &align)],
            &[("w", vec![2, 1], 0, 0)],
            &f32row,
        );
        let path = write_tmp("aether_gguf_test_ok.gguf", &file);
        let g = GgufFile::open(&path).unwrap();
        assert_eq!(g.version(), 3);
        assert_eq!(g.meta_str("general.architecture"), Some("llama"));
        assert_eq!(g.alignment(), 32);
        assert_eq!(g.tensors().len(), 1);
        let t = g.tensor("w").unwrap();
        assert_eq!(t.row_len(), 2);
        assert_eq!(t.rows(), 1);
        assert_eq!(t.ty, GgmlType::F32);
        assert_eq!(g.tensor_bytes("w").unwrap(), f32row);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_bad_magic_and_version() {
        let p1 = write_tmp("aether_gguf_test_badmagic.gguf", b"NOPE\x03\x00\x00\x00");
        let e = GgufFile::open(&p1).unwrap_err();
        assert!(format!("{e}").contains("expected \"GGUF\""), "{e}");
        let _ = std::fs::remove_file(p1);

        let mut bad = Vec::new();
        bad.extend_from_slice(b"GGUF");
        bad.extend_from_slice(&7u32.to_le_bytes());
        bad.extend_from_slice(&0u64.to_le_bytes());
        bad.extend_from_slice(&0u64.to_le_bytes());
        let p2 = write_tmp("aether_gguf_test_badver.gguf", &bad);
        let e = GgufFile::open(&p2).unwrap_err();
        assert!(format!("{e}").contains("version 7"), "{e}");
        let _ = std::fs::remove_file(p2);
    }

    #[test]
    fn rejects_tensor_that_exceeds_file() {
        let file = build_gguf(&[], &[("huge", vec![1024, 1024], 0, 0)], &[]);
        let path = write_tmp("aether_gguf_test_truncated.gguf", &file);
        let e = GgufFile::open(&path).unwrap_err();
        assert!(format!("{e}").contains("the file is"), "{e}");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn metadata_accessors_are_type_checked() {
        let v = MetaValue::Str("x".into());
        assert_eq!(v.as_str(), Some("x"));
        assert_eq!(v.as_u64(), None);
        assert_eq!(MetaValue::U32(7).as_usize(), Some(7));
        assert_eq!(MetaValue::F32(1.5).as_f64(), Some(1.5));
    }

    #[test]
    fn array_metadata_roundtrip() {
        // array<u32> with 3 items
        let mut arr = Vec::new();
        arr.extend_from_slice(&4u32.to_le_bytes()); // element type u32
        arr.extend_from_slice(&3u64.to_le_bytes()); // count
        for v in [7u32, 8, 9] {
            arr.extend_from_slice(&v.to_le_bytes());
        }
        let file = build_gguf(&[("nums", 9, &arr)], &[], &[]);
        let path = write_tmp("aether_gguf_test_array.gguf", &file);
        let g = GgufFile::open(&path).unwrap();
        let got: Vec<u64> = g.meta("nums").unwrap().as_array().unwrap().iter().filter_map(|v| v.as_u64()).collect();
        assert_eq!(got, vec![7, 8, 9]);
        let _ = std::fs::remove_file(path);
    }
}
