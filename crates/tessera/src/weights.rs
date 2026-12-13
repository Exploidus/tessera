use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset_start: usize,
    pub offset_end: usize,
}

/// Pure-Rust Safetensors reader (zero external dependencies).
pub struct SafetensorsFile {
    pub tensors: HashMap<String, TensorMeta>,
    data_base: usize,
    raw: Vec<u8>,
}

impl SafetensorsFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("failed to open safetensors: {e}"))?;
        let mut raw = Vec::new();
        f.read_to_end(&mut raw)
            .map_err(|e| format!("failed to read safetensors: {e}"))?;
        Self::from_bytes(raw)
    }

    pub fn from_bytes(raw: Vec<u8>) -> Result<Self, String> {
        if raw.len() < 8 {
            return Err("safetensors file too short".to_string());
        }
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        let data_base = 8usize
            .checked_add(header_len)
            .ok_or_else(|| "safetensors header overflow".to_string())?;
        if data_base > raw.len() {
            return Err("safetensors header exceeds file length".to_string());
        }
        let header_str = std::str::from_utf8(&raw[8..data_base])
            .map_err(|e| format!("invalid utf8 in safetensors header: {e}"))?;
        let tensors = parse_safetensors_header(header_str, raw.len() - data_base)?;
        Ok(Self {
            tensors,
            data_base,
            raw,
        })
    }

    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let m = self.tensors.get(name)?;
        self.raw
            .get(self.data_base + m.offset_start..self.data_base + m.offset_end)
    }

    pub fn tensor_f16_bits(&self, name: &str) -> Result<Vec<u16>, String> {
        let m = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        let bytes = self
            .tensor_bytes(name)
            .ok_or_else(|| format!("out-of-bounds tensor '{name}'"))?;
        match m.dtype.as_str() {
            "F16" => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect()),
            "F32" => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32_to_f16_bits(f32::from_le_bytes(*c)))
                .collect()),
            other => Err(format!("unsupported safetensors dtype '{other}'")),
        }
    }

    pub fn tensor_bf16_bits(&self, name: &str) -> Result<Vec<u16>, String> {
        let m = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        let bytes = self
            .tensor_bytes(name)
            .ok_or_else(|| format!("out-of-bounds tensor '{name}'"))?;
        match m.dtype.as_str() {
            "BF16" => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect()),
            "F32" => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| (f32::from_le_bytes(*c).to_bits() >> 16) as u16)
                .collect()),
            other => Err(format!("unsupported safetensors dtype '{other}' for bf16")),
        }
    }

    pub fn tensor_f32_vec(&self, name: &str) -> Result<Vec<f32>, String> {
        let m = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        let bytes = self
            .tensor_bytes(name)
            .ok_or_else(|| format!("out-of-bounds tensor '{name}'"))?;
        match m.dtype.as_str() {
            "F32" => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()),
            "BF16" => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
                .collect()),
            other => Err(format!("unsupported safetensors dtype '{other}' for f32")),
        }
    }

    pub fn encode_single_f16(name: &str, shape: &[usize], data: &[u16]) -> Vec<u8> {
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let nbytes = data.len() * 2;
        let header = format!(
            "{{\"{name}\":{{\"dtype\":\"F16\",\"shape\":[{shape_str}],\"data_offsets\":[0,{nbytes}]}}}}"
        );
        let hbytes = header.as_bytes();
        let mut out = Vec::with_capacity(8 + hbytes.len() + nbytes);
        out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        out.extend_from_slice(hbytes);
        for &v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

fn parse_safetensors_header(
    src: &str,
    data_len: usize,
) -> Result<HashMap<String, TensorMeta>, String> {
    let mut p = JsonScanner::new(src);
    p.expect_char('{')?;
    let mut map = HashMap::new();
    p.skip_ws();
    if p.peek() == Some('}') {
        let _ = p.pos + 1;
        return Ok(map);
    }
    loop {
        let key = p.parse_string()?;
        p.expect_char(':')?;
        if key == "__metadata__" {
            p.skip_value()?;
        } else {
            let meta = parse_tensor_meta(&mut p, data_len)?;
            map.insert(key, meta);
        }
        p.skip_ws();
        match p.peek() {
            Some(',') => p.pos += 1,
            Some('}') => {
                break;
            }
            other => return Err(format!("unexpected char in safetensors header: {other:?}")),
        }
    }
    Ok(map)
}

fn parse_tensor_meta(p: &mut JsonScanner<'_>, data_len: usize) -> Result<TensorMeta, String> {
    p.expect_char('{')?;
    let mut dtype = String::new();
    let mut shape = Vec::new();
    let mut offsets = Vec::new();
    loop {
        let k = p.parse_string()?;
        p.expect_char(':')?;
        match k.as_str() {
            "dtype" => dtype = p.parse_string()?,
            "shape" => shape = p.parse_usize_array()?,
            "data_offsets" => offsets = p.parse_usize_array()?,
            _ => p.skip_value()?,
        }
        p.skip_ws();
        match p.peek() {
            Some(',') => p.pos += 1,
            Some('}') => {
                p.pos += 1;
                break;
            }
            other => return Err(format!("unexpected char in tensor meta: {other:?}")),
        }
    }
    if offsets.len() != 2 || offsets[0] > offsets[1] || offsets[1] > data_len {
        return Err("invalid safetensors data_offsets".to_string());
    }
    Ok(TensorMeta {
        dtype,
        shape,
        offset_start: offsets[0],
        offset_end: offsets[1],
    })
}

struct JsonScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonScanner<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> Option<char> {
        self.skip_ws();
        self.bytes.get(self.pos).map(|&b| b as char)
    }
    fn expect_char(&mut self, expected: char) -> Result<(), String> {
        self.skip_ws();
        if self.bytes.get(self.pos).copied() == Some(expected as u8) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("expected '{expected}' at pos {}", self.pos))
        }
    }
    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_char('"')?;
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'\\' {
                self.pos += 2;
            } else if b == b'"' {
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| e.to_string())?
                    .to_string();
                self.pos += 1;
                return Ok(s);
            } else {
                self.pos += 1;
            }
        }
        Err("unterminated JSON string".to_string())
    }
    fn parse_usize(&mut self) -> Result<usize, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| e.to_string())?
            .parse::<usize>()
            .map_err(|e| e.to_string())
    }
    fn parse_usize_array(&mut self) -> Result<Vec<usize>, String> {
        self.expect_char('[')?;
        let mut out = Vec::new();
        if self.peek() == Some(']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_usize()?);
            match self.peek() {
                Some(',') => self.pos += 1,
                Some(']') => {
                    self.pos += 1;
                    break;
                }
                other => return Err(format!("unexpected char in array: {other:?}")),
            }
        }
        Ok(out)
    }
    fn skip_value(&mut self) -> Result<(), String> {
        match self.peek() {
            Some('"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some('{') => {
                self.pos += 1;
                if self.peek() == Some('}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect_char(':')?;
                    self.skip_value()?;
                    match self.peek() {
                        Some(',') => self.pos += 1,
                        Some('}') => {
                            self.pos += 1;
                            break;
                        }
                        other => return Err(format!("unexpected char in object: {other:?}")),
                    }
                }
                Ok(())
            }
            Some('[') => {
                self.pos += 1;
                if self.peek() == Some(']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    match self.peek() {
                        Some(',') => self.pos += 1,
                        Some(']') => {
                            self.pos += 1;
                            break;
                        }
                        other => return Err(format!("unexpected char in array: {other:?}")),
                    }
                }
                Ok(())
            }
            Some(_) => {
                while self.pos < self.bytes.len()
                    && !matches!(self.bytes[self.pos], b',' | b'}' | b']')
                {
                    self.pos += 1;
                }
                Ok(())
            }
            None => Err("unexpected EOF in JSON".to_string()),
        }
    }
}

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF"

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

/// Pure-Rust GGUF (v2/v3) reader.
pub struct GgufFile {
    pub version: u32,
    pub vocab_tokens: Vec<String>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub data_offset: usize,
    raw: Vec<u8>,
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("failed to open gguf: {e}"))?;
        let mut raw = Vec::new();
        f.read_to_end(&mut raw)
            .map_err(|e| format!("failed to read gguf: {e}"))?;
        Self::from_bytes(raw)
    }

    pub fn from_bytes(raw: Vec<u8>) -> Result<Self, String> {
        let mut cur = BinCursor::new(&raw);
        let magic = cur.read_u32()?;
        if magic != GGUF_MAGIC {
            return Err(format!("invalid GGUF magic: {magic:#x}"));
        }
        let version = cur.read_u32()?;
        if !(2..=3).contains(&version) {
            return Err(format!("unsupported GGUF version: {version}"));
        }
        let tensor_count_u64 = cur.read_u64()?;
        let kv_count_u64 = cur.read_u64()?;
        let remaining = raw.len().saturating_sub(cur.pos);
        // Each KV entry takes at least 12 bytes (8-byte str len + 4-byte vtype); each tensor takes >= 24 bytes.
        let kv_count = usize::try_from(kv_count_u64)
            .ok()
            .filter(|&n| n <= remaining / 12)
            .ok_or_else(|| format!("invalid GGUF kv_count: {kv_count_u64}"))?;
        let tensor_count = usize::try_from(tensor_count_u64)
            .ok()
            .filter(|&n| n <= remaining / 24)
            .ok_or_else(|| format!("invalid GGUF tensor_count: {tensor_count_u64}"))?;

        let mut vocab_tokens = Vec::new();
        let mut alignment = 32usize;
        for _ in 0..kv_count {
            let key = cur.read_gguf_str()?;
            let vtype = cur.read_u32()?;
            if key == "tokenizer.ggml.tokens" && vtype == 9 {
                let elem_type = cur.read_u32()?;
                let len_u64 = cur.read_u64()?;
                let rem_arr = raw.len().saturating_sub(cur.pos);
                let len = usize::try_from(len_u64)
                    .ok()
                    .filter(|&n| n <= rem_arr)
                    .ok_or_else(|| format!("invalid GGUF array len: {len_u64}"))?;
                if elem_type == 8 {
                    for _ in 0..len {
                        vocab_tokens.push(cur.read_gguf_str()?);
                    }
                } else {
                    for _ in 0..len {
                        cur.skip_gguf_value(elem_type)?;
                    }
                }
            } else if key == "general.alignment" && vtype == 4 {
                alignment = (cur.read_u32()? as usize).max(1);
            } else {
                cur.skip_gguf_value(vtype)?;
            }
        }

        let mut tensors = HashMap::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            let name = cur.read_gguf_str()?;
            let n_dims = cur.read_u32()? as usize;
            let rem_dims = raw.len().saturating_sub(cur.pos);
            if n_dims > 16 || n_dims.saturating_mul(8) > rem_dims {
                return Err(format!("invalid GGUF n_dims: {n_dims}"));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let ggml_type = cur.read_u32()?;
            let offset = cur.read_u64()?;
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                },
            );
        }

        let rem = cur.pos % alignment;
        let data_offset = if rem == 0 {
            cur.pos
        } else {
            cur.pos + (alignment - rem)
        };
        Ok(Self {
            version,
            vocab_tokens,
            tensors,
            data_offset,
            raw,
        })
    }

    pub fn tensor_bytes(&self, name: &str, byte_len: usize) -> Option<&[u8]> {
        let info = self.tensors.get(name)?;
        let start = self.data_offset.checked_add(info.offset as usize)?;
        let end = start.checked_add(byte_len)?;
        self.raw.get(start..end)
    }

    /// Encodes a minimal valid GGUF v3 file with a single F16 tensor + token list.
    pub fn encode_single_f16(name: &str, dims: &[u64], data: &[u16], tokens: &[&str]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes()); // v3
        out.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        out.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
        let write_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        write_str(&mut out, "tokenizer.ggml.tokens");
        out.extend_from_slice(&9u32.to_le_bytes()); // array
        out.extend_from_slice(&8u32.to_le_bytes()); // string
        out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in tokens {
            write_str(&mut out, t);
        }
        write_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&1u32.to_le_bytes()); // GGML_TYPE_F16 = 1
        out.extend_from_slice(&0u64.to_le_bytes()); // offset 0
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for &v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

struct BinCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "GGUF offset overflow".to_string())?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "unexpected EOF in GGUF".to_string())?;
        self.pos = end;
        Ok(slice)
    }
    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_gguf_str(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        let s = std::str::from_utf8(self.read_bytes(len)?).map_err(|e| e.to_string())?;
        Ok(s.to_string())
    }
    fn skip_gguf_value(&mut self, vtype: u32) -> Result<(), String> {
        match vtype {
            0 | 1 | 7 => {
                self.read_bytes(1)?;
            }
            2 | 3 => {
                self.read_bytes(2)?;
            }
            4..=6 => {
                self.read_bytes(4)?;
            }
            8 => {
                let _ = self.read_gguf_str()?;
            }
            9 => {
                let et = self.read_u32()?;
                let len = self.read_u64()? as usize;
                for _ in 0..len {
                    self.skip_gguf_value(et)?;
                }
            }
            10..=12 => {
                self.read_bytes(8)?;
            }
            other => return Err(format!("unknown GGUF value type: {other}")),
        }
        Ok(())
    }
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x03ff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}
