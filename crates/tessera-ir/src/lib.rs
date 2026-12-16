pub mod cost_model;
pub mod fusion;
pub mod layout;
pub mod pass;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    F8E4M3,
    F8E5M2,
    I4,
    I32,
    I64,
    U32,
    U64,
}

impl DType {
    pub const fn size_in_bits(&self) -> usize {
        match self {
            DType::I4 => 4,
            DType::F8E4M3 | DType::F8E5M2 => 8,
            DType::F16 | DType::BF16 => 16,
            DType::F32 | DType::I32 | DType::U32 => 32,
            DType::I64 | DType::U64 => 64,
        }
    }

    /// Bytes per element, rounded up. NOTE: `I4` reports 1 here although packed
    /// storage uses 4 bits per element; use [`DType::storage_bytes`] to size buffers.
    pub const fn size_in_bytes(&self) -> usize {
        match self {
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::F8E4M3 | DType::F8E5M2 | DType::I4 => 1,
            DType::I64 | DType::U64 => 8,
        }
    }

    /// `(exponent bits, mantissa bits, bias)` of the FP8 formats, `None` otherwise.
    pub const fn fp8_layout(&self) -> Option<(u32, u32, i32)> {
        match self {
            DType::F8E4M3 => Some((4, 3, 7)),
            DType::F8E5M2 => Some((5, 2, 15)),
            _ => None,
        }
    }

    /// Exact number of bytes needed to store `num_elements` densely packed elements.
    pub const fn storage_bytes(&self, num_elements: usize) -> usize {
        (num_elements * self.size_in_bits()).div_ceil(8)
    }

    pub const fn ptx_type_str(&self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::F8E4M3 => "e4m3",
            DType::F8E5M2 => "e5m2",
            DType::I4 => "s4",
            DType::I32 => "s32",
            DType::I64 => "s64",
            DType::U32 => "u32",
            DType::U64 => "u64",
        }
    }
}

/// Reference decoder for an FP8 byte (E4M3 or E5M2). The GPU backends decode the
/// same bit layout; this is the host-side ground truth used by tests.
pub fn fp8_to_f32(bits: u8, dtype: DType) -> f32 {
    let (eb, mb, bias) = dtype.fp8_layout().expect("fp8_to_f32 needs an FP8 dtype");
    let sign = (bits >> 7) & 1;
    let e = ((bits >> mb) as u32) & ((1u32 << eb) - 1);
    let m = (bits as u32) & ((1u32 << mb) - 1);
    let v = if dtype == DType::F8E4M3 && e == 15 && m == 7 {
        f32::NAN
    } else if dtype == DType::F8E5M2 && e == 31 {
        if m == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else if e == 0 {
        m as f32 * 2f32.powi(1 - bias - mb as i32)
    } else {
        (1.0 + m as f32 / (1u32 << mb) as f32) * 2f32.powi(e as i32 - bias)
    };
    if sign == 1 {
        -v
    } else {
        v
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

impl TileShape {
    pub const fn new_2d(rows: usize, cols: usize) -> Self {
        Self {
            m: rows,
            n: cols,
            k: 1,
        }
    }

    pub const fn new_gemm(m: usize, n: usize, k: usize) -> Self {
        Self { m, n, k }
    }

    pub const fn num_elements_2d(&self) -> usize {
        self.m * self.n
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Activation {
    None,
    ReLU,
    GELU,
    Sigmoid,
    Swish,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GemmConfig {
    pub block_m: usize,
    pub block_n: usize,
    pub block_k: usize,
    pub warp_m: usize,
    pub warp_n: usize,
    pub num_threads: usize,
    pub a_dtype: DType,
    pub b_dtype: DType,
    pub c_dtype: DType,
    pub acc_dtype: DType,
    pub use_swizzle: bool,
    pub use_tensor_cores: bool,
    pub activation: Activation,
}

impl Default for GemmConfig {
    fn default() -> Self {
        Self {
            block_m: 64,
            block_n: 64,
            block_k: 16,
            warp_m: 32,
            warp_n: 32,
            num_threads: 128,
            a_dtype: DType::F32,
            b_dtype: DType::F32,
            c_dtype: DType::F32,
            acc_dtype: DType::F32,
            use_swizzle: true,
            use_tensor_cores: false,
            activation: Activation::None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RMSNormConfig {
    pub num_rows: usize,
    pub hidden_dim: usize,
    pub eps: f32,
}

impl Default for RMSNormConfig {
    fn default() -> Self {
        Self {
            num_rows: 1,
            hidden_dim: 4096,
            eps: 1e-5,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwiGLUConfig {
    pub num_elements: usize,
}

impl Default for SwiGLUConfig {
    fn default() -> Self {
        Self { num_elements: 4096 }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FlashAttentionConfig {
    pub batch_size: usize,
    pub num_heads: usize,
    pub seq_len: usize,
    pub head_dim: usize,
    pub is_causal: bool,
}

impl Default for FlashAttentionConfig {
    fn default() -> Self {
        Self {
            batch_size: 1,
            num_heads: 32,
            seq_len: 512,
            head_dim: 64,
            is_causal: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TileOp {
    LoadGlobal {
        dst_tile_id: usize,
        src_ptr: String,
        stride: usize,
    },
    StoreGlobal {
        dst_ptr: String,
        src_tile_id: usize,
        stride: usize,
    },
    TileMatMul(GemmConfig),
    Elementwise(Activation),
    FusedHorizontal(Vec<TileOp>),
    RMSNorm(RMSNormConfig),
    SwiGLU(SwiGLUConfig),
    FlashAttention(FlashAttentionConfig),
}

#[derive(Debug, Clone)]
pub struct KernelModule {
    pub name: String,
    pub ops: Vec<TileOp>,
    pub gemm_config: Option<GemmConfig>,
}

impl KernelModule {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ops: Vec::new(),
            gemm_config: None,
        }
    }

    pub fn with_gemm(name: impl Into<String>, config: GemmConfig) -> Self {
        Self {
            name: name.into(),
            ops: vec![TileOp::TileMatMul(config.clone())],
            gemm_config: Some(config),
        }
    }

    pub fn with_flash_attention(name: impl Into<String>, config: FlashAttentionConfig) -> Self {
        Self {
            name: name.into(),
            ops: vec![TileOp::FlashAttention(config)],
            gemm_config: None,
        }
    }
}

#[cfg(test)]
mod dtype_tests {
    use super::*;

    #[test]
    fn fp8_reference_decoder_matches_known_values() {
        assert_eq!(fp8_to_f32(0x38, DType::F8E4M3), 1.0);
        assert_eq!(fp8_to_f32(0x7E, DType::F8E4M3), 448.0);
        assert_eq!(fp8_to_f32(0xB8, DType::F8E4M3), -1.0);
        assert!(fp8_to_f32(0x7F, DType::F8E4M3).is_nan());
        assert_eq!(fp8_to_f32(0x3C, DType::F8E5M2), 1.0);
        assert_eq!(fp8_to_f32(0x7B, DType::F8E5M2), 57344.0);
        assert_eq!(fp8_to_f32(0x7C, DType::F8E5M2), f32::INFINITY);
        assert_eq!(fp8_to_f32(0x01, DType::F8E4M3), 2f32.powi(-9));
    }

    #[test]
    fn int4_storage_is_packed() {
        assert_eq!(DType::I4.storage_bytes(32), 16);
        assert_eq!(DType::I4.storage_bytes(3), 2);
        assert_eq!(DType::F16.storage_bytes(10), 20);
    }
}
