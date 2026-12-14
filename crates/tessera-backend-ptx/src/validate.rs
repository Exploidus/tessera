//! Config validation and launch-geometry planning for the PTX backend.
//!
//! The emitters in this crate are string generators; historically they either
//! panicked (`assert!`) on unsupported targets or *silently ignored* config
//! fields (e.g. `block_m`/`block_n`/`block_k` never influenced the CUDA-core
//! kernel, a `64x128` tensor-core request quietly became `64x64`). A caller
//! that sizes its grid from the requested tile then launches the wrong number
//! of blocks and gets partially-written output with no error.
//!
//! This module makes the contract explicit and checkable:
//!
//! * [`CompileError`] - typed, non-panicking failures.
//! * [`GemmPlan`] - what kernel a [`GemmConfig`] really lowers to: effective
//!   tile, thread count, shared memory, and a [`GemmPlan::grid`] helper so
//!   launch geometry comes from one place.
//! * [`GemmPlan::check_problem`] - the alignment/divisibility preconditions
//!   of the emitted kernel for a concrete `(m, n, k)`, reported as an error
//!   instead of `CUDA_ERROR_MISALIGNED_ADDRESS` or silent out-of-bounds writes.

use std::fmt;
use tessera_ir::{DType, FlashAttentionConfig, GemmConfig, RMSNormConfig, SwiGLUConfig};

/// Lowest / highest `sm_XX` the generator accepts. The emitters write a fixed
/// PTX ISA version (8.0 / 8.4), which covers sm_50..=sm_90a; newer
/// architectures (Blackwell, sm_100+) need a newer `.version` and are rejected
/// rather than emitting PTX that `ptxas` refuses.
pub const MIN_SM: u32 = 50;
pub const MAX_SM: u32 = 90;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompileError {
    /// `target_sm` outside the range the generator knows how to name.
    InvalidTarget { sm: u32 },
    /// The requested feature needs a newer GPU than `sm`.
    UnsupportedOnTarget {
        feature: String,
        sm: u32,
        min_sm: u32,
    },
    /// Kernel name is not a valid PTX identifier (would produce broken PTX).
    InvalidKernelName(String),
    /// The configuration is internally inconsistent or out of range.
    InvalidConfig(String),
    /// Well-formed request that no emitter implements yet.
    Unsupported(String),
    /// A concrete problem size violates the emitted kernel's preconditions.
    ProblemShape(String),
    /// The emitted PTX failed static verification (an emitter bug).
    Verification(Vec<String>),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompileError::InvalidTarget { sm } => write!(
                f,
                "invalid target sm_{sm}: supported range is sm_{MIN_SM}..=sm_{MAX_SM}"
            ),
            CompileError::UnsupportedOnTarget {
                feature,
                sm,
                min_sm,
            } => write!(f, "{feature} needs sm_{min_sm}+, but target is sm_{sm}"),
            CompileError::InvalidKernelName(n) => write!(
                f,
                "invalid kernel name {n:?}: must match [A-Za-z_$][A-Za-z0-9_$]* and be <= 255 chars"
            ),
            CompileError::InvalidConfig(m) => write!(f, "invalid config: {m}"),
            CompileError::Unsupported(m) => write!(f, "unsupported: {m}"),
            CompileError::ProblemShape(m) => write!(f, "problem shape: {m}"),
            CompileError::Verification(v) => write!(
                f,
                "generated PTX failed verification ({} issue(s)): {}",
                v.len(),
                v.join("; ")
            ),
        }
    }
}

impl std::error::Error for CompileError {}

impl From<CompileError> for String {
    fn from(e: CompileError) -> String {
        e.to_string()
    }
}

pub fn validate_target(sm: u32) -> Result<(), CompileError> {
    if (MIN_SM..=MAX_SM).contains(&sm) {
        Ok(())
    } else {
        Err(CompileError::InvalidTarget { sm })
    }
}

pub fn require_sm(sm: u32, min_sm: u32, feature: &str) -> Result<(), CompileError> {
    if sm >= min_sm {
        Ok(())
    } else {
        Err(CompileError::UnsupportedOnTarget {
            feature: feature.to_string(),
            sm,
            min_sm,
        })
    }
}

/// PTX identifier rules (`[A-Za-z_$][A-Za-z0-9_$]*`), length-capped.
pub fn validate_kernel_name(name: &str) -> Result<(), CompileError> {
    let mut chars = name.chars();
    let ok_first =
        matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_' || c == '$');
    let ok_rest = chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$');
    if ok_first && ok_rest && name.len() <= 255 {
        Ok(())
    } else {
        Err(CompileError::InvalidKernelName(name.to_string()))
    }
}

/// Which emitter a [`GemmConfig`] lowers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmKernelKind {
    /// FP32/FP16-input CUDA-core kernel, fixed 16x16 tile (`emit_tiled_gemm`).
    CudaCoreTiled,
    /// Pre-Ampere single-warp WMMA 16x16 (no `cp.async`).
    WmmaSync,
    /// Ampere+ single-warp WMMA 16x16 with `cp.async` double buffering.
    WmmaAsync,
    /// 4-warp 64x64 `cp.async` + `ldmatrix` + `mma.m16n8k16`.
    MultiWarp64,
    /// 8-warp 128x128 variant of the above.
    MultiWarp128,
    /// FP8 `mma.m16n8k32` (sm_89+).
    Fp8Mma,
    /// INT4 `mma.m16n8k32`.
    Int4Mma,
}

/// What a [`GemmConfig`] really compiles to, and how to launch it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GemmPlan {
    pub kind: GemmKernelKind,
    /// Output tile computed by one CTA. `grid.y = ceil(m / tile_m)`,
    /// `grid.x = ceil(n / tile_n)`.
    pub tile_m: u32,
    pub tile_n: u32,
    pub block_dim: (u32, u32, u32),
    pub smem_bytes: u32,
    /// `true` when the requested `block_m x block_n` differs from the tile the
    /// kernel actually computes. The kernel is still correct if launched with
    /// [`GemmPlan::grid`]; it is wrong if the grid is derived from the request.
    pub coerced: bool,
    /// Whether the kernel predicates M/N edges itself (otherwise dimensions
    /// must be multiples of the tile; see [`GemmPlan::check_problem`]).
    pub ragged_mn: bool,
}

impl GemmPlan {
    /// Launch grid `(x, y, 1)` for an `m x n` output.
    pub fn grid(&self, m: usize, n: usize) -> Result<(u32, u32, u32), CompileError> {
        if m == 0 || n == 0 {
            return Err(CompileError::ProblemShape(format!(
                "m and n must be non-zero (got m={m}, n={n})"
            )));
        }
        let gx = n.div_ceil(self.tile_n as usize);
        let gy = m.div_ceil(self.tile_m as usize);
        if gx > u32::MAX as usize || gy > 65_535 {
            return Err(CompileError::ProblemShape(format!(
                "grid {gx}x{gy} exceeds CUDA limits (y <= 65535); tile the launch"
            )));
        }
        Ok((gx as u32, gy as u32, 1))
    }

    /// Preconditions of the emitted kernel for a concrete problem size.
    ///
    /// These are the real hardware constraints (16-byte `cp.async`, 8-byte
    /// vector stores, un-predicated WMMA tiles), enforced here so violating
    /// them is a clear error rather than a misaligned-address fault or an
    /// out-of-bounds write.
    pub fn check_problem(&self, m: usize, n: usize, k: usize) -> Result<(), CompileError> {
        if m == 0 || n == 0 || k == 0 {
            return Err(CompileError::ProblemShape(format!(
                "m, n, k must be non-zero (got {m}, {n}, {k})"
            )));
        }
        let need = |dim: &str, v: usize, mult: usize, why: &str| {
            if v.is_multiple_of(mult) {
                Ok(())
            } else {
                Err(CompileError::ProblemShape(format!(
                    "{dim}={v} must be a multiple of {mult} for {:?} ({why}); pad the operand",
                    self.kind
                )))
            }
        };
        match self.kind {
            GemmKernelKind::CudaCoreTiled => Ok(()),
            GemmKernelKind::WmmaSync | GemmKernelKind::WmmaAsync => {
                need("m", m, 16, "un-predicated 16x16 WMMA tiles")?;
                need("n", n, 16, "un-predicated 16x16 WMMA tiles")?;
                need("k", k, 16, "un-predicated 16x16 WMMA tiles")
            }
            GemmKernelKind::MultiWarp64 | GemmKernelKind::MultiWarp128 => {
                need("k", k, 8, "16-byte cp.async rows of 16-bit elements")?;
                need(
                    "n",
                    n,
                    8,
                    "16-byte cp.async rows and v2.f32 epilogue stores",
                )
            }
            GemmKernelKind::Fp8Mma | GemmKernelKind::Int4Mma => Ok(()),
        }
    }
}

fn is_16bit_float(d: DType) -> bool {
    matches!(d, DType::F16 | DType::BF16)
}

/// Resolve a [`GemmConfig`] for `target_sm` into the kernel it lowers to.
/// Never panics; every unsupported combination is a [`CompileError`].
pub fn plan_gemm(target_sm: u32, cfg: &GemmConfig) -> Result<GemmPlan, CompileError> {
    validate_target(target_sm)?;

    for (name, v) in [
        ("block_m", cfg.block_m),
        ("block_n", cfg.block_n),
        ("block_k", cfg.block_k),
    ] {
        if v == 0 {
            return Err(CompileError::InvalidConfig(format!("{name} must be > 0")));
        }
    }

    let coerced_vs = |tm: u32, tn: u32| cfg.block_m != tm as usize || cfg.block_n != tn as usize;

    if !cfg.use_tensor_cores {
        let ok_in = |d: DType| matches!(d, DType::F32 | DType::F16);
        if !ok_in(cfg.a_dtype) || !ok_in(cfg.b_dtype) {
            return Err(CompileError::Unsupported(format!(
                "CUDA-core GEMM supports F32/F16 inputs, got a={:?} b={:?}",
                cfg.a_dtype, cfg.b_dtype
            )));
        }
        if cfg.c_dtype != DType::F32 {
            return Err(CompileError::Unsupported(format!(
                "CUDA-core GEMM writes F32 output, got c={:?}",
                cfg.c_dtype
            )));
        }
        // The kernel is a fixed 16x16 tile; block_m/n/k are advisory.
        return Ok(GemmPlan {
            kind: GemmKernelKind::CudaCoreTiled,
            tile_m: 16,
            tile_n: 16,
            block_dim: (16, 16, 1),
            smem_bytes: 16 * 16 * 4 * 2,
            coerced: coerced_vs(16, 16),
            ragged_mn: true,
        });
    }

    // Historical behaviour: a tensor-core config left at the default F32 dtype
    // lowers to the FP16 kernel (inputs are FP16 in memory). Keep accepting it.
    let legacy = |d: DType| if d == DType::F32 { DType::F16 } else { d };
    let (a_dtype, b_dtype) = (legacy(cfg.a_dtype), legacy(cfg.b_dtype));

    match a_dtype {
        DType::F8E4M3 | DType::F8E5M2 => {
            require_sm(target_sm, 89, "FP8 tensor-core GEMM")?;
            Ok(GemmPlan {
                kind: GemmKernelKind::Fp8Mma,
                tile_m: 16,
                tile_n: 8,
                block_dim: (32, 1, 1),
                smem_bytes: 0,
                coerced: coerced_vs(16, 8),
                ragged_mn: false,
            })
        }
        DType::I4 => {
            require_sm(target_sm, 80, "INT4 tensor-core GEMM")?;
            if cfg.activation != tessera_ir::Activation::None {
                return Err(CompileError::InvalidConfig(
                    "INT4 GEMM produces raw s32 accumulators; fused activation is not supported"
                        .into(),
                ));
            }
            Ok(GemmPlan {
                kind: GemmKernelKind::Int4Mma,
                tile_m: 16,
                tile_n: 8,
                block_dim: (32, 1, 1),
                smem_bytes: 0,
                coerced: coerced_vs(16, 8),
                ragged_mn: false,
            })
        }
        a if is_16bit_float(a) => {
            if a != b_dtype {
                return Err(CompileError::Unsupported(format!(
                    "mixed tensor-core inputs a={:?} b={:?} are not implemented",
                    cfg.a_dtype, cfg.b_dtype
                )));
            }
            let bf16 = a == DType::BF16;
            if bf16 {
                require_sm(target_sm, 80, "BF16 tensor-core GEMM")?;
            }
            if target_sm < 80 {
                return Ok(GemmPlan {
                    kind: GemmKernelKind::WmmaSync,
                    tile_m: 16,
                    tile_n: 16,
                    block_dim: (32, 1, 1),
                    smem_bytes: 0,
                    coerced: coerced_vs(16, 16),
                    ragged_mn: false,
                });
            }
            // BF16 has no WMMA path: it always lowers to the multi-warp kernel,
            // so a small block request is re-tiled to 64x64 (reported via `coerced`).
            let both_64 = cfg.block_m >= 64 && cfg.block_n >= 64;
            if both_64 || bf16 {
                let (tm, tn, threads, kind) = if both_64 {
                    match (cfg.block_m, cfg.block_n) {
                        (64, 64) => (64u32, 64u32, 128u32, GemmKernelKind::MultiWarp64),
                        (128, 128) => (128u32, 128u32, 256u32, GemmKernelKind::MultiWarp128),
                        (128, 64) => (128u32, 64u32, 128u32, GemmKernelKind::MultiWarp128),
                        (64, 128) => (64u32, 128u32, 128u32, GemmKernelKind::MultiWarp128),
                        _ => {
                            return Err(CompileError::InvalidConfig(format!(
                                "tensor-core tile {}x{} is not implemented; use 64x64, 128x64, 64x128, 128x128 or 16x16",
                                cfg.block_m, cfg.block_n
                            )));
                        }
                    }
                } else {
                    (64, 64, 128, GemmKernelKind::MultiWarp64)
                };
                let stage = (tm + tn) * 32; // A (tm*16*2) + B (16*tn*2) bytes per stage
                Ok(GemmPlan {
                    kind,
                    tile_m: tm,
                    tile_n: tn,
                    block_dim: (threads, 1, 1),
                    smem_bytes: stage * 3,
                    coerced: coerced_vs(tm, tn),
                    ragged_mn: true,
                })
            } else {
                Ok(GemmPlan {
                    kind: GemmKernelKind::WmmaAsync,
                    tile_m: 16,
                    tile_n: 16,
                    block_dim: (32, 1, 1),
                    smem_bytes: 2048,
                    coerced: coerced_vs(16, 16),
                    ragged_mn: false,
                })
            }
        }
        other => Err(CompileError::Unsupported(format!(
            "tensor-core GEMM does not support a_dtype {other:?}"
        ))),
    }
}

pub fn validate_flash_attention(
    target_sm: u32,
    cfg: &FlashAttentionConfig,
    num_kv_heads: Option<usize>,
    tensor_core: bool,
) -> Result<(), CompileError> {
    validate_target(target_sm)?;
    if cfg.batch_size == 0 || cfg.num_heads == 0 || cfg.seq_len == 0 || cfg.head_dim == 0 {
        return Err(CompileError::InvalidConfig(
            "FlashAttention batch_size, num_heads, seq_len and head_dim must be > 0".into(),
        ));
    }
    if let Some(kv) = num_kv_heads {
        if kv == 0 || !cfg.num_heads.is_multiple_of(kv) {
            return Err(CompileError::InvalidConfig(format!(
                "num_heads ({}) must be a positive multiple of num_kv_heads ({kv}) for GQA",
                cfg.num_heads
            )));
        }
    }
    if tensor_core {
        require_sm(target_sm, 80, "Tensor-Core FlashAttention-2")?;
        if cfg.head_dim > 64 || !cfg.head_dim.is_multiple_of(16) {
            return Err(CompileError::InvalidConfig(format!(
                "Tensor-Core FlashAttention-2 supports head_dim in {{16,32,48,64}}, got {}",
                cfg.head_dim
            )));
        }
    } else if cfg.head_dim > 256 {
        return Err(CompileError::InvalidConfig(format!(
            "FlashAttention head_dim {} exceeds 256",
            cfg.head_dim
        )));
    }
    Ok(())
}

pub fn validate_rmsnorm(cfg: &RMSNormConfig) -> Result<(), CompileError> {
    if cfg.num_rows == 0 || cfg.hidden_dim == 0 {
        return Err(CompileError::InvalidConfig(
            "RMSNorm num_rows and hidden_dim must be > 0".into(),
        ));
    }
    if !cfg.eps.is_finite() || cfg.eps < 0.0 {
        return Err(CompileError::InvalidConfig(format!(
            "RMSNorm eps must be finite and >= 0, got {}",
            cfg.eps
        )));
    }
    Ok(())
}

pub fn validate_swiglu(cfg: &SwiGLUConfig) -> Result<(), CompileError> {
    if cfg.num_elements == 0 {
        return Err(CompileError::InvalidConfig(
            "SwiGLU num_elements must be > 0".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tc(bm: usize, bn: usize) -> GemmConfig {
        GemmConfig {
            use_tensor_cores: true,
            block_m: bm,
            block_n: bn,
            ..GemmConfig::default()
        }
    }

    #[test]
    fn kernel_names_are_validated() {
        assert!(validate_kernel_name("gemm_64x64").is_ok());
        for bad in ["", "1gemm", "a b", "a;b", "a\n.entry x", "a-b", "é"] {
            assert!(validate_kernel_name(bad).is_err(), "{bad:?}");
        }
        assert!(validate_kernel_name(&"a".repeat(256)).is_err());
    }

    #[test]
    fn target_range_is_checked() {
        assert!(validate_target(86).is_ok());
        assert_eq!(
            validate_target(0),
            Err(CompileError::InvalidTarget { sm: 0 })
        );
        assert!(validate_target(9999).is_err());
        assert!(validate_target(120).is_err()); // needs PTX ISA 8.6
    }

    #[test]
    fn tensor_core_rectangular_tiles_are_rejected_not_silently_retiled() {
        assert!(plan_gemm(86, &tc(64, 96)).is_err());
        assert!(plan_gemm(86, &tc(96, 64)).is_err());
        assert!(plan_gemm(86, &tc(256, 256)).is_err());
        let p64_128 = plan_gemm(86, &tc(64, 128)).unwrap();
        assert_eq!(
            (p64_128.tile_m, p64_128.tile_n, p64_128.block_dim.0),
            (64, 128, 128)
        );
        let p128_64 = plan_gemm(86, &tc(128, 64)).unwrap();
        assert_eq!(
            (p128_64.tile_m, p128_64.tile_n, p128_64.block_dim.0),
            (128, 64, 128)
        );
        let p = plan_gemm(86, &tc(64, 64)).unwrap();
        assert_eq!(
            (p.kind, p.tile_m, p.tile_n),
            (GemmKernelKind::MultiWarp64, 64, 64)
        );
        let p = plan_gemm(86, &tc(128, 128)).unwrap();
        assert_eq!(
            (p.kind, p.block_dim.0, p.smem_bytes),
            (GemmKernelKind::MultiWarp128, 256, 24576)
        );
    }

    #[test]
    fn cuda_core_tile_is_fixed_16x16_and_reported_as_coerced() {
        let cfg = GemmConfig::default(); // 64x64 request
        let p = plan_gemm(86, &cfg).unwrap();
        assert_eq!((p.tile_m, p.tile_n, p.coerced), (16, 16, true));
        // 1000x1000 / 16 -> 63 blocks, not 16: the grid must come from the plan.
        assert_eq!(p.grid(1000, 1000).unwrap(), (63, 63, 1));
    }

    #[test]
    fn unsupported_targets_return_errors_instead_of_panicking() {
        let bf16 = GemmConfig {
            a_dtype: DType::BF16,
            b_dtype: DType::BF16,
            ..tc(64, 64)
        };
        assert!(matches!(
            plan_gemm(75, &bf16),
            Err(CompileError::UnsupportedOnTarget { min_sm: 80, .. })
        ));
        let fp8 = GemmConfig {
            a_dtype: DType::F8E4M3,
            b_dtype: DType::F8E4M3,
            ..tc(64, 64)
        };
        assert!(matches!(
            plan_gemm(86, &fp8),
            Err(CompileError::UnsupportedOnTarget { min_sm: 89, .. })
        ));
        assert!(plan_gemm(89, &fp8).is_ok());
        assert!(plan_gemm(
            86,
            &GemmConfig {
                block_k: 0,
                ..GemmConfig::default()
            }
        )
        .is_err());
    }

    #[test]
    fn problem_shape_contracts_match_hardware_constraints() {
        let mw = plan_gemm(86, &tc(64, 64)).unwrap();
        assert!(mw.check_problem(17, 96, 64).is_ok()); // ragged M is fine
        assert!(mw.check_problem(64, 35, 64).is_err()); // odd N: misaligned cp.async / v2 store
        assert!(mw.check_problem(64, 64, 20).is_err()); // K not a multiple of 8
        let w = plan_gemm(86, &tc(16, 16)).unwrap();
        assert!(w.check_problem(17, 32, 32).is_err());
        assert!(w.check_problem(32, 32, 32).is_ok());
        assert!(mw.grid(0, 8).is_err());
        assert!(mw.grid(64 * 70_000, 64).is_err()); // grid.y > 65535
    }

    #[test]
    fn flash_attention_contracts() {
        let cfg = FlashAttentionConfig {
            num_heads: 32,
            head_dim: 128,
            ..FlashAttentionConfig::default()
        };
        assert!(validate_flash_attention(86, &cfg, Some(8), false).is_ok());
        assert!(validate_flash_attention(86, &cfg, Some(5), false).is_err()); // 32 % 5 != 0
        assert!(validate_flash_attention(86, &cfg, Some(0), false).is_err());
        assert!(validate_flash_attention(86, &cfg, None, true).is_err()); // hd 128 > 64
        assert!(
            validate_flash_attention(75, &FlashAttentionConfig::default(), None, true).is_err()
        );
    }

    #[test]
    fn rmsnorm_and_swiglu_validation() {
        assert!(validate_rmsnorm(&RMSNormConfig::default()).is_ok());
        assert!(validate_rmsnorm(&RMSNormConfig {
            eps: f32::NAN,
            ..RMSNormConfig::default()
        })
        .is_err());
        assert!(validate_rmsnorm(&RMSNormConfig {
            hidden_dim: 0,
            ..RMSNormConfig::default()
        })
        .is_err());
        assert!(validate_swiglu(&SwiGLUConfig { num_elements: 0 }).is_err());
    }
}
