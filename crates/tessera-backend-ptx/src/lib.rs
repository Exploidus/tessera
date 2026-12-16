pub mod analyze;
pub mod lint;
pub mod validate;

pub use validate::{CompileError, GemmKernelKind, GemmPlan};

use tessera_ir::{
    fusion::FusionEngine, Activation, DType, FlashAttentionConfig, GemmConfig, KernelModule,
    RMSNormConfig, SwiGLUConfig, TileOp,
};

pub struct PtxGenerator {
    target_sm: u32,
}

impl PtxGenerator {
    pub fn new(target_sm: u32) -> Self {
        Self { target_sm }
    }

    pub fn target_sm(&self) -> u32 {
        self.target_sm
    }

    /// Runs static register-pressure, SM occupancy, and bank-conflict analysis on emitted PTX.
    pub fn analyze(&self, ptx: &str) -> analyze::PtxAnalysis {
        analyze::analyze_ptx(ptx, self.target_sm)
    }

    /// Lowers a module to PTX. Panics with a descriptive message if the module
    /// cannot be lowered; use [`PtxGenerator::try_compile`] to get a `Result`.
    pub fn compile(&self, module: &KernelModule) -> String {
        match self.try_compile(module) {
            Ok(ptx) => ptx,
            Err(e) => panic!("tessera PTX compile failed: {e}"),
        }
    }

    /// Lowers a module to PTX. Never panics: invalid targets, kernel names,
    /// configs and unsupported dtype/SM combinations are returned as errors,
    /// and the emitted PTX is statically verified before it is handed back.
    pub fn try_compile(&self, module: &KernelModule) -> Result<String, String> {
        self.try_compile_typed(module).map_err(|e| e.to_string())
    }

    /// Like [`try_compile`](Self::try_compile) with a typed error.
    pub fn try_compile_typed(&self, module: &KernelModule) -> Result<String, CompileError> {
        self.try_compile_with_plan(module).map(|(ptx, _)| ptx)
    }

    /// Lowers a module and also returns the [`GemmPlan`] when the module is a
    /// GEMM, so the caller launches with the geometry the kernel really has.
    pub fn try_compile_with_plan(
        &self,
        module: &KernelModule,
    ) -> Result<(String, Option<GemmPlan>), CompileError> {
        validate::validate_target(self.target_sm)?;
        validate::validate_kernel_name(&module.name)?;
        let (ptx, plan) = self.lower_module(module)?;
        Self::verify(&ptx)?;
        Ok((ptx, plan))
    }

    /// Static verification of emitted PTX (see [`lint`]); an error here is an
    /// emitter bug and is surfaced at compile time rather than at driver JIT.
    fn verify(ptx: &str) -> Result<(), CompileError> {
        let errs = lint::errors(ptx);
        if errs.is_empty() {
            Ok(())
        } else {
            Err(CompileError::Verification(
                errs.iter().map(|e| e.to_string()).collect(),
            ))
        }
    }

    fn lower_module(
        &self,
        module: &KernelModule,
    ) -> Result<(String, Option<GemmPlan>), CompileError> {
        let (optimized, _) = FusionEngine::optimize(module);
        if let Some(fa_cfg) = optimized.ops.iter().find_map(|op| match op {
            TileOp::FlashAttention(cfg) => Some(cfg),
            _ => None,
        }) {
            validate::validate_flash_attention(self.target_sm, fa_cfg, None, false)?;
            return Ok((self.emit_flash_attention(&optimized.name, fa_cfg), None));
        }
        if let Some(cfg) = optimized.ops.iter().find_map(|op| match op {
            TileOp::RMSNorm(cfg) => Some(cfg),
            _ => None,
        }) {
            validate::validate_rmsnorm(cfg)?;
            return Ok((self.emit_rmsnorm(&optimized.name, cfg), None));
        }
        if let Some(cfg) = optimized.ops.iter().find_map(|op| match op {
            TileOp::SwiGLU(cfg) => Some(cfg),
            _ => None,
        }) {
            validate::validate_swiglu(cfg)?;
            return Ok((self.emit_swiglu(&optimized.name, cfg), None));
        }
        for op in &optimized.ops {
            if let TileOp::FusedHorizontal(group) = op {
                if let Some(TileOp::TileMatMul(cfg)) = group.first() {
                    let all_f32 = cfg.a_dtype == DType::F32
                        && cfg.b_dtype == DType::F32
                        && cfg.c_dtype == DType::F32;
                    if cfg.use_tensor_cores || !all_f32 {
                        return Err(CompileError::Unsupported(
                            "horizontally fused GEMM groups are only implemented for FP32 \
                             CUDA-core GEMM; disable horizontal fusion for tensor-core or \
                             mixed-precision configs"
                                .into(),
                        ));
                    }
                    let plan = validate::plan_gemm(self.target_sm, cfg)?;
                    return Ok((
                        self.emit_batched_tiled_gemm(&optimized.name, cfg),
                        Some(plan),
                    ));
                }
            }
        }
        let config = optimized.gemm_config.clone().ok_or_else(|| {
            CompileError::Unsupported(format!(
                "module '{}' contains no lowerable op (GEMM, RMSNorm, SwiGLU or FlashAttention)",
                optimized.name
            ))
        })?;
        let plan = validate::plan_gemm(self.target_sm, &config)?;
        let ptx = if config.use_tensor_cores {
            self.emit_tensor_core_gemm(&optimized.name, &config)
        } else {
            self.emit_tiled_gemm(&optimized.name, &config)
        };
        Ok((ptx, Some(plan)))
    }

    /// Resolves the kernel (tile, threads, smem, launch grid helper) that
    /// `config` lowers to on this target. Never panics.
    pub fn plan_gemm(&self, config: &GemmConfig) -> Result<GemmPlan, CompileError> {
        validate::plan_gemm(self.target_sm, config)
    }

    /// Checked version of [`emit_tensor_core_gemm`](Self::emit_tensor_core_gemm):
    /// returns an error instead of panicking on unsupported dtype/SM pairs and
    /// instead of silently re-tiling unsupported block shapes.
    pub fn try_emit_tensor_core_gemm(
        &self,
        kernel_name: &str,
        config: &GemmConfig,
    ) -> Result<(String, GemmPlan), CompileError> {
        validate::validate_kernel_name(kernel_name)?;
        if !config.use_tensor_cores {
            return Err(CompileError::InvalidConfig(
                "use_tensor_cores is false; call try_emit_tiled_gemm".into(),
            ));
        }
        let plan = validate::plan_gemm(self.target_sm, config)?;
        let ptx = self.emit_tensor_core_gemm(kernel_name, config);
        Self::verify(&ptx)?;
        Ok((ptx, plan))
    }

    /// Checked version of [`emit_tiled_gemm`](Self::emit_tiled_gemm).
    pub fn try_emit_tiled_gemm(
        &self,
        kernel_name: &str,
        config: &GemmConfig,
    ) -> Result<(String, GemmPlan), CompileError> {
        validate::validate_kernel_name(kernel_name)?;
        let plan = validate::plan_gemm(
            self.target_sm,
            &GemmConfig {
                use_tensor_cores: false,
                ..config.clone()
            },
        )?;
        let ptx = self.emit_tiled_gemm(kernel_name, config);
        Self::verify(&ptx)?;
        Ok((ptx, plan))
    }

    /// Plans a BK=32 / split-K multi-warp kernel. These emitters only implement
    /// square 64x64 and 128x128 tiles; `plan_gemm` also accepts 128x64 / 64x128
    /// (implemented by the BK=16 emitter), and launching those through a
    /// BK=32 kernel would silently compute a 64-wide tile and leave rows or
    /// columns of the output unwritten.
    fn plan_bk32_multiwarp(
        &self,
        kernel_name: &str,
        config: &GemmConfig,
        what: &str,
    ) -> Result<GemmPlan, CompileError> {
        validate::validate_kernel_name(kernel_name)?;
        if !config.use_tensor_cores {
            return Err(CompileError::InvalidConfig(format!(
                "{what} is a tensor-core kernel; use_tensor_cores is false"
            )));
        }
        let plan = validate::plan_gemm(self.target_sm, config)?;
        if !matches!(
            plan.kind,
            GemmKernelKind::MultiWarp64 | GemmKernelKind::MultiWarp128
        ) {
            return Err(CompileError::Unsupported(format!(
                "{what} needs the multi-warp tensor-core path (sm_80+, F16/BF16), got {:?}",
                plan.kind
            )));
        }
        if plan.tile_m != plan.tile_n {
            return Err(CompileError::InvalidConfig(format!(
                "{what} implements 64x64 and 128x128 tiles only; {}x{} would be silently \
                 re-tiled and leave part of the output unwritten",
                plan.tile_m, plan.tile_n
            )));
        }
        Ok(plan)
    }

    /// Checked version of
    /// [`emit_multiwarp_async_gemm_bk32`](Self::emit_multiwarp_async_gemm_bk32).
    pub fn try_emit_multiwarp_gemm_bk32(
        &self,
        kernel_name: &str,
        config: &GemmConfig,
    ) -> Result<(String, GemmPlan), CompileError> {
        let plan = self.plan_bk32_multiwarp(kernel_name, config, "BK=32 GEMM")?;
        let ptx = self.emit_multiwarp_async_gemm_bk32(kernel_name, config);
        Self::verify(&ptx)?;
        Ok((ptx, plan))
    }

    /// Checked version of
    /// [`emit_splitk_multiwarp_gemm`](Self::emit_splitk_multiwarp_gemm). Launch
    /// with `grid = (plan.grid(m, n).x, .y, split_k)` and a zero-initialised
    /// FP32 output (the kernel accumulates with `red.global.add.f32`).
    /// `split_k == 0` is an error instead of being silently treated as 1.
    pub fn try_emit_splitk_multiwarp_gemm(
        &self,
        kernel_name: &str,
        config: &GemmConfig,
        split_k: u32,
    ) -> Result<(String, GemmPlan), CompileError> {
        if split_k == 0 || split_k > 65_535 {
            return Err(CompileError::InvalidConfig(format!(
                "split_k must be in 1..=65535 (grid.z), got {split_k}"
            )));
        }
        let plan = self.plan_bk32_multiwarp(kernel_name, config, "split-K GEMM")?;
        let ptx = self.emit_splitk_multiwarp_gemm(kernel_name, config, split_k);
        Self::verify(&ptx)?;
        Ok((ptx, plan))
    }

    /// Checked Tensor-Core FlashAttention-2 (`head_dim <= 64`, `sm_80+`, GQA
    /// group size must divide `num_heads`).
    pub fn try_emit_flash_attention_tc(
        &self,
        kernel_name: &str,
        config: &FlashAttentionConfig,
        num_kv_heads: usize,
    ) -> Result<String, CompileError> {
        validate::validate_kernel_name(kernel_name)?;
        validate::validate_flash_attention(self.target_sm, config, Some(num_kv_heads), true)?;
        let ptx = self.emit_flash_attention_tc(kernel_name, config, num_kv_heads);
        Self::verify(&ptx)?;
        Ok(ptx)
    }

    /// Fused epilogue activation applied in-register to every accumulator in `regs`.
    /// `tmp` must be a declared `.f32` scratch register. GELU uses the usual
    /// `x * sigmoid(1.702 * x)` approximation (same as the Vulkan / Metal backends).
    /// NOTE: `ex2.approx` is base-2, so the exponent is pre-multiplied by log2(e).
    fn emit_activation(ptx: &mut String, regs: &[String], tmp: &str, act: Activation) {
        for r in regs {
            match act {
                Activation::None => {}
                Activation::ReLU => {
                    ptx.push_str(&format!("    max.f32 {r}, {r}, 0f00000000;\n"));
                }
                Activation::GELU => {
                    // tmp = 1 / (1 + 2^(-1.702 * log2(e) * x)); r *= tmp
                    ptx.push_str(&format!("    mul.f32 {tmp}, {r}, 0fC01D265F;\n"));
                    Self::emit_sigmoid_tail(ptx, tmp);
                    ptx.push_str(&format!("    mul.f32 {r}, {r}, {tmp};\n"));
                }
                Activation::Sigmoid => {
                    ptx.push_str(&format!("    mul.f32 {tmp}, {r}, 0fBFB8AA3B;\n"));
                    Self::emit_sigmoid_tail(ptx, tmp);
                    ptx.push_str(&format!("    mov.f32 {r}, {tmp};\n"));
                }
                Activation::Swish => {
                    ptx.push_str(&format!("    mul.f32 {tmp}, {r}, 0fBFB8AA3B;\n"));
                    Self::emit_sigmoid_tail(ptx, tmp);
                    ptx.push_str(&format!("    mul.f32 {r}, {r}, {tmp};\n"));
                }
            }
        }
    }

    fn emit_sigmoid_tail(ptx: &mut String, tmp: &str) {
        ptx.push_str(&format!("    ex2.approx.f32 {tmp}, {tmp};\n"));
        ptx.push_str(&format!("    add.f32 {tmp}, {tmp}, 0f3F800000;\n"));
        ptx.push_str(&format!("    rcp.approx.f32 {tmp}, {tmp};\n"));
    }

    pub fn emit_tensor_core_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        match config.a_dtype {
            DType::F8E4M3 | DType::F8E5M2 => self.emit_fp8_tensor_core_gemm(kernel_name, config),
            DType::I4 => self.emit_int4_tensor_core_gemm(kernel_name, config),
            DType::BF16 => {
                assert!(
                    self.target_sm >= 80,
                    "BF16 tensor-core GEMM needs sm_80+ (Ampere+), got sm_{}",
                    self.target_sm
                );
                self.emit_multiwarp_async_gemm(kernel_name, config)
            }
            _ => {
                if config.b_dtype == DType::BF16 {
                    assert!(
                        self.target_sm >= 80,
                        "BF16 tensor-core GEMM needs sm_80+ (Ampere+), got sm_{}",
                        self.target_sm
                    );
                    return self.emit_multiwarp_async_gemm(kernel_name, config);
                }
                if self.target_sm >= 80 {
                    return self.emit_async_tensor_core_gemm(kernel_name, config);
                }
                self.emit_sync_tensor_core_gemm(kernel_name, config)
            }
        }
    }

    pub fn emit_fp8_tensor_core_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        assert!(
            self.target_sm >= 89,
            "FP8 tensor-core GEMM needs sm_89+ (Ada/Hopper), got sm_{}",
            self.target_sm
        );
        let a_ty = config.a_dtype.ptx_type_str();
        let b_ty = if matches!(config.b_dtype, DType::F8E4M3 | DType::F8E5M2) {
            config.b_dtype.ptx_type_str()
        } else {
            a_ty
        };

        let mut ptx = String::with_capacity(4096);
        ptx.push_str(".version 8.4\n"); // e4m3/e5m2 mma.sync needs PTX ISA 8.4
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_a,\n");
        ptx.push_str("    .param .u64 param_b,\n");
        ptx.push_str("    .param .u64 param_c,\n");
        ptx.push_str("    .param .u32 param_m,\n");
        ptx.push_str("    .param .u32 param_n,\n");
        ptx.push_str("    .param .u32 param_k\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 32, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .reg .b32 %a<4>;\n");
        ptx.push_str("    .reg .b32 %b<2>;\n");
        ptx.push_str("    .reg .f32 %c<4>;\n");
        ptx.push_str("    .reg .f32 %act_t;\n");
        ptx.push_str("    .reg .pred %p<4>;\n");
        ptx.push_str("    .reg .b32 %r<24>;\n");
        ptx.push_str("    .reg .b64 %rd<16>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_a];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_b];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_c];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_m];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_n];\n");
        ptx.push_str("    ld.param.u32 %r3,  [param_k];\n\n");

        for i in 0..4 {
            ptx.push_str(&format!("    mov.f32 %c{}, 0f00000000;\n", i));
        }
        ptx.push('\n');

        ptx.push_str("    mov.u32 %r4, %ctaid.y;\n");
        ptx.push_str("    shl.b32 %r5, %r4, 4;\n"); // block_m = ctaid.y * 16
        ptx.push_str("    mov.u32 %r6, %ctaid.x;\n");
        ptx.push_str("    shl.b32 %r7, %r6, 3;\n"); // block_n = ctaid.x * 8
        ptx.push_str("    mov.u32 %r8, %tid.x;\n");
        ptx.push_str("    shr.u32 %r9, %r8, 2;\n"); // groupID = tid / 4 (0..7)
        ptx.push_str("    and.b32 %r10, %r8, 3;\n"); // threadID_in_group = tid % 4 (0..3)
        ptx.push_str("    shl.b32 %r11, %r10, 2;\n\n"); // k_sub = (tid % 4) * 4

        ptx.push_str("    mov.u32 %r12, 0;\n");
        ptx.push_str("$fp8_k_loop:\n");
        ptx.push_str("    setp.ge.u32 %p1, %r12, %r3;\n");
        ptx.push_str("    @%p1 bra $fp8_k_done;\n\n");

        // Load A fragment (4 x b32 = 16 bytes of FP8 per thread for m16n8k32)
        ptx.push_str("    add.u32 %r13, %r5, %r9;\n");
        ptx.push_str("    add.u32 %r14, %r12, %r11;\n");
        ptx.push_str("    mad.lo.u32 %r15, %r13, %r3, %r14;\n");
        ptx.push_str("    cvt.u64.u32 %rd4, %r15;\n");
        ptx.push_str("    add.u64 %rd5, %rd1, %rd4;\n");
        // a0:(g, k_lo)  a1:(g+8, k_lo)  a2:(g, k_lo+16)  a3:(g+8, k_lo+16)
        ptx.push_str("    ld.global.u32 %a0, [%rd5];\n");
        ptx.push_str("    add.u64 %rd6, %rd5, 16;\n");
        ptx.push_str("    ld.global.u32 %a2, [%rd6];\n");
        ptx.push_str("    mul.wide.u32 %rd7, %r3, 8;\n");
        ptx.push_str("    add.u64 %rd8, %rd5, %rd7;\n");
        ptx.push_str("    ld.global.u32 %a1, [%rd8];\n");
        ptx.push_str("    add.u64 %rd9, %rd8, 16;\n");
        ptx.push_str("    ld.global.u32 %a3, [%rd9];\n\n");

        // Load B fragment (2 x b32 = 8 bytes of FP8 per thread for m16n8k32)
        ptx.push_str("    add.u32 %r16, %r7, %r9;\n");
        ptx.push_str("    mad.lo.u32 %r17, %r16, %r3, %r14;\n");
        ptx.push_str("    cvt.u64.u32 %rd10, %r17;\n");
        ptx.push_str("    add.u64 %rd11, %rd2, %rd10;\n");
        ptx.push_str("    ld.global.u32 %b0, [%rd11];\n");
        ptx.push_str("    add.u64 %rd12, %rd11, 16;\n");
        ptx.push_str("    ld.global.u32 %b1, [%rd12];\n\n");

        if self.target_sm >= 89 {
            ptx.push_str(&format!(
                "    mma.sync.aligned.m16n8k32.row.col.f32.{}.{}.f32 {{%c0, %c1, %c2, %c3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c0, %c1, %c2, %c3}};\n\n",
                a_ty, b_ty
            ));
        }

        ptx.push_str("    add.u32 %r12, %r12, 32;\n");
        ptx.push_str("    bra $fp8_k_loop;\n");
        ptx.push_str("$fp8_k_done:\n\n");

        let acc_regs: Vec<String> = (0..4).map(|i| format!("%c{i}")).collect();
        Self::emit_activation(&mut ptx, &acc_regs, "%act_t", config.activation);

        ptx.push_str("    shl.b32 %r18, %r10, 1;\n");
        ptx.push_str("    add.u32 %r19, %r5, %r9;\n");
        ptx.push_str("    add.u32 %r20, %r7, %r18;\n");
        ptx.push_str("    mad.lo.u32 %r21, %r19, %r2, %r20;\n");
        ptx.push_str("    mul.wide.u32 %rd13, %r21, 4;\n");
        ptx.push_str("    add.u64 %rd14, %rd3, %rd13;\n");
        ptx.push_str("    st.global.v2.f32 [%rd14], {%c0, %c1};\n");
        ptx.push_str("    mul.wide.u32 %rd15, %r2, 32;\n");
        ptx.push_str("    add.u64 %rd14, %rd14, %rd15;\n");
        ptx.push_str("    st.global.v2.f32 [%rd14], {%c2, %c3};\n\n");

        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");

        ptx
    }

    pub fn emit_int4_tensor_core_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        assert!(
            config.activation == Activation::None,
            "INT4 GEMM produces raw s32 accumulators; fused activation is not supported"
        );
        let mut ptx = String::with_capacity(4096);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_a,\n");
        ptx.push_str("    .param .u64 param_b,\n");
        ptx.push_str("    .param .u64 param_c,\n");
        ptx.push_str("    .param .u32 param_m,\n");
        ptx.push_str("    .param .u32 param_n,\n");
        ptx.push_str("    .param .u32 param_k\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 32, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .reg .b32 %a<2>;\n");
        ptx.push_str("    .reg .b32 %b<1>;\n");
        ptx.push_str("    .reg .s32 %c<4>;\n");
        ptx.push_str("    .reg .pred %p<4>;\n");
        ptx.push_str("    .reg .b32 %r<24>;\n");
        ptx.push_str("    .reg .b64 %rd<16>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_a];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_b];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_c];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_m];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_n];\n");
        ptx.push_str("    ld.param.u32 %r3,  [param_k];\n\n");

        for i in 0..4 {
            ptx.push_str(&format!("    mov.s32 %c{}, 0;\n", i));
        }
        ptx.push('\n');

        ptx.push_str("    mov.u32 %r4, %ctaid.y;\n");
        ptx.push_str("    shl.b32 %r5, %r4, 4;\n");
        ptx.push_str("    mov.u32 %r6, %ctaid.x;\n");
        ptx.push_str("    shl.b32 %r7, %r6, 3;\n");
        ptx.push_str("    mov.u32 %r8, %tid.x;\n");
        ptx.push_str("    shr.u32 %r9, %r8, 2;\n");
        ptx.push_str("    and.b32 %r10, %r8, 3;\n");
        ptx.push_str("    shl.b32 %r11, %r10, 2;\n"); // byte offset within 16-byte packed row (32 s4 elements = 16 bytes)
        ptx.push_str("    shr.u32 %r22, %r3, 1;\n\n"); // packed_k_bytes = K / 2

        ptx.push_str("    mov.u32 %r12, 0;\n");
        ptx.push_str("$int4_k_loop:\n");
        ptx.push_str("    setp.ge.u32 %p1, %r12, %r22;\n");
        ptx.push_str("    @%p1 bra $int4_k_done;\n\n");

        // Load packed INT4 A fragment (2 x b32 = 8 bytes = 16 s4 elements)
        ptx.push_str("    add.u32 %r13, %r5, %r9;\n");
        ptx.push_str("    add.u32 %r14, %r12, %r11;\n");
        ptx.push_str("    mad.lo.u32 %r15, %r13, %r22, %r14;\n");
        ptx.push_str("    cvt.u64.u32 %rd4, %r15;\n");
        ptx.push_str("    add.u64 %rd5, %rd1, %rd4;\n");
        ptx.push_str("    ld.global.u32 %a0, [%rd5];\n");
        ptx.push_str("    mul.wide.u32 %rd6, %r22, 8;\n");
        ptx.push_str("    add.u64 %rd7, %rd5, %rd6;\n");
        ptx.push_str("    ld.global.u32 %a1, [%rd7];\n\n");

        // Load packed INT4 B fragment (1 x b32 = 4 bytes = 8 s4 elements)
        ptx.push_str("    add.u32 %r16, %r7, %r9;\n");
        ptx.push_str("    mad.lo.u32 %r17, %r16, %r22, %r14;\n");
        ptx.push_str("    cvt.u64.u32 %rd8, %r17;\n");
        ptx.push_str("    add.u64 %rd9, %rd2, %rd8;\n");
        ptx.push_str("    ld.global.u32 %b0, [%rd9];\n\n");

        ptx.push_str(
            "    mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 {%c0, %c1, %c2, %c3}, {%a0, %a1}, {%b0}, {%c0, %c1, %c2, %c3};\n\n",
        );

        ptx.push_str("    add.u32 %r12, %r12, 16;\n");
        ptx.push_str("    bra $int4_k_loop;\n");
        ptx.push_str("$int4_k_done:\n\n");

        ptx.push_str("    shl.b32 %r18, %r10, 1;\n");
        ptx.push_str("    add.u32 %r19, %r5, %r9;\n");
        ptx.push_str("    add.u32 %r20, %r7, %r18;\n");
        ptx.push_str("    mad.lo.u32 %r21, %r19, %r2, %r20;\n");
        ptx.push_str("    mul.wide.u32 %rd10, %r21, 4;\n");
        ptx.push_str("    add.u64 %rd11, %rd3, %rd10;\n");
        ptx.push_str("    st.global.v2.s32 [%rd11], {%c0, %c1};\n");
        ptx.push_str("    mul.wide.u32 %rd12, %r2, 32;\n");
        ptx.push_str("    add.u64 %rd11, %rd11, %rd12;\n");
        ptx.push_str("    st.global.v2.s32 [%rd11], {%c2, %c3};\n\n");

        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");

        ptx
    }

    pub fn emit_async_tensor_core_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        if config.block_m >= 64 && config.block_n >= 64 {
            return self.emit_multiwarp_async_gemm(kernel_name, config);
        }
        let mut ptx = String::with_capacity(6144);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_a,\n");
        ptx.push_str("    .param .u64 param_b,\n");
        ptx.push_str("    .param .u64 param_c,\n");
        ptx.push_str("    .param .u32 param_m,\n");
        ptx.push_str("    .param .u32 param_n,\n");
        ptx.push_str("    .param .u32 param_k\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 32, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .shared .align 16 .b8 smem[2048];\n\n");
        ptx.push_str("    .reg .b32 %a<8>;\n");
        ptx.push_str("    .reg .b32 %b<8>;\n");
        ptx.push_str("    .reg .f32 %c<8>;\n");
        ptx.push_str("    .reg .f32 %act_t;\n");
        ptx.push_str("    .reg .pred %p<8>;\n");
        ptx.push_str("    .reg .b32 %r<32>;\n");
        ptx.push_str("    .reg .b64 %rd<24>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_a];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_b];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_c];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_m];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_n];\n");
        ptx.push_str("    ld.param.u32 %r3,  [param_k];\n\n");

        for i in 0..8 {
            ptx.push_str(&format!("    mov.f32 %c{}, 0f00000000;\n", i));
        }
        ptx.push('\n');

        ptx.push_str("    mov.u32 %r4, %ctaid.y;\n");
        ptx.push_str("    shl.b32 %r5, %r4, 4;\n");
        ptx.push_str("    mov.u32 %r6, %ctaid.x;\n");
        ptx.push_str("    shl.b32 %r7, %r6, 4;\n\n");

        ptx.push_str("    mov.u32 %r12, %tid.x;\n");
        ptx.push_str("    shr.u32 %r13, %r12, 1;\n");
        ptx.push_str("    and.b32 %r14, %r12, 1;\n");
        ptx.push_str("    shl.b32 %r14, %r14, 3;\n");
        ptx.push_str("    shl.b32 %r15, %r12, 4;\n\n");

        ptx.push_str("    mov.u32 %r16, smem;\n");
        ptx.push_str("    mov.u64 %rd11, smem;\n");
        ptx.push_str("    cvta.shared.u64 %rd10, %rd11;\n\n");

        ptx.push_str("    mov.u32 %r8, 0;\n");
        ptx.push_str("    setp.ge.u32 %p1, %r8, %r3;\n");
        ptx.push_str("    @%p1 bra $wmma_async_done;\n\n");

        ptx.push_str("    mov.u32 %r17, 0;\n");
        Self::emit_cp_async_stage(&mut ptx, "%r8", "%r17");
        ptx.push_str("    cp.async.commit_group;\n\n");

        ptx.push_str("$wmma_async_loop:\n");
        ptx.push_str("    add.u32 %r18, %r8, 16;\n");
        ptx.push_str("    setp.lt.u32 %p2, %r18, %r3;\n");
        ptx.push_str("    @!%p2 bra $wmma_async_last_wait;\n\n");

        ptx.push_str("    xor.b32 %r19, %r17, 1;\n");
        Self::emit_cp_async_stage(&mut ptx, "%r18", "%r19");
        ptx.push_str("    cp.async.commit_group;\n");
        ptx.push_str("    cp.async.wait_group 1;\n");
        ptx.push_str("    bra $wmma_async_compute;\n\n");

        ptx.push_str("$wmma_async_last_wait:\n");
        ptx.push_str("    cp.async.wait_group 0;\n\n");

        ptx.push_str("$wmma_async_compute:\n");
        ptx.push_str("    bar.sync 0;\n");
        ptx.push_str("    shl.b32 %r20, %r17, 9;\n");
        ptx.push_str("    cvt.u64.u32 %rd12, %r20;\n");
        ptx.push_str("    add.u64 %rd13, %rd10, %rd12;\n");
        ptx.push_str("    add.u64 %rd14, %rd13, 1024;\n\n");

        ptx.push_str("    wmma.load.a.sync.aligned.row.m16n16k16.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%rd13], 16;\n");
        ptx.push_str("    wmma.load.b.sync.aligned.row.m16n16k16.f16 {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, [%rd14], 16;\n");
        ptx.push_str("    wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32 {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7};\n\n");

        ptx.push_str("    mov.u32 %r8, %r18;\n");
        ptx.push_str("    xor.b32 %r17, %r17, 1;\n");
        ptx.push_str("    setp.lt.u32 %p3, %r8, %r3;\n");
        ptx.push_str("    @%p3 bra $wmma_async_loop;\n\n");

        ptx.push_str("$wmma_async_done:\n");
        let acc_regs: Vec<String> = (0..8).map(|i| format!("%c{i}")).collect();
        Self::emit_activation(&mut ptx, &acc_regs, "%act_t", config.activation);

        ptx.push_str("    mad.lo.u32 %r25, %r5, %r2, %r7;\n");
        ptx.push_str("    mul.wide.u32 %rd15, %r25, 4;\n");
        ptx.push_str("    add.u64 %rd16, %rd3, %rd15;\n");
        ptx.push_str("    wmma.store.d.sync.aligned.row.m16n16k16.f32 [%rd16], {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7}, %r2;\n\n");
        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");

        ptx
    }

    /// Multi-warp (`64x64` 4-warp / `128x128` 8-warp) 3-stage cp.async + XOR-swizzled SMEM + ldmatrix + mma.m16n8k16 kernel.
    /// Supports both `DType::F16` and `DType::BF16` inputs with `f32` accumulation.
    pub fn emit_multiwarp_async_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        self.emit_multiwarp_async_gemm_epilogue(kernel_name, config, false, false)
    }

    /// Multi-warp 3-stage cp.async Tensor Core GEMM with optional fused bias (`[N]`) and residual (`[M, N]`) epilogue.
    pub fn emit_multiwarp_async_gemm_epilogue(
        &self,
        kernel_name: &str,
        config: &GemmConfig,
        has_bias: bool,
        has_residual: bool,
    ) -> String {
        let is_128 = config.block_m >= 128 && config.block_n >= 128;
        let is_128x64 = config.block_m >= 128 && config.block_n == 64;
        let is_64x128 = config.block_m == 64 && config.block_n >= 128;
        let is_bf16 = config.a_dtype == DType::BF16 || config.b_dtype == DType::BF16;
        let mma_ty = if is_bf16 { "bf16" } else { "f16" };
        let bm: u32 = if is_128 || is_128x64 { 128 } else { 64 };
        let bn: u32 = if is_128 || is_64x128 { 128 } else { 64 };
        let num_threads: u32 = if is_128 { 256 } else { 128 };
        let warp_m_tiles: u32 = if is_128x64 { 4 } else { 2 }; // 64 or 32 rows per warp
        let warp_n_tiles: u32 = if is_128 || is_64x128 { 4 } else { 2 }; // 64 or 32 cols per warp
        let n_halves: u32 = warp_n_tiles * 2; // m16n8k16 uses N=8 halves

        let stages: u32 = 3;
        let a_stage_bytes = bm * 32;
        let b_stage_bytes = bn * 32;
        let stage_bytes = a_stage_bytes + b_stage_bytes;
        let total_smem = stage_bytes * stages;

        let mut ptx = String::with_capacity(16384);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_a,\n");
        ptx.push_str("    .param .u64 param_b,\n");
        ptx.push_str("    .param .u64 param_c,\n");
        ptx.push_str("    .param .u32 param_m,\n");
        ptx.push_str("    .param .u32 param_n,\n");
        if has_bias || has_residual {
            ptx.push_str("    .param .u32 param_k,\n");
            if has_bias && has_residual {
                ptx.push_str("    .param .u64 param_bias,\n");
                ptx.push_str("    .param .u64 param_residual\n");
            } else if has_bias {
                ptx.push_str("    .param .u64 param_bias\n");
            } else {
                ptx.push_str("    .param .u64 param_residual\n");
            }
        } else {
            ptx.push_str("    .param .u32 param_k\n");
        }
        ptx.push_str(")\n");
        ptx.push_str(&format!(".maxntid {}, 1, 1\n", num_threads));
        ptx.push_str("{\n");
        ptx.push_str(&format!(
            "    .shared .align 16 .b8 smem[{}];\n\n",
            total_smem
        ));

        let num_acc = warp_m_tiles * n_halves * 4;
        ptx.push_str("    .reg .b32 %a<16>;\n");
        ptx.push_str("    .reg .b32 %b<16>;\n");
        ptx.push_str(&format!("    .reg .f32 %c<{}>;\n", num_acc));
        ptx.push_str("    .reg .f32 %act_t;\n");
        if has_bias || has_residual {
            ptx.push_str("    .reg .f32 %ep<6>;\n");
        }
        ptx.push_str("    .reg .pred %p<14>;\n");
        ptx.push_str("    .reg .b32 %r<64>;\n");
        ptx.push_str("    .reg .b64 %rd<32>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_a];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_b];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_c];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_m];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_n];\n");
        ptx.push_str("    ld.param.u32 %r3,  [param_k];\n");
        if has_bias {
            ptx.push_str("    ld.param.u64 %rd22, [param_bias];\n");
        }
        if has_residual {
            ptx.push_str("    ld.param.u64 %rd23, [param_residual];\n");
        }
        ptx.push('\n');

        for i in 0..num_acc {
            ptx.push_str(&format!("    mov.f32 %c{}, 0f00000000;\n", i));
        }
        ptx.push('\n');

        ptx.push_str("    mov.u32 %r6, %ctaid.y;\n");
        ptx.push_str("    mov.u32 %r7, %ctaid.x;\n");
        if config.use_swizzle {
            // 2D CTA swizzling (GROUP_M = 8) for L2 cache locality across A/B tiles.
            ptx.push_str("    mov.u32 %r8, %nctaid.y;\n");
            ptx.push_str("    mov.u32 %r9, %nctaid.x;\n");
            ptx.push_str("    mad.lo.u32 %r15, %r6, %r9, %r7;\n");
            ptx.push_str("    shl.b32 %r20, %r9, 3;\n");
            ptx.push_str("    div.u32 %r21, %r15, %r20;\n");
            ptx.push_str("    shl.b32 %r21, %r21, 3;\n");
            ptx.push_str("    sub.u32 %r22, %r8, %r21;\n");
            ptx.push_str("    min.u32 %r22, %r22, 8;\n");
            ptx.push_str("    rem.u32 %r23, %r15, %r22;\n");
            ptx.push_str("    add.u32 %r6, %r21, %r23;\n");
            ptx.push_str("    rem.u32 %r24, %r15, %r20;\n");
            ptx.push_str("    div.u32 %r7, %r24, %r22;\n");
        }
        ptx.push_str(&format!("    mul.lo.u32 %r4, %r6, {};\n", bm));
        ptx.push_str(&format!("    mul.lo.u32 %r5, %r7, {};\n", bn));

        ptx.push_str("    mov.u32 %r10, %tid.x;\n");
        ptx.push_str("    shr.u32 %r11, %r10, 5;\n");
        ptx.push_str("    and.b32 %r12, %r10, 31;\n");
        ptx.push_str("    shr.u32 %r13, %r11, 1;\n");
        ptx.push_str(&format!(
            "    shl.b32 %r13, %r13, {};\n",
            if is_128x64 { 6 } else { 5 }
        ));
        ptx.push_str("    and.b32 %r14, %r11, 1;\n");
        ptx.push_str(&format!(
            "    mul.lo.u32 %r14, %r14, {};\n",
            if bn >= 128 { 64 } else { 32 }
        ));

        ptx.push_str("    mov.u32 %r16, smem;\n\n");

        // 3-stage circular cp.async pipeline
        ptx.push_str("    mov.u32 %r8, 0;\n");
        ptx.push_str("    setp.ge.u32 %p1, %r8, %r3;\n");
        ptx.push_str("    @%p1 bra $mw_done;\n\n");

        // Prologue stage 0 (k = 0)
        ptx.push_str("    mov.u32 %r17, 0;\n"); // stage_r = 0
        ptx.push_str("    mov.u32 %r19, 0;\n"); // stage_w = 0
        ptx.push_str("    mov.u32 %r18, 0;\n"); // k_pref = 0
        Self::emit_mw_cp_async_stage(
            &mut ptx,
            "%r18",
            "%r19",
            bm,
            bn,
            num_threads,
            a_stage_bytes,
            stage_bytes,
        );
        ptx.push_str("    cp.async.commit_group;\n");
        ptx.push_str("    add.u32 %r18, %r18, 16;\n");
        ptx.push_str("    mov.u32 %r19, 1;\n");

        // Prologue stage 1 (k = 16, if 16 < K)
        ptx.push_str("    setp.lt.u32 %p2, %r18, %r3;\n");
        ptx.push_str("    @!%p2 bra $mw_loop;\n");
        Self::emit_mw_cp_async_stage(
            &mut ptx,
            "%r18",
            "%r19",
            bm,
            bn,
            num_threads,
            a_stage_bytes,
            stage_bytes,
        );
        ptx.push_str("    cp.async.commit_group;\n");
        ptx.push_str("    add.u32 %r18, %r18, 16;\n");
        ptx.push_str("    mov.u32 %r19, 2;\n\n");

        ptx.push_str("$mw_loop:\n");
        ptx.push_str("    setp.lt.u32 %p2, %r18, %r3;\n");
        ptx.push_str("    @%p2 cp.async.wait_group 1;\n");
        ptx.push_str("    @!%p2 cp.async.wait_group 0;\n");
        ptx.push_str("    bar.sync 0;\n");
        ptx.push_str(&format!("    mul.lo.u32 %r20, %r17, {};\n", stage_bytes));
        ptx.push_str("    add.u32 %r60, %r16, %r20;\n"); // A stage base (shared, 32-bit)
        ptx.push_str(&format!("    add.u32 %r61, %r60, {};\n\n", a_stage_bytes)); // B stage base

        ptx.push_str("    and.b32 %r21, %r12, 15;\n");
        ptx.push_str("    shr.u32 %r22, %r12, 4;\n");
        for wm in 0..warp_m_tiles {
            ptx.push_str(&format!("    add.u32 %r23, %r13, {};\n", wm * 16));
            ptx.push_str("    add.u32 %r23, %r23, %r21;\n");
            ptx.push_str("    and.b32 %r24, %r23, 1;\n");
            ptx.push_str("    xor.b32 %r24, %r22, %r24;\n");
            ptx.push_str("    shl.b32 %r25, %r23, 5;\n");
            ptx.push_str("    shl.b32 %r24, %r24, 4;\n");
            ptx.push_str("    or.b32 %r25, %r25, %r24;\n");
            ptx.push_str("    add.u32 %r62, %r60, %r25;\n");
            let reg_off = wm * 4;
            ptx.push_str(&format!(
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a{}, %a{}, %a{}, %a{}}}, [%r62];\n",
                reg_off, reg_off + 1, reg_off + 2, reg_off + 3
            ));
        }

        let b_row_shift = if bn >= 128 { 8 } else { 7 };
        for wn in 0..warp_n_tiles {
            ptx.push_str(&format!("    add.u32 %r26, %r14, {};\n", wn * 16));
            ptx.push_str("    shr.u32 %r27, %r26, 3;\n");
            ptx.push_str("    add.u32 %r27, %r27, %r22;\n");
            ptx.push_str("    and.b32 %r28, %r21, 7;\n");
            ptx.push_str("    xor.b32 %r27, %r27, %r28;\n");
            ptx.push_str(&format!("    shl.b32 %r29, %r21, {};\n", b_row_shift));
            ptx.push_str("    shl.b32 %r27, %r27, 4;\n");
            ptx.push_str("    or.b32 %r29, %r29, %r27;\n");
            ptx.push_str("    add.u32 %r63, %r61, %r29;\n");
            let b_off = wn * 4;
            ptx.push_str(&format!(
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%b{}, %b{}, %b{}, %b{}}}, [%r63];\n",
                b_off, b_off + 1, b_off + 2, b_off + 3
            ));
        }

        // Prefetch next stage while mma.sync runs (safe: stage_w was consumed before bar.sync 0 above).
        ptx.push_str("    @!%p2 bra $mw_skip_pref;\n");
        Self::emit_mw_cp_async_stage(
            &mut ptx,
            "%r18",
            "%r19",
            bm,
            bn,
            num_threads,
            a_stage_bytes,
            stage_bytes,
        );
        ptx.push_str("    cp.async.commit_group;\n");
        ptx.push_str("    add.u32 %r18, %r18, 16;\n");
        ptx.push_str("    add.u32 %r19, %r19, 1;\n");
        ptx.push_str("    setp.eq.u32 %p11, %r19, 3;\n");
        ptx.push_str("    @%p11 mov.u32 %r19, 0;\n");
        ptx.push_str("$mw_skip_pref:\n");

        for wm in 0..warp_m_tiles {
            let a_off = wm * 4;
            for nh in 0..n_halves {
                let b_off = nh * 2;
                let c_off = (wm * n_halves + nh) * 4;
                ptx.push_str(&format!(
                    "    mma.sync.aligned.m16n8k16.row.col.f32.{}.{}.f32 {{%c{}, %c{}, %c{}, %c{}}}, {{%a{}, %a{}, %a{}, %a{}}}, {{%b{}, %b{}}}, {{%c{}, %c{}, %c{}, %c{}}};\n",
                    mma_ty, mma_ty,
                    c_off, c_off + 1, c_off + 2, c_off + 3,
                    a_off, a_off + 1, a_off + 2, a_off + 3,
                    b_off, b_off + 1,
                    c_off, c_off + 1, c_off + 2, c_off + 3
                ));
            }
        }

        ptx.push_str("    add.u32 %r8, %r8, 16;\n");
        ptx.push_str("    add.u32 %r17, %r17, 1;\n");
        ptx.push_str("    setp.eq.u32 %p12, %r17, 3;\n");
        ptx.push_str("    @%p12 mov.u32 %r17, 0;\n");
        ptx.push_str("    setp.lt.u32 %p3, %r8, %r3;\n");
        ptx.push_str("    @%p3 bra $mw_loop;\n\n");

        ptx.push_str("$mw_done:\n");
        if !has_bias && !has_residual {
            let acc_regs: Vec<String> = (0..num_acc).map(|i| format!("%c{i}")).collect();
            Self::emit_activation(&mut ptx, &acc_regs, "%act_t", config.activation);
        }

        ptx.push_str("    shr.u32 %r30, %r12, 2;\n");
        ptx.push_str("    and.b32 %r31, %r12, 3;\n");
        ptx.push_str("    shl.b32 %r31, %r31, 1;\n");
        for wm in 0..warp_m_tiles {
            for nh in 0..n_halves {
                let c_off = (wm * n_halves + nh) * 4;
                ptx.push_str("    add.u32 %r32, %r4, %r13;\n");
                ptx.push_str(&format!("    add.u32 %r32, %r32, {};\n", wm * 16));
                ptx.push_str("    add.u32 %r32, %r32, %r30;\n");
                ptx.push_str("    add.u32 %r33, %r32, 8;\n");
                ptx.push_str("    add.u32 %r34, %r5, %r14;\n");
                ptx.push_str(&format!("    add.u32 %r34, %r34, {};\n", nh * 8));
                ptx.push_str("    add.u32 %r34, %r34, %r31;\n");

                ptx.push_str("    setp.lt.u32 %p4, %r34, %r2;\n");
                ptx.push_str("    setp.lt.u32 %p5, %r32, %r1;\n");
                ptx.push_str("    and.pred %p5, %p5, %p4;\n");
                ptx.push_str("    setp.lt.u32 %p6, %r33, %r1;\n");
                ptx.push_str("    and.pred %p6, %p6, %p4;\n");

                ptx.push_str("    mad.lo.u32 %r35, %r32, %r2, %r34;\n");
                ptx.push_str("    mul.wide.u32 %rd18, %r35, 4;\n");
                ptx.push_str("    mad.lo.u32 %r36, %r33, %r2, %r34;\n");
                ptx.push_str("    mul.wide.u32 %rd19, %r36, 4;\n");

                if has_bias {
                    ptx.push_str("    mul.wide.u32 %rd24, %r34, 4;\n");
                    ptx.push_str("    add.u64 %rd24, %rd22, %rd24;\n");
                    ptx.push_str("    mov.f32 %ep0, 0f00000000;\n");
                    ptx.push_str("    mov.f32 %ep1, 0f00000000;\n");
                    ptx.push_str("    @%p4 ld.global.v2.f32 {%ep0, %ep1}, [%rd24];\n");
                    ptx.push_str(&format!("    add.f32 %c{0}, %c{0}, %ep0;\n", c_off));
                    ptx.push_str(&format!("    add.f32 %c{0}, %c{0}, %ep1;\n", c_off + 1));
                    ptx.push_str(&format!("    add.f32 %c{0}, %c{0}, %ep0;\n", c_off + 2));
                    ptx.push_str(&format!("    add.f32 %c{0}, %c{0}, %ep1;\n", c_off + 3));
                }
                if has_residual {
                    ptx.push_str("    add.u64 %rd25, %rd23, %rd18;\n");
                    ptx.push_str("    mov.f32 %ep2, 0f00000000;\n");
                    ptx.push_str("    mov.f32 %ep3, 0f00000000;\n");
                    ptx.push_str("    @%p5 ld.global.v2.f32 {%ep2, %ep3}, [%rd25];\n");
                    ptx.push_str(&format!("    add.f32 %c{0}, %c{0}, %ep2;\n", c_off));
                    ptx.push_str(&format!("    add.f32 %c{0}, %c{0}, %ep3;\n", c_off + 1));

                    ptx.push_str("    add.u64 %rd26, %rd23, %rd19;\n");
                    ptx.push_str("    mov.f32 %ep4, 0f00000000;\n");
                    ptx.push_str("    mov.f32 %ep5, 0f00000000;\n");
                    ptx.push_str("    @%p6 ld.global.v2.f32 {%ep4, %ep5}, [%rd26];\n");
                    ptx.push_str(&format!("    add.f32 %c{0}, %c{0}, %ep4;\n", c_off + 2));
                    ptx.push_str(&format!("    add.f32 %c{0}, %c{0}, %ep5;\n", c_off + 3));
                }
                if has_bias || has_residual {
                    let tile_regs: Vec<String> =
                        (0..4).map(|i| format!("%c{}", c_off + i)).collect();
                    Self::emit_activation(&mut ptx, &tile_regs, "%act_t", config.activation);
                }

                ptx.push_str("    add.u64 %rd18, %rd3, %rd18;\n");
                ptx.push_str(&format!(
                    "    @%p5 st.global.v2.f32 [%rd18], {{%c{}, %c{}}};\n",
                    c_off,
                    c_off + 1
                ));
                ptx.push_str("    add.u64 %rd19, %rd3, %rd19;\n");
                ptx.push_str(&format!(
                    "    @%p6 st.global.v2.f32 [%rd19], {{%c{}, %c{}}};\n",
                    c_off + 2,
                    c_off + 3
                ));
            }
        }

        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");
        ptx
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_mw_cp_async_stage(
        ptx: &mut String,
        k_reg: &str,
        stage_reg: &str,
        bm: u32,
        bn: u32,
        num_threads: u32,
        a_stage_bytes: u32,
        stage_bytes: u32,
    ) {
        ptx.push_str(&format!(
            "    mul.lo.u32 %r40, {}, {};\n",
            stage_reg, stage_bytes
        ));
        ptx.push_str("    add.u32 %r40, %r16, %r40;\n");

        let a_chunks = bm * 2;
        let a_iters = a_chunks / num_threads;
        for it in 0..a_iters {
            ptx.push_str(&format!("    add.u32 %r41, %r10, {};\n", it * num_threads));
            ptx.push_str("    shr.u32 %r42, %r41, 1;\n");
            ptx.push_str("    and.b32 %r43, %r41, 1;\n");
            ptx.push_str("    and.b32 %r44, %r42, 1;\n");
            ptx.push_str("    xor.b32 %r44, %r43, %r44;\n");
            ptx.push_str("    shl.b32 %r45, %r42, 5;\n");
            ptx.push_str("    shl.b32 %r44, %r44, 4;\n");
            ptx.push_str("    or.b32 %r45, %r45, %r44;\n");
            ptx.push_str("    add.u32 %r45, %r40, %r45;\n");

            ptx.push_str("    add.u32 %r46, %r4, %r42;\n");
            ptx.push_str("    shl.b32 %r47, %r43, 3;\n");
            ptx.push_str(&format!("    add.u32 %r47, {}, %r47;\n", k_reg));
            ptx.push_str("    mad.lo.u32 %r48, %r46, %r3, %r47;\n");
            ptx.push_str("    mul.wide.u32 %rd20, %r48, 2;\n");
            ptx.push_str("    add.u64 %rd20, %rd1, %rd20;\n");
            ptx.push_str("    setp.lt.u32 %p7, %r46, %r1;\n");
            ptx.push_str("    setp.lt.u32 %p8, %r47, %r3;\n");
            ptx.push_str("    and.pred %p7, %p7, %p8;\n");
            ptx.push_str("    selp.u32 %r58, 16, 0, %p7;\n"); // src-size 0 => smem chunk zero-filled
            ptx.push_str("    cp.async.cg.shared.global [%r45], [%rd20], 16, %r58;\n");
        }

        let b_chunks = 16 * (bn / 8);
        let b_iters = b_chunks / num_threads;
        let b_row_shift = if bn >= 128 { 8 } else { 7 };
        let b_chunks_per_row_shift = if bn >= 128 { 4 } else { 3 };
        let b_chunks_mask = (bn / 8) - 1;
        for it in 0..b_iters {
            ptx.push_str(&format!("    add.u32 %r49, %r10, {};\n", it * num_threads));
            ptx.push_str(&format!(
                "    shr.u32 %r50, %r49, {};\n",
                b_chunks_per_row_shift
            ));
            ptx.push_str(&format!("    and.b32 %r51, %r49, {};\n", b_chunks_mask));
            ptx.push_str("    and.b32 %r52, %r50, 7;\n");
            ptx.push_str("    xor.b32 %r52, %r51, %r52;\n");
            ptx.push_str(&format!("    shl.b32 %r53, %r50, {};\n", b_row_shift));
            ptx.push_str("    shl.b32 %r52, %r52, 4;\n");
            ptx.push_str("    or.b32 %r53, %r53, %r52;\n");
            ptx.push_str(&format!("    add.u32 %r54, %r40, {};\n", a_stage_bytes));
            ptx.push_str("    add.u32 %r53, %r54, %r53;\n");

            ptx.push_str(&format!("    add.u32 %r55, {}, %r50;\n", k_reg));
            ptx.push_str("    shl.b32 %r56, %r51, 3;\n");
            ptx.push_str("    add.u32 %r56, %r5, %r56;\n");
            ptx.push_str("    mad.lo.u32 %r57, %r55, %r2, %r56;\n");
            ptx.push_str("    mul.wide.u32 %rd21, %r57, 2;\n");
            ptx.push_str("    add.u64 %rd21, %rd2, %rd21;\n");
            ptx.push_str("    setp.lt.u32 %p9, %r55, %r3;\n");
            ptx.push_str("    setp.lt.u32 %p10, %r56, %r2;\n");
            ptx.push_str("    and.pred %p9, %p9, %p10;\n");
            ptx.push_str("    selp.u32 %r59, 16, 0, %p9;\n");
            ptx.push_str("    cp.async.cg.shared.global [%r53], [%rd21], 16, %r59;\n");
        }
    }

    /// 2/3-stage BK=32 multi-warp cp.async Tensor Core GEMM (`64x64x32` 3-stage or `128x128x32` 2-stage).
    pub fn emit_multiwarp_async_gemm_bk32(&self, kernel_name: &str, config: &GemmConfig) -> String {
        self.emit_multiwarp_async_gemm_bk32_impl(kernel_name, config, 1)
    }

    /// Split-K BK=32 multi-warp cp.async Tensor Core GEMM (`grid.z = split_k`, atomic `red.global.add.f32`
    /// into a zero-initialized FP32 output buffer). Increases SM occupancy on medium/skinny shapes.
    pub fn emit_splitk_multiwarp_gemm(
        &self,
        kernel_name: &str,
        config: &GemmConfig,
        split_k: u32,
    ) -> String {
        self.emit_multiwarp_async_gemm_bk32_impl(kernel_name, config, split_k.max(1))
    }

    fn emit_multiwarp_async_gemm_bk32_impl(
        &self,
        kernel_name: &str,
        config: &GemmConfig,
        split_k: u32,
    ) -> String {
        let is_128 = config.block_m >= 128 && config.block_n >= 128;
        let is_bf16 = config.a_dtype == DType::BF16 || config.b_dtype == DType::BF16;
        let mma_ty = if is_bf16 { "bf16" } else { "f16" };
        let bm: u32 = if is_128 { 128 } else { 64 };
        let bn: u32 = if is_128 { 128 } else { 64 };
        let num_threads: u32 = if is_128 { 256 } else { 128 };
        let warp_m_tiles: u32 = 2;
        let warp_n_tiles: u32 = if is_128 { 4 } else { 2 };
        let n_halves: u32 = warp_n_tiles * 2;

        let stages: u32 = if is_128 { 2 } else { 3 };
        let a_stage_bytes = bm * 64; // bm * 32 f16s
        let b_stage_bytes = bn * 64; // 32 * bn f16s
        let stage_bytes = a_stage_bytes + b_stage_bytes;
        let total_smem = stage_bytes * stages;

        let mut ptx = String::with_capacity(20480);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_a,\n");
        ptx.push_str("    .param .u64 param_b,\n");
        ptx.push_str("    .param .u64 param_c,\n");
        ptx.push_str("    .param .u32 param_m,\n");
        ptx.push_str("    .param .u32 param_n,\n");
        ptx.push_str("    .param .u32 param_k\n");
        ptx.push_str(")\n");
        ptx.push_str(&format!(".maxntid {}, 1, 1\n", num_threads));
        ptx.push_str("{\n");
        ptx.push_str(&format!(
            "    .shared .align 16 .b8 smem[{}];\n\n",
            total_smem
        ));

        let num_acc = warp_m_tiles * n_halves * 4;
        ptx.push_str("    .reg .b32 %a<16>;\n");
        ptx.push_str("    .reg .b32 %b<32>;\n");
        ptx.push_str(&format!("    .reg .f32 %c<{}>;\n", num_acc));
        ptx.push_str("    .reg .f32 %act_t;\n");
        ptx.push_str("    .reg .pred %p<14>;\n");
        ptx.push_str("    .reg .b32 %r<64>;\n");
        ptx.push_str("    .reg .b64 %rd<32>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_a];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_b];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_c];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_m];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_n];\n");
        ptx.push_str("    ld.param.u32 %r3,  [param_k];\n\n");

        for i in 0..num_acc {
            ptx.push_str(&format!("    mov.f32 %c{}, 0f00000000;\n", i));
        }
        ptx.push('\n');

        ptx.push_str("    mov.u32 %r6, %ctaid.y;\n");
        ptx.push_str("    mov.u32 %r7, %ctaid.x;\n");
        if config.use_swizzle {
            ptx.push_str("    mov.u32 %r8, %nctaid.y;\n");
            ptx.push_str("    mov.u32 %r9, %nctaid.x;\n");
            ptx.push_str("    mad.lo.u32 %r15, %r6, %r9, %r7;\n");
            ptx.push_str("    shl.b32 %r20, %r9, 3;\n");
            ptx.push_str("    div.u32 %r21, %r15, %r20;\n");
            ptx.push_str("    shl.b32 %r21, %r21, 3;\n");
            ptx.push_str("    sub.u32 %r22, %r8, %r21;\n");
            ptx.push_str("    min.u32 %r22, %r22, 8;\n");
            ptx.push_str("    rem.u32 %r23, %r15, %r22;\n");
            ptx.push_str("    add.u32 %r6, %r21, %r23;\n");
            ptx.push_str("    rem.u32 %r24, %r15, %r20;\n");
            ptx.push_str("    div.u32 %r7, %r24, %r22;\n");
        }
        ptx.push_str(&format!("    mul.lo.u32 %r4, %r6, {};\n", bm));
        ptx.push_str(&format!("    mul.lo.u32 %r5, %r7, {};\n", bn));

        ptx.push_str("    mov.u32 %r10, %tid.x;\n");
        ptx.push_str("    shr.u32 %r11, %r10, 5;\n");
        ptx.push_str("    and.b32 %r12, %r10, 31;\n");
        ptx.push_str("    shr.u32 %r13, %r11, 1;\n");
        ptx.push_str("    shl.b32 %r13, %r13, 5;\n");
        ptx.push_str("    and.b32 %r14, %r11, 1;\n");
        ptx.push_str(&format!(
            "    mul.lo.u32 %r14, %r14, {};\n",
            if bn >= 128 { 64 } else { 32 }
        ));

        ptx.push_str("    mov.u32 %r16, smem;\n");
        let k_end_reg = if split_k > 1 { "%r38" } else { "%r3" };
        if split_k > 1 {
            ptx.push_str("    add.u32 %r8, %r3, 31;\n");
            ptx.push_str("    shr.u32 %r8, %r8, 5;\n"); // k_tiles
            ptx.push_str(&format!("    add.u32 %r8, %r8, {};\n", split_k - 1));
            ptx.push_str(&format!("    div.u32 %r8, %r8, {};\n", split_k)); // tiles_per_slice
            ptx.push_str("    shl.b32 %r8, %r8, 5;\n"); // slice_k
            ptx.push_str("    mov.u32 %r18, %ctaid.z;\n");
            ptx.push_str("    mul.lo.u32 %r19, %r18, %r8;\n"); // k_start
            ptx.push_str("    add.u32 %r8, %r19, %r8;\n"); // k_start + slice_k
            ptx.push_str("    min.u32 %r38, %r3, %r8;\n"); // k_end (keep %r3 = K for A stride!)
            ptx.push_str("    mov.u32 %r8, %r19;\n"); // k = k_start
            ptx.push_str("    add.u32 %r18, %r8, 32;\n"); // k_pref = k_start + 32
        } else {
            ptx.push_str("    mov.u32 %r8, 0;\n");
            ptx.push_str("    mov.u32 %r18, 32;\n"); // k_pref = 32
        }
        ptx.push_str(&format!("    setp.ge.u32 %p1, %r8, {};\n", k_end_reg));
        ptx.push_str("    @%p1 bra $mw32_done;\n\n");

        // Prologue: load stage 0 (k = k_start..k_start+32)
        ptx.push_str("    mov.u32 %r17, 0;\n"); // stage_r = 0
        ptx.push_str("    mov.u32 %r19, 1;\n"); // stage_w = 1
        Self::emit_mw32_cp_async_stage(
            &mut ptx,
            "%r8",
            "%r17",
            bm,
            bn,
            num_threads,
            a_stage_bytes,
            stage_bytes,
        );
        ptx.push_str("    cp.async.commit_group;\n\n");

        if stages == 3 {
            ptx.push_str(&format!("    setp.lt.u32 %p2, %r18, {};\n", k_end_reg));
            ptx.push_str("    @!%p2 bra $mw32_skip_prol1;\n");
            Self::emit_mw32_cp_async_stage(
                &mut ptx,
                "%r18",
                "%r19",
                bm,
                bn,
                num_threads,
                a_stage_bytes,
                stage_bytes,
            );
            ptx.push_str("    cp.async.commit_group;\n");
            ptx.push_str("    add.u32 %r18, %r18, 32;\n");
            ptx.push_str("    mov.u32 %r19, 2;\n");
            ptx.push_str("$mw32_skip_prol1:\n\n");
        }

        ptx.push_str("$mw32_loop:\n");
        if stages == 3 {
            ptx.push_str("    add.u32 %r39, %r8, 32;\n");
            ptx.push_str(&format!("    setp.lt.u32 %p4, %r39, {};\n", k_end_reg));
            ptx.push_str("    @!%p4 bra $mw32_wait_all;\n");
            ptx.push_str("    cp.async.wait_group 1;\n");
            ptx.push_str("    bra $mw32_wait_done;\n");
            ptx.push_str("$mw32_wait_all:\n");
            ptx.push_str("    cp.async.wait_group 0;\n");
            ptx.push_str("$mw32_wait_done:\n");
        } else {
            ptx.push_str("    cp.async.wait_group 0;\n");
        }
        ptx.push_str("    bar.sync 0;\n");

        // Prefetch stage_w (k_pref) into the other buffer while we compute stage_r!
        ptx.push_str(&format!("    setp.lt.u32 %p2, %r18, {};\n", k_end_reg));
        ptx.push_str("    @!%p2 bra $mw32_skip_pref;\n");
        Self::emit_mw32_cp_async_stage(
            &mut ptx,
            "%r18",
            "%r19",
            bm,
            bn,
            num_threads,
            a_stage_bytes,
            stage_bytes,
        );
        ptx.push_str("    cp.async.commit_group;\n");
        ptx.push_str("    add.u32 %r18, %r18, 32;\n");
        ptx.push_str("$mw32_skip_pref:\n");

        ptx.push_str(&format!("    mul.lo.u32 %r20, %r17, {};\n", stage_bytes));
        ptx.push_str("    add.u32 %r60, %r16, %r20;\n");
        ptx.push_str(&format!("    add.u32 %r61, %r60, {};\n\n", a_stage_bytes));

        ptx.push_str("    and.b32 %r21, %r12, 15;\n");
        ptx.push_str("    shr.u32 %r22, %r12, 4;\n");

        // Load k_sub=0 and k_sub=1 fragments from stage_r into double-buffered registers
        for wm in 0..warp_m_tiles {
            ptx.push_str(&format!("    add.u32 %r23, %r13, {};\n", wm * 16));
            ptx.push_str("    add.u32 %r23, %r23, %r21;\n");
            ptx.push_str("    and.b32 %r24, %r23, 3;\n");
            ptx.push_str("    xor.b32 %r24, %r22, %r24;\n");
            ptx.push_str("    shl.b32 %r25, %r23, 6;\n");
            ptx.push_str("    shl.b32 %r24, %r24, 4;\n");
            ptx.push_str("    or.b32 %r25, %r25, %r24;\n");
            ptx.push_str("    add.u32 %r62, %r60, %r25;\n");
            let reg0 = wm * 4;
            let reg1 = 8 + wm * 4;
            ptx.push_str(&format!(
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a{}, %a{}, %a{}, %a{}}}, [%r62];\n",
                reg0, reg0 + 1, reg0 + 2, reg0 + 3
            ));
            ptx.push_str("    xor.b32 %r62, %r62, 32;\n");
            ptx.push_str(&format!(
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a{}, %a{}, %a{}, %a{}}}, [%r62];\n",
                reg1, reg1 + 1, reg1 + 2, reg1 + 3
            ));
        }

        let b_row_shift = if bn >= 128 { 8 } else { 7 };
        let b_k16_bytes: u32 = 16 << b_row_shift;
        for wn in 0..warp_n_tiles {
            ptx.push_str(&format!("    add.u32 %r26, %r14, {};\n", wn * 16));
            ptx.push_str("    shr.u32 %r27, %r26, 3;\n");
            ptx.push_str("    add.u32 %r27, %r27, %r22;\n");
            ptx.push_str("    and.b32 %r28, %r21, 7;\n");
            ptx.push_str("    xor.b32 %r27, %r27, %r28;\n");
            ptx.push_str(&format!("    shl.b32 %r29, %r21, {};\n", b_row_shift));
            ptx.push_str("    shl.b32 %r27, %r27, 4;\n");
            ptx.push_str("    or.b32 %r29, %r29, %r27;\n");
            ptx.push_str("    add.u32 %r63, %r61, %r29;\n");
            let b0 = wn * 4;
            let b1 = 16 + wn * 4;
            ptx.push_str(&format!(
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%b{}, %b{}, %b{}, %b{}}}, [%r63];\n",
                b0, b0 + 1, b0 + 2, b0 + 3
            ));
            ptx.push_str(&format!("    add.u32 %r63, %r63, {};\n", b_k16_bytes));
            ptx.push_str(&format!(
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%b{}, %b{}, %b{}, %b{}}}, [%r63];\n",
                b1, b1 + 1, b1 + 2, b1 + 3
            ));
        }

        // Compute k_sub=0 then k_sub=1 MMAs
        for k_sub in 0..2u32 {
            let a_base = k_sub * 8;
            let b_base = k_sub * 16;
            for wm in 0..warp_m_tiles {
                let a_off = a_base + wm * 4;
                for nh in 0..n_halves {
                    let b_off = b_base + nh * 2;
                    let c_off = (wm * n_halves + nh) * 4;
                    ptx.push_str(&format!(
                        "    mma.sync.aligned.m16n8k16.row.col.f32.{}.{}.f32 {{%c{}, %c{}, %c{}, %c{}}}, {{%a{}, %a{}, %a{}, %a{}}}, {{%b{}, %b{}}}, {{%c{}, %c{}, %c{}, %c{}}};\n",
                        mma_ty, mma_ty,
                        c_off, c_off + 1, c_off + 2, c_off + 3,
                        a_off, a_off + 1, a_off + 2, a_off + 3,
                        b_off, b_off + 1,
                        c_off, c_off + 1, c_off + 2, c_off + 3
                    ));
                }
            }
        }

        ptx.push_str("    add.u32 %r8, %r8, 32;\n");
        if stages == 3 {
            ptx.push_str("    add.u32 %r17, %r17, 1;\n");
            ptx.push_str("    setp.eq.u32 %p4, %r17, 3;\n");
            ptx.push_str("    @%p4 mov.u32 %r17, 0;\n");
            ptx.push_str("    add.u32 %r19, %r19, 1;\n");
            ptx.push_str("    setp.eq.u32 %p4, %r19, 3;\n");
            ptx.push_str("    @%p4 mov.u32 %r19, 0;\n");
        } else {
            ptx.push_str("    xor.b32 %r17, %r17, 1;\n");
            ptx.push_str("    xor.b32 %r19, %r19, 1;\n");
        }
        ptx.push_str(&format!("    setp.lt.u32 %p3, %r8, {};\n", k_end_reg));
        ptx.push_str("    @%p3 bra $mw32_loop;\n\n");

        ptx.push_str("$mw32_done:\n");
        if split_k <= 1 {
            let acc_regs: Vec<String> = (0..num_acc).map(|i| format!("%c{i}")).collect();
            Self::emit_activation(&mut ptx, &acc_regs, "%act_t", config.activation);
        }

        ptx.push_str("    shr.u32 %r30, %r12, 2;\n");
        ptx.push_str("    and.b32 %r31, %r12, 3;\n");
        ptx.push_str("    shl.b32 %r31, %r31, 1;\n");
        for wm in 0..warp_m_tiles {
            for nh in 0..n_halves {
                let c_off = (wm * n_halves + nh) * 4;
                ptx.push_str("    add.u32 %r32, %r4, %r13;\n");
                ptx.push_str(&format!("    add.u32 %r32, %r32, {};\n", wm * 16));
                ptx.push_str("    add.u32 %r32, %r32, %r30;\n");
                ptx.push_str("    add.u32 %r33, %r32, 8;\n");
                ptx.push_str("    add.u32 %r34, %r5, %r14;\n");
                ptx.push_str(&format!("    add.u32 %r34, %r34, {};\n", nh * 8));
                ptx.push_str("    add.u32 %r34, %r34, %r31;\n");

                ptx.push_str("    setp.lt.u32 %p4, %r34, %r2;\n");
                ptx.push_str("    setp.lt.u32 %p5, %r32, %r1;\n");
                ptx.push_str("    and.pred %p5, %p5, %p4;\n");
                ptx.push_str("    setp.lt.u32 %p6, %r33, %r1;\n");
                ptx.push_str("    and.pred %p6, %p6, %p4;\n");

                ptx.push_str("    mad.lo.u32 %r35, %r32, %r2, %r34;\n");
                ptx.push_str("    mul.wide.u32 %rd18, %r35, 4;\n");
                ptx.push_str("    add.u64 %rd18, %rd3, %rd18;\n");
                if split_k > 1 {
                    ptx.push_str(&format!(
                        "    @%p5 red.global.add.f32 [%rd18], %c{};\n",
                        c_off
                    ));
                    ptx.push_str(&format!(
                        "    @%p5 red.global.add.f32 [%rd18+4], %c{};\n",
                        c_off + 1
                    ));
                } else {
                    ptx.push_str(&format!(
                        "    @%p5 st.global.v2.f32 [%rd18], {{%c{}, %c{}}};\n",
                        c_off,
                        c_off + 1
                    ));
                }
                ptx.push_str("    mad.lo.u32 %r36, %r33, %r2, %r34;\n");
                ptx.push_str("    mul.wide.u32 %rd19, %r36, 4;\n");
                ptx.push_str("    add.u64 %rd19, %rd3, %rd19;\n");
                if split_k > 1 {
                    ptx.push_str(&format!(
                        "    @%p6 red.global.add.f32 [%rd19], %c{};\n",
                        c_off + 2
                    ));
                    ptx.push_str(&format!(
                        "    @%p6 red.global.add.f32 [%rd19+4], %c{};\n",
                        c_off + 3
                    ));
                } else {
                    ptx.push_str(&format!(
                        "    @%p6 st.global.v2.f32 [%rd19], {{%c{}, %c{}}};\n",
                        c_off + 2,
                        c_off + 3
                    ));
                }
            }
        }

        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");
        ptx
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_mw32_cp_async_stage(
        ptx: &mut String,
        k_reg: &str,
        stage_reg: &str,
        bm: u32,
        bn: u32,
        num_threads: u32,
        a_stage_bytes: u32,
        stage_bytes: u32,
    ) {
        ptx.push_str(&format!(
            "    mul.lo.u32 %r40, {}, {};\n",
            stage_reg, stage_bytes
        ));
        ptx.push_str("    add.u32 %r40, %r16, %r40;\n");

        let a_chunks = bm * 4;
        let a_iters = a_chunks / num_threads;
        for it in 0..a_iters {
            ptx.push_str(&format!("    add.u32 %r41, %r10, {};\n", it * num_threads));
            ptx.push_str("    shr.u32 %r42, %r41, 2;\n");
            ptx.push_str("    and.b32 %r43, %r41, 3;\n");
            ptx.push_str("    and.b32 %r44, %r42, 3;\n");
            ptx.push_str("    xor.b32 %r44, %r43, %r44;\n");
            ptx.push_str("    shl.b32 %r45, %r42, 6;\n");
            ptx.push_str("    shl.b32 %r44, %r44, 4;\n");
            ptx.push_str("    or.b32 %r45, %r45, %r44;\n");
            ptx.push_str("    add.u32 %r45, %r40, %r45;\n");

            ptx.push_str("    add.u32 %r46, %r4, %r42;\n");
            ptx.push_str("    shl.b32 %r47, %r43, 3;\n");
            ptx.push_str(&format!("    add.u32 %r47, {}, %r47;\n", k_reg));
            ptx.push_str("    mad.lo.u32 %r48, %r46, %r3, %r47;\n");
            ptx.push_str("    mul.wide.u32 %rd20, %r48, 2;\n");
            ptx.push_str("    add.u64 %rd20, %rd1, %rd20;\n");
            ptx.push_str("    setp.lt.u32 %p7, %r46, %r1;\n");
            ptx.push_str("    setp.lt.u32 %p8, %r47, %r3;\n");
            ptx.push_str("    and.pred %p7, %p7, %p8;\n");
            ptx.push_str("    selp.u32 %r58, 16, 0, %p7;\n");
            ptx.push_str("    cp.async.cg.shared.global [%r45], [%rd20], 16, %r58;\n");
        }

        let b_chunks = 32 * (bn / 8);
        let b_iters = b_chunks / num_threads;
        let b_row_shift = if bn >= 128 { 8 } else { 7 };
        let b_chunks_per_row_shift = if bn >= 128 { 4 } else { 3 };
        let b_chunks_mask = (bn / 8) - 1;
        for it in 0..b_iters {
            ptx.push_str(&format!("    add.u32 %r49, %r10, {};\n", it * num_threads));
            ptx.push_str(&format!(
                "    shr.u32 %r50, %r49, {};\n",
                b_chunks_per_row_shift
            ));
            ptx.push_str(&format!("    and.b32 %r51, %r49, {};\n", b_chunks_mask));
            ptx.push_str("    and.b32 %r52, %r50, 7;\n");
            ptx.push_str("    xor.b32 %r52, %r51, %r52;\n");
            ptx.push_str(&format!("    shl.b32 %r53, %r50, {};\n", b_row_shift));
            ptx.push_str("    shl.b32 %r52, %r52, 4;\n");
            ptx.push_str("    or.b32 %r53, %r53, %r52;\n");
            ptx.push_str(&format!("    add.u32 %r54, %r40, {};\n", a_stage_bytes));
            ptx.push_str("    add.u32 %r53, %r54, %r53;\n");

            ptx.push_str(&format!("    add.u32 %r55, {}, %r50;\n", k_reg));
            ptx.push_str("    shl.b32 %r56, %r51, 3;\n");
            ptx.push_str("    add.u32 %r56, %r5, %r56;\n");
            ptx.push_str("    mad.lo.u32 %r57, %r55, %r2, %r56;\n");
            ptx.push_str("    mul.wide.u32 %rd21, %r57, 2;\n");
            ptx.push_str("    add.u64 %rd21, %rd2, %rd21;\n");
            ptx.push_str("    setp.lt.u32 %p9, %r55, %r3;\n");
            ptx.push_str("    setp.lt.u32 %p10, %r56, %r2;\n");
            ptx.push_str("    and.pred %p9, %p9, %p10;\n");
            ptx.push_str("    selp.u32 %r59, 16, 0, %p9;\n");
            ptx.push_str("    cp.async.cg.shared.global [%r53], [%rd21], 16, %r59;\n");
        }
    }

    fn emit_cp_async_stage(ptx: &mut String, k_reg: &str, stage_reg: &str) {
        ptx.push_str(&format!("    shl.b32 %r21, {}, 9;\n", stage_reg));
        ptx.push_str("    add.u32 %r22, %r16, %r21;\n");
        ptx.push_str("    add.u32 %r22, %r22, %r15;\n");

        ptx.push_str("    add.u32 %r23, %r5, %r13;\n");
        ptx.push_str(&format!("    add.u32 %r24, {}, %r14;\n", k_reg));
        ptx.push_str("    mad.lo.u32 %r26, %r23, %r3, %r24;\n");
        ptx.push_str("    mul.wide.u32 %rd4, %r26, 2;\n");
        ptx.push_str("    add.u64 %rd5, %rd1, %rd4;\n");
        ptx.push_str("    cp.async.ca.shared.global [%r22], [%rd5], 16;\n");

        ptx.push_str("    add.u32 %r27, %r22, 1024;\n");
        ptx.push_str(&format!("    add.u32 %r28, {}, %r13;\n", k_reg));
        ptx.push_str("    add.u32 %r29, %r7, %r14;\n");
        ptx.push_str("    mad.lo.u32 %r30, %r28, %r2, %r29;\n");
        ptx.push_str("    mul.wide.u32 %rd6, %r30, 2;\n");
        ptx.push_str("    add.u64 %rd7, %rd2, %rd6;\n");
        ptx.push_str("    cp.async.ca.shared.global [%r27], [%rd7], 16;\n");
    }

    fn emit_sync_tensor_core_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        let mut ptx = String::with_capacity(4096);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_a,\n");
        ptx.push_str("    .param .u64 param_b,\n");
        ptx.push_str("    .param .u64 param_c,\n");
        ptx.push_str("    .param .u32 param_m,\n");
        ptx.push_str("    .param .u32 param_n,\n");
        ptx.push_str("    .param .u32 param_k\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 32, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .reg .b32 %a<8>;\n");
        ptx.push_str("    .reg .b32 %b<8>;\n");
        ptx.push_str("    .reg .f32 %c<8>;\n");
        ptx.push_str("    .reg .f32 %act_t;\n");
        ptx.push_str("    .reg .pred %p<8>;\n");
        ptx.push_str("    .reg .b32 %r<16>;\n");
        ptx.push_str("    .reg .b64 %rd<20>;\n");
        ptx.push_str("    .reg .f32 %f<16>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_a];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_b];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_c];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_m];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_n];\n");
        ptx.push_str("    ld.param.u32 %r3,  [param_k];\n\n");

        ptx.push_str("    mov.f32 %c0, 0f00000000;\n");
        ptx.push_str("    mov.f32 %c1, 0f00000000;\n");
        ptx.push_str("    mov.f32 %c2, 0f00000000;\n");
        ptx.push_str("    mov.f32 %c3, 0f00000000;\n");
        ptx.push_str("    mov.f32 %c4, 0f00000000;\n");
        ptx.push_str("    mov.f32 %c5, 0f00000000;\n");
        ptx.push_str("    mov.f32 %c6, 0f00000000;\n");
        ptx.push_str("    mov.f32 %c7, 0f00000000;\n\n");

        ptx.push_str("    mov.u32 %r4, %ctaid.y;\n");
        ptx.push_str("    shl.b32 %r5, %r4, 4;\n");
        ptx.push_str("    mov.u32 %r6, %ctaid.x;\n");
        ptx.push_str("    shl.b32 %r7, %r6, 4;\n\n");

        ptx.push_str("    mov.u32 %r8, 0;\n");
        ptx.push_str("$wmma_k_loop:\n");
        ptx.push_str("    setp.ge.u32 %p1, %r8, %r3;\n");
        ptx.push_str("    @%p1 bra $wmma_k_done;\n\n");

        ptx.push_str("    mad.lo.u32 %r9, %r5, %r3, %r8;\n");
        ptx.push_str("    mul.wide.u32 %rd4, %r9, 2;\n");
        ptx.push_str("    add.u64 %rd5, %rd1, %rd4;\n\n");

        ptx.push_str("    mad.lo.u32 %r10, %r8, %r2, %r7;\n");
        ptx.push_str("    mul.wide.u32 %rd6, %r10, 2;\n");
        ptx.push_str("    add.u64 %rd7, %rd2, %rd6;\n\n");

        ptx.push_str("    wmma.load.a.sync.aligned.row.m16n16k16.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%rd5], %r3;\n");
        ptx.push_str("    wmma.load.b.sync.aligned.row.m16n16k16.f16 {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, [%rd7], %r2;\n");
        ptx.push_str("    wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32 {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7};\n\n");

        ptx.push_str("    add.u32 %r8, %r8, 16;\n");
        ptx.push_str("    bra $wmma_k_loop;\n");
        ptx.push_str("$wmma_k_done:\n\n");

        let acc_regs: Vec<String> = (0..8).map(|i| format!("%c{i}")).collect();
        Self::emit_activation(&mut ptx, &acc_regs, "%act_t", config.activation);

        ptx.push_str("    mad.lo.u32 %r11, %r5, %r2, %r7;\n");
        ptx.push_str("    mul.wide.u32 %rd8, %r11, 4;\n");
        ptx.push_str("    add.u64 %rd9, %rd3, %rd8;\n");
        ptx.push_str("    wmma.store.d.sync.aligned.row.m16n16k16.f32 [%rd9], {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7}, %r2;\n\n");

        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");

        ptx
    }

    pub fn emit_tiled_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        self.emit_tiled_gemm_impl(kernel_name, config, false)
    }

    pub fn emit_batched_tiled_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        self.emit_tiled_gemm_impl(kernel_name, config, true)
    }

    fn emit_tiled_gemm_impl(
        &self,
        kernel_name: &str,
        config: &GemmConfig,
        batched: bool,
    ) -> String {
        let tile_dim = 16;
        let smem_elements = tile_dim * tile_dim;
        let smem_bytes_per_tile = smem_elements * 4;
        let total_smem_bytes = smem_bytes_per_tile * 2;

        let mut ptx = String::with_capacity(4096);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_a,\n");
        ptx.push_str("    .param .u64 param_b,\n");
        ptx.push_str("    .param .u64 param_c,\n");
        ptx.push_str("    .param .u32 param_m,\n");
        ptx.push_str("    .param .u32 param_n,\n");
        ptx.push_str("    .param .u32 param_k\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 16, 16, 1\n");
        ptx.push_str("{\n");

        ptx.push_str(&format!(
            "    .shared .align 16 .b8 smem[{}];\n\n",
            total_smem_bytes
        ));

        let is_f16 = config.a_dtype == DType::F16;
        ptx.push_str("    .reg .pred %p<16>;\n");
        if is_f16 {
            ptx.push_str("    .reg .b16  %h<4>;\n");
        }
        ptx.push_str("    .reg .b32  %r<48>;\n");
        ptx.push_str("    .reg .b64  %rd<48>;\n");
        ptx.push_str("    .reg .f32  %f<32>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_a];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_b];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_c];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_m];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_n];\n");
        ptx.push_str("    ld.param.u32 %r3,  [param_k];\n\n");

        if batched {
            ptx.push_str("    mov.u32 %r20, %ctaid.z;\n");
            ptx.push_str("    mul.wide.u32 %rd20, %r20, 8;\n");
            ptx.push_str("    add.u64 %rd21, %rd1, %rd20;\n");
            ptx.push_str("    ld.global.u64 %rd1, [%rd21];\n");
            ptx.push_str("    add.u64 %rd22, %rd2, %rd20;\n");
            ptx.push_str("    ld.global.u64 %rd2, [%rd22];\n");
            ptx.push_str("    add.u64 %rd23, %rd3, %rd20;\n");
            ptx.push_str("    ld.global.u64 %rd3, [%rd23];\n\n");
        }

        ptx.push_str("    mov.u32 %r4, %tid.x;\n");
        ptx.push_str("    mov.u32 %r5, %tid.y;\n");
        ptx.push_str("    mov.u32 %r6, %ctaid.x;\n");
        ptx.push_str("    mov.u32 %r7, %ctaid.y;\n\n");

        ptx.push_str(&format!("    mad.lo.s32 %r8, %r7, {}, %r5;\n", tile_dim));
        ptx.push_str(&format!("    mad.lo.s32 %r9, %r6, {}, %r4;\n\n", tile_dim));

        ptx.push_str("    mov.f32 %f0, 0.0;\n");
        ptx.push_str("    mov.u64 %rd4, smem;\n\n");

        ptx.push_str("    mov.u32 %r10, 0;\n");
        ptx.push_str("$k_tile_loop:\n");
        ptx.push_str("    setp.ge.u32 %p1, %r10, %r3;\n");
        ptx.push_str("    @%p1 bra $k_tile_done;\n\n");

        ptx.push_str("    add.s32 %r11, %r10, %r4;\n");
        ptx.push_str("    setp.lt.u32 %p2, %r8, %r1;\n");
        ptx.push_str("    setp.lt.u32 %p3, %r11, %r3;\n");
        ptx.push_str("    and.pred %p4, %p2, %p3;\n");
        ptx.push_str("    @!%p4 mov.f32 %f1, 0.0;\n");
        ptx.push_str("    @!%p4 bra $load_a_store_smem;\n");
        ptx.push_str("    mul.lo.u32 %r12, %r8, %r3;\n");
        ptx.push_str("    add.s32 %r12, %r12, %r11;\n");
        if is_f16 {
            ptx.push_str("    mul.wide.u32 %rd5, %r12, 2;\n");
            ptx.push_str("    add.u64 %rd6, %rd1, %rd5;\n");
            ptx.push_str("    ld.global.u16 %h0, [%rd6];\n");
            ptx.push_str("    cvt.f32.f16 %f1, %h0;\n");
        } else {
            ptx.push_str("    mul.wide.u32 %rd5, %r12, 4;\n");
            ptx.push_str("    add.u64 %rd6, %rd1, %rd5;\n");
            ptx.push_str("    ld.global.f32 %f1, [%rd6];\n");
        }
        ptx.push_str("$load_a_store_smem:\n");
        ptx.push_str(&format!("    mad.lo.s32 %r13, %r5, {}, %r4;\n", tile_dim));
        ptx.push_str("    mul.wide.u32 %rd7, %r13, 4;\n");
        ptx.push_str("    add.u64 %rd8, %rd4, %rd7;\n");
        ptx.push_str("    st.shared.f32 [%rd8], %f1;\n\n");

        ptx.push_str("    add.s32 %r14, %r10, %r5;\n");
        ptx.push_str("    setp.lt.u32 %p5, %r14, %r3;\n");
        ptx.push_str("    setp.lt.u32 %p6, %r9, %r2;\n");
        ptx.push_str("    and.pred %p7, %p5, %p6;\n");
        ptx.push_str("    @!%p7 mov.f32 %f2, 0.0;\n");
        ptx.push_str("    @!%p7 bra $load_b_store_smem;\n");
        ptx.push_str("    mul.lo.u32 %r15, %r14, %r2;\n");
        ptx.push_str("    add.s32 %r15, %r15, %r9;\n");
        if is_f16 {
            ptx.push_str("    mul.wide.u32 %rd9, %r15, 2;\n");
            ptx.push_str("    add.u64 %rd10, %rd2, %rd9;\n");
            ptx.push_str("    ld.global.u16 %h1, [%rd10];\n");
            ptx.push_str("    cvt.f32.f16 %f2, %h1;\n");
        } else {
            ptx.push_str("    mul.wide.u32 %rd9, %r15, 4;\n");
            ptx.push_str("    add.u64 %rd10, %rd2, %rd9;\n");
            ptx.push_str("    ld.global.f32 %f2, [%rd10];\n");
        }
        ptx.push_str("$load_b_store_smem:\n");
        ptx.push_str(&format!("    add.s32 %r16, %r13, {};\n", smem_elements));
        ptx.push_str("    mul.wide.u32 %rd11, %r16, 4;\n");
        ptx.push_str("    add.u64 %rd12, %rd4, %rd11;\n");
        ptx.push_str("    st.shared.f32 [%rd12], %f2;\n\n");

        ptx.push_str("    bar.sync 0;\n\n");

        ptx.push_str("    mov.u32 %r17, 0;\n");
        ptx.push_str("$inner_p_loop:\n");
        ptx.push_str(&format!("    setp.ge.u32 %p8, %r17, {};\n", tile_dim));
        ptx.push_str("    @%p8 bra $inner_p_done;\n");
        ptx.push_str(&format!("    mad.lo.s32 %r18, %r5, {}, %r17;\n", tile_dim));
        ptx.push_str("    mul.wide.u32 %rd13, %r18, 4;\n");
        ptx.push_str("    add.u64 %rd14, %rd4, %rd13;\n");
        ptx.push_str("    ld.shared.f32 %f3, [%rd14];\n");
        ptx.push_str(&format!("    mad.lo.s32 %r19, %r17, {}, %r4;\n", tile_dim));
        ptx.push_str(&format!("    add.s32 %r19, %r19, {};\n", smem_elements));
        ptx.push_str("    mul.wide.u32 %rd15, %r19, 4;\n");
        ptx.push_str("    add.u64 %rd16, %rd4, %rd15;\n");
        ptx.push_str("    ld.shared.f32 %f4, [%rd16];\n");
        ptx.push_str("    fma.rn.f32 %f0, %f3, %f4, %f0;\n");
        ptx.push_str("    add.s32 %r17, %r17, 1;\n");
        ptx.push_str("    bra $inner_p_loop;\n");
        ptx.push_str("$inner_p_done:\n\n");

        ptx.push_str("    bar.sync 0;\n");
        ptx.push_str(&format!("    add.s32 %r10, %r10, {};\n", tile_dim));
        ptx.push_str("    bra $k_tile_loop;\n");
        ptx.push_str("$k_tile_done:\n\n");

        Self::emit_activation(&mut ptx, &["%f0".to_string()], "%f5", config.activation);
        ptx.push('\n');

        ptx.push_str("    setp.lt.u32 %p9, %r8, %r1;\n");
        ptx.push_str("    setp.lt.u32 %p10, %r9, %r2;\n");
        ptx.push_str("    and.pred %p11, %p9, %p10;\n");
        ptx.push_str("    @!%p11 bra $exit;\n");
        ptx.push_str("    mul.lo.u32 %r20, %r8, %r2;\n");
        ptx.push_str("    add.s32 %r20, %r20, %r9;\n");
        ptx.push_str("    mul.wide.u32 %rd17, %r20, 4;\n");
        ptx.push_str("    add.u64 %rd18, %rd3, %rd17;\n");
        ptx.push_str("    st.global.f32 [%rd18], %f0;\n\n");

        ptx.push_str("$exit:\n");
        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");

        ptx
    }

    /// Warp-coalesced GEMV / skinny-M decode kernel (`M = 1..8`) for arbitrary `(M, N, K)`.
    /// Grid: `(ceil_div(N, 128), M, 1)`, Block: `(128, 1, 1)`.
    pub fn emit_gemv_decode(&self, kernel_name: &str, config: &GemmConfig) -> String {
        let is_f16 = config.a_dtype == DType::F16;
        let elem_bytes = if is_f16 { 2 } else { 4 };
        let bn = if config.num_threads == 64 {
            64u32
        } else {
            128u32
        };
        let bn_shift = if bn == 64 { 6 } else { 7 };

        let mut ptx = String::with_capacity(2048);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_a,\n");
        ptx.push_str("    .param .u64 param_b,\n");
        ptx.push_str("    .param .u64 param_c,\n");
        ptx.push_str("    .param .u32 param_m,\n");
        ptx.push_str("    .param .u32 param_n,\n");
        ptx.push_str("    .param .u32 param_k\n");
        ptx.push_str(")\n");
        ptx.push_str(&format!(".maxntid {}, 1, 1\n", bn));
        ptx.push_str("{\n");
        ptx.push_str("    .reg .pred %p<5>;\n");
        if is_f16 {
            ptx.push_str("    .reg .b16 %h<4>;\n");
        }
        ptx.push_str("    .reg .b32 %r<18>;\n");
        ptx.push_str("    .reg .b64 %rd<20>;\n");
        ptx.push_str("    .reg .f32 %f<16>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_a];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_b];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_c];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_m];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_n];\n");
        ptx.push_str("    ld.param.u32 %r3,  [param_k];\n\n");

        // row = ctaid.y, col = ctaid.x * bn + tid.x
        ptx.push_str("    mov.u32 %r4, %ctaid.y;\n");
        ptx.push_str("    mov.u32 %r5, %ctaid.x;\n");
        ptx.push_str(&format!("    shl.b32 %r5, %r5, {};\n", bn_shift));
        ptx.push_str("    mov.u32 %r6, %tid.x;\n");
        ptx.push_str("    add.u32 %r5, %r5, %r6;\n");
        ptx.push_str("    setp.ge.u32 %p1, %r4, %r1;\n");
        ptx.push_str("    setp.ge.u32 %p2, %r5, %r2;\n");
        ptx.push_str("    or.pred %p1, %p1, %p2;\n");
        ptx.push_str("    @%p1 bra $gemv_exit;\n\n");

        // Base pointers: A[row, 0], B[0, col], step_b = n * elem_bytes
        ptx.push_str("    mul.lo.u32 %r7, %r4, %r3;\n");
        ptx.push_str(&format!("    mul.wide.u32 %rd4, %r7, {};\n", elem_bytes));
        ptx.push_str("    add.u64 %rd4, %rd1, %rd4;\n");
        ptx.push_str(&format!("    mul.wide.u32 %rd5, %r5, {};\n", elem_bytes));
        ptx.push_str("    add.u64 %rd5, %rd2, %rd5;\n");
        ptx.push_str(&format!("    mul.wide.u32 %rd6, %r2, {};\n", elem_bytes));

        ptx.push_str("    mov.f32 %f0, 0f00000000;\n");
        ptx.push_str("    mov.f32 %f10, 0f00000000;\n");
        ptx.push_str("    mov.f32 %f11, 0f00000000;\n");
        ptx.push_str("    mov.f32 %f12, 0f00000000;\n");
        ptx.push_str("    mov.u32 %r8, 0;\n");
        ptx.push_str("    add.u64 %rd8, %rd6, %rd6;\n"); // 2 * step_b
        ptx.push_str("    add.u64 %rd9, %rd8, %rd6;\n"); // 3 * step_b
        ptx.push_str("    shl.b64 %rd10, %rd6, 2;\n"); // 4 * step_b
        if is_f16 {
            ptx.push_str("    and.b64 %rd14, %rd4, 7;\n");
            ptx.push_str("    setp.eq.u64 %p4, %rd14, 0;\n");
            ptx.push_str("    @%p4 bra $gemv_loop4_vec;\n");
        }

        // 4x K-unrolled loop with independent accumulators for ILP
        ptx.push_str("$gemv_loop4:\n");
        ptx.push_str("    add.u32 %r10, %r8, 4;\n");
        ptx.push_str("    setp.gt.u32 %p3, %r10, %r3;\n");
        ptx.push_str("    @%p3 bra $gemv_tail;\n");

        if is_f16 {
            ptx.push_str("    ld.global.nc.u16 %h0, [%rd4];\n");
            ptx.push_str("    ld.global.nc.u16 %h1, [%rd4+2];\n");
            ptx.push_str("    ld.global.nc.u16 %h2, [%rd4+4];\n");
            ptx.push_str("    ld.global.nc.u16 %h3, [%rd4+6];\n");
            ptx.push_str("    cvt.f32.f16 %f1, %h0;\n");
            ptx.push_str("    cvt.f32.f16 %f2, %h1;\n");
            ptx.push_str("    cvt.f32.f16 %f3, %h2;\n");
            ptx.push_str("    cvt.f32.f16 %f4, %h3;\n");

            ptx.push_str("    ld.global.nc.u16 %h0, [%rd5];\n");
            ptx.push_str("    add.u64 %rd11, %rd5, %rd6;\n");
            ptx.push_str("    ld.global.nc.u16 %h1, [%rd11];\n");
            ptx.push_str("    add.u64 %rd12, %rd5, %rd8;\n");
            ptx.push_str("    ld.global.nc.u16 %h2, [%rd12];\n");
            ptx.push_str("    add.u64 %rd13, %rd5, %rd9;\n");
            ptx.push_str("    ld.global.nc.u16 %h3, [%rd13];\n");
            ptx.push_str("    cvt.f32.f16 %f5, %h0;\n");
            ptx.push_str("    cvt.f32.f16 %f6, %h1;\n");
            ptx.push_str("    cvt.f32.f16 %f7, %h2;\n");
            ptx.push_str("    cvt.f32.f16 %f8, %h3;\n");
        } else {
            ptx.push_str("    ld.global.nc.f32 %f1, [%rd4];\n");
            ptx.push_str("    ld.global.nc.f32 %f2, [%rd4+4];\n");
            ptx.push_str("    ld.global.nc.f32 %f3, [%rd4+8];\n");
            ptx.push_str("    ld.global.nc.f32 %f4, [%rd4+12];\n");
            ptx.push_str("    ld.global.nc.f32 %f5, [%rd5];\n");
            ptx.push_str("    add.u64 %rd11, %rd5, %rd6;\n");
            ptx.push_str("    ld.global.nc.f32 %f6, [%rd11];\n");
            ptx.push_str("    add.u64 %rd12, %rd5, %rd8;\n");
            ptx.push_str("    ld.global.nc.f32 %f7, [%rd12];\n");
            ptx.push_str("    add.u64 %rd13, %rd5, %rd9;\n");
            ptx.push_str("    ld.global.nc.f32 %f8, [%rd13];\n");
        }
        ptx.push_str("    fma.rn.f32 %f0,  %f1, %f5, %f0;\n");
        ptx.push_str("    fma.rn.f32 %f10, %f2, %f6, %f10;\n");
        ptx.push_str("    fma.rn.f32 %f11, %f3, %f7, %f11;\n");
        ptx.push_str("    fma.rn.f32 %f12, %f4, %f8, %f12;\n");
        ptx.push_str(&format!("    add.u64 %rd4, %rd4, {};\n", elem_bytes * 4));
        ptx.push_str("    add.u64 %rd5, %rd5, %rd10;\n");
        ptx.push_str("    mov.u32 %r8, %r10;\n");
        ptx.push_str("    bra $gemv_loop4;\n\n");

        if is_f16 {
            ptx.push_str("$gemv_loop4_vec:\n");
            ptx.push_str("    add.u32 %r10, %r8, 4;\n");
            ptx.push_str("    setp.gt.u32 %p3, %r10, %r3;\n");
            ptx.push_str("    @%p3 bra $gemv_tail;\n");
            ptx.push_str("    ld.global.nc.v2.u32 {%r16, %r17}, [%rd4];\n");
            ptx.push_str("    mov.b32 {%h0, %h1}, %r16;\n");
            ptx.push_str("    mov.b32 {%h2, %h3}, %r17;\n");
            ptx.push_str("    cvt.f32.f16 %f1, %h0;\n");
            ptx.push_str("    cvt.f32.f16 %f2, %h1;\n");
            ptx.push_str("    cvt.f32.f16 %f3, %h2;\n");
            ptx.push_str("    cvt.f32.f16 %f4, %h3;\n");

            ptx.push_str("    ld.global.nc.u16 %h0, [%rd5];\n");
            ptx.push_str("    add.u64 %rd11, %rd5, %rd6;\n");
            ptx.push_str("    ld.global.nc.u16 %h1, [%rd11];\n");
            ptx.push_str("    add.u64 %rd12, %rd5, %rd8;\n");
            ptx.push_str("    ld.global.nc.u16 %h2, [%rd12];\n");
            ptx.push_str("    add.u64 %rd13, %rd5, %rd9;\n");
            ptx.push_str("    ld.global.nc.u16 %h3, [%rd13];\n");
            ptx.push_str("    cvt.f32.f16 %f5, %h0;\n");
            ptx.push_str("    cvt.f32.f16 %f6, %h1;\n");
            ptx.push_str("    cvt.f32.f16 %f7, %h2;\n");
            ptx.push_str("    cvt.f32.f16 %f8, %h3;\n");
            ptx.push_str("    fma.rn.f32 %f0,  %f1, %f5, %f0;\n");
            ptx.push_str("    fma.rn.f32 %f10, %f2, %f6, %f10;\n");
            ptx.push_str("    fma.rn.f32 %f11, %f3, %f7, %f11;\n");
            ptx.push_str("    fma.rn.f32 %f12, %f4, %f8, %f12;\n");
            ptx.push_str("    add.u64 %rd4, %rd4, 8;\n");
            ptx.push_str("    add.u64 %rd5, %rd5, %rd10;\n");
            ptx.push_str("    mov.u32 %r8, %r10;\n");
            ptx.push_str("    bra $gemv_loop4_vec;\n\n");
        }

        ptx.push_str("$gemv_tail:\n");
        ptx.push_str("    setp.ge.u32 %p3, %r8, %r3;\n");
        ptx.push_str("    @%p3 bra $gemv_done;\n");

        if is_f16 {
            ptx.push_str("    ld.global.u16 %h0, [%rd4];\n");
            ptx.push_str("    cvt.f32.f16 %f1, %h0;\n");
            ptx.push_str("    ld.global.u16 %h1, [%rd5];\n");
            ptx.push_str("    cvt.f32.f16 %f2, %h1;\n");
        } else {
            ptx.push_str("    ld.global.f32 %f1, [%rd4];\n");
            ptx.push_str("    ld.global.f32 %f2, [%rd5];\n");
        }
        ptx.push_str("    fma.rn.f32 %f0, %f1, %f2, %f0;\n");
        ptx.push_str(&format!("    add.u64 %rd4, %rd4, {};\n", elem_bytes));
        ptx.push_str("    add.u64 %rd5, %rd5, %rd6;\n");
        ptx.push_str("    add.u32 %r8, %r8, 1;\n");
        ptx.push_str("    bra $gemv_tail;\n");
        ptx.push_str("$gemv_done:\n");
        ptx.push_str("    add.f32 %f0, %f0, %f10;\n");
        ptx.push_str("    add.f32 %f11, %f11, %f12;\n");
        ptx.push_str("    add.f32 %f0, %f0, %f11;\n\n");

        Self::emit_activation(&mut ptx, &["%f0".to_string()], "%f3", config.activation);
        ptx.push_str("    mad.lo.u32 %r9, %r4, %r2, %r5;\n");
        ptx.push_str("    mul.wide.u32 %rd7, %r9, 4;\n");
        ptx.push_str("    add.u64 %rd7, %rd3, %rd7;\n");
        ptx.push_str("    st.global.f32 [%rd7], %f0;\n");
        ptx.push_str("$gemv_exit:\n");
        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");

        ptx
    }

    /// Vectorized 2-column-per-thread FP16 decode GEMV (`ld.global.nc.v4.u32` for A, `ld.global.nc.u32` for B).
    /// Requires `n % 2 == 0`, `k % 8 == 0`, and 16-byte aligned `a_ptr` (falls back if unaligned).
    /// Grid: `(ceil_div(n, 64), m, 1)`, Block: `(32, 1, 1)`.
    pub fn emit_gemv_decode_v2(&self, kernel_name: &str, config: &GemmConfig) -> String {
        let mut ptx = String::with_capacity(4096);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_a,\n");
        ptx.push_str("    .param .u64 param_b,\n");
        ptx.push_str("    .param .u64 param_c,\n");
        ptx.push_str("    .param .u32 param_m,\n");
        ptx.push_str("    .param .u32 param_n,\n");
        ptx.push_str("    .param .u32 param_k\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 32, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .reg .pred %p<4>;\n");
        ptx.push_str("    .reg .b16 %h<16>;\n");
        ptx.push_str("    .reg .b32 %r<24>;\n");
        ptx.push_str("    .reg .b64 %rd<16>;\n");
        ptx.push_str("    .reg .f32 %f<36>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_a];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_b];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_c];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_m];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_n];\n");
        ptx.push_str("    ld.param.u32 %r3,  [param_k];\n\n");

        // row = ctaid.y, col = (ctaid.x * 32 + tid.x) * 2
        ptx.push_str("    mov.u32 %r4, %ctaid.y;\n");
        ptx.push_str("    mov.u32 %r5, %ctaid.x;\n");
        ptx.push_str("    shl.b32 %r5, %r5, 5;\n");
        ptx.push_str("    mov.u32 %r6, %tid.x;\n");
        ptx.push_str("    add.u32 %r5, %r5, %r6;\n");
        ptx.push_str("    shl.b32 %r5, %r5, 1;\n");
        ptx.push_str("    setp.ge.u32 %p1, %r4, %r1;\n");
        ptx.push_str("    setp.ge.u32 %p2, %r5, %r2;\n");
        ptx.push_str("    or.pred %p1, %p1, %p2;\n");
        ptx.push_str("    @%p1 bra $gv2_exit;\n\n");

        ptx.push_str("    mul.lo.u32 %r7, %r4, %r3;\n");
        ptx.push_str("    mul.wide.u32 %rd4, %r7, 2;\n");
        ptx.push_str("    add.u64 %rd4, %rd1, %rd4;\n");
        ptx.push_str("    mul.wide.u32 %rd5, %r5, 2;\n");
        ptx.push_str("    add.u64 %rd5, %rd2, %rd5;\n");
        ptx.push_str("    mul.wide.u32 %rd6, %r2, 2;\n"); // step_b = n * 2 bytes
        ptx.push_str("    shl.b64 %rd8, %rd6, 3;\n"); // 8 * step_b

        // Two accumulators per column (4 pairs -> %f0,%f1 and %f2,%f3) for ILP
        for i in 0..8 {
            ptx.push_str(&format!("    mov.f32 %f{}, 0f00000000;\n", i));
        }
        ptx.push_str("    mov.u32 %r8, 0;\n\n");

        ptx.push_str("$gv2_loop8:\n");
        ptx.push_str("    add.u32 %r10, %r8, 8;\n");
        ptx.push_str("    setp.gt.u32 %p3, %r10, %r3;\n");
        ptx.push_str("    @%p3 bra $gv2_done;\n");

        // Load 8 f16s from A in ONE 128-bit read-only cache instruction!
        ptx.push_str("    ld.global.nc.v4.u32 {%r12, %r13, %r14, %r15}, [%rd4];\n");
        for i in 0..4u32 {
            let r = 12 + i;
            let h0 = i * 2;
            let h1 = h0 + 1;
            let fa0 = 8 + h0;
            let fa1 = 8 + h1;
            ptx.push_str(&format!("    mov.b32 {{%h{}, %h{}}}, %r{};\n", h0, h1, r));
            ptx.push_str(&format!("    cvt.f32.f16 %f{}, %h{};\n", fa0, h0));
            ptx.push_str(&format!("    cvt.f32.f16 %f{}, %h{};\n", fa1, h1));
        }

        // Load 8 rows x 2 cols of B using 32-bit ld.global.nc.u32
        ptx.push_str("    mov.u64 %rd9, %rd5;\n");
        for k_it in 0..8u32 {
            let fa = 8 + k_it;
            let acc_l = (k_it & 1) * 2;
            let acc_r = acc_l + 1;
            ptx.push_str("    ld.global.nc.u32 %r16, [%rd9];\n");
            ptx.push_str("    mov.b32 {%h8, %h9}, %r16;\n");
            ptx.push_str("    cvt.f32.f16 %f20, %h8;\n");
            ptx.push_str("    cvt.f32.f16 %f21, %h9;\n");
            ptx.push_str(&format!(
                "    fma.rn.f32 %f{}, %f{}, %f20, %f{};\n",
                acc_l, fa, acc_l
            ));
            ptx.push_str(&format!(
                "    fma.rn.f32 %f{}, %f{}, %f21, %f{};\n",
                acc_r, fa, acc_r
            ));
            if k_it < 7 {
                ptx.push_str("    add.u64 %rd9, %rd9, %rd6;\n");
            }
        }

        ptx.push_str("    add.u64 %rd4, %rd4, 16;\n");
        ptx.push_str("    add.u64 %rd5, %rd5, %rd8;\n");
        ptx.push_str("    mov.u32 %r8, %r10;\n");
        ptx.push_str("    bra $gv2_loop8;\n\n");

        ptx.push_str("$gv2_done:\n");
        ptx.push_str("    add.f32 %f0, %f0, %f2;\n");
        ptx.push_str("    add.f32 %f1, %f1, %f3;\n");
        Self::emit_activation(
            &mut ptx,
            &["%f0".to_string(), "%f1".to_string()],
            "%f22",
            config.activation,
        );
        ptx.push_str("    mad.lo.u32 %r9, %r4, %r2, %r5;\n");
        ptx.push_str("    mul.wide.u32 %rd7, %r9, 4;\n");
        ptx.push_str("    add.u64 %rd7, %rd3, %rd7;\n");
        ptx.push_str("    st.global.v2.f32 [%rd7], {%f0, %f1};\n");
        ptx.push_str("$gv2_exit:\n");
        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");
        ptx
    }

    /// W4A16 (INT4 weight-only, group-wise FP16 scales, zero-point 8) decode GEMV.
    /// `A` is `f16[M, K]`, `B_q` is `u32[K/8, N]` (8 packed 4-bit nibbles per u32 along K),
    /// `scales` is `f16[K/group_size, N]`, `C` is `f32[M, N]`.
    /// Requires `k % group_size == 0` and `group_size % 8 == 0` (e.g. `group_size = 128`).
    /// Grid: `(ceil_div(n, 64), m, 1)`, Block: `(64, 1, 1)`.
    pub fn emit_gemv_w4a16(&self, kernel_name: &str, group_size: usize) -> String {
        let gs = group_size.max(8) as u32;
        let mut ptx = String::with_capacity(4096);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_a,\n");
        ptx.push_str("    .param .u64 param_bq,\n");
        ptx.push_str("    .param .u64 param_scales,\n");
        ptx.push_str("    .param .u64 param_c,\n");
        ptx.push_str("    .param .u32 param_m,\n");
        ptx.push_str("    .param .u32 param_n,\n");
        ptx.push_str("    .param .u32 param_k\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 64, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .reg .pred %p<4>;\n");
        ptx.push_str("    .reg .b16 %h<10>;\n");
        ptx.push_str("    .reg .b32 %r<24>;\n");
        ptx.push_str("    .reg .b64 %rd<16>;\n");
        ptx.push_str("    .reg .f32 %f<28>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_a];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_bq];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_scales];\n");
        ptx.push_str("    ld.param.u64 %rd4, [param_c];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_m];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_n];\n");
        ptx.push_str("    ld.param.u32 %r3,  [param_k];\n\n");

        ptx.push_str("    mov.u32 %r4, %ctaid.y;\n");
        ptx.push_str("    mov.u32 %r5, %ctaid.x;\n");
        ptx.push_str("    shl.b32 %r5, %r5, 6;\n");
        ptx.push_str("    mov.u32 %r6, %tid.x;\n");
        ptx.push_str("    add.u32 %r5, %r5, %r6;\n");
        ptx.push_str("    setp.ge.u32 %p1, %r4, %r1;\n");
        ptx.push_str("    setp.ge.u32 %p2, %r5, %r2;\n");
        ptx.push_str("    or.pred %p1, %p1, %p2;\n");
        ptx.push_str("    @%p1 bra $w4_exit;\n\n");

        ptx.push_str("    mul.lo.u32 %r7, %r4, %r3;\n");
        ptx.push_str("    mul.wide.u32 %rd5, %r7, 2;\n");
        ptx.push_str("    add.u64 %rd5, %rd1, %rd5;\n"); // A[row, 0]
        ptx.push_str("    mul.wide.u32 %rd6, %r5, 4;\n");
        ptx.push_str("    add.u64 %rd6, %rd2, %rd6;\n"); // B_q[0, col]
        ptx.push_str("    mul.wide.u32 %rd7, %r5, 2;\n");
        ptx.push_str("    add.u64 %rd7, %rd3, %rd7;\n"); // scales[0, col]
        ptx.push_str("    mul.wide.u32 %rd8, %r2, 4;\n"); // stride_bq = N * 4 bytes
        ptx.push_str("    mul.wide.u32 %rd9, %r2, 2;\n"); // stride_scales = N * 2 bytes

        ptx.push_str("    mov.f32 %f0, 0f00000000;\n");
        ptx.push_str("    mov.u32 %r8, 0;\n\n"); // k = 0

        ptx.push_str("$w4_grp_loop:\n");
        ptx.push_str("    setp.ge.u32 %p3, %r8, %r3;\n");
        ptx.push_str("    @%p3 bra $w4_done;\n");

        ptx.push_str("    ld.global.nc.u16 %h8, [%rd7];\n");
        ptx.push_str("    cvt.f32.f16 %f26, %h8;\n"); // scale
        ptx.push_str("    add.u64 %rd7, %rd7, %rd9;\n");
        ptx.push_str("    mov.f32 %f24, 0f00000000;\n");
        ptx.push_str("    mov.f32 %f25, 0f00000000;\n");
        ptx.push_str("    mov.u32 %r9, 0;\n");

        ptx.push_str("$w4_k_loop:\n");
        ptx.push_str(&format!("    setp.ge.u32 %p3, %r9, {};\n", gs));
        ptx.push_str("    @%p3 bra $w4_grp_end;\n");

        ptx.push_str("    ld.global.nc.v4.u32 {%r12, %r13, %r14, %r15}, [%rd5];\n");
        ptx.push_str("    ld.global.nc.u32 %r16, [%rd6];\n");
        for i in 0..4u32 {
            let r = 12 + i;
            let h0 = i * 2;
            let h1 = h0 + 1;
            ptx.push_str(&format!("    mov.b32 {{%h{}, %h{}}}, %r{};\n", h0, h1, r));
            ptx.push_str(&format!("    cvt.f32.f16 %f{}, %h{};\n", 1 + h0, h0));
            ptx.push_str(&format!("    cvt.f32.f16 %f{}, %h{};\n", 1 + h1, h1));
        }
        for i in 0..8u32 {
            let fa = 1 + i;
            let acc = if (i & 1) == 0 { "%f24" } else { "%f25" };
            if i == 0 {
                ptx.push_str("    and.b32 %r17, %r16, 15;\n");
            } else {
                ptx.push_str(&format!("    shr.u32 %r17, %r16, {};\n", i * 4));
                ptx.push_str("    and.b32 %r17, %r17, 15;\n");
            }
            ptx.push_str("    cvt.rn.f32.u32 %f20, %r17;\n");
            ptx.push_str("    sub.f32 %f20, %f20, 0f41000000;\n"); // q - 8.0
            ptx.push_str(&format!("    fma.rn.f32 {acc}, %f{fa}, %f20, {acc};\n"));
        }

        ptx.push_str("    add.u64 %rd5, %rd5, 16;\n");
        ptx.push_str("    add.u64 %rd6, %rd6, %rd8;\n");
        ptx.push_str("    add.u32 %r9, %r9, 8;\n");
        ptx.push_str("    bra $w4_k_loop;\n\n");

        ptx.push_str("$w4_grp_end:\n");
        ptx.push_str("    add.f32 %f24, %f24, %f25;\n");
        ptx.push_str("    fma.rn.f32 %f0, %f24, %f26, %f0;\n");
        ptx.push_str(&format!("    add.u32 %r8, %r8, {};\n", gs));
        ptx.push_str("    bra $w4_grp_loop;\n\n");

        ptx.push_str("$w4_done:\n");
        ptx.push_str("    mad.lo.u32 %r10, %r4, %r2, %r5;\n");
        ptx.push_str("    mul.wide.u32 %rd10, %r10, 4;\n");
        ptx.push_str("    add.u64 %rd10, %rd4, %rd10;\n");
        ptx.push_str("    st.global.f32 [%rd10], %f0;\n");
        ptx.push_str("$w4_exit:\n");
        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");
        ptx
    }

    /// Warp-per-output-row coalesced BF16 Linear/GEMV:
    /// `y[n] = (residual ? y[n] : 0) + (bias ? bias[n] : 0) + sum_k x[k] * W[n, k]`
    /// where `x` is `f32[K]`, `W` is `bf16[N, K]`, `y` is `f32[N]`.
    /// Grid: `(ceil_div(N, 4), 1, 1)`, Block: `(128, 1, 1)`.
    pub fn emit_linear_bf16_f32(
        &self,
        kernel_name: &str,
        has_bias: bool,
        add_residual: bool,
    ) -> String {
        let mut ptx = String::with_capacity(2048);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_x,\n");
        ptx.push_str("    .param .u64 param_w,\n");
        ptx.push_str("    .param .u64 param_y,\n");
        if has_bias {
            ptx.push_str("    .param .u64 param_bias,\n");
        }
        ptx.push_str("    .param .u32 param_n,\n");
        ptx.push_str("    .param .u32 param_k\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 128, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .reg .pred %p<4>;\n");
        ptx.push_str("    .reg .b16 %h<2>;\n");
        ptx.push_str("    .reg .b32 %r<16>;\n");
        ptx.push_str("    .reg .b64 %rd<16>;\n");
        ptx.push_str("    .reg .f32 %f<10>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_x];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_w];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_y];\n");
        if has_bias {
            ptx.push_str("    ld.param.u64 %rd4, [param_bias];\n");
        }
        ptx.push_str("    ld.param.u32 %r1, [param_n];\n");
        ptx.push_str("    ld.param.u32 %r2, [param_k];\n\n");

        ptx.push_str("    mov.u32 %r3, %tid.x;\n");
        ptx.push_str("    shr.u32 %r4, %r3, 5;\n"); // warp_id (0..3)
        ptx.push_str("    and.b32 %r5, %r3, 31;\n"); // lane (0..31)
        ptx.push_str("    mov.u32 %r6, %ctaid.x;\n");
        ptx.push_str("    shl.b32 %r6, %r6, 2;\n");
        ptx.push_str("    add.u32 %r6, %r6, %r4;\n"); // n_idx
        ptx.push_str("    setp.ge.u32 %p1, %r6, %r1;\n");
        ptx.push_str("    @%p1 bra $lbf16_exit;\n\n");

        // W_row_base = W + n_idx * K * 2
        ptx.push_str("    mul.wide.u32 %rd5, %r6, %r2;\n");
        ptx.push_str("    shl.b64 %rd5, %rd5, 1;\n");
        ptx.push_str("    add.u64 %rd5, %rd2, %rd5;\n");

        ptx.push_str("    mov.f32 %f0, 0f00000000;\n");
        ptx.push_str("    mov.u32 %r7, %r5;\n"); // k = lane
        ptx.push_str("$lbf16_loop:\n");
        ptx.push_str("    setp.ge.u32 %p2, %r7, %r2;\n");
        ptx.push_str("    @%p2 bra $lbf16_reduce;\n");
        ptx.push_str("    mul.wide.u32 %rd6, %r7, 4;\n");
        ptx.push_str("    add.u64 %rd6, %rd1, %rd6;\n");
        ptx.push_str("    ld.global.f32 %f1, [%rd6];\n");
        ptx.push_str("    mul.wide.u32 %rd7, %r7, 2;\n");
        ptx.push_str("    add.u64 %rd7, %rd5, %rd7;\n");
        ptx.push_str("    ld.global.u16 %h0, [%rd7];\n");
        ptx.push_str("    cvt.u32.u16 %r8, %h0;\n");
        ptx.push_str("    shl.b32 %r8, %r8, 16;\n");
        ptx.push_str("    mov.b32 %f2, %r8;\n");
        ptx.push_str("    fma.rn.f32 %f0, %f1, %f2, %f0;\n");
        ptx.push_str("    add.u32 %r7, %r7, 32;\n");
        ptx.push_str("    bra $lbf16_loop;\n\n");

        ptx.push_str("$lbf16_reduce:\n");
        for mask in [16u32, 8, 4, 2, 1] {
            ptx.push_str(&format!(
                "    shfl.sync.bfly.b32 %f3, %f0, {}, 0x1f, 0xffffffff;\n",
                mask
            ));
            ptx.push_str("    add.f32 %f0, %f0, %f3;\n");
        }

        ptx.push_str("    setp.ne.u32 %p3, %r5, 0;\n");
        ptx.push_str("    @%p3 bra $lbf16_exit;\n");
        ptx.push_str("    mul.wide.u32 %rd8, %r6, 4;\n");
        ptx.push_str("    add.u64 %rd9, %rd3, %rd8;\n");
        if has_bias {
            ptx.push_str("    add.u64 %rd10, %rd4, %rd8;\n");
            ptx.push_str("    ld.global.f32 %f4, [%rd10];\n");
            ptx.push_str("    add.f32 %f0, %f0, %f4;\n");
        }
        if add_residual {
            ptx.push_str("    ld.global.f32 %f5, [%rd9];\n");
            ptx.push_str("    add.f32 %f0, %f0, %f5;\n");
        }
        ptx.push_str("    st.global.f32 [%rd9], %f0;\n");
        ptx.push_str("$lbf16_exit:\n");
        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");

        ptx
    }

    pub fn emit_rmsnorm(&self, kernel_name: &str, config: &RMSNormConfig) -> String {
        let mut ptx = String::with_capacity(2048);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_input,\n");
        ptx.push_str("    .param .u64 param_weight,\n");
        ptx.push_str("    .param .u64 param_output,\n");
        ptx.push_str("    .param .u32 param_hidden_dim\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 256, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .shared .align 4 .f32 smem_sum[256];\n");
        ptx.push_str("    .reg .pred %p<8>;\n");
        ptx.push_str("    .reg .b32 %r<16>;\n");
        ptx.push_str("    .reg .b64 %rd<16>;\n");
        ptx.push_str("    .reg .f32 %f<16>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_input];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_weight];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_output];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_hidden_dim];\n\n");

        ptx.push_str("    mov.u32 %r2, %ctaid.x;\n"); // row index
        ptx.push_str("    mov.u32 %r3, %tid.x;\n"); // thread index
        ptx.push_str("    mul.lo.u32 %r4, %r2, %r1;\n"); // row offset

        // Pass 1: compute sum(x^2)
        ptx.push_str("    mov.f32 %f1, 0f00000000;\n");
        ptx.push_str("    mov.u32 %r5, %r3;\n");
        ptx.push_str("$sum_loop:\n");
        ptx.push_str("    setp.ge.u32 %p1, %r5, %r1;\n");
        ptx.push_str("    @%p1 bra $sum_done;\n");
        ptx.push_str("    add.u32 %r6, %r4, %r5;\n");
        ptx.push_str("    mul.wide.u32 %rd4, %r6, 4;\n");
        ptx.push_str("    add.u64 %rd5, %rd1, %rd4;\n");
        ptx.push_str("    ld.global.f32 %f2, [%rd5];\n");
        ptx.push_str("    fma.rn.f32 %f1, %f2, %f2, %f1;\n");
        ptx.push_str("    add.u32 %r5, %r5, 256;\n");
        ptx.push_str("    bra $sum_loop;\n");
        ptx.push_str("$sum_done:\n");

        // Store to shared memory for reduction
        ptx.push_str("    mul.wide.u32 %rd6, %r3, 4;\n");
        ptx.push_str("    mov.u64 %rd7, smem_sum;\n");
        ptx.push_str("    add.u64 %rd8, %rd7, %rd6;\n");
        ptx.push_str("    st.shared.f32 [%rd8], %f1;\n");
        ptx.push_str("    bar.sync 0;\n\n");

        // Reduction in shared memory (stride 128, 64, 32, 16, 8, 4, 2, 1)
        for s in [128, 64, 32, 16, 8, 4, 2, 1] {
            ptx.push_str(&format!("    setp.lt.u32 %p2, %r3, {};\n", s));
            ptx.push_str("    @!%p2 bra $skip_red_");
            ptx.push_str(&format!("{};\n", s));
            ptx.push_str(&format!("    add.u32 %r7, %r3, {};\n", s));
            ptx.push_str("    mul.wide.u32 %rd9, %r7, 4;\n");
            ptx.push_str("    add.u64 %rd10, %rd7, %rd9;\n");
            ptx.push_str("    ld.shared.f32 %f3, [%rd10];\n");
            ptx.push_str("    ld.shared.f32 %f4, [%rd8];\n");
            ptx.push_str("    add.f32 %f4, %f4, %f3;\n");
            ptx.push_str("    st.shared.f32 [%rd8], %f4;\n");
            ptx.push_str(&format!("$skip_red_{}:\n", s));
            ptx.push_str("    bar.sync 0;\n");
        }

        // Thread 0 computes rsqrt(mean + eps); everyone else skips straight to the barrier
        ptx.push_str("    setp.ne.u32 %p4, %r3, 0;\n");
        ptx.push_str("    @%p4 bra $rms_inv_done;\n");
        ptx.push_str("    ld.shared.f32 %f5, [%rd7];\n");
        ptx.push_str("    cvt.rn.f32.u32 %f6, %r1;\n");
        ptx.push_str("    div.rn.f32 %f5, %f5, %f6;\n");
        ptx.push_str(&format!(
            "    add.f32 %f5, %f5, 0f{:08X};\n",
            config.eps.to_bits()
        ));
        ptx.push_str("    rsqrt.approx.f32 %f5, %f5;\n");
        ptx.push_str("    st.shared.f32 [%rd7], %f5;\n");
        ptx.push_str("$rms_inv_done:\n");
        ptx.push_str("    bar.sync 0;\n\n");

        // Broadcast inv_rms to all threads
        ptx.push_str("    ld.shared.f32 %f7, [%rd7];\n");

        // Pass 2: output = (input * inv_rms) * weight
        ptx.push_str("    mov.u32 %r8, %r3;\n");
        ptx.push_str("$norm_loop:\n");
        ptx.push_str("    setp.ge.u32 %p3, %r8, %r1;\n");
        ptx.push_str("    @%p3 bra $norm_done;\n");
        ptx.push_str("    add.u32 %r9, %r4, %r8;\n");
        ptx.push_str("    mul.wide.u32 %rd11, %r9, 4;\n");
        ptx.push_str("    add.u64 %rd12, %rd1, %rd11;\n");
        ptx.push_str("    ld.global.f32 %f8, [%rd12];\n");
        ptx.push_str("    mul.wide.u32 %rd13, %r8, 4;\n");
        ptx.push_str("    add.u64 %rd14, %rd2, %rd13;\n");
        ptx.push_str("    ld.global.f32 %f9, [%rd14];\n");
        ptx.push_str("    mul.f32 %f10, %f8, %f7;\n");
        ptx.push_str("    mul.f32 %f10, %f10, %f9;\n");
        ptx.push_str("    add.u64 %rd15, %rd3, %rd11;\n");
        ptx.push_str("    st.global.f32 [%rd15], %f10;\n");
        ptx.push_str("    add.u32 %r8, %r8, 256;\n");
        ptx.push_str("    bra $norm_loop;\n");
        ptx.push_str("$norm_done:\n");

        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");
        ptx
    }

    pub fn emit_swiglu(&self, kernel_name: &str, _config: &SwiGLUConfig) -> String {
        let mut ptx = String::with_capacity(2048);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_x,\n");
        ptx.push_str("    .param .u64 param_gate,\n");
        ptx.push_str("    .param .u64 param_output,\n");
        ptx.push_str("    .param .u32 param_n\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 256, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .reg .pred %p<4>;\n");
        ptx.push_str("    .reg .b32 %r<8>;\n");
        ptx.push_str("    .reg .b64 %rd<8>;\n");
        ptx.push_str("    .reg .f32 %f<8>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_x];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_gate];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_output];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_n];\n\n");

        ptx.push_str("    mov.u32 %r2, %ctaid.x;\n");
        ptx.push_str("    mov.u32 %r3, %tid.x;\n");
        ptx.push_str("    mad.lo.u32 %r4, %r2, 256, %r3;\n");
        ptx.push_str("    setp.ge.u32 %p1, %r4, %r1;\n");
        ptx.push_str("    @%p1 bra $swiglu_exit;\n\n");

        ptx.push_str("    mul.wide.u32 %rd4, %r4, 4;\n");
        ptx.push_str("    add.u64 %rd5, %rd1, %rd4;\n");
        ptx.push_str("    add.u64 %rd6, %rd2, %rd4;\n");
        ptx.push_str("    ld.global.f32 %f1, [%rd5];\n"); // x
        ptx.push_str("    ld.global.f32 %f2, [%rd6];\n"); // gate

        // swish(x) = x * sigmoid(x) = x * (1 / (1 + exp(-x)))
        // exp(-x) = 2^(-x * log2(e)), log2(e) = 1.44269504 (0f3FB8AA3B)
        ptx.push_str("    neg.f32 %f3, %f1;\n");
        ptx.push_str("    mul.f32 %f3, %f3, 0f3FB8AA3B;\n");
        ptx.push_str("    ex2.approx.f32 %f3, %f3;\n");
        ptx.push_str("    add.f32 %f3, %f3, 0f3F800000;\n");
        ptx.push_str("    rcp.approx.f32 %f3, %f3;\n");
        ptx.push_str("    mul.f32 %f4, %f1, %f3;\n"); // swish_x
        ptx.push_str("    mul.f32 %f5, %f4, %f2;\n"); // swish_x * gate

        ptx.push_str("    add.u64 %rd7, %rd3, %rd4;\n");
        ptx.push_str("    st.global.f32 [%rd7], %f5;\n");

        ptx.push_str("$swiglu_exit:\n");
        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");

        ptx
    }

    pub fn emit_flash_attention(&self, kernel_name: &str, config: &FlashAttentionConfig) -> String {
        self.emit_flash_attention_inner(kernel_name, config, config.num_heads, None)
    }

    pub fn emit_flash_attention_gqa(
        &self,
        kernel_name: &str,
        config: &FlashAttentionConfig,
        num_kv_heads: usize,
    ) -> String {
        self.emit_flash_attention_inner(kernel_name, config, num_kv_heads, None)
    }

    /// FlashAttention-2 with GQA and PagedAttention KV-cache block table indexing.
    /// `K_cache` and `V_cache` layout: `[num_blocks, num_kv_heads, block_size, head_dim]`.
    /// `block_table` layout: `[batch_size, max_blocks_per_seq]` (`u32` physical block IDs).
    pub fn emit_flash_attention_paged(
        &self,
        kernel_name: &str,
        config: &FlashAttentionConfig,
        num_kv_heads: usize,
        block_size: usize,
    ) -> String {
        self.emit_flash_attention_inner(kernel_name, config, num_kv_heads, Some(block_size.max(1)))
    }

    fn emit_flash_attention_inner(
        &self,
        kernel_name: &str,
        config: &FlashAttentionConfig,
        num_kv_heads: usize,
        paged_block_size: Option<usize>,
    ) -> String {
        let num_kv = num_kv_heads.max(1);
        let group_size = (config.num_heads / num_kv).max(1) as u32;
        let elems_per_thread = config.head_dim.div_ceil(64).max(1);
        let is_paged = paged_block_size.is_some();
        let mut ptx = String::with_capacity(8192);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_q,\n");
        ptx.push_str("    .param .u64 param_k,\n");
        ptx.push_str("    .param .u64 param_v,\n");
        ptx.push_str("    .param .u64 param_out,\n");
        if is_paged {
            ptx.push_str("    .param .u64 param_block_table,\n");
            ptx.push_str("    .param .u32 param_seq_len,\n");
            ptx.push_str("    .param .u32 param_head_dim,\n");
            ptx.push_str("    .param .u32 param_max_blocks_per_seq\n");
        } else {
            ptx.push_str("    .param .u32 param_seq_len,\n");
            ptx.push_str("    .param .u32 param_head_dim\n");
        }
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 64, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .shared .align 16 .b8 smem_red[256];\n\n");
        ptx.push_str(&format!("    .reg .pred %p<{}>;\n", 8 + elems_per_thread));
        ptx.push_str(&format!("    .reg .pred %pc<{}>;\n", elems_per_thread));
        ptx.push_str("    .reg .b32 %r<28>;\n");
        ptx.push_str("    .reg .b64 %rd<24>;\n");
        ptx.push_str("    .reg .f32 %f<20>;\n");
        ptx.push_str(&format!("    .reg .f32 %fq<{}>;\n", elems_per_thread));
        ptx.push_str(&format!("    .reg .f32 %fo<{}>;\n\n", elems_per_thread));

        ptx.push_str("    ld.param.u64 %rd1, [param_q];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_k];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_v];\n");
        ptx.push_str("    ld.param.u64 %rd4, [param_out];\n");
        if is_paged {
            ptx.push_str("    ld.param.u64 %rd20, [param_block_table];\n");
        }
        ptx.push_str("    ld.param.u32 %r1,  [param_seq_len];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_head_dim];\n");
        if is_paged {
            ptx.push_str("    ld.param.u32 %r19, [param_max_blocks_per_seq];\n");
        }
        ptx.push('\n');

        ptx.push_str("    mov.u32 %r3, %ctaid.x;\n");
        ptx.push_str("    mov.u32 %r4, %tid.x;\n");
        ptx.push_str("    mov.u32 %r5, %ctaid.y;\n");
        // Boundary predication for arbitrary unaligned seq_len
        ptx.push_str("    setp.ge.u32 %p0, %r3, %r1;\n");
        ptx.push_str("    @%p0 bra $fa_exit;\n\n");

        ptx.push_str("    mul.lo.u32 %r17, %r1, %r2;\n");
        ptx.push_str("    mul.lo.u32 %r6, %r5, %r17;\n");
        if is_paged {
            let num_q = config.num_heads.max(1) as u32;
            ptx.push_str(&format!("    div.u32 %r20, %r5, {};\n", num_q));
            ptx.push_str(&format!("    rem.u32 %r21, %r5, {};\n", num_q));
            if group_size > 1 {
                ptx.push_str(&format!("    div.u32 %r21, %r21, {};\n", group_size));
            }
            ptx.push_str("    mul.lo.u32 %r20, %r20, %r19;\n"); // batch_idx * max_blocks_per_seq
        } else if group_size > 1 {
            ptx.push_str(&format!("    div.u32 %r18, %r5, {};\n", group_size));
            ptx.push_str("    mul.lo.u32 %r18, %r18, %r17;\n");
        } else {
            ptx.push_str("    mov.u32 %r18, %r6;\n");
        }
        ptx.push_str("    mad.lo.u32 %r7, %r3, %r2, %r6;\n\n");

        ptx.push_str("    mov.u64 %rd11, smem_red;\n");
        ptx.push_str("    cvta.shared.u64 %rd10, %rd11;\n");
        ptx.push_str("    mul.wide.u32 %rd13, %r4, 4;\n");
        ptx.push_str("    add.u64 %rd12, %rd10, %rd13;\n\n");

        // scale = 1/sqrt(head_dim), taken from the runtime head_dim parameter so the
        // kernel stays consistent with the launch arguments
        ptx.push_str("    cvt.rn.f32.u32 %f1, %r2;\n");
        ptx.push_str("    rsqrt.approx.f32 %f1, %f1;\n");

        for e in 0..elems_per_thread {
            ptx.push_str(&format!("    add.u32 %r16, %r4, {};\n", e * 64));
            ptx.push_str(&format!("    setp.lt.u32 %pc{}, %r16, %r2;\n", e));
            ptx.push_str(&format!("    mov.f32 %fq{}, 0f00000000;\n", e));
            ptx.push_str(&format!("    mov.f32 %fo{}, 0f00000000;\n", e));
            ptx.push_str(&format!("    @%pc{} add.u32 %r15, %r7, %r16;\n", e));
            ptx.push_str(&format!("    @%pc{} mul.wide.u32 %rd5, %r15, 4;\n", e));
            ptx.push_str(&format!("    @%pc{} add.u64 %rd6, %rd1, %rd5;\n", e));
            ptx.push_str(&format!("    @%pc{} ld.global.f32 %fq{}, [%rd6];\n", e, e));
        }
        ptx.push('\n');

        ptx.push_str("    mov.f32 %f4, 0fFF800000;\n"); // m = -inf
        ptx.push_str("    mov.f32 %f5, 0f00000000;\n"); // l = 0
        ptx.push_str("    mov.f32 %f6, 0f3FB8AA3B;\n\n"); // log2(e)

        if config.is_causal {
            ptx.push_str("    add.u32 %r10, %r3, 1;\n");
            ptx.push_str("    min.u32 %r9, %r1, %r10;\n");
        } else {
            ptx.push_str("    mov.u32 %r9, %r1;\n");
        }
        ptx.push_str("    mov.u32 %r8, 0;\n\n");

        ptx.push_str("$fa_j_loop:\n");
        ptx.push_str("    setp.ge.u32 %p2, %r8, %r9;\n");
        ptx.push_str("    @%p2 bra $fa_j_done;\n\n");

        if let Some(bs) = paged_block_size {
            let bs_u32 = bs as u32;
            let num_kv_u32 = num_kv as u32;
            ptx.push_str(&format!("    div.u32 %r22, %r8, {};\n", bs_u32));
            ptx.push_str(&format!("    rem.u32 %r23, %r8, {};\n", bs_u32));
            ptx.push_str("    add.u32 %r25, %r20, %r22;\n");
            ptx.push_str("    mul.wide.u32 %rd21, %r25, 4;\n");
            ptx.push_str("    add.u64 %rd21, %rd20, %rd21;\n");
            ptx.push_str("    ld.global.u32 %r24, [%rd21];\n");
            ptx.push_str(&format!(
                "    mad.lo.u32 %r11, %r24, {}, %r21;\n",
                num_kv_u32
            ));
            ptx.push_str(&format!("    mad.lo.u32 %r11, %r11, {}, %r23;\n", bs_u32));
            ptx.push_str("    mul.lo.u32 %r11, %r11, %r2;\n");
        } else {
            ptx.push_str("    mad.lo.u32 %r11, %r8, %r2, %r18;\n");
        }
        ptx.push_str("    mov.f32 %f8, 0f00000000;\n");
        for e in 0..elems_per_thread {
            ptx.push_str(&format!("    add.u32 %r16, %r4, {};\n", e * 64));
            ptx.push_str("    add.u32 %r12, %r11, %r16;\n");
            ptx.push_str("    mul.wide.u32 %rd14, %r12, 4;\n");
            ptx.push_str("    mov.f32 %f7, 0f00000000;\n");
            ptx.push_str(&format!("    @%pc{} add.u64 %rd15, %rd2, %rd14;\n", e));
            ptx.push_str(&format!("    @%pc{} ld.global.f32 %f7, [%rd15];\n", e));
            ptx.push_str(&format!("    fma.rn.f32 %f8, %fq{}, %f7, %f8;\n", e));
        }
        ptx.push_str("    st.f32 [%rd12], %f8;\n");
        ptx.push_str("    bar.sync 0;\n\n");

        for stride in [32u32, 16, 8, 4, 2, 1] {
            ptx.push_str(&format!("    setp.lt.u32 %p3, %r4, {};\n", stride));
            ptx.push_str(&format!("    @%p3 add.u32 %r13, %r4, {};\n", stride));
            ptx.push_str("    @%p3 mul.wide.u32 %rd16, %r13, 4;\n");
            ptx.push_str("    @%p3 add.u64 %rd17, %rd10, %rd16;\n");
            ptx.push_str("    @%p3 ld.f32 %f9, [%rd17];\n");
            ptx.push_str("    @%p3 ld.f32 %f10, [%rd12];\n");
            ptx.push_str("    @%p3 add.f32 %f10, %f10, %f9;\n");
            ptx.push_str("    @%p3 st.f32 [%rd12], %f10;\n");
            ptx.push_str("    bar.sync 0;\n");
        }
        ptx.push('\n');

        ptx.push_str("    ld.f32 %f11, [%rd10];\n");
        ptx.push_str("    mul.f32 %f11, %f11, %f1;\n");
        ptx.push_str("    max.f32 %f12, %f4, %f11;\n");
        ptx.push_str("    setp.eq.u32 %p4, %r8, 0;\n");
        ptx.push_str("    sub.f32 %f13, %f4, %f12;\n");
        ptx.push_str("    mul.f32 %f13, %f13, %f6;\n");
        ptx.push_str("    ex2.approx.f32 %f13, %f13;\n");
        ptx.push_str("    @%p4 mov.f32 %f13, 0f00000000;\n");
        ptx.push_str("    sub.f32 %f14, %f11, %f12;\n");
        ptx.push_str("    mul.f32 %f14, %f14, %f6;\n");
        ptx.push_str("    ex2.approx.f32 %f14, %f14;\n");
        ptx.push_str("    fma.rn.f32 %f5, %f5, %f13, %f14;\n\n");

        for e in 0..elems_per_thread {
            ptx.push_str(&format!("    add.u32 %r16, %r4, {};\n", e * 64));
            ptx.push_str("    add.u32 %r12, %r11, %r16;\n");
            ptx.push_str("    mul.wide.u32 %rd14, %r12, 4;\n");
            ptx.push_str("    mov.f32 %f15, 0f00000000;\n");
            ptx.push_str(&format!("    @%pc{} add.u64 %rd18, %rd3, %rd14;\n", e));
            ptx.push_str(&format!("    @%pc{} ld.global.f32 %f15, [%rd18];\n", e));
            ptx.push_str(&format!("    mul.f32 %fo{}, %fo{}, %f13;\n", e, e));
            ptx.push_str(&format!("    fma.rn.f32 %fo{}, %f14, %f15, %fo{};\n", e, e));
        }
        ptx.push_str("    mov.f32 %f4, %f12;\n");
        ptx.push_str("    bar.sync 0;\n");
        ptx.push_str("    add.u32 %r8, %r8, 1;\n");
        ptx.push_str("    bra $fa_j_loop;\n\n");

        ptx.push_str("$fa_j_done:\n");
        ptx.push_str("    div.rn.f32 %f16, 0f3F800000, %f5;\n");
        for e in 0..elems_per_thread {
            ptx.push_str(&format!("    mul.f32 %fo{}, %fo{}, %f16;\n", e, e));
            ptx.push_str(&format!("    add.u32 %r16, %r4, {};\n", e * 64));
            ptx.push_str(&format!("    @%pc{} add.u32 %r14, %r7, %r16;\n", e));
            ptx.push_str(&format!("    @%pc{} mul.wide.u32 %rd19, %r14, 4;\n", e));
            ptx.push_str(&format!("    @%pc{} add.u64 %rd20, %rd4, %rd19;\n", e));
            ptx.push_str(&format!("    @%pc{} st.global.f32 [%rd20], %fo{};\n", e, e));
        }
        ptx.push('\n');

        ptx.push_str("$fa_exit:\n");
        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");

        ptx
    }

    /// Tensor-Core (`mma.sync.aligned.m16n8k16`, FP16 inputs -> F32 output) FlashAttention-2
    /// with online softmax, causal masking, and GQA support (`head_dim <= 64`).
    /// Grid: `(ceil_div(seq_len, 16), batch * num_q_heads, 1)`, Block: `(32, 1, 1)`.
    pub fn emit_flash_attention_tc(
        &self,
        kernel_name: &str,
        config: &FlashAttentionConfig,
        num_kv_heads: usize,
    ) -> String {
        assert!(
            self.target_sm >= 80,
            "Tensor-Core FlashAttention-2 requires sm_80+, got sm_{}",
            self.target_sm
        );
        let num_kv = num_kv_heads.max(1);
        let group_size = (config.num_heads / num_kv).max(1) as u32;

        let mut ptx = String::with_capacity(16384);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_q,\n");
        ptx.push_str("    .param .u64 param_k,\n");
        ptx.push_str("    .param .u64 param_v,\n");
        ptx.push_str("    .param .u64 param_out,\n");
        ptx.push_str("    .param .u32 param_seq_len,\n");
        ptx.push_str("    .param .u32 param_head_dim\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 32, 1, 1\n");
        ptx.push_str("{\n");
        // smem_q: 0..2048, stage0 (K0,V0): 2048..6144, stage1 (K1,V1): 6144..10240
        ptx.push_str("    .shared .align 16 .b8 smem[10240];\n\n");
        ptx.push_str("    .reg .pred %p<12>;\n");
        ptx.push_str("    .reg .b16 %h<10>;\n");
        ptx.push_str("    .reg .b32 %a<4>;\n");
        ptx.push_str("    .reg .b32 %b<4>;\n");
        ptx.push_str("    .reg .f32 %s<8>;\n");
        ptx.push_str("    .reg .f32 %o<32>;\n");
        ptx.push_str("    .reg .f32 %f<28>;\n");
        ptx.push_str("    .reg .b32 %r<48>;\n");
        ptx.push_str("    .reg .b64 %rd<24>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_q];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_k];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_v];\n");
        ptx.push_str("    ld.param.u64 %rd4, [param_out];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_seq_len];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_head_dim];\n\n");

        ptx.push_str("    mov.u32 %r3, %ctaid.x;\n");
        ptx.push_str("    shl.b32 %r3, %r3, 4;\n"); // q_row_base = ctaid.x * 16
        ptx.push_str("    mov.u32 %r4, %tid.x;\n"); // lane = 0..31
        ptx.push_str("    mov.u32 %r5, %ctaid.y;\n"); // q_head_global

        ptx.push_str("    mul.lo.u32 %r6, %r1, %r2;\n");
        ptx.push_str("    mul.lo.u32 %r7, %r5, %r6;\n"); // q_head_elem_base
        if group_size > 1 {
            ptx.push_str(&format!("    div.u32 %r8, %r5, {};\n", group_size));
            ptx.push_str("    mul.lo.u32 %r8, %r8, %r6;\n"); // kv_head_elem_base
        } else {
            ptx.push_str("    mov.u32 %r8, %r7;\n");
        }

        // smem base (32-bit shared)
        ptx.push_str("    mov.u32 %r10, smem;\n");
        // lane geometry: groupID = tid >> 2 (0..7), thread_in_group = (tid & 3) * 2
        ptx.push_str("    shr.u32 %r11, %r4, 2;\n");
        ptx.push_str("    and.b32 %r12, %r4, 3;\n");
        ptx.push_str("    shl.b32 %r12, %r12, 1;\n");
        // ldmatrix lane offset: (tid & 15) * 128 + (tid >> 4) * 16
        ptx.push_str("    and.b32 %r13, %r4, 15;\n");
        ptx.push_str("    shl.b32 %r13, %r13, 7;\n");
        ptx.push_str("    shr.u32 %r14, %r4, 4;\n");
        ptx.push_str("    shl.b32 %r14, %r14, 4;\n");
        ptx.push_str("    add.u32 %r15, %r13, %r14;\n\n");

        // Zero O[16, 64] accumulators, init m0=m1=-inf, l0=l1=0
        for i in 0..32 {
            ptx.push_str(&format!("    mov.f32 %o{}, 0f00000000;\n", i));
        }
        ptx.push_str("    mov.f32 %f0, 0fFF800000;\n"); // m0 = -inf
        ptx.push_str("    mov.f32 %f1, 0fFF800000;\n"); // m1 = -inf
        ptx.push_str("    mov.f32 %f2, 0f00000000;\n"); // l0 = 0
        ptx.push_str("    mov.f32 %f3, 0f00000000;\n"); // l1 = 0
        ptx.push_str("    cvt.rn.f32.u32 %f4, %r2;\n");
        ptx.push_str("    rsqrt.approx.f32 %f4, %f4;\n"); // scale = 1/sqrt(head_dim)
        ptx.push_str("    mov.f32 %f5, 0f3FB8AA3B;\n\n"); // log2(e)

        // Load Q[16, 64] (f16) -> smem[0..2048] via cp.async (4 chunks/thread)
        for it in 0..4u32 {
            ptx.push_str(&format!("    add.u32 %r16, %r4, {};\n", it * 32));
            ptx.push_str("    shr.u32 %r17, %r16, 3;\n");
            ptx.push_str("    and.b32 %r18, %r16, 7;\n");
            ptx.push_str("    shl.b32 %r19, %r17, 7;\n");
            ptx.push_str("    shl.b32 %r20, %r18, 4;\n");
            ptx.push_str("    add.u32 %r21, %r19, %r20;\n");
            ptx.push_str("    add.u32 %r21, %r10, %r21;\n"); // smem dst

            ptx.push_str("    add.u32 %r22, %r3, %r17;\n"); // q_row
            ptx.push_str("    shl.b32 %r23, %r18, 3;\n"); // col
            ptx.push_str("    mad.lo.u32 %r24, %r22, %r2, %r7;\n");
            ptx.push_str("    add.u32 %r24, %r24, %r23;\n");
            ptx.push_str("    mul.wide.u32 %rd5, %r24, 2;\n");
            ptx.push_str("    add.u64 %rd5, %rd1, %rd5;\n");
            ptx.push_str("    setp.lt.u32 %p1, %r22, %r1;\n");
            ptx.push_str("    setp.lt.u32 %p2, %r23, %r2;\n");
            ptx.push_str("    and.pred %p1, %p1, %p2;\n");
            ptx.push_str("    selp.u32 %r25, 16, 0, %p1;\n");
            ptx.push_str("    cp.async.cg.shared.global [%r21], [%rd5], 16, %r25;\n");
        }
        ptx.push_str("    cp.async.commit_group;\n");
        ptx.push_str("    cp.async.wait_group 0;\n");
        ptx.push_str("    bar.sync 0;\n\n");

        // Causal loop bound: j_limit = min(seq_len, q_row_base + 16) if causal else seq_len
        if config.is_causal {
            ptx.push_str("    add.u32 %r26, %r3, 16;\n");
            ptx.push_str("    min.u32 %r27, %r1, %r26;\n");
        } else {
            ptx.push_str("    mov.u32 %r27, %r1;\n");
        }
        ptx.push_str("    mov.u32 %r28, 0;\n"); // j_base = 0
        ptx.push_str("    mov.u32 %r44, 0;\n"); // stage_r = 0
        ptx.push_str("    mov.u32 %r45, 1;\n"); // stage_w = 1
        ptx.push_str("    mov.u32 %r46, 0;\n"); // j_pref = 0

        // Prologue: prefetch first K/V tile into stage 0
        ptx.push_str("    setp.lt.u32 %p3, %r46, %r27;\n");
        ptx.push_str("    @!%p3 bra $fatc_done;\n");
        for it in 0..4u32 {
            ptx.push_str(&format!("    add.u32 %r16, %r4, {};\n", it * 32));
            ptx.push_str("    shr.u32 %r17, %r16, 3;\n");
            ptx.push_str("    and.b32 %r18, %r16, 7;\n");
            ptx.push_str("    shl.b32 %r19, %r17, 7;\n");
            ptx.push_str("    shl.b32 %r20, %r18, 4;\n");
            ptx.push_str("    add.u32 %r21, %r19, %r20;\n");
            ptx.push_str("    add.u32 %r29, %r10, 2048;\n");
            ptx.push_str("    add.u32 %r29, %r29, %r21;\n");
            ptx.push_str("    add.u32 %r30, %r29, 2048;\n");
            ptx.push_str("    add.u32 %r22, %r46, %r17;\n");
            ptx.push_str("    shl.b32 %r23, %r18, 3;\n");
            ptx.push_str("    mad.lo.u32 %r24, %r22, %r2, %r8;\n");
            ptx.push_str("    add.u32 %r24, %r24, %r23;\n");
            ptx.push_str("    mul.wide.u32 %rd5, %r24, 2;\n");
            ptx.push_str("    add.u64 %rd6, %rd2, %rd5;\n");
            ptx.push_str("    add.u64 %rd7, %rd3, %rd5;\n");
            ptx.push_str("    setp.lt.u32 %p1, %r22, %r1;\n");
            ptx.push_str("    setp.lt.u32 %p2, %r23, %r2;\n");
            ptx.push_str("    and.pred %p1, %p1, %p2;\n");
            ptx.push_str("    selp.u32 %r25, 16, 0, %p1;\n");
            ptx.push_str("    cp.async.cg.shared.global [%r29], [%rd6], 16, %r25;\n");
            ptx.push_str("    cp.async.cg.shared.global [%r30], [%rd7], 16, %r25;\n");
        }
        ptx.push_str("    cp.async.commit_group;\n");
        ptx.push_str("    add.u32 %r46, %r46, 16;\n\n");

        ptx.push_str("$fatc_loop:\n");
        ptx.push_str("    setp.ge.u32 %p3, %r28, %r27;\n");
        ptx.push_str("    @%p3 bra $fatc_done;\n");

        // Prefetch next K/V tile into stage_w BEFORE wait_group 1 so 2 groups are in flight.
        ptx.push_str("    setp.lt.u32 %p4, %r46, %r27;\n");
        ptx.push_str("    @!%p4 bra $fatc_skip_pref;\n");
        ptx.push_str("    shl.b32 %r47, %r45, 12;\n");
        ptx.push_str("    add.u32 %r47, %r47, 2048;\n");
        ptx.push_str("    add.u32 %r47, %r10, %r47;\n");
        for it in 0..4u32 {
            ptx.push_str(&format!("    add.u32 %r16, %r4, {};\n", it * 32));
            ptx.push_str("    shr.u32 %r17, %r16, 3;\n");
            ptx.push_str("    and.b32 %r18, %r16, 7;\n");
            ptx.push_str("    shl.b32 %r19, %r17, 7;\n");
            ptx.push_str("    shl.b32 %r20, %r18, 4;\n");
            ptx.push_str("    add.u32 %r21, %r19, %r20;\n");
            ptx.push_str("    add.u32 %r29, %r47, %r21;\n");
            ptx.push_str("    add.u32 %r30, %r29, 2048;\n");
            ptx.push_str("    add.u32 %r22, %r46, %r17;\n");
            ptx.push_str("    shl.b32 %r23, %r18, 3;\n");
            ptx.push_str("    mad.lo.u32 %r24, %r22, %r2, %r8;\n");
            ptx.push_str("    add.u32 %r24, %r24, %r23;\n");
            ptx.push_str("    mul.wide.u32 %rd5, %r24, 2;\n");
            ptx.push_str("    add.u64 %rd6, %rd2, %rd5;\n");
            ptx.push_str("    add.u64 %rd7, %rd3, %rd5;\n");
            ptx.push_str("    setp.lt.u32 %p1, %r22, %r1;\n");
            ptx.push_str("    setp.lt.u32 %p2, %r23, %r2;\n");
            ptx.push_str("    and.pred %p1, %p1, %p2;\n");
            ptx.push_str("    selp.u32 %r25, 16, 0, %p1;\n");
            ptx.push_str("    cp.async.cg.shared.global [%r29], [%rd6], 16, %r25;\n");
            ptx.push_str("    cp.async.cg.shared.global [%r30], [%rd7], 16, %r25;\n");
        }
        ptx.push_str("    cp.async.commit_group;\n");
        ptx.push_str("    cp.async.wait_group 1;\n");
        ptx.push_str("    add.u32 %r46, %r46, 16;\n");
        ptx.push_str("    xor.b32 %r45, %r45, 1;\n");
        ptx.push_str("    bra $fatc_ready;\n");
        ptx.push_str("$fatc_skip_pref:\n");
        ptx.push_str("    cp.async.wait_group 0;\n");
        ptx.push_str("$fatc_ready:\n");
        ptx.push_str("    bar.sync 0;\n\n");

        // Compute stage_r base: %r47 = smem + 2048 + stage_r * 4096
        ptx.push_str("    shl.b32 %r47, %r44, 12;\n");
        ptx.push_str("    add.u32 %r47, %r47, 2048;\n");
        ptx.push_str("    add.u32 %r47, %r10, %r47;\n");

        // Zero S[16, 16]
        for i in 0..8 {
            ptx.push_str(&format!("    mov.f32 %s{}, 0f00000000;\n", i));
        }
        // S = Q * K^T across 4 k-chunks of 16 (head_dim <= 64)
        for kc in 0..4u32 {
            ptx.push_str(&format!("    add.u32 %r31, %r15, {};\n", kc * 32));
            ptx.push_str("    add.u32 %r32, %r10, %r31;\n");
            ptx.push_str("    add.u32 %r33, %r47, %r31;\n");
            ptx.push_str(
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%r32];\n",
            );
            ptx.push_str(
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0, %b1, %b2, %b3}, [%r33];\n",
            );
            ptx.push_str("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%s0, %s1, %s2, %s3}, {%a0, %a1, %a2, %a3}, {%b0, %b2}, {%s0, %s1, %s2, %s3};\n");
            ptx.push_str("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%s4, %s5, %s6, %s7}, {%a0, %a1, %a2, %a3}, {%b1, %b3}, {%s4, %s5, %s6, %s7};\n");
        }

        // Scale S and apply seq_len + causal masks
        for i in 0..8 {
            ptx.push_str(&format!("    mul.f32 %s{i}, %s{i}, %f4;\n"));
        }
        // Row indices for this lane: r34 = q_row_base + groupID, r35 = q_row_base + groupID + 8
        ptx.push_str("    add.u32 %r34, %r3, %r11;\n");
        ptx.push_str("    add.u32 %r35, %r34, 8;\n");
        // Col indices for this lane: r36..r39 = j_base + {c0, c1, c8, c9}
        ptx.push_str("    add.u32 %r36, %r28, %r12;\n");
        ptx.push_str("    add.u32 %r37, %r36, 1;\n");
        ptx.push_str("    add.u32 %r38, %r36, 8;\n");
        ptx.push_str("    add.u32 %r39, %r36, 9;\n");

        let mask_cases = [
            (0, "%r34", "%r36"),
            (1, "%r34", "%r37"),
            (2, "%r35", "%r36"),
            (3, "%r35", "%r37"),
            (4, "%r34", "%r38"),
            (5, "%r34", "%r39"),
            (6, "%r35", "%r38"),
            (7, "%r35", "%r39"),
        ];
        for (si, rreg, creg) in mask_cases {
            ptx.push_str(&format!("    setp.ge.u32 %p4, {}, %r1;\n", creg));
            if config.is_causal {
                ptx.push_str(&format!("    setp.gt.u32 %p5, {}, {};\n", creg, rreg));
                ptx.push_str("    or.pred %p4, %p4, %p5;\n");
            }
            ptx.push_str(&format!("    @%p4 mov.f32 %s{}, 0fFF800000;\n", si));
        }

        // Row-wise max across 4 threads in group (shfl.bfly mask 1, 2)
        ptx.push_str("    max.f32 %f6, %s0, %s1;\n");
        ptx.push_str("    max.f32 %f7, %s4, %s5;\n");
        ptx.push_str("    max.f32 %f6, %f6, %f7;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f6, 1, 0x1f, 0xffffffff;\n");
        ptx.push_str("    max.f32 %f6, %f6, %f8;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f6, 2, 0x1f, 0xffffffff;\n");
        ptx.push_str("    max.f32 %f6, %f6, %f8;\n"); // row0_max

        ptx.push_str("    max.f32 %f9, %s2, %s3;\n");
        ptx.push_str("    max.f32 %f10, %s6, %s7;\n");
        ptx.push_str("    max.f32 %f9, %f9, %f10;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f9, 1, 0x1f, 0xffffffff;\n");
        ptx.push_str("    max.f32 %f9, %f9, %f8;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f9, 2, 0x1f, 0xffffffff;\n");
        ptx.push_str("    max.f32 %f9, %f9, %f8;\n"); // row1_max

        // m_new, alpha = exp2((m_old - m_new) * log2e)
        ptx.push_str("    max.f32 %f11, %f0, %f6;\n"); // m0_new
        ptx.push_str("    sub.f32 %f12, %f0, %f11;\n");
        ptx.push_str("    mul.f32 %f12, %f12, %f5;\n");
        ptx.push_str("    ex2.approx.f32 %f12, %f12;\n");
        ptx.push_str("    setp.eq.f32 %p6, %f0, 0fFF800000;\n");
        ptx.push_str("    @%p6 mov.f32 %f12, 0f00000000;\n"); // alpha0

        ptx.push_str("    max.f32 %f13, %f1, %f9;\n"); // m1_new
        ptx.push_str("    sub.f32 %f14, %f1, %f13;\n");
        ptx.push_str("    mul.f32 %f14, %f14, %f5;\n");
        ptx.push_str("    ex2.approx.f32 %f14, %f14;\n");
        ptx.push_str("    setp.eq.f32 %p7, %f1, 0fFF800000;\n");
        ptx.push_str("    @%p7 mov.f32 %f14, 0f00000000;\n"); // alpha1

        // p_i = exp2((s_i - m_new) * log2e), guarding -inf
        for i in 0..8 {
            let mreg = if i % 4 < 2 { "%f11" } else { "%f13" };
            ptx.push_str(&format!("    setp.eq.f32 %p8, %s{}, 0fFF800000;\n", i));
            ptx.push_str(&format!("    sub.f32 %f15, %s{}, {};\n", i, mreg));
            ptx.push_str("    mul.f32 %f15, %f15, %f5;\n");
            ptx.push_str("    ex2.approx.f32 %f15, %f15;\n");
            ptx.push_str("    @%p8 mov.f32 %f15, 0f00000000;\n");
            ptx.push_str(&format!("    mov.f32 %s{}, %f15;\n", i));
        }

        // Row sums of P
        ptx.push_str("    add.f32 %f16, %s0, %s1;\n");
        ptx.push_str("    add.f32 %f17, %s4, %s5;\n");
        ptx.push_str("    add.f32 %f16, %f16, %f17;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f16, 1, 0x1f, 0xffffffff;\n");
        ptx.push_str("    add.f32 %f16, %f16, %f8;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f16, 2, 0x1f, 0xffffffff;\n");
        ptx.push_str("    add.f32 %f16, %f16, %f8;\n");

        ptx.push_str("    add.f32 %f18, %s2, %s3;\n");
        ptx.push_str("    add.f32 %f19, %s6, %s7;\n");
        ptx.push_str("    add.f32 %f18, %f18, %f19;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f18, 1, 0x1f, 0xffffffff;\n");
        ptx.push_str("    add.f32 %f18, %f18, %f8;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f18, 2, 0x1f, 0xffffffff;\n");
        ptx.push_str("    add.f32 %f18, %f18, %f8;\n");

        // Update l0, l1, m0, m1
        ptx.push_str("    fma.rn.f32 %f2, %f2, %f12, %f16;\n");
        ptx.push_str("    fma.rn.f32 %f3, %f3, %f14, %f18;\n");
        ptx.push_str("    mov.f32 %f0, %f11;\n");
        ptx.push_str("    mov.f32 %f1, %f13;\n");

        // Rescale O[16, 64]
        for half_idx in 0..8 {
            let base = half_idx * 4;
            ptx.push_str(&format!("    mul.f32 %o{}, %o{}, %f12;\n", base, base));
            ptx.push_str(&format!(
                "    mul.f32 %o{}, %o{}, %f12;\n",
                base + 1,
                base + 1
            ));
            ptx.push_str(&format!(
                "    mul.f32 %o{}, %o{}, %f14;\n",
                base + 2,
                base + 2
            ));
            ptx.push_str(&format!(
                "    mul.f32 %o{}, %o{}, %f14;\n",
                base + 3,
                base + 3
            ));
        }

        // Pack P (%s0..%s7) -> %a0..%a3 (f16x2)
        for (ai, (lo, hi)) in [(0, (0, 1)), (1, (2, 3)), (2, (4, 5)), (3, (6, 7))] {
            ptx.push_str(&format!("    cvt.rn.f16.f32 %h0, %s{};\n", lo));
            ptx.push_str(&format!("    cvt.rn.f16.f32 %h1, %s{};\n", hi));
            ptx.push_str(&format!("    mov.b32 %a{}, {{%h0, %h1}};\n", ai));
        }

        // O += P * V across 4 d-chunks of 16 (64 cols)
        for dc in 0..4u32 {
            ptx.push_str(&format!("    add.u32 %r40, %r15, {};\n", 2048 + dc * 32));
            ptx.push_str("    add.u32 %r40, %r47, %r40;\n");
            ptx.push_str("    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%b0, %b1, %b2, %b3}, [%r40];\n");
            let o0 = (dc * 2) * 4;
            let o1 = (dc * 2 + 1) * 4;
            ptx.push_str(&format!(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%o{}, %o{}, %o{}, %o{}}};\n",
                o0, o0 + 1, o0 + 2, o0 + 3, o0, o0 + 1, o0 + 2, o0 + 3
            ));
            ptx.push_str(&format!(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%o{}, %o{}, %o{}, %o{}}};\n",
                o1, o1 + 1, o1 + 2, o1 + 3, o1, o1 + 1, o1 + 2, o1 + 3
            ));
        }

        ptx.push_str("    xor.b32 %r44, %r44, 1;\n");
        ptx.push_str("    add.u32 %r28, %r28, 16;\n");
        ptx.push_str("    bra $fatc_loop;\n\n");

        ptx.push_str("$fatc_done:\n");
        ptx.push_str("    div.rn.f32 %f20, 0f3F800000, %f2;\n");
        ptx.push_str("    div.rn.f32 %f21, 0f3F800000, %f3;\n");
        ptx.push_str("    add.u32 %r34, %r3, %r11;\n");
        ptx.push_str("    add.u32 %r35, %r34, 8;\n");
        ptx.push_str("    setp.lt.u32 %p9, %r34, %r1;\n");
        ptx.push_str("    setp.lt.u32 %p10, %r35, %r1;\n");

        for h_idx in 0..8u32 {
            let base = h_idx * 4;
            ptx.push_str(&format!("    mul.f32 %o{}, %o{}, %f20;\n", base, base));
            ptx.push_str(&format!(
                "    mul.f32 %o{}, %o{}, %f20;\n",
                base + 1,
                base + 1
            ));
            ptx.push_str(&format!(
                "    mul.f32 %o{}, %o{}, %f21;\n",
                base + 2,
                base + 2
            ));
            ptx.push_str(&format!(
                "    mul.f32 %o{}, %o{}, %f21;\n",
                base + 3,
                base + 3
            ));

            ptx.push_str(&format!("    add.u32 %r41, %r12, {};\n", h_idx * 8));
            ptx.push_str("    setp.lt.u32 %p11, %r41, %r2;\n");
            ptx.push_str("    and.pred %p1, %p9, %p11;\n");
            ptx.push_str("    and.pred %p2, %p10, %p11;\n");

            ptx.push_str("    mad.lo.u32 %r42, %r34, %r2, %r7;\n");
            ptx.push_str("    add.u32 %r42, %r42, %r41;\n");
            ptx.push_str("    mul.wide.u32 %rd10, %r42, 4;\n");
            ptx.push_str("    add.u64 %rd10, %rd4, %rd10;\n");
            ptx.push_str(&format!(
                "    @%p1 st.global.v2.f32 [%rd10], {{%o{}, %o{}}};\n",
                base,
                base + 1
            ));

            ptx.push_str("    mad.lo.u32 %r43, %r35, %r2, %r7;\n");
            ptx.push_str("    add.u32 %r43, %r43, %r41;\n");
            ptx.push_str("    mul.wide.u32 %rd11, %r43, 4;\n");
            ptx.push_str("    add.u64 %rd11, %rd4, %rd11;\n");
            ptx.push_str(&format!(
                "    @%p2 st.global.v2.f32 [%rd11], {{%o{}, %o{}}};\n",
                base + 2,
                base + 3
            ));
        }

        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");
        ptx
    }

    /// 4-warp Tensor-Core (`mma.sync.aligned.m16n8k16`) FlashAttention-2 sharing double-buffered K/V
    /// tiles across 4 warps (`64x64` Q tile per CTA, 4x fewer global K/V loads than 1-warp).
    /// Grid: `(ceil_div(seq_len, 64), batch * num_q_heads, 1)`, Block: `(128, 1, 1)`.
    pub fn emit_flash_attention_tc_mw(
        &self,
        kernel_name: &str,
        config: &FlashAttentionConfig,
        num_kv_heads: usize,
    ) -> String {
        assert!(
            self.target_sm >= 80,
            "Multi-warp Tensor-Core FlashAttention-2 requires sm_80+, got sm_{}",
            self.target_sm
        );
        let num_kv = num_kv_heads.max(1);
        let group_size = (config.num_heads / num_kv).max(1) as u32;
        let is_d128 = config.head_dim > 64;
        assert!(
            config.head_dim <= 128,
            "Multi-warp Tensor-Core FlashAttention-2 supports head_dim <= 128, got {}",
            config.head_dim
        );
        let smem_q_bytes: u32 = if is_d128 { 16384 } else { 8192 };
        let kv_tile_bytes: u32 = if is_d128 { 4096 } else { 2048 };
        let kv_stage_bytes: u32 = kv_tile_bytes * 2;
        let total_smem: u32 = smem_q_bytes + kv_stage_bytes * 2;
        let warp_q_shift: u32 = if is_d128 { 12 } else { 11 };
        let row_shift: u32 = if is_d128 { 8 } else { 7 };
        let stage_shift: u32 = if is_d128 { 13 } else { 12 };
        let k_chunks: u32 = if is_d128 { 8 } else { 4 };
        let num_o_regs: u32 = k_chunks * 8;

        let mut ptx = String::with_capacity(24576);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_q,\n");
        ptx.push_str("    .param .u64 param_k,\n");
        ptx.push_str("    .param .u64 param_v,\n");
        ptx.push_str("    .param .u64 param_out,\n");
        ptx.push_str("    .param .u32 param_seq_len,\n");
        ptx.push_str("    .param .u32 param_head_dim\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 128, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str(&format!(
            "    .shared .align 16 .b8 smem[{}];\n\n",
            total_smem
        ));
        ptx.push_str("    .reg .pred %p<12>;\n");
        ptx.push_str("    .reg .b16 %h<10>;\n");
        ptx.push_str("    .reg .b32 %a<4>;\n");
        ptx.push_str("    .reg .b32 %b<4>;\n");
        ptx.push_str("    .reg .f32 %s<8>;\n");
        ptx.push_str(&format!("    .reg .f32 %o<{}>;\n", num_o_regs));
        ptx.push_str("    .reg .f32 %f<28>;\n");
        ptx.push_str("    .reg .b32 %r<56>;\n");
        ptx.push_str("    .reg .b64 %rd<24>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_q];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_k];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_v];\n");
        ptx.push_str("    ld.param.u64 %rd4, [param_out];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_seq_len];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_head_dim];\n\n");

        ptx.push_str("    mov.u32 %r48, %tid.x;\n"); // tid = 0..127
        ptx.push_str("    shr.u32 %r49, %r48, 5;\n"); // warp = 0..3
        ptx.push_str("    and.b32 %r4, %r48, 31;\n"); // lane = 0..31
        ptx.push_str("    mov.u32 %r50, %ctaid.x;\n");
        ptx.push_str("    shl.b32 %r50, %r50, 6;\n"); // cta_q_base = ctaid.x * 64
        ptx.push_str("    shl.b32 %r51, %r49, 4;\n"); // warp * 16
        ptx.push_str("    add.u32 %r3, %r50, %r51;\n"); // warp q_row_base
        ptx.push_str("    mov.u32 %r5, %ctaid.y;\n");

        ptx.push_str("    mul.lo.u32 %r6, %r1, %r2;\n");
        ptx.push_str("    mul.lo.u32 %r7, %r5, %r6;\n");
        if group_size > 1 {
            ptx.push_str(&format!("    div.u32 %r8, %r5, {};\n", group_size));
            ptx.push_str("    mul.lo.u32 %r8, %r8, %r6;\n");
        } else {
            ptx.push_str("    mov.u32 %r8, %r7;\n");
        }

        ptx.push_str("    mov.u32 %r10, smem;\n");
        ptx.push_str(&format!("    shl.b32 %r52, %r49, {};\n", warp_q_shift));
        ptx.push_str("    add.u32 %r52, %r10, %r52;\n"); // warp Q smem base
        ptx.push_str("    shr.u32 %r11, %r4, 2;\n");
        ptx.push_str("    and.b32 %r12, %r4, 3;\n");
        ptx.push_str("    shl.b32 %r12, %r12, 1;\n");
        ptx.push_str("    and.b32 %r13, %r4, 15;\n");
        ptx.push_str(&format!("    shl.b32 %r13, %r13, {};\n", row_shift));
        ptx.push_str("    shr.u32 %r14, %r4, 4;\n");
        ptx.push_str("    shl.b32 %r14, %r14, 4;\n");
        ptx.push_str("    add.u32 %r15, %r13, %r14;\n\n");

        for i in 0..num_o_regs {
            ptx.push_str(&format!("    mov.f32 %o{}, 0f00000000;\n", i));
        }
        ptx.push_str("    mov.f32 %f0, 0fFF800000;\n");
        ptx.push_str("    mov.f32 %f1, 0fFF800000;\n");
        ptx.push_str("    mov.f32 %f2, 0f00000000;\n");
        ptx.push_str("    mov.f32 %f3, 0f00000000;\n");
        ptx.push_str("    cvt.rn.f32.u32 %f4, %r2;\n");
        ptx.push_str("    rsqrt.approx.f32 %f4, %f4;\n");
        ptx.push_str("    mov.f32 %f5, 0f3FB8AA3B;\n\n");

        // Each warp cooperatively loads its own 16xD Q tile into smem_q[warp]
        let q_col_shift = if is_d128 { 4 } else { 3 };
        let q_col_mask = if is_d128 { 15 } else { 7 };
        for it in 0..k_chunks {
            ptx.push_str(&format!("    add.u32 %r16, %r4, {};\n", it * 32));
            ptx.push_str(&format!("    shr.u32 %r17, %r16, {};\n", q_col_shift));
            ptx.push_str(&format!("    and.b32 %r18, %r16, {};\n", q_col_mask));
            ptx.push_str(&format!("    shl.b32 %r19, %r17, {};\n", row_shift));
            ptx.push_str("    shl.b32 %r20, %r18, 4;\n");
            ptx.push_str("    add.u32 %r21, %r19, %r20;\n");
            ptx.push_str("    add.u32 %r21, %r52, %r21;\n");
            ptx.push_str("    add.u32 %r22, %r3, %r17;\n");
            ptx.push_str("    shl.b32 %r23, %r18, 3;\n");
            ptx.push_str("    mad.lo.u32 %r24, %r22, %r2, %r7;\n");
            ptx.push_str("    add.u32 %r24, %r24, %r23;\n");
            ptx.push_str("    mul.wide.u32 %rd5, %r24, 2;\n");
            ptx.push_str("    add.u64 %rd5, %rd1, %rd5;\n");
            ptx.push_str("    setp.lt.u32 %p1, %r22, %r1;\n");
            ptx.push_str("    setp.lt.u32 %p2, %r23, %r2;\n");
            ptx.push_str("    and.pred %p1, %p1, %p2;\n");
            ptx.push_str("    selp.u32 %r25, 16, 0, %p1;\n");
            ptx.push_str("    cp.async.cg.shared.global [%r21], [%rd5], 16, %r25;\n");
        }
        ptx.push_str("    cp.async.commit_group;\n");
        ptx.push_str("    cp.async.wait_group 0;\n");
        ptx.push_str("    bar.sync 0;\n\n");

        // Uniform loop bound across all 4 warps for safe bar.sync 0
        if config.is_causal {
            ptx.push_str("    add.u32 %r26, %r50, 64;\n");
            ptx.push_str("    min.u32 %r27, %r1, %r26;\n");
        } else {
            ptx.push_str("    mov.u32 %r27, %r1;\n");
        }
        ptx.push_str("    mov.u32 %r28, 0;\n"); // j_base
        ptx.push_str("    mov.u32 %r44, 0;\n"); // stage_r
        ptx.push_str("    mov.u32 %r45, 1;\n"); // stage_w
        ptx.push_str("    mov.u32 %r46, 0;\n"); // j_pref

        // Precompute this thread's K/V load coords (1 chunk/thread for D<=64, 2 chunks/thread for D<=128)
        let kv_col_shift = if is_d128 { 4 } else { 3 };
        let kv_col_mask = if is_d128 { 15 } else { 7 };
        let kv_iters: u32 = if is_d128 { 2 } else { 1 };
        ptx.push_str(&format!("    shr.u32 %r53, %r48, {};\n", kv_col_shift));
        ptx.push_str(&format!("    and.b32 %r54, %r48, {};\n", kv_col_mask));
        ptx.push_str(&format!("    shl.b32 %r19, %r53, {};\n", row_shift));
        ptx.push_str("    shl.b32 %r20, %r54, 4;\n");
        ptx.push_str("    add.u32 %r55, %r19, %r20;\n"); // kv smem chunk offset

        let emit_kv_stage_loads = |ptx: &mut String, base_reg: &str, j_reg: &str| {
            for kv_it in 0..kv_iters {
                let row_delta = kv_it * 8;
                let smem_delta = kv_it * 2048;
                ptx.push_str(&format!("    add.u32 %r29, {}, %r55;\n", base_reg));
                if smem_delta > 0 {
                    ptx.push_str(&format!("    add.u32 %r29, %r29, {};\n", smem_delta));
                }
                ptx.push_str(&format!("    add.u32 %r30, %r29, {};\n", kv_tile_bytes));
                ptx.push_str(&format!("    add.u32 %r22, {}, %r53;\n", j_reg));
                if row_delta > 0 {
                    ptx.push_str(&format!("    add.u32 %r22, %r22, {};\n", row_delta));
                }
                ptx.push_str("    shl.b32 %r23, %r54, 3;\n");
                ptx.push_str("    mad.lo.u32 %r24, %r22, %r2, %r8;\n");
                ptx.push_str("    add.u32 %r24, %r24, %r23;\n");
                ptx.push_str("    mul.wide.u32 %rd5, %r24, 2;\n");
                ptx.push_str("    add.u64 %rd6, %rd2, %rd5;\n");
                ptx.push_str("    add.u64 %rd7, %rd3, %rd5;\n");
                ptx.push_str("    setp.lt.u32 %p1, %r22, %r1;\n");
                ptx.push_str("    setp.lt.u32 %p2, %r23, %r2;\n");
                ptx.push_str("    and.pred %p1, %p1, %p2;\n");
                ptx.push_str("    selp.u32 %r25, 16, 0, %p1;\n");
                ptx.push_str("    cp.async.cg.shared.global [%r29], [%rd6], 16, %r25;\n");
                ptx.push_str("    cp.async.cg.shared.global [%r30], [%rd7], 16, %r25;\n");
            }
        };

        // Prologue: prefetch first K/V tile into stage 0
        ptx.push_str("    setp.lt.u32 %p3, %r46, %r27;\n");
        ptx.push_str("    @!%p3 bra $famw_done;\n");
        ptx.push_str(&format!("    add.u32 %r47, %r10, {};\n", smem_q_bytes));
        emit_kv_stage_loads(&mut ptx, "%r47", "%r46");
        ptx.push_str("    cp.async.commit_group;\n");
        ptx.push_str("    add.u32 %r46, %r46, 16;\n\n");

        ptx.push_str("$famw_loop:\n");
        ptx.push_str("    setp.ge.u32 %p3, %r28, %r27;\n");
        ptx.push_str("    @%p3 bra $famw_done;\n");

        // Ensure previous iteration finished reading stage_w before overwriting it
        ptx.push_str("    bar.sync 0;\n");
        ptx.push_str("    setp.lt.u32 %p4, %r46, %r27;\n");
        ptx.push_str("    @!%p4 bra $famw_skip_pref;\n");
        ptx.push_str(&format!("    shl.b32 %r47, %r45, {};\n", stage_shift));
        ptx.push_str(&format!("    add.u32 %r47, %r47, {};\n", smem_q_bytes));
        ptx.push_str("    add.u32 %r47, %r10, %r47;\n");
        emit_kv_stage_loads(&mut ptx, "%r47", "%r46");
        ptx.push_str("    cp.async.commit_group;\n");
        ptx.push_str("    cp.async.wait_group 1;\n");
        ptx.push_str("    add.u32 %r46, %r46, 16;\n");
        ptx.push_str("    xor.b32 %r45, %r45, 1;\n");
        ptx.push_str("    bra $famw_ready;\n");
        ptx.push_str("$famw_skip_pref:\n");
        ptx.push_str("    cp.async.wait_group 0;\n");
        ptx.push_str("$famw_ready:\n");
        ptx.push_str("    bar.sync 0;\n\n");

        ptx.push_str(&format!("    shl.b32 %r47, %r44, {};\n", stage_shift));
        ptx.push_str(&format!("    add.u32 %r47, %r47, {};\n", smem_q_bytes));
        ptx.push_str("    add.u32 %r47, %r10, %r47;\n");

        for i in 0..8 {
            ptx.push_str(&format!("    mov.f32 %s{}, 0f00000000;\n", i));
        }
        for kc in 0..k_chunks {
            ptx.push_str(&format!("    add.u32 %r31, %r15, {};\n", kc * 32));
            ptx.push_str("    add.u32 %r32, %r52, %r31;\n");
            ptx.push_str("    add.u32 %r33, %r47, %r31;\n");
            ptx.push_str(
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%r32];\n",
            );
            ptx.push_str(
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0, %b1, %b2, %b3}, [%r33];\n",
            );
            ptx.push_str("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%s0, %s1, %s2, %s3}, {%a0, %a1, %a2, %a3}, {%b0, %b2}, {%s0, %s1, %s2, %s3};\n");
            ptx.push_str("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%s4, %s5, %s6, %s7}, {%a0, %a1, %a2, %a3}, {%b1, %b3}, {%s4, %s5, %s6, %s7};\n");
        }

        for i in 0..8 {
            ptx.push_str(&format!("    mul.f32 %s{i}, %s{i}, %f4;\n"));
        }
        ptx.push_str("    add.u32 %r34, %r3, %r11;\n");
        ptx.push_str("    add.u32 %r35, %r34, 8;\n");
        ptx.push_str("    add.u32 %r36, %r28, %r12;\n");
        ptx.push_str("    add.u32 %r37, %r36, 1;\n");
        ptx.push_str("    add.u32 %r38, %r36, 8;\n");
        ptx.push_str("    add.u32 %r39, %r36, 9;\n");

        let mask_cases = [
            (0, "%r34", "%r36"),
            (1, "%r34", "%r37"),
            (2, "%r35", "%r36"),
            (3, "%r35", "%r37"),
            (4, "%r34", "%r38"),
            (5, "%r34", "%r39"),
            (6, "%r35", "%r38"),
            (7, "%r35", "%r39"),
        ];
        for (idx, rrow, rcol) in mask_cases {
            ptx.push_str(&format!("    setp.ge.u32 %p5, {rcol}, %r1;\n"));
            if config.is_causal {
                ptx.push_str(&format!("    setp.gt.u32 %p6, {rcol}, {rrow};\n"));
                ptx.push_str("    or.pred %p5, %p5, %p6;\n");
            }
            ptx.push_str(&format!("    @%p5 mov.f32 %s{idx}, 0fFF800000;\n"));
        }

        ptx.push_str("    max.f32 %f6, %s0, %s1;\n");
        ptx.push_str("    max.f32 %f7, %s4, %s5;\n");
        ptx.push_str("    max.f32 %f6, %f6, %f7;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f6, 1, 0x1f, 0xffffffff;\n");
        ptx.push_str("    max.f32 %f6, %f6, %f8;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f6, 2, 0x1f, 0xffffffff;\n");
        ptx.push_str("    max.f32 %f6, %f6, %f8;\n");

        ptx.push_str("    max.f32 %f9, %s2, %s3;\n");
        ptx.push_str("    max.f32 %f10, %s6, %s7;\n");
        ptx.push_str("    max.f32 %f9, %f9, %f10;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f9, 1, 0x1f, 0xffffffff;\n");
        ptx.push_str("    max.f32 %f9, %f9, %f8;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f9, 2, 0x1f, 0xffffffff;\n");
        ptx.push_str("    max.f32 %f9, %f9, %f8;\n");

        ptx.push_str("    max.f32 %f11, %f0, %f6;\n");
        ptx.push_str("    sub.f32 %f12, %f0, %f11;\n");
        ptx.push_str("    mul.f32 %f12, %f12, %f5;\n");
        ptx.push_str("    ex2.approx.f32 %f12, %f12;\n");
        ptx.push_str("    setp.eq.f32 %p6, %f0, 0fFF800000;\n");
        ptx.push_str("    @%p6 mov.f32 %f12, 0f00000000;\n");

        ptx.push_str("    max.f32 %f13, %f1, %f9;\n");
        ptx.push_str("    sub.f32 %f14, %f1, %f13;\n");
        ptx.push_str("    mul.f32 %f14, %f14, %f5;\n");
        ptx.push_str("    ex2.approx.f32 %f14, %f14;\n");
        ptx.push_str("    setp.eq.f32 %p7, %f1, 0fFF800000;\n");
        ptx.push_str("    @%p7 mov.f32 %f14, 0f00000000;\n");

        for i in 0..8 {
            let mreg = if i % 4 < 2 { "%f11" } else { "%f13" };
            ptx.push_str(&format!("    setp.eq.f32 %p8, %s{}, 0fFF800000;\n", i));
            ptx.push_str(&format!("    sub.f32 %f15, %s{}, {};\n", i, mreg));
            ptx.push_str("    mul.f32 %f15, %f15, %f5;\n");
            ptx.push_str("    ex2.approx.f32 %f15, %f15;\n");
            ptx.push_str("    @%p8 mov.f32 %f15, 0f00000000;\n");
            ptx.push_str(&format!("    mov.f32 %s{}, %f15;\n", i));
        }

        ptx.push_str("    add.f32 %f16, %s0, %s1;\n");
        ptx.push_str("    add.f32 %f17, %s4, %s5;\n");
        ptx.push_str("    add.f32 %f16, %f16, %f17;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f16, 1, 0x1f, 0xffffffff;\n");
        ptx.push_str("    add.f32 %f16, %f16, %f8;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f16, 2, 0x1f, 0xffffffff;\n");
        ptx.push_str("    add.f32 %f16, %f16, %f8;\n");

        ptx.push_str("    add.f32 %f18, %s2, %s3;\n");
        ptx.push_str("    add.f32 %f19, %s6, %s7;\n");
        ptx.push_str("    add.f32 %f18, %f18, %f19;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f18, 1, 0x1f, 0xffffffff;\n");
        ptx.push_str("    add.f32 %f18, %f18, %f8;\n");
        ptx.push_str("    shfl.sync.bfly.b32 %f8, %f18, 2, 0x1f, 0xffffffff;\n");
        ptx.push_str("    add.f32 %f18, %f18, %f8;\n");

        ptx.push_str("    fma.rn.f32 %f2, %f2, %f12, %f16;\n");
        ptx.push_str("    fma.rn.f32 %f3, %f3, %f14, %f18;\n");
        ptx.push_str("    mov.f32 %f0, %f11;\n");
        ptx.push_str("    mov.f32 %f1, %f13;\n");

        for h_idx in 0..(k_chunks * 2) {
            let base = h_idx * 4;
            ptx.push_str(&format!("    mul.f32 %o{0}, %o{0}, %f12;\n", base));
            ptx.push_str(&format!("    mul.f32 %o{0}, %o{0}, %f12;\n", base + 1));
            ptx.push_str(&format!("    mul.f32 %o{0}, %o{0}, %f14;\n", base + 2));
            ptx.push_str(&format!("    mul.f32 %o{0}, %o{0}, %f14;\n", base + 3));
        }

        for (ai, (lo, hi)) in [(0, (0, 1)), (1, (2, 3)), (2, (4, 5)), (3, (6, 7))] {
            ptx.push_str(&format!("    cvt.rn.f16.f32 %h0, %s{};\n", lo));
            ptx.push_str(&format!("    cvt.rn.f16.f32 %h1, %s{};\n", hi));
            ptx.push_str(&format!("    mov.b32 %a{}, {{%h0, %h1}};\n", ai));
        }

        for dc in 0..k_chunks {
            ptx.push_str(&format!(
                "    add.u32 %r40, %r15, {};\n",
                kv_tile_bytes + dc * 32
            ));
            ptx.push_str("    add.u32 %r40, %r47, %r40;\n");
            ptx.push_str("    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%b0, %b1, %b2, %b3}, [%r40];\n");
            let o0 = (dc * 2) * 4;
            let o1 = (dc * 2 + 1) * 4;
            ptx.push_str(&format!(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%o{}, %o{}, %o{}, %o{}}};\n",
                o0, o0 + 1, o0 + 2, o0 + 3, o0, o0 + 1, o0 + 2, o0 + 3
            ));
            ptx.push_str(&format!(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%o{}, %o{}, %o{}, %o{}}};\n",
                o1, o1 + 1, o1 + 2, o1 + 3, o1, o1 + 1, o1 + 2, o1 + 3
            ));
        }

        ptx.push_str("    xor.b32 %r44, %r44, 1;\n");
        ptx.push_str("    add.u32 %r28, %r28, 16;\n");
        ptx.push_str("    bra $famw_loop;\n\n");

        ptx.push_str("$famw_done:\n");
        ptx.push_str("    div.rn.f32 %f20, 0f3F800000, %f2;\n");
        ptx.push_str("    div.rn.f32 %f21, 0f3F800000, %f3;\n");
        ptx.push_str("    add.u32 %r34, %r3, %r11;\n");
        ptx.push_str("    add.u32 %r35, %r34, 8;\n");
        ptx.push_str("    setp.lt.u32 %p9, %r34, %r1;\n");
        ptx.push_str("    setp.lt.u32 %p10, %r35, %r1;\n");

        for h_idx in 0..(k_chunks * 2) {
            let base = h_idx * 4;
            ptx.push_str(&format!("    mul.f32 %o{0}, %o{0}, %f20;\n", base));
            ptx.push_str(&format!("    mul.f32 %o{0}, %o{0}, %f20;\n", base + 1));
            ptx.push_str(&format!("    mul.f32 %o{0}, %o{0}, %f21;\n", base + 2));
            ptx.push_str(&format!("    mul.f32 %o{0}, %o{0}, %f21;\n", base + 3));

            ptx.push_str(&format!("    add.u32 %r41, %r12, {};\n", h_idx * 8));
            ptx.push_str("    setp.lt.u32 %p11, %r41, %r2;\n");
            ptx.push_str("    and.pred %p1, %p9, %p11;\n");
            ptx.push_str("    and.pred %p2, %p10, %p11;\n");

            ptx.push_str("    mad.lo.u32 %r42, %r34, %r2, %r7;\n");
            ptx.push_str("    add.u32 %r42, %r42, %r41;\n");
            ptx.push_str("    mul.wide.u32 %rd10, %r42, 4;\n");
            ptx.push_str("    add.u64 %rd10, %rd4, %rd10;\n");
            ptx.push_str(&format!(
                "    @%p1 st.global.v2.f32 [%rd10], {{%o{}, %o{}}};\n",
                base,
                base + 1
            ));

            ptx.push_str("    mad.lo.u32 %r43, %r35, %r2, %r7;\n");
            ptx.push_str("    add.u32 %r43, %r43, %r41;\n");
            ptx.push_str("    mul.wide.u32 %rd11, %r43, 4;\n");
            ptx.push_str("    add.u64 %rd11, %rd4, %rd11;\n");
            ptx.push_str(&format!(
                "    @%p2 st.global.v2.f32 [%rd11], {{%o{}, %o{}}};\n",
                base + 2,
                base + 3
            ));
        }

        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");
        ptx
    }

    /// Fused `ResidualAdd + RMSNorm`: updates `x[row, i] += res[row, i]` in place and writes
    /// `out[row, i] = x[row, i] * rsqrt(mean(x^2) + eps) * w[i]`.
    /// Grid: `(num_rows, 1, 1)`, Block: `(256, 1, 1)`.
    pub fn emit_residual_rmsnorm(&self, kernel_name: &str, config: &RMSNormConfig) -> String {
        let mut ptx = String::with_capacity(2048);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_x,\n");
        ptx.push_str("    .param .u64 param_res,\n");
        ptx.push_str("    .param .u64 param_w,\n");
        ptx.push_str("    .param .u64 param_out,\n");
        ptx.push_str("    .param .u32 param_hidden\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 256, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .shared .align 4 .f32 smem[8];\n");
        ptx.push_str("    .reg .pred %p<4>;\n");
        ptx.push_str("    .reg .b32 %r<12>;\n");
        ptx.push_str("    .reg .b64 %rd<12>;\n");
        ptx.push_str("    .reg .f32 %f<12>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_x];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_res];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_w];\n");
        ptx.push_str("    ld.param.u64 %rd4, [param_out];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_hidden];\n\n");

        ptx.push_str("    mov.u32 %r2, %ctaid.x;\n");
        ptx.push_str("    mul.lo.u32 %r3, %r2, %r1;\n");
        ptx.push_str("    mov.u32 %r4, %tid.x;\n");
        ptx.push_str("    mov.f32 %f0, 0f00000000;\n");
        ptx.push_str("    mov.u32 %r5, %r4;\n");

        ptx.push_str("$rr_sum:\n");
        ptx.push_str("    setp.ge.u32 %p1, %r5, %r1;\n");
        ptx.push_str("    @%p1 bra $rr_reduce;\n");
        ptx.push_str("    add.u32 %r6, %r3, %r5;\n");
        ptx.push_str("    mul.wide.u32 %rd5, %r6, 4;\n");
        ptx.push_str("    add.u64 %rd6, %rd1, %rd5;\n");
        ptx.push_str("    add.u64 %rd7, %rd2, %rd5;\n");
        ptx.push_str("    ld.global.f32 %f1, [%rd6];\n");
        ptx.push_str("    ld.global.f32 %f2, [%rd7];\n");
        ptx.push_str("    add.f32 %f1, %f1, %f2;\n");
        ptx.push_str("    st.global.f32 [%rd6], %f1;\n");
        ptx.push_str("    fma.rn.f32 %f0, %f1, %f1, %f0;\n");
        ptx.push_str("    add.u32 %r5, %r5, 256;\n");
        ptx.push_str("    bra $rr_sum;\n\n");

        ptx.push_str("$rr_reduce:\n");
        for offset in [16, 8, 4, 2, 1] {
            ptx.push_str(&format!(
                "    shfl.sync.bfly.b32 %f3, %f0, {offset}, 0x1f, 0xffffffff;\n"
            ));
            ptx.push_str("    add.f32 %f0, %f0, %f3;\n");
        }
        ptx.push_str("    shr.u32 %r7, %r4, 5;\n");
        ptx.push_str("    and.b32 %r8, %r4, 31;\n");
        ptx.push_str("    setp.eq.u32 %p2, %r8, 0;\n");
        ptx.push_str("    mul.lo.u32 %r9, %r7, 4;\n");
        ptx.push_str("    mov.u32 %r10, smem;\n");
        ptx.push_str("    add.u32 %r9, %r9, %r10;\n");
        ptx.push_str("    @%p2 st.shared.f32 [%r9], %f0;\n");
        ptx.push_str("    bar.sync 0;\n");

        ptx.push_str("    setp.eq.u32 %p3, %r4, 0;\n");
        ptx.push_str("    @!%p3 bra $rr_wait;\n");
        ptx.push_str("    mov.f32 %f4, 0f00000000;\n");
        for w in 0..8 {
            ptx.push_str(&format!("    ld.shared.f32 %f5, [smem+{}];\n", w * 4));
            ptx.push_str("    add.f32 %f4, %f4, %f5;\n");
        }
        ptx.push_str("    cvt.rn.f32.u32 %f6, %r1;\n");
        ptx.push_str("    div.rn.f32 %f4, %f4, %f6;\n");
        ptx.push_str(&format!(
            "    add.f32 %f4, %f4, 0f{:08X};\n",
            config.eps.to_bits()
        ));
        ptx.push_str("    rsqrt.approx.f32 %f4, %f4;\n");
        ptx.push_str("    st.shared.f32 [smem], %f4;\n");
        ptx.push_str("$rr_wait:\n");
        ptx.push_str("    bar.sync 0;\n");
        ptx.push_str("    ld.shared.f32 %f7, [smem];\n\n");

        ptx.push_str("    mov.u32 %r5, %r4;\n");
        ptx.push_str("$rr_norm:\n");
        ptx.push_str("    setp.ge.u32 %p1, %r5, %r1;\n");
        ptx.push_str("    @%p1 bra $rr_done;\n");
        ptx.push_str("    add.u32 %r6, %r3, %r5;\n");
        ptx.push_str("    mul.wide.u32 %rd5, %r6, 4;\n");
        ptx.push_str("    mul.wide.u32 %rd8, %r5, 4;\n");
        ptx.push_str("    add.u64 %rd6, %rd1, %rd5;\n");
        ptx.push_str("    add.u64 %rd9, %rd3, %rd8;\n");
        ptx.push_str("    add.u64 %rd10, %rd4, %rd5;\n");
        ptx.push_str("    ld.global.f32 %f8, [%rd6];\n");
        ptx.push_str("    ld.global.f32 %f9, [%rd9];\n");
        ptx.push_str("    mul.f32 %f8, %f8, %f7;\n");
        ptx.push_str("    mul.f32 %f8, %f8, %f9;\n");
        ptx.push_str("    st.global.f32 [%rd10], %f8;\n");
        ptx.push_str("    add.u32 %r5, %r5, 256;\n");
        ptx.push_str("    bra $rr_norm;\n\n");

        ptx.push_str("$rr_done:\n");
        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");
        ptx
    }

    /// Cast FP32 buffer to FP16 buffer (`out[i] = f16(in[i])`), used after Split-K FP32 reduction.
    /// Grid: `(ceil_div(n, 256), 1, 1)`, Block: `(256, 1, 1)`.
    pub fn emit_cast_f32_to_f16(&self, kernel_name: &str) -> String {
        let mut ptx = String::with_capacity(1024);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");
        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_in,\n");
        ptx.push_str("    .param .u64 param_out,\n");
        ptx.push_str("    .param .u32 param_n\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 256, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .reg .pred %p<2>;\n");
        ptx.push_str("    .reg .b16 %h<2>;\n");
        ptx.push_str("    .reg .b32 %r<5>;\n");
        ptx.push_str("    .reg .b64 %rd<6>;\n");
        ptx.push_str("    .reg .f32 %f<2>;\n\n");
        ptx.push_str("    ld.param.u64 %rd1, [param_in];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_out];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_n];\n");
        ptx.push_str("    mov.u32 %r2, %ctaid.x;\n");
        ptx.push_str("    mov.u32 %r3, %tid.x;\n");
        ptx.push_str("    mad.lo.u32 %r4, %r2, 256, %r3;\n");
        ptx.push_str("    setp.ge.u32 %p1, %r4, %r1;\n");
        ptx.push_str("    @%p1 bra $c16_done;\n");
        ptx.push_str("    mul.wide.u32 %rd3, %r4, 4;\n");
        ptx.push_str("    add.u64 %rd4, %rd1, %rd3;\n");
        ptx.push_str("    ld.global.f32 %f1, [%rd4];\n");
        ptx.push_str("    cvt.rn.f16.f32 %h1, %f1;\n");
        ptx.push_str("    mul.wide.u32 %rd3, %r4, 2;\n");
        ptx.push_str("    add.u64 %rd5, %rd2, %rd3;\n");
        ptx.push_str("    st.global.u16 [%rd5], %h1;\n");
        ptx.push_str("$c16_done:\n");
        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");
        ptx
    }

    /// In-place NeoX-style RoPE on FP32 `x[num_heads, head_dim]`.
    /// Grid: `(num_heads, 1, 1)`, Block: `(128, 1, 1)`.
    pub fn emit_rope_neox(&self, kernel_name: &str, theta: f32) -> String {
        let log2_theta = theta.log2();
        let mut ptx = String::with_capacity(2048);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");
        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_x,\n");
        ptx.push_str("    .param .u32 param_head_dim,\n");
        ptx.push_str("    .param .u32 param_pos\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 128, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .reg .pred %p<2>;\n");
        ptx.push_str("    .reg .b32 %r<10>;\n");
        ptx.push_str("    .reg .b64 %rd<6>;\n");
        ptx.push_str("    .reg .f32 %f<14>;\n\n");
        ptx.push_str("    ld.param.u64 %rd1, [param_x];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_head_dim];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_pos];\n");
        ptx.push_str("    mov.u32 %r3, %ctaid.x;\n"); // head_idx
        ptx.push_str("    shr.u32 %r4, %r1, 1;\n"); // half_dim
        ptx.push_str("    mul.lo.u32 %r5, %r3, %r1;\n"); // head_base
        ptx.push_str("    cvt.rn.f32.u32 %f1, %r1;\n"); // f_head_dim
        ptx.push_str("    cvt.rn.f32.u32 %f2, %r2;\n"); // f_pos
        ptx.push_str(&format!(
            "    mov.f32 %f3, 0f{:08X};\n",
            (-2.0f32 * log2_theta).to_bits()
        ));
        ptx.push_str("    div.rn.f32 %f3, %f3, %f1;\n"); // (-2 * log2(theta)) / head_dim
        ptx.push_str("    mov.u32 %r6, %tid.x;\n");
        ptx.push_str("$rope_loop:\n");
        ptx.push_str("    setp.ge.u32 %p1, %r6, %r4;\n");
        ptx.push_str("    @%p1 bra $rope_done;\n");
        ptx.push_str("    cvt.rn.f32.u32 %f4, %r6;\n");
        ptx.push_str("    mul.f32 %f4, %f4, %f3;\n");
        ptx.push_str("    ex2.approx.f32 %f5, %f4;\n");
        ptx.push_str("    mul.f32 %f6, %f2, %f5;\n");
        ptx.push_str("    cos.approx.f32 %f7, %f6;\n");
        ptx.push_str("    sin.approx.f32 %f8, %f6;\n");
        ptx.push_str("    add.u32 %r7, %r5, %r6;\n");
        ptx.push_str("    add.u32 %r8, %r7, %r4;\n");
        ptx.push_str("    mul.wide.u32 %rd2, %r7, 4;\n");
        ptx.push_str("    mul.wide.u32 %rd3, %r8, 4;\n");
        ptx.push_str("    add.u64 %rd4, %rd1, %rd2;\n");
        ptx.push_str("    add.u64 %rd5, %rd1, %rd3;\n");
        ptx.push_str("    ld.global.f32 %f9,  [%rd4];\n");
        ptx.push_str("    ld.global.f32 %f10, [%rd5];\n");
        ptx.push_str("    mul.f32 %f11, %f9, %f7;\n");
        ptx.push_str("    mul.f32 %f12, %f10, %f8;\n");
        ptx.push_str("    sub.f32 %f11, %f11, %f12;\n");
        ptx.push_str("    mul.f32 %f12, %f10, %f7;\n");
        ptx.push_str("    fma.rn.f32 %f12, %f9, %f8, %f12;\n");
        ptx.push_str("    st.global.f32 [%rd4], %f11;\n");
        ptx.push_str("    st.global.f32 [%rd5], %f12;\n");
        ptx.push_str("    add.u32 %r6, %r6, 128;\n");
        ptx.push_str("    bra $rope_loop;\n");
        ptx.push_str("$rope_done:\n");
        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");
        ptx
    }

    /// Fused epilogue kernel: `out[r, c] = act(x[r, c] + bias[c]) + residual[r, c]`.
    /// Grid: `(ceil_div(m * n, 256), 1, 1)`, Block: `(256, 1, 1)`.
    pub fn emit_epilogue_bias_act_res(
        &self,
        kernel_name: &str,
        activation: Activation,
        has_bias: bool,
        has_residual: bool,
    ) -> String {
        let mut ptx = String::with_capacity(2048);
        ptx.push_str(".version 8.0\n");
        ptx.push_str(&format!(".target sm_{}\n", self.target_sm));
        ptx.push_str(".address_size 64\n\n");
        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_x,\n");
        ptx.push_str("    .param .u64 param_bias,\n");
        ptx.push_str("    .param .u64 param_res,\n");
        ptx.push_str("    .param .u64 param_out,\n");
        ptx.push_str("    .param .u32 param_m,\n");
        ptx.push_str("    .param .u32 param_n\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 256, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .reg .pred %p<2>;\n");
        ptx.push_str("    .reg .b32 %r<8>;\n");
        ptx.push_str("    .reg .b64 %rd<10>;\n");
        ptx.push_str("    .reg .f32 %f<5>;\n");
        ptx.push_str("    .reg .f32 %act_t;\n\n");
        ptx.push_str("    ld.param.u64 %rd1, [param_x];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_bias];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_res];\n");
        ptx.push_str("    ld.param.u64 %rd4, [param_out];\n");
        ptx.push_str("    ld.param.u32 %r1,  [param_m];\n");
        ptx.push_str("    ld.param.u32 %r2,  [param_n];\n");
        ptx.push_str("    mul.lo.u32 %r3, %r1, %r2;\n");
        ptx.push_str("    mov.u32 %r4, %ctaid.x;\n");
        ptx.push_str("    mov.u32 %r5, %tid.x;\n");
        ptx.push_str("    mad.lo.u32 %r6, %r4, 256, %r5;\n");
        ptx.push_str("    setp.ge.u32 %p1, %r6, %r3;\n");
        ptx.push_str("    @%p1 bra $ep_done;\n");
        ptx.push_str("    mul.wide.u32 %rd5, %r6, 4;\n");
        ptx.push_str("    add.u64 %rd6, %rd1, %rd5;\n");
        ptx.push_str("    ld.global.f32 %f0, [%rd6];\n");
        if has_bias {
            ptx.push_str("    rem.u32 %r7, %r6, %r2;\n");
            ptx.push_str("    mul.wide.u32 %rd7, %r7, 4;\n");
            ptx.push_str("    add.u64 %rd7, %rd2, %rd7;\n");
            ptx.push_str("    ld.global.f32 %f1, [%rd7];\n");
            ptx.push_str("    add.f32 %f0, %f0, %f1;\n");
        }
        Self::emit_activation(&mut ptx, &["%f0".to_string()], "%act_t", activation);
        if has_residual {
            ptx.push_str("    add.u64 %rd8, %rd3, %rd5;\n");
            ptx.push_str("    ld.global.f32 %f2, [%rd8];\n");
            ptx.push_str("    add.f32 %f0, %f0, %f2;\n");
        }
        ptx.push_str("    add.u64 %rd9, %rd4, %rd5;\n");
        ptx.push_str("    st.global.f32 [%rd9], %f0;\n");
        ptx.push_str("$ep_done:\n");
        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");
        ptx
    }

    /// Hopper (`sm_90a`) TMA (`cp.async.bulk.tensor.2d`) + Warpgroup MMA (`wgmma.mma_async.m64n64k16`) kernel.
    /// Emits PTX ISA 8.4 targeting `sm_90a` with `mbarrier` synchronization for asynchronous tensor loads.
    pub fn emit_hopper_wgmma_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        assert!(
            self.target_sm >= 90,
            "Hopper TMA/WGMMA requires sm_90+, got sm_{}",
            self.target_sm
        );
        let mma_ty = if config.a_dtype == DType::BF16 {
            "bf16"
        } else {
            "f16"
        };
        let mut ptx = String::with_capacity(4096);
        ptx.push_str(".version 8.4\n");
        ptx.push_str(".target sm_90a\n");
        ptx.push_str(".address_size 64\n\n");

        ptx.push_str(&format!(".visible .entry {}(\n", kernel_name));
        ptx.push_str("    .param .u64 param_tma_a,\n");
        ptx.push_str("    .param .u64 param_tma_b,\n");
        ptx.push_str("    .param .u64 param_c,\n");
        ptx.push_str("    .param .u32 param_m,\n");
        ptx.push_str("    .param .u32 param_n,\n");
        ptx.push_str("    .param .u32 param_k\n");
        ptx.push_str(")\n");
        ptx.push_str(".maxntid 128, 1, 1\n");
        ptx.push_str("{\n");
        ptx.push_str("    .shared .align 128 .b8 smem_a[2048];\n");
        ptx.push_str("    .shared .align 128 .b8 smem_b[2048];\n");
        ptx.push_str("    .shared .align 8 .b64 mbar;\n");
        ptx.push_str("    .reg .pred %p<4>;\n");
        ptx.push_str("    .reg .f32 %d<32>;\n");
        ptx.push_str("    .reg .f32 %act_t;\n");
        ptx.push_str("    .reg .b32 %r<16>;\n");
        ptx.push_str("    .reg .b64 %rd<12>;\n\n");

        ptx.push_str("    ld.param.u64 %rd1, [param_tma_a];\n");
        ptx.push_str("    ld.param.u64 %rd2, [param_tma_b];\n");
        ptx.push_str("    ld.param.u64 %rd3, [param_c];\n");
        ptx.push_str("    ld.param.u32 %r1, [param_m];\n");
        ptx.push_str("    ld.param.u32 %r2, [param_n];\n");
        ptx.push_str("    ld.param.u32 %r3, [param_k];\n\n");

        for i in 0..32 {
            ptx.push_str(&format!("    mov.f32 %d{}, 0f00000000;\n", i));
        }
        ptx.push_str("    mov.u32 %r4, %tid.x;\n");
        ptx.push_str("    setp.eq.u32 %p1, %r4, 0;\n");
        ptx.push_str("    @%p1 mbarrier.init.shared.b64 [mbar], 1;\n");
        ptx.push_str("    bar.sync 0;\n\n");

        ptx.push_str("    mov.u32 %r5, 0;\n");
        ptx.push_str("    mov.u32 %r6, 0;\n");
        ptx.push_str("$hopper_k_loop:\n");
        ptx.push_str("    setp.ge.u32 %p2, %r5, %r3;\n");
        ptx.push_str("    @%p2 bra $hopper_done;\n");

        ptx.push_str("    @%p1 mbarrier.arrive.expect_tx.shared.b64 _, [mbar], 4096;\n");
        ptx.push_str("    @%p1 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [smem_a], [%rd1, {%r5, 0}], [mbar];\n");
        ptx.push_str("    @%p1 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [smem_b], [%rd2, {%r5, 0}], [mbar];\n");
        ptx.push_str("$hopper_wait:\n");
        ptx.push_str("    mbarrier.try_wait.parity.shared.b64 %p3, [mbar], %r6;\n");
        ptx.push_str("    @!%p3 bra $hopper_wait;\n");
        ptx.push_str("    xor.b32 %r6, %r6, 1;\n\n");

        ptx.push_str("    mov.u64 %rd4, smem_a;\n");
        ptx.push_str("    mov.u64 %rd5, smem_b;\n");
        ptx.push_str("    wgmma.fence.sync.aligned;\n");
        ptx.push_str(&format!(
            "    wgmma.mma_async.sync.aligned.m64n64k16.f32.{0}.{0} {{%d0, %d1, %d2, %d3, %d4, %d5, %d6, %d7, %d8, %d9, %d10, %d11, %d12, %d13, %d14, %d15, %d16, %d17, %d18, %d19, %d20, %d21, %d22, %d23, %d24, %d25, %d26, %d27, %d28, %d29, %d30, %d31}}, %rd4, %rd5, 1, 1, 1, 0, 0;\n",
            mma_ty
        ));
        ptx.push_str("    wgmma.commit_group.sync.aligned;\n");
        ptx.push_str("    wgmma.wait_group.sync.aligned 0;\n");
        ptx.push_str("    add.u32 %r5, %r5, 16;\n");
        ptx.push_str("    bra $hopper_k_loop;\n\n");

        ptx.push_str("$hopper_done:\n");
        let acc_regs: Vec<String> = (0..32).map(|i| format!("%d{i}")).collect();
        Self::emit_activation(&mut ptx, &acc_regs, "%act_t", config.activation);
        ptx.push_str("    ret;\n");
        ptx.push_str("}\n");
        ptx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_async_cp_pipeline_emitted_for_sm80_plus() {
        let gen = PtxGenerator::new(86);
        let cfg_64 = GemmConfig {
            use_tensor_cores: true,
            block_m: 64,
            block_n: 64,
            ..GemmConfig::default()
        };
        let ptx64 = gen.emit_tensor_core_gemm("gemm_async_64", &cfg_64);
        assert!(ptx64.contains(".target sm_86"));
        assert!(ptx64.contains(".maxntid 128, 1, 1"));
        assert!(ptx64.contains(".shared .align 16 .b8 smem[12288]"));
        assert!(ptx64.contains("cp.async.cg.shared.global"));
        assert!(ptx64.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"));
        assert!(ptx64.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"));

        let cfg_16 = GemmConfig {
            use_tensor_cores: true,
            block_m: 16,
            block_n: 16,
            ..GemmConfig::default()
        };
        let ptx16 = gen.emit_tensor_core_gemm("gemm_async_16", &cfg_16);
        assert!(ptx16.contains(".shared .align 16 .b8 smem[2048]"));
        assert!(ptx16.contains("wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32"));
    }

    #[test]
    fn test_sync_fallback_for_pre_ampere() {
        let gen = PtxGenerator::new(75);
        let cfg = GemmConfig {
            use_tensor_cores: true,
            ..GemmConfig::default()
        };
        let ptx = gen.emit_tensor_core_gemm("gemm_sync", &cfg);
        assert!(ptx.contains(".target sm_75"));
        assert!(!ptx.contains("cp.async"));
        assert!(ptx.contains("wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32"));
    }

    #[test]
    fn test_flash_attention_2_online_softmax_ptx() {
        let cfg = FlashAttentionConfig {
            batch_size: 1,
            num_heads: 4,
            seq_len: 128,
            head_dim: 64,
            is_causal: true,
        };
        let module = KernelModule::with_flash_attention("flash_attn_v2", cfg);
        let ptx = PtxGenerator::new(86).compile(&module);
        assert!(ptx.contains(".visible .entry flash_attn_v2"));
        assert!(ptx.contains("smem_red[256]"));
        assert!(ptx.contains("ex2.approx.f32"));
        assert!(ptx.contains("min.u32 %r9, %r1, %r10"));
        assert!(ptx.contains("div.rn.f32"));
    }

    #[test]
    fn test_fp8_tensor_core_ada_hopper() {
        let cfg = GemmConfig {
            use_tensor_cores: true,
            a_dtype: DType::F8E4M3,
            b_dtype: DType::F8E4M3,
            ..GemmConfig::default()
        };
        let ptx_ada = PtxGenerator::new(89).emit_tensor_core_gemm("gemm_fp8", &cfg);
        assert!(ptx_ada.contains(".target sm_89"));
        assert!(ptx_ada.contains("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"));

        let cfg_e5m2 = GemmConfig {
            a_dtype: DType::F8E5M2,
            b_dtype: DType::F8E5M2,
            ..cfg
        };
        let ptx_hopper = PtxGenerator::new(90).emit_tensor_core_gemm("gemm_fp8_e5m2", &cfg_e5m2);
        assert!(ptx_hopper.contains(".target sm_90"));
        assert!(ptx_hopper.contains("mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32"));
    }

    #[test]
    fn test_sigmoid_swish_gelu_scale_exponent_by_log2e() {
        let gen = PtxGenerator::new(86);
        for act in [Activation::Sigmoid, Activation::Swish, Activation::GELU] {
            let cfg = GemmConfig {
                activation: act,
                ..GemmConfig::default()
            };
            let ptx = gen.emit_tiled_gemm("act_gemm", &cfg);
            // ex2 is base-2: the argument must be pre-multiplied by (a multiple of) log2(e)
            let has_scale = ptx.contains("0fBFB8AA3B") || ptx.contains("0fC01D265F");
            assert!(has_scale, "{act:?} epilogue is missing the log2(e) scale");
            assert!(ptx.contains("ex2.approx.f32"));
        }
    }

    #[test]
    fn test_tensor_core_kernels_apply_every_activation() {
        for act in [Activation::GELU, Activation::Sigmoid, Activation::Swish] {
            for (bm, sm) in [(16usize, 86u32), (64, 86), (16, 75)] {
                let cfg = GemmConfig {
                    use_tensor_cores: true,
                    block_m: bm,
                    block_n: bm,
                    activation: act,
                    ..GemmConfig::default()
                };
                let ptx = PtxGenerator::new(sm).emit_tensor_core_gemm("tc_act", &cfg);
                assert!(
                    ptx.contains("ex2.approx.f32"),
                    "{act:?} was silently dropped (bm={bm}, sm={sm})"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "sm_89")]
    fn test_fp8_rejected_below_ada() {
        let cfg = GemmConfig {
            use_tensor_cores: true,
            a_dtype: DType::F8E4M3,
            b_dtype: DType::F8E4M3,
            ..GemmConfig::default()
        };
        let _ = PtxGenerator::new(86).emit_tensor_core_gemm("fp8_on_ampere", &cfg);
    }

    #[test]
    fn test_fp8_fragment_order_and_ptx_version() {
        let cfg = GemmConfig {
            use_tensor_cores: true,
            a_dtype: DType::F8E4M3,
            b_dtype: DType::F8E4M3,
            ..GemmConfig::default()
        };
        let ptx = PtxGenerator::new(89).emit_tensor_core_gemm("fp8", &cfg);
        assert!(ptx.contains(".version 8.4"));
        assert!(!ptx.contains("dp4a"));
        // a1 must come from the row 8 below (stride K*8), a2 from k+16 in the same row
        let a1 = ptx.find("ld.global.u32 %a1, [%rd8]").expect("a1 load");
        let a2 = ptx.find("ld.global.u32 %a2, [%rd6]").expect("a2 load");
        assert!(a2 < a1);
    }

    #[test]
    fn test_compile_lowers_rmsnorm_and_swiglu_modules() {
        let gen = PtxGenerator::new(86);
        let mut m = KernelModule::new("rms");
        m.ops.push(TileOp::RMSNorm(RMSNormConfig::default()));
        let ptx = gen.try_compile(&m).unwrap();
        assert!(ptx.contains(".visible .entry rms"));
        assert!(ptx.contains("param_hidden_dim"));

        let mut m = KernelModule::new("swi");
        m.ops.push(TileOp::SwiGLU(SwiGLUConfig::default()));
        assert!(gen.try_compile(&m).unwrap().contains("param_gate"));
    }

    #[test]
    fn test_compile_rejects_empty_module_and_fused_tensor_core_groups() {
        let gen = PtxGenerator::new(86);
        assert!(gen.try_compile(&KernelModule::new("empty")).is_err());

        let tc = GemmConfig {
            use_tensor_cores: true,
            ..GemmConfig::default()
        };
        let mut m = KernelModule::new("fused_tc");
        m.ops.push(TileOp::TileMatMul(tc.clone()));
        m.ops.push(TileOp::TileMatMul(tc));
        assert!(gen.try_compile(&m).is_err());
    }

    #[test]
    fn test_rmsnorm_only_thread0_rewrites_shared_sum() {
        let ptx = PtxGenerator::new(86).emit_rmsnorm("rms", &RMSNormConfig::default());
        let guard = ptx.find("@%p4 bra $rms_inv_done").expect("tid==0 guard");
        let write = ptx.find("rsqrt.approx.f32").expect("rsqrt");
        assert!(guard < write);
        assert!(ptx.contains("$rms_inv_done:"));
    }

    #[test]
    fn test_multiwarp_pipeline_is_race_free_and_zero_fills() {
        let cfg = GemmConfig {
            use_tensor_cores: true,
            block_m: 64,
            block_n: 64,
            ..GemmConfig::default()
        };
        let ptx = PtxGenerator::new(86).emit_tensor_core_gemm("mw", &cfg);
        assert!(!ptx.contains("cvta.shared"));
        assert!(ptx.contains("cp.async.cg.shared.global [%r45], [%rd20], 16, %r58"));
        // barrier between cp.async.wait_group and ldmatrix/next prefetch
        let loop_pos = ptx.find("$mw_loop:").unwrap();
        let loop_body = &ptx[loop_pos..];
        let bar = loop_body.find("bar.sync 0").expect("loop barrier");
        let ldmat = loop_body.find("ldmatrix.sync.aligned").unwrap();
        assert!(bar < ldmat);
        assert!(ptx.contains("cp.async.wait_group 1"));
    }

    #[test]
    fn test_bf16_tensor_core_ptx() {
        let cfg = GemmConfig {
            use_tensor_cores: true,
            a_dtype: DType::BF16,
            b_dtype: DType::BF16,
            ..GemmConfig::default()
        };
        let ptx = PtxGenerator::new(86).emit_tensor_core_gemm("gemm_bf16", &cfg);
        assert!(ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"));
    }

    #[test]
    fn test_flash_attention_gqa_ptx() {
        let cfg = FlashAttentionConfig {
            num_heads: 32,
            head_dim: 64,
            ..FlashAttentionConfig::default()
        };
        let ptx = PtxGenerator::new(86).emit_flash_attention_gqa("fa_gqa", &cfg, 8);
        assert!(ptx.contains("div.u32 %r18, %r5, 4"));
    }

    #[test]
    fn test_hopper_sm90_tma_wgmma_ptx() {
        let cfg = GemmConfig {
            use_tensor_cores: true,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            ..GemmConfig::default()
        };
        let ptx = PtxGenerator::new(90).emit_hopper_wgmma_gemm("hopper_gemm", &cfg);
        assert!(ptx.contains(".target sm_90a"));
        assert!(ptx.contains("cp.async.bulk.tensor.2d.shared::cluster.global.tile"));
        assert!(ptx.contains("mbarrier.init.shared.b64"));
        assert!(ptx.contains("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16"));
    }

    #[test]
    fn test_flash_attention_scale_uses_runtime_head_dim() {
        let cfg = FlashAttentionConfig {
            head_dim: 64,
            ..FlashAttentionConfig::default()
        };
        let ptx = PtxGenerator::new(86).emit_flash_attention("fa", &cfg);
        assert!(ptx.contains("cvt.rn.f32.u32 %f1, %r2"));
        assert!(ptx.contains("rsqrt.approx.f32 %f1, %f1"));
    }

    #[test]
    fn test_int4_tensor_core_ptx() {
        let cfg = GemmConfig {
            use_tensor_cores: true,
            a_dtype: DType::I4,
            b_dtype: DType::I4,
            c_dtype: DType::I32,
            acc_dtype: DType::I32,
            ..GemmConfig::default()
        };
        let ptx = PtxGenerator::new(86).emit_tensor_core_gemm("gemm_int4", &cfg);
        assert!(ptx.contains(".target sm_86"));
        assert!(ptx.contains("mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32"));
    }

    #[test]
    fn test_gemv_decode_ptx_f16_and_f32() {
        let cfg_f16 = GemmConfig {
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            activation: Activation::ReLU,
            ..GemmConfig::default()
        };
        let ptx16 = PtxGenerator::new(86).emit_gemv_decode("gemv_16", &cfg_f16);
        assert!(ptx16.contains("ld.global.u16"));
        assert!(ptx16.contains("cvt.f32.f16"));
        assert!(ptx16.contains("max.f32"));

        let cfg_f32 = GemmConfig::default();
        let ptx32 = PtxGenerator::new(86).emit_gemv_decode("gemv_32", &cfg_f32);
        assert!(ptx32.contains("ld.global.f32"));
        assert!(ptx32.contains("fma.rn.f32"));
    }

    #[test]
    fn test_tiled_gemm_f16_predicated_ptx() {
        let cfg = GemmConfig {
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            ..GemmConfig::default()
        };
        let ptx = PtxGenerator::new(86).emit_tiled_gemm("tiled_16", &cfg);
        assert!(ptx.contains("ld.global.u16"));
        assert!(ptx.contains("cvt.f32.f16"));
        assert!(ptx.contains("st.global.f32"));
    }
}
