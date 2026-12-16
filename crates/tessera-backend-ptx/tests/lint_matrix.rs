//! Whole-backend contract tests: every emitter x target x config either
//! returns a clean, statically-verified kernel or a typed error - never a
//! panic and never malformed PTX.

use std::panic::{catch_unwind, AssertUnwindSafe};
use tessera_backend_ptx::{lint, CompileError, PtxGenerator};
use tessera_ir::{
    Activation, DType, FlashAttentionConfig, GemmConfig, KernelModule, RMSNormConfig, SwiGLUConfig,
    TileOp,
};

const TARGETS: [u32; 8] = [50, 70, 75, 80, 86, 89, 90, 120];

fn gemm_configs() -> Vec<GemmConfig> {
    let mut v = Vec::new();
    for (bm, bn) in [
        (16, 16),
        (32, 32),
        (64, 64),
        (128, 128),
        (64, 128),
        (128, 64),
        (256, 256),
    ] {
        for act in [
            Activation::None,
            Activation::ReLU,
            Activation::GELU,
            Activation::Swish,
        ] {
            for (a, b, tc) in [
                (DType::F32, DType::F32, false),
                (DType::F16, DType::F16, false),
                (DType::F16, DType::F16, true),
                (DType::BF16, DType::BF16, true),
                (DType::F16, DType::BF16, true),
                (DType::F8E4M3, DType::F8E4M3, true),
                (DType::I4, DType::I4, true),
            ] {
                v.push(GemmConfig {
                    block_m: bm,
                    block_n: bn,
                    a_dtype: a,
                    b_dtype: b,
                    activation: act,
                    use_tensor_cores: tc,
                    ..GemmConfig::default()
                });
            }
        }
    }
    v
}

#[test]
fn try_compile_never_panics_and_output_is_always_lint_clean() {
    let mut ok = 0usize;
    let mut err = 0usize;
    for sm in TARGETS {
        let g = PtxGenerator::new(sm);
        for cfg in gemm_configs() {
            let m = KernelModule::with_gemm("k", cfg.clone());
            let r = catch_unwind(AssertUnwindSafe(|| g.try_compile_with_plan(&m)))
                .unwrap_or_else(|_| panic!("try_compile panicked: sm_{sm} {cfg:?}"));
            match r {
                Ok((ptx, plan)) => {
                    ok += 1;
                    let issues = lint::errors(&ptx);
                    assert!(issues.is_empty(), "sm_{sm} {cfg:?}: {issues:?}");
                    let plan = plan.expect("GEMM modules carry a plan");
                    // Plan must agree with what the kernel declares.
                    let (bx, by, bz) = plan.block_dim;
                    let declared = format!(".maxntid {bx}, {by}, {bz}");
                    assert!(
                        ptx.contains(&declared),
                        "sm_{sm} {cfg:?}: plan {plan:?} vs PTX"
                    );
                    assert!(ptx.contains(&format!(".target sm_{sm}")));
                }
                Err(_) => err += 1,
            }
        }
        for h in [1usize, 16, 32, 64, 128, 256, 300] {
            let fa = FlashAttentionConfig {
                head_dim: h,
                ..FlashAttentionConfig::default()
            };
            let m = KernelModule::with_flash_attention("fa", fa.clone());
            let r = catch_unwind(AssertUnwindSafe(|| g.try_compile_typed(&m)))
                .unwrap_or_else(|_| panic!("FA panicked: sm_{sm} hd{h}"));
            if let Ok(ptx) = r {
                assert!(lint::errors(&ptx).is_empty(), "sm_{sm} hd{h}");
            }
            for kv in [0usize, 1, 5, 8, 32] {
                let r = catch_unwind(AssertUnwindSafe(|| {
                    g.try_emit_flash_attention_tc("fa_tc", &fa, kv)
                }))
                .unwrap_or_else(|_| panic!("FA-TC panicked: sm_{sm} hd{h} kv{kv}"));
                if let Ok(ptx) = r {
                    assert!(h <= 64 && sm >= 80 && 32 % kv == 0);
                    assert!(lint::errors(&ptx).is_empty(), "sm_{sm} hd{h} kv{kv}");
                }
            }
        }
        let mut rms = KernelModule::new("rms");
        rms.ops.push(TileOp::RMSNorm(RMSNormConfig::default()));
        assert_eq!(g.try_compile(&rms).is_ok(), sm <= 90);
        let mut sw = KernelModule::new("sw");
        sw.ops.push(TileOp::SwiGLU(SwiGLUConfig::default()));
        assert_eq!(g.try_compile(&sw).is_ok(), sm <= 90);
    }
    assert!(
        ok > 200 && err > 200,
        "matrix should exercise both outcomes: ok={ok} err={err}"
    );
}

#[test]
fn every_raw_emitter_is_lint_clean_on_its_supported_targets() {
    for sm in [80u32, 86, 89, 90] {
        let g = PtxGenerator::new(sm);
        let tc = |bm, bn, dt| GemmConfig {
            use_tensor_cores: true,
            block_m: bm,
            block_n: bn,
            a_dtype: dt,
            b_dtype: dt,
            ..GemmConfig::default()
        };
        let mut kernels: Vec<(String, String)> = Vec::new();
        for dt in [DType::F16, DType::BF16] {
            for (bm, bn) in [(16, 16), (64, 64), (128, 128)] {
                let c = tc(bm, bn, dt);
                kernels.push((
                    format!("tc {bm}x{bn} {dt:?}"),
                    g.emit_tensor_core_gemm("k", &c),
                ));
                if bm >= 64 {
                    kernels.push((
                        format!("mw_ep {bm} {dt:?}"),
                        g.emit_multiwarp_async_gemm_epilogue("k", &c, true, true),
                    ));
                    kernels.push((
                        format!("bk32 {bm} {dt:?}"),
                        g.emit_multiwarp_async_gemm_bk32("k", &c),
                    ));
                }
            }
        }
        let f = GemmConfig {
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            ..GemmConfig::default()
        };
        for cfg in [GemmConfig::default(), f] {
            kernels.push(("tiled".into(), g.emit_tiled_gemm("k", &cfg)));
            kernels.push(("batched".into(), g.emit_batched_tiled_gemm("k", &cfg)));
            kernels.push(("gemv".into(), g.emit_gemv_decode("k", &cfg)));
            kernels.push(("gemv2".into(), g.emit_gemv_decode_v2("k", &cfg)));
        }
        let fa = FlashAttentionConfig {
            head_dim: 64,
            ..FlashAttentionConfig::default()
        };
        kernels.push(("fa".into(), g.emit_flash_attention("k", &fa)));
        kernels.push(("fa_gqa".into(), g.emit_flash_attention_gqa("k", &fa, 8)));
        kernels.push((
            "fa_paged".into(),
            g.emit_flash_attention_paged("k", &fa, 8, 16),
        ));
        kernels.push(("fa_tc".into(), g.emit_flash_attention_tc("k", &fa, 8)));
        for (b, r) in [(false, false), (true, false), (true, true)] {
            kernels.push((format!("linear {b}{r}"), g.emit_linear_bf16_f32("k", b, r)));
        }
        if sm >= 90 {
            kernels.push((
                "wgmma".into(),
                g.emit_hopper_wgmma_gemm("k", &tc(64, 64, DType::F16)),
            ));
        }
        for (name, ptx) in kernels {
            let e = lint::errors(&ptx);
            assert!(e.is_empty(), "sm_{sm} {name}: {e:?}");
        }
    }
}

#[test]
fn hostile_kernel_names_cannot_inject_ptx() {
    let g = PtxGenerator::new(86);
    for name in [
        "",
        "1abc",
        "a b",
        "k(\n) {}\n.visible .entry evil",
        "a;b",
        "é",
    ] {
        let mut m = KernelModule::with_gemm(name, GemmConfig::default());
        m.name = name.to_string();
        assert!(
            matches!(
                g.try_compile_typed(&m),
                Err(CompileError::InvalidKernelName(_))
            ),
            "{name:?}"
        );
    }
}

#[test]
fn unsupported_target_combinations_are_errors_not_panics() {
    let bf16 = GemmConfig {
        use_tensor_cores: true,
        a_dtype: DType::BF16,
        b_dtype: DType::BF16,
        ..GemmConfig::default()
    };
    let e = PtxGenerator::new(75)
        .try_compile_typed(&KernelModule::with_gemm("k", bf16))
        .unwrap_err();
    assert_eq!(
        e,
        CompileError::UnsupportedOnTarget {
            feature: "BF16 tensor-core GEMM".into(),
            sm: 75,
            min_sm: 80
        }
    );
    let fp8 = GemmConfig {
        use_tensor_cores: true,
        a_dtype: DType::F8E4M3,
        b_dtype: DType::F8E4M3,
        ..GemmConfig::default()
    };
    assert!(PtxGenerator::new(86)
        .try_compile(&KernelModule::with_gemm("k", fp8))
        .is_err());
    assert!(PtxGenerator::new(9999)
        .try_compile(&KernelModule::with_gemm("k", GemmConfig::default()))
        .is_err());
}

#[test]
fn plan_grid_covers_the_whole_output_for_every_kernel() {
    for sm in [75u32, 80, 86, 89] {
        let g = PtxGenerator::new(sm);
        for cfg in gemm_configs() {
            if let Ok(plan) = g.plan_gemm(&cfg) {
                for (m, n) in [
                    (1usize, 1usize),
                    (17, 99),
                    (64, 64),
                    (1000, 1000),
                    (4096, 11008),
                ] {
                    let (gx, gy, _) = plan.grid(m, n).unwrap();
                    assert!(
                        gx as usize * plan.tile_n as usize >= n,
                        "n uncovered: {plan:?}"
                    );
                    assert!(
                        gy as usize * plan.tile_m as usize >= m,
                        "m uncovered: {plan:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn linter_catches_corruption_of_a_real_kernel() {
    let cfg = GemmConfig {
        use_tensor_cores: true,
        ..GemmConfig::default()
    };
    let ptx = PtxGenerator::new(86).emit_tensor_core_gemm("k", &cfg);
    assert!(lint::errors(&ptx).is_empty());
    let bad = ptx.replace("$mw_loop:", "$mw_loop_renamed:");
    assert!(lint::errors(&bad)
        .iter()
        .any(|i| i.message.contains("undefined label")));
    let bad = ptx.replace(".reg .pred %p<14>;", ".reg .pred %p<3>;");
    assert!(lint::errors(&bad)
        .iter()
        .any(|i| i.message.contains("out of range")));
    let bad = ptx.replace(".target sm_86", ".target sm_75");
    assert!(lint::errors(&bad)
        .iter()
        .any(|i| i.message.contains("cp.async")));
}

#[test]
fn bk32_and_splitk_reject_tiles_they_do_not_implement() {
    let tc = |bm, bn, dt| GemmConfig {
        use_tensor_cores: true,
        block_m: bm,
        block_n: bn,
        block_k: 32,
        a_dtype: dt,
        b_dtype: dt,
        ..GemmConfig::default()
    };
    let g = PtxGenerator::new(86);
    for (bm, bn) in [(128, 64), (64, 128)] {
        // The BK=16 emitter implements these tiles ...
        assert!(g
            .try_emit_tensor_core_gemm("k", &tc(bm, bn, DType::F16))
            .is_ok());
        // ... the BK=32 / split-K emitters do not, and must not pretend to.
        assert!(matches!(
            g.try_emit_multiwarp_gemm_bk32("k", &tc(bm, bn, DType::F16)),
            Err(CompileError::InvalidConfig(_))
        ));
        assert!(matches!(
            g.try_emit_splitk_multiwarp_gemm("k", &tc(bm, bn, DType::F16), 4),
            Err(CompileError::InvalidConfig(_))
        ));
    }
    for (bm, bn) in [(64, 64), (128, 128)] {
        let cfg = tc(bm, bn, DType::BF16);
        let (ptx, plan) = g.try_emit_multiwarp_gemm_bk32("k", &cfg).unwrap();
        assert!(ptx.contains(&format!("mul.lo.u32 %r4, %r6, {};", plan.tile_m)));
        assert!(ptx.contains(&format!(".maxntid {}, 1, 1", plan.block_dim.0)));
        let (ptx, plan) = g.try_emit_splitk_multiwarp_gemm("k", &cfg, 4).unwrap();
        assert!(ptx.contains(&format!("mul.lo.u32 %r4, %r6, {};", plan.tile_m)));
        assert!(lint::errors(&ptx).is_empty());
    }
    assert!(g
        .try_emit_splitk_multiwarp_gemm("k", &tc(64, 64, DType::F16), 0)
        .is_err());
    assert!(g
        .try_emit_multiwarp_gemm_bk32("1bad", &tc(64, 64, DType::F16))
        .is_err());
    // Pre-Ampere has no multi-warp path at all.
    assert!(PtxGenerator::new(75)
        .try_emit_multiwarp_gemm_bk32("k", &tc(64, 64, DType::F16))
        .is_err());
}

#[test]
fn ptx_analyzer_reports_occupancy_swizzle_and_fused_epilogue_lint() {
    let g = PtxGenerator::new(86);
    let cfg = GemmConfig {
        use_tensor_cores: true,
        block_m: 64,
        block_n: 64,
        block_k: 32,
        a_dtype: DType::F16,
        b_dtype: DType::F16,
        ..GemmConfig::default()
    };
    let (ptx, _) = g.try_emit_multiwarp_gemm_bk32("k_64", &cfg).unwrap();
    let report = g.analyze(&ptx);
    assert!(report.has_swizzle);
    assert!(!report.bank_conflict_risk);
    assert!(!report.spill_risk);
    assert_eq!(report.shared_bytes, 24576);
    assert!(report.est_blocks_per_sm >= 2);
    assert!(report.est_occupancy_pct > 15.0);

    let ep_ptx = g.emit_epilogue_bias_act_res("k_ep", Activation::Swish, true, true);
    assert!(
        lint::errors(&ep_ptx).is_empty(),
        "epilogue lint errors: {:?}",
        lint::errors(&ep_ptx)
    );
}
