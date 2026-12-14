#![no_main]
use libfuzzer_sys::fuzz_target;
use tessera_backend_metal::MetalGenerator;
use tessera_backend_ptx::{lint, PtxGenerator};
use tessera_backend_spirv::SpirvGenerator;
use tessera_ir::{Activation, DType, FlashAttentionConfig, GemmConfig, KernelModule};

fuzz_target!(|data: &[u8]| {
    if data.len() < 8 {
        return;
    }
    let sm = match data[0] % 4 {
        0 => 75,
        1 => 80,
        2 => 86,
        _ => 90,
    };
    let dtype = match data[1] % 5 {
        0 => DType::F16,
        1 if sm >= 80 => DType::BF16,
        2 => DType::F32,
        3 if sm >= 89 => DType::F8E4M3,
        4 if sm >= 80 => DType::I4,
        _ => DType::F16,
    };
    let act = match data[2] % 5 {
        0 => Activation::None,
        1 => Activation::ReLU,
        2 => Activation::GELU,
        3 => Activation::Sigmoid,
        _ => Activation::Swish,
    };
    let is_128 = (data[3] & 1) != 0;
    // Deliberately includes unsupported / rectangular tiles: they must come back
    // as errors, never as a panic or a silently re-tiled kernel.
    const TILES: [usize; 8] = [0, 1, 16, 24, 32, 64, 128, 256];
    let bm = TILES[(data[3] >> 3) as usize % TILES.len()];
    let bn = TILES[(data[3] >> 5) as usize % TILES.len()];
    let cfg = GemmConfig {
        block_m: if data[3] & 0x80 != 0 { bm } else if is_128 { 128 } else { 64 },
        block_n: if data[3] & 0x80 != 0 { bn } else if is_128 { 128 } else { 64 },
        block_k: 16,
        warp_m: 32,
        warp_n: if is_128 { 64 } else { 32 },
        num_threads: if is_128 { 256 } else { 128 },
        a_dtype: dtype,
        b_dtype: dtype,
        c_dtype: DType::F32,
        acc_dtype: DType::F32,
        use_swizzle: (data[3] & 2) != 0,
        use_tensor_cores: (data[3] & 4) != 0,
        activation: if dtype == DType::I4 {
            Activation::None
        } else {
            act
        },
    };

    let ptx_gen = PtxGenerator::new(sm);
    if let Ok((ptx, Some(plan))) =
        ptx_gen.try_compile_with_plan(&KernelModule::with_gemm("fuzz_tc", cfg.clone()))
    {
        // Contract: accepted configs are statically valid and the plan matches the PTX.
        assert!(lint::errors(&ptx).is_empty());
        let (x, y, z) = plan.block_dim;
        assert!(ptx.contains(&format!(".maxntid {x}, {y}, {z}")));
    }
    let _ = ptx_gen.emit_gemv_decode("fuzz_gemv", &cfg);
    if sm >= 90 {
        let _ = ptx_gen.emit_hopper_wgmma_gemm("fuzz_wgmma", &cfg);
    }

    let fa_cfg = FlashAttentionConfig {
        batch_size: ((data[4] % 4) + 1) as usize,
        num_heads: ((data[5] % 8) + 1) as usize,
        seq_len: ((data[6] as usize % 64) + 1) * 16,
        head_dim: 64,
        is_causal: (data[7] & 1) != 0,
    };
    let _ = ptx_gen.emit_flash_attention("fuzz_fa", &fa_cfg);
    let _ = ptx_gen.try_emit_flash_attention_tc("fuzz_fa_tc", &fa_cfg, data[5] as usize % 9);

    let _ = SpirvGenerator::new().emit_vulkan_compute_shader("fuzz_spv", &cfg);
    let _ = MetalGenerator::new().emit_metal_gemm("fuzz_mtl", &cfg);
});
