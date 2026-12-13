mod common;

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera::backend_ptx::PtxGenerator;
use tessera::ir::{fp8_to_f32, Activation, DType, FlashAttentionConfig, GemmConfig};
use tessera::runtime::{KernelCache, KernelCacheKey};
use tessera::weights::{GgufFile, SafetensorsFile};

fn f32_to_bf16_bits(val: f32) -> u16 {
    (val.to_bits() >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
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

fn f16_bits_to_f32(h: u16) -> f32 {
    let s = (h >> 15) & 1;
    let e = (h >> 10) & 0x1f;
    let f = h & 0x03ff;
    if e == 0 {
        if f == 0 {
            return if s == 1 { -0.0 } else { 0.0 };
        }
        return (if s == 1 { -1.0 } else { 1.0 }) * (f as f32 / 1024.0) * 2.0f32.powi(-14);
    } else if e == 31 {
        return if f == 0 {
            if s == 1 {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            }
        } else {
            f32::NAN
        };
    }
    (if s == 1 { -1.0 } else { 1.0 }) * (1.0 + f as f32 / 1024.0) * 2.0f32.powi(e as i32 - 15)
}

#[test]
fn test_kernel_cache_and_async_stream_gemv_decode_gpu() {
    let Some(gpu) = common::gpu_or_skip() else {
        return;
    };

    let cache = KernelCache::new();
    let compile_count = AtomicUsize::new(0);
    let stream = gpu.create_stream(true).expect("stream creation failed");

    // Unaligned LLM decode shape: M = 3, N = 131, K = 77
    let mut m: u32 = 3;
    let mut n: u32 = 131;
    let mut k: u32 = 77;

    let h_a: Vec<u16> = (0..(m * k) as usize)
        .map(|i| f32_to_f16_bits(((i % 11) as f32 - 5.0) * 0.1))
        .collect();
    let h_b: Vec<u16> = (0..(k * n) as usize)
        .map(|i| f32_to_f16_bits(((i % 13) as f32 - 6.0) * 0.1))
        .collect();

    let d_a = gpu.alloc(h_a.len() * 2).unwrap();
    let d_b = gpu.alloc(h_b.len() * 2).unwrap();
    let d_c = gpu.alloc((m * n) as usize * 4).unwrap();
    d_a.upload(&h_a).unwrap();
    d_b.upload(&h_b).unwrap();

    let key = KernelCacheKey::new("gemv", "f16", "1x128_none", gpu.ptx_target_sm());
    let cfg = GemmConfig {
        a_dtype: DType::F16,
        b_dtype: DType::F16,
        activation: Activation::None,
        ..GemmConfig::default()
    };

    let k1 = cache
        .get_or_compile(&gpu, key.clone(), "gemv_decode_f16", || {
            compile_count.fetch_add(1, Ordering::SeqCst);
            PtxGenerator::new(gpu.ptx_target_sm()).emit_gemv_decode("gemv_decode_f16", &cfg)
        })
        .unwrap();
    let k2 = cache
        .get_or_compile(&gpu, key, "gemv_decode_f16", || {
            compile_count.fetch_add(1, Ordering::SeqCst);
            unreachable!("second lookup must hit KernelCache")
        })
        .unwrap();

    assert_eq!(compile_count.load(Ordering::SeqCst), 1);
    assert_eq!(cache.len(), 1);
    assert_eq!(k1.func, k2.func);

    let mut pa = d_a.dptr;
    let mut pb = d_b.dptr;
    let mut pc = d_c.dptr;
    let mut args: [*mut c_void; 6] = [
        &mut pa as *mut _ as *mut c_void,
        &mut pb as *mut _ as *mut c_void,
        &mut pc as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
    ];

    unsafe {
        k2.launch_on_stream(
            (n.div_ceil(128), m, 1),
            (128, 1, 1),
            0,
            stream.stream,
            &mut args,
        )
        .expect("launch_on_stream failed");
    }
    stream.sync().expect("stream.sync failed");

    let mut out = vec![0.0f32; (m * n) as usize];
    d_c.download(&mut out).unwrap();

    for r in 0..m as usize {
        for c in 0..n as usize {
            let mut ref_val = 0.0f32;
            for p in 0..k as usize {
                ref_val += f16_bits_to_f32(h_a[r * k as usize + p])
                    * f16_bits_to_f32(h_b[p * n as usize + c]);
            }
            let diff = (out[r * n as usize + c] - ref_val).abs();
            assert!(
                diff < 1e-2,
                "GEMV mismatch at ({}, {}): gpu={} cpu={} diff={}",
                r,
                c,
                out[r * n as usize + c],
                ref_val,
                diff
            );
        }
    }
}

#[test]
fn test_arbitrary_unaligned_fp16_gemm_gpu() {
    let Some(gpu) = common::gpu_or_skip() else {
        return;
    };

    // Completely unaligned shape: M=19, N=35, K=23
    let mut m: u32 = 19;
    let mut n: u32 = 35;
    let mut k: u32 = 23;

    let h_a: Vec<u16> = (0..(m * k) as usize)
        .map(|i| f32_to_f16_bits(((i % 7) as f32) * 0.1))
        .collect();
    let h_b: Vec<u16> = (0..(k * n) as usize)
        .map(|i| f32_to_f16_bits(((i % 9) as f32) * 0.1))
        .collect();

    let d_a = gpu.alloc(h_a.len() * 2).unwrap();
    let d_b = gpu.alloc(h_b.len() * 2).unwrap();
    let d_c = gpu.alloc((m * n) as usize * 4).unwrap();
    d_a.upload(&h_a).unwrap();
    d_b.upload(&h_b).unwrap();

    let cfg = GemmConfig {
        a_dtype: DType::F16,
        b_dtype: DType::F16,
        activation: Activation::ReLU,
        ..GemmConfig::default()
    };
    let ptx = PtxGenerator::new(gpu.ptx_target_sm()).emit_tiled_gemm("tiled_f16_unaligned", &cfg);
    let cu_mod = gpu.load_ptx(&ptx).unwrap();
    let kernel = cu_mod.get_kernel("tiled_f16_unaligned").unwrap();

    let mut pa = d_a.dptr;
    let mut pb = d_b.dptr;
    let mut pc = d_c.dptr;
    let mut args: [*mut c_void; 6] = [
        &mut pa as *mut _ as *mut c_void,
        &mut pb as *mut _ as *mut c_void,
        &mut pc as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch(
                (n.div_ceil(16), m.div_ceil(16), 1),
                (16, 16, 1),
                0,
                &mut args,
            )
            .unwrap();
    }
    gpu.sync().unwrap();

    let mut out = vec![0.0f32; (m * n) as usize];
    d_c.download(&mut out).unwrap();

    for r in 0..m as usize {
        for c in 0..n as usize {
            let mut ref_val = 0.0f32;
            for p in 0..k as usize {
                ref_val += f16_bits_to_f32(h_a[r * k as usize + p])
                    * f16_bits_to_f32(h_b[p * n as usize + c]);
            }
            ref_val = ref_val.max(0.0);
            let diff = (out[r * n as usize + c] - ref_val).abs();
            assert!(
                diff < 1e-2,
                "Unaligned FP16 GEMM mismatch at ({}, {}): gpu={} cpu={} diff={}",
                r,
                c,
                out[r * n as usize + c],
                ref_val,
                diff
            );
        }
    }
}

#[test]
fn test_bf16_3stage_tensor_core_gemm_gpu() {
    let Some(gpu) = common::gpu_or_skip() else {
        return;
    };

    let mut m: u32 = 64;
    let mut n: u32 = 64;
    let mut k: u32 = 64;

    let h_a: Vec<u16> = (0..(m * k) as usize)
        .map(|i| f32_to_bf16_bits(((i % 7) as f32 - 3.0) * 0.125))
        .collect();
    let h_b: Vec<u16> = (0..(k * n) as usize)
        .map(|i| f32_to_bf16_bits(((i % 11) as f32 - 5.0) * 0.125))
        .collect();

    let d_a = gpu.alloc(h_a.len() * 2).unwrap();
    let d_b = gpu.alloc(h_b.len() * 2).unwrap();
    let d_c = gpu.alloc((m * n) as usize * 4).unwrap();
    d_a.upload(&h_a).unwrap();
    d_b.upload(&h_b).unwrap();

    let cfg = GemmConfig {
        use_tensor_cores: true,
        a_dtype: DType::BF16,
        b_dtype: DType::BF16,
        block_m: 64,
        block_n: 64,
        ..GemmConfig::default()
    };
    let ptx = PtxGenerator::new(gpu.ptx_target_sm()).emit_tensor_core_gemm("bf16_3stage", &cfg);
    let cu_mod = gpu.load_ptx(&ptx).unwrap();
    let kernel = cu_mod.get_kernel("bf16_3stage").unwrap();

    let mut pa = d_a.dptr;
    let mut pb = d_b.dptr;
    let mut pc = d_c.dptr;
    let mut args: [*mut c_void; 6] = [
        &mut pa as *mut _ as *mut c_void,
        &mut pb as *mut _ as *mut c_void,
        &mut pc as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch(
                (n.div_ceil(64), m.div_ceil(64), 1),
                (128, 1, 1),
                0,
                &mut args,
            )
            .unwrap();
    }
    gpu.sync().unwrap();

    let mut out = vec![0.0f32; (m * n) as usize];
    d_c.download(&mut out).unwrap();

    for r in 0..m as usize {
        for c in 0..n as usize {
            let mut ref_val = 0.0f32;
            for p in 0..k as usize {
                ref_val += bf16_bits_to_f32(h_a[r * k as usize + p])
                    * bf16_bits_to_f32(h_b[p * n as usize + c]);
            }
            let diff = (out[r * n as usize + c] - ref_val).abs();
            assert!(
                diff < 5e-2,
                "BF16 3-stage GEMM mismatch at ({}, {}): gpu={} cpu={} diff={}",
                r,
                c,
                out[r * n as usize + c],
                ref_val,
                diff
            );
        }
    }
}

#[test]
fn test_flash_attention_gqa_gpu() {
    let Some(gpu) = common::gpu_or_skip() else {
        return;
    };

    let b: u32 = 1;
    let h_q: u32 = 8;
    let h_kv: u32 = 2;
    let mut s: u32 = 32;
    let mut d: u32 = 64;

    let q_len = (b * h_q * s * d) as usize;
    let kv_len = (b * h_kv * s * d) as usize;
    let h_q_data: Vec<f32> = (0..q_len).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let h_k_data: Vec<f32> = (0..kv_len).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
    let h_v_data: Vec<f32> = (0..kv_len).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();

    let d_q = gpu.alloc(q_len * 4).unwrap();
    let d_k = gpu.alloc(kv_len * 4).unwrap();
    let d_v = gpu.alloc(kv_len * 4).unwrap();
    let d_o = gpu.alloc(q_len * 4).unwrap();
    d_q.upload(&h_q_data).unwrap();
    d_k.upload(&h_k_data).unwrap();
    d_v.upload(&h_v_data).unwrap();

    let cfg = FlashAttentionConfig {
        batch_size: b as usize,
        num_heads: h_q as usize,
        seq_len: s as usize,
        head_dim: d as usize,
        is_causal: true,
    };
    let ptx = PtxGenerator::new(gpu.ptx_target_sm()).emit_flash_attention_gqa(
        "fa_gqa_gpu",
        &cfg,
        h_kv as usize,
    );
    let cu_mod = gpu.load_ptx(&ptx).unwrap();
    let kernel = cu_mod.get_kernel("fa_gqa_gpu").unwrap();

    let mut pq = d_q.dptr;
    let mut pk = d_k.dptr;
    let mut pv = d_v.dptr;
    let mut po = d_o.dptr;
    let mut args: [*mut c_void; 6] = [
        &mut pq as *mut _ as *mut c_void,
        &mut pk as *mut _ as *mut c_void,
        &mut pv as *mut _ as *mut c_void,
        &mut po as *mut _ as *mut c_void,
        &mut s as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch((s, b * h_q, 1), (64, 1, 1), 0, &mut args)
            .unwrap();
    }
    gpu.sync().unwrap();

    let mut out = vec![0.0f32; q_len];
    d_o.download(&mut out).unwrap();

    let group_size = (h_q / h_kv) as usize;
    let scale = 1.0f32 / (d as f32).sqrt();
    for h in 0..h_q as usize {
        let kv_h = h / group_size;
        for i in 0..s as usize {
            let mut scores = vec![0.0f32; i + 1];
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..=i {
                let mut dot = 0.0f32;
                for dim in 0..d as usize {
                    dot += h_q_data[(h * s as usize + i) * d as usize + dim]
                        * h_k_data[(kv_h * s as usize + j) * d as usize + dim];
                }
                scores[j] = dot * scale;
                max_s = max_s.max(scores[j]);
            }
            let mut sum_exp = 0.0f32;
            let mut exps = vec![0.0f32; i + 1];
            for j in 0..=i {
                exps[j] = (scores[j] - max_s).exp();
                sum_exp += exps[j];
            }
            for dim in 0..d as usize {
                let mut acc = 0.0f32;
                for j in 0..=i {
                    acc +=
                        (exps[j] / sum_exp) * h_v_data[(kv_h * s as usize + j) * d as usize + dim];
                }
                let idx = (h * s as usize + i) * d as usize + dim;
                let diff = (out[idx] - acc).abs();
                assert!(
                    diff < 1e-3,
                    "GQA FlashAttention mismatch at head={} row={} dim={}: gpu={} cpu={} diff={}",
                    h,
                    i,
                    dim,
                    out[idx],
                    acc,
                    diff
                );
            }
        }
    }
}

#[test]
fn test_epilogue_bias_residual_relu_gpu() {
    let Some(gpu) = common::gpu_or_skip() else {
        return;
    };

    let mut m: u32 = 64;
    let mut n: u32 = 64;
    let mut k: u32 = 64;

    let h_a: Vec<u16> = (0..(m * k) as usize)
        .map(|i| f32_to_f16_bits(((i % 7) as f32 - 3.0) * 0.1))
        .collect();
    let h_b: Vec<u16> = (0..(k * n) as usize)
        .map(|i| f32_to_f16_bits(((i % 11) as f32 - 5.0) * 0.1))
        .collect();
    let h_bias: Vec<f32> = (0..n as usize).map(|j| (j as f32 - 32.0) * 0.02).collect();
    let h_res: Vec<f32> = (0..(m * n) as usize)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();

    let d_a = gpu.alloc(h_a.len() * 2).unwrap();
    let d_b = gpu.alloc(h_b.len() * 2).unwrap();
    let d_c = gpu.alloc((m * n) as usize * 4).unwrap();
    let d_bias = gpu.alloc(h_bias.len() * 4).unwrap();
    let d_res = gpu.alloc(h_res.len() * 4).unwrap();
    d_a.upload(&h_a).unwrap();
    d_b.upload(&h_b).unwrap();
    d_bias.upload(&h_bias).unwrap();
    d_res.upload(&h_res).unwrap();

    let cfg = GemmConfig {
        use_tensor_cores: true,
        a_dtype: DType::F16,
        b_dtype: DType::F16,
        activation: Activation::ReLU,
        block_m: 64,
        block_n: 64,
        ..GemmConfig::default()
    };
    let ptx = PtxGenerator::new(gpu.ptx_target_sm()).emit_multiwarp_async_gemm_epilogue(
        "epilogue_bias_res_relu",
        &cfg,
        true,
        true,
    );
    let cu_mod = gpu.load_ptx(&ptx).unwrap();
    let kernel = cu_mod.get_kernel("epilogue_bias_res_relu").unwrap();

    let mut pa = d_a.dptr;
    let mut pb = d_b.dptr;
    let mut pc = d_c.dptr;
    let mut pbias = d_bias.dptr;
    let mut pres = d_res.dptr;
    let mut args: [*mut c_void; 8] = [
        &mut pa as *mut _ as *mut c_void,
        &mut pb as *mut _ as *mut c_void,
        &mut pc as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
        &mut pbias as *mut _ as *mut c_void,
        &mut pres as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch(
                (n.div_ceil(64), m.div_ceil(64), 1),
                (128, 1, 1),
                0,
                &mut args,
            )
            .unwrap();
    }
    gpu.sync().unwrap();

    let mut out = vec![0.0f32; (m * n) as usize];
    d_c.download(&mut out).unwrap();

    for r in 0..m as usize {
        for c in 0..n as usize {
            let mut acc = 0.0f32;
            for p in 0..k as usize {
                acc += f16_bits_to_f32(h_a[r * k as usize + p])
                    * f16_bits_to_f32(h_b[p * n as usize + c]);
            }
            let expected = (acc + h_bias[c] + h_res[r * n as usize + c]).max(0.0);
            let diff = (out[r * n as usize + c] - expected).abs();
            assert!(
                diff < 1e-2,
                "Epilogue fusion mismatch at ({}, {}): gpu={} cpu={} diff={}",
                r,
                c,
                out[r * n as usize + c],
                expected,
                diff
            );
        }
    }
}

#[test]
fn test_flash_attention_paged_gqa_gpu() {
    let Some(gpu) = common::gpu_or_skip() else {
        return;
    };

    let b: u32 = 1;
    let h_q: u32 = 4;
    let h_kv: u32 = 2;
    let mut s: u32 = 24;
    let mut d: u32 = 64;
    let block_size: usize = 8;
    let mut max_blocks: u32 = 3; // 3 * 8 = 24
    let block_table_host: Vec<u32> = vec![2, 0, 1]; // scrambled physical blocks
    let num_phys_blocks: usize = 4;

    let q_len = (b * h_q * s * d) as usize;
    let kv_cache_len = num_phys_blocks * h_kv as usize * block_size * d as usize;
    let h_q_data: Vec<f32> = (0..q_len).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let h_k_cache: Vec<f32> = (0..kv_cache_len)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();
    let h_v_cache: Vec<f32> = (0..kv_cache_len)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
        .collect();

    let d_q = gpu.alloc(q_len * 4).unwrap();
    let d_k = gpu.alloc(kv_cache_len * 4).unwrap();
    let d_v = gpu.alloc(kv_cache_len * 4).unwrap();
    let d_o = gpu.alloc(q_len * 4).unwrap();
    let d_bt = gpu.alloc(block_table_host.len() * 4).unwrap();
    d_q.upload(&h_q_data).unwrap();
    d_k.upload(&h_k_cache).unwrap();
    d_v.upload(&h_v_cache).unwrap();
    d_bt.upload(&block_table_host).unwrap();

    let cfg = FlashAttentionConfig {
        batch_size: b as usize,
        num_heads: h_q as usize,
        seq_len: s as usize,
        head_dim: d as usize,
        is_causal: true,
    };
    let ptx = PtxGenerator::new(gpu.ptx_target_sm()).emit_flash_attention_paged(
        "fa_paged_gqa_gpu",
        &cfg,
        h_kv as usize,
        block_size,
    );
    let cu_mod = gpu.load_ptx(&ptx).unwrap();
    let kernel = cu_mod.get_kernel("fa_paged_gqa_gpu").unwrap();

    let mut pq = d_q.dptr;
    let mut pk = d_k.dptr;
    let mut pv = d_v.dptr;
    let mut po = d_o.dptr;
    let mut pbt = d_bt.dptr;
    let mut args: [*mut c_void; 8] = [
        &mut pq as *mut _ as *mut c_void,
        &mut pk as *mut _ as *mut c_void,
        &mut pv as *mut _ as *mut c_void,
        &mut po as *mut _ as *mut c_void,
        &mut pbt as *mut _ as *mut c_void,
        &mut s as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
        &mut max_blocks as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch((s, b * h_q, 1), (64, 1, 1), 0, &mut args)
            .unwrap();
    }
    gpu.sync().unwrap();

    let mut out = vec![0.0f32; q_len];
    d_o.download(&mut out).unwrap();

    let group_size = (h_q / h_kv) as usize;
    let scale = 1.0f32 / (d as f32).sqrt();
    let kv_idx = |kv_h: usize, j: usize, dim: usize| -> usize {
        let phys = block_table_host[j / block_size] as usize;
        let off = j % block_size;
        (((phys * h_kv as usize + kv_h) * block_size + off) * d as usize) + dim
    };

    for h in 0..h_q as usize {
        let kv_h = h / group_size;
        for i in 0..s as usize {
            let mut scores = vec![0.0f32; i + 1];
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..=i {
                let mut dot = 0.0f32;
                for dim in 0..d as usize {
                    dot += h_q_data[(h * s as usize + i) * d as usize + dim]
                        * h_k_cache[kv_idx(kv_h, j, dim)];
                }
                scores[j] = dot * scale;
                max_s = max_s.max(scores[j]);
            }
            let mut sum_exp = 0.0f32;
            let mut exps = vec![0.0f32; i + 1];
            for j in 0..=i {
                exps[j] = (scores[j] - max_s).exp();
                sum_exp += exps[j];
            }
            for dim in 0..d as usize {
                let mut acc = 0.0f32;
                for j in 0..=i {
                    acc += (exps[j] / sum_exp) * h_v_cache[kv_idx(kv_h, j, dim)];
                }
                let idx = (h * s as usize + i) * d as usize + dim;
                let diff = (out[idx] - acc).abs();
                assert!(
                    diff < 1e-3,
                    "Paged GQA mismatch at head={} row={} dim={}: gpu={} cpu={} diff={}",
                    h,
                    i,
                    dim,
                    out[idx],
                    acc,
                    diff
                );
            }
        }
    }
}

#[test]
fn test_fp8_ada_tensor_core_gpu() {
    let Some(gpu) = common::gpu_or_skip() else {
        return;
    };
    if gpu.ptx_target_sm() < 89 {
        eprintln!(
            "skipping FP8 Ada test: requires sm_89+, got sm_{}",
            gpu.ptx_target_sm()
        );
        return;
    }

    let mut m: u32 = 16;
    let mut n: u32 = 8;
    let mut k: u32 = 32;

    // Small positive E4M3 values (0x38 = 1.0, 0x34 = 0.75, 0x30 = 0.5, 0x28 = 0.25)
    let e4m3_vals: [u8; 4] = [0x38, 0x34, 0x30, 0x28];
    let h_a: Vec<u8> = (0..(m * k) as usize)
        .map(|i| e4m3_vals[i % e4m3_vals.len()])
        .collect();
    // mma.m16n8k32 row.col expects B in [N, K] row-major layout
    let h_b: Vec<u8> = (0..(n * k) as usize)
        .map(|i| e4m3_vals[(i + 1) % e4m3_vals.len()])
        .collect();

    let d_a = gpu.alloc(h_a.len()).unwrap();
    let d_b = gpu.alloc(h_b.len()).unwrap();
    let d_c = gpu.alloc((m * n) as usize * 4).unwrap();
    d_a.upload(&h_a).unwrap();
    d_b.upload(&h_b).unwrap();

    let cfg = GemmConfig {
        use_tensor_cores: true,
        a_dtype: DType::F8E4M3,
        b_dtype: DType::F8E4M3,
        ..GemmConfig::default()
    };
    let ptx = PtxGenerator::new(gpu.ptx_target_sm()).emit_tensor_core_gemm("fp8_ada_test", &cfg);
    let cu_mod = gpu.load_ptx(&ptx).unwrap();
    let kernel = cu_mod.get_kernel("fp8_ada_test").unwrap();

    let mut pa = d_a.dptr;
    let mut pb = d_b.dptr;
    let mut pc = d_c.dptr;
    let mut args: [*mut c_void; 6] = [
        &mut pa as *mut _ as *mut c_void,
        &mut pb as *mut _ as *mut c_void,
        &mut pc as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch((n.div_ceil(8), m.div_ceil(16), 1), (32, 1, 1), 0, &mut args)
            .unwrap();
    }
    gpu.sync().unwrap();

    let mut out = vec![0.0f32; (m * n) as usize];
    d_c.download(&mut out).unwrap();

    for r in 0..m as usize {
        for c in 0..n as usize {
            let mut ref_val = 0.0f32;
            for p in 0..k as usize {
                ref_val += fp8_to_f32(h_a[r * k as usize + p], DType::F8E4M3)
                    * fp8_to_f32(h_b[c * k as usize + p], DType::F8E4M3);
            }
            let diff = (out[r * n as usize + c] - ref_val).abs();
            assert!(
                diff < 1e-2,
                "FP8 Ada mismatch at ({}, {}): gpu={} cpu={} diff={}",
                r,
                c,
                out[r * n as usize + c],
                ref_val,
                diff
            );
        }
    }
}

#[test]
fn test_flash_attention_tc_mma_gpu() {
    let Some(gpu) = common::gpu_or_skip() else {
        return;
    };

    let b: u32 = 1;
    let h_q: u32 = 4;
    let h_kv: u32 = 2;
    let mut s: u32 = 24;
    let mut d: u32 = 64;

    let q_len = (b * h_q * s * d) as usize;
    let kv_len = (b * h_kv * s * d) as usize;
    let h_q_data: Vec<u16> = (0..q_len)
        .map(|i| f32_to_f16_bits(((i % 11) as f32 - 5.0) * 0.1))
        .collect();
    let h_k_data: Vec<u16> = (0..kv_len)
        .map(|i| f32_to_f16_bits(((i % 13) as f32 - 6.0) * 0.1))
        .collect();
    let h_v_data: Vec<u16> = (0..kv_len)
        .map(|i| f32_to_f16_bits(((i % 17) as f32 - 8.0) * 0.1))
        .collect();

    let d_q = gpu.alloc(q_len * 2).unwrap();
    let d_k = gpu.alloc(kv_len * 2).unwrap();
    let d_v = gpu.alloc(kv_len * 2).unwrap();
    let d_o = gpu.alloc(q_len * 4).unwrap();
    d_q.upload(&h_q_data).unwrap();
    d_k.upload(&h_k_data).unwrap();
    d_v.upload(&h_v_data).unwrap();

    let cfg = FlashAttentionConfig {
        batch_size: b as usize,
        num_heads: h_q as usize,
        seq_len: s as usize,
        head_dim: d as usize,
        is_causal: true,
    };
    let ptx = PtxGenerator::new(gpu.ptx_target_sm()).emit_flash_attention_tc(
        "fa_tc_mma_gpu",
        &cfg,
        h_kv as usize,
    );
    let cu_mod = gpu.load_ptx(&ptx).unwrap();
    let kernel = cu_mod.get_kernel("fa_tc_mma_gpu").unwrap();

    let mut pq = d_q.dptr;
    let mut pk = d_k.dptr;
    let mut pv = d_v.dptr;
    let mut po = d_o.dptr;
    let mut args: [*mut c_void; 6] = [
        &mut pq as *mut _ as *mut c_void,
        &mut pk as *mut _ as *mut c_void,
        &mut pv as *mut _ as *mut c_void,
        &mut po as *mut _ as *mut c_void,
        &mut s as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch((s.div_ceil(16), b * h_q, 1), (32, 1, 1), 0, &mut args)
            .unwrap();
    }
    gpu.sync().unwrap();

    let mut out = vec![0.0f32; q_len];
    d_o.download(&mut out).unwrap();

    let group_size = (h_q / h_kv) as usize;
    let scale = 1.0f32 / (d as f32).sqrt();
    for h in 0..h_q as usize {
        let kv_h = h / group_size;
        for i in 0..s as usize {
            let mut scores = vec![0.0f32; i + 1];
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..=i {
                let mut dot = 0.0f32;
                for dim in 0..d as usize {
                    dot += f16_bits_to_f32(h_q_data[(h * s as usize + i) * d as usize + dim])
                        * f16_bits_to_f32(h_k_data[(kv_h * s as usize + j) * d as usize + dim]);
                }
                scores[j] = dot * scale;
                max_s = max_s.max(scores[j]);
            }
            let mut sum_exp = 0.0f32;
            let mut exps = vec![0.0f32; i + 1];
            for j in 0..=i {
                exps[j] = (scores[j] - max_s).exp();
                sum_exp += exps[j];
            }
            for dim in 0..d as usize {
                let mut acc = 0.0f32;
                for j in 0..=i {
                    acc += (exps[j] / sum_exp)
                        * f16_bits_to_f32(h_v_data[(kv_h * s as usize + j) * d as usize + dim]);
                }
                let idx = (h * s as usize + i) * d as usize + dim;
                let diff = (out[idx] - acc).abs();
                assert!(
                    diff < 5e-3,
                    "TC FlashAttention mismatch at head={} row={} dim={}: gpu={} cpu={} diff={}",
                    h,
                    i,
                    dim,
                    out[idx],
                    acc,
                    diff
                );
            }
        }
    }
}

#[test]
fn test_safetensors_and_gguf_loader_gpu() {
    let Some(gpu) = common::gpu_or_skip() else {
        return;
    };

    let mut m: u32 = 1;
    let mut n: u32 = 32;
    let mut k: u32 = 64;
    let h_a: Vec<u16> = (0..k as usize)
        .map(|i| f32_to_f16_bits(((i % 7) as f32 - 3.0) * 0.1))
        .collect();
    let h_b: Vec<u16> = (0..(k * n) as usize)
        .map(|i| f32_to_f16_bits(((i % 9) as f32 - 4.0) * 0.1))
        .collect();

    // Round-trip via Safetensors and GGUF parsers
    let st_bytes = SafetensorsFile::encode_single_f16("model.layers.0.weight", &[64, 32], &h_b);
    let st = SafetensorsFile::from_bytes(st_bytes).expect("safetensors parse failed");
    let st_weights = st.tensor_f16_bits("model.layers.0.weight").unwrap();
    assert_eq!(st_weights, h_b);

    let gguf_bytes =
        GgufFile::encode_single_f16("blk.0.attn_q.weight", &[64, 32], &h_b, &["<bos>", "ok"]);
    let gguf = GgufFile::from_bytes(gguf_bytes).expect("gguf parse failed");
    assert_eq!(gguf.vocab_tokens, vec!["<bos>", "ok"]);
    assert_eq!(
        gguf.tensor_bytes("blk.0.attn_q.weight", h_b.len() * 2)
            .unwrap()
            .len(),
        h_b.len() * 2
    );

    let d_a = gpu.alloc(h_a.len() * 2).unwrap();
    let d_b = gpu.alloc(st_weights.len() * 2).unwrap();
    let d_c = gpu.alloc(n as usize * 4).unwrap();
    d_a.upload(&h_a).unwrap();
    d_b.upload(&st_weights).unwrap();

    let cfg = GemmConfig {
        a_dtype: DType::F16,
        b_dtype: DType::F16,
        ..GemmConfig::default()
    };
    let ptx = PtxGenerator::new(gpu.ptx_target_sm()).emit_gemv_decode("weights_gemv_f16", &cfg);
    let cu_mod = gpu.load_ptx(&ptx).unwrap();
    let kernel = cu_mod.get_kernel("weights_gemv_f16").unwrap();

    let mut pa = d_a.dptr;
    let mut pb = d_b.dptr;
    let mut pc = d_c.dptr;
    let mut args: [*mut c_void; 6] = [
        &mut pa as *mut _ as *mut c_void,
        &mut pb as *mut _ as *mut c_void,
        &mut pc as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
    ];
    unsafe {
        kernel
            .launch((n.div_ceil(128), 1, 1), (128, 1, 1), 0, &mut args)
            .unwrap();
    }
    gpu.sync().unwrap();

    let mut out = vec![0.0f32; n as usize];
    d_c.download(&mut out).unwrap();
    for c in 0..n as usize {
        let mut ref_val = 0.0f32;
        for p in 0..k as usize {
            ref_val += f16_bits_to_f32(h_a[p]) * f16_bits_to_f32(h_b[p * n as usize + c]);
        }
        assert!((out[c] - ref_val).abs() < 1e-2);
    }
}
