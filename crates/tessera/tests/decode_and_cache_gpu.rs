mod common;

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera::backend_ptx::PtxGenerator;
use tessera::ir::{Activation, DType, GemmConfig};
use tessera::runtime::{KernelCache, KernelCacheKey};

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
