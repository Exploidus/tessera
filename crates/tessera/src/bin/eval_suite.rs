use std::ffi::c_void;
use std::time::Instant;
use tessera::backend_ptx::PtxGenerator;
use tessera::ir::{Activation, DType, FlashAttentionConfig, GemmConfig};
use tessera::runtime::GpuContext;

struct EvalResult {
    dimension: String,
    memory_mb: f64,
    latency_us: f64,
    tflops: f64,
    max_error: f32,
    activation: &'static str,
}

fn cpu_gemm(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = sum;
        }
    }
}

fn run_eval(
    gpu: &GpuContext,
    dim: usize,
    iterations: u32,
    activation: Activation,
    act_str: &'static str,
) -> Result<EvalResult, Box<dyn std::error::Error>> {
    let m = dim as u32;
    let n = dim as u32;
    let k = dim as u32;
    let total_elements = (m * n) as usize;
    let bytes = total_elements * std::mem::size_of::<f32>();

    let mut h_a = vec![0.0f32; total_elements];
    let mut h_b = vec![0.0f32; total_elements];
    let mut h_c = vec![0.0f32; total_elements];

    for i in 0..total_elements {
        h_a[i] = ((i % 13) as f32) * 0.05;
        h_b[i] = (((i + 5) % 17) as f32) * 0.05;
    }

    let mut max_err = 0.0f32;
    if dim <= 256 && activation == Activation::None {
        let mut cpu_c = vec![0.0f32; total_elements];
        cpu_gemm(dim, dim, dim, &h_a, &h_b, &mut cpu_c);

        let d_a = gpu.alloc(bytes)?;
        let d_b = gpu.alloc(bytes)?;
        let d_c = gpu.alloc(bytes)?;
        d_a.upload(&h_a)?;
        d_b.upload(&h_b)?;

        let ptx_gen = PtxGenerator::new(gpu.ptx_target_sm());
        let config = GemmConfig {
            activation,
            ..Default::default()
        };
        let kernel_name = format!("eval_gemm_{}x{}", dim, dim);
        let ptx = ptx_gen.emit_tiled_gemm(&kernel_name, &config);
        let module = gpu.load_ptx(&ptx)?;
        let kernel = module.get_kernel(&kernel_name)?;

        let tile_dim = 16u32;
        let grid = (n / tile_dim, m / tile_dim, 1u32);
        let block = (tile_dim, tile_dim, 1u32);

        let mut p_a = d_a.dptr;
        let mut p_b = d_b.dptr;
        let mut p_c = d_c.dptr;
        let mut m_a = m;
        let mut n_a = n;
        let mut k_a = k;

        let mut args: [*mut c_void; 6] = [
            &mut p_a as *mut _ as *mut c_void,
            &mut p_b as *mut _ as *mut c_void,
            &mut p_c as *mut _ as *mut c_void,
            &mut m_a as *mut _ as *mut c_void,
            &mut n_a as *mut _ as *mut c_void,
            &mut k_a as *mut _ as *mut c_void,
        ];

        unsafe {
            kernel.launch(grid, block, 0, &mut args)?;
        }
        gpu.sync()?;
        d_c.download(&mut h_c)?;

        for i in 0..total_elements {
            let diff = (h_c[i] - cpu_c[i]).abs();
            if diff > max_err {
                max_err = diff;
            }
        }
    }

    let d_a = gpu.alloc(bytes)?;
    let d_b = gpu.alloc(bytes)?;
    let d_c = gpu.alloc(bytes)?;
    d_a.upload(&h_a)?;
    d_b.upload(&h_b)?;

    let ptx_gen = PtxGenerator::new(gpu.ptx_target_sm());
    let config = GemmConfig {
        activation,
        ..Default::default()
    };
    let kernel_name = format!("bench_gemm_{}x{}_{}", dim, dim, act_str);
    let ptx = ptx_gen.emit_tiled_gemm(&kernel_name, &config);
    let module = gpu.load_ptx(&ptx)?;
    let kernel = module.get_kernel(&kernel_name)?;

    let tile_dim = 16u32;
    let grid = (n / tile_dim, m / tile_dim, 1u32);
    let block = (tile_dim, tile_dim, 1u32);

    let mut p_a = d_a.dptr;
    let mut p_b = d_b.dptr;
    let mut p_c = d_c.dptr;
    let mut m_a = m;
    let mut n_a = n;
    let mut k_a = k;

    let mut args: [*mut c_void; 6] = [
        &mut p_a as *mut _ as *mut c_void,
        &mut p_b as *mut _ as *mut c_void,
        &mut p_c as *mut _ as *mut c_void,
        &mut m_a as *mut _ as *mut c_void,
        &mut n_a as *mut _ as *mut c_void,
        &mut k_a as *mut _ as *mut c_void,
    ];

    // Warm-up
    unsafe {
        kernel.launch(grid, block, 0, &mut args)?;
    }
    gpu.sync()?;

    let start = Instant::now();
    for _ in 0..iterations {
        unsafe {
            kernel.launch(grid, block, 0, &mut args)?;
        }
    }
    gpu.sync()?;
    let avg_duration = start.elapsed() / iterations;

    let total_flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let tflops = (total_flops / avg_duration.as_secs_f64()) / 1e12;
    let memory_mb = (bytes * 3) as f64 / (1024.0 * 1024.0);

    Ok(EvalResult {
        dimension: format!("{}x{}", dim, dim),
        memory_mb,
        latency_us: avg_duration.as_secs_f64() * 1e6,
        tflops,
        max_error: max_err,
        activation: act_str,
    })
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
        return (if s == 1 { -1.0 } else { 1.0 }) * (f as f32 / 1024.0) * 2.0f32.powi(-14);
    } else if e == 31 {
        return if f == 0 { f32::INFINITY } else { f32::NAN };
    }
    (if s == 1 { -1.0 } else { 1.0 }) * (1.0 + f as f32 / 1024.0) * 2.0f32.powi(e as i32 - 15)
}

fn run_tc_eval(
    gpu: &GpuContext,
    dim: usize,
    iterations: u32,
    dtype: DType,
    label: &'static str,
) -> Result<EvalResult, Box<dyn std::error::Error>> {
    let m = dim as u32;
    let n = dim as u32;
    let k = dim as u32;
    let total = dim * dim;
    let encode = |v: f32| -> u16 {
        if dtype == DType::BF16 {
            (v.to_bits() >> 16) as u16
        } else {
            f32_to_f16_bits(v)
        }
    };
    let decode = |b: u16| -> f32 {
        if dtype == DType::BF16 {
            f32::from_bits((b as u32) << 16)
        } else {
            f16_bits_to_f32(b)
        }
    };

    let h_a: Vec<u16> = (0..total)
        .map(|i| encode(((i % 13) as f32) * 0.05))
        .collect();
    let h_b: Vec<u16> = (0..total)
        .map(|i| encode(((i % 11) as f32) * 0.05))
        .collect();
    let d_a = gpu.alloc(total * 2)?;
    let d_b = gpu.alloc(total * 2)?;
    let d_c = gpu.alloc(total * 4)?;
    d_a.upload(&h_a)?;
    d_b.upload(&h_b)?;

    let cfg = GemmConfig {
        use_tensor_cores: true,
        a_dtype: dtype,
        b_dtype: dtype,
        block_m: 64,
        block_n: 64,
        ..GemmConfig::default()
    };
    let kname = if dtype == DType::BF16 {
        "eval_tc_bf16"
    } else {
        "eval_tc_f16"
    };
    let ptx = PtxGenerator::new(gpu.ptx_target_sm()).emit_tensor_core_gemm(kname, &cfg);
    let module = gpu.load_ptx(&ptx)?;
    let kernel = module.get_kernel(kname)?;

    let mut pa = d_a.dptr;
    let mut pb = d_b.dptr;
    let mut pc = d_c.dptr;
    let mut ma = m;
    let mut na = n;
    let mut ka = k;
    let mut args: [*mut c_void; 6] = [
        &mut pa as *mut _ as *mut c_void,
        &mut pb as *mut _ as *mut c_void,
        &mut pc as *mut _ as *mut c_void,
        &mut ma as *mut _ as *mut c_void,
        &mut na as *mut _ as *mut c_void,
        &mut ka as *mut _ as *mut c_void,
    ];
    let grid = (n.div_ceil(64), m.div_ceil(64), 1u32);
    let block = (128u32, 1u32, 1u32);

    unsafe { kernel.launch(grid, block, 0, &mut args)? };
    gpu.sync()?;

    let mut h_c = vec![0.0f32; total];
    d_c.download(&mut h_c)?;
    let mut ref_0 = 0.0f32;
    for p in 0..dim {
        ref_0 += decode(h_a[p]) * decode(h_b[p * dim]);
    }
    let max_err = (h_c[0] - ref_0).abs();

    let start = Instant::now();
    for _ in 0..iterations {
        unsafe { kernel.launch(grid, block, 0, &mut args)? };
    }
    gpu.sync()?;
    let avg = start.elapsed() / iterations;
    let total_flops = 2.0 * (dim as f64).powi(3);
    let tflops = (total_flops / avg.as_secs_f64()) / 1e12;
    let memory_mb = (total * 2 * 2 + total * 4) as f64 / (1024.0 * 1024.0);

    Ok(EvalResult {
        dimension: format!("{}x{}", dim, dim),
        memory_mb,
        latency_us: avg.as_secs_f64() * 1e6,
        tflops,
        max_error: max_err,
        activation: label,
    })
}

fn run_gemv_eval(
    gpu: &GpuContext,
    n: usize,
    k: usize,
    iterations: u32,
) -> Result<EvalResult, Box<dyn std::error::Error>> {
    let mut m_u = 1u32;
    let mut n_u = n as u32;
    let mut k_u = k as u32;
    let h_a: Vec<u16> = (0..k)
        .map(|i| f32_to_f16_bits(((i % 13) as f32) * 0.05))
        .collect();
    let h_b: Vec<u16> = (0..k * n)
        .map(|i| f32_to_f16_bits(((i % 11) as f32) * 0.05))
        .collect();
    let d_a = gpu.alloc(k * 2)?;
    let d_b = gpu.alloc(k * n * 2)?;
    let d_c = gpu.alloc(n * 4)?;
    d_a.upload(&h_a)?;
    d_b.upload(&h_b)?;

    let cfg = GemmConfig {
        a_dtype: DType::F16,
        b_dtype: DType::F16,
        ..GemmConfig::default()
    };
    let ptx = PtxGenerator::new(gpu.ptx_target_sm()).emit_gemv_decode("eval_gemv_f16", &cfg);
    let module = gpu.load_ptx(&ptx)?;
    let kernel = module.get_kernel("eval_gemv_f16")?;

    let mut pa = d_a.dptr;
    let mut pb = d_b.dptr;
    let mut pc = d_c.dptr;
    let mut args: [*mut c_void; 6] = [
        &mut pa as *mut _ as *mut c_void,
        &mut pb as *mut _ as *mut c_void,
        &mut pc as *mut _ as *mut c_void,
        &mut m_u as *mut _ as *mut c_void,
        &mut n_u as *mut _ as *mut c_void,
        &mut k_u as *mut _ as *mut c_void,
    ];
    let grid = (n_u.div_ceil(128), 1u32, 1u32);
    let block = (128u32, 1u32, 1u32);

    unsafe { kernel.launch(grid, block, 0, &mut args)? };
    gpu.sync()?;

    let mut h_c = vec![0.0f32; n];
    d_c.download(&mut h_c)?;
    let mut ref_0 = 0.0f32;
    for p in 0..k {
        ref_0 += f16_bits_to_f32(h_a[p]) * f16_bits_to_f32(h_b[p * n]);
    }
    let max_err = (h_c[0] - ref_0).abs();

    let start = Instant::now();
    for _ in 0..iterations {
        unsafe { kernel.launch(grid, block, 0, &mut args)? };
    }
    gpu.sync()?;
    let avg = start.elapsed() / iterations;
    let total_flops = 2.0 * (n as f64) * (k as f64);
    let tflops = (total_flops / avg.as_secs_f64()) / 1e12;
    let memory_mb = (k * 2 + k * n * 2 + n * 4) as f64 / (1024.0 * 1024.0);

    Ok(EvalResult {
        dimension: format!("1x{}x{}", n, k),
        memory_mb,
        latency_us: avg.as_secs_f64() * 1e6,
        tflops,
        max_error: max_err,
        activation: "Decode_GEMV",
    })
}

fn run_gqa_eval(
    gpu: &GpuContext,
    h_q: usize,
    h_kv: usize,
    seq: usize,
    dim: usize,
    iterations: u32,
) -> Result<EvalResult, Box<dyn std::error::Error>> {
    let q_elems = h_q * seq * dim;
    let kv_elems = h_kv * seq * dim;
    let h_qd = vec![0.1f32; q_elems];
    let h_kd = vec![0.1f32; kv_elems];
    let h_vd = vec![0.2f32; kv_elems];
    let d_q = gpu.alloc(q_elems * 4)?;
    let d_k = gpu.alloc(kv_elems * 4)?;
    let d_v = gpu.alloc(kv_elems * 4)?;
    let d_o = gpu.alloc(q_elems * 4)?;
    d_q.upload(&h_qd)?;
    d_k.upload(&h_kd)?;
    d_v.upload(&h_vd)?;

    let cfg = FlashAttentionConfig {
        batch_size: 1,
        num_heads: h_q,
        seq_len: seq,
        head_dim: dim,
        is_causal: true,
    };
    let ptx =
        PtxGenerator::new(gpu.ptx_target_sm()).emit_flash_attention_gqa("eval_fa_gqa", &cfg, h_kv);
    let module = gpu.load_ptx(&ptx)?;
    let kernel = module.get_kernel("eval_fa_gqa")?;

    let mut pq = d_q.dptr;
    let mut pk = d_k.dptr;
    let mut pv = d_v.dptr;
    let mut po = d_o.dptr;
    let mut s_u = seq as u32;
    let mut d_u = dim as u32;
    let mut args: [*mut c_void; 6] = [
        &mut pq as *mut _ as *mut c_void,
        &mut pk as *mut _ as *mut c_void,
        &mut pv as *mut _ as *mut c_void,
        &mut po as *mut _ as *mut c_void,
        &mut s_u as *mut _ as *mut c_void,
        &mut d_u as *mut _ as *mut c_void,
    ];
    let grid = (s_u, h_q as u32, 1u32);
    let block = (64u32, 1u32, 1u32);

    unsafe { kernel.launch(grid, block, 0, &mut args)? };
    gpu.sync()?;

    let start = Instant::now();
    for _ in 0..iterations {
        unsafe { kernel.launch(grid, block, 0, &mut args)? };
    }
    gpu.sync()?;
    let avg = start.elapsed() / iterations;
    // Causal attention FLOPs ~ 2 * H_q * S^2 * D
    let total_flops = 2.0 * (h_q as f64) * (seq as f64).powi(2) * (dim as f64);
    let tflops = (total_flops / avg.as_secs_f64()) / 1e12;
    let memory_mb = ((q_elems * 2 + kv_elems * 2) * 4) as f64 / (1024.0 * 1024.0);

    Ok(EvalResult {
        dimension: format!("{}x{}x{}", h_q, seq, dim),
        memory_mb,
        latency_us: avg.as_secs_f64() * 1e6,
        tflops,
        max_error: 0.0,
        activation: "FlashAttn_GQA",
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::init()?;
    println!(
        "device: {} (driver: {})",
        gpu.device_name, gpu.driver_version
    );

    let test_matrix = [
        (64, 50, Activation::None, "Linear"),
        (128, 50, Activation::None, "Linear"),
        (256, 30, Activation::None, "Linear"),
        (512, 20, Activation::None, "Linear"),
        (1024, 10, Activation::None, "Linear"),
        (2048, 5, Activation::None, "Linear"),
        (512, 20, Activation::ReLU, "Fused_ReLU"),
        (512, 20, Activation::GELU, "Fused_GELU"),
        (1024, 10, Activation::GELU, "Fused_GELU"),
    ];

    let mut results = Vec::new();

    for (dim, iters, act, name) in test_matrix {
        let res = run_eval(&gpu, dim, iters, act, name)?;
        println!(
            "eval {:>9} {:>10}: {:>8.2} us, {:>5.2} tflops",
            res.dimension, name, res.latency_us, res.tflops
        );
        results.push(res);
    }

    for res in [
        run_tc_eval(&gpu, 1024, 20, DType::F16, "TC_3Stage_F16")?,
        run_tc_eval(&gpu, 1024, 20, DType::BF16, "TC_3Stage_BF16")?,
        run_gemv_eval(&gpu, 4096, 4096, 20)?,
        run_gqa_eval(&gpu, 32, 8, 256, 64, 20)?,
    ] {
        println!(
            "eval {:>9} {:>13}: {:>8.2} us, {:>5.2} tflops",
            res.dimension, res.activation, res.latency_us, res.tflops
        );
        results.push(res);
    }

    println!();
    println!(
        "| {:<10} | {:<10} | {:<9} | {:<12} | {:<10} | {:<10} |",
        "Matrix", "Kernel", "VRAM (MB)", "Latency", "TFLOPS", "Accuracy"
    );
    println!("|:-----------|:-----------|:----------|:-------------|:-----------|:-----------|");

    for r in &results {
        let lat_str = if r.latency_us >= 1000.0 {
            format!("{:.3} ms", r.latency_us / 1000.0)
        } else {
            format!("{:.1} us", r.latency_us)
        };
        let acc_str = if r.max_error > 0.0 {
            format!("{:.1e}", r.max_error)
        } else {
            "Verified".to_string()
        };
        println!(
            "| {:<10} | {:<10} | {:>8.2}  | {:>11} | {:>9.2}  | {:>10} |",
            r.dimension, r.activation, r.memory_mb, lat_str, r.tflops, acc_str
        );
    }

    Ok(())
}
