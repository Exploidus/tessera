use std::ffi::c_void;
use std::time::Instant;
use tessera::backend_ptx::PtxGenerator;
use tessera::ir::{
    Activation, DType, FlashAttentionConfig, GemmConfig, RMSNormConfig, SwiGLUConfig,
};
use tessera::runtime::{GpuContext, KernelCache, KernelCacheKey};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::init()?;
    let sm = gpu.ptx_target_sm();
    let cache = KernelCache::new();
    let stream = gpu.create_stream(true)?;

    println!(
        "Pure-Rust Transformer Layer Benchmark on {} (sm_{})",
        gpu.device_name, sm
    );

    // Llama-3.2-1B-scale single-token decode dimensions:
    // hidden=2048, num_q_heads=32, num_kv_heads=8, head_dim=64, ffn_dim=8192
    let mut m: u32 = 1;
    let mut hidden: u32 = 2048;
    let mut ffn_dim: u32 = 8192;
    let mut kv_dim: u32 = 512;
    let mut seq_len: u32 = 256;
    let mut head_dim: u32 = 64;
    let num_q_heads = 32usize;
    let num_kv_heads = 8usize;

    let d_x = gpu.alloc(hidden as usize * 4)?;
    let d_norm_w = gpu.alloc(hidden as usize * 4)?;
    let d_norm_out = gpu.alloc(hidden as usize * 4)?;
    let d_q_w = gpu.alloc((hidden * hidden) as usize * 2)?;
    let d_kv_w = gpu.alloc((hidden * kv_dim) as usize * 2)?;
    let d_q = gpu.alloc((num_q_heads * seq_len as usize * head_dim as usize) * 4)?;
    let d_k = gpu.alloc((num_kv_heads * seq_len as usize * head_dim as usize) * 4)?;
    let d_v = gpu.alloc((num_kv_heads * seq_len as usize * head_dim as usize) * 4)?;
    let d_attn_out = gpu.alloc((num_q_heads * seq_len as usize * head_dim as usize) * 4)?;
    let d_ffn_w = gpu.alloc((hidden * ffn_dim) as usize * 2)?;
    let d_ffn_gate = gpu.alloc(ffn_dim as usize * 4)?;
    let d_ffn_up = gpu.alloc(ffn_dim as usize * 4)?;
    let d_swiglu_out = gpu.alloc(ffn_dim as usize * 4)?;
    let d_down_w = gpu.alloc((ffn_dim * hidden) as usize * 2)?;

    let ptx_gen = PtxGenerator::new(sm);

    let k_rms = cache.get_or_compile(
        &gpu,
        KernelCacheKey::new("rmsnorm", "f32", "default", sm),
        "llm_rmsnorm",
        || {
            ptx_gen.emit_rmsnorm(
                "llm_rmsnorm",
                &RMSNormConfig {
                    num_rows: 1,
                    hidden_dim: hidden as usize,
                    eps: 1e-5,
                },
            )
        },
    )?;

    let k_gemv = cache.get_or_compile(
        &gpu,
        KernelCacheKey::new("gemv", "f16", "1x128", sm),
        "llm_gemv_f16",
        || {
            ptx_gen.emit_gemv_decode(
                "llm_gemv_f16",
                &GemmConfig {
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    activation: Activation::None,
                    ..GemmConfig::default()
                },
            )
        },
    )?;

    let k_attn = cache.get_or_compile(
        &gpu,
        KernelCacheKey::new("fa_gqa", "f32", "32_8", sm),
        "llm_fa_gqa",
        || {
            ptx_gen.emit_flash_attention_gqa(
                "llm_fa_gqa",
                &FlashAttentionConfig {
                    batch_size: 1,
                    num_heads: num_q_heads,
                    seq_len: seq_len as usize,
                    head_dim: head_dim as usize,
                    is_causal: true,
                },
                num_kv_heads,
            )
        },
    )?;

    let k_swiglu = cache.get_or_compile(
        &gpu,
        KernelCacheKey::new("swiglu", "f32", "default", sm),
        "llm_swiglu",
        || {
            ptx_gen.emit_swiglu(
                "llm_swiglu",
                &SwiGLUConfig {
                    num_elements: ffn_dim as usize,
                },
            )
        },
    )?;

    let mut px = d_x.dptr;
    let mut pw = d_norm_w.dptr;
    let mut pno = d_norm_out.dptr;
    let mut pqw = d_q_w.dptr;
    let mut pkvw = d_kv_w.dptr;
    let mut pq = d_q.dptr;
    let mut pk = d_k.dptr;
    let mut pv = d_v.dptr;
    let mut pao = d_attn_out.dptr;
    let mut pfw = d_ffn_w.dptr;
    let mut pfg = d_ffn_gate.dptr;
    let mut pfu = d_ffn_up.dptr;
    let mut pso = d_swiglu_out.dptr;
    let mut pdw = d_down_w.dptr;

    let mut run_layer = || -> Result<(), String> {
        let mut rms_args: [*mut c_void; 4] = [
            &mut px as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut pno as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
        ];
        let mut q_args: [*mut c_void; 6] = [
            &mut pno as *mut _ as *mut c_void,
            &mut pqw as *mut _ as *mut c_void,
            &mut pq as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
        ];
        let mut kv_args: [*mut c_void; 6] = [
            &mut pno as *mut _ as *mut c_void,
            &mut pkvw as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut kv_dim as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
        ];
        let mut attn_args: [*mut c_void; 6] = [
            &mut pq as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pao as *mut _ as *mut c_void,
            &mut seq_len as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
        ];
        let mut gate_args: [*mut c_void; 6] = [
            &mut pno as *mut _ as *mut c_void,
            &mut pfw as *mut _ as *mut c_void,
            &mut pfg as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut ffn_dim as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
        ];
        let mut up_args: [*mut c_void; 6] = [
            &mut pno as *mut _ as *mut c_void,
            &mut pfw as *mut _ as *mut c_void,
            &mut pfu as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut ffn_dim as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
        ];
        let mut swiglu_args: [*mut c_void; 4] = [
            &mut pfg as *mut _ as *mut c_void,
            &mut pfu as *mut _ as *mut c_void,
            &mut pso as *mut _ as *mut c_void,
            &mut ffn_dim as *mut _ as *mut c_void,
        ];
        let mut down_args: [*mut c_void; 6] = [
            &mut pso as *mut _ as *mut c_void,
            &mut pdw as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut ffn_dim as *mut _ as *mut c_void,
        ];

        unsafe {
            k_rms.launch_on_stream((1, 1, 1), (256, 1, 1), 0, stream.stream, &mut rms_args)?;
            k_gemv.launch_on_stream(
                (hidden.div_ceil(128), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut q_args,
            )?;
            k_gemv.launch_on_stream(
                (kv_dim.div_ceil(128), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut kv_args,
            )?;
            k_attn.launch_on_stream(
                (1, num_q_heads as u32, 1),
                (64, 1, 1),
                0,
                stream.stream,
                &mut attn_args,
            )?;
            k_rms.launch_on_stream((1, 1, 1), (256, 1, 1), 0, stream.stream, &mut rms_args)?;
            k_gemv.launch_on_stream(
                (ffn_dim.div_ceil(128), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut gate_args,
            )?;
            k_gemv.launch_on_stream(
                (ffn_dim.div_ceil(128), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut up_args,
            )?;
            k_swiglu.launch_on_stream(
                (ffn_dim.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut swiglu_args,
            )?;
            k_gemv.launch_on_stream(
                (hidden.div_ceil(128), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut down_args,
            )?;
        }
        Ok(())
    };

    run_layer()?;
    stream.sync()?;

    let num_layers = 16u32; // Llama-3.2-1B has 16 layers
    let iters = 10u32;
    let start = Instant::now();
    for _ in 0..iters {
        for _ in 0..num_layers {
            run_layer()?;
        }
    }
    stream.sync()?;
    let per_token = start.elapsed() / iters;
    let tok_per_sec = 1.0 / per_token.as_secs_f64();
    println!(
        "16-layer Llama-1B-scale Decode: {:.3?} / token ({:.1} tok/s), KernelCache entries: {}",
        per_token,
        tok_per_sec,
        cache.len()
    );
    Ok(())
}
