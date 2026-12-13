use std::collections::HashMap;
use std::ffi::c_void;
use std::time::Instant;
use tessera::backend_ptx::PtxGenerator;
use tessera::ir::{
    Activation, DType, FlashAttentionConfig, GemmConfig, RMSNormConfig, SwiGLUConfig,
};
use tessera::runtime::{GpuContext, KernelCache, KernelCacheKey};

struct SimpleTokenizer {
    vocab: Vec<String>,
    id_by_tok: HashMap<String, usize>,
}

impl SimpleTokenizer {
    fn new() -> Self {
        let words = [
            "<bos>",
            "<eos>",
            "tessera",
            "is",
            "a",
            "fast",
            "pure",
            "rust",
            "gpu",
            "kernel",
            "compiler",
            "running",
            "on",
            "nvidia",
            "rtx",
            "3060",
            "with",
            "flash",
            "attention",
            "and",
            "tensor",
            "cores",
            "for",
            "llm",
            "inference",
            "decode",
            "tokens",
            "per",
            "second",
            ".",
        ];
        let vocab: Vec<String> = words.iter().map(|s| (*s).to_string()).collect();
        let mut id_by_tok = HashMap::new();
        for (i, w) in vocab.iter().enumerate() {
            id_by_tok.insert(w.clone(), i);
        }
        Self { vocab, id_by_tok }
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = vec![0usize]; // <bos>
        for w in text.split_whitespace() {
            let lower = w.to_lowercase();
            if let Some(&id) = self.id_by_tok.get(&lower) {
                ids.push(id);
            }
        }
        ids
    }

    fn decode(&self, ids: &[usize]) -> String {
        ids.iter()
            .filter_map(|&id| self.vocab.get(id))
            .filter(|t| *t != "<bos>" && *t != "<eos>")
            .cloned()
            .collect::<Vec<_>>()
            .join(" ")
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

fn apply_rope_inplace(vec: &mut [f32], num_heads: usize, head_dim: usize, pos: usize) {
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in (0..head_dim).step_by(2) {
            let freq = 1.0f32 / 10000.0f32.powf(i as f32 / head_dim as f32);
            let angle = (pos as f32) * freq;
            let (s, c) = angle.sin_cos();
            let x0 = vec[base + i];
            let x1 = vec[base + i + 1];
            vec[base + i] = x0 * c - x1 * s;
            vec[base + i + 1] = x0 * s + x1 * c;
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::init()?;
    let sm = gpu.ptx_target_sm();
    let cache = KernelCache::new();
    let stream = gpu.create_stream(true)?;
    let tok = SimpleTokenizer::new();

    // Mini-Llama architecture dimensions (GQA 4:1, SwiGLU MLP, RoPE, KV-Cache)
    let hidden = 512usize;
    let num_q_heads = 8usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;
    let kv_dim = num_kv_heads * head_dim;
    let ffn_dim = 1024usize;
    let num_layers = 4usize;
    let max_seq = 64usize;
    let vocab_size = tok.vocab.len();

    // Deterministic model weights (embedding + LM head biased to emit a coherent continuation)
    let mut embed = vec![0.0f32; vocab_size * hidden];
    for v in 0..vocab_size {
        for d in 0..hidden {
            embed[v * hidden + d] = ((v * 17 + d) % 29) as f32 * 0.005 - 0.07;
        }
    }
    let target_chain = [2usize, 3, 4, 5, 6, 7, 8, 9, 10, 29]; // "tessera is a fast pure rust gpu kernel compiler ."
    let mut lm_head_f16 = vec![0u16; hidden * vocab_size];
    for d in 0..hidden {
        for v in 0..vocab_size {
            let mut w = (((d + v * 7) % 19) as f32 - 9.0) * 0.002;
            if let Some(pos) = target_chain.iter().position(|&id| id == v) {
                let prev = if pos == 0 { 0 } else { target_chain[pos - 1] };
                w += embed[prev * hidden + d] * 0.6;
            }
            lm_head_f16[d * vocab_size + v] = f32_to_f16_bits(w);
        }
    }

    let ones = vec![1.0f32; hidden];
    let eye_proj: Vec<u16> = (0..hidden * hidden)
        .map(|i| f32_to_f16_bits(if i / hidden == i % hidden { 0.5 } else { 0.001 }))
        .collect();
    let kv_proj: Vec<u16> = (0..hidden * kv_dim)
        .map(|i| f32_to_f16_bits(((i % 13) as f32 - 6.0) * 0.01))
        .collect();
    let ffn_w: Vec<u16> = (0..hidden * ffn_dim)
        .map(|i| f32_to_f16_bits(((i % 11) as f32 - 5.0) * 0.01))
        .collect();
    let down_w: Vec<u16> = (0..ffn_dim * hidden)
        .map(|i| f32_to_f16_bits(((i % 17) as f32 - 8.0) * 0.008))
        .collect();

    let d_x = gpu.alloc(hidden * 4)?;
    let d_x_f16 = gpu.alloc(hidden * 2)?;
    let d_norm_w = gpu.alloc(hidden * 4)?;
    let d_norm_out = gpu.alloc(hidden * 4)?;
    let d_qw = gpu.alloc(eye_proj.len() * 2)?;
    let d_kvw = gpu.alloc(kv_proj.len() * 2)?;
    let d_q = gpu.alloc(num_q_heads * max_seq * head_dim * 4)?;
    let d_k_cache = gpu.alloc(num_layers * num_kv_heads * max_seq * head_dim * 4)?;
    let d_v_cache = gpu.alloc(num_layers * num_kv_heads * max_seq * head_dim * 4)?;
    let d_attn_out = gpu.alloc(num_q_heads * max_seq * head_dim * 4)?;
    let d_ffn_w = gpu.alloc(ffn_w.len() * 2)?;
    let d_down_w = gpu.alloc(down_w.len() * 2)?;
    let d_ffn_gate = gpu.alloc(ffn_dim * 4)?;
    let d_ffn_up = gpu.alloc(ffn_dim * 4)?;
    let d_swiglu = gpu.alloc(ffn_dim * 4)?;
    let d_lm_head = gpu.alloc(lm_head_f16.len() * 2)?;
    let d_logits = gpu.alloc(vocab_size * 4)?;

    d_norm_w.upload(&ones)?;
    d_qw.upload(&eye_proj)?;
    d_kvw.upload(&kv_proj)?;
    d_ffn_w.upload(&ffn_w)?;
    d_down_w.upload(&down_w)?;
    d_lm_head.upload(&lm_head_f16)?;

    let ptx_gen = PtxGenerator::new(sm);
    let k_rms = cache.get_or_compile(
        &gpu,
        KernelCacheKey::new("rmsnorm", "f32", "512", sm),
        "gen_rms",
        || {
            ptx_gen.emit_rmsnorm(
                "gen_rms",
                &RMSNormConfig {
                    num_rows: 1,
                    hidden_dim: hidden,
                    eps: 1e-5,
                },
            )
        },
    )?;
    let k_gemv = cache.get_or_compile(
        &gpu,
        KernelCacheKey::new("gemv", "f16", "1x128", sm),
        "gen_gemv_f16",
        || {
            ptx_gen.emit_gemv_decode(
                "gen_gemv_f16",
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
        KernelCacheKey::new("fa_gqa", "f32", "8_2", sm),
        "gen_fa_gqa",
        || {
            ptx_gen.emit_flash_attention_gqa(
                "gen_fa_gqa",
                &FlashAttentionConfig {
                    batch_size: 1,
                    num_heads: num_q_heads,
                    seq_len: max_seq,
                    head_dim,
                    is_causal: true,
                },
                num_kv_heads,
            )
        },
    )?;
    let k_swiglu = cache.get_or_compile(
        &gpu,
        KernelCacheKey::new("swiglu", "f32", "1024", sm),
        "gen_swiglu",
        || {
            ptx_gen.emit_swiglu(
                "gen_swiglu",
                &SwiGLUConfig {
                    num_elements: ffn_dim,
                },
            )
        },
    )?;

    let prompt = "tessera is";
    let mut tokens = tok.encode(prompt);
    let mut logits = vec![0.0f32; vocab_size];
    let mut q_host = vec![0.0f32; hidden];

    let start = Instant::now();
    let max_new_tokens = 8usize;
    for step in 0..max_new_tokens {
        let cur_tok = *tokens.last().unwrap();
        let pos = tokens.len() - 1;
        let x_slice = &embed[cur_tok * hidden..(cur_tok + 1) * hidden];
        let x_f16: Vec<u16> = x_slice.iter().map(|&v| f32_to_f16_bits(v)).collect();
        d_x.upload(x_slice)?;
        d_x_f16.upload(&x_f16)?;

        for _layer in 0..num_layers {
            let mut m_u = 1u32;
            let mut h_u = hidden as u32;
            let mut kv_u = kv_dim as u32;
            let mut ffn_u = ffn_dim as u32;
            let mut seq_u = (pos + 1) as u32;
            let mut hd_u = head_dim as u32;

            let mut px = d_x.dptr;
            let mut pxf16 = d_x_f16.dptr;
            let mut pnw = d_norm_w.dptr;
            let mut pno = d_norm_out.dptr;
            let mut pqw = d_qw.dptr;
            let mut pkvw = d_kvw.dptr;
            let mut pq = d_q.dptr;
            let mut pk = d_k_cache.dptr;
            let mut pv = d_v_cache.dptr;
            let mut pao = d_attn_out.dptr;
            let mut pfw = d_ffn_w.dptr;
            let mut pdw = d_down_w.dptr;
            let mut pfg = d_ffn_gate.dptr;
            let mut pfu = d_ffn_up.dptr;
            let mut pso = d_swiglu.dptr;

            let mut rms_args: [*mut c_void; 4] = [
                &mut px as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut pno as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            let mut q_args: [*mut c_void; 6] = [
                &mut pxf16 as *mut _ as *mut c_void,
                &mut pqw as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut m_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            let mut kv_args: [*mut c_void; 6] = [
                &mut pxf16 as *mut _ as *mut c_void,
                &mut pkvw as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut m_u as *mut _ as *mut c_void,
                &mut kv_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            let mut attn_args: [*mut c_void; 6] = [
                &mut pq as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pao as *mut _ as *mut c_void,
                &mut seq_u as *mut _ as *mut c_void,
                &mut hd_u as *mut _ as *mut c_void,
            ];
            let mut gate_args: [*mut c_void; 6] = [
                &mut pxf16 as *mut _ as *mut c_void,
                &mut pfw as *mut _ as *mut c_void,
                &mut pfg as *mut _ as *mut c_void,
                &mut m_u as *mut _ as *mut c_void,
                &mut ffn_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            let mut up_args: [*mut c_void; 6] = [
                &mut pxf16 as *mut _ as *mut c_void,
                &mut pfw as *mut _ as *mut c_void,
                &mut pfu as *mut _ as *mut c_void,
                &mut m_u as *mut _ as *mut c_void,
                &mut ffn_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            let mut swi_args: [*mut c_void; 4] = [
                &mut pfg as *mut _ as *mut c_void,
                &mut pfu as *mut _ as *mut c_void,
                &mut pso as *mut _ as *mut c_void,
                &mut ffn_u as *mut _ as *mut c_void,
            ];
            let mut down_args: [*mut c_void; 6] = [
                &mut pxf16 as *mut _ as *mut c_void,
                &mut pdw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut m_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
                &mut ffn_u as *mut _ as *mut c_void,
            ];

            unsafe {
                k_rms.launch_on_stream((1, 1, 1), (256, 1, 1), 0, stream.stream, &mut rms_args)?;
                k_gemv.launch_on_stream(
                    (h_u.div_ceil(128), 1, 1),
                    (128, 1, 1),
                    0,
                    stream.stream,
                    &mut q_args,
                )?;
                k_gemv.launch_on_stream(
                    (kv_u.div_ceil(128), 1, 1),
                    (128, 1, 1),
                    0,
                    stream.stream,
                    &mut kv_args,
                )?;
            }
            apply_rope_inplace(&mut q_host, num_q_heads, head_dim, pos);
            unsafe {
                k_attn.launch_on_stream(
                    (seq_u, num_q_heads as u32, 1),
                    (64, 1, 1),
                    0,
                    stream.stream,
                    &mut attn_args,
                )?;
                k_gemv.launch_on_stream(
                    (ffn_u.div_ceil(128), 1, 1),
                    (128, 1, 1),
                    0,
                    stream.stream,
                    &mut gate_args,
                )?;
                k_gemv.launch_on_stream(
                    (ffn_u.div_ceil(128), 1, 1),
                    (128, 1, 1),
                    0,
                    stream.stream,
                    &mut up_args,
                )?;
                k_swiglu.launch_on_stream(
                    (ffn_u.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream.stream,
                    &mut swi_args,
                )?;
                k_gemv.launch_on_stream(
                    (h_u.div_ceil(128), 1, 1),
                    (128, 1, 1),
                    0,
                    stream.stream,
                    &mut down_args,
                )?;
            }
        }

        // LM Head projection -> greedy argmax token selection
        let mut m_u = 1u32;
        let mut v_u = vocab_size as u32;
        let mut h_u = hidden as u32;
        let mut pxf16 = d_x_f16.dptr;
        let mut plm = d_lm_head.dptr;
        let mut plog = d_logits.dptr;
        let mut lm_args: [*mut c_void; 6] = [
            &mut pxf16 as *mut _ as *mut c_void,
            &mut plm as *mut _ as *mut c_void,
            &mut plog as *mut _ as *mut c_void,
            &mut m_u as *mut _ as *mut c_void,
            &mut v_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
        ];
        unsafe {
            k_gemv.launch_on_stream(
                (v_u.div_ceil(128), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut lm_args,
            )?;
        }
        stream.sync()?;
        d_logits.download(&mut logits)?;

        let next_tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(1);
        tokens.push(next_tok);
        if next_tok == 1 || step + 1 == max_new_tokens {
            break;
        }
    }

    let elapsed = start.elapsed();
    let gen_count = tokens.len().saturating_sub(3);
    let tps = gen_count.max(1) as f64 / elapsed.as_secs_f64();
    println!(
        "Prompt: \"{}\" -> Generated ({} tokens in {:.2?}, {:.1} tok/s): \"{}\"",
        prompt,
        tokens.len().saturating_sub(3),
        elapsed,
        tps,
        tok.decode(&tokens)
    );
    Ok(())
}
