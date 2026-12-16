use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::Path;
use std::time::Instant;
use tessera::backend_ptx::PtxGenerator;
use tessera::backend_spirv::SpirvGenerator;
use tessera::ir::{RMSNormConfig, SwiGLUConfig};
use tessera::runtime::{GpuBuffer, GpuContext, KernelCache, KernelCacheKey};
use tessera::vulkan::{VulkanBuffer, VulkanContext};
use tessera::weights::SafetensorsFile;

fn gpt2_byte_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1u8..=0xACu8)
        .chain(0xAEu8..=0xFFu8)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).unwrap();
        enc[b as usize] = ch;
        dec.insert(ch, b);
    }
    (enc, dec)
}

struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_tok: Vec<String>,
    merges: HashMap<(String, String), usize>,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    specials: Vec<(String, u32)>,
}

impl BpeTokenizer {
    fn from_tokenizer_json(path: &Path) -> Result<Self, String> {
        let src = fs::read_to_string(path).map_err(|e| format!("read tokenizer.json: {e}"))?;
        let (byte_enc, byte_dec) = gpt2_byte_to_unicode();
        let mut vocab = HashMap::new();
        let mut merges = HashMap::new();
        let mut specials = Vec::new();

        // Extract "added_tokens" ids/content
        if let Some(at_pos) = src.find("\"added_tokens\"") {
            let slice = &src[at_pos..];
            if let Some(arr_start) = slice.find('[') {
                let mut pos = arr_start + 1;
                let bytes = slice.as_bytes();
                let mut depth = 1i32;
                let mut cur_id: Option<u32> = None;
                let mut cur_content: Option<String> = None;
                while pos < bytes.len() && depth > 0 {
                    match bytes[pos] {
                        b'{' => {
                            depth += 1;
                            if depth == 2 {
                                cur_id = None;
                                cur_content = None;
                            }
                            pos += 1;
                        }
                        b'}' => {
                            if depth == 2 {
                                if let (Some(c), Some(id)) = (cur_content.take(), cur_id.take()) {
                                    vocab.insert(c.clone(), id);
                                    specials.push((c, id));
                                }
                            }
                            depth -= 1;
                            pos += 1;
                        }
                        b'[' => {
                            depth += 1;
                            pos += 1;
                        }
                        b']' => {
                            depth -= 1;
                            pos += 1;
                        }
                        b'"' => {
                            let (k, next_p) = parse_json_str(slice, pos)?;
                            pos = next_p;
                            if depth == 2 {
                                while pos < bytes.len()
                                    && (bytes[pos].is_ascii_whitespace() || bytes[pos] == b':')
                                {
                                    pos += 1;
                                }
                                if k == "id" {
                                    let (v, np) = parse_json_uint(slice, pos)?;
                                    cur_id = Some(v as u32);
                                    pos = np;
                                } else if k == "content" && bytes.get(pos) == Some(&b'"') {
                                    let (v, np) = parse_json_str(slice, pos)?;
                                    cur_content = Some(v);
                                    pos = np;
                                }
                            }
                        }
                        _ => pos += 1,
                    }
                }
            }
        }

        // Extract "model": { "vocab": { ... }, "merges": [ ... ] }
        if let Some(m_pos) = src.find("\"model\"") {
            let m_slice = &src[m_pos..];
            if let Some(v_pos) = m_slice.find("\"vocab\"") {
                let v_slice = &m_slice[v_pos..];
                if let Some(obj_start) = v_slice.find('{') {
                    let mut pos = obj_start + 1;
                    let bytes = v_slice.as_bytes();
                    loop {
                        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                            pos += 1;
                        }
                        if pos >= bytes.len() || bytes[pos] == b'}' {
                            break;
                        }
                        if bytes[pos] == b',' {
                            pos += 1;
                            continue;
                        }
                        let (tok, np) = parse_json_str(v_slice, pos)?;
                        pos = np;
                        while pos < bytes.len()
                            && (bytes[pos].is_ascii_whitespace() || bytes[pos] == b':')
                        {
                            pos += 1;
                        }
                        let (id, np2) = parse_json_uint(v_slice, pos)?;
                        pos = np2;
                        vocab.insert(tok, id as u32);
                    }
                }
            }
            if let Some(mg_pos) = m_slice.find("\"merges\"") {
                let mg_slice = &m_slice[mg_pos..];
                if let Some(arr_start) = mg_slice.find('[') {
                    let mut pos = arr_start + 1;
                    let bytes = mg_slice.as_bytes();
                    let mut rank = 0usize;
                    loop {
                        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                            pos += 1;
                        }
                        if pos >= bytes.len() || bytes[pos] == b']' {
                            break;
                        }
                        if bytes[pos] == b',' {
                            pos += 1;
                            continue;
                        }
                        if bytes[pos] == b'"' {
                            let (pair_str, np) = parse_json_str(mg_slice, pos)?;
                            pos = np;
                            if let Some((a, b)) = pair_str.split_once(' ') {
                                merges.insert((a.to_string(), b.to_string()), rank);
                                rank += 1;
                            }
                        } else if bytes[pos] == b'[' {
                            pos += 1;
                            let (a, np1) = parse_json_str(mg_slice, pos)?;
                            pos = np1;
                            while pos < bytes.len()
                                && (bytes[pos] == b',' || bytes[pos].is_ascii_whitespace())
                            {
                                pos += 1;
                            }
                            let (b, np2) = parse_json_str(mg_slice, pos)?;
                            pos = np2;
                            while pos < bytes.len() && bytes[pos] != b']' {
                                pos += 1;
                            }
                            pos += 1;
                            merges.insert((a, b), rank);
                            rank += 1;
                        } else {
                            pos += 1;
                        }
                    }
                }
            }
        }

        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_tok = vec![String::new(); max_id + 1];
        for (t, &id) in &vocab {
            id_to_tok[id as usize] = t.clone();
        }
        specials.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        Ok(Self {
            vocab,
            id_to_tok,
            merges,
            byte_enc,
            byte_dec,
            specials,
        })
    }

    fn bpe_encode_chunk(&self, chunk: &str) -> Vec<u32> {
        if chunk.is_empty() {
            return Vec::new();
        }
        let mut word: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_enc[b as usize].to_string())
            .collect();
        while word.len() > 1 {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..word.len() - 1 {
                if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if best.is_none_or(|(br, _)| rank < br) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, idx)) = best else {
                break;
            };
            let merged = format!("{}{}", word[idx], word[idx + 1]);
            word[idx] = merged;
            word.remove(idx + 1);
        }
        word.into_iter()
            .filter_map(|t| self.vocab.get(&t).copied())
            .collect()
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, &str, u32)> = None;
            for (sp, id) in &self.specials {
                if let Some(idx) = rest.find(sp.as_str()) {
                    if earliest.is_none_or(|(ei, _, _)| idx < ei) {
                        earliest = Some((idx, sp.as_str(), *id));
                    }
                }
            }
            match earliest {
                Some((idx, sp, id)) => {
                    for piece in split_words_preserving_spaces(&rest[..idx]) {
                        out.extend(self.bpe_encode_chunk(piece));
                    }
                    out.push(id);
                    rest = &rest[idx + sp.len()..];
                }
                None => {
                    for piece in split_words_preserving_spaces(rest) {
                        out.extend(self.bpe_encode_chunk(piece));
                    }
                    break;
                }
            }
        }
        out
    }

    fn decode_token(&self, id: u32) -> String {
        let tok = self
            .id_to_tok
            .get(id as usize)
            .map(String::as_str)
            .unwrap_or("");
        if tok.starts_with("<|") && tok.ends_with("|>") {
            return String::new();
        }
        let bytes: Vec<u8> = tok
            .chars()
            .filter_map(|c| self.byte_dec.get(&c).copied())
            .collect();
        String::from_utf8_lossy(&bytes).to_string()
    }
}

fn split_words_preserving_spaces(s: &str) -> Vec<&str> {
    let mut res = Vec::new();
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            if i > start {
                res.push(&s[start..i]);
            }
            res.push(&s[i..i + 1]);
            start = i + 1;
            i += 1;
        } else if bytes[i] == b' ' && i > start && bytes[i - 1] != b' ' {
            res.push(&s[start..i]);
            start = i;
            i += 1;
        } else {
            i += 1;
        }
    }
    if start < bytes.len() {
        res.push(&s[start..]);
    }
    res
}

fn parse_json_str(s: &str, start: usize) -> Result<(String, usize), String> {
    let bytes = s.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return Err(format!("expected '\"' at {start}"));
    }
    let mut i = start + 1;
    let mut out = String::new();
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                i += 1;
                if i >= bytes.len() {
                    break;
                }
                match bytes[i] {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' if i + 4 < bytes.len() => {
                        if let Ok(cp) = u32::from_str_radix(&s[i + 1..i + 5], 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                        i += 4;
                    }
                    other => out.push(other as char),
                }
                i += 1;
            }
            b'"' => return Ok((out, i + 1)),
            _ => {
                let ch = s[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    Err("unterminated JSON string".to_string())
}

fn parse_json_uint(s: &str, mut pos: usize) -> Result<(usize, usize), String> {
    let bytes = s.as_bytes();
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let start = pos;
    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
        pos += 1;
    }
    let val = s[start..pos].parse::<usize>().map_err(|e| e.to_string())?;
    Ok((val, pos))
}

fn apply_rope_neox(vec: &mut [f32], num_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = (pos as f32) * freq;
            let (s, c) = angle.sin_cos();
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            vec[base + i] = x0 * c - x1 * s;
            vec[base + i + half] = x0 * s + x1 * c;
        }
    }
}

struct LayerWeights {
    in_norm: GpuBuffer,
    post_norm: GpuBuffer,
    q_w: GpuBuffer,
    q_b: GpuBuffer,
    k_w: GpuBuffer,
    k_b: GpuBuffer,
    v_w: GpuBuffer,
    v_b: GpuBuffer,
    o_w: GpuBuffer,
    gate_w: GpuBuffer,
    up_w: GpuBuffer,
    down_w: GpuBuffer,
}

struct VkLayerWeights {
    in_norm: VulkanBuffer,
    post_norm: VulkanBuffer,
    q_w: VulkanBuffer,
    q_b: VulkanBuffer,
    k_w: VulkanBuffer,
    k_b: VulkanBuffer,
    v_w: VulkanBuffer,
    v_b: VulkanBuffer,
    o_w: VulkanBuffer,
    gate_w: VulkanBuffer,
    up_w: VulkanBuffer,
    down_w: VulkanBuffer,
}

struct CliArgs {
    backend: String,
    model_dir: String,
    serve: Option<String>,
    max_tokens: usize,
    prompt: String,
}

struct QwenConfig {
    hidden: usize,
    num_layers: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    ffn_dim: usize,
    vocab_size: usize,
    rms_eps: f32,
    rope_theta: f32,
}

impl QwenConfig {
    fn extract_num(json: &str, key: &str) -> Option<f64> {
        let pat = format!("\"{}\"", key);
        let idx = json.find(&pat)?;
        let rest = &json[idx + pat.len()..];
        let colon = rest.find(':')?;
        let val = rest[colon + 1..].trim_start();
        let end = val
            .find(|c: char| {
                !c.is_ascii_digit() && c != '.' && c != '-' && c != 'e' && c != 'E' && c != '+'
            })
            .unwrap_or(val.len());
        val[..end].parse::<f64>().ok()
    }

    fn from_dir(dir: &Path) -> Self {
        let mut cfg = Self {
            hidden: 896,
            num_layers: 24,
            num_q_heads: 14,
            num_kv_heads: 2,
            head_dim: 64,
            ffn_dim: 4864,
            vocab_size: 151936,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
        };
        if let Ok(text) = std::fs::read_to_string(dir.join("config.json")) {
            if let Some(v) = Self::extract_num(&text, "hidden_size") {
                cfg.hidden = v as usize;
            }
            if let Some(v) = Self::extract_num(&text, "num_hidden_layers") {
                cfg.num_layers = v as usize;
            }
            if let Some(v) = Self::extract_num(&text, "num_attention_heads") {
                cfg.num_q_heads = (v as usize).max(1);
            }
            if let Some(v) = Self::extract_num(&text, "num_key_value_heads") {
                cfg.num_kv_heads = (v as usize).max(1);
            }
            if let Some(v) = Self::extract_num(&text, "intermediate_size") {
                cfg.ffn_dim = v as usize;
            }
            if let Some(v) = Self::extract_num(&text, "vocab_size") {
                cfg.vocab_size = v as usize;
            }
            if let Some(v) = Self::extract_num(&text, "rms_norm_eps") {
                cfg.rms_eps = v as f32;
            }
            if let Some(v) = Self::extract_num(&text, "rope_theta") {
                cfg.rope_theta = v as f32;
            }
            cfg.head_dim = cfg.hidden / cfg.num_q_heads;
        }
        cfg
    }
}

fn parse_cli_args() -> CliArgs {
    let mut backend = "cuda".to_string();
    let mut model_dir = "models/Qwen2.5-0.5B-Instruct".to_string();
    let mut serve: Option<String> = None;
    let mut max_tokens = 512usize;
    let mut prompt: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--backend" {
            if let Some(b) = args.next() {
                backend = b.to_lowercase();
            }
        } else if let Some(b) = arg.strip_prefix("--backend=") {
            backend = b.to_lowercase();
        } else if arg == "--model" {
            if let Some(m) = args.next() {
                model_dir = m;
            }
        } else if let Some(m) = arg.strip_prefix("--model=") {
            model_dir = m.to_string();
        } else if arg == "--max-tokens" {
            if let Some(n) = args.next().and_then(|s| s.parse::<usize>().ok()) {
                max_tokens = n.max(1);
            }
        } else if let Some(n) = arg
            .strip_prefix("--max-tokens=")
            .and_then(|s| s.parse::<usize>().ok())
        {
            max_tokens = n.max(1);
        } else if arg == "--serve" {
            let next = args.next();
            if let Some(addr) = next {
                if addr.starts_with("--") {
                    serve = Some("127.0.0.1:8080".to_string());
                    if let Some(b) = addr.strip_prefix("--backend=") {
                        backend = b.to_lowercase();
                    }
                } else {
                    serve = Some(addr);
                }
            } else {
                serve = Some("127.0.0.1:8080".to_string());
            }
        } else if let Some(addr) = arg.strip_prefix("--serve=") {
            serve = Some(addr.to_string());
        } else if prompt.is_none() {
            prompt = Some(arg);
        }
    }
    CliArgs {
        backend,
        model_dir,
        serve,
        max_tokens,
        prompt: prompt.unwrap_or_else(|| "What is 2 + 2? Answer briefly.".to_string()),
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn extract_last_json_string(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let idx = body.rfind(&pat)?;
    let rest = &body[idx + pat.len()..];
    let colon = rest.find(':')?;
    let after_colon = rest[colon + 1..].trim_start();
    if !after_colon.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = after_colon[1..].chars();
    while let Some(c) = chars.next() {
        if c == '"' {
            return Some(out);
        } else if c == '\\' {
            match chars.next()? {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                other => out.push(other),
            }
        } else {
            out.push(c);
        }
    }
    None
}

fn serve_http<F>(
    addr: &str,
    backend: &str,
    mut infer_fn: F,
) -> Result<(), Box<dyn std::error::Error>>
where
    F: FnMut(&str) -> Result<(String, usize, usize), String>,
{
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    let listener = TcpListener::bind(addr)?;
    println!(
        "Tessera OpenAI-compatible server listening on http://{} (backend={})",
        addr, backend
    );
    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(_) => continue,
        };
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut req_line = String::new();
        if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
            continue;
        }
        let mut content_len = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
                break;
            }
            if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                content_len = v.trim().parse::<usize>().unwrap_or(0);
            }
        }
        let mut body_bytes = vec![0u8; content_len.min(1024 * 1024)];
        if content_len > 0 {
            let _ = reader.read_exact(&mut body_bytes);
        }
        let body = String::from_utf8_lossy(&body_bytes);

        let (status, content_type, resp_body) = if req_line.starts_with("OPTIONS ") {
            ("204 No Content", "text/plain", String::new())
        } else if req_line.starts_with("GET / ") || req_line.starts_with("GET /index.html ") {
            (
                "200 OK",
                "text/html; charset=utf-8",
                include_str!("../../../../examples/chat_ui.html").to_string(),
            )
        } else if req_line.starts_with("GET /health") {
            (
                "200 OK",
                "application/json",
                format!(
                    "{{\"status\":\"ok\",\"backend\":\"{}\",\"model\":\"Qwen2.5-0.5B-Instruct\"}}",
                    backend
                ),
            )
        } else if req_line.starts_with("POST /v1/chat/completions") {
            let prompt = extract_last_json_string(&body, "content")
                .or_else(|| extract_last_json_string(&body, "prompt"))
                .unwrap_or_else(|| "Hello".to_string());
            match infer_fn(&prompt) {
                    Ok((reply, p_toks, c_toks)) => (
                        "200 OK",
                        "application/json",
                        format!(
                            "{{\"id\":\"chatcmpl-tessera\",\"object\":\"chat.completion\",\"model\":\"Qwen2.5-0.5B-Instruct\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                            json_escape(&reply),
                            p_toks,
                            c_toks,
                            p_toks + c_toks
                        ),
                    ),
                    Err(e) => (
                        "500 Internal Server Error",
                        "application/json",
                        format!("{{\"error\":\"{}\"}}", json_escape(&e)),
                    ),
                }
        } else {
            (
                "404 Not Found",
                "application/json",
                "{\"error\":\"Use GET /, GET /health, or POST /v1/chat/completions\"}".to_string(),
            )
        };

        let resp = format!(
            "HTTP/1.1 {}\r\nContent-Type: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            status,
            content_type,
            resp_body.len(),
            resp_body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gqa_attention_step(
    q_host: &mut [f32],
    k_host: &mut [f32],
    v_host: &[f32],
    kv_cache_k: &mut [Vec<f32>],
    kv_cache_v: &mut [Vec<f32>],
    attn_host: &mut [f32],
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    rope_theta: f32,
) {
    apply_rope_neox(q_host, num_q_heads, head_dim, pos, rope_theta);
    apply_rope_neox(k_host, num_kv_heads, head_dim, pos, rope_theta);

    for kv_h in 0..num_kv_heads {
        kv_cache_k[kv_h].extend_from_slice(&k_host[kv_h * head_dim..(kv_h + 1) * head_dim]);
        kv_cache_v[kv_h].extend_from_slice(&v_host[kv_h * head_dim..(kv_h + 1) * head_dim]);
    }

    let seq_len_cur = pos + 1;
    let group_size = num_q_heads / num_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    for q_h in 0..num_q_heads {
        let kv_h = q_h / group_size;
        let q_vec = &q_host[q_h * head_dim..(q_h + 1) * head_dim];
        let kc = &kv_cache_k[kv_h];
        let vc = &kv_cache_v[kv_h];
        let mut scores = Vec::with_capacity(seq_len_cur);
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..seq_len_cur {
            let k_vec = &kc[t * head_dim..(t + 1) * head_dim];
            let dot: f32 = q_vec.iter().zip(k_vec).map(|(a, b)| a * b).sum();
            let s = dot * scale;
            max_s = max_s.max(s);
            scores.push(s);
        }
        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_exp += *s;
        }
        let out_slice = &mut attn_host[q_h * head_dim..(q_h + 1) * head_dim];
        out_slice.fill(0.0);
        for (t, &w) in scores.iter().enumerate() {
            let prob = w / sum_exp;
            let v_vec = &vc[t * head_dim..(t + 1) * head_dim];
            for (o, &vv) in out_slice.iter_mut().zip(v_vec) {
                *o += prob * vv;
            }
        }
    }
}

fn run_vulkan(
    tok: &BpeTokenizer,
    st: &SafetensorsFile,
    embed_bf16: &[u16],
    prompt_arg: &str,
    max_tokens: usize,
    t_load: Instant,
) -> Result<(), Box<dyn std::error::Error>> {
    let vk = VulkanContext::init()?;
    let hidden = 896usize;
    let num_layers = 24usize;
    let num_q_heads = 14usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;
    let kv_dim = num_kv_heads * head_dim;
    let ffn_dim = 4864usize;
    let vocab_size = 151936usize;
    let rms_eps = 1e-6f32;
    let rope_theta = 1_000_000.0f32;

    let d_embed_w = vk.alloc_buffer(embed_bf16.len() * 2)?;
    d_embed_w.upload_u16(embed_bf16)?;

    let final_norm = st.tensor_f32_vec("model.norm.weight")?;
    let d_final_norm = vk.alloc_buffer(final_norm.len() * 4)?;
    d_final_norm.upload_f32(&final_norm)?;

    let upload_f32 = |name: &str| -> Result<VulkanBuffer, String> {
        let v = st.tensor_f32_vec(name)?;
        let buf = vk.alloc_buffer(v.len() * 4)?;
        buf.upload_f32(&v)?;
        Ok(buf)
    };
    let upload_bf16 = |name: &str| -> Result<VulkanBuffer, String> {
        let v = st.tensor_bf16_bits(name)?;
        let buf = vk.alloc_buffer(v.len() * 2)?;
        buf.upload_u16(&v)?;
        Ok(buf)
    };

    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let p = format!("model.layers.{l}");
        layers.push(VkLayerWeights {
            in_norm: upload_f32(&format!("{p}.input_layernorm.weight"))?,
            post_norm: upload_f32(&format!("{p}.post_attention_layernorm.weight"))?,
            q_w: upload_bf16(&format!("{p}.self_attn.q_proj.weight"))?,
            q_b: upload_f32(&format!("{p}.self_attn.q_proj.bias"))?,
            k_w: upload_bf16(&format!("{p}.self_attn.k_proj.weight"))?,
            k_b: upload_f32(&format!("{p}.self_attn.k_proj.bias"))?,
            v_w: upload_bf16(&format!("{p}.self_attn.v_proj.weight"))?,
            v_b: upload_f32(&format!("{p}.self_attn.v_proj.bias"))?,
            o_w: upload_bf16(&format!("{p}.self_attn.o_proj.weight"))?,
            gate_w: upload_bf16(&format!("{p}.mlp.gate_proj.weight"))?,
            up_w: upload_bf16(&format!("{p}.mlp.up_proj.weight"))?,
            down_w: upload_bf16(&format!("{p}.mlp.down_proj.weight"))?,
        });
    }
    println!(
        "Loaded 24 layers + 151,936 vocab onto Vulkan ({}) in {:.2?}",
        vk.device_name,
        t_load.elapsed()
    );

    let spv_gen = SpirvGenerator::new();
    let k_rms = vk.compile_compute(
        &spv_gen.emit_vulkan_rmsnorm(
            "qwen_rms",
            &RMSNormConfig {
                num_rows: 1,
                hidden_dim: hidden,
                eps: rms_eps,
            },
        ),
        3,
        4,
    )?;
    let k_lin = vk.compile_compute(
        &spv_gen.emit_vulkan_linear_bf16("qwen_lin", false, false),
        4,
        8,
    )?;
    let k_lin_bias = vk.compile_compute(
        &spv_gen.emit_vulkan_linear_bf16("qwen_lin_bias", true, false),
        4,
        8,
    )?;
    let k_lin_res = vk.compile_compute(
        &spv_gen.emit_vulkan_linear_bf16("qwen_lin_res", false, true),
        4,
        8,
    )?;
    let k_swiglu = vk.compile_compute(&spv_gen.emit_vulkan_swiglu("qwen_swiglu"), 3, 4)?;

    let d_x = vk.alloc_buffer(hidden * 4)?;
    let d_norm = vk.alloc_buffer(hidden * 4)?;
    let d_q = vk.alloc_buffer(hidden * 4)?;
    let d_k = vk.alloc_buffer(kv_dim * 4)?;
    let d_v = vk.alloc_buffer(kv_dim * 4)?;
    let d_attn = vk.alloc_buffer(hidden * 4)?;
    let d_gate = vk.alloc_buffer(ffn_dim * 4)?;
    let d_up = vk.alloc_buffer(ffn_dim * 4)?;
    let d_swi = vk.alloc_buffer(ffn_dim * 4)?;
    let d_logits = vk.alloc_buffer(vocab_size * 4)?;
    let d_dummy_bias = vk.alloc_buffer(4)?;

    let mut kv_cache_k = vec![vec![Vec::<f32>::new(); num_kv_heads]; num_layers];
    let mut kv_cache_v = vec![vec![Vec::<f32>::new(); num_kv_heads]; num_layers];

    let chat_prompt = format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
        prompt_arg
    );
    let prompt_ids = tok.encode(&chat_prompt);
    let eos_id = 151645u32;
    let eos2_id = 151643u32;

    let mut q_host = vec![0.0f32; hidden];
    let mut k_host = vec![0.0f32; kv_dim];
    let mut v_host = vec![0.0f32; kv_dim];
    let mut attn_host = vec![0.0f32; hidden];
    let mut logits_host = vec![0.0f32; vocab_size];

    let pc_hidden = (hidden as u32).to_ne_bytes();
    let pc_ffn = (ffn_dim as u32).to_ne_bytes();
    let pc_hh: [u8; 8] = [(hidden as u32).to_ne_bytes(), (hidden as u32).to_ne_bytes()]
        .concat()
        .try_into()
        .unwrap();
    let pc_kvh: [u8; 8] = [(kv_dim as u32).to_ne_bytes(), (hidden as u32).to_ne_bytes()]
        .concat()
        .try_into()
        .unwrap();
    let pc_fh: [u8; 8] = [
        (ffn_dim as u32).to_ne_bytes(),
        (hidden as u32).to_ne_bytes(),
    ]
    .concat()
    .try_into()
    .unwrap();
    let pc_hf: [u8; 8] = [
        (hidden as u32).to_ne_bytes(),
        (ffn_dim as u32).to_ne_bytes(),
    ]
    .concat()
    .try_into()
    .unwrap();
    let pc_vh: [u8; 8] = [
        (vocab_size as u32).to_ne_bytes(),
        (hidden as u32).to_ne_bytes(),
    ]
    .concat()
    .try_into()
    .unwrap();

    let mut run_token = |token_id: u32, pos: usize, compute_logits: bool| -> Result<u32, String> {
        if pos == 0 {
            for layer_k in &mut kv_cache_k {
                for head in layer_k {
                    head.clear();
                }
            }
            for layer_v in &mut kv_cache_v {
                for head in layer_v {
                    head.clear();
                }
            }
        }
        let emb_off = token_id as usize * hidden;
        let x_init: Vec<f32> = embed_bf16[emb_off..emb_off + hidden]
            .iter()
            .map(|&b| f32::from_bits((b as u32) << 16))
            .collect();
        d_x.upload_f32(&x_init)?;

        for (l_idx, lw) in layers.iter().enumerate() {
            vk.dispatch(&k_rms, &[&d_x, &lw.in_norm, &d_norm], &pc_hidden, (1, 1, 1))?;
            vk.dispatch(
                &k_lin_bias,
                &[&d_norm, &lw.q_w, &d_q, &lw.q_b],
                &pc_hh,
                (hidden as u32, 1, 1),
            )?;
            vk.dispatch(
                &k_lin_bias,
                &[&d_norm, &lw.k_w, &d_k, &lw.k_b],
                &pc_kvh,
                (kv_dim as u32, 1, 1),
            )?;
            vk.dispatch(
                &k_lin_bias,
                &[&d_norm, &lw.v_w, &d_v, &lw.v_b],
                &pc_kvh,
                (kv_dim as u32, 1, 1),
            )?;

            d_q.download_f32(&mut q_host)?;
            d_k.download_f32(&mut k_host)?;
            d_v.download_f32(&mut v_host)?;

            gqa_attention_step(
                &mut q_host,
                &mut k_host,
                &v_host,
                &mut kv_cache_k[l_idx],
                &mut kv_cache_v[l_idx],
                &mut attn_host,
                num_q_heads,
                num_kv_heads,
                head_dim,
                pos,
                rope_theta,
            );
            d_attn.upload_f32(&attn_host)?;

            vk.dispatch(
                &k_lin_res,
                &[&d_attn, &lw.o_w, &d_x, &d_dummy_bias],
                &pc_hh,
                (hidden as u32, 1, 1),
            )?;
            vk.dispatch(
                &k_rms,
                &[&d_x, &lw.post_norm, &d_norm],
                &pc_hidden,
                (1, 1, 1),
            )?;
            vk.dispatch(
                &k_lin,
                &[&d_norm, &lw.gate_w, &d_gate, &d_dummy_bias],
                &pc_fh,
                (ffn_dim as u32, 1, 1),
            )?;
            vk.dispatch(
                &k_lin,
                &[&d_norm, &lw.up_w, &d_up, &d_dummy_bias],
                &pc_fh,
                (ffn_dim as u32, 1, 1),
            )?;
            vk.dispatch(
                &k_swiglu,
                &[&d_gate, &d_up, &d_swi],
                &pc_ffn,
                ((ffn_dim as u32).div_ceil(128), 1, 1),
            )?;
            vk.dispatch(
                &k_lin_res,
                &[&d_swi, &lw.down_w, &d_x, &d_dummy_bias],
                &pc_hf,
                (hidden as u32, 1, 1),
            )?;
        }

        if !compute_logits {
            return Ok(0);
        }

        vk.dispatch(
            &k_rms,
            &[&d_x, &d_final_norm, &d_norm],
            &pc_hidden,
            (1, 1, 1),
        )?;
        vk.dispatch(
            &k_lin,
            &[&d_norm, &d_embed_w, &d_logits, &d_dummy_bias],
            &pc_vh,
            (vocab_size as u32, 1, 1),
        )?;
        d_logits.download_f32(&mut logits_host)?;
        let next_id = logits_host
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(eos_id);
        Ok(next_id)
    };

    println!("Prompt: {}", prompt_arg);
    print!("Assistant: ");
    let mut pos = 0usize;
    let mut next_tok = 0u32;
    for (idx, &tid) in prompt_ids.iter().enumerate() {
        next_tok = run_token(tid, pos, idx + 1 == prompt_ids.len())?;
        pos += 1;
    }

    let t_gen = Instant::now();
    let mut gen_tokens = 0usize;
    let max_new = max_tokens;
    while gen_tokens < max_new && next_tok != eos_id && next_tok != eos2_id {
        let piece = tok.decode_token(next_tok);
        print!("{}", piece);
        gen_tokens += 1;
        next_tok = run_token(next_tok, pos, true)?;
        pos += 1;
    }
    println!();
    let elapsed = t_gen.elapsed();
    if gen_tokens > 0 {
        println!(
            "Generated {} tokens in {:.2?} ({:.2} tok/s)",
            gen_tokens,
            elapsed,
            gen_tokens as f64 / elapsed.as_secs_f64()
        );
    }

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_cli_args();
    let model_dir = Path::new(&cli.model_dir);
    let qcfg = QwenConfig::from_dir(model_dir);

    println!(
        "Loading Qwen2.5 from {} (hidden={}, layers={}, backend={})...",
        model_dir.display(),
        qcfg.hidden,
        qcfg.num_layers,
        cli.backend
    );
    let t_load = Instant::now();
    let tok = BpeTokenizer::from_tokenizer_json(&model_dir.join("tokenizer.json"))?;
    let st = SafetensorsFile::open(model_dir.join("model.safetensors"))?;
    let embed_bf16 = st.tensor_bf16_bits("model.embed_tokens.weight")?;

    if cli.backend == "vulkan" {
        return run_vulkan(&tok, &st, &embed_bf16, &cli.prompt, cli.max_tokens, t_load);
    }

    let gpu = GpuContext::init()?;
    let sm = gpu.ptx_target_sm();
    let cache = KernelCache::new();
    let stream = gpu.create_stream(true)?;

    let hidden = qcfg.hidden;
    let num_layers = qcfg.num_layers;
    let num_q_heads = qcfg.num_q_heads;
    let num_kv_heads = qcfg.num_kv_heads;
    let head_dim = qcfg.head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let ffn_dim = qcfg.ffn_dim;
    let vocab_size = qcfg.vocab_size;
    let rms_eps = qcfg.rms_eps;
    let rope_theta = qcfg.rope_theta;

    let d_embed_w = gpu.alloc(embed_bf16.len() * 2)?;
    d_embed_w.upload(&embed_bf16)?;

    let final_norm = st.tensor_f32_vec("model.norm.weight")?;
    let d_final_norm = gpu.alloc(final_norm.len() * 4)?;
    d_final_norm.upload(&final_norm)?;

    let upload_f32 = |name: &str| -> Result<GpuBuffer, String> {
        let v = st.tensor_f32_vec(name)?;
        let buf = gpu.alloc(v.len() * 4)?;
        buf.upload(&v)?;
        Ok(buf)
    };
    let upload_bf16 = |name: &str| -> Result<GpuBuffer, String> {
        let v = st.tensor_bf16_bits(name)?;
        let buf = gpu.alloc(v.len() * 2)?;
        buf.upload(&v)?;
        Ok(buf)
    };

    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let p = format!("model.layers.{l}");
        layers.push(LayerWeights {
            in_norm: upload_f32(&format!("{p}.input_layernorm.weight"))?,
            post_norm: upload_f32(&format!("{p}.post_attention_layernorm.weight"))?,
            q_w: upload_bf16(&format!("{p}.self_attn.q_proj.weight"))?,
            q_b: upload_f32(&format!("{p}.self_attn.q_proj.bias"))?,
            k_w: upload_bf16(&format!("{p}.self_attn.k_proj.weight"))?,
            k_b: upload_f32(&format!("{p}.self_attn.k_proj.bias"))?,
            v_w: upload_bf16(&format!("{p}.self_attn.v_proj.weight"))?,
            v_b: upload_f32(&format!("{p}.self_attn.v_proj.bias"))?,
            o_w: upload_bf16(&format!("{p}.self_attn.o_proj.weight"))?,
            gate_w: upload_bf16(&format!("{p}.mlp.gate_proj.weight"))?,
            up_w: upload_bf16(&format!("{p}.mlp.up_proj.weight"))?,
            down_w: upload_bf16(&format!("{p}.mlp.down_proj.weight"))?,
        });
    }
    println!(
        "Loaded {} layers + {} vocab onto {} in {:.2?}",
        num_layers,
        vocab_size,
        gpu.device_name,
        t_load.elapsed()
    );

    let ptx_gen = PtxGenerator::new(sm);
    let k_rms = cache.get_or_compile(
        &gpu,
        KernelCacheKey::new(
            "rmsnorm",
            "f32",
            format!("{}_{:x}", hidden, rms_eps.to_bits()),
            sm,
        ),
        "qwen_rms",
        || {
            ptx_gen.emit_rmsnorm(
                "qwen_rms",
                &RMSNormConfig {
                    num_rows: 1,
                    hidden_dim: hidden,
                    eps: rms_eps,
                },
            )
        },
    )?;
    let k_lin = cache.get_or_compile(
        &gpu,
        KernelCacheKey::new("linear", "bf16", "plain", sm),
        "qwen_lin",
        || ptx_gen.emit_linear_bf16_f32("qwen_lin", false, false),
    )?;
    let k_lin_bias = cache.get_or_compile(
        &gpu,
        KernelCacheKey::new("linear", "bf16", "bias", sm),
        "qwen_lin_bias",
        || ptx_gen.emit_linear_bf16_f32("qwen_lin_bias", true, false),
    )?;
    let k_lin_res = cache.get_or_compile(
        &gpu,
        KernelCacheKey::new("linear", "bf16", "res", sm),
        "qwen_lin_res",
        || ptx_gen.emit_linear_bf16_f32("qwen_lin_res", false, true),
    )?;
    let k_swiglu = cache.get_or_compile(
        &gpu,
        KernelCacheKey::new("swiglu", "f32", format!("{}", ffn_dim), sm),
        "qwen_swiglu",
        || {
            ptx_gen.emit_swiglu(
                "qwen_swiglu",
                &SwiGLUConfig {
                    num_elements: ffn_dim,
                },
            )
        },
    )?;
    let k_rope = cache.get_or_compile(
        &gpu,
        KernelCacheKey::new(
            "rope_neox",
            "f32",
            format!("{:x}", rope_theta.to_bits()),
            sm,
        ),
        "qwen_rope",
        || ptx_gen.emit_rope_neox("qwen_rope", rope_theta),
    )?;

    let d_x = gpu.alloc(hidden * 4)?;
    let d_norm = gpu.alloc(hidden * 4)?;
    let d_q = gpu.alloc(hidden * 4)?;
    let d_k = gpu.alloc(kv_dim * 4)?;
    let d_v = gpu.alloc(kv_dim * 4)?;
    let d_attn = gpu.alloc(hidden * 4)?;
    let d_gate = gpu.alloc(ffn_dim * 4)?;
    let d_up = gpu.alloc(ffn_dim * 4)?;
    let d_swi = gpu.alloc(ffn_dim * 4)?;
    let d_logits = gpu.alloc(vocab_size * 4)?;

    let mut kv_cache_k = vec![vec![Vec::<f32>::new(); num_kv_heads]; num_layers];
    let mut kv_cache_v = vec![vec![Vec::<f32>::new(); num_kv_heads]; num_layers];

    let eos_id = 151645u32; // <|im_end|>
    let eos2_id = 151643u32;

    let mut q_host = vec![0.0f32; hidden];
    let mut k_host = vec![0.0f32; kv_dim];
    let mut v_host = vec![0.0f32; kv_dim];
    let mut attn_host = vec![0.0f32; hidden];
    let mut logits_host = vec![0.0f32; vocab_size];

    let mut run_token = |token_id: u32, pos: usize, compute_logits: bool| -> Result<u32, String> {
        if pos == 0 {
            for layer_k in &mut kv_cache_k {
                for head in layer_k {
                    head.clear();
                }
            }
            for layer_v in &mut kv_cache_v {
                for head in layer_v {
                    head.clear();
                }
            }
        }
        let emb_off = token_id as usize * hidden;
        let x_init: Vec<f32> = embed_bf16[emb_off..emb_off + hidden]
            .iter()
            .map(|&b| f32::from_bits((b as u32) << 16))
            .collect();
        d_x.upload(&x_init)?;

        let mut h_u = hidden as u32;
        let mut kv_u = kv_dim as u32;
        let mut ffn_u = ffn_dim as u32;
        let mut v_u = vocab_size as u32;

        let mut px = d_x.dptr;
        let mut pn = d_norm.dptr;
        let mut pq = d_q.dptr;
        let mut pk = d_k.dptr;
        let mut pv = d_v.dptr;
        let mut pa = d_attn.dptr;
        let mut pg = d_gate.dptr;
        let mut pu = d_up.dptr;
        let mut psw = d_swi.dptr;
        let mut plog = d_logits.dptr;

        for (l_idx, lw) in layers.iter().enumerate() {
            let mut pin_nw = lw.in_norm.dptr;
            let mut rms_args: [*mut c_void; 4] = [
                &mut px as *mut _ as *mut c_void,
                &mut pin_nw as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            let mut pqw = lw.q_w.dptr;
            let mut pqb = lw.q_b.dptr;
            let mut q_args: [*mut c_void; 6] = [
                &mut pn as *mut _ as *mut c_void,
                &mut pqw as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut pqb as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            let mut pkw = lw.k_w.dptr;
            let mut pkb = lw.k_b.dptr;
            let mut k_args: [*mut c_void; 6] = [
                &mut pn as *mut _ as *mut c_void,
                &mut pkw as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut pkb as *mut _ as *mut c_void,
                &mut kv_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            let mut pvw = lw.v_w.dptr;
            let mut pvb = lw.v_b.dptr;
            let mut v_args: [*mut c_void; 6] = [
                &mut pn as *mut _ as *mut c_void,
                &mut pvw as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pvb as *mut _ as *mut c_void,
                &mut kv_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];

            unsafe {
                k_rms.launch_on_stream((1, 1, 1), (256, 1, 1), 0, stream.stream, &mut rms_args)?;
                k_lin_bias.launch_on_stream(
                    (h_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    stream.stream,
                    &mut q_args,
                )?;
                k_lin_bias.launch_on_stream(
                    (kv_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    stream.stream,
                    &mut k_args,
                )?;
                k_lin_bias.launch_on_stream(
                    (kv_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    stream.stream,
                    &mut v_args,
                )?;
                let mut hd_u = head_dim as u32;
                let mut pos_u = pos as u32;
                let mut rope_q_args: [*mut c_void; 3] = [
                    &mut pq as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut pos_u as *mut _ as *mut c_void,
                ];
                let mut rope_k_args: [*mut c_void; 3] = [
                    &mut pk as *mut _ as *mut c_void,
                    &mut hd_u as *mut _ as *mut c_void,
                    &mut pos_u as *mut _ as *mut c_void,
                ];
                k_rope.launch_on_stream(
                    (num_q_heads as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream.stream,
                    &mut rope_q_args,
                )?;
                k_rope.launch_on_stream(
                    (num_kv_heads as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream.stream,
                    &mut rope_k_args,
                )?;
            }
            stream.sync()?;
            d_q.download(&mut q_host)?;
            d_k.download(&mut k_host)?;
            d_v.download(&mut v_host)?;

            for kv_h in 0..num_kv_heads {
                kv_cache_k[l_idx][kv_h]
                    .extend_from_slice(&k_host[kv_h * head_dim..(kv_h + 1) * head_dim]);
                kv_cache_v[l_idx][kv_h]
                    .extend_from_slice(&v_host[kv_h * head_dim..(kv_h + 1) * head_dim]);
            }

            // GQA Attention over cached KV [0..=pos]
            let seq_len_cur = pos + 1;
            let group_size = num_q_heads / num_kv_heads;
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            for q_h in 0..num_q_heads {
                let kv_h = q_h / group_size;
                let q_vec = &q_host[q_h * head_dim..(q_h + 1) * head_dim];
                let kc = &kv_cache_k[l_idx][kv_h];
                let vc = &kv_cache_v[l_idx][kv_h];
                let mut scores = Vec::with_capacity(seq_len_cur);
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len_cur {
                    let k_vec = &kc[t * head_dim..(t + 1) * head_dim];
                    let dot: f32 = q_vec.iter().zip(k_vec).map(|(a, b)| a * b).sum();
                    let s = dot * scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let out_slice = &mut attn_host[q_h * head_dim..(q_h + 1) * head_dim];
                out_slice.fill(0.0);
                for (t, &w) in scores.iter().enumerate() {
                    let prob = w / sum_exp;
                    let v_vec = &vc[t * head_dim..(t + 1) * head_dim];
                    for (o, &vv) in out_slice.iter_mut().zip(v_vec) {
                        *o += prob * vv;
                    }
                }
            }
            d_attn.upload(&attn_host)?;

            let mut pow = lw.o_w.dptr;
            let mut o_args: [*mut c_void; 5] = [
                &mut pa as *mut _ as *mut c_void,
                &mut pow as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            let mut ppost_nw = lw.post_norm.dptr;
            let mut post_rms_args: [*mut c_void; 4] = [
                &mut px as *mut _ as *mut c_void,
                &mut ppost_nw as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            let mut pgw = lw.gate_w.dptr;
            let mut gate_args: [*mut c_void; 5] = [
                &mut pn as *mut _ as *mut c_void,
                &mut pgw as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut ffn_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            let mut puw = lw.up_w.dptr;
            let mut up_args: [*mut c_void; 5] = [
                &mut pn as *mut _ as *mut c_void,
                &mut puw as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut ffn_u as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            let mut swi_args: [*mut c_void; 4] = [
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut psw as *mut _ as *mut c_void,
                &mut ffn_u as *mut _ as *mut c_void,
            ];
            let mut pdw = lw.down_w.dptr;
            let mut down_args: [*mut c_void; 5] = [
                &mut psw as *mut _ as *mut c_void,
                &mut pdw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
                &mut ffn_u as *mut _ as *mut c_void,
            ];

            unsafe {
                k_lin_res.launch_on_stream(
                    (h_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    stream.stream,
                    &mut o_args,
                )?;
                k_rms.launch_on_stream(
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    stream.stream,
                    &mut post_rms_args,
                )?;
                k_lin.launch_on_stream(
                    (ffn_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    stream.stream,
                    &mut gate_args,
                )?;
                k_lin.launch_on_stream(
                    (ffn_u.div_ceil(4), 1, 1),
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
                k_lin_res.launch_on_stream(
                    (h_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    stream.stream,
                    &mut down_args,
                )?;
            }
        }

        if !compute_logits {
            stream.sync()?;
            return Ok(0);
        }

        let mut pfn = d_final_norm.dptr;
        let mut final_rms_args: [*mut c_void; 4] = [
            &mut px as *mut _ as *mut c_void,
            &mut pfn as *mut _ as *mut c_void,
            &mut pn as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
        ];
        let mut pew = d_embed_w.dptr;
        let mut lm_args: [*mut c_void; 5] = [
            &mut pn as *mut _ as *mut c_void,
            &mut pew as *mut _ as *mut c_void,
            &mut plog as *mut _ as *mut c_void,
            &mut v_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
        ];
        unsafe {
            k_rms.launch_on_stream(
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut final_rms_args,
            )?;
            k_lin.launch_on_stream(
                (v_u.div_ceil(4), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut lm_args,
            )?;
        }
        stream.sync()?;
        d_logits.download(&mut logits_host)?;
        let next_id = logits_host
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(eos_id);
        Ok(next_id)
    };

    if let Some(addr) = cli.serve {
        serve_http(&addr, "cuda", |user_prompt| {
            let chat_prompt = format!(
                "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                user_prompt
            );
            let prompt_ids = tok.encode(&chat_prompt);
            let mut pos = 0usize;
            let mut next_tok = 0u32;
            for (idx, &tid) in prompt_ids.iter().enumerate() {
                next_tok = run_token(tid, pos, idx + 1 == prompt_ids.len())?;
                pos += 1;
            }
            let mut reply = String::new();
            let mut gen_tokens = 0usize;
            let max_new = cli.max_tokens;
            while gen_tokens < max_new && next_tok != eos_id && next_tok != eos2_id {
                reply.push_str(&tok.decode_token(next_tok));
                gen_tokens += 1;
                next_tok = run_token(next_tok, pos, true)?;
                pos += 1;
            }
            Ok((reply, prompt_ids.len(), gen_tokens))
        })?;
        return Ok(());
    }

    let chat_prompt = format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
        cli.prompt
    );
    let prompt_ids = tok.encode(&chat_prompt);
    println!("Prompt: {}", cli.prompt);
    print!("Assistant: ");
    let mut pos = 0usize;
    let mut next_tok = 0u32;
    for (idx, &tid) in prompt_ids.iter().enumerate() {
        next_tok = run_token(tid, pos, idx + 1 == prompt_ids.len())?;
        pos += 1;
    }

    let t_gen = Instant::now();
    let mut gen_tokens = 0usize;
    let max_new = cli.max_tokens;
    while gen_tokens < max_new && next_tok != eos_id && next_tok != eos2_id {
        let piece = tok.decode_token(next_tok);
        print!("{}", piece);
        gen_tokens += 1;
        next_tok = run_token(next_tok, pos, true)?;
        pos += 1;
    }
    println!();
    let elapsed = t_gen.elapsed();
    if gen_tokens > 0 {
        println!(
            "Generated {} tokens in {:.2?} ({:.2} tok/s)",
            gen_tokens,
            elapsed,
            gen_tokens as f64 / elapsed.as_secs_f64()
        );
    }

    Ok(())
}
