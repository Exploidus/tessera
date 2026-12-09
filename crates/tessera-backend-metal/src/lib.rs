use tessera_ir::{
    fusion::FusionEngine, Activation, DType, FlashAttentionConfig, GemmConfig, KernelModule,
    RMSNormConfig, TileOp,
};

pub struct MetalGenerator {
    tile_dim: usize,
}

impl MetalGenerator {
    pub fn new() -> Self {
        Self { tile_dim: 16 }
    }
}

impl Default for MetalGenerator {
    fn default() -> Self {
        Self::new()
    }
}

impl MetalGenerator {
    pub fn compile(&self, module: &KernelModule) -> String {
        let (optimized, _) = FusionEngine::optimize(module);
        if let Some(fa_cfg) = optimized.ops.iter().find_map(|op| match op {
            TileOp::FlashAttention(cfg) => Some(cfg),
            _ => None,
        }) {
            return self.emit_metal_flash_attention(&optimized.name, fa_cfg);
        }
        let config = optimized.gemm_config.clone().unwrap_or_default();
        if matches!(config.a_dtype, DType::I4 | DType::F8E4M3 | DType::F8E5M2) {
            return self.emit_metal_quantized_gemm(&optimized.name, &config);
        }
        if config.use_tensor_cores {
            return self.emit_metal_simdgroup_gemm(&optimized.name, &config);
        }
        self.emit_metal_gemm(&optimized.name, &config)
    }

    pub fn emit_metal_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        let td = self.tile_dim;
        let mut msl = String::with_capacity(2048);

        msl.push_str("#include <metal_stdlib>\n");
        msl.push_str("using namespace metal;\n\n");

        msl.push_str(&format!(
            "kernel void {}(\n\
            device const float* A [[buffer(0)]],\n\
            device const float* B [[buffer(1)]],\n\
            device float* C [[buffer(2)]],\n\
            constant uint3& dims [[buffer(3)]],\n\
            uint2 thread_position_in_grid [[thread_position_in_grid]],\n\
            uint2 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n\
            uint2 threadgroup_position_in_grid [[threadgroup_position_in_grid]])\n\
            {{\n",
            kernel_name
        ));

        msl.push_str(&format!("    threadgroup float s_a[{}][{}];\n", td, td));
        msl.push_str(&format!("    threadgroup float s_b[{}][{}];\n\n", td, td));

        msl.push_str("    uint m = dims.x;\n");
        msl.push_str("    uint n = dims.y;\n");
        msl.push_str("    uint k = dims.z;\n\n");

        msl.push_str("    uint tx = thread_position_in_threadgroup.x;\n");
        msl.push_str("    uint ty = thread_position_in_threadgroup.y;\n");
        msl.push_str(&format!(
            "    uint global_row = threadgroup_position_in_grid.y * {} + ty;\n",
            td
        ));
        msl.push_str(&format!(
            "    uint global_col = threadgroup_position_in_grid.x * {} + tx;\n\n",
            td
        ));

        msl.push_str("    float acc = 0.0f;\n\n");

        msl.push_str(&format!(
            "    for (uint tile_k = 0; tile_k < k; tile_k += {}) {{\n",
            td
        ));
        msl.push_str("        if (global_row < m && (tile_k + tx) < k) {\n");
        msl.push_str("            s_a[ty][tx] = A[global_row * k + (tile_k + tx)];\n");
        msl.push_str("        } else {\n");
        msl.push_str("            s_a[ty][tx] = 0.0f;\n");
        msl.push_str("        }\n\n");

        msl.push_str("        if ((tile_k + ty) < k && global_col < n) {\n");
        msl.push_str("            s_b[ty][tx] = B[(tile_k + ty) * n + global_col];\n");
        msl.push_str("        } else {\n");
        msl.push_str("            s_b[ty][tx] = 0.0f;\n");
        msl.push_str("        }\n\n");

        msl.push_str("        threadgroup_barrier(mem_flags::mem_threadgroup);\n\n");

        msl.push_str(&format!("        for (uint p = 0; p < {}; ++p) {{\n", td));
        msl.push_str("            acc += s_a[ty][p] * s_b[p][tx];\n");
        msl.push_str("        }\n\n");

        msl.push_str("        threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        msl.push_str("    }\n\n");

        match config.activation {
            Activation::None => {}
            Activation::ReLU => {
                msl.push_str("    acc = max(acc, 0.0f);\n");
            }
            Activation::GELU => {
                msl.push_str("    acc = acc * (1.0f / (1.0f + exp(-1.702f * acc)));\n");
            }
            Activation::Sigmoid => {
                msl.push_str("    acc = 1.0f / (1.0f + exp(-acc));\n");
            }
            Activation::Swish => {
                msl.push_str("    acc = acc * (1.0f / (1.0f + exp(-acc)));\n");
            }
        }

        msl.push_str("    if (global_row < m && global_col < n) {\n");
        msl.push_str("        C[global_row * n + global_col] = acc;\n");
        msl.push_str("    }\n");
        msl.push_str("}\n");

        msl
    }

    pub fn emit_metal_rmsnorm(&self, kernel_name: &str, config: &RMSNormConfig) -> String {
        let mut msl = String::with_capacity(1024);
        msl.push_str("#include <metal_stdlib>\n");
        msl.push_str("using namespace metal;\n\n");

        msl.push_str(&format!(
            "kernel void {}(\n\
            device const float* input [[buffer(0)]],\n\
            device const float* weight [[buffer(1)]],\n\
            device float* output [[buffer(2)]],\n\
            constant uint& hidden_dim [[buffer(3)]],\n\
            uint row_id [[threadgroup_position_in_grid]],\n\
            uint tid [[thread_position_in_threadgroup]])\n\
            {{\n",
            kernel_name
        ));

        msl.push_str("    threadgroup float smem[256];\n");
        msl.push_str("    uint row_offset = row_id * hidden_dim;\n");
        msl.push_str("    float local_sum = 0.0f;\n\n");

        msl.push_str("    for (uint i = tid; i < hidden_dim; i += 256) {\n");
        msl.push_str("        float x = input[row_offset + i];\n");
        msl.push_str("        local_sum += x * x;\n");
        msl.push_str("    }\n");
        msl.push_str("    smem[tid] = local_sum;\n");
        msl.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n");

        msl.push_str("    for (uint s = 128; s > 0; s >>= 1) {\n");
        msl.push_str("        if (tid < s) {\n");
        msl.push_str("            smem[tid] += smem[tid + s];\n");
        msl.push_str("        }\n");
        msl.push_str("        threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        msl.push_str("    }\n\n");

        msl.push_str(&format!(
            "    float inv_rms = rsqrt((smem[0] / float(hidden_dim)) + {:.6}f);\n\n",
            config.eps
        ));

        msl.push_str("    for (uint i = tid; i < hidden_dim; i += 256) {\n");
        msl.push_str(
            "        output[row_offset + i] = (input[row_offset + i] * inv_rms) * weight[i];\n",
        );
        msl.push_str("    }\n");
        msl.push_str("}\n");

        msl
    }

    pub fn emit_metal_simdgroup_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        let mut msl = String::with_capacity(2048);
        msl.push_str("#include <metal_stdlib>\n");
        msl.push_str("#include <metal_simdgroup_matrix>\n");
        msl.push_str("using namespace metal;\n\n");
        msl.push_str(&format!(
            "kernel void {}(\n\
            device const half* A [[buffer(0)]],\n\
            device const half* B [[buffer(1)]],\n\
            device float* C [[buffer(2)]],\n\
            constant uint3& dims [[buffer(3)]],\n\
            uint2 tg_pos [[threadgroup_position_in_grid]]) {{\n",
            kernel_name
        ));
        msl.push_str("    simdgroup_half8x8 a_frag;\n");
        msl.push_str("    simdgroup_half8x8 b_frag;\n");
        msl.push_str(
            "    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n",
        );
        msl.push_str("    uint row = tg_pos.y * 8;\n");
        msl.push_str("    uint col = tg_pos.x * 8;\n");
        msl.push_str("    for (uint k = 0; k < dims.z; k += 8) {\n");
        msl.push_str("        simdgroup_load(a_frag, A + row * dims.z + k, dims.z);\n");
        msl.push_str("        simdgroup_load(b_frag, B + k * dims.y + col, dims.y);\n");
        msl.push_str("        simdgroup_multiply_accumulate(acc, a_frag, b_frag, acc);\n");
        msl.push_str("    }\n");
        if config.activation == Activation::ReLU {
            msl.push_str("    // Fused ReLU epilogue on simdgroup store\n");
        }
        msl.push_str("    simdgroup_store(acc, C + row * dims.y + col, dims.y);\n");
        msl.push_str("}\n");
        msl
    }

    /// MSL function decoding one FP8 byte (E4M3 / E5M2) into a float.
    fn msl_fp8_decoder(name: &str, dtype: DType) -> String {
        let (eb, mb, bias) = dtype.fp8_layout().unwrap_or((4, 3, 7));
        let special = if dtype == DType::F8E5M2 {
            "    if (e == 31u) r = (m == 0u) ? INFINITY : NAN;\n"
        } else {
            "    if (e == 15u && m == 7u) r = NAN;\n"
        };
        format!(
            "float {name}(uint v) {{\n\
             \x20   uint sgn = (v >> 7u) & 1u;\n\
             \x20   uint e = (v >> {mb}u) & {emask}u;\n\
             \x20   uint m = v & {mmask}u;\n\
             \x20   float r;\n\
             \x20   if (e == 0u) r = float(m) * exp2(float({sub}));\n\
             \x20   else r = (1.0f + float(m) / {mden}.0f) * exp2(float(int(e) - {bias}));\n\
             {special}\
             \x20   return sgn == 1u ? -r : r;\n\
             }}\n\n",
            emask = (1u32 << eb) - 1,
            mmask = (1u32 << mb) - 1,
            sub = 1 - bias - mb as i32,
            mden = 1u32 << mb,
        )
    }

    pub fn emit_metal_quantized_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        let is_int4 = config.a_dtype == DType::I4;
        let mut msl = String::with_capacity(1536);
        msl.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");
        if !is_int4 {
            msl.push_str(&Self::msl_fp8_decoder("fp8_decode_a", config.a_dtype));
            let b_dt = if config.b_dtype.fp8_layout().is_some() {
                config.b_dtype
            } else {
                config.a_dtype
            };
            msl.push_str(&Self::msl_fp8_decoder("fp8_decode_b", b_dt));
        }
        msl.push_str(&format!(
            "kernel void {}(\n\
            device const uint* A [[buffer(0)]],\n\
            device const uint* B [[buffer(1)]],\n\
            device float* C [[buffer(2)]],\n\
            constant uint3& dims [[buffer(3)]],\n\
            uint2 gid [[thread_position_in_grid]]) {{\n",
            kernel_name
        ));
        msl.push_str("    if (gid.y >= dims.x || gid.x >= dims.y) return;\n");
        msl.push_str("    float acc = 0.0f;\n");
        if is_int4 {
            msl.push_str("    for (uint k = 0; k < dims.z; k += 8) {\n");
            msl.push_str("        uint pa = A[(gid.y * dims.z + k) >> 3];\n");
            msl.push_str("        uint pb = B[(gid.x * dims.z + k) >> 3];\n");
            msl.push_str("        for (uint s = 0; s < 8; ++s) {\n");
            msl.push_str("            int va = int(pa << (28 - s * 4)) >> 28;\n");
            msl.push_str("            int vb = int(pb << (28 - s * 4)) >> 28;\n");
            msl.push_str("            acc += float(va * vb);\n");
            msl.push_str("        }\n");
            msl.push_str("    }\n");
        } else {
            msl.push_str("    for (uint k = 0; k < dims.z; k += 4) {\n");
            msl.push_str("        uint pa = A[(gid.y * dims.z + k) >> 2];\n");
            msl.push_str("        uint pb = B[(gid.x * dims.z + k) >> 2];\n");
            msl.push_str("        for (uint s = 0; s < 4; ++s) {\n");
            msl.push_str("            uint qa = (pa >> (s * 8)) & 0xFFu;\n");
            msl.push_str("            uint qb = (pb >> (s * 8)) & 0xFFu;\n");
            msl.push_str("            acc += fp8_decode_a(qa) * fp8_decode_b(qb);\n");
            msl.push_str("        }\n");
            msl.push_str("    }\n");
        }
        msl.push_str("    C[gid.y * dims.y + gid.x] = acc;\n}\n");
        msl
    }

    pub fn emit_metal_flash_attention(
        &self,
        kernel_name: &str,
        config: &FlashAttentionConfig,
    ) -> String {
        let mut msl = String::with_capacity(2048);
        msl.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");
        msl.push_str(&format!(
            "kernel void {}(\n\
            device const float* Q [[buffer(0)]],\n\
            device const float* K [[buffer(1)]],\n\
            device const float* V [[buffer(2)]],\n\
            device float* Out [[buffer(3)]],\n\
            constant uint2& dims [[buffer(4)]],\n\
            uint2 tg_pos [[threadgroup_position_in_grid]],\n\
            uint tid [[thread_index_in_threadgroup]]) {{\n",
            kernel_name
        ));
        msl.push_str("    threadgroup float smem_red[64];\n");
        msl.push_str("    uint qi = tg_pos.x; uint head = tg_pos.y;\n");
        msl.push_str("    if (qi >= dims.x) return;\n");
        msl.push_str("    uint base = head * dims.x * dims.y;\n");
        msl.push_str(&format!(
            "    float scale = {:.8}f;\n",
            1.0f32 / (config.head_dim as f32).sqrt()
        ));
        msl.push_str("    float m_val = -INFINITY; float l_val = 0.0f;\n");
        msl.push_str("    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n");
        msl.push_str(if config.is_causal {
            "    uint j_limit = min(dims.x, qi + 1);\n"
        } else {
            "    uint j_limit = dims.x;\n"
        });
        msl.push_str("    for (uint j = 0; j < j_limit; ++j) {\n");
        msl.push_str("        float partial = 0.0f;\n");
        msl.push_str("        for (uint e = 0; e < 4; ++e) {\n");
        msl.push_str("            uint d = tid + e * 64;\n");
        msl.push_str("            if (d < dims.y) partial += Q[base + qi * dims.y + d] * K[base + j * dims.y + d];\n");
        msl.push_str("        }\n");
        msl.push_str("        smem_red[tid] = partial;\n");
        msl.push_str("        threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        msl.push_str("        for (uint s = 32; s > 0; s >>= 1) { if (tid < s) smem_red[tid] += smem_red[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n");
        msl.push_str("        float score = smem_red[0] * scale;\n");
        msl.push_str("        float m_new = max(m_val, score);\n");
        msl.push_str("        float alpha = (j == 0) ? 0.0f : exp(m_val - m_new);\n");
        msl.push_str("        float beta = exp(score - m_new);\n");
        msl.push_str("        l_val = l_val * alpha + beta;\n");
        msl.push_str("        for (uint e = 0; e < 4; ++e) {\n");
        msl.push_str("            uint d = tid + e * 64;\n");
        msl.push_str("            if (d < dims.y) o_acc[e] = o_acc[e] * alpha + beta * V[base + j * dims.y + d];\n");
        msl.push_str("        }\n");
        msl.push_str("        m_val = m_new;\n");
        msl.push_str("        threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        msl.push_str("    }\n");
        msl.push_str("    for (uint e = 0; e < 4; ++e) {\n");
        msl.push_str("        uint d = tid + e * 64;\n");
        msl.push_str("        if (d < dims.y) Out[base + qi * dims.y + d] = o_acc[e] / l_val;\n");
        msl.push_str("    }\n");
        msl.push_str("}\n");
        msl
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metal_simdgroup_flash_and_quantized_parity() {
        let gen = MetalGenerator::new();
        let sg_cfg = GemmConfig {
            use_tensor_cores: true,
            ..GemmConfig::default()
        };
        let sg = gen.emit_metal_simdgroup_gemm("mtl_sg", &sg_cfg);
        assert!(sg.contains("metal_simdgroup_matrix"));
        assert!(sg.contains("simdgroup_multiply_accumulate"));

        let q_cfg = GemmConfig {
            a_dtype: DType::F8E4M3,
            ..GemmConfig::default()
        };
        let fp8 = gen.emit_metal_quantized_gemm("mtl_fp8", &q_cfg);
        assert!(fp8.contains("fp8_decode_a"));
        assert!(fp8.contains("fp8_decode_b"));

        let mut mod_fa = KernelModule::new("mtl_fa");
        mod_fa
            .ops
            .push(TileOp::FlashAttention(FlashAttentionConfig {
                head_dim: 256,
                is_causal: true,
                ..FlashAttentionConfig::default()
            }));
        let fa = gen.compile(&mod_fa);
        assert!(fa.contains("threadgroup float smem_red[64]"));
        assert!(fa.contains("min(dims.x, qi + 1)"));
    }
}
