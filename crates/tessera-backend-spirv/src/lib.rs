#![allow(clippy::all)]

use tessera_ir::{
    fusion::FusionEngine, Activation, DType, FlashAttentionConfig, GemmConfig, KernelModule,
    RMSNormConfig, TileOp,
};

pub const SPIRV_MAGIC: u32 = 0x07230203;
pub const SPIRV_VERSION_1_5: u32 = 0x00010500;
pub const TESSERA_GENERATOR_ID: u32 = 0x54455353;

pub struct SpirvGenerator {
    tile_dim: usize,
}

impl SpirvGenerator {
    pub fn new() -> Self {
        Self { tile_dim: 16 }
    }

    pub fn compile(&self, module: &KernelModule) -> String {
        let (optimized, _) = FusionEngine::optimize(module);
        if let Some(fa_cfg) = optimized.ops.iter().find_map(|op| match op {
            TileOp::FlashAttention(cfg) => Some(cfg),
            _ => None,
        }) {
            return self.emit_vulkan_flash_attention(&optimized.name, fa_cfg);
        }
        let config = optimized.gemm_config.clone().unwrap_or_default();
        if matches!(config.a_dtype, DType::I4 | DType::F8E4M3 | DType::F8E5M2) {
            return self.emit_vulkan_quantized_gemm(&optimized.name, &config);
        }
        if config.use_tensor_cores {
            return self.emit_vulkan_coop_gemm(&optimized.name, &config);
        }
        self.emit_vulkan_compute_shader(&optimized.name, &config)
    }

    pub fn emit_vulkan_compute_shader(&self, kernel_name: &str, config: &GemmConfig) -> String {
        let td = self.tile_dim;
        let mut code = String::with_capacity(2048);

        code.push_str("#version 450\n");
        code.push_str(&format!(
            "layout(local_size_x = {}, local_size_y = {}, local_size_z = 1) in;\n\n",
            td, td
        ));

        code.push_str("layout(std430, set = 0, binding = 0) readonly buffer BufferA {\n");
        code.push_str("    float a[];\n");
        code.push_str("};\n\n");

        code.push_str("layout(std430, set = 0, binding = 1) readonly buffer BufferB {\n");
        code.push_str("    float b[];\n");
        code.push_str("};\n\n");

        code.push_str("layout(std430, set = 0, binding = 2) buffer BufferC {\n");
        code.push_str("    float c[];\n");
        code.push_str("};\n\n");

        code.push_str("layout(push_constant) uniform Dimensions {\n");
        code.push_str("    uint m;\n");
        code.push_str("    uint n;\n");
        code.push_str("    uint k;\n");
        code.push_str("} dims;\n\n");

        code.push_str(&format!("shared float s_a[{}][{}];\n", td, td));
        code.push_str(&format!("shared float s_b[{}][{}];\n\n", td, td));

        code.push_str(&format!("void main() /* {} */ {{\n", kernel_name));
        code.push_str("    uint tx = gl_LocalInvocationID.x;\n");
        code.push_str("    uint ty = gl_LocalInvocationID.y;\n");
        code.push_str("    uint bx = gl_WorkGroupID.x;\n");
        code.push_str("    uint by = gl_WorkGroupID.y;\n\n");

        code.push_str(&format!("    uint global_row = by * {}u + ty;\n", td));
        code.push_str(&format!("    uint global_col = bx * {}u + tx;\n\n", td));

        code.push_str("    float acc = 0.0;\n\n");

        code.push_str(&format!(
            "    for (uint k_idx = 0u; k_idx < dims.k; k_idx += {}u) {{\n",
            td
        ));
        code.push_str("        uint curr_k_a = k_idx + tx;\n");
        code.push_str("        if (global_row < dims.m && curr_k_a < dims.k) {\n");
        code.push_str("            s_a[ty][tx] = a[global_row * dims.k + curr_k_a];\n");
        code.push_str("        } else {\n");
        code.push_str("            s_a[ty][tx] = 0.0;\n");
        code.push_str("        }\n\n");

        code.push_str("        uint curr_k_b = k_idx + ty;\n");
        code.push_str("        if (curr_k_b < dims.k && global_col < dims.n) {\n");
        code.push_str("            s_b[ty][tx] = b[curr_k_b * dims.n + global_col];\n");
        code.push_str("        } else {\n");
        code.push_str("            s_b[ty][tx] = 0.0;\n");
        code.push_str("        }\n\n");

        code.push_str("        barrier();\n\n");

        code.push_str(&format!("        for (uint p = 0u; p < {}u; ++p) {{\n", td));
        code.push_str("            acc = fma(s_a[ty][p], s_b[p][tx], acc);\n");
        code.push_str("        }\n\n");

        code.push_str("        barrier();\n");
        code.push_str("    }\n\n");

        match config.activation {
            Activation::None => {}
            Activation::ReLU => code.push_str("    acc = max(acc, 0.0);\n"),
            Activation::GELU => {
                code.push_str("    acc = acc * (1.0 / (1.0 + exp(-1.702 * acc)));\n");
            }
            Activation::Sigmoid => code.push_str("    acc = 1.0 / (1.0 + exp(-acc));\n"),
            Activation::Swish => code.push_str("    acc = acc * (1.0 / (1.0 + exp(-acc)));\n"),
        }

        code.push_str("    if (global_row < dims.m && global_col < dims.n) {\n");
        code.push_str("        c[global_row * dims.n + global_col] = acc;\n");
        code.push_str("    }\n");
        code.push_str("}\n");

        code
    }

    pub fn emit_vulkan_coop_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        let mut code = String::with_capacity(2048);
        code.push_str("#version 450\n");
        code.push_str("#extension GL_KHR_cooperative_matrix : enable\n");
        code.push_str("#extension GL_KHR_shader_subgroup_basic : enable\n");
        code.push_str("#extension GL_EXT_shader_16bit_storage : enable\n");
        code.push_str("layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;\n\n");
        code.push_str(
            "layout(std430, set = 0, binding = 0) readonly buffer BufferA { float16_t a[]; };\n",
        );
        code.push_str(
            "layout(std430, set = 0, binding = 1) readonly buffer BufferB { float16_t b[]; };\n",
        );
        code.push_str("layout(std430, set = 0, binding = 2) buffer BufferC { float c[]; };\n");
        code.push_str(
            "layout(push_constant) uniform Dimensions { uint m; uint n; uint k; } dims;\n\n",
        );
        code.push_str(&format!("void main() /* {} */ {{\n", kernel_name));
        code.push_str("    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> matA;\n");
        code.push_str("    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> matB;\n");
        code.push_str("    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matC = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);\n");
        code.push_str("    uint row = gl_WorkGroupID.y * 16u;\n");
        code.push_str("    uint col = gl_WorkGroupID.x * 16u;\n");
        code.push_str("    for (uint k_idx = 0u; k_idx < dims.k; k_idx += 16u) {\n");
        code.push_str("        coopMatLoad(matA, a, row * dims.k + k_idx, dims.k, gl_CooperativeMatrixLayoutRowMajor);\n");
        code.push_str("        coopMatLoad(matB, b, k_idx * dims.n + col, dims.n, gl_CooperativeMatrixLayoutRowMajor);\n");
        code.push_str("        matC = coopMatMulAdd(matA, matB, matC);\n");
        code.push_str("    }\n");
        if config.activation == Activation::ReLU {
            code.push_str(
                "    for (int i = 0; i < matC.length(); ++i) { matC[i] = max(matC[i], 0.0); }\n",
            );
        }
        code.push_str("    coopMatStore(matC, c, row * dims.n + col, dims.n, gl_CooperativeMatrixLayoutRowMajor);\n");
        code.push_str("}\n");
        code
    }

    /// GLSL function decoding one FP8 byte (E4M3 / E5M2) into a float.
    fn glsl_fp8_decoder(name: &str, dtype: DType) -> String {
        let (eb, mb, bias) = dtype.fp8_layout().unwrap_or((4, 3, 7));
        let special = if dtype == DType::F8E5M2 {
            "    if (e == 31u) r = uintBitsToFloat(m == 0u ? 0x7f800000u : 0x7fc00000u);\n"
        } else {
            "    if (e == 15u && m == 7u) r = uintBitsToFloat(0x7fc00000u);\n"
        };
        format!(
            "float {name}(uint v) {{\n\
             \x20   uint sgn = (v >> 7u) & 1u;\n\
             \x20   uint e = (v >> {mb}u) & {emask}u;\n\
             \x20   uint m = v & {mmask}u;\n\
             \x20   float r;\n\
             \x20   if (e == 0u) r = float(m) * exp2(float({sub}));\n\
             \x20   else r = (1.0 + float(m) / {mden}.0) * exp2(float(int(e) - {bias}));\n\
             {special}\
             \x20   return sgn == 1u ? -r : r;\n\
             }}\n\n",
            emask = (1u32 << eb) - 1,
            mmask = (1u32 << mb) - 1,
            sub = 1 - bias - mb as i32,
            mden = 1u32 << mb,
        )
    }

    pub fn emit_vulkan_quantized_gemm(&self, kernel_name: &str, config: &GemmConfig) -> String {
        let is_int4 = config.a_dtype == DType::I4;
        let mut code = String::with_capacity(2048);
        code.push_str("#version 450\n");
        code.push_str("layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;\n\n");
        code.push_str(
            "layout(std430, set = 0, binding = 0) readonly buffer BufferA { uint a_packed[]; };\n",
        );
        code.push_str(
            "layout(std430, set = 0, binding = 1) readonly buffer BufferB { uint b_packed[]; };\n",
        );
        code.push_str("layout(std430, set = 0, binding = 2) buffer BufferC { float c[]; };\n");
        code.push_str(
            "layout(push_constant) uniform Dimensions { uint m; uint n; uint k; } dims;\n\n",
        );
        if !is_int4 {
            code.push_str(&Self::glsl_fp8_decoder("fp8_decode_a", config.a_dtype));
            let b_dt = if config.b_dtype.fp8_layout().is_some() {
                config.b_dtype
            } else {
                config.a_dtype
            };
            code.push_str(&Self::glsl_fp8_decoder("fp8_decode_b", b_dt));
        }
        code.push_str(&format!(
            "void main() /* {} ({:?}) */ {{\n",
            kernel_name, config.a_dtype
        ));
        code.push_str("    uint row = gl_GlobalInvocationID.y;\n");
        code.push_str("    uint col = gl_GlobalInvocationID.x;\n");
        code.push_str("    if (row >= dims.m || col >= dims.n) return;\n");
        code.push_str("    float acc = 0.0;\n");
        if is_int4 {
            code.push_str("    for (uint k_idx = 0u; k_idx < dims.k; k_idx += 8u) {\n");
            code.push_str("        uint pa = a_packed[(row * dims.k + k_idx) >> 3];\n");
            code.push_str("        uint pb = b_packed[(col * dims.k + k_idx) >> 3];\n");
            code.push_str("        for (uint s = 0u; s < 8u; ++s) {\n");
            code.push_str("            int va = bitfieldExtract(int(pa), int(s * 4u), 4);\n");
            code.push_str("            int vb = bitfieldExtract(int(pb), int(s * 4u), 4);\n");
            code.push_str("            acc += float(va * vb);\n");
            code.push_str("        }\n");
            code.push_str("    }\n");
        } else {
            code.push_str("    for (uint k_idx = 0u; k_idx < dims.k; k_idx += 4u) {\n");
            code.push_str("        uint pa = a_packed[(row * dims.k + k_idx) >> 2];\n");
            code.push_str("        uint pb = b_packed[(col * dims.k + k_idx) >> 2];\n");
            code.push_str("        for (uint s = 0u; s < 4u; ++s) {\n");
            code.push_str("            uint qa = bitfieldExtract(pa, int(s * 8u), 8);\n");
            code.push_str("            uint qb = bitfieldExtract(pb, int(s * 8u), 8);\n");
            code.push_str("            acc += fp8_decode_a(qa) * fp8_decode_b(qb);\n");
            code.push_str("        }\n");
            code.push_str("    }\n");
        }
        code.push_str("    c[row * dims.n + col] = acc;\n");
        code.push_str("}\n");
        code
    }

    pub fn emit_vulkan_flash_attention(
        &self,
        kernel_name: &str,
        config: &FlashAttentionConfig,
    ) -> String {
        let mut code = String::with_capacity(2048);
        code.push_str("#version 450\n");
        code.push_str("layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;\n\n");
        code.push_str(
            "layout(std430, set = 0, binding = 0) readonly buffer BufferQ { float q[]; };\n",
        );
        code.push_str(
            "layout(std430, set = 0, binding = 1) readonly buffer BufferK { float k[]; };\n",
        );
        code.push_str(
            "layout(std430, set = 0, binding = 2) readonly buffer BufferV { float v[]; };\n",
        );
        code.push_str(
            "layout(std430, set = 0, binding = 3) buffer BufferO { float out_buf[]; };\n",
        );
        code.push_str(
            "layout(push_constant) uniform AttnDims { uint seq_len; uint head_dim; } dims;\n",
        );
        code.push_str("shared float smem_red[64];\n\n");
        code.push_str(&format!("void main() /* {} */ {{\n", kernel_name));
        code.push_str("    uint qi = gl_WorkGroupID.x;\n");
        code.push_str("    uint head = gl_WorkGroupID.y;\n");
        code.push_str("    uint tid = gl_LocalInvocationID.x;\n");
        code.push_str("    if (qi >= dims.seq_len) return;\n");
        code.push_str("    uint base = head * dims.seq_len * dims.head_dim;\n");
        code.push_str(&format!(
            "    float scale = {:.8};\n",
            1.0f32 / (config.head_dim as f32).sqrt()
        ));
        code.push_str("    float m_val = -3.402823e38;\n");
        code.push_str("    float l_val = 0.0;\n");
        code.push_str("    uint j_limit = ");
        if config.is_causal {
            code.push_str("min(dims.seq_len, qi + 1u);\n");
        } else {
            code.push_str("dims.seq_len;\n");
        }
        code.push_str("    float o_acc[4] = float[4](0.0, 0.0, 0.0, 0.0);\n");
        code.push_str("    for (uint j = 0u; j < j_limit; ++j) {\n");
        code.push_str("        float partial = 0.0;\n");
        code.push_str("        for (uint e = 0u; e < 4u; ++e) {\n");
        code.push_str("            uint d = tid + e * 64u;\n");
        code.push_str("            if (d < dims.head_dim) partial += q[base + qi * dims.head_dim + d] * k[base + j * dims.head_dim + d];\n");
        code.push_str("        }\n");
        code.push_str("        smem_red[tid] = partial;\n");
        code.push_str("        barrier();\n");
        code.push_str("        for (uint s = 32u; s > 0u; s >>= 1u) { if (tid < s) smem_red[tid] += smem_red[tid + s]; barrier(); }\n");
        code.push_str("        float score = smem_red[0] * scale;\n");
        code.push_str("        float m_new = max(m_val, score);\n");
        code.push_str("        float alpha = (j == 0u) ? 0.0 : exp(m_val - m_new);\n");
        code.push_str("        float beta = exp(score - m_new);\n");
        code.push_str("        l_val = l_val * alpha + beta;\n");
        code.push_str("        for (uint e = 0u; e < 4u; ++e) {\n");
        code.push_str("            uint d = tid + e * 64u;\n");
        code.push_str("            if (d < dims.head_dim) o_acc[e] = o_acc[e] * alpha + beta * v[base + j * dims.head_dim + d];\n");
        code.push_str("        }\n");
        code.push_str("        m_val = m_new;\n");
        code.push_str("        barrier();\n");
        code.push_str("    }\n");
        code.push_str("    for (uint e = 0u; e < 4u; ++e) {\n");
        code.push_str("        uint d = tid + e * 64u;\n");
        code.push_str("        if (d < dims.head_dim) out_buf[base + qi * dims.head_dim + d] = o_acc[e] / l_val;\n");
        code.push_str("    }\n");
        code.push_str("}\n");
        code
    }

    pub fn emit_vulkan_rmsnorm(&self, _kernel_name: &str, config: &RMSNormConfig) -> String {
        format!(
            r#"#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer BufX {{ float x[]; }};
layout(set = 0, binding = 1) readonly buffer BufW {{ float w[]; }};
layout(set = 0, binding = 2) buffer BufOut {{ float y[]; }};

layout(push_constant) uniform Params {{
    uint hidden;
}} params;

shared float s_sum[128];

void main() {{
    uint tid = gl_LocalInvocationID.x;
    uint row = gl_WorkGroupID.x;
    uint base = row * params.hidden;

    float local_ss = 0.0;
    for (uint i = tid; i < params.hidden; i += 128u) {{
        float v = x[base + i];
        local_ss += v * v;
    }}
    s_sum[tid] = local_ss;
    barrier();

    for (uint stride = 64u; stride > 0u; stride >>= 1u) {{
        if (tid < stride) {{
            s_sum[tid] += s_sum[tid + stride];
        }}
        barrier();
    }}

    float inv = inversesqrt(s_sum[0] / float(params.hidden) + {eps});
    for (uint i = tid; i < params.hidden; i += 128u) {{
        y[base + i] = x[base + i] * inv * w[i];
    }}
}}
"#,
            eps = config.eps
        )
    }

    pub fn emit_vulkan_swiglu(&self, _kernel_name: &str) -> String {
        r#"#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer BufGate { float g[]; };
layout(set = 0, binding = 1) readonly buffer BufUp { float u[]; };
layout(set = 0, binding = 2) buffer BufOut { float y[]; };

layout(push_constant) uniform Params {
    uint n;
} params;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < params.n) {
        float v = g[i];
        y[i] = (v / (1.0 + exp(-v))) * u[i];
    }
}
"#
        .to_string()
    }

    pub fn emit_vulkan_linear_bf16(
        &self,
        _kernel_name: &str,
        has_bias: bool,
        has_residual: bool,
    ) -> String {
        let mut code = String::from(
            r#"#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer BufX { float x[]; };
layout(set = 0, binding = 1) readonly buffer BufW { uint w_packed[]; };
"#,
        );
        code.push_str("layout(set = 0, binding = 2) buffer BufY { float y[]; };\n");
        code.push_str(
            r#"layout(set = 0, binding = 3) readonly buffer BufBias { float b[]; };

layout(push_constant) uniform Params {
    uint n;
    uint k;
} params;

shared float s_acc[128];

void main() {
    uint row = gl_WorkGroupID.x;
    if (row >= params.n) { return; }
    uint tid = gl_LocalInvocationID.x;
    uint k_pairs = params.k >> 1u;
    uint row_base = row * k_pairs;

    float acc = 0.0;
    for (uint p = tid; p < k_pairs; p += 128u) {
        uint packed = w_packed[row_base + p];
        float w0 = uintBitsToFloat((packed & 0xFFFFu) << 16u);
        float w1 = uintBitsToFloat(packed & 0xFFFF0000u);
        uint x_idx = p * 2u;
        acc += x[x_idx] * w0 + x[x_idx + 1u] * w1;
    }
    s_acc[tid] = acc;
    barrier();

    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_acc[tid] += s_acc[tid + stride];
        }
        barrier();
    }

    if (tid == 0u) {
        float res = s_acc[0];
"#,
        );
        if has_bias {
            code.push_str("        res += b[row];\n");
        }
        if has_residual {
            code.push_str("        res += y[row];\n");
        }
        code.push_str("        y[row] = res;\n    }\n}\n");
        code
    }

    /// Emits a *structurally valid* SPIR-V 1.5 module containing an empty compute
    /// entry point (`main`, LocalSize 16x16x1). This is a placeholder: the kernel body
    /// is NOT lowered from `_module`. Use the GLSL emitters (`emit_vulkan_*`) with
    /// glslang / naga for real shaders.
    pub fn emit_spirv_binary(&self, _module: &KernelModule) -> Vec<u32> {
        const MAIN: u32 = 1;
        const T_VOID: u32 = 2;
        const T_FN: u32 = 3;
        const LABEL: u32 = 4;
        let mut w = vec![
            SPIRV_MAGIC,
            SPIRV_VERSION_1_5,
            TESSERA_GENERATOR_ID,
            5, // id bound
            0, // schema
        ];
        w.extend([(2 << 16) | 17, 1]); // OpCapability Shader
        w.extend([(3 << 16) | 14, 0, 1]); // OpMemoryModel Logical GLSL450
        w.extend([(5 << 16) | 15, 5, MAIN, 0x6e69_616d, 0]); // OpEntryPoint GLCompute %main "main"
        w.extend([
            (6 << 16) | 16,
            MAIN,
            17, // LocalSize
            self.tile_dim as u32,
            self.tile_dim as u32,
            1,
        ]);
        w.extend([(2 << 16) | 19, T_VOID]); // %void = OpTypeVoid
        w.extend([(3 << 16) | 33, T_FN, T_VOID]); // %fn = OpTypeFunction %void
        w.extend([(5 << 16) | 54, T_VOID, MAIN, 0, T_FN]); // %main = OpFunction
        w.extend([(2 << 16) | 248, LABEL]); // OpLabel
        w.push((1 << 16) | 253); // OpReturn
        w.push((1 << 16) | 56); // OpFunctionEnd
        w
    }
}

impl Default for SpirvGenerator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vulkan_compute_shader_generation() {
        let gen = SpirvGenerator::new();
        let config = GemmConfig::default();
        let code = gen.emit_vulkan_compute_shader("tessera_vulkan_gemm", &config);
        assert!(code.contains("#version 450"));
        assert!(code.contains("layout(local_size_x = 16, local_size_y = 16"));
        assert!(code.contains("barrier()"));
        assert!(code.contains("shared float s_a[16][16]"));
        assert!(code.contains("shared float s_b[16][16]"));
    }

    #[test]
    fn test_spirv_binary_header() {
        let gen = SpirvGenerator::new();
        let module = KernelModule::new("test");
        let binary = gen.emit_spirv_binary(&module);
        assert_eq!(binary[0], SPIRV_MAGIC);
        assert_eq!(binary[1], SPIRV_VERSION_1_5);
        assert_eq!(binary[2], TESSERA_GENERATOR_ID);
    }

    #[test]
    fn test_spirv_binary_instruction_stream_is_well_formed() {
        let words = SpirvGenerator::new().emit_spirv_binary(&KernelModule::new("t"));
        let bound = words[3];
        let mut i = 5;
        let mut max_id = 0;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            assert!(wc >= 1 && i + wc <= words.len(), "bad word count at {i}");
            i += wc;
        }
        assert_eq!(i, words.len());
        for w in &words[5..] {
            if *w < bound {
                max_id = max_id.max(*w);
            }
        }
        assert!(max_id < bound);
        assert_eq!(*words.last().unwrap(), (1 << 16) | 56); // OpFunctionEnd
    }

    #[test]
    fn test_vulkan_fp8_is_decoded_not_treated_as_int8() {
        let cfg = GemmConfig {
            a_dtype: DType::F8E4M3,
            b_dtype: DType::F8E4M3,
            ..GemmConfig::default()
        };
        let code = SpirvGenerator::new().emit_vulkan_quantized_gemm("vk_fp8", &cfg);
        assert!(code.contains("float fp8_decode_a(uint v)"));
        assert!(code.contains("fp8_decode_a(qa) * fp8_decode_b(qb)"));
        assert!(!code.contains("0.015625"));
    }

    #[test]
    fn test_vulkan_coop_flash_and_quantized_parity() {
        let gen = SpirvGenerator::new();
        let coop_cfg = GemmConfig {
            use_tensor_cores: true,
            activation: Activation::ReLU,
            ..GemmConfig::default()
        };
        let coop = gen.emit_vulkan_coop_gemm("vk_coop", &coop_cfg);
        assert!(coop.contains("GL_KHR_cooperative_matrix"));
        assert!(coop.contains("coopMatMulAdd"));
        assert!(coop.contains("max(matC[i], 0.0)"));

        let q_cfg = GemmConfig {
            a_dtype: DType::I4,
            ..GemmConfig::default()
        };
        let quant = gen.emit_vulkan_quantized_gemm("vk_i4", &q_cfg);
        assert!(quant.contains("bitfieldExtract"));

        let mut mod_fa = KernelModule::new("vk_fa");
        mod_fa
            .ops
            .push(TileOp::FlashAttention(FlashAttentionConfig {
                head_dim: 128,
                is_causal: true,
                ..FlashAttentionConfig::default()
            }));
        let fa = gen.compile(&mod_fa);
        assert!(fa.contains("smem_red[64]"));
        assert!(fa.contains("min(dims.seq_len, qi + 1u)"));
    }
}
