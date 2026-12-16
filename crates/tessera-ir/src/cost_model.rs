use crate::{Activation, DType, GemmConfig};

/// Hardware capability descriptor used by [`CostModel`] (analogous to LLVM's TargetTransformInfo).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuTargetSpec {
    pub sm_arch: u32,
    pub sm_count: u32,
    pub max_threads_per_sm: u32,
    pub max_smem_per_sm: u32,
    pub max_smem_per_block: u32,
    pub regs_per_sm: u32,
}

impl GpuTargetSpec {
    pub fn from_sm(sm_arch: u32, sm_count: Option<u32>) -> Self {
        let (default_sms, max_threads, max_smem_sm) = match sm_arch {
            0..=79 => (40, 1024, 65_536),     // Turing
            80 => (108, 2048, 167_936),       // A100
            86 => (28, 1536, 102_400),        // RTX 3060 / Ampere consumer
            89 => (24, 1536, 102_400),        // RTX 4060 / Ada
            90..=120 => (132, 2048, 233_472), // H100+
            _ => (28, 1536, 102_400),
        };
        Self {
            sm_arch,
            sm_count: sm_count.unwrap_or(default_sms).max(1),
            max_threads_per_sm: max_threads,
            max_smem_per_sm: max_smem_sm,
            max_smem_per_block: 49_152,
            regs_per_sm: 65_536,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GemmSchedule {
    pub config: GemmConfig,
    pub split_k: u32,
    pub stages: u32,
    pub total_ctas: u32,
    pub blocks_per_sm: u32,
    pub est_waves: u32,
    pub est_occupancy: f32,
    pub score: f64,
}

pub struct CostModel;

impl CostModel {
    /// Analytically scores a candidate GEMM tile + `split_k` for `spec` and `(m, n, k)`.
    /// Higher score is better.
    pub fn score_gemm(
        spec: &GpuTargetSpec,
        config: &GemmConfig,
        m: usize,
        n: usize,
        k: usize,
        split_k: u32,
    ) -> Option<GemmSchedule> {
        let bm = config.block_m as u32;
        let bn = config.block_n as u32;
        let bk = config.block_k as u32;
        let threads = config.num_threads as u32;
        if bm == 0 || bn == 0 || bk == 0 || threads == 0 || split_k == 0 {
            return None;
        }
        if config.use_tensor_cores && spec.sm_arch < 75 {
            return None;
        }
        if config.use_tensor_cores && bk >= 32 && (spec.sm_arch < 80 || !k.is_multiple_of(32)) {
            return None;
        }

        let stages = if config.use_tensor_cores && bk >= 32 {
            if bm >= 128 && bn >= 128 {
                2
            } else {
                3
            }
        } else if config.use_tensor_cores && bm >= 64 && bn >= 64 {
            3
        } else {
            2
        };

        let elem_bytes = config.a_dtype.size_in_bytes().max(2) as u32;
        let smem_bytes = (bm * bk + bk * bn) * elem_bytes * stages;
        if smem_bytes > spec.max_smem_per_block {
            return None;
        }

        let max_by_threads = (spec.max_threads_per_sm / threads).max(1);
        let max_by_smem = spec
            .max_smem_per_sm
            .checked_div(smem_bytes)
            .unwrap_or(max_by_threads)
            .max(1);
        let est_regs_per_thread = if bm >= 128 && bn >= 128 { 160 } else { 96 };
        let max_by_regs = (spec.regs_per_sm / (threads * est_regs_per_thread)).max(1);
        let blocks_per_sm = max_by_threads.min(max_by_smem).min(max_by_regs).max(1);

        let grid_x = (n as u32).div_ceil(bn);
        let grid_y = (m as u32).div_ceil(bm);
        let total_ctas = grid_x.saturating_mul(grid_y).saturating_mul(split_k);
        let capacity = spec.sm_count * blocks_per_sm;
        let est_waves = total_ctas.div_ceil(capacity).max(1);

        // Wave utilization penalizes partially filled final waves (tail effect).
        let wave_eff = total_ctas as f64 / (est_waves * capacity) as f64;
        let sm_fill = (total_ctas as f64 / spec.sm_count as f64).min(1.0);
        let est_occupancy = (blocks_per_sm * threads) as f32 / spec.max_threads_per_sm as f32;

        // Data reuse: tile arithmetic intensity ~ (bm * bn) / (bm + bn)
        let reuse = (bm * bn) as f64 / (bm + bn) as f64;
        let bk_bonus = if bk >= 32 { 1.15 } else { 1.0 };
        // Split-K incurs atomic reduction overhead; only worthwhile when CTAs underfill SMs.
        let splitk_penalty = if split_k > 1 {
            let k_tiles = (k as u32).div_ceil(bk);
            if k_tiles < split_k * 8 || grid_x * grid_y > spec.sm_count * 4 {
                0.55
            } else {
                0.92
            }
        } else {
            1.0
        };

        let score = reuse
            * bk_bonus
            * wave_eff
            * sm_fill
            * splitk_penalty
            * (0.6 + 0.4 * est_occupancy as f64);

        Some(GemmSchedule {
            config: config.clone(),
            split_k,
            stages,
            total_ctas,
            blocks_per_sm,
            est_waves,
            est_occupancy,
            score,
        })
    }

    /// Picks the best schedule across standard square/rectangular/split-K candidates.
    pub fn select_best_gemm(
        spec: &GpuTargetSpec,
        m: usize,
        n: usize,
        k: usize,
        use_tensor_cores: bool,
    ) -> GemmSchedule {
        let candidates = if use_tensor_cores && spec.sm_arch >= 80 {
            vec![
                GemmConfig {
                    block_m: 64,
                    block_n: 64,
                    block_k: 32,
                    warp_m: 32,
                    warp_n: 32,
                    num_threads: 128,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F32,
                    acc_dtype: DType::F32,
                    use_swizzle: true,
                    use_tensor_cores: true,
                    activation: Activation::None,
                },
                GemmConfig {
                    block_m: 128,
                    block_n: 128,
                    block_k: 32,
                    warp_m: 32,
                    warp_n: 64,
                    num_threads: 256,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F32,
                    acc_dtype: DType::F32,
                    use_swizzle: true,
                    use_tensor_cores: true,
                    activation: Activation::None,
                },
                GemmConfig {
                    block_m: 128,
                    block_n: 64,
                    block_k: 16,
                    warp_m: 64,
                    warp_n: 32,
                    num_threads: 128,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F32,
                    acc_dtype: DType::F32,
                    use_swizzle: true,
                    use_tensor_cores: true,
                    activation: Activation::None,
                },
                GemmConfig {
                    block_m: 64,
                    block_n: 128,
                    block_k: 16,
                    warp_m: 32,
                    warp_n: 64,
                    num_threads: 128,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F32,
                    acc_dtype: DType::F32,
                    use_swizzle: true,
                    use_tensor_cores: true,
                    activation: Activation::None,
                },
            ]
        } else {
            vec![GemmConfig::default()]
        };

        let mut best: Option<GemmSchedule> = None;
        for cfg in &candidates {
            let splits: &[u32] = if cfg.use_tensor_cores && cfg.block_k >= 32 && cfg.block_m == 64 {
                &[1, 4]
            } else {
                &[1]
            };
            for &sk in splits {
                if let Some(sched) = Self::score_gemm(spec, cfg, m, n, k, sk) {
                    if best.as_ref().is_none_or(|b| sched.score > b.score) {
                        best = Some(sched);
                    }
                }
            }
        }
        best.unwrap_or_else(|| GemmSchedule {
            config: GemmConfig::default(),
            split_k: 1,
            stages: 2,
            total_ctas: 1,
            blocks_per_sm: 1,
            est_waves: 1,
            est_occupancy: 0.25,
            score: 0.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_model_prefers_splitk_on_skinny_ampere_shapes() {
        let spec = GpuTargetSpec::from_sm(86, Some(28));
        // 64x512x4096 has only 8 CTAs without split-K (underfills 28 SMs).
        let sched = CostModel::select_best_gemm(&spec, 64, 512, 4096, true);
        assert_eq!(sched.split_k, 4);
        assert!(sched.total_ctas >= 32);
    }

    #[test]
    fn cost_model_prefers_128x128_on_large_square_shapes() {
        let spec = GpuTargetSpec::from_sm(86, Some(28));
        let sched = CostModel::select_best_gemm(&spec, 2048, 2048, 2048, true);
        assert_eq!(sched.split_k, 1);
        assert_eq!(sched.config.block_m, 128);
        assert_eq!(sched.config.block_n, 128);
    }
}
