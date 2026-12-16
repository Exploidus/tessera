use tessera_ir::cost_model::GpuTargetSpec;

#[derive(Debug, Clone, PartialEq)]
pub struct PtxAnalysis {
    pub reg_32bit_per_thread: u32,
    pub pred_regs: u32,
    pub shared_bytes: u32,
    pub max_threads_per_cta: u32,
    pub est_blocks_per_sm: u32,
    pub est_occupancy_pct: f32,
    pub has_swizzle: bool,
    pub bank_conflict_risk: bool,
    pub spill_risk: bool,
    pub warnings: Vec<String>,
}

/// Static register-pressure, SM occupancy, and shared-memory bank-conflict analyzer
/// for emitted PTX kernels.
pub fn analyze_ptx(ptx: &str, target_sm: u32) -> PtxAnalysis {
    let mut reg_32bit: u32 = 0;
    let mut pred_regs: u32 = 0;
    let mut shared_bytes: u32 = 0;
    let mut max_threads_per_cta: u32 = 128;

    for raw in ptx.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix(".maxntid ") {
            let nums: Vec<u32> = rest
                .trim_end_matches(';')
                .split(',')
                .filter_map(|p| p.trim().parse::<u32>().ok())
                .collect();
            if !nums.is_empty() {
                max_threads_per_cta = nums.iter().copied().product::<u32>().max(1);
            }
        } else if line.starts_with(".shared ") {
            if let (Some(lb), Some(rb)) = (line.find('['), line.find(']')) {
                if let Ok(n) = line[lb + 1..rb].trim().parse::<u32>() {
                    let elem = if line.contains(".f32") || line.contains(".u32") {
                        4
                    } else if line.contains(".f16") || line.contains(".u16") {
                        2
                    } else {
                        1
                    };
                    shared_bytes = shared_bytes.saturating_add(n * elem);
                }
            }
        } else if let Some(rest) = line.strip_prefix(".reg ") {
            let count = if let (Some(la), Some(ra)) = (rest.find('<'), rest.find('>')) {
                rest[la + 1..ra].trim().parse::<u32>().unwrap_or(1)
            } else {
                1
            };
            if rest.starts_with(".pred") {
                pred_regs = pred_regs.saturating_add(count);
            } else if rest.starts_with(".b64")
                || rest.starts_with(".f64")
                || rest.starts_with(".u64")
                || rest.starts_with(".s64")
            {
                reg_32bit = reg_32bit.saturating_add(count * 2);
            } else {
                reg_32bit = reg_32bit.saturating_add(count);
            }
        }
    }

    let spec = GpuTargetSpec::from_sm(target_sm, None);
    let regs_per_cta = reg_32bit.max(1).saturating_mul(max_threads_per_cta);
    let blocks_by_regs = (spec.regs_per_sm / regs_per_cta.max(1)).max(1);
    let blocks_by_threads = (spec.max_threads_per_sm / max_threads_per_cta.max(1)).max(1);
    let blocks_by_smem = spec
        .max_smem_per_sm
        .checked_div(shared_bytes)
        .unwrap_or(blocks_by_threads)
        .max(1);
    let est_blocks_per_sm = blocks_by_regs
        .min(blocks_by_threads)
        .min(blocks_by_smem)
        .max(1);
    let est_occupancy_pct =
        ((est_blocks_per_sm * max_threads_per_cta) as f32 / spec.max_threads_per_sm as f32 * 100.0)
            .min(100.0);

    let uses_smem_matrix = ptx.contains("ldmatrix.") || ptx.contains("st.shared.");
    let has_swizzle = ptx.contains("xor.b32");
    let bank_conflict_risk = uses_smem_matrix && shared_bytes >= 4096 && !has_swizzle;
    let spill_risk = reg_32bit > 255;

    let mut warnings = Vec::new();
    if spill_risk {
        warnings.push(format!(
            "Estimated {reg_32bit} 32-bit registers/thread exceeds 255 hardware limit; local-memory spill likely"
        ));
    }
    if bank_conflict_risk {
        warnings.push(
            "Shared memory >= 4 KiB used without XOR swizzle; 32-bank conflicts likely".into(),
        );
    }
    if est_occupancy_pct < 25.0 {
        warnings.push(format!(
            "Low estimated SM occupancy ({est_occupancy_pct:.1}%): {} blocks/SM",
            est_blocks_per_sm
        ));
    }

    PtxAnalysis {
        reg_32bit_per_thread: reg_32bit,
        pred_regs,
        shared_bytes,
        max_threads_per_cta,
        est_blocks_per_sm,
        est_occupancy_pct,
        has_swizzle,
        bank_conflict_risk,
        spill_risk,
        warnings,
    }
}
