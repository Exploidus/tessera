use std::collections::HashSet;

use crate::fusion::{FusionEngine, FusionOptions};
use crate::{Activation, KernelModule, TileOp};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrError {
    EmptyModuleName,
    InvalidConfig(String),
    UndefinedTile(usize),
}

impl std::fmt::Display for IrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IrError::EmptyModuleName => write!(f, "KernelModule name cannot be empty"),
            IrError::InvalidConfig(msg) => write!(f, "Invalid IR config: {msg}"),
            IrError::UndefinedTile(id) => write!(f, "StoreGlobal references undefined tile {id}"),
        }
    }
}

impl std::error::Error for IrError {}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassStats {
    pub ops_before: usize,
    pub ops_after: usize,
    pub changed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassReport {
    pub pass_results: Vec<(&'static str, PassStats)>,
}

pub trait IrPass {
    fn name(&self) -> &'static str;
    fn run(&self, module: &mut KernelModule) -> Result<PassStats, IrError>;
}

/// Verifies structural and SSA-style tile invariants on a [`KernelModule`].
pub struct IrVerifyPass;

impl IrPass for IrVerifyPass {
    fn name(&self) -> &'static str {
        "ir-verify"
    }

    fn run(&self, module: &mut KernelModule) -> Result<PassStats, IrError> {
        if module.name.trim().is_empty() {
            return Err(IrError::EmptyModuleName);
        }
        let mut defined_tiles = HashSet::new();
        verify_ops(&module.ops, &mut defined_tiles)?;
        Ok(PassStats {
            ops_before: module.ops.len(),
            ops_after: module.ops.len(),
            changed: false,
        })
    }
}

fn verify_ops(ops: &[TileOp], defined_tiles: &mut HashSet<usize>) -> Result<(), IrError> {
    for op in ops {
        match op {
            TileOp::LoadGlobal {
                dst_tile_id,
                stride,
                ..
            } => {
                if *stride == 0 {
                    return Err(IrError::InvalidConfig(
                        "LoadGlobal stride must be > 0".into(),
                    ));
                }
                defined_tiles.insert(*dst_tile_id);
            }
            TileOp::StoreGlobal {
                src_tile_id,
                stride,
                ..
            } => {
                if *stride == 0 {
                    return Err(IrError::InvalidConfig(
                        "StoreGlobal stride must be > 0".into(),
                    ));
                }
                if !defined_tiles.contains(src_tile_id) {
                    return Err(IrError::UndefinedTile(*src_tile_id));
                }
            }
            TileOp::TileMatMul(cfg) => {
                if cfg.block_m == 0 || cfg.block_n == 0 || cfg.block_k == 0 || cfg.num_threads == 0
                {
                    return Err(IrError::InvalidConfig(
                        "TileMatMul block dimensions and num_threads must be > 0".into(),
                    ));
                }
            }
            TileOp::RMSNorm(cfg) => {
                if cfg.num_rows == 0 || cfg.hidden_dim == 0 {
                    return Err(IrError::InvalidConfig(
                        "RMSNorm num_rows and hidden_dim must be > 0".into(),
                    ));
                }
            }
            TileOp::SwiGLU(cfg) => {
                if cfg.num_elements == 0 {
                    return Err(IrError::InvalidConfig(
                        "SwiGLU num_elements must be > 0".into(),
                    ));
                }
            }
            TileOp::FlashAttention(cfg) => {
                if cfg.batch_size == 0
                    || cfg.num_heads == 0
                    || cfg.seq_len == 0
                    || cfg.head_dim == 0
                {
                    return Err(IrError::InvalidConfig(
                        "FlashAttention dimensions must be > 0".into(),
                    ));
                }
            }
            TileOp::FusedHorizontal(inner) => verify_ops(inner, defined_tiles)?,
            TileOp::Elementwise(_) => {}
        }
    }
    Ok(())
}

/// Removes no-op `Elementwise(Activation::None)` and dead `LoadGlobal` tiles
/// whose IDs are never consumed by any `StoreGlobal`.
pub struct DeadCodeEliminationPass;

impl IrPass for DeadCodeEliminationPass {
    fn name(&self) -> &'static str {
        "dce"
    }

    fn run(&self, module: &mut KernelModule) -> Result<PassStats, IrError> {
        let before = module.ops.len();
        let mut used_tiles = HashSet::new();
        collect_used_tiles(&module.ops, &mut used_tiles);

        let mut new_ops = Vec::with_capacity(before);
        for op in module.ops.drain(..) {
            match &op {
                TileOp::Elementwise(Activation::None) => continue,
                TileOp::LoadGlobal { dst_tile_id, .. } if !used_tiles.contains(dst_tile_id) => {
                    continue
                }
                _ => new_ops.push(op),
            }
        }
        module.ops = new_ops;
        let after = module.ops.len();
        Ok(PassStats {
            ops_before: before,
            ops_after: after,
            changed: after != before,
        })
    }
}

fn collect_used_tiles(ops: &[TileOp], used: &mut HashSet<usize>) {
    for op in ops {
        match op {
            TileOp::StoreGlobal { src_tile_id, .. } => {
                used.insert(*src_tile_id);
            }
            TileOp::FusedHorizontal(inner) => collect_used_tiles(inner, used),
            _ => {}
        }
    }
}

/// Simplifies trivial `FusedHorizontal` wrappers (0 or 1 elements) and
/// flattens nested `FusedHorizontal` groups.
pub struct AlgebraicSimplifyPass;

impl IrPass for AlgebraicSimplifyPass {
    fn name(&self) -> &'static str {
        "algebraic-simplify"
    }

    fn run(&self, module: &mut KernelModule) -> Result<PassStats, IrError> {
        let before = module.ops.len();
        let mut changed = false;
        let mut out = Vec::with_capacity(before);
        for op in module.ops.drain(..) {
            match op {
                TileOp::FusedHorizontal(mut inner) => {
                    if inner.is_empty() {
                        changed = true;
                    } else if inner.len() == 1 {
                        out.push(inner.remove(0));
                        changed = true;
                    } else {
                        let mut flat = Vec::with_capacity(inner.len());
                        for sub in inner {
                            match sub {
                                TileOp::FusedHorizontal(nested) => {
                                    flat.extend(nested);
                                    changed = true;
                                }
                                other => flat.push(other),
                            }
                        }
                        out.push(TileOp::FusedHorizontal(flat));
                    }
                }
                other => out.push(other),
            }
        }
        module.ops = out;
        let after = module.ops.len();
        Ok(PassStats {
            ops_before: before,
            ops_after: after,
            changed: changed || after != before,
        })
    }
}

/// Runs [`FusionEngine`] as an IR pass in the [`PassManager`] pipeline.
#[derive(Default)]
pub struct FusionPass {
    pub options: FusionOptions,
}

impl IrPass for FusionPass {
    fn name(&self) -> &'static str {
        "fusion"
    }

    fn run(&self, module: &mut KernelModule) -> Result<PassStats, IrError> {
        let before = module.ops.len();
        let (optimized, stats) = FusionEngine::optimize_with(module, self.options);
        *module = optimized;
        Ok(PassStats {
            ops_before: before,
            ops_after: module.ops.len(),
            changed: stats.vertical_fusions > 0 || stats.horizontal_fusions > 0,
        })
    }
}

/// Ordered compiler pass pipeline with optional post-pass verification.
pub struct PassManager {
    passes: Vec<Box<dyn IrPass>>,
    verify_each: bool,
}

impl PassManager {
    pub fn new(verify_each: bool) -> Self {
        Self {
            passes: Vec::new(),
            verify_each,
        }
    }

    /// Standard optimization pipeline: `verify -> simplify -> dce -> fusion -> simplify -> verify`.
    pub fn default_o2() -> Self {
        let mut pm = Self::new(true);
        pm.add_pass(Box::new(IrVerifyPass));
        pm.add_pass(Box::new(AlgebraicSimplifyPass));
        pm.add_pass(Box::new(DeadCodeEliminationPass));
        pm.add_pass(Box::new(FusionPass::default()));
        pm.add_pass(Box::new(AlgebraicSimplifyPass));
        pm
    }

    pub fn add_pass(&mut self, pass: Box<dyn IrPass>) {
        self.passes.push(pass);
    }

    pub fn run(&self, module: &mut KernelModule) -> Result<PassReport, IrError> {
        let mut pass_results = Vec::with_capacity(self.passes.len());
        let verifier = IrVerifyPass;
        for pass in &self.passes {
            let stats = pass.run(module)?;
            if self.verify_each && pass.name() != verifier.name() {
                verifier.run(module)?;
            }
            pass_results.push((pass.name(), stats));
        }
        Ok(PassReport { pass_results })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GemmConfig;

    #[test]
    fn pass_manager_runs_dce_simplify_and_fusion() {
        let mut module = KernelModule::new("o2_test");
        module.ops.push(TileOp::LoadGlobal {
            dst_tile_id: 99,
            src_ptr: "dead".into(),
            stride: 64,
        });
        module.ops.push(TileOp::Elementwise(Activation::None));
        module.ops.push(TileOp::TileMatMul(GemmConfig::default()));
        module.ops.push(TileOp::Elementwise(Activation::Swish));
        module.ops.push(TileOp::FusedHorizontal(vec![]));

        let report = PassManager::default_o2().run(&mut module).unwrap();
        assert!(!report.pass_results.is_empty());
        assert_eq!(module.ops.len(), 1);
        match &module.ops[0] {
            TileOp::TileMatMul(cfg) => assert_eq!(cfg.activation, Activation::Swish),
            other => panic!("expected fused TileMatMul, got {:?}", other),
        }
    }

    #[test]
    fn verifier_rejects_undefined_store_tile() {
        let mut module = KernelModule::new("bad_store");
        module.ops.push(TileOp::StoreGlobal {
            dst_ptr: "out".into(),
            src_tile_id: 42,
            stride: 64,
        });
        assert!(matches!(
            PassManager::default_o2().run(&mut module),
            Err(IrError::UndefinedTile(42))
        ));
    }
}
