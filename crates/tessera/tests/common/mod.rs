//! Shared helpers for the GPU integration tests.

use tessera::runtime::GpuContext;

/// Returns a usable GPU context, or `None` (test is skipped) when there is no CUDA
/// device. Set `TESSERA_REQUIRE_GPU=1` (e.g. on GPU CI runners) to turn a missing
/// device into a hard failure instead of a silent pass.
#[allow(dead_code)]
pub fn gpu_or_skip() -> Option<GpuContext> {
    match GpuContext::init() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            if std::env::var_os("TESSERA_REQUIRE_GPU").is_some() {
                panic!("TESSERA_REQUIRE_GPU is set but no usable CUDA device was found: {e}");
            }
            eprintln!("SKIPPED: no usable CUDA device ({e})");
            None
        }
    }
}
