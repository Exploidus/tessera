#![cfg(target_os = "macos")]

use metal::{CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize};
use tessera::backend_metal::MetalGenerator;
use tessera::ir::{Activation, GemmConfig};

#[test]
fn test_metal_gemm_on_macos_gpu() {
    let Some(device) = Device::system_default() else {
        eprintln!("skipping Metal GPU test: no Metal device available on runner");
        return;
    };

    let cfg = GemmConfig {
        activation: Activation::ReLU,
        ..GemmConfig::default()
    };
    let msl_src = MetalGenerator::new().emit_metal_gemm("tessera_metal_gemm", &cfg);
    let opts = CompileOptions::new();
    let library = device
        .new_library_with_source(&msl_src, &opts)
        .expect("Metal MSL compile failed");
    let func = library
        .get_function("tessera_metal_gemm", None)
        .expect("Metal kernel function lookup failed");
    let pipeline: ComputePipelineState = device
        .new_compute_pipeline_state_with_function(&func)
        .expect("Metal compute pipeline failed");

    let m: u32 = 16;
    let n: u32 = 16;
    let k: u32 = 16;
    let total = (m * n) as usize;
    let h_a: Vec<f32> = (0..total).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let h_b: Vec<f32> = (0..total).map(|i| ((i % 5) as f32 - 2.0) * 0.1).collect();

    let buf_a = device.new_buffer_with_data(
        h_a.as_ptr() as *const _,
        (total * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let buf_b = device.new_buffer_with_data(
        h_b.as_ptr() as *const _,
        (total * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let buf_c = device.new_buffer((total * 4) as u64, MTLResourceOptions::StorageModeShared);
    let dims = [m, n, k];
    let buf_dims = device.new_buffer_with_data(
        dims.as_ptr() as *const _,
        12,
        MTLResourceOptions::StorageModeShared,
    );

    let queue = device.new_command_queue();
    let cmd_buf = queue.new_command_buffer();
    let enc = cmd_buf.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(0, Some(&buf_a), 0);
    enc.set_buffer(1, Some(&buf_b), 0);
    enc.set_buffer(2, Some(&buf_c), 0);
    enc.set_buffer(3, Some(&buf_dims), 0);
    enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(16, 16, 1));
    enc.end_encoding();
    cmd_buf.commit();
    cmd_buf.wait_until_completed();

    let out_ptr = buf_c.contents() as *const f32;
    let out = unsafe { std::slice::from_raw_parts(out_ptr, total) };
    for r in 0..m as usize {
        for c in 0..n as usize {
            let mut acc = 0.0f32;
            for p in 0..k as usize {
                acc += h_a[r * k as usize + p] * h_b[p * n as usize + c];
            }
            let expected = acc.max(0.0);
            assert!((out[r * n as usize + c] - expected).abs() < 1e-4);
        }
    }
}
