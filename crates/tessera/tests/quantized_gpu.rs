mod common;

use std::ffi::c_void;
use tessera::backend_ptx::PtxGenerator;
use tessera::ir::{DType, GemmConfig};

fn nibble(v: i32) -> u8 {
    (v & 0xF) as u8
}

/// Packs signed 4-bit values, element 2i in the low nibble and 2i+1 in the high nibble.
fn pack_s4(vals: &[i32]) -> Vec<u8> {
    vals.chunks(2)
        .map(|p| nibble(p[0]) | (nibble(p[1]) << 4))
        .collect()
}

#[test]
fn test_int4_tensor_core_jit_and_launch_gpu() {
    let Some(gpu) = common::gpu_or_skip() else {
        return;
    };
    if gpu.sm_arch < 80 {
        eprintln!(
            "SKIPPED: INT4 mma.m16n8k32 needs sm_80+, device is sm_{}",
            gpu.sm_arch
        );
        return;
    }

    let cfg = GemmConfig {
        use_tensor_cores: true,
        a_dtype: DType::I4,
        b_dtype: DType::I4,
        c_dtype: DType::I32,
        acc_dtype: DType::I32,
        ..GemmConfig::default()
    };
    let ptx =
        PtxGenerator::new(gpu.ptx_target_sm()).emit_tensor_core_gemm("gemm_int4_16x8x32", &cfg);
    let cu_mod = gpu.load_ptx(&ptx).expect("INT4 PTX JIT load failed");
    let kernel = cu_mod
        .get_kernel("gemm_int4_16x8x32")
        .expect("INT4 kernel lookup failed");

    let (m, n, k) = (16usize, 8usize, 32usize);

    // Non-uniform data in [-7, 7]: all-equal inputs cannot reveal a wrong fragment
    // layout, varied inputs can. A is m x k row-major, B is stored n x k (col-major B).
    let a_vals: Vec<i32> = (0..m * k).map(|i| ((i * 7 + 3) % 15) as i32 - 7).collect();
    let b_vals: Vec<i32> = (0..n * k).map(|i| ((i * 5 + 1) % 15) as i32 - 7).collect();
    let a_packed = pack_s4(&a_vals);
    let b_packed = pack_s4(&b_vals);

    let d_a = gpu.alloc(a_packed.len()).unwrap();
    let d_b = gpu.alloc(b_packed.len()).unwrap();
    let d_c = gpu.alloc(m * n * 4).unwrap();
    d_a.upload(&a_packed).unwrap();
    d_b.upload(&b_packed).unwrap();

    let mut pa = d_a.dptr;
    let mut pb = d_b.dptr;
    let mut pc = d_c.dptr;
    let mut m_u32 = m as u32;
    let mut n_u32 = n as u32;
    let mut k_u32 = k as u32;

    let mut args: [*mut c_void; 6] = [
        &mut pa as *mut _ as *mut c_void,
        &mut pb as *mut _ as *mut c_void,
        &mut pc as *mut _ as *mut c_void,
        &mut m_u32 as *mut _ as *mut c_void,
        &mut n_u32 as *mut _ as *mut c_void,
        &mut k_u32 as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel.launch((1, 1, 1), (32, 1, 1), 0, &mut args).unwrap();
    }
    gpu.sync().unwrap();

    let mut out = vec![0i32; m * n];
    d_c.download(&mut out).unwrap();

    for i in 0..m {
        for j in 0..n {
            let expected: i32 = (0..k).map(|p| a_vals[i * k + p] * b_vals[j * k + p]).sum();
            assert_eq!(out[i * n + j], expected, "mismatch at C[{i}][{j}]");
        }
    }
}
