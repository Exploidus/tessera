#![allow(clippy::all)]

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use tessera_backend_metal::MetalGenerator;
use tessera_backend_ptx::PtxGenerator;
use tessera_backend_spirv::SpirvGenerator;
use tessera_ir::{
    Activation, DType, FlashAttentionConfig, GemmConfig, RMSNormConfig, SwiGLUConfig,
};
use tessera_runtime::autotune::Autotuner;
use tessera_runtime::cuda_driver::CUstream;
use tessera_runtime::{GpuContext, GpuKernel, KernelCache, KernelCacheKey};

struct PyRuntimeState {
    gpu: GpuContext,
    cache: KernelCache,
    autotuner: Autotuner,
}

static RUNTIME_STATE: OnceLock<PyRuntimeState> = OnceLock::new();

fn get_runtime() -> PyResult<&'static PyRuntimeState> {
    if let Some(state) = RUNTIME_STATE.get() {
        state
            .gpu
            .ensure_current()
            .map_err(|e| PyRuntimeError::new_err(e))?;
        return Ok(state);
    }
    let gpu = GpuContext::init_current().map_err(|e| PyRuntimeError::new_err(e))?;
    let state = PyRuntimeState {
        gpu,
        cache: KernelCache::new(),
        autotuner: Autotuner::new(),
    };
    let _ = RUNTIME_STATE.set(state);
    let state = RUNTIME_STATE
        .get()
        .ok_or_else(|| PyRuntimeError::new_err("Failed to initialize Tessera runtime state"))?;
    state
        .gpu
        .ensure_current()
        .map_err(|e| PyRuntimeError::new_err(e))?;
    Ok(state)
}

fn launch_ptr_kernel(
    gpu: &GpuContext,
    kernel: &Arc<GpuKernel>,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    args: &mut [*mut c_void],
    stream_ptr: Option<u64>,
) -> PyResult<()> {
    match stream_ptr {
        Some(ptr) => unsafe {
            kernel
                .launch_on_stream(grid, block, 0, ptr as CUstream, args)
                .map_err(|e| PyRuntimeError::new_err(e))?;
        },
        None => {
            unsafe {
                kernel
                    .launch(grid, block, 0, args)
                    .map_err(|e| PyRuntimeError::new_err(e))?;
            }
            gpu.sync().map_err(|e| PyRuntimeError::new_err(e))?;
        }
    }
    Ok(())
}

#[pyfunction]
fn cache_len() -> usize {
    RUNTIME_STATE.get().map(|s| s.cache.len()).unwrap_or(0)
}

#[pyfunction]
fn version() -> &'static str {
    "0.3.0"
}

#[pyfunction]
fn device_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let gpu = GpuContext::init().map_err(|e| PyRuntimeError::new_err(e))?;
    let dict = PyDict::new(py);
    dict.set_item("device_name", gpu.device_name.clone())?;
    dict.set_item("driver_version", gpu.driver_version)?;
    dict.set_item("backend", "cuda_driver")?;
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (name, block_m, block_n, block_k, target_sm=86))]
fn compile_ptx(
    name: &str,
    block_m: usize,
    block_n: usize,
    block_k: usize,
    target_sm: u32,
) -> PyResult<String> {
    let config = GemmConfig {
        block_m,
        block_n,
        block_k,
        warp_m: 32,
        warp_n: 32,
        num_threads: 128,
        a_dtype: DType::F32,
        b_dtype: DType::F32,
        c_dtype: DType::F32,
        acc_dtype: DType::F32,
        use_swizzle: true,
        use_tensor_cores: false,
        activation: Activation::None,
    };
    let gen = PtxGenerator::new(target_sm);
    Ok(gen.emit_tiled_gemm(name, &config))
}

#[pyfunction]
fn compile_vulkan(name: &str) -> PyResult<String> {
    let gen = SpirvGenerator::new();
    let config = GemmConfig::default();
    Ok(gen.emit_vulkan_compute_shader(name, &config))
}

#[pyfunction]
fn compile_metal(name: &str) -> PyResult<String> {
    let gen = MetalGenerator::new();
    let config = GemmConfig::default();
    Ok(gen.emit_metal_gemm(name, &config))
}

fn parse_activation(name: Option<&str>) -> PyResult<Activation> {
    match name.unwrap_or("none").to_lowercase().as_str() {
        "none" | "" => Ok(Activation::None),
        "relu" => Ok(Activation::ReLU),
        "gelu" => Ok(Activation::GELU),
        "sigmoid" => Ok(Activation::Sigmoid),
        "swish" | "silu" => Ok(Activation::Swish),
        other => Err(PyRuntimeError::new_err(format!(
            "unknown activation '{other}' (expected none, relu, gelu, sigmoid or swish)"
        ))),
    }
}

#[pyfunction]
#[pyo3(signature = (a, b, m, n, k, activation=None))]
fn matmul(
    _py: Python<'_>,
    a: Vec<f32>,
    b: Vec<f32>,
    m: u32,
    n: u32,
    k: u32,
    activation: Option<&str>,
) -> PyResult<Vec<f32>> {
    if a.len() != (m as usize) * (k as usize) {
        return Err(PyRuntimeError::new_err("Matrix A size mismatch"));
    }
    if b.len() != (k as usize) * (n as usize) {
        return Err(PyRuntimeError::new_err("Matrix B size mismatch"));
    }

    let act = parse_activation(activation)?;

    let gpu = GpuContext::init().map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel_name = "tessera_py_gemm";
    let config = GemmConfig {
        block_m: 64,
        block_n: 64,
        block_k: 16,
        warp_m: 32,
        warp_n: 32,
        num_threads: 128,
        a_dtype: DType::F32,
        b_dtype: DType::F32,
        c_dtype: DType::F32,
        acc_dtype: DType::F32,
        use_swizzle: true,
        use_tensor_cores: false,
        activation: act,
    };

    let ptx_gen = PtxGenerator::new(gpu.ptx_target_sm());
    let ptx_code = ptx_gen.emit_tiled_gemm(kernel_name, &config);
    let module = gpu
        .load_ptx(&ptx_code)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel = module
        .get_kernel(kernel_name)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let a_bytes = a.len() * 4;
    let b_bytes = b.len() * 4;
    let c_elements = (m as usize) * (n as usize);
    let c_bytes = c_elements * 4;

    let d_a = gpu.alloc(a_bytes).map_err(|e| PyRuntimeError::new_err(e))?;
    let d_b = gpu.alloc(b_bytes).map_err(|e| PyRuntimeError::new_err(e))?;
    let d_c = gpu.alloc(c_bytes).map_err(|e| PyRuntimeError::new_err(e))?;

    d_a.upload(&a).map_err(|e| PyRuntimeError::new_err(e))?;
    d_b.upload(&b).map_err(|e| PyRuntimeError::new_err(e))?;

    let tile_dim = 16u32;
    let grid_dim = (
        (n + tile_dim - 1) / tile_dim,
        (m + tile_dim - 1) / tile_dim,
        1u32,
    );
    let block_dim = (tile_dim, tile_dim, 1u32);

    let mut param_a = d_a.dptr;
    let mut param_b = d_b.dptr;
    let mut param_c = d_c.dptr;
    let mut param_m = m;
    let mut param_n = n;
    let mut param_k = k;

    let mut args: [*mut c_void; 6] = [
        &mut param_a as *mut _ as *mut c_void,
        &mut param_b as *mut _ as *mut c_void,
        &mut param_c as *mut _ as *mut c_void,
        &mut param_m as *mut _ as *mut c_void,
        &mut param_n as *mut _ as *mut c_void,
        &mut param_k as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch(grid_dim, block_dim, 0, &mut args)
            .map_err(|e| PyRuntimeError::new_err(e))?;
    }
    gpu.sync().map_err(|e| PyRuntimeError::new_err(e))?;

    let mut c_host = vec![0.0f32; c_elements];
    d_c.download(&mut c_host)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    Ok(c_host)
}

#[pyfunction]
fn matmul_tensor_core(
    _py: Python<'_>,
    a_u16: Vec<u16>,
    b_u16: Vec<u16>,
    m: u32,
    n: u32,
    k: u32,
) -> PyResult<Vec<f32>> {
    if m % 16 != 0 || n % 16 != 0 || k % 16 != 0 {
        return Err(PyRuntimeError::new_err(
            "matmul_tensor_core requires m, n and k to be multiples of 16",
        ));
    }
    if a_u16.len() != (m as usize) * (k as usize) || b_u16.len() != (k as usize) * (n as usize) {
        return Err(PyRuntimeError::new_err(
            "Matrix shape mismatch for tensor-core GEMM",
        ));
    }
    let gpu = GpuContext::init().map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel_name = "tessera_wmma_gemm";
    let config = GemmConfig {
        block_m: 16,
        block_n: 16,
        block_k: 16,
        warp_m: 16,
        warp_n: 16,
        num_threads: 32,
        a_dtype: DType::F16,
        b_dtype: DType::F16,
        c_dtype: DType::F32,
        acc_dtype: DType::F32,
        use_swizzle: false,
        use_tensor_cores: true,
        activation: Activation::None,
    };

    let ptx_gen = PtxGenerator::new(gpu.ptx_target_sm());
    let ptx_code = ptx_gen.emit_tensor_core_gemm(kernel_name, &config);
    let module = gpu
        .load_ptx(&ptx_code)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel = module
        .get_kernel(kernel_name)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let c_elements = (m as usize) * (n as usize);
    let d_a = gpu
        .alloc(a_u16.len() * 2)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let d_b = gpu
        .alloc(b_u16.len() * 2)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let d_c = gpu
        .alloc(c_elements * 4)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    d_a.upload(&a_u16).map_err(|e| PyRuntimeError::new_err(e))?;
    d_b.upload(&b_u16).map_err(|e| PyRuntimeError::new_err(e))?;

    let grid_dim = (n / 16, m / 16, 1u32);
    let block_dim = (32u32, 1u32, 1u32);

    let mut p_a = d_a.dptr;
    let mut p_b = d_b.dptr;
    let mut p_c = d_c.dptr;
    let mut p_m = m;
    let mut p_n = n;
    let mut p_k = k;

    let mut args: [*mut c_void; 6] = [
        &mut p_a as *mut _ as *mut c_void,
        &mut p_b as *mut _ as *mut c_void,
        &mut p_c as *mut _ as *mut c_void,
        &mut p_m as *mut _ as *mut c_void,
        &mut p_n as *mut _ as *mut c_void,
        &mut p_k as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch(grid_dim, block_dim, 0, &mut args)
            .map_err(|e| PyRuntimeError::new_err(e))?;
    }
    gpu.sync().map_err(|e| PyRuntimeError::new_err(e))?;

    let mut c_host = vec![0.0f32; c_elements];
    d_c.download(&mut c_host)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    Ok(c_host)
}

#[pyfunction]
fn rmsnorm(
    _py: Python<'_>,
    input: Vec<f32>,
    weight: Vec<f32>,
    num_rows: u32,
    hidden_dim: u32,
    eps: f32,
) -> PyResult<Vec<f32>> {
    let gpu = GpuContext::init().map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel_name = "tessera_rmsnorm";
    let config = RMSNormConfig {
        num_rows: num_rows as usize,
        hidden_dim: hidden_dim as usize,
        eps,
    };

    let ptx_gen = PtxGenerator::new(gpu.ptx_target_sm());
    let ptx = ptx_gen.emit_rmsnorm(kernel_name, &config);
    let module = gpu.load_ptx(&ptx).map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel = module
        .get_kernel(kernel_name)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let total = (num_rows * hidden_dim) as usize;
    let d_in = gpu
        .alloc(total * 4)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let d_w = gpu
        .alloc((hidden_dim as usize) * 4)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let d_out = gpu
        .alloc(total * 4)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    d_in.upload(&input)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    d_w.upload(&weight)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let grid = (num_rows, 1u32, 1u32);
    let block = (256u32, 1u32, 1u32);

    let mut p_in = d_in.dptr;
    let mut p_w = d_w.dptr;
    let mut p_out = d_out.dptr;
    let mut p_dim = hidden_dim;

    let mut args: [*mut c_void; 4] = [
        &mut p_in as *mut _ as *mut c_void,
        &mut p_w as *mut _ as *mut c_void,
        &mut p_out as *mut _ as *mut c_void,
        &mut p_dim as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch(grid, block, 0, &mut args)
            .map_err(|e| PyRuntimeError::new_err(e))?;
    }
    gpu.sync().map_err(|e| PyRuntimeError::new_err(e))?;

    let mut out_host = vec![0.0f32; total];
    d_out
        .download(&mut out_host)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    Ok(out_host)
}

#[pyfunction]
fn swiglu(_py: Python<'_>, x: Vec<f32>, gate: Vec<f32>) -> PyResult<Vec<f32>> {
    if x.len() != gate.len() {
        return Err(PyRuntimeError::new_err("Size mismatch between x and gate"));
    }
    let n = x.len() as u32;
    let gpu = GpuContext::init().map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel_name = "tessera_swiglu";
    let config = SwiGLUConfig {
        num_elements: n as usize,
    };

    let ptx_gen = PtxGenerator::new(gpu.ptx_target_sm());
    let ptx = ptx_gen.emit_swiglu(kernel_name, &config);
    let module = gpu.load_ptx(&ptx).map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel = module
        .get_kernel(kernel_name)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let d_x = gpu
        .alloc(x.len() * 4)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let d_g = gpu
        .alloc(gate.len() * 4)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let d_out = gpu
        .alloc(x.len() * 4)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    d_x.upload(&x).map_err(|e| PyRuntimeError::new_err(e))?;
    d_g.upload(&gate).map_err(|e| PyRuntimeError::new_err(e))?;

    let grid = ((n + 255) / 256, 1u32, 1u32);
    let block = (256u32, 1u32, 1u32);

    let mut p_x = d_x.dptr;
    let mut p_g = d_g.dptr;
    let mut p_out = d_out.dptr;
    let mut p_n = n;

    let mut args: [*mut c_void; 4] = [
        &mut p_x as *mut _ as *mut c_void,
        &mut p_g as *mut _ as *mut c_void,
        &mut p_out as *mut _ as *mut c_void,
        &mut p_n as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch(grid, block, 0, &mut args)
            .map_err(|e| PyRuntimeError::new_err(e))?;
    }
    gpu.sync().map_err(|e| PyRuntimeError::new_err(e))?;

    let mut out_host = vec![0.0f32; x.len()];
    d_out
        .download(&mut out_host)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    Ok(out_host)
}

#[pyfunction]
fn autotune_gemm(py: Python<'_>, m: usize, n: usize, k: usize) -> PyResult<Bound<'_, PyDict>> {
    let gpu = GpuContext::init().map_err(|e| PyRuntimeError::new_err(e))?;
    let tuner = Autotuner::new();
    let profile = tuner
        .find_optimal(&gpu, m, n, k)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let dict = PyDict::new(py);
    dict.set_item("use_tensor_cores", profile.config.use_tensor_cores)?;
    dict.set_item("block_m", profile.config.block_m)?;
    dict.set_item("block_n", profile.config.block_n)?;
    dict.set_item("latency_us", profile.latency_us)?;
    dict.set_item("tflops", profile.tflops)?;
    Ok(dict)
}

#[pyfunction]
fn bench_gemm(
    py: Python<'_>,
    m: u32,
    n: u32,
    k: u32,
    iterations: u32,
) -> PyResult<Bound<'_, PyDict>> {
    let gpu = GpuContext::init().map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel_name = "tessera_bench_gemm";
    let config = GemmConfig::default();
    let ptx_gen = PtxGenerator::new(gpu.ptx_target_sm());
    let ptx_code = ptx_gen.emit_tiled_gemm(kernel_name, &config);
    let module = gpu
        .load_ptx(&ptx_code)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel = module
        .get_kernel(kernel_name)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let a_bytes = (m * k) as usize * 4;
    let b_bytes = (k * n) as usize * 4;
    let c_bytes = (m * n) as usize * 4;

    let d_a = gpu.alloc(a_bytes).map_err(|e| PyRuntimeError::new_err(e))?;
    let d_b = gpu.alloc(b_bytes).map_err(|e| PyRuntimeError::new_err(e))?;
    let d_c = gpu.alloc(c_bytes).map_err(|e| PyRuntimeError::new_err(e))?;

    let tile_dim = 16u32;
    let grid_dim = (
        (n + tile_dim - 1) / tile_dim,
        (m + tile_dim - 1) / tile_dim,
        1u32,
    );
    let block_dim = (tile_dim, tile_dim, 1u32);

    let mut param_a = d_a.dptr;
    let mut param_b = d_b.dptr;
    let mut param_c = d_c.dptr;
    let mut param_m = m;
    let mut param_n = n;
    let mut param_k = k;

    let mut args: [*mut c_void; 6] = [
        &mut param_a as *mut _ as *mut c_void,
        &mut param_b as *mut _ as *mut c_void,
        &mut param_c as *mut _ as *mut c_void,
        &mut param_m as *mut _ as *mut c_void,
        &mut param_n as *mut _ as *mut c_void,
        &mut param_k as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch(grid_dim, block_dim, 0, &mut args)
            .map_err(|e| PyRuntimeError::new_err(e))?;
    }
    gpu.sync().map_err(|e| PyRuntimeError::new_err(e))?;

    let start = Instant::now();
    for _ in 0..iterations {
        unsafe {
            kernel
                .launch(grid_dim, block_dim, 0, &mut args)
                .map_err(|e| PyRuntimeError::new_err(e))?;
        }
    }
    gpu.sync().map_err(|e| PyRuntimeError::new_err(e))?;
    let avg_duration = start.elapsed() / iterations;

    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let gflops = (flops / avg_duration.as_secs_f64()) / 1e9;

    let dict = PyDict::new(py);
    dict.set_item("device", gpu.device_name.clone())?;
    dict.set_item("latency_us", avg_duration.as_micros())?;
    dict.set_item("gflops", gflops)?;
    dict.set_item("m", m)?;
    dict.set_item("n", n)?;
    dict.set_item("k", k)?;
    Ok(dict)
}

#[pyfunction]
fn bench_tensor_core(
    py: Python<'_>,
    m: u32,
    n: u32,
    k: u32,
    iterations: u32,
) -> PyResult<Bound<'_, PyDict>> {
    let gpu = GpuContext::init().map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel_name = "tessera_bench_wmma";
    let config = GemmConfig {
        block_m: 16,
        block_n: 16,
        block_k: 16,
        warp_m: 16,
        warp_n: 16,
        num_threads: 32,
        a_dtype: DType::F16,
        b_dtype: DType::F16,
        c_dtype: DType::F32,
        acc_dtype: DType::F32,
        use_swizzle: false,
        use_tensor_cores: true,
        activation: Activation::None,
    };
    let ptx_gen = PtxGenerator::new(gpu.ptx_target_sm());
    let ptx_code = ptx_gen.emit_tensor_core_gemm(kernel_name, &config);
    let module = gpu
        .load_ptx(&ptx_code)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel = module
        .get_kernel(kernel_name)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let a_bytes = (m * k) as usize * 2;
    let b_bytes = (k * n) as usize * 2;
    let c_bytes = (m * n) as usize * 4;

    let d_a = gpu.alloc(a_bytes).map_err(|e| PyRuntimeError::new_err(e))?;
    let d_b = gpu.alloc(b_bytes).map_err(|e| PyRuntimeError::new_err(e))?;
    let d_c = gpu.alloc(c_bytes).map_err(|e| PyRuntimeError::new_err(e))?;

    let grid_dim = (n / 16, m / 16, 1u32);
    let block_dim = (32u32, 1u32, 1u32);

    let mut param_a = d_a.dptr;
    let mut param_b = d_b.dptr;
    let mut param_c = d_c.dptr;
    let mut param_m = m;
    let mut param_n = n;
    let mut param_k = k;

    let mut args: [*mut c_void; 6] = [
        &mut param_a as *mut _ as *mut c_void,
        &mut param_b as *mut _ as *mut c_void,
        &mut param_c as *mut _ as *mut c_void,
        &mut param_m as *mut _ as *mut c_void,
        &mut param_n as *mut _ as *mut c_void,
        &mut param_k as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch(grid_dim, block_dim, 0, &mut args)
            .map_err(|e| PyRuntimeError::new_err(e))?;
    }
    gpu.sync().map_err(|e| PyRuntimeError::new_err(e))?;

    let start = Instant::now();
    for _ in 0..iterations {
        unsafe {
            kernel
                .launch(grid_dim, block_dim, 0, &mut args)
                .map_err(|e| PyRuntimeError::new_err(e))?;
        }
    }
    gpu.sync().map_err(|e| PyRuntimeError::new_err(e))?;
    let avg_duration = start.elapsed() / iterations;

    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let tflops = (flops / avg_duration.as_secs_f64()) / 1e12;

    let dict = PyDict::new(py);
    dict.set_item("device", gpu.device_name.clone())?;
    dict.set_item("latency_us", avg_duration.as_micros())?;
    dict.set_item("tflops", tflops)?;
    dict.set_item("m", m)?;
    dict.set_item("n", n)?;
    dict.set_item("k", k)?;
    Ok(dict)
}

#[pyfunction]
fn matmul_arbitrary(
    _py: Python<'_>,
    a: Vec<f32>,
    b: Vec<f32>,
    m: usize,
    n: usize,
    k: usize,
) -> PyResult<Vec<f32>> {
    if a.len() != m * k || b.len() != k * n {
        return Err(PyRuntimeError::new_err(
            "Matrix shape mismatch for arbitrary GEMM",
        ));
    }

    let (padded_a, pad_m, pad_k) = tessera_runtime::pad_matrix_2d(&a, m, k, 16);
    let (padded_b, _, pad_n) = tessera_runtime::pad_matrix_2d(&b, k, n, 16);

    let gpu = GpuContext::init().map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel_name = "tessera_arbitrary_gemm";
    let config = GemmConfig {
        block_m: 64,
        block_n: 64,
        block_k: 16,
        warp_m: 32,
        warp_n: 32,
        num_threads: 128,
        a_dtype: DType::F32,
        b_dtype: DType::F32,
        c_dtype: DType::F32,
        acc_dtype: DType::F32,
        use_swizzle: true,
        use_tensor_cores: false,
        activation: Activation::None,
    };

    let ptx_gen = PtxGenerator::new(gpu.ptx_target_sm());
    let ptx_code = ptx_gen.emit_tiled_gemm(kernel_name, &config);
    let module = gpu
        .load_ptx(&ptx_code)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let kernel = module
        .get_kernel(kernel_name)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let d_a = gpu
        .alloc(padded_a.len() * 4)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let d_b = gpu
        .alloc(padded_b.len() * 4)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let d_c = gpu
        .alloc(pad_m * pad_n * 4)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    d_a.upload(&padded_a)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    d_b.upload(&padded_b)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let grid_dim = (pad_n as u32 / 16, pad_m as u32 / 16, 1u32);
    let block_dim = (16u32, 16u32, 1u32);

    let mut param_a = d_a.dptr;
    let mut param_b = d_b.dptr;
    let mut param_c = d_c.dptr;
    let mut param_m = pad_m as u32;
    let mut param_n = pad_n as u32;
    let mut param_k = pad_k as u32;

    let mut args: [*mut c_void; 6] = [
        &mut param_a as *mut _ as *mut c_void,
        &mut param_b as *mut _ as *mut c_void,
        &mut param_c as *mut _ as *mut c_void,
        &mut param_m as *mut _ as *mut c_void,
        &mut param_n as *mut _ as *mut c_void,
        &mut param_k as *mut _ as *mut c_void,
    ];

    unsafe {
        kernel
            .launch(grid_dim, block_dim, 0, &mut args)
            .map_err(|e| PyRuntimeError::new_err(e))?;
    }
    gpu.sync().map_err(|e| PyRuntimeError::new_err(e))?;

    let mut padded_c = vec![0.0f32; pad_m * pad_n];
    d_c.download(&mut padded_c)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let unpadded_c = tessera_runtime::unpad_matrix_2d(&padded_c, pad_n, m, n);
    Ok(unpadded_c)
}

#[pyfunction]
fn test_async_streams(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let gpu = GpuContext::init().map_err(|e| PyRuntimeError::new_err(e))?;
    let stream1 = gpu
        .create_stream(true)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let stream2 = gpu
        .create_stream(true)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    let event_start = gpu.create_event().map_err(|e| PyRuntimeError::new_err(e))?;
    let event_end = gpu.create_event().map_err(|e| PyRuntimeError::new_err(e))?;

    let n = 1024 * 1024;
    let d_buf1 = gpu.alloc(n * 4).map_err(|e| PyRuntimeError::new_err(e))?;
    let d_buf2 = gpu.alloc(n * 4).map_err(|e| PyRuntimeError::new_err(e))?;

    let host_data = vec![1.0f32; n];

    event_start
        .record(&stream1)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    // Async concurrent transfers on two independent streams
    // SAFETY: `host_data` outlives both copies; both streams are synchronised below
    // before it is dropped.
    unsafe {
        stream1
            .upload_async(&d_buf1, &host_data)
            .map_err(|e| PyRuntimeError::new_err(e))?;
        stream2
            .upload_async(&d_buf2, &host_data)
            .map_err(|e| PyRuntimeError::new_err(e))?;
    }

    event_end
        .record(&stream1)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    stream1.sync().map_err(|e| PyRuntimeError::new_err(e))?;
    stream2.sync().map_err(|e| PyRuntimeError::new_err(e))?;
    event_end.sync().map_err(|e| PyRuntimeError::new_err(e))?;

    let elapsed_ms = event_start
        .elapsed_time(&event_end)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let dict = PyDict::new(py);
    dict.set_item("streams_created", 2)?;
    dict.set_item("concurrency", "non_blocking_async")?;
    dict.set_item("elapsed_ms", elapsed_ms)?;
    Ok(dict)
}

#[pyfunction]
fn multi_gpu_topology(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let gpu = GpuContext::init().map_err(|e| PyRuntimeError::new_err(e))?;
    let topo = gpu.get_topology().map_err(|e| PyRuntimeError::new_err(e))?;

    let dict = PyDict::new(py);
    dict.set_item("device_count", topo.devices.len())?;
    let dev_list = pyo3::types::PyList::empty(py);
    for dev in &topo.devices {
        let dev_dict = PyDict::new(py);
        dev_dict.set_item("ordinal", dev.ordinal)?;
        dev_dict.set_item("name", dev.name.clone())?;
        dev_list.append(dev_dict)?;
    }
    dict.set_item("devices", dev_list)?;
    Ok(dict)
}

#[pyfunction]
fn collective_all_reduce(_py: Python<'_>, rank_data: Vec<Vec<f32>>) -> PyResult<Vec<Vec<f32>>> {
    if rank_data.is_empty() {
        return Ok(Vec::new());
    }
    let mut copy = rank_data;
    let mut slice_refs: Vec<&mut [f32]> = copy.iter_mut().map(|v| v.as_mut_slice()).collect();
    tessera_runtime::CollectiveComm::all_reduce_sum(&mut slice_refs)
        .map_err(|e| PyRuntimeError::new_err(e))?;
    drop(slice_refs);
    Ok(copy)
}

#[pyfunction]
fn get_cuda_ptr(obj: &Bound<'_, PyAny>) -> PyResult<u64> {
    if let Ok(method) = obj.getattr("data_ptr") {
        if let Ok(res) = method.call0() {
            if let Ok(ptr) = res.extract::<u64>() {
                return Ok(ptr);
            }
        }
    }
    if let Ok(cai) = obj.getattr("__cuda_array_interface__") {
        if let Ok(dict) = cai.downcast::<PyDict>() {
            if let Some(data) = dict.get_item("data")? {
                if let Ok(tuple) = data.extract::<(u64, bool)>() {
                    return Ok(tuple.0);
                } else if let Ok(ptr) = data.extract::<u64>() {
                    return Ok(ptr);
                }
            }
        }
    }
    Err(PyRuntimeError::new_err(
        "Object does not expose a CUDA device pointer via data_ptr() or __cuda_array_interface__",
    ))
}

#[pyfunction]
#[pyo3(signature = (a_ptr, b_ptr, c_ptr, m, n, k, use_tensor_cores=None, activation=None, stream_ptr=None))]
fn matmul_ptr(
    _py: Python<'_>,
    mut a_ptr: u64,
    mut b_ptr: u64,
    mut c_ptr: u64,
    mut m: u32,
    mut n: u32,
    mut k: u32,
    use_tensor_cores: Option<bool>,
    activation: Option<&str>,
    stream_ptr: Option<u64>,
) -> PyResult<()> {
    if a_ptr == 0 || b_ptr == 0 || c_ptr == 0 {
        return Err(PyRuntimeError::new_err(
            "Null CUDA pointer passed to matmul_ptr",
        ));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let act = parse_activation(activation)?;
    let rt = get_runtime()?;
    let target_sm = rt.gpu.ptx_target_sm();
    let want_tc = use_tensor_cores.unwrap_or(false);

    let (kernel_name, tile_tag, dtype_tag, grid_dim, block_dim, emit_fn): (
        &'static str,
        &'static str,
        &'static str,
        (u32, u32, u32),
        (u32, u32, u32),
        Box<dyn FnOnce() -> String>,
    ) = if m <= 8 {
        let dtype_e = if want_tc { DType::F16 } else { DType::F32 };
        let dtype_tag = if want_tc { "f16" } else { "f32" };
        let kname = if want_tc {
            "tessera_gemv_f16_ptr"
        } else {
            "tessera_gemv_f32_ptr"
        };
        let config = GemmConfig {
            block_m: 1,
            block_n: 64,
            block_k: 1,
            warp_m: 1,
            warp_n: 32,
            num_threads: 64,
            a_dtype: dtype_e,
            b_dtype: dtype_e,
            c_dtype: DType::F32,
            acc_dtype: DType::F32,
            use_swizzle: false,
            use_tensor_cores: false,
            activation: act,
        };
        let grid = ((n + 63) / 64, m, 1u32);
        let block = (64u32, 1u32, 1u32);
        (
            kname,
            "gemv_1x64",
            dtype_tag,
            grid,
            block,
            Box::new(move || PtxGenerator::new(target_sm).emit_gemv_decode(kname, &config)),
        )
    } else if want_tc && n % 8 == 0 && k % 8 == 0 && target_sm >= 80 {
        let ctas_64 = ((n + 63) / 64) * ((m + 63) / 64);
        let split_k: u32 = if act == Activation::None
            && k >= 1024
            && k % 32 == 0
            && ctas_64 <= 128
            && std::env::var("TESSERA_SPLITK").as_deref() != Ok("0")
        {
            4
        } else {
            1
        };
        if split_k > 1 {
            rt.gpu
                .memset_d32_async(
                    c_ptr,
                    0,
                    (m as usize) * (n as usize),
                    stream_ptr.unwrap_or(0),
                )
                .map_err(PyRuntimeError::new_err)?;
            let config = GemmConfig {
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
                activation: act,
            };
            let kname = if split_k == 4 {
                "tessera_tc_mw_splitk4_gemm_ptr"
            } else {
                "tessera_tc_mw_splitk2_gemm_ptr"
            };
            let tag = if split_k == 4 {
                "tc_mw_64x64x32_sk4"
            } else {
                "tc_mw_64x64x32_sk2"
            };
            let grid = ((n + 63) / 64, (m + 63) / 64, split_k);
            let block = (128u32, 1u32, 1u32);
            (
                kname,
                tag,
                "f16",
                grid,
                block,
                Box::new(move || {
                    PtxGenerator::new(target_sm).emit_splitk_multiwarp_gemm(kname, &config, split_k)
                }),
            )
        } else {
            let (req_m, req_n, use_bk32) = if std::env::var_os("TESSERA_AUTOTUNE").is_some() {
                if let Ok(prof) = rt
                    .autotuner
                    .find_optimal_tc(&rt.gpu, m as usize, n as usize, k as usize)
                {
                    (
                        prof.config.block_m as u32,
                        prof.config.block_n as u32,
                        prof.config.block_k >= 32,
                    )
                } else {
                    let sched = rt
                        .autotuner
                        .select_analytical(&rt.gpu, m as usize, n as usize, k as usize, true);
                    (
                        sched.config.block_m as u32,
                        sched.config.block_n as u32,
                        sched.config.block_k >= 32,
                    )
                }
            } else {
                let sched = rt
                    .autotuner
                    .select_analytical(&rt.gpu, m as usize, n as usize, k as usize, true);
                (
                    sched.config.block_m as u32,
                    sched.config.block_n as u32,
                    sched.config.block_k >= 32,
                )
            };
            let (bm, bn, threads, kname, tile_tag): (u32, u32, u32, &'static str, &'static str) =
                match (req_m, req_n, use_bk32) {
                    (128, 128, true) => (
                        128,
                        128,
                        256,
                        "tessera_tc_mw128_bk32_gemm_ptr",
                        "tc_mw_128x128x32",
                    ),
                    (_, _, true) => (64, 64, 128, "tessera_tc_mw_bk32_gemm_ptr", "tc_mw_64x64x32"),
                    (128, 128, false) => {
                        (128, 128, 256, "tessera_tc_mw128_gemm_ptr", "tc_mw_128x128")
                    }
                    (128, 64, false) => {
                        (128, 64, 128, "tessera_tc_mw128x64_gemm_ptr", "tc_mw_128x64")
                    }
                    (64, 128, false) => {
                        (64, 128, 128, "tessera_tc_mw64x128_gemm_ptr", "tc_mw_64x128")
                    }
                    _ => (64, 64, 128, "tessera_tc_mw_gemm_ptr", "tc_mw_64x64"),
                };
            let config = GemmConfig {
                block_m: bm as usize,
                block_n: bn as usize,
                block_k: if use_bk32 { 32 } else { 16 },
                warp_m: if bm == 128 && bn == 64 { 64 } else { 32 },
                warp_n: if bn >= 128 { 64 } else { 32 },
                num_threads: threads as usize,
                a_dtype: DType::F16,
                b_dtype: DType::F16,
                c_dtype: DType::F32,
                acc_dtype: DType::F32,
                use_swizzle: true,
                use_tensor_cores: true,
                activation: act,
            };
            let grid = ((n + bn - 1) / bn, (m + bm - 1) / bm, 1u32);
            let block = (threads, 1u32, 1u32);
            (
                kname,
                tile_tag,
                "f16",
                grid,
                block,
                Box::new(move || {
                    let gen = PtxGenerator::new(target_sm);
                    if use_bk32 {
                        gen.emit_multiwarp_async_gemm_bk32(kname, &config)
                    } else {
                        gen.emit_multiwarp_async_gemm(kname, &config)
                    }
                }),
            )
        }
    } else if want_tc && m % 16 == 0 && n % 16 == 0 && k % 16 == 0 {
        let kname = "tessera_tc_gemm_ptr";
        let config = GemmConfig {
            block_m: 16,
            block_n: 16,
            block_k: 16,
            warp_m: 16,
            warp_n: 16,
            num_threads: 32,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F32,
            acc_dtype: DType::F32,
            use_swizzle: true,
            use_tensor_cores: true,
            activation: act,
        };
        let grid = (n / 16, m / 16, 1u32);
        let block = (32u32, 1u32, 1u32);
        (
            kname,
            "tc_16x16",
            "f16",
            grid,
            block,
            Box::new(move || {
                PtxGenerator::new(target_sm).emit_async_tensor_core_gemm(kname, &config)
            }),
        )
    } else {
        let dtype_e = if want_tc { DType::F16 } else { DType::F32 };
        let dtype_tag = if want_tc { "f16" } else { "f32" };
        let kname = if want_tc {
            "tessera_tiled_f16_gemm_ptr"
        } else {
            "tessera_tiled_gemm_ptr"
        };
        let config = GemmConfig {
            block_m: 16,
            block_n: 16,
            block_k: 16,
            warp_m: 16,
            warp_n: 16,
            num_threads: 256,
            a_dtype: dtype_e,
            b_dtype: dtype_e,
            c_dtype: DType::F32,
            acc_dtype: DType::F32,
            use_swizzle: true,
            use_tensor_cores: false,
            activation: act,
        };
        let grid = ((n + 15) / 16, (m + 15) / 16, 1u32);
        let block = (16u32, 16u32, 1u32);
        (
            kname,
            "tiled_16x16",
            dtype_tag,
            grid,
            block,
            Box::new(move || PtxGenerator::new(target_sm).emit_tiled_gemm(kname, &config)),
        )
    };

    let key = KernelCacheKey::new(
        "matmul",
        dtype_tag,
        format!("{}_{:?}", tile_tag, act),
        target_sm,
    );
    let kernel = rt
        .cache
        .get_or_compile(&rt.gpu, key, kernel_name, emit_fn)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let mut args: [*mut c_void; 6] = [
        &mut a_ptr as *mut _ as *mut c_void,
        &mut b_ptr as *mut _ as *mut c_void,
        &mut c_ptr as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
    ];

    launch_ptr_kernel(&rt.gpu, &kernel, grid_dim, block_dim, &mut args, stream_ptr)
}

#[pyfunction]
#[pyo3(signature = (q_ptr, k_ptr, v_ptr, out_ptr, batch_size, num_heads, seq_len, head_dim, is_causal=None, stream_ptr=None, use_tensor_cores=None))]
fn flash_attention_ptr(
    _py: Python<'_>,
    mut q_ptr: u64,
    mut k_ptr: u64,
    mut v_ptr: u64,
    mut out_ptr: u64,
    batch_size: u32,
    num_heads: u32,
    mut seq_len: u32,
    mut head_dim: u32,
    is_causal: Option<bool>,
    stream_ptr: Option<u64>,
    use_tensor_cores: Option<bool>,
) -> PyResult<()> {
    if q_ptr == 0 || k_ptr == 0 || v_ptr == 0 || out_ptr == 0 {
        return Err(PyRuntimeError::new_err(
            "Null CUDA pointer passed to flash_attention_ptr",
        ));
    }
    let rt = get_runtime()?;
    let target_sm = rt.gpu.ptx_target_sm();
    let causal = is_causal.unwrap_or(false);
    let want_tc = use_tensor_cores.unwrap_or(false) && target_sm >= 80 && head_dim <= 128;

    let config = FlashAttentionConfig {
        batch_size: batch_size as usize,
        num_heads: num_heads as usize,
        seq_len: seq_len as usize,
        head_dim: head_dim as usize,
        is_causal: causal,
    };

    let (kernel_name, key, grid, block, ptx_fn): (
        &'static str,
        KernelCacheKey,
        (u32, u32, u32),
        (u32, u32, u32),
        Box<dyn FnOnce() -> String>,
    ) = if want_tc {
        if seq_len >= 64 || head_dim > 64 {
            let kname = "tessera_flash_attention_tc_mw_ptr";
            let key = KernelCacheKey::new(
                "flash_attention_tc_mw",
                "f16",
                format!(
                    "h{}_d{}_causal_{}",
                    num_heads,
                    if head_dim > 64 { 128 } else { 64 },
                    causal
                ),
                target_sm,
            );
            (
                kname,
                key,
                ((seq_len + 63) / 64, batch_size * num_heads, 1u32),
                (128u32, 1u32, 1u32),
                Box::new(move || {
                    PtxGenerator::new(target_sm).emit_flash_attention_tc_mw(
                        kname,
                        &config,
                        num_heads as usize,
                    )
                }),
            )
        } else {
            let kname = "tessera_flash_attention_tc_ptr";
            let key = KernelCacheKey::new(
                "flash_attention_tc",
                "f16",
                format!("h{}_causal_{}", num_heads, causal),
                target_sm,
            );
            (
                kname,
                key,
                ((seq_len + 15) / 16, batch_size * num_heads, 1u32),
                (32u32, 1u32, 1u32),
                Box::new(move || {
                    PtxGenerator::new(target_sm).emit_flash_attention_tc(
                        kname,
                        &config,
                        num_heads as usize,
                    )
                }),
            )
        }
    } else {
        let kname = "tessera_flash_attention_ptr";
        let key = KernelCacheKey::new(
            "flash_attention",
            "f32",
            format!("causal_{}", causal),
            target_sm,
        );
        (
            kname,
            key,
            (seq_len, batch_size * num_heads, 1u32),
            (64u32, 1u32, 1u32),
            Box::new(move || PtxGenerator::new(target_sm).emit_flash_attention(kname, &config)),
        )
    };

    let kernel = rt
        .cache
        .get_or_compile(&rt.gpu, key, kernel_name, ptx_fn)
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let mut args: [*mut c_void; 6] = [
        &mut q_ptr as *mut _ as *mut c_void,
        &mut k_ptr as *mut _ as *mut c_void,
        &mut v_ptr as *mut _ as *mut c_void,
        &mut out_ptr as *mut _ as *mut c_void,
        &mut seq_len as *mut _ as *mut c_void,
        &mut head_dim as *mut _ as *mut c_void,
    ];

    launch_ptr_kernel(&rt.gpu, &kernel, grid, block, &mut args, stream_ptr)
}

#[pyfunction]
#[pyo3(signature = (in_ptr, weight_ptr, out_ptr, num_rows, hidden_dim, eps=None, stream_ptr=None))]
fn rmsnorm_ptr(
    _py: Python<'_>,
    mut in_ptr: u64,
    mut weight_ptr: u64,
    mut out_ptr: u64,
    num_rows: u32,
    mut hidden_dim: u32,
    eps: Option<f32>,
    stream_ptr: Option<u64>,
) -> PyResult<()> {
    if in_ptr == 0 || weight_ptr == 0 || out_ptr == 0 {
        return Err(PyRuntimeError::new_err(
            "Null CUDA pointer passed to rmsnorm_ptr",
        ));
    }
    let rt = get_runtime()?;
    let target_sm = rt.gpu.ptx_target_sm();
    let kernel_name = "tessera_rmsnorm_ptr";
    let eps_val = eps.unwrap_or(1e-5);
    let config = RMSNormConfig {
        num_rows: num_rows as usize,
        hidden_dim: hidden_dim as usize,
        eps: eps_val,
    };

    let key = KernelCacheKey::new(
        "rmsnorm",
        "f32",
        format!("eps_{:#x}", eps_val.to_bits()),
        target_sm,
    );
    let kernel = rt
        .cache
        .get_or_compile(&rt.gpu, key, kernel_name, || {
            PtxGenerator::new(target_sm).emit_rmsnorm(kernel_name, &config)
        })
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let grid = (num_rows, 1u32, 1u32);
    let block = (256u32, 1u32, 1u32);

    let mut args: [*mut c_void; 4] = [
        &mut in_ptr as *mut _ as *mut c_void,
        &mut weight_ptr as *mut _ as *mut c_void,
        &mut out_ptr as *mut _ as *mut c_void,
        &mut hidden_dim as *mut _ as *mut c_void,
    ];

    launch_ptr_kernel(&rt.gpu, &kernel, grid, block, &mut args, stream_ptr)
}

#[pyfunction]
#[pyo3(signature = (x_ptr, gate_ptr, out_ptr, n, stream_ptr=None))]
fn swiglu_ptr(
    _py: Python<'_>,
    mut x_ptr: u64,
    mut gate_ptr: u64,
    mut out_ptr: u64,
    mut n: u32,
    stream_ptr: Option<u64>,
) -> PyResult<()> {
    if x_ptr == 0 || gate_ptr == 0 || out_ptr == 0 {
        return Err(PyRuntimeError::new_err(
            "Null CUDA pointer passed to swiglu_ptr",
        ));
    }
    let rt = get_runtime()?;
    let target_sm = rt.gpu.ptx_target_sm();
    let kernel_name = "tessera_swiglu_ptr";
    let config = SwiGLUConfig {
        num_elements: n as usize,
    };

    let key = KernelCacheKey::new("swiglu", "f32", "default", target_sm);
    let kernel = rt
        .cache
        .get_or_compile(&rt.gpu, key, kernel_name, || {
            PtxGenerator::new(target_sm).emit_swiglu(kernel_name, &config)
        })
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let grid = ((n + 255) / 256, 1u32, 1u32);
    let block = (256u32, 1u32, 1u32);

    let mut args: [*mut c_void; 4] = [
        &mut x_ptr as *mut _ as *mut c_void,
        &mut gate_ptr as *mut _ as *mut c_void,
        &mut out_ptr as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];

    launch_ptr_kernel(&rt.gpu, &kernel, grid, block, &mut args, stream_ptr)
}

#[pyfunction]
#[pyo3(signature = (a_ptr, bq_ptr, scales_ptr, c_ptr, m, n, k, group_size=None, stream_ptr=None))]
fn matmul_w4a16_ptr(
    _py: Python<'_>,
    mut a_ptr: u64,
    mut bq_ptr: u64,
    mut scales_ptr: u64,
    mut c_ptr: u64,
    mut m: u32,
    mut n: u32,
    mut k: u32,
    group_size: Option<u32>,
    stream_ptr: Option<u64>,
) -> PyResult<()> {
    if a_ptr == 0 || bq_ptr == 0 || scales_ptr == 0 || c_ptr == 0 {
        return Err(PyRuntimeError::new_err(
            "Null CUDA pointer passed to matmul_w4a16_ptr",
        ));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let gs = group_size.unwrap_or(128).max(8);
    if k % gs != 0 || gs % 8 != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "k ({k}) must be divisible by group_size ({gs}) and group_size must be a multiple of 8"
        )));
    }
    let rt = get_runtime()?;
    let target_sm = rt.gpu.ptx_target_sm();
    let kernel_name = "tessera_gemv_w4a16_ptr";
    let key = KernelCacheKey::new("gemv_w4a16", "i4_f16", format!("gs_{gs}"), target_sm);
    let kernel = rt
        .cache
        .get_or_compile(&rt.gpu, key, kernel_name, || {
            PtxGenerator::new(target_sm).emit_gemv_w4a16(kernel_name, gs as usize)
        })
        .map_err(|e| PyRuntimeError::new_err(e))?;

    let grid = ((n + 63) / 64, m, 1u32);
    let block = (64u32, 1u32, 1u32);
    let mut args: [*mut c_void; 7] = [
        &mut a_ptr as *mut _ as *mut c_void,
        &mut bq_ptr as *mut _ as *mut c_void,
        &mut scales_ptr as *mut _ as *mut c_void,
        &mut c_ptr as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
    ];
    launch_ptr_kernel(&rt.gpu, &kernel, grid, block, &mut args, stream_ptr)
}

#[pyfunction]
#[pyo3(signature = (x_ptr, res_ptr, w_ptr, out_ptr, num_rows, hidden, eps=None, stream_ptr=None))]
fn residual_rmsnorm_ptr(
    _py: Python<'_>,
    mut x_ptr: u64,
    mut res_ptr: u64,
    mut w_ptr: u64,
    mut out_ptr: u64,
    num_rows: u32,
    mut hidden: u32,
    eps: Option<f32>,
    stream_ptr: Option<u64>,
) -> PyResult<()> {
    if x_ptr == 0 || res_ptr == 0 || w_ptr == 0 || out_ptr == 0 {
        return Err(PyRuntimeError::new_err(
            "Null CUDA pointer passed to residual_rmsnorm_ptr",
        ));
    }
    let rt = get_runtime()?;
    let target_sm = rt.gpu.ptx_target_sm();
    let eps_val = eps.unwrap_or(1e-5);
    let kernel_name = "tessera_residual_rmsnorm_ptr";
    let config = RMSNormConfig {
        num_rows: num_rows as usize,
        hidden_dim: hidden as usize,
        eps: eps_val,
    };
    let key = KernelCacheKey::new(
        "residual_rmsnorm",
        "f32",
        format!("eps_{:x}", eps_val.to_bits()),
        target_sm,
    );
    let kernel = rt
        .cache
        .get_or_compile(&rt.gpu, key, kernel_name, || {
            PtxGenerator::new(target_sm).emit_residual_rmsnorm(kernel_name, &config)
        })
        .map_err(PyRuntimeError::new_err)?;
    let grid = (num_rows, 1u32, 1u32);
    let block = (256u32, 1u32, 1u32);
    let mut args: [*mut c_void; 5] = [
        &mut x_ptr as *mut _ as *mut c_void,
        &mut res_ptr as *mut _ as *mut c_void,
        &mut w_ptr as *mut _ as *mut c_void,
        &mut out_ptr as *mut _ as *mut c_void,
        &mut hidden as *mut _ as *mut c_void,
    ];
    launch_ptr_kernel(&rt.gpu, &kernel, grid, block, &mut args, stream_ptr)
}

#[pyfunction]
#[pyo3(signature = (x_ptr, num_heads, head_dim, pos, theta=None, stream_ptr=None))]
fn rope_neox_ptr(
    _py: Python<'_>,
    mut x_ptr: u64,
    num_heads: u32,
    mut head_dim: u32,
    mut pos: u32,
    theta: Option<f32>,
    stream_ptr: Option<u64>,
) -> PyResult<()> {
    if x_ptr == 0 {
        return Err(PyRuntimeError::new_err(
            "Null CUDA pointer passed to rope_neox_ptr",
        ));
    }
    let rt = get_runtime()?;
    let target_sm = rt.gpu.ptx_target_sm();
    let theta_val = theta.unwrap_or(10000.0);
    let kernel_name = "tessera_rope_neox_ptr";
    let key = KernelCacheKey::new(
        "rope_neox",
        "f32",
        format!("th_{:x}", theta_val.to_bits()),
        target_sm,
    );
    let kernel = rt
        .cache
        .get_or_compile(&rt.gpu, key, kernel_name, || {
            PtxGenerator::new(target_sm).emit_rope_neox(kernel_name, theta_val)
        })
        .map_err(PyRuntimeError::new_err)?;
    let grid = (num_heads, 1u32, 1u32);
    let block = (128u32, 1u32, 1u32);
    let mut args: [*mut c_void; 3] = [
        &mut x_ptr as *mut _ as *mut c_void,
        &mut head_dim as *mut _ as *mut c_void,
        &mut pos as *mut _ as *mut c_void,
    ];
    launch_ptr_kernel(&rt.gpu, &kernel, grid, block, &mut args, stream_ptr)
}

#[pyfunction]
#[pyo3(signature = (x_ptr, bias_ptr, res_ptr, out_ptr, m, n, activation=None, stream_ptr=None))]
fn epilogue_bias_act_res_ptr(
    _py: Python<'_>,
    mut x_ptr: u64,
    mut bias_ptr: u64,
    mut res_ptr: u64,
    mut out_ptr: u64,
    mut m: u32,
    mut n: u32,
    activation: Option<&str>,
    stream_ptr: Option<u64>,
) -> PyResult<()> {
    if x_ptr == 0 || out_ptr == 0 {
        return Err(PyRuntimeError::new_err(
            "Null CUDA pointer passed to epilogue_bias_act_res_ptr",
        ));
    }
    let total = m.saturating_mul(n);
    if total == 0 {
        return Ok(());
    }
    let act = parse_activation(activation)?;
    let has_bias = bias_ptr != 0;
    let has_res = res_ptr != 0;
    let rt = get_runtime()?;
    let target_sm = rt.gpu.ptx_target_sm();
    let kernel_name = "tessera_epilogue_bias_act_res_ptr";
    let key = KernelCacheKey::new(
        "epilogue_bias_act_res",
        "f32",
        format!("{:?}_b{}_r{}", act, has_bias as u8, has_res as u8),
        target_sm,
    );
    let kernel = rt
        .cache
        .get_or_compile(&rt.gpu, key, kernel_name, || {
            PtxGenerator::new(target_sm).emit_epilogue_bias_act_res(
                kernel_name,
                act,
                has_bias,
                has_res,
            )
        })
        .map_err(PyRuntimeError::new_err)?;
    let grid = ((total + 255) / 256, 1u32, 1u32);
    let block = (256u32, 1u32, 1u32);
    let mut args: [*mut c_void; 6] = [
        &mut x_ptr as *mut _ as *mut c_void,
        &mut bias_ptr as *mut _ as *mut c_void,
        &mut res_ptr as *mut _ as *mut c_void,
        &mut out_ptr as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    launch_ptr_kernel(&rt.gpu, &kernel, grid, block, &mut args, stream_ptr)
}

#[pyclass]
struct CudaGraph {
    exec: Option<tessera_runtime::CudaGraphExec>,
}

#[pymethods]
impl CudaGraph {
    #[new]
    fn new() -> Self {
        Self { exec: None }
    }

    #[pyo3(signature = (stream_ptr=None))]
    fn begin_capture(&self, stream_ptr: Option<u64>) -> PyResult<()> {
        let rt = get_runtime()?;
        rt.gpu
            .begin_capture_raw(stream_ptr.unwrap_or(0))
            .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (stream_ptr=None))]
    fn end_capture(&mut self, stream_ptr: Option<u64>) -> PyResult<()> {
        let rt = get_runtime()?;
        let exec = rt
            .gpu
            .end_capture_raw(stream_ptr.unwrap_or(0))
            .map_err(PyRuntimeError::new_err)?;
        self.exec = Some(exec);
        Ok(())
    }

    #[pyo3(signature = (stream_ptr=None))]
    fn launch(&self, stream_ptr: Option<u64>) -> PyResult<()> {
        let exec = self
            .exec
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CudaGraph not captured yet"))?;
        exec.launch_raw(stream_ptr.unwrap_or(0))
            .map_err(PyRuntimeError::new_err)
    }
}

#[pymodule]
fn tessera(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CudaGraph>()?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(cache_len, m)?)?;
    m.add_function(wrap_pyfunction!(device_info, m)?)?;
    m.add_function(wrap_pyfunction!(compile_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(compile_vulkan, m)?)?;
    m.add_function(wrap_pyfunction!(compile_metal, m)?)?;
    m.add_function(wrap_pyfunction!(get_cuda_ptr, m)?)?;
    m.add_function(wrap_pyfunction!(matmul, m)?)?;
    m.add_function(wrap_pyfunction!(matmul_ptr, m)?)?;
    m.add_function(wrap_pyfunction!(matmul_w4a16_ptr, m)?)?;
    m.add_function(wrap_pyfunction!(matmul_arbitrary, m)?)?;
    m.add_function(wrap_pyfunction!(matmul_tensor_core, m)?)?;
    m.add_function(wrap_pyfunction!(rmsnorm, m)?)?;
    m.add_function(wrap_pyfunction!(rmsnorm_ptr, m)?)?;
    m.add_function(wrap_pyfunction!(residual_rmsnorm_ptr, m)?)?;
    m.add_function(wrap_pyfunction!(epilogue_bias_act_res_ptr, m)?)?;
    m.add_function(wrap_pyfunction!(rope_neox_ptr, m)?)?;
    m.add_function(wrap_pyfunction!(swiglu, m)?)?;
    m.add_function(wrap_pyfunction!(swiglu_ptr, m)?)?;
    m.add_function(wrap_pyfunction!(flash_attention_ptr, m)?)?;
    m.add_function(wrap_pyfunction!(autotune_gemm, m)?)?;
    m.add_function(wrap_pyfunction!(bench_gemm, m)?)?;
    m.add_function(wrap_pyfunction!(bench_tensor_core, m)?)?;
    m.add_function(wrap_pyfunction!(test_async_streams, m)?)?;
    m.add_function(wrap_pyfunction!(multi_gpu_topology, m)?)?;
    m.add_function(wrap_pyfunction!(collective_all_reduce, m)?)?;
    Ok(())
}
