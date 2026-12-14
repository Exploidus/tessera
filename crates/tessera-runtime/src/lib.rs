#![allow(clippy::all)]

pub mod autotune;
pub mod cuda_driver;

use std::collections::HashMap;
use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::sync::{Arc, RwLock};
use tessera_backend_ptx::PtxGenerator;
use tessera_ir::KernelModule;

use cuda_driver::{
    CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUmodule, CUstream, CudaDriver,
    CUDA_SUCCESS, CU_EVENT_DEFAULT, CU_STREAM_NON_BLOCKING,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceBackend {
    NvidiaPtx,
    VulkanSpirv,
    AppleMetal,
    HostCpu,
}

pub struct JITCompiler {
    backend: DeviceBackend,
    target_arch: u32,
}

impl JITCompiler {
    pub fn new(backend: DeviceBackend, target_arch: u32) -> Self {
        Self {
            backend,
            target_arch,
        }
    }

    /// Lowers `module` to backend source text (PTX / GLSL / MSL). Every backend's
    /// `compile` runs the fusion passes itself, so none are run here.
    /// Only the NVIDIA PTX output can currently be loaded and executed by this
    /// runtime; the Vulkan / Metal text is codegen-only.
    pub fn compile_and_assemble(&self, module: &KernelModule) -> Result<String, String> {
        match self.backend {
            DeviceBackend::NvidiaPtx => PtxGenerator::new(self.target_arch).try_compile(module),
            DeviceBackend::VulkanSpirv => {
                Ok(tessera_backend_spirv::SpirvGenerator::new().compile(module))
            }
            DeviceBackend::AppleMetal => {
                Ok(tessera_backend_metal::MetalGenerator::new().compile(module))
            }
            DeviceBackend::HostCpu => Err("Host CPU fallback backend is not implemented".into()),
        }
    }
}

pub fn pad_matrix_2d<T: Copy + Default>(
    data: &[T],
    rows: usize,
    cols: usize,
    tile_dim: usize,
) -> (Vec<T>, usize, usize) {
    assert!(tile_dim > 0, "tile_dim must be non-zero");
    let pad_rows = ((rows + tile_dim - 1) / tile_dim) * tile_dim;
    let pad_cols = ((cols + tile_dim - 1) / tile_dim) * tile_dim;

    if pad_rows == rows && pad_cols == cols {
        return (data.to_vec(), pad_rows, pad_cols);
    }

    let mut padded = vec![T::default(); pad_rows * pad_cols];
    for r in 0..rows {
        for c in 0..cols {
            padded[r * pad_cols + c] = data[r * cols + c];
        }
    }
    (padded, pad_rows, pad_cols)
}

pub fn unpad_matrix_2d<T: Copy>(
    data: &[T],
    pad_cols: usize,
    orig_rows: usize,
    orig_cols: usize,
) -> Vec<T> {
    if orig_cols == pad_cols {
        return data[..orig_rows * orig_cols].to_vec();
    }
    let mut unpadded = Vec::with_capacity(orig_rows * orig_cols);
    for r in 0..orig_rows {
        for c in 0..orig_cols {
            unpadded.push(data[r * pad_cols + c]);
        }
    }
    unpadded
}

pub struct GpuBuffer {
    driver: Arc<CudaDriver>,
    pub dptr: CUdeviceptr,
    pub bytes: usize,
}

impl GpuBuffer {
    pub fn upload<T: Copy>(&self, host_data: &[T]) -> Result<(), String> {
        let data_bytes = host_data.len() * std::mem::size_of::<T>();
        if data_bytes > self.bytes {
            return Err("Host data exceeds device buffer allocation".into());
        }
        unsafe {
            let res = (self.driver.cu_memcpy_htod)(
                self.dptr,
                host_data.as_ptr() as *const c_void,
                data_bytes,
            );
            if res != CUDA_SUCCESS {
                return Err(format!("cuMemcpyHtoD failed with code {}", res));
            }
        }
        Ok(())
    }

    pub fn download<T: Copy>(&self, host_data: &mut [T]) -> Result<(), String> {
        let data_bytes = host_data.len() * std::mem::size_of::<T>();
        if data_bytes > self.bytes {
            return Err("Host slice exceeds device buffer size".into());
        }
        unsafe {
            let res = (self.driver.cu_memcpy_dtoh)(
                host_data.as_mut_ptr() as *mut c_void,
                self.dptr,
                data_bytes,
            );
            if res != CUDA_SUCCESS {
                return Err(format!("cuMemcpyDtoH failed with code {}", res));
            }
        }
        Ok(())
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.driver.cu_mem_free)(self.dptr);
        }
    }
}

pub struct GpuStream {
    driver: Arc<CudaDriver>,
    pub stream: CUstream,
}

impl GpuStream {
    pub fn new(driver: Arc<CudaDriver>, non_blocking: bool) -> Result<Self, String> {
        let flags = if non_blocking {
            CU_STREAM_NON_BLOCKING
        } else {
            0
        };
        let mut stream: CUstream = std::ptr::null_mut();
        unsafe {
            let res = (driver.cu_stream_create)(&mut stream, flags);
            if res != CUDA_SUCCESS {
                return Err(format!("cuStreamCreate failed with code: {}", res));
            }
        }
        Ok(Self { driver, stream })
    }

    pub fn sync(&self) -> Result<(), String> {
        unsafe {
            let res = (self.driver.cu_stream_synchronize)(self.stream);
            if res != CUDA_SUCCESS {
                return Err(format!("cuStreamSynchronize failed with code: {}", res));
            }
        }
        Ok(())
    }

    pub fn begin_capture(&self) -> Result<(), String> {
        unsafe {
            let res = (self.driver.cu_stream_begin_capture)(
                self.stream,
                cuda_driver::CU_STREAM_CAPTURE_MODE_GLOBAL,
            );
            if res != CUDA_SUCCESS {
                return Err(format!("cuStreamBeginCapture failed with code: {}", res));
            }
        }
        Ok(())
    }

    pub fn end_capture(&self) -> Result<CudaGraphExec, String> {
        let mut graph: cuda_driver::CUgraph = std::ptr::null_mut();
        let mut exec: cuda_driver::CUgraphExec = std::ptr::null_mut();
        let mut err_node: cuda_driver::CUgraphNode = std::ptr::null_mut();
        unsafe {
            let res = (self.driver.cu_stream_end_capture)(self.stream, &mut graph);
            if res != CUDA_SUCCESS {
                return Err(format!("cuStreamEndCapture failed with code: {}", res));
            }
            let res = (self.driver.cu_graph_instantiate)(
                &mut exec,
                graph,
                &mut err_node,
                std::ptr::null_mut(),
                0,
            );
            let _ = (self.driver.cu_graph_destroy)(graph);
            if res != CUDA_SUCCESS {
                return Err(format!("cuGraphInstantiate failed with code: {}", res));
            }
        }
        Ok(CudaGraphExec {
            driver: Arc::clone(&self.driver),
            exec,
        })
    }

    pub fn wait_event(&self, event: &GpuEvent) -> Result<(), String> {
        unsafe {
            let res = (self.driver.cu_stream_wait_event)(self.stream, event.event, 0);
            if res != CUDA_SUCCESS {
                return Err(format!("cuStreamWaitEvent failed with code: {}", res));
            }
        }
        Ok(())
    }

    /// # Safety
    /// The copy completes asynchronously: `host_data` must stay alive and unmodified
    /// until this stream has been synchronised (`sync`) or an event recorded after
    /// the copy has completed.
    pub unsafe fn upload_async<T: Copy>(
        &self,
        buffer: &GpuBuffer,
        host_data: &[T],
    ) -> Result<(), String> {
        let data_bytes = host_data.len() * std::mem::size_of::<T>();
        if data_bytes > buffer.bytes {
            return Err("Host data exceeds device buffer allocation".into());
        }
        let res = (self.driver.cu_memcpy_htod_async)(
            buffer.dptr,
            host_data.as_ptr() as *const c_void,
            data_bytes,
            self.stream,
        );
        if res != CUDA_SUCCESS {
            return Err(format!("cuMemcpyHtoDAsync failed with code: {}", res));
        }
        Ok(())
    }

    /// # Safety
    /// The device writes into `host_data` asynchronously: it must stay alive and must
    /// not be read or moved until this stream has been synchronised.
    pub unsafe fn download_async<T: Copy>(
        &self,
        buffer: &GpuBuffer,
        host_data: &mut [T],
    ) -> Result<(), String> {
        let data_bytes = host_data.len() * std::mem::size_of::<T>();
        if data_bytes > buffer.bytes {
            return Err("Host slice exceeds device buffer size".into());
        }
        let res = (self.driver.cu_memcpy_dtoh_async)(
            host_data.as_mut_ptr() as *mut c_void,
            buffer.dptr,
            data_bytes,
            self.stream,
        );
        if res != CUDA_SUCCESS {
            return Err(format!("cuMemcpyDtoHAsync failed with code: {}", res));
        }
        Ok(())
    }

    pub unsafe fn launch_kernel(
        &self,
        kernel: &GpuKernel,
        grid_dim: (u32, u32, u32),
        block_dim: (u32, u32, u32),
        shared_mem_bytes: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let res = (self.driver.cu_launch_kernel)(
            kernel.func,
            grid_dim.0,
            grid_dim.1,
            grid_dim.2,
            block_dim.0,
            block_dim.1,
            block_dim.2,
            shared_mem_bytes,
            self.stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        if res != CUDA_SUCCESS {
            return Err(format!("cuLaunchKernel async failed with code: {}", res));
        }
        Ok(())
    }
}

impl Drop for GpuStream {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                let _ = (self.driver.cu_stream_destroy)(self.stream);
            }
        }
    }
}

pub struct CudaGraphExec {
    driver: Arc<CudaDriver>,
    exec: cuda_driver::CUgraphExec,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    pub fn launch(&self, stream: &GpuStream) -> Result<(), String> {
        self.launch_raw(stream.stream as u64)
    }

    pub fn launch_raw(&self, stream_ptr: u64) -> Result<(), String> {
        unsafe {
            let res = (self.driver.cu_graph_launch)(self.exec, stream_ptr as CUstream);
            if res != CUDA_SUCCESS {
                return Err(format!("cuGraphLaunch failed with code: {}", res));
            }
        }
        Ok(())
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = (self.driver.cu_graph_exec_destroy)(self.exec);
            }
        }
    }
}

pub struct GpuEvent {
    driver: Arc<CudaDriver>,
    pub event: CUevent,
}

impl GpuEvent {
    pub fn new(driver: Arc<CudaDriver>) -> Result<Self, String> {
        let mut event: CUevent = std::ptr::null_mut();
        unsafe {
            let res = (driver.cu_event_create)(&mut event, CU_EVENT_DEFAULT);
            if res != CUDA_SUCCESS {
                return Err(format!("cuEventCreate failed with code: {}", res));
            }
        }
        Ok(Self { driver, event })
    }

    pub fn record(&self, stream: &GpuStream) -> Result<(), String> {
        unsafe {
            let res = (self.driver.cu_event_record)(self.event, stream.stream);
            if res != CUDA_SUCCESS {
                return Err(format!("cuEventRecord failed with code: {}", res));
            }
        }
        Ok(())
    }

    pub fn sync(&self) -> Result<(), String> {
        unsafe {
            let res = (self.driver.cu_event_synchronize)(self.event);
            if res != CUDA_SUCCESS {
                return Err(format!("cuEventSynchronize failed with code: {}", res));
            }
        }
        Ok(())
    }

    pub fn elapsed_time(&self, end: &GpuEvent) -> Result<f32, String> {
        let mut ms = 0.0f32;
        unsafe {
            let res = (self.driver.cu_event_elapsed_time)(&mut ms, self.event, end.event);
            if res != CUDA_SUCCESS {
                return Err(format!("cuEventElapsedTime failed with code: {}", res));
            }
        }
        Ok(ms)
    }
}

impl Drop for GpuEvent {
    fn drop(&mut self) {
        unsafe {
            if !self.event.is_null() {
                let _ = (self.driver.cu_event_destroy)(self.event);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub ordinal: i32,
    pub name: String,
}

pub struct MultiGpuTopology {
    pub devices: Vec<DeviceInfo>,
}

impl MultiGpuTopology {
    pub fn discover(driver: &Arc<CudaDriver>) -> Result<Self, String> {
        let mut count = 0i32;
        unsafe {
            let res = (driver.cu_device_get_count)(&mut count);
            if res != CUDA_SUCCESS {
                return Err(format!("cuDeviceGetCount failed with code: {}", res));
            }
        }

        let mut devices = Vec::with_capacity(count as usize);
        for i in 0..count {
            let mut dev: CUdevice = 0;
            unsafe {
                let res = (driver.cu_device_get)(&mut dev, i);
                if res != CUDA_SUCCESS {
                    continue;
                }
                let mut name_buf = [0u8; 256];
                let _ = (driver.cu_device_get_name)(name_buf.as_mut_ptr(), 256, dev);
                let name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .to_string();
                devices.push(DeviceInfo { ordinal: i, name });
            }
        }
        Ok(Self { devices })
    }
}

pub struct CollectiveComm;

impl CollectiveComm {
    /// Host-side reference implementation (no device-to-device traffic).
    pub fn all_reduce_sum(buffers: &mut [&mut [f32]]) -> Result<(), String> {
        if buffers.is_empty() {
            return Ok(());
        }
        let len = buffers[0].len();
        if buffers.iter().any(|b| b.len() != len) {
            return Err("all_reduce_sum: every rank buffer must have the same length".into());
        }
        for i in 0..len {
            let mut sum = 0.0f32;
            for buf in buffers.iter() {
                sum += buf[i];
            }
            for buf in buffers.iter_mut() {
                buf[i] = sum;
            }
        }
        Ok(())
    }

    pub fn broadcast(src: &[f32], dsts: &mut [&mut [f32]]) -> Result<(), String> {
        if dsts.iter().any(|d| d.len() != src.len()) {
            return Err("broadcast: destination length differs from source".into());
        }
        for dst in dsts.iter_mut() {
            dst.copy_from_slice(src);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CtxOwnership {
    /// Created with `cuCtxCreate`; destroyed on drop.
    Created,
    /// Primary context retained with `cuDevicePrimaryCtxRetain`; released on drop.
    Primary,
    /// Already current on this thread (e.g. PyTorch's); left untouched on drop.
    Borrowed,
}

pub struct GpuContext {
    pub driver: Arc<CudaDriver>,
    device: CUdevice,
    pub ctx: CUcontext,
    pub device_name: String,
    pub driver_version: i32,
    /// Compute capability as `major * 10 + minor` (e.g. 86 for sm_86).
    pub sm_arch: u32,
    ownership: CtxOwnership,
}

unsafe impl Send for GpuContext {}
unsafe impl Sync for GpuContext {}

impl GpuContext {
    /// Ensures `self.ctx` is bound to the calling host thread if no context is current.
    pub fn ensure_current(&self) -> Result<(), String> {
        unsafe {
            let mut current: CUcontext = std::ptr::null_mut();
            let _ = (self.driver.cu_ctx_get_current)(&mut current);
            if current.is_null() && !self.ctx.is_null() {
                let res = (self.driver.cu_ctx_set_current)(self.ctx);
                if res != CUDA_SUCCESS {
                    return Err(format!("cuCtxSetCurrent failed with code: {}", res));
                }
            }
        }
        Ok(())
    }
    pub fn init() -> Result<Self, String> {
        Self::init_device(0)
    }

    pub fn init_device(ordinal: i32) -> Result<Self, String> {
        let driver = Arc::new(CudaDriver::load()?);
        unsafe {
            let res = (driver.cu_init)(0);
            if res != CUDA_SUCCESS {
                return Err(format!("cuInit failed with error code: {}", res));
            }

            let mut version: i32 = 0;
            let _ = (driver.cu_driver_get_version)(&mut version);

            let mut device: CUdevice = 0;
            let res = (driver.cu_device_get)(&mut device, ordinal);
            if res != CUDA_SUCCESS {
                return Err(format!(
                    "cuDeviceGet failed for ordinal {}: code {}",
                    ordinal, res
                ));
            }

            let mut name_buf = [0u8; 256];
            let _ = (driver.cu_device_get_name)(name_buf.as_mut_ptr(), 256, device);
            let device_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .to_string();

            let sm_arch = Self::query_sm_arch(&driver, device)?;

            let mut ctx: CUcontext = std::ptr::null_mut();
            let res = (driver.cu_ctx_create)(&mut ctx, 0, device);
            if res != CUDA_SUCCESS {
                return Err(format!("cuCtxCreate failed with error code: {}", res));
            }

            Ok(Self {
                driver,
                device,
                ctx,
                device_name,
                driver_version: version,
                sm_arch,
                ownership: CtxOwnership::Created,
            })
        }
    }

    unsafe fn query_sm_arch(driver: &CudaDriver, device: CUdevice) -> Result<u32, String> {
        let (mut major, mut minor) = (0i32, 0i32);
        let r1 = (driver.cu_device_get_attribute)(
            &mut major,
            cuda_driver::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            device,
        );
        let r2 = (driver.cu_device_get_attribute)(
            &mut minor,
            cuda_driver::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            device,
        );
        if r1 != CUDA_SUCCESS || r2 != CUDA_SUCCESS {
            return Err(format!(
                "cuDeviceGetAttribute(compute capability) failed: {} / {}",
                r1, r2
            ));
        }
        Ok((major * 10 + minor) as u32)
    }

    /// Joins the CUDA context that is already current on this thread (this is what
    /// PyTorch & co. use), or retains device 0's primary context and makes it
    /// current. Required whenever raw device pointers owned by another framework
    /// are passed in: allocations belong to a context, so a freshly created
    /// context cannot dereference them.
    pub fn init_current() -> Result<Self, String> {
        let driver = Arc::new(CudaDriver::load()?);
        unsafe {
            let res = (driver.cu_init)(0);
            if res != CUDA_SUCCESS {
                return Err(format!("cuInit failed with error code: {}", res));
            }
            let mut version: i32 = 0;
            let _ = (driver.cu_driver_get_version)(&mut version);

            let mut ctx: CUcontext = std::ptr::null_mut();
            let _ = (driver.cu_ctx_get_current)(&mut ctx);
            let mut ownership = CtxOwnership::Borrowed;
            let mut device: CUdevice = 0;
            if ctx.is_null() {
                let res = (driver.cu_device_get)(&mut device, 0);
                if res != CUDA_SUCCESS {
                    return Err(format!("cuDeviceGet failed for ordinal 0: code {}", res));
                }
                let res = (driver.cu_device_primary_ctx_retain)(&mut ctx, device);
                if res != CUDA_SUCCESS {
                    return Err(format!("cuDevicePrimaryCtxRetain failed: code {}", res));
                }
                let res = (driver.cu_ctx_set_current)(ctx);
                if res != CUDA_SUCCESS {
                    let _ = (driver.cu_device_primary_ctx_release)(device);
                    return Err(format!("cuCtxSetCurrent failed: code {}", res));
                }
                ownership = CtxOwnership::Primary;
            } else {
                // Join the caller's context on whatever device it lives on.
                let res = (driver.cu_ctx_get_device)(&mut device);
                if res != CUDA_SUCCESS {
                    return Err(format!("cuCtxGetDevice failed: code {}", res));
                }
            }

            let mut name_buf = [0u8; 256];
            let _ = (driver.cu_device_get_name)(name_buf.as_mut_ptr(), 256, device);
            let device_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .to_string();
            let sm_arch = Self::query_sm_arch(&driver, device)?;

            Ok(Self {
                driver,
                device,
                ctx,
                device_name,
                driver_version: version,
                sm_arch,
                ownership,
            })
        }
    }

    /// The PTX `.target` to emit for this device. The generated PTX uses ISA 8.x
    /// features only up to Hopper, so newer GPUs JIT forward from sm_90.
    pub fn ptx_target_sm(&self) -> u32 {
        self.sm_arch.min(90)
    }

    pub fn memset_d32_async(
        &self,
        ptr: u64,
        val: u32,
        count: usize,
        stream_ptr: u64,
    ) -> Result<(), String> {
        unsafe {
            let res = (self.driver.cu_memset_d32_async)(ptr, val, count, stream_ptr as CUstream);
            if res != CUDA_SUCCESS {
                return Err(format!("cuMemsetD32Async failed with code: {}", res));
            }
        }
        Ok(())
    }

    pub fn begin_capture_raw(&self, stream_ptr: u64) -> Result<(), String> {
        unsafe {
            let res = (self.driver.cu_stream_begin_capture)(
                stream_ptr as CUstream,
                cuda_driver::CU_STREAM_CAPTURE_MODE_GLOBAL,
            );
            if res != CUDA_SUCCESS {
                return Err(format!("cuStreamBeginCapture failed with code: {}", res));
            }
        }
        Ok(())
    }

    pub fn end_capture_raw(&self, stream_ptr: u64) -> Result<CudaGraphExec, String> {
        let mut graph: cuda_driver::CUgraph = std::ptr::null_mut();
        let mut exec: cuda_driver::CUgraphExec = std::ptr::null_mut();
        let mut err_node: cuda_driver::CUgraphNode = std::ptr::null_mut();
        unsafe {
            let res = (self.driver.cu_stream_end_capture)(stream_ptr as CUstream, &mut graph);
            if res != CUDA_SUCCESS {
                return Err(format!("cuStreamEndCapture failed with code: {}", res));
            }
            let res = (self.driver.cu_graph_instantiate)(
                &mut exec,
                graph,
                &mut err_node,
                std::ptr::null_mut(),
                0,
            );
            let _ = (self.driver.cu_graph_destroy)(graph);
            if res != CUDA_SUCCESS {
                return Err(format!("cuGraphInstantiate failed with code: {}", res));
            }
        }
        Ok(CudaGraphExec {
            driver: Arc::clone(&self.driver),
            exec,
        })
    }

    pub fn alloc(&self, bytes: usize) -> Result<GpuBuffer, String> {
        let mut dptr: CUdeviceptr = 0;
        unsafe {
            let res = (self.driver.cu_mem_alloc)(&mut dptr, bytes);
            if res != CUDA_SUCCESS {
                return Err(format!("cuMemAlloc failed with code: {}", res));
            }
        }
        Ok(GpuBuffer {
            driver: Arc::clone(&self.driver),
            dptr,
            bytes,
        })
    }

    pub fn create_stream(&self, non_blocking: bool) -> Result<GpuStream, String> {
        GpuStream::new(Arc::clone(&self.driver), non_blocking)
    }

    pub fn create_event(&self) -> Result<GpuEvent, String> {
        GpuEvent::new(Arc::clone(&self.driver))
    }

    pub fn get_topology(&self) -> Result<MultiGpuTopology, String> {
        MultiGpuTopology::discover(&self.driver)
    }

    pub fn load_ptx(&self, ptx_code: &str) -> Result<GpuModule, String> {
        let c_ptx = CString::new(ptx_code).map_err(|e| e.to_string())?;
        let mut module: CUmodule = std::ptr::null_mut();
        let mut error_log = vec![0u8; 4096];
        let mut options: [u32; 2] = [5, 6];
        let mut option_values: [*mut c_void; 2] = [
            error_log.as_mut_ptr() as *mut c_void,
            4096usize as *mut c_void,
        ];
        unsafe {
            let res = (self.driver.cu_module_load_data_ex)(
                &mut module,
                c_ptx.as_ptr() as *const c_void,
                2,
                options.as_mut_ptr(),
                option_values.as_mut_ptr(),
            );
            if res != CUDA_SUCCESS {
                let err_str = CStr::from_ptr(error_log.as_ptr() as *const c_char).to_string_lossy();
                return Err(format!(
                    "cuModuleLoadDataEx failed (code: {}): {}",
                    res, err_str
                ));
            }
        }
        Ok(GpuModule {
            handle: Arc::new(ModuleHandle {
                driver: Arc::clone(&self.driver),
                module,
            }),
        })
    }

    pub fn sync(&self) -> Result<(), String> {
        unsafe {
            let res = (self.driver.cu_ctx_sync)();
            if res != CUDA_SUCCESS {
                return Err(format!("cuCtxSynchronize failed with code: {}", res));
            }
        }
        Ok(())
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        unsafe {
            match self.ownership {
                CtxOwnership::Created => {
                    if !self.ctx.is_null() {
                        let _ = (self.driver.cu_ctx_destroy)(self.ctx);
                    }
                }
                CtxOwnership::Primary => {
                    let _ = (self.driver.cu_ctx_set_current)(std::ptr::null_mut());
                    let _ = (self.driver.cu_device_primary_ctx_release)(self.device);
                }
                CtxOwnership::Borrowed => {}
            }
        }
    }
}

struct ModuleHandle {
    driver: Arc<CudaDriver>,
    module: CUmodule,
}

impl Drop for ModuleHandle {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.driver.cu_module_unload)(self.module);
        }
    }
}

pub struct GpuModule {
    handle: Arc<ModuleHandle>,
}

impl GpuModule {
    pub fn get_kernel(&self, name: &str) -> Result<GpuKernel, String> {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let mut func: CUfunction = std::ptr::null_mut();
        unsafe {
            let res = (self.handle.driver.cu_module_get_function)(
                &mut func,
                self.handle.module,
                c_name.as_ptr() as *const u8,
            );
            if res != CUDA_SUCCESS {
                return Err(format!(
                    "Kernel function '{}' not found in module (code: {})",
                    name, res
                ));
            }
        }
        Ok(GpuKernel {
            driver: Arc::clone(&self.handle.driver),
            func,
            _module: Arc::clone(&self.handle),
        })
    }
}

pub struct GpuKernel {
    driver: Arc<CudaDriver>,
    pub func: CUfunction,
    /// Keeps the owning module loaded for as long as the kernel handle exists.
    _module: Arc<ModuleHandle>,
}

// CUDA driver CUfunction / CUmodule handles are safe to share across threads.
unsafe impl Send for GpuKernel {}
unsafe impl Sync for GpuKernel {}

// ModuleHandle wraps CUmodule + Arc<CudaDriver>; safe to drop from any thread.
unsafe impl Send for ModuleHandle {}
unsafe impl Sync for ModuleHandle {}

impl GpuKernel {
    pub unsafe fn launch(
        &self,
        grid_dim: (u32, u32, u32),
        block_dim: (u32, u32, u32),
        shared_mem_bytes: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.launch_on_stream(
            grid_dim,
            block_dim,
            shared_mem_bytes,
            std::ptr::null_mut(),
            args,
        )
    }

    pub unsafe fn launch_on_stream(
        &self,
        grid_dim: (u32, u32, u32),
        block_dim: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: CUstream,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let res = (self.driver.cu_launch_kernel)(
            self.func,
            grid_dim.0,
            grid_dim.1,
            grid_dim.2,
            block_dim.0,
            block_dim.1,
            block_dim.2,
            shared_mem_bytes,
            stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        if res != CUDA_SUCCESS {
            return Err(format!("cuLaunchKernel failed with code: {}", res));
        }
        Ok(())
    }
}

/// Cache key for compiled CUDA modules/kernels.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KernelCacheKey {
    pub op_kind: String,
    pub dtype: String,
    pub tile_config: String,
    pub target_sm: u32,
}

impl KernelCacheKey {
    pub fn new(
        op_kind: impl Into<String>,
        dtype: impl Into<String>,
        tile_config: impl Into<String>,
        target_sm: u32,
    ) -> Self {
        Self {
            op_kind: op_kind.into(),
            dtype: dtype.into(),
            tile_config: tile_config.into(),
            target_sm,
        }
    }
}

/// Thread-safe cache of compiled `GpuKernel` handles keyed by `(op_kind, dtype, tile_config, target_sm)`.
pub struct KernelCache {
    entries: RwLock<HashMap<KernelCacheKey, Arc<GpuKernel>>>,
}

impl Default for KernelCache {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelCache {
    pub fn new() -> Self {
        Self {
            entries: RwLock::new(HashMap::new()),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.read().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.entries.write() {
            guard.clear();
        }
    }

    /// Returns a cached `GpuKernel` if present, or emits PTX, loads the module, and caches it.
    pub fn get_or_compile<F>(
        &self,
        gpu: &GpuContext,
        key: KernelCacheKey,
        kernel_name: &str,
        emit_ptx: F,
    ) -> Result<Arc<GpuKernel>, String>
    where
        F: FnOnce() -> String,
    {
        if let Ok(guard) = self.entries.read() {
            if let Some(kernel) = guard.get(&key) {
                return Ok(Arc::clone(kernel));
            }
        }

        let ptx = emit_ptx();
        let module = gpu.load_ptx(&ptx)?;
        let kernel = Arc::new(module.get_kernel(kernel_name)?);

        if let Ok(mut guard) = self.entries.write() {
            let entry = guard.entry(key).or_insert_with(|| Arc::clone(&kernel));
            return Ok(Arc::clone(entry));
        }

        Ok(kernel)
    }
}
