# Tessera

Tile-based GPU compute engine and JIT compiler written in Rust.

Tessera compiles 2D/3D tile operations directly to bare-metal GPU targets (NVIDIA PTX, Vulkan SPIR-V, and Apple Metal MSL). It handles threadblock tiling, shared-memory bank swizzling, Tensor Core (WMMA) execution, hardware autotuning, asynchronous multi-stream scheduling, arbitrary dynamic matrix shape bounding, and multi-GPU collective communication without the proprietary CUDA toolkit dependency.

## Structure

- `crates/tessera-ir`: Tensor tile IR, swizzling layouts, horizontal/vertical kernel fusion (`FusionEngine`), and operator definitions (GEMM, RMSNorm, SwiGLU, FlashAttention-2, FP8/INT4).
- `crates/tessera-backend-ptx`: Bare-metal PTX assembly generator with 3-stage `cp.async` multi-warp Tensor Core GEMM (FP16/BF16, bias+residual epilogues), `mma.sync` FlashAttention-2 (GQA + Paged KV-Cache), coalesced `M<=8` GEMV decode, and Ada/Hopper FP8/INT4 Tensor Core emitters.
- `crates/tessera-backend-spirv`: Vulkan compute shader and SPIR-V bytecode generator (tested live via `ash` + `naga`).
- `crates/tessera-backend-metal`: Apple Silicon Metal Shading Language (MSL) code generator.
- `crates/tessera-runtime`: Dynamic driver loader (`nvcuda.dll` / `libcuda.so`), JIT engine, thread-safe `KernelCache`, async streams, multi-GPU collectives, and hardware autotuner.
- `crates/tessera-py`: Python C-extension bindings via PyO3 (singleton runtime + zero-sync CUDA stream interop).
- `crates/tessera`: Native CLI runner (`tessera-gpu`), Safetensors/GGUF weight loader, benchmark suites (`eval_suite`, `wmma_bench`, `llm_bench`), and Pure-Rust Qwen2.5 runner (`qwen2_chat`).
- `python/tessera_torch.py`: PyTorch Dynamo compilation backend integration.

## Python Example

```python
import tessera as ts
import numpy as np

# Hardware query & multi-GPU topology
print(ts.device_info())
print(ts.multi_gpu_topology())

# Arbitrary odd matrix shapes: 17x35 @ 35x99 (zero padding & boundary predication)
a = np.random.randn(17, 35).astype(np.float32)
b = np.random.randn(35, 99).astype(np.float32)
c = ts.matmul_arbitrary(a.flatten().tolist(), b.flatten().tolist(), 17, 99, 35)

# Tensor Core GEMM: 1024x1024
bench = ts.bench_tensor_core(1024, 1024, 1024, 50)
print(f"Tensor Core Throughput: {bench['tflops']:.2f} TFLOPS")

# Async non-blocking streams & event timing
async_res = ts.test_async_streams()
print(f"Async transfers & execution: {async_res['elapsed_ms']:.3f} ms")

# Collective All-Reduce across ranks
rank_data = [[1.0, 2.0], [3.0, 4.0]]
reduced = ts.collective_all_reduce(rank_data)
```

## Building & Running

Requirements: Rust toolchain (1.80+) and an NVIDIA driver (any recent driver with `nvcuda.dll` or `libcuda.so`). CUDA Toolkit / NVCC is not required.

```bash
# Build entire workspace
cargo build --workspace --release

# Run native GEMM test
cargo run -p tessera-gpu --release

# Run Tensor Core WMMA benchmark
cargo run --bin wmma_bench --release

# Run multi-scale evaluation suite
cargo run --bin eval_suite --release

# Run Pure-Rust Qwen2.5-0.5B-Instruct chat (requires models/Qwen2.5-0.5B-Instruct/)
cargo run --bin qwen2_chat --release -- "Explain what a GPU is in one short sentence."

# Run all unit + real GPU tests (CUDA + Vulkan)
TESSERA_REQUIRE_GPU=1 cargo test --workspace --release
```

## Performance

Tested on NVIDIA GeForce RTX 3060 (12GB GDDR6, `sm_86`) and RTX 4060 (`sm_89` for FP8):

| Operation | Implementation | Dimensions | Latency | Throughput | Accuracy |
|---|---|---|---|---|---|
| GEMM | CUDA Cores (FP32) | 1024x1024 | 3.37 ms | 0.64 TFLOPS | Verified |
| GEMM | 3-Stage `cp.async` Tensor Core (FP16) | 1024x1024 | 102.3 us | 21.00 TFLOPS | Max diff 5.2e-4 |
| GEMM | 3-Stage `cp.async` Tensor Core (BF16) | 1024x1024 | 102.0 us | 21.05 TFLOPS | Max diff 1.2e-4 |
| GEMM (Decode) | Coalesced 4x-unrolled GEMV (FP16) | 1x4096x4096 | 277.6 us (PyTorch) | Memory-bound | Max diff 2.4e-4 |
| FlashAttention-2 | `mma.sync` Tensor Core + GQA / Paged KV | 1x4x24x64 / 32x256x64 | 2.17 ms | GQA + Causal | Verified |
| GEMM (Fused) | Horizontal + Vertical ReLU Batch | 3x32x32 | Single Launch | Batched `%ctaid.z` | Max diff < 1e-4 |
| GEMM (INT4 / FP8) | `mma.sync` `m16n8k32` (`s4` / `e4m3`) | 16x8x32 | Native Tensor Core | `sm_86` / `sm_89` | Exact / < 1e-2 |
| Qwen2.5-0.5B | Pure-Rust BF16 + BPE + KV-Cache | 24L, 896h, 151k vocab | ~7.1 ms/tok | ~130-140 tok/s | Coherent output |
| Vulkan Compute | GLSL -> SPIR-V (`naga` + `ash`) | 32x32x32 + ReLU | Live Vulkan 1.4 | RTX 3060 / 4060 | Max diff < 1e-4 |

## License

Dual-licensed under GNU Affero General Public License v3.0 (AGPL-3.0-or-later) and Commercial Proprietary terms. See [LICENSE](LICENSE) for details. Commercial licensing inquiries: `rahadbhuiya2021@gmail.com`.


## Status & known limitations

- **NVIDIA PTX (`sm_80` / `sm_86` / `sm_89`):** All core compute, 3-stage `cp.async` FP16/BF16, `mma.sync` FlashAttention-2 (GQA + Paged KV), Ada FP8, INT4, and PyTorch stream interop tests are verified on RTX 3060 and RTX 4060 hardware.
- **Vulkan & Metal:** Basic Vulkan compute GEMM runs live via `ash` + `naga` (`tests/vulkan_gpu.rs`), while full LLM/attention parity on Vulkan and live `metal-rs` execution on Apple Silicon are still in progress.
- **Hopper (`sm_90`) & Multi-GPU:** Hopper TMA/WGMMA and multi-node/NVLink collectives are not yet hardware-validated; current collectives are host-side reference implementations.
- **GPU tests** skip silently without a GPU; set `TESSERA_REQUIRE_GPU=1` to make a missing device fail the run.
