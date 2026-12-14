"""
Reproducible hardware benchmark comparing Tessera against PyTorch (cuBLAS / SDPA)
and optionally Triton (if installed) on CUDA GPUs.

Run:
    python examples/bench_pytorch_vs_tessera.py
"""
import os
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
import tessera_torch as tt  # noqa: E402

try:
    import importlib.util

    # On Windows with user-site triton-windows, set CUDA_PATH before importing triton
    # so its cached find_cuda() sees the bundled CUDA headers and libs.
    if os.name == "nt" and "CUDA_PATH" not in os.environ and "CUDA_HOME" not in os.environ:
        _spec = importlib.util.find_spec("triton")
        if _spec and _spec.submodule_search_locations:
            _bundled = os.path.join(_spec.submodule_search_locations[0], "backends", "nvidia")
            if os.path.isdir(_bundled):
                os.environ["CUDA_PATH"] = _bundled

    import triton
    import triton.language as tl

    @triton.jit
    def _triton_gemm_kernel(
        a_ptr, b_ptr, c_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (k + offs_k[None, :] < K), other=0.0)
            b = tl.load(b_ptrs, mask=(k + offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
            acc += tl.dot(a, b)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

    def triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        M, K = a.shape
        _, N = b.shape
        c = torch.empty((M, N), device=a.device, dtype=torch.float16)
        grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
        _triton_gemm_kernel[grid](
            a, b, c, M, N, K,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
            BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, num_warps=4, num_stages=3,
        )
        return c

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def bench(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for bench_pytorch_vs_tessera.py")
    if not tt.is_tessera_available():
        raise RuntimeError("tessera native extension not built; run `cargo build -p tessera-py --release`")

    dev = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | Triton: {HAS_TRITON}")
    sep = "-" * (101 if HAS_TRITON else 82)
    print(sep)
    if HAS_TRITON:
        print(f"{'Workload':<28} | {'Tessera':>16} | {'PyTorch':>16} | {'Triton':>16} | {'Max Err':>10}")
    else:
        print(f"{'Workload':<28} | {'Tessera':>16} | {'PyTorch':>16} | {'Max Err':>10}")
    print(sep)

    # 1. FP16 GEMM (512, 1024, 2048)
    for dim in (512, 1024, 2048):
        a = torch.randn(dim, dim, device=dev, dtype=torch.float16) * 0.1
        b = torch.randn(dim, dim, device=dev, dtype=torch.float16) * 0.1
        err = (tt.tessera_matmul(a, b) - torch.matmul(a, b)).abs().max().item()
        t_ts = bench(lambda: tt.tessera_matmul(a, b))
        t_pt = bench(lambda: torch.matmul(a, b))
        flops = 2.0 * (dim ** 3)
        if HAS_TRITON:
            t_tr = bench(lambda: triton_matmul(a, b))
            tr_col = f" | {flops / t_tr / 1e12:>6.2f} TF ({t_tr*1e6:5.0f}us)"
        else:
            tr_col = ""
        print(
            f"{f'FP16 GEMM {dim}x{dim}':<28} | "
            f"{flops / t_ts / 1e12:>6.2f} TF ({t_ts*1e6:5.0f}us) | "
            f"{flops / t_pt / 1e12:>6.2f} TF ({t_pt*1e6:5.0f}us)"
            f"{tr_col} | {err:>10.5f}"
        )

    # 2. LLM Decode GEMV (1x4096x4096)
    ad = torch.randn(1, 4096, device=dev, dtype=torch.float16) * 0.05
    bd = torch.randn(4096, 4096, device=dev, dtype=torch.float16) * 0.05
    err_g = (tt.tessera_matmul(ad, bd) - torch.matmul(ad, bd)).abs().max().item()
    t_gd = bench(lambda: tt.tessera_matmul(ad, bd))
    t_gp = bench(lambda: torch.matmul(ad, bd))
    tr_na = f" | {'N/A':>16}" if HAS_TRITON else ""
    print(
        f"{'FP16 GEMV 1x4096x4096':<28} | "
        f"{t_gd * 1e6:>12.1f} us  | "
        f"{t_gp * 1e6:>12.1f} us "
        f"{tr_na} | {err_g:>10.5f}"
    )

    bq, scales = tt.pack_w4a16(bd, group_size=128)
    t_w4 = bench(lambda: tt.tessera_matmul_w4a16(ad, bq, scales, group_size=128))
    w4_out = tt.tessera_matmul_w4a16(ad, bq, scales, group_size=128)
    err_w4 = (w4_out - torch.matmul(ad, bd)).abs().max().item()
    print(
        f"{'W4A16 GEMV 1x4096x4096':<28} | "
        f"{t_w4 * 1e6:>12.1f} us  | "
        f"{t_gp * 1e6:>12.1f} us "
        f"{tr_na} | {err_w4:>10.5f}"
    )

    # 3. Causal FlashAttention-2 (FP16 Tensor Core & FP32)
    for seq_len in (128, 512):
        q16 = torch.randn(1, 8, seq_len, 64, device=dev, dtype=torch.float16) * 0.2
        k16 = torch.randn(1, 8, seq_len, 64, device=dev, dtype=torch.float16) * 0.2
        v16 = torch.randn(1, 8, seq_len, 64, device=dev, dtype=torch.float16) * 0.2
        err_fa16 = (
            tt.tessera_flash_attention(q16, k16, v16, is_causal=True)
            - F.scaled_dot_product_attention(q16, k16, v16, is_causal=True)
        ).abs().max().item()
        t_fa16_ts = bench(lambda: tt.tessera_flash_attention(q16, k16, v16, is_causal=True))
        t_fa16_pt = bench(lambda: F.scaled_dot_product_attention(q16, k16, v16, is_causal=True))
        print(
            f"{f'FP16 FA2 (1,8,{seq_len},64)':<28} | "
            f"{t_fa16_ts * 1e6:>12.1f} us  | "
            f"{t_fa16_pt * 1e6:>12.1f} us "
            f"{tr_na} | {err_fa16:>10.6f}"
        )

    q = torch.randn(1, 8, 128, 64, device=dev, dtype=torch.float32) * 0.2
    k = torch.randn(1, 8, 128, 64, device=dev, dtype=torch.float32) * 0.2
    v = torch.randn(1, 8, 128, 64, device=dev, dtype=torch.float32) * 0.2
    err_fa = (
        tt.tessera_flash_attention(q, k, v, is_causal=True)
        - F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ).abs().max().item()
    t_fa_ts = bench(lambda: tt.tessera_flash_attention(q, k, v, is_causal=True))
    t_fa_pt = bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))
    print(
        f"{'FP32 Causal FA2 (1,8,128,64)':<28} | "
        f"{t_fa_ts * 1e6:>12.1f} us  | "
        f"{t_fa_pt * 1e6:>12.1f} us "
        f"{tr_na} | {err_fa:>10.6f}"
    )

    # 4. Skinny GEMM (Split-K SM Occupancy: 128x4096x4096)
    a_sk = torch.randn(128, 4096, device=dev, dtype=torch.float16) * 0.05
    b_sk = torch.randn(4096, 4096, device=dev, dtype=torch.float16) * 0.05
    err_sk = (tt.tessera_matmul(a_sk, b_sk) - torch.matmul(a_sk, b_sk)).abs().max().item()
    t_sk_ts = bench(lambda: tt.tessera_matmul(a_sk, b_sk))
    t_sk_pt = bench(lambda: torch.matmul(a_sk, b_sk))
    flops_sk = 2.0 * 128 * 4096 * 4096
    print(
        f"{'Split-K GEMM 128x4096x4096':<28} | "
        f"{flops_sk / t_sk_ts / 1e12:>6.2f} TF ({t_sk_ts*1e6:5.0f}us) | "
        f"{flops_sk / t_sk_pt / 1e12:>6.2f} TF ({t_sk_pt*1e6:5.0f}us)"
        f"{tr_na} | {err_sk:>10.5f}"
    )

    # 5. Fused Residual+RMSNorm + RoPE + QKV with CudaGraphExec vs PyTorch eager
    hidden = 2048
    x_ts = torch.randn(1, hidden, device=dev, dtype=torch.float32) * 0.1
    res_ts = torch.randn(1, hidden, device=dev, dtype=torch.float32) * 0.1
    w_rm = torch.ones(hidden, device=dev, dtype=torch.float32)
    norm_out = torch.empty_like(x_ts)
    qkv_w = torch.randn(hidden, 3 * hidden, device=dev, dtype=torch.float16) * 0.05
    qkv_out = torch.empty((1, 3 * hidden), device=dev, dtype=torch.float32)
    q_rope = torch.randn(16, 128, device=dev, dtype=torch.float32) * 0.1

    def tessera_fused_step():
        tt.tessera_residual_rmsnorm(x_ts, res_ts, w_rm, out=norm_out, eps=1e-5)
        tt.tessera_matmul(norm_out.to(torch.float16), qkv_w, out=qkv_out)
        tt.tessera_rope_neox(q_rope, pos=42, theta=1_000_000.0)

    # Warmup once before CUDA Graph capture so JIT kernels are cached
    tessera_fused_step()
    torch.cuda.synchronize()
    graph = tt.TesseraCudaGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        graph.capture(tessera_fused_step, stream=s)
    torch.cuda.synchronize()

    def pytorch_eager_step():
        x_sum = x_ts + res_ts
        inv_rms = torch.rsqrt(x_sum.pow(2).mean(-1, keepdim=True) + 1e-5)
        n_pt = x_sum * inv_rms * w_rm
        _ = torch.matmul(n_pt.to(torch.float16), qkv_w)
        half = q_rope.shape[-1] // 2
        idx = torch.arange(half, device=dev, dtype=torch.float32)
        freqs = 42.0 * (1_000_000.0 ** (-2.0 * idx / q_rope.shape[-1]))
        c, sn = freqs.cos(), freqs.sin()
        x0, x1 = q_rope[:, :half], q_rope[:, half:]
        _ = torch.cat([x0 * c - x1 * sn, x1 * c + x0 * sn], dim=-1)

    t_graph = bench(lambda: graph.launch(stream=s))
    t_eager = bench(pytorch_eager_step)
    print(
        f"{'Fused+CudaGraph Layer Step':<28} | "
        f"{t_graph * 1e6:>12.1f} us  | "
        f"{t_eager * 1e6:>12.1f} us "
        f"{tr_na} | {'N/A':>10}"
    )
    print(sep)


if __name__ == "__main__":
    main()
