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
    import triton  # type: ignore  # noqa: F401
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
    print("-" * 82)
    print(f"{'Workload':<28} | {'Tessera':>16} | {'PyTorch':>16} | {'Max Err':>10}")
    print("-" * 82)

    # 1. FP16 GEMM (512, 1024, 2048)
    for dim in (512, 1024, 2048):
        a = torch.randn(dim, dim, device=dev, dtype=torch.float16) * 0.1
        b = torch.randn(dim, dim, device=dev, dtype=torch.float16) * 0.1
        err = (tt.tessera_matmul(a, b) - torch.matmul(a, b)).abs().max().item()
        t_ts = bench(lambda: tt.tessera_matmul(a, b))
        t_pt = bench(lambda: torch.matmul(a, b))
        flops = 2.0 * (dim ** 3)
        print(
            f"{f'FP16 GEMM {dim}x{dim}':<28} | "
            f"{flops / t_ts / 1e12:>6.2f} TF ({t_ts*1e6:5.0f}us) | "
            f"{flops / t_pt / 1e12:>6.2f} TF ({t_pt*1e6:5.0f}us) | "
            f"{err:>10.5f}"
        )

    # 2. LLM Decode GEMV (1x4096x4096)
    ad = torch.randn(1, 4096, device=dev, dtype=torch.float16) * 0.05
    bd = torch.randn(4096, 4096, device=dev, dtype=torch.float16) * 0.05
    err_g = (tt.tessera_matmul(ad, bd) - torch.matmul(ad, bd)).abs().max().item()
    t_gd = bench(lambda: tt.tessera_matmul(ad, bd))
    t_gp = bench(lambda: torch.matmul(ad, bd))
    print(
        f"{'FP16 GEMV 1x4096x4096':<28} | "
        f"{t_gd * 1e6:>12.1f} us  | "
        f"{t_gp * 1e6:>12.1f} us  | "
        f"{err_g:>10.5f}"
    )

    # 3. Causal FlashAttention-2 (1, 8, 128, 64)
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
        f"{'Causal FA2 (1,8,128,64)':<28} | "
        f"{t_fa_ts * 1e6:>12.1f} us  | "
        f"{t_fa_pt * 1e6:>12.1f} us  | "
        f"{err_fa:>10.6f}"
    )
    print("-" * 82)


if __name__ == "__main__":
    main()
