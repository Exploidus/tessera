import os
import sys
from typing import Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "target", "release")))

try:
    import tessera as ts
except ImportError:
    ts = None


def is_tessera_available() -> bool:
    return ts is not None


def extract_cuda_ptr(tensor) -> int:
    """
    Extracts the raw CUDA device pointer from a PyTorch Tensor, DLPack capsule,
    or any object exposing __cuda_array_interface__ without copying memory.
    """
    if hasattr(tensor, "is_cuda") and not tensor.is_cuda:
        raise ValueError("Tensor must reside on a CUDA device for zero-copy Tessera execution")
    if hasattr(tensor, "is_contiguous") and not tensor.is_contiguous():
        raise ValueError("Tensor must be contiguous for zero-copy pointer dispatch")

    if ts is not None and hasattr(ts, "get_cuda_ptr"):
        return ts.get_cuda_ptr(tensor)
    if hasattr(tensor, "data_ptr"):
        return int(tensor.data_ptr())
    if hasattr(tensor, "__cuda_array_interface__"):
        return int(tensor.__cuda_array_interface__["data"][0])
    raise TypeError("Object does not expose a CUDA pointer via data_ptr() or __cuda_array_interface__")


def from_dlpack(ext_tensor):
    """Zero-copy import from an external DLPack-compatible tensor into PyTorch."""
    import torch
    return torch.from_dlpack(ext_tensor)


def to_dlpack(tensor):
    """Zero-copy export of a PyTorch tensor as a DLPack capsule."""
    import torch
    return torch.to_dlpack(tensor)


def tessera_matmul(
    a,
    b,
    out=None,
    activation: Optional[str] = None,
):
    """
    Zero-copy GPU Matrix Multiplication using Tessera's JIT PTX kernels.
    Supports fp32 tiled GEMM and fp16 Tensor Core MMA (with multi-warp tiling).
    """
    import torch

    if ts is None:
        raise RuntimeError("Tessera native extension is not built or not in PYTHONPATH")
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError(f"Expected 2D tensors, got {a.shape} and {b.shape}")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")

    m, k = a.shape
    _, n = b.shape
    a_c = a.contiguous()
    b_c = b.contiguous()

    use_tc = a_c.dtype == torch.float16 and b_c.dtype == torch.float16
    if out is None:
        out = torch.empty((m, n), dtype=torch.float32, device=a.device)

    ts.matmul_ptr(
        extract_cuda_ptr(a_c),
        extract_cuda_ptr(b_c),
        extract_cuda_ptr(out),
        int(m),
        int(n),
        int(k),
        use_tensor_cores=use_tc,
        activation=activation,
    )
    return out


def tessera_flash_attention(q, k, v, is_causal: bool = False):
    """
    Zero-copy FlashAttention-2 execution on PyTorch CUDA tensors (B, H, S, D).
    Supports head_dim 64, 128, 256 and arbitrary unaligned sequence lengths.
    """
    import torch

    if ts is None:
        raise RuntimeError("Tessera native extension is not built or not in PYTHONPATH")
    if q.dim() != 4:
        raise ValueError(f"Expected 4D tensor (batch, heads, seq_len, head_dim), got {q.shape}")

    batch_size, num_heads, seq_len, head_dim = q.shape
    q_c = q.contiguous().float()
    k_c = k.contiguous().float()
    v_c = v.contiguous().float()
    out = torch.empty_like(q_c)

    ts.flash_attention_ptr(
        extract_cuda_ptr(q_c),
        extract_cuda_ptr(k_c),
        extract_cuda_ptr(v_c),
        extract_cuda_ptr(out),
        int(batch_size),
        int(num_heads),
        int(seq_len),
        int(head_dim),
        is_causal=is_causal,
    )
    return out


def tessera_rmsnorm(x, weight, eps: float = 1e-5):
    """Zero-copy RMSNorm on PyTorch CUDA tensors."""
    import torch

    if ts is None:
        raise RuntimeError("Tessera native extension is not built or not in PYTHONPATH")

    orig_shape = x.shape
    hidden_dim = orig_shape[-1]
    num_rows = x.numel() // hidden_dim
    x_c = x.contiguous().float()
    w_c = weight.contiguous().float()
    out = torch.empty_like(x_c)

    ts.rmsnorm_ptr(
        extract_cuda_ptr(x_c),
        extract_cuda_ptr(w_c),
        extract_cuda_ptr(out),
        int(num_rows),
        int(hidden_dim),
        eps=eps,
    )
    return out.view(orig_shape)


def tessera_swiglu(x, gate):
    """Zero-copy SwiGLU activation on PyTorch CUDA tensors."""
    import torch

    if ts is None:
        raise RuntimeError("Tessera native extension is not built or not in PYTHONPATH")

    x_c = x.contiguous().float()
    g_c = gate.contiguous().float()
    out = torch.empty_like(x_c)
    ts.swiglu_ptr(
        extract_cuda_ptr(x_c),
        extract_cuda_ptr(g_c),
        extract_cuda_ptr(out),
        int(x_c.numel()),
    )
    return out


def tessera_backend(gm, example_inputs):
    """
    Tessera custom compilation backend for torch.compile (PyTorch Dynamo).
    Rewrites FX graph nodes for matmul and scaled_dot_product_attention to use
    Tessera's zero-copy CUDA pointer kernels when running on CUDA.
    """
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        raise RuntimeError("PyTorch is required to use tessera_backend")

    if ts is not None:
        for node in gm.graph.nodes:
            if node.op == "call_function":
                if node.target in (torch.mm, torch.matmul, torch.ops.aten.mm.default):
                    if all(
                        isinstance(a, torch.fx.Node) for a in node.args[:2]
                    ):
                        node.target = tessera_matmul
                elif node.target == F.scaled_dot_product_attention:
                    node.target = tessera_flash_attention

        gm.recompile()

    def compiled_forward(*args):
        return gm(*args)

    return compiled_forward


def register_torch_compiler():
    """
    Registers 'tessera' as a named backend in torch.compile:
    Example:
        torch.compile(model, backend='tessera')
    """
    try:
        import torch
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "register_backend"):
            torch._dynamo.register_backend(name="tessera", compiler_fn=tessera_backend)
            return True
    except Exception:
        pass
    return False


# Attempt automatic registration if PyTorch is loaded in environment
register_torch_compiler()
