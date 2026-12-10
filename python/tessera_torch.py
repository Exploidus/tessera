import os
import sys
from typing import Optional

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


def _torch_sync(*tensors) -> None:
    """
    Tessera launches on the CUDA context's default stream, not on PyTorch's current
    stream. Make sure everything PyTorch queued for these tensors has finished
    before the kernel reads them (the kernel call itself blocks until completion).
    """
    import torch
    seen = set()
    for t in tensors:
        if t is not None and t.is_cuda and t.device.index not in seen:
            seen.add(t.device.index)
            torch.cuda.current_stream(t.device).synchronize()


def _needs_grad(*tensors) -> bool:
    import torch
    return torch.is_grad_enabled() and any(getattr(t, "requires_grad", False) for t in tensors)


def _matmul_supported(a, b) -> bool:
    import torch
    if ts is None or not (a.is_cuda and b.is_cuda):
        return False
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0]:
        return False
    if a.dtype != b.dtype or a.dtype not in (torch.float32, torch.float16):
        return False
    if a.device != b.device or _needs_grad(a, b):  # Tessera kernels have no backward
        return False
    if a.dtype == torch.float16:
        m, k = a.shape
        n = b.shape[1]
        if m % 16 or n % 16 or k % 16:  # tensor-core kernel has no edge handling
            return False
    return True


def tessera_matmul(
    a,
    b,
    out=None,
    activation: Optional[str] = None,
):
    """
    GPU matrix multiplication using Tessera's JIT PTX kernels.
    fp32 -> tiled CUDA-core GEMM, fp16 (16-aligned shapes) -> tensor-core MMA.
    Falls back to ``torch.matmul`` for anything the kernels do not support
    (other dtypes, unaligned fp16 shapes, batched inputs, autograd).
    """
    import torch

    if not _matmul_supported(a, b) or (out is not None and (out.dtype != torch.float32 or not out.is_contiguous())):
        res = torch.matmul(a, b) if out is None else torch.matmul(a, b, out=out)
        if activation and activation.lower() != "none":
            act = {"relu": torch.relu, "sigmoid": torch.sigmoid, "swish": torch.nn.functional.silu,
                   "silu": torch.nn.functional.silu, "gelu": lambda x: x * torch.sigmoid(1.702 * x)}
            if activation.lower() not in act:
                raise ValueError(f"unknown activation '{activation}'")
            res = act[activation.lower()](res)
        return res

    m, k = a.shape
    _, n = b.shape
    a_c = a.contiguous()
    b_c = b.contiguous()
    use_tc = a_c.dtype == torch.float16
    result = out if out is not None else torch.empty((m, n), dtype=torch.float32, device=a.device)

    _torch_sync(a_c, b_c, result)
    ts.matmul_ptr(
        extract_cuda_ptr(a_c),
        extract_cuda_ptr(b_c),
        extract_cuda_ptr(result),
        int(m),
        int(n),
        int(k),
        use_tensor_cores=use_tc,
        activation=activation,
    )
    if out is None and use_tc:
        return result.to(a.dtype)  # keep torch.matmul's dtype contract
    return result


def tessera_flash_attention(q, k, v, is_causal: bool = False):
    """
    Row-wise online-softmax attention on PyTorch CUDA tensors (B, H, S, D).
    Computation is fp32; the result is cast back to ``q.dtype``.
    """
    if ts is None:
        raise RuntimeError("Tessera native extension is not built or not in PYTHONPATH")
    if q.dim() != 4:
        raise ValueError(f"Expected 4D tensor (batch, heads, seq_len, head_dim), got {q.shape}")
    if not (q.shape == k.shape == v.shape):
        raise ValueError("q, k and v must have identical shapes (grouped-query attention is not supported)")

    import torch
    batch_size, num_heads, seq_len, head_dim = q.shape
    q_c = q.contiguous().float()
    k_c = k.contiguous().float()
    v_c = v.contiguous().float()
    out = torch.empty_like(q_c)

    _torch_sync(q_c, k_c, v_c, out)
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
    return out.to(q.dtype)


def tessera_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
    """Drop-in for ``F.scaled_dot_product_attention`` with fallback for unsupported cases."""
    import torch.nn.functional as F

    supported = (
        ts is not None
        and attn_mask is None
        and not dropout_p
        and scale is None
        and not kwargs
        and q.is_cuda
        and q.dim() == 4
        and q.shape == k.shape == v.shape
        and not _needs_grad(q, k, v)
    )
    if not supported:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs
        )
    return tessera_flash_attention(q, k, v, is_causal=bool(is_causal))


def tessera_rmsnorm(x, weight, eps: float = 1e-5):
    """RMSNorm on PyTorch CUDA tensors (fp32 compute, result cast back to x.dtype)."""
    if ts is None:
        raise RuntimeError("Tessera native extension is not built or not in PYTHONPATH")

    import torch
    orig_shape = x.shape
    hidden_dim = orig_shape[-1]
    num_rows = x.numel() // hidden_dim
    x_c = x.contiguous().float()
    w_c = weight.contiguous().float()
    out = torch.empty_like(x_c)

    _torch_sync(x_c, w_c, out)
    ts.rmsnorm_ptr(
        extract_cuda_ptr(x_c),
        extract_cuda_ptr(w_c),
        extract_cuda_ptr(out),
        int(num_rows),
        int(hidden_dim),
        eps=eps,
    )
    return out.view(orig_shape).to(x.dtype)


def tessera_swiglu(x, gate):
    """SwiGLU activation (fp32 compute, result cast back to x.dtype)."""
    if ts is None:
        raise RuntimeError("Tessera native extension is not built or not in PYTHONPATH")

    import torch
    x_c = x.contiguous().float()
    g_c = gate.contiguous().float()
    out = torch.empty_like(x_c)
    _torch_sync(x_c, g_c, out)
    ts.swiglu_ptr(
        extract_cuda_ptr(x_c),
        extract_cuda_ptr(g_c),
        extract_cuda_ptr(out),
        int(x_c.numel()),
    )
    return out.to(x.dtype)


def tessera_backend(gm, example_inputs):
    """
    Tessera custom compilation backend for torch.compile (PyTorch Dynamo).
    Rewrites FX matmul / scaled_dot_product_attention nodes to Tessera kernels.
    The replacement wrappers fall back to the original PyTorch ops for anything
    Tessera does not support, so a rewritten graph never fails where the original ran.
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
                    if all(isinstance(a, torch.fx.Node) for a in node.args[:2]):
                        node.target = tessera_matmul
                elif node.target == F.scaled_dot_product_attention:
                    node.target = tessera_sdpa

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
