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


def _current_cuda_stream_ptr(tensor) -> int:
    """Returns PyTorch's current CUDA stream pointer for the tensor's device."""
    import torch
    return int(torch.cuda.current_stream(tensor.device).cuda_stream)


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

    stream_ptr = _current_cuda_stream_ptr(a_c)
    ts.matmul_ptr(
        extract_cuda_ptr(a_c),
        extract_cuda_ptr(b_c),
        extract_cuda_ptr(result),
        int(m),
        int(n),
        int(k),
        use_tensor_cores=use_tc,
        activation=activation,
        stream_ptr=stream_ptr,
    )
    if out is None and use_tc:
        return result.to(a.dtype)  # keep torch.matmul's dtype contract
    return result


def pack_w4a16(w_f16, group_size: int = 128):
    """Quantize and pack `w_f16` [K, N] into `(bq_int32[K//8, N], scales_f16[K//group_size, N])`."""
    import torch

    k, n = w_f16.shape
    assert k % group_size == 0 and group_size % 8 == 0
    w_grp = w_f16.float().view(k // group_size, group_size, n)
    max_abs = w_grp.abs().amax(dim=1).clamp(min=1e-6)
    scales = (max_abs / 7.0).half()
    q = torch.clamp(torch.round(w_grp / scales.float().unsqueeze(1)) + 8.0, 0.0, 15.0).to(torch.int32)
    q = q.view(k // 8, 8, n)
    bq = torch.zeros((k // 8, n), device=w_f16.device, dtype=torch.int32)
    for i in range(8):
        bq |= q[:, i, :] << (4 * i)
    return bq.contiguous(), scales.contiguous()


def tessera_matmul_w4a16(a, bq, scales, group_size: int = 128):
    """W4A16 (INT4 weight-only) decode GEMV: `a` [M, K] f16, `bq` [K//8, N] i32, `scales` [K//gs, N] f16."""
    import torch

    m, k = a.shape
    _, n = bq.shape
    a_c = a.contiguous()
    if a_c.dtype != torch.float16:
        a_c = a_c.half()
    out = torch.empty((m, n), device=a.device, dtype=torch.float32)
    ts.matmul_w4a16_ptr(
        extract_cuda_ptr(a_c),
        extract_cuda_ptr(bq),
        extract_cuda_ptr(scales),
        extract_cuda_ptr(out),
        int(m),
        int(n),
        int(k),
        group_size=int(group_size),
        stream_ptr=_current_cuda_stream_ptr(a_c),
    )
    return out.half()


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
    use_tc = q.dtype == torch.float16 and head_dim <= 128
    q_c = q.contiguous() if use_tc else q.contiguous().float()
    k_c = k.contiguous() if use_tc else k.contiguous().float()
    v_c = v.contiguous() if use_tc else v.contiguous().float()
    out = torch.empty((batch_size, num_heads, seq_len, head_dim), device=q.device, dtype=torch.float32)

    stream_ptr = _current_cuda_stream_ptr(q_c)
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
        stream_ptr=stream_ptr,
        use_tensor_cores=use_tc,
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

    stream_ptr = _current_cuda_stream_ptr(x_c)
    ts.rmsnorm_ptr(
        extract_cuda_ptr(x_c),
        extract_cuda_ptr(w_c),
        extract_cuda_ptr(out),
        int(num_rows),
        int(hidden_dim),
        eps=eps,
        stream_ptr=stream_ptr,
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
    stream_ptr = _current_cuda_stream_ptr(x_c)
    ts.swiglu_ptr(
        extract_cuda_ptr(x_c),
        extract_cuda_ptr(g_c),
        extract_cuda_ptr(out),
        int(x_c.numel()),
        stream_ptr=stream_ptr,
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


def tessera_residual_rmsnorm(x, residual, weight, out=None, eps: float = 1e-5):
    """Fused in-place `x += residual` + `RMSNorm(x) * weight` on FP32 CUDA tensors."""
    import torch
    x_c = x.contiguous()
    res_c = residual.contiguous()
    w_c = weight.contiguous()
    orig_shape = x_c.shape
    hidden = orig_shape[-1]
    num_rows = x_c.numel() // hidden
    result = out if out is not None else torch.empty_like(x_c)
    ts.residual_rmsnorm_ptr(
        extract_cuda_ptr(x_c),
        extract_cuda_ptr(res_c),
        extract_cuda_ptr(w_c),
        extract_cuda_ptr(result),
        int(num_rows),
        int(hidden),
        float(eps),
        _current_cuda_stream_ptr(x_c),
    )
    return result


def tessera_rope_neox(x, pos: int, theta: float = 10000.0):
    """In-place NeoX-style RoPE on FP32 CUDA tensor `(num_heads, head_dim)`."""
    x_c = x.contiguous()
    head_dim = x_c.shape[-1]
    num_heads = x_c.numel() // head_dim
    ts.rope_neox_ptr(
        extract_cuda_ptr(x_c),
        int(num_heads),
        int(head_dim),
        int(pos),
        float(theta),
        _current_cuda_stream_ptr(x_c),
    )
    return x_c


class TesseraCudaGraph:
    """Wraps `tessera.CudaGraph` for zero-overhead CUDA Graph capture & replay on PyTorch streams."""

    def __init__(self):
        self._graph = ts.CudaGraph()

    def capture(self, fn, stream=None):
        import torch
        s = stream or torch.cuda.current_stream()
        sptr = int(s.cuda_stream)
        self._graph.begin_capture(sptr)
        try:
            fn()
        finally:
            self._graph.end_capture(sptr)
        return self

    def launch(self, stream=None):
        import torch
        s = stream or torch.cuda.current_stream()
        self._graph.launch(int(s.cuda_stream))


def tessera_fused_epilogue(x, bias=None, residual=None, activation: Optional[str] = None, out=None):
    """Fused FP32 epilogue: `out = act(x + bias) + residual`."""
    import torch

    x_c = x.contiguous().float()
    orig_shape = x_c.shape
    n = orig_shape[-1]
    m = x_c.numel() // n
    b_c = bias.contiguous().float() if bias is not None else None
    r_c = residual.contiguous().float() if residual is not None else None
    result = out if out is not None else torch.empty_like(x_c)
    ts.epilogue_bias_act_res_ptr(
        extract_cuda_ptr(x_c),
        extract_cuda_ptr(b_c) if b_c is not None else 0,
        extract_cuda_ptr(r_c) if r_c is not None else 0,
        extract_cuda_ptr(result),
        int(m),
        int(n),
        activation=activation,
        stream_ptr=_current_cuda_stream_ptr(x_c),
    )
    if out is None and x.dtype != torch.float32:
        return result.view(orig_shape).to(x.dtype)
    return result.view(orig_shape)


class TesseraW4A16Linear:
    """Drop-in replacement for `torch.nn.Linear` using packed INT4 weights + FP16 activations."""

    @staticmethod
    def from_linear(linear, group_size: int = 128):
        import torch
        import torch.nn as nn

        class _W4A16Linear(nn.Module):
            def __init__(self, in_f: int, out_f: int, bq, scales, bias, gs: int):
                super().__init__()
                self.in_features = in_f
                self.out_features = out_f
                self.group_size = gs
                self.register_buffer("bq", bq)
                self.register_buffer("scales", scales)
                if bias is not None:
                    self.register_buffer("bias", bias.detach().clone())
                else:
                    self.bias = None

            def forward(self, x):
                orig_shape = x.shape
                orig_dtype = x.dtype
                x2d = x.reshape(-1, self.in_features)
                out = tessera_matmul_w4a16(x2d, self.bq, self.scales, group_size=self.group_size)
                if self.bias is not None:
                    out = out + self.bias.to(out.dtype)
                if out.dtype != orig_dtype:
                    out = out.to(orig_dtype)
                return out.reshape(*orig_shape[:-1], self.out_features)

        w_t = linear.weight.detach().t().half().contiguous()
        bq, scales = pack_w4a16(w_t, group_size=group_size)
        return _W4A16Linear(
            linear.in_features,
            linear.out_features,
            bq,
            scales,
            linear.bias,
            group_size,
        )


def optimize_model(model, group_size: int = 128, min_features: int = 512):
    """
    Recursively replaces eligible CUDA `nn.Linear` layers in `model` with W4A16
    quantized Tessera layers (`TesseraW4A16Linear`), cutting VRAM ~3.5-4x and
    accelerating decode GEMV.
    """
    import torch.nn as nn

    if ts is None:
        raise RuntimeError("Tessera native extension is not built or not in PYTHONPATH")

    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            if (
                child.weight.is_cuda
                and child.in_features >= min_features
                and child.in_features % group_size == 0
                and child.out_features % 8 == 0
            ):
                setattr(model, name, TesseraW4A16Linear.from_linear(child, group_size=group_size))
        else:
            optimize_model(child, group_size=group_size, min_features=min_features)
    return model


# Attempt automatic registration if PyTorch is loaded in environment
register_torch_compiler()
