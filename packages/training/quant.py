"""Exact vectorized GGML dequantization (F32/F16/Q4_K/Q6_K) and QuantizedLoRALinear autograd."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# GGML type IDs matching GGUF v3 specification
GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_K = 12
GGML_Q6_K = 14

QK_K = 256


def _dequantize_q4_k_torch(raw_u8: torch.Tensor, out_features: int, in_features: int, dtype: torch.dtype) -> torch.Tensor:
    """Vectorized Q4_K dequantizer matching llama.cpp / gguf.quants (zero Python loops).

    Block layout (144 bytes per 256 elements):
      [0:2]   d (fp16)
      [2:4]   dmin (fp16)
      [4:16]  scales (12 bytes packing eight 6-bit scales & eight 6-bit mins)
      [16:144] qs (128 bytes packing 256 4-bit unsigned nibbles)
    """
    n_blocks = (out_features * in_features) // QK_K
    blocks = raw_u8.view(n_blocks, 144)

    d = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)  # (N, 1)
    dmin = blocks[:, 2:4].contiguous().view(torch.float16).to(torch.float32)  # (N, 1)
    sc = blocks[:, 4:16].to(torch.int32)  # (N, 12)

    # Unpack eight 6-bit scales & mins per ggml get_scale_min_k4
    j0 = sc[:, 0:4] & 63
    m0 = sc[:, 4:8] & 63
    j1 = (sc[:, 8:12] & 0x0F) | ((sc[:, 0:4] >> 6) << 4)
    m1 = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    scales = torch.cat([j0, j1], dim=1).to(torch.float32)  # (N, 8)
    mins = torch.cat([m0, m1], dim=1).to(torch.float32)  # (N, 8)

    d_sc = (d * scales).unsqueeze(-1)  # (N, 8, 1)
    d_min = (dmin * mins).unsqueeze(-1)  # (N, 8, 1)

    # qs: 4 chunks of 32 bytes -> each byte yields low nibble (first 32 elems) & high nibble (next 32 elems)
    qs = blocks[:, 16:144].view(n_blocks, 4, 32)
    q_lo = (qs & 0x0F).to(torch.float32)
    q_hi = (qs >> 4).to(torch.float32)
    q = torch.stack([q_lo, q_hi], dim=2).view(n_blocks, 8, 32)  # (N, 8, 32)

    out = (d_sc * q - d_min).reshape(out_features, in_features)
    return out.to(dtype)


def _dequantize_q6_k_torch(raw_u8: torch.Tensor, out_features: int, in_features: int, dtype: torch.dtype) -> torch.Tensor:
    """Vectorized Q6_K dequantizer matching llama.cpp / gguf.quants (zero Python loops).

    Block layout (210 bytes per 256 elements):
      [0:128]   ql (128 bytes, lower 4 bits)
      [128:192] qh (64 bytes, upper 2 bits)
      [192:208] scales (16 int8)
      [208:210] d (fp16)
    """
    n_blocks = (out_features * in_features) // QK_K
    blocks = raw_u8.view(n_blocks, 210)

    ql = blocks[:, 0:128].view(n_blocks, 2, 64)
    qh = blocks[:, 128:192].view(n_blocks, 2, 32)
    scales = blocks[:, 192:208].contiguous().view(torch.int8).to(torch.float32).view(n_blocks, 2, 8)
    d = blocks[:, 208:210].contiguous().view(torch.float16).to(torch.float32).view(n_blocks, 1, 1)

    ql_a = ql[:, :, 0:32]  # (N, 2, 32)
    ql_b = ql[:, :, 32:64]  # (N, 2, 32)

    q1 = ((ql_a & 0x0F) | (((qh >> 0) & 3) << 4)).to(torch.int32) - 32
    q2 = ((ql_b & 0x0F) | (((qh >> 2) & 3) << 4)).to(torch.int32) - 32
    q3 = ((ql_a >> 4) | (((qh >> 4) & 3) << 4)).to(torch.int32) - 32
    q4 = ((ql_b >> 4) | (((qh >> 6) & 3) << 4)).to(torch.int32) - 32

    # Stack into 4 groups of 32 per half -> (N, 2, 8, 16)
    y1 = q1.view(n_blocks, 2, 2, 16).to(torch.float32) * scales[:, :, 0:2].unsqueeze(-1)
    y2 = q2.view(n_blocks, 2, 2, 16).to(torch.float32) * scales[:, :, 2:4].unsqueeze(-1)
    y3 = q3.view(n_blocks, 2, 2, 16).to(torch.float32) * scales[:, :, 4:6].unsqueeze(-1)
    y4 = q4.view(n_blocks, 2, 2, 16).to(torch.float32) * scales[:, :, 6:8].unsqueeze(-1)

    out = torch.cat([y1, y2, y3, y4], dim=2) * d.unsqueeze(-1)  # (N, 2, 8, 16)
    return out.reshape(out_features, in_features).to(dtype)


def dequantize_tensor(
    raw_u8: torch.Tensor,
    ggml_type: int,
    out_features: int,
    in_features: int,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Dequantize packed GGML weight bytes onto target device/dtype."""
    src = raw_u8.to(device) if (device is not None and raw_u8.device != device) else raw_u8
    if ggml_type == GGML_F32:
        return src.contiguous().view(torch.float32).view(out_features, in_features).to(dtype)
    if ggml_type == GGML_F16:
        return src.contiguous().view(torch.float16).view(out_features, in_features).to(dtype)
    if ggml_type == GGML_Q4_K:
        return _dequantize_q4_k_torch(src, out_features, in_features, dtype)
    if ggml_type == GGML_Q6_K:
        return _dequantize_q6_k_torch(src, out_features, in_features, dtype)
    raise ValueError(f"Unsupported GGML quantization type id={ggml_type}")


def dequantize_rows(
    raw_u8: torch.Tensor,
    ggml_type: int,
    row_indices: torch.Tensor,
    in_features: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize ONLY the selected rows of a packed embedding matrix (ultra low RAM)."""
    if ggml_type == GGML_F32:
        row_bytes = in_features * 4
    elif ggml_type == GGML_F16:
        row_bytes = in_features * 2
    elif ggml_type == GGML_Q4_K:
        row_bytes = (in_features // QK_K) * 144
    elif ggml_type == GGML_Q6_K:
        row_bytes = (in_features // QK_K) * 210
    else:
        raise ValueError(f"Unsupported embedding GGML type {ggml_type}")

    flat_idx = row_indices.reshape(-1).cpu().to(torch.int64)
    total_rows = raw_u8.numel() // row_bytes
    table = raw_u8.view(total_rows, row_bytes)
    gathered = table[flat_idx].contiguous()
    deq = dequantize_tensor(gathered.view(-1), ggml_type, flat_idx.numel(), in_features, dtype)
    return deq.view(*row_indices.shape, in_features)


class _QuantizedLoRAFn(torch.autograd.Function):
    """Exact linear forward/backward with transient single-matrix dequantization."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        lora_a: torch.Tensor | None,
        lora_b: torch.Tensor | None,
        raw_u8: torch.Tensor,
        ggml_type: int,
        out_features: int,
        in_features: int,
        scale: float,
    ) -> torch.Tensor:
        compute_dtype = x.dtype
        w = dequantize_tensor(raw_u8, ggml_type, out_features, in_features, compute_dtype, device=x.device)
        out = F.linear(x, w)
        del w
        has_lora = lora_a is not None and lora_b is not None
        if has_lora:
            assert lora_a is not None and lora_b is not None
            xa = F.linear(x, lora_a.to(compute_dtype))  # (..., r)
            out = out + F.linear(xa, lora_b.to(compute_dtype)) * scale
            ctx.save_for_backward(x, lora_a, lora_b, xa)
        else:
            ctx.save_for_backward(x)
        ctx.raw_u8 = raw_u8
        ctx.ggml_type = ggml_type
        ctx.out_features = out_features
        ctx.in_features = in_features
        ctx.scale = scale
        ctx.has_lora = has_lora
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        compute_dtype = grad_out.dtype
        grad_x = None
        grad_a = None
        grad_b = None

        if ctx.has_lora:
            x, lora_a, lora_b, xa = ctx.saved_tensors
            go_2d = grad_out.reshape(-1, grad_out.shape[-1])
            xa_2d = xa.reshape(-1, xa.shape[-1])
            x_2d = x.reshape(-1, x.shape[-1])
            # Exact LoRA parameter gradients in parameter dtype (FP32 master precision)
            grad_b = (go_2d.T @ xa_2d * ctx.scale).to(lora_b.dtype)
            gb = go_2d @ lora_b.to(compute_dtype) * ctx.scale  # (..., r)
            grad_a = (gb.T @ x_2d).to(lora_a.dtype)
            if ctx.needs_input_grad[0]:
                w = dequantize_tensor(
                    ctx.raw_u8, ctx.ggml_type, ctx.out_features, ctx.in_features, compute_dtype, device=grad_out.device
                )
                gx_base = grad_out @ w
                del w
                grad_x = gx_base + (gb @ lora_a.to(compute_dtype)).view_as(x)
        else:
            if ctx.needs_input_grad[0]:
                w = dequantize_tensor(
                    ctx.raw_u8, ctx.ggml_type, ctx.out_features, ctx.in_features, compute_dtype, device=grad_out.device
                )
                grad_x = grad_out @ w
                del w

        return grad_x, grad_a, grad_b, None, None, None, None, None


class QuantizedLoRALinear(nn.Module):
    """Stores base weights packed in GGML bytes (or optionally cached unpacked for small stages).

    Trains FP32 LoRA A/B adapters with exact autograd. Setting `cache_dequant=True` trades
    memory (e.g. ~0.76 GB/layer in FP32) to eliminate repeated Q4_K/Q6_K dequantization on CPUs,
    which profiling showed accounted for 82-88% of Windows step compute.
    """

    cached_weight: torch.Tensor | None
    raw_u8: torch.Tensor | None

    def __init__(
        self,
        raw_u8: torch.Tensor,
        ggml_type: int,
        in_features: int,
        out_features: int,
        lora_rank: int = 0,
        lora_alpha: float = 16.0,
        cache_dequant: bool = False,
        cache_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.ggml_type = ggml_type
        self.in_features = in_features
        self.out_features = out_features
        self.lora_rank = lora_rank
        self.scale = (lora_alpha / lora_rank) if lora_rank > 0 else 0.0
        self.cache_dequant = cache_dequant
        if cache_dequant:
            w = dequantize_tensor(raw_u8, ggml_type, out_features, in_features, cache_dtype)
            self.register_buffer("cached_weight", w, persistent=False)
            self.register_buffer("raw_u8", None, persistent=False)
        else:
            self.register_buffer("raw_u8", raw_u8, persistent=False)
            self.register_buffer("cached_weight", None, persistent=False)

        if lora_rank > 0:
            self.lora_a: nn.Parameter | None = nn.Parameter(
                torch.empty(lora_rank, in_features, dtype=torch.float32)
            )
            self.lora_b: nn.Parameter | None = nn.Parameter(
                torch.zeros(out_features, lora_rank, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.lora_a = None
            self.lora_b = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cached_weight is not None:
            w = self.cached_weight if self.cached_weight.dtype == x.dtype else self.cached_weight.to(x.dtype)
            out = F.linear(x, w)
            if self.lora_a is not None and self.lora_b is not None:
                xa = F.linear(x, self.lora_a.to(x.dtype))
                out = out + F.linear(xa, self.lora_b.to(x.dtype)) * self.scale
            return out
        return _QuantizedLoRAFn.apply(
            x,
            self.lora_a,
            self.lora_b,
            self.raw_u8,
            self.ggml_type,
            self.out_features,
            self.in_features,
            self.scale,
        )


def pack_tensor_from_numpy(arr: np.ndarray) -> tuple[torch.Tensor, int]:
    """Helper for unit tests / shard loading: copy raw uint8 buffer cleanly."""
    raw = torch.from_numpy(np.ascontiguousarray(arr.view(np.uint8).reshape(-1)).copy())
    return raw, GGML_F32
