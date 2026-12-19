"""Exact Qwen3-8B pipeline-stage model supporting arbitrary layer slices and packed Q4_K/Q6_K LoRA."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gguf_shards import load_stage_shard
from .quant import QuantizedLoRALinear, dequantize_rows, dequantize_tensor


def _bytes_to_u8_tensor(raw: bytes) -> torch.Tensor:
    return torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())


def _bytes_to_f32_tensor(raw: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).reshape(shape).copy())


class _ChunkedCrossEntropyFn(torch.autograd.Function):
    """Exact cross-entropy + gradient w.r.t. hidden states with ~134 MB peak lm_head buffer."""

    @staticmethod
    def forward(
        ctx: Any,
        x2d: torch.Tensor,
        targets: torch.Tensor,
        head_raw_u8: torch.Tensor,
        ggml_type: int,
        vocab_size: int,
        hidden_size: int,
        row_bytes: int,
        chunk_rows: int,
        ignore_index: int,
    ) -> torch.Tensor:
        device = x2d.device
        dtype = x2d.dtype
        valid_mask = targets != ignore_index
        valid_x = x2d[valid_mask]
        valid_y = targets[valid_mask]
        n_valid = int(valid_y.numel())
        if n_valid == 0:
            ctx.n_valid = 0
            ctx.orig_shape = x2d.shape
            return torch.zeros((), device=device, dtype=torch.float32)

        table = head_raw_u8.view(vocab_size, row_bytes)
        max_logit = torch.full((n_valid,), -float("inf"), device=device, dtype=torch.float32)
        target_logit = torch.zeros((n_valid,), device=device, dtype=torch.float32)

        # Pass 1: exact log-sum-exp max & gold target logit
        for start in range(0, vocab_size, chunk_rows):
            end = min(vocab_size, start + chunk_rows)
            w = dequantize_tensor(table[start:end].reshape(-1), ggml_type, end - start, hidden_size, dtype, device=device)
            logits_c = F.linear(valid_x, w).to(torch.float32)
            del w
            max_logit = torch.maximum(max_logit, logits_c.max(dim=-1).values)
            in_chunk = (valid_y >= start) & (valid_y < end)
            if in_chunk.any():
                rows = torch.nonzero(in_chunk, as_tuple=False).squeeze(-1)
                cols = valid_y[rows] - start
                target_logit[rows] = logits_c[rows, cols]

        # Pass 2: sum(exp(logit - max))
        sum_exp = torch.zeros((n_valid,), device=device, dtype=torch.float32)
        for start in range(0, vocab_size, chunk_rows):
            end = min(vocab_size, start + chunk_rows)
            w = dequantize_tensor(table[start:end].reshape(-1), ggml_type, end - start, hidden_size, dtype, device=device)
            logits_c = F.linear(valid_x, w).to(torch.float32)
            del w
            sum_exp = sum_exp + torch.exp(logits_c - max_logit.unsqueeze(-1)).sum(dim=-1)

        log_denom = max_logit + torch.log(sum_exp)
        loss = (log_denom - target_logit).mean()

        ctx.save_for_backward(valid_x, valid_y, log_denom, valid_mask)
        ctx.head_raw_u8 = head_raw_u8
        ctx.ggml_type = ggml_type
        ctx.vocab_size = vocab_size
        ctx.hidden_size = hidden_size
        ctx.row_bytes = row_bytes
        ctx.chunk_rows = chunk_rows
        ctx.n_valid = n_valid
        ctx.orig_shape = x2d.shape
        ctx.dtype = dtype
        return loss

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor) -> tuple[Any, ...]:
        if ctx.n_valid == 0:
            return torch.zeros(ctx.orig_shape, device=grad_loss.device), None, None, None, None, None, None, None, None
        valid_x, valid_y, log_denom, valid_mask = ctx.saved_tensors
        device = valid_x.device
        dtype = ctx.dtype
        scale = grad_loss.to(torch.float32) / float(ctx.n_valid)
        table = ctx.head_raw_u8.view(ctx.vocab_size, ctx.row_bytes)
        grad_valid_x = torch.zeros_like(valid_x, dtype=torch.float32)

        for start in range(0, ctx.vocab_size, ctx.chunk_rows):
            end = min(ctx.vocab_size, start + ctx.chunk_rows)
            w = dequantize_tensor(table[start:end].reshape(-1), ctx.ggml_type, end - start, ctx.hidden_size, dtype, device=device)
            logits_c = F.linear(valid_x, w).to(torch.float32)
            probs_c = torch.exp(logits_c - log_denom.unsqueeze(-1))
            in_chunk = (valid_y >= start) & (valid_y < end)
            if in_chunk.any():
                rows = torch.nonzero(in_chunk, as_tuple=False).squeeze(-1)
                cols = valid_y[rows] - start
                probs_c[rows, cols] -= 1.0
            grad_valid_x = grad_valid_x + (probs_c.to(dtype) @ w).to(torch.float32) * scale
            del w, logits_c, probs_c

        grad_x = torch.zeros(ctx.orig_shape, device=device, dtype=dtype)
        grad_x[valid_mask] = grad_valid_x.to(dtype)
        return grad_x, None, None, None, None, None, None, None, None


class Qwen3RMSNorm(nn.Module):
    weight: torch.Tensor

    def __init__(self, weight_f32: torch.Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        self.register_buffer("weight", weight_f32, persistent=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        normed = xf * torch.rsqrt(var + self.eps)
        return (normed * self.weight.to(torch.float32)).to(orig)


def _apply_rope_neox(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply NeoX/HF split-half rotary positional embedding to (B, H, T, D)."""
    d = x.shape[-1]
    half = d // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _build_rope_cache(
    seq_len: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, head_dim/2)
    cos = freqs.cos().to(dtype).unsqueeze(0).unsqueeze(0)  # (1, 1, T, half)
    sin = freqs.sin().to(dtype).unsqueeze(0).unsqueeze(0)
    return cos, sin


class Qwen3DecoderBlock(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        tensors: dict[str, tuple[bytes, dict[str, Any]]],
        cfg: dict[str, Any],
        lora_rank: int,
        lora_alpha: float,
        lora_targets: frozenset[str],
        cache_dequant: bool = False,
        cache_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.n_rep = self.n_heads // self.n_kv_heads
        eps = float(cfg["rms_norm_eps"])
        p = f"blk.{layer_idx}."

        def _norm(key: str) -> Qwen3RMSNorm:
            raw, info = tensors[p + key]
            return Qwen3RMSNorm(_bytes_to_f32_tensor(raw, tuple(info["dims"])), eps=eps)

        def _lin(key: str, target_name: str) -> QuantizedLoRALinear:
            raw, info = tensors[p + key]
            # GGUF dims = [in_features, out_features]
            in_f, out_f = int(info["dims"][0]), int(info["dims"][1])
            rank = lora_rank if target_name in lora_targets else 0
            return QuantizedLoRALinear(
                raw_u8=_bytes_to_u8_tensor(raw),
                ggml_type=int(info["ggml_type"]),
                in_features=in_f,
                out_features=out_f,
                lora_rank=rank,
                lora_alpha=lora_alpha,
                cache_dequant=cache_dequant,
                cache_dtype=cache_dtype,
            )

        self.attn_norm = _norm("attn_norm.weight")
        self.q_norm = _norm("attn_q_norm.weight")
        self.k_norm = _norm("attn_k_norm.weight")
        self.q_proj = _lin("attn_q.weight", "q_proj")
        self.k_proj = _lin("attn_k.weight", "k_proj")
        self.v_proj = _lin("attn_v.weight", "v_proj")
        self.o_proj = _lin("attn_output.weight", "o_proj")

        self.ffn_norm = _norm("ffn_norm.weight")
        self.gate_proj = _lin("ffn_gate.weight", "gate_proj")
        self.up_proj = _lin("ffn_up.weight", "up_proj")
        self.down_proj = _lin("ffn_down.weight", "down_proj")

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(b, t, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(b, t, self.n_kv_heads, self.head_dim)
        v = self.v_proj(h).view(b, t, self.n_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)  # (B, H, T, D)
        k = self.k_norm(k).transpose(1, 2)  # (B, KV, T, D)
        v = v.transpose(1, 2)

        q = _apply_rope_neox(q, cos, sin)
        k = _apply_rope_neox(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        x = x + self.o_proj(attn_out)

        h2 = self.ffn_norm(x)
        mlp = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp


class Qwen3StageModel(nn.Module):
    """Holds one contiguous slice `[layer_start..layer_end]` of real Qwen3-8B weights + LoRA."""

    embed_raw_u8: torch.Tensor
    head_raw_u8: torch.Tensor
    output_norm: Qwen3RMSNorm

    def __init__(
        self,
        config: dict[str, Any],
        tensors: dict[str, tuple[bytes, dict[str, Any]]],
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_targets: tuple[str, ...] = ("q_proj", "v_proj"),
        compute_dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
        cache_dequant: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = config
        self.layer_start = int(config["layer_start"])
        self.layer_end = int(config["layer_end"])
        self.include_embed = bool(config["include_embed"])
        self.include_head = bool(config["include_head"])
        self.hidden_size = int(config["hidden_size"])
        self.head_dim = int(config["head_dim"])
        self.rope_theta = float(config["rope_theta"])
        self.compute_dtype = compute_dtype
        self.target_device = torch.device(device)
        targets = frozenset(lora_targets)

        if self.include_embed:
            raw_e, info_e = tensors["token_embd.weight"]
            self.register_buffer("embed_raw_u8", _bytes_to_u8_tensor(raw_e), persistent=False)
            self.embed_ggml_type = int(info_e["ggml_type"])

        self.blocks = nn.ModuleList(
            [
                Qwen3DecoderBlock(
                    i,
                    tensors,
                    config,
                    lora_rank,
                    lora_alpha,
                    targets,
                    cache_dequant=cache_dequant,
                    cache_dtype=compute_dtype,
                )
                for i in range(self.layer_start, self.layer_end + 1)
            ]
        )

        if self.include_head:
            raw_n, info_n = tensors["output_norm.weight"]
            self.output_norm = Qwen3RMSNorm(
                _bytes_to_f32_tensor(raw_n, tuple(info_n["dims"])),
                eps=float(config["rms_norm_eps"]),
            )
            raw_o, info_o = tensors["output.weight"]
            self.register_buffer("head_raw_u8", _bytes_to_u8_tensor(raw_o), persistent=False)
            self.head_ggml_type = int(info_o["ggml_type"])
            self.vocab_size = int(info_o["dims"][1])

        self.to(self.target_device)

    @classmethod
    def from_shard(
        cls,
        shard_path: Path | list[Path],
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_targets: tuple[str, ...] = ("q_proj", "v_proj"),
        compute_dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
        cache_dequant: bool = False,
        layer_start: int | None = None,
        layer_end: int | None = None,
        include_embed: bool | None = None,
        include_head: bool | None = None,
    ) -> Qwen3StageModel:
        paths = [shard_path] if isinstance(shard_path, Path) else shard_path
        merged_tensors: dict[str, tuple[bytes, dict[str, Any]]] = {}
        base_cfg: dict[str, Any] = {}
        for p in paths:
            c, t = load_stage_shard(p)
            if not base_cfg:
                base_cfg = dict(c)
            merged_tensors.update(t)
        ls = int(base_cfg["layer_start"]) if layer_start is None else layer_start
        le = int(base_cfg["layer_end"]) if layer_end is None else layer_end
        base_cfg["layer_start"] = ls
        base_cfg["layer_end"] = le
        if include_embed is not None:
            base_cfg["include_embed"] = include_embed
        else:
            base_cfg["include_embed"] = "token_embd.weight" in merged_tensors and ls == 0
        if include_head is not None:
            base_cfg["include_head"] = include_head
        else:
            base_cfg["include_head"] = "output.weight" in merged_tensors and le == int(base_cfg["block_count"]) - 1

        # Filter down to only needed tensors before allocating PyTorch buffers (saves RAM!)
        needed_prefixes = tuple(f"blk.{i}." for i in range(ls, le + 1))
        filtered: dict[str, tuple[bytes, dict[str, Any]]] = {}
        for k, v in merged_tensors.items():
            if (
                k.startswith(needed_prefixes)
                or (base_cfg["include_embed"] and k == "token_embd.weight")
                or (base_cfg["include_head"] and k in ("output_norm.weight", "output.weight"))
            ):
                filtered[k] = v
        merged_tensors.clear()
        return cls(
            config=base_cfg,
            tensors=filtered,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_targets=lora_targets,
            compute_dtype=compute_dtype,
            device=device,
            cache_dequant=cache_dequant,
        )

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = dequantize_rows(
            self.embed_raw_u8.cpu(), self.embed_ggml_type, input_ids, self.hidden_size, self.compute_dtype
        )
        return emb.to(self.target_device)

    def forward_hidden(
        self, input_ids: torch.Tensor | None = None, hidden_in: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.include_embed:
            if input_ids is None:
                raise ValueError("input_ids required on stage 0 (include_embed=True)")
            h = self.embed_tokens(input_ids)
        else:
            if hidden_in is None:
                raise ValueError("hidden_in required on non-embedding stage")
            h = hidden_in.to(self.target_device, dtype=self.compute_dtype)

        seq_len = h.shape[1]
        cos, sin = _build_rope_cache(seq_len, self.head_dim, self.rope_theta, h.device, h.dtype)
        for block in self.blocks:
            h = block(h, cos, sin)
        return h

    def compute_lm_logits(
        self, hidden_out: torch.Tensor, last_only: bool = False, chunk_rows: int = 16384
    ) -> torch.Tensor:
        """Memory-safe chunked lm_head projection (peak temp buffer ~134 MB FP16 instead of ~7.5 GB)."""
        if not self.include_head:
            raise RuntimeError("compute_lm_logits called on stage without output head")
        normed = self.output_norm(hidden_out[:, -1:, :] if last_only else hidden_out)
        shape_prefix = normed.shape[:-1]
        x2d = normed.reshape(-1, self.hidden_size)
        row_bytes = (self.hidden_size // 256) * (210 if self.head_ggml_type == 14 else 144)
        if self.head_ggml_type == 1:
            row_bytes = self.hidden_size * 2
        elif self.head_ggml_type == 0:
            row_bytes = self.hidden_size * 4

        head_table = self.head_raw_u8.view(self.vocab_size, row_bytes)
        parts: list[torch.Tensor] = []
        for start in range(0, self.vocab_size, chunk_rows):
            end = min(self.vocab_size, start + chunk_rows)
            w_chunk = dequantize_tensor(
                head_table[start:end].reshape(-1),
                self.head_ggml_type,
                end - start,
                self.hidden_size,
                self.compute_dtype,
                device=self.target_device,
            )
            parts.append(F.linear(x2d, w_chunk).to(torch.float32))
            del w_chunk
        logits = torch.cat(parts, dim=-1)
        return logits.view(*shape_prefix, self.vocab_size)

    def compute_lm_loss(
        self, hidden_out: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100, chunk_rows: int = 16384
    ) -> torch.Tensor:
        """Memory-safe exact next-token cross-entropy with chunked lm_head forward AND backward."""
        if not self.include_head:
            raise RuntimeError("compute_lm_loss called on stage without output head")
        normed = self.output_norm(hidden_out[:, :-1, :])
        shift_h = normed.reshape(-1, self.hidden_size)
        shift_y = labels[:, 1:].to(self.target_device).reshape(-1)
        row_bytes = (self.hidden_size // 256) * (210 if self.head_ggml_type == 14 else 144)
        if self.head_ggml_type == 1:
            row_bytes = self.hidden_size * 2
        elif self.head_ggml_type == 0:
            row_bytes = self.hidden_size * 4
        return _ChunkedCrossEntropyFn.apply(
            shift_h,
            shift_y,
            self.head_raw_u8,
            self.head_ggml_type,
            self.vocab_size,
            self.hidden_size,
            row_bytes,
            chunk_rows,
            ignore_index,
        )

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.named_parameters() if v.requires_grad}

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save_lora_checkpoint(self, path: Path, step: int, optimizer: torch.optim.Optimizer | None = None) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "step": step,
            "layer_start": self.layer_start,
            "layer_end": self.layer_end,
            "lora_state": self.lora_state_dict(),
        }
        if optimizer is not None:
            payload["optimizer_state"] = optimizer.state_dict()
        torch.save(payload, path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha, "step": step}

    def load_lora_checkpoint(self, path: Path, optimizer: torch.optim.Optimizer | None = None) -> int:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        params = dict(self.named_parameters())
        with torch.no_grad():
            for k, v in payload["lora_state"].items():
                if k in params:
                    params[k].copy_(v.to(params[k].device, dtype=params[k].dtype))
        if optimizer is not None and "optimizer_state" in payload:
            optimizer.load_state_dict(payload["optimizer_state"])
        return int(payload.get("step", 0))
