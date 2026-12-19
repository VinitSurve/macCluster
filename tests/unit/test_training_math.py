"""Mathematical correctness tests for Q4_K/Q6_K dequantization, LoRA autograd, and 3-stage pipeline."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
gguf = pytest.importorskip("gguf")

from maccluster_training.quant import (  # noqa: E402
    GGML_F32,
    GGML_Q4_K,
    GGML_Q6_K,
    QuantizedLoRALinear,
    dequantize_tensor,
)
from maccluster_training.qwen3_stage import Qwen3StageModel  # noqa: E402


def test_q4_k_dequant_matches_gguf_reference() -> None:
    rng = np.random.default_rng(7)
    # 16x256 tensor = 16 Q4_K blocks (144 bytes each)
    raw = np.zeros((16, 144), dtype=np.uint8)
    raw[:, 0:2] = np.array([0.05], dtype=np.float16).view(np.uint8)
    raw[:, 2:4] = np.array([0.02], dtype=np.float16).view(np.uint8)
    raw[:, 4:16] = rng.integers(0, 63, size=(16, 12), dtype=np.uint8)
    raw[:, 16:144] = rng.integers(0, 255, size=(16, 128), dtype=np.uint8)

    ref = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType.Q4_K).reshape(16, 256)
    got = dequantize_tensor(
        torch.from_numpy(raw.reshape(-1).copy()), GGML_Q4_K, 16, 256, torch.float32
    ).numpy()
    max_err = float(np.max(np.abs(ref - got)))
    assert max_err < 1e-4, f"Q4_K mismatch max_err={max_err}"


def test_q6_k_dequant_matches_gguf_reference() -> None:
    rng = np.random.default_rng(13)
    raw = np.zeros((16, 210), dtype=np.uint8)
    raw[:, 0:192] = rng.integers(0, 255, size=(16, 192), dtype=np.uint8)
    raw[:, 192:208] = rng.integers(-60, 60, size=(16, 16), dtype=np.int8).view(np.uint8)
    raw[:, 208:210] = np.array([0.03], dtype=np.float16).view(np.uint8)

    ref = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType.Q6_K).reshape(16, 256)
    got = dequantize_tensor(
        torch.from_numpy(raw.reshape(-1).copy()), GGML_Q6_K, 16, 256, torch.float32
    ).numpy()
    max_err = float(np.max(np.abs(ref - got)))
    assert max_err < 1e-4, f"Q6_K mismatch max_err={max_err}"


def test_quantized_lora_linear_autograd_matches_fp32_reference() -> None:
    torch.manual_seed(0)
    in_f, out_f, r, alpha = 32, 24, 4, 8.0
    w = torch.randn(out_f, in_f, dtype=torch.float32)
    raw_u8 = torch.from_numpy(w.numpy().view(np.uint8).reshape(-1).copy())
    q_lin = QuantizedLoRALinear(raw_u8, GGML_F32, in_f, out_f, lora_rank=r, lora_alpha=alpha)

    with torch.no_grad():
        q_lin.lora_b.copy_(torch.randn_like(q_lin.lora_b) * 0.1)

    x1 = torch.randn(2, 5, in_f, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    a_ref = q_lin.lora_a.detach().clone().requires_grad_(True)
    b_ref = q_lin.lora_b.detach().clone().requires_grad_(True)

    y_q = q_lin(x1)
    y_ref = torch.nn.functional.linear(x2, w) + (alpha / r) * torch.nn.functional.linear(
        torch.nn.functional.linear(x2, a_ref), b_ref
    )
    assert torch.allclose(y_q, y_ref, atol=1e-5)

    g = torch.randn_like(y_q)
    y_q.backward(g)
    y_ref.backward(g)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5)
    assert torch.allclose(q_lin.lora_a.grad, a_ref.grad, atol=1e-5)
    assert torch.allclose(q_lin.lora_b.grad, b_ref.grad, atol=1e-5)


def test_three_stage_pipeline_equals_single_stage_training() -> None:
    torch.manual_seed(42)
    h_dim, ffn, heads, kv_heads, head_dim, vocab = 64, 128, 4, 2, 16, 50
    base_cfg = {
        "block_count": 3,
        "hidden_size": h_dim,
        "intermediate_size": ffn,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab,
    }

    def _t(shape: tuple[int, ...], scale: float = 0.05) -> tuple[bytes, dict]:
        arr = (torch.randn(*shape, dtype=torch.float32) * scale).numpy()
        return arr.tobytes(), {"dims": list(reversed(shape)), "ggml_type": GGML_F32}

    tensors: dict[str, tuple[bytes, dict]] = {
        "token_embd.weight": _t((vocab, h_dim), 0.1),
        "output_norm.weight": (np.ones(h_dim, dtype=np.float32).tobytes(), {"dims": [h_dim], "ggml_type": GGML_F32}),
        "output.weight": _t((vocab, h_dim), 0.1),
    }
    for i in range(3):
        p = f"blk.{i}."
        tensors[p + "attn_norm.weight"] = (np.ones(h_dim, dtype=np.float32).tobytes(), {"dims": [h_dim], "ggml_type": GGML_F32})
        tensors[p + "ffn_norm.weight"] = (np.ones(h_dim, dtype=np.float32).tobytes(), {"dims": [h_dim], "ggml_type": GGML_F32})
        tensors[p + "attn_q_norm.weight"] = (np.ones(head_dim, dtype=np.float32).tobytes(), {"dims": [head_dim], "ggml_type": GGML_F32})
        tensors[p + "attn_k_norm.weight"] = (np.ones(head_dim, dtype=np.float32).tobytes(), {"dims": [head_dim], "ggml_type": GGML_F32})
        tensors[p + "attn_q.weight"] = _t((heads * head_dim, h_dim))
        tensors[p + "attn_k.weight"] = _t((kv_heads * head_dim, h_dim))
        tensors[p + "attn_v.weight"] = _t((kv_heads * head_dim, h_dim))
        tensors[p + "attn_output.weight"] = _t((h_dim, heads * head_dim))
        tensors[p + "ffn_gate.weight"] = _t((ffn, h_dim))
        tensors[p + "ffn_up.weight"] = _t((ffn, h_dim))
        tensors[p + "ffn_down.weight"] = _t((h_dim, ffn))

    torch.manual_seed(99)
    full = Qwen3StageModel(
        {**base_cfg, "layer_start": 0, "layer_end": 2, "include_embed": True, "include_head": True},
        tensors, lora_rank=4, lora_alpha=8.0, lora_targets=("q_proj", "v_proj"),
    )
    # Build 3 split stages and copy exact initial LoRA params
    s0 = Qwen3StageModel(
        {**base_cfg, "layer_start": 0, "layer_end": 0, "include_embed": True, "include_head": False},
        tensors, lora_rank=4, lora_alpha=8.0, lora_targets=("q_proj", "v_proj"),
    )
    s1 = Qwen3StageModel(
        {**base_cfg, "layer_start": 1, "layer_end": 1, "include_embed": False, "include_head": False},
        tensors, lora_rank=4, lora_alpha=8.0, lora_targets=("q_proj", "v_proj"),
    )
    s2 = Qwen3StageModel(
        {**base_cfg, "layer_start": 2, "layer_end": 2, "include_embed": False, "include_head": True},
        tensors, lora_rank=4, lora_alpha=8.0, lora_targets=("q_proj", "v_proj"),
    )
    full_params = dict(full.named_parameters())
    with torch.no_grad():
        for idx, stage in enumerate((s0, s1, s2)):
            for k, p in stage.named_parameters():
                if k.startswith("blocks.0."):
                    src_k = k.replace("blocks.0.", f"blocks.{idx}.")
                    p.copy_(full_params[src_k])

    ids = torch.randint(0, vocab, (2, 8))
    labels = ids.clone()
    labels[:, :3] = -100

    # Single-stage forward + backward
    h_full = full.forward_hidden(input_ids=ids)
    loss_full = full.compute_lm_loss(h_full, labels)
    loss_full.backward()

    # 3-stage pipeline forward + backward with detached activation/gradient relay
    h0 = s0.forward_hidden(input_ids=ids)
    h0_net = h0.detach().requires_grad_(True)
    h1 = s1.forward_hidden(hidden_in=h0_net)
    h1_net = h1.detach().requires_grad_(True)
    h2 = s2.forward_hidden(hidden_in=h1_net)
    loss_pipe = s2.compute_lm_loss(h2, labels)
    loss_pipe.backward()
    h1.backward(h1_net.grad)
    h0.backward(h0_net.grad)

    assert torch.allclose(loss_full, loss_pipe, atol=1e-5)
    for idx, stage in enumerate((s0, s1, s2)):
        for k, p in stage.named_parameters():
            if p.requires_grad:
                src_k = k.replace("blocks.0.", f"blocks.{idx}.")
                assert torch.allclose(p.grad, full_params[src_k].grad, atol=1e-5), f"Grad mismatch {src_k}"
