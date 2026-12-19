"""Reproducible instruction fine-tuning dataset downloader and Qwen3 preprocessor (outside Git)."""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import httpx

from .tokenizer import Qwen3GGUFTokenizer

DOLLY_URL = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
DOLLY_LICENSE = "CC-BY-SA-3.0"
DOLLY_SOURCE = "databricks/databricks-dolly-15k (Hugging Face)"


def format_qwen3_example(instruction: str, context: str, response: str) -> tuple[str, str]:
    user_body = instruction.strip()
    if context.strip():
        user_body += f"\n\nContext:\n{context.strip()}"
    prompt = f"<|im_start|>user\n{user_body}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    completion = f"{response.strip()}<|im_end|>\n"
    return prompt, completion


def prepare_dolly15k(
    out_dir: Path,
    tokenizer_json: Path,
    seq_len: int = 64,
    seed: int = 42,
    val_ratio: float = 0.1,
    max_raw_examples: int = 15011,
) -> dict[str, Any]:
    """Download Databricks Dolly 15k (if absent) and create deterministic train/val tokenized JSONL."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "databricks-dolly-15k.jsonl"

    if not raw_path.is_file():
        with httpx.Client(timeout=60.0, follow_redirects=True) as client, client.stream("GET", DOLLY_URL) as resp:
            resp.raise_for_status()
            with raw_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    fh.write(chunk)

    raw_bytes = raw_path.stat().st_size
    raw_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()

    rows = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:max_raw_examples]

    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    val_count = max(1, int(len(indices) * val_ratio))
    val_idx = set(indices[:val_count])

    tok = Qwen3GGUFTokenizer(tokenizer_json)
    train_items: list[dict[str, Any]] = []
    val_items: list[dict[str, Any]] = []
    total_tokens = 0
    total_supervised_tokens = 0

    for i, idx in enumerate(indices):
        row = rows[idx]
        prompt, completion = format_qwen3_example(
            str(row.get("instruction", "")),
            str(row.get("context", "")),
            str(row.get("response", "")),
        )
        p_ids = tok.encode(prompt)
        c_ids = tok.encode(completion)
        # Keep examples where at least 8 completion tokens fit within seq_len
        if len(c_ids) < 8 or len(p_ids) >= seq_len - 8:
            # Truncate long prompt prefix gently while preserving response tokens
            max_p = max(12, seq_len - min(len(c_ids), seq_len // 2) - 1)
            p_ids = p_ids[:max_p]
        full = (p_ids + c_ids)[:seq_len]
        if len(full) < 16:
            continue
        labels = ([-100] * min(len(p_ids), len(full))) + full[min(len(p_ids), len(full)) :]
        pad_len = seq_len - len(full)
        if pad_len > 0:
            full = full + [tok.pad_token_id] * pad_len
            labels = labels + [-100] * pad_len
        sup = sum(1 for x in labels if x != -100)
        if sup < 4:
            continue
        total_tokens += len(full) - pad_len
        total_supervised_tokens += sup
        item = {"input_ids": full, "labels": labels, "category": row.get("category", "")}
        if idx in val_idx:
            val_items.append(item)
        else:
            train_items.append(item)
        _ = i

    train_path = out_dir / f"train_seq{seq_len}.json"
    val_path = out_dir / f"val_seq{seq_len}.json"
    train_path.write_text(json.dumps(train_items), encoding="utf-8")
    val_path.write_text(json.dumps(val_items), encoding="utf-8")

    manifest = {
        "source": DOLLY_SOURCE,
        "url": DOLLY_URL,
        "license": DOLLY_LICENSE,
        "seed": seed,
        "seq_len": seq_len,
        "raw_file_bytes": raw_bytes,
        "raw_file_sha256": raw_sha,
        "raw_examples": len(rows),
        "train_examples": len(train_items),
        "val_examples": len(val_items),
        "total_non_pad_tokens": total_tokens,
        "total_supervised_tokens": total_supervised_tokens,
        "train_file": str(train_path),
        "train_file_bytes": train_path.stat().st_size,
        "train_file_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "val_file": str(val_path),
        "val_file_bytes": val_path.stat().st_size,
        "val_file_sha256": hashlib.sha256(val_path.read_bytes()).hexdigest(),
        "preprocessing_sec": round(time.perf_counter() - t0, 3),
    }
    (out_dir / f"manifest_seq{seq_len}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
