"""Extract deterministic Qwen3-8B layer shards and tokenizer JSON from local Ollama GGUF v3 blob."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any

# Default local Ollama Qwen3:8B manifest path (read-only; NEVER modified or duplicated unnecessarily)
DEFAULT_OLLAMA_HOME = Path.home() / ".ollama" / "models"
SHARD_MAGIC = b"MCSH1\x00\x00\x00"

GGML_BLOCK_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    12: (256, 144), # Q4_K
    14: (256, 210), # Q6_K
}

_SCALAR_FMT = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}


def resolve_ollama_qwen3_8b_blob(ollama_models_dir: Path = DEFAULT_OLLAMA_HOME) -> Path:
    manifest_path = ollama_models_dir / "manifests" / "registry.ollama.ai" / "library" / "qwen3" / "8b"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Ollama qwen3:8b manifest not found at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for layer in manifest.get("layers", []):
        if layer.get("mediaType") == "application/vnd.ollama.image.model":
            digest = str(layer["digest"]).replace(":", "-")
            blob = ollama_models_dir / "blobs" / digest
            if blob.is_file():
                return blob
    raise FileNotFoundError("Ollama qwen3:8b model blob missing from manifest")


def _read_str(fh: Any) -> str:
    (n,) = struct.unpack("<Q", fh.read(8))
    return bytes(fh.read(n)).decode("utf-8", errors="replace")


def _read_val(fh: Any, vtype: int, keep_arrays: set[str], key: str) -> Any:
    if vtype == 8:
        return _read_str(fh)
    if vtype == 9:
        et, count = struct.unpack("<IQ", fh.read(12))
        if et == 8:
            if key in keep_arrays:
                return [_read_str(fh) for _ in range(count)]
            for _ in range(count):
                (n,) = struct.unpack("<Q", fh.read(8))
                fh.seek(n, os.SEEK_CUR)
            return None
        fmt = _SCALAR_FMT[et]
        sz = struct.calcsize(fmt)
        if key in keep_arrays:
            return list(struct.unpack(f"<{count}{fmt[1:]}", fh.read(sz * count)))
        fh.seek(sz * count, os.SEEK_CUR)
        return None
    fmt = _SCALAR_FMT[vtype]
    return struct.unpack(fmt, fh.read(struct.calcsize(fmt)))[0]


def parse_gguf_header(blob_path: Path, keep_arrays: set[str] | None = None) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int]:
    keep = keep_arrays or set()
    with blob_path.open("rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {magic!r}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver}")
        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_str(fh)
            (vtype,) = struct.unpack("<I", fh.read(4))
            val = _read_val(fh, vtype, keep, key)
            if val is not None:
                meta[key] = val

        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(n_tensors):
            name = _read_str(fh)
            (ndim,) = struct.unpack("<I", fh.read(4))
            dims = list(struct.unpack(f"<{ndim}Q", fh.read(8 * ndim)))
            ggml_type, offset = struct.unpack("<IQ", fh.read(12))
            if ggml_type not in GGML_BLOCK_INFO:
                raise ValueError(f"Tensor {name} has unsupported type {ggml_type}")
            qk, bsize = GGML_BLOCK_INFO[ggml_type]
            numel = 1
            for d in dims:
                numel *= d
            nbytes = (numel // qk) * bsize
            tensors[name] = {
                "dims": dims,  # GGML order: [in_features, out_features] for 2D weights
                "ggml_type": ggml_type,
                "offset": offset,
                "nbytes": nbytes,
            }
        alignment = int(meta.get("general.alignment", 32))
        pos = fh.tell()
        data_start = (pos + alignment - 1) // alignment * alignment
        return meta, tensors, data_start


def extract_tokenizer_json(blob_path: Path, out_path: Path) -> dict[str, Any]:
    keep = {"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"}
    meta, _, _ = parse_gguf_header(blob_path, keep_arrays=keep)
    payload = {
        "model": meta.get("tokenizer.ggml.model", "gpt2"),
        "pre": meta.get("tokenizer.ggml.pre", "qwen2"),
        "eos_token_id": int(meta["tokenizer.ggml.eos_token_id"]),
        "bos_token_id": int(meta.get("tokenizer.ggml.bos_token_id", 151643)),
        "pad_token_id": int(meta.get("tokenizer.ggml.padding_token_id", 151643)),
        "tokens": meta["tokenizer.ggml.tokens"],
        "merges": meta["tokenizer.ggml.merges"],
        "token_type": meta.get("tokenizer.ggml.token_type", []),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return {
        "path": str(out_path),
        "vocab_size": len(payload["tokens"]),
        "merges_count": len(payload["merges"]),
        "size_bytes": out_path.stat().st_size,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }


def extract_stage_shard(
    blob_path: Path,
    out_path: Path,
    layer_start: int,
    layer_end_inclusive: int,
    include_embed: bool,
    include_head: bool,
) -> dict[str, Any]:
    """Write a compact self-contained `.mcshard` file containing only the tensors for one pipeline stage."""
    meta, tensors, data_start = parse_gguf_header(blob_path)
    config = {
        "architecture": meta["general.architecture"],
        "block_count": int(meta["qwen3.block_count"]),
        "hidden_size": int(meta["qwen3.embedding_length"]),
        "intermediate_size": int(meta["qwen3.feed_forward_length"]),
        "num_attention_heads": int(meta["qwen3.attention.head_count"]),
        "num_key_value_heads": int(meta["qwen3.attention.head_count_kv"]),
        "head_dim": int(meta["qwen3.attention.key_length"]),
        "rope_theta": float(meta["qwen3.rope.freq_base"]),
        "rms_norm_eps": float(meta["qwen3.attention.layer_norm_rms_epsilon"]),
        "vocab_size": int(tensors["token_embd.weight"]["dims"][1]),
        "layer_start": layer_start,
        "layer_end": layer_end_inclusive,
        "include_embed": include_embed,
        "include_head": include_head,
    }

    selected: list[tuple[str, dict[str, Any]]] = []
    if include_embed:
        selected.append(("token_embd.weight", tensors["token_embd.weight"]))
    for layer_idx in range(layer_start, layer_end_inclusive + 1):
        prefix = f"blk.{layer_idx}."
        for tname in sorted(k for k in tensors if k.startswith(prefix)):
            selected.append((tname, tensors[tname]))
    if include_head:
        selected.append(("output_norm.weight", tensors["output_norm.weight"]))
        selected.append(("output.weight", tensors["output.weight"]))

    index: dict[str, dict[str, Any]] = {}
    cursor = 0
    for tname, info in selected:
        index[tname] = {
            "dims": info["dims"],
            "ggml_type": info["ggml_type"],
            "rel_offset": cursor,
            "nbytes": info["nbytes"],
        }
        cursor += info["nbytes"]

    header_bytes = json.dumps({"config": config, "tensors": index}).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".mcshard.tmp")
    hasher = hashlib.sha256()

    with blob_path.open("rb") as src, tmp_path.open("wb") as dst:
        prefix_bytes = SHARD_MAGIC + struct.pack("<Q", len(header_bytes)) + header_bytes
        dst.write(prefix_bytes)
        hasher.update(prefix_bytes)
        for _tname, info in selected:
            src.seek(data_start + info["offset"])
            remaining = info["nbytes"]
            while remaining > 0:
                chunk = src.read(min(4 * 1024 * 1024, remaining))
                if not chunk:
                    raise EOFError(f"Unexpected EOF reading tensor at offset {info['offset']}")
                dst.write(chunk)
                hasher.update(chunk)
                remaining -= len(chunk)
    os.replace(tmp_path, out_path)
    return {
        "path": str(out_path),
        "layer_range": f"{layer_start}..{layer_end_inclusive}",
        "include_embed": include_embed,
        "include_head": include_head,
        "tensor_count": len(selected),
        "size_bytes": out_path.stat().st_size,
        "sha256": hasher.hexdigest(),
    }


def load_stage_shard(shard_path: Path) -> tuple[dict[str, Any], dict[str, tuple[bytes, dict[str, Any]]]]:
    """Load `.mcshard` header and raw packed tensor bytes into RAM without expanding to FP16/FP32."""
    with shard_path.open("rb") as fh:
        magic = fh.read(8)
        if magic != SHARD_MAGIC:
            raise ValueError(f"Invalid shard magic: {magic!r}")
        (hlen,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(hlen).decode("utf-8"))
        blob_start = fh.tell()
        tensors: dict[str, tuple[bytes, dict[str, Any]]] = {}
        for tname, info in header["tensors"].items():
            fh.seek(blob_start + info["rel_offset"])
            tensors[tname] = (fh.read(info["nbytes"]), info)
    return header["config"], tensors
