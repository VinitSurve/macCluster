"""Pipeline-parallel Qwen3-8B QLoRA stage worker communicating over MacCluster TLS."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psutil
import torch

from .qwen3_stage import Qwen3StageModel


def _thermal_pressure() -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.run(
            ["/usr/bin/pmset", "-g", "therm"], capture_output=True, text=True, timeout=2.0, check=False
        ).stdout.strip()
        if "No thermal warning" in out and "No performance warning" in out:
            return "nominal"
        return out.replace("\n", " | ")[:60] or "unknown"
    except Exception:
        return None


def _pack_tensor_fp16(t: torch.Tensor) -> tuple[bytes, str, str, str]:
    arr = t.detach().to("cpu", dtype=torch.float16).contiguous().numpy()
    raw = arr.tobytes()
    sha = hashlib.sha256(raw).hexdigest()
    shape_str = ",".join(str(d) for d in arr.shape)
    return raw, shape_str, "float16", sha


def _unpack_tensor(raw: bytes, shape_str: str, dtype_str: str, device: torch.device, compute_dtype: torch.dtype) -> torch.Tensor:
    shape = tuple(int(x) for x in shape_str.split(",") if x)
    np_dt = np.float16 if dtype_str == "float16" else np.float32
    arr = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
    return torch.from_numpy(arr).to(device=device, dtype=compute_dtype)


def _post_tensor(
    client: httpx.Client,
    run_id: str,
    step: int,
    direction: str,
    from_stage: int,
    tensor: torch.Tensor,
) -> tuple[int, float]:
    raw, shape_str, dtype_str, sha = _pack_tensor_fp16(tensor)
    t0 = time.perf_counter()
    resp = client.post(
        f"/api/v1/training/runs/{run_id}/tensors/{step}/{direction}/{from_stage}",
        content=raw,
        headers={
            "Content-Type": "application/octet-stream",
            "X-Tensor-Shape": shape_str,
            "X-Tensor-Dtype": dtype_str,
            "X-Tensor-SHA256": sha,
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    return len(raw), (time.perf_counter() - t0) * 1000.0


def _get_tensor(
    client: httpx.Client,
    run_id: str,
    step: int,
    direction: str,
    from_stage: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    timeout_sec: float = 240.0,
) -> tuple[torch.Tensor, int, float]:
    t0 = time.perf_counter()
    resp = client.get(
        f"/api/v1/training/runs/{run_id}/tensors/{step}/{direction}/{from_stage}",
        params={"timeout_sec": min(timeout_sec, 280.0)},
        timeout=timeout_sec + 15.0,
    )
    resp.raise_for_status()
    raw = resp.content
    expected_sha = resp.headers.get("x-tensor-sha256", "")
    if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha:
        raise RuntimeError(f"Corrupt relay tensor at step={step} {direction} s{from_stage}")
    t = _unpack_tensor(
        raw,
        resp.headers["x-tensor-shape"],
        resp.headers.get("x-tensor-dtype", "float16"),
        device,
        compute_dtype,
    )
    return t, len(raw), (time.perf_counter() - t0) * 1000.0


def _load_batches(path: Path, n_steps: int, batch_size: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for s in range(n_steps):
        chunk = [rows[(s * batch_size + b) % len(rows)] for b in range(batch_size)]
        ids = torch.tensor([c["input_ids"] for c in chunk], dtype=torch.long)
        lbl = torch.tensor([c["labels"] for c in chunk], dtype=torch.long)
        batches.append((ids, lbl))
    return batches


def _mem_mb(device: torch.device | None = None) -> float:
    rss = float(psutil.Process(os.getpid()).memory_info().rss) / (1024 * 1024)
    if device is not None and device.type == "mps":
        try:
            mps_mb = float(torch.mps.driver_allocated_memory()) / (1024 * 1024)
            return max(rss, mps_mb)
        except Exception:
            return rss
    return rss


def run_stage(
    coordinator_url: str,
    token: str,
    ca_cert: str | bool,
    run_id: str,
    stage_idx: int,
    num_stages: int,
    shard_path: Path,
    train_data_path: Path | None,
    val_data_path: Path | None,
    steps: int,
    val_steps: int,
    batch_size: int,
    lr: float,
    lora_rank: int,
    lora_alpha: float,
    lora_targets: tuple[str, ...],
    device_str: str,
    dtype_str: str,
    checkpoint_dir: Path,
    upload_checkpoint: bool = True,
    seed: int = 42,
    torch_threads: int = 0,
) -> dict[str, Any]:
    if torch_threads > 0:
        torch.set_num_threads(torch_threads)
    torch.manual_seed(seed + stage_idx * 1000)

    device = torch.device(device_str)
    compute_dtype = torch.float16 if dtype_str == "float16" else (
        torch.bfloat16 if dtype_str == "bfloat16" else torch.float32
    )
    psutil.cpu_percent(interval=None)
    t_load0 = time.perf_counter()
    model = Qwen3StageModel.from_shard(
        shard_path=shard_path,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_targets=lora_targets,
        compute_dtype=compute_dtype,
        device=device,
    )
    load_sec = time.perf_counter() - t_load0
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rss_after_load = _mem_mb(device)
    peak_rss_mb = rss_after_load

    is_first = stage_idx == 0
    is_last = stage_idx == (num_stages - 1)

    train_batches = _load_batches(train_data_path, steps, batch_size) if (is_first or is_last) and train_data_path else []
    val_batches = _load_batches(val_data_path, val_steps, batch_size) if (is_first or is_last) and val_data_path else []

    headers = {"Authorization": f"Bearer {token}"}
    total_bytes_sent = 0
    total_bytes_recv = 0
    total_compute_ms = 0.0
    total_comm_ms = 0.0
    train_losses: list[float] = []
    val_losses_before: list[float] = []
    val_losses_after: list[float] = []
    seq_len = train_batches[0][0].shape[1] if train_batches else 64

    def _sync() -> None:
        if device.type == "mps":
            torch.mps.synchronize()

    def _report_metric(step: int, direction: str, comp_ms: float, comm_ms: float, bsent: int, brecv: int) -> None:
        nonlocal peak_rss_mb
        rss = _mem_mb(device)
        peak_rss_mb = max(peak_rss_mb, rss)
        try:
            client.post(
                f"/api/v1/training/runs/{run_id}/stage-metrics",
                json={
                    "step": step,
                    "stage_idx": stage_idx,
                    "direction": direction,
                    "compute_ms": round(comp_ms, 2),
                    "comm_ms": round(comm_ms, 2),
                    "bytes_sent": bsent,
                    "bytes_recv": brecv,
                    "rss_mb": round(rss, 1),
                    "cpu_percent": float(psutil.cpu_percent(interval=None)),
                    "thermal_pressure": _thermal_pressure(),
                },
                timeout=10.0,
            )
        except Exception as exc:
            print(f"[stage {stage_idx}] warn: metric report failed: {exc}", flush=True)

    def _eval_val(tag_step: int, out_list: list[float]) -> None:
        nonlocal total_bytes_sent, total_bytes_recv, total_compute_ms, total_comm_ms
        model.eval()
        with torch.no_grad():
            for vs in range(val_steps):
                vstep = 100000 + tag_step * 100 + vs
                bsent = 0
                brecv = 0
                comm_ms = 0.0
                t0 = time.perf_counter()
                if is_first:
                    h = model.forward_hidden(input_ids=val_batches[vs][0])
                else:
                    hin, rbytes, rcm = _get_tensor(client, run_id, vstep, "fwd", stage_idx - 1, device, compute_dtype)
                    brecv += rbytes
                    comm_ms += rcm
                    h = model.forward_hidden(hidden_in=hin)
                _sync()
                comp_ms = (time.perf_counter() - t0) * 1000.0
                if not is_last:
                    sbytes, scm = _post_tensor(client, run_id, vstep, "fwd", stage_idx, h)
                    bsent += sbytes
                    comm_ms += scm
                else:
                    t1 = time.perf_counter()
                    vloss = float(model.compute_lm_loss(h, val_batches[vs][1]).item())
                    _sync()
                    comp_ms += (time.perf_counter() - t1) * 1000.0
                    out_list.append(vloss)
                total_bytes_sent += bsent
                total_bytes_recv += brecv
                total_compute_ms += comp_ms
                total_comm_ms += comm_ms
                _report_metric(vstep, "val", comp_ms, comm_ms, bsent, brecv)
        if is_last and out_list:
            avg_val = sum(out_list) / len(out_list)
            client.post(
                f"/api/v1/training/runs/{run_id}/loss",
                json={"kind": "val", "step": tag_step, "loss": avg_val},
                timeout=10.0,
            )

    t_train_start = time.perf_counter()
    with httpx.Client(base_url=coordinator_url.rstrip("/"), verify=ca_cert, headers=headers, timeout=180.0) as client:
        # Pre-training validation loss
        if val_steps > 0:
            _eval_val(0, val_losses_before)

        # Main training loop (real forward -> cross-entropy -> backward -> per-stage AdamW)
        model.train()
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            bsent_f = 0
            brecv_f = 0
            comm_f = 0.0

            t0 = time.perf_counter()
            if is_first:
                ids, _ = train_batches[step]
                h_out = model.forward_hidden(input_ids=ids)
                hin_leaf: torch.Tensor | None = None
            else:
                hin_leaf, brecv_f, comm_f = _get_tensor(
                    client, run_id, step, "fwd", stage_idx - 1, device, compute_dtype
                )
                hin_leaf.requires_grad_(True)
                h_out = model.forward_hidden(hidden_in=hin_leaf)
            _sync()
            fwd_ms = (time.perf_counter() - t0) * 1000.0

            if not is_last:
                bsent_f, scm = _post_tensor(client, run_id, step, "fwd", stage_idx, h_out)
                comm_f += scm
            total_bytes_sent += bsent_f
            total_bytes_recv += brecv_f
            total_compute_ms += fwd_ms
            total_comm_ms += comm_f
            _report_metric(step, "fwd", fwd_ms, comm_f, bsent_f, brecv_f)

            # Backward pass
            bsent_b = 0
            brecv_b = 0
            comm_b = 0.0
            if is_last:
                _, lbl = train_batches[step]
                t1 = time.perf_counter()
                loss = model.compute_lm_loss(h_out, lbl)
                loss_val = float(loss.item())
                loss.backward()
                _sync()
                bwd_ms = (time.perf_counter() - t1) * 1000.0
                train_losses.append(loss_val)
                tps = (batch_size * seq_len) / max((fwd_ms + bwd_ms) / 1000.0, 1e-6)
                client.post(
                    f"/api/v1/training/runs/{run_id}/loss",
                    json={"kind": "train", "step": step, "loss": loss_val, "tokens_per_sec": tps},
                    timeout=10.0,
                )
                print(f"[stage {stage_idx}] step {step+1}/{steps} loss={loss_val:.4f} fwd={fwd_ms:.0f}ms bwd={bwd_ms:.0f}ms mem={_mem_mb(device):.0f}MB", flush=True)
            else:
                grad_from_next, brecv_b, comm_b = _get_tensor(
                    client, run_id, step, "bwd", stage_idx + 1, device, compute_dtype
                )
                t1 = time.perf_counter()
                h_out.backward(grad_from_next)
                _sync()
                bwd_ms = (time.perf_counter() - t1) * 1000.0
                print(f"[stage {stage_idx}] step {step+1}/{steps} fwd={fwd_ms:.0f}ms bwd={bwd_ms:.0f}ms comm={comm_f+comm_b:.0f}ms mem={_mem_mb(device):.0f}MB", flush=True)

            if not is_first and hin_leaf is not None and hin_leaf.grad is not None:
                bsent_b, scm_b = _post_tensor(client, run_id, step, "bwd", stage_idx, hin_leaf.grad)
                comm_b += scm_b

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            del h_out
            if device.type == "mps":
                torch.mps.empty_cache()
            gc.collect()

            total_bytes_sent += bsent_b
            total_bytes_recv += brecv_b
            total_compute_ms += bwd_ms
            total_comm_ms += comm_b
            _report_metric(step, "bwd", bwd_ms, comm_b, bsent_b, brecv_b)

        # Post-training validation loss
        if val_steps > 0:
            _eval_val(steps, val_losses_after)

        # Save LoRA checkpoint (+ optional upload to coordinator artifact store)
        ckpt_path = checkpoint_dir / f"{run_id}_stage{stage_idx}_lora.pt"
        ckpt_info = model.save_lora_checkpoint(ckpt_path, step=steps, optimizer=optimizer)
        if upload_checkpoint:
            payload = ckpt_path.read_bytes()
            up = client.post(
                "/api/v1/artifacts",
                data={
                    "name": ckpt_path.name,
                    "artifact_type": "checkpoint",
                    "expected_sha256": ckpt_info["sha256"],
                },
                files={"file": (ckpt_path.name, payload, "application/octet-stream")},
                timeout=120.0,
            )
            up.raise_for_status()
            client.post(
                f"/api/v1/training/runs/{run_id}/checkpoint",
                json={"stage_idx": stage_idx, "sha256": ckpt_info["sha256"]},
                timeout=10.0,
            )

    train_wall_sec = time.perf_counter() - t_train_start
    return {
        "stage_idx": stage_idx,
        "layer_range": f"{model.layer_start}..{model.layer_end}",
        "device": device_str,
        "dtype": dtype_str,
        "trainable_params": model.trainable_param_count(),
        "load_sec": round(load_sec, 3),
        "total_wall_sec": round(train_wall_sec, 3),
        "compute_sec": round(total_compute_ms / 1000.0, 3),
        "comm_sec": round(total_comm_ms / 1000.0, 3),
        "bytes_sent": total_bytes_sent,
        "bytes_recv": total_bytes_recv,
        "rss_after_load_mb": round(rss_after_load, 1),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "checkpoint": ckpt_info,
        "train_losses": [round(x, 5) for x in train_losses],
        "val_loss_before": round(sum(val_losses_before) / len(val_losses_before), 5) if val_losses_before else None,
        "val_loss_after": round(sum(val_losses_after) / len(val_losses_after), 5) if val_losses_after else None,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MacCluster Pipeline-Parallel QLoRA Stage Worker")
    p.add_argument("--coordinator-url", required=True)
    p.add_argument("--token-file", type=Path, default=None, help="File with bearer token (or worker credentials.json)")
    p.add_argument("--ca-cert", type=str, default=None)
    p.add_argument("--run-id", required=True)
    p.add_argument("--stage-idx", type=int, required=True)
    p.add_argument("--num-stages", type=int, required=True)
    p.add_argument("--shard-path", type=Path, required=True)
    p.add_argument("--train-data", type=Path, default=None)
    p.add_argument("--val-data", type=Path, default=None)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--val-steps", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-targets", default="q_proj,v_proj")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--torch-threads", type=int, default=0)
    p.add_argument("--checkpoint-dir", type=Path, default=Path.home() / ".maccluster/training/checkpoints")
    p.add_argument("--summary-out", type=Path, default=None)
    args = p.parse_args(argv)

    token = os.getenv("MACCLUSTER_TRAIN_TOKEN", "").strip()
    if not token and args.token_file and args.token_file.is_file():
        raw = args.token_file.read_text(encoding="utf-8").strip()
        token = str(json.loads(raw)["worker_token"]) if raw.startswith("{") else raw
    if not token:
        raise SystemExit("ERROR: Provide token via MACCLUSTER_TRAIN_TOKEN or --token-file")

    verify_ca: str | bool = args.ca_cert if args.ca_cert else True
    summary = run_stage(
        coordinator_url=args.coordinator_url,
        token=token,
        ca_cert=verify_ca,
        run_id=args.run_id,
        stage_idx=args.stage_idx,
        num_stages=args.num_stages,
        shard_path=args.shard_path,
        train_data_path=args.train_data,
        val_data_path=args.val_data,
        steps=args.steps,
        val_steps=args.val_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_targets=tuple(x.strip() for x in args.lora_targets.split(",") if x.strip()),
        device_str=args.device,
        dtype_str=args.dtype,
        checkpoint_dir=args.checkpoint_dir,
        torch_threads=args.torch_threads,
    )
    print(json.dumps(summary, indent=2))
    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
