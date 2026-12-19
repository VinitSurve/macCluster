"""Optimized pipeline-parallel Qwen3-8B QLoRA stage worker (sync + 1F1B + async comm + dequant cache)."""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
import platform
import subprocess
import time
from collections import deque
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


def _mem_mb(device: torch.device | None = None) -> float:
    rss = float(psutil.Process(os.getpid()).memory_info().rss) / (1024 * 1024)
    if device is not None and device.type == "mps":
        try:
            return max(rss, float(torch.mps.driver_allocated_memory()) / (1024 * 1024))
        except Exception:
            return rss
    return rss


def _mps_mem_snapshot(device: torch.device) -> tuple[float, float]:
    if device.type != "mps":
        return 0.0, 0.0
    try:
        return (
            float(torch.mps.current_allocated_memory()) / (1024 * 1024),
            float(torch.mps.driver_allocated_memory()) / (1024 * 1024),
        )
    except Exception:
        return 0.0, 0.0


def _pack_tensor_fp16(t: torch.Tensor) -> tuple[bytes, str, str, str]:
    arr = t.detach().to("cpu", dtype=torch.float16).contiguous().numpy()
    raw = arr.tobytes()
    return raw, ",".join(str(d) for d in arr.shape), "float16", hashlib.sha256(raw).hexdigest()


def _unpack_tensor(
    raw: bytes, shape_str: str, dtype_str: str, device: torch.device, compute_dtype: torch.dtype
) -> torch.Tensor:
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
    raw: bytes,
    shape_str: str,
    dtype_str: str,
    sha: str,
) -> tuple[int, float]:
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
        batches.append(
            (
                torch.tensor([c["input_ids"] for c in chunk], dtype=torch.long),
                torch.tensor([c["labels"] for c in chunk], dtype=torch.long),
            )
        )
    return batches


def run_stage(
    coordinator_url: str,
    token: str,
    ca_cert: str | bool,
    run_id: str,
    stage_idx: int,
    num_stages: int,
    shard_paths: list[Path],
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
    schedule: str = "1f1b",
    grad_accum: int = 0,
    cache_dequant: bool = False,
    async_comm: bool = True,
    layer_start: int | None = None,
    layer_end: int | None = None,
    upload_checkpoint: bool = True,
    seed: int = 42,
    torch_threads: int = 0,
    sync_barrier: bool = True,
) -> dict[str, Any]:
    if torch_threads > 0:
        torch.set_num_threads(torch_threads)
    torch.manual_seed(seed + stage_idx * 1000)

    device = torch.device(device_str)
    compute_dtype = (
        torch.float16
        if dtype_str == "float16"
        else (torch.bfloat16 if dtype_str == "bfloat16" else torch.float32)
    )
    psutil.cpu_percent(interval=None)
    t_load0 = time.perf_counter()
    model = Qwen3StageModel.from_shard(
        shard_path=shard_paths if len(shard_paths) > 1 else shard_paths[0],
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_targets=lora_targets,
        compute_dtype=compute_dtype,
        device=device,
        cache_dequant=cache_dequant,
        layer_start=layer_start,
        layer_end=layer_end,
    )
    load_sec = time.perf_counter() - t_load0
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    rss_after_load = _mem_mb(device)
    peak_mem_mb = rss_after_load
    mps_cur_after, mps_drv_after = _mps_mem_snapshot(device)
    peak_mps_cur = mps_cur_after
    peak_mps_drv = mps_drv_after

    is_first = stage_idx == 0
    is_last = stage_idx == (num_stages - 1)
    effective_accum = steps if (schedule == "1f1b" and grad_accum <= 0) else max(1, grad_accum)

    train_batches = _load_batches(train_data_path, steps, batch_size) if (is_first or is_last) and train_data_path else []
    val_batches = _load_batches(val_data_path, val_steps, batch_size) if (is_first or is_last) and val_data_path else []
    seq_len = train_batches[0][0].shape[1] if train_batches else 64

    headers = {"Authorization": f"Bearer {token}"}
    total_bytes_sent = 0
    total_bytes_recv = 0
    total_compute_ms = 0.0
    total_wait_ms = 0.0
    total_send_ms = 0.0
    train_losses: list[float] = []
    val_losses_before: list[float] = []
    val_losses_after: list[float] = []
    pure_fwd_ms_list: list[float] = []
    pure_bwd_ms_list: list[float] = []

    def _sync() -> None:
        if device.type == "mps":
            torch.mps.synchronize()

    def _sample_mem() -> float:
        nonlocal peak_mem_mb, peak_mps_cur, peak_mps_drv
        mem = _mem_mb(device)
        peak_mem_mb = max(peak_mem_mb, mem)
        cur, drv = _mps_mem_snapshot(device)
        peak_mps_cur = max(peak_mps_cur, cur)
        peak_mps_drv = max(peak_mps_drv, drv)
        return mem

    # Separate keep-alive HTTP clients (strictly one client per thread for thread safety)
    send_client = httpx.Client(
        base_url=coordinator_url.rstrip("/"), verify=ca_cert, headers=headers, timeout=180.0
    )
    main_client = httpx.Client(
        base_url=coordinator_url.rstrip("/"), verify=ca_cert, headers=headers, timeout=300.0
    )
    sender_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_sends: list[concurrent.futures.Future[tuple[int, float]]] = []

    def _enqueue_send(step: int, direction: str, tensor: torch.Tensor) -> None:
        nonlocal total_bytes_sent, total_send_ms
        raw, shape_str, dtype_str_p, sha = _pack_tensor_fp16(tensor)
        if async_comm:
            fut = sender_pool.submit(
                _post_tensor, send_client, run_id, step, direction, stage_idx, raw, shape_str, dtype_str_p, sha
            )
            pending_sends.append(fut)
            # Drain completed sends without blocking
            still_running: list[concurrent.futures.Future[tuple[int, float]]] = []
            for f in pending_sends:
                if f.done():
                    bs, sm = f.result()
                    total_bytes_sent += bs
                    total_send_ms += sm
                else:
                    still_running.append(f)
            pending_sends[:] = still_running
        else:
            bs, sm = _post_tensor(send_client, run_id, step, direction, stage_idx, raw, shape_str, dtype_str_p, sha)
            total_bytes_sent += bs
            total_send_ms += sm

    def _flush_sends() -> None:
        nonlocal total_bytes_sent, total_send_ms
        for f in pending_sends:
            bs, sm = f.result()
            total_bytes_sent += bs
            total_send_ms += sm
        pending_sends.clear()

    def _report_metric(step: int, direction: str, comp_ms: float, wait_ms: float, bsent: int, brecv: int) -> None:
        mem = _sample_mem()
        try:
            main_client.post(
                f"/api/v1/training/runs/{run_id}/stage-metrics",
                json={
                    "step": step,
                    "stage_idx": stage_idx,
                    "direction": direction,
                    "compute_ms": round(comp_ms, 2),
                    "comm_ms": round(wait_ms, 2),
                    "bytes_sent": bsent,
                    "bytes_recv": brecv,
                    "rss_mb": round(mem, 1),
                    "cpu_percent": float(psutil.cpu_percent(interval=None)),
                    "thermal_pressure": _thermal_pressure(),
                },
                timeout=10.0,
            )
        except Exception as exc:
            print(f"[stage {stage_idx}] warn: metric report failed: {exc}", flush=True)

    def _barrier_sync() -> None:
        """Synchronize all stages before starting wall-clock measurement (zero GUI-launch skew)."""
        if not sync_barrier or num_stages <= 1:
            return
        bstep = 900000
        if is_first:
            raw, sh, dt, sha = _pack_tensor_fp16(torch.ones(1, dtype=torch.float16))
            _post_tensor(main_client, run_id, bstep, "fwd", stage_idx, raw, sh, dt, sha)
            _get_tensor(main_client, run_id, bstep, "bwd", stage_idx + 1, device, compute_dtype, timeout_sec=280.0)
        elif is_last:
            _get_tensor(main_client, run_id, bstep, "fwd", stage_idx - 1, device, compute_dtype, timeout_sec=280.0)
            raw, sh, dt, sha = _pack_tensor_fp16(torch.ones(1, dtype=torch.float16))
            _post_tensor(main_client, run_id, bstep, "bwd", stage_idx, raw, sh, dt, sha)
        else:
            _get_tensor(main_client, run_id, bstep, "fwd", stage_idx - 1, device, compute_dtype, timeout_sec=280.0)
            raw, sh, dt, sha = _pack_tensor_fp16(torch.ones(1, dtype=torch.float16))
            _post_tensor(main_client, run_id, bstep, "fwd", stage_idx, raw, sh, dt, sha)
            _get_tensor(main_client, run_id, bstep, "bwd", stage_idx + 1, device, compute_dtype, timeout_sec=280.0)
            _post_tensor(main_client, run_id, bstep, "bwd", stage_idx, raw, sh, dt, sha)

    def _eval_val(tag_step: int, out_list: list[float]) -> None:
        nonlocal total_bytes_recv, total_compute_ms, total_wait_ms
        model.eval()
        with torch.no_grad():
            for vs in range(val_steps):
                vstep = 100000 + tag_step * 100 + vs
                wait_ms = 0.0
                brecv = 0
                if is_first:
                    t0 = time.perf_counter()
                    h = model.forward_hidden(input_ids=val_batches[vs][0])
                    _sync()
                    comp_ms = (time.perf_counter() - t0) * 1000.0
                else:
                    hin, brecv, wait_ms = _get_tensor(main_client, run_id, vstep, "fwd", stage_idx - 1, device, compute_dtype)
                    t0 = time.perf_counter()
                    h = model.forward_hidden(hidden_in=hin)
                    _sync()
                    comp_ms = (time.perf_counter() - t0) * 1000.0
                if not is_last:
                    _enqueue_send(vstep, "fwd", h)
                else:
                    t1 = time.perf_counter()
                    vloss = float(model.compute_lm_loss(h, val_batches[vs][1]).item())
                    _sync()
                    comp_ms += (time.perf_counter() - t1) * 1000.0
                    out_list.append(vloss)
                total_bytes_recv += brecv
                total_compute_ms += comp_ms
                total_wait_ms += wait_ms
                _report_metric(vstep, "val", comp_ms, wait_ms, 0, brecv)
        _flush_sends()
        if is_last and out_list:
            main_client.post(
                f"/api/v1/training/runs/{run_id}/loss",
                json={"kind": "val", "step": tag_step, "loss": sum(out_list) / len(out_list)},
                timeout=10.0,
            )

    def _run_forward(m: int) -> tuple[torch.Tensor, torch.Tensor | None, float, float, int]:
        nonlocal total_bytes_recv, total_compute_ms, total_wait_ms
        brecv = 0
        wait_ms = 0.0
        if is_first:
            ids, _ = train_batches[m]
            t0 = time.perf_counter()
            h_out = model.forward_hidden(input_ids=ids)
            _sync()
            fwd_ms = (time.perf_counter() - t0) * 1000.0
            hin_leaf: torch.Tensor | None = None
        else:
            hin_leaf, brecv, wait_ms = _get_tensor(main_client, run_id, m, "fwd", stage_idx - 1, device, compute_dtype)
            hin_leaf.requires_grad_(True)
            t0 = time.perf_counter()
            h_out = model.forward_hidden(hidden_in=hin_leaf)
            _sync()
            fwd_ms = (time.perf_counter() - t0) * 1000.0

        if not is_last:
            _enqueue_send(m, "fwd", h_out)
        total_bytes_recv += brecv
        total_compute_ms += fwd_ms
        total_wait_ms += wait_ms
        pure_fwd_ms_list.append(fwd_ms)
        _report_metric(m, "fwd", fwd_ms, wait_ms, 0, brecv)
        return h_out, hin_leaf, fwd_ms, wait_ms, brecv

    def _run_backward(m: int, h_out: torch.Tensor, hin_leaf: torch.Tensor | None, scale_div: int) -> float:
        nonlocal total_bytes_recv, total_compute_ms, total_wait_ms
        brecv = 0
        wait_ms = 0.0
        if is_last:
            _, lbl = train_batches[m]
            t1 = time.perf_counter()
            loss = model.compute_lm_loss(h_out, lbl)
            loss_val = float(loss.item())
            (loss / float(scale_div)).backward()
            _sync()
            bwd_ms = (time.perf_counter() - t1) * 1000.0
            train_losses.append(loss_val)
            fwd_ref = pure_fwd_ms_list[m] if m < len(pure_fwd_ms_list) else pure_fwd_ms_list[-1]
            tps = (batch_size * seq_len) / max((fwd_ref + bwd_ms) / 1000.0, 1e-6)
            main_client.post(
                f"/api/v1/training/runs/{run_id}/loss",
                json={"kind": "train", "step": m, "loss": loss_val, "tokens_per_sec": tps},
                timeout=10.0,
            )
            print(f"[stage {stage_idx}] mb {m+1}/{steps} loss={loss_val:.4f} bwd={bwd_ms:.0f}ms mem={_mem_mb(device):.0f}MB", flush=True)
        else:
            grad_next, brecv, wait_ms = _get_tensor(main_client, run_id, m, "bwd", stage_idx + 1, device, compute_dtype)
            t1 = time.perf_counter()
            h_out.backward(grad_next)
            _sync()
            bwd_ms = (time.perf_counter() - t1) * 1000.0
            print(f"[stage {stage_idx}] mb {m+1}/{steps} bwd={bwd_ms:.0f}ms wait={wait_ms:.0f}ms mem={_mem_mb(device):.0f}MB", flush=True)

        if not is_first and hin_leaf is not None and hin_leaf.grad is not None:
            _enqueue_send(m, "bwd", hin_leaf.grad)
        total_bytes_recv += brecv
        total_compute_ms += bwd_ms
        total_wait_ms += wait_ms
        pure_bwd_ms_list.append(bwd_ms)
        _report_metric(m, "bwd", bwd_ms, wait_ms, 0, brecv)
        return bwd_ms

    try:
        _barrier_sync()
        t_wall_start = time.perf_counter()

        if val_steps > 0:
            _eval_val(0, val_losses_before)

        model.train()
        t_train_only_start = time.perf_counter()
        if schedule == "1f1b":
            # True 1F1B schedule over `steps` micro-batches with `grad_accum=effective_accum`
            num_warmup = min(steps, num_stages - stage_idx)
            saved: deque[tuple[int, torch.Tensor, torch.Tensor | None]] = deque()
            optimizer.zero_grad(set_to_none=True)
            next_fwd = 0
            next_bwd = 0

            # Warmup phase: fill the pipeline
            for _ in range(num_warmup):
                h_out, hin_leaf, _, _, _ = _run_forward(next_fwd)
                saved.append((next_fwd, h_out, hin_leaf))
                next_fwd += 1

            # Steady-state 1F1B phase
            while next_fwd < steps:
                bm, h_b, hin_b = saved.popleft()
                _run_backward(bm, h_b, hin_b, effective_accum)
                del h_b, hin_b
                next_bwd += 1
                if next_bwd % effective_accum == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                h_out, hin_leaf, _, _, _ = _run_forward(next_fwd)
                saved.append((next_fwd, h_out, hin_leaf))
                next_fwd += 1

            # Cooldown phase: drain remaining backwards
            while saved:
                bm, h_b, hin_b = saved.popleft()
                _run_backward(bm, h_b, hin_b, effective_accum)
                del h_b, hin_b
                next_bwd += 1
                if next_bwd % effective_accum == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            if next_bwd % effective_accum != 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        else:
            # Synchronous per-step schedule (`M=1`)
            for m in range(steps):
                optimizer.zero_grad(set_to_none=True)
                h_out, hin_leaf, _, _, _ = _run_forward(m)
                _run_backward(m, h_out, hin_leaf, 1)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                del h_out, hin_leaf
                if device.type == "mps":
                    torch.mps.empty_cache()

        _flush_sends()
        train_only_sec = time.perf_counter() - t_train_only_start
        if device.type == "mps":
            torch.mps.empty_cache()
        gc.collect()

        if val_steps > 0:
            _eval_val(steps, val_losses_after)

        total_wall_sec = time.perf_counter() - t_wall_start
        ckpt_path = checkpoint_dir / f"{run_id}_stage{stage_idx}_lora.pt"
        ckpt_info = model.save_lora_checkpoint(ckpt_path, step=steps, optimizer=optimizer)
        if upload_checkpoint:
            payload = ckpt_path.read_bytes()
            up = main_client.post(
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
            main_client.post(
                f"/api/v1/training/runs/{run_id}/checkpoint",
                json={"stage_idx": stage_idx, "sha256": ckpt_info["sha256"]},
                timeout=10.0,
            )
    finally:
        sender_pool.shutdown(wait=True)
        send_client.close()
        main_client.close()

    return {
        "stage_idx": stage_idx,
        "layer_range": f"{model.layer_start}..{model.layer_end}",
        "schedule": schedule,
        "grad_accum": effective_accum,
        "cache_dequant": cache_dequant,
        "async_comm": async_comm,
        "torch_threads": torch_threads,
        "device": device_str,
        "dtype": dtype_str,
        "trainable_params": model.trainable_param_count(),
        "load_sec": round(load_sec, 3),
        "train_only_sec": round(train_only_sec, 3),
        "total_wall_sec": round(total_wall_sec, 3),
        "tokens_per_sec_train": round((steps * batch_size * seq_len) / max(train_only_sec, 1e-6), 3),
        "pure_compute_sec": round(total_compute_ms / 1000.0, 3),
        "avg_pure_fwd_ms": round(sum(pure_fwd_ms_list) / max(len(pure_fwd_ms_list), 1), 1),
        "avg_pure_bwd_ms": round(sum(pure_bwd_ms_list) / max(len(pure_bwd_ms_list), 1), 1),
        "wait_recv_sec": round(total_wait_ms / 1000.0, 3),
        "send_post_sec": round(total_send_ms / 1000.0, 3),
        "bytes_sent": total_bytes_sent,
        "bytes_recv": total_bytes_recv,
        "rss_after_load_mb": round(rss_after_load, 1),
        "peak_mem_mb": round(peak_mem_mb, 1),
        "mps_cur_after_load_mb": round(mps_cur_after, 1),
        "mps_drv_after_load_mb": round(mps_drv_after, 1),
        "peak_mps_cur_mb": round(peak_mps_cur, 1),
        "peak_mps_drv_mb": round(peak_mps_drv, 1),
        "checkpoint": ckpt_info,
        "train_losses": [round(x, 5) for x in train_losses],
        "val_loss_before": round(sum(val_losses_before) / len(val_losses_before), 5) if val_losses_before else None,
        "val_loss_after": round(sum(val_losses_after) / len(val_losses_after), 5) if val_losses_after else None,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MacCluster Pipeline-Parallel QLoRA Stage Worker")
    p.add_argument("--coordinator-url", required=True)
    p.add_argument("--token-file", type=Path, default=None)
    p.add_argument("--ca-cert", type=str, default=None)
    p.add_argument("--run-id", required=True)
    p.add_argument("--stage-idx", type=int, required=True)
    p.add_argument("--num-stages", type=int, required=True)
    p.add_argument("--shard-path", type=str, required=True, help="Single path or comma-separated shard paths")
    p.add_argument("--layer-start", type=int, default=None)
    p.add_argument("--layer-end", type=int, default=None)
    p.add_argument("--train-data", type=Path, default=None)
    p.add_argument("--val-data", type=Path, default=None)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--val-steps", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-targets", default="q_proj,v_proj")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--schedule", default="1f1b", choices=["sync", "1f1b"])
    p.add_argument("--grad-accum", type=int, default=0)
    p.add_argument("--cache-dequant", action="store_true")
    p.add_argument("--no-async-comm", action="store_true")
    p.add_argument("--no-barrier", action="store_true")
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

    shard_paths = [Path(x.strip()) for x in args.shard_path.split(",") if x.strip()]
    summary = run_stage(
        coordinator_url=args.coordinator_url,
        token=token,
        ca_cert=args.ca_cert if args.ca_cert else True,
        run_id=args.run_id,
        stage_idx=args.stage_idx,
        num_stages=args.num_stages,
        shard_paths=shard_paths,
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
        schedule=args.schedule,
        grad_accum=args.grad_accum,
        cache_dequant=args.cache_dequant,
        async_comm=not args.no_async_comm,
        layer_start=args.layer_start,
        layer_end=args.layer_end,
        torch_threads=args.torch_threads,
        sync_barrier=not args.no_barrier,
    )
    print(json.dumps(summary, indent=2))
    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
