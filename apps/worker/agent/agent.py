"""MacCluster AI cross-platform worker agent loop."""

from __future__ import annotations

import concurrent.futures
import os
import signal
import socket
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import psutil
from maccluster_common.constants import DEFAULT_OLLAMA_URL, PROTOCOL_VERSION, VERSION
from maccluster_common.logging import get_logger
from maccluster_protocol import (
    HeartbeatRequest,
    JobAssignment,
    JobProgressUpdate,
    JobResultSubmission,
    NodeRegisterRequest,
    NodeRegisterResponse,
)
from maccluster_workloads import build_default_registry

from ..backends.ollama_backend import OllamaWorkerBackend
from ..cache.manager import WorkerArtifactCache
from ..discovery.hardware import discover_hardware
from ..execution.runner import WorkloadExecutor
from .state import WorkerIdentity, WorkerStateStore

logger = get_logger(__name__)


@dataclass
class WorkerConfig:
    coordinator_url: str
    data_dir: Path
    display_name: str | None = None
    max_concurrent_jobs: int = 2
    poll_interval_sec: float = 2.0
    max_cache_bytes: int = 10 * 1024 * 1024 * 1024
    ca_cert: Path | None = None
    ollama_url: str = DEFAULT_OLLAMA_URL

    @property
    def verify_ca(self) -> str | bool:
        return str(self.ca_cert) if self.ca_cert else True

    @classmethod
    def from_env(cls) -> WorkerConfig:
        ca_raw = os.getenv("MACCLUSTER_CA_CERT", "").strip()
        return cls(
            coordinator_url=os.getenv("MACCLUSTER_COORDINATOR_URL", "http://127.0.0.1:8780")
            .strip()
            .rstrip("/"),
            data_dir=Path(os.getenv("MACCLUSTER_WORKER_DATA_DIR", "~/.maccluster/worker"))
            .expanduser()
            .resolve(),
            display_name=os.getenv("MACCLUSTER_WORKER_DISPLAY_NAME", "").strip() or None,
            max_concurrent_jobs=int(os.getenv("MACCLUSTER_WORKER_MAX_CONCURRENT_JOBS", "2")),
            poll_interval_sec=float(os.getenv("MACCLUSTER_WORKER_POLL_INTERVAL_SEC", "2.0")),
            max_cache_bytes=int(
                os.getenv("MACCLUSTER_WORKER_MAX_CACHE_BYTES", str(10 * 1024 * 1024 * 1024))
            ),
            ca_cert=Path(ca_raw).expanduser().resolve() if ca_raw else None,
            ollama_url=os.getenv("MACCLUSTER_WORKER_OLLAMA_URL", DEFAULT_OLLAMA_URL).strip(),
        )


def enroll_worker(cfg: WorkerConfig, enrollment_token: str) -> WorkerIdentity:
    store = WorkerStateStore(cfg.data_dir)
    cache = WorkerArtifactCache(store.cache_dir, max_cache_bytes=cfg.max_cache_bytes)
    registry = build_default_registry()
    node_id = store.get_or_create_node_id()
    display_name = cfg.display_name or socket.gethostname()
    hw, local_models = discover_hardware(ollama_url=cfg.ollama_url, data_dir=cfg.data_dir)

    req = NodeRegisterRequest(
        node_id=node_id,
        enrollment_token=enrollment_token.strip(),
        display_name=display_name,
        agent_version=VERSION,
        protocol_version=PROTOCOL_VERSION,
        hardware=hw,
        supported_task_types=registry.task_types(),
        local_models=local_models,
        cached_artifact_hashes=cache.list_hashes(),
        max_concurrent_jobs=cfg.max_concurrent_jobs,
        cache_available_bytes=cache.available_bytes(),
    )
    url = f"{cfg.coordinator_url.rstrip('/')}/api/v1/nodes/register"
    with httpx.Client(timeout=15.0, verify=cfg.verify_ca) as client:
        resp = client.post(url, json=req.model_dump(mode="json"))
        resp.raise_for_status()
        parsed = NodeRegisterResponse.model_validate(resp.json())

    identity = WorkerIdentity(
        node_id=parsed.node_id,
        worker_token=parsed.worker_token,
        coordinator_url=cfg.coordinator_url.rstrip("/"),
        display_name=display_name,
    )
    store.save_credentials(identity)
    logger.info(
        "Enrolled worker %r (%s) with coordinator %s",
        display_name,
        parsed.node_id[:12],
        identity.coordinator_url,
    )
    return identity


class WorkerAgent:
    """Outbound-only worker daemon with heartbeats, concurrent jobs, spool recovery, and clean shutdown."""

    def __init__(self, cfg: WorkerConfig, identity: WorkerIdentity) -> None:
        self.cfg = cfg
        self.identity = identity
        self.store = WorkerStateStore(cfg.data_dir)
        self.cache = WorkerArtifactCache(self.store.cache_dir, max_cache_bytes=cfg.max_cache_bytes)
        self.registry = build_default_registry()
        self.ollama = OllamaWorkerBackend(cfg.ollama_url)
        self.executor = WorkloadExecutor(
            registry=self.registry,
            cache=self.cache,
            coordinator_url=identity.coordinator_url,
            worker_token=identity.worker_token,
            ollama_backend=self.ollama,
            verify_ca=cfg.verify_ca,
        )
        self._stop = threading.Event()
        self._active_lock = threading.Lock()
        self._active_jobs: set[str] = set()
        self._heartbeat_interval = 5.0
        self._headers = {"Authorization": f"Bearer {identity.worker_token}"}

    def stop(self) -> None:
        self._stop.set()

    def _active_job_list(self) -> list[str]:
        with self._active_lock:
            return sorted(self._active_jobs)

    def _flush_spool(self, client: httpx.Client) -> None:
        for path, job_id, submission in self.store.list_spooled_results():
            try:
                resp = client.post(
                    f"{self.identity.coordinator_url}/api/v1/jobs/{job_id}/result",
                    headers=self._headers,
                    json=submission.model_dump(mode="json"),
                )
                if resp.status_code in (200, 404, 409):
                    path.unlink(missing_ok=True)
                    logger.info("Flushed spooled result for %s (status=%d)", job_id, resp.status_code)
            except Exception as exc:
                logger.debug("Deferred spool flush for %s: %s", job_id, exc)
                return  # stop flushing until coordinator is reachable again

    def _send_heartbeat(self, client: httpx.Client) -> None:
        hw, local_models = discover_hardware(ollama_url=self.cfg.ollama_url, data_dir=self.cfg.data_dir)
        vm = psutil.virtual_memory()
        disk_total = sum(d.total_bytes for d in hw.disks)
        disk_avail = sum(d.available_bytes for d in hw.disks)
        try:
            load1 = float(os.getloadavg()[0]) if hasattr(os, "getloadavg") else None
        except OSError:
            load1 = None

        hb = HeartbeatRequest(
            cpu_percent=float(psutil.cpu_percent(interval=None)),
            available_ram_bytes=int(vm.available),
            total_ram_bytes=int(vm.total),
            ram_percent=float(vm.percent),
            disk_available_bytes=disk_avail,
            disk_total_bytes=disk_total,
            active_job_ids=self._active_job_list(),
            load_avg_1m=load1,
            runtimes=hw.runtimes,
            local_models=local_models,
            cached_artifact_hashes=self.cache.list_hashes(),
            cache_used_bytes=self.cache.used_bytes(),
            cache_available_bytes=self.cache.available_bytes(),
        )
        resp = client.post(
            f"{self.identity.coordinator_url}/api/v1/nodes/heartbeat",
            headers=self._headers,
            json=hb.model_dump(mode="json"),
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        self._heartbeat_interval = float(data.get("heartbeat_interval_sec") or 5.0)
        for cancel_id in data.get("cancel_job_ids") or []:
            logger.info("Received cancel request for job %s", cancel_id)
            self.executor.request_cancel(str(cancel_id))

    def _heartbeat_loop(self) -> None:
        backoff = 1.0
        with httpx.Client(timeout=10.0, verify=self.cfg.verify_ca) as client:
            while not self._stop.is_set():
                try:
                    self._send_heartbeat(client)
                    self._flush_spool(client)
                    backoff = 1.0
                    self._stop.wait(timeout=self._heartbeat_interval)
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 401:
                        logger.error("Worker credential rejected/revoked (HTTP 401). Stopping agent.")
                        self._stop.set()
                        return
                    logger.warning("Heartbeat HTTP error: %s; retrying in %.1fs", exc, backoff)
                    self._stop.wait(timeout=backoff)
                    backoff = min(30.0, backoff * 2.0)
                except Exception as exc:
                    logger.warning("Heartbeat failed (%s); reconnecting in %.1fs", exc, backoff)
                    self._stop.wait(timeout=backoff)
                    backoff = min(30.0, backoff * 2.0)

    def _execute_and_report(self, assignment: JobAssignment) -> None:
        def _progress(pct: float, msg: str | None = None) -> None:
            try:
                with httpx.Client(timeout=5.0, verify=self.cfg.verify_ca) as client:
                    resp = client.post(
                        f"{self.identity.coordinator_url}/api/v1/jobs/{assignment.job_id}/progress",
                        headers=self._headers,
                        json=JobProgressUpdate(
                            attempt_id=assignment.attempt_id,
                            progress=max(0.0, min(1.0, pct)),
                            message=msg,
                        ).model_dump(mode="json"),
                    )
                    if resp.status_code == 200 and resp.json().get("cancel_requested"):
                        self.executor.request_cancel(assignment.job_id)
            except Exception as exc:
                logger.debug("Best-effort progress update failed for %s: %s", assignment.job_id, exc)

        try:
            submission: JobResultSubmission = self.executor.run_job(assignment, _progress)
            # Always persist to durable spool BEFORE network upload (zero lost results)
            spool_path = self.store.spool_result(assignment.job_id, submission)
            try:
                with httpx.Client(timeout=20.0, verify=self.cfg.verify_ca) as client:
                    resp = client.post(
                        f"{self.identity.coordinator_url}/api/v1/jobs/{assignment.job_id}/result",
                        headers=self._headers,
                        json=submission.model_dump(mode="json"),
                    )
                    resp.raise_for_status()
                spool_path.unlink(missing_ok=True)
                logger.info(
                    "Finished job %s (success=%s, duration=%.3fs)",
                    assignment.job_id,
                    submission.success,
                    submission.duration_sec or 0.0,
                )
            except Exception as exc:
                logger.warning(
                    "Result upload deferred for %s (saved to spool %s): %s",
                    assignment.job_id,
                    spool_path.name,
                    exc,
                )
        finally:
            with self._active_lock:
                self._active_jobs.discard(assignment.job_id)

    def run(self) -> None:
        # Prime psutil CPU counter
        psutil.cpu_percent(interval=None)

        def _handle_sig(_sig: int, _frame: Any) -> None:
            logger.info("Shutdown signal received; stopping worker gracefully...")
            self.stop()

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, _handle_sig)
            signal.signal(signal.SIGTERM, _handle_sig)

        hb_thread = threading.Thread(target=self._heartbeat_loop, name="mc-heartbeat", daemon=True)
        hb_thread.start()
        logger.info(
            "Worker %r (%s) started; coordinator=%s max_concurrent=%d",
            self.identity.display_name,
            self.identity.node_id[:12],
            self.identity.coordinator_url,
            self.cfg.max_concurrent_jobs,
        )

        backoff = 1.0
        with (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=self.cfg.max_concurrent_jobs, thread_name_prefix="mc-job"
            ) as pool,
            httpx.Client(timeout=10.0, verify=self.cfg.verify_ca) as client,
        ):
            while not self._stop.is_set():
                with self._active_lock:
                    has_slot = len(self._active_jobs) < self.cfg.max_concurrent_jobs
                if not has_slot:
                    self._stop.wait(timeout=0.5)
                    continue
                try:
                    resp = client.post(
                        f"{self.identity.coordinator_url}/api/v1/jobs/poll",
                        headers=self._headers,
                    )
                    if resp.status_code == 204:
                        backoff = 1.0
                        self._stop.wait(timeout=self.cfg.poll_interval_sec)
                        continue
                    if resp.status_code == 401:
                        logger.error("Worker credential revoked during poll (HTTP 401). Exiting.")
                        self._stop.set()
                        break
                    resp.raise_for_status()
                    assignment = JobAssignment.model_validate(resp.json())
                    with self._active_lock:
                        self._active_jobs.add(assignment.job_id)
                    logger.info("Accepted job %s (%s)", assignment.job_id, assignment.task_type)
                    pool.submit(self._execute_and_report, assignment)
                    backoff = 1.0
                except Exception as exc:
                    logger.warning("Job poll failed (%s); retrying in %.1fs", exc, backoff)
                    self._stop.wait(timeout=backoff)
                    backoff = min(30.0, backoff * 2.0)

        hb_thread.join(timeout=5.0)
        logger.info("Worker stopped cleanly.")
