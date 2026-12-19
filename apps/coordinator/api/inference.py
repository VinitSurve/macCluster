"""Local AI inference, NL job planning, troubleshooting, and summary endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from maccluster_protocol import (
    AIPlanRequest,
    AIPlanResponse,
    AITroubleshootRequest,
    AITroubleshootResponse,
    InferenceRequest,
    InferenceResponse,
    JobCreateRequest,
    JobPriority,
    JobResourceRequirements,
)

from ..core.security import AuthPrincipal, require_admin

router = APIRouter(tags=["ai"])


@router.get("/ai/status")
def ai_status(
    request: Request,
    _principal: AuthPrincipal = Depends(require_admin),
) -> dict[str, object]:
    ctx = request.app.state.ctx
    s = ctx.settings.get()
    ok, version, models = ctx.ai_provider.check_health()
    names = [str(m.get("name", "")) for m in models]
    return {
        "provider": ctx.ai_provider.name,
        "base_url": s.ollama_base_url,
        "available": ok,
        "version": version,
        "default_model": s.default_model,
        "default_model_available": s.default_model in names,
        "models": names,
        "offline_mode": not ok,
    }


@router.post("/inference", response_model=InferenceResponse)
async def run_inference(
    req: InferenceRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> InferenceResponse:
    ctx = request.app.state.ctx
    s = ctx.settings.get()
    model = req.model or s.default_model

    if req.dispatch_to_cluster:
        # Check whether an online cluster worker supports this model before queueing
        resources = JobResourceRequirements(
            estimated_ram_mb=6144,
            min_cpu_cores=1,
            required_runtime="ollama",
            required_model=model,
        )
        expl = ctx.jobs.dry_run("ai_inference", resources)
        if expl.selected_node_id is not None:
            job = ctx.jobs.create_job(
                JobCreateRequest(
                    task_type="ai_inference",
                    title=f"Inference: {model}",
                    parameters={
                        "operation": "generate",
                        "model": model,
                        "prompt": req.prompt,
                        "system": req.system,
                        "temperature": req.temperature,
                        "max_tokens": req.max_tokens,
                        "think": req.think,
                    },
                    priority=JobPriority.NORMAL,
                    resources=resources,
                    timeout_sec=int(ctx.config.ai_timeout_sec),
                ),
                actor=principal.actor,
            )
            await ctx.ws_hub.broadcast("job.created", {"job_id": job.job_id, "task_type": "ai_inference"})
            return InferenceResponse(
                model=model,
                provider="cluster_job",
                node_id=expl.selected_node_id,
                job_id=job.job_id,
                response_text=(
                    f"Dispatched to cluster node {expl.selected_node_name} as job {job.job_id}. "
                    "Track live progress and result in Jobs."
                ),
                duration_ms=0.0,
                offline_mode=False,
            )

    # Direct coordinator local Ollama execution (explicit fallback when no Ollama worker is online)
    return ctx.ai_provider.generate(
        model=model,
        prompt=req.prompt,
        system=req.system,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
        think=req.think,
    )


@router.post("/ai/plan", response_model=AIPlanResponse)
def plan_workload(
    req: AIPlanRequest,
    request: Request,
    _principal: AuthPrincipal = Depends(require_admin),
) -> AIPlanResponse:
    ctx = request.app.state.ctx
    allowed = ctx.workloads.task_types()
    return ctx.ai_assistant.plan_job(
        description=req.description,
        allowed_task_types=allowed,
        validate_scheduler=ctx.jobs.dry_run,
        model=req.model,
    )


@router.post("/ai/troubleshoot", response_model=AITroubleshootResponse)
def troubleshoot(
    req: AITroubleshootRequest,
    request: Request,
    _principal: AuthPrincipal = Depends(require_admin),
) -> AITroubleshootResponse:
    ctx = request.app.state.ctx
    parts: list[str] = []
    if req.job_id:
        job = ctx.jobs.get_job(req.job_id)
        if job is not None:
            parts.append(
                f"Job {job.job_id} ({job.task_type}) status={job.status.value} "
                f"error={job.error_message!r} retries={job.retry_count}/{job.max_retries} "
                f"node={job.assigned_node_name or job.assigned_node_id}"
            )
            if job.scheduler_explanation:
                parts.append(f"Scheduler: {job.scheduler_explanation.summary}")
            for log in job.logs[-5:]:
                parts.append(f"Log[{log.level}]: {log.message}")
    if req.node_id:
        node = ctx.nodes.get_node(req.node_id)
        if node is not None:
            parts.append(
                f"Node {node.display_name} status={node.status.value} os={node.os_name}/{node.cpu_arch} "
                f"cpu={node.cpu_percent}% avail_ram={node.available_ram_bytes // (1024**2)}MB "
                f"reserved={node.reserved_ram_bytes // (1024**2)}MB "
                f"heartbeat_age={node.seconds_since_heartbeat}s"
            )
    if not parts:
        nodes = ctx.nodes.list_nodes()
        jobs = ctx.jobs.list_jobs(limit=10)
        parts.append(f"Cluster nodes: {len(nodes)} ({[f'{n.display_name}:{n.status.value}' for n in nodes]})")
        parts.append(f"Recent jobs: {[f'{j.job_id}:{j.status.value}' for j in jobs]}")
    return ctx.ai_assistant.troubleshoot("\n".join(parts), question=req.question)


@router.post("/ai/summary", response_model=AITroubleshootResponse)
def cluster_summary(
    request: Request,
    _principal: AuthPrincipal = Depends(require_admin),
) -> AITroubleshootResponse:
    ctx = request.app.state.ctx
    nodes = ctx.nodes.list_nodes()
    jobs = ctx.jobs.list_jobs(limit=20)
    summary_lines = [
        f"Nodes ({len(nodes)}): "
        + ", ".join(
            f"{n.display_name} [{n.os_name}/{n.cpu_arch}, {n.status.value}, cpu={n.cpu_percent}%, "
            f"ram_avail={n.available_ram_bytes // (1024**2)}/{n.total_ram_bytes // (1024**2)}MB]"
            for n in nodes
        )
    ]
    summary_lines.append(
        f"Jobs (recent {len(jobs)}): "
        + ", ".join(f"{j.task_type}:{j.status.value}({j.duration_sec or '-'}s)" for j in jobs[:10])
    )
    return ctx.ai_assistant.troubleshoot(
        "\n".join(summary_lines),
        question="Write a brief executive summary of cluster health, utilization, and performance.",
    )
