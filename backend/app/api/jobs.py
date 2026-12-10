"""Queue endpoints: create / list / inspect / cancel / reprioritize jobs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from ..backends.base import ModelDescriptor
from ..backends.registry import ModelRegistry
from ..backends.video_diffusers import family_video_default, framepack_output_frames
from ..config import settings
from ..core.arbiter import GpuArbiter
from ..core.enums import EventType, JobStatus, JobType, ModelFamily
from ..core.events import EventBus
from ..core.scheduler import Worker, plan_queue
from ..schemas import JobCreate, JobOut, PriorityUpdate, QueueReorderIn
from ..services import gallery_service, model_compatibility, prompt_service, queue_service
from ..services.image_quantization import default_image_quant, image_quant_descriptor, image_quant_options
from ..util import sysmon
from ..util import uploads as uploads_util
from .contracts import ERROR_RESPONSES, QueuePlanOut, QueueReorderOut, RemovedOut
from .deps import get_arbiter, get_bus, get_registry, get_session, get_worker

router = APIRouter(
    prefix="/api/jobs",
    tags=["jobs"],
    responses=ERROR_RESPONSES,
)

MAX_JOBS_PER_REQUEST = 100


def _validate_model(registry: ModelRegistry, payload: JobCreate) -> ModelDescriptor:
    try:
        desc = registry.get_descriptor(payload.model_id)
    except KeyError:
        raise HTTPException(404, f"unknown model_id: {payload.model_id}")
    if desc.job_type != payload.type:
        raise HTTPException(400, f"model '{desc.id}' is {desc.job_type.value}, not {payload.type.value}")
    if payload.type is JobType.IMAGE:
        quant = payload.params.get("image_quant")
        if quant is None and image_quant_options(desc):
            quant = default_image_quant(desc)
        if quant is not None:
            try:
                desc = image_quant_descriptor(desc, quant)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            # Capture the choice now. Editing defaults must not change the
            # precision of an already queued job or its reproducibility.
            payload.params = {**payload.params, "image_quant": quant}
    try:
        model_compatibility.require_model_available(desc)
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    return desc


def _normalize_loras(registry: ModelRegistry, desc: ModelDescriptor, payload: JobCreate) -> None:
    raw = payload.params.get("loras")
    if payload.type is not JobType.IMAGE or not raw:
        return
    if not isinstance(raw, list):
        raise HTTPException(400, "params.loras must be a list")

    public_loras: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str):
            lora_id = item
            weight = 1.0
        elif isinstance(item, dict):
            lora_id = item.get("id")
            weight = item.get("weight", 1.0)
        else:
            raise HTTPException(400, "each LoRA must be an id string or object")
        if not isinstance(lora_id, str) or not lora_id:
            raise HTTPException(400, "each LoRA needs an id")
        try:
            weight = float(weight)
        except (TypeError, ValueError):
            raise HTTPException(400, f"invalid LoRA weight for {lora_id!r}")
        if weight < -2.0 or weight > 2.0:
            raise HTTPException(400, f"LoRA weight for {lora_id!r} must be between -2 and 2")
        try:
            lora = registry.get_lora(lora_id)
        except KeyError:
            raise HTTPException(404, f"unknown LoRA id: {lora_id}")
        if lora.family is not None and desc.family is not lora.family:
            raise HTTPException(
                400,
                f"LoRA '{lora.name}' targets {lora.family.value}, "
                f"but model '{desc.name}' is {desc.family.value}",
            )
        public_loras.append(
            {
                "id": lora.id,
                "name": lora.name,
                "family": lora.family.value if lora.family else None,
                "weight": weight,
            }
        )

    params = dict(payload.params)
    params["loras"] = public_loras
    payload.params = params


def _normalize_image_params(desc: ModelDescriptor, payload: JobCreate) -> None:
    """Reject invalid image modes and missing upload tokens before model load."""

    if payload.type is not JobType.IMAGE:
        return
    params = payload.params
    init_image = params.get("init_image")
    mask_image = params.get("mask_image")
    control_image = params.get("control_image")
    mode = str(params.get("edit_mode") or ("inpaint" if mask_image else "img2img"))

    if mask_image and not init_image:
        raise HTTPException(400, "params.mask_image requires params.init_image")

    edit_families = {
        ModelFamily.ANIMA,
        ModelFamily.SDXL,
        ModelFamily.FLUX,
        ModelFamily.FLUX2,
        ModelFamily.QWEN_IMAGE,
        ModelFamily.QWEN_IMAGE_EDIT,
        ModelFamily.Z_IMAGE,
        ModelFamily.FLUX_KONTEXT,
    }
    if (init_image or mask_image) and desc.family not in edit_families:
        raise HTTPException(400, "this model family does not support image editing")
    if mask_image and desc.family is ModelFamily.ANIMA:
        raise HTTPException(400, "Anima supports img2img but not inpainting")
    if mode == "outpaint" and not init_image:
        raise HTTPException(400, "outpainting requires params.init_image")
    if mode == "outpaint" and desc.family is ModelFamily.ANIMA:
        raise HTTPException(400, "Anima does not support outpainting")

    instruction_families = {ModelFamily.QWEN_IMAGE_EDIT, ModelFamily.FLUX_KONTEXT}
    if desc.family in instruction_families:
        if not init_image:
            raise HTTPException(400, "instruction-edit models require params.init_image")
        if mask_image or mode in {"inpaint", "outpaint"}:
            raise HTTPException(400, "instruction-edit models do not use an inpaint mask")
    if control_image and desc.family is not ModelFamily.SDXL:
        raise HTTPException(400, "ControlNet is currently supported only for SDXL models")

    for key, token in (
        ("init_image", init_image),
        ("mask_image", mask_image),
        ("control_image", control_image),
    ):
        if token:
            source = uploads_util.resolve_upload(token)
            if source is None or not source.is_file():
                raise HTTPException(400, f"params.{key} was not found; upload it again")


async def _normalize_upscale_source(session: AsyncSession, payload: JobCreate) -> None:
    if payload.type is not JobType.UPSCALE:
        return
    image_id = payload.params.get("image_id")
    if not isinstance(image_id, str) or not image_id:
        raise HTTPException(400, "params.image_id is required for upscale jobs")
    image = await gallery_service.get_image(session, image_id)
    if image is None:
        raise HTTPException(404, f"unknown image_id: {image_id}")
    scale = payload.params.get("scale", 2)
    try:
        scale = int(scale)
    except (TypeError, ValueError):
        raise HTTPException(400, "params.scale must be 2 or 4")
    if scale not in (2, 4):
        raise HTTPException(400, "params.scale must be 2 or 4")
    params = dict(payload.params)
    params.update(
        {
            "image_id": image.id,
            "scale": scale,
            "_source_path": image.path,
            "source_width": image.width,
            "source_height": image.height,
        }
    )
    payload.params = params


def _normalize_video_params(registry: ModelRegistry, desc: ModelDescriptor, payload: JobCreate) -> None:
    if payload.type is not JobType.VIDEO:
        return

    def integer(key: str, default: int, minimum: int, maximum: int) -> int:
        try:
            value = int(payload.params.get(key, default))
        except (TypeError, ValueError):
            raise HTTPException(400, f"params.{key} must be an integer")
        return max(minimum, min(maximum, value))

    width = integer(
        "width",
        int(family_video_default(desc.family, "width", settings.video_default_width)),
        256,
        settings.video_max_width,
    )
    height = integer(
        "height",
        int(family_video_default(desc.family, "height", settings.video_default_height)),
        256,
        settings.video_max_height,
    )
    width = max(256, width // 32 * 32)
    height = max(256, height // 32 * 32)
    frames = integer(
        "frames",
        int(family_video_default(desc.family, "frames", settings.video_default_frames)),
        9,
        settings.video_max_frames,
    )
    latent_window_size = integer(
        "latent_window_size",
        int(family_video_default(desc.family, "latent_window_size", 9)),
        3,
        17,
    )
    if desc.family is not ModelFamily.HUNYUAN_VIDEO:
        temporal = 8 if desc.family is ModelFamily.LTX_VIDEO else 4
        frames = max(temporal + 1, (frames - 1) // temporal * temporal + 1)
    fps = integer("fps", int(family_video_default(desc.family, "fps", settings.video_default_fps)), 4, 30)
    steps = integer(
        "steps", int(family_video_default(desc.family, "steps", settings.video_default_steps)), 1, 80
    )
    mode = str(payload.params.get("mode") or ("i2v" if payload.params.get("init_image") else "t2v"))
    if mode not in {"t2v", "i2v"}:
        raise HTTPException(400, "params.mode must be t2v or i2v")
    if desc.family is ModelFamily.HUNYUAN_VIDEO and mode != "i2v":
        raise HTTPException(400, "FramePack Hunyuan video requires image-to-video and a source frame")
    if desc.family is ModelFamily.COGVIDEO and mode == "i2v":
        raise HTTPException(400, "CogVideoX fallback is text-to-video only")
    init_image = payload.params.get("init_image")
    if mode == "i2v":
        if not isinstance(init_image, str) or not init_image:
            raise HTTPException(400, "params.init_image is required for image-to-video")
        source = uploads_util.resolve_upload(init_image)
        if source is None or not source.is_file():
            raise HTTPException(400, "image-to-video source image was not found; upload it again")

    params = dict(payload.params)
    params.update(
        {
            "mode": mode,
            "width": width,
            "height": height,
            "frames": frames,
            "fps": fps,
            "steps": steps,
        }
    )
    if desc.family is ModelFamily.HUNYUAN_VIDEO:
        params["latent_window_size"] = latent_window_size
    payload.params = params

    if settings.stub_mode:
        return
    existing = registry.peek_backend(desc.id)
    decision = sysmon.video_job_budget(
        desc.family,
        desc.size_bytes,
        desc.quant,
        desc.id,
        width=width,
        height=height,
        frames=framepack_output_frames(frames, latent_window_size)
        if desc.family is ModelFamily.HUNYUAN_VIDEO
        else frames,
        model_loaded=bool(existing and existing.loaded),
    )
    if decision["ok"]:
        return
    details = []
    if not decision["ram_ok"]:
        details.append(
            f"RAM peak ~{decision['ram_need_gb']:.1f} GB, available {decision['ram_available_gb']:.1f} GB"
        )
    if not decision["vram_ok"]:
        details.append(
            f"VRAM peak ~{decision['vram_need_gb']:.1f} GB, card {decision['vram_total_gb']:.1f} GB"
        )
    raise HTTPException(
        409,
        "This clip would exceed the safe decode budget (" + "; ".join(details) + "). "
        "Use a smaller resolution or fewer frames.",
    )


@router.post("", response_model=list[JobOut])
async def create_jobs(
    payloads: list[JobCreate],
    session: AsyncSession = Depends(get_session),
    registry: ModelRegistry = Depends(get_registry),
    bus: EventBus = Depends(get_bus),
    worker: Worker = Depends(get_worker),
) -> list[JobOut]:
    """Accept a *batch* of jobs in one call (the core 'throw a batch in' flow)."""
    if not payloads:
        raise HTTPException(400, "no jobs provided")
    if len(payloads) > MAX_JOBS_PER_REQUEST:
        raise HTTPException(400, f"at most {MAX_JOBS_PER_REQUEST} jobs may be queued at once")
    created = []
    for payload in payloads:
        desc = _validate_model(registry, payload)
        _normalize_image_params(desc, payload)
        _normalize_loras(registry, desc, payload)
        await _normalize_upscale_source(session, payload)
        _normalize_video_params(registry, desc, payload)
        job = await queue_service.create_job(session, payload)
        created.append(job)
    await session.commit()
    for job in created:
        bus.emit(EventType.JOB_CREATED, job_id=job.id, job_type=job.type.value)
    from ..services.voice_engine import realtime  # noqa: PLC0415

    if not realtime.session_active():
        worker.notify()
    return [JobOut.model_validate(j) for j in created]


class ExpandRequest(BaseModel):
    idea: str
    model_id: str
    style: str | None = None
    priority: int = 0


@router.post("/expand", response_model=JobOut)
async def expand_idea(
    body: ExpandRequest,
    session: AsyncSession = Depends(get_session),
    registry: ModelRegistry = Depends(get_registry),
    bus: EventBus = Depends(get_bus),
    worker: Worker = Depends(get_worker),
) -> JobOut:
    """Queue an LLM job that expands a short idea into a rich image prompt.
    Tokens stream over the WebSocket as ``llm.token`` events for this job id."""
    payload = JobCreate(
        type=JobType.LLM,
        model_id=body.model_id,
        params=prompt_service.build_expansion_params(body.idea, style=body.style),
        priority=body.priority,
    )
    _validate_model(registry, payload)
    job = await queue_service.create_job(session, payload)
    await session.commit()
    bus.emit(EventType.JOB_CREATED, job_id=job.id, job_type=job.type.value)
    worker.notify()
    return JobOut.model_validate(job)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model_id: str
    messages: list[ChatMessage]
    system: str | None = None
    temperature: float = 0.8
    max_tokens: int = 4096
    priority: int = 0


@router.post("/chat", response_model=JobOut)
async def chat(
    body: ChatRequest,
    session: AsyncSession = Depends(get_session),
    registry: ModelRegistry = Depends(get_registry),
    bus: EventBus = Depends(get_bus),
    worker: Worker = Depends(get_worker),
) -> JobOut:
    """Queue a multi-turn LLM chat completion. The caller sends the full message
    history; the assistant reply streams over the WebSocket as ``llm.token``
    events and lands in full on ``job.done`` (field ``text``)."""
    if not body.messages:
        raise HTTPException(400, "messages must not be empty")
    msgs: list[dict[str, str]] = []
    if body.system and body.system.strip():
        msgs.append({"role": "system", "content": body.system.strip()})
    msgs.extend({"role": m.role, "content": m.content} for m in body.messages)
    params = {
        "messages": msgs,
        "temperature": max(0.0, min(2.0, body.temperature)),
        "max_tokens": max(1, min(16384, body.max_tokens)),
    }
    payload = JobCreate(type=JobType.LLM, model_id=body.model_id, params=params, priority=body.priority)
    _validate_model(registry, payload)
    job = await queue_service.create_job(session, payload)
    await session.commit()
    bus.emit(EventType.JOB_CREATED, job_id=job.id, job_type=job.type.value)
    worker.notify()
    return JobOut.model_validate(job)


@router.get("", response_model=list[JobOut])
async def list_jobs(
    status: JobStatus | None = None,
    type: JobType | None = None,
    limit: int = Query(200, le=1000),
    session: AsyncSession = Depends(get_session),
) -> list[JobOut]:
    jobs = await queue_service.list_jobs(session, status=status, type=type, limit=limit)
    return [JobOut.model_validate(j) for j in jobs]


@router.get("/plan", response_model=QueuePlanOut)
async def queue_plan(
    session: AsyncSession = Depends(get_session),
    registry: ModelRegistry = Depends(get_registry),
    arbiter: GpuArbiter = Depends(get_arbiter),
    worker: Worker = Depends(get_worker),
) -> QueuePlanOut:
    """Predict the runnable queue under the worker's current restrictions."""
    rows = await queue_service.list_jobs(session, status=JobStatus.QUEUED, limit=1000)
    paused, pin = worker.queue_admission()
    blocked_reason = None
    eligible = rows
    if paused:
        eligible = []
        blocked_reason = "voice_lane"
    elif pin is not None:
        eligible = [job for job in rows if job.model_id == pin.get("model_id")]
        blocked_reason = "resident_pinned"
    blocked = len(rows) - len(eligible)
    cur = arbiter.current
    current_model_id = cur.descriptor.id if cur is not None else None
    current_type = cur.descriptor.job_type.value if cur is not None else None
    swaps, steps = plan_queue(eligible, current_model_id, current_type, cur.descriptor.quant if cur else None)
    names = {d.id: d.name for d in registry.descriptors()}
    return {
        "queued": len(rows),
        "blocked": blocked,
        "blocked_reason": blocked_reason if blocked else None,
        "swaps": swaps,
        "current_model_id": current_model_id,
        "current_model": cur.descriptor.name if cur is not None else None,
        "steps": [
            {
                "model_id": s.model_id,
                "model": names.get(s.model_id, s.model_id),
                "type": s.job_type,
                "count": s.count,
                "job_ids": s.job_ids,
            }
            for s in steps
        ],
    }


@router.post("/reorder", response_model=QueueReorderOut)
async def reorder_jobs(
    body: QueueReorderIn,
    session: AsyncSession = Depends(get_session),
    worker: Worker = Depends(get_worker),
) -> QueueReorderOut:
    updated = await queue_service.reorder_jobs(session, body.job_ids)
    await session.commit()
    worker.notify()
    return {"updated": updated}


@router.get("/{job_id}", response_model=JobOut)
async def get_job(job_id: str, session: AsyncSession = Depends(get_session)) -> JobOut:
    job = await queue_service.get_job(session, job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return JobOut.model_validate(job)


@router.delete("/{job_id}", response_model=JobOut)
async def cancel_job(
    job_id: str,
    session: AsyncSession = Depends(get_session),
    bus: EventBus = Depends(get_bus),
    worker: Worker = Depends(get_worker),
) -> JobOut:
    job, changed = await queue_service.cancel_job(session, job_id)
    if not job:
        raise HTTPException(404, "job not found")
    await session.commit()
    if changed:
        bus.emit(EventType.JOB_CANCELLED, job_id=job_id)
    # Only the worker can finish cancellation of a running backend.
    if job.status == JobStatus.RUNNING:
        if not worker.cancel_running(job_id):
            await session.refresh(job)
            if job.status == JobStatus.RUNNING:
                raise HTTPException(409, "job is transitioning; refresh and retry cancellation")
    return JobOut.model_validate(job)


@router.post("/{job_id}/priority", response_model=JobOut)
async def set_priority(
    job_id: str,
    body: PriorityUpdate,
    session: AsyncSession = Depends(get_session),
    worker: Worker = Depends(get_worker),
) -> JobOut:
    job = await queue_service.set_priority(session, job_id, body.priority)
    if not job:
        raise HTTPException(404, "job not found")
    await session.commit()
    worker.notify()
    return JobOut.model_validate(job)


@router.post("/clear", response_model=RemovedOut)
async def clear_finished(
    session: AsyncSession = Depends(get_session),
) -> RemovedOut:
    n = await queue_service.clear_finished(session)
    await session.commit()
    return {"removed": n}
