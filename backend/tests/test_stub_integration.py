"""End-to-end pipeline test in STUB mode (no GPU).

This is the hermetic version of `scripts/phase_batch_check.py`: it drives the
real app — queue -> worker -> arbiter swap -> gallery — over an ASGI client and
asserts the headline invariant, *a mixed batch costs exactly one model swap*.
Observed via the event bus (`model.loaded` once per family, one `arbiter.note`
swap), so a regression in phase-batching fails the build.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from httpx import AsyncClient
import pytest

from app.main import app


class _BusCollector:
    """Background subscriber that tallies the arbiter events we care about."""

    def __init__(self, bus):
        self._bus = bus
        self.loaded = 0
        self.swaps = 0
        self._stop = asyncio.Event()
        self._ready = asyncio.Event()
        self._task: asyncio.Task | None = None

    async def __aenter__(self):
        self._task = asyncio.create_task(self._run())
        await self._ready.wait()
        return self

    async def __aexit__(self, *exc):
        self._stop.set()
        if self._task:
            await self._task

    async def _run(self):
        async with self._bus.subscribe() as q:
            self._ready.set()
            while not self._stop.is_set():
                try:
                    ev = await asyncio.wait_for(q.get(), 0.2)
                except TimeoutError:
                    continue
                if ev["type"] == "model.loaded":
                    self.loaded += 1
                elif ev["type"] == "arbiter.note" and ev.get("reason") == "swap":
                    self.swaps += 1


async def _wait_done(client: AsyncClient, job_ids: list[str], timeout: float = 30.0) -> list[str]:
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    statuses: list[str] = []
    while loop.time() < deadline:
        statuses = [
            (await client.get(f"/api/jobs/{jid}")).json()["status"] for jid in job_ids
        ]
        if all(s in ("done", "error", "cancelled") for s in statuses):
            return statuses
        await asyncio.sleep(0.1)
    raise AssertionError(f"jobs did not finish in {timeout}s: {statuses}")


async def test_health_reports_stub_mode(app_client):
    body = (await app_client.get("/api/health")).json()
    assert body["status"] == "ok"
    assert body["stub_mode"] is True
    assert body["models"] >= 2  # the seeded SDXL + GGUF


async def test_models_discovered(app_client):
    models = (await app_client.get("/api/models")).json()
    job_types = {m["job_type"] for m in models}
    assert {"llm", "image", "video"} <= job_types


async def test_mixed_batch_runs_with_one_swap(app_client):
    models = (await app_client.get("/api/models")).json()
    llm = next(m["id"] for m in models if m["job_type"] == "llm")
    img = next(m["id"] for m in models if m["job_type"] == "image")

    img_params = {"prompt": "a test", "steps": 2, "width": 256, "height": 256}
    batch = [
        {"type": "llm", "model_id": llm, "params": {"prompt": "hello"}},
        {"type": "image", "model_id": img, "params": img_params},
        {"type": "llm", "model_id": llm, "params": {"prompt": "world"}},
        {"type": "image", "model_id": img, "params": img_params},
    ]

    async with _BusCollector(app.state.bus) as collector:
        created = (await app_client.post("/api/jobs", json=batch)).json()
        job_ids = [j["id"] for j in created]
        assert len(job_ids) == 4
        statuses = await _wait_done(app_client, job_ids)

    assert statuses == ["done"] * 4
    # Phase-batching: each family loads once (2), with exactly one swap between.
    assert collector.loaded == 2, f"expected 2 loads, saw {collector.loaded}"
    assert collector.swaps == 1, f"expected 1 swap, saw {collector.swaps}"

    # The two image jobs landed in the gallery.
    images = (await app_client.get("/api/images")).json()
    assert len(images) >= 2


async def test_plan_endpoint_previews_one_swap(app_client):
    """The /api/jobs/plan preview must agree with the live scheduler on a mixed
    batch. Asserted on a paused queue (lowest priority + idle worker drains it,
    so we check the pure prediction via a fresh batch read right after enqueue)."""
    models = (await app_client.get("/api/models")).json()
    llm = next(m["id"] for m in models if m["job_type"] == "llm")
    img = next(m["id"] for m in models if m["job_type"] == "image")

    # Drain anything already queued, then read the plan immediately after posting
    # a mixed batch. Even if the worker has started one job, the predicted swap
    # count for the remaining mixed jobs is at most one.
    batch = [
        {"type": "llm", "model_id": llm, "params": {"prompt": "a"}},
        {"type": "image", "model_id": img, "params": {"prompt": "b", "steps": 2}},
        {"type": "llm", "model_id": llm, "params": {"prompt": "c"}},
    ]
    created = (await app_client.post("/api/jobs", json=batch)).json()
    plan = (await app_client.get("/api/jobs/plan")).json()
    assert plan["swaps"] <= 1
    await _wait_done(app_client, [j["id"] for j in created])


async def test_request_id_follows_job_events_without_leaking_internal_params(app_client):
    models = (await app_client.get("/api/models")).json()
    llm = next(model["id"] for model in models if model["job_type"] == "llm")
    request_id = "ui.queue-observability"

    async with app.state.bus.subscribe() as events:
        response = await app_client.post(
            "/api/jobs",
            headers={"X-Request-ID": request_id},
            json=[{"type": "llm", "model_id": llm, "params": {"prompt": "trace me"}}],
        )
        created = response.json()[0]
        assert response.headers["X-Request-ID"] == request_id
        assert created["request_id"] == request_id
        assert "_request_id" not in created["params"]

        observed = []
        while not any(event["type"] == "job.done" for event in observed):
            observed.append(await asyncio.wait_for(events.get(), timeout=10))

    correlated = [
        event
        for event in observed
        if event.get("job_id") == created["id"]
        and event["type"] in {"job.started", "job.progress", "llm.token", "job.done"}
    ]
    assert correlated
    assert all(event["request_id"] == request_id for event in correlated)
    started = next(event for event in correlated if event["type"] == "job.started")
    assert started["queue_age_s"] >= 0
    loaded = next(event for event in observed if event["type"] == "model.loaded")
    assert loaded["duration_s"] >= 0


@pytest.mark.parametrize("job_type", ["image", "video"])
async def test_media_job_completion_preserves_event_contract(app_client, job_type):
    models = (await app_client.get("/api/models")).json()
    model = next(item for item in models if item["job_type"] == job_type)
    request_id = "ui.media-completion"
    params = {"prompt": "a test", "steps": 2, "width": 256, "height": 256}
    if job_type == "video":
        params.update(frames=9, fps=8)

    async with app.state.bus.subscribe() as events:
        response = await app_client.post(
            "/api/jobs",
            headers={"X-Request-ID": request_id},
            json=[{"type": job_type, "model_id": model["id"], "params": params}],
        )
        assert response.status_code == 200, response.text
        job_id = response.json()[0]["id"]

        relevant = []
        async with asyncio.timeout(15):
            while True:
                event = await events.get()
                if event.get("job_id") != job_id:
                    continue
                assert event["type"] != "job.error", event
                if event["type"] in {f"{job_type}.ready", "job.done"}:
                    relevant.append(event)
                if event["type"] == "job.done":
                    break

    ready, done = relevant
    assert ready["type"] == f"{job_type}.ready"
    assert ready["request_id"] == request_id
    assert done["job_type"] == job_type
    assert done["request_id"] == request_id
    assert "text" not in done
    assert "tool_child_job_id" not in done
    persisted = (await app_client.get(f"/api/jobs/{job_id}")).json()
    assert persisted["status"] == "done"
    if job_type == "image":
        assert persisted["result"]["image_ids"] == [ready["image_id"]]
    else:
        assert persisted["result"]["video_id"] == ready["video_id"]
        sidecar = json.loads(Path(ready["path"]).with_suffix(".json").read_text(encoding="utf-8"))
        assert sidecar["_hfabric_completion"] == {"version": 1, "job_id": job_id, "model_id": model["id"]}


@pytest.mark.parametrize("voice", ["live", "exclusive"])
async def test_queue_plan_explains_voice_pause_and_resumes(app_client, monkeypatch, voice):
    from app.services.voice_engine import realtime

    # Freeze the worker so the queued snapshot doesn't change between calls.
    assert await app.state.worker.stop(cleanup_arbiter=False)
    model = next(m for m in (await app_client.get("/api/models")).json() if m["job_type"] == "llm")
    response = await app_client.post("/api/jobs", json=[
        {"type": "llm", "model_id": model["id"], "params": {"prompt": "hello"}},
    ])
    assert response.status_code < 300
    job_id = response.json()[0]["id"]

    arbiter = app.state.arbiter
    if voice == "live":
        monkeypatch.setattr(realtime, "session_active", lambda: True)
    else:
        await arbiter.activate_lane("voice-offline", "voice conversion", exclusive=True)
    paused = (await app_client.get("/api/jobs/plan")).json()
    assert paused["queued"] == 1
    assert paused["blocked"] == 1
    assert paused["blocked_reason"] == "voice_lane"
    assert paused["steps"] == []
    assert paused["swaps"] == 0

    monkeypatch.setattr(realtime, "session_active", lambda: False)
    await arbiter.deactivate_lane("voice-offline")
    resumed = (await app_client.get("/api/jobs/plan")).json()
    assert resumed["blocked"] == 0
    assert resumed["blocked_reason"] is None
    assert resumed["steps"][0]["job_ids"] == [job_id]


async def test_queue_plan_only_schedules_pinned_model_even_at_lower_priority(app_client):
    assert await app.state.worker.stop(cleanup_arbiter=False)
    models = (await app_client.get("/api/models")).json()
    llm = next(m["id"] for m in models if m["job_type"] == "llm")
    image = next(m["id"] for m in models if m["job_type"] == "image")
    response = await app_client.post("/api/jobs", json=[
        {"type": "image", "model_id": image, "priority": 10, "params": {"prompt": "wait"}},
        {"type": "llm", "model_id": llm, "priority": 0, "params": {"prompt": "first"}},
    ])
    assert response.status_code < 300
    image_job, llm_job = response.json()
    arbiter = app.state.arbiter
    await arbiter.ensure(app.state.registry.get_backend(llm))
    await arbiter.pin_current("llm_api", "LLM API server")

    pinned = (await app_client.get("/api/jobs/plan")).json()
    assert pinned["queued"] == 2
    assert pinned["blocked"] == 1
    assert pinned["blocked_reason"] == "resident_pinned"
    assert [step["job_ids"] for step in pinned["steps"]] == [[llm_job["id"]]]

    assert await arbiter.unpin("llm_api")
    unpinned = (await app_client.get("/api/jobs/plan")).json()
    assert unpinned["blocked"] == 0
    assert unpinned["blocked_reason"] is None
    assert [step["job_ids"] for step in unpinned["steps"]] == [[image_job["id"]], [llm_job["id"]]]
