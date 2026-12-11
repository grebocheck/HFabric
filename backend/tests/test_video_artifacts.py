from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

from httpx import ASGITransport, AsyncClient
from PIL import Image
import pytest
from sqlalchemy import select

from app.backends.base import ModelDescriptor
from app.backends.video_diffusers import DiffusersVideoBackend
from app.config import settings
from app.core.enums import JobStatus, JobType, ModelFamily
from app.core.job_results import JobResultService
from app.core.scheduler import Worker
from app.db.models import Job, Video
from app.db.session import init_db, session_scope
from app.main import app
from app.services import video_service


@pytest.fixture
def video_bundle(monkeypatch):
    backend = DiffusersVideoBackend(ModelDescriptor(id="video", name="Video", family=ModelFamily.LTX_VIDEO, path=Path("stub"), size_bytes=0))
    meta = {"seed": 7, "width": 16, "height": 16, "frames": 1, "fps": 8, "duration_s": 0.125, "family": "ltx-video", "prompt": "retained result"}

    def write(_frames, metadata, video, poster, thumb):
        video.write_bytes(b"encoded-mp4")
        poster.write_bytes(b"poster")
        thumb.write_bytes(b"thumbnail")
        video.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")

    monkeypatch.setattr(backend, "_write_bundle", write)
    return backend, meta


def test_failed_video_encoding_leaves_no_partial_files(video_bundle, monkeypatch):
    backend, meta = video_bundle

    def fail(_frames, _meta, video, _poster, _thumb):
        video.write_bytes(b"partial")
        raise OSError("encoder failed")

    monkeypatch.setattr(backend, "_write_bundle", fail)
    with pytest.raises(OSError, match="encoder failed"):
        backend._persist([Image.new("RGB", (16, 16))], meta)
    assert not [path for path in settings.outputs_dir.rglob("*") if path.is_file()]
    assert not list(settings.outputs_dir.rglob(".video-*"))


def test_failed_video_publication_rolls_back_the_bundle(video_bundle, monkeypatch):
    from app.backends import video_diffusers

    backend, meta = video_bundle
    real_replace = video_diffusers.os.replace
    count = 0

    def fail_third(source, destination):
        nonlocal count
        count += 1
        if count == 3:
            raise OSError("disk full")
        real_replace(source, destination)

    monkeypatch.setattr(video_diffusers.os, "replace", fail_third)
    with pytest.raises(OSError, match="disk full"):
        backend._persist([Image.new("RGB", (16, 16))], meta)
    assert not [path for path in settings.outputs_dir.rglob("*") if path.is_file()]


async def test_cancelled_video_discards_all_artifacts(video_bundle):
    backend, meta = video_bundle
    record = backend._persist([Image.new("RGB", (16, 16))], meta)
    results = JobResultService(None, None, lambda: None)
    await results.discard_video(record)
    assert not [path for path in settings.outputs_dir.rglob("*") if path.is_file()]


async def test_completed_video_without_db_commit_recovers_once_at_startup(video_bundle):
    backend, meta = video_bundle
    record = backend._persist([Image.new("RGB", (16, 16))], meta)
    # The generated bundle exists, but no result transaction ever committed.
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            videos = (await client.get("/api/videos")).json()
            assert len(videos) == 1
            assert videos[0]["params"]["prompt"] == meta["prompt"]
            assert (await client.get(videos[0]["url"])).content == b"encoded-mp4"
    async with session_scope() as session:
        assert await video_service.recover_output_history(session, settings.outputs_dir) == 0
        rows = (await session.execute(select(Video))).scalars().all()
        assert len(rows) == 1
        assert rows[0].path == record["path"]


async def test_recovery_ignores_corrupt_and_inflight_sidecars():
    await init_db()
    root = settings.outputs_dir
    root.mkdir(parents=True, exist_ok=True)
    for directory, metadata in ((root, {"family": []}), (root / ".video-staging", {"family": "ltx-video", "width": 16, "height": 16, "frames": 1, "fps": 8})):
        directory.mkdir(exist_ok=True)
        (directory / "video_7_test.mp4").write_bytes(b"mp4")
        (directory / "video_7_test.json").write_text(json.dumps(metadata), encoding="utf-8")
    async with session_scope() as session:
        assert await video_service.recover_output_history(session, root) == 0


async def _running_video_job(model_id: str, *, status: JobStatus = JobStatus.RUNNING) -> str:
    await init_db()
    async with session_scope() as session:
        job = Job(type=JobType.VIDEO, status=status, model_id=model_id, progress=0.85, params={})
        session.add(job)
        await session.flush()
        return job.id


async def test_restart_finishes_owned_video_once_without_running_backend(video_bundle, monkeypatch):
    backend, meta = video_bundle
    job_id = await _running_video_job(backend.descriptor.id)
    record = backend._persist([Image.new("RGB", (16, 16))], meta, job_id=job_id)
    run = AsyncMock()
    monkeypatch.setattr(Worker, "_run", run)

    video_id = None
    for _ in range(2):
        async with app.router.lifespan_context(app):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                job = (await client.get(f"/api/jobs/{job_id}")).json()
                videos = (await client.get("/api/videos")).json()
                assert job["status"] == "done"
                assert job["progress"] == 1
                assert job["finished_at"]
                assert len(videos) == 1
                assert videos[0]["job_id"] == job_id
                assert "_hfabric_completion" not in videos[0]["params"]
                assert job["result"] == {"video_id": videos[0]["id"]}
                assert (await client.get(videos[0]["url"])).content == b"encoded-mp4"
                if video_id is None:
                    video_id = videos[0]["id"]
                else:
                    assert videos[0]["id"] == video_id
    assert "_hfabric_completion" not in record["params"]
    run.assert_not_awaited()


@pytest.mark.parametrize("bundle", ["missing", "partial", "no_marker", "wrong_model"])
async def test_restart_requeues_video_without_matching_complete_bundle(video_bundle, monkeypatch, bundle):
    from app.services.voice_engine import realtime

    backend, meta = video_bundle
    model_id = "another-model" if bundle == "wrong_model" else backend.descriptor.id
    job_id = await _running_video_job(model_id)
    if bundle != "missing":
        record = backend._persist([Image.new("RGB", (16, 16))], meta, job_id=job_id)
        if bundle == "partial":
            Path(record["thumb_path"]).unlink()
        if bundle == "no_marker":
            Path(record["path"]).with_suffix(".json").unlink()
    monkeypatch.setattr(realtime, "session_active", lambda: True)

    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            job = (await client.get(f"/api/jobs/{job_id}")).json()
            assert job["status"] == "queued"
            assert job["progress"] == 0
            videos = (await client.get("/api/videos")).json()
            if bundle == "wrong_model":
                assert len(videos) == 1
                assert videos[0]["job_id"] is None
            else:
                assert videos == []


async def test_recovery_does_not_modify_terminal_job(video_bundle):
    backend, meta = video_bundle
    job_id = await _running_video_job(backend.descriptor.id, status=JobStatus.CANCELLED)
    backend._persist([Image.new("RGB", (16, 16))], meta, job_id=job_id)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            job = (await client.get(f"/api/jobs/{job_id}")).json()
            assert job["status"] == "cancelled"
            assert job["result"] is None
            assert (await client.get("/api/videos")).json()[0]["job_id"] is None
