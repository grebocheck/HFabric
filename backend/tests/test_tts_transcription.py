from __future__ import annotations

import asyncio
import threading

import pytest


async def test_tts_validation_no_binary_and_no_model_paths(app_client, monkeypatch, tmp_path):
    from app.config import settings

    tts_dir = tmp_path / "tts"
    tts_dir.mkdir()
    monkeypatch.setattr(settings, "tts_models_dir", tts_dir)
    monkeypatch.setattr(settings, "llama_tts_bin", tmp_path / "missing-llama-tts")

    status = (await app_client.get("/api/tts/status")).json()
    assert status["ready"] is False
    assert status["models"] == []
    assert status["binary_exists"] is False

    invalid = await app_client.post("/api/tts/generate", json={"model_id": "voice", "text": ""})
    assert invalid.status_code == 422

    no_binary = await app_client.post("/api/tts/generate", json={"model_id": "voice", "text": "hello"})
    assert no_binary.status_code == 503
    assert "llama-tts binary not found" in no_binary.text

    fake_bin = tmp_path / "llama-tts"
    fake_bin.write_bytes(b"")
    monkeypatch.setattr(settings, "llama_tts_bin", fake_bin)
    no_model = await app_client.post("/api/tts/generate", json={"model_id": "voice", "text": "hello"})
    assert no_model.status_code == 404
    assert "TTS model not found" in no_model.text

    (tts_dir / "voice.gguf").write_bytes(b"GGUF")
    no_vocoder = await app_client.post(
        "/api/tts/generate",
        json={"model_id": "voice", "vocoder_id": "missing", "text": "hello"},
    )
    assert no_vocoder.status_code == 404
    assert "TTS vocoder model not found" in no_vocoder.text

    missing_file = await app_client.get("/api/tts/audio/not-a-token/file")
    assert missing_file.status_code == 404


async def test_transcription_validation_no_model_and_missing_engine(app_client, monkeypatch, tmp_path):
    from app.api import transcription as transcription_api
    from app.config import settings

    models_dir = tmp_path / "transcribe"
    models_dir.mkdir()
    monkeypatch.setattr(settings, "transcription_models_dir", models_dir)

    status = (await app_client.get("/api/transcription/status")).json()
    assert status["models"] == []
    assert status["ready"] is False

    invalid_task = await app_client.post(
        "/api/transcription/transcribe",
        data={"model_id": "tiny", "task": "summarize"},
        files={"file": ("tone.wav", b"RIFF....WAVE", "audio/wav")},
    )
    assert invalid_task.status_code == 422
    assert "task must be transcribe or translate" in invalid_task.text

    no_model = await app_client.post(
        "/api/transcription/transcribe",
        data={"model_id": "tiny"},
        files={"file": ("tone.wav", b"RIFF....WAVE", "audio/wav")},
    )
    assert no_model.status_code == 404
    assert "transcription model not found" in no_model.text

    tiny = models_dir / "tiny"
    tiny.mkdir()
    (tiny / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(transcription_api, "_has", lambda _module: False)

    missing_engine = await app_client.post(
        "/api/transcription/transcribe",
        data={"model_id": "tiny"},
        files={"file": ("tone.wav", b"RIFF....WAVE", "audio/wav")},
    )
    assert missing_engine.status_code == 503
    assert "faster-whisper is not installed" in missing_engine.text

    metadata = await app_client.get("/api/transcription/result/not-a-token/metadata")
    assert metadata.status_code == 404


@pytest.mark.parametrize("abandon", ["timeout", "cancel"])
async def test_transcription_keeps_gpu_lane_until_thread_finishes(
    app_client, monkeypatch, tmp_path, abandon,
):
    from app.api import transcription as transcription_api
    from app.config import settings
    from app.core.arbiter import GpuLaneConflict
    from app.main import app

    models_dir = tmp_path / "transcribe"
    tiny = models_dir / "tiny"
    tiny.mkdir(parents=True)
    (tiny / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(settings, "transcription_models_dir", models_dir)
    monkeypatch.setattr(settings, "transcription_device", "cuda")
    monkeypatch.setattr(settings, "transcription_timeout_seconds", 0.5 if abandon == "timeout" else 10)
    monkeypatch.setattr(transcription_api, "_has", lambda _module: True)

    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    def fake_transcribe(*_args):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return {}

    monkeypatch.setattr(transcription_api, "_run_transcription", fake_transcribe)
    request = asyncio.create_task(app_client.post(
        "/api/transcription/transcribe",
        data={"model_id": "tiny"},
        files={"file": ("tone.wav", b"RIFF....WAVE", "audio/wav")},
    ))
    owner = None
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        owner = next((task for task in asyncio.all_tasks() if task.get_name() == "hfabric-transcription"), None)
        if abandon == "cancel":
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
        else:
            response = await asyncio.wait_for(request, timeout=3)
            assert response.status_code == 504

        arbiter = app.state.arbiter
        assert arbiter.status()["lanes"] == [{"id": "transcribe", "label": "transcription"}]
        with pytest.raises(GpuLaneConflict, match="transcription"):
            await arbiter.activate_lane("voice", "Live Voice", exclusive=True)
    finally:
        release.set()
        if owner is not None:
            await asyncio.wait_for(owner, timeout=3)
        await asyncio.gather(request, return_exceptions=True)

    assert app.state.arbiter.status()["lanes"] == []


@pytest.mark.parametrize("abandon", ["timeout", "cancel"])
async def test_tts_reaps_process_before_releasing_gpu_lane(app_client, monkeypatch, tmp_path, abandon):
    from app.api import tts as tts_api
    from app.config import settings
    from app.main import app

    models_dir = tmp_path / "tts"
    models_dir.mkdir()
    (models_dir / "voice.gguf").write_bytes(b"GGUF")
    binary = tmp_path / "llama-tts"
    binary.touch()
    monkeypatch.setattr(settings, "tts_models_dir", models_dir)
    monkeypatch.setattr(settings, "llama_tts_bin", binary)
    monkeypatch.setattr(settings, "tts_gpu_layers", 1)
    monkeypatch.setattr(settings, "tts_timeout_seconds", 0.05)

    started = asyncio.Event()
    killed = asyncio.Event()
    reaped = asyncio.Event()

    class FakeProcess:
        returncode = None

        async def communicate(self):
            started.set()
            await reaped.wait()
            self.returncode = -9
            return b"", b""

        def kill(self):
            killed.set()

    async def spawn_fake(*_args, **_kwargs):
        return FakeProcess()

    monkeypatch.setattr(tts_api.asyncio, "create_subprocess_exec", spawn_fake)
    request = asyncio.create_task(app_client.post(
        "/api/tts/generate", json={"model_id": "voice", "text": "hello"},
    ))
    owner = None
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        owner = next((task for task in asyncio.all_tasks() if task.get_name() == "hfabric-tts"), None)
        if abandon == "cancel":
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
        await asyncio.wait_for(killed.wait(), timeout=3)
        if abandon == "timeout":
            assert not request.done()
        assert app.state.arbiter.status()["lanes"] == [{"id": "tts", "label": "TTS synthesis"}]
    finally:
        reaped.set()
        if owner is not None:
            # The owned process timed out, even if its HTTP waiter cancelled.
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(owner, timeout=3)
        result, = await asyncio.gather(request, return_exceptions=True)

    if abandon == "timeout":
        assert result.status_code == 504
    assert app.state.arbiter.status()["lanes"] == []
