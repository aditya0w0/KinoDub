"""Phase 1 End-to-End & Unit Test Suite for Pipe Local AI Video Translation Dashboard."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.base import ASRChunkResult, BaseASRAdapter, BaseTranslatorAdapter
from app.config import Settings
from app.core.exceptions import CUDAUnavailableError, InsufficientVRAMError, MissingAudioStreamError
from app.core.hardware import HardwareMonitor
from app.core.model_manager import ManagedModelAdapter, ModelManager, ModelSpec
from app.db.database import Database
from app.main import create_app
from app.pipeline.base import JobPaths, read_json
from app.pipeline.orchestrator import PipelineOrchestrator
from app.pipeline.stages.asr import ASRStage, _is_segment_uncertain, _select_best_candidate, compute_text_similarity
from app.pipeline.stages.audio_extraction import AudioExtractionStage
from app.pipeline.stages.subtitle import ExportStage, SubtitleGenerationStage, build_working_subtitles, render_srt, render_vtt
from app.pipeline.stages.translation import TranslationStage
from app.pipeline.stages.vad import VADStage, split_long_regions


def _make_test_video(ffmpeg_bin: str, out_mp4: Path, *, with_audio: bool = True, duration: float = 2.0) -> None:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s=320x240:d={duration}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}"])
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out_mp4)])
    else:
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(out_mp4)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"FFmpeg test video generation failed: {proc.stderr}"


class _DummyCUDAAllocAdapter(ManagedModelAdapter):
    """Allocates a real GPU tensor to verify ModelManager VRAM release on RTX 4070."""

    def __init__(self, spec: ModelSpec):
        super().__init__(spec)
        self._tensor: Any = None

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        import torch

        if device.startswith("cuda"):
            # Allocate ~128 MB on GPU
            self._tensor = torch.empty((32 * 1024 * 1024,), dtype=torch.float32, device=device)
        self._is_loaded = True

    def unload(self) -> None:
        self._tensor = None
        self._is_loaded = False


class _StubASRAdapter(BaseASRAdapter):
    def __init__(self, spec: ModelSpec, text: str):
        super().__init__(spec)
        self._text = text

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        self._is_loaded = True

    def transcribe_chunk(self, audio_path: str, *, language="zh", hotwords=None, context_prompt=None) -> ASRChunkResult:
        return ASRChunkResult(text=self._text, raw_text=self._text, language="zh", emotion="ANGRY")

    def unload(self) -> None:
        self._is_loaded = False


class _StubTranslatorAdapter(BaseTranslatorAdapter):
    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        self._is_loaded = True

    def translate_batch(
        self,
        items: list[dict[str, Any]],
        *,
        source_lang="zh",
        target_lang="id",
        style="natural_drama",
        glossary=None,
        prev_context=None,
        next_context=None,
    ) -> list[dict[str, Any]]:
        return [{"index": it["index"], "translation": f"Jangan pergi! ({it['text']})"} for it in items]

    def unload(self) -> None:
        self._is_loaded = False


# ---------------------------------------------------------------------------
# 1. Hardware & ModelManager VRAM Lifecycle Tests
# ---------------------------------------------------------------------------


def test_hardware_detects_rtx_gpu(tmp_path: Path) -> None:
    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=2048, storage_path=tmp_path)
    snap = hw.snapshot()
    assert snap.ram_total_gb > 0
    assert snap.disk_free_gb > 0
    assert snap.gpu_available is True
    assert snap.vram_total_mb >= 8000


def test_model_manager_no_silent_cpu_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=2048, storage_path=tmp_path)
    monkeypatch.setattr(hw, "ensure_cuda_available", lambda: (_ for _ in ()).throw(CUDAUnavailableError("No CUDA")))
    mm = ModelManager(hw, require_cuda=True, vram_safety_margin_mb=2048)
    mm.register(
        ModelSpec(key="gpu-only", display_name="GPU Only", category="asr", model_id="x", estimated_vram_mb=500),
        _DummyCUDAAllocAdapter,
    )
    with pytest.raises(CUDAUnavailableError):
        with mm.acquire("gpu-only", stage_name="test"):
            pass


def test_model_manager_vram_safety_margin_enforcement(tmp_path: Path) -> None:
    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=2048, storage_path=tmp_path)
    mm = ModelManager(hw, require_cuda=True, vram_safety_margin_mb=2048)
    mm.register(
        ModelSpec(key="huge-model", display_name="Huge 99GB", category="asr", model_id="x", estimated_vram_mb=99000),
        _DummyCUDAAllocAdapter,
    )
    with pytest.raises(InsufficientVRAMError):
        with mm.acquire("huge-model", stage_name="test"):
            pass


def test_model_manager_real_cuda_alloc_and_release(tmp_path: Path) -> None:
    import torch

    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=1024, storage_path=tmp_path)
    statuses: list[str] = []
    mm = ModelManager(
        hw,
        require_cuda=True,
        vram_safety_margin_mb=1024,
        status_callback=lambda s: statuses.append(s.state),
    )
    mm.register(
        ModelSpec(key="alloc-128mb", display_name="CUDA 128MB", category="asr", model_id="x", estimated_vram_mb=256),
        _DummyCUDAAllocAdapter,
    )

    with mm.acquire("alloc-128mb", stage_name="unit_test") as adapter:
        assert adapter.is_loaded is True
        assert torch.cuda.memory_allocated(0) >= 100 * 1024 * 1024

    assert torch.cuda.memory_allocated(0) == 0
    assert mm.get_status().state == "idle"
    assert statuses == ["loading", "loaded", "unloading", "idle"]


# ---------------------------------------------------------------------------
# 2. Accuracy Policy & Subtitle Engine Tests
# ---------------------------------------------------------------------------


def test_accuracy_policy_never_assumes_separated_is_better() -> None:
    assert compute_text_similarity("你别走！", "你别走") == 1.0
    uncertain, reason = _is_segment_uncertain("你别走", "你别走", 1000, 1.0)
    assert uncertain is False and reason is None

    uncertain2, reason2 = _is_segment_uncertain("顾沉你别走", "古镇别走", 1200, 0.5)
    assert uncertain2 is True and "orig_vs_sep_diff" in (reason2 or "")

    # Secondary ASR agrees with original -> original wins over separated!
    chosen, source = _select_best_candidate("顾沉，你别走！", "古镇别走", "顾沉你别走")
    assert chosen == "顾沉，你别走！"
    assert source == "original_confirmed_by_secondary"

    # Secondary ASR agrees with separated -> separated wins!
    chosen2, source2 = _select_best_candidate("噪声噪声", "苏晚快跑", "苏晚，快跑！")
    assert chosen2 == "苏晚快跑"
    assert source2 == "separated_confirmed_by_secondary"


def test_vad_chunk_overlap_and_subtitle_rendering() -> None:
    chunks = split_long_regions([{"start_ms": 0, "end_ms": 60000}], max_chunk_ms=28000, overlap_ms=1500)
    assert len(chunks) == 3
    assert chunks[1]["start_ms"] == 26500  # 1.5s overlap preserved

    segs = build_working_subtitles(
        [
            {"index": 0, "start_ms": 0, "end_ms": 800, "text_zh": "哼！", "text_translated": "Hmph!"},
            {
                "index": 1,
                "start_ms": 900,
                "end_ms": 8000,
                "text_zh": "你以为我真的会相信你的鬼话吗？你给我滚出去！",
                "text_translated": "Kamu pikir aku benar-benar percaya omong kosongmu itu? Keluar dari sini sekarang juga!",
            },
        ],
        max_chars_per_line=42,
        max_duration_sec=6.5,
    )
    assert segs[0]["text_zh"] == "哼！"  # short interjection preserved!
    assert len(segs) >= 3  # long sentence split at natural '?' boundary

    srt = render_srt(segs)
    # Short interjection smoothly padded up to min_gap (40ms) before the 0.900s line
    assert "00:00:00,000 --> 00:00:00,860" in srt
    assert segs[0]["end_ms"] <= segs[1]["start_ms"] - 40
    assert "Hmph!" in srt
    vtt = render_vtt(segs)
    assert vtt.startswith("WEBVTT")


# ---------------------------------------------------------------------------
# 3. Full Modular Pipeline, Resume, Immutability & FastAPI Integration
# ---------------------------------------------------------------------------


def test_end_to_end_pipeline_and_api(tmp_path: Path) -> None:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "app.db",
        models_dir=tmp_path / "models",
        require_cuda=True,
        min_free_disk_gb=0.1,
    )
    db = Database(settings.resolved_db_path())
    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=1024, storage_path=settings.resolved_storage_dir())
    mm = ModelManager(hw, require_cuda=True, vram_safety_margin_mb=1024)
    mm.register(
        ModelSpec(key="qwen3-asr-1.7b", display_name="Qwen3-ASR-1.7B", category="asr", model_id="stub", estimated_vram_mb=200),
        lambda spec: _StubASRAdapter(spec, "哼，你别走！"),
    )
    mm.register(
        ModelSpec(key="translator-gguf", display_name="GGUF Stub", category="translator", model_id="stub", estimated_vram_mb=200),
        lambda spec: _StubTranslatorAdapter(spec),
    )

    # Create real video with audio via FFmpeg
    video_path = tmp_path / "ep01.mp4"
    _make_test_video(settings.resolved_ffmpeg(), video_path, with_audio=True, duration=2.0)

    # Test upload via FastAPI
    app = create_app(settings)
    client = TestClient(app)

    # Add glossary entry first
    g_resp = client.post("/api/glossary", json={"source_zh": "顾沉", "target_id": "Gu Chen", "category": "character_name"})
    assert g_resp.status_code == 200

    with video_path.open("rb") as fh:
        up_resp = client.post(
            "/api/jobs/upload",
            files={"files": ("ep01.mp4", fh, "video/mp4")},
            data={
                "config_json": '{"asr_model": "qwen3-asr-1.7b", "enable_secondary_asr": false, "require_human_review": false, "hardsub_mode": "none"}'
            },
        )
    assert up_resp.status_code == 200, up_resp.text
    job_id = up_resp.json()["jobs"][0]["id"]

    # Reject video without audio stream cleanly
    silent_video = tmp_path / "no_audio.mp4"
    _make_test_video(settings.resolved_ffmpeg(), silent_video, with_audio=False, duration=1.0)
    with silent_video.open("rb") as fh:
        bad_resp = client.post("/api/jobs/upload", files={"files": ("no_audio.mp4", fh, "video/mp4")})
    assert bad_resp.status_code == 400
    assert "no audio stream" in bad_resp.json()["detail"].lower()

    # Claim and execute full pipeline via PipelineOrchestrator
    claimed = db.claim_next_queued_job()
    assert claimed is not None and claimed["id"] == job_id

    orchestrator = PipelineOrchestrator(
        settings=settings,
        db=db,
        hardware=hw,
        model_manager=mm,
        stages=[
            AudioExtractionStage(),
            VADStage(),
            ASRStage(),
            TranslationStage(),
            SubtitleGenerationStage(),
            ExportStage(),
        ],
    )
    orchestrator.run_job(job_id)

    finished = db.get_job(job_id)
    assert finished is not None
    assert finished["status"] == "completed", finished.get("error_message")

    paths = JobPaths(settings.resolved_storage_dir(), job_id)
    assert paths.original_audio_16k.exists()
    assert paths.asr_raw_file.exists()
    assert paths.translation_raw_file.exists()
    assert (paths.exports_dir / "subtitles_id.srt").exists()
    assert (paths.exports_dir / "subtitles_id.vtt").exists()
    assert (paths.exports_dir / "transcript_id.txt").exists()

    # Verify editing Indonesian subtitles does NOT alter immutable asr_raw.json
    tr_resp = client.get(f"/api/jobs/{job_id}/transcript")
    assert tr_resp.status_code == 200
    working = tr_resp.json()["working_subtitles"]["segments"]
    assert len(working) >= 1
    orig_zh_before = read_json(paths.asr_raw_file)["segments"][0]["text"]

    working[0]["text_translated"] = "Hmph, jangan pergi!"
    save_resp = client.put(f"/api/jobs/{job_id}/subtitles", json={"segments": working, "max_chars_per_line": 42})
    assert save_resp.status_code == 200
    assert read_json(paths.asr_raw_file)["segments"][0]["text"] == orig_zh_before

    # Verify SRT download reflects edited Indonesian text
    srt_resp = client.get(f"/api/jobs/{job_id}/export/srt_id")
    assert srt_resp.status_code == 200
    assert "Hmph, jangan pergi!" in srt_resp.text


def test_api_job_cancel_retry_delete_and_validation(tmp_path: Path) -> None:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "app.db",
        models_dir=tmp_path / "models",
        require_cuda=True,
        min_free_disk_gb=0.1,
    )
    app = create_app(settings)
    client = TestClient(app)

    # Reject unsupported extension cleanly
    bad_ext = client.post("/api/jobs/upload", files={"files": ("notes.txt", b"hello", "text/plain")})
    assert bad_ext.status_code == 400
    assert "unsupported format" in bad_ext.json()["detail"].lower()

    video_path = tmp_path / "clip.mp4"
    _make_test_video(settings.resolved_ffmpeg(), video_path, with_audio=True, duration=1.5)
    with video_path.open("rb") as fh:
        up = client.post("/api/jobs/upload", files={"files": ("clip.mp4", fh, "video/mp4")})
    assert up.status_code == 200
    job_id = up.json()["jobs"][0]["id"]

    # Cancel queued job
    cancel = client.post(f"/api/jobs/{job_id}/cancel")
    assert cancel.status_code == 200
    assert cancel.json()["job"]["status"] == "cancelled"

    # Retry cancelled job -> re-queued
    retry = client.post(f"/api/jobs/{job_id}/retry", json={})
    assert retry.status_code == 200
    assert retry.json()["job"]["status"] == "queued"

    # Delete job -> removes DB record and disk folder
    deleted = client.delete(f"/api/jobs/{job_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert not (settings.resolved_storage_dir() / "jobs" / job_id).exists()
    assert client.get(f"/api/jobs/{job_id}").status_code == 404


def test_api_glossary_crud_and_websocket_telemetry(tmp_path: Path) -> None:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "app.db",
        models_dir=tmp_path / "models",
        require_cuda=True,
        min_free_disk_gb=0.1,
    )
    app = create_app(settings)
    client = TestClient(app)

    created = client.post(
        "/api/glossary",
        json={"source_zh": "总裁", "target_id": "CEO", "category": "title_honorific", "notes": "formal"},
    )
    assert created.status_code == 200
    entry_id = created.json()["entry"]["id"]

    updated = client.put(
        f"/api/glossary/{entry_id}",
        json={"target_id": "Presdir", "notes": "updated"},
    )
    assert updated.status_code == 200
    assert updated.json()["entry"]["target_id"] == "Presdir"

    listed = client.get("/api/glossary")
    assert listed.status_code == 200
    assert any(e["id"] == entry_id for e in listed.json()["entries"])

    deleted = client.delete(f"/api/glossary/{entry_id}")
    assert deleted.status_code == 200
    assert client.delete(f"/api/glossary/{entry_id}").status_code == 404

    with client.websocket_connect("/ws/events") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "telemetry"
        assert "hardware" in msg
        assert "model_status" in msg
        assert "worker" in msg
        assert "stats" in msg


def test_orchestrator_resume_skips_completed_stages(tmp_path: Path) -> None:
    from app.pipeline.base import PipelineStage, StageContext, StageResult

    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "app.db",
        models_dir=tmp_path / "models",
        require_cuda=True,
        min_free_disk_gb=0.1,
    )
    db = Database(settings.resolved_db_path())
    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=1024, storage_path=settings.resolved_storage_dir())
    mm = ModelManager(hw, require_cuda=True, vram_safety_margin_mb=1024)

    job = db.create_job(filename="resume.mp4", config={})
    job_id = job["id"]
    paths = JobPaths(settings.resolved_storage_dir(), job_id)
    paths.ensure_dirs()
    paths.original_audio_16k.write_bytes(b"wav-placeholder")

    calls = {"audio_extraction": 0, "vad": 0}

    class _CountingAudio(PipelineStage):
        name = "audio_extraction"

        def run(self, ctx: StageContext) -> StageResult:
            calls["audio_extraction"] += 1
            return StageResult(status="completed", output_path=ctx.paths.original_audio_16k)

    class _FailOnceVAD(PipelineStage):
        name = "vad"

        def __init__(self, should_fail: bool):
            self._should_fail = should_fail

        def run(self, ctx: StageContext) -> StageResult:
            calls["vad"] += 1
            if self._should_fail:
                raise RuntimeError("Simulated transient VAD failure")
            ctx.paths.vad_segments_file.write_text('{"segments": []}', encoding="utf-8")
            return StageResult(status="completed", output_path=ctx.paths.vad_segments_file)

    # First run: audio_extraction completes, vad fails
    db.claim_next_queued_job()
    PipelineOrchestrator(
        settings=settings,
        db=db,
        hardware=hw,
        model_manager=mm,
        stages=[_CountingAudio(), _FailOnceVAD(should_fail=True)],
    ).run_job(job_id)

    assert db.get_job(job_id)["status"] == "failed"  # type: ignore[index]
    assert calls == {"audio_extraction": 1, "vad": 1}

    # Retry and resume: audio_extraction MUST be skipped, only vad runs
    db.retry_job(job_id)
    db.claim_next_queued_job()
    PipelineOrchestrator(
        settings=settings,
        db=db,
        hardware=hw,
        model_manager=mm,
        stages=[_CountingAudio(), _FailOnceVAD(should_fail=False)],
    ).run_job(job_id)

    assert db.get_job(job_id)["status"] == "completed"  # type: ignore[index]
    assert calls == {"audio_extraction": 1, "vad": 2}


def test_forced_alignment_240s_limit_and_80ms_guard() -> None:
    from app.pipeline.stages.alignment import MAX_ALIGNMENT_CHUNK_MS, split_alignment_span

    # 500s span must be split into <= 240s chunks
    spans = split_alignment_span(10_000, 510_000, "一二三四五六七八九十", max_chunk_ms=MAX_ALIGNMENT_CHUNK_MS)
    assert len(spans) == 3
    for s_ms, e_ms, sub_t in spans:
        assert e_ms - s_ms <= MAX_ALIGNMENT_CHUNK_MS
        assert len(sub_t) > 0
    assert spans[0][0] == 10_000
    assert spans[-1][1] == 510_000


def test_hitl_review_and_hardsub_render_flow(tmp_path: Path) -> None:
    import sqlite3
    from app.pipeline.stages.hardsub import HardsubRenderStage

    # 1. Verify safe SQLite migration on a legacy DB missing the new columns
    legacy_db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db_path))
    conn.execute(
        "CREATE TABLE jobs (id TEXT PRIMARY KEY, filename TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued', "
        "current_stage TEXT, progress_pct REAL NOT NULL DEFAULT 0.0, config_json TEXT NOT NULL DEFAULT '{}', "
        "metadata_json TEXT NOT NULL DEFAULT '{}', error_message TEXT, active_model TEXT, "
        "cancel_requested INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, "
        "started_at TEXT, completed_at TEXT)"
    )
    conn.commit()
    conn.close()
    migrated_db = Database(legacy_db_path)
    with migrated_db.connect() as c:
        cols = {r["name"] for r in c.execute("PRAGMA table_info(jobs)").fetchall()}
    assert {"require_human_review", "hardsub_mode", "review_approved"}.issubset(cols)

    # 2. Full HITL pause -> GET/PATCH /segments -> POST /approve -> real FFmpeg hardsub render
    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "app.db",
        models_dir=tmp_path / "models",
        require_cuda=True,
        min_free_disk_gb=0.1,
    )
    db = Database(settings.resolved_db_path())
    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=1024, storage_path=settings.resolved_storage_dir())
    mm = ModelManager(hw, require_cuda=True, vram_safety_margin_mb=1024)
    mm.register(
        ModelSpec(key="qwen3-asr-1.7b", display_name="Qwen3-ASR-1.7B", category="asr", model_id="stub", estimated_vram_mb=200),
        lambda spec: _StubASRAdapter(spec, "顾沉，你别走！"),
    )
    mm.register(
        ModelSpec(key="translator-gguf", display_name="GGUF Stub", category="translator", model_id="stub", estimated_vram_mb=200),
        lambda spec: _StubTranslatorAdapter(spec),
    )

    video_path = tmp_path / "drama_ep01.mp4"
    _make_test_video(settings.resolved_ffmpeg(), video_path, with_audio=True, duration=2.0)

    app = create_app(settings)
    client = TestClient(app)
    with video_path.open("rb") as fh:
        up = client.post(
            "/api/jobs/upload",
            files={"files": ("drama_ep01.mp4", fh, "video/mp4")},
            data={
                "config_json": '{"asr_model": "qwen3-asr-1.7b", "enable_secondary_asr": false, "require_human_review": true, "hardsub_mode": "bilingual"}'
            },
        )
    assert up.status_code == 200, up.text
    job_id = up.json()["jobs"][0]["id"]

    stages = [
        AudioExtractionStage(),
        VADStage(),
        ASRStage(),
        TranslationStage(),
        SubtitleGenerationStage(),
        ExportStage(),
        HardsubRenderStage(),
    ]

    # Run pass 1 -> must pause at awaiting_review before hardsub_render
    claimed1 = db.claim_next_queued_job()
    assert claimed1 is not None and claimed1["id"] == job_id
    PipelineOrchestrator(settings=settings, db=db, hardware=hw, model_manager=mm, stages=stages).run_job(job_id)

    paused = db.get_job(job_id)
    assert paused is not None
    assert paused["status"] == "awaiting_review"
    paths = JobPaths(settings.resolved_storage_dir(), job_id)
    assert not (paths.exports_dir / "drama_ep01_hardsub.mp4").exists()

    # GET /segments & PATCH /segments (zh_text stays immutable)
    seg_resp = client.get(f"/api/jobs/{job_id}/segments")
    assert seg_resp.status_code == 200
    seg_data = seg_resp.json()
    assert seg_data["status"] == "awaiting_review"
    assert len(seg_data["segments"]) >= 1
    orig_zh = seg_data["segments"][0]["zh_text"]

    patch_resp = client.patch(
        f"/api/jobs/{job_id}/segments",
        json={"segments": [{"index": 0, "id_text": "Gu Chen, jangan pergi!"}]},
    )
    assert patch_resp.status_code == 200
    patched = patch_resp.json()["segments"][0]
    assert patched["id_text"] == "Gu Chen, jangan pergi!"
    assert patched["zh_text"] == orig_zh
    assert patched["edited"] is True

    # POST /approve -> regenerates styled final.ass & transitions to rendering_hardsub
    approve_resp = client.post(f"/api/jobs/{job_id}/approve")
    assert approve_resp.status_code == 200
    assert approve_resp.json()["job"]["status"] == "rendering_hardsub"
    ass_text = (paths.exports_dir / "final.ass").read_text(encoding="utf-8")
    assert "Style: ID," in ass_text and "Style: ZH," in ass_text
    assert "Gu Chen, jangan pergi!" in ass_text

    # Run pass 2 -> worker claims rendering_hardsub and burns hardsub via FFmpeg (NVENC or libx264 fallback)
    claimed2 = db.claim_next_queued_job()
    assert claimed2 is not None and claimed2["id"] == job_id
    PipelineOrchestrator(settings=settings, db=db, hardware=hw, model_manager=mm, stages=stages).run_job(job_id)

    done_job = db.get_job(job_id)
    assert done_job is not None and done_job["status"] == "completed", done_job.get("error_message")
    hs_mp4 = paths.exports_dir / "drama_ep01_hardsub.mp4"
    assert hs_mp4.exists() and hs_mp4.stat().st_size > 0

    dl = client.get(f"/api/jobs/{job_id}/export/hardsub_mp4")
    assert dl.status_code == 200
    assert dl.headers["content-type"].startswith("video/mp4")

    # 3. Verify HTTP 206 Byte-Range streaming on /media, /audio, and /output-video
    for url in (
        f"/api/jobs/{job_id}/media",
        f"/api/jobs/{job_id}/audio",
        f"/api/jobs/{job_id}/output-video",
    ):
        r206 = client.get(url, headers={"Range": "bytes=0-127"})
        assert r206.status_code == 206, f"{url} returned {r206.status_code}"
        assert r206.headers["accept-ranges"] == "bytes"
        assert r206.headers["content-range"].startswith("bytes 0-127/")
        assert len(r206.content) == 128

    dl_out = client.get(f"/api/jobs/{job_id}/output-video?download=1")
    assert dl_out.status_code == 200
    assert "attachment" in dl_out.headers.get("content-disposition", "")

    # 4. Verify PATCH /segments rejects invalid timing (start_ms >= end_ms) with HTTP 422
    bad_timing = client.patch(
        f"/api/jobs/{job_id}/segments",
        json={"segments": [{"index": 0, "start_ms": 2000, "end_ms": 1000}]},
    )
    assert bad_timing.status_code == 422

    # 5. Verify Raw SRT round-trip + HTTP 422 with exact line_number on malformed SRT
    raw_get = client.get(f"/api/jobs/{job_id}/subtitles/raw?format=srt&lang=id")
    assert raw_get.status_code == 200
    assert "Gu Chen, jangan pergi!" in raw_get.json()["content"]

    malformed_srt = "1\n00:00:00,000 --> BAD_TS\nBroken line\n"
    raw_bad = client.put(
        f"/api/jobs/{job_id}/subtitles/raw",
        json={"format": "srt", "lang": "id", "content": malformed_srt},
    )
    assert raw_bad.status_code == 422
    assert raw_bad.json()["line_number"] == 2

    good_srt = "1\n00:00:00,100 --> 00:00:01,800\nGu Chen, tunggu sebentar!\n"
    raw_ok = client.put(
        f"/api/jobs/{job_id}/subtitles/raw",
        json={"format": "srt", "lang": "id", "content": good_srt},
    )
    assert raw_ok.status_code == 200
    assert raw_ok.json()["segments"][0]["id_text"] == "Gu Chen, tunggu sebentar!"
    assert raw_ok.json()["segments"][0]["zh_text"] == orig_zh

    # 6. Verify export-subtitles endpoint and re-edit + re-approve on already completed job
    exp_only = client.post(f"/api/jobs/{job_id}/export-subtitles")
    assert exp_only.status_code == 200
    assert "final_ass" in exp_only.json()["downloads"]

    re_approve = client.post(
        f"/api/jobs/{job_id}/approve",
        json={"hardsub_mode": "id", "style": {"font_size": 48, "margin_v": 60}},
    )
    assert re_approve.status_code == 200
    assert re_approve.json()["job"]["status"] == "rendering_hardsub"
    ass_re = (paths.exports_dir / "final.ass").read_text(encoding="utf-8")
    assert "PlayResX: 320" in ass_re and "PlayResY: 240" in ass_re
    assert "Gu Chen, tunggu sebentar!" in ass_re


def test_unicode_filename_graceful_separation_and_empty_segments(tmp_path: Path) -> None:
    from app.pipeline.stages.source_separation import SourceSeparationStage

    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "app.db",
        models_dir=tmp_path / "models",
        require_cuda=True,
        min_free_disk_gb=0.1,
    )
    app = create_app(settings)
    client = TestClient(app)

    # 1. Chinese Unicode filename must probe cleanly on Windows (UTF-8 subprocess decoding)
    zh_name = "虽然不知道在抓个娃娃在燃什么，但你别管。实.mp4"
    video_path = tmp_path / zh_name
    _make_test_video(settings.resolved_ffmpeg(), video_path, with_audio=True, duration=1.5)
    with video_path.open("rb") as fh:
        up = client.post(
            "/api/jobs/upload",
            files={"files": (zh_name, fh, "video/mp4")},
            data={"config_json": '{"enable_source_separation": true, "separation_model": "nonexistent-sep"}'},
        )
    assert up.status_code == 200, up.text
    job_id = up.json()["jobs"][0]["id"]

    # 2. GET /segments on a freshly queued job MUST return HTTP 200 with segments: [] (never 404)
    empty_segs = client.get(f"/api/jobs/{job_id}/segments")
    assert empty_segs.status_code == 200
    assert empty_segs.json()["segments"] == []
    assert empty_segs.json()["status"] == "queued"

    # 3. SourceSeparationStage must gracefully fall back to original audio instead of crashing
    db = Database(settings.resolved_db_path())
    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=1024, storage_path=settings.resolved_storage_dir())
    mm = ModelManager(hw, require_cuda=True, vram_safety_margin_mb=1024)
    db.claim_next_queued_job()
    PipelineOrchestrator(
        settings=settings,
        db=db,
        hardware=hw,
        model_manager=mm,
        stages=[AudioExtractionStage(), SourceSeparationStage()],
    ).run_job(job_id)

    finished = db.get_job(job_id)
    assert finished is not None
    assert finished["status"] == "completed", finished.get("error_message")
    sep_stage = next(s for s in finished["stages"] if s["stage_name"] == "source_separation")
    assert sep_stage["status"] == "skipped"
    assert sep_stage["metrics"].get("fallback") == "original_audio"


def test_bilibili_url_validation_and_from_url_job(tmp_path: Path) -> None:
    from app.pipeline.base import StageContext
    from app.pipeline.stages.download import DownloadStage, validate_bilibili_url

    # Valid URLs & mobile share text
    assert validate_bilibili_url("https://www.bilibili.com/video/BV1xx411c7mD/") == "https://www.bilibili.com/video/BV1xx411c7mD/"
    assert validate_bilibili_url("【标题测试】 https://b23.tv/abc1234") == "https://b23.tv/abc1234"
    assert validate_bilibili_url("https://m.bilibili.com/video/BV1xx411c7mD") == "https://m.bilibili.com/video/BV1xx411c7mD"

    # Reject non-Bilibili hosts & non-HTTP schemes
    for bad in ("https://example.com/video", "file:///etc/passwd", "http://127.0.0.1:8000/x", "not-a-url"):
        with pytest.raises(ValueError):
            validate_bilibili_url(bad)

    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "app.db",
        models_dir=tmp_path / "models",
        require_cuda=True,
        min_free_disk_gb=0.1,
    )
    app = create_app(settings)
    client = TestClient(app)

    bad_resp = client.post(
        "/api/jobs/from-url",
        json={"url": "https://example.com/bad", "download_quality": "1080"},
    )
    assert bad_resp.status_code == 400

    ok_resp = client.post(
        "/api/jobs/from-url",
        json={
            "url": "https://www.bilibili.com/video/BV1xx411c7mD/",
            "title": "测试视频: 1/2",
            "download_quality": "1080",
            "cookies_from_browser": "edge",
            "config": {"target_language": "en", "hardsub_mode": "id"},
        },
    )
    assert ok_resp.status_code == 200, ok_resp.text
    job = ok_resp.json()["job"]
    assert job["status"] == "queued"
    assert job["config"]["source_url"] == "https://www.bilibili.com/video/BV1xx411c7mD/"
    assert job["config"]["target_language"] == "en"
    assert job["config"]["cookies_from_browser"] == "edge"
    assert any(s["stage_name"] == "download" for s in job["stages"])

    # DownloadStage.should_skip must skip local jobs and run URL jobs
    db = Database(settings.resolved_db_path())
    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=1024, storage_path=settings.resolved_storage_dir())
    mm = ModelManager(hw, require_cuda=True, vram_safety_margin_mb=1024)
    stage = DownloadStage()
    ctx_url = StageContext(
        job_id=job["id"],
        config=job["config"],
        paths=JobPaths(settings.resolved_storage_dir(), job["id"]),
        settings=settings,
        db=db,
        hardware=hw,
        model_manager=mm,
        log_fn=lambda *a, **kw: None,
    )
    ctx_local = StageContext(
        job_id="local1",
        config={},
        paths=JobPaths(settings.resolved_storage_dir(), "local1"),
        settings=settings,
        db=db,
        hardware=hw,
        model_manager=mm,
        log_fn=lambda *a, **kw: None,
    )
    assert stage.should_skip(ctx_url) is False
    assert stage.should_skip(ctx_local) is True


def test_translation_checkpoint_resume(tmp_path: Path) -> None:
    import json
    from app.pipeline.base import StageContext

    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "app.db",
        models_dir=tmp_path / "models",
        require_cuda=True,
        min_free_disk_gb=0.1,
    )
    db = Database(settings.resolved_db_path())
    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=1024, storage_path=settings.resolved_storage_dir())
    mm = ModelManager(hw, require_cuda=True, vram_safety_margin_mb=1024)

    translated_calls: list[str] = []

    class _CountingTranslator(BaseTranslatorAdapter):
        def load(self, device: str, config: dict[str, Any] | None = None) -> None:
            self._is_loaded = True

        def unload(self) -> None:
            self._is_loaded = False

        def translate_batch(
            self,
            items: list[dict[str, Any]],
            *,
            source_lang: str = "zh",
            target_lang: str = "id",
            style: str = "natural_drama",
            glossary: list[dict[str, Any]] | None = None,
            prev_context: list[dict[str, Any]] | None = None,
            next_context: list[dict[str, Any]] | None = None,
        ) -> list[dict[str, Any]]:
            out = []
            for s in items:
                translated_calls.append(s["text"])
                out.append({"index": s["index"], "translation": f"[{target_lang}] {s['text']}"})
            return out

    mm.register(
        ModelSpec(key="translator-gguf", display_name="Counting", category="translator", model_id="stub", estimated_vram_mb=200),
        lambda spec: _CountingTranslator(spec),
    )

    job = db.create_job(filename="long_ep.mp4", config={"target_language": "en", "translation_model": "translator-gguf"})
    job_id = job["id"]
    paths = JobPaths(settings.resolved_storage_dir(), job_id)
    paths.ensure_dirs()

    asr_segs = [
        {"index": 1, "start_ms": 0, "end_ms": 1000, "text": "第一句"},
        {"index": 2, "start_ms": 1000, "end_ms": 2000, "text": "第二句"},
        {"index": 3, "start_ms": 2000, "end_ms": 3000, "text": "第三句"},
    ]
    paths.asr_raw_file.write_text(json.dumps({"segments": asr_segs}, ensure_ascii=False), encoding="utf-8")
    # Pre-seed partial checkpoint with segment 1 & 2 already done
    partial_file = paths.stages_dir / "translation_partial.json"
    partial_file.write_text(
        json.dumps(
            {
                "target_lang": "en",
                "segments": [
                    {"index": 1, "start_ms": 0, "end_ms": 1000, "text_zh": "第一句", "text_translated": "[en] 第一句"},
                    {"index": 2, "start_ms": 1000, "end_ms": 2000, "text_zh": "第二句", "text_translated": "[en] 第二句"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    ctx = StageContext(
        job_id=job_id,
        config=job["config"],
        paths=paths,
        settings=settings,
        db=db,
        hardware=hw,
        model_manager=mm,
        log_fn=lambda *a, **kw: None,
    )
    res = TranslationStage().run(ctx)
    assert res.status == "completed"
    # Only segment 3 should have been sent to the translator!
    assert translated_calls == ["第三句"]
    assert not partial_file.exists()
    final_data = json.loads(paths.translation_raw_file.read_text(encoding="utf-8"))
    assert [s["text_translated"] for s in final_data["segments"]] == [
        "[en] 第一句",
        "[en] 第二句",
        "[en] 第三句",
    ]


def test_dynamic_cascade_bleed_escalation_music_gate_and_llm_arbitration(tmp_path: Path) -> None:
    import json
    import numpy as np
    import soundfile as sf
    from app.adapters.base import BaseSeparatorAdapter
    from app.pipeline.base import StageContext
    from app.pipeline.stages.source_separation import SourceSeparationStage

    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "app.db",
        models_dir=tmp_path / "models",
        require_cuda=True,
        min_free_disk_gb=0.1,
    )
    db = Database(settings.resolved_db_path())
    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=1024, storage_path=settings.resolved_storage_dir())
    mm = ModelManager(hw, require_cuda=True, vram_safety_margin_mb=1024)

    sr = 16000
    t = np.linspace(0, 6.0, sr * 6, endpoint=False, dtype=np.float32)
    tone_loud = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    silence = np.zeros_like(t)

    # Stub TIGER-DnR:
    # - Seg 0 (0-2s): loud dialogue, silent music -> clean (no bleed)
    # - Seg 1 (2-4s): quiet dialogue, loud music -> bleed_ratio > 0.65 (escalate -> dialogue survives!)
    # - Seg 2 (4-6s): quiet dialogue, loud music -> bleed_ratio > 0.65 (escalate -> BS-RoFormer returns silence -> music-only gated!)
    class _StubTiger(BaseSeparatorAdapter):
        def load(self, device, config=None):
            self._is_loaded = True

        def unload(self):
            self._is_loaded = False

        def separate(self, audio_path: Path, output_dir: Path, *, progress_callback=None):
            output_dir.mkdir(parents=True, exist_ok=True)
            dial = np.zeros(sr * 6, dtype=np.float32)
            music = np.zeros(sr * 6, dtype=np.float32)
            dial[0 : sr * 2] = tone_loud[0 : sr * 2]
            dial[sr * 2 : sr * 4] = 0.05 * tone_loud[sr * 2 : sr * 4]
            music[sr * 2 : sr * 4] = tone_loud[sr * 2 : sr * 4]
            dial[sr * 4 : sr * 6] = 0.05 * tone_loud[sr * 4 : sr * 6]
            music[sr * 4 : sr * 6] = tone_loud[sr * 4 : sr * 6]
            d_path = output_dir / "dialogue_separated.wav"
            m_path = output_dir / "tiger_music.wav"
            sf.write(str(d_path), dial, sr)
            sf.write(str(m_path), music, sr)
            return {"dialogue": d_path, "music": m_path}

    roformer_calls: list[str] = []

    class _StubRoFormer(BaseSeparatorAdapter):
        def load(self, device, config=None):
            self._is_loaded = True

        def unload(self):
            self._is_loaded = False

        def separate(self, audio_path: Path, output_dir: Path, *, progress_callback=None):
            output_dir.mkdir(parents=True, exist_ok=True)
            roformer_calls.append(audio_path.name)
            data, s_r = sf.read(str(audio_path), dtype="float32")
            out_p = output_dir / "vocals.wav"
            # Seg 1 (idx 1) has real vocal energy; Seg 2 (idx 2) is pure BGM -> near-silent vocal stem
            if "0002" in audio_path.name:
                sf.write(str(out_p), np.zeros_like(data), s_r)
            else:
                sf.write(str(out_p), np.full_like(data, 0.2), s_r)
            return {"dialogue": out_p}

    class _PathAwareASR(BaseASRAdapter):
        def load(self, device, config=None):
            self._is_loaded = True

        def unload(self):
            self._is_loaded = False

        def transcribe_chunk(self, audio_path: str, *, language="zh", hotwords=None, context_prompt=None):
            name = Path(audio_path).name
            if name.startswith("roformer_"):
                return ASRChunkResult(text="真正的台词", raw_text="真正的台词", language="zh")
            if "0001" in name:
                return ASRChunkResult(text="背景歌词干扰", raw_text="背景歌词干扰", language="zh")
            return ASRChunkResult(text="你好世界", raw_text="你好世界", language="zh")

    class _ArbitratingTranslator(BaseTranslatorAdapter):
        def load(self, device, config=None):
            self._is_loaded = True

        def unload(self):
            self._is_loaded = False

        def translate_batch(self, items, *, source_lang="zh", target_lang="id", style="natural_drama", glossary=None, prev_context=None, next_context=None):
            out = []
            for it in items:
                # Verify bleed_suspected & roformer candidate were passed to LLM
                if it.get("bleed_suspected"):
                    assert it["candidates"]["roformer"] == "真正的台词"
                    out.append({"index": it["index"], "translation": ""})  # Simulate LLM stripping pure BGM lyrics
                else:
                    out.append({"index": it["index"], "translation": "Halo dunia"})
            return out

    mm.register(ModelSpec(key="tiger-dnr", display_name="TIGER-DnR", category="separator", model_id="stub", estimated_vram_mb=200), _StubTiger)
    mm.register(ModelSpec(key="bs-roformer", display_name="BS-RoFormer", category="separator", model_id="stub", estimated_vram_mb=200), _StubRoFormer)
    mm.register(ModelSpec(key="qwen3-asr-1.7b", display_name="Qwen3-ASR", category="asr", model_id="stub", estimated_vram_mb=200), _PathAwareASR)
    mm.register(ModelSpec(key="translator-gguf", display_name="GGUF", category="translator", model_id="stub", estimated_vram_mb=200), _ArbitratingTranslator)

    job = db.create_job(
        filename="bgm_test.mp4",
        config={
            "enable_source_separation": True,
            "separation_strategy": "dynamic_cascade",
            "enable_secondary_asr": False,
            "use_silero_acoustic_vad": False,
            "asr_model": "qwen3-asr-1.7b",
            "translation_model": "translator-gguf",
        },
    )
    job_id = job["id"]
    paths = JobPaths(settings.resolved_storage_dir(), job_id)
    paths.ensure_dirs()
    sf.write(str(paths.original_audio_16k), tone_loud, sr)
    sf.write(str(paths.original_audio_44k), tone_loud, sr)
    paths.vad_segments_file.write_text(
        json.dumps(
            {
                "segments": [
                    {"index": 0, "start_ms": 0, "end_ms": 2000, "duration_ms": 2000},
                    {"index": 1, "start_ms": 2000, "end_ms": 4000, "duration_ms": 2000},
                    {"index": 2, "start_ms": 4000, "end_ms": 6000, "duration_ms": 2000},
                ]
            }
        ),
        encoding="utf-8",
    )

    ctx = StageContext(
        job_id=job_id,
        config=job["config"],
        paths=paths,
        settings=settings,
        db=db,
        hardware=hw,
        model_manager=mm,
        log_fn=lambda *a, **kw: None,
    )

    sep_res = SourceSeparationStage().run(ctx)
    assert sep_res.status == "completed"
    assert sep_res.metrics["flagged_rms_bleed_count"] == 2
    assert len(roformer_calls) == 0  # Dynamic cascade MUST NOT run BS-RoFormer on full audio!

    asr_res = ASRStage().run(ctx)
    assert asr_res.status == "completed"
    # BS-RoFormer escalated ONLY on the 2 bleed-flagged segments (0001 and 0002), never on clean 0000!
    assert len(roformer_calls) == 2
    assert asr_res.metrics["filtered_music_only_count"] == 1
    asr_raw = json.loads(paths.asr_raw_file.read_text(encoding="utf-8"))
    assert len(asr_raw["segments"]) == 2  # Seg 2 was gated out as music-only!
    assert asr_raw["segments"][1]["bleed_suspected"] is True
    assert asr_raw["segments"][1]["text"] == "真正的台词"

    trans_res = TranslationStage().run(ctx)
    assert trans_res.status == "completed"
    assert trans_res.metrics["filtered_bgm_lyrics"] == 1
    trans_raw = json.loads(paths.translation_raw_file.read_text(encoding="utf-8"))
    assert len(trans_raw["segments"]) == 1
    assert trans_raw["segments"][0]["text_translated"] == "Halo dunia"


def test_laya_acoustic_fastpath_batched_triage_and_explicit_hitl_feedback(tmp_path: Path) -> None:
    import json
    import numpy as np
    import soundfile as sf
    from app.adapters.base import BaseDecisionAdapter, BaseSeparatorAdapter
    from app.adapters.decision_laya import LAYA_AUDIO_TRIAGE_QUESTIONS
    from app.pipeline.base import StageContext
    from app.pipeline.stages.source_separation import SourceSeparationStage

    # Verify strict 2-option choice schema (never noul or score)
    for q_key, q_def in LAYA_AUDIO_TRIAGE_QUESTIONS.items():
        assert q_def["type"] == "choice", f"{q_key} must use 2-option choice"
        assert set(q_def["criteria"].keys()) == {"A", "B"}

    learner_dir = tmp_path / "laya_learner"
    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "app.db",
        laya_learner_dir=learner_dir,
        models_dir=tmp_path / "models",
        require_cuda=True,
        min_free_disk_gb=0.1,
    )
    db = Database(settings.resolved_db_path())
    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=1024, storage_path=settings.resolved_storage_dir())
    mm = ModelManager(hw, require_cuda=True, vram_safety_margin_mb=1024)

    sr = 16000
    t = np.linspace(0, 6.0, sr * 6, endpoint=False, dtype=np.float32)
    tone = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    class _StubTiger3(BaseSeparatorAdapter):
        def load(self, device, config=None):
            self._is_loaded = True

        def unload(self):
            self._is_loaded = False

        def separate(self, audio_path: Path, output_dir: Path, *, progress_callback=None):
            output_dir.mkdir(parents=True, exist_ok=True)
            dial = np.zeros(sr * 6, dtype=np.float32)
            music = np.zeros(sr * 6, dtype=np.float32)
            # Seg 0 (0-2s): heavy_leak (music >> dial) -> fast-path straight to RoFormer, skip TIGER ASR
            dial[0 : sr * 2] = 0.02 * tone[0 : sr * 2]
            music[0 : sr * 2] = tone[0 : sr * 2]
            # Seg 1 (2-4s): ambiguous zone (music/dial ~ 0.6) -> routed to Laya triage
            dial[sr * 2 : sr * 4] = 0.20 * tone[sr * 2 : sr * 4]
            music[sr * 2 : sr * 4] = 0.12 * tone[sr * 2 : sr * 4]
            # Seg 2 (4-6s): clean (music == 0) -> skips Laya
            dial[sr * 4 : sr * 6] = tone[sr * 4 : sr * 6]
            d_path = output_dir / "dialogue_separated.wav"
            m_path = output_dir / "tiger_music.wav"
            sf.write(str(d_path), dial, sr)
            sf.write(str(m_path), music, sr)
            return {"dialogue": d_path, "music": m_path}

    laya_received_states: list[dict[str, Any]] = []

    class _StubLaya(BaseDecisionAdapter):
        def load(self, device, config=None):
            self._is_loaded = True

        def unload(self):
            self._is_loaded = False

        def evaluate_segments_batch(self, states, *, batch_size=16):
            laya_received_states.extend(states)
            # Drop ambiguous Seg 1 as auto-routed leaked BGM lyrics
            return [
                {
                    "is_leaked_bgm_lyrics": {"choice": "B", "route": "auto", "abstain": False},
                    "needs_roformer_escalation": {"choice": "A", "route": "auto", "abstain": False},
                    "drop_as_bgm": True,
                    "escalate_roformer": False,
                    "needs_human_review": False,
                }
                for _ in states
            ]

    class _StubRoFormerKeep(BaseSeparatorAdapter):
        def load(self, device, config=None):
            self._is_loaded = True

        def unload(self):
            self._is_loaded = False

        def separate(self, audio_path: Path, output_dir: Path, *, progress_callback=None):
            output_dir.mkdir(parents=True, exist_ok=True)
            data, s_r = sf.read(str(audio_path), dtype="float32")
            out_p = output_dir / "vocals.wav"
            sf.write(str(out_p), np.full_like(data, 0.2), s_r)
            return {"dialogue": out_p}

    mm.register(ModelSpec(key="tiger-dnr", display_name="TIGER-DnR", category="separator", model_id="stub", estimated_vram_mb=200), _StubTiger3)
    mm.register(ModelSpec(key="bs-roformer", display_name="BS-RoFormer", category="separator", model_id="stub", estimated_vram_mb=200), _StubRoFormerKeep)
    mm.register(ModelSpec(key="laya-multilingual", display_name="Laya-Multilingual", category="decision", model_id="stub", estimated_vram_mb=200), _StubLaya)
    mm.register(
        ModelSpec(key="qwen3-asr-1.7b", display_name="Qwen3-ASR", category="asr", model_id="stub", estimated_vram_mb=200),
        lambda spec: _StubASRAdapter(spec, "正常对话"),
    )

    job = db.create_job(
        filename="laya_test.mp4",
        config={
            "enable_source_separation": True,
            "separation_strategy": "dynamic_cascade",
            "enable_secondary_asr": False,
            "enable_laya_triage": True,
            "allow_laya_zero_shot_drop": True,
            "use_silero_acoustic_vad": False,
            "asr_model": "qwen3-asr-1.7b",
        },
    )
    job_id = job["id"]
    paths = JobPaths(settings.resolved_storage_dir(), job_id)
    paths.ensure_dirs()
    sf.write(str(paths.original_audio_16k), tone, sr)
    sf.write(str(paths.original_audio_44k), tone, sr)
    paths.vad_segments_file.write_text(
        json.dumps(
            {
                "segments": [
                    {"index": 0, "start_ms": 0, "end_ms": 2000, "duration_ms": 2000},
                    {"index": 1, "start_ms": 2000, "end_ms": 4000, "duration_ms": 2000},
                    {"index": 2, "start_ms": 4000, "end_ms": 6000, "duration_ms": 2000},
                ]
            }
        ),
        encoding="utf-8",
    )

    ctx = StageContext(
        job_id=job_id,
        config=job["config"],
        paths=paths,
        settings=settings,
        db=db,
        hardware=hw,
        model_manager=mm,
        log_fn=lambda *a, **kw: None,
    )
    sep_res = SourceSeparationStage().run(ctx)
    assert sep_res.status == "completed"
    analysis = json.loads(paths.separation_analysis_file.read_text(encoding="utf-8"))
    assert analysis["segments"][0]["acoustic_decision"] == "heavy_leak"
    assert "spectral_flatness" in analysis["segments"][0]
    assert "spectral_centroid" in analysis["segments"][0]
    assert "vad_clean_speech_prob" in analysis["segments"][0]

    asr_res = ASRStage().run(ctx)
    assert asr_res.status == "completed"
    assert asr_res.metrics["heavy_leak_fastpath_count"] >= 1
    assert asr_res.metrics["laya_evaluated_count"] >= 1
    assert asr_res.metrics["laya_bgm_dropped_count"] >= 1
    # Laya received both acoustic metrics and transcript context
    assert "acoustic" in laya_received_states[0] and "transcript" in laya_received_states[0]

    # Stage 3: Verify normal PATCH /segments does NOT touch Learner, while explicit /audio-feedback DOES
    app = create_app(settings)
    client = TestClient(app)
    db.replace_job_segments(
        job_id,
        [
            {"start_ms": 0, "end_ms": 2000, "zh_text": "你好", "id_text": "Halo", "is_uncertain": True, "bleed_suspected": True},
            {"start_ms": 2000, "end_ms": 4000, "zh_text": "背景歌词", "id_text": "Lirik lagu", "is_uncertain": True, "bleed_suspected": True},
        ],
    )
    patch_r = client.patch(f"/api/jobs/{job_id}/segments", json={"segments": [{"index": 0, "id_text": "Halo semuanya"}]})
    assert patch_r.status_code == 200
    assert not (learner_dir / "hitl_audio_feedback.jsonl").exists()

    fb_clean = client.post(f"/api/jobs/{job_id}/segments/0/audio-feedback", json={"decision": "clean_audio"})
    assert fb_clean.status_code == 200, fb_clean.text
    assert fb_clean.json()["segments"][0]["bleed_suspected"] is False
    assert fb_clean.json()["learner_feedback"]["total_feedback_examples"] == 1

    fb_drop = client.post(f"/api/jobs/{job_id}/segments/1/audio-feedback", json={"decision": "bgm_leak"})
    assert fb_drop.status_code == 200, fb_drop.text
    assert len(fb_drop.json()["segments"]) == 1  # Segment 1 dropped!
    assert fb_drop.json()["learner_feedback"]["total_feedback_examples"] == 2








