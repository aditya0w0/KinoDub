"""FastAPI Backend Server — REST API & WebSocket live updates for the Local AI Video Translation Dashboard."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import re
import shutil
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.adapters.decision_laya import build_laya_segment_state, record_explicit_audio_feedback
from app.adapters.registry import build_model_manager
from app.adapters.translator_gguf import discover_gguf_models, discover_ollama_models
from app.config import Settings, get_settings
from app.core.exceptions import InvalidMediaError, PipelineError
from app.core.hardware import HardwareMonitor
from app.db.database import Database
from app.pipeline.base import JobPaths, read_json, write_json_atomic
from app.pipeline.stages.audio_extraction import SUPPORTED_VIDEO_EXTS, probe_media
from app.pipeline.stages.download import (
    normalize_cookie_browser,
    probe_bilibili_url,
    sanitize_filename,
    validate_bilibili_url,
)
from app.pipeline.stages.hardsub import hardsub_output_path
from app.pipeline.stages.subtitle import (
    SRTParseError,
    export_all_formats,
    parse_srt_strict,
    render_srt,
    smooth_subtitle_timings,
)


_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _range_file_response(
    file_path: Path,
    request: Request,
    *,
    media_type: str,
    download_name: str | None = None,
) -> StreamingResponse:
    """Serve large media files with proper HTTP 206 Partial Content Range support."""
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Media file '{file_path.name}' not found.")

    file_size = file_path.stat().st_size
    range_header = request.headers.get("range")
    base_headers: dict[str, str] = {"Accept-Ranges": "bytes"}
    if download_name:
        from urllib.parse import quote

        suffix = Path(download_name).suffix
        stem_ascii = re.sub(r"[^\x20-\x7e]+", "_", Path(download_name).stem).replace('"', "'").strip(" _") or "export"
        ascii_fallback = f"{stem_ascii}{suffix}"
        encoded_utf8 = quote(download_name, safe="")
        base_headers["Content-Disposition"] = (
            f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded_utf8}'
        )

    start = 0
    end = file_size - 1
    status_code = 200

    if range_header:
        m = _RANGE_RE.match(range_header.strip())
        if not m:
            raise HTTPException(status_code=416, detail="Invalid Range header.")
        s_str, e_str = m.groups()
        if s_str == "" and e_str == "":
            raise HTTPException(status_code=416, detail="Empty Range header.")
        if s_str == "":
            suffix_len = int(e_str)
            start = max(0, file_size - suffix_len)
            end = file_size - 1
        else:
            start = int(s_str)
            end = int(e_str) if e_str else file_size - 1

        if start >= file_size or end < start:
            raise HTTPException(
                status_code=416,
                detail="Requested range not satisfiable.",
                headers={"Content-Range": f"bytes */{file_size}"},
            )
        end = min(end, file_size - 1)
        status_code = 206
        base_headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"

    content_length = (end - start) + 1 if file_size > 0 else 0
    base_headers["Content-Length"] = str(content_length)

    def _iter_file(s_pos: int, length: int, chunk_size: int = 1024 * 1024) -> Iterator[bytes]:
        remaining = length
        with file_path.open("rb") as fh:
            fh.seek(s_pos)
            while remaining > 0:
                data = fh.read(min(chunk_size, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    return StreamingResponse(
        _iter_file(start, content_length),
        status_code=status_code,
        media_type=media_type,
        headers=base_headers,
    )


class GlossaryCreate(BaseModel):
    source_zh: str = Field(..., min_length=1)
    target_id: str = Field(..., min_length=1)
    category: str = Field(default="character_name")
    notes: str = Field(default="")
    job_id: str | None = None


class GlossaryUpdate(BaseModel):
    source_zh: str | None = None
    target_id: str | None = None
    category: str | None = None
    notes: str | None = None


class SubtitleSegmentPayload(BaseModel):
    id: int
    start_ms: int
    end_ms: int
    speaker: str | None = None
    emotion: str | None = None
    text_zh: str
    text_translated: str
    uncertain: bool = False
    selected_source: str = "original"


class SubtitlesUpdatePayload(BaseModel):
    segments: list[SubtitleSegmentPayload]
    max_chars_per_line: int = 42


class SegmentPatchItem(BaseModel):
    id: int | None = None
    index: int | None = None
    seq_index: int | None = None
    zh_text: str | None = None
    id_text: str | None = None
    start_time: float | None = None
    end_time: float | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    speaker: str | None = None
    emotion: str | None = None
    is_uncertain: bool | None = None
    bleed_suspected: bool | None = None
    edited: bool | None = None
    asr_candidates: dict[str, Any] | None = None


class SegmentsPatchPayload(BaseModel):
    segments: list[SegmentPatchItem]
    max_chars_per_line: int | None = None
    replace_all: bool = False


class RawSubtitlesPutPayload(BaseModel):
    format: str = "srt"
    lang: str = "id"
    content: str


class HardsubStylePayload(BaseModel):
    font_size: int | None = None
    margin_v: int | None = None
    margin_v_pct: float | None = None
    outline: float | None = None
    box_opacity: float | None = None
    position: str | None = None


class ApproveJobPayload(BaseModel):
    hardsub_mode: str | None = None
    style: HardsubStylePayload | None = None


class RetryPayload(BaseModel):
    from_stage: str | None = None


class AudioFeedbackPayload(BaseModel):
    decision: str = Field(..., pattern="^(bgm_leak|clean_audio)$")


class ProbeUrlPayload(BaseModel):
    url: str = Field(..., min_length=5)
    cookies_from_browser: str | None = None


class FromUrlJobPayload(BaseModel):
    url: str = Field(..., min_length=5)
    title: str | None = None
    duration_sec: float | None = None
    uploader: str | None = None
    download_quality: str = Field(default="best")
    cookies_from_browser: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    db = Database(cfg.resolved_db_path())
    hardware = HardwareMonitor(
        device_index=cfg.cuda_device_index,
        vram_safety_margin_mb=cfg.vram_safety_margin_mb,
        storage_path=cfg.resolved_storage_dir(),
    )
    # Registry-only ModelManager in API server (never loads AI models on startup!)
    model_catalog_mm = build_model_manager(cfg, hardware)

    worker_proc_holder: dict[str, subprocess.Popen[str] | None] = {"proc": None}

    def _is_worker_alive_online() -> bool:
        import psutil

        proc = worker_proc_holder["proc"]
        if proc is not None and proc.poll() is None:
            return True
        hb = db.get_runtime_state("worker_heartbeat")
        if hb and hb.get("status") == "online" and hb.get("timestamp"):
            pid = hb.get("pid")
            if pid and not psutil.pid_exists(int(pid)):
                return False
            try:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(hb["timestamp"])).total_seconds()
                return age <= 10.0
            except Exception:
                return False
        return False

    def _start_worker_subprocess() -> dict[str, Any]:
        if _is_worker_alive_online():
            return {"started": False, "reason": "Worker is already running."}
        backend_root = Path(__file__).resolve().parents[1]
        proc = subprocess.Popen(
            [sys.executable, "-m", "app.worker"],
            cwd=str(backend_root),
        )
        worker_proc_holder["proc"] = proc
        return {"started": True, "pid": proc.pid}

    def _stop_worker_subprocess() -> dict[str, Any]:
        from app.pipeline.orchestrator import _kill_process_tree

        proc = worker_proc_holder["proc"]
        if proc is not None and proc.poll() is None:
            _kill_process_tree(proc.pid, timeout=5.0)
            worker_proc_holder["proc"] = None
            db.set_runtime_state(
                "model_status",
                {
                    "state": "idle",
                    "active_model_key": None,
                    "active_model_name": None,
                    "active_stage": None,
                    "device": None,
                },
            )
            return {"stopped": True}
        return {"stopped": False, "reason": "No managed worker process running."}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if cfg.auto_start_worker:
            _start_worker_subprocess()
        try:
            yield
        finally:
            _stop_worker_subprocess()

    app = FastAPI(
        title="Local AI Video Translation Dashboard API",
        version="0.1.0",
        description="Modular, VRAM-conscious Chinese Short Drama -> Indonesian video translation pipeline.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.db = db
    app.state.hardware = hardware
    app.state.model_catalog_mm = model_catalog_mm

    def _get_live_model_status() -> dict[str, Any]:
        return db.get_runtime_state("model_status") or model_catalog_mm.get_status().to_dict()

    def _get_worker_status() -> dict[str, Any]:
        import psutil

        hb = db.get_runtime_state("worker_heartbeat")
        if not hb:
            return {"status": "offline", "pid": None, "last_seen": None}
        ts_str = hb.get("timestamp")
        online = hb.get("status") == "online"
        pid = hb.get("pid")
        if online and pid and not psutil.pid_exists(int(pid)):
            online = False
        if online and ts_str:
            try:
                ts = datetime.fromisoformat(ts_str)
                age = (datetime.now(timezone.utc) - ts).total_seconds()
                if age > 10.0:
                    online = False
            except Exception:
                online = False
        return {
            "status": "online" if online else "offline",
            "pid": pid,
            "last_seen": ts_str,
        }

    # ------------------------------------------------------------------
    # System & Dashboard
    # ------------------------------------------------------------------

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok"}

    @app.post("/api/system/worker/start")
    def start_worker() -> dict[str, Any]:
        res = _start_worker_subprocess()
        return {**res, "worker": _get_worker_status()}

    @app.post("/api/system/worker/stop")
    def stop_worker() -> dict[str, Any]:
        res = _stop_worker_subprocess()
        return {**res, "worker": _get_worker_status()}

    @app.get("/api/system/status")
    def system_status() -> dict[str, Any]:
        hw = hardware.snapshot().to_dict()
        return {
            "hardware": hw,
            "model_status": _get_live_model_status(),
            "worker": _get_worker_status(),
            "policy": {
                "require_cuda": cfg.require_cuda,
                "vram_safety_margin_mb": cfg.vram_safety_margin_mb,
                "default_torch_dtype": cfg.default_torch_dtype,
                "min_free_disk_gb": cfg.min_free_disk_gb,
            },
            "paths": {
                "storage_dir": str(cfg.resolved_storage_dir()),
                "models_dir": str(cfg.resolved_models_dir()),
                "gguf_models_dir": str(cfg.resolved_gguf_dir()),
                "ffmpeg": cfg.resolved_ffmpeg(),
            },
        }

    @app.get("/api/models")
    def list_models() -> dict[str, Any]:
        gguf_list = [
            *discover_gguf_models(cfg.resolved_gguf_dir()),
            *discover_ollama_models(cfg.ollama_base_url),
        ]
        if cfg.default_gguf_model:
            p = Path(cfg.default_gguf_model)
            if p.exists() and p.is_file() and not any(g["path"] == str(p) for g in gguf_list):
                gguf_list.insert(
                    0,
                    {
                        "name": p.name,
                        "path": str(p),
                        "size_gb": round(p.stat().st_size / (1024**3), 2),
                        "backend": "llama_server",
                    },
                )
        return {
            "models": model_catalog_mm.list_models(),
            "gguf_files": gguf_list,
            "defaults": {
                "primary_asr": cfg.default_primary_asr_model,
                "secondary_asr": cfg.default_secondary_asr_model,
                "lightweight_asr": cfg.default_lightweight_asr_model,
                "aligner": cfg.default_aligner_model,
                "gguf_model": cfg.default_gguf_model,
                "gguf_backend": cfg.gguf_backend,
                "precision": cfg.default_torch_dtype,
            },
        }

    @app.get("/api/dashboard")
    def dashboard_overview() -> dict[str, Any]:
        return {
            "stats": db.get_dashboard_stats(),
            "hardware": hardware.snapshot().to_dict(),
            "model_status": _get_live_model_status(),
            "worker": _get_worker_status(),
        }

    # ------------------------------------------------------------------
    # Upload & Jobs
    # ------------------------------------------------------------------

    @app.post("/api/jobs/upload")
    async def upload_videos(
        files: list[UploadFile] = File(...),
        config_json: str = Form(default="{}"),
    ) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="No files uploaded.")

        try:
            job_config = json.loads(config_json) if config_json else {}
            if not isinstance(job_config, dict):
                raise ValueError("config_json must be a JSON object")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid pipeline config JSON: {exc}") from exc

        # Enforce minimum free disk space before accepting uploads
        try:
            hardware.ensure_disk_space(cfg.min_free_disk_gb, cfg.resolved_storage_dir())
        except Exception as exc:
            raise HTTPException(status_code=507, detail=str(exc)) from exc

        created_jobs: list[dict[str, Any]] = []
        for upload in files:
            orig_name = Path(upload.filename or "upload.mp4").name
            ext = Path(orig_name).suffix.lower()
            if ext not in SUPPORTED_VIDEO_EXTS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported format '{ext}' for file '{orig_name}'. Supported: {sorted(SUPPORTED_VIDEO_EXTS)}",
                )

            job_id = uuid.uuid4().hex[:12]
            paths = JobPaths(cfg.resolved_storage_dir(), job_id)
            paths.ensure_dirs()
            dst_path = paths.input_dir / orig_name

            def _stream_to_disk() -> None:
                upload.file.seek(0)
                with dst_path.open("wb") as out_f:
                    shutil.copyfileobj(upload.file, out_f, length=4 * 1024 * 1024)

            try:
                await run_in_threadpool(_stream_to_disk)
            finally:
                await upload.close()

            # Validate media & extract initial metadata via ffprobe
            try:
                meta = probe_media(cfg.resolved_ffprobe(), dst_path)
            except InvalidMediaError as exc:
                shutil.rmtree(paths.root, ignore_errors=True)
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                meta = {"filename": orig_name, "size_bytes": dst_path.stat().st_size, "probe_warning": str(exc)}

            if meta.get("has_audio") is False:
                shutil.rmtree(paths.root, ignore_errors=True)
                raise HTTPException(status_code=400, detail=f"File '{orig_name}' contains no audio stream.")

            merged_config = {
                "source_language": "zh",
                "target_language": "id",
                "asr_model": cfg.default_primary_asr_model,
                "secondary_asr_model": cfg.default_secondary_asr_model,
                "enable_secondary_asr": True,
                "enable_source_separation": False,
                "separation_strategy": "dynamic_cascade",
                "separation_model": "tiger-dnr",
                "compare_with_separated": True,
                "enable_audio_preprocessing": False,
                "enable_diarization": False,
                "enable_alignment": False,
                "aligner_model": cfg.default_aligner_model,
                "skip_translation": False,
                "translation_model": "translator-gguf",
                "gguf_model_path": cfg.default_gguf_model,
                "translation_style": "natural_drama",
                "translation_context_window": 4,
                "precision": cfg.default_torch_dtype,
                "vad_threshold": cfg.vad_threshold,
                "vad_min_speech_ms": cfg.vad_min_speech_ms,
                "max_chars_per_line": 42,
                "max_subtitle_duration_sec": 6.5,
                "require_human_review": True,
                "hardsub_mode": "id",
                **job_config,
            }

            req_review = bool(merged_config.get("require_human_review", True))
            hs_mode = str(merged_config.get("hardsub_mode", "id")).lower()
            if hs_mode not in ("none", "id", "bilingual"):
                hs_mode = "id"
            merged_config["require_human_review"] = req_review
            merged_config["hardsub_mode"] = hs_mode

            job = db.create_job(
                filename=orig_name,
                config=merged_config,
                metadata=meta,
                job_id=job_id,
                require_human_review=req_review,
                hardsub_mode=hs_mode,
            )
            db.add_log(job_id, f"Uploaded '{orig_name}' ({meta.get('duration_sec', '?')}s) and queued for GPU processing.", stage_name="upload")
            created_jobs.append(job)

        return {"jobs": created_jobs}

    @app.post("/api/jobs/probe-url")
    async def probe_url_endpoint(payload: ProbeUrlPayload) -> dict[str, Any]:
        try:
            validate_bilibili_url(payload.url)
            normalize_cookie_browser(payload.cookies_from_browser)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            info = await run_in_threadpool(
                probe_bilibili_url,
                payload.url,
                cookies_from_browser=payload.cookies_from_browser,
            )
        except PipelineError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"info": info}

    @app.post("/api/jobs/from-url")
    async def create_job_from_url(payload: FromUrlJobPayload) -> dict[str, Any]:
        try:
            url = validate_bilibili_url(payload.url)
            browser = normalize_cookie_browser(payload.cookies_from_browser)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        quality = (payload.download_quality or "best").strip().lower()
        if quality not in ("best", "1080", "720"):
            quality = "best"

        try:
            hardware.ensure_disk_space(cfg.min_free_disk_gb, cfg.resolved_storage_dir())
        except Exception as exc:
            raise HTTPException(status_code=507, detail=str(exc)) from exc

        job_id = uuid.uuid4().hex[:12]
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        paths.ensure_dirs()

        display_name = (
            f"{sanitize_filename(payload.title)}.mp4"
            if payload.title and payload.title.strip()
            else f"bilibili_{job_id}.mp4"
        )

        merged_config = {
            "source_language": "zh",
            "target_language": "id",
            "asr_model": cfg.default_primary_asr_model,
            "secondary_asr_model": cfg.default_secondary_asr_model,
            "enable_secondary_asr": True,
            "enable_source_separation": False,
            "separation_strategy": "dynamic_cascade",
            "separation_model": "tiger-dnr",
            "compare_with_separated": True,
            "enable_audio_preprocessing": False,
            "enable_diarization": False,
            "enable_alignment": False,
            "aligner_model": cfg.default_aligner_model,
            "skip_translation": False,
            "translation_model": "translator-gguf",
            "gguf_model_path": cfg.default_gguf_model,
            "translation_style": "natural_drama",
            "translation_context_window": 4,
            "precision": cfg.default_torch_dtype,
            "vad_threshold": cfg.vad_threshold,
            "vad_min_speech_ms": cfg.vad_min_speech_ms,
            "max_chars_per_line": 42,
            "max_subtitle_duration_sec": 6.5,
            "require_human_review": True,
            "hardsub_mode": "id",
            **(payload.config or {}),
            "source_url": url,
            "download_quality": quality,
            "cookies_from_browser": browser,
        }

        req_review = bool(merged_config.get("require_human_review", True))
        hs_mode = str(merged_config.get("hardsub_mode", "id")).lower()
        if hs_mode not in ("none", "id", "bilingual"):
            hs_mode = "id"
        merged_config["require_human_review"] = req_review
        merged_config["hardsub_mode"] = hs_mode

        meta: dict[str, Any] = {
            "filename": display_name,
            "source_url": url,
            "download_quality": quality,
        }
        if payload.duration_sec is not None:
            meta["duration_sec"] = payload.duration_sec
        if payload.uploader:
            meta["uploader"] = payload.uploader

        job = db.create_job(
            filename=display_name,
            config=merged_config,
            metadata=meta,
            job_id=job_id,
            require_human_review=req_review,
            hardsub_mode=hs_mode,
        )
        db.add_log(
            job_id,
            f"Queued Bilibili download '{display_name}' from {url} (quality={quality}).",
            stage_name="download",
        )
        return {"job": job}

    @app.get("/api/jobs")
    def list_jobs(limit: int = 100) -> dict[str, Any]:
        return {"jobs": db.list_jobs(limit=limit)}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return {"job": job}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        job = db.request_cancel(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        db.add_log(job_id, "Cancellation requested by user.", stage_name="control", level="WARNING")
        return {"job": job}

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str, payload: RetryPayload | None = None) -> dict[str, Any]:
        from_stage = payload.from_stage if payload else None
        job = db.retry_job(job_id, from_stage=from_stage)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        msg = f"Job re-queued from stage '{from_stage}'." if from_stage else "Job re-queued (resuming from first incomplete stage)."
        db.add_log(job_id, msg, stage_name="control")
        return {"job": job}

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        if job["status"] == "running":
            raise HTTPException(status_code=409, detail="Cannot delete a currently running job. Cancel it first.")
        db.delete_job(job_id)
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        shutil.rmtree(paths.root, ignore_errors=True)
        return {"deleted": True, "job_id": job_id}

    @app.get("/api/jobs/{job_id}/logs")
    def get_job_logs(job_id: str, after_id: int = 0, limit: int = 500) -> dict[str, Any]:
        if not db.get_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        return {"logs": db.get_logs(job_id, after_id=after_id, limit=limit)}

    # ------------------------------------------------------------------
    # Transcript, Editing & Export
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Byte-Range Media Streaming (/media, /audio, /output-video)
    # ------------------------------------------------------------------

    @app.get("/api/jobs/{job_id}/media")
    def stream_source_media(job_id: str, request: Request) -> StreamingResponse:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        # Prefer lightweight H.264 browser preview proxy when generated (for HEVC/MKV sources)
        if paths.preview_video_h264.exists() and paths.preview_video_h264.stat().st_size > 0:
            return _range_file_response(paths.preview_video_h264, request, media_type="video/mp4")
        video_path = paths.find_input_video()
        if not video_path or not video_path.exists():
            raise HTTPException(status_code=404, detail="Source media file not found.")
        mime, _ = mimetypes.guess_type(video_path.name)
        return _range_file_response(video_path, request, media_type=mime or "video/mp4")

    @app.get("/api/jobs/{job_id}/audio")
    def stream_extracted_audio(job_id: str, request: Request) -> StreamingResponse:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        audio_path = paths.original_audio_16k
        if not audio_path.exists():
            raise HTTPException(status_code=404, detail="Extracted audio track not found yet.")
        return _range_file_response(audio_path, request, media_type="audio/wav")

    @app.get("/api/jobs/{job_id}/output-video")
    def stream_output_video(job_id: str, request: Request, download: int = 0) -> StreamingResponse:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        hs_path = (
            Path(job["hardsub_output_path"])
            if job.get("hardsub_output_path")
            else hardsub_output_path(paths.exports_dir, job["filename"])
        )
        if not hs_path.exists():
            raise HTTPException(status_code=404, detail="Rendered hardsub video is not ready yet.")
        return _range_file_response(
            hs_path,
            request,
            media_type="video/mp4",
            download_name=hs_path.name if download else None,
        )

    # ------------------------------------------------------------------
    # Transcript, HITL Segments, Raw SRT Round-Trip & Exports
    # ------------------------------------------------------------------

    def _load_canonical_segments(job: dict[str, Any], paths: JobPaths) -> list[dict[str, Any]]:
        """Load segments from SQLite (backfilling from subtitles_working.json for legacy jobs)."""
        db_segs = db.get_job_segments(job["id"])
        if db_segs:
            return db_segs
        if paths.subtitles_working_file.exists():
            working = read_json(paths.subtitles_working_file)
            raw_segs = working.get("segments", [])
            if raw_segs:
                return db.replace_job_segments(job["id"], raw_segs)
        return []

    def _sync_working_and_exports(
        job: dict[str, Any],
        paths: JobPaths,
        segments: list[dict[str, Any]],
        *,
        max_chars: int = 42,
        hardsub_mode: str | None = None,
        hardsub_style: dict[str, Any] | None = None,
    ) -> dict[str, Path]:
        working_segs = [
            {
                "id": idx + 1,
                "start_ms": int(s["start_ms"]),
                "end_ms": int(s["end_ms"]),
                "speaker": s.get("speaker"),
                "emotion": s.get("emotion"),
                "text_zh": s.get("zh_text", ""),
                "text_translated": s.get("id_text", ""),
                "uncertain": bool(s.get("is_uncertain", False)),
                "bleed_suspected": bool(s.get("bleed_suspected", False)),
                "edited": bool(s.get("edited", False)),
                "selected_source": (s.get("asr_candidates") or {}).get("judge_reason") or "original",
            }
            for idx, s in enumerate(segments)
        ]
        write_json_atomic(
            paths.subtitles_working_file,
            {
                "max_chars_per_line": max_chars,
                "segment_count": len(working_segs),
                "edited": True,
                "segments": working_segs,
            },
        )
        meta = job.get("metadata") or {}
        eff_mode = hardsub_mode or str(job.get("hardsub_mode", "id"))
        eff_style = hardsub_style if hardsub_style is not None else job.get("hardsub_style")
        return export_all_formats(
            segments,
            paths.exports_dir,
            max_chars_per_line=max_chars,
            hardsub_mode=eff_mode,
            play_res_x=int(meta.get("width") or 1920),
            play_res_y=int(meta.get("height") or 1080),
            hardsub_style=eff_style,
        )

    def _serialize_hitl_segments(job: dict[str, Any], paths: JobPaths) -> dict[str, Any]:
        segs = _load_canonical_segments(job, paths)
        working = read_json(paths.subtitles_working_file) if paths.subtitles_working_file.exists() else {}
        meta = job.get("metadata") or {}
        hs_file = (
            Path(job["hardsub_output_path"])
            if job.get("hardsub_output_path")
            else hardsub_output_path(paths.exports_dir, job["filename"])
        )
        duration_ms = int(round(float(meta.get("duration_sec") or 0.0) * 1000))
        out_segs = []
        for idx, s in enumerate(segs):
            s_ms = max(0, int(s["start_ms"]))
            e_ms = max(s_ms + 80, int(s["end_ms"]))
            cands = s.get("asr_candidates") or {}
            out_segs.append(
                {
                    "id": s.get("id", idx + 1),
                    "index": idx,
                    "seq_index": idx,
                    "start_time": round(s_ms / 1000.0, 3),
                    "end_time": round(e_ms / 1000.0, 3),
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "zh_text": s.get("zh_text", ""),
                    "id_text": s.get("id_text", ""),
                    "is_uncertain": bool(s.get("is_uncertain", False)),
                    "bleed_suspected": bool(s.get("bleed_suspected", False)),
                    "edited": bool(s.get("edited", False)),
                    "speaker": s.get("speaker"),
                    "emotion": s.get("emotion"),
                    "selected_source": cands.get("judge_reason") or "original",
                    "asr_candidates": cands,
                }
            )
        return {
            "job_id": job["id"],
            "filename": job["filename"],
            "status": job["status"],
            "target_language": str(job.get("config", {}).get("target_language", "id")),
            "duration_ms": duration_ms,
            "video_width": meta.get("width") or 1920,
            "video_height": meta.get("height") or 1080,
            "require_human_review": job.get("require_human_review", True),
            "hardsub_mode": job.get("hardsub_mode", "id"),
            "hardsub_style": job.get("hardsub_style"),
            "hardsub_output_path": job.get("hardsub_output_path"),
            "review_approved": job.get("review_approved", False),
            "hardsub_ready": hs_file.exists(),
            "hardsub_filename": hs_file.name if hs_file.exists() else None,
            "max_chars_per_line": int(working.get("max_chars_per_line", job.get("config", {}).get("max_chars_per_line", 42))),
            "segments": out_segs,
        }

    @app.get("/api/jobs/{job_id}/transcript")
    def get_transcript(job_id: str) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        asr_raw = read_json(paths.asr_raw_file) if paths.asr_raw_file.exists() else None
        working = read_json(paths.subtitles_working_file) if paths.subtitles_working_file.exists() else None
        exports = (
            sorted(p.name for p in paths.exports_dir.iterdir() if p.is_file())
            if paths.exports_dir.exists()
            else []
        )
        hs_file = hardsub_output_path(paths.exports_dir, job["filename"])
        return {
            "job_id": job_id,
            "asr_raw": asr_raw,
            "working_subtitles": working,
            "exports": exports,
            "hardsub_ready": hs_file.exists(),
            "hardsub_filename": hs_file.name if hs_file.exists() else None,
        }

    @app.get("/api/jobs/{job_id}/segments")
    def get_job_segments(job_id: str) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        return _serialize_hitl_segments(job, paths)

    @app.patch("/api/jobs/{job_id}/segments")
    def patch_job_segments(job_id: str, payload: SegmentsPatchPayload) -> dict[str, Any]:
        """
        Atomically update segment translations, timestamps, splits, or merges in SQLite
        and regenerate draft .srt / .vtt / .ass files.
        Validates 0 <= start_ms < end_ms (HTTP 422 on invalid timing).
        Preserves zh_text immutability during normal edits (only allows zh_text redistribution when replace_all=True).
        """
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        existing = _load_canonical_segments(job, paths)
        if not existing and not payload.replace_all:
            raise HTTPException(status_code=400, detail="No subtitle segments exist yet for this job.")

        working = read_json(paths.subtitles_working_file) if paths.subtitles_working_file.exists() else {}
        max_chars = int(payload.max_chars_per_line or working.get("max_chars_per_line", 42))

        errors: list[dict[str, Any]] = []
        next_segments: list[dict[str, Any]] = []

        if payload.replace_all:
            for idx, item in enumerate(payload.segments):
                s_ms = item.start_ms if item.start_ms is not None else (
                    int(round(item.start_time * 1000)) if item.start_time is not None else 0
                )
                e_ms = item.end_ms if item.end_ms is not None else (
                    int(round(item.end_time * 1000)) if item.end_time is not None else 0
                )
                if s_ms < 0 or e_ms <= s_ms:
                    errors.append({"seq_index": idx, "message": f"Invalid timing: start_ms ({s_ms}) must be >= 0 and < end_ms ({e_ms})."})
                next_segments.append(
                    {
                        "start_ms": s_ms,
                        "end_ms": e_ms,
                        "zh_text": item.zh_text or "",
                        "id_text": item.id_text or "",
                        "speaker": item.speaker,
                        "emotion": item.emotion,
                        "is_uncertain": bool(item.is_uncertain),
                        "bleed_suspected": bool(item.bleed_suspected),
                        "edited": True if item.edited is None else bool(item.edited),
                        "asr_candidates": item.asr_candidates or {},
                    }
                )
        else:
            next_segments = [dict(s) for s in existing]
            for item in payload.segments:
                idx = item.seq_index if item.seq_index is not None else item.index
                if idx is None or idx < 0 or idx >= len(next_segments):
                    errors.append({"seq_index": idx, "message": f"Segment index {idx} out of bounds."})
                    continue
                target = next_segments[idx]
                s_ms = target["start_ms"]
                e_ms = target["end_ms"]
                if item.start_ms is not None:
                    s_ms = int(item.start_ms)
                elif item.start_time is not None:
                    s_ms = int(round(item.start_time * 1000))
                if item.end_ms is not None:
                    e_ms = int(item.end_ms)
                elif item.end_time is not None:
                    e_ms = int(round(item.end_time * 1000))

                if s_ms < 0 or e_ms <= s_ms:
                    errors.append({"seq_index": idx, "message": f"Invalid timing: start_ms ({s_ms}) must be >= 0 and < end_ms ({e_ms})."})
                    continue

                if s_ms != target["start_ms"] or e_ms != target["end_ms"]:
                    target["start_ms"] = s_ms
                    target["end_ms"] = e_ms
                    target["edited"] = True
                if item.id_text is not None and item.id_text != target.get("id_text"):
                    target["id_text"] = item.id_text
                    target["edited"] = True
                if item.speaker is not None:
                    target["speaker"] = item.speaker or None
                    target["edited"] = True
                # Strictly preserve zh_text immutability on non-structural edits!

        if errors:
            raise HTTPException(status_code=422, detail={"message": "Invalid segment timings or indices", "errors": errors})

        saved = db.replace_job_segments(job_id, next_segments)
        _sync_working_and_exports(job, paths, saved, max_chars=max_chars)
        db.add_log(job_id, f"Saved HITL draft ({len(saved)} segments committed atomically).", stage_name="review")
        return _serialize_hitl_segments(job, paths)

    @app.post("/api/jobs/{job_id}/segments/smooth-timing")
    def smooth_job_segments_timing(job_id: str) -> dict[str, Any]:
        """Apply natural reading-speed timing (min duration, 17 CPS linger, anti-flicker gap bridging)."""
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        current = _load_canonical_segments(job, paths)
        if not current:
            return _serialize_hitl_segments(job, paths)

        working = read_json(paths.subtitles_working_file) if paths.subtitles_working_file.exists() else {}
        max_chars = int(working.get("max_chars_per_line", job.get("config", {}).get("max_chars_per_line", 42)))
        max_dur_ms = int(float(job.get("config", {}).get("max_subtitle_duration_sec", 6.5)) * 1000)

        smoothed = smooth_subtitle_timings(current, max_duration_ms=max_dur_ms)
        saved = db.replace_job_segments(job_id, smoothed)
        _sync_working_and_exports(job, paths, saved, max_chars=max_chars)
        db.add_log(
            job_id,
            f"Applied natural subtitle reading-speed timing to {len(saved)} segment(s) (17 CPS / min 1.1s / +380ms linger).",
            stage_name="review",
        )
        return _serialize_hitl_segments(job, paths)

    @app.post("/api/jobs/{job_id}/segments/{seq_index}/audio-feedback")
    def submit_segment_audio_feedback(
        job_id: str,
        seq_index: int,
        payload: AudioFeedbackPayload,
    ) -> dict[str, Any]:
        """
        Stage 3 Explicit HITL Feedback Loop for `laya.Learner`:
        Strictly separated from normal translation text edits. Only triggered by explicit
        'Mark BGM Leak (Drop)' or 'Confirm Clean Audio' actions in the Subtitle Editor.
        """
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        current = _load_canonical_segments(job, paths)
        if seq_index < 0 or seq_index >= len(current):
            raise HTTPException(status_code=404, detail=f"Segment index {seq_index} out of bounds.")

        target = current[seq_index]
        cands = target.get("asr_candidates") or {}
        if payload.decision == "clean_audio" and cands.get("audio_feedback") == "clean_audio":
            jsonl_path = cfg.resolved_laya_learner_dir() / "hitl_audio_feedback.jsonl"
            total_ex = 0
            if jsonl_path.exists():
                with jsonl_path.open("r", encoding="utf-8") as fh:
                    total_ex = sum(1 for _ in fh)
            return {
                **_serialize_hitl_segments(job, paths),
                "learner_feedback": {
                    "decision": "clean_audio",
                    "already_confirmed": True,
                    "status": "already_confirmed",
                    "total_feedback_examples": total_ex,
                },
            }
        acoustic = cands.get("acoustic") or {}
        prev_zh = current[seq_index - 1].get("zh_text", "") if seq_index > 0 else ""
        next_zh = current[seq_index + 1].get("zh_text", "") if seq_index + 1 < len(current) else ""

        state = build_laya_segment_state(
            music_to_dialogue_rms=acoustic.get("music_to_dialogue_rms"),
            vad_clean_speech_prob=acoustic.get("vad_clean_speech_prob"),
            spectral_flatness=acoustic.get("spectral_flatness"),
            spectral_centroid=acoustic.get("spectral_centroid"),
            prev_line=prev_zh,
            orig=cands.get("orig") or target.get("zh_text", ""),
            tiger=cands.get("tiger") or "",
            next_line=next_zh,
        )

        feedback_result = record_explicit_audio_feedback(
            cfg.resolved_laya_learner_dir(),
            state,
            payload.decision,  # type: ignore[arg-type]
        )

        working = read_json(paths.subtitles_working_file) if paths.subtitles_working_file.exists() else {}
        max_chars = int(working.get("max_chars_per_line", job.get("config", {}).get("max_chars_per_line", 42)))

        if payload.decision == "bgm_leak":
            updated_segs = [s for i, s in enumerate(current) if i != seq_index]
            db.add_log(
                job_id,
                f"HITL audio feedback: dropped segment #{seq_index + 1} as BGM leak -> updated Laya Learner "
                f"({feedback_result['total_feedback_examples']} total examples).",
                stage_name="review",
            )
        else:
            updated_segs = [dict(s) for s in current]
            updated_segs[seq_index]["is_uncertain"] = False
            updated_segs[seq_index]["bleed_suspected"] = False
            updated_cands = {**(updated_segs[seq_index].get("asr_candidates") or {}), "audio_feedback": "clean_audio"}
            updated_segs[seq_index]["asr_candidates"] = updated_cands
            db.add_log(
                job_id,
                f"HITL audio feedback: confirmed segment #{seq_index + 1} as clean audio -> updated Laya Learner "
                f"({feedback_result['total_feedback_examples']} total examples).",
                stage_name="review",
            )

        saved = db.replace_job_segments(job_id, updated_segs)
        _sync_working_and_exports(job, paths, saved, max_chars=max_chars)
        return {
            **_serialize_hitl_segments(job, paths),
            "learner_feedback": feedback_result,
        }

    @app.get("/api/jobs/{job_id}/subtitles/raw")
    def get_raw_subtitles(job_id: str, format: str = "srt", lang: str = "id") -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        segs = _load_canonical_segments(job, paths)
        working = read_json(paths.subtitles_working_file) if paths.subtitles_working_file.exists() else {}
        max_chars = int(working.get("max_chars_per_line", 42))

        norm = [
            {
                **s,
                "text_zh": s.get("zh_text", ""),
                "text_translated": s.get("id_text", ""),
            }
            for s in segs
        ]
        if format.lower() == "ass":
            ass_path = paths.exports_dir / ("subtitles_bilingual.ass" if lang == "bilingual" else "final.ass")
            content = ass_path.read_text(encoding="utf-8") if ass_path.exists() else ""
            return {"format": "ass", "lang": lang, "content": content}

        content = render_srt(
            norm,
            field="text_translated",
            max_chars_per_line=max_chars,
            bilingual=(lang == "bilingual"),
        )
        return {"format": "srt", "lang": lang, "content": content}

    @app.put("/api/jobs/{job_id}/subtitles/raw")
    def put_raw_subtitles(job_id: str, payload: RawSubtitlesPutPayload) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        if payload.format.lower() != "srt":
            raise HTTPException(status_code=400, detail="Only 'srt' raw round-trip parsing is supported.")

        try:
            blocks = parse_srt_strict(payload.content)
        except SRTParseError as exc:
            return JSONResponse(
                status_code=422,
                content={"line_number": exc.line_number, "message": exc.message, "detail": str(exc)},
            )

        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        existing = _load_canonical_segments(job, paths)
        working = read_json(paths.subtitles_working_file) if paths.subtitles_working_file.exists() else {}
        max_chars = int(working.get("max_chars_per_line", 42))

        updated: list[dict[str, Any]] = []
        for idx, blk in enumerate(blocks):
            prev = existing[idx] if idx < len(existing) else None
            raw_text = blk["text"].strip()
            # In bilingual mode, last line is original ZH if it matches prev zh_text; preserve zh_text immutably
            id_text = raw_text
            if payload.lang == "bilingual" and prev and prev.get("zh_text"):
                lines = raw_text.split("\n")
                if len(lines) >= 2 and lines[-1].strip() == prev["zh_text"].strip():
                    id_text = "\n".join(lines[:-1]).strip()

            was_modified = (
                prev is None
                or prev["start_ms"] != blk["start_ms"]
                or prev["end_ms"] != blk["end_ms"]
                or prev["id_text"] != id_text
            )
            updated.append(
                {
                    "start_ms": blk["start_ms"],
                    "end_ms": blk["end_ms"],
                    "zh_text": prev["zh_text"] if prev else "",
                    "id_text": id_text,
                    "speaker": prev.get("speaker") if prev else None,
                    "emotion": prev.get("emotion") if prev else None,
                    "is_uncertain": bool(prev.get("is_uncertain", False)) if prev else False,
                    "bleed_suspected": bool(prev.get("bleed_suspected", False)) if prev else False,
                    "edited": True if was_modified else bool(prev.get("edited", False) if prev else True),
                    "asr_candidates": prev.get("asr_candidates", {}) if prev else {},
                }
            )

        saved = db.replace_job_segments(job_id, updated)
        _sync_working_and_exports(job, paths, saved, max_chars=max_chars)
        db.add_log(job_id, f"Synced raw SRT ({len(saved)} blocks) to SQLite segments.", stage_name="review")
        return _serialize_hitl_segments(job, paths)

    @app.post("/api/jobs/{job_id}/export-subtitles")
    def export_subtitles_only(job_id: str) -> dict[str, Any]:
        """Generate final id.srt, zh.srt, bilingual.srt, id.vtt, and final.ass without video encoding."""
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        segs = _load_canonical_segments(job, paths)
        if not segs:
            raise HTTPException(status_code=400, detail="No subtitles available to export.")
        working = read_json(paths.subtitles_working_file) if paths.subtitles_working_file.exists() else {}
        max_chars = int(working.get("max_chars_per_line", 42))

        _sync_working_and_exports(job, paths, segs, max_chars=max_chars)
        return {
            "job_id": job_id,
            "downloads": {
                "id_srt": f"/api/jobs/{job_id}/export/srt_id",
                "zh_srt": f"/api/jobs/{job_id}/export/srt_zh",
                "bilingual_srt": f"/api/jobs/{job_id}/export/srt_bilingual",
                "id_vtt": f"/api/jobs/{job_id}/export/vtt_id",
                "final_ass": f"/api/jobs/{job_id}/export/ass_final",
            },
        }

    @app.post("/api/jobs/{job_id}/approve")
    def approve_job(job_id: str, payload: ApproveJobPayload | None = None) -> dict[str, Any]:
        """
        Finalize reviewed subtitles (.srt, .vtt, .txt, resolution-aware .ass).
        Transitions job to 'rendering_hardsub' if hardsub_mode != 'none', else 'completed'.
        Supports re-editing & re-burning already 'completed' jobs without re-running ASR/LLM.
        """
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        segs = _load_canonical_segments(job, paths)
        if not segs:
            raise HTTPException(status_code=400, detail="No subtitles available to approve.")

        working = read_json(paths.subtitles_working_file) if paths.subtitles_working_file.exists() else {}
        max_chars = int(working.get("max_chars_per_line", 42))

        req_mode = (payload.hardsub_mode if payload and payload.hardsub_mode else job.get("hardsub_mode", "id")).lower()
        if req_mode not in ("none", "id", "bilingual"):
            req_mode = "id"
        req_style = payload.style.model_dump(exclude_none=True) if payload and payload.style else job.get("hardsub_style")

        exported = _sync_working_and_exports(
            job,
            paths,
            segs,
            max_chars=max_chars,
            hardsub_mode=req_mode,
            hardsub_style=req_style,
        )

        has_video = bool(job.get("metadata", {}).get("has_video", True))
        needs_hardsub = req_mode != "none" and has_video
        next_status = "rendering_hardsub" if needs_hardsub else "completed"

        updated_job = db.approve_job_review(
            job_id,
            next_status=next_status,
            hardsub_mode=req_mode,
            hardsub_style=req_style,
        )
        db.add_log(
            job_id,
            f"Human review approved (mode={req_mode}). Regenerated final SRT/VTT/ASS exports. "
            f"{'Queued for FFmpeg NVENC hardsub rendering.' if needs_hardsub else 'Job marked completed.'}",
            stage_name="review",
        )
        return {
            "job": updated_job,
            "exported_files": [p.name for p in exported.values()],
        }

    @app.put("/api/jobs/{job_id}/subtitles")
    def update_subtitles(job_id: str, payload: SubtitlesUpdatePayload) -> dict[str, Any]:
        """
        Save edited subtitle segments to `subtitles_working.json` and regenerate SRT/VTT/TXT/ASS exports.
        NEVER modifies immutable `asr_raw.json`.
        """
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        paths.ensure_dirs()

        segments = [seg.model_dump() for seg in payload.segments]
        working_data = {
            "max_chars_per_line": payload.max_chars_per_line,
            "segment_count": len(segments),
            "edited": True,
            "segments": segments,
        }
        write_json_atomic(paths.subtitles_working_file, working_data)
        exported = export_all_formats(
            segments,
            paths.exports_dir,
            max_chars_per_line=payload.max_chars_per_line,
            hardsub_mode=str(job.get("hardsub_mode", "id")),
        )
        db.add_log(job_id, f"Saved {len(segments)} edited subtitle segments and regenerated exports.", stage_name="editor")
        return {
            "working_subtitles": working_data,
            "exported_files": [p.name for p in exported.values()],
        }

    @app.get("/api/jobs/{job_id}/export/{fmt}")
    def download_export(job_id: str, fmt: str) -> FileResponse:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        stem = Path(job["filename"]).stem
        hs_file = hardsub_output_path(paths.exports_dir, job["filename"])

        file_map: dict[str, tuple[Path, str, str]] = {
            "srt_id": (paths.exports_dir / "subtitles_id.srt", f"{stem}.id.srt", "application/x-subrip"),
            "srt_zh": (paths.exports_dir / "subtitles_zh.srt", f"{stem}.zh.srt", "application/x-subrip"),
            "srt_bilingual": (paths.exports_dir / "subtitles_bilingual.srt", f"{stem}.bilingual.srt", "application/x-subrip"),
            "vtt_id": (paths.exports_dir / "subtitles_id.vtt", f"{stem}.id.vtt", "text/vtt"),
            "vtt_zh": (paths.exports_dir / "subtitles_zh.vtt", f"{stem}.zh.vtt", "text/vtt"),
            "txt_id": (paths.exports_dir / "transcript_id.txt", f"{stem}.id.txt", "text/plain"),
            "txt_zh": (paths.exports_dir / "transcript_zh.txt", f"{stem}.zh.txt", "text/plain"),
            "ass_id": (paths.exports_dir / "subtitles_id.ass", f"{stem}.id.ass", "text/plain"),
            "ass_bilingual": (paths.exports_dir / "subtitles_bilingual.ass", f"{stem}.bilingual.ass", "text/plain"),
            "ass_final": (paths.exports_dir / "final.ass", f"{stem}.final.ass", "text/plain"),
            "hardsub_mp4": (hs_file, hs_file.name, "video/mp4"),
            "asr_raw": (paths.asr_raw_file, f"{stem}.asr_raw.json", "application/json"),
        }
        if fmt not in file_map:
            raise HTTPException(status_code=400, detail=f"Unknown export format '{fmt}'. Valid: {sorted(file_map)}")
        target, download_name, media_type = file_map[fmt]
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Export '{fmt}' is not generated yet for this job.")
        return FileResponse(path=str(target), filename=download_name, media_type=media_type)

    # ------------------------------------------------------------------
    # Glossary CRUD (Drama character names, relationships, honorifics)
    # ------------------------------------------------------------------

    @app.get("/api/glossary")
    def list_glossary(job_id: str | None = None) -> dict[str, Any]:
        return {"entries": db.list_glossary(job_id=job_id, include_global=True)}

    @app.post("/api/glossary")
    def create_glossary(entry: GlossaryCreate) -> dict[str, Any]:
        created = db.create_glossary_entry(
            source_zh=entry.source_zh,
            target_id=entry.target_id,
            category=entry.category,
            notes=entry.notes,
            job_id=entry.job_id,
        )
        return {"entry": created}

    @app.put("/api/glossary/{entry_id}")
    def update_glossary(entry_id: int, entry: GlossaryUpdate) -> dict[str, Any]:
        updated = db.update_glossary_entry(
            entry_id,
            source_zh=entry.source_zh,
            target_id=entry.target_id,
            category=entry.category,
            notes=entry.notes,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Glossary entry not found.")
        return {"entry": updated}

    @app.delete("/api/glossary/{entry_id}")
    def delete_glossary(entry_id: int) -> dict[str, Any]:
        if not db.delete_glossary_entry(entry_id):
            raise HTTPException(status_code=404, detail="Glossary entry not found.")
        return {"deleted": True}

    # ------------------------------------------------------------------
    # WebSocket Live Telemetry & Processing Updates
    # ------------------------------------------------------------------

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                payload = {
                    "type": "telemetry",
                    "hardware": hardware.snapshot().to_dict(),
                    "model_status": _get_live_model_status(),
                    "worker": _get_worker_status(),
                    "stats": db.get_dashboard_stats(),
                    "hardsub_progress": db.get_runtime_state("hardsub_progress"),
                }
                await websocket.send_json(payload)
                await asyncio.sleep(1.5)
        except WebSocketDisconnect:
            return
        except Exception:
            return

    return app


app = create_app()
