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
import soundfile as sf

from app.adapters.base import TTSRequest
from app.adapters.decision_laya import build_laya_segment_state, record_explicit_audio_feedback
from app.adapters.publishers.base import PublishError, mask_credentials
from app.adapters.publishers.service import start_publish_job_async, test_account_connection
from app.adapters.registry import build_model_manager
from app.adapters.translator_gguf import discover_gguf_models, discover_ollama_models
from app.config import Settings, get_settings
from app.core.exceptions import InvalidMediaError, PipelineError
from app.core.hardware import HardwareMonitor
from app.db.database import Database
from app.pipeline.base import JobPaths, read_json, write_json_atomic
from app.pipeline.character_registry import CharacterRegistryService
from app.pipeline.stages.audio_extraction import SUPPORTED_VIDEO_EXTS, probe_media
from app.pipeline.stages.download import (
    normalize_cookie_browser,
    probe_bilibili_url,
    sanitize_filename,
    validate_bilibili_url,
)
from app.pipeline.stages.dubbing import (
    DEFAULT_BGM_GAIN_DB,
    DEFAULT_DIALOGUE_GAIN_DB,
    DEFAULT_DUCKING_ATTACK_MS,
    DEFAULT_DUCKING_DB,
    DEFAULT_DUCKING_RELEASE_MS,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SFX_GAIN_DB,
    _write_wav_atomic,
    mix_dubbed_soundtrack,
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


class PublishAccountUpsert(BaseModel):
    id: str | None = None
    platform: str = Field(..., pattern="^(instagram|facebook|x)$")
    label: str = Field(..., min_length=1, max_length=120)
    credentials: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class JobPublishPayload(BaseModel):
    account_ids: list[str] = Field(..., min_length=1)
    caption: str = Field(default="")
    title: str | None = None
    fb_format: str = Field(default="auto", pattern="^(auto|reel|video|both)$")
    auto_split: bool = True
    reel_vertical_pad: bool = False
    vertical_top_text: str = Field(default="", max_length=220)
    vertical_bottom_text: str = Field(default="", max_length=100)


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
    character_id: str | None = None
    speaker_confidence: float | None = None
    is_overlap: bool | None = None
    emotion: str | None = None
    emotion_meta: dict[str, Any] | None = None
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
    remove_watermark: bool | None = None
    remove_hardsubs: bool | None = None
    enable_dubbing: bool | None = None
    tts_model: str | None = None
    dubbing_audio_mode: str | None = None
    dubbing_mix: dict[str, Any] | None = None


class SpeakerAssignPayload(BaseModel):
    speaker_id: str = Field(..., min_length=1)
    character_id: str | None = None
    create_display_name: str | None = None
    add_reference: bool = True


class CharacterCreatePayload(BaseModel):
    display_name: str = Field(..., min_length=1)
    speaking_style: str = ""
    language: str = "zh"
    notes: str = ""


class CharacterUpdatePayload(BaseModel):
    display_name: str | None = None
    speaking_style: str | None = None
    language: str | None = None
    notes: str | None = None


class CharacterMergePayload(BaseModel):
    source_character_id: str = Field(..., min_length=1)
    target_character_id: str = Field(..., min_length=1)


class VoiceProfileUpsertPayload(BaseModel):
    tts_model: str = Field(..., min_length=1)
    reference_id: str | None = None
    reference_audio_path: str | None = None
    language: str = "id"
    config: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class RegenerateDubPayload(BaseModel):
    tts_model: str | None = None
    text: str | None = None
    emotion: str | None = None
    intensity: float | None = None
    delivery: str | None = None
    reference_audio_path: str | None = None
    speed: float = 1.0


class DubbingRemixPayload(BaseModel):
    dialogue_gain_db: float | None = None
    bgm_gain_db: float | None = None
    sfx_gain_db: float | None = None
    ducking_db: float | None = None
    ducking_attack_ms: float | None = None
    ducking_release_ms: float | None = None
    loudness_target_lufs: float | None = None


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


class FromUrlsBatchPayload(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=50)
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

    @app.post("/api/jobs/from-urls-batch")
    async def create_jobs_from_urls_batch(payload: FromUrlsBatchPayload) -> dict[str, Any]:
        """Mass Upload Mode: queue multiple URLs at once with HITL disabled (hands-free end-to-end)."""
        try:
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

        created_jobs: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        seen_urls: set[str] = set()

        for raw_line in payload.urls:
            candidate = (raw_line or "").strip()
            if not candidate:
                continue
            try:
                url = validate_bilibili_url(candidate)
            except ValueError as exc:
                errors.append({"url": candidate, "error": str(exc)})
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)

            job_id = uuid.uuid4().hex[:12]
            paths = JobPaths(cfg.resolved_storage_dir(), job_id)
            paths.ensure_dirs()
            display_name = f"bilibili_{job_id}.mp4"

            merged_config = {
                "source_language": "zh",
                "target_language": "id",
                "asr_model": cfg.default_primary_asr_model,
                "secondary_asr_model": cfg.default_secondary_asr_model,
                "enable_secondary_asr": True,
                "enable_source_separation": True,
                "separation_strategy": "dynamic_cascade",
                "separation_model": "tiger-dnr",
                "compare_with_separated": True,
                "enable_audio_preprocessing": False,
                "enable_diarization": False,
                "enable_alignment": True,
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
                "hardsub_mode": "id",
                **(payload.config or {}),
                # Mass Upload Mode always runs hands-free without HITL pause
                "require_human_review": False,
                "source_url": url,
                "download_quality": quality,
                "cookies_from_browser": browser,
            }
            hs_mode = str(merged_config.get("hardsub_mode", "id")).lower()
            if hs_mode not in ("none", "id", "bilingual"):
                hs_mode = "id"
            merged_config["hardsub_mode"] = hs_mode

            meta: dict[str, Any] = {
                "filename": display_name,
                "source_url": url,
                "download_quality": quality,
                "mass_upload": True,
            }
            job = db.create_job(
                filename=display_name,
                config=merged_config,
                metadata=meta,
                job_id=job_id,
                require_human_review=False,
                hardsub_mode=hs_mode,
            )
            db.add_log(
                job_id,
                f"Queued via Mass Upload (No HITL) from {url} (quality={quality}).",
                stage_name="download",
            )
            created_jobs.append(job)

        if not created_jobs and errors:
            raise HTTPException(status_code=400, detail=f"No valid URLs queued: {errors[0]['error']}")
        return {"jobs": created_jobs, "errors": errors}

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

    @app.get("/api/jobs/{job_id}/thumbnail")
    def get_job_thumbnail(job_id: str) -> FileResponse:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        thumb_path = paths.audio_dir / "thumb.jpg"
        if not thumb_path.exists() or thumb_path.stat().st_size == 0:
            src_video = (
                paths.preview_video_h264
                if paths.preview_video_h264.exists() and paths.preview_video_h264.stat().st_size > 0
                else paths.find_input_video()
            )
            if not src_video or not src_video.exists():
                raise HTTPException(status_code=404, detail="Source video not found.")
            paths.audio_dir.mkdir(parents=True, exist_ok=True)
            ffmpeg_bin = cfg.resolved_ffmpeg()
            for seek in ("1.5", "0.2"):
                proc = subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-v",
                        "error",
                        "-ss",
                        seek,
                        "-i",
                        str(src_video),
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale=320:-2",
                        "-q:v",
                        "4",
                        str(thumb_path),
                    ],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
                if proc.returncode == 0 and thumb_path.exists() and thumb_path.stat().st_size > 0:
                    break
            if not thumb_path.exists() or thumb_path.stat().st_size == 0:
                raise HTTPException(status_code=404, detail="Unable to extract thumbnail.")
        return FileResponse(
            thumb_path,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400"},
        )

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
                    "singing_warning": bool(cands.get("singing_warning", False)),
                    "p_singing": cands.get("p_singing"),
                    "p_speech": cands.get("p_speech"),
                    "singing_ratio": cands.get("singing_ratio"),
                    "edited": bool(s.get("edited", False)),
                    "speaker": s.get("speaker"),
                    "character_id": s.get("character_id"),
                    "speaker_confidence": s.get("speaker_confidence"),
                    "is_overlap": bool(s.get("is_overlap", False)),
                    "emotion": s.get("emotion"),
                    "emotion_meta": s.get("emotion_meta") or {},
                    "dub_audio_path": s.get("dub_audio_path"),
                    "selected_source": cands.get("judge_reason") or "original",
                    "asr_candidates": cands,
                }
            )
        asr_raw_meta = read_json(paths.asr_raw_file) if paths.asr_raw_file.exists() else {}
        dropped_singing_segments = asr_raw_meta.get("dropped_singing_segments") or []
        dubbing_manifest = (
            read_json(paths.dubbing_manifest_file) if paths.dubbing_manifest_file.exists() else None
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
            "dubbing_ready": paths.dubbed_audio_wav.exists(),
            "dubbing_manifest": dubbing_manifest,
            "max_chars_per_line": int(working.get("max_chars_per_line", job.get("config", {}).get("max_chars_per_line", 42))),
            "dropped_singing_segments": dropped_singing_segments,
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
                        "speaker": (item.speaker.strip() or None) if item.speaker is not None else None,
                        "character_id": (item.character_id.strip() or None) if item.character_id is not None else None,
                        "speaker_confidence": item.speaker_confidence,
                        "is_overlap": bool(item.is_overlap) if item.is_overlap is not None else False,
                        "emotion": (item.emotion.strip() or None) if item.emotion is not None else None,
                        "emotion_meta": dict(item.emotion_meta) if item.emotion_meta is not None else {},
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
                    target["speaker"] = item.speaker.strip() or None
                    target["edited"] = True
                if item.character_id is not None:
                    target["character_id"] = item.character_id.strip() or None
                    target["edited"] = True
                if item.speaker_confidence is not None:
                    target["speaker_confidence"] = float(item.speaker_confidence)
                    target["edited"] = True
                if item.is_overlap is not None:
                    target["is_overlap"] = bool(item.is_overlap)
                    target["edited"] = True
                if item.emotion is not None:
                    target["emotion"] = item.emotion.strip() or None
                    target["edited"] = True
                if item.emotion_meta is not None:
                    target["emotion_meta"] = (
                        {}
                        if len(item.emotion_meta) == 0
                        else {**(target.get("emotion_meta") or {}), **item.emotion_meta}
                    )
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
            p_singing=acoustic.get("p_singing", cands.get("p_singing")),
            p_speech=acoustic.get("p_speech", cands.get("p_speech")),
            singing_ratio=acoustic.get("singing_ratio", cands.get("singing_ratio")),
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

    def _update_job_config(job_id: str, new_config: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with db.connect() as conn:
            conn.execute(
                "UPDATE jobs SET config_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(new_config, ensure_ascii=False), now, job_id),
            )

    @app.post("/api/jobs/{job_id}/approve")
    def approve_job(job_id: str, payload: ApproveJobPayload | None = None) -> dict[str, Any]:
        """
        Finalize reviewed subtitles (.srt, .vtt, .txt, resolution-aware .ass).
        Transitions job to 'rendering_hardsub' when hardsub_mode != 'none' or when
        dubbing is enabled with dubbing_audio_mode != 'export_only', else 'completed'.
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

        job_cfg = dict(job.get("config") or {})
        cfg_changed = False
        if payload:
            if payload.remove_hardsubs is not None:
                job_cfg["remove_hardsubs"] = bool(payload.remove_hardsubs)
                cfg_changed = True
            if payload.enable_dubbing is not None:
                job_cfg["enable_dubbing"] = bool(payload.enable_dubbing)
                cfg_changed = True
            if payload.tts_model is not None:
                job_cfg["tts_model"] = payload.tts_model.strip()
                cfg_changed = True
            if payload.dubbing_audio_mode is not None:
                dam = payload.dubbing_audio_mode.strip().lower()
                if dam not in ("dual", "replace", "export_only"):
                    dam = "dual"
                job_cfg["dubbing_audio_mode"] = dam
                cfg_changed = True
            if payload.dubbing_mix is not None:
                merged_mix = {**(job_cfg.get("dubbing_mix") or {}), **payload.dubbing_mix}
                job_cfg["dubbing_mix"] = merged_mix
                for mix_key in (
                    "dialogue_gain_db",
                    "bgm_gain_db",
                    "sfx_gain_db",
                    "ducking_db",
                    "ducking_attack_ms",
                    "ducking_release_ms",
                    "loudness_target_lufs",
                ):
                    if mix_key in merged_mix:
                        job_cfg[mix_key] = merged_mix[mix_key]
                cfg_changed = True
        if cfg_changed:
            _update_job_config(job_id, job_cfg)
            job["config"] = job_cfg

        exported = _sync_working_and_exports(
            job,
            paths,
            segs,
            max_chars=max_chars,
            hardsub_mode=req_mode,
            hardsub_style=req_style,
        )

        eff_dubbing = bool(job_cfg.get("enable_dubbing", False))
        eff_dub_audio_mode = str(job_cfg.get("dubbing_audio_mode", "dual")).lower()
        has_video = bool(job.get("metadata", {}).get("has_video", True))
        needs_render = has_video and (req_mode != "none" or (eff_dubbing and eff_dub_audio_mode != "export_only"))
        next_status = "rendering_hardsub" if needs_render else "completed"

        updated_job = db.approve_job_review(
            job_id,
            next_status=next_status,
            hardsub_mode=req_mode,
            hardsub_style=req_style,
            remove_watermark=payload.remove_watermark if payload else None,
        )
        db.add_log(
            job_id,
            f"Human review approved (mode={req_mode}, dubbing={eff_dubbing}). Regenerated final SRT/VTT/ASS exports. "
            f"{'Queued for FFmpeg rendering.' if needs_render else 'Job marked completed.'}",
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
            "dubbing_mix": (paths.dubbed_audio_wav, f"{stem}.dubbed_mix.wav", "audio/wav"),
        }
        if fmt not in file_map:
            raise HTTPException(status_code=400, detail=f"Unknown export format '{fmt}'. Valid: {sorted(file_map)}")
        target, download_name, media_type = file_map[fmt]
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Export '{fmt}' is not generated yet for this job.")
        return FileResponse(path=str(target), filename=download_name, media_type=media_type)

    # ------------------------------------------------------------------
    # Diarization, Episode Speakers & Character Registry CRUD
    # ------------------------------------------------------------------

    @app.get("/api/jobs/{job_id}/diarization")
    def get_job_diarization(job_id: str) -> dict[str, Any]:
        if not db.get_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        default_diar: dict[str, Any] = {
            "enabled": False,
            "speaker_ids": [],
            "turns": [],
            "overlaps": [],
            "speaker_changes": [],
            "speaker_stats": {},
        }
        diarization = read_json(paths.diarization_file) if paths.diarization_file.exists() else default_diar
        return {
            "job_id": job_id,
            "diarization": diarization,
            "episode_speakers": db.list_episode_speakers(job_id),
            "characters": db.list_characters(),
        }

    @app.post("/api/jobs/{job_id}/speakers/assign")
    def assign_episode_speaker(job_id: str, payload: SpeakerAssignPayload) -> dict[str, Any]:
        if not db.get_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        speaker_id = payload.speaker_id.strip()
        if not speaker_id:
            raise HTTPException(status_code=400, detail="speaker_id must be non-empty.")

        char_id = (payload.character_id or "").strip() or None
        create_name = (payload.create_display_name or "").strip() or None

        if char_id is None and create_name is not None:
            created = db.create_character(display_name=create_name)
            char_id = created["id"]

        if char_id is not None:
            if not db.get_character(char_id):
                raise HTTPException(status_code=404, detail=f"Character '{char_id}' not found.")
            svc = CharacterRegistryService(db, characters_dir=cfg.resolved_characters_dir())
            result = svc.assign_speaker_to_character(
                job_id,
                speaker_id,
                char_id,
                add_reference=bool(payload.add_reference),
            )
            segments_updated = int(result.get("updated_segments", 0))
        else:
            db.upsert_episode_speaker(
                job_id=job_id,
                speaker_id=speaker_id,
                character_id=None,
                match_confidence=None,
                match_status="unassigned",
            )
            segs = db.get_job_segments(job_id)
            segments_updated = 0
            if segs:
                updated_segs: list[dict[str, Any]] = []
                changed = False
                for s in segs:
                    row = dict(s)
                    if str(row.get("speaker") or "").strip() == speaker_id:
                        if row.get("character_id") is not None or row.get("speaker_confidence") is not None:
                            changed = True
                        row["character_id"] = None
                        row["speaker_confidence"] = None
                        segments_updated += 1
                    updated_segs.append(row)
                if changed:
                    db.replace_job_segments(job_id, updated_segs)

        return {
            "episode_speakers": db.list_episode_speakers(job_id),
            "characters": db.list_characters(),
            "segments_updated": segments_updated,
        }

    @app.get("/api/jobs/{job_id}/speakers/{speaker_id}/reference-audio")
    def stream_episode_speaker_reference_audio(
        job_id: str,
        speaker_id: str,
        request: Request,
    ) -> StreamingResponse:
        if not db.get_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        ep_speakers = db.list_episode_speakers(job_id)
        target = next((s for s in ep_speakers if s.get("speaker_id") == speaker_id), None)
        if not target or not target.get("reference_audio_path"):
            raise HTTPException(status_code=404, detail=f"Reference audio not found for speaker '{speaker_id}'.")
        audio_path = Path(str(target["reference_audio_path"]))
        if not audio_path.exists() or not audio_path.is_file():
            raise HTTPException(status_code=404, detail="Speaker reference audio file missing on disk.")
        return _range_file_response(audio_path, request, media_type="audio/wav")

    @app.get("/api/characters")
    def list_characters_and_duplicates() -> dict[str, Any]:
        svc = CharacterRegistryService(db, characters_dir=cfg.resolved_characters_dir())
        duplicates = svc.find_duplicate_characters()
        return {
            "characters": db.list_characters(),
            "duplicates": duplicates,
        }

    @app.post("/api/characters")
    def create_character(payload: CharacterCreatePayload) -> dict[str, Any]:
        created = db.create_character(
            display_name=payload.display_name,
            speaking_style=payload.speaking_style,
            language=payload.language,
            notes=payload.notes,
        )
        return {"character": created}

    @app.post("/api/characters/merge")
    def merge_characters(payload: CharacterMergePayload) -> dict[str, Any]:
        merged = db.merge_characters(payload.source_character_id, payload.target_character_id)
        if not merged:
            raise HTTPException(status_code=404, detail="Source or target character not found.")
        return {"character": merged}

    @app.patch("/api/characters/{character_id}")
    def update_character(character_id: str, payload: CharacterUpdatePayload) -> dict[str, Any]:
        if not db.get_character(character_id):
            raise HTTPException(status_code=404, detail="Character not found.")
        updated = db.update_character(
            character_id,
            display_name=payload.display_name,
            speaking_style=payload.speaking_style,
            language=payload.language,
            notes=payload.notes,
        )
        return {"character": updated}

    @app.delete("/api/characters/{character_id}")
    def delete_character(character_id: str) -> dict[str, Any]:
        if not db.delete_character(character_id):
            raise HTTPException(status_code=404, detail="Character not found.")
        shutil.rmtree(cfg.resolved_characters_dir() / character_id, ignore_errors=True)
        return {"deleted": True}

    @app.put("/api/characters/{character_id}/voice-profile")
    def upsert_character_voice_profile(
        character_id: str,
        payload: VoiceProfileUpsertPayload,
    ) -> dict[str, Any]:
        if not db.get_character(character_id):
            raise HTTPException(status_code=404, detail="Character not found.")
        vp = db.upsert_voice_profile(
            character_id=character_id,
            tts_model=payload.tts_model,
            reference_id=payload.reference_id,
            reference_audio_path=payload.reference_audio_path,
            language=payload.language,
            config=payload.config,
            notes=payload.notes,
        )
        return {"voice_profile": vp}

    @app.get("/api/characters/references/{ref_id}/audio")
    def stream_character_reference_audio(ref_id: str, request: Request) -> StreamingResponse:
        ref = db.get_character_reference(ref_id)
        if not ref or not ref.get("audio_path"):
            raise HTTPException(status_code=404, detail="Character reference not found.")
        audio_path = Path(str(ref["audio_path"]))
        if not audio_path.exists() or not audio_path.is_file():
            raise HTTPException(status_code=404, detail="Character reference audio file missing on disk.")
        return _range_file_response(audio_path, request, media_type="audio/wav")

    # ------------------------------------------------------------------
    # Dubbing Controls, Segment Preview & Remix
    # ------------------------------------------------------------------

    @app.get("/api/jobs/{job_id}/dubbing/manifest")
    def get_dubbing_manifest(job_id: str) -> dict[str, Any]:
        if not db.get_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        manifest = read_json(paths.dubbing_manifest_file) if paths.dubbing_manifest_file.exists() else None
        return {
            "job_id": job_id,
            "dubbed_audio_ready": paths.dubbed_audio_wav.exists(),
            "manifest": manifest,
        }

    @app.get("/api/jobs/{job_id}/dubbing/audio")
    def stream_dubbing_audio(job_id: str, request: Request) -> StreamingResponse:
        if not db.get_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        if not paths.dubbed_audio_wav.exists():
            raise HTTPException(status_code=404, detail="Dubbed mix audio is not ready yet.")
        return _range_file_response(paths.dubbed_audio_wav, request, media_type="audio/wav")

    @app.get("/api/jobs/{job_id}/segments/{seq_index}/dub-audio")
    def stream_segment_dub_audio(job_id: str, seq_index: int, request: Request) -> StreamingResponse:
        if not db.get_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        segs = db.get_job_segments(job_id)
        seg = next((s for s in segs if s.get("seq_index") == seq_index), None)
        if not seg or not seg.get("dub_audio_path"):
            raise HTTPException(status_code=404, detail="Segment dub audio not found.")
        dub_path = Path(str(seg["dub_audio_path"]))
        if not dub_path.exists() or not dub_path.is_file():
            raise HTTPException(status_code=404, detail="Segment dub audio file missing on disk.")
        return _range_file_response(dub_path, request, media_type="audio/wav")

    @app.post("/api/jobs/{job_id}/segments/{seq_index}/regenerate-dub")
    def regenerate_segment_dub(
        job_id: str,
        seq_index: int,
        payload: RegenerateDubPayload | None = None,
    ) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        segs = db.get_job_segments(job_id)
        seg = next((s for s in segs if s.get("seq_index") == seq_index), None)
        if not seg:
            raise HTTPException(status_code=404, detail=f"Segment {seq_index} not found.")

        req_payload = payload or RegenerateDubPayload()
        job_cfg = job.get("config") or {}
        target_lang = str(job_cfg.get("target_language", "id"))
        tts_model_key = str(req_payload.tts_model or job_cfg.get("tts_model") or cfg.default_tts_model)

        mm = app.state.model_catalog_mm
        if not mm.has_model(tts_model_key):
            raise HTTPException(status_code=400, detail=f"Unknown TTS model '{tts_model_key}'.")

        text = str(
            req_payload.text if req_payload.text is not None else (seg.get("id_text") or seg.get("zh_text") or "")
        ).strip()
        if not text:
            raise HTTPException(status_code=400, detail="Segment text is empty; cannot synthesize dub preview.")

        emo_meta = seg.get("emotion_meta") if isinstance(seg.get("emotion_meta"), dict) else {}
        emotion = str(
            req_payload.emotion
            if req_payload.emotion is not None
            else (seg.get("emotion") or emo_meta.get("emotion") or "neutral")
        ).strip() or "neutral"
        raw_intensity = req_payload.intensity if req_payload.intensity is not None else emo_meta.get("intensity", 0.5)
        intensity = max(0.0, min(1.0, float(raw_intensity)))
        delivery = str(
            req_payload.delivery
            if req_payload.delivery is not None
            else (emo_meta.get("delivery") or "normal speech")
        ).strip() or "normal speech"

        speaker_id = str(seg.get("speaker") or "").strip() or None
        ep_speakers = {s["speaker_id"]: s for s in db.list_episode_speakers(job_id)}
        character_id: str | None = seg.get("character_id")
        if not character_id and speaker_id and speaker_id in ep_speakers:
            character_id = ep_speakers[speaker_id].get("character_id")

        ref_path: str | None = (req_payload.reference_audio_path or "").strip() or None
        ref_text: str | None = None
        extra: dict[str, Any] = {}

        if character_id:
            char_row = db.get_character(character_id)
            if char_row:
                refs = char_row.get("references") or []
                refs_by_id = {r["id"]: r for r in refs}
                vps = sorted(
                    char_row.get("voice_profiles") or [],
                    key=lambda v: (
                        1 if v.get("tts_model") == tts_model_key else 0,
                        1 if v.get("language") == target_lang else 0,
                    ),
                    reverse=True,
                )
                for vp in vps:
                    if not ref_path:
                        vp_path = vp.get("reference_audio_path")
                        if vp_path and Path(vp_path).exists():
                            ref_path = str(vp_path)
                        elif vp.get("reference_id") and vp["reference_id"] in refs_by_id:
                            cand = refs_by_id[vp["reference_id"]]
                            if cand.get("audio_path") and Path(cand["audio_path"]).exists():
                                ref_path = str(cand["audio_path"])
                                ref_text = cand.get("transcript") or None
                    if vp.get("config"):
                        extra.update(vp["config"])
                    if ref_path:
                        break
                if not ref_path:
                    for r in refs:
                        p = r.get("audio_path")
                        if p and Path(p).exists():
                            ref_path = str(p)
                            ref_text = r.get("transcript") or None
                            break

        if not ref_path and speaker_id and speaker_id in ep_speakers:
            ep_ref = ep_speakers[speaker_id].get("reference_audio_path")
            if ep_ref and Path(ep_ref).exists():
                ref_path = str(ep_ref)

        preview_path = paths.dubbing_dir / "clips" / f"seg_{seq_index:04d}_preview.wav"
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        tts_cfg = {
            "language": target_lang,
            **(job_cfg.get("tts_config") or {}),
        }
        tts_req = TTSRequest(
            text=text,
            language=target_lang,
            speaker_id=speaker_id,
            character_id=character_id,
            reference_audio_path=ref_path,
            reference_text=ref_text,
            emotion=emotion,
            intensity=intensity,
            delivery=delivery,
            speed=float(req_payload.speed),
            extra=extra,
        )

        with mm.acquire(tts_model_key, stage_name="dubbing:preview", config=tts_cfg) as tts:
            tts_res = tts.synthesize(tts_req, preview_path)

        with db.connect() as conn:
            conn.execute(
                "UPDATE segments SET dub_audio_path = ? WHERE job_id = ? AND seq_index = ?",
                (str(preview_path), job_id, seq_index),
            )

        serialized = _serialize_hitl_segments(job, paths)
        seg_out = next(
            (s for s in serialized["segments"] if s["seq_index"] == seq_index),
            serialized["segments"][0],
        )
        return {
            "segment": seg_out,
            "dub_audio_url": f"/api/jobs/{job_id}/segments/{seq_index}/dub-audio",
            "duration_sec": tts_res.duration_sec,
            "sample_rate": tts_res.sample_rate,
            "rtf": tts_res.rtf,
            "limitations": list(tts_res.limitations or []),
        }

    @app.post("/api/jobs/{job_id}/dubbing/remix")
    def remix_dubbed_audio(job_id: str, payload: DubbingRemixPayload) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        paths = JobPaths(cfg.resolved_storage_dir(), job_id)
        paths.ensure_dirs()

        job_cfg = dict(job.get("config") or {})
        existing_mix = dict(job_cfg.get("dubbing_mix") or {})
        updates = payload.model_dump(exclude_unset=True)
        mix_cfg = {
            "dialogue_gain_db": float(existing_mix.get("dialogue_gain_db", job_cfg.get("dialogue_gain_db", DEFAULT_DIALOGUE_GAIN_DB))),
            "bgm_gain_db": float(existing_mix.get("bgm_gain_db", job_cfg.get("bgm_gain_db", DEFAULT_BGM_GAIN_DB))),
            "sfx_gain_db": float(existing_mix.get("sfx_gain_db", job_cfg.get("sfx_gain_db", DEFAULT_SFX_GAIN_DB))),
            "ducking_db": float(existing_mix.get("ducking_db", job_cfg.get("ducking_db", DEFAULT_DUCKING_DB))),
            "ducking_attack_ms": float(existing_mix.get("ducking_attack_ms", job_cfg.get("ducking_attack_ms", DEFAULT_DUCKING_ATTACK_MS))),
            "ducking_release_ms": float(existing_mix.get("ducking_release_ms", job_cfg.get("ducking_release_ms", DEFAULT_DUCKING_RELEASE_MS))),
            "loudness_target_lufs": existing_mix.get("loudness_target_lufs", job_cfg.get("loudness_target_lufs")),
        }
        for k, v in updates.items():
            mix_cfg[k] = v

        job_cfg["dubbing_mix"] = mix_cfg
        for k, v in mix_cfg.items():
            job_cfg[k] = v
        _update_job_config(job_id, job_cfg)

        manifest = read_json(paths.dubbing_manifest_file) if paths.dubbing_manifest_file.exists() else None
        if paths.dubbed_dialogue_wav.exists():
            dialogue_samples, dialogue_sr = sf.read(str(paths.dubbed_dialogue_wav), dtype="float32", always_2d=False)
            target_sr = int(job_cfg.get("dubbing_sample_rate", DEFAULT_SAMPLE_RATE))
            mixed_audio, mix_sr, mix_metrics = mix_dubbed_soundtrack(
                dialogue_samples,
                int(dialogue_sr),
                tiger_music_path=paths.tiger_music_44k,
                tiger_sfx_path=paths.tiger_sfx_44k,
                separated_music_path=paths.separated_music_16k,
                original_audio_44k_path=paths.original_audio_44k,
                original_audio_16k_path=paths.original_audio_16k,
                target_sample_rate=target_sr,
                dialogue_gain_db=float(mix_cfg["dialogue_gain_db"]),
                bgm_gain_db=float(mix_cfg["bgm_gain_db"]),
                sfx_gain_db=float(mix_cfg["sfx_gain_db"]),
                ducking_db=float(mix_cfg["ducking_db"]),
                ducking_attack_ms=float(mix_cfg["ducking_attack_ms"]),
                ducking_release_ms=float(mix_cfg["ducking_release_ms"]),
                loudness_target_lufs=mix_cfg["loudness_target_lufs"],
                ffmpeg_bin=cfg.resolved_ffmpeg(),
            )
            _write_wav_atomic(paths.dubbed_audio_wav, mixed_audio, mix_sr)

            if manifest is None:
                manifest = {
                    "job_id": job_id,
                    "tts_model": str(job_cfg.get("tts_model") or cfg.default_tts_model),
                    "target_language": str(job_cfg.get("target_language", "id")),
                    "clips": [],
                }
            manifest.update(
                {
                    "clipping_samples": mix_metrics["clipping_samples"],
                    "peak_dbfs": mix_metrics["peak_dbfs"],
                    "integrated_lufs": mix_metrics["integrated_lufs"],
                    "source_lufs": mix_metrics["source_lufs"],
                    "bgm_preserved": mix_metrics["bgm_preserved"],
                    "bgm_source": mix_metrics["bgm_source"],
                    "sfx_preserved": mix_metrics["sfx_preserved"],
                    "sfx_source": mix_metrics["sfx_source"],
                    "dubbed_dialogue_wav": str(paths.dubbed_dialogue_wav),
                    "dubbed_audio_wav": str(paths.dubbed_audio_wav),
                    "mix_config": {
                        "dialogue_gain_db": mix_metrics["dialogue_gain_db"],
                        "bgm_gain_db": mix_metrics["bgm_gain_db"],
                        "sfx_gain_db": mix_metrics["sfx_gain_db"],
                        "ducking_db": mix_metrics["ducking_db"],
                        "ducking_attack_ms": mix_metrics["ducking_attack_ms"],
                        "ducking_release_ms": mix_metrics["ducking_release_ms"],
                        "loudness_target_lufs": mix_metrics["loudness_target_lufs"],
                    },
                }
            )
            write_json_atomic(paths.dubbing_manifest_file, manifest)

        return {
            "job_id": job_id,
            "dubbed_audio_ready": paths.dubbed_audio_wav.exists(),
            "mix_config": mix_cfg,
            "manifest": manifest,
        }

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
    # Social Publishing (Instagram, Facebook Pages, X)
    # ------------------------------------------------------------------

    def _public_publish_account(acc: dict[str, Any]) -> dict[str, Any]:
        return {
            **acc,
            "credentials": mask_credentials(acc.get("credentials") or {}),
        }

    @app.get("/api/publish/accounts")
    def list_publish_accounts() -> dict[str, Any]:
        return {"accounts": [_public_publish_account(a) for a in db.list_publish_accounts()]}

    @app.post("/api/publish/accounts")
    def upsert_publish_account(payload: PublishAccountUpsert) -> dict[str, Any]:
        saved = db.upsert_publish_account(
            account_id=payload.id,
            platform=payload.platform,
            label=payload.label,
            credentials=payload.credentials,
            enabled=payload.enabled,
        )
        return {"account": _public_publish_account(saved)}

    @app.delete("/api/publish/accounts/{account_id}")
    def delete_publish_account(account_id: str) -> dict[str, Any]:
        if not db.delete_publish_account(account_id):
            raise HTTPException(status_code=404, detail="Publish account not found.")
        return {"deleted": True, "account_id": account_id}

    @app.post("/api/publish/accounts/{account_id}/test")
    async def test_publish_account(account_id: str) -> dict[str, Any]:
        try:
            updated, res = await run_in_threadpool(test_account_connection, db, account_id)
        except PublishError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "ok": res.ok,
            "message": res.message,
            "account_handle": res.account_handle,
            "account": _public_publish_account(updated),
        }

    @app.post("/api/jobs/{job_id}/publish")
    def publish_job(job_id: str, payload: JobPublishPayload) -> dict[str, Any]:
        try:
            records = start_publish_job_async(
                settings=cfg,
                db=db,
                job_id=job_id,
                account_ids=payload.account_ids,
                caption=payload.caption,
                title=payload.title,
                fb_format=payload.fb_format,
                auto_split=payload.auto_split,
                reel_vertical_pad=payload.reel_vertical_pad,
                vertical_top_text=payload.vertical_top_text,
                vertical_bottom_text=payload.vertical_bottom_text,
            )
        except PublishError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"records": records}

    @app.get("/api/jobs/{job_id}/publish-history")
    def get_job_publish_history(job_id: str) -> dict[str, Any]:
        if not db.get_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        return {"history": db.list_publish_history(job_id)}

    # ------------------------------------------------------------------
    # Mobile Companion App OTA Self-Update
    # ------------------------------------------------------------------

    _apk_hash_cache: dict[str, Any] = {"key": None, "sha256": None}

    def _resolve_mobile_release() -> dict[str, Any]:
        import hashlib

        repo_root = Path(__file__).resolve().parents[2]
        pubspec_path = repo_root / "mobile" / "pubspec.yaml"
        changelog_path = repo_root / "mobile" / "CHANGELOG_MOBILE.txt"

        version_name = "1.0.0"
        build_number = 1
        if pubspec_path.exists():
            try:
                content = pubspec_path.read_text(encoding="utf-8", errors="ignore")
                m = re.search(r"^\s*version:\s*([0-9]+\.[0-9]+\.[0-9]+)(?:\+([0-9]+))?", content, re.MULTILINE)
                if m:
                    version_name = m.group(1)
                    build_number = int(m.group(2)) if m.group(2) else 1
            except Exception:
                pass

        changelog = ""
        if changelog_path.exists():
            try:
                changelog = changelog_path.read_text(encoding="utf-8", errors="ignore").strip()
            except Exception:
                changelog = ""

        candidates = [
            cfg.resolved_storage_dir() / "mobile" / "pipe-latest.apk",
            repo_root / "mobile" / "build" / "app" / "outputs" / "flutter-apk" / "app-release.apk",
        ]
        existing = [p for p in candidates if p.exists() and p.is_file() and p.stat().st_size > 0]
        apk_path: Path | None = max(existing, key=lambda p: p.stat().st_mtime_ns) if existing else None

        apk_size = 0
        updated_at: str | None = None
        sha256_hex: str | None = None
        if apk_path is not None:
            st = apk_path.stat()
            apk_size = int(st.st_size)
            updated_at = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
            cache_key = (str(apk_path), st.st_mtime_ns, st.st_size)
            if _apk_hash_cache["key"] == cache_key and _apk_hash_cache["sha256"]:
                sha256_hex = _apk_hash_cache["sha256"]
            else:
                h = hashlib.sha256()
                with apk_path.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                        h.update(chunk)
                sha256_hex = h.hexdigest()
                _apk_hash_cache["key"] = cache_key
                _apk_hash_cache["sha256"] = sha256_hex

        return {
            "version": version_name,
            "build_number": build_number,
            "apk_available": apk_path is not None,
            "apk_path": apk_path,
            "apk_size_bytes": apk_size,
            "sha256": sha256_hex,
            "updated_at": updated_at,
            "changelog": changelog,
            "download_url": "/api/mobile/apk",
        }

    @app.get("/api/mobile/version")
    def get_mobile_version() -> dict[str, Any]:
        info = _resolve_mobile_release()
        return {k: v for k, v in info.items() if k != "apk_path"}

    @app.get("/api/mobile/apk")
    def download_mobile_apk() -> FileResponse:
        info = _resolve_mobile_release()
        apk_path = info["apk_path"]
        if apk_path is None or not Path(apk_path).exists():
            raise HTTPException(
                status_code=404,
                detail="No mobile release APK found on server. Build mobile/app-release.apk first.",
            )
        filename = f"pipe-v{info['version']}-b{info['build_number']}.apk"
        return FileResponse(
            path=str(apk_path),
            media_type="application/vnd.android.package-archive",
            filename=filename,
            headers={"Cache-Control": "no-store"},
        )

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
