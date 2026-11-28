"""Modular sequential pipeline orchestrator with checkpointing, resume, and failure isolation."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

from app.config import Settings
from app.core.exceptions import JobCancelledError, PipelineError
from app.core.hardware import HardwareMonitor
from app.core.model_manager import ModelManager
from app.db.database import Database
from app.pipeline.base import JobPaths, PipelineStage, StageContext, StageResult
from app.pipeline.stages.alignment import ForcedAlignmentStage
from app.pipeline.stages.asr import ASRStage
from app.pipeline.stages.audio_extraction import AudioExtractionStage, AudioPreprocessingStage
from app.pipeline.stages.diarization import DiarizationStage
from app.pipeline.stages.download import DownloadStage
from app.pipeline.stages.dubbing import DubbingStage
from app.pipeline.stages.hardsub import HardsubRenderStage
from app.pipeline.stages.source_separation import SourceSeparationStage
from app.pipeline.stages.subtitle import ExportStage, SubtitleGenerationStage
from app.pipeline.stages.translation import TranslationStage
from app.pipeline.stages.vad import VADStage

logger = logging.getLogger(__name__)


def default_pipeline_stages() -> list[PipelineStage]:
    return [
        DownloadStage(),
        AudioExtractionStage(),
        AudioPreprocessingStage(),
        VADStage(),
        SourceSeparationStage(),
        ASRStage(),
        DiarizationStage(),
        ForcedAlignmentStage(),
        TranslationStage(),
        SubtitleGenerationStage(),
        ExportStage(),
        DubbingStage(),
        HardsubRenderStage(),
    ]


GPU_ISOLATED_STAGES: frozenset[str] = frozenset(
    {"source_separation", "asr", "diarization", "alignment", "translation", "dubbing"}
)


def _kill_process_tree(pid: int, timeout: float = 4.0) -> None:
    """Recursively terminate & force-kill a subprocess and ALL descendants (Windows venv stub + llama-server)."""
    try:
        import psutil

        parent = psutil.Process(pid)
        targets = [*parent.children(recursive=True), parent]
        for p in targets:
            try:
                p.terminate()
            except psutil.Error:
                pass
        _, alive = psutil.wait_procs(targets, timeout=timeout)
        for p in alive:
            try:
                p.kill()
            except psutil.Error:
                pass
        psutil.wait_procs(alive, timeout=2.0)
    except Exception:
        pass


class PipelineOrchestrator:
    """
    Executes modular pipeline stages sequentially for a single job.

    - When `isolate_gpu_stages=True` (default in the live Worker), each GPU stage runs in a
      fresh spawned child Python process (`app.pipeline.stage_runner`) so the OS / CUDA driver
      reclaims 100.0% of VRAM on stage exit (eliminating PyTorch caching-allocator stalls).
    - Skips stages already marked 'completed' whose output artifact still exists on disk (resume safety).
    - Never destroys previously completed outputs when a downstream stage fails.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        hardware: HardwareMonitor,
        model_manager: ModelManager,
        stages: Sequence[PipelineStage] | None = None,
        isolate_gpu_stages: bool = False,
    ):
        self.settings = settings
        self.db = db
        self.hardware = hardware
        self.model_manager = model_manager
        self.stages: list[PipelineStage] = list(stages) if stages is not None else default_pipeline_stages()
        self.isolate_gpu_stages = isolate_gpu_stages

    def _run_stage_isolated(self, ctx: StageContext, stage_name: str) -> StageResult:
        """Spawn a clean Python process for a single GPU stage and wait with cancel polling."""
        backend_root = Path(__file__).resolve().parents[2]
        result_file = ctx.paths.stages_dir / f".stage_result_{stage_name}.json"
        result_file.unlink(missing_ok=True)

        proc = subprocess.Popen(
            [sys.executable, "-m", "app.pipeline.stage_runner", "--job-id", ctx.job_id, "--stage", stage_name],
            cwd=str(backend_root),
        )
        try:
            while proc.poll() is None:
                if ctx.db.is_cancel_requested(ctx.job_id):
                    _kill_process_tree(proc.pid)
                    ctx.db.update_job(ctx.job_id, active_model=None)
                    ctx.db.set_runtime_state(
                        "model_status",
                        {
                            "state": "idle",
                            "active_model_key": None,
                            "active_model_name": None,
                            "active_stage": None,
                            "device": None,
                        },
                    )
                    raise JobCancelledError(f"Job {ctx.job_id} was cancelled.")
                time.sleep(0.5)

            rc = proc.returncode
            data = json.loads(result_file.read_text(encoding="utf-8")) if result_file.exists() else {}
            result_file.unlink(missing_ok=True)

            if rc != 0 or not data.get("ok"):
                err_type = data.get("error_type", "")
                err_msg = data.get("error") or f"Isolated GPU stage '{stage_name}' exited with code {rc}."
                if err_type == "JobCancelledError":
                    raise JobCancelledError(err_msg)
                raise PipelineError(err_msg)

            out_p = Path(data["output_path"]) if data.get("output_path") else None
            return StageResult(
                status=str(data.get("status", "completed")),
                output_path=out_p,
                model_used=data.get("model_used"),
                metrics=data.get("metrics") or {},
            )
        finally:
            if proc.poll() is None:
                _kill_process_tree(proc.pid)

    def run_job(self, job_id: str) -> None:
        job = self.db.get_job(job_id)
        if not job:
            raise PipelineError(f"Job '{job_id}' not found.")

        paths = JobPaths(self.settings.resolved_storage_dir(), job_id)
        paths.ensure_dirs()
        log_file = paths.logs_dir / "job.log"

        def write_log(stage: str, level: str, message: str) -> None:
            entry = self.db.add_log(job_id, message, stage_name=stage, level=level)
            line = f"[{entry['created_at']}] [{level}] [{stage}] {message}\n"
            try:
                with log_file.open("a", encoding="utf-8") as fh:
                    fh.write(line)
            except Exception:
                pass
            logger.log(getattr(logging, level.upper(), logging.INFO), "[job=%s][%s] %s", job_id, stage, message)

        ctx = StageContext(
            job_id=job_id,
            config=job["config"],
            paths=paths,
            settings=self.settings,
            db=self.db,
            hardware=self.hardware,
            model_manager=self.model_manager,
            log_fn=write_log,
        )

        total_stages = len(self.stages)
        existing_stages = {s["stage_name"]: s for s in job.get("stages", [])}

        write_log("orchestrator", "INFO", f"Starting pipeline for '{job['filename']}' ({total_stages} stages).")

        try:
            for idx, stage in enumerate(self.stages):
                ctx.check_cancelled()
                prev_state = existing_stages.get(stage.name, {})

                # Resume optimization: avoid repeating completed stages if artifact still exists
                if prev_state.get("status") == "completed":
                    out_p = prev_state.get("output_path")
                    if not out_p or Path(out_p).exists():
                        write_log(stage.name, "INFO", f"Stage '{stage.name}' already completed on disk; skipping on resume.")
                        self.db.update_job(
                            job_id,
                            current_stage=stage.name,
                            progress_pct=((idx + 1) / total_stages) * 100.0,
                        )
                        continue

                if stage.should_skip(ctx):
                    self.db.update_stage(job_id, stage.name, status="skipped")
                    write_log(stage.name, "INFO", f"Stage '{stage.name}' skipped by configuration.")
                    self.db.update_job(
                        job_id,
                        current_stage=stage.name,
                        progress_pct=((idx + 1) / total_stages) * 100.0,
                    )
                    continue

                self.db.update_job(
                    job_id,
                    current_stage=stage.name,
                    progress_pct=(idx / total_stages) * 100.0,
                )
                self.db.update_stage(job_id, stage.name, status="running")

                try:
                    if self.isolate_gpu_stages and stage.name in GPU_ISOLATED_STAGES:
                        result = self._run_stage_isolated(ctx, stage.name)
                    else:
                        result = stage.run(ctx)
                except JobCancelledError:
                    self.db.update_stage(job_id, stage.name, status="failed", error_message="Cancelled by user.")
                    raise
                except Exception as exc:
                    err_msg = str(exc)
                    write_log(stage.name, "ERROR", f"Stage '{stage.name}' failed: {err_msg}")
                    self.db.update_stage(job_id, stage.name, status="failed", error_message=err_msg)
                    raise

                self.db.update_stage(
                    job_id,
                    stage.name,
                    status=result.status,
                    model_used=result.model_used,
                    output_path=str(result.output_path) if result.output_path else None,
                    metrics=result.metrics,
                )
                self.db.update_job(
                    job_id,
                    current_stage=stage.name,
                    progress_pct=((idx + 1) / total_stages) * 100.0,
                )

                # Human-in-the-Loop (HITL) pause right after draft export (VRAM already released)
                if stage.name == "export":
                    fresh_job = self.db.get_job(job_id) or job
                    require_review = bool(
                        fresh_job.get("require_human_review", ctx.config.get("require_human_review", True))
                    )
                    review_approved = bool(fresh_job.get("review_approved", False))
                    if require_review and not review_approved:
                        self.model_manager.unload_active()
                        self.db.update_job(
                            job_id,
                            status="awaiting_review",
                            current_stage="awaiting_review",
                            progress_pct=90.0,
                            active_model=None,
                            error_message=None,
                        )
                        write_log(
                            "orchestrator",
                            "INFO",
                            "Paused for Human-in-the-Loop (HITL) review. Review/edit Indonesian subtitles and click Approve & Render Final.",
                        )
                        return

            self.db.update_job(
                job_id,
                status="completed",
                progress_pct=100.0,
                active_model=None,
                error_message=None,
                completed=True,
            )
            write_log("orchestrator", "INFO", "Pipeline completed successfully.")

            # Optional auto-publish hook when accounts are selected in job config
            auto_ids = ctx.config.get("auto_publish_account_ids")
            if isinstance(auto_ids, list) and auto_ids:
                try:
                    from app.adapters.publishers.service import start_publish_job_async

                    fresh_meta = (self.db.get_job(job_id) or job).get("metadata") or {}
                    default_title = str(fresh_meta.get("translated_title") or "").strip() or Path(job["filename"]).stem
                    raw_caption = str(ctx.config.get("auto_publish_caption") or "").strip()
                    caption_suffix = str(ctx.config.get("auto_publish_caption_suffix") or "").strip()
                    if raw_caption:
                        clean_caption = raw_caption.replace("{title}", default_title) if "{title}" in raw_caption else raw_caption
                    elif caption_suffix:
                        clean_caption = f"{default_title}\n\n{caption_suffix}"
                    else:
                        clean_caption = default_title
                    fb_fmt = str(ctx.config.get("auto_publish_fb_format") or "auto")
                    start_publish_job_async(
                        settings=self.settings,
                        db=self.db,
                        job_id=job_id,
                        account_ids=[str(x) for x in auto_ids],
                        caption=clean_caption,
                        title=default_title,
                        fb_format=fb_fmt,
                        auto_split=bool(ctx.config.get("auto_publish_auto_split", True)),
                        reel_vertical_pad=bool(ctx.config.get("auto_publish_reel_vertical_pad", True)),
                    )
                    write_log(
                        "publish",
                        "INFO",
                        f"Auto-publish triggered for {len(auto_ids)} connected account(s).",
                    )
                except Exception as pub_exc:
                    write_log("publish", "ERROR", f"Auto-publish could not start: {pub_exc}")

        except JobCancelledError as exc:
            write_log("orchestrator", "WARNING", str(exc))
            self.db.update_job(
                job_id,
                status="cancelled",
                active_model=None,
                error_message=str(exc),
            )
        except Exception as exc:
            self.db.update_job(
                job_id,
                status="failed",
                active_model=None,
                error_message=str(exc),
            )
        finally:
            # Defensive guarantee: ensure GPU VRAM is always released after any job exits
            self.model_manager.unload_active()
