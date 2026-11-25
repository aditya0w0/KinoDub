"""
Isolated GPU Stage Runner Subprocess.

Executes a single pipeline stage in a dedicated child Python process so that
when the stage finishes and exits, the OS / NVIDIA CUDA driver reclaims 100.0%
of PyTorch CUDA contexts, cuBLAS workspaces, and caching-allocator segments
(eliminating any multi-GB residual VRAM hold between stages).

Usage (invoked automatically by PipelineOrchestrator when isolate_gpu_stages=True):
    python -m app.pipeline.stage_runner --job-id <id> --stage <stage_name>
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from app.adapters.registry import build_model_manager
from app.config import get_settings
from app.core.hardware import HardwareMonitor
from app.core.model_manager import ModelStatus
from app.db.database import Database
from app.pipeline.base import JobPaths, StageContext
from app.pipeline.orchestrator import default_pipeline_stages

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [stage_runner] %(name)s: %(message)s",
)
logger = logging.getLogger("app.pipeline.stage_runner")


def run_isolated_stage(job_id: str, stage_name: str) -> int:
    settings = get_settings()
    db = Database(settings.resolved_db_path())
    job = db.get_job(job_id)
    if not job:
        print(json.dumps({"ok": False, "error": f"Job '{job_id}' not found."}), flush=True)
        return 1

    stage_map = {s.name: s for s in default_pipeline_stages()}
    stage = stage_map.get(stage_name)
    if stage is None:
        print(json.dumps({"ok": False, "error": f"Unknown stage '{stage_name}'."}), flush=True)
        return 1

    hardware = HardwareMonitor(
        device_index=settings.cuda_device_index,
        vram_safety_margin_mb=settings.vram_safety_margin_mb,
        storage_path=settings.resolved_storage_dir(),
    )

    def on_model_status(status: ModelStatus) -> None:
        db.set_runtime_state("model_status", status.to_dict())

    model_manager = build_model_manager(settings, hardware, status_callback=on_model_status)
    paths = JobPaths(settings.resolved_storage_dir(), job_id)
    paths.ensure_dirs()
    log_file = paths.logs_dir / "job.log"

    def write_log(st: str, level: str, message: str) -> None:
        entry = db.add_log(job_id, message, stage_name=st, level=level)
        line = f"[{entry['created_at']}] [{level}] [{st}] {message}\n"
        try:
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except Exception:
            pass
        logger.log(getattr(logging, level.upper(), logging.INFO), "[job=%s][%s] %s", job_id, st, message)

    ctx = StageContext(
        job_id=job_id,
        config=job["config"],
        paths=paths,
        settings=settings,
        db=db,
        hardware=hardware,
        model_manager=model_manager,
        log_fn=write_log,
    )

    result_file = paths.stages_dir / f".stage_result_{stage_name}.json"
    try:
        res = stage.run(ctx)
        payload = {
            "ok": True,
            "status": res.status,
            "output_path": str(res.output_path) if res.output_path else None,
            "model_used": res.model_used,
            "metrics": res.metrics,
        }
        result_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return 0
    except Exception as exc:
        payload = {"ok": False, "error": str(exc), "error_type": type(exc).__name__}
        result_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return 1
    finally:
        model_manager.unload_active()
        db.set_runtime_state("model_status", model_manager.get_status().to_dict())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--stage", required=True)
    args = parser.parse_args()
    sys.exit(run_isolated_stage(args.job_id, args.stage))


if __name__ == "__main__":
    main()
