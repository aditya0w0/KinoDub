"""
Independent Background Worker Process.

Polls the persistent SQLite job queue and executes jobs sequentially on the single GPU queue.
Publishes live ModelManager status and worker heartbeats into SQLite runtime_state so the
FastAPI dashboard always reflects real GPU model load/unload activity across processes.

Run directly:
    python -m app.worker
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone

from app.adapters.registry import build_model_manager
from app.config import get_settings
from app.core.hardware import HardwareMonitor
from app.core.model_manager import ModelStatus
from app.db.database import Database
from app.pipeline.orchestrator import PipelineOrchestrator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [worker] %(name)s: %(message)s",
)
logger = logging.getLogger("app.worker")


def main() -> None:
    settings = get_settings()
    db = Database(settings.resolved_db_path())
    hardware = HardwareMonitor(
        device_index=settings.cuda_device_index,
        vram_safety_margin_mb=settings.vram_safety_margin_mb,
        storage_path=settings.resolved_storage_dir(),
    )

    def on_model_status(status: ModelStatus) -> None:
        db.set_runtime_state("model_status", status.to_dict())

    model_manager = build_model_manager(settings, hardware, status_callback=on_model_status)
    orchestrator = PipelineOrchestrator(
        settings=settings,
        db=db,
        hardware=hardware,
        model_manager=model_manager,
        isolate_gpu_stages=True,
    )

    # Reset any jobs interrupted by a prior worker crash back to 'queued' (will resume from last completed stage)
    recovered = db.recover_interrupted_jobs()
    if recovered:
        logger.info("Recovered %d interrupted job(s) for resume: %s", len(recovered), recovered)

    # Publish initial idle model state (zero models loaded at startup!)
    db.set_runtime_state("model_status", model_manager.get_status().to_dict())

    stop_requested = False

    def _handle_signal(signum, frame):
        nonlocal stop_requested
        logger.info("Received signal %s; finishing current step and shutting down worker...", signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    logger.info(
        "Worker started (pid=%d, require_cuda=%s, safety_margin=%d MiB, storage=%s)",
        os.getpid(),
        settings.require_cuda,
        settings.vram_safety_margin_mb,
        settings.resolved_storage_dir(),
    )

    try:
        while not stop_requested:
            db.set_runtime_state(
                "worker_heartbeat",
                {
                    "pid": os.getpid(),
                    "status": "online",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            )
            job = db.claim_next_queued_job()
            if job is not None:
                logger.info("Claimed queued job '%s' (%s)", job["id"], job["filename"])
                orchestrator.run_job(job["id"])
            else:
                time.sleep(settings.worker_poll_interval_sec)
    finally:
        model_manager.unload_active()
        db.set_runtime_state(
            "worker_heartbeat",
            {
                "pid": os.getpid(),
                "status": "offline",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )
        logger.info("Worker stopped cleanly.")


if __name__ == "__main__":
    main()
