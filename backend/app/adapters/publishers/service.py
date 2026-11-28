"""Publishing orchestration service (multi-platform background uploads for Pipe jobs)."""

from __future__ import annotations

import logging
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

from app.adapters.publishers.base import BasePublisher, ConnectionTestResult, PublishError
from app.adapters.publishers.facebook import FacebookPublisher
from app.adapters.publishers.instagram import InstagramPublisher
from app.adapters.publishers.splitter import compute_part_plan, iter_prepare_publish_parts
from app.adapters.publishers.x_twitter import XTwitterPublisher
from app.config import Settings
from app.db.database import Database
from app.pipeline.base import JobPaths
from app.pipeline.stages.audio_extraction import probe_media
from app.pipeline.stages.hardsub import hardsub_output_path

logger = logging.getLogger(__name__)


def get_publisher(platform: str) -> BasePublisher:
    p = platform.lower().strip()
    if p == "instagram":
        return InstagramPublisher()
    if p == "facebook":
        return FacebookPublisher()
    if p == "x":
        return XTwitterPublisher()
    raise PublishError(f"Unsupported publish platform '{platform}'.")


def test_account_connection(db: Database, account_id: str) -> tuple[dict[str, Any], ConnectionTestResult]:
    account = db.get_publish_account(account_id)
    if not account:
        raise PublishError("Publish account not found.")
    publisher = get_publisher(account["platform"])
    try:
        res = publisher.test_connection(account["credentials"])
    except Exception as exc:
        res = ConnectionTestResult(ok=False, message=str(exc))
    updated = db.update_publish_account_test(account_id, ok=res.ok, message=res.message) or account
    return updated, res


def resolve_job_publish_video(settings: Settings, job: dict[str, Any]) -> Path:
    """Resolve the rendered hardsub MP4 for a job (falling back to source MP4 if hardsub_mode == 'none')."""
    paths = JobPaths(settings.resolved_storage_dir(), job["id"])
    hs_path = (
        Path(job["hardsub_output_path"])
        if job.get("hardsub_output_path")
        else hardsub_output_path(paths.exports_dir, job["filename"])
    )
    if hs_path.exists() and hs_path.stat().st_size > 0:
        return hs_path
    src = paths.find_input_video()
    if src and src.exists() and src.suffix.lower() == ".mp4":
        return src
    raise PublishError("No rendered MP4 video is ready for publishing yet. Render the final MP4 first.")


def start_publish_job_async(
    *,
    settings: Settings,
    db: Database,
    job_id: str,
    account_ids: list[str],
    caption: str,
    title: str | None = None,
    fb_format: str = "auto",
    auto_split: bool = True,
    reel_vertical_pad: bool = False,
    vertical_top_text: str = "",
    vertical_bottom_text: str = "",
) -> list[dict[str, Any]]:
    """
    Create queued publish_history records (including Part 1/N .. Part N/N when auto-splitting)
    and launch a daemon thread to split/prepare and upload sequentially to each destination.
    """
    job = db.get_job(job_id)
    if not job:
        raise PublishError("Job not found.")
    video_path = resolve_job_publish_video(settings, job)

    accounts: list[dict[str, Any]] = []
    for aid in account_ids:
        acc = db.get_publish_account(aid)
        if acc and acc.get("enabled", True):
            accounts.append(acc)
    if not accounts:
        raise PublishError("No valid enabled publish accounts selected.")

    # Guard against duplicate/concurrent uploads for the same job + account
    existing_history = db.list_publish_history(job_id)
    active_by_account = {
        rec["account_id"]: rec.get("account_label") or rec.get("platform")
        for rec in existing_history
        if rec.get("status") in ("queued", "uploading")
    }
    for acc in accounts:
        if acc["id"] in active_by_account:
            raise PublishError(
                f"Upload already in progress for '{acc['label']}'. Wait for it to finish before publishing again."
            )

    meta = job.get("metadata") or {}
    video_width = int(meta.get("width") or 1920)
    video_height = int(meta.get("height") or 1080)
    duration_sec = float(meta.get("duration_sec") or 0.0)
    if duration_sec <= 0.0:
        try:
            probed = probe_media(settings.resolved_ffprobe(), video_path)
            video_width = int(probed.get("width") or video_width)
            video_height = int(probed.get("height") or video_height)
            duration_sec = float(probed.get("duration_sec") or 0.0)
        except Exception:
            pass
    file_size_bytes = video_path.stat().st_size if video_path.exists() else 0
    clean_title = title or str(meta.get("translated_title") or "").strip() or Path(job["filename"]).stem
    ffmpeg_bin = settings.resolved_ffmpeg()

    records: list[dict[str, Any]] = []
    # Each target entry holds: (acc, target_fmt, base_label, list_of_part_records)
    target_groups: list[tuple[dict[str, Any], str, str, list[dict[str, Any]]]] = []
    req_fb_fmt = (fb_format or "auto").lower().strip()

    for acc in accounts:
        if acc["platform"] == "facebook" and req_fb_fmt == "both":
            sub_formats = [("video", f"{acc['label']} (Video)"), ("reel", f"{acc['label']} (Reel)")]
        else:
            sub_formats = [(req_fb_fmt, acc["label"])]
        for target_fmt, base_label in sub_formats:
            plan = compute_part_plan(
                platform=acc["platform"],
                fb_format=target_fmt,
                duration_sec=duration_sec,
                file_size_bytes=file_size_bytes,
                auto_split=auto_split,
            )
            n_parts = len(plan)
            part_recs: list[dict[str, Any]] = []
            for p_idx in range(1, n_parts + 1):
                part_suffix = f" · Part {p_idx}/{n_parts}" if n_parts > 1 else ""
                part_caption = f"{caption} (Part {p_idx}/{n_parts})".strip() if n_parts > 1 else caption
                rec = db.create_publish_record(
                    job_id=job_id,
                    account_id=acc["id"],
                    platform=acc["platform"],
                    account_label=f"{base_label}{part_suffix}",
                    caption=part_caption,
                    status="queued",
                )
                records.append(rec)
                part_recs.append(rec)
            target_groups.append((acc, target_fmt, base_label, part_recs))

    paths = JobPaths(settings.resolved_storage_dir(), job_id)

    def _worker() -> None:
        batch_tmp = paths.exports_dir / f".publish_tmp_{uuid.uuid4().hex[:8]}"
        try:
            for acc, target_fmt, base_label, part_recs in target_groups:
                platform = acc["platform"]
                if len(part_recs) > 1 or (
                    reel_vertical_pad
                    and video_width > video_height
                    and platform in ("facebook", "instagram")
                ):
                    db.add_log(
                        job_id,
                        f"[{platform}:{base_label}] Preparing {len(part_recs)} upload part(s) via GPU FFmpeg...",
                        stage_name="publish",
                    )

                def _log_prep_progress(msg: str, _plat: str = platform, _lbl: str = base_label) -> None:
                    db.add_log(job_id, f"[{_plat}:{_lbl}] {msg}", stage_name="publish")

                part_iter = iter_prepare_publish_parts(
                    ffmpeg_bin=ffmpeg_bin,
                    video_path=video_path,
                    work_dir=batch_tmp,
                    platform=platform,
                    fb_format=target_fmt,
                    video_width=video_width,
                    video_height=video_height,
                    duration_sec=duration_sec,
                    auto_split=auto_split,
                    reel_vertical_pad=reel_vertical_pad,
                    vertical_top_text=vertical_top_text,
                    vertical_bottom_text=vertical_bottom_text,
                    on_progress=_log_prep_progress,
                )

                for rec_idx, rec in enumerate(part_recs):
                    rid = rec["id"]
                    label = rec["account_label"]
                    part_caption = rec["caption"]
                    db.update_publish_record(rid, status="uploading", error_message=None)

                    try:
                        part = next(part_iter)
                    except Exception as prep_exc:
                        err_msg = str(prep_exc)
                        logger.exception("Failed preparing publish part for job=%s platform=%s", job_id, platform)
                        for rem_rec in part_recs[rec_idx:]:
                            db.update_publish_record(rem_rec["id"], status="failed", error_message=err_msg[:600])
                        db.add_log(
                            job_id,
                            f"Publish prep failed on {platform} ({base_label}): {err_msg}",
                            stage_name="publish",
                            level="ERROR",
                        )
                        break

                    part_title = (
                        f"{clean_title} (Part {part.part_index}/{part.total_parts})"
                        if part.total_parts > 1
                        else clean_title
                    )
                    db.add_log(job_id, f"Publishing to {platform} ({label})...", stage_name="publish")

                    def _log_progress(msg: str, _plat: str = platform, _lbl: str = label) -> None:
                        db.add_log(job_id, f"[{_plat}:{_lbl}] {msg}", stage_name="publish")

                    try:
                        publisher = get_publisher(platform)
                        result = publisher.publish_video(
                            video_path=part.video_path,
                            caption=part_caption,
                            credentials=acc["credentials"],
                            title=part_title,
                            video_width=part.width,
                            video_height=part.height,
                            duration_sec=part.duration_sec,
                            fb_format=target_fmt,
                            on_progress=_log_progress,
                        )
                        db.update_publish_record(
                            rid,
                            status="published",
                            post_id=result.post_id,
                            post_url=result.post_url,
                            error_message=None,
                        )
                        db.add_log(
                            job_id,
                            f"Published to {platform} ({label}): {result.post_url or result.post_id}",
                            stage_name="publish",
                        )
                    except Exception as exc:
                        err_msg = str(exc)
                        logger.exception("Publish failed for job=%s platform=%s label=%s", job_id, platform, label)
                        db.update_publish_record(rid, status="failed", error_message=err_msg[:600])
                        db.add_log(
                            job_id,
                            f"Publish failed on {platform} ({label}): {err_msg}",
                            stage_name="publish",
                            level="ERROR",
                        )
                    finally:
                        if part.is_temp:
                            part.video_path.unlink(missing_ok=True)
        finally:
            shutil.rmtree(batch_tmp, ignore_errors=True)

    t = threading.Thread(target=_worker, name=f"pipe-publish-{job_id}", daemon=True)
    t.start()
    return records
