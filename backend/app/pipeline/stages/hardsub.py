"""Stage 11: Auto Hardsub Video Rendering via FFmpeg (.ass + libx264 CRF 18 at full native resolution)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

from app.core.exceptions import JobCancelledError, PipelineError
from app.pipeline.base import PipelineStage, StageContext, StageResult, read_json
from app.pipeline.stages.audio_extraction import probe_media
from app.pipeline.stages.subtitle import export_all_formats


def hardsub_output_path(exports_dir: Path, original_filename: str) -> Path:
    stem = Path(original_filename).stem
    return exports_dir / f"{stem}_hardsub.mp4"


def _run_ffmpeg_with_progress(
    cmd: list[str],
    *,
    cwd: Path,
    duration_sec: float,
    ctx: StageContext,
    encoder: str,
) -> tuple[int, str]:
    """
    Execute FFmpeg with `-progress pipe:1 -nostats` (no hardcoded timeout) and push
    real-time encoding percentage, FPS, speed, and ETA to runtime_state for WebSocket streaming.
    """
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    duration_us = max(1.0, duration_sec * 1_000_000.0)
    fps_val: float | None = None
    speed_val: str | None = None
    last_emit = 0.0

    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            if ctx.db.is_cancel_requested(ctx.job_id):
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    proc.kill()
                raise JobCancelledError(f"Job {ctx.job_id} cancelled during hardsub rendering.")

            line = raw_line.strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k == "fps":
                try:
                    fps_val = float(v)
                except ValueError:
                    pass
            elif k == "speed":
                speed_val = v.strip()
            elif k in ("out_time_us", "out_time_ms"):
                try:
                    val = float(v)
                    # FFmpeg out_time_us and out_time_ms are both in microseconds in FFmpeg progress output
                    pct = min(99.5, max(0.0, (val / duration_us) * 100.0))
                except ValueError:
                    continue

                now = time.monotonic()
                if now - last_emit >= 0.4:
                    last_emit = now
                    eta_sec: float | None = None
                    if speed_val and speed_val.endswith("x"):
                        try:
                            spd = float(speed_val[:-1])
                            if spd > 0.01:
                                rem_sec = max(0.0, duration_sec - (val / 1_000_000.0))
                                eta_sec = round(rem_sec / spd, 1)
                        except ValueError:
                            pass
                    ctx.db.set_runtime_state(
                        "hardsub_progress",
                        {
                            "job_id": ctx.job_id,
                            "active": True,
                            "encoder": encoder,
                            "percent": round(pct, 1),
                            "fps": round(fps_val, 1) if fps_val is not None else None,
                            "speed": speed_val,
                            "eta_sec": eta_sec,
                        },
                    )
                    ctx.db.update_job(ctx.job_id, progress_pct=round(90.0 + (pct * 0.1), 1))

        stderr_text = proc.stderr.read() if proc.stderr else ""
        ret = proc.wait()
        return ret, stderr_text
    finally:
        if proc.poll() is None:
            proc.kill()


class HardsubRenderStage(PipelineStage):
    r"""
    Burns resolution-aware styled `final.ass` subtitles into the full-resolution original video via FFmpeg.
    - Always reads the original full-resolution source file in `input/` (never the web preview proxy).
    - Runs inside `exports_dir` (`cwd=ctx.paths.exports_dir`) with `-vf "ass=final.ass"`
      to avoid Windows drive-letter colon escaping issues (`C:\`).
    - Encodes with `libx264 -crf 18 -preset medium -pix_fmt yuv420p` at full native source resolution
      so AV1/HEVC/H.264 sources stay crisp without bitrate starvation.
    - Copies MP4-compatible audio untouched (`-c:a copy`), or preserves high-bitrate AAC (`192k`) otherwise.
    """

    name = "hardsub_render"

    def should_skip(self, ctx: StageContext) -> bool:
        job_row = ctx.db.get_job(ctx.job_id) or {}
        mode = str(job_row.get("hardsub_mode") or ctx.config.get("hardsub_mode", "id")).lower()
        if mode == "none":
            return True
        if ctx.paths.metadata_file.exists():
            meta = read_json(ctx.paths.metadata_file)
            if meta.get("has_video") is False:
                return True
        return False

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()
        input_video = ctx.paths.find_input_video()
        if input_video is None:
            raise PipelineError(f"Original video file not found for hardsub rendering (job={ctx.job_id}).")
        if input_video.name.lower() == "preview_h264.mp4":
            raise PipelineError("Refusing to burn hardsub from preview proxy; original source video is required.")

        job_row = ctx.db.get_job(ctx.job_id) or {}
        hardsub_mode = str(job_row.get("hardsub_mode") or ctx.config.get("hardsub_mode", "id")).lower()
        hardsub_style = job_row.get("hardsub_style") or ctx.config.get("hardsub_style")

        # Always probe the full-resolution original source video for exact PlayResX/PlayResY & audio codec
        meta: dict[str, Any] = {}
        try:
            meta = probe_media(ctx.settings.resolved_ffprobe(), input_video)
        except Exception:
            if ctx.paths.metadata_file.exists():
                meta = read_json(ctx.paths.metadata_file)
        width = int(meta.get("width") or 1920)
        height = int(meta.get("height") or 1080)
        duration_sec = float(meta.get("duration_sec") or 1.0)
        audio_codec = str(meta.get("audio_codec") or "").lower()
        mp4_copy_audio_codecs = {"aac", "mp3", "ac3", "eac3", "alac", "mp4a"}
        audio_args = ["-c:a", "copy"] if (not audio_codec or audio_codec in mp4_copy_audio_codecs) else ["-c:a", "aac", "-b:a", "192k"]

        # Always regenerate resolution-aware final.ass from latest SQLite / working segments
        db_segs = ctx.db.get_job_segments(ctx.job_id)
        working = read_json(ctx.paths.subtitles_working_file) if ctx.paths.subtitles_working_file.exists() else {}
        segs = db_segs or working.get("segments", [])
        max_chars = int(working.get("max_chars_per_line", ctx.config.get("max_chars_per_line", 42)))

        export_all_formats(
            segs,
            ctx.paths.exports_dir,
            max_chars_per_line=max_chars,
            hardsub_mode=hardsub_mode,
            play_res_x=width,
            play_res_y=height,
            hardsub_style=hardsub_style,
        )

        out_mp4 = hardsub_output_path(ctx.paths.exports_dir, input_video.name)
        ffmpeg_bin = ctx.settings.resolved_ffmpeg()

        ctx.db.update_job(ctx.job_id, status="rendering_hardsub", current_stage=self.name)
        ctx.log(
            f"Rendering full-resolution {width}x{height} hardsub ({hardsub_mode}) via FFmpeg libx264 "
            f"(CRF 18, preset medium, audio={'copy' if audio_args[1] == 'copy' else 'aac 192k'}) -> '{out_mp4.name}'...",
            stage=self.name,
        )

        try:
            x264_cmd = [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-progress",
                "pipe:1",
                "-nostats",
                "-i",
                str(input_video.resolve()),
                "-vf",
                "ass=final.ass",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                *audio_args,
                "-movflags",
                "+faststart",
                out_mp4.name,
            ]
            encoder_used = "libx264"
            rc, err_txt = _run_ffmpeg_with_progress(
                x264_cmd,
                cwd=ctx.paths.exports_dir,
                duration_sec=duration_sec,
                ctx=ctx,
                encoder=encoder_used,
            )

            if rc != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
                raise PipelineError(
                    f"Hardsub FFmpeg render failed (libx264). Error: {err_txt.strip() or 'empty output'}"
                )
        finally:
            ctx.db.set_runtime_state(
                "hardsub_progress",
                {"job_id": ctx.job_id, "active": False, "percent": 100.0},
            )

        ctx.db.set_hardsub_output_path(ctx.job_id, str(out_mp4))
        size_mb = round(out_mp4.stat().st_size / (1024 * 1024), 2)
        ctx.log(
            f"Hardsub render complete via {encoder_used}: '{out_mp4.name}' ({size_mb} MB).",
            stage=self.name,
        )
        return StageResult(
            status="completed",
            output_path=out_mp4,
            model_used=f"ffmpeg:{encoder_used}",
            metrics={
                "encoder": encoder_used,
                "hardsub_mode": hardsub_mode,
                "resolution": f"{width}x{height}",
                "output_filename": out_mp4.name,
                "size_mb": size_mb,
            },
        )
