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


_LANG_3LETTER: dict[str, str] = {
    "id": "ind",
    "ind": "ind",
    "en": "eng",
    "eng": "eng",
    "zh": "zho",
    "zh-cn": "zho",
    "zh-tw": "zho",
    "zho": "zho",
    "chi": "zho",
    "ja": "jpn",
    "ko": "kor",
}


def _to_iso_lang3(code: str | None, default: str) -> str:
    raw = str(code or "").strip().lower()
    if raw in _LANG_3LETTER:
        return _LANG_3LETTER[raw]
    if len(raw) == 3 and raw.isalpha():
        return raw
    return default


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
        job_cfg = job_row.get("config") or {}
        mode = str(job_row.get("hardsub_mode") or ctx.config.get("hardsub_mode", "id")).lower()
        if ctx.paths.metadata_file.exists():
            meta = read_json(ctx.paths.metadata_file)
            if meta.get("has_video") is False:
                return True
        if mode == "none":
            enable_dubbing = bool(job_cfg.get("enable_dubbing", ctx.config.get("enable_dubbing", False)))
            dub_mode = str(job_cfg.get("dubbing_audio_mode", ctx.config.get("dubbing_audio_mode", "dual"))).lower()
            remove_hardsubs = bool(job_cfg.get("remove_hardsubs", ctx.config.get("remove_hardsubs", False)))
            if (enable_dubbing and dub_mode != "export_only") or remove_hardsubs:
                return False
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
        job_cfg = job_row.get("config") or {}
        hardsub_mode = str(job_row.get("hardsub_mode") or ctx.config.get("hardsub_mode", "id")).lower()
        hardsub_style = job_row.get("hardsub_style") or ctx.config.get("hardsub_style")
        remove_watermark = bool(job_cfg.get("remove_watermark", ctx.config.get("remove_watermark", False)))
        remove_hardsubs = bool(job_cfg.get("remove_hardsubs", ctx.config.get("remove_hardsubs", False)))

        enable_dubbing = bool(job_cfg.get("enable_dubbing", ctx.config.get("enable_dubbing", False)))
        dubbing_audio_mode = str(
            job_cfg.get("dubbing_audio_mode", ctx.config.get("dubbing_audio_mode", "dual"))
        ).lower()
        if dubbing_audio_mode not in ("dual", "replace", "export_only"):
            dubbing_audio_mode = "dual"
        dub_wav = ctx.paths.dubbed_audio_wav
        dub_mux_active = enable_dubbing and dub_wav.exists() and dubbing_audio_mode in ("dual", "replace")

        if hardsub_mode == "none" and not dub_mux_active:
            return StageResult(
                status="skipped",
                metrics={"hardsub_mode": hardsub_mode, "dubbing_audio_mode": dubbing_audio_mode},
            )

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
        has_orig_audio = bool(meta.get("has_audio", True))
        audio_codec = str(meta.get("audio_codec") or "").lower()
        mp4_copy_audio_codecs = {"aac", "mp3", "ac3", "eac3", "alac", "mp4a"}
        audio_args = ["-c:a", "copy"] if (not audio_codec or audio_codec in mp4_copy_audio_codecs) else ["-c:a", "aac", "-b:a", "192k"]

        dub_lang_code = _to_iso_lang3(
            str(job_cfg.get("target_language", ctx.config.get("target_language", "id"))),
            "ind",
        )
        orig_lang_code = _to_iso_lang3(
            str(job_cfg.get("source_language", ctx.config.get("source_language", "zh"))),
            "zho",
        )

        def _build_dub_audio_args(*, dub_input_idx: int, orig_input_idx: int) -> list[str]:
            if dubbing_audio_mode == "replace" or not has_orig_audio:
                return [
                    "-map",
                    "0:v:0",
                    "-map",
                    f"{dub_input_idx}:a:0",
                    "-c:a:0",
                    "aac",
                    "-b:a:0",
                    "192k",
                    "-disposition:a:0",
                    "default",
                    "-metadata:s:a:0",
                    f"language={dub_lang_code}",
                    "-metadata:s:a:0",
                    "title=Dubbed",
                    "-shortest",
                ]
            orig_copy_or_aac = (
                ["-c:a:1", "copy"]
                if (not audio_codec or audio_codec in mp4_copy_audio_codecs)
                else ["-c:a:1", "aac", "-b:a:1", "192k"]
            )
            return [
                "-map",
                "0:v:0",
                "-map",
                f"{dub_input_idx}:a:0",
                "-map",
                f"{orig_input_idx}:a:0",
                "-c:a:0",
                "aac",
                "-b:a:0",
                "192k",
                *orig_copy_or_aac,
                "-disposition:a:0",
                "default",
                "-disposition:a:1",
                "0",
                "-metadata:s:a:0",
                f"language={dub_lang_code}",
                "-metadata:s:a:0",
                "title=Dubbed",
                "-metadata:s:a:1",
                f"language={orig_lang_code}",
                "-metadata:s:a:1",
                "title=Original",
                "-shortest",
            ]

        # Regenerate resolution-aware final.ass from latest SQLite / working segments when burning subtitles
        segs: list[dict[str, Any]] = []
        if hardsub_mode != "none" or remove_hardsubs:
            db_segs = ctx.db.get_job_segments(ctx.job_id)
            working = read_json(ctx.paths.subtitles_working_file) if ctx.paths.subtitles_working_file.exists() else {}
            segs = db_segs or working.get("segments", [])
        if hardsub_mode != "none":
            working = read_json(ctx.paths.subtitles_working_file) if ctx.paths.subtitles_working_file.exists() else {}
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

        # Optional VSR Auto Watermark & Burned-In Hardsub Detection + Removal (single-pass pipe into FFmpeg)
        watermark_metrics: dict[str, Any] | list[dict[str, Any]] | None = None
        hardsub_clean_metrics: dict[str, Any] | None = None
        watermarks: list[Any] = []
        hardsub_band: Any = None
        vsr_wanted = (remove_watermark or remove_hardsubs) and ctx.model_manager.has_model("vsr-big-lama")
        if vsr_wanted and (hardsub_mode != "none" or remove_hardsubs):
            try:
                from app.adapters.vsr_watermark import detect_all_static_watermarks, detect_hardsub_band

                if remove_watermark:
                    ctx.log("Scanning video for static watermarks & disclaimers (VSR)...", stage=self.name)
                    watermarks = detect_all_static_watermarks(input_video)
                    if watermarks:
                        watermark_metrics = [d.to_metrics() for d in watermarks]
                        zones_desc = ", ".join(
                            f"{d.zone} ({d.bbox[2] - d.bbox[0]}x{d.bbox[3] - d.bbox[1]}px)" for d in watermarks
                        )
                        ctx.log(f"Detected {len(watermarks)} static overlay(s): {zones_desc}.", stage=self.name)
                    else:
                        ctx.log("No static watermark detected.", stage=self.name)

                if remove_hardsubs:
                    ctx.log("Scanning lower frame band for burned-in source hardsubs (VSR)...", stage=self.name)
                    speech_mids = [
                        ((int(s.get("start_ms", 0)) + int(s.get("end_ms", 0))) / 2000.0)
                        for s in segs
                        if int(s.get("end_ms", 0)) > int(s.get("start_ms", 0)) + 400
                    ]
                    hardsub_band = detect_hardsub_band(input_video, speech_timestamps_sec=speech_mids or None)
                    if hardsub_band is not None:
                        hardsub_clean_metrics = hardsub_band.to_metrics()
                        ctx.log(
                            f"Detected burned-in hardsub band y=[{hardsub_band.band_y0},{hardsub_band.band_y1}] "
                            f"(height={hardsub_band.band_y1 - hardsub_band.band_y0}px). Removing via dynamic VSR Big-LaMa...",
                            stage=self.name,
                        )
                    else:
                        ctx.log("No burned-in source hardsub band detected.", stage=self.name)
            except Exception as wm_exc:
                ctx.log(
                    f"VSR overlay scan failed ({wm_exc}); continuing with standard hardsub render.",
                    stage=self.name,
                    level="WARNING",
                )
                watermarks = []
                hardsub_band = None

        try:
            nvenc_video_args = [
                "-c:v",
                "h264_nvenc",
                "-rc",
                "vbr",
                "-cq",
                "19",
                "-b:v",
                "0",
                "-preset",
                "p4",
                "-spatial-aq",
                "1",
                "-pix_fmt",
                "yuv420p",
            ]
            x264_video_args = [
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
            ]
            use_nvenc = bool(ctx.hardware.snapshot().gpu_available)

            if watermarks or hardsub_band is not None:
                import av
                from app.adapters.vsr_watermark import stream_inpainted_video_to_ffmpeg

                with av.open(str(input_video)) as probe_c:
                    v_stream = probe_c.streams.video[0]
                    avg_rate = v_stream.average_rate or v_stream.guessed_rate
                    fps_str = f"{avg_rate.numerator}/{avg_rate.denominator}" if avg_rate else "30"

                def _even_bbox(b: tuple[int, int, int, int]) -> bool:
                    return (b[0] % 2 == 0) and (b[1] % 2 == 0) and ((b[2] - b[0]) % 2 == 0) and ((b[3] - b[1]) % 2 == 0)

                vsr_pix_fmt = (
                    "yuv420p"
                    if (
                        width % 2 == 0
                        and height % 2 == 0
                        and all(_even_bbox(d.roi_bbox) for d in watermarks)
                        and (hardsub_band is None or _even_bbox(hardsub_band.roi_bbox))
                    )
                    else "rgb24"
                )
                default_bs = 32
                vsr_batch_size = max(1, int(ctx.config.get("vsr_batch_size", default_bs)))

                def _build_vsr_pipe_cmd(v_args: list[str]) -> list[str]:
                    vf_args = ["-vf", "ass=final.ass"] if hardsub_mode != "none" else []
                    if dub_mux_active:
                        dub_map_args = _build_dub_audio_args(dub_input_idx=2, orig_input_idx=1)
                        return [
                            ffmpeg_bin,
                            "-y",
                            "-v",
                            "error",
                            "-f",
                            "rawvideo",
                            "-pix_fmt",
                            vsr_pix_fmt,
                            "-s",
                            f"{width}x{height}",
                            "-r",
                            fps_str,
                            "-i",
                            "pipe:0",
                            "-i",
                            str(input_video.resolve()),
                            "-i",
                            str(dub_wav.resolve()),
                            *vf_args,
                            *v_args,
                            *dub_map_args,
                            "-movflags",
                            "+faststart",
                            out_mp4.name,
                        ]
                    return [
                        ffmpeg_bin,
                        "-y",
                        "-v",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        vsr_pix_fmt,
                        "-s",
                        f"{width}x{height}",
                        "-r",
                        fps_str,
                        "-i",
                        "pipe:0",
                        "-i",
                        str(input_video.resolve()),
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a?",
                        *vf_args,
                        *v_args,
                        *audio_args,
                        "-shortest",
                        "-movflags",
                        "+faststart",
                        out_mp4.name,
                    ]

                encoder_used = "vsr-lama+h264_nvenc" if use_nvenc else "vsr-lama+libx264"
                last_vsr_log_t = 0.0

                def _on_vsr_progress(done_frames: int, total_frames: int, fps_val: float) -> None:
                    nonlocal last_vsr_log_t
                    pct = min(99.5, (done_frames / max(1, total_frames)) * 100.0) if total_frames > 0 else 50.0
                    eta = round(max(0, total_frames - done_frames) / max(0.1, fps_val), 1) if total_frames > 0 else None
                    ctx.db.set_runtime_state(
                        "hardsub_progress",
                        {
                            "job_id": ctx.job_id,
                            "active": True,
                            "encoder": encoder_used,
                            "percent": round(pct, 1),
                            "fps": round(fps_val, 1),
                            "speed": f"{fps_val:.0f} fps",
                            "eta_sec": eta,
                        },
                    )
                    ctx.db.update_job(ctx.job_id, progress_pct=round(90.0 + (pct * 0.1), 1))
                    now_t = time.monotonic()
                    if last_vsr_log_t == 0.0 or (now_t - last_vsr_log_t) >= 8.0:
                        last_vsr_log_t = now_t
                        if eta is not None:
                            eta_i = int(round(eta))
                            eh, erem = divmod(eta_i, 3600)
                            em, es = divmod(erem, 60)
                            eta_str = f"{eh}h {em:02d}m" if eh > 0 else (f"{em}m {es:02d}s" if em > 0 else f"{es}s")
                        else:
                            eta_str = "?"
                        ctx.log(
                            f"VSR Render ({encoder_used}): {done_frames}/{total_frames} frames ({pct:.1f}%) · {fps_val:.1f} fps · ETA {eta_str}",
                            stage=self.name,
                        )

                with ctx.model_manager.acquire("vsr-big-lama", stage_name=f"{self.name}:vsr_inpaint") as vsr_adapter:
                    ctx.db.update_job(ctx.job_id, active_model=vsr_adapter.spec.display_name)
                    rc, err_txt = stream_inpainted_video_to_ffmpeg(
                        input_video=input_video,
                        watermarks=watermarks,
                        hardsub_band=hardsub_band,
                        adapter=vsr_adapter,
                        ffmpeg_cmd=_build_vsr_pipe_cmd(nvenc_video_args if use_nvenc else x264_video_args),
                        cwd=ctx.paths.exports_dir,
                        batch_size=vsr_batch_size,
                        pixel_format=vsr_pix_fmt,
                        on_progress=_on_vsr_progress,
                        check_cancelled=ctx.check_cancelled,
                    )
                    if use_nvenc and (rc != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0):
                        ctx.log(
                            f"VSR NVENC encode failed ({err_txt.strip()[:220]}); falling back to CPU libx264 CRF 18...",
                            stage=self.name,
                            level="WARNING",
                        )
                        encoder_used = "vsr-lama+libx264"
                        rc, err_txt = stream_inpainted_video_to_ffmpeg(
                            input_video=input_video,
                            watermarks=watermarks,
                            hardsub_band=hardsub_band,
                            adapter=vsr_adapter,
                            ffmpeg_cmd=_build_vsr_pipe_cmd(x264_video_args),
                            cwd=ctx.paths.exports_dir,
                            batch_size=vsr_batch_size,
                            pixel_format=vsr_pix_fmt,
                            on_progress=_on_vsr_progress,
                            check_cancelled=ctx.check_cancelled,
                        )
                ctx.db.update_job(ctx.job_id, active_model=None)
            else:
                def _build_std_cmd(v_args: list[str]) -> list[str]:
                    vf_args = ["-vf", "ass=final.ass"] if hardsub_mode != "none" else []
                    if dub_mux_active:
                        dub_map_args = _build_dub_audio_args(dub_input_idx=1, orig_input_idx=0)
                        return [
                            ffmpeg_bin,
                            "-y",
                            "-v",
                            "error",
                            "-progress",
                            "pipe:1",
                            "-nostats",
                            "-i",
                            str(input_video.resolve()),
                            "-i",
                            str(dub_wav.resolve()),
                            *vf_args,
                            *v_args,
                            *dub_map_args,
                            "-movflags",
                            "+faststart",
                            out_mp4.name,
                        ]
                    return [
                        ffmpeg_bin,
                        "-y",
                        "-v",
                        "error",
                        "-progress",
                        "pipe:1",
                        "-nostats",
                        "-i",
                        str(input_video.resolve()),
                        *vf_args,
                        *v_args,
                        *audio_args,
                        "-movflags",
                        "+faststart",
                        out_mp4.name,
                    ]

                if hardsub_mode == "none" and dub_mux_active:
                    encoder_used = "copy"
                    ctx.log(
                        f"Muxing dubbed audio ({dubbing_audio_mode}) into '{out_mp4.name}' with video stream copy (hardsub_mode=none)...",
                        stage=self.name,
                    )
                    rc, err_txt = _run_ffmpeg_with_progress(
                        _build_std_cmd(["-c:v", "copy"]),
                        cwd=ctx.paths.exports_dir,
                        duration_sec=duration_sec,
                        ctx=ctx,
                        encoder=encoder_used,
                    )
                elif use_nvenc:
                    encoder_used = "h264_nvenc"
                    ctx.log(
                        f"Rendering full-resolution {width}x{height} hardsub ({hardsub_mode}) via GPU NVENC "
                        f"(CQ 19, VBR uncapped, preset p6, audio={'copy' if audio_args[1] == 'copy' else 'aac 192k'}) -> '{out_mp4.name}'...",
                        stage=self.name,
                    )
                    rc, err_txt = _run_ffmpeg_with_progress(
                        _build_std_cmd(nvenc_video_args),
                        cwd=ctx.paths.exports_dir,
                        duration_sec=duration_sec,
                        ctx=ctx,
                        encoder=encoder_used,
                    )
                    if rc != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
                        ctx.log(
                            f"NVENC unavailable/failed ({err_txt.strip()[:200]}); falling back to CPU libx264 CRF 18...",
                            stage=self.name,
                            level="WARNING",
                        )
                        encoder_used = "libx264"
                        rc, err_txt = _run_ffmpeg_with_progress(
                            _build_std_cmd(x264_video_args),
                            cwd=ctx.paths.exports_dir,
                            duration_sec=duration_sec,
                            ctx=ctx,
                            encoder=encoder_used,
                        )
                else:
                    encoder_used = "libx264"
                    ctx.log(
                        f"Rendering full-resolution {width}x{height} hardsub ({hardsub_mode}) via FFmpeg libx264 "
                        f"(CRF 18, preset medium, audio={'copy' if audio_args[1] == 'copy' else 'aac 192k'}) -> '{out_mp4.name}'...",
                        stage=self.name,
                    )
                    rc, err_txt = _run_ffmpeg_with_progress(
                        _build_std_cmd(x264_video_args),
                        cwd=ctx.paths.exports_dir,
                        duration_sec=duration_sec,
                        ctx=ctx,
                        encoder=encoder_used,
                    )

            if rc != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
                raise PipelineError(
                    f"Hardsub FFmpeg render failed ({encoder_used}). Error: {err_txt.strip() or 'empty output'}"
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
                "watermark_removed": watermark_metrics,
                "hardsubs_removed": hardsub_clean_metrics,
                "dubbed_audio_muxed": dub_mux_active,
                "dubbing_audio_mode": dubbing_audio_mode if enable_dubbing else None,
            },
        )
