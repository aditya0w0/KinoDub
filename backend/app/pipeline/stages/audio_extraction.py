"""Stage 1 & 2: Audio Extraction (FFmpeg) and Optional Audio Preprocessing."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from app.core.exceptions import InvalidMediaError, MissingAudioStreamError, PipelineError
from app.pipeline.base import PipelineStage, StageContext, StageResult, write_json_atomic

SUPPORTED_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".m4v", ".ts", ".wmv", ".wav", ".mp3", ".m4a"}


def probe_media(ffprobe_bin: str, media_path: Path) -> dict[str, Any]:
    """Extract container, video, and audio stream metadata via ffprobe."""
    if not media_path.exists():
        raise InvalidMediaError(f"Media file does not exist: {media_path}")
    if media_path.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
        raise InvalidMediaError(f"Unsupported media format '{media_path.suffix}'.")

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise PipelineError(
            f"ffprobe binary not found ('{ffprobe_bin}'). Install FFmpeg or set FFPROBE_PATH in .env.",
            recoverable=False,
        ) from exc

    stdout_text = proc.stdout or ""
    stderr_text = proc.stderr or ""
    if proc.returncode != 0 or not stdout_text.strip():
        raise InvalidMediaError(f"Corrupted or unreadable media file: {stderr_text.strip() or 'ffprobe failed'}")

    try:
        info = json.loads(stdout_text)
    except json.JSONDecodeError as exc:
        raise InvalidMediaError("ffprobe returned malformed JSON metadata.") from exc

    streams = info.get("streams", [])
    fmt = info.get("format", {})
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    video_streams = [s for s in streams if s.get("codec_type") == "video"]

    duration_sec = float(fmt.get("duration") or 0.0)
    v0 = video_streams[0] if video_streams else {}
    a0 = audio_streams[0] if audio_streams else {}

    v_bitrate_raw = v0.get("bit_rate") or fmt.get("bit_rate")
    video_bitrate_kbps: int | None = None
    if v_bitrate_raw:
        try:
            video_bitrate_kbps = max(250, int(round(int(v_bitrate_raw) / 1000.0)))
        except (TypeError, ValueError):
            video_bitrate_kbps = None

    return {
        "filename": media_path.name,
        "size_bytes": media_path.stat().st_size,
        "format_name": fmt.get("format_name"),
        "duration_sec": round(duration_sec, 3),
        "has_video": bool(video_streams),
        "has_audio": bool(audio_streams),
        "video_codec": v0.get("codec_name"),
        "video_bitrate_kbps": video_bitrate_kbps,
        "width": v0.get("width"),
        "height": v0.get("height"),
        "audio_codec": a0.get("codec_name"),
        "audio_sample_rate": int(a0["sample_rate"]) if a0.get("sample_rate") else None,
        "audio_channels": a0.get("channels"),
    }


def run_ffmpeg_extract(ffmpeg_bin: str, input_path: Path, output_wav: Path, *, sample_rate: int = 16000, channels: int = 1) -> None:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-rf64",
        "auto",
        str(output_wav),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise PipelineError(
            f"ffmpeg binary not found ('{ffmpeg_bin}'). Install FFmpeg or set FFMPEG_PATH in .env.",
            recoverable=False,
        ) from exc

    if proc.returncode != 0 or not output_wav.exists() or output_wav.stat().st_size == 0:
        raise InvalidMediaError(f"FFmpeg audio extraction failed: {(proc.stderr or '').strip() or 'empty output'}")


def generate_browser_preview_proxy(ffmpeg_bin: str, input_path: Path, output_mp4: Path) -> str | None:
    """
    Generate a lightweight 720p H.264/AAC browser preview proxy for non-H.264 (e.g. HEVC/MKV)
    videos using NVENC with libx264 ultrafast fallback. Returns encoder used or None on failure.
    """
    nvenc_cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p1",
        "-cq",
        "28",
        "-vf",
        "scale=-2:'min(720,ih)'",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.run(nvenc_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode == 0 and output_mp4.exists() and output_mp4.stat().st_size > 0:
        return "h264_nvenc"

    x264_cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "28",
        "-vf",
        "scale=-2:'min(720,ih)'",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    proc2 = subprocess.run(x264_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc2.returncode == 0 and output_mp4.exists() and output_mp4.stat().st_size > 0:
        return "libx264"
    return None


class AudioExtractionStage(PipelineStage):
    name = "audio_extraction"

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()
        ctx.paths.ensure_dirs()
        ctx.hardware.ensure_disk_space(ctx.settings.min_free_disk_gb, ctx.paths.root)

        input_media = ctx.paths.find_input_video()
        if input_media is None:
            raise InvalidMediaError(f"No uploaded video found for job {ctx.job_id}.")

        ffmpeg_bin = ctx.settings.resolved_ffmpeg()
        ffprobe_bin = ctx.settings.resolved_ffprobe()

        ctx.log(f"Probing media file '{input_media.name}'...", stage=self.name)
        meta = probe_media(ffprobe_bin, input_media)
        if not meta["has_audio"]:
            raise MissingAudioStreamError(f"Uploaded file '{input_media.name}' has no audio stream.")

        write_json_atomic(ctx.paths.metadata_file, meta)
        ctx.db.update_job(ctx.job_id, metadata=meta)

        # Always preserve original 16 kHz mono WAV for ASR & VAD
        ctx.log("Extracting immutable original audio (16 kHz mono PCM WAV)...", stage=self.name)
        run_ffmpeg_extract(ffmpeg_bin, input_media, ctx.paths.original_audio_16k, sample_rate=16000, channels=1)

        # If source separation is enabled, also extract 44.1 kHz master for TIGER-DnR / BS-RoFormer
        if ctx.config.get("enable_source_separation", False):
            ctx.log("Extracting 44.1 kHz stereo WAV for optional dialogue/music separation...", stage=self.name)
            run_ffmpeg_extract(ffmpeg_bin, input_media, ctx.paths.original_audio_44k, sample_rate=44100, channels=2)

        # Generate lightweight H.264 720p browser preview proxy if source is HEVC/H.265 or non-MP4 container
        v_codec = (meta.get("video_codec") or "").lower()
        needs_proxy = bool(meta.get("has_video")) and (
            v_codec not in ("h264", "avc1") or input_media.suffix.lower() != ".mp4"
        )
        preview_encoder: str | None = None
        if needs_proxy:
            ctx.log(
                f"Source video codec '{v_codec or 'unknown'}' ({input_media.suffix}) may not decode in Chromium; "
                "generating 720p H.264 browser preview proxy...",
                stage=self.name,
            )
            preview_encoder = generate_browser_preview_proxy(ffmpeg_bin, input_media, ctx.paths.preview_video_h264)
            if preview_encoder:
                ctx.log(f"Browser preview proxy ready ({preview_encoder}): preview_h264.mp4", stage=self.name)
            else:
                ctx.log("Browser preview proxy generation failed; will serve original video.", stage=self.name, level="WARNING")

        ctx.log(
            f"Audio extracted ({meta['duration_sec']:.1f}s, original codec={meta['audio_codec']}).",
            stage=self.name,
        )
        return StageResult(
            status="completed",
            output_path=ctx.paths.original_audio_16k,
            metrics={
                "duration_sec": meta["duration_sec"],
                "original_wav_bytes": ctx.paths.original_audio_16k.stat().st_size,
                "preview_proxy_encoder": preview_encoder,
            },
        )


class AudioPreprocessingStage(PipelineStage):
    """Optional light loudness normalization / high-pass filter. Preserves original audio."""

    name = "audio_preprocessing"

    def should_skip(self, ctx: StageContext) -> bool:
        return not bool(ctx.config.get("enable_audio_preprocessing", False))

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()
        ffmpeg_bin = ctx.settings.resolved_ffmpeg()
        src = ctx.paths.original_audio_16k
        dst = ctx.paths.preprocessed_audio_16k
        af_filter = ctx.config.get("preprocess_filter", "highpass=f=60,loudnorm=I=-16:TP=-1.5:LRA=11")

        ctx.log(f"Applying optional audio preprocessing ({af_filter})...", stage=self.name)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-af",
            af_filter,
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(dst),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not dst.exists():
            raise PipelineError(f"Audio preprocessing failed: {proc.stderr.strip()}")

        return StageResult(status="completed", output_path=dst, metrics={"filter": af_filter})
