"""Stage 0: Bilibili URL Downloader (yt-dlp) -> feeds directly into Audio Extraction & Pipeline."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from app.core.exceptions import InvalidMediaError, MissingAudioStreamError, PipelineError
from app.pipeline.base import PipelineStage, StageContext, StageResult
from app.pipeline.stages.audio_extraction import SUPPORTED_VIDEO_EXTS, probe_media

ALLOWED_BILIBILI_HOSTS = ("bilibili.com", "b23.tv", "bilibili.tv", "bili2233.cn")
ALLOWED_COOKIE_BROWSERS = frozenset({"edge", "chrome", "firefox", "brave", "opera", "chromium"})

_URL_EXTRACT_RE = re.compile(r"https?://[^\s<>\"'\]\)]+")
_DOWNLOAD_PCT_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%")
_ARIA2_PCT_RE = re.compile(r"\((\d+(?:\.\d+)?)%\)(?:.*?\bDL:([^\s\]]+))?")
_ILLEGAL_WIN_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')

# Tuned for Bilibili DASH single-file .m4s streams (splits 1 throttled connection into 16)
_ARIA2_ARGS = (
    "aria2c:-x 16 -s 16 -k 1M -c --file-allocation=none "
    "--max-tries=10 --retry-wait=3 --timeout=30 --connect-timeout=15 "
    "--summary-interval=2"
)


def resolve_aria2c_path() -> Path | None:
    """Locate bundled backend/bin/aria2c(.exe) first, then system PATH."""
    backend_root = Path(__file__).resolve().parents[3]
    for name in ("aria2c.exe", "aria2c"):
        candidate = backend_root / "bin" / name
        if candidate.is_file():
            return candidate
    found = shutil.which("aria2c")
    return Path(found) if found else None


def parse_download_progress(line: str) -> tuple[float, str | None] | None:
    """Extract (percent, optional_speed) from either yt-dlp or aria2c stdout lines."""
    m = _DOWNLOAD_PCT_RE.search(line)
    if m:
        return float(m.group(1)), None
    am = _ARIA2_PCT_RE.search(line)
    if am:
        pct = float(am.group(1))
        speed = am.group(2)
        if 0.0 <= pct <= 100.0:
            return pct, speed
    return None


def validate_bilibili_url(raw_input: str) -> str:
    """
    Validate and extract a Bilibili URL (also supports Bilibili mobile/web share text
    such as '【标题】 https://www.bilibili.com/video/BV1xx411c7mD/').
    """
    text = (raw_input or "").strip()
    if not text:
        raise ValueError("Please provide a Bilibili video URL.")

    match = _URL_EXTRACT_RE.search(text)
    url = match.group(0).rstrip(".,;:!?)】）") if match else text

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("URL must start with http:// or https://.")

    host = (parsed.hostname or "").lower().strip(".")
    if not host:
        raise ValueError("Invalid URL hostname.")

    if not any(host == allowed or host.endswith(f".{allowed}") for allowed in ALLOWED_BILIBILI_HOSTS):
        raise ValueError(
            f"Unsupported host '{host}'. Only Bilibili URLs (bilibili.com, b23.tv, bilibili.tv, bili2233.cn) are allowed."
        )

    return url


def normalize_cookie_browser(browser: str | None) -> str | None:
    if not browser:
        return None
    cleaned = browser.strip().lower()
    if not cleaned or cleaned == "none":
        return None
    if cleaned not in ALLOWED_COOKIE_BROWSERS:
        raise ValueError(
            f"Unsupported browser '{browser}' for cookies. Allowed: {sorted(ALLOWED_COOKIE_BROWSERS)}"
        )
    return cleaned


def sanitize_filename(title: str, max_len: int = 90) -> str:
    cleaned = _ILLEGAL_WIN_CHARS_RE.sub(" ", (title or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if not cleaned:
        return "bilibili_video"
    return cleaned[:max_len].strip(" .") or "bilibili_video"


def probe_bilibili_url(
    raw_url: str,
    *,
    cookies_from_browser: str | None = None,
) -> dict[str, Any]:
    """Fetch metadata for a Bilibili URL using yt-dlp without downloading the media."""
    url = validate_bilibili_url(raw_url)
    browser = normalize_cookie_browser(cookies_from_browser)

    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--dump-single-json",
        "--no-download",
        "--no-playlist",
        "--no-warnings",
    ]
    if browser:
        cmd.extend(["--cookies-from-browser", browser])
    cmd.append(url)

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PipelineError("Timed out while fetching Bilibili video info (45s).") from exc
    except FileNotFoundError as exc:
        raise PipelineError("yt-dlp is not installed in the backend environment.") from exc

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if proc.returncode != 0 or not stdout:
        err_line = stderr.splitlines()[-1] if stderr else f"yt-dlp exited with code {proc.returncode}"
        raise PipelineError(f"Failed to probe Bilibili URL: {err_line}")

    try:
        # Take the last JSON line in case warnings slipped into stdout
        json_line = stdout.splitlines()[-1]
        info = json.loads(json_line)
    except json.JSONDecodeError as exc:
        raise PipelineError("yt-dlp returned malformed metadata JSON.") from exc

    title = str(info.get("title") or info.get("fulltitle") or "Bilibili Video").strip()
    duration = info.get("duration")
    duration_sec = round(float(duration), 1) if isinstance(duration, (int, float)) else None

    return {
        "url": url,
        "webpage_url": str(info.get("webpage_url") or url),
        "id": str(info.get("id") or ""),
        "title": title,
        "uploader": str(info.get("uploader") or info.get("channel") or ""),
        "duration_sec": duration_sec,
        "thumbnail": info.get("thumbnail"),
        "view_count": info.get("view_count"),
        "suggested_filename": f"{sanitize_filename(title)}.mp4",
    }


def _select_format_string(quality: str) -> str:
    q = (quality or "best").strip().lower()
    if q == "720":
        return "bestvideo[height<=720]+bestaudio/best[height<=720]/best"
    if q == "1080":
        return "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best"
    return "bestvideo+bestaudio/best"


class DownloadStage(PipelineStage):
    """Download video from a Bilibili URL into the job's input directory via yt-dlp."""

    name = "download"

    def should_skip(self, ctx: StageContext) -> bool:
        return not bool(ctx.config.get("source_url"))

    def run(self, ctx: StageContext) -> StageResult:
        raw_url = str(ctx.config.get("source_url") or "").strip()
        try:
            url = validate_bilibili_url(raw_url)
            browser = normalize_cookie_browser(ctx.config.get("cookies_from_browser"))
        except ValueError as exc:
            raise PipelineError(str(exc), recoverable=False) from exc

        # If a valid input video already exists (e.g., resuming after a downstream failure), reuse it
        existing = ctx.paths.find_input_video()
        if existing and existing.exists() and existing.stat().st_size > 0:
            ctx.log(
                f"Downloaded media '{existing.name}' already present on disk; reusing.",
                stage=self.name,
            )
            return StageResult(
                status="completed",
                output_path=existing,
                model_used="yt-dlp",
                metrics={"source_url": url, "reused_existing": True, "filename": existing.name},
            )

        ctx.paths.ensure_dirs()
        quality = str(ctx.config.get("download_quality") or "best")
        fmt_expr = _select_format_string(quality)
        ffmpeg_bin = ctx.settings.resolved_ffmpeg()
        out_template = str(ctx.paths.input_dir / "%(title).80s [%(id)s].%(ext)s")

        use_aria2 = not bool(ctx.config.get("disable_aria2", False))
        aria2_path = resolve_aria2c_path() if use_aria2 else None

        def _build_cmd(with_aria2: bool) -> tuple[list[str], dict[str, str]]:
            c = [
                sys.executable,
                "-m",
                "yt_dlp",
                "--no-playlist",
                "--newline",
                "--windows-filenames",
                "--retries",
                "10",
                "--fragment-retries",
                "10",
                "--concurrent-fragments",
                "8",
                "--buffer-size",
                "16K",
                "--merge-output-format",
                "mp4",
                "-f",
                fmt_expr,
                "-o",
                out_template,
            ]
            env = os.environ.copy()
            if with_aria2 and aria2_path is not None:
                c.extend(["--downloader", "aria2c", "--downloader-args", _ARIA2_ARGS])
                env["PATH"] = f"{aria2_path.parent}{os.pathsep}{env.get('PATH', '')}"
            else:
                c.extend(["--http-chunk-size", "10M"])
            if ffmpeg_bin:
                c.extend(["--ffmpeg-location", ffmpeg_bin])
            if browser:
                c.extend(["--cookies-from-browser", browser])
            c.append(url)
            return c, env

        def _run_ytdlp(with_aria2: bool) -> tuple[int, list[str]]:
            cmd, env = _build_cmd(with_aria2)
            accel_tag = "aria2c 16x" if (with_aria2 and aria2_path is not None) else "yt-dlp native"
            ctx.log(
                f"Downloading Bilibili video ({url}) [quality={quality}, engine={accel_tag}"
                + (f", cookies={browser}]..." if browser else "]..."),
                stage=self.name,
            )

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )

            last_logged_bucket = -1
            tail_lines: list[str] = []
            try:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    ctx.check_cancelled()
                    line = raw_line.strip()
                    if not line:
                        continue
                    tail_lines.append(line)
                    if len(tail_lines) > 25:
                        tail_lines.pop(0)

                    prog = parse_download_progress(line)
                    if prog is not None:
                        pct, speed = prog
                        bucket = int(pct // 10)
                        if bucket > last_logged_bucket or pct >= 100.0:
                            last_logged_bucket = bucket
                            speed_suffix = f" ({speed}/s)" if speed else ""
                            ctx.log(f"Download progress: {pct:.1f}%{speed_suffix}", stage=self.name)
                    elif line.startswith("[Merger]") or line.startswith("[ExtractAudio]"):
                        ctx.log(line, stage=self.name)
                rc = proc.wait()
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except Exception:
                        proc.kill()
                raise
            return rc, tail_lines

        used_aria2 = aria2_path is not None
        rc, tail_lines = _run_ytdlp(with_aria2=used_aria2)

        # Graceful automatic fallback to native yt-dlp if aria2c hits a CDN range/403 quirk
        if rc != 0 and used_aria2:
            ctx.log(
                "aria2c download failed; automatically retrying with native yt-dlp chunked downloader...",
                stage=self.name,
                level="WARNING",
            )
            used_aria2 = False
            rc, tail_lines = _run_ytdlp(with_aria2=False)

        if rc != 0:
            err_detail = " | ".join(tail_lines[-4:]) if tail_lines else f"yt-dlp exited with code {rc}"
            hint = ""
            if "412" in err_detail or "login" in err_detail.lower() or "cookie" in err_detail.lower():
                hint = " (Tip: select your browser in 'Browser Cookies' for 1080p/member-only Bilibili videos.)"
            raise PipelineError(f"Bilibili download failed: {err_detail}{hint}")

        # Clean up any stray yt-dlp temp files and find the merged video file
        downloaded: Path | None = None
        candidates = sorted(
            [
                p
                for p in ctx.paths.input_dir.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTS and p.name != "metadata.json"
            ],
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        if candidates:
            downloaded = candidates[0]

        if not downloaded or not downloaded.exists():
            raise PipelineError("yt-dlp finished but no supported video file was found in the job input folder.")

        # Validate the downloaded video with ffprobe and update job filename/metadata
        try:
            meta = probe_media(ctx.settings.resolved_ffprobe(), downloaded)
        except InvalidMediaError as exc:
            raise PipelineError(f"Downloaded Bilibili file is unreadable: {exc}") from exc

        if meta.get("has_audio") is False:
            raise MissingAudioStreamError(f"Downloaded video '{downloaded.name}' has no audio stream.")

        meta["source_url"] = url
        ctx.db.update_job(ctx.job_id, filename=downloaded.name, metadata=meta)

        size_mb = round(downloaded.stat().st_size / (1024 * 1024), 1)
        ctx.log(
            f"Downloaded '{downloaded.name}' ({size_mb} MB, {meta.get('duration_sec', '?')}s, "
            f"{meta.get('video_codec', '?')} {meta.get('width', '?')}x{meta.get('height', '?')}).",
            stage=self.name,
        )

        return StageResult(
            status="completed",
            output_path=downloaded,
            model_used="yt-dlp",
            metrics={
                "source_url": url,
                "filename": downloaded.name,
                "size_mb": size_mb,
                "duration_sec": meta.get("duration_sec"),
                "quality": quality,
            },
        )
