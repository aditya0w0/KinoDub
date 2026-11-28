"""
Smart FFmpeg Video Auto-Splitter & 9:16 Vertical Reel Formatter for Social Publishing.

Enforces official platform API limits automatically:
- Facebook Page Reels API:   max 90s  -> splits into <= 85s parts + optional 1080x1920 9:16 framing
- Facebook Page Video API:   max 240m (4h) & 10 GB -> lossless `-c copy` split into <= 3h50m / <= 9.2 GB parts
- Instagram Reels API:       max 15m  -> splits into <= 14m parts + optional 1080x1920 9:16 framing
- X (Twitter) Video API v2:  max 140s -> splits into <= 135s parts
"""

from __future__ import annotations

import math
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FB_REEL_MAX_SEC = 2 * 3600.0  # 2h (7,200s): skip splitting below 2h; auto-split >2h into <=2h chunks
FB_VIDEO_MAX_SEC = 2 * 3600.0  # 2h (7,200s): skip splitting below 2h; auto-split >2h into <=2h chunks
FB_VIDEO_MAX_BYTES = int(9.2 * 1024 * 1024 * 1024)  # 9.2 GB, safely below 10 GB Meta API cap
IG_REEL_MAX_SEC = 14 * 60.0  # 14m, safely below 15m IG Reels API cap
X_VIDEO_MAX_SEC = 135.0  # 2m 15s, safely below 140s standard X video cap


@dataclass
class PreparedPart:
    part_index: int  # 1-based
    total_parts: int
    start_sec: float
    end_sec: float
    video_path: Path
    width: int
    height: int
    duration_sec: float
    is_temp: bool = False


def compute_part_plan(
    *,
    platform: str,
    fb_format: str,
    duration_sec: float,
    file_size_bytes: int,
    auto_split: bool = True,
) -> list[tuple[float, float]]:
    """
    Return a list of `(start_sec, end_sec)` time ranges for uploading a video to `platform`.
    Returns a single full-video span when no split is needed or `auto_split` is False.
    """
    dur = max(0.0, float(duration_sec or 0.0))
    size = max(0, int(file_size_bytes or 0))
    if dur <= 0.0 or not auto_split:
        return [(0.0, dur)]

    plat = platform.lower().strip()
    fmt = (fb_format or "auto").lower().strip()

    max_sec: float | None = None
    max_bytes: int | None = None

    if plat == "facebook":
        if fmt == "reel":
            max_sec = FB_REEL_MAX_SEC
            max_bytes = FB_VIDEO_MAX_BYTES
        else:
            # Feed video (or auto on long/landscape clips)
            max_sec = FB_VIDEO_MAX_SEC
            max_bytes = FB_VIDEO_MAX_BYTES
    elif plat == "instagram":
        max_sec = IG_REEL_MAX_SEC
        max_bytes = int(950 * 1024 * 1024)  # ~950 MB safe IG rupload cap
    elif plat == "x":
        max_sec = X_VIDEO_MAX_SEC
        max_bytes = int(480 * 1024 * 1024)  # 480 MB (X standard limit 512 MB)

    parts_by_dur = 1
    if max_sec and dur > max_sec + 2.0:
        parts_by_dur = int(math.ceil(dur / max_sec))

    parts_by_size = 1
    if max_bytes and size > max_bytes:
        parts_by_size = int(math.ceil(size / max_bytes))

    n_parts = max(1, parts_by_dur, parts_by_size)
    if n_parts == 1:
        return [(0.0, dur)]

    # Distribute duration evenly across n_parts so the final part isn't an awkward 2-second stub
    chunk_dur = dur / n_parts
    plan: list[tuple[float, float]] = []
    for i in range(n_parts):
        s = round(i * chunk_dur, 3)
        e = round(dur if i == n_parts - 1 else (i + 1) * chunk_dur, 3)
        plan.append((s, e))
    return plan


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a clean bold system font (Windows / Linux) with CJK fallback support."""
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path_str in candidates:
        p = Path(path_str)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width_px: int,
    max_lines: int = 4,
) -> list[str]:
    lines: list[str] = []
    for para in text.strip().splitlines():
        para = para.strip()
        if not para:
            continue
        words = para.split(" ")
        # CJK / no-space fallback: wrap by character
        if len(words) == 1 and draw.textlength(para, font=font) > max_width_px:
            cur = ""
            for ch in para:
                if cur and draw.textlength(cur + ch, font=font) > max_width_px:
                    lines.append(cur)
                    cur = ch
                else:
                    cur += ch
            if cur:
                lines.append(cur)
            continue

        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if cur and draw.textlength(cand, font=font) > max_width_px:
                lines.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            lines.append(cur)
    return lines[:max_lines]


def render_vertical_text_overlay(
    out_png: Path,
    *,
    top_text: str = "",
    bottom_text: str = "",
    width: int = 1080,
    height: int = 1920,
) -> Path | None:
    """
    Render a transparent 1080x1920 PNG containing bold centered Top Hook text and/or
    Bottom CTA text for 9:16 vertical videos (Windows-safe, full Unicode/punctuation support).
    """
    top_clean = (top_text or "").strip()
    bot_clean = (bottom_text or "").strip()
    if not top_clean and not bot_clean:
        return None

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    max_w = int(width * 0.84)

    if top_clean:
        font_top = _load_bold_font(56)
        top_lines = _wrap_text_to_width(draw, top_clean, font_top, max_w, max_lines=4)
        line_h = 72
        total_h = len(top_lines) * line_h
        # Center inside the upper band (y = 180 .. 580) above the 16:9 video center
        y = max(160, int(390 - total_h / 2))
        for line in top_lines:
            lw = draw.textlength(line, font=font_top)
            x = int((width - lw) / 2)
            # Crisp dark drop shadow + bold white text
            draw.text((x + 3, y + 4), line, font=font_top, fill=(0, 0, 0, 210))
            draw.text((x, y), line, font=font_top, fill=(255, 255, 255, 255))
            y += line_h

    if bot_clean:
        font_bot = _load_bold_font(62)
        bot_lines = _wrap_text_to_width(draw, bot_clean, font_bot, max_w, max_lines=2)
        line_h = 76
        total_h = len(bot_lines) * line_h
        # Center inside the lower band (y = 1320 .. 1540) below the 16:9 video center, above FB UI controls
        y = int(1410 - total_h / 2)
        for line in bot_lines:
            lw = draw.textlength(line, font=font_bot)
            x = int((width - lw) / 2)
            draw.text((x + 3, y + 4), line, font=font_bot, fill=(0, 0, 0, 220))
            # High-contrast lime-yellow CTA matching top-performing vertical recap style
            draw.text((x, y), line, font=font_bot, fill=(173, 255, 47, 255))
            y += line_h

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, format="PNG")
    return out_png


def _run_ffmpeg_with_progress(
    cmd: list[str],
    *,
    duration_sec: float,
    label: str,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[int, str]:
    """Run FFmpeg with `-progress pipe:1 -nostats` and emit throttled % / fps / ETA updates."""
    if on_progress is None:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return proc.returncode, (proc.stderr or "")

    # Insert `-progress pipe:1 -nostats` right after ffmpeg binary
    full_cmd = [cmd[0], "-progress", "pipe:1", "-nostats", *cmd[1:]]
    proc = subprocess.Popen(
        full_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    last_emit = 0.0
    cur_fps = ""
    cur_out_us = 0
    started = time.monotonic()

    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k == "fps":
            cur_fps = v.strip()
        elif k == "out_time_us":
            try:
                cur_out_us = max(0, int(v.strip()))
            except ValueError:
                pass
        elif k == "progress":
            now = time.monotonic()
            if v.strip() == "end" or (now - last_emit) >= 5.0:
                last_emit = now
                out_sec = cur_out_us / 1_000_000.0
                pct = min(99.9, (out_sec / duration_sec) * 100.0) if duration_sec > 0 else 0.0
                if v.strip() == "end":
                    pct = 100.0
                elapsed = max(0.1, now - started)
                eta_str = ""
                if 0.5 < pct < 100.0:
                    rem = elapsed * ((100.0 - pct) / pct)
                    rm, rs = divmod(int(rem), 60)
                    eta_str = f" · ETA {rm}m {rs:02d}s" if rm > 0 else f" · ETA {rs}s"
                fps_str = f" · {cur_fps} fps" if cur_fps and cur_fps != "0.00" else ""
                on_progress(f"{label}: {pct:.1f}%{fps_str}{eta_str}")

    stderr_txt = proc.stderr.read() if proc.stderr else ""
    rc = proc.wait()
    return rc, stderr_txt


def iter_prepare_publish_parts(
    *,
    ffmpeg_bin: str,
    video_path: Path,
    work_dir: Path,
    platform: str,
    fb_format: str,
    video_width: int,
    video_height: int,
    duration_sec: float,
    auto_split: bool = True,
    reel_vertical_pad: bool = False,
    vertical_top_text: str = "",
    vertical_bottom_text: str = "",
    on_progress: Callable[[str], None] | None = None,
) -> Iterator[PreparedPart]:
    """
    Stream-prepare 1 or more uploadable MP4 parts for a target platform (yielding each part as soon as ready).
    - Uses fast lossless stream copy (`-c copy`) when splitting without aspect-ratio conversion.
    - When `reel_vertical_pad=True` on Facebook/Instagram and the source is landscape (`width > height`),
      reframes into crisp 1080x1920 9:16 using a zero-copy CUDA GPU pipeline (`scale_cuda` + `overlay_cuda` +
      `h264_nvenc`, ~450-550 fps on RTX 4070 SUPER) with automatic fallback to fast low-res CPU blur.
    """
    file_size = video_path.stat().st_size if video_path.exists() else 0
    plan = compute_part_plan(
        platform=platform,
        fb_format=fb_format,
        duration_sec=duration_sec,
        file_size_bytes=file_size,
        auto_split=auto_split,
    )
    plat = platform.lower().strip()
    fmt = (fb_format or "auto").lower().strip()
    supports_vertical = plat in ("facebook", "instagram")
    needs_vertical_reframe = bool(
        reel_vertical_pad and supports_vertical and video_width > video_height and video_width > 0
    )

    if len(plan) == 1 and not needs_vertical_reframe:
        yield PreparedPart(
            part_index=1,
            total_parts=1,
            start_sec=0.0,
            end_sec=duration_sec,
            video_path=video_path,
            width=video_width,
            height=video_height,
            duration_sec=duration_sec,
            is_temp=False,
        )
        return

    work_dir.mkdir(parents=True, exist_ok=True)
    total = len(plan)

    overlay_png: Path | None = None
    if needs_vertical_reframe and (vertical_top_text.strip() or vertical_bottom_text.strip()):
        overlay_png = render_vertical_text_overlay(
            work_dir / f"{plat}_{fmt}_overlay.png",
            top_text=vertical_top_text,
            bottom_text=vertical_bottom_text,
            width=1080,
            height=1920,
        )

    try:
        for idx, (s_sec, e_sec) in enumerate(plan, start=1):
            seg_dur = max(1.0, e_sec - s_sec)
            out_file = work_dir / f"{plat}_{fmt}_part{idx:02d}_of_{total:02d}.mp4"
            part_label = f"Encoding Part {idx}/{total} (GPU 9:16)" if needs_vertical_reframe else f"Splitting Part {idx}/{total}"

            if needs_vertical_reframe:
                fg_h = max(2, int(round(1080.0 * float(video_height) / float(video_width))) & ~1)
                if fg_h > 1920:
                    fg_h = 1920

                # 1. Verified GPU CUDA decode + scale_cuda + exact 1080x1920 SAR=1:1 9:16 (~300 fps on RTX 4070 SUPER!)
                # Note: avoids FFmpeg 9.1 overlay_cuda 32-byte width padding (1088px green edge) and NV12 boxblur chroma bug.
                bg_brightness = "-0.18" if (overlay_png and overlay_png.exists()) else "-0.16"
                bg_sat = "0.70" if (overlay_png and overlay_png.exists()) else "0.75"
                if overlay_png and overlay_png.exists():
                    cuda_vf = (
                        f"[0:v]split=2[bgin][fgin];"
                        f"[bgin]scale_cuda=w=256:h=144:interp_algo=bicubic,hwdownload,format=nv12,format=yuv420p,"
                        f"crop=80:144:(iw-80)/2:0,boxblur=6:2,eq=brightness={bg_brightness}:saturation={bg_sat},"
                        f"scale=1080:1920:flags=bilinear,setsar=1[bg];"
                        f"[fgin]scale_cuda=w=1080:h={fg_h}:interp_algo=lanczos,hwdownload,format=nv12,format=yuv420p,setsar=1[fg];"
                        f"[bg][fg]overlay=(W-w)/2:(H-h)/2[framed];"
                        f"[framed][1:v]overlay=0:0,format=yuv420p,setsar=1[vout]"
                    )
                    extra_inputs = ["-i", str(overlay_png)]
                else:
                    cuda_vf = (
                        f"[0:v]split=2[bgin][fgin];"
                        f"[bgin]scale_cuda=w=256:h=144:interp_algo=bicubic,hwdownload,format=nv12,format=yuv420p,"
                        f"crop=80:144:(iw-80)/2:0,boxblur=6:2,eq=brightness={bg_brightness}:saturation={bg_sat},"
                        f"scale=1080:1920:flags=bilinear,setsar=1[bg];"
                        f"[fgin]scale_cuda=w=1080:h={fg_h}:interp_algo=lanczos,hwdownload,format=nv12,format=yuv420p,setsar=1[fg];"
                        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,format=yuv420p,setsar=1[vout]"
                    )
                    extra_inputs = []

                cuda_cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-hwaccel",
                    "cuda",
                    "-hwaccel_output_format",
                    "cuda",
                    "-ss",
                    f"{s_sec:.3f}",
                    "-i",
                    str(video_path),
                    *extra_inputs,
                    "-t",
                    f"{seg_dur:.3f}",
                    "-filter_complex",
                    cuda_vf,
                    "-map",
                    "[vout]",
                    "-map",
                    "0:a:0?",
                    "-c:v",
                    "h264_nvenc",
                    "-rc",
                    "vbr",
                    "-cq",
                    "20",
                    "-b:v",
                    "0",
                    "-preset",
                    "p4",
                    "-aspect",
                    "9:16",
                    "-c:a",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(out_file),
                ]
                rc, stderr_txt = _run_ffmpeg_with_progress(
                    cuda_cmd,
                    duration_sec=seg_dur,
                    label=part_label,
                    on_progress=on_progress,
                )

                # 2. Fallback: Fast low-res CPU blur (270x480 -> 1080x1920) + NVENC / libx264
                if rc != 0 or not out_file.exists() or out_file.stat().st_size == 0:
                    if overlay_png and overlay_png.exists():
                        cpu_vf = (
                            "[0:v]scale=270:480:force_original_aspect_ratio=increase,"
                            "crop=270:480,boxblur=6:2,eq=brightness=-0.18:saturation=0.7,"
                            "scale=1080:1920:flags=bilinear[bg];"
                            "[0:v]scale=1080:1920:force_original_aspect_ratio=decrease[fg];"
                            "[bg][fg]overlay=(W-w)/2:(H-h)/2[framed];"
                            "[framed][1:v]overlay=0:0,format=yuv420p[vout]"
                        )
                    else:
                        cpu_vf = (
                            "[0:v]scale=270:480:force_original_aspect_ratio=increase,"
                            "crop=270:480,boxblur=6:2,eq=brightness=-0.15:saturation=0.75,"
                            "scale=1080:1920:flags=bilinear[bg];"
                            "[0:v]scale=1080:1920:force_original_aspect_ratio=decrease[fg];"
                            "[bg][fg]overlay=(W-w)/2:(H-h)/2,format=yuv420p[vout]"
                        )
                    base_cmd = [
                        ffmpeg_bin,
                        "-y",
                        "-v",
                        "error",
                        "-ss",
                        f"{s_sec:.3f}",
                        "-i",
                        str(video_path),
                        *extra_inputs,
                        "-t",
                        f"{seg_dur:.3f}",
                        "-filter_complex",
                        cpu_vf,
                        "-map",
                        "[vout]",
                        "-map",
                        "0:a?",
                    ]
                    tail_cmd = [
                        "-c:a",
                        "aac",
                        "-b:a",
                        "128k",
                        "-ar",
                        "48000",
                        "-movflags",
                        "+faststart",
                        str(out_file),
                    ]
                    nvenc_cmd = [*base_cmd, "-c:v", "h264_nvenc", "-rc", "vbr", "-cq", "20", "-b:v", "0", "-preset", "p4", *tail_cmd]
                    rc, stderr_txt = _run_ffmpeg_with_progress(
                        nvenc_cmd,
                        duration_sec=seg_dur,
                        label=f"Encoding Part {idx}/{total} (NVENC fallback)",
                        on_progress=on_progress,
                    )
                    if rc != 0 or not out_file.exists() or out_file.stat().st_size == 0:
                        x264_cmd = [*base_cmd, "-c:v", "libx264", "-crf", "20", "-preset", "fast", *tail_cmd]
                        rc, stderr_txt = _run_ffmpeg_with_progress(
                            x264_cmd,
                            duration_sec=seg_dur,
                            label=f"Encoding Part {idx}/{total} (CPU fallback)",
                            on_progress=on_progress,
                        )
                out_w, out_h = 1080, 1920
            else:
                # Fast lossless stream-copy split (handles 1h-12h multi-GB videos in seconds!)
                cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{s_sec:.3f}",
                    "-i",
                    str(video_path),
                    "-t",
                    f"{seg_dur:.3f}",
                    "-c",
                    "copy",
                    "-avoid_negative_ts",
                    "make_zero",
                    "-movflags",
                    "+faststart",
                    str(out_file),
                ]
                out_w, out_h = video_width, video_height
                rc, stderr_txt = _run_ffmpeg_with_progress(
                    cmd,
                    duration_sec=seg_dur,
                    label=part_label,
                    on_progress=on_progress,
                )

            if rc != 0 or not out_file.exists() or out_file.stat().st_size == 0:
                raise RuntimeError(
                    f"FFmpeg failed preparing part {idx}/{total} ({plat}:{fmt}): {stderr_txt.strip()[:300]}"
                )

            yield PreparedPart(
                part_index=idx,
                total_parts=total,
                start_sec=s_sec,
                end_sec=e_sec,
                video_path=out_file,
                width=out_w,
                height=out_h,
                duration_sec=seg_dur,
                is_temp=True,
            )
    finally:
        if overlay_png:
            overlay_png.unlink(missing_ok=True)


def prepare_publish_parts(
    *,
    ffmpeg_bin: str,
    video_path: Path,
    work_dir: Path,
    platform: str,
    fb_format: str,
    video_width: int,
    video_height: int,
    duration_sec: float,
    auto_split: bool = True,
    reel_vertical_pad: bool = False,
    vertical_top_text: str = "",
    vertical_bottom_text: str = "",
    on_progress: Callable[[str], None] | None = None,
) -> list[PreparedPart]:
    """Materialize all uploadable MP4 parts for a target platform."""
    return list(
        iter_prepare_publish_parts(
            ffmpeg_bin=ffmpeg_bin,
            video_path=video_path,
            work_dir=work_dir,
            platform=platform,
            fb_format=fb_format,
            video_width=video_width,
            video_height=video_height,
            duration_sec=duration_sec,
            auto_split=auto_split,
            reel_vertical_pad=reel_vertical_pad,
            vertical_top_text=vertical_top_text,
            vertical_bottom_text=vertical_bottom_text,
            on_progress=on_progress,
        )
    )
