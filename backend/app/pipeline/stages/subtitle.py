"""
Stage 9 & 10: Dracin-Optimized Subtitle Engine and Multi-Format Export (SRT, VTT, TXT).

Subtitle Engine principles:
- Never blindly split sentences on fixed character counts.
- Prefer natural clause/sentence boundaries while respecting max_chars_per_line & max_duration_sec.
- Preserve short emotional interjections (哼, 啊, 哎, 嗯).
- Never merge segments from different speakers.
- Preserve original Chinese transcript side-by-side with Indonesian translation.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from app.pipeline.base import PipelineStage, StageContext, StageResult, read_json, write_json_atomic

_SENTENCE_BREAK_RE = re.compile(r"(?<=[。！？!?\.\n])\s*")
_CLAUSE_BREAK_RE = re.compile(r"(?<=[，、；：,;—])\s*")
_SRT_TS_RE = re.compile(
    r"^(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})$"
)


class SRTParseError(ValueError):
    """Raised when raw SRT text contains a syntax or timestamp error."""

    def __init__(self, line_number: int, message: str):
        super().__init__(f"Line {line_number}: {message}")
        self.line_number = line_number
        self.message = message


def parse_srt_strict(content: str) -> list[dict[str, Any]]:
    """
    Strictly parse SRT subtitle text.
    Raises SRTParseError(line_number, message) on malformed block/timestamp syntax.
    """
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    n = len(lines)
    i = 0
    blocks: list[dict[str, Any]] = []

    while i < n:
        # Skip blank separator lines
        while i < n and not lines[i].strip():
            i += 1
        if i >= n:
            break

        idx_line_no = i + 1
        idx_text = lines[i].strip().lstrip("\ufeff")
        if not idx_text.isdigit():
            raise SRTParseError(idx_line_no, f"Expected numeric subtitle index, got '{idx_text}'.")
        i += 1

        if i >= n or not lines[i].strip():
            raise SRTParseError(idx_line_no + 1, "Missing timestamp line after subtitle index.")

        ts_line_no = i + 1
        ts_text = lines[i].strip()
        m = _SRT_TS_RE.match(ts_text)
        if not m:
            raise SRTParseError(
                ts_line_no,
                f"Malformed timestamp '{ts_text}'. Expected 'HH:MM:SS,mmm --> HH:MM:SS,mmm'.",
            )
        h1, m1, s1, ms1, h2, m2, s2, ms2 = (int(g) for g in m.groups())
        if m1 >= 60 or s1 >= 60 or m2 >= 60 or s2 >= 60:
            raise SRTParseError(ts_line_no, f"Minutes/seconds out of range in '{ts_text}'.")
        start_ms = ((h1 * 60 + m1) * 60 + s1) * 1000 + ms1
        end_ms = ((h2 * 60 + m2) * 60 + s2) * 1000 + ms2
        if end_ms <= start_ms:
            raise SRTParseError(ts_line_no, f"End timestamp must be greater than start timestamp in '{ts_text}'.")
        i += 1

        text_lines: list[str] = []
        while i < n and lines[i].strip():
            text_lines.append(lines[i].rstrip())
            i += 1
        if not text_lines:
            raise SRTParseError(ts_line_no + 1, "Empty subtitle text block.")

        blocks.append(
            {
                "index": len(blocks),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": "\n".join(text_lines),
            }
        )

    if not blocks:
        raise SRTParseError(1, "SRT content contains no subtitle blocks.")
    return blocks


def format_srt_timestamp(ms: int) -> str:
    ms = max(0, int(ms))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def format_vtt_timestamp(ms: int) -> str:
    return format_srt_timestamp(ms).replace(",", ".")


def format_ass_timestamp(ms: int) -> str:
    ms = max(0, int(ms))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    centis = millis // 10
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centis:02d}"


def _escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\r\n", "\n")
        .replace("\n", r"\N")
    )


_RAW_SPEAKER_ID_RE = re.compile(r"^(?:speaker[_\-\s]*\d+|spk[_\-\s]*\d+)$", re.IGNORECASE)


def _format_speaker_prefix(speaker: Any, *, include_speaker: bool) -> str:
    """Format a human-readable speaker tag; never burn raw machine IDs like '[speaker_0]'."""
    if not include_speaker or not speaker:
        return ""
    s = str(speaker).strip()
    if not s or _RAW_SPEAKER_ID_RE.match(s):
        return ""
    return f"[{s}] "


def render_ass(
    segments: list[dict[str, Any]],
    *,
    mode: str = "id",
    max_chars_per_line: int = 42,
    include_speaker: bool = False,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    style: dict[str, Any] | None = None,
) -> str:
    """
    Generate a resolution-aware, fansub-styled .ass subtitle file.
    - Adapts default font size & bottom margin to actual video width/height (9:16 vertical & 16:9 horizontal).
    - Supports optional style overrides: font_size, margin_v, outline, box_opacity, position.
    - 'id': Indonesian bottom-centered; 'bilingual': ZH stacked cleanly above ID.
    """
    st = style or {}
    res_x = max(320, int(play_res_x or 1920))
    res_y = max(240, int(play_res_y or 1080))
    is_vertical = res_y > res_x

    # Scale defaults AND user 1080p-normalized overrides cleanly against video height
    # so 720p / 1080p / 4K / 9:16 all have identical comfortable visual proportions.
    scale = res_y / 1080.0
    base_font_1080 = float(st.get("font_size") or (46 if is_vertical else 54))
    id_font = max(16, int(round(base_font_1080 * scale)))
    zh_font = max(14, int(round(id_font * 0.78)))

    if st.get("margin_v_pct") is not None:
        pct = max(2.0, min(35.0, float(st["margin_v_pct"])))
        margin_v_id = max(10, int(round(res_y * (pct / 100.0))))
    elif st.get("margin_v") is not None:
        margin_v_id = max(10, int(round(float(st["margin_v"]) * scale)))
    else:
        # Default safe zone: ~12% of video height (130px at 1080p) to clear letterbox bars & mobile/X seekbars
        margin_v_id = max(10, int(round(res_y * 0.12)))
    margin_v_zh = margin_v_id + int(round(id_font * 1.45))
    margin_lr = max(20, int(round(res_x * (0.06 if is_vertical else 0.04))))

    base_outline_1080 = float(st.get("outline") if st.get("outline") is not None else 2.5)
    outline = max(1.0, round(base_outline_1080 * scale, 1))
    box_opacity = float(st.get("box_opacity") if st.get("box_opacity") is not None else 0.45)
    # ASS alpha: 00 = opaque, FF = transparent
    alpha_hex = f"{max(0, min(255, int(round((1.0 - max(0.0, min(1.0, box_opacity))) * 255)))):02X}"
    back_colour = f"&H{alpha_hex}000000"
    border_style = 3 if box_opacity >= 0.65 else 1
    shadow = 0.0 if border_style == 3 else max(0.8, round(1.0 * scale, 1))
    pos = str(st.get("position", "bottom")).lower()
    alignment = 8 if pos == "top" else (5 if pos == "center" else 2)

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {res_x}",
            f"PlayResY: {res_y}",
            "ScaledBorderAndShadow: yes",
            "WrapStyle: 0",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: ID,Arial,{id_font},&H00FFFFFF,&H000000FF,&H00141414,{back_colour},1,0,0,0,100,100,0,0,{border_style},{outline:.1f},{shadow:.1f},{alignment},{margin_lr},{margin_lr},{margin_v_id},1",
            f"Style: ZH,Microsoft YaHei,{zh_font},&H00B4E6FF,&H000000FF,&H00141414,{back_colour},0,0,0,0,100,100,0,0,{border_style},{max(1.0, outline - 0.5):.1f},{max(0.0, shadow - 0.3):.1f},{alignment},{margin_lr},{margin_lr},{margin_v_zh},1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    events: list[str] = []
    for seg in segments:
        s_ms = max(0, int(seg["start_ms"]))
        e_ms = int(seg["end_ms"])
        if e_ms <= s_ms:
            e_ms = s_ms + 80
        start_ts = format_ass_timestamp(s_ms)
        end_ts = format_ass_timestamp(e_ms)
        spk = _format_speaker_prefix(seg.get("speaker"), include_speaker=include_speaker)

        id_raw = (seg.get("id_text") if "id_text" in seg else seg.get("text_translated")) or ""
        zh_raw = (seg.get("zh_text") if "zh_text" in seg else seg.get("text_zh")) or ""
        id_raw = id_raw.strip() or zh_raw.strip()
        zh_raw = zh_raw.strip()

        if mode == "bilingual" and zh_raw:
            zh_wrapped = wrap_subtitle_lines(zh_raw, max_chars_per_line=max_chars_per_line)
            events.append(f"Dialogue: 0,{start_ts},{end_ts},ZH,,0,0,0,,{_escape_ass_text(zh_wrapped)}")

        if id_raw:
            id_wrapped = wrap_subtitle_lines(f"{spk}{id_raw}", max_chars_per_line=max_chars_per_line)
            events.append(f"Dialogue: 1,{start_ts},{end_ts},ID,,0,0,0,,{_escape_ass_text(id_wrapped)}")

    return header + "\n" + "\n".join(events) + "\n"


def wrap_subtitle_lines(text: str, *, max_chars_per_line: int = 42, max_lines: int = 2) -> str:
    """Wrap subtitle text cleanly at word or clause boundaries without awkward mid-word breaks."""
    clean = " ".join((text or "").strip().split())
    if not clean or len(clean) <= max_chars_per_line:
        return clean

    # Try balanced 2-line split near midpoint on whitespace or punctuation
    words = clean.split(" ")
    if len(words) > 1:
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip() if current else word
            if len(candidate) <= max_chars_per_line or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
                if len(lines) == max_lines - 1:
                    break
        if current:
            # Append any remaining words if we hit max_lines
            consumed = sum(len(l.split(" ")) for l in lines) + len(current.split(" "))
            if consumed < len(words):
                current = " ".join([current, *words[consumed:]])
            lines.append(current)
        return "\n".join(lines[:max_lines])

    # CJK (no spaces): split near midpoint preferring punctuation
    mid = len(clean) // 2
    for offset in range(0, min(8, mid)):
        for pos in (mid - offset, mid + offset):
            if 0 < pos < len(clean) and clean[pos - 1] in "，。！？、；：":
                return clean[:pos] + "\n" + clean[pos:]
    return clean[:max_chars_per_line] + "\n" + clean[max_chars_per_line:]


def _distribute_zh_across_chunks(text_zh: str, grouped: list[str]) -> list[str]:
    """
    Proportionally distribute Chinese source sentences/clauses across N split subtitle cues
    so secondary split cues never end up with an empty `text_zh`.
    """
    n = len(grouped)
    if n <= 1 or not text_zh:
        return [text_zh] + [""] * max(0, n - 1)

    zh_parts = [p.strip() for p in _SENTENCE_BREAK_RE.split(text_zh) if p.strip()]
    if len(zh_parts) < n:
        zh_parts = [p.strip() for p in _CLAUSE_BREAK_RE.split(text_zh) if p.strip()]

    if len(zh_parts) == n:
        return zh_parts

    total_en = max(1, sum(len(g) for g in grouped))
    en_cum = []
    running = 0
    for g in grouped:
        running += len(g)
        en_cum.append(running / total_en)

    if len(zh_parts) > n:
        total_zh = max(1, sum(len(p) for p in zh_parts))
        buckets: list[list[str]] = [[] for _ in range(n)]
        zh_running = 0
        bucket_idx = 0
        for p_idx, part in enumerate(zh_parts):
            remaining_parts = len(zh_parts) - p_idx
            remaining_buckets = n - bucket_idx
            # Ensure every remaining bucket gets at least one Chinese part
            if buckets[bucket_idx] and bucket_idx < n - 1:
                if remaining_parts <= remaining_buckets - 1:
                    bucket_idx += 1
                else:
                    mid_frac = (zh_running + len(part) * 0.5) / total_zh
                    if mid_frac > en_cum[bucket_idx]:
                        bucket_idx += 1
            buckets[bucket_idx].append(part)
            zh_running += len(part)
        return ["".join(b) for b in buckets]

    # Fewer Chinese clauses than English chunks: slice proportionally by characters
    total_zh = len(text_zh)
    slices: list[str] = []
    prev = 0
    for i in range(n):
        end = total_zh if i == n - 1 else min(total_zh, max(prev, int(round(total_zh * en_cum[i]))))
        slices.append(text_zh[prev:end].strip())
        prev = end
    return slices


def split_segment_naturally(
    seg: dict[str, Any],
    *,
    max_chars_per_block: int = 84,
    max_duration_ms: int = 6500,
) -> list[dict[str, Any]]:
    """
    Split an overly long subtitle block along natural sentence/clause boundaries
    with proportional timestamp interpolation. Never drops short utterances.
    """
    text_id = (seg.get("text_translated") or "").strip()
    text_zh = (seg.get("text_zh") or "").strip()
    dur = max(1, int(seg["end_ms"]) - int(seg["start_ms"]))

    primary_text = text_id or text_zh
    if len(primary_text) <= max_chars_per_block and dur <= max_duration_ms:
        return [seg]

    # Prefer splitting at sentence boundaries first, then clause boundaries
    parts = [p.strip() for p in _SENTENCE_BREAK_RE.split(primary_text) if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in _CLAUSE_BREAK_RE.split(primary_text) if p.strip()]
    if len(parts) <= 1:
        return [seg]

    # Regroup tiny fragments so subtitles stay readable
    grouped: list[str] = []
    for part in parts:
        if grouped and len(grouped[-1]) + 1 + len(part) <= max_chars_per_block:
            grouped[-1] = f"{grouped[-1]} {part}".strip()
        else:
            grouped.append(part)

    if len(grouped) <= 1:
        return [seg]

    zh_slices = _distribute_zh_across_chunks(text_zh, grouped)
    total_chars = max(1, sum(len(g) for g in grouped))
    start_ms = int(seg["start_ms"])
    cursor = start_ms
    out: list[dict[str, Any]] = []

    for i, chunk_text in enumerate(grouped):
        frac = len(chunk_text) / total_chars
        chunk_end = int(seg["end_ms"]) if i == len(grouped) - 1 else min(int(seg["end_ms"]), cursor + max(600, int(round(dur * frac))))
        zh_slice = zh_slices[i] if i < len(zh_slices) else ""
        out.append(
            {
                **seg,
                "start_ms": cursor,
                "end_ms": max(cursor + 200, chunk_end),
                "text_zh": zh_slice,
                "text_translated": chunk_text if text_id else "",
            }
        )
        cursor = max(cursor + 200, chunk_end)
    return out


def smooth_subtitle_timings(
    segments: list[dict[str, Any]],
    *,
    target_cps: float = 17.0,
    min_duration_ms: int = 1100,
    short_interjection_min_ms: int = 850,
    lead_in_ms: int = 60,
    tail_linger_ms: int = 380,
    max_extra_linger_ms: int = 1800,
    max_duration_ms: int = 6500,
    min_gap_ms: int = 40,
    close_gap_threshold_ms: int = 260,
) -> list[dict[str, Any]]:
    """
    Apply broadcast/fansub natural reading-speed timing (Netflix / Aegisub style):
    - Forced alignment snaps end_ms to the exact final Chinese syllable (often 0.25s-0.80s),
      which makes Indonesian/English translations flash off-screen unnaturally fast.
    - Extends each subtitle into available silence to meet comfortable reading speed (~17 CPS)
      and minimum display duration (>= 1.1s dialogue / >= 0.85s short interjections),
      adds a gentle 60ms lead-in and 380ms tail linger, and bridges tiny (<260ms) flicker gaps
      while strictly guaranteeing zero overlaps (min 40ms gap).
    """
    if not segments:
        return []

    items = [dict(seg) for seg in segments]
    n = len(items)

    # First pass: sanitize baseline monotonic timestamps
    for i in range(n):
        s_ms = max(0, int(items[i]["start_ms"]))
        e_ms = max(s_ms + 200, int(items[i]["end_ms"]))
        if i > 0 and s_ms < items[i - 1]["end_ms"]:
            items[i - 1]["end_ms"] = max(items[i - 1]["start_ms"] + 200, s_ms)
        items[i]["start_ms"] = s_ms
        items[i]["end_ms"] = e_ms

    # Second pass: compute natural lead-in + reading-speed linger clamped to available silence
    for i in range(n):
        cur = items[i]
        orig_start = int(cur["start_ms"])
        orig_end = int(cur["end_ms"])
        speech_dur = max(200, orig_end - orig_start)

        prev_end = int(items[i - 1]["end_ms"]) if i > 0 else 0
        next_start = int(items[i + 1]["start_ms"]) if i + 1 < n else None

        # Gentle lead-in so viewers register the subtitle right as dialogue starts
        if i == 0:
            new_start = max(0, orig_start - lead_in_ms)
        else:
            new_start = max(prev_end + min_gap_ms, orig_start - lead_in_ms)
            new_start = min(new_start, orig_start)

        txt = (
            cur.get("id_text")
            if "id_text" in cur
            else cur.get("text_translated")
        ) or cur.get("zh_text") or cur.get("text_zh") or ""
        char_len = len(" ".join(str(txt).split()))

        base_min = short_interjection_min_ms if char_len <= 6 else min_duration_ms
        cps_needed_ms = int(round((char_len / max(8.0, target_cps)) * 1000.0)) + 320
        desired_dur = max(speech_dur + tail_linger_ms, base_min, cps_needed_ms)

        # Cap extension so short utterances don't hang forever in long silent pauses
        max_allowed_dur = min(max_duration_ms, max(speech_dur + max_extra_linger_ms, base_min + 600))
        desired_dur = min(desired_dur, max_allowed_dur)

        new_end = new_start + desired_dur

        # Strictly clamp before the next subtitle (never overlap!)
        if next_start is not None:
            hard_limit = next_start - min_gap_ms
            if hard_limit <= new_start + 200:
                new_end = max(new_start + 200, min(orig_end, next_start))
            else:
                new_end = min(new_end, hard_limit)
                # Bridge tiny flicker gaps (<= 260ms) so consecutive lines flow smoothly
                remaining_gap = next_start - new_end
                if 0 < remaining_gap <= close_gap_threshold_ms:
                    new_end = hard_limit

        cur["start_ms"] = new_start
        cur["end_ms"] = max(new_start + 200, new_end)

    return items


def build_working_subtitles(
    segments: list[dict[str, Any]],
    *,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
    max_duration_sec: float = 6.5,
) -> list[dict[str, Any]]:
    max_block_chars = max_chars_per_line * max_lines
    max_dur_ms = int(max_duration_sec * 1000)

    expanded: list[dict[str, Any]] = []
    for seg in segments:
        expanded.extend(
            split_segment_naturally(seg, max_chars_per_block=max_block_chars, max_duration_ms=max_dur_ms)
        )

    # Ensure strictly monotonic non-overlapping timestamps while preserving pauses
    final: list[dict[str, Any]] = []
    for idx, seg in enumerate(expanded):
        s_ms = max(0, int(seg["start_ms"]))
        e_ms = max(s_ms + 250, int(seg["end_ms"]))
        if final and s_ms < final[-1]["end_ms"]:
            # Trim previous end slightly instead of shifting speech onset late
            final[-1]["end_ms"] = max(final[-1]["start_ms"] + 200, s_ms)
        final.append(
            {
                "id": idx + 1,
                "start_ms": s_ms,
                "end_ms": e_ms,
                "speaker": seg.get("speaker"),
                "character_id": seg.get("character_id"),
                "speaker_confidence": seg.get("speaker_confidence"),
                "is_overlap": bool(seg.get("is_overlap", False)),
                "emotion": seg.get("emotion"),
                "emotion_meta": seg.get("emotion_meta") or {},
                "dub_audio_path": seg.get("dub_audio_path"),
                "text_zh": (seg.get("text_zh") or "").strip(),
                "text_translated": (seg.get("text_translated") or "").strip(),
                "uncertain": bool(seg.get("uncertain", False)),
                "bleed_suspected": bool(seg.get("bleed_suspected", False)),
                "selected_source": seg.get("selected_source", "original"),
            }
        )
    return smooth_subtitle_timings(final, max_duration_ms=max_dur_ms)


def render_srt(
    segments: list[dict[str, Any]],
    *,
    field: str = "text_translated",
    max_chars_per_line: int = 42,
    include_speaker: bool = False,
    bilingual: bool = False,
) -> str:
    blocks: list[str] = []
    idx = 1
    for seg in segments:
        primary = (seg.get(field) or seg.get("text_zh") or "").strip()
        if not primary:
            continue
        spk = _format_speaker_prefix(seg.get("speaker"), include_speaker=include_speaker)
        body = wrap_subtitle_lines(f"{spk}{primary}", max_chars_per_line=max_chars_per_line)
        if bilingual and seg.get("text_zh") and field != "text_zh":
            body = f"{body}\n{seg['text_zh'].strip()}"
        blocks.append(
            f"{idx}\n"
            f"{format_srt_timestamp(seg['start_ms'])} --> {format_srt_timestamp(seg['end_ms'])}\n"
            f"{body}"
        )
        idx += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def render_vtt(
    segments: list[dict[str, Any]],
    *,
    field: str = "text_translated",
    max_chars_per_line: int = 42,
    include_speaker: bool = True,
) -> str:
    blocks = ["WEBVTT"]
    for seg in segments:
        primary = (seg.get(field) or seg.get("text_zh") or "").strip()
        if not primary:
            continue
        spk = f"<v {seg['speaker']}>" if include_speaker and seg.get("speaker") else ""
        body = wrap_subtitle_lines(primary, max_chars_per_line=max_chars_per_line)
        blocks.append(
            f"{format_vtt_timestamp(seg['start_ms'])} --> {format_vtt_timestamp(seg['end_ms'])}\n"
            f"{spk}{body}"
        )
    return "\n\n".join(blocks) + "\n"


def render_txt(
    segments: list[dict[str, Any]],
    *,
    field: str = "text_translated",
    include_timestamps: bool = True,
    include_speaker: bool = True,
) -> str:
    lines: list[str] = []
    for seg in segments:
        text = (seg.get(field) or seg.get("text_zh") or "").strip()
        if not text:
            continue
        prefix = ""
        if include_timestamps:
            prefix += f"[{format_srt_timestamp(seg['start_ms'])} - {format_srt_timestamp(seg['end_ms'])}] "
        if include_speaker and seg.get("speaker"):
            prefix += f"{seg['speaker']}: "
        lines.append(f"{prefix}{text}")
    return "\n".join(lines) + ("\n" if lines else "")


class SubtitleGenerationStage(PipelineStage):
    name = "subtitle_generation"

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()
        max_chars = int(ctx.config.get("max_chars_per_line", 42))
        max_duration_sec = float(ctx.config.get("max_subtitle_duration_sec", 6.5))

        if ctx.paths.translation_raw_file.exists():
            raw = read_json(ctx.paths.translation_raw_file)
            input_segments = raw.get("segments", [])
        else:
            if ctx.paths.aligned_file.exists():
                src_file = ctx.paths.aligned_file
            elif bool(ctx.config.get("enable_diarization", False)) and ctx.paths.asr_diarized_file.exists():
                src_file = ctx.paths.asr_diarized_file
            else:
                src_file = ctx.paths.asr_raw_file
            raw = read_json(src_file)
            input_segments = [
                {
                    "index": s["index"],
                    "start_ms": s["start_ms"],
                    "end_ms": s["end_ms"],
                    "speaker": s.get("speaker"),
                    "character_id": s.get("character_id"),
                    "speaker_confidence": s.get("speaker_confidence"),
                    "is_overlap": bool(s.get("is_overlap", False)),
                    "emotion": s.get("emotion"),
                    "emotion_meta": s.get("emotion_meta") or {},
                    "text_zh": s["text"],
                    "text_translated": "",
                    "uncertain": s.get("uncertain", False),
                    "selected_source": s.get("selected_source", "original"),
                }
                for s in raw.get("segments", [])
            ]

        working = build_working_subtitles(
            input_segments,
            max_chars_per_line=max_chars,
            max_duration_sec=max_duration_sec,
        )

        payload = {
            "max_chars_per_line": max_chars,
            "max_subtitle_duration_sec": max_duration_sec,
            "segment_count": len(working),
            "segments": working,
        }
        write_json_atomic(ctx.paths.subtitles_working_file, payload)

        # Persist segments atomically into SQLite with ASR candidates & bleed metadata
        asr_candidates_by_text: dict[str, dict[str, Any]] = {}
        bleed_by_text: dict[str, bool] = {}
        if ctx.paths.asr_raw_file.exists():
            asr_raw = read_json(ctx.paths.asr_raw_file)
            for s in asr_raw.get("segments", []):
                cands = s.get("candidates") or {}
                txt_key = s.get("text", "")
                bleed_by_text[txt_key] = bool(s.get("bleed_suspected", False))
                asr_candidates_by_text[txt_key] = {
                    "orig": cands.get("original"),
                    "tiger": cands.get("tiger") or cands.get("separated"),
                    "roformer": cands.get("roformer"),
                    "secondary": cands.get("secondary"),
                    "judge_reason": s.get("uncertainty_reason") or s.get("selected_source"),
                    "acoustic": s.get("acoustic"),
                    "laya_decision": s.get("laya_decision"),
                    "singing_warning": bool(s.get("singing_warning", False)),
                    "p_singing": s.get("p_singing"),
                    "p_speech": s.get("p_speech"),
                    "singing_ratio": s.get("singing_ratio"),
                    "singing_text_tiebreaker": s.get("singing_text_tiebreaker"),
                }

        db_segments = [
            {
                "start_ms": seg["start_ms"],
                "end_ms": seg["end_ms"],
                "zh_text": seg["text_zh"],
                "id_text": seg["text_translated"],
                "speaker": seg.get("speaker"),
                "character_id": seg.get("character_id"),
                "speaker_confidence": seg.get("speaker_confidence"),
                "is_overlap": bool(seg.get("is_overlap", False)),
                "emotion": seg.get("emotion"),
                "emotion_meta": seg.get("emotion_meta") or {},
                "dub_audio_path": seg.get("dub_audio_path"),
                "is_uncertain": bool(seg.get("uncertain", False)),
                "bleed_suspected": bool(seg.get("bleed_suspected", bleed_by_text.get(seg["text_zh"], False))),
                "edited": False,
                "asr_candidates": asr_candidates_by_text.get(seg["text_zh"], {}),
            }
            for seg in working
        ]
        ctx.db.replace_job_segments(ctx.job_id, db_segments)

        ctx.log(f"Generated {len(working)} synchronized subtitle segment(s).", stage=self.name)
        return StageResult(
            status="completed",
            output_path=ctx.paths.subtitles_working_file,
            metrics={"subtitle_count": len(working)},
        )


def export_all_formats(
    segments: list[dict[str, Any]],
    exports_dir: Path,
    *,
    max_chars_per_line: int = 42,
    hardsub_mode: str = "id",
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    hardsub_style: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Generate translated & original SRT, VTT, TXT, and resolution-aware ASS exports on disk."""
    exports_dir.mkdir(parents=True, exist_ok=True)

    # Normalize segment dict keys so both SQLite-shaped and working-JSON-shaped lists work seamlessly
    norm_segs = [
        {
            **seg,
            "text_zh": seg.get("zh_text", seg.get("text_zh", "")),
            "text_translated": seg.get("id_text", seg.get("text_translated", "")),
        }
        for seg in segments
    ]

    files: dict[str, Path] = {
        "srt_id": exports_dir / "subtitles_id.srt",
        "srt_zh": exports_dir / "subtitles_zh.srt",
        "srt_bilingual": exports_dir / "subtitles_bilingual.srt",
        "vtt_id": exports_dir / "subtitles_id.vtt",
        "vtt_zh": exports_dir / "subtitles_zh.vtt",
        "txt_id": exports_dir / "transcript_id.txt",
        "txt_zh": exports_dir / "transcript_zh.txt",
        "ass_id": exports_dir / "subtitles_id.ass",
        "ass_bilingual": exports_dir / "subtitles_bilingual.ass",
        "ass_final": exports_dir / "final.ass",
    }
    srt_id_txt = render_srt(norm_segs, field="text_translated", max_chars_per_line=max_chars_per_line)
    srt_zh_txt = render_srt(norm_segs, field="text_zh", max_chars_per_line=max_chars_per_line)
    srt_bi_txt = render_srt(norm_segs, field="text_translated", max_chars_per_line=max_chars_per_line, bilingual=True)
    vtt_id_txt = render_vtt(norm_segs, field="text_translated", max_chars_per_line=max_chars_per_line)
    vtt_zh_txt = render_vtt(norm_segs, field="text_zh", max_chars_per_line=max_chars_per_line)

    files["srt_id"].write_text(srt_id_txt, encoding="utf-8")
    files["srt_zh"].write_text(srt_zh_txt, encoding="utf-8")
    files["srt_bilingual"].write_text(srt_bi_txt, encoding="utf-8")
    files["vtt_id"].write_text(vtt_id_txt, encoding="utf-8")
    files["vtt_zh"].write_text(vtt_zh_txt, encoding="utf-8")
    files["txt_id"].write_text(render_txt(norm_segs, field="text_translated"), encoding="utf-8")
    files["txt_zh"].write_text(render_txt(norm_segs, field="text_zh"), encoding="utf-8")

    # Also write concise aliases requested by API spec (id.srt, zh.srt, bilingual.srt, id.vtt)
    (exports_dir / "id.srt").write_text(srt_id_txt, encoding="utf-8")
    (exports_dir / "zh.srt").write_text(srt_zh_txt, encoding="utf-8")
    (exports_dir / "bilingual.srt").write_text(srt_bi_txt, encoding="utf-8")
    (exports_dir / "id.vtt").write_text(vtt_id_txt, encoding="utf-8")

    ass_id_content = render_ass(
        norm_segs,
        mode="id",
        max_chars_per_line=max_chars_per_line,
        play_res_x=play_res_x,
        play_res_y=play_res_y,
        style=hardsub_style,
    )
    ass_bi_content = render_ass(
        norm_segs,
        mode="bilingual",
        max_chars_per_line=max_chars_per_line,
        play_res_x=play_res_x,
        play_res_y=play_res_y,
        style=hardsub_style,
    )
    files["ass_id"].write_text(ass_id_content, encoding="utf-8")
    files["ass_bilingual"].write_text(ass_bi_content, encoding="utf-8")
    files["ass_final"].write_text(
        ass_bi_content if hardsub_mode == "bilingual" else ass_id_content,
        encoding="utf-8",
    )
    return files


class ExportStage(PipelineStage):
    name = "export"

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()
        db_segs = ctx.db.get_job_segments(ctx.job_id)
        working = read_json(ctx.paths.subtitles_working_file) if ctx.paths.subtitles_working_file.exists() else {}
        segments = db_segs or working.get("segments", [])
        max_chars = int(working.get("max_chars_per_line", ctx.config.get("max_chars_per_line", 42)))
        hardsub_mode = str(ctx.config.get("hardsub_mode", "id"))

        meta = read_json(ctx.paths.metadata_file) if ctx.paths.metadata_file.exists() else {}
        play_res_x = int(meta.get("width") or 1920)
        play_res_y = int(meta.get("height") or 1080)
        job_row = ctx.db.get_job(ctx.job_id) or {}
        hardsub_style = job_row.get("hardsub_style") or ctx.config.get("hardsub_style")

        exported = export_all_formats(
            segments,
            ctx.paths.exports_dir,
            max_chars_per_line=max_chars,
            hardsub_mode=hardsub_mode,
            play_res_x=play_res_x,
            play_res_y=play_res_y,
            hardsub_style=hardsub_style,
        )
        ctx.log(
            f"Exported {len(exported)} subtitle/transcript files (SRT, VTT, TXT, ASS {play_res_x}x{play_res_y}) to disk.",
            stage=self.name,
        )
        return StageResult(
            status="completed",
            output_path=exported["srt_id"],
            metrics={"exported_files": {k: v.name for k, v in exported.items()}},
        )
