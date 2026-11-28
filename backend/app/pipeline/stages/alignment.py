"""Stage 7: Optional Forced Alignment (Qwen3-ForcedAligner-0.6B) operating on existing Chinese transcript."""

from __future__ import annotations

import math
import time
from typing import Any

import soundfile as sf

from app.pipeline.base import PipelineStage, StageContext, StageResult, format_eta, read_json, write_json_atomic
from app.pipeline.stages.asr import slice_wav_chunk
from app.pipeline.stages.audio_extraction import run_ffmpeg_extract

# Qwen3-ForcedAligner-0.6B degrades or fails past 300s; enforce strict <= 240s chunks.
MAX_ALIGNMENT_CHUNK_MS = 240_000
MIN_TOKEN_DURATION_MS = 80


def split_alignment_span(
    start_ms: int,
    end_ms: int,
    text: str,
    *,
    max_chunk_ms: int = MAX_ALIGNMENT_CHUNK_MS,
) -> list[tuple[int, int, str]]:
    """
    Guarantee every audio span sent to Qwen3-ForcedAligner-0.6B is strictly <= max_chunk_ms (240s).
    Splits both the time span and text proportionally when a segment exceeds 240s.
    """
    dur = max(0, end_ms - start_ms)
    if dur <= max_chunk_ms or not text.strip():
        return [(start_ms, end_ms, text)]

    n_chunks = max(2, math.ceil(dur / max_chunk_ms))
    step_ms = math.ceil(dur / n_chunks)
    chars_per = max(1, math.ceil(len(text) / n_chunks))

    spans: list[tuple[int, int, str]] = []
    t_cursor = 0
    for i in range(n_chunks):
        c_start = start_ms + i * step_ms
        c_end = end_ms if i == n_chunks - 1 else min(end_ms, start_ms + (i + 1) * step_ms)
        t_end = len(text) if i == n_chunks - 1 else min(len(text), t_cursor + chars_per)
        sub_text = text[t_cursor:t_end].strip() or text
        spans.append((c_start, c_end, sub_text))
        t_cursor = t_end
    return spans


class ForcedAlignmentStage(PipelineStage):
    """
    Refines subtitle start/end timestamps using Qwen3-ForcedAligner-0.6B without re-running ASR.
    - Uses dedicated 16 kHz mono PCM WAV.
    - Enforces <= 240s chunk limit with chunk start offset restoration.
    - Enforces >= 80ms minimum duration guard on every token and segment.
    - Never modifies immutable `asr_raw.json`; writes refined timing to `aligned.json`.
    """

    name = "alignment"

    def should_skip(self, ctx: StageContext) -> bool:
        return not bool(ctx.config.get("enable_alignment", False))

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()
        use_diarized = bool(ctx.config.get("enable_diarization", False)) and ctx.paths.asr_diarized_file.exists()
        source_asr_path = ctx.paths.asr_diarized_file if use_diarized else ctx.paths.asr_raw_file
        asr_data = read_json(source_asr_path)
        segments: list[dict[str, Any]] = asr_data.get("segments", [])
        aligner_model = str(ctx.config.get("aligner_model", ctx.settings.default_aligner_model))
        precision = str(ctx.config.get("precision", ctx.settings.default_torch_dtype))
        language = str(asr_data.get("source_language", "zh"))

        align_wav = ctx.paths.original_audio_16k
        audio, sr = sf.read(str(align_wav), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            # Guarantee 16 kHz mono PCM WAV for Qwen3-ForcedAligner-0.6B
            resampled = ctx.paths.audio_dir / "alignment_16k.wav"
            run_ffmpeg_extract(ctx.settings.resolved_ffmpeg(), align_wav, resampled, sample_rate=16000, channels=1)
            audio, sr = sf.read(str(resampled), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)

        ctx.log(
            f"Running Forced Alignment '{aligner_model}' on {len(segments)} Chinese segment(s) "
            f"(16 kHz mono, max_chunk={MAX_ALIGNMENT_CHUNK_MS // 1000}s)...",
            stage=self.name,
        )

        # Resume support for multi-hour jobs: checkpoint every 100 aligned segments
        partial_path = ctx.paths.stages_dir / "alignment_partial.json"
        aligned_segments: list[dict[str, Any]] = []
        if partial_path.exists():
            try:
                pdata = read_json(partial_path)
                if (
                    pdata.get("aligner_model") == aligner_model
                    and int(pdata.get("total_segments", -1)) == len(segments)
                    and isinstance(pdata.get("segments"), list)
                ):
                    aligned_segments = pdata["segments"]
                    if aligned_segments:
                        ctx.log(
                            f"Resumed forced alignment from checkpoint: {len(aligned_segments)}/{len(segments)} segment(s) already done.",
                            stage=self.name,
                        )
            except Exception:
                aligned_segments = []

        start_offset = len(aligned_segments)
        with ctx.model_manager.acquire(
            aligner_model,
            stage_name=self.name,
            config={"precision": precision},
        ) as aligner:
            ctx.db.update_job(ctx.job_id, active_model=aligner.spec.display_name)
            ctx.log(
                f"Forced Aligner '{aligner.spec.display_name}' loaded on GPU. Aligning {max(0, len(segments) - start_offset)} remaining segment(s)...",
                stage=self.name,
            )
            t_align = time.monotonic()
            last_align_log = t_align
            total_segs = len(segments)
            since_ckpt = 0
            for pos in range(start_offset + 1, total_segs + 1):
                seg = segments[pos - 1]
                ctx.check_cancelled()
                sub_spans = split_alignment_span(seg["start_ms"], seg["end_ms"], seg["text"])
                token_dicts: list[dict[str, Any]] = []

                for sub_idx, (c_start, c_end, sub_text) in enumerate(sub_spans):
                    chunk_path = ctx.paths.chunks_dir / f"align_{seg['index']:04d}_{sub_idx:02d}.wav"
                    slice_wav_chunk(audio, sr, c_start, c_end, chunk_path)
                    try:
                        tokens = aligner.align(str(chunk_path), sub_text, language=language)
                    finally:
                        chunk_path.unlink(missing_ok=True)
                    for t in tokens:
                        abs_start = c_start + t.start_ms
                        abs_end = c_start + t.end_ms
                        if abs_end <= abs_start:
                            abs_end = abs_start + MIN_TOKEN_DURATION_MS
                        token_dicts.append(
                            {
                                "text": t.text,
                                "start_ms": abs_start,
                                "end_ms": abs_end,
                            }
                        )

                new_start = seg["start_ms"]
                new_end = seg["end_ms"]
                if token_dicts:
                    new_start = token_dicts[0]["start_ms"]
                    new_end = token_dicts[-1]["end_ms"]
                if new_end <= new_start:
                    new_end = new_start + MIN_TOKEN_DURATION_MS

                aligned_segments.append(
                    {
                        **seg,
                        "start_ms": new_start,
                        "end_ms": new_end,
                        "aligned_tokens": token_dicts,
                    }
                )
                since_ckpt += 1
                if since_ckpt >= 100 or pos == total_segs:
                    since_ckpt = 0
                    write_json_atomic(
                        partial_path,
                        {
                            "aligner_model": aligner_model,
                            "total_segments": total_segs,
                            "segments": aligned_segments,
                        },
                    )
                now = time.monotonic()
                if pos == total_segs or (now - last_align_log) >= 6.0:
                    last_align_log = now
                    done_this_run = pos - start_offset
                    rate = done_this_run / max(0.01, now - t_align)
                    eta = (total_segs - pos) / rate if rate > 0 else None
                    pct = (pos / max(1, total_segs)) * 100.0
                    ctx.log(
                        f"Forced alignment: {pos}/{total_segs} ({pct:.1f}%) · "
                        f"{rate:.1f} seg/s · ETA {format_eta(eta)}",
                        stage=self.name,
                    )
        ctx.db.update_job(ctx.job_id, active_model=None)
        del audio

        payload = {
            "aligner_model": aligner_model,
            "sample_rate_hz": sr,
            "max_chunk_sec": MAX_ALIGNMENT_CHUNK_MS // 1000,
            "source_asr_file": str(source_asr_path),
            "segments": aligned_segments,
        }
        write_json_atomic(ctx.paths.aligned_file, payload)
        partial_path.unlink(missing_ok=True)
        ctx.log(f"Forced alignment complete for {len(aligned_segments)} segment(s).", stage=self.name)
        return StageResult(
            status="completed",
            output_path=ctx.paths.aligned_file,
            model_used=aligner_model,
            metrics={"aligned_segments": len(aligned_segments)},
        )
