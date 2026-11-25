"""Stage 3: Voice Activity Detection (Silero VAD) tuned for Chinese Short Drama."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from app.pipeline.base import PipelineStage, StageContext, StageResult, write_json_atomic

logger = logging.getLogger(__name__)


def split_long_regions(
    regions: list[dict[str, int]],
    *,
    max_chunk_ms: int = 28000,
    overlap_ms: int = 1500,
) -> list[dict[str, int]]:
    """
    Split excessively long continuous speech spans with overlap so ASR never loses speech
    at chunk boundaries or spikes VRAM on long drama monologues.
    """
    out: list[dict[str, int]] = []
    for reg in regions:
        start = reg["start_ms"]
        end = reg["end_ms"]
        if end - start <= max_chunk_ms:
            out.append({"start_ms": start, "end_ms": end})
            continue
        cursor = start
        step = max(2000, max_chunk_ms - overlap_ms)
        while cursor < end:
            sub_end = min(end, cursor + max_chunk_ms)
            out.append({"start_ms": cursor, "end_ms": sub_end})
            if sub_end >= end:
                break
            cursor += step
    return out


def detect_speech_regions_silero(
    audio_path: Path,
    *,
    threshold: float = 0.35,
    min_speech_duration_ms: int = 150,
    min_silence_duration_ms: int = 300,
    speech_pad_ms: int = 150,
    max_chunk_ms: int = 28000,
    overlap_ms: int = 1500,
) -> tuple[list[dict[str, Any]], float]:
    """Run Silero VAD on 16 kHz mono WAV and return millisecond speech regions + audio duration."""
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    audio, sr = sf.read(str(audio_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    duration_ms = int(round((len(audio) / sr) * 1000))

    if len(audio) == 0:
        return [], 0.0

    # Silero VAD is ultra-lightweight (~2 MB) and intentionally runs on CPU so VRAM stays 100% free
    vad_model = load_silero_vad(onnx=False)
    wav_tensor = torch.from_numpy(np.ascontiguousarray(audio))

    raw_ts = get_speech_timestamps(
        wav_tensor,
        vad_model,
        sampling_rate=sr,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
        return_seconds=False,
    )

    regions: list[dict[str, int]] = []
    for item in raw_ts:
        start_ms = max(0, int(round((item["start"] / sr) * 1000)))
        end_ms = min(duration_ms, int(round((item["end"] / sr) * 1000)))
        if end_ms > start_ms:
            regions.append({"start_ms": start_ms, "end_ms": end_ms})

    # If VAD found nothing on a non-empty clip (e.g., very soft whispers), fall back to chunked full span
    if not regions and duration_ms > 0:
        logger.warning("VAD found no speech regions; preserving full audio span as chunked fallback.")
        regions = [{"start_ms": 0, "end_ms": duration_ms}]

    chunked = split_long_regions(regions, max_chunk_ms=max_chunk_ms, overlap_ms=overlap_ms)
    indexed = [
        {
            "index": idx,
            "start_ms": r["start_ms"],
            "end_ms": r["end_ms"],
            "duration_ms": r["end_ms"] - r["start_ms"],
        }
        for idx, r in enumerate(chunked)
    ]
    return indexed, round(duration_ms / 1000.0, 3)


class VADStage(PipelineStage):
    name = "vad"

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()
        audio_track = (
            ctx.paths.preprocessed_audio_16k
            if ctx.config.get("audio_source") == "preprocessed" and ctx.paths.preprocessed_audio_16k.exists()
            else ctx.paths.original_audio_16k
        )

        threshold = float(ctx.config.get("vad_threshold", ctx.settings.vad_threshold))
        min_speech_ms = int(ctx.config.get("vad_min_speech_ms", ctx.settings.vad_min_speech_ms))
        min_silence_ms = int(ctx.config.get("vad_min_silence_ms", ctx.settings.vad_min_silence_ms))
        speech_pad_ms = int(ctx.config.get("vad_speech_pad_ms", ctx.settings.vad_speech_pad_ms))
        max_chunk_ms = int(float(ctx.config.get("asr_chunk_max_sec", ctx.settings.asr_chunk_max_sec)) * 1000)
        overlap_ms = int(float(ctx.config.get("asr_chunk_overlap_sec", ctx.settings.asr_chunk_overlap_sec)) * 1000)

        ctx.log(
            f"Running Silero VAD on '{audio_track.name}' "
            f"(threshold={threshold}, min_speech={min_speech_ms}ms, pad={speech_pad_ms}ms)...",
            stage=self.name,
        )

        segments, duration_sec = detect_speech_regions_silero(
            audio_track,
            threshold=threshold,
            min_speech_duration_ms=min_speech_ms,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
            max_chunk_ms=max_chunk_ms,
            overlap_ms=overlap_ms,
        )

        payload = {
            "audio_path": str(audio_track),
            "duration_sec": duration_sec,
            "vad_config": {
                "threshold": threshold,
                "min_speech_ms": min_speech_ms,
                "min_silence_ms": min_silence_ms,
                "speech_pad_ms": speech_pad_ms,
                "max_chunk_ms": max_chunk_ms,
                "overlap_ms": overlap_ms,
            },
            "segments": segments,
        }
        write_json_atomic(ctx.paths.vad_segments_file, payload)

        speech_sec = sum(s["duration_ms"] for s in segments) / 1000.0
        ctx.log(
            f"VAD detected {len(segments)} speech region(s) totaling {speech_sec:.1f}s / {duration_sec:.1f}s.",
            stage=self.name,
        )
        return StageResult(
            status="completed",
            output_path=ctx.paths.vad_segments_file,
            model_used="silero-vad",
            metrics={
                "segment_count": len(segments),
                "speech_duration_sec": round(speech_sec, 2),
                "total_duration_sec": duration_sec,
            },
        )
