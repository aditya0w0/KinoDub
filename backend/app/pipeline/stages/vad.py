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


def recover_high_energy_gap_regions(
    audio: np.ndarray,
    sr: int,
    existing_regions: list[dict[str, int]],
    *,
    min_gap_ms: int = 2000,
    frame_ms: int = 250,
    min_burst_ms: int = 500,
    min_jump_db: float = 5.0,
    min_rms_db: float = -24.0,
    min_peak: float = 0.30,
    pad_before_ms: int = 350,
    pad_after_ms: int = 400,
) -> list[dict[str, int]]:
    """
    Recover loud shouts/yells over BGM that Silero VAD occasionally misses (common in anime/drama).
    Scans unvoiced gaps >= `min_gap_ms` for sustained energy bursts (>= `min_burst_ms`) that jump
    at least `min_jump_db` above the gap's background floor. Downstream ASR discards non-speech SFX.
    """
    duration_ms = int(round((len(audio) / max(1, sr)) * 1000))
    if duration_ms < min_gap_ms:
        return []

    sorted_regs = sorted(existing_regions, key=lambda r: r["start_ms"])
    gaps: list[tuple[int, int]] = []
    cursor = 0
    for reg in sorted_regs:
        if reg["start_ms"] - cursor >= min_gap_ms:
            gaps.append((cursor, reg["start_ms"]))
        cursor = max(cursor, reg["end_ms"])
    if duration_ms - cursor >= min_gap_ms:
        gaps.append((cursor, duration_ms))

    frame_samples = max(1, int(round((frame_ms / 1000.0) * sr)))
    min_frames = max(2, int(round(min_burst_ms / frame_ms)))
    recovered: list[dict[str, int]] = []

    for g_start, g_end in gaps:
        s_idx = max(0, int(round((g_start / 1000.0) * sr)))
        e_idx = min(len(audio), int(round((g_end / 1000.0) * sr)))
        seg = audio[s_idx:e_idx]
        n_frames = len(seg) // frame_samples
        if n_frames < min_frames + 2:
            continue

        rms_dbs: list[float] = []
        peaks: list[float] = []
        for f in range(n_frames):
            chunk = seg[f * frame_samples : (f + 1) * frame_samples]
            rms = float(np.sqrt(np.mean(chunk * chunk)) + 1e-9)
            rms_dbs.append(20.0 * float(np.log10(rms)))
            peaks.append(float(np.max(np.abs(chunk))))

        floor_db = float(np.percentile(rms_dbs, 40))
        active = [
            (db >= floor_db + min_jump_db and db >= min_rms_db and pk >= min_peak)
            for db, pk in zip(rms_dbs, peaks)
        ]

        run_start: int | None = None
        for f, is_hot in enumerate(active + [False]):
            if is_hot and run_start is None:
                run_start = f
            elif not is_hot and run_start is not None:
                if f - run_start >= min_frames:
                    b_start = max(g_start, g_start + run_start * frame_ms - pad_before_ms)
                    b_end = min(g_end, g_start + f * frame_ms + pad_after_ms)
                    if b_end - b_start >= min_burst_ms:
                        recovered.append({"start_ms": b_start, "end_ms": b_end})
                run_start = None

    return recovered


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

    # Recover loud anime/drama shouts over BGM that Silero VAD missed inside long gaps
    recovered_bursts = recover_high_energy_gap_regions(audio, sr, regions)
    if recovered_bursts:
        regions = sorted([*regions, *recovered_bursts], key=lambda r: r["start_ms"])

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
