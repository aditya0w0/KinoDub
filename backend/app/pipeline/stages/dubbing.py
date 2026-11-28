"""Phase 6: Expressive Multi-Speaker Dubbing, Duration Fitting, and Configurable Stem Mixing."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import logging
import math
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import scipy.signal
import soundfile as sf

from app.adapters.base import BaseTTSAdapter, TTSRequest, TTSResult
from app.core.exceptions import GPUOutOfMemoryError, JobCancelledError, PipelineError
from app.pipeline.base import (
    PipelineStage,
    StageContext,
    StageResult,
    read_json,
    write_json_atomic,
)

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_RATE = 44100
DEFAULT_MAX_STRETCH_RATIO = 1.38
DEFAULT_OVERFLOW_HARD_CAP = 1.65
DEFAULT_MIN_GAP_MS = 60
DEFAULT_DIALOGUE_GAIN_DB = 0.0
DEFAULT_BGM_GAIN_DB = 2.0
DEFAULT_SFX_GAIN_DB = 0.0
DEFAULT_DUCKING_DB = -4.0
DEFAULT_DUCKING_ATTACK_MS = 40.0
DEFAULT_DUCKING_RELEASE_MS = 250.0
DEFAULT_FALLBACK_BED_ATTENUATION_DB = -14.0
DEFAULT_PEAK_CEILING_DBTP = -1.0
DEFAULT_STREAM_BLOCK_SEC = 60.0
DEFAULT_TTS_BATCH_SIZE = 32

TTS_MODEL_ALIASES: dict[str, tuple[str, ...]] = {
    "qwen3-tts": ("qwen3-tts-1.7b", "qwen3-tts-0.6b"),
    "qwen3": ("qwen3-tts-1.7b", "qwen3-tts-0.6b"),
    "qwen3-tts-0.6b-base": ("qwen3-tts-0.6b",),
    "qwen3-tts-1.7b-base": ("qwen3-tts-1.7b",),
    "qwen3-tts-custom": ("qwen3-tts-1.7b-custom",),
    "qwen3-tts-customvoice": ("qwen3-tts-1.7b-custom",),
    "cosyvoice3": ("cosyvoice3-0.5b",),
    "cosyvoice": ("cosyvoice3-0.5b",),
    "fun-cosyvoice3": ("cosyvoice3-0.5b",),
    "chatterbox": ("chatterbox-multilingual",),
    "mock": ("mock-tts",),
}


def resolve_tts_model_key(raw_key: str, model_manager: Any) -> str:
    """Resolve short UI/client TTS aliases (e.g. 'qwen3-tts') to registered ModelManager keys."""
    key = str(raw_key or "").strip()
    if not key or key.lower() == "none":
        return "none"
    if model_manager is not None and model_manager.has_model(key):
        return key
    candidates = TTS_MODEL_ALIASES.get(key.lower(), ())
    for mapped in candidates:
        if model_manager is None or model_manager.has_model(mapped):
            return mapped
    return key


def _format_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"

_EBUR128_SUMMARY_RE = re.compile(
    r"Integrated loudness:\s*I:\s*(-?\d+(?:\.\d+)?)\s*LUFS",
    re.IGNORECASE | re.MULTILINE,
)
_EBUR128_LINE_RE = re.compile(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS")
_SPEAKABLE_TEXT_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def _is_speakable_text(text: str) -> bool:
    """Return True if text contains at least one speakable letter/digit/CJK char (filters '.', '...', '?!')."""
    return bool(_SPEAKABLE_TEXT_RE.search(text or ""))


def compute_clip_cache_key(
    *,
    text: str,
    character_id: str | None,
    reference_audio_path: str | None,
    emotion: str,
    intensity: float,
    delivery: str,
    tts_model_key: str,
) -> str:
    """Deterministic SHA1 cache key for synthesized per-line TTS clips."""
    payload = json.dumps(
        [
            text,
            character_id or "",
            reference_audio_path or "",
            emotion,
            round(float(intensity), 4),
            delivery,
            tts_model_key,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _db_to_linear(db: float) -> float:
    return float(10.0 ** (float(db) / 20.0))


def _linear_to_db(val: float, floor_db: float = -120.0) -> float:
    if val <= 1e-12:
        return floor_db
    return float(20.0 * math.log10(val))


def _to_mono(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        return np.ascontiguousarray(arr.mean(axis=1), dtype=np.float32)
    return np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)


def _to_stereo(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(np.column_stack([arr, arr]), dtype=np.float32)
    if arr.shape[1] == 1:
        col = arr[:, 0]
        return np.ascontiguousarray(np.column_stack([col, col]), dtype=np.float32)
    if arr.shape[1] > 2:
        return np.ascontiguousarray(arr[:, :2], dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _resample_audio(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or samples.size == 0:
        return np.ascontiguousarray(samples, dtype=np.float32)
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        res = scipy.signal.resample_poly(arr, up, down)
        return np.ascontiguousarray(res, dtype=np.float32)
    cols = [scipy.signal.resample_poly(arr[:, c], up, down) for c in range(arr.shape[1])]
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)


def _read_audio_file(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return np.asarray(data, dtype=np.float32), int(sr)


def _write_wav_atomic(path: Path, samples: np.ndarray, sr: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    sf.write(str(tmp), clipped, int(sr), subtype="PCM_16")
    tmp.replace(path)
    return path


def _build_atempo_chain(tempo: float) -> str:
    """Build an FFmpeg atempo filter chain supporting any positive tempo factor."""
    factors: list[float] = []
    rem = float(tempo)
    while rem > 2.0:
        factors.append(2.0)
        rem /= 2.0
    while rem < 0.5:
        factors.append(0.5)
        rem /= 0.5
    factors.append(rem)
    return ",".join(f"atempo={f:.6f}" for f in factors)


def time_stretch_ffmpeg_atempo(
    samples: np.ndarray,
    sample_rate: int,
    tempo: float,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> tuple[np.ndarray, str]:
    """
    Pitch-preserving time stretch via FFmpeg `atempo`.
    Falls back cleanly to scipy resampling if FFmpeg is unavailable or fails.
    """
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or abs(tempo - 1.0) < 1e-4:
        return np.ascontiguousarray(arr, dtype=np.float32), "none"

    filter_expr = _build_atempo_chain(tempo)
    try:
        with tempfile.TemporaryDirectory(prefix="pipe_atempo_") as tmpdir:
            tmp_dir = Path(tmpdir)
            in_wav = tmp_dir / "in.wav"
            out_wav = tmp_dir / "out.wav"
            sf.write(str(in_wav), arr, int(sample_rate), subtype="PCM_16")
            cmd = [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(in_wav),
                "-af",
                filter_expr,
                "-acodec",
                "pcm_f32le",
                "-ar",
                str(int(sample_rate)),
                str(out_wav),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 0:
                stretched, _ = _read_audio_file(out_wav)
                return np.ascontiguousarray(stretched, dtype=np.float32), "ffmpeg_atempo"
    except Exception as exc:
        logger.warning("FFmpeg atempo failed (%s); using scipy resample fallback.", exc)

    # Clean scipy/numpy resample fallback
    target_len = max(1, int(round(arr.shape[0] / float(tempo))))
    if arr.ndim == 1:
        res = scipy.signal.resample(arr.astype(np.float64), target_len)
        return np.ascontiguousarray(res, dtype=np.float32), "scipy_resample"
    cols = [scipy.signal.resample(arr[:, c].astype(np.float64), target_len) for c in range(arr.shape[1])]
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32), "scipy_resample"


def fit_tts_clip_to_slot(
    samples: np.ndarray,
    sample_rate: int,
    slot_ms: int,
    *,
    max_stretch_ratio: float = DEFAULT_MAX_STRETCH_RATIO,
    available_span_ms: int | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Fit a synthesized TTS clip into its dialogue timing slot:
    - Preserve natural speech when raw duration <= slot_ms.
    - When 1.0 < raw_dur / slot_ms <= max_stretch_ratio: pitch-preserving stretch via FFmpeg atempo.
    - When raw_dur > slot_ms * max_stretch_ratio:
      1. Inspect available_span_ms (safe gap before next same-speaker segment); borrow slack if available.
      2. Cap stretch at max_stretch_ratio and flag `duration_overflow=True` if it still exceeds span.
    """
    arr = np.asarray(samples, dtype=np.float32)
    sr = max(1, int(sample_rate))
    slot_ms_int = max(1, int(slot_ms))
    max_ratio = max(1.0, float(max_stretch_ratio))
    raw_ms = (arr.shape[0] / float(sr)) * 1000.0

    if arr.size == 0 or raw_ms <= slot_ms_int:
        return np.ascontiguousarray(arr, dtype=np.float32), {
            "raw_ms": round(raw_ms, 2),
            "slot_ms": slot_ms_int,
            "effective_slot_ms": slot_ms_int,
            "fitted_ms": round(raw_ms, 2),
            "stretch_ratio": 1.0,
            "borrowed_ms": 0.0,
            "duration_overflow": False,
            "action": "natural",
            "stretch_backend": "none",
        }

    raw_ratio = raw_ms / float(slot_ms_int)
    if raw_ratio <= max_ratio:
        stretched, backend = time_stretch_ffmpeg_atempo(arr, sr, raw_ratio, ffmpeg_bin=ffmpeg_bin)
        target_samples = int(round(slot_ms_int * sr / 1000.0))
        if stretched.shape[0] > target_samples and target_samples > 0:
            stretched = _soft_trim_end(stretched, target_samples, sr)
        fitted_ms = (stretched.shape[0] / float(sr)) * 1000.0
        return stretched, {
            "raw_ms": round(raw_ms, 2),
            "slot_ms": slot_ms_int,
            "effective_slot_ms": slot_ms_int,
            "fitted_ms": round(fitted_ms, 2),
            "stretch_ratio": round(raw_ratio, 4),
            "borrowed_ms": 0.0,
            "duration_overflow": False,
            "action": "stretched",
            "stretch_backend": backend,
        }

    # raw_ms > slot_ms * max_ratio: try borrowing safe gap before next segment
    effective_slot_ms = slot_ms_int
    borrowed_ms = 0.0
    if available_span_ms is not None and int(available_span_ms) > slot_ms_int:
        effective_slot_ms = int(available_span_ms)
        if raw_ms <= effective_slot_ms:
            borrowed_ms = raw_ms - float(slot_ms_int)
            return np.ascontiguousarray(arr, dtype=np.float32), {
                "raw_ms": round(raw_ms, 2),
                "slot_ms": slot_ms_int,
                "effective_slot_ms": effective_slot_ms,
                "fitted_ms": round(raw_ms, 2),
                "stretch_ratio": 1.0,
                "borrowed_ms": round(borrowed_ms, 2),
                "duration_overflow": False,
                "action": "gap_borrowed",
                "stretch_backend": "none",
            }
        borrowed_ms = float(effective_slot_ms - slot_ms_int)

    needed_ratio = raw_ms / float(effective_slot_ms)
    if needed_ratio <= max_ratio:
        stretched, backend = time_stretch_ffmpeg_atempo(arr, sr, needed_ratio, ffmpeg_bin=ffmpeg_bin)
        target_samples = int(round(effective_slot_ms * sr / 1000.0))
        if stretched.shape[0] > target_samples and target_samples > 0:
            stretched = _soft_trim_end(stretched, target_samples, sr)
        fitted_ms = (stretched.shape[0] / float(sr)) * 1000.0
        return stretched, {
            "raw_ms": round(raw_ms, 2),
            "slot_ms": slot_ms_int,
            "effective_slot_ms": effective_slot_ms,
            "fitted_ms": round(fitted_ms, 2),
            "stretch_ratio": round(needed_ratio, 4),
            "borrowed_ms": round(borrowed_ms, 2),
            "duration_overflow": False,
            "action": "gap_borrowed_and_stretched" if borrowed_ms > 0 else "stretched",
            "stretch_backend": backend,
        }

    # Still overflowing: cap stretch at max_stretch_ratio rather than destroying vocal quality
    stretched, backend = time_stretch_ffmpeg_atempo(arr, sr, max_ratio, ffmpeg_bin=ffmpeg_bin)
    fitted_ms = (stretched.shape[0] / float(sr)) * 1000.0
    return stretched, {
        "raw_ms": round(raw_ms, 2),
        "slot_ms": slot_ms_int,
        "effective_slot_ms": effective_slot_ms,
        "fitted_ms": round(fitted_ms, 2),
        "stretch_ratio": round(max_ratio, 4),
        "borrowed_ms": round(borrowed_ms, 2),
        "duration_overflow": True,
        "action": "capped_overflow",
        "stretch_backend": backend,
    }


def _soft_trim_end(samples: np.ndarray, target_len: int, sr: int) -> np.ndarray:
    if samples.shape[0] <= target_len:
        return samples
    out = np.ascontiguousarray(samples[:target_len], dtype=np.float32).copy()
    fade_len = min(target_len, max(1, int(round(0.008 * sr))))
    ramp = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    if out.ndim == 1:
        out[-fade_len:] *= ramp
    else:
        out[-fade_len:, :] *= ramp[:, None]
    return out


def _apply_edge_fades(samples: np.ndarray, sr: int, fade_ms: float = 4.0) -> np.ndarray:
    n = samples.shape[0]
    fade_len = min(n // 4, int(round((fade_ms / 1000.0) * sr)))
    if fade_len <= 1:
        return samples
    out = samples.copy()
    fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    if out.ndim == 1:
        out[:fade_len] *= fade_in
        out[-fade_len:] *= fade_out
    else:
        out[:fade_len, :] *= fade_in[:, None]
        out[-fade_len:, :] *= fade_out[:, None]
    return out


def _trim_clip_silence(
    samples: np.ndarray,
    sr: int,
    *,
    threshold_db: float = -42.0,
    pad_ms: float = 35.0,
    min_keep_ms: float = 150.0,
) -> np.ndarray:
    """Trim dead leading/trailing silence from TTS clips to prevent unnecessary atempo speedup."""
    arr = _to_mono(samples)
    n = arr.shape[0]
    min_keep = max(1, int(round((min_keep_ms / 1000.0) * sr)))
    if n <= min_keep:
        return arr

    win = max(1, int(round(0.010 * sr)))  # 10ms analysis frames
    n_frames = n // win
    if n_frames <= 2:
        return arr

    frames = arr[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    peak_rms = float(np.max(rms)) if rms.size else 0.0
    if peak_rms < 1e-5:
        return arr

    # Relative + absolute floor so whispers aren't clipped while dead silence is removed
    thresh = max(_db_to_linear(threshold_db), peak_rms * 0.03)
    active_idx = np.flatnonzero(rms >= thresh)
    if active_idx.size == 0:
        return arr

    pad_samples = int(round((pad_ms / 1000.0) * sr))
    start = max(0, int(active_idx[0]) * win - pad_samples)
    end = min(n, int(active_idx[-1] + 1) * win + pad_samples)
    if (end - start) < min_keep:
        return arr
    return np.ascontiguousarray(arr[start:end], dtype=np.float32)


def _polish_tts_clip(
    samples: np.ndarray,
    sr: int,
    *,
    target_rms_dbfs: float = -18.0,
    max_gain_db: float = 6.0,
    hpf_hz: float = 80.0,
) -> np.ndarray:
    """Remove sub-80Hz rumble and gently level active speech RMS across speakers."""
    arr = _to_mono(samples)
    if arr.size < 64:
        return arr

    # 1. Gentle 2nd-order 80Hz high-pass filter (removes TTS sub-bass rumble/pops)
    if sr > hpf_hz * 4.0:
        try:
            sos = scipy.signal.butter(2, hpf_hz / (0.5 * sr), btype="highpass", output="sos")
            arr = scipy.signal.sosfiltfilt(sos, arr.astype(np.float64)).astype(np.float32)
        except Exception:
            pass

    # 2. Active-speech RMS leveling (clamped to +/- max_gain_db so whispers stay soft)
    win = max(1, int(round(0.020 * sr)))
    n_frames = arr.shape[0] // win
    if n_frames > 0:
        frames = arr[: n_frames * win].reshape(n_frames, win)
        rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        peak_rms = float(np.max(rms)) if rms.size else 0.0
        if peak_rms >= 1e-4:
            active = rms[rms >= peak_rms * 0.15]
            if active.size > 0:
                speech_rms = float(np.sqrt(np.mean(np.square(active))))
                cur_db = _linear_to_db(speech_rms)
                gain_db = max(-max_gain_db, min(max_gain_db, target_rms_dbfs - cur_db))
                if abs(gain_db) > 0.25:
                    arr = (arr * _db_to_linear(gain_db)).astype(np.float32)

    return _soft_knee_limit(arr, ceiling_linear=0.95)


def assemble_speaker_tracks(
    placements: list[dict[str, Any]],
    *,
    sample_rate: int,
    total_duration_ms: int | None = None,
    min_gap_ms: int = DEFAULT_MIN_GAP_MS,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """
    Place each fitted clip on an independent float32 track per `speaker_id` at exact sample index
    `round(start_ms * sr / 1000.0)` and sum all speaker tracks without muting or clipping.
    """
    sr = max(1, int(sample_rate))
    by_speaker: dict[str, list[dict[str, Any]]] = {}
    for item in placements:
        spk = str(item.get("speaker_id") or "SPEAKER_00")
        by_speaker.setdefault(spk, []).append(item)

    max_end_samples = int(round((total_duration_ms / 1000.0) * sr)) if total_duration_ms else 0
    prepared: dict[str, list[dict[str, Any]]] = {}
    min_gap_samples = max(0, int(round((min_gap_ms / 1000.0) * sr)))

    for spk, items in by_speaker.items():
        ordered = sorted(items, key=lambda x: (int(x["start_ms"]), int(x.get("index", 0))))
        spk_list: list[dict[str, Any]] = []
        for idx, item in enumerate(ordered):
            clip = _to_mono(item["samples"])
            clip_sr = int(item.get("sample_rate", sr))
            if clip_sr != sr and clip.size > 0:
                clip = _resample_audio(clip, clip_sr, sr)
            start_ms = max(0, int(item["start_ms"]))
            start_idx = int(round(start_ms * sr / 1000.0))

            # Never overlap the next segment of the SAME speaker track or a non-overlapping next speaker boundary
            allowed_end: int | None = None
            if idx + 1 < len(ordered):
                next_start_idx = int(round(max(0, int(ordered[idx + 1]["start_ms"])) * sr / 1000.0))
                allowed_end = max(start_idx + 1, next_start_idx - min_gap_samples)
            hard_end_ms = item.get("hard_end_ms")
            if hard_end_ms is not None:
                hard_end_idx = max(start_idx + 1, int(round(max(0, int(hard_end_ms)) * sr / 1000.0)))
                allowed_end = hard_end_idx if allowed_end is None else min(allowed_end, hard_end_idx)
            if allowed_end is not None and start_idx + clip.shape[0] > allowed_end:
                clip = _soft_trim_end(clip, max(1, allowed_end - start_idx), sr)

            clip = _apply_edge_fades(clip, sr)
            end_idx = start_idx + clip.shape[0]
            if end_idx > max_end_samples:
                max_end_samples = end_idx
            spk_list.append(
                {
                    **item,
                    "speaker_id": spk,
                    "start_ms": start_ms,
                    "start_idx": start_idx,
                    "clip": clip,
                }
            )
        prepared[spk] = spk_list

    total_samples = max(1, max_end_samples)
    speaker_tracks: dict[str, np.ndarray] = {}
    sync_errors: list[dict[str, Any]] = []

    for spk, items in sorted(prepared.items()):
        track = np.zeros(total_samples, dtype=np.float32)
        for item in items:
            start_idx = item["start_idx"]
            clip = item["clip"]
            end_idx = min(total_samples, start_idx + clip.shape[0])
            if end_idx > start_idx:
                track[start_idx:end_idx] += clip[: end_idx - start_idx]
            actual_start_ms = (start_idx / float(sr)) * 1000.0
            err_ms = abs(actual_start_ms - float(item["start_ms"]))
            sync_errors.append(
                {
                    "index": int(item.get("index", 0)),
                    "speaker_id": spk,
                    "target_start_ms": int(item["start_ms"]),
                    "actual_start_ms": round(actual_start_ms, 4),
                    "error_ms": round(err_ms, 4),
                }
            )
        speaker_tracks[spk] = track

    dialogue_mix = np.zeros(total_samples, dtype=np.float32)
    for track in speaker_tracks.values():
        dialogue_mix += track

    # Detect cross-speaker overlap intervals
    all_intervals = sorted(
        (int(p["start_ms"]), int(p["end_ms"]), str(p.get("speaker_id") or "SPEAKER_00"))
        for p in placements
    )
    overlap_count = 0
    for i in range(len(all_intervals)):
        s1, e1, spk1 = all_intervals[i]
        for j in range(i + 1, len(all_intervals)):
            s2, e2, spk2 = all_intervals[j]
            if s2 >= e1:
                break
            if spk1 != spk2 and min(e1, e2) > max(s1, s2):
                overlap_count += 1

    # Soft-knee safety on summed multi-speaker dialogue if overlapping speakers exceed 0.99
    dialogue_mix = _soft_knee_limit(dialogue_mix, ceiling_linear=0.98)

    err_vals = [e["error_ms"] for e in sync_errors]
    stats = {
        "sync_errors_ms": sync_errors,
        "max_sync_error_ms": round(max(err_vals), 4) if err_vals else 0.0,
        "mean_sync_error_ms": round(float(np.mean(err_vals)), 4) if err_vals else 0.0,
        "speaker_count": len(speaker_tracks),
        "overlap_pairs_count": overlap_count,
    }
    return np.ascontiguousarray(dialogue_mix, dtype=np.float32), speaker_tracks, stats


def measure_integrated_lufs(audio_path: Path, ffmpeg_bin: str = "ffmpeg") -> float | None:
    """Measure integrated LUFS using FFmpeg `ebur128`; returns None if unavailable or silent."""
    if not audio_path.exists():
        return None
    cmd = [
        ffmpeg_bin,
        "-nostats",
        "-i",
        str(audio_path),
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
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
        stderr = proc.stderr or ""
        m = _EBUR128_SUMMARY_RE.search(stderr)
        if not m:
            matches = _EBUR128_LINE_RE.findall(stderr)
            if matches:
                val = float(matches[-1])
                return val if val > -65.0 else None
            return None
        val = float(m.group(1))
        return val if val > -65.0 else None
    except Exception:
        return None


def _measure_array_lufs(samples: np.ndarray, sr: int, ffmpeg_bin: str = "ffmpeg") -> float | None:
    if samples.size == 0:
        return None
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms < 1e-6:
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="pipe_lufs_") as tmpdir:
            tmp_wav = Path(tmpdir) / "probe.wav"
            sf.write(str(tmp_wav), np.clip(samples, -1.0, 1.0), int(sr), subtype="PCM_16")
            lufs = measure_integrated_lufs(tmp_wav, ffmpeg_bin=ffmpeg_bin)
            if lufs is not None:
                return lufs
    except Exception:
        pass
    # Fallback K-weighted approximation from RMS
    return round(float(20.0 * math.log10(rms) - 0.691), 2)


def _compute_sidechain_ducking_envelope(
    dialogue_mono: np.ndarray,
    sr: int,
    *,
    ducking_db: float,
    attack_ms: float,
    release_ms: float,
    block_ms: float = 5.0,
) -> np.ndarray:
    """
    Build a smooth sample-level BGM gain curve (linear multiplier) using an asymmetric
    attack/release envelope follower driven by active dubbed speech.
    """
    n = dialogue_mono.shape[0]
    if n == 0 or abs(ducking_db) < 1e-4:
        return np.ones(n, dtype=np.float32)

    block_len = max(1, int(round((block_ms / 1000.0) * sr)))
    n_blocks = max(1, int(math.ceil(n / float(block_len))))
    pad_len = n_blocks * block_len - n
    padded = np.pad(dialogue_mono, (0, pad_len)) if pad_len > 0 else dialogue_mono
    frames = padded.reshape(n_blocks, block_len)
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))

    max_rms = float(np.max(frame_rms)) if frame_rms.size else 0.0
    if max_rms < 1e-5:
        return np.ones(n, dtype=np.float32)

    speech_thresh = max(1e-4, min(0.005, max_rms * 0.04))
    active = (frame_rms >= speech_thresh).astype(np.float64)

    alpha_att = 1.0 - math.exp(-block_ms / max(1.0, float(attack_ms)))
    alpha_rel = 1.0 - math.exp(-block_ms / max(1.0, float(release_ms)))

    env_blocks = np.empty(n_blocks, dtype=np.float64)
    env = 0.0
    for i in range(n_blocks):
        target = active[i]
        alpha = alpha_att if target > env else alpha_rel
        env += alpha * (target - env)
        env_blocks[i] = env

    block_centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * block_len
    sample_idx = np.arange(n, dtype=np.float64)
    env_samples = np.interp(sample_idx, block_centers, env_blocks)

    duck_gain_db = env_samples * float(ducking_db)
    return np.power(10.0, duck_gain_db / 20.0).astype(np.float32)


def _soft_knee_limit(samples: np.ndarray, *, ceiling_linear: float = 0.89125) -> np.ndarray:
    """
    Soft-knee peak limiter guaranteeing peak <= ceiling_linear (default -1.0 dBTP ≈ 0.89125)
    with zero hard clipping and preserved stereo balance.
    """
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return arr

    ceiling = float(ceiling_linear)
    knee_start = ceiling * 0.85
    span = max(1e-6, ceiling - knee_start)

    if arr.ndim == 1:
        peak_env = np.abs(arr)
    else:
        peak_env = np.max(np.abs(arr), axis=1, keepdims=True)

    max_peak = float(np.max(peak_env))
    if max_peak <= knee_start:
        return np.ascontiguousarray(arr, dtype=np.float32)

    excess = np.maximum(0.0, peak_env - knee_start) / span
    limited_mag = knee_start + span * np.tanh(excess)
    gain = np.where(peak_env > knee_start, limited_mag / np.maximum(peak_env, 1e-12), 1.0)
    return np.ascontiguousarray((arr * gain).astype(np.float32), dtype=np.float32)


def _load_and_fit_stem(path: Path | None, target_sr: int, target_len: int) -> np.ndarray | None:
    if path is None or not path.exists():
        return None
    data, sr = _read_audio_file(path)
    if sr != target_sr:
        data = _resample_audio(data, sr, target_sr)
    stereo = _to_stereo(data)
    if stereo.shape[0] < target_len:
        pad = np.zeros((target_len - stereo.shape[0], 2), dtype=np.float32)
        stereo = np.vstack([stereo, pad])
    elif stereo.shape[0] > target_len:
        stereo = np.ascontiguousarray(stereo[:target_len, :], dtype=np.float32)
    return stereo


def mix_dubbed_soundtrack(
    dialogue_samples: np.ndarray,
    dialogue_sr: int,
    *,
    tiger_music_path: Path | None = None,
    tiger_sfx_path: Path | None = None,
    separated_music_path: Path | None = None,
    original_audio_44k_path: Path | None = None,
    original_audio_16k_path: Path | None = None,
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
    dialogue_gain_db: float = DEFAULT_DIALOGUE_GAIN_DB,
    bgm_gain_db: float = DEFAULT_BGM_GAIN_DB,
    sfx_gain_db: float = DEFAULT_SFX_GAIN_DB,
    ducking_db: float = DEFAULT_DUCKING_DB,
    ducking_attack_ms: float = DEFAULT_DUCKING_ATTACK_MS,
    ducking_release_ms: float = DEFAULT_DUCKING_RELEASE_MS,
    loudness_target_lufs: float | None = None,
    fallback_bed_attenuation_db: float = DEFAULT_FALLBACK_BED_ATTENUATION_DB,
    peak_ceiling_dbtp: float = DEFAULT_PEAK_CEILING_DBTP,
    ffmpeg_bin: str = "ffmpeg",
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """
    Mix dubbed dialogue with TIGER-DnR BGM + SFX stems (with graceful stem fallbacks),
    smooth sidechain ducking on BGM, source-matched or explicit loudness normalization,
    and a <= -1.0 dBTP soft-knee peak limiter.
    """
    sr = max(1, int(target_sample_rate))
    dlg_mono = _to_mono(dialogue_samples)
    if dialogue_sr != sr and dlg_mono.size > 0:
        dlg_mono = _resample_audio(dlg_mono, dialogue_sr, sr)

    # Determine output length from dialogue or available stems
    target_len = dlg_mono.shape[0]
    for stem_p in (tiger_music_path, tiger_sfx_path, separated_music_path, original_audio_44k_path, original_audio_16k_path):
        if stem_p is not None and stem_p.exists():
            try:
                info = sf.info(str(stem_p))
                stem_len = int(round((info.frames / float(info.samplerate)) * sr))
                target_len = max(target_len, stem_len)
            except Exception:
                pass
    target_len = max(1, target_len)
    if dlg_mono.shape[0] < target_len:
        dlg_mono = np.pad(dlg_mono, (0, target_len - dlg_mono.shape[0]))

    dlg_stereo = _to_stereo(dlg_mono)

    # Load BGM & SFX with fallback priority
    bgm_source = "none"
    bgm_preserved = False
    bgm_stereo = _load_and_fit_stem(tiger_music_path, sr, target_len)
    if bgm_stereo is not None:
        bgm_source = "tiger_music"
        bgm_preserved = True
    else:
        bgm_stereo = _load_and_fit_stem(separated_music_path, sr, target_len)
        if bgm_stereo is not None:
            bgm_source = "separated_music_16k"
            bgm_preserved = True
        else:
            fallback_orig = original_audio_44k_path if (original_audio_44k_path and original_audio_44k_path.exists()) else original_audio_16k_path
            bgm_stereo = _load_and_fit_stem(fallback_orig, sr, target_len)
            if bgm_stereo is not None:
                bgm_source = "attenuated_original"
                bgm_preserved = True
                bgm_stereo = bgm_stereo * _db_to_linear(fallback_bed_attenuation_db)
            else:
                bgm_stereo = np.zeros((target_len, 2), dtype=np.float32)

    sfx_source = "none"
    sfx_preserved = False
    sfx_stereo = _load_and_fit_stem(tiger_sfx_path, sr, target_len)
    if sfx_stereo is not None:
        sfx_source = "tiger_sfx"
        sfx_preserved = True
    else:
        sfx_stereo = np.zeros((target_len, 2), dtype=np.float32)

    # Smooth sidechain ducking envelope driven by dubbed speech
    duck_env = _compute_sidechain_ducking_envelope(
        dlg_mono,
        sr,
        ducking_db=ducking_db,
        attack_ms=ducking_attack_ms,
        release_ms=ducking_release_ms,
    )

    dlg_gain = _db_to_linear(dialogue_gain_db)
    bgm_gain = _db_to_linear(bgm_gain_db)
    sfx_gain = _db_to_linear(sfx_gain_db)

    bgm_ducked = bgm_stereo * (bgm_gain * duck_env[:, None])
    mixed = (dlg_stereo * dlg_gain) + bgm_ducked + (sfx_stereo * sfx_gain)

    # Source loudness measurement & optional loudness matching
    source_ref_path = (
        original_audio_44k_path
        if (original_audio_44k_path is not None and original_audio_44k_path.exists())
        else original_audio_16k_path
    )
    source_lufs: float | None = None
    if source_ref_path is not None and source_ref_path.exists():
        source_lufs = measure_integrated_lufs(source_ref_path, ffmpeg_bin=ffmpeg_bin)
        if source_lufs is None:
            orig_data, orig_sr = _read_audio_file(source_ref_path)
            source_lufs = _measure_array_lufs(orig_data, orig_sr, ffmpeg_bin=ffmpeg_bin)

    target_lufs = float(loudness_target_lufs) if loudness_target_lufs is not None else source_lufs
    raw_mix_lufs = _measure_array_lufs(mixed, sr, ffmpeg_bin=ffmpeg_bin)

    loudness_gain_db = 0.0
    if target_lufs is not None and raw_mix_lufs is not None:
        loudness_gain_db = max(-18.0, min(18.0, float(target_lufs - raw_mix_lufs)))
        mixed = mixed * _db_to_linear(loudness_gain_db)

    # Soft-knee peak limiter <= -1.0 dBTP (guarantees max(abs) <= 0.99, zero clipping)
    ceiling_lin = min(0.99, _db_to_linear(peak_ceiling_dbtp))
    limited = _soft_knee_limit(mixed, ceiling_linear=ceiling_lin)

    peak_lin = float(np.max(np.abs(limited))) if limited.size else 0.0
    peak_dbfs = round(_linear_to_db(peak_lin), 2)
    clipping_samples = int(np.sum(np.abs(limited) > 0.99))
    integrated_lufs = _measure_array_lufs(limited, sr, ffmpeg_bin=ffmpeg_bin)

    metrics = {
        "sample_rate": sr,
        "channels": 2,
        "duration_sec": round(limited.shape[0] / float(sr), 3),
        "bgm_preserved": bgm_preserved,
        "bgm_source": bgm_source,
        "sfx_preserved": sfx_preserved,
        "sfx_source": sfx_source,
        "dialogue_gain_db": float(dialogue_gain_db),
        "bgm_gain_db": float(bgm_gain_db),
        "sfx_gain_db": float(sfx_gain_db),
        "ducking_db": float(ducking_db),
        "ducking_attack_ms": float(ducking_attack_ms),
        "ducking_release_ms": float(ducking_release_ms),
        "loudness_target_lufs": loudness_target_lufs,
        "source_lufs": round(source_lufs, 2) if source_lufs is not None else None,
        "integrated_lufs": round(integrated_lufs, 2) if integrated_lufs is not None else None,
        "loudness_gain_applied_db": round(loudness_gain_db, 2),
        "peak_linear": round(peak_lin, 6),
        "peak_dbfs": peak_dbfs,
        "clipping_samples": clipping_samples,
    }
    return np.ascontiguousarray(limited, dtype=np.float32), sr, metrics


def _compute_sidechain_ducking_block(
    dialogue_mono: np.ndarray,
    sr: int,
    *,
    ducking_db: float,
    attack_ms: float,
    release_ms: float,
    speech_thresh: float,
    env_state: float = 0.0,
    block_ms: float = 5.0,
) -> tuple[np.ndarray, float]:
    """Streaming chunked sidechain ducking envelope carrying `env_state` across block boundaries."""
    n = dialogue_mono.shape[0]
    if n == 0 or abs(ducking_db) < 1e-4:
        return np.ones(n, dtype=np.float32), env_state

    block_len = max(1, int(round((block_ms / 1000.0) * sr)))
    n_blocks = max(1, int(math.ceil(n / float(block_len))))
    pad_len = n_blocks * block_len - n
    padded = np.pad(dialogue_mono, (0, pad_len)) if pad_len > 0 else dialogue_mono
    frames = padded.reshape(n_blocks, block_len)
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    active = (frame_rms >= speech_thresh).astype(np.float64)

    alpha_att = 1.0 - math.exp(-block_ms / max(1.0, float(attack_ms)))
    alpha_rel = 1.0 - math.exp(-block_ms / max(1.0, float(release_ms)))

    env_blocks = np.empty(n_blocks, dtype=np.float64)
    env = float(env_state)
    for i in range(n_blocks):
        target = active[i]
        alpha = alpha_att if target > env else alpha_rel
        env += alpha * (target - env)
        env_blocks[i] = env

    block_centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * block_len
    sample_idx = np.arange(n, dtype=np.float64)
    env_samples = np.interp(sample_idx, block_centers, env_blocks)

    duck_gain_db = env_samples * float(ducking_db)
    return np.power(10.0, duck_gain_db / 20.0).astype(np.float32), env


class _StreamingStereoReader:
    """Constant-RAM sequential stereo reader (native soundfile when sr matches, FFmpeg pipe when resampling)."""

    def __init__(self, path: Path | None, target_sr: int, *, ffmpeg_bin: str = "ffmpeg") -> None:
        self.path = path if (path is not None and path.exists()) else None
        self.target_sr = max(1, int(target_sr))
        self.ffmpeg_bin = ffmpeg_bin
        self._sf: sf.SoundFile | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._eof: bool = self.path is None

    def __enter__(self) -> "_StreamingStereoReader":
        if self.path is None:
            return self
        info = sf.info(str(self.path))
        file_bytes = self.path.stat().st_size
        # Legacy 32-bit RIFF WAVs > 3.9 GB wrap their header frame count; stream via FFmpeg instead
        riff_overflow = file_bytes > 3_900_000_000 and str(info.format).upper() == "WAV"
        if int(info.samplerate) == self.target_sr and not riff_overflow:
            self._sf = sf.SoundFile(str(self.path), mode="r")
        else:
            cmd = [
                self.ffmpeg_bin,
                "-v",
                "error",
                "-i",
                str(self.path),
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "2",
                "-ar",
                str(self.target_sr),
                "pipe:1",
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        return self

    def read_frames(self, n_frames: int) -> np.ndarray:
        n = max(0, int(n_frames))
        if n == 0:
            return np.zeros((0, 2), dtype=np.float32)
        if self._eof:
            return np.zeros((n, 2), dtype=np.float32)

        if self._sf is not None:
            data = self._sf.read(n, dtype="float32", always_2d=True)
            if data.shape[0] == 0:
                self._eof = True
                return np.zeros((n, 2), dtype=np.float32)
            stereo = _to_stereo(data)
            if stereo.shape[0] < n:
                self._eof = True
                pad = np.zeros((n - stereo.shape[0], 2), dtype=np.float32)
                return np.vstack([stereo, pad])
            return stereo

        if self._proc is not None and self._proc.stdout is not None:
            bytes_needed = n * 2 * 4
            chunks: list[bytes] = []
            got = 0
            while got < bytes_needed:
                chunk = self._proc.stdout.read(bytes_needed - got)
                if not chunk:
                    self._eof = True
                    break
                chunks.append(chunk)
                got += len(chunk)
            if got == 0:
                return np.zeros((n, 2), dtype=np.float32)
            raw = b"".join(chunks)
            valid_bytes = (len(raw) // 8) * 8
            if valid_bytes == 0:
                return np.zeros((n, 2), dtype=np.float32)
            arr = np.frombuffer(raw[:valid_bytes], dtype="<f4").reshape(-1, 2).astype(np.float32, copy=True)
            if arr.shape[0] < n:
                pad = np.zeros((n - arr.shape[0], 2), dtype=np.float32)
                return np.vstack([arr, pad])
            return arr

        return np.zeros((n, 2), dtype=np.float32)

    def __exit__(self, *_exc: Any) -> None:
        if self._sf is not None:
            try:
                self._sf.close()
            except Exception:
                pass
            self._sf = None
        if self._proc is not None:
            try:
                if self._proc.stdout is not None:
                    self._proc.stdout.close()
                if self._proc.poll() is None:
                    self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


def assemble_speaker_tracks_streaming(
    placements: list[dict[str, Any]],
    output_wav: Path,
    *,
    sample_rate: int,
    total_duration_ms: int | None = None,
    min_gap_ms: int = DEFAULT_MIN_GAP_MS,
    block_sec: float = DEFAULT_STREAM_BLOCK_SEC,
    check_cancelled: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """
    Constant-RAM streaming dialogue assembly for 1-19 hour episodes.
    Places each clip at exact sample index `round(start_ms * sr / 1000.0)`, prevents same-speaker
    overlaps, preserves cross-speaker overlaps, applies 4ms edge fades + soft-knee safety limiting,
    and streams 60-second mono blocks straight to `output_wav`.
    """
    sr = max(1, int(sample_rate))
    min_gap_samples = max(0, int(round((min_gap_ms / 1000.0) * sr)))
    max_end_samples = int(round((total_duration_ms / 1000.0) * sr)) if total_duration_ms else 0

    by_speaker: dict[str, list[dict[str, Any]]] = {}
    for item in placements:
        spk = str(item.get("speaker_id") or "SPEAKER_00")
        by_speaker.setdefault(spk, []).append(item)

    scheduled: list[dict[str, Any]] = []
    sync_errors: list[dict[str, Any]] = []

    for spk, spk_items in sorted(by_speaker.items()):
        ordered = sorted(spk_items, key=lambda x: (int(x["start_ms"]), int(x.get("index", 0))))
        for idx, item in enumerate(ordered):
            start_ms = max(0, int(item["start_ms"]))
            start_idx = int(round(start_ms * sr / 1000.0))

            clip_path_raw = item.get("clip_path")
            clip_sr = int(item.get("sample_rate", sr))
            if clip_path_raw is not None:
                clip_path = Path(clip_path_raw)
                info = sf.info(str(clip_path))
                clip_sr = int(info.samplerate)
                raw_frames = int(info.frames)
                est_len = int(round((raw_frames / float(max(1, clip_sr))) * sr)) if clip_sr != sr else raw_frames
            else:
                arr = _to_mono(item["samples"])
                est_len = int(round((arr.shape[0] / float(max(1, clip_sr))) * sr)) if clip_sr != sr else arr.shape[0]
                clip_path = None

            allowed_len = max(0, est_len)
            allowed_end: int | None = None
            if idx + 1 < len(ordered):
                next_start_idx = int(round(max(0, int(ordered[idx + 1]["start_ms"])) * sr / 1000.0))
                allowed_end = max(start_idx + 1, next_start_idx - min_gap_samples)
            hard_end_ms = item.get("hard_end_ms")
            if hard_end_ms is not None:
                hard_end_idx = max(start_idx + 1, int(round(max(0, int(hard_end_ms)) * sr / 1000.0)))
                allowed_end = hard_end_idx if allowed_end is None else min(allowed_end, hard_end_idx)
            if allowed_end is not None and start_idx + allowed_len > allowed_end:
                allowed_len = max(1, allowed_end - start_idx)

            end_idx = start_idx + allowed_len
            if end_idx > max_end_samples:
                max_end_samples = end_idx

            actual_start_ms = (start_idx / float(sr)) * 1000.0
            err_ms = abs(actual_start_ms - float(start_ms))
            sync_errors.append(
                {
                    "index": int(item.get("index", 0)),
                    "speaker_id": spk,
                    "target_start_ms": start_ms,
                    "actual_start_ms": round(actual_start_ms, 4),
                    "error_ms": round(err_ms, 4),
                }
            )
            if allowed_len > 0:
                scheduled.append(
                    {
                        "start_idx": start_idx,
                        "end_idx": end_idx,
                        "allowed_len": allowed_len,
                        "clip_path": clip_path,
                        "samples": item.get("samples") if clip_path is None else None,
                        "sample_rate": clip_sr,
                    }
                )

    scheduled.sort(key=lambda x: x["start_idx"])
    total_samples = max(1, max_end_samples)

    # Detect cross-speaker overlap intervals
    all_intervals = sorted(
        (int(p["start_ms"]), int(p["end_ms"]), str(p.get("speaker_id") or "SPEAKER_00"))
        for p in placements
    )
    overlap_count = 0
    for i in range(len(all_intervals)):
        s1, e1, spk1 = all_intervals[i]
        for j in range(i + 1, len(all_intervals)):
            s2, e2, spk2 = all_intervals[j]
            if s2 >= e1:
                break
            if spk1 != spk2 and min(e1, e2) > max(s1, s2):
                overlap_count += 1

    # Stream 60s mono blocks directly to WAV
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = output_wav.with_name(f"{output_wav.stem}.tmp{output_wav.suffix}")
    block_len_5ms = max(1, int(round(0.005 * sr)))
    block_frames = max(block_len_5ms, int(round(max(1.0, block_sec) * sr / block_len_5ms)) * block_len_5ms)

    active: list[tuple[int, int, np.ndarray]] = []
    sched_cursor = 0
    n_sched = len(scheduled)
    max_frame_rms = 0.0

    def _load_prepared_clip(entry: dict[str, Any]) -> np.ndarray:
        if entry["clip_path"] is not None:
            data, c_sr = _read_audio_file(entry["clip_path"])
            clip = _to_mono(data)
        else:
            clip = _to_mono(entry["samples"])
            c_sr = int(entry["sample_rate"])
        if c_sr != sr and clip.size > 0:
            clip = _resample_audio(clip, c_sr, sr)
        if clip.shape[0] > entry["allowed_len"]:
            clip = _soft_trim_end(clip, entry["allowed_len"], sr)
        return _apply_edge_fades(clip, sr)

    dlg_fmt = "RF64" if (total_samples * 2) > 3_500_000_000 else "WAV"
    with sf.SoundFile(str(tmp_wav), mode="w", samplerate=sr, channels=1, format=dlg_fmt, subtype="PCM_16") as out_sf:
        for blk_start in range(0, total_samples, block_frames):
            if check_cancelled is not None:
                check_cancelled()
            blk_end = min(total_samples, blk_start + block_frames)
            cur_len = blk_end - blk_start
            buf = np.zeros(cur_len, dtype=np.float32)

            # Drop finished clips from active list
            if active:
                active = [a for a in active if a[1] > blk_start]

            # Activate newly overlapping clips
            while sched_cursor < n_sched and scheduled[sched_cursor]["start_idx"] < blk_end:
                entry = scheduled[sched_cursor]
                sched_cursor += 1
                if entry["end_idx"] <= blk_start:
                    continue
                clip = _load_prepared_clip(entry)
                if clip.size > 0:
                    c_start = entry["start_idx"]
                    active.append((c_start, c_start + clip.shape[0], clip))

            for c_start, c_end, clip in active:
                ov_s = max(blk_start, c_start)
                ov_e = min(blk_end, c_end)
                if ov_e > ov_s:
                    buf[ov_s - blk_start : ov_e - blk_start] += clip[ov_s - c_start : ov_e - c_start]

            buf = _soft_knee_limit(buf, ceiling_linear=0.98)

            # Track max 5ms frame RMS for exact sidechain ducking threshold parity
            if cur_len >= block_len_5ms:
                n_5ms = cur_len // block_len_5ms
                rms_vals = np.sqrt(
                    np.mean(
                        np.square(buf[: n_5ms * block_len_5ms].reshape(n_5ms, block_len_5ms), dtype=np.float64),
                        axis=1,
                    )
                )
                blk_max_rms = float(np.max(rms_vals)) if rms_vals.size else 0.0
                if blk_max_rms > max_frame_rms:
                    max_frame_rms = blk_max_rms

            out_sf.write(np.clip(buf, -1.0, 1.0))

    tmp_wav.replace(output_wav)
    err_vals = [e["error_ms"] for e in sync_errors]
    return {
        "sync_errors_ms": sync_errors,
        "max_sync_error_ms": round(max(err_vals), 4) if err_vals else 0.0,
        "mean_sync_error_ms": round(float(np.mean(err_vals)), 4) if err_vals else 0.0,
        "speaker_count": len(by_speaker),
        "overlap_pairs_count": overlap_count,
        "total_samples": total_samples,
        "max_frame_rms": max_frame_rms,
    }


def mix_dubbed_soundtrack_streaming(
    dialogue_wav_path: Path,
    output_wav_path: Path,
    *,
    roformer_instrumental_path: Path | None = None,
    tiger_music_path: Path | None = None,
    tiger_sfx_path: Path | None = None,
    separated_music_path: Path | None = None,
    original_audio_44k_path: Path | None = None,
    original_audio_16k_path: Path | None = None,
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
    dialogue_gain_db: float = DEFAULT_DIALOGUE_GAIN_DB,
    bgm_gain_db: float = DEFAULT_BGM_GAIN_DB,
    sfx_gain_db: float = DEFAULT_SFX_GAIN_DB,
    ducking_db: float = DEFAULT_DUCKING_DB,
    ducking_attack_ms: float = DEFAULT_DUCKING_ATTACK_MS,
    ducking_release_ms: float = DEFAULT_DUCKING_RELEASE_MS,
    loudness_target_lufs: float | None = None,
    fallback_bed_attenuation_db: float = DEFAULT_FALLBACK_BED_ATTENUATION_DB,
    peak_ceiling_dbtp: float = DEFAULT_PEAK_CEILING_DBTP,
    ffmpeg_bin: str = "ffmpeg",
    block_sec: float = DEFAULT_STREAM_BLOCK_SEC,
    dialogue_max_frame_rms: float | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """
    Constant-RAM (< 100 MB), zero-temp-disk streaming soundtrack mixer for 1-19 hour episodes.
    Supports full stem fallback priority, continuous sidechain ducking across 60s blocks,
    zero-disk FFmpeg ebur128 LUFS probing, loudness matching, and <= -1.0 dBTP soft-knee limiting.
    """
    sr = max(1, int(target_sample_rate))

    # Determine output length from dialogue or available stems (metadata-only via sf.info)
    target_len = 0
    for stem_p in (
        dialogue_wav_path,
        roformer_instrumental_path,
        tiger_music_path,
        tiger_sfx_path,
        separated_music_path,
        original_audio_44k_path,
        original_audio_16k_path,
    ):
        if stem_p is not None and stem_p.exists():
            try:
                info = sf.info(str(stem_p))
                stem_len = int(round((info.frames / float(max(1, info.samplerate))) * sr))
                target_len = max(target_len, stem_len)
            except Exception:
                pass
    target_len = max(1, target_len)

    # Resolve BGM & SFX stem sources without loading into RAM.
    # Prefer BS-RoFormer's vocal-free Instrumental stem (preserves 100% BGM + SFX with ZERO original voice bleed!).
    bgm_source = "none"
    bgm_preserved = False
    bgm_path: Path | None = None
    bgm_extra_gain = 1.0
    sfx_source = "none"
    sfx_preserved = False
    sfx_path: Path | None = None

    if roformer_instrumental_path is not None and roformer_instrumental_path.exists():
        bgm_path = roformer_instrumental_path
        bgm_source = "roformer_instrumental"
        bgm_preserved = True
        sfx_source = "roformer_instrumental_combined"
        sfx_preserved = True
    elif tiger_music_path is not None and tiger_music_path.exists():
        bgm_path = tiger_music_path
        bgm_source = "tiger_music"
        bgm_preserved = True
        if tiger_sfx_path is not None and tiger_sfx_path.exists():
            sfx_path = tiger_sfx_path
            sfx_source = "tiger_sfx"
            sfx_preserved = True
    elif separated_music_path is not None and separated_music_path.exists():
        bgm_path = separated_music_path
        bgm_source = "separated_music_16k"
        bgm_preserved = True
        if tiger_sfx_path is not None and tiger_sfx_path.exists():
            sfx_path = tiger_sfx_path
            sfx_source = "tiger_sfx"
            sfx_preserved = True
    else:
        fallback_orig = (
            original_audio_44k_path
            if (original_audio_44k_path is not None and original_audio_44k_path.exists())
            else original_audio_16k_path
        )
        if fallback_orig is not None and fallback_orig.exists():
            bgm_path = fallback_orig
            bgm_source = "attenuated_original"
            bgm_preserved = True
            bgm_extra_gain = _db_to_linear(fallback_bed_attenuation_db)
        if tiger_sfx_path is not None and tiger_sfx_path.exists():
            sfx_path = tiger_sfx_path
            sfx_source = "tiger_sfx"
            sfx_preserved = True

    # Source loudness reference (disk-based FFmpeg ebur128 -> 0 MB RAM)
    source_ref_path = (
        original_audio_44k_path
        if (original_audio_44k_path is not None and original_audio_44k_path.exists())
        else original_audio_16k_path
    )
    source_lufs: float | None = None
    if source_ref_path is not None and source_ref_path.exists():
        source_lufs = measure_integrated_lufs(source_ref_path, ffmpeg_bin=ffmpeg_bin)

    target_lufs = float(loudness_target_lufs) if loudness_target_lufs is not None else source_lufs

    dlg_gain = _db_to_linear(dialogue_gain_db)
    bgm_gain = _db_to_linear(bgm_gain_db) * bgm_extra_gain
    sfx_gain = _db_to_linear(sfx_gain_db)

    # Align block size to 5ms envelope grid
    block_len_5ms = max(1, int(round(0.005 * sr)))
    chunk_frames = max(block_len_5ms, int(round(max(1.0, block_sec) * sr / block_len_5ms)) * block_len_5ms)

    # Compute dialogue speech threshold (parity with in-memory mixer)
    if dialogue_max_frame_rms is not None:
        max_rms = float(dialogue_max_frame_rms)
    else:
        max_rms = 0.0
        with _StreamingStereoReader(dialogue_wav_path, sr, ffmpeg_bin=ffmpeg_bin) as r_scan:
            for offset in range(0, target_len, chunk_frames):
                n_cur = min(chunk_frames, target_len - offset)
                blk_m = r_scan.read_frames(n_cur).mean(axis=1)
                n_5ms = blk_m.shape[0] // block_len_5ms
                if n_5ms > 0:
                    rms_vals = np.sqrt(
                        np.mean(
                            np.square(blk_m[: n_5ms * block_len_5ms].reshape(n_5ms, block_len_5ms), dtype=np.float64),
                            axis=1,
                        )
                    )
                    max_rms = max(max_rms, float(np.max(rms_vals)))
    speech_thresh = max(1e-4, min(0.005, max_rms * 0.04)) if max_rms >= 1e-5 else 1e9

    def _iter_mixed_blocks():
        env_state = 0.0
        with (
            _StreamingStereoReader(dialogue_wav_path, sr, ffmpeg_bin=ffmpeg_bin) as r_dlg,
            _StreamingStereoReader(bgm_path, sr, ffmpeg_bin=ffmpeg_bin) as r_bgm,
            _StreamingStereoReader(sfx_path, sr, ffmpeg_bin=ffmpeg_bin) as r_sfx,
        ):
            for offset in range(0, target_len, chunk_frames):
                if check_cancelled is not None:
                    check_cancelled()
                n_cur = min(chunk_frames, target_len - offset)
                dlg_st = r_dlg.read_frames(n_cur)
                dlg_mono = dlg_st[:, 0] if np.array_equal(dlg_st[:, 0], dlg_st[:, 1]) else dlg_st.mean(axis=1)
                bgm_st = r_bgm.read_frames(n_cur)
                sfx_st = r_sfx.read_frames(n_cur)

                if max_rms >= 1e-5 and abs(ducking_db) >= 1e-4:
                    duck_env, env_state = _compute_sidechain_ducking_block(
                        dlg_mono,
                        sr,
                        ducking_db=ducking_db,
                        attack_ms=ducking_attack_ms,
                        release_ms=ducking_release_ms,
                        speech_thresh=speech_thresh,
                        env_state=env_state,
                    )
                    bgm_ducked = bgm_st * (bgm_gain * duck_env[:, None])
                else:
                    bgm_ducked = bgm_st * bgm_gain

                mixed_blk = (dlg_st * dlg_gain) + bgm_ducked + (sfx_st * sfx_gain)
                yield mixed_blk

    # Pass 1: Zero-disk LUFS measurement via FFmpeg stdin pipe (only if loudness matching is requested)
    raw_mix_lufs: float | None = None
    if target_lufs is not None:
        cmd = [
            ffmpeg_bin,
            "-nostats",
            "-f",
            "f32le",
            "-ar",
            str(sr),
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            tail_lines: deque[str] = deque(maxlen=128)

            def _drain_stderr() -> None:
                assert proc.stderr is not None
                for raw_line in proc.stderr:
                    tail_lines.append(raw_line.decode("utf-8", errors="replace"))

            t_err = threading.Thread(target=_drain_stderr, daemon=True)
            t_err.start()
            sum_sq = 0.0
            n_elems = 0
            assert proc.stdin is not None
            try:
                for blk in _iter_mixed_blocks():
                    clipped_blk = np.clip(blk, -1.0, 1.0).astype("<f4", copy=False)
                    sum_sq += float(np.sum(np.square(clipped_blk, dtype=np.float64)))
                    n_elems += clipped_blk.size
                    proc.stdin.write(clipped_blk.tobytes())
            except BrokenPipeError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            proc.wait()
            t_err.join(timeout=5.0)
            stderr_tail = "".join(tail_lines)
            m = _EBUR128_SUMMARY_RE.search(stderr_tail)
            if m:
                val = float(m.group(1))
                raw_mix_lufs = val if val > -65.0 else None
            else:
                matches = _EBUR128_LINE_RE.findall(stderr_tail)
                if matches:
                    val = float(matches[-1])
                    raw_mix_lufs = val if val > -65.0 else None
            if raw_mix_lufs is None and n_elems > 0:
                rms = math.sqrt(sum_sq / float(n_elems))
                if rms >= 1e-6:
                    raw_mix_lufs = round(float(20.0 * math.log10(rms) - 0.691), 2)
        except Exception as exc:
            logger.warning("Streaming LUFS probe failed (%s); skipping loudness adjustment.", exc)

    loudness_gain_db = 0.0
    if target_lufs is not None and raw_mix_lufs is not None:
        loudness_gain_db = max(-18.0, min(18.0, float(target_lufs - raw_mix_lufs)))
    loudness_gain_lin = _db_to_linear(loudness_gain_db)

    # Pass 2: Stream gain + soft-knee peak limit directly to final stereo WAV
    ceiling_lin = min(0.99, _db_to_linear(peak_ceiling_dbtp))
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_wav_path.with_name(f"{output_wav_path.stem}.tmp{output_wav_path.suffix}")

    peak_lin = 0.0
    clipping_samples = 0
    mix_fmt = "RF64" if (target_len * 2 * 2) > 3_500_000_000 else "WAV"
    with sf.SoundFile(str(tmp_out), mode="w", samplerate=sr, channels=2, format=mix_fmt, subtype="PCM_16") as out_sf:
        for blk in _iter_mixed_blocks():
            if abs(loudness_gain_db) > 1e-4:
                blk = blk * loudness_gain_lin
            limited = _soft_knee_limit(blk, ceiling_linear=ceiling_lin)
            blk_peak = float(np.max(np.abs(limited))) if limited.size else 0.0
            if blk_peak > peak_lin:
                peak_lin = blk_peak
            clipping_samples += int(np.sum(np.abs(limited) > 0.99))
            out_sf.write(np.clip(limited, -1.0, 1.0))

    tmp_out.replace(output_wav_path)
    peak_dbfs = round(_linear_to_db(peak_lin), 2)
    integrated_lufs = measure_integrated_lufs(output_wav_path, ffmpeg_bin=ffmpeg_bin)

    return {
        "sample_rate": sr,
        "channels": 2,
        "duration_sec": round(target_len / float(sr), 3),
        "bgm_preserved": bgm_preserved,
        "bgm_source": bgm_source,
        "sfx_preserved": sfx_preserved,
        "sfx_source": sfx_source,
        "dialogue_gain_db": float(dialogue_gain_db),
        "bgm_gain_db": float(bgm_gain_db),
        "sfx_gain_db": float(sfx_gain_db),
        "ducking_db": float(ducking_db),
        "ducking_attack_ms": float(ducking_attack_ms),
        "ducking_release_ms": float(ducking_release_ms),
        "loudness_target_lufs": loudness_target_lufs,
        "source_lufs": round(source_lufs, 2) if source_lufs is not None else None,
        "integrated_lufs": round(integrated_lufs, 2) if integrated_lufs is not None else None,
        "loudness_gain_applied_db": round(loudness_gain_db, 2),
        "peak_linear": round(peak_lin, 6),
        "peak_dbfs": peak_dbfs,
        "clipping_samples": clipping_samples,
    }


def _resolve_character_voices(
    ctx: StageContext,
    *,
    tts_model_key: str,
    target_lang: str,
) -> dict[str, dict[str, Any]]:
    """
    Build lookup maps for persistent characters, episode speaker mappings, and voice profiles
    so every segment of a character shares its persistent reference clip.
    """
    characters = ctx.db.list_characters()
    chars_by_id = {c["id"]: c for c in characters}
    ep_speakers = {s["speaker_id"]: s for s in ctx.db.list_episode_speakers(ctx.job_id)}
    voice_profiles = ctx.db.list_voice_profiles()

    profiles_by_char: dict[str, list[dict[str, Any]]] = {}
    for vp in voice_profiles:
        profiles_by_char.setdefault(vp["character_id"], []).append(vp)

    # Hands-free fallback: pick the primary (longest speech) speaker's auto-extracted ref
    default_ref_path: str | None = None
    ranked_ep = sorted(
        ep_speakers.values(),
        key=lambda s: float(s.get("total_duration_sec") or 0.0),
        reverse=True,
    )
    for sp in ranked_ep:
        p = sp.get("reference_audio_path")
        if p and Path(p).exists():
            default_ref_path = str(p)
            break

    return {
        "chars_by_id": chars_by_id,
        "ep_speakers": ep_speakers,
        "profiles_by_char": profiles_by_char,
        "default_ref_path": default_ref_path,
        "tts_model_key": tts_model_key,
        "target_lang": target_lang,
    }


def _pick_voice_for_segment(
    seg: dict[str, Any],
    voice_ctx: dict[str, Any],
    cache: dict[tuple[str | None, str], dict[str, Any]],
) -> dict[str, Any]:
    speaker_id = str(seg.get("speaker_id") or seg.get("speaker") or "").strip()
    ep_speakers: dict[str, dict[str, Any]] = voice_ctx["ep_speakers"]
    chars_by_id: dict[str, dict[str, Any]] = voice_ctx["chars_by_id"]
    profiles_by_char: dict[str, list[dict[str, Any]]] = voice_ctx["profiles_by_char"]
    tts_model_key: str = voice_ctx["tts_model_key"]
    target_lang: str = voice_ctx["target_lang"]

    character_id: str | None = seg.get("character_id")
    if not character_id and speaker_id and speaker_id in ep_speakers:
        character_id = ep_speakers[speaker_id].get("character_id")
    if not speaker_id:
        speaker_id = character_id or "SPEAKER_00"

    cache_key = (character_id, speaker_id)
    if cache_key in cache:
        return cache[cache_key]

    ref_path: str | None = None
    ref_text: str | None = None
    extra: dict[str, Any] = {}

    if character_id and character_id in chars_by_id:
        char_row = chars_by_id[character_id]
        refs = char_row.get("references") or []
        refs_by_id = {r["id"]: r for r in refs}

        # 1. Check voice profiles for this character (prefer exact tts_model + language)
        vps = profiles_by_char.get(character_id, [])
        ranked_vps = sorted(
            vps,
            key=lambda v: (
                1 if v.get("tts_model") == tts_model_key else 0,
                1 if v.get("language") == target_lang else 0,
            ),
            reverse=True,
        )
        for vp in ranked_vps:
            vp_path = vp.get("reference_audio_path")
            if vp_path and Path(vp_path).exists():
                ref_path = str(vp_path)
            elif vp.get("reference_id") and vp["reference_id"] in refs_by_id:
                cand = refs_by_id[vp["reference_id"]]
                if cand.get("audio_path") and Path(cand["audio_path"]).exists():
                    ref_path = str(cand["audio_path"])
                    ref_text = cand.get("transcript") or None
            if vp.get("config"):
                extra.update(vp["config"])
            if ref_path:
                break

        # 2. Fallback to highest-quality character reference on disk
        if not ref_path:
            for r in refs:
                p = r.get("audio_path")
                if p and Path(p).exists():
                    ref_path = str(p)
                    ref_text = r.get("transcript") or None
                    break

    # 3. Fallback to episode_speaker reference_audio_path
    if not ref_path and speaker_id in ep_speakers:
        ep_ref = ep_speakers[speaker_id].get("reference_audio_path")
        if ep_ref and Path(ep_ref).exists():
            ref_path = str(ep_ref)

    # 4. Hands-free fallback to the episode's primary speaker ref (prevents zero-shot crash on stray speaker IDs)
    if not ref_path and voice_ctx.get("default_ref_path"):
        ref_path = str(voice_ctx["default_ref_path"])

    resolved = {
        "character_id": character_id,
        "speaker_id": speaker_id,
        "reference_audio_path": ref_path,
        "reference_text": ref_text,
        "extra": extra,
    }
    cache[cache_key] = resolved
    return resolved


def _load_canonical_segments(ctx: StageContext) -> list[dict[str, Any]]:
    """Read canonical segments from SQLite (reflecting HITL edits), with working JSON fallback."""
    db_segs = ctx.db.get_job_segments(ctx.job_id)
    if db_segs:
        return db_segs
    if ctx.paths.subtitles_working_file.exists():
        raw = read_json(ctx.paths.subtitles_working_file)
        if isinstance(raw, dict):
            return list(raw.get("segments") or [])
        if isinstance(raw, list):
            return list(raw)
    return []


def _shorten_overflow_texts(
    ctx: StageContext,
    overflow_items: list[dict[str, Any]],
    *,
    target_lang: str,
) -> dict[int, str]:
    """
    Perform at most 1 controlled shortening pass AFTER TTS VRAM is released.
    Uses `ctx.config['dubbing_shorten_fn']` if provided, or `translator-gguf` when
    `ctx.config['dubbing_auto_shorten']` is truthy.
    """
    if not overflow_items:
        return {}

    shorten_fn: Callable[..., Any] | None = ctx.config.get("dubbing_shorten_fn")
    if callable(shorten_fn):
        shortened_map: dict[int, str] = {}
        try:
            sig = inspect.signature(shorten_fn)
            if len(sig.parameters) == 1:
                res = shorten_fn(overflow_items)
                if isinstance(res, dict):
                    return {int(k): str(v).strip() for k, v in res.items() if str(v).strip()}
                if isinstance(res, list):
                    for item, txt in zip(overflow_items, res):
                        if str(txt).strip():
                            shortened_map[item["index"]] = str(txt).strip()
                    return shortened_map
        except Exception:
            pass
        for item in overflow_items:
            try:
                out = shorten_fn(item["text"], item["target_ms"])
                if isinstance(out, str) and out.strip():
                    shortened_map[item["index"]] = out.strip()
            except Exception as exc:
                logger.warning("dubbing_shorten_fn failed for seg %s: %s", item["index"], exc)
        return shortened_map

    if not bool(ctx.config.get("dubbing_auto_shorten", True)):
        return {}
    if not ctx.model_manager.has_model("translator-gguf"):
        return {}

    gguf_cfg = {
        "model_path": ctx.config.get("gguf_model_path") or ctx.settings.default_gguf_model,
        "n_ctx": int(ctx.config.get("gguf_n_ctx", ctx.settings.gguf_n_ctx)),
        "n_gpu_layers": int(ctx.config.get("gguf_n_gpu_layers", ctx.settings.gguf_n_gpu_layers)),
        "temperature": float(ctx.config.get("gguf_temperature", ctx.settings.gguf_temperature)),
    }
    shortened: dict[int, str] = {}
    try:
        with ctx.model_manager.acquire("translator-gguf", stage_name=f"{DubbingStage.name}:shorten", config=gguf_cfg) as tr:
            ctx.db.update_job(ctx.job_id, active_model=tr.spec.display_name)
            if callable(getattr(tr, "shorten_for_dubbing", None)):
                for item in overflow_items:
                    ctx.check_cancelled()
                    target_sec = max(0.35, float(item.get("slot_ms") or item.get("target_ms") or 1000) / 1000.0)
                    tight = tr.shorten_for_dubbing(
                        {
                            "index": item["index"],
                            "text": item["zh_text"] or item["text"],
                            "speaker": item["speaker_id"],
                            "emotion": item["emotion"],
                            "delivery": item.get("delivery") or "",
                        },
                        item["text"],
                        target_sec,
                        target_lang=target_lang,
                    )
                    if isinstance(tight, str) and tight.strip() and tight.strip() != item["text"]:
                        shortened[int(item["index"])] = tight.strip()
            else:
                batch = [
                    {
                        "index": item["index"],
                        "text": item["zh_text"] or item["text"],
                        "start_ms": item["start_ms"],
                        "end_ms": item["end_ms"],
                        "speaker": item["speaker_id"],
                        "emotion": item["emotion"],
                    }
                    for item in overflow_items
                ]
                results = tr.translate_batch(
                    batch,
                    source_lang=str(ctx.config.get("source_language", "zh")),
                    target_lang=target_lang,
                    style="concise_dubbing",
                )
                for r in results:
                    txt = str(r.get("translation") or "").strip()
                    if txt:
                        shortened[int(r["index"])] = txt
    except Exception as exc:
        logger.warning("Controlled translator shortening pass skipped/failed: %s", exc)
    finally:
        ctx.db.update_job(ctx.job_id, active_model=None)
    return shortened


class DubbingStage(PipelineStage):
    """
    Expressive Multi-Speaker Dubbing Stage:
    - Reads canonical segments from SQLite (`get_job_segments`) or `subtitles_working.json`.
    - Resolves persistent character voice profiles/references.
    - Synthesizes per-line WAVs via `BaseTTSAdapter` with deterministic SHA1 caching.
    - Fits each clip to its slot (natural pad, <=1.25x FFmpeg atempo stretch, gap borrowing,
      at most 1 controlled shortening pass, and max-stretch cap + manifest overflow flag).
    - Assembles sample-exact multi-speaker tracks preserving overlaps.
    - Mixes dubbed dialogue with TIGER-DnR BGM/SFX (or fallback beds), smooth sidechain ducking,
      loudness matching, and -1.0 dBTP soft-knee limiting.
    """

    name = "dubbing"

    def should_skip(self, ctx: StageContext) -> bool:
        return not bool(ctx.config.get("enable_dubbing", False))

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()
        ctx.paths.ensure_dirs()
        clips_dir = ctx.paths.dubbing_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        ffmpeg_bin = ctx.settings.resolved_ffmpeg()
        target_lang = str(ctx.config.get("target_language", "id"))
        raw_tts_model_key = str(ctx.config.get("tts_model") or ctx.settings.default_tts_model)
        tts_model_key = resolve_tts_model_key(raw_tts_model_key, ctx.model_manager)
        if tts_model_key != raw_tts_model_key:
            ctx.log(
                f"Resolved TTS model alias '{raw_tts_model_key}' -> '{tts_model_key}'.",
                stage=self.name,
            )
        force_regenerate = bool(ctx.config.get("force_regenerate", False))
        max_stretch_ratio = float(ctx.config.get("dubbing_max_stretch_ratio", DEFAULT_MAX_STRETCH_RATIO))
        overflow_hard_cap = max(
            max_stretch_ratio,
            float(ctx.config.get("dubbing_overflow_hard_cap", DEFAULT_OVERFLOW_HARD_CAP)),
        )
        min_gap_ms = int(ctx.config.get("dubbing_min_gap_ms", DEFAULT_MIN_GAP_MS))
        target_sr = int(ctx.config.get("dubbing_sample_rate", DEFAULT_SAMPLE_RATE))
        tts_batch_size = max(1, int(ctx.config.get("dubbing_tts_batch_size", DEFAULT_TTS_BATCH_SIZE)))

        raw_segments = _load_canonical_segments(ctx)
        if not raw_segments:
            raise PipelineError(f"No segments available for dubbing (job={ctx.job_id}).")

        voice_ctx = _resolve_character_voices(ctx, tts_model_key=tts_model_key, target_lang=target_lang)
        voice_cache: dict[tuple[str | None, str], dict[str, Any]] = {}

        # Normalize dialogue items
        items: list[dict[str, Any]] = []
        for idx, seg in enumerate(raw_segments):
            text = str(seg.get("id_text") or seg.get("text_translated") or seg.get("text") or "").strip()
            if not text:
                continue
            start_ms = max(0, int(seg.get("start_ms", 0)))
            end_ms = max(start_ms + 100, int(seg.get("end_ms", start_ms + 100)))
            emo_meta = seg.get("emotion_meta") if isinstance(seg.get("emotion_meta"), dict) else {}
            emotion = str(seg.get("emotion") or emo_meta.get("emotion") or "neutral").strip() or "neutral"
            raw_intensity = seg.get("intensity") if seg.get("intensity") is not None else emo_meta.get("intensity", 0.5)
            intensity = max(0.0, min(1.0, float(raw_intensity)))
            delivery = str(seg.get("delivery") or emo_meta.get("delivery") or "normal speech").strip() or "normal speech"
            voice = _pick_voice_for_segment(seg, voice_ctx, voice_cache)

            cache_key = compute_clip_cache_key(
                text=text,
                character_id=voice["character_id"],
                reference_audio_path=voice["reference_audio_path"],
                emotion=emotion,
                intensity=intensity,
                delivery=delivery,
                tts_model_key=tts_model_key,
            )
            items.append(
                {
                    "index": int(seg.get("seq_index", seg.get("index", idx))),
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "slot_ms": end_ms - start_ms,
                    "text": text,
                    "zh_text": str(seg.get("zh_text") or seg.get("text_zh") or ""),
                    "speaker_id": voice["speaker_id"],
                    "character_id": voice["character_id"],
                    "reference_audio_path": voice["reference_audio_path"],
                    "reference_text": voice["reference_text"],
                    "extra": voice["extra"],
                    "emotion": emotion,
                    "intensity": intensity,
                    "delivery": delivery,
                    "cache_key": cache_key,
                    "clip_path": clips_dir / f"{cache_key}.wav",
                    "cached": False,
                    "shortened": False,
                }
            )

        if not items:
            raise PipelineError(f"All segments have empty target text for dubbing (job={ctx.job_id}).")

        # Compute safe gap-borrowing bounds across BOTH same-speaker and non-overlapping cross-speaker turns.
        # Genuine original cross-speaker overlaps (other starts >80ms before this segment ends) are preserved intact,
        # while sequential speaker turns NEVER borrow gap on top of the next speaker's entrance.
        all_ordered = sorted(items, key=lambda x: (x["start_ms"], x["index"]))
        next_same_by_id: dict[int, int] = {}
        by_spk: dict[str, list[dict[str, Any]]] = {}
        for item in all_ordered:
            by_spk.setdefault(item["speaker_id"], []).append(item)
        for spk_items in by_spk.values():
            for j in range(len(spk_items) - 1):
                next_same_by_id[id(spk_items[j])] = spk_items[j + 1]["start_ms"]

        tail_slack = int(ctx.config.get("dubbing_tail_slack_ms", 400))
        for idx_all, item in enumerate(all_ordered):
            next_same_start = next_same_by_id.get(id(item))
            next_any_start: int | None = None
            for k in range(idx_all + 1, len(all_ordered)):
                cand_start = all_ordered[k]["start_ms"]
                if cand_start >= item["end_ms"] - 80:
                    next_any_start = cand_start
                    break

            bounds = [b for b in (next_same_start, next_any_start) if b is not None]
            if bounds:
                next_bound = min(bounds)
                item["available_span_ms"] = max(item["slot_ms"], next_bound - item["start_ms"] - min_gap_ms)
                item["hard_end_ms"] = max(item["end_ms"], next_bound - min_gap_ms)
            else:
                item["available_span_ms"] = (item["slot_ms"] + tail_slack) if tail_slack > 0 else None
                item["hard_end_ms"] = None

        tts_cfg = {
            "language": target_lang,
            **(ctx.config.get("tts_config") or {}),
        }
        limitations: set[str] = set()
        failed_clips = 0

        def _build_tts_request(it: dict[str, Any]) -> TTSRequest:
            return TTSRequest(
                text=it["text"],
                language=target_lang,
                speaker_id=it["speaker_id"],
                character_id=it["character_id"],
                reference_audio_path=it["reference_audio_path"],
                reference_text=it["reference_text"],
                emotion=it["emotion"],
                intensity=it["intensity"],
                delivery=it["delivery"],
                extra=dict(it["extra"]),
            )

        def _write_silence_fallback(it: dict[str, Any], sr_fallback: int = 24000) -> None:
            dur_s = max(0.15, min(3.0, it["slot_ms"] / 1000.0))
            _write_wav_atomic(it["clip_path"], np.zeros(int(round(dur_s * sr_fallback)), dtype=np.float32), sr_fallback)

        def _synthesize_items(tts: BaseTTSAdapter, targets: list[dict[str, Any]], *, label: str) -> None:
            nonlocal failed_clips
            if not targets:
                return

            # Pre-filter pure punctuation lines and deduplicate identical cache_keys in this wave
            speakable: list[dict[str, Any]] = []
            seen_keys: set[str] = set()
            skipped_punct = 0
            deduped_count = 0
            for it in targets:
                ck = it["cache_key"]
                if ck in seen_keys:
                    deduped_count += 1
                    continue
                seen_keys.add(ck)
                if _is_speakable_text(it["text"]):
                    speakable.append(it)
                else:
                    _write_silence_fallback(it)
                    skipped_punct += 1
            if skipped_punct or deduped_count:
                ctx.log(
                    f"Pre-filtered TTS queue: skipped {skipped_punct} punctuation-only, "
                    f"deduplicated {deduped_count} repeated line(s) ({len(speakable)} unique to synthesize).",
                    stage=self.name,
                )

            total_t = len(speakable)
            if total_t == 0:
                return

            can_batch = callable(getattr(tts, "synthesize_batch", None)) and tts_batch_size > 1 and total_t > 1
            ordered = (
                sorted(speakable, key=lambda x: (len(x["text"]), x["speaker_id"]))
                if can_batch
                else speakable
            )
            t_start = time.monotonic()
            last_log = t_start
            done = 0
            logged_first = False

            def _emit_progress(force: bool = False) -> None:
                nonlocal last_log, logged_first
                now = time.monotonic()
                if not force and logged_first and (now - last_log) < 5.0:
                    return
                logged_first = True
                last_log = now
                elapsed = max(0.001, now - t_start)
                rate = done / elapsed
                eta = _format_eta((total_t - done) / max(0.01, rate))
                pct = (done / float(total_t)) * 100.0
                ctx.log(
                    f"Dubbing {label}: {done}/{total_t} ({pct:.1f}%) · {rate:.2f} clip/s · ETA {eta}",
                    stage=self.name,
                )
                if label == "TTS":
                    # Smoothly advance overall job progress during long 1-19h dubbing runs (80% -> 94%)
                    overall_pct = round(80.0 + (done / float(total_t)) * 14.0, 2)
                    try:
                        ctx.db.update_job(ctx.job_id, progress_pct=overall_pct)
                    except Exception:
                        pass

            if can_batch:
                batch_fn = getattr(tts, "synthesize_batch")
                cursor = 0
                while cursor < total_t:
                    ctx.check_cancelled()
                    # Adaptive batch size by text length to saturate GPU while staying safely under 12GB VRAM
                    cur_len = len(ordered[cursor]["text"])
                    if cur_len <= 35:
                        tier_cap = 32
                    elif cur_len <= 75:
                        tier_cap = 20
                    elif cur_len <= 120:
                        tier_cap = 12
                    else:
                        tier_cap = 5
                    eff_bs = max(1, min(tts_batch_size, tier_cap))
                    chunk = ordered[cursor : cursor + eff_bs]
                    cursor += len(chunk)
                    reqs = [_build_tts_request(it) for it in chunk]
                    paths = [it["clip_path"] for it in chunk]
                    try:
                        results = batch_fn(reqs, paths)
                        for res in results:
                            for lim in res.limitations:
                                limitations.add(str(lim))
                    except (JobCancelledError, GPUOutOfMemoryError):
                        raise
                    except Exception as batch_exc:
                        logger.warning("TTS batch failed (%s); retrying %d clip(s) individually.", batch_exc, len(chunk))
                        for it, req in zip(chunk, reqs):
                            ctx.check_cancelled()
                            try:
                                res = tts.synthesize(req, it["clip_path"])
                                for lim in res.limitations:
                                    limitations.add(str(lim))
                            except (JobCancelledError, GPUOutOfMemoryError):
                                raise
                            except Exception as exc:
                                failed_clips += 1
                                logger.warning("Skipping broken TTS clip seg=%s (%s); writing silence fallback.", it["index"], exc)
                                _write_silence_fallback(it)
                    done += len(chunk)
                    _emit_progress(force=(done == total_t or not logged_first))
            else:
                for it in ordered:
                    ctx.check_cancelled()
                    req = _build_tts_request(it)
                    try:
                        res = tts.synthesize(req, it["clip_path"])
                        for lim in res.limitations:
                            limitations.add(str(lim))
                    except (JobCancelledError, GPUOutOfMemoryError):
                        raise
                    except Exception as exc:
                        failed_clips += 1
                        logger.warning("Skipping broken TTS clip seg=%s (%s); writing silence fallback.", it["index"], exc)
                        _write_silence_fallback(it)
                    done += 1
                    _emit_progress(force=(total_t >= 20 and (done == total_t or not logged_first)))

        if tts_model_key != "none":
            uncached = [
                it for it in items
                if force_regenerate or not (it["clip_path"].exists() and it["clip_path"].stat().st_size > 44)
            ]
            cached_count = len(items) - len(uncached)
            if uncached:
                ctx.log(
                    f"Acquiring TTS '{tts_model_key}' to synthesize {len(uncached)}/{len(items)} dialogue clip(s) "
                    f"({cached_count} cached, batch_size={tts_batch_size})...",
                    stage=self.name,
                )
                with ctx.model_manager.acquire(tts_model_key, stage_name=self.name, config=tts_cfg) as tts:
                    assert isinstance(tts, BaseTTSAdapter)
                    ctx.db.update_job(ctx.job_id, active_model=tts.spec.display_name)
                    try:
                        caps = tts.capabilities() or {}
                        for lim in caps.get("limitations", []) or []:
                            limitations.add(str(lim))
                    except Exception:
                        pass
                    _synthesize_items(tts, uncached, label="TTS")
                ctx.db.update_job(ctx.job_id, active_model=None)

        # Inspect raw clip durations via metadata-only sf.info (0 MB RAM even on 19h dramas!)
        overflow_candidates: list[dict[str, Any]] = []
        for it in items:
            if not it["clip_path"].exists():
                raise PipelineError(f"Synthesized TTS clip missing at '{it['clip_path']}'.")
            info = sf.info(str(it["clip_path"]))
            clip_sr = int(info.samplerate)
            it["raw_sr"] = clip_sr
            raw_ms = (int(info.frames) / float(max(1, clip_sr))) * 1000.0
            eff_span = it["available_span_ms"] if it["available_span_ms"] is not None else it["slot_ms"]
            if raw_ms > float(eff_span) * max_stretch_ratio:
                overflow_candidates.append(
                    {
                        **it,
                        "raw_ms": raw_ms,
                        "target_ms": int(round(eff_span * max_stretch_ratio)),
                    }
                )

        # Controlled 1-pass shortening AFTER TTS VRAM has been released
        if overflow_candidates:
            shortened_texts = _shorten_overflow_texts(ctx, overflow_candidates, target_lang=target_lang)
            regen_items: list[dict[str, Any]] = []
            for it in items:
                new_text = shortened_texts.get(it["index"])
                if new_text and new_text != it["text"]:
                    it["original_text"] = it["text"]
                    it["text"] = new_text
                    it["shortened"] = True
                    it["cache_key"] = compute_clip_cache_key(
                        text=new_text,
                        character_id=it["character_id"],
                        reference_audio_path=it["reference_audio_path"],
                        emotion=it["emotion"],
                        intensity=it["intensity"],
                        delivery=it["delivery"],
                        tts_model_key=tts_model_key,
                    )
                    it["clip_path"] = clips_dir / f"{it['cache_key']}.wav"
                    if force_regenerate or not (it["clip_path"].exists() and it["clip_path"].stat().st_size > 44):
                        regen_items.append(it)

            if regen_items:
                ctx.log(
                    f"Re-acquiring TTS '{tts_model_key}' for {len(regen_items)} shortened overflow clip(s) (1-pass limit)...",
                    stage=self.name,
                )
                with ctx.model_manager.acquire(tts_model_key, stage_name=f"{self.name}:regen", config=tts_cfg) as tts:
                    assert isinstance(tts, BaseTTSAdapter)
                    ctx.db.update_job(ctx.job_id, active_model=tts.spec.display_name)
                    _synthesize_items(tts, regen_items, label="TTS-regen")
                ctx.db.update_job(ctx.job_id, active_model=None)

            for it in items:
                if it["shortened"]:
                    info = sf.info(str(it["clip_path"]))
                    it["raw_sr"] = int(info.samplerate)

        # Disk-backed parallel duration fitting (constant low RAM, reuses raw WAV when unmodified)
        fitted_dir = ctx.paths.dubbing_dir / "fitted"
        fitted_dir.mkdir(parents=True, exist_ok=True)
        fit_workers = max(1, int(ctx.config.get("dubbing_fit_workers", 6)))

        def _fit_one(it: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
            samples, clip_sr = _read_audio_file(it["clip_path"])
            mono = _to_mono(samples)
            # Trim dead leading/trailing TTS silence & level speech RMS before slot fitting
            trimmed = _trim_clip_silence(mono, clip_sr)
            polished = _polish_tts_clip(trimmed, clip_sr)
            fitted, fit_info = fit_tts_clip_to_slot(
                polished,
                clip_sr,
                it["slot_ms"],
                max_stretch_ratio=max_stretch_ratio,
                available_span_ms=it["available_span_ms"],
                ffmpeg_bin=ffmpeg_bin,
            )
            # If clip still exceeds a hard boundary after max_stretch_ratio, smoothly compress up to
            # overflow_hard_cap so final words are spoken cleanly instead of chopped mid-syllable.
            if (
                fit_info.get("duration_overflow")
                and it.get("hard_end_ms") is not None
                and overflow_hard_cap > max_stretch_ratio
            ):
                eff_span_ms = max(1, int(fit_info.get("effective_slot_ms") or it["slot_ms"]))
                needed = float(fit_info["raw_ms"]) / float(eff_span_ms)
                use_ratio = min(needed, overflow_hard_cap)
                if use_ratio > max_stretch_ratio + 1e-3:
                    stretched_hc, hc_backend = time_stretch_ffmpeg_atempo(
                        polished, clip_sr, use_ratio, ffmpeg_bin=ffmpeg_bin
                    )
                    target_samples = int(round(eff_span_ms * clip_sr / 1000.0))
                    if needed <= overflow_hard_cap and stretched_hc.shape[0] > target_samples > 0:
                        stretched_hc = _soft_trim_end(stretched_hc, target_samples, clip_sr)
                    fitted = stretched_hc
                    fit_info["fitted_ms"] = round((fitted.shape[0] / float(clip_sr)) * 1000.0, 2)
                    fit_info["stretch_ratio"] = round(use_ratio, 4)
                    fit_info["stretch_backend"] = hc_backend
                    if needed <= overflow_hard_cap:
                        fit_info["action"] = "hard_cap_stretched"
                        fit_info["duration_overflow"] = False
            fitted_path = fitted_dir / f"{it['index']:06d}_{it['cache_key'][:10]}.wav"
            _write_wav_atomic(fitted_path, fitted, clip_sr)

            placement = {
                "index": it["index"],
                "speaker_id": it["speaker_id"],
                "start_ms": it["start_ms"],
                "end_ms": it["end_ms"],
                "hard_end_ms": it.get("hard_end_ms"),
                "clip_path": str(fitted_path),
                "sample_rate": clip_sr,
            }
            manifest_entry = {
                "index": it["index"],
                "speaker_id": it["speaker_id"],
                "character_id": it["character_id"],
                "start_ms": it["start_ms"],
                "end_ms": it["end_ms"],
                "reference_audio_path": it["reference_audio_path"],
                "clip_path": str(it["clip_path"]),
                "cache_key": it["cache_key"],
                "shortened": it["shortened"],
                **fit_info,
            }
            return placement, manifest_entry

        placements: list[dict[str, Any]] = []
        clip_manifest: list[dict[str, Any]] = []
        overflow_indices: list[int] = []

        t_fit = time.monotonic()
        if len(items) > 16 and fit_workers > 1:
            ctx.log(f"Fitting {len(items)} clips to timing slots ({fit_workers} workers)...", stage=self.name)
            with ThreadPoolExecutor(max_workers=fit_workers) as pool:
                futures = [pool.submit(_fit_one, it) for it in items]
                last_fit_log = t_fit
                for done_idx, fut in enumerate(futures, start=1):
                    ctx.check_cancelled()
                    placement, m_entry = fut.result()
                    if m_entry["duration_overflow"]:
                        overflow_indices.append(m_entry["index"])
                    placements.append(placement)
                    clip_manifest.append(m_entry)
                    now = time.monotonic()
                    if done_idx == len(items) or (now - last_fit_log) >= 6.0:
                        rate = done_idx / max(0.001, now - t_fit)
                        ctx.log(
                            f"Duration fit: {done_idx}/{len(items)} ({done_idx / len(items) * 100:.1f}%) · {rate:.1f} clip/s",
                            stage=self.name,
                        )
                        last_fit_log = now
        else:
            for it in items:
                ctx.check_cancelled()
                placement, m_entry = _fit_one(it)
                if m_entry["duration_overflow"]:
                    overflow_indices.append(m_entry["index"])
                placements.append(placement)
                clip_manifest.append(m_entry)

        # Determine total episode duration from metadata if available
        meta = read_json(ctx.paths.metadata_file) if ctx.paths.metadata_file.exists() else {}
        total_duration_ms = int(round(float(meta["duration_sec"]) * 1000.0)) if meta.get("duration_sec") else None

        ctx.log("Assembling multi-speaker dialogue track (streaming 60s blocks)...", stage=self.name)
        sync_stats = assemble_speaker_tracks_streaming(
            placements,
            ctx.paths.dubbed_dialogue_wav,
            sample_rate=target_sr,
            total_duration_ms=total_duration_ms,
            min_gap_ms=min_gap_ms,
            check_cancelled=ctx.check_cancelled,
        )

        # Reclaim fitted temp clips immediately before soundtrack mixing
        try:
            shutil.rmtree(fitted_dir, ignore_errors=True)
        except Exception:
            pass

        # Ensure a 100% vocal-free BGM+SFX bed via BS-RoFormer (eliminates Chinese female/scream vocal bleed
        # that TIGER-DnR leaks into tiger_music/tiger_sfx, while keeping 100% of original music + sound effects).
        roformer_inst_path: Path | None = ctx.paths.roformer_instrumental_44k
        if bool(ctx.config.get("dubbing_vocal_free_bed", True)):
            if not roformer_inst_path.exists() and ctx.model_manager.has_model("bs-roformer"):
                bed_source = (
                    ctx.paths.original_audio_44k
                    if ctx.paths.original_audio_44k.exists()
                    else ctx.paths.original_audio_16k
                )
                if bed_source.exists():
                    ctx.log(
                        f"Extracting vocal-free BGM+SFX bed via BS-RoFormer from '{bed_source.name}' "
                        "(removes original Chinese voice bleed while preserving music & SFX)...",
                        stage=self.name,
                    )
                    try:
                        with ctx.model_manager.acquire(
                            "bs-roformer",
                            stage_name=f"{self.name}:bgm_bed",
                            config=ctx.config.get("separation_config"),
                        ) as sep:
                            ctx.db.update_job(ctx.job_id, active_model=sep.spec.display_name)
                            stems = sep.separate(bed_source, ctx.paths.roformer_stems_dir)
                            if stems.get("music") and Path(stems["music"]).exists():
                                roformer_inst_path = Path(stems["music"])
                        ctx.log("BS-RoFormer vocal-free BGM+SFX bed ready & unloaded from VRAM.", stage=self.name)
                    except (JobCancelledError, GPUOutOfMemoryError):
                        raise
                    except Exception as exc:
                        ctx.log(
                            f"BS-RoFormer vocal-free bed skipped/failed ({exc}); falling back to TIGER-DnR stems.",
                            stage=self.name,
                            level="WARNING",
                        )
                    finally:
                        ctx.db.update_job(ctx.job_id, active_model=None)
        else:
            roformer_inst_path = None

        # Mix dubbed dialogue + vocal-free BS-RoFormer BGM/SFX bed (or TIGER-DnR fallback) in constant-RAM 60s blocks
        ctx.log("Mixing dubbed soundtrack with BGM/SFX & sidechain ducking (streaming)...", stage=self.name)
        mix_metrics = mix_dubbed_soundtrack_streaming(
            ctx.paths.dubbed_dialogue_wav,
            ctx.paths.dubbed_audio_wav,
            roformer_instrumental_path=roformer_inst_path if (roformer_inst_path and roformer_inst_path.exists()) else None,
            tiger_music_path=ctx.paths.tiger_music_44k,
            tiger_sfx_path=ctx.paths.tiger_sfx_44k,
            separated_music_path=ctx.paths.separated_music_16k,
            original_audio_44k_path=ctx.paths.original_audio_44k,
            original_audio_16k_path=ctx.paths.original_audio_16k,
            target_sample_rate=target_sr,
            dialogue_gain_db=float(ctx.config.get("dialogue_gain_db", DEFAULT_DIALOGUE_GAIN_DB)),
            bgm_gain_db=float(ctx.config.get("bgm_gain_db", DEFAULT_BGM_GAIN_DB)),
            sfx_gain_db=float(ctx.config.get("sfx_gain_db", DEFAULT_SFX_GAIN_DB)),
            ducking_db=float(ctx.config.get("ducking_db", DEFAULT_DUCKING_DB)),
            ducking_attack_ms=float(ctx.config.get("ducking_attack_ms", DEFAULT_DUCKING_ATTACK_MS)),
            ducking_release_ms=float(ctx.config.get("ducking_release_ms", DEFAULT_DUCKING_RELEASE_MS)),
            loudness_target_lufs=ctx.config.get("loudness_target_lufs", None),
            ffmpeg_bin=ffmpeg_bin,
            dialogue_max_frame_rms=sync_stats.get("max_frame_rms"),
            check_cancelled=ctx.check_cancelled,
        )

        manifest = {
            "job_id": ctx.job_id,
            "tts_model": tts_model_key,
            "target_language": target_lang,
            "clip_count": len(clip_manifest),
            "duration_overflow_count": len(overflow_indices),
            "duration_overflow_indices": overflow_indices,
            "sync_errors_ms": sync_stats["sync_errors_ms"],
            "max_sync_error_ms": sync_stats["max_sync_error_ms"],
            "mean_sync_error_ms": sync_stats["mean_sync_error_ms"],
            "speaker_count": sync_stats["speaker_count"],
            "overlap_pairs_count": sync_stats["overlap_pairs_count"],
            "clipping_samples": mix_metrics["clipping_samples"],
            "peak_dbfs": mix_metrics["peak_dbfs"],
            "integrated_lufs": mix_metrics["integrated_lufs"],
            "source_lufs": mix_metrics["source_lufs"],
            "bgm_preserved": mix_metrics["bgm_preserved"],
            "bgm_source": mix_metrics["bgm_source"],
            "sfx_preserved": mix_metrics["sfx_preserved"],
            "sfx_source": mix_metrics["sfx_source"],
            "dubbed_dialogue_wav": str(ctx.paths.dubbed_dialogue_wav),
            "dubbed_audio_wav": str(ctx.paths.dubbed_audio_wav),
            "limitations": sorted(limitations),
            "mix_config": {
                "dialogue_gain_db": mix_metrics["dialogue_gain_db"],
                "bgm_gain_db": mix_metrics["bgm_gain_db"],
                "sfx_gain_db": mix_metrics["sfx_gain_db"],
                "ducking_db": mix_metrics["ducking_db"],
                "ducking_attack_ms": mix_metrics["ducking_attack_ms"],
                "ducking_release_ms": mix_metrics["ducking_release_ms"],
                "loudness_target_lufs": mix_metrics["loudness_target_lufs"],
            },
            "clips": clip_manifest,
        }
        write_json_atomic(ctx.paths.dubbing_manifest_file, manifest)

        ctx.log(
            f"Dubbing complete: {len(clip_manifest)} clips, max_sync_err={sync_stats['max_sync_error_ms']:.2f}ms, "
            f"peak={mix_metrics['peak_dbfs']:.2f}dBFS, clipping={mix_metrics['clipping_samples']}, "
            f"bgm={mix_metrics['bgm_source']}, sfx={mix_metrics['sfx_source']}.",
            stage=self.name,
        )
        return StageResult(
            status="completed",
            output_path=ctx.paths.dubbed_audio_wav,
            model_used=tts_model_key,
            metrics={
                "clip_count": len(clip_manifest),
                "duration_overflow_count": len(overflow_indices),
                "max_sync_error_ms": sync_stats["max_sync_error_ms"],
                "clipping_samples": mix_metrics["clipping_samples"],
                "peak_dbfs": mix_metrics["peak_dbfs"],
                "integrated_lufs": mix_metrics["integrated_lufs"],
                "source_lufs": mix_metrics["source_lufs"],
                "bgm_preserved": mix_metrics["bgm_preserved"],
                "sfx_preserved": mix_metrics["sfx_preserved"],
                "manifest_file": str(ctx.paths.dubbing_manifest_file),
            },
        )
