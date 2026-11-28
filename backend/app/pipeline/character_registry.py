"""Persistent Character Registry: clean reference extraction, speaker matching, HITL assignment, and duplicate detection."""

from __future__ import annotations

import logging
import math
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal
import soundfile as sf

from app.adapters.base import BaseSpeakerEmbeddingAdapter, SpeakerEmbeddingResult
from app.adapters.speaker_campp import (
    CAMPP_EMBEDDING_VERSION,
    CAMPP_MODEL_KEY,
    CAMPlusPlusEmbeddingAdapter,
    compute_centroid,
    cosine_similarity,
)
from app.db.database import Database
from app.pipeline.stages.source_separation import (
    compute_audio_rms,
    compute_silero_speech_prob_cpu,
    compute_spectral_features,
)

logger = logging.getLogger(__name__)

DEFAULT_AUTO_MATCH_THRESHOLD = 0.72
DEFAULT_CANDIDATE_THRESHOLD = 0.58
DEFAULT_MIN_MARGIN = 0.05
DEFAULT_DUPLICATE_THRESHOLD = 0.80

DEFAULT_CLEAN_BLEED_RMS_THRESHOLD = 0.15
DEFAULT_MAX_SINGING_RATIO = 0.45
DEFAULT_TARGET_MIN_SEC = 6.0
DEFAULT_TARGET_MAX_SEC = 10.0
DEFAULT_STITCH_TARGET_SEC = 8.0
DEFAULT_STITCH_GAP_MS = 150
DEFAULT_MIN_TOTAL_CLEAN_SEC = 1.5
DEFAULT_MIN_SNR_DB = 3.0
DEFAULT_MIN_RMS = 1e-4
DEFAULT_MAX_SPECTRAL_FLATNESS = 0.45


@dataclass
class SpeakerReferenceClip:
    """Metadata and disk path for an extracted clean speaker reference WAV clip."""

    speaker_id: str
    audio_path: str
    source_type: str  # "original" | "separated"
    duration_sec: float
    snr_db: float
    quality_score: float
    transcript: str = ""
    segment_indices: list[int] = field(default_factory=list)
    start_ms: int = 0
    end_ms: int = 0
    music_to_dialogue_rms: float | None = None
    stitched: bool = False
    sample_rate: int = 16000

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_mono_audio(path: Path | str | None) -> tuple[np.ndarray, int] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    data, sr = sf.read(str(p), dtype="float32", always_2d=True)
    mono = np.ascontiguousarray(data.mean(axis=1), dtype=np.float32)
    return mono, int(sr)


def _resample_audio(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or samples.size == 0:
        return np.ascontiguousarray(samples, dtype=np.float32)
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    res = scipy.signal.resample_poly(samples.astype(np.float64), up, down)
    return np.ascontiguousarray(res, dtype=np.float32)


def _slice_audio_ms(samples: np.ndarray, sr: int, start_ms: int, end_ms: int) -> np.ndarray:
    s_idx = max(0, int(round((start_ms / 1000.0) * sr)))
    e_idx = min(len(samples), int(round((end_ms / 1000.0) * sr)))
    if e_idx <= s_idx:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(samples[s_idx:e_idx], dtype=np.float32)


def _write_wav_atomic(path: Path, samples: np.ndarray, sr: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    sf.write(str(tmp), samples, int(sr), subtype="PCM_16")
    tmp.replace(path)
    return path


def _extract_singing_ratio(seg: dict[str, Any]) -> float | None:
    if seg.get("singing_ratio") is not None:
        return float(seg["singing_ratio"])
    ac = seg.get("acoustic")
    if isinstance(ac, dict) and ac.get("singing_ratio") is not None:
        return float(ac["singing_ratio"])
    return None


def _extract_bleed_ratio(seg: dict[str, Any]) -> float | None:
    if seg.get("music_to_dialogue_rms") is not None:
        return float(seg["music_to_dialogue_rms"])
    if seg.get("bleed_ratio") is not None:
        return float(seg["bleed_ratio"])
    ac = seg.get("acoustic")
    if isinstance(ac, dict):
        if ac.get("music_to_dialogue_rms") is not None:
            return float(ac["music_to_dialogue_rms"])
        if ac.get("bleed_ratio") is not None:
            return float(ac["bleed_ratio"])
    return None


def _compute_non_speech_noise_floor(
    audio: np.ndarray,
    sr: int,
    segments: list[dict[str, Any]],
) -> float:
    """Estimate background noise floor RMS from gaps outside annotated segments (or low-energy frames)."""
    if audio.size == 0:
        return 1e-5
    mask = np.ones(len(audio), dtype=bool)
    for seg in segments:
        s_ms = int(seg.get("start_ms", 0))
        e_ms = int(seg.get("end_ms", 0))
        s_idx = max(0, int(round((s_ms / 1000.0) * sr)))
        e_idx = min(len(audio), int(round((e_ms / 1000.0) * sr)))
        if e_idx > s_idx:
            mask[s_idx:e_idx] = False
    gap_samples = audio[mask]
    if gap_samples.size >= max(160, int(0.1 * sr)):
        gap_rms = compute_audio_rms(gap_samples)
        return max(1e-5, gap_rms)
    # Fallback: 10th percentile of 40ms frame RMS when track has no gaps
    frame_len = max(160, int(0.04 * sr))
    if audio.size < frame_len:
        return 1e-5
    n_frames = audio.size // frame_len
    trimmed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(trimmed, dtype=np.float64), axis=1))
    p10 = float(np.percentile(frame_rms, 10))
    p90 = float(np.percentile(frame_rms, 90))
    # Continuous synthetic harmonic tones have p10 ~= p90; avoid reporting 0 dB SNR for pure clean tones
    if p90 > 0 and p10 > 0.7 * p90:
        return 1e-5
    return max(1e-5, p10)


def _has_cross_speaker_overlap(
    seg_idx: int,
    speaker_id: str,
    start_ms: int,
    end_ms: int,
    all_turns: list[tuple[int, str, int, int]],
    *,
    tolerance_ms: int = 100,
) -> bool:
    for other_idx, other_spk, o_start, o_end in all_turns:
        if other_idx == seg_idx or other_spk == speaker_id:
            continue
        overlap_ms = min(end_ms, o_end) - max(start_ms, o_start)
        if overlap_ms > tolerance_ms:
            return True
    return False


def _score_clip_quality(
    *,
    duration_sec: float,
    snr_db: float,
    source_type: str,
    bleed_ratio: float | None,
    stitched: bool,
    vad_prob: float | None,
    target_min_sec: float,
    target_max_sec: float,
) -> float:
    # Duration score: 1.0 inside [6.0, 10.0], graceful decay outside
    if target_min_sec <= duration_sec <= target_max_sec:
        dur_score = 1.0
    elif duration_sec < target_min_sec:
        dur_score = max(0.15, duration_sec / max(target_min_sec, 1e-6))
    else:
        dur_score = max(0.5, 1.0 - (duration_sec - target_max_sec) * 0.05)

    snr_score = min(1.0, max(0.0, snr_db / 30.0))
    source_bonus = 0.08 if source_type == "original" else 0.0
    bleed_penalty = min(0.25, max(0.0, (bleed_ratio or 0.0) * 0.25))
    stitch_penalty = 0.04 if stitched else 0.0
    vad_component = (0.10 * float(vad_prob)) if vad_prob is not None else 0.06

    score = 0.42 * dur_score + 0.40 * snr_score + vad_component + source_bonus - bleed_penalty - stitch_penalty
    return round(min(1.0, max(0.0, score)), 4)


def extract_clean_speaker_references(
    segments: list[dict[str, Any]],
    *,
    original_audio_path: Path | str | None = None,
    original_44k_path: Path | str | None = None,
    separated_dialogue_path: Path | str | None = None,
    separated_music_path: Path | str | None = None,
    output_dir: Path | str,
    max_refs_per_speaker: int = 3,
    target_min_sec: float = DEFAULT_TARGET_MIN_SEC,
    target_max_sec: float = DEFAULT_TARGET_MAX_SEC,
    stitch_target_sec: float = DEFAULT_STITCH_TARGET_SEC,
    stitch_gap_ms: int = DEFAULT_STITCH_GAP_MS,
    min_total_clean_sec: float = DEFAULT_MIN_TOTAL_CLEAN_SEC,
    max_singing_ratio: float = DEFAULT_MAX_SINGING_RATIO,
    clean_bleed_rms_threshold: float = DEFAULT_CLEAN_BLEED_RMS_THRESHOLD,
    min_snr_db: float = DEFAULT_MIN_SNR_DB,
    min_rms: float = DEFAULT_MIN_RMS,
    max_spectral_flatness: float = DEFAULT_MAX_SPECTRAL_FLATNESS,
    use_silero_vad: bool = False,
) -> dict[str, list[SpeakerReferenceClip]]:
    """
    Extract up to `max_refs_per_speaker` clean, non-overlapping speaker reference WAV clips per speaker.

    Selection & quality rules:
    - Excludes `is_overlap=True`, temporal cross-speaker overlaps, `bleed_suspected=True`,
      and `singing_ratio >= 0.45` (Gate 0.5).
    - Rejects speakers whose total clean speech duration is `< 1.5s`, and rejects low-SNR / silent /
      flat white-noise garbage segments.
    - Prefers `original` audio when `music_to_dialogue_rms <= 0.35`, otherwise uses `separated` dialogue.
    - Prefers 6.0-10.0s clips, stitching short adjacent clean segments of the same speaker with a
      150ms silence gap up to ~8s (capped at 10s).
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    orig_data = _read_mono_audio(original_44k_path) or _read_mono_audio(original_audio_path)
    sep_data = _read_mono_audio(separated_dialogue_path)
    music_data = _read_mono_audio(separated_music_path)

    if orig_data is None and sep_data is None:
        raise ValueError("At least one of original_audio_path or separated_dialogue_path must exist.")

    orig_floor = (
        _compute_non_speech_noise_floor(orig_data[0], orig_data[1], segments) if orig_data is not None else 1e-5
    )
    sep_floor = (
        _compute_non_speech_noise_floor(sep_data[0], sep_data[1], segments) if sep_data is not None else 1e-5
    )

    # Index all speaker turns to guard against unflagged temporal overlaps
    all_turns: list[tuple[int, str, int, int]] = []
    for idx, seg in enumerate(segments):
        spk = str(seg.get("speaker_id") or seg.get("speaker") or "").strip()
        s_ms = int(seg.get("start_ms", 0))
        e_ms = int(seg.get("end_ms", 0))
        if spk and e_ms > s_ms:
            all_turns.append((idx, spk, s_ms, e_ms))

    speaker_candidates: dict[str, list[dict[str, Any]]] = {}
    for idx, seg in enumerate(segments):
        spk = str(seg.get("speaker_id") or seg.get("speaker") or "").strip()
        if not spk:
            continue
        s_ms = int(seg.get("start_ms", 0))
        e_ms = int(seg.get("end_ms", 0))
        if e_ms <= s_ms:
            continue
        if bool(seg.get("is_overlap", False)):
            continue
        if bool(seg.get("bleed_suspected", False)):
            continue
        sing_ratio = _extract_singing_ratio(seg)
        if sing_ratio is not None and sing_ratio >= max_singing_ratio:
            continue
        ac = seg.get("acoustic")
        if isinstance(ac, dict) and ac.get("singing_action") == "hard_drop":
            continue
        if _has_cross_speaker_overlap(idx, spk, s_ms, e_ms, all_turns):
            continue

        # Determine bleed ratio from metadata or separated stems
        bleed_ratio = _extract_bleed_ratio(seg)
        music_rms = None
        if music_data is not None:
            m_slice = _slice_audio_ms(music_data[0], music_data[1], s_ms, e_ms)
            music_rms = compute_audio_rms(m_slice)
            if bleed_ratio is None:
                ref_data = sep_data if sep_data is not None else orig_data
                assert ref_data is not None
                ref_slice = _slice_audio_ms(ref_data[0], ref_data[1], s_ms, e_ms)
                bleed_ratio = music_rms / (compute_audio_rms(ref_slice) + 1e-6)

        use_original = orig_data is not None and (
            bleed_ratio is None or bleed_ratio <= clean_bleed_rms_threshold
        )
        if use_original:
            source_type = "original"
            src_samples, src_sr = orig_data  # type: ignore[misc]
            noise_floor = orig_floor
        elif sep_data is not None:
            source_type = "separated"
            src_samples, src_sr = sep_data
            noise_floor = sep_floor
        else:
            source_type = "original"
            src_samples, src_sr = orig_data  # type: ignore[misc]
            noise_floor = orig_floor

        clip_samples = _slice_audio_ms(src_samples, src_sr, s_ms, e_ms)
        if clip_samples.size < max(160, int(0.1 * src_sr)):
            continue

        speech_rms = compute_audio_rms(clip_samples)
        if speech_rms < min_rms:
            continue

        flatness, _ = compute_spectral_features(clip_samples, src_sr)
        if flatness > max_spectral_flatness:
            continue

        # Estimate SNR: compare speech RMS against separated music stem (if original selected) or background floor
        if music_rms is not None and source_type == "original":
            effective_noise = max(noise_floor, music_rms)
        elif music_rms is not None and source_type == "separated":
            # Separated stem has attenuated music; use track floor unless music bleed dominates
            effective_noise = max(noise_floor, music_rms * 0.25)
        else:
            effective_noise = noise_floor

        # When segment metadata explicitly carried music_to_dialogue_rms without a music stem file,
        # incorporate it into effective noise if original audio was forced.
        if music_rms is None and bleed_ratio is not None and source_type == "original" and bleed_ratio > 0:
            effective_noise = max(effective_noise, speech_rms * bleed_ratio)

        snr_db = float(20.0 * math.log10((speech_rms + 1e-7) / (effective_noise + 1e-7)))
        snr_db = min(45.0, max(-20.0, snr_db))
        if snr_db < min_snr_db:
            continue

        vad_prob = None
        if isinstance(ac, dict) and ac.get("vad_clean_speech_prob") is not None:
            vad_prob = float(ac["vad_clean_speech_prob"])
            if vad_prob < 0.15:
                continue
        elif use_silero_vad:
            clip_16k = _resample_audio(clip_samples, src_sr, 16000)
            vad_prob = compute_silero_speech_prob_cpu(clip_16k, sr=16000)

        dur_sec = float(clip_samples.size) / float(src_sr)
        seg_idx = int(seg.get("seq_index", seg.get("index", idx)))
        transcript = str(seg.get("zh_text") or seg.get("text") or seg.get("transcript") or "").strip()

        speaker_candidates.setdefault(spk, []).append(
            {
                "seg_index": seg_idx,
                "start_ms": s_ms,
                "end_ms": e_ms,
                "duration_sec": dur_sec,
                "samples": clip_samples,
                "sr": src_sr,
                "source_type": source_type,
                "snr_db": snr_db,
                "bleed_ratio": bleed_ratio,
                "vad_prob": vad_prob,
                "transcript": transcript,
            }
        )

    results: dict[str, list[SpeakerReferenceClip]] = {}
    for spk, segs in sorted(speaker_candidates.items()):
        segs.sort(key=lambda item: item["start_ms"])
        total_clean_sec = sum(item["duration_sec"] for item in segs)
        if total_clean_sec < min_total_clean_sec:
            continue

        built_clips: list[dict[str, Any]] = []

        # Partition into standalone 6-10s (or trimmed >10s) clips vs short segments to stitch
        short_pool: list[dict[str, Any]] = []
        for item in segs:
            dur = item["duration_sec"]
            if dur >= target_min_sec:
                samples = item["samples"]
                sr = item["sr"]
                if dur > target_max_sec:
                    max_samples = int(round(target_max_sec * sr))
                    samples = np.ascontiguousarray(samples[:max_samples], dtype=np.float32)
                    dur = float(samples.size) / float(sr)
                q = _score_clip_quality(
                    duration_sec=dur,
                    snr_db=item["snr_db"],
                    source_type=item["source_type"],
                    bleed_ratio=item["bleed_ratio"],
                    stitched=False,
                    vad_prob=item["vad_prob"],
                    target_min_sec=target_min_sec,
                    target_max_sec=target_max_sec,
                )
                built_clips.append(
                    {
                        "samples": samples,
                        "sr": sr,
                        "source_type": item["source_type"],
                        "duration_sec": dur,
                        "snr_db": item["snr_db"],
                        "quality_score": q,
                        "transcript": item["transcript"],
                        "segment_indices": [item["seg_index"]],
                        "start_ms": item["start_ms"],
                        "end_ms": item["start_ms"] + int(round(dur * 1000.0)),
                        "music_to_dialogue_rms": item["bleed_ratio"],
                        "stitched": False,
                    }
                )
            else:
                short_pool.append(item)

        # Stitch short segments chronologically into ~8s clips (6.0-10.0s preferred) with 150ms silence gap
        if short_pool:
            buckets: list[list[dict[str, Any]]] = []
            current_bucket: list[dict[str, Any]] = []
            current_dur = 0.0
            gap_sec = stitch_gap_ms / 1000.0

            for item in short_pool:
                added_dur = item["duration_sec"] + (gap_sec if current_bucket else 0.0)
                if current_bucket and (current_dur + added_dur > target_max_sec or current_dur >= stitch_target_sec):
                    buckets.append(current_bucket)
                    current_bucket = [item]
                    current_dur = item["duration_sec"]
                else:
                    current_bucket.append(item)
                    current_dur += added_dur
            if current_bucket:
                buckets.append(current_bucket)

            for bucket in buckets:
                bucket_dur_raw = sum(x["duration_sec"] for x in bucket) + gap_sec * max(0, len(bucket) - 1)
                if bucket_dur_raw < min_total_clean_sec and built_clips:
                    continue
                if len(bucket) == 1:
                    only = bucket[0]
                    q = _score_clip_quality(
                        duration_sec=only["duration_sec"],
                        snr_db=only["snr_db"],
                        source_type=only["source_type"],
                        bleed_ratio=only["bleed_ratio"],
                        stitched=False,
                        vad_prob=only["vad_prob"],
                        target_min_sec=target_min_sec,
                        target_max_sec=target_max_sec,
                    )
                    built_clips.append(
                        {
                            "samples": only["samples"],
                            "sr": only["sr"],
                            "source_type": only["source_type"],
                            "duration_sec": only["duration_sec"],
                            "snr_db": only["snr_db"],
                            "quality_score": q,
                            "transcript": only["transcript"],
                            "segment_indices": [only["seg_index"]],
                            "start_ms": only["start_ms"],
                            "end_ms": only["end_ms"],
                            "music_to_dialogue_rms": only["bleed_ratio"],
                            "stitched": False,
                        }
                    )
                else:
                    # Harmonize sample rate across stitched turns (prefer native if identical, else 16 kHz)
                    srs = {x["sr"] for x in bucket}
                    clip_sr = next(iter(srs)) if len(srs) == 1 else 16000
                    gap_samples = np.zeros(int(round(gap_sec * clip_sr)), dtype=np.float32)
                    parts: list[np.ndarray] = []
                    for i, x in enumerate(bucket):
                        if i > 0 and gap_samples.size > 0:
                            parts.append(gap_samples)
                        s_arr = _resample_audio(x["samples"], x["sr"], clip_sr) if x["sr"] != clip_sr else x["samples"]
                        parts.append(s_arr)
                    stitched_samples = np.concatenate(parts, axis=0)
                    max_samples = int(round(target_max_sec * clip_sr))
                    if stitched_samples.size > max_samples:
                        stitched_samples = np.ascontiguousarray(stitched_samples[:max_samples], dtype=np.float32)

                    dur = float(stitched_samples.size) / float(clip_sr)
                    weights = [x["duration_sec"] for x in bucket]
                    avg_snr = float(np.average([x["snr_db"] for x in bucket], weights=weights))
                    bleeds = [x["bleed_ratio"] for x in bucket if x["bleed_ratio"] is not None]
                    avg_bleed = float(np.mean(bleeds)) if bleeds else None
                    vads = [x["vad_prob"] for x in bucket if x["vad_prob"] is not None]
                    avg_vad = float(np.mean(vads)) if vads else None
                    src_types = {x["source_type"] for x in bucket}
                    src_type = "original" if src_types == {"original"} else "separated"

                    q = _score_clip_quality(
                        duration_sec=dur,
                        snr_db=avg_snr,
                        source_type=src_type,
                        bleed_ratio=avg_bleed,
                        stitched=True,
                        vad_prob=avg_vad,
                        target_min_sec=target_min_sec,
                        target_max_sec=target_max_sec,
                    )
                    built_clips.append(
                        {
                            "samples": stitched_samples,
                            "sr": clip_sr,
                            "source_type": src_type,
                            "duration_sec": dur,
                            "snr_db": avg_snr,
                            "quality_score": q,
                            "transcript": " ".join(t for t in (x["transcript"] for x in bucket) if t),
                            "segment_indices": [x["seg_index"] for x in bucket],
                            "start_ms": bucket[0]["start_ms"],
                            "end_ms": bucket[-1]["end_ms"],
                            "music_to_dialogue_rms": avg_bleed,
                            "stitched": True,
                        }
                    )

        if not built_clips:
            continue

        # Sort best quality first and persist top `max_refs_per_speaker` clips
        built_clips.sort(key=lambda c: (c["quality_score"], c["snr_db"], c["duration_sec"]), reverse=True)
        top_clips = built_clips[: max(1, int(max_refs_per_speaker))]
        spk_dir = out_root / spk
        spk_dir.mkdir(parents=True, exist_ok=True)

        saved_refs: list[SpeakerReferenceClip] = []
        for rank, clip in enumerate(top_clips, start=1):
            out_wav = spk_dir / f"{spk}_ref_{rank:02d}.wav"
            _write_wav_atomic(out_wav, clip["samples"], clip["sr"])
            saved_refs.append(
                SpeakerReferenceClip(
                    speaker_id=spk,
                    audio_path=str(out_wav),
                    source_type=clip["source_type"],
                    duration_sec=round(float(clip["duration_sec"]), 3),
                    snr_db=round(float(clip["snr_db"]), 2),
                    quality_score=float(clip["quality_score"]),
                    transcript=clip["transcript"],
                    segment_indices=clip["segment_indices"],
                    start_ms=int(clip["start_ms"]),
                    end_ms=int(clip["end_ms"]),
                    music_to_dialogue_rms=(
                        round(float(clip["music_to_dialogue_rms"]), 4)
                        if clip["music_to_dialogue_rms"] is not None
                        else None
                    ),
                    stitched=bool(clip["stitched"]),
                    sample_rate=int(clip["sr"]),
                )
            )
        results[spk] = saved_refs

    return results


class CharacterRegistryService:
    """
    Coordinates cross-episode character matching, HITL speaker-to-character assignment,
    and duplicate character detection using persistent SQLite storage.
    """

    def __init__(
        self,
        db: Database,
        *,
        characters_dir: Path | str,
        embedding_adapter: BaseSpeakerEmbeddingAdapter | None = None,
        auto_match_threshold: float = DEFAULT_AUTO_MATCH_THRESHOLD,
        candidate_threshold: float = DEFAULT_CANDIDATE_THRESHOLD,
        min_margin: float = DEFAULT_MIN_MARGIN,
    ):
        self.db = db
        self.characters_dir = Path(characters_dir)
        self.characters_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_adapter: BaseSpeakerEmbeddingAdapter = (
            embedding_adapter if embedding_adapter is not None else CAMPlusPlusEmbeddingAdapter()
        )
        self.auto_match_threshold = float(auto_match_threshold)
        self.candidate_threshold = float(candidate_threshold)
        self.min_margin = float(min_margin)

    def _ensure_adapter_loaded(self, load_config: dict[str, Any] | None = None) -> bool:
        """Load adapter only if not already loaded; returns True if this call loaded it."""
        if self.embedding_adapter.is_loaded:
            return False
        device = "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                device = "cuda:0"
        except Exception:
            pass
        self.embedding_adapter.load(device, load_config)
        return True

    def _compute_character_centroids(
        self,
        *,
        embedding_model: str,
        embedding_version: str,
    ) -> dict[str, tuple[list[float], dict[str, Any]]]:
        """Compute L2-normalized centroids per character strictly within (embedding_model, embedding_version)."""
        chars = {c["id"]: c for c in self.db.list_characters()}
        rows = self.db.list_character_embeddings(embedding_model=embedding_model)
        grouped: dict[str, tuple[list[list[float]], list[float]]] = {}
        for row in rows:
            if row.get("embedding_version", "v1") != embedding_version:
                continue
            cid = row["character_id"]
            if cid not in chars:
                continue
            vec = row.get("embedding") or []
            if not vec:
                continue
            q = max(0.1, float(row.get("quality_score") or 0.5))
            vecs, weights = grouped.setdefault(cid, ([], []))
            vecs.append(vec)
            weights.append(q)

        centroids: dict[str, tuple[list[float], dict[str, Any]]] = {}
        for cid, (vecs, weights) in grouped.items():
            centroid = compute_centroid(vecs, weights=weights)
            if centroid:
                centroids[cid] = (centroid, chars[cid])
        return centroids

    def process_episode_speakers(
        self,
        job_id: str,
        *,
        segments: list[dict[str, Any]] | None = None,
        original_audio_path: Path | str | None = None,
        original_44k_path: Path | str | None = None,
        separated_dialogue_path: Path | str | None = None,
        separated_music_path: Path | str | None = None,
        episode_refs_dir: Path | str | None = None,
        max_refs_per_speaker: int = 3,
        update_segments: bool = True,
        adapter_config: dict[str, Any] | None = None,
        use_silero_vad: bool = False,
    ) -> dict[str, Any]:
        """
        Extract clean references for each speaker in `job_id`, compute embeddings, match against
        registered characters of the same model & version, and persist results without auto-merging
        ambiguous/unknown speakers.
        """
        db_segments = self.db.get_job_segments(job_id)
        active_segments = segments if segments is not None else db_segments
        if not active_segments:
            return {
                "job_id": job_id,
                "embedding_model": self.embedding_adapter.spec.key,
                "embedding_version": None,
                "speakers": [],
            }

        refs_dir = (
            Path(episode_refs_dir)
            if episode_refs_dir is not None
            else (self.characters_dir / "_episode_refs" / job_id)
        )

        extracted = extract_clean_speaker_references(
            active_segments,
            original_audio_path=original_audio_path,
            original_44k_path=original_44k_path,
            separated_dialogue_path=separated_dialogue_path,
            separated_music_path=separated_music_path,
            output_dir=refs_dir,
            max_refs_per_speaker=max_refs_per_speaker,
            use_silero_vad=use_silero_vad,
        )

        # Compute turn counts and total durations across all segments per speaker
        speaker_stats: dict[str, dict[str, float | int]] = {}
        for seg in active_segments:
            spk = str(seg.get("speaker_id") or seg.get("speaker") or "").strip()
            if not spk:
                continue
            st = speaker_stats.setdefault(spk, {"turn_count": 0, "total_duration_sec": 0.0})
            st["turn_count"] = int(st["turn_count"]) + 1
            dur_s = max(0, int(seg.get("end_ms", 0)) - int(seg.get("start_ms", 0))) / 1000.0
            st["total_duration_sec"] = float(st["total_duration_sec"]) + dur_s

        loaded_here = False
        has_any_refs = any(bool(v) for v in extracted.values())
        if has_any_refs:
            loaded_here = self._ensure_adapter_loaded(adapter_config)

        speaker_summaries: list[dict[str, Any]] = []
        speaker_assignments: dict[str, tuple[str | None, float | None]] = {}
        detected_model = self.embedding_adapter.spec.key or CAMPP_MODEL_KEY
        detected_version: str | None = None
        centroid_cache: dict[tuple[str, str], dict[str, tuple[list[float], dict[str, Any]]]] = {}

        try:
            for spk in sorted(speaker_stats.keys()):
                stats = speaker_stats[spk]
                clips = extracted.get(spk, [])
                if not clips:
                    self.db.upsert_episode_speaker(
                        job_id=job_id,
                        speaker_id=spk,
                        character_id=None,
                        embedding_model=None,
                        embedding=None,
                        match_confidence=None,
                        match_status="unassigned",
                        turn_count=int(stats["turn_count"]),
                        total_duration_sec=round(float(stats["total_duration_sec"]), 3),
                        reference_audio_path=None,
                    )
                    speaker_assignments[spk] = (None, None)
                    speaker_summaries.append(
                        {
                            "speaker_id": spk,
                            "character_id": None,
                            "match_status": "unassigned",
                            "match_confidence": None,
                            "candidates": [],
                            "turn_count": int(stats["turn_count"]),
                            "total_duration_sec": round(float(stats["total_duration_sec"]), 3),
                            "reference_audio_path": None,
                            "reference_clips": [],
                            "reason": "insufficient_clean_speech",
                        }
                    )
                    continue

                best_clip = clips[0]
                emb_res: SpeakerEmbeddingResult = self.embedding_adapter.extract_embedding(best_clip.audio_path)
                detected_model = emb_res.embedding_model
                detected_version = emb_res.embedding_version

                cache_key = (emb_res.embedding_model, emb_res.embedding_version)
                if cache_key not in centroid_cache:
                    centroid_cache[cache_key] = self._compute_character_centroids(
                        embedding_model=emb_res.embedding_model,
                        embedding_version=emb_res.embedding_version,
                    )
                centroids = centroid_cache[cache_key]

                scored: list[tuple[str, float, dict[str, Any]]] = []
                for cid, (centroid, char_row) in centroids.items():
                    if len(centroid) != len(emb_res.embedding):
                        continue
                    sim = cosine_similarity(emb_res.embedding, centroid)
                    scored.append((cid, sim, char_row))
                scored.sort(key=lambda item: item[1], reverse=True)

                candidates = [
                    {
                        "character_id": cid,
                        "display_name": char_row["display_name"],
                        "similarity": round(float(sim), 4),
                    }
                    for cid, sim, char_row in scored
                    if sim >= self.candidate_threshold
                ]

                matched_char_id: str | None = None
                match_status = "unassigned"
                match_confidence: float | None = None

                if scored:
                    best_cid, best_sim, _ = scored[0]
                    second_sim = scored[1][1] if len(scored) > 1 else -1.0
                    margin = (best_sim - second_sim) if len(scored) > 1 else float("inf")
                    match_confidence = round(float(best_sim), 4)
                    if best_sim >= self.auto_match_threshold and margin >= self.min_margin:
                        matched_char_id = best_cid
                        match_status = "auto_matched"

                self.db.upsert_episode_speaker(
                    job_id=job_id,
                    speaker_id=spk,
                    character_id=matched_char_id,
                    embedding_model=emb_res.embedding_model,
                    embedding=emb_res.embedding,
                    match_confidence=match_confidence,
                    match_status=match_status,
                    turn_count=int(stats["turn_count"]),
                    total_duration_sec=round(float(stats["total_duration_sec"]), 3),
                    reference_audio_path=best_clip.audio_path,
                )
                speaker_assignments[spk] = (matched_char_id, match_confidence)
                speaker_summaries.append(
                    {
                        "speaker_id": spk,
                        "character_id": matched_char_id,
                        "match_status": match_status,
                        "match_confidence": match_confidence,
                        "candidates": candidates,
                        "turn_count": int(stats["turn_count"]),
                        "total_duration_sec": round(float(stats["total_duration_sec"]), 3),
                        "reference_audio_path": best_clip.audio_path,
                        "reference_clips": [c.to_dict() for c in clips],
                        "embedding_model": emb_res.embedding_model,
                        "embedding_version": emb_res.embedding_version,
                    }
                )
        finally:
            if loaded_here:
                self.embedding_adapter.unload()

        if update_segments and db_segments:
            updated_rows: list[dict[str, Any]] = []
            for seg in db_segments:
                row = dict(seg)
                spk = str(row.get("speaker") or "").strip()
                if spk in speaker_assignments:
                    cid, conf = speaker_assignments[spk]
                    row["character_id"] = cid
                    row["speaker_confidence"] = conf
                updated_rows.append(row)
            self.db.replace_job_segments(job_id, updated_rows)

        return {
            "job_id": job_id,
            "embedding_model": detected_model,
            "embedding_version": detected_version,
            "speakers": speaker_summaries,
        }

    def assign_speaker_to_character(
        self,
        job_id: str,
        speaker_id: str,
        character_id: str,
        *,
        add_reference: bool = True,
        embedding_version: str | None = None,
        source_type: str = "original",
        snr_db: float = 0.0,
        quality_score: float = 0.85,
        transcript: str = "",
    ) -> dict[str, Any]:
        """
        Manual HITL override assigning `speaker_id` in `job_id` to `character_id`.
        Persists across `episode_speakers`, `segments`, `character_embeddings`, and `character_references`
        (copying reference WAV to `characters_dir / character_id / refs/` so it survives deleting the job).
        """
        character = self.db.get_character(character_id)
        if character is None:
            raise ValueError(f"Character '{character_id}' does not exist.")

        ep_speakers = {s["speaker_id"]: s for s in self.db.list_episode_speakers(job_id)}
        ep_spk = ep_speakers.get(speaker_id)

        updated_ep = self.db.upsert_episode_speaker(
            job_id=job_id,
            speaker_id=speaker_id,
            character_id=character_id,
            match_confidence=1.0,
            match_status="manual_assigned",
        )

        # Update segments for this job
        segs = self.db.get_job_segments(job_id)
        updated_seg_count = 0
        if segs:
            new_segs: list[dict[str, Any]] = []
            for s in segs:
                row = dict(s)
                if str(row.get("speaker") or "").strip() == speaker_id:
                    row["character_id"] = character_id
                    row["speaker_confidence"] = 1.0
                    updated_seg_count += 1
                new_segs.append(row)
            self.db.replace_job_segments(job_id, new_segs)

        # Persist episode speaker's embedding into character_embeddings if available
        added_embedding: dict[str, Any] | None = None
        if ep_spk and ep_spk.get("embedding"):
            emb_model = ep_spk.get("embedding_model") or self.embedding_adapter.spec.key or CAMPP_MODEL_KEY
            emb_ver = embedding_version or getattr(
                self.embedding_adapter, "_embedding_version", CAMPP_EMBEDDING_VERSION
            )
            existing_embs = self.db.list_character_embeddings(
                character_id=character_id,
                embedding_model=emb_model,
            )
            already_from_job = any(
                e.get("source_job_id") == job_id and e.get("embedding_version") == emb_ver
                for e in existing_embs
            )
            if not already_from_job:
                added_embedding = self.db.add_character_embedding(
                    character_id=character_id,
                    embedding_model=emb_model,
                    embedding=list(ep_spk["embedding"]),
                    embedding_version=emb_ver,
                    source_job_id=job_id,
                    quality_score=float(quality_score),
                )

        # Copy reference clip to persistent character directory & record in character_references
        added_reference: dict[str, Any] | None = None
        ref_src_raw = ep_spk.get("reference_audio_path") if ep_spk else None
        if add_reference and ref_src_raw:
            src_path = Path(ref_src_raw)
            if src_path.exists():
                refs_dir = self.characters_dir / character_id / "refs"
                refs_dir.mkdir(parents=True, exist_ok=True)
                dest_name = f"{job_id}_{speaker_id}_{uuid.uuid4().hex[:6]}{src_path.suffix or '.wav'}"
                dest_path = refs_dir / dest_name
                shutil.copy2(src_path, dest_path)

                duration_sec = 0.0
                try:
                    info = sf.info(str(dest_path))
                    duration_sec = round(float(info.duration), 3)
                except Exception:
                    pass

                added_reference = self.db.add_character_reference(
                    character_id=character_id,
                    audio_path=str(dest_path),
                    source_job_id=job_id,
                    source_type=source_type,
                    duration_sec=duration_sec,
                    snr_db=float(snr_db),
                    quality_score=float(quality_score),
                    transcript=transcript,
                )

        return {
            "job_id": job_id,
            "speaker_id": speaker_id,
            "character_id": character_id,
            "episode_speaker": updated_ep,
            "updated_segments": updated_seg_count,
            "added_embedding": added_embedding,
            "added_reference": added_reference,
        }

    def find_duplicate_characters(
        self,
        *,
        similarity_threshold: float = DEFAULT_DUPLICATE_THRESHOLD,
        embedding_model: str | None = None,
        embedding_version: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Compute pairwise centroid cosine similarity across registered characters (strictly within each
        `(embedding_model, embedding_version)` pair) and return duplicate candidates without auto-merging.
        """
        chars = {c["id"]: c for c in self.db.list_characters()}
        rows = self.db.list_character_embeddings(embedding_model=embedding_model)

        # Group by (embedding_model, embedding_version) -> character_id -> (vectors, weights)
        buckets: dict[tuple[str, str], dict[str, tuple[list[list[float]], list[float]]]] = {}
        for row in rows:
            ver = str(row.get("embedding_version") or "v1")
            if embedding_version is not None and ver != embedding_version:
                continue
            cid = row["character_id"]
            if cid not in chars:
                continue
            vec = row.get("embedding") or []
            if not vec:
                continue
            model = str(row["embedding_model"])
            q = max(0.1, float(row.get("quality_score") or 0.5))
            char_map = buckets.setdefault((model, ver), {})
            vecs, weights = char_map.setdefault(cid, ([], []))
            vecs.append(vec)
            weights.append(q)

        duplicates: list[dict[str, Any]] = []
        for (model, ver), char_map in sorted(buckets.items()):
            centroids: list[tuple[str, list[float]]] = []
            for cid in sorted(char_map.keys()):
                vecs, weights = char_map[cid]
                centroid = compute_centroid(vecs, weights=weights)
                if centroid:
                    centroids.append((cid, centroid))

            for i in range(len(centroids)):
                cid_a, vec_a = centroids[i]
                for j in range(i + 1, len(centroids)):
                    cid_b, vec_b = centroids[j]
                    if len(vec_a) != len(vec_b):
                        continue
                    sim = cosine_similarity(vec_a, vec_b)
                    if sim >= similarity_threshold:
                        duplicates.append(
                            {
                                "character_a_id": cid_a,
                                "character_a_name": chars[cid_a]["display_name"],
                                "character_b_id": cid_b,
                                "character_b_name": chars[cid_b]["display_name"],
                                "similarity": round(float(sim), 4),
                                "embedding_model": model,
                                "embedding_version": ver,
                            }
                        )

        duplicates.sort(key=lambda d: d["similarity"], reverse=True)
        return duplicates
