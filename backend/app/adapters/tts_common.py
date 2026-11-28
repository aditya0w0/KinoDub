"""Shared utilities for Phase 5 Pluggable TTS Adapters.

Provides:
- Canonical 12-emotion x 9-delivery engine profile mapping with honest capability/limitation reporting
- Persistent character voice reference selection & database voice-profile resolution
- Atomic mono WAV writer
- CUDA OOM recovery with deterministic VRAM cleanup and optional CPU fallback
"""

from __future__ import annotations

import logging
import math
import os
import uuid
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import soundfile as sf

from app.adapters.emotion_analyzer import (
    CANONICAL_DELIVERIES,
    CANONICAL_DELIVERY_SET,
    CANONICAL_EMOTIONS,
    CANONICAL_EMOTION_SET,
)
from app.core.exceptions import GPUOutOfMemoryError
from app.core.model_manager import force_release_cuda_memory

logger = logging.getLogger(__name__)

T = TypeVar("T")

QWEN3_NATIVE_LANGUAGES: tuple[str, ...] = (
    "zh",
    "en",
    "ja",
    "ko",
    "de",
    "fr",
    "ru",
    "pt",
    "es",
    "it",
)

COSYVOICE3_NATIVE_LANGUAGES: tuple[str, ...] = (
    "zh",
    "en",
    "ja",
    "ko",
    "de",
    "es",
    "fr",
    "it",
    "ru",
)

CHATTERBOX_MULTILINGUAL_LANGUAGES: tuple[str, ...] = (
    "ar",
    "da",
    "de",
    "el",
    "en",
    "es",
    "fi",
    "fr",
    "he",
    "hi",
    "it",
    "ja",
    "ko",
    "ms",
    "nl",
    "no",
    "pl",
    "pt",
    "ru",
    "sv",
    "sw",
    "tr",
    "zh",
)

# Emotion -> base prosodic modifiers (at intensity = 1.0)
_EMOTION_BASE_STYLE: dict[str, dict[str, float | str]] = {
    "neutral": {
        "pitch_shift": 0.0,
        "rate_scale": 1.0,
        "energy_scale": 1.0,
        "exaggeration": 0.30,
        "cfg_weight": 0.50,
        "cue": "calm, balanced, natural conversational tone",
    },
    "happy": {
        "pitch_shift": 1.4,
        "rate_scale": 1.07,
        "energy_scale": 1.12,
        "exaggeration": 0.62,
        "cfg_weight": 0.45,
        "cue": "warm, cheerful, smiling, bright tone",
    },
    "sad": {
        "pitch_shift": -1.4,
        "rate_scale": 0.88,
        "energy_scale": 0.82,
        "exaggeration": 0.55,
        "cfg_weight": 0.50,
        "cue": "melancholic, heavy-hearted, subdued sorrowful tone",
    },
    "angry": {
        "pitch_shift": 1.8,
        "rate_scale": 1.12,
        "energy_scale": 1.32,
        "exaggeration": 0.85,
        "cfg_weight": 0.38,
        "cue": "sharp, tense, indignant, forceful angry tone",
    },
    "shy": {
        "pitch_shift": 0.8,
        "rate_scale": 0.92,
        "energy_scale": 0.78,
        "exaggeration": 0.42,
        "cfg_weight": 0.55,
        "cue": "bashful, timid, restrained, bashfully soft tone",
    },
    "hurt": {
        "pitch_shift": -0.8,
        "rate_scale": 0.90,
        "energy_scale": 0.84,
        "exaggeration": 0.60,
        "cfg_weight": 0.48,
        "cue": "wounded, betrayed, aching, vulnerable tone",
    },
    "crying": {
        "pitch_shift": -0.6,
        "rate_scale": 0.84,
        "energy_scale": 0.86,
        "exaggeration": 0.88,
        "cfg_weight": 0.38,
        "cue": "tearful, choking back sobs, distressed weeping tone",
    },
    "surprised": {
        "pitch_shift": 2.2,
        "rate_scale": 1.10,
        "energy_scale": 1.18,
        "exaggeration": 0.75,
        "cfg_weight": 0.42,
        "cue": "startled, astonished, wide-eyed reactive tone",
    },
    "fearful": {
        "pitch_shift": 1.5,
        "rate_scale": 1.08,
        "energy_scale": 0.88,
        "exaggeration": 0.78,
        "cfg_weight": 0.40,
        "cue": "anxious, frightened, tense, alarmed tone",
    },
    "sarcastic": {
        "pitch_shift": -0.4,
        "rate_scale": 0.94,
        "energy_scale": 1.02,
        "exaggeration": 0.64,
        "cfg_weight": 0.48,
        "cue": "dry, ironic, mocking, bitingly sarcastic tone",
    },
    "excited": {
        "pitch_shift": 2.4,
        "rate_scale": 1.16,
        "energy_scale": 1.26,
        "exaggeration": 0.84,
        "cfg_weight": 0.38,
        "cue": "enthusiastic, thrilled, lively, eager tone",
    },
    "frustrated": {
        "pitch_shift": 0.9,
        "rate_scale": 1.06,
        "energy_scale": 1.16,
        "exaggeration": 0.72,
        "cfg_weight": 0.44,
        "cue": "exasperated, irritated, impatient, strained tone",
    },
}

# Delivery -> additive / multiplicative prosodic modifiers
_DELIVERY_MODIFIERS: dict[str, dict[str, float | str]] = {
    "normal speech": {
        "pitch_delta": 0.0,
        "rate_mult": 1.0,
        "energy_mult": 1.0,
        "exag_delta": 0.0,
        "cue": "clear natural speech delivery",
    },
    "whisper": {
        "pitch_delta": -0.5,
        "rate_mult": 0.90,
        "energy_mult": 0.58,
        "exag_delta": -0.10,
        "cue": "hushed, airy whisper close to the microphone",
    },
    "shouting": {
        "pitch_delta": 1.5,
        "rate_mult": 1.08,
        "energy_mult": 1.38,
        "exag_delta": 0.18,
        "cue": "loud, projecting, shouting vocal delivery",
    },
    "soft speech": {
        "pitch_delta": -0.4,
        "rate_mult": 0.93,
        "energy_mult": 0.72,
        "exag_delta": -0.06,
        "cue": "gentle, quiet, tender soft-spoken delivery",
    },
    "hesitant": {
        "pitch_delta": -0.2,
        "rate_mult": 0.86,
        "energy_mult": 0.88,
        "exag_delta": 0.02,
        "cue": "halting, uncertain, pausing hesitantly between phrases",
    },
    "trembling": {
        "pitch_delta": 0.4,
        "rate_mult": 0.91,
        "energy_mult": 0.84,
        "exag_delta": 0.14,
        "cue": "quavering, unsteady, trembling voice with slight vocal shake",
    },
    "breathless": {
        "pitch_delta": 0.6,
        "rate_mult": 1.15,
        "energy_mult": 0.90,
        "exag_delta": 0.12,
        "cue": "rushed, urgent, tense out-of-breath delivery without gasping noises",
    },
    "laughing": {
        "pitch_delta": 1.1,
        "rate_mult": 1.06,
        "energy_mult": 1.14,
        "exag_delta": 0.16,
        "cue": "lighthearted, chuckling, laughing while speaking",
    },
    "crying": {
        "pitch_delta": -0.6,
        "rate_mult": 0.85,
        "energy_mult": 0.86,
        "exag_delta": 0.18,
        "cue": "sobbing, tear-choked, breaking voice",
    },
}


def normalize_emotion_label(emotion: str | None) -> tuple[str, bool]:
    raw = (emotion or "neutral").strip().lower()
    if raw in CANONICAL_EMOTION_SET:
        return raw, True
    return "neutral", False


def normalize_delivery_label(delivery: str | None) -> tuple[str, bool]:
    raw = (delivery or "normal speech").strip().lower()
    if raw in CANONICAL_DELIVERY_SET:
        return raw, True
    return "normal speech", False


def _intensity_descriptor(intensity: float) -> str:
    if intensity >= 0.8:
        return "intense"
    if intensity >= 0.55:
        return "moderate"
    if intensity >= 0.25:
        return "mild"
    return "subtle"


def map_emotion_to_tts_profile(
    engine: str,
    emotion: str,
    intensity: float,
    delivery: str,
    *,
    language: str = "id",
    model_id: str | None = None,
) -> dict[str, Any]:
    """Map canonical emotion, intensity [0..1], and delivery to engine-specific conditioning.

    Returns `{prompt_instruct, style_params, supported, limitation_note, ...}` and reports
    engine/model/language limitations honestly rather than pretending full support.
    """
    eng = (engine or "mock").strip().lower()
    em, em_valid = normalize_emotion_label(emotion)
    dl, dl_valid = normalize_delivery_label(delivery)
    inten = float(max(0.0, min(1.0, float(intensity))))
    lang = (language or "id").strip().lower()

    base = _EMOTION_BASE_STYLE[em]
    mod = _DELIVERY_MODIFIERS[dl]

    # Blend from neutral (0.0) toward full emotion at intensity `inten`, then apply delivery
    raw_pitch = float(base["pitch_shift"]) * inten + float(mod["pitch_delta"]) * max(0.35, inten)
    raw_rate = (1.0 + (float(base["rate_scale"]) - 1.0) * inten) * float(mod["rate_mult"])
    raw_energy = (1.0 + (float(base["energy_scale"]) - 1.0) * inten) * float(mod["energy_mult"])
    raw_exag = 0.25 + (float(base["exaggeration"]) - 0.25) * inten + float(mod["exag_delta"])
    raw_cfg = float(base["cfg_weight"])

    style_params = {
        "pitch_shift": round(float(max(-4.0, min(4.0, raw_pitch))), 3),
        "rate_scale": round(float(max(0.70, min(1.35, raw_rate))), 3),
        "energy_scale": round(float(max(0.50, min(1.50, raw_energy))), 3),
        "exaggeration": round(float(max(0.05, min(1.0, raw_exag))), 3),
        "cfg_weight": round(float(max(0.15, min(1.0, raw_cfg))), 3),
    }

    inten_word = _intensity_descriptor(inten)
    desc_core = f"Speak with {inten_word} {em} emotion ({base['cue']}) and {mod['cue']}."
    limitations: list[str] = []
    if not em_valid:
        limitations.append(f"Unknown emotion '{emotion}' mapped to 'neutral'.")
    if not dl_valid:
        limitations.append(f"Unknown delivery '{delivery}' mapped to 'normal speech'.")

    supported = True
    prompt_instruct = desc_core

    if eng in ("qwen3", "qwen3-tts"):
        eng = "qwen3"
        mid_lower = (model_id or "").lower()
        is_custom_voice = "customvoice" in mid_lower or "voicedesign" in mid_lower
        if lang not in QWEN3_NATIVE_LANGUAGES:
            limitations.append(
                f"Language '{lang}' is not natively trained on Qwen3-TTS (native: {', '.join(QWEN3_NATIVE_LANGUAGES)}); "
                "synthesis uses cross-lingual zero-shot transfer and may exhibit accent drift."
            )
        if not is_custom_voice:
            # Base models rely purely on reference audio cloning without text instruct conditioning
            prompt_instruct = ""
            if em != "neutral" or dl != "normal speech":
                supported = False
                limitations.append(
                    "Qwen3-TTS Base relies purely on reference-audio prompt cloning without VoiceDesign/CustomVoice "
                    "text instruct conditioning; emotion and vocal delivery depend on the reference clip and style_params."
                )
        else:
            prompt_instruct = desc_core
            if dl in ("laughing", "crying", "trembling", "breathless"):
                limitations.append(
                    f"Qwen3-TTS CustomVoice approximates '{dl}' delivery via natural-language instruct; "
                    "non-speech vocalizations (sobs/laughter) are best-effort."
                )

    elif eng in ("cosyvoice3", "cosyvoice", "fun-cosyvoice3"):
        eng = "cosyvoice3"
        if lang not in COSYVOICE3_NATIVE_LANGUAGES:
            limitations.append(
                f"Language '{lang}' is not natively trained on CosyVoice 3 (native: 9 languages + 18 Chinese dialects); "
                "synthesis uses cross-lingual zero-shot cloning."
            )
        # Official CosyVoice3 instruct2 prompt format requires <|endofprompt|> marker
        prompt_instruct = f"You are a helpful assistant. {desc_core}<|endofprompt|>"
        if dl in ("laughing", "crying", "trembling"):
            limitations.append(
                f"CosyVoice 3 instruct2 controls '{dl}' through prompt text; extreme paralinguistic bursts may vary."
            )

    elif eng == "chatterbox":
        if lang == "id":
            limitations.append(
                "ChatterboxMultilingualTTS does not list Indonesian ('id') natively; falls back to Malay ('ms') / "
                "cross-lingual phonetics."
            )
        elif lang not in CHATTERBOX_MULTILINGUAL_LANGUAGES:
            limitations.append(
                f"Language '{lang}' is outside Chatterbox's 23 supported languages; pronunciation may degrade."
            )
        # Chatterbox uses scalar exaggeration & cfg_weight rather than natural-language instruct prompts
        prompt_instruct = ""
        if dl != "normal speech":
            supported = False
            limitations.append(
                f"Chatterbox lacks text instruct or fine-grained delivery control for '{dl}'; "
                "expressiveness is approximated solely via exaggeration and cfg_weight."
            )

    elif eng == "mock":
        prompt_instruct = desc_core
        supported = True

    else:
        limitations.append(f"Unknown TTS engine '{engine}'; using generic prosody profile.")
        supported = False

    limitation_note = " ".join(limitations) if limitations else None

    return {
        "engine": eng,
        "emotion": em,
        "intensity": round(inten, 4),
        "delivery": dl,
        "prompt_instruct": prompt_instruct,
        "style_params": style_params,
        "supported": supported,
        "limitation_note": limitation_note,
        "limitations": limitations,
    }


def select_best_voice_reference(
    references: list[dict[str, Any]],
    *,
    target_emotion: str | None = None,
    preferred_source_type: str = "original",
) -> dict[str, Any] | None:
    """Select the highest-quality existing WAV reference clip for voice cloning.

    Filters out missing/empty files and unusable clips (overlaps, suspected bleed,
    <0.5s fragments, or <0 dB SNR). Scores remaining clips by `quality_score`,
    duration proximity to 6-10s, SNR, source_type preference, and emotion affinity.
    """
    if not references:
        return None

    target_em = (target_emotion or "").strip().lower() or None
    scored: list[tuple[float, dict[str, Any]]] = []

    for ref in references:
        if not isinstance(ref, dict):
            continue
        raw_path = ref.get("audio_path") or ref.get("path")
        if not raw_path:
            continue
        p = Path(str(raw_path))
        if not p.is_file():
            continue
        try:
            if p.stat().st_size <= 44:  # smaller than or equal to empty WAV header
                continue
        except OSError:
            continue

        if bool(ref.get("is_overlap", False)) or bool(ref.get("bleed_suspected", False)):
            continue
        if bool(ref.get("is_noisy", False)):
            continue

        dur_raw = ref.get("duration_sec")
        dur: float | None = float(dur_raw) if dur_raw is not None else None
        if dur is not None and dur < 0.5:
            continue

        snr_raw = ref.get("snr_db")
        snr: float | None = float(snr_raw) if snr_raw is not None else None
        if snr is not None and snr < 0.0:
            continue

        q_raw = ref.get("quality_score")
        q_score = float(max(0.0, min(1.0, float(q_raw)))) if q_raw is not None else 0.5

        # Duration proximity to ideal 6.0-10.0s window
        if dur is None:
            dur_score = 0.65
        elif 6.0 <= dur <= 10.0:
            dur_score = 1.0
        elif dur < 6.0:
            dur_score = max(0.05, dur / 6.0)
            if dur < 1.5:
                dur_score *= 0.35
        else:
            dur_score = max(0.45, 1.0 - (dur - 10.0) * 0.05)

        # SNR contribution (penalize noisy < 5 dB clips strongly)
        if snr is None:
            snr_score = 0.60
        else:
            snr_score = min(1.0, max(0.0, snr / 30.0))
            if snr < 5.0:
                snr_score *= 0.25

        src_type = str(ref.get("source_type") or "").strip().lower()
        source_bonus = 0.08 if src_type == preferred_source_type.lower() else 0.0

        emotion_bonus = 0.0
        if target_em:
            ref_em = str(ref.get("emotion") or "").strip().lower()
            if ref_em == target_em:
                emotion_bonus = 0.12
            elif ref_em == "neutral":
                emotion_bonus = 0.04

        total = (0.45 * q_score) + (0.28 * dur_score) + (0.15 * snr_score) + source_bonus + emotion_bonus
        if snr is not None and snr < 3.0:
            total -= 0.25
        if dur is not None and dur < 1.5:
            total -= 0.20

        scored.append((total, ref))

    if not scored:
        return None

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def _scan_dir_wavs(directory: Path) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    refs: list[dict[str, Any]] = []
    for wav in sorted(directory.glob("*.wav")):
        try:
            info = sf.info(str(wav))
            dur = float(info.duration)
        except Exception:
            dur = 0.0
        refs.append(
            {
                "audio_path": str(wav),
                "source_type": "original",
                "duration_sec": dur,
                "quality_score": 0.6 if dur >= 1.5 else 0.2,
                "transcript": "",
            }
        )
    return refs


def resolve_character_voice_binding(
    db: Any,
    *,
    character_id: str | None,
    speaker_id: str | None,
    tts_model: str,
    language: str = "id",
    episode_speakers: list[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    characters_dir: Path | str | None = None,
    target_emotion: str | None = None,
) -> dict[str, Any]:
    """Resolve and persist a consistent voice reference for a character/speaker across segments.

    Resolution order:
    1. Existing `voice_profiles` row for `(character_id, tts_model, language)` (or same model/any language).
    2. Highest-quality existing clip from `character_references` via `select_best_voice_reference`,
       persisted into `voice_profiles` so every segment of the character shares the same voice.
    3. `episode_speakers` reference_audio_path / reference_clips (persisted if `character_id` is known).
    4. `characters_dir` WAV scan fallback.
    """
    ref_text: str | None = None
    ref_id: str | None = None
    voice_profile_id: str | None = None
    ref_path: str | None = None
    profile_config: dict[str, Any] = {}
    source = "none"
    persisted = False

    if db is not None and character_id:
        profiles = db.list_voice_profiles(character_id)
        # Prefer exact (tts_model, language), then exact tts_model, then any profile with valid audio
        sorted_profiles = sorted(
            profiles,
            key=lambda p: (
                p.get("tts_model") == tts_model and p.get("language") == language,
                p.get("tts_model") == tts_model,
                bool(p.get("reference_audio_path")),
            ),
            reverse=True,
        )
        for prof in sorted_profiles:
            cand_path = prof.get("reference_audio_path")
            cand_ref_id = prof.get("reference_id")
            if not cand_path and cand_ref_id and hasattr(db, "get_character_reference"):
                ref_row = db.get_character_reference(cand_ref_id)
                if ref_row:
                    cand_path = ref_row.get("audio_path")
                    ref_text = ref_row.get("transcript") or None
            if cand_path and Path(str(cand_path)).is_file():
                ref_path = str(cand_path)
                ref_id = cand_ref_id
                voice_profile_id = prof.get("id")
                profile_config = dict(prof.get("config") or {})
                source = "voice_profile"
                persisted = True
                if ref_text is None and cand_ref_id and hasattr(db, "get_character_reference"):
                    ref_row = db.get_character_reference(cand_ref_id)
                    if ref_row:
                        ref_text = ref_row.get("transcript") or None
                break

        # Step 2: Pick best character reference clip from DB and persist to voice_profiles
        if ref_path is None and hasattr(db, "get_character"):
            char_data = db.get_character(character_id)
            if char_data and char_data.get("references"):
                best = select_best_voice_reference(
                    char_data["references"],
                    target_emotion=target_emotion,
                )
                if best is not None:
                    ref_path = str(best["audio_path"])
                    ref_id = best.get("id")
                    ref_text = (best.get("transcript") or "").strip() or None
                    source = "character_reference"
                    if hasattr(db, "upsert_voice_profile"):
                        saved = db.upsert_voice_profile(
                            character_id=character_id,
                            tts_model=tts_model,
                            reference_id=ref_id,
                            reference_audio_path=ref_path,
                            language=language,
                            notes="Auto-bound from best character reference",
                        )
                        voice_profile_id = saved.get("id")
                        persisted = True

    # Step 3: Check episode_speakers fallback
    if ref_path is None and episode_speakers:
        entries: list[dict[str, Any]]
        if isinstance(episode_speakers, dict):
            entries = [
                {"speaker_id": k, **v} if isinstance(v, dict) else {"speaker_id": k}
                for k, v in episode_speakers.items()
            ]
        else:
            entries = list(episode_speakers)

        candidates: list[dict[str, Any]] = []
        for entry in entries:
            if character_id and entry.get("character_id") == character_id:
                pass
            elif speaker_id and entry.get("speaker_id") == speaker_id:
                pass
            else:
                continue
            if entry.get("reference_audio_path"):
                candidates.append(
                    {
                        "audio_path": entry["reference_audio_path"],
                        "duration_sec": entry.get("total_duration_sec"),
                        "quality_score": entry.get("match_confidence") or 0.7,
                        "source_type": "original",
                        "transcript": entry.get("transcript", ""),
                    }
                )
            for clip in entry.get("reference_clips") or []:
                if isinstance(clip, dict):
                    candidates.append(clip)

        best_ep = select_best_voice_reference(candidates, target_emotion=target_emotion)
        if best_ep is not None:
            ref_path = str(best_ep["audio_path"])
            ref_text = (best_ep.get("transcript") or "").strip() or None
            source = "episode_speaker"
            if db is not None and character_id and hasattr(db, "upsert_voice_profile"):
                saved = db.upsert_voice_profile(
                    character_id=character_id,
                    tts_model=tts_model,
                    reference_audio_path=ref_path,
                    language=language,
                    notes="Auto-bound from episode speaker reference",
                )
                voice_profile_id = saved.get("id")
                persisted = True

    # Step 4: Directory scan fallback
    if ref_path is None and characters_dir is not None:
        base_dir = Path(characters_dir)
        dir_candidates: list[dict[str, Any]] = []
        if character_id:
            dir_candidates.extend(_scan_dir_wavs(base_dir / character_id))
        if speaker_id:
            dir_candidates.extend(_scan_dir_wavs(base_dir / speaker_id))
        best_dir = select_best_voice_reference(dir_candidates, target_emotion=target_emotion)
        if best_dir is not None:
            ref_path = str(best_dir["audio_path"])
            source = "characters_dir"
            if db is not None and character_id and hasattr(db, "upsert_voice_profile"):
                saved = db.upsert_voice_profile(
                    character_id=character_id,
                    tts_model=tts_model,
                    reference_audio_path=ref_path,
                    language=language,
                    notes="Auto-bound from characters_dir scan",
                )
                voice_profile_id = saved.get("id")
                persisted = True

    return {
        "character_id": character_id,
        "speaker_id": speaker_id,
        "tts_model": tts_model,
        "language": language,
        "reference_audio_path": ref_path,
        "reference_text": ref_text,
        "reference_id": ref_id,
        "voice_profile_id": voice_profile_id,
        "config": profile_config,
        "source": source,
        "persisted": persisted,
    }


def save_wav_atomic(
    path: Path | str,
    samples: np.ndarray,
    sample_rate: int,
    *,
    subtype: str = "PCM_16",
) -> float:
    """Write a valid mono float32/PCM16 WAV file atomically and return exact duration in seconds."""
    if int(sample_rate) <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 0:
        arr = np.zeros(0, dtype=np.float32)
    elif arr.ndim > 1:
        # Collapse channel axis regardless of (N, C) vs (C, N)
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    arr = np.clip(arr, -1.0, 1.0)
    arr = np.ascontiguousarray(arr, dtype=np.float32)

    if subtype not in ("PCM_16", "FLOAT"):
        raise ValueError(f"Unsupported WAV subtype '{subtype}'; expected 'PCM_16' or 'FLOAT'.")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.{uuid.uuid4().hex[:8]}.tmp.wav")
    try:
        sf.write(str(tmp_path), arr, int(sample_rate), subtype=subtype)
        os.replace(str(tmp_path), str(out_path))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return float(arr.size) / float(sample_rate)


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Detect PyTorch CUDA Out-Of-Memory errors without requiring torch to be imported upfront."""
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except ImportError:
        pass
    msg = str(exc).lower()
    return "out of memory" in msg and (
        "cuda" in msg or "cublas" in msg or "vram" in msg or "cudnn" in msg or "hip" in msg
    )


def run_with_oom_recovery(
    fn: Callable[[], T],
    *,
    device_index: int = 0,
    cpu_fallback_fn: Callable[[], T] | None = None,
    allow_cpu_fallback: bool = False,
) -> T:
    """Execute `fn()`, purging CUDA memory on OOM and optionally running CPU fallback.

    Raises `GPUOutOfMemoryError` if `allow_cpu_fallback` is False or no `cpu_fallback_fn` is provided.
    """
    try:
        return fn()
    except Exception as exc:
        if not is_cuda_oom_error(exc):
            raise
        logger.warning("CUDA OOM detected (%s). Releasing CUDA memory...", exc)
        force_release_cuda_memory(device_index)
        if allow_cpu_fallback and cpu_fallback_fn is not None:
            logger.info("Executing CPU/reduced fallback after CUDA OOM recovery.")
            try:
                return cpu_fallback_fn()
            except Exception as fallback_exc:
                if is_cuda_oom_error(fallback_exc):
                    force_release_cuda_memory(device_index)
                    raise GPUOutOfMemoryError(
                        f"CUDA Out of Memory persisted during fallback: {fallback_exc}"
                    ) from fallback_exc
                raise
        raise GPUOutOfMemoryError(f"CUDA Out of Memory during TTS operation: {exc}") from exc


def resolve_torch_dtype(precision: str) -> Any:
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get((precision or "bfloat16").strip().lower(), torch.bfloat16)


def parse_cuda_device_index(device: str | None, default: int = 0) -> int:
    if not device or not device.startswith("cuda"):
        return default
    if ":" in device:
        try:
            return int(device.split(":", 1)[1])
        except ValueError:
            return default
    return default


def coerce_audio_array(wav_output: Any) -> np.ndarray:
    """Convert torch Tensor / list / nested ndarray into a 1D contiguous float32 numpy array."""
    if hasattr(wav_output, "detach"):
        wav_output = wav_output.detach().cpu().numpy()
    arr = np.asarray(wav_output, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.squeeze()
        if arr.ndim > 1:
            if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                arr = arr.mean(axis=0)
            else:
                arr = arr.mean(axis=1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def compute_rtf(elapsed_sec: float, duration_sec: float) -> float | None:
    if duration_sec <= 1e-6 or not math.isfinite(duration_sec):
        return None
    return round(float(max(0.0, elapsed_sec)) / float(duration_sec), 4)
