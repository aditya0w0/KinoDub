"""
Phase 3: Multimodal Drama Emotion & Vocal Delivery Analysis Adapter (CPU-only, 0 MiB VRAM).

Combines three independent evidence sources to classify each dialogue segment along
two separate axes — canonical ``emotion`` (12 labels) and canonical ``delivery`` (9 labels):
  1. Acoustic prosody (speaker-normalized RMS dB, crest factor, ZCR & high-frequency
     breathiness ratio, voiced fraction, internal pause ratio, F0 median/std/slope,
     amplitude modulation tremolo variance, plus optional SenseVoice emotion/event tags).
  2. Chinese drama transcript cues (punctuation, interjections/particles, sarcasm
     markers, lexical triggers, stammering, speaking rate).
  3. Surrounding conversational context (same-speaker persistence/escalation,
     cross-speaker reaction to shouting/teasing/comforting, sarcastic contrast,
     lookahead reaction confirmation).

When combined evidence is weak or conflicting near neutral acoustics (below
``min_confidence``), deterministically falls back to ``emotion="neutral"``,
``delivery="normal speech"``, ``fallback_used=True``.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from app.adapters.base import BaseEmotionAdapter, EmotionAnalysisResult
from app.core.model_manager import ModelSpec

logger = logging.getLogger(__name__)

CANONICAL_EMOTIONS: tuple[str, ...] = (
    "neutral",
    "happy",
    "sad",
    "angry",
    "shy",
    "hurt",
    "crying",
    "surprised",
    "fearful",
    "sarcastic",
    "excited",
    "frustrated",
)
CANONICAL_EMOTION_SET: frozenset[str] = frozenset(CANONICAL_EMOTIONS)

CANONICAL_DELIVERIES: tuple[str, ...] = (
    "normal speech",
    "whisper",
    "shouting",
    "soft speech",
    "hesitant",
    "trembling",
    "breathless",
    "laughing",
    "crying",
)
CANONICAL_DELIVERY_SET: frozenset[str] = frozenset(CANONICAL_DELIVERIES)

DEFAULT_MIN_CONFIDENCE = 0.45
DEFAULT_BASELINE_RMS_DB = -22.0
DEFAULT_BASELINE_F0_HZ = 180.0

_WORD_CHAR_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
_STAMMER_RE = re.compile(r"([\u4e00-\u9fff])\s*[、,，.。…—\-]+\s*\1")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_ELLIPSIS_RE = re.compile(r"\.{3,}|…{1,}")
_DASH_BREAK_RE = re.compile(r"—{2,}|-{2,}")
_INTERROBANG_RE = re.compile(r"[?!？！]{2,}|[?？][!！]|[!！][?？]")

# Transcript lexical/interjection cue tables: emotion -> tuple of (pattern, weight)
_EMOTION_LEXICON: dict[str, tuple[tuple[str, float], ...]] = {
    "angry": (
        ("滚", 0.55),
        ("闭嘴", 0.55),
        ("住口", 0.55),
        ("混蛋", 0.55),
        ("该死", 0.50),
        ("去死", 0.72),
        ("死吧", 0.68),
        ("死了", 0.45),
        ("杀了你", 0.72),
        ("我恨", 0.78),
        ("恨啊", 0.75),
        ("可恨", 0.62),
        ("借口", 0.52),
        ("反目成仇", 0.62),
        ("死不瞑目", 0.65),
        ("休想", 0.58),
        ("偿命", 0.65),
        ("无耻", 0.58),
        ("放肆", 0.50),
        ("可恶", 0.48),
        ("找死", 0.55),
        ("气死", 0.50),
        ("受够了", 0.48),
        ("凭什么", 0.45),
        ("胡说", 0.42),
        ("别碰我", 0.50),
        ("住手", 0.45),
        ("岂有此理", 0.50),
        ("哼", 0.25),
        ("呸", 0.40),
    ),
    "frustrated": (
        ("烦死了", 0.55),
        ("受不了", 0.48),
        ("没完没了", 0.50),
        ("真是服了", 0.50),
        ("搞什么", 0.45),
        ("怎么又", 0.42),
        ("无语", 0.45),
        ("算了", 0.30),
        ("行了吧", 0.35),
        ("麻烦死了", 0.50),
        ("切", 0.28),
        ("唉", 0.25),
    ),
    "sad": (
        ("难过", 0.52),
        ("伤心", 0.55),
        ("眼泪", 0.45),
        ("失去", 0.40),
        ("离开", 0.32),
        ("孤独", 0.45),
        ("可惜", 0.35),
        ("遗憾", 0.40),
        ("心碎", 0.55),
        ("想念", 0.38),
        ("对不起", 0.28),
        ("再见", 0.28),
        ("唉", 0.25),
    ),
    "hurt": (
        ("骗我", 0.55),
        ("背叛", 0.58),
        ("反目成仇", 0.58),
        ("死不瞑目", 0.60),
        ("悔恨", 0.55),
        ("伤透", 0.55),
        ("心寒", 0.58),
        ("委屈", 0.55),
        ("怎么能这样", 0.55),
        ("为什么这么对我", 0.60),
        ("原来如此", 0.38),
        ("不信我", 0.50),
        ("失望", 0.48),
        ("好痛", 0.48),
        ("扎心", 0.45),
    ),
    "crying": (
        ("呜呜", 0.72),
        ("呜", 0.35),
        ("别哭", 0.40),
        ("哭了", 0.48),
        ("求求你", 0.55),
        ("求你了", 0.52),
        ("饶了我", 0.52),
        ("我错了", 0.40),
    ),
    "shy": (
        ("不好意思", 0.55),
        ("害羞", 0.60),
        ("脸红", 0.58),
        ("别看我", 0.52),
        ("别这样", 0.42),
        ("才不是", 0.50),
        ("哪有", 0.42),
        ("讨厌啦", 0.50),
        ("讨厌", 0.35),
        ("人家", 0.30),
        ("干嘛啦", 0.42),
        ("嗯...", 0.28),
        ("嗯……", 0.28),
    ),
    "fearful": (
        ("害怕", 0.55),
        ("好怕", 0.55),
        ("别过来", 0.58),
        ("救命", 0.62),
        ("吓死", 0.55),
        ("可怕", 0.50),
        ("发抖", 0.50),
        ("不敢", 0.45),
        ("求放过", 0.55),
        ("糟了", 0.42),
        ("完了", 0.40),
        ("不要啊", 0.52),
    ),
    "surprised": (
        ("不会吧", 0.55),
        ("真的假的", 0.55),
        ("真的吗", 0.45),
        ("天哪", 0.55),
        ("我的天", 0.55),
        ("居然", 0.48),
        ("竟然", 0.48),
        ("怎么可能", 0.55),
        ("吓我一跳", 0.55),
        ("什么", 0.32),
        ("哇", 0.32),
        ("啊", 0.22),
        ("诶", 0.28),
        ("咦", 0.35),
    ),
    "happy": (
        ("哈哈", 0.55),
        ("嘻嘻", 0.52),
        ("开心", 0.55),
        ("高兴", 0.52),
        ("太好了", 0.50),
        ("幸福", 0.50),
        ("真好", 0.38),
        ("喜欢你", 0.45),
        ("好喜欢", 0.48),
        ("谢谢", 0.24),
        ("不错", 0.24),
    ),
    "excited": (
        ("太棒了", 0.55),
        ("好激动", 0.60),
        ("激动", 0.52),
        ("迫不及待", 0.58),
        ("成功了", 0.52),
        ("太厉害了", 0.52),
        ("哇塞", 0.55),
        ("终于", 0.36),
        ("冲啊", 0.50),
        ("发财了", 0.52),
    ),
    "sarcastic": (
        ("真是好", 0.60),
        ("可真行", 0.62),
        ("真有你的", 0.60),
        ("呵呵", 0.58),
        ("好得很", 0.58),
        ("好极了", 0.52),
        ("厉害了", 0.48),
        ("真是谢谢", 0.55),
        ("真是大好人", 0.62),
        ("真聪明", 0.48),
        ("可笑", 0.52),
        ("得了吧", 0.52),
        ("少来", 0.45),
        ("算你狠", 0.50),
        ("难怪", 0.30),
    ),
}

_POSITIVE_POLITE_MARKERS: tuple[str, ...] = (
    "太好了",
    "真棒",
    "真好",
    "谢谢",
    "真是好",
    "可真行",
    "厉害",
    "好极了",
    "真有你的",
    "呵呵",
    "对对对",
    "没错",
)

_HOSTILE_OR_TENSE_MARKERS: tuple[str, ...] = (
    "滚",
    "闭嘴",
    "混蛋",
    "烦死了",
    "受够了",
    "凭什么",
    "胡说",
    "骗子",
    "笨蛋",
    "讨厌",
    "算了",
    "可恶",
    "放肆",
)

_TEASING_MARKERS: tuple[str, ...] = (
    "脸红",
    "害羞",
    "可爱",
    "逗你",
    "喜欢你",
    "傻瓜",
    "笨蛋",
    "漂亮",
    "心动",
    "偷偷",
)

_COMFORT_MARKERS: tuple[str, ...] = (
    "别哭",
    "没事",
    "别难过",
    "别怕",
    "我错了",
    "对不起",
    "消消气",
    "抱抱",
)


def _zero_emotion_scores() -> dict[str, float]:
    return {e: 0.0 for e in CANONICAL_EMOTIONS}


def _zero_delivery_scores() -> dict[str, float]:
    return {d: 0.0 for d in CANONICAL_DELIVERIES}


def _to_mono_float32(samples: Any) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.ndim > 1:
        # Handle both (n_samples, n_channels) and (n_channels, n_samples)
        if arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]:
            arr = arr.mean(axis=1)
        else:
            arr = arr.mean(axis=0)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr.astype(np.float32, copy=False)


def _frame_signal(samples: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    if len(samples) < frame_len:
        padded = np.zeros(frame_len, dtype=np.float32)
        padded[: len(samples)] = samples
        return padded[None, :]
    n_frames = 1 + (len(samples) - frame_len) // hop_len
    stride = samples.strides[0]
    return np.lib.stride_tricks.as_strided(
        samples,
        shape=(n_frames, frame_len),
        strides=(hop_len * stride, stride),
    ).copy()


def _estimate_f0_and_voicing(
    samples: np.ndarray,
    sr: int,
    hop_len: int,
    active_mask: np.ndarray,
    fmin: float = 70.0,
    fmax: float = 450.0,
) -> tuple[float, float, float, float]:
    """
    Estimate F0 median, F0 std, F0 linear slope (Hz/sec), and voiced fraction.
    Uses fast FFT normalized autocorrelation for reliable voicing detection and
    cross-checks pitch with librosa.yin when available.
    """
    frame_len = max(128, int(round(0.040 * sr)))
    frames = _frame_signal(samples, frame_len, hop_len)
    n_frames = frames.shape[0]
    if n_frames == 0:
        return 0.0, 0.0, 0.0, 0.0

    # Align active_mask length with F0 frames
    if len(active_mask) >= n_frames:
        act = active_mask[:n_frames]
    else:
        act = np.pad(active_mask, (0, n_frames - len(active_mask)), mode="edge")

    min_lag = max(2, int(sr / fmax))
    max_lag = min(frame_len - 2, int(sr / fmin))
    if max_lag <= min_lag:
        return 0.0, 0.0, 0.0, 0.0

    n_fft = 1 << int(math.ceil(math.log2(frame_len * 2)))
    frames_centered = frames - frames.mean(axis=1, keepdims=True)
    energies = np.sum(frames_centered ** 2, axis=1)

    f0_vals: list[float] = []
    f0_times: list[float] = []
    voiced_count = 0
    active_count = int(np.sum(act))

    # Vectorized autocorrelation via FFT
    spec = np.fft.rfft(frames_centered, n=n_fft, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=1)[:, : frame_len]
    acf_norm = acf / (energies[:, None] + 1e-12)

    sub = acf_norm[:, min_lag : max_lag + 1]
    best_rel = np.argmax(sub, axis=1)
    best_lags = best_rel + min_lag
    best_corr = sub[np.arange(n_frames), best_rel]

    # Try librosa.yin on longer clips for pitch refinement, gated by acf voicing
    yin_f0: np.ndarray | None = None
    if len(samples) >= max(2048, frame_len):
        try:
            import librosa  # type: ignore

            yin_f0 = librosa.yin(
                samples,
                fmin=fmin,
                fmax=fmax,
                sr=sr,
                frame_length=min(2048, len(samples)),
                hop_length=hop_len,
                center=False,
            )
        except Exception:
            yin_f0 = None

    for idx in range(n_frames):
        if not act[idx] or energies[idx] <= 1e-10:
            continue
        corr = float(best_corr[idx])
        if corr >= 0.42:
            voiced_count += 1
            lag = int(best_lags[idx])
            # Parabolic interpolation around best lag
            if 0 < lag < frame_len - 1:
                y0 = float(acf_norm[idx, lag - 1])
                y1 = float(acf_norm[idx, lag])
                y2 = float(acf_norm[idx, lag + 1])
                denom = 2.0 * (y0 - 2.0 * y1 + y2)
                if abs(denom) > 1e-9:
                    shift = float(np.clip((y0 - y2) / denom, -0.5, 0.5))
                    lag_refined = lag + shift
                else:
                    lag_refined = float(lag)
            else:
                lag_refined = float(lag)
            f0 = float(sr / max(lag_refined, 1e-6))
            if yin_f0 is not None and idx < len(yin_f0):
                yf = float(yin_f0[idx])
                if np.isfinite(yf) and fmin <= yf <= fmax and abs(yf - f0) / max(f0, 1.0) < 0.25:
                    f0 = yf
            if fmin <= f0 <= fmax:
                f0_vals.append(f0)
                f0_times.append(idx * hop_len / float(sr))

    voiced_fraction = float(voiced_count / max(active_count, 1)) if active_count > 0 else 0.0
    if not f0_vals:
        return 0.0, 0.0, 0.0, round(voiced_fraction, 4)

    f0_arr = np.asarray(f0_vals, dtype=np.float64)
    f0_median = float(np.median(f0_arr))
    f0_std = float(np.std(f0_arr)) if len(f0_arr) > 1 else 0.0

    f0_slope = 0.0
    if len(f0_arr) >= 4:
        t_arr = np.asarray(f0_times, dtype=np.float64)
        t_span = float(t_arr[-1] - t_arr[0])
        if t_span >= 0.08:
            t_centered = t_arr - t_arr.mean()
            denom = float(np.sum(t_centered ** 2))
            if denom > 1e-9:
                f0_slope = float(np.sum(t_centered * (f0_arr - f0_arr.mean())) / denom)

    return (
        round(f0_median, 2),
        round(f0_std, 2),
        round(f0_slope, 2),
        round(float(np.clip(voiced_fraction, 0.0, 1.0)), 4),
    )


def extract_acoustic_prosody(
    samples: Any,
    sr: int = 16000,
    speaker_baseline: dict[str, float] | None = None,
    *,
    sensevoice_emotion: str | None = None,
    sensevoice_events: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """
    Extract CPU-only prosodic features from mono/stereo PCM samples.

    Includes speaker-normalized RMS dB, peak crest factor, zero-crossing rate,
    high-frequency breathiness ratio, spectral flatness, voiced fraction,
    internal pause ratio, F0 median/std/slope, amplitude-modulation tremolo,
    and optional SenseVoice emotion/event metadata.
    """
    arr = _to_mono_float32(samples)
    sv_emotion = str(sensevoice_emotion).upper().strip() if sensevoice_emotion else None
    sv_events = [str(e).strip() for e in (sensevoice_events or []) if str(e).strip()]

    base_rms_db = float((speaker_baseline or {}).get("rms_db", DEFAULT_BASELINE_RMS_DB))
    base_f0_hz = float((speaker_baseline or {}).get("f0_median_hz", DEFAULT_BASELINE_F0_HZ))

    min_samples = max(64, int(0.02 * sr))
    if len(arr) < min_samples or float(np.max(np.abs(arr))) < 1e-7:
        return {
            "is_silent": True,
            "duration_sec": round(len(arr) / float(max(sr, 1)), 4),
            "rms_db": -80.0,
            "active_rms_db": -80.0,
            "rel_rms_db": round(-80.0 - base_rms_db, 2),
            "crest_factor": 1.0,
            "crest_factor_db": 0.0,
            "zcr": 0.0,
            "high_freq_ratio": 0.0,
            "spectral_flatness": 0.0,
            "f0_median_hz": 0.0,
            "f0_std_hz": 0.0,
            "f0_slope_hz_per_sec": 0.0,
            "rel_f0_semitones": 0.0,
            "voiced_fraction": 0.0,
            "internal_pause_ratio": 0.0,
            "pause_count": 0,
            "envelope_cv": 0.0,
            "tremolo_score": 0.0,
            "tremolo_var": 0.0,
            "sensevoice_emotion": sv_emotion,
            "sensevoice_events": sv_events,
        }

    rms = float(np.sqrt(np.mean(arr ** 2) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms, 1e-9)))
    peak = float(np.max(np.abs(arr)))
    crest_factor = float(peak / max(rms, 1e-9))
    crest_factor_db = float(20.0 * np.log10(max(crest_factor, 1.0)))

    frame_len = max(64, int(round(0.025 * sr)))
    hop_len = max(32, int(round(0.010 * sr)))
    frames = _frame_signal(arr, frame_len, hop_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    p90_rms = float(np.percentile(frame_rms, 90))
    active_thresh = max(p90_rms * 0.14, 1e-4)
    active_mask = frame_rms >= active_thresh

    if np.any(active_mask):
        active_rms = float(np.sqrt(np.mean(frame_rms[active_mask] ** 2)))
        active_frames = frames[active_mask]
        zcr_per_frame = np.mean(np.abs(np.diff(np.signbit(active_frames).astype(np.int8), axis=1)), axis=1)
        zcr = float(np.mean(zcr_per_frame))
    else:
        active_rms = rms
        zcr = float(np.mean(np.abs(np.diff(np.signbit(arr).astype(np.int8)))))

    active_rms_db = float(20.0 * np.log10(max(active_rms, 1e-9)))
    rel_rms_db = active_rms_db - base_rms_db

    # Internal pauses between first and last active frame
    internal_pause_ratio = 0.0
    pause_count = 0
    active_indices = np.flatnonzero(active_mask)
    if len(active_indices) >= 2:
        first_i, last_i = int(active_indices[0]), int(active_indices[-1])
        if last_i > first_i + 2:
            interior = active_mask[first_i : last_i + 1]
            pause_frames = 0
            run_len = 0
            for flag in interior:
                if not flag:
                    run_len += 1
                else:
                    if run_len >= 5:
                        pause_frames += run_len
                        pause_count += 1
                    run_len = 0
            internal_pause_ratio = float(pause_frames / len(interior))

    # Spectral high-frequency ratio & flatness (breathiness / whisper vs tonal)
    win = np.hanning(len(arr)).astype(np.float32)
    spec = np.fft.rfft(arr * win)
    power = np.abs(spec) ** 2
    freqs = np.fft.rfftfreq(len(arr), d=1.0 / sr)
    speech_band = freqs >= 80.0
    high_band = freqs >= 2000.0
    total_pow = float(np.sum(power[speech_band]) + 1e-12)
    high_pow = float(np.sum(power[high_band]))
    high_freq_ratio = float(np.clip(high_pow / total_pow, 0.0, 1.0))

    flat_band = power[(freqs >= 100.0) & (freqs <= min(7500.0, sr * 0.48))] + 1e-12
    if len(flat_band) > 0:
        geo_mean = float(np.exp(np.mean(np.log(flat_band))))
        arith_mean = float(np.mean(flat_band))
        spectral_flatness = float(np.clip(geo_mean / max(arith_mean, 1e-12), 0.0, 1.0))
    else:
        spectral_flatness = 0.0

    # F0 & Voicing
    f0_median, f0_std, f0_slope, voiced_fraction = _estimate_f0_and_voicing(
        arr, sr, hop_len, active_mask
    )
    rel_f0_semitones = 0.0
    if f0_median > 0.0 and base_f0_hz > 0.0:
        rel_f0_semitones = float(12.0 * math.log2(f0_median / base_f0_hz))

    # Amplitude modulation / tremolo (3-14 Hz envelope oscillation on interior segment)
    if len(active_indices) >= 2:
        env_seg = frame_rms[int(active_indices[0]) : int(active_indices[-1]) + 1]
    else:
        env_seg = frame_rms
    norm_env = env_seg / (float(np.mean(env_seg)) + 1e-9)
    envelope_cv = float(np.std(norm_env))

    tremolo_score = 0.0
    tremolo_var = 0.0
    if len(norm_env) >= 16:
        ac = norm_env - np.mean(norm_env)
        env_fft = np.fft.rfft(ac)
        env_freqs = np.fft.rfftfreq(len(ac), d=hop_len / float(sr))
        ac_pow = np.abs(env_fft) ** 2
        # Narrowband periodic vocal tremor / vibrato band (4.5-12 Hz), guarding against
        # broadband 3-5 Hz syllabic articulation modulation in normal Mandarin speech.
        trem_mask = (env_freqs >= 4.5) & (env_freqs <= 12.0)
        tot_ac_mask = env_freqs >= 0.5
        trem_energy = float(np.sum(ac_pow[trem_mask]))
        tot_ac_energy = float(np.sum(ac_pow[tot_ac_mask]) + 1e-12)
        trem_band_ratio = trem_energy / tot_ac_energy
        max_trem_bin = float(np.max(ac_pow[trem_mask])) if np.any(trem_mask) else 0.0
        trem_peak_concentration = max_trem_bin / tot_ac_energy

        filtered_fft = np.where(trem_mask, env_fft, 0.0)
        trem_wave = np.fft.irfft(filtered_fft, n=len(ac))
        tremolo_var = float(np.var(trem_wave))
        tremolo_depth = float(np.sqrt(np.mean(trem_wave ** 2)))
        periodic_gate = float(np.clip((trem_peak_concentration - 0.18) / 0.25, 0.0, 1.0))
        raw_trem = float(np.clip(tremolo_depth * 2.6 * (0.4 + 0.6 * trem_band_ratio), 0.0, 1.0))
        tremolo_score = float(np.clip(raw_trem * periodic_gate, 0.0, 1.0))

    return {
        "is_silent": False,
        "duration_sec": round(len(arr) / float(sr), 4),
        "rms_db": round(rms_db, 2),
        "active_rms_db": round(active_rms_db, 2),
        "rel_rms_db": round(rel_rms_db, 2),
        "crest_factor": round(crest_factor, 3),
        "crest_factor_db": round(crest_factor_db, 2),
        "zcr": round(zcr, 4),
        "high_freq_ratio": round(high_freq_ratio, 4),
        "spectral_flatness": round(spectral_flatness, 4),
        "f0_median_hz": f0_median,
        "f0_std_hz": f0_std,
        "f0_slope_hz_per_sec": f0_slope,
        "rel_f0_semitones": round(rel_f0_semitones, 2),
        "voiced_fraction": voiced_fraction,
        "internal_pause_ratio": round(internal_pause_ratio, 4),
        "pause_count": pause_count,
        "envelope_cv": round(envelope_cv, 4),
        "tremolo_score": round(tremolo_score, 4),
        "tremolo_var": round(tremolo_var, 5),
        "sensevoice_emotion": sv_emotion,
        "sensevoice_events": sv_events,
    }


def extract_transcript_emotion_cues(
    text_zh: str | None,
    duration_ms: int | float | None = None,
) -> dict[str, Any]:
    """
    Extract emotion and delivery cues from Mandarin Chinese transcript text and duration.
    """
    text = (text_zh or "").strip()
    char_count = len(_WORD_CHAR_RE.findall(text))
    speaking_rate_cps: float | None = None
    if duration_ms is not None and float(duration_ms) > 0 and char_count > 0:
        speaking_rate_cps = round(char_count / (float(duration_ms) / 1000.0), 2)

    exclamation_count = text.count("!") + text.count("！")
    question_count = text.count("?") + text.count("？")
    interrobang_count = len(_INTERROBANG_RE.findall(text))
    ellipsis_count = len(_ELLIPSIS_RE.findall(text))
    dash_break_count = len(_DASH_BREAK_RE.findall(text))
    stammer_count = len(_STAMMER_RE.findall(text)) + len(_REPEAT_CHAR_RE.findall(text))

    emotion_scores = _zero_emotion_scores()
    delivery_scores = _zero_delivery_scores()
    matched_markers: list[str] = []

    for emotion, entries in _EMOTION_LEXICON.items():
        acc = 0.0
        for pattern, weight in entries:
            if pattern in text:
                acc += weight
                matched_markers.append(f"{emotion}:{pattern}")
        if acc > 0.0:
            emotion_scores[emotion] = float(np.clip(acc, 0.0, 1.0))

    # Punctuation cues
    if interrobang_count > 0:
        emotion_scores["surprised"] = min(1.0, emotion_scores["surprised"] + 0.45)
        emotion_scores["angry"] = min(1.0, emotion_scores["angry"] + 0.25)
        emotion_scores["frustrated"] = min(1.0, emotion_scores["frustrated"] + 0.25)
        delivery_scores["shouting"] = min(1.0, delivery_scores["shouting"] + 0.20)
    elif exclamation_count > 0:
        boost = min(0.40, 0.22 * exclamation_count)
        emotion_scores["angry"] = min(1.0, emotion_scores["angry"] + boost * 0.7)
        emotion_scores["excited"] = min(1.0, emotion_scores["excited"] + boost * 0.7)
        emotion_scores["surprised"] = min(1.0, emotion_scores["surprised"] + boost * 0.4)
        if emotion_scores["angry"] >= 0.75:
            delivery_scores["shouting"] = min(1.0, delivery_scores["shouting"] + 0.55)
        elif exclamation_count >= 2:
            delivery_scores["shouting"] = min(1.0, delivery_scores["shouting"] + 0.28)

    if question_count > 0 and interrobang_count == 0:
        emotion_scores["surprised"] = min(1.0, emotion_scores["surprised"] + 0.16)

    if ellipsis_count > 0:
        delivery_scores["hesitant"] = min(1.0, delivery_scores["hesitant"] + 0.35 * min(ellipsis_count, 2))
        emotion_scores["shy"] = min(1.0, emotion_scores["shy"] + 0.18)
        emotion_scores["hurt"] = min(1.0, emotion_scores["hurt"] + 0.16)
        emotion_scores["sad"] = min(1.0, emotion_scores["sad"] + 0.14)

    if dash_break_count > 0:
        delivery_scores["hesitant"] = min(1.0, delivery_scores["hesitant"] + 0.28)
        delivery_scores["breathless"] = min(1.0, delivery_scores["breathless"] + 0.24)
        emotion_scores["fearful"] = min(1.0, emotion_scores["fearful"] + 0.18)

    if stammer_count > 0:
        delivery_scores["hesitant"] = min(1.0, delivery_scores["hesitant"] + 0.42)
        delivery_scores["trembling"] = min(1.0, delivery_scores["trembling"] + 0.20)
        emotion_scores["shy"] = min(1.0, emotion_scores["shy"] + 0.24)
        emotion_scores["fearful"] = min(1.0, emotion_scores["fearful"] + 0.24)

    # Speaking rate modifiers
    if speaking_rate_cps is not None:
        if speaking_rate_cps >= 6.8:
            emotion_scores["excited"] = min(1.0, emotion_scores["excited"] + 0.18)
            emotion_scores["angry"] = min(1.0, emotion_scores["angry"] + 0.12)
            delivery_scores["breathless"] = min(1.0, delivery_scores["breathless"] + 0.22)
        elif speaking_rate_cps <= 2.0 and char_count >= 2:
            delivery_scores["hesitant"] = min(1.0, delivery_scores["hesitant"] + 0.18)
            delivery_scores["soft speech"] = min(1.0, delivery_scores["soft speech"] + 0.14)

    if "哈哈" in text or "嘻嘻" in text:
        delivery_scores["laughing"] = min(1.0, delivery_scores["laughing"] + 0.65)
    if "呜呜" in text:
        delivery_scores["crying"] = min(1.0, delivery_scores["crying"] + 0.65)

    has_positive_wording = any(m in text for m in _POSITIVE_POLITE_MARKERS)
    has_hostile_wording = any(m in text for m in _HOSTILE_OR_TENSE_MARKERS)

    return {
        "text_zh": text,
        "char_count": char_count,
        "speaking_rate_cps": speaking_rate_cps,
        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "interrobang_count": interrobang_count,
        "ellipsis_count": ellipsis_count,
        "dash_break_count": dash_break_count,
        "stammer_count": stammer_count,
        "has_positive_wording": has_positive_wording,
        "has_hostile_wording": has_hostile_wording,
        "matched_markers": matched_markers,
        "emotion_scores": {k: round(v, 4) for k, v in emotion_scores.items()},
        "delivery_scores": {k: round(v, 4) for k, v in delivery_scores.items()},
    }


def _neighbor_transcript(seg: dict[str, Any]) -> dict[str, Any]:
    if "_transcript" in seg and isinstance(seg["_transcript"], dict):
        return seg["_transcript"]
    dur = seg.get("duration_ms")
    if dur is None and "start_ms" in seg and "end_ms" in seg:
        dur = max(0, int(seg["end_ms"]) - int(seg["start_ms"]))
    return extract_transcript_emotion_cues(seg.get("text_zh") or seg.get("text") or "", dur)


def _neighbor_acoustic(seg: dict[str, Any]) -> dict[str, Any]:
    if "_acoustic" in seg and isinstance(seg["_acoustic"], dict):
        return seg["_acoustic"]
    if "acoustic" in seg and isinstance(seg["acoustic"], dict):
        return seg["acoustic"]
    return {}


def extract_context_cues(
    segments: list[dict[str, Any]],
    idx: int,
    context_window: int = 2,
) -> dict[str, Any]:
    """
    Extract conversational context cues from neighboring turns within ``context_window``.

    Detects:
      - Same-speaker persistence & emotional escalation.
      - Cross-speaker response to shouting/hostility (fearful/hurt/shy retreat vs escalation).
      - Cross-speaker response to teasing/flirting (shy).
      - Cross-speaker response to comforting (hurt/sad/crying).
      - Sarcastic contrast (positive/polite wording following tense/hostile turn).
      - Lookahead reaction confirmation (next turn reacting to crying/anger/fear/shyness).
    """
    n = len(segments)
    if idx < 0 or idx >= n or context_window <= 0:
        return {
            "emotion_scores": _zero_emotion_scores(),
            "delivery_scores": _zero_delivery_scores(),
            "signals": [],
        }

    cur = segments[idx]
    cur_spk = cur.get("speaker_id")
    cur_tr = _neighbor_transcript(cur)
    cur_ac = _neighbor_acoustic(cur)
    cur_text = cur_tr.get("text_zh", "")

    emotion_scores = _zero_emotion_scores()
    delivery_scores = _zero_delivery_scores()
    signals: list[str] = []

    # Collect preceding turns (nearest first)
    prev_start = max(0, idx - context_window)
    for j in range(idx - 1, prev_start - 1, -1):
        nb = segments[j]
        dist = idx - j
        decay = 1.0 if dist == 1 else 0.55
        nb_spk = nb.get("speaker_id")
        nb_tr = _neighbor_transcript(nb)
        nb_ac = _neighbor_acoustic(nb)
        nb_text = nb_tr.get("text_zh", "")
        nb_em = nb_tr.get("emotion_scores", {})

        nb_is_loud = (
            float(nb_ac.get("rel_rms_db", 0.0)) >= 5.0
            or nb.get("delivery") == "shouting"
            or str(nb.get("emotion", "")).lower() in ("angry", "frustrated")
            or nb_em.get("angry", 0.0) >= 0.35
            or nb_tr.get("has_hostile_wording", False)
            or nb_tr.get("exclamation_count", 0) >= 2
        )
        nb_is_teasing = any(m in nb_text for m in _TEASING_MARKERS)
        nb_is_comforting = any(m in nb_text for m in _COMFORT_MARKERS)

        same_speaker = cur_spk is not None and nb_spk == cur_spk

        if same_speaker:
            # Persistence / escalation from same speaker's immediate prior turn
            for emo in ("angry", "frustrated", "sad", "hurt", "crying", "shy", "fearful", "excited", "happy"):
                prior_val = float(nb_em.get(emo, 0.0))
                if str(nb.get("emotion", "")).lower() == emo:
                    prior_val = max(prior_val, 0.55)
                if prior_val >= 0.30:
                    emotion_scores[emo] = min(1.0, emotion_scores[emo] + prior_val * 0.32 * decay)
            if nb_is_loud and float(cur_ac.get("rel_rms_db", 0.0)) >= 3.0:
                emotion_scores["angry"] = min(1.0, emotion_scores["angry"] + 0.25 * decay)
                signals.append(f"same_speaker_escalation@{j}")
        else:
            # Sarcastic contrast: tense/hostile previous turn + positive/polite current turn
            if nb_is_loud and cur_tr.get("has_positive_wording", False):
                emotion_scores["sarcastic"] = min(1.0, emotion_scores["sarcastic"] + 0.58 * decay)
                signals.append(f"sarcastic_contrast_after_hostile@{j}")

            # Response to teasing -> shy
            if nb_is_teasing and (
                cur_tr.get("ellipsis_count", 0) > 0
                or cur_tr.get("stammer_count", 0) > 0
                or cur_em_has_shy_or_denial(cur_text, cur_tr)
                or float(cur_ac.get("rel_rms_db", 0.0)) <= -3.5
            ):
                emotion_scores["shy"] = min(1.0, emotion_scores["shy"] + 0.52 * decay)
                delivery_scores["hesitant"] = min(1.0, delivery_scores["hesitant"] + 0.20 * decay)
                signals.append(f"shy_response_to_teasing@{j}")

            # Response to shouting/aggression
            if nb_is_loud and not cur_tr.get("has_positive_wording", False):
                is_soft_or_hesitant = (
                    float(cur_ac.get("rel_rms_db", 0.0)) <= -3.5
                    or float(cur_ac.get("internal_pause_ratio", 0.0)) >= 0.18
                    or cur_tr.get("ellipsis_count", 0) > 0
                    or cur_tr.get("stammer_count", 0) > 0
                )
                if is_soft_or_hesitant:
                    emotion_scores["fearful"] = min(1.0, emotion_scores["fearful"] + 0.32 * decay)
                    emotion_scores["hurt"] = min(1.0, emotion_scores["hurt"] + 0.26 * decay)
                    delivery_scores["hesitant"] = min(1.0, delivery_scores["hesitant"] + 0.18 * decay)
                    signals.append(f"retreat_after_aggression@{j}")

            # Response to comforting -> hurt / sad / crying
            if nb_is_comforting and (
                cur_tr.get("ellipsis_count", 0) > 0
                or float(cur_ac.get("rel_rms_db", 0.0)) <= -3.0
                or float(cur_ac.get("tremolo_score", 0.0)) >= 0.25
            ):
                emotion_scores["hurt"] = min(1.0, emotion_scores["hurt"] + 0.35 * decay)
                emotion_scores["sad"] = min(1.0, emotion_scores["sad"] + 0.30 * decay)
                signals.append(f"vulnerable_after_comfort@{j}")

    # Lookahead turns (reactions from listener validate speaker's emotion)
    next_end = min(n, idx + context_window + 1)
    for j in range(idx + 1, next_end):
        nb = segments[j]
        if cur_spk is not None and nb.get("speaker_id") == cur_spk:
            continue
        decay = 1.0 if (j - idx) == 1 else 0.50
        nb_text = _neighbor_transcript(nb).get("text_zh", "")
        if any(k in nb_text for k in ("别哭", "怎么哭了", "擦擦眼泪")):
            emotion_scores["crying"] = min(1.0, emotion_scores["crying"] + 0.45 * decay)
            emotion_scores["sad"] = min(1.0, emotion_scores["sad"] + 0.25 * decay)
            signals.append(f"lookahead_crying_reaction@{j}")
        if any(k in nb_text for k in ("别生气", "消消气", "冷静")):
            emotion_scores["angry"] = min(1.0, emotion_scores["angry"] + 0.40 * decay)
            signals.append(f"lookahead_anger_reaction@{j}")
        if any(k in nb_text for k in ("别怕", "吓到你", "别害怕")):
            emotion_scores["fearful"] = min(1.0, emotion_scores["fearful"] + 0.42 * decay)
            signals.append(f"lookahead_fear_reaction@{j}")
        if any(k in nb_text for k in ("脸红", "害羞了", "逗你的")):
            emotion_scores["shy"] = min(1.0, emotion_scores["shy"] + 0.45 * decay)
            signals.append(f"lookahead_shy_reaction@{j}")

    return {
        "emotion_scores": {k: round(v, 4) for k, v in emotion_scores.items()},
        "delivery_scores": {k: round(v, 4) for k, v in delivery_scores.items()},
        "signals": signals,
    }


def cur_em_has_shy_or_denial(text: str, tr: dict[str, Any]) -> bool:
    return (
        tr.get("emotion_scores", {}).get("shy", 0.0) >= 0.25
        or any(tok in text for tok in ("才不是", "哪有", "没有", "嗯", "干嘛", "别", "我"))
    )


def _score_audio_evidence(
    prosody: dict[str, Any],
    transcript_cues: dict[str, Any],
) -> tuple[dict[str, float], dict[str, float], list[str]]:
    """
    Map acoustic prosody + optional SenseVoice tags into separate emotion & delivery
    evidence scores in [0.0, 1.0].
    """
    em = _zero_emotion_scores()
    dl = _zero_delivery_scores()
    signals: list[str] = []

    if prosody.get("is_silent", True):
        return em, dl, signals

    rel_rms = float(prosody.get("rel_rms_db", 0.0))
    active_rms_db = float(prosody.get("active_rms_db", DEFAULT_BASELINE_RMS_DB))
    zcr = float(prosody.get("zcr", 0.0))
    hf_ratio = float(prosody.get("high_freq_ratio", 0.0))
    flatness = float(prosody.get("spectral_flatness", 0.0))
    voiced = float(prosody.get("voiced_fraction", 0.5))
    pause_ratio = float(prosody.get("internal_pause_ratio", 0.0))
    pause_count = int(prosody.get("pause_count", 0))
    f0_med = float(prosody.get("f0_median_hz", 0.0))
    f0_std = float(prosody.get("f0_std_hz", 0.0))
    f0_slope = float(prosody.get("f0_slope_hz_per_sec", 0.0))
    rel_f0 = float(prosody.get("rel_f0_semitones", 0.0))
    tremolo = float(prosody.get("tremolo_score", 0.0))
    crest_db = float(prosody.get("crest_factor_db", 3.0))
    cps = transcript_cues.get("speaking_rate_cps")

    # 1. Shouting (high speaker-normalized SPL or very high absolute active SPL)
    shout_strength = 0.0
    if rel_rms >= 5.5:
        shout_strength = float(np.clip((rel_rms - 4.0) / 10.0, 0.45, 1.0))
    elif active_rms_db >= -10.5 and rel_rms >= 2.0:
        shout_strength = float(np.clip((-10.5 - active_rms_db) * -0.15 + 0.55, 0.5, 0.95))
    if shout_strength > 0.0:
        dl["shouting"] = max(dl["shouting"], shout_strength)
        signals.append(f"loud_rms(+{rel_rms:.1f}dB)")
        # High-SPL speech shifts emotion away from neutral (angry unless clearly positive/excited)
        if f0_med >= 260.0 and f0_slope > 20.0 and transcript_cues.get("has_positive_wording"):
            em["excited"] = max(em["excited"], min(0.92, 0.55 + 0.35 * shout_strength))
        else:
            em["angry"] = max(em["angry"], min(0.92, 0.58 + 0.32 * shout_strength))
            em["frustrated"] = max(em["frustrated"], min(0.65, 0.30 + 0.25 * shout_strength))

    # 2. Whisper vs Soft speech (low RMS)
    breathiness = float(
        np.clip(
            0.45 * max(0.0, (hf_ratio - 0.22) / 0.45)
            + 0.35 * max(0.0, (zcr - 0.11) / 0.22)
            + 0.30 * max(0.0, (0.45 - voiced) / 0.45)
            + 0.20 * max(0.0, (flatness - 0.08) / 0.30),
            0.0,
            1.0,
        )
    )
    if rel_rms <= -6.5 or active_rms_db <= -30.5:
        quiet_strength = float(np.clip((-rel_rms - 4.5) / 12.0, 0.40, 1.0))
        if breathiness >= 0.32 or voiced <= 0.35 or zcr >= 0.16:
            whisper_score = float(np.clip(0.50 + 0.35 * quiet_strength + 0.25 * breathiness, 0.0, 1.0))
            dl["whisper"] = max(dl["whisper"], whisper_score)
            signals.append(f"breathy_whisper({rel_rms:.1f}dB,breath={breathiness:.2f})")
            # Acoustic whisper carries genuine affective signal (shy/fearful/sad)
            if f0_slope < -20.0:
                em["sad"] = max(em["sad"], 0.58)
            elif breathiness >= 0.60 and (cps is not None and cps >= 5.5):
                em["fearful"] = max(em["fearful"], 0.60)
            else:
                em["shy"] = max(em["shy"], 0.58)
                em["fearful"] = max(em["fearful"], 0.42)
        else:
            soft_score = float(np.clip(0.45 + 0.40 * quiet_strength, 0.0, 0.95))
            dl["soft speech"] = max(dl["soft speech"], soft_score)
            signals.append(f"soft_speech({rel_rms:.1f}dB)")
            if f0_slope < -18.0:
                em["sad"] = max(em["sad"], 0.52)
                em["hurt"] = max(em["hurt"], 0.44)
            else:
                em["shy"] = max(em["shy"], 0.40)
                em["sad"] = max(em["sad"], 0.38)

    # 3. Trembling & Crying (periodic vocal tremolo + F0 jitter/slope)
    if tremolo >= 0.30 and voiced >= 0.55:
        trem_strength = float(np.clip((tremolo - 0.22) / 0.50, 0.40, 1.0))
        signals.append(f"am_tremolo({tremolo:.2f})")
        # Distinguish sobbing/crying vs trembling (require strong tremolo + falling F0 or quiet/paused sobs)
        if tremolo >= 0.55 and (f0_slope <= -20.0 or pause_ratio >= 0.18 or rel_rms <= -3.0):
            dl["crying"] = max(dl["crying"], min(0.95, 0.55 + 0.38 * trem_strength))
            dl["trembling"] = max(dl["trembling"], min(0.85, 0.45 + 0.30 * trem_strength))
            em["crying"] = max(em["crying"], min(0.92, 0.58 + 0.32 * trem_strength))
            em["sad"] = max(em["sad"], min(0.75, 0.45 + 0.25 * trem_strength))
        else:
            dl["trembling"] = max(dl["trembling"], min(0.95, 0.52 + 0.40 * trem_strength))
            if f0_slope <= -20.0:
                em["crying"] = max(em["crying"], 0.56)
                em["sad"] = max(em["sad"], 0.55)
            else:
                em["fearful"] = max(em["fearful"], 0.54)
                em["hurt"] = max(em["hurt"], 0.50)

    # 4. Hesitant (internal pauses + low rate; NEVER override clearly angry/hostile or high-energy speech as 'shy'!)
    tr_angry = float((transcript_cues.get("emotion_scores") or {}).get("angry", 0.0))
    tr_hurt = float((transcript_cues.get("emotion_scores") or {}).get("hurt", 0.0))
    is_hostile_line = bool(transcript_cues.get("has_hostile_wording")) or tr_angry >= 0.40
    if (pause_ratio >= 0.20 or (pause_ratio >= 0.12 and pause_count >= 2)) and not is_hostile_line:
        hes_score = float(np.clip(0.45 + pause_ratio * 0.95 + min(pause_count, 4) * 0.06, 0.0, 0.95))
        dl["hesitant"] = max(dl["hesitant"], hes_score)
        signals.append(f"pauses(ratio={pause_ratio:.2f},n={pause_count})")
        if rel_rms <= -1.0 and tr_hurt < 0.40:
            em["shy"] = max(em["shy"], 0.44)
        em["hurt"] = max(em["hurt"], 0.36)

    # 5. Breathless (fast/unvoiced bursts at normal-to-elevated volume; ignore pure high-freq BGM/SFX bleed on calm lines)
    has_breathless_text_cue = (
        int(transcript_cues.get("dash_break_count", 0)) > 0
        or (cps is not None and cps >= 6.0)
        or (pause_ratio >= 0.10 and crest_db >= 7.0)
    )
    if (
        rel_rms > -6.5
        and breathiness >= 0.28
        and (
            has_breathless_text_cue
            or (hf_ratio >= 0.50 and zcr >= 0.22 and voiced <= 0.40 and tremolo < 0.26 and (cps is not None and cps >= 5.2))
        )
    ):
        br_score = float(np.clip(0.48 + 0.35 * breathiness, 0.0, 0.92))
        dl["breathless"] = max(dl["breathless"], br_score)
        signals.append(f"breathless(hf={hf_ratio:.2f})")
        em["fearful"] = max(em["fearful"], 0.48)
        em["excited"] = max(em["excited"], 0.38)

    # 6. Pitch contour cues (rising -> surprised/excited, falling -> sad/hurt, wide std -> expressive)
    if f0_med > 0.0:
        if f0_slope >= 35.0:
            em["surprised"] = max(em["surprised"], float(np.clip(0.42 + (f0_slope - 35.0) / 140.0, 0.42, 0.85)))
            signals.append(f"rising_f0(+{f0_slope:.0f}Hz/s)")
        elif f0_slope <= -30.0:
            em["sad"] = max(em["sad"], float(np.clip(0.42 + (-f0_slope - 30.0) / 140.0, 0.42, 0.80)))
            signals.append(f"falling_f0({f0_slope:.0f}Hz/s)")

        if rel_f0 >= 4.5 and f0_std >= 22.0 and rel_rms >= 0.5:
            # High pitched loud shouting on hostile/grief lines is ANGRY/SHOUTING, not happy 'excited'!
            if is_hostile_line or tr_hurt >= 0.40:
                em["angry"] = max(em["angry"], 0.68)
                dl["shouting"] = max(dl["shouting"], 0.72)
                signals.append(f"high_intense_f0(+{rel_f0:.1f}st)")
            else:
                em["excited"] = max(em["excited"], 0.52)
                signals.append(f"high_varied_f0(+{rel_f0:.1f}st)")

    # 7. SenseVoice optional emotion & acoustic event enrichment
    sv_em = prosody.get("sensevoice_emotion")
    sv_map = {
        "HAPPY": "happy",
        "SAD": "sad",
        "ANGRY": "angry",
        "FEARFUL": "fearful",
        "SURPRISED": "surprised",
    }
    if sv_em in sv_map:
        mapped = sv_map[sv_em]
        em[mapped] = max(em[mapped], 0.52)
        signals.append(f"sensevoice:{sv_em}")

    for ev in prosody.get("sensevoice_events") or []:
        ev_l = ev.lower()
        if "laugh" in ev_l:
            dl["laughing"] = max(dl["laughing"], 0.88)
            em["happy"] = max(em["happy"], 0.78)
            signals.append("event:Laughter")
        elif "cry" in ev_l:
            dl["crying"] = max(dl["crying"], 0.90)
            em["crying"] = max(em["crying"], 0.85)
            em["sad"] = max(em["sad"], 0.60)
            signals.append("event:Crying")
        elif "sigh" in ev_l:
            dl["soft speech"] = max(dl["soft speech"], 0.55)
            em["frustrated"] = max(em["frustrated"], 0.48)
            em["sad"] = max(em["sad"], 0.46)
            signals.append("event:Sigh")
        elif "cough" in ev_l:
            signals.append("event:Cough")

    return (
        {k: round(v, 4) for k, v in em.items()},
        {k: round(v, 4) for k, v in dl.items()},
        signals,
    )


def _compute_speaker_baselines(
    segments: list[dict[str, Any]],
    raw_prosodies: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Compute per-speaker and episode-level median acoustic baselines."""
    ep_rms = [float(p["active_rms_db"]) for p in raw_prosodies if not p.get("is_silent", True)]
    ep_f0 = [float(p["f0_median_hz"]) for p in raw_prosodies if float(p.get("f0_median_hz", 0.0)) > 0.0]

    episode_baseline = {
        "rms_db": float(np.median(ep_rms)) if len(ep_rms) >= 2 else DEFAULT_BASELINE_RMS_DB,
        "f0_median_hz": float(np.median(ep_f0)) if ep_f0 else DEFAULT_BASELINE_F0_HZ,
    }

    by_spk_rms: dict[str, list[float]] = {}
    by_spk_f0: dict[str, list[float]] = {}
    for seg, p in zip(segments, raw_prosodies):
        spk = seg.get("speaker_id")
        if not spk or p.get("is_silent", True):
            continue
        by_spk_rms.setdefault(str(spk), []).append(float(p["active_rms_db"]))
        if float(p.get("f0_median_hz", 0.0)) > 0.0:
            by_spk_f0.setdefault(str(spk), []).append(float(p["f0_median_hz"]))

    speaker_baselines: dict[str, dict[str, float]] = {}
    for spk in set(by_spk_rms) | set(by_spk_f0):
        rms_vals = by_spk_rms.get(spk, [])
        f0_vals = by_spk_f0.get(spk, [])
        speaker_baselines[spk] = {
            "rms_db": float(np.median(rms_vals)) if len(rms_vals) >= 2 else episode_baseline["rms_db"],
            "f0_median_hz": float(np.median(f0_vals)) if len(f0_vals) >= 2 else episode_baseline["f0_median_hz"],
        }

    return speaker_baselines, episode_baseline


def _load_audio_mono(audio_path: Path | str | None) -> tuple[np.ndarray | None, int]:
    if audio_path is None:
        return None, 16000
    p = Path(audio_path)
    if not p.exists():
        logger.warning("Audio path does not exist for emotion analysis: %s", p)
        return None, 16000

    try:
        import soundfile as sf

        data, sr = sf.read(str(p), dtype="float32", always_2d=False)
        return _to_mono_float32(data), int(sr)
    except Exception:
        try:
            import librosa  # type: ignore

            data, sr = librosa.load(str(p), sr=None, mono=True)
            return _to_mono_float32(data), int(sr)
        except Exception as exc:
            logger.warning("Failed to load audio '%s' for emotion analysis: %s", p, exc)
            return None, 16000


def _extract_segment_samples(
    seg: dict[str, Any],
    full_audio: np.ndarray | None,
    full_sr: int,
) -> tuple[np.ndarray | None, int]:
    if "audio_samples" in seg and seg["audio_samples"] is not None:
        return _to_mono_float32(seg["audio_samples"]), int(seg.get("sample_rate", full_sr))
    if "samples" in seg and seg["samples"] is not None:
        return _to_mono_float32(seg["samples"]), int(seg.get("sample_rate", full_sr))

    seg_path = seg.get("audio_path") or seg.get("chunk_path")
    if seg_path and Path(seg_path).exists():
        return _load_audio_mono(seg_path)

    if full_audio is not None and "start_ms" in seg and "end_ms" in seg:
        s_idx = max(0, int(round((int(seg["start_ms"]) / 1000.0) * full_sr)))
        e_idx = min(len(full_audio), int(round((int(seg["end_ms"]) / 1000.0) * full_sr)))
        if e_idx > s_idx:
            return full_audio[s_idx:e_idx], full_sr

    return None, full_sr


class DramaEmotionAdapter(BaseEmotionAdapter):
    """
    CPU-only multimodal drama emotion & delivery analyzer (0 MiB VRAM).

    Fuses speaker-normalized acoustic prosody, Mandarin transcript cues, and
    conversational context into canonical ``emotion`` and ``delivery`` axes.
    """

    def __init__(
        self,
        spec: ModelSpec | None = None,
        *,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    ):
        if spec is None:
            spec = ModelSpec(
                key="drama-emotion-prosody",
                display_name="Drama Emotion & Delivery Analyzer",
                category="emotion",
                model_id="cpu-prosody-fusion-v1",
                estimated_vram_mb=0,
                requires_gpu=False,
                default_precision="fp32",
                description="Three-source CPU emotion & delivery analyzer (prosody + Chinese transcript + context).",
                phase=3,
                role="emotion_delivery",
            )
        super().__init__(spec)
        self.min_confidence = float(min_confidence)

    def load(self, device: str = "cpu", config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        if "min_confidence" in cfg:
            self.min_confidence = float(cfg["min_confidence"])
        self._is_loaded = True
        logger.info(
            "DramaEmotionAdapter ready on CPU (0 MiB VRAM, min_confidence=%.2f)",
            self.min_confidence,
        )

    def unload(self) -> None:
        self._is_loaded = False

    def analyze_segments(
        self,
        segments: list[dict[str, Any]],
        audio_path: Path | str | None,
        *,
        context_window: int = 2,
    ) -> list[EmotionAnalysisResult]:
        if not segments:
            return []

        full_audio, full_sr = _load_audio_mono(audio_path)

        # Pass 1: Extract segment slices and un-normalized prosody for speaker baseline calculation
        seg_audio: list[tuple[np.ndarray | None, int]] = []
        raw_prosodies: list[dict[str, Any]] = []
        for seg in segments:
            samples, sr = _extract_segment_samples(seg, full_audio, full_sr)
            seg_audio.append((samples, sr))
            sv_em = seg.get("sensevoice_emotion") or seg.get("asr_emotion") or seg.get("emotion")
            sv_ev = seg.get("sensevoice_events") or seg.get("events")
            if samples is not None:
                raw_prosodies.append(
                    extract_acoustic_prosody(
                        samples,
                        sr,
                        sensevoice_emotion=sv_em,
                        sensevoice_events=sv_ev,
                    )
                )
            else:
                raw_prosodies.append(
                    {
                        "is_silent": True,
                        "sensevoice_emotion": str(sv_em).upper().strip() if sv_em else None,
                        "sensevoice_events": list(sv_ev or []),
                    }
                )

        speaker_baselines, episode_baseline = _compute_speaker_baselines(segments, raw_prosodies)

        # Pass 2: Extract speaker-normalized prosody & transcript cues
        norm_prosodies: list[dict[str, Any]] = []
        transcript_cues_list: list[dict[str, Any]] = []
        enriched_segments: list[dict[str, Any]] = []

        for seg, (samples, sr) in zip(segments, seg_audio):
            spk = seg.get("speaker_id")
            baseline = speaker_baselines.get(str(spk), episode_baseline) if spk else episode_baseline
            sv_em = seg.get("sensevoice_emotion") or seg.get("asr_emotion") or seg.get("emotion")
            sv_ev = seg.get("sensevoice_events") or seg.get("events")

            if samples is not None:
                prosody = extract_acoustic_prosody(
                    samples,
                    sr,
                    speaker_baseline=baseline,
                    sensevoice_emotion=sv_em,
                    sensevoice_events=sv_ev,
                )
            else:
                prosody = {
                    "is_silent": True,
                    "sensevoice_emotion": str(sv_em).upper().strip() if sv_em else None,
                    "sensevoice_events": list(sv_ev or []),
                }

            dur_ms = seg.get("duration_ms")
            if dur_ms is None and "start_ms" in seg and "end_ms" in seg:
                dur_ms = max(0, int(seg["end_ms"]) - int(seg["start_ms"]))
            tr_cues = extract_transcript_emotion_cues(
                seg.get("text_zh") or seg.get("text") or "",
                dur_ms,
            )

            norm_prosodies.append(prosody)
            transcript_cues_list.append(tr_cues)
            enriched_segments.append(
                {
                    **seg,
                    "_acoustic": prosody,
                    "_transcript": tr_cues,
                }
            )

        # Pass 3: Context extraction & multimodal fusion
        results: list[EmotionAnalysisResult] = []
        for idx, seg in enumerate(segments):
            prosody = norm_prosodies[idx]
            tr_cues = transcript_cues_list[idx]
            ctx_cues = extract_context_cues(enriched_segments, idx, context_window=context_window)

            au_em, au_dl, au_signals = _score_audio_evidence(prosody, tr_cues)
            tr_em = tr_cues["emotion_scores"]
            tr_dl = tr_cues["delivery_scores"]
            cx_em = ctx_cues["emotion_scores"]
            cx_dl = ctx_cues["delivery_scores"]

            fused_em = _fuse_emotion_scores(au_em, tr_em, cx_em, prosody, tr_cues)
            fused_dl = _fuse_delivery_scores(au_dl, tr_dl, cx_dl)

            result = self._finalize_result(
                speaker_id=seg.get("speaker_id"),
                fused_em=fused_em,
                fused_dl=fused_dl,
                prosody=prosody,
                au_em=au_em,
                au_dl=au_dl,
                au_signals=au_signals,
                tr_cues=tr_cues,
                ctx_cues=ctx_cues,
            )
            results.append(result)

        return results

    def _finalize_result(
        self,
        *,
        speaker_id: str | None,
        fused_em: dict[str, float],
        fused_dl: dict[str, float],
        prosody: dict[str, Any],
        au_em: dict[str, float],
        au_dl: dict[str, float],
        au_signals: list[str],
        tr_cues: dict[str, Any],
        ctx_cues: dict[str, Any],
    ) -> EmotionAnalysisResult:
        # Rank non-neutral emotions
        non_neutral = [(e, fused_em[e]) for e in CANONICAL_EMOTIONS if e != "neutral"]
        non_neutral.sort(key=lambda kv: kv[1], reverse=True)
        top_em, top_em_score = non_neutral[0]
        second_em_score = non_neutral[1][1] if len(non_neutral) > 1 else 0.0

        # Rank non-normal deliveries
        non_normal_dl = [(d, fused_dl[d]) for d in CANONICAL_DELIVERIES if d != "normal speech"]
        non_normal_dl.sort(key=lambda kv: kv[1], reverse=True)
        top_dl, top_dl_score = non_normal_dl[0]

        # Conflict penalty when two opposing emotions tie closely at weak-to-moderate scores
        margin = top_em_score - second_em_score
        conflict_penalty = 0.0
        if second_em_score >= 0.25 and margin < 0.08 and top_em_score < 0.65:
            conflict_penalty = 0.14

        # Cross-source agreement bonus
        active_sources = sum(
            1
            for src in (au_em, tr_em_dict(tr_cues), ctx_cues["emotion_scores"])
            if float(src.get(top_em, 0.0)) >= 0.25
        )
        agreement_bonus = 0.10 if active_sources >= 2 else 0.0

        # Acoustic expressivity floor when audio alone carries clear delivery/prosody
        raw_confidence = float(np.clip(top_em_score + agreement_bonus - conflict_penalty, 0.0, 1.0))

        # Strong acoustic delivery (e.g., shouting, whisper, crying, trembling) should support
        # confidence even when text is short/neutral, while near-neutral audio + weak text falls back.
        if top_dl_score >= 0.55 and top_em_score >= 0.38:
            raw_confidence = max(raw_confidence, float(np.clip(0.55 * top_em_score + 0.45 * top_dl_score, 0.0, 1.0)))

        fallback_used = False
        if raw_confidence < self.min_confidence or top_em_score < 0.30:
            chosen_emotion = "neutral"
            chosen_delivery = "normal speech"
            fallback_used = True
            # For neutral fallback, confidence represents certainty of neutral (or low expressivity score)
            confidence = float(np.clip(raw_confidence, 0.0, 1.0))
            intensity = float(np.clip(top_em_score * 0.4, 0.0, 0.35))
        else:
            chosen_emotion = top_em
            chosen_delivery = top_dl if top_dl_score >= 0.38 else "normal speech"
            confidence = float(np.clip(raw_confidence, 0.0, 1.0))
            # Intensity reflects strength of emotional expression + prosodic energy
            rel_rms_boost = max(0.0, float(prosody.get("rel_rms_db", 0.0))) / 18.0
            trem_boost = float(prosody.get("tremolo_score", 0.0)) * 0.25
            intensity = float(
                np.clip(0.65 * top_em_score + 0.25 * top_dl_score + 0.15 * rel_rms_boost + trem_boost, 0.0, 1.0)
            )

        evidence = {
            "audio": {
                "prosody": {
                    k: v
                    for k, v in prosody.items()
                    if k in (
                        "is_silent",
                        "rms_db",
                        "active_rms_db",
                        "rel_rms_db",
                        "crest_factor_db",
                        "zcr",
                        "high_freq_ratio",
                        "f0_median_hz",
                        "f0_std_hz",
                        "f0_slope_hz_per_sec",
                        "voiced_fraction",
                        "internal_pause_ratio",
                        "tremolo_score",
                        "tremolo_var",
                        "sensevoice_emotion",
                        "sensevoice_events",
                    )
                },
                "emotion_scores": au_em,
                "delivery_scores": au_dl,
                "signals": au_signals,
            },
            "transcript": {
                "speaking_rate_cps": tr_cues.get("speaking_rate_cps"),
                "matched_markers": tr_cues.get("matched_markers", []),
                "emotion_scores": tr_cues.get("emotion_scores", {}),
                "delivery_scores": tr_cues.get("delivery_scores", {}),
            },
            "context": {
                "signals": ctx_cues.get("signals", []),
                "emotion_scores": ctx_cues.get("emotion_scores", {}),
                "delivery_scores": ctx_cues.get("delivery_scores", {}),
            },
            "fusion": {
                "top_emotion": top_em,
                "top_emotion_score": round(top_em_score, 4),
                "top_delivery": top_dl,
                "top_delivery_score": round(top_dl_score, 4),
                "active_sources": active_sources,
                "conflict_penalty": round(conflict_penalty, 4),
                "min_confidence": self.min_confidence,
            },
        }

        return EmotionAnalysisResult(
            speaker_id=speaker_id,
            emotion=chosen_emotion,
            intensity=round(intensity, 4),
            delivery=chosen_delivery,
            confidence=round(confidence, 4),
            evidence=evidence,
            fallback_used=fallback_used,
        )


def tr_em_dict(tr_cues: dict[str, Any]) -> dict[str, float]:
    return tr_cues.get("emotion_scores", {})


def _fuse_emotion_scores(
    au_em: dict[str, float],
    tr_em: dict[str, float],
    cx_em: dict[str, float],
    prosody: dict[str, Any],
    tr_cues: dict[str, Any],
) -> dict[str, float]:
    """
    Fuse audio, transcript, and context emotion scores.
    Strong acoustic prosody takes precedence over neutral or mild text;
    sarcastic context overrides superficial positive wording.
    """
    has_audio = not prosody.get("is_silent", True)
    fused = _zero_emotion_scores()

    for emo in CANONICAL_EMOTIONS:
        if emo == "neutral":
            continue
        a = float(au_em.get(emo, 0.0))
        t = float(tr_em.get(emo, 0.0))
        c = float(cx_em.get(emo, 0.0))

        if has_audio:
            # Base multimodal blend + dominant single-channel floor when a strong signal exists
            blend = 0.50 * a + 0.35 * t + 0.25 * c
            dominant = max(a * 0.92, t * 0.85, c * 0.82)
            score = max(blend, dominant)
        else:
            blend = 0.65 * t + 0.45 * c
            dominant = max(t * 0.90, c * 0.82)
            score = max(blend, dominant)

        fused[emo] = float(np.clip(score, 0.0, 1.0))

    # Sarcasm override: if context detects sarcastic contrast on superficially positive words,
    # suppress naive happy/excited and promote sarcastic.
    if fused["sarcastic"] >= 0.45 and tr_cues.get("has_positive_wording", False):
        fused["happy"] *= 0.35
        fused["excited"] *= 0.35

    # Loud shouting audio overrides mild cheerful text ambiguity unless explicitly laughing/excited
    if has_audio and float(prosody.get("rel_rms_db", 0.0)) >= 6.0:
        if not tr_cues.get("has_positive_wording", False) and "Laughter" not in (
            prosody.get("sensevoice_events") or []
        ):
            fused["angry"] = max(fused["angry"], float(au_em.get("angry", 0.0)))

    return {k: round(v, 4) for k, v in fused.items()}


def _fuse_delivery_scores(
    au_dl: dict[str, float],
    tr_dl: dict[str, float],
    cx_dl: dict[str, float],
) -> dict[str, float]:
    """Fuse delivery scores with acoustic prosody carrying primary authority."""
    fused = _zero_delivery_scores()
    for dl in CANONICAL_DELIVERIES:
        if dl == "normal speech":
            continue
        a = float(au_dl.get(dl, 0.0))
        t = float(tr_dl.get(dl, 0.0))
        c = float(cx_dl.get(dl, 0.0))
        score = max(0.68 * a + 0.24 * t + 0.12 * c, a * 0.96, t * 0.78)
        fused[dl] = float(np.clip(score, 0.0, 1.0))
    return {k: round(v, 4) for k, v in fused.items()}


def analyze_dialogue_emotions(
    segments: list[dict[str, Any]],
    audio_path: Path | str | None = None,
    *,
    context_window: int = 2,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    adapter: DramaEmotionAdapter | None = None,
) -> list[EmotionAnalysisResult]:
    """Convenience batch helper to analyze dialogue segments with ``DramaEmotionAdapter``."""
    engine = adapter or DramaEmotionAdapter(min_confidence=min_confidence)
    if not engine.is_loaded:
        engine.load("cpu", {"min_confidence": min_confidence})
    return engine.analyze_segments(segments, audio_path, context_window=context_window)
