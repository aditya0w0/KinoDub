"""Phase 3 tests for DramaEmotionAdapter (prosody + Chinese transcript + context fusion)."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import soundfile as sf

from app.adapters.base import BaseEmotionAdapter, EmotionAnalysisResult
from app.adapters.emotion_analyzer import (
    CANONICAL_DELIVERIES,
    CANONICAL_EMOTIONS,
    DramaEmotionAdapter,
    analyze_dialogue_emotions,
    extract_acoustic_prosody,
    extract_context_cues,
    extract_transcript_emotion_cues,
)

SR = 16000


def _harmonic_tone(
    duration_sec: float = 1.6,
    f0_start: float = 180.0,
    f0_end: float = 180.0,
    amp: float = 0.12,
    am_freq: float | None = None,
    am_depth: float = 0.0,
    noise_amp: float = 0.0,
    hf_noise_only: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Generate a deterministic harmonic speech-like test waveform."""
    n = int(round(duration_sec * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0_curve = np.linspace(f0_start, f0_end, n)
    phase = 2.0 * np.pi * np.cumsum(f0_curve) / SR
    sig = 0.65 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.10 * np.sin(3.0 * phase)
    sig *= amp

    if am_freq is not None and am_depth > 0.0:
        sig *= 1.0 + am_depth * np.sin(2.0 * np.pi * am_freq * t)

    if noise_amp > 0.0:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 1.0, n)
        if hf_noise_only:
            # High-pass emphasize > 2.2 kHz breath turbulence
            spec = np.fft.rfft(noise)
            freqs = np.fft.rfftfreq(n, d=1.0 / SR)
            spec[freqs < 2200.0] *= 0.05
            noise = np.fft.irfft(spec, n=n)
            noise /= max(np.std(noise), 1e-6)
        sig = sig + noise * noise_amp

    return sig.astype(np.float32)


def _whisper_wave(duration_sec: float = 1.6, amp: float = 0.015, seed: int = 7) -> np.ndarray:
    """Low-RMS breathy unvoiced noise (dominant energy > 2.2 kHz)."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * SR))
    noise = rng.normal(0.0, 1.0, n)
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    spec[freqs < 2200.0] *= 0.05
    breathy = np.fft.irfft(spec, n=n)
    breathy /= max(np.sqrt(np.mean(breathy ** 2)), 1e-6)
    return (breathy * amp).astype(np.float32)


def _hesitant_wave(amp: float = 0.10) -> np.ndarray:
    """Alternating short speech spurts separated by 280ms internal pauses."""
    spurt = _harmonic_tone(duration_sec=0.32, f0_start=175.0, f0_end=170.0, amp=amp)
    pause = np.zeros(int(0.28 * SR), dtype=np.float32)
    return np.concatenate([spurt, pause, spurt, pause, spurt]).astype(np.float32)


def _assert_valid_result(res: EmotionAnalysisResult) -> None:
    d = res.to_dict()
    assert set(d.keys()) == {
        "speaker_id",
        "emotion",
        "intensity",
        "delivery",
        "confidence",
        "evidence",
        "fallback_used",
    }
    assert d["emotion"] in CANONICAL_EMOTIONS
    assert d["delivery"] in CANONICAL_DELIVERIES
    assert 0.0 <= float(d["intensity"]) <= 1.0
    assert 0.0 <= float(d["confidence"]) <= 1.0
    assert isinstance(d["fallback_used"], bool)
    assert isinstance(d["evidence"], dict)
    assert "audio" in d["evidence"]
    assert "transcript" in d["evidence"]
    assert "context" in d["evidence"]


def test_vocabularies_and_cpu_lifecycle() -> None:
    assert len(CANONICAL_EMOTIONS) == 12
    assert len(set(CANONICAL_EMOTIONS)) == 12
    assert set(CANONICAL_EMOTIONS) == {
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
    }
    assert len(CANONICAL_DELIVERIES) == 9
    assert len(set(CANONICAL_DELIVERIES)) == 9
    assert set(CANONICAL_DELIVERIES) == {
        "normal speech",
        "whisper",
        "shouting",
        "soft speech",
        "hesitant",
        "trembling",
        "breathless",
        "laughing",
        "crying",
    }

    adapter = DramaEmotionAdapter()
    assert isinstance(adapter, BaseEmotionAdapter)
    assert adapter.spec.estimated_vram_mb == 0
    assert adapter.spec.requires_gpu is False
    assert adapter.is_loaded is False

    adapter.load("cpu")
    assert adapter.is_loaded is True
    assert adapter.analyze_segments([], None) == []
    adapter.unload()
    assert adapter.is_loaded is False


def test_audio_waveforms_override_identical_neutral_text(tmp_path: Path) -> None:
    """
    Identical neutral Chinese text ("我知道了") paired with distinct synthetic
    waveforms (normal baseline, high-SPL shout, low-RMS breathy whisper,
    amplitude-tremor crying/trembling) MUST produce distinct deliveries and emotions.
    """
    neutral_text = "我知道了"

    # Build a single WAV timeline for SPEAKER_A with 4 segments:
    # 0: normal baseline, 1: high-SPL shout, 2: low-RMS breathy whisper, 3: trembling sob
    w_normal = _harmonic_tone(duration_sec=1.5, f0_start=180.0, f0_end=180.0, amp=0.12)
    w_shout = _harmonic_tone(duration_sec=1.5, f0_start=230.0, f0_end=245.0, amp=0.75)
    w_whisper = _whisper_wave(duration_sec=1.5, amp=0.015)
    w_tremor_cry = _harmonic_tone(
        duration_sec=1.6,
        f0_start=235.0,
        f0_end=145.0,
        amp=0.075,
        am_freq=6.0,
        am_depth=0.65,
    )
    w_tremble = _harmonic_tone(
        duration_sec=1.5,
        f0_start=190.0,
        f0_end=195.0,
        amp=0.11,
        am_freq=6.0,
        am_depth=0.38,
    )

    chunks = [w_normal, w_shout, w_whisper, w_tremor_cry, w_tremble]
    full_audio = np.concatenate(chunks)
    wav_path = tmp_path / "drama_audio.wav"
    sf.write(str(wav_path), full_audio, SR)

    segments = []
    cursor_ms = 0
    for idx, ch in enumerate(chunks):
        dur_ms = int(round(len(ch) / SR * 1000))
        segments.append(
            {
                "id": idx,
                "speaker_id": "SPEAKER_A",
                "start_ms": cursor_ms,
                "end_ms": cursor_ms + dur_ms,
                "text_zh": neutral_text,
            }
        )
        cursor_ms += dur_ms

    results = analyze_dialogue_emotions(segments, wav_path, context_window=0)
    assert len(results) == 5
    for r in results:
        _assert_valid_result(r)
        assert r.speaker_id == "SPEAKER_A"

    # Seg 0: Normal baseline + neutral text -> neutral fallback
    assert results[0].emotion == "neutral"
    assert results[0].delivery == "normal speech"
    assert results[0].fallback_used is True

    # Seg 1: High-SPL shout overrides neutral text
    assert results[1].delivery == "shouting"
    assert results[1].emotion == "angry"
    assert results[1].fallback_used is False
    assert results[1].intensity > results[0].intensity

    # Seg 2: Low-RMS breathy whisper overrides neutral text
    assert results[2].delivery == "whisper"
    assert results[2].emotion != "neutral"
    assert results[2].fallback_used is False

    # Seg 3: Heavy amplitude-tremor + falling pitch -> crying
    assert results[3].delivery == "crying"
    assert results[3].emotion in ("crying", "sad")
    assert results[3].fallback_used is False

    # Seg 4: Amplitude-tremor at steady pitch -> trembling
    assert results[4].delivery == "trembling"
    assert results[4].emotion in ("fearful", "hurt", "sad", "crying")
    assert results[4].fallback_used is False


def test_context_window_shy_teasing_and_sarcastic_contrast() -> None:
    """Surrounding turns flip ambiguous/polite text to shy or sarcastic."""
    normal_wave = _harmonic_tone(duration_sec=1.4, f0_start=180.0, f0_end=180.0, amp=0.12)
    soft_wave = _harmonic_tone(duration_sec=1.4, f0_start=190.0, f0_end=185.0, amp=0.05)

    # Case A: Teasing -> shy follow-up
    tease_segs = [
        {
            "speaker_id": "SPK_MALE",
            "start_ms": 0,
            "end_ms": 1400,
            "text_zh": "你的脸红了，真可爱啊。",
            "audio_samples": normal_wave,
            "sample_rate": SR,
        },
        {
            "speaker_id": "SPK_FEMALE",
            "start_ms": 1500,
            "end_ms": 2900,
            "text_zh": "才、才没有呢……",
            "audio_samples": soft_wave,
            "sample_rate": SR,
        },
    ]
    tease_res = analyze_dialogue_emotions(tease_segs, None, context_window=2)
    _assert_valid_result(tease_res[1])
    assert tease_res[1].emotion == "shy"
    assert tease_res[1].fallback_used is False
    assert any("shy_response_to_teasing" in s for s in tease_res[1].evidence["context"]["signals"])

    # Case B: Hostile turn -> superficially positive reply becomes sarcastic
    sarcasm_segs = [
        {
            "speaker_id": "SPK_A",
            "start_ms": 0,
            "end_ms": 1400,
            "text_zh": "你给我滚出去，真是个混蛋！！",
            "audio_samples": _harmonic_tone(duration_sec=1.4, f0_start=220.0, f0_end=230.0, amp=0.70),
            "sample_rate": SR,
        },
        {
            "speaker_id": "SPK_B",
            "start_ms": 1600,
            "end_ms": 3000,
            "text_zh": "真是太好了，谢谢你啊。",
            "audio_samples": normal_wave,
            "sample_rate": SR,
        },
    ]
    sarc_res = analyze_dialogue_emotions(sarcasm_segs, None, context_window=2)
    _assert_valid_result(sarc_res[1])
    assert sarc_res[1].emotion == "sarcastic"
    assert sarc_res[1].fallback_used is False
    assert any("sarcastic_contrast" in s for s in sarc_res[1].evidence["context"]["signals"])


def test_weak_and_conflicting_evidence_falls_back_to_neutral() -> None:
    """Weak or mildly conflicting cues below min_confidence must fall back cleanly."""
    steady = _harmonic_tone(duration_sec=1.5, f0_start=175.0, f0_end=175.0, amp=0.12)

    segments = [
        # Completely neutral text + neutral audio
        {
            "speaker_id": "S1",
            "start_ms": 0,
            "end_ms": 1500,
            "text_zh": "今天下午三点开会。",
            "audio_samples": steady,
            "sample_rate": SR,
        },
        # Weak conflicting tokens (mild "谢谢" + mild "对不起") with neutral audio
        {
            "speaker_id": "S2",
            "start_ms": 1600,
            "end_ms": 3100,
            "text_zh": "谢谢，对不起。",
            "audio_samples": steady,
            "sample_rate": SR,
        },
    ]
    res = analyze_dialogue_emotions(segments, None, min_confidence=0.45)
    for item in res:
        _assert_valid_result(item)
        assert item.emotion == "neutral"
        assert item.delivery == "normal speech"
        assert item.fallback_used is True
        assert item.confidence < 0.45


def test_all_12_emotions_and_9_deliveries_reachable() -> None:
    """Verify every canonical emotion (12) and delivery (9) is reachable end-to-end."""
    steady = _harmonic_tone(duration_sec=1.5, f0_start=180.0, f0_end=180.0, amp=0.12)
    soft_tonal = _harmonic_tone(duration_sec=1.5, f0_start=175.0, f0_end=150.0, amp=0.04)
    shout = _harmonic_tone(duration_sec=1.5, f0_start=230.0, f0_end=240.0, amp=0.72)
    whisper = _whisper_wave(duration_sec=1.5, amp=0.015)
    hesitant = _hesitant_wave(amp=0.10)
    trembling = _harmonic_tone(duration_sec=1.5, f0_start=190.0, f0_end=195.0, amp=0.11, am_freq=6.0, am_depth=0.38)
    crying_w = _harmonic_tone(duration_sec=1.6, f0_start=240.0, f0_end=145.0, amp=0.075, am_freq=6.0, am_depth=0.65)
    breathless = _harmonic_tone(duration_sec=1.2, f0_start=210.0, f0_end=215.0, amp=0.10, noise_amp=0.14, hf_noise_only=True)
    rising_pitch = _harmonic_tone(duration_sec=1.2, f0_start=150.0, f0_end=330.0, amp=0.18)
    excited_wave = _harmonic_tone(duration_sec=1.2, f0_start=250.0, f0_end=340.0, amp=0.28)

    test_cases: list[tuple[str, str, dict]] = [
        ("neutral", "normal speech", {"speaker_id": "S", "text_zh": "好的，我知道了。", "audio_samples": steady, "sample_rate": SR, "duration_ms": 1500}),
        ("happy", "laughing", {"speaker_id": "S", "text_zh": "哈哈，太好了好开心！", "audio_samples": steady, "sample_rate": SR, "events": ["Laughter"], "duration_ms": 1500}),
        ("sad", "soft speech", {"speaker_id": "S", "text_zh": "我真的很难过，心碎了。", "audio_samples": soft_tonal, "sample_rate": SR, "duration_ms": 1500}),
        ("angry", "shouting", {"speaker_id": "S", "text_zh": "你给我闭嘴滚出去！！", "audio_samples": shout, "sample_rate": SR, "duration_ms": 1500}),
        ("shy", "whisper", {"speaker_id": "S", "text_zh": "别看我，好害羞……", "audio_samples": whisper, "sample_rate": SR, "duration_ms": 1500}),
        ("hurt", "soft speech", {"speaker_id": "S", "text_zh": "你居然背叛我，太令人心寒了。", "audio_samples": soft_tonal, "sample_rate": SR, "duration_ms": 1500}),
        ("crying", "crying", {"speaker_id": "S", "text_zh": "呜呜，求求你别走……", "audio_samples": crying_w, "sample_rate": SR, "duration_ms": 1600}),
        ("surprised", "normal speech", {"speaker_id": "S", "text_zh": "什么？！不会吧，天哪！", "audio_samples": rising_pitch, "sample_rate": SR, "duration_ms": 1200}),
        ("fearful", "trembling", {"speaker_id": "S", "text_zh": "别过来，我好害怕，救命……", "audio_samples": trembling, "sample_rate": SR, "duration_ms": 1500}),
        ("sarcastic", "normal speech", {"speaker_id": "S", "text_zh": "呵呵，你可真行，真是大好人。", "audio_samples": steady, "sample_rate": SR, "duration_ms": 1500}),
        ("excited", "normal speech", {"speaker_id": "S", "text_zh": "太棒了！终于成功了，好激动！", "audio_samples": excited_wave, "sample_rate": SR, "duration_ms": 1200}),
        ("frustrated", "soft speech", {"speaker_id": "S", "text_zh": "烦死了，没完没了，真是服了！", "audio_samples": steady, "sample_rate": SR, "events": ["Sigh"], "duration_ms": 1500}),
        # Additional explicit delivery checks: hesitant & breathless
        ("shy", "hesitant", {"speaker_id": "S", "text_zh": "我、我其实……不好意思……", "audio_samples": hesitant, "sample_rate": SR, "duration_ms": 1520}),
        ("fearful", "breathless", {"speaker_id": "S", "text_zh": "快跑——他们追上来了！", "audio_samples": breathless, "sample_rate": SR, "duration_ms": 1200}),
    ]

    observed_emotions: set[str] = set()
    observed_deliveries: set[str] = set()

    # Include a baseline neutral anchor so speaker-normalized RMS has an accurate anchor
    for expected_emo, expected_deliv, seg in test_cases:
        anchor = {"speaker_id": "S", "text_zh": "嗯。", "audio_samples": steady, "sample_rate": SR, "duration_ms": 1500}
        # Evaluate target segment with anchor baseline (context_window=0 for isolated label test)
        res = analyze_dialogue_emotions([anchor, seg], None, context_window=0)[1]
        _assert_valid_result(res)
        assert res.emotion == expected_emo, f"Expected emotion {expected_emo}, got {res.emotion} (evidence={res.evidence})"
        assert res.delivery == expected_deliv, f"Expected delivery {expected_deliv}, got {res.delivery} (evidence={res.evidence})"
        observed_emotions.add(res.emotion)
        observed_deliveries.add(res.delivery)

    assert observed_emotions == set(CANONICAL_EMOTIONS)
    assert observed_deliveries == set(CANONICAL_DELIVERIES)


def test_standalone_feature_extractors() -> None:
    prosody = extract_acoustic_prosody(
        _harmonic_tone(duration_sec=1.0, f0_start=200.0, f0_end=200.0, amp=0.15),
        SR,
        speaker_baseline={"rms_db": -22.0, "f0_median_hz": 180.0},
        sensevoice_emotion="HAPPY",
        sensevoice_events=["Laughter"],
    )
    assert prosody["is_silent"] is False
    assert 185.0 <= prosody["f0_median_hz"] <= 215.0
    assert prosody["voiced_fraction"] >= 0.75
    assert prosody["sensevoice_emotion"] == "HAPPY"
    assert prosody["sensevoice_events"] == ["Laughter"]

    silent_prosody = extract_acoustic_prosody(np.zeros(800, dtype=np.float32), SR)
    assert silent_prosody["is_silent"] is True

    tr_cues = extract_transcript_emotion_cues("什么？！你可真行……", duration_ms=1000)
    assert tr_cues["interrobang_count"] == 1
    assert tr_cues["ellipsis_count"] == 1
    assert tr_cues["emotion_scores"]["sarcastic"] > 0.4
    assert tr_cues["emotion_scores"]["surprised"] > 0.4

    ctx = extract_context_cues(
        [
            {"speaker_id": "A", "text_zh": "闭嘴滚出去！！"},
            {"speaker_id": "B", "text_zh": "真是谢谢你了。"},
        ],
        idx=1,
        context_window=2,
    )
    assert ctx["emotion_scores"]["sarcastic"] > 0.4
