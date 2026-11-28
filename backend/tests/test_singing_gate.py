"""Unit tests for Gate 0.5 singing-vs-speech classifier rules and Laya backward-compat schema."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.adapters.decision_laya import (
    FEATURE_DIM,
    LayaFeedbackLearner,
    _extract_feature_vector,
    build_laya_segment_state,
)
from app.adapters.singing_gate import (
    classify_singing_action,
    should_block_roformer_escalation,
    should_drop_instrumental_heavy_leak,
    should_keep_post_sep_vad_addition,
    should_override_vad_immunity,
    smooth_singing_scores,
)
from app.pipeline.stages.asr import _singing_text_tiebreaker


def test_singing_gate_two_tier_thresholds() -> None:
    # Pure singing (including seg 4 ratio=0.576 and seg 20 p_singing=0.159) -> hard_drop
    assert classify_singing_action(0.258, 0.190, 0.576) == "hard_drop"
    assert classify_singing_action(0.159, 0.035, 0.820) == "hard_drop"
    # Dialogue over loud BGM (high p_speech + moderate p_singing -> low ratio) -> keep
    assert classify_singing_action(0.140, 0.473, 0.228) == "keep"
    assert classify_singing_action(0.155, 0.351, 0.306) == "keep"
    # Grey zone (0.45 <= ratio < 0.55 with p_singing >= 0.05) -> soft_flag
    assert classify_singing_action(0.110, 0.115, 0.489) == "soft_flag"
    # Silent/tiny noise blip (ratio=0.50 but p_singing=0.004 < noise floor 0.05) -> keep
    assert classify_singing_action(0.004, 0.004, 0.500) == "keep"
    # Fix 1: low-speech singing hard-drop (ratio >= 0.55, p_singing >= 0.05, p_speech < 0.08)
    assert classify_singing_action(0.074, 0.023, 0.638) == "hard_drop"
    # High p_speech (>= 0.08) with p_singing < 0.12 stays soft_flag, NOT hard_drop
    assert classify_singing_action(0.100, 0.085, 0.560) == "soft_flag"
    # keep_lyrics=True bypasses hard_drop -> degrades to soft_flag
    assert classify_singing_action(0.250, 0.030, 0.893, keep_lyrics=True) == "soft_flag"


def test_fix2_instrumental_heavy_leak_and_fix3_post_sep_and_filter() -> None:
    # Fix 2: heavy_leak + vad < 0.25 + p_speech < 0.10 -> drop (no RMS threshold required)
    assert should_drop_instrumental_heavy_leak(True, 0.17, 0.04) is True
    assert should_drop_instrumental_heavy_leak(True, 0.32, 0.88) is False
    assert should_drop_instrumental_heavy_leak(False, 0.02, 0.02) is False
    assert should_drop_instrumental_heavy_leak(True, 0.02, 0.02, keep_lyrics=True) is False

    # Fix 3: strict AND (p_speech >= 0.15 AND ratio < 0.45)
    assert should_keep_post_sep_vad_addition(0.65, 0.13) is True
    # Low-speech instrumental/pop leak (p_speech=0.06, ratio=0.25) MUST be rejected!
    assert should_keep_post_sep_vad_addition(0.06, 0.25) is False
    # Singing with high ratio MUST be rejected even if p_speech >= 0.15
    assert should_keep_post_sep_vad_addition(0.20, 0.50) is False
    assert should_keep_post_sep_vad_addition(0.06, 0.80, keep_lyrics=True) is True


def test_roformer_block_and_vad_immunity_override() -> None:
    # Singing blocks BS-RoFormer and overrides Silero VAD immunity
    assert should_block_roformer_escalation(0.14, 0.48) is True
    assert should_override_vad_immunity(0.14, 0.55) is True

    # Dialogue over loud BGM (ratio too low) is NOT blocked and keeps VAD immunity
    assert should_block_roformer_escalation(0.15, 0.31) is False
    assert should_override_vad_immunity(0.15, 0.31) is False

    # keep_lyrics=True bypasses both blocks
    assert should_block_roformer_escalation(0.25, 0.88, keep_lyrics=True) is False
    assert should_override_vad_immunity(0.25, 0.88, keep_lyrics=True) is False


def test_neighbor_smoothing_boosts_lyric_fragment_and_protects_dialogue() -> None:
    segs = [
        {"start_ms": 0, "end_ms": 2000},
        {"start_ms": 2300, "end_ms": 3300},  # Short lyric fragment between two chorus lines
        {"start_ms": 3600, "end_ms": 5600},
        {"start_ms": 6000, "end_ms": 8000},  # Foreground dialogue right after chorus
    ]
    raw = [
        {"p_speech": 0.03, "p_singing": 0.22, "singing_ratio": 0.88},
        {"p_speech": 0.09, "p_singing": 0.09, "singing_ratio": 0.50},
        {"p_speech": 0.04, "p_singing": 0.20, "singing_ratio": 0.83},
        {"p_speech": 0.65, "p_singing": 0.10, "singing_ratio": 0.13},
    ]
    sm = smooth_singing_scores(segs, raw)
    # Middle lyric fragment boosted above hard_drop threshold (ratio >= 0.55, p_singing >= 0.12)
    assert sm[1]["singing_ratio"] > 0.55
    assert sm[1]["p_singing"] > 0.12
    # Foreground dialogue stays completely untouched by adjacent singing
    assert sm[3]["singing_ratio"] == 0.13
    assert sm[3]["p_singing"] == 0.10

    # Short <0.8s neighbor blip must NOT drag down an adjacent 5.38s singing line
    segs_blip = [
        {"start_ms": 0, "end_ms": 5380},    # 5.38s singing line
        {"start_ms": 5500, "end_ms": 5850}, # 0.35s blip (< 0.8s)
    ]
    raw_blip = [
        {"p_speech": 0.190, "p_singing": 0.258, "singing_ratio": 0.576},
        {"p_speech": 0.045, "p_singing": 0.003, "singing_ratio": 0.063},
    ]
    sm_blip = smooth_singing_scores(segs_blip, raw_blip)
    assert sm_blip[0]["singing_ratio"] == 0.576
    assert sm_blip[0]["p_singing"] == 0.258


def test_windowed_majority_voting_for_long_segments() -> None:
    import torch
    from app.adapters.singing_gate import CNN14_SAMPLE_RATE, SingingGateClassifier

    # Mock a lightweight CPU model that inspects mean amplitude to emit speech vs singing
    class _FakeModel:
        def __call__(self, batch: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((batch.shape[0], 30), dtype=torch.float32)
            for i in range(batch.shape[0]):
                amp = float(batch[i].abs().mean())
                if amp > 0.5:  # Singing window
                    out[i, 0] = 0.05   # Speech
                    out[i, 27] = 0.25  # Singing (ratio=0.83 -> hard_drop)
                else:  # Speech window
                    out[i, 0] = 0.70   # Speech
                    out[i, 27] = 0.05  # Singing (ratio=0.07 -> keep)
            return out

    clf = SingingGateClassifier()
    clf._model = _FakeModel()  # type: ignore[assignment]
    clf._speech_idx = 0
    clf._singing_idx = 27

    # 10s segment: first 6s speech (amp=0.1), last 4s singing (amp=0.8) -> majority is speech -> keep!
    audio = np.concatenate([
        np.full(6 * CNN14_SAMPLE_RATE, 0.1, dtype=np.float32),
        np.full(4 * CNN14_SAMPLE_RATE, 0.8, dtype=np.float32),
    ])
    res_speech_maj = clf.score_segments(audio, [{"start_ms": 0, "end_ms": 10000}])
    assert res_speech_maj[0]["window_count"] >= 4
    assert classify_singing_action(
        res_speech_maj[0]["p_singing"], res_speech_maj[0]["p_speech"], res_speech_maj[0]["singing_ratio"]
    ) == "keep"

    # 10s segment: 8s singing + 2s speech -> majority is singing -> hard_drop!
    audio2 = np.concatenate([
        np.full(8 * CNN14_SAMPLE_RATE, 0.8, dtype=np.float32),
        np.full(2 * CNN14_SAMPLE_RATE, 0.1, dtype=np.float32),
    ])
    res_sing_maj = clf.score_segments(audio2, [{"start_ms": 0, "end_ms": 10000}])
    assert classify_singing_action(
        res_sing_maj[0]["p_singing"], res_sing_maj[0]["p_speech"], res_sing_maj[0]["singing_ratio"]
    ) == "hard_drop"


def test_grey_zone_text_tiebreaker() -> None:
    counts = {"我爱你的歌声": 2, "快跑吧": 1}
    assert _singing_text_tiebreaker("我爱你的歌声！", 2500, counts) == "repeated_chorus"
    assert _singing_text_tiebreaker("啊……", 4500, counts) == "low_cps(0.22)"
    assert _singing_text_tiebreaker("师尊，快看这里！", 2200, counts) is None


def test_laya_learner_backward_compat_legacy_model(tmp_path: Path) -> None:
    # Write a legacy 8-dim learner_model.json AND raw JSONL without singing keys
    jsonl = tmp_path / "hitl_audio_feedback.jsonl"
    rows = []
    for i in range(12):
        dec = "bgm_leak" if i < 6 else "clean_audio"
        st = build_laya_segment_state(
            music_to_dialogue_rms=1.4 if i < 6 else 0.1,
            vad_clean_speech_prob=0.2 if i < 6 else 0.95,
            spectral_flatness=0.05,
            spectral_centroid=1800.0,
            orig=f"歌词第{i}句" if i < 6 else f"正常对话第{i}句",
            tiger="" if i < 6 else f"正常对话第{i}句",
        )
        rows.append(json.dumps({"decision": dec, "state": st}, ensure_ascii=False))
    jsonl.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Simulate an older persisted 8-dim model file with newer mtime
    legacy_model = tmp_path / "learner_model.json"
    legacy_model.write_text(
        json.dumps(
            {
                "sample_count": 12,
                "train_accuracy": 1.0,
                "weights": [0.1] * 8,
                "bias": 0.0,
                "mean": [0.0] * 8,
                "std": [1.0] * 8,
                "memory": {},
            }
        ),
        encoding="utf-8",
    )

    learner = LayaFeedbackLearner(tmp_path)
    assert learner.load_or_fit() is True
    assert learner.weights is not None
    assert len(learner.weights) == FEATURE_DIM

    # Verify new state with singing features extracts cleanly and predicts without crashing
    st_new = build_laya_segment_state(
        music_to_dialogue_rms=1.2,
        vad_clean_speech_prob=0.92,
        spectral_flatness=0.03,
        p_singing=0.88,
        p_speech=0.10,
        singing_ratio=0.898,
        orig="一段全新的歌声",
        tiger="",
    )
    vec = _extract_feature_vector(st_new)
    assert len(vec) == FEATURE_DIM
    assert np.isclose(vec[4], 0.88)
    assert np.isclose(vec[5], 0.10)
    # Should not raise
    _ = learner.predict_override(st_new)
