"""Unit tests for ASR candidate selection and RoFormer lyric-expansion guards."""

from app.pipeline.stages.asr import _is_roformer_lyric_expansion, _select_best_candidate


def test_roformer_lyric_expansion_guard_blocks_bgm_singing_append():
    orig = "美不破费喽。"
    roformer = "美不破费了，现实中在输入未发送。"
    sec = "没不过背篓，坚持着在输入未发送。"

    assert _is_roformer_lyric_expansion(orig, roformer) is True
    chosen, source = _select_best_candidate(
        orig,
        None,
        sec,
        roformer_text=roformer,
        bleed_suspected=True,
    )
    assert chosen == orig
    assert source == "original_guarded_against_roformer_lyrics"


def test_roformer_still_wins_when_recovering_missing_or_short_dialogue():
    # When original is empty or completely different/garbled, RoFormer still wins on bleed
    chosen, source = _select_best_candidate(
        "",
        None,
        None,
        roformer_text="你放开我姐！",
        bleed_suspected=True,
    )
    assert chosen == "你放开我姐！"
    assert source == "roformer_bleed_escalation"


def test_laya_feedback_learner_trains_persists_and_overrides(tmp_path):
    from app.adapters.decision_laya import (
        LayaFeedbackLearner,
        build_laya_segment_state,
        record_explicit_audio_feedback,
    )

    workdir = tmp_path / "laya_learner"
    for i in range(6):
        record_explicit_audio_feedback(
            workdir,
            build_laya_segment_state(
                music_to_dialogue_rms=1.6,
                vad_clean_speech_prob=0.2,
                spectral_flatness=0.04,
                orig=f"熟悉的脸孔歌词{i}",
                tiger="",
            ),
            "bgm_leak",
            async_learner=False,
        )
        record_explicit_audio_feedback(
            workdir,
            build_laya_segment_state(
                music_to_dialogue_rms=0.15,
                vad_clean_speech_prob=0.99,
                spectral_flatness=0.005,
                orig=f"你放开我姐对话{i}",
                tiger=f"你放开我姐对话{i}",
            ),
            "clean_audio",
            async_learner=False,
        )

    assert (workdir / "learner_model.json").exists()
    learner = LayaFeedbackLearner(workdir)
    assert learner.load_or_fit() is True
    assert learner.sample_count == 12
    assert learner.train_accuracy >= 0.9

    # Exact memory recall
    ov_mem = learner.predict_override(
        build_laya_segment_state(
            music_to_dialogue_rms=0.5,
            vad_clean_speech_prob=0.8,
            spectral_flatness=0.01,
            orig="熟悉的脸孔歌词0",
            tiger="",
        )
    )
    assert ov_mem is not None and ov_mem["decision"] == "bgm_leak"

    # Classifier generalization on unseen acoustic+text features
    ov_clean = learner.predict_override(
        build_laya_segment_state(
            music_to_dialogue_rms=0.10,
            vad_clean_speech_prob=0.99,
            spectral_flatness=0.004,
            orig="全新的干净台词",
            tiger="全新的干净台词",
        )
    )
    assert ov_clean is not None and ov_clean["decision"] == "clean_audio"


def test_subtract_covered_intervals_recovers_long_speech_around_short_fragment():
    from app.pipeline.stages.asr import subtract_covered_intervals

    # Post-sep VAD found 75.86s -> 83.70s, while pre-sep VAD only caught 80.82s -> 81.23s
    pieces = subtract_covered_intervals(75860, 83700, [(80816, 81232)], min_len_ms=650)
    assert pieces == [(75860, 80816), (81232, 83700)]


def test_split_segment_naturally_distributes_zh_across_all_cues():
    from app.pipeline.stages.subtitle import split_segment_naturally

    seg = {
        "start_ms": 103344,
        "end_ms": 117984,
        "text_zh": "洋洋睡了。洋洋问我了，问我是不是喜欢你。我说是。他不生气。他说他想让姐姐一会儿。你俩算计我。你要是不愿意，就当没发生过。",
        "text_translated": "Yangyang's asleep. He asked me if I liked you. I said yes. He wasn't mad—he said he wants to give sister a little while. You two are scheming against me. If you don't want to, pretend it never happened.",
    }
    split = split_segment_naturally(seg, max_chars_per_block=84, max_duration_ms=6500)
    assert len(split) == 3
    assert all(s["text_zh"].strip() != "" for s in split)
    assert "".join(s["text_zh"] for s in split) == seg["text_zh"]
