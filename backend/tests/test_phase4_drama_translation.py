"""Phase 4 Tests: Drama-Aware Translation with dubbing_mode, clean_tts_text, and metadata propagation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.base import BaseEmotionAdapter, BaseTranslatorAdapter, EmotionAnalysisResult
from app.adapters.translator_gguf import (
    GGUFTranslatorAdapter,
    build_translation_prompt,
    clean_tts_text,
)
from app.config import Settings
from app.core.hardware import HardwareMonitor
from app.core.model_manager import ModelManager, ModelSpec
from app.db.database import Database
from app.pipeline.base import JobPaths, StageContext, read_json, write_json_atomic
from app.pipeline.stages.translation import TranslationStage


def _make_stage_context(
    tmp_path: Path,
    *,
    config: dict[str, Any] | None = None,
    filename: str = "ep04.mp4",
) -> tuple[StageContext, Database, ModelManager]:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "app.db",
        models_dir=tmp_path / "models",
        require_cuda=False,
        min_free_disk_gb=0.1,
    )
    db = Database(settings.resolved_db_path())
    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=0, storage_path=settings.resolved_storage_dir())
    mm = ModelManager(hw, require_cuda=False, vram_safety_margin_mb=0)
    job_cfg = dict(config or {})
    job = db.create_job(filename=filename, config=job_cfg)
    job_id = job["id"]
    paths = JobPaths(settings.resolved_storage_dir(), job_id)
    paths.ensure_dirs()
    ctx = StageContext(
        job_id=job_id,
        config=job_cfg,
        paths=paths,
        settings=settings,
        db=db,
        hardware=hw,
        model_manager=mm,
        log_fn=lambda stage, level, msg: None,
    )
    return ctx, db, mm


def test_clean_tts_text_strips_brackets_and_notes_without_corrupting_dialogue() -> None:
    assert clean_tts_text("(berbisik) Jangan pergi! [menangis]") == "Jangan pergi!"
    assert clean_tts_text("（menghela napas）Aku... aku tidak tahu. 【Catatan: pelan】") == "Aku... aku tidak tahu."
    assert clean_tts_text("Kau pikir aku takut? TL: nada menantang") == "Kau pikir aku takut?"
    assert clean_tts_text("Note: karakter sedang marah\nPergi dari sini!") == "Pergi dari sini!"
    assert clean_tts_text("Dia berkata 'tidak' (dengan tegas).") == "Dia berkata 'tidak'."
    assert clean_tts_text("  ((nested))  Halo   dunia!  ") == "Halo dunia!"
    assert clean_tts_text("(hanya arahan)") == ""
    normal = "Tuan Muda, aku benar-benar tidak sengaja memecahkan cangkir ini."
    assert clean_tts_text(normal) == normal


def test_build_translation_prompt_dubbing_false_keeps_legacy_format_identical(tmp_path: Path) -> None:
    items = [
        {
            "index": 0,
            "speaker": "SPK_00",
            "character_name": "Gu Chen",
            "speaking_style": "dingin dan tegas",
            "emotion": "angry",
            "intensity": 0.9,
            "delivery": "shouting",
            "start_ms": 1000,
            "end_ms": 3000,
            "duration_sec": 2.0,
            "text": "你给我滚出去！",
        }
    ]
    sys_p, usr_p = build_translation_prompt(items, source_lang="zh", target_lang="id", dubbing_mode=False)

    assert "expert subtitle translator" in sys_p
    assert "Keep lines concise and subtitle-ready." in sys_p
    assert "Spoken Dubbing Dialogue" not in sys_p
    assert "Translate these segments from zh to id:" in usr_p

    # Legacy payload must NOT include dubbing-only metadata fields
    json_part = usr_p.split("Translate these segments from zh to id:\n", 1)[1].rsplit("\n\nReturn ONLY the JSON array.", 1)[0]
    parsed_payload = json.loads(json_part)
    assert parsed_payload == [
        {
            "id": 0,
            "speaker": "SPK_00",
            "emotion": "angry",
            "zh": "你给我滚出去！",
        }
    ]

    # Verify GGUFTranslatorAdapter.translate_batch uses legacy prompt when dubbing_mode=False
    spec = ModelSpec(
        key="translator-gguf",
        display_name="GGUF",
        category="translator",
        model_id="stub",
        estimated_vram_mb=0,
        requires_gpu=False,
    )
    adapter = GGUFTranslatorAdapter(spec=spec, gguf_dir=tmp_path)
    adapter._is_loaded = True
    captured: dict[str, str] = {}

    def fake_chat(s: str, u: str, *, max_tokens: int) -> str:
        captured["sys"] = s
        captured["usr"] = u
        return json.dumps([{"id": 0, "translation": "Keluar dari sini!"}])

    adapter._chat = fake_chat  # type: ignore[method-assign]
    out = adapter.translate_batch(items, dubbing_mode=False)
    assert out == [{"index": 0, "translation": "Keluar dari sini!"}]
    assert captured["sys"] == sys_p
    assert captured["usr"] == usr_p


def test_build_translation_prompt_dubbing_true_injects_metadata() -> None:
    items = [
        {
            "index": 3,
            "speaker": "SPK_01",
            "speaker_id": "SPK_01",
            "character_name": "Su Wan",
            "speaking_style": "lembut namun tegas",
            "emotion": "hurt",
            "intensity": 0.78,
            "delivery": "trembling",
            "start_ms": 1200,
            "end_ms": 3700,
            "duration_sec": 2.5,
            "text": "你从来没有相信过我。",
        }
    ]
    sys_p, usr_p = build_translation_prompt(items, source_lang="zh", target_lang="id", dubbing_mode=True)

    assert "spoken" in sys_p.lower()
    assert "NEVER include stage directions" in sys_p
    assert "duration_sec" in sys_p
    assert "NEVER sacrificing semantic accuracy" in sys_p

    for key in (
        '"speaker": "SPK_01"',
        '"speaker_id": "SPK_01"',
        '"character_name": "Su Wan"',
        '"speaking_style": "lembut namun tegas"',
        '"emotion": "hurt"',
        '"intensity": 0.78',
        '"delivery": "trembling"',
        '"start_ms": 1200',
        '"end_ms": 3700',
        '"duration_sec": 2.5',
    ):
        assert key in usr_p, f"Missing expected metadata {key} in dubbing prompt"


def test_legacy_stub_translator_compatibility_without_dubbing_kwarg(tmp_path: Path) -> None:
    """Existing stub translators (like test_phase1.py) without `dubbing_mode` or `video_title` kwargs must never break."""

    class _LegacyStubTranslator(BaseTranslatorAdapter):
        def __init__(self, spec: ModelSpec):
            super().__init__(spec)
            self.calls: list[dict[str, Any]] = []

        def load(self, device: str, config: dict[str, Any] | None = None) -> None:
            self._is_loaded = True

        def translate_batch(
            self,
            items: list[dict[str, Any]],
            *,
            source_lang: str = "zh",
            target_lang: str = "id",
            style: str = "natural_drama",
            glossary: list[dict[str, Any]] | None = None,
            prev_context: list[dict[str, Any]] | None = None,
            next_context: list[dict[str, Any]] | None = None,
        ) -> list[dict[str, Any]]:
            self.calls.append({"count": len(items), "source_lang": source_lang, "target_lang": target_lang})
            return [
                {"index": it["index"], "translation": "(berbisik) Jangan pergi! [pelan]"}
                for it in items
            ]

        def unload(self) -> None:
            self._is_loaded = False

    for dubbing_flag in (False, True):
        sub_dir = tmp_path / f"run_{dubbing_flag}"
        ctx, _, mm = _make_stage_context(sub_dir, config={"dubbing_mode": dubbing_flag})
        mm.register(
            ModelSpec(
                key="translator-gguf",
                display_name="Legacy Stub",
                category="translator",
                model_id="stub",
                estimated_vram_mb=0,
                requires_gpu=False,
            ),
            _LegacyStubTranslator,
        )
        write_json_atomic(
            ctx.paths.asr_raw_file,
            {
                "source_language": "zh",
                "segments": [
                    {"index": 0, "start_ms": 0, "end_ms": 2000, "text": "别走。"},
                ],
            },
        )
        res = TranslationStage().run(ctx)
        assert res.status == "completed"
        out = read_json(ctx.paths.translation_raw_file)
        if dubbing_flag:
            assert out["segments"][0]["text_translated"] == "Jangan pergi!"
        else:
            assert out["segments"][0]["text_translated"] == "(berbisik) Jangan pergi! [pelan]"


def test_shorten_for_dubbing_single_pass_and_meaning_guards(tmp_path: Path) -> None:
    spec = ModelSpec(
        key="translator-gguf",
        display_name="GGUF",
        category="translator",
        model_id="stub",
        estimated_vram_mb=0,
        requires_gpu=False,
    )
    adapter = GGUFTranslatorAdapter(spec=spec, gguf_dir=tmp_path)
    adapter._is_loaded = True

    item = {
        "index": 0,
        "speaker": "SPK_00",
        "character_name": "Gu Chen",
        "speaking_style": "tegas",
        "emotion": "angry",
        "delivery": "shouting",
        "text": "你以为我会相信你吗？",
    }
    orig = "Apa kamu benar-benar mengira aku akan mempercayai semua omong kosongmu itu sekarang?"

    # 1. Valid tightening strips brackets/quotes and returns clean string in 1 call
    chat_calls = 0

    def chat_valid(s: str, u: str, *, max_tokens: int) -> str:
        nonlocal chat_calls
        chat_calls += 1
        return '"(kesal) Kau pikir aku percaya omong kosongmu?"'

    adapter._chat = chat_valid  # type: ignore[method-assign]
    shortened = adapter.shorten_for_dubbing(item, orig, target_duration_sec=2.5)
    assert chat_calls == 1
    assert shortened == "Kau pikir aku percaya omong kosongmu?"

    # 2. Empty output guard -> returns original clean translation
    adapter._chat = lambda s, u, *, max_tokens: "   (hanya catatan)   "  # type: ignore[method-assign]
    assert adapter.shorten_for_dubbing(item, orig, target_duration_sec=2.5) == orig

    # 3. Over-truncation guard (<25% of >=20 char line) -> returns original
    adapter._chat = lambda s, u, *, max_tokens: "Tidak."  # type: ignore[method-assign]
    assert adapter.shorten_for_dubbing(item, orig, target_duration_sec=2.5) == orig

    # 4. Leaked CJK guard -> returns original
    adapter._chat = lambda s, u, *, max_tokens: "Kau pikir aku percaya 你吗?"  # type: ignore[method-assign]
    assert adapter.shorten_for_dubbing(item, orig, target_duration_sec=2.5) == orig

    # 5. Never makes line longer than original
    adapter._chat = lambda s, u, *, max_tokens: orig + " tambahan kalimat panjang sekali."  # type: ignore[method-assign]
    assert adapter.shorten_for_dubbing(item, orig, target_duration_sec=2.5) == orig


def test_translation_stage_shortens_only_over_budget_max_once(tmp_path: Path) -> None:
    shorten_calls: list[int] = []

    class _DubbingTranslator(BaseTranslatorAdapter):
        def load(self, device: str, config: dict[str, Any] | None = None) -> None:
            self._is_loaded = True

        def translate_batch(
            self,
            items: list[dict[str, Any]],
            *,
            source_lang: str = "zh",
            target_lang: str = "id",
            style: str = "natural_drama",
            glossary: list[dict[str, Any]] | None = None,
            prev_context: list[dict[str, Any]] | None = None,
            next_context: list[dict[str, Any]] | None = None,
            video_title: str | None = None,
            dubbing_mode: bool = False,
        ) -> list[dict[str, Any]]:
            assert dubbing_mode is True
            return [
                {
                    "index": 0,
                    # 2.0s * 15 * 1.30 = 39 chars budget -> 14 chars fits comfortably (NO shortening)
                    "translation": "(pelan) Jangan pergi!",
                },
                {
                    "index": 1,
                    # 1.0s * 15 * 1.30 = 19.5 chars budget -> 73 chars exceeds budget -> 1 pass
                    "translation": "Aku benar-benar tidak pernah menyangka kamu tega melakukan hal sekejam ini padaku.",
                },
            ]

        def shorten_for_dubbing(
            self,
            item: dict[str, Any],
            translation: str,
            target_duration_sec: float,
            *,
            target_lang: str = "id",
            max_chars_per_sec: float = 15.0,
        ) -> str:
            shorten_calls.append(item["index"])
            # Still slightly above 19.5 chars (26 chars), verifying NO second pass and NO rigid truncation
            return "Aku tak sangka kau sekejam ini."

        def unload(self) -> None:
            self._is_loaded = False

    ctx, _, mm = _make_stage_context(
        tmp_path,
        config={
            "dubbing_mode": True,
            "dubbing_max_length_ratio": 1.30,
            "dubbing_target_cps": 15.0,
        },
    )
    mm.register(
        ModelSpec(
            key="translator-gguf",
            display_name="Dubbing Translator",
            category="translator",
            model_id="stub",
            estimated_vram_mb=0,
            requires_gpu=False,
        ),
        _DubbingTranslator,
    )
    write_json_atomic(
        ctx.paths.asr_raw_file,
        {
            "source_language": "zh",
            "segments": [
                {"index": 0, "start_ms": 0, "end_ms": 2000, "text": "别走。"},
                {"index": 1, "start_ms": 2200, "end_ms": 3200, "text": "真没想到你竟然这么狠心。"},
            ],
        },
    )

    res = TranslationStage().run(ctx)
    assert res.status == "completed"
    # Shortening ran ONLY for segment 1 and AT MOST once
    assert shorten_calls == [1]
    out = read_json(ctx.paths.translation_raw_file)
    assert out["dubbing_mode"] is True
    assert out["segments"][0]["text_translated"] == "Jangan pergi!"
    assert out["segments"][1]["text_translated"] == "Aku tak sangka kau sekejam ini."


def test_translation_stage_source_priority_emotion_fallback_and_metadata_propagation(tmp_path: Path) -> None:
    captured_items: list[dict[str, Any]] = []

    class _InspectingTranslator(BaseTranslatorAdapter):
        def load(self, device: str, config: dict[str, Any] | None = None) -> None:
            self._is_loaded = True

        def translate_batch(
            self,
            items: list[dict[str, Any]],
            *,
            source_lang: str = "zh",
            target_lang: str = "id",
            style: str = "natural_drama",
            glossary: list[dict[str, Any]] | None = None,
            prev_context: list[dict[str, Any]] | None = None,
            next_context: list[dict[str, Any]] | None = None,
            dubbing_mode: bool = False,
        ) -> list[dict[str, Any]]:
            captured_items.extend(items)
            return [{"index": it["index"], "translation": f"ID:{it['text']}"} for it in items]

        def unload(self) -> None:
            self._is_loaded = False

    class _StubEmotionAdapter(BaseEmotionAdapter):
        def load(self, device: str, config: dict[str, Any] | None = None) -> None:
            self._is_loaded = True

        def analyze_segments(
            self,
            segments: list[dict[str, Any]],
            audio_path: Path | str | None,
            *,
            context_window: int = 2,
        ) -> list[EmotionAnalysisResult]:
            return [
                EmotionAnalysisResult(
                    speaker_id=seg.get("speaker"),
                    emotion="crying",
                    intensity=0.88,
                    delivery="trembling",
                    confidence=0.91,
                    evidence={"transcript_cue": "为什么"},
                    fallback_used=False,
                )
                for seg in segments
            ]

        def unload(self) -> None:
            self._is_loaded = False

    ctx, db, mm = _make_stage_context(
        tmp_path,
        config={
            "enable_diarization": True,
            "enable_emotion_analysis": True,
            "dubbing_mode": True,
        },
    )
    mm.register(
        ModelSpec(
            key="translator-gguf",
            display_name="Inspect Translator",
            category="translator",
            model_id="stub",
            estimated_vram_mb=0,
            requires_gpu=False,
        ),
        _InspectingTranslator,
    )
    mm.register(
        ModelSpec(
            key=ctx.settings.default_emotion_model,
            display_name="Stub Emotion",
            category="emotion",
            model_id="stub-emo",
            estimated_vram_mb=0,
            requires_gpu=False,
        ),
        _StubEmotionAdapter,
    )

    char = db.create_character(
        display_name="Lin Wan",
        speaking_style="emosional, lembut",
        character_id="char_linwan",
    )
    db.upsert_episode_speaker(
        job_id=ctx.job_id,
        speaker_id="SPK_02",
        character_id=char["id"],
        match_confidence=0.95,
        match_status="matched",
    )

    # Write asr_raw.json AND asr_diarized.json (no aligned.json -> must pick asr_diarized.json)
    write_json_atomic(
        ctx.paths.asr_raw_file,
        {
            "source_language": "zh",
            "segments": [{"index": 0, "start_ms": 0, "end_ms": 1000, "text": "RAW_SHOULD_NOT_BE_USED"}],
        },
    )
    write_json_atomic(
        ctx.paths.asr_diarized_file,
        {
            "source_language": "zh",
            "segments": [
                {
                    "index": 0,
                    "start_ms": 500,
                    "end_ms": 3000,
                    "text": "为什么你要这样对我？",
                    "speaker": "SPK_02",
                    "speaker_confidence": 0.93,
                    "is_overlap": True,
                }
            ],
        },
    )

    res = TranslationStage().run(ctx)
    assert res.status == "completed"

    # Optional Phase 3 fallback should have created emotion_analysis.json
    assert ctx.paths.emotion_file.exists()

    # Batch item passed to translator must be enriched with character + emotion + timing metadata
    assert len(captured_items) == 1
    item = captured_items[0]
    assert item["text"] == "为什么你要这样对我？"
    assert item["speaker"] == "SPK_02"
    assert item["character_id"] == "char_linwan"
    assert item["character_name"] == "Lin Wan"
    assert item["speaking_style"] == "emosional, lembut"
    assert item["emotion"] == "crying"
    assert item["intensity"] == pytest.approx(0.88)
    assert item["delivery"] == "trembling"
    assert item["start_ms"] == 500
    assert item["end_ms"] == 3000
    assert item["duration_sec"] == pytest.approx(2.5)

    # translation_raw.json must propagate character_id, speaker_confidence, is_overlap, emotion, emotion_meta
    out = read_json(ctx.paths.translation_raw_file)
    seg_out = out["segments"][0]
    assert seg_out["character_id"] == "char_linwan"
    assert seg_out["character_name"] == "Lin Wan"
    assert seg_out["speaker_confidence"] == pytest.approx(0.93)
    assert seg_out["is_overlap"] is True
    assert seg_out["emotion"] == "crying"
    assert seg_out["emotion_meta"]["delivery"] == "trembling"
    assert seg_out["emotion_meta"]["intensity"] == pytest.approx(0.88)
