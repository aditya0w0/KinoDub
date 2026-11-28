"""Phase 5 tests: Pluggable TTS Architecture (Qwen3-TTS, CosyVoice 3, Chatterbox, Mock)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.base import BaseTTSAdapter, TTSRequest, TTSResult
from app.adapters.emotion_analyzer import CANONICAL_DELIVERIES, CANONICAL_EMOTIONS
from app.adapters.tts_chatterbox import ChatterboxTTSAdapter, MockTTSAdapter
from app.adapters.tts_common import (
    map_emotion_to_tts_profile,
    resolve_character_voice_binding,
    run_with_oom_recovery,
    save_wav_atomic,
    select_best_voice_reference,
)
from app.adapters.tts_cosyvoice import CosyVoice3Adapter
from app.adapters.tts_qwen3 import (
    Qwen3TTSAdapter,
    default_qwen3_tts_spec,
)
from app.core.exceptions import GPUOutOfMemoryError, ModelLoadError
from app.db.database import Database


def _write_tone_wav(path: Path, duration_sec: float = 6.5, sr: int = 24000, freq: float = 180.0) -> Path:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    samples = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    save_wav_atomic(path, samples, sr)
    return path


class _FakeCudaModule:
    """Minimal module-like fake for model CPU-offload checks during unload/OOM."""

    def __init__(self) -> None:
        self.to_calls: list[str] = []

    def to(self, device: str) -> "_FakeCudaModule":
        self.to_calls.append(device)
        return self


class _FakeQwen3Model:
    def __init__(self, *, oom_first: bool = False, sr: int = 24000) -> None:
        self.model = _FakeCudaModule()
        self.sr = sr
        self.oom_first = oom_first
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._attempt = 0

    def generate_voice_clone(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
        self._attempt += 1
        self.calls.append(("voice_clone", kwargs))
        if self.oom_first and self._attempt == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 512 MiB")
        n = int(0.8 * self.sr)
        t = np.arange(n, dtype=np.float32) / self.sr
        wav = 0.2 * np.sin(2.0 * np.pi * 210.0 * t)
        return [wav], self.sr

    def generate_custom_voice(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
        self._attempt += 1
        self.calls.append(("custom_voice", kwargs))
        n = int(0.9 * self.sr)
        t = np.arange(n, dtype=np.float32) / self.sr
        wav = 0.2 * np.sin(2.0 * np.pi * 240.0 * t)
        return [wav], self.sr


class _FakeCosyVoice3Model:
    def __init__(self, *, sample_rate: int = 24000, oom_first: bool = False) -> None:
        self.sample_rate = sample_rate
        self.oom_first = oom_first
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.model = types.SimpleNamespace(
            llm=_FakeCudaModule(),
            flow=_FakeCudaModule(),
            hift=_FakeCudaModule(),
        )
        self._attempt = 0

    def inference_instruct2(self, tts_text: str, instruct_text: str, prompt_wav: str, **kwargs: Any):
        self._attempt += 1
        self.calls.append(("instruct2", (tts_text, instruct_text, prompt_wav), kwargs))
        if self.oom_first and self._attempt == 1:
            raise RuntimeError("CUDA out of memory while running CosyVoice3")
        half = int(0.45 * self.sample_rate)
        t = np.arange(half, dtype=np.float32) / self.sample_rate
        yield {"tts_speech": 0.18 * np.sin(2.0 * np.pi * 190.0 * t)}
        yield {"tts_speech": 0.18 * np.sin(2.0 * np.pi * 220.0 * t)}

    def inference_zero_shot(self, tts_text: str, prompt_text: str, prompt_wav: str, **kwargs: Any):
        self.calls.append(("zero_shot", (tts_text, prompt_text, prompt_wav), kwargs))
        n = int(0.75 * self.sample_rate)
        t = np.arange(n, dtype=np.float32) / self.sample_rate
        yield {"tts_speech": 0.18 * np.sin(2.0 * np.pi * 175.0 * t)}


class _FakeChatterboxModel:
    def __init__(self, sr: int = 24000) -> None:
        self.sr = sr
        self.t3 = _FakeCudaModule()
        self.s3gen = _FakeCudaModule()
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def generate(self, text: str, **kwargs: Any) -> np.ndarray:
        self.calls.append((text, kwargs))
        n = int(0.7 * self.sr)
        t = np.arange(n, dtype=np.float32) / self.sr
        return (0.2 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)


def test_base_tts_adapter_conformance_all_adapters() -> None:
    adapters: list[BaseTTSAdapter] = [
        Qwen3TTSAdapter(),
        CosyVoice3Adapter(),
        ChatterboxTTSAdapter(),
        MockTTSAdapter(),
    ]
    for adapter in adapters:
        assert isinstance(adapter, BaseTTSAdapter)
        assert adapter.is_loaded is False
        assert adapter.spec.category == "tts"

        caps = adapter.capabilities()
        assert isinstance(caps, dict)
        assert "engine" in caps
        assert "limitations" in caps

        profile = adapter.map_emotion_instruction("angry", 0.85, "shouting")
        assert set(profile.keys()) >= {
            "prompt_instruct",
            "style_params",
            "supported",
            "limitation_note",
        }
        assert set(profile["style_params"].keys()) == {
            "pitch_shift",
            "rate_scale",
            "energy_scale",
            "exaggeration",
            "cfg_weight",
        }

        with pytest.raises(RuntimeError):
            adapter.synthesize(TTSRequest(text="Halo"), Path("unused.wav"))


def test_all_12_emotions_x_9_deliveries_and_honest_limitations() -> None:
    assert len(CANONICAL_EMOTIONS) == 12
    assert len(CANONICAL_DELIVERIES) == 9

    for emotion in CANONICAL_EMOTIONS:
        for delivery in CANONICAL_DELIVERIES:
            q_base = map_emotion_to_tts_profile(
                "qwen3", emotion, 0.75, delivery, language="id", model_id="Qwen/Qwen3-TTS-12Hz-0.6B-Base"
            )
            q_custom = map_emotion_to_tts_profile(
                "qwen3", emotion, 0.75, delivery, language="id", model_id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
            )
            c_prof = map_emotion_to_tts_profile("cosyvoice3", emotion, 0.75, delivery, language="id")
            cb_prof = map_emotion_to_tts_profile("chatterbox", emotion, 0.75, delivery, language="id")
            m_prof = map_emotion_to_tts_profile("mock", emotion, 0.75, delivery, language="id")

            # CosyVoice 3 must always include <|endofprompt|>
            assert "<|endofprompt|>" in c_prof["prompt_instruct"]
            assert c_prof["limitation_note"] and "id" in c_prof["limitation_note"]

            # Qwen3 Base vs CustomVoice honest reporting
            assert q_base["prompt_instruct"] == ""
            assert q_base["limitation_note"] and "id" in q_base["limitation_note"]
            assert emotion in q_custom["prompt_instruct"]
            if emotion != "neutral" or delivery != "normal speech":
                assert q_base["supported"] is False
                assert "Base" in (q_base["limitation_note"] or "")

            # Chatterbox honest reporting for Indonesian -> Malay fallback & missing fine-grained delivery
            assert cb_prof["limitation_note"] and "Malay" in cb_prof["limitation_note"]
            if delivery != "normal speech":
                assert cb_prof["supported"] is False

            # Mock supports every combination
            assert m_prof["supported"] is True

    # Native language on CustomVoice neutral/happy should have no Indonesian warning
    native_zh = map_emotion_to_tts_profile(
        "qwen3", "happy", 0.8, "normal speech", language="zh", model_id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    )
    assert native_zh["supported"] is True
    assert native_zh["limitation_note"] is None


def test_select_best_voice_reference_filters_missing_short_noisy(tmp_path: Path) -> None:
    good_wav = _write_tone_wav(tmp_path / "good_7s.wav", duration_sec=7.5)
    sep_wav = _write_tone_wav(tmp_path / "sep_8s.wav", duration_sec=8.0)
    short_wav = _write_tone_wav(tmp_path / "short_03s.wav", duration_sec=0.3)
    noisy_wav = _write_tone_wav(tmp_path / "noisy.wav", duration_sec=6.5)
    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")

    refs = [
        {"id": "missing", "audio_path": str(tmp_path / "does_not_exist.wav"), "quality_score": 0.99, "duration_sec": 8.0},
        {"id": "empty", "audio_path": str(empty_wav), "quality_score": 0.99, "duration_sec": 8.0},
        {"id": "too_short", "audio_path": str(short_wav), "quality_score": 0.95, "duration_sec": 0.3, "snr_db": 25.0},
        {"id": "noisy_neg_snr", "audio_path": str(noisy_wav), "quality_score": 0.95, "duration_sec": 6.5, "snr_db": -2.0},
        {"id": "overlap", "audio_path": str(sep_wav), "quality_score": 0.99, "duration_sec": 8.0, "is_overlap": True},
        {
            "id": "good_orig",
            "audio_path": str(good_wav),
            "source_type": "original",
            "quality_score": 0.88,
            "duration_sec": 7.5,
            "snr_db": 22.0,
            "emotion": "sad",
        },
        {
            "id": "good_sep",
            "audio_path": str(sep_wav),
            "source_type": "separated",
            "quality_score": 0.85,
            "duration_sec": 8.0,
            "snr_db": 20.0,
            "emotion": "neutral",
        },
    ]

    best = select_best_voice_reference(refs, target_emotion="sad", preferred_source_type="original")
    assert best is not None
    assert best["id"] == "good_orig"


def test_resolve_character_voice_binding_persists_across_segments(tmp_path: Path) -> None:
    db = Database(tmp_path / "pipe.db")
    char = db.create_character(display_name="Lin Wan", language="zh")
    ref1 = _write_tone_wav(tmp_path / "lin_ref1.wav", duration_sec=7.0)
    ref2 = _write_tone_wav(tmp_path / "lin_ref2.wav", duration_sec=2.0)

    # Add missing/low-quality ref and valid high-quality ref
    db.add_character_reference(
        character_id=char["id"],
        audio_path=str(tmp_path / "gone.wav"),
        duration_sec=8.0,
        snr_db=30.0,
        quality_score=0.99,
    )
    r_best = db.add_character_reference(
        character_id=char["id"],
        audio_path=str(ref1),
        source_type="original",
        duration_sec=7.0,
        snr_db=24.0,
        quality_score=0.91,
        transcript="你好，我在这里。",
    )
    db.add_character_reference(
        character_id=char["id"],
        audio_path=str(ref2),
        source_type="separated",
        duration_sec=2.0,
        snr_db=10.0,
        quality_score=0.45,
        transcript="短片段",
    )

    first = resolve_character_voice_binding(
        db,
        character_id=char["id"],
        speaker_id="SPEAKER_00",
        tts_model="qwen3-tts-0.6b",
        language="id",
    )
    assert first["reference_audio_path"] == str(ref1)
    assert first["reference_id"] == r_best["id"]
    assert first["reference_text"] == "你好，我在这里。"
    assert first["persisted"] is True
    assert first["source"] == "character_reference"

    # Second segment resolves straight from persisted voice_profile
    second = resolve_character_voice_binding(
        db,
        character_id=char["id"],
        speaker_id="SPEAKER_00",
        tts_model="qwen3-tts-0.6b",
        language="id",
    )
    assert second["reference_audio_path"] == str(ref1)
    assert second["source"] == "voice_profile"
    assert second["voice_profile_id"] == first["voice_profile_id"]


def test_oom_recovery_and_strict_unload() -> None:
    # 1. Raises GPUOutOfMemoryError when allow_cpu_fallback=False and calls force_release_cuda_memory
    with patch("app.adapters.tts_common.force_release_cuda_memory") as mock_purge:
        def _boom() -> None:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1024 MiB")

        with pytest.raises(GPUOutOfMemoryError):
            run_with_oom_recovery(_boom, device_index=0, allow_cpu_fallback=False)
        mock_purge.assert_called_once_with(0)

    # 2. Falls back cleanly when allow_cpu_fallback=True
    with patch("app.adapters.tts_common.force_release_cuda_memory") as mock_purge:
        res = run_with_oom_recovery(
            lambda: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
            device_index=1,
            cpu_fallback_fn=lambda: "cpu_ok",
            allow_cpu_fallback=True,
        )
        assert res == "cpu_ok"
        mock_purge.assert_called_once_with(1)

    # 3. Missing package raises clear ModelLoadError mentioning pip install --no-deps qwen-tts
    real_import = __import__

    def _block_qwen_tts(name: str, *args: Any, **kwargs: Any):
        if name == "qwen_tts":
            raise ImportError("No module named 'qwen_tts'")
        return real_import(name, *args, **kwargs)

    qwen_adapter = Qwen3TTSAdapter()
    with patch("builtins.__import__", side_effect=_block_qwen_tts):
        with pytest.raises(ModelLoadError) as exc_info:
            qwen_adapter.load("cuda:0")
        assert "pip install --no-deps qwen-tts" in str(exc_info.value)


def test_mocked_qwen3_tts_base_and_customvoice_end_to_end(tmp_path: Path) -> None:
    ref_wav = _write_tone_wav(tmp_path / "ref.wav", duration_sec=6.0)

    # Base model with OOM recovery -> CPU fallback
    fake_base = _FakeQwen3Model(oom_first=True, sr=24000)
    adapter_base = Qwen3TTSAdapter(default_qwen3_tts_spec("Qwen/Qwen3-TTS-12Hz-0.6B-Base"))
    adapter_base.load("cuda:0", {"mock_model": fake_base, "allow_cpu_fallback": True})
    assert adapter_base.is_loaded is True

    out_base = tmp_path / "qwen3_base_out.wav"
    res_base = adapter_base.synthesize(
        TTSRequest(
            text="Jangan berani-berani menyentuhku lagi!",
            language="id",
            character_id="char_01",
            speaker_id="SPEAKER_01",
            reference_audio_path=str(ref_wav),
            reference_text="别碰我！",
            emotion="angry",
            intensity=0.9,
            delivery="shouting",
        ),
        out_base,
    )
    assert isinstance(res_base, TTSResult)
    assert out_base.is_file()
    data, sr = sf.read(str(out_base), dtype="float32")
    assert sr == 24000
    assert len(data) > 0
    assert abs(res_base.duration_sec - (len(data) / sr)) < 1e-3
    assert res_base.rtf is not None and res_base.rtf >= 0.0
    assert any("cross-lingual" in msg.lower() for msg in res_base.limitations)
    assert any("base" in msg.lower() for msg in res_base.limitations)
    assert "cpu" in fake_base.model.to_calls

    with patch("app.adapters.tts_qwen3.force_release_cuda_memory") as mock_release:
        adapter_base.unload()
        mock_release.assert_called_once()
    assert adapter_base.is_loaded is False
    assert adapter_base._model is None

    # CustomVoice model
    fake_cv = _FakeQwen3Model(oom_first=False, sr=24000)
    adapter_cv = Qwen3TTSAdapter(default_qwen3_tts_spec("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"))
    adapter_cv.load("cuda:0", {"mock_model": fake_cv})
    out_cv = tmp_path / "qwen3_cv_out.wav"
    res_cv = adapter_cv.synthesize(
        TTSRequest(
            text="你好，很高兴见到你。",
            language="zh",
            emotion="happy",
            intensity=0.8,
            delivery="normal speech",
        ),
        out_cv,
    )
    assert out_cv.is_file()
    assert res_cv.limitations == []
    assert fake_cv.calls[0][0] == "custom_voice"
    assert "happy" in fake_cv.calls[0][1]["instruct"]
    adapter_cv.unload()


def test_mocked_cosyvoice3_and_chatterbox_end_to_end(tmp_path: Path) -> None:
    ref_wav = _write_tone_wav(tmp_path / "ref_cv3.wav", duration_sec=6.5)

    # CosyVoice 3 instruct2
    fake_cv3 = _FakeCosyVoice3Model(sample_rate=24000)
    cv3 = CosyVoice3Adapter()
    cv3.load("cuda:0", {"mock_model": fake_cv3, "precision": "float16"})
    out_cv3 = tmp_path / "cosyvoice3_out.wav"
    res_cv3 = cv3.synthesize(
        TTSRequest(
            text="Aku benar-benar tidak menyangka kamu berbohong.",
            language="id",
            reference_audio_path=str(ref_wav),
            emotion="hurt",
            intensity=0.85,
            delivery="trembling",
        ),
        out_cv3,
    )
    assert out_cv3.is_file()
    data, sr = sf.read(str(out_cv3), dtype="float32")
    assert sr == 24000
    assert round(len(data) / sr, 4) == res_cv3.duration_sec
    assert res_cv3.rtf is not None
    assert fake_cv3.calls[0][0] == "instruct2"
    assert "<|endofprompt|>" in fake_cv3.calls[0][1][1]
    assert any("cross-lingual" in msg.lower() for msg in res_cv3.limitations)

    with patch("app.adapters.tts_cosyvoice.force_release_cuda_memory") as mock_release:
        cv3.unload()
        mock_release.assert_called_once()
    assert cv3.is_loaded is False
    assert cv3._model is None
    assert "cpu" in fake_cv3.model.llm.to_calls
    assert "cpu" in fake_cv3.model.flow.to_calls
    assert "cpu" in fake_cv3.model.hift.to_calls

    # Chatterbox Multilingual (maps id -> ms with honest limitation)
    fake_cb = _FakeChatterboxModel(sr=24000)
    cb = ChatterboxTTSAdapter()
    cb.load("cuda:0", {"mock_model": fake_cb})
    out_cb = tmp_path / "chatterbox_out.wav"
    res_cb = cb.synthesize(
        TTSRequest(
            text="Maafkan aku, aku tidak sengaja.",
            language="id",
            reference_audio_path=str(ref_wav),
            emotion="sad",
            intensity=0.7,
            delivery="soft speech",
        ),
        out_cb,
    )
    assert out_cb.is_file()
    assert res_cb.metadata["language_id"] == "ms"
    assert fake_cb.calls[0][1]["language_id"] == "ms"
    assert any("malay" in msg.lower() for msg in res_cb.limitations)
    cb.unload()
    assert cb.is_loaded is False
    assert cb._model is None


def test_mock_tts_adapter_all_emotions_deliveries_and_proportional_duration(tmp_path: Path) -> None:
    adapter = MockTTSAdapter()
    adapter.load("cpu")
    assert adapter.is_loaded is True

    short_res = adapter.synthesize(
        TTSRequest(text="Halo.", language="id", character_id="char_a", emotion="neutral", delivery="normal speech"),
        tmp_path / "short.wav",
    )
    long_res = adapter.synthesize(
        TTSRequest(
            text="Kenapa kamu baru pulang sekarang setelah aku menunggu berjam-jam di tengah hujan deras?",
            language="id",
            character_id="char_a",
            emotion="angry",
            intensity=0.9,
            delivery="shouting",
        ),
        tmp_path / "long.wav",
    )
    assert long_res.duration_sec > short_res.duration_sec * 2.0
    assert long_res.rtf is not None

    # Determinism check
    det1 = adapter.synthesize(
        TTSRequest(text="Aku takut.", character_id="char_b", emotion="fearful", intensity=0.8, delivery="whisper"),
        tmp_path / "det1.wav",
    )
    det2 = adapter.synthesize(
        TTSRequest(text="Aku takut.", character_id="char_b", emotion="fearful", intensity=0.8, delivery="whisper"),
        tmp_path / "det2.wav",
    )
    a1, sr1 = sf.read(str(det1.audio_path), dtype="float32")
    a2, sr2 = sf.read(str(det2.audio_path), dtype="float32")
    assert sr1 == sr2 == 24000
    assert np.allclose(a1, a2)

    # Smoke-test every emotion x delivery produces valid non-silent WAV
    for idx, emotion in enumerate(CANONICAL_EMOTIONS):
        delivery = CANONICAL_DELIVERIES[idx % len(CANONICAL_DELIVERIES)]
        out = tmp_path / f"combo_{emotion}.wav"
        res = adapter.synthesize(
            TTSRequest(
                text="Jangan pergi dulu, dengarkan penjelasanku.",
                language="id",
                character_id="char_c",
                emotion=emotion,
                intensity=0.75,
                delivery=delivery,
            ),
            out,
        )
        wav, sr = sf.read(str(out), dtype="float32")
        assert sr == 24000
        assert res.duration_sec > 0.3
        assert float(np.sqrt(np.mean(wav ** 2))) > 1e-4

    adapter.unload()
    assert adapter.is_loaded is False
