"""Chatterbox TTS Adapter (`ResembleAI/chatterbox`) and Deterministic `MockTTSAdapter`.

- `ChatterboxTTSAdapter`: lazy-loads `ChatterboxMultilingualTTS` (or `ChatterboxTTS`),
  maps emotion + intensity to `exaggeration` & `cfg_weight`, and explicitly reports
  Indonesian (`id`) -> Malay (`ms`) fallback and lack of fine-grained delivery instruct.
- `MockTTSAdapter`: zero-dependency deterministic formant speech-like waveform generator
  supporting all 12 emotions x 9 deliveries for integration & benchmark pipeline testing.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.adapters.base import BaseTTSAdapter, TTSRequest, TTSResult
from app.adapters.tts_common import (
    CHATTERBOX_MULTILINGUAL_LANGUAGES,
    coerce_audio_array,
    compute_rtf,
    map_emotion_to_tts_profile,
    parse_cuda_device_index,
    run_with_oom_recovery,
    save_wav_atomic,
)
from app.core.exceptions import ModelLoadError
from app.core.model_manager import ModelSpec, force_release_cuda_memory

logger = logging.getLogger(__name__)

CHATTERBOX_MODEL_ID = "ResembleAI/chatterbox"


def default_chatterbox_spec(model_id: str = CHATTERBOX_MODEL_ID) -> ModelSpec:
    return ModelSpec(
        key="chatterbox-multilingual",
        display_name="Chatterbox Multilingual TTS",
        category="tts",
        model_id=model_id,
        estimated_vram_mb=3500,
        requires_gpu=True,
        default_precision="float16",
        description="ResembleAI Chatterbox zero-shot TTS with exaggeration & cfg_weight expressiveness control.",
        phase=5,
        role="optional",
    )


def default_mock_tts_spec() -> ModelSpec:
    return ModelSpec(
        key="mock-tts",
        display_name="Mock Formant TTS (CPU)",
        category="tts",
        model_id="pipe/mock-tts-formant",
        estimated_vram_mb=0,
        requires_gpu=False,
        default_precision="float32",
        description="Zero-dependency deterministic formant synthesizer for pipeline & benchmark tests.",
        phase=5,
        role="mock",
    )


class ChatterboxTTSAdapter(BaseTTSAdapter):
    """Pluggable adapter for ResembleAI Chatterbox (`ChatterboxMultilingualTTS`)."""

    def __init__(
        self,
        spec: ModelSpec | None = None,
        *,
        model_override: Any | None = None,
        allow_cpu_fallback: bool = False,
    ):
        super().__init__(spec or default_chatterbox_spec())
        self._model: Any = None
        self._model_override: Any | None = model_override
        self._device: str | None = None
        self._device_index: int = 0
        self._is_multilingual: bool = True
        self._allow_cpu_fallback: bool = allow_cpu_fallback

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self._device_index = parse_cuda_device_index(device, int(cfg.get("device_index", 0)))
        self._allow_cpu_fallback = bool(cfg.get("allow_cpu_fallback", self._allow_cpu_fallback))
        self._is_multilingual = bool(cfg.get("multilingual", True))

        mock_model = cfg.get("mock_model") or self._model_override
        if mock_model is not None:
            self._model = mock_model
            self._device = device
            self._is_loaded = True
            return

        cls: Any = None
        if self._is_multilingual:
            try:
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS

                cls = ChatterboxMultilingualTTS
            except ImportError:
                cls = None
        if cls is None:
            try:
                from chatterbox.tts import ChatterboxTTS

                cls = ChatterboxTTS
                self._is_multilingual = False
            except ImportError as exc:
                raise ModelLoadError(
                    "Package 'chatterbox-tts' is not installed. Run: pip install --no-deps chatterbox-tts"
                ) from exc

        local_dir = cfg.get("local_dir")
        logger.info("Loading Chatterbox TTS (%s) on %s", cls.__name__, device)

        def _load_target(target_device: str) -> Any:
            if local_dir and hasattr(cls, "from_local"):
                return cls.from_local(local_dir, device=target_device)
            return cls.from_pretrained(device=target_device)

        try:
            self._model = run_with_oom_recovery(
                lambda: _load_target(device),
                device_index=self._device_index,
                allow_cpu_fallback=self._allow_cpu_fallback,
                cpu_fallback_fn=lambda: _load_target("cpu"),
            )
        except ModelLoadError:
            raise
        except Exception as exc:
            self.unload()
            raise ModelLoadError(f"Failed to load Chatterbox TTS: {exc}") from exc

        self._device = device
        self._is_loaded = True

    def map_emotion_instruction(
        self,
        emotion: str,
        intensity: float,
        delivery: str,
    ) -> dict[str, Any]:
        return map_emotion_to_tts_profile("chatterbox", emotion, intensity, delivery)

    def _resolve_language_id(self, language: str | None) -> tuple[str, list[str]]:
        lang = (language or "id").strip().lower()
        notes: list[str] = []
        if lang == "id":
            notes.append(
                "Indonesian ('id') is not natively supported by Chatterbox; mapped to Malay ('ms') fallback."
            )
            return "ms", notes
        if lang in CHATTERBOX_MULTILINGUAL_LANGUAGES:
            return lang, notes
        notes.append(f"Language '{lang}' is outside Chatterbox's 23 supported languages; falling back to 'en'.")
        return "en", notes

    def _run_model_inference(
        self,
        request: TTSRequest,
        *,
        lang_id: str,
        profile: dict[str, Any],
    ) -> Any:
        assert self._model is not None
        style = profile["style_params"]
        kwargs: dict[str, Any] = {
            "exaggeration": float(style["exaggeration"]),
            "cfg_weight": float(style["cfg_weight"]),
        }
        if request.reference_audio_path:
            kwargs["audio_prompt_path"] = request.reference_audio_path
        if self._is_multilingual:
            kwargs["language_id"] = str(request.extra.get("chatterbox_language_id") or lang_id)
        return self._model.generate(request.text, **kwargs)

    def _move_to_cpu(self) -> None:
        if self._model is None:
            return
        for attr in ("t3", "s3gen", "ve", "conds"):
            sub = getattr(self._model, attr, None)
            if sub is not None and hasattr(sub, "to"):
                sub.to("cpu")
        if hasattr(self._model, "to"):
            self._model.to("cpu")
        self._device = "cpu"

    def synthesize(
        self,
        request: TTSRequest,
        output_path: Path,
    ) -> TTSResult:
        if not self._is_loaded or self._model is None:
            raise RuntimeError("ChatterboxTTSAdapter is not loaded.")
        if not request.text or not request.text.strip():
            raise ValueError("TTSRequest.text must be non-empty.")

        profile = map_emotion_to_tts_profile(
            "chatterbox",
            request.emotion,
            request.intensity,
            request.delivery,
            language=request.language,
        )
        lang_id, lang_notes = self._resolve_language_id(request.language)
        limitations = list(dict.fromkeys([*profile.get("limitations", []), *lang_notes]))
        allow_fallback = bool(request.extra.get("allow_cpu_fallback", self._allow_cpu_fallback))
        t0 = time.perf_counter()

        def _gpu_call() -> Any:
            try:
                import torch

                with torch.inference_mode():
                    return self._run_model_inference(request, lang_id=lang_id, profile=profile)
            except ImportError:
                return self._run_model_inference(request, lang_id=lang_id, profile=profile)

        def _cpu_fallback() -> Any:
            self._move_to_cpu()
            return self._run_model_inference(request, lang_id=lang_id, profile=profile)

        wav = run_with_oom_recovery(
            _gpu_call,
            device_index=self._device_index,
            cpu_fallback_fn=_cpu_fallback,
            allow_cpu_fallback=allow_fallback,
        )
        sr = int(getattr(self._model, "sr", getattr(self._model, "sample_rate", 24000)))
        samples = coerce_audio_array(wav)
        duration_sec = save_wav_atomic(output_path, samples, sr)
        elapsed_sec = time.perf_counter() - t0

        return TTSResult(
            audio_path=Path(output_path),
            sample_rate=sr,
            duration_sec=round(duration_sec, 4),
            rtf=compute_rtf(elapsed_sec, duration_sec),
            limitations=limitations,
            metadata={
                "engine": "chatterbox",
                "model_id": self.spec.model_id,
                "device": self._device,
                "language_id": lang_id,
                "emotion_profile": profile,
                "character_id": request.character_id,
                "speaker_id": request.speaker_id,
                "reference_audio_path": request.reference_audio_path,
            },
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "engine": "chatterbox",
            "model_id": self.spec.model_id,
            "supported_models": [CHATTERBOX_MODEL_ID],
            "native_languages": list(CHATTERBOX_MULTILINGUAL_LANGUAGES),
            "cross_lingual_languages": ["id"],
            "voice_cloning": True,
            "emotion_controls": ["exaggeration", "cfg_weight"],
            "text_instruct": False,
            "limitations": [
                "Indonesian ('id') is not natively listed; falls back to Malay ('ms') / cross-lingual phonetics.",
                "Chatterbox controls expressiveness only via scalar `exaggeration` and `cfg_weight`, not fine-grained "
                "delivery prompts (whisper, trembling, laughing, etc.).",
            ],
        }

    def unload(self) -> None:
        if self._model is not None:
            try:
                for attr in ("t3", "s3gen", "ve", "conds"):
                    sub = getattr(self._model, attr, None)
                    if sub is not None and hasattr(sub, "to"):
                        sub.to("cpu")
                if hasattr(self._model, "to"):
                    self._model.to("cpu")
            except Exception as exc:
                logger.warning("Chatterbox unload warning: %s", exc)
            self._model = None
        self._device = None
        self._is_loaded = False
        force_release_cuda_memory(self._device_index)


class MockTTSAdapter(BaseTTSAdapter):
    """Deterministic zero-dependency formant TTS synthesizer for integration and benchmark tests."""

    def __init__(
        self,
        spec: ModelSpec | None = None,
        *,
        sample_rate: int = 24000,
    ):
        super().__init__(spec or default_mock_tts_spec())
        self.sample_rate = int(sample_rate)
        self._device: str | None = None

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        if "sample_rate" in cfg:
            self.sample_rate = int(cfg["sample_rate"])
        self._device = device or "cpu"
        self._is_loaded = True

    def map_emotion_instruction(
        self,
        emotion: str,
        intensity: float,
        delivery: str,
    ) -> dict[str, Any]:
        return map_emotion_to_tts_profile("mock", emotion, intensity, delivery)

    def _synthesize_formant_waveform(
        self,
        request: TTSRequest,
        profile: dict[str, Any],
    ) -> np.ndarray:
        text = request.text.strip()
        style = profile["style_params"]
        dl = profile["delivery"]
        em = profile["emotion"]

        # Deterministic speaker pitch baseline from character_id / speaker_id / text hash
        identity = request.character_id or request.speaker_id or "default"
        id_digest = int.from_bytes(hashlib.sha256(identity.encode("utf-8")).digest()[:4], "big")
        base_f0 = 135.0 + float(id_digest % 95)  # 135..229 Hz

        text_digest = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
        rng = np.random.default_rng(text_digest ^ id_digest)

        pitch_mult = 2.0 ** (float(style["pitch_shift"]) / 12.0)
        f0_center = float(np.clip(base_f0 * pitch_mult, 85.0, 420.0))

        # Proportional speech duration (~13 chars/sec baseline adjusted by speed & emotion rate)
        eff_rate = max(0.5, float(request.speed) * float(style["rate_scale"]))
        char_units = max(3, len(text))
        duration_sec = float(np.clip((char_units / 13.0) / eff_rate, 0.35, 25.0))
        n_samples = int(round(duration_sec * self.sample_rate))
        t = np.arange(n_samples, dtype=np.float64) / float(self.sample_rate)

        # Prosodic F0 contour
        if em in ("sad", "crying", "hurt"):
            contour = np.linspace(1.04, 0.90, n_samples)
        elif em in ("surprised", "excited"):
            contour = np.linspace(0.95, 1.12, n_samples)
        else:
            contour = 1.0 + 0.04 * np.sin(2.0 * np.pi * 1.6 * t)

        if dl == "trembling":
            contour = contour * (1.0 + 0.03 * np.sin(2.0 * np.pi * 6.0 * t))

        f0_inst = f0_center * contour
        phase = 2.0 * np.pi * np.cumsum(f0_inst) / float(self.sample_rate)

        # Speech-like multi-formant harmonic synthesis (F0 + F1/F2 vowel-like resonances)
        voiced = (
            0.55 * np.sin(phase)
            + 0.28 * np.sin(2.0 * phase + 0.3)
            + 0.14 * np.sin(3.0 * phase + 0.7)
            + 0.08 * np.sin(2.0 * np.pi * 520.0 * t)
            + 0.05 * np.sin(2.0 * np.pi * 1480.0 * t)
        )

        # Syllable cadence envelope (~4.2 Hz scaled by speech rate)
        syllable_hz = 4.2 * eff_rate
        syllable_env = 0.30 + 0.70 * np.maximum(0.0, np.sin(np.pi * syllable_hz * t)) ** 0.7

        # Delivery-specific envelope/noise shaping
        noise = rng.normal(0.0, 1.0, n_samples)
        if dl == "whisper":
            voiced *= 0.12
            sig = voiced + 0.18 * noise
        elif dl == "breathless":
            sig = 0.85 * voiced + 0.09 * noise * (0.5 + 0.5 * np.sin(2.0 * np.pi * 2.5 * t))
        elif dl == "laughing":
            chuckle = np.maximum(0.15, np.sin(2.0 * np.pi * 4.8 * t))
            sig = voiced * chuckle + 0.03 * noise
        elif dl == "crying":
            sob = 0.45 + 0.55 * np.abs(np.sin(2.0 * np.pi * 2.8 * t))
            sig = voiced * sob + 0.04 * noise
        elif dl == "hesitant":
            pause_gate = np.where((np.sin(2.0 * np.pi * 1.4 * t) > -0.55), 1.0, 0.05)
            sig = voiced * pause_gate
        elif dl == "trembling":
            trem = 1.0 + 0.28 * np.sin(2.0 * np.pi * 6.0 * t)
            sig = voiced * trem
        else:
            sig = voiced

        # Smooth fade-in / fade-out at utterance edges
        fade_len = min(n_samples // 8, int(0.025 * self.sample_rate))
        if fade_len > 1:
            syllable_env[:fade_len] *= np.linspace(0.0, 1.0, fade_len)
            syllable_env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

        amp = float(np.clip(0.22 * float(style["energy_scale"]), 0.04, 0.65))
        out = (sig * syllable_env * amp).astype(np.float32)
        return np.clip(out, -0.98, 0.98)

    def synthesize(
        self,
        request: TTSRequest,
        output_path: Path,
    ) -> TTSResult:
        if not self._is_loaded:
            raise RuntimeError("MockTTSAdapter is not loaded.")
        if not request.text or not request.text.strip():
            raise ValueError("TTSRequest.text must be non-empty.")

        t0 = time.perf_counter()
        profile = map_emotion_to_tts_profile(
            "mock",
            request.emotion,
            request.intensity,
            request.delivery,
            language=request.language,
        )
        samples = self._synthesize_formant_waveform(request, profile)
        duration_sec = save_wav_atomic(output_path, samples, self.sample_rate)
        elapsed_sec = time.perf_counter() - t0

        return TTSResult(
            audio_path=Path(output_path),
            sample_rate=self.sample_rate,
            duration_sec=round(duration_sec, 4),
            rtf=compute_rtf(elapsed_sec, duration_sec),
            limitations=list(profile.get("limitations", [])),
            metadata={
                "engine": "mock",
                "model_id": self.spec.model_id,
                "device": self._device,
                "emotion_profile": profile,
                "character_id": request.character_id,
                "speaker_id": request.speaker_id,
                "reference_audio_path": request.reference_audio_path,
            },
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "engine": "mock",
            "model_id": self.spec.model_id,
            "supported_models": [self.spec.model_id],
            "native_languages": ["id", "zh", "en", "ms"],
            "voice_cloning": False,
            "deterministic_speaker_pitch": True,
            "emotion_instruct": True,
            "limitations": [
                "Synthetic formant DSP waveform generator for offline pipeline/benchmark testing (no neural speech).",
            ],
        }

    def unload(self) -> None:
        self._device = None
        self._is_loaded = False
