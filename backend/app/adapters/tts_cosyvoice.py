"""CosyVoice 3 Adapter (`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`).

Supports zero-shot voice cloning and `inference_instruct2` conditioning using the
official `<|endofprompt|>` prompt marker, with lazy `cosyvoice` runtime import,
deterministic VRAM cleanup, CUDA OOM recovery, and honest capability reporting.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.adapters.base import BaseTTSAdapter, TTSRequest, TTSResult
from app.adapters.tts_common import (
    COSYVOICE3_NATIVE_LANGUAGES,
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

COSYVOICE3_MODEL_ID = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"


def default_cosyvoice3_spec(model_id: str = COSYVOICE3_MODEL_ID) -> ModelSpec:
    return ModelSpec(
        key="cosyvoice3-0.5b",
        display_name="Fun-CosyVoice3-0.5B",
        category="tts",
        model_id=model_id,
        estimated_vram_mb=3000,
        requires_gpu=True,
        default_precision="float16",
        description="FunAudioLLM CosyVoice 3 0.5B zero-shot & instruct2 expressive TTS.",
        phase=5,
        role="secondary",
    )


class CosyVoice3Adapter(BaseTTSAdapter):
    """Pluggable adapter for FunAudioLLM/Fun-CosyVoice3-0.5B-2512."""

    def __init__(
        self,
        spec: ModelSpec | None = None,
        *,
        model_override: Any | None = None,
        allow_cpu_fallback: bool = False,
    ):
        super().__init__(spec or default_cosyvoice3_spec())
        self._model: Any = None
        self._model_override: Any | None = model_override
        self._device: str | None = None
        self._device_index: int = 0
        self._loaded_model_id: str = self.spec.model_id
        self._fp16: bool = True
        self._allow_cpu_fallback: bool = allow_cpu_fallback

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        model_id = str(cfg.get("model_dir") or cfg.get("model_id") or self.spec.model_id)
        precision = str(cfg.get("precision", self.spec.default_precision)).lower()
        self._fp16 = bool(
            cfg.get("fp16", precision in ("float16", "fp16", "bfloat16", "bf16") and not device.startswith("cpu"))
        )
        self._device_index = parse_cuda_device_index(device, int(cfg.get("device_index", 0)))
        self._allow_cpu_fallback = bool(cfg.get("allow_cpu_fallback", self._allow_cpu_fallback))

        mock_model = cfg.get("mock_model") or self._model_override
        if mock_model is not None:
            self._model = mock_model
            self._device = device
            self._loaded_model_id = model_id
            self._is_loaded = True
            return

        try:
            from cosyvoice.cli.cosyvoice import AutoModel as CosyVoiceAutoModel
        except ImportError:
            try:
                from cosyvoice.cli.cosyvoice import CosyVoice3 as CosyVoiceAutoModel  # type: ignore[no-redef]
            except ImportError as exc:
                raise ModelLoadError(
                    "Package 'cosyvoice' is not installed. Clone FunAudioLLM/CosyVoice and install its runtime dependencies."
                ) from exc

        model_dir = model_id
        if not Path(model_dir).exists() and cfg.get("auto_download", False):
            try:
                from modelscope import snapshot_download

                model_dir = snapshot_download(model_id)
            except Exception as exc:
                raise ModelLoadError(f"Failed to download CosyVoice 3 '{model_id}': {exc}") from exc

        logger.info("Loading CosyVoice 3 '%s' on %s (fp16=%s)", model_dir, device, self._fp16)

        def _load_model(fp16_flag: bool) -> Any:
            return CosyVoiceAutoModel(model_dir=model_dir, fp16=fp16_flag)

        try:
            self._model = run_with_oom_recovery(
                lambda: _load_model(self._fp16),
                device_index=self._device_index,
                allow_cpu_fallback=self._allow_cpu_fallback,
                cpu_fallback_fn=lambda: _load_model(False),
            )
        except ModelLoadError:
            raise
        except Exception as exc:
            self.unload()
            raise ModelLoadError(f"Failed to load CosyVoice 3 '{model_id}': {exc}") from exc

        self._device = device
        self._loaded_model_id = model_id
        self._is_loaded = True

    def map_emotion_instruction(
        self,
        emotion: str,
        intensity: float,
        delivery: str,
    ) -> dict[str, Any]:
        return map_emotion_to_tts_profile("cosyvoice3", emotion, intensity, delivery)

    def _collect_chunks(self, gen_or_out: Any) -> np.ndarray:
        if isinstance(gen_or_out, dict) and "tts_speech" in gen_or_out:
            return coerce_audio_array(gen_or_out["tts_speech"])
        if hasattr(gen_or_out, "detach") or isinstance(gen_or_out, np.ndarray):
            return coerce_audio_array(gen_or_out)

        chunks: list[np.ndarray] = []
        for item in gen_or_out:
            speech = item["tts_speech"] if isinstance(item, dict) else item
            arr = coerce_audio_array(speech)
            if arr.size > 0:
                chunks.append(arr)
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)

    def _run_model_inference(
        self,
        request: TTSRequest,
        *,
        profile: dict[str, Any],
    ) -> np.ndarray:
        assert self._model is not None
        if not request.reference_audio_path:
            raise ValueError("CosyVoice3Adapter requires `reference_audio_path` for zero-shot / instruct2 synthesis.")

        speed = float(request.speed) * float(profile["style_params"]["rate_scale"])
        speed = float(max(0.6, min(1.5, speed)))
        use_instruct = (
            hasattr(self._model, "inference_instruct2")
            and (profile["emotion"] != "neutral" or profile["delivery"] != "normal speech" or not request.reference_text)
        )

        if use_instruct:
            instruct_text = profile["prompt_instruct"]
            if "<|endofprompt|>" not in instruct_text:
                instruct_text = f"You are a helpful assistant. {instruct_text}<|endofprompt|>"
            gen = self._model.inference_instruct2(
                request.text,
                instruct_text,
                request.reference_audio_path,
                stream=False,
                speed=speed,
            )
            return self._collect_chunks(gen)

        if hasattr(self._model, "inference_zero_shot"):
            ref_txt = (request.reference_text or "").strip()
            prompt_text = (
                ref_txt if "<|endofprompt|>" in ref_txt else f"You are a helpful assistant.<|endofprompt|>{ref_txt}"
            )
            gen = self._model.inference_zero_shot(
                request.text,
                prompt_text,
                request.reference_audio_path,
                stream=False,
                speed=speed,
            )
            return self._collect_chunks(gen)

        if hasattr(self._model, "inference_cross_lingual"):
            gen = self._model.inference_cross_lingual(
                f"You are a helpful assistant.<|endofprompt|>{request.text}",
                request.reference_audio_path,
                stream=False,
                speed=speed,
            )
            return self._collect_chunks(gen)

        raise ModelLoadError("Loaded CosyVoice 3 model does not expose inference_instruct2 or inference_zero_shot.")

    def _move_to_cpu(self) -> None:
        if self._model is None:
            return
        inner = getattr(self._model, "model", self._model)
        for attr in ("llm", "flow", "hift"):
            sub = getattr(inner, attr, None)
            if sub is not None and hasattr(sub, "to"):
                sub.to("cpu")
        if hasattr(inner, "to"):
            inner.to("cpu")
        self._device = "cpu"

    def synthesize(
        self,
        request: TTSRequest,
        output_path: Path,
    ) -> TTSResult:
        if not self._is_loaded or self._model is None:
            raise RuntimeError("CosyVoice3Adapter is not loaded.")
        if not request.text or not request.text.strip():
            raise ValueError("TTSRequest.text must be non-empty.")

        profile = map_emotion_to_tts_profile(
            "cosyvoice3",
            request.emotion,
            request.intensity,
            request.delivery,
            language=request.language,
        )
        limitations = list(profile.get("limitations", []))
        allow_fallback = bool(request.extra.get("allow_cpu_fallback", self._allow_cpu_fallback))
        t0 = time.perf_counter()

        def _gpu_call() -> np.ndarray:
            try:
                import torch

                with torch.inference_mode():
                    return self._run_model_inference(request, profile=profile)
            except ImportError:
                return self._run_model_inference(request, profile=profile)

        def _cpu_fallback() -> np.ndarray:
            self._move_to_cpu()
            return self._run_model_inference(request, profile=profile)

        samples = run_with_oom_recovery(
            _gpu_call,
            device_index=self._device_index,
            cpu_fallback_fn=_cpu_fallback,
            allow_cpu_fallback=allow_fallback,
        )

        sr = int(getattr(self._model, "sample_rate", 24000))
        duration_sec = save_wav_atomic(output_path, samples, sr)
        elapsed_sec = time.perf_counter() - t0

        return TTSResult(
            audio_path=Path(output_path),
            sample_rate=sr,
            duration_sec=round(duration_sec, 4),
            rtf=compute_rtf(elapsed_sec, duration_sec),
            limitations=limitations,
            metadata={
                "engine": "cosyvoice3",
                "model_id": self._loaded_model_id,
                "device": self._device,
                "fp16": self._fp16,
                "emotion_profile": profile,
                "character_id": request.character_id,
                "speaker_id": request.speaker_id,
                "reference_audio_path": request.reference_audio_path,
            },
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "engine": "cosyvoice3",
            "model_id": self._loaded_model_id or self.spec.model_id,
            "supported_models": [COSYVOICE3_MODEL_ID],
            "native_languages": list(COSYVOICE3_NATIVE_LANGUAGES),
            "chinese_dialects_count": 18,
            "cross_lingual_languages": ["id"],
            "voice_cloning": True,
            "instruct2_marker": "<|endofprompt|>",
            "limitations": [
                "CosyVoice 3 natively supports 9 languages (zh, en, ja, ko, de, es, fr, it, ru) + 18 Chinese dialects; "
                "Indonesian ('id') is zero-shot cross-lingual only and may carry foreign accent bias.",
                "Expressive deliveries (laughing, crying, trembling) are guided via `<|endofprompt|>` instruct2 text prompts.",
            ],
        }

    def unload(self) -> None:
        if self._model is not None:
            try:
                inner = getattr(self._model, "model", self._model)
                for attr in ("llm", "flow", "hift"):
                    sub = getattr(inner, attr, None)
                    if sub is not None and hasattr(sub, "to"):
                        sub.to("cpu")
                if hasattr(inner, "to"):
                    inner.to("cpu")
            except Exception as exc:
                logger.warning("CosyVoice 3 unload warning: %s", exc)
            self._model = None
        self._device = None
        self._is_loaded = False
        force_release_cuda_memory(self._device_index)
