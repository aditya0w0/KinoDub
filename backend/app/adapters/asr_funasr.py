"""Secondary ASR (Fun-ASR-Nano) and Lightweight ASR (SenseVoice-Small) adapters."""

from __future__ import annotations

import logging
import re
from typing import Any

from app.adapters.base import ASRChunkResult, BaseASRAdapter
from app.core.exceptions import ModelLoadError
from app.core.model_manager import ModelSpec

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<\|([^|]+)\|>")
_EMOTION_TAGS = {"HAPPY", "SAD", "ANGRY", "NEUTRAL", "FEARFUL", "DISGUSTED", "SURPRISED", "EMO_UNKNOWN"}
_LANG_TAGS = {"zh", "en", "yue", "ja", "ko", "nospeech"}


def _resolve_torch_dtype(precision: str):
    import torch

    return {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(precision.lower(), torch.bfloat16)


class FunASRNanoAdapter(BaseASRAdapter):
    """
    Secondary ASR adapter backed by FunAudioLLM/Fun-ASR-Nano-2512-hf (or funasr fallback).
    Used for verifying uncertain segments where original vs separated ASR disagree.
    """

    def __init__(self, spec: ModelSpec):
        super().__init__(spec)
        self._model: Any = None
        self._processor: Any = None
        self._backend: str = "transformers"
        self._device: str | None = None

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        model_id = cfg.get("model_id", self.spec.model_id)
        precision = cfg.get("precision", self.spec.default_precision)
        dtype = _resolve_torch_dtype(precision)

        if model_id.endswith("-hf"):
            try:
                from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

                logger.info("Loading Fun-ASR-Nano (HF) '%s' on %s (dtype=%s)", model_id, device, dtype)
                self._processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
                self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                    trust_remote_code=True,
                ).to(device)
                self._model.eval()
                self._backend = "transformers"
                self._device = device
                self._is_loaded = True
                return
            except Exception as exc:
                logger.warning("Transformers HF load for Fun-ASR-Nano failed (%s); trying funasr AutoModel", exc)

        try:
            from funasr import AutoModel

            funasr_id = model_id.removesuffix("-hf")
            logger.info("Loading Fun-ASR-Nano (FunASR) '%s' on %s", funasr_id, device)
            self._model = AutoModel(
                model=funasr_id,
                device=device,
                disable_update=True,
                hub="hf",
            )
            self._backend = "funasr"
            self._device = device
            self._is_loaded = True
        except Exception as exc:
            raise ModelLoadError(f"Failed to load Fun-ASR-Nano '{model_id}': {exc}") from exc

    def transcribe_chunk(
        self,
        audio_path: str,
        *,
        language: str | None = "zh",
        hotwords: list[str] | None = None,
        context_prompt: str | None = None,
    ) -> ASRChunkResult:
        if not self._is_loaded or self._model is None:
            raise RuntimeError("FunASRNanoAdapter is not loaded.")

        import torch

        if self._backend == "transformers":
            with torch.inference_mode():
                if hasattr(self._processor, "apply_transcription_request"):
                    inputs = self._processor.apply_transcription_request(audio=audio_path)
                    inputs = {k: v.to(self._device) if hasattr(v, "to") else v for k, v in inputs.items()}
                    gen_ids = self._model.generate(**inputs, max_new_tokens=256)
                    if "input_ids" in inputs:
                        gen_ids = gen_ids[:, inputs["input_ids"].shape[1]:]
                    text = self._processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
                else:
                    import soundfile as sf

                    audio, sr = sf.read(audio_path, dtype="float32")
                    inputs = self._processor(audio, sampling_rate=sr, return_tensors="pt").to(self._device)
                    gen_ids = self._model.generate(**inputs, max_new_tokens=256)
                    text = self._processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
            clean = (text or "").strip()
            return ASRChunkResult(text=clean, raw_text=clean, language=language)

        kwargs: dict[str, Any] = {"input": audio_path}
        if hotwords:
            kwargs["hotword"] = " ".join(hotwords)
        res = self._model.generate(**kwargs)
        raw = res[0].get("text", "") if res else ""
        clean = raw.strip()
        return ASRChunkResult(text=clean, raw_text=raw, language=language)

    def unload(self) -> None:
        if self._model is not None:
            try:
                if hasattr(self._model, "to"):
                    self._model.to("cpu")
                inner = getattr(self._model, "model", None)
                if inner is not None and hasattr(inner, "to"):
                    inner.to("cpu")
            except Exception:
                pass
            self._model = None
        self._processor = None
        self._device = None
        self._is_loaded = False


class SenseVoiceAdapter(BaseASRAdapter):
    """
    Lightweight fast ASR adapter backed by SenseVoice-Small (FunASR).
    Preserves Mandarin text, punctuation (ITN), emotion tags, and acoustic events.
    """

    def __init__(self, spec: ModelSpec):
        super().__init__(spec)
        self._model: Any = None
        self._device: str | None = None

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        model_id = cfg.get("model_id", self.spec.model_id)
        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise ModelLoadError("Package 'funasr' is not installed. Run: pip install funasr modelscope") from exc

        logger.info("Loading SenseVoice-Small '%s' on %s", model_id, device)
        self._model = AutoModel(
            model=model_id,
            device=device,
            disable_update=True,
            hub=cfg.get("hub", "hf"),
        )
        self._device = device
        self._is_loaded = True

    def transcribe_chunk(
        self,
        audio_path: str,
        *,
        language: str | None = "zh",
        hotwords: list[str] | None = None,
        context_prompt: str | None = None,
    ) -> ASRChunkResult:
        if not self._is_loaded or self._model is None:
            raise RuntimeError("SenseVoiceAdapter is not loaded.")

        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        sv_lang = language if language in ("zh", "en", "yue", "ja", "ko", "auto") else "auto"
        res = self._model.generate(
            input=audio_path,
            cache={},
            language=sv_lang,
            use_itn=True,
            batch_size_s=30,
        )
        if not res:
            return ASRChunkResult(text="", raw_text="", language=language)

        raw_text = str(res[0].get("text", ""))
        tags = _TAG_RE.findall(raw_text)
        detected_lang = next((t for t in tags if t in _LANG_TAGS), language)
        emotion = next((t for t in tags if t in _EMOTION_TAGS), None)
        events = [t for t in tags if t not in _LANG_TAGS and t not in _EMOTION_TAGS and t not in ("withitn", "woitn")]

        clean_text = rich_transcription_postprocess(raw_text).strip()
        return ASRChunkResult(
            text=clean_text,
            raw_text=raw_text,
            language=detected_lang,
            emotion=emotion,
            events=events,
        )

    def unload(self) -> None:
        if self._model is not None:
            try:
                inner = getattr(self._model, "model", None)
                if inner is not None and hasattr(inner, "to"):
                    inner.to("cpu")
            except Exception:
                pass
            self._model = None
        self._device = None
        self._is_loaded = False
