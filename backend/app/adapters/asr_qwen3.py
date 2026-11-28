"""Qwen3-ASR-1.7B (Primary ASR) and Qwen3-ForcedAligner-0.6B adapters."""

from __future__ import annotations

import logging
from typing import Any

from app.adapters.base import AlignedToken, ASRChunkResult, BaseAlignerAdapter, BaseASRAdapter
from app.core.exceptions import ModelLoadError
from app.core.model_manager import ModelSpec

logger = logging.getLogger(__name__)


def _resolve_torch_dtype(precision: str):
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(precision.lower(), torch.bfloat16)


def _is_hotword_echo(text: str, hotwords: list[str] | None) -> bool:
    """Detect Qwen3-ASR echoing its comma-separated `context` hotword list on silent/short blips."""
    if not text or not hotwords or len(hotwords) < 3:
        return False
    cleaned = text.strip()
    if not cleaned:
        return False
    matched_chars = 0
    matched_count = 0
    for hw in hotwords:
        h = hw.strip()
        if not h:
            continue
        if h in cleaned:
            matched_count += 1
            matched_chars += len(h)
    if matched_count < 4:
        return False
    import re

    stripped = re.sub(r"[\s,，、。·\.|;；:：Terms]+", "", cleaned)
    if not stripped:
        return True
    return matched_count >= 5 or (matched_chars / max(1, len(stripped))) >= 0.65


def _map_qwen_language(lang: str | None) -> str | None:
    if not lang or lang.lower() in ("auto", "none"):
        return None
    table = {
        "zh": "Chinese",
        "zh-cn": "Chinese",
        "zh-tw": "Chinese",
        "chinese": "Chinese",
        "mandarin": "Chinese",
        "yue": "Cantonese",
        "cantonese": "Cantonese",
        "en": "English",
        "ja": "Japanese",
        "ko": "Korean",
        "id": "Indonesian",
    }
    return table.get(lang.lower(), lang)


class Qwen3ASRAdapter(BaseASRAdapter):
    """Primary high-accuracy Chinese drama ASR adapter backed by Qwen/Qwen3-ASR-1.7B."""

    def __init__(self, spec: ModelSpec):
        super().__init__(spec)
        self._model: Any = None
        self._device: str | None = None

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        precision = cfg.get("precision", self.spec.default_precision)
        dtype = _resolve_torch_dtype(precision)
        model_id = cfg.get("model_id", self.spec.model_id)

        try:
            from qwen_asr import Qwen3ASRModel
        except ImportError as exc:
            raise ModelLoadError(
                "Package 'qwen-asr' is not installed. Run: pip install -U qwen-asr"
            ) from exc

        logger.info("Loading Qwen3-ASR '%s' on %s (dtype=%s)", model_id, device, dtype)
        self._model = Qwen3ASRModel.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=device,
            max_inference_batch_size=int(cfg.get("batch_size", 4)),
            max_new_tokens=int(cfg.get("max_new_tokens", 512)),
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
            raise RuntimeError("Qwen3ASRAdapter is not loaded.")

        import torch

        qwen_lang = _map_qwen_language(language)
        context_parts: list[str] = []
        if context_prompt:
            context_parts.append(context_prompt.strip())
        if hotwords:
            context_parts.append("Terms: " + ", ".join(h.strip() for h in hotwords if h.strip()))
        context_str = " | ".join(context_parts) if context_parts else ""

        kwargs: dict[str, Any] = {"audio": audio_path}
        if qwen_lang is not None:
            kwargs["language"] = qwen_lang
        if context_str:
            kwargs["context"] = context_str

        try:
            with torch.inference_mode():
                results = self._model.transcribe(**kwargs)
        except (IndexError, ValueError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
                raise
            logger.warning(
                "Qwen3-ASR skipped degenerate audio chunk '%s' due to %s: %s",
                audio_path,
                type(exc).__name__,
                exc,
            )
            return ASRChunkResult(text="", raw_text="", language=language, confidence=None)

        if not results:
            return ASRChunkResult(text="", raw_text="", language=language)

        first = results[0]
        text = getattr(first, "text", None)
        if text is None and isinstance(first, dict):
            text = first.get("text", "")
        detected_lang = getattr(first, "language", None)
        if detected_lang is None and isinstance(first, dict):
            detected_lang = first.get("language")

        clean_text = (text or "").strip()
        if _is_hotword_echo(clean_text, hotwords):
            clean_text = ""
        return ASRChunkResult(
            text=clean_text,
            raw_text=clean_text,
            language=detected_lang or language,
            confidence=None,
        )

    def transcribe_batch(
        self,
        audio_paths: list[str],
        *,
        language: str | None = "zh",
        hotwords: list[str] | None = None,
        context_prompt: str | None = None,
    ) -> list[ASRChunkResult]:
        if not self._is_loaded or self._model is None:
            raise RuntimeError("Qwen3ASRAdapter is not loaded.")
        if not audio_paths:
            return []

        import torch

        qwen_lang = _map_qwen_language(language)
        context_parts: list[str] = []
        if context_prompt:
            context_parts.append(context_prompt.strip())
        if hotwords:
            context_parts.append("Terms: " + ", ".join(h.strip() for h in hotwords if h.strip()))
        context_str = " | ".join(context_parts) if context_parts else ""

        kwargs: dict[str, Any] = {"audio": audio_paths}
        if qwen_lang is not None:
            kwargs["language"] = qwen_lang
        if context_str:
            kwargs["context"] = context_str

        try:
            with torch.inference_mode():
                results = self._model.transcribe(**kwargs)
        except (IndexError, ValueError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
                raise
            if len(audio_paths) == 1:
                logger.warning(
                    "Qwen3-ASR skipped degenerate audio chunk '%s' due to %s: %s",
                    audio_paths[0],
                    type(exc).__name__,
                    exc,
                )
                return [ASRChunkResult(text="", raw_text="", language=language, confidence=None)]
            logger.warning(
                "Qwen3-ASR batch (%d chunks) hit %s (%s); retrying chunks individually...",
                len(audio_paths),
                type(exc).__name__,
                exc,
            )
            return [
                self.transcribe_chunk(
                    p,
                    language=language,
                    hotwords=hotwords,
                    context_prompt=context_prompt,
                )
                for p in audio_paths
            ]

        out: list[ASRChunkResult] = []
        for item in results:
            text = getattr(item, "text", None)
            if text is None and isinstance(item, dict):
                text = item.get("text", "")
            detected_lang = getattr(item, "language", None)
            if detected_lang is None and isinstance(item, dict):
                detected_lang = item.get("language")
            clean_text = (text or "").strip()
            if _is_hotword_echo(clean_text, hotwords):
                clean_text = ""
            out.append(
                ASRChunkResult(
                    text=clean_text,
                    raw_text=clean_text,
                    language=detected_lang or language,
                    confidence=None,
                )
            )
        return out

    def unload(self) -> None:
        if self._model is not None:
            try:
                inner = getattr(self._model, "model", None)
                if inner is not None:
                    try:
                        from accelerate.hooks import remove_hook_from_module

                        remove_hook_from_module(inner, recurse=True)
                    except Exception:
                        pass
                    if hasattr(inner, "to"):
                        inner.to("cpu")
            except Exception:
                pass
            self._model = None
        self._device = None
        self._is_loaded = False


class Qwen3ForcedAlignerAdapter(BaseAlignerAdapter):
    """Independent forced alignment adapter backed by Qwen/Qwen3-ForcedAligner-0.6B."""

    def __init__(self, spec: ModelSpec):
        super().__init__(spec)
        self._model: Any = None
        self._device: str | None = None

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        precision = cfg.get("precision", self.spec.default_precision)
        dtype = _resolve_torch_dtype(precision)
        model_id = cfg.get("model_id", self.spec.model_id)

        try:
            from qwen_asr import Qwen3ForcedAligner
        except ImportError as exc:
            raise ModelLoadError(
                "Package 'qwen-asr' is required for Qwen3-ForcedAligner-0.6B. Run: pip install -U qwen-asr"
            ) from exc

        logger.info("Loading Qwen3-ForcedAligner '%s' on %s (dtype=%s)", model_id, device, dtype)
        self._model = Qwen3ForcedAligner.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=device,
        )
        self._device = device
        self._is_loaded = True

    def align(
        self,
        audio_path: str,
        text: str,
        *,
        language: str = "zh",
    ) -> list[AlignedToken]:
        if not self._is_loaded or self._model is None:
            raise RuntimeError("Qwen3ForcedAlignerAdapter is not loaded.")

        if not text.strip():
            return []

        import torch

        qwen_lang = _map_qwen_language(language) or "Chinese"
        try:
            with torch.inference_mode():
                results = self._model.align(audio=audio_path, text=text, language=qwen_lang)
        except (IndexError, ValueError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
                raise
            logger.warning(
                "Qwen3-ForcedAligner skipped degenerate chunk '%s' due to %s: %s",
                audio_path,
                type(exc).__name__,
                exc,
            )
            return []

        tokens: list[AlignedToken] = []
        if not results:
            return tokens

        items = results[0] if isinstance(results, list) and results else results
        iterable = getattr(items, "items", items)
        if callable(iterable):
            iterable = items
        for item in iterable:
            tok_text = getattr(item, "text", None) or (item.get("text", "") if isinstance(item, dict) else "")
            start_s = getattr(item, "start_time", None)
            if start_s is None and isinstance(item, dict):
                start_s = item.get("start_time", 0.0)
            end_s = getattr(item, "end_time", None)
            if end_s is None and isinstance(item, dict):
                end_s = item.get("end_time", start_s or 0.0)
            start_ms = max(0, int(round(float(start_s or 0.0) * 1000)))
            end_ms = int(round(float(end_s or 0.0) * 1000))
            if end_ms <= start_ms:
                end_ms = start_ms + 80
            tokens.append(
                AlignedToken(
                    text=str(tok_text),
                    start_ms=start_ms,
                    end_ms=end_ms,
                )
            )
        return tokens

    def unload(self) -> None:
        if self._model is not None:
            try:
                inner = getattr(self._model, "model", None)
                if inner is not None:
                    try:
                        from accelerate.hooks import remove_hook_from_module

                        remove_hook_from_module(inner, recurse=True)
                    except Exception:
                        pass
                    if hasattr(inner, "to"):
                        inner.to("cpu")
            except Exception:
                pass
            self._model = None
        self._device = None
        self._is_loaded = False
