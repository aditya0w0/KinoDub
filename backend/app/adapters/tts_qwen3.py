"""Qwen3-TTS Adapter (0.6B-Base, 1.7B-Base, 1.7B-CustomVoice).

Supports zero-shot reference cloning (`Base`) and natural-language emotion/style
instruct conditioning (`CustomVoice`), with lazy `qwen_tts` imports, deterministic
VRAM unloading, CUDA OOM recovery, and honest language/instruct capability reporting.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

from app.adapters.base import BaseTTSAdapter, TTSRequest, TTSResult
from app.adapters.tts_common import (
    QWEN3_NATIVE_LANGUAGES,
    coerce_audio_array,
    compute_rtf,
    map_emotion_to_tts_profile,
    parse_cuda_device_index,
    resolve_torch_dtype,
    run_with_oom_recovery,
    save_wav_atomic,
)
from app.core.exceptions import ModelLoadError
from app.core.model_manager import ModelSpec, force_release_cuda_memory

logger = logging.getLogger(__name__)

SUPPORTED_QWEN3_TTS_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
)

_QWEN3_LANGUAGE_NAMES: dict[str, str] = {
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
    "chinese": "Chinese",
    "en": "English",
    "english": "English",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
    "de": "German",
    "german": "German",
    "fr": "French",
    "french": "French",
    "ru": "Russian",
    "russian": "Russian",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "es": "Spanish",
    "spanish": "Spanish",
    "it": "Italian",
    "italian": "Italian",
    "auto": "Auto",
}


def default_qwen3_tts_spec(model_id: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base") -> ModelSpec:
    is_1_7b = "1.7b" in model_id.lower()
    return ModelSpec(
        key="qwen3-tts-1.7b" if is_1_7b else "qwen3-tts-0.6b",
        display_name="Qwen3-TTS-12Hz-1.7B" if is_1_7b else "Qwen3-TTS-12Hz-0.6B",
        category="tts",
        model_id=model_id,
        estimated_vram_mb=4600 if is_1_7b else 2400,
        requires_gpu=True,
        default_precision="bfloat16",
        description="Qwen3-TTS 12Hz zero-shot / CustomVoice speech synthesis.",
        phase=5,
        role="primary",
    )


def _estimate_max_new_tokens(texts: list[str], *, min_tokens: int = 48, max_tokens: int = 480) -> int:
    """
    Compute a safe 12Hz Qwen3-TTS frame cap from the longest text in a batch.
    Prevents runaway 2048-frame (170s) generations on short interjections or punctuation
    that blow past 12GB VRAM into shared RAM.
    """
    longest_chars = max((len(t.strip()) for t in texts), default=1)
    # Conservative 7.5 chars/sec + 2.0s breathing room -> * 12.5 Hz frames/sec
    est_sec = max(2.2, (longest_chars / 7.5) + 2.0)
    return max(min_tokens, min(max_tokens, int(round(est_sec * 12.5))))


# Prosody-stabilized sampling defaults for Qwen3-TTS voice cloning.
# Default HF generation_config (temperature=0.9, top_p=1.0, top_k=50) causes noticeable
# intonation/accent drift across lines in cross-lingual x_vector_only_mode.
DEFAULT_CLONE_GEN_KWARGS: dict[str, Any] = {
    "do_sample": True,
    "temperature": 0.65,
    "top_p": 0.85,
    "top_k": 30,
    "subtalker_dosample": True,
    "subtalker_temperature": 0.70,
    "subtalker_top_p": 0.90,
    "subtalker_top_k": 35,
    "repetition_penalty": 1.08,
}

# Expressive acting defaults for CustomVoice (native `instruct` emotion control benefits from wider dynamic range)
DEFAULT_CUSTOM_GEN_KWARGS: dict[str, Any] = {
    "do_sample": True,
    "temperature": 0.78,
    "top_p": 0.90,
    "top_k": 40,
    "subtalker_dosample": True,
    "subtalker_temperature": 0.80,
    "subtalker_top_p": 0.92,
    "subtalker_top_k": 40,
    "repetition_penalty": 1.06,
}


def _should_use_x_vector_only(request: TTSRequest, qwen_lang: str) -> bool:
    """
    Use x_vector_only_mode when no reference_text is present, or when cloning cross-lingually
    (e.g. Chinese reference transcript -> English/Indonesian target) where ICL ref_text leaks
    source-language pitch contours and vocal artifacts.
    """
    if "x_vector_only_mode" in request.extra:
        return bool(request.extra["x_vector_only_mode"])
    ref_txt = (request.reference_text or "").strip()
    if not ref_txt:
        return True
    has_cjk_ref = bool(re.search(r"[\u4e00-\u9fff]", ref_txt))
    if has_cjk_ref and qwen_lang.lower() != "chinese":
        return True
    return False


# Studio preset speaker pools for Qwen3-TTS-1.7B-CustomVoice (native instruct acting!)
_CUSTOM_MALE_SPEAKERS: tuple[str, ...] = ("Ryan", "Aiden", "Dylan", "Eric", "Uncle_Fu")
_CUSTOM_FEMALE_SPEAKERS: tuple[str, ...] = ("Vivian", "Serena", "Sohee", "Ono_Anna")
_CUSTOM_ALL_SPEAKERS: set[str] = {*_CUSTOM_MALE_SPEAKERS, *_CUSTOM_FEMALE_SPEAKERS}


def _estimate_ref_is_female(ref_audio_path: str | None) -> bool | None:
    """Fast autocorrelation pitch estimate on a speaker ref WAV (~10ms) to pick gender-matched CustomVoice actor."""
    if not ref_audio_path:
        return None
    p = Path(ref_audio_path)
    if not p.exists():
        return None
    try:
        import numpy as np
        import soundfile as sf

        y, sr = sf.read(str(p), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if y.size < sr // 2:
            return None
        # Inspect voiced 50ms frames for median F0 in [75 Hz, 340 Hz]
        win = max(1, int(sr * 0.05))
        min_lag = max(1, int(sr / 340.0))
        max_lag = min(win - 1, int(sr / 75.0))
        if max_lag <= min_lag:
            return None
        f0s: list[float] = []
        step = win * 2
        for off in range(0, min(y.size - win, sr * 8), step):
            seg = y[off : off + win]
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms < 0.02:
                continue
            seg = seg - float(np.mean(seg))
            ac = np.correlate(seg, seg, mode="full")[win - 1 :]
            if ac[0] <= 1e-8:
                continue
            ac = ac / ac[0]
            sub = ac[min_lag:max_lag]
            best_i = int(np.argmax(sub))
            if float(sub[best_i]) >= 0.45:
                f0s.append(float(sr) / float(min_lag + best_i))
        if len(f0s) < 3:
            return None
        med_f0 = float(np.median(f0s))
        return med_f0 >= 165.0
    except Exception:
        return None


class Qwen3TTSAdapter(BaseTTSAdapter):
    """Pluggable adapter for Qwen/Qwen3-TTS-12Hz-{0.6B-Base, 1.7B-Base, 1.7B-CustomVoice}."""

    def __init__(
        self,
        spec: ModelSpec | None = None,
        *,
        model_override: Any | None = None,
        allow_cpu_fallback: bool = False,
    ):
        super().__init__(spec or default_qwen3_tts_spec())
        self._model: Any = None
        self._model_override: Any | None = model_override
        self._device: str | None = None
        self._device_index: int = 0
        self._loaded_model_id: str = self.spec.model_id
        self._precision: str = self.spec.default_precision
        self._allow_cpu_fallback: bool = allow_cpu_fallback
        self._default_speaker: str = "Vivian"
        self._voice_prompt_cache: dict[tuple[str, str, bool], Any] = {}
        self._custom_speaker_map: dict[str, str] = {}
        self._male_cursor: int = 0
        self._female_cursor: int = 0
        self._batches_since_gc: int = 0

    def _resolve_custom_speaker(self, request: TTSRequest) -> str:
        """Map explicit speaker preset or auto-assign a gender-matched CustomVoice actor per diarized speaker."""
        explicit = str(request.extra.get("speaker") or "").strip()
        if explicit in _CUSTOM_ALL_SPEAKERS:
            return explicit
        sid = str(request.character_id or request.speaker_id or "").strip()
        if sid in _CUSTOM_ALL_SPEAKERS:
            return sid
        if not sid:
            return self._default_speaker
        cached = self._custom_speaker_map.get(sid)
        if cached is not None:
            return cached
        is_female = _estimate_ref_is_female(request.reference_audio_path)
        if is_female is True:
            chosen = _CUSTOM_FEMALE_SPEAKERS[self._female_cursor % len(_CUSTOM_FEMALE_SPEAKERS)]
            self._female_cursor += 1
        else:
            chosen = _CUSTOM_MALE_SPEAKERS[self._male_cursor % len(_CUSTOM_MALE_SPEAKERS)]
            self._male_cursor += 1
        self._custom_speaker_map[sid] = chosen
        return chosen

    @property
    def is_custom_voice(self) -> bool:
        mid = (self._loaded_model_id or self.spec.model_id).lower()
        return "customvoice" in mid or "voicedesign" in mid

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        model_id = str(cfg.get("model_id", self.spec.model_id))
        precision = str(cfg.get("precision", self.spec.default_precision))
        self._device_index = parse_cuda_device_index(device, int(cfg.get("device_index", 0)))
        self._allow_cpu_fallback = bool(cfg.get("allow_cpu_fallback", self._allow_cpu_fallback))
        self._default_speaker = str(cfg.get("default_speaker", self._default_speaker))

        mock_model = cfg.get("mock_model") or self._model_override
        if mock_model is not None:
            self._model = mock_model
            self._device = device
            self._loaded_model_id = model_id
            self._precision = precision
            self._is_loaded = True
            return

        if model_id not in SUPPORTED_QWEN3_TTS_MODELS:
            logger.warning(
                "Model '%s' is not in known Qwen3-TTS presets %s; attempting load anyway.",
                model_id,
                SUPPORTED_QWEN3_TTS_MODELS,
            )

        try:
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise ModelLoadError(
                "Package 'qwen-tts' is not installed. Run: pip install --no-deps qwen-tts"
            ) from exc

        dtype = resolve_torch_dtype(precision)
        logger.info("Loading Qwen3-TTS '%s' on %s (dtype=%s)", model_id, device, dtype)

        def _load_on_target(target_device: str, target_dtype: Any) -> Any:
            kwargs: dict[str, Any] = {
                "dtype": target_dtype,
                "device_map": target_device,
            }
            attn_impl = cfg.get("attn_implementation")
            if not attn_impl and not str(target_device).startswith("cpu"):
                attn_impl = "sdpa"
            if attn_impl:
                kwargs["attn_implementation"] = attn_impl
            try:
                return Qwen3TTSModel.from_pretrained(model_id, **kwargs)
            except Exception as load_exc:
                if "attn_implementation" in kwargs and not cfg.get("attn_implementation"):
                    logger.warning("Qwen3-TTS SDPA init fallback (%s); retrying default attention.", load_exc)
                    kwargs.pop("attn_implementation", None)
                    return Qwen3TTSModel.from_pretrained(model_id, **kwargs)
                raise

        try:
            import torch

            self._model = run_with_oom_recovery(
                lambda: _load_on_target(device, dtype),
                device_index=self._device_index,
                allow_cpu_fallback=self._allow_cpu_fallback,
                cpu_fallback_fn=lambda: _load_on_target("cpu", torch.float32),
            )
        except ModelLoadError:
            raise
        except Exception as exc:
            self.unload()
            if isinstance(exc, ModelLoadError):
                raise
            raise ModelLoadError(f"Failed to load Qwen3-TTS '{model_id}': {exc}") from exc

        self._device = device
        self._loaded_model_id = model_id
        self._precision = precision
        self._is_loaded = True

    def map_emotion_instruction(
        self,
        emotion: str,
        intensity: float,
        delivery: str,
    ) -> dict[str, Any]:
        return map_emotion_to_tts_profile(
            "qwen3",
            emotion,
            intensity,
            delivery,
            model_id=self._loaded_model_id or self.spec.model_id,
        )

    def _map_language(self, language: str | None) -> tuple[str, list[str]]:
        lang = (language or "id").strip().lower()
        notes: list[str] = []
        if lang in _QWEN3_LANGUAGE_NAMES:
            return _QWEN3_LANGUAGE_NAMES[lang], notes
        if lang == "id":
            notes.append(
                "Language 'id' (Indonesian) is NOT natively trained on Qwen3-TTS; "
                "using Auto/cross-lingual zero-shot transfer."
            )
            return "Auto", notes
        notes.append(
            f"Language '{lang}' is not in Qwen3-TTS native language table; falling back to Auto."
        )
        return "Auto", notes

    def _get_or_build_voice_prompt(
        self,
        ref_audio: str,
        ref_text: str | None,
        x_vector_only: bool,
    ) -> Any | None:
        """Cache VoiceClonePromptItem per unique speaker reference so 10k+ lines encode each actor once."""
        if self._model is None or not hasattr(self._model, "create_voice_clone_prompt"):
            return None
        cache_key = (str(ref_audio), str(ref_text or ""), bool(x_vector_only))
        cached = self._voice_prompt_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            prompt = self._model.create_voice_clone_prompt(
                ref_audio=str(ref_audio),
                ref_text=ref_text if (ref_text and not x_vector_only) else None,
                x_vector_only_mode=bool(x_vector_only),
            )
            self._voice_prompt_cache[cache_key] = prompt
            return prompt
        except Exception as exc:
            logger.warning("Failed to cache Qwen3 voice_clone_prompt for '%s': %s", ref_audio, exc)
            return None

    def _run_model_inference(
        self,
        request: TTSRequest,
        *,
        qwen_lang: str,
        profile: dict[str, Any],
    ) -> tuple[Any, int]:
        assert self._model is not None
        use_custom = self.is_custom_voice and hasattr(self._model, "generate_custom_voice")
        has_ref = bool(request.reference_audio_path)

        # CustomVoice uses preset speaker + natural-language `instruct` unless caller forces ref clone
        if use_custom and not (has_ref and hasattr(self._model, "generate_voice_clone") and request.extra.get("force_voice_clone")):
            speaker = self._resolve_custom_speaker(request)
            kwargs: dict[str, Any] = {
                "text": request.text,
                "language": qwen_lang,
                "speaker": speaker,
                "non_streaming_mode": True,
                "max_new_tokens": _estimate_max_new_tokens([request.text]),
                **DEFAULT_CUSTOM_GEN_KWARGS,
            }
            if profile.get("prompt_instruct"):
                kwargs["instruct"] = profile["prompt_instruct"]
            return self._model.generate_custom_voice(**kwargs)

        if not has_ref and not request.extra.get("voice_clone_prompt"):
            if hasattr(self._model, "generate_custom_voice"):
                speaker = str(request.extra.get("speaker") or request.speaker_id or self._default_speaker)
                return self._model.generate_custom_voice(
                    text=request.text,
                    language=qwen_lang,
                    speaker=speaker,
                    instruct=profile.get("prompt_instruct") or None,
                )
            raise ValueError(
                "Qwen3-TTS Base requires `reference_audio_path` (or `extra['voice_clone_prompt']`) for voice cloning."
            )

        if not hasattr(self._model, "generate_voice_clone"):
            raise ModelLoadError("Loaded Qwen3-TTS model does not expose `generate_voice_clone`.")

        clone_kwargs: dict[str, Any] = {
            "text": request.text,
            "language": qwen_lang,
            **DEFAULT_CLONE_GEN_KWARGS,
        }
        if request.extra.get("voice_clone_prompt") is not None:
            clone_kwargs["voice_clone_prompt"] = request.extra["voice_clone_prompt"]
            clone_kwargs["non_streaming_mode"] = True
            clone_kwargs["max_new_tokens"] = _estimate_max_new_tokens([request.text])
        else:
            x_vec = _should_use_x_vector_only(request, qwen_lang)
            cached_prompt = self._get_or_build_voice_prompt(
                str(request.reference_audio_path),
                request.reference_text,
                x_vec,
            )
            if cached_prompt is not None:
                clone_kwargs["voice_clone_prompt"] = cached_prompt
                clone_kwargs["non_streaming_mode"] = True
                clone_kwargs["max_new_tokens"] = _estimate_max_new_tokens([request.text])
            else:
                clone_kwargs["ref_audio"] = request.reference_audio_path
                if request.reference_text and not x_vec:
                    clone_kwargs["ref_text"] = request.reference_text
                    clone_kwargs["x_vector_only_mode"] = False
                else:
                    clone_kwargs["x_vector_only_mode"] = True

        return self._model.generate_voice_clone(**clone_kwargs)

    def _move_to_cpu(self) -> None:
        self._voice_prompt_cache.clear()
        if self._model is None:
            return
        inner = getattr(self._model, "model", self._model)
        if hasattr(inner, "to"):
            inner.to("cpu")
        self._device = "cpu"

    def synthesize_batch(
        self,
        requests: list[TTSRequest],
        output_paths: list[Path],
    ) -> list[TTSResult]:
        """Batch voice-clone synthesis using cached speaker prompts (with automatic single-item fallback)."""
        if not self._is_loaded or self._model is None:
            raise RuntimeError("Qwen3TTSAdapter is not loaded.")
        if len(requests) != len(output_paths):
            raise ValueError("requests and output_paths must have identical length.")
        if not requests:
            return []
        if len(requests) == 1:
            return [self.synthesize(req, out_p) for req, out_p in zip(requests, output_paths)]

        # Batched CustomVoice synthesis (with native per-line `instruct` emotion acting!)
        if self.is_custom_voice and hasattr(self._model, "generate_custom_voice"):
            texts_c: list[str] = []
            langs_c: list[str] = []
            speakers_c: list[str] = []
            instructs_c: list[str] = []
            profiles_c: list[dict[str, Any]] = []
            all_lims_c: list[list[str]] = []
            for req in requests:
                if not req.text or not req.text.strip():
                    return [self.synthesize(r, p) for r, p in zip(requests, output_paths)]
                profile = map_emotion_to_tts_profile(
                    "qwen3",
                    req.emotion,
                    req.intensity,
                    req.delivery,
                    language=req.language,
                    model_id=self._loaded_model_id or self.spec.model_id,
                )
                qwen_lang, lang_notes = self._map_language(req.language)
                texts_c.append(req.text)
                langs_c.append(qwen_lang)
                speakers_c.append(self._resolve_custom_speaker(req))
                instructs_c.append(str(profile.get("prompt_instruct") or "Natural conversational drama acting."))
                profiles_c.append(profile)
                all_lims_c.append(list(dict.fromkeys([*profile.get("limitations", []), *lang_notes])))

            t0 = time.perf_counter()
            max_new_tokens = _estimate_max_new_tokens(texts_c)
            try:
                import torch

                with torch.inference_mode():
                    raw_out = self._model.generate_custom_voice(
                        text=texts_c,
                        language=langs_c,
                        speaker=speakers_c,
                        instruct=instructs_c,
                        non_streaming_mode=True,
                        max_new_tokens=max_new_tokens,
                        **DEFAULT_CUSTOM_GEN_KWARGS,
                    )
            except Exception as exc:
                logger.warning("Qwen3-TTS CustomVoice batch (n=%d) failed (%s); halving batch.", len(requests), exc)
                force_release_cuda_memory(self._device_index)
                if len(requests) >= 4:
                    mid = len(requests) // 2
                    return (
                        self.synthesize_batch(requests[:mid], output_paths[:mid])
                        + self.synthesize_batch(requests[mid:], output_paths[mid:])
                    )
                return [self.synthesize(r, p) for r, p in zip(requests, output_paths)]

            if isinstance(raw_out, tuple) and len(raw_out) == 2:
                wavs, sr = raw_out
            else:
                wavs = raw_out
                sr = int(getattr(self._model, "sample_rate", 24000))
            if not isinstance(wavs, (list, tuple)) or len(wavs) != len(requests):
                return [self.synthesize(r, p) for r, p in zip(requests, output_paths)]

            per_item_elapsed = (time.perf_counter() - t0) / max(1, len(requests))
            out_results: list[TTSResult] = []
            for req, out_p, wav, qwen_lang, spk_name, profile, lims in zip(
                requests, output_paths, wavs, langs_c, speakers_c, profiles_c, all_lims_c
            ):
                samples = coerce_audio_array(wav)
                duration_sec = save_wav_atomic(out_p, samples, int(sr))
                out_results.append(
                    TTSResult(
                        audio_path=Path(out_p),
                        sample_rate=int(sr),
                        duration_sec=round(duration_sec, 4),
                        rtf=compute_rtf(per_item_elapsed, duration_sec),
                        limitations=lims,
                        metadata={
                            "engine": "qwen3-custom",
                            "model_id": self._loaded_model_id,
                            "device": self._device,
                            "precision": self._precision,
                            "qwen_language": qwen_lang,
                            "custom_speaker": spk_name,
                            "emotion_profile": profile,
                            "character_id": req.character_id,
                            "speaker_id": req.speaker_id,
                            "batched": True,
                        },
                    )
                )
            return out_results

        if (
            not hasattr(self._model, "generate_voice_clone")
            or not hasattr(self._model, "create_voice_clone_prompt")
        ):
            return [self.synthesize(req, out_p) for req, out_p in zip(requests, output_paths)]

        # Ensure every request has a cached VoiceClonePromptItem
        texts: list[str] = []
        langs: list[str] = []
        prompt_items: list[Any] = []
        profiles: list[dict[str, Any]] = []
        all_limitations: list[list[str]] = []

        for req in requests:
            if not req.text or not req.text.strip():
                return [self.synthesize(r, p) for r, p in zip(requests, output_paths)]
            profile = map_emotion_to_tts_profile(
                "qwen3",
                req.emotion,
                req.intensity,
                req.delivery,
                language=req.language,
                model_id=self._loaded_model_id or self.spec.model_id,
            )
            qwen_lang, lang_notes = self._map_language(req.language)
            prompt = req.extra.get("voice_clone_prompt")
            if prompt is None:
                if not req.reference_audio_path:
                    return [self.synthesize(r, p) for r, p in zip(requests, output_paths)]
                x_vec = _should_use_x_vector_only(req, qwen_lang)
                prompt = self._get_or_build_voice_prompt(
                    str(req.reference_audio_path),
                    req.reference_text,
                    x_vec,
                )
            if prompt is None:
                return [self.synthesize(r, p) for r, p in zip(requests, output_paths)]

            # create_voice_clone_prompt returns List[VoiceClonePromptItem] of len 1 for scalar ref_audio
            prompt_item = prompt[0] if isinstance(prompt, list) and len(prompt) == 1 else prompt
            texts.append(req.text)
            langs.append(qwen_lang)
            prompt_items.append(prompt_item)
            profiles.append(profile)
            all_limitations.append(list(dict.fromkeys([*profile.get("limitations", []), *lang_notes])))

        t0 = time.perf_counter()
        max_new_tokens = _estimate_max_new_tokens(texts)
        try:
            try:
                import torch

                with torch.inference_mode():
                    raw_out = self._model.generate_voice_clone(
                        text=texts,
                        language=langs,
                        voice_clone_prompt=prompt_items,
                        non_streaming_mode=True,
                        max_new_tokens=max_new_tokens,
                        **DEFAULT_CLONE_GEN_KWARGS,
                    )
            except ImportError:
                raw_out = self._model.generate_voice_clone(
                    text=texts,
                    language=langs,
                    voice_clone_prompt=prompt_items,
                    non_streaming_mode=True,
                    max_new_tokens=max_new_tokens,
                    **DEFAULT_CLONE_GEN_KWARGS,
                )
        except Exception as exc:
            logger.warning(
                "Qwen3-TTS batch synthesis (n=%d, max_new_tokens=%d) failed (%s); halving batch.",
                len(requests),
                max_new_tokens,
                exc,
            )
            force_release_cuda_memory(self._device_index)
            if len(requests) >= 4:
                mid = len(requests) // 2
                return (
                    self.synthesize_batch(requests[:mid], output_paths[:mid])
                    + self.synthesize_batch(requests[mid:], output_paths[mid:])
                )
            return [self.synthesize(r, p) for r, p in zip(requests, output_paths)]

        # Periodically flush PyTorch CUDA allocator cache to prevent WDDM shared-RAM spill
        self._batches_since_gc += 1
        if self._batches_since_gc >= 8:
            self._batches_since_gc = 0
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        if isinstance(raw_out, tuple) and len(raw_out) == 2:
            wavs, sr = raw_out
        else:
            wavs = raw_out
            sr = int(getattr(self._model, "sample_rate", 24000))

        if not isinstance(wavs, (list, tuple)) or len(wavs) != len(requests):
            logger.warning(
                "Qwen3-TTS batch returned unexpected count (%s != %d); falling back to per-item synthesis.",
                len(wavs) if isinstance(wavs, (list, tuple)) else type(wavs).__name__,
                len(requests),
            )
            return [self.synthesize(r, p) for r, p in zip(requests, output_paths)]

        elapsed_sec = time.perf_counter() - t0
        per_item_elapsed = elapsed_sec / max(1, len(requests))
        results: list[TTSResult] = []
        for req, out_p, wav, qwen_lang, profile, lims in zip(
            requests, output_paths, wavs, langs, profiles, all_limitations
        ):
            samples = coerce_audio_array(wav)
            duration_sec = save_wav_atomic(out_p, samples, int(sr))
            results.append(
                TTSResult(
                    audio_path=Path(out_p),
                    sample_rate=int(sr),
                    duration_sec=round(duration_sec, 4),
                    rtf=compute_rtf(per_item_elapsed, duration_sec),
                    limitations=lims,
                    metadata={
                        "engine": "qwen3",
                        "model_id": self._loaded_model_id,
                        "device": self._device,
                        "precision": self._precision,
                        "qwen_language": qwen_lang,
                        "emotion_profile": profile,
                        "character_id": req.character_id,
                        "speaker_id": req.speaker_id,
                        "reference_audio_path": req.reference_audio_path,
                        "batched": True,
                    },
                )
            )
        return results

    def synthesize(
        self,
        request: TTSRequest,
        output_path: Path,
    ) -> TTSResult:
        if not self._is_loaded or self._model is None:
            raise RuntimeError("Qwen3TTSAdapter is not loaded.")
        if not request.text or not request.text.strip():
            raise ValueError("TTSRequest.text must be non-empty.")

        profile = map_emotion_to_tts_profile(
            "qwen3",
            request.emotion,
            request.intensity,
            request.delivery,
            language=request.language,
            model_id=self._loaded_model_id or self.spec.model_id,
        )
        qwen_lang, lang_notes = self._map_language(request.language)
        limitations = list(dict.fromkeys([*profile.get("limitations", []), *lang_notes]))

        allow_fallback = bool(request.extra.get("allow_cpu_fallback", self._allow_cpu_fallback))
        t0 = time.perf_counter()

        def _gpu_call() -> tuple[Any, int]:
            try:
                import torch

                with torch.inference_mode():
                    return self._run_model_inference(request, qwen_lang=qwen_lang, profile=profile)
            except ImportError:
                return self._run_model_inference(request, qwen_lang=qwen_lang, profile=profile)

        def _cpu_fallback() -> tuple[Any, int]:
            self._move_to_cpu()
            return self._run_model_inference(request, qwen_lang=qwen_lang, profile=profile)

        raw_out = run_with_oom_recovery(
            _gpu_call,
            device_index=self._device_index,
            cpu_fallback_fn=_cpu_fallback,
            allow_cpu_fallback=allow_fallback,
        )

        if isinstance(raw_out, tuple) and len(raw_out) == 2:
            wavs, sr = raw_out
        else:
            wavs = raw_out
            sr = int(getattr(self._model, "sample_rate", 24000))

        first_wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        samples = coerce_audio_array(first_wav)
        duration_sec = save_wav_atomic(output_path, samples, int(sr))
        elapsed_sec = time.perf_counter() - t0

        return TTSResult(
            audio_path=Path(output_path),
            sample_rate=int(sr),
            duration_sec=round(duration_sec, 4),
            rtf=compute_rtf(elapsed_sec, duration_sec),
            limitations=limitations,
            metadata={
                "engine": "qwen3",
                "model_id": self._loaded_model_id,
                "device": self._device,
                "precision": self._precision,
                "qwen_language": qwen_lang,
                "emotion_profile": profile,
                "character_id": request.character_id,
                "speaker_id": request.speaker_id,
                "reference_audio_path": request.reference_audio_path,
            },
        )

    def capabilities(self) -> dict[str, Any]:
        custom_voice = self.is_custom_voice
        return {
            "engine": "qwen3",
            "model_id": self._loaded_model_id or self.spec.model_id,
            "supported_models": list(SUPPORTED_QWEN3_TTS_MODELS),
            "native_languages": list(QWEN3_NATIVE_LANGUAGES),
            "cross_lingual_languages": ["id"],
            "voice_cloning": True,
            "emotion_instruct": custom_voice,
            "base_vs_customvoice_note": (
                "CustomVoice supports natural-language `instruct` emotion/delivery conditioning with preset speakers; "
                "Base models rely purely on reference-audio voice cloning without text `instruct`."
            ),
            "limitations": [
                "Indonesian ('id') is NOT natively trained on Qwen3-TTS (native: zh, en, ja, ko, de, fr, ru, pt, es, it); "
                "Indonesian synthesis uses cross-lingual zero-shot transfer.",
                (
                    "Current model is a Base variant: emotion & delivery rely on reference audio prosody rather than "
                    "VoiceDesign/CustomVoice text `instruct`."
                    if not custom_voice
                    else "Current model is CustomVoice: supports text `instruct` conditioning; preset speakers apply unless voice cloning is forced."
                ),
            ],
        }

    def unload(self) -> None:
        self._voice_prompt_cache.clear()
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
                elif hasattr(self._model, "to"):
                    self._model.to("cpu")
            except Exception as exc:
                logger.warning("Qwen3-TTS unload warning: %s", exc)
            self._model = None
        self._device = None
        self._is_loaded = False
        force_release_cuda_memory(self._device_index)
