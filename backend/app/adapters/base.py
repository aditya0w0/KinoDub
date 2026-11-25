"""Pluggable model adapter interfaces."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.core.model_manager import ManagedModelAdapter


@dataclass
class ASRChunkResult:
    text: str
    raw_text: str = ""
    language: str | None = None
    emotion: str | None = None
    events: list[str] = field(default_factory=list)
    confidence: float | None = None
    word_timestamps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AlignedToken:
    text: str
    start_ms: int
    end_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseASRAdapter(ManagedModelAdapter):
    """Interface for replaceable Chinese/multilingual ASR models."""

    @abstractmethod
    def transcribe_chunk(
        self,
        audio_path: str,
        *,
        language: str | None = "zh",
        hotwords: list[str] | None = None,
        context_prompt: str | None = None,
    ) -> ASRChunkResult:
        """Transcribe a single speech chunk (WAV file) and return text + metadata."""

    def transcribe_batch(
        self,
        audio_paths: list[str],
        *,
        language: str | None = "zh",
        hotwords: list[str] | None = None,
        context_prompt: str | None = None,
    ) -> list[ASRChunkResult]:
        """Transcribe a batch of speech chunks (override in adapters that support GPU batching)."""
        return [
            self.transcribe_chunk(p, language=language, hotwords=hotwords, context_prompt=context_prompt)
            for p in audio_paths
        ]


class BaseAlignerAdapter(ManagedModelAdapter):
    """Interface for forced alignment models operating on an existing transcript."""

    @abstractmethod
    def align(
        self,
        audio_path: str,
        text: str,
        *,
        language: str = "zh",
    ) -> list[AlignedToken]:
        """Align text characters/words against audio and return millisecond boundaries."""


class BaseTranslatorAdapter(ManagedModelAdapter):
    """Interface for context-aware Chinese -> Indonesian (and extensible) translators."""

    @abstractmethod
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
    ) -> list[dict[str, Any]]:
        """Translate a batch of segments while preserving narrative context and glossary terms."""


class BaseSeparatorAdapter(ManagedModelAdapter):
    """Interface for optional dialogue/music source separation (TIGER-DnR, BS-RoFormer)."""

    @abstractmethod
    def separate(
        self,
        audio_path: Path,
        output_dir: Path,
        *,
        progress_callback: Any | None = None,
    ) -> dict[str, Path]:
        """Separate stems and write WAV outputs to disk; return mapping e.g. {'dialogue': Path(...)}."""


class BaseDecisionAdapter(ManagedModelAdapter):
    """Interface for System 1 batched decision models (e.g., laya-multilingual)."""

    @abstractmethod
    def evaluate_segments_batch(
        self,
        states: list[dict[str, Any]],
        *,
        batch_size: int = 16,
    ) -> list[dict[str, Any]]:
        """Evaluate structured acoustic + ASR states in a single batched pass."""
