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


@dataclass
class DiarizationTurn:
    speaker_id: str
    start_ms: int
    end_ms: int
    confidence: float = 1.0
    is_overlap: bool = False
    overlap_speakers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OverlapInterval:
    start_ms: int
    end_ms: int
    speakers: list[str] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DiarizationResult:
    turns: list[DiarizationTurn] = field(default_factory=list)
    overlaps: list[OverlapInterval] = field(default_factory=list)
    speaker_changes: list[dict[str, Any]] = field(default_factory=list)
    speaker_ids: list[str] = field(default_factory=list)
    duration_ms: int = 0
    model_used: str | None = None
    backend: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turns": [t.to_dict() for t in self.turns],
            "overlaps": [o.to_dict() for o in self.overlaps],
            "speaker_changes": list(self.speaker_changes),
            "speaker_ids": list(self.speaker_ids),
            "duration_ms": self.duration_ms,
            "model_used": self.model_used,
            "backend": self.backend,
            "metadata": dict(self.metadata),
        }


class BaseDiarizationAdapter(ManagedModelAdapter):
    """Interface for speaker diarization models (e.g., NVIDIA Nemotron-3-Diarization)."""

    @abstractmethod
    def diarize(
        self,
        audio_path: Path | str,
        *,
        max_speakers: int = 8,
        min_speech_ms: int = 100,
    ) -> DiarizationResult:
        """Run diarization on 16 kHz mono audio and return 10ms-aligned turns & overlaps."""


@dataclass
class SpeakerEmbeddingResult:
    embedding: list[float]
    dim: int
    embedding_model: str
    embedding_version: str = "v1"
    quality_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseSpeakerEmbeddingAdapter(ManagedModelAdapter):
    """Interface for speaker embedding extractors (e.g., 3D-Speaker CAM++)."""

    @abstractmethod
    def extract_embedding(
        self,
        audio_input: Any,
        *,
        sample_rate: int = 16000,
    ) -> SpeakerEmbeddingResult:
        """Extract an L2-normalized speaker embedding vector from audio file path or mono PCM array."""


@dataclass
class EmotionAnalysisResult:
    speaker_id: str | None
    emotion: str = "neutral"
    intensity: float = 0.0
    delivery: str = "normal speech"
    confidence: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)
    fallback_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseEmotionAdapter(ManagedModelAdapter):
    """Interface for multimodal emotion and delivery analysis adapters."""

    @abstractmethod
    def analyze_segments(
        self,
        segments: list[dict[str, Any]],
        audio_path: Path | str | None,
        *,
        context_window: int = 2,
    ) -> list[EmotionAnalysisResult]:
        """Analyze emotion and vocal delivery for each dialogue segment using audio, transcript, and context."""


@dataclass
class TTSRequest:
    text: str
    language: str = "id"
    speaker_id: str | None = None
    character_id: str | None = None
    reference_audio_path: str | None = None
    reference_text: str | None = None
    emotion: str = "neutral"
    intensity: float = 0.5
    delivery: str = "normal speech"
    speed: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TTSResult:
    audio_path: Path
    sample_rate: int
    duration_sec: float
    rtf: float | None = None
    limitations: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["audio_path"] = str(self.audio_path)
        return data


class BaseTTSAdapter(ManagedModelAdapter):
    """Interface for pluggable zero-shot / expressive local TTS models."""

    @abstractmethod
    def synthesize(
        self,
        request: TTSRequest,
        output_path: Path,
    ) -> TTSResult:
        """Synthesize WAV audio for a single utterance into `output_path`."""

    @abstractmethod
    def map_emotion_instruction(
        self,
        emotion: str,
        intensity: float,
        delivery: str,
    ) -> dict[str, Any]:
        """Map canonical emotion & delivery metadata into model-specific conditioning instructions."""

    @abstractmethod
    def capabilities(self) -> dict[str, Any]:
        """Report supported languages, voice cloning, emotion/delivery coverage, and known limitations."""
