"""Domain-specific exceptions for the modular video translation pipeline."""

from __future__ import annotations


class PipelineError(Exception):
    """Base error for pipeline failures."""

    def __init__(self, message: str, *, recoverable: bool = True, code: str = "PIPELINE_ERROR"):
        super().__init__(message)
        self.recoverable = recoverable
        self.code = code


class CUDAUnavailableError(PipelineError):
    """Raised when CUDA is required by policy and unavailable (no silent CPU fallback)."""

    def __init__(self, message: str):
        super().__init__(message, recoverable=False, code="CUDA_UNAVAILABLE")


class InsufficientVRAMError(PipelineError):
    """Raised when available GPU VRAM minus safety margin is below model requirement."""

    def __init__(self, message: str):
        super().__init__(message, recoverable=True, code="INSUFFICIENT_VRAM")


class GPUOutOfMemoryError(PipelineError):
    """Raised when CUDA runs out of memory during model load or inference."""

    def __init__(self, message: str):
        super().__init__(message, recoverable=True, code="CUDA_OOM")


class InsufficientDiskSpaceError(PipelineError):
    """Raised when free disk space is below the configured safety threshold."""

    def __init__(self, message: str):
        super().__init__(message, recoverable=True, code="INSUFFICIENT_DISK")


class InvalidMediaError(PipelineError):
    """Raised for unsupported or corrupted media files."""

    def __init__(self, message: str):
        super().__init__(message, recoverable=False, code="INVALID_MEDIA")


class MissingAudioStreamError(PipelineError):
    """Raised when the uploaded video contains no audio stream."""

    def __init__(self, message: str):
        super().__init__(message, recoverable=False, code="MISSING_AUDIO_STREAM")


class ModelLoadError(PipelineError):
    """Raised when downloading or loading model weights fails."""

    def __init__(self, message: str):
        super().__init__(message, recoverable=True, code="MODEL_LOAD_ERROR")


class TranslationError(PipelineError):
    """Raised when translation inference or output parsing fails."""

    def __init__(self, message: str):
        super().__init__(message, recoverable=True, code="TRANSLATION_ERROR")


class JobCancelledError(PipelineError):
    """Raised when a user cancels an active job."""

    def __init__(self, message: str = "Job was cancelled by user."):
        super().__init__(message, recoverable=False, code="JOB_CANCELLED")
