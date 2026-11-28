"""Pipeline stage protocol and shared job context."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from app.config import Settings
from app.core.exceptions import JobCancelledError
from app.core.hardware import HardwareMonitor
from app.core.model_manager import ModelManager
from app.db.database import Database


@dataclass
class StageResult:
    status: str = "completed"  # "completed" | "skipped"
    output_path: Path | None = None
    model_used: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


class JobPaths:
    """Deterministic disk layout for one job's inputs, audio, intermediate stages, and exports."""

    def __init__(self, storage_dir: Path, job_id: str):
        self.root = storage_dir / "jobs" / job_id
        self.input_dir = self.root / "input"
        self.audio_dir = self.root / "audio"
        self.chunks_dir = self.root / "audio" / "chunks"
        self.dubbing_dir = self.root / "audio" / "dubbing"
        self.stages_dir = self.root / "stages"
        self.exports_dir = self.root / "exports"
        self.logs_dir = self.root / "logs"

    def ensure_dirs(self) -> None:
        for d in (
            self.input_dir,
            self.audio_dir,
            self.chunks_dir,
            self.dubbing_dir,
            self.stages_dir,
            self.exports_dir,
            self.logs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def metadata_file(self) -> Path:
        return self.input_dir / "metadata.json"

    @property
    def original_audio_16k(self) -> Path:
        return self.audio_dir / "original_16k.wav"

    @property
    def original_audio_44k(self) -> Path:
        return self.audio_dir / "original_44k.wav"

    @property
    def preprocessed_audio_16k(self) -> Path:
        return self.audio_dir / "preprocessed_16k.wav"

    @property
    def separated_dialogue_16k(self) -> Path:
        return self.audio_dir / "dialogue_separated_16k.wav"

    @property
    def separated_music_16k(self) -> Path:
        return self.audio_dir / "music_separated_16k.wav"

    @property
    def separated_roformer_16k(self) -> Path:
        return self.audio_dir / "roformer_vocals_16k.wav"

    @property
    def separation_analysis_file(self) -> Path:
        return self.stages_dir / "separation_analysis.json"

    @property
    def preview_video_h264(self) -> Path:
        return self.audio_dir / "preview_h264.mp4"

    @property
    def vad_segments_file(self) -> Path:
        return self.stages_dir / "vad_segments.json"

    @property
    def asr_raw_file(self) -> Path:
        return self.stages_dir / "asr_raw.json"

    @property
    def aligned_file(self) -> Path:
        return self.stages_dir / "aligned.json"

    @property
    def diarization_file(self) -> Path:
        return self.stages_dir / "diarization.json"

    @property
    def translation_raw_file(self) -> Path:
        return self.stages_dir / "translation_raw.json"

    @property
    def subtitles_working_file(self) -> Path:
        return self.stages_dir / "subtitles_working.json"

    @property
    def tiger_stems_dir(self) -> Path:
        return self.audio_dir / "stems" / "tiger"

    @property
    def tiger_dialogue_44k(self) -> Path:
        return self.tiger_stems_dir / "dialogue_separated.wav"

    @property
    def tiger_music_44k(self) -> Path:
        return self.tiger_stems_dir / "tiger_music.wav"

    @property
    def tiger_sfx_44k(self) -> Path:
        return self.tiger_stems_dir / "tiger_sfx.wav"

    @property
    def roformer_stems_dir(self) -> Path:
        return self.audio_dir / "stems" / "roformer"

    @property
    def roformer_instrumental_44k(self) -> Path:
        return self.roformer_stems_dir / "roformer_instrumental.wav"

    @property
    def roformer_vocals_44k(self) -> Path:
        return self.roformer_stems_dir / "roformer_vocals.wav"

    @property
    def asr_diarized_file(self) -> Path:
        return self.stages_dir / "asr_diarized.json"

    @property
    def emotion_file(self) -> Path:
        return self.stages_dir / "emotion_analysis.json"

    @property
    def dubbed_dialogue_wav(self) -> Path:
        return self.dubbing_dir / "dubbed_dialogue.wav"

    @property
    def dubbed_audio_wav(self) -> Path:
        return self.exports_dir / "dubbed_mix.wav"

    @property
    def dubbing_manifest_file(self) -> Path:
        return self.stages_dir / "dubbing_manifest.json"

    def find_input_video(self) -> Path | None:
        if not self.input_dir.exists():
            return None
        ignored_suffixes = {".json", ".part", ".ytdl", ".tmp"}
        for p in sorted(self.input_dir.iterdir()):
            if p.is_file() and p.name != "metadata.json" and p.suffix.lower() not in ignored_suffixes:
                return p
        return None


@dataclass
class StageContext:
    job_id: str
    config: dict[str, Any]
    paths: JobPaths
    settings: Settings
    db: Database
    hardware: HardwareMonitor
    model_manager: ModelManager
    log_fn: Callable[[str, str, str], None]

    def log(self, message: str, *, stage: str, level: str = "INFO") -> None:
        self.log_fn(stage, level, message)

    def check_cancelled(self) -> None:
        if self.db.is_cancel_requested(self.job_id):
            raise JobCancelledError(f"Job {self.job_id} was cancelled.")


def write_json_atomic(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def format_eta(seconds: float | None) -> str:
    """Format remaining seconds cleanly as e.g. '45s', '4m 12s', or '1h 05m'."""
    if seconds is None or seconds < 0:
        return "?"
    secs = int(round(seconds))
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h {mins:02d}m"


class PipelineStage(ABC):
    """Independent, replaceable pipeline stage."""

    name: str = ""

    def should_skip(self, ctx: StageContext) -> bool:
        return False

    @abstractmethod
    def run(self, ctx: StageContext) -> StageResult:
        """Execute this stage, persist outputs to disk, and return StageResult."""
