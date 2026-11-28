from __future__ import annotations

import os
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_binary(configured: str, name: str) -> str:
    """Resolve an external binary path without hardcoding machine-specific locations."""
    if configured:
        return configured
    found = shutil.which(name)
    if found:
        return found
    # Check WinGet Links on Windows (often updated in registry before shell restart)
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        winget_link = Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
        if winget_link.exists():
            return str(winget_link)
        winget_pkgs = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.exists():
            for match in winget_pkgs.glob(f"Gyan.FFmpeg*/**/bin/{name}.exe"):
                return str(match)
    if name == "llama-server":
        dl_llm = Path.home() / "Downloads" / "LLM" / "llama" / "llama-server.exe"
        if dl_llm.exists():
            return str(dl_llm)
    return name


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(REPO_ROOT / ".env"), str(REPO_ROOT / "backend" / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server & Worker
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    worker_poll_interval_sec: float = 1.0
    auto_start_worker: bool = False

    # Storage & External Model Paths
    storage_dir: Path = Field(default_factory=lambda: REPO_ROOT / "storage")
    db_path: Path = Field(default_factory=lambda: REPO_ROOT / "storage" / "app.db")
    laya_learner_dir: Path = Field(default_factory=lambda: REPO_ROOT / "data" / "laya_multilingual_learner")
    models_dir: Path = Field(default_factory=lambda: Path.home() / ".cache" / "pipe-models")
    hf_home: Path | None = None
    modelscope_cache: Path | None = None
    gguf_models_dir: Path | None = None

    # External binaries
    ffmpeg_path: str = ""
    ffprobe_path: str = ""

    # GPU Resource Policy
    require_cuda: bool = True
    cuda_device_index: int = 0
    vram_safety_margin_mb: int = 2048
    min_free_disk_gb: float = 5.0
    default_torch_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"

    # Model Defaults (Accuracy-First Dracin Stack)
    default_primary_asr_model: str = "qwen3-asr-1.7b"
    default_secondary_asr_model: str = "fun-asr-nano"
    default_lightweight_asr_model: str = "sensevoice-small"
    default_aligner_model: str = "qwen3-forced-aligner-0.6b"
    default_diarization_model: str = "nemotron-3-diarization"
    default_speaker_embedding_model: str = "campp-3dspeaker"
    default_emotion_model: str = "drama-emotion-hybrid"
    default_tts_model: str = "qwen3-tts-1.7b-custom"

    # GGUF Translation Defaults
    gguf_backend: Literal["auto", "llama_server", "ollama", "llama_cpp", "transformers_gguf"] = "auto"
    llama_server_path: str = ""
    ollama_base_url: str = "http://127.0.0.1:11434"
    default_gguf_model: str = ""
    checker_gguf_model: str = ""
    checker_reasoning_budget: int = 256
    gguf_n_ctx: int = 8192
    gguf_n_gpu_layers: int = -1
    gguf_n_cpu_moe: int = 6
    gguf_cache_type_k: str = "q8_0"
    gguf_cache_type_v: str = "q8_0"
    gguf_temperature: float = 0.2

    # VAD & Chunking Defaults (Tuned for tight lip-sync while preserving short interjections)
    vad_threshold: float = 0.35
    vad_min_speech_ms: int = 150
    vad_min_silence_ms: int = 300
    vad_speech_pad_ms: int = 80
    asr_chunk_max_sec: float = 28.0
    asr_chunk_overlap_sec: float = 1.5
    keep_lyrics: bool = False

    def resolved_storage_dir(self) -> Path:
        p = self.storage_dir
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        p.mkdir(parents=True, exist_ok=True)
        (p / "jobs").mkdir(parents=True, exist_ok=True)
        return p

    def resolved_db_path(self) -> Path:
        p = self.db_path
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def resolved_laya_learner_dir(self) -> Path:
        p = self.laya_learner_dir
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def resolved_characters_dir(self) -> Path:
        p = self.resolved_storage_dir() / "characters"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def resolved_models_dir(self) -> Path:
        p = self.models_dir.expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def resolved_hf_home(self) -> Path:
        p = (self.hf_home or (self.resolved_models_dir() / "huggingface")).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def resolved_modelscope_cache(self) -> Path:
        p = (self.modelscope_cache or (self.resolved_models_dir() / "modelscope")).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def resolved_gguf_dir(self) -> Path:
        p = (self.gguf_models_dir or (self.resolved_models_dir() / "gguf")).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def resolved_ffmpeg(self) -> str:
        return _resolve_binary(self.ffmpeg_path, "ffmpeg")

    def resolved_ffprobe(self) -> str:
        return _resolve_binary(self.ffprobe_path, "ffprobe")

    def resolved_llama_server(self) -> str:
        return _resolve_binary(self.llama_server_path, "llama-server")

    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def configure_model_cache_env(self) -> None:
        """Ensure HuggingFace, ModelScope, and FFmpeg PATH are configured cleanly."""
        os.environ["HF_HOME"] = str(self.resolved_hf_home())
        os.environ["MODELSCOPE_CACHE"] = str(self.resolved_modelscope_cache())
        ffmpeg_bin = Path(self.resolved_ffmpeg())
        if ffmpeg_bin.exists():
            ff_dir = str(ffmpeg_bin.parent)
            cur_path = os.environ.get("PATH", "")
            if ff_dir.lower() not in cur_path.lower():
                os.environ["PATH"] = f"{ff_dir}{os.pathsep}{cur_path}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.configure_model_cache_env()
    return settings
