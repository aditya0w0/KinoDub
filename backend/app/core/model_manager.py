"""Centralized GPU Model Manager with strict sequential loading and deterministic VRAM release."""

from __future__ import annotations

import gc
import logging
import threading
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterator

from app.core.exceptions import (
    CUDAUnavailableError,
    GPUOutOfMemoryError,
    InsufficientVRAMError,
    ModelLoadError,
)
from app.core.hardware import HardwareMonitor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a registered AI model adapter."""

    key: str
    display_name: str
    category: str  # "asr" | "aligner" | "translator" | "separator" | "diarization"
    model_id: str
    estimated_vram_mb: int
    requires_gpu: bool = True
    default_precision: str = "bfloat16"
    description: str = ""
    phase: int = 1
    role: str = ""  # e.g. "primary", "secondary", "lightweight", "optional"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelStatus:
    """Live state of the ModelManager exposed to the dashboard."""

    state: str = "idle"  # "idle" | "loading" | "loaded" | "unloading" | "error"
    active_model_key: str | None = None
    active_model_name: str | None = None
    active_stage: str | None = None
    device: str | None = None
    precision: str | None = None
    vram_before_load_mb: float | None = None
    vram_after_load_mb: float | None = None
    vram_after_unload_mb: float | None = None
    last_error: str | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ManagedModelAdapter(ABC):
    """Base lifecycle interface for every AI model managed by ModelManager."""

    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @abstractmethod
    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        """Allocate and load model weights onto the target device."""

    @abstractmethod
    def unload(self) -> None:
        """
        Release ALL references to model weights, tokenizers, processors,
        inference pipelines, KV caches, and GPU tensors.
        """


StatusCallback = Callable[[ModelStatus], None]


def force_release_cuda_memory(device_index: int = 0) -> None:
    """Run thorough Python GC and PyTorch CUDA allocator cleanup after all refs are dropped."""
    gc.collect()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            with torch.cuda.device(device_index):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
                # Second pass after synchronize() frees blocks pinned by async CUDA stream events
                gc.collect()
                torch.cuda.empty_cache()
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("CUDA cache release warning: %s", exc)


class ModelManager:
    """
    Centralized VRAM-aware Model Manager.

    Guarantees:
    - Single GPU inference queue (strictly sequential loading by default).
    - Never silently falls back to CPU when require_cuda=True.
    - Checks live free VRAM against (estimated_vram_mb + safety_margin_mb) before loading.
    - Deterministically unloads models and verifies VRAM availability after every stage.
    """

    def __init__(
        self,
        hardware: HardwareMonitor,
        *,
        require_cuda: bool = True,
        vram_safety_margin_mb: int = 2048,
        default_precision: str = "bfloat16",
        status_callback: StatusCallback | None = None,
    ):
        self.hardware = hardware
        self.require_cuda = require_cuda
        self.vram_safety_margin_mb = vram_safety_margin_mb
        self.default_precision = default_precision
        self._status_callback = status_callback

        self._gpu_lock = threading.RLock()
        self._registry: dict[str, tuple[ModelSpec, Callable[[ModelSpec], ManagedModelAdapter]]] = {}
        self._active_adapter: ManagedModelAdapter | None = None
        self._status = ModelStatus()

    def register(
        self,
        spec: ModelSpec,
        factory: Callable[[ModelSpec], ManagedModelAdapter],
    ) -> None:
        self._registry[spec.key] = (spec, factory)

    def has_model(self, model_key: str) -> bool:
        return model_key in self._registry

    @property
    def registry(self) -> dict[str, tuple[ModelSpec, Callable[[ModelSpec], ManagedModelAdapter]]]:
        return self._registry

    def list_models(self, category: str | None = None) -> list[dict[str, Any]]:
        items = [spec.to_dict() for spec, _ in self._registry.values()]
        if category:
            items = [i for i in items if i["category"] == category]
        return items

    def get_spec(self, model_key: str) -> ModelSpec:
        if model_key not in self._registry:
            raise ModelLoadError(f"Unknown model key '{model_key}'. Registered: {sorted(self._registry)}")
        return self._registry[model_key][0]

    def get_status(self) -> ModelStatus:
        return ModelStatus(**self._status.to_dict())

    def _emit_status(self, **updates: Any) -> None:
        for k, v in updates.items():
            setattr(self._status, k, v)
        self._status.updated_at = datetime.now(timezone.utc).isoformat()
        if self._status_callback:
            try:
                self._status_callback(self.get_status())
            except Exception as exc:
                logger.warning("Model status callback failed: %s", exc)

    def _resolve_device(self, spec: ModelSpec, config: dict[str, Any] | None) -> str:
        explicit_device = (config or {}).get("device")
        if explicit_device == "cpu":
            return "cpu"
        if not spec.requires_gpu:
            return explicit_device or "cpu"
        if self.require_cuda:
            # Strict policy: NEVER silently fall back to CPU.
            return self.hardware.ensure_cuda_available()
        # Only allowed if user explicitly disabled require_cuda in config
        try:
            return self.hardware.ensure_cuda_available()
        except CUDAUnavailableError:
            return "cpu"

    def _check_vram_preflight(self, spec: ModelSpec, device: str, config: dict[str, Any] | None) -> float:
        if not device.startswith("cuda"):
            return 0.0
        free_mb, total_mb = self.hardware.get_free_vram_mb()
        est_mb = float((config or {}).get("estimated_vram_mb", spec.estimated_vram_mb))
        required_total_mb = est_mb + float(self.vram_safety_margin_mb)
        if free_mb < required_total_mb:
            raise InsufficientVRAMError(
                f"Insufficient GPU VRAM to load '{spec.display_name}'. "
                f"Available: {free_mb:.0f} MiB / {total_mb:.0f} MiB, "
                f"Estimated model need: {est_mb:.0f} MiB + safety margin {self.vram_safety_margin_mb} MiB "
                f"= {required_total_mb:.0f} MiB required. "
                f"Close other GPU applications, lower VRAM_SAFETY_MARGIN_MB, or choose a smaller model."
            )
        return free_mb

    def unload_active(self) -> float:
        """Deterministically unload any currently resident model and release GPU memory."""
        with self._gpu_lock:
            adapter = self._active_adapter
            if adapter is None:
                free_mb, _ = self.hardware.get_free_vram_mb()
                return free_mb

            model_key = adapter.spec.key
            model_name = adapter.spec.display_name
            logger.info("Unloading active model '%s' (%s)...", model_key, model_name)
            self._emit_status(state="unloading")

            try:
                adapter.unload()
            except Exception as exc:
                logger.exception("Error while calling adapter.unload() for '%s': %s", model_key, exc)
            finally:
                # Drop ALL references to the adapter object before GC + CUDA cache purge
                self._active_adapter = None
                del adapter
                force_release_cuda_memory(self.hardware.device_index)
                time.sleep(0.05)
                free_after_mb, total_mb = self.hardware.get_free_vram_mb()
                logger.info(
                    "Model '%s' unloaded. Verified GPU free VRAM: %.0f / %.0f MiB.",
                    model_key,
                    free_after_mb,
                    total_mb,
                )
                self._emit_status(
                    state="idle",
                    active_model_key=None,
                    active_model_name=None,
                    active_stage=None,
                    device=None,
                    precision=None,
                    vram_after_unload_mb=free_after_mb,
                )
                return free_after_mb

    @contextmanager
    def acquire(
        self,
        model_key: str,
        *,
        stage_name: str,
        config: dict[str, Any] | None = None,
    ) -> Iterator[ManagedModelAdapter]:
        """
        Acquire exclusive GPU access for a single model, load it, yield it to the stage,
        and ALWAYS unload + release GPU VRAM on exit.
        """
        if model_key not in self._registry:
            raise ModelLoadError(f"Model '{model_key}' is not registered in ModelManager.")

        spec, factory = self._registry[model_key]
        runtime_config = dict(config or {})
        precision = runtime_config.setdefault("precision", spec.default_precision or self.default_precision)

        with self._gpu_lock:
            # Step 1: Ensure no previous model remains in VRAM
            if self._active_adapter is not None:
                self.unload_active()

            # Step 2: Enforce strict CUDA policy & preflight VRAM check
            device = self._resolve_device(spec, runtime_config)
            free_before_mb = self._check_vram_preflight(spec, device, runtime_config)

            self._emit_status(
                state="loading",
                active_model_key=spec.key,
                active_model_name=spec.display_name,
                active_stage=stage_name,
                device=device,
                precision=precision,
                vram_before_load_mb=free_before_mb,
                vram_after_load_mb=None,
                last_error=None,
            )

            adapter = factory(spec)
            try:
                logger.info(
                    "Loading model '%s' (%s) for stage '%s' on %s (precision=%s, free_vram=%.0f MiB)",
                    spec.key,
                    spec.model_id,
                    stage_name,
                    device,
                    precision,
                    free_before_mb,
                )
                adapter.load(device=device, config=runtime_config)
                self._active_adapter = adapter
                free_after_load_mb, _ = self.hardware.get_free_vram_mb()
                self._emit_status(
                    state="loaded",
                    vram_after_load_mb=free_after_load_mb,
                )
            except Exception as exc:
                # Immediately purge any partially allocated tensors on load failure / OOM
                try:
                    adapter.unload()
                except Exception:
                    pass
                self._active_adapter = None
                del adapter
                force_release_cuda_memory(self.hardware.device_index)

                is_oom = self._is_cuda_oom(exc)
                err_msg = (
                    f"CUDA Out of Memory while loading '{spec.display_name}' on {device}: {exc}"
                    if is_oom
                    else f"Failed to load model '{spec.display_name}' ({spec.model_id}): {exc}"
                )
                self._emit_status(
                    state="error",
                    active_model_key=None,
                    active_model_name=None,
                    active_stage=None,
                    last_error=err_msg,
                )
                if is_oom:
                    raise GPUOutOfMemoryError(err_msg) from exc
                if isinstance(exc, (CUDAUnavailableError, InsufficientVRAMError, ModelLoadError)):
                    raise
                raise ModelLoadError(err_msg) from exc

            try:
                yield adapter
            except Exception as exc:
                if self._is_cuda_oom(exc):
                    err_msg = f"CUDA Out of Memory during inference with '{spec.display_name}': {exc}"
                    self._emit_status(last_error=err_msg)
                    raise GPUOutOfMemoryError(err_msg) from exc
                raise
            finally:
                # Step 3: Drop local ref, release weights, clear GC, flush CUDA cache, verify free VRAM
                del adapter
                self.unload_active()

    @staticmethod
    def _is_cuda_oom(exc: BaseException) -> bool:
        try:
            import torch

            if isinstance(exc, torch.cuda.OutOfMemoryError):
                return True
        except ImportError:
            pass
        msg = str(exc).lower()
        return "out of memory" in msg and ("cuda" in msg or "cublas" in msg or "vram" in msg)
