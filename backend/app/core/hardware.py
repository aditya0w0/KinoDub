"""Hardware detection and live GPU / VRAM / RAM / Disk monitoring."""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil

from app.core.exceptions import CUDAUnavailableError, InsufficientDiskSpaceError


@dataclass
class HardwareSnapshot:
    gpu_available: bool
    gpu_name: str | None
    cuda_version: str | None
    driver_version: str | None
    gpu_utilization_pct: float | None
    vram_total_mb: float
    vram_used_mb: float
    vram_free_mb: float
    vram_safety_margin_mb: float
    vram_usable_mb: float
    ram_total_gb: float
    ram_used_gb: float
    ram_free_gb: float
    ram_percent: float
    disk_total_gb: float
    disk_free_gb: float
    disk_percent: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HardwareMonitor:
    """Queries NVIDIA GPU telemetry (NVML + PyTorch), system RAM, and disk space."""

    def __init__(self, device_index: int = 0, vram_safety_margin_mb: int = 2048, storage_path: Path | None = None):
        self.device_index = device_index
        self.vram_safety_margin_mb = vram_safety_margin_mb
        self.storage_path = storage_path or Path.cwd()
        self._nvml_initialized = False

    def _try_nvml_stats(self) -> dict[str, Any] | None:
        try:
            import pynvml  # provided by nvidia-ml-py

            if not self._nvml_initialized:
                pynvml.nvmlInit()
                self._nvml_initialized = True

            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")

            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            driver = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(driver, bytes):
                driver = driver.decode("utf-8", errors="replace")
            cuda_driver_ver = pynvml.nvmlSystemGetCudaDriverVersion_v2()
            cuda_major = cuda_driver_ver // 1000
            cuda_minor = (cuda_driver_ver % 1000) // 10

            return {
                "gpu_name": name,
                "driver_version": driver,
                "cuda_version": f"{cuda_major}.{cuda_minor}",
                "gpu_utilization_pct": float(util.gpu),
                "vram_total_mb": round(mem.total / (1024 * 1024), 1),
                "vram_used_mb": round(mem.used / (1024 * 1024), 1),
                "vram_free_mb": round(mem.free / (1024 * 1024), 1),
            }
        except Exception:
            return None

    def _try_torch_cuda_stats(self) -> dict[str, Any] | None:
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device_index)
            used_bytes = total_bytes - free_bytes
            return {
                "gpu_name": torch.cuda.get_device_name(self.device_index),
                "cuda_version": torch.version.cuda,
                "driver_version": None,
                "gpu_utilization_pct": None,
                "vram_total_mb": round(total_bytes / (1024 * 1024), 1),
                "vram_used_mb": round(used_bytes / (1024 * 1024), 1),
                "vram_free_mb": round(free_bytes / (1024 * 1024), 1),
            }
        except Exception:
            return None

    def snapshot(self) -> HardwareSnapshot:
        gpu = self._try_nvml_stats() or self._try_torch_cuda_stats()
        gpu_available = gpu is not None
        vram_total = gpu["vram_total_mb"] if gpu else 0.0
        vram_used = gpu["vram_used_mb"] if gpu else 0.0
        vram_free = gpu["vram_free_mb"] if gpu else 0.0
        vram_usable = max(0.0, round(vram_free - self.vram_safety_margin_mb, 1)) if gpu else 0.0

        vm = psutil.virtual_memory()
        disk = shutil.disk_usage(self.storage_path)

        return HardwareSnapshot(
            gpu_available=gpu_available,
            gpu_name=gpu["gpu_name"] if gpu else None,
            cuda_version=gpu["cuda_version"] if gpu else None,
            driver_version=gpu["driver_version"] if gpu else None,
            gpu_utilization_pct=gpu["gpu_utilization_pct"] if gpu else None,
            vram_total_mb=vram_total,
            vram_used_mb=vram_used,
            vram_free_mb=vram_free,
            vram_safety_margin_mb=float(self.vram_safety_margin_mb),
            vram_usable_mb=vram_usable,
            ram_total_gb=round(vm.total / (1024**3), 2),
            ram_used_gb=round(vm.used / (1024**3), 2),
            ram_free_gb=round(vm.available / (1024**3), 2),
            ram_percent=round(vm.percent, 1),
            disk_total_gb=round(disk.total / (1024**3), 2),
            disk_free_gb=round(disk.free / (1024**3), 2),
            disk_percent=round((disk.used / disk.total) * 100.0, 1) if disk.total else 0.0,
        )

    def ensure_cuda_available(self) -> str:
        """Verify PyTorch CUDA is usable; never silently fall back to CPU."""
        try:
            import torch
        except ImportError as exc:
            raise CUDAUnavailableError(
                "PyTorch is not installed in the active virtual environment. Cannot run GPU inference."
            ) from exc

        if not torch.cuda.is_available():
            raise CUDAUnavailableError(
                "CUDA is unavailable in PyTorch (torch.cuda.is_available() == False). "
                "Policy forbids silent CPU fallback. Verify NVIDIA driver and CUDA PyTorch wheel."
            )
        if self.device_index >= torch.cuda.device_count():
            raise CUDAUnavailableError(
                f"Configured CUDA device index {self.device_index} does not exist "
                f"(detected {torch.cuda.device_count()} GPU(s))."
            )
        return f"cuda:{self.device_index}"

    def ensure_disk_space(self, min_free_gb: float, path: Path | None = None) -> float:
        target = path or self.storage_path
        target.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(target).free / (1024**3)
        if free_gb < min_free_gb:
            raise InsufficientDiskSpaceError(
                f"Insufficient disk space at {target}: {free_gb:.2f} GB free, "
                f"minimum required is {min_free_gb:.2f} GB."
            )
        return round(free_gb, 2)

    def get_free_vram_mb(self) -> tuple[float, float]:
        """Return (free_mb, total_mb) directly from CUDA or NVML."""
        stats = self._try_torch_cuda_stats() or self._try_nvml_stats()
        if not stats:
            return 0.0, 0.0
        return stats["vram_free_mb"], stats["vram_total_mb"]
