"""
VRAM Benchmarking Utility — RTX 4070 GPU Resource Policy.

Benchmarks ACTUAL peak VRAM (both PyTorch allocator peak and NVML device delta)
across precisions (bfloat16 / float16) and confirms deterministic VRAM release
after unloading. Never silently falls back to CPU.

Usage:
    python backend/scripts/benchmark_vram.py --model qwen3-asr-1.7b --precisions bfloat16 float16
    python backend/scripts/benchmark_vram.py --model sensevoice-small --precisions float16
    python backend/scripts/benchmark_vram.py --gguf "~/.cache/pipe-models/gguf/Qwen3-8B-Q4_K_M.gguf"
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.registry import build_model_manager
from app.config import get_settings
from app.core.hardware import HardwareMonitor


def _make_dummy_wav(seconds: float = 10.0, sr: int = 16000) -> Path:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    wave = 0.05 * np.sin(2.0 * np.pi * 220.0 * t)
    tmp = Path(tempfile.mktemp(suffix=".wav"))
    sf.write(str(tmp), wave, sr)
    return tmp


def benchmark_model(model_key: str, precisions: list[str], audio_path: Path | None, gguf_path: str | None) -> list[dict]:
    import torch

    settings = get_settings()
    hw = HardwareMonitor(
        device_index=settings.cuda_device_index,
        vram_safety_margin_mb=settings.vram_safety_margin_mb,
        storage_path=settings.resolved_storage_dir(),
    )
    hw.ensure_cuda_available()  # Strict: fail if CUDA unavailable
    torch.cuda.init()
    torch.cuda.set_device(settings.cuda_device_index)
    mm = build_model_manager(settings, hw)

    results = []
    created_dummy = False
    if audio_path is None and model_key != "translator-gguf":
        audio_path = _make_dummy_wav(10.0)
        created_dummy = True

    try:
        for precision in precisions:
            torch.cuda.reset_peak_memory_stats(settings.cuda_device_index)
            before = hw.snapshot()
            t0 = time.perf_counter()

            cfg = {"precision": precision}
            if gguf_path:
                cfg["model_path"] = gguf_path

            with mm.acquire(model_key, stage_name="benchmark", config=cfg) as adapter:
                load_sec = time.perf_counter() - t0
                after_load = hw.snapshot()
                t1 = time.perf_counter()

                if model_key == "translator-gguf":
                    _ = adapter.translate_batch(
                        [{"index": 0, "text": "你别走，我有话跟你说！"}],
                        source_lang="zh",
                        target_lang="id",
                    )
                elif hasattr(adapter, "transcribe_chunk"):
                    _ = adapter.transcribe_chunk(str(audio_path), language="zh")
                elif hasattr(adapter, "align"):
                    _ = adapter.align(str(audio_path), "测试音频对齐", language="zh")

                infer_sec = time.perf_counter() - t1
                peak_torch_mb = round(torch.cuda.max_memory_allocated(settings.cuda_device_index) / (1024 * 1024), 1)
                peak_nvml_used_mb = hw.snapshot().vram_used_mb

            after_unload = hw.snapshot()
            leaked_mb = round(after_unload.vram_used_mb - before.vram_used_mb, 1)

            row = {
                "model_key": model_key,
                "precision": precision,
                "gpu_name": before.gpu_name,
                "vram_total_mb": before.vram_total_mb,
                "vram_used_before_mb": before.vram_used_mb,
                "vram_used_after_load_mb": after_load.vram_used_mb,
                "vram_used_peak_nvml_mb": peak_nvml_used_mb,
                "vram_delta_nvml_mb": round(peak_nvml_used_mb - before.vram_used_mb, 1),
                "torch_peak_allocated_mb": peak_torch_mb,
                "vram_used_after_unload_mb": after_unload.vram_used_mb,
                "residual_after_unload_mb": leaked_mb,
                "load_time_sec": round(load_sec, 2),
                "infer_time_sec": round(infer_sec, 2),
                "fits_with_safety_margin": (before.vram_total_mb - peak_nvml_used_mb) >= settings.vram_safety_margin_mb,
            }
            results.append(row)
            print(json.dumps(row, indent=2, ensure_ascii=False))
    finally:
        if created_dummy and audio_path and audio_path.exists():
            audio_path.unlink(missing_ok=True)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark peak VRAM for registered models on local GPU.")
    parser.add_argument("--model", default="qwen3-asr-1.7b", help="Registered model key")
    parser.add_argument("--precisions", nargs="+", default=["bfloat16", "float16"], help="Precisions to test")
    parser.add_argument("--audio", type=Path, default=None, help="Optional WAV audio file for ASR/Aligner test")
    parser.add_argument("--gguf", type=str, default=None, help="Path to GGUF file (sets --model translator-gguf)")
    args = parser.parse_args()

    model_key = "translator-gguf" if args.gguf else args.model
    precisions = ["gguf"] if args.gguf else args.precisions
    benchmark_model(model_key, precisions, args.audio, args.gguf)


if __name__ == "__main__":
    main()
