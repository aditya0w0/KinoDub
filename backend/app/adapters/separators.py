"""Optional Dialogue & Music Source Separation Adapters (TIGER-DnR & BS-RoFormer)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from app.adapters.base import BaseSeparatorAdapter
from app.core.exceptions import ModelLoadError
from app.core.model_manager import ModelSpec

logger = logging.getLogger(__name__)


class TigerDnRSeparatorAdapter(BaseSeparatorAdapter):
    """
    Dialogue separation adapter backed by TIGER-DnR / DBS-TIGER-DnR.
    Separates cinematic soundtrack into speech/dialogue, music, and SFX stems
    using chunked inference to keep peak VRAM bounded on RTX 4070.
    """

    def __init__(self, spec: ModelSpec):
        super().__init__(spec)
        self._model: Any = None
        self._separate_fn: Any = None
        self._device: str | None = None

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        model_id = cfg.get("model_id", self.spec.model_id)
        try:
            from dbs.engine import separate
            from dbs.models import DBSTIGER
        except ImportError as exc:
            raise ModelLoadError(
                "TIGER-DnR package ('dbs' from JusperLee/Dynamic-Band-Splitting) is not installed. "
                "Install it to enable Dialogue Separation, or disable source separation in job settings."
            ) from exc

        logger.info("Loading TIGER-DnR '%s' on %s", model_id, device)
        self._model = DBSTIGER.from_pretrained(model_id).to(device).eval()
        self._separate_fn = separate
        self._device = device
        self._is_loaded = True

    def separate(
        self,
        audio_path: Path,
        output_dir: Path,
        *,
        progress_callback: Any | None = None,
    ) -> dict[str, Path]:
        if not self._is_loaded or self._model is None:
            raise RuntimeError("TigerDnRSeparatorAdapter is not loaded.")

        import math
        import time
        import torch

        output_dir.mkdir(parents=True, exist_ok=True)
        audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        del audio
        total_samples = len(mono)

        # Bounded outer window (60s with 2s overlap) keeps GPU VRAM constant even for 60+ min videos
        window_samples = int(sr * 60)
        overlap_samples = int(sr * 2)
        step_samples = max(sr * 10, window_samples - overlap_samples)
        total_chunks = (
            1
            if total_samples <= window_samples
            else 1 + math.ceil(max(0, total_samples - window_samples) / step_samples)
        )

        out_music = np.zeros(total_samples, dtype=np.float32)
        out_sfx = np.zeros(total_samples, dtype=np.float32)
        out_dialogue = np.zeros(total_samples, dtype=np.float32)
        weight_acc = np.zeros(total_samples, dtype=np.float32)

        t0 = time.monotonic()
        if progress_callback is not None:
            progress_callback(0, total_chunks, 0.0)

        start = 0
        chunk_idx = 0
        while start < total_samples:
            end = min(total_samples, start + window_samples)
            chunk_np = np.ascontiguousarray(mono[start:end])
            chunk_len = len(chunk_np)

            chunk_tensor = torch.from_numpy(chunk_np).view(1, 1, -1).to(self._device)
            with torch.inference_mode():
                stems = self._separate_fn(
                    self._model,
                    chunk_tensor,
                    {"mode": "chunked", "chunk_seconds": 6.0, "hop_seconds": 3.0},
                    sample_rate=sr,
                )[0]
                music_np = stems[0].detach().cpu().numpy().reshape(-1)[:chunk_len]
                sfx_np = stems[1].detach().cpu().numpy().reshape(-1)[:chunk_len]
                dial_np = stems[2].detach().cpu().numpy().reshape(-1)[:chunk_len]

            del chunk_tensor, stems

            # Linear crossfade weights on overlap boundaries
            w = np.ones(chunk_len, dtype=np.float32)
            if start > 0 and overlap_samples > 0:
                fade_in = min(overlap_samples, chunk_len)
                w[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
            if end < total_samples and overlap_samples > 0:
                fade_out = min(overlap_samples, chunk_len)
                w[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

            out_music[start:end] += music_np * w
            out_sfx[start:end] += sfx_np * w
            out_dialogue[start:end] += dial_np * w
            weight_acc[start:end] += w

            chunk_idx += 1
            if progress_callback is not None:
                progress_callback(chunk_idx, total_chunks, time.monotonic() - t0)

            if end >= total_samples:
                break
            start += step_samples

        safe_weights = np.maximum(weight_acc, 1e-6)
        out_music /= safe_weights
        out_sfx /= safe_weights
        out_dialogue /= safe_weights

        music_path = output_dir / "tiger_music.wav"
        sfx_path = output_dir / "tiger_sfx.wav"
        dialogue_path = output_dir / "dialogue_separated.wav"

        # Use 64-bit RF64 WAV for >3.5 GB stems so 7-19h episodes never wrap at 32-bit RIFF 4 GB cap
        wav_fmt = "RF64" if (len(out_music) * 2) > 3_500_000_000 else "WAV"
        sf.write(str(music_path), out_music, sr, format=wav_fmt, subtype="PCM_16")
        sf.write(str(sfx_path), out_sfx, sr, format=wav_fmt, subtype="PCM_16")
        sf.write(str(dialogue_path), out_dialogue, sr, format=wav_fmt, subtype="PCM_16")
        del mono, out_music, out_sfx, out_dialogue, weight_acc

        return {
            "dialogue": dialogue_path,
            "music": music_path,
            "sfx": sfx_path,
        }

    def unload(self) -> None:
        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception:
                pass
            self._model = None
        self._separate_fn = None
        self._device = None
        self._is_loaded = False


class BSRoFormerSeparatorAdapter(BaseSeparatorAdapter):
    """Optional music/vocal separation adapter backed by BS-RoFormer (via audio-separator)."""

    def __init__(self, spec: ModelSpec, models_dir: Path):
        super().__init__(spec)
        self.models_dir = models_dir / "bs-roformer"
        self._separator: Any = None

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        import os
        from app.config import get_settings

        cfg = config or {}
        checkpoint = cfg.get("checkpoint", self.spec.model_id)

        # Ensure FFmpeg's bin directory is on PATH (audio-separator runs bare `ffmpeg -version`)
        ffmpeg_bin = Path(get_settings().resolved_ffmpeg())
        if ffmpeg_bin.exists():
            ff_dir = str(ffmpeg_bin.parent)
            cur_path = os.environ.get("PATH", "")
            if ff_dir.lower() not in cur_path.lower():
                os.environ["PATH"] = f"{ff_dir}{os.pathsep}{cur_path}"

        try:
            from audio_separator.separator import Separator
        except ImportError as exc:
            raise ModelLoadError(
                f"BS-RoFormer dependency missing ({exc}). Run: pip install audio-separator onnxruntime-gpu"
            ) from exc

        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._separator = Separator(
            model_file_dir=str(self.models_dir),
            output_format="WAV",
            use_autocast=device.startswith("cuda"),
        )
        self._separator.load_model(model_filename=checkpoint)
        self._is_loaded = True

    def separate(
        self,
        audio_path: Path,
        output_dir: Path,
        *,
        progress_callback: Any | None = None,
    ) -> dict[str, Path]:
        if not self._is_loaded or self._separator is None:
            raise RuntimeError("BSRoFormerSeparatorAdapter is not loaded.")

        import shutil
        import tempfile
        import time
        import torch

        output_dir.mkdir(parents=True, exist_ok=True)
        canonical_vocals = output_dir / "roformer_vocals.wav"
        canonical_inst = output_dir / "roformer_instrumental.wav"

        def _separate_single(src_path: Path, dest_dir: Path) -> tuple[Path | None, Path | None]:
            self._separator.output_dir = str(dest_dir)
            model_inst = getattr(self._separator, "model_instance", None)
            if model_inst is not None and hasattr(model_inst, "output_dir"):
                model_inst.output_dir = str(dest_dir)
            with torch.inference_mode():
                out_files = self._separator.separate(str(src_path))
            paths: list[Path] = []
            for f in out_files:
                raw_p = Path(f)
                if raw_p.is_absolute() and raw_p.exists():
                    paths.append(raw_p)
                elif (dest_dir / raw_p.name).exists():
                    paths.append(dest_dir / raw_p.name)
                elif (Path.cwd() / raw_p.name).exists():
                    moved = dest_dir / raw_p.name
                    (Path.cwd() / raw_p.name).replace(moved)
                    paths.append(moved)
                else:
                    paths.append(dest_dir / f)
            voc_p: Path | None = None
            inst_p: Path | None = None
            for p in paths:
                lower = p.name.lower()
                if "vocal" in lower:
                    voc_p = p
                elif "instrumental" in lower or "music" in lower:
                    inst_p = p
            if voc_p is None and paths:
                voc_p = paths[0]
            return voc_p, inst_p

        info = sf.info(str(audio_path))
        sr = int(info.samplerate)
        total_frames = int(info.frames)
        dur_sec = total_frames / float(max(1, sr))
        chunk_sec = 600.0  # Stream 10-minute windows for long episodes to avoid RAM spikes & 4GB RIFF overflow

        if dur_sec <= chunk_sec + 5.0:
            if progress_callback:
                progress_callback(0, 1, 0.0)
            t0 = time.monotonic()
            voc_p, inst_p = _separate_single(audio_path, output_dir)
            result: dict[str, Path] = {}
            if voc_p is not None and voc_p.exists():
                if voc_p.resolve() != canonical_vocals.resolve():
                    voc_p.replace(canonical_vocals)
                result["dialogue"] = canonical_vocals
            if inst_p is not None and inst_p.exists():
                if inst_p.resolve() != canonical_inst.resolve():
                    inst_p.replace(canonical_inst)
                result["music"] = canonical_inst
            if progress_callback:
                progress_callback(1, 1, time.monotonic() - t0)
            return result

        # Long-episode chunked streaming (constant RAM + RF64 safe > 4GB)
        chunk_frames = int(round(chunk_sec * sr))
        n_chunks = max(1, int(np.ceil(total_frames / float(chunk_frames))))
        est_bytes = total_frames * 2 * 2
        wav_fmt = "RF64" if est_bytes > 3_500_000_000 else "WAV"
        tmp_voc = output_dir / "roformer_vocals.tmp.wav"
        tmp_inst = output_dir / "roformer_instrumental.tmp.wav"
        t0 = time.monotonic()
        if progress_callback:
            progress_callback(0, n_chunks, 0.0)

        with tempfile.TemporaryDirectory(prefix="pipe_roformer_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            with (
                sf.SoundFile(str(audio_path), mode="r") as in_sf,
                sf.SoundFile(str(tmp_voc), mode="w", samplerate=sr, channels=2, subtype="PCM_16", format=wav_fmt) as v_sf,
                sf.SoundFile(str(tmp_inst), mode="w", samplerate=sr, channels=2, subtype="PCM_16", format=wav_fmt) as i_sf,
            ):
                for idx in range(n_chunks):
                    raw = in_sf.read(chunk_frames, dtype="float32", always_2d=True)
                    if raw.shape[0] == 0:
                        break
                    if raw.shape[1] == 1:
                        raw = np.repeat(raw, 2, axis=1)
                    elif raw.shape[1] > 2:
                        raw = raw[:, :2]
                    chunk_in = tmp_dir / f"chunk_{idx:04d}.wav"
                    chunk_out = tmp_dir / f"out_{idx:04d}"
                    chunk_out.mkdir(parents=True, exist_ok=True)
                    sf.write(str(chunk_in), raw, sr, subtype="PCM_16")
                    voc_c, inst_c = _separate_single(chunk_in, chunk_out)
                    n_exp = raw.shape[0]
                    for src_c, dst_sf in ((voc_c, v_sf), (inst_c, i_sf)):
                        if src_c is not None and src_c.exists():
                            arr, c_sr = sf.read(str(src_c), dtype="float32", always_2d=True)
                            if arr.shape[1] == 1:
                                arr = np.repeat(arr, 2, axis=1)
                            elif arr.shape[1] > 2:
                                arr = arr[:, :2]
                            if arr.shape[0] < n_exp:
                                arr = np.pad(arr, ((0, n_exp - arr.shape[0]), (0, 0)))
                            elif arr.shape[0] > n_exp:
                                arr = arr[:n_exp]
                            dst_sf.write(np.clip(arr, -1.0, 1.0))
                        else:
                            dst_sf.write(np.zeros((n_exp, 2), dtype=np.float32))
                    chunk_in.unlink(missing_ok=True)
                    shutil.rmtree(chunk_out, ignore_errors=True)
                    if progress_callback:
                        progress_callback(idx + 1, n_chunks, time.monotonic() - t0)

        tmp_voc.replace(canonical_vocals)
        tmp_inst.replace(canonical_inst)
        return {"dialogue": canonical_vocals, "music": canonical_inst}

    def unload(self) -> None:
        if self._separator is not None:
            try:
                if hasattr(self._separator, "model_instance"):
                    mi = getattr(self._separator, "model_instance", None)
                    if mi is not None and hasattr(mi, "to"):
                        mi.to("cpu")
                    self._separator.model_instance = None
            except Exception:
                pass
            self._separator = None
        self._is_loaded = False
