"""Stage 4: Dynamic Dual-Separation Cascade (TIGER-DnR -> BS-RoFormer) + Music Bleed Analysis."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from app.core.exceptions import JobCancelledError
from app.pipeline.base import (
    PipelineStage,
    StageContext,
    StageResult,
    format_eta,
    read_json,
    write_json_atomic,
)
from app.pipeline.stages.audio_extraction import run_ffmpeg_extract

DEFAULT_BLEED_RMS_THRESHOLD = 0.65
DEFAULT_HEAVY_LEAK_RMS_THRESHOLD = 1.15
DEFAULT_CLEAN_RMS_THRESHOLD = 0.35
DEFAULT_VAD_FLOOR_PROB = 0.20
DEFAULT_VAD_CLEAN_PROB = 0.55
VALID_SEPARATION_STRATEGIES = frozenset({"dynamic_cascade", "full_dual", "tiger_only", "roformer_only"})

_SILERO_CPU_MODEL: Any = None


def _get_silero_cpu_model() -> Any | None:
    """Lazy-load Silero VAD strictly on CPU (0 MB VRAM) for post-separation speech probability."""
    global _SILERO_CPU_MODEL
    if _SILERO_CPU_MODEL is not None:
        return _SILERO_CPU_MODEL
    try:
        from silero_vad import load_silero_vad

        _SILERO_CPU_MODEL = load_silero_vad()
        return _SILERO_CPU_MODEL
    except Exception:
        return None


def compute_spectral_features(samples: np.ndarray, sr: int) -> tuple[float, float]:
    """
    Compute (spectral_flatness, spectral_centroid_hz) on CPU using pure NumPy FFT.
    - spectral_flatness in [0, 1]: near 0 = tonal/harmonic (sustained OST/music), higher = noisy/fricative speech.
    - spectral_centroid_hz: center of mass of the power spectrum in Hz.
    """
    if samples.size < 64:
        return 0.0, 0.0
    # Use a Hann-windowed 512-point STFT average across the segment
    n_fft = 512
    hop = 256
    window = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / max(1, sr))

    if samples.size < n_fft:
        padded = np.zeros(n_fft, dtype=np.float32)
        padded[: samples.size] = samples
        frames = padded[None, :]
    else:
        num_frames = 1 + (samples.size - n_fft) // hop
        stride = samples.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            np.ascontiguousarray(samples, dtype=np.float32),
            shape=(num_frames, n_fft),
            strides=(hop * stride, stride),
        )

    spec = np.abs(np.fft.rfft(frames * window, axis=1))
    power = np.square(spec, dtype=np.float64) + 1e-12
    geo_mean = np.exp(np.mean(np.log(power), axis=1))
    arith_mean = np.mean(power, axis=1)
    flatness = float(np.mean(geo_mean / np.maximum(arith_mean, 1e-12)))

    mag_sum = np.sum(spec, axis=1) + 1e-12
    centroid = float(np.mean(np.sum(spec * freqs[None, :], axis=1) / mag_sum))
    return round(min(1.0, max(0.0, flatness)), 5), round(max(0.0, centroid), 1)


def compute_silero_speech_prob_cpu(samples_16k: np.ndarray, *, sr: int = 16000) -> float:
    """
    Evaluate Silero VAD speech probability strictly on CPU (0 MB VRAM) over a 16 kHz mono segment.
    Returns the 90th-percentile frame speech probability in [0.0, 1.0].
    """
    if samples_16k.size == 0:
        return 0.0
    model = _get_silero_cpu_model()
    if model is None:
        # Fallback proxy if silero_vad is unavailable
        rms = compute_audio_rms(samples_16k)
        return round(min(1.0, rms * 10.0), 4)

    import torch

    frame_len = 512 if sr == 16000 else 256
    probs: list[float] = []
    try:
        model.reset_states()
        with torch.no_grad():
            for off in range(0, len(samples_16k), frame_len):
                chunk = samples_16k[off : off + frame_len]
                if len(chunk) < frame_len:
                    pad = np.zeros(frame_len, dtype=np.float32)
                    pad[: len(chunk)] = chunk
                    chunk = pad
                t_in = torch.from_numpy(np.ascontiguousarray(chunk, dtype=np.float32))
                p = float(model(t_in, sr).item())
                probs.append(p)
    except Exception:
        rms = compute_audio_rms(samples_16k)
        return round(min(1.0, rms * 10.0), 4)
    if not probs:
        return 0.0
    return round(float(np.percentile(probs, 90)), 4)


def resolve_separation_strategy(config: dict[str, Any]) -> tuple[str, str | None]:
    """
    Resolve the separation strategy from job config while preserving backward compatibility
    with legacy `separation_model` values.
    Returns `(strategy, custom_model_key)`.
    """
    raw_strategy = str(config.get("separation_strategy") or "").strip().lower()
    if raw_strategy in VALID_SEPARATION_STRATEGIES:
        return raw_strategy, None

    legacy_model = str(config.get("separation_model") or "").strip().lower()
    if legacy_model in VALID_SEPARATION_STRATEGIES:
        return legacy_model, None
    if legacy_model == "bs-roformer":
        return "roformer_only", None
    if legacy_model == "tiger-dnr":
        return "tiger_only", None
    if legacy_model:
        # Preserve custom/unknown model keys so tests/fallback handlers behave predictably
        return "custom", legacy_model
    return "dynamic_cascade", None


def compute_audio_rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def analyze_bleed_ratios(
    dialogue_wav: Path,
    music_wav: Path | None,
    vad_segments: list[dict[str, Any]],
    *,
    bleed_rms_threshold: float = DEFAULT_BLEED_RMS_THRESHOLD,
    heavy_leak_rms_threshold: float = DEFAULT_HEAVY_LEAK_RMS_THRESHOLD,
    clean_rms_threshold: float = DEFAULT_CLEAN_RMS_THRESHOLD,
    vad_floor_prob: float = DEFAULT_VAD_FLOOR_PROB,
    vad_clean_prob: float = DEFAULT_VAD_CLEAN_PROB,
    use_silero_vad: bool = True,
) -> list[dict[str, Any]]:
    """
    Stage 1 CPU Lightweight Acoustic Analyzer (0 MB VRAM):
    For each VAD speech segment, computes:
    - `music_to_dialogue_rms` (`music_rms / (dialogue_rms + 1e-6)`)
    - `vad_clean_speech_prob` (Silero VAD on CPU over the separated dialogue stem)
    - `spectral_flatness` & `spectral_centroid` (CPU FFT on separated dialogue stem)
    And assigns deterministic fast-path routing:
    - `heavy_leak`: immediately queue for BS-RoFormer escalation without wasting Qwen3-ASR on polluted stem
    - `clean`: obvious clean speech -> direct to Primary ASR
    - `ambiguous`: `acoustic_ambiguous = True` -> route to `laya-multilingual` batched decision layer
    """
    if not vad_segments or not dialogue_wav.exists() or music_wav is None or not music_wav.exists():
        return []

    dial, d_sr = sf.read(str(dialogue_wav), dtype="float32")
    if dial.ndim > 1:
        dial = dial.mean(axis=1)
    music, m_sr = sf.read(str(music_wav), dtype="float32")
    if music.ndim > 1:
        music = music.mean(axis=1)

    rows: list[dict[str, Any]] = []
    for seg in vad_segments:
        s_ms = int(seg["start_ms"])
        e_ms = int(seg["end_ms"])
        d_s = max(0, int(round((s_ms / 1000.0) * d_sr)))
        d_e = min(len(dial), max(d_s + 1, int(round((e_ms / 1000.0) * d_sr))))
        m_s = max(0, int(round((s_ms / 1000.0) * m_sr)))
        m_e = min(len(music), max(m_s + 1, int(round((e_ms / 1000.0) * m_sr))))

        d_slice = dial[d_s:d_e]
        m_slice = music[m_s:m_e]
        d_rms = compute_audio_rms(d_slice)
        m_rms = compute_audio_rms(m_slice)
        ratio = m_rms / (d_rms + 1e-6)

        vad_prob = (
            compute_silero_speech_prob_cpu(d_slice, sr=d_sr)
            if use_silero_vad and d_sr == 16000
            else round(min(1.0, d_rms * 10.0), 4)
        )
        spec_flatness, spec_centroid = compute_spectral_features(d_slice, d_sr)

        if ratio >= heavy_leak_rms_threshold or vad_prob < vad_floor_prob:
            acoustic_decision = "heavy_leak"
            acoustic_ambiguous = False
        elif ratio <= clean_rms_threshold and vad_prob >= vad_clean_prob:
            acoustic_decision = "clean"
            acoustic_ambiguous = False
        else:
            acoustic_decision = "ambiguous"
            acoustic_ambiguous = True

        rows.append(
            {
                "vad_index": seg["index"],
                "start_ms": s_ms,
                "end_ms": e_ms,
                "dialogue_rms": round(d_rms, 6),
                "music_rms": round(m_rms, 6),
                "bleed_ratio": round(ratio, 4),
                "music_to_dialogue_rms": round(ratio, 4),
                "vad_clean_speech_prob": vad_prob,
                "spectral_flatness": spec_flatness,
                "spectral_centroid": spec_centroid,
                "rms_bleed": bool(ratio > bleed_rms_threshold),
                "acoustic_decision": acoustic_decision,
                "acoustic_ambiguous": acoustic_ambiguous,
            }
        )
    del dial, music
    return rows


class SourceSeparationStage(PipelineStage):
    """
    Optional dialogue/music separation stage supporting:
    - `dynamic_cascade` (default): Run TIGER-DnR first -> compute per-segment music/dialogue RMS bleed ->
      escalate ONLY flagged bleed segments to BS-RoFormer in ASRStage after TIGER-DnR & Primary ASR unload.
    - `full_dual`: Run TIGER-DnR -> unload -> run BS-RoFormer on full track -> unload.
    - `tiger_only`: Run TIGER-DnR only.
    - `roformer_only`: Run BS-RoFormer only.

    Always preserves original extracted audio (`original_16k.wav` / `original_44k.wav`).
    """

    name = "source_separation"

    def should_skip(self, ctx: StageContext) -> bool:
        return not bool(ctx.config.get("enable_source_separation", False))

    def _run_separator(
        self,
        ctx: StageContext,
        model_key: str,
        source_wav: Path,
        stems_dir: Path,
    ) -> dict[str, Path]:
        ctx.log(
            f"Loading source separation model '{model_key}' for '{source_wav.name}'...",
            stage=self.name,
        )
        last_log_t = 0.0

        def _on_progress(done: int, total: int, elapsed_sec: float) -> None:
            nonlocal last_log_t
            ctx.check_cancelled()
            if done == 0:
                ctx.log(
                    f"Model '{model_key}' loaded on GPU. Processing {total} x 60s window(s)...",
                    stage=self.name,
                )
                last_log_t = time.monotonic()
                return
            now = time.monotonic()
            if done == total or (now - last_log_t) >= 8.0 or done == 1:
                last_log_t = now
                pct = (done / max(1, total)) * 100.0
                sec_per_chunk = elapsed_sec / max(1, done)
                eta = sec_per_chunk * max(0, total - done)
                ctx.log(
                    f"Separating audio ({model_key}): {done}/{total} windows ({pct:.1f}%) · "
                    f"{sec_per_chunk:.1f}s/min · ETA {format_eta(eta)}",
                    stage=self.name,
                )

        # `acquire()` guarantees strict sequential VRAM release (del + gc.collect + empty_cache) on exit
        with ctx.model_manager.acquire(
            model_key,
            stage_name=self.name,
            config=ctx.config.get("separation_config"),
        ) as adapter:
            ctx.db.update_job(ctx.job_id, active_model=adapter.spec.display_name)
            try:
                return adapter.separate(
                    source_wav,
                    stems_dir,
                    progress_callback=_on_progress,
                )
            finally:
                ctx.db.update_job(ctx.job_id, active_model=None)

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()
        strategy, custom_model = resolve_separation_strategy(ctx.config)
        bleed_threshold = float(ctx.config.get("bleed_rms_threshold", DEFAULT_BLEED_RMS_THRESHOLD))
        source_wav = ctx.paths.original_audio_44k if ctx.paths.original_audio_44k.exists() else ctx.paths.original_audio_16k
        ffmpeg_bin = ctx.settings.resolved_ffmpeg()

        ctx.log(
            f"Source separation strategy: '{strategy}' (bleed_rms_threshold={bleed_threshold}).",
            stage=self.name,
        )

        stems_metrics: dict[str, Any] = {"strategy": strategy}
        models_used: list[str] = []

        try:
            if strategy == "custom" and custom_model:
                stems = self._run_separator(ctx, custom_model, source_wav, ctx.paths.audio_dir / "stems")
                dialogue_raw = stems.get("dialogue")
                if dialogue_raw is None or not dialogue_raw.exists():
                    raise RuntimeError(f"Separator '{custom_model}' did not produce a dialogue stem.")
                run_ffmpeg_extract(ffmpeg_bin, dialogue_raw, ctx.paths.separated_dialogue_16k, sample_rate=16000, channels=1)
                return StageResult(
                    status="completed",
                    output_path=ctx.paths.separated_dialogue_16k,
                    model_used=custom_model,
                    metrics={"strategy": strategy, "stems": {k: str(v) for k, v in stems.items()}},
                )

            # Step 1: Run TIGER-DnR for dynamic_cascade, full_dual, and tiger_only
            if strategy in ("dynamic_cascade", "full_dual", "tiger_only"):
                tiger_stems = self._run_separator(
                    ctx,
                    "tiger-dnr",
                    source_wav,
                    ctx.paths.audio_dir / "stems" / "tiger",
                )
                models_used.append("tiger-dnr")
                dialogue_raw = tiger_stems.get("dialogue")
                if dialogue_raw is None or not dialogue_raw.exists():
                    raise RuntimeError("TIGER-DnR did not produce a dialogue stem.")

                ctx.log("Resampling TIGER-DnR dialogue & music stems to 16 kHz mono WAV...", stage=self.name)
                run_ffmpeg_extract(ffmpeg_bin, dialogue_raw, ctx.paths.separated_dialogue_16k, sample_rate=16000, channels=1)

                music_raw = tiger_stems.get("music")
                if music_raw is not None and music_raw.exists():
                    run_ffmpeg_extract(ffmpeg_bin, music_raw, ctx.paths.separated_music_16k, sample_rate=16000, channels=1)

                # Compute per-VAD-segment music-to-dialogue RMS bleed ratios
                vad_segments = (
                    read_json(ctx.paths.vad_segments_file).get("segments", [])
                    if ctx.paths.vad_segments_file.exists()
                    else []
                )
                bleed_rows = analyze_bleed_ratios(
                    ctx.paths.separated_dialogue_16k,
                    ctx.paths.separated_music_16k if ctx.paths.separated_music_16k.exists() else None,
                    vad_segments,
                    bleed_rms_threshold=bleed_threshold,
                    use_silero_vad=bool(ctx.config.get("use_silero_acoustic_vad", True)),
                )
                flagged_cnt = sum(1 for r in bleed_rows if r["rms_bleed"])
                heavy_cnt = sum(1 for r in bleed_rows if r.get("acoustic_decision") == "heavy_leak")
                ambig_cnt = sum(1 for r in bleed_rows if r.get("acoustic_ambiguous"))
                clean_cnt = sum(1 for r in bleed_rows if r.get("acoustic_decision") == "clean")
                write_json_atomic(
                    ctx.paths.separation_analysis_file,
                    {
                        "strategy": strategy,
                        "bleed_rms_threshold": bleed_threshold,
                        "flagged_rms_bleed_count": flagged_cnt,
                        "heavy_leak_count": heavy_cnt,
                        "acoustic_ambiguous_count": ambig_cnt,
                        "clean_count": clean_cnt,
                        "segments": bleed_rows,
                    },
                )
                stems_metrics["tiger_stems"] = {k: str(v) for k, v in tiger_stems.items()}
                stems_metrics["flagged_rms_bleed_count"] = flagged_cnt
                stems_metrics["heavy_leak_count"] = heavy_cnt
                stems_metrics["acoustic_ambiguous_count"] = ambig_cnt
                ctx.log(
                    f"TIGER-DnR complete & unloaded from VRAM. CPU Acoustic Analyzer: "
                    f"clean={clean_cnt}, ambiguous={ambig_cnt}, heavy_leak={heavy_cnt} "
                    f"(RMS bleed > {bleed_threshold}: {flagged_cnt}/{len(bleed_rows)}).",
                    stage=self.name,
                )

            # Step 2: Run BS-RoFormer upfront for full_dual or roformer_only
            # (For dynamic_cascade, BS-RoFormer runs dynamically in ASRStage ONLY on flagged segments!)
            if strategy in ("full_dual", "roformer_only"):
                try:
                    roformer_stems = self._run_separator(
                        ctx,
                        "bs-roformer",
                        source_wav,
                        ctx.paths.audio_dir / "stems" / "roformer",
                    )
                    models_used.append("bs-roformer")
                    vocals_raw = roformer_stems.get("dialogue")
                    if vocals_raw is None or not vocals_raw.exists():
                        raise RuntimeError("BS-RoFormer did not produce a vocal stem.")

                    ctx.log("Resampling BS-RoFormer vocal stem to 16 kHz mono WAV...", stage=self.name)
                    run_ffmpeg_extract(ffmpeg_bin, vocals_raw, ctx.paths.separated_roformer_16k, sample_rate=16000, channels=1)
                    if strategy == "roformer_only":
                        # Also expose as primary separated dialogue track
                        run_ffmpeg_extract(ffmpeg_bin, vocals_raw, ctx.paths.separated_dialogue_16k, sample_rate=16000, channels=1)
                    stems_metrics["roformer_stems"] = {k: str(v) for k, v in roformer_stems.items()}
                    ctx.log("BS-RoFormer complete & unloaded from VRAM.", stage=self.name)
                except JobCancelledError:
                    raise
                except Exception as exc:
                    if strategy == "roformer_only":
                        raise
                    ctx.log(
                        f"BS-RoFormer step in 'full_dual' unavailable/failed ({exc}); continuing with TIGER-DnR stem.",
                        stage=self.name,
                        level="WARNING",
                    )

            primary_out = (
                ctx.paths.separated_dialogue_16k
                if ctx.paths.separated_dialogue_16k.exists()
                else ctx.paths.separated_roformer_16k
            )
            return StageResult(
                status="completed",
                output_path=primary_out,
                model_used="+".join(models_used) if models_used else None,
                metrics=stems_metrics,
            )
        except JobCancelledError:
            raise
        except Exception as exc:
            # Crucial safeguard: optional separation must NEVER crash the job; fall back to Original Audio
            ctx.log(
                f"Optional source separation ('{strategy}') unavailable or failed: {exc}. "
                "Gracefully falling back to Original Audio (original_16k.wav) so ASR & Translation continue.",
                stage=self.name,
                level="WARNING",
            )
            return StageResult(
                status="skipped",
                output_path=ctx.paths.original_audio_16k,
                model_used=None,
                metrics={"fallback": "original_audio", "strategy": strategy, "reason": str(exc)},
            )
