"""NVIDIA Nemotron-3-Diarization ONNX Adapter (100M Streaming Sortformer, 8 speakers, 10ms resolution).

Faithfully mirrors `joosthel/Nemotron-3-Diarization-ONNX/diarize.py`:
- `preprocessor_core.onnx` over bounded 60s log-mel windows with 1-sample lookback preemphasis.
- 30.4s chunk loop (`chunk_length=380`, `subsampling_factor=8`) threading the numpy port of
  `Nemotron3DiarizationSpeakerCache` (`NumpySpeakerCache`, Arrival-Order Speaker Cache).
- `onnxruntime` execution with `CUDAExecutionProvider` and automatic fallback to `CPUExecutionProvider`.
- Lazy weight download into `models_dir / "nemotron-3-diarization"` only when `load()` is called.
"""

from __future__ import annotations

import gc
import logging
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from app.adapters.base import (
    BaseDiarizationAdapter,
    DiarizationResult,
    DiarizationTurn,
    OverlapInterval,
)
from app.core.exceptions import ModelLoadError
from app.core.model_manager import ModelSpec

logger = logging.getLogger(__name__)

NEMOTRON_HF_REPO = "joosthel/Nemotron-3-Diarization-ONNX"
DEFAULT_MODEL_FILENAME = "model.int8.onnx"
PREPROCESSOR_FILENAME = "preprocessor_core.onnx"
CONSTANTS_FILENAME = "constants.npz"

SAMPLE_RATE = 16000
HOP_LENGTH = 160
N_FFT = 512
PREEMPHASIS = 0.97
FRAME_DURATION = HOP_LENGTH / SAMPLE_RATE  # 0.01 s/mel-frame (10 ms)
THRESHOLD = 0.5
LOG_MEL_WINDOW_FRAMES = 6000
MAX_PLAUSIBLE_CHANNELS = 8


def prepare_waveform(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Validate 16 kHz sample rate and downmix `(samples, channels)` multi-channel audio to mono."""
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz, got {sample_rate} Hz -- resample before calling diarize()")
    waveform = np.asarray(waveform)
    if waveform.ndim == 2:
        if waveform.shape[1] > MAX_PLAUSIBLE_CHANNELS:
            raise ValueError(
                f"got a 2-D array of shape {waveform.shape} with {waveform.shape[1]} channels; "
                f"expected mono (samples,) or (samples, channels) with <= {MAX_PLAUSIBLE_CHANNELS} channels."
            )
        waveform = waveform.mean(axis=1)
    elif waveform.ndim != 1:
        raise ValueError(f"expected mono (1-D) or multi-channel (2-D) audio, got shape {waveform.shape}")
    return waveform


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid avoiding overflow on large logits."""
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + z), z / (1.0 + z))


def stable_topk_indices(scores: np.ndarray, k: int, axis: int) -> np.ndarray:
    """Indices of the `k` largest entries along `axis`, ties broken deterministically toward lower indices."""
    order = np.argsort(-scores, axis=axis, kind="stable")
    return np.take(order, np.arange(k), axis=axis)


class NumpySpeakerCache:
    """NumPy port of `Nemotron3DiarizationSpeakerCache` (Arrival-Order Speaker Cache)."""

    def __init__(
        self,
        constants: dict[str, Any],
        fifo_length: int,
        speaker_cache_update_period: int,
        topk_fn: Callable[[np.ndarray, int, int], np.ndarray] = stable_topk_indices,
    ):
        self._topk_fn = topk_fn
        self.hidden_size = int(constants["hidden_size"])
        self.num_speakers = int(constants["num_speakers"])
        self.subsampling_factor = int(constants["subsampling_factor"])
        self.speaker_cache_length = int(constants["speaker_cache_length"])
        self.num_silence_frames = int(constants["speaker_cache_silence_frames_per_speaker"])
        self.prediction_score_threshold = float(constants["prediction_score_threshold"])
        self.latest_frames_score_boost = float(constants["latest_frames_score_boost"])
        self.silence_embeds = np.asarray(constants["silence_embeds"], dtype=np.float32)

        self.fifo_length = int(fifo_length)
        self.speaker_cache_update_period = int(speaker_cache_update_period)

        budget = self.speaker_cache_length // self.num_speakers - self.num_silence_frames
        self.min_positive_scores = math.floor(budget * float(constants["min_positive_scores_rate"]))
        self.num_strong_boosted_frames = math.floor(budget * float(constants["strong_boost_rate"]))
        self.num_weak_boosted_frames = math.floor(budget * float(constants["weak_boost_rate"]))

        self.embeds = np.zeros((1, self.speaker_cache_length, self.hidden_size), dtype=np.float32)
        self.probs = np.zeros((1, self.speaker_cache_length, self.num_speakers), dtype=np.float32)
        self.fifo = np.zeros((1, self.fifo_length, self.hidden_size), dtype=np.float32)
        self.num_cache_frames = 0
        self.num_fifo_frames = 0
        self.is_compressed = False

    def get_embeds(self) -> np.ndarray:
        return np.concatenate([self.embeds[:, : self.num_cache_frames], self.fifo[:, : self.num_fifo_frames]], axis=1)

    def _pool_probs(self, logits: np.ndarray) -> np.ndarray:
        """Speaker probabilities at the encoder frame rate (`avg_pool1d(kernel=stride=subsampling_factor)`)."""
        factor = self.subsampling_factor
        probs = sigmoid(logits)
        batch, num_frames, num_speakers = probs.shape
        pooled = probs.reshape(batch, num_frames // factor, factor, num_speakers).mean(axis=2)
        return pooled.astype(self.probs.dtype)

    def _num_popped_frames(self, num_fifo_frames: int) -> int:
        if num_fifo_frames <= self.fifo_length:
            return 0
        num_popped = max(self.speaker_cache_update_period, num_fifo_frames - self.fifo_length)
        return min(num_popped, num_fifo_frames)

    def update(self, chunk_input_embeds: np.ndarray, chunk_logits: np.ndarray, num_chunk_frames: int) -> None:
        """Push a processed chunk into the FIFO, compressing frames into the speaker cache when needed."""
        num_cache_frames, num_fifo_frames = self.num_cache_frames, self.num_fifo_frames
        probs = self._pool_probs(chunk_logits)

        chunk_start = num_cache_frames + num_fifo_frames
        chunk_embeds = chunk_input_embeds[:, chunk_start : chunk_start + num_chunk_frames]
        fifo_embeds = np.concatenate([self.fifo[:, :num_fifo_frames], chunk_embeds], axis=1)

        num_popped = self._num_popped_frames(fifo_embeds.shape[1])
        if num_popped:
            fifo_probs = probs[:, num_cache_frames : num_cache_frames + fifo_embeds.shape[1]]
            stored_probs = self.probs[:, :num_cache_frames] if self.is_compressed else probs[:, :num_cache_frames]
            cache_embeds = np.concatenate([self.embeds[:, :num_cache_frames], fifo_embeds[:, :num_popped]], axis=1)
            cache_probs = np.concatenate([stored_probs, fifo_probs[:, :num_popped]], axis=1)
            fifo_embeds = fifo_embeds[:, num_popped:]

            if cache_embeds.shape[1] > self.speaker_cache_length:
                cache_embeds, cache_probs = self._compress(cache_embeds, cache_probs)
                self.is_compressed = True
            self.num_cache_frames = cache_embeds.shape[1]

            self.embeds[:, : self.num_cache_frames] = cache_embeds
            self.probs[:, : self.num_cache_frames] = cache_probs

        self.num_fifo_frames = fifo_embeds.shape[1]
        self.fifo[:, : self.num_fifo_frames] = fifo_embeds

    def _get_frame_scores(self, probs: np.ndarray) -> np.ndarray:
        threshold = self.prediction_score_threshold
        log_probs = np.log(np.clip(probs, threshold, None))
        log_complements = np.log(np.clip(1.0 - probs, threshold, None))

        scores = log_probs - log_complements + log_complements.sum(axis=-1, keepdims=True) - math.log(0.5)

        is_speech = probs > 0.5
        scores = np.where(is_speech, scores, -np.inf)
        is_positive = scores > 0
        has_enough_positive = is_positive.sum(axis=1, keepdims=True) >= self.min_positive_scores
        scores = np.where(~is_positive & is_speech & has_enough_positive, -np.inf, scores)
        return scores

    def _boost_scores(self, scores: np.ndarray, num_boosted: int, boost: float) -> np.ndarray:
        if num_boosted <= 0:
            return scores
        topk_idx = self._topk_fn(scores, num_boosted, axis=1)
        scores = scores.copy()
        boosted = np.take_along_axis(scores, topk_idx, axis=1) + boost
        np.put_along_axis(scores, topk_idx, boosted, axis=1)
        return scores

    def _compress(self, embeds: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Keep the `speaker_cache_length` highest-scoring frames per speaker."""
        batch_size, num_frames, num_speakers = probs.shape

        scores = self._get_frame_scores(probs)
        scores = scores.copy()
        scores[:, self.speaker_cache_length :] += self.latest_frames_score_boost

        scores = self._boost_scores(scores, self.num_strong_boosted_frames, boost=-2.0 * math.log(0.5))
        scores = self._boost_scores(scores, self.num_weak_boosted_frames, boost=-math.log(0.5))
        scores = np.pad(scores, ((0, 0), (0, self.num_silence_frames), (0, 0)), constant_values=np.inf)
        embeds = np.concatenate(
            [embeds, np.broadcast_to(self.silence_embeds.reshape(1, 1, -1), (batch_size, 1, embeds.shape[-1]))],
            axis=1,
        )
        probs = np.pad(probs, ((0, 0), (0, 1), (0, 0)))

        num_scored_frames = num_frames + self.num_silence_frames
        sentinel = num_scored_frames * num_speakers
        flat_scores = scores.transpose(0, 2, 1).reshape(batch_size, -1)

        topk_idx = self._topk_fn(flat_scores, self.speaker_cache_length, axis=1)
        topk_scores = np.take_along_axis(flat_scores, topk_idx, axis=1)
        topk_idx = np.where(topk_scores == -np.inf, sentinel, topk_idx)
        topk_idx = np.sort(topk_idx, axis=1)
        frame_indices = np.where(topk_idx == sentinel, num_frames, np.minimum(topk_idx % num_scored_frames, num_frames))

        batch_indices = np.arange(batch_size)[:, None]
        return embeds[batch_indices, frame_indices], probs[batch_indices, frame_indices]


def compute_chunk_specs(
    num_mel_frames: int,
    valid_mel_frames: int,
    chunk_length: int,
    chunk_right_context: int,
    subsampling_factor: int,
    *,
    frame_duration_sec: float = FRAME_DURATION,
) -> list[dict[str, int]]:
    """Compute mel-frame and millisecond boundaries for each 30.4s streaming Sortformer chunk."""
    if num_mel_frames <= 0:
        return []
    num_embeds = -(-num_mel_frames // subsampling_factor)
    frame_ms = frame_duration_sec * 1000.0
    specs: list[dict[str, int]] = []
    for chunk_index, start_idx in enumerate(range(0, num_embeds, chunk_length)):
        end_idx = min(start_idx + chunk_length, num_embeds)
        num_chunk_frames = end_idx - start_idx

        mel_start = start_idx * subsampling_factor
        mel_end = min((end_idx + chunk_right_context) * subsampling_factor, num_mel_frames)
        chunk_mel_length = max(min(mel_end, valid_mel_frames) - mel_start, 0)

        out_mel_start = start_idx * subsampling_factor
        out_mel_end = min(end_idx * subsampling_factor, num_mel_frames)
        specs.append(
            {
                "chunk_index": chunk_index,
                "embed_start": start_idx,
                "embed_end": end_idx,
                "num_chunk_frames": num_chunk_frames,
                "mel_start": mel_start,
                "mel_end": mel_end,
                "chunk_mel_length": chunk_mel_length,
                "output_mel_start": out_mel_start,
                "output_mel_end": out_mel_end,
                "start_ms": int(round(out_mel_start * frame_ms)),
                "end_ms": int(round(out_mel_end * frame_ms)),
            }
        )
    return specs


def run_chunked_inference(
    mel: np.ndarray,
    valid_mel_frames: int,
    constants: dict[str, Any],
    run_chunk_fn: Callable[[np.ndarray, int, np.ndarray], tuple[np.ndarray, np.ndarray]],
    *,
    topk_fn: Callable[[np.ndarray, int, int], np.ndarray] = stable_topk_indices,
) -> np.ndarray:
    """Execute the 30.4s chunk loop + `NumpySpeakerCache` stitching over a precomputed `(1, T, D)` mel array."""
    num_mel_frames = int(mel.shape[1])
    if num_mel_frames <= 0:
        num_speakers = int(constants["num_speakers"])
        return np.zeros((1, 0, num_speakers), dtype=np.float32)

    subsampling_factor = int(constants["subsampling_factor"])
    chunk_length = int(constants["chunk_length"])
    chunk_right_context = int(constants["chunk_right_context"])
    fifo_length = int(constants["fifo_length"])
    speaker_cache_update_period = int(constants["speaker_cache_update_period"])

    cache = NumpySpeakerCache(
        constants,
        fifo_length=fifo_length,
        speaker_cache_update_period=speaker_cache_update_period,
        topk_fn=topk_fn,
    )

    specs = compute_chunk_specs(
        num_mel_frames=num_mel_frames,
        valid_mel_frames=valid_mel_frames,
        chunk_length=chunk_length,
        chunk_right_context=chunk_right_context,
        subsampling_factor=subsampling_factor,
    )
    chunk_logits: list[np.ndarray] = []
    for spec in specs:
        chunk_mel = mel[:, spec["mel_start"] : spec["mel_end"]]
        context_embeds = cache.get_embeds()
        context_length = context_embeds.shape[1]

        logits, chunk_input_embeds = run_chunk_fn(chunk_mel, spec["chunk_mel_length"], context_embeds)
        cache.update(chunk_input_embeds, logits, spec["num_chunk_frames"])

        start_logit_idx = context_length * subsampling_factor
        end_logit_idx = (context_length + spec["num_chunk_frames"]) * subsampling_factor
        chunk_logits.append(logits[:, start_logit_idx:end_logit_idx])

    stitched = np.concatenate(chunk_logits, axis=1)[:, :num_mel_frames]
    return sigmoid(stitched)


def probs_to_turns_and_overlaps(
    probs: np.ndarray,
    frame_duration_sec: float = FRAME_DURATION,
    threshold: float = THRESHOLD,
    min_speech_ms: int = 100,
    merge_gap_ms: int = 150,
    *,
    max_speakers: int | None = None,
    min_overlap_ms: int | None = None,
) -> tuple[list[DiarizationTurn], list[OverlapInterval]]:
    """
    Decode per-frame speaker probabilities `(1, T, S)` or `(T, S)` into
    `DiarizationTurn`s and `OverlapInterval`s with gap merging and min-duration filtering.
    """
    arr = np.asarray(probs, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2-D (T, S) or 3-D (B, T, S) probabilities, got shape {arr.shape}")

    num_frames, num_speakers = arr.shape
    if num_frames == 0 or num_speakers == 0:
        return [], []

    frame_ms = float(frame_duration_sec) * 1000.0
    if min_overlap_ms is None:
        min_overlap_ms = max(1, int(round(frame_ms)))

    speaker_indices = list(range(num_speakers))
    if max_speakers is not None and max_speakers > 0 and num_speakers > max_speakers:
        active_counts = (arr > threshold).sum(axis=0)
        speaker_indices = sorted(
            sorted(range(num_speakers), key=lambda i: (-int(active_counts[i]), i))[:max_speakers]
        )

    raw_turns: list[DiarizationTurn] = []
    for spk_idx in speaker_indices:
        col_probs = arr[:, spk_idx]
        active = col_probs > threshold
        if not np.any(active):
            continue

        padded = np.concatenate([[False], active, [False]])
        edges = np.diff(padded.astype(np.int8))
        starts = np.nonzero(edges == 1)[0]
        ends = np.nonzero(edges == -1)[0]

        merged_runs: list[list[Any]] = []
        for s_f, e_f in zip(starts.tolist(), ends.tolist()):
            s_ms = int(round(s_f * frame_ms))
            e_ms = int(round(e_f * frame_ms))
            if e_ms <= s_ms:
                continue
            seg_sum = float(np.sum(col_probs[s_f:e_f]))
            seg_cnt = int(e_f - s_f)
            if merged_runs and (s_ms - merged_runs[-1][1]) <= merge_gap_ms:
                merged_runs[-1][1] = e_ms
                merged_runs[-1][2] += seg_sum
                merged_runs[-1][3] += seg_cnt
            else:
                merged_runs.append([s_ms, e_ms, seg_sum, seg_cnt])

        spk_name = f"speaker_{spk_idx}"
        for s_ms, e_ms, p_sum, p_cnt in merged_runs:
            if (e_ms - s_ms) < min_speech_ms:
                continue
            conf = round(min(1.0, max(0.0, p_sum / max(1, p_cnt))), 4)
            raw_turns.append(
                DiarizationTurn(
                    speaker_id=spk_name,
                    start_ms=s_ms,
                    end_ms=e_ms,
                    confidence=conf,
                )
            )

    if not raw_turns:
        return [], []

    raw_turns.sort(key=lambda t: (t.start_ms, t.end_ms, t.speaker_id))

    # Sweep-line overlap detection across surviving turns
    events: list[tuple[int, int, int]] = []
    for idx, t in enumerate(raw_turns):
        events.append((t.start_ms, 1, idx))
        events.append((t.end_ms, -1, idx))
    # Process end (-1) before start (+1) at identical timestamps so touching turns do not overlap
    events.sort(key=lambda e: (e[0], e[1]))

    active_set: set[int] = set()
    raw_overlaps: list[tuple[int, int, list[str]]] = []
    i = 0
    n_events = len(events)
    prev_t: int | None = None
    while i < n_events:
        cur_t = events[i][0]
        if prev_t is not None and cur_t > prev_t and len(active_set) >= 2:
            active_spks = sorted({raw_turns[idx].speaker_id for idx in active_set})
            if len(active_spks) >= 2:
                if raw_overlaps and raw_overlaps[-1][1] == prev_t and raw_overlaps[-1][2] == active_spks:
                    raw_overlaps[-1] = (raw_overlaps[-1][0], cur_t, active_spks)
                else:
                    raw_overlaps.append((prev_t, cur_t, active_spks))
        while i < n_events and events[i][0] == cur_t:
            _, delta, turn_idx = events[i]
            if delta > 0:
                active_set.add(turn_idx)
            else:
                active_set.discard(turn_idx)
            i += 1
        prev_t = cur_t

    overlaps: list[OverlapInterval] = []
    for ov_s, ov_e, ov_spks in raw_overlaps:
        if (ov_e - ov_s) < min_overlap_ms:
            continue
        f_s = max(0, int(round(ov_s / frame_ms)))
        f_e = min(num_frames, max(f_s + 1, int(round(ov_e / frame_ms))))
        spk_cols = [int(s.split("_")[-1]) for s in ov_spks]
        ov_conf = round(float(np.mean(arr[f_s:f_e, spk_cols])), 4)
        overlaps.append(
            OverlapInterval(
                start_ms=ov_s,
                end_ms=ov_e,
                speakers=ov_spks,
                confidence=min(1.0, max(0.0, ov_conf)),
            )
        )

    for turn in raw_turns:
        other_spks: set[str] = set()
        for ov in overlaps:
            if min(turn.end_ms, ov.end_ms) > max(turn.start_ms, ov.start_ms):
                for s in ov.speakers:
                    if s != turn.speaker_id:
                        other_spks.add(s)
        if other_spks:
            turn.is_overlap = True
            turn.overlap_speakers = sorted(other_spks)

    return raw_turns, overlaps


def detect_speaker_changes(turns: list[DiarizationTurn]) -> list[dict[str, Any]]:
    """Extract chronological speaker transition points from sorted `DiarizationTurn`s."""
    if len(turns) < 2:
        return []
    ordered = sorted(turns, key=lambda t: (t.start_ms, t.end_ms, t.speaker_id))
    changes: list[dict[str, Any]] = []
    prev = ordered[0]
    for cur in ordered[1:]:
        if cur.speaker_id != prev.speaker_id:
            changes.append(
                {
                    "timestamp_ms": cur.start_ms,
                    "from_speaker": prev.speaker_id,
                    "to_speaker": cur.speaker_id,
                    "gap_ms": cur.start_ms - prev.end_ms,
                }
            )
        prev = cur
    return changes


def resolve_ort_providers(device: str, available_providers: list[str] | None = None) -> list[str]:
    """Choose ONNX Runtime execution providers with CUDA preference and CPU fallback."""
    avail = set(available_providers or [])
    if device.startswith("cuda") and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def download_nemotron_onnx_files(
    cache_dir: Path,
    *,
    repo_id: str = NEMOTRON_HF_REPO,
    model_filename: str = DEFAULT_MODEL_FILENAME,
) -> Path:
    """Lazily download Nemotron-3-Diarization ONNX artifacts into `cache_dir` if missing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    required = [PREPROCESSOR_FILENAME, model_filename, CONSTANTS_FILENAME]
    missing = [f for f in required if not (cache_dir / f).is_file()]
    if not missing:
        return cache_dir

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        hf_hub_download = None

    for fname in missing:
        logger.info("Downloading Nemotron-3-Diarization artifact '%s' from %s...", fname, repo_id)
        if hf_hub_download is not None:
            hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(cache_dir))
        else:
            import httpx

            url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}"
            dest = cache_dir / fname
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)
            tmp.replace(dest)
    return cache_dir


class OnnxDiarizer:
    """ONNX Runtime runner for NVIDIA Nemotron-3-Diarization."""

    def __init__(
        self,
        onnx_dir: Path,
        *,
        device: str = "cuda:0",
        threads: int | None = None,
        model_filename: str = DEFAULT_MODEL_FILENAME,
    ):
        import onnxruntime as ort

        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = int(threads)

        providers = resolve_ort_providers(device, ort.get_available_providers())
        self.preprocessor_core = self._create_session(ort, onnx_dir / PREPROCESSOR_FILENAME, options, providers)
        self.model = self._create_session(ort, onnx_dir / model_filename, options, providers)
        self.active_providers = list(self.model.get_providers())

        with np.load(onnx_dir / CONSTANTS_FILENAME) as npz:
            self.constants: dict[str, Any] = {k: npz[k] for k in npz.files}

        self.subsampling_factor = int(self.constants["subsampling_factor"])
        self.chunk_length = int(self.constants["chunk_length"])
        self.chunk_right_context = int(self.constants["chunk_right_context"])
        self.fifo_length = int(self.constants["fifo_length"])
        self.speaker_cache_update_period = int(self.constants["speaker_cache_update_period"])

    @staticmethod
    def _create_session(ort_mod: Any, model_path: Path, options: Any, providers: list[str]) -> Any:
        try:
            return ort_mod.InferenceSession(str(model_path), sess_options=options, providers=providers)
        except Exception as exc:
            if providers != ["CPUExecutionProvider"]:
                logger.warning(
                    "ONNX providers %s failed for %s (%s); falling back to CPUExecutionProvider.",
                    providers,
                    model_path.name,
                    exc,
                )
                return ort_mod.InferenceSession(
                    str(model_path),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
            raise

    def log_mel(self, waveform: np.ndarray) -> np.ndarray:
        """Bounded-memory windowed log-mel extraction matching `preprocessor_core.onnx`."""
        waveform = np.asarray(waveform, dtype=np.float32)
        num_samples = waveform.shape[0]
        num_frames_total = 1 + num_samples // HOP_LENGTH
        mel = np.empty((1, num_frames_total, 128), dtype=np.float32)

        start_frame = 0
        while start_frame < num_frames_total:
            end_frame = min(start_frame + LOG_MEL_WINDOW_FRAMES, num_frames_total)
            raw_start = start_frame * HOP_LENGTH - N_FFT // 2
            raw_end = (end_frame - 1) * HOP_LENGTH - N_FFT // 2 + N_FFT
            lookback = raw_start - 1
            real_start = max(0, lookback)
            real_end = max(real_start, min(num_samples, raw_end))
            real_segment = waveform[real_start:real_end]

            if lookback >= 0:
                preemph_real = real_segment[1:] - PREEMPHASIS * real_segment[:-1]
                content_start = raw_start
            else:
                preemph_real = real_segment.copy()
                preemph_real[1:] -= PREEMPHASIS * real_segment[:-1]
                content_start = real_start

            left_pad = content_start - raw_start
            right_pad = raw_end - real_end
            preemphasized = np.pad(preemph_real, (left_pad, right_pad)) if (left_pad or right_pad) else preemph_real

            (mel_chunk,) = self.preprocessor_core.run(None, {"preemphasized": preemphasized[None, :]})
            mel[:, start_frame:end_frame] = mel_chunk[:, : end_frame - start_frame]
            start_frame = end_frame

        if num_frames_total:
            mel[:, -1, :] = 0.0
        return mel

    def run_chunk(
        self, chunk_mel: np.ndarray, chunk_mel_length: int, context_embeds: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        logits, embeds = self.model.run(
            None,
            {
                "chunk_mel": chunk_mel,
                "chunk_mel_length": np.array(chunk_mel_length, dtype=np.int64),
                "context_embeds": context_embeds,
                "context_length": np.array(context_embeds.shape[1], dtype=np.int64),
            },
        )
        return logits, embeds

    def diarize(
        self,
        waveform: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        topk_fn: Callable[[np.ndarray, int, int], np.ndarray] = stable_topk_indices,
    ) -> np.ndarray:
        waveform = prepare_waveform(waveform, sample_rate)
        mel = self.log_mel(waveform)
        num_mel_frames = mel.shape[1]
        valid_mel_frames = max(num_mel_frames - 1, 0)
        return run_chunked_inference(
            mel,
            valid_mel_frames,
            self.constants,
            self.run_chunk,
            topk_fn=topk_fn,
        )

    def close(self) -> None:
        self.preprocessor_core = None
        self.model = None
        self.constants = {}
        self.active_providers = []


class NemotronDiarizationAdapter(BaseDiarizationAdapter):
    """ManagedModelAdapter for NVIDIA Nemotron-3-Diarization ONNX."""

    def __init__(self, spec: ModelSpec, *, models_dir: Path | None = None):
        super().__init__(spec)
        self._models_dir = models_dir
        self._diarizer: OnnxDiarizer | None = None
        self._device: str | None = None
        self._backend: str = "onnxruntime"
        self._threshold: float = THRESHOLD
        self._merge_gap_ms: int = 150

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        model_filename = str(cfg.get("model_filename") or DEFAULT_MODEL_FILENAME)
        threads = cfg.get("threads")
        self._threshold = float(cfg.get("threshold", THRESHOLD))
        self._merge_gap_ms = int(cfg.get("merge_gap_ms", 150))

        local_dir_val = cfg.get("local_dir") or cfg.get("onnx_dir")
        try:
            if local_dir_val:
                onnx_dir = Path(local_dir_val)
                missing = [
                    f
                    for f in (PREPROCESSOR_FILENAME, model_filename, CONSTANTS_FILENAME)
                    if not (onnx_dir / f).is_file()
                ]
                if missing:
                    raise ModelLoadError(
                        f"Nemotron ONNX files missing in '{onnx_dir}': {', '.join(missing)}"
                    )
            else:
                if "models_dir" in cfg and cfg["models_dir"]:
                    base_models_dir = Path(cfg["models_dir"])
                elif self._models_dir is not None:
                    base_models_dir = self._models_dir
                else:
                    from app.config import get_settings

                    base_models_dir = get_settings().resolved_models_dir()

                cache_dir = base_models_dir / "nemotron-3-diarization"
                raw_repo = str(cfg.get("onnx_repo_id") or cfg.get("model_id") or self.spec.model_id or NEMOTRON_HF_REPO)
                repo_id = NEMOTRON_HF_REPO if raw_repo == "nvidia/Nemotron-3-Diarization" else raw_repo
                onnx_dir = download_nemotron_onnx_files(
                    cache_dir,
                    repo_id=repo_id,
                    model_filename=model_filename,
                )

            self._diarizer = OnnxDiarizer(
                onnx_dir=onnx_dir,
                device=device,
                threads=int(threads) if threads else None,
                model_filename=model_filename,
            )
            providers = self._diarizer.active_providers
            self._backend = (
                "onnxruntime-cuda"
                if any("CUDA" in p for p in providers)
                else "onnxruntime-cpu"
            )
            self._device = device
            self._is_loaded = True
            logger.info(
                "Loaded Nemotron-3-Diarization ONNX (%s) from '%s' using providers=%s",
                model_filename,
                onnx_dir,
                providers,
            )
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"Failed to load Nemotron-3-Diarization ONNX: {exc}") from exc

    def diarize(
        self,
        audio_path: Path | str,
        *,
        max_speakers: int = 8,
        min_speech_ms: int = 100,
    ) -> DiarizationResult:
        if not self._is_loaded or self._diarizer is None:
            raise RuntimeError("NemotronDiarizationAdapter is not loaded.")

        waveform, sr = sf.read(str(audio_path), dtype="float32")
        mono = prepare_waveform(waveform, sr)
        duration_ms = int(round((len(mono) / SAMPLE_RATE) * 1000))
        if len(mono) == 0:
            return DiarizationResult(
                duration_ms=0,
                model_used=self.spec.key,
                backend=self._backend,
                metadata={"providers": list(self._diarizer.active_providers)},
            )

        probs = self._diarizer.diarize(mono, sample_rate=SAMPLE_RATE)
        turns, overlaps = probs_to_turns_and_overlaps(
            probs,
            frame_duration_sec=FRAME_DURATION,
            threshold=self._threshold,
            min_speech_ms=min_speech_ms,
            merge_gap_ms=self._merge_gap_ms,
            max_speakers=max_speakers,
        )
        speaker_changes = detect_speaker_changes(turns)
        speaker_ids = sorted({t.speaker_id for t in turns})

        return DiarizationResult(
            turns=turns,
            overlaps=overlaps,
            speaker_changes=speaker_changes,
            speaker_ids=speaker_ids,
            duration_ms=duration_ms,
            model_used=self.spec.key,
            backend=self._backend,
            metadata={
                "providers": list(self._diarizer.active_providers),
                "num_frames": int(probs.shape[1]),
                "num_model_speakers": int(probs.shape[2]),
                "threshold": self._threshold,
                "merge_gap_ms": self._merge_gap_ms,
            },
        )

    def unload(self) -> None:
        if self._diarizer is not None:
            try:
                self._diarizer.close()
            except Exception:
                pass
            self._diarizer = None
        self._device = None
        self._is_loaded = False
        gc.collect()
