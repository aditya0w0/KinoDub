"""
Gate 0.5: CPU-Only Singing-vs-Speech Classifier powered by PANNs CNN14 (32 kHz AudioSet).

Strictly runs on CPU (0 MiB GPU VRAM) to distinguish background singing vocals from spoken
character dialogue (including dialogue spoken over loud BGM):
  - `p_speech`: AudioSet "Speech" probability (resolved dynamically from class_labels_indices.csv)
  - `p_singing`: AudioSet "Singing" probability (resolved dynamically from class_labels_indices.csv)
  - `singing_ratio = p_singing / (p_singing + p_speech + 1e-6)`

Uses exact PANNs CNN14 architecture and loads `logmel_extractor.melW` directly from the official
`Cnn14_mAP=0.431.pth` checkpoint so mel filterbanks match upstream `panns_inference` bit-for-bit
without requiring `torchlibrosa` or upgrading `torch`/`scipy`.
"""

from __future__ import annotations

import csv
import logging
import math
import threading
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import scipy.signal
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

CNN14_SAMPLE_RATE = 32000
CNN14_N_FFT = 1024
CNN14_HOP_LENGTH = 320
CNN14_MEL_BINS = 64
CNN14_CLASSES_NUM = 527
MIN_ANALYSIS_SAMPLES = 32000  # Pad very short segments (<1.0s) to 1.0s so 6x AvgPool2d never underflows

CNN14_CHECKPOINT_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
CNN14_CHECKPOINT_FILENAME = "Cnn14_mAP=0.431.pth"
AUDIOSET_LABELS_URL = (
    "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/metadata/class_labels_indices.csv"
)
AUDIOSET_LABELS_FILENAME = "class_labels_indices.csv"

# Gate 0.5 calibrated thresholds on original_16k.wav (`singing_ratio` is the primary determinant)
SINGING_HARD_DROP_MIN_RATIO = 0.55
SINGING_HARD_DROP_MIN_P = 0.12
SINGING_LOW_SPEECH_HARD_DROP_MIN_P = 0.05
SINGING_LOW_SPEECH_MAX_P_SPEECH = 0.08

SINGING_WARN_MIN_RATIO = 0.45
SINGING_WARN_MIN_P = 0.05  # Noise floor so near-silent 0.004/0.004 blips do not false-trigger

SINGING_ROFORMER_BLOCK_MIN_RATIO = 0.45
SINGING_ROFORMER_BLOCK_MIN_P = 0.10

SINGING_VAD_OVERRIDE_MIN_RATIO = 0.50
SINGING_VAD_OVERRIDE_MIN_P = 0.10

# Fix 2 & Fix 3 guardrailed gate constants
HEAVY_LEAK_DROP_MAX_VAD = 0.25
HEAVY_LEAK_DROP_MAX_P_SPEECH = 0.10

POST_SEP_KEEP_MIN_P_SPEECH = 0.15
POST_SEP_KEEP_MAX_RATIO = 0.45

# Temporal neighbor smoothing parameters (catches short lyric fragments inside a chorus
# while never overriding clear foreground speech)
NEIGHBOR_MAX_GAP_MS = 2500
NEIGHBOR_MIN_DUR_MS = 800
NEIGHBOR_SELF_WEIGHT = 0.70
NEIGHBOR_SIDE_WEIGHT = 0.15
NEIGHBOR_SPEECH_PROTECT_MIN_P = 0.35
NEIGHBOR_SPEECH_PROTECT_MAX_RATIO = 0.35


def smooth_singing_scores(
    segments: list[dict[str, Any]],
    scores: list[dict[str, float]],
    *,
    max_gap_ms: int = NEIGHBOR_MAX_GAP_MS,
    min_neighbor_dur_ms: int = NEIGHBOR_MIN_DUR_MS,
) -> list[dict[str, float]]:
    """
    Apply temporal neighbor smoothing to `singing_ratio` and `p_singing` across adjacent segments
    within `max_gap_ms`, ignoring short neighbors (< `min_neighbor_dur_ms`, default 0.8s) so
    zero-padded blips never drag down real singing lines. Protects foreground dialogue
    (`p_speech >= 0.35` and `raw_ratio < 0.35`) so singing never smears into spoken dialogue.
    """
    n = len(scores)
    if n == 0:
        return []
    out: list[dict[str, float]] = []
    for i, sc in enumerate(scores):
        raw_r = float(sc["singing_ratio"])
        raw_sg = float(sc["p_singing"])
        raw_sp = float(sc["p_speech"])

        # Protect clear foreground speech from neighbor singing bleed-over
        if raw_sp >= NEIGHBOR_SPEECH_PROTECT_MIN_P and raw_r < NEIGHBOR_SPEECH_PROTECT_MAX_RATIO:
            out.append(
                {
                    **sc,
                    "raw_singing_ratio": round(raw_r, 4),
                    "raw_p_singing": round(raw_sg, 4),
                    "smoothed_singing_ratio": round(raw_r, 4),
                    "smoothed_p_singing": round(raw_sg, 4),
                }
            )
            continue

        w_sum = NEIGHBOR_SELF_WEIGHT
        r_acc = NEIGHBOR_SELF_WEIGHT * raw_r
        sg_acc = NEIGHBOR_SELF_WEIGHT * raw_sg

        cur_s = int(segments[i]["start_ms"])
        cur_e = int(segments[i]["end_ms"])

        if i > 0:
            prev_s = int(segments[i - 1]["start_ms"])
            prev_e = int(segments[i - 1]["end_ms"])
            if (prev_e - prev_s) >= min_neighbor_dur_ms and (cur_s - prev_e) <= max_gap_ms:
                w_sum += NEIGHBOR_SIDE_WEIGHT
                r_acc += NEIGHBOR_SIDE_WEIGHT * float(scores[i - 1]["singing_ratio"])
                sg_acc += NEIGHBOR_SIDE_WEIGHT * float(scores[i - 1]["p_singing"])

        if i + 1 < n:
            next_s = int(segments[i + 1]["start_ms"])
            next_e = int(segments[i + 1]["end_ms"])
            if (next_e - next_s) >= min_neighbor_dur_ms and (next_s - cur_e) <= max_gap_ms:
                w_sum += NEIGHBOR_SIDE_WEIGHT
                r_acc += NEIGHBOR_SIDE_WEIGHT * float(scores[i + 1]["singing_ratio"])
                sg_acc += NEIGHBOR_SIDE_WEIGHT * float(scores[i + 1]["p_singing"])

        sm_r = r_acc / w_sum
        sm_sg = sg_acc / w_sum
        out.append(
            {
                **sc,
                "p_speech": round(raw_sp, 4),
                "p_singing": round(sm_sg, 4),
                "singing_ratio": round(sm_r, 4),
                "raw_p_singing": round(raw_sg, 4),
                "raw_singing_ratio": round(raw_r, 4),
                "smoothed_p_singing": round(sm_sg, 4),
                "smoothed_singing_ratio": round(sm_r, 4),
            }
        )
    return out


def classify_singing_action(
    p_singing: float | None,
    p_speech: float | None,
    singing_ratio: float | None = None,
    *,
    keep_lyrics: bool = False,
) -> str:
    """
    Classify Gate 0.5 action for a segment (`singing_ratio` is the primary determinant):
      - 'hard_drop': (ratio >= 0.55 and p_singing >= 0.12)
                  OR (ratio >= 0.55 and p_singing >= 0.05 and p_speech < 0.08)  [when not keep_lyrics]
      - 'soft_flag': singing_ratio >= 0.45 and p_singing >= 0.05 (grey zone for HITL review)
      - 'keep': Clean speech / dialogue over loud BGM
    """
    if p_singing is None or p_speech is None:
        return "keep"
    ps = float(p_singing)
    sp = float(p_speech)
    ratio = float(singing_ratio) if singing_ratio is not None else (ps / (ps + sp + 1e-6))

    if not keep_lyrics:
        if ratio >= SINGING_HARD_DROP_MIN_RATIO and ps >= SINGING_HARD_DROP_MIN_P:
            return "hard_drop"
        if (
            ratio >= SINGING_HARD_DROP_MIN_RATIO
            and ps >= SINGING_LOW_SPEECH_HARD_DROP_MIN_P
            and sp < SINGING_LOW_SPEECH_MAX_P_SPEECH
        ):
            return "hard_drop"
    if ratio >= SINGING_WARN_MIN_RATIO and ps >= SINGING_WARN_MIN_P:
        return "soft_flag"
    return "keep"


def should_drop_instrumental_heavy_leak(
    is_heavy_leak: bool,
    vad_clean_speech_prob: float | None,
    p_speech: float | None,
    *,
    keep_lyrics: bool = False,
) -> bool:
    """Fix 2: Block BS-RoFormer and drop pure instrumental heavy_leak noise (no RMS floor needed)."""
    if keep_lyrics or not is_heavy_leak:
        return False
    if vad_clean_speech_prob is None or p_speech is None:
        return False
    return (
        float(vad_clean_speech_prob) < HEAVY_LEAK_DROP_MAX_VAD
        and float(p_speech) < HEAVY_LEAK_DROP_MAX_P_SPEECH
    )


def should_keep_post_sep_vad_addition(
    p_speech: float | None,
    singing_ratio: float | None,
    *,
    keep_lyrics: bool = False,
) -> bool:
    """Fix 3: Strict AND filter applied ONLY to regions newly injected by post-sep VAD."""
    if keep_lyrics or p_speech is None or singing_ratio is None:
        return True
    return (
        float(p_speech) >= POST_SEP_KEEP_MIN_P_SPEECH
        and float(singing_ratio) < POST_SEP_KEEP_MAX_RATIO
    )


def should_block_roformer_escalation(
    p_singing: float | None,
    singing_ratio: float | None,
    *,
    keep_lyrics: bool = False,
) -> bool:
    """Return True if Gate 0.5 should block BS-RoFormer vocal amplification on a singing segment."""
    if keep_lyrics or p_singing is None or singing_ratio is None:
        return False
    return (
        float(singing_ratio) >= SINGING_ROFORMER_BLOCK_MIN_RATIO
        and float(p_singing) >= SINGING_ROFORMER_BLOCK_MIN_P
    )


def should_override_vad_immunity(
    p_singing: float | None,
    singing_ratio: float | None,
    *,
    keep_lyrics: bool = False,
) -> bool:
    """Return True if singing scores invalidate Silero VAD speech immunity at Gate 2 / Gate 4."""
    if keep_lyrics or p_singing is None or singing_ratio is None:
        return False
    return (
        float(singing_ratio) >= SINGING_VAD_OVERRIDE_MIN_RATIO
        and float(p_singing) >= SINGING_VAD_OVERRIDE_MIN_P
    )


def _download_file(url: str, dest: Path, timeout_sec: float = 180.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s -> %s", url, dest)
    with httpx.stream("GET", url, follow_redirects=True, timeout=timeout_sec) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)
    return dest


def load_audioset_labels(csv_path: Path) -> list[str]:
    """Load ordered AudioSet display names from `class_labels_indices.csv`."""
    rows: list[tuple[int, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append((int(row["index"]), str(row["display_name"]).strip()))
    rows.sort(key=lambda x: x[0])
    return [name for _, name in rows]


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor, pool_size: tuple[int, int] = (2, 2)) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool_size)


class _PANNsCnn14(nn.Module):
    """Exact PANNs Cnn14 (32 kHz, 64 mel bins, 527 AudioSet classes) for CPU inference."""

    def __init__(self, classes_num: int = CNN14_CLASSES_NUM):
        super().__init__()
        self.register_buffer("melW", torch.zeros(CNN14_N_FFT // 2 + 1, CNN14_MEL_BINS, dtype=torch.float32))
        self.register_buffer("stft_window", torch.hann_window(CNN14_N_FFT, dtype=torch.float32))

        self.bn0 = nn.BatchNorm2d(CNN14_MEL_BINS)
        self.conv_block1 = _ConvBlock(1, 64)
        self.conv_block2 = _ConvBlock(64, 128)
        self.conv_block3 = _ConvBlock(128, 256)
        self.conv_block4 = _ConvBlock(256, 512)
        self.conv_block5 = _ConvBlock(512, 1024)
        self.conv_block6 = _ConvBlock(1024, 2048)

        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes_num, bias=True)

    def _waveform_to_logmel(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: (B, T) float32 on CPU
        stft = torch.stft(
            waveform,
            n_fft=CNN14_N_FFT,
            hop_length=CNN14_HOP_LENGTH,
            win_length=CNN14_N_FFT,
            window=self.stft_window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        # Power spectrogram: (B, freq_bins, time_steps) -> transpose to (B, time_steps, freq_bins)
        power = (stft.real.pow(2) + stft.imag.pow(2)).transpose(1, 2)
        mel = torch.matmul(power, self.melW)  # (B, time_steps, mel_bins)
        logmel = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        return logmel.unsqueeze(1)  # (B, 1, time_steps, mel_bins)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        x = self._waveform_to_logmel(waveform)  # (B, 1, T_frames, 64)
        # PANNs applies bn0 across the mel-bin dimension (transpose dims 1 and 3)
        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        x = self.conv_block1(x, pool_size=(2, 2))
        x = self.conv_block2(x, pool_size=(2, 2))
        x = self.conv_block3(x, pool_size=(2, 2))
        x = self.conv_block4(x, pool_size=(2, 2))
        x = self.conv_block5(x, pool_size=(2, 2))
        x = self.conv_block6(x, pool_size=(1, 1))

        # Mean over frequency bins, then mean+max over time frames
        x = torch.mean(x, dim=3)
        (x1, _) = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        x = x1 + x2
        x = F.relu_(self.fc1(x))
        return torch.sigmoid(self.fc_audioset(x))


def resample_to_32k_mono(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Fast CPU polyphase resample to 32 kHz mono float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if orig_sr == CNN14_SAMPLE_RATE:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if orig_sr <= 0 or arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    g = math.gcd(int(orig_sr), CNN14_SAMPLE_RATE)
    up = CNN14_SAMPLE_RATE // g
    down = int(orig_sr) // g
    resampled = scipy.signal.resample_poly(arr, up, down)
    return np.ascontiguousarray(resampled, dtype=np.float32)


class SingingGateClassifier:
    """
    Lazy-loaded, process-cached CPU PANNs CNN14 singing-vs-speech classifier.
    Guarantees 0 MiB GPU VRAM allocation.
    """

    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = (cache_dir or (Path.home() / ".cache" / "pipe-models" / "panns")).expanduser().resolve()
        self._model: _PANNsCnn14 | None = None
        self._labels: list[str] = []
        self._speech_idx: int = -1
        self._singing_idx: int = -1
        self._lock = threading.Lock()

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            labels_path = _download_file(AUDIOSET_LABELS_URL, self.cache_dir / AUDIOSET_LABELS_FILENAME)
            ckpt_path = _download_file(CNN14_CHECKPOINT_URL, self.cache_dir / CNN14_CHECKPOINT_FILENAME)

            labels = load_audioset_labels(labels_path)
            if "Speech" not in labels or "Singing" not in labels:
                raise RuntimeError("AudioSet label map missing 'Speech' or 'Singing' entries.")
            self._labels = labels
            self._speech_idx = labels.index("Speech")
            self._singing_idx = labels.index("Singing")

            raw_ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            state_dict = raw_ckpt.get("model", raw_ckpt)

            model = _PANNsCnn14(classes_num=len(labels))
            mapped: dict[str, torch.Tensor] = {}
            for k, v in state_dict.items():
                if k == "logmel_extractor.melW":
                    mapped["melW"] = v.float().cpu()
                elif k.startswith(("spectrogram_extractor.", "logmel_extractor.")):
                    continue
                else:
                    mapped[k] = v.cpu()
            missing, unexpected = model.load_state_dict(mapped, strict=False)
            real_missing = [m for m in missing if m != "stft_window"]
            if real_missing:
                raise RuntimeError(f"Missing PANNs CNN14 weights: {real_missing[:8]}")
            if unexpected:
                logger.debug("Ignored extra PANNs keys: %s", unexpected[:5])

            model.eval()
            model.to("cpu")
            self._model = model
            logger.info(
                "Loaded PANNs CNN14 on CPU (0 MiB VRAM) | Speech idx=%d, Singing idx=%d",
                self._speech_idx,
                self._singing_idx,
            )

    def score_segments(
        self,
        audio_32k: np.ndarray,
        segments: list[dict[str, Any]],
        *,
        batch_size: int = 8,
        window_trigger_sec: float = 6.0,
        window_sec: float = 2.5,
        window_stride_sec: float = 2.0,
    ) -> list[dict[str, float]]:
        """
        Score all segments from a 32 kHz mono audio stem on CPU.
        - Segments <= `window_trigger_sec` (6.0s): scored in one pass.
        - Segments > `window_trigger_sec` (6.0s): sliced into `window_sec` (2.5s) windows
          with `window_stride_sec` (2.0s) stride and aggregated via majority voting so a
          mixed monologue + ending ballad segment is judged by what dominates the segment.
        Returns a list aligned 1:1 with `segments`:
          [{"p_speech": ..., "p_singing": ..., "singing_ratio": ..., "window_count": ...}, ...]
        """
        if not segments:
            return []
        self.ensure_loaded()
        assert self._model is not None

        total_samples = len(audio_32k)
        trig_samples = int(round(window_trigger_sec * CNN14_SAMPLE_RATE))
        win_samples = int(round(window_sec * CNN14_SAMPLE_RATE))
        stride_samples = max(1, int(round(window_stride_sec * CNN14_SAMPLE_RATE)))

        # Each work item: (seg_idx, window_idx, audio_chunk)
        work_items: list[tuple[int, int, np.ndarray]] = []
        for idx, seg in enumerate(segments):
            s_idx = max(0, int(round((int(seg["start_ms"]) / 1000.0) * CNN14_SAMPLE_RATE)))
            e_idx = min(total_samples, max(s_idx + 1, int(round((int(seg["end_ms"]) / 1000.0) * CNN14_SAMPLE_RATE))))
            seg_len = e_idx - s_idx

            if seg_len > trig_samples:
                w_idx = 0
                pos = s_idx
                while pos < e_idx:
                    w_end = min(e_idx, pos + win_samples)
                    chunk = audio_32k[pos:w_end]
                    if len(chunk) < MIN_ANALYSIS_SAMPLES:
                        padded = np.zeros(MIN_ANALYSIS_SAMPLES, dtype=np.float32)
                        padded[: len(chunk)] = chunk
                        chunk = padded
                    work_items.append((idx, w_idx, chunk))
                    w_idx += 1
                    if w_end >= e_idx:
                        break
                    pos += stride_samples
            else:
                chunk = audio_32k[s_idx:e_idx]
                if len(chunk) < MIN_ANALYSIS_SAMPLES:
                    padded = np.zeros(MIN_ANALYSIS_SAMPLES, dtype=np.float32)
                    padded[: len(chunk)] = chunk
                    chunk = padded
                work_items.append((idx, 0, chunk))

        # Sort by length to minimize zero-padding inside each CPU batch
        work_items.sort(key=lambda item: len(item[2]))

        per_seg_windows: list[list[dict[str, float]]] = [[] for _ in segments]
        with torch.inference_mode():
            for b_start in range(0, len(work_items), max(1, batch_size)):
                batch = work_items[b_start : b_start + max(1, batch_size)]
                max_len = max(len(arr) for _, _, arr in batch)
                tensor = torch.zeros((len(batch), max_len), dtype=torch.float32, device="cpu")
                for row_i, (_, _, arr) in enumerate(batch):
                    tensor[row_i, : len(arr)] = torch.from_numpy(arr)

                probs = self._model(tensor).numpy()
                for row_i, (seg_idx, _, _) in enumerate(batch):
                    p_sp = float(probs[row_i, self._speech_idx])
                    p_sg = float(probs[row_i, self._singing_idx])
                    ratio = p_sg / (p_sg + p_sp + 1e-6)
                    per_seg_windows[seg_idx].append(
                        {"p_speech": p_sp, "p_singing": p_sg, "singing_ratio": ratio}
                    )

        results: list[dict[str, float]] = []
        for win_list in per_seg_windows:
            if not win_list:
                results.append({"p_speech": 0.0, "p_singing": 0.0, "singing_ratio": 0.0, "window_count": 0})
                continue
            if len(win_list) == 1:
                w = win_list[0]
                results.append(
                    {
                        "p_speech": round(w["p_speech"], 4),
                        "p_singing": round(w["p_singing"], 4),
                        "singing_ratio": round(w["singing_ratio"], 4),
                        "window_count": 1,
                    }
                )
                continue

            # Majority voting across 2.5s windows for segments > 6.0s
            hard_wins = [w for w in win_list if classify_singing_action(w["p_singing"], w["p_speech"], w["singing_ratio"]) == "hard_drop"]
            flag_wins = [w for w in win_list if classify_singing_action(w["p_singing"], w["p_speech"], w["singing_ratio"]) in ("hard_drop", "soft_flag")]
            keep_wins = [w for w in win_list if classify_singing_action(w["p_singing"], w["p_speech"], w["singing_ratio"]) == "keep"]
            n_w = len(win_list)

            if len(hard_wins) > n_w / 2.0:
                pool = hard_wins
            elif len(flag_wins) > n_w / 2.0:
                # Majority flagged (soft+hard) but NOT majority hard_drop -> aggregate in soft_flag band
                pool = flag_wins
                p_sp = float(np.median([w["p_speech"] for w in pool]))
                p_sg = float(np.median([w["p_singing"] for w in pool]))
                ratio = min(SINGING_HARD_DROP_MIN_RATIO - 0.01, float(np.median([w["singing_ratio"] for w in pool])))
                results.append(
                    {
                        "p_speech": round(p_sp, 4),
                        "p_singing": round(p_sg, 4),
                        "singing_ratio": round(ratio, 4),
                        "window_count": n_w,
                        "window_hard_votes": len(hard_wins),
                        "window_flag_votes": len(flag_wins),
                    }
                )
                continue
            else:
                pool = keep_wins if keep_wins else win_list

            results.append(
                {
                    "p_speech": round(float(np.median([w["p_speech"] for w in pool])), 4),
                    "p_singing": round(float(np.median([w["p_singing"] for w in pool])), 4),
                    "singing_ratio": round(float(np.median([w["singing_ratio"] for w in pool])), 4),
                    "window_count": n_w,
                    "window_hard_votes": len(hard_wins),
                    "window_flag_votes": len(flag_wins),
                }
            )
        return results


_SHARED_CLASSIFIER: SingingGateClassifier | None = None
_SHARED_LOCK = threading.Lock()


def get_singing_gate_classifier(cache_dir: Path | None = None) -> SingingGateClassifier:
    """Return a lazily-initialized process-wide CPU SingingGateClassifier instance."""
    global _SHARED_CLASSIFIER
    with _SHARED_LOCK:
        if _SHARED_CLASSIFIER is None or (
            cache_dir is not None and _SHARED_CLASSIFIER.cache_dir != cache_dir.expanduser().resolve()
        ):
            _SHARED_CLASSIFIER = SingingGateClassifier(cache_dir=cache_dir)
        return _SHARED_CLASSIFIER
