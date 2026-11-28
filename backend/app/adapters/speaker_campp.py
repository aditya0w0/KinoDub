"""3D-Speaker CAM++ speaker embedding adapter and cosine similarity utilities."""

from __future__ import annotations

import gc
import logging
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy.signal
import soundfile as sf

from app.adapters.base import BaseSpeakerEmbeddingAdapter, SpeakerEmbeddingResult
from app.core.exceptions import ModelLoadError
from app.core.model_manager import ModelSpec

logger = logging.getLogger(__name__)

CAMPP_MODEL_KEY = "campp-3dspeaker"
CAMPP_DEFAULT_MODEL_ID = "iic/speech_campplus_sv_zh-cn_16k-common"
CAMPP_EMBEDDING_VERSION = "speech_campplus_sv_zh-cn_16k-common"
CAMPP_EMBEDDING_DIM = 192
TARGET_SAMPLE_RATE = 16000


def l2_normalize(vector: Sequence[float] | np.ndarray) -> list[float]:
    """Return an L2-normalized float list (zero vector stays zero)."""
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return []
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        return [0.0] * int(arr.size)
    return [float(x) for x in (arr / norm)]


def cosine_similarity(
    vec_a: Sequence[float] | np.ndarray,
    vec_b: Sequence[float] | np.ndarray,
) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two equal-length embedding vectors."""
    a = np.asarray(vec_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float64).reshape(-1)
    if a.size == 0 or b.size == 0:
        return 0.0
    if a.size != b.size:
        raise ValueError(f"Embedding dimension mismatch: {a.size} != {b.size}")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if not math.isfinite(na) or not math.isfinite(nb) or na <= 1e-12 or nb <= 1e-12:
        return 0.0
    sim = float(np.dot(a, b) / (na * nb))
    if not math.isfinite(sim):
        return 0.0
    return max(-1.0, min(1.0, sim))


def compute_centroid(
    embeddings: Sequence[Sequence[float] | np.ndarray],
    weights: Sequence[float] | None = None,
) -> list[float]:
    """Compute an L2-normalized (optionally weighted) centroid over same-dimension embeddings."""
    if not embeddings:
        return []
    mat = np.asarray(embeddings, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        return []
    # Normalize each vector before averaging so unit-sphere directions combine cleanly
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    unit_mat = mat / norms
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.size != mat.shape[0]:
            raise ValueError(f"Weights length {w.size} does not match embeddings count {mat.shape[0]}")
        w = np.maximum(w, 1e-6)
        centroid = np.average(unit_mat, axis=0, weights=w)
    else:
        centroid = np.mean(unit_mat, axis=0)
    return l2_normalize(centroid)


def _resample_to_16k(samples: np.ndarray, src_sr: int) -> np.ndarray:
    if src_sr == TARGET_SAMPLE_RATE or samples.size == 0:
        return np.ascontiguousarray(samples, dtype=np.float32)
    g = math.gcd(int(src_sr), TARGET_SAMPLE_RATE)
    up = TARGET_SAMPLE_RATE // g
    down = int(src_sr) // g
    resampled = scipy.signal.resample_poly(samples.astype(np.float64), up, down)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def _prepare_mono_16k(audio_input: Any, *, sample_rate: int = TARGET_SAMPLE_RATE) -> tuple[np.ndarray, float]:
    """Load/normalize audio input (file path, numpy array, or torch Tensor) into 16 kHz mono float32."""
    if isinstance(audio_input, (str, Path)):
        path = Path(audio_input)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        src_sr = int(sr)
    else:
        if hasattr(audio_input, "detach") and hasattr(audio_input, "cpu"):
            arr = audio_input.detach().cpu().numpy()
        else:
            arr = np.asarray(audio_input)
        if arr.ndim == 2:
            # Handle (samples, channels) or (channels, samples)
            if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                mono = arr.mean(axis=0)
            else:
                mono = arr.mean(axis=1)
        elif arr.ndim == 1:
            mono = arr
        else:
            raise ValueError(f"Unsupported audio array shape: {arr.shape}")
        if np.issubdtype(mono.dtype, np.integer):
            mono = mono.astype(np.float32) / 32768.0
        else:
            mono = mono.astype(np.float32)
        src_sr = int(sample_rate)

    if mono.size == 0:
        raise ValueError("Cannot extract speaker embedding from empty audio.")
    mono_16k = _resample_to_16k(mono, src_sr)
    if mono_16k.size < 160:
        raise ValueError(f"Audio too short for speaker embedding extraction ({mono_16k.size} samples < 160).")
    duration_sec = float(mono_16k.size) / float(TARGET_SAMPLE_RATE)
    return mono_16k, duration_sec


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(sr: int, n_fft: int, n_mels: int = 40) -> np.ndarray:
    low_mel = _hz_to_mel(np.array([20.0]))[0]
    high_mel = _hz_to_mel(np.array([sr / 2.0]))[0]
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
        if f_center > f_left:
            for k in range(max(0, f_left), min(f_center, fbank.shape[1])):
                fbank[m - 1, k] = (k - f_left) / float(f_center - f_left)
        if f_right > f_center:
            for k in range(max(0, f_center), min(f_right, fbank.shape[1])):
                fbank[m - 1, k] = (f_right - k) / float(f_right - f_center)
    return fbank


def _extract_acoustic_fallback_embedding(mono_16k: np.ndarray, dim: int = CAMPP_EMBEDDING_DIM) -> list[float]:
    """
    Deterministic MFCC + spectral-envelope embedding for explicit offline/test fallback mode.
    Produces a 192-D L2-normalized vector summarizing formant/spectral statistics.
    """
    n_fft = 512
    hop = 160
    if mono_16k.size < n_fft:
        padded = np.zeros(n_fft, dtype=np.float32)
        padded[: mono_16k.size] = mono_16k
        sig = padded
    else:
        sig = mono_16k

    # Pre-emphasis
    emph = np.append(sig[0], sig[1:] - 0.97 * sig[:-1]).astype(np.float64)
    num_frames = max(1, 1 + (emph.size - n_fft) // hop)
    window = np.hamming(n_fft)
    frames = np.zeros((num_frames, n_fft), dtype=np.float64)
    for idx in range(num_frames):
        st = idx * hop
        ed = min(emph.size, st + n_fft)
        frames[idx, : ed - st] = emph[st:ed]
    frames *= window[None, :]

    mag = np.abs(np.fft.rfft(frames, n=n_fft, axis=1))
    power = (mag ** 2) / n_fft
    n_mels = 40
    fbank = _build_mel_filterbank(TARGET_SAMPLE_RATE, n_fft, n_mels=n_mels)
    mel_spec = np.log(np.maximum(power @ fbank.T, 1e-10))

    # Type-II DCT to get cepstral shape coefficients (skip c0 energy DC so volume doesn't dominate)
    n_ceps = 33
    n_idx = np.arange(n_mels, dtype=np.float64)[:, None]
    k_idx = np.arange(n_ceps, dtype=np.float64)[None, :]
    dct_mat = np.cos(np.pi * (n_idx + 0.5) * k_idx / float(n_mels))
    mfcc = (mel_spec @ dct_mat)[:, 1:]  # 32 dims: c1..c32

    mfcc_mean = np.mean(mfcc, axis=0)
    mfcc_std = np.std(mfcc, axis=0)
    if num_frames > 1:
        delta = np.diff(mfcc, axis=0)
        delta_mean = np.mean(delta, axis=0)
        delta_std = np.std(delta, axis=0)
    else:
        delta_mean = np.zeros(32, dtype=np.float64)
        delta_std = np.zeros(32, dtype=np.float64)

    mel_mean_raw = np.mean(mel_spec, axis=0)
    mel_mean = mel_mean_raw - np.mean(mel_mean_raw)
    mel_std = np.std(mel_spec, axis=0)

    # Concatenate 32*4 + 40 + 24 = 192 dimensions
    raw_vec = np.concatenate(
        [mfcc_mean, mfcc_std, delta_mean, delta_std, mel_mean, mel_std[:24]],
        axis=0,
    )
    if raw_vec.size < dim:
        raw_vec = np.pad(raw_vec, (0, dim - raw_vec.size))
    else:
        raw_vec = raw_vec[:dim]
    return l2_normalize(raw_vec)


class CAMPlusPlusEmbeddingAdapter(BaseSpeakerEmbeddingAdapter):
    """
    3D-Speaker CAM++ (`iic/speech_campplus_sv_zh-cn_16k-common`) speaker embedding adapter.

    Supports:
    - GPU execution (`cuda:0`) with automatic CPU fallback when CUDA is unavailable.
    - Lazy weight loading strictly on `load()` via FunASR AutoModel or direct ModelScope + CAMPPlus.
    - Explicit `allow_acoustic_fallback=True` mode for offline tests / degraded environments
      (never activated silently when `allow_acoustic_fallback=False` or in GPU mode).
    - Deterministic `unload()` freeing GPU references and CUDA cache.
    """

    def __init__(self, spec: ModelSpec | None = None):
        if spec is None:
            spec = ModelSpec(
                key=CAMPP_MODEL_KEY,
                display_name="3D-Speaker CAM++",
                category="speaker_embedding",
                model_id=CAMPP_DEFAULT_MODEL_ID,
                estimated_vram_mb=500,
                requires_gpu=False,
                default_precision="float32",
                description="3D-Speaker CAM++ speaker verification embedding extractor.",
                phase=2,
                role="speaker_embedding",
            )
        super().__init__(spec)
        self._model: Any = None
        self._backend: str | None = None
        self._device: str | None = None
        self._embedding_version: str = CAMPP_EMBEDDING_VERSION
        self._fallback_used: bool = False

    def _resolve_runtime_device(self, requested_device: str) -> str:
        req = (requested_device or "cpu").strip()
        if req.startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    return req
            except Exception:
                pass
            logger.warning(
                "CUDA requested ('%s') for CAM++ but CUDA is unavailable; falling back to CPU.",
                req,
            )
            return "cpu"
        return req

    def _load_via_funasr(self, model_id: str, device: str, cfg: dict[str, Any]) -> None:
        from funasr import AutoModel

        hub = str(cfg.get("hub", "ms"))
        logger.info("Loading 3D-Speaker CAM++ '%s' via FunASR AutoModel (hub=%s, device=%s)", model_id, hub, device)
        self._model = AutoModel(
            model=model_id,
            device=device,
            disable_update=True,
            disable_pbar=True,
            disable_log=True,
            hub=hub,
        )
        self._backend = "funasr_automodel"
        self._device = device
        self._fallback_used = False
        self._is_loaded = True

    def _load_via_direct_campplus(self, model_id: str, device: str, cfg: dict[str, Any]) -> None:
        import torch
        from funasr.models.campplus.model import CAMPPlus
        from modelscope.hub.snapshot_download import snapshot_download

        local_dir = cfg.get("model_dir")
        if local_dir:
            model_dir = Path(str(local_dir))
        else:
            cache_dir = cfg.get("cache_dir")
            model_dir = Path(snapshot_download(model_id, cache_dir=str(cache_dir) if cache_dir else None))

        ckpt_path = None
        for candidate in ("campplus_cn_common.bin", "model.pt", "pytorch_model.bin"):
            p = model_dir / candidate
            if p.exists():
                ckpt_path = p
                break
        if ckpt_path is None:
            raise ModelLoadError(f"CAM++ checkpoint not found in {model_dir}")

        model = CAMPPlus(
            feat_dim=80,
            embedding_size=CAMPP_EMBEDDING_DIM,
            growth_rate=32,
            bn_size=4,
            init_channels=128,
            config_str="batchnorm-relu",
            memory_efficient=True,
            output_level="segment",
        )
        state = torch.load(str(ckpt_path), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()
        self._model = model
        self._backend = "campplus_direct"
        self._device = device
        self._fallback_used = False
        self._is_loaded = True

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        cfg = dict(config or {})
        model_id = str(cfg.get("model_id") or self.spec.model_id or CAMPP_DEFAULT_MODEL_ID)
        self._embedding_version = str(cfg.get("embedding_version") or CAMPP_EMBEDDING_VERSION)
        allow_acoustic_fallback = bool(cfg.get("allow_acoustic_fallback", False))
        requested_backend = str(cfg.get("backend", "auto")).lower()

        target_device = self._resolve_runtime_device(device)

        if requested_backend == "acoustic_fallback":
            if not allow_acoustic_fallback:
                raise ModelLoadError(
                    "backend='acoustic_fallback' requested without allow_acoustic_fallback=True."
                )
            if target_device.startswith("cuda"):
                raise ModelLoadError(
                    "Acoustic fallback mode cannot be requested as silent GPU execution; use device='cpu'."
                )
            logger.warning("CAMPlusPlusEmbeddingAdapter loaded in explicit acoustic_fallback mode (CPU).")
            self._model = None
            self._backend = "acoustic_fallback"
            self._device = "cpu"
            self._fallback_used = True
            self._is_loaded = True
            return

        last_exc: Exception | None = None
        try:
            if cfg.get("model_dir") or requested_backend == "campplus_direct":
                self._load_via_direct_campplus(model_id, target_device, cfg)
                return
            self._load_via_funasr(model_id, target_device, cfg)
            return
        except Exception as exc:
            last_exc = exc
            logger.warning("FunASR AutoModel CAM++ load failed (%s); attempting direct CAMPPlus loader.", exc)

        try:
            self._load_via_direct_campplus(model_id, target_device, cfg)
            return
        except Exception as exc:
            last_exc = exc

        if allow_acoustic_fallback and not target_device.startswith("cuda"):
            logger.warning(
                "CAM++ weight load failed (%s); falling back to explicit CPU acoustic_fallback mode.",
                last_exc,
            )
            self._model = None
            self._backend = "acoustic_fallback"
            self._device = "cpu"
            self._fallback_used = True
            self._is_loaded = True
            return

        raise ModelLoadError(f"Failed to load 3D-Speaker CAM++ '{model_id}': {last_exc}") from last_exc

    def extract_embedding(
        self,
        audio_input: Any,
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> SpeakerEmbeddingResult:
        if not self._is_loaded:
            raise RuntimeError("CAMPlusPlusEmbeddingAdapter is not loaded. Call load() first.")

        mono_16k, duration_sec = _prepare_mono_16k(audio_input, sample_rate=sample_rate)
        rms = float(np.sqrt(np.mean(np.square(mono_16k, dtype=np.float64))))
        quality_score = round(
            min(1.0, (min(duration_sec, 8.0) / 8.0) * 0.65 + min(1.0, rms / 0.05) * 0.35),
            4,
        )

        if self._backend == "acoustic_fallback":
            vec = _extract_acoustic_fallback_embedding(mono_16k, dim=CAMPP_EMBEDDING_DIM)
        elif self._backend == "funasr_automodel":
            import torch

            with torch.inference_mode():
                res = self._model.generate(input=mono_16k, fs=TARGET_SAMPLE_RATE)
            if not res or "spk_embedding" not in res[0]:
                raise RuntimeError(f"Unexpected CAM++ AutoModel output: {res!r}")
            raw_emb = res[0]["spk_embedding"]
            if hasattr(raw_emb, "detach"):
                raw_emb = raw_emb.detach().cpu().numpy()
            vec = l2_normalize(np.asarray(raw_emb, dtype=np.float64).reshape(-1))
        elif self._backend == "campplus_direct":
            import torch
            from funasr.models.campplus.utils import extract_feature

            speech_t = torch.from_numpy(mono_16k)
            feats, _, _ = extract_feature([speech_t])
            feats = feats.to(device=self._device or "cpu", dtype=torch.float32)
            with torch.inference_mode():
                out = self._model(feats)
            vec = l2_normalize(out.detach().cpu().numpy().reshape(-1))
        else:
            raise RuntimeError(f"Unsupported CAM++ backend state: {self._backend}")

        return SpeakerEmbeddingResult(
            embedding=vec,
            dim=len(vec),
            embedding_model=self.spec.key or CAMPP_MODEL_KEY,
            embedding_version=self._embedding_version,
            quality_score=quality_score,
            metadata={
                "backend": self._backend,
                "device": self._device,
                "duration_sec": round(duration_sec, 3),
                "sample_rate": TARGET_SAMPLE_RATE,
                "rms": round(rms, 6),
                "fallback_used": self._fallback_used,
            },
        )

    def unload(self) -> None:
        was_cuda = bool(self._device and self._device.startswith("cuda"))
        if self._model is not None:
            try:
                if hasattr(self._model, "to"):
                    self._model.to("cpu")
                inner = getattr(self._model, "model", None)
                if inner is not None and hasattr(inner, "to"):
                    inner.to("cpu")
            except Exception:
                pass
            self._model = None
        self._backend = None
        self._device = None
        self._fallback_used = False
        self._is_loaded = False
        gc.collect()
        if was_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
