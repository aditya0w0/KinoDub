"""Phase 2 Tests: 3D-Speaker CAM++ Embedding Adapter & Persistent Character Registry."""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.base import BaseSpeakerEmbeddingAdapter, SpeakerEmbeddingResult
from app.adapters.speaker_campp import (
    CAMPP_EMBEDDING_DIM,
    CAMPP_EMBEDDING_VERSION,
    CAMPP_MODEL_KEY,
    CAMPlusPlusEmbeddingAdapter,
    compute_centroid,
    cosine_similarity,
    l2_normalize,
)
from app.core.exceptions import ModelLoadError
from app.core.model_manager import ModelSpec
from app.db.database import Database
from app.pipeline.character_registry import (
    CharacterRegistryService,
    extract_clean_speaker_references,
)


def _synth_voice(
    duration_sec: float,
    *,
    sr: int = 16000,
    f0: float = 160.0,
    amp: float = 0.25,
) -> np.ndarray:
    """Synthesize deterministic harmonic formant-like speech waveform."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Fundamental + harmonics with gentle amplitude envelope so it behaves like voiced speech
    sig = (
        0.55 * np.sin(2.0 * np.pi * f0 * t)
        + 0.30 * np.sin(2.0 * np.pi * (2.0 * f0) * t + 0.4)
        + 0.15 * np.sin(2.0 * np.pi * (3.0 * f0) * t + 0.9)
    )
    env = 0.75 + 0.25 * np.sin(2.0 * np.pi * 3.0 * t)
    return (amp * sig * env).astype(np.float32)


def _basis_vec(idx: int, dim: int = 16, secondary_idx: int | None = None, secondary_weight: float = 0.0) -> list[float]:
    v = np.zeros(dim, dtype=np.float64)
    v[idx] = 1.0
    if secondary_idx is not None:
        v[secondary_idx] += secondary_weight
    return l2_normalize(v)


class _StubEmbeddingAdapter(BaseSpeakerEmbeddingAdapter):
    """Deterministic stub embedding adapter keyed by speaker/file marker or spectral frequency."""

    def __init__(
        self,
        *,
        model_key: str = CAMPP_MODEL_KEY,
        embedding_version: str = CAMPP_EMBEDDING_VERSION,
        vectors_by_substring: dict[str, list[float]] | None = None,
    ):
        spec = ModelSpec(
            key=model_key,
            display_name="Stub CAM++",
            category="speaker_embedding",
            model_id="stub/campplus",
            estimated_vram_mb=100,
            requires_gpu=False,
        )
        super().__init__(spec)
        self.embedding_version = embedding_version
        self.vectors_by_substring = vectors_by_substring or {}
        self.load_calls = 0
        self.unload_calls = 0

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        self.load_calls += 1
        self._is_loaded = True

    def extract_embedding(
        self,
        audio_input: Any,
        *,
        sample_rate: int = 16000,
    ) -> SpeakerEmbeddingResult:
        if not self._is_loaded:
            raise RuntimeError("Stub adapter not loaded.")
        key_str = str(audio_input)
        for sub, vec in self.vectors_by_substring.items():
            if sub in key_str:
                norm_vec = l2_normalize(vec)
                return SpeakerEmbeddingResult(
                    embedding=norm_vec,
                    dim=len(norm_vec),
                    embedding_model=self.spec.key,
                    embedding_version=self.embedding_version,
                    quality_score=0.92,
                )
        # Fallback: infer dominant frequency from WAV to produce distinct speaker vectors
        data, sr = sf.read(str(audio_input), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        spec = np.abs(np.fft.rfft(mono))
        freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
        dom_freq = float(freqs[int(np.argmax(spec))]) if spec.size else 150.0
        # Map dominant frequency to deterministic angle
        angle = (dom_freq / 500.0) * (math.pi / 2.0)
        vec = l2_normalize([math.cos(angle), math.sin(angle), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        return SpeakerEmbeddingResult(
            embedding=vec,
            dim=len(vec),
            embedding_model=self.spec.key,
            embedding_version=self.embedding_version,
            quality_score=0.9,
        )

    def unload(self) -> None:
        self.unload_calls += 1
        self._is_loaded = False


# ----------------------------------------------------------------------
# 1. CAM++ Adapter & Similarity Utilities Tests
# ----------------------------------------------------------------------


def test_cosine_similarity_and_centroid_utilities() -> None:
    a = [1.0, 0.0, 0.0]
    b = [1.0, 0.0, 0.0]
    c = [0.0, 1.0, 0.0]
    d = [-1.0, 0.0, 0.0]
    assert cosine_similarity(a, b) == pytest.approx(1.0)
    assert cosine_similarity(a, c) == pytest.approx(0.0)
    assert cosine_similarity(a, d) == pytest.approx(-1.0)
    assert cosine_similarity([0.0, 0.0, 0.0], a) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])

    cen = compute_centroid([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert np.linalg.norm(cen) == pytest.approx(1.0, abs=1e-6)
    assert cen[0] == pytest.approx(cen[1], abs=1e-6)


def test_campp_adapter_lazy_load_strict_no_silent_fallback_and_explicit_fallback(tmp_path: Path) -> None:
    adapter = CAMPlusPlusEmbeddingAdapter()
    assert adapter.is_loaded is False

    wav_44k = tmp_path / "spk_a_44k.wav"
    sf.write(str(wav_44k), _synth_voice(2.5, sr=44100, f0=140.0), 44100)

    with pytest.raises(RuntimeError):
        adapter.extract_embedding(wav_44k)

    # Without allow_acoustic_fallback=True, failing FunASR/ModelScope must raise ModelLoadError (never silent)
    with patch("funasr.AutoModel", side_effect=RuntimeError("offline")), patch.object(
        adapter, "_load_via_direct_campplus", side_effect=RuntimeError("no cache")
    ):
        with pytest.raises(ModelLoadError):
            adapter.load("cpu", {"allow_acoustic_fallback": False})
    assert adapter.is_loaded is False

    # Explicit acoustic fallback in CPU mode works deterministically and handles 44.1k -> 16k resampling
    adapter.load("cpu", {"backend": "acoustic_fallback", "allow_acoustic_fallback": True})
    assert adapter.is_loaded is True

    res_a1 = adapter.extract_embedding(wav_44k)
    res_a2 = adapter.extract_embedding(_synth_voice(2.5, sr=16000, f0=140.0), sample_rate=16000)
    res_b = adapter.extract_embedding(_synth_voice(2.5, sr=16000, f0=340.0), sample_rate=16000)

    assert res_a1.embedding_model == CAMPP_MODEL_KEY
    assert res_a1.embedding_version == CAMPP_EMBEDDING_VERSION
    assert res_a1.dim == CAMPP_EMBEDDING_DIM
    assert np.linalg.norm(res_a1.embedding) == pytest.approx(1.0, abs=1e-5)
    assert res_a1.metadata["backend"] == "acoustic_fallback"

    # Same voice at 44.1k vs 16k should match closely; distinct voice should be lower
    sim_same = cosine_similarity(res_a1.embedding, res_a2.embedding)
    sim_diff = cosine_similarity(res_a1.embedding, res_b.embedding)
    assert sim_same > 0.90
    assert sim_same > sim_diff + 0.15

    adapter.unload()
    assert adapter.is_loaded is False


def test_campp_adapter_gpu_cpu_fallback_and_mocked_funasr_lifecycle(tmp_path: Path) -> None:
    import torch

    class _FakeAutoModel:
        def __init__(self, **kwargs: Any):
            self.kwargs = kwargs
            self.device = kwargs["device"]

        def generate(self, input: Any, fs: int = 16000) -> list[dict[str, Any]]:
            return [{"spk_embedding": torch.ones((1, 192), dtype=torch.float32) * 3.0}]

    adapter = CAMPlusPlusEmbeddingAdapter()
    wav_path = tmp_path / "test.wav"
    sf.write(str(wav_path), _synth_voice(2.0, sr=16000, f0=180.0), 16000)

    # Simulate CUDA unavailable when cuda:0 is requested -> clean CPU fallback
    with patch("torch.cuda.is_available", return_value=False), patch("funasr.AutoModel", side_effect=_FakeAutoModel):
        adapter.load("cuda:0")
        assert adapter.is_loaded is True
        assert adapter._device == "cpu"
        res = adapter.extract_embedding(wav_path)
        assert res.dim == 192
        assert np.linalg.norm(res.embedding) == pytest.approx(1.0, abs=1e-5)
        assert res.metadata["backend"] == "funasr_automodel"
        adapter.unload()
        assert adapter.is_loaded is False
        assert adapter._model is None


# ----------------------------------------------------------------------
# 2. Clean Reference Extraction Tests
# ----------------------------------------------------------------------


def test_extract_clean_references_filters_overlap_singing_and_stitches_short_turns(tmp_path: Path) -> None:
    sr = 16000
    total_sec = 25.5
    orig = np.zeros(int(total_sec * sr), dtype=np.float32)
    sep = np.zeros(int(total_sec * sr), dtype=np.float32)
    music = np.zeros(int(total_sec * sr), dtype=np.float32)

    def _put(buf: np.ndarray, start_s: float, end_s: float, wav: np.ndarray) -> None:
        s = int(start_s * sr)
        e = min(len(buf), s + len(wav))
        buf[s:e] = wav[: e - s]

    # SPK_01: 4 clean short turns (2.0s each = 8.0s total) -> should stitch into one ~8.45s clip using original
    for idx, st in enumerate([0.5, 3.0, 5.5, 8.0]):
        w = _synth_voice(2.0, sr=sr, f0=150.0, amp=0.30)
        _put(orig, st, st + 2.0, w)
        _put(sep, st, st + 2.0, w)
        _put(music, st, st + 2.0, np.full(len(w), 0.005, dtype=np.float32))

    # SPK_01 overlap turn & singing turn (must be excluded!)
    _put(orig, 10.5, 13.0, _synth_voice(2.5, sr=sr, f0=400.0, amp=0.30))
    _put(orig, 13.5, 16.5, _synth_voice(3.0, sr=sr, f0=500.0, amp=0.30))

    # SPK_02: noisy line (bleed ratio > 0.35) -> must pick separated stem
    w2 = _synth_voice(6.5, sr=sr, f0=240.0, amp=0.25)
    _put(sep, 17.0, 23.5, w2)
    _put(orig, 17.0, 23.5, w2 + _synth_voice(6.5, sr=sr, f0=90.0, amp=0.30))
    _put(music, 17.0, 23.5, _synth_voice(6.5, sr=sr, f0=90.0, amp=0.20))

    # SPK_03: < 1.5s clean speech -> must be rejected
    _put(orig, 23.8, 24.8, _synth_voice(1.0, sr=sr, f0=300.0, amp=0.25))

    orig_wav = tmp_path / "original_16k.wav"
    sep_wav = tmp_path / "dialogue_separated_16k.wav"
    music_wav = tmp_path / "music_separated_16k.wav"
    sf.write(str(orig_wav), orig, sr)
    sf.write(str(sep_wav), sep, sr)
    sf.write(str(music_wav), music, sr)

    segments = [
        {"index": 0, "speaker": "SPK_01", "start_ms": 500, "end_ms": 2500, "zh_text": "你好", "music_to_dialogue_rms": 0.05},
        {"index": 1, "speaker": "SPK_01", "start_ms": 3000, "end_ms": 5000, "zh_text": "我是林总", "music_to_dialogue_rms": 0.06},
        {"index": 2, "speaker": "SPK_01", "start_ms": 5500, "end_ms": 7500, "zh_text": "请坐", "music_to_dialogue_rms": 0.05},
        {"index": 3, "speaker": "SPK_01", "start_ms": 8000, "end_ms": 10000, "zh_text": "今天开会", "music_to_dialogue_rms": 0.04},
        # Overlap -> excluded
        {"index": 4, "speaker": "SPK_01", "start_ms": 10500, "end_ms": 13000, "is_overlap": True, "zh_text": "重叠"},
        # Singing -> excluded
        {"index": 5, "speaker": "SPK_01", "start_ms": 13500, "end_ms": 16500, "singing_ratio": 0.62, "zh_text": "唱歌"},
        # SPK_02 high bleed -> should use separated
        {"index": 6, "speaker": "SPK_02", "start_ms": 17000, "end_ms": 23500, "zh_text": "背景音乐很大", "music_to_dialogue_rms": 0.80},
        # SPK_03 < 1.5s -> rejected
        {"index": 7, "speaker": "SPK_03", "start_ms": 23800, "end_ms": 24800, "zh_text": "嗯", "music_to_dialogue_rms": 0.05},
    ]

    refs_dir = tmp_path / "refs"
    refs = extract_clean_speaker_references(
        segments,
        original_audio_path=orig_wav,
        separated_dialogue_path=sep_wav,
        separated_music_path=music_wav,
        output_dir=refs_dir,
        max_refs_per_speaker=3,
    )

    assert "SPK_01" in refs
    assert len(refs["SPK_01"]) == 1
    c1 = refs["SPK_01"][0]
    assert c1.source_type == "original"
    assert c1.stitched is True
    assert c1.segment_indices == [0, 1, 2, 3]
    # 4 * 2.0s + 3 * 0.15s gap = 8.45s
    assert 6.0 <= c1.duration_sec <= 10.0
    assert c1.duration_sec == pytest.approx(8.45, abs=0.05)
    assert Path(c1.audio_path).exists()

    # Check the 150ms silence gap between turn 0 (0..2s) and turn 1 (2.15..4.15s)
    stitched_audio, s_sr = sf.read(c1.audio_path, dtype="float32")
    gap_slice = stitched_audio[int(2.01 * s_sr) : int(2.14 * s_sr)]
    assert np.max(np.abs(gap_slice)) < 1e-4

    # SPK_02 should use separated audio
    assert "SPK_02" in refs
    assert refs["SPK_02"][0].source_type == "separated"
    assert 6.0 <= refs["SPK_02"][0].duration_sec <= 10.0

    # SPK_03 < 1.5s should be rejected
    assert "SPK_03" not in refs


def test_extract_clean_references_rejects_low_snr_and_white_noise_garbage(tmp_path: Path) -> None:
    sr = 16000
    rng = np.random.default_rng(42)

    orig = np.zeros(12 * sr, dtype=np.float32)
    music = np.zeros(12 * sr, dtype=np.float32)

    # Seg 0 (0..4s): pure white noise garbage
    orig[0 : 4 * sr] = (0.15 * rng.standard_normal(4 * sr)).astype(np.float32)
    # Seg 1 (4..8s): weak speech buried in loud music (SNR < 3 dB)
    orig[4 * sr : 8 * sr] = _synth_voice(4.0, sr=sr, f0=180.0, amp=0.08)
    music[4 * sr : 8 * sr] = _synth_voice(4.0, sr=sr, f0=90.0, amp=0.12)
    # Seg 2 (8..10s): near silence
    orig[8 * sr : 10 * sr] = np.full(2 * sr, 1e-6, dtype=np.float32)

    orig_wav = tmp_path / "orig.wav"
    music_wav = tmp_path / "music.wav"
    sf.write(str(orig_wav), orig, sr)
    sf.write(str(music_wav), music, sr)

    segments = [
        {"index": 0, "speaker": "SPK_NOISE", "start_ms": 0, "end_ms": 4000},
        {"index": 1, "speaker": "SPK_LOWSNR", "start_ms": 4000, "end_ms": 8000, "music_to_dialogue_rms": 0.1},
        {"index": 2, "speaker": "SPK_SILENT", "start_ms": 8000, "end_ms": 10000},
    ]

    refs = extract_clean_speaker_references(
        segments,
        original_audio_path=orig_wav,
        separated_music_path=music_wav,
        output_dir=tmp_path / "refs",
    )
    assert refs == {}


# ----------------------------------------------------------------------
# 3. Cross-Episode Matching, Ambiguity Guard, HITL, Duplicates, Versioning
# ----------------------------------------------------------------------


def test_cross_episode_matching_ambiguity_rejection_hitl_and_duplicates(tmp_path: Path) -> None:
    db = Database(tmp_path / "app.db")
    chars_dir = tmp_path / "characters"

    # Register two characters:
    # - Lin Chen (vec basis 0)
    # - Su Wan (vec basis 1)
    # - Twin A & Twin B for ambiguity & duplicate tests
    char_lin = db.create_character(display_name="Lin Chen", speaking_style="calm")
    char_su = db.create_character(display_name="Su Wan", speaking_style="sharp")

    vec_lin = _basis_vec(0, dim=16)
    vec_su = _basis_vec(1, dim=16)

    db.add_character_embedding(
        character_id=char_lin["id"],
        embedding_model=CAMPP_MODEL_KEY,
        embedding=vec_lin,
        embedding_version=CAMPP_EMBEDDING_VERSION,
        quality_score=0.95,
    )
    db.add_character_embedding(
        character_id=char_su["id"],
        embedding_model=CAMPP_MODEL_KEY,
        embedding=vec_su,
        embedding_version=CAMPP_EMBEDDING_VERSION,
        quality_score=0.95,
    )

    # Job 1: SPK_01 matches Lin Chen; SPK_02 is completely unknown (basis 5)
    job1 = db.create_job(filename="ep01.mp4", config={})
    sr = 16000
    ep1_audio = np.zeros(14 * sr, dtype=np.float32)
    ep1_audio[0 : 7 * sr] = _synth_voice(7.0, sr=sr, f0=140.0, amp=0.25)
    ep1_audio[7 * sr : 14 * sr] = _synth_voice(7.0, sr=sr, f0=310.0, amp=0.25)
    ep1_wav = tmp_path / "jobs" / job1["id"] / "audio" / "original_16k.wav"
    ep1_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(ep1_wav), ep1_audio, sr)

    db.replace_job_segments(
        job1["id"],
        [
            {"start_ms": 0, "end_ms": 7000, "zh_text": "第一句", "speaker": "SPK_01"},
            {"start_ms": 7000, "end_ms": 14000, "zh_text": "第二句", "speaker": "SPK_02"},
        ],
    )

    # Stub maps SPK_01 ref clip to near vec_lin (cos > 0.98) and SPK_02 to orthogonal vec (cos = 0.0)
    vec_lin_close = _basis_vec(0, dim=16, secondary_idx=2, secondary_weight=0.10)
    vec_unknown = _basis_vec(5, dim=16)
    stub = _StubEmbeddingAdapter(
        vectors_by_substring={
            "SPK_01": vec_lin_close,
            "SPK_02": vec_unknown,
        }
    )

    svc = CharacterRegistryService(db, characters_dir=chars_dir, embedding_adapter=stub)
    res1 = svc.process_episode_speakers(
        job1["id"],
        original_audio_path=ep1_wav,
        episode_refs_dir=tmp_path / "jobs" / job1["id"] / "audio" / "refs",
    )
    # Adapter loaded & unloaded cleanly
    assert stub.load_calls == 1
    assert stub.unload_calls == 1
    assert stub.is_loaded is False

    by_spk1 = {s["speaker_id"]: s for s in res1["speakers"]}
    assert by_spk1["SPK_01"]["character_id"] == char_lin["id"]
    assert by_spk1["SPK_01"]["match_status"] == "auto_matched"
    assert by_spk1["SPK_01"]["match_confidence"] > 0.95

    # Unknown speaker MUST NOT be auto-merged or auto-assigned
    assert by_spk1["SPK_02"]["character_id"] is None
    assert by_spk1["SPK_02"]["match_status"] == "unassigned"

    segs1 = db.get_job_segments(job1["id"])
    assert segs1[0]["character_id"] == char_lin["id"]
    assert segs1[1]["character_id"] is None

    # Manual HITL assignment for SPK_02 -> new character "Gu Ming"
    char_gu = db.create_character(display_name="Gu Ming")
    assign_res = svc.assign_speaker_to_character(
        job1["id"],
        "SPK_02",
        char_gu["id"],
        add_reference=True,
        transcript="第二句",
    )
    assert assign_res["updated_segments"] == 1
    assert assign_res["added_embedding"] is not None
    assert assign_res["added_reference"] is not None

    persisted_ref_path = Path(assign_res["added_reference"]["audio_path"])
    assert persisted_ref_path.exists()
    assert str(chars_dir / char_gu["id"] / "refs") in str(persisted_ref_path)

    # Delete the job directory on disk -> character reference WAV MUST survive!
    shutil.rmtree(tmp_path / "jobs" / job1["id"])
    assert persisted_ref_path.exists()

    # Job 2 (Episode 2): SPK_09 speaks with Gu Ming's voice -> auto-matched across episodes!
    job2 = db.create_job(filename="ep02.mp4", config={})
    ep2_wav = tmp_path / "jobs" / job2["id"] / "audio" / "original_16k.wav"
    ep2_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(ep2_wav), _synth_voice(7.0, sr=sr, f0=310.0, amp=0.25), sr)
    db.replace_job_segments(
        job2["id"],
        [{"start_ms": 0, "end_ms": 7000, "zh_text": "下一集", "speaker": "SPK_09"}],
    )

    stub.vectors_by_substring["SPK_09"] = _basis_vec(5, dim=16, secondary_idx=6, secondary_weight=0.10)
    res2 = svc.process_episode_speakers(
        job2["id"],
        original_audio_path=ep2_wav,
        episode_refs_dir=tmp_path / "jobs" / job2["id"] / "audio" / "refs",
    )
    assert res2["speakers"][0]["character_id"] == char_gu["id"]
    assert res2["speakers"][0]["match_status"] == "auto_matched"
    assert db.get_job_segments(job2["id"])[0]["character_id"] == char_gu["id"]

    # Ambiguous margin test: create two very close characters (sim ~0.85 and ~0.82 -> margin 0.03 < 0.05)
    char_twin_a = db.create_character(display_name="Twin A")
    char_twin_b = db.create_character(display_name="Twin B")
    # Put Twin A & B around basis 8 & 9 with high overlap
    vec_twin_a = l2_normalize([0, 0, 0, 0, 0, 0, 0, 0, 0.90, 0.435, 0, 0, 0, 0, 0, 0])
    vec_twin_b = l2_normalize([0, 0, 0, 0, 0, 0, 0, 0, 0.435, 0.90, 0, 0, 0, 0, 0, 0])
    # Probe vector slightly closer to Twin A (cos ~0.949 vs ~0.927 -> margin ~0.022 < 0.05)
    vec_probe = l2_normalize([0, 0, 0, 0, 0, 0, 0, 0, 0.73, 0.68, 0, 0, 0, 0, 0, 0])

    db.add_character_embedding(
        character_id=char_twin_a["id"],
        embedding_model=CAMPP_MODEL_KEY,
        embedding=vec_twin_a,
        embedding_version=CAMPP_EMBEDDING_VERSION,
        quality_score=0.9,
    )
    db.add_character_embedding(
        character_id=char_twin_b["id"],
        embedding_model=CAMPP_MODEL_KEY,
        embedding=vec_twin_b,
        embedding_version=CAMPP_EMBEDDING_VERSION,
        quality_score=0.9,
    )

    job3 = db.create_job(filename="ep03.mp4", config={})
    ep3_wav = tmp_path / "ep03.wav"
    sf.write(str(ep3_wav), _synth_voice(7.0, sr=sr, f0=220.0, amp=0.25), sr)
    db.replace_job_segments(
        job3["id"],
        [{"start_ms": 0, "end_ms": 7000, "zh_text": "双胞胎", "speaker": "SPK_AMB"}],
    )
    stub.vectors_by_substring["SPK_AMB"] = vec_probe
    res3 = svc.process_episode_speakers(job3["id"], original_audio_path=ep3_wav)
    amb_spk = res3["speakers"][0]
    # Best score >= 0.72, but margin < 0.05 -> MUST remain unassigned with candidates!
    assert amb_spk["character_id"] is None
    assert amb_spk["match_status"] == "unassigned"
    assert len(amb_spk["candidates"]) >= 2

    # Duplicate character detection: Twin A vs Twin B cosine similarity is 2*0.9*0.435 = 0.783;
    # Add a near-identical clone of Lin Chen so similarity >= 0.80 is caught without auto-merging
    char_lin_dup = db.create_character(display_name="Lin Chen Duplicate")
    db.add_character_embedding(
        character_id=char_lin_dup["id"],
        embedding_model=CAMPP_MODEL_KEY,
        embedding=vec_lin_close,
        embedding_version=CAMPP_EMBEDDING_VERSION,
        quality_score=0.9,
    )
    dups = svc.find_duplicate_characters(similarity_threshold=0.80, embedding_model=CAMPP_MODEL_KEY)
    dup_pairs = {frozenset((d["character_a_id"], d["character_b_id"])) for d in dups}
    assert frozenset((char_lin["id"], char_lin_dup["id"])) in dup_pairs
    # Must NOT auto-merge: both characters still exist independently in DB
    assert db.get_character(char_lin["id"]) is not None
    assert db.get_character(char_lin_dup["id"]) is not None


def test_embedding_model_and_version_isolation(tmp_path: Path) -> None:
    db = Database(tmp_path / "iso.db")
    chars_dir = tmp_path / "characters"

    # Character A has a v1 embedding; Character B has a v2 embedding; Character C has a different model
    c_v1 = db.create_character(display_name="Char V1")
    c_v2 = db.create_character(display_name="Char V2")
    c_other = db.create_character(display_name="Char OtherModel")

    shared_vec = _basis_vec(3, dim=16)
    db.add_character_embedding(
        character_id=c_v1["id"],
        embedding_model=CAMPP_MODEL_KEY,
        embedding=shared_vec,
        embedding_version="v1",
        quality_score=0.95,
    )
    db.add_character_embedding(
        character_id=c_v2["id"],
        embedding_model=CAMPP_MODEL_KEY,
        embedding=shared_vec,
        embedding_version="v2",
        quality_score=0.95,
    )
    db.add_character_embedding(
        character_id=c_other["id"],
        embedding_model="ecapa-tdnn-alt",
        embedding=shared_vec,
        embedding_version="v2",
        quality_score=0.95,
    )

    # Duplicate detection MUST NOT mix v1 and v2 or different embedding models even with identical vectors
    dups_all = CharacterRegistryService(db, characters_dir=chars_dir).find_duplicate_characters(
        similarity_threshold=0.80
    )
    assert dups_all == []

    # Matching under embedding_version="v2" MUST match ONLY c_v2, never c_v1 or c_other
    job = db.create_job(filename="ep_iso.mp4", config={})
    wav = tmp_path / "iso.wav"
    sf.write(str(wav), _synth_voice(6.5, sr=16000, f0=170.0), 16000)
    db.replace_job_segments(
        job["id"],
        [{"start_ms": 0, "end_ms": 6500, "zh_text": "版本隔离", "speaker": "SPK_ISO"}],
    )

    stub_v2 = _StubEmbeddingAdapter(
        model_key=CAMPP_MODEL_KEY,
        embedding_version="v2",
        vectors_by_substring={"SPK_ISO": shared_vec},
    )
    svc = CharacterRegistryService(db, characters_dir=chars_dir, embedding_adapter=stub_v2)
    res = svc.process_episode_speakers(job["id"], original_audio_path=wav)
    spk = res["speakers"][0]
    assert spk["character_id"] == c_v2["id"]
    assert spk["match_status"] == "auto_matched"
    assert [c["character_id"] for c in spk["candidates"]] == [c_v2["id"]]
