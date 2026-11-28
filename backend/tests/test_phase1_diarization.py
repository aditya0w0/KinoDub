"""Phase 1 Speaker Diarization Tests (Nemotron-3-Diarization ONNX, ASR Sync, Alignment Integration)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.base import AlignedToken, BaseAlignerAdapter, BaseDiarizationAdapter, DiarizationResult, DiarizationTurn, OverlapInterval
from app.adapters.diarization_nemotron import (
    NemotronDiarizationAdapter,
    NumpySpeakerCache,
    compute_chunk_specs,
    detect_speaker_changes,
    prepare_waveform,
    probs_to_turns_and_overlaps,
    resolve_ort_providers,
    run_chunked_inference,
)
from app.config import Settings
from app.core.exceptions import JobCancelledError
from app.core.hardware import HardwareMonitor
from app.core.model_manager import ModelManager, ModelSpec
from app.db.database import Database
from app.pipeline.base import JobPaths, StageContext
from app.pipeline.stages.alignment import ForcedAlignmentStage
from app.pipeline.stages.diarization import (
    DiarizationStage,
    split_text_at_boundaries,
    synchronize_asr_with_diarization,
)


def _make_context(
    tmp_path: Path,
    *,
    config: dict[str, Any] | None = None,
    mm: ModelManager | None = None,
) -> tuple[StageContext, Settings, Database, JobPaths]:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "app.db",
        models_dir=tmp_path / "models",
        require_cuda=False,
        min_free_disk_gb=0.1,
    )
    db = Database(settings.resolved_db_path())
    hw = HardwareMonitor(device_index=0, vram_safety_margin_mb=512, storage_path=settings.resolved_storage_dir())
    manager = mm or ModelManager(hw, require_cuda=False, vram_safety_margin_mb=512)
    job = db.create_job(filename="drama_ep01.mp4", config=config or {})
    job_id = job["id"]
    paths = JobPaths(settings.resolved_storage_dir(), job_id)
    paths.ensure_dirs()
    ctx = StageContext(
        job_id=job_id,
        config=job["config"],
        paths=paths,
        settings=settings,
        db=db,
        hardware=hw,
        model_manager=manager,
        log_fn=lambda *a, **kw: None,
    )
    return ctx, settings, db, paths


# ---------------------------------------------------------------------------
# 1. Pure Frame Decoding, Overlap Detection & Speaker Changes
# ---------------------------------------------------------------------------


def test_probs_to_turns_and_overlaps_decoding_and_gap_merging() -> None:
    # 400 frames = 4000ms at 10ms/frame, 8 speakers
    probs = np.zeros((1, 400, 8), dtype=np.float32)

    # speaker_0: [0, 500ms), 80ms gap [500, 580ms), [580, 1200ms) -> merges to [0, 1200ms)
    probs[0, 0:50, 0] = 0.90
    probs[0, 58:120, 0] = 0.80

    # speaker_0: short 50ms spike at [2000, 2050ms) -> filtered out by min_speech_ms=100
    probs[0, 200:205, 0] = 0.95

    # speaker_1: [1200, 2500ms) touching speaker_0 at 1200ms -> NO overlap
    probs[0, 120:250, 1] = 0.85

    # speaker_2: [2200, 3500ms) overlaps speaker_1 on [2200, 2500ms)
    probs[0, 220:350, 2] = 0.75

    turns, overlaps = probs_to_turns_and_overlaps(
        probs,
        frame_duration_sec=0.01,
        threshold=0.5,
        min_speech_ms=100,
        merge_gap_ms=150,
    )

    assert len(turns) == 3
    assert [(t.speaker_id, t.start_ms, t.end_ms) for t in turns] == [
        ("speaker_0", 0, 1200),
        ("speaker_1", 1200, 2500),
        ("speaker_2", 2200, 3500),
    ]
    assert turns[0].is_overlap is False
    assert turns[0].overlap_speakers == []
    assert turns[1].is_overlap is True
    assert turns[1].overlap_speakers == ["speaker_2"]
    assert turns[2].is_overlap is True
    assert turns[2].overlap_speakers == ["speaker_1"]

    assert len(overlaps) == 1
    assert overlaps[0].start_ms == 2200
    assert overlaps[0].end_ms == 2500
    assert overlaps[0].speakers == ["speaker_1", "speaker_2"]
    assert overlaps[0].confidence == pytest.approx(0.80, abs=1e-3)

    changes = detect_speaker_changes(turns)
    assert len(changes) == 2
    assert changes[0] == {"timestamp_ms": 1200, "from_speaker": "speaker_0", "to_speaker": "speaker_1", "gap_ms": 0}
    assert changes[1] == {"timestamp_ms": 2200, "from_speaker": "speaker_1", "to_speaker": "speaker_2", "gap_ms": -300}


def test_probs_to_turns_empty_and_three_speaker_overlap() -> None:
    turns_empty, ov_empty = probs_to_turns_and_overlaps(np.zeros((1, 0, 8), dtype=np.float32))
    assert turns_empty == [] and ov_empty == []

    probs_2d = np.zeros((200, 4), dtype=np.float32)
    probs_2d[0:100, 0] = 0.9
    probs_2d[50:150, 1] = 0.8
    probs_2d[70:120, 2] = 0.7
    turns, overlaps = probs_to_turns_and_overlaps(probs_2d, min_speech_ms=100, merge_gap_ms=150)
    assert len(turns) == 3
    # [500, 700): {0,1}, [700, 1000): {0,1,2}, [1000, 1200): {1,2}
    assert [(o.start_ms, o.end_ms, o.speakers) for o in overlaps] == [
        (500, 700, ["speaker_0", "speaker_1"]),
        (700, 1000, ["speaker_0", "speaker_1", "speaker_2"]),
        (1000, 1200, ["speaker_1", "speaker_2"]),
    ]


# ---------------------------------------------------------------------------
# 2. Chunked Long-Audio Stitching & Arrival-Order Speaker Cache
# ---------------------------------------------------------------------------


def test_chunked_long_audio_stitching_and_speaker_cache() -> None:
    # 10,000 mel frames = 100.0 seconds -> 4 chunks at 30.4s/chunk (380 * 8 = 3040 mel frames)
    num_mel_frames = 10_000
    valid_mel_frames = num_mel_frames - 1
    subsampling_factor = 8
    chunk_length = 380
    chunk_right_context = 7
    hidden_size = 16
    num_speakers = 8

    specs = compute_chunk_specs(
        num_mel_frames=num_mel_frames,
        valid_mel_frames=valid_mel_frames,
        chunk_length=chunk_length,
        chunk_right_context=chunk_right_context,
        subsampling_factor=subsampling_factor,
    )
    assert len(specs) == 4
    assert specs[0]["start_ms"] == 0 and specs[0]["end_ms"] == 30_400
    assert specs[1]["start_ms"] == 30_400 and specs[1]["end_ms"] == 60_800
    assert specs[2]["start_ms"] == 60_800 and specs[2]["end_ms"] == 91_200
    assert specs[3]["start_ms"] == 91_200 and specs[3]["end_ms"] == 100_000

    constants = {
        "hidden_size": np.array(hidden_size),
        "num_speakers": np.array(num_speakers),
        "subsampling_factor": np.array(subsampling_factor),
        "speaker_cache_length": np.array(188),
        "speaker_cache_silence_frames_per_speaker": np.array(3),
        "prediction_score_threshold": np.array(0.05),
        "latest_frames_score_boost": np.array(0.5),
        "silence_embeds": np.zeros((hidden_size,), dtype=np.float32),
        "min_positive_scores_rate": np.array(0.1),
        "strong_boost_rate": np.array(0.1),
        "weak_boost_rate": np.array(0.2),
        "chunk_length": np.array(chunk_length),
        "chunk_right_context": np.array(chunk_right_context),
        "fifo_length": np.array(188),
        "speaker_cache_update_period": np.array(144),
    }

    mel = np.ones((1, num_mel_frames, 128), dtype=np.float32)
    chunk_calls: list[tuple[int, int]] = []

    def fake_run_chunk(chunk_mel: np.ndarray, chunk_mel_length: int, context_embeds: np.ndarray):
        ctx_len = context_embeds.shape[1]
        chunk_calls.append((chunk_mel.shape[1], ctx_len))
        # Determine how many embed frames correspond to this chunk without lookahead overflow
        embed_len = -(-chunk_mel.shape[1] // subsampling_factor)
        total_embeds = ctx_len + embed_len
        total_logits_frames = total_embeds * subsampling_factor
        logits = np.full((1, total_logits_frames, num_speakers), -5.0, dtype=np.float32)
        # Activate speaker 0 in first half of chunk, speaker 1 in second half
        mid = total_logits_frames // 2
        logits[:, :mid, 0] = 4.0
        logits[:, mid:, 1] = 4.0
        embeds = np.ones((1, total_embeds, hidden_size), dtype=np.float32) * 0.25
        return logits, embeds

    probs = run_chunked_inference(mel, valid_mel_frames, constants, fake_run_chunk)
    assert probs.shape == (1, num_mel_frames, num_speakers)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert len(chunk_calls) == 4
    # Second+ chunks must receive non-empty FIFO/cache context from previous chunks
    assert chunk_calls[0][1] == 0
    assert chunk_calls[1][1] > 0
    assert chunk_calls[2][1] > 0
    assert chunk_calls[3][1] > 0


def test_prepare_waveform_and_provider_resolution() -> None:
    stereo = np.ones((1600, 2), dtype=np.float32)
    mono = prepare_waveform(stereo, 16000)
    assert mono.shape == (1600,)

    with pytest.raises(ValueError):
        prepare_waveform(mono, 44100)
    with pytest.raises(ValueError):
        prepare_waveform(np.ones((2, 1600), dtype=np.float32), 16000)

    assert resolve_ort_providers("cuda:0", ["CUDAExecutionProvider", "CPUExecutionProvider"]) == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert resolve_ort_providers("cuda:0", ["CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    assert resolve_ort_providers("cpu", ["CUDAExecutionProvider", "CPUExecutionProvider"]) == ["CPUExecutionProvider"]


# ---------------------------------------------------------------------------
# 3. Adapter Lifecycle (Lazy Download, Inference, CUDA->CPU Fallback, Unload)
# ---------------------------------------------------------------------------


def test_nemotron_adapter_lazy_load_diarize_and_unload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort

    spec = ModelSpec(
        key="nemotron-3-diarization",
        display_name="Nemotron-3-Diarization",
        category="diarization",
        model_id="joosthel/Nemotron-3-Diarization-ONNX",
        estimated_vram_mb=400,
    )
    models_dir = tmp_path / "models"
    adapter = NemotronDiarizationAdapter(spec, models_dir=models_dir)
    # Construction must NOT create cache directory or download anything
    assert not (models_dir / "nemotron-3-diarization").exists()
    assert adapter.is_loaded is False

    download_calls: list[str] = []

    def fake_hf_download(*, repo_id: str, filename: str, local_dir: str) -> str:
        download_calls.append(filename)
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if filename == "constants.npz":
            np.savez(
                dest,
                hidden_size=np.array(8),
                num_speakers=np.array(8),
                subsampling_factor=np.array(8),
                speaker_cache_length=np.array(188),
                speaker_cache_silence_frames_per_speaker=np.array(3),
                prediction_score_threshold=np.array(0.05),
                latest_frames_score_boost=np.array(0.5),
                silence_embeds=np.zeros((8,), dtype=np.float32),
                min_positive_scores_rate=np.array(0.1),
                strong_boost_rate=np.array(0.1),
                weak_boost_rate=np.array(0.2),
                chunk_length=np.array(380),
                chunk_right_context=np.array(7),
                fifo_length=np.array(188),
                speaker_cache_update_period=np.array(144),
            )
        else:
            dest.write_bytes(b"mock-onnx")
        return str(dest)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_download)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])

    class _FakeOrtSession:
        def __init__(self, path: str, sess_options: Any = None, providers: list[str] | None = None):
            # Force CUDAExecutionProvider failure once to verify fallback to CPUExecutionProvider
            if providers and providers[0] == "CUDAExecutionProvider":
                raise RuntimeError("Simulated CUDA EP init failure")
            self._name = Path(path).name
            self._providers = list(providers or ["CPUExecutionProvider"])

        def get_providers(self) -> list[str]:
            return self._providers

        def run(self, _outputs: Any, feeds: dict[str, Any]) -> list[np.ndarray]:
            if self._name == "preprocessor_core.onnx":
                pre = feeds["preemphasized"]
                n_frames = 1 + max(0, pre.shape[1] - 512) // 160
                return [np.zeros((1, max(1, n_frames), 128), dtype=np.float32)]
            chunk_mel = feeds["chunk_mel"]
            ctx = feeds["context_embeds"]
            embed_len = -(-chunk_mel.shape[1] // 8)
            tot_embeds = ctx.shape[1] + embed_len
            logits = np.full((1, tot_embeds * 8, 8), -4.0, dtype=np.float32)
            # Speaker 0 active across the whole audio
            logits[:, :, 0] = 3.5
            embeds = np.zeros((1, tot_embeds, 8), dtype=np.float32)
            return [logits, embeds]

    monkeypatch.setattr(ort, "InferenceSession", _FakeOrtSession)

    adapter.load("cuda:0", config={"models_dir": str(models_dir)})
    assert adapter.is_loaded is True
    assert set(download_calls) == {"preprocessor_core.onnx", "model.int8.onnx", "constants.npz"}

    wav_path = tmp_path / "sample.wav"
    sf.write(str(wav_path), np.zeros(16000 * 2, dtype=np.float32), 16000)

    res = adapter.diarize(wav_path)
    assert res.backend == "onnxruntime-cpu"
    assert res.duration_ms == 2000
    assert res.speaker_ids == ["speaker_0"]
    assert len(res.turns) == 1
    assert res.turns[0].start_ms == 0
    assert res.turns[0].end_ms >= 1900

    adapter.unload()
    assert adapter.is_loaded is False
    assert adapter._diarizer is None


# ---------------------------------------------------------------------------
# 4. Multi-Speaker ASR Synchronization & Text Conservation
# ---------------------------------------------------------------------------


def test_synchronize_asr_zero_single_and_multi_speaker_splitting() -> None:
    asr_segments = [
        # Seg 0: 0 overlapping turns -> speaker=None, uncertain=True, never discarded
        {"index": 0, "start_ms": 0, "end_ms": 1000, "text": "喂？有人吗？", "uncertain": False},
        # Seg 1: 1 dominant speaker (speaker_0 1800ms) + trivial minority overlap (speaker_1 120ms < 250ms & < 20%)
        {"index": 1, "start_ms": 1000, "end_ms": 3000, "text": "你别走，听我说！", "uncertain": False},
        # Seg 2: 2 non-trivial speaker sub-spans >= 250ms each, Chinese punctuation boundary
        {"index": 2, "start_ms": 3000, "end_ms": 7000, "text": "你别走！我真的错了！", "uncertain": False},
        # Seg 3: 2 non-trivial speaker sub-spans >= 250ms each, NO punctuation -> proportional split
        {"index": 3, "start_ms": 7000, "end_ms": 11000, "text": "今天天气真好我们一起去吃饭吧", "uncertain": False},
        # Seg 4: 1-char interjection across 2 speakers -> must NOT split into empty string
        {"index": 4, "start_ms": 11000, "end_ms": 12000, "text": "哼", "uncertain": False},
    ]

    turns = [
        # For Seg 1
        DiarizationTurn(speaker_id="speaker_0", start_ms=1000, end_ms=2950, confidence=0.92),
        DiarizationTurn(speaker_id="speaker_1", start_ms=2880, end_ms=3000, confidence=0.80),
        # For Seg 2 (split around 4600ms -> 40% / 60%)
        DiarizationTurn(speaker_id="speaker_0", start_ms=3000, end_ms=4600, confidence=0.90),
        DiarizationTurn(speaker_id="speaker_1", start_ms=4600, end_ms=7000, confidence=0.88),
        # For Seg 3 (with a 200ms silence gap [8900, 9100] inside segment)
        DiarizationTurn(speaker_id="speaker_1", start_ms=7000, end_ms=8900, confidence=0.85),
        DiarizationTurn(speaker_id="speaker_0", start_ms=9100, end_ms=11000, confidence=0.91),
        # For Seg 4
        DiarizationTurn(speaker_id="speaker_0", start_ms=11000, end_ms=11500, confidence=0.9),
        DiarizationTurn(speaker_id="speaker_1", start_ms=11500, end_ms=12000, confidence=0.9),
    ]
    overlaps = [OverlapInterval(start_ms=2880, end_ms=2950, speakers=["speaker_0", "speaker_1"], confidence=0.86)]

    synced = synchronize_asr_with_diarization(asr_segments, turns, overlaps)

    # Seg 0 + Seg 1 + 2 split parts of Seg 2 + 2 split parts of Seg 3 + Seg 4 = 7 segments
    assert len(synced) == 7
    assert [s["index"] for s in synced] == list(range(7))

    # Seg 0: 0 overlaps -> preserved, speaker=None, uncertain=True
    s0 = synced[0]
    assert s0["text"] == "喂？有人吗？"
    assert s0["speaker"] is None
    assert s0["speaker_confidence"] == 0.0
    assert s0["uncertain"] is True
    assert s0["orig_asr_index"] == 0
    assert s0["orig_start_ms"] == 0 and s0["orig_end_ms"] == 1000

    # Seg 1: dominant speaker_0 + minority overlap flagged
    s1 = synced[1]
    assert s1["speaker"] == "speaker_0"
    assert s1["speaker_confidence"] == pytest.approx(0.92, abs=1e-3)
    assert s1["is_overlap"] is True
    assert s1["overlap_speakers"] == ["speaker_1"]
    assert s1["orig_asr_index"] == 1

    # Seg 2: split at Chinese punctuation '！' with exact text conservation
    s2a, s2b = synced[2], synced[3]
    assert s2a["speaker"] == "speaker_0" and s2b["speaker"] == "speaker_1"
    assert s2a["text"] == "你别走！"
    assert s2b["text"] == "我真的错了！"
    assert s2a["text"] + s2b["text"] == "你别走！我真的错了！"
    assert s2a["start_ms"] < s2a["end_ms"] <= s2b["start_ms"] < s2b["end_ms"]
    assert s2a["orig_asr_index"] == 2 and s2b["orig_asr_index"] == 2
    assert s2a["orig_start_ms"] == 3000 and s2a["orig_end_ms"] == 7000
    assert s2b["orig_start_ms"] == 3000 and s2b["orig_end_ms"] == 7000

    # Seg 3: proportional split with internal gap bridged & exact concatenation
    s3a, s3b = synced[4], synced[5]
    assert s3a["speaker"] == "speaker_1" and s3b["speaker"] == "speaker_0"
    assert s3a["text"] + s3b["text"] == "今天天气真好我们一起去吃饭吧"
    assert s3a["start_ms"] == 7000 and s3a["end_ms"] == 9000
    assert s3b["start_ms"] == 9000 and s3b["end_ms"] == 11000
    assert s3a["orig_asr_index"] == 3 and s3b["orig_asr_index"] == 3

    # Seg 4: 1-char segment preserved without empty text
    s4 = synced[6]
    assert s4["text"] == "哼"
    assert s4["is_overlap"] is True
    assert s4["orig_asr_index"] == 4


def test_split_text_at_boundaries_exact_conservation() -> None:
    text = "哼，你以为你是谁？滚出去！"
    parts = split_text_at_boundaries(text, [300, 1200, 1000])
    assert len(parts) == 3
    assert "".join(parts) == text
    assert all(len(p) > 0 for p in parts)


# ---------------------------------------------------------------------------
# 5. DiarizationStage, Dual-Audio Telemetry, Alignment Integration & Fallback
# ---------------------------------------------------------------------------


class _StubDiarizer(BaseDiarizationAdapter):
    def __init__(self, spec: ModelSpec, *, fail_on: str | None = None):
        super().__init__(spec)
        self.seen_audio_paths: list[Path] = []
        self._fail_on = fail_on

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        if self._fail_on == "load":
            raise RuntimeError("Simulated Nemotron download failure")
        if self._fail_on == "cancel":
            raise JobCancelledError("Cancelled during load")
        self._is_loaded = True

    def diarize(
        self,
        audio_path: Path | str,
        *,
        max_speakers: int = 8,
        min_speech_ms: int = 100,
    ) -> DiarizationResult:
        self.seen_audio_paths.append(Path(audio_path))
        turns = [
            DiarizationTurn(speaker_id="speaker_0", start_ms=0, end_ms=900, confidence=0.91),
            DiarizationTurn(speaker_id="speaker_1", start_ms=900, end_ms=2000, confidence=0.87),
        ]
        return DiarizationResult(
            turns=turns,
            overlaps=[],
            speaker_changes=[{"timestamp_ms": 900, "from_speaker": "speaker_0", "to_speaker": "speaker_1", "gap_ms": 0}],
            speaker_ids=["speaker_0", "speaker_1"],
            duration_ms=2000,
            model_used=self.spec.key,
            backend="onnxruntime-cpu",
        )

    def unload(self) -> None:
        self._is_loaded = False


class _StubAligner(BaseAlignerAdapter):
    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        self._is_loaded = True

    def align(self, audio_path: str, text: str, *, language: str = "zh") -> list[AlignedToken]:
        return [AlignedToken(text=text, start_ms=50, end_ms=450)]

    def unload(self) -> None:
        self._is_loaded = False


def test_diarization_stage_dual_audio_and_alignment_integration(tmp_path: Path) -> None:
    ctx, _, _, paths = _make_context(
        tmp_path,
        config={"enable_diarization": True, "enable_alignment": True},
    )
    stub_diar = _StubDiarizer(
        ModelSpec(
            key="nemotron-3-diarization",
            display_name="Nemotron-3-Diarization",
            category="diarization",
            model_id="stub",
            estimated_vram_mb=400,
        )
    )
    ctx.model_manager.register(stub_diar.spec, lambda _s: stub_diar)
    ctx.model_manager.register(
        ModelSpec(
            key="qwen3-forced-aligner-0.6b",
            display_name="Aligner",
            category="aligner",
            model_id="stub",
            estimated_vram_mb=200,
        ),
        lambda spec: _StubAligner(spec),
    )

    # Write both original_16k.wav and separated dialogue_separated_16k.wav
    t = np.linspace(0, 2.0, 32000, endpoint=False, dtype=np.float32)
    sf.write(str(paths.original_audio_16k), 0.4 * np.sin(2 * np.pi * 440 * t), 16000)
    sf.write(str(paths.separated_dialogue_16k), 0.2 * np.sin(2 * np.pi * 440 * t), 16000)

    asr_raw_payload = {
        "immutable": True,
        "source_language": "zh",
        "segments": [{"index": 0, "start_ms": 0, "end_ms": 2000, "text": "你别走！我错了！"}],
    }
    paths.asr_raw_file.write_text(json.dumps(asr_raw_payload, ensure_ascii=False), encoding="utf-8")
    asr_raw_bytes_before = paths.asr_raw_file.read_bytes()

    stage = DiarizationStage()
    assert stage.should_skip(ctx) is False
    res = stage.run(ctx)
    assert res.status == "completed"
    assert res.output_path == paths.diarization_file

    # Dual-audio awareness: used separated_dialogue_16k and recorded RMS comparison vs original_16k
    assert stub_diar.seen_audio_paths == [paths.separated_dialogue_16k]
    diar_json = json.loads(paths.diarization_file.read_text(encoding="utf-8"))
    assert diar_json["enabled"] is True
    assert diar_json["audio_source"] == "separated_dialogue"
    assert diar_json["original_audio_path"] == str(paths.original_audio_16k)
    assert diar_json["audio_rms_comparison"]["rms_ratio"] == pytest.approx(0.5, abs=0.05)
    assert diar_json["synchronized_segment_count"] == 2
    assert set(diar_json["speaker_stats"].keys()) == {"speaker_0", "speaker_1"}

    # asr_diarized.json written with split segments; asr_raw.json 100% untouched
    diarized_asr = json.loads(paths.asr_diarized_file.read_text(encoding="utf-8"))
    assert diarized_asr["synchronized"] is True
    assert len(diarized_asr["segments"]) == 2
    assert diarized_asr["segments"][0]["speaker"] == "speaker_0"
    assert diarized_asr["segments"][1]["speaker"] == "speaker_1"
    assert paths.asr_raw_file.read_bytes() == asr_raw_bytes_before

    # Alignment reads asr_diarized.json when enable_diarization=True and preserves speaker fields
    align_res = ForcedAlignmentStage().run(ctx)
    assert align_res.status == "completed"
    aligned_json = json.loads(paths.aligned_file.read_text(encoding="utf-8"))
    assert aligned_json["source_asr_file"] == str(paths.asr_diarized_file)
    assert len(aligned_json["segments"]) == 2
    assert aligned_json["segments"][0]["speaker"] == "speaker_0"
    assert aligned_json["segments"][1]["speaker"] == "speaker_1"
    assert paths.asr_raw_file.read_bytes() == asr_raw_bytes_before


def test_diarization_stage_default_skip_and_graceful_fallback(tmp_path: Path) -> None:
    # Default config -> should_skip is True
    ctx_default, _, _, _ = _make_context(tmp_path, config={})
    assert DiarizationStage().should_skip(ctx_default) is True

    # Failure in Nemotron -> graceful fallback, never crashes job
    ctx_fail, _, _, paths_fail = _make_context(tmp_path / "fail", config={"enable_diarization": True})
    sf.write(str(paths_fail.original_audio_16k), np.zeros(16000, dtype=np.float32), 16000)
    raw_seg = {"index": 0, "start_ms": 0, "end_ms": 1000, "text": "你好"}
    paths_fail.asr_raw_file.write_text(json.dumps({"segments": [raw_seg]}, ensure_ascii=False), encoding="utf-8")

    # Unregistered model triggers ModelLoadError -> graceful fallback
    res = DiarizationStage().run(ctx_fail)
    assert res.status == "skipped"
    assert res.metrics["fallback"] is True
    diar_json = json.loads(paths_fail.diarization_file.read_text(encoding="utf-8"))
    assert diar_json["enabled"] is False
    assert diar_json["fallback"] is True
    diar_asr = json.loads(paths_fail.asr_diarized_file.read_text(encoding="utf-8"))
    assert diar_asr["synchronized"] is False
    assert diar_asr["segments"] == [raw_seg]

    # JobCancelledError MUST propagate
    ctx_cancel, _, _, paths_cancel = _make_context(tmp_path / "cancel", config={"enable_diarization": True})
    sf.write(str(paths_cancel.original_audio_16k), np.zeros(16000, dtype=np.float32), 16000)
    ctx_cancel.model_manager.register(
        ModelSpec(
            key="nemotron-3-diarization",
            display_name="Nemotron-3-Diarization",
            category="diarization",
            model_id="stub",
            estimated_vram_mb=400,
        ),
        lambda spec: _StubDiarizer(spec, fail_on="cancel"),
    )
    with pytest.raises(JobCancelledError):
        DiarizationStage().run(ctx_cancel)
