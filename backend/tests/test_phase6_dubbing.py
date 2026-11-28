"""Phase 6 Tests: DubbingStage, Duration Fitting, Sidechain Mixing, and Dual-Audio Hardsub Muxing."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.base import BaseTTSAdapter, TTSRequest, TTSResult
from app.config import Settings
from app.core.hardware import HardwareMonitor
from app.core.model_manager import ModelManager, ModelSpec
from app.db.database import Database
from app.pipeline.base import JobPaths, StageContext, read_json
from app.pipeline.stages.dubbing import (
    DubbingStage,
    assemble_speaker_tracks,
    assemble_speaker_tracks_streaming,
    fit_tts_clip_to_slot,
    mix_dubbed_soundtrack,
    mix_dubbed_soundtrack_streaming,
    resolve_tts_model_key,
)
from app.pipeline.stages.hardsub import HardsubRenderStage


def _sine_wave(duration_sec: float, *, sr: int = 24000, freq: float = 220.0, amp: float = 0.25) -> np.ndarray:
    n = max(1, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = amp * (0.7 * np.sin(2.0 * np.pi * freq * t) + 0.3 * np.sin(2.0 * np.pi * 2.0 * freq * t))
    return sig.astype(np.float32)


def _make_test_video(ffmpeg_bin: str, out_mp4: Path, *, duration: float = 4.0) -> None:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s=320x240:d={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=330:duration={duration}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"FFmpeg test video creation failed: {proc.stderr}"


def _ffprobe_streams(ffprobe_bin: str, media_path: Path) -> list[dict[str, Any]]:
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ffprobe failed: {proc.stderr}"
    return json.loads(proc.stdout).get("streams", [])


class MockTTSAdapter(BaseTTSAdapter):
    """Deterministic local TTS mock writing harmonic WAVs whose duration scales with word count."""

    def __init__(self, spec: ModelSpec, *, sample_rate: int = 24000, sec_per_word: float = 0.35):
        super().__init__(spec)
        self.sample_rate = sample_rate
        self.sec_per_word = sec_per_word
        self.requests: list[TTSRequest] = []
        self.load_count = 0
        self.unload_count = 0

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        self.load_count += 1
        self._is_loaded = True

    def unload(self) -> None:
        self.unload_count += 1
        self._is_loaded = False

    def synthesize(self, request: TTSRequest, output_path: Path) -> TTSResult:
        self.requests.append(request)
        words = max(1, len(request.text.split()))
        dur_sec = max(0.35, words * self.sec_per_word)
        freq = 260.0 if (request.speaker_id or "").endswith("01") else 180.0
        wav = _sine_wave(dur_sec, sr=self.sample_rate, freq=freq, amp=0.28)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), wav, self.sample_rate, subtype="PCM_16")
        return TTSResult(
            audio_path=output_path,
            sample_rate=self.sample_rate,
            duration_sec=dur_sec,
            rtf=0.05,
            limitations=["mock_prosody_only"] if request.emotion == "crying" else [],
            metadata={"speaker_id": request.speaker_id, "emotion": request.emotion},
        )

    def map_emotion_instruction(self, emotion: str, intensity: float, delivery: str) -> dict[str, Any]:
        return {"emotion": emotion, "intensity": intensity, "delivery": delivery}

    def capabilities(self) -> dict[str, Any]:
        return {
            "languages": ["id", "en", "zh"],
            "zero_shot_cloning": True,
            "limitations": [],
        }


def _make_ctx(tmp_path: Path, job_id: str, config: dict[str, Any], *, mock_tts: MockTTSAdapter | None = None) -> tuple[StageContext, Database, ModelManager]:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "app.db",
        require_cuda=False,
    )
    db = Database(settings.resolved_db_path())
    db.init_schema()
    json_safe_cfg = {k: v for k, v in config.items() if not callable(v)}
    db.create_job(job_id=job_id, filename="episode01.mp4", config=json_safe_cfg)

    hw = HardwareMonitor(device_index=0)
    # Disable GPU in tests unless explicitly probing hardware so Hardsub uses deterministic CPU libx264
    hw.snapshot = lambda: type("Snap", (), {"gpu_available": False})()  # type: ignore[assignment]
    mm = ModelManager(hardware=hw, require_cuda=False)
    if mock_tts is not None:
        mm.register(mock_tts.spec, lambda _spec: mock_tts)

    paths = JobPaths(settings.resolved_storage_dir(), job_id)
    paths.ensure_dirs()
    ctx = StageContext(
        job_id=job_id,
        config=config,
        paths=paths,
        settings=settings,
        db=db,
        hardware=hw,
        model_manager=mm,
        log_fn=lambda stage, level, msg: db.add_log(job_id, msg, stage_name=stage, level=level),
    )
    return ctx, db, mm


def test_assemble_speaker_tracks_sample_exact_and_overlap_preserved() -> None:
    sr = 44100
    spk_a = _sine_wave(1.5, sr=sr, freq=220.0, amp=0.35)
    spk_b = _sine_wave(1.2, sr=sr, freq=440.0, amp=0.35)

    placements = [
        {"index": 0, "speaker_id": "SPEAKER_00", "start_ms": 500, "end_ms": 2000, "samples": spk_a, "sample_rate": sr},
        {"index": 1, "speaker_id": "SPEAKER_01", "start_ms": 1000, "end_ms": 2200, "samples": spk_b, "sample_rate": sr},
    ]
    dialogue_mix, speaker_tracks, stats = assemble_speaker_tracks(placements, sample_rate=sr, total_duration_ms=3000)

    assert stats["max_sync_error_ms"] < 5.0
    assert stats["speaker_count"] == 2
    assert stats["overlap_pairs_count"] == 1
    assert float(np.max(np.abs(dialogue_mix))) <= 0.99

    # Before 500ms should be silent
    assert float(np.max(np.abs(dialogue_mix[: int(0.45 * sr)]))) < 1e-5
    # During overlap [1100ms, 1900ms], BOTH speakers contribute energy (both 220 Hz and 440 Hz present)
    ov_slice = dialogue_mix[int(1.1 * sr) : int(1.9 * sr)]
    spec = np.abs(np.fft.rfft(ov_slice))
    freqs = np.fft.rfftfreq(ov_slice.size, d=1.0 / sr)
    p_220 = float(np.max(spec[(freqs > 205) & (freqs < 235)]))
    p_440 = float(np.max(spec[(freqs > 425) & (freqs < 455)]))
    assert p_220 > 50.0 and p_440 > 50.0
    assert np.allclose(speaker_tracks["SPEAKER_00"][int(1.2 * sr)], speaker_tracks["SPEAKER_00"][int(1.2 * sr)])


def test_fit_tts_clip_to_slot_natural_stretch_gap_borrow_and_overflow() -> None:
    sr = 24000
    ffmpeg_bin = Settings().resolved_ffmpeg()

    # 1. Natural speech (raw <= slot): no stretching
    short_clip = _sine_wave(0.8, sr=sr, freq=200.0)
    fitted_nat, info_nat = fit_tts_clip_to_slot(short_clip, sr, 1200, ffmpeg_bin=ffmpeg_bin)
    assert info_nat["action"] == "natural"
    assert info_nat["stretch_ratio"] == 1.0
    assert info_nat["duration_overflow"] is False
    assert fitted_nat.shape[0] == short_clip.shape[0]

    # 2. Mild stretch <= 1.25x via real FFmpeg atempo
    mild_clip = _sine_wave(1.2, sr=sr, freq=220.0)
    fitted_mild, info_mild = fit_tts_clip_to_slot(mild_clip, sr, 1000, max_stretch_ratio=1.25, ffmpeg_bin=ffmpeg_bin)
    assert info_mild["duration_overflow"] is False
    assert info_mild["stretch_backend"] == "ffmpeg_atempo"
    assert 1.15 <= info_mild["stretch_ratio"] <= 1.25
    assert abs((fitted_mild.shape[0] / float(sr)) * 1000.0 - 1000.0) <= 30.0

    # 3. Overflow resolved by borrowing safe gap before next segment
    long_clip = _sine_wave(1.5, sr=sr, freq=220.0)
    fitted_gap, info_gap = fit_tts_clip_to_slot(
        long_clip, sr, 1000, max_stretch_ratio=1.25, available_span_ms=1700, ffmpeg_bin=ffmpeg_bin
    )
    assert info_gap["duration_overflow"] is False
    assert info_gap["borrowed_ms"] > 0.0
    assert fitted_gap.shape[0] == long_clip.shape[0]

    # 4. Extreme overflow (> slot * 1.25 with no slack): capped at 1.25x + duration_overflow flagged
    huge_clip = _sine_wave(2.5, sr=sr, freq=220.0)
    fitted_ov, info_ov = fit_tts_clip_to_slot(
        huge_clip, sr, 1000, max_stretch_ratio=1.25, available_span_ms=None, ffmpeg_bin=ffmpeg_bin
    )
    assert info_ov["duration_overflow"] is True
    assert info_ov["stretch_ratio"] == 1.25
    assert info_ov["action"] == "capped_overflow"
    # Not brutally sped up to 1.0s (2.5x); stays ~2.0s (2.5 / 1.25)
    assert (fitted_ov.shape[0] / float(sr)) >= 1.85


def test_mix_dubbed_soundtrack_ducking_sfx_limiter_and_loudness(tmp_path: Path) -> None:
    sr = 44100
    ffmpeg_bin = Settings().resolved_ffmpeg()
    dur_sec = 4.0
    n = int(dur_sec * sr)

    # Dialogue active only in [1.0s, 2.5s]
    dialogue = np.zeros(n, dtype=np.float32)
    dialogue[int(1.0 * sr) : int(2.5 * sr)] = _sine_wave(1.5, sr=sr, freq=300.0, amp=0.4)

    # TIGER-DnR BGM stem: steady 110 Hz tone at 0.25 amp
    bgm_wav = tmp_path / "tiger_music.wav"
    bgm = _sine_wave(dur_sec, sr=sr, freq=110.0, amp=0.25)
    sf.write(str(bgm_wav), np.column_stack([bgm, bgm]), sr, subtype="PCM_16")

    # TIGER-DnR SFX stem: distinct 2500 Hz transient burst at [3.0s, 3.3s]
    sfx_wav = tmp_path / "tiger_sfx.wav"
    sfx = np.zeros(n, dtype=np.float32)
    sfx[int(3.0 * sr) : int(3.3 * sr)] = _sine_wave(0.3, sr=sr, freq=2500.0, amp=0.35)
    sf.write(str(sfx_wav), np.column_stack([sfx, sfx]), sr, subtype="PCM_16")

    # Original source audio for loudness reference
    orig_wav = tmp_path / "original_44k.wav"
    sf.write(str(orig_wav), np.column_stack([bgm * 1.1, bgm * 1.1]), sr, subtype="PCM_16")

    mixed, out_sr, metrics = mix_dubbed_soundtrack(
        dialogue,
        sr,
        tiger_music_path=bgm_wav,
        tiger_sfx_path=sfx_wav,
        original_audio_44k_path=orig_wav,
        dialogue_gain_db=0.0,
        bgm_gain_db=-2.0,
        sfx_gain_db=0.0,
        ducking_db=-8.0,
        ducking_attack_ms=30.0,
        ducking_release_ms=150.0,
        loudness_target_lufs=None,
        ffmpeg_bin=ffmpeg_bin,
    )

    assert out_sr == sr
    assert metrics["bgm_preserved"] is True
    assert metrics["sfx_preserved"] is True
    assert metrics["clipping_samples"] == 0
    assert float(np.max(np.abs(mixed))) <= 0.99
    assert metrics["peak_dbfs"] <= -0.9
    assert metrics["source_lufs"] is not None
    assert metrics["integrated_lufs"] is not None

    # Verify BGM (110 Hz) is measurably ducked during dialogue [1.3s..2.3s] vs silence gap [0.1s..0.8s]
    def _band_rms(seg: np.ndarray, lo: float, hi: float) -> float:
        mono = seg.mean(axis=1)
        spec = np.fft.rfft(mono)
        freqs = np.fft.rfftfreq(mono.size, d=1.0 / sr)
        spec[(freqs < lo) | (freqs > hi)] = 0.0
        filtered = np.fft.irfft(spec, n=mono.size)
        return float(np.sqrt(np.mean(filtered**2)))

    bgm_rms_gap = _band_rms(mixed[int(0.15 * sr) : int(0.85 * sr)], 95.0, 125.0)
    bgm_rms_speech = _band_rms(mixed[int(1.35 * sr) : int(2.35 * sr)], 95.0, 125.0)
    assert bgm_rms_speech < bgm_rms_gap * 0.65, f"Expected ducking: speech={bgm_rms_speech}, gap={bgm_rms_gap}"

    # Verify 2500 Hz SFX burst is preserved at [3.05s..3.25s]
    sfx_rms = _band_rms(mixed[int(3.05 * sr) : int(3.25 * sr)], 2400.0, 2600.0)
    assert sfx_rms > 0.05


def test_dubbing_stage_hitl_cache_character_ref_and_overflow_shorten(tmp_path: Path) -> None:
    spec = ModelSpec(
        key="mock-tts",
        display_name="Mock TTS",
        category="tts",
        model_id="mock/tts",
        estimated_vram_mb=500,
        requires_gpu=False,
    )
    mock_tts = MockTTSAdapter(spec, sample_rate=24000, sec_per_word=0.45)

    shorten_calls: list[bool] = []

    def _shorten_hook(items: list[dict[str, Any]]) -> dict[int, str]:
        # Verify TTS model is ALREADY unloaded when shortening runs!
        assert not mock_tts.is_loaded, "TTS must be unloaded before shortening runs!"
        shorten_calls.append(True)
        return {it["index"]: "Singkat." for it in items}

    cfg = {
        "enable_dubbing": True,
        "tts_model": "mock-tts",
        "target_language": "id",
        "dubbing_shorten_fn": _shorten_hook,
    }
    ctx, db, _mm = _make_ctx(tmp_path, "job_dub_1", cfg, mock_tts=mock_tts)

    # Create persistent character + reference audio
    ref_wav = tmp_path / "lin_mei_ref.wav"
    sf.write(str(ref_wav), _sine_wave(2.0, sr=16000, freq=210.0), 16000, subtype="PCM_16")
    char = db.create_character(display_name="Lin Mei", character_id="char_lin")
    ref = db.add_character_reference(character_id=char["id"], audio_path=str(ref_wav), transcript="你好")
    db.upsert_voice_profile(
        character_id=char["id"],
        tts_model="mock-tts",
        reference_id=ref["id"],
        reference_audio_path=str(ref_wav),
        language="id",
    )

    # Create original 16k + TIGER stems
    ctx.paths.tiger_stems_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(ctx.paths.original_audio_16k), _sine_wave(4.0, sr=16000, freq=180.0, amp=0.2), 16000, subtype="PCM_16")
    sf.write(str(ctx.paths.tiger_music_44k), _sine_wave(4.0, sr=44100, freq=110.0, amp=0.18), 44100, subtype="PCM_16")

    # Populate DB segments (simulating HITL edits overriding working JSON)
    db.replace_job_segments(
        "job_dub_1",
        [
            {
                "start_ms": 200,
                "end_ms": 1600,
                "zh_text": "你好",
                "id_text": "Halo semua",  # 2 words -> 0.9s fits 1.4s slot
                "speaker": "SPEAKER_00",
                "character_id": char["id"],
                "emotion": "happy",
                "emotion_meta": {"intensity": 0.7, "delivery": "bright"},
            },
            {
                "start_ms": 1900,
                "end_ms": 2600,  # 700ms slot, 6 words -> 2.7s raw -> triggers 1-pass shortening
                "zh_text": "太长了",
                "id_text": "Kalimat ini terlalu panjang sekali ya",
                "speaker": "SPEAKER_00",
                "character_id": char["id"],
                "emotion": "angry",
                "emotion_meta": {"intensity": 0.9, "delivery": "sharp"},
            },
        ],
    )

    stage = DubbingStage()
    assert stage.should_skip(ctx) is False
    res = stage.run(ctx)

    assert res.status == "completed"
    assert ctx.paths.dubbed_dialogue_wav.exists()
    assert ctx.paths.dubbed_audio_wav.exists()
    assert ctx.paths.dubbing_manifest_file.exists()
    assert len(shorten_calls) == 1
    assert not mock_tts.is_loaded

    # Verify persistent character reference was passed on every TTS request for char_lin
    assert len(mock_tts.requests) == 3  # 2 initial + 1 shortened regen
    assert all(r.reference_audio_path == str(ref_wav) for r in mock_tts.requests)
    assert mock_tts.requests[-1].text == "Singkat."

    manifest = read_json(ctx.paths.dubbing_manifest_file)
    assert manifest["clip_count"] == 2
    assert manifest["clipping_samples"] == 0
    assert manifest["max_sync_error_ms"] < 5.0
    assert manifest["bgm_preserved"] is True
    assert manifest["clips"][1]["shortened"] is True

    # Re-run WITHOUT force_regenerate -> 100% SHA1 cache hit (0 new TTS calls!)
    # Note: clip 1 was shortened in-memory, so if we update DB or rerun with exact cached clips:
    db.replace_job_segments(
        "job_dub_1",
        [
            {
                "start_ms": 200,
                "end_ms": 1600,
                "zh_text": "你好",
                "id_text": "Halo semua",
                "speaker": "SPEAKER_00",
                "character_id": char["id"],
                "emotion": "happy",
                "emotion_meta": {"intensity": 0.7, "delivery": "bright"},
            },
        ],
    )
    prev_req_count = len(mock_tts.requests)
    stage.run(ctx)
    assert len(mock_tts.requests) == prev_req_count

    # With force_regenerate=True -> bypasses SHA1 cache and calls synthesize again
    ctx.config["force_regenerate"] = True
    stage.run(ctx)
    assert len(mock_tts.requests) == prev_req_count + 1


def test_dubbing_working_json_fallback_and_stem_fallback(tmp_path: Path) -> None:
    spec = ModelSpec(
        key="mock-tts",
        display_name="Mock TTS",
        category="tts",
        model_id="mock/tts",
        estimated_vram_mb=500,
        requires_gpu=False,
    )
    mock_tts = MockTTSAdapter(spec, sample_rate=24000, sec_per_word=0.25)
    cfg = {
        "enable_dubbing": True,
        "tts_model": "mock-tts",
        "target_language": "id",
        "loudness_target_lufs": -16.0,
    }
    ctx, _db, _mm = _make_ctx(tmp_path, "job_fallback", cfg, mock_tts=mock_tts)

    # DB segments empty -> falls back to subtitles_working.json
    ctx.paths.subtitles_working_file.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "index": 0,
                        "start_ms": 100,
                        "end_ms": 1400,
                        "speaker": "SPEAKER_00",
                        "text_zh": "走了",
                        "text_translated": "Ayo pergi",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    # Missing TIGER stems -> falls back gracefully to separated_music_16k
    sf.write(str(ctx.paths.separated_music_16k), _sine_wave(2.5, sr=16000, freq=140.0, amp=0.15), 16000, subtype="PCM_16")
    sf.write(str(ctx.paths.original_audio_16k), _sine_wave(2.5, sr=16000, freq=220.0, amp=0.20), 16000, subtype="PCM_16")

    res = DubbingStage().run(ctx)
    assert res.status == "completed"
    manifest = read_json(ctx.paths.dubbing_manifest_file)
    assert manifest["bgm_preserved"] is True
    assert manifest["bgm_source"] == "separated_music_16k"
    assert manifest["sfx_preserved"] is False
    assert manifest["clipping_samples"] == 0
    assert manifest["integrated_lufs"] is not None
    assert abs(manifest["integrated_lufs"] - (-16.0)) <= 2.5


def test_hardsub_export_only_mode(tmp_path: Path) -> None:
    ffmpeg_bin = Settings().resolved_ffmpeg()
    ffprobe_bin = Settings().resolved_ffprobe()
    hardsub_stage = HardsubRenderStage()

    # export_only + hardsub_mode=none -> should_skip True
    ctx_skip, _, _ = _make_ctx(
        tmp_path / "exp_none",
        "job_exp_none",
        {"enable_dubbing": True, "dubbing_audio_mode": "export_only", "hardsub_mode": "none"},
    )
    assert hardsub_stage.should_skip(ctx_skip) is True

    # export_only + hardsub_mode=id -> renders MP4 with original 1 audio stream and leaves dubbed_mix.wav intact
    ctx_id, db_id, _ = _make_ctx(
        tmp_path / "exp_id",
        "job_exp_id",
        {"enable_dubbing": True, "dubbing_audio_mode": "export_only", "hardsub_mode": "id"},
    )
    _make_test_video(ffmpeg_bin, ctx_id.paths.input_dir / "ep.mp4", duration=2.0)
    sf.write(str(ctx_id.paths.dubbed_audio_wav), _sine_wave(2.0, sr=44100, freq=220.0), 44100, subtype="PCM_16")
    db_id.replace_job_segments(
        "job_exp_id",
        [{"start_ms": 200, "end_ms": 1500, "zh_text": "测试", "id_text": "Tes export only"}],
    )
    assert hardsub_stage.should_skip(ctx_id) is False
    res = hardsub_stage.run(ctx_id)
    assert res.status == "completed"
    assert ctx_id.paths.dubbed_audio_wav.exists()
    streams = _ffprobe_streams(ffprobe_bin, res.output_path)
    audio_streams = [s for s in streams if s["codec_type"] == "audio"]
    assert len(audio_streams) == 1


def test_hardsub_dual_replace_none_and_disabled_via_ffprobe(tmp_path: Path) -> None:
    ffmpeg_bin = Settings().resolved_ffmpeg()
    ffprobe_bin = Settings().resolved_ffprobe()

    # Case 1: enable_dubbing=False -> should_skip True when hardsub_mode=none, untouched 1-stream MP4 when id
    ctx_off, db_off, _ = _make_ctx(
        tmp_path / "off",
        "job_off",
        {"enable_dubbing": False, "hardsub_mode": "none"},
    )
    dub_stage = DubbingStage()
    hardsub_stage = HardsubRenderStage()
    assert dub_stage.should_skip(ctx_off) is True
    assert hardsub_stage.should_skip(ctx_off) is True

    db_off.update_job("job_off", status="running")
    ctx_id, db_id, _ = _make_ctx(
        tmp_path / "id_only",
        "job_id_only",
        {"enable_dubbing": False, "hardsub_mode": "id"},
    )
    _make_test_video(ffmpeg_bin, ctx_id.paths.input_dir / "ep.mp4", duration=2.0)
    db_id.replace_job_segments(
        "job_id_only",
        [{"start_ms": 200, "end_ms": 1500, "zh_text": "测试", "id_text": "Tes subtitel"}],
    )
    res_off = hardsub_stage.run(ctx_id)
    assert res_off.status == "completed"
    streams_off = _ffprobe_streams(ffprobe_bin, res_off.output_path)
    audio_off = [s for s in streams_off if s["codec_type"] == "audio"]
    assert len(audio_off) == 1

    # End-to-end DubbingStage -> HardsubRenderStage ("dual", "replace", and hardsub_mode="none" copy mux)
    spec = ModelSpec(
        key="mock-tts",
        display_name="Mock TTS",
        category="tts",
        model_id="mock/tts",
        estimated_vram_mb=500,
        requires_gpu=False,
    )
    for mode, hardsub_mode, expected_audio_count in [
        ("dual", "id", 2),
        ("replace", "id", 1),
        ("dual", "none", 2),
    ]:
        mock_tts = MockTTSAdapter(spec, sample_rate=24000, sec_per_word=0.3)
        job_id = f"job_{mode}_{hardsub_mode}"
        cfg = {
            "enable_dubbing": True,
            "dubbing_audio_mode": mode,
            "hardsub_mode": hardsub_mode,
            "tts_model": "mock-tts",
            "target_language": "id",
            "source_language": "zh",
        }
        ctx, db, _ = _make_ctx(tmp_path / job_id, job_id, cfg, mock_tts=mock_tts)
        with db.connect() as conn:
            conn.execute("UPDATE jobs SET hardsub_mode = ? WHERE id = ?", (hardsub_mode, job_id))

        _make_test_video(ffmpeg_bin, ctx.paths.input_dir / "ep.mp4", duration=2.5)
        sf.write(str(ctx.paths.original_audio_16k), _sine_wave(2.5, sr=16000, freq=330.0, amp=0.2), 16000, subtype="PCM_16")
        db.replace_job_segments(
            job_id,
            [{"start_ms": 200, "end_ms": 1800, "zh_text": "你好", "id_text": "Halo semuanya", "speaker": "SPEAKER_00"}],
        )

        assert dub_stage.should_skip(ctx) is False
        assert hardsub_stage.should_skip(ctx) is False

        dub_res = dub_stage.run(ctx)
        assert dub_res.status == "completed"
        hs_res = hardsub_stage.run(ctx)
        assert hs_res.status == "completed"
        assert hs_res.output_path is not None and hs_res.output_path.exists()
        if hardsub_mode == "none":
            assert hs_res.metrics["encoder"] == "copy"

        streams = _ffprobe_streams(ffprobe_bin, hs_res.output_path)
        audio_streams = [s for s in streams if s["codec_type"] == "audio"]
        assert len(audio_streams) == expected_audio_count
        assert audio_streams[0]["codec_name"] == "aac"
        assert audio_streams[0].get("tags", {}).get("language") == "ind"
        assert int(audio_streams[0].get("disposition", {}).get("default", 0)) == 1
        if expected_audio_count == 2:
            assert audio_streams[1].get("tags", {}).get("language") == "zho"
            assert int(audio_streams[1].get("disposition", {}).get("default", 0)) == 0


def test_tts_model_alias_resolution_and_streaming_multi_block_mix(tmp_path: Path) -> None:
    # 1. Alias resolution
    hw = HardwareMonitor(device_index=0)
    mm = ModelManager(hardware=hw, require_cuda=False)
    mm.register(
        ModelSpec(
            key="qwen3-tts-0.6b",
            display_name="Qwen3 0.6B",
            category="tts",
            model_id="Qwen/0.6B",
            estimated_vram_mb=500,
            requires_gpu=False,
        ),
        lambda s: MockTTSAdapter(s),
    )
    assert resolve_tts_model_key("qwen3-tts", mm) == "qwen3-tts-0.6b"
    mm.register(
        ModelSpec(
            key="qwen3-tts-1.7b",
            display_name="Qwen3 1.7B",
            category="tts",
            model_id="Qwen/1.7B",
            estimated_vram_mb=500,
            requires_gpu=False,
        ),
        lambda s: MockTTSAdapter(s),
    )
    assert resolve_tts_model_key("qwen3-tts", mm) == "qwen3-tts-1.7b"
    assert resolve_tts_model_key("qwen3-tts-0.6b", mm) == "qwen3-tts-0.6b"
    assert resolve_tts_model_key("none", mm) == "none"

    # 2. Multi-block streaming assembly + streaming mix (1.0s blocks across 4.0s clip + 16k->44.1k resample)
    sr = 44100
    ffmpeg_bin = Settings().resolved_ffmpeg()
    clip_a = tmp_path / "clip_a.wav"
    clip_b = tmp_path / "clip_b.wav"
    sf.write(str(clip_a), _sine_wave(1.5, sr=24000, freq=220.0, amp=0.35), 24000, subtype="PCM_16")
    sf.write(str(clip_b), _sine_wave(1.2, sr=24000, freq=440.0, amp=0.35), 24000, subtype="PCM_16")

    dlg_wav = tmp_path / "dlg_stream.wav"
    stats = assemble_speaker_tracks_streaming(
        [
            {"index": 0, "speaker_id": "speaker_0", "start_ms": 800, "end_ms": 2300, "clip_path": str(clip_a), "sample_rate": 24000},
            {"index": 1, "speaker_id": "speaker_1", "start_ms": 1300, "end_ms": 2500, "clip_path": str(clip_b), "sample_rate": 24000},
        ],
        dlg_wav,
        sample_rate=sr,
        total_duration_ms=4000,
        block_sec=1.0,
    )
    assert dlg_wav.exists()
    assert stats["max_sync_error_ms"] < 5.0
    assert stats["overlap_pairs_count"] == 1
    assert stats["max_frame_rms"] > 0.05

    bgm_16k = tmp_path / "bgm_16k.wav"
    sf.write(str(bgm_16k), _sine_wave(4.0, sr=16000, freq=110.0, amp=0.25), 16000, subtype="PCM_16")
    out_wav = tmp_path / "mixed_stream.wav"
    metrics = mix_dubbed_soundtrack_streaming(
        dlg_wav,
        out_wav,
        separated_music_path=bgm_16k,
        original_audio_16k_path=bgm_16k,
        target_sample_rate=sr,
        ducking_db=-8.0,
        loudness_target_lufs=-16.0,
        ffmpeg_bin=ffmpeg_bin,
        block_sec=1.0,
        dialogue_max_frame_rms=stats["max_frame_rms"],
    )
    assert out_wav.exists()
    assert metrics["bgm_source"] == "separated_music_16k"
    assert metrics["clipping_samples"] == 0
    assert metrics["peak_dbfs"] <= -0.9
    assert metrics["integrated_lufs"] is not None
    assert abs(metrics["integrated_lufs"] - (-16.0)) <= 2.5


def test_qwen3_tts_voice_prompt_caching_and_batch_synthesis(tmp_path: Path) -> None:
    from app.adapters.tts_qwen3 import Qwen3TTSAdapter, default_qwen3_tts_spec

    ref_a = tmp_path / "spk_a.wav"
    ref_b = tmp_path / "spk_b.wav"
    sf.write(str(ref_a), _sine_wave(2.0, sr=24000, freq=200.0), 24000, subtype="PCM_16")
    sf.write(str(ref_b), _sine_wave(2.0, sr=24000, freq=300.0), 24000, subtype="PCM_16")

    class _FakeBatchQwen3:
        def __init__(self) -> None:
            self.prompt_calls = 0
            self.batch_calls = 0

        def create_voice_clone_prompt(self, ref_audio: str, ref_text: str | None = None, x_vector_only_mode: bool = False):
            self.prompt_calls += 1
            return [{"ref": ref_audio, "xvec": x_vector_only_mode}]

        def generate_voice_clone(self, **kwargs: Any):
            texts = kwargs["text"]
            if isinstance(texts, list):
                self.batch_calls += 1
                return [_sine_wave(0.5, sr=24000, freq=220.0) for _ in texts], 24000
            return [_sine_wave(0.5, sr=24000, freq=220.0)], 24000

    fake = _FakeBatchQwen3()
    adapter = Qwen3TTSAdapter(default_qwen3_tts_spec("Qwen/Qwen3-TTS-12Hz-0.6B-Base"))
    adapter.load("cuda:0", {"mock_model": fake})

    reqs = [
        TTSRequest(text=f"Line {i}", language="en", speaker_id=f"spk_{i % 2}", reference_audio_path=str(ref_a if i % 2 == 0 else ref_b))
        for i in range(6)
    ]
    outs = [tmp_path / f"out_{i}.wav" for i in range(6)]
    results = adapter.synthesize_batch(reqs, outs)

    assert len(results) == 6
    assert fake.prompt_calls == 2  # Encoded each unique speaker ref ONCE!
    assert fake.batch_calls == 1
    assert all(p.exists() and p.stat().st_size > 44 for p in outs)
    adapter.unload()
    assert adapter._voice_prompt_cache == {}


def test_dubbing_sequential_cross_speaker_never_overlaps_via_gap_borrow(tmp_path: Path) -> None:
    """Sequential turns by different speakers must NEVER borrow gap over the next speaker's entrance."""
    spec = ModelSpec(
        key="mock-tts",
        display_name="Mock TTS",
        category="tts",
        model_id="mock/tts",
        estimated_vram_mb=500,
        requires_gpu=False,
    )
    # 0.50s/word -> 10 words = 5.0s raw for a 3.3s slot (ratio 1.52x)
    mock_tts = MockTTSAdapter(spec, sample_rate=24000, sec_per_word=0.50)
    cfg = {
        "enable_dubbing": True,
        "tts_model": "mock-tts",
        "target_language": "en",
        "dubbing_auto_shorten": False,
    }
    ctx, db, _mm = _make_ctx(tmp_path, "job_no_cross_overlap", cfg, mock_tts=mock_tts)
    ctx.paths.tiger_stems_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(ctx.paths.original_audio_16k), _sine_wave(10.0, sr=16000, freq=180.0, amp=0.1), 16000, subtype="PCM_16")
    sf.write(str(ctx.paths.tiger_music_44k), _sine_wave(10.0, sr=44100, freq=110.0, amp=0.1), 44100, subtype="PCM_16")

    db.replace_job_segments(
        "job_no_cross_overlap",
        [
            {
                "start_ms": 700,
                "end_ms": 4000,  # 3300ms slot; next speaker starts at 4100ms!
                "zh_text": "你不适合修炼九天玄功",
                "id_text": "You are simply not cut out for practicing this art",  # 10 words = 5.0s raw
                "speaker": "speaker_0",
                "emotion": "neutral",
            },
            {
                "start_ms": 4100,
                "end_ms": 7500,  # Different speaker!
                "zh_text": "既然你不给我那就去死吧",
                "id_text": "Then die right now",  # 4 words = 2.0s raw
                "speaker": "speaker_1",
                "emotion": "angry",
            },
            {
                "start_ms": 8000,
                "end_ms": 9500,  # speaker_0 returns much later
                "zh_text": "太可笑了",
                "id_text": "How ridiculous",
                "speaker": "speaker_0",
                "emotion": "neutral",
            },
        ],
    )

    res = DubbingStage().run(ctx)
    assert res.status == "completed"
    manifest = read_json(ctx.paths.dubbing_manifest_file)
    clip0 = manifest["clips"][0]
    clip1 = manifest["clips"][1]
    # Clip 0 MUST NOT borrow into speaker_1's turn at 4100ms!
    assert clip0["action"] != "gap_borrowed"
    assert clip0["start_ms"] + clip0["fitted_ms"] <= clip1["start_ms"] + 25.0
    assert manifest["overlap_pairs_count"] == 0
