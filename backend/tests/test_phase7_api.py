"""Phase 7 Backend Tests: REST API Extensions & Integration Tests via FastAPI TestClient."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.speaker_campp import CAMPP_EMBEDDING_VERSION, CAMPP_MODEL_KEY
from app.config import Settings
from app.main import create_app
from app.pipeline.base import JobPaths, write_json_atomic


def _write_test_wav(path: Path, *, duration_sec: float = 1.0, sr: int = 16000, freq: float = 220.0, amp: float = 0.25) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), sig, sr, subtype="PCM_16")
    return path


@pytest.fixture()
def api_ctx(tmp_path: Path) -> dict[str, Any]:
    storage_dir = tmp_path / "storage"
    db_path = storage_dir / "app.db"
    models_dir = tmp_path / "models"
    laya_dir = tmp_path / "laya"
    settings = Settings(
        storage_dir=storage_dir,
        db_path=db_path,
        models_dir=models_dir,
        laya_learner_dir=laya_dir,
        require_cuda=False,
        auto_start_worker=False,
    )
    app = create_app(settings)
    client = TestClient(app)
    db = app.state.db
    return {"app": app, "client": client, "db": db, "settings": settings, "storage_dir": storage_dir}


def _seed_job_with_segments(
    ctx: dict[str, Any],
    *,
    job_id: str = "job_phase7_01",
    config: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], JobPaths]:
    db = ctx["db"]
    settings = ctx["settings"]
    job = db.create_job(
        filename="episode01.mp4",
        job_id=job_id,
        config={
            "target_language": "id",
            "tts_model": "mock-tts",
            "hardsub_mode": "id",
            **(config or {}),
        },
        metadata={"has_video": True, "duration_sec": 6.0, "width": 1080, "height": 1920, **(metadata or {})},
    )
    paths = JobPaths(settings.resolved_storage_dir(), job_id)
    paths.ensure_dirs()
    db.replace_job_segments(
        job_id,
        [
            {
                "start_ms": 0,
                "end_ms": 2000,
                "zh_text": "你怎么敢这样对我！",
                "id_text": "Beraninya kau memperlakukanku seperti ini!",
                "speaker": "SPEAKER_00",
                "speaker_confidence": 0.91,
                "is_overlap": False,
                "emotion": "angry",
                "emotion_meta": {"emotion": "angry", "intensity": 0.8, "delivery": "shouted", "confidence": 0.88},
            },
            {
                "start_ms": 2100,
                "end_ms": 4200,
                "zh_text": "对不起，我不是故意的。",
                "id_text": "Maaf, aku tidak sengaja.",
                "speaker": "SPEAKER_01",
                "speaker_confidence": 0.85,
                "is_overlap": True,
                "emotion": "sad",
                "emotion_meta": {"emotion": "sad", "intensity": 0.6, "delivery": "soft", "confidence": 0.81},
            },
        ],
    )
    return job, paths


# ---------------------------------------------------------------------------
# 1. Segments Serialization & Patching (character_id, emotion, emotion_meta)
# ---------------------------------------------------------------------------


def test_segments_serialization_and_patch_fields(api_ctx: dict[str, Any]) -> None:
    client: TestClient = api_ctx["client"]
    job, paths = _seed_job_with_segments(api_ctx)

    resp = client.get(f"/api/jobs/{job['id']}/segments")
    assert resp.status_code == 200
    data = resp.json()
    assert data["dubbing_ready"] is False
    assert data["dubbing_manifest"] is None
    assert len(data["segments"]) == 2

    seg0 = data["segments"][0]
    assert seg0["character_id"] is None
    assert seg0["speaker_confidence"] == pytest.approx(0.91)
    assert seg0["is_overlap"] is False
    assert seg0["emotion_meta"]["delivery"] == "shouted"
    assert seg0["dub_audio_path"] is None
    assert data["segments"][1]["is_overlap"] is True

    # Incremental patch: update speaker, character_id, emotion, emotion_meta; zh_text must stay immutable
    patch_resp = client.patch(
        f"/api/jobs/{job['id']}/segments",
        json={
            "segments": [
                {
                    "seq_index": 0,
                    "zh_text": "SHOULD_NOT_CHANGE",
                    "id_text": "Kenapa kau tega begitu?!",
                    "speaker": "SPEAKER_09",
                    "character_id": "char_lin",
                    "speaker_confidence": 0.99,
                    "is_overlap": True,
                    "emotion": "hurt",
                    "emotion_meta": {"intensity": 0.95, "delivery": "trembling"},
                }
            ]
        },
    )
    assert patch_resp.status_code == 200
    patched0 = patch_resp.json()["segments"][0]
    assert patched0["zh_text"] == "你怎么敢这样对我！"
    assert patched0["id_text"] == "Kenapa kau tega begitu?!"
    assert patched0["speaker"] == "SPEAKER_09"
    assert patched0["character_id"] == "char_lin"
    assert patched0["speaker_confidence"] == pytest.approx(0.99)
    assert patched0["is_overlap"] is True
    assert patched0["emotion"] == "hurt"
    assert patched0["emotion_meta"]["intensity"] == pytest.approx(0.95)
    assert patched0["emotion_meta"]["delivery"] == "trembling"
    assert patched0["emotion_meta"]["confidence"] == pytest.approx(0.88)

    # Clear speaker, character_id, emotion via empty string ("") and emotion_meta via {}
    clear_resp = client.patch(
        f"/api/jobs/{job['id']}/segments",
        json={
            "segments": [
                {
                    "seq_index": 0,
                    "speaker": "",
                    "character_id": "",
                    "emotion": "",
                    "emotion_meta": {},
                }
            ]
        },
    )
    assert clear_resp.status_code == 200
    cleared0 = clear_resp.json()["segments"][0]
    assert cleared0["speaker"] is None
    assert cleared0["character_id"] is None
    assert cleared0["emotion"] is None
    assert cleared0["emotion_meta"] == {}

    # replace_all=True applies all fields including zh_text
    replace_resp = client.patch(
        f"/api/jobs/{job['id']}/segments",
        json={
            "replace_all": True,
            "segments": [
                {
                    "start_ms": 100,
                    "end_ms": 1800,
                    "zh_text": "新台词",
                    "id_text": "Dialog baru",
                    "speaker": "SPEAKER_02",
                    "character_id": "char_new",
                    "speaker_confidence": 0.77,
                    "is_overlap": True,
                    "emotion": "calm",
                    "emotion_meta": {"intensity": 0.3, "delivery": "whisper"},
                }
            ],
        },
    )
    assert replace_resp.status_code == 200
    rep0 = replace_resp.json()["segments"][0]
    assert rep0["zh_text"] == "新台词"
    assert rep0["character_id"] == "char_new"
    assert rep0["emotion"] == "calm"
    assert rep0["emotion_meta"] == {"intensity": 0.3, "delivery": "whisper"}

    # Verify dubbing_ready + dubbing_manifest appear once artifacts exist
    _write_test_wav(paths.dubbed_audio_wav, duration_sec=0.5, sr=44100)
    write_json_atomic(paths.dubbing_manifest_file, {"job_id": job["id"], "clip_count": 1})
    after_resp = client.get(f"/api/jobs/{job['id']}/segments")
    assert after_resp.status_code == 200
    assert after_resp.json()["dubbing_ready"] is True
    assert after_resp.json()["dubbing_manifest"] == {"job_id": job["id"], "clip_count": 1}


# ---------------------------------------------------------------------------
# 2. ApproveJobPayload Extensions (dub-only, export_only, backward compat)
# ---------------------------------------------------------------------------


def test_approve_job_dubbing_and_backward_compatibility(api_ctx: dict[str, Any]) -> None:
    client: TestClient = api_ctx["client"]

    # Case A: backward compatibility (no JSON body)
    job_a, _ = _seed_job_with_segments(api_ctx, job_id="job_approve_a")
    res_a = client.post(f"/api/jobs/{job_a['id']}/approve")
    assert res_a.status_code == 200
    assert res_a.json()["job"]["status"] == "rendering_hardsub"

    # Case B: dub-only (hardsub_mode="none", enable_dubbing=True, dubbing_audio_mode="dual") -> rendering_hardsub
    job_b, _ = _seed_job_with_segments(api_ctx, job_id="job_approve_b")
    res_b = client.post(
        f"/api/jobs/{job_b['id']}/approve",
        json={
            "hardsub_mode": "none",
            "enable_dubbing": True,
            "tts_model": "mock-tts",
            "dubbing_audio_mode": "dual",
            "dubbing_mix": {"bgm_gain_db": -6.0, "ducking_db": -9.0},
        },
    )
    assert res_b.status_code == 200
    updated_b = res_b.json()["job"]
    assert updated_b["status"] == "rendering_hardsub"
    assert updated_b["hardsub_mode"] == "none"
    assert updated_b["config"]["enable_dubbing"] is True
    assert updated_b["config"]["tts_model"] == "mock-tts"
    assert updated_b["config"]["dubbing_audio_mode"] == "dual"
    assert updated_b["config"]["dubbing_mix"]["bgm_gain_db"] == pytest.approx(-6.0)
    stages_b = {s["stage_name"]: s["status"] for s in updated_b["stages"]}
    assert stages_b["dubbing"] == "pending"
    assert stages_b["hardsub_render"] == "pending"

    # Case C: export_only with hardsub_mode="none" -> completed
    job_c, _ = _seed_job_with_segments(api_ctx, job_id="job_approve_c")
    res_c = client.post(
        f"/api/jobs/{job_c['id']}/approve",
        json={
            "hardsub_mode": "none",
            "enable_dubbing": True,
            "dubbing_audio_mode": "export_only",
        },
    )
    assert res_c.status_code == 200
    assert res_c.json()["job"]["status"] == "completed"


# ---------------------------------------------------------------------------
# 3. Diarization & Episode Speakers Assignment + Reference Audio Streaming
# ---------------------------------------------------------------------------


def test_diarization_and_speaker_assignment_flow(api_ctx: dict[str, Any]) -> None:
    client: TestClient = api_ctx["client"]
    db = api_ctx["db"]
    job, paths = _seed_job_with_segments(api_ctx, job_id="job_diar_01")

    # Default diarization when diarization.json doesn't exist
    d_resp0 = client.get(f"/api/jobs/{job['id']}/diarization")
    assert d_resp0.status_code == 200
    assert d_resp0.json()["diarization"]["enabled"] is False
    assert d_resp0.json()["diarization"]["turns"] == []

    # Write diarization.json and seed episode speaker with reference WAV
    write_json_atomic(
        paths.diarization_file,
        {
            "enabled": True,
            "speaker_ids": ["SPEAKER_00", "SPEAKER_01"],
            "turns": [{"speaker_id": "SPEAKER_00", "start_ms": 0, "end_ms": 2000}],
            "overlaps": [],
            "speaker_changes": [],
            "speaker_stats": {"SPEAKER_00": {"turn_count": 1}},
        },
    )
    ep_ref = _write_test_wav(paths.root / "refs" / "spk00.wav", duration_sec=0.8, sr=16000)
    db.upsert_episode_speaker(
        job_id=job["id"],
        speaker_id="SPEAKER_00",
        embedding_model=CAMPP_MODEL_KEY,
        embedding=[1.0, 0.0, 0.0, 0.0],
        match_status="unassigned",
        turn_count=1,
        total_duration_sec=2.0,
        reference_audio_path=str(ep_ref),
    )

    d_resp1 = client.get(f"/api/jobs/{job['id']}/diarization")
    assert d_resp1.status_code == 200
    assert d_resp1.json()["diarization"]["enabled"] is True
    assert len(d_resp1.json()["episode_speakers"]) == 1

    # Stream episode speaker reference audio (200 + 206 Range)
    spk_audio_full = client.get(f"/api/jobs/{job['id']}/speakers/SPEAKER_00/reference-audio")
    assert spk_audio_full.status_code == 200
    assert spk_audio_full.headers["content-type"].startswith("audio/wav")
    assert len(spk_audio_full.content) > 44

    spk_audio_range = client.get(
        f"/api/jobs/{job['id']}/speakers/SPEAKER_00/reference-audio",
        headers={"Range": "bytes=0-99"},
    )
    assert spk_audio_range.status_code == 206
    assert len(spk_audio_range.content) == 100

    # Assign SPEAKER_00 creating a new character "Lin Wan"
    assign_resp = client.post(
        f"/api/jobs/{job['id']}/speakers/assign",
        json={
            "speaker_id": "SPEAKER_00",
            "create_display_name": "Lin Wan",
            "add_reference": True,
        },
    )
    assert assign_resp.status_code == 200
    a_data = assign_resp.json()
    assert a_data["segments_updated"] == 1
    assert len(a_data["characters"]) == 1
    created_char = a_data["characters"][0]
    assert created_char["display_name"] == "Lin Wan"
    assert len(created_char["references"]) == 1
    assert len(created_char["embeddings"]) == 1

    # Verify character reference copied into characters_dir and streamable
    ref_row = created_char["references"][0]
    assert Path(ref_row["audio_path"]).exists()
    ref_audio_resp = client.get(f"/api/characters/references/{ref_row['id']}/audio")
    assert ref_audio_resp.status_code == 200
    assert ref_audio_resp.headers["content-type"].startswith("audio/wav")

    # Verify segments updated in DB
    segs_after = client.get(f"/api/jobs/{job['id']}/segments").json()["segments"]
    assert segs_after[0]["character_id"] == created_char["id"]

    # Unassign SPEAKER_00
    unassign_resp = client.post(
        f"/api/jobs/{job['id']}/speakers/assign",
        json={"speaker_id": "SPEAKER_00"},
    )
    assert unassign_resp.status_code == 200
    u_data = unassign_resp.json()
    assert u_data["segments_updated"] == 1
    ep_spk = next(s for s in u_data["episode_speakers"] if s["speaker_id"] == "SPEAKER_00")
    assert ep_spk["match_status"] == "unassigned"
    assert ep_spk["character_id"] is None
    segs_unassigned = client.get(f"/api/jobs/{job['id']}/segments").json()["segments"]
    assert segs_unassigned[0]["character_id"] is None


# ---------------------------------------------------------------------------
# 4. Character Registry CRUD, Duplicate Detection, Merge & Voice Profile
# ---------------------------------------------------------------------------


def test_character_crud_duplicates_merge_and_voice_profile(api_ctx: dict[str, Any]) -> None:
    client: TestClient = api_ctx["client"]
    db = api_ctx["db"]
    job, _ = _seed_job_with_segments(api_ctx, job_id="job_char_01")

    # Create two characters
    c1 = client.post(
        "/api/characters",
        json={"display_name": "Gu Chen", "speaking_style": "cold CEO", "language": "zh", "notes": "Lead"},
    ).json()["character"]
    c2 = client.post(
        "/api/characters",
        json={"display_name": "Gu Chen Dup", "speaking_style": "stern", "language": "zh"},
    ).json()["character"]

    # Patch c1
    p_resp = client.patch(
        f"/api/characters/{c1['id']}",
        json={"display_name": "Gu Chen (CEO)", "notes": "Updated notes"},
    )
    assert p_resp.status_code == 200
    assert p_resp.json()["character"]["display_name"] == "Gu Chen (CEO)"
    assert p_resp.json()["character"]["notes"] == "Updated notes"

    # Add nearly identical embeddings -> GET /api/characters detects duplicate pair without mutating DB
    db.add_character_embedding(
        character_id=c1["id"],
        embedding_model=CAMPP_MODEL_KEY,
        embedding_version=CAMPP_EMBEDDING_VERSION,
        embedding=[1.0, 0.0, 0.0, 0.0],
        quality_score=0.9,
    )
    db.add_character_embedding(
        character_id=c2["id"],
        embedding_model=CAMPP_MODEL_KEY,
        embedding_version=CAMPP_EMBEDDING_VERSION,
        embedding=[0.99, 0.1, 0.0, 0.0],
        quality_score=0.85,
    )

    list_resp = client.get("/api/characters")
    assert list_resp.status_code == 200
    l_data = list_resp.json()
    assert len(l_data["characters"]) == 2
    assert len(l_data["duplicates"]) == 1
    assert l_data["duplicates"][0]["similarity"] >= 0.80

    # Assign voice profile on c2 and attach segment to c2 before merge
    ref_wav = _write_test_wav(api_ctx["storage_dir"] / "custom_ref.wav", duration_sec=0.6, sr=16000)
    ref_rec = db.add_character_reference(
        character_id=c2["id"],
        audio_path=str(ref_wav),
        source_job_id=job["id"],
        duration_sec=0.6,
        quality_score=0.9,
    )
    vp_resp = client.put(
        f"/api/characters/{c2['id']}/voice-profile",
        json={
            "tts_model": "mock-tts",
            "reference_id": ref_rec["id"],
            "reference_audio_path": str(ref_wav),
            "language": "id",
            "config": {"temperature": 0.4},
            "notes": "Primary dubbing voice",
        },
    )
    assert vp_resp.status_code == 200
    assert vp_resp.json()["voice_profile"]["tts_model"] == "mock-tts"
    assert vp_resp.json()["voice_profile"]["config"] == {"temperature": 0.4}

    # Merge c2 -> c1
    merge_resp = client.post(
        "/api/characters/merge",
        json={"source_character_id": c2["id"], "target_character_id": c1["id"]},
    )
    assert merge_resp.status_code == 200
    merged = merge_resp.json()["character"]
    assert merged["id"] == c1["id"]
    assert len(merged["embeddings"]) == 2
    assert len(merged["references"]) == 1
    assert len(merged["voice_profiles"]) == 1

    # Verify c2 is deleted and duplicates list is now empty
    after_list = client.get("/api/characters").json()
    assert len(after_list["characters"]) == 1
    assert after_list["duplicates"] == []

    # Delete c1
    del_resp = client.delete(f"/api/characters/{c1['id']}")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"deleted": True}
    assert client.get("/api/characters").json()["characters"] == []


# ---------------------------------------------------------------------------
# 5. Dubbing Controls: Regenerate Segment Preview, Audio Streaming, Remix & Export
# ---------------------------------------------------------------------------


def test_dubbing_regenerate_streaming_remix_and_export(api_ctx: dict[str, Any]) -> None:
    client: TestClient = api_ctx["client"]
    db = api_ctx["db"]
    job, paths = _seed_job_with_segments(api_ctx, job_id="job_dub_01")

    # Before dubbing artifacts exist, audio/manifest endpoints report not ready / 404
    m0 = client.get(f"/api/jobs/{job['id']}/dubbing/manifest")
    assert m0.status_code == 200
    assert m0.json()["dubbed_audio_ready"] is False
    assert m0.json()["manifest"] is None
    assert client.get(f"/api/jobs/{job['id']}/dubbing/audio").status_code == 404
    assert client.get(f"/api/jobs/{job['id']}/segments/0/dub-audio").status_code == 404
    assert client.get(f"/api/jobs/{job['id']}/export/dubbing_mix").status_code == 404

    # Link segment 0 to a character with reference WAV
    char = db.create_character(display_name="Shen Yan", language="zh")
    ref_wav = _write_test_wav(paths.root / "char_ref.wav", duration_sec=0.7, sr=16000)
    ref_rec = db.add_character_reference(
        character_id=char["id"],
        audio_path=str(ref_wav),
        source_job_id=job["id"],
        duration_sec=0.7,
        quality_score=0.92,
    )
    client.put(
        f"/api/characters/{char['id']}/voice-profile",
        json={"tts_model": "mock-tts", "reference_id": ref_rec["id"], "language": "id"},
    )
    client.patch(
        f"/api/jobs/{job['id']}/segments",
        json={"segments": [{"seq_index": 0, "character_id": char["id"]}]},
    )

    # Regenerate dub preview for segment 0 using mock-tts
    regen_resp = client.post(
        f"/api/jobs/{job['id']}/segments/0/regenerate-dub",
        json={
            "tts_model": "mock-tts",
            "text": "Beraninya kamu melakukan ini padaku!",
            "emotion": "angry",
            "intensity": 0.9,
            "delivery": "shouted",
            "speed": 1.05,
        },
    )
    assert regen_resp.status_code == 200
    r_data = regen_resp.json()
    assert r_data["dub_audio_url"] == f"/api/jobs/{job['id']}/segments/0/dub-audio"
    assert r_data["duration_sec"] > 0.2
    assert r_data["sample_rate"] > 0
    expected_preview = paths.dubbing_dir / "clips" / "seg_0000_preview.wav"
    assert expected_preview.exists()
    assert r_data["segment"]["dub_audio_path"] == str(expected_preview)

    # Stream segment dub audio (200 and 206 Range)
    seg_audio = client.get(r_data["dub_audio_url"])
    assert seg_audio.status_code == 200
    assert seg_audio.headers["content-type"].startswith("audio/wav")
    assert len(seg_audio.content) > 44

    seg_audio_range = client.get(r_data["dub_audio_url"], headers={"Range": "bytes=0-63"})
    assert seg_audio_range.status_code == 206
    assert len(seg_audio_range.content) == 64

    # Remix before dubbed_dialogue.wav exists -> persists mix settings into config
    remix_early = client.post(
        f"/api/jobs/{job['id']}/dubbing/remix",
        json={"dialogue_gain_db": 1.5, "bgm_gain_db": -5.0},
    )
    assert remix_early.status_code == 200
    assert remix_early.json()["dubbed_audio_ready"] is False
    assert db.get_job(job["id"])["config"]["dubbing_mix"]["bgm_gain_db"] == pytest.approx(-5.0)

    # Create dubbed_dialogue.wav + TIGER music/sfx stems and run immediate CPU remix
    _write_test_wav(paths.dubbed_dialogue_wav, duration_sec=2.0, sr=44100, freq=260.0, amp=0.35)
    _write_test_wav(paths.tiger_music_44k, duration_sec=2.0, sr=44100, freq=110.0, amp=0.20)
    _write_test_wav(paths.tiger_sfx_44k, duration_sec=2.0, sr=44100, freq=440.0, amp=0.10)

    remix_resp = client.post(
        f"/api/jobs/{job['id']}/dubbing/remix",
        json={
            "dialogue_gain_db": 2.0,
            "bgm_gain_db": -8.0,
            "sfx_gain_db": -3.0,
            "ducking_db": -10.0,
            "ducking_attack_ms": 30.0,
            "ducking_release_ms": 200.0,
        },
    )
    assert remix_resp.status_code == 200
    rm_data = remix_resp.json()
    assert rm_data["dubbed_audio_ready"] is True
    assert paths.dubbed_audio_wav.exists()
    manifest = rm_data["manifest"]
    assert manifest["bgm_source"] == "tiger_music"
    assert manifest["sfx_source"] == "tiger_sfx"
    assert manifest["clipping_samples"] == 0
    assert manifest["mix_config"]["dialogue_gain_db"] == pytest.approx(2.0)
    assert manifest["mix_config"]["bgm_gain_db"] == pytest.approx(-8.0)
    assert manifest["mix_config"]["ducking_db"] == pytest.approx(-10.0)

    # Verify manifest endpoint, dubbing/audio stream, and export/dubbing_mix download
    m1 = client.get(f"/api/jobs/{job['id']}/dubbing/manifest")
    assert m1.status_code == 200
    assert m1.json()["dubbed_audio_ready"] is True
    assert m1.json()["manifest"]["mix_config"]["bgm_gain_db"] == pytest.approx(-8.0)

    mix_stream = client.get(f"/api/jobs/{job['id']}/dubbing/audio")
    assert mix_stream.status_code == 200
    assert mix_stream.headers["content-type"].startswith("audio/wav")

    mix_range = client.get(f"/api/jobs/{job['id']}/dubbing/audio", headers={"Range": "bytes=0-127"})
    assert mix_range.status_code == 206
    assert len(mix_range.content) == 128

    export_mix = client.get(f"/api/jobs/{job['id']}/export/dubbing_mix")
    assert export_mix.status_code == 200
    assert export_mix.headers["content-type"].startswith("audio/wav")
    assert "dubbed_mix.wav" in export_mix.headers.get("content-disposition", "")
