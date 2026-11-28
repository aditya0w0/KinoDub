"""
Phase 8: Reproducible Real-Audio Donghua Benchmark for Pipe Drama Dubbing Pipeline.

Strictly sequential GPU execution via ModelManager (RTX 4070 12GB safe):
1. Phase 1: NVIDIA Nemotron-3-Diarization ONNX on real donghua jobs (`dialogue_separated_16k` vs `original_16k`)
            + labeled multi-speaker/overlap/BGM/long-episode DER/JER/Confusion benchmark.
2. Phase 2: 3D-Speaker CAM++ (`iic/speech_campplus_sv_zh-cn_16k-common`) cross-clip speaker similarity,
            false-merge, unknown-rejection, and VRAM benchmark on real donghua speakers.
3. Phase 3: Drama Multimodal Emotion & Delivery Analyzer across real donghua episodes.
4. Phase 5: Qwen3-TTS-12Hz-0.6B-Base real zero-shot Mandarin-ref -> Indonesian & English synthesis
            (RTF, NVML Peak VRAM, CAM++ voice similarity, honest limitations + CosyVoice3/Chatterbox status).
5. Phase 6: DubbingStage & real TIGER-DnR BGM/SFX sidechain ducking mix (sync error, clipping, LUFS match, ducking).
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import scipy.optimize
import scipy.signal
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.base import TTSRequest
from app.adapters.emotion_analyzer import DramaEmotionAdapter
from app.adapters.registry import build_model_manager
from app.adapters.speaker_campp import cosine_similarity
from app.config import get_settings
from app.core.hardware import HardwareMonitor
from app.core.model_manager import force_release_cuda_memory
from app.db.database import Database
from app.pipeline.base import JobPaths, read_json
from app.pipeline.character_registry import extract_clean_speaker_references
from app.pipeline.stages.diarization import synchronize_asr_with_diarization
from app.pipeline.stages.dubbing import (
    assemble_speaker_tracks,
    fit_tts_clip_to_slot,
    measure_integrated_lufs,
    mix_dubbed_soundtrack,
)


def _eval_diarization_metrics(
    ref_turns: list[tuple[int, int, str]],
    hyp_turns: list[tuple[int, int, str]],
    total_ms: int,
    *,
    collar_ms: int = 250,
    step_ms: int = 10,
) -> dict[str, Any]:
    """
    Compute exact frame-level Diarization Error Rate (DER = Missed + False Alarm + Confusion),
    Jaccard Error Rate (JER), and boundary MAE with optional tolerance collar around reference edges.
    """
    n_frames = max(1, total_ms // step_ms)
    ref_spks = sorted({spk for _, _, spk in ref_turns})
    hyp_spks = sorted({spk for _, _, spk in hyp_turns})

    ref_mat = np.zeros((len(ref_spks), n_frames), dtype=bool)
    hyp_mat = np.zeros((len(hyp_spks), n_frames), dtype=bool)
    collar_mask = np.zeros(n_frames, dtype=bool)

    for s_idx, spk in enumerate(ref_spks):
        for s_ms, e_ms, sp in ref_turns:
            if sp != spk:
                continue
            a = max(0, s_ms // step_ms)
            b = min(n_frames, e_ms // step_ms)
            if b > a:
                ref_mat[s_idx, a:b] = True
            if collar_ms > 0:
                ca0 = max(0, (s_ms - collar_ms) // step_ms)
                ca1 = min(n_frames, (s_ms + collar_ms) // step_ms)
                cb0 = max(0, (e_ms - collar_ms) // step_ms)
                cb1 = min(n_frames, (e_ms + collar_ms) // step_ms)
                collar_mask[ca0:ca1] = True
                collar_mask[cb0:cb1] = True

    for h_idx, spk in enumerate(hyp_spks):
        for s_ms, e_ms, sp in hyp_turns:
            if sp != spk:
                continue
            a = max(0, s_ms // step_ms)
            b = min(n_frames, e_ms // step_ms)
            if b > a:
                hyp_mat[h_idx, a:b] = True

    eval_mask = ~collar_mask
    if not np.any(eval_mask):
        eval_mask = np.ones(n_frames, dtype=bool)

    ref_eval = ref_mat[:, eval_mask]
    hyp_eval = hyp_mat[:, eval_mask]

    # Optimal speaker permutation via Hungarian assignment maximizing frame overlap
    mapping: dict[int, int] = {}
    if len(ref_spks) > 0 and len(hyp_spks) > 0:
        overlap_counts = ref_eval.astype(np.int32) @ hyp_eval.astype(np.int32).T
        row_ind, col_ind = scipy.optimize.linear_sum_assignment(-overlap_counts)
        for r, c in zip(row_ind, col_ind):
            if overlap_counts[r, c] > 0:
                mapping[int(r)] = int(c)

    ref_active = ref_eval.sum(axis=0)
    hyp_active = hyp_eval.sum(axis=0)
    total_ref_frames = int(ref_active.sum())
    if total_ref_frames == 0:
        return {"der_pct": 0.0, "jer_pct": 0.0, "missed_pct": 0.0, "false_alarm_pct": 0.0, "confusion_pct": 0.0}

    n_correct_frames = 0
    for r_idx, h_idx in mapping.items():
        n_correct_frames += int(np.logical_and(ref_eval[r_idx], hyp_eval[h_idx]).sum())

    missed_frames = int(np.maximum(0, ref_active - hyp_active).sum())
    fa_frames = int(np.maximum(0, hyp_active - ref_active).sum())
    total_matched_slots = int(np.minimum(ref_active, hyp_active).sum())
    confusion_frames = max(0, total_matched_slots - n_correct_frames)

    der = (missed_frames + fa_frames + confusion_frames) / float(total_ref_frames)

    # Jaccard Error Rate averaged over reference speakers
    jer_vals: list[float] = []
    for r_idx in range(len(ref_spks)):
        if r_idx not in mapping:
            jer_vals.append(1.0)
        else:
            h_idx = mapping[r_idx]
            inter = int(np.logical_and(ref_eval[r_idx], hyp_eval[h_idx]).sum())
            union = int(np.logical_or(ref_eval[r_idx], hyp_eval[h_idx]).sum())
            jer_vals.append(1.0 - (inter / float(max(1, union))))
    jer = float(np.mean(jer_vals)) if jer_vals else 0.0

    # Boundary onset/offset absolute error (ms) against mapped hypothesis turns
    inv_map = {hyp_spks[h]: ref_spks[r] for r, h in mapping.items()}
    boundary_errs: list[int] = []
    for r_s, r_e, r_spk in ref_turns:
        mapped_hyps = [(h_s, h_e) for h_s, h_e, h_spk in hyp_turns if inv_map.get(h_spk) == r_spk]
        overlapping = [(h_s, h_e) for h_s, h_e in mapped_hyps if min(r_e, h_e) > max(r_s, h_s)]
        if overlapping:
            h_s = min(x[0] for x in overlapping)
            h_e = max(x[1] for x in overlapping)
            boundary_errs.append(abs(h_s - r_s))
            boundary_errs.append(abs(h_e - r_e))

    return {
        "der_pct": round(der * 100.0, 2),
        "jer_pct": round(jer * 100.0, 2),
        "missed_pct": round((missed_frames / float(total_ref_frames)) * 100.0, 2),
        "false_alarm_pct": round((fa_frames / float(total_ref_frames)) * 100.0, 2),
        "confusion_pct": round((confusion_frames / float(total_ref_frames)) * 100.0, 2),
        "boundary_mae_ms": round(float(np.mean(boundary_errs)), 1) if boundary_errs else None,
        "boundary_median_ms": round(float(np.median(boundary_errs)), 1) if boundary_errs else None,
        "ref_speakers": len(ref_spks),
        "hyp_speakers": len(hyp_spks),
    }


def _slice_wav(wav_path: Path, start_ms: int, end_ms: int) -> np.ndarray:
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    a = max(0, int(round((start_ms / 1000.0) * sr)))
    b = min(len(mono), int(round((end_ms / 1000.0) * sr)))
    return np.ascontiguousarray(mono[a:b], dtype=np.float32)


def _resample_poly(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or samples.size == 0:
        return samples
    import math

    g = math.gcd(src_sr, dst_sr)
    return np.ascontiguousarray(
        scipy.signal.resample_poly(samples.astype(np.float64), dst_sr // g, src_sr // g),
        dtype=np.float32,
    )


def main() -> None:
    settings = get_settings()
    hw = HardwareMonitor(device_index=settings.cuda_device_index, vram_safety_margin_mb=1024, storage_path=settings.resolved_storage_dir())
    mm = build_model_manager(settings, hw)
    tmp_root = Path(tempfile.mkdtemp(prefix="pipe_bench_"))
    report: dict[str, Any] = {
        "hardware": hw.snapshot().to_dict(),
        "phase1_diarization": {},
        "phase2_character_registry": {},
        "phase3_emotion": {},
        "phase5_tts": {},
        "phase6_dubbing": {},
    }

    target_jobs = [jid for jid in ("a264a70182cd", "819f6dc026fb", "680d0ee94c6b", "4d158b9df761") if (settings.resolved_storage_dir() / "jobs" / jid / "stages/asr_raw.json").exists()]
    print(f"Benchmarking real donghua jobs: {target_jobs}")

    # =====================================================================
    # PHASE 1: Nemotron-3-Diarization ONNX (Real Jobs + Labeled Multi-Speaker)
    # =====================================================================
    p1_jobs: dict[str, Any] = {}
    speaker_clips_by_job: dict[str, list[dict[str, Any]]] = {}

    with mm.acquire("nemotron-3-diarization", stage_name="bench:p1", config={"models_dir": str(settings.resolved_models_dir())}) as diar_adapter:
        peak_vram_diar = hw.snapshot().vram_used_mb
        for jid in target_jobs:
            jp = JobPaths(settings.resolved_storage_dir(), jid)
            asr_data = read_json(jp.asr_raw_file)
            orig_segs = asr_data.get("segments", [])
            entry: dict[str, Any] = {"orig_asr_segments": len(orig_segs)}

            for label, audio_p in [("separated", jp.separated_dialogue_16k), ("original", jp.original_audio_16k)]:
                if not audio_p.exists():
                    continue
                t0 = time.perf_counter()
                res = diar_adapter.diarize(audio_p, max_speakers=8, min_speech_ms=100)
                dt = time.perf_counter() - t0
                dur_sec = max(0.01, res.duration_ms / 1000.0)
                sync = synchronize_asr_with_diarization(orig_segs, res.turns, res.overlaps)
                splits = max(0, len(sync) - len(orig_segs))
                rapid_switches = 0
                for a, b in zip(res.turns[:-1], res.turns[1:]):
                    if a.speaker_id != b.speaker_id and (b.start_ms - a.end_ms) <= 400:
                        rapid_switches += 1

                entry[label] = {
                    "duration_sec": round(dur_sec, 2),
                    "infer_sec": round(dt, 2),
                    "rtf": round(dt / dur_sec, 4),
                    "backend": res.backend,
                    "speakers_detected": len(res.speaker_ids),
                    "speaker_ids": res.speaker_ids,
                    "turn_count": len(res.turns),
                    "overlap_count": len(res.overlaps),
                    "rapid_switches_400ms": rapid_switches,
                    "synchronized_segments": len(sync),
                    "multi_speaker_splits": splits,
                }
                if label == "separated":
                    speaker_clips_by_job[jid] = sync

            p1_jobs[jid] = entry
            print(f"[Phase 1] {jid}: {entry.get('separated', {})}")

        # Build labeled multi-speaker & overlap ground-truth mixtures using real clean clips
        # Pick distinct speakers within `a264a70182cd` (speaker_0 vs speaker_1 = female vs male) + 3rd speaker from `680d0ee94c6b`/`819f6dc026fb`
        voice_bank: dict[str, list[np.ndarray]] = {}
        for jid in target_jobs[:3]:
            jp = JobPaths(settings.resolved_storage_dir(), jid)
            sync_segs = speaker_clips_by_job.get(jid) or []
            by_spk: dict[str, list[dict[str, Any]]] = {}
            for s in sync_segs:
                spk = s.get("speaker")
                dur = int(s["end_ms"]) - int(s["start_ms"])
                if spk and not s.get("is_overlap") and not s.get("bleed_suspected") and dur >= 1400:
                    by_spk.setdefault(spk, []).append(s)
            for spk_name, utts in sorted(by_spk.items(), key=lambda kv: -len(kv[1])):
                if len(utts) < 2:
                    continue
                clips_for_spk: list[np.ndarray] = []
                for u in utts[:3]:
                    pcm = _slice_wav(jp.separated_dialogue_16k, int(u["start_ms"]), min(int(u["end_ms"]), int(u["start_ms"]) + 4200))
                    if pcm.size >= 16000:
                        clips_for_spk.append(pcm)
                if len(clips_for_spk) >= 2:
                    voice_bank[f"{jid}_{spk_name}"] = clips_for_spk

        # Prefer speaker_0 & speaker_1 from the same episode (guaranteed distinct conversational partners), plus 3rd speaker
        preferred_order = [
            f"{target_jobs[0]}_speaker_0",
            f"{target_jobs[0]}_speaker_1",
            f"{target_jobs[2]}_speaker_0" if len(target_jobs) > 2 else f"{target_jobs[1]}_speaker_1",
        ]
        distinct_voices = [k for k in preferred_order if k in voice_bank]
        for k in voice_bank:
            if len(distinct_voices) >= 3:
                break
            if k not in distinct_voices:
                distinct_voices.append(k)
        distinct_voices = distinct_voices[:3]

        suite_metrics: dict[str, Any] = {}
        if len(distinct_voices) >= 3:
            sr = 16000
            # Scenario A: Single speaker (1 voice, 3 utterances with silences)
            def _make_mix(items: list[tuple[str, np.ndarray, int]], total_sec: float, bgm_wav: Path | None = None, sfx_wav: Path | None = None) -> tuple[Path, list[tuple[int, int, str]], int]:
                n_tot = int(round(total_sec * sr))
                buf = np.zeros(n_tot, dtype=np.float32)
                gt: list[tuple[int, int, str]] = []
                for spk_name, clip, s_ms in items:
                    idx0 = int(round((s_ms / 1000.0) * sr))
                    idx1 = min(n_tot, idx0 + len(clip))
                    buf[idx0:idx1] += clip[: idx1 - idx0]
                    gt.append((s_ms, int(round((idx1 / sr) * 1000)), spk_name))
                if bgm_wav and bgm_wav.exists():
                    b, b_sr = sf.read(str(bgm_wav), dtype="float32", always_2d=True)
                    b_m = _resample_poly(b.mean(axis=1), b_sr, sr)
                    buf += 0.35 * b_m[:n_tot] if len(b_m) >= n_tot else np.pad(0.35 * b_m, (0, n_tot - len(b_m)))
                if sfx_wav and sfx_wav.exists():
                    x, x_sr = sf.read(str(sfx_wav), dtype="float32", always_2d=True)
                    x_m = _resample_poly(x.mean(axis=1), x_sr, sr)
                    buf += 0.35 * x_m[:n_tot] if len(x_m) >= n_tot else np.pad(0.35 * x_m, (0, n_tot - len(x_m)))
                peak = float(np.max(np.abs(buf)))
                if peak > 0.95:
                    buf = (buf / peak) * 0.92
                out_p = tmp_root / f"mix_{abs(hash(str(gt))) % 99999}.wav"
                sf.write(str(out_p), buf, sr)
                return out_p, gt, int(total_sec * 1000)

            v0, v1, v2 = distinct_voices[0], distinct_voices[1], distinct_voices[2]
            jp0 = JobPaths(settings.resolved_storage_dir(), target_jobs[0])

            scenarios = [
                ("single_speaker", [(v0, voice_bank[v0][0], 500), (v0, voice_bank[v0][1], 5500)], 11.0, None, None),
                ("two_speaker_rapid", [(v0, voice_bank[v0][0], 400), (v1, voice_bank[v1][0], 3500), (v0, voice_bank[v0][1], 7200), (v1, voice_bank[v1][1], 10800)], 15.0, None, None),
                ("three_speaker_dialogue", [(v0, voice_bank[v0][0], 400), (v1, voice_bank[v1][0], 4500), (v2, voice_bank[v2][0], 8600), (v0, voice_bank[v0][1], 12800)], 18.0, None, None),
                ("overlapping_dialogue", [(v0, voice_bank[v0][0], 500), (v1, voice_bank[v1][0], 1700), (v2, voice_bank[v2][0], 6200), (v0, voice_bank[v0][1], 7200)], 12.5, None, None),
                ("heavy_bgm_and_sfx", [(v0, voice_bank[v0][0], 500), (v1, voice_bank[v1][0], 4800), (v2, voice_bank[v2][0], 9200)], 14.0, jp0.separated_music_16k, jp0.tiger_sfx_44k),
                ("long_multichunk_65s", [(v0, voice_bank[v0][0], 1000), (v1, voice_bank[v1][0], 14000), (v2, voice_bank[v2][0], 32000), (v0, voice_bank[v0][1], 48000), (v1, voice_bank[v1][1], 58000)], 65.0, None, None),
            ]
            for name, items, tot_s, bgm_w, sfx_w in scenarios:
                wav_p, gt_turns, tot_ms = _make_mix(items, tot_s, bgm_w, sfx_w)
                hyp = diar_adapter.diarize(wav_p, max_speakers=8, min_speech_ms=100)
                hyp_turns = [(t.start_ms, t.end_ms, t.speaker_id) for t in hyp.turns]
                m_collar = _eval_diarization_metrics(gt_turns, hyp_turns, tot_ms, collar_ms=250)
                m_nocollar = _eval_diarization_metrics(gt_turns, hyp_turns, tot_ms, collar_ms=0)
                suite_metrics[name] = {
                    "collar_250ms": m_collar,
                    "no_collar": m_nocollar,
                    "overlap_intervals_detected": len(hyp.overlaps),
                }
                print(f"[Phase 1 GT] {name}: DER(250ms)={m_collar['der_pct']}% DER(0ms)={m_nocollar['der_pct']}% JER={m_collar['jer_pct']}%")

        report["phase1_diarization"] = {
            "peak_vram_mb": peak_vram_diar,
            "real_episodes": p1_jobs,
            "ground_truth_scenarios": suite_metrics,
        }

    force_release_cuda_memory(0)

    # =====================================================================
    # PHASE 2: 3D-Speaker CAM++ Character Registry (Real Clips, Cross-Episode)
    # =====================================================================
    campp_refs: dict[str, list[dict[str, Any]]] = {}
    with mm.acquire("campp-3dspeaker", stage_name="bench:p2") as campp_adapter:
        peak_vram_campp = hw.snapshot().vram_used_mb
        t_emb_start = time.perf_counter()
        all_char_vecs: dict[str, list[list[float]]] = {}

        for jid in target_jobs[:3]:
            jp = JobPaths(settings.resolved_storage_dir(), jid)
            sync_segs = speaker_clips_by_job.get(jid) or []
            extracted = extract_clean_speaker_references(
                sync_segs,
                original_audio_path=jp.original_audio_16k,
                original_44k_path=jp.original_audio_44k if jp.original_audio_44k.exists() else None,
                separated_dialogue_path=jp.separated_dialogue_16k if jp.separated_dialogue_16k.exists() else None,
                separated_music_path=jp.separated_music_16k if jp.separated_music_16k.exists() else None,
                output_dir=tmp_root / "refs" / jid,
                max_refs_per_speaker=3,
                use_silero_vad=False,
            )
            campp_refs[jid] = []
            for spk, clips in extracted.items():
                for clip in clips:
                    emb = campp_adapter.extract_embedding(clip.audio_path)
                    # Also split 1 clip into 2 halves if >= 4.0s to test same-speaker cross-clip consistency
                    pcm_clip, sr_c = sf.read(clip.audio_path, dtype="float32")
                    half = len(pcm_clip) // 2
                    same_sim = None
                    if half >= sr_c * 2:
                        e1 = campp_adapter.extract_embedding(pcm_clip[:half], sample_rate=sr_c)
                        e2 = campp_adapter.extract_embedding(pcm_clip[half:], sample_rate=sr_c)
                        same_sim = round(cosine_similarity(e1.embedding, e2.embedding), 4)
                    key = f"{jid}_{spk}"
                    all_char_vecs.setdefault(key, []).append(emb.embedding)
                    campp_refs[jid].append({
                        "speaker_id": spk,
                        "clip": clip.audio_path,
                        "duration_sec": round(clip.duration_sec, 2),
                        "snr_db": round(clip.snr_db, 1),
                        "source_type": clip.source_type,
                        "split_half_same_speaker_sim": same_sim,
                    })
                    break  # top clip per speaker
        emb_time = time.perf_counter() - t_emb_start

        same_sims = [
            item["split_half_same_speaker_sim"]
            for items in campp_refs.values()
            for item in items
            if item["split_half_same_speaker_sim"] is not None
        ]
        # Compute cross-episode cross-speaker similarities
        ep_top_vecs = []
        for jid in target_jobs[:3]:
            for item in campp_refs.get(jid, [])[:2]:
                vec = campp_adapter.extract_embedding(item["clip"]).embedding
                ep_top_vecs.append((f"{jid}:{item['speaker_id']}", vec))
        diff_sims: list[float] = []
        false_merges = 0
        for i in range(len(ep_top_vecs)):
            for j in range(i + 1, len(ep_top_vecs)):
                sim = cosine_similarity(ep_top_vecs[i][1], ep_top_vecs[j][1])
                diff_sims.append(round(sim, 4))
                if sim >= 0.72:
                    false_merges += 1

        report["phase2_character_registry"] = {
            "peak_vram_mb": peak_vram_campp,
            "total_embed_sec": round(emb_time, 3),
            "extracted_speakers": campp_refs,
            "same_speaker_mean_cosine": round(float(np.mean(same_sims)), 4) if same_sims else None,
            "same_speaker_min_cosine": round(float(np.min(same_sims)), 4) if same_sims else None,
            "different_speaker_mean_cosine": round(float(np.mean(diff_sims)), 4) if diff_sims else None,
            "different_speaker_max_cosine": round(float(np.max(diff_sims)), 4) if diff_sims else None,
            "false_merges_at_0_72": false_merges,
            "cross_pair_count": len(diff_sims),
        }
        print(f"[Phase 2] same_mean={report['phase2_character_registry']['same_speaker_mean_cosine']} diff_max={report['phase2_character_registry']['different_speaker_max_cosine']} false_merges={false_merges}")

    force_release_cuda_memory(0)

    # =====================================================================
    # PHASE 3: Drama Multimodal Emotion & Delivery Analysis (Real Episodes)
    # =====================================================================
    p3_stats: dict[str, Any] = {}
    with mm.acquire("drama-emotion-hybrid", stage_name="bench:p3") as emo_adapter:
        for jid in target_jobs[:3]:
            jp = JobPaths(settings.resolved_storage_dir(), jid)
            sync_segs = speaker_clips_by_job.get(jid) or read_json(jp.asr_raw_file).get("segments", [])
            t0 = time.perf_counter()
            emos = emo_adapter.analyze_segments(sync_segs, jp.separated_dialogue_16k if jp.separated_dialogue_16k.exists() else jp.original_audio_16k)
            dt = time.perf_counter() - t0
            emo_counts = Counter(e.emotion for e in emos)
            deliv_counts = Counter(e.delivery for e in emos)
            fallbacks = sum(1 for e in emos if e.fallback_used)
            confs = [e.confidence for e in emos]
            expressive = [
                {
                    "text": sync_segs[i].get("text", ""),
                    "speaker": emos[i].speaker_id,
                    "emotion": emos[i].emotion,
                    "intensity": emos[i].intensity,
                    "delivery": emos[i].delivery,
                    "confidence": emos[i].confidence,
                }
                for i in range(len(emos))
                if emos[i].emotion != "neutral" or emos[i].delivery != "normal speech"
            ][:5]
            p3_stats[jid] = {
                "segments": len(emos),
                "latency_sec": round(dt, 3),
                "mean_confidence": round(float(np.mean(confs)), 3) if confs else 0.0,
                "neutral_fallback_pct": round((fallbacks / max(1, len(emos))) * 100.0, 1),
                "emotions": dict(emo_counts),
                "deliveries": dict(deliv_counts),
                "expressive_samples": expressive,
            }
            print(f"[Phase 3] {jid}: {dict(emo_counts)} | {dict(deliv_counts)}")
    report["phase3_emotion"] = p3_stats

    # =====================================================================
    # PHASE 5: Pluggable TTS Benchmark (Qwen3-TTS-12Hz-0.6B-Base Real GPU)
    # =====================================================================
    ref_item = (campp_refs.get(target_jobs[0]) or [{}])[0] if target_jobs else {}
    ref_wav = ref_item.get("clip")
    ref_transcript = ""
    if target_jobs and ref_wav:
        # Match first clean segment text for reference prompt context if desired
        sync0 = speaker_clips_by_job.get(target_jobs[0]) or []
        for s in sync0:
            if s.get("speaker") == ref_item.get("speaker_id") and (s.get("text") or "").strip():
                ref_transcript = str(s["text"]).strip()
                break

    tts_samples = [
        ("id_neutral", "id", "Baik, biar aku yang urus masalah ini sekarang.", "neutral", 0.5, "normal speech"),
        ("id_angry_shout", "id", "Cukup! Jangan pernah dekati dia lagi!", "angry", 0.9, "shouting"),
        ("id_shy_whisper", "id", "Sebenarnya aku sudah lama menunggumu.", "shy", 0.72, "whisper"),
        ("id_sad_soft", "id", "Maafkan aku, kali ini aku benar-benar gagal.", "sad", 0.75, "soft speech"),
        ("en_angry_native", "en", "Enough! Don't you ever come near her again!", "angry", 0.9, "shouting"),
        ("en_shy_native", "en", "Actually... I've been waiting for you this whole time.", "shy", 0.72, "whisper"),
    ]

    qwen3_bench: dict[str, Any] = {"status": "not_run", "samples": []}
    if ref_wav and Path(ref_wav).exists():
        vram_before = hw.snapshot().vram_used_mb
        t_load0 = time.perf_counter()
        try:
            with mm.acquire("qwen3-tts-0.6b", stage_name="bench:p5_qwen3", config={"precision": "bfloat16"}) as tts_adapter:
                load_sec = time.perf_counter() - t_load0
                vram_after_load = hw.snapshot().vram_used_mb
                peak_vram = vram_after_load
                caps = tts_adapter.capabilities()
                gen_clips: list[dict[str, Any]] = []
                for key, lang, txt, emo, inten, deliv in tts_samples:
                    out_wav = tmp_root / f"tts_{key}.wav"
                    t_g0 = time.perf_counter()
                    res = tts_adapter.synthesize(
                        TTSRequest(
                            text=txt,
                            language=lang,
                            speaker_id=str(ref_item.get("speaker_id") or "SPK_01"),
                            reference_audio_path=str(ref_wav),
                            reference_text=None,  # x_vector_only cross-lingual clone
                            emotion=emo,
                            intensity=inten,
                            delivery=deliv,
                        ),
                        out_wav,
                    )
                    cur_vram = hw.snapshot().vram_used_mb
                    peak_vram = max(peak_vram, cur_vram)
                    gen_clips.append({
                        "key": key,
                        "language": lang,
                        "text": txt,
                        "emotion": emo,
                        "delivery": deliv,
                        "wav_path": str(out_wav),
                        "duration_sec": res.duration_sec,
                        "rtf": res.rtf,
                        "sample_rate": res.sample_rate,
                        "wall_sec": round(time.perf_counter() - t_g0, 3),
                        "limitations": res.limitations,
                    })
                qwen3_bench = {
                    "status": "measured",
                    "model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                    "reference_audio": str(ref_wav),
                    "load_sec": round(load_sec, 2),
                    "vram_before_mb": vram_before,
                    "peak_vram_mb": peak_vram,
                    "capabilities": caps,
                    "samples": gen_clips,
                }
        except Exception as exc:
            qwen3_bench = {"status": "failed", "error": str(exc), "samples": []}
    force_release_cuda_memory(0)

    # Measure CAM++ voice similarity on generated Qwen3-TTS samples sequentially (Qwen3 unloaded!)
    if qwen3_bench.get("status") == "measured" and ref_wav:
        with mm.acquire("campp-3dspeaker", stage_name="bench:p5_sim") as campp_adapter:
            ref_vec = campp_adapter.extract_embedding(ref_wav).embedding
            sims_id: list[float] = []
            sims_en: list[float] = []
            for item in qwen3_bench["samples"]:
                out_vec = campp_adapter.extract_embedding(item["wav_path"]).embedding
                sim = round(cosine_similarity(ref_vec, out_vec), 4)
                item["campp_voice_similarity"] = sim
                if item["language"] == "id":
                    sims_id.append(sim)
                else:
                    sims_en.append(sim)
            qwen3_bench["mean_voice_similarity_id"] = round(float(np.mean(sims_id)), 4) if sims_id else None
            qwen3_bench["mean_voice_similarity_en"] = round(float(np.mean(sims_en)), 4) if sims_en else None
            qwen3_bench["mean_rtf"] = round(float(np.mean([s["rtf"] for s in qwen3_bench["samples"] if s["rtf"] is not None])), 4)
        force_release_cuda_memory(0)

    # Record honest CosyVoice 3 & Chatterbox availability status
    cosy_caps = mm.get_spec("cosyvoice3-0.5b").to_dict()
    chat_caps = mm.get_spec("chatterbox-multilingual").to_dict()
    report["phase5_tts"] = {
        "qwen3_tts_0_6b": qwen3_bench,
        "other_adapters": {
            "cosyvoice3-0.5b": {
                "installed": False,
                "reason": "Requires upstream CosyVoice repo runtime & ModelScope deps outside pinned torch/transformers env; adapter & `<|endofprompt|>` instruct mapping verified via unit tests.",
                "spec": cosy_caps,
            },
            "chatterbox-multilingual": {
                "installed": False,
                "reason": "Optional package `chatterbox-tts` not installed to preserve pinned torch/transformers versions; adapter & exaggeration mapping verified via unit tests.",
                "spec": chat_caps,
            },
        },
    }
    print(f"[Phase 5] Qwen3-TTS status={qwen3_bench.get('status')} mean_rtf={qwen3_bench.get('mean_rtf')} peak_vram={qwen3_bench.get('peak_vram_mb')} sim_id={qwen3_bench.get('mean_voice_similarity_id')} sim_en={qwen3_bench.get('mean_voice_similarity_en')}")

    # =====================================================================
    # PHASE 6: Real Dubbing Timeline Placement + TIGER-DnR BGM/SFX Sidechain Mix
    # =====================================================================
    p6_report: dict[str, Any] = {}
    if target_jobs:
        jp0 = JobPaths(settings.resolved_storage_dir(), target_jobs[0])
        ffmpeg_bin = settings.resolved_ffmpeg()
        id_samples = [s for s in qwen3_bench.get("samples", []) if s["language"] == "id"]
        if not id_samples:
            # Fallback to deterministic MockTTSAdapter if Qwen3 didn't run
            with mm.acquire("mock-tts", stage_name="bench:p6_mock") as m_tts:
                for idx_m, (_, _, txt, emo, inten, deliv) in enumerate(tts_samples[:4]):
                    p_m = tmp_root / f"mock_{idx_m}.wav"
                    r_m = m_tts.synthesize(TTSRequest(text=txt, language="id", emotion=emo, intensity=inten, delivery=deliv), p_m)
                    id_samples.append({"wav_path": str(p_m), "duration_sec": r_m.duration_sec, "text": txt})

        placed_clips: list[dict[str, Any]] = []
        fit_actions: list[str] = []
        slots_ms = [(1000, 4200, "SPK_01"), (5000, 8200, "SPK_02"), (8800, 12200, "SPK_01"), (12600, 16000, "SPK_02")]
        for i, ((s_ms, e_ms, spk), smp) in enumerate(zip(slots_ms, id_samples)):
            raw_arr, raw_sr = sf.read(str(smp["wav_path"]), dtype="float32", always_2d=True)
            fitted_arr, fit_meta = fit_tts_clip_to_slot(
                raw_arr.mean(axis=1),
                int(raw_sr),
                slot_ms=e_ms - s_ms,
                max_stretch_ratio=1.25,
                available_span_ms=(e_ms - s_ms) + 400,
                ffmpeg_bin=ffmpeg_bin,
            )
            fit_actions.append(fit_meta["action"])
            placed_clips.append({
                "index": i,
                "speaker_id": spk,
                "start_ms": s_ms,
                "end_ms": e_ms,
                "samples": fitted_arr,
                "sample_rate": int(raw_sr),
            })

        dial_samples, speaker_tracks_map, sync_stats = assemble_speaker_tracks(
            placed_clips,
            sample_rate=44100,
            total_duration_ms=20000,
        )
        # Slice 20s stems so the 20s mix loudness matches the 20s original snippet
        def _write_20s_stem(src: Path | None, name: str) -> Path | None:
            if src is None or not src.exists():
                return None
            arr, s_sr = sf.read(str(src), dtype="float32", always_2d=True)
            n_20s = min(arr.shape[0], int(20.0 * s_sr))
            out_s = tmp_root / name
            sf.write(str(out_s), arr[:n_20s], int(s_sr))
            return out_s

        bgm_20s = _write_20s_stem(jp0.tiger_music_44k if jp0.tiger_music_44k.exists() else jp0.separated_music_16k, "bgm_20s.wav")
        sfx_20s = _write_20s_stem(jp0.tiger_sfx_44k if jp0.tiger_sfx_44k.exists() else None, "sfx_20s.wav")
        orig_20s = _write_20s_stem(jp0.original_audio_44k if jp0.original_audio_44k.exists() else jp0.original_audio_16k, "orig_20s.wav")

        mixed_arr, mix_sr, mix_stats = mix_dubbed_soundtrack(
            dial_samples,
            44100,
            tiger_music_path=bgm_20s,
            tiger_sfx_path=sfx_20s,
            original_audio_44k_path=orig_20s,
            dialogue_gain_db=0.0,
            bgm_gain_db=-2.0,
            sfx_gain_db=0.0,
            ducking_db=-5.0,
            ducking_attack_ms=40.0,
            ducking_release_ms=250.0,
            ffmpeg_bin=ffmpeg_bin,
        )
        mix_wav = tmp_root / "dubbed_mix.wav"
        sf.write(str(mix_wav), mixed_arr, mix_sr)

        # Compare BGM/SFX energy during dialogue vs silence gap
        m_mono = mixed_arr.mean(axis=1)
        speech_rms = float(np.sqrt(np.mean(m_mono[int(1.5 * mix_sr) : int(3.5 * mix_sr)] ** 2)))
        gap_rms = float(np.sqrt(np.mean(m_mono[int(16.5 * mix_sr) : int(19.0 * mix_sr)] ** 2)))
        p6_report = {
            "source_job": target_jobs[0],
            "fit_actions": fit_actions,
            "sync_stats": sync_stats,
            "mix_stats": mix_stats,
            "speech_window_rms": round(speech_rms, 5),
            "bgm_sfx_only_gap_rms": round(gap_rms, 5),
            "src_lufs_20s_snippet": measure_integrated_lufs(orig_20s, ffmpeg_bin) if orig_20s else None,
        }
        print(f"[Phase 6] max_sync_err={sync_stats['max_sync_error_ms']}ms clipping={mix_stats['clipping_samples']} peak_dbfs={mix_stats['peak_dbfs']} lufs={mix_stats['integrated_lufs']} (src={mix_stats['source_lufs']})")
    report["phase6_dubbing"] = p6_report

    out_json = REPO_ROOT / "scripts" / "benchmark_drama_dubbing_results.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved JSON benchmark results to {out_json}")


if __name__ == "__main__":
    main()
