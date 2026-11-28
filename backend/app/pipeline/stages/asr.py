"""
Stage 5: Chinese Speech Recognition (ASR) with Accuracy-First Policy.

Accuracy Policy implemented here:
1. Always preserves original audio and runs Primary ASR (Qwen3-ASR-1.7B by default) on original audio.
2. When separated dialogue exists, also runs Primary ASR on separated dialogue and computes
   character-level differences (never blindly assumes separated audio is superior).
3. Unloads Primary ASR completely, then optionally loads Secondary ASR (Fun-ASR-Nano)
   ONLY for uncertain / disagreeing segments to resolve ambiguities.
4. Persists immutable `asr_raw.json` containing the chosen Chinese transcript plus all candidate passes.
"""

from __future__ import annotations

import difflib
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from app.adapters.decision_laya import build_laya_segment_state
from app.adapters.singing_gate import (
    classify_singing_action,
    get_singing_gate_classifier,
    resample_to_32k_mono,
    should_block_roformer_escalation,
    should_drop_instrumental_heavy_leak,
    should_keep_post_sep_vad_addition,
    should_override_vad_immunity,
    smooth_singing_scores,
)
from app.core.exceptions import JobCancelledError
from app.pipeline.base import PipelineStage, StageContext, StageResult, format_eta, read_json, write_json_atomic
from app.pipeline.stages.audio_extraction import run_ffmpeg_extract
from app.pipeline.stages.source_separation import compute_audio_rms, resolve_separation_strategy

DEFAULT_MIN_VOCAL_RMS = 0.008
ROFORMER_CONTEXT_PAD_MS = 1500

_PUNCT_SPACE_RE = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()—…·\-]+")


def normalize_zh_for_diff(text: str) -> str:
    return _PUNCT_SPACE_RE.sub("", text or "").strip()


def compute_text_similarity(a: str, b: str) -> float:
    na, nb = normalize_zh_for_diff(a), normalize_zh_for_diff(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    return round(difflib.SequenceMatcher(None, na, nb).ratio(), 4)


def slice_wav_chunk(audio: Any, sr: int, start_ms: int, end_ms: int, out_path: Path) -> Path:
    s_idx = max(0, int(round((start_ms / 1000.0) * sr)))
    e_idx = min(len(audio), int(round((end_ms / 1000.0) * sr)))
    chunk = audio[s_idx:e_idx]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), chunk, sr)
    return out_path


def _is_segment_uncertain(
    orig_text: str,
    sep_text: str | None,
    duration_ms: int,
    diff_similarity: float | None,
    threshold: float = 0.85,
) -> tuple[bool, str | None]:
    norm_orig = normalize_zh_for_diff(orig_text)
    if sep_text is not None:
        norm_sep = normalize_zh_for_diff(sep_text)
        if bool(norm_orig) != bool(norm_sep):
            return True, "speech_presence_mismatch"
        if diff_similarity is not None and diff_similarity < threshold:
            return True, f"orig_vs_sep_diff({diff_similarity:.2f})"
    # Long speech segment with zero characters recognized -> suspicious
    if not norm_orig and duration_ms >= 900:
        return True, "empty_transcript_on_speech"
    return False, None


def subtract_covered_intervals(
    cand_start: int,
    cand_end: int,
    existing: list[tuple[int, int]],
    *,
    min_len_ms: int = 350,
) -> list[tuple[int, int]]:
    """
    Subtract already-covered VAD intervals from a post-separation VAD span, returning
    all uncovered speech sub-intervals >= `min_len_ms`.
    Fixes cases where pre-separation VAD only caught a short fragment (e.g. 400ms) inside
    a 5-second speech stretch masked by loud BGM.
    """
    pieces: list[tuple[int, int]] = [(cand_start, cand_end)]
    for e_start, e_end in existing:
        next_pieces: list[tuple[int, int]] = []
        for p_start, p_end in pieces:
            if e_end <= p_start or e_start >= p_end:
                next_pieces.append((p_start, p_end))
            else:
                if e_start > p_start:
                    next_pieces.append((p_start, e_start))
                if e_end < p_end:
                    next_pieces.append((e_end, p_end))
        pieces = next_pieces
        if not pieces:
            break
    return [(s, e) for s, e in pieces if (e - s) >= min_len_ms]


def _is_roformer_lyric_expansion(orig_text: str, roformer_text: str) -> bool:
    """
    Detect when BS-RoFormer (a vocal separator) stripped instruments and amplified
    background singing lyrics onto an already-clean foreground dialogue line.
    Example: orig='美不破费喽。' (5 chars) vs roformer='美不破费了，现实中在输入未发送。' (14 chars).
    """
    no = normalize_zh_for_diff(orig_text)
    nr = normalize_zh_for_diff(roformer_text)
    if len(no) < 2 or len(nr) < len(no) + 4:
        return False
    if len(nr) <= int(len(no) * 1.45):
        return False
    # Check if the original spoken line appears as a prefix/substring of the longer RoFormer output
    window = min(len(nr), len(no) + 2)
    head_sim = difflib.SequenceMatcher(None, no, nr[:window]).ratio()
    tail_sim = difflib.SequenceMatcher(None, no, nr[-window:]).ratio()
    return max(head_sim, tail_sim) >= 0.55


def _singing_text_tiebreaker(
    text: str,
    duration_ms: int,
    norm_text_counts: dict[str, int],
) -> str | None:
    """
    Lightweight secondary text tie-breaker used ONLY on Gate 0.5 grey-zone segments:
      - repeated_chorus: identical normalized text (>=4 chars) repeated >=2 times in the video
      - low_cps_long_seg: long segment (>=3.5s) with abnormally low chars-per-second (<1.2 cps)
    """
    norm = normalize_zh_for_diff(text)
    if len(norm) >= 4 and norm_text_counts.get(norm, 0) >= 2:
        return "repeated_chorus"
    dur_sec = max(0.0, float(duration_ms) / 1000.0)
    if dur_sec >= 3.5 and norm and (len(norm) / dur_sec) < 1.2:
        return f"low_cps({len(norm) / dur_sec:.2f})"
    return None


def _select_best_candidate(
    orig_text: str,
    sep_text: str | None,
    sec_text: str | None,
    *,
    roformer_text: str | None = None,
    bleed_suspected: bool = False,
) -> tuple[str, str]:
    """
    Choose best Chinese transcript without assuming separated audio is always better.
    When BGM bleed is suspected and BS-RoFormer produced clean dialogue, prefer RoFormer
    UNLESS RoFormer expanded a clean foreground line by pulling in background singing lyrics.
    """
    if bleed_suspected and roformer_text and normalize_zh_for_diff(roformer_text):
        if _is_roformer_lyric_expansion(orig_text, roformer_text):
            return orig_text, "original_guarded_against_roformer_lyrics"
        if sec_text and normalize_zh_for_diff(sec_text):
            sim_rof_sec = compute_text_similarity(roformer_text, sec_text)
            sim_orig_sec = compute_text_similarity(orig_text, sec_text)
            if sim_rof_sec >= sim_orig_sec - 0.05:
                return roformer_text, "roformer_confirmed_on_bleed"
        return roformer_text, "roformer_bleed_escalation"

    if sec_text and normalize_zh_for_diff(sec_text):
        if sep_text is not None:
            sim_orig_sec = compute_text_similarity(orig_text, sec_text)
            sim_sep_sec = compute_text_similarity(sep_text, sec_text)
            if sim_sep_sec > sim_orig_sec + 0.05:
                return sep_text, "separated_confirmed_by_secondary"
            if sim_orig_sec >= sim_sep_sec:
                return (orig_text or sec_text), "original_confirmed_by_secondary"
            return sec_text, "secondary_override"
        if not normalize_zh_for_diff(orig_text):
            return sec_text, "secondary_recovery"
        return orig_text, "original_checked_by_secondary"

    if sep_text and not normalize_zh_for_diff(orig_text):
        return sep_text, "separated_recovery"
    return orig_text, "original"


class ASRStage(PipelineStage):
    name = "asr"

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()
        vad_data = read_json(ctx.paths.vad_segments_file)
        vad_segments: list[dict[str, Any]] = vad_data.get("segments", [])

        primary_model = str(ctx.config.get("asr_model", ctx.settings.default_primary_asr_model))
        secondary_model = str(ctx.config.get("secondary_asr_model", ctx.settings.default_secondary_asr_model))
        enable_secondary = bool(ctx.config.get("enable_secondary_asr", True)) and secondary_model != primary_model
        language = str(ctx.config.get("source_language", "zh"))
        hotwords = [h.strip() for h in ctx.config.get("hotwords", []) if isinstance(h, str) and h.strip()]
        precision = str(ctx.config.get("precision", ctx.settings.default_torch_dtype))
        diff_threshold = float(ctx.config.get("asr_diff_threshold", 0.85))

        # Add relevant glossary Chinese terms as ASR hotwords/context without bloating Qwen3-ASR's prompt.
        # Large global glossaries (50+ names) can cause Qwen3-ASR to echo the hotword list on short noisy blips,
        # so keep job-specific terms + global terms that match the video title (capped at 20). The LLM translator
        # still receives the full glossary for translation & homophone correction.
        job_row = ctx.db.get_job(ctx.job_id) or {}
        video_title = str(
            (job_row.get("metadata") or {}).get("title")
            or job_row.get("filename")
            or ""
        )
        glossary = ctx.db.list_glossary(ctx.job_id, include_global=True)
        job_terms = [e["source_zh"].strip() for e in glossary if e.get("job_id") == ctx.job_id and e.get("source_zh")]
        global_terms = [e["source_zh"].strip() for e in glossary if e.get("job_id") is None and e.get("source_zh")]
        for term in job_terms:
            if term and term not in hotwords:
                hotwords.append(term)
        if len(global_terms) <= 20:
            for term in global_terms:
                if term and term not in hotwords:
                    hotwords.append(term)
        else:
            # Prioritize global terms mentioned in the video title (e.g. 清宵 in title)
            for term in global_terms:
                if len(term) >= 2 and term in video_title and term not in hotwords:
                    hotwords.append(term)
        hotwords = hotwords[:20]

        orig_audio_path = ctx.paths.original_audio_16k
        if ctx.config.get("audio_source") == "preprocessed" and ctx.paths.preprocessed_audio_16k.exists():
            orig_audio_path = ctx.paths.preprocessed_audio_16k

        sep_audio_path = (
            ctx.paths.separated_dialogue_16k
            if ctx.paths.separated_dialogue_16k.exists()
            and ctx.config.get("compare_with_separated", True)
            else None
        )

        prep_ckpt_path = ctx.paths.stages_dir / "asr_prep_ckpt.json"
        prep_cache: dict[str, Any] | None = None
        if prep_ckpt_path.exists():
            try:
                loaded_prep = read_json(prep_ckpt_path)
                if (
                    isinstance(loaded_prep.get("vad_segments"), list)
                    and bool(loaded_prep.get("has_sep")) == bool(sep_audio_path and sep_audio_path.exists())
                    and bool(loaded_prep.get("keep_lyrics")) == bool(ctx.config.get("keep_lyrics", ctx.settings.keep_lyrics))
                    and bool(loaded_prep.get("enable_singing_gate")) == bool(ctx.config.get("enable_singing_gate", True))
                ):
                    prep_cache = loaded_prep
                    vad_segments = loaded_prep["vad_segments"]
                    ctx.log(
                        f"Resumed pre-ASR prep (post-sep VAD + Gate 0.5 singing scores) from checkpoint for {len(vad_segments)} segment(s).",
                        stage=self.name,
                    )
            except Exception:
                prep_cache = None

        # Post-separation VAD recovery: uncover dialogue masked by loud BGM during pre-separation VAD
        if prep_cache is None and sep_audio_path and sep_audio_path.exists():
            try:
                from app.pipeline.stages.vad import detect_speech_regions_silero

                sep_vad_segs, _ = detect_speech_regions_silero(
                    sep_audio_path,
                    threshold=float(ctx.config.get("vad_threshold", ctx.settings.vad_threshold)),
                    min_speech_duration_ms=max(250, int(ctx.config.get("vad_min_speech_ms", ctx.settings.vad_min_speech_ms))),
                    min_silence_duration_ms=int(ctx.config.get("vad_min_silence_ms", ctx.settings.vad_min_silence_ms)),
                    speech_pad_ms=int(ctx.config.get("vad_speech_pad_ms", ctx.settings.vad_speech_pad_ms)),
                )
                existing_intervals = sorted(
                    (int(e["start_ms"]), int(e["end_ms"])) for e in vad_segments
                )
                recovered: list[dict[str, Any]] = []
                for cand in sep_vad_segs:
                    c_start, c_end = int(cand["start_ms"]), int(cand["end_ms"])
                    if c_end - c_start < 650:
                        continue
                    for u_start, u_end in subtract_covered_intervals(
                        c_start, c_end, existing_intervals, min_len_ms=650
                    ):
                        recovered.append(
                            {
                                "start_ms": u_start,
                                "end_ms": u_end,
                                "duration_ms": u_end - u_start,
                                "vad_source": "post_sep",
                            }
                        )
                if recovered:
                    merged = sorted([*vad_segments, *recovered], key=lambda x: int(x["start_ms"]))
                    vad_segments = [
                        {
                            "index": i,
                            "start_ms": int(r["start_ms"]),
                            "end_ms": int(r["end_ms"]),
                            "duration_ms": int(r["end_ms"]) - int(r["start_ms"]),
                            "vad_source": str(r.get("vad_source") or "primary"),
                        }
                        for i, r in enumerate(merged)
                    ]
                    ctx.log(
                        f"Post-separation VAD recovered {len(recovered)} speech region(s) masked by BGM.",
                        stage=self.name,
                    )
            except Exception as exc:
                ctx.log(f"Post-separation VAD recovery skipped ({exc}).", stage=self.name, level="WARNING")
        full_roformer_path = (
            ctx.paths.separated_roformer_16k
            if ctx.paths.separated_roformer_16k.exists()
            else None
        )
        sep_strategy, _ = resolve_separation_strategy(ctx.config)
        enable_sep = bool(ctx.config.get("enable_source_separation", False))
        min_vocal_rms = float(ctx.config.get("min_vocal_rms", DEFAULT_MIN_VOCAL_RMS))
        keep_lyrics = bool(ctx.config.get("keep_lyrics", ctx.settings.keep_lyrics))
        enable_singing_gate = bool(ctx.config.get("enable_singing_gate", True))

        # Load per-VAD-segment RMS bleed analysis from TIGER-DnR (if available)
        bleed_by_vad: dict[int, dict[str, Any]] = {}
        if ctx.paths.separation_analysis_file.exists():
            try:
                analysis_data = read_json(ctx.paths.separation_analysis_file)
                for row in analysis_data.get("segments", []):
                    bleed_by_vad[int(row["vad_index"])] = row
            except Exception:
                bleed_by_vad = {}

        # Materialize disk chunks once so inference uses bounded disk-backed chunks
        orig_audio: np.ndarray | None = None
        orig_sr: int = 16000
        orig_chunks: list[Path] = []
        need_orig_slice = any(
            not (ctx.paths.chunks_dir / f"orig_{seg['index']:04d}.wav").exists()
            or (ctx.paths.chunks_dir / f"orig_{seg['index']:04d}.wav").stat().st_size <= 44
            for seg in vad_segments
        )
        if need_orig_slice or (prep_cache is None and enable_singing_gate and vad_segments):
            orig_audio, orig_sr = sf.read(str(orig_audio_path), dtype="float32")
            if orig_audio.ndim > 1:
                orig_audio = orig_audio.mean(axis=1)

        for seg in vad_segments:
            p = ctx.paths.chunks_dir / f"orig_{seg['index']:04d}.wav"
            if not p.exists() or p.stat().st_size <= 44:
                assert orig_audio is not None
                slice_wav_chunk(orig_audio, orig_sr, seg["start_ms"], seg["end_ms"], p)
            orig_chunks.append(p)

        sep_chunks: list[Path] = []
        sep_audio_for_gate: np.ndarray | None = None
        sep_sr_for_gate: int = 16000
        if sep_audio_path is not None:
            need_sep_slice = any(
                not (ctx.paths.chunks_dir / f"sep_{seg['index']:04d}.wav").exists()
                or (ctx.paths.chunks_dir / f"sep_{seg['index']:04d}.wav").stat().st_size <= 44
                for seg in vad_segments
            )
            sep_audio: np.ndarray | None = None
            sep_sr = 16000
            if need_sep_slice:
                sep_audio, sep_sr = sf.read(str(sep_audio_path), dtype="float32")
                if sep_audio.ndim > 1:
                    sep_audio = sep_audio.mean(axis=1)
            for seg in vad_segments:
                p = ctx.paths.chunks_dir / f"sep_{seg['index']:04d}.wav"
                if not p.exists() or p.stat().st_size <= 44:
                    assert sep_audio is not None
                    slice_wav_chunk(sep_audio, sep_sr, seg["start_ms"], seg["end_ms"], p)
                sep_chunks.append(p)
            sep_audio_for_gate = sep_audio
            sep_sr_for_gate = sep_sr

        # ------------------------------------------------------------------
        # Gate 0.5: CPU-only PANNs CNN14 Singing-vs-Speech Classifier (0 MiB VRAM)
        # Runs on `original_16k.wav` (preserves musical context needed by AudioSet CNN14)
        # with temporal neighbor smoothing before Primary ASR.
        # ------------------------------------------------------------------
        singing_scores: dict[int, dict[str, Any]] = {}
        singing_dropped_indices: set[int] = set()
        singing_drop_reasons: dict[int, str] = {}
        singing_warning_indices: set[int] = set()
        singing_roformer_blocked_indices: set[int] = set()
        if prep_cache is not None:
            singing_scores = {int(k): v for k, v in (prep_cache.get("singing_scores") or {}).items()}
            singing_dropped_indices = {int(i) for i in (prep_cache.get("singing_dropped_indices") or [])}
            singing_drop_reasons = {int(k): str(v) for k, v in (prep_cache.get("singing_drop_reasons") or {}).items()}
            singing_warning_indices = {int(i) for i in (prep_cache.get("singing_warning_indices") or [])}
            singing_roformer_blocked_indices = {
                int(i) for i in (prep_cache.get("singing_roformer_blocked_indices") or [])
            }
        elif enable_singing_gate and vad_segments:
            try:
                assert orig_audio is not None
                t_sg = time.monotonic()
                audio_32k = resample_to_32k_mono(orig_audio, orig_sr)
                clf = get_singing_gate_classifier(ctx.settings.resolved_models_dir() / "panns")
                raw_scores = clf.score_segments(audio_32k, vad_segments)
                smoothed_scores = smooth_singing_scores(vad_segments, raw_scores)
                for idx, sc in enumerate(smoothed_scores):
                    seg = vad_segments[idx]
                    binfo = bleed_by_vad.get(int(seg["index"])) or {}
                    p_sg = sc["p_singing"]
                    p_sp = sc["p_speech"]
                    ratio = sc["singing_ratio"]
                    action = classify_singing_action(p_sg, p_sp, ratio, keep_lyrics=keep_lyrics)
                    block_rof = should_block_roformer_escalation(p_sg, ratio, keep_lyrics=keep_lyrics)
                    override_vad = should_override_vad_immunity(p_sg, ratio, keep_lyrics=keep_lyrics)

                    # Fix 2: Drop pure instrumental heavy_leak noise before BS-RoFormer escalation
                    is_inst_heavy_drop = should_drop_instrumental_heavy_leak(
                        binfo.get("acoustic_decision") == "heavy_leak",
                        binfo.get("vad_clean_speech_prob"),
                        p_sp,
                        keep_lyrics=keep_lyrics,
                    )
                    # Fix 3: Strict AND filter ONLY on additional regions injected by post-sep VAD
                    is_post_sep_drop = (
                        seg.get("vad_source") == "post_sep"
                        and not should_keep_post_sep_vad_addition(p_sp, ratio, keep_lyrics=keep_lyrics)
                    )

                    drop_reason: str | None = None
                    if action == "hard_drop":
                        drop_reason = "gate05_singing_hard_drop"
                    elif is_inst_heavy_drop:
                        action = "hard_drop"
                        block_rof = True
                        drop_reason = "gate05_instrumental_heavy_leak_drop"
                    elif is_post_sep_drop:
                        action = "hard_drop"
                        block_rof = True
                        drop_reason = "gate05_post_sep_vad_filtered"

                    singing_scores[idx] = {
                        "p_speech": p_sp,
                        "p_singing": p_sg,
                        "singing_ratio": ratio,
                        "raw_p_singing": sc.get("raw_p_singing", p_sg),
                        "raw_singing_ratio": sc.get("raw_singing_ratio", ratio),
                        "action": action,
                        "singing_warning": action == "soft_flag",
                        "block_roformer": block_rof,
                        "override_vad_immunity": override_vad,
                    }
                    if drop_reason is not None:
                        singing_dropped_indices.add(idx)
                        singing_drop_reasons[idx] = drop_reason
                    elif action == "soft_flag":
                        singing_warning_indices.add(idx)
                    if block_rof:
                        singing_roformer_blocked_indices.add(idx)
                del audio_32k
                ctx.log(
                    f"Gate 0.5 (PANNs CNN14 CPU on original_16k) scored {len(vad_segments)} segment(s) in {time.monotonic() - t_sg:.1f}s "
                    f"(hard_dropped={len(singing_dropped_indices)}, soft_flagged={len(singing_warning_indices)}, "
                    f"roformer_blocked={len(singing_roformer_blocked_indices)}, keep_lyrics={keep_lyrics}).",
                    stage=self.name,
                )
            except Exception as exc:
                ctx.log(f"Gate 0.5 singing classifier skipped ({exc}).", stage=self.name, level="WARNING")

        if prep_cache is None and vad_segments:
            try:
                write_json_atomic(
                    prep_ckpt_path,
                    {
                        "has_sep": bool(sep_audio_path and sep_audio_path.exists()),
                        "keep_lyrics": keep_lyrics,
                        "enable_singing_gate": enable_singing_gate,
                        "vad_segments": vad_segments,
                        "singing_scores": {str(k): v for k, v in singing_scores.items()},
                        "singing_dropped_indices": sorted(singing_dropped_indices),
                        "singing_drop_reasons": {str(k): v for k, v in singing_drop_reasons.items()},
                        "singing_warning_indices": sorted(singing_warning_indices),
                        "singing_roformer_blocked_indices": sorted(singing_roformer_blocked_indices),
                    },
                )
            except Exception:
                pass
        del orig_audio
        del sep_audio_for_gate

        # If full BS-RoFormer stem already exists (full_dual / roformer_only), slice & measure RMS now
        full_roformer_chunks: list[Path] = []
        roformer_vocal_rms: dict[int, float] = {}
        music_only_indices: set[int] = set()
        if full_roformer_path is not None:
            rof_audio, rof_sr = sf.read(str(full_roformer_path), dtype="float32")
            if rof_audio.ndim > 1:
                rof_audio = rof_audio.mean(axis=1)
            for idx, seg in enumerate(vad_segments):
                p = ctx.paths.chunks_dir / f"roformer_full_{seg['index']:04d}.wav"
                s_idx = max(0, int(round((seg["start_ms"] / 1000.0) * rof_sr)))
                e_idx = min(len(rof_audio), max(s_idx + 1, int(round((seg["end_ms"] / 1000.0) * rof_sr))))
                seg_slice = rof_audio[s_idx:e_idx]
                rms = compute_audio_rms(seg_slice)
                roformer_vocal_rms[idx] = round(rms, 6)
                if rms < min_vocal_rms:
                    music_only_indices.add(idx)
                sf.write(str(p), seg_slice, rof_sr, subtype="PCM_16")
                full_roformer_chunks.append(p)
            del rof_audio

        # Identify deterministic heavy-leak segments from Stage 1 CPU Acoustic Analyzer
        # (In dynamic_cascade mode, skip running Qwen3-ASR on the polluted TIGER stem for these,
        #  UNLESS Gate 0.5 blocked BS-RoFormer singing amplification or already hard-dropped them!)
        heavy_leak_indices: set[int] = set()
        if enable_sep and sep_strategy == "dynamic_cascade" and bleed_by_vad:
            for idx, seg in enumerate(vad_segments):
                if idx in singing_dropped_indices or idx in singing_roformer_blocked_indices:
                    continue
                binfo = bleed_by_vad.get(int(seg["index"])) or {}
                if binfo.get("acoustic_decision") == "heavy_leak":
                    heavy_leak_indices.add(idx)

        # ------------------------------------------------------------------
        # Pass 1: Primary ASR on original audio (+ TIGER-DnR & full RoFormer if available)
        # Uses GPU batching (batch_size=4) for ~3x faster inference on RTX 4070.
        # Skips Gate 0.5 hard-dropped singing segments completely!
        # ------------------------------------------------------------------
        orig_results: list[dict[str, Any]] = [
            {"text": "", "language": language, "emotion": None, "events": []}
            for _ in vad_segments
        ]
        sep_results_map: dict[int, dict[str, Any]] = {}
        roformer_results: dict[int, dict[str, Any]] = {}
        asr_batch_size = max(1, min(8, int(ctx.config.get("asr_batch_size", 4))))
        active_orig_indices = [i for i in range(len(orig_chunks)) if i not in singing_dropped_indices]

        orig_ckpt_path = ctx.paths.chunks_dir / "asr_orig_ckpt.json"
        sep_ckpt_path = ctx.paths.chunks_dir / "asr_sep_ckpt.json"
        orig_done_set: set[int] = set()
        if orig_ckpt_path.exists():
            try:
                ckpt = read_json(orig_ckpt_path)
                if ckpt.get("model") == primary_model and ckpt.get("total") == len(vad_segments):
                    for k_str, val in (ckpt.get("results") or {}).items():
                        k_int = int(k_str)
                        if 0 <= k_int < len(orig_results):
                            orig_results[k_int] = val
                            orig_done_set.add(k_int)
                    if orig_done_set:
                        ctx.log(
                            f"Resumed Primary ASR (original) from checkpoint: {len(orig_done_set)}/{len(active_orig_indices)} chunk(s) already done.",
                            stage=self.name,
                        )
            except Exception:
                orig_done_set.clear()

        if sep_ckpt_path.exists():
            try:
                ckpt = read_json(sep_ckpt_path)
                if ckpt.get("model") == primary_model and ckpt.get("total") == len(vad_segments):
                    for k_str, val in (ckpt.get("results") or {}).items():
                        sep_results_map[int(k_str)] = val
                    if sep_results_map:
                        ctx.log(
                            f"Resumed Primary ASR (separated) from checkpoint: {len(sep_results_map)} chunk(s) already done.",
                            stage=self.name,
                        )
            except Exception:
                sep_results_map.clear()

        remaining_orig_indices = [i for i in active_orig_indices if i not in orig_done_set]

        ctx.log(
            f"Loading Primary ASR '{primary_model}' (precision={precision}, batch={asr_batch_size}) "
            f"for {len(remaining_orig_indices)}/{len(vad_segments)} chunk(s)...",
            stage=self.name,
        )
        with ctx.model_manager.acquire(
            primary_model,
            stage_name=self.name,
            config={"precision": precision, "batch_size": asr_batch_size},
        ) as asr_adapter:
            ctx.db.update_job(ctx.job_id, active_model=asr_adapter.spec.display_name)
            ctx.log(
                f"Primary ASR '{asr_adapter.spec.display_name}' loaded on GPU. Transcribing {len(remaining_orig_indices)} chunk(s)...",
                stage=self.name,
            )
            t_orig = time.monotonic()
            last_orig_log = t_orig
            orig_since_ckpt = 0
            for b_start in range(0, len(remaining_orig_indices), asr_batch_size):
                ctx.check_cancelled()
                batch_idxs = remaining_orig_indices[b_start : b_start + asr_batch_size]
                batch_paths = [str(orig_chunks[i]) for i in batch_idxs]
                batch_res = asr_adapter.transcribe_batch(
                    batch_paths,
                    language=language,
                    hotwords=hotwords or None,
                )
                for idx_val, res_obj in zip(batch_idxs, batch_res):
                    orig_results[idx_val] = res_obj.to_dict()
                    orig_done_set.add(idx_val)
                orig_since_ckpt += len(batch_idxs)
                done = min(b_start + asr_batch_size, len(remaining_orig_indices))
                if orig_since_ckpt >= 250 or done == len(remaining_orig_indices):
                    orig_since_ckpt = 0
                    write_json_atomic(
                        orig_ckpt_path,
                        {
                            "model": primary_model,
                            "total": len(vad_segments),
                            "results": {str(i): orig_results[i] for i in orig_done_set},
                        },
                    )
                now = time.monotonic()
                if done == len(remaining_orig_indices) or (now - last_orig_log) >= 6.0 or done == asr_batch_size:
                    last_orig_log = now
                    elapsed = max(0.01, now - t_orig)
                    rate = done / elapsed
                    eta = (len(remaining_orig_indices) - done) / rate if rate > 0 else None
                    pct = (len(orig_done_set) / max(1, len(active_orig_indices))) * 100.0
                    ctx.log(
                        f"Primary ASR (original): {len(orig_done_set)}/{len(active_orig_indices)} chunks ({pct:.1f}%) · "
                        f"{rate:.1f} ch/s · ETA {format_eta(eta)}",
                        stage=self.name,
                    )

            if sep_chunks:
                sep_target_indices = [
                    i
                    for i in range(len(sep_chunks))
                    if i not in heavy_leak_indices and i not in singing_dropped_indices
                ]
                remaining_sep_indices = [i for i in sep_target_indices if i not in sep_results_map]
                if remaining_sep_indices:
                    ctx.log(
                        f"Running Primary ASR '{primary_model}' on {len(remaining_sep_indices)}/{len(sep_chunks)} "
                        f"separated dialogue chunk(s) (skipped {len(heavy_leak_indices)} deterministic heavy-leak -> BS-RoFormer)...",
                        stage=self.name,
                    )
                    t_sep = time.monotonic()
                    last_sep_log = t_sep
                    sep_since_ckpt = 0
                    for b_start in range(0, len(remaining_sep_indices), asr_batch_size):
                        ctx.check_cancelled()
                        batch_idxs = remaining_sep_indices[b_start : b_start + asr_batch_size]
                        batch_paths = [str(sep_chunks[i]) for i in batch_idxs]
                        batch_res = asr_adapter.transcribe_batch(
                            batch_paths,
                            language=language,
                            hotwords=hotwords or None,
                        )
                        for idx_val, res_obj in zip(batch_idxs, batch_res):
                            sep_results_map[idx_val] = res_obj.to_dict()
                        sep_since_ckpt += len(batch_idxs)
                        done = min(b_start + asr_batch_size, len(remaining_sep_indices))
                        if sep_since_ckpt >= 250 or done == len(remaining_sep_indices):
                            sep_since_ckpt = 0
                            write_json_atomic(
                                sep_ckpt_path,
                                {
                                    "model": primary_model,
                                    "total": len(vad_segments),
                                    "results": {str(k): v for k, v in sep_results_map.items()},
                                },
                            )
                        now = time.monotonic()
                        if done == len(remaining_sep_indices) or (now - last_sep_log) >= 6.0 or done == asr_batch_size:
                            last_sep_log = now
                            elapsed = max(0.01, now - t_sep)
                            rate = done / elapsed
                            eta = (len(remaining_sep_indices) - done) / rate if rate > 0 else None
                            total_done = len(sep_target_indices) - len(remaining_sep_indices) + done
                            pct = (total_done / max(1, len(sep_target_indices))) * 100.0
                            ctx.log(
                                f"Primary ASR (separated A/B): {total_done}/{len(sep_target_indices)} chunks ({pct:.1f}%) · "
                                f"{rate:.1f} ch/s · ETA {format_eta(eta)}",
                                stage=self.name,
                            )

            if full_roformer_chunks:
                active_rof_indices = [
                    i
                    for i in range(len(full_roformer_chunks))
                    if i not in music_only_indices and i not in singing_dropped_indices
                ]
                if active_rof_indices:
                    ctx.log(
                        f"Running Primary ASR '{primary_model}' on {len(active_rof_indices)} BS-RoFormer vocal chunk(s) "
                        f"({len(music_only_indices)} music-only gated)...",
                        stage=self.name,
                    )
                    for b_start in range(0, len(active_rof_indices), asr_batch_size):
                        ctx.check_cancelled()
                        batch_idxs = active_rof_indices[b_start : b_start + asr_batch_size]
                        batch_paths = [str(full_roformer_chunks[i]) for i in batch_idxs]
                        batch_res = asr_adapter.transcribe_batch(
                            batch_paths,
                            language=language,
                            hotwords=hotwords or None,
                        )
                        for idx_val, res_obj in zip(batch_idxs, batch_res):
                            roformer_results[idx_val] = res_obj.to_dict()
        ctx.db.update_job(ctx.job_id, active_model=None)

        # Build initial uncertainty & acoustic triage lists
        norm_text_counts: dict[str, int] = {}
        for idx, res in enumerate(orig_results):
            if idx in singing_dropped_indices:
                continue
            nt = normalize_zh_for_diff(res.get("text", ""))
            if len(nt) >= 4:
                norm_text_counts[nt] = norm_text_counts.get(nt, 0) + 1

        uncertain_indices: list[int] = []
        bleed_indices: list[int] = []
        laya_trigger_indices: list[int] = []
        singing_tiebreakers: dict[int, str] = {}
        diff_meta: list[tuple[float | None, bool, str | None, bool, float | None]] = []
        for idx, seg in enumerate(vad_segments):
            if idx in singing_dropped_indices:
                diff_meta.append((None, False, "singing_hard_drop", True, None))
                continue

            o_text = orig_results[idx]["text"]
            s_res_item = sep_results_map.get(idx)
            s_text = s_res_item["text"] if s_res_item is not None else None
            sim = compute_text_similarity(o_text, s_text) if s_text is not None else None
            uncertain, reason = _is_segment_uncertain(o_text, s_text, seg["duration_ms"], sim, threshold=diff_threshold)

            bleed_info = bleed_by_vad.get(int(seg["index"])) or {}
            bleed_ratio = bleed_info.get("music_to_dialogue_rms", bleed_info.get("bleed_ratio"))
            rms_bleed = bool(bleed_info.get("rms_bleed", False))
            acoustic_ambiguous = bool(bleed_info.get("acoustic_ambiguous", False))
            is_heavy_leak = idx in heavy_leak_indices
            sing_info = singing_scores.get(idx) or {}
            is_singing_grey = idx in singing_warning_indices

            # Secondary lightweight text tie-breaker ONLY for Gate 0.5 grey-zone segments
            if is_singing_grey and not keep_lyrics:
                tb = _singing_text_tiebreaker(o_text, seg["duration_ms"], norm_text_counts)
                if tb:
                    singing_tiebreakers[idx] = tb
                    uncertain = True
                    reason = reason or f"singing_grey_{tb}"

            asr_disagrees = sim is not None and sim < diff_threshold
            if is_heavy_leak:
                bleed_suspected = True
                bleed_indices.append(idx)
                uncertain = True
                reason = reason or f"heavy_leak_acoustic(rms={bleed_ratio})"
            elif (acoustic_ambiguous or asr_disagrees or is_singing_grey) and idx not in music_only_indices:
                # Candidate for Stage 2 Laya-Multilingual batched decision layer
                laya_trigger_indices.append(idx)
                bleed_suspected = bool(rms_bleed or asr_disagrees or (is_singing_grey and idx in singing_tiebreakers))
            else:
                bleed_suspected = bool(rms_bleed)

            if bleed_suspected and not is_heavy_leak and idx not in laya_trigger_indices:
                bleed_indices.append(idx)
                if not uncertain:
                    uncertain = True
                    reason = f"bgm_bleed_rms({bleed_ratio:.2f})" if bleed_ratio is not None else "bgm_bleed"

            diff_meta.append((sim, uncertain, reason, bleed_suspected, bleed_ratio))
            if uncertain and idx not in music_only_indices:
                uncertain_indices.append(idx)

        # ------------------------------------------------------------------
        # Stage 2: `laya-multilingual` Batched Decision Layer (Ambiguous / Disagreeing ONLY)
        # Primary ASR is ALREADY unloaded from VRAM! Strictly sequential load -> batch -> unload.
        # ------------------------------------------------------------------
        laya_decisions: dict[int, dict[str, Any]] = {}
        laya_bgm_dropped_indices: set[int] = set()
        enable_laya = bool(ctx.config.get("enable_laya_triage", True))
        laya_registered = any(m["key"] == "laya-multilingual" for m in ctx.model_manager.list_models())
        if enable_laya and laya_registered and laya_trigger_indices:
            ctx.log(
                f"Loading Laya-Multilingual decision model for {len(laya_trigger_indices)}/{len(vad_segments)} "
                "ambiguous/disagreeing segment(s)...",
                stage=self.name,
            )
            laya_states: list[dict[str, Any]] = []
            for idx in laya_trigger_indices:
                seg = vad_segments[idx]
                binfo = bleed_by_vad.get(int(seg["index"])) or {}
                sinfo = singing_scores.get(idx) or {}
                prev_txt = orig_results[idx - 1]["text"] if idx > 0 else ""
                next_txt = orig_results[idx + 1]["text"] if idx + 1 < len(orig_results) else ""
                s_item = sep_results_map.get(idx)
                laya_states.append(
                    build_laya_segment_state(
                        music_to_dialogue_rms=binfo.get("music_to_dialogue_rms", binfo.get("bleed_ratio")),
                        vad_clean_speech_prob=binfo.get("vad_clean_speech_prob"),
                        spectral_flatness=binfo.get("spectral_flatness"),
                        spectral_centroid=binfo.get("spectral_centroid"),
                        p_singing=sinfo.get("p_singing"),
                        p_speech=sinfo.get("p_speech"),
                        singing_ratio=sinfo.get("singing_ratio"),
                        prev_line=prev_txt,
                        orig=orig_results[idx]["text"],
                        tiger=s_item["text"] if s_item else "",
                        next_line=next_txt,
                    )
                )
            try:
                laya_batch_size = max(1, min(64, int(ctx.config.get("laya_batch_size", 16))))
                with ctx.model_manager.acquire(
                    "laya-multilingual",
                    stage_name=f"{self.name}:laya_triage",
                    config={"learner_dir": str(ctx.settings.resolved_laya_learner_dir())},
                ) as laya_adapter:
                    ctx.db.update_job(ctx.job_id, active_model=laya_adapter.spec.display_name)
                    batch_decisions = laya_adapter.evaluate_segments_batch(laya_states, batch_size=laya_batch_size)
                ctx.db.update_job(ctx.job_id, active_model=None)

                laya_escalated = 0
                laya_cleared = 0
                # Only allow Laya to auto-drop segments when the user has provided explicit HITL
                # Learner feedback (>= 5 examples); zero-shot Laya escalates to BS-RoFormer instead
                # of blindly dropping real dialogue!
                learner_jsonl = ctx.settings.resolved_laya_learner_dir() / "hitl_audio_feedback.jsonl"
                learner_examples = 0
                if learner_jsonl.exists():
                    try:
                        with learner_jsonl.open("r", encoding="utf-8") as fh:
                            learner_examples = sum(1 for _ in fh)
                    except Exception:
                        learner_examples = 0
                allow_laya_autodrop = bool(
                    ctx.config.get("allow_laya_zero_shot_drop", False) or learner_examples >= 5
                )

                for idx, dec in zip(laya_trigger_indices, batch_decisions):
                    laya_decisions[idx] = dec
                    sim, uncertain, reason, bleed_suspected, bleed_ratio = diff_meta[idx]
                    seg_binfo = bleed_by_vad.get(int(vad_segments[idx]["index"])) or {}
                    vad_speech_prob = seg_binfo.get("vad_clean_speech_prob")
                    sing_info = singing_scores.get(idx) or {}
                    # Never let text-only Laya hard-drop a segment where Silero VAD confirms
                    # clear human speech (>= 0.50) on the separated dialogue stem — UNLESS
                    # Gate 0.5 singing scores invalidate VAD immunity (p_singing>=0.45 & ratio>=0.50)!
                    vad_overridden = should_override_vad_immunity(
                        sing_info.get("p_singing"),
                        sing_info.get("singing_ratio"),
                        keep_lyrics=keep_lyrics,
                    )
                    low_speech_prob = vad_overridden or vad_speech_prob is None or float(vad_speech_prob) < 0.50
                    if dec.get("drop_as_bgm") and allow_laya_autodrop and low_speech_prob:
                        laya_bgm_dropped_indices.add(idx)
                    elif dec.get("drop_as_bgm") or dec.get("escalate_roformer"):
                        laya_escalated += 1
                        if idx not in bleed_indices:
                            bleed_indices.append(idx)
                        if idx not in uncertain_indices:
                            uncertain_indices.append(idx)
                        diff_meta[idx] = (
                            sim,
                            True,
                            reason or ("laya_bgm_escalate" if dec.get("drop_as_bgm") else "laya_escalate_roformer"),
                            True,
                            bleed_ratio,
                        )
                    else:
                        laya_cleared += 1
                        if dec.get("needs_human_review"):
                            if idx not in uncertain_indices:
                                uncertain_indices.append(idx)
                            diff_meta[idx] = (sim, True, reason or "laya_review", bleed_suspected, bleed_ratio)
                        else:
                            diff_meta[idx] = (sim, uncertain, reason or "laya_clean", False, bleed_ratio)

                ctx.log(
                    f"Laya-Multilingual triage complete & unloaded from VRAM: "
                    f"bgm_dropped={len(laya_bgm_dropped_indices)}, escalated={laya_escalated}, clean={laya_cleared}.",
                    stage=self.name,
                )
            except JobCancelledError:
                raise
            except Exception as exc:
                ctx.db.update_job(ctx.job_id, active_model=None)
                ctx.log(
                    f"Laya-Multilingual triage unavailable/failed ({exc}); falling back to deterministic bleed escalation.",
                    stage=self.name,
                    level="WARNING",
                )
                for idx in laya_trigger_indices:
                    if diff_meta[idx][3] and idx not in bleed_indices:
                        bleed_indices.append(idx)
        else:
            # If Laya is disabled or not registered, escalate bleed_suspected trigger segments deterministically
            for idx in laya_trigger_indices:
                if diff_meta[idx][3] and idx not in bleed_indices:
                    bleed_indices.append(idx)

        # Ensure deterministic order and remove any dropped or Gate-0.5-blocked singing segments from BS-RoFormer escalation
        bleed_indices = sorted(
            {
                i
                for i in bleed_indices
                if i not in laya_bgm_dropped_indices
                and i not in music_only_indices
                and i not in singing_dropped_indices
                and i not in singing_roformer_blocked_indices
            }
        )
        uncertain_indices = sorted(
            {
                i
                for i in uncertain_indices
                if i not in laya_bgm_dropped_indices
                and i not in music_only_indices
                and i not in singing_dropped_indices
            }
        )

        # ------------------------------------------------------------------
        # Pass 1.5 (Dynamic Cascade): Escalate ONLY bleed_suspected segments to BS-RoFormer
        # Primary ASR is ALREADY unloaded from VRAM!
        # ------------------------------------------------------------------
        escalated_roformer_chunks: dict[int, Path] = {}
        rof_esc_ckpt_path = ctx.paths.stages_dir / "asr_roformer_esc_ckpt.json"
        rof_esc_done_set: set[int] = set()
        if enable_sep and sep_strategy == "dynamic_cascade" and bleed_indices and not full_roformer_chunks:
            if rof_esc_ckpt_path.exists():
                try:
                    rc = read_json(rof_esc_ckpt_path)
                    if int(rc.get("total", -1)) == len(vad_segments):
                        for k_str, rms_val in (rc.get("roformer_vocal_rms") or {}).items():
                            roformer_vocal_rms[int(k_str)] = float(rms_val)
                        for m_idx in (rc.get("music_only_indices") or []):
                            music_only_indices.add(int(m_idx))
                        for k_str, p_str in (rc.get("escalated_chunks") or {}).items():
                            p_obj = Path(str(p_str))
                            if p_obj.exists() and p_obj.stat().st_size > 44:
                                escalated_roformer_chunks[int(k_str)] = p_obj
                        rof_esc_done_set = {int(i) for i in (rc.get("done_indices") or [])}
                        if rof_esc_done_set:
                            ctx.log(
                                f"Resumed BS-RoFormer escalation from checkpoint: {len(rof_esc_done_set)}/{len(bleed_indices)} flagged segment(s) already done.",
                                stage=self.name,
                            )
                except Exception:
                    rof_esc_done_set.clear()

            remaining_bleed = [idx for idx in bleed_indices if idx not in rof_esc_done_set]
            if remaining_bleed:
                ctx.log(
                    f"Dynamic Cascade: escalating {len(remaining_bleed)}/{len(bleed_indices)} remaining bleed-suspected segment(s) "
                    "to BS-RoFormer (with 1.5s context padding)...",
                    stage=self.name,
                )
                esc_source_wav = (
                    ctx.paths.original_audio_44k
                    if ctx.paths.original_audio_44k.exists()
                    else ctx.paths.original_audio_16k
                )
                esc_tmp_dir = ctx.paths.chunks_dir / "roformer_esc"
                esc_tmp_dir.mkdir(parents=True, exist_ok=True)
                try:
                    esc_audio, esc_sr = sf.read(str(esc_source_wav), dtype="float32")
                    if esc_audio.ndim > 1:
                        esc_audio = esc_audio.mean(axis=1)
                    total_esc_ms = int(round((len(esc_audio) / max(1, esc_sr)) * 1000.0))

                    with ctx.model_manager.acquire(
                        "bs-roformer",
                        stage_name=f"{self.name}:roformer_escalation",
                        config=ctx.config.get("separation_config"),
                    ) as rof_adapter:
                        ctx.db.update_job(ctx.job_id, active_model=rof_adapter.spec.display_name)
                        t_esc = time.monotonic()
                        last_esc_log = t_esc
                        since_rof_ckpt = 0
                        for pos, idx in enumerate(remaining_bleed, start=1):
                            ctx.check_cancelled()
                            seg = vad_segments[idx]
                            seg_s = int(seg["start_ms"])
                            seg_e = int(seg["end_ms"])
                            pad_s = max(0, seg_s - ROFORMER_CONTEXT_PAD_MS)
                            pad_e = min(total_esc_ms, seg_e + ROFORMER_CONTEXT_PAD_MS)

                            padded_in = esc_tmp_dir / f"pad_in_{idx:04d}.wav"
                            slice_wav_chunk(esc_audio, esc_sr, pad_s, pad_e, padded_in)
                            seg_out_dir = esc_tmp_dir / f"seg_{idx:04d}"
                            try:
                                stems = rof_adapter.separate(padded_in, seg_out_dir)
                                vocal_stem = stems.get("dialogue")
                                if vocal_stem and vocal_stem.exists():
                                    vocal_16k = esc_tmp_dir / f"voc16_{idx:04d}.wav"
                                    run_ffmpeg_extract(
                                        ctx.settings.resolved_ffmpeg(),
                                        vocal_stem,
                                        vocal_16k,
                                        sample_rate=16000,
                                        channels=1,
                                    )
                                    voc_data, voc_sr = sf.read(str(vocal_16k), dtype="float32")
                                    if voc_data.ndim > 1:
                                        voc_data = voc_data.mean(axis=1)
                                    rel_s = max(0, seg_s - pad_s)
                                    rel_e = max(rel_s + 50, seg_e - pad_s)
                                    trimmed = voc_data[
                                        int(round((rel_s / 1000.0) * voc_sr)) : int(round((rel_e / 1000.0) * voc_sr))
                                    ]
                                    rms = compute_audio_rms(trimmed)
                                    roformer_vocal_rms[idx] = round(rms, 6)
                                    if rms < min_vocal_rms:
                                        music_only_indices.add(idx)
                                    else:
                                        rof_chunk = ctx.paths.chunks_dir / f"roformer_{idx:04d}.wav"
                                        sf.write(str(rof_chunk), trimmed, voc_sr, subtype="PCM_16")
                                        escalated_roformer_chunks[idx] = rof_chunk
                            except JobCancelledError:
                                raise
                            except Exception as seg_exc:
                                if isinstance(seg_exc, RuntimeError) and "out of memory" in str(seg_exc).lower():
                                    raise
                                ctx.log(
                                    f"BS-RoFormer skipped segment {idx} due to error: {seg_exc}",
                                    stage=self.name,
                                    level="WARNING",
                                )
                            finally:
                                shutil.rmtree(seg_out_dir, ignore_errors=True)
                                padded_in.unlink(missing_ok=True)

                            rof_esc_done_set.add(idx)
                            since_rof_ckpt += 1
                            if since_rof_ckpt >= 25 or pos == len(remaining_bleed):
                                since_rof_ckpt = 0
                                write_json_atomic(
                                    rof_esc_ckpt_path,
                                    {
                                        "total": len(vad_segments),
                                        "done_indices": sorted(rof_esc_done_set),
                                        "roformer_vocal_rms": {str(k): v for k, v in roformer_vocal_rms.items()},
                                        "music_only_indices": sorted(music_only_indices),
                                        "escalated_chunks": {str(k): str(v) for k, v in escalated_roformer_chunks.items()},
                                    },
                                )

                            now = time.monotonic()
                            if pos == len(remaining_bleed) or (now - last_esc_log) >= 6.0:
                                last_esc_log = now
                                rate = pos / max(0.01, now - t_esc)
                                eta = (len(remaining_bleed) - pos) / rate if rate > 0 else None
                                total_done = len(rof_esc_done_set)
                                ctx.log(
                                    f"BS-RoFormer escalation: {total_done}/{len(bleed_indices)} flagged segments "
                                    f"(music-only gated: {len(music_only_indices)}) · ETA {format_eta(eta)}",
                                    stage=self.name,
                                )
                    del esc_audio
                except JobCancelledError:
                    raise
                except Exception as exc:
                    ctx.log(
                        f"Dynamic BS-RoFormer escalation unavailable/failed ({exc}); continuing with TIGER-DnR & Original ASR.",
                        stage=self.name,
                        level="WARNING",
                    )
                finally:
                    ctx.db.update_job(ctx.job_id, active_model=None)
                    shutil.rmtree(esc_tmp_dir, ignore_errors=True)

            # BS-RoFormer is now unloaded from VRAM — re-run Primary ASR ONLY on escalated vocal chunks
            rof_asr_ckpt_path = ctx.paths.stages_dir / "asr_roformer_asr_ckpt.json"
            if escalated_roformer_chunks:
                if rof_asr_ckpt_path.exists():
                    try:
                        rac = read_json(rof_asr_ckpt_path)
                        if rac.get("model") == primary_model and int(rac.get("total", -1)) == len(vad_segments):
                            for k_str, val in (rac.get("results") or {}).items():
                                roformer_results[int(k_str)] = val
                    except Exception:
                        pass
                esc_idxs = [i for i in sorted(escalated_roformer_chunks.keys()) if i not in roformer_results]
                if esc_idxs:
                    ctx.log(
                        f"Running Primary ASR '{primary_model}' on {len(esc_idxs)}/{len(escalated_roformer_chunks)} BS-RoFormer cleaned segment(s)...",
                        stage=self.name,
                    )
                    with ctx.model_manager.acquire(
                        primary_model,
                        stage_name=f"{self.name}:roformer_asr",
                        config={"precision": precision, "batch_size": asr_batch_size},
                    ) as asr_adapter:
                        ctx.db.update_job(ctx.job_id, active_model=asr_adapter.spec.display_name)
                        since_ra = 0
                        for b_start in range(0, len(esc_idxs), asr_batch_size):
                            ctx.check_cancelled()
                            batch_idxs = esc_idxs[b_start : b_start + asr_batch_size]
                            batch_paths = [str(escalated_roformer_chunks[i]) for i in batch_idxs]
                            batch_res = asr_adapter.transcribe_batch(
                                batch_paths,
                                language=language,
                                hotwords=hotwords or None,
                            )
                            for idx_val, res_obj in zip(batch_idxs, batch_res):
                                roformer_results[idx_val] = res_obj.to_dict()
                            since_ra += len(batch_idxs)
                            if since_ra >= 100 or (b_start + asr_batch_size) >= len(esc_idxs):
                                since_ra = 0
                                write_json_atomic(
                                    rof_asr_ckpt_path,
                                    {
                                        "model": primary_model,
                                        "total": len(vad_segments),
                                        "results": {str(k): v for k, v in roformer_results.items()},
                                    },
                                )
                    ctx.db.update_job(ctx.job_id, active_model=None)

            # Clear bleed_suspected on escalated segments where BS-RoFormer cleaned vocals
            # agree strongly with Original ASR (verified spoken dialogue, not BGM lyrics!)
            for idx_val, r_item in roformer_results.items():
                r_txt = (r_item.get("text") or "").strip()
                o_txt = (orig_results[idx_val].get("text") or "").strip()
                if r_txt and o_txt and compute_text_similarity(o_txt, r_txt) >= 0.80:
                    sim_old, _unc, _rsn, _bld, bratio = diff_meta[idx_val]
                    diff_meta[idx_val] = (sim_old, False, "roformer_verified_clean", False, bratio)

            # Exclude any newly music-only gated or verified-clean segments from Secondary ASR
            uncertain_indices = [
                i
                for i in uncertain_indices
                if i not in music_only_indices and diff_meta[i][1]
            ]

        # ------------------------------------------------------------------
        # Pass 2 (Optional): Secondary ASR (Fun-ASR-Nano) ONLY on uncertain segments
        # Primary ASR is ALREADY unloaded from VRAM!
        # ------------------------------------------------------------------
        sec_results: dict[int, dict[str, Any]] = {}
        sec_ckpt_path = ctx.paths.stages_dir / "asr_secondary_ckpt.json"
        if enable_secondary and uncertain_indices:
            if sec_ckpt_path.exists():
                try:
                    sc = read_json(sec_ckpt_path)
                    if sc.get("model") == secondary_model and int(sc.get("total", -1)) == len(vad_segments):
                        for k_str, val in (sc.get("results") or {}).items():
                            sec_results[int(k_str)] = val
                        if sec_results:
                            ctx.log(
                                f"Resumed Secondary ASR from checkpoint: {len(sec_results)}/{len(uncertain_indices)} segment(s) already done.",
                                stage=self.name,
                            )
                except Exception:
                    sec_results.clear()

            remaining_sec = [i for i in uncertain_indices if i not in sec_results]
            if remaining_sec:
                ctx.log(
                    f"Detected {len(uncertain_indices)} uncertain segment(s) ({len(remaining_sec)} remaining). "
                    f"Loading Secondary ASR '{secondary_model}' sequentially to verify...",
                    stage=self.name,
                )
                with ctx.model_manager.acquire(
                    secondary_model,
                    stage_name=f"{self.name}:secondary_verify",
                    config={"precision": precision},
                ) as sec_adapter:
                    ctx.db.update_job(ctx.job_id, active_model=sec_adapter.spec.display_name)
                    ctx.log(
                        f"Secondary ASR '{sec_adapter.spec.display_name}' loaded on GPU. Verifying {len(remaining_sec)} segment(s)...",
                        stage=self.name,
                    )
                    t_sec = time.monotonic()
                    last_sec_log = t_sec
                    total_sec = len(uncertain_indices)
                    since_sec_ckpt = 0
                    for pos, idx in enumerate(remaining_sec, start=1):
                        ctx.check_cancelled()
                        try:
                            res = sec_adapter.transcribe_chunk(
                                str(orig_chunks[idx]),
                                language=language,
                                hotwords=hotwords or None,
                            )
                            sec_results[idx] = res.to_dict()
                        except JobCancelledError:
                            raise
                        except Exception as sec_exc:
                            if isinstance(sec_exc, RuntimeError) and "out of memory" in str(sec_exc).lower():
                                raise
                            ctx.log(
                                f"Secondary ASR skipped segment {idx} due to error: {sec_exc}",
                                stage=self.name,
                                level="WARNING",
                            )
                            sec_results[idx] = {"text": "", "language": language, "emotion": None, "events": []}
                        since_sec_ckpt += 1
                        if since_sec_ckpt >= 50 or pos == len(remaining_sec):
                            since_sec_ckpt = 0
                            write_json_atomic(
                                sec_ckpt_path,
                                {
                                    "model": secondary_model,
                                    "total": len(vad_segments),
                                    "results": {str(k): v for k, v in sec_results.items()},
                                },
                            )
                        now = time.monotonic()
                        if pos == len(remaining_sec) or (now - last_sec_log) >= 6.0:
                            last_sec_log = now
                            rate = pos / max(0.01, now - t_sec)
                            eta = (len(remaining_sec) - pos) / rate if rate > 0 else None
                            total_done = total_sec - len(remaining_sec) + pos
                            pct = (total_done / max(1, total_sec)) * 100.0
                            ctx.log(
                                f"Secondary ASR verify: {total_done}/{total_sec} ({pct:.1f}%) · ETA {format_eta(eta)}",
                                stage=self.name,
                            )
                ctx.db.update_job(ctx.job_id, active_model=None)

        # Assemble immutable raw ASR record (filter out post-separation music-only, Gate 0.5 singing, & Laya BGM drops)
        # Preserve all Gate 0.5 hard-dropped segments in `dropped_singing_segments` for Stage 7 HITL review/restore.
        final_segments: list[dict[str, Any]] = []
        dropped_singing_segments: list[dict[str, Any]] = []
        for idx, seg in enumerate(vad_segments):
            if idx in singing_dropped_indices:
                sinfo = singing_scores.get(idx) or {}
                binfo = bleed_by_vad.get(int(seg["index"])) or {}
                dropped_singing_segments.append(
                    {
                        "vad_index": seg["index"],
                        "start_ms": seg["start_ms"],
                        "end_ms": seg["end_ms"],
                        "duration_ms": int(seg["end_ms"]) - int(seg["start_ms"]),
                        "p_singing": sinfo.get("p_singing"),
                        "p_speech": sinfo.get("p_speech"),
                        "singing_ratio": sinfo.get("singing_ratio"),
                        "raw_p_singing": sinfo.get("raw_p_singing"),
                        "raw_singing_ratio": sinfo.get("raw_singing_ratio"),
                        "vad_clean_speech_prob": binfo.get("vad_clean_speech_prob"),
                        "vad_source": seg.get("vad_source", "primary"),
                        "action": "hard_drop",
                        "reason": singing_drop_reasons.get(idx, "gate05_singing_hard_drop"),
                    }
                )
                continue
            if idx in music_only_indices or idx in laya_bgm_dropped_indices:
                continue

            o_res = orig_results[idx]
            s_res = sep_results_map.get(idx)
            r_res = roformer_results.get(idx)
            sec_res = sec_results.get(idx)
            sim, uncertain, reason, bleed_suspected, bleed_ratio = diff_meta[idx]
            binfo = bleed_by_vad.get(int(seg["index"])) or {}
            sinfo = singing_scores.get(idx) or {}
            sing_warn = bool(sinfo.get("singing_warning", False))
            if sing_warn:
                uncertain = True

            chosen_text, chosen_source = _select_best_candidate(
                o_res["text"],
                s_res["text"] if s_res else None,
                sec_res["text"] if sec_res else None,
                roformer_text=r_res["text"] if r_res else None,
                bleed_suspected=bleed_suspected,
            )
            if not chosen_text.strip():
                continue

            # If RoFormer lyric guard already kept the clean foreground `orig` line,
            # do not leave `bleed_suspected=True` where the translator might drop it as BGM!
            if chosen_source == "original_guarded_against_roformer_lyrics":
                bleed_suspected = False
                uncertain = True

            final_segments.append(
                {
                    "index": len(final_segments),
                    "vad_index": seg["index"],
                    "start_ms": seg["start_ms"],
                    "end_ms": seg["end_ms"],
                    "text": chosen_text.strip(),
                    "language": o_res.get("language") or language,
                    "emotion": o_res.get("emotion"),
                    "events": o_res.get("events") or [],
                    "selected_source": chosen_source,
                    "uncertain": uncertain,
                    "bleed_suspected": bleed_suspected,
                    "bleed_ratio": bleed_ratio,
                    "singing_warning": sing_warn,
                    "p_singing": sinfo.get("p_singing"),
                    "p_speech": sinfo.get("p_speech"),
                    "singing_ratio": sinfo.get("singing_ratio"),
                    "singing_text_tiebreaker": singing_tiebreakers.get(idx),
                    "roformer_vocal_rms": roformer_vocal_rms.get(idx),
                    "acoustic": {
                        "music_to_dialogue_rms": binfo.get("music_to_dialogue_rms", bleed_ratio),
                        "vad_clean_speech_prob": binfo.get("vad_clean_speech_prob"),
                        "spectral_flatness": binfo.get("spectral_flatness"),
                        "spectral_centroid": binfo.get("spectral_centroid"),
                        "acoustic_decision": binfo.get("acoustic_decision"),
                        "p_singing": sinfo.get("p_singing"),
                        "p_speech": sinfo.get("p_speech"),
                        "singing_ratio": sinfo.get("singing_ratio"),
                        "singing_action": sinfo.get("action"),
                    },
                    "laya_decision": laya_decisions.get(idx),
                    "uncertainty_reason": reason,
                    "orig_vs_sep_similarity": sim,
                    "candidates": {
                        "original": o_res["text"],
                        "separated": s_res["text"] if s_res else None,
                        "tiger": s_res["text"] if s_res else None,
                        "roformer": r_res["text"] if r_res else None,
                        "secondary": sec_res["text"] if sec_res else None,
                    },
                }
            )

        payload = {
            "immutable": True,
            "primary_model": primary_model,
            "secondary_model": secondary_model if sec_results else None,
            "compared_with_separated": bool(sep_results_map),
            "separation_strategy": sep_strategy if enable_sep else "none",
            "keep_lyrics": keep_lyrics,
            "singing_bleed_dropped": len(singing_dropped_indices),
            "singing_warning_count": len(singing_warning_indices),
            "singing_roformer_blocked_count": len(singing_roformer_blocked_indices),
            "laya_evaluated_count": len(laya_decisions),
            "laya_bgm_dropped_count": len(laya_bgm_dropped_indices),
            "heavy_leak_fastpath_count": len(heavy_leak_indices),
            "roformer_escalated_count": len(roformer_results),
            "filtered_music_only_count": len(music_only_indices),
            "source_language": language,
            "segment_count": len(final_segments),
            "uncertain_count": len(uncertain_indices),
            "bleed_suspected_count": len(bleed_indices),
            "dropped_singing_segments": dropped_singing_segments,
            "segments": final_segments,
        }
        write_json_atomic(ctx.paths.asr_raw_file, payload)

        # Clean up temporary ASR chunk WAVs to prevent disk bloat on 1-2h videos
        for p in (*orig_chunks, *sep_chunks, *full_roformer_chunks, *escalated_roformer_chunks.values()):
            p.unlink(missing_ok=True)

        ctx.log(
            f"ASR complete: {len(final_segments)} Chinese segment(s) saved to immutable asr_raw.json "
            f"(singing_dropped={len(singing_dropped_indices)}, singing_warn={len(singing_warning_indices)}, "
            f"heavy_leak={len(heavy_leak_indices)}, laya_triaged={len(laya_decisions)}, "
            f"laya_bgm_dropped={len(laya_bgm_dropped_indices)}, roformer_escalated={len(roformer_results)}, "
            f"music_only_filtered={len(music_only_indices)}, secondary_verified={len(sec_results)}).",
            stage=self.name,
        )
        return StageResult(
            status="completed",
            output_path=ctx.paths.asr_raw_file,
            model_used=primary_model,
            metrics={
                "segment_count": len(final_segments),
                "uncertain_count": len(uncertain_indices),
                "singing_bleed_dropped": len(singing_dropped_indices),
                "singing_warning_count": len(singing_warning_indices),
                "singing_roformer_blocked_count": len(singing_roformer_blocked_indices),
                "heavy_leak_fastpath_count": len(heavy_leak_indices),
                "laya_evaluated_count": len(laya_decisions),
                "laya_bgm_dropped_count": len(laya_bgm_dropped_indices),
                "bleed_suspected_count": len(bleed_indices),
                "roformer_escalated_count": len(roformer_results),
                "filtered_music_only_count": len(music_only_indices),
                "secondary_verified": len(sec_results),
                "compared_with_separated": bool(sep_results_map),
            },
        )
