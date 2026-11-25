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
    (or Secondary ASR if it strongly agrees with RoFormer / TIGER).
    """
    if bleed_suspected and roformer_text and normalize_zh_for_diff(roformer_text):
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
        full_roformer_path = (
            ctx.paths.separated_roformer_16k
            if ctx.paths.separated_roformer_16k.exists()
            else None
        )
        sep_strategy, _ = resolve_separation_strategy(ctx.config)
        enable_sep = bool(ctx.config.get("enable_source_separation", False))
        min_vocal_rms = float(ctx.config.get("min_vocal_rms", DEFAULT_MIN_VOCAL_RMS))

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
        orig_audio, orig_sr = sf.read(str(orig_audio_path), dtype="float32")
        if orig_audio.ndim > 1:
            orig_audio = orig_audio.mean(axis=1)

        orig_chunks: list[Path] = []
        for seg in vad_segments:
            p = ctx.paths.chunks_dir / f"orig_{seg['index']:04d}.wav"
            orig_chunks.append(slice_wav_chunk(orig_audio, orig_sr, seg["start_ms"], seg["end_ms"], p))
        del orig_audio

        sep_chunks: list[Path] = []
        if sep_audio_path is not None:
            sep_audio, sep_sr = sf.read(str(sep_audio_path), dtype="float32")
            if sep_audio.ndim > 1:
                sep_audio = sep_audio.mean(axis=1)
            for seg in vad_segments:
                p = ctx.paths.chunks_dir / f"sep_{seg['index']:04d}.wav"
                sep_chunks.append(slice_wav_chunk(sep_audio, sep_sr, seg["start_ms"], seg["end_ms"], p))
            del sep_audio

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
        # (In dynamic_cascade mode, skip running Qwen3-ASR on the polluted TIGER stem for these!)
        heavy_leak_indices: set[int] = set()
        if enable_sep and sep_strategy == "dynamic_cascade" and bleed_by_vad:
            for idx, seg in enumerate(vad_segments):
                binfo = bleed_by_vad.get(int(seg["index"])) or {}
                if binfo.get("acoustic_decision") == "heavy_leak":
                    heavy_leak_indices.add(idx)

        # ------------------------------------------------------------------
        # Pass 1: Primary ASR on original audio (+ TIGER-DnR & full RoFormer if available)
        # Uses GPU batching (batch_size=4) for ~3x faster inference on RTX 4070.
        # ------------------------------------------------------------------
        orig_results: list[dict[str, Any]] = []
        sep_results_map: dict[int, dict[str, Any]] = {}
        roformer_results: dict[int, dict[str, Any]] = {}
        asr_batch_size = max(1, min(8, int(ctx.config.get("asr_batch_size", 4))))

        ctx.log(
            f"Loading Primary ASR '{primary_model}' (precision={precision}, batch={asr_batch_size}) "
            f"for {len(vad_segments)} chunk(s)...",
            stage=self.name,
        )
        with ctx.model_manager.acquire(
            primary_model,
            stage_name=self.name,
            config={"precision": precision, "batch_size": asr_batch_size},
        ) as asr_adapter:
            ctx.db.update_job(ctx.job_id, active_model=asr_adapter.spec.display_name)
            ctx.log(
                f"Primary ASR '{asr_adapter.spec.display_name}' loaded on GPU. Transcribing {len(vad_segments)} chunk(s)...",
                stage=self.name,
            )
            t_orig = time.monotonic()
            last_orig_log = t_orig
            for b_start in range(0, len(orig_chunks), asr_batch_size):
                ctx.check_cancelled()
                batch_paths = [str(p) for p in orig_chunks[b_start : b_start + asr_batch_size]]
                batch_res = asr_adapter.transcribe_batch(
                    batch_paths,
                    language=language,
                    hotwords=hotwords or None,
                )
                orig_results.extend(r.to_dict() for r in batch_res)
                done = min(b_start + asr_batch_size, len(vad_segments))
                now = time.monotonic()
                if done == len(vad_segments) or (now - last_orig_log) >= 6.0 or done == asr_batch_size:
                    last_orig_log = now
                    elapsed = max(0.01, now - t_orig)
                    rate = done / elapsed
                    eta = (len(vad_segments) - done) / rate if rate > 0 else None
                    pct = (done / max(1, len(vad_segments))) * 100.0
                    ctx.log(
                        f"Primary ASR (original): {done}/{len(vad_segments)} chunks ({pct:.1f}%) · "
                        f"{rate:.1f} ch/s · ETA {format_eta(eta)}",
                        stage=self.name,
                    )

            if sep_chunks:
                sep_target_indices = [i for i in range(len(sep_chunks)) if i not in heavy_leak_indices]
                if sep_target_indices:
                    ctx.log(
                        f"Running Primary ASR '{primary_model}' on {len(sep_target_indices)}/{len(sep_chunks)} "
                        f"separated dialogue chunk(s) (skipped {len(heavy_leak_indices)} deterministic heavy-leak -> BS-RoFormer)...",
                        stage=self.name,
                    )
                    t_sep = time.monotonic()
                    last_sep_log = t_sep
                    for b_start in range(0, len(sep_target_indices), asr_batch_size):
                        ctx.check_cancelled()
                        batch_idxs = sep_target_indices[b_start : b_start + asr_batch_size]
                        batch_paths = [str(sep_chunks[i]) for i in batch_idxs]
                        batch_res = asr_adapter.transcribe_batch(
                            batch_paths,
                            language=language,
                            hotwords=hotwords or None,
                        )
                        for idx_val, res_obj in zip(batch_idxs, batch_res):
                            sep_results_map[idx_val] = res_obj.to_dict()
                        done = min(b_start + asr_batch_size, len(sep_target_indices))
                        now = time.monotonic()
                        if done == len(sep_target_indices) or (now - last_sep_log) >= 6.0 or done == asr_batch_size:
                            last_sep_log = now
                            elapsed = max(0.01, now - t_sep)
                            rate = done / elapsed
                            eta = (len(sep_target_indices) - done) / rate if rate > 0 else None
                            pct = (done / max(1, len(sep_target_indices))) * 100.0
                            ctx.log(
                                f"Primary ASR (separated A/B): {done}/{len(sep_target_indices)} chunks ({pct:.1f}%) · "
                                f"{rate:.1f} ch/s · ETA {format_eta(eta)}",
                                stage=self.name,
                            )

            if full_roformer_chunks:
                active_rof_indices = [i for i in range(len(full_roformer_chunks)) if i not in music_only_indices]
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
        uncertain_indices: list[int] = []
        bleed_indices: list[int] = []
        laya_trigger_indices: list[int] = []
        diff_meta: list[tuple[float | None, bool, str | None, bool, float | None]] = []
        for idx, seg in enumerate(vad_segments):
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

            asr_disagrees = sim is not None and sim < diff_threshold
            if is_heavy_leak:
                bleed_suspected = True
                bleed_indices.append(idx)
                uncertain = True
                reason = reason or f"heavy_leak_acoustic(rms={bleed_ratio})"
            elif (acoustic_ambiguous or asr_disagrees) and idx not in music_only_indices:
                # Candidate for Stage 2 Laya-Multilingual batched decision layer
                laya_trigger_indices.append(idx)
                bleed_suspected = bool(rms_bleed or asr_disagrees)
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
                prev_txt = orig_results[idx - 1]["text"] if idx > 0 else ""
                next_txt = orig_results[idx + 1]["text"] if idx + 1 < len(orig_results) else ""
                s_item = sep_results_map.get(idx)
                laya_states.append(
                    build_laya_segment_state(
                        music_to_dialogue_rms=binfo.get("music_to_dialogue_rms", binfo.get("bleed_ratio")),
                        vad_clean_speech_prob=binfo.get("vad_clean_speech_prob"),
                        spectral_flatness=binfo.get("spectral_flatness"),
                        spectral_centroid=binfo.get("spectral_centroid"),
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
                    # Never let text-only Laya hard-drop a segment where Silero VAD confirms
                    # clear human speech (>= 0.50) on the separated dialogue stem!
                    low_speech_prob = vad_speech_prob is None or float(vad_speech_prob) < 0.50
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

        # Ensure deterministic order and remove any Laya-dropped BGM segments from escalation/secondary
        bleed_indices = sorted({i for i in bleed_indices if i not in laya_bgm_dropped_indices and i not in music_only_indices})
        uncertain_indices = sorted({i for i in uncertain_indices if i not in laya_bgm_dropped_indices and i not in music_only_indices})

        # ------------------------------------------------------------------
        # Pass 1.5 (Dynamic Cascade): Escalate ONLY bleed_suspected segments to BS-RoFormer
        # Primary ASR is ALREADY unloaded from VRAM!
        # ------------------------------------------------------------------
        escalated_roformer_chunks: dict[int, Path] = {}
        if enable_sep and sep_strategy == "dynamic_cascade" and bleed_indices and not full_roformer_chunks:
            ctx.log(
                f"Dynamic Cascade: escalating {len(bleed_indices)}/{len(vad_segments)} bleed-suspected segment(s) "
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
                    for pos, idx in enumerate(bleed_indices, start=1):
                        ctx.check_cancelled()
                        seg = vad_segments[idx]
                        seg_s = int(seg["start_ms"])
                        seg_e = int(seg["end_ms"])
                        pad_s = max(0, seg_s - ROFORMER_CONTEXT_PAD_MS)
                        pad_e = min(total_esc_ms, seg_e + ROFORMER_CONTEXT_PAD_MS)

                        padded_in = esc_tmp_dir / f"pad_in_{idx:04d}.wav"
                        slice_wav_chunk(esc_audio, esc_sr, pad_s, pad_e, padded_in)
                        seg_out_dir = esc_tmp_dir / f"seg_{idx:04d}"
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
                            # Trim off 1.5s context padding back to exact VAD segment span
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
                        shutil.rmtree(seg_out_dir, ignore_errors=True)
                        padded_in.unlink(missing_ok=True)

                        now = time.monotonic()
                        if pos == len(bleed_indices) or (now - last_esc_log) >= 6.0:
                            last_esc_log = now
                            rate = pos / max(0.01, now - t_esc)
                            eta = (len(bleed_indices) - pos) / rate if rate > 0 else None
                            ctx.log(
                                f"BS-RoFormer escalation: {pos}/{len(bleed_indices)} flagged segments "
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
            if escalated_roformer_chunks:
                esc_idxs = sorted(escalated_roformer_chunks.keys())
                ctx.log(
                    f"Running Primary ASR '{primary_model}' on {len(esc_idxs)} BS-RoFormer cleaned segment(s)...",
                    stage=self.name,
                )
                with ctx.model_manager.acquire(
                    primary_model,
                    stage_name=f"{self.name}:roformer_asr",
                    config={"precision": precision, "batch_size": asr_batch_size},
                ) as asr_adapter:
                    ctx.db.update_job(ctx.job_id, active_model=asr_adapter.spec.display_name)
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
        if enable_secondary and uncertain_indices:
            ctx.log(
                f"Detected {len(uncertain_indices)} uncertain segment(s). "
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
                    f"Secondary ASR '{sec_adapter.spec.display_name}' loaded on GPU. Verifying {len(uncertain_indices)} segment(s)...",
                    stage=self.name,
                )
                t_sec = time.monotonic()
                last_sec_log = t_sec
                total_sec = len(uncertain_indices)
                for pos, idx in enumerate(uncertain_indices, start=1):
                    ctx.check_cancelled()
                    res = sec_adapter.transcribe_chunk(
                        str(orig_chunks[idx]),
                        language=language,
                        hotwords=hotwords or None,
                    )
                    sec_results[idx] = res.to_dict()
                    now = time.monotonic()
                    if pos == total_sec or (now - last_sec_log) >= 6.0:
                        last_sec_log = now
                        rate = pos / max(0.01, now - t_sec)
                        eta = (total_sec - pos) / rate if rate > 0 else None
                        pct = (pos / max(1, total_sec)) * 100.0
                        ctx.log(
                            f"Secondary ASR verify: {pos}/{total_sec} ({pct:.1f}%) · ETA {format_eta(eta)}",
                            stage=self.name,
                        )
            ctx.db.update_job(ctx.job_id, active_model=None)

        # Assemble immutable raw ASR record (filter out post-separation music-only & Laya BGM drops)
        final_segments: list[dict[str, Any]] = []
        for idx, seg in enumerate(vad_segments):
            if idx in music_only_indices or idx in laya_bgm_dropped_indices:
                continue

            o_res = orig_results[idx]
            s_res = sep_results_map.get(idx)
            r_res = roformer_results.get(idx)
            sec_res = sec_results.get(idx)
            sim, uncertain, reason, bleed_suspected, bleed_ratio = diff_meta[idx]
            binfo = bleed_by_vad.get(int(seg["index"])) or {}

            chosen_text, chosen_source = _select_best_candidate(
                o_res["text"],
                s_res["text"] if s_res else None,
                sec_res["text"] if sec_res else None,
                roformer_text=r_res["text"] if r_res else None,
                bleed_suspected=bleed_suspected,
            )
            if not chosen_text.strip():
                continue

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
                    "roformer_vocal_rms": roformer_vocal_rms.get(idx),
                    "acoustic": {
                        "music_to_dialogue_rms": binfo.get("music_to_dialogue_rms", bleed_ratio),
                        "vad_clean_speech_prob": binfo.get("vad_clean_speech_prob"),
                        "spectral_flatness": binfo.get("spectral_flatness"),
                        "spectral_centroid": binfo.get("spectral_centroid"),
                        "acoustic_decision": binfo.get("acoustic_decision"),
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
            "laya_evaluated_count": len(laya_decisions),
            "laya_bgm_dropped_count": len(laya_bgm_dropped_indices),
            "heavy_leak_fastpath_count": len(heavy_leak_indices),
            "roformer_escalated_count": len(roformer_results),
            "filtered_music_only_count": len(music_only_indices),
            "source_language": language,
            "segment_count": len(final_segments),
            "uncertain_count": len(uncertain_indices),
            "bleed_suspected_count": len(bleed_indices),
            "segments": final_segments,
        }
        write_json_atomic(ctx.paths.asr_raw_file, payload)

        # Clean up temporary ASR chunk WAVs to prevent disk bloat on 1-2h videos
        for p in (*orig_chunks, *sep_chunks, *full_roformer_chunks, *escalated_roformer_chunks.values()):
            p.unlink(missing_ok=True)

        ctx.log(
            f"ASR complete: {len(final_segments)} Chinese segment(s) saved to immutable asr_raw.json "
            f"(heavy_leak={len(heavy_leak_indices)}, laya_triaged={len(laya_decisions)}, "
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
