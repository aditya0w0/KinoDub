"""Stage 6: Optional Speaker Diarization (Nemotron-3-Diarization ONNX) + ASR Synchronization."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import soundfile as sf

from app.adapters.base import DiarizationResult, DiarizationTurn, OverlapInterval
from app.core.exceptions import JobCancelledError
from app.pipeline.base import PipelineStage, StageContext, StageResult, read_json, write_json_atomic
from app.pipeline.stages.source_separation import compute_audio_rms

logger = logging.getLogger(__name__)

MIN_NONTRIVIAL_SUBSPAN_MS = 250
MINORITY_OVERLAP_RATIO = 0.20

_STRONG_PUNCT_CHARS = frozenset("。！？!?；;\n")
_CLAUSE_PUNCT_CHARS = frozenset("，、：,:—…")
_SPACE_CHARS = frozenset(" \t")


def _coerce_turn(item: DiarizationTurn | dict[str, Any]) -> DiarizationTurn:
    if isinstance(item, DiarizationTurn):
        return item
    return DiarizationTurn(
        speaker_id=str(item["speaker_id"]),
        start_ms=int(item["start_ms"]),
        end_ms=int(item["end_ms"]),
        confidence=float(item.get("confidence", 1.0)),
        is_overlap=bool(item.get("is_overlap", False)),
        overlap_speakers=list(item.get("overlap_speakers") or []),
    )


def _coerce_overlap(item: OverlapInterval | dict[str, Any]) -> OverlapInterval:
    if isinstance(item, OverlapInterval):
        return item
    return OverlapInterval(
        start_ms=int(item["start_ms"]),
        end_ms=int(item["end_ms"]),
        speakers=list(item.get("speakers") or []),
        confidence=float(item.get("confidence", 1.0)),
    )


def _merged_duration_ms(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ordered = sorted(intervals)
    total = 0
    cur_s, cur_e = ordered[0]
    for s, e in ordered[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += max(0, cur_e - cur_s)
            cur_s, cur_e = s, e
    total += max(0, cur_e - cur_s)
    return total


def split_text_at_boundaries(text: str, durations: list[int]) -> list[str]:
    """
    Split `text` across `len(durations)` sub-spans while guaranteeing ZERO missing/duplicated
    characters (`"".join(result) == text`). Prefers Chinese sentence/clause punctuation nearest
    to each proportional split index when available.
    """
    k = len(durations)
    if k <= 1 or len(text) < k:
        return [text]

    total_dur = sum(max(1, d) for d in durations)
    n_chars = len(text)
    search_radius = max(3, int(round(n_chars * 0.25)))

    cuts: list[int] = [0]
    cum_dur = 0
    for j in range(1, k):
        cum_dur += max(1, durations[j - 1])
        prev_cut = cuts[-1]
        min_cut = prev_cut + 1
        max_cut = n_chars - (k - j)
        target = int(round((cum_dur / total_dur) * n_chars))
        target = max(min_cut, min(max_cut, target))

        best_cut: int | None = None
        best_rank: tuple[int, int, int] | None = None
        lo = max(min_cut, target - search_radius)
        hi = min(max_cut, target + search_radius)

        # Look for punctuation at p = cut - 1 so punctuation stays at the end of the preceding clause
        for cand in range(lo, hi + 1):
            ch = text[cand - 1]
            if ch in _STRONG_PUNCT_CHARS:
                prio = 0
            elif ch in _CLAUSE_PUNCT_CHARS:
                prio = 1
            elif ch in _SPACE_CHARS:
                prio = 2
            else:
                continue
            adj_cut = cand
            while adj_cut < max_cut and text[adj_cut] in _SPACE_CHARS:
                adj_cut += 1
            dist = abs(adj_cut - target)
            rank = (dist, prio, adj_cut)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_cut = adj_cut

        cuts.append(best_cut if best_cut is not None else target)

    cuts.append(n_chars)
    parts = [text[cuts[i] : cuts[i + 1]] for i in range(k)]
    return parts


def _build_speaker_timeline(
    seg_start: int,
    seg_end: int,
    clipped_turns: list[tuple[int, int, str, float]],
    spk_total_ms: dict[str, int],
    min_subspan_ms: int,
) -> list[dict[str, Any]]:
    """
    Partition `[seg_start, seg_end)` into contiguous speaker sub-spans, absorbing any short
    sub-span `< min_subspan_ms` into its neighbor.
    """
    points = sorted({seg_start, seg_end, *(s for s, _, _, _ in clipped_turns), *(e for _, e, _, _ in clipped_turns)})
    raw_cells: list[dict[str, Any]] = []

    for a, b in zip(points[:-1], points[1:]):
        if b <= a:
            continue
        active: dict[str, float] = {}
        for ts, te, spk, conf in clipped_turns:
            if ts <= a and te >= b:
                if spk not in active or conf > active[spk]:
                    active[spk] = conf
        if active:
            owner = max(active.keys(), key=lambda s: (active[s], spk_total_ms.get(s, 0), s))
            raw_cells.append(
                {
                    "start_ms": a,
                    "end_ms": b,
                    "speaker": owner,
                    "confidence": active[owner],
                    "co_speakers": {s for s in active if s != owner},
                }
            )
        else:
            raw_cells.append(
                {
                    "start_ms": a,
                    "end_ms": b,
                    "speaker": None,
                    "confidence": 0.0,
                    "co_speakers": set(),
                }
            )

    # Fill internal silence gaps inside the ASR segment so timestamps remain contiguous
    expanded_cells: list[dict[str, Any]] = []
    for idx, cell in enumerate(raw_cells):
        if cell["speaker"] is not None:
            expanded_cells.append(cell)
            continue
        prev_cell = next((raw_cells[j] for j in range(idx - 1, -1, -1) if raw_cells[j]["speaker"] is not None), None)
        next_cell = next((raw_cells[j] for j in range(idx + 1, len(raw_cells)) if raw_cells[j]["speaker"] is not None), None)
        if prev_cell is not None and next_cell is not None and prev_cell["speaker"] != next_cell["speaker"]:
            mid = (cell["start_ms"] + cell["end_ms"]) // 2
            if cell["start_ms"] < mid < cell["end_ms"]:
                expanded_cells.append(
                    {
                        "start_ms": cell["start_ms"],
                        "end_ms": mid,
                        "speaker": prev_cell["speaker"],
                        "confidence": prev_cell["confidence"],
                        "co_speakers": set(),
                    }
                )
                expanded_cells.append(
                    {
                        "start_ms": mid,
                        "end_ms": cell["end_ms"],
                        "speaker": next_cell["speaker"],
                        "confidence": next_cell["confidence"],
                        "co_speakers": set(),
                    }
                )
                continue
        expanded_cells.append(cell)
    raw_cells = expanded_cells

    # Assign any remaining unowned gap cells to nearest speaker neighbor
    changed = True
    while changed:
        changed = False
        for idx, cell in enumerate(raw_cells):
            if cell["speaker"] is not None:
                continue
            if idx > 0 and raw_cells[idx - 1]["speaker"] is not None:
                cell["speaker"] = raw_cells[idx - 1]["speaker"]
                cell["confidence"] = raw_cells[idx - 1]["confidence"]
                changed = True
            elif idx + 1 < len(raw_cells) and raw_cells[idx + 1]["speaker"] is not None:
                cell["speaker"] = raw_cells[idx + 1]["speaker"]
                cell["confidence"] = raw_cells[idx + 1]["confidence"]
                changed = True

    def _merge_adjacent(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
        merged: list[dict[str, Any]] = []
        for c in cells:
            if c["end_ms"] <= c["start_ms"]:
                continue
            dur = c["end_ms"] - c["start_ms"]
            if merged and merged[-1]["speaker"] == c["speaker"]:
                prev_m = merged[-1]
                prev_dur = prev_m["end_ms"] - prev_m["start_ms"]
                tot = prev_dur + dur
                prev_m["confidence"] = ((prev_m["confidence"] * prev_dur) + (c["confidence"] * dur)) / max(1, tot)
                prev_m["end_ms"] = c["end_ms"]
                prev_m["co_speakers"] |= c["co_speakers"]
            else:
                merged.append(
                    {
                        "start_ms": c["start_ms"],
                        "end_ms": c["end_ms"],
                        "speaker": c["speaker"],
                        "confidence": c["confidence"],
                        "co_speakers": set(c["co_speakers"]),
                    }
                )
        return merged

    spans = _merge_adjacent(raw_cells)

    # Absorb any sub-span shorter than `min_subspan_ms` into its longer adjacent neighbor
    while len(spans) > 1:
        short_idx = next(
            (i for i, sp in enumerate(spans) if (sp["end_ms"] - sp["start_ms"]) < min_subspan_ms),
            None,
        )
        if short_idx is None:
            break
        cur = spans[short_idx]
        if short_idx == 0:
            target_idx = 1
        elif short_idx == len(spans) - 1:
            target_idx = short_idx - 1
        else:
            left_dur = spans[short_idx - 1]["end_ms"] - spans[short_idx - 1]["start_ms"]
            right_dur = spans[short_idx + 1]["end_ms"] - spans[short_idx + 1]["start_ms"]
            target_idx = short_idx - 1 if left_dur >= right_dur else short_idx + 1

        target = spans[target_idx]
        if cur["speaker"] and cur["speaker"] != target["speaker"]:
            target["co_speakers"].add(cur["speaker"])
        target["co_speakers"] |= {s for s in cur["co_speakers"] if s != target["speaker"]}
        target["start_ms"] = min(target["start_ms"], cur["start_ms"])
        target["end_ms"] = max(target["end_ms"], cur["end_ms"])
        del spans[short_idx]
        spans = _merge_adjacent(spans)

    return spans


def synchronize_asr_with_diarization(
    segments: list[dict[str, Any]],
    turns: list[DiarizationTurn | dict[str, Any]],
    overlaps: list[OverlapInterval | dict[str, Any]] | None = None,
    *,
    min_subspan_ms: int = MIN_NONTRIVIAL_SUBSPAN_MS,
    minority_ratio_threshold: float = MINORITY_OVERLAP_RATIO,
) -> list[dict[str, Any]]:
    """
    Synchronize immutable ASR segments with diarization turns & overlaps without discarding
    any ASR segment or losing/duplicating characters when splitting multi-speaker segments.
    """
    turn_objs = [_coerce_turn(t) for t in turns]
    overlap_objs = [_coerce_overlap(o) for o in (overlaps or [])]
    out_segments: list[dict[str, Any]] = []

    for pos, seg in enumerate(segments):
        seg_start = int(seg["start_ms"])
        seg_end = int(seg["end_ms"])
        if seg_end <= seg_start:
            seg_end = seg_start + 1
        seg_dur = seg_end - seg_start
        orig_index = seg.get("index", pos)
        text = str(seg.get("text", ""))

        clipped: list[tuple[int, int, str, float]] = []
        for t in turn_objs:
            ov_s = max(seg_start, t.start_ms)
            ov_e = min(seg_end, t.end_ms)
            if ov_e > ov_s:
                clipped.append((ov_s, ov_e, t.speaker_id, t.confidence))

        if not clipped:
            out_segments.append(
                {
                    **seg,
                    "index": len(out_segments),
                    "start_ms": seg_start,
                    "end_ms": seg_end,
                    "orig_asr_index": orig_index,
                    "orig_start_ms": seg_start,
                    "orig_end_ms": seg_end,
                    "speaker": None,
                    "speaker_confidence": 0.0,
                    "uncertain": True,
                    "is_overlap": False,
                    "overlap_speakers": [],
                }
            )
            continue

        by_speaker_ivs: dict[str, list[tuple[int, int]]] = {}
        by_speaker_confs: dict[str, list[tuple[int, float]]] = {}
        for ov_s, ov_e, spk, conf in clipped:
            by_speaker_ivs.setdefault(spk, []).append((ov_s, ov_e))
            by_speaker_confs.setdefault(spk, []).append((ov_e - ov_s, conf))

        spk_total_ms = {spk: _merged_duration_ms(ivs) for spk, ivs in by_speaker_ivs.items()}
        spk_avg_conf = {
            spk: sum(dur * c for dur, c in pairs) / max(1, sum(dur for dur, _ in pairs))
            for spk, pairs in by_speaker_confs.items()
        }

        ranked_spks = sorted(spk_total_ms.keys(), key=lambda s: (-spk_total_ms[s], -spk_avg_conf[s], s))
        dom_spk = ranked_spks[0]

        nontrivial_spks = [
            s
            for s in ranked_spks
            if spk_total_ms[s] >= min_subspan_ms or (spk_total_ms[s] / seg_dur) >= minority_ratio_threshold
        ]
        # Only attempt multi-speaker splitting if >= 2 speakers have >= min_subspan_ms speech
        splittable_spks = [s for s in ranked_spks if spk_total_ms[s] >= min_subspan_ms]

        sub_spans: list[dict[str, Any]] = []
        if len(splittable_spks) >= 2 and len(text) >= 2:
            sub_spans = _build_speaker_timeline(
                seg_start,
                seg_end,
                clipped,
                spk_total_ms,
                min_subspan_ms=min_subspan_ms,
            )

        if len(sub_spans) >= 2 and len(text) >= len(sub_spans):
            durations = [sp["end_ms"] - sp["start_ms"] for sp in sub_spans]
            text_parts = split_text_at_boundaries(text, durations)
            if len(text_parts) == len(sub_spans) and all(p != "" for p in text_parts):
                for sp, part_text in zip(sub_spans, text_parts):
                    sp_s = int(sp["start_ms"])
                    sp_e = int(sp["end_ms"])
                    sp_spk = sp["speaker"] or dom_spk
                    co_spks = {s for s in sp["co_speakers"] if s != sp_spk}
                    for ov in overlap_objs:
                        if min(sp_e, ov.end_ms) > max(sp_s, ov.start_ms):
                            co_spks.update(s for s in ov.speakers if s != sp_spk)
                    out_segments.append(
                        {
                            **seg,
                            "index": len(out_segments),
                            "start_ms": sp_s,
                            "end_ms": sp_e,
                            "text": part_text,
                            "orig_asr_index": orig_index,
                            "orig_start_ms": seg_start,
                            "orig_end_ms": seg_end,
                            "speaker": sp_spk,
                            "speaker_confidence": round(float(sp["confidence"]), 4),
                            "is_overlap": bool(co_spks),
                            "overlap_speakers": sorted(co_spks),
                        }
                    )
                continue

        # Single dominant speaker (or minority overlap < 250ms & < 20%, or simultaneous overlap)
        other_spks: set[str] = {s for s in ranked_spks if s != dom_spk}
        for ov in overlap_objs:
            if min(seg_end, ov.end_ms) > max(seg_start, ov.start_ms):
                other_spks.update(s for s in ov.speakers if s != dom_spk)
        for t in turn_objs:
            if t.speaker_id == dom_spk and t.is_overlap and min(seg_end, t.end_ms) > max(seg_start, t.start_ms):
                other_spks.update(s for s in t.overlap_speakers if s != dom_spk)

        out_segments.append(
            {
                **seg,
                "index": len(out_segments),
                "start_ms": seg_start,
                "end_ms": seg_end,
                "orig_asr_index": orig_index,
                "orig_start_ms": seg_start,
                "orig_end_ms": seg_end,
                "speaker": dom_spk,
                "speaker_confidence": round(float(spk_avg_conf[dom_spk]), 4),
                "is_overlap": bool(other_spks),
                "overlap_speakers": sorted(other_spks),
            }
        )

    return out_segments


def compute_speaker_stats(turns: list[DiarizationTurn]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for t in turns:
        entry = stats.setdefault(
            t.speaker_id,
            {
                "turn_count": 0,
                "total_duration_ms": 0,
                "confidence_sum": 0.0,
                "overlap_turn_count": 0,
            },
        )
        dur = max(0, t.end_ms - t.start_ms)
        entry["turn_count"] += 1
        entry["total_duration_ms"] += dur
        entry["confidence_sum"] += t.confidence * dur
        if t.is_overlap:
            entry["overlap_turn_count"] += 1

    out: dict[str, dict[str, Any]] = {}
    for spk, entry in sorted(stats.items()):
        tot_dur = entry["total_duration_ms"]
        out[spk] = {
            "turn_count": entry["turn_count"],
            "total_duration_ms": tot_dur,
            "avg_confidence": round(entry["confidence_sum"] / max(1, tot_dur), 4),
            "overlap_turn_count": entry["overlap_turn_count"],
        }
    return out


def _compute_wav_rms(path: Path) -> float | None:
    if not path.exists():
        return None
    samples, _ = sf.read(str(path), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    return round(compute_audio_rms(samples), 6)


class DiarizationStage(PipelineStage):
    """
    Independent optional speaker diarization stage powered by NVIDIA Nemotron-3-Diarization ONNX.
    Never modifies immutable `asr_raw.json`; writes `diarization.json` and `asr_diarized.json`.
    """

    name = "diarization"

    def should_skip(self, ctx: StageContext) -> bool:
        return not bool(ctx.config.get("enable_diarization", False))

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()

        use_separated = ctx.paths.separated_dialogue_16k.exists()
        diar_audio_path = ctx.paths.separated_dialogue_16k if use_separated else ctx.paths.original_audio_16k
        audio_source = "separated_dialogue" if use_separated else "original_audio"
        original_audio_path = ctx.paths.original_audio_16k

        primary_rms: float | None = None
        original_rms: float | None = None
        try:
            primary_rms = _compute_wav_rms(diar_audio_path)
            original_rms = (
                primary_rms
                if diar_audio_path == original_audio_path
                else _compute_wav_rms(original_audio_path)
            )
        except Exception as rms_exc:
            logger.debug("RMS telemetry calculation skipped: %s", rms_exc)

        rms_comparison = {
            "primary_rms": primary_rms,
            "original_rms": original_rms,
            "rms_ratio": (
                round(primary_rms / max(1e-9, original_rms), 4)
                if primary_rms is not None and original_rms is not None
                else None
            ),
        }

        diar_model_key = str(ctx.config.get("diarization_model") or ctx.settings.default_diarization_model)
        max_speakers = int(ctx.config.get("diarization_max_speakers", 8))
        min_speech_ms = int(ctx.config.get("diarization_min_speech_ms", 100))
        diar_cfg: dict[str, Any] = {
            "models_dir": str(ctx.settings.resolved_models_dir()),
            "threshold": float(ctx.config.get("diarization_threshold", 0.5)),
            "merge_gap_ms": int(ctx.config.get("diarization_merge_gap_ms", 150)),
        }
        if ctx.config.get("diarization_model_filename"):
            diar_cfg["model_filename"] = str(ctx.config["diarization_model_filename"])
        if ctx.config.get("diarization_local_dir"):
            diar_cfg["local_dir"] = str(ctx.config["diarization_local_dir"])

        ctx.log(
            f"Running speaker diarization '{diar_model_key}' on {audio_source} ({diar_audio_path.name})...",
            stage=self.name,
        )

        try:
            if not diar_audio_path.exists():
                raise FileNotFoundError(f"Diarization audio file not found: {diar_audio_path}")

            with ctx.model_manager.acquire(
                diar_model_key,
                stage_name=self.name,
                config=diar_cfg,
            ) as adapter:
                ctx.db.update_job(ctx.job_id, active_model=adapter.spec.display_name)
                try:
                    diar_result: DiarizationResult = adapter.diarize(
                        diar_audio_path,
                        max_speakers=max_speakers,
                        min_speech_ms=min_speech_ms,
                    )
                finally:
                    ctx.db.update_job(ctx.job_id, active_model=None)

            ctx.check_cancelled()

            synchronized_segments: list[dict[str, Any]] = []
            asr_source_language = str(ctx.config.get("source_language", "zh"))
            if ctx.paths.asr_raw_file.exists():
                asr_raw = read_json(ctx.paths.asr_raw_file)
                asr_source_language = str(asr_raw.get("source_language", asr_source_language))
                raw_segments: list[dict[str, Any]] = asr_raw.get("segments", [])
                synchronized_segments = synchronize_asr_with_diarization(
                    raw_segments,
                    diar_result.turns,
                    diar_result.overlaps,
                )

            # Optional Phase 2 hook: extract clean speaker references & match against Persistent Character Registry
            character_matching: dict[str, Any] | None = None
            if synchronized_segments and bool(ctx.config.get("enable_character_registry", False)):
                emb_key = str(ctx.config.get("speaker_embedding_model") or ctx.settings.default_speaker_embedding_model)
                try:
                    from app.pipeline.character_registry import CharacterRegistryService

                    with ctx.model_manager.acquire(
                        emb_key,
                        stage_name=f"{self.name}:character_registry",
                        config=ctx.config.get("speaker_embedding_config"),
                    ) as emb_adapter:
                        ctx.db.update_job(ctx.job_id, active_model=emb_adapter.spec.display_name)
                        try:
                            registry_svc = CharacterRegistryService(
                                db=ctx.db,
                                embedding_adapter=emb_adapter,
                                characters_dir=ctx.settings.resolved_characters_dir(),
                            )
                            sep_dialogue_ref = (
                                ctx.paths.tiger_dialogue_44k
                                if ctx.paths.tiger_dialogue_44k.exists()
                                else (ctx.paths.separated_dialogue_16k if ctx.paths.separated_dialogue_16k.exists() else None)
                            )
                            sep_music_ref = (
                                ctx.paths.tiger_music_44k
                                if ctx.paths.tiger_music_44k.exists()
                                else (ctx.paths.separated_music_16k if ctx.paths.separated_music_16k.exists() else None)
                            )
                            character_matching = registry_svc.process_episode_speakers(
                                ctx.job_id,
                                segments=synchronized_segments,
                                original_audio_path=ctx.paths.original_audio_16k,
                                original_44k_path=ctx.paths.original_audio_44k if ctx.paths.original_audio_44k.exists() else None,
                                separated_dialogue_path=sep_dialogue_ref,
                                separated_music_path=sep_music_ref,
                                episode_refs_dir=ctx.paths.audio_dir / "speaker_refs",
                                update_segments=False,
                            )
                        finally:
                            ctx.db.update_job(ctx.job_id, active_model=None)

                    spk_char_map = {
                        str(sp["speaker_id"]): sp
                        for sp in (character_matching or {}).get("speakers", [])
                    }
                    char_name_map = {c["id"]: c["display_name"] for c in ctx.db.list_characters()}
                    for seg in synchronized_segments:
                        spk = str(seg.get("speaker") or "")
                        sp_info = spk_char_map.get(spk)
                        if sp_info and sp_info.get("character_id"):
                            seg["character_id"] = sp_info["character_id"]
                            seg["character_name"] = char_name_map.get(sp_info["character_id"])
                except JobCancelledError:
                    raise
                except Exception as char_exc:
                    if isinstance(char_exc.__cause__, JobCancelledError):
                        raise char_exc.__cause__
                    ctx.log(
                        f"Optional character registry matching skipped ({char_exc}).",
                        stage=self.name,
                        level="WARNING",
                    )

            # Optional Phase 3 hook: 3-source Emotion & Delivery analysis (never text-only)
            emotion_summary: dict[str, Any] | None = None
            if synchronized_segments and bool(ctx.config.get("enable_emotion_analysis", False)):
                emo_key = str(ctx.config.get("emotion_model") or ctx.settings.default_emotion_model)
                try:
                    with ctx.model_manager.acquire(
                        emo_key,
                        stage_name=f"{self.name}:emotion",
                        config=ctx.config.get("emotion_config"),
                    ) as emo_adapter:
                        emo_results = emo_adapter.analyze_segments(
                            synchronized_segments,
                            diar_audio_path if diar_audio_path.exists() else ctx.paths.original_audio_16k,
                        )
                    emo_rows = []
                    for seg, emo_res in zip(synchronized_segments, emo_results):
                        emo_dict = emo_res.to_dict()
                        seg["emotion"] = emo_dict["emotion"]
                        seg["emotion_meta"] = emo_dict
                        emo_rows.append({"index": seg["index"], **emo_dict})
                    write_json_atomic(
                        ctx.paths.emotion_file,
                        {"model_used": emo_key, "segments": emo_rows},
                    )
                    emotion_summary = {"model_used": emo_key, "count": len(emo_rows)}
                except JobCancelledError:
                    raise
                except Exception as emo_exc:
                    if isinstance(emo_exc.__cause__, JobCancelledError):
                        raise emo_exc.__cause__
                    ctx.log(
                        f"Optional emotion analysis skipped ({emo_exc}).",
                        stage=self.name,
                        level="WARNING",
                    )

            if ctx.paths.asr_raw_file.exists():
                write_json_atomic(
                    ctx.paths.asr_diarized_file,
                    {
                        "source_asr_file": str(ctx.paths.asr_raw_file),
                        "diarization_file": str(ctx.paths.diarization_file),
                        "synchronized": True,
                        "model_used": diar_result.model_used or diar_model_key,
                        "source_language": asr_source_language,
                        "segment_count": len(synchronized_segments),
                        "segments": synchronized_segments,
                    },
                )

            speaker_stats = compute_speaker_stats(diar_result.turns)
            diar_payload = {
                "enabled": True,
                "model_used": diar_result.model_used or diar_model_key,
                "backend": diar_result.backend,
                "audio_source": audio_source,
                "diarization_audio_path": str(diar_audio_path),
                "original_audio_path": str(original_audio_path),
                "audio_rms_comparison": rms_comparison,
                "duration_ms": diar_result.duration_ms,
                "speaker_ids": diar_result.speaker_ids,
                "turns": [t.to_dict() for t in diar_result.turns],
                "overlaps": [o.to_dict() for o in diar_result.overlaps],
                "speaker_changes": diar_result.speaker_changes,
                "speaker_stats": speaker_stats,
                "character_matching": character_matching,
                "emotion_summary": emotion_summary,
                "synchronized_segment_count": len(synchronized_segments),
                "metadata": diar_result.metadata,
            }
            write_json_atomic(ctx.paths.diarization_file, diar_payload)

            ctx.log(
                f"Diarization complete: {len(diar_result.speaker_ids)} speaker(s), "
                f"{len(diar_result.turns)} turn(s), {len(diar_result.overlaps)} overlap(s), "
                f"{len(synchronized_segments)} synchronized ASR segment(s).",
                stage=self.name,
            )
            return StageResult(
                status="completed",
                output_path=ctx.paths.diarization_file,
                model_used=diar_result.model_used or diar_model_key,
                metrics={
                    "speaker_count": len(diar_result.speaker_ids),
                    "turn_count": len(diar_result.turns),
                    "overlap_count": len(diar_result.overlaps),
                    "synchronized_segment_count": len(synchronized_segments),
                    "audio_source": audio_source,
                },
            )
        except JobCancelledError:
            raise
        except Exception as exc:
            if isinstance(exc.__cause__, JobCancelledError):
                raise exc.__cause__
            reason = str(exc)
            ctx.log(
                f"Optional speaker diarization ('{diar_model_key}') unavailable or failed: {reason}. "
                "Writing safe fallback diarization.json and continuing without speaker labels.",
                stage=self.name,
                level="WARNING",
            )

            fallback_segments: list[dict[str, Any]] = []
            asr_source_language = str(ctx.config.get("source_language", "zh"))
            if ctx.paths.asr_raw_file.exists():
                asr_raw = read_json(ctx.paths.asr_raw_file)
                asr_source_language = str(asr_raw.get("source_language", asr_source_language))
                fallback_segments = list(asr_raw.get("segments", []))
                write_json_atomic(
                    ctx.paths.asr_diarized_file,
                    {
                        "source_asr_file": str(ctx.paths.asr_raw_file),
                        "diarization_file": str(ctx.paths.diarization_file),
                        "synchronized": False,
                        "fallback": True,
                        "reason": reason,
                        "source_language": asr_source_language,
                        "segment_count": len(fallback_segments),
                        "segments": fallback_segments,
                    },
                )

            write_json_atomic(
                ctx.paths.diarization_file,
                {
                    "enabled": False,
                    "fallback": True,
                    "reason": reason,
                    "model_used": None,
                    "audio_source": audio_source,
                    "diarization_audio_path": str(diar_audio_path),
                    "original_audio_path": str(original_audio_path),
                    "audio_rms_comparison": rms_comparison,
                    "speaker_ids": [],
                    "turns": [],
                    "overlaps": [],
                    "speaker_changes": [],
                    "speaker_stats": {},
                    "synchronized_segment_count": len(fallback_segments),
                },
            )
            return StageResult(
                status="skipped",
                output_path=ctx.paths.diarization_file,
                model_used=None,
                metrics={"fallback": True, "reason": reason},
            )
