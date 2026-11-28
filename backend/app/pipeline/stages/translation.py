"""Stage 8: Context-Aware Translation (Chinese -> Indonesian via GGUF LLM)."""

from __future__ import annotations

import inspect
import time
from pathlib import Path
from typing import Any

from app.adapters.singing_gate import should_override_vad_immunity
from app.adapters.translator_gguf import clean_tts_text
from app.core.exceptions import JobCancelledError
from app.pipeline.base import PipelineStage, StageContext, StageResult, format_eta, read_json, write_json_atomic


def _supports_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg_name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


class TranslationStage(PipelineStage):
    """
    Translates from the immutable Chinese transcript (never directly from audio)
    using a sliding context window and editable drama glossary via GGUF LLM.
    Supports drama-aware dubbing mode with speaker/character/emotion metadata and
    single-pass controlled duration shortening.
    """

    name = "translation"

    def should_skip(self, ctx: StageContext) -> bool:
        return bool(ctx.config.get("skip_translation", False))

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()
        # Source selection: aligned -> diarized (when enabled) -> immutable asr_raw.json
        if ctx.paths.aligned_file.exists():
            src_file = ctx.paths.aligned_file
        elif bool(ctx.config.get("enable_diarization", False)) and ctx.paths.asr_diarized_file.exists():
            src_file = ctx.paths.asr_diarized_file
        else:
            src_file = ctx.paths.asr_raw_file
        src_data = read_json(src_file)
        segments: list[dict[str, Any]] = [dict(s) for s in src_data.get("segments", [])]

        # Optional Phase 3 fallback: run CPU emotion analyzer when diarization was skipped
        emo_key = str(ctx.config.get("emotion_model") or ctx.settings.default_emotion_model)
        if (
            segments
            and bool(ctx.config.get("enable_emotion_analysis", False))
            and not ctx.paths.emotion_file.exists()
            and ctx.model_manager.has_model(emo_key)
        ):
            try:
                emo_audio = (
                    ctx.paths.separated_dialogue_16k
                    if ctx.paths.separated_dialogue_16k.exists()
                    else ctx.paths.original_audio_16k
                )
                audio_arg = emo_audio if emo_audio.exists() else None
                with ctx.model_manager.acquire(
                    emo_key,
                    stage_name=f"{self.name}:emotion",
                    config=ctx.config.get("emotion_config"),
                ) as emo_adapter:
                    emo_results = emo_adapter.analyze_segments(segments, audio_arg)
                emo_rows = []
                for seg, emo_res in zip(segments, emo_results):
                    emo_dict = emo_res.to_dict() if hasattr(emo_res, "to_dict") else dict(emo_res)
                    seg["emotion"] = emo_dict.get("emotion", seg.get("emotion"))
                    seg["emotion_meta"] = emo_dict
                    emo_rows.append({"index": seg["index"], **emo_dict})
                write_json_atomic(
                    ctx.paths.emotion_file,
                    {"model_used": emo_key, "segments": emo_rows},
                )
            except JobCancelledError:
                raise
            except Exception as emo_exc:
                if isinstance(emo_exc.__cause__, JobCancelledError):
                    raise emo_exc.__cause__
                ctx.log(
                    f"Optional emotion analysis fallback skipped ({emo_exc}).",
                    stage=self.name,
                    level="WARNING",
                )

        # Merge emotion_analysis.json metadata by index whenever present
        if ctx.paths.emotion_file.exists() and segments:
            try:
                emo_data = read_json(ctx.paths.emotion_file)
                emo_rows = emo_data.get("segments", []) if isinstance(emo_data, dict) else []
                emo_by_idx = {
                    row["index"]: row
                    for row in emo_rows
                    if isinstance(row, dict) and "index" in row
                }
                for seg in segments:
                    row = emo_by_idx.get(seg.get("index"))
                    if row:
                        if row.get("emotion"):
                            seg["emotion"] = row["emotion"]
                        meta = (
                            row["emotion_meta"]
                            if isinstance(row.get("emotion_meta"), dict)
                            else {k: v for k, v in row.items() if k != "index"}
                        )
                        seg["emotion_meta"] = {**(seg.get("emotion_meta") or {}), **meta}
            except Exception as emo_read_exc:
                ctx.log(
                    f"Could not merge emotion_analysis.json ({emo_read_exc}).",
                    stage=self.name,
                    level="WARNING",
                )

        # Character & episode speaker enrichment lookup
        characters_by_id: dict[str, dict[str, Any]] = {}
        try:
            for ch in ctx.db.list_characters() or []:
                if ch.get("id"):
                    characters_by_id[str(ch["id"])] = ch
        except Exception:
            pass

        episode_speakers_by_spk: dict[str, dict[str, Any]] = {}
        try:
            if hasattr(ctx.db, "list_episode_speakers"):
                for es in ctx.db.list_episode_speakers(ctx.job_id) or []:
                    if es.get("speaker_id"):
                        episode_speakers_by_spk[str(es["speaker_id"])] = es
        except Exception:
            pass

        enriched_segments: list[dict[str, Any]] = []
        for seg in segments:
            item = dict(seg)
            speaker = item.get("speaker") or item.get("speaker_id")
            ep_spk = episode_speakers_by_spk.get(str(speaker)) if speaker else None
            character_id = item.get("character_id") or (ep_spk.get("character_id") if ep_spk else None)
            char_row = characters_by_id.get(str(character_id)) if character_id else None
            character_name = (
                (char_row.get("display_name") if char_row else None)
                or item.get("character_name")
                or (ep_spk.get("character_name") if ep_spk else None)
            )
            speaking_style = (
                (char_row.get("speaking_style") if char_row else None)
                or item.get("speaking_style")
                or (ep_spk.get("speaking_style") if ep_spk else None)
            )
            emo_meta = item.get("emotion_meta") if isinstance(item.get("emotion_meta"), dict) else {}
            emotion = item.get("emotion") or emo_meta.get("emotion")
            intensity = item.get("intensity") if item.get("intensity") is not None else emo_meta.get("intensity")
            delivery = item.get("delivery") or emo_meta.get("delivery")
            start_ms = int(item.get("start_ms", 0) or 0)
            end_ms = int(item.get("end_ms", start_ms) or start_ms)
            duration_sec = round(max(0, end_ms - start_ms) / 1000.0, 3)

            item["speaker"] = speaker
            item["character_id"] = character_id
            item["character_name"] = character_name
            item["speaking_style"] = speaking_style
            item["emotion"] = emotion
            item["emotion_meta"] = emo_meta
            item["intensity"] = intensity
            item["delivery"] = delivery
            item["start_ms"] = start_ms
            item["end_ms"] = end_ms
            item["duration_sec"] = duration_sec
            enriched_segments.append(item)
        segments = enriched_segments

        source_lang = str(ctx.config.get("source_language", "zh"))
        target_lang = str(ctx.config.get("target_language", "id"))
        style = str(ctx.config.get("translation_style", "natural_drama"))
        keep_lyrics = bool(ctx.config.get("keep_lyrics", ctx.settings.keep_lyrics))
        translator_key = str(ctx.config.get("translation_model", "translator-gguf"))
        batch_size = max(1, min(40, int(ctx.config.get("translation_batch_size", 24))))
        context_window = max(0, min(10, int(ctx.config.get("translation_context_window", 4))))
        dubbing_mode = bool(ctx.config.get("dubbing_mode", False))
        max_ratio = float(ctx.config.get("dubbing_max_length_ratio", 2.20))
        target_cps = float(ctx.config.get("dubbing_target_cps", 15.0))

        glossary = ctx.db.list_glossary(ctx.job_id, include_global=True)
        # Allow inline glossary overrides passed in job config
        inline_glossary = ctx.config.get("glossary") or []
        if inline_glossary:
            glossary = [*glossary, *inline_glossary]

        gguf_cfg = {
            "model_path": ctx.config.get("gguf_model_path") or ctx.settings.default_gguf_model,
            "n_ctx": int(ctx.config.get("gguf_n_ctx", ctx.settings.gguf_n_ctx)),
            "n_gpu_layers": int(ctx.config.get("gguf_n_gpu_layers", ctx.settings.gguf_n_gpu_layers)),
            "temperature": float(ctx.config.get("gguf_temperature", ctx.settings.gguf_temperature)),
        }

        ctx.log(
            f"Loading GGUF Translator '{translator_key}' ({source_lang} -> {target_lang}, "
            f"style={style}, context_window={context_window}, glossary={len(glossary)} terms"
            + (", dubbing_mode=True" if dubbing_mode else "")
            + ")...",
            stage=self.name,
        )

        # Resume support for 1-2h videos (1,500+ segments): checkpoint after every batch
        partial_file = ctx.paths.stages_dir / "translation_partial.json"
        translated_segments: list[dict[str, Any]] = []
        if partial_file.exists():
            try:
                partial_data = read_json(partial_file)
                if (
                    partial_data.get("target_lang") == target_lang
                    and bool(partial_data.get("dubbing_mode", False)) == dubbing_mode
                    and isinstance(partial_data.get("segments"), list)
                ):
                    translated_segments = partial_data["segments"]
                    if translated_segments:
                        ctx.log(
                            f"Resuming translation from checkpoint ({len(translated_segments)}/{len(segments)} segments already translated).",
                            stage=self.name,
                        )
            except Exception:
                translated_segments = []

        job_row = ctx.db.get_job(ctx.job_id) or {}
        video_title = str(
            (job_row.get("metadata") or {}).get("title")
            or job_row.get("filename")
            or ""
        ).strip()
        if video_title.lower().endswith((".mp4", ".mkv", ".mov", ".webm", ".avi")):
            video_title = video_title.rsplit(".", 1)[0]

        filtered_bgm_lyrics = 0
        shortened_count = 0
        start_offset = len(translated_segments)
        with ctx.model_manager.acquire(translator_key, stage_name=self.name, config=gguf_cfg) as translator:
            ctx.db.update_job(ctx.job_id, active_model=translator.spec.display_name)
            total = len(segments)
            ctx.log(
                f"Translator '{translator.spec.display_name}' loaded & ready. "
                f"Translating {max(0, total - start_offset)} remaining segment(s) in batches of {batch_size}...",
                stage=self.name,
            )
            supports_video_title = _supports_kwarg(translator.translate_batch, "video_title")
            supports_dubbing_mode = _supports_kwarg(translator.translate_batch, "dubbing_mode")
            shortener_fn = getattr(translator, "shorten_for_dubbing", None)
            has_shortener = callable(shortener_fn)

            t_trans = time.monotonic()
            n_parallel = max(1, int(getattr(translator, "n_parallel", 1)))
            if n_parallel > 1:
                ctx.log(
                    f"Continuous batching enabled: dispatching {n_parallel} parallel batches ({n_parallel * batch_size} segments/wave).",
                    stage=self.name,
                )

            def _run_one_batch(b_start: int, prev_snapshot: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[int, str]]:
                b_items = segments[b_start : b_start + batch_size]
                nxt_ctx = segments[b_start + batch_size : b_start + batch_size + context_window] if context_window > 0 else []
                bk: dict[str, Any] = {
                    "source_lang": source_lang,
                    "target_lang": target_lang,
                    "style": style,
                    "glossary": glossary,
                    "prev_context": prev_snapshot,
                    "next_context": nxt_ctx,
                }
                if video_title and supports_video_title:
                    bk["video_title"] = video_title
                if dubbing_mode and supports_dubbing_mode:
                    bk["dubbing_mode"] = True
                res_list = translator.translate_batch(b_items, **bk)
                return b_items, {r["index"]: r["translation"] for r in res_list}

            wave_stride = batch_size * n_parallel
            from concurrent.futures import ThreadPoolExecutor

            for wave_start in range(start_offset, total, wave_stride):
                ctx.check_cancelled()
                batch_starts = list(range(wave_start, min(total, wave_start + wave_stride), batch_size))
                wave_outputs: list[tuple[list[dict[str, Any]], dict[int, str]]] = []
                if len(batch_starts) == 1:
                    prev_ctx = translated_segments[-context_window:] if context_window > 0 else []
                    wave_outputs.append(_run_one_batch(batch_starts[0], prev_ctx))
                else:
                    # First batch in wave gets previous translated context; parallel sibling batches get source lookbehind
                    with ThreadPoolExecutor(max_workers=len(batch_starts)) as pool:
                        futures = []
                        for pos_in_wave, b_s in enumerate(batch_starts):
                            if pos_in_wave == 0:
                                p_ctx = translated_segments[-context_window:] if context_window > 0 else []
                            elif context_window > 0:
                                p_ctx = [
                                    {"speaker": s.get("speaker"), "text_zh": s.get("text", ""), "text_translated": ""}
                                    for s in segments[max(0, b_s - context_window) : b_s]
                                ]
                            else:
                                p_ctx = []
                            futures.append(pool.submit(_run_one_batch, b_s, p_ctx))
                        for fut in futures:
                            wave_outputs.append(fut.result())

                wave_pending: list[tuple[dict[str, Any], str, bool, Any, Any, Any]] = []
                shorten_jobs: list[tuple[int, dict[str, Any], str, float]] = []

                for batch, trans_map in wave_outputs:
                    for seg in batch:
                        trans_text = (trans_map.get(seg["index"], "") or "").strip()
                        bleed = bool(seg.get("bleed_suspected", False))
                        ac = seg.get("acoustic") or {}
                        vad_prob = ac.get("vad_clean_speech_prob")
                        p_singing = ac.get("p_singing", seg.get("p_singing"))
                        p_speech = ac.get("p_speech", seg.get("p_speech"))
                        singing_ratio = ac.get("singing_ratio", seg.get("singing_ratio"))
                        sing_overrides_vad = should_override_vad_immunity(
                            p_singing,
                            singing_ratio,
                            keep_lyrics=keep_lyrics,
                        )
                        high_speech_prob = (not sing_overrides_vad) and (
                            vad_prob is not None and float(vad_prob) >= 0.85
                        )
                        if bleed and not trans_text:
                            if high_speech_prob:
                                trans_text = seg["text"]
                            else:
                                filtered_bgm_lyrics += 1
                                continue

                        if dubbing_mode and trans_text:
                            trans_text = clean_tts_text(trans_text)
                            if trans_text and has_shortener:
                                seg_dur_sec = max(0.25, float(seg.get("duration_sec") or 0.0))
                                budget_chars = seg_dur_sec * target_cps * max_ratio
                                if len(trans_text) > budget_chars:
                                    shorten_jobs.append((len(wave_pending), seg, trans_text, seg_dur_sec))

                        wave_pending.append((seg, trans_text, bleed, p_singing, p_speech, singing_ratio))

                if shorten_jobs:
                    def _do_shorten(entry: tuple[int, dict[str, Any], str, float]) -> tuple[int, str, bool]:
                        w_idx, s_item, orig_tr, s_dur = entry
                        try:
                            shortened = shortener_fn(
                                s_item,
                                orig_tr,
                                s_dur,
                                target_lang=target_lang,
                                max_chars_per_sec=target_cps,
                            )
                            cleaned_short = clean_tts_text(shortened)
                            if cleaned_short:
                                return w_idx, cleaned_short, cleaned_short != orig_tr
                        except Exception as short_exc:
                            ctx.log(
                                f"Dubbing shortening skipped for segment {s_item['index']} ({short_exc}).",
                                stage=self.name,
                                level="WARNING",
                            )
                        return w_idx, orig_tr, False

                    if n_parallel > 1 and len(shorten_jobs) > 1:
                        with ThreadPoolExecutor(max_workers=min(n_parallel, len(shorten_jobs))) as s_pool:
                            s_results = list(s_pool.map(_do_shorten, shorten_jobs))
                    else:
                        s_results = [_do_shorten(j) for j in shorten_jobs]

                    for w_idx, new_tr, changed in s_results:
                        if changed:
                            shortened_count += 1
                        seg, _old_tr, bleed, p_singing, p_speech, singing_ratio = wave_pending[w_idx]
                        wave_pending[w_idx] = (seg, new_tr, bleed, p_singing, p_speech, singing_ratio)

                for seg, trans_text, bleed, p_singing, p_speech, singing_ratio in wave_pending:
                    translated_segments.append(
                        {
                            "index": seg["index"],
                            "start_ms": seg["start_ms"],
                            "end_ms": seg["end_ms"],
                            "speaker": seg.get("speaker"),
                            "character_id": seg.get("character_id"),
                            "character_name": seg.get("character_name"),
                            "speaker_confidence": seg.get("speaker_confidence"),
                            "is_overlap": bool(seg.get("is_overlap", False)),
                            "emotion": seg.get("emotion"),
                            "emotion_meta": seg.get("emotion_meta") or {},
                            "text_zh": seg["text"],
                            "text_translated": trans_text,
                            "uncertain": seg.get("uncertain", False),
                            "bleed_suspected": bleed,
                            "singing_warning": bool(seg.get("singing_warning", False)),
                            "p_singing": p_singing,
                            "p_speech": p_speech,
                            "singing_ratio": singing_ratio,
                            "selected_source": seg.get("selected_source", "original"),
                        }
                    )

                write_json_atomic(
                    partial_file,
                    {
                        "target_lang": target_lang,
                        "dubbing_mode": dubbing_mode,
                        "segments": translated_segments,
                    },
                )
                done = min(wave_start + wave_stride, total)
                done_session = max(1, done - start_offset)
                elapsed = max(0.01, time.monotonic() - t_trans)
                rate = done_session / elapsed
                eta = (total - done) / rate if rate > 0 else None
                pct = (done / max(1, total)) * 100.0
                tps = getattr(translator, "_last_tokens_per_sec", None)
                tps_str = f" · {tps:.1f} t/s" if isinstance(tps, (int, float)) and tps > 0 else ""
                ctx.log(
                    f"Translated {done}/{total} segments ({pct:.1f}%){tps_str} · "
                    f"{rate:.2f} seg/s · ETA {format_eta(eta)}",
                    stage=self.name,
                )

            # Translate video title (0.3s while GGUF is already loaded) for social publishing
            if video_title and any("\u4e00" <= ch <= "\u9fff" for ch in video_title):
                try:
                    import re as _re

                    clean_src_title = _re.sub(r"\s*\[BV[0-9A-Za-z_]+\]", "", video_title, flags=_re.IGNORECASE).strip()
                    title_res = translator.translate_batch(
                        [{"index": 0, "text": clean_src_title}],
                        source_lang=source_lang,
                        target_lang=target_lang,
                        style=style,
                        glossary=glossary,
                    )
                    tr_title = (title_res[0].get("translation") or "").strip() if title_res else ""
                    if tr_title:
                        fresh_job = ctx.db.get_job(ctx.job_id) or {}
                        merged_meta = {**(fresh_job.get("metadata") or {}), "translated_title": tr_title}
                        ctx.db.update_job(ctx.job_id, metadata=merged_meta)
                        ctx.log(f"Translated video title -> '{tr_title}'", stage=self.name)
                except Exception as title_exc:
                    ctx.log(f"Video title translation skipped ({title_exc}).", stage=self.name, level="WARNING")
        ctx.db.update_job(ctx.job_id, active_model=None)

        # ------------------------------------------------------------------
        # Pass 2 (Optional): Selective Checker LLM (e.g. Bonsai 2.5 27B MTP with small thinking budget)
        # Runs ONLY on flagged uncertain / bleed_suspected segments after Primary Translator unloads!
        # ------------------------------------------------------------------
        checker_model_path = str(
            ctx.config.get("checker_gguf_model_path") or ctx.settings.checker_gguf_model or ""
        ).strip()
        enable_checker = bool(ctx.config.get("enable_translation_checker", True))
        if (
            enable_checker
            and checker_model_path
            and Path(checker_model_path).is_file()
            and Path(checker_model_path).resolve() != Path(str(gguf_cfg["model_path"])).resolve()
        ):
            flagged_positions = [
                pos
                for pos, seg in enumerate(translated_segments)
                if seg.get("uncertain") or seg.get("bleed_suspected") or (seg.get("text_zh") and not seg.get("text_translated"))
            ]
            if flagged_positions:
                checker_budget = int(
                    ctx.config.get("checker_reasoning_budget", ctx.settings.checker_reasoning_budget)
                )
                checker_cfg = {
                    **gguf_cfg,
                    "model_path": checker_model_path,
                    "reasoning_budget": checker_budget,
                }
                checker_ckpt = ctx.paths.stages_dir / "translation_checker_partial.json"
                checked_done: set[int] = set()
                if checker_ckpt.exists():
                    try:
                        ck = read_json(checker_ckpt)
                        for k_str, val in (ck.get("updates") or {}).items():
                            p_int = int(k_str)
                            if 0 <= p_int < len(translated_segments):
                                translated_segments[p_int]["text_translated"] = str(val)
                                checked_done.add(p_int)
                    except Exception:
                        checked_done.clear()

                remaining_flagged = [p for p in flagged_positions if p not in checked_done]
                if remaining_flagged:
                    ctx.log(
                        f"Pass 2 Checker: loading '{Path(checker_model_path).name}' (thinking budget={checker_budget}) "
                        f"to verify {len(remaining_flagged)}/{len(translated_segments)} flagged segment(s)...",
                        stage=self.name,
                    )
                    checker_batch_size = 16
                    with ctx.model_manager.acquire(
                        translator_key,
                        stage_name=f"{self.name}:checker",
                        config=checker_cfg,
                    ) as checker:
                        ctx.db.update_job(ctx.job_id, active_model=f"Checker: {Path(checker_model_path).stem}")
                        t_chk = time.monotonic()
                        for c_start in range(0, len(remaining_flagged), checker_batch_size):
                            ctx.check_cancelled()
                            pos_batch = remaining_flagged[c_start : c_start + checker_batch_size]
                            items_batch = [
                                {
                                    "index": translated_segments[p]["index"],
                                    "text": translated_segments[p]["text_zh"],
                                    "speaker": translated_segments[p].get("speaker"),
                                    "character_name": translated_segments[p].get("character_name"),
                                    "emotion": translated_segments[p].get("emotion"),
                                    "bleed_suspected": translated_segments[p].get("bleed_suspected", False),
                                }
                                for p in pos_batch
                            ]
                            try:
                                chk_res = checker.translate_batch(
                                    items_batch,
                                    source_lang=source_lang,
                                    target_lang=target_lang,
                                    style=style,
                                    glossary=glossary,
                                )
                                chk_map = {r["index"]: (r.get("translation") or "").strip() for r in chk_res}
                                for p in pos_batch:
                                    seg_idx = translated_segments[p]["index"]
                                    new_tr = chk_map.get(seg_idx, "")
                                    if new_tr:
                                        translated_segments[p]["text_translated"] = (
                                            clean_tts_text(new_tr) if dubbing_mode else new_tr
                                        )
                                    checked_done.add(p)
                            except Exception as chk_exc:
                                ctx.log(
                                    f"Checker batch skipped ({chk_exc}); keeping Hy-MT3 translation.",
                                    stage=self.name,
                                    level="WARNING",
                                )
                                for p in pos_batch:
                                    checked_done.add(p)

                            write_json_atomic(
                                checker_ckpt,
                                {
                                    "updates": {
                                        str(p): translated_segments[p]["text_translated"] for p in checked_done
                                    }
                                },
                            )
                            done_chk = min(c_start + checker_batch_size, len(remaining_flagged))
                            rate_c = done_chk / max(0.01, time.monotonic() - t_chk)
                            eta_c = (len(remaining_flagged) - done_chk) / rate_c if rate_c > 0 else None
                            ctx.log(
                                f"Checker verified {len(checked_done)}/{len(flagged_positions)} flagged segment(s) · ETA {format_eta(eta_c)}",
                                stage=self.name,
                            )
                    ctx.db.update_job(ctx.job_id, active_model=None)
                checker_ckpt.unlink(missing_ok=True)

        payload = {
            "source_lang": source_lang,
            "target_lang": target_lang,
            "translation_model": translator_key,
            "gguf_model_path": gguf_cfg["model_path"],
            "style": style,
            "dubbing_mode": dubbing_mode,
            "glossary_count": len(glossary),
            "segments": translated_segments,
        }
        write_json_atomic(ctx.paths.translation_raw_file, payload)
        partial_file.unlink(missing_ok=True)
        ctx.log(
            f"Translation complete ({len(translated_segments)} segments"
            + (f", {filtered_bgm_lyrics} BGM-lyric segment(s) filtered" if filtered_bgm_lyrics else "")
            + (f", {shortened_count} dubbed line(s) tightened" if shortened_count else "")
            + ").",
            stage=self.name,
        )
        return StageResult(
            status="completed",
            output_path=ctx.paths.translation_raw_file,
            model_used=translator_key,
            metrics={
                "segment_count": len(translated_segments),
                "glossary_terms": len(glossary),
                "filtered_bgm_lyrics": filtered_bgm_lyrics,
                "dubbing_mode": dubbing_mode,
                "shortened_count": shortened_count,
            },
        )
