"""Stage 8: Context-Aware Translation (Chinese -> Indonesian via GGUF LLM)."""

from __future__ import annotations

import time
from typing import Any

from app.pipeline.base import PipelineStage, StageContext, StageResult, format_eta, read_json, write_json_atomic


class TranslationStage(PipelineStage):
    """
    Translates from the immutable Chinese transcript (never directly from audio)
    using a sliding context window and editable drama glossary via GGUF LLM.
    """

    name = "translation"

    def should_skip(self, ctx: StageContext) -> bool:
        return bool(ctx.config.get("skip_translation", False))

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()
        # Use aligned timestamps if alignment ran, otherwise immutable asr_raw.json
        src_file = ctx.paths.aligned_file if ctx.paths.aligned_file.exists() else ctx.paths.asr_raw_file
        src_data = read_json(src_file)
        segments: list[dict[str, Any]] = src_data.get("segments", [])

        source_lang = str(ctx.config.get("source_language", "zh"))
        target_lang = str(ctx.config.get("target_language", "id"))
        style = str(ctx.config.get("translation_style", "natural_drama"))
        translator_key = str(ctx.config.get("translation_model", "translator-gguf"))
        batch_size = max(1, min(30, int(ctx.config.get("translation_batch_size", 16))))
        context_window = max(0, min(10, int(ctx.config.get("translation_context_window", 4))))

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
            f"style={style}, context_window={context_window}, glossary={len(glossary)} terms)...",
            stage=self.name,
        )

        # Resume support for 1-2h videos (1,500+ segments): checkpoint after every batch
        partial_file = ctx.paths.stages_dir / "translation_partial.json"
        translated_segments: list[dict[str, Any]] = []
        if partial_file.exists():
            try:
                partial_data = read_json(partial_file)
                if partial_data.get("target_lang") == target_lang and isinstance(partial_data.get("segments"), list):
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
        start_offset = len(translated_segments)
        with ctx.model_manager.acquire(translator_key, stage_name=self.name, config=gguf_cfg) as translator:
            ctx.db.update_job(ctx.job_id, active_model=translator.spec.display_name)
            total = len(segments)
            ctx.log(
                f"Translator '{translator.spec.display_name}' loaded & ready. "
                f"Translating {max(0, total - start_offset)} remaining segment(s) in batches of {batch_size}...",
                stage=self.name,
            )
            t_trans = time.monotonic()
            for start in range(start_offset, total, batch_size):
                ctx.check_cancelled()
                batch = segments[start : start + batch_size]
                prev_ctx = translated_segments[-context_window:] if context_window > 0 else []
                next_ctx = segments[start + batch_size : start + batch_size + context_window] if context_window > 0 else []

                batch_kwargs: dict[str, Any] = {
                    "source_lang": source_lang,
                    "target_lang": target_lang,
                    "style": style,
                    "glossary": glossary,
                    "prev_context": prev_ctx,
                    "next_context": next_ctx,
                }
                if video_title:
                    import inspect

                    if "video_title" in inspect.signature(translator.translate_batch).parameters:
                        batch_kwargs["video_title"] = video_title
                batch_results = translator.translate_batch(batch, **batch_kwargs)
                trans_map = {r["index"]: r["translation"] for r in batch_results}

                for seg in batch:
                    trans_text = (trans_map.get(seg["index"], "") or "").strip()
                    bleed = bool(seg.get("bleed_suspected", False))
                    if bleed and not trans_text:
                        filtered_bgm_lyrics += 1
                        continue
                    translated_segments.append(
                        {
                            "index": seg["index"],
                            "start_ms": seg["start_ms"],
                            "end_ms": seg["end_ms"],
                            "speaker": seg.get("speaker"),
                            "emotion": seg.get("emotion"),
                            "text_zh": seg["text"],
                            "text_translated": trans_text,
                            "uncertain": seg.get("uncertain", False),
                            "bleed_suspected": bleed,
                            "selected_source": seg.get("selected_source", "original"),
                        }
                    )

                write_json_atomic(
                    partial_file,
                    {"target_lang": target_lang, "segments": translated_segments},
                )
                done = min(start + batch_size, total)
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
        ctx.db.update_job(ctx.job_id, active_model=None)

        payload = {
            "source_lang": source_lang,
            "target_lang": target_lang,
            "translation_model": translator_key,
            "gguf_model_path": gguf_cfg["model_path"],
            "style": style,
            "glossary_count": len(glossary),
            "segments": translated_segments,
        }
        write_json_atomic(ctx.paths.translation_raw_file, payload)
        partial_file.unlink(missing_ok=True)
        ctx.log(
            f"Translation complete ({len(translated_segments)} segments"
            + (f", {filtered_bgm_lyrics} BGM-lyric segment(s) filtered)." if filtered_bgm_lyrics else ")."),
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
            },
        )
