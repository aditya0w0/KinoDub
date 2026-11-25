"""Stage 6: Optional Speaker Diarization (independent of ASR)."""

from __future__ import annotations

from app.pipeline.base import PipelineStage, StageContext, StageResult, write_json_atomic


class DiarizationStage(PipelineStage):
    """
    Independent optional speaker diarization stage (Phase 3 expansion).
    Never conflates speaker diarization with ASR transcript generation.
    """

    name = "diarization"

    def should_skip(self, ctx: StageContext) -> bool:
        return not bool(ctx.config.get("enable_diarization", False))

    def run(self, ctx: StageContext) -> StageResult:
        ctx.check_cancelled()
        ctx.log(
            "Speaker diarization module hook invoked; Phase 3 speaker clustering model is optional and not yet configured.",
            stage=self.name,
            level="WARNING",
        )
        payload = {"enabled": False, "turns": []}
        write_json_atomic(ctx.paths.diarization_file, payload)
        return StageResult(status="skipped", output_path=ctx.paths.diarization_file)
