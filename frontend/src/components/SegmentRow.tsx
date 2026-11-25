import React, { useState } from "react";
import { AlertTriangle, Check, ChevronDown, ChevronRight, Merge, Play, Scissors } from "lucide-react";
import { formatMs, parseMs } from "../api";
import type { HitlSegment } from "../types";

interface Props {
  segment: HitlSegment;
  isActive: boolean;
  isLast: boolean;
  maxCharsPerLine: number;
  targetLabel?: string;
  onSelectAndSeek: (index: number, startMs: number) => void;
  onPlayLoop: (index: number, startMs: number) => void;
  onUpdate: (index: number, patch: Partial<HitlSegment>) => void;
  onNudge: (index: number, field: "start_ms" | "end_ms", deltaMs: number) => void;
  onSplit: (index: number) => void;
  onMergeNext: (index: number) => void;
  onCommitAndAdvance: (index: number) => void;
  onAudioFeedback?: (index: number, decision: "bgm_leak" | "clean_audio") => void;
}

export const SegmentRow = React.memo(function SegmentRow({
  segment,
  isActive,
  isLast,
  maxCharsPerLine,
  targetLabel = "Translation",
  onSelectAndSeek,
  onPlayLoop,
  onUpdate,
  onNudge,
  onSplit,
  onMergeNext,
  onCommitAndAdvance,
  onAudioFeedback,
}: Props) {
  const [inspectOpen, setInspectOpen] = useState(false);
  const [fbBusy, setFbBusy] = useState(false);
  const isCleanConfirmed = Boolean(
    (segment.asr_candidates as Record<string, unknown> | undefined)?.audio_feedback === "clean_audio",
  );

  const lines = (segment.id_text || "").split("\n");
  const maxLineLen = lines.reduce((acc, l) => Math.max(acc, l.length), 0);
  const overLimit = maxLineLen > maxCharsPerLine;
  const invalidTiming = segment.start_ms < 0 || segment.end_ms <= segment.start_ms;

  const cands = segment.asr_candidates;
  const hasCandidates = Boolean(
    cands && (cands.orig || cands.tiger || cands.roformer || cands.secondary || cands.judge_reason),
  );

  const formatSrtTs = (ms: number) => formatMs(ms).replace(".", ",");

  return (
    <article
      id={`seg-row-${segment.index}`}
      className={`rounded-lg border p-3 transition-colors space-y-2.5 ${
        isActive
          ? "border-[var(--accent)] bg-[var(--accent-soft)]"
          : segment.is_uncertain || segment.bleed_suspected
            ? "border-[var(--accent)]/60 bg-[var(--surface)]"
            : "border-[var(--border)] bg-[var(--surface)]"
      }`}
    >
      {/* Top Row: Index, Timestamps, Badges & Actions */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-1.5 mono">
          <button
            type="button"
            onClick={() => onSelectAndSeek(segment.index, segment.start_ms)}
            aria-label={`Seek to segment ${segment.index + 1}`}
            className="btn-secondary min-h-[34px] px-2 text-xs font-semibold"
          >
            #{segment.index + 1}
          </button>

          {/* Start timestamp */}
          <div className="inline-flex items-center rounded-md border border-[var(--border-strong)] bg-[var(--bg)]">
            <button
              type="button"
              onClick={() => onNudge(segment.index, "start_ms", -100)}
              aria-label={`Shift segment ${segment.index + 1} start minus 100ms`}
              className="min-h-[34px] px-2 text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink)]"
            >
              -100
            </button>
            <input
              key={`s-${segment.index}-${segment.start_ms}`}
              aria-label={`Segment ${segment.index + 1} start time`}
              defaultValue={formatSrtTs(segment.start_ms)}
              onBlur={(e) => {
                const v = parseMs(e.target.value);
                if (v !== null) onUpdate(segment.index, { start_ms: v, start_time: v / 1000 });
              }}
              className={`w-24 bg-transparent px-1 py-1 text-center text-[11px] ${
                invalidTiming ? "text-[var(--danger)]" : "text-[var(--ink)]"
              }`}
            />
            <button
              type="button"
              onClick={() => onNudge(segment.index, "start_ms", 100)}
              aria-label={`Shift segment ${segment.index + 1} start plus 100ms`}
              className="min-h-[34px] px-2 text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink)]"
            >
              +100
            </button>
          </div>

          {/* End timestamp */}
          <div className="inline-flex items-center rounded-md border border-[var(--border-strong)] bg-[var(--bg)]">
            <button
              type="button"
              onClick={() => onNudge(segment.index, "end_ms", -100)}
              aria-label={`Shift segment ${segment.index + 1} end minus 100ms`}
              className="min-h-[34px] px-2 text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink)]"
            >
              -100
            </button>
            <input
              key={`e-${segment.index}-${segment.end_ms}`}
              aria-label={`Segment ${segment.index + 1} end time`}
              defaultValue={formatSrtTs(segment.end_ms)}
              onBlur={(e) => {
                const v = parseMs(e.target.value);
                if (v !== null) onUpdate(segment.index, { end_ms: v, end_time: v / 1000 });
              }}
              className={`w-24 bg-transparent px-1 py-1 text-center text-[11px] ${
                invalidTiming ? "text-[var(--danger)]" : "text-[var(--ink)]"
              }`}
            />
            <button
              type="button"
              onClick={() => onNudge(segment.index, "end_ms", 100)}
              aria-label={`Shift segment ${segment.index + 1} end plus 100ms`}
              className="min-h-[34px] px-2 text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink)]"
            >
              +100
            </button>
          </div>

          {segment.is_uncertain && (
            <span className="inline-flex items-center gap-1 rounded border border-[var(--accent)] bg-[var(--accent-soft)] px-1.5 py-0.5 text-[11px] font-semibold text-[var(--accent-ink)]">
              <AlertTriangle className="h-3 w-3" aria-hidden="true" />
              Check
            </span>
          )}
          {segment.bleed_suspected && (
            <span className="rounded border border-[var(--danger)] bg-[var(--danger-soft)] px-1.5 py-0.5 text-[11px] font-semibold text-[var(--danger)]">
              BGM
            </span>
          )}
          {invalidTiming && (
            <span className="rounded border border-[var(--danger)] bg-[var(--danger-soft)] px-1.5 py-0.5 text-[11px] font-semibold text-[var(--danger)]">
              Invalid time
            </span>
          )}
        </div>

        {/* Row actions */}
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => onPlayLoop(segment.index, segment.start_ms)}
            aria-label={`Play segment ${segment.index + 1}`}
            title="Play segment (Alt+R)"
            className="btn-secondary flex h-9 w-9 items-center justify-center"
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => onSplit(segment.index)}
            aria-label={`Split segment ${segment.index + 1}`}
            title="Split segment"
            className="btn-secondary flex h-9 w-9 items-center justify-center"
          >
            <Scissors className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            disabled={isLast}
            onClick={() => onMergeNext(segment.index)}
            aria-label={`Merge segment ${segment.index + 1} with next`}
            title="Merge with next"
            className="btn-secondary flex h-9 w-9 items-center justify-center disabled:opacity-35"
          >
            <Merge className="h-3.5 w-3.5" aria-hidden="true" />
          </button>

          {onAudioFeedback && (
            <>
              {isCleanConfirmed ? (
                <span className="inline-flex min-h-[36px] items-center gap-1 rounded-md border border-[var(--ok)] bg-[var(--ok-soft)] px-2.5 text-[11px] font-semibold text-[var(--ok)]">
                  <Check className="h-3 w-3" aria-hidden="true" />
                  Clean
                </span>
              ) : (
                <button
                  type="button"
                  disabled={fbBusy}
                  onClick={() => {
                    setFbBusy(true);
                    Promise.resolve(onAudioFeedback(segment.index, "clean_audio")).finally(() =>
                      setFbBusy(false),
                    );
                  }}
                  aria-label={`Confirm clean audio for segment ${segment.index + 1}`}
                  className="min-h-[36px] rounded-md border border-[var(--ok)] bg-[var(--ok-soft)] px-2.5 text-[11px] font-semibold text-[var(--ok)] hover:opacity-85 disabled:opacity-45"
                >
                  Confirm Clean
                </button>
              )}
              <button
                type="button"
                disabled={fbBusy}
                onClick={() => {
                  setFbBusy(true);
                  Promise.resolve(onAudioFeedback(segment.index, "bgm_leak")).finally(() =>
                    setFbBusy(false),
                  );
                }}
                aria-label={`Drop BGM leak for segment ${segment.index + 1}`}
                className="btn-danger min-h-[36px] px-2.5 text-[11px] disabled:opacity-45"
              >
                Drop BGM
              </button>
            </>
          )}
        </div>
      </div>

      {/* Side-by-side Source & Translation */}
      <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
        <div>
          <div className="flex items-center justify-between text-xs text-[var(--ink-muted)] mb-1">
            <span className="font-medium">Source</span>
            {hasCandidates && (
              <button
                type="button"
                aria-expanded={inspectOpen}
                onClick={() => setInspectOpen((v) => !v)}
                className="inline-flex items-center gap-0.5 text-xs font-medium text-[var(--accent-ink)] hover:underline"
              >
                {inspectOpen ? (
                  <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                ASR passes
              </button>
            )}
          </div>
          <div className="min-h-[58px] rounded-md border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm select-text leading-snug">
            {segment.zh_text || <span className="text-[var(--ink-muted)]">-</span>}
          </div>
          {inspectOpen && cands && (
            <div className="mt-1.5 rounded-md border border-[var(--border)] bg-[var(--bg)] p-2.5 text-xs space-y-1 mono">
              {cands.orig && (
                <div>
                  <span className="text-[var(--ink-muted)]">[Orig]</span> {cands.orig}
                </div>
              )}
              {cands.tiger && (
                <div>
                  <span className="text-[var(--accent-ink)]">[TIGER]</span> {cands.tiger}
                </div>
              )}
              {cands.roformer && (
                <div>
                  <span className="text-[var(--accent-ink)]">[RoFormer]</span> {cands.roformer}
                </div>
              )}
              {cands.secondary && (
                <div>
                  <span className="text-[var(--ok)]">[Secondary]</span> {cands.secondary}
                </div>
              )}
              {cands.judge_reason && (
                <div className="text-[var(--ink-muted)]">Note: {cands.judge_reason}</div>
              )}
            </div>
          )}
        </div>

        <div>
          <div className="flex items-center justify-between text-xs mb-1">
            <label htmlFor={`seg-id-input-${segment.index}`} className="font-medium text-[var(--ink-muted)]">
              {targetLabel}
            </label>
            <span
              className={`mono font-semibold ${
                overLimit ? "text-[var(--danger)]" : "text-[var(--ink-muted)]"
              }`}
            >
              {maxLineLen}/{maxCharsPerLine}
            </span>
          </div>
          <textarea
            id={`seg-id-input-${segment.index}`}
            rows={Math.max(2, lines.length)}
            value={segment.id_text}
            onFocus={() => onSelectAndSeek(segment.index, segment.start_ms)}
            onChange={(e) => onUpdate(segment.index, { id_text: e.target.value, edited: true })}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                onCommitAndAdvance(segment.index);
              }
            }}
            className={`studio-input w-full px-3 py-2 text-sm leading-snug ${
              overLimit ? "border-[var(--danger)]" : ""
            }`}
          />
        </div>
      </div>
    </article>
  );
});
