import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Clock,
  Loader2,
  Merge,
  Mic,
  Pause,
  Play,
  RefreshCw,
  Scissors,
  Sparkles,
  User,
} from "lucide-react";
import { api, formatMs, parseMs } from "../api";
import { CANONICAL_DELIVERIES, CANONICAL_EMOTIONS } from "../types";
import type { CharacterRecord, EmotionMeta, EpisodeSpeaker, HitlSegment } from "../types";

const SPEAKER_IDS = ["SPK_01", "SPK_02", "SPK_03", "SPK_04", "SPK_05", "SPK_06", "SPK_07", "SPK_08"];

interface Props {
  segment: HitlSegment;
  isActive: boolean;
  isLast: boolean;
  maxCharsPerLine: number;
  targetLabel?: string;
  jobId?: string | null;
  characters?: CharacterRecord[];
  episodeSpeakers?: EpisodeSpeaker[];
  dubbingEnabled?: boolean;
  dubPreviewBust?: number;
  onRegenerateDub?: (seqIndex: number) => Promise<void> | void;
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
  jobId,
  characters = [],
  episodeSpeakers = [],
  dubbingEnabled = false,
  dubPreviewBust = 0,
  onRegenerateDub,
  onSelectAndSeek,
  onPlayLoop,
  onUpdate,
  onNudge,
  onSplit,
  onMergeNext,
  onCommitAndAdvance,
  onAudioFeedback,
}: Props) {
  const [timingOpen, setTimingOpen] = useState(false);
  const [inspectOpen, setInspectOpen] = useState(false);
  const [speakerOpen, setSpeakerOpen] = useState(false);
  const [emotionOpen, setEmotionOpen] = useState(false);
  const [fbBusy, setFbBusy] = useState(false);
  const [regenBusy, setRegenBusy] = useState(false);
  const [dubPlaying, setDubPlaying] = useState(false);
  const dubAudioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    return () => {
      if (dubAudioRef.current) {
        dubAudioRef.current.pause();
        dubAudioRef.current = null;
      }
    };
  }, []);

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

  const mappedCharacter = characters.find((c) => c.id === segment.character_id) ||
    (() => {
      const ep = episodeSpeakers.find((e) => e.speaker_id === segment.speaker);
      return ep?.character_id ? characters.find((c) => c.id === ep.character_id) : undefined;
    })();

  const hasSpeakerInfo = Boolean(segment.speaker || segment.character_id || segment.is_overlap);
  const emoMeta: EmotionMeta = segment.emotion_meta || {};
  const activeEmotion = segment.emotion || emoMeta.emotion || "neutral";
  const activeIntensity =
    typeof emoMeta.intensity === "number" ? Math.max(0, Math.min(1, emoMeta.intensity)) : 0.5;
  const activeDelivery = emoMeta.delivery || "normal speech";
  const hasEmotionInfo = Boolean(
    segment.emotion || emoMeta.emotion || emoMeta.delivery || emoMeta.manual_override,
  );
  const showDubControls = Boolean(dubbingEnabled || segment.dub_audio_path);
  const showVoiceToolsTrigger =
    !hasSpeakerInfo &&
    !hasEmotionInfo &&
    (characters.length > 0 || episodeSpeakers.length > 0 || dubbingEnabled);

  const speakerOptions = Array.from(
    new Set([
      ...SPEAKER_IDS,
      ...episodeSpeakers.map((s) => s.speaker_id),
      ...(segment.speaker ? [segment.speaker] : []),
    ]),
  );

  const updateEmotion = (next: Partial<EmotionMeta>) => {
    const merged: EmotionMeta = {
      ...emoMeta,
      emotion: next.emotion ?? activeEmotion,
      intensity: next.intensity ?? activeIntensity,
      delivery: next.delivery ?? activeDelivery,
      manual_override: true,
    };
    onUpdate(segment.index, {
      emotion: merged.emotion || "neutral",
      emotion_meta: merged,
    });
  };

  const handleToggleDubPreview = () => {
    if (!jobId) return;
    if (dubPlaying && dubAudioRef.current) {
      dubAudioRef.current.pause();
      setDubPlaying(false);
      return;
    }
    if (dubAudioRef.current) {
      dubAudioRef.current.pause();
    }
    const audio = new Audio(api.segmentDubAudioUrl(jobId, segment.seq_index, dubPreviewBust));
    dubAudioRef.current = audio;
    audio.onended = () => setDubPlaying(false);
    audio.onerror = () => setDubPlaying(false);
    audio
      .play()
      .then(() => setDubPlaying(true))
      .catch(() => setDubPlaying(false));
  };

  const formatSrtTs = (ms: number) => formatMs(ms).replace(".", ",");
  const formatCompactTs = (ms: number) => {
    const full = formatMs(ms); // HH:MM:SS.mmm
    return full.startsWith("00:") ? full.slice(3, 11) : full.slice(0, 11);
  };

  return (
    <article
      id={`seg-row-${segment.index}`}
      className={`rounded-[16px] sm:rounded-[18px] p-2.5 sm:p-4 transition-all duration-200 ease-out space-y-2 ${
        isActive
          ? "bg-[var(--surface-2)] ring-1 ring-inset ring-[var(--accent)]/70 shadow-sm"
          : segment.is_uncertain || segment.bleed_suspected
            ? "bg-[var(--surface)] ring-1 ring-inset ring-[var(--accent)]/35"
            : "bg-[var(--surface)] ring-1 ring-inset ring-[var(--specular)] hover:bg-[var(--surface-2)]/50"
      }`}
    >
      {/* Top Bar: Index + Compact Timecode + Action Pills */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => onSelectAndSeek(segment.index, segment.start_ms)}
            aria-label={`Seek to line ${segment.index + 1}`}
            className={`min-h-[30px] rounded-full px-2.5 text-xs font-semibold mono transition-all duration-200 active:scale-[0.97] ${
              isActive
                ? "bg-[var(--accent)] text-[var(--accent-contrast)]"
                : "bg-[var(--pill-bg)] text-[var(--ink)] hover:bg-[var(--pill-hover)]"
            }`}
          >
            {segment.index + 1}
          </button>

          <button
            type="button"
            aria-expanded={timingOpen}
            onClick={() => setTimingOpen((v) => !v)}
            title="Adjust start and end timing"
            className={`inline-flex min-h-[30px] items-center gap-1.5 rounded-full px-2.5 text-xs mono transition-colors ${
              invalidTiming
                ? "bg-[var(--danger-soft)] text-[var(--danger)]"
                : timingOpen
                  ? "bg-[var(--accent-soft)] text-[var(--accent-ink)]"
                  : "bg-[var(--pill-bg)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
            }`}
          >
            <Clock className="h-3 w-3 shrink-0" aria-hidden="true" />
            <span>
              {formatCompactTs(segment.start_ms)} - {formatCompactTs(segment.end_ms)}
            </span>
          </button>

          {segment.is_uncertain && (
            <span className="inline-flex items-center gap-1 rounded-full bg-[var(--accent-soft)] px-2 py-0.5 text-[11px] font-semibold text-[var(--accent-ink)]">
              <AlertTriangle className="h-3 w-3" aria-hidden="true" />
              Check
            </span>
          )}
          {segment.bleed_suspected && (
            <span className="rounded-full bg-[var(--danger-soft)] px-2 py-0.5 text-[11px] font-semibold text-[var(--danger)]">
              BGM
            </span>
          )}

          {hasSpeakerInfo && (
            <button
              type="button"
              aria-expanded={speakerOpen}
              onClick={() => setSpeakerOpen((v) => !v)}
              title="Edit speaker or character mapping"
              className={`inline-flex min-h-[28px] items-center gap-1 rounded-full px-2.5 text-[11px] font-medium transition-colors ${
                speakerOpen
                  ? "bg-[var(--accent-soft)] text-[var(--accent-ink)]"
                  : "bg-[var(--pill-bg)] text-[var(--ink)] hover:bg-[var(--pill-hover)]"
              }`}
            >
              <User className="h-3 w-3 shrink-0 text-[var(--accent-ink)]" aria-hidden="true" />
              <span className="mono font-semibold">{segment.speaker || "SPK"}</span>
              {mappedCharacter && (
                <span className="truncate max-w-[110px] text-[var(--ink)]">
                  · {mappedCharacter.display_name}
                </span>
              )}
              {segment.speaker_confidence != null && (
                <span className="mono text-[10px] text-[var(--ink-muted)]">
                  {Math.round(segment.speaker_confidence * 100)}%
                </span>
              )}
            </button>
          )}

          {segment.is_overlap && (
            <span className="rounded-full bg-[var(--accent-soft)] px-2 py-0.5 text-[10px] font-semibold text-[var(--accent-ink)]">
              Overlap
            </span>
          )}

          {hasEmotionInfo && (
            <button
              type="button"
              aria-expanded={emotionOpen}
              onClick={() => setEmotionOpen((v) => !v)}
              title="Edit emotion, intensity, and vocal delivery"
              className={`inline-flex min-h-[28px] items-center gap-1 rounded-full px-2.5 text-[11px] transition-colors ${
                emotionOpen
                  ? "bg-[var(--accent-soft)] text-[var(--accent-ink)] font-semibold"
                  : "bg-[var(--pill-bg)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              <Sparkles className="h-3 w-3 shrink-0 text-[var(--accent-ink)]" aria-hidden="true" />
              <span>
                {activeEmotion} · {activeIntensity.toFixed(1)} · {activeDelivery}
              </span>
              {emoMeta.manual_override && (
                <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent)]" title="Manual override" />
              )}
            </button>
          )}

          {showVoiceToolsTrigger && (
            <button
              type="button"
              onClick={() => {
                setSpeakerOpen(true);
                setEmotionOpen(true);
              }}
              className="inline-flex min-h-[28px] items-center gap-1 rounded-full bg-[var(--pill-bg)] px-2 text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink)]"
              title="Assign speaker or emotion"
            >
              <Mic className="h-3 w-3" aria-hidden="true" />
              <span>Voice</span>
            </button>
          )}
        </div>

        {/* Compact Circular Action Pills */}
        <div className="flex flex-wrap items-center gap-1">
          <button
            type="button"
            onClick={() => onPlayLoop(segment.index, segment.start_ms)}
            aria-label={`Play line ${segment.index + 1}`}
            title="Play line (Alt+R)"
            className="apple-pill flex h-8 w-8 items-center justify-center"
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => onSplit(segment.index)}
            aria-label={`Split line ${segment.index + 1}`}
            title="Split line"
            className="apple-pill flex h-8 w-8 items-center justify-center"
          >
            <Scissors className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            disabled={isLast}
            onClick={() => onMergeNext(segment.index)}
            aria-label={`Merge line ${segment.index + 1} with next`}
            title="Merge with next"
            className="apple-pill flex h-8 w-8 items-center justify-center disabled:opacity-30"
          >
            <Merge className="h-3.5 w-3.5" aria-hidden="true" />
          </button>

          {showDubControls && jobId && (
            <>
              <button
                type="button"
                onClick={handleToggleDubPreview}
                aria-label={`Preview dubbed voice for line ${segment.index + 1}`}
                title="Preview Voice"
                className={`apple-pill inline-flex h-8 items-center gap-1 px-2.5 text-[11px] ${
                  dubPlaying ? "bg-[var(--accent-soft)] text-[var(--accent-ink)]" : ""
                }`}
              >
                {dubPlaying ? (
                  <Pause className="h-3 w-3" aria-hidden="true" />
                ) : (
                  <Mic className="h-3 w-3" aria-hidden="true" />
                )}
                <span className="hidden sm:inline">{dubPlaying ? "Stop" : "Voice"}</span>
              </button>
              {onRegenerateDub && (
                <button
                  type="button"
                  disabled={regenBusy}
                  onClick={() => {
                    setRegenBusy(true);
                    Promise.resolve(onRegenerateDub(segment.seq_index)).finally(() =>
                      setRegenBusy(false),
                    );
                  }}
                  aria-label={`Regenerate TTS for line ${segment.index + 1}`}
                  title="Regenerate TTS"
                  className="apple-pill inline-flex h-8 items-center gap-1 px-2.5 text-[11px] disabled:opacity-45"
                >
                  {regenBusy ? (
                    <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                  ) : (
                    <RefreshCw className="h-3 w-3" aria-hidden="true" />
                  )}
                  <span className="hidden sm:inline">Regen</span>
                </button>
              )}
            </>
          )}

          {onAudioFeedback && (
            <>
              {isCleanConfirmed ? (
                <span className="inline-flex min-h-[32px] items-center gap-1 rounded-full bg-[var(--ok-soft)] px-2.5 text-[11px] font-semibold text-[var(--ok)]">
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
                  aria-label={`Confirm clean audio for line ${segment.index + 1}`}
                  className="min-h-[32px] rounded-full bg-[var(--ok-soft)] px-2.5 text-[11px] font-semibold text-[var(--ok)] transition-all duration-200 hover:opacity-85 active:scale-[0.97] disabled:opacity-45"
                >
                  Clean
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
                aria-label={`Drop BGM leak for line ${segment.index + 1}`}
                className="btn-danger min-h-[32px] px-2.5 text-[11px] disabled:opacity-45"
              >
                Drop
              </button>
            </>
          )}
        </div>
      </div>

      {/* Expandable Timing Nudges (hidden by default to keep cards calm and clean) */}
      {(timingOpen || invalidTiming) && (
        <div className="flex flex-wrap items-center gap-2 rounded-[12px] bg-[var(--bg)]/70 px-3 py-2 text-xs mono">
          <div className="inline-flex items-center rounded-full bg-[var(--pill-bg)] p-0.5">
            <button
              type="button"
              onClick={() => onNudge(segment.index, "start_ms", -100)}
              aria-label={`Shift line ${segment.index + 1} start minus 100ms`}
              className="rounded-full px-2 py-1 text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink)]"
            >
              -100
            </button>
            <input
              key={`s-${segment.index}-${segment.start_ms}`}
              aria-label={`Line ${segment.index + 1} start time`}
              defaultValue={formatSrtTs(segment.start_ms)}
              onBlur={(e) => {
                const v = parseMs(e.target.value);
                if (v !== null) onUpdate(segment.index, { start_ms: v, start_time: v / 1000 });
              }}
              className={`w-24 bg-transparent px-1 py-0.5 text-center text-[11px] ${
                invalidTiming ? "text-[var(--danger)]" : "text-[var(--ink)]"
              }`}
            />
            <button
              type="button"
              onClick={() => onNudge(segment.index, "start_ms", 100)}
              aria-label={`Shift line ${segment.index + 1} start plus 100ms`}
              className="rounded-full px-2 py-1 text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink)]"
            >
              +100
            </button>
          </div>

          <span className="text-[var(--ink-muted)]">to</span>

          <div className="inline-flex items-center rounded-full bg-[var(--pill-bg)] p-0.5">
            <button
              type="button"
              onClick={() => onNudge(segment.index, "end_ms", -100)}
              aria-label={`Shift line ${segment.index + 1} end minus 100ms`}
              className="rounded-full px-2 py-1 text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink)]"
            >
              -100
            </button>
            <input
              key={`e-${segment.index}-${segment.end_ms}`}
              aria-label={`Line ${segment.index + 1} end time`}
              defaultValue={formatSrtTs(segment.end_ms)}
              onBlur={(e) => {
                const v = parseMs(e.target.value);
                if (v !== null) onUpdate(segment.index, { end_ms: v, end_time: v / 1000 });
              }}
              className={`w-24 bg-transparent px-1 py-0.5 text-center text-[11px] ${
                invalidTiming ? "text-[var(--danger)]" : "text-[var(--ink)]"
              }`}
            />
            <button
              type="button"
              onClick={() => onNudge(segment.index, "end_ms", 100)}
              aria-label={`Shift line ${segment.index + 1} end plus 100ms`}
              className="rounded-full px-2 py-1 text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink)]"
            >
              +100
            </button>
          </div>
        </div>
      )}

      {/* Expandable Inline Speaker & Character Selector */}
      {speakerOpen && (
        <div className="flex flex-wrap items-center gap-2 rounded-[12px] bg-[var(--bg)]/70 px-3 py-2 text-xs">
          <label className="inline-flex items-center gap-1.5">
            <span className="text-[11px] font-medium text-[var(--ink-muted)]">Speaker</span>
            <select
              aria-label={`Speaker for line ${segment.index + 1}`}
              value={segment.speaker || ""}
              onChange={(e) => {
                const nextSpk = e.target.value || null;
                const matchedEp = episodeSpeakers.find((es) => es.speaker_id === nextSpk);
                onUpdate(segment.index, {
                  speaker: nextSpk,
                  character_id: matchedEp?.character_id ?? segment.character_id ?? null,
                });
              }}
              className="apple-input min-h-[32px] px-2.5 text-xs mono"
            >
              <option value="">Unassigned</option>
              {speakerOptions.map((spk) => (
                <option key={spk} value={spk}>
                  {spk}
                </option>
              ))}
            </select>
          </label>

          <label className="inline-flex items-center gap-1.5">
            <span className="text-[11px] font-medium text-[var(--ink-muted)]">Character</span>
            <select
              aria-label={`Character for line ${segment.index + 1}`}
              value={segment.character_id || ""}
              onChange={(e) =>
                onUpdate(segment.index, { character_id: e.target.value || null })
              }
              className="apple-input min-h-[32px] px-2.5 text-xs"
            >
              <option value="">Auto / None</option>
              {characters.map((ch) => (
                <option key={ch.id} value={ch.id}>
                  {ch.display_name}
                </option>
              ))}
            </select>
          </label>
        </div>
      )}

      {/* Expandable Inline Emotion & Delivery Editor */}
      {emotionOpen && (
        <div className="flex flex-wrap items-center gap-2.5 rounded-[12px] bg-[var(--bg)]/70 px-3 py-2 text-xs">
          <label className="inline-flex items-center gap-1.5">
            <span className="text-[11px] font-medium text-[var(--ink-muted)]">Emotion</span>
            <select
              aria-label={`Emotion for line ${segment.index + 1}`}
              value={activeEmotion}
              onChange={(e) => updateEmotion({ emotion: e.target.value })}
              className="apple-input min-h-[32px] px-2.5 text-xs capitalize"
            >
              {CANONICAL_EMOTIONS.map((em) => (
                <option key={em} value={em}>
                  {em}
                </option>
              ))}
            </select>
          </label>

          <label className="inline-flex items-center gap-1.5">
            <span className="text-[11px] font-medium text-[var(--ink-muted)]">Delivery</span>
            <select
              aria-label={`Delivery for line ${segment.index + 1}`}
              value={activeDelivery}
              onChange={(e) => updateEmotion({ delivery: e.target.value })}
              className="apple-input min-h-[32px] px-2.5 text-xs capitalize"
            >
              {CANONICAL_DELIVERIES.map((del) => (
                <option key={del} value={del}>
                  {del}
                </option>
              ))}
            </select>
          </label>

          <label className="inline-flex items-center gap-2">
            <span className="text-[11px] font-medium text-[var(--ink-muted)]">
              Intensity <span className="mono">{activeIntensity.toFixed(2)}</span>
            </span>
            <input
              aria-label={`Emotion intensity for line ${segment.index + 1}`}
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={activeIntensity}
              onChange={(e) => updateEmotion({ intensity: Number(e.target.value) })}
              className="w-24 accent-[var(--accent)]"
            />
          </label>

          {emoMeta.manual_override && (
            <span className="rounded-full bg-[var(--accent-soft)] px-2 py-0.5 text-[10px] font-semibold text-[var(--accent-ink)]">
              Manual Override
            </span>
          )}
        </div>
      )}

      {/* Quiet Source Line (no nested wireframe box) */}
      <div className="space-y-1">
        <div className="flex items-start justify-between gap-2 px-1">
          <p className="text-xs text-[var(--ink-muted)] select-text leading-relaxed">
            {segment.zh_text || "-"}
          </p>
          {hasCandidates && (
            <button
              type="button"
              aria-expanded={inspectOpen}
              onClick={() => setInspectOpen((v) => !v)}
              className="shrink-0 inline-flex items-center gap-0.5 text-[11px] font-medium text-[var(--accent-ink)] hover:underline"
            >
              {inspectOpen ? (
                <ChevronDown className="h-3 w-3" aria-hidden="true" />
              ) : (
                <ChevronRight className="h-3 w-3" aria-hidden="true" />
              )}
              ASR
            </button>
          )}
        </div>

        {inspectOpen && cands && (
          <div className="rounded-[12px] bg-[var(--bg)]/80 p-2.5 text-[11px] space-y-1 mono">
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

      {/* Primary Editable Translation Field */}
      <div className="space-y-1">
        <div className="flex items-center justify-between px-1 text-[11px]">
          <label htmlFor={`seg-id-input-${segment.index}`} className="font-medium text-[var(--ink-muted)]">
            {targetLabel}
          </label>
          <span className={`mono ${overLimit ? "font-semibold text-[var(--danger)]" : "text-[var(--ink-muted)]"}`}>
            {maxLineLen}/{maxCharsPerLine}
          </span>
        </div>
        <textarea
          id={`seg-id-input-${segment.index}`}
          rows={Math.max(1, lines.length)}
          value={segment.id_text}
          onFocus={() => onSelectAndSeek(segment.index, segment.start_ms)}
          onChange={(e) => onUpdate(segment.index, { id_text: e.target.value, edited: true })}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              onCommitAndAdvance(segment.index);
            }
          }}
          className={`w-full rounded-[14px] px-3.5 py-2.5 text-sm leading-snug transition-shadow duration-150 ${
            isActive
              ? "bg-[var(--surface)] text-[var(--ink)] ring-1 ring-inset ring-[var(--specular)]"
              : "bg-[var(--surface-2)] text-[var(--ink)]"
          } ${overLimit ? "ring-2 ring-[var(--danger)]" : ""}`}
        />
      </div>
    </article>
  );
});
