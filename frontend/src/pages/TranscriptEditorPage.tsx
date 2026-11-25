import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCheck,
  CheckCircle2,
  ChevronDown,
  Code2,
  Download,
  Film,
  Loader2,
  Pause,
  Play,
  Repeat,
  RotateCcw,
  RotateCw,
  Save,
  Scissors,
  Search,
  Table2,
  Volume2,
  X,
} from "lucide-react";
import { api, formatMs } from "../api";
import { SegmentRow } from "../components/SegmentRow";
import type { HardsubProgress, HardsubStyle, HitlSegment, JobRecord, SegmentsResponse } from "../types";

interface Props {
  jobs: JobRecord[];
  jobId: string | null;
  onSelectJob: (id: string) => void;
  onRefresh?: () => void;
  hardsubProgress?: HardsubProgress | null;
}

type EditorMode = "table" | "raw";
type FilterMode = "all" | "uncertain" | "over_limit" | "edited";

const PAGE_SIZE = 50;

export function TranscriptEditorPage({ jobs, jobId, onSelectJob, onRefresh, hardsubProgress }: Props) {
  const activeJobId = jobId || jobs[0]?.id || null;
  const [meta, setMeta] = useState<SegmentsResponse | null>(null);
  const [segments, setSegments] = useState<HitlSegment[]>([]);
  const [dirty, setDirty] = useState(false);
  const [structuralChange, setStructuralChange] = useState(false);

  // Editor mode & filters
  const [editorMode, setEditorMode] = useState<EditorMode>("table");
  const [filterMode, setFilterMode] = useState<FilterMode>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [page, setPage] = useState(0);

  // Media preview & overlay state
  const videoRef = useRef<HTMLVideoElement>(null);
  const audioRef = useRef<HTMLAudioElement>(null);
  const [audioFallback, setAudioFallback] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [loopActive, setLoopActive] = useState(false);
  const [followPlayhead, setFollowPlayhead] = useState(true);
  const [bilingualOverlay, setBilingualOverlay] = useState(false);
  const [currentTimeMs, setCurrentTimeMs] = useState(0);
  const [activeIndex, setActiveIndex] = useState<number>(0);
  const [autoSaveState, setAutoSaveState] = useState<"idle" | "saving" | "saved">("idle");

  // Raw SRT editor & Find/Replace state
  const [rawSrt, setRawSrt] = useState("");
  const [rawLang, setRawLang] = useState<"id" | "bilingual">("id");
  const [rawError, setRawError] = useState<{ line_number?: number; message: string } | null>(null);
  const [findText, setFindText] = useState("");
  const [replaceText, setReplaceText] = useState("");
  const [caseSensitive, setCaseSensitive] = useState(false);

  // Popovers & modals
  const [exportMenuOpen, setExportMenuOpen] = useState(false);
  const [approveModalOpen, setApproveModalOpen] = useState(false);
  const [previewMp4Open, setPreviewMp4Open] = useState(false);
  const [approveMode, setApproveMode] = useState<"none" | "id" | "bilingual">("id");
  const [approveFontSize, setApproveFontSize] = useState<number>(54);
  const [approveMarginVPct, setApproveMarginVPct] = useState<number>(12);

  // Async action states
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [approving, setApproving] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const maxChars = meta?.max_chars_per_line || 42;

  const getMediaEl = useCallback((): HTMLMediaElement | null => {
    return audioFallback ? audioRef.current : videoRef.current;
  }, [audioFallback]);

  const loadJobSegments = useCallback(async (id: string) => {
    setLoading(true);
    setError(null);
    setRawError(null);
    try {
      const res = await api.getSegments(id);
      setMeta(res);
      setSegments(res.segments);
      setDirty(false);
      setStructuralChange(false);
      setApproveMode(res.hardsub_mode || "id");
      setBilingualOverlay(res.hardsub_mode === "bilingual");
      const isVertical = (res.video_height || 1080) > (res.video_width || 1920);
      setApproveFontSize(res.hardsub_style?.font_size ?? (isVertical ? 46 : 54));
      const savedPct =
        res.hardsub_style?.margin_v_pct ??
        (res.hardsub_style?.margin_v != null
          ? Math.max(2, Math.min(30, Math.round((res.hardsub_style.margin_v / 1080) * 100)))
          : 12);
      setApproveMarginVPct(savedPct);
      setAudioFallback(false);
      setPage(0);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!activeJobId) return;
    setStatusMsg(null);
    setPreviewMp4Open(false);
    loadJobSegments(activeJobId);
  }, [activeJobId, loadJobSegments]);

  // Warn before closing tab with unsaved edits
  useEffect(() => {
    if (!dirty) {
      window.onbeforeunload = null;
      return;
    }
    window.onbeforeunload = (e) => {
      e.preventDefault();
      return "";
    };
    return () => {
      window.onbeforeunload = null;
    };
  }, [dirty]);

  // Poll job metadata while rendering_hardsub
  useEffect(() => {
    if (!activeJobId || meta?.status !== "rendering_hardsub") return;
    const timer = window.setInterval(() => {
      api
        .getSegments(activeJobId)
        .then((res) => {
          setMeta(res);
          if (res.status !== "rendering_hardsub") {
            onRefresh?.();
          }
        })
        .catch(() => {});
    }, 2000);
    return () => window.clearInterval(timer);
  }, [activeJobId, meta?.status, onRefresh]);

  // Load raw SRT whenever switching to Raw mode or changing lang
  useEffect(() => {
    if (!activeJobId || editorMode !== "raw") return;
    setRawError(null);
    api
      .getRawSubtitles(activeJobId, "srt", rawLang)
      .then((res) => setRawSrt(res.content))
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, [activeJobId, editorMode, rawLang]);

  // Sync media playback rate
  useEffect(() => {
    const el = getMediaEl();
    if (el) el.playbackRate = playbackRate;
  }, [playbackRate, getMediaEl]);

  const seekToMs = useCallback(
    (ms: number, autoPlay = false) => {
      const el = getMediaEl();
      if (!el) return;
      el.currentTime = Math.max(0, ms / 1000);
      setCurrentTimeMs(ms);
      if (autoPlay) {
        el.play().catch(() => {});
      }
    },
    [getMediaEl],
  );

  const handleTimeUpdate = useCallback(() => {
    const el = getMediaEl();
    if (!el) return;
    const ms = Math.round(el.currentTime * 1000);
    setCurrentTimeMs(ms);

    if (loopActive) {
      const seg = segments[activeIndex];
      if (seg && ms >= seg.end_ms) {
        el.currentTime = Math.max(0, seg.start_ms / 1000);
        return;
      }
    }

    if (followPlayhead && isPlaying) {
      const playingSeg = segments.find((s) => ms >= s.start_ms && ms <= s.end_ms);
      if (playingSeg && playingSeg.index !== activeIndex) {
        setActiveIndex(playingSeg.index);
        const targetPage = Math.floor(playingSeg.index / PAGE_SIZE);
        setPage((prev) => (prev === targetPage ? prev : targetPage));
        window.requestAnimationFrame(() => {
          document.getElementById(`seg-row-${playingSeg.index}`)?.scrollIntoView({
            behavior: "smooth",
            block: "nearest",
          });
        });
      }
    }
  }, [getMediaEl, loopActive, followPlayhead, isPlaying, segments, activeIndex]);

  // Active segment synced to current video time for live overlay
  const overlaySegment = useMemo(() => {
    return (
      segments.find((s) => currentTimeMs >= s.start_ms && currentTimeMs <= s.end_ms) ||
      null
    );
  }, [segments, currentTimeMs]);

  const handleSelectAndSeek = useCallback(
    (idx: number, startMs: number) => {
      setActiveIndex(idx);
      seekToMs(startMs, false);
    },
    [seekToMs],
  );

  const handlePlayLoop = useCallback(
    (idx: number, startMs: number) => {
      setActiveIndex(idx);
      seekToMs(startMs, true);
    },
    [seekToMs],
  );

  const handleUpdate = useCallback((idx: number, patch: Partial<HitlSegment>) => {
    setSegments((prev) =>
      prev.map((s) => (s.index === idx ? { ...s, ...patch, edited: true } : s)),
    );
    setDirty(true);
  }, []);

  const handleShiftAll = useCallback((deltaMs: number) => {
    setSegments((prev) =>
      prev.map((s) => {
        const nextStart = Math.max(0, s.start_ms + deltaMs);
        const nextEnd = Math.max(nextStart + 80, s.end_ms + deltaMs);
        return {
          ...s,
          start_ms: nextStart,
          end_ms: nextEnd,
          start_time: nextStart / 1000,
          end_time: nextEnd / 1000,
          edited: true,
        };
      }),
    );
    setDirty(true);
    setStatusMsg(`Shifted all subtitle timestamps by ${deltaMs > 0 ? `+${deltaMs}` : deltaMs}ms.`);
  }, []);

  const handleNudge = useCallback((idx: number, field: "start_ms" | "end_ms", deltaMs: number) => {
    setSegments((prev) =>
      prev.map((s) => {
        if (s.index !== idx) return s;
        const nextVal = Math.max(0, s[field] + deltaMs);
        if (field === "start_ms") {
          const safeStart = Math.min(nextVal, Math.max(0, s.end_ms - 80));
          return { ...s, start_ms: safeStart, start_time: safeStart / 1000, edited: true };
        }
        const safeEnd = Math.max(s.start_ms + 80, nextVal);
        return { ...s, end_ms: safeEnd, end_time: safeEnd / 1000, edited: true };
      }),
    );
    setDirty(true);
  }, []);

  const handleSplit = useCallback(
    (idx: number, splitAtMs?: number) => {
      setSegments((prev) => {
        const seg = prev[idx];
        if (!seg) return prev;
        const defaultMid = Math.max(seg.start_ms + 80, Math.round((seg.start_ms + seg.end_ms) / 2));
        const midMs =
          splitAtMs !== undefined && splitAtMs > seg.start_ms + 100 && splitAtMs < seg.end_ms - 100
            ? Math.round(splitAtMs)
            : defaultMid;
        const ratio = Math.max(0.1, Math.min(0.9, (midMs - seg.start_ms) / Math.max(1, seg.end_ms - seg.start_ms)));
        const words = seg.id_text.split(" ");
        const splitW = Math.max(1, Math.min(words.length - 1, Math.round(words.length * ratio)));
        const firstId = words.length > 1 ? words.slice(0, splitW).join(" ") : seg.id_text;
        const secondId = words.length > 1 ? words.slice(splitW).join(" ") : "";
        const zhMid = Math.max(1, Math.round(seg.zh_text.length * ratio));

        const first: HitlSegment = {
          ...seg,
          end_ms: midMs,
          end_time: midMs / 1000,
          zh_text: seg.zh_text.slice(0, zhMid),
          id_text: firstId,
          edited: true,
        };
        const second: HitlSegment = {
          ...seg,
          start_ms: midMs,
          start_time: midMs / 1000,
          end_ms: Math.max(midMs + 80, seg.end_ms),
          end_time: Math.max(midMs + 80, seg.end_ms) / 1000,
          zh_text: seg.zh_text.slice(zhMid),
          id_text: secondId,
          edited: true,
        };
        return [...prev.slice(0, idx), first, second, ...prev.slice(idx + 1)].map((s, i) => ({
          ...s,
          index: i,
          seq_index: i,
        }));
      });
      setDirty(true);
      setStructuralChange(true);
    },
    [],
  );

  const handleCommitAndAdvance = useCallback(
    (idx: number) => {
      const nextIdx = Math.min(segments.length - 1, idx + 1);
      const nextSeg = segments[nextIdx];
      if (!nextSeg || nextIdx === idx) return;
      setActiveIndex(nextIdx);
      const targetPage = Math.floor(nextIdx / PAGE_SIZE);
      setPage(targetPage);
      seekToMs(nextSeg.start_ms, true);
      window.setTimeout(() => {
        const el = document.getElementById(`seg-id-input-${nextIdx}`) as HTMLTextAreaElement | null;
        if (el) {
          el.focus();
          el.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      }, 30);
    },
    [segments, seekToMs],
  );

  const handleMergeNext = useCallback((idx: number) => {
    setSegments((prev) => {
      if (idx >= prev.length - 1) return prev;
      const a = prev[idx];
      const b = prev[idx + 1];
      const merged: HitlSegment = {
        ...a,
        end_ms: Math.max(a.start_ms + 80, b.end_ms),
        end_time: Math.max(a.start_ms + 80, b.end_ms) / 1000,
        zh_text: `${a.zh_text}${b.zh_text}`,
        id_text: `${a.id_text} ${b.id_text}`.trim(),
        is_uncertain: a.is_uncertain || b.is_uncertain,
        bleed_suspected: a.bleed_suspected || b.bleed_suspected,
        edited: true,
      };
      return [...prev.slice(0, idx), merged, ...prev.slice(idx + 2)].map((s, i) => ({
        ...s,
        index: i,
        seq_index: i,
      }));
    });
    setDirty(true);
    setStructuralChange(true);
  }, []);

  const handleSaveDraft = useCallback(async () => {
    if (!activeJobId || segments.length === 0) return;
    setSaving(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await api.patchSegments(
        activeJobId,
        segments.map((s) => ({
          id: s.id,
          seq_index: s.index,
          index: s.index,
          start_ms: s.start_ms,
          end_ms: s.end_ms,
          zh_text: s.zh_text,
          id_text: s.id_text,
          speaker: s.speaker,
          emotion: s.emotion,
          is_uncertain: s.is_uncertain,
          bleed_suspected: s.bleed_suspected,
          edited: s.edited,
          asr_candidates: s.asr_candidates as Record<string, unknown> | undefined,
        })),
        maxChars,
        structuralChange,
      );
      setMeta(res);
      setSegments(res.segments);
      setDirty(false);
      setStructuralChange(false);
      setAutoSaveState("saved");
      setStatusMsg("Draft saved to SQLite & subtitle files regenerated.");
    } catch (err) {
      setAutoSaveState("idle");
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }, [activeJobId, segments, maxChars, structuralChange]);

  // Auto-save edits with 800ms debounce in Table View
  useEffect(() => {
    if (!dirty || editorMode !== "table" || !activeJobId || saving) return;
    setAutoSaveState("saving");
    const timer = window.setTimeout(() => {
      handleSaveDraft();
    }, 800);
    return () => window.clearTimeout(timer);
  }, [dirty, segments, editorMode, activeJobId, saving, handleSaveDraft]);

  const handleSmoothTiming = async () => {
    if (!activeJobId) return;
    setSaving(true);
    setError(null);
    setStatusMsg(null);
    try {
      if (dirty) {
        await handleSaveDraft();
      }
      const res = await api.smoothTiming(activeJobId);
      setMeta(res);
      setSegments(res.segments);
      setDirty(false);
      setStructuralChange(false);
      setStatusMsg("Applied natural subtitle reading-speed timing (min 1.1s / 17 CPS / smooth linger).");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const handleAudioFeedback = useCallback(
    async (seqIndex: number, decision: "bgm_leak" | "clean_audio") => {
      if (!activeJobId) return;
      setSaving(true);
      setError(null);
      setStatusMsg(null);
      try {
        const res = await api.submitAudioFeedback(activeJobId, seqIndex, decision);
        setMeta(res);
        setSegments(res.segments);
        setDirty(false);
        setStructuralChange(false);
        const total = res.learner_feedback?.total_feedback_examples ?? 1;
        setStatusMsg(
          decision === "bgm_leak"
            ? `Dropped segment #${seqIndex + 1} as BGM Leak & trained Laya Learner (${total} explicit examples).`
            : `Confirmed segment #${seqIndex + 1} as Clean Audio & trained Laya Learner (${total} explicit examples).`,
        );
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setSaving(false);
      }
    },
    [activeJobId],
  );

  const handleApproveConfirm = async () => {
    if (!activeJobId) return;
    setApproving(true);
    setError(null);
    setStatusMsg(null);
    try {
      if (dirty) {
        await handleSaveDraft();
      }
      const style: HardsubStyle = {
        font_size: approveFontSize,
        margin_v_pct: approveMarginVPct,
        margin_v: Math.round((approveMarginVPct / 100) * 1080),
      };
      const res = await api.approveJob(activeJobId, {
        hardsub_mode: approveMode,
        style,
      });
      setApproveModalOpen(false);
      const refreshed = await api.getSegments(activeJobId);
      setMeta(refreshed);
      setSegments(refreshed.segments);
      onRefresh?.();
      setStatusMsg(
        res.job.status === "rendering_hardsub"
          ? `Approved! FFmpeg libx264 (CRF 18) hardsub rendering started (${approveMode}).`
          : "Approved! Final subtitles exported and job completed.",
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setApproving(false);
    }
  };

  // Raw SRT Find & Replace helpers
  const findMatches = useMemo(() => {
    if (!findText) return 0;
    const escaped = findText.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const re = new RegExp(escaped, caseSensitive ? "g" : "gi");
    return (rawSrt.match(re) || []).length;
  }, [rawSrt, findText, caseSensitive]);

  const handleReplaceNext = () => {
    if (!findText) return;
    const escaped = findText.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const re = new RegExp(escaped, caseSensitive ? "" : "i");
    setRawSrt((prev) => prev.replace(re, replaceText));
  };

  const handleReplaceAll = () => {
    if (!findText) return;
    const escaped = findText.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const re = new RegExp(escaped, caseSensitive ? "g" : "gi");
    setRawSrt((prev) => prev.replace(re, replaceText));
  };

  const handleApplyRawSrt = async () => {
    if (!activeJobId) return;
    setSaving(true);
    setRawError(null);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await api.putRawSubtitles(activeJobId, rawSrt, rawLang);
      if (!res.ok) {
        setRawError({ line_number: res.line_number, message: res.message });
      } else {
        setMeta(res.data);
        setSegments(res.data.segments);
        setDirty(false);
        setStructuralChange(false);
        setStatusMsg("Raw SRT parsed & synced cleanly to Table View and SQLite.");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  // Filter counts & filtered segments
  const counts = useMemo(() => {
    let uncertain = 0;
    let overLimit = 0;
    let edited = 0;
    for (const s of segments) {
      if (s.is_uncertain || s.bleed_suspected) uncertain++;
      if ((s.id_text || "").split("\n").some((l) => l.length > maxChars)) overLimit++;
      if (s.edited) edited++;
    }
    return { all: segments.length, uncertain, overLimit, edited };
  }, [segments, maxChars]);

  const filteredSegments = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return segments.filter((s) => {
      if (filterMode === "uncertain" && !(s.is_uncertain || s.bleed_suspected)) return false;
      if (filterMode === "over_limit" && !(s.id_text || "").split("\n").some((l) => l.length > maxChars))
        return false;
      if (filterMode === "edited" && !s.edited) return false;
      if (q && !s.zh_text.toLowerCase().includes(q) && !s.id_text.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [segments, filterMode, searchQuery, maxChars]);

  const totalPages = Math.max(1, Math.ceil(filteredSegments.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages - 1);
  const pagedSegments = filteredSegments.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);

  // Keyboard shortcuts (active in Table View)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        if (editorMode === "table") handleSaveDraft();
        else handleApplyRawSrt();
        return;
      }
      if (editorMode !== "table") return;

      // Space toggles Play/Pause when focus is outside text inputs
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (e.code === "Space" && tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") {
        e.preventDefault();
        const el = getMediaEl();
        if (el) {
          if (el.paused) el.play().catch(() => {});
          else el.pause();
        }
        return;
      }

      if (e.altKey && e.key.toLowerCase() === "r") {
        e.preventDefault();
        const seg = segments[activeIndex];
        if (seg) seekToMs(seg.start_ms, true);
      } else if (e.altKey && e.key === "ArrowDown") {
        e.preventDefault();
        const nextIdx = Math.min(segments.length - 1, activeIndex + 1);
        const seg = segments[nextIdx];
        if (seg) {
          setActiveIndex(nextIdx);
          seekToMs(seg.start_ms, false);
          document.getElementById(`seg-row-${nextIdx}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      } else if (e.altKey && e.key === "ArrowUp") {
        e.preventDefault();
        const prevIdx = Math.max(0, activeIndex - 1);
        const seg = segments[prevIdx];
        if (seg) {
          setActiveIndex(prevIdx);
          seekToMs(seg.start_ms, false);
          document.getElementById(`seg-row-${prevIdx}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      } else if (e.altKey && e.key.toLowerCase() === "n") {
        e.preventDefault();
        const nextFlagged =
          segments.find((s) => s.index > activeIndex && (s.is_uncertain || s.bleed_suspected)) ||
          segments.find((s) => s.is_uncertain || s.bleed_suspected);
        if (nextFlagged) {
          setActiveIndex(nextFlagged.index);
          setPage(Math.floor(nextFlagged.index / PAGE_SIZE));
          seekToMs(nextFlagged.start_ms, false);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [editorMode, segments, activeIndex, handleSaveDraft, seekToMs]);

  // Escape closes modals & menus (R-26, R-32)
  useEffect(() => {
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (approveModalOpen) setApproveModalOpen(false);
        if (exportMenuOpen) setExportMenuOpen(false);
      }
    };
    window.addEventListener("keydown", onEsc);
    return () => window.removeEventListener("keydown", onEsc);
  }, [approveModalOpen, exportMenuOpen]);

  const liveProgress =
    hardsubProgress && hardsubProgress.job_id === activeJobId && hardsubProgress.active
      ? hardsubProgress
      : null;

  const isRendering = meta?.status === "rendering_hardsub";

  return (
    <div className="space-y-4">
      {/* 1. Sticky Top Action Bar */}
      <div className="sticky top-[57px] z-20 flex flex-wrap items-center justify-between gap-2.5 studio-card p-3">
        <div className="flex flex-wrap items-center gap-2">
          <label htmlFor="editor-job-select" className="sr-only">
            Select job
          </label>
          <select
            id="editor-job-select"
            value={activeJobId || ""}
            onChange={(e) => onSelectJob(e.target.value)}
            className="studio-input min-h-[40px] max-w-[240px] px-2.5 text-xs font-medium"
          >
            {jobs.length === 0 ? (
              <option value="">No jobs</option>
            ) : (
              jobs.map((j) => (
                <option key={j.id} value={j.id}>
                  {j.filename} ({j.status})
                </option>
              ))
            )}
          </select>

          {meta && (
            <span
              className={`rounded border px-2 py-0.5 text-xs font-semibold ${
                meta.status === "completed"
                  ? "border-[var(--ok)] bg-[var(--ok-soft)] text-[var(--ok)]"
                  : "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent-ink)]"
              }`}
            >
              {meta.status === "rendering_hardsub" && liveProgress
                ? `Burning ${liveProgress.percent.toFixed(0)}%`
                : meta.status.replace("_", " ")}
            </span>
          )}

          {autoSaveState === "saving" ? (
            <span className="text-xs text-[var(--ink-muted)] mono">Saving...</span>
          ) : dirty ? (
            <span className="text-xs font-medium text-[var(--accent-ink)]">Unsaved</span>
          ) : autoSaveState === "saved" ? (
            <span className="text-xs font-medium text-[var(--ok)]">Saved</span>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={saving || segments.length === 0}
            onClick={handleSmoothTiming}
            title="Smooth short subtitle durations to comfortable reading pace (~17 CPS)"
            className="btn-secondary min-h-[40px] px-3 text-xs disabled:opacity-45"
          >
            Smooth Timing
          </button>

          <button
            type="button"
            disabled={saving || segments.length === 0}
            onClick={editorMode === "raw" ? handleApplyRawSrt : handleSaveDraft}
            className="btn-secondary inline-flex min-h-[40px] items-center gap-1.5 px-3 text-xs disabled:opacity-45"
          >
            <Save className="h-3.5 w-3.5" aria-hidden="true" />
            {saving ? "Saving..." : "Save"}
          </button>

          {activeJobId && (
            <div className="relative">
              <button
                type="button"
                aria-expanded={exportMenuOpen}
                aria-haspopup="menu"
                onClick={() => setExportMenuOpen((v) => !v)}
                className="btn-secondary inline-flex min-h-[40px] items-center gap-1.5 px-3 text-xs"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Subtitles
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
              {exportMenuOpen && (
                <div
                  role="menu"
                  className="absolute right-0 mt-1 w-48 studio-card p-1 shadow-xl z-30 text-xs"
                >
                  <a
                    role="menuitem"
                    href={api.exportUrl(activeJobId, "srt_id")}
                    onClick={() => setExportMenuOpen(false)}
                    className="block rounded px-3 py-2 hover:bg-[var(--surface-2)]"
                  >
                    Translation (.srt)
                  </a>
                  <a
                    role="menuitem"
                    href={api.exportUrl(activeJobId, "srt_bilingual")}
                    onClick={() => setExportMenuOpen(false)}
                    className="block rounded px-3 py-2 hover:bg-[var(--surface-2)]"
                  >
                    Bilingual (.srt)
                  </a>
                  <a
                    role="menuitem"
                    href={api.exportUrl(activeJobId, "vtt_id")}
                    onClick={() => setExportMenuOpen(false)}
                    className="block rounded px-3 py-2 hover:bg-[var(--surface-2)]"
                  >
                    WebVTT (.vtt)
                  </a>
                  <a
                    role="menuitem"
                    href={api.exportUrl(activeJobId, "ass_final")}
                    onClick={() => setExportMenuOpen(false)}
                    className="block rounded px-3 py-2 hover:bg-[var(--surface-2)]"
                  >
                    Styled Fansub (.ass)
                  </a>
                  <a
                    role="menuitem"
                    href={api.exportUrl(activeJobId, "srt_zh")}
                    onClick={() => setExportMenuOpen(false)}
                    className="block rounded px-3 py-2 text-[var(--ink-muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)]"
                  >
                    Source Chinese (.srt)
                  </a>
                </div>
              )}
            </div>
          )}

          <button
            type="button"
            disabled={!activeJobId || segments.length === 0 || isRendering || approving}
            onClick={() => setApproveModalOpen(true)}
            className="btn-primary inline-flex min-h-[40px] items-center gap-1.5 px-3.5 text-xs disabled:opacity-45"
          >
            <CheckCheck className="h-3.5 w-3.5" aria-hidden="true" />
            Burn Hardsub
          </button>
        </div>
      </div>

      {/* Live Hardsub Progress Banner */}
      {isRendering && (
        <div role="status" className="studio-card border-[var(--accent)] p-4 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="flex items-center gap-2 font-semibold text-[var(--accent-ink)]">
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              Burning Hardsub ({liveProgress?.encoder || "libx264"})...
            </span>
            <span className="mono text-[var(--ink-muted)]">
              {liveProgress ? `${liveProgress.percent.toFixed(1)}%` : "Initializing..."}
              {liveProgress?.fps ? ` / ${liveProgress.fps} fps` : ""}
              {liveProgress?.speed ? ` / ${liveProgress.speed}` : ""}
              {liveProgress?.eta_sec != null ? ` / ETA ${liveProgress.eta_sec}s` : ""}
            </span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--surface-2)]">
            <div
              className="h-full bg-[var(--accent)] transition-all"
              style={{ width: `${liveProgress?.percent ?? 8}%` }}
            />
          </div>
        </div>
      )}

      {/* Hardsub Ready Bar */}
      {activeJobId && meta?.hardsub_ready && !isRendering && (
        <div className="studio-card flex flex-wrap items-center justify-between gap-3 border-[var(--ok)] p-3 text-xs">
          <div className="flex items-center gap-2 font-semibold text-[var(--ok)] min-w-0">
            <Film className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="truncate">Ready: {meta.hardsub_filename}</span>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setPreviewMp4Open((v) => !v)}
              className="btn-secondary min-h-[38px] px-3 text-xs"
            >
              {previewMp4Open ? "Hide Preview" : "Preview MP4"}
            </button>
            <a
              href={api.outputVideoUrl(activeJobId, true)}
              download={meta.hardsub_filename || undefined}
              className="btn-primary inline-flex min-h-[38px] items-center gap-1.5 px-3.5 text-xs"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              Download MP4
            </a>
          </div>
        </div>
      )}

      {previewMp4Open && activeJobId && meta?.hardsub_ready && (
        <div className="studio-card p-3">
          <video
            key={`rendered-${activeJobId}-${meta.hardsub_filename}`}
            controls
            className="w-full max-h-[420px] rounded bg-black"
            src={api.outputVideoUrl(activeJobId, false)}
          />
        </div>
      )}

      {statusMsg && (
        <div
          role="status"
          className="flex items-center gap-2 rounded-lg border border-[var(--ok)] bg-[var(--ok-soft)] px-3.5 py-2.5 text-xs text-[var(--ok)]"
        >
          <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{statusMsg}</span>
        </div>
      )}
      {error && (
        <div
          role="alert"
          className="rounded-lg border border-[var(--danger)] bg-[var(--danger-soft)] px-3.5 py-2.5 text-xs text-[var(--danger)]"
        >
          {error}
        </div>
      )}

      {!activeJobId ? (
        <div className="studio-card py-14 text-center text-sm text-[var(--ink-muted)]">
          No job selected. Queue a video in Jobs first.
        </div>
      ) : (
        /* Split Workspace: Video Stage + Subtitle Editor */
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-12 items-start">
          {/* Left: Video Stage */}
          <div className="xl:col-span-6 xl:sticky xl:top-[128px] studio-card p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2">
                <h2 className="font-semibold">Video</h2>
                <span className="rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-0.5 mono text-xs text-[var(--accent-ink)]">
                  {formatMs(currentTimeMs).slice(3)}
                </span>
              </div>
              <div className="flex items-center gap-3 text-[var(--ink-muted)]">
                <label className="inline-flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={followPlayhead}
                    onChange={(e) => setFollowPlayhead(e.target.checked)}
                    className="h-3.5 w-3.5 accent-[var(--accent)]"
                  />
                  Follow
                </label>
                <label className="inline-flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={bilingualOverlay}
                    onChange={(e) => setBilingualOverlay(e.target.checked)}
                    className="h-3.5 w-3.5 accent-[var(--accent)]"
                  />
                  Bilingual
                </label>
              </div>
            </div>

            {!audioFallback ? (
              <div className="relative overflow-hidden rounded-lg bg-black border border-[var(--border)] aspect-video">
                <video
                  ref={videoRef}
                  key={`src-vid-${activeJobId}`}
                  src={api.mediaUrl(activeJobId)}
                  controls
                  onTimeUpdate={handleTimeUpdate}
                  onPlay={() => setIsPlaying(true)}
                  onPause={() => setIsPlaying(false)}
                  onError={() => setAudioFallback(true)}
                  className="h-full w-full object-contain bg-black"
                />
                {overlaySegment && (
                  <div
                    className="pointer-events-none absolute inset-x-4 flex flex-col items-center gap-1 text-center"
                    style={{ bottom: `${Math.max(6, approveMarginVPct)}%` }}
                  >
                    {bilingualOverlay && overlaySegment.zh_text && (
                      <div className="max-w-[94%] rounded bg-black/80 px-3 py-1 text-xs font-medium text-amber-200 whitespace-pre-wrap">
                        {overlaySegment.zh_text}
                      </div>
                    )}
                    <div
                      className="max-w-[94%] rounded bg-black/85 px-3.5 py-1.5 text-base font-bold text-white whitespace-pre-wrap leading-snug"
                      style={{ textShadow: "0 1px 3px rgba(0,0,0,0.95)" }}
                    >
                      {overlaySegment.id_text || overlaySegment.zh_text}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-3 rounded-lg border border-[var(--border)] bg-[var(--bg)] p-4">
                <div className="flex items-center gap-2 text-xs text-[var(--accent-ink)]">
                  <Volume2 className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>Using audio fallback for this codec.</span>
                </div>
                <audio
                  ref={audioRef}
                  key={`src-aud-${activeJobId}`}
                  src={api.audioUrl(activeJobId)}
                  controls
                  onTimeUpdate={handleTimeUpdate}
                  onPlay={() => setIsPlaying(true)}
                  onPause={() => setIsPlaying(false)}
                  className="w-full"
                />
                {overlaySegment && (
                  <div className="rounded bg-black/85 p-3 text-center space-y-1">
                    {bilingualOverlay && (
                      <div className="text-xs text-amber-200">{overlaySegment.zh_text}</div>
                    )}
                    <div className="text-base font-bold text-white">{overlaySegment.id_text}</div>
                  </div>
                )}
              </div>
            )}

            {/* Transport Controls */}
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    const el = getMediaEl();
                    if (!el) return;
                    if (el.paused) el.play().catch(() => {});
                    else el.pause();
                  }}
                  className="btn-secondary inline-flex min-h-[38px] items-center gap-1.5 px-3 text-xs"
                >
                  {isPlaying ? (
                    <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  {isPlaying ? "Pause" : "Play"}
                </button>
                <button
                  type="button"
                  onClick={() => seekToMs(Math.max(0, currentTimeMs - 1000))}
                  aria-label="Seek back 1 second"
                  className="btn-secondary inline-flex min-h-[38px] items-center gap-1 px-2.5 text-xs mono"
                >
                  <RotateCcw className="h-3 w-3" aria-hidden="true" /> -1s
                </button>
                <button
                  type="button"
                  onClick={() => seekToMs(currentTimeMs + 1000)}
                  aria-label="Seek forward 1 second"
                  className="btn-secondary inline-flex min-h-[38px] items-center gap-1 px-2.5 text-xs mono"
                >
                  +1s <RotateCw className="h-3 w-3" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  disabled={segments.length === 0}
                  onClick={() => handleSplit(activeIndex, currentTimeMs)}
                  className="btn-secondary inline-flex min-h-[38px] items-center gap-1.5 px-2.5 text-xs disabled:opacity-45"
                >
                  <Scissors className="h-3 w-3" aria-hidden="true" /> Split
                </button>
              </div>

              <div className="flex items-center gap-1.5">
                {([0.75, 1, 1.25] as const).map((rate) => (
                  <button
                    key={rate}
                    type="button"
                    aria-pressed={playbackRate === rate}
                    onClick={() => setPlaybackRate(rate)}
                    className={`min-h-[34px] rounded-md border px-2 mono text-xs ${
                      playbackRate === rate
                        ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent-ink)] font-semibold"
                        : "border-[var(--border)] bg-[var(--bg)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                    }`}
                  >
                    {rate}x
                  </button>
                ))}
                <button
                  type="button"
                  aria-pressed={loopActive}
                  onClick={() => setLoopActive((v) => !v)}
                  className={`inline-flex min-h-[34px] items-center gap-1 rounded-md border px-2.5 text-xs ${
                    loopActive
                      ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent-ink)] font-semibold"
                      : "border-[var(--border)] bg-[var(--bg)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  <Repeat className="h-3 w-3" aria-hidden="true" /> Loop
                </button>
              </div>
            </div>

            {/* Global Sync Shift */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-xs">
              <span className="font-medium text-[var(--ink-muted)]">Shift all</span>
              <div className="flex flex-wrap items-center gap-1 mono">
                {([-300, -150, -50, 50, 150, 300] as const).map((delta) => (
                  <button
                    key={delta}
                    type="button"
                    disabled={segments.length === 0}
                    onClick={() => handleShiftAll(delta)}
                    className="btn-secondary min-h-[32px] px-2 text-[11px] disabled:opacity-35"
                  >
                    {delta > 0 ? `+${delta}` : delta}ms
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Right: Dual-Mode Subtitle Pane */}
          <div className="xl:col-span-6 space-y-3">
            <div className="studio-card flex flex-wrap items-center justify-between gap-2 p-2.5">
              <div role="tablist" aria-label="Editor view" className="flex items-center gap-1">
                <button
                  type="button"
                  role="tab"
                  aria-selected={editorMode === "table"}
                  onClick={() => setEditorMode("table")}
                  className={`inline-flex min-h-[36px] items-center gap-1.5 rounded-md px-3 text-xs font-medium ${
                    editorMode === "table"
                      ? "bg-[var(--surface-2)] text-[var(--ink)] font-semibold"
                      : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  <Table2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Lines ({segments.length})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={editorMode === "raw"}
                  onClick={() => setEditorMode("raw")}
                  className={`inline-flex min-h-[36px] items-center gap-1.5 rounded-md px-3 text-xs font-medium ${
                    editorMode === "raw"
                      ? "bg-[var(--surface-2)] text-[var(--ink)] font-semibold"
                      : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  <Code2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Raw SRT
                </button>
              </div>

              {editorMode === "table" && (
                <div className="relative flex-1 sm:flex-initial">
                  <Search
                    className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]"
                    aria-hidden="true"
                  />
                  <label htmlFor="editor-search" className="sr-only">
                    Search lines
                  </label>
                  <input
                    id="editor-search"
                    type="search"
                    placeholder="Search..."
                    value={searchQuery}
                    onChange={(e) => {
                      setSearchQuery(e.target.value);
                      setPage(0);
                    }}
                    className="studio-input min-h-[36px] w-full sm:w-48 pl-8 pr-2.5 text-xs"
                  />
                </div>
              )}
            </div>

            {editorMode === "table" ? (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5 text-xs" role="group" aria-label="Filter lines">
                    {(
                      [
                        ["all", `All (${counts.all})`],
                        ["uncertain", `Flagged (${counts.uncertain})`],
                        ["over_limit", `Long (${counts.overLimit})`],
                        ["edited", `Edited (${counts.edited})`],
                      ] as const
                    ).map(([key, label]) => (
                      <button
                        key={key}
                        type="button"
                        aria-pressed={filterMode === key}
                        onClick={() => {
                          setFilterMode(key);
                          setPage(0);
                        }}
                        className={`min-h-[36px] rounded-md border px-2.5 text-xs font-medium ${
                          filterMode === key
                            ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent-ink)] font-semibold"
                            : "border-[var(--border)] bg-[var(--surface)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  {totalPages > 1 && (
                    <div className="flex items-center gap-1.5 text-xs mono text-[var(--ink-muted)]">
                      <button
                        type="button"
                        disabled={safePage === 0}
                        onClick={() => setPage((p) => Math.max(0, p - 1))}
                        className="btn-secondary min-h-[34px] px-2.5 text-xs disabled:opacity-35"
                      >
                        Prev
                      </button>
                      <span>
                        {safePage + 1}/{totalPages}
                      </span>
                      <button
                        type="button"
                        disabled={safePage >= totalPages - 1}
                        onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                        className="btn-secondary min-h-[34px] px-2.5 text-xs disabled:opacity-35"
                      >
                        Next
                      </button>
                    </div>
                  )}
                </div>

                {loading ? (
                  <div className="studio-card flex items-center justify-center gap-2 py-12 text-xs text-[var(--ink-muted)]">
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                    <span>Loading lines...</span>
                  </div>
                ) : pagedSegments.length === 0 ? (
                  <div className="studio-card py-12 text-center text-sm text-[var(--ink-muted)]">
                    No matching lines.
                  </div>
                ) : (
                  <div className="space-y-2.5">
                    {pagedSegments.map((seg) => (
                      <SegmentRow
                        key={`${seg.id}-${seg.index}`}
                        segment={seg}
                        isActive={seg.index === activeIndex}
                        isLast={seg.index === segments.length - 1}
                        maxCharsPerLine={maxChars}
                        targetLabel={meta?.target_language === "en" ? "English" : "Indonesian"}
                        onSelectAndSeek={handleSelectAndSeek}
                        onPlayLoop={handlePlayLoop}
                        onUpdate={handleUpdate}
                        onNudge={handleNudge}
                        onSplit={handleSplit}
                        onMergeNext={handleMergeNext}
                        onCommitAndAdvance={handleCommitAndAdvance}
                        onAudioFeedback={handleAudioFeedback}
                      />
                    ))}
                  </div>
                )}
              </>
            ) : (
              <div className="studio-card space-y-3 p-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label className="inline-flex items-center gap-2 text-xs">
                    <span className="text-[var(--ink-muted)]">Track</span>
                    <select
                      value={rawLang}
                      onChange={(e) => setRawLang(e.target.value as "id" | "bilingual")}
                      className="studio-input min-h-[36px] px-2.5 text-xs"
                    >
                      <option value="id">Translation (.srt)</option>
                      <option value="bilingual">Bilingual (.srt)</option>
                    </select>
                  </label>
                  <button
                    type="button"
                    disabled={saving}
                    onClick={handleApplyRawSrt}
                    className="btn-primary min-h-[38px] px-3.5 text-xs disabled:opacity-45"
                  >
                    {saving ? "Syncing..." : "Apply SRT"}
                  </button>
                </div>

                <div className="grid grid-cols-1 gap-2 rounded-md border border-[var(--border)] bg-[var(--bg)] p-2.5 sm:grid-cols-12 text-xs">
                  <label htmlFor="raw-find" className="sr-only">
                    Find text
                  </label>
                  <input
                    id="raw-find"
                    placeholder="Find..."
                    value={findText}
                    onChange={(e) => setFindText(e.target.value)}
                    className="studio-input min-h-[36px] sm:col-span-3 px-2.5 text-xs"
                  />
                  <label htmlFor="raw-replace" className="sr-only">
                    Replace with
                  </label>
                  <input
                    id="raw-replace"
                    placeholder="Replace..."
                    value={replaceText}
                    onChange={(e) => setReplaceText(e.target.value)}
                    className="studio-input min-h-[36px] sm:col-span-3 px-2.5 text-xs"
                  />
                  <label className="sm:col-span-2 inline-flex items-center gap-1.5 text-[var(--ink-muted)]">
                    <input
                      type="checkbox"
                      checked={caseSensitive}
                      onChange={(e) => setCaseSensitive(e.target.checked)}
                      className="h-3.5 w-3.5 accent-[var(--accent)]"
                    />
                    Aa ({findMatches})
                  </label>
                  <div className="sm:col-span-4 flex items-center justify-end gap-1.5">
                    <button
                      type="button"
                      disabled={!findText}
                      onClick={handleReplaceNext}
                      className="btn-secondary min-h-[36px] px-2.5 text-xs disabled:opacity-40"
                    >
                      Next
                    </button>
                    <button
                      type="button"
                      disabled={!findText}
                      onClick={handleReplaceAll}
                      className="btn-secondary min-h-[36px] px-2.5 text-xs disabled:opacity-40"
                    >
                      Replace All
                    </button>
                  </div>
                </div>

                {rawError && (
                  <div
                    role="alert"
                    className="flex items-start gap-2 rounded-md border border-[var(--danger)] bg-[var(--danger-soft)] p-3 text-xs text-[var(--danger)]"
                  >
                    <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
                    <div>
                      <strong>
                        SRT Error{rawError.line_number ? ` (Line ${rawError.line_number})` : ""}:
                      </strong>{" "}
                      {rawError.message}
                    </div>
                  </div>
                )}

                <label htmlFor="raw-srt-textarea" className="sr-only">
                  Raw SRT content
                </label>
                <textarea
                  id="raw-srt-textarea"
                  rows={22}
                  value={rawSrt}
                  onChange={(e) => setRawSrt(e.target.value)}
                  spellCheck={false}
                  className="studio-input w-full p-3 mono text-xs leading-relaxed"
                />
              </div>
            )}
          </div>
        </div>
      )}

      {/* Burn Hardsub Modal */}
      {approveModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4"
          onClick={() => setApproveModalOpen(false)}
          role="presentation"
        >
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="burn-modal-title"
            onClick={(e) => e.stopPropagation()}
            className="studio-card w-full max-w-md p-5 shadow-2xl space-y-4"
          >
            <div className="flex items-center justify-between">
              <h3 id="burn-modal-title" className="text-base font-semibold">
                Export &amp; Burn
              </h3>
              <button
                type="button"
                aria-label="Close export dialog"
                onClick={() => setApproveModalOpen(false)}
                className="btn-ghost flex h-10 w-10 items-center justify-center"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            <div className="space-y-3 text-sm">
              <div>
                <label htmlFor="burn-output-mode" className="block text-xs font-medium text-[var(--ink-muted)] mb-1">
                  Output
                </label>
                <select
                  id="burn-output-mode"
                  value={approveMode}
                  onChange={(e) => setApproveMode(e.target.value as "none" | "id" | "bilingual")}
                  className="studio-input min-h-[44px] w-full px-3 text-sm"
                >
                  <option value="id">Hardsub MP4 (Translation)</option>
                  <option value="bilingual">Hardsub MP4 (Bilingual)</option>
                  <option value="none">Subtitles Only (.srt / .vtt / .ass)</option>
                </select>
              </div>

              {approveMode !== "none" && (
                <div className="space-y-3 rounded-lg border border-[var(--border)] bg-[var(--bg)] p-3.5">
                  <div>
                    <label htmlFor="burn-font-size" className="block text-xs font-medium text-[var(--ink-muted)] mb-1">
                      Font Size (1080p scale)
                    </label>
                    <input
                      id="burn-font-size"
                      type="number"
                      min={24}
                      max={84}
                      value={approveFontSize}
                      onChange={(e) => setApproveFontSize(Number(e.target.value))}
                      className="studio-input min-h-[40px] w-full px-3 text-sm mono"
                    />
                  </div>

                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <label htmlFor="burn-margin-range" className="font-medium text-[var(--ink-muted)]">
                        Vertical Offset
                      </label>
                      <span className="mono font-semibold">
                        {approveMarginVPct}% ({Math.round(((meta?.video_height || 1080) * approveMarginVPct) / 100)}px)
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <button
                        type="button"
                        onClick={() => setApproveMarginVPct(12)}
                        className={`min-h-[40px] rounded-md border px-2.5 text-xs font-medium transition-colors ${
                          approveMarginVPct >= 10
                            ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent-ink)] font-semibold"
                            : "border-[var(--border-strong)] bg-[var(--surface)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                        }`}
                      >
                        Safe Zone (12%)
                      </button>
                      <button
                        type="button"
                        onClick={() => setApproveMarginVPct(4)}
                        className={`min-h-[40px] rounded-md border px-2.5 text-xs font-medium transition-colors ${
                          approveMarginVPct <= 6
                            ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent-ink)] font-semibold"
                            : "border-[var(--border-strong)] bg-[var(--surface)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                        }`}
                      >
                        Bottom Edge (4%)
                      </button>
                    </div>
                    <input
                      id="burn-margin-range"
                      type="range"
                      min={2}
                      max={30}
                      step={1}
                      value={approveMarginVPct}
                      onChange={(e) => setApproveMarginVPct(Number(e.target.value))}
                      className="w-full accent-[var(--accent)]"
                    />
                  </div>
                </div>
              )}

              <p className="text-xs text-[var(--ink-muted)] mono">
                {meta?.video_width || 1920}x{meta?.video_height || 1080}
                {approveMode !== "none" ? " / libx264 CRF 18" : " / No re-encode"}
              </p>
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setApproveModalOpen(false)}
                className="btn-secondary min-h-[44px] px-4 text-xs"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={approving}
                onClick={handleApproveConfirm}
                className="btn-primary min-h-[44px] px-4 text-xs disabled:opacity-45"
              >
                {approving
                  ? "Starting..."
                  : approveMode === "none"
                    ? "Export Subtitles"
                    : "Burn Hardsub"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
