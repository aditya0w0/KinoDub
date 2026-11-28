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
  Maximize2,
  Mic,
  Minimize2,
  MoreHorizontal,
  Pause,
  Play,
  Plus,
  Repeat,
  RotateCcw,
  RotateCw,
  Save,
  Scissors,
  Search,
  Send,
  Sliders,
  Table2,
  Users,
  Volume2,
  X,
} from "lucide-react";
import { api, formatMs } from "../api";
import { PublishSheet } from "../components/PublishSheet";
import { SegmentRow } from "../components/SegmentRow";
import { DUBBING_AUDIO_MODES, TTS_ENGINE_OPTIONS } from "../types";
import type {
  CharacterRecord,
  DiarizationData,
  DubbingAudioMode,
  DubbingManifest,
  EpisodeSpeaker,
  HardsubProgress,
  HardsubStyle,
  HitlSegment,
  JobRecord,
  SegmentsResponse,
} from "../types";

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

const SPEAKER_COLORS = [
  "#f59e0b",
  "#3b82f6",
  "#10b981",
  "#ec4899",
  "#8b5cf6",
  "#ef4444",
  "#14b8a6",
  "#f97316",
];

function getSpeakerColor(speakerId: string): string {
  const m = speakerId.match(/(\d+)/);
  if (m) {
    const idx = Math.max(0, Number(m[1]) - 1) % SPEAKER_COLORS.length;
    return SPEAKER_COLORS[idx];
  }
  let hash = 0;
  for (let i = 0; i < speakerId.length; i++) {
    hash = (hash * 31 + speakerId.charCodeAt(i)) >>> 0;
  }
  return SPEAKER_COLORS[hash % SPEAKER_COLORS.length];
}

export function TranscriptEditorPage({ jobs, jobId, onSelectJob, onRefresh, hardsubProgress }: Props) {
  const activeJobId = jobId || jobs[0]?.id || null;
  const [meta, setMeta] = useState<SegmentsResponse | null>(null);
  const [segments, setSegments] = useState<HitlSegment[]>([]);
  const [dirty, setDirty] = useState(false);
  const [structuralChange, setStructuralChange] = useState(false);
  const [publishOpen, setPublishOpen] = useState(false);

  // Editor mode & filters
  const [editorMode, setEditorMode] = useState<EditorMode>("table");
  const [filterMode, setFilterMode] = useState<FilterMode>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [page, setPage] = useState(0);

  // Media preview & overlay state
  const videoRef = useRef<HTMLVideoElement>(null);
  const audioRef = useRef<HTMLAudioElement>(null);
  const videoStageRef = useRef<HTMLDivElement>(null);
  const trackRef = useRef<HTMLTrackElement>(null);
  const listContainerRef = useRef<HTMLDivElement>(null);
  const [vttUrl, setVttUrl] = useState<string | null>(null);
  const [isStageFullscreen, setIsStageFullscreen] = useState(false);
  const [nativeVideoFullscreen, setNativeVideoFullscreen] = useState(false);
  const [mobileToolsOpen, setMobileToolsOpen] = useState(false);
  const [mobileSearchOpen, setMobileSearchOpen] = useState(false);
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
  const [syncOpen, setSyncOpen] = useState(false);
  const [approveModalOpen, setApproveModalOpen] = useState(false);
  const [previewMp4Open, setPreviewMp4Open] = useState(false);
  const [approveMode, setApproveMode] = useState<"none" | "id" | "bilingual">("id");
  const [approveFontSize, setApproveFontSize] = useState<number>(54);
  const [approveMarginVPct, setApproveMarginVPct] = useState<number>(12);
  const [approveRemoveWatermark, setApproveRemoveWatermark] = useState<boolean>(true);

  // Async action states
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [approving, setApproving] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Diarization, Episode Speakers -> Character Mapping & Drama Dubbing Studio
  const [diarization, setDiarization] = useState<DiarizationData | null>(null);
  const [episodeSpeakers, setEpisodeSpeakers] = useState<EpisodeSpeaker[]>([]);
  const [characters, setCharacters] = useState<CharacterRecord[]>([]);
  const [speakersDrawerOpen, setSpeakersDrawerOpen] = useState(false);
  const [speakerAssignTarget, setSpeakerAssignTarget] = useState<Record<string, string>>({});
  const [speakerNewName, setSpeakerNewName] = useState<Record<string, string>>({});
  const [assigningSpeaker, setAssigningSpeaker] = useState<string | null>(null);
  const [playingSpeakerRef, setPlayingSpeakerRef] = useState<string | null>(null);
  const speakerRefAudioEl = useRef<HTMLAudioElement | null>(null);

  const [dubStudioOpen, setDubStudioOpen] = useState(false);
  const [dubbingEnabled, setDubbingEnabled] = useState(false);
  const [dubTtsModel, setDubTtsModel] = useState<string>("qwen3-tts-1.7b-custom");
  const [dubAudioMode, setDubAudioMode] = useState<DubbingAudioMode>("dual");
  const [useVoiceCloning, setUseVoiceCloning] = useState(true);
  const [dialogueGainDb, setDialogueGainDb] = useState(0);
  const [bgmGainDb, setBgmGainDb] = useState(2);
  const [sfxGainDb, setSfxGainDb] = useState(0);
  const [duckingDb, setDuckingDb] = useState(-4);
  const [dubbedAudioReady, setDubbedAudioReady] = useState(false);
  const [dubManifest, setDubManifest] = useState<DubbingManifest | null>(null);
  const [remixing, setRemixing] = useState(false);
  const [dubMixBust, setDubMixBust] = useState(0);
  const [dubPreviewBust, setDubPreviewBust] = useState(0);

  const jobsRef = useRef(jobs);
  jobsRef.current = jobs;

  const maxChars = meta?.max_chars_per_line || 42;

  const getMediaEl = useCallback((): HTMLMediaElement | null => {
    return audioFallback ? audioRef.current : videoRef.current;
  }, [audioFallback]);

  const loadJobSegments = useCallback(async (id: string) => {
    setLoading(true);
    setError(null);
    setRawError(null);
    try {
      const [res, diarRes, dubRes] = await Promise.all([
        api.getSegments(id),
        api.getJobDiarization(id).catch(() => null),
        api.getDubbingManifest(id).catch(() => null),
      ]);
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

      if (diarRes) {
        setDiarization(diarRes.diarization || null);
        setEpisodeSpeakers(diarRes.episode_speakers || []);
        setCharacters(diarRes.characters || []);
        const nextTargets: Record<string, string> = {};
        for (const es of diarRes.episode_speakers || []) {
          nextTargets[es.speaker_id] = es.character_id || "";
        }
        setSpeakerAssignTarget(nextTargets);
      } else {
        setDiarization(null);
        setEpisodeSpeakers([]);
        api
          .listCharacters()
          .then((c) => setCharacters(c.characters || []))
          .catch(() => setCharacters([]));
      }

      const activeJobCfg = jobsRef.current.find((j) => j.id === id)?.config || {};
      const cfgDub = Boolean(activeJobCfg.enable_dubbing || activeJobCfg.dubbing_mode);
      setDubbingEnabled(cfgDub || Boolean(dubRes?.dubbed_audio_ready));
      setDubTtsModel(String(activeJobCfg.tts_model || dubRes?.manifest?.tts_model || "qwen3-tts-1.7b-custom"));
      const rawAudioMode = String(activeJobCfg.dubbing_audio_mode || "dual");
      setDubAudioMode(
        rawAudioMode === "replace" || rawAudioMode === "export_only" ? rawAudioMode : "dual",
      );
      setUseVoiceCloning(
        activeJobCfg.use_voice_cloning !== undefined ? Boolean(activeJobCfg.use_voice_cloning) : true,
      );

      if (dubRes) {
        setDubbedAudioReady(Boolean(dubRes.dubbed_audio_ready));
        setDubManifest(dubRes.manifest || null);
        const mix = dubRes.manifest?.mix_config;
        if (mix) {
          if (typeof mix.dialogue_gain_db === "number") setDialogueGainDb(mix.dialogue_gain_db);
          if (typeof mix.bgm_gain_db === "number") setBgmGainDb(mix.bgm_gain_db);
          if (typeof mix.sfx_gain_db === "number") setSfxGainDb(mix.sfx_gain_db);
          if (typeof mix.ducking_db === "number") setDuckingDb(mix.ducking_db);
        }
      } else {
        setDubbedAudioReady(false);
        setDubManifest(null);
      }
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
    if (speakerRefAudioEl.current) {
      speakerRefAudioEl.current.pause();
      speakerRefAudioEl.current = null;
      setPlayingSpeakerRef(null);
    }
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

  // Live WebVTT Blob track so native <video> fullscreen (desktop & mobile) always shows live edited subtitles
  useEffect(() => {
    if (segments.length === 0) {
      setVttUrl(null);
      return;
    }
    const cues = segments
      .filter((s) => (s.id_text || s.zh_text).trim())
      .map((s) => {
        const start = formatMs(s.start_ms);
        const end = formatMs(Math.max(s.start_ms + 80, s.end_ms));
        const text =
          bilingualOverlay && s.zh_text && s.id_text
            ? `${s.zh_text}\n${s.id_text}`
            : s.id_text || s.zh_text;
        return `${start} --> ${end}\n${text}`;
      })
      .join("\n\n");
    const blob = new Blob([`WEBVTT\n\n${cues}\n`], { type: "text/vtt" });
    const url = URL.createObjectURL(blob);
    setVttUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [segments, bilingualOverlay]);

  // Track container fullscreen vs native <video> fullscreen so subtitles never disappear or double up
  useEffect(() => {
    const syncFullscreen = () => {
      const fsEl = document.fullscreenElement;
      setIsStageFullscreen(Boolean(fsEl && fsEl === videoStageRef.current));
      setNativeVideoFullscreen(Boolean(fsEl && fsEl === videoRef.current));
    };
    document.addEventListener("fullscreenchange", syncFullscreen);

    const vid = videoRef.current as (HTMLVideoElement & {
      addEventListener: HTMLVideoElement["addEventListener"];
    }) | null;
    const onWebkitBegin = () => setNativeVideoFullscreen(true);
    const onWebkitEnd = () => setNativeVideoFullscreen(false);
    vid?.addEventListener("webkitbeginfullscreen", onWebkitBegin as EventListener);
    vid?.addEventListener("webkitendfullscreen", onWebkitEnd as EventListener);

    return () => {
      document.removeEventListener("fullscreenchange", syncFullscreen);
      vid?.removeEventListener("webkitbeginfullscreen", onWebkitBegin as EventListener);
      vid?.removeEventListener("webkitendfullscreen", onWebkitEnd as EventListener);
    };
  }, [activeJobId]);

  useEffect(() => {
    const track = trackRef.current?.track;
    if (track) {
      track.mode = nativeVideoFullscreen ? "showing" : "hidden";
    }
  }, [nativeVideoFullscreen, vttUrl]);

  const toggleStageFullscreen = useCallback(() => {
    const stage = videoStageRef.current;
    if (!stage) return;
    if (document.fullscreenElement === stage) {
      document.exitFullscreen?.().catch(() => {});
    } else if (stage.requestFullscreen) {
      stage.requestFullscreen().catch(() => {
        // Fallback to native video fullscreen (e.g., iOS Safari)
        const v = videoRef.current as (HTMLVideoElement & { webkitEnterFullscreen?: () => void }) | null;
        v?.webkitEnterFullscreen?.();
      });
    } else {
      const v = videoRef.current as (HTMLVideoElement & { webkitEnterFullscreen?: () => void }) | null;
      v?.webkitEnterFullscreen?.();
    }
  }, []);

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

  const isEditingTextarea = useCallback((): boolean => {
    const activeEl = document.activeElement;
    return Boolean(
      activeEl &&
        activeEl.tagName === "TEXTAREA" &&
        listContainerRef.current?.contains(activeEl),
    );
  }, []);

  const scrollCardIntoList = useCallback((idx: number, smooth = true) => {
    const container = listContainerRef.current;
    if (!container) return;
    const card = document.getElementById(`seg-row-${idx}`);
    if (!card) return;
    const containerRect = container.getBoundingClientRect();
    const activeCardRect = card.getBoundingClientRect();
    const delta = activeCardRect.top - containerRect.top - 16;
    if (Math.abs(delta) < 6) return;
    const targetTop = container.scrollTop + delta;
    container.scrollTo({
      top: Math.max(0, targetTop),
      behavior: smooth ? "smooth" : "auto",
    });
  }, []);

  // Scroll only the inner card list upward when Follow is enabled and activeIndex changes
  useEffect(() => {
    if (!followPlayhead || editorMode !== "table") return;
    if (isEditingTextarea()) return;
    const rafId = window.requestAnimationFrame(() => {
      if (!isEditingTextarea()) {
        scrollCardIntoList(activeIndex, true);
      }
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [activeIndex, page, followPlayhead, editorMode, isEditingTextarea, scrollCardIntoList]);

  const findSegmentForTime = useCallback((list: HitlSegment[], ms: number): HitlSegment | null => {
    if (list.length === 0) return null;
    const exact = list.find((s) => ms >= s.start_ms && ms <= s.end_ms);
    if (exact) return exact;
    // Fall back to the most recent subtitle whose start_ms <= ms (handles gaps when scrubbing)
    let latest: HitlSegment | null = null;
    for (const s of list) {
      if (s.start_ms <= ms) latest = s;
      else break;
    }
    return latest ?? list[0];
  }, []);

  const syncPlayheadToCard = useCallback(
    (ms: number, forceScroll = false) => {
      if (!followPlayhead || isEditingTextarea()) return;
      const targetSeg = findSegmentForTime(segments, ms);
      if (!targetSeg) return;
      const targetPage = Math.floor(targetSeg.index / PAGE_SIZE);
      setPage((prev) => (prev === targetPage ? prev : targetPage));
      if (targetSeg.index !== activeIndex) {
        setActiveIndex(targetSeg.index);
      } else if (forceScroll && editorMode === "table") {
        window.requestAnimationFrame(() => {
          if (!isEditingTextarea()) {
            scrollCardIntoList(targetSeg.index, true);
          }
        });
      }
    },
    [followPlayhead, isEditingTextarea, findSegmentForTime, segments, activeIndex, editorMode, scrollCardIntoList],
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

    if (followPlayhead && !isEditingTextarea()) {
      syncPlayheadToCard(ms, false);
    }
  }, [getMediaEl, loopActive, followPlayhead, isEditingTextarea, segments, activeIndex, syncPlayheadToCard]);

  const handleSeeked = useCallback(() => {
    const el = getMediaEl();
    if (!el) return;
    const ms = Math.round(el.currentTime * 1000);
    setCurrentTimeMs(ms);
    syncPlayheadToCard(ms, true);
  }, [getMediaEl, syncPlayheadToCard]);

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

  const handleAddAtPlayhead = useCallback(() => {
    const startMs = Math.max(0, Math.round(currentTimeMs));
    const endMs = startMs + 2000;
    let insertIdx = segments.length;
    for (let i = 0; i < segments.length; i++) {
      if (segments[i].start_ms > startMs) {
        insertIdx = i;
        break;
      }
    }
    const newSeg: HitlSegment = {
      id: Date.now(),
      index: insertIdx,
      seq_index: insertIdx,
      start_ms: startMs,
      end_ms: endMs,
      start_time: startMs / 1000,
      end_time: endMs / 1000,
      zh_text: "",
      id_text: "",
      is_uncertain: false,
      bleed_suspected: false,
      edited: true,
      speaker: null,
      emotion: null,
      selected_source: "manual",
    };
    const next = [...segments];
    next.splice(insertIdx, 0, newSeg);
    const reindexed = next.map((s, i) => ({ ...s, index: i, seq_index: i }));
    setSegments(reindexed);
    setActiveIndex(insertIdx);
    setFilterMode("all");
    setSearchQuery("");
    setPage(Math.floor(insertIdx / PAGE_SIZE));
    setDirty(true);
    setStructuralChange(true);
    setStatusMsg(`Added new subtitle line #${insertIdx + 1} at ${formatMs(startMs).slice(3)}.`);
    window.requestAnimationFrame(() => scrollCardIntoList(insertIdx, true));
  }, [currentTimeMs, segments, scrollCardIntoList]);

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
          el.focus({ preventScroll: true });
        }
        scrollCardIntoList(nextIdx, true);
      }, 30);
    },
    [segments, seekToMs, scrollCardIntoList],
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
          character_id: s.character_id ?? null,
          emotion: s.emotion,
          emotion_meta: s.emotion_meta ?? undefined,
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

  const handleAssignSpeaker = useCallback(
    async (speakerId: string) => {
      if (!activeJobId) return;
      const chosen = speakerAssignTarget[speakerId] ?? "";
      const newName = (speakerNewName[speakerId] || "").trim();
      if (!chosen && !newName) return;
      setAssigningSpeaker(speakerId);
      setError(null);
      setStatusMsg(null);
      try {
        await api.assignEpisodeSpeaker(activeJobId, {
          speaker_id: speakerId,
          character_id: chosen && chosen !== "__new__" ? chosen : null,
          create_display_name: chosen === "__new__" || !chosen ? newName : null,
          add_reference: true,
        });
        const [diarRes, segRes] = await Promise.all([
          api.getJobDiarization(activeJobId),
          api.getSegments(activeJobId),
        ]);
        setDiarization(diarRes.diarization || null);
        setEpisodeSpeakers(diarRes.episode_speakers || []);
        setCharacters(diarRes.characters || []);
        setSegments(segRes.segments);
        const nextTargets: Record<string, string> = {};
        for (const es of diarRes.episode_speakers || []) {
          nextTargets[es.speaker_id] = es.character_id || "";
        }
        setSpeakerAssignTarget(nextTargets);
        setSpeakerNewName((prev) => ({ ...prev, [speakerId]: "" }));
        setStatusMsg(`Mapped ${speakerId} and saved voice reference to Character Registry.`);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setAssigningSpeaker(null);
      }
    },
    [activeJobId, speakerAssignTarget, speakerNewName],
  );

  const handleToggleSpeakerRefAudio = useCallback(
    (speakerId: string) => {
      if (!activeJobId) return;
      if (playingSpeakerRef === speakerId && speakerRefAudioEl.current) {
        speakerRefAudioEl.current.pause();
        setPlayingSpeakerRef(null);
        return;
      }
      if (speakerRefAudioEl.current) {
        speakerRefAudioEl.current.pause();
      }
      const el = new Audio(api.speakerReferenceAudioUrl(activeJobId, speakerId));
      speakerRefAudioEl.current = el;
      el.onended = () => setPlayingSpeakerRef(null);
      el.onerror = () => setPlayingSpeakerRef(null);
      el.play()
        .then(() => setPlayingSpeakerRef(speakerId))
        .catch(() => setPlayingSpeakerRef(null));
    },
    [activeJobId, playingSpeakerRef],
  );

  const handleRegenerateDub = useCallback(
    async (seqIndex: number) => {
      if (!activeJobId) return;
      setError(null);
      setStatusMsg(null);
      try {
        if (dirty) {
          await handleSaveDraft();
        }
        const seg = segments.find((s) => s.seq_index === seqIndex || s.index === seqIndex);
        const res = await api.regenerateSegmentDub(activeJobId, seqIndex, {
          tts_model: dubTtsModel,
          text: seg?.id_text,
          emotion: seg?.emotion ?? seg?.emotion_meta?.emotion,
          intensity: seg?.emotion_meta?.intensity,
          delivery: seg?.emotion_meta?.delivery,
        });
        if (res.manifest) setDubManifest(res.manifest);
        setDubPreviewBust(Date.now());
        setDubMixBust(Date.now());
        const refreshed = await api.getSegments(activeJobId);
        setSegments(refreshed.segments);
        setStatusMsg(`Regenerated TTS voice clip for line #${seqIndex + 1}.`);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [activeJobId, dirty, handleSaveDraft, segments, dubTtsModel],
  );

  const handleRemixDubbing = useCallback(async () => {
    if (!activeJobId) return;
    setRemixing(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await api.remixDubbing(activeJobId, {
        dialogue_gain_db: dialogueGainDb,
        bgm_gain_db: bgmGainDb,
        sfx_gain_db: sfxGainDb,
        ducking_db: duckingDb,
      });
      setDubManifest(res.manifest);
      setDubbedAudioReady(res.dubbed_audio_ready ?? true);
      setDubMixBust(Date.now());
      setStatusMsg(
        `Remixed dubbed audio (peak ${res.manifest.peak_dbfs.toFixed(1)} dBFS${
          res.manifest.integrated_lufs != null
            ? `, ${res.manifest.integrated_lufs.toFixed(1)} LUFS`
            : ""
        }).`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRemixing(false);
    }
  }, [activeJobId, dialogueGainDb, bgmGainDb, sfxGainDb, duckingDb]);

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
        remove_watermark: approveRemoveWatermark,
        enable_dubbing: dubbingEnabled,
        tts_model: dubTtsModel,
        dubbing_audio_mode: dubAudioMode,
        use_voice_cloning: useVoiceCloning,
        dubbing_mix: {
          dialogue_gain_db: dialogueGainDb,
          bgm_gain_db: bgmGainDb,
          sfx_gain_db: sfxGainDb,
          ducking_db: duckingDb,
        },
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
          scrollCardIntoList(nextIdx, true);
        }
      } else if (e.altKey && e.key === "ArrowUp") {
        e.preventDefault();
        const prevIdx = Math.max(0, activeIndex - 1);
        const seg = segments[prevIdx];
        if (seg) {
          setActiveIndex(prevIdx);
          seekToMs(seg.start_ms, false);
          scrollCardIntoList(prevIdx, true);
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
          window.requestAnimationFrame(() => scrollCardIntoList(nextFlagged.index, true));
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [editorMode, segments, activeIndex, handleSaveDraft, seekToMs, scrollCardIntoList]);

  // Escape closes modals & menus (R-26, R-32)
  useEffect(() => {
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (approveModalOpen) setApproveModalOpen(false);
        if (exportMenuOpen) setExportMenuOpen(false);
        if (mobileToolsOpen) setMobileToolsOpen(false);
      }
    };
    window.addEventListener("keydown", onEsc);
    return () => window.removeEventListener("keydown", onEsc);
  }, [approveModalOpen, exportMenuOpen, mobileToolsOpen]);

  const liveProgress =
    hardsubProgress && hardsubProgress.job_id === activeJobId && hardsubProgress.active
      ? hardsubProgress
      : null;

  const isRendering = meta?.status === "rendering_hardsub";

  return (
    <div className="flex flex-col gap-2 sm:gap-3 h-full min-h-0 overflow-hidden">
      {/* 1. Compact Apple HIG Top Toolbar (single tight row on mobile, full inline on md+) */}
      <div className="shrink-0 flex items-center justify-between gap-2 apple-card px-3 sm:px-4 py-2 sm:py-2.5">
        <div className="flex min-w-0 flex-1 items-center gap-2">
          <label htmlFor="editor-job-select" className="sr-only">
            Select job
          </label>
          <select
            id="editor-job-select"
            value={activeJobId || ""}
            onChange={(e) => onSelectJob(e.target.value)}
            className="apple-input min-h-[38px] min-w-0 flex-1 sm:flex-initial sm:max-w-[260px] px-3 text-xs font-medium truncate"
          >
            {jobs.length === 0 ? (
              <option value="">No jobs</option>
            ) : (
              jobs.map((j) => (
                <option key={j.id} value={j.id}>
                  {j.filename.replace(/\s*\[BV[0-9A-Za-z_]+\]/i, "").replace(/\.(mp4|mkv|mov|webm)$/i, "")}
                </option>
              ))
            )}
          </select>

          {meta && (
            <span
              className={`hidden sm:inline-flex shrink-0 rounded-full px-2.5 py-1 text-[11px] font-semibold ${
                meta.status === "completed"
                  ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                  : "bg-[var(--accent-soft)] text-[var(--accent-ink)]"
              }`}
            >
              {meta.status === "rendering_hardsub" && liveProgress
                ? `Rendering ${liveProgress.percent.toFixed(0)}%`
                : meta.status === "awaiting_review"
                  ? "Ready for Review"
                  : meta.status === "completed"
                    ? "Completed"
                    : meta.status.replace("_", " ")}
            </span>
          )}

          {autoSaveState === "saving" ? (
            <span className="hidden md:inline text-xs text-[var(--ink-muted)] mono">Saving...</span>
          ) : dirty ? (
            <span className="hidden md:inline text-xs font-medium text-[var(--accent-ink)]">Unsaved</span>
          ) : autoSaveState === "saved" ? (
            <span className="hidden md:inline text-xs font-medium text-[var(--ok)]">Saved</span>
          ) : null}
        </div>

        {/* Desktop actions (md+) */}
        <div className="hidden md:flex items-center gap-2 shrink-0">
          <button
            type="button"
            disabled={saving || segments.length === 0}
            onClick={handleSmoothTiming}
            title="Smooth short subtitle durations to comfortable reading pace (~17 CPS)"
            className="apple-pill min-h-[38px] px-3.5 text-xs disabled:opacity-40"
          >
            Smooth Timing
          </button>

          <button
            type="button"
            disabled={saving || segments.length === 0}
            onClick={editorMode === "raw" ? handleApplyRawSrt : handleSaveDraft}
            className="apple-pill inline-flex min-h-[38px] items-center gap-1.5 px-3.5 text-xs disabled:opacity-40"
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
                className="apple-pill inline-flex min-h-[38px] items-center gap-1.5 px-3.5 text-xs"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Subtitles
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
              {exportMenuOpen && (
                <div
                  role="menu"
                  className="absolute right-0 mt-2 w-48 rounded-[16px] bg-[var(--sheet)] p-1.5 shadow-2xl ring-1 ring-inset ring-[var(--specular)] z-30 text-xs"
                >
                  <a
                    role="menuitem"
                    href={api.exportUrl(activeJobId, "srt_id")}
                    onClick={() => setExportMenuOpen(false)}
                    className="block rounded-[10px] px-3 py-2 hover:bg-[var(--pill-bg)] transition-colors"
                  >
                    Translation (.srt)
                  </a>
                  <a
                    role="menuitem"
                    href={api.exportUrl(activeJobId, "srt_bilingual")}
                    onClick={() => setExportMenuOpen(false)}
                    className="block rounded-[10px] px-3 py-2 hover:bg-[var(--pill-bg)] transition-colors"
                  >
                    Bilingual (.srt)
                  </a>
                  <a
                    role="menuitem"
                    href={api.exportUrl(activeJobId, "vtt_id")}
                    onClick={() => setExportMenuOpen(false)}
                    className="block rounded-[10px] px-3 py-2 hover:bg-[var(--pill-bg)] transition-colors"
                  >
                    WebVTT (.vtt)
                  </a>
                  <a
                    role="menuitem"
                    href={api.exportUrl(activeJobId, "ass_final")}
                    onClick={() => setExportMenuOpen(false)}
                    className="block rounded-[10px] px-3 py-2 hover:bg-[var(--pill-bg)] transition-colors"
                  >
                    Styled Fansub (.ass)
                  </a>
                  <a
                    role="menuitem"
                    href={api.exportUrl(activeJobId, "srt_zh")}
                    onClick={() => setExportMenuOpen(false)}
                    className="block rounded-[10px] px-3 py-2 text-[var(--ink-muted)] hover:bg-[var(--pill-bg)] hover:text-[var(--ink)] transition-colors"
                  >
                    Source Chinese (.srt)
                  </a>
                </div>
              )}
            </div>
          )}

          {activeJobId && meta?.hardsub_ready && !isRendering && (
            <button
              type="button"
              onClick={() => setPublishOpen(true)}
              className="apple-pill inline-flex min-h-[38px] items-center gap-1.5 px-3.5 text-xs"
            >
              <Send className="h-3.5 w-3.5" aria-hidden="true" />
              Publish
            </button>
          )}

          <button
            type="button"
            aria-expanded={dubStudioOpen}
            onClick={() => setDubStudioOpen((v) => !v)}
            className={`inline-flex min-h-[38px] items-center gap-1.5 rounded-full px-3.5 text-xs transition-colors ${
              dubStudioOpen || dubbingEnabled
                ? "bg-[var(--accent-soft)] text-[var(--accent-ink)] font-semibold"
                : "apple-pill"
            }`}
          >
            <Sliders className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Dubbing</span>
          </button>

          <button
            type="button"
            disabled={!activeJobId || segments.length === 0 || isRendering || approving}
            onClick={() => setApproveModalOpen(true)}
            className="apple-cta inline-flex min-h-[38px] items-center gap-1.5 px-4 text-xs disabled:opacity-40"
          >
            <CheckCheck className="h-3.5 w-3.5" aria-hidden="true" />
            Export &amp; Burn
          </button>
        </div>

        {/* Mobile compact actions (< md) */}
        <div className="flex md:hidden items-center gap-1.5 shrink-0">
          {activeJobId && meta?.hardsub_ready && !isRendering && (
            <a
              href={api.outputVideoUrl(activeJobId, true)}
              download={meta.hardsub_filename || undefined}
              aria-label="Download rendered MP4"
              title="Download rendered MP4"
              className="apple-pill flex h-9 w-9 items-center justify-center text-[var(--ok)]"
            >
              <Download className="h-4 w-4" aria-hidden="true" />
            </a>
          )}
          <div className="relative">
            <button
              type="button"
              aria-expanded={mobileToolsOpen}
              aria-label="More subtitle tools"
              onClick={() => setMobileToolsOpen((v) => !v)}
              className="apple-pill flex h-9 w-9 items-center justify-center"
            >
              <MoreHorizontal className="h-4 w-4" aria-hidden="true" />
            </button>
            {mobileToolsOpen && (
              <div
                role="menu"
                className="absolute right-0 mt-2 w-52 rounded-[16px] bg-[var(--sheet)] p-1.5 shadow-2xl ring-1 ring-inset ring-[var(--specular)] z-30 text-xs space-y-0.5"
              >
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setMobileToolsOpen(false);
                    setEditorMode((m) => (m === "table" ? "raw" : "table"));
                  }}
                  className="block w-full text-left rounded-[10px] px-3 py-2.5 hover:bg-[var(--pill-bg)]"
                >
                  {editorMode === "table" ? "Switch to Raw SRT" : "Switch to Lines"}
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setMobileToolsOpen(false);
                    setDubStudioOpen((v) => !v);
                  }}
                  className="block w-full text-left rounded-[10px] px-3 py-2.5 hover:bg-[var(--pill-bg)]"
                >
                  {dubStudioOpen ? "Hide Dubbing Studio" : "Drama Dubbing Studio"}
                </button>
                <button
                  type="button"
                  role="menuitem"
                  disabled={saving || segments.length === 0}
                  onClick={() => {
                    setMobileToolsOpen(false);
                    handleSmoothTiming();
                  }}
                  className="block w-full text-left rounded-[10px] px-3 py-2.5 hover:bg-[var(--pill-bg)] disabled:opacity-40"
                >
                  Smooth Timing
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setMobileToolsOpen(false);
                    setDubStudioOpen((v) => !v);
                  }}
                  className="block w-full text-left rounded-[10px] px-3 py-2.5 hover:bg-[var(--pill-bg)]"
                >
                  {dubStudioOpen ? "Hide Dubbing Studio" : "Drama Dubbing Studio"}
                </button>
                <button
                  type="button"
                  role="menuitem"
                  disabled={saving || segments.length === 0}
                  onClick={() => {
                    setMobileToolsOpen(false);
                    if (editorMode === "raw") handleApplyRawSrt();
                    else handleSaveDraft();
                  }}
                  className="block w-full text-left rounded-[10px] px-3 py-2.5 hover:bg-[var(--pill-bg)] disabled:opacity-40"
                >
                  {saving ? "Saving..." : "Save Draft"}
                </button>
                {activeJobId && meta?.hardsub_ready && (
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      setMobileToolsOpen(false);
                      setPreviewMp4Open((v) => !v);
                    }}
                    className="block w-full text-left rounded-[10px] px-3 py-2.5 hover:bg-[var(--pill-bg)]"
                  >
                    {previewMp4Open ? "Hide Rendered Preview" : "Preview Rendered MP4"}
                  </button>
                )}
                {activeJobId && (
                  <>
                    <div className="my-1 border-t border-[var(--hairline)]" />
                    <a
                      role="menuitem"
                      href={api.exportUrl(activeJobId, "srt_id")}
                      onClick={() => setMobileToolsOpen(false)}
                      className="block rounded-[10px] px-3 py-2.5 hover:bg-[var(--pill-bg)]"
                    >
                      Download .SRT
                    </a>
                    <a
                      role="menuitem"
                      href={api.exportUrl(activeJobId, "ass_final")}
                      onClick={() => setMobileToolsOpen(false)}
                      className="block rounded-[10px] px-3 py-2.5 hover:bg-[var(--pill-bg)]"
                    >
                      Download .ASS
                    </a>
                  </>
                )}
              </div>
            )}
          </div>

          <button
            type="button"
            disabled={!activeJobId || segments.length === 0 || isRendering || approving}
            onClick={() => setApproveModalOpen(true)}
            className="apple-cta inline-flex min-h-[38px] items-center gap-1 px-3.5 text-xs disabled:opacity-40"
          >
            Export
          </button>
        </div>
      </div>

      {/* Live Hardsub Progress Banner */}
      {isRendering && (
        <div role="status" className="apple-card shrink-0 px-4 py-3.5 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="flex items-center gap-2 font-semibold text-[var(--accent-ink)]">
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              Rendering Video ({liveProgress?.encoder || "libx264"})...
            </span>
            <span className="mono text-[var(--ink-muted)]">
              {liveProgress ? `${liveProgress.percent.toFixed(1)}%` : "Initializing..."}
              {liveProgress?.fps ? ` · ${liveProgress.fps} fps` : ""}
              {liveProgress?.speed ? ` · ${liveProgress.speed}` : ""}
              {liveProgress?.eta_sec != null ? ` · ETA ${liveProgress.eta_sec}s` : ""}
            </span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--pill-bg)]">
            <div
              className="h-full rounded-full bg-[var(--accent)] transition-all duration-300"
              style={{ width: `${liveProgress?.percent ?? 8}%` }}
            />
          </div>
        </div>
      )}

      {/* Hardsub Ready Bar (desktop inline; on mobile Download is a compact icon in top bar) */}
      {activeJobId && meta?.hardsub_ready && !isRendering && (
        <div className="hidden md:flex apple-card shrink-0 flex-wrap items-center justify-between gap-3 px-4 py-2.5 text-xs">
          <div className="flex items-center gap-2 font-semibold text-[var(--ok)] min-w-0">
            <Film className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="truncate">
              Ready: {meta.hardsub_filename?.replace(/\s*\[BV[0-9A-Za-z_]+\]/i, "")}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setPreviewMp4Open((v) => !v)}
              className="apple-pill min-h-[34px] px-3.5 text-xs"
            >
              {previewMp4Open ? "Hide Preview" : "Preview MP4"}
            </button>
            <a
              href={api.outputVideoUrl(activeJobId, true)}
              download={meta.hardsub_filename || undefined}
              className="apple-cta inline-flex min-h-[34px] items-center gap-1.5 px-4 text-xs"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              Download MP4
            </a>
          </div>
        </div>
      )}

      {previewMp4Open && activeJobId && meta?.hardsub_ready && (
        <div className="apple-card shrink-0 p-3">
          <video
            key={`rendered-${activeJobId}-${meta.hardsub_filename}`}
            controls
            className="w-full max-h-[360px] rounded-[14px] bg-black"
            src={api.outputVideoUrl(activeJobId, false)}
          />
        </div>
      )}

      {statusMsg && (
        <div
          role="status"
          className="shrink-0 flex items-center gap-2 rounded-[14px] bg-[var(--ok-soft)] px-4 py-2.5 text-xs text-[var(--ok)]"
        >
          <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{statusMsg}</span>
        </div>
      )}
      {error && (
        <div
          role="alert"
          className="shrink-0 rounded-[14px] bg-[var(--danger-soft)] px-4 py-2.5 text-xs text-[var(--danger)]"
        >
          {error}
        </div>
      )}

      {!activeJobId ? (
        <div className="apple-card py-14 text-center text-sm text-[var(--ink-muted)]">
          No video selected. Queue a video in Jobs first.
        </div>
      ) : (
        /* Split Workspace: Locked Video Stage (top on mobile, left on desktop) + Independently Scrolling Subtitle List */
        <div className="flex flex-col xl:grid xl:grid-cols-12 gap-2.5 sm:gap-4 flex-1 min-h-0 overflow-hidden">
          {/* Video Stage (permanently locked in view on both mobile and desktop) */}
          <div className="shrink-0 xl:col-span-6 apple-card p-2 sm:p-4 space-y-1.5 sm:space-y-3 xl:h-full xl:min-h-0 xl:overflow-y-auto">
            <div className="flex items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2">
                <h2 className="hidden sm:inline text-sm font-semibold tracking-tight">Preview</h2>
                <span className="rounded-full bg-[var(--pill-bg)] px-2.5 py-1 mono text-[11px] text-[var(--accent-ink)]">
                  {formatMs(currentTimeMs).slice(3)}
                </span>
              </div>

              <div className="flex items-center gap-3 text-xs">
                <button
                  type="button"
                  role="switch"
                  aria-checked={followPlayhead}
                  onClick={() => {
                    const next = !followPlayhead;
                    setFollowPlayhead(next);
                    if (next) {
                      const targetSeg = findSegmentForTime(segments, currentTimeMs);
                      if (targetSeg) {
                        setActiveIndex(targetSeg.index);
                        setPage(Math.floor(targetSeg.index / PAGE_SIZE));
                        window.requestAnimationFrame(() => scrollCardIntoList(targetSeg.index, true));
                      }
                    }
                  }}
                  className="inline-flex items-center gap-1.5 text-[var(--ink-muted)] hover:text-[var(--ink)]"
                >
                  <span>Follow</span>
                  <span
                    className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors duration-200 ${
                      followPlayhead ? "bg-[var(--accent)]" : "bg-[var(--pill-hover)]"
                    }`}
                  >
                    <span
                      className={`inline-block h-4 w-4 rounded-full bg-white shadow-sm transition-transform duration-200 ${
                        followPlayhead ? "translate-x-[18px]" : "translate-x-[2px]"
                      }`}
                    />
                  </span>
                </button>

                <button
                  type="button"
                  role="switch"
                  aria-checked={bilingualOverlay}
                  onClick={() => setBilingualOverlay((v) => !v)}
                  className="inline-flex items-center gap-1.5 text-[var(--ink-muted)] hover:text-[var(--ink)]"
                >
                  <span>Bilingual</span>
                  <span
                    className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors duration-200 ${
                      bilingualOverlay ? "bg-[var(--accent)]" : "bg-[var(--pill-hover)]"
                    }`}
                  >
                    <span
                      className={`inline-block h-4 w-4 rounded-full bg-white shadow-sm transition-transform duration-200 ${
                        bilingualOverlay ? "translate-x-[18px]" : "translate-x-[2px]"
                      }`}
                    />
                  </span>
                </button>

                <button
                  type="button"
                  onClick={toggleStageFullscreen}
                  aria-label={isStageFullscreen ? "Exit fullscreen preview" : "Fullscreen preview with live subtitles"}
                  title="Fullscreen with live subtitles"
                  className="apple-pill flex h-8 w-8 items-center justify-center"
                >
                  {isStageFullscreen ? (
                    <Minimize2 className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                </button>
              </div>
            </div>

            {!audioFallback ? (
              <div
                ref={videoStageRef}
                className={`relative overflow-hidden bg-black aspect-video w-full ${
                  isStageFullscreen
                    ? "h-screen w-screen rounded-none"
                    : "rounded-[12px] sm:rounded-[16px] max-h-[22dvh] sm:max-h-[34dvh] xl:max-h-none ring-1 ring-inset ring-white/[0.08]"
                }`}
              >
                <video
                  ref={videoRef}
                  key={`src-vid-${activeJobId}`}
                  src={api.mediaUrl(activeJobId)}
                  controls
                  playsInline
                  onTimeUpdate={handleTimeUpdate}
                  onSeeked={handleSeeked}
                  onPlay={() => setIsPlaying(true)}
                  onPause={() => setIsPlaying(false)}
                  onError={() => setAudioFallback(true)}
                  className="h-full w-full object-contain bg-black"
                >
                  {vttUrl && (
                    <track
                      ref={trackRef}
                      kind="subtitles"
                      label="Live Subtitles"
                      src={vttUrl}
                      default
                    />
                  )}
                </video>
                {overlaySegment && !nativeVideoFullscreen && (
                  <div
                    className="pointer-events-none absolute inset-x-3 sm:inset-x-4 flex flex-col items-center gap-1 text-center"
                    style={{ bottom: `${Math.max(6, approveMarginVPct)}%` }}
                  >
                    {bilingualOverlay && overlaySegment.zh_text && (
                      <div
                        className={`max-w-[94%] rounded-lg bg-black/75 px-2.5 sm:px-3 py-0.5 sm:py-1 font-medium text-amber-200 whitespace-pre-wrap backdrop-blur-sm ${
                          isStageFullscreen ? "text-base sm:text-lg" : "text-[11px] sm:text-xs"
                        }`}
                      >
                        {overlaySegment.zh_text}
                      </div>
                    )}
                    <div
                      className={`max-w-[94%] rounded-lg bg-black/80 px-3 sm:px-3.5 py-1 sm:py-1.5 font-bold text-white whitespace-pre-wrap leading-snug backdrop-blur-sm ${
                        isStageFullscreen ? "text-2xl sm:text-3xl" : "text-xs sm:text-base"
                      }`}
                      style={{ textShadow: "0 1px 3px rgba(0,0,0,0.95)" }}
                    >
                      {overlaySegment.id_text || overlaySegment.zh_text}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-3 rounded-[16px] bg-[var(--surface-2)] p-4">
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
                  onSeeked={handleSeeked}
                  onPlay={() => setIsPlaying(true)}
                  onPause={() => setIsPlaying(false)}
                  className="w-full"
                />
                {overlaySegment && (
                  <div className="rounded-xl bg-black/85 p-3 text-center space-y-1">
                    {bilingualOverlay && (
                      <div className="text-xs text-amber-200">{overlaySegment.zh_text}</div>
                    )}
                    <div className="text-base font-bold text-white">{overlaySegment.id_text}</div>
                  </div>
                )}
              </div>
            )}

            {/* Transport Controls (hidden on narrow phone where native video controls handle scrub/play) */}
            <div className="hidden sm:flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    const el = getMediaEl();
                    if (!el) return;
                    if (el.paused) el.play().catch(() => {});
                    else el.pause();
                  }}
                  className="apple-pill inline-flex min-h-[36px] items-center gap-1.5 px-3.5 text-xs font-semibold"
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
                  className="apple-pill inline-flex min-h-[36px] items-center gap-1 px-3 text-xs mono"
                >
                  <RotateCcw className="h-3 w-3" aria-hidden="true" /> -1s
                </button>
                <button
                  type="button"
                  onClick={() => seekToMs(currentTimeMs + 1000)}
                  aria-label="Seek forward 1 second"
                  className="apple-pill inline-flex min-h-[36px] items-center gap-1 px-3 text-xs mono"
                >
                  +1s <RotateCw className="h-3 w-3" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  disabled={segments.length === 0}
                  onClick={() => handleSplit(activeIndex, currentTimeMs)}
                  className="apple-pill inline-flex min-h-[36px] items-center gap-1.5 px-3 text-xs disabled:opacity-40"
                >
                  <Scissors className="h-3 w-3" aria-hidden="true" /> Split
                </button>
              </div>

              <div className="flex items-center gap-1.5">
                <div className="inline-flex rounded-full bg-[var(--pill-bg)] p-0.5">
                  {([0.75, 1, 1.25] as const).map((rate) => (
                    <button
                      key={rate}
                      type="button"
                      aria-pressed={playbackRate === rate}
                      onClick={() => setPlaybackRate(rate)}
                      className={`min-h-[30px] rounded-full px-2.5 mono text-[11px] transition-all duration-200 ${
                        playbackRate === rate
                          ? "bg-[var(--seg-active)] text-[var(--ink)] font-semibold shadow-sm"
                          : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                      }`}
                    >
                      {rate}x
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  aria-pressed={loopActive}
                  onClick={() => setLoopActive((v) => !v)}
                  className={`inline-flex min-h-[34px] items-center gap-1 rounded-full px-3 text-xs transition-all duration-200 active:scale-[0.97] ${
                    loopActive
                      ? "bg-[var(--accent-soft)] text-[var(--accent-ink)] font-semibold"
                      : "bg-[var(--pill-bg)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  <Repeat className="h-3 w-3" aria-hidden="true" /> Loop
                </button>
                <button
                  type="button"
                  aria-expanded={syncOpen}
                  onClick={() => setSyncOpen((v) => !v)}
                  className={`inline-flex min-h-[34px] items-center gap-1 rounded-full px-3 text-xs transition-all duration-200 ${
                    syncOpen
                      ? "bg-[var(--accent-soft)] text-[var(--accent-ink)] font-semibold"
                      : "bg-[var(--pill-bg)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  Sync
                </button>
              </div>
            </div>

            {/* Collapsible Global Timing Shift */}
            {syncOpen && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-[14px] bg-[var(--surface-2)] px-3.5 py-2.5 text-xs">
                <span className="font-medium text-[var(--ink-muted)]">Shift all lines</span>
                <div className="flex flex-wrap items-center gap-1 mono">
                  {([-300, -150, -50, 50, 150, 300] as const).map((delta) => (
                    <button
                      key={delta}
                      type="button"
                      disabled={segments.length === 0}
                      onClick={() => handleShiftAll(delta)}
                      className="apple-pill min-h-[30px] px-2.5 text-[11px] disabled:opacity-35"
                    >
                      {delta > 0 ? `+${delta}` : delta}ms
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Speaker Timeline & Episode Speaker -> Character Mapping */}
            {((diarization?.turns && diarization.turns.length > 0) || episodeSpeakers.length > 0) && (() => {
              const turns = diarization?.turns || [];
              const overlaps = diarization?.overlaps || [];
              const totalDurMs = Math.max(
                1000,
                meta?.duration_ms ||
                  diarization?.duration_ms ||
                  turns.reduce((m, t) => Math.max(m, t.end_ms), 0) ||
                  segments.reduce((m, s) => Math.max(m, s.end_ms), 0),
              );
              const playheadPct = Math.max(0, Math.min(100, (currentTimeMs / totalDurMs) * 100));
              const spkIds =
                diarization?.speaker_ids && diarization.speaker_ids.length > 0
                  ? diarization.speaker_ids
                  : episodeSpeakers.map((e) => e.speaker_id);

              return (
                <div className="rounded-[14px] bg-[var(--surface-2)]/80 p-3 space-y-2.5 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 font-semibold">
                      <Users className="h-3.5 w-3.5 text-[var(--accent-ink)]" aria-hidden="true" />
                      <span>Speaker Timeline</span>
                      {overlaps.length > 0 && (
                        <span className="rounded-full bg-[var(--accent-soft)] px-2 py-0.5 text-[10px] text-[var(--accent-ink)]">
                          {overlaps.length} overlap{overlaps.length === 1 ? "" : "s"}
                        </span>
                      )}
                    </div>
                    {episodeSpeakers.length > 0 && (
                      <button
                        type="button"
                        aria-expanded={speakersDrawerOpen}
                        onClick={() => setSpeakersDrawerOpen((v) => !v)}
                        className="apple-pill min-h-[28px] px-2.5 text-[11px]"
                      >
                        {speakersDrawerOpen
                          ? "Hide Speaker Mapping"
                          : `Map Speakers (${episodeSpeakers.length})`}
                      </button>
                    )}
                  </div>

                  {turns.length > 0 && (
                    <div
                      role="region"
                      aria-label="Speaker diarization timeline"
                      onClick={(e) => {
                        const rect = e.currentTarget.getBoundingClientRect();
                        const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                        seekToMs(Math.round(ratio * totalDurMs), false);
                      }}
                      className="relative h-7 w-full cursor-pointer overflow-hidden rounded-lg bg-[var(--bg)] ring-1 ring-inset ring-[var(--specular)]"
                    >
                      {turns.map((turn, idx) => {
                        const left = (turn.start_ms / totalDurMs) * 100;
                        const width = Math.max(0.4, ((turn.end_ms - turn.start_ms) / totalDurMs) * 100);
                        const color = getSpeakerColor(turn.speaker_id);
                        return (
                          <button
                            key={`${turn.speaker_id}-${turn.start_ms}-${idx}`}
                            type="button"
                            onClick={(ev) => {
                              ev.stopPropagation();
                              seekToMs(turn.start_ms, false);
                            }}
                            title={`${turn.speaker_id}: ${formatMs(turn.start_ms).slice(3)} - ${formatMs(turn.end_ms).slice(3)}`}
                            style={{
                              left: `${left}%`,
                              width: `${width}%`,
                              backgroundColor: color,
                              opacity: turn.is_overlap ? 0.95 : 0.78,
                            }}
                            className="absolute top-1 bottom-1 rounded-sm hover:opacity-100"
                          />
                        );
                      })}
                      {overlaps.map((ov, idx) => {
                        const left = (ov.start_ms / totalDurMs) * 100;
                        const width = Math.max(0.4, ((ov.end_ms - ov.start_ms) / totalDurMs) * 100);
                        return (
                          <div
                            key={`ov-${ov.start_ms}-${idx}`}
                            title={`Overlap: ${ov.speakers.join(" + ")}`}
                            style={{ left: `${left}%`, width: `${width}%` }}
                            className="pointer-events-none absolute top-0 h-1 bg-[var(--danger)]"
                          />
                        );
                      })}
                      <div
                        aria-hidden="true"
                        style={{ left: `${playheadPct}%` }}
                        className="pointer-events-none absolute top-0 bottom-0 w-[2px] bg-white shadow"
                      />
                    </div>
                  )}

                  {spkIds.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5">
                      {spkIds.map((spkId) => {
                        const ep = episodeSpeakers.find((e) => e.speaker_id === spkId);
                        const ch = ep?.character_id
                          ? characters.find((c) => c.id === ep.character_id)
                          : undefined;
                        return (
                          <span
                            key={spkId}
                            className="inline-flex items-center gap-1.5 rounded-full bg-[var(--surface)] px-2 py-0.5 text-[11px]"
                          >
                            <span
                              className="h-2 w-2 rounded-full"
                              style={{ backgroundColor: getSpeakerColor(spkId) }}
                            />
                            <span className="mono font-medium">{spkId}</span>
                            {ch && <span className="text-[var(--ink-muted)]">{ch.display_name}</span>}
                          </span>
                        );
                      })}
                    </div>
                  )}

                  {speakersDrawerOpen && episodeSpeakers.length > 0 && (
                    <div className="space-y-2 border-t border-[var(--hairline)] pt-2.5">
                      {episodeSpeakers.map((es) => {
                        const targetVal = speakerAssignTarget[es.speaker_id] ?? (es.character_id || "");
                        const isCreatingNew = targetVal === "__new__";
                        const busy = assigningSpeaker === es.speaker_id;
                        const isPlayingClip = playingSpeakerRef === es.speaker_id;

                        return (
                          <div
                            key={es.speaker_id}
                            className="flex flex-col gap-2 rounded-[12px] bg-[var(--surface)] p-2.5 sm:flex-row sm:items-center sm:justify-between"
                          >
                            <div className="flex items-center gap-2 min-w-0">
                              <span
                                className="h-2.5 w-2.5 shrink-0 rounded-full"
                                style={{ backgroundColor: getSpeakerColor(es.speaker_id) }}
                              />
                              <div className="min-w-0">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <span className="mono font-semibold">{es.speaker_id}</span>
                                  <span className="text-[11px] text-[var(--ink-muted)] mono">
                                    {es.turn_count} turns · {es.total_duration_sec.toFixed(1)}s
                                  </span>
                                  {es.match_confidence != null && (
                                    <span className="rounded-full bg-[var(--accent-soft)] px-2 py-0.5 text-[10px] font-semibold text-[var(--accent-ink)]">
                                      {es.match_status === "manual_assigned"
                                        ? "Manual"
                                        : `${Math.round(es.match_confidence * 100)}%`}
                                    </span>
                                  )}
                                </div>
                              </div>
                            </div>

                            <div className="flex flex-wrap items-center gap-1.5">
                              {es.reference_audio_path && (
                                <button
                                  type="button"
                                  onClick={() => handleToggleSpeakerRefAudio(es.speaker_id)}
                                  title="Play clean speaker reference clip"
                                  className={`apple-pill inline-flex min-h-[32px] items-center gap-1 px-2.5 text-[11px] ${
                                    isPlayingClip
                                      ? "bg-[var(--accent-soft)] text-[var(--accent-ink)]"
                                      : ""
                                  }`}
                                >
                                  {isPlayingClip ? (
                                    <Pause className="h-3 w-3" aria-hidden="true" />
                                  ) : (
                                    <Play className="h-3 w-3" aria-hidden="true" />
                                  )}
                                  <span>Clip</span>
                                </button>
                              )}

                              <select
                                aria-label={`Assign character for ${es.speaker_id}`}
                                value={targetVal}
                                onChange={(e) =>
                                  setSpeakerAssignTarget((prev) => ({
                                    ...prev,
                                    [es.speaker_id]: e.target.value,
                                  }))
                                }
                                className="apple-input min-h-[32px] max-w-[160px] px-2 text-[11px]"
                              >
                                <option value="">Select character...</option>
                                {characters.map((ch) => (
                                  <option key={ch.id} value={ch.id}>
                                    {ch.display_name}
                                  </option>
                                ))}
                                <option value="__new__">+ New character...</option>
                              </select>

                              {isCreatingNew && (
                                <input
                                  aria-label={`New character name for ${es.speaker_id}`}
                                  placeholder="Character name"
                                  value={speakerNewName[es.speaker_id] || ""}
                                  onChange={(e) =>
                                    setSpeakerNewName((prev) => ({
                                      ...prev,
                                      [es.speaker_id]: e.target.value,
                                    }))
                                  }
                                  className="apple-input min-h-[32px] w-32 px-2.5 text-[11px]"
                                />
                              )}

                              <button
                                type="button"
                                disabled={
                                  busy ||
                                  (!targetVal && !(speakerNewName[es.speaker_id] || "").trim()) ||
                                  (isCreatingNew && !(speakerNewName[es.speaker_id] || "").trim())
                                }
                                onClick={() => handleAssignSpeaker(es.speaker_id)}
                                className="apple-cta min-h-[32px] px-3 text-[11px] disabled:opacity-40"
                              >
                                {busy ? "..." : "Assign"}
                              </button>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })()}

            {/* Collapsible Drama Dubbing Studio Drawer/Panel */}
            {dubStudioOpen && (
              <div className="rounded-[16px] bg-[var(--surface-2)]/85 p-3.5 space-y-3 text-xs ring-1 ring-inset ring-[var(--specular)]">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 font-semibold">
                    <Mic className="h-4 w-4 text-[var(--accent-ink)]" aria-hidden="true" />
                    <span>Drama Dubbing Studio</span>
                  </div>

                  <div className="flex items-center gap-3">
                    <button
                      type="button"
                      role="switch"
                      aria-checked={dubbingEnabled}
                      onClick={() => setDubbingEnabled((v) => !v)}
                      className="inline-flex items-center gap-2"
                    >
                      <span className="text-[11px] font-medium">Enable Dubbing</span>
                      <span
                        className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors ${
                          dubbingEnabled ? "bg-[var(--accent)]" : "bg-[var(--pill-hover)]"
                        }`}
                      >
                        <span
                          className={`inline-block h-4 w-4 rounded-full bg-white shadow-sm transition-transform ${
                            dubbingEnabled ? "translate-x-[18px]" : "translate-x-[2px]"
                          }`}
                        />
                      </span>
                    </button>

                    <button
                      type="button"
                      aria-label="Close Dubbing Studio"
                      onClick={() => setDubStudioOpen(false)}
                      className="apple-pill flex h-7 w-7 items-center justify-center"
                    >
                      <X className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3 sm:items-end">
                  <div>
                    <label
                      htmlFor="dub-tts-engine"
                      className="mb-1 block text-[11px] font-medium text-[var(--ink-muted)]"
                    >
                      TTS Engine
                    </label>
                    <select
                      id="dub-tts-engine"
                      value={dubTtsModel}
                      onChange={(e) => setDubTtsModel(e.target.value)}
                      className="apple-input min-h-[36px] w-full px-2.5 text-xs"
                    >
                      {TTS_ENGINE_OPTIONS.map((opt) => (
                        <option key={opt.key} value={opt.key}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="dub-mux-mode"
                      className="mb-1 block text-[11px] font-medium text-[var(--ink-muted)]"
                    >
                      Audio Mux Mode
                    </label>
                    <select
                      id="dub-mux-mode"
                      value={dubAudioMode}
                      onChange={(e) => setDubAudioMode(e.target.value as DubbingAudioMode)}
                      className="apple-input min-h-[36px] w-full px-2.5 text-xs"
                    >
                      {DUBBING_AUDIO_MODES.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="flex items-center justify-between rounded-[12px] bg-[var(--surface)] px-3 py-2 min-h-[36px]">
                    <span className="text-[11px] font-medium">Voice Cloning</span>
                    <button
                      type="button"
                      role="switch"
                      aria-label="Toggle voice cloning"
                      aria-checked={useVoiceCloning}
                      onClick={() => setUseVoiceCloning((v) => !v)}
                      className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors ${
                        useVoiceCloning ? "bg-[var(--accent)]" : "bg-[var(--pill-hover)]"
                      }`}
                    >
                      <span
                        className={`inline-block h-4 w-4 rounded-full bg-white shadow-sm transition-transform ${
                          useVoiceCloning ? "translate-x-[18px]" : "translate-x-[2px]"
                        }`}
                      />
                    </button>
                  </div>
                </div>

                {/* Stem Mix Sliders */}
                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 rounded-[12px] bg-[var(--surface)] p-3">
                  <div>
                    <div className="flex justify-between text-[11px] mb-1">
                      <label htmlFor="mix-dialogue">Dialogue Gain</label>
                      <span className="mono font-semibold">
                        {dialogueGainDb > 0 ? `+${dialogueGainDb}` : dialogueGainDb} dB
                      </span>
                    </div>
                    <input
                      id="mix-dialogue"
                      type="range"
                      min={-12}
                      max={12}
                      step={0.5}
                      value={dialogueGainDb}
                      onChange={(e) => setDialogueGainDb(Number(e.target.value))}
                      className="w-full accent-[var(--accent)]"
                    />
                  </div>

                  <div>
                    <div className="flex justify-between text-[11px] mb-1">
                      <label htmlFor="mix-bgm">BGM Gain</label>
                      <span className="mono font-semibold">
                        {bgmGainDb > 0 ? `+${bgmGainDb}` : bgmGainDb} dB
                      </span>
                    </div>
                    <input
                      id="mix-bgm"
                      type="range"
                      min={-24}
                      max={6}
                      step={0.5}
                      value={bgmGainDb}
                      onChange={(e) => setBgmGainDb(Number(e.target.value))}
                      className="w-full accent-[var(--accent)]"
                    />
                  </div>

                  <div>
                    <div className="flex justify-between text-[11px] mb-1">
                      <label htmlFor="mix-sfx">SFX Gain</label>
                      <span className="mono font-semibold">
                        {sfxGainDb > 0 ? `+${sfxGainDb}` : sfxGainDb} dB
                      </span>
                    </div>
                    <input
                      id="mix-sfx"
                      type="range"
                      min={-24}
                      max={6}
                      step={0.5}
                      value={sfxGainDb}
                      onChange={(e) => setSfxGainDb(Number(e.target.value))}
                      className="w-full accent-[var(--accent)]"
                    />
                  </div>

                  <div>
                    <div className="flex justify-between text-[11px] mb-1">
                      <label htmlFor="mix-ducking">Sidechain Ducking</label>
                      <span className="mono font-semibold">{duckingDb} dB</span>
                    </div>
                    <input
                      id="mix-ducking"
                      type="range"
                      min={-18}
                      max={0}
                      step={0.5}
                      value={duckingDb}
                      onChange={(e) => setDuckingDb(Number(e.target.value))}
                      className="w-full accent-[var(--accent)]"
                    />
                  </div>
                </div>

                {/* Remix & Dubbed Audio Preview */}
                <div className="flex flex-wrap items-center justify-between gap-2.5">
                  <button
                    type="button"
                    disabled={remixing || !activeJobId}
                    onClick={handleRemixDubbing}
                    className="apple-cta inline-flex min-h-[34px] items-center gap-1.5 px-4 text-xs disabled:opacity-45"
                  >
                    {remixing ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    ) : (
                      <Sliders className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                    <span>{remixing ? "Mixing..." : "Apply Mix"}</span>
                  </button>

                  {dubManifest && (
                    <span className="mono text-[11px] text-[var(--ink-muted)]">
                      {dubManifest.clip_count} clips · Peak {dubManifest.peak_dbfs.toFixed(1)} dBFS
                      {dubManifest.integrated_lufs != null
                        ? ` · ${dubManifest.integrated_lufs.toFixed(1)} LUFS`
                        : ""}
                      {dubManifest.duration_overflow_count > 0
                        ? ` · ${dubManifest.duration_overflow_count} overflow`
                        : ""}
                    </span>
                  )}
                </div>

                {dubbedAudioReady && activeJobId && (
                  <div className="rounded-[12px] bg-[var(--surface)] p-2.5 space-y-1.5">
                    <div className="text-[11px] font-medium text-[var(--ok)]">
                      Play Dubbed Mix
                    </div>
                    <audio
                      key={`dub-mix-${activeJobId}-${dubMixBust}`}
                      controls
                      preload="none"
                      src={api.dubbedAudioUrl(activeJobId, dubMixBust)}
                      className="h-8 w-full"
                    />
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Right/Bottom: Bounded Flex Column (Pinned Toolbar + Independent Scrollable Card List on ALL viewports) */}
          <div className="flex-1 min-h-0 overflow-hidden xl:col-span-6 flex flex-col gap-1.5 sm:gap-3 xl:h-full">
            {/* Desktop Mode & Search Bar (hidden on mobile; mobile uses compact single-row strip below) */}
            <div className="hidden md:flex apple-card shrink-0 items-center justify-between gap-2 px-3.5 py-2">
              <div
                role="tablist"
                aria-label="Editor view"
                className="inline-flex shrink-0 rounded-full bg-[var(--pill-bg)] p-1"
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={editorMode === "table"}
                  onClick={() => setEditorMode("table")}
                  className={`inline-flex min-h-[32px] items-center gap-1.5 rounded-full px-3.5 text-xs transition-all duration-200 ${
                    editorMode === "table"
                      ? "bg-[var(--seg-active)] text-[var(--ink)] font-semibold shadow-sm"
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
                  className={`inline-flex min-h-[32px] items-center gap-1.5 rounded-full px-3.5 text-xs transition-all duration-200 ${
                    editorMode === "raw"
                      ? "bg-[var(--seg-active)] text-[var(--ink)] font-semibold shadow-sm"
                      : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  <Code2 className="h-3.5 w-3.5" aria-hidden="true" />
                  SRT
                </button>
              </div>

              {editorMode === "table" && (
                <div className="relative">
                  <Search
                    className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]"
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
                    className="apple-input min-h-[34px] w-48 rounded-full pl-8 pr-3 text-xs"
                  />
                </div>
              )}
            </div>

            {editorMode === "table" ? (
              <>
                {/* Pinned Single-Row Scrollable Filter Pills + Mobile Search Toggle + Pagination */}
                <div className="shrink-0 flex items-center justify-between gap-1.5 px-0.5">
                  <div
                    className="flex items-center gap-1.5 overflow-x-auto no-scrollbar text-xs"
                    role="group"
                    aria-label="Filter lines"
                  >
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
                        className={`shrink-0 min-h-[30px] rounded-full px-2.5 sm:px-3 text-[11px] sm:text-xs font-medium transition-all duration-200 active:scale-[0.97] ${
                          filterMode === key
                            ? "bg-[var(--accent-soft)] text-[var(--accent-ink)] font-semibold"
                            : "bg-[var(--pill-bg)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  <div className="flex shrink-0 items-center gap-1">
                    <button
                      type="button"
                      onClick={handleAddAtPlayhead}
                      title="Insert a new subtitle line at the current video timestamp"
                      className="apple-pill inline-flex min-h-[28px] sm:min-h-[30px] items-center gap-1 px-2.5 text-[11px] sm:text-xs font-medium text-[var(--accent-ink)]"
                    >
                      <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Line</span>
                    </button>

                    <button
                      type="button"
                      aria-expanded={mobileSearchOpen}
                      aria-label="Search subtitles"
                      onClick={() => setMobileSearchOpen((v) => !v)}
                      className={`md:hidden apple-pill flex h-7 w-7 items-center justify-center ${
                        mobileSearchOpen || searchQuery ? "text-[var(--accent-ink)]" : ""
                      }`}
                    >
                      <Search className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>

                    {totalPages > 1 && (
                      <div className="flex shrink-0 items-center gap-1 text-[11px] sm:text-xs mono text-[var(--ink-muted)]">
                        <button
                          type="button"
                          disabled={safePage === 0}
                          onClick={() => setPage((p) => Math.max(0, p - 1))}
                          className="apple-pill min-h-[28px] sm:min-h-[30px] px-2 sm:px-2.5 text-[11px] sm:text-xs disabled:opacity-35"
                        >
                          Prev
                        </button>
                        <span className="px-0.5">
                          {safePage + 1}/{totalPages}
                        </span>
                        <button
                          type="button"
                          disabled={safePage >= totalPages - 1}
                          onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                          className="apple-pill min-h-[28px] sm:min-h-[30px] px-2 sm:px-2.5 text-[11px] sm:text-xs disabled:opacity-35"
                        >
                          Next
                        </button>
                      </div>
                    )}
                  </div>
                </div>

                {mobileSearchOpen && (
                  <div className="md:hidden shrink-0">
                    <label htmlFor="editor-search-mobile" className="sr-only">
                      Search lines
                    </label>
                    <input
                      id="editor-search-mobile"
                      type="search"
                      autoFocus
                      placeholder="Search Chinese or translation..."
                      value={searchQuery}
                      onChange={(e) => {
                        setSearchQuery(e.target.value);
                        setPage(0);
                      }}
                      className="apple-input min-h-[36px] w-full rounded-full px-3.5 text-xs"
                    />
                  </div>
                )}

                {loading ? (
                  <div className="apple-card flex items-center justify-center gap-2 py-12 text-xs text-[var(--ink-muted)]">
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                    <span>Loading lines...</span>
                  </div>
                ) : pagedSegments.length === 0 ? (
                  <div className="apple-card py-12 text-center text-sm text-[var(--ink-muted)]">
                    No matching lines.
                  </div>
                ) : (
                  <div
                    ref={listContainerRef}
                    style={{ overflowAnchor: "none" }}
                    className="flex-1 min-h-0 overflow-y-auto space-y-2.5 pr-0.5 pb-4"
                  >
                    {pagedSegments.map((seg) => (
                      <SegmentRow
                        key={`${seg.id}-${seg.index}`}
                        segment={seg}
                        isActive={seg.index === activeIndex}
                        isLast={seg.index === segments.length - 1}
                        maxCharsPerLine={maxChars}
                        targetLabel={meta?.target_language === "en" ? "English" : "Indonesian"}
                        jobId={activeJobId}
                        characters={characters}
                        episodeSpeakers={episodeSpeakers}
                        dubbingEnabled={dubbingEnabled}
                        dubPreviewBust={dubPreviewBust}
                        onRegenerateDub={handleRegenerateDub}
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
              <div className="apple-card space-y-3 p-4 xl:flex-1 xl:min-h-0 xl:flex xl:flex-col">
                <div className="flex flex-wrap items-center justify-between gap-2 shrink-0">
                  <label className="inline-flex items-center gap-2 text-xs">
                    <span className="text-[var(--ink-muted)]">Track</span>
                    <select
                      value={rawLang}
                      onChange={(e) => setRawLang(e.target.value as "id" | "bilingual")}
                      className="apple-input min-h-[36px] px-3 text-xs"
                    >
                      <option value="id">Translation (.srt)</option>
                      <option value="bilingual">Bilingual (.srt)</option>
                    </select>
                  </label>
                  <button
                    type="button"
                    disabled={saving}
                    onClick={handleApplyRawSrt}
                    className="apple-cta min-h-[36px] px-4 text-xs disabled:opacity-45"
                  >
                    {saving ? "Syncing..." : "Apply SRT"}
                  </button>
                </div>

                <div className="grid grid-cols-1 gap-2 rounded-[14px] bg-[var(--surface-2)] p-2.5 sm:grid-cols-12 text-xs shrink-0">
                  <label htmlFor="raw-find" className="sr-only">
                    Find text
                  </label>
                  <input
                    id="raw-find"
                    placeholder="Find..."
                    value={findText}
                    onChange={(e) => setFindText(e.target.value)}
                    className="apple-input min-h-[34px] sm:col-span-3 px-3 text-xs bg-[var(--surface)]"
                  />
                  <label htmlFor="raw-replace" className="sr-only">
                    Replace with
                  </label>
                  <input
                    id="raw-replace"
                    placeholder="Replace..."
                    value={replaceText}
                    onChange={(e) => setReplaceText(e.target.value)}
                    className="apple-input min-h-[34px] sm:col-span-3 px-3 text-xs bg-[var(--surface)]"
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
                      className="apple-pill min-h-[32px] px-3 text-xs disabled:opacity-40"
                    >
                      Next
                    </button>
                    <button
                      type="button"
                      disabled={!findText}
                      onClick={handleReplaceAll}
                      className="apple-pill min-h-[32px] px-3 text-xs disabled:opacity-40"
                    >
                      Replace All
                    </button>
                  </div>
                </div>

                {rawError && (
                  <div
                    role="alert"
                    className="shrink-0 flex items-start gap-2 rounded-[14px] bg-[var(--danger-soft)] p-3 text-xs text-[var(--danger)]"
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
                  className="apple-input w-full p-3.5 mono text-xs leading-relaxed xl:flex-1 xl:min-h-0"
                />
              </div>
            )}
          </div>
        </div>
      )}

      {/* macOS Sheet Modal: Export & Burn */}
      {approveModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-md"
          onClick={() => setApproveModalOpen(false)}
          role="presentation"
        >
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="burn-modal-title"
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-md overflow-hidden rounded-[24px] bg-[var(--sheet)] text-[var(--ink)] shadow-2xl ring-1 ring-inset ring-[var(--specular)]"
          >
            <div className="flex items-center justify-between border-b border-[var(--hairline)] px-6 py-4">
              <h3 id="burn-modal-title" className="text-base font-semibold tracking-tight">
                Export &amp; Burn
              </h3>
              <button
                type="button"
                aria-label="Close export dialog"
                onClick={() => setApproveModalOpen(false)}
                className="apple-pill flex h-9 w-9 items-center justify-center"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            <div className="p-6 space-y-5 text-sm">
              <div className="divide-y divide-[var(--hairline)] rounded-[16px] bg-[var(--sheet-group)]">
                <div className="flex flex-col gap-1.5 px-4 py-3.5">
                  <label htmlFor="burn-output-mode" className="text-xs font-medium text-[var(--ink-muted)]">
                    Output Format
                  </label>
                  <select
                    id="burn-output-mode"
                    value={approveMode}
                    onChange={(e) => setApproveMode(e.target.value as "none" | "id" | "bilingual")}
                    className="apple-input min-h-[42px] w-full px-3.5 text-sm"
                  >
                    <option value="id">Video with Burned Subtitles (MP4)</option>
                    <option value="bilingual">Bilingual Subtitled Video (MP4)</option>
                    <option value="none">Subtitle Files Only (.srt / .vtt / .ass)</option>
                  </select>
                </div>

                {approveMode !== "none" && (
                  <>
                    <div className="flex items-center justify-between gap-3 px-4 py-3.5">
                      <label htmlFor="burn-font-size" className="text-sm font-medium">
                        Font Size (1080p)
                      </label>
                      <input
                        id="burn-font-size"
                        type="number"
                        min={24}
                        max={84}
                        value={approveFontSize}
                        onChange={(e) => setApproveFontSize(Number(e.target.value))}
                        className="apple-input min-h-[38px] w-24 px-3 text-center text-sm mono"
                      />
                    </div>

                    <div className="space-y-3 px-4 py-3.5">
                      <div className="flex items-center justify-between text-xs">
                        <label htmlFor="burn-margin-range" className="font-medium text-[var(--ink-muted)]">
                          Vertical Offset
                        </label>
                        <span className="mono font-semibold">
                          {approveMarginVPct}% ({Math.round(((meta?.video_height || 1080) * approveMarginVPct) / 100)}px)
                        </span>
                      </div>

                      <div className="grid grid-cols-2 rounded-full bg-[var(--pill-bg)] p-1">
                        <button
                          type="button"
                          onClick={() => setApproveMarginVPct(12)}
                          className={`min-h-[34px] rounded-full px-3 text-xs font-medium transition-all duration-200 ${
                            approveMarginVPct >= 10
                              ? "bg-[var(--seg-active)] text-[var(--ink)] font-semibold shadow-sm"
                              : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                          }`}
                        >
                          Safe Zone (12%)
                        </button>
                        <button
                          type="button"
                          onClick={() => setApproveMarginVPct(4)}
                          className={`min-h-[34px] rounded-full px-3 text-xs font-medium transition-all duration-200 ${
                            approveMarginVPct <= 6
                              ? "bg-[var(--seg-active)] text-[var(--ink)] font-semibold shadow-sm"
                              : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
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

                    <div className="px-4 py-3.5">
                      <button
                        type="button"
                        role="switch"
                        aria-checked={approveRemoveWatermark}
                        onClick={() => setApproveRemoveWatermark((v) => !v)}
                        className="flex w-full items-center justify-between gap-3 text-left"
                      >
                        <div className="min-w-0">
                          <div className="text-sm font-medium">Auto-Remove Bilibili Watermark (VSR)</div>
                          <div className="text-xs text-[var(--ink-muted)]">
                            Auto-detects corner logo and erases it via VSR Big-LaMa GPU inpainting.
                          </div>
                        </div>
                        <span
                          className={`relative inline-flex h-6 w-11 shrink-0 items-center rounded-full transition-colors duration-200 ${
                            approveRemoveWatermark ? "bg-[var(--accent)]" : "bg-[var(--pill-hover)]"
                          }`}
                        >
                          <span
                            className={`inline-block h-5 w-5 rounded-full bg-white shadow-sm transition-transform duration-200 ${
                              approveRemoveWatermark ? "translate-x-[22px]" : "translate-x-[2px]"
                            }`}
                          />
                        </span>
                      </button>
                    </div>
                  </>
                )}
              </div>

              <p className="px-1 text-xs text-[var(--ink-muted)] mono">
                {meta?.video_width || 1920}x{meta?.video_height || 1080}
                {approveMode !== "none"
                  ? approveRemoveWatermark
                    ? " · VSR Big-LaMa + NVENC CQ 19 (GPU)"
                    : " · NVENC CQ 19 (GPU)"
                  : " · No re-encode"}
                {dubbingEnabled
                  ? ` · Dubbing: ${dubTtsModel} (${dubAudioMode})`
                  : ""}
              </p>
            </div>

            <div className="flex justify-end gap-2 border-t border-[var(--hairline)] px-6 py-3.5">
              <button
                type="button"
                onClick={() => setApproveModalOpen(false)}
                className="apple-pill min-h-[40px] px-5 text-xs"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={approving}
                onClick={handleApproveConfirm}
                className="apple-cta min-h-[40px] px-6 text-xs disabled:opacity-45"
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

      <PublishSheet
        open={publishOpen}
        onClose={() => setPublishOpen(false)}
        jobId={activeJobId}
        jobTitle={
          String(jobs.find((j) => j.id === activeJobId)?.metadata?.translated_title || "").trim() ||
          (meta?.filename || "")
            .replace(/\s*\[BV[0-9A-Za-z_]+\]/i, "")
            .replace(/\.(mp4|mkv|mov|webm)$/i, "")
        }
      />
    </div>
  );
}
