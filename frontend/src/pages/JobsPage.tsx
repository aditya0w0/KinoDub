import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Circle,
  Copy,
  Download,
  ExternalLink,
  FileVideo,
  Film,
  Layers,
  Link2,
  Loader2,
  MinusCircle,
  RotateCcw,
  Search,
  Send,
  SlidersHorizontal,
  StopCircle,
  Subtitles,
  Terminal,
  Trash2,
  UploadCloud,
  X,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import { MassUploadSheet } from "../components/MassUploadSheet";
import { PublishSheet } from "../components/PublishSheet";
import { DUBBING_AUDIO_MODES, TTS_ENGINE_OPTIONS } from "../types";
import type {
  DubbingAudioMode,
  JobLogEntry,
  JobRecord,
  JobStage,
  ModelsResponse,
  PublishAccount,
  PublishHistoryRecord,
} from "../types";

interface Props {
  jobs: JobRecord[];
  jobsLoaded: boolean;
  loadError: string | null;
  models: ModelsResponse | null;
  selectedJobId: string | null;
  onSelectJob: (id: string) => void;
  onOpenEditor: (id: string) => void;
  onRefresh: () => void;
}

interface BilibiliProbeInfo {
  url: string;
  webpage_url: string;
  id: string;
  title: string;
  uploader: string;
  duration_sec: number | null;
  thumbnail?: string | null;
  suggested_filename: string;
}

type QualityPreset = "fast" | "balanced" | "studio";
type PhaseStatus = "pending" | "running" | "review" | "completed" | "failed" | "skipped";

const STAGE_LABELS: Record<string, string> = {
  download: "Download",
  audio_extraction: "Extract Audio",
  audio_preprocessing: "Preprocess",
  vad: "Speech Detect",
  source_separation: "Vocal Isolation",
  asr: "Transcribe",
  diarization: "Speakers",
  alignment: "Lip-Sync Align",
  translation: "Translate",
  subtitle_generation: "Format Subtitles",
  export: "Export Files",
  dubbing: "Dubbing",
  hardsub_render: "Render Video",
};

const PHASE_DEFS: Array<{ id: string; step: number; label: string; stages: string[] }> = [
  {
    id: "audio_prep",
    step: 1,
    label: "Audio Prep",
    stages: ["download", "audio_extraction", "audio_preprocessing", "vad", "source_separation"],
  },
  {
    id: "transcription",
    step: 2,
    label: "Transcription",
    stages: ["asr", "diarization", "alignment"],
  },
  {
    id: "translation",
    step: 3,
    label: "Translation",
    stages: ["translation", "subtitle_generation"],
  },
  {
    id: "video_render",
    step: 4,
    label: "Video Render",
    stages: ["export", "dubbing", "hardsub_render"],
  },
];

function parseJobTitle(filename: string): { title: string; sourceTag: "Bilibili" | "Local" } {
  const withoutExt = filename.replace(/\.(mp4|mkv|mov|webm|avi|flv|ts)$/i, "");
  const bvMatch = withoutExt.match(/\s*\[(BV[0-9A-Za-z_]+)\]\s*$/i);
  if (bvMatch) {
    const cleanTitle = withoutExt.replace(bvMatch[0], "").trim();
    return { title: cleanTitle || withoutExt, sourceTag: "Bilibili" };
  }
  return { title: withoutExt || filename, sourceTag: "Local" };
}

function formatDuration(sec: number | null): string {
  if (sec === null || Number.isNaN(sec)) return "?";
  const total = Math.max(0, Math.round(sec));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m ${String(s).padStart(2, "0")}s`;
  return `${m}m ${String(s).padStart(2, "0")}s`;
}

function formatElapsed(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m ${String(rem).padStart(2, "0")}s`;
  if (m > 0) return `${m}m ${String(rem).padStart(2, "0")}s`;
  return `${rem}s`;
}

function formatLocalTime(iso: string): string {
  try {
    const d = new Date(iso);
    if (!Number.isNaN(d.getTime())) {
      return d.toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
    }
  } catch {
    // fallback
  }
  return iso.slice(11, 19);
}

function stageDurationSec(st: JobStage, nowMs: number): number | null {
  if (st.status === "running" && st.started_at) {
    return Math.max(0, (nowMs - new Date(st.started_at).getTime()) / 1000);
  }
  if (st.started_at && st.completed_at) {
    return Math.max(0, (new Date(st.completed_at).getTime() - new Date(st.started_at).getTime()) / 1000);
  }
  return null;
}

function computePhaseState(
  job: JobRecord,
  phaseId: string,
  phaseStages: string[],
  nowMs: number,
): { status: PhaseStatus; durationSec: number | null; labelOverride?: string } {
  const matched = job.stages.filter((s) => phaseStages.includes(s.stage_name));
  if (matched.length === 0) return { status: "pending", durationSec: null };

  let totalSec = 0;
  let hasDuration = false;
  for (const s of matched) {
    const d = stageDurationSec(s, nowMs);
    if (d !== null) {
      totalSec += d;
      hasDuration = true;
    }
  }

  if (matched.some((s) => s.status === "failed")) {
    return { status: "failed", durationSec: hasDuration ? totalSec : null };
  }
  if (matched.some((s) => s.status === "running")) {
    return { status: "running", durationSec: hasDuration ? totalSec : null };
  }
  if (phaseId === "video_render" && job.status === "awaiting_review") {
    return { status: "review", durationSec: null, labelOverride: "Ready to review" };
  }
  if (job.status === "completed") {
    if (matched.every((s) => s.status === "skipped")) {
      return { status: "skipped", durationSec: null };
    }
    return { status: "completed", durationSec: hasDuration ? totalSec : null };
  }
  if (matched.every((s) => s.status === "skipped")) {
    return { status: "skipped", durationSec: null };
  }
  if (matched.every((s) => s.status === "completed" || s.status === "skipped")) {
    return { status: "completed", durationSec: hasDuration ? totalSec : null };
  }
  return { status: "pending", durationSec: hasDuration ? totalSec : null };
}

function buildStatusSummary(job: JobRecord, nowMs: number): string {
  const hardsubStage = job.stages.find((s) => s.stage_name === "hardsub_render");
  const sizeMb =
    hardsubStage && typeof hardsubStage.metrics?.size_mb === "number"
      ? `${hardsubStage.metrics.size_mb.toFixed(1)} MB`
      : null;

  const totalSec = job.stages.reduce((acc, s) => acc + (stageDurationSec(s, nowMs) ?? 0), 0);
  const durStr = totalSec >= 1 ? formatElapsed(totalSec) : null;

  if (job.status === "completed") {
    return ["Completed", sizeMb, durStr].filter(Boolean).join(" · ");
  }
  if (job.status === "awaiting_review") {
    return ["Ready for Review", durStr].filter(Boolean).join(" · ");
  }
  if (job.status === "rendering_hardsub") {
    return `Rendering · ${job.progress_pct.toFixed(0)}%`;
  }
  if (job.status === "running") {
    const stageName = job.current_stage ? STAGE_LABELS[job.current_stage] || job.current_stage : "Processing";
    return `${stageName} · ${job.progress_pct.toFixed(0)}%`;
  }
  if (job.status === "failed") {
    return "Failed · Check logs";
  }
  if (job.status === "cancelled") {
    return "Cancelled";
  }
  return "Waiting in queue";
}

function ToggleSwitch({
  checked,
  onChange,
  label,
  description,
  id,
}: {
  checked: boolean;
  onChange: (next: boolean) => void;
  label: string;
  description?: string;
  id: string;
}) {
  return (
    <div className="flex items-center justify-between gap-4">
      <label htmlFor={id} className="min-w-0 flex-1 select-none">
        <span className="block text-sm font-medium text-[var(--ink)]">{label}</span>
        {description && (
          <span className="mt-0.5 block text-xs text-[var(--ink-muted)] leading-snug">
            {description}
          </span>
        )}
      </label>
      <button
        id={id}
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`relative inline-flex h-6 w-11 shrink-0 items-center rounded-full transition-colors duration-200 ease-out active:scale-[0.96] ${
          checked ? "bg-[var(--accent)]" : "bg-[var(--pill-hover)]"
        }`}
      >
        <span
          className={`pointer-events-none inline-block h-5 w-5 transform rounded-full bg-white shadow-sm transition-transform duration-200 ease-out ${
            checked ? "translate-x-[22px]" : "translate-x-[2px]"
          }`}
        />
      </button>
    </div>
  );
}

function JobThumbnail({ job }: { job: JobRecord }) {
  const [failed, setFailed] = useState(false);
  const canShowThumb = job.status !== "queued" && !failed;
  const { sourceTag } = parseJobTitle(job.filename);

  return (
    <div className="relative aspect-video w-20 sm:w-28 shrink-0 overflow-hidden rounded-lg sm:rounded-xl bg-[var(--pill-bg)]">
      {canShowThumb ? (
        <img
          src={api.thumbnailUrl(job.id)}
          alt=""
          loading="lazy"
          width={112}
          height={63}
          onError={() => setFailed(true)}
          className="h-full w-full object-cover"
        />
      ) : (
        <div className="flex h-full w-full items-center justify-center text-[var(--ink-muted)]">
          <Film className="h-4 w-4 sm:h-5 sm:w-5 opacity-60" aria-hidden="true" />
        </div>
      )}
      <span className="absolute bottom-1 left-1 rounded-full bg-black/70 px-1.5 py-0.5 text-[9px] sm:text-[10px] font-medium text-white">
        {sourceTag}
      </span>
    </div>
  );
}

function PhaseStepper({ job, nowMs }: { job: JobRecord; nowMs: number }) {
  return (
    <div className="rounded-[14px] sm:rounded-[18px] bg-[var(--surface-2)]/70 p-3 sm:p-5">
      {/* Mobile (< sm): Clean 4-row vertical Apple list (zero broken lines, zero wrapping) */}
      <div className="space-y-2.5 sm:hidden">
        {PHASE_DEFS.map((phase) => {
          const st = computePhaseState(job, phase.id, phase.stages, nowMs);
          const isDone = st.status === "completed";
          const isActive = st.status === "running";
          const isReview = st.status === "review";
          const isFailed = st.status === "failed";
          const statusText =
            st.labelOverride ??
            (st.durationSec !== null
              ? formatElapsed(st.durationSec)
              : st.status === "skipped"
                ? "Skipped"
                : st.status === "pending"
                  ? "Waiting"
                  : st.status);

          return (
            <div key={phase.id} className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2.5 min-w-0">
                <div
                  className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[11px] font-semibold ${
                    isDone
                      ? "bg-[var(--ok)] text-[#09090b]"
                      : isActive || isReview
                        ? "bg-[var(--accent)] text-[#09090b]"
                        : isFailed
                          ? "bg-[var(--danger)] text-white"
                          : "bg-[var(--surface)] text-[var(--ink-muted)] ring-1 ring-inset ring-[var(--specular)]"
                  }`}
                >
                  {isDone ? (
                    <Check className="h-3.5 w-3.5 stroke-[2.5]" aria-hidden="true" />
                  ) : isActive ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  ) : isFailed ? (
                    <X className="h-3.5 w-3.5 stroke-[2.5]" aria-hidden="true" />
                  ) : (
                    <span className="num">{phase.step}</span>
                  )}
                </div>
                <span className="text-xs font-semibold truncate">{phase.label}</span>
              </div>
              <span
                className={`shrink-0 text-[11px] mono ${
                  isReview || isActive
                    ? "font-semibold text-[var(--accent-ink)]"
                    : isFailed
                      ? "font-semibold text-[var(--danger)]"
                      : "text-[var(--ink-muted)]"
                }`}
              >
                {statusText}
              </span>
            </div>
          );
        })}
      </div>

      {/* Tablet & Desktop (sm+): Horizontal Apple-style connected progress track */}
      <div className="hidden sm:grid sm:grid-cols-4">
        {PHASE_DEFS.map((phase, idx) => {
          const st = computePhaseState(job, phase.id, phase.stages, nowMs);
          const isDone = st.status === "completed";
          const isActive = st.status === "running";
          const isReview = st.status === "review";
          const isFailed = st.status === "failed";
          const prevDone =
            idx > 0 &&
            computePhaseState(job, PHASE_DEFS[idx - 1].id, PHASE_DEFS[idx - 1].stages, nowMs)
              .status === "completed";
          const statusText =
            st.labelOverride ??
            (st.durationSec !== null
              ? formatElapsed(st.durationSec)
              : st.status === "skipped"
                ? "Skipped"
                : st.status === "pending"
                  ? "Waiting"
                  : st.status);

          return (
            <div key={phase.id} className="relative flex flex-col items-center text-center">
              {idx > 0 && (
                <div
                  aria-hidden="true"
                  className="absolute left-0 right-1/2 top-4 -translate-y-1/2 h-[2px] bg-[var(--pill-bg)]"
                >
                  <div
                    className={`h-full transition-all duration-300 ${
                      prevDone ? "w-full bg-[var(--ok)]" : "w-0"
                    }`}
                  />
                </div>
              )}
              {idx < PHASE_DEFS.length - 1 && (
                <div
                  aria-hidden="true"
                  className="absolute left-1/2 right-0 top-4 -translate-y-1/2 h-[2px] bg-[var(--pill-bg)]"
                >
                  <div
                    className={`h-full transition-all duration-300 ${
                      isDone
                        ? "w-full bg-[var(--ok)]"
                        : isActive || isReview
                          ? "w-1/2 bg-[var(--accent)]"
                          : "w-0"
                    }`}
                  />
                </div>
              )}

              <div
                className={`relative z-10 flex h-8 w-8 items-center justify-center rounded-full text-xs font-semibold transition-all duration-200 ${
                  isDone
                    ? "bg-[var(--ok)] text-[#09090b]"
                    : isActive || isReview
                      ? "bg-[var(--accent)] text-[#09090b] shadow-md shadow-amber-500/20"
                      : isFailed
                        ? "bg-[var(--danger)] text-white"
                        : "bg-[var(--surface)] text-[var(--ink-muted)] ring-1 ring-inset ring-[var(--specular)]"
                }`}
              >
                {isDone ? (
                  <Check className="h-4 w-4 stroke-[2.5]" aria-hidden="true" />
                ) : isActive ? (
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                ) : isFailed ? (
                  <X className="h-4 w-4 stroke-[2.5]" aria-hidden="true" />
                ) : (
                  <span className="num">{phase.step}</span>
                )}
              </div>

              <div className="mt-2.5 text-xs font-semibold">{phase.label}</div>
              <div
                className={`mt-0.5 text-[11px] mono ${
                  isReview || isActive ? "font-semibold text-[var(--accent-ink)]" : "text-[var(--ink-muted)]"
                }`}
              >
                {statusText}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function JobsPage({
  jobs,
  jobsLoaded,
  loadError,
  models,
  selectedJobId,
  onSelectJob,
  onOpenEditor,
  onRefresh,
}: Props) {
  // Unified source state
  const [files, setFiles] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [formSuccess, setFormSuccess] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const [bilibiliUrl, setBilibiliUrl] = useState("");
  const [downloadQuality, setDownloadQuality] = useState<"best" | "1080" | "720">("best");
  const [cookiesBrowser, setCookiesBrowser] = useState<string>("");
  const [probing, setProbing] = useState(false);
  const [probeInfo, setProbeInfo] = useState<BilibiliProbeInfo | null>(null);

  // Clean surface controls
  const [targetLanguage, setTargetLanguage] = useState<"en" | "id">("en");
  const [qualityPreset, setQualityPreset] = useState<QualityPreset>("balanced");

  // Settings inside macOS Sheet Modal
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [massUploadOpen, setMassUploadOpen] = useState(false);
  const [hardsubMode, setHardsubMode] = useState<"id" | "bilingual" | "none">("id");
  const [translationStyle, setTranslationStyle] = useState("natural_drama");
  const [hotwords, setHotwords] = useState("");
  const [cleanBgm, setCleanBgm] = useState(false);
  const [requireHumanReview, setRequireHumanReview] = useState(true);
  const [removeWatermark, setRemoveWatermark] = useState(true);
  const [removeHardsubs, setRemoveHardsubs] = useState(true);
  const [asrModel, setAsrModel] = useState(models?.defaults.primary_asr || "qwen3-asr-1.7b");
  const [enableSecondary, setEnableSecondary] = useState(true);
  const [enableLayaTriage, setEnableLayaTriage] = useState(true);
  const [enableAlignment, setEnableAlignment] = useState(false);
  const [separationStrategy, setSeparationStrategy] = useState<
    "dynamic_cascade" | "full_dual" | "tiger_only" | "roformer_only"
  >("dynamic_cascade");
  const [precision, setPrecision] = useState(models?.defaults.precision || "bfloat16");
  const [skipTranslation, setSkipTranslation] = useState(false);
  const [ggufModel, setGgufModel] = useState(models?.defaults.gguf_model || "");
  const [contextWindow, setContextWindow] = useState(4);
  const [maxCharsPerLine, setMaxCharsPerLine] = useState(42);

  // Optional Drama Dubbing toggles (all default to false)
  const [enableDiarization, setEnableDiarization] = useState(false);
  const [enableCharacterRegistry, setEnableCharacterRegistry] = useState(false);
  const [enableEmotionAnalysis, setEnableEmotionAnalysis] = useState(false);
  const [enableDubbing, setEnableDubbing] = useState(false);
  const [ttsModel, setTtsModel] = useState<string>("qwen3-tts-1.7b-custom");
  const [dubbingAudioMode, setDubbingAudioMode] = useState<DubbingAudioMode>("dual");

  // Queue & Inspector state
  const [showAllQueue, setShowAllQueue] = useState(false);
  const [logs, setLogs] = useState<JobLogEntry[]>([]);
  const [busyJobAction, setBusyJobAction] = useState(false);
  const [showTechnicalStages, setShowTechnicalStages] = useState(false);
  const [logsExpanded, setLogsExpanded] = useState(true);
  const [newestLogsFirst, setNewestLogsFirst] = useState(true);
  const [autoScroll, setAutoScroll] = useState(true);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [publishAccounts, setPublishAccounts] = useState<PublishAccount[]>([]);
  const [autoPublishIds, setAutoPublishIds] = useState<string[]>([]);
  const [autoPublishFbFormat, setAutoPublishFbFormat] = useState<"auto" | "video" | "reel" | "both">("both");
  const [publishModalJob, setPublishModalJob] = useState<{ id: string; title: string } | null>(null);
  const logContainerRef = useRef<HTMLDivElement>(null);
  const mobileLogContainerRef = useRef<HTMLDivElement>(null);

  const asrModels = (models?.models || []).filter((m) => m.category === "asr");
  const ggufFiles = models?.gguf_files || [];
  const selected = jobs.find((j) => j.id === selectedJobId) || jobs[0] || null;

  const hasUrl = Boolean(bilibiliUrl.trim());
  const hasFiles = files.length > 0;
  const canSubmit = hasFiles || hasUrl;

  function applyQualityPreset(preset: QualityPreset) {
    setQualityPreset(preset);
    if (preset === "fast") {
      setEnableSecondary(false);
      setEnableLayaTriage(false);
      setEnableAlignment(false);
      setCleanBgm(false);
      setPrecision("float16");
      setContextWindow(2);
    } else if (preset === "balanced") {
      setEnableSecondary(true);
      setEnableLayaTriage(true);
      setEnableAlignment(false);
      setSeparationStrategy("dynamic_cascade");
      setPrecision("bfloat16");
      setContextWindow(4);
    } else {
      setEnableSecondary(true);
      setEnableLayaTriage(true);
      setEnableAlignment(true);
      setCleanBgm(true);
      setSeparationStrategy("dynamic_cascade");
      setPrecision("bfloat16");
      setContextWindow(6);
    }
  }

  useEffect(() => {
    const t = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, []);

  useEffect(() => {
    if (!settingsOpen) return;
    api
      .listPublishAccounts()
      .then((res) => setPublishAccounts(res.accounts.filter((a) => a.enabled)))
      .catch(() => {});
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSettingsOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [settingsOpen]);

  useEffect(() => {
    if (!selected) return;
    setLogsExpanded(
      selected.status === "failed" ||
        selected.status === "running" ||
        selected.status === "rendering_hardsub",
    );
  }, [selected?.id, selected?.status]);

  useEffect(() => {
    if (!selected) {
      setLogs([]);
      return;
    }
    let alive = true;
    const loadLogs = async () => {
      try {
        const res = await api.getJobLogs(selected.id, 0);
        if (alive) setLogs(res.logs);
      } catch {
        // ignore transient poll error
      }
    };
    loadLogs();
    const timer = window.setInterval(loadLogs, 2000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [selected?.id]);

  const orderedLogs = newestLogsFirst ? [...logs].reverse() : logs;
  const latestLogEntry = logs.length > 0 ? logs[logs.length - 1] : null;

  useEffect(() => {
    if (!logsExpanded || !autoScroll) return;
    for (const el of [logContainerRef.current, mobileLogContainerRef.current]) {
      if (!el) continue;
      el.scrollTop = newestLogsFirst ? 0 : el.scrollHeight;
    }
  }, [logs, autoScroll, logsExpanded, newestLogsFirst]);

  function handleLogScroll(el: HTMLDivElement) {
    const atLiveEdge = newestLogsFirst
      ? el.scrollTop <= 24
      : el.scrollHeight - el.scrollTop - el.clientHeight <= 24;
    if (!atLiveEdge && autoScroll) {
      setAutoScroll(false);
    } else if (atLiveEdge && !autoScroll) {
      setAutoScroll(true);
    }
  }

  function jumpToLatestLogs() {
    setAutoScroll(true);
    for (const el of [logContainerRef.current, mobileLogContainerRef.current]) {
      if (!el) continue;
      el.scrollTo({ top: newestLogsFirst ? 0 : el.scrollHeight, behavior: "smooth" });
    }
  }

  function addFiles(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    setFiles((prev) => [...prev, ...Array.from(fileList)]);
    setBilibiliUrl("");
    setProbeInfo(null);
    setFormError(null);
    setFormSuccess(null);
  }

  function buildPipelineConfig() {
    return {
      source_language: "zh",
      target_language: targetLanguage,
      asr_model: asrModel,
      secondary_asr_model: "fun-asr-nano",
      enable_secondary_asr: enableSecondary,
      enable_laya_triage: enableLayaTriage,
      enable_alignment: enableAlignment,
      aligner_model: "qwen3-forced-aligner-0.6b",
      enable_source_separation: cleanBgm,
      separation_strategy: separationStrategy,
      separation_model: separationStrategy === "roformer_only" ? "bs-roformer" : "tiger-dnr",
      compare_with_separated: true,
      precision,
      skip_translation: skipTranslation,
      translation_model: "translator-gguf",
      gguf_model_path: ggufModel,
      translation_style: translationStyle,
      translation_context_window: contextWindow,
      hotwords: hotwords
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
      max_chars_per_line: maxCharsPerLine,
      require_human_review: requireHumanReview,
      hardsub_mode: hardsubMode,
      remove_watermark: removeWatermark,
      remove_hardsubs: removeHardsubs,
      enable_diarization: enableDiarization,
      enable_character_registry: enableCharacterRegistry,
      enable_emotion_analysis: enableEmotionAnalysis,
      dubbing_mode: enableDubbing,
      enable_dubbing: enableDubbing,
      tts_model: ttsModel,
      dubbing_audio_mode: dubbingAudioMode,
      auto_publish_account_ids: autoPublishIds,
      auto_publish_fb_format: autoPublishFbFormat,
    };
  }

  async function handleProbeUrl() {
    if (!bilibiliUrl.trim()) return;
    setProbing(true);
    setFormError(null);
    setFormSuccess(null);
    setProbeInfo(null);
    try {
      const res = await api.probeBilibiliUrl(bilibiliUrl.trim(), cookiesBrowser || undefined);
      setProbeInfo(res.info);
    } catch (err) {
      setFormError(err instanceof Error ? err.message : String(err));
    } finally {
      setProbing(false);
    }
  }

  async function handleSubmit() {
    const config = buildPipelineConfig();
    if (hasUrl && !hasFiles) {
      setSubmitting(true);
      setFormError(null);
      setFormSuccess(null);
      try {
        const res = await api.createJobFromUrl({
          url: bilibiliUrl.trim(),
          title: probeInfo?.title,
          duration_sec: probeInfo?.duration_sec,
          uploader: probeInfo?.uploader,
          download_quality: downloadQuality,
          cookies_from_browser: cookiesBrowser || null,
          config,
        });
        setBilibiliUrl("");
        setProbeInfo(null);
        setFormSuccess(`Queued ${parseJobTitle(res.job.filename).title}`);
        onSelectJob(res.job.id);
        onRefresh();
      } catch (err) {
        setFormError(err instanceof Error ? err.message : String(err));
      } finally {
        setSubmitting(false);
      }
      return;
    }

    if (!hasFiles) return;
    setSubmitting(true);
    setFormError(null);
    setFormSuccess(null);
    try {
      const res = await api.uploadVideos(files, config);
      setFiles([]);
      setFormSuccess(`Queued ${res.jobs.length} video${res.jobs.length === 1 ? "" : "s"}.`);
      if (res.jobs[0]) onSelectJob(res.jobs[0].id);
      onRefresh();
    } catch (err) {
      setFormError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }

  async function handleJobAction(fn: () => Promise<unknown>) {
    setBusyJobAction(true);
    try {
      await fn();
      onRefresh();
    } finally {
      setBusyJobAction(false);
    }
  }

  function handleCopyJobId(id: string) {
    navigator.clipboard?.writeText(id).catch(() => {});
    setCopiedId(id);
    window.setTimeout(() => {
      setCopiedId((prev) => (prev === id ? null : prev));
    }, 1500);
  }

  const lastLogAgeSec =
    logs.length > 0
      ? Math.max(0, (nowMs - new Date(logs[logs.length - 1].created_at).getTime()) / 1000)
      : null;

  const selectedParsed = selected ? parseJobTitle(selected.filename) : null;
  const visibleJobs = showAllQueue ? jobs : jobs.slice(0, 4);

  const outputShort =
    hardsubMode === "id" ? "Burned MP4" : hardsubMode === "bilingual" ? "Bilingual MP4" : "SRT Only";
  const activeSummary = [
    outputShort,
    cleanBgm ? "Isolate Vocals" : null,
    requireHumanReview ? "Review First" : "Auto-Finish",
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <div className="space-y-4 sm:space-y-6">
      {/* Minimal, Creator-First Translate Video Card */}
      <section aria-labelledby="new-job-heading" className="apple-card p-3.5 sm:p-6 space-y-3.5 sm:space-y-4">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <h1 id="new-job-heading" className="text-base sm:text-lg font-semibold tracking-tight">
              Translate Video
            </h1>
            <p className="text-[11px] sm:text-xs text-[var(--ink-muted)] truncate">{activeSummary}</p>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              aria-expanded={massUploadOpen}
              onClick={() => setMassUploadOpen(true)}
              className="inline-flex min-h-[38px] shrink-0 items-center gap-1.5 rounded-full bg-[var(--accent-soft)] px-3.5 text-xs font-semibold text-[var(--accent-ink)] ring-1 ring-inset ring-[var(--accent)]/30 transition-colors hover:bg-[var(--accent)]/20"
            >
              <Layers className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Mass Upload</span>
            </button>
            <button
              type="button"
              aria-expanded={settingsOpen}
              onClick={() => setSettingsOpen(true)}
              className="apple-pill inline-flex min-h-[38px] shrink-0 items-center gap-1.5 px-3.5 text-xs"
            >
              <SlidersHorizontal className="h-3.5 w-3.5 text-[var(--ink-muted)]" aria-hidden="true" />
              <span>Settings</span>
            </button>
          </div>
        </div>

        {/* Clean Hero Drop Canvas + Inline Bilibili URL */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            addFiles(e.dataTransfer.files);
          }}
          className={`rounded-[16px] p-3.5 sm:p-5 transition-all duration-200 ease-out space-y-3 ${
            dragging
              ? "bg-[var(--accent-soft)] ring-2 ring-[var(--accent)]"
              : "bg-gradient-to-b from-white/[0.04] to-transparent ring-1 ring-inset ring-[var(--specular)]"
          }`}
        >
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-3 min-w-0">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-2xl bg-[var(--pill-bg)] text-[var(--accent-ink)]">
                <UploadCloud className="h-5 w-5" aria-hidden="true" />
              </div>
              <div className="min-w-0">
                <div className="text-sm font-semibold truncate">Choose or drop a video</div>
                <div className="text-xs text-[var(--ink-muted)] truncate">MP4, MKV, MOV, WebM</div>
              </div>
            </div>

            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="apple-pill min-h-[40px] px-4 text-xs font-semibold shrink-0"
            >
              Browse
            </button>
            <input
              ref={inputRef}
              type="file"
              multiple
              accept="video/*,.mkv,.mp4,.mov,.avi,.webm,.flv,.ts"
              aria-label="Choose local video files"
              className="hidden"
              onChange={(e) => addFiles(e.target.files)}
            />
          </div>

          {files.length > 0 && (
            <ul className="divide-y divide-[var(--hairline)] rounded-[12px] bg-[var(--surface-2)]">
              {files.map((f, idx) => (
                <li key={`${f.name}-${idx}`} className="flex items-center justify-between gap-2 px-3 py-2 text-xs">
                  <span className="flex items-center gap-2 min-w-0">
                    <FileVideo className="h-4 w-4 shrink-0 text-[var(--accent-ink)]" aria-hidden="true" />
                    <span className="truncate font-medium">{f.name}</span>
                  </span>
                  <button
                    type="button"
                    aria-label={`Remove ${f.name}`}
                    onClick={() => setFiles((prev) => prev.filter((_, i) => i !== idx))}
                    className="btn-ghost flex h-8 w-8 shrink-0 items-center justify-center"
                  >
                    <X className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </li>
              ))}
            </ul>
          )}

          {/* Inline Bilibili URL Input */}
          <div className="space-y-2.5">
            <div className="flex gap-2">
              <div className="relative flex-1 min-w-0">
                <Link2
                  className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--ink-muted)]"
                  aria-hidden="true"
                />
                <label htmlFor="bilibili-url-input" className="sr-only">
                  Bilibili URL
                </label>
                <input
                  id="bilibili-url-input"
                  type="text"
                  value={bilibiliUrl}
                  onChange={(e) => {
                    setBilibiliUrl(e.target.value);
                    if (e.target.value.trim()) setFiles([]);
                    setProbeInfo(null);
                    setFormError(null);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      handleProbeUrl();
                    }
                  }}
                  placeholder="Or paste Bilibili link..."
                  className="apple-input min-h-[42px] w-full pl-9 pr-3 text-sm"
                />
              </div>

              {hasUrl && (
                <button
                  type="button"
                  disabled={probing}
                  onClick={handleProbeUrl}
                  aria-label="Preview Bilibili link"
                  className="apple-pill inline-flex min-h-[42px] shrink-0 items-center gap-1.5 px-3.5 text-xs disabled:opacity-45"
                >
                  {probing ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  ) : (
                    <Search className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  <span className="hidden sm:inline">{probing ? "Checking..." : "Preview"}</span>
                </button>
              )}
            </div>

            {probeInfo && (
              <div className="flex items-center gap-3 rounded-[12px] bg-[var(--surface-2)] p-2.5">
                {probeInfo.thumbnail && (
                  <img
                    src={probeInfo.thumbnail}
                    alt={probeInfo.title}
                    width={96}
                    height={54}
                    className="h-12 w-20 shrink-0 rounded-lg object-cover"
                    referrerPolicy="no-referrer"
                  />
                )}
                <div className="min-w-0 flex-1">
                  <div className="truncate text-xs sm:text-sm font-semibold">{probeInfo.title}</div>
                  <div className="mt-0.5 text-[11px] text-[var(--ink-muted)] mono">
                    {formatDuration(probeInfo.duration_sec)}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Compact Essential Controls Row: Language + Quality + Primary CTA */}
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-12 sm:items-center">
          <div className="grid grid-cols-12 gap-2 sm:col-span-8">
            <label className="col-span-5 sm:col-span-4 block">
              <span className="sr-only">Target Language</span>
              <select
                aria-label="Target Language"
                value={targetLanguage}
                onChange={(e) => setTargetLanguage(e.target.value as "en" | "id")}
                className="apple-input min-h-[44px] w-full px-3 text-xs sm:text-sm font-medium"
              >
                <option value="en">English</option>
                <option value="id">Indonesian</option>
              </select>
            </label>

            <div
              role="group"
              aria-label="Quality Preset"
              className="col-span-7 sm:col-span-8 grid grid-cols-3 rounded-full bg-[var(--pill-bg)] p-1 min-h-[44px]"
            >
              {(
                [
                  ["fast", "Fast"],
                  ["balanced", "Balanced"],
                  ["studio", "Studio"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={qualityPreset === key}
                  onClick={() => applyQualityPreset(key)}
                  className={`rounded-full px-2 text-xs font-medium transition-all duration-200 active:scale-[0.98] ${
                    qualityPreset === key
                      ? "bg-[var(--seg-active)] text-[var(--ink)] font-semibold shadow-sm"
                      : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <button
            type="button"
            disabled={!canSubmit || submitting}
            onClick={handleSubmit}
            className="apple-cta min-h-[44px] w-full sm:col-span-4 px-6 text-sm disabled:opacity-40"
          >
            {submitting
              ? "Queueing..."
              : hasUrl && !hasFiles
                ? "Download & Translate"
                : "Start Translation"}
          </button>
        </div>

        {formError && (
          <div
            role="alert"
            className="flex items-center gap-2 rounded-[12px] bg-[var(--danger-soft)] px-3.5 py-2.5 text-xs text-[var(--danger)]"
          >
            <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{formError}</span>
          </div>
        )}
        {formSuccess && (
          <div
            role="status"
            className="flex items-center gap-2 rounded-[12px] bg-[var(--ok-soft)] px-3.5 py-2.5 text-xs text-[var(--ok)]"
          >
            <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{formSuccess}</span>
          </div>
        )}
      </section>

      {/* Queue + Progress Monitor (Inline expansion on mobile, side-by-side on desktop) */}
      <section aria-labelledby="queue-heading" className="grid grid-cols-1 gap-4 sm:gap-6 lg:grid-cols-12 items-start">
        {/* Queue Column */}
        <div className="lg:col-span-5 apple-card p-3.5 sm:p-5 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h2 id="queue-heading" className="text-sm font-semibold">
              Recent Videos <span className="mono text-[var(--ink-muted)] font-normal">({jobs.length})</span>
            </h2>
            <button
              type="button"
              onClick={onRefresh}
              className="btn-ghost min-h-[34px] px-2.5 text-xs"
            >
              Refresh
            </button>
          </div>

          {!jobsLoaded ? (
            <div className="flex items-center justify-center gap-2 py-10 text-xs text-[var(--ink-muted)]">
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              <span>Loading queue...</span>
            </div>
          ) : loadError ? (
            <div role="alert" className="rounded-[12px] bg-[var(--danger-soft)] p-3.5 text-xs text-[var(--danger)] space-y-2">
              <p>{loadError}</p>
              <button type="button" onClick={onRefresh} className="apple-pill min-h-[36px] px-4 text-xs">
                Try Again
              </button>
            </div>
          ) : jobs.length === 0 ? (
            <p className="py-10 text-center text-sm text-[var(--ink-muted)]">
              No videos yet. Choose a file or paste a link above.
            </p>
          ) : (
            <div className="space-y-2.5 lg:max-h-[620px] lg:overflow-y-auto lg:pr-0.5">
              {visibleJobs.map((job) => {
                const isSelected = selected?.id === job.id;
                const { title } = parseJobTitle(job.filename);
                const showProgressPct =
                  job.status === "running" || job.status === "rendering_hardsub";
                const hasHardsub =
                  job.status === "completed" &&
                  job.stages.some(
                    (st) => st.stage_name === "hardsub_render" && st.status === "completed",
                  );

                return (
                  <article
                    key={job.id}
                    className={`rounded-[16px] p-3 transition-all duration-200 ease-out space-y-2.5 ${
                      isSelected
                        ? "bg-[var(--surface-2)] ring-1 ring-inset ring-[var(--accent)]/60"
                        : "bg-[var(--bg)]/60 hover:bg-[var(--surface-2)]/70 ring-1 ring-inset ring-[var(--specular)]"
                    }`}
                  >
                    <div className="flex items-start gap-3">
                      <JobThumbnail job={job} />
                      <div className="min-w-0 flex-1 space-y-1.5">
                        <button
                          type="button"
                          onClick={() => onSelectJob(job.id)}
                          className="block w-full text-left"
                        >
                          <div className="line-clamp-2 break-words text-sm font-semibold leading-snug">
                            {title}
                          </div>
                        </button>
                        <div className="flex flex-wrap items-center gap-2">
                          <StatusBadge status={job.status} />
                          {showProgressPct && (
                            <span className="mono text-xs text-[var(--ink-muted)]">
                              {job.progress_pct.toFixed(0)}%
                            </span>
                          )}
                        </div>
                      </div>
                    </div>

                    {showProgressPct && (
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--pill-bg)]">
                        <div
                          className="h-full rounded-full bg-[var(--accent)] transition-all duration-300"
                          style={{ width: `${job.progress_pct}%` }}
                        />
                      </div>
                    )}

                    {/* Primary Card Actions */}
                    {(job.status === "awaiting_review" || job.status === "completed") && (
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => onOpenEditor(job.id)}
                          className={`inline-flex min-h-[38px] flex-1 sm:flex-initial items-center justify-center gap-1.5 px-3.5 text-xs ${
                            job.status === "awaiting_review" ? "apple-cta" : "apple-pill"
                          }`}
                        >
                          <Subtitles className="h-3.5 w-3.5" aria-hidden="true" />
                          {job.status === "awaiting_review" ? "Review" : "Editor"}
                        </button>
                        {hasHardsub && (
                          <>
                            <a
                              href={api.outputVideoUrl(job.id, true)}
                              download
                              className="apple-pill inline-flex min-h-[38px] flex-1 sm:flex-initial items-center justify-center gap-1.5 px-3.5 text-xs"
                            >
                              <Download className="h-3.5 w-3.5" aria-hidden="true" />
                              Download
                            </a>
                            <button
                              type="button"
                              onClick={() =>
                                setPublishModalJob({
                                  id: job.id,
                                  title: String(job.metadata?.translated_title || title),
                                })
                              }
                              className="apple-pill inline-flex min-h-[38px] flex-1 sm:flex-initial items-center justify-center gap-1.5 px-3.5 text-xs"
                            >
                              <Send className="h-3.5 w-3.5" aria-hidden="true" />
                              Publish
                            </button>
                          </>
                        )}
                      </div>
                    )}

                    {/* Compact Live Publish Status Strip on Queue Card */}
                    {job.publish_history && job.publish_history.length > 0 && (
                      <PublishStatusStrip history={job.publish_history} />
                    )}

                    {/* Mobile Inline Details (< lg) when this card is selected */}
                    {isSelected && (
                      <div className="lg:hidden space-y-3 border-t border-[var(--hairline)] pt-3">
                        <PhaseStepper job={job} nowMs={nowMs} />

                        {job.error_message && (
                          <div
                            role="alert"
                            className="rounded-[12px] bg-[var(--danger-soft)] p-3 text-xs text-[var(--danger)]"
                          >
                            {job.error_message}
                          </div>
                        )}

                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-1.5">
                            {(job.status === "running" ||
                              job.status === "queued" ||
                              job.status === "rendering_hardsub") && (
                              <button
                                type="button"
                                disabled={busyJobAction}
                                onClick={() => handleJobAction(() => api.cancelJob(job.id))}
                                className="btn-danger inline-flex min-h-[36px] items-center gap-1.5 px-3 text-xs disabled:opacity-45"
                              >
                                <StopCircle className="h-3.5 w-3.5" aria-hidden="true" />
                                Cancel
                              </button>
                            )}
                            {(job.status === "failed" ||
                              job.status === "cancelled" ||
                              job.status === "completed" ||
                              job.status === "awaiting_review") && (
                              <button
                                type="button"
                                disabled={busyJobAction}
                                onClick={() => handleJobAction(() => api.retryJob(job.id))}
                                className="apple-pill inline-flex min-h-[36px] items-center gap-1.5 px-3 text-xs disabled:opacity-45"
                              >
                                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                                Retry
                              </button>
                            )}
                            {job.status !== "running" && job.status !== "rendering_hardsub" && (
                              <button
                                type="button"
                                disabled={busyJobAction}
                                aria-label={`Delete ${title}`}
                                onClick={() => handleJobAction(() => api.deleteJob(job.id))}
                                className="apple-pill flex h-9 w-9 items-center justify-center disabled:opacity-45"
                              >
                                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                              </button>
                            )}
                          </div>

                          <button
                            type="button"
                            aria-expanded={logsExpanded}
                            onClick={() => setLogsExpanded((v) => !v)}
                            className="apple-pill inline-flex min-h-[36px] items-center gap-1.5 px-3 text-xs"
                          >
                            <Terminal className="h-3.5 w-3.5" aria-hidden="true" />
                            <span>Logs</span>
                          </button>
                        </div>

                        {logsExpanded && (
                          <div className="space-y-1.5">
                            <div className="flex items-center justify-between gap-2 text-[11px] text-[var(--ink-muted)]">
                              <button
                                type="button"
                                onClick={() => setNewestLogsFirst((v) => !v)}
                                className="apple-pill px-2.5 py-1 text-[11px]"
                              >
                                {newestLogsFirst ? "Newest first" : "Oldest first"}
                              </button>
                              {!autoScroll && (
                                <button
                                  type="button"
                                  onClick={jumpToLatestLogs}
                                  className="apple-cta px-2.5 py-1 text-[11px]"
                                >
                                  Jump to latest
                                </button>
                              )}
                            </div>
                            <div
                              ref={mobileLogContainerRef}
                              onScroll={(e) => handleLogScroll(e.currentTarget)}
                              className="h-44 overflow-y-auto rounded-[12px] bg-[var(--bg)] p-3 mono text-[11px] space-y-1"
                            >
                              {orderedLogs.length === 0 ? (
                                <div className="text-[var(--ink-muted)]">No log entries yet.</div>
                              ) : (
                                orderedLogs.map((l) => (
                                  <div key={l.id} className="leading-relaxed break-words">
                                    <span className="text-[var(--ink-muted)]">{formatLocalTime(l.created_at)}</span>{" "}
                                    <span className={l.level === "ERROR" ? "text-[var(--danger)]" : ""}>
                                      {l.message}
                                    </span>
                                  </div>
                                ))
                              )}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </article>
                );
              })}

              {jobs.length > 4 && (
                <button
                  type="button"
                  onClick={() => setShowAllQueue((v) => !v)}
                  className="apple-pill min-h-[40px] w-full text-xs font-medium text-[var(--ink-muted)]"
                >
                  {showAllQueue ? "Show fewer" : `Show all (${jobs.length})`}
                </button>
              )}
            </div>
          )}
        </div>

        {/* Desktop Progress Monitor (lg+) */}
        <div className="hidden lg:block lg:col-span-7 space-y-5">
          {!selected || !selectedParsed ? (
            <div className="apple-card p-10 text-center text-sm text-[var(--ink-muted)]">
              Select a video from the queue to monitor progress.
            </div>
          ) : (
            <>
              <div className="apple-card p-6 space-y-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 flex-1 space-y-1.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="truncate text-base font-semibold tracking-tight">
                        {selectedParsed.title}
                      </h3>
                      <span className="shrink-0 rounded-full bg-[var(--pill-bg)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--ink-muted)]">
                        {selectedParsed.sourceTag}
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--ink-muted)]">
                      <span>{buildStatusSummary(selected, nowMs)}</span>
                      <button
                        type="button"
                        onClick={() => handleCopyJobId(selected.id)}
                        title={`Job ID: ${selected.id} (click to copy)`}
                        aria-label={`Copy job ID ${selected.id}`}
                        className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] text-[var(--ink-muted)] hover:bg-[var(--pill-bg)] hover:text-[var(--ink)] transition-colors"
                      >
                        {copiedId === selected.id ? (
                          <>
                            <Check className="h-3 w-3 text-[var(--ok)]" aria-hidden="true" />
                            <span>Copied</span>
                          </>
                        ) : (
                          <>
                            <Copy className="h-3 w-3" aria-hidden="true" />
                            <span>Copy ID</span>
                          </>
                        )}
                      </button>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    {(selected.status === "awaiting_review" || selected.status === "completed") && (
                      <button
                        type="button"
                        onClick={() => onOpenEditor(selected.id)}
                        className="apple-cta inline-flex min-h-[38px] items-center gap-1.5 px-4 text-xs"
                      >
                        <Subtitles className="h-3.5 w-3.5" aria-hidden="true" />
                        {selected.status === "awaiting_review" ? "Review Subtitles" : "Open Editor"}
                      </button>
                    )}
                    {selected.status === "completed" &&
                      selected.stages.some(
                        (st) => st.stage_name === "hardsub_render" && st.status === "completed",
                      ) && (
                        <button
                          type="button"
                          onClick={() =>
                            setPublishModalJob({
                              id: selected.id,
                              title: String(selected.metadata?.translated_title || selectedParsed.title),
                            })
                          }
                          className="apple-pill inline-flex min-h-[38px] items-center gap-1.5 px-3.5 text-xs"
                        >
                          <Send className="h-3.5 w-3.5" aria-hidden="true" />
                          Publish
                        </button>
                      )}
                    {(selected.status === "running" ||
                      selected.status === "queued" ||
                      selected.status === "rendering_hardsub") && (
                      <button
                        type="button"
                        disabled={busyJobAction}
                        onClick={() => handleJobAction(() => api.cancelJob(selected.id))}
                        className="btn-danger inline-flex min-h-[38px] items-center gap-1.5 px-3.5 text-xs disabled:opacity-45"
                      >
                        <StopCircle className="h-3.5 w-3.5" aria-hidden="true" />
                        Cancel
                      </button>
                    )}
                    {(selected.status === "failed" ||
                      selected.status === "cancelled" ||
                      selected.status === "completed" ||
                      selected.status === "awaiting_review") && (
                      <button
                        type="button"
                        disabled={busyJobAction}
                        onClick={() => handleJobAction(() => api.retryJob(selected.id))}
                        className="apple-pill inline-flex min-h-[38px] items-center gap-1.5 px-3.5 text-xs disabled:opacity-45"
                      >
                        <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                        Retry
                      </button>
                    )}
                    {selected.status !== "running" && selected.status !== "rendering_hardsub" && (
                      <button
                        type="button"
                        disabled={busyJobAction}
                        aria-label={`Delete job ${selectedParsed.title}`}
                        onClick={() => handleJobAction(() => api.deleteJob(selected.id))}
                        className="apple-pill flex h-9 w-9 items-center justify-center disabled:opacity-45"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    )}
                  </div>
                </div>

                {selected.error_message && (
                  <div
                    role="alert"
                    className="rounded-[14px] bg-[var(--danger-soft)] p-3.5 text-xs text-[var(--danger)]"
                  >
                    {selected.error_message}
                  </div>
                )}

                <PhaseStepper job={selected} nowMs={nowMs} />

                {selected.publish_history && selected.publish_history.length > 0 && (
                  <div className="space-y-1.5">
                    <div className="text-[11px] font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                      Social Uploads
                    </div>
                    <PublishStatusStrip history={selected.publish_history} detailed />
                  </div>
                )}

                <div>
                  <button
                    type="button"
                    aria-expanded={showTechnicalStages}
                    onClick={() => setShowTechnicalStages((v) => !v)}
                    className="apple-pill inline-flex min-h-[34px] items-center gap-1.5 px-3.5 text-xs text-[var(--ink-muted)]"
                  >
                    {showTechnicalStages ? (
                      <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                    ) : (
                      <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                    <span>Technical Breakdown ({selected.stages.length} stages)</span>
                  </button>

                  {showTechnicalStages && (
                    <div className="mt-3 grid grid-cols-3 gap-2 xl:grid-cols-4">
                      {selected.stages.map((st) => {
                        const liveElapsed = stageDurationSec(st, nowMs);
                        return (
                          <div
                            key={st.stage_name}
                            className={`rounded-[14px] px-3 py-2.5 text-xs ${
                              st.status === "running"
                                ? "bg-[var(--accent-soft)] text-[var(--accent-ink)]"
                                : "bg-[var(--surface-2)]"
                            }`}
                          >
                            <div className="flex items-center gap-1.5 font-medium">
                              <StageIcon status={st.status} />
                              <span className="truncate">
                                {STAGE_LABELS[st.stage_name] || st.stage_name}
                              </span>
                            </div>
                            <div className="mt-1 text-[11px] mono text-[var(--ink-muted)]">
                              {liveElapsed !== null ? formatElapsed(liveElapsed) : st.status}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>

              {/* Collapsible Console Logs Bar */}
              <div className="apple-card p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5 text-xs min-w-0 flex-1">
                    <Terminal className="h-4 w-4 shrink-0 text-[var(--ink-muted)]" aria-hidden="true" />
                    <span className="font-medium shrink-0">{buildStatusSummary(selected, nowMs)}</span>
                    {lastLogAgeSec !== null && (
                      <span className="mono shrink-0 text-[var(--ink-muted)]">
                        ({formatElapsed(lastLogAgeSec)} ago)
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-2">
                    {logsExpanded && (
                      <>
                        <button
                          type="button"
                          onClick={() => setNewestLogsFirst((v) => !v)}
                          className="apple-pill inline-flex min-h-[32px] items-center gap-1 px-2.5 text-[11px] text-[var(--ink-muted)]"
                        >
                          {newestLogsFirst ? "Newest first" : "Oldest first"}
                        </button>
                        {!autoScroll && (
                          <button
                            type="button"
                            onClick={jumpToLatestLogs}
                            className="apple-cta inline-flex min-h-[32px] items-center gap-1 px-2.5 text-[11px]"
                          >
                            Jump to latest
                          </button>
                        )}
                      </>
                    )}
                    <button
                      type="button"
                      aria-expanded={logsExpanded}
                      onClick={() => setLogsExpanded((v) => !v)}
                      className="apple-pill inline-flex min-h-[36px] items-center gap-1.5 px-3.5 text-xs"
                    >
                      <span>Console Logs</span>
                      {logsExpanded ? (
                        <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                      ) : (
                        <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                      )}
                    </button>
                  </div>
                </div>

                {latestLogEntry && (
                  <div className="rounded-[10px] bg-[var(--surface-2)]/80 px-3 py-2 mono text-[11px] truncate text-[var(--ink)]">
                    <span className="text-[var(--ink-muted)]">{formatLocalTime(latestLogEntry.created_at)}</span>{" "}
                    {latestLogEntry.stage_name && (
                      <span className="text-[var(--accent-ink)]">[{latestLogEntry.stage_name}]</span>
                    )}{" "}
                    <span className={latestLogEntry.level === "ERROR" ? "text-[var(--danger)]" : ""}>
                      {latestLogEntry.message}
                    </span>
                  </div>
                )}

                {logsExpanded && (
                  <div
                    ref={logContainerRef}
                    onScroll={(e) => handleLogScroll(e.currentTarget)}
                    className="h-56 overflow-y-auto rounded-[14px] bg-[var(--bg)] p-3.5 mono text-xs space-y-1 ring-1 ring-inset ring-[var(--specular)]"
                  >
                    {orderedLogs.length === 0 ? (
                      <div className="text-[var(--ink-muted)]">No log entries yet.</div>
                    ) : (
                      orderedLogs.map((l) => (
                        <div key={l.id} className="leading-relaxed break-words">
                          <span className="text-[var(--ink-muted)]">{formatLocalTime(l.created_at)}</span>{" "}
                          {l.stage_name && (
                            <span className="text-[var(--accent-ink)]">[{l.stage_name}]</span>
                          )}{" "}
                          <span className={l.level === "ERROR" ? "text-[var(--danger)]" : ""}>
                            {l.message}
                          </span>
                        </div>
                      ))
                    )}
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </section>

      {/* macOS Sheet Modal: Job Settings & Advanced Settings */}
      {settingsOpen && (
        <div
          className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-black/60 sm:p-4 backdrop-blur-md"
          onClick={() => setSettingsOpen(false)}
          role="presentation"
        >
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="settings-sheet-title"
            onClick={(e) => e.stopPropagation()}
            className="flex max-h-[88dvh] w-full max-w-2xl flex-col overflow-hidden rounded-t-[24px] sm:rounded-[24px] bg-[var(--sheet)] text-[var(--ink)] shadow-2xl ring-1 ring-inset ring-[var(--specular)]"
          >
            <div className="flex shrink-0 items-center justify-between border-b border-[var(--hairline)] px-5 sm:px-6 py-4">
              <h2 id="settings-sheet-title" className="text-base font-semibold tracking-tight">
                Translation Settings
              </h2>
              <button
                type="button"
                aria-label="Close Settings"
                onClick={() => setSettingsOpen(false)}
                className="apple-pill flex h-9 w-9 items-center justify-center"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            <div className="overflow-y-auto p-4 sm:p-6 space-y-6">
              {/* Group 0: Output & Workflow */}
              <div className="space-y-2">
                <h3 className="px-2 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                  Output &amp; Workflow
                </h3>
                <div className="divide-y divide-[var(--hairline)] rounded-[16px] bg-[var(--sheet-group)]">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-3.5">
                    <label htmlFor="set-output-format" className="min-w-0 flex-1">
                      <span className="block text-sm font-medium">Output Format</span>
                      <span className="block text-xs text-[var(--ink-muted)]">
                        Choose whether to burn subtitles into MP4 or export subtitle files only.
                      </span>
                    </label>
                    <select
                      id="set-output-format"
                      value={hardsubMode}
                      onChange={(e) => setHardsubMode(e.target.value as "id" | "bilingual" | "none")}
                      className="apple-input min-h-[40px] sm:w-56 px-3 text-xs"
                    >
                      <option value="id">Video with Burned Subtitles (MP4)</option>
                      <option value="bilingual">Bilingual Subtitled Video (MP4)</option>
                      <option value="none">Subtitle File Only (.SRT)</option>
                    </select>
                  </div>

                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-3.5">
                    <label htmlFor="set-style" className="min-w-0 flex-1">
                      <span className="block text-sm font-medium">Dialogue Style</span>
                      <span className="block text-xs text-[var(--ink-muted)]">
                        Sets the tone and phrasing register used for translated lines.
                      </span>
                    </label>
                    <select
                      id="set-style"
                      value={translationStyle}
                      onChange={(e) => setTranslationStyle(e.target.value)}
                      className="apple-input min-h-[40px] sm:w-56 px-3 text-xs"
                    >
                      <option value="natural_drama">Natural Drama</option>
                      <option value="historical_drama">Historical / Xianxia</option>
                      <option value="casual_colloquial">Casual Dialogue</option>
                      <option value="faithful">Faithful</option>
                    </select>
                  </div>

                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-3.5">
                    <label htmlFor="set-hints" className="min-w-0 flex-1">
                      <span className="block text-sm font-medium">Character &amp; Term Hints</span>
                      <span className="block text-xs text-[var(--ink-muted)]">
                        Optional names or lore terms to recognize accurately, comma separated.
                      </span>
                    </label>
                    <input
                      id="set-hints"
                      type="text"
                      value={hotwords}
                      onChange={(e) => setHotwords(e.target.value)}
                      placeholder="e.g. Qingxiao, Rover"
                      className="apple-input min-h-[40px] sm:w-56 px-3 text-xs"
                    />
                  </div>

                  <div className="px-4 py-3.5">
                    <ToggleSwitch
                      id="set-isolate-vocals"
                      checked={cleanBgm}
                      onChange={setCleanBgm}
                      label="Isolate Vocals (Remove BGM)"
                      description="Separates loud background music before speech recognition."
                    />
                  </div>

                  <div className="px-4 py-3.5">
                    <ToggleSwitch
                      id="set-review-first"
                      checked={requireHumanReview}
                      onChange={setRequireHumanReview}
                      label="Review Subtitles Before Rendering"
                      description="Pauses after translation so you can polish lines before burning MP4."
                    />
                  </div>
                </div>
              </div>

              {/* Group 1: Audio & Speech Recognition */}
              <div className="space-y-2">
                <h3 className="px-2 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                  Audio &amp; Speech Recognition
                </h3>
                <div className="divide-y divide-[var(--hairline)] rounded-[16px] bg-[var(--sheet-group)]">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-3.5">
                    <label htmlFor="adv-asr-model" className="min-w-0 flex-1">
                      <span className="block text-sm font-medium">Speech Model</span>
                      <span className="block text-xs text-[var(--ink-muted)]">
                        Primary model used to transcribe spoken Mandarin dialogue.
                      </span>
                    </label>
                    <select
                      id="adv-asr-model"
                      value={asrModel}
                      onChange={(e) => setAsrModel(e.target.value)}
                      className="apple-input min-h-[40px] sm:w-56 px-3 text-xs"
                    >
                      {asrModels.length === 0 ? (
                        <option value="qwen3-asr-1.7b">Qwen3-ASR-1.7B</option>
                      ) : (
                        asrModels.map((m) => (
                          <option key={m.key} value={m.key}>
                            {m.display_name}
                          </option>
                        ))
                      )}
                    </select>
                  </div>

                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-3.5">
                    <label htmlFor="adv-sep-mode" className="min-w-0 flex-1">
                      <span className="block text-sm font-medium">Vocal Isolation Mode</span>
                      <span className="block text-xs text-[var(--ink-muted)]">
                        Controls how aggressively background music is separated before transcription.
                      </span>
                    </label>
                    <select
                      id="adv-sep-mode"
                      value={separationStrategy}
                      onChange={(e) =>
                        setSeparationStrategy(
                          e.target.value as "dynamic_cascade" | "full_dual" | "tiger_only" | "roformer_only",
                        )
                      }
                      className="apple-input min-h-[40px] sm:w-56 px-3 text-xs"
                    >
                      <option value="dynamic_cascade">Smart Adaptive</option>
                      <option value="full_dual">Full Dual Pass</option>
                      <option value="tiger_only">TIGER-DnR Only</option>
                      <option value="roformer_only">BS-RoFormer Only</option>
                    </select>
                  </div>

                  <div className="px-4 py-3.5">
                    <ToggleSwitch
                      id="adv-secondary-asr"
                      checked={enableSecondary}
                      onChange={setEnableSecondary}
                      label="Double-Check Uncertain Lines"
                      description="Re-checks noisy or unclear lines with a second speech model."
                    />
                  </div>

                  <div className="px-4 py-3.5">
                    <ToggleSwitch
                      id="adv-lip-sync"
                      checked={enableAlignment}
                      onChange={setEnableAlignment}
                      label="Tight Lip-Sync Timing"
                      description="Refines word boundaries so subtitles appear right as speech starts."
                    />
                  </div>

                  <div className="px-4 py-3.5">
                    <ToggleSwitch
                      id="adv-laya-triage"
                      checked={enableLayaTriage}
                      onChange={setEnableLayaTriage}
                      label="Smart Silence & Noise Filter"
                      description="Routes music-heavy segments and filters non-dialogue noise."
                    />
                  </div>
                </div>
              </div>

              {/* Group 2: Translation & Subtitle Style */}
              <div className="space-y-2">
                <h3 className="px-2 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                  Translation &amp; Subtitle Style
                </h3>
                <div className="divide-y divide-[var(--hairline)] rounded-[16px] bg-[var(--sheet-group)]">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-3.5">
                    <label htmlFor="adv-gguf-model" className="min-w-0 flex-1">
                      <span className="block text-sm font-medium">Translation Model</span>
                      <span className="block text-xs text-[var(--ink-muted)]">
                        Local language model used to translate dialogue into natural subtitles.
                      </span>
                    </label>
                    <select
                      id="adv-gguf-model"
                      value={ggufModel}
                      onChange={(e) => setGgufModel(e.target.value)}
                      className="apple-input min-h-[40px] sm:w-56 px-3 text-xs"
                    >
                      <option value="">Local LLM (Default)</option>
                      {ggufFiles.map((f) => (
                        <option key={f.path} value={f.path}>
                          {f.name} ({f.size_gb} GB)
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="flex items-center justify-between gap-3 px-4 py-3.5">
                    <label htmlFor="adv-ctx-window" className="min-w-0 flex-1">
                      <span className="block text-sm font-medium">Dialogue Context Memory</span>
                      <span className="block text-xs text-[var(--ink-muted)]">
                        Surrounding lines shared to keep names and pronouns consistent.
                      </span>
                    </label>
                    <input
                      id="adv-ctx-window"
                      type="number"
                      min={0}
                      max={10}
                      value={contextWindow}
                      onChange={(e) => setContextWindow(Number(e.target.value))}
                      className="apple-input min-h-[38px] w-20 px-3 text-center text-xs mono"
                    />
                  </div>

                  <div className="flex items-center justify-between gap-3 px-4 py-3.5">
                    <label htmlFor="adv-max-chars" className="min-w-0 flex-1">
                      <span className="block text-sm font-medium">Max Characters per Line</span>
                      <span className="block text-xs text-[var(--ink-muted)]">
                        Wraps longer subtitles onto two lines once a line passes this length.
                      </span>
                    </label>
                    <input
                      id="adv-max-chars"
                      type="number"
                      min={20}
                      max={80}
                      value={maxCharsPerLine}
                      onChange={(e) => setMaxCharsPerLine(Number(e.target.value))}
                      className="apple-input min-h-[38px] w-20 px-3 text-center text-xs mono"
                    />
                  </div>
                </div>
              </div>

              {/* Group 3: Download & Compute */}
              <div className="space-y-2">
                <h3 className="px-2 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                  Download &amp; Compute
                </h3>
                <div className="divide-y divide-[var(--hairline)] rounded-[16px] bg-[var(--sheet-group)]">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-3.5">
                    <label htmlFor="adv-dl-quality" className="min-w-0 flex-1">
                      <span className="block text-sm font-medium">Bilibili Stream Quality</span>
                      <span className="block text-xs text-[var(--ink-muted)]">
                        Preferred video resolution when downloading from Bilibili links.
                      </span>
                    </label>
                    <select
                      id="adv-dl-quality"
                      value={downloadQuality}
                      onChange={(e) => setDownloadQuality(e.target.value as "best" | "1080" | "720")}
                      className="apple-input min-h-[40px] sm:w-56 px-3 text-xs"
                    >
                      <option value="best">Best available</option>
                      <option value="1080">Up to 1080p</option>
                      <option value="720">Up to 720p</option>
                    </select>
                  </div>

                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-3.5">
                    <label htmlFor="adv-cookies" className="min-w-0 flex-1">
                      <span className="block text-sm font-medium">Browser Cookies</span>
                      <span className="block text-xs text-[var(--ink-muted)]">
                        Optional logged-in browser profile for member-only 1080p Bilibili streams.
                      </span>
                    </label>
                    <select
                      id="adv-cookies"
                      value={cookiesBrowser}
                      onChange={(e) => setCookiesBrowser(e.target.value)}
                      className="apple-input min-h-[40px] sm:w-56 px-3 text-xs"
                    >
                      <option value="">None</option>
                      <option value="edge">Microsoft Edge</option>
                      <option value="chrome">Google Chrome</option>
                      <option value="firefox">Firefox</option>
                      <option value="brave">Brave</option>
                    </select>
                  </div>

                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-3.5">
                    <label htmlFor="adv-precision" className="min-w-0 flex-1">
                      <span className="block text-sm font-medium">GPU Precision</span>
                      <span className="block text-xs text-[var(--ink-muted)]">
                        Lower precision runs faster and uses less GPU memory on RTX cards.
                      </span>
                    </label>
                    <select
                      id="adv-precision"
                      value={precision}
                      onChange={(e) => setPrecision(e.target.value)}
                      className="apple-input min-h-[40px] sm:w-56 px-3 text-xs"
                    >
                      <option value="bfloat16">bfloat16 (Recommended)</option>
                      <option value="float16">float16</option>
                      <option value="float32">float32 (Full)</option>
                    </select>
                  </div>

                  <div className="px-4 py-3.5">
                    <ToggleSwitch
                      id="adv-remove-wm"
                      checked={removeWatermark}
                      onChange={setRemoveWatermark}
                      label="Auto-Remove Watermarks & Disclaimers (VSR)"
                      description="Auto-detects static corner logos and disclaimer overlays and erases them with VSR Big-LaMa GPU inpainting."
                    />
                  </div>
                  <div className="px-4 py-3.5">
                    <ToggleSwitch
                      id="adv-remove-hardsubs"
                      checked={removeHardsubs}
                      onChange={setRemoveHardsubs}
                      label="Auto-Remove Burned-In Subtitles (VSR)"
                      description="Auto-detects the bottom Chinese hardsub band and dynamically erases source subtitles per frame before burning your translated subtitles."
                    />
                  </div>

                  <div className="px-4 py-3.5">
                    <ToggleSwitch
                      id="adv-skip-trans"
                      checked={skipTranslation}
                      onChange={setSkipTranslation}
                      label="Transcript Only (Skip Translation)"
                      description="Exports timed Chinese subtitles without running the translation model."
                    />
                  </div>
                </div>
              </div>

              {/* Group 4: Drama Dubbing (Optional) */}
              <div className="space-y-2">
                <h3 className="px-2 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                  Drama Dubbing (Optional)
                </h3>
                <div className="divide-y divide-[var(--hairline)] rounded-[16px] bg-[var(--sheet-group)]">
                  <div className="px-4 py-3.5">
                    <ToggleSwitch
                      id="adv-diarization"
                      checked={enableDiarization}
                      onChange={setEnableDiarization}
                      label="Speaker Diarization (Nemotron)"
                      description="Identifies speaker turns and overlaps so lines can map to characters."
                    />
                  </div>

                  <div className="px-4 py-3.5">
                    <ToggleSwitch
                      id="adv-char-registry"
                      checked={enableCharacterRegistry}
                      onChange={(next) => {
                        setEnableCharacterRegistry(next);
                        if (next && !enableDiarization) setEnableDiarization(true);
                      }}
                      label="Character Registry (3D-Speaker CAM++)"
                      description="Matches speakers across episodes and extracts clean reference voice clips."
                    />
                  </div>

                  <div className="px-4 py-3.5">
                    <ToggleSwitch
                      id="adv-emotion-analysis"
                      checked={enableEmotionAnalysis}
                      onChange={setEnableEmotionAnalysis}
                      label="Emotion &amp; Delivery Analysis"
                      description="Analyzes acoustic prosody, transcript cues, and context for expressive dubbing."
                    />
                  </div>

                  <div className="px-4 py-3.5">
                    <ToggleSwitch
                      id="adv-enable-dubbing"
                      checked={enableDubbing}
                      onChange={(next) => {
                        setEnableDubbing(next);
                        if (next) {
                          setEnableDiarization(true);
                          setEnableCharacterRegistry(true);
                          setEnableEmotionAnalysis(true);
                          setCleanBgm(true);
                        }
                      }}
                      label="Drama Dubbing Mode (TTS + Mix)"
                      description="Synthesizes multi-speaker dubbed voices and mixes with separated BGM/SFX stems."
                    />
                  </div>

                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-3.5">
                    <label htmlFor="adv-tts-model" className="min-w-0 flex-1">
                      <span className="block text-sm font-medium">TTS Engine</span>
                      <span className="block text-xs text-[var(--ink-muted)]">
                        Voice synthesis model used when Drama Dubbing Mode is enabled.
                      </span>
                    </label>
                    <select
                      id="adv-tts-model"
                      value={ttsModel}
                      onChange={(e) => setTtsModel(e.target.value)}
                      className="apple-input min-h-[40px] sm:w-56 px-3 text-xs"
                    >
                      {TTS_ENGINE_OPTIONS.map((opt) => (
                        <option key={opt.key} value={opt.key}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-3.5">
                    <label htmlFor="adv-dub-mux" className="min-w-0 flex-1">
                      <span className="block text-sm font-medium">Audio Mux Mode</span>
                      <span className="block text-xs text-[var(--ink-muted)]">
                        Controls how dubbed audio is packaged with the rendered MP4.
                      </span>
                    </label>
                    <select
                      id="adv-dub-mux"
                      value={dubbingAudioMode}
                      onChange={(e) => setDubbingAudioMode(e.target.value as DubbingAudioMode)}
                      className="apple-input min-h-[40px] sm:w-56 px-3 text-xs"
                    >
                      {DUBBING_AUDIO_MODES.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>

              {/* Group 4: Auto-Publish After Render */}
              {publishAccounts.length > 0 && (
                <div className="space-y-2">
                  <h3 className="px-2 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                    Auto-Publish After Render
                  </h3>
                  <div className="divide-y divide-[var(--hairline)] rounded-[16px] bg-[var(--sheet-group)]">
                    {publishAccounts.map((acc) => {
                      const active = autoPublishIds.includes(acc.id);
                      return (
                        <div key={acc.id} className="px-4 py-3.5">
                          <ToggleSwitch
                            id={`adv-autopub-${acc.id}`}
                            checked={active}
                            onChange={(checked) =>
                              setAutoPublishIds((prev) =>
                                checked
                                  ? [...prev, acc.id]
                                  : prev.filter((item) => item !== acc.id),
                              )
                            }
                            label={acc.label}
                            description={`Automatically upload rendered MP4 to ${
                              acc.platform === "facebook"
                                ? "Facebook Page"
                                : acc.platform === "instagram"
                                  ? "Instagram"
                                  : "X"
                            } when finished.`}
                          />
                        </div>
                      );
                    })}
                    {publishAccounts.some(
                      (a) => a.platform === "facebook" && autoPublishIds.includes(a.id),
                    ) && (
                      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-3.5">
                        <label htmlFor="adv-fb-fmt" className="min-w-0 flex-1">
                          <span className="block text-sm font-medium">Facebook Upload Format</span>
                          <span className="block text-xs text-[var(--ink-muted)]">
                            Choose Feed Video, Reel, Auto, or Both (uploads Video + Reel).
                          </span>
                        </label>
                        <select
                          id="adv-fb-fmt"
                          value={autoPublishFbFormat}
                          onChange={(e) =>
                            setAutoPublishFbFormat(
                              e.target.value as "auto" | "video" | "reel" | "both",
                            )
                          }
                          className="apple-input min-h-[40px] sm:w-56 px-3 text-xs"
                        >
                          <option value="both">Both (Video + Reel)</option>
                          <option value="auto">Auto (by aspect ratio)</option>
                          <option value="video">Feed Video only</option>
                          <option value="reel">Reel only</option>
                        </select>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>

            <div className="flex shrink-0 justify-end border-t border-[var(--hairline)] px-5 sm:px-6 py-3.5 pb-[calc(14px+env(safe-area-inset-bottom))] sm:pb-3.5">
              <button
                type="button"
                onClick={() => setSettingsOpen(false)}
                className="apple-cta min-h-[42px] w-full sm:w-auto px-7 text-xs"
              >
                Done
              </button>
            </div>
          </div>
        </div>
      )}

      <PublishSheet
        open={Boolean(publishModalJob)}
        onClose={() => setPublishModalJob(null)}
        jobId={publishModalJob?.id ?? null}
        jobTitle={publishModalJob?.title ?? ""}
      />

      <MassUploadSheet
        open={massUploadOpen}
        onClose={() => setMassUploadOpen(false)}
        baseConfig={buildPipelineConfig()}
        downloadQuality={downloadQuality}
        cookiesBrowser={cookiesBrowser}
        onQueued={(created, skippedCount) => {
          const skipNote = skippedCount > 0 ? ` (${skippedCount} invalid skipped)` : "";
          setFormSuccess(
            `Mass Upload queued ${created.length} hands-free video${created.length === 1 ? "" : "s"} (No HITL)${skipNote}.`,
          );
          if (created[0]) onSelectJob(created[0].id);
          onRefresh();
        }}
      />
    </div>
  );
}

function PublishStatusStrip({
  history,
  detailed = false,
}: {
  history: PublishHistoryRecord[];
  detailed?: boolean;
}) {
  return (
    <div className={detailed ? "space-y-2" : "flex flex-wrap gap-1.5 pt-0.5"}>
      {history.map((rec) => {
        const isOk = rec.status === "published";
        const isFail = rec.status === "failed";
        const badgeStyle = isOk
          ? "bg-[var(--ok-soft)] text-[var(--ok)]"
          : isFail
            ? "bg-[var(--danger-soft)] text-[var(--danger)]"
            : "bg-[var(--accent-soft)] text-[var(--accent-ink)]";

        if (detailed) {
          return (
            <div
              key={rec.id}
              className="rounded-[12px] bg-[var(--surface-2)] px-3.5 py-2.5 text-xs space-y-1"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  {isOk ? (
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[var(--ok)]" aria-hidden="true" />
                  ) : isFail ? (
                    <XCircle className="h-3.5 w-3.5 shrink-0 text-[var(--danger)]" aria-hidden="true" />
                  ) : (
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--accent-ink)]" aria-hidden="true" />
                  )}
                  <span className="truncate font-semibold">{rec.account_label || rec.platform}</span>
                  <span className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-semibold capitalize ${badgeStyle}`}>
                    {rec.status}
                  </span>
                </div>
                {rec.post_url && (
                  <a
                    href={rec.post_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex shrink-0 items-center gap-1 text-[var(--accent-ink)] hover:underline"
                  >
                    <span>View Post</span>
                    <ExternalLink className="h-3 w-3" aria-hidden="true" />
                  </a>
                )}
              </div>
              {rec.error_message && (
                <div className="text-[11px] text-[var(--danger)] break-words">
                  {rec.error_message}
                </div>
              )}
            </div>
          );
        }

        return rec.post_url ? (
          <a
            key={rec.id}
            href={rec.post_url}
            target="_blank"
            rel="noreferrer"
            title={rec.error_message || `${rec.account_label}: ${rec.status}`}
            className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-medium ${badgeStyle}`}
          >
            <CheckCircle2 className="h-3 w-3 shrink-0" aria-hidden="true" />
            <span className="truncate max-w-[140px]">{rec.account_label || rec.platform}</span>
            <ExternalLink className="h-2.5 w-2.5 shrink-0" aria-hidden="true" />
          </a>
        ) : (
          <span
            key={rec.id}
            title={rec.error_message || `${rec.account_label}: ${rec.status}`}
            className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-medium ${badgeStyle}`}
          >
            {isFail ? (
              <XCircle className="h-3 w-3 shrink-0" aria-hidden="true" />
            ) : (
              <Loader2 className="h-3 w-3 shrink-0 animate-spin" aria-hidden="true" />
            )}
            <span className="truncate max-w-[160px]">
              {rec.account_label || rec.platform}: {rec.status}
            </span>
          </span>
        );
      })}
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const styles: Record<string, string> = {
    completed: "bg-[var(--ok-soft)] text-[var(--ok)]",
    running: "bg-[var(--accent-soft)] text-[var(--accent-ink)]",
    rendering_hardsub: "bg-[var(--accent-soft)] text-[var(--accent-ink)]",
    awaiting_review: "bg-[var(--accent-soft)] text-[var(--accent-ink)]",
    failed: "bg-[var(--danger-soft)] text-[var(--danger)]",
    cancelled: "bg-[var(--pill-bg)] text-[var(--ink-muted)]",
    queued: "bg-[var(--pill-bg)] text-[var(--ink-muted)]",
  };
  const labels: Record<string, string> = {
    awaiting_review: "Ready for Review",
    rendering_hardsub: "Rendering",
    completed: "Completed",
    running: "Processing",
    failed: "Failed",
    cancelled: "Cancelled",
    queued: "Queued",
  };
  return (
    <span
      className={`shrink-0 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
        styles[status] || styles.queued
      }`}
    >
      {labels[status] || status}
    </span>
  );
}

function StageIcon({ status }: { status: string }) {
  if (status === "completed")
    return <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[var(--ok)]" aria-hidden="true" />;
  if (status === "running")
    return <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--accent-ink)]" aria-hidden="true" />;
  if (status === "failed")
    return <XCircle className="h-3.5 w-3.5 shrink-0 text-[var(--danger)]" aria-hidden="true" />;
  if (status === "skipped")
    return <MinusCircle className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" aria-hidden="true" />;
  return <Circle className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" aria-hidden="true" />;
}
