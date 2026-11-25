import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Circle,
  Download,
  FileVideo,
  Link2,
  Loader2,
  MinusCircle,
  RotateCcw,
  Search,
  SlidersHorizontal,
  StopCircle,
  Subtitles,
  Trash2,
  UploadCloud,
  X,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import type { JobLogEntry, JobRecord, ModelsResponse } from "../types";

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

const STAGE_LABELS: Record<string, string> = {
  download: "Download",
  audio_extraction: "Extract",
  audio_preprocessing: "Preprocess",
  vad: "VAD",
  source_separation: "Separate",
  asr: "Transcribe",
  diarization: "Speakers",
  alignment: "Align",
  translation: "Translate",
  subtitle_generation: "Subtitles",
  export: "Export",
  hardsub_render: "Burn",
};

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
  // New job composer state
  const [sourceMode, setSourceMode] = useState<"local" | "bilibili">("local");
  const [files, setFiles] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [formSuccess, setFormSuccess] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  // Bilibili URL state
  const [bilibiliUrl, setBilibiliUrl] = useState("");
  const [downloadQuality, setDownloadQuality] = useState<"best" | "1080" | "720">("best");
  const [cookiesBrowser, setCookiesBrowser] = useState<string>("");
  const [probing, setProbing] = useState(false);
  const [probeInfo, setProbeInfo] = useState<BilibiliProbeInfo | null>(null);

  // Primary choices
  const [targetLanguage, setTargetLanguage] = useState<"en" | "id">("en");
  const [hardsubMode, setHardsubMode] = useState<"id" | "bilingual" | "none">("id");
  const [cleanBgm, setCleanBgm] = useState(false);
  const [requireHumanReview, setRequireHumanReview] = useState(true);

  // Collapsed advanced options
  const [showOptions, setShowOptions] = useState(false);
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
  const [translationStyle, setTranslationStyle] = useState("natural_drama");
  const [contextWindow, setContextWindow] = useState(4);
  const [hotwords, setHotwords] = useState("");
  const [maxCharsPerLine, setMaxCharsPerLine] = useState(42);

  // Inspector state
  const [logs, setLogs] = useState<JobLogEntry[]>([]);
  const [busyJobAction, setBusyJobAction] = useState(false);
  const [autoScroll, setAutoScroll] = useState(true);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const logContainerRef = useRef<HTMLDivElement>(null);

  const asrModels = (models?.models || []).filter((m) => m.category === "asr");
  const ggufFiles = models?.gguf_files || [];
  const selected = jobs.find((j) => j.id === selectedJobId) || jobs[0] || null;

  useEffect(() => {
    const t = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, []);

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

  useEffect(() => {
    if (autoScroll && logContainerRef.current) {
      logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
    }
  }, [logs, autoScroll]);

  function addFiles(fileList: FileList | null) {
    if (!fileList) return;
    setFiles((prev) => [...prev, ...Array.from(fileList)]);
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
    if (sourceMode === "bilibili") {
      if (!bilibiliUrl.trim()) return;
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
        setFormSuccess(`Queued ${res.job.filename}`);
        onSelectJob(res.job.id);
        onRefresh();
      } catch (err) {
        setFormError(err instanceof Error ? err.message : String(err));
      } finally {
        setSubmitting(false);
      }
      return;
    }

    if (files.length === 0) return;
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

  const canSubmit = sourceMode === "local" ? files.length > 0 : Boolean(bilibiliUrl.trim());
  const lastLogAgeSec =
    logs.length > 0
      ? Math.max(0, (nowMs - new Date(logs[logs.length - 1].created_at).getTime()) / 1000)
      : null;

  return (
    <div className="space-y-6">
      {/* Top focal point: Compact New Job Composer */}
      <section aria-labelledby="new-job-heading" className="studio-card p-4 sm:p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h1 id="new-job-heading" className="text-base font-semibold tracking-tight">
            Translate Video
          </h1>
          <div
            role="tablist"
            aria-label="Video source"
            className="inline-flex rounded-lg border border-[var(--border-strong)] bg-[var(--bg)] p-0.5"
          >
            <button
              type="button"
              role="tab"
              aria-selected={sourceMode === "local"}
              onClick={() => {
                setSourceMode("local");
                setFormError(null);
              }}
              className={`flex min-h-[36px] items-center gap-1.5 rounded-md px-3 text-xs font-medium transition-colors ${
                sourceMode === "local"
                  ? "bg-[var(--surface-2)] text-[var(--ink)] font-semibold"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              <UploadCloud className="h-3.5 w-3.5" aria-hidden="true" />
              Local File
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={sourceMode === "bilibili"}
              onClick={() => {
                setSourceMode("bilibili");
                setFormError(null);
              }}
              className={`flex min-h-[36px] items-center gap-1.5 rounded-md px-3 text-xs font-medium transition-colors ${
                sourceMode === "bilibili"
                  ? "bg-[var(--surface-2)] text-[var(--ink)] font-semibold"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              <Link2 className="h-3.5 w-3.5" aria-hidden="true" />
              Bilibili URL
            </button>
          </div>
        </div>

        {/* Source input */}
        {sourceMode === "local" ? (
          <div className="space-y-2.5">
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
              className={`flex flex-col sm:flex-row items-center justify-between gap-3 rounded-lg border border-dashed px-4 py-4 transition-colors ${
                dragging
                  ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                  : "border-[var(--border-strong)] bg-[var(--bg)]"
              }`}
            >
              <div className="flex items-center gap-3 text-sm">
                <UploadCloud className="h-5 w-5 shrink-0 text-[var(--accent-ink)]" aria-hidden="true" />
                <div>
                  <span className="font-medium">Drop video files here</span>
                  <span className="ml-2 text-xs text-[var(--ink-muted)]">MP4, MKV, MOV, WebM</span>
                </div>
              </div>
              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                className="btn-secondary min-h-[44px] px-4 text-xs"
              >
                Choose Files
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
              <ul className="divide-y divide-[var(--border)] rounded-lg border border-[var(--border)] bg-[var(--bg)]">
                {files.map((f, idx) => (
                  <li key={`${f.name}-${idx}`} className="flex items-center justify-between gap-3 px-3.5 py-2 text-xs">
                    <span className="flex items-center gap-2 truncate">
                      <FileVideo className="h-4 w-4 shrink-0 text-[var(--accent-ink)]" aria-hidden="true" />
                      <span className="truncate font-medium">{f.name}</span>
                      <span className="shrink-0 mono text-[var(--ink-muted)]">
                        {(f.size / (1024 * 1024)).toFixed(1)} MB
                      </span>
                    </span>
                    <button
                      type="button"
                      aria-label={`Remove ${f.name}`}
                      onClick={() => setFiles((prev) => prev.filter((_, i) => i !== idx))}
                      className="btn-ghost flex h-9 w-9 items-center justify-center"
                    >
                      <X className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        ) : (
          <div className="space-y-3">
            <div className="flex flex-col sm:flex-row gap-2">
              <label htmlFor="bilibili-url-input" className="sr-only">
                Bilibili URL
              </label>
              <input
                id="bilibili-url-input"
                type="text"
                value={bilibiliUrl}
                onChange={(e) => {
                  setBilibiliUrl(e.target.value);
                  setProbeInfo(null);
                  setFormError(null);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    handleProbeUrl();
                  }
                }}
                placeholder="Paste bilibili.com/video/BV... or b23.tv link"
                className="studio-input min-h-[44px] flex-1 px-3.5 text-sm"
              />
              <button
                type="button"
                disabled={probing || !bilibiliUrl.trim()}
                onClick={handleProbeUrl}
                className="btn-secondary inline-flex min-h-[44px] items-center justify-center gap-1.5 px-4 text-xs disabled:opacity-45"
              >
                {probing ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <Search className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                {probing ? "Checking..." : "Check"}
              </button>
            </div>

            {probeInfo && (
              <div className="flex items-center gap-3 rounded-lg border border-[var(--border)] bg-[var(--bg)] p-2.5">
                {probeInfo.thumbnail && (
                  <img
                    src={probeInfo.thumbnail}
                    alt={probeInfo.title}
                    width={96}
                    height={54}
                    className="h-14 w-24 shrink-0 rounded object-cover"
                    referrerPolicy="no-referrer"
                  />
                )}
                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm font-medium">{probeInfo.title}</div>
                  <div className="mt-0.5 flex flex-wrap gap-3 text-xs text-[var(--ink-muted)] mono">
                    {probeInfo.uploader && <span>{probeInfo.uploader}</span>}
                    <span>{formatDuration(probeInfo.duration_sec)}</span>
                  </div>
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <label className="block">
                <span className="block text-xs font-medium text-[var(--ink-muted)] mb-1">Stream Quality</span>
                <select
                  value={downloadQuality}
                  onChange={(e) => setDownloadQuality(e.target.value as "best" | "1080" | "720")}
                  className="studio-input min-h-[44px] w-full px-3 text-sm"
                >
                  <option value="best">Best available</option>
                  <option value="1080">Up to 1080p</option>
                  <option value="720">Up to 720p</option>
                </select>
              </label>

              <label className="block">
                <span className="block text-xs font-medium text-[var(--ink-muted)] mb-1">Browser Cookies</span>
                <select
                  value={cookiesBrowser}
                  onChange={(e) => setCookiesBrowser(e.target.value)}
                  className="studio-input min-h-[44px] w-full px-3 text-sm"
                >
                  <option value="">None</option>
                  <option value="edge">Microsoft Edge</option>
                  <option value="chrome">Google Chrome</option>
                  <option value="firefox">Firefox</option>
                  <option value="brave">Brave</option>
                </select>
              </label>
            </div>
          </div>
        )}

        {/* Primary controls bar */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-12 lg:items-end">
          <label className="block lg:col-span-2">
            <span className="block text-xs font-medium text-[var(--ink-muted)] mb-1">Language</span>
            <select
              value={targetLanguage}
              onChange={(e) => setTargetLanguage(e.target.value as "en" | "id")}
              className="studio-input min-h-[44px] w-full px-3 text-sm"
            >
              <option value="en">English</option>
              <option value="id">Indonesian</option>
            </select>
          </label>

          <label className="block lg:col-span-3">
            <span className="block text-xs font-medium text-[var(--ink-muted)] mb-1">Output</span>
            <select
              value={hardsubMode}
              onChange={(e) => setHardsubMode(e.target.value as "id" | "bilingual" | "none")}
              className="studio-input min-h-[44px] w-full px-3 text-sm"
            >
              <option value="id">Hardsub MP4</option>
              <option value="bilingual">Bilingual MP4</option>
              <option value="none">Subtitles Only</option>
            </select>
          </label>

          <div className="flex flex-wrap items-center gap-4 sm:col-span-2 lg:col-span-4 min-h-[44px]">
            <label className="inline-flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={cleanBgm}
                onChange={(e) => setCleanBgm(e.target.checked)}
                className="h-4 w-4 accent-[var(--accent)]"
              />
              <span>Clean BGM</span>
            </label>
            <label className="inline-flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={requireHumanReview}
                onChange={(e) => setRequireHumanReview(e.target.checked)}
                className="h-4 w-4 accent-[var(--accent)]"
              />
              <span>Review first</span>
            </label>
          </div>

          <div className="flex items-center gap-2 sm:col-span-2 lg:col-span-3 lg:justify-end">
            <button
              type="button"
              aria-expanded={showOptions}
              onClick={() => setShowOptions((v) => !v)}
              className="btn-secondary inline-flex min-h-[44px] items-center gap-1.5 px-3 text-xs"
            >
              <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Options</span>
              {showOptions ? (
                <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </button>

            <button
              type="button"
              disabled={!canSubmit || submitting}
              onClick={handleSubmit}
              className="btn-primary flex-1 lg:flex-initial min-h-[44px] px-5 text-sm disabled:opacity-45"
            >
              {submitting
                ? "Queueing..."
                : sourceMode === "bilibili"
                  ? "Download & Queue"
                  : "Queue Video"}
            </button>
          </div>
        </div>

        {/* Collapsible Advanced Options */}
        {showOptions && (
          <div className="grid grid-cols-1 gap-3 border-t border-[var(--border)] pt-4 sm:grid-cols-2 lg:grid-cols-4">
            <label className="block">
              <span className="block text-xs font-medium text-[var(--ink-muted)] mb-1">ASR Model</span>
              <select
                value={asrModel}
                onChange={(e) => setAsrModel(e.target.value)}
                className="studio-input min-h-[40px] w-full px-2.5 text-xs"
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
            </label>

            <label className="block">
              <span className="block text-xs font-medium text-[var(--ink-muted)] mb-1">Translation Model</span>
              <select
                value={ggufModel}
                onChange={(e) => setGgufModel(e.target.value)}
                className="studio-input min-h-[40px] w-full px-2.5 text-xs"
              >
                <option value="">Default GGUF</option>
                {ggufFiles.map((f) => (
                  <option key={f.path} value={f.path}>
                    {f.name} ({f.size_gb} GB)
                  </option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="block text-xs font-medium text-[var(--ink-muted)] mb-1">Style</span>
              <select
                value={translationStyle}
                onChange={(e) => setTranslationStyle(e.target.value)}
                className="studio-input min-h-[40px] w-full px-2.5 text-xs"
              >
                <option value="natural_drama">Natural Drama</option>
                <option value="historical_drama">Historical / Xianxia</option>
                <option value="casual_colloquial">Casual</option>
                <option value="faithful">Faithful</option>
              </select>
            </label>

            <label className="block">
              <span className="block text-xs font-medium text-[var(--ink-muted)] mb-1">Separation Mode</span>
              <select
                value={separationStrategy}
                onChange={(e) =>
                  setSeparationStrategy(
                    e.target.value as "dynamic_cascade" | "full_dual" | "tiger_only" | "roformer_only",
                  )
                }
                className="studio-input min-h-[40px] w-full px-2.5 text-xs"
              >
                <option value="dynamic_cascade">Dynamic Cascade</option>
                <option value="full_dual">Full Dual (TIGER + RoFormer)</option>
                <option value="tiger_only">TIGER-DnR Only</option>
                <option value="roformer_only">BS-RoFormer Only</option>
              </select>
            </label>

            <label className="block">
              <span className="block text-xs font-medium text-[var(--ink-muted)] mb-1">Precision</span>
              <select
                value={precision}
                onChange={(e) => setPrecision(e.target.value)}
                className="studio-input min-h-[40px] w-full px-2.5 text-xs"
              >
                <option value="bfloat16">bfloat16</option>
                <option value="float16">float16</option>
                <option value="float32">float32</option>
              </select>
            </label>

            <label className="block">
              <span className="block text-xs font-medium text-[var(--ink-muted)] mb-1">Context Window</span>
              <input
                type="number"
                min={0}
                max={10}
                value={contextWindow}
                onChange={(e) => setContextWindow(Number(e.target.value))}
                className="studio-input min-h-[40px] w-full px-2.5 text-xs mono"
              />
            </label>

            <label className="block">
              <span className="block text-xs font-medium text-[var(--ink-muted)] mb-1">Max Chars / Line</span>
              <input
                type="number"
                min={20}
                max={80}
                value={maxCharsPerLine}
                onChange={(e) => setMaxCharsPerLine(Number(e.target.value))}
                className="studio-input min-h-[40px] w-full px-2.5 text-xs mono"
              />
            </label>

            <label className="block">
              <span className="block text-xs font-medium text-[var(--ink-muted)] mb-1">Extra Hotwords</span>
              <input
                type="text"
                value={hotwords}
                onChange={(e) => setHotwords(e.target.value)}
                placeholder="Comma separated"
                className="studio-input min-h-[40px] w-full px-2.5 text-xs"
              />
            </label>

            <div className="sm:col-span-2 lg:col-span-4 flex flex-wrap gap-x-5 gap-y-2 pt-1 text-xs">
              <label className="inline-flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={enableSecondary}
                  onChange={(e) => setEnableSecondary(e.target.checked)}
                  className="h-4 w-4 accent-[var(--accent)]"
                />
                <span>Secondary ASR verify</span>
              </label>
              <label className="inline-flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={enableLayaTriage}
                  onChange={(e) => setEnableLayaTriage(e.target.checked)}
                  className="h-4 w-4 accent-[var(--accent)]"
                />
                <span>Laya audio triage</span>
              </label>
              <label className="inline-flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={enableAlignment}
                  onChange={(e) => setEnableAlignment(e.target.checked)}
                  className="h-4 w-4 accent-[var(--accent)]"
                />
                <span>Forced alignment</span>
              </label>
              <label className="inline-flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={skipTranslation}
                  onChange={(e) => setSkipTranslation(e.target.checked)}
                  className="h-4 w-4 accent-[var(--accent)]"
                />
                <span>Chinese transcript only</span>
              </label>
            </div>
          </div>
        )}

        {formError && (
          <div
            role="alert"
            className="flex items-center gap-2 rounded-lg border border-[var(--danger)] bg-[var(--danger-soft)] px-3.5 py-2.5 text-xs text-[var(--danger)]"
          >
            <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{formError}</span>
          </div>
        )}
        {formSuccess && (
          <div
            role="status"
            className="flex items-center gap-2 rounded-lg border border-[var(--ok)] bg-[var(--ok-soft)] px-3.5 py-2.5 text-xs text-[var(--ok)]"
          >
            <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{formSuccess}</span>
          </div>
        )}
      </section>

      {/* Queue + Selected Job Inspector */}
      <section aria-labelledby="queue-heading" className="grid grid-cols-1 gap-5 lg:grid-cols-12 items-start">
        {/* Left: Queue List */}
        <div className="lg:col-span-5 studio-card p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h2 id="queue-heading" className="text-sm font-semibold">
              Queue <span className="mono text-[var(--ink-muted)] font-normal">({jobs.length})</span>
            </h2>
            <button
              type="button"
              onClick={onRefresh}
              className="btn-ghost min-h-[36px] px-2.5 text-xs"
            >
              Refresh
            </button>
          </div>

          {!jobsLoaded ? (
            <div className="flex items-center justify-center gap-2 py-10 text-xs text-[var(--ink-muted)]">
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              <span>Loading jobs...</span>
            </div>
          ) : loadError ? (
            <div role="alert" className="rounded-lg border border-[var(--danger)] bg-[var(--danger-soft)] p-3.5 text-xs text-[var(--danger)] space-y-2">
              <p>{loadError}</p>
              <button type="button" onClick={onRefresh} className="btn-secondary min-h-[36px] px-3 text-xs">
                Try Again
              </button>
            </div>
          ) : jobs.length === 0 ? (
            <p className="py-10 text-center text-sm text-[var(--ink-muted)]">
              No jobs yet. Drop a video or paste a Bilibili URL above.
            </p>
          ) : (
            <div className="space-y-2.5 max-h-[600px] overflow-y-auto pr-0.5">
              {jobs.map((job) => {
                const isSelected = selected?.id === job.id;
                const stageName = job.current_stage
                  ? STAGE_LABELS[job.current_stage] || job.current_stage
                  : job.status === "completed"
                    ? "Done"
                    : "Queued";
                return (
                  <article
                    key={job.id}
                    className={`rounded-lg border p-3 transition-colors space-y-2.5 ${
                      isSelected
                        ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                        : "border-[var(--border)] bg-[var(--bg)]"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => onSelectJob(job.id)}
                        className="min-w-0 flex-1 text-left"
                      >
                        <div className="truncate text-sm font-semibold">{job.filename}</div>
                        <div className="mt-0.5 flex items-center gap-2 text-xs text-[var(--ink-muted)] mono">
                          <span>{stageName}</span>
                          <span>{job.progress_pct.toFixed(0)}%</span>
                        </div>
                      </button>
                      <StatusBadge status={job.status} />
                    </div>

                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--surface-2)]">
                      <div
                        className={`h-full transition-all ${
                          job.status === "failed"
                            ? "bg-[var(--danger)]"
                            : job.status === "completed"
                              ? "bg-[var(--ok)]"
                              : "bg-[var(--accent)]"
                        }`}
                        style={{ width: `${job.progress_pct}%` }}
                      />
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      {(job.status === "awaiting_review" || job.status === "completed") && (
                        <button
                          type="button"
                          onClick={() => onOpenEditor(job.id)}
                          className={`inline-flex min-h-[38px] items-center gap-1.5 px-3 text-xs ${
                            job.status === "awaiting_review" ? "btn-primary" : "btn-secondary"
                          }`}
                        >
                          <Subtitles className="h-3.5 w-3.5" aria-hidden="true" />
                          {job.status === "awaiting_review" ? "Review Subtitles" : "Open Editor"}
                        </button>
                      )}
                      {job.status === "completed" &&
                        job.stages.some((st) => st.stage_name === "hardsub_render" && st.status === "completed") && (
                          <a
                            href={api.outputVideoUrl(job.id, true)}
                            download
                            className="btn-secondary inline-flex min-h-[38px] items-center gap-1.5 px-3 text-xs"
                          >
                            <Download className="h-3.5 w-3.5" aria-hidden="true" />
                            Download MP4
                          </a>
                        )}
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </div>

        {/* Right: Selected Job Stages & Logs */}
        <div className="lg:col-span-7 space-y-4">
          {!selected ? (
            <div className="studio-card p-8 text-center text-sm text-[var(--ink-muted)]">
              Select a job to view pipeline stages and logs.
            </div>
          ) : (
            <>
              <div className="studio-card p-4 space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <h3 className="truncate text-sm font-semibold">{selected.filename}</h3>
                    <p className="mt-0.5 text-xs mono text-[var(--ink-muted)]">
                      {selected.id}
                      {selected.active_model ? ` / ${selected.active_model}` : ""}
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    {(selected.status === "awaiting_review" || selected.status === "completed") && (
                      <button
                        type="button"
                        onClick={() => onOpenEditor(selected.id)}
                        className="btn-primary inline-flex min-h-[40px] items-center gap-1.5 px-3.5 text-xs"
                      >
                        <Subtitles className="h-3.5 w-3.5" aria-hidden="true" />
                        {selected.status === "awaiting_review" ? "Review" : "Editor"}
                      </button>
                    )}
                    {(selected.status === "running" ||
                      selected.status === "queued" ||
                      selected.status === "rendering_hardsub") && (
                      <button
                        type="button"
                        disabled={busyJobAction}
                        onClick={() => handleJobAction(() => api.cancelJob(selected.id))}
                        className="btn-danger inline-flex min-h-[40px] items-center gap-1.5 px-3 text-xs disabled:opacity-45"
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
                        className="btn-secondary inline-flex min-h-[40px] items-center gap-1.5 px-3 text-xs disabled:opacity-45"
                      >
                        <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                        Retry
                      </button>
                    )}
                    {selected.status !== "running" && selected.status !== "rendering_hardsub" && (
                      <button
                        type="button"
                        disabled={busyJobAction}
                        aria-label={`Delete job ${selected.filename}`}
                        onClick={() => handleJobAction(() => api.deleteJob(selected.id))}
                        className="btn-secondary flex h-10 w-10 items-center justify-center disabled:opacity-45"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    )}
                  </div>
                </div>

                {selected.error_message && (
                  <div
                    role="alert"
                    className="rounded-lg border border-[var(--danger)] bg-[var(--danger-soft)] p-3 text-xs text-[var(--danger)]"
                  >
                    {selected.error_message}
                  </div>
                )}

                {/* Compact Stage Grid */}
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 md:grid-cols-4">
                  {selected.stages.map((st) => {
                    const liveElapsed =
                      st.status === "running" && st.started_at
                        ? Math.max(0, (nowMs - new Date(st.started_at).getTime()) / 1000)
                        : st.started_at && st.completed_at
                          ? Math.max(
                              0,
                              (new Date(st.completed_at).getTime() - new Date(st.started_at).getTime()) / 1000,
                            )
                          : null;
                    return (
                      <div
                        key={st.stage_name}
                        className={`rounded-md border px-2.5 py-2 text-xs ${
                          st.status === "running"
                            ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                            : "border-[var(--border)] bg-[var(--bg)]"
                        }`}
                      >
                        <div className="flex items-center gap-1.5 font-medium">
                          <StageIcon status={st.status} />
                          <span className="truncate">
                            {STAGE_LABELS[st.stage_name] || st.stage_name}
                          </span>
                        </div>
                        <div className="mt-1 text-[11px] mono text-[var(--ink-muted)]">
                          {liveElapsed != null ? formatElapsed(liveElapsed) : st.status}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Live Logs */}
              <div className="studio-card p-4 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-xs font-semibold">
                    <span>Logs</span>
                    {lastLogAgeSec !== null && (
                      <span className="mono font-normal text-[var(--ink-muted)]">
                        {formatElapsed(lastLogAgeSec)} ago
                      </span>
                    )}
                  </div>
                  <label className="inline-flex items-center gap-1.5 text-xs text-[var(--ink-muted)]">
                    <input
                      type="checkbox"
                      checked={autoScroll}
                      onChange={(e) => setAutoScroll(e.target.checked)}
                      className="h-3.5 w-3.5 accent-[var(--accent)]"
                    />
                    Auto-scroll
                  </label>
                </div>

                <div
                  ref={logContainerRef}
                  className="h-56 overflow-y-auto rounded-lg border border-[var(--border)] bg-[var(--bg)] p-3 mono text-xs space-y-1"
                >
                  {logs.length === 0 ? (
                    <div className="text-[var(--ink-muted)]">No log entries yet.</div>
                  ) : (
                    logs.map((l) => (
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
              </div>
            </>
          )}
        </div>
      </section>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const styles: Record<string, string> = {
    completed: "bg-[var(--ok-soft)] text-[var(--ok)] border-[var(--ok)]",
    running: "bg-[var(--accent-soft)] text-[var(--accent-ink)] border-[var(--accent)]",
    rendering_hardsub: "bg-[var(--accent-soft)] text-[var(--accent-ink)] border-[var(--accent)]",
    awaiting_review: "bg-[var(--accent-soft)] text-[var(--accent-ink)] border-[var(--accent)]",
    failed: "bg-[var(--danger-soft)] text-[var(--danger)] border-[var(--danger)]",
    cancelled: "bg-[var(--surface-2)] text-[var(--ink-muted)] border-[var(--border-strong)]",
    queued: "bg-[var(--surface-2)] text-[var(--ink-muted)] border-[var(--border-strong)]",
  };
  const labels: Record<string, string> = {
    awaiting_review: "Review",
    rendering_hardsub: "Burning",
    completed: "Done",
    running: "Running",
    failed: "Failed",
    cancelled: "Cancelled",
    queued: "Queued",
  };
  return (
    <span
      className={`shrink-0 rounded border px-2 py-0.5 text-[11px] font-semibold ${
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
