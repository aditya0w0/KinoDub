import { useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, Layers, Loader2, Sparkles, X, Zap } from "lucide-react";
import { api } from "../api";
import type { JobRecord, PublishAccount, PublishPlatform } from "../types";

interface Props {
  open: boolean;
  onClose: () => void;
  baseConfig: Record<string, unknown>;
  downloadQuality: "best" | "1080" | "720";
  cookiesBrowser: string;
  onQueued: (jobs: JobRecord[], skippedCount: number) => void;
}

const PLATFORM_LABELS: Record<PublishPlatform, string> = {
  instagram: "Instagram",
  facebook: "Facebook Page",
  x: "X",
};

const CAPTION_PRESETS: Array<{ label: string; tags: string }> = [
  { label: "WuWa Sub Indo", tags: "#WutheringWaves #WuWa #SubIndo #Fansub" },
  { label: "WuWa Fansub", tags: "#WutheringWaves #WuWa #Fansub #EngSub #Anime" },
  { label: "Donghua / Anime", tags: "#Donghua #Anime #Overpowermc #Fansub #EngSub" },
  { label: "Short Drama", tags: "#Dracin #ChineseDrama #Fansub #SubIndo" },
];

const SAVED_TAGS_KEY = "pipe-default-publish-tags";

function readSavedDefaultTags(): string {
  try {
    return localStorage.getItem(SAVED_TAGS_KEY) || "";
  } catch {
    return "";
  }
}

function parseUniqueUrls(raw: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    if (!seen.has(trimmed)) {
      seen.add(trimmed);
      out.push(trimmed);
    }
  }
  return out;
}

export function MassUploadSheet({
  open,
  onClose,
  baseConfig,
  downloadQuality,
  cookiesBrowser,
  onQueued,
}: Props) {
  const [rawUrls, setRawUrls] = useState("");
  const [removeWatermark, setRemoveWatermark] = useState<boolean>(
    Boolean(baseConfig.remove_watermark ?? false),
  );
  const [hardsubMode, setHardsubMode] = useState<"id" | "bilingual" | "none">(
    (baseConfig.hardsub_mode as "id" | "bilingual" | "none") || "id",
  );
  const [accounts, setAccounts] = useState<PublishAccount[]>([]);
  const [autoPublishIds, setAutoPublishIds] = useState<string[]>(
    Array.isArray(baseConfig.auto_publish_account_ids)
      ? (baseConfig.auto_publish_account_ids as string[])
      : [],
  );
  const [captionSuffix, setCaptionSuffix] = useState<string>(() => readSavedDefaultTags());
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    setError(null);
    setRemoveWatermark(Boolean(baseConfig.remove_watermark ?? false));
    setHardsubMode(((baseConfig.hardsub_mode as "id" | "bilingual" | "none") || "id"));
    setCaptionSuffix((prev) => prev || readSavedDefaultTags());
    let alive = true;
    api
      .listPublishAccounts()
      .then((res) => {
        if (!alive) return;
        setAccounts(res.accounts.filter((a) => a.enabled));
      })
      .catch(() => {});

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCloseRef.current();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      alive = false;
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const parsedUrls = useMemo(() => parseUniqueUrls(rawUrls), [rawUrls]);

  if (!open) return null;

  function toggleAutoPublish(id: string) {
    setAutoPublishIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    );
  }

  async function handleSubmit() {
    if (parsedUrls.length === 0 || submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      const res = await api.createJobsFromUrlsBatch({
        urls: parsedUrls,
        download_quality: downloadQuality,
        cookies_from_browser: cookiesBrowser || null,
        config: {
          ...baseConfig,
          require_human_review: false,
          hardsub_mode: hardsubMode,
          remove_watermark: removeWatermark,
          auto_publish_account_ids: autoPublishIds,
          // Always clear static caption so every video keeps its own translated title
          auto_publish_caption: "",
          auto_publish_caption_suffix: captionSuffix.trim(),
        },
      });
      setRawUrls("");
      onQueued(res.jobs, res.errors.length);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-black/60 backdrop-blur-md p-0 sm:p-4"
      onClick={onClose}
      role="presentation"
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="mass-upload-title"
        onClick={(e) => e.stopPropagation()}
        className="flex max-h-[90dvh] w-full max-w-xl flex-col overflow-hidden rounded-t-[24px] sm:rounded-[24px] bg-[var(--sheet)] text-[var(--ink)] shadow-2xl ring-1 ring-inset ring-[var(--specular)]"
      >
        <div className="flex shrink-0 items-center justify-between border-b border-[var(--hairline)] px-5 sm:px-6 py-4">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-2xl bg-[var(--accent-soft)] text-[var(--accent-ink)]">
              <Layers className="h-4 w-4" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h2 id="mass-upload-title" className="text-base font-semibold tracking-tight">
                  Mass Upload Mode
                </h2>
                <span className="inline-flex items-center gap-1 rounded-full bg-[var(--accent-soft)] px-2 py-0.5 text-[10px] font-semibold text-[var(--accent-ink)]">
                  <Zap className="h-2.5 w-2.5" aria-hidden="true" />
                  No HITL
                </span>
              </div>
              <p className="mt-0.5 truncate text-xs text-[var(--ink-muted)]">
                Queue multiple URLs hands-free straight to finished MP4
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close mass upload"
            className="apple-pill flex h-9 w-9 shrink-0 items-center justify-center"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 sm:p-6 space-y-5">
          {/* Multiline URLs */}
          <div className="space-y-2">
            <div className="flex items-center justify-between px-1">
              <label
                htmlFor="mass-upload-urls"
                className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]"
              >
                Video URLs (One Per Line)
              </label>
              <span className="mono text-[11px] text-[var(--accent-ink)]">
                {parsedUrls.length} URL{parsedUrls.length === 1 ? "" : "s"}
              </span>
            </div>
            <textarea
              id="mass-upload-urls"
              rows={6}
              value={rawUrls}
              onChange={(e) => setRawUrls(e.target.value)}
              placeholder={
                "https://www.bilibili.com/video/BV1...\nhttps://www.bilibili.com/video/BV1...\nhttps://b23.tv/..."
              }
              className="apple-input w-full rounded-[14px] p-3 text-base sm:text-xs font-mono leading-relaxed"
            />
            <p className="px-1 text-[11px] text-[var(--ink-muted)]">
              Duplicates are automatically skipped. Each video runs straight through Download → ASR → Translation → Hardsub without pausing for review.
            </p>
          </div>

          {/* Output Format */}
          <div className="space-y-2">
            <div className="px-1 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
              Output Format
            </div>
            <div className="grid grid-cols-3 rounded-full bg-[var(--pill-bg)] p-1 min-h-[42px]">
              {(
                [
                  ["id", "Burned MP4"],
                  ["bilingual", "Bilingual MP4"],
                  ["none", "SRT Only"],
                ] as const
              ).map(([val, label]) => (
                <button
                  key={val}
                  type="button"
                  aria-pressed={hardsubMode === val}
                  onClick={() => setHardsubMode(val)}
                  className={`rounded-full px-2 text-xs font-medium transition-all ${
                    hardsubMode === val
                      ? "bg-[var(--seg-active)] text-[var(--ink)] font-semibold shadow-sm"
                      : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {/* VSR Watermark Removal */}
          <div className="rounded-[16px] bg-[var(--sheet-group)]">
            <button
              type="button"
              role="switch"
              aria-checked={removeWatermark}
              onClick={() => setRemoveWatermark((v) => !v)}
              className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition-colors hover:bg-white/[0.03]"
            >
              <div className="min-w-0">
                <div className="flex items-center gap-1.5 text-sm font-medium">
                  <Sparkles className="h-3.5 w-3.5 text-[var(--accent-ink)]" aria-hidden="true" />
                  <span>Auto-Remove Bilibili Watermark (VSR)</span>
                </div>
                <div className="mt-0.5 text-[11px] text-[var(--ink-muted)]">
                  Detects static corner watermarks and removes them via GPU Big-LaMa during render.
                </div>
              </div>
              <span
                className={`relative inline-flex h-6 w-11 shrink-0 items-center rounded-full transition-colors ${
                  removeWatermark ? "bg-[var(--accent)]" : "bg-[var(--pill-bg)]"
                }`}
              >
                <span
                  className={`inline-block h-5 w-5 rounded-full bg-white shadow-sm transition-transform ${
                    removeWatermark ? "translate-x-[22px]" : "translate-x-[2px]"
                  }`}
                />
              </span>
            </button>
          </div>

          {/* Optional Auto-Publish Destinations */}
          {accounts.length > 0 && (
            <div className="space-y-2">
              <div className="px-1 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                Auto-Publish When Done (Optional)
              </div>
              <div className="divide-y divide-[var(--hairline)] rounded-[16px] bg-[var(--sheet-group)]">
                {accounts.map((acc) => {
                  const checked = autoPublishIds.includes(acc.id);
                  return (
                    <button
                      key={acc.id}
                      type="button"
                      role="switch"
                      aria-checked={checked}
                      onClick={() => toggleAutoPublish(acc.id)}
                      className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition-colors hover:bg-white/[0.03]"
                    >
                      <div className="min-w-0 flex items-center gap-2 text-sm font-medium">
                        <span className="truncate">{acc.label}</span>
                        <span className="shrink-0 rounded-full bg-[var(--pill-bg)] px-2 py-0.5 text-[11px] text-[var(--ink-muted)]">
                          {PLATFORM_LABELS[acc.platform]}
                        </span>
                      </div>
                      <span
                        className={`relative inline-flex h-6 w-11 shrink-0 items-center rounded-full transition-colors ${
                          checked ? "bg-[var(--accent)]" : "bg-[var(--pill-bg)]"
                        }`}
                      >
                        <span
                          className={`inline-block h-5 w-5 rounded-full bg-white shadow-sm transition-transform ${
                            checked ? "translate-x-[22px]" : "translate-x-[2px]"
                          }`}
                        />
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* Per-Video Caption Preview + Optional Hashtags Footer */}
              {autoPublishIds.length > 0 && (
                <div className="space-y-2 pt-1">
                  <div className="flex items-center justify-between px-1">
                    <label
                      htmlFor="mass-upload-tags"
                      className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]"
                    >
                      Caption &amp; Hashtags (Per Video)
                    </label>
                    <span className="rounded-full bg-[var(--accent-soft)] px-2 py-0.5 text-[10px] font-medium text-[var(--accent-ink)]">
                      Auto Translated Title
                    </span>
                  </div>
                  <div className="rounded-[14px] bg-[var(--sheet-group)] px-3.5 py-2.5 text-[11px] text-[var(--ink-muted)]">
                    <div className="font-medium text-[var(--ink)]">
                      {"{Translated Title of Each Video}"}
                    </div>
                    {captionSuffix.trim() && (
                      <div className="mt-1.5 whitespace-pre-wrap text-[var(--accent-ink)]">
                        {captionSuffix.trim()}
                      </div>
                    )}
                  </div>
                  <textarea
                    id="mass-upload-tags"
                    rows={2}
                    value={captionSuffix}
                    onChange={(e) => setCaptionSuffix(e.target.value)}
                    placeholder="Optional hashtags / footer appended below each video's translated title (leave blank for title only)"
                    className="apple-input w-full rounded-[14px] p-2.5 text-base sm:text-xs leading-relaxed"
                  />
                  <div className="flex flex-wrap gap-1.5 px-0.5">
                    {CAPTION_PRESETS.map((preset) => (
                      <button
                        key={preset.label}
                        type="button"
                        onClick={() => setCaptionSuffix(preset.tags)}
                        className="apple-pill px-2.5 py-1 text-[11px] font-medium hover:text-[var(--ink)]"
                      >
                        {preset.label}
                      </button>
                    ))}
                    {captionSuffix.trim() && (
                      <button
                        type="button"
                        onClick={() => setCaptionSuffix("")}
                        className="apple-pill px-2.5 py-1 text-[11px] text-[var(--ink-muted)] hover:text-[var(--danger)]"
                      >
                        Title Only
                      </button>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="flex items-center gap-2 rounded-[12px] bg-[var(--danger-soft)] px-3.5 py-2.5 text-xs text-[var(--danger)]"
            >
              <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{error}</span>
            </div>
          )}
        </div>

        <div className="flex shrink-0 items-center justify-end gap-2 border-t border-[var(--hairline)] px-5 sm:px-6 py-4">
          <button
            type="button"
            onClick={onClose}
            className="apple-pill min-h-[42px] px-4 text-xs font-medium"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={parsedUrls.length === 0 || submitting}
            onClick={handleSubmit}
            className="btn-primary inline-flex min-h-[42px] items-center gap-2 px-5 text-xs font-semibold disabled:opacity-45"
          >
            {submitting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                <span>Queueing {parsedUrls.length}...</span>
              </>
            ) : (
              <>
                <Zap className="h-4 w-4" aria-hidden="true" />
                <span>
                  Queue {parsedUrls.length || ""} Video{parsedUrls.length === 1 ? "" : "s"} (No HITL)
                </span>
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
