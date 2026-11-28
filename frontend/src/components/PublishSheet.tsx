import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ExternalLink,
  Loader2,
  Send,
  X,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import type { PublishAccount, PublishHistoryRecord, PublishPlatform } from "../types";

interface Props {
  open: boolean;
  onClose: () => void;
  jobId: string | null;
  jobTitle: string;
}

const PLATFORM_LABELS: Record<PublishPlatform, string> = {
  instagram: "Instagram",
  facebook: "Facebook Page",
  x: "X",
};

const CAPTION_PRESETS: Array<{ label: string; tags: string }> = [
  { label: "WuWa Fansub", tags: "#WutheringWaves #WuWa #Fansub #EngSub #Anime" },
  { label: "WuWa Sub Indo", tags: "#WutheringWaves #WuWa #SubIndo #Fansub" },
  { label: "Donghua / Anime", tags: "#Donghua #Anime #Overpowermc #Fansub #EngSub" },
  { label: "Short Drama", tags: "#Dracin #ChineseDrama #Fansub #SubIndo" },
];

const QUICK_TAGS = [
  "#WutheringWaves",
  "#WuWa",
  "#Overpowermc",
  "#Fansub",
  "#EngSub",
  "#SubIndo",
  "#Bilibili",
];

const SAVED_TAGS_KEY = "pipe-default-publish-tags";

function readSavedDefaultTags(): string {
  try {
    return localStorage.getItem(SAVED_TAGS_KEY) || "";
  } catch {
    return "";
  }
}

export function PublishSheet({ open, onClose, jobId, jobTitle }: Props) {
  const [accounts, setAccounts] = useState<PublishAccount[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [caption, setCaption] = useState("");
  const [fbFormat, setFbFormat] = useState<"auto" | "reel" | "video" | "both">("auto");
  const [reelVerticalPad, setReelVerticalPad] = useState(false);
  const [verticalTopText, setVerticalTopText] = useState("");
  const [verticalBottomText, setVerticalBottomText] = useState("FOLLOW FOR MORE!");
  const [history, setHistory] = useState<PublishHistoryRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedDefaultNote, setSavedDefaultNote] = useState(false);

  useEffect(() => {
    if (!open || !jobId) return;
    const savedTags = readSavedDefaultTags().trim();
    setCaption(savedTags ? `${jobTitle}\n\n${savedTags}` : jobTitle);
    setSavedDefaultNote(false);
    setError(null);
    let alive = true;

    async function load() {
      setLoading(true);
      try {
        const [accRes, histRes] = await Promise.all([
          api.listPublishAccounts(),
          api.getPublishHistory(jobId!),
        ]);
        if (!alive) return;
        const enabledAccounts = accRes.accounts.filter((a) => a.enabled);
        setAccounts(enabledAccounts);
        setSelectedIds((prev) => (prev.length > 0 ? prev : enabledAccounts.map((a) => a.id)));
        setHistory(histRes.history);
      } catch (err) {
        if (alive) setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (alive) setLoading(false);
      }
    }

    load();
    const timer = window.setInterval(async () => {
      try {
        const histRes = await api.getPublishHistory(jobId!);
        if (alive) setHistory(histRes.history);
      } catch {
        // ignore transient poll errors
      }
    }, 2500);

    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [open, jobId, jobTitle]);

  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCloseRef.current();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open]);

  if (!open || !jobId) return null;

  const hasFacebookSelected = accounts.some(
    (a) => a.platform === "facebook" && selectedIds.includes(a.id),
  );
  const hasInstagramSelected = accounts.some(
    (a) => a.platform === "instagram" && selectedIds.includes(a.id),
  );
  const hasVerticalCapableTarget = hasFacebookSelected || hasInstagramSelected;
  const hasXSelected = accounts.some((a) => a.platform === "x" && selectedIds.includes(a.id));
  const hasActiveUpload = history.some(
    (rec) => rec.status === "queued" || rec.status === "uploading",
  );
  const alreadyPublishedSelected = accounts.some(
    (a) =>
      selectedIds.includes(a.id) &&
      history.some((rec) => rec.account_id === a.id && rec.status === "published"),
  );

  function toggleAccount(id: string) {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    );
  }

  async function handlePublish() {
    if (!jobId || selectedIds.length === 0) return;
    setSubmitting(true);
    setError(null);
    try {
      const res = await api.publishJob(jobId, {
        account_ids: selectedIds,
        caption: caption.trim(),
        title: jobTitle,
        fb_format: fbFormat,
        auto_split: true,
        reel_vertical_pad: reelVerticalPad,
        vertical_top_text: reelVerticalPad ? verticalTopText.trim() : "",
        vertical_bottom_text: reelVerticalPad ? verticalBottomText.trim() : "",
      });
      setHistory((prev) => [...res.records, ...prev]);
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
        aria-labelledby="publish-sheet-title"
        onClick={(e) => e.stopPropagation()}
        className="flex max-h-[90dvh] w-full max-w-xl flex-col overflow-hidden rounded-t-[24px] sm:rounded-[24px] bg-[var(--sheet)] text-[var(--ink)] shadow-2xl ring-1 ring-inset ring-[var(--specular)]"
      >
        <div className="flex shrink-0 items-center justify-between border-b border-[var(--hairline)] px-5 sm:px-6 py-4">
          <div className="min-w-0">
            <h2 id="publish-sheet-title" className="text-base font-semibold tracking-tight">
              Publish Video
            </h2>
            <p className="mt-0.5 truncate text-xs text-[var(--ink-muted)]">{jobTitle}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close publish sheet"
            className="apple-pill flex h-9 w-9 shrink-0 items-center justify-center"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 sm:p-6 space-y-5">
          {loading ? (
            <div className="flex items-center justify-center gap-2 py-8 text-xs text-[var(--ink-muted)]">
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              <span>Loading connected accounts...</span>
            </div>
          ) : accounts.length === 0 ? (
            <div className="rounded-[16px] bg-[var(--sheet-group)] p-4 text-xs text-[var(--ink-muted)] space-y-1.5">
              <div className="font-semibold text-[var(--ink)]">No connected accounts yet</div>
              <p>
                Open the <span className="font-medium text-[var(--ink)]">Engine Ready</span> panel
                in the top bar and add your Instagram, Facebook Page, or X tokens first.
              </p>
            </div>
          ) : (
            <>
              {/* Target Accounts */}
              <div className="space-y-2">
                <h3 className="px-1 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                  Destinations
                </h3>
                <div className="divide-y divide-[var(--hairline)] rounded-[16px] bg-[var(--sheet-group)]">
                  {accounts.map((acc) => {
                    const checked = selectedIds.includes(acc.id);
                    return (
                      <button
                        key={acc.id}
                        type="button"
                        role="switch"
                        aria-checked={checked}
                        onClick={() => toggleAccount(acc.id)}
                        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition-colors hover:bg-white/[0.03]"
                      >
                        <div className="min-w-0">
                          <div className="flex items-center gap-2 text-sm font-medium">
                            <span className="truncate">{acc.label}</span>
                            <span className="shrink-0 rounded-full bg-[var(--pill-bg)] px-2 py-0.5 text-[11px] text-[var(--ink-muted)]">
                              {PLATFORM_LABELS[acc.platform]}
                            </span>
                          </div>
                          {acc.last_test_message && (
                            <div className="mt-0.5 truncate text-[11px] text-[var(--ink-muted)]">
                              {acc.last_test_message}
                            </div>
                          )}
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
              </div>

              {/* Caption */}
              <div className="space-y-2">
                <div className="flex items-center justify-between px-1">
                  <label
                    htmlFor="publish-caption"
                    className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]"
                  >
                    Caption &amp; Hashtags
                  </label>
                  {hasXSelected && (
                    <span
                      className={`mono text-[11px] ${
                        caption.length > 280 ? "text-[var(--danger)]" : "text-[var(--ink-muted)]"
                      }`}
                    >
                      X: {caption.length}/280
                    </span>
                  )}
                </div>
                <textarea
                  id="publish-caption"
                  rows={4}
                  value={caption}
                  onChange={(e) => setCaption(e.target.value)}
                  placeholder="Write a caption and hashtags..."
                  className="apple-input w-full rounded-[14px] p-3 text-base sm:text-sm leading-relaxed"
                />

                {/* Caption Presets & Quick Hashtag Chips */}
                <div className="space-y-2 pt-0.5">
                  <div className="flex flex-wrap items-center gap-1.5">
                    {CAPTION_PRESETS.map((preset) => (
                      <button
                        key={preset.label}
                        type="button"
                        onClick={() => setCaption(`${jobTitle}\n\n${preset.tags}`)}
                        className="apple-pill min-h-[30px] px-3 text-[11px] font-medium"
                      >
                        {preset.label}
                      </button>
                    ))}
                    <button
                      type="button"
                      onClick={() => {
                        const tagsOnly = caption
                          .split(/\s+/)
                          .filter((tok) => tok.startsWith("#"))
                          .join(" ");
                        try {
                          localStorage.setItem(SAVED_TAGS_KEY, tagsOnly);
                          setSavedDefaultNote(true);
                          window.setTimeout(() => setSavedDefaultNote(false), 1800);
                        } catch {
                          // ignore storage errors
                        }
                      }}
                      className="btn-ghost min-h-[30px] px-2.5 text-[11px] text-[var(--accent-ink)]"
                    >
                      {savedDefaultNote ? "Saved as default" : "Save tags as default"}
                    </button>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    {QUICK_TAGS.map((tag) => {
                      const active = caption.toLowerCase().includes(tag.toLowerCase());
                      return (
                        <button
                          key={tag}
                          type="button"
                          aria-pressed={active}
                          onClick={() => {
                            setCaption((prev) => {
                              if (prev.toLowerCase().includes(tag.toLowerCase())) {
                                return prev
                                  .replace(new RegExp(`\\s*${tag}`, "gi"), "")
                                  .replace(/\n{3,}/g, "\n\n")
                                  .trim();
                              }
                              const trimmed = prev.trim();
                              if (!trimmed) return tag;
                              const sep = trimmed.includes("#") ? " " : "\n\n";
                              return `${trimmed}${sep}${tag}`;
                            });
                          }}
                          className={`min-h-[28px] rounded-full px-2.5 text-[11px] font-medium transition-colors ${
                            active
                              ? "bg-[var(--accent-soft)] text-[var(--accent-ink)]"
                              : "bg-[var(--pill-bg)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                          }`}
                        >
                          {tag}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* Facebook Format */}
              {hasFacebookSelected && (
                <div className="space-y-2">
                  <div className="px-1 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                    Facebook Format
                  </div>
                  <div className="grid grid-cols-4 rounded-full bg-[var(--pill-bg)] p-1 min-h-[42px]">
                    {(
                      [
                        ["auto", "Auto"],
                        ["video", "Video"],
                        ["reel", "Reel"],
                        ["both", "Both"],
                      ] as const
                    ).map(([val, label]) => (
                      <button
                        key={val}
                        type="button"
                        aria-pressed={fbFormat === val}
                        onClick={() => setFbFormat(val)}
                        className={`rounded-full px-2 text-xs font-medium transition-all ${
                          fbFormat === val
                            ? "bg-[var(--seg-active)] text-[var(--ink)] font-semibold shadow-sm"
                            : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <p className="px-1 text-[11px] text-[var(--ink-muted)]">
                    Choose Auto, Feed Video, Reel, or Both to publish both a Page Video and a Reel.
                  </p>
                </div>
              )}

              {/* 9:16 Vertical Framing (Smart 2h+ auto-split runs automatically behind the scenes) */}
              {hasVerticalCapableTarget && (
                <div className="divide-y divide-[var(--hairline)] rounded-[16px] bg-[var(--sheet-group)]">
                  <div className="px-4 py-3 space-y-3">
                    <button
                      type="button"
                      role="switch"
                      aria-checked={reelVerticalPad}
                      onClick={() => setReelVerticalPad((v) => !v)}
                      className="flex w-full items-center justify-between gap-3 text-left"
                    >
                      <div className="min-w-0">
                        <div className="text-sm font-medium">Frame to 9:16 Vertical (Reels Style)</div>
                        <div className="mt-0.5 text-[11px] text-[var(--ink-muted)]">
                          Converts 16:9 videos to 1080x1920 with darkened blurred backdrop. Videos over 2h split automatically.
                        </div>
                      </div>
                      <span
                        className={`relative inline-flex h-6 w-11 shrink-0 items-center rounded-full transition-colors ${
                          reelVerticalPad ? "bg-[var(--accent)]" : "bg-[var(--pill-bg)]"
                        }`}
                      >
                        <span
                          className={`inline-block h-5 w-5 rounded-full bg-white shadow-sm transition-transform ${
                            reelVerticalPad ? "translate-x-[22px]" : "translate-x-[2px]"
                          }`}
                        />
                      </span>
                    </button>

                    {reelVerticalPad && (
                      <div className="space-y-2.5 pt-1">
                        <div>
                          <label htmlFor="vertical-top-hook" className="block text-[11px] font-medium text-[var(--ink-muted)] mb-1">
                            Top Hook Text (optional)
                          </label>
                          <input
                            id="vertical-top-hook"
                            type="text"
                            maxLength={220}
                            value={verticalTopText}
                            onChange={(e) => setVerticalTopText(e.target.value)}
                            placeholder="e.g. Yangyang caught them red-handed!"
                            className="apple-input min-h-[42px] w-full px-3 text-base sm:text-xs"
                          />
                        </div>
                        <div>
                          <div className="flex items-center justify-between mb-1">
                            <label htmlFor="vertical-bottom-cta" className="text-[11px] font-medium text-[var(--ink-muted)]">
                              Bottom CTA Text (optional)
                            </label>
                            <button
                              type="button"
                              onClick={() => setVerticalBottomText("FOLLOW FOR MORE!")}
                              className="text-[11px] text-[var(--accent-ink)] hover:underline"
                            >
                              Use &ldquo;FOLLOW FOR MORE!&rdquo;
                            </button>
                          </div>
                          <input
                            id="vertical-bottom-cta"
                            type="text"
                            maxLength={100}
                            value={verticalBottomText}
                            onChange={(e) => setVerticalBottomText(e.target.value)}
                            placeholder="FOLLOW FOR MORE!"
                            className="apple-input min-h-[42px] w-full px-3 text-base sm:text-xs"
                          />
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </>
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

          {/* Publish History */}
          {history.length > 0 && (
            <div className="space-y-2">
              <h3 className="px-1 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                Upload Status
              </h3>
              <ul className="divide-y divide-[var(--hairline)] rounded-[16px] bg-[var(--sheet-group)]">
                {history.map((rec) => (
                  <li key={rec.id} className="px-4 py-3 text-xs space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        {rec.status === "published" ? (
                          <CheckCircle2 className="h-4 w-4 shrink-0 text-[var(--ok)]" aria-hidden="true" />
                        ) : rec.status === "failed" ? (
                          <XCircle className="h-4 w-4 shrink-0 text-[var(--danger)]" aria-hidden="true" />
                        ) : (
                          <Loader2 className="h-4 w-4 shrink-0 animate-spin text-[var(--accent-ink)]" aria-hidden="true" />
                        )}
                        <span className="truncate font-semibold">
                          {rec.account_label || PLATFORM_LABELS[rec.platform]}
                        </span>
                        <span className="shrink-0 rounded-full bg-[var(--pill-bg)] px-2 py-0.5 text-[10px] text-[var(--ink-muted)]">
                          {PLATFORM_LABELS[rec.platform]}
                        </span>
                      </div>
                      {rec.post_url ? (
                        <a
                          href={rec.post_url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex shrink-0 items-center gap-1 text-[var(--accent-ink)] hover:underline"
                        >
                          <span>View Post</span>
                          <ExternalLink className="h-3 w-3" aria-hidden="true" />
                        </a>
                      ) : (
                        <span className="shrink-0 capitalize text-[var(--ink-muted)]">{rec.status}</span>
                      )}
                    </div>
                    {rec.error_message && (
                      <div className="text-[11px] text-[var(--danger)] break-words">
                        {rec.error_message}
                      </div>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>

        <div className="flex shrink-0 items-center justify-end gap-2 border-t border-[var(--hairline)] px-5 sm:px-6 py-3.5 pb-[calc(14px+env(safe-area-inset-bottom))] sm:pb-3.5">
          <button type="button" onClick={onClose} className="apple-pill min-h-[42px] px-5 text-xs">
            Close
          </button>
          <button
            type="button"
            disabled={
              submitting ||
              hasActiveUpload ||
              selectedIds.length === 0 ||
              accounts.length === 0
            }
            onClick={handlePublish}
            className="apple-cta inline-flex min-h-[42px] items-center gap-1.5 px-6 text-xs disabled:opacity-40"
          >
            {submitting || hasActiveUpload ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Send className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span>
              {submitting || hasActiveUpload
                ? "Uploading..."
                : alreadyPublishedSelected
                  ? "Publish Again"
                  : "Publish Now"}
            </span>
          </button>
        </div>
      </div>
    </div>
  );
}
