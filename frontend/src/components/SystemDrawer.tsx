import { useEffect, useRef, useState } from "react";
import {
  CheckCircle2,
  Loader2,
  Play,
  Plus,
  Square,
  Trash2,
  Wifi,
  X,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import type {
  HardwareSnapshot,
  ModelStatus,
  ModelsResponse,
  PublishAccount,
  PublishPlatform,
  WorkerStatus,
} from "../types";

interface Props {
  open: boolean;
  onClose: () => void;
  hardware: HardwareSnapshot | null;
  modelStatus: ModelStatus | null;
  worker: WorkerStatus | null;
  models: ModelsResponse | null;
  wsConnected: boolean;
  workerBusy: boolean;
  onToggleWorker: () => void;
}

const PLATFORM_NAMES: Record<PublishPlatform, string> = {
  instagram: "Instagram",
  facebook: "Facebook Page",
  x: "X",
};

export function SystemDrawer({
  open,
  onClose,
  hardware,
  modelStatus,
  worker,
  models,
  wsConnected,
  workerBusy,
  onToggleWorker,
}: Props) {
  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  // Connected Social Accounts state
  const [accounts, setAccounts] = useState<PublishAccount[]>([]);
  const [addingAccount, setAddingAccount] = useState(false);
  const [platform, setPlatform] = useState<PublishPlatform>("instagram");
  const [label, setLabel] = useState("");
  const [igUserId, setIgUserId] = useState("");
  const [fbPageId, setFbPageId] = useState("");
  const [metaToken, setMetaToken] = useState("");
  const [xAuthMode, setXAuthMode] = useState<"oauth2" | "oauth1">("oauth2");
  const [xBearer, setXBearer] = useState("");
  const [xApiKey, setXApiKey] = useState("");
  const [xApiSecret, setXApiSecret] = useState("");
  const [xAccessToken, setXAccessToken] = useState("");
  const [xAccessSecret, setXAccessSecret] = useState("");
  const [savingAcc, setSavingAcc] = useState(false);
  const [testingId, setTestingId] = useState<string | null>(null);
  const [accError, setAccError] = useState<string | null>(null);

  async function loadAccounts() {
    try {
      const res = await api.listPublishAccounts();
      setAccounts(res.accounts);
    } catch {
      // ignore if backend offline
    }
  }

  useEffect(() => {
    if (!open) return;
    // Only focus close button once when the drawer opens (never on telemetry re-renders)
    closeBtnRef.current?.focus({ preventScroll: true });
    loadAccounts();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCloseRef.current();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open]);

  async function handleSaveAccount() {
    setAccError(null);
    const cleanLabel = label.trim() || PLATFORM_NAMES[platform];
    const credentials: Record<string, string> = {};
    if (platform === "instagram") {
      if (!igUserId.trim() || !metaToken.trim()) {
        setAccError("Instagram User ID and Access Token are required.");
        return;
      }
      credentials.ig_user_id = igUserId.trim();
      credentials.access_token = metaToken.trim();
    } else if (platform === "facebook") {
      if (!metaToken.trim()) {
        setAccError("Facebook Page Access Token is required.");
        return;
      }
      if (fbPageId.trim()) credentials.page_id = fbPageId.trim();
      credentials.access_token = metaToken.trim();
    } else if (xAuthMode === "oauth2") {
      if (!xBearer.trim()) {
        setAccError("X OAuth 2.0 User Access Token is required.");
        return;
      }
      credentials.bearer_token = xBearer.trim();
    } else {
      if (!xApiKey.trim() || !xApiSecret.trim() || !xAccessToken.trim() || !xAccessSecret.trim()) {
        setAccError("All four OAuth 1.0a keys are required.");
        return;
      }
      credentials.api_key = xApiKey.trim();
      credentials.api_secret = xApiSecret.trim();
      credentials.access_token = xAccessToken.trim();
      credentials.access_token_secret = xAccessSecret.trim();
    }

    setSavingAcc(true);
    try {
      await api.upsertPublishAccount({
        platform,
        label: cleanLabel,
        credentials,
        enabled: true,
      });
      setLabel("");
      setIgUserId("");
      setFbPageId("");
      setMetaToken("");
      setXBearer("");
      setXApiKey("");
      setXApiSecret("");
      setXAccessToken("");
      setXAccessSecret("");
      setAddingAccount(false);
      await loadAccounts();
    } catch (err) {
      setAccError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingAcc(false);
    }
  }

  async function handleTestAccount(id: string) {
    setTestingId(id);
    setAccError(null);
    try {
      await api.testPublishAccount(id);
      await loadAccounts();
    } catch (err) {
      setAccError(err instanceof Error ? err.message : String(err));
    } finally {
      setTestingId(null);
    }
  }

  async function handleDeleteAccount(id: string) {
    setAccError(null);
    try {
      await api.deletePublishAccount(id);
      await loadAccounts();
    } catch (err) {
      setAccError(err instanceof Error ? err.message : String(err));
    }
  }

  if (!open) return null;

  const vramTotal = hardware?.vram_total_mb ?? 0;
  const vramUsed = hardware?.vram_used_mb ?? 0;
  const vramPct = vramTotal > 0 ? Math.min(100, (vramUsed / vramTotal) * 100) : 0;
  const ramPct = hardware?.ram_percent ?? 0;
  const diskPct = hardware?.disk_percent ?? 0;
  const workerOnline = worker?.status === "online";

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-sm"
      onClick={onClose}
      role="presentation"
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="system-drawer-title"
        onClick={(e) => e.stopPropagation()}
        className="flex h-full w-full max-w-md flex-col overflow-y-auto border-l border-[var(--hairline)] bg-[var(--sheet)] text-[var(--ink)] shadow-2xl"
      >
        <div className="flex items-center justify-between border-b border-[var(--hairline)] px-5 py-4">
          <h2 id="system-drawer-title" className="text-base font-semibold">
            Studio &amp; Accounts
          </h2>
          <button
            ref={closeBtnRef}
            type="button"
            onClick={onClose}
            aria-label="Close system panel"
            className="apple-pill flex h-10 w-10 items-center justify-center"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="space-y-6 p-5">
          {/* Worker Control */}
          <section className="rounded-[16px] bg-[var(--sheet-group)] p-4">
            <div className="flex items-center justify-between gap-3">
              <div>
                <div className="text-sm font-semibold">GPU Worker</div>
                <div className="mt-0.5 text-xs text-[var(--ink-muted)] mono">
                  API: {wsConnected ? "Connected" : "Offline"} / Worker: {workerOnline ? "Online" : "Stopped"}
                </div>
              </div>
              <button
                type="button"
                disabled={workerBusy || !wsConnected}
                onClick={onToggleWorker}
                className={`inline-flex min-h-[42px] items-center gap-1.5 px-4 text-xs ${
                  workerOnline ? "btn-danger" : "apple-cta"
                } disabled:opacity-45`}
              >
                {workerOnline ? (
                  <>
                    <Square className="h-3.5 w-3.5" aria-hidden="true" />
                    {workerBusy ? "Stopping..." : "Stop"}
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    {workerBusy ? "Starting..." : "Start"}
                  </>
                )}
              </button>
            </div>
          </section>

          {/* Connected Social Accounts (Instagram, Facebook Page, X) */}
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                Connected Accounts ({accounts.length})
              </h3>
              <button
                type="button"
                onClick={() => {
                  setAddingAccount((v) => !v);
                  setAccError(null);
                }}
                className="apple-pill inline-flex min-h-[34px] items-center gap-1 px-3 text-xs"
              >
                <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{addingAccount ? "Cancel" : "Add"}</span>
              </button>
            </div>

            {accError && (
              <div role="alert" className="rounded-[12px] bg-[var(--danger-soft)] p-3 text-xs text-[var(--danger)]">
                {accError}
              </div>
            )}

            {addingAccount && (
              <div className="rounded-[16px] bg-[var(--sheet-group)] p-4 space-y-3">
                <div className="grid grid-cols-3 rounded-full bg-[var(--pill-bg)] p-1 min-h-[38px]">
                  {(["instagram", "facebook", "x"] as const).map((p) => (
                    <button
                      key={p}
                      type="button"
                      aria-pressed={platform === p}
                      onClick={() => {
                        setPlatform(p);
                        setAccError(null);
                      }}
                      className={`rounded-full px-2 text-xs font-medium transition-all ${
                        platform === p
                          ? "bg-[var(--seg-active)] text-[var(--ink)] font-semibold shadow-sm"
                          : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                      }`}
                    >
                      {p === "facebook" ? "Facebook" : p === "instagram" ? "Instagram" : "X"}
                    </button>
                  ))}
                </div>

                <input
                  type="text"
                  value={label}
                  onChange={(e) => setLabel(e.target.value)}
                  placeholder={`Account label (e.g. Main ${PLATFORM_NAMES[platform]})`}
                  className="apple-input min-h-[44px] w-full px-3 text-base sm:text-xs"
                />

                {platform === "instagram" && (
                  <>
                    <input
                      type="text"
                      inputMode="numeric"
                      autoComplete="off"
                      autoCapitalize="none"
                      autoCorrect="off"
                      spellCheck={false}
                      value={igUserId}
                      onChange={(e) => setIgUserId(e.target.value)}
                      placeholder="Instagram Business User ID (numeric)"
                      className="apple-input min-h-[44px] w-full px-3 text-base sm:text-xs mono"
                    />
                    <input
                      type="text"
                      autoComplete="off"
                      autoCapitalize="none"
                      autoCorrect="off"
                      spellCheck={false}
                      value={metaToken}
                      onChange={(e) => setMetaToken(e.target.value)}
                      placeholder="Meta Long-Lived Access Token"
                      className="apple-input min-h-[44px] w-full px-3 text-base sm:text-xs mono"
                    />
                  </>
                )}

                {platform === "facebook" && (
                  <>
                    <input
                      type="text"
                      inputMode="numeric"
                      autoComplete="off"
                      autoCapitalize="none"
                      autoCorrect="off"
                      spellCheck={false}
                      value={fbPageId}
                      onChange={(e) => setFbPageId(e.target.value)}
                      placeholder="Facebook Page ID (optional, auto-detected)"
                      className="apple-input min-h-[44px] w-full px-3 text-base sm:text-xs mono"
                    />
                    <input
                      type="text"
                      autoComplete="off"
                      autoCapitalize="none"
                      autoCorrect="off"
                      spellCheck={false}
                      value={metaToken}
                      onChange={(e) => setMetaToken(e.target.value)}
                      placeholder="Facebook Page Access Token"
                      className="apple-input min-h-[44px] w-full px-3 text-base sm:text-xs mono"
                    />
                  </>
                )}

                {platform === "x" && (
                  <>
                    <div className="grid grid-cols-2 rounded-full bg-[var(--pill-bg)] p-1 min-h-[38px]">
                      <button
                        type="button"
                        onClick={() => setXAuthMode("oauth2")}
                        className={`rounded-full text-xs sm:text-[11px] font-medium ${
                          xAuthMode === "oauth2"
                            ? "bg-[var(--seg-active)] text-[var(--ink)] font-semibold"
                            : "text-[var(--ink-muted)]"
                        }`}
                      >
                        OAuth 2.0 Token
                      </button>
                      <button
                        type="button"
                        onClick={() => setXAuthMode("oauth1")}
                        className={`rounded-full text-xs sm:text-[11px] font-medium ${
                          xAuthMode === "oauth1"
                            ? "bg-[var(--seg-active)] text-[var(--ink)] font-semibold"
                            : "text-[var(--ink-muted)]"
                        }`}
                      >
                        OAuth 1.0a Keys
                      </button>
                    </div>
                    {xAuthMode === "oauth2" ? (
                      <input
                        type="text"
                        autoComplete="off"
                        autoCapitalize="none"
                        autoCorrect="off"
                        spellCheck={false}
                        value={xBearer}
                        onChange={(e) => setXBearer(e.target.value)}
                        placeholder="X OAuth 2.0 User Access Token (tweet.write, media.write)"
                        className="apple-input min-h-[44px] w-full px-3 text-base sm:text-xs mono"
                      />
                    ) : (
                      <div className="space-y-2">
                        <input
                          type="text"
                          autoComplete="off"
                          autoCapitalize="none"
                          autoCorrect="off"
                          spellCheck={false}
                          value={xApiKey}
                          onChange={(e) => setXApiKey(e.target.value)}
                          placeholder="API Key (Consumer Key)"
                          className="apple-input min-h-[44px] w-full px-3 text-base sm:text-xs mono"
                        />
                        <input
                          type="text"
                          autoComplete="off"
                          autoCapitalize="none"
                          autoCorrect="off"
                          spellCheck={false}
                          value={xApiSecret}
                          onChange={(e) => setXApiSecret(e.target.value)}
                          placeholder="API Key Secret"
                          className="apple-input min-h-[44px] w-full px-3 text-base sm:text-xs mono"
                        />
                        <input
                          type="text"
                          autoComplete="off"
                          autoCapitalize="none"
                          autoCorrect="off"
                          spellCheck={false}
                          value={xAccessToken}
                          onChange={(e) => setXAccessToken(e.target.value)}
                          placeholder="Access Token"
                          className="apple-input min-h-[44px] w-full px-3 text-base sm:text-xs mono"
                        />
                        <input
                          type="text"
                          autoComplete="off"
                          autoCapitalize="none"
                          autoCorrect="off"
                          spellCheck={false}
                          value={xAccessSecret}
                          onChange={(e) => setXAccessSecret(e.target.value)}
                          placeholder="Access Token Secret"
                          className="apple-input min-h-[44px] w-full px-3 text-base sm:text-xs mono"
                        />
                      </div>
                    )}
                  </>
                )}

                <button
                  type="button"
                  disabled={savingAcc}
                  onClick={handleSaveAccount}
                  className="apple-cta min-h-[40px] w-full text-xs disabled:opacity-45"
                >
                  {savingAcc ? "Saving..." : "Save Account"}
                </button>
              </div>
            )}

            {accounts.length === 0 ? (
              <div className="rounded-[16px] bg-[var(--sheet-group)] px-4 py-3.5 text-xs text-[var(--ink-muted)]">
                Connect Instagram, Facebook Pages, or X to publish translated videos directly from Pipe.
              </div>
            ) : (
              <ul className="divide-y divide-[var(--hairline)] rounded-[16px] bg-[var(--sheet-group)]">
                {accounts.map((acc) => (
                  <li key={acc.id} className="px-4 py-3 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5 text-xs font-semibold">
                          <span className="truncate">{acc.label}</span>
                          <span className="shrink-0 rounded-full bg-[var(--pill-bg)] px-2 py-0.5 text-[10px] font-medium text-[var(--ink-muted)]">
                            {PLATFORM_NAMES[acc.platform]}
                          </span>
                        </div>
                        {acc.last_test_message && (
                          <div className="mt-0.5 flex items-center gap-1 text-[11px] text-[var(--ink-muted)]">
                            {acc.last_test_ok ? (
                              <CheckCircle2 className="h-3 w-3 shrink-0 text-[var(--ok)]" aria-hidden="true" />
                            ) : (
                              <XCircle className="h-3 w-3 shrink-0 text-[var(--danger)]" aria-hidden="true" />
                            )}
                            <span className="truncate">{acc.last_test_message}</span>
                          </div>
                        )}
                      </div>
                      <div className="flex shrink-0 items-center gap-1.5">
                        <button
                          type="button"
                          disabled={testingId === acc.id}
                          onClick={() => handleTestAccount(acc.id)}
                          className="apple-pill inline-flex min-h-[32px] items-center gap-1 px-2.5 text-[11px]"
                        >
                          {testingId === acc.id ? (
                            <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                          ) : (
                            <Wifi className="h-3 w-3" aria-hidden="true" />
                          )}
                          <span>Test</span>
                        </button>
                        <button
                          type="button"
                          aria-label={`Remove ${acc.label}`}
                          onClick={() => handleDeleteAccount(acc.id)}
                          className="apple-pill flex h-8 w-8 items-center justify-center"
                        >
                          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        </button>
                      </div>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>

          {/* GPU & VRAM */}
          <section className="space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
              Hardware
            </h3>

            <div className="rounded-[16px] bg-[var(--sheet-group)] p-3.5 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium truncate">{hardware?.gpu_name ?? "No GPU detected"}</span>
                <span className="mono text-[var(--ink-muted)]">{hardware?.gpu_utilization_pct ?? 0}% util</span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--pill-bg)]">
                <div
                  className="h-full bg-[var(--accent)] transition-all"
                  style={{ width: `${vramPct.toFixed(1)}%` }}
                />
              </div>
              <div className="flex justify-between text-xs mono text-[var(--ink-muted)]">
                <span>
                  {(vramUsed / 1024).toFixed(1)} / {(vramTotal / 1024).toFixed(1)} GB VRAM
                </span>
                <span>{modelStatus?.active_model_name ?? "Idle"}</span>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-[16px] bg-[var(--sheet-group)] p-3.5 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium">RAM</span>
                  <span className="mono text-[var(--ink-muted)]">{ramPct}%</span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--pill-bg)]">
                  <div className="h-full bg-[var(--ink)] transition-all" style={{ width: `${ramPct}%` }} />
                </div>
                <div className="text-xs mono text-[var(--ink-muted)]">
                  {hardware?.ram_used_gb ?? 0} / {hardware?.ram_total_gb ?? 0} GB
                </div>
              </div>

              <div className="rounded-[16px] bg-[var(--sheet-group)] p-3.5 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium">Disk</span>
                  <span className="mono text-[var(--ink-muted)]">{diskPct}%</span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--pill-bg)]">
                  <div className="h-full bg-[var(--ink)] transition-all" style={{ width: `${diskPct}%` }} />
                </div>
                <div className="text-xs mono text-[var(--ink-muted)]">
                  {hardware?.disk_free_gb ?? 0} GB free
                </div>
              </div>
            </div>
          </section>

          {/* Installed Models */}
          {models && models.models.length > 0 && (
            <section className="space-y-2">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                Models ({models.models.length})
              </h3>
              <ul className="divide-y divide-[var(--hairline)] rounded-[16px] bg-[var(--sheet-group)]">
                {models.models.map((m) => (
                  <li key={m.key} className="flex items-center justify-between gap-3 px-3.5 py-2.5 text-xs">
                    <span className="truncate font-medium">{m.display_name}</span>
                    <span className="shrink-0 mono text-[var(--ink-muted)]">
                      {(m.estimated_vram_mb / 1024).toFixed(1)} GB
                    </span>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
