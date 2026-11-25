import { useEffect, useRef } from "react";
import { Play, Square, X } from "lucide-react";
import type { HardwareSnapshot, ModelStatus, ModelsResponse, WorkerStatus } from "../types";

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

  useEffect(() => {
    if (!open) return;
    closeBtnRef.current?.focus();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const vramTotal = hardware?.vram_total_mb ?? 0;
  const vramUsed = hardware?.vram_used_mb ?? 0;
  const vramPct = vramTotal > 0 ? Math.min(100, (vramUsed / vramTotal) * 100) : 0;
  const ramPct = hardware?.ram_percent ?? 0;
  const diskPct = hardware?.disk_percent ?? 0;
  const workerOnline = worker?.status === "online";

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/60"
      onClick={onClose}
      role="presentation"
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="system-drawer-title"
        onClick={(e) => e.stopPropagation()}
        className="flex h-full w-full max-w-md flex-col overflow-y-auto border-l border-[var(--border)] bg-[var(--surface)] text-[var(--ink)] shadow-2xl"
      >
        <div className="flex items-center justify-between border-b border-[var(--border)] px-5 py-4">
          <h2 id="system-drawer-title" className="text-base font-semibold">
            System
          </h2>
          <button
            ref={closeBtnRef}
            type="button"
            onClick={onClose}
            aria-label="Close system panel"
            className="btn-ghost flex h-11 w-11 items-center justify-center"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="space-y-5 p-5">
          {/* Worker Control */}
          <section className="rounded-lg border border-[var(--border)] bg-[var(--bg)] p-4">
            <div className="flex items-center justify-between gap-3">
              <div>
                <div className="text-sm font-semibold">Worker</div>
                <div className="mt-0.5 text-xs text-[var(--ink-muted)] mono">
                  API: {wsConnected ? "Connected" : "Offline"} / Worker: {workerOnline ? "Online" : "Stopped"}
                </div>
              </div>
              <button
                type="button"
                disabled={workerBusy || !wsConnected}
                onClick={onToggleWorker}
                className={`inline-flex min-h-[44px] items-center gap-1.5 px-3.5 text-xs ${
                  workerOnline ? "btn-danger" : "btn-primary"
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

          {/* GPU & VRAM */}
          <section className="space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
              Hardware
            </h3>

            <div className="rounded-lg border border-[var(--border)] bg-[var(--bg)] p-3.5 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium truncate">{hardware?.gpu_name ?? "No GPU detected"}</span>
                <span className="mono text-[var(--ink-muted)]">{hardware?.gpu_utilization_pct ?? 0}% util</span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--surface-2)]">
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
              <div className="rounded-lg border border-[var(--border)] bg-[var(--bg)] p-3.5 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium">RAM</span>
                  <span className="mono text-[var(--ink-muted)]">{ramPct}%</span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--surface-2)]">
                  <div className="h-full bg-[var(--ink)] transition-all" style={{ width: `${ramPct}%` }} />
                </div>
                <div className="text-xs mono text-[var(--ink-muted)]">
                  {hardware?.ram_used_gb ?? 0} / {hardware?.ram_total_gb ?? 0} GB
                </div>
              </div>

              <div className="rounded-lg border border-[var(--border)] bg-[var(--bg)] p-3.5 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium">Disk</span>
                  <span className="mono text-[var(--ink-muted)]">{diskPct}%</span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--surface-2)]">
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
              <ul className="divide-y divide-[var(--border)] rounded-lg border border-[var(--border)] bg-[var(--bg)]">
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
