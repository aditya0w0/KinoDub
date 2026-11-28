import { useCallback, useEffect, useState } from "react";
import { BookOpen, Film, Moon, Sun, Subtitles, Users } from "lucide-react";
import { api } from "./api";
import { SystemDrawer } from "./components/SystemDrawer";
import { CharactersPage } from "./pages/CharactersPage";
import { GlossaryPage } from "./pages/GlossaryPage";
import { JobsPage } from "./pages/JobsPage";
import { TranscriptEditorPage } from "./pages/TranscriptEditorPage";
import type { DashboardResponse, HardsubProgress, JobRecord, ModelsResponse } from "./types";

type Tab = "jobs" | "editor" | "characters" | "glossary";

function readInitialRoute(): { tab: Tab; jobId: string | null } {
  const params = new URLSearchParams(window.location.search);
  const jobId = params.get("jobId");
  if (window.location.pathname === "/editor" || jobId) {
    return { tab: "editor", jobId };
  }
  if (window.location.pathname === "/characters") {
    return { tab: "characters", jobId: null };
  }
  if (window.location.pathname === "/glossary") {
    return { tab: "glossary", jobId: null };
  }
  return { tab: "jobs", jobId: null };
}

function readInitialTheme(): "dark" | "light" {
  try {
    const saved = localStorage.getItem("pipe-theme");
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // ignore storage errors
  }
  return document.documentElement.classList.contains("dark") ? "dark" : "light";
}

export default function App() {
  const initial = readInitialRoute();
  const [tab, setTab] = useState<Tab>(initial.tab);
  const [theme, setTheme] = useState<"dark" | "light">(readInitialTheme);
  const [systemOpen, setSystemOpen] = useState(false);

  const [dashboard, setDashboard] = useState<DashboardResponse | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [jobsLoaded, setJobsLoaded] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(initial.jobId);
  const [wsConnected, setWsConnected] = useState(false);
  const [workerBusy, setWorkerBusy] = useState(false);
  const [hardsubProgress, setHardsubProgress] = useState<HardsubProgress | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") root.classList.add("dark");
    else root.classList.remove("dark");
    try {
      localStorage.setItem("pipe-theme", theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const navigate = (nextTab: Tab, jobId?: string | null) => {
    setTab(nextTab);
    const targetId = jobId !== undefined ? jobId : selectedJobId;
    if (jobId !== undefined) setSelectedJobId(jobId);
    if (nextTab === "editor") {
      const qs = targetId ? `?jobId=${encodeURIComponent(targetId)}` : "";
      window.history.replaceState(null, "", `/editor${qs}`);
    } else if (nextTab === "characters") {
      window.history.replaceState(null, "", "/characters");
    } else if (nextTab === "glossary") {
      window.history.replaceState(null, "", "/glossary");
    } else if (window.location.pathname !== "/") {
      window.history.replaceState(null, "", "/");
    }
  };

  const refreshAll = async () => {
    try {
      const [dash, jobRes, modRes] = await Promise.all([
        api.getDashboard(),
        api.listJobs(),
        api.getModels(),
      ]);
      setDashboard(dash);
      setJobs(jobRes.jobs);
      setModels(modRes);
      setLoadError(null);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Unable to reach local backend.");
    } finally {
      setJobsLoaded(true);
    }
  };

  const handleToggleWorker = async () => {
    setWorkerBusy(true);
    try {
      if (dashboard?.worker.status === "online") {
        await api.stopWorker();
      } else {
        await api.startWorker();
      }
      await refreshAll();
    } finally {
      setWorkerBusy(false);
    }
  };

  useEffect(() => {
    refreshAll();
    const poll = window.setInterval(() => {
      api
        .listJobs()
        .then((r) => {
          setJobs(r.jobs);
          setLoadError(null);
        })
        .catch(() => {});
    }, 3000);

    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/events`);
    ws.onopen = () => setWsConnected(true);
    ws.onclose = () => setWsConnected(false);
    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "telemetry") {
          setDashboard({
            hardware: msg.hardware,
            model_status: msg.model_status,
            worker: msg.worker,
            stats: msg.stats,
          });
          if (msg.hardsub_progress) {
            setHardsubProgress(msg.hardsub_progress);
          }
        }
      } catch {
        // ignore malformed telemetry
      }
    };

    return () => {
      window.clearInterval(poll);
      ws.close();
    };
  }, []);

  const activeCount = (dashboard?.stats.running_jobs ?? 0) + (dashboard?.stats.queued_jobs ?? 0);
  const workerOnline = dashboard?.worker.status === "online";
  const vramUsedGb = ((dashboard?.hardware.vram_used_mb ?? 0) / 1024).toFixed(1);
  const vramTotalGb = ((dashboard?.hardware.vram_total_mb ?? 0) / 1024).toFixed(0);
  const gpuName = dashboard?.hardware.gpu_name || "GPU";
  const engineBusy = dashboard?.model_status.state === "loaded" || dashboard?.model_status.state === "loading";
  const systemLabel = !wsConnected
    ? "Offline"
    : !workerOnline
      ? "Engine Paused"
      : engineBusy
        ? "Engine Active"
        : "Engine Ready";
  const systemTooltip = !wsConnected
    ? "Backend disconnected"
    : `${gpuName}: ${vramUsedGb} / ${vramTotalGb} GB VRAM (${dashboard?.hardware.gpu_utilization_pct ?? 0}% util)`;

  const handleCloseSystem = useCallback(() => setSystemOpen(false), []);

  const navItems: Array<{ id: Tab; label: string; icon: typeof Film; badge?: number }> = [
    { id: "jobs", label: "Jobs", icon: Film, badge: activeCount > 0 ? activeCount : undefined },
    { id: "editor", label: "Editor", icon: Subtitles },
    { id: "characters", label: "Characters", icon: Users },
    { id: "glossary", label: "Glossary", icon: BookOpen },
  ];

  return (
    <div
      className={`overflow-x-hidden bg-[var(--bg)] text-[var(--ink)] ${
        tab === "editor"
          ? "h-[100dvh] overflow-hidden flex flex-col"
          : "min-h-screen"
      }`}
    >
      <a href="#main-content" className="skip-link">
        Skip to content
      </a>

      <header
        className="sticky top-0 z-40 shrink-0 backdrop-blur-xl border-b border-[var(--hairline)]"
        style={{ backgroundColor: "var(--nav-bg)" }}
      >
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-3 px-4 sm:px-6">
          {/* Left: Brand mark + macOS Segmented Pill Navigation */}
          <div className="flex items-center gap-6 min-w-0">
            <button
              type="button"
              onClick={() => navigate("jobs")}
              className="flex items-center gap-2.5 text-left transition-transform duration-200 active:scale-[0.98]"
              aria-label="Pipe home"
            >
              <span
                className="h-5 w-1.5 rounded-full bg-[var(--accent)]"
                aria-hidden="true"
              />
              <span className="text-base font-semibold tracking-tight">Pipe</span>
            </button>

            <nav
              aria-label="Primary"
              className="hidden md:inline-flex items-center rounded-full bg-[var(--pill-bg)] p-1"
            >
              {navItems.map(({ id, label, badge }) => {
                const active = tab === id;
                return (
                  <button
                    key={id}
                    type="button"
                    aria-current={active ? "page" : undefined}
                    onClick={() => navigate(id)}
                    className={`flex min-h-[34px] items-center gap-2 rounded-full px-4 text-xs transition-all duration-200 ease-out active:scale-[0.98] ${
                      active
                        ? "bg-[var(--seg-active)] font-semibold text-[var(--ink)] shadow-sm"
                        : "font-medium text-[var(--ink-muted)] hover:text-[var(--ink)]"
                    }`}
                  >
                    <span>{label}</span>
                    {badge !== undefined && (
                      <span className="rounded-full px-1.5 py-0.5 text-[10px] font-semibold mono bg-[var(--accent-soft)] text-[var(--accent-ink)]">
                        {badge}
                      </span>
                    )}
                  </button>
                );
              })}
            </nav>
          </div>

          {/* Right: Subtle Engine Status Pill + Theme Toggle */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setSystemOpen(true)}
              aria-expanded={systemOpen}
              title={systemTooltip}
              aria-label={`${systemLabel}. ${systemTooltip}. Open system drawer`}
              className="apple-pill flex min-h-[38px] items-center gap-2 px-3.5 text-xs"
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  !wsConnected
                    ? "bg-[var(--danger)]"
                    : workerOnline
                      ? "bg-[var(--ok)]"
                      : "bg-[var(--accent)]"
                }`}
                aria-hidden="true"
              />
              <span>{systemLabel}</span>
            </button>

            <button
              type="button"
              onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
              aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              className="apple-pill flex h-9 w-9 items-center justify-center"
            >
              {theme === "dark" ? (
                <Sun className="h-4 w-4" aria-hidden="true" />
              ) : (
                <Moon className="h-4 w-4" aria-hidden="true" />
              )}
            </button>
          </div>
        </div>
      </header>

      <main
        id="main-content"
        className={`mx-auto w-full max-w-7xl px-3 sm:px-6 ${
          tab === "editor"
            ? "flex-1 min-h-0 overflow-hidden py-2 sm:py-3 pb-[calc(62px+env(safe-area-inset-bottom))] md:pb-4"
            : "py-4 sm:py-5 pb-[calc(76px+env(safe-area-inset-bottom))] md:pb-10"
        }`}
      >
        {tab === "jobs" && (
          <JobsPage
            jobs={jobs}
            jobsLoaded={jobsLoaded}
            loadError={loadError}
            models={models}
            selectedJobId={selectedJobId}
            onSelectJob={setSelectedJobId}
            onOpenEditor={(id) => navigate("editor", id)}
            onRefresh={refreshAll}
          />
        )}

        {tab === "editor" && (
          <TranscriptEditorPage
            jobs={jobs}
            jobId={selectedJobId}
            onSelectJob={(id) => navigate("editor", id)}
            onRefresh={refreshAll}
            hardsubProgress={hardsubProgress}
          />
        )}

        {tab === "characters" && <CharactersPage />}

        {tab === "glossary" && <GlossaryPage />}
      </main>

      {/* Mobile Bottom Navigation (< md) */}
      <nav
        aria-label="Mobile navigation"
        className="fixed inset-x-0 bottom-0 z-40 border-t border-[var(--hairline)] backdrop-blur-xl md:hidden pb-[env(safe-area-inset-bottom)]"
        style={{ backgroundColor: "var(--nav-bg)" }}
      >
        <div className="grid grid-cols-4">
          {navItems.map(({ id, label, icon: Icon, badge }) => {
            const active = tab === id;
            return (
              <button
                key={id}
                type="button"
                aria-current={active ? "page" : undefined}
                onClick={() => navigate(id)}
                className={`relative flex min-h-[54px] flex-col items-center justify-center gap-1 text-xs font-medium transition-colors ${
                  active ? "text-[var(--accent-ink)] font-semibold" : "text-[var(--ink-muted)]"
                }`}
              >
                {active && (
                  <span
                    className="absolute inset-x-6 top-0 h-[2px] bg-[var(--accent)]"
                    aria-hidden="true"
                  />
                )}
                <div className="relative">
                  <Icon className="h-4 w-4" aria-hidden="true" />
                  {badge !== undefined && (
                    <span className="absolute -right-3 -top-1.5 rounded px-1 text-[10px] font-semibold mono bg-[var(--accent)] text-[var(--accent-contrast)]">
                      {badge}
                    </span>
                  )}
                </div>
                <span>{label}</span>
              </button>
            );
          })}
        </div>
      </nav>

      <SystemDrawer
        open={systemOpen}
        onClose={handleCloseSystem}
        hardware={dashboard?.hardware ?? null}
        modelStatus={dashboard?.model_status ?? null}
        worker={dashboard?.worker ?? null}
        models={models}
        wsConnected={wsConnected}
        workerBusy={workerBusy}
        onToggleWorker={handleToggleWorker}
      />
    </div>
  );
}
