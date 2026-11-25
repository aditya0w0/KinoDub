import type {
  DashboardResponse,
  GlossaryEntry,
  HardsubStyle,
  JobLogEntry,
  JobRecord,
  ModelsResponse,
  SegmentsResponse,
  SubtitleSegment,
  TranscriptResponse,
} from "./types";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || JSON.stringify(err);
    } catch {
      detail = (await res.text()) || detail;
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getDashboard: () => jsonFetch<DashboardResponse>("/api/dashboard"),
  startWorker: () =>
    jsonFetch<{ started: boolean; pid?: number; reason?: string }>("/api/system/worker/start", {
      method: "POST",
    }),
  stopWorker: () =>
    jsonFetch<{ stopped: boolean; reason?: string }>("/api/system/worker/stop", {
      method: "POST",
    }),
  getModels: () => jsonFetch<ModelsResponse>("/api/models"),
  listJobs: () => jsonFetch<{ jobs: JobRecord[] }>("/api/jobs"),
  getJob: (jobId: string) => jsonFetch<{ job: JobRecord }>(`/api/jobs/${jobId}`),
  getJobLogs: (jobId: string, afterId = 0) =>
    jsonFetch<{ logs: JobLogEntry[] }>(`/api/jobs/${jobId}/logs?after_id=${afterId}`),
  cancelJob: (jobId: string) =>
    jsonFetch<{ job: JobRecord }>(`/api/jobs/${jobId}/cancel`, { method: "POST" }),
  retryJob: (jobId: string, fromStage?: string) =>
    jsonFetch<{ job: JobRecord }>(`/api/jobs/${jobId}/retry`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ from_stage: fromStage ?? null }),
    }),
  deleteJob: (jobId: string) =>
    jsonFetch<{ deleted: boolean }>(`/api/jobs/${jobId}`, { method: "DELETE" }),

  uploadVideos: async (files: File[], config: Record<string, unknown>) => {
    const form = new FormData();
    for (const f of files) {
      form.append("files", f);
    }
    form.append("config_json", JSON.stringify(config));
    return jsonFetch<{ jobs: JobRecord[] }>("/api/jobs/upload", {
      method: "POST",
      body: form,
    });
  },

  probeBilibiliUrl: (url: string, cookiesFromBrowser?: string) =>
    jsonFetch<{
      info: {
        url: string;
        webpage_url: string;
        id: string;
        title: string;
        uploader: string;
        duration_sec: number | null;
        thumbnail?: string | null;
        view_count?: number | null;
        suggested_filename: string;
      };
    }>("/api/jobs/probe-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url,
        cookies_from_browser: cookiesFromBrowser || null,
      }),
    }),

  createJobFromUrl: (payload: {
    url: string;
    title?: string;
    duration_sec?: number | null;
    uploader?: string;
    download_quality: "best" | "1080" | "720";
    cookies_from_browser?: string | null;
    config: Record<string, unknown>;
  }) =>
    jsonFetch<{ job: JobRecord }>("/api/jobs/from-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  getTranscript: (jobId: string) =>
    jsonFetch<TranscriptResponse>(`/api/jobs/${jobId}/transcript`),

  getSegments: (jobId: string) =>
    jsonFetch<SegmentsResponse>(`/api/jobs/${jobId}/segments`),

  smoothTiming: (jobId: string) =>
    jsonFetch<SegmentsResponse>(`/api/jobs/${jobId}/segments/smooth-timing`, {
      method: "POST",
    }),

  submitAudioFeedback: (jobId: string, seqIndex: number, decision: "bgm_leak" | "clean_audio") =>
    jsonFetch<
      SegmentsResponse & {
        learner_feedback: {
          decision: string;
          total_feedback_examples: number;
          status: string;
        };
      }
    >(`/api/jobs/${jobId}/segments/${seqIndex}/audio-feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision }),
    }),

  patchSegments: (
    jobId: string,
    segments: Array<{
      id?: number;
      index?: number;
      seq_index?: number;
      zh_text?: string;
      id_text?: string;
      start_ms?: number;
      end_ms?: number;
      speaker?: string | null;
      emotion?: string | null;
      is_uncertain?: boolean;
      bleed_suspected?: boolean;
      edited?: boolean;
      asr_candidates?: Record<string, unknown>;
    }>,
    maxCharsPerLine = 42,
    replaceAll = false,
  ) =>
    jsonFetch<SegmentsResponse>(`/api/jobs/${jobId}/segments`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        segments,
        max_chars_per_line: maxCharsPerLine,
        replace_all: replaceAll,
      }),
    }),

  getRawSubtitles: (jobId: string, format: "srt" | "ass" = "srt", lang: "id" | "bilingual" = "id") =>
    jsonFetch<{ format: string; lang: string; content: string }>(
      `/api/jobs/${jobId}/subtitles/raw?format=${format}&lang=${lang}`,
    ),

  putRawSubtitles: async (
    jobId: string,
    content: string,
    lang: "id" | "bilingual" = "id",
  ): Promise<{ ok: true; data: SegmentsResponse } | { ok: false; line_number?: number; message: string }> => {
    const res = await fetch(`/api/jobs/${jobId}/subtitles/raw`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ format: "srt", lang, content }),
    });
    const body = await res.json();
    if (!res.ok) {
      return {
        ok: false,
        line_number: body.line_number,
        message: body.message || body.detail || `HTTP ${res.status}`,
      };
    }
    return { ok: true, data: body as SegmentsResponse };
  },

  exportSubtitlesOnly: (jobId: string) =>
    jsonFetch<{ job_id: string; downloads: Record<string, string> }>(
      `/api/jobs/${jobId}/export-subtitles`,
      { method: "POST" },
    ),

  approveJob: (
    jobId: string,
    payload?: { hardsub_mode?: "none" | "id" | "bilingual"; style?: HardsubStyle },
  ) =>
    jsonFetch<{ job: JobRecord; exported_files: string[] }>(`/api/jobs/${jobId}/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload ?? {}),
    }),

  mediaUrl: (jobId: string) => `/api/jobs/${jobId}/media`,
  audioUrl: (jobId: string) => `/api/jobs/${jobId}/audio`,
  outputVideoUrl: (jobId: string, download = false) =>
    download ? `/api/jobs/${jobId}/output-video?download=1` : `/api/jobs/${jobId}/output-video`,

  saveSubtitles: (jobId: string, segments: SubtitleSegment[], maxCharsPerLine = 42) =>
    jsonFetch<{ working_subtitles: TranscriptResponse["working_subtitles"]; exported_files: string[] }>(
      `/api/jobs/${jobId}/subtitles`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ segments, max_chars_per_line: maxCharsPerLine }),
      },
    ),

  exportUrl: (jobId: string, fmt: string) => `/api/jobs/${jobId}/export/${fmt}`,

  listGlossary: (jobId?: string) =>
    jsonFetch<{ entries: GlossaryEntry[] }>(
      jobId ? `/api/glossary?job_id=${encodeURIComponent(jobId)}` : "/api/glossary",
    ),

  createGlossary: (payload: {
    source_zh: string;
    target_id: string;
    category: string;
    notes: string;
    job_id?: string | null;
  }) =>
    jsonFetch<{ entry: GlossaryEntry }>("/api/glossary", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  deleteGlossary: (entryId: number) =>
    jsonFetch<{ deleted: boolean }>(`/api/glossary/${entryId}`, { method: "DELETE" }),
};

export function formatMs(ms: number): string {
  const safe = Math.max(0, Math.round(ms));
  const h = Math.floor(safe / 3600000);
  const m = Math.floor((safe % 3600000) / 60000);
  const s = Math.floor((safe % 60000) / 1000);
  const rem = safe % 1000;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${String(rem).padStart(3, "0")}`;
}

export function parseMs(ts: string): number | null {
  const m = ts.trim().match(/^(\d{1,2}):(\d{2}):(\d{2})[.,](\d{1,3})$/);
  if (!m) return null;
  const [, h, min, sec, ms] = m;
  return Number(h) * 3600000 + Number(min) * 60000 + Number(sec) * 1000 + Number(ms.padEnd(3, "0"));
}
