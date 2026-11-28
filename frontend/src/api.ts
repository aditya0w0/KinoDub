import type {
  CharacterRecord,
  CharactersResponse,
  DashboardResponse,
  DiarizationResponse,
  DubbingAudioMode,
  DubbingManifest,
  DubbingManifestResponse,
  DubbingMixConfig,
  EmotionMeta,
  EpisodeSpeaker,
  GlossaryEntry,
  HardsubStyle,
  JobLogEntry,
  JobRecord,
  ModelsResponse,
  PublishAccount,
  PublishHistoryRecord,
  PublishPlatform,
  SegmentsResponse,
  SubtitleSegment,
  TranscriptResponse,
  VoiceProfile,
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

  createJobsFromUrlsBatch: async (payload: {
    urls: string[];
    download_quality: "best" | "1080" | "720";
    cookies_from_browser?: string | null;
    config: Record<string, unknown>;
  }) => {
    try {
      return await jsonFetch<{ jobs: JobRecord[]; errors: Array<{ url: string; error: string }> }>(
        "/api/jobs/from-urls-batch",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
      );
    } catch (err) {
      // Seamless fallback if backend hasn't restarted yet during an active GPU job
      // Note: FastAPI returns 405 Method Not Allowed (matching GET /api/jobs/{job_id}) when the route isn't registered yet
      if (err instanceof Error && /404|405|Not Found|Method Not Allowed/i.test(err.message)) {
        const jobs: JobRecord[] = [];
        const errors: Array<{ url: string; error: string }> = [];
        for (const u of payload.urls) {
          try {
            const res = await api.createJobFromUrl({
              url: u,
              download_quality: payload.download_quality,
              cookies_from_browser: payload.cookies_from_browser,
              config: { ...payload.config, require_human_review: false },
            });
            jobs.push(res.job);
          } catch (e) {
            errors.push({ url: u, error: e instanceof Error ? e.message : String(e) });
          }
        }
        if (jobs.length === 0 && errors.length > 0) throw new Error(errors[0].error);
        return { jobs, errors };
      }
      throw err;
    }
  },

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
      character_id?: string | null;
      emotion?: string | null;
      emotion_meta?: EmotionMeta | null;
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
    payload?: {
      hardsub_mode?: "none" | "id" | "bilingual";
      style?: HardsubStyle;
      remove_watermark?: boolean;
      enable_dubbing?: boolean;
      tts_model?: string;
      dubbing_audio_mode?: DubbingAudioMode;
      use_voice_cloning?: boolean;
      dubbing_mix?: DubbingMixConfig;
    },
  ) =>
    jsonFetch<{ job: JobRecord; exported_files: string[] }>(`/api/jobs/${jobId}/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload ?? {}),
    }),

  getJobDiarization: (jobId: string) =>
    jsonFetch<DiarizationResponse>(`/api/jobs/${jobId}/diarization`),

  assignEpisodeSpeaker: (
    jobId: string,
    payload: {
      speaker_id: string;
      character_id?: string | null;
      create_display_name?: string | null;
      add_reference?: boolean;
    },
  ) =>
    jsonFetch<{
      job_id: string;
      speaker_id: string;
      character_id: string;
      episode_speaker?: EpisodeSpeaker;
      updated_segments?: number;
    }>(`/api/jobs/${jobId}/speakers/assign`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  speakerReferenceAudioUrl: (jobId: string, speakerId: string) =>
    `/api/jobs/${jobId}/speakers/${encodeURIComponent(speakerId)}/reference-audio`,

  listCharacters: () => jsonFetch<CharactersResponse>("/api/characters"),

  createCharacter: (payload: {
    display_name: string;
    speaking_style?: string;
    language?: string;
    notes?: string;
  }) =>
    jsonFetch<{ character: CharacterRecord }>("/api/characters", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  updateCharacter: (
    characterId: string,
    payload: {
      display_name?: string;
      speaking_style?: string;
      language?: string;
      notes?: string;
    },
  ) =>
    jsonFetch<{ character: CharacterRecord }>(`/api/characters/${characterId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  deleteCharacter: (characterId: string) =>
    jsonFetch<{ deleted: boolean }>(`/api/characters/${characterId}`, {
      method: "DELETE",
    }),

  mergeCharacters: (payload: {
    source_character_id: string;
    target_character_id: string;
  }) =>
    jsonFetch<{ character: CharacterRecord }>("/api/characters/merge", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  upsertVoiceProfile: (
    characterId: string,
    payload: {
      tts_model: string;
      reference_id?: string | null;
      reference_audio_path?: string | null;
      language?: string;
      config?: Record<string, unknown>;
      notes?: string;
    },
  ) =>
    jsonFetch<{ voice_profile: VoiceProfile }>(`/api/characters/${characterId}/voice-profile`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  referenceAudioUrl: (refId: string) =>
    `/api/characters/references/${encodeURIComponent(refId)}/audio`,

  getDubbingManifest: (jobId: string) =>
    jsonFetch<DubbingManifestResponse>(`/api/jobs/${jobId}/dubbing/manifest`),

  dubbedAudioUrl: (jobId: string, cacheBust?: string | number) =>
    cacheBust
      ? `/api/jobs/${jobId}/dubbing/audio?t=${encodeURIComponent(String(cacheBust))}`
      : `/api/jobs/${jobId}/dubbing/audio`,

  segmentDubAudioUrl: (jobId: string, seqIndex: number, cacheBust?: string | number) =>
    cacheBust
      ? `/api/jobs/${jobId}/segments/${seqIndex}/dub-audio?t=${encodeURIComponent(String(cacheBust))}`
      : `/api/jobs/${jobId}/segments/${seqIndex}/dub-audio`,

  regenerateSegmentDub: (
    jobId: string,
    seqIndex: number,
    payload?: {
      tts_model?: string;
      text?: string;
      emotion?: string;
      intensity?: number;
      delivery?: string;
      reference_audio_path?: string | null;
      speed?: number;
    },
  ) =>
    jsonFetch<{
      job_id: string;
      seq_index: number;
      dub_audio_path?: string;
      duration_ms?: number;
      manifest?: DubbingManifest;
    }>(`/api/jobs/${jobId}/segments/${seqIndex}/regenerate-dub`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload ?? {}),
    }),

  remixDubbing: (
    jobId: string,
    payload: DubbingMixConfig,
  ) =>
    jsonFetch<{
      job_id: string;
      dubbed_audio_ready?: boolean;
      manifest: DubbingManifest;
    }>(`/api/jobs/${jobId}/dubbing/remix`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  thumbnailUrl: (jobId: string) => `/api/jobs/${jobId}/thumbnail`,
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

  listPublishAccounts: () => jsonFetch<{ accounts: PublishAccount[] }>("/api/publish/accounts"),

  upsertPublishAccount: (payload: {
    id?: string | null;
    platform: PublishPlatform;
    label: string;
    credentials: Record<string, string>;
    enabled?: boolean;
  }) =>
    jsonFetch<{ account: PublishAccount }>("/api/publish/accounts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  deletePublishAccount: (accountId: string) =>
    jsonFetch<{ deleted: boolean }>(`/api/publish/accounts/${accountId}`, { method: "DELETE" }),

  testPublishAccount: (accountId: string) =>
    jsonFetch<{ ok: boolean; message: string; account_handle?: string | null; account: PublishAccount }>(
      `/api/publish/accounts/${accountId}/test`,
      { method: "POST" },
    ),

  publishJob: (
    jobId: string,
    payload: {
      account_ids: string[];
      caption: string;
      title?: string | null;
      fb_format?: "auto" | "reel" | "video" | "both";
      auto_split?: boolean;
      reel_vertical_pad?: boolean;
      vertical_top_text?: string;
      vertical_bottom_text?: string;
    },
  ) =>
    jsonFetch<{ records: PublishHistoryRecord[] }>(`/api/jobs/${jobId}/publish`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  getPublishHistory: (jobId: string) =>
    jsonFetch<{ history: PublishHistoryRecord[] }>(`/api/jobs/${jobId}/publish-history`),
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
