export interface HardwareSnapshot {
  gpu_available: boolean;
  gpu_name: string | null;
  cuda_version: string | null;
  driver_version: string | null;
  gpu_utilization_pct: number | null;
  vram_total_mb: number;
  vram_used_mb: number;
  vram_free_mb: number;
  vram_safety_margin_mb: number;
  vram_usable_mb: number;
  ram_total_gb: number;
  ram_used_gb: number;
  ram_free_gb: number;
  ram_percent: number;
  disk_total_gb: number;
  disk_free_gb: number;
  disk_percent: number;
}

export interface ModelStatus {
  state: "idle" | "loading" | "loaded" | "unloading" | "error";
  active_model_key: string | null;
  active_model_name: string | null;
  active_stage: string | null;
  device: string | null;
  precision: string | null;
  vram_before_load_mb: number | null;
  vram_after_load_mb: number | null;
  vram_after_unload_mb: number | null;
  last_error: string | null;
  updated_at: string;
}

export interface WorkerStatus {
  status: "online" | "offline";
  pid: number | null;
  last_seen: string | null;
}

export interface JobStage {
  stage_name: string;
  stage_order: number;
  status: "pending" | "running" | "completed" | "skipped" | "failed";
  model_used: string | null;
  output_path: string | null;
  metrics: Record<string, unknown>;
  error_message: string | null;
  started_at: string | null;
  completed_at: string | null;
}

export interface JobRecord {
  id: string;
  filename: string;
  status: "queued" | "running" | "awaiting_review" | "rendering_hardsub" | "completed" | "failed" | "cancelled";
  current_stage: string | null;
  progress_pct: number;
  config: Record<string, unknown>;
  metadata: Record<string, unknown>;
  error_message: string | null;
  active_model: string | null;
  cancel_requested: boolean;
  require_human_review?: boolean;
  hardsub_mode?: "none" | "id" | "bilingual";
  review_approved?: boolean;
  created_at: string;
  updated_at: string;
  started_at: string | null;
  completed_at: string | null;
  stages: JobStage[];
}

export interface DashboardStats {
  total_jobs: number;
  queued_jobs: number;
  running_jobs: number;
  completed_jobs: number;
  failed_jobs: number;
  cancelled_jobs: number;
  active_job: JobRecord | null;
}

export interface DashboardResponse {
  stats: DashboardStats;
  hardware: HardwareSnapshot;
  model_status: ModelStatus;
  worker: WorkerStatus;
}

export interface ModelCatalogItem {
  key: string;
  display_name: string;
  category: string;
  model_id: string;
  estimated_vram_mb: number;
  requires_gpu: boolean;
  default_precision: string;
  description: string;
  phase: number;
  role: string;
}

export interface GgufModelFile {
  name: string;
  path: string;
  size_gb: number;
  backend: "file" | "ollama";
}

export interface ModelsResponse {
  models: ModelCatalogItem[];
  gguf_files: GgufModelFile[];
  defaults: {
    primary_asr: string;
    secondary_asr: string;
    lightweight_asr: string;
    aligner: string;
    gguf_model: string;
    gguf_backend: string;
    precision: string;
  };
}

export interface JobLogEntry {
  id: number;
  job_id: string;
  stage_name: string | null;
  level: string;
  message: string;
  created_at: string;
}

export interface SubtitleSegment {
  id: number;
  start_ms: number;
  end_ms: number;
  speaker: string | null;
  emotion: string | null;
  text_zh: string;
  text_translated: string;
  uncertain: boolean;
  selected_source: string;
}

export interface TranscriptResponse {
  job_id: string;
  asr_raw: {
    immutable: boolean;
    primary_model: string;
    secondary_model: string | null;
    compared_with_separated: boolean;
    segment_count: number;
    uncertain_count: number;
    segments: Array<Record<string, unknown>>;
  } | null;
  working_subtitles: {
    max_chars_per_line: number;
    segment_count: number;
    edited?: boolean;
    segments: SubtitleSegment[];
  } | null;
  exports: string[];
  hardsub_ready?: boolean;
  hardsub_filename?: string | null;
}

export interface HardsubProgress {
  job_id: string;
  active: boolean;
  encoder?: string;
  percent: number;
  fps?: number | null;
  speed?: string | null;
  eta_sec?: number | null;
}

export interface HardsubStyle {
  font_size?: number;
  margin_v?: number;
  margin_v_pct?: number;
  outline?: number;
  box_opacity?: number;
  position?: "bottom" | "center" | "top";
}

export interface AsrCandidates {
  orig?: string | null;
  tiger?: string | null;
  roformer?: string | null;
  secondary?: string | null;
  judge_reason?: string | null;
}

export interface HitlSegment {
  id: number;
  index: number;
  seq_index: number;
  start_time: number;
  end_time: number;
  start_ms: number;
  end_ms: number;
  zh_text: string;
  id_text: string;
  is_uncertain: boolean;
  bleed_suspected: boolean;
  edited: boolean;
  speaker: string | null;
  emotion: string | null;
  selected_source: string;
  asr_candidates?: AsrCandidates;
}

export interface SegmentsResponse {
  job_id: string;
  filename: string;
  status: JobRecord["status"];
  target_language?: string;
  duration_ms: number;
  video_width: number;
  video_height: number;
  require_human_review: boolean;
  hardsub_mode: "none" | "id" | "bilingual";
  hardsub_style?: HardsubStyle | null;
  hardsub_output_path?: string | null;
  review_approved: boolean;
  hardsub_ready: boolean;
  hardsub_filename: string | null;
  max_chars_per_line: number;
  segments: HitlSegment[];
}

export interface GlossaryEntry {
  id: number;
  job_id: string | null;
  source_zh: string;
  target_id: string;
  category: string;
  notes: string;
  created_at: string;
  updated_at: string;
}
