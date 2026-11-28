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
  publish_history?: PublishHistoryRecord[];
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

export const CANONICAL_EMOTIONS = [
  "neutral",
  "happy",
  "sad",
  "angry",
  "shy",
  "hurt",
  "crying",
  "surprised",
  "fearful",
  "sarcastic",
  "excited",
  "frustrated",
] as const;

export type CanonicalEmotion = (typeof CANONICAL_EMOTIONS)[number];

export const CANONICAL_DELIVERIES = [
  "normal speech",
  "whisper",
  "shouting",
  "soft speech",
  "hesitant",
  "trembling",
  "breathless",
  "laughing",
  "crying",
] as const;

export type CanonicalDelivery = (typeof CANONICAL_DELIVERIES)[number];

export const TTS_ENGINE_OPTIONS = [
  { key: "qwen3-tts-1.7b-custom", label: "Qwen3-TTS 1.7B Acting (Emotion Instruct)" },
  { key: "qwen3-tts-1.7b", label: "Qwen3-TTS 1.7B (Voice Clone)" },
  { key: "qwen3-tts-0.6b", label: "Qwen3-TTS 0.6B (Fast)" },
  { key: "cosyvoice3-0.5b", label: "CosyVoice3 0.5B" },
  { key: "chatterbox-multilingual", label: "Chatterbox Multilingual" },
  { key: "mock-tts", label: "Mock TTS (Test)" },
] as const;

export type TtsEngineKey = (typeof TTS_ENGINE_OPTIONS)[number]["key"];

export const DUBBING_AUDIO_MODES = [
  { value: "dual", label: "Dual Audio (Dubbed + Original)" },
  { value: "replace", label: "Replace Original Audio" },
  { value: "export_only", label: "Export Dubbed Audio Only" },
] as const;

export type DubbingAudioMode = (typeof DUBBING_AUDIO_MODES)[number]["value"];

export interface EmotionMeta {
  emotion?: string;
  intensity?: number;
  delivery?: string;
  confidence?: number;
  manual_override?: boolean;
  fallback_used?: boolean;
  evidence?: Record<string, unknown>;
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
  character_id?: string | null;
  speaker_confidence?: number | null;
  is_overlap?: boolean;
  emotion: string | null;
  emotion_meta?: EmotionMeta | null;
  dub_audio_path?: string | null;
  selected_source: string;
  asr_candidates?: AsrCandidates;
}

export interface DiarizationTurn {
  speaker_id: string;
  start_ms: number;
  end_ms: number;
  confidence: number;
  is_overlap: boolean;
  overlap_speakers: string[];
}

export interface OverlapInterval {
  start_ms: number;
  end_ms: number;
  speakers: string[];
  confidence: number;
}

export interface DiarizationData {
  enabled: boolean;
  fallback?: boolean;
  reason?: string;
  model_used?: string | null;
  backend?: string | null;
  audio_source?: string | null;
  duration_ms?: number;
  speaker_ids: string[];
  turns: DiarizationTurn[];
  overlaps: OverlapInterval[];
  speaker_stats?: Record<string, { turn_count?: number; total_duration_ms?: number }>;
}

export interface CharacterEmbedding {
  id: string;
  character_id: string;
  embedding_model: string;
  embedding_version: string;
  dim: number;
  source_job_id: string | null;
  quality_score: number;
  created_at: string;
}

export interface CharacterReference {
  id: string;
  character_id: string;
  audio_path: string;
  source_job_id: string | null;
  source_type: string;
  duration_sec: number;
  snr_db: number;
  quality_score: number;
  transcript: string;
  created_at: string;
}

export interface VoiceProfile {
  id: string;
  character_id: string;
  tts_model: string;
  reference_id: string | null;
  reference_audio_path: string | null;
  language: string;
  config: Record<string, unknown>;
  notes: string;
  created_at: string;
  updated_at: string;
}

export interface CharacterRecord {
  id: string;
  display_name: string;
  speaking_style: string;
  language: string;
  notes: string;
  created_at: string;
  updated_at: string;
  embeddings: CharacterEmbedding[];
  references: CharacterReference[];
  voice_profiles: VoiceProfile[];
}

export interface DuplicateCharacterPair {
  character_a_id: string;
  character_a_name: string;
  character_b_id: string;
  character_b_name: string;
  similarity: number;
  embedding_model: string;
  embedding_version: string;
}

export interface CharactersResponse {
  characters: CharacterRecord[];
  duplicates: DuplicateCharacterPair[];
}

export interface EpisodeSpeaker {
  job_id: string;
  speaker_id: string;
  character_id: string | null;
  character_name?: string | null;
  speaking_style?: string | null;
  embedding_model?: string | null;
  match_confidence: number | null;
  match_status: string;
  turn_count: number;
  total_duration_sec: number;
  reference_audio_path: string | null;
  updated_at: string;
}

export interface DiarizationResponse {
  job_id: string;
  diarization: DiarizationData | null;
  episode_speakers: EpisodeSpeaker[];
  characters: CharacterRecord[];
}

export interface DubbingMixConfig {
  dialogue_gain_db?: number;
  bgm_gain_db?: number;
  sfx_gain_db?: number;
  ducking_db?: number;
  ducking_attack_ms?: number;
  ducking_release_ms?: number;
  loudness_target_lufs?: number | null;
}

export interface DubbingManifest {
  job_id: string;
  tts_model: string;
  target_language: string;
  clip_count: number;
  duration_overflow_count: number;
  duration_overflow_indices: number[];
  max_sync_error_ms: number;
  mean_sync_error_ms: number;
  speaker_count: number;
  overlap_pairs_count: number;
  clipping_samples: number;
  peak_dbfs: number;
  integrated_lufs: number | null;
  source_lufs: number | null;
  bgm_preserved: boolean;
  bgm_source: string;
  sfx_preserved: boolean;
  sfx_source: string;
  limitations?: string[];
  mix_config: DubbingMixConfig;
  clips?: Array<Record<string, unknown>>;
}

export interface DubbingManifestResponse {
  job_id: string;
  dubbed_audio_ready: boolean;
  manifest: DubbingManifest | null;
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

export type PublishPlatform = "instagram" | "facebook" | "x";

export interface PublishAccount {
  id: string;
  platform: PublishPlatform;
  label: string;
  credentials: Record<string, string>;
  enabled: boolean;
  last_tested_at: string | null;
  last_test_ok: boolean | null;
  last_test_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface PublishHistoryRecord {
  id: string;
  job_id: string;
  account_id: string;
  platform: PublishPlatform;
  account_label: string;
  status: "queued" | "uploading" | "published" | "failed";
  caption: string;
  post_id: string | null;
  post_url: string | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}
