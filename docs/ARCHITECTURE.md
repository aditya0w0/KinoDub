# Architecture and API Reference

This document explains how Pipe manages GPU memory, handles noisy BGM tracks, arbitrates ASR output, renders hardsubs, and exposes its local HTTP and WebSocket API.

## Sequential GPU lifecycle

Consumer 12 GB GPUs cannot hold an ASR model, vocal separator, forced aligner, and 28B MoE translation model at the same time. `ModelManager` (`backend/app/core/model_manager.py`) enforces a strict single-resident policy:

1. Before loading a model, the manager checks free VRAM via NVML and requires `VRAM_SAFETY_MARGIN_MB` (default `2048 MiB`) headroom above estimated model usage.
2. Each stage acquires its adapter inside a context manager (`with ctx.model_manager.acquire(...) as adapter:`).
3. On exit, the adapter unloads weights to CPU or terminates its external `llama-server` child process tree, runs `gc.collect()`, `torch.cuda.synchronize()`, `torch.cuda.empty_cache()`, and `torch.cuda.ipc_collect()`, then records recovered VRAM.
4. Job cancellation uses recursive process-tree termination (`psutil`) so cancelling mid-stage stops `llama-server.exe` or FFmpeg immediately and frees GPU memory.

## Dynamic dual-separation cascade

Running heavy vocal separation on every segment degrades clean dialogue and wastes time. When `Clean BGM` is enabled in `dynamic_cascade` mode (`backend/app/pipeline/stages/source_separation.py`), Pipe uses three stages:

1. **Acoustic triage (CPU):** After `TIGER-DnR` splits dialogue, music, and SFX stems, each VAD segment is measured for music-to-dialogue RMS ratio, CPU Silero clean-speech probability (`vad_clean_speech_prob`), spectral flatness, and spectral centroid. Clearly clean segments stay on original audio; heavy BGM bleed segments escalate directly to `BS-RoFormer`.
2. **Laya multilingual routing:** Ambiguous segments pass to `LayaDecisionAdapter` (`backend/app/adapters/decision_laya.py`), which asks strict two-option routing questions (`A`/`B`) with abstain gating. Segments with strong vocal probability (`vad_clean_speech_prob >= 0.50`) are never hard-dropped by Laya. After `BS-RoFormer` runs, if the RoFormer transcript closely matches original audio (`similarity >= 0.80`), the bleed flag clears automatically.
3. **Human-in-the-loop learning:** In the editor, clicking `Confirm Clean` or `Drop BGM` calls `POST /api/jobs/{job_id}/segments/{seq_index}/audio-feedback`. The backend persists the labeled example synchronously to `data/laya_multilingual_learner/hitl_audio_feedback.jsonl` and updates a cached background `laya.Learner` thread so the UI stays responsive.

## ASR hotword scoping and echo guard

Large global glossaries (50+ character names) can cause `Qwen3-ASR-1.7B` to echo its comma-separated `context` string verbatim on very short noisy blips. Pipe prevents this in two places:

- `ASRStage` (`backend/app/pipeline/stages/asr.py`) sends job-scoped glossary terms plus global terms that appear in the video title to Qwen3-ASR (capped at 20 terms), while still passing the full global glossary to the LLM translator.
- `Qwen3ASRAdapter` (`backend/app/adapters/asr_qwen3.py`) checks every chunk output with `_is_hotword_echo()` and clears outputs that predominantly repeat the injected hotword list.

## Translation and subtitle timing

`TranslationStage` (`backend/app/pipeline/stages/translation.py`) translates from the immutable Chinese transcript (`stages/asr_raw.json` or `stages/aligned.json`) in batches with a configurable sliding context window (`translation_context_window`, default `4`) and checkpoints progress to `stages/translation_partial.json` after every batch so long videos can resume cleanly.

The system prompt in `GGUFTranslatorAdapter` (`backend/app/adapters/translator_gguf.py`) injects:

- The video title for franchise and character homophone disambiguation.
- The active glossary (global entries plus job-specific overrides).
- Speaker-perspective rules so classical first-person references (`为师`, `属下`, `末将`, `臣`, `本座`, `人家`) stay first-person instead of flipping to second-person vocatives.

Before export, `smooth_subtitle_timings()` (`backend/app/pipeline/stages/subtitle.py`) extends overly brief cues toward a natural reading pace (~17 characters per second, 1.1 s minimum for dialogue, 0.85 s for short interjections) with lead-in, linger, and anti-flicker gap bridging without overlapping adjacent cues.

## Native-resolution hardsub rendering

`HardsubRenderStage` (`backend/app/pipeline/stages/hardsub.py`) always reads the original downloaded or uploaded file from `input/` (never the 720p web preview proxy).

- `ffprobe` reads the exact source width and height, which sets `PlayResX` and `PlayResY` in `exports/final.ass`.
- Default `.ass` styling scales from 1080p baselines (`Arial` bold `FontSize=54`, `Outline=2.5`, `Shadow=1.0`, `MarginV=12%` of video height or `130 px` at 1080p) so subtitles sit above letterbox bars and mobile player controls. Both font size and vertical offset percentage (`margin_v_pct`) can be adjusted in the Burn modal.
- FFmpeg encodes with `libx264 -crf 18 -preset medium -pix_fmt yuv420p` and copies MP4-compatible audio streams untouched (`-c:a copy`, falling back to `aac -b:a 192k` for Opus or FLAC audio).
- Downloads use RFC 5987 UTF-8 `Content-Disposition` headers with HTTP Range (`206 Partial Content`) support so non-ASCII filenames download and seek cleanly.

## REST and WebSocket API

Base URL defaults to `http://127.0.0.1:8000`.

### System and telemetry

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/system/status` | GPU, RAM, disk, model state, and worker status |
| `POST` | `/api/system/worker/start` | Start background GPU worker |
| `POST` | `/api/system/worker/stop` | Stop background GPU worker |
| `GET` | `/api/models` | Registered ASR/aligner models and discovered local GGUF files |
| `GET` | `/api/dashboard` | Combined stats, hardware snapshot, model state, and worker status |
| `WS` | `/ws/events` | Real-time telemetry and hardsub render progress stream |

### Jobs and media

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/jobs/upload` | Upload one or more local video files and queue jobs |
| `POST` | `/api/jobs/probe-url` | Fetch Bilibili metadata via `yt-dlp` without downloading |
| `POST` | `/api/jobs/from-url` | Queue a Bilibili URL download and translation job |
| `GET` | `/api/jobs` | List all jobs ordered by creation time |
| `GET` | `/api/jobs/{job_id}` | Fetch single job metadata and stage list |
| `POST` | `/api/jobs/{job_id}/cancel` | Cancel running or queued job and release GPU processes |
| `POST` | `/api/jobs/{job_id}/retry` | Retry a failed, cancelled, or completed job |
| `DELETE` | `/api/jobs/{job_id}` | Delete job record and local artifacts |
| `GET` | `/api/jobs/{job_id}/logs` | Fetch job log entries |
| `GET` | `/api/jobs/{job_id}/media` | Stream browser-compatible preview video (Range supported) |
| `GET` | `/api/jobs/{job_id}/audio` | Stream extracted 16 kHz WAV audio |
| `GET` | `/api/jobs/{job_id}/output-video` | Stream or download burned hardsub `.mp4` |

### Subtitles, review, and glossary

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/jobs/{job_id}/transcript` | Fetch immutable raw ASR output and working subtitles |
| `GET` | `/api/jobs/{job_id}/segments` | Fetch editable HITL segments and video dimensions |
| `PUT` | `/api/jobs/{job_id}/subtitles` | Save edited segments and regenerate subtitle files |
| `POST` | `/api/jobs/{job_id}/segments/smooth-timing` | Apply reading-pace timing smoothing to all segments |
| `POST` | `/api/jobs/{job_id}/segments/{seq_index}/audio-feedback` | Record `clean_audio` or `bgm_leak` feedback for Laya Learner |
| `GET` | `/api/jobs/{job_id}/subtitles/raw` | Export current working track as raw `.srt` text |
| `PUT` | `/api/jobs/{job_id}/subtitles/raw` | Strictly parse and sync edited raw `.srt` text back to SQLite |
| `POST` | `/api/jobs/{job_id}/export-subtitles` | Regenerate `.srt`, `.vtt`, `.ass`, and `.txt` export files |
| `POST` | `/api/jobs/{job_id}/approve` | Approve review and trigger hardsub rendering (or subtitle-only completion) |
| `GET` | `/api/jobs/{job_id}/export/{fmt}` | Download exported subtitle (`srt_id`, `srt_zh`, `srt_bilingual`, `vtt_id`, `ass_final`) |
| `GET` | `/api/glossary` | List global glossary entries |
| `POST` | `/api/glossary` | Add glossary entry (`source_zh`, `target_id`, `category`, `notes`, `job_id`) |
| `PUT` | `/api/glossary/{entry_id}` | Update an existing glossary entry |
| `DELETE` | `/api/glossary/{entry_id}` | Delete a glossary entry |
