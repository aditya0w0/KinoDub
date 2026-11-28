# Architecture and API Reference

This document describes how KinoDub manages single-GPU VRAM, separates vocals from background audio, tracks drama speakers and emotion, synthesizes multi-speaker dubbing, removes watermarks and burned-in subtitles, and serves its HTTP and WebSocket API.

## Sequential GPU lifecycle and process isolation

```mermaid
flowchart LR
    Q["Queued Job Stage"] --> M["ModelManager + NVML Check"]
    M -->|"Free VRAM >= Model + 2048 MiB"| P["Spawn Isolated Child Process"]
    P --> R["Run GPU Stage & Save Checkpoint"]
    R --> X["Child Process Exits"]
    X --> C["OS & CUDA Driver Reclaim 100% VRAM"]
    C --> N["Next Pipeline Stage"]
```

A 12 GB consumer GPU cannot keep an ASR model, vocal separator, speaker diarizer, forced aligner, 28B MoE translator, TTS model, and VSR inpainter resident at once. KinoDub enforces single-model residency in two layers:

1. `ModelManager` (`backend/app/core/model_manager.py`) checks free VRAM through NVML before loading weights and requires `VRAM_SAFETY_MARGIN_MB` (default `2048 MiB`) of headroom above the estimated footprint.
2. When `isolate_gpu_stages=True` (enabled in the live queue worker), `PipelineOrchestrator` spawns a clean child Python process (`app.pipeline.stage_runner`) for each heavy GPU stage (`source_separation`, `asr`, `diarization`, `alignment`, `translation`, `dubbing`). When the child exits, the OS and CUDA driver reclaim 100% of VRAM and prevent PyTorch caching-allocator fragmentation across long runs.
3. On stage completion or cancellation, `_kill_process_tree()` terminates subprocess trees recursively with `psutil` so external `llama-server.exe` or FFmpeg processes stop immediately.
4. Every stage writes checkpoint artifacts to `storage/jobs/<job_id>/stages/`. Retrying a failed job skips completed stages whose output files still exist on disk.

## Dynamic vocal separation and vocal-free dubbing bed

```mermaid
flowchart TD
    S["Input Audio + VAD Segments"] --> T["TIGER-DnR Stem Split"]
    T --> CPU["CPU Acoustic Triage (RMS Ratio & Clean-Speech Prob)"]
    CPU -->|"Clean Dialogue"| O["Keep Original Audio for ASR"]
    CPU -->|"Ambiguous"| L["Laya Multilingual Binary Router"]
    CPU -->|"Heavy BGM Bleed"| B["BS-RoFormer Vocal Isolation"]
    L -->|"Route to Clean"| O
    L -->|"Route to Isolate"| B
    B --> BED["44.1 kHz Vocal-Free BGM + SFX Bed"]
    BED --> MIX["Auto-Ducking Mix with Qwen3-TTS Dialogue"]
```

Running heavy vocal separation on every segment degrades clean speech and slows processing. In `dynamic_cascade` mode (`backend/app/pipeline/stages/source_separation.py`), KinoDub separates audio in three steps:

1. Acoustic triage on CPU: `TIGER-DnR` splits dialogue, music, and SFX stems. A CPU analyzer scores each VAD segment for music-to-dialogue RMS ratio, clean-speech probability (`vad_clean_speech_prob`), spectral flatness, and spectral centroid. Clean lines stay on original audio; noisy lines escalate to `BS-RoFormer`.
2. Multilingual routing: ambiguous segments go to `LayaDecisionAdapter` (`backend/app/adapters/decision_laya.py`), which runs binary routing (`A`/`B`) with abstain gating. Segments with `vad_clean_speech_prob >= 0.50` are never hard-dropped. If the RoFormer transcript matches original audio (`similarity >= 0.80`), the bleed flag clears automatically.
3. Human feedback loop: clicking `Confirm Clean` or `Drop BGM` in the web editor calls `POST /api/jobs/{job_id}/segments/{seq_index}/audio-feedback`, saving labeled examples to `data/laya_multilingual_learner/hitl_audio_feedback.jsonl` and updating a background learner thread.

When dubbing is enabled with `dubbing_vocal_free_bed=true` (enabled in the `Studio` and `Balance` presets), `BS-RoFormer` also produces a 44.1 kHz vocal-free instrumental stem (`roformer_instrumental_44k`). For long episodes, the separator processes audio in 10-minute RF64 chunks to avoid memory spikes. Mixing dubbed dialogue over this stem removes original Chinese speech bleed while preserving background music and sound effects.

## ASR guards, singing gate, and hotword scoping

- `ASRStage` (`backend/app/pipeline/stages/asr.py`) scopes Qwen3-ASR hotwords to job-specific glossary terms plus global terms found in the video title (capped at 20 terms), while sending the full global glossary to the translator.
- `Qwen3ASRAdapter` (`backend/app/adapters/asr_qwen3.py`) runs `_is_hotword_echo()` on every chunk and discards outputs that repeat the injected hotword string on silent or noisy blips.
- `singing_gate.py` filters background theme songs when `keep_lyrics=false` so opening and ending songs do not pollute dialogue subtitles.

## Diarization, character registry, and emotion analysis

1. `DiarizationStage` (`backend/app/pipeline/stages/diarization.py`) labels speaker turns with `diarization_nemotron.py` and extracts speaker embeddings with `speaker_campp.py` (`CAM++`).
2. `CharacterRegistry` (`backend/app/pipeline/character_registry.py`) matches episode speakers against saved characters in SQLite (`characters`, `character_references`, `episode_speakers`) so recurring drama characters keep the same voice profile across episodes.
3. `emotion_analyzer.py` combines Chinese drama lexicon cues with acoustic pitch, energy, and pause features to label each line across 12 emotions and 9 delivery styles for expressive TTS acting.

## Drama translation and subtitle pacing

`TranslationStage` (`backend/app/pipeline/stages/translation.py`) translates from the immutable Chinese transcript (`stages/asr_raw.json` or `stages/aligned.json`) in batches with a sliding context window (`translation_context_window`, default `4`) and checkpoints progress to `stages/translation_partial.json` after every batch.

`GGUFTranslatorAdapter` (`backend/app/adapters/translator_gguf.py`) injects the video title, active glossary, and classical Chinese first-person perspective rules (`为师`, `属下`, `末将`, `臣`, `本座`, `人家`) so self-references do not flip into second-person vocatives. When dubbing is active and `dubbing_auto_shorten=true`, lines that exceed their acoustic time budget are shortened with `shorten_for_dubbing()`.

Before export, `smooth_subtitle_timings()` (`backend/app/pipeline/stages/subtitle.py`) adjusts brief cues toward a comfortable reading pace (~17 characters per second, 1.1 s minimum for dialogue, 0.85 s for short interjections) with anti-flicker gap bridging and zero overlap.

## Multi-speaker dubbing and live remixing

`DubbingStage` (`backend/app/pipeline/stages/dubbing.py`) supports pluggable local TTS engines:

- `qwen3-tts-1.7b-custom` (`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, default for expressive emotion acting)
- `qwen3-tts-1.7b` (voice cloning)
- `qwen3-tts-0.6b` (faster lower-VRAM model used by the `Low` preset)
- `cosyvoice3-0.5b`
- `chatterbox-multilingual`

To keep consecutive lines from colliding, the scheduler computes each turn's `available_span_ms` and `hard_end_ms` across both same-speaker and non-overlapping chronological cross-speaker turns. Time stretching caps at `DEFAULT_MAX_STRETCH_RATIO = 1.38` for normal pacing and `DEFAULT_OVERFLOW_HARD_CAP = 1.65` before truncation.

`mix_dubbed_soundtrack()` combines the synthesized dialogue stem with the vocal-free BGM and SFX bed using configurable `dialogue_gain_db`, `bgm_gain_db`, and `ducking_db`. Calling `POST /api/jobs/{job_id}/dubbing/remix` re-mixes the saved dialogue stem immediately without re-running TTS.

## VSR watermark removal and native-resolution hardsubs

When `remove_watermark` or `remove_hardsubs` is enabled, `vsr_watermark.py` cleans frames before final encoding:

- Watermark detection checks signed Sobel edge-direction coherence and temporal luminance variance (`luma_std`) to avoid false-positive masks on short clips.
- Bottom-left corner badges (including square channel icons) are unified up to 30% width with upward icon padding.
- Dynamic Chinese hardsubs are scanned across the full lower band (`h & ~1`) with `dil_k=27` and `dark_k=13` for tall 4K overlays, cached per reused frame, and padded with replicated edge pixels so white border text never reflects into masked regions.
- Inference micro-batches frames (`_run_model_chunked`) to stay inside 12 GB VRAM while draining FFmpeg `stderr` on a background daemon thread so pipe buffers never deadlock.

`HardsubRenderStage` (`backend/app/pipeline/stages/hardsub.py`) reads the original full-resolution input file, sets `.ass` `PlayResX` and `PlayResY` from `ffprobe`, encodes with `libx264 -crf 18 -preset medium -pix_fmt yuv420p`, and muxes audio according to `dubbing_audio_mode` (`dual`, `replace`, or `export_only`).

## REST and WebSocket API

Base URL defaults to `http://127.0.0.1:8000`.

### System, telemetry, and mobile OTA

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/system/status` | GPU, RAM, disk, active model, and worker state |
| `POST` | `/api/system/worker/start` | Start background GPU worker |
| `POST` | `/api/system/worker/stop` | Stop background GPU worker |
| `GET` | `/api/models` | Registered ASR, aligner, TTS, and local GGUF models |
| `GET` | `/api/dashboard` | Combined stats, hardware snapshot, model state, and worker status |
| `GET` | `/api/mobile/version` | Latest Android release version, build number, size, SHA-256, and changelog |
| `GET` | `/api/mobile/apk` | Download the latest Android release APK for in-app OTA install |
| `WS` | `/ws/events` | Real-time telemetry and hardsub render progress stream |

### Jobs and media

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/jobs/upload` | Upload local video files (multipart `files` + `config_json`) |
| `POST` | `/api/jobs/probe-url` | Fetch Bilibili metadata via `yt-dlp` without downloading |
| `POST` | `/api/jobs/from-url` | Queue a Bilibili URL job |
| `POST` | `/api/jobs/from-urls-batch` | Queue multiple Bilibili URLs hands-free |
| `GET` | `/api/jobs` | List jobs ordered by creation time |
| `GET` | `/api/jobs/{job_id}` | Fetch single job metadata, config, and stage list |
| `POST` | `/api/jobs/{job_id}/cancel` | Cancel job and terminate active GPU/FFmpeg child processes |
| `POST` | `/api/jobs/{job_id}/retry` | Retry a failed, cancelled, or completed job |
| `DELETE` | `/api/jobs/{job_id}` | Delete job record and local artifacts |
| `GET` | `/api/jobs/{job_id}/logs` | Fetch job log entries |
| `GET` | `/api/jobs/{job_id}/thumbnail` | Generate and cache a 320 px JPEG thumbnail |
| `GET` | `/api/jobs/{job_id}/media` | Stream H.264 preview video (HTTP Range supported) |
| `GET` | `/api/jobs/{job_id}/audio` | Stream extracted 16 kHz WAV audio |
| `GET` | `/api/jobs/{job_id}/output-video` | Stream or download final rendered `.mp4` |

### Subtitles, review, diarization, cast, and dubbing

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/jobs/{job_id}/transcript` | Fetch raw ASR output and working subtitles |
| `GET` | `/api/jobs/{job_id}/segments` | Fetch editable subtitle segments and video dimensions |
| `PATCH` | `/api/jobs/{job_id}/segments` | Update individual subtitle segments |
| `PUT` | `/api/jobs/{job_id}/subtitles` | Save full segment list and regenerate subtitle files |
| `POST` | `/api/jobs/{job_id}/segments/smooth-timing` | Apply reading-pace timing smoothing |
| `POST` | `/api/jobs/{job_id}/segments/{seq_index}/audio-feedback` | Record `clean_audio` or `bgm_leak` feedback for Laya |
| `GET` | `/api/jobs/{job_id}/subtitles/raw` | Export working track as raw `.srt` text |
| `PUT` | `/api/jobs/{job_id}/subtitles/raw` | Parse and save edited raw `.srt` back to SQLite |
| `POST` | `/api/jobs/{job_id}/approve` | Approve review (or re-render completed job) with updated subtitle, VSR, and dubbing settings |
| `GET` | `/api/jobs/{job_id}/export/{fmt}` | Download exported asset (`srt_id`, `srt_zh`, `srt_bilingual`, `vtt_id`, `ass_final`, `hardsub_mp4`, `dubbing_mix`) |
| `GET` | `/api/jobs/{job_id}/diarization` | Fetch episode speakers, turns, and registered Cast characters |
| `POST` | `/api/jobs/{job_id}/speakers/assign` | Bind an episode speaker to an existing or newly created character |
| `POST` | `/api/jobs/{job_id}/dubbing/remix` | Remix dubbed dialogue and BGM/SFX gain and ducking live |
| `GET` | `/api/characters` | List saved Cast characters and reference counts |
| `POST` | `/api/characters` | Create a Cast character |
| `PATCH` | `/api/characters/{character_id}` | Update character name, speaking style, and notes |
| `DELETE` | `/api/characters/{character_id}` | Delete character and its voice reference files |
| `GET` | `/api/glossary` | List glossary entries (`POST`, `PUT`, `DELETE` supported) |
| `GET` | `/api/publish/accounts` | List configured publishing accounts |
| `POST` | `/api/jobs/{job_id}/publish` | Publish finished video to selected accounts |
