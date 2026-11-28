# KinoDub

KinoDub is a local video translation, subtitling, and voice dubbing studio built for Chinese dramas, donghua, and Bilibili clips on a single consumer NVIDIA GPU. It transcribes spoken Mandarin, identifies speakers and dialogue emotion, translates lines into English or Indonesian with a local GGUF model, synthesizes dubbed speech over a vocal-free BGM and SFX bed, removes watermarks and burned-in Chinese subtitles, and renders full-resolution output.

We built and tested KinoDub on Windows 11 with an RTX 4070 (12 GB VRAM) and 32 GB RAM.

## Screenshots

### Web studio

![KinoDub Web Studio Jobs workspace](docs/screenshots/web-studio-jobs.png)

### Flutter mobile companion app

| Studio | Editor | Account |
| :---: | :---: | :---: |
| <img src="docs/screenshots/mobile-studio.png" width="240" alt="KinoDub mobile Studio screen" /> | <img src="docs/screenshots/mobile-editor.png" width="240" alt="KinoDub mobile Editor screen" /> | <img src="docs/screenshots/mobile-account.png" width="240" alt="KinoDub mobile Account screen" /> |

## System and pipeline flowchart

```mermaid
flowchart TD
    A["Local Video or Bilibili URL"] --> B["Web Studio or Flutter Mobile App"]
    B -->|"REST / WebSocket / Tailscale"| C["FastAPI Server + SQLite Queue"]
    C --> D["Single-GPU Worker (Isolated Child Processes)"]
    D --> E["Ingest, 16 kHz WAV & Silero VAD"]
    E --> F["Dynamic Separation: TIGER-DnR -> Laya -> BS-RoFormer"]
    F --> G["Qwen3-ASR-1.7B + Fun-ASR Verification"]
    G --> H["NeMo Diarization + CAM++ Character Registry"]
    H --> I["Hybrid Emotion Analyzer + Local GGUF Translation"]
    I --> J{"Human Review?"}
    J -->|"Yes"| K["Subtitle & Dubbing Editor (Live Preview)"]
    K --> L["Qwen3-TTS Dubbing + Vocal-Free BGM Mix"]
    J -->|"Hands-Free"| L
    L --> M["VSR Watermark & Hardsub Removal + FFmpeg x264"]
    M --> N["Full-Res MP4, Subtitles & Social Publish"]
```

## What KinoDub includes

- A FastAPI backend and single-GPU queue worker (`backend/`) that isolate heavy GPU stages into fresh worker processes so CUDA memory returns to the OS between stages.
- A React and TypeScript web studio (`frontend/`) for uploading files, queueing Bilibili links, editing timed subtitles, managing glossaries and character voice profiles, and publishing finished clips.
- A Flutter Android companion app (`mobile/`) built around three tabs (`Studio`, `Editor`, `Account`) with quality presets, local video upload, Bilibili share-sheet queueing, live subtitle and dubbing preview, and in-app OTA APK updates served directly from the PC.

## Pipeline overview

KinoDub runs one GPU stage at a time through `PipelineOrchestrator` and `ModelManager`. When `REQUIRE_CUDA=true` (the default), missing CUDA or insufficient VRAM stops the stage with an explicit error instead of falling back to CPU.

A full job runs through these stages:

1. Ingest one or more local video files (`POST /api/jobs/upload`) or download Bilibili links (`bilibili.com`, `b23.tv`, `bilibili.tv`, `bili2233.cn`) with `yt-dlp`.
2. Extract an immutable 16 kHz mono WAV (`audio/original_16k.wav`) and create a browser-playable H.264 preview when the source uses AV1 or HEVC.
3. Run optional audio preprocessing and Silero VAD (`150 ms` minimum speech, `80 ms` speech padding) so short interjections survive segmentation.
4. Separate dialogue from background music and sound effects using a dynamic cascade: TIGER-DnR runs first, a CPU acoustic analyzer scores BGM bleed, `laya-multilingual` routes ambiguous segments, and BS-RoFormer runs on segments that need deeper vocal isolation (and builds a 44.1 kHz vocal-free instrumental bed when dubbing is enabled).
5. Transcribe Mandarin with `Qwen3-ASR-1.7B`, filter singing and hotword echo, and verify uncertain lines with `Fun-ASR-Nano`. Raw transcripts stay intact in `stages/asr_raw.json`.
6. Diarize speakers with NeMo diarization, match speaker embeddings against the persistent Character Registry (`CAM++`), and optionally run forced word alignment with `Qwen3-ForcedAligner-0.6B`.
7. Score dialogue emotion and delivery cues with the hybrid emotion analyzer, then translate into English or Indonesian using a local GGUF language model (`llama-server`, Ollama, `llama-cpp-python`, or PyTorch CUDA) with a sliding context window, video title context, and persistent glossary.
8. Pause for human review if requested, smooth subtitle reading pace, and export `.srt`, `.vtt`, `.ass`, and `.txt` files.
9. Synthesize multi-speaker dubbing with `Qwen3-TTS-12Hz-1.7B-CustomVoice` (default), `Qwen3-TTS-1.7B`, `Qwen3-TTS-0.6B`, `CosyVoice 3`, or `Chatterbox`, schedule non-overlapping dialogue turns, shorten lines that run long, and mix dialogue over the vocal-free BGM and SFX bed with auto-ducking.
10. Erase corner watermarks and burned-in Chinese hardsubs with VSR inpainting if enabled, then burn styled `.ass` subtitles and mux the dubbed track (`dual`, `replace`, or `export_only`) onto the original full-resolution video with FFmpeg `libx264` (CRF 18).

For GPU lifecycle internals, audio separation logic, VSR details, and the full REST and WebSocket API table, read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). For the Flutter app, preset mappings, and OTA setup, read [docs/MOBILE_APP.md](docs/MOBILE_APP.md).

## Quality presets

The mobile app exposes three presets (`Studio`, `Balance`, `Low`) that bind low-level ASR, separation, TTS, precision, and mix parameters together so you do not have to tune individual flags on every upload. Power users can override individual parameters in Settings.

| Preset | TTS engine | Vocal-free BGM bed | Secondary ASR & Laya | Alignment & cleanup | Download quality |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Studio` | `qwen3-tts-1.7b-custom` | On (`dynamic_cascade`) | On | On | `best` |
| `Balance` (default) | `qwen3-tts-1.7b-custom` | On (`dynamic_cascade`) | On | Off | `1080` |
| `Low` | `qwen3-tts-0.6b` | Off (`tiger_only`) | Off | Off | `720` |

## Prerequisites

- Windows 10 or 11 (PowerShell) or Linux
- NVIDIA GPU with CUDA drivers (tested on 12 GB VRAM)
- Python 3.12 (64-bit)
- Node.js 20+
- FFmpeg and FFprobe (on Windows: `winget install Gyan.FFmpeg`)
- A local GGUF runtime: `llama-server` from `llama.cpp` or Ollama (`winget install Ollama.Ollama`)
- Flutter SDK (only needed if you build or modify the Android companion app)

## Setup

### 1. Clone and configure environment

```powershell
git clone https://github.com/aditya0w0/KinoDub.git
cd KinoDub
copy .env.example .env
```

Edit `.env` to set your model cache directory (`MODELS_DIR`) and GGUF translation model (`DEFAULT_GGUF_MODEL` or `GGUF_MODELS_DIR`). Keep model weights outside the repository folder.

### 2. Backend virtual environment

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 torchaudio --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you enable `BS-RoFormer` and `laya-multilingual`, install `audio-separator`, `onnxruntime-gpu`, `audioread`, and `laya` with `--no-deps` so `torch`, `scipy`, and `transformers` stay on their tested versions.

### 3. Frontend dependencies

```powershell
cd frontend
npm install
```

### 4. Local translation backend

KinoDub supports four GGUF backends via `GGUF_BACKEND=auto`:

- `llama_server` starts `llama-server.exe` on demand with configurable context (`GGUF_N_CTX=8192`) and KV cache quantization, then terminates the server process tree after translation to free VRAM.
- `ollama` detects local Ollama models (such as `ollama pull qwen3:8b`) and sends `keep_alive: 0` on unload.
- `llama_cpp` and `transformers_gguf` act as fallback in-process CUDA loaders for `.gguf` files.

## Running KinoDub

On Windows, run `Start-Pipe.bat` or the combined PowerShell launcher:

```powershell
.\scripts\start_all.ps1
```

The script clears any stale process on port `8000`, starts FastAPI with the auto-managed GPU worker (`http://127.0.0.1:8000`), and launches Vite on `0.0.0.0:5173` (reachable locally and over LAN or Tailscale).

To start each service on its own:

```powershell
.\scripts\start_backend.ps1
.\scripts\start_worker.ps1
.\scripts\start_frontend.ps1
```

## Testing

Backend test suite:

```powershell
cd backend
.\.venv\Scripts\pytest.exe -q
```

Frontend typecheck and production build:

```powershell
cd frontend
npx tsc --noEmit
npm run build
```

Mobile analyzer and unit tests:

```powershell
cd mobile
flutter analyze --no-fatal-infos
flutter test
```

## Project layout

```text
KinoDub/
  backend/
    app/
      adapters/       # ASR, vocal separation, diarization, emotion, GGUF translator, TTS, VSR, publishers
      core/           # ModelManager, NVML hardware telemetry, SQLite database, job paths
      pipeline/       # Orchestrator, CharacterRegistry, and stage modules (download through hardsub)
      main.py         # FastAPI REST + WebSocket server and mobile OTA endpoints
      worker.py       # Single-GPU queue worker
    tests/            # Pytest suite covering ASR, diarization, cast, emotion, translation, TTS, dubbing, VSR, OTA
  frontend/
    src/
      components/     # SegmentRow, SystemDrawer, MassUploadSheet, PublishSheet
      pages/          # JobsPage, TranscriptEditorPage, CharactersPage, GlossaryPage
      App.tsx         # Web studio shell and theme switcher
      api.ts          # REST client and timestamp helpers
  mobile/
    lib/
      core/           # Apple HIG iOS 18 color tokens, typography, reusable widgets
      models/         # Job, subtitle, speaker, cast, OTA, and preset preference models
      screens/        # Onboarding, Studio, Editor (HitlReviewScreen), Account, Cast, Settings, JobDetail
      services/       # API client, Bilibili share parser, Android share intent, social analytics repository
      widgets/        # VideoJobCard, JobSettingsSheet, SocialDetailSheet
    test/             # Flutter unit tests
  docs/
    ARCHITECTURE.md   # GPU lifecycle, audio triage, dubbing, VSR, and REST/WebSocket API reference
    MOBILE_APP.md     # Flutter companion app guide, preset table, and OTA build flow
  scripts/            # PowerShell launchers and local evaluation scripts
```
