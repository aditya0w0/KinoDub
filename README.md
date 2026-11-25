# Pipe

Pipe is a local video translation and subtitling studio built for Chinese video content (short dramas, donghua, Bilibili clips) running on a single consumer NVIDIA GPU. It transcribes spoken Mandarin, translates dialogue into English or Indonesian using a local GGUF language model, lets you review and time subtitles against the video, and burns styled `.ass` subtitles back into the original full-resolution video.

It was built and tested on a Windows 11 machine with an RTX 4070 (12 GB VRAM) and 32 GB RAM.

## How the pipeline works

Pipe runs one GPU model at a time through a sequential queue (`ModelManager`). After each stage completes, the worker releases model references, clears CUDA caches, and checks recovered VRAM before loading the next stage. When `REQUIRE_CUDA=true` (the default), missing CUDA or insufficient VRAM raises an explicit error instead of silently falling back to CPU.

A typical job runs through these stages:

1. Ingest a local video file or download from a Bilibili URL (`bilibili.com`, `b23.tv`, `bilibili.tv`) via `yt-dlp` using the highest available stream.
2. Extract an immutable 16 kHz mono WAV (`audio/original_16k.wav`) and generate a browser-compatible H.264 preview when the source codec (such as AV1 or HEVC) does not decode cleanly in the browser.
3. Segment speech with Silero VAD tuned to keep short interjections (`150 ms` minimum speech, `80 ms` speech padding).
4. Optional vocal separation for music-heavy clips using a dynamic cascade: TIGER-DnR runs first, a CPU acoustic analyzer scores each VAD segment for BGM bleed, `laya-multilingual` routes ambiguous segments, and BS-RoFormer runs only on segments that actually need vocal cleanup.
5. Transcribe with `Qwen3-ASR-1.7B` (primary) and verify uncertain or disagreeing segments with `Fun-ASR-Nano` (secondary). Original audio and raw Chinese transcripts (`stages/asr_raw.json`) remain untouched.
6. Optional forced alignment with `Qwen3-ForcedAligner-0.6B` to tighten word-level boundaries.
7. Translate into English or Indonesian with a local GGUF LLM (`llama-server`, Ollama, `llama-cpp-python`, or PyTorch CUDA) using a sliding dialogue context window, the video title for franchise context, and a persistent glossary.
8. Pause for review in the web editor (optional, enabled by default), smooth subtitle pacing, and export `.srt`, `.vtt`, `.ass`, or a burned hardsub `.mp4` encoded from the original full-resolution source via FFmpeg `libx264` (CRF 18, preset medium).

For details on VRAM lifecycle, audio triage, and API endpoints, read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Web interface

The frontend is organized into three workspaces with working dark and light themes:

- **Jobs** combines the upload / Bilibili URL composer with the live job queue, stage timings, and real-time logs.
- **Editor** pairs the video player and live safe-zone subtitle overlay with line-by-line editing, timestamp nudging, split/merge, raw `.srt` editing, subtitle pacing smoothing, Laya audio feedback buttons (`Confirm Clean` / `Drop BGM`), and the hardsub export modal (with Safe Zone 12% and Bottom Edge 4% vertical offset presets).
- **Glossary** manages global and job-specific Chinese-to-target term mappings with search and category filtering.
- **System drawer** opens from the top-right status button to show live GPU VRAM, RAM, disk space, loaded models, and the worker Start/Stop control without cluttering the workspace.

## Prerequisites

- Windows 10/11 (PowerShell) or Linux
- NVIDIA GPU with CUDA drivers
- Python 3.12 (64-bit)
- Node.js 20+
- FFmpeg and FFprobe (on Windows: `winget install Gyan.FFmpeg`)
- A local GGUF runtime: `llama-server` from llama.cpp (recommended for MoE models on 12 GB VRAM) or Ollama (`winget install Ollama.Ollama`)

## Setup

### 1. Clone and configure environment

```powershell
git clone https://github.com/aditya0w0/Pipe.git
cd Pipe
copy .env.example .env
```

Edit `.env` to set your model cache location (`MODELS_DIR`) and GGUF translator path (`DEFAULT_GGUF_MODEL` or `GGUF_MODELS_DIR`). Keep model weights outside the repository directory.

### 2. Backend virtual environment

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you plan to use the dynamic BGM separation cascade (`BS-RoFormer` + `laya-multilingual`), install `audio-separator`, `onnxruntime-gpu`, `audioread`, and `laya` (`--no-deps` so `torch`, `scipy`, and `transformers` stay on pinned versions).

### 3. Frontend dependencies

```powershell
cd frontend
npm install
```

### 4. Local translation model

Pipe supports four GGUF backends via `GGUF_BACKEND=auto`:

- `llama_server`: launches `llama-server.exe` on demand with KV cache quantization (`GGUF_CACHE_TYPE_K=q4_0`, `GGUF_CACHE_TYPE_V=q4_0`, `GGUF_N_CTX=8192`) and shuts it down cleanly after translation to free all VRAM.
- `ollama`: detects locally pulled Ollama models (for example `ollama pull qwen3:8b`) and sends `keep_alive: 0` on unload.
- `llama_cpp` and `transformers_gguf`: fallback in-process CUDA loaders for `.gguf` files.

## Running Pipe

The quickest way on Windows is double-clicking `Start-Pipe.bat` or running the combined launcher:

```powershell
.\scripts\start_all.ps1
```

That script clears any stale process on port `8000`, starts the FastAPI server with the auto-managed GPU worker (`http://127.0.0.1:8000`), and launches the Vite frontend on `0.0.0.0:5173` (accessible locally at `http://127.0.0.1:5173` and over LAN or Tailscale).

To run services separately:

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

## Project structure

```text
Pipe/
  backend/
    app/
      adapters/       # Qwen3-ASR, Fun-ASR, TIGER-DnR, BS-RoFormer, Laya, GGUF translator
      core/           # ModelManager, hardware telemetry, SQLite database, job paths
      pipeline/       # Orchestrator and stage implementations (download through hardsub)
      main.py         # FastAPI REST + WebSocket server
      worker.py       # Single-GPU queue worker
    tests/            # Pytest suite covering API, pipeline stages, HITL, and hardsub flow
  frontend/
    src/
      components/     # SegmentRow, SystemDrawer
      pages/          # JobsPage, TranscriptEditorPage, GlossaryPage
      App.tsx         # Workspace shell, theme switcher, mobile bottom navigation
      api.ts          # REST client and timestamp helpers
  docs/
    ARCHITECTURE.md   # Pipeline internals, audio triage, and API reference
  scripts/            # PowerShell launchers for backend, worker, frontend, and combined stack
```
