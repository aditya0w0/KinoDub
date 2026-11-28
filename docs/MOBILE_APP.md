# KinoDub Mobile Companion App

The Flutter app in `mobile/` controls your KinoDub PC server over local Wi-Fi or Tailscale HTTPS. It lets you upload local videos, share Bilibili links straight from the Android share sheet, switch presets, edit subtitles against live video playback, adjust dubbing mixes, and install new builds over the air from your PC.

## Mobile screenshots

| Studio (Light) | Editor (Dark) | Account (Light) |
| :---: | :---: | :---: |
| <img src="screenshots/mobile-studio.png" width="240" alt="Studio tab" /> | <img src="screenshots/mobile-editor.png" width="240" alt="Editor tab" /> | <img src="screenshots/mobile-account.png" width="240" alt="Account tab" /> |

## Mobile-to-PC and OTA flow

```mermaid
flowchart LR
    PH["Android Phone (KinoDub App)"] -->|"Local Upload / Bilibili Share + Preset"| API["PC FastAPI Server (Tailscale HTTPS)"]
    API --> GPU["Single-GPU Worker"]
    GPU -->|"Thumbnails, H.264 Stream, Segments"| ED["Mobile Editor (50 ms Sync & Remix)"]
    ED -->|"PATCH Segments / Dubbing Remix / Approve"| API
    PC["flutter build apk --release"] -->|"GET /api/mobile/version & /apk"| PH
```

## App structure

The app opens with a 4-step welcome intro on first launch (stored under `has_seen_onboarding` in `SharedPreferences` and replayable from Account). After onboarding, navigation stays inside three bottom tabs:

1. **Studio** shows the live PC GPU status pill (`GPU Ready`, `GPU Busy`, `Paused`, `Offline`), the unified project input card (pick local video files via `file_picker` or paste a Bilibili URL / BV link, plus Batch Queue), a clipboard auto-detect bar, the active processing hero card, queue filters (`All`, `Active`, `Review`, `Done`), and video project cards with thumbnails, duration pills, mode and preset badges, `Setting`, and `Edit Video`.
2. **Editor** streams the finished or preview video with a synchronized live subtitle overlay (`Yellow Box`, `Apple Clean`, or `Bold Pop` plus a `Preview ZH` switch), a 50 ms monotonic timestamp ticker with seek-settle protection, a scrollable `SUB` cue track, a `DUB` waveform strip, inline subtitle editing, Cast voice assignment, live `/dubbing/remix` sliders, a slide-up 4-phase timeline and logs sheet, and the `Approve` / `Export` render trigger.
3. **Account** shows connected social platforms (`Facebook Page`, `YouTube`, `TikTok`) with a 7-day views bar chart and top auto-subbed videos (backed by `SocialAnalyticsRepository` and `MockSocialAnalyticsRepository` until live platform insights endpoints are connected). Its bottom section houses the **Voice Cast Registry**, **App Update (OTA from PC)**, **PC Server & Workflow Settings**, a **Dark Mode** toggle, and **Replay Welcome Intro**.

## Preset parameter bindings

`PipePreferences` (`mobile/lib/models/pipe_preferences.dart`) binds all low-level backend parameters to three presets so the daily UI stays simple. You can enable manual overrides inside **Account -> PC Server & Workflow Settings -> Advanced Preset Overrides**.

| Parameter | `Studio` | `Balance` (default) | `Low` |
| :--- | :--- | :--- | :--- |
| `tts_model` | `qwen3-tts-1.7b-custom` | `qwen3-tts-1.7b-custom` | `qwen3-tts-0.6b` |
| `separation_strategy` | `dynamic_cascade` | `dynamic_cascade` | `tiger_only` |
| `dubbing_vocal_free_bed` | `true` | `true` | `false` |
| `enable_secondary_asr` | `true` | `true` | `false` |
| `enable_laya_triage` | `true` | `true` | `false` |
| `enable_alignment` | `true` | `false` | `false` |
| `enable_audio_preprocessing` | `true` | `false` | `false` |
| `precision` | `bfloat16` | `bfloat16` | `float16` |
| `context_window` | `6` | `4` | `2` |
| `download_quality` | `best` | `1080` | `720` |
| `dubbing_mix` (`dialogue` / `bgm` / `ducking` dB) | `+1.5 / 0.0 / -6.0` | `0.0 / +2.0 / -4.0` | `0.0 / +1.0 / -2.0` |

## Building and serving OTA updates from PC

The PC backend reads `mobile/pubspec.yaml` (`version: X.Y.Z+BUILD`), `mobile/CHANGELOG_MOBILE.txt`, and the newest APK found at either `storage/mobile/pipe-latest.apk` or `mobile/build/app/outputs/flutter-apk/app-release.apk`.

To publish a new build to your phone:

1. Increment `version` and build number in `mobile/pubspec.yaml` (for example `2.2.0+4`).
2. Update `mobile/CHANGELOG_MOBILE.txt` with plain-text release notes.
3. Run tests and build the release APK:

```powershell
cd mobile
flutter analyze --no-fatal-infos
flutter test
flutter build apk --release
```

4. Open the app on your phone and tap **Update Now** on the banner or go to **Account -> App Update (OTA from PC) -> Check Update -> Update Now**.

## Connecting over Tailscale or LAN

Open **Account -> PC Server & Workflow Settings -> PC SERVER**, pick a preset address (Tailscale HTTPS, Tailscale IP, or local Wi-Fi), and tap **Save and test connection**. The test verifies `/api/dashboard` latency and prints the detected PC GPU name.
