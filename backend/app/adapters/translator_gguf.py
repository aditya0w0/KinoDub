"""
GGUF Local Translation Adapter optimized for Chinese Short Drama -> Indonesian.

Supports three clean GGUF execution backends under ModelManager's strict sequential VRAM lifecycle:
1. `llama_cpp`: In-process llama-cpp-python with CUDA GPU offload (n_gpu_layers=-1).
2. `ollama`: Officially code-signed Ollama GGUF runtime (ideal on Windows 11 with Smart App Control);
   explicitly sends `keep_alive: 0` on unload() to evict the model from GPU VRAM immediately.
3. `transformers_gguf`: Native PyTorch CUDA GGUF loader (`AutoModelForCausalLM.from_pretrained(..., gguf_file=...)`).

Strict policy: NEVER silently falls back to CPU when CUDA is required.
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from app.adapters.base import BaseTranslatorAdapter
from app.core.exceptions import CUDAUnavailableError, ModelLoadError, TranslationError
from app.core.model_manager import ModelSpec

logger = logging.getLogger(__name__)

LANGUAGE_NAMES: dict[str, str] = {
    "zh": "Chinese",
    "id": "Indonesian",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
}

STYLE_GUIDES_BY_LANG: dict[str, dict[str, str]] = {
    "id": {
        "natural_drama": (
            "Translate into natural, expressive Indonesian dialogue suitable for Chinese drama & entertainment videos. "
            "Preserve emotional tone (anger, sarcasm, pleading, crying, shock, humor). "
            "Keep pronouns natural (aku/kamu, Saya/Anda, or Tuan/Nona for boss/elder hierarchy). "
            "Preserve short emotional interjections naturally (e.g., 哼 -> Hmph, 啊 -> Ah, 哎 -> Hei/Aduh, 嗯 -> Hmm/Iya). "
            "Avoid robotic literal translations."
        ),
        "historical_drama": (
            "Translate into refined Indonesian suitable for Chinese historical/costume/xianxia drama. "
            "Use consistent royal/martial honorifics (Yang Mulia, Tuan Muda, Kakak Seperguruan, Hamba, Guru)."
        ),
        "casual_colloquial": (
            "Translate into very natural everyday conversational Indonesian dialogue for modern urban content."
        ),
        "faithful": (
            "Translate accurately and faithfully into clear, natural Indonesian while staying close to original wording."
        ),
    },
    "en": {
        "natural_drama": (
            "Write vivid, emotional, natural spoken English like a top anime/drama localization writer. "
            "Prioritize natural flow, feeling, and punchy subtitle rhythm over literal word-for-word translation — "
            "smooth out fragmented Chinese phrasing so it sounds like real dramatic dialogue "
            "(e.g., 指尖，熟悉的。 -> 'That touch... so familiar.', 像这样，末将怎敢？ -> 'How could I ever dare?', "
            "公主恕罪，属下并非有意。 -> 'Forgive me, Princess. I didn't mean to.'). "
            "Translate archaic self-pronouns (属下, 末将, 臣, 本王, 朕) as natural 'I / me / my', "
            "preserve emotional interjections (哼 -> Hmph, 啊 -> Ah, 嗯 -> Mm/Yeah), "
            "and romanize character names cleanly so no raw Chinese characters remain."
        ),
        "historical_drama": (
            "Localize into polished, natural English subtitles for Chinese historical, wuxia, and xianxia drama/donghua. "
            "Translate humble/royal self-pronouns (属下, 末将, 臣, 本王, 本宫, 朕) as natural singular 'I / me / my' "
            "(NEVER literal 'the last general' or 'this humble servant'). "
            "Keep titles and honorifics consistent (Your Majesty, Your Highness, Princess, General, Young Master, Senior Brother). "
            "Avoid em-dashes (—) and NEVER leave raw Chinese characters untranslated."
        ),
        "casual_colloquial": (
            "Localize into natural, modern everyday spoken English with punchy subtitle phrasing. "
            "Avoid stiff literal calques, avoid em-dashes (—), and NEVER leave untranslated Chinese characters."
        ),
        "faithful": (
            "Translate accurately into clear, natural English subtitles while staying close to the original Chinese meaning. "
            "Translate archaic self-pronouns (属下, 末将, 臣) as natural 'I / me', and NEVER leave raw Chinese characters untranslated."
        ),
    },
}

# Backwards-compatible alias
STYLE_GUIDES: dict[str, str] = STYLE_GUIDES_BY_LANG["id"]


def resolve_style_guide(style: str, target_lang: str) -> str:
    lang_key = target_lang.lower().strip()
    if style.startswith("english_"):
        lang_key = "en"
        style = style.removeprefix("english_")
    lang_map = STYLE_GUIDES_BY_LANG.get(lang_key, STYLE_GUIDES_BY_LANG["en" if lang_key.startswith("en") else "id"])
    return lang_map.get(style, lang_map["natural_drama"])

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_BRACKET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\([^()]*\)"),
    re.compile(r"\[[^\[\]]*\]"),
    re.compile(r"（[^（）]*）"),
    re.compile(r"【[^【】]*】"),
)
_NOTE_PREFIX_RE = re.compile(r"(?:^|(?<=[\s.!?,;:\-—]))(?:TL|TLN|Note)\s*:[^\n]*", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def clean_tts_text(text: str) -> str:
    """
    Strip bracketed stage directions and translator notes (`(...)`, `[...]`, `（...）`,
    `【...】`, `TL:...`, `Note:...`) and collapse whitespace for clean speakable dubbing text
    without corrupting normal dialogue.
    """
    if not text:
        return ""
    cleaned = str(text)
    for _ in range(3):
        prev = cleaned
        for pat in _BRACKET_PATTERNS:
            cleaned = pat.sub(" ", cleaned)
        if cleaned == prev:
            break
    cleaned = _NOTE_PREFIX_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    return cleaned.strip()


def _format_glossary_text(glossary: list[dict[str, Any]] | None) -> str:
    if not glossary:
        return ""
    lines = ["Glossary (MUST follow consistently):"]
    for g in glossary:
        note = f" ({g['notes']})" if g.get("notes") else ""
        lines.append(f"- {g['source_zh']} => {g['target_id']} [{g.get('category', 'term')}]{note}")
    return "\n".join(lines) + "\n\n"


def _format_context_text(
    prev_context: list[dict[str, Any]] | None,
    next_context: list[dict[str, Any]] | None,
) -> str:
    parts: list[str] = []
    if prev_context:
        lines = ["Previous dialogue (already translated — context only, do NOT re-output):"]
        for c in prev_context:
            spk = f"[{c['speaker']}] " if c.get("speaker") else ""
            lines.append(f"  {spk}{c.get('text_zh', c.get('text', ''))} => {c.get('text_translated', c.get('translation', ''))}")
        parts.append("\n".join(lines))
    if next_context:
        lines = ["Upcoming dialogue (lookahead — context only, do NOT output yet):"]
        for c in next_context:
            spk = f"[{c['speaker']}] " if c.get("speaker") else ""
            lines.append(f"  {spk}{c.get('text', '')}")
        parts.append("\n".join(lines))
    return ("\n\n".join(parts) + "\n\n") if parts else ""


def build_translation_prompt(
    items: list[dict[str, Any]],
    *,
    source_lang: str = "zh",
    target_lang: str = "id",
    style: str = "natural_drama",
    glossary: list[dict[str, Any]] | None = None,
    prev_context: list[dict[str, Any]] | None = None,
    next_context: list[dict[str, Any]] | None = None,
    video_title: str | None = None,
    dubbing_mode: bool = False,
) -> tuple[str, str]:
    """
    Build `(system_prompt, user_prompt)` for batch translation.
    When `dubbing_mode=False`, preserves the exact legacy subtitle prompt & format 100% identically.
    When `dubbing_mode=True`, injects spoken-dialogue dubbing rules and per-segment performance/timing metadata.
    """
    src_name = LANGUAGE_NAMES.get(source_lang.lower(), source_lang)
    tgt_name = LANGUAGE_NAMES.get(target_lang.lower(), target_lang)
    style_text = resolve_style_guide(style, target_lang)
    glossary_block = _format_glossary_text(glossary)
    context_block = _format_context_text(prev_context, next_context)

    if not dubbing_mode:
        system_prompt = (
            f"You are an expert subtitle translator specializing in {src_name} to {tgt_name} "
            f"video and drama localization.\n"
            f"{style_text}\n"
            "Rules:\n"
            "1. Speaker Perspective & Consistency: Track who is speaking to whom across turns using `speaker`, "
            "prior context, and the glossary. Keep character names, relationships, and honorifics 100% consistent. "
            "First-person self-references (为师, 本座, 本尊, 在下, 属下, 末将, 臣, 本王, 本宫, 朕, 人家) ALWAYS refer to "
            "the speaker themselves, NEVER the listener (e.g., 饶了为师吧 -> 'Have mercy on your master!', "
            "帮帮为师 -> 'Help your master out', NOT 'Spare me, master'). When speaking face-to-face using a title "
            "(e.g., 清宵大人可否帮忙？), use 2nd person ('you'), not 3rd person ('she/he'). Never flip 我 vs 你.\n"
            "2. Preserve every segment ID one-to-one; NEVER merge, drop, or reorder segments.\n"
            "3. Keep lines concise and subtitle-ready.\n"
            "4. ASR Arbitration, Homophone Repair & BGM Filter: Input text comes from Mandarin ASR and may contain "
            "phonetic mishearings. Use the Video Title, Glossary, and surrounding scene to silently repair obvious "
            "homophones instead of translating literal nonsense (e.g., 好图啊 in a master-disciple scene = 好徒儿, "
            "这身如何 after gifting clothes = 'this outfit' not 'this body', misheard character names matching the title). "
            "If a segment has `bleed_suspected: true` or multiple ASR `candidates` (`orig`, `tiger`, `roformer`, `secondary`), "
            "compare them using surrounding context and glossary to reconstruct the true spoken Mandarin dialogue "
            "(prefer cleaner `roformer`/`tiger` when `orig` has noise). NEVER drop normal spoken character dialogue! "
            "Return `\"\"` ONLY when the text is unmistakably a pure background song lyric fragment or gibberish noise "
            "with zero spoken character dialogue.\n"
            "5. Output ONLY a valid JSON array: "
            '[{"id": <int>, "translation": "<translated string>"}]. No commentary or thinking tags.'
        )
    else:
        system_prompt = (
            f"You are an expert drama voice-dubbing dialogue translator specializing in {src_name} to {tgt_name} "
            f"spoken localization.\n"
            f"{style_text}\n"
            "Rules:\n"
            "1. Spoken Dubbing Dialogue: Produce natural, speakable spoken dialogue that sounds authentic when performed "
            "aloud by voice actors (avoid stiff written subtitle prose). Preserve core meaning, humor, idioms, and "
            "emotional intent. Use each segment's `character_name`, `speaking_style`, `emotion`, `intensity`, and `delivery` "
            "to match the character's voice.\n"
            "2. Clean Speakable Output Only: NEVER include stage directions, sound effects, parentheses/brackets "
            "(`(...)`, `[...]`, `（...）`, `【...】`), or translator notes (`TL:`, `Note:`) inside `translation`.\n"
            "3. Duration & Pacing Awareness: Aim to fit each line comfortably near its `duration_sec` speaking window "
            "(roughly 13-15 characters per second for Indonesian), while NEVER sacrificing semantic accuracy, pronouns, "
            "or key meaning just to shrink length.\n"
            "4. Speaker Perspective & Consistency: Track who is speaking to whom across turns using `speaker`, "
            "`character_name`, prior context, and the glossary. Keep character names, relationships, and honorifics 100% consistent. "
            "First-person self-references (为师, 本座, 本尊, 在下, 属下, 末将, 臣, 本王, 本宫, 朕, 人家) ALWAYS refer to "
            "the speaker themselves, NEVER the listener. Never flip 我 vs 你.\n"
            "5. Preserve every segment ID one-to-one; NEVER merge, drop, or reorder segments.\n"
            "6. ASR Arbitration, Homophone Repair & BGM Filter: Silently repair obvious Mandarin ASR homophones using "
            "Video Title, Glossary, and context. If `bleed_suspected: true` or multiple `candidates` are provided, "
            "reconstruct the true spoken dialogue; return `\"\"` ONLY when unmistakably pure background song lyrics or noise.\n"
            "7. Output ONLY a valid JSON array: "
            '[{"id": <int>, "translation": "<translated string>"}]. No commentary or thinking tags.'
        )

    payload_items: list[dict[str, Any]] = []
    for it in items:
        bleed = bool(it.get("bleed_suspected", False))
        raw_cands = it.get("candidates") or {}
        cand_map = {
            k: v
            for k, v in {
                "orig": raw_cands.get("original") or raw_cands.get("orig"),
                "tiger": raw_cands.get("tiger") or raw_cands.get("separated"),
                "roformer": raw_cands.get("roformer"),
                "secondary": raw_cands.get("secondary"),
            }.items()
            if v
        }
        distinct_vals = {str(v).strip() for v in cand_map.values() if str(v).strip()}
        if not dubbing_mode:
            entry: dict[str, Any] = {
                "id": it["index"],
                "speaker": it.get("speaker") or None,
                "emotion": it.get("emotion") or None,
                "zh": it["text"],
            }
        else:
            speaker_val = it.get("speaker") or it.get("speaker_id") or None
            entry = {
                "id": it["index"],
                "speaker": speaker_val,
            }
            if it.get("speaker_id"):
                entry["speaker_id"] = it["speaker_id"]
            if it.get("character_name"):
                entry["character_name"] = it["character_name"]
            if it.get("speaking_style"):
                entry["speaking_style"] = it["speaking_style"]
            entry["emotion"] = it.get("emotion") or None
            if it.get("intensity") is not None:
                entry["intensity"] = it["intensity"]
            if it.get("delivery"):
                entry["delivery"] = it["delivery"]
            if it.get("start_ms") is not None:
                entry["start_ms"] = int(it["start_ms"])
            if it.get("end_ms") is not None:
                entry["end_ms"] = int(it["end_ms"])
            if it.get("duration_sec") is not None:
                entry["duration_sec"] = round(float(it["duration_sec"]), 3)
            elif it.get("start_ms") is not None and it.get("end_ms") is not None:
                entry["duration_sec"] = round(max(0, int(it["end_ms"]) - int(it["start_ms"])) / 1000.0, 3)
            entry["zh"] = it["text"]

        if bleed:
            entry["bleed_suspected"] = True
        if cand_map and (bleed or len(distinct_vals) > 1):
            entry["candidates"] = cand_map
        payload_items.append(entry)

    title_block = (
        f"Video Title / Franchise Context: {video_title.strip()}\n"
        "(Use this title to identify the show/game universe and silently fix obvious Mandarin ASR homophones "
        "for character names, nicknames, and lore terms.)\n\n"
        if video_title and video_title.strip()
        else ""
    )

    task_line = (
        f"Translate these segments into natural spoken {tgt_name} dubbing dialogue from {source_lang} to {target_lang}:\n"
        if dubbing_mode
        else f"Translate these segments from {source_lang} to {target_lang}:\n"
    )

    user_prompt = (
        f"{title_block}"
        f"{glossary_block}"
        f"{context_block}"
        f"{task_line}"
        f"{json.dumps(payload_items, ensure_ascii=False, indent=2)}\n\n"
        "Return ONLY the JSON array."
    )
    return system_prompt, user_prompt


def discover_gguf_models(gguf_dir: Path) -> list[dict[str, Any]]:
    """Scan the configured external GGUF folder for available .gguf files."""
    if not gguf_dir.exists():
        return []
    models: list[dict[str, Any]] = []
    for path in sorted(gguf_dir.rglob("*.gguf")):
        if path.is_file():
            size_gb = round(path.stat().st_size / (1024**3), 2)
            models.append({"name": path.name, "path": str(path), "size_gb": size_gb, "backend": "file"})
    return models


def discover_ollama_models(ollama_base_url: str = "http://127.0.0.1:11434") -> list[dict[str, Any]]:
    """Query local Ollama daemon (if running) for installed GGUF models."""
    try:
        resp = httpx.get(f"{ollama_base_url.rstrip('/')}/api/tags", timeout=1.5)
        if resp.status_code != 200:
            return []
        data = resp.json()
        return [
            {
                "name": m.get("name", ""),
                "path": f"ollama:{m.get('name', '')}",
                "size_gb": round(float(m.get("size", 0)) / (1024**3), 2),
                "backend": "ollama",
            }
            for m in data.get("models", [])
            if m.get("name")
        ]
    except Exception:
        return []


class GGUFTranslatorAdapter(BaseTranslatorAdapter):
    """Context-aware Chinese -> Indonesian GGUF translator with deterministic GPU VRAM release."""

    def __init__(
        self,
        spec: ModelSpec,
        gguf_dir: Path,
        default_model_path: str = "",
        default_backend: str = "auto",
        ollama_base_url: str = "http://127.0.0.1:11434",
        llama_server_bin: str = "llama-server",
        default_n_cpu_moe: int = 6,
        default_cache_type_k: str = "q8_0",
        default_cache_type_v: str = "q8_0",
    ):
        super().__init__(spec)
        self.gguf_dir = gguf_dir
        self.default_model_path = default_model_path
        self.default_backend = default_backend
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.llama_server_bin = llama_server_bin
        self.default_n_cpu_moe = default_n_cpu_moe
        self.default_cache_type_k = default_cache_type_k
        self.default_cache_type_v = default_cache_type_v

        self._active_backend: str | None = None
        self._llm: Any = None
        self._server_proc: subprocess.Popen[str] | None = None
        self._server_log_path: Path | None = None
        self._server_log_fh: Any = None
        self._server_url: str | None = None
        self._last_tokens_per_sec: float | None = None
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None
        self._ollama_model: str | None = None
        self._device: str | None = None
        self._temperature: float = 0.2
        self._n_ctx: int = 8192

    def _resolve_gguf_file(self, configured: str | None) -> Path:
        candidate = (configured or self.default_model_path or "").strip()
        if candidate:
            p = Path(candidate)
            if p.exists() and p.is_file():
                return p
            rel = self.gguf_dir / candidate
            if rel.exists() and rel.is_file():
                return rel
            raise ModelLoadError(
                f"Configured GGUF file not found: '{candidate}'. "
                f"Place .gguf files inside '{self.gguf_dir}' or specify an Ollama model like 'ollama:qwen3:8b'."
            )

        found = discover_gguf_models(self.gguf_dir)
        if not found:
            raise ModelLoadError(
                f"No .gguf file found in '{self.gguf_dir}' and no Ollama GGUF model selected. "
                "Place a GGUF file (e.g., Qwen3-8B-Q4_K_M.gguf) in GGUF_MODELS_DIR or run Ollama with `ollama pull qwen3:8b`."
            )
        return Path(found[0]["path"])

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self._device = device
        self._temperature = float(cfg.get("temperature", 0.2))
        self._n_ctx = int(cfg.get("n_ctx", 4096))
        backend = str(cfg.get("gguf_backend", self.default_backend)).lower()
        model_ref = str(cfg.get("model_path") or self.default_model_path or "").strip()

        # Route explicit ollama:<tag> syntax directly to Ollama GGUF runtime
        if model_ref.startswith("ollama:") or backend == "ollama":
            tag = model_ref.removeprefix("ollama:").strip()
            self._load_ollama(tag)
            return

        if backend == "llama_server":
            self._load_llama_server(self._resolve_gguf_file(model_ref), device, cfg)
            return

        if backend == "llama_cpp":
            self._load_llama_cpp(self._resolve_gguf_file(model_ref), device, cfg)
            return

        if backend == "transformers_gguf":
            self._load_transformers_gguf(self._resolve_gguf_file(model_ref), device, cfg)
            return

        # Auto selection: prefer managed llama-server.exe (CUDA) if available, then llama_cpp / transformers_gguf
        local_files = discover_gguf_models(self.gguf_dir)
        if model_ref or local_files:
            gguf_path = self._resolve_gguf_file(model_ref)
            if Path(self.llama_server_bin).exists():
                self._load_llama_server(gguf_path, device, cfg)
                return
            try:
                self._load_llama_cpp(gguf_path, device, cfg)
                return
            except ModelLoadError as exc:
                if "4551" in str(exc) or "Application Control" in str(exc) or "not installed" in str(exc):
                    logger.warning(
                        "llama-cpp-python unavailable (%s); trying PyTorch CUDA native GGUF loader...", exc
                    )
                    self._load_transformers_gguf(gguf_path, device, cfg)
                    return
                raise

        ollama_models = discover_ollama_models(self.ollama_base_url)
        if ollama_models:
            self._load_ollama(ollama_models[0]["name"])
            return

        raise ModelLoadError(
            f"No GGUF translation model available. Either put a .gguf file in '{self.gguf_dir}' "
            f"or install signed Ollama (winget install Ollama.Ollama) and run `ollama pull qwen3:8b`."
        )

    @staticmethod
    def _pick_free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def _load_llama_server(self, model_path: Path, device: str, cfg: dict[str, Any]) -> None:
        server_bin = Path(cfg.get("llama_server_bin") or self.llama_server_bin)
        if not server_bin.exists():
            raise ModelLoadError(f"llama-server binary not found at '{server_bin}'.")

        import psutil

        # Single-instance GPU/RAM guard: terminate any orphaned Pipe llama-server.exe processes
        # left behind by an unclean worker stop so two 13 GB instances can never coexist!
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                name = (proc.info.get("name") or "").lower()
                cmdline = " ".join(proc.info.get("cmdline") or [])
                if "llama-server" in name and "--host 127.0.0.1" in cmdline:
                    logger.warning(
                        "Terminating orphaned llama-server process (pid=%s) before starting fresh instance.",
                        proc.info["pid"],
                    )
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except Exception:
                        proc.kill()
            except Exception:
                continue

        port = self._pick_free_port()
        n_gpu_layers = int(cfg.get("n_gpu_layers", -1)) if device.startswith("cuda") else 0
        n_cpu_moe = int(cfg.get("n_cpu_moe", self.default_n_cpu_moe))
        ctk = str(cfg.get("cache_type_k", self.default_cache_type_k))
        ctv = str(cfg.get("cache_type_v", self.default_cache_type_v))
        # Physical core count avoids SMT contention on hybrid CPU-offloaded MoE experts
        cpu_threads = max(2, int(cfg.get("threads", psutil.cpu_count(logical=False) or 6)))

        is_hy_mt = "hy-mt" in model_path.name.lower()
        is_bonsai = "bonsai" in model_path.name.lower()
        self._is_hy_mt = is_hy_mt
        self._is_bonsai = is_bonsai
        n_parallel = max(1, min(8, int(cfg.get("n_parallel", 8 if is_hy_mt else 1))))
        self.n_parallel = n_parallel
        per_slot_ctx = min(self._n_ctx, 2048) if is_hy_mt else self._n_ctx
        total_ctx = per_slot_ctx * n_parallel

        cmd = [
            str(server_bin),
            "-m",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(total_ctx),
            "-t",
            str(cpu_threads),
            "-ngl",
            "999" if n_gpu_layers < 0 else str(n_gpu_layers),
            "-fa",
            "on",
            "-ctk",
            ctk,
            "-ctv",
            ctv,
            "-np",
            str(n_parallel),
            "-b",
            "2048",
            "-ub",
            "256" if is_hy_mt else "64",
            "--jinja",
        ]
        if not is_hy_mt:
            cmd.extend(["--reasoning-budget", str(int(cfg.get("reasoning_budget", 256 if is_bonsai else 768)))])
        if n_cpu_moe > 0:
            cmd.extend(["-ncmoe", str(n_cpu_moe)])
        if "-mtp" in model_path.name.lower() and bool(cfg.get("enable_mtp", True)):
            cmd.extend([
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-min",
                "0",
                "--spec-draft-n-max",
                str(int(cfg.get("mtp_draft_max", 3))),
                "--spec-draft-p-min",
                "0",
            ])

        logger.info(
            "Starting managed llama-server on port %d (%s, ctx=%d, threads=%d, ncmoe=%d, kv=%s/%s)",
            port,
            model_path.name,
            self._n_ctx,
            cpu_threads,
            n_cpu_moe,
            ctk,
            ctv,
        )
        import tempfile

        log_fd, log_name = tempfile.mkstemp(prefix="llama_server_", suffix=".log")
        os.close(log_fd)
        self._server_log_path = Path(log_name)
        self._server_log_fh = self._server_log_path.open("w", encoding="utf-8", errors="replace")

        self._server_proc = subprocess.Popen(
            cmd,
            cwd=str(server_bin.parent),
            stdout=self._server_log_fh,
            stderr=subprocess.STDOUT,
        )
        self._server_url = f"http://127.0.0.1:{port}"

        deadline = time.monotonic() + 600.0
        while time.monotonic() < deadline:
            if self._server_proc.poll() is not None:
                try:
                    self._server_log_fh.flush()
                except Exception:
                    pass
                out = (
                    self._server_log_path.read_text(encoding="utf-8", errors="replace")
                    if self._server_log_path and self._server_log_path.exists()
                    else ""
                )
                raise ModelLoadError(f"llama-server exited prematurely (code {self._server_proc.returncode}): {out[-1000:]}")
            try:
                r = httpx.get(f"{self._server_url}/health", timeout=2.0)
                if r.status_code == 200:
                    self._active_backend = "llama_server"
                    self._is_loaded = True
                    logger.info("llama-server ready on %s", self._server_url)
                    return
            except Exception:
                pass
            time.sleep(0.5)

        self.unload()
        raise ModelLoadError("Timed out waiting for llama-server /health to become ready.")

    def _load_llama_cpp(self, model_path: Path, device: str, cfg: dict[str, Any]) -> None:
        try:
            import llama_cpp
            from llama_cpp import Llama
        except Exception as exc:
            raise ModelLoadError(f"llama-cpp-python cannot load ({exc}).") from exc

        if device.startswith("cuda"):
            supports_gpu = getattr(llama_cpp, "llama_supports_gpu_offload", None)
            if callable(supports_gpu) and not supports_gpu():
                raise CUDAUnavailableError(
                    "llama-cpp-python lacks CUDA GPU offload (llama_supports_gpu_offload() == False). "
                    "Policy forbids silent CPU fallback."
                )

        n_gpu_layers = int(cfg.get("n_gpu_layers", -1)) if device.startswith("cuda") else 0
        logger.info("Loading GGUF via llama-cpp-python: %s (n_gpu_layers=%d)", model_path.name, n_gpu_layers)
        self._llm = Llama(
            model_path=str(model_path),
            n_gpu_layers=n_gpu_layers,
            n_ctx=self._n_ctx,
            verbose=False,
        )
        self._active_backend = "llama_cpp"
        self._is_loaded = True

    def _load_ollama(self, model_tag: str) -> None:
        if not model_tag:
            avail = discover_ollama_models(self.ollama_base_url)
            if not avail:
                raise ModelLoadError(
                    f"Ollama at {self.ollama_base_url} has no models or is not running. "
                    "Run `ollama pull qwen3:8b` or `ollama pull qwen2.5:7b-instruct`."
                )
            model_tag = avail[0]["name"]

        try:
            # Pre-warm model in Ollama and verify daemon connectivity
            resp = httpx.post(
                f"{self.ollama_base_url}/api/generate",
                json={"model": model_tag, "prompt": "", "keep_alive": "10m"},
                timeout=120.0,
            )
            if resp.status_code != 200:
                raise ModelLoadError(f"Ollama failed to load '{model_tag}': HTTP {resp.status_code} {resp.text}")
        except httpx.HTTPError as exc:
            raise ModelLoadError(f"Cannot reach Ollama at {self.ollama_base_url}: {exc}") from exc

        logger.info("Loaded GGUF model '%s' via Ollama CUDA runtime.", model_tag)
        self._ollama_model = model_tag
        self._active_backend = "ollama"
        self._is_loaded = True

    def _load_transformers_gguf(self, model_path: Path, device: str, cfg: dict[str, Any]) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_name = str(cfg.get("precision", "bfloat16")).lower()
        dtype = torch.float16 if dtype_name in ("fp16", "float16") else torch.bfloat16
        logger.info("Loading GGUF via PyTorch Transformers CUDA: %s (dtype=%s)", model_path.name, dtype)
        self._hf_tokenizer = AutoTokenizer.from_pretrained(str(model_path.parent), gguf_file=model_path.name)
        self._hf_model = AutoModelForCausalLM.from_pretrained(
            str(model_path.parent),
            gguf_file=model_path.name,
            torch_dtype=dtype,
            device_map=device,
        )
        self._hf_model.eval()
        self._active_backend = "transformers_gguf"
        self._is_loaded = True

    def translate_batch(
        self,
        items: list[dict[str, Any]],
        *,
        source_lang: str = "zh",
        target_lang: str = "id",
        style: str = "natural_drama",
        glossary: list[dict[str, Any]] | None = None,
        prev_context: list[dict[str, Any]] | None = None,
        next_context: list[dict[str, Any]] | None = None,
        video_title: str | None = None,
        dubbing_mode: bool = False,
    ) -> list[dict[str, Any]]:
        if not self._is_loaded:
            raise RuntimeError("GGUFTranslatorAdapter is not loaded.")
        if not items:
            return []

        if getattr(self, "_is_hy_mt", False):
            return self._translate_batch_hymt(
                items,
                source_lang=source_lang,
                target_lang=target_lang,
                style=style,
                glossary=glossary,
                prev_context=prev_context,
                dubbing_mode=dubbing_mode,
            )

        style_text = resolve_style_guide(style, target_lang)
        glossary_block = self._format_glossary(glossary)
        system_prompt, user_prompt = build_translation_prompt(
            items,
            source_lang=source_lang,
            target_lang=target_lang,
            style=style,
            glossary=glossary,
            prev_context=prev_context,
            next_context=next_context,
            video_title=video_title,
            dubbing_mode=dubbing_mode,
        )

        # Reserve full headroom for reasoning_budget (768) + JSON array output so output is never truncated
        raw = self._chat(system_prompt, user_prompt, max_tokens=768 + max(768, len(items) * 140))
        parsed = self._parse_json_translations(raw)

        by_id = {entry["id"]: entry["translation"] for entry in parsed}
        results: list[dict[str, Any]] = []
        for it in items:
            idx = it["index"]
            bleed = bool(it.get("bleed_suspected", False))
            if idx in by_id:
                trans = by_id[idx]
                # Preserve intentional empty string "" from LLM arbitration on bleed_suspected BGM-only lines
                if not trans and not bleed:
                    trans = self._translate_single_fallback(
                        it,
                        style_text,
                        glossary_block,
                        source_lang,
                        target_lang,
                        dubbing_mode=dubbing_mode,
                    )
            else:
                trans = self._translate_single_fallback(
                    it,
                    style_text,
                    glossary_block,
                    source_lang,
                    target_lang,
                    dubbing_mode=dubbing_mode,
                )
            trans_clean = clean_tts_text(trans) if dubbing_mode else trans.strip()
            results.append({"index": idx, "translation": trans_clean})
        return results

    def _translate_batch_hymt(
        self,
        items: list[dict[str, Any]],
        *,
        source_lang: str = "zh",
        target_lang: str = "id",
        style: str = "natural_drama",
        glossary: list[dict[str, Any]] | None = None,
        prev_context: list[dict[str, Any]] | None = None,
        dubbing_mode: bool = False,
    ) -> list[dict[str, Any]]:
        """Compact numbered-line batch translator tailored for Hy-MT3 (no JSON-schema fallback thrash)."""
        src_name = LANGUAGE_NAMES.get(source_lang.lower(), source_lang)
        tgt_name = LANGUAGE_NAMES.get(target_lang.lower(), target_lang)

        # Include only glossary entries that actually appear in this batch's Chinese text
        batch_blob = "\n".join(str(it.get("text", "")) for it in items)
        relevant_terms = [
            f"{g['source_zh']}={g['target_id']}"
            for g in (glossary or [])
            if g.get("source_zh") and g.get("target_id") and str(g["source_zh"]) in batch_blob
        ][:20]

        sys_parts = [
            f"Translate each numbered {src_name} dialogue line into natural spoken {tgt_name} for drama "
            + ("voice dubbing." if dubbing_mode else "subtitles."),
            "Keep the exact [ID] prefix on every line, one translated line per [ID], in the same order.",
            "Output ONLY the translated [ID] lines with no commentary, no brackets/stage directions, and no quotes.",
        ]
        if relevant_terms:
            sys_parts.append("Terminology: " + "; ".join(relevant_terms))
        system_prompt = "\n".join(sys_parts)

        lines: list[str] = []
        if prev_context:
            ctx_tail = prev_context[-2:]
            ctx_str = " | ".join(
                f"{c.get('text_zh', '')} -> {c.get('text_translated', '')}"
                for c in ctx_tail
                if c.get("text_zh") and c.get("text_translated")
            )
            if ctx_str:
                lines.append(f"Context (do not output): {ctx_str}")
        for it in items:
            txt = str(it.get("text", "")).replace("\n", " ").strip()
            lines.append(f"[{it['index']}] {txt}")
        user_prompt = "\n".join(lines)

        raw = self._chat(system_prompt, user_prompt, max_tokens=min(1280, max(512, len(items) * 48)))
        by_id: dict[int, str] = {}
        line_re = re.compile(r"^\s*\[(\d+)\]\s*(.+?)\s*$")
        for line in raw.splitlines():
            m = line_re.match(line)
            if m:
                by_id[int(m.group(1))] = m.group(2).strip()

        style_text = resolve_style_guide(style, target_lang)
        glossary_block = self._format_glossary(glossary)
        results: list[dict[str, Any]] = []
        for it in items:
            idx = int(it["index"])
            trans = by_id.get(idx, "")
            if not trans and str(it.get("text", "")).strip():
                trans = self._translate_single_fallback(
                    it,
                    style_text,
                    glossary_block,
                    source_lang,
                    target_lang,
                    dubbing_mode=dubbing_mode,
                )
            results.append({"index": idx, "translation": trans})
        return results

    def shorten_for_dubbing(
        self,
        item: dict[str, Any],
        translation: str,
        target_duration_sec: float,
        *,
        target_lang: str = "id",
        max_chars_per_sec: float = 15.0,
    ) -> str:
        """
        Run ONE controlled LLM pass to tighten phrasing gently to fit `target_duration_sec`
        naturally while strictly preserving core meaning, character voice, and emotion.
        Returns the tightened clean string, or the original translation if empty or the
        meaning guard fails.
        """
        if not self._is_loaded:
            raise RuntimeError("GGUFTranslatorAdapter is not loaded.")

        orig_clean = clean_tts_text(translation)
        if not orig_clean:
            return ""

        tgt_name = LANGUAGE_NAMES.get(target_lang.lower(), target_lang)
        dur = max(0.25, float(target_duration_sec))
        target_chars = max(8, int(round(dur * max(1.0, float(max_chars_per_sec)))))

        char_label = item.get("character_name") or item.get("speaker") or "unknown"
        speaking_style = item.get("speaking_style") or ""
        emotion = item.get("emotion") or "neutral"
        delivery = item.get("delivery") or ""
        src_text = item.get("text") or item.get("text_zh") or ""

        sys_prompt = (
            f"You are an expert {tgt_name} drama dubbing dialogue editor.\n"
            "Tighten the spoken line gently so a voice actor can speak it naturally within the target duration, "
            "while STRICTLY preserving core meaning, character voice, pronouns/honorifics, and emotional intent.\n"
            "Rules:\n"
            "1. Keep it natural spoken dialogue — NEVER output robotic fragments.\n"
            "2. NEVER sacrifice key meaning or invert negation/intent just to make it shorter.\n"
            "3. NEVER include stage directions, brackets (`(...)`, `[...]`, `（...）`, `【...】`), "
            "or translator notes (`TL:`, `Note:`).\n"
            "4. Reply with ONLY the tightened spoken line (no quotes, no JSON, no explanation)."
        )

        meta_lines = [
            f"Target duration: {dur:.2f}s (aim around <= {target_chars} characters at ~{max_chars_per_sec:.0f} chars/s)",
            f"Character: {char_label}" + (f" | Style: {speaking_style}" if speaking_style else ""),
            f"Emotion: {emotion}" + (f" | Delivery: {delivery}" if delivery else ""),
        ]
        if src_text:
            meta_lines.append(f"Source dialogue: {src_text}")
        meta_lines.append(f"Current {tgt_name} line ({len(orig_clean)} chars): {orig_clean}")
        meta_lines.append("Tightened spoken line:")
        user_prompt = "\n".join(meta_lines)

        try:
            raw = self._chat(sys_prompt, user_prompt, max_tokens=1024)
        except Exception as exc:
            logger.warning("Dubbing shortening pass failed (%s); keeping original translation.", exc)
            return orig_clean

        candidate = clean_tts_text(raw.strip().strip('"').strip("'").strip("“”"))
        if not candidate:
            return orig_clean
        if len(candidate) > len(orig_clean):
            return orig_clean
        if len(orig_clean) >= 20 and len(candidate) < max(4, int(len(orig_clean) * 0.25)):
            logger.warning(
                "Dubbing shortening rejected by meaning-length guard (%d -> %d chars); keeping original.",
                len(orig_clean),
                len(candidate),
            )
            return orig_clean
        if not _CJK_RE.search(orig_clean) and _CJK_RE.search(candidate):
            logger.warning("Dubbing shortening leaked untranslated CJK characters; keeping original.")
            return orig_clean
        return candidate

    def _chat(self, system_prompt: str, user_prompt: str, *, max_tokens: int) -> str:
        try:
            if self._active_backend == "llama_server":
                is_hy_mt = getattr(self, "_is_hy_mt", False)
                is_bonsai = getattr(self, "_is_bonsai", False)
                req_body: dict[str, Any] = {
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": self._temperature,
                    "max_tokens": max_tokens,
                    "top_p": 0.95 if is_bonsai else 1.0,
                    "top_k": 20 if is_bonsai else 0,
                    "min_p": 0.0 if is_bonsai else 0.02,
                }
                if not is_hy_mt:
                    req_body["chat_template_kwargs"] = {"reasoning_effort": "low"}
                resp = httpx.post(
                    f"{self._server_url}/v1/chat/completions",
                    json=req_body,
                    timeout=httpx.Timeout(connect=30.0, read=None, write=None, pool=None),
                )
                resp.raise_for_status()
                body = resp.json()
                timings = body.get("timings") or {}
                tps = timings.get("predicted_per_second")
                if isinstance(tps, (int, float)) and tps > 0:
                    self._last_tokens_per_sec = round(float(tps), 1)
                msg = body["choices"][0]["message"]
                content = msg.get("content") or ""
            elif self._active_backend == "llama_cpp":
                resp = self._llm.create_chat_completion(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self._temperature,
                    max_tokens=max_tokens,
                    top_p=0.9,
                )
                content = resp["choices"][0]["message"]["content"] or ""
            elif self._active_backend == "ollama":
                resp = httpx.post(
                    f"{self.ollama_base_url}/api/chat",
                    json={
                        "model": self._ollama_model,
                        "stream": False,
                        "think": False,
                        "options": {
                            "temperature": self._temperature,
                            "num_ctx": self._n_ctx,
                            "num_predict": max_tokens,
                        },
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                    timeout=httpx.Timeout(connect=30.0, read=None, write=None, pool=None),
                )
                resp.raise_for_status()
                content = resp.json().get("message", {}).get("content", "")
            elif self._active_backend == "transformers_gguf":
                import torch

                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
                prompt_text = self._hf_tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = self._hf_tokenizer([prompt_text], return_tensors="pt").to(self._device)
                with torch.inference_mode():
                    out_ids = self._hf_model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        do_sample=self._temperature > 0,
                        temperature=max(0.05, self._temperature),
                    )
                gen = out_ids[:, inputs["input_ids"].shape[1] :]
                content = self._hf_tokenizer.batch_decode(gen, skip_special_tokens=True)[0]
            else:
                raise TranslationError("No active GGUF backend initialized.")

            content = re.sub(r"<think>[\s\S]*?</think>", "", content, flags=re.IGNORECASE)
            content = re.sub(r"<\|[^|]+\|>", "", content).strip()
            return content
        except Exception as exc:
            raise TranslationError(f"GGUF translation inference failed: {exc}") from exc

    def _translate_single_fallback(
        self,
        item: dict[str, Any],
        style_text: str,
        glossary_block: str,
        source_lang: str,
        target_lang: str,
        *,
        dubbing_mode: bool = False,
    ) -> str:
        if dubbing_mode:
            sys_p = (
                f"Translate one spoken dubbing line from {source_lang} to {target_lang}. {style_text} "
                "Keep it natural spoken dialogue with NO brackets, stage directions, or notes. "
                "Reply with ONLY the translated line."
            )
        else:
            sys_p = f"Translate one subtitle line from {source_lang} to {target_lang}. {style_text} Reply with ONLY the translated line."
        usr_p = f"{glossary_block}Line: {item['text']}"
        # Must exceed reasoning_budget (768) so the model never exhausts max_tokens inside <think>
        return self._chat(sys_p, usr_p, max_tokens=1024).strip().strip('"').strip("'")

    @staticmethod
    def _format_glossary(glossary: list[dict[str, Any]] | None) -> str:
        return _format_glossary_text(glossary)

    @staticmethod
    def _format_context(
        prev_context: list[dict[str, Any]] | None,
        next_context: list[dict[str, Any]] | None,
    ) -> str:
        return _format_context_text(prev_context, next_context)

    @staticmethod
    def _parse_json_translations(raw: str) -> list[dict[str, Any]]:
        candidate = raw.strip()
        m = _JSON_BLOCK_RE.search(candidate)
        if m:
            candidate = m.group(1).strip()
        start = candidate.find("[")
        end = candidate.rfind("]")
        if start != -1 and end != -1 and end > start:
            candidate = candidate[start : end + 1]
        try:
            data = json.loads(candidate)
            if isinstance(data, list):
                cleaned = []
                for entry in data:
                    if isinstance(entry, dict) and "id" in entry and "translation" in entry:
                        cleaned.append({"id": int(entry["id"]), "translation": str(entry["translation"])})
                return cleaned
        except Exception as exc:
            logger.warning("Could not parse batch JSON (%s); recovering missing lines individually.", exc)
        return []

    def unload(self) -> None:
        if self._active_backend == "llama_server" or self._server_proc is not None:
            if self._server_proc is not None:
                try:
                    self._server_proc.terminate()
                    self._server_proc.wait(timeout=8.0)
                except Exception:
                    try:
                        self._server_proc.kill()
                        self._server_proc.wait(timeout=3.0)
                    except Exception:
                        pass
                self._server_proc = None
            self._server_url = None
            if self._server_log_fh is not None:
                try:
                    self._server_log_fh.close()
                except Exception:
                    pass
                self._server_log_fh = None
            if self._server_log_path is not None:
                try:
                    self._server_log_path.unlink(missing_ok=True)
                except Exception:
                    pass
                self._server_log_path = None
        if self._active_backend == "llama_cpp" and self._llm is not None:
            try:
                if hasattr(self._llm, "close"):
                    self._llm.close()
            except Exception:
                pass
            self._llm = None
        elif self._active_backend == "ollama" and self._ollama_model:
            try:
                # Explicitly evict model from GPU VRAM immediately
                httpx.post(
                    f"{self.ollama_base_url}/api/generate",
                    json={"model": self._ollama_model, "prompt": "", "keep_alive": 0},
                    timeout=15.0,
                )
            except Exception as exc:
                logger.warning("Failed to request Ollama VRAM eviction: %s", exc)
            self._ollama_model = None
        elif self._active_backend == "transformers_gguf":
            if self._hf_model is not None:
                try:
                    self._hf_model.to("cpu")
                except Exception:
                    pass
                self._hf_model = None
            self._hf_tokenizer = None

        self._active_backend = None
        self._device = None
        self._is_loaded = False
