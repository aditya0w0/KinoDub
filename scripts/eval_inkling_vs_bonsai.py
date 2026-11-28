"""
Controlled Head-to-Head Subtitle Translation Benchmark:
  Model A (Baseline):   Inkling 2 Mini (current Pipe llama-server)
  Model B (Challenger): PrismML Ternary Bonsai 2.5 27B (PTQ1_0 + MTP, bonsai-llama.cpp)

Measures:
  - Prompt eval speed (pp t/s) & Generation speed (tg t/s)
  - Reasoning token count per batch & total wall-clock time
  - Peak GPU VRAM usage via nvidia-smi
  - Valid JSON parsing & 1:1 segment ID adherence rate
  - Exact glossary term match rate & BGM bleed handling
  - Side-by-side translation table saved to `eval_report_inkling_vs_bonsai.md`
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.translator_gguf import GGUFTranslatorAdapter
from app.config import Settings
from app.db.database import Database


def query_gpu_vram_mb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


class VramSampler:
    def __init__(self, interval_sec: float = 0.5):
        self.interval = interval_sec
        self.peak_mb = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            mb = query_gpu_vram_mb()
            if mb > self.peak_mb:
                self.peak_mb = mb
            self._stop.wait(self.interval)

    def start(self) -> None:
        self.peak_mb = query_gpu_vram_mb()
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(timeout=2.0)
        return self.peak_mb


def kill_proc_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
        targets = [*parent.children(recursive=True), parent]
        for p in targets:
            try:
                p.terminate()
            except psutil.Error:
                pass
        _, alive = psutil.wait_procs(targets, timeout=4.0)
        for p in alive:
            try:
                p.kill()
            except psutil.Error:
                pass
    except Exception:
        pass


def wait_server_ready(base_url: str, proc: subprocess.Popen[str], timeout_sec: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}): {err[-800:]}")
        try:
            r = httpx.get(f"{base_url}/health", timeout=3.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.6)
    raise RuntimeError(f"Timed out waiting for {base_url}/health")


def build_prompts(
    items: list[dict[str, Any]],
    *,
    video_title: str,
    glossary: list[dict[str, Any]],
    prev_context: list[dict[str, Any]],
    target_lang: str = "en",
) -> tuple[str, str]:
    style_text = "Natural, emotional, idiomatic English for anime/donghua and short drama subtitles."
    glossary_block = ""
    if glossary:
        lines = [
            f"- {g['source_zh']} -> {g['target_id']} ({g.get('category', 'term')})"
            for g in glossary[:100]
            if g.get("source_zh") and g.get("target_id")
        ]
        if lines:
            glossary_block = "Mandatory Glossary (preserve these exact character names/terms):\n" + "\n".join(lines) + "\n\n"

    context_block = ""
    if prev_context:
        ctx_lines = [f"[{c['index']}] {c['text_zh']} => {c['text_translated']}" for c in prev_context[-4:]]
        context_block = "Recent dialogue context (for pronoun & tone continuity):\n" + "\n".join(ctx_lines) + "\n\n"

    system_prompt = (
        f"You are an expert Mandarin Chinese to English subtitle translator for anime/donghua & short dramas.\n"
        f"Style: {style_text}\n"
        "Rules:\n"
        "1. Translate naturally with accurate speaker perspective: first-person self-references "
        "(为师, 本座, 在下, 属下, 末将, 臣, 人家) ALWAYS refer to the speaker themselves, never the listener.\n"
        "2. Preserve every segment ID one-to-one; NEVER merge, drop, or reorder segments.\n"
        "3. Keep lines concise and subtitle-ready.\n"
        "4. Silently repair obvious Mandarin ASR homophones using the Video Title and Glossary. "
        "Return \"\" ONLY when `bleed_suspected: true` AND the text is unmistakably a pure background song lyric fragment.\n"
        '5. Output ONLY a valid JSON array: [{"id": <int>, "translation": "<translated string>"}]. No extra commentary.'
    )

    payload_items = []
    for it in items:
        bleed = bool(it.get("bleed_suspected", False))
        entry: dict[str, Any] = {
            "id": it["index"],
            "zh": it["text"],
        }
        if bleed:
            entry["bleed_suspected"] = True
        raw_cands = it.get("candidates") or {}
        cands = {
            k: v
            for k, v in {
                "orig": raw_cands.get("original") or raw_cands.get("orig"),
                "tiger": raw_cands.get("tiger") or raw_cands.get("separated"),
                "roformer": raw_cands.get("roformer"),
                "secondary": raw_cands.get("secondary"),
            }.items()
            if v
        }
        if cands and (bleed or len({str(v).strip() for v in cands.values()}) > 1):
            entry["candidates"] = cands
        payload_items.append(entry)

    title_block = f"Video Title / Franchise Context: {video_title}\n\n" if video_title else ""
    user_prompt = (
        f"{title_block}{glossary_block}{context_block}"
        f"Translate these segments from zh to {target_lang}:\n"
        f"{json.dumps(payload_items, ensure_ascii=False, indent=2)}\n\n"
        "Return ONLY the JSON array."
    )
    return system_prompt, user_prompt


def run_model_eval(
    *,
    name: str,
    server_bin: Path,
    server_args: list[str],
    port: int,
    request_params: dict[str, Any],
    segments: list[dict[str, Any]],
    video_title: str,
    glossary: list[dict[str, Any]],
    batch_size: int = 16,
) -> dict[str, Any]:
    base_url = f"http://127.0.0.1:{port}"
    cmd = [str(server_bin), "--host", "127.0.0.1", "--port", str(port), *server_args]
    print(f"\n=== Starting {name} on port {port} ===", flush=True)
    print("CMD:", " ".join(cmd), flush=True)

    sampler = VramSampler(0.5)
    sampler.start()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    translations: dict[int, str] = {}
    pp_speeds: list[float] = []
    tg_speeds: list[float] = []
    reasoning_toks_per_batch: list[int] = []
    json_valid_batches = 0
    total_batches = 0
    exact_id_hits = 0
    total_wall = 0.0
    load_wall = 0.0

    try:
        t_load = time.perf_counter()
        wait_server_ready(base_url, proc)
        load_wall = time.perf_counter() - t_load
        print(f"  {name} ready in {load_wall:.1f}s (VRAM: {query_gpu_vram_mb()} MiB)", flush=True)

        prev_ctx: list[dict[str, Any]] = []
        t_eval_start = time.perf_counter()
        for start in range(0, len(segments), batch_size):
            batch = segments[start : start + batch_size]
            total_batches += 1
            sys_p, usr_p = build_prompts(
                batch,
                video_title=video_title,
                glossary=glossary,
                prev_context=prev_ctx,
            )
            payload = {
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": usr_p},
                ],
                "max_tokens": 1024 + max(1024, len(batch) * 120),
                **request_params,
            }
            tb = time.perf_counter()
            resp = httpx.post(
                f"{base_url}/v1/chat/completions",
                json=payload,
                timeout=httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=30.0),
            )
            resp.raise_for_status()
            dt = time.perf_counter() - tb
            body = resp.json()

            timings = body.get("timings") or {}
            pp = timings.get("prompt_per_second")
            tg = timings.get("predicted_per_second")
            if isinstance(pp, (int, float)) and pp > 0:
                pp_speeds.append(float(pp))
            if isinstance(tg, (int, float)) and tg > 0:
                tg_speeds.append(float(tg))

            msg = body["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            usage = body.get("usage") or {}
            # Estimate reasoning tokens from reasoning_content if not reported separately
            if reasoning:
                r_toks = max(1, len(reasoning) // 3)
            else:
                m_think = re.search(r"<think>(.*?)</think>", content, flags=re.DOTALL)
                r_toks = max(0, len(m_think.group(1)) // 3) if m_think else 0
            reasoning_toks_per_batch.append(r_toks)

            parsed = GGUFTranslatorAdapter._parse_json_translations(content)
            if not parsed and content:
                print(f"  [DEBUG] Raw content tail (last 300 chars): {content[-300:]!r}", flush=True)
            by_id = {e["id"]: e["translation"] for e in parsed}
            expected_ids = {it["index"] for it in batch}
            matched = expected_ids.intersection(by_id.keys())
            exact_id_hits += len(matched)
            if len(matched) == len(expected_ids):
                json_valid_batches += 1

            for it in batch:
                idx = it["index"]
                tr = by_id.get(idx, "<MISSING>")
                translations[idx] = tr
                prev_ctx.append({"index": idx, "text_zh": it["text"], "text_translated": tr})

            print(
                f"  Batch {total_batches}: {dt:.1f}s | pp={pp or 0:.1f} t/s | tg={tg or 0:.1f} t/s | "
                f"reason~{r_toks} tok | matched={len(matched)}/{len(batch)}",
                flush=True,
            )
        total_wall = time.perf_counter() - t_eval_start
    finally:
        kill_proc_tree(proc.pid)
        peak_vram = sampler.stop()
        time.sleep(2.5)

    # Glossary compliance check: for any segment whose zh contains a glossary source_zh, check if target_id appears in EN
    gloss_checks = 0
    gloss_hits = 0
    for it in segments:
        zh = it["text"]
        en = (translations.get(it["index"]) or "").lower()
        for g in glossary:
            sz = (g.get("source_zh") or "").strip()
            ti = (g.get("target_id") or "").strip()
            if len(sz) >= 2 and sz in zh and ti:
                gloss_checks += 1
                if ti.lower() in en:
                    gloss_hits += 1

    bleed_total = sum(1 for it in segments if it.get("bleed_suspected"))
    bleed_dropped = sum(1 for it in segments if it.get("bleed_suspected") and translations.get(it["index"]) == "")

    return {
        "name": name,
        "load_sec": round(load_wall, 1),
        "wall_sec": round(total_wall, 1),
        "avg_pp_tps": round(sum(pp_speeds) / max(1, len(pp_speeds)), 1),
        "avg_tg_tps": round(sum(tg_speeds) / max(1, len(tg_speeds)), 1),
        "avg_reasoning_tokens": round(sum(reasoning_toks_per_batch) / max(1, len(reasoning_toks_per_batch)), 1),
        "peak_vram_mb": peak_vram,
        "json_batch_pass_pct": round((json_valid_batches / max(1, total_batches)) * 100.0, 1),
        "id_match_pct": round((exact_id_hits / max(1, len(segments))) * 100.0, 1),
        "glossary_checks": gloss_checks,
        "glossary_hits": gloss_hits,
        "glossary_hit_pct": round((gloss_hits / gloss_checks) * 100.0, 1) if gloss_checks else None,
        "bleed_total": bleed_total,
        "bleed_dropped": bleed_dropped,
        "translations": translations,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", default="a264a70182cd", help="Job ID to benchmark against")
    parser.add_argument("--max-segments", type=int, default=48, help="Number of segments to evaluate (0 = all)")
    parser.add_argument("--batch-size", type=int, default=16, help="Segments per request (0 = single full-context shot)")
    parser.add_argument("--ctx-size", type=int, default=262144, help="Context window (-c) for both servers")
    parser.add_argument("--kv-type", default="q4_0", help="KV cache quant type (-ctk / -ctv) so 262k fits in 12 GB VRAM")
    parser.add_argument("--report-name", default="eval_report_inkling_vs_bonsai.md", help="Output markdown filename")
    parser.add_argument(
        "--bonsai-model",
        default=str(Path.home() / ".cache" / "pipe-models" / "gguf" / "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"),
        help="Path to Bonsai GGUF model",
    )
    parser.add_argument("--bonsai-name", default="Bonsai 2.5 27B (PTQ1_0-MTP)", help="Display name for Model B")
    parser.add_argument("--bonsai-temp", type=float, default=1.0, help="Sampling temperature for Bonsai")
    parser.add_argument("--no-mtp", action="store_true", help="Disable MTP speculative decoding for fair apples-to-apples speed test")
    args = parser.parse_args()

    cfg = Settings()
    db = Database(cfg.resolved_db_path())
    job = db.get_job(args.job_id)
    if not job:
        raise SystemExit(f"Job '{args.job_id}' not found.")

    asr_path = cfg.resolved_storage_dir() / "jobs" / args.job_id / "stages" / "asr_raw.json"
    asr_data = json.loads(asr_path.read_text(encoding="utf-8"))
    all_segs = asr_data.get("segments", [])
    segments = all_segs if args.max_segments <= 0 else all_segs[: args.max_segments]
    batch_size = len(segments) if args.batch_size <= 0 else args.batch_size
    glossary = db.list_glossary(args.job_id, include_global=True)
    video_title = re.sub(r"\s*\[BV[0-9A-Za-z_]+\]", "", job["filename"], flags=re.IGNORECASE).rsplit(".", 1)[0]

    print(
        f"Benchmark Job: {args.job_id} | {video_title} | {len(segments)} segments "
        f"(batch_size={batch_size}, ctx={args.ctx_size}, kv={args.kv_type}) | {len(glossary)} glossary entries"
    )

    # Model A: Inkling 2 Mini (current baseline)
    inkling_bin = Path(cfg.resolved_llama_server())
    inkling_model = Path(cfg.default_gguf_model)
    res_a = run_model_eval(
        name="Inkling 2 Mini (Baseline)",
        server_bin=inkling_bin,
        server_args=[
            "-m", str(inkling_model),
            "-c", str(args.ctx_size),
            "-t", "6",
            "-ngl", "999",
            "-fa", "on",
            "-ctk", args.kv_type,
            "-ctv", args.kv_type,
            "-np", "1",
            "-b", "2048",
            "-ub", "64",
            "--jinja",
            "--reasoning-budget", "768",
        ],
        port=18181,
        request_params={
            "temperature": 0.2,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.02,
            "chat_template_kwargs": {"reasoning_effort": "low"},
        },
        segments=segments,
        video_title=video_title,
        glossary=glossary,
        batch_size=batch_size,
    )

    # Model B: Bonsai 2.5 27B (PTQ1_0)
    bonsai_bin = REPO_ROOT / "bonsai-llama.cpp" / "build" / "bin" / "llama-server.exe"
    bonsai_model = Path(args.bonsai_model)
    bonsai_server_args = [
        "-m", str(bonsai_model),
        "-ngl", "99",
        "-fa", "on",
        "-c", str(args.ctx_size),
        "-ctk", args.kv_type,
        "-ctv", args.kv_type,
        "-np", "1",
        "--min-p", "0",
        "--temp", str(args.bonsai_temp),
        "--top-p", "0.95",
        "--top-k", "20",
        "--jinja",
        "--reasoning-budget", "768",
        "--chat-template-kwargs", '{"reasoning_effort":"medium"}',
    ]
    if not args.no_mtp:
        bonsai_server_args.extend(["--spec-type", "draft-mtp"])
    res_b = run_model_eval(
        name=args.bonsai_name,
        server_bin=bonsai_bin,
        server_args=bonsai_server_args,
        port=18182,
        request_params={
            "temperature": args.bonsai_temp,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "chat_template_kwargs": {"reasoning_effort": "medium"},
        },
        segments=segments,
        video_title=video_title,
        glossary=glossary,
        batch_size=batch_size,
    )

    # Pick 20 representative lines (mix of glossary/cultivation, bleed_suspected, emotional/longer lines)
    scored_segs = []
    for seg in segments:
        zh = seg["text"]
        score = 0
        if seg.get("bleed_suspected"):
            score += 3
        if any(tok in zh for tok in ("为师", "徒", "清宵", "漂泊者", "秧秧", "师", "仙", "姐", "妹夫")):
            score += 4
        if len(zh) >= 10:
            score += 2
        scored_segs.append((score, seg["index"], seg))
    scored_segs.sort(key=lambda x: (-x[0], x[1]))
    sample_segs = sorted([x[2] for x in scored_segs[:20]], key=lambda s: s["index"])

    def _fmt_gloss(r: dict[str, Any]) -> str:
        if r["glossary_hit_pct"] is None:
            return "N/A (0 terms in sample)"
        return f"{r['glossary_hit_pct']}% ({r['glossary_hits']}/{r['glossary_checks']})"

    def _esc(s: str) -> str:
        return (s or "").replace("|", "\\|").replace("\n", " ").strip()

    report_lines = [
        f"# Subtitle Translation Benchmark: Inkling 2 Mini vs. {args.bonsai_name}",
        "",
        f"- **Job:** `{args.job_id}` — `{video_title}`",
        f"- **Context Window:** `{args.ctx_size}` tokens (KV cache: `{args.kv_type}`)",
        f"- **Segments Evaluated:** {len(segments)} ({(len(segments) + batch_size - 1) // batch_size} batch(es) of {batch_size})",
        f"- **Glossary Loaded:** {len(glossary)} entries",
        "",
        "## Summary Metrics",
        "",
        f"| Metric | Inkling 2 Mini (Baseline) | {args.bonsai_name} |",
        "| :--- | :--- | :--- |",
        f"| **Model Load Time** | {res_a['load_sec']} s | {res_b['load_sec']} s |",
        f"| **Total Translation Wall Time** | {res_a['wall_sec']} s | {res_b['wall_sec']} s |",
        f"| **Prompt Eval Speed (`pp`)** | {res_a['avg_pp_tps']} t/s | {res_b['avg_pp_tps']} t/s |",
        f"| **Generation Speed (`tg`)** | {res_a['avg_tg_tps']} t/s | {res_b['avg_tg_tps']} t/s |",
        f"| **Peak VRAM (`nvidia-smi`)** | {res_a['peak_vram_mb']} MiB | {res_b['peak_vram_mb']} MiB |",
        f"| **Avg Reasoning Tokens / Batch** | ~{res_a['avg_reasoning_tokens']} | ~{res_b['avg_reasoning_tokens']} |",
        f"| **JSON Full-Batch Pass %** | {res_a['json_batch_pass_pct']}% | {res_b['json_batch_pass_pct']}% |",
        f"| **Exact Segment ID Match %** | {res_a['id_match_pct']}% | {res_b['id_match_pct']}% |",
        f"| **Glossary Hit Rate** | {_fmt_gloss(res_a)} | {_fmt_gloss(res_b)} |",
        f"| **BGM Bleed Segments Dropped** | {res_a['bleed_dropped']}/{res_a['bleed_total']} | {res_b['bleed_dropped']}/{res_b['bleed_total']} |",
        "",
        "## Side-by-Side Sample Translations (20 Representative Lines)",
        "",
        f"| # | Flag | Source CN | Inkling 2 Mini EN | {args.bonsai_name} EN |",
        "| ---: | :--- | :--- | :--- | :--- |",
    ]
    for seg in sample_segs:
        idx = seg["index"]
        flag = "BGM?" if seg.get("bleed_suspected") else ""
        en_a = res_a["translations"].get(idx, "")
        en_b = res_b["translations"].get(idx, "")
        report_lines.append(
            f"| {idx + 1} | {flag} | {_esc(seg['text'])} | {_esc(en_a) or '`""` (dropped)'} | {_esc(en_b) or '`""` (dropped)'} |"
        )

    report_path = REPO_ROOT / args.report_name
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\nReport written to: {report_path}", flush=True)


if __name__ == "__main__":
    main()
