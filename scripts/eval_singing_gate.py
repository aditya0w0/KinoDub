"""
Phase 5 Validation Script: Evaluate Gate 0.5 (CPU PANNs CNN14 on `original_16k.wav` + neighbor smoothing)
on individual jobs OR across ALL HITL-labeled jobs with full confusion matrix, precision/recall,
and false-positive audit on original dialogue.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.decision_laya import _norm_text
from app.adapters.singing_gate import (
    classify_singing_action,
    get_singing_gate_classifier,
    resample_to_32k_mono,
    should_block_roformer_escalation,
    should_override_vad_immunity,
    smooth_singing_scores,
)
from app.config import Settings


def query_vram_mb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def score_job_original(
    job_dir: Path,
    segments: list[dict[str, Any]],
    clf: Any,
) -> tuple[list[dict[str, float]], float]:
    orig_wav = job_dir / "audio" / "original_16k.wav"
    if not orig_wav.exists():
        raise FileNotFoundError(f"Missing {orig_wav}")
    t0 = time.perf_counter()
    audio, sr = sf.read(str(orig_wav), dtype="float32")
    audio_32k = resample_to_32k_mono(audio, sr)
    raw = clf.score_segments(audio_32k, segments)
    smoothed = smooth_singing_scores(segments, raw)
    return smoothed, time.perf_counter() - t0


def _fmt_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "precision": round(prec * 100.0, 2),
        "recall": round(rec * 100.0, 2),
        "f1": round(f1 * 100.0, 2),
        "fpr": round(fpr * 100.0, 2),
    }


def eval_all_labeled() -> None:
    cfg = Settings()
    clf = get_singing_gate_classifier(cfg.resolved_models_dir() / "panns")
    clf.ensure_loaded()

    # 1. Load explicit HITL JSONL ground truth (`bgm_leak` vs `clean_audio`)
    # Track both (job_id, seg_id) exact corrections AND normalized-text labels (>=4 chars only
    # for text-only matching so 1-3 char words like '我'/'你' never cross-contaminate jobs).
    jsonl_path = cfg.resolved_laya_learner_dir() / "hitl_audio_feedback.jsonl"
    jsonl_labels: dict[str, str] = {}
    jsonl_lyric_keys: set[tuple[str, int]] = set()
    jsonl_lyric_texts: set[str] = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            dec = r.get("decision")
            orig = _norm_text(((r.get("state") or {}).get("transcript") or {}).get("orig"))
            if dec in ("bgm_leak", "clean_audio") and len(orig) >= 4:
                jsonl_labels[orig] = dec
            if str(r.get("source") or "").startswith("fp_audit_lyric_correction"):
                if r.get("job_id") and r.get("seg_id"):
                    jsonl_lyric_keys.add((str(r["job_id"]), int(r["seg_id"])))
                if len(orig) >= 4:
                    jsonl_lyric_texts.add(orig)

    # Jobs whose BGM leaks are known OST singing vocals (BV1nyuJ67E6P anime MV / song)
    SINGING_OST_JOBS = {"8e92eee0272a", "c165454f1181", "fee0fca2a82d", "4d158b9df761"}
    # Calibration jobs used when choosing thresholds (excluded in held-out report)
    CALIBRATION_JOB_IDS = {"8e92eee0272a", "c165454f1181", "fee0fca2a82d", "4d158b9df761", "a264a70182cd", "2befc3913308"}

    import re as _re

    def _video_key(filename: str) -> str:
        m = _re.search(r"\[(BV[0-9A-Za-z]+)", filename or "", flags=_re.IGNORECASE)
        if m:
            return m.group(1).lower()
        return _norm_text((filename or "").rsplit(".", 1)[0]) or (filename or "").lower()

    conn = sqlite3.connect(str(cfg.resolved_db_path()))
    conn.row_factory = sqlite3.Row
    raw_jobs = conn.execute(
        "SELECT id, filename, status, review_approved FROM jobs ORDER BY review_approved DESC, created_at DESC"
    ).fetchall()

    # Dedupe jobs per canonical video ID (prefer approved job, else most recent with audio+asr)
    jobs = []
    seen_vkeys: dict[str, str] = {}
    for j in raw_jobs:
        jid = j["id"]
        jdir = cfg.resolved_storage_dir() / "jobs" / jid
        if not ((jdir / "stages" / "asr_raw.json").exists() and (jdir / "audio" / "original_16k.wav").exists()):
            continue
        vk = _video_key(j["filename"])
        if vk in seen_vkeys:
            # Prefer 8e92eee0272a over c165454f1181/fee0fca2a82d only if it has more curated drops;
            # since review_approved DESC puts c165454f1181 first, keep one canonical job per video!
            continue
        seen_vkeys[vk] = jid
        jobs.append(j)

    vram_before = query_vram_mb()
    total_cpu_sec = 0.0
    total_segs_scored = 0

    # Ground-truth evaluation records across ALL labeled jobs:
    # A segment has ground truth if:
    #   (a) Its normalized orig text is explicitly in `hitl_audio_feedback.jsonl` (`bgm_leak` or `clean_audio`)
    #   (b) Its SQLite row has `audio_feedback == "clean_audio"`
    #   (c) In a HITL-curated job (`review_approved == 1` OR user deleted >= 5 segments in HITL like 8e92eee0272a / b3b6ce6b5ec7):
    #       - If the ASR segment's time span has NO overlapping segment left in SQLite -> `bgm_leak` (user deleted it)
    #       - If it remains in SQLite on an approved job -> `clean_audio` (user approved it as real dialogue)
    gt_records: list[dict[str, Any]] = []
    per_job_rows: list[dict[str, Any]] = []

    for j in jobs:
        jid = j["id"]
        jdir = cfg.resolved_storage_dir() / "jobs" / jid
        asr_p = jdir / "stages" / "asr_raw.json"
        wav_p = jdir / "audio" / "original_16k.wav"
        if not (asr_p.exists() and wav_p.exists()):
            continue

        asr_segs = json.loads(asr_p.read_text(encoding="utf-8")).get("segments", [])
        if not asr_segs:
            continue
        db_segs = conn.execute(
            "SELECT start_ms, end_ms, zh_text, asr_candidates_json FROM segments WHERE job_id=?",
            (jid,),
        ).fetchall()

        fb_clean_texts: set[str] = set()
        db_intervals: list[tuple[int, int]] = []
        for r in db_segs:
            db_intervals.append((int(r["start_ms"]), int(r["end_ms"])))
            if "clean_audio" in (r["asr_candidates_json"] or ""):
                nt = _norm_text(r["zh_text"])
                if nt:
                    fb_clean_texts.add(nt)

        # Count how many ASR segments have an explicit label or curated HITL disposition
        approved = bool(j["review_approved"])
        # Check how many ASR segments were completely removed from DB (not just split)
        removed_count = 0
        for s in asr_segs:
            s0, e0 = int(s["start_ms"]), int(s["end_ms"])
            overlaps = any(min(e0, de) - max(s0, ds) >= 150 for ds, de in db_intervals)
            if not overlaps:
                removed_count += 1

        has_jsonl_hit = any(_norm_text(s.get("text")) in jsonl_labels for s in asr_segs)
        is_labeled_job = approved or bool(fb_clean_texts) or removed_count >= 5 or has_jsonl_hit
        if not is_labeled_job:
            continue

        smoothed, dt = score_job_original(jdir, asr_segs, clf)
        total_cpu_sec += dt
        total_segs_scored += len(asr_segs)

        j_tp = j_fp = j_fn = j_tn = j_soft_fp = 0
        for seg, sc in zip(asr_segs, smoothed):
            nt = _norm_text(seg.get("text"))
            s0, e0 = int(seg["start_ms"]), int(seg["end_ms"])
            overlaps_db = any(min(e0, de) - max(s0, ds) >= 150 for ds, de in db_intervals)

            gt: str | None = None
            gt_src = ""
            sid = int(seg["index"]) + 1
            if (jid, sid) in jsonl_lyric_keys:
                gt = "bgm_leak"
                gt_src = "jsonl_lyric_fix"
            elif nt in jsonl_labels:
                gt = jsonl_labels[nt]
                gt_src = "jsonl"
            elif nt in fb_clean_texts:
                gt = "clean_audio"
                gt_src = "hitl_clean"
            elif (approved or removed_count >= 5) and not overlaps_db:
                gt = "bgm_leak"
                gt_src = "hitl_deleted"
            elif approved and overlaps_db:
                gt = "clean_audio"
                gt_src = "approved_kept"

            if gt is None:
                continue

            leak_type: str | None = None
            if gt == "bgm_leak":
                if (jid, sid) in jsonl_lyric_keys or nt in jsonl_lyric_texts or jid in SINGING_OST_JOBS:
                    leak_type = "singing_bgm"
                else:
                    leak_type = "non_singing_bgm"

            action = classify_singing_action(sc["p_singing"], sc["p_speech"], sc["singing_ratio"])
            rec = {
                "job_id": jid,
                "seg_id": sid,
                "gt": gt,
                "gt_src": gt_src,
                "leak_type": leak_type,
                "action": action,
                "p_speech": sc["p_speech"],
                "p_singing": sc["p_singing"],
                "singing_ratio": sc["singing_ratio"],
                "raw_ratio": sc.get("raw_singing_ratio", sc["singing_ratio"]),
                "window_count": sc.get("window_count", 1),
                "dur": round((e0 - s0) / 1000.0, 2),
                "text": (seg.get("text") or "").replace("|", "\\|").strip(),
            }
            gt_records.append(rec)

            pred_hard = action == "hard_drop"
            if gt == "bgm_leak" and pred_hard:
                j_tp += 1
            elif gt == "clean_audio" and pred_hard:
                j_fp += 1
            elif gt == "bgm_leak" and not pred_hard:
                j_fn += 1
            elif gt == "clean_audio" and not pred_hard:
                j_tn += 1
                if action == "soft_flag":
                    j_soft_fp += 1

        per_job_rows.append(
            {
                "job_id": jid,
                "segs": len(asr_segs),
                "labeled": j_tp + j_fp + j_fn + j_tn,
                "tp": j_tp,
                "fp": j_fp,
                "fn": j_fn,
                "tn": j_tn,
                "soft_fp": j_soft_fp,
                "dt": round(dt, 2),
                "title": j["filename"][:28],
            }
        )

    vram_after = query_vram_mb()
    vram_delta = max(0, vram_after - vram_before)

    # Aggregate Confusion Matrices:
    # 1. Hard-Drop ONLY (pred = hard_drop)
    tp_h = sum(1 for r in gt_records if r["gt"] == "bgm_leak" and r["action"] == "hard_drop")
    fp_h = sum(1 for r in gt_records if r["gt"] == "clean_audio" and r["action"] == "hard_drop")
    fn_h = sum(1 for r in gt_records if r["gt"] == "bgm_leak" and r["action"] != "hard_drop")
    tn_h = sum(1 for r in gt_records if r["gt"] == "clean_audio" and r["action"] != "hard_drop")
    m_h = _fmt_metrics(tp_h, fp_h, fn_h, tn_h)

    # 2. Combined Flagging (pred = hard_drop OR soft_flag)
    tp_c = sum(1 for r in gt_records if r["gt"] == "bgm_leak" and r["action"] in ("hard_drop", "soft_flag"))
    fp_c = sum(1 for r in gt_records if r["gt"] == "clean_audio" and r["action"] in ("hard_drop", "soft_flag"))
    fn_c = sum(1 for r in gt_records if r["gt"] == "bgm_leak" and r["action"] == "keep")
    tn_c = sum(1 for r in gt_records if r["gt"] == "clean_audio" and r["action"] == "keep")
    m_c = _fmt_metrics(tp_c, fp_c, fn_c, tn_c)

    print(f"# Gate 0.5 Full Labeled-Job Evaluation (`original_16k.wav` + Neighbor Smoothing)")
    print(f"- **Labeled Jobs Evaluated:** {len(per_job_rows)} | **Total Segments Scored:** {total_segs_scored} | **Labeled Segments:** {len(gt_records)}")
    print(f"- **Total CPU Runtime:** `{total_cpu_sec:.2f}s` ({total_segs_scored / max(0.01, total_cpu_sec):.1f} seg/s) | **GPU VRAM Delta:** `{vram_delta} MiB` (`{vram_before} -> {vram_after} MiB`)")
    print()
    print("## 1. Hard-Drop Confusion Matrix (`ratio >= 0.55` AND `p_singing >= 0.12`)")
    print("| Actual \\ Predicted | Predicted Singing (`hard_drop`) | Predicted Kept (`soft_flag`/`keep`) |")
    print("| :--- | ---: | ---: |")
    print(f"| **Actual BGM Leak** ({tp_h + fn_h}) | **TP = {tp_h}** | FN = {fn_h} |")
    print(f"| **Actual Original Dialogue** ({fp_h + tn_h}) | **FP = {fp_h}** | **TN = {tn_h}** |")
    print(f"\n- **Precision:** `{m_h['precision']}%` | **Recall:** `{m_h['recall']}%` | **F1:** `{m_h['f1']}%` | **Dialogue FP Rate:** `{m_h['fpr']}%` ({fp_h}/{fp_h + tn_h})")
    print()
    print("## 2. Combined Flagging Confusion Matrix (`hard_drop` OR `soft_flag`, `ratio >= 0.45`)")
    print("| Actual \\ Predicted | Flagged (`hard_drop` + `soft_flag`) | Clean (`keep`) |")
    print("| :--- | ---: | ---: |")
    print(f"| **Actual BGM Leak** ({tp_c + fn_c}) | **TP = {tp_c}** | FN = {fn_c} |")
    print(f"| **Actual Original Dialogue** ({fp_c + tn_c}) | **FP = {fp_c}** | **TN = {tn_c}** |")
    print(f"\n- **Precision:** `{m_c['precision']}%` | **Recall:** `{m_c['recall']}%` | **F1:** `{m_c['f1']}%` | **Dialogue Flag Rate:** `{m_c['fpr']}%` ({fp_c}/{fp_c + tn_c})")
    print()

    # Separate Recall by BGM Leak Type: Singing vs Non-Singing
    sing_leaks = [r for r in gt_records if r["leak_type"] == "singing_bgm"]
    nonsing_leaks = [r for r in gt_records if r["leak_type"] == "non_singing_bgm"]
    s_hard = sum(1 for r in sing_leaks if r["action"] == "hard_drop")
    s_comb = sum(1 for r in sing_leaks if r["action"] in ("hard_drop", "soft_flag"))
    ns_hard = sum(1 for r in nonsing_leaks if r["action"] == "hard_drop")
    ns_comb = sum(1 for r in nonsing_leaks if r["action"] in ("hard_drop", "soft_flag"))
    print("## 2b. BGM Leak Recall Breakdown: Singing vs. Non-Singing (All Deduplicated Videos)")
    print("| BGM Leak Type | Total | Hard-Drop Recall | Combined (`hard`+`soft`) Recall |")
    print("| :--- | ---: | ---: | ---: |")
    print(
        f"| **Singing BGM** (OST vocals / lyrics) | {len(sing_leaks)} | "
        f"`{(s_hard / max(1, len(sing_leaks))) * 100:.1f}%` ({s_hard}/{len(sing_leaks)}) | "
        f"`{(s_comb / max(1, len(sing_leaks))) * 100:.1f}%` ({s_comb}/{len(sing_leaks)}) |"
    )
    print(
        f"| **Non-Singing BGM** (instrumental / noise) | {len(nonsing_leaks)} | "
        f"`{(ns_hard / max(1, len(nonsing_leaks))) * 100:.1f}%` ({ns_hard}/{len(nonsing_leaks)}) | "
        f"`{(ns_comb / max(1, len(nonsing_leaks))) * 100:.1f}%` ({ns_comb}/{len(nonsing_leaks)}) |"
    )
    print()

    # 2c. Held-Out Metrics (excluding calibration videos: BV1nyuJ67E6P & a264a70182cd)
    held_out = [r for r in gt_records if r["job_id"] not in CALIBRATION_JOB_IDS]
    ho_tp_h = sum(1 for r in held_out if r["gt"] == "bgm_leak" and r["action"] == "hard_drop")
    ho_fp_h = sum(1 for r in held_out if r["gt"] == "clean_audio" and r["action"] == "hard_drop")
    ho_fn_h = sum(1 for r in held_out if r["gt"] == "bgm_leak" and r["action"] != "hard_drop")
    ho_tn_h = sum(1 for r in held_out if r["gt"] == "clean_audio" and r["action"] != "hard_drop")
    ho_mh = _fmt_metrics(ho_tp_h, ho_fp_h, ho_fn_h, ho_tn_h)

    ho_tp_c = sum(1 for r in held_out if r["gt"] == "bgm_leak" and r["action"] in ("hard_drop", "soft_flag"))
    ho_fp_c = sum(1 for r in held_out if r["gt"] == "clean_audio" and r["action"] in ("hard_drop", "soft_flag"))
    ho_fn_c = sum(1 for r in held_out if r["gt"] == "bgm_leak" and r["action"] == "keep")
    ho_tn_c = sum(1 for r in held_out if r["gt"] == "clean_audio" and r["action"] == "keep")
    ho_mc = _fmt_metrics(ho_tp_c, ho_fp_c, ho_fn_c, ho_tn_c)

    ho_sing = [r for r in held_out if r["leak_type"] == "singing_bgm"]
    ho_s_hard = sum(1 for r in ho_sing if r["action"] == "hard_drop")
    ho_s_comb = sum(1 for r in ho_sing if r["action"] in ("hard_drop", "soft_flag"))

    print("## 2c. Held-Out Metrics (Excluding Calibration Videos `BV1nyuJ67E6P` & `a264a70182cd`)")
    print(f"- **Held-Out Labeled Segments:** {len(held_out)} (`bgm_leak={ho_tp_h + ho_fn_h}`, `clean_dialogue={ho_fp_h + ho_tn_h}`)")
    print(f"- **Hard-Drop:** TP={ho_tp_h}, FP={ho_fp_h}, FN={ho_fn_h}, TN={ho_tn_h} | Precision=`{ho_mh['precision']}%` | Dialogue FP Rate=`{ho_mh['fpr']}%` ({ho_fp_h}/{ho_fp_h + ho_tn_h})")
    print(f"- **Combined (`hard`+`soft`):** TP={ho_tp_c}, FP={ho_fp_c}, FN={ho_fn_c}, TN={ho_tn_c} | Precision=`{ho_mc['precision']}%` | Dialogue Flag Rate=`{ho_mc['fpr']}%` ({ho_fp_c}/{ho_fp_c + ho_tn_c})")
    print(f"- **Held-Out Singing BGM Recall:** Hard-Drop=`{(ho_s_hard / max(1, len(ho_sing))) * 100:.1f}%` ({ho_s_hard}/{len(ho_sing)}) | Combined=`{(ho_s_comb / max(1, len(ho_sing))) * 100:.1f}%` ({ho_s_comb}/{len(ho_sing)})")

    # 2d. Short-Dialogue FP Audit (`dur < 1.5s` and `<= 2` chars) vs Longer Dialogue (Held-Out & All)
    def _is_short_dlg(r: dict[str, Any]) -> bool:
        return r["dur"] < 1.5 and len(_norm_text(r["text"])) <= 2

    ho_dlg = [r for r in held_out if r["gt"] == "clean_audio"]
    ho_short = [r for r in ho_dlg if _is_short_dlg(r)]
    ho_long = [r for r in ho_dlg if not _is_short_dlg(r)]
    ho_short_fp_h = [r for r in ho_short if r["action"] == "hard_drop"]
    ho_short_fp_c = [r for r in ho_short if r["action"] in ("hard_drop", "soft_flag")]
    ho_long_fp_h = [r for r in ho_long if r["action"] == "hard_drop"]
    ho_long_fp_c = [r for r in ho_long if r["action"] in ("hard_drop", "soft_flag")]
    print("\n## 2d. Short-Dialogue FP Audit (Held-Out Unseen Videos)")
    print("| Dialogue Bucket | Total | Hard-Drop FP (Rate) | Combined Flag FP (Rate) |")
    print("| :--- | ---: | ---: | ---: |")
    print(
        f"| **Short Dialogue** (`dur < 1.5s` & `<= 2` chars) | {len(ho_short)} | "
        f"{len(ho_short_fp_h)} (`{(len(ho_short_fp_h)/max(1,len(ho_short)))*100:.2f}%`) | "
        f"{len(ho_short_fp_c)} (`{(len(ho_short_fp_c)/max(1,len(ho_short)))*100:.2f}%`) |"
    )
    print(
        f"| **Longer Dialogue** (`dur >= 1.5s` or `> 2` chars) | {len(ho_long)} | "
        f"{len(ho_long_fp_h)} (`{(len(ho_long_fp_h)/max(1,len(ho_long)))*100:.2f}%`) | "
        f"{len(ho_long_fp_c)} (`{(len(ho_long_fp_c)/max(1,len(ho_long)))*100:.2f}%`) |"
    )
    if ho_short_fp_h:
        print("  - Short-dialogue Hard-Drop FPs:", [(r["job_id"], r["seg_id"], r["text"], r["p_speech"], r["p_singing"], r["singing_ratio"]) for r in ho_short_fp_h])
    print()
    print("## 3. Per-Job Breakdown")
    print("| job_id | segs | labeled | TP | FP (hard) | FN | TN | soft_FP | CPU s | title |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    for row in per_job_rows:
        print(
            f"| `{row['job_id']}` | {row['segs']} | {row['labeled']} | {row['tp']} | {row['fp']} | "
            f"{row['fn']} | {row['tn']} | {row['soft_fp']} | {row['dt']:.2f}s | {row['title']} |"
        )

    hard_fps = [r for r in gt_records if r["gt"] == "clean_audio" and r["action"] == "hard_drop"]
    soft_fps = [r for r in gt_records if r["gt"] == "clean_audio" and r["action"] == "soft_flag"]
    print(f"\n## 4. False Positives on Original Dialogue — Hard-Drop ({len(hard_fps)})")
    if hard_fps:
        print("| job_id | seg_id | gt_src | dur | p_speech | p_singing | ratio (raw) | text |")
        print("| :--- | ---: | :--- | ---: | ---: | ---: | :--- | :--- |")
        for r in hard_fps:
            print(
                f"| `{r['job_id']}` | {r['seg_id']} | {r['gt_src']} | {r['dur']:.2f}s | {r['p_speech']:.3f} | "
                f"{r['p_singing']:.3f} | {r['singing_ratio']:.3f} ({r['raw_ratio']:.3f}) | {r['text'][:50]} |"
            )
    else:
        print("_Zero hard-drop false positives on original dialogue!_")

    print(f"\n## 5. Soft-Flagged Original Dialogue ({len(soft_fps)})")
    if soft_fps:
        print("| job_id | seg_id | gt_src | dur | p_speech | p_singing | ratio (raw) | text |")
        print("| :--- | ---: | :--- | ---: | ---: | ---: | :--- | :--- |")
        for r in soft_fps[:25]:
            print(
                f"| `{r['job_id']}` | {r['seg_id']} | {r['gt_src']} | {r['dur']:.2f}s | {r['p_speech']:.3f} | "
                f"{r['p_singing']:.3f} | {r['singing_ratio']:.3f} ({r['raw_ratio']:.3f}) | {r['text'][:50]} |"
            )
    else:
        print("_Zero soft-flagged false positives on original dialogue!_")

    comb_fns = [r for r in gt_records if r["gt"] == "bgm_leak" and r["action"] == "keep"]
    comb_fns.sort(key=lambda r: (0 if r["leak_type"] == "singing_bgm" else 1, -r["singing_ratio"], r["job_id"], r["seg_id"]))
    print(f"\n## 6. All Combined False Negatives ({len(comb_fns)})")
    print("| job_id | seg_id | leak_type | dur | p_speech | p_singing | ratio | text |")
    print("| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |")
    for r in comb_fns:
        print(
            f"| `{r['job_id']}` | {r['seg_id']} | {r['leak_type']} | {r['dur']:.2f}s | {r['p_speech']:.3f} | "
            f"{r['p_singing']:.3f} | {r['singing_ratio']:.3f} | {r['text'][:55]} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("job_ids", nargs="*", help="Job IDs to evaluate (or use --eval-labeled-all)")
    parser.add_argument("--eval-labeled-all", action="store_true")
    parser.add_argument("--keep-lyrics", action="store_true")
    parser.add_argument("--top-n", type=int, default=25)
    args = parser.parse_args()

    if args.eval_labeled_all or not args.job_ids:
        eval_all_labeled()
        return

    cfg = Settings()
    clf = get_singing_gate_classifier(cfg.resolved_models_dir() / "panns")
    for jid in args.job_ids:
        jdir = cfg.resolved_storage_dir() / "jobs" / jid
        asr_data = json.loads((jdir / "stages" / "asr_raw.json").read_text(encoding="utf-8"))
        segs = asr_data.get("segments", [])
        v0 = query_vram_mb()
        smoothed, dt = score_job_original(jdir, segs, clf)
        v1 = query_vram_mb()
        rows = []
        for seg, sc in zip(segs, smoothed):
            act = classify_singing_action(sc["p_singing"], sc["p_speech"], sc["singing_ratio"], keep_lyrics=args.keep_lyrics)
            rows.append((sc["singing_ratio"], sc["p_singing"], sc["p_speech"], act, seg["index"] + 1, seg["text"][:50]))
        rows.sort(key=lambda x: (-x[0], -x[1]))
        print(f"### Job `{jid}` ({len(segs)} segs, {dt:.2f}s CPU, VRAM delta {max(0, v1 - v0)} MiB)")
        print("| seg_id | p_speech | p_singing | singing_ratio | action | text |")
        print("| ---: | ---: | ---: | ---: | :--- | :--- |")
        for r_val, sg, sp, act, sid, txt in rows[: args.top_n]:
            print(f"| {sid} | {sp:.3f} | {sg:.3f} | {r_val:.3f} | `{act}` | {txt} |")


if __name__ == "__main__":
    main()
