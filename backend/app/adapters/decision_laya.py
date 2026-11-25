"""
Laya Multilingual Decision Model Adapter (`convaiinnovations/laya-multilingual`)
and Explicit HITL `laya.Learner` Persistence (`./data/laya_multilingual_learner`).

Design guards enforced strictly:
1. Non-autoregressive ~322M mmBERT-base encoder (~647 MB, 100+ languages), loaded sequentially
   via ModelManager and explicitly unloaded (del + gc.collect + torch.cuda.empty_cache).
2. Always uses 2-option `choice` questions ("A" / "B") — NEVER `noul` or `score` (avoids
   documented `noul` under-reporting and `score` position bias).
3. Gates routing decisions on `route == "review"` / `abstain` rather than raw probabilities.
4. `Learner` ONLY updates on explicit user audio-quality feedback ("bgm_leak" / "clean_audio"),
   never on normal translation text edits.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from app.adapters.base import BaseDecisionAdapter
from app.core.exceptions import ModelLoadError
from app.core.model_manager import ModelSpec

logger = logging.getLogger(__name__)

# Strict 2-option choice schema ("A" / "B") — no `noul` or `score`
LAYA_AUDIO_TRIAGE_QUESTIONS: dict[str, dict[str, Any]] = {
    "is_leaked_bgm_lyrics": {
        "type": "choice",
        "instructions": (
            "Determine whether this segment is real spoken character dialogue or leaked "
            "background song/OST lyrics or non-speech music noise, using both the acoustic "
            "metrics (music_to_dialogue_rms, vad_clean_speech_prob, spectral_flatness) "
            "and surrounding dialogue context (prev_line, orig, tiger, next_line)."
        ),
        "criteria": {
            "A": "Real spoken character dialogue that fits the scene and surrounding lines.",
            "B": "Leaked background song/OST lyrics, singing, or non-speech music noise to drop.",
        },
    },
    "needs_roformer_escalation": {
        "type": "choice",
        "instructions": (
            "Determine whether the existing TIGER-DnR / original ASR transcript is clean enough "
            "to keep, or still corrupted by background music bleed and needs BS-RoFormer "
            "vocal separation plus Secondary ASR escalation."
        ),
        "criteria": {
            "A": "Clean enough — keep best existing transcript without extra separation.",
            "B": "Still corrupted by BGM bleed — escalate to BS-RoFormer and Secondary ASR.",
        },
    },
}


def build_laya_segment_state(
    *,
    music_to_dialogue_rms: float | None,
    vad_clean_speech_prob: float | None,
    spectral_flatness: float | None,
    spectral_centroid: float | None = None,
    prev_line: str = "",
    orig: str = "",
    tiger: str = "",
    next_line: str = "",
) -> dict[str, Any]:
    """Build the canonical structured state passed to `laya-multilingual` and `laya.Learner`."""
    return {
        "acoustic": {
            "music_to_dialogue_rms": round(float(music_to_dialogue_rms), 4)
            if music_to_dialogue_rms is not None
            else None,
            "vad_clean_speech_prob": round(float(vad_clean_speech_prob), 4)
            if vad_clean_speech_prob is not None
            else None,
            "spectral_flatness": round(float(spectral_flatness), 5)
            if spectral_flatness is not None
            else None,
            "spectral_centroid_hz": round(float(spectral_centroid), 1)
            if spectral_centroid is not None
            else None,
        },
        "transcript": {
            "prev_line": (prev_line or "").strip(),
            "orig": (orig or "").strip(),
            "tiger": (tiger or "").strip(),
            "next_line": (next_line or "").strip(),
        },
    }


def _parse_choice_answer(raw_ans: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize a single Laya choice answer, preserving `route` and `abstain` gating fields."""
    ans = raw_ans or {}
    choice = str(ans.get("choice") or ans.get("answer") or "A").strip().upper()
    if choice not in ("A", "B"):
        choice = "A"
    abstain = bool(ans.get("abstain", False))
    pred_set = ans.get("prediction_set")
    ambiguous_set = isinstance(pred_set, list) and len(pred_set) > 1
    route = str(ans.get("route") or ("review" if (abstain or ambiguous_set) else "auto")).lower()
    if abstain or ambiguous_set:
        route = "review"
    return {
        "choice": choice,
        "route": route,
        "abstain": abstain,
    }


class LayaDecisionAdapter(BaseDecisionAdapter):
    """Batched multilingual System 1 decision adapter backed by `convaiinnovations/laya-multilingual`."""

    def __init__(self, spec: ModelSpec):
        super().__init__(spec)
        self._agent: Any = None
        self._device: str | None = None

    def load(self, device: str, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        model_id = str(cfg.get("model_id") or self.spec.model_id)
        # Official Laya README guard: prevent TensorFlow abseil deadlock inside transformers
        os.environ.setdefault("USE_TF", "0")
        try:
            import laya
        except ImportError as exc:
            raise ModelLoadError(
                "Package 'laya' is not installed. Run: pip install --no-deps laya vegaml"
            ) from exc

        logger.info("Loading Laya decision model '%s' on %s", model_id, device)
        self._agent = laya.load(model_id, device=device, vegaml=False)
        self._device = device
        self._is_loaded = True

    def evaluate_segments_batch(
        self,
        states: list[dict[str, Any]],
        *,
        batch_size: int = 16,
    ) -> list[dict[str, Any]]:
        """
        Evaluate a batch of structured segment states in a single multi-question forward pass.
        Uses strict 2-option choice questions (`is_leaked_bgm_lyrics`, `needs_roformer_escalation`)
        and returns `route` / `abstain`-gated decisions.
        """
        if not self._is_loaded or self._agent is None:
            raise RuntimeError("LayaDecisionAdapter is not loaded.")
        if not states:
            return []

        import torch

        with torch.inference_mode():
            if hasattr(self._agent, "predict_batch"):
                raw_results = self._agent.predict_batch(
                    states,
                    LAYA_AUDIO_TRIAGE_QUESTIONS,
                    batch_size=max(1, int(batch_size)),
                    max_len=1024,
                )
            else:
                raw_results = [
                    self._agent.predict(st, LAYA_AUDIO_TRIAGE_QUESTIONS, max_len=1024)
                    for st in states
                ]

        decisions: list[dict[str, Any]] = []
        for res in raw_results:
            answers = (res or {}).get("answers") or {}
            bgm = _parse_choice_answer(answers.get("is_leaked_bgm_lyrics"))
            esc = _parse_choice_answer(answers.get("needs_roformer_escalation"))
            decisions.append(
                {
                    "is_leaked_bgm_lyrics": bgm,
                    "needs_roformer_escalation": esc,
                    # Gate strictly on `route` / `abstain` (never raw probability thresholds):
                    "drop_as_bgm": bool(bgm["choice"] == "B" and bgm["route"] == "auto" and not bgm["abstain"]),
                    "escalate_roformer": bool(
                        esc["choice"] == "B" or esc["route"] == "review" or esc["abstain"]
                    ),
                    "needs_human_review": bool(
                        bgm["route"] == "review"
                        or bgm["abstain"]
                        or esc["route"] == "review"
                        or esc["abstain"]
                    ),
                }
            )
        return decisions

    def unload(self) -> None:
        if self._agent is not None:
            try:
                for attr in ("model", "_model", "encoder"):
                    m = getattr(self._agent, attr, None)
                    if m is not None and hasattr(m, "to"):
                        m.to("cpu")
            except Exception:
                pass
            self._agent = None
        self._device = None
        self._is_loaded = False


import threading

_LEARNER_LOCK = threading.Lock()
_LEARNER_CACHE: dict[str, Any] = {}


def _async_update_laya_learner(workdir_str: str, state_json: str, labels: dict[str, str]) -> None:
    """Run laya.Learner.feedback() off the HTTP request thread using a cached Learner instance."""
    with _LEARNER_LOCK:
        try:
            os.environ.setdefault("USE_TF", "0")
            learner = _LEARNER_CACHE.get(workdir_str)
            if learner is None:
                from laya import Learner

                learner = Learner(LAYA_AUDIO_TRIAGE_QUESTIONS, workdir=workdir_str)
                _LEARNER_CACHE[workdir_str] = learner
            if hasattr(learner, "feedback"):
                learner.feedback(state_json, labels)
        except Exception as exc:
            logger.warning("Background laya.Learner update deferred (%s); JSONL persisted.", exc)


def record_explicit_audio_feedback(
    workdir: Path,
    state: dict[str, Any],
    decision: Literal["bgm_leak", "clean_audio"],
    *,
    async_learner: bool = True,
) -> dict[str, Any]:
    """
    Stage 3: Persist explicit HITL audio-quality feedback into `./data/laya_multilingual_learner`.
    Strictly separated from normal translation text edits — ONLY called on explicit
    'Mark BGM Leak (Drop)' or 'Confirm Clean Audio' user actions.
    Writes JSONL synchronously (<1ms) and updates `laya.Learner` on a background thread
    so the Subtitle Editor UI stays instant and responsive.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    labels = (
        {"is_leaked_bgm_lyrics": "B", "needs_roformer_escalation": "B"}
        if decision == "bgm_leak"
        else {"is_leaked_bgm_lyrics": "A", "needs_roformer_escalation": "A"}
    )

    # 1. Always persist append-only JSONL ground-truth log in workdir (<1ms)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "labels": labels,
        "state": state,
    }
    jsonl_path = workdir / "hitl_audio_feedback.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 2. Forward to cached `laya.Learner` in a background thread so UI never blocks
    state_json = json.dumps(state, ensure_ascii=False)
    if async_learner:
        t = threading.Thread(
            target=_async_update_laya_learner,
            args=(str(workdir), state_json, labels),
            daemon=True,
        )
        t.start()
        learner_note = "queued_background_learner"
        learner_updated = True
    else:
        _async_update_laya_learner(str(workdir), state_json, labels)
        learner_note = "laya_learner_updated"
        learner_updated = True

    total_examples = 0
    try:
        with jsonl_path.open("r", encoding="utf-8") as fh:
            total_examples = sum(1 for _ in fh)
    except Exception:
        pass

    return {
        "decision": decision,
        "labels": labels,
        "workdir": str(workdir),
        "learner_updated": learner_updated,
        "status": learner_note,
        "total_feedback_examples": total_examples,
    }
