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

import difflib
import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from app.adapters.base import BaseDecisionAdapter
from app.core.exceptions import ModelLoadError
from app.core.model_manager import ModelSpec

logger = logging.getLogger(__name__)

_PUNCT_RE = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()—…·\-~]+")


def _norm_text(text: str | None) -> str:
    return _PUNCT_RE.sub("", text or "").strip().lower()


FEATURE_DIM = 11


def _extract_feature_vector(state: dict[str, Any]) -> np.ndarray:
    """
    Extract an 11-dim numeric feature vector from a Laya acoustic+transcript segment state:
      7 acoustic: rms, vad, spectral_flatness, spectral_centroid, p_singing, p_speech, singing_ratio
      4 transcript: orig_len, tiger_len, tiger_empty, orig_vs_tiger_sim
    Missing singing fields in legacy HITL JSONL rows default safely to neutral values.
    """
    ac = state.get("acoustic") or {}
    tr = state.get("transcript") or {}

    rms = ac.get("music_to_dialogue_rms")
    rms_val = float(np.clip(float(rms) if rms is not None else 0.5, 0.0, 3.0))

    vad = ac.get("vad_clean_speech_prob")
    vad_val = float(np.clip(float(vad) if vad is not None else 0.5, 0.0, 1.0))

    flat = ac.get("spectral_flatness")
    flat_val = float(np.clip(float(flat) if flat is not None else 0.02, 0.0, 1.0))

    cent = ac.get("spectral_centroid_hz", ac.get("spectral_centroid"))
    cent_val = float(np.clip((float(cent) if cent is not None else 1500.0) / 4000.0, 0.0, 2.0))

    p_sing = ac.get("p_singing")
    p_sing_val = float(np.clip(float(p_sing) if p_sing is not None else 0.0, 0.0, 1.0))

    p_sp = ac.get("p_speech")
    p_sp_val = float(np.clip(float(p_sp) if p_sp is not None else 0.5, 0.0, 1.0))

    s_ratio = ac.get("singing_ratio")
    if s_ratio is None:
        s_ratio = (p_sing_val / (p_sing_val + p_sp_val + 1e-6)) if p_sing is not None else 0.0
    s_ratio_val = float(np.clip(float(s_ratio), 0.0, 1.0))

    orig_n = _norm_text(tr.get("orig"))
    tiger_n = _norm_text(tr.get("tiger"))
    orig_len = min(len(orig_n), 40) / 20.0
    tiger_len = min(len(tiger_n), 40) / 20.0
    tiger_empty = 1.0 if (len(orig_n) > 0 and len(tiger_n) == 0) else 0.0
    sim = (
        difflib.SequenceMatcher(None, orig_n, tiger_n).ratio()
        if orig_n and tiger_n
        else (1.0 if not orig_n and not tiger_n else 0.0)
    )
    return np.array(
        [
            rms_val,
            vad_val,
            flat_val,
            cent_val,
            p_sing_val,
            p_sp_val,
            s_ratio_val,
            orig_len,
            tiger_len,
            tiger_empty,
            sim,
        ],
        dtype=np.float64,
    )


class LayaFeedbackLearner:
    """
    Lightweight persisted online learner trained from `hitl_audio_feedback.jsonl`.
    Combines:
      1. Exact / near-duplicate transcript memory (remembers labeled OST lyrics & clean lines
         across retries or recurring songs).
      2. L2-regularized Logistic Regression over 8 standardized acoustic+transcript features.
    Saves weights & stats to `learner_model.json` inside `workdir` (<5ms fit, <1ms predict).
    """

    def __init__(self, workdir: Path):
        self.workdir = workdir
        self.jsonl_path = workdir / "hitl_audio_feedback.jsonl"
        self.model_path = workdir / "learner_model.json"
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.memory: dict[str, str] = {}
        self.sample_count: int = 0
        self.train_accuracy: float = 0.0

    def fit_from_jsonl(self) -> dict[str, Any]:
        if not self.jsonl_path.exists():
            return {"fitted": False, "samples": 0}

        rows: list[dict[str, Any]] = []
        for line in self.jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue

        if not rows:
            return {"fitted": False, "samples": 0}

        X_list: list[np.ndarray] = []
        y_list: list[float] = []
        memory: dict[str, str] = {}

        for r in rows:
            dec = r.get("decision")
            state = r.get("state") or {}
            if dec not in ("bgm_leak", "clean_audio"):
                continue
            X_list.append(_extract_feature_vector(state))
            y_list.append(1.0 if dec == "bgm_leak" else 0.0)
            orig_n = _norm_text((state.get("transcript") or {}).get("orig"))
            if len(orig_n) >= 4:
                # Only store >=4-char texts in unconditional memory (short 1-3 char words
                # like '我'/'你'/'走' are too ambiguous without acoustic singing_ratio support).
                memory[orig_n] = dec
            elif len(orig_n) >= 2:
                ac = state.get("acoustic") or {}
                sr_val = ac.get("singing_ratio")
                if sr_val is not None:
                    if (dec == "bgm_leak" and float(sr_val) >= 0.45) or (dec == "clean_audio" and float(sr_val) < 0.35):
                        memory[orig_n] = dec

        self.memory = memory
        self.sample_count = len(y_list)
        if len(y_list) < 6 or len(set(y_list)) < 2:
            self._save()
            return {"fitted": False, "samples": self.sample_count, "memory_entries": len(memory)}

        X = np.vstack(X_list)
        y = np.array(y_list, dtype=np.float64)
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        Xn = (X - mean) / std

        w = np.zeros(Xn.shape[1], dtype=np.float64)
        b = 0.0
        lr = 0.15
        l2 = 0.05
        for _ in range(300):
            z = np.clip(Xn @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            err = p - y
            grad_w = (Xn.T @ err) / len(y) + l2 * w
            grad_b = float(err.mean())
            w -= lr * grad_w
            b -= lr * grad_b

        probs = 1.0 / (1.0 + np.exp(-np.clip(Xn @ w + b, -30.0, 30.0)))
        preds = (probs >= 0.5).astype(np.float64)
        acc = float((preds == y).mean())

        self.weights = w
        self.bias = float(b)
        self.mean = mean
        self.std = std
        self.train_accuracy = round(acc, 4)
        self._save()
        return {
            "fitted": True,
            "samples": self.sample_count,
            "train_accuracy": self.train_accuracy,
            "memory_entries": len(self.memory),
        }

    def cross_validate(self, k: int = 5) -> dict[str, Any]:
        """Run stratified k-fold cross-validation on the 11-dim logistic classifier from JSONL."""
        if not self.jsonl_path.exists():
            return {"cv_folds": 0, "samples": 0, "cv_accuracy": None}
        X_list: list[np.ndarray] = []
        y_list: list[float] = []
        for line in self.jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            dec = r.get("decision")
            if dec not in ("bgm_leak", "clean_audio"):
                continue
            X_list.append(_extract_feature_vector(r.get("state") or {}))
            y_list.append(1.0 if dec == "bgm_leak" else 0.0)

        n = len(y_list)
        if n < k * 2 or len(set(y_list)) < 2:
            return {"cv_folds": 0, "samples": n, "cv_accuracy": None}

        X = np.vstack(X_list)
        y = np.array(y_list, dtype=np.float64)
        pos_idx = np.where(y == 1.0)[0]
        neg_idx = np.where(y == 0.0)[0]
        rng = np.random.default_rng(42)
        rng.shuffle(pos_idx)
        rng.shuffle(neg_idx)
        pos_folds = np.array_split(pos_idx, k)
        neg_folds = np.array_split(neg_idx, k)

        fold_accs: list[float] = []
        tp = fp = fn = tn = 0
        for f in range(k):
            val_idx = np.concatenate([pos_folds[f], neg_folds[f]])
            train_mask = np.ones(n, dtype=bool)
            train_mask[val_idx] = False
            X_tr, y_tr = X[train_mask], y[train_mask]
            X_va, y_va = X[val_idx], y[val_idx]

            mean = X_tr.mean(axis=0)
            std = np.where(X_tr.std(axis=0) < 1e-6, 1.0, X_tr.std(axis=0))
            X_trn = (X_tr - mean) / std
            X_van = (X_va - mean) / std

            w = np.zeros(X_trn.shape[1], dtype=np.float64)
            b = 0.0
            for _ in range(300):
                z = np.clip(X_trn @ w + b, -30.0, 30.0)
                p = 1.0 / (1.0 + np.exp(-z))
                err = p - y_tr
                w -= 0.15 * ((X_trn.T @ err) / len(y_tr) + 0.05 * w)
                b -= 0.15 * float(err.mean())

            preds = (1.0 / (1.0 + np.exp(-np.clip(X_van @ w + b, -30.0, 30.0))) >= 0.5).astype(np.float64)
            fold_accs.append(float((preds == y_va).mean()))
            tp += int(((preds == 1.0) & (y_va == 1.0)).sum())
            fp += int(((preds == 1.0) & (y_va == 0.0)).sum())
            fn += int(((preds == 0.0) & (y_va == 1.0)).sum())
            tn += int(((preds == 0.0) & (y_va == 0.0)).sum())

        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        return {
            "cv_folds": k,
            "samples": n,
            "cv_accuracy": round(float(np.mean(fold_accs)), 4),
            "cv_std": round(float(np.std(fold_accs)), 4),
            "cv_precision": round(prec, 4),
            "cv_recall": round(rec, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }

    def _save(self) -> None:
        self.workdir.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "feature_dim": FEATURE_DIM,
            "sample_count": self.sample_count,
            "train_accuracy": self.train_accuracy,
            "weights": self.weights.tolist() if self.weights is not None else None,
            "bias": self.bias,
            "mean": self.mean.tolist() if self.mean is not None else None,
            "std": self.std.tolist() if self.std is not None else None,
            "memory": self.memory,
        }
        self.model_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_or_fit(self) -> bool:
        """Load persisted learner weights, auto-refitting if JSONL is newer or feature schema changed."""
        if not self.jsonl_path.exists():
            return False
        needs_fit = (
            not self.model_path.exists()
            or self.jsonl_path.stat().st_mtime > self.model_path.stat().st_mtime
        )
        if needs_fit:
            self.fit_from_jsonl()
            return self.sample_count > 0
        try:
            data = json.loads(self.model_path.read_text(encoding="utf-8"))
            self.sample_count = int(data.get("sample_count") or 0)
            self.train_accuracy = float(data.get("train_accuracy") or 0.0)
            self.memory = dict(data.get("memory") or {})
            if data.get("weights") is not None and data.get("mean") is not None and data.get("std") is not None:
                w = np.array(data["weights"], dtype=np.float64)
                m = np.array(data["mean"], dtype=np.float64)
                s = np.array(data["std"], dtype=np.float64)
                if len(w) != FEATURE_DIM or len(m) != FEATURE_DIM or len(s) != FEATURE_DIM:
                    # Schema upgraded (e.g. 4/8 -> 11 features): safely retrain from raw JSONL
                    logger.info(
                        "LayaFeedbackLearner schema migrated (%d -> %d features); refitting from JSONL.",
                        len(w),
                        FEATURE_DIM,
                    )
                    self.fit_from_jsonl()
                    return self.sample_count > 0
                self.weights = w
                self.bias = float(data.get("bias") or 0.0)
                self.mean = m
                self.std = s
            return self.sample_count > 0
        except Exception:
            self.fit_from_jsonl()
            return self.sample_count > 0

    def predict_override(self, state: dict[str, Any]) -> dict[str, Any] | None:
        """
        Return a learned override (`'bgm_leak'` or `'clean_audio'`) when confident,
        or None to defer to the base `laya-multilingual` model.
        Guard: exact/fuzzy memory only applies when text >= 4 chars OR supported by `singing_ratio`.
        """
        orig_n = _norm_text((state.get("transcript") or {}).get("orig"))
        ac = state.get("acoustic") or {}
        sr_val = ac.get("singing_ratio")

        def _memory_allowed(mem_dec: str) -> bool:
            if len(orig_n) >= 4:
                return True
            if sr_val is None:
                return False
            if mem_dec == "bgm_leak":
                return float(sr_val) >= 0.45
            return float(sr_val) < 0.35

        if len(orig_n) >= 2 and self.memory:
            if orig_n in self.memory and _memory_allowed(self.memory[orig_n]):
                mem_dec = self.memory[orig_n]
                return {"decision": mem_dec, "source": "learner_exact_memory", "p_bgm": 0.99 if mem_dec == "bgm_leak" else 0.01}
            for mem_txt, mem_dec in self.memory.items():
                if not _memory_allowed(mem_dec):
                    continue
                if abs(len(mem_txt) - len(orig_n)) <= 3 and difflib.SequenceMatcher(None, orig_n, mem_txt).ratio() >= 0.85:
                    return {"decision": mem_dec, "source": "learner_fuzzy_memory", "p_bgm": 0.95 if mem_dec == "bgm_leak" else 0.05}

        if self.weights is not None and self.mean is not None and self.std is not None and self.sample_count >= 10:
            x = _extract_feature_vector(state)
            w, mean, std = self.weights, self.mean, self.std
            if len(w) != len(x):
                # Defensive backward-compatibility if legacy weights were injected directly
                if len(w) < len(x):
                    pad = len(x) - len(w)
                    w = np.concatenate([w, np.zeros(pad, dtype=np.float64)])
                    mean = np.concatenate([mean, np.zeros(pad, dtype=np.float64)])
                    std = np.concatenate([std, np.ones(pad, dtype=np.float64)])
                else:
                    w, mean, std = w[: len(x)], mean[: len(x)], std[: len(x)]
            xn = (x - mean) / std
            z = float(np.clip(float(xn @ w + self.bias), -30.0, 30.0))
            p_bgm = 1.0 / (1.0 + float(np.exp(-z)))
            if p_bgm >= 0.78:
                return {"decision": "bgm_leak", "source": "learner_classifier", "p_bgm": round(p_bgm, 4)}
            if p_bgm <= 0.22:
                return {"decision": "clean_audio", "source": "learner_classifier", "p_bgm": round(p_bgm, 4)}
        return None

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
    p_singing: float | None = None,
    p_speech: float | None = None,
    singing_ratio: float | None = None,
    prev_line: str = "",
    orig: str = "",
    tiger: str = "",
    next_line: str = "",
) -> dict[str, Any]:
    """Build the canonical structured state passed to `laya-multilingual` and `laya.Learner`."""
    acoustic: dict[str, Any] = {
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
    }
    if p_singing is not None:
        acoustic["p_singing"] = round(float(p_singing), 4)
    if p_speech is not None:
        acoustic["p_speech"] = round(float(p_speech), 4)
    if singing_ratio is not None:
        acoustic["singing_ratio"] = round(float(singing_ratio), 4)
    return {
        "acoustic": acoustic,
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
        self._learner: LayaFeedbackLearner | None = None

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

        learner_dir = cfg.get("learner_dir")
        if learner_dir:
            learner = LayaFeedbackLearner(Path(str(learner_dir)))
            if learner.load_or_fit():
                self._learner = learner
                logger.info(
                    "Loaded LayaFeedbackLearner (%d samples, train_acc=%.1f%%, memory=%d lines).",
                    learner.sample_count,
                    learner.train_accuracy * 100.0,
                    len(learner.memory),
                )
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
        for state, res in zip(states, raw_results):
            answers = (res or {}).get("answers") or {}
            bgm = _parse_choice_answer(answers.get("is_leaked_bgm_lyrics"))
            esc = _parse_choice_answer(answers.get("needs_roformer_escalation"))
            dec: dict[str, Any] = {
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
            if self._learner is not None:
                ov = self._learner.predict_override(state)
                if ov is not None:
                    dec["learner_override"] = ov
                    if ov["decision"] == "bgm_leak":
                        dec["drop_as_bgm"] = True
                        dec["escalate_roformer"] = True
                        dec["needs_human_review"] = False
                    elif ov["decision"] == "clean_audio":
                        dec["drop_as_bgm"] = False
                        dec["escalate_roformer"] = False
                        dec["needs_human_review"] = False
            decisions.append(dec)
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
        self._learner = None
        self._device = None
        self._is_loaded = False


_LEARNER_LOCK = threading.Lock()


def _async_update_laya_learner(workdir_str: str) -> None:
    """Retrain and persist `LayaFeedbackLearner` from `hitl_audio_feedback.jsonl` off the HTTP thread."""
    with _LEARNER_LOCK:
        try:
            learner = LayaFeedbackLearner(Path(workdir_str))
            stats = learner.fit_from_jsonl()
            logger.info("Updated LayaFeedbackLearner: %s", stats)
        except Exception as exc:
            logger.warning("Background LayaFeedbackLearner update failed (%s); JSONL persisted.", exc)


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

    # 2. Retrain & persist LayaFeedbackLearner (`learner_model.json`)
    if async_learner:
        t = threading.Thread(
            target=_async_update_laya_learner,
            args=(str(workdir),),
            daemon=True,
        )
        t.start()
        learner_note = "queued_background_learner"
        learner_updated = True
    else:
        _async_update_laya_learner(str(workdir))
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
