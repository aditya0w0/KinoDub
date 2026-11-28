"""SQLite persistence layer (WAL mode) for jobs, stages, logs, glossary, and runtime state."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


PIPELINE_STAGE_ORDER: list[str] = [
    "download",
    "audio_extraction",
    "audio_preprocessing",
    "vad",
    "source_separation",
    "asr",
    "diarization",
    "alignment",
    "translation",
    "subtitle_generation",
    "export",
    "dubbing",
    "hardsub_render",
]


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    current_stage TEXT,
    progress_pct REAL NOT NULL DEFAULT 0.0,
    config_json TEXT NOT NULL DEFAULT '{}',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT,
    active_model TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    require_human_review INTEGER NOT NULL DEFAULT 1,
    hardsub_mode TEXT NOT NULL DEFAULT 'id',
    hardsub_style_json TEXT,
    hardsub_output_path TEXT,
    review_approved INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    seq_index INTEGER NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    zh_text TEXT NOT NULL DEFAULT '',
    id_text TEXT NOT NULL DEFAULT '',
    speaker TEXT,
    character_id TEXT,
    speaker_confidence REAL,
    is_overlap INTEGER NOT NULL DEFAULT 0,
    emotion TEXT,
    emotion_meta_json TEXT NOT NULL DEFAULT '{}',
    dub_audio_path TEXT,
    is_uncertain INTEGER NOT NULL DEFAULT 0,
    bleed_suspected INTEGER NOT NULL DEFAULT 0,
    edited INTEGER NOT NULL DEFAULT 0,
    asr_candidates_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_segments_job_seq ON segments(job_id, seq_index);

CREATE TABLE IF NOT EXISTS job_stages (
    job_id TEXT NOT NULL,
    stage_name TEXT NOT NULL,
    stage_order INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    model_used TEXT,
    output_path TEXT,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT,
    started_at TEXT,
    completed_at TEXT,
    PRIMARY KEY (job_id, stage_name),
    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS job_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    stage_name TEXT,
    level TEXT NOT NULL DEFAULT 'INFO',
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_job_logs_job_id ON job_logs(job_id, id);

CREATE TABLE IF NOT EXISTS glossary_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT,
    source_zh TEXT NOT NULL,
    target_id TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'character_name',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_glossary_job ON glossary_entries(job_id);

CREATE TABLE IF NOT EXISTS runtime_state (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS publish_accounts (
    id TEXT PRIMARY KEY,
    platform TEXT NOT NULL CHECK(platform IN ('instagram', 'facebook', 'x')),
    label TEXT NOT NULL,
    credentials_json TEXT NOT NULL DEFAULT '{}',
    enabled INTEGER NOT NULL DEFAULT 1,
    last_tested_at TEXT,
    last_test_ok INTEGER,
    last_test_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS publish_history (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    account_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    account_label TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'queued',
    caption TEXT NOT NULL DEFAULT '',
    post_id TEXT,
    post_url TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_publish_history_job ON publish_history(job_id, created_at DESC);

CREATE TABLE IF NOT EXISTS characters (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    speaking_style TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT 'zh',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS character_embeddings (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_version TEXT NOT NULL DEFAULT 'v1',
    embedding_json TEXT NOT NULL,
    dim INTEGER NOT NULL,
    source_job_id TEXT,
    quality_score REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (character_id) REFERENCES characters(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_char_emb_char ON character_embeddings(character_id, embedding_model);

CREATE TABLE IF NOT EXISTS character_references (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    audio_path TEXT NOT NULL,
    source_job_id TEXT,
    source_type TEXT NOT NULL DEFAULT 'original',
    duration_sec REAL NOT NULL DEFAULT 0.0,
    snr_db REAL NOT NULL DEFAULT 0.0,
    quality_score REAL NOT NULL DEFAULT 0.0,
    transcript TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (character_id) REFERENCES characters(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_char_ref_char ON character_references(character_id, quality_score DESC);

CREATE TABLE IF NOT EXISTS episode_speakers (
    job_id TEXT NOT NULL,
    speaker_id TEXT NOT NULL,
    character_id TEXT,
    embedding_model TEXT,
    embedding_json TEXT,
    match_confidence REAL,
    match_status TEXT NOT NULL DEFAULT 'unassigned',
    turn_count INTEGER NOT NULL DEFAULT 0,
    total_duration_sec REAL NOT NULL DEFAULT 0.0,
    reference_audio_path TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (job_id, speaker_id),
    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE,
    FOREIGN KEY (character_id) REFERENCES characters(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS voice_profiles (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    tts_model TEXT NOT NULL,
    reference_id TEXT,
    reference_audio_path TEXT,
    language TEXT NOT NULL DEFAULT 'id',
    config_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (character_id) REFERENCES characters(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_voice_profiles_char ON voice_profiles(character_id);
"""


class Database:
    """Thread- and multi-process-safe SQLite repository using WAL mode."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # Safe additive migrations for existing SQLite databases
            existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
            migrations = [
                ("require_human_review", "ALTER TABLE jobs ADD COLUMN require_human_review INTEGER NOT NULL DEFAULT 1"),
                ("hardsub_mode", "ALTER TABLE jobs ADD COLUMN hardsub_mode TEXT NOT NULL DEFAULT 'id'"),
                ("hardsub_style_json", "ALTER TABLE jobs ADD COLUMN hardsub_style_json TEXT"),
                ("hardsub_output_path", "ALTER TABLE jobs ADD COLUMN hardsub_output_path TEXT"),
                ("review_approved", "ALTER TABLE jobs ADD COLUMN review_approved INTEGER NOT NULL DEFAULT 0"),
            ]
            for col_name, alter_sql in migrations:
                if col_name not in existing_cols:
                    conn.execute(alter_sql)

            existing_seg_cols = {row["name"] for row in conn.execute("PRAGMA table_info(segments)").fetchall()}
            seg_migrations = [
                ("character_id", "ALTER TABLE segments ADD COLUMN character_id TEXT"),
                ("speaker_confidence", "ALTER TABLE segments ADD COLUMN speaker_confidence REAL"),
                ("is_overlap", "ALTER TABLE segments ADD COLUMN is_overlap INTEGER NOT NULL DEFAULT 0"),
                ("emotion_meta_json", "ALTER TABLE segments ADD COLUMN emotion_meta_json TEXT NOT NULL DEFAULT '{}'"),
                ("dub_audio_path", "ALTER TABLE segments ADD COLUMN dub_audio_path TEXT"),
            ]
            for col_name, alter_sql in seg_migrations:
                if col_name not in existing_seg_cols:
                    conn.execute(alter_sql)

            # Backfill download & dubbing stages for any legacy jobs and keep stage_order aligned
            existing_jobs = [r["id"] for r in conn.execute("SELECT id FROM jobs").fetchall()]
            for jid in existing_jobs:
                for idx, st_name in enumerate(PIPELINE_STAGE_ORDER):
                    default_status = "skipped" if st_name in ("download", "dubbing") else "pending"
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO job_stages (job_id, stage_name, stage_order, status)
                        VALUES (?, ?, ?, ?)
                        """,
                        (jid, st_name, idx, default_status),
                    )
                    conn.execute(
                        "UPDATE job_stages SET stage_order = ? WHERE job_id = ? AND stage_name = ?",
                        (idx, jid, st_name),
                    )

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------

    def create_job(
        self,
        *,
        filename: str,
        config: dict[str, Any],
        metadata: dict[str, Any] | None = None,
        job_id: str | None = None,
        require_human_review: bool | None = None,
        hardsub_mode: str | None = None,
    ) -> dict[str, Any]:
        jid = job_id or uuid.uuid4().hex[:12]
        now = utc_now()
        req_review = (
            bool(require_human_review)
            if require_human_review is not None
            else bool(config.get("require_human_review", True))
        )
        hs_mode = str(hardsub_mode if hardsub_mode is not None else config.get("hardsub_mode", "id"))
        if hs_mode not in ("none", "id", "bilingual"):
            hs_mode = "id"
        merged_cfg = {**config, "require_human_review": req_review, "hardsub_mode": hs_mode}
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, filename, status, config_json, metadata_json,
                    require_human_review, hardsub_mode, review_approved,
                    created_at, updated_at
                )
                VALUES (?, ?, 'queued', ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    jid,
                    filename,
                    json.dumps(merged_cfg, ensure_ascii=False),
                    json.dumps(metadata or {}, ensure_ascii=False),
                    1 if req_review else 0,
                    hs_mode,
                    now,
                    now,
                ),
            )
            for idx, stage in enumerate(PIPELINE_STAGE_ORDER):
                conn.execute(
                    """
                    INSERT INTO job_stages (job_id, stage_name, stage_order, status)
                    VALUES (?, ?, ?, 'pending')
                    """,
                    (jid, stage, idx),
                )
        return self.get_job(jid)  # type: ignore[return-value]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            stages = conn.execute(
                "SELECT * FROM job_stages WHERE job_id = ? ORDER BY stage_order ASC",
                (job_id,),
            ).fetchall()
            pub_rows = conn.execute(
                "SELECT * FROM publish_history WHERE job_id = ? ORDER BY created_at DESC LIMIT 20",
                (job_id,),
            ).fetchall()
            job = self._row_to_job(row, stages)
            job["publish_history"] = [dict(p) for p in pub_rows]
            return job

    def list_jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            result = []
            for row in rows:
                stages = conn.execute(
                    "SELECT * FROM job_stages WHERE job_id = ? ORDER BY stage_order ASC",
                    (row["id"],),
                ).fetchall()
                pub_rows = conn.execute(
                    "SELECT * FROM publish_history WHERE job_id = ? ORDER BY created_at DESC LIMIT 10",
                    (row["id"],),
                ).fetchall()
                job = self._row_to_job(row, stages)
                job["publish_history"] = [dict(p) for p in pub_rows]
                result.append(job)
            return result

    def get_dashboard_stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            counts = {
                r["status"]: r["cnt"]
                for r in conn.execute("SELECT status, COUNT(*) AS cnt FROM jobs GROUP BY status").fetchall()
            }
            active_row = conn.execute(
                "SELECT * FROM jobs WHERE status IN ('running', 'rendering_hardsub') ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            active_job = None
            if active_row:
                stages = conn.execute(
                    "SELECT * FROM job_stages WHERE job_id = ? ORDER BY stage_order ASC",
                    (active_row["id"],),
                ).fetchall()
                active_job = self._row_to_job(active_row, stages)

            total = sum(counts.values())
            return {
                "total_jobs": total,
                "queued_jobs": counts.get("queued", 0),
                "running_jobs": counts.get("running", 0) + counts.get("rendering_hardsub", 0),
                "awaiting_review_jobs": counts.get("awaiting_review", 0),
                "rendering_hardsub_jobs": counts.get("rendering_hardsub", 0),
                "completed_jobs": counts.get("completed", 0),
                "failed_jobs": counts.get("failed", 0),
                "cancelled_jobs": counts.get("cancelled", 0),
                "active_job": active_job,
            }

    def claim_next_queued_job(self) -> dict[str, Any] | None:
        """Atomically claim the oldest queued (or approved rendering_hardsub) job for the single GPU worker."""
        now = utc_now()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            running = conn.execute("SELECT id FROM jobs WHERE status = 'running' LIMIT 1").fetchone()
            if running:
                return None
            # Prioritize approved rendering_hardsub jobs ready to burn in, then queued jobs
            row = conn.execute(
                """
                SELECT id, status FROM jobs
                WHERE status IN ('rendering_hardsub', 'queued') AND cancel_requested = 0
                ORDER BY CASE status WHEN 'rendering_hardsub' THEN 0 ELSE 1 END, created_at ASC
                LIMIT 1
                """
            ).fetchone()
            if not row:
                return None
            jid = row["id"]
            next_status = "rendering_hardsub" if row["status"] == "rendering_hardsub" else "running"
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, started_at = COALESCE(started_at, ?), updated_at = ?, error_message = NULL
                WHERE id = ?
                """,
                (next_status, now, now, jid),
            )
        return self.get_job(jid)

    def recover_interrupted_jobs(self) -> list[str]:
        """Re-queue jobs left in 'running' state after an unexpected worker crash/restart."""
        now = utc_now()
        recovered: list[str] = []
        with self.connect() as conn:
            rows = conn.execute("SELECT id FROM jobs WHERE status = 'running'").fetchall()
            for r in rows:
                jid = r["id"]
                recovered.append(jid)
                conn.execute(
                    "UPDATE jobs SET status = 'queued', active_model = NULL, updated_at = ? WHERE id = ?",
                    (now, jid),
                )
                conn.execute(
                    "UPDATE job_stages SET status = 'pending', error_message = NULL WHERE job_id = ? AND status = 'running'",
                    (jid,),
                )
        return recovered

    def update_job(
        self,
        job_id: str,
        *,
        filename: str | None = None,
        status: str | None = None,
        current_stage: str | None = None,
        progress_pct: float | None = None,
        metadata: dict[str, Any] | None = None,
        error_message: str | None = ...,  # type: ignore[assignment]
        active_model: str | None = ...,  # type: ignore[assignment]
        completed: bool = False,
    ) -> None:
        fields: list[str] = ["updated_at = ?"]
        params: list[Any] = [utc_now()]
        if filename is not None:
            fields.append("filename = ?")
            params.append(filename)
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if current_stage is not None:
            fields.append("current_stage = ?")
            params.append(current_stage)
        if progress_pct is not None:
            fields.append("progress_pct = ?")
            params.append(round(float(progress_pct), 2))
        if metadata is not None:
            fields.append("metadata_json = ?")
            params.append(json.dumps(metadata, ensure_ascii=False))
        if error_message is not ...:
            fields.append("error_message = ?")
            params.append(error_message)
        if active_model is not ...:
            fields.append("active_model = ?")
            params.append(active_model)
        if completed:
            fields.append("completed_at = ?")
            params.append(utc_now())

        params.append(job_id)
        with self.connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?", params)

    def request_cancel(self, job_id: str) -> dict[str, Any] | None:
        now = utc_now()
        with self.connect() as conn:
            row = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            if row["status"] == "queued":
                conn.execute(
                    "UPDATE jobs SET status = 'cancelled', cancel_requested = 1, updated_at = ? WHERE id = ?",
                    (now, job_id),
                )
            elif row["status"] in ("running", "rendering_hardsub"):
                conn.execute(
                    "UPDATE jobs SET cancel_requested = 1, updated_at = ? WHERE id = ?",
                    (now, job_id),
                )
        return self.get_job(job_id)

    def is_cancel_requested(self, job_id: str) -> bool:
        with self.connect() as conn:
            row = conn.execute("SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return bool(row and row["cancel_requested"])

    def retry_job(self, job_id: str, *, from_stage: str | None = None) -> dict[str, Any] | None:
        """
        Re-queue a failed/cancelled/completed/awaiting_review job.
        - If `from_stage` is provided, resets that stage and all downstream stages.
        - If the job has failed/running stages, resumes from the first failed/running stage.
        - If the job is completed/awaiting_review (no failed stages), re-runs the full processing
          pipeline from `audio_extraction` (preserving an already-completed `download` stage) and
          resets `review_approved = 0`.
        """
        now = utc_now()
        with self.connect() as conn:
            row = conn.execute("SELECT id, status FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            reset_review = False
            if from_stage and from_stage in PIPELINE_STAGE_ORDER:
                order = PIPELINE_STAGE_ORDER.index(from_stage)
                conn.execute(
                    """
                    UPDATE job_stages
                    SET status = 'pending', error_message = NULL, started_at = NULL, completed_at = NULL
                    WHERE job_id = ? AND stage_order >= ?
                    """,
                    (job_id, order),
                )
                reset_review = order <= PIPELINE_STAGE_ORDER.index("export")
            else:
                failed_or_running = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM job_stages WHERE job_id = ? AND status IN ('failed', 'running')",
                    (job_id,),
                ).fetchone()["cnt"]
                if failed_or_running > 0:
                    conn.execute(
                        """
                        UPDATE job_stages
                        SET status = 'pending', error_message = NULL, started_at = NULL, completed_at = NULL
                        WHERE job_id = ? AND status IN ('failed', 'running')
                        """,
                        (job_id,),
                    )
                else:
                    # Full pipeline re-run (keep 'download' if already completed/skipped so we don't re-download)
                    dl_row = conn.execute(
                        "SELECT status FROM job_stages WHERE job_id = ? AND stage_name = 'download'",
                        (job_id,),
                    ).fetchone()
                    start_stage = (
                        "audio_extraction"
                        if dl_row and dl_row["status"] in ("completed", "skipped")
                        else "download"
                    )
                    order = PIPELINE_STAGE_ORDER.index(start_stage)
                    conn.execute(
                        """
                        UPDATE job_stages
                        SET status = 'pending', error_message = NULL, started_at = NULL, completed_at = NULL
                        WHERE job_id = ? AND stage_order >= ?
                        """,
                        (job_id, order),
                    )
                    reset_review = True
            conn.execute(
                """
                UPDATE jobs
                SET status = 'queued', cancel_requested = 0, error_message = NULL,
                    active_model = NULL, progress_pct = 0.0,
                    review_approved = CASE WHEN ? THEN 0 ELSE review_approved END,
                    updated_at = ?, completed_at = NULL
                WHERE id = ?
                """,
                (1 if reset_review else 0, now, job_id),
            )
        return self.get_job(job_id)

    def delete_job(self, job_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Stages
    # ------------------------------------------------------------------

    def update_stage(
        self,
        job_id: str,
        stage_name: str,
        *,
        status: str,
        model_used: str | None = None,
        output_path: str | None = None,
        metrics: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        now = utc_now()
        fields = ["status = ?"]
        params: list[Any] = [status]

        if status == "running":
            fields.append("started_at = ?")
            params.append(now)
            fields.append("error_message = NULL")
        elif status in ("completed", "skipped", "failed"):
            fields.append("completed_at = ?")
            params.append(now)

        if model_used is not None:
            fields.append("model_used = ?")
            params.append(model_used)
        if output_path is not None:
            fields.append("output_path = ?")
            params.append(output_path)
        if metrics is not None:
            fields.append("metrics_json = ?")
            params.append(json.dumps(metrics, ensure_ascii=False))
        if error_message is not None:
            fields.append("error_message = ?")
            params.append(error_message)

        params.extend([job_id, stage_name])
        with self.connect() as conn:
            conn.execute(
                f"UPDATE job_stages SET {', '.join(fields)} WHERE job_id = ? AND stage_name = ?",
                params,
            )

    def get_stage(self, job_id: str, stage_name: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM job_stages WHERE job_id = ? AND stage_name = ?",
                (job_id, stage_name),
            ).fetchone()
            return self._row_to_stage(row) if row else None

    # ------------------------------------------------------------------
    # Logs
    # ------------------------------------------------------------------

    def add_log(self, job_id: str, message: str, *, stage_name: str | None = None, level: str = "INFO") -> dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO job_logs (job_id, stage_name, level, message, created_at) VALUES (?, ?, ?, ?, ?)",
                (job_id, stage_name, level, message, now),
            )
            log_id = cur.lastrowid
        return {
            "id": log_id,
            "job_id": job_id,
            "stage_name": stage_name,
            "level": level,
            "message": message,
            "created_at": now,
        }

    def get_logs(self, job_id: str, *, after_id: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if after_id <= 0:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM job_logs WHERE job_id = ? ORDER BY id DESC LIMIT ?
                    ) sub ORDER BY id ASC
                    """,
                    (job_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM job_logs WHERE job_id = ? AND id > ? ORDER BY id ASC LIMIT ?",
                    (job_id, after_id, limit),
                ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Glossary
    # ------------------------------------------------------------------

    def list_glossary(self, job_id: str | None = None, include_global: bool = True) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if job_id is None:
                rows = conn.execute(
                    "SELECT * FROM glossary_entries WHERE job_id IS NULL ORDER BY category, source_zh"
                ).fetchall()
            elif include_global:
                rows = conn.execute(
                    "SELECT * FROM glossary_entries WHERE job_id IS NULL OR job_id = ? ORDER BY job_id IS NULL, category, source_zh",
                    (job_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM glossary_entries WHERE job_id = ? ORDER BY category, source_zh",
                    (job_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def create_glossary_entry(
        self,
        *,
        source_zh: str,
        target_id: str,
        category: str = "character_name",
        notes: str = "",
        job_id: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO glossary_entries (job_id, source_zh, target_id, category, notes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (job_id, source_zh.strip(), target_id.strip(), category.strip(), notes.strip(), now, now),
            )
            entry_id = cur.lastrowid
            row = conn.execute("SELECT * FROM glossary_entries WHERE id = ?", (entry_id,)).fetchone()
            return dict(row)

    def update_glossary_entry(
        self,
        entry_id: int,
        *,
        source_zh: str | None = None,
        target_id: str | None = None,
        category: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any] | None:
        fields = ["updated_at = ?"]
        params: list[Any] = [utc_now()]
        if source_zh is not None:
            fields.append("source_zh = ?")
            params.append(source_zh.strip())
        if target_id is not None:
            fields.append("target_id = ?")
            params.append(target_id.strip())
        if category is not None:
            fields.append("category = ?")
            params.append(category.strip())
        if notes is not None:
            fields.append("notes = ?")
            params.append(notes.strip())
        params.append(entry_id)
        with self.connect() as conn:
            conn.execute(f"UPDATE glossary_entries SET {', '.join(fields)} WHERE id = ?", params)
            row = conn.execute("SELECT * FROM glossary_entries WHERE id = ?", (entry_id,)).fetchone()
            return dict(row) if row else None

    def delete_glossary_entry(self, entry_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM glossary_entries WHERE id = ?", (entry_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Runtime State (cross-process bridge between Worker and API)
    # ------------------------------------------------------------------

    def set_runtime_state(self, key: str, value: dict[str, Any]) -> None:
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO runtime_state (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, json.dumps(value, ensure_ascii=False), now),
            )

    def get_runtime_state(self, key: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT value_json, updated_at FROM runtime_state WHERE key = ?", (key,)).fetchone()
            if not row:
                return None
            data = json.loads(row["value_json"])
            data["_updated_at"] = row["updated_at"]
            return data

    # ------------------------------------------------------------------
    # Publish Accounts & History (Instagram / Facebook Pages / X)
    # ------------------------------------------------------------------

    def list_publish_accounts(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM publish_accounts ORDER BY platform ASC, created_at ASC"
            ).fetchall()
            return [self._row_to_publish_account(r) for r in rows]

    def get_publish_account(self, account_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM publish_accounts WHERE id = ?",
                (account_id,),
            ).fetchone()
            return self._row_to_publish_account(row) if row else None

    def upsert_publish_account(
        self,
        *,
        platform: str,
        label: str,
        credentials: dict[str, Any],
        enabled: bool = True,
        account_id: str | None = None,
    ) -> dict[str, Any]:
        aid = account_id or uuid.uuid4().hex[:12]
        now = utc_now()
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT id, credentials_json FROM publish_accounts WHERE id = ?",
                (aid,),
            ).fetchone()
            if existing:
                # Merge non-empty incoming credentials with existing ones so editing label doesn't wipe secrets
                prev_creds = json.loads(existing["credentials_json"] or "{}")
                merged = {**prev_creds}
                for k, v in credentials.items():
                    if v is not None and str(v).strip() != "":
                        merged[k] = str(v).strip()
                conn.execute(
                    """
                    UPDATE publish_accounts
                    SET platform = ?, label = ?, credentials_json = ?, enabled = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        platform,
                        label.strip(),
                        json.dumps(merged, ensure_ascii=False),
                        1 if enabled else 0,
                        now,
                        aid,
                    ),
                )
            else:
                clean_creds = {
                    k: str(v).strip()
                    for k, v in credentials.items()
                    if v is not None and str(v).strip() != ""
                }
                conn.execute(
                    """
                    INSERT INTO publish_accounts (
                        id, platform, label, credentials_json, enabled, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        aid,
                        platform,
                        label.strip(),
                        json.dumps(clean_creds, ensure_ascii=False),
                        1 if enabled else 0,
                        now,
                        now,
                    ),
                )
        return self.get_publish_account(aid)  # type: ignore[return-value]

    def update_publish_account_test(self, account_id: str, *, ok: bool, message: str) -> dict[str, Any] | None:
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE publish_accounts
                SET last_tested_at = ?, last_test_ok = ?, last_test_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (now, 1 if ok else 0, message[:500], now, account_id),
            )
        return self.get_publish_account(account_id)

    def delete_publish_account(self, account_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM publish_accounts WHERE id = ?", (account_id,))
            return cur.rowcount > 0

    def create_publish_record(
        self,
        *,
        job_id: str,
        account_id: str,
        platform: str,
        account_label: str,
        caption: str,
        status: str = "queued",
    ) -> dict[str, Any]:
        rid = uuid.uuid4().hex[:12]
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO publish_history (
                    id, job_id, account_id, platform, account_label, status, caption, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (rid, job_id, account_id, platform, account_label, status, caption, now, now),
            )
            row = conn.execute("SELECT * FROM publish_history WHERE id = ?", (rid,)).fetchone()
            return dict(row)

    def update_publish_record(
        self,
        record_id: str,
        *,
        status: str | None = None,
        post_id: str | None = None,
        post_url: str | None = None,
        error_message: str | None = ...,  # type: ignore[assignment]
    ) -> dict[str, Any] | None:
        fields = ["updated_at = ?"]
        params: list[Any] = [utc_now()]
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if post_id is not None:
            fields.append("post_id = ?")
            params.append(post_id)
        if post_url is not None:
            fields.append("post_url = ?")
            params.append(post_url)
        if error_message is not ...:
            fields.append("error_message = ?")
            params.append(error_message)
        params.append(record_id)
        with self.connect() as conn:
            conn.execute(f"UPDATE publish_history SET {', '.join(fields)} WHERE id = ?", params)
            row = conn.execute("SELECT * FROM publish_history WHERE id = ?", (record_id,)).fetchone()
            return dict(row) if row else None

    def list_publish_history(self, job_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM publish_history WHERE job_id = ? ORDER BY created_at DESC",
                (job_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _row_to_publish_account(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "platform": row["platform"],
            "label": row["label"],
            "credentials": json.loads(row["credentials_json"] or "{}"),
            "enabled": bool(row["enabled"]),
            "last_tested_at": row["last_tested_at"],
            "last_test_ok": None if row["last_test_ok"] is None else bool(row["last_test_ok"]),
            "last_test_message": row["last_test_message"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_stage(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "stage_name": row["stage_name"],
            "stage_order": row["stage_order"],
            "status": row["status"],
            "model_used": row["model_used"],
            "output_path": row["output_path"],
            "metrics": json.loads(row["metrics_json"] or "{}"),
            "error_message": row["error_message"],
            "started_at": row["started_at"],
            "completed_at": row["completed_at"],
        }

    def approve_job_review(
        self,
        job_id: str,
        *,
        next_status: str,
        hardsub_mode: str | None = None,
        hardsub_style: dict[str, Any] | None = None,
        remove_watermark: bool | None = None,
    ) -> dict[str, Any] | None:
        """Mark a job's HITL review approved and transition to rendering_hardsub or completed."""
        now = utc_now()
        with self.connect() as conn:
            row = conn.execute("SELECT id, config_json, hardsub_mode FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            eff_mode = hardsub_mode if hardsub_mode in ("none", "id", "bilingual") else row["hardsub_mode"]
            cfg = json.loads(row["config_json"] or "{}")
            cfg["hardsub_mode"] = eff_mode
            if hardsub_style is not None:
                cfg["hardsub_style"] = hardsub_style
            if remove_watermark is not None:
                cfg["remove_watermark"] = bool(remove_watermark)
            completed_at = now if next_status == "completed" else None
            progress = 100.0 if next_status == "completed" else 90.0
            conn.execute(
                """
                UPDATE jobs
                SET review_approved = 1, status = ?, hardsub_mode = ?,
                    hardsub_style_json = COALESCE(?, hardsub_style_json),
                    config_json = ?, progress_pct = ?, error_message = NULL,
                    updated_at = ?, completed_at = ?
                WHERE id = ?
                """,
                (
                    next_status,
                    eff_mode,
                    json.dumps(hardsub_style, ensure_ascii=False) if hardsub_style is not None else None,
                    json.dumps(cfg, ensure_ascii=False),
                    progress,
                    now,
                    completed_at,
                    job_id,
                ),
            )
            if next_status == "rendering_hardsub":
                if bool(cfg.get("enable_dubbing", False)):
                    conn.execute(
                        """
                        UPDATE job_stages
                        SET status = 'pending', error_message = NULL, started_at = NULL, completed_at = NULL
                        WHERE job_id = ? AND stage_name = 'dubbing'
                        """,
                        (job_id,),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE job_stages
                        SET status = 'skipped', completed_at = ?
                        WHERE job_id = ? AND stage_name = 'dubbing' AND status = 'pending'
                        """,
                        (now, job_id),
                    )
                conn.execute(
                    """
                    UPDATE job_stages
                    SET status = 'pending', error_message = NULL, started_at = NULL, completed_at = NULL
                    WHERE job_id = ? AND stage_name = 'hardsub_render'
                    """,
                    (job_id,),
                )
            elif next_status == "completed":
                conn.execute(
                    """
                    UPDATE job_stages
                    SET status = 'skipped', completed_at = ?
                    WHERE job_id = ? AND stage_name IN ('dubbing', 'hardsub_render') AND status = 'pending'
                    """,
                    (now, job_id),
                )
        return self.get_job(job_id)

    def set_hardsub_output_path(self, job_id: str, output_path: str | None) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE jobs SET hardsub_output_path = ?, updated_at = ? WHERE id = ?",
                (output_path, utc_now(), job_id),
            )

    # ------------------------------------------------------------------
    # Segments (Atomic SQLite Persistence for HITL Editor)
    # ------------------------------------------------------------------

    def get_job_segments(self, job_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM segments WHERE job_id = ? ORDER BY seq_index ASC",
                (job_id,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                keys = r.keys()
                emo_raw = r["emotion_meta_json"] if "emotion_meta_json" in keys else "{}"
                try:
                    emo_meta = json.loads(emo_raw or "{}")
                except Exception:
                    emo_meta = {}
                out.append(
                    {
                        "id": r["id"],
                        "job_id": r["job_id"],
                        "seq_index": r["seq_index"],
                        "index": r["seq_index"],
                        "start_ms": r["start_ms"],
                        "end_ms": r["end_ms"],
                        "start_time": round(r["start_ms"] / 1000.0, 3),
                        "end_time": round(r["end_ms"] / 1000.0, 3),
                        "zh_text": r["zh_text"],
                        "id_text": r["id_text"],
                        "speaker": r["speaker"],
                        "character_id": r["character_id"] if "character_id" in keys else None,
                        "speaker_confidence": r["speaker_confidence"] if "speaker_confidence" in keys else None,
                        "is_overlap": bool(r["is_overlap"]) if "is_overlap" in keys else False,
                        "emotion": r["emotion"],
                        "emotion_meta": emo_meta,
                        "dub_audio_path": r["dub_audio_path"] if "dub_audio_path" in keys else None,
                        "is_uncertain": bool(r["is_uncertain"]),
                        "bleed_suspected": bool(r["bleed_suspected"]),
                        "edited": bool(r["edited"]),
                        "asr_candidates": json.loads(r["asr_candidates_json"] or "{}"),
                    }
                )
            return out

    def replace_job_segments(self, job_id: str, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Atomically replace all segments for a job inside a single SQLite transaction."""
        with self.connect() as conn:
            conn.execute("DELETE FROM segments WHERE job_id = ?", (job_id,))
            for idx, seg in enumerate(segments):
                cands = seg.get("asr_candidates") or seg.get("candidates") or {}
                emo_meta = seg.get("emotion_meta") or {}
                conn.execute(
                    """
                    INSERT INTO segments (
                        job_id, seq_index, start_ms, end_ms, zh_text, id_text,
                        speaker, character_id, speaker_confidence, is_overlap,
                        emotion, emotion_meta_json, dub_audio_path,
                        is_uncertain, bleed_suspected, edited, asr_candidates_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        idx,
                        int(seg["start_ms"]),
                        int(seg["end_ms"]),
                        str(seg.get("zh_text", seg.get("text_zh", ""))),
                        str(seg.get("id_text", seg.get("text_translated", ""))),
                        seg.get("speaker"),
                        seg.get("character_id"),
                        float(seg["speaker_confidence"]) if seg.get("speaker_confidence") is not None else None,
                        1 if seg.get("is_overlap", False) else 0,
                        seg.get("emotion"),
                        json.dumps(emo_meta, ensure_ascii=False),
                        seg.get("dub_audio_path"),
                        1 if seg.get("is_uncertain", seg.get("uncertain", False)) else 0,
                        1 if seg.get("bleed_suspected", False) else 0,
                        1 if seg.get("edited", False) else 0,
                        json.dumps(cands, ensure_ascii=False),
                    ),
                )
        return self.get_job_segments(job_id)

    def _row_to_job(self, row: sqlite3.Row, stages: list[sqlite3.Row]) -> dict[str, Any]:
        keys = row.keys()
        style_raw = row["hardsub_style_json"] if "hardsub_style_json" in keys else None
        return {
            "id": row["id"],
            "filename": row["filename"],
            "status": row["status"],
            "current_stage": row["current_stage"],
            "progress_pct": row["progress_pct"],
            "config": json.loads(row["config_json"] or "{}"),
            "metadata": json.loads(row["metadata_json"] or "{}"),
            "error_message": row["error_message"],
            "active_model": row["active_model"],
            "cancel_requested": bool(row["cancel_requested"]),
            "require_human_review": bool(row["require_human_review"]) if "require_human_review" in keys else True,
            "hardsub_mode": row["hardsub_mode"] if "hardsub_mode" in keys else "id",
            "hardsub_style": json.loads(style_raw) if style_raw else None,
            "hardsub_output_path": row["hardsub_output_path"] if "hardsub_output_path" in keys else None,
            "review_approved": bool(row["review_approved"]) if "review_approved" in keys else False,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "started_at": row["started_at"],
            "completed_at": row["completed_at"],
            "stages": [self._row_to_stage(s) for s in stages],
        }

    # ------------------------------------------------------------------
    # Persistent Character Registry (Characters, Embeddings, References, Episode Speakers, Voice Profiles)
    # ------------------------------------------------------------------

    def create_character(
        self,
        *,
        display_name: str,
        speaking_style: str = "",
        language: str = "zh",
        notes: str = "",
        character_id: str | None = None,
    ) -> dict[str, Any]:
        cid = character_id or f"char_{uuid.uuid4().hex[:10]}"
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO characters (id, display_name, speaking_style, language, notes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, display_name.strip(), speaking_style.strip(), language.strip() or "zh", notes.strip(), now, now),
            )
        return self.get_character(cid)  # type: ignore[return-value]

    def get_character(self, character_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM characters WHERE id = ?", (character_id,)).fetchone()
            if not row:
                return None
            embs = conn.execute(
                "SELECT * FROM character_embeddings WHERE character_id = ? ORDER BY quality_score DESC, created_at DESC",
                (character_id,),
            ).fetchall()
            refs = conn.execute(
                "SELECT * FROM character_references WHERE character_id = ? ORDER BY quality_score DESC, created_at DESC",
                (character_id,),
            ).fetchall()
            vps = conn.execute(
                "SELECT * FROM voice_profiles WHERE character_id = ? ORDER BY updated_at DESC",
                (character_id,),
            ).fetchall()
            data = dict(row)
            data["embeddings"] = [
                {**dict(e), "embedding": json.loads(e["embedding_json"] or "[]")}
                for e in embs
            ]
            data["references"] = [dict(r) for r in refs]
            data["voice_profiles"] = [
                {**dict(v), "config": json.loads(v["config_json"] or "{}")}
                for v in vps
            ]
            return data

    def list_characters(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT id FROM characters ORDER BY display_name ASC, created_at ASC").fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            c = self.get_character(r["id"])
            if c is not None:
                out.append(c)
        return out

    def update_character(
        self,
        character_id: str,
        *,
        display_name: str | None = None,
        speaking_style: str | None = None,
        language: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any] | None:
        fields = ["updated_at = ?"]
        params: list[Any] = [utc_now()]
        if display_name is not None:
            fields.append("display_name = ?")
            params.append(display_name.strip())
        if speaking_style is not None:
            fields.append("speaking_style = ?")
            params.append(speaking_style.strip())
        if language is not None:
            fields.append("language = ?")
            params.append(language.strip() or "zh")
        if notes is not None:
            fields.append("notes = ?")
            params.append(notes.strip())
        params.append(character_id)
        with self.connect() as conn:
            conn.execute(f"UPDATE characters SET {', '.join(fields)} WHERE id = ?", params)
        return self.get_character(character_id)

    def delete_character(self, character_id: str) -> bool:
        with self.connect() as conn:
            conn.execute("UPDATE segments SET character_id = NULL WHERE character_id = ?", (character_id,))
            cur = conn.execute("DELETE FROM characters WHERE id = ?", (character_id,))
            return cur.rowcount > 0

    def merge_characters(self, source_character_id: str, target_character_id: str) -> dict[str, Any] | None:
        """Merge source character's embeddings, references, voice profiles, and episode mappings into target."""
        if source_character_id == target_character_id:
            return self.get_character(target_character_id)
        with self.connect() as conn:
            src = conn.execute("SELECT id FROM characters WHERE id = ?", (source_character_id,)).fetchone()
            tgt = conn.execute("SELECT id FROM characters WHERE id = ?", (target_character_id,)).fetchone()
            if not src or not tgt:
                return None
            now = utc_now()
            conn.execute(
                "UPDATE character_embeddings SET character_id = ? WHERE character_id = ?",
                (target_character_id, source_character_id),
            )
            conn.execute(
                "UPDATE character_references SET character_id = ? WHERE character_id = ?",
                (target_character_id, source_character_id),
            )
            conn.execute(
                "UPDATE voice_profiles SET character_id = ?, updated_at = ? WHERE character_id = ?",
                (target_character_id, now, source_character_id),
            )
            conn.execute(
                "UPDATE episode_speakers SET character_id = ?, updated_at = ? WHERE character_id = ?",
                (target_character_id, now, source_character_id),
            )
            conn.execute(
                "UPDATE segments SET character_id = ? WHERE character_id = ?",
                (target_character_id, source_character_id),
            )
            conn.execute("DELETE FROM characters WHERE id = ?", (source_character_id,))
            conn.execute("UPDATE characters SET updated_at = ? WHERE id = ?", (now, target_character_id))
        return self.get_character(target_character_id)

    def add_character_embedding(
        self,
        *,
        character_id: str,
        embedding_model: str,
        embedding: list[float],
        embedding_version: str = "v1",
        source_job_id: str | None = None,
        quality_score: float = 0.0,
    ) -> dict[str, Any]:
        eid = f"emb_{uuid.uuid4().hex[:10]}"
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO character_embeddings (
                    id, character_id, embedding_model, embedding_version, embedding_json, dim,
                    source_job_id, quality_score, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    character_id,
                    embedding_model,
                    embedding_version,
                    json.dumps(embedding),
                    len(embedding),
                    source_job_id,
                    float(quality_score),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM character_embeddings WHERE id = ?", (eid,)).fetchone()
            d = dict(row)
            d["embedding"] = json.loads(d["embedding_json"] or "[]")
            return d

    def list_character_embeddings(
        self,
        *,
        character_id: str | None = None,
        embedding_model: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if character_id is not None:
            clauses.append("character_id = ?")
            params.append(character_id)
        if embedding_model is not None:
            clauses.append("embedding_model = ?")
            params.append(embedding_model)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM character_embeddings {where} ORDER BY quality_score DESC, created_at DESC",
                params,
            ).fetchall()
            return [{**dict(r), "embedding": json.loads(r["embedding_json"] or "[]")} for r in rows]

    def add_character_reference(
        self,
        *,
        character_id: str,
        audio_path: str,
        source_job_id: str | None = None,
        source_type: str = "original",
        duration_sec: float = 0.0,
        snr_db: float = 0.0,
        quality_score: float = 0.0,
        transcript: str = "",
    ) -> dict[str, Any]:
        rid = f"ref_{uuid.uuid4().hex[:10]}"
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO character_references (
                    id, character_id, audio_path, source_job_id, source_type,
                    duration_sec, snr_db, quality_score, transcript, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    character_id,
                    audio_path,
                    source_job_id,
                    source_type,
                    float(duration_sec),
                    float(snr_db),
                    float(quality_score),
                    transcript,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM character_references WHERE id = ?", (rid,)).fetchone()
            return dict(row)

    def get_character_reference(self, reference_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM character_references WHERE id = ?", (reference_id,)).fetchone()
            return dict(row) if row else None

    def upsert_episode_speaker(
        self,
        *,
        job_id: str,
        speaker_id: str,
        character_id: str | None = None,
        embedding_model: str | None = None,
        embedding: list[float] | None = None,
        match_confidence: float | None = None,
        match_status: str = "unassigned",
        turn_count: int = 0,
        total_duration_sec: float = 0.0,
        reference_audio_path: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        emb_json = json.dumps(embedding) if embedding is not None else None
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO episode_speakers (
                    job_id, speaker_id, character_id, embedding_model, embedding_json,
                    match_confidence, match_status, turn_count, total_duration_sec, reference_audio_path, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, speaker_id) DO UPDATE SET
                    character_id = excluded.character_id,
                    embedding_model = COALESCE(excluded.embedding_model, episode_speakers.embedding_model),
                    embedding_json = COALESCE(excluded.embedding_json, episode_speakers.embedding_json),
                    match_confidence = excluded.match_confidence,
                    match_status = excluded.match_status,
                    turn_count = CASE WHEN excluded.turn_count > 0 THEN excluded.turn_count ELSE episode_speakers.turn_count END,
                    total_duration_sec = CASE WHEN excluded.total_duration_sec > 0 THEN excluded.total_duration_sec ELSE episode_speakers.total_duration_sec END,
                    reference_audio_path = COALESCE(excluded.reference_audio_path, episode_speakers.reference_audio_path),
                    updated_at = excluded.updated_at
                """,
                (
                    job_id,
                    speaker_id,
                    character_id,
                    embedding_model,
                    emb_json,
                    float(match_confidence) if match_confidence is not None else None,
                    match_status,
                    int(turn_count),
                    float(total_duration_sec),
                    reference_audio_path,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM episode_speakers WHERE job_id = ? AND speaker_id = ?",
                (job_id, speaker_id),
            ).fetchone()
            d = dict(row)
            d["embedding"] = json.loads(d["embedding_json"]) if d.get("embedding_json") else None
            return d

    def list_episode_speakers(self, job_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT es.*, c.display_name AS character_name, c.speaking_style AS speaking_style
                FROM episode_speakers es
                LEFT JOIN characters c ON c.id = es.character_id
                WHERE es.job_id = ?
                ORDER BY es.speaker_id ASC
                """,
                (job_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["embedding"] = json.loads(d["embedding_json"]) if d.get("embedding_json") else None
                out.append(d)
            return out

    def upsert_voice_profile(
        self,
        *,
        character_id: str,
        tts_model: str,
        reference_id: str | None = None,
        reference_audio_path: str | None = None,
        language: str = "id",
        config: dict[str, Any] | None = None,
        notes: str = "",
        profile_id: str | None = None,
    ) -> dict[str, Any]:
        pid = profile_id or f"vp_{uuid.uuid4().hex[:10]}"
        now = utc_now()
        cfg_json = json.dumps(config or {}, ensure_ascii=False)
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT id FROM voice_profiles WHERE id = ? OR (character_id = ? AND tts_model = ? AND language = ?)",
                (pid, character_id, tts_model, language),
            ).fetchone()
            if existing:
                pid = existing["id"]
                conn.execute(
                    """
                    UPDATE voice_profiles
                    SET reference_id = COALESCE(?, reference_id),
                        reference_audio_path = COALESCE(?, reference_audio_path),
                        config_json = ?,
                        notes = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (reference_id, reference_audio_path, cfg_json, notes.strip(), now, pid),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO voice_profiles (
                        id, character_id, tts_model, reference_id, reference_audio_path,
                        language, config_json, notes, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pid,
                        character_id,
                        tts_model,
                        reference_id,
                        reference_audio_path,
                        language,
                        cfg_json,
                        notes.strip(),
                        now,
                        now,
                    ),
                )
            row = conn.execute("SELECT * FROM voice_profiles WHERE id = ?", (pid,)).fetchone()
            d = dict(row)
            d["config"] = json.loads(d["config_json"] or "{}")
            return d

    def list_voice_profiles(self, character_id: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if character_id:
                rows = conn.execute(
                    "SELECT * FROM voice_profiles WHERE character_id = ? ORDER BY updated_at DESC",
                    (character_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM voice_profiles ORDER BY updated_at DESC").fetchall()
            return [{**dict(r), "config": json.loads(r["config_json"] or "{}")} for r in rows]
