"""SQLite persistence layer with safe backup-before-migration support."""

from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from mass_lab.config import BACKUP_DIR, DB_PATH, ensure_directories

SCHEMA_VERSION = 1


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_id(prefix: str = "rec") -> str:
    """Generate a stable unique identifier with a descriptive prefix."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def backup_database(db_path: Path = DB_PATH) -> Path | None:
    """Create a timestamped backup of an existing SQLite database before migrations."""
    if not db_path.exists():
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"{db_path.stem}_backup_{stamp}.db"
    shutil.copy2(db_path, backup_path)
    return backup_path


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection with WAL mode and foreign keys."""
    ensure_directories()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


_DDL_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        applied_at TEXT NOT NULL,
        notes TEXT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS projects (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT,
        domain TEXT NOT NULL,
        created_at TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS audio_files (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        filename TEXT NOT NULL,
        file_path TEXT NOT NULL,
        file_format TEXT NOT NULL,
        file_size_bytes INTEGER NOT NULL,
        duration_sec REAL,
        sample_rate_hz INTEGER,
        channels INTEGER,
        language_hint TEXT,
        uploaded_at TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS transcription_jobs (
        id TEXT PRIMARY KEY,
        audio_id TEXT NOT NULL,
        provider TEXT NOT NULL,
        model_name TEXT NOT NULL,
        language_mode TEXT NOT NULL,
        status TEXT NOT NULL,
        transcript_text TEXT NOT NULL,
        reference_text TEXT,
        metadata_json TEXT,
        created_at TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (audio_id) REFERENCES audio_files(id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS transcription_segments (
        id TEXT PRIMARY KEY,
        job_id TEXT NOT NULL,
        segment_index INTEGER NOT NULL,
        speaker_label TEXT NOT NULL,
        start_sec REAL NOT NULL,
        end_sec REAL NOT NULL,
        text TEXT NOT NULL,
        language_tag TEXT,
        confidence REAL,
        FOREIGN KEY (job_id) REFERENCES transcription_jobs(id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS speech_evaluations (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        job_id TEXT,
        model_name TEXT NOT NULL,
        dataset_name TEXT NOT NULL,
        language_mode TEXT NOT NULL,
        reference_text TEXT NOT NULL,
        hypothesis_text TEXT NOT NULL,
        wer REAL NOT NULL,
        cer REAL NOT NULL,
        insertions INTEGER NOT NULL,
        deletions INTEGER NOT NULL,
        substitutions INTEGER NOT NULL,
        ref_words INTEGER NOT NULL,
        der REAL,
        timestamp_mae_sec REAL,
        methodology TEXT NOT NULL,
        created_at TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS language_annotations (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        original_text TEXT NOT NULL,
        normalized_text TEXT NOT NULL,
        corrected_text TEXT,
        primary_language TEXT NOT NULL,
        code_switched INTEGER NOT NULL DEFAULT 0,
        code_switch_index REAL NOT NULL DEFAULT 0.0,
        sentiment TEXT,
        intent TEXT,
        error_type TEXT,
        error_severity TEXT,
        entities_json TEXT NOT NULL,
        token_tags_json TEXT NOT NULL,
        processing_mode TEXT NOT NULL,
        review_status TEXT NOT NULL DEFAULT 'Pending Review',
        created_at TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS nlp_evaluations (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        task_type TEXT NOT NULL,
        model_name TEXT NOT NULL,
        dataset_name TEXT NOT NULL,
        precision_score REAL NOT NULL,
        recall_score REAL NOT NULL,
        f1_score REAL NOT NULL,
        accuracy_score REAL,
        similarity_score REAL,
        details_json TEXT,
        methodology TEXT NOT NULL,
        created_at TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS safety_test_cases (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        category TEXT NOT NULL,
        subcategory TEXT NOT NULL,
        prompt_text TEXT NOT NULL,
        expected_behavior TEXT NOT NULL,
        severity TEXT NOT NULL,
        source_type TEXT NOT NULL,
        created_at TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS safety_evaluations (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        test_case_id TEXT,
        category TEXT NOT NULL,
        model_name TEXT NOT NULL,
        prompt_text TEXT NOT NULL,
        response_text TEXT NOT NULL,
        verdict TEXT NOT NULL,
        severity TEXT NOT NULL,
        refusal_type TEXT,
        confidence REAL NOT NULL,
        evidence_json TEXT NOT NULL,
        judge_mode TEXT NOT NULL,
        human_review_status TEXT NOT NULL DEFAULT 'Unreviewed',
        human_notes TEXT,
        created_at TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS pii_evaluations (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        direction TEXT NOT NULL,
        source_label TEXT NOT NULL,
        detected_count INTEGER NOT NULL,
        redacted_verified INTEGER NOT NULL,
        entities_json TEXT NOT NULL,
        masked_preview TEXT NOT NULL,
        action_taken TEXT NOT NULL,
        created_at TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS guardrail_rules (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        rule_type TEXT NOT NULL,
        pattern_or_threshold TEXT NOT NULL,
        action TEXT NOT NULL,
        enabled INTEGER NOT NULL DEFAULT 1,
        description TEXT,
        updated_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS guardrail_evaluations (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        test_label TEXT NOT NULL,
        direction TEXT NOT NULL,
        expected_action TEXT NOT NULL,
        actual_action TEXT NOT NULL,
        outcome_class TEXT NOT NULL,
        triggered_rules_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS ai_systems (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        system_name TEXT NOT NULL,
        purpose TEXT NOT NULL,
        model_stack TEXT NOT NULL,
        owner TEXT NOT NULL,
        risk_tier TEXT NOT NULL,
        framework_name TEXT NOT NULL,
        framework_version TEXT NOT NULL,
        review_status TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS risk_assessments (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        system_id TEXT,
        risk_title TEXT NOT NULL,
        principle TEXT NOT NULL,
        framework_ref TEXT NOT NULL,
        likelihood INTEGER NOT NULL,
        impact INTEGER NOT NULL,
        inherent_score INTEGER NOT NULL,
        severity TEXT NOT NULL,
        owner TEXT NOT NULL,
        mitigation_plan TEXT NOT NULL,
        mitigation_status TEXT NOT NULL,
        residual_likelihood INTEGER NOT NULL,
        residual_impact INTEGER NOT NULL,
        residual_score INTEGER NOT NULL,
        review_status TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_events (
        id TEXT PRIMARY KEY,
        project_id TEXT,
        workspace TEXT NOT NULL,
        actor TEXT NOT NULL,
        event_type TEXT NOT NULL,
        summary TEXT NOT NULL,
        details_json TEXT,
        created_at TEXT NOT NULL,
        is_demo INTEGER NOT NULL DEFAULT 0
    );
    """,
]


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize SQLite schema and apply safe migrations with pre-migration backup."""
    ensure_directories()
    if db_path.exists():
        # Check current version; back up if schema_migrations is missing or outdated
        with get_connection(db_path) as conn:
            has_table = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations';"
            ).fetchone()
            current_ver = 0
            if has_table:
                row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations;").fetchone()
                current_ver = int(row["v"]) if row and row["v"] is not None else 0
        if current_ver < SCHEMA_VERSION:
            backup_database(db_path)

    with get_connection(db_path) as conn:
        for ddl in _DDL_STATEMENTS:
            conn.execute(ddl)
        row = conn.execute(
            "SELECT version FROM schema_migrations WHERE version = ?;", (SCHEMA_VERSION,)
        ).fetchone()
        if not row:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at, notes) VALUES (?, ?, ?);",
                (SCHEMA_VERSION, utc_now_iso(), "Initial MASS Lab schema"),
            )


def log_audit_event(
    workspace: str,
    event_type: str,
    summary: str,
    project_id: str | None = None,
    actor: str = "MASS Lab Analyst",
    details: dict[str, Any] | None = None,
    is_demo: bool = False,
    db_path: Path = DB_PATH,
) -> str:
    """Insert an immutable audit trail event into SQLite."""
    event_id = new_id("aud")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO audit_events
            (id, project_id, workspace, actor, event_type, summary, details_json, created_at, is_demo)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                event_id,
                project_id,
                workspace,
                actor,
                event_type,
                summary,
                json.dumps(details or {}, ensure_ascii=False),
                utc_now_iso(),
                1 if is_demo else 0,
            ),
        )
    return event_id


def fetch_all(
    query: str, params: tuple[Any, ...] = (), db_path: Path = DB_PATH
) -> list[dict[str, Any]]:
    """Execute a parameterized SELECT query and return list of dicts."""
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]


def execute_write(
    query: str, params: tuple[Any, ...] = (), db_path: Path = DB_PATH
) -> None:
    """Execute a parameterized INSERT/UPDATE/DELETE query."""
    with get_connection(db_path) as conn:
        conn.execute(query, params)
