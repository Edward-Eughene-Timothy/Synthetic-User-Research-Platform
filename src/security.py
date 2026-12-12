import logging
import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB hard upload cap
ALLOWED_RAG_EXTENSIONS = {".txt", ".md", ".csv", ".pdf"}
ALLOWED_SURVEY_EXTENSIONS = {".csv"}

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"gsk_[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{20,}"),
    re.compile(r"(?i)(bearer\s+)[0-9A-Za-z\-_.]{12,}"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret|password)\s*[=:]\s*['\"]?)([^\s'\",;}{]{6,})"),
)


def redact_secrets(text: str, extra_secrets: list[str] | None = None) -> str:
    """Scrub API keys, tokens, and configured env secrets before logging or surfacing errors."""
    if not text:
        return ""
    masked = str(text)
    secrets_to_hide = list(extra_secrets or [])
    for env_var in ("GEMINI_API_KEY", "GROQ_API_KEY"):
        val = os.getenv(env_var)
        if val and len(val) >= 6:
            secrets_to_hide.append(val)

    for sec in secrets_to_hide:
        if sec and sec in masked:
            masked = masked.replace(sec, "***REDACTED***")

    masked = _SECRET_PATTERNS[0].sub("***REDACTED_KEY***", masked)
    masked = _SECRET_PATTERNS[1].sub("***REDACTED_KEY***", masked)
    masked = _SECRET_PATTERNS[2].sub("***REDACTED_KEY***", masked)
    masked = _SECRET_PATTERNS[3].sub(r"\1***REDACTED***", masked)
    masked = _SECRET_PATTERNS[4].sub(r"\1***REDACTED***", masked)
    return masked


class RedactingLogFilter(logging.Filter):
    """Logging filter that redacts credentials in formatted log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def install_secret_log_filter() -> None:
    """Ensure root logger attaches RedactingLogFilter once without duplicating handlers."""
    root_logger = logging.getLogger()
    if not any(isinstance(f, RedactingLogFilter) for f in root_logger.filters):
        root_logger.addFilter(RedactingLogFilter())


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal and unsafe characters from uploaded filenames."""
    base = Path(str(filename or "")).name
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base).strip()
    return cleaned or "uploaded_file.txt"


def sanitize_user_text(raw: str, max_len: int = 4000) -> str:
    """Remove null/control bytes and enforce bounded input lengths."""
    if not raw:
        return ""
    cleaned = "".join(ch for ch in str(raw) if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    return cleaned.strip()[:max_len]


def validate_uploaded_file(
    filename: str,
    raw_bytes: bytes,
    allowed_extensions: set[str] | None = None,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> str:
    """
    Validate extension, non-empty payload, and size ceiling for user uploads.
    Returns sanitized safe filename or raises ValueError.
    """
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    allowed = allowed_extensions or ALLOWED_RAG_EXTENSIONS
    if ext not in allowed:
        raise ValueError(
            f"Unsupported file extension '{ext or 'none'}'. Allowed: {', '.join(sorted(allowed))}."
        )
    if not raw_bytes:
        raise ValueError(f"Uploaded file '{safe_name}' is empty.")
    if len(raw_bytes) > max_bytes:
        mb = max_bytes / (1024 * 1024)
        raise ValueError(f"Uploaded file '{safe_name}' exceeds {mb:.1f} MB limit.")
    return safe_name


def validate_environment(settings: Settings | None = None) -> dict:
    """Validate runtime configuration, URL schemes, bounds, and API key hygiene."""
    cfg = settings or get_settings()
    errors: list[str] = []
    warnings: list[str] = []

    if cfg.max_personas < 1 or cfg.max_personas > 10:
        errors.append(f"max_personas={cfg.max_personas} is outside safe bounds [1, 10].")
    if cfg.ollama_num_ctx < 512 or cfg.ollama_num_ctx > 32768:
        errors.append(f"OLLAMA_NUM_CTX={cfg.ollama_num_ctx} must be between 512 and 32768.")
    if not cfg.ollama_base_url.startswith(("http://", "https://")):
        errors.append("OLLAMA_BASE_URL must start with http:// or https://.")

    for label, key in (("GEMINI_API_KEY", cfg.gemini_api_key), ("GROQ_API_KEY", cfg.groq_api_key)):
        if key:
            low = key.strip().lower()
            if "your_" in low or "placeholder" in low or len(key.strip()) < 10:
                warnings.append(f"{label} looks like a placeholder or malformed key.")

    if not cfg.gemini_api_key and not cfg.groq_api_key:
        warnings.append("No cloud API keys configured; system relies on local Ollama or baseline mode.")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "providers_configured": {
            "gemini": bool(cfg.gemini_api_key),
            "groq": bool(cfg.groq_api_key),
            "ollama_url": cfg.ollama_base_url,
        },
    }


@contextmanager
def open_sqlite_connection(db_path: Path, timeout: float = 15.0) -> Iterator[sqlite3.Connection]:
    """
    Context manager opening a SQLite connection with busy_timeout, WAL mode,
    bounded transaction commit/rollback, and deterministic close on exit.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=timeout)
    try:
        conn.execute(f"PRAGMA busy_timeout = {int(timeout * 1000)}")
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        except sqlite3.OperationalError:
            pass
        with conn:
            yield conn
    finally:
        conn.close()


def verify_database_integrity(db_path: Path) -> dict:
    """Run SQLite PRAGMA integrity_check and return table counts."""
    if not db_path.exists():
        return {"exists": False, "integrity_ok": False, "details": "Database file does not exist."}
    with open_sqlite_connection(db_path) as conn:
        check = conn.execute("PRAGMA integrity_check").fetchone()
        integrity_ok = bool(check and str(check[0]).lower() == "ok")
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        counts = {}
        for tbl in tables:
            counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
    return {
        "exists": True,
        "integrity_ok": integrity_ok,
        "integrity_message": check[0] if check else "unknown",
        "table_counts": counts,
    }


def backup_database(db_path: Path, backup_dir: Path | None = None) -> Path:
    """Create a consistent online SQLite backup using sqlite3.Connection.backup()."""
    if not db_path.exists():
        raise FileNotFoundError(f"Cannot backup missing database: {db_path}")
    target_dir = backup_dir or (db_path.parent / "backups")
    target_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:18]
    backup_path = target_dir / f"{db_path.stem}_backup_{ts}.db"

    src_conn = sqlite3.connect(db_path, timeout=15.0)
    dst_conn = sqlite3.connect(backup_path, timeout=15.0)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return backup_path


def restore_database(backup_path: Path, db_path: Path) -> dict:
    """Verify backup integrity before atomically restoring it into db_path."""
    if not backup_path.exists():
        raise FileNotFoundError(f"Backup file not found: {backup_path}")
    integrity = verify_database_integrity(backup_path)
    if not integrity.get("integrity_ok"):
        raise ValueError(f"Refusing to restore corrupt SQLite backup: {integrity}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(backup_path, timeout=15.0)
    dst_conn = sqlite3.connect(db_path, timeout=15.0)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return verify_database_integrity(db_path)


def purge_old_records(
    retention_days: int,
    db_path: Path | None = None,
    output_dir: str = "data/experiments",
    dry_run: bool = False,
) -> dict:
    """
    Remove expired experiments and memory turns older than retention_days.
    Enforces retention_days >= 1 so all data cannot be wiped accidentally.
    """
    if retention_days < 1:
        raise ValueError("retention_days must be >= 1.")

    cutoff_dt = datetime.now(UTC) - timedelta(days=int(retention_days))
    cutoff_iso = cutoff_dt.isoformat()
    cutoff_sqlite = cutoff_dt.strftime("%Y-%m-%d %H:%M:%S")
    d_path = db_path or get_settings().db_path

    deleted_exps = 0
    deleted_mem = 0
    if d_path.exists():
        with open_sqlite_connection(d_path) as conn:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "experiments" in tables:
                if dry_run:
                    deleted_exps = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM experiments WHERE timestamp < ?", (cutoff_iso,)
                        ).fetchone()[0]
                    )
                else:
                    cur = conn.execute(
                        "DELETE FROM experiments WHERE timestamp < ?", (cutoff_iso,)
                    )
                    deleted_exps = max(cur.rowcount, 0)
            if "memory_turns" in tables:
                if dry_run:
                    deleted_mem = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM memory_turns WHERE created_at < ?",
                            (cutoff_sqlite,),
                        ).fetchone()[0]
                    )
                else:
                    cur = conn.execute(
                        "DELETE FROM memory_turns WHERE created_at < ?",
                        (cutoff_sqlite,),
                    )
                    deleted_mem = max(cur.rowcount, 0)

    deleted_json = 0
    out_dir = Path(output_dir)
    if out_dir.exists():
        for fp in out_dir.glob("experiment_*.json"):
            try:
                if datetime.fromtimestamp(fp.stat().st_mtime, tz=UTC) < cutoff_dt:
                    deleted_json += 1
                    if not dry_run:
                        fp.unlink(missing_ok=True)
            except OSError:
                continue

    return {
        "retention_days": retention_days,
        "dry_run": dry_run,
        "cutoff_iso": cutoff_iso,
        "experiments_removed": deleted_exps,
        "memory_turns_removed": deleted_mem,
        "json_files_removed": deleted_json,
    }
