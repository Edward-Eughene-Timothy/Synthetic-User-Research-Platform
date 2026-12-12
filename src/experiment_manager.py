import json
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path

from .calibration import VALID_SEGMENTS, resolve_segment_slot_counts
from .config import get_settings
from .security import open_sqlite_connection

logger = logging.getLogger(__name__)


def _ensure_experiments_table(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with open_sqlite_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                product TEXT NOT NULL,
                question TEXT NOT NULL,
                features_json TEXT NOT NULL,
                number_of_users INTEGER NOT NULL,
                status TEXT NOT NULL,
                result TEXT NOT NULL,
                payload_json TEXT,
                provenance_json TEXT
            )
            """
        )
        # Idempotent schema migration for pre-existing databases lacking provenance_json
        cols = {row[1] for row in conn.execute("PRAGMA table_info(experiments)").fetchall()}
        if "provenance_json" not in cols:
            conn.execute("ALTER TABLE experiments ADD COLUMN provenance_json TEXT")


def save_experiment(
    product: str,
    num_users: int,
    top_result: str,
    question: str = "What do you expect?",
    features: list[str] | None = None,
    output_dir: str = "data/experiments",
    db_path: Path | None = None,
    payload: dict | None = None,
    provenance: dict | None = None,
    status: str = "completed",
) -> dict:
    """Persist an experiment summary, payload, and provenance to both JSON and SQLite."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    now = datetime.now(UTC)
    exp_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    provenance_record = dict(provenance) if provenance else None
    if provenance_record is not None:
        provenance_record.setdefault("experiment_id", exp_id)

    record = {
        "experiment_id": exp_id,
        "timestamp": now.isoformat(),
        "product": product,
        "question": question,
        "features": features or [],
        "number_of_users": num_users,
        "status": status,
        "result": top_result,
        "payload": payload or {},
        "provenance": provenance_record,
    }
    filepath = out / f"experiment_{exp_id}.json"
    filepath.write_text(json.dumps(record, indent=2), encoding="utf-8")

    db_file = db_path or get_settings().db_path
    _ensure_experiments_table(db_file)
    with open_sqlite_connection(db_file) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO experiments
            (experiment_id, timestamp, product, question, features_json, number_of_users, status, result, payload_json, provenance_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["experiment_id"],
                record["timestamp"],
                record["product"],
                record["question"],
                json.dumps(record["features"]),
                record["number_of_users"],
                record["status"],
                record["result"],
                json.dumps(record["payload"]),
                json.dumps(record["provenance"]) if record["provenance"] is not None else None,
            ),
        )
    return record


def _safe_json_loads(raw: str | None, fallback: object) -> object:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("Corrupt JSON column in experiments table: %s", exc)
        return fallback


def load_all_experiments(
    output_dir: str = "data/experiments",
    db_path: Path | None = None,
) -> list[dict]:
    """Load experiment history from SQLite and JSON files while keeping legacy records readable."""
    db_file = db_path or get_settings().db_path
    seen_ids: set[str] = set()
    records: list[dict] = []

    if db_file.exists():
        _ensure_experiments_table(db_file)
        with open_sqlite_connection(db_file) as conn:
            rows = conn.execute(
                """
                SELECT experiment_id, timestamp, product, question, features_json, number_of_users, status, result, provenance_json
                FROM experiments
                ORDER BY timestamp DESC
                """
            ).fetchall()
        for row in rows:
            seen_ids.add(row[0])
            records.append(
                {
                    "experiment_id": row[0],
                    "timestamp": row[1],
                    "product": row[2],
                    "question": row[3],
                    "features": _safe_json_loads(row[4], []),
                    "number_of_users": row[5],
                    "status": row[6],
                    "result": row[7],
                    "provenance": _safe_json_loads(row[8], None),
                }
            )

    out = Path(output_dir)
    if out.exists():
        for fp in sorted(out.glob("experiment_*.json"), reverse=True):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                exp_id = data.get("experiment_id", fp.stem)
                if exp_id not in seen_ids:
                    records.append(data)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Skipping corrupt experiment file %s: %s", fp.name, exc)

    records.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
    return records


def load_experiment_detail(
    experiment_id: str,
    output_dir: str = "data/experiments",
    db_path: Path | None = None,
) -> dict | None:
    """Load a complete experiment record including payload and provenance from SQLite or JSON."""
    db_file = db_path or get_settings().db_path
    if db_file.exists():
        _ensure_experiments_table(db_file)
        with open_sqlite_connection(db_file) as conn:
            row = conn.execute(
                """
                SELECT experiment_id, timestamp, product, question, features_json,
                       number_of_users, status, result, payload_json, provenance_json
                FROM experiments
                WHERE experiment_id = ?
                """,
                (experiment_id,),
            ).fetchone()
        if row is not None:
            return {
                "experiment_id": row[0],
                "timestamp": row[1],
                "product": row[2],
                "question": row[3],
                "features": _safe_json_loads(row[4], []),
                "number_of_users": row[5],
                "status": row[6],
                "result": row[7],
                "payload": _safe_json_loads(row[8], {}),
                "provenance": _safe_json_loads(row[9], None),
            }

    out = Path(output_dir)
    fp = out / f"experiment_{experiment_id}.json"
    if fp.exists():
        try:
            return json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read experiment file %s: %s", fp.name, exc)
    return None


def delete_experiment(
    experiment_id: str,
    output_dir: str = "data/experiments",
    db_path: Path | None = None,
    purge_memory: bool = False,
) -> dict:
    """
    Explicitly delete one saved experiment record (and optionally its study-scoped
    memory turns), leaving all other experiments and legacy records untouched.
    """
    db_file = db_path or get_settings().db_path
    detail = load_experiment_detail(experiment_id, output_dir=output_dir, db_path=db_file)
    study_id = None
    if detail:
        study_id = ((detail.get("provenance") or {}).get("execution_config") or {}).get("study_id")

    deleted_db_rows = 0
    deleted_mem_rows = 0
    if db_file.exists():
        _ensure_experiments_table(db_file)
        with open_sqlite_connection(db_file) as conn:
            cur = conn.execute(
                "DELETE FROM experiments WHERE experiment_id = ?", (experiment_id,)
            )
            deleted_db_rows = max(cur.rowcount, 0)
            if purge_memory and study_id:
                mem_tables = {
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name='memory_turns'"
                    ).fetchall()
                }
                if mem_tables:
                    m_cur = conn.execute(
                        "DELETE FROM memory_turns WHERE study_id = ?", (study_id,)
                    )
                    deleted_mem_rows = max(m_cur.rowcount, 0)

    deleted_json = False
    fp = Path(output_dir) / f"experiment_{experiment_id}.json"
    if fp.exists():
        fp.unlink(missing_ok=True)
        deleted_json = True

    return {
        "experiment_id": experiment_id,
        "deleted_db_rows": deleted_db_rows,
        "deleted_json": deleted_json,
        "deleted_memory_rows": deleted_mem_rows,
    }


def _ensure_templates_table(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with open_sqlite_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS study_templates (
                template_id TEXT PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                product_name TEXT NOT NULL,
                panel_size INTEGER NOT NULL,
                features_json TEXT NOT NULL,
                questions_json TEXT NOT NULL,
                custom_persona_ids_json TEXT,
                segment_weights_json TEXT,
                rag_mode TEXT DEFAULT 'tfidf',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def save_study_template(
    name: str,
    product_name: str,
    panel_size: int,
    features: list[str],
    questions: list[str],
    custom_persona_ids: list[str] | None = None,
    segment_weights: dict[str, int | float] | None = None,
    rag_mode: str = "tfidf",
    db_path: Path | None = None,
) -> dict:
    """Save or update a reusable study configuration template in SQLite."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Template name is required.")
    if not product_name.strip() or not features or not questions:
        raise ValueError("Product name, features, and questions are required to save a template.")

    path = db_path or get_settings().db_path
    _ensure_templates_table(path)
    tpl_id = f"TPL-{uuid.uuid4().hex[:8]}"
    record = {
        "template_id": tpl_id,
        "name": clean_name,
        "product_name": product_name.strip(),
        "panel_size": min(max(int(panel_size), 1), 10),
        "features": [f.strip() for f in features if f.strip()],
        "questions": [q.strip() for q in questions if q.strip()],
        "custom_persona_ids": list(custom_persona_ids or []),
        "segment_weights": dict(segment_weights or {}),
        "rag_mode": rag_mode,
    }
    with open_sqlite_connection(path) as conn:
        existing = conn.execute(
            "SELECT template_id FROM study_templates WHERE name = ?", (clean_name,)
        ).fetchone()
        if existing:
            record["template_id"] = existing[0]
        conn.execute(
            """
            INSERT OR REPLACE INTO study_templates
                (template_id, name, product_name, panel_size, features_json, questions_json,
                 custom_persona_ids_json, segment_weights_json, rag_mode)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["template_id"],
                record["name"],
                record["product_name"],
                record["panel_size"],
                json.dumps(record["features"]),
                json.dumps(record["questions"]),
                json.dumps(record["custom_persona_ids"]),
                json.dumps(record["segment_weights"]),
                record["rag_mode"],
            ),
        )
    return record


def load_study_templates(db_path: Path | None = None) -> list[dict]:
    """Load all saved study configuration templates newest first."""
    path = db_path or get_settings().db_path
    if not path.exists():
        return []
    _ensure_templates_table(path)
    with open_sqlite_connection(path) as conn:
        rows = conn.execute(
            """
            SELECT template_id, name, product_name, panel_size, features_json, questions_json,
                   custom_persona_ids_json, segment_weights_json, rag_mode, created_at
            FROM study_templates
            ORDER BY created_at DESC, rowid DESC
            """
        ).fetchall()
    return [
        {
            "template_id": r[0],
            "name": r[1],
            "product_name": r[2],
            "panel_size": int(r[3]),
            "features": _safe_json_loads(r[4], []),
            "questions": _safe_json_loads(r[5], []),
            "custom_persona_ids": _safe_json_loads(r[6], []),
            "segment_weights": _safe_json_loads(r[7], {}),
            "rag_mode": r[8] or "tfidf",
            "created_at": r[9],
        }
        for r in rows
    ]


def delete_study_template(template_id: str, db_path: Path | None = None) -> None:
    path = db_path or get_settings().db_path
    if not path.exists():
        return
    _ensure_templates_table(path)
    with open_sqlite_connection(path) as conn:
        conn.execute("DELETE FROM study_templates WHERE template_id = ?", (template_id,))


def extract_config_from_experiment(exp_detail: dict) -> dict:
    """Extract editable study configuration from a saved experiment without re-running it."""
    prov = exp_detail.get("provenance") or {}
    payload_exec = (exp_detail.get("payload") or {}).get("execution_meta") or {}
    questions_raw = prov.get("research_questions")
    if not questions_raw:
        q_str = str(exp_detail.get("question", "") or "")
        questions_raw = [q.strip() for q in q_str.split("|") if q.strip()]
    features_raw = prov.get("tested_features") or exp_detail.get("features") or []
    gen_cfg = prov.get("persona_generation_config") or {}
    exec_cfg = prov.get("execution_config") or payload_exec
    return {
        "product_name": str(prov.get("product_name") or exp_detail.get("product") or ""),
        "panel_size": min(max(int(prov.get("panel_size") or exp_detail.get("number_of_users") or 5), 1), 10),
        "features": list(features_raw),
        "questions": list(questions_raw),
        "segment_weights": dict(gen_cfg.get("segment_weights") or {}),
        "rag_mode": str(exec_cfg.get("rag_mode") or "tfidf"),
    }


def validate_study_config(
    product_name: str,
    features: list[str],
    questions: list[str],
    panel_size: int,
    custom_personas: list[dict] | None = None,
    segment_weights: dict[str, int | float] | None = None,
    rag_doc_count: int = 0,
) -> dict:
    """Validate study configuration before execution and return structured errors, warnings & summary."""
    errors: list[str] = []
    warnings: list[str] = []

    clean_product = product_name.strip()
    clean_features = [f.strip() for f in features if f.strip()]
    clean_questions = [q.strip() for q in questions if q.strip()]
    custom_list = list(custom_personas or [])

    if len(clean_product) < 2:
        errors.append("Product Name must be at least 2 characters long.")
    if not clean_features:
        errors.append("Enter at least one Feature to Test.")
    if not clean_questions:
        errors.append("Enter at least one Research Question.")
    if panel_size < 1 or panel_size > 10:
        errors.append("Panel Size must be between 1 and 10.")

    if len(custom_list) > panel_size:
        warnings.append(
            f"Selected {len(custom_list)} custom personas, exceeding panel size ({panel_size}); "
            f"only the first {panel_size} will be included."
        )
    if panel_size <= 2:
        warnings.append("Very small panel (<=2): qualitative variance and statistical metrics are narrow.")
    if rag_doc_count == 0:
        warnings.append("No uploaded RAG context brief indexed; study relies on general model knowledge and past runs.")

    resolved_slots: dict[str, int] = {}
    if segment_weights:
        try:
            unknown = [k for k in segment_weights if k not in VALID_SEGMENTS]
            if unknown:
                errors.append(f"Unknown behavioral segments in weights: {', '.join(unknown)}.")
            else:
                remaining_slots = max(panel_size - min(len(custom_list), panel_size), 1)
                resolved_slots = resolve_segment_slot_counts(remaining_slots, segment_weights)
        except (ValueError, TypeError) as exc:
            errors.append(f"Invalid segment weights: {exc}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "summary": {
            "product_name": clean_product,
            "panel_size": panel_size,
            "feature_count": len(clean_features),
            "question_count": len(clean_questions),
            "custom_persona_count": min(len(custom_list), panel_size),
            "resolved_segment_slots": resolved_slots,
            "rag_doc_count": rag_doc_count,
        },
    }
