import logging
import uuid
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import get_settings
from .security import open_sqlite_connection

logger = logging.getLogger(__name__)


def _ensure_memory_tables(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with open_sqlite_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                persona_name TEXT NOT NULL,
                kind TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sentiment TEXT DEFAULT 'Neutral',
                polarity_score REAL DEFAULT 0.0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                memory_id TEXT,
                study_id TEXT,
                persona_id TEXT,
                conversation_ref TEXT
            )
            """
        )
        # Idempotent migration for pre-existing databases (preserves all legacy rows untouched)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(memory_turns)").fetchall()}
        for col_name, col_type in (
            ("memory_id", "TEXT"),
            ("study_id", "TEXT"),
            ("persona_id", "TEXT"),
            ("conversation_ref", "TEXT"),
        ):
            if col_name not in cols:
                conn.execute(f"ALTER TABLE memory_turns ADD COLUMN {col_name} {col_type}")


def _parse_persona_prefix(question: str, persona_name: str | None) -> tuple[str, str]:
    if persona_name:
        return persona_name, question
    if question.startswith("[") and "]" in question:
        idx = question.index("]")
        return question[1:idx].strip(), question[idx + 1 :].strip()
    return "General", question


def _row_to_turn_dict(row: tuple) -> dict:
    """
    Map a full memory_turns SQLite row into a normalized turn dictionary with provenance.
    Row layout: (id, session_id, persona_name, kind, question, answer, sentiment,
                 polarity_score, created_at, memory_id, study_id, persona_id, conversation_ref)
    """
    row_id, session_id, p_name, kind, q_text, ans, sent, pol, created_at, mem_id, study_id, p_id, conv_ref = row
    resolved_mem_id = mem_id or f"LEGACY-{row_id}"
    resolved_conv_ref = conv_ref or f"db:{session_id}:row:{row_id}"
    return {
        "row_id": row_id,
        "memory_id": resolved_mem_id,
        "session_id": session_id,
        "study_id": study_id,
        "source_study_id": study_id,
        "persona": p_name,
        "persona_id": p_id,
        "kind": kind,
        "clean_question": q_text,
        "question": f"[{p_name}] {q_text}",
        "answer": ans,
        "sentiment": sent or "Neutral",
        "polarity_score": float(pol if pol is not None else 0.0),
        "created_at": created_at,
        "timestamp": created_at,
        "conversation_ref": resolved_conv_ref,
    }


def list_saved_personas_with_chats(db_path: Path | None = None) -> list[str]:
    """Return distinct persona names with stored chat/interview history in SQLite."""
    path = db_path or get_settings().db_path
    if not path.exists():
        return []
    _ensure_memory_tables(path)
    with open_sqlite_connection(path) as conn:
        rows = conn.execute(
            """
            SELECT persona_name, MAX(id) AS latest_id
            FROM memory_turns
            GROUP BY persona_name
            ORDER BY latest_id DESC
            """
        ).fetchall()
    return [r[0] for r in rows]


def list_study_ids_in_memory(db_path: Path | None = None) -> list[str]:
    """Return distinct explicit study_id identifiers persisted in memory_turns (newest first)."""
    path = db_path or get_settings().db_path
    if not path.exists():
        return []
    _ensure_memory_tables(path)
    with open_sqlite_connection(path) as conn:
        rows = conn.execute(
            """
            SELECT study_id, MAX(id) AS latest_id
            FROM memory_turns
            WHERE study_id IS NOT NULL AND TRIM(study_id) != ''
            GROUP BY study_id
            ORDER BY latest_id DESC
            """
        ).fetchall()
    return [r[0] for r in rows]


def load_persona_history_from_db(
    persona_name: str,
    limit: int = 40,
    db_path: Path | None = None,
    study_id: str | None = None,
) -> list[dict]:
    """Load persisted turns for a persona with provenance metadata, optionally filtered by study_id."""
    path = db_path or get_settings().db_path
    if not path.exists():
        return []
    _ensure_memory_tables(path)
    with open_sqlite_connection(path) as conn:
        if study_id is not None:
            rows = conn.execute(
                """
                SELECT id, session_id, persona_name, kind, question, answer, sentiment,
                       polarity_score, created_at, memory_id, study_id, persona_id, conversation_ref
                FROM memory_turns
                WHERE persona_name = ? AND study_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (persona_name, study_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, session_id, persona_name, kind, question, answer, sentiment,
                       polarity_score, created_at, memory_id, study_id, persona_id, conversation_ref
                FROM memory_turns
                WHERE persona_name = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (persona_name, limit),
            ).fetchall()
    rows.reverse()
    return [_row_to_turn_dict(r) for r in rows]


class UserMemory:
    """
    2-tier persistent persona memory with provenance & study-level isolation:
    1. Full verbatim turn history saved in SQLite (with memory_id, study_id, persona_id, conversation_ref).
    2. Bounded active prompt builder combining a non-destructive rolling summary of older turns,
       top-k TF-IDF recalled older turns relevant to the current query, and the last N verbatim turns.
    """

    def __init__(
        self,
        session_id: str | None = None,
        db_path: Path | None = None,
        study_id: str | None = None,
    ):
        settings = get_settings()
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.db_path = db_path or settings.db_path
        self.study_id = study_id
        self.recent_window = settings.recent_turns_window
        self.recall_top_k = settings.recall_top_k
        self.memory: list[dict] = []
        _ensure_memory_tables(self.db_path)

    def add_memory(
        self,
        question: str,
        answer: str,
        persona_name: str | None = None,
        kind: str = "chat",
        sentiment: str = "Neutral",
        polarity_score: float = 0.0,
        study_id: str | None = None,
        persona_id: str | None = None,
        conversation_ref: str | None = None,
    ) -> dict:
        parsed_persona, clean_q = _parse_persona_prefix(question, persona_name)
        stored_q = question if question.startswith("[") else f"[{parsed_persona}] {clean_q}"
        eff_study_id = study_id if study_id is not None else getattr(self, "study_id", None)
        mem_id = f"MEM-{uuid.uuid4().hex[:12]}"
        conv_ref = conversation_ref or (
            f"study:{eff_study_id}:{kind}:{len(self.memory) + 1}"
            if eff_study_id
            else f"session:{self.session_id}:{kind}:{len(self.memory) + 1}"
        )

        with open_sqlite_connection(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO memory_turns
                    (session_id, persona_name, kind, question, answer, sentiment, polarity_score,
                     memory_id, study_id, persona_id, conversation_ref)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.session_id,
                    parsed_persona,
                    kind,
                    clean_q,
                    answer,
                    sentiment,
                    float(polarity_score),
                    mem_id,
                    eff_study_id,
                    persona_id,
                    conv_ref,
                ),
            )
            row_id = cur.lastrowid
            ts_row = conn.execute(
                "SELECT created_at FROM memory_turns WHERE id = ?", (row_id,)
            ).fetchone()
            created_at = ts_row[0] if ts_row else None

        entry = {
            "row_id": row_id,
            "memory_id": mem_id,
            "session_id": self.session_id,
            "study_id": eff_study_id,
            "source_study_id": eff_study_id,
            "persona": parsed_persona,
            "persona_id": persona_id,
            "kind": kind,
            "question": stored_q,
            "clean_question": clean_q,
            "answer": answer,
            "sentiment": sentiment,
            "polarity_score": float(polarity_score),
            "created_at": created_at,
            "timestamp": created_at,
            "conversation_ref": conv_ref,
        }
        self.memory.append(entry)
        return entry

    def show_memory(self) -> list[dict]:
        return self.memory

    def get_persona_turns(
        self,
        persona_name: str,
        study_id: str | None = None,
        include_cross_study: bool = False,
        persona_id: str | None = None,
    ) -> list[dict]:
        """
        Return full chronological verbatim turns for a persona with provenance metadata.
        When study_id (or self.study_id) is set and include_cross_study is False,
        recalls strictly within that study boundary so unrelated studies do not leak.
        """
        active_study = study_id if study_id is not None else getattr(self, "study_id", None)

        if not self.db_path.exists():
            turns = [
                dict(m)
                for m in self.memory
                if m.get("persona") == persona_name
                or (persona_id is not None and m.get("persona_id") == persona_id)
            ]
            if active_study is not None and not include_cross_study:
                turns = [t for t in turns if t.get("study_id") == active_study]
            for t in turns:
                t["cross_study"] = bool(active_study and t.get("study_id") != active_study)
            return turns

        _ensure_memory_tables(self.db_path)
        with open_sqlite_connection(self.db_path) as conn:
            if active_study is not None and not include_cross_study:
                if persona_id:
                    rows = conn.execute(
                        """
                        SELECT id, session_id, persona_name, kind, question, answer, sentiment,
                               polarity_score, created_at, memory_id, study_id, persona_id, conversation_ref
                        FROM memory_turns
                        WHERE (persona_name = ? OR persona_id = ?) AND study_id = ?
                        ORDER BY id ASC
                        """,
                        (persona_name, persona_id, active_study),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT id, session_id, persona_name, kind, question, answer, sentiment,
                               polarity_score, created_at, memory_id, study_id, persona_id, conversation_ref
                        FROM memory_turns
                        WHERE persona_name = ? AND study_id = ?
                        ORDER BY id ASC
                        """,
                        (persona_name, active_study),
                    ).fetchall()
            elif persona_id:
                rows = conn.execute(
                    """
                    SELECT id, session_id, persona_name, kind, question, answer, sentiment,
                           polarity_score, created_at, memory_id, study_id, persona_id, conversation_ref
                    FROM memory_turns
                    WHERE persona_name = ? OR persona_id = ?
                    ORDER BY id ASC
                    """,
                    (persona_name, persona_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, session_id, persona_name, kind, question, answer, sentiment,
                           polarity_score, created_at, memory_id, study_id, persona_id, conversation_ref
                    FROM memory_turns
                    WHERE persona_name = ?
                    ORDER BY id ASC
                    """,
                    (persona_name,),
                ).fetchall()

        results = [_row_to_turn_dict(r) for r in rows]
        for item in results:
            item["cross_study"] = bool(
                active_study is not None and item.get("source_study_id") != active_study
            )
        return results

    def build_context_window(
        self,
        persona_name: str,
        current_query: str,
        recent_n: int | None = None,
        recall_k: int | None = None,
        study_id: str | None = None,
        include_cross_study: bool = False,
        persona_id: str | None = None,
    ) -> dict:
        """
        Return bounded yet full-recall context for a persona without modifying stored turns:
        - rolling_summary: compact non-destructive recap of older turns
        - recalled_turns: top-k relevant older turns matched via TF-IDF to current_query
        - recent_turns: last N verbatim turns
        """
        n_recent = self.recent_window if recent_n is None else recent_n
        k_recall = self.recall_top_k if recall_k is None else recall_k
        active_study = study_id if study_id is not None else getattr(self, "study_id", None)

        turns = self.get_persona_turns(
            persona_name,
            study_id=active_study,
            include_cross_study=include_cross_study,
            persona_id=persona_id,
        )
        if not turns:
            return {
                "study_id": active_study,
                "include_cross_study": include_cross_study,
                "rolling_summary": "",
                "recalled_turns": [],
                "recent_turns": [],
                "total_turns": 0,
            }

        if len(turns) <= n_recent:
            return {
                "study_id": active_study,
                "include_cross_study": include_cross_study,
                "rolling_summary": "",
                "recalled_turns": [],
                "recent_turns": turns,
                "total_turns": len(turns),
            }

        older = turns[:-n_recent]
        recent = turns[-n_recent:]

        summary_bullets = []
        for idx, t in enumerate(older, start=1):
            q_short = (t.get("clean_question") or t["question"])[:65]
            a_short = t["answer"][:110]
            study_tag = f" | study={t['source_study_id']}" if t.get("source_study_id") else ""
            summary_bullets.append(
                f"{idx}. [{t.get('kind', 'chat')} | {t.get('sentiment', 'Neutral')}{study_tag}] "
                f"Q: {q_short} -> A: {a_short}"
            )
        rolling_summary = "\n".join(summary_bullets[-8:])

        recalled: list[dict] = []
        if k_recall > 0 and current_query.strip():
            older_texts = [
                f"{t.get('clean_question', '')} {t.get('answer', '')}" for t in older
            ]
            if len(older_texts) == 1:
                rec_copy = dict(older[0])
                rec_copy["retrieval_score"] = 1.0
                recalled = [rec_copy]
            else:
                try:
                    vec = TfidfVectorizer(stop_words="english")
                    mat = vec.fit_transform(older_texts + [current_query])
                    sims = cosine_similarity(mat[-1], mat[:-1]).flatten()
                    for idx in sims.argsort()[::-1][:k_recall]:
                        if sims[idx] > 0.05:
                            rec_copy = dict(older[idx])
                            rec_copy["retrieval_score"] = round(float(sims[idx]), 4)
                            recalled.append(rec_copy)
                except ValueError as exc:
                    logger.debug("TF-IDF recall fallback to leading older turns: %s", exc)
                    for item in older[:k_recall]:
                        rec_copy = dict(item)
                        rec_copy["retrieval_score"] = 0.0
                        recalled.append(rec_copy)

        return {
            "study_id": active_study,
            "include_cross_study": include_cross_study,
            "rolling_summary": rolling_summary,
            "recalled_turns": recalled,
            "recent_turns": recent,
            "total_turns": len(turns),
        }

    def format_context_for_prompt(
        self,
        persona_name: str,
        current_query: str,
        study_id: str | None = None,
        include_cross_study: bool = False,
        persona_id: str | None = None,
    ) -> str:
        """Format rolling summary + recalled older turns + recent turns with study/memory provenance."""
        ctx = self.build_context_window(
            persona_name=persona_name,
            current_query=current_query,
            study_id=study_id,
            include_cross_study=include_cross_study,
            persona_id=persona_id,
        )
        parts: list[str] = []
        if ctx["rolling_summary"]:
            parts.append("Earlier Memory Summary:\n" + ctx["rolling_summary"])
        if ctx["recalled_turns"]:
            rec_lines = []
            for t in ctx["recalled_turns"]:
                src = f" [study={t['source_study_id']}]" if t.get("source_study_id") else ""
                rec_lines.append(
                    f"- ({t.get('memory_id', '')}{src}) Q: {t.get('clean_question', t['question'])} | A: {t['answer']}"
                )
            parts.append("Relevant Earlier Context:\n" + "\n".join(rec_lines))
        if ctx["recent_turns"]:
            recent_lines = [
                f"- [{t.get('kind', 'chat')}] Q: {t.get('clean_question', t['question'])} | A: {t['answer']}"
                for t in ctx["recent_turns"]
            ]
            parts.append("Recent Conversation:\n" + "\n".join(recent_lines))
        return "\n\n".join(parts) if parts else "No prior interaction history."

    def inspect_persona_memory(
        self,
        persona_name: str,
        current_query: str = "",
        study_id: str | None = None,
        include_cross_study: bool = False,
        persona_id: str | None = None,
    ) -> dict:
        """
        Inspect complete persona memory state including recent turns, non-destructive summary,
        recalled memories with provenance, original feature feedback, and original interview responses.
        """
        active_study = study_id if study_id is not None else getattr(self, "study_id", None)
        all_turns = self.get_persona_turns(
            persona_name=persona_name,
            study_id=active_study,
            include_cross_study=include_cross_study,
            persona_id=persona_id,
        )
        window = self.build_context_window(
            persona_name=persona_name,
            current_query=current_query,
            study_id=active_study,
            include_cross_study=include_cross_study,
            persona_id=persona_id,
        )
        cross_sources = sorted(
            {
                str(t["source_study_id"])
                for t in all_turns
                if t.get("source_study_id")
            }
        )
        return {
            "persona_name": persona_name,
            "persona_id": persona_id,
            "study_id": active_study,
            "include_cross_study": include_cross_study,
            "total_turns": len(all_turns),
            "recent_turns": window["recent_turns"],
            "rolling_summary": window["rolling_summary"],
            "recalled_turns": window["recalled_turns"],
            "feature_feedback": [t for t in all_turns if t.get("kind") == "feature_feedback"],
            "interview_responses": [t for t in all_turns if t.get("kind") == "interview"],
            "chat_turns": [t for t in all_turns if t.get("kind") == "chat"],
            "cross_study_sources": cross_sources,
        }
