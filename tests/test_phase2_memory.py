import sqlite3
from pathlib import Path

from src.memory_manager import (
    UserMemory,
    list_study_ids_in_memory,
    load_persona_history_from_db,
)


def _create_legacy_memory_db(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE memory_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                persona_name TEXT NOT NULL,
                kind TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sentiment TEXT DEFAULT 'Neutral',
                polarity_score REAL DEFAULT 0.0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            INSERT INTO memory_turns
                (session_id, persona_name, kind, question, answer, sentiment, polarity_score)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-sess",
                "LegacyAarav",
                "interview",
                "What matters most?",
                "Clear pricing without surprises.",
                "Neutral",
                0.0,
            ),
        )


def test_cross_study_isolation_and_controlled_recall(tmp_path):
    db_file = tmp_path / "isolated_memory.db"
    mem_a = UserMemory(session_id="s-a", db_path=db_file, study_id="STUDY-ALPHA")
    mem_b = UserMemory(session_id="s-b", db_path=db_file, study_id="STUDY-BETA")

    mem_a.add_memory(
        question="What do you think of Study Alpha's AI Tutor?",
        answer="Alpha Tutor offline mode saves mobile data during train commutes.",
        persona_name="Rohan",
        kind="interview",
        sentiment="Positive",
        polarity_score=0.7,
        persona_id="P-001",
    )
    mem_b.add_memory(
        question="What do you think of Study Beta's Budget App?",
        answer="Beta Budget auto-categorization makes monthly expense tracking simple.",
        persona_name="Rohan",
        kind="interview",
        sentiment="Positive",
        polarity_score=0.6,
        persona_id="P-001",
    )

    # Strict isolation: Study Beta must NOT see Study Alpha memory by default
    beta_turns = mem_b.get_persona_turns("Rohan")
    assert len(beta_turns) == 1
    assert "Beta Budget" in beta_turns[0]["answer"]
    assert beta_turns[0]["source_study_id"] == "STUDY-BETA"
    assert beta_turns[0]["cross_study"] is False

    beta_prompt = mem_b.format_context_for_prompt("Rohan", "Tell me about offline mode")
    assert "Alpha Tutor" not in beta_prompt

    # Controlled cross-study recall explicitly surfaces both with provenance tags
    cross_turns = mem_b.get_persona_turns("Rohan", include_cross_study=True)
    assert len(cross_turns) == 2
    by_study = {t["source_study_id"]: t for t in cross_turns}
    assert by_study["STUDY-ALPHA"]["cross_study"] is True
    assert by_study["STUDY-BETA"]["cross_study"] is False
    assert set(list_study_ids_in_memory(db_file)) == {"STUDY-ALPHA", "STUDY-BETA"}


def test_summary_non_destructive_provenance_and_inspection(tmp_path):
    db_file = tmp_path / "inspect_memory.db"
    mem = UserMemory(session_id="s-ins", db_path=db_file, study_id="STUDY-01")

    entry1 = mem.add_memory(
        question="Feature feedback on student discount (rating 5/5)",
        answer="Student discount makes the ₹299 plan affordable.",
        persona_name="Meera",
        kind="feature_feedback",
        sentiment="Positive",
        polarity_score=0.8,
        persona_id="P-101",
        conversation_ref="study:STUDY-01:feat:1",
    )
    mem.add_memory(
        question="Any concerns about subscription lock-in?",
        answer="Yes, I dislike annual contracts without cancellation flexibility.",
        persona_name="Meera",
        kind="interview",
        sentiment="Skeptical",
        polarity_score=-0.4,
        persona_id="P-101",
    )
    for i in range(6):
        mem.add_memory(
            question=f"Chat check {i}",
            answer=f"Interface navigation looks clean in round {i}.",
            persona_name="Meera",
            kind="chat",
            sentiment="Neutral",
            polarity_score=0.0,
            persona_id="P-101",
        )

    assert entry1["memory_id"].startswith("MEM-")
    assert entry1["conversation_ref"] == "study:STUDY-01:feat:1"

    inspection = mem.inspect_persona_memory("Meera", current_query="Tell me about student discount")
    assert inspection["study_id"] == "STUDY-01"
    assert inspection["total_turns"] == 8
    assert len(inspection["recent_turns"]) == 5
    assert "student discount" in inspection["rolling_summary"]
    assert any("student discount" in t["clean_question"] for t in inspection["recalled_turns"])
    assert len(inspection["feature_feedback"]) == 1
    assert len(inspection["interview_responses"]) == 1
    assert len(inspection["chat_turns"]) == 6
    assert inspection["cross_study_sources"] == ["STUDY-01"]

    # Confirm rolling summary generation did not overwrite or remove original DB records
    with sqlite3.connect(db_file) as conn:
        db_count = conn.execute("SELECT COUNT(*) FROM memory_turns").fetchone()[0]
    assert db_count == 8


def test_empty_memory_missing_records_and_legacy_migration(tmp_path):
    missing_db = tmp_path / "does_not_exist.db"
    assert load_persona_history_from_db("Nobody", db_path=missing_db) == []

    legacy_db = tmp_path / "legacy_mem.db"
    _create_legacy_memory_db(legacy_db)

    legacy_history = load_persona_history_from_db("LegacyAarav", db_path=legacy_db)
    assert len(legacy_history) == 1
    assert legacy_history[0]["memory_id"] == "LEGACY-1"
    assert legacy_history[0]["source_study_id"] is None

    # Opening isolated study on same DB does not invent legacy study associations or leak legacy turn
    new_mem = UserMemory(session_id="new-s", db_path=legacy_db, study_id="STUDY-NEW")
    empty_ins = new_mem.inspect_persona_memory("LegacyAarav")
    assert empty_ins["total_turns"] == 0
    assert empty_ins["recent_turns"] == []
    assert empty_ins["rolling_summary"] == ""

    # Legacy row remains untouched in SQLite
    all_legacy = new_mem.get_persona_turns("LegacyAarav", include_cross_study=True)
    assert len(all_legacy) == 1
    assert all_legacy[0]["source_study_id"] is None
