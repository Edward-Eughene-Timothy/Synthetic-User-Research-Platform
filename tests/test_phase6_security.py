import logging
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.config import Settings
from src.experiment_manager import (
    delete_experiment,
    load_all_experiments,
    save_experiment,
)
from src.llm_router import LLMRouter
from src.memory_manager import UserMemory
from src.rag_store import extract_text_from_upload
from src.security import (
    ALLOWED_RAG_EXTENSIONS,
    RedactingLogFilter,
    backup_database,
    open_sqlite_connection,
    purge_old_records,
    redact_secrets,
    restore_database,
    sanitize_user_text,
    validate_environment,
    validate_uploaded_file,
    verify_database_integrity,
)


def test_secret_protection_settings_repr_and_error_redaction(monkeypatch):
    fake_gemini = "AIzaSySecretKeyExample1234567890"
    fake_groq = "gsk_SecretGroqTokenExample1234567890"
    settings = Settings(gemini_api_key=fake_gemini, groq_api_key=fake_groq)

    rep = repr(settings)
    assert fake_gemini not in rep
    assert fake_groq not in rep

    monkeypatch.setenv("GEMINI_API_KEY", fake_gemini)
    monkeypatch.setenv("GROQ_API_KEY", fake_groq)

    scrubbed = redact_secrets(
        f"Auth failed with key={fake_gemini} and Bearer gsk_AnotherFakeSecret1234567890"
    )
    assert fake_gemini not in scrubbed
    assert "AnotherFakeSecret" not in scrubbed

    log_filter = RedactingLogFilter()
    rec = logging.LogRecord("test", logging.ERROR, __file__, 1, f"leak {fake_groq}", (), None)
    assert log_filter.filter(rec) is True
    assert fake_groq not in rec.msg

    # LLMRouter error scrubbing on failed call
    router = LLMRouter(settings=settings)
    monkeypatch.setattr(
        router,
        "_call_with_schema_retry",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError(f"bad token {fake_gemini}")),
    )
    monkeypatch.setattr(router, "check_ollama_available", lambda: False)
    with pytest.raises(RuntimeError) as exc_info:
        router.generate("sys", "usr", forced_provider="gemini")
    assert fake_gemini not in str(exc_info.value)


def test_environment_and_upload_input_validation():
    bad_env = validate_environment(
        Settings(
            max_personas=50,
            ollama_num_ctx=128,
            ollama_base_url="ftp://invalid",
            gemini_api_key="your_api_key_here",
            groq_api_key=None,
        )
    )
    assert bad_env["valid"] is False
    assert len(bad_env["errors"]) == 3
    assert len(bad_env["warnings"]) >= 1

    with pytest.raises(ValueError, match="Unsupported file extension"):
        validate_uploaded_file("malware.exe", b"mz", allowed_extensions=ALLOWED_RAG_EXTENSIONS)

    with pytest.raises(ValueError, match="empty"):
        validate_uploaded_file("empty.txt", b"", allowed_extensions=ALLOWED_RAG_EXTENSIONS)

    with pytest.raises(ValueError, match="exceeds"):
        extract_text_from_upload("huge.txt", b"a" * (11 * 1024 * 1024))

    safe_name = validate_uploaded_file("../../etc/passwd.txt", b"safe text", max_bytes=1024)
    assert "/" not in safe_name and ".." not in safe_name
    assert sanitize_user_text("hello\x00world\t\nok", max_len=20) == "helloworld\t\nok"


def test_sqlite_concurrency_backup_restore_deletion_and_retention(tmp_path):
    db_file = tmp_path / "concurrent.db"
    exp_dir = tmp_path / "experiments"

    # Concurrent SQLite writes across threads without database lock errors
    def _worker(idx: int) -> None:
        mem = UserMemory(session_id=f"s-{idx}", db_path=db_file, study_id=f"STD-{idx}")
        mem.add_memory(f"Q {idx}?", f"Answer {idx}.", persona_name=f"Persona {idx}", kind="chat")
        save_experiment(
            product=f"Prod {idx}",
            num_users=2,
            top_result=f"Res {idx}",
            output_dir=str(exp_dir),
            db_path=db_file,
            provenance={"execution_config": {"study_id": f"STD-{idx}"}},
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_worker, range(6)))

    exps = load_all_experiments(output_dir=str(exp_dir), db_path=db_file)
    assert len(exps) == 6
    health = verify_database_integrity(db_file)
    assert health["integrity_ok"] is True
    assert health["table_counts"]["memory_turns"] == 6
    assert health["table_counts"]["experiments"] == 6

    # Atomic backup and verified restore
    bkp = backup_database(db_file, backup_dir=tmp_path / "backups")
    assert bkp.exists()

    corrupt_bkp = tmp_path / "corrupt.db"
    corrupt_bkp.write_text("not a sqlite db", encoding="utf-8")
    with pytest.raises((ValueError, sqlite3.DatabaseError)):
        restore_database(corrupt_bkp, db_file)

    # Targeted deletion of 1 study + its isolated memory turns
    target_id = exps[0]["experiment_id"]
    del_rep = delete_experiment(target_id, output_dir=str(exp_dir), db_path=db_file, purge_memory=True)
    assert del_rep["deleted_db_rows"] == 1
    assert del_rep["deleted_json"] is True
    assert del_rep["deleted_memory_rows"] == 1

    # Restore from backup recovers all 6 experiments & 6 memory rows cleanly
    restored_health = restore_database(bkp, db_file)
    assert restored_health["integrity_ok"] is True
    assert restored_health["table_counts"]["experiments"] == 6
    assert restored_health["table_counts"]["memory_turns"] == 6

    # Data retention control: refuse retention_days < 1, age second experiment row + JSON and purge
    with pytest.raises(ValueError, match="retention_days"):
        purge_old_records(0, db_path=db_file, output_dir=str(exp_dir))

    age_target_id = exps[1]["experiment_id"]
    with open_sqlite_connection(db_file) as conn:
        conn.execute(
            "UPDATE experiments SET timestamp = '2020-01-01T00:00:00+00:00' WHERE experiment_id = ?",
            (age_target_id,),
        )
        conn.execute("UPDATE memory_turns SET created_at = '2020-01-01 00:00:00' WHERE rowid = 1")

    old_json = exp_dir / f"experiment_{age_target_id}.json"
    os.utime(old_json, (1577836800, 1577836800))  # 2020-01-01 UTC

    dry = purge_old_records(30, db_path=db_file, output_dir=str(exp_dir), dry_run=True)
    assert dry["experiments_removed"] == 1
    assert dry["memory_turns_removed"] == 1
    assert dry["json_files_removed"] == 1

    executed = purge_old_records(30, db_path=db_file, output_dir=str(exp_dir), dry_run=False)
    assert executed["experiments_removed"] == 1
    assert verify_database_integrity(db_file)["table_counts"]["experiments"] == 5
