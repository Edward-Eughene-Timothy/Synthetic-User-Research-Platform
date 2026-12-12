import pandas as pd
import pytest

from src.agents import run_research_study
from src.benchmark import run_single_engine_benchmark
from src.config import Settings
from src.llm_router import LLMRouter
from src.memory_manager import (
    UserMemory,
    list_saved_personas_with_chats,
    load_persona_history_from_db,
)
from src.persona_generator import (
    delete_custom_persona,
    load_custom_personas,
    save_custom_persona,
)
from src.rag_store import ingest_document, retrieve_context
from src.schemas import PersonaProfile


def test_study_caps_panel_at_10_in_baseline_mode(tmp_path, monkeypatch):
    router = LLMRouter(settings=Settings(gemini_api_key=None, groq_api_key=None))
    monkeypatch.setattr(router, "check_ollama_available", lambda: False)
    mem = UserMemory(session_id="cap-test", db_path=tmp_path / "study.db")

    study = run_research_study(
        product_name="FocusFlow App",
        questions=["What do you expect?", "Would you pay monthly?"],
        features=["AI planner", "student discount"],
        num_users=45,
        memory=mem,
        router=router,
        allow_baseline=True,
    )

    assert len(study["results"]) == 10
    assert study["execution_meta"]["panel_size"] == 10
    assert "executive_summary" in study["insights"]
    assert len(mem.show_memory()) > 0


def test_live_study_raises_without_providers(tmp_path, monkeypatch):
    router = LLMRouter(settings=Settings(gemini_api_key=None, groq_api_key=None))
    monkeypatch.setattr(router, "check_ollama_available", lambda: False)
    mem = UserMemory(session_id="no-fake", db_path=tmp_path / "nofake.db")

    with pytest.raises(RuntimeError, match="No live LLM"):
        run_research_study(
            product_name="FocusFlow App",
            questions=["What do you expect?"],
            features=["AI planner"],
            num_users=2,
            memory=mem,
            router=router,
            allow_baseline=False,
        )


def test_persona_maker_crud_and_persistent_chat_history(tmp_path):
    db_file = tmp_path / "maker.db"
    custom = PersonaProfile(
        persona_id="C-777",
        name="Meera Krishnan",
        age=26,
        city="Chennai",
        occupation="UX Researcher",
        income_bracket="₹70k/mo",
        budget="Medium",
        behavior="Quality focused",
        device="iOS",
        primary_pain_point="Clunky workflows",
        interest="Design",
    )
    save_custom_persona(custom, db_path=db_file)
    loaded = load_custom_personas(db_path=db_file)
    assert len(loaded) == 1
    assert loaded[0]["name"] == "Meera Krishnan"

    mem = UserMemory(session_id="s1", db_path=db_file)
    mem.add_memory("How is the UI?", "Very crisp.", persona_name="Meera Krishnan", kind="chat")
    assert "Meera Krishnan" in list_saved_personas_with_chats(db_path=db_file)
    history = load_persona_history_from_db("Meera Krishnan", db_path=db_file)
    assert len(history) == 1
    assert history[0]["answer"] == "Very crisp."

    delete_custom_persona("C-777", db_path=db_file)
    assert load_custom_personas(db_path=db_file) == []


def test_rag_ingest_and_retrieve(tmp_path):
    db_file = tmp_path / "rag.db"
    n = ingest_document(
        "product_brief.md",
        "FocusFlow helps university students plan exam schedules offline with Pomodoro timers.",
        db_path=db_file,
    )
    assert n >= 1

    hits = retrieve_context(
        "offline exam schedule planner for students",
        top_k=2,
        db_path=db_file,
        experiments_dir=tmp_path / "empty_exp",
    )
    assert len(hits) >= 1
    assert "FocusFlow" in hits[0]["snippet"]


def test_real_baseline_benchmark_execution():
    human_df = pd.DataFrame(
        [
            {"feature": "AI schedule builder", "actual_rating": 4.2},
            {"feature": "student discount", "actual_rating": 4.6},
        ]
    )
    res = run_single_engine_benchmark(
        engine_label="Baseline (Rule-Based)",
        provider="baseline",
        panel_size=3,
        human_survey_df=human_df,
    )
    assert res.panel_size == 3
    assert res.latency_sec >= 0.0
    assert res.estimated_cost_usd == 0.0
    assert res.distinct_2 > 0.0
    assert res.survey_mae is not None
