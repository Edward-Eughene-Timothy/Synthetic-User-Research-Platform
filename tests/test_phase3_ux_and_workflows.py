from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import src.experiment_manager as exp_mgr
import src.persona_generator as p_gen
from src.agents import StudyCancelledError, run_research_study
from src.analytics import (
    compute_persona_journey_friction,
    feature_rating_distribution_df,
)
from src.config import Settings
from src.experiment_manager import (
    delete_study_template,
    extract_config_from_experiment,
    load_study_templates,
    save_study_template,
    validate_study_config,
)
from src.llm_router import LLMRouter
from src.memory_manager import UserMemory
from src.persona_generator import preview_custom_persona, save_custom_persona
from src.schemas import PersonaProfile, PsychologyProfile
from tests.test_streamlit_ui import _mock_llm_generate


def test_study_templates_validation_and_experiment_duplication(tmp_path):
    db_file = tmp_path / "templates.db"

    bad_val = validate_study_config(
        product_name="",
        features=[],
        questions=[],
        panel_size=0,
        segment_weights={"BogusSegment": 1},
    )
    assert bad_val["valid"] is False
    assert len(bad_val["errors"]) >= 4

    overflow_val = validate_study_config(
        product_name="AI Tutor",
        features=["Pay-as-you-go pricing", "Doubt solver"],
        questions=["Would you subscribe?"],
        panel_size=2,
        custom_personas=[{"name": "A"}, {"name": "B"}, {"name": "C"}],
        rag_doc_count=0,
    )
    assert overflow_val["valid"] is True
    assert any("exceeding panel size" in w for w in overflow_val["warnings"])

    ok_val = validate_study_config(
        product_name="AI Tutor",
        features=["Pay-as-you-go pricing", "Doubt solver"],
        questions=["Would you subscribe?"],
        panel_size=4,
        custom_personas=[{"name": "A"}, {"name": "B"}],
        segment_weights={"Price conscious": 1, "Technology focused": 1},
        rag_doc_count=0,
    )
    assert ok_val["valid"] is True
    assert ok_val["summary"]["resolved_segment_slots"] == {"Price conscious": 1, "Technology focused": 1}

    tpl = save_study_template(
        name="Student Pricing Template",
        product_name="AI Tutor",
        panel_size=4,
        features=["Pay-as-you-go pricing"],
        questions=["Fair price?"],
        segment_weights={"Price conscious": 3, "Technology focused": 1},
        rag_mode="hybrid_lsa",
        db_path=db_file,
    )
    loaded = load_study_templates(db_path=db_file)
    assert len(loaded) == 1
    assert loaded[0]["template_id"] == tpl["template_id"]
    assert loaded[0]["rag_mode"] == "hybrid_lsa"

    dup_cfg = extract_config_from_experiment(
        {
            "experiment_id": "exp_123",
            "product": "AI Tutor",
            "number_of_users": 3,
            "features": ["Offline sync"],
            "question": "Q1? | Q2?",
            "provenance": {
                "product_name": "AI Tutor",
                "panel_size": 3,
                "tested_features": ["Offline sync"],
                "research_questions": ["Q1?", "Q2?"],
                "execution_config": {"rag_mode": "hybrid_lsa"},
            },
        }
    )
    assert dup_cfg["questions"] == ["Q1?", "Q2?"]
    assert dup_cfg["rag_mode"] == "hybrid_lsa"

    delete_study_template(tpl["template_id"], db_path=db_file)
    assert load_study_templates(db_path=db_file) == []


def test_persona_preview_source_label_and_similarity_warnings(tmp_path):
    db_file = tmp_path / "personas.db"
    existing = PersonaProfile(
        persona_id="C-101",
        name="Kavya",
        age=24,
        city="Bengaluru",
        occupation="Designer",
        income_bracket="₹70k/mo",
        budget="Medium",
        behavior="Price conscious",
        device="iOS",
        primary_pain_point="Too many subscriptions",
        interest="Design",
        psychology=PsychologyProfile(price_sensitivity="High"),
    )
    saved = save_custom_persona(existing, db_path=db_file, source_label="ai_generated")
    assert saved["source_label"] == "ai_generated"

    near_dupe = {
        "persona_id": "C-102",
        "name": "Meera",
        "age": 25,
        "city": "Bengaluru",
        "occupation": "Designer",
        "income_bracket": "₹70k/mo",
        "budget": "Medium",
        "behavior": "Price conscious",
        "device": "iOS",
        "primary_pain_point": "Too many subscriptions",
        "interest": "Design",
        "source_label": "manual",
        "psychology": {
            "risk_taking": "Medium",
            "price_sensitivity": "Low",  # triggers consistency conflict too!
            "brand_loyalty": "Medium",
            "technology_adoption": "Medium",
        },
    }
    prev = preview_custom_persona(near_dupe, existing_personas=[saved], similarity_threshold=0.8)
    assert prev["valid"] is True
    assert prev["similarity_warnings"]
    assert any("Low price_sensitivity" in w for w in prev["consistency_warnings"])


def test_stage_telemetry_and_cooperative_cancellation(tmp_path, monkeypatch):
    router = LLMRouter(settings=Settings(gemini_api_key=None, groq_api_key=None))
    monkeypatch.setattr(router, "check_ollama_available", lambda: False)
    mem = UserMemory(session_id="stage-test", db_path=tmp_path / "stage.db")

    events: list[dict] = []
    study = run_research_study(
        product_name="FocusApp",
        questions=["Useful?"],
        features=["Pomodoro"],
        num_users=2,
        memory=mem,
        router=router,
        allow_baseline=True,
        stage_event_callback=events.append,
    )
    assert len(study["stage_telemetry"]) == 6
    assert all(s["status"] == "completed" for s in study["stage_telemetry"])
    assert any(e["status"] == "completed" and e["count_label"] == "2 evals" for e in events)

    # Cooperative cancellation mid-study must halt cleanly and NEVER fake stage completion
    cancel_events: list[dict] = []
    call_counter = {"n": 0}

    def _cancel_after_second_check() -> bool:
        call_counter["n"] += 1
        return call_counter["n"] >= 3

    with pytest.raises(StudyCancelledError):
        run_research_study(
            product_name="FocusApp",
            questions=["Useful?"],
            features=["Pomodoro"],
            num_users=2,
            memory=mem,
            router=router,
            allow_baseline=True,
            cancel_check=_cancel_after_second_check,
            stage_event_callback=cancel_events.append,
        )
    assert any(e["status"] == "cancelled" for e in cancel_events)
    assert not any(e["stage_idx"] == 5 and e["status"] == "completed" for e in cancel_events)


def test_journey_friction_and_rating_distribution():
    users_df = pd.DataFrame(
        [
            {
                "persona_id": "P-001",
                "name": "Asha",
                "behavior": "Price conscious",
                "primary_pain_point": "High subscription cost",
                "adoption_score": 52,
                "journey": "Discover -> Onboarding -> Check Pricing -> Abandon",
            }
        ]
    )
    features_df = pd.DataFrame(
        [
            {
                "persona_id": "P-001",
                "user": "Asha",
                "feature": "Pricing Tier",
                "rating": 2,
                "sentiment": "Negative / Skeptical",
                "polarity_score": -0.6,
                "key_driver": "cost",
                "feedback": "₹499/mo feels steep for students.",
            }
        ]
    )
    interviews_df = pd.DataFrame(
        [
            {
                "persona_id": "P-001",
                "name": "Asha",
                "question": "Would you pay?",
                "answer": "Not without a lower student plan.",
                "sentiment": "Skeptical",
                "polarity_score": -0.4,
            }
        ]
    )

    dist = feature_rating_distribution_df(features_df)
    assert len(dist) == 5
    assert int(dist[dist["score_num"] == 2]["count"].iloc[0]) == 1

    friction = compute_persona_journey_friction(users_df, features_df, interviews_df, "Asha")
    assert friction["friction_count"] == 2
    assert friction["friction_features"][0]["feature"] == "Pricing Tier"
    assert len(friction["skeptical_quotes"]) == 1


def test_phase3_streamlit_all_tabs_render_after_study(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(LLMRouter, "check_ollama_available", lambda self: False)
    monkeypatch.setattr(LLMRouter, "get_crewai_llm", lambda self: None)
    monkeypatch.setattr(LLMRouter, "generate", _mock_llm_generate)

    orig_save = exp_mgr.save_experiment

    def isolated_save(**kwargs):
        kwargs["output_dir"] = str(tmp_path / "experiments")
        kwargs["db_path"] = tmp_path / "research.db"
        return orig_save(**kwargs)

    monkeypatch.setattr(exp_mgr, "save_experiment", isolated_save)

    orig_init = UserMemory.__init__

    def isolated_mem_init(self, session_id=None, db_path=None):
        orig_init(self, session_id=session_id, db_path=tmp_path / "research.db")

    monkeypatch.setattr(UserMemory, "__init__", isolated_mem_init)
    monkeypatch.setattr(p_gen, "load_custom_personas", lambda db_path=None: [])

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 0

    # Verify empty-state rendering across card tabs before study launch
    for pre_page in (
        "Insights & Synthesis",
        "1-on-1 Interview",
        "Feedback & User Journey",
        "Research Reports",
    ):
        next(b for b in at.sidebar.button if pre_page in b.label).click().run()
        assert not at.exception
    next(b for b in at.sidebar.button if "Home" in b.label).click().run()
    assert not at.exception

    next(ti for ti in at.text_input if ti.label == "Product Name").set_value("SLURP Study Planner")
    next(sl for sl in at.slider if "Panel Size" in sl.label).set_value(2)
    next(ta for ta in at.text_area if "Features to Test" in ta.label).set_value(
        "AI schedule builder, student discount"
    )
    next(ta for ta in at.text_area if "Research Questions" in ta.label).set_value(
        "Would you pay ₹499/month?"
    )
    next(b for b in at.button if "Run User Research" in b.label).click().run()
    assert not at.exception

    # Navigate through Insights & Synthesis, Feedback & User Journey, Research Reports, and Validation & Archive
    for page_name in (
        "Insights & Synthesis",
        "Feedback & User Journey",
        "Research Reports",
        "Validation & Archive",
    ):
        next(b for b in at.sidebar.button if page_name in b.label).click().run()
        assert not at.exception
