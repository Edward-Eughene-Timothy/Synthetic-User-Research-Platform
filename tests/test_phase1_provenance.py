import json
import sqlite3
from pathlib import Path

import pytest

from src import agents as agents_mod
from src.config import (
    APP_VERSION,
    CALIBRATION_VERSION,
    PROMPT_VERSION,
    SCHEMA_VERSION,
    Settings,
)
from src.experiment_manager import (
    load_all_experiments,
    load_experiment_detail,
    save_experiment,
)
from src.llm_router import LLMCallResult, LLMRouter
from src.memory_manager import UserMemory
from src.rag_store import ingest_document
from src.schemas import (
    FeatureEvaluation,
    InterviewTurn,
    LLMInsightDraft,
    PersonaBatch,
    PersonaProfile,
    PersonaStudyOutput,
    PsychologyProfile,
    ResearchPlan,
    StudyInsights,
)


def _create_legacy_db(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE experiments (
                experiment_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                product TEXT NOT NULL,
                question TEXT NOT NULL,
                features_json TEXT NOT NULL,
                number_of_users INTEGER NOT NULL,
                status TEXT NOT NULL,
                result TEXT NOT NULL,
                payload_json TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO experiments
            (experiment_id, timestamp, product, question, features_json, number_of_users, status, result, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy_001",
                "2026-12-07T10:00:00+00:00",
                "LegacyProduct",
                "Old Q?",
                json.dumps(["Old Feature"]),
                3,
                "completed",
                "Top feature: Old Feature (4.0/5)",
                json.dumps({"insights": {"executive_summary": "Old summary"}}),
            ),
        )


def test_idempotent_sqlite_migration_preserves_legacy_and_persists_json_sqlite(tmp_path):
    db_file = tmp_path / "legacy.db"
    exp_dir = tmp_path / "experiments"
    _create_legacy_db(db_file)

    # First read migrates schema cleanly while preserving legacy row without inventing provenance
    before = load_all_experiments(output_dir=str(exp_dir), db_path=db_file)
    assert len(before) == 1
    assert before[0]["experiment_id"] == "legacy_001"
    assert before[0]["provenance"] is None

    # Idempotent re-save with provenance
    prov = {
        "app_version": APP_VERSION,
        "timestamp": "2026-12-11T12:00:00+00:00",
        "product_name": "AI Tutor",
        "research_questions": ["Pricing?"],
        "tested_features": ["Pay-as-you-go"],
        "panel_size": 2,
        "persona_ids": ["P-1001", "P-1002"],
        "primary_llm_provider": "gemini",
        "primary_model_id": "gemini/gemini-3.5-flash-lite",
        "providers_used": ["gemini", "groq"],
        "models_used": ["gemini/gemini-3.5-flash-lite", "groq/qwen/qwen3.8-27b"],
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "calibration_version": CALIBRATION_VERSION,
    }
    saved = save_experiment(
        product="AI Tutor",
        num_users=2,
        top_result="Top feature: Pay-as-you-go (4.5/5)",
        question="Pricing?",
        features=["Pay-as-you-go"],
        output_dir=str(exp_dir),
        db_path=db_file,
        payload={"insights": {"executive_summary": "New summary"}},
        provenance=prov,
    )

    exp_id = saved["experiment_id"]
    json_path = exp_dir / f"experiment_{exp_id}.json"
    assert json_path.exists()
    json_data = json.loads(json_path.read_text(encoding="utf-8"))
    assert json_data["provenance"]["experiment_id"] == exp_id
    assert json_data["provenance"]["providers_used"] == ["gemini", "groq"]

    all_exps = load_all_experiments(output_dir=str(exp_dir), db_path=db_file)
    assert len(all_exps) == 2

    legacy_detail = load_experiment_detail("legacy_001", output_dir=str(exp_dir), db_path=db_file)
    assert legacy_detail is not None
    assert legacy_detail["provenance"] is None
    assert legacy_detail["payload"]["insights"]["executive_summary"] == "Old summary"

    new_detail = load_experiment_detail(exp_id, output_dir=str(exp_dir), db_path=db_file)
    assert new_detail is not None
    assert new_detail["provenance"]["models_used"] == [
        "gemini/gemini-3.5-flash-lite",
        "groq/qwen/qwen3.8-27b",
    ]


def test_failed_persistence_raises_cleanly(tmp_path):
    blocker_file = tmp_path / "not_a_directory"
    blocker_file.write_text("occupied", encoding="utf-8")

    with pytest.raises((FileExistsError, NotADirectoryError, OSError)):
        save_experiment(
            product="AI Tutor",
            num_users=2,
            top_result="Failed save check",
            output_dir=str(blocker_file),
            db_path=tmp_path / "ok.db",
        )


def test_multi_provider_multi_model_provenance_and_optional_diagnostic_failure(tmp_path, monkeypatch):
    db_file = tmp_path / "study.db"
    exp_dir = tmp_path / "exps"
    ingest_document("tutor_brief.txt", "AI Tutor supports pay-as-you-go billing for students.", db_path=db_file)

    router = LLMRouter(
        settings=Settings(
            gemini_api_key="fake-gemini",
            groq_api_key="fake-groq",
            db_path=db_file,
            experiments_dir=exp_dir,
        )
    )

    # Bypass CrewAI wrapper so coordinator goes directly via deterministic mocked router.generate
    monkeypatch.setattr(
        agents_mod,
        "_build_research_plan_crewai",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("use direct mock")),
    )
    # Route RAG retrieval inside agents to our temp DB
    monkeypatch.setattr(
        agents_mod,
        "retrieve_context",
        lambda q, top_k=4: [{"source": "tutor_brief.txt", "snippet": "Pay-as-you-go for students.", "score": "0.91"}],
    )
    # Simulate an optional diagnostic failure in detect_similar_responses -> study must still succeed!
    monkeypatch.setattr(
        agents_mod,
        "detect_similar_responses",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("simulated optional diagnostic error")),
    )

    p1 = PersonaProfile(
        persona_id="P-1001",
        name="Aarav",
        age=21,
        city="Chennai",
        occupation="College Student",
        income_bracket="₹0 – ₹15k/mo",
        budget="Low",
        behavior="Price conscious",
        device="Android (Mid-range)",
        primary_pain_point="Tight budget",
        interest="Education",
        psychology=PsychologyProfile(price_sensitivity="High"),
    )
    p2 = PersonaProfile(
        persona_id="P-1002",
        name="Diya",
        age=29,
        city="Bengaluru",
        occupation="Software Engineer",
        income_bracket="₹80k – ₹2L/mo",
        budget="High",
        behavior="Technology focused",
        device="iOS",
        primary_pain_point="Clunky UX",
        interest="Technology",
        psychology=PsychologyProfile(technology_adoption="High"),
    )

    persona_call_idx = {"n": 0}

    def fake_generate(self, system_prompt, user_prompt, response_model, **kwargs):
        if response_model is ResearchPlan:
            res = LLMCallResult(
                text="{}",
                parsed=ResearchPlan(
                    study_goal="Test pricing",
                    target_segments=["Price conscious", "Technology focused"],
                    survey_focus=["Pay-as-you-go"],
                    interview_probes=["Pricing fit?"],
                    journey_template=["Discover", "Try", "Pay", "Retain"],
                ),
                provider="gemini",
                model="gemini/gemini-3.5-flash-lite",
                mode="agentic",
                prompt_tokens=40,
                completion_tokens=30,
                latency_ms=10.0,
            )
        elif response_model is PersonaBatch:
            res = LLMCallResult(
                text="{}",
                parsed=PersonaBatch(personas=[p1, p2]),
                provider="groq",
                model="groq/qwen/qwen3.8-27b",
                mode="agentic",
                prompt_tokens=60,
                completion_tokens=90,
                latency_ms=15.0,
            )
        elif response_model is PersonaStudyOutput:
            persona_call_idx["n"] += 1
            if persona_call_idx["n"] == 1:
                prov, mod, mode = "groq", "groq/qwen/qwen3.8-27b", "agentic"
            else:
                prov, mod, mode = "ollama", "qwen3.5:4b", "single_task"
            res = LLMCallResult(
                text="{}",
                parsed=PersonaStudyOutput(
                    evaluations=[
                        FeatureEvaluation(
                            feature="Pay-as-you-go",
                            rating=5 if persona_call_idx["n"] == 1 else 3,
                            sentiment="Positive" if persona_call_idx["n"] == 1 else "Neutral",
                            polarity_score=0.7 if persona_call_idx["n"] == 1 else 0.0,
                            feedback="Fits budget cleanly without monthly lock-in." if persona_call_idx["n"] == 1 else "Okay for occasional use.",
                            key_driver="flexibility",
                        )
                    ],
                    journey_steps=["Discover App", "Test Tutor", "Check Billing", "Adopt Weekly"],
                    interview_turns=[
                        InterviewTurn(
                            question="Pricing fit?",
                            answer="Pay-as-you-go fits my exam cycle.",
                            sentiment="Positive",
                            polarity_score=0.5,
                            adoption_score=80,
                        )
                    ],
                ),
                provider=prov,
                model=mod,
                mode=mode,
                prompt_tokens=80,
                completion_tokens=70,
                latency_ms=20.0,
            )
        elif response_model is StudyInsights:
            res = LLMCallResult(
                text="{}",
                parsed=StudyInsights(
                    executive_summary="Flexible billing appeals strongly to students.",
                    feature_sentiment_verdict="Positive sentiment for Pay-as-you-go.",
                    key_themes=["Exam-cycle flexibility"],
                    top_opportunities=["Highlight pay-per-pack"],
                    probe_followups=["Preferred recharge size?"],
                    structured_insights=[
                        LLMInsightDraft(
                            title="Students value flexible billing",
                            category="pricing",
                            interpretation="Students favor pay-as-you-go over fixed commitments.",
                            relevant_features=["Pay-as-you-go"],
                            supporting_evidence_ids=["EV-P-1001-F001"],
                            contradictory_evidence_ids=[],
                            recommended_action="Launch student packs.",
                        )
                    ],
                ),
                provider="gemini",
                model="gemini/gemini-3.5-flash-lite",
                mode="agentic",
                prompt_tokens=90,
                completion_tokens=60,
                latency_ms=12.0,
            )
        else:
            raise AssertionError(f"Unexpected response_model: {response_model}")

        self.last_provider_used = res.provider
        self.last_mode = res.mode
        self.telemetry.append(res)
        return res

    monkeypatch.setattr(LLMRouter, "generate", fake_generate)

    mem = UserMemory(session_id="prov-test", db_path=db_file)
    study = agents_mod.run_research_study(
        product_name="AI Tutor",
        questions=["Pricing fit?"],
        features=["Pay-as-you-go"],
        num_users=2,
        memory=mem,
        router=router,
    )

    prov = study["provenance"]
    assert prov["app_version"] == APP_VERSION
    assert prov["prompt_version"] == PROMPT_VERSION
    assert prov["schema_version"] == SCHEMA_VERSION
    assert prov["calibration_version"] == CALIBRATION_VERSION
    assert prov["rag_document_ids"] == ["tutor_brief.txt"]
    assert set(prov["providers_used"]) == {"gemini", "groq", "ollama"}
    assert set(prov["models_used"]) == {
        "gemini/gemini-3.5-flash-lite",
        "groq/qwen/qwen3.8-27b",
        "qwen3.5:4b",
    }
    assert prov["stage_models"]["coordinator"]["model"] == "gemini/gemini-3.5-flash-lite"
    assert prov["stage_models"]["audience"]["model"] == "groq/qwen/qwen3.8-27b"
    assert len(prov["persona_executions"]) == 2
    assert {pe["model"] for pe in prov["persona_executions"]} == {
        "groq/qwen/qwen3.8-27b",
        "qwen3.5:4b",
    }
    assert study["execution_meta"]["diagnostic_warnings"]
    assert study["similar_responses"] == []
