import pandas as pd
import pytest

from src.config import Settings
from src.insights import build_evidence_catalog, build_study_insights
from src.llm_router import LLMCallResult, LLMRouter
from src.schemas import LLMInsightDraft, StudyInsights


def _sample_dfs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users_df = pd.DataFrame(
        [
            {"persona_id": "P-001", "name": "Aarav", "behavior": "Price conscious", "adoption_score": 82},
            {"persona_id": "P-002", "name": "Meera", "behavior": "Value focused", "adoption_score": 55},
        ]
    )
    features_df = pd.DataFrame(
        [
            {
                "persona_id": "P-001",
                "user": "Aarav",
                "behavior": "Price conscious",
                "feature": "Pay-as-you-go pricing",
                "rating": 5,
                "sentiment": "Positive",
                "polarity_score": 0.7,
                "key_driver": "flexibility",
                "feedback": "Pay-as-you-go pricing matches my irregular study budget.",
            },
            {
                "persona_id": "P-002",
                "user": "Meera",
                "behavior": "Value focused",
                "feature": "Pay-as-you-go pricing",
                "rating": 2,
                "sentiment": "Negative / Skeptical",
                "polarity_score": -0.5,
                "key_driver": "predictability",
                "feedback": "Per-session billing makes monthly budgeting unpredictable.",
            },
        ]
    )
    interviews_df = pd.DataFrame(
        [
            {
                "persona_id": "P-001",
                "user": "Aarav",
                "behavior": "Price conscious",
                "question": "Why would you switch?",
                "answer": "Only if there are no upfront lock-in fees before exams.",
                "sentiment": "Positive",
                "polarity_score": 0.4,
            },
        ]
    )
    return users_df, features_df, interviews_df


def test_deterministic_evidence_catalog_and_fabricated_citation_rejection(monkeypatch):
    users_df, features_df, interviews_df = _sample_dfs()
    catalog = build_evidence_catalog(features_df, interviews_df)

    assert list(catalog.keys()) == [
        "EV-P-001-F001",
        "EV-P-002-F002",
        "EV-P-001-I001",
    ]
    assert catalog["EV-P-001-F001"].evidence_kind == "quantitative"
    assert catalog["EV-P-001-I001"].evidence_kind == "qualitative"

    router = LLMRouter(settings=Settings(gemini_api_key="fake", groq_api_key=None))

    mocked = StudyInsights(
        executive_summary="Synthetic summary of pricing reactions.",
        feature_sentiment_verdict="Mixed pricing polarity across segments.",
        key_themes=["Flexible billing appeals to students"],
        top_opportunities=["Add predictable cap to pay-as-you-go"],
        probe_followups=["What monthly spend cap feels safe?"],
        structured_insights=[
            LLMInsightDraft(
                title="Pricing flexibility drives student interest",
                category="pricing",
                interpretation="Flexible pricing removes commitment barriers for budget-sensitive learners.",
                relevant_features=["Pay-as-you-go pricing"],
                # Includes 1 valid Quant, 1 valid Qual, AND 1 fabricated ID!
                supporting_evidence_ids=["EV-P-001-F001", "EV-P-001-I001", "EV-FAKE-999"],
                contradictory_evidence_ids=[],
                recommended_action="Offer capped pay-as-you-go tiers.",
            ),
            LLMInsightDraft(
                title="Completely unsupported hallucinated claim",
                category="general",
                interpretation="Users demanded AR glasses integration.",
                relevant_features=[],
                supporting_evidence_ids=["EV-P9999-F999"],
                contradictory_evidence_ids=[],
                recommended_action="Ignore.",
            ),
        ],
    )

    monkeypatch.setattr(
        router,
        "generate",
        lambda **kwargs: LLMCallResult(
            text=mocked.model_dump_json(),
            parsed=mocked,
            provider="gemini",
            model="gemini-mock",
            mode="agentic",
            prompt_tokens=100,
            completion_tokens=80,
            latency_ms=10.0,
        ),
    )

    out = build_study_insights(
        product_name="AI Tutor",
        users_df=users_df,
        features_df=features_df,
        interviews_df=interviews_df,
        router=router,
    )

    assert "Synthetic Research" in out["synthetic_disclaimer"]
    assert out["evidence_catalog_size"] == 3
    assert set(out["rejected_fabricated_citations"]) == {"EV-FAKE-999", "EV-P9999-F999"}

    first, second = out["evidence_insights"]
    assert first["validation_status"] == "partially_grounded"
    assert first["rejected_citations"] == ["EV-FAKE-999"]
    assert first["quantitative_evidence_count"] == 1
    assert first["qualitative_evidence_count"] == 1
    assert first["supporting_persona_ids"] == ["P-001"]
    assert [r["verbatim_quote"] for r in first["supporting_evidence"]] == [
        "Pay-as-you-go pricing matches my irregular study budget.",
        "Only if there are no upfront lock-in fees before exams.",
    ]
    # Deterministically surfaced opposing feedback for Pay-as-you-go pricing even though LLM left it blank
    assert len(first["contradictory_evidence"]) == 1
    assert first["contradictory_evidence"][0]["persona_id"] == "P-002"
    assert "Small synthetic panel (n=2)" in first["confidence_note"]
    assert first["is_synthetic"] is True

    # Purely fabricated claim must be flagged rejected with 0 verified evidence
    assert second["validation_status"] == "ungrounded_rejected"
    assert second["evidence_count"] == 0
    assert second["supporting_evidence"] == []


def test_baseline_insights_and_failure_modes():
    users_df, features_df, interviews_df = _sample_dfs()

    with pytest.raises(RuntimeError, match="No live LLM"):
        build_study_insights("AI Tutor", users_df, features_df, interviews_df, router=None, allow_baseline=False)

    router = LLMRouter(settings=Settings(gemini_api_key="fake", groq_api_key=None))
    with pytest.raises(ValueError, match="empty simulation results"):
        build_study_insights("AI Tutor", pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), router=router)

    baseline = build_study_insights(
        "AI Tutor", users_df, features_df, interviews_df, router=None, allow_baseline=True
    )
    assert baseline["evidence_catalog_size"] == 3
    assert len(baseline["evidence_insights"]) == 1
    ins = baseline["evidence_insights"][0]
    assert ins["is_synthetic"] is True
    assert len(ins["contradictory_evidence"]) == 1
    assert ins["contradictory_evidence"][0]["persona_id"] == "P-002"
