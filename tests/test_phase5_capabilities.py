import io

import pandas as pd
import pytest
from pypdf import PdfReader

from src.research_studio import (
    WHAT_IF_DISCLAIMER,
    build_persona_comparison,
    build_report_payload_from_experiment,
    build_report_payload_from_study,
    compare_experiments,
    generate_research_report_csv,
    generate_research_report_html,
    generate_research_report_json,
    generate_research_report_markdown,
    generate_research_report_pdf,
    run_what_if_simulation,
)
from src.schemas import PersonaProfile, PsychologyProfile


def _personas() -> list[dict]:
    return [
        PersonaProfile(
            persona_id="P-101",
            name="Aarav",
            age=20,
            city="Chennai",
            occupation="College Student",
            income_bracket="₹10k/mo",
            budget="Low",
            behavior="Price conscious",
            device="Android",
            primary_pain_point="Subscription lock-in",
            interest="Education",
            psychology=PsychologyProfile(price_sensitivity="High"),
        ).model_dump(),
        PersonaProfile(
            persona_id="P-102",
            name="Diya",
            age=30,
            city="Bengaluru",
            occupation="Software Engineer",
            income_bracket="₹1.2L/mo",
            budget="High",
            behavior="Technology focused",
            device="iOS",
            primary_pain_point="Manual clutter",
            interest="Productivity",
            psychology=PsychologyProfile(technology_adoption="High", price_sensitivity="Low"),
        ).model_dump(),
    ]


def test_what_if_simulator_shared_panel_deltas_and_disclaimer():
    shared = _personas()
    scenarios = [
        {"name": "Scenario A", "features": ["₹499/month paid plan"]},
        {"name": "Scenario B", "features": ["₹299/month student discount"]},
        {"name": "Scenario C", "features": ["Free pay-as-you-go student tier"]},
    ]
    out = run_what_if_simulation(
        product_name="AI Tutor",
        scenarios=scenarios,
        shared_personas=shared,
        questions=["Would you pay monthly for this option?"],
        router=None,
        allow_baseline=True,
    )

    assert out["shared_persona_ids"] == ["P-101", "P-102"]
    assert out["disclaimer"] == WHAT_IF_DISCLAIMER
    assert len(out["scenarios"]) == 3
    assert out["scenarios"][0]["rating_delta_vs_base"] == 0.0
    assert all(sc["is_simulated_scenario"] is True for sc in out["scenarios"])

    with pytest.raises(ValueError, match="at least 2 scenarios"):
        run_what_if_simulation("AI Tutor", [scenarios[0]], shared, ["Q?"], allow_baseline=True)


def test_persona_comparison_and_experiment_comparison():
    users_df = pd.DataFrame(
        [
            {
                "persona_id": "P-101",
                "name": "Aarav",
                "age": 20,
                "city": "Chennai",
                "occupation": "Student",
                "budget": "Low",
                "behavior": "Price conscious",
                "risk_taking": "Low",
                "price_sensitivity": "High",
                "brand_loyalty": "Low",
                "technology_adoption": "Medium",
                "primary_pain_point": "High cost",
                "customer_sentiment": "Negative / Skeptical",
                "adoption_score": 45,
                "journey": "Discover -> Check Price -> Leave",
            },
            {
                "persona_id": "P-102",
                "name": "Diya",
                "age": 30,
                "city": "Bengaluru",
                "occupation": "Engineer",
                "budget": "High",
                "behavior": "Technology focused",
                "risk_taking": "High",
                "price_sensitivity": "Low",
                "brand_loyalty": "Medium",
                "technology_adoption": "High",
                "primary_pain_point": "Slow tools",
                "customer_sentiment": "Positive",
                "adoption_score": 88,
                "journey": "Discover -> Automate -> Adopt",
            },
        ]
    )
    features_df = pd.DataFrame(
        [
            {
                "persona_id": "P-101",
                "user": "Aarav",
                "feature": "AI Tutor",
                "rating": 2,
                "sentiment": "Negative / Skeptical",
                "polarity_score": -0.5,
                "key_driver": "price",
                "feedback": "Too pricey for students.",
            },
            {
                "persona_id": "P-102",
                "user": "Diya",
                "feature": "AI Tutor",
                "rating": 5,
                "sentiment": "Positive",
                "polarity_score": 0.8,
                "key_driver": "speed",
                "feedback": "Fast explanations.",
            },
        ]
    )
    interviews_df = pd.DataFrame(
        [
            {"persona_id": "P-101", "name": "Aarav", "question": "Cost?", "answer": "Too steep.", "sentiment": "Skeptical"},
            {"persona_id": "P-102", "name": "Diya", "question": "Cost?", "answer": "Reasonable.", "sentiment": "Positive"},
        ]
    )

    studio = build_persona_comparison(users_df, ["Aarav", "Diya"], features_df, interviews_df)
    assert len(studio["personas"]) == 2
    assert len(studio["feature_matrix"]) == 1
    aarav_det = next(p for p in studio["personas"] if p["name"] == "Aarav")
    assert aarav_det["friction_count"] == 2
    assert len(aarav_det["objections"]) == 1

    exp_a = {
        "experiment_id": "EXP-A",
        "product": "AI Tutor v1",
        "number_of_users": 2,
        "features": ["Monthly Plan"],
        "question": "Fair pricing?",
        "provenance": {
            "product_name": "AI Tutor v1",
            "panel_size": 2,
            "tested_features": ["Monthly Plan"],
            "research_questions": ["Fair pricing?"],
            "models_used": ["gemini-3.5-flash-lite"],
        },
        "payload": {
            "feature_statistics": [
                {"feature_name": "Monthly Plan", "mean_rating": 2.5, "mean_polarity": -0.3, "opposing_sentiment_records": []}
            ],
            "insights": {"key_themes": ["Price barrier", "Legacy clutter"]},
        },
    }
    exp_b = {
        "experiment_id": "EXP-B",
        "product": "AI Tutor v2",
        "number_of_users": 4,
        "features": ["Monthly Plan"],
        "question": "Fair pricing?",
        "provenance": {
            "product_name": "AI Tutor v2",
            "panel_size": 4,
            "tested_features": ["Monthly Plan"],
            "research_questions": ["Fair pricing?"],
            "models_used": ["groq/qwen/qwen3.8-27b"],
        },
        "payload": {
            "feature_statistics": [
                {"feature_name": "Monthly Plan", "mean_rating": 4.2, "mean_polarity": 0.5, "opposing_sentiment_records": [{"persona_id": "P-1"}]}
            ],
            "insights": {"key_themes": ["Price barrier", "Strong adoption"]},
        },
    }
    cmp_out = compare_experiments(exp_a, exp_b)
    assert cmp_out["is_strictly_comparable"] is False
    assert cmp_out["configuration_differences"]
    assert cmp_out["feature_deltas"][0]["rating_diff_b_minus_a"] == pytest.approx(1.7, abs=0.01)
    assert cmp_out["newly_appearing_themes"] == ["Strong adoption"]
    assert cmp_out["disappearing_themes"] == ["Legacy clutter"]


def test_research_report_generator_csv_and_valid_pdf():
    users_df = pd.DataFrame(
        [
            {
                "persona_id": "P-101",
                "name": "Aarav",
                "age": 20,
                "city": "Chennai",
                "occupation": "Student",
                "budget": "Low",
                "behavior": "Price conscious",
                "adoption_score": 76,
                "customer_sentiment": "Positive",
            }
        ]
    )
    features_df = pd.DataFrame(
        [
            {
                "persona_id": "P-101",
                "user": "Aarav",
                "feature": "Student Discount",
                "rating": 5,
                "sentiment": "Positive",
                "polarity_score": 0.8,
                "key_driver": "price",
                "feedback": "Makes monthly study affordable.",
            }
        ]
    )
    interviews_df = pd.DataFrame(
        [
            {
                "persona_id": "P-101",
                "name": "Aarav",
                "question": "What helps adoption?",
                "answer": "Student discount + offline notes.",
                "sentiment": "Positive",
                "polarity_score": 0.6,
            }
        ]
    )
    insights = {
        "executive_summary": "Student pricing unlocks strong interest.",
        "feature_sentiment_verdict": "Student Discount leads with 5/5.",
        "top_opportunities": ["Bundle offline mode with student tier"],
        "evidence_insights": [
            {
                "insight_id": "INS-001",
                "title": "Discount affordability",
                "validation_status": "grounded",
                "evidence_count": 1,
                "llm_interpretation": "Affordable student tiers reduce budget anxiety.",
            }
        ],
        "probe_followups": ["Would annual billing lower churn?"],
    }

    report = build_report_payload_from_study(
        product_name="AI Tutor",
        questions=["What helps adoption?"],
        features=["Student Discount"],
        users_df=users_df,
        features_df=features_df,
        interviews_df=interviews_df,
        insights=insights,
        provenance={"providers_used": ["gemini"], "models_used": ["gemini-3.5-flash-lite"], "app_version": "0.2.0"},
        diversity_report={"diversity_limitations": ["Small panel (n=1)."]},
    )

    csv_bytes = generate_research_report_csv(report)
    csv_text = csv_bytes.decode("utf-8")
    assert "1_executive_summary" in csv_text
    assert "13_validation_recommendations" in csv_text
    assert "Student Discount" in csv_text

    pdf_bytes = generate_research_report_pdf(report)
    assert pdf_bytes.startswith(b"%PDF-1.4")
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1
    full_pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "1. Executive Summary" in full_pdf_text
    assert "13. Validation Recommendations" in full_pdf_text


def test_synthetic_users_style_markdown_html_json_and_archive_report():
    users_df = pd.DataFrame(
        [
            {
                "persona_id": "P-201",
                "name": "Meera",
                "age": 24,
                "city": "Pune",
                "occupation": "Product Designer",
                "budget": "Medium",
                "behavior": "Design sensitive",
                "risk_taking": "Medium",
                "price_sensitivity": "High",
                "brand_loyalty": "Low",
                "technology_adoption": "High",
                "primary_pain_point": "Onboarding friction",
                "adoption_score": 82,
                "customer_sentiment": "Positive",
                "journey": "Discover -> Onboarding -> Drop-off -> Retry",
            },
            {
                "persona_id": "P-202",
                "name": "Kabir",
                "age": 31,
                "city": "Delhi",
                "occupation": "Freelancer",
                "budget": "Low",
                "behavior": "Price conscious",
                "risk_taking": "Low",
                "price_sensitivity": "High",
                "brand_loyalty": "Low",
                "technology_adoption": "Medium",
                "primary_pain_point": "High subscription cost",
                "adoption_score": 48,
                "customer_sentiment": "Negative / Skeptical",
                "journey": "Discover -> Pricing Page -> Leave",
            },
        ]
    )
    features_df = pd.DataFrame(
        [
            {
                "persona_id": "P-201",
                "user": "Meera",
                "feature": "Pay-As-You-Go",
                "rating": 5,
                "sentiment": "Positive",
                "polarity_score": 0.85,
                "key_driver": "flexibility",
                "feedback": "Paying per session matches sporadic usage.",
            },
            {
                "persona_id": "P-202",
                "user": "Kabir",
                "feature": "Pay-As-You-Go",
                "rating": 2,
                "sentiment": "Negative / Skeptical",
                "polarity_score": -0.55,
                "key_driver": "budget",
                "feedback": "Hidden per-session charges add up quickly.",
            },
        ]
    )
    interviews_df = pd.DataFrame(
        [
            {
                "persona_id": "P-201",
                "name": "Meera",
                "question": "Would pay-as-you-go make you try it?",
                "answer": "Yes, zero upfront lock-in lowers risk.",
                "sentiment": "Positive",
                "polarity_score": 0.7,
            }
        ]
    )
    insights = {
        "executive_summary": "Flexible pricing reduces trial friction but per-use transparency matters.",
        "feature_sentiment_verdict": "Pay-As-You-Go divides flexibility seekers and strict budgets.",
        "top_opportunities": ["Show real-time session spend caps"],
        "evidence_insights": [
            {
                "insight_id": "INS-01",
                "title": "Flexible pricing lowers adoption barrier",
                "category": "pricing",
                "validation_status": "grounded",
                "evidence_count": 2,
                "supporting_persona_ids": ["P-201"],
                "llm_interpretation": "Sporadic users prefer flexible tiers without monthly lock-in.",
                "recommended_action": "Cap per-session charges with a transparent monthly ceiling.",
                "supporting_evidence": [
                    {
                        "evidence_id": "EV-1",
                        "persona_id": "P-201",
                        "persona_name": "Meera",
                        "feature_name": "Pay-As-You-Go",
                        "sentiment": "Positive",
                        "verbatim_quote": "Paying per session matches sporadic usage.",
                    }
                ],
                "contradictory_evidence": [
                    {
                        "evidence_id": "EV-2",
                        "persona_id": "P-202",
                        "persona_name": "Kabir",
                        "sentiment": "Negative / Skeptical",
                        "verbatim_quote": "Hidden per-session charges add up quickly.",
                    }
                ],
            }
        ],
        "probe_followups": ["Does a weekly cap relieve budget anxiety?"],
    }

    report = build_report_payload_from_study(
        product_name="AI Tutor",
        questions=["Would pay-as-you-go work?"],
        features=["Pay-As-You-Go"],
        users_df=users_df,
        features_df=features_df,
        interviews_df=interviews_df,
        insights=insights,
        provenance={"providers_used": ["gemini"], "models_used": ["gemini-3.5-flash-lite"], "app_version": "0.2.0"},
        rag_hits=[{"source": "pricing_brief.pdf", "text": "Target users prefer low-risk trials."}],
        author_name="UX Team",
        report_subtitle="Pricing Validation Readout",
    )

    assert report["kpis"]["panel_size"] == 2
    assert report["kpis"]["overall_mean_rating"] == 3.5
    assert report["report_metadata"]["rag_sources"] == ["pricing_brief.pdf"]
    assert report["ranked_insights"][0]["reach_pct"] == 50.0
    assert len(report["verbatim_quotes"]) == 3
    assert report["prioritized_recommendations"]

    md_full = generate_research_report_markdown(report, preset="Full Research Report")
    assert "## 1. Executive Summary (BLUF)" in md_full
    assert "[SYNTHETIC TRANSCRIPT]" in md_full
    assert "Reach: 1/2 (50.0%)" in md_full
    assert "pricing_brief.pdf" in md_full

    md_exec = generate_research_report_markdown(report, preset="Executive Brief (BLUF)")
    assert "## 3. Synthetic Personas Profiled" not in md_exec
    assert "## 10. Prioritized Recommendations & Validation Roadmap" in md_exec

    html_out = generate_research_report_html(report, preset="PM & Design Readout").decode("utf-8")
    assert "SYNTHETIC RESEARCH DISCLOSURE" in html_out
    assert "Feature Evaluation Scorecard" in html_out
    assert "[SYNTHETIC TRANSCRIPT]" in html_out

    json_out = generate_research_report_json(report).decode("utf-8")
    assert '"Pay-As-You-Go"' in json_out

    styled_pdf = generate_research_report_pdf(report, preset="Full Research Report")
    assert styled_pdf.startswith(b"%PDF-1.4")
    # Verify vector chart rectangles and color graphics commands exist in the stream
    assert b" re f" in styled_pdf
    pdf_reader = PdfReader(io.BytesIO(styled_pdf))
    assert len(pdf_reader.pages) >= 2
    pdf_txt = "\n".join(pg.extract_text() or "" for pg in pdf_reader.pages)
    assert "How Participants Felt Overall" in pdf_txt
    assert "Adoption Likelihood by Participant" in pdf_txt
    assert "Feature Ratings Comparison" in pdf_txt
    assert "Score Spread (1 to 5 Stars)" in pdf_txt
    assert "Average Score by User Group" in pdf_txt
    # Ensure plain-English phrasing replaced raw technical variable dumps
    assert "n_ev=" not in pdf_txt
    assert "budget=Low" not in pdf_txt
    assert "Mentioned by 1 of 2 users (50%)" in pdf_txt

    # Archived experiment reconstruction test (compact historical fallback + full results path)
    compact_exp = {
        "experiment_id": "EXP-ARCH-1",
        "timestamp": "2026-12-12T10:00:00",
        "product": "AI Tutor Legacy",
        "question": "Pricing fit?",
        "features": ["Pay-As-You-Go"],
        "number_of_users": 3,
        "result": "Strong preference for student tier.",
        "provenance": {"providers_used": ["groq"], "models_used": ["qwen"]},
        "payload": {"insights": {"top_opportunities": ["Add student cap"]}},
    }
    arch_report = build_report_payload_from_experiment(compact_exp)
    assert arch_report["product_name"] == "AI Tutor Legacy"
    assert arch_report["kpis"]["panel_size"] == 3
    assert "Strong preference for student tier." in arch_report["executive_summary"]
