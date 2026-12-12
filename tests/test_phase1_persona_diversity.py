import pandas as pd
import pytest

from src.analytics import detect_similar_responses
from src.calibration import resolve_segment_slot_counts, sample_calibrated_priors
from src.persona_generator import (
    compute_persona_attribute_similarity,
    detect_exact_duplicates,
    detect_similar_personas,
    validate_panel_diversity,
    validate_persona_consistency,
)


def _sample_persona(
    persona_id: str,
    name: str,
    *,
    age: int = 21,
    city: str = "Chennai",
    occupation: str = "College Student",
    income_bracket: str = "₹0 – ₹15k/mo",
    budget: str = "Low",
    behavior: str = "Price conscious",
    device: str = "Android (Mid-range)",
    pain: str = "Tight monthly budget and paywalls",
    interest: str = "Education",
    risk_taking: str = "Low",
    price_sensitivity: str = "High",
    brand_loyalty: str = "Low",
    technology_adoption: str = "Medium",
) -> dict:
    return {
        "persona_id": persona_id,
        "name": name,
        "age": age,
        "city": city,
        "occupation": occupation,
        "income_bracket": income_bracket,
        "budget": budget,
        "behavior": behavior,
        "device": device,
        "primary_pain_point": pain,
        "interest": interest,
        "psychology": {
            "risk_taking": risk_taking,
            "price_sensitivity": price_sensitivity,
            "brand_loyalty": brand_loyalty,
            "technology_adoption": technology_adoption,
        },
    }


def test_calibrated_segment_weights_and_invalid_inputs():
    counts = resolve_segment_slot_counts(
        4, {"Price conscious": 3, "Technology focused": 1}
    )
    assert counts == {"Price conscious": 3, "Technology focused": 1}

    priors = sample_calibrated_priors(4, segment_weights={"Price conscious": 3, "Technology focused": 1})
    assert [p["segment"] for p in priors] == [
        "Price conscious",
        "Price conscious",
        "Price conscious",
        "Technology focused",
    ]

    for bad in [
        {},
        {"Unknown Segment": 1},
        {"Price conscious": -1},
        {"Price conscious": 0, "Technology focused": 0},
    ]:
        with pytest.raises(ValueError):
            sample_calibrated_priors(3, segment_weights=bad)

    with pytest.raises(TypeError):
        sample_calibrated_priors(3, segment_weights={"Price conscious": True})


def test_exact_duplicates_vs_attribute_similarity_ignores_name():
    # Identical structured profile even with different ID/name
    p1 = _sample_persona("P-001", "Aarav")
    p2 = _sample_persona("P-002", "Vikram")

    dupes = detect_exact_duplicates([p1, p2])
    assert len(dupes) == 1
    assert dupes[0]["same_name"] is False
    assert detect_similar_personas([p1, p2]) == []  # Separated from exact duplicates

    # Near-duplicate (age differs slightly, same everything else)
    p3 = _sample_persona("P-003", "Rohan", age=23)
    sim_pairs = detect_similar_personas([p1, p3], threshold=0.8)
    assert len(sim_pairs) == 1
    assert sim_pairs[0]["similarity"] >= 0.8

    # Same NAME ("Aarav") but completely different structured attributes -> MUST NOT trigger similarity
    p4 = _sample_persona(
        "P-004",
        "Aarav",
        age=48,
        city="Delhi NCR",
        occupation="Business Owner",
        income_bracket="₹1.5L+/mo",
        budget="High",
        behavior="Value focused",
        device="iOS",
        pain="Unclear ROI on enterprise onboarding",
        interest="Finance",
        risk_taking="High",
        price_sensitivity="Low",
        brand_loyalty="High",
        technology_adoption="High",
    )
    assert compute_persona_attribute_similarity(p1, p4) < 0.35
    assert detect_exact_duplicates([p1, p4]) == []
    assert detect_similar_personas([p1, p4], threshold=0.8) == []


def test_panel_diversity_consistency_and_edge_cases():
    empty_report = validate_panel_diversity([])
    assert empty_report.panel_size == 0
    assert empty_report.is_diverse is False
    assert empty_report.diversity_limitations

    single_report = validate_panel_diversity([_sample_persona("P-001", "Aarav")])
    assert single_report.panel_size == 1
    assert any("single-persona" in lim.lower() for lim in single_report.diversity_limitations)

    inconsistent = _sample_persona(
        "P-009",
        "Neha",
        behavior="Price conscious buyer looking for deeply discounted software options everywhere",
        price_sensitivity="Low",
    )
    warnings = validate_persona_consistency(inconsistent)
    assert any("overly verbose" in w for w in warnings)
    assert any("conflicts with Low price_sensitivity" in w for w in warnings)

    # Intended segment alignment check
    report = validate_panel_diversity(
        [
            _sample_persona("P-001", "Aarav", behavior="Price conscious"),
            _sample_persona(
                "P-002",
                "Diya",
                age=32,
                city="Bengaluru",
                occupation="Software Engineer",
                budget="High",
                behavior="Technology focused",
                price_sensitivity="Low",
                technology_adoption="High",
            ),
        ],
        expected_segments={"Price conscious": 1, "Technology focused": 1},
    )
    assert report.segment_alignment_ok is True
    assert report.is_diverse is True


def test_detect_similar_responses():
    features_df = pd.DataFrame(
        [
            {
                "persona_id": "P-001",
                "user": "Aarav",
                "feature": "Pricing",
                "feedback": "Monthly subscription fees feel expensive for students without a free tier.",
            },
            {
                "persona_id": "P-002",
                "user": "Diya",
                "feature": "Pricing",
                "feedback": "Monthly subscription fees feel expensive for students without any free tier.",
            },
            {
                "persona_id": "P-003",
                "user": "Vikram",
                "feature": "Pricing",
                "feedback": "Solid enterprise value and fast procurement onboarding saves my team hours.",
            },
        ]
    )
    flagged = detect_similar_responses(features_df, similarity_threshold=0.75)
    assert len(flagged) == 1
    assert {flagged[0]["persona_a"], flagged[0]["persona_b"]} == {"P-001", "P-002"}
    assert flagged[0]["source_type"] == "feature_evaluation"
