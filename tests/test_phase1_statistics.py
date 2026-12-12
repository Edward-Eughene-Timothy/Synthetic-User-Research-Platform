import pandas as pd
import pytest

from src.analytics import (
    SENTIMENT_NEGATIVE_THRESHOLD,
    SENTIMENT_POSITIVE_THRESHOLD,
    classify_polarity,
    compare_segments,
    compute_inter_persona_agreement,
    detect_disagreements,
    feature_statistics_dataframe,
    normalize_sentiment_bucket,
    summarize_feature_statistics,
)


def test_sentiment_thresholds_and_normalization():
    assert SENTIMENT_POSITIVE_THRESHOLD == 0.15
    assert SENTIMENT_NEGATIVE_THRESHOLD == -0.15

    assert classify_polarity(0.16) == "Positive"
    assert classify_polarity(0.15) == "Neutral"
    assert classify_polarity(0.0) == "Neutral"
    assert classify_polarity(-0.15) == "Neutral"
    assert classify_polarity(-0.16) == "Negative"

    assert normalize_sentiment_bucket("Negative / Skeptical", 0.5) == "Negative"
    assert normalize_sentiment_bucket("Skeptical", None) == "Negative"
    assert normalize_sentiment_bucket(None, 0.3) == "Positive"
    assert normalize_sentiment_bucket(None, None) == "Neutral"


def test_inter_persona_agreement_exact_bounded_normalization():
    assert compute_inter_persona_agreement([]) is None
    assert compute_inter_persona_agreement([4]) is None
    assert compute_inter_persona_agreement([4, 4, 4]) == 1.0

    # Maximally polarized discrete samples on [1, 5] must map cleanly to 0.0 (never < 0).
    assert compute_inter_persona_agreement([1, 5]) == 0.0
    assert compute_inter_persona_agreement([1, 1, 5]) == 0.0
    assert compute_inter_persona_agreement([1, 1, 5, 5]) == 0.0

    mid = compute_inter_persona_agreement([3, 4, 4])
    assert mid is not None
    assert 0.0 < mid < 1.0


def test_feature_statistics_separates_rating_spread_from_qualitative_opposition():
    features_df = pd.DataFrame(
        [
            # Spread (2 vs 5) but BOTH Positive sentiment -> rating disagreement only, no opposing sentiment
            {
                "persona_id": "P-001",
                "user": "Asha",
                "behavior": "Early Adopter",
                "feature": "AI Doubt Solver",
                "rating": 5,
                "sentiment": "Positive",
                "polarity_score": 0.8,
                "key_driver": "speed",
                "feedback": "Super fast and helpful responses.",
            },
            {
                "persona_id": "P-002",
                "user": "Rohan",
                "behavior": "Pragmatist",
                "feature": "AI Doubt Solver",
                "rating": 2,
                "sentiment": "Positive",
                "polarity_score": 0.2,
                "key_driver": "accuracy",
                "feedback": "Good concept, though needs more math depth.",
            },
            # Opposing sentiments + rating disagreement
            {
                "persona_id": "P-001",
                "user": "Asha",
                "behavior": "Early Adopter",
                "feature": "Monthly Subscription",
                "rating": 5,
                "sentiment": "Positive",
                "polarity_score": 0.7,
                "key_driver": "value",
                "feedback": "Worth every rupee for daily practice.",
            },
            {
                "persona_id": "P-002",
                "user": "Rohan",
                "behavior": "Pragmatist",
                "feature": "Monthly Subscription",
                "rating": 4,
                "sentiment": "Positive",
                "polarity_score": 0.5,
                "key_driver": "flexibility",
                "feedback": "Reasonable monthly commitment.",
            },
            {
                "persona_id": "P-003",
                "user": "Meera",
                "behavior": "Budget Conscious",
                "feature": "Monthly Subscription",
                "rating": 1,
                "sentiment": "Negative",
                "polarity_score": -0.7,
                "key_driver": "price",
                "feedback": "Too expensive without a free trial.",
            },
        ]
    )

    summaries = summarize_feature_statistics(features_df)
    by_name = {s.feature_name: s for s in summaries}

    doubt = by_name["AI Doubt Solver"]
    assert doubt.sample_count == 2
    assert doubt.mean_rating == 3.5
    assert doubt.median_rating == 3.5
    assert doubt.minimum_rating == 2
    assert doubt.maximum_rating == 5
    assert doubt.rating_spread == 3
    assert doubt.has_rating_disagreement is True
    assert doubt.has_sentiment_disagreement is False
    assert doubt.opposing_sentiment_records == []
    assert "dispersion" in doubt.qualitative_contradiction_note.lower()

    sub = by_name["Monthly Subscription"]
    assert sub.sample_count == 3
    assert sub.rating_distribution == {1: 1, 2: 0, 3: 0, 4: 1, 5: 1}
    assert sub.positive_percentage == pytest.approx(66.7, abs=0.1)
    assert sub.negative_percentage == pytest.approx(33.3, abs=0.1)
    assert sub.has_rating_disagreement is True
    assert sub.has_sentiment_disagreement is True
    assert len(sub.opposing_sentiment_records) == 1
    assert sub.opposing_sentiment_records[0]["persona_id"] == "P-003"
    assert "Too expensive" in sub.opposing_sentiment_records[0]["feedback"]
    assert sub.evidence_coverage == 100.0

    stats_df = feature_statistics_dataframe(features_df)
    assert len(stats_df) == 2

    disagreements = detect_disagreements(features_df)
    assert len(disagreements["rating_disagreements"]) == 2
    assert len(disagreements["sentiment_disagreements"]) == 1
    assert disagreements["qualitative_oppositions"][0]["feature"] == "Monthly Subscription"


def test_compare_segments_and_empty_inputs():
    assert summarize_feature_statistics(pd.DataFrame()) == []
    assert feature_statistics_dataframe(pd.DataFrame()).empty
    assert compare_segments(pd.DataFrame()).empty

    no_rating_df = pd.DataFrame([{"feature": "Pricing", "feedback": "Ok"}])
    assert summarize_feature_statistics(no_rating_df) == []

    users_df = pd.DataFrame(
        [
            {"persona_id": "P-001", "behavior": "Early Adopter", "adoption_score": 88},
            {"persona_id": "P-002", "behavior": "Budget Conscious", "adoption_score": 45},
        ]
    )
    features_df = pd.DataFrame(
        [
            {
                "persona_id": "P-001",
                "behavior": "Early Adopter",
                "feature": "Pricing",
                "rating": 5,
                "sentiment": "Positive",
                "polarity_score": 0.6,
                "feedback": "Great",
            },
            {
                "persona_id": "P-002",
                "behavior": "Budget Conscious",
                "feature": "Pricing",
                "rating": 2,
                "sentiment": "Negative",
                "polarity_score": -0.5,
                "feedback": "Expensive",
            },
        ]
    )

    seg_df = compare_segments(features_df, users_df)
    assert list(seg_df["segment"]) == ["Early Adopter", "Budget Conscious"]
    assert seg_df.iloc[0]["mean_adoption"] == 88.0
    assert seg_df.iloc[1]["negative_pct"] == 100.0
