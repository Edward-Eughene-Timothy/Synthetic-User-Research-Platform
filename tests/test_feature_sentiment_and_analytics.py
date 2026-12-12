import pandas as pd

from src.analytics import (
    analyze_memory_sentiment,
    flatten_simulation_results,
    overall_customer_sentiment,
    summarize_feature_sentiment,
)
from src.calibration import compute_survey_calibration_mae


def test_feature_feedback_sentiment_and_overall_customer_sentiment():
    raw_results = [
        {
            "user": {
                "persona_id": "P-1001",
                "name": "Diya (22)",
                "age": 22,
                "city": "Bengaluru",
                "occupation": "College Student",
                "income_bracket": "₹0 – ₹15k/mo",
                "budget": "Low",
                "behavior": "Price conscious",
                "device": "Android",
                "primary_pain_point": "Tight budget",
                "psychology": {"technology_adoption": "High", "price_sensitivity": "High"},
            },
            "interview": [
                {
                    "question": "Would you pay?",
                    "answer": "Only with a student discount.",
                    "sentiment": "Skeptical",
                    "polarity_score": -0.3,
                    "adoption_score": 55,
                }
            ],
            "testing": [
                {
                    "feature": "student discount",
                    "rating": 5,
                    "sentiment": "Positive",
                    "polarity_score": 0.85,
                    "feedback": "Essential for my budget.",
                    "key_driver": "pricing",
                },
                {
                    "feature": "paid pro tier",
                    "rating": 2,
                    "sentiment": "Negative / Skeptical",
                    "polarity_score": -0.6,
                    "feedback": "Too expensive right now.",
                    "key_driver": "cost",
                },
            ],
            "journey": ["Discover App", "Claim Student Discount", "Weekly Planning"],
        }
    ]

    users_df, features_df, interviews_df = flatten_simulation_results(raw_results)
    assert "customer_sentiment" in users_df.columns
    assert "feedback" in features_df.columns

    feat_sent = summarize_feature_sentiment(features_df)
    assert list(feat_sent["feature"]) == ["student discount", "paid pro tier"]
    assert feat_sent.iloc[0]["customer_sentiment"] == "Positive"
    assert feat_sent.iloc[1]["customer_sentiment"] == "Negative / Skeptical"

    overall = overall_customer_sentiment(features_df, interviews_df)
    assert overall["label"] == "Neutral"
    assert overall["mean_polarity"] == -0.02

    mem_df = analyze_memory_sentiment(
        [
            {
                "persona": "Diya (22)",
                "kind": "feature_feedback",
                "question": "Feature feedback",
                "answer": "Essential for my budget.",
                "sentiment": "Positive",
                "polarity_score": 0.85,
            }
        ]
    )
    assert mem_df.iloc[0]["sentiment"] == "Positive"
    assert mem_df.iloc[0]["polarity_score"] == 0.85


def test_real_survey_calibration_mae():
    synth = pd.DataFrame(
        [
            {"feature": "student discount", "rating": 4.5},
            {"feature": "offline sync", "rating": 3.0},
        ]
    )
    human = pd.DataFrame(
        [
            {"feature": "Student Discount", "actual_rating": 4.0},
            {"feature": "Offline Sync", "actual_rating": 4.0},
        ]
    )
    res = compute_survey_calibration_mae(synth, human)
    assert res["matched_features"] == 2
    assert res["mae"] == 0.75
