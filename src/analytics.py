import pandas as pd

POSITIVE_WORDS = {
    "fine", "good", "great", "love", "prefer", "fast", "seamless", "save", "saves",
    "reliability", "clean", "recommend", "definitely", "generous", "free", "instant",
    "deals", "discount", "smooth", "easy", "helpful", "best", "adopt",
}

NEGATIVE_WORDS = {
    "hurdle", "frustration", "hidden", "clutter", "skeptical", "hard", "slow",
    "expensive", "lock-ins", "surprise", "friction", "wasted", "unreliable",
    "poor", "complicated", "barriers", "concerns", "only", "problem", "dislike",
}


def flatten_simulation_results(
    results: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (users_df, features_df, interviews_df) from raw orchestrator outputs."""
    user_rows = []
    feature_rows = []
    interview_rows = []

    for item in results:
        user = item["user"]
        psych = user.get("psychology", {})
        transcript = item["interview"]

        avg_adoption = (
            round(sum(t["adoption_score"] for t in transcript) / len(transcript), 1)
            if transcript
            else 0.0
        )
        primary_sentiment = transcript[0]["sentiment"] if transcript else "Neutral"
        summary_quote = transcript[0]["answer"] if transcript else ""

        user_rows.append(
            {
                "persona_id": user["persona_id"],
                "name": user["name"],
                "age": user["age"],
                "city": user["city"],
                "occupation": user["occupation"],
                "income_bracket": user["income_bracket"],
                "budget": user["budget"],
                "behavior": user["behavior"],
                "device": user["device"],
                "primary_pain_point": user["primary_pain_point"],
                "sentiment": primary_sentiment,
                "adoption_score": avg_adoption,
                "tech_adoption": psych.get("technology_adoption", "Medium"),
                "price_sensitivity": psych.get("price_sensitivity", "Medium"),
                "key_quote": summary_quote,
                "journey": " -> ".join(item["journey"]),
            }
        )

        for idx, turn in enumerate(transcript, start=1):
            interview_rows.append(
                {
                    "persona_id": user["persona_id"],
                    "name": user["name"],
                    "occupation": user["occupation"],
                    "behavior": user["behavior"],
                    "city": user["city"],
                    "turn": f"Q{idx}",
                    "question": turn["question"],
                    "answer": turn["answer"],
                    "sentiment": turn["sentiment"],
                    "adoption_score": turn["adoption_score"],
                }
            )

        for test in item["testing"]:
            feature_rows.append(
                {
                    "persona_id": user["persona_id"],
                    "user": user["name"],
                    "occupation": user["occupation"],
                    "behavior": user["behavior"],
                    "feature": test["feature"],
                    "rating": test["rating"],
                }
            )

    return (
        pd.DataFrame(user_rows),
        pd.DataFrame(feature_rows),
        pd.DataFrame(interview_rows),
    )


def summarize_features(df_features: pd.DataFrame) -> pd.DataFrame:
    if df_features.empty:
        return pd.DataFrame(columns=["feature", "avg_rating", "responses"])
    summary = (
        df_features.groupby("feature", as_index=False)
        .agg(avg_rating=("rating", "mean"), responses=("rating", "count"))
        .sort_values(by="avg_rating", ascending=False)
    )
    summary["avg_rating"] = summary["avg_rating"].round(2)
    return summary


def feature_segment_matrix(df_features: pd.DataFrame) -> pd.DataFrame:
    """Pivot table of average feature rating by behavioral segment for heatmap visualization."""
    if df_features.empty:
        return pd.DataFrame()
    return (
        df_features.pivot_table(
            index="behavior", columns="feature", values="rating", aggfunc="mean"
        )
        .round(2)
    )


def summarize_behaviors(df_users: pd.DataFrame) -> pd.DataFrame:
    if df_users.empty:
        return pd.DataFrame(columns=["behavior", "count"])
    counts = df_users["behavior"].value_counts().reset_index()
    counts.columns = ["behavior", "count"]
    return counts


def search_interviews(df: pd.DataFrame, query: str) -> pd.DataFrame:
    if df.empty or not query or not query.strip():
        return df
    mask = (
        df.astype(str)
        .apply(lambda col: col.str.contains(query.strip(), case=False, na=False))
        .any(axis=1)
    )
    return df[mask]  # pyright: ignore[reportReturnType]


def analyze_memory_sentiment(memory_log: list[dict]) -> pd.DataFrame:
    """Parse UserMemory entries and score sentiment polarity from saved Q&A answers."""
    if not memory_log:
        return pd.DataFrame(
            columns=["persona", "question", "answer", "sentiment", "polarity_score", "matched_signals"]
        )

    rows = []
    for entry in memory_log:
        raw_q = entry.get("question", "")
        ans = entry.get("answer", "")

        if raw_q.startswith("[") and "]" in raw_q:
            persona = raw_q[1 : raw_q.index("]")]
            clean_q = raw_q[raw_q.index("]") + 1 :].strip()
        else:
            persona = "Unknown"
            clean_q = raw_q

        tokens = [w.strip(".,!?;:'\"()").lower() for w in ans.split()]
        pos_hits = [w for w in tokens if w in POSITIVE_WORDS]
        neg_hits = [w for w in tokens if w in NEGATIVE_WORDS]

        total_hits = len(pos_hits) + len(neg_hits)
        polarity = round((len(pos_hits) - len(neg_hits)) / total_hits, 2) if total_hits else 0.0

        if polarity > 0.15:
            label = "Positive"
        elif polarity < -0.15:
            label = "Negative / Skeptical"
        else:
            label = "Neutral"

        signals = ", ".join(sorted(set(pos_hits + neg_hits))) or "none"

        rows.append(
            {
                "persona": persona,
                "question": clean_q,
                "answer": ans,
                "sentiment": label,
                "polarity_score": polarity,
                "matched_signals": signals,
            }
        )

    return pd.DataFrame(rows)
