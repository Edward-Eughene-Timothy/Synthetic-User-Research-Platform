import math
import statistics
from typing import Literal

import pandas as pd

from .schemas import FeatureEvaluationSummary

SENTIMENT_POSITIVE_THRESHOLD = 0.15
SENTIMENT_NEGATIVE_THRESHOLD = -0.15

POSITIVE_WORDS = {
    "fine", "good", "great", "love", "prefer", "fast", "seamless", "save", "saves",
    "reliability", "reliable", "clean", "recommend", "definitely", "generous", "free",
    "instant", "deals", "discount", "smooth", "easy", "helpful", "best", "adopt",
    "useful", "intuitive", "accurate", "valuable", "smart", "clear", "worth",
}

NEGATIVE_WORDS = {
    "hurdle", "frustration", "frustrating", "hidden", "clutter", "skeptical", "hard",
    "slow", "expensive", "lock-ins", "surprise", "friction", "wasted", "unreliable",
    "poor", "complicated", "barriers", "concerns", "problem", "dislike", "confusing",
    "bloated", "overpriced", "paywall", "costly", "annoying", "unnecessary",
}


def classify_polarity(polarity: float) -> Literal["Positive", "Neutral", "Negative"]:
    """Classify a [-1, 1] polarity score using project-wide sentiment thresholds."""
    if polarity > SENTIMENT_POSITIVE_THRESHOLD:
        return "Positive"
    if polarity < SENTIMENT_NEGATIVE_THRESHOLD:
        return "Negative"
    return "Neutral"


def normalize_sentiment_bucket(
    label: str | None,
    polarity: float | None = None,
) -> Literal["Positive", "Neutral", "Negative"]:
    """Map legacy UI labels ('Skeptical', 'Negative / Skeptical') into canonical buckets."""
    if label:
        low = label.strip().lower()
        if low == "positive":
            return "Positive"
        if low == "neutral":
            return "Neutral"
        if "negative" in low or "skeptical" in low:
            return "Negative"
    if polarity is not None:
        return classify_polarity(float(polarity))
    return "Neutral"


def _polarity_label(polarity: float) -> str:
    bucket = classify_polarity(polarity)
    return "Negative / Skeptical" if bucket == "Negative" else bucket


def compute_inter_persona_agreement(
    ratings: list[float],
    min_scale: float = 1.0,
    max_scale: float = 5.0,
) -> float | None:
    """
    Compute normalized inter-persona agreement in [0.0, 1.0] for n >= 2 ratings.

    Uses exact bounded sample standard deviation normalization:
        s_max(n) = R * sqrt(k * (n - k) / (n * (n - 1)))
    where R = max_scale - min_scale and k = floor(n / 2).
    Returns None when n < 2 because inter-persona agreement is undefined for a single rating.
    """
    n = len(ratings)
    if n < 2:
        return None
    scale_range = max_scale - min_scale
    if scale_range <= 0:
        return None
    k = n // 2
    s_max = scale_range * math.sqrt((k * (n - k)) / (n * (n - 1)))
    if s_max <= 0:
        return None
    sample_std = statistics.stdev(ratings)
    agreement = 1.0 - (sample_std / s_max)
    return round(max(0.0, min(1.0, agreement)), 4)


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
        testing = item["testing"]

        avg_adoption = (
            round(sum(t["adoption_score"] for t in transcript) / len(transcript), 1)
            if transcript
            else 0.0
        )
        pol_values = [float(t.get("polarity_score", 0.0)) for t in transcript] + [
            float(f.get("polarity_score", 0.0)) for f in testing
        ]
        mean_pol = round(sum(pol_values) / len(pol_values), 2) if pol_values else 0.0
        primary_sentiment = (
            transcript[0]["sentiment"] if transcript else _polarity_label(mean_pol)
        )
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
                "customer_sentiment": _polarity_label(mean_pol),
                "mean_polarity": mean_pol,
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
                    "polarity_score": round(float(turn.get("polarity_score", 0.0)), 2),
                    "adoption_score": turn["adoption_score"],
                }
            )

        for test in testing:
            rating = int(test["rating"])
            default_pol = round((rating - 3) / 2.0, 2)
            pol = round(float(test.get("polarity_score", default_pol)), 2)
            sent = test.get("sentiment") or _polarity_label(pol)
            feature_rows.append(
                {
                    "persona_id": user["persona_id"],
                    "user": user["name"],
                    "occupation": user["occupation"],
                    "behavior": user["behavior"],
                    "feature": test["feature"],
                    "rating": rating,
                    "sentiment": sent,
                    "polarity_score": pol,
                    "feedback": test.get("feedback", ""),
                    "key_driver": test.get("key_driver", "general"),
                }
            )

    return (
        pd.DataFrame(user_rows),
        pd.DataFrame(feature_rows),
        pd.DataFrame(interview_rows),
    )


def summarize_features(df_features: pd.DataFrame) -> pd.DataFrame:
    if df_features.empty:
        return pd.DataFrame(
            columns=["feature", "avg_rating", "avg_polarity", "sentiment", "responses"]
        )
    summary = (
        df_features.groupby("feature", as_index=False)
        .agg(
            avg_rating=("rating", "mean"),
            avg_polarity=("polarity_score", "mean"),
            responses=("rating", "count"),
        )
        .sort_values(by="avg_rating", ascending=False)
    )
    summary["avg_rating"] = summary["avg_rating"].round(2)
    summary["avg_polarity"] = summary["avg_polarity"].round(2)
    summary["sentiment"] = summary["avg_polarity"].apply(_polarity_label)
    return summary


def summarize_feature_sentiment(df_features: pd.DataFrame) -> pd.DataFrame:
    """Compute customer sentiment metrics per product feature from virtual user feedback."""
    if df_features.empty:
        return pd.DataFrame(
            columns=[
                "feature",
                "avg_rating",
                "avg_polarity",
                "customer_sentiment",
                "positive_pct",
                "negative_pct",
                "top_drivers",
                "sample_feedback",
            ]
        )

    rows = []
    for feature, grp in df_features.groupby("feature"):
        avg_rating = round(float(grp["rating"].mean()), 2)
        avg_pol = round(float(grp["polarity_score"].mean()), 2)
        buckets = [
            normalize_sentiment_bucket(r.get("sentiment"), r.get("polarity_score"))
            for _, r in grp.iterrows()
        ]
        n = len(buckets)
        pos_pct = round(sum(1 for b in buckets if b == "Positive") / n * 100, 1)
        neg_pct = round(sum(1 for b in buckets if b == "Negative") / n * 100, 1)
        drivers = ", ".join(grp["key_driver"].astype(str).value_counts().head(2).index.tolist())
        fb_series = grp["feedback"].astype(str).str.strip()
        sample_fb = fb_series[fb_series != ""].iloc[0] if (fb_series != "").any() else ""
        rows.append(
            {
                "feature": feature,
                "avg_rating": avg_rating,
                "avg_polarity": avg_pol,
                "customer_sentiment": _polarity_label(avg_pol),
                "positive_pct": pos_pct,
                "negative_pct": neg_pct,
                "top_drivers": drivers,
                "sample_feedback": sample_fb,
            }
        )
    return pd.DataFrame(rows).sort_values(by="avg_polarity", ascending=False).reset_index(drop=True)


def summarize_feature_statistics(df_features: pd.DataFrame) -> list[FeatureEvaluationSummary]:
    """
    Compute complete deterministic statistical summaries per feature.
    Explicitly separates rating disagreement, sentiment disagreement, and qualitative opposition.
    """
    if df_features.empty or "feature" not in df_features.columns or "rating" not in df_features.columns:
        return []

    summaries: list[FeatureEvaluationSummary] = []
    for feature, raw_grp in df_features.groupby("feature", sort=False):
        grp = raw_grp.dropna(subset=["rating"]).reset_index(drop=True)
        ratings = [float(r) for r in grp["rating"].tolist()]
        if not ratings:
            continue
        n = len(ratings)
        mean_r = round(statistics.mean(ratings), 3)
        median_r = round(statistics.median(ratings), 3)
        std_r = round(statistics.stdev(ratings), 3) if n >= 2 else 0.0
        min_r = int(min(ratings))
        max_r = int(max(ratings))
        spread = max_r - min_r
        dist = {score: sum(1 for r in ratings if int(r) == score) for score in range(1, 6)}
        agreement = compute_inter_persona_agreement(ratings)
        has_rating_disagreement = spread >= 2 or std_r >= 1.0

        pols = [
            0.0 if pd.isna(p) else float(p)
            for p in (
                grp["polarity_score"].tolist()
                if "polarity_score" in grp.columns
                else [0.0] * n
            )
        ]
        mean_pol = round(statistics.mean(pols), 3) if pols else 0.0

        buckets = [
            normalize_sentiment_bucket(
                None if ("sentiment" not in grp.columns or pd.isna(row["sentiment"])) else row["sentiment"],
                None
                if ("polarity_score" not in grp.columns or pd.isna(row["polarity_score"]))
                else row["polarity_score"],
            )
            for _, row in grp.iterrows()
        ]
        pos_pct = round(sum(1 for b in buckets if b == "Positive") / n * 100, 1)
        neu_pct = round(sum(1 for b in buckets if b == "Neutral") / n * 100, 1)
        neg_pct = round(sum(1 for b in buckets if b == "Negative") / n * 100, 1)
        has_sentiment_disagreement = pos_pct > 0.0 and neg_pct > 0.0

        dominant_bucket = classify_polarity(mean_pol)
        opposing_records: list[dict] = []
        supporting_ids: list[str] = []
        valid_evidence_count = 0

        for idx_row, (_, row) in enumerate(grp.iterrows()):
            pid = str(row.get("persona_id", "")).strip()
            fb = str(row.get("feedback", "")).strip()
            if pid and fb:
                valid_evidence_count += 1
            if pid and pid not in supporting_ids:
                supporting_ids.append(pid)

            row_bucket = buckets[idx_row]
            is_opposing_sentiment = (
                (dominant_bucket == "Positive" and row_bucket == "Negative")
                or (dominant_bucket == "Negative" and row_bucket == "Positive")
                or (dominant_bucket == "Neutral" and has_sentiment_disagreement and row_bucket == "Negative")
            )
            if is_opposing_sentiment and fb:
                opposing_records.append(
                    {
                        "persona_id": pid,
                        "persona_name": str(row.get("user", pid)),
                        "rating": int(row["rating"]),
                        "sentiment": row_bucket,
                        "polarity_score": round(float(row.get("polarity_score", 0.0)), 2),
                        "feedback": fb,
                    }
                )

        coverage = round((valid_evidence_count / n) * 100, 1) if n else 0.0
        if opposing_records:
            note = (
                f"Qualitative sentiment opposition present: {len(opposing_records)} persona(s) "
                "expressed opposing sentiment with explicit feedback."
            )
        elif has_rating_disagreement:
            note = (
                f"Quantitative rating spread ({min_r}-{max_r}) without opposing sentiment stances; "
                "treat as dispersion rather than qualitative contradiction."
            )
        else:
            note = "No opposing sentiment stances detected."

        summaries.append(
            FeatureEvaluationSummary(
                feature_name=str(feature),
                sample_count=n,
                mean_rating=mean_r,
                median_rating=median_r,
                standard_deviation=std_r,
                minimum_rating=min_r,
                maximum_rating=max_r,
                rating_spread=spread,
                rating_distribution=dist,
                inter_persona_agreement=agreement,
                has_rating_disagreement=has_rating_disagreement,
                mean_polarity=mean_pol,
                positive_percentage=pos_pct,
                neutral_percentage=neu_pct,
                negative_percentage=neg_pct,
                has_sentiment_disagreement=has_sentiment_disagreement,
                supporting_persona_ids=supporting_ids,
                opposing_sentiment_records=opposing_records,
                evidence_coverage=coverage,
                qualitative_contradiction_note=note,
            )
        )
    return summaries


def feature_statistics_dataframe(df_features: pd.DataFrame) -> pd.DataFrame:
    """Convert FeatureEvaluationSummary objects into a DataFrame for display/export."""
    summaries = summarize_feature_statistics(df_features)
    if not summaries:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "feature": s.feature_name,
                "n": s.sample_count,
                "mean_rating": s.mean_rating,
                "median_rating": s.median_rating,
                "std_dev": s.standard_deviation,
                "min_rating": s.minimum_rating,
                "max_rating": s.maximum_rating,
                "agreement": s.inter_persona_agreement,
                "mean_polarity": s.mean_polarity,
                "pos_pct": s.positive_percentage,
                "neu_pct": s.neutral_percentage,
                "neg_pct": s.negative_percentage,
                "rating_disagreement": s.has_rating_disagreement,
                "sentiment_disagreement": s.has_sentiment_disagreement,
                "evidence_coverage_pct": s.evidence_coverage,
            }
            for s in summaries
        ]
    )


def compare_segments(
    df_features: pd.DataFrame,
    df_users: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compare feature ratings, sentiment distributions, and adoption across behavioral segments."""
    if df_features.empty or "behavior" not in df_features.columns or "rating" not in df_features.columns:
        return pd.DataFrame()

    rows = []
    adoption_by_seg: dict[str, float] = {}
    if df_users is not None and not df_users.empty and {"behavior", "adoption_score"}.issubset(df_users.columns):
        for seg, ugrp in df_users.groupby("behavior"):
            adoption_by_seg[str(seg)] = round(float(ugrp["adoption_score"].mean()), 1)

    for seg, raw_grp in df_features.groupby("behavior"):
        grp = raw_grp.dropna(subset=["rating"]).reset_index(drop=True)
        ratings = [float(r) for r in grp["rating"].tolist()]
        if not ratings:
            continue
        pols = [
            0.0 if pd.isna(p) else float(p)
            for p in (grp["polarity_score"].tolist() if "polarity_score" in grp.columns else [0.0] * len(ratings))
        ]
        buckets = [
            normalize_sentiment_bucket(
                None if ("sentiment" not in grp.columns or pd.isna(r["sentiment"])) else r["sentiment"],
                None if ("polarity_score" not in grp.columns or pd.isna(r["polarity_score"])) else r["polarity_score"],
            )
            for _, r in grp.iterrows()
        ]
        n = len(ratings)
        rows.append(
            {
                "segment": str(seg),
                "sample_count": n,
                "unique_personas": int(grp["persona_id"].nunique()) if "persona_id" in grp.columns else n,
                "mean_rating": round(statistics.mean(ratings), 2) if n else 0.0,
                "median_rating": round(statistics.median(ratings), 2) if n else 0.0,
                "std_rating": round(statistics.stdev(ratings), 2) if n >= 2 else 0.0,
                "mean_polarity": round(statistics.mean(pols), 2) if pols else 0.0,
                "positive_pct": round(sum(1 for b in buckets if b == "Positive") / n * 100, 1) if n else 0.0,
                "negative_pct": round(sum(1 for b in buckets if b == "Negative") / n * 100, 1) if n else 0.0,
                "mean_adoption": adoption_by_seg.get(str(seg)),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(by="mean_rating", ascending=False).reset_index(drop=True)


def detect_disagreements(df_features: pd.DataFrame) -> dict[str, list[dict]]:
    """
    Separate quantitative rating disagreement from sentiment disagreement
    and explicit opposing sentiment feedback.
    """
    summaries = summarize_feature_statistics(df_features)
    rating_disagreements: list[dict] = []
    sentiment_disagreements: list[dict] = []
    qualitative_oppositions: list[dict] = []

    for s in summaries:
        if s.has_rating_disagreement:
            rating_disagreements.append(
                {
                    "feature": s.feature_name,
                    "sample_count": s.sample_count,
                    "min_rating": s.minimum_rating,
                    "max_rating": s.maximum_rating,
                    "spread": s.rating_spread,
                    "std_dev": s.standard_deviation,
                    "agreement": s.inter_persona_agreement,
                }
            )
        if s.has_sentiment_disagreement:
            sentiment_disagreements.append(
                {
                    "feature": s.feature_name,
                    "sample_count": s.sample_count,
                    "positive_pct": s.positive_percentage,
                    "neutral_pct": s.neutral_percentage,
                    "negative_pct": s.negative_percentage,
                }
            )
        if s.opposing_sentiment_records:
            qualitative_oppositions.append(
                {
                    "feature": s.feature_name,
                    "opposing_records": s.opposing_sentiment_records,
                }
            )

    return {
        "rating_disagreements": rating_disagreements,
        "sentiment_disagreements": sentiment_disagreements,
        "qualitative_oppositions": qualitative_oppositions,
    }


def overall_customer_sentiment(
    df_features: pd.DataFrame, df_interviews: pd.DataFrame
) -> dict[str, float | str]:
    """Compute overall customer sentiment combining feature feedback and interview responses."""
    pol_list: list[float] = []
    if not df_features.empty and "polarity_score" in df_features.columns:
        pol_list.extend(df_features["polarity_score"].astype(float).tolist())
    if not df_interviews.empty and "polarity_score" in df_interviews.columns:
        pol_list.extend(df_interviews["polarity_score"].astype(float).tolist())

    if not pol_list:
        return {"label": "Neutral", "mean_polarity": 0.0, "positive_pct": 0.0, "negative_pct": 0.0}

    mean_pol = round(sum(pol_list) / len(pol_list), 2)
    pos_pct = round(
        sum(1 for p in pol_list if classify_polarity(p) == "Positive") / len(pol_list) * 100, 1
    )
    neg_pct = round(
        sum(1 for p in pol_list if classify_polarity(p) == "Negative") / len(pol_list) * 100, 1
    )
    return {
        "label": _polarity_label(mean_pol),
        "mean_polarity": mean_pol,
        "positive_pct": pos_pct,
        "negative_pct": neg_pct,
    }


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
    """Score sentiment polarity across UserMemory entries (feature feedback, interviews, chat)."""
    if not memory_log:
        return pd.DataFrame(
            columns=["persona", "kind", "question", "answer", "sentiment", "polarity_score", "matched_signals"]
        )

    rows = []
    for entry in memory_log:
        raw_q = entry.get("question", "")
        ans = entry.get("answer", "")
        kind = entry.get("kind", "chat")

        if entry.get("persona"):
            persona = entry["persona"]
            clean_q = entry.get("clean_question") or raw_q
        elif raw_q.startswith("[") and "]" in raw_q:
            persona = raw_q[1 : raw_q.index("]")]
            clean_q = raw_q[raw_q.index("]") + 1 :].strip()
        else:
            persona = "Unknown"
            clean_q = raw_q

        tokens = [w.strip(".,!?;:'\"()").lower() for w in ans.split()]
        pos_hits = [w for w in tokens if w in POSITIVE_WORDS]
        neg_hits = [w for w in tokens if w in NEGATIVE_WORDS]

        if "polarity_score" in entry and entry.get("sentiment"):
            polarity = round(float(entry["polarity_score"]), 2)
            bucket = normalize_sentiment_bucket(entry["sentiment"], polarity)
            label = "Negative / Skeptical" if bucket == "Negative" else bucket
        else:
            total_hits = len(pos_hits) + len(neg_hits)
            polarity = round((len(pos_hits) - len(neg_hits)) / total_hits, 2) if total_hits else 0.0
            label = _polarity_label(polarity)

        signals = ", ".join(sorted(set(pos_hits + neg_hits))) or "calibrated-llm"

        rows.append(
            {
                "persona": persona,
                "kind": kind,
                "question": clean_q,
                "answer": ans,
                "sentiment": label,
                "polarity_score": polarity,
                "matched_signals": signals,
            }
        )

    return pd.DataFrame(rows)


def _text_shingles(text: str) -> set[str]:
    words = [w.strip(".,!?;:'\"()[]{}").lower() for w in text.split()]
    clean = [w for w in words if w]
    if len(clean) < 2:
        return set(clean)
    unigrams = set(clean)
    bigrams = {f"{clean[i]} {clean[i + 1]}" for i in range(len(clean) - 1)}
    return unigrams | bigrams


def detect_similar_responses(
    df_features: pd.DataFrame,
    df_interviews: pd.DataFrame | None = None,
    similarity_threshold: float = 0.78,
) -> list[dict]:
    """
    Detect overly repetitive or template-like generated responses across different personas
    answering the same feature or research question. Diagnostic signal only, not a quality score.
    """
    flagged: list[dict] = []

    def _scan_group(df: pd.DataFrame, key_col: str, text_col: str, source_type: str) -> None:
        if df is None or df.empty or not {key_col, text_col}.issubset(df.columns):
            return
        for key_val, grp in df.groupby(key_col, sort=False):
            records = []
            for _, row in grp.iterrows():
                text = str(row.get(text_col, "") or "").strip()
                if len(text.split()) < 4:
                    continue
                shingles = _text_shingles(text)
                if not shingles:
                    continue
                records.append(
                    {
                        "persona_id": str(row.get("persona_id", row.get("user", "Unknown"))),
                        "user": str(row.get("user", row.get("persona_id", "Unknown"))),
                        "text": text,
                        "shingles": shingles,
                    }
                )
            for i in range(len(records)):
                for j in range(i + 1, len(records)):
                    if records[i]["persona_id"] == records[j]["persona_id"]:
                        continue
                    s_a, s_b = records[i]["shingles"], records[j]["shingles"]
                    sim = len(s_a & s_b) / len(s_a | s_b)
                    if sim >= similarity_threshold:
                        flagged.append(
                            {
                                "source_type": source_type,
                                "context_key": str(key_val),
                                "persona_a": records[i]["persona_id"],
                                "persona_b": records[j]["persona_id"],
                                "similarity": round(sim, 3),
                                "excerpt_a": records[i]["text"],
                                "excerpt_b": records[j]["text"],
                            }
                        )

    _scan_group(df_features, "feature", "feedback", "feature_evaluation")
    if df_interviews is not None:
        _scan_group(df_interviews, "question", "answer", "interview")
    return flagged


def feature_rating_distribution_df(df_features: pd.DataFrame) -> pd.DataFrame:
    """Return long-format DataFrame of 1..5 rating counts per feature from actual evaluations."""
    summaries = summarize_feature_statistics(df_features)
    if not summaries:
        return pd.DataFrame()
    rows = []
    for s in summaries:
        for score in range(1, 6):
            rows.append(
                {
                    "feature": s.feature_name,
                    "rating_score": f"{score} / 5",
                    "score_num": score,
                    "count": s.rating_distribution.get(score, 0),
                }
            )
    return pd.DataFrame(rows)


def compute_persona_journey_friction(
    users_df: pd.DataFrame,
    features_df: pd.DataFrame,
    interviews_df: pd.DataFrame,
    persona_name: str,
) -> dict:
    """
    Derive persona-specific journey friction strictly from that persona's actual
    feature ratings (<=3), negative/skeptical quotes, and primary pain point.
    """
    if users_df.empty or persona_name not in users_df["name"].values:
        return {}
    user_row = users_df[users_df["name"] == persona_name].iloc[0]
    p_feats = (
        features_df[features_df["user"] == persona_name]
        if not features_df.empty and "user" in features_df.columns
        else pd.DataFrame()
    )
    p_ints = (
        interviews_df[interviews_df["name"] == persona_name]
        if not interviews_df.empty and "name" in interviews_df.columns
        else pd.DataFrame()
    )

    friction_features: list[dict] = []
    if not p_feats.empty:
        for _, r in p_feats.iterrows():
            rating = int(r["rating"])
            bucket = normalize_sentiment_bucket(r.get("sentiment"), r.get("polarity_score"))
            if rating <= 3 or bucket == "Negative":
                friction_features.append(
                    {
                        "feature": r["feature"],
                        "rating": rating,
                        "sentiment": bucket,
                        "driver": r.get("key_driver", ""),
                        "feedback": r.get("feedback", ""),
                    }
                )

    skeptical_quotes: list[dict] = []
    if not p_ints.empty:
        for _, r in p_ints.iterrows():
            bucket = normalize_sentiment_bucket(r.get("sentiment"), r.get("polarity_score"))
            if bucket == "Negative" or float(r.get("polarity_score", 0.0)) < 0:
                skeptical_quotes.append(
                    {
                        "question": r.get("question", ""),
                        "answer": r.get("answer", ""),
                        "sentiment": r.get("sentiment", "Neutral"),
                    }
                )

    steps = [s.strip() for s in str(user_row.get("journey", "")).split("->") if s.strip()]
    return {
        "persona_id": user_row.get("persona_id", ""),
        "persona_name": persona_name,
        "behavior": user_row.get("behavior", ""),
        "primary_pain_point": user_row.get("primary_pain_point", ""),
        "adoption_score": int(user_row.get("adoption_score", 0)),
        "journey_steps": steps,
        "friction_features": friction_features,
        "skeptical_quotes": skeptical_quotes,
        "friction_count": len(friction_features) + len(skeptical_quotes),
    }
