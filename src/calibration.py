import math

import pandas as pd

# Curated psychographic & demographic priors for calibrated synthetic panels.
PSYCHOGRAPHIC_PRIORS: list[dict] = [
    {
        "segment": "Price conscious",
        "occupation": "College Student",
        "age_range": (18, 24),
        "income_bracket": "₹0 – ₹15k/mo (Allowance/Part-time)",
        "budget": "Low",
        "typical_pain_points": ["Tight monthly budget", "Hidden subscription fees", "Paywalls on core features"],
        "psychology": {
            "risk_taking": "Low",
            "price_sensitivity": "High",
            "brand_loyalty": "Low",
            "technology_adoption": "Medium",
        },
    },
    {
        "segment": "Technology focused",
        "occupation": "Software Engineer",
        "age_range": (23, 36),
        "income_bracket": "₹80k – ₹2L/mo",
        "budget": "High",
        "typical_pain_points": ["Clunky UX", "Lack of workflow automation", "Weak data privacy controls"],
        "psychology": {
            "risk_taking": "High",
            "price_sensitivity": "Low",
            "brand_loyalty": "Medium",
            "technology_adoption": "High",
        },
    },
    {
        "segment": "Value focused",
        "occupation": "Business Owner",
        "age_range": (29, 54),
        "income_bracket": "₹1.5L+/mo",
        "budget": "High",
        "typical_pain_points": ["Wasted operational time", "Unreliable support", "Unclear ROI"],
        "psychology": {
            "risk_taking": "Medium",
            "price_sensitivity": "Medium",
            "brand_loyalty": "High",
            "technology_adoption": "Medium",
        },
    },
    {
        "segment": "Convenience focused",
        "occupation": "Working Professional",
        "age_range": (24, 42),
        "income_bracket": "₹45k – ₹1.2L/mo",
        "budget": "Medium",
        "typical_pain_points": ["Lack of free time", "Complex onboarding", "Too many notifications"],
        "psychology": {
            "risk_taking": "Medium",
            "price_sensitivity": "Medium",
            "brand_loyalty": "Medium",
            "technology_adoption": "High",
        },
    },
    {
        "segment": "Trust & reliability focused",
        "occupation": "Homemaker / Family Buyer",
        "age_range": (26, 56),
        "income_bracket": "Household Managed",
        "budget": "Medium",
        "typical_pain_points": ["Complicated checkout/flows", "Refund & trust concerns", "Unclear instructions"],
        "psychology": {
            "risk_taking": "Low",
            "price_sensitivity": "High",
            "brand_loyalty": "High",
            "technology_adoption": "Low",
        },
    },
]


VALID_SEGMENTS: dict[str, dict] = {prior["segment"]: prior for prior in PSYCHOGRAPHIC_PRIORS}


def resolve_segment_slot_counts(
    num_users: int,
    segment_weights: dict[str, int | float],
) -> dict[str, int]:
    """
    Convert user-specified behavioral segment weights into exact integer counts
    summing to count = min(max(int(num_users), 1), 10) via largest-remainder allocation.
    """
    if not isinstance(segment_weights, dict) or not segment_weights:
        raise ValueError("segment_weights must be a non-empty mapping of segment names to positive weights.")

    count = min(max(int(num_users), 1), 10)
    cleaned: dict[str, float] = {}
    for seg, raw_weight in segment_weights.items():
        if seg not in VALID_SEGMENTS:
            valid = ", ".join(VALID_SEGMENTS)
            raise ValueError(f"Unknown behavioral segment '{seg}'. Valid segments: {valid}")
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise TypeError(f"Weight for segment '{seg}' must be numeric.")
        weight = float(raw_weight)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"Weight for segment '{seg}' must be finite and non-negative.")
        cleaned[seg] = weight

    total_weight = sum(cleaned.values())
    if total_weight <= 0:
        raise ValueError("Sum of segment_weights must be strictly positive.")

    exact_quotas = {seg: (w / total_weight) * count for seg, w in cleaned.items() if w > 0}
    counts = {seg: int(q) for seg, q in exact_quotas.items()}
    remainder = count - sum(counts.values())
    if remainder > 0:
        ordered = sorted(
            exact_quotas.keys(),
            key=lambda s: (exact_quotas[s] - counts[s], cleaned[s]),
            reverse=True,
        )
        for seg in ordered[:remainder]:
            counts[seg] += 1
    return {seg: c for seg, c in counts.items() if c > 0}


def sample_calibrated_priors(
    num_users: int,
    segment_weights: dict[str, int | float] | None = None,
) -> list[dict]:
    """Return balanced or weight-calibrated psychographic priors for up to 10 personas."""
    count = min(max(int(num_users), 1), 10)
    if segment_weights is None:
        return [PSYCHOGRAPHIC_PRIORS[i % len(PSYCHOGRAPHIC_PRIORS)] for i in range(count)]

    slot_counts = resolve_segment_slot_counts(count, segment_weights)
    priors: list[dict] = []
    for seg, seg_count in slot_counts.items():
        priors.extend([VALID_SEGMENTS[seg]] * seg_count)
    return priors[:count]


def compute_survey_calibration_mae(
    synthetic_features_df: pd.DataFrame,
    human_survey_df: pd.DataFrame,
) -> dict[str, float | str | None]:
    """
    Compare synthetic feature ratings against an uploaded real-human survey CSV.

    Expected columns in human_survey_df: 'feature' and 'actual_rating' (1-5 scale).
    Returns real MAE and matched feature count without fabricating any numbers.
    """
    if synthetic_features_df.empty or human_survey_df.empty:
        return {"mae": None, "matched_features": 0, "note": "Insufficient data for calibration."}

    cols = {c.lower().strip(): c for c in human_survey_df.columns}
    if "feature" not in cols or "actual_rating" not in cols:
        return {
            "mae": None,
            "matched_features": 0,
            "note": "CSV must contain 'feature' and 'actual_rating' columns.",
        }

    h_df = human_survey_df.rename(
        columns={cols["feature"]: "feature", cols["actual_rating"]: "actual_rating"}
    ).copy()
    h_df["feature_norm"] = h_df["feature"].astype(str).str.lower().str.strip()
    h_df["actual_rating"] = pd.to_numeric(h_df["actual_rating"], errors="coerce")
    h_agg = h_df.dropna(subset=["actual_rating"]).groupby("feature_norm", as_index=False)["actual_rating"].mean()

    s_df = synthetic_features_df.copy()
    s_df["feature_norm"] = s_df["feature"].astype(str).str.lower().str.strip()
    s_agg = s_df.groupby("feature_norm", as_index=False)["rating"].mean()

    merged = s_agg.merge(h_agg, on="feature_norm", how="inner")
    if merged.empty:
        return {
            "mae": None,
            "matched_features": 0,
            "note": "No overlapping feature names between synthetic run and human survey CSV.",
        }

    mae = float((merged["rating"] - merged["actual_rating"]).abs().mean())
    return {
        "mae": round(mae, 3),
        "matched_features": len(merged),
        "note": f"Measured against {len(merged)} overlapping survey feature(s).",
    }


def _rating_to_sentiment_bucket(rating: float) -> str:
    if rating >= 3.6:
        return "Positive"
    if rating <= 2.4:
        return "Negative"
    return "Neutral"


def compute_real_world_validation(
    synthetic_features_df: pd.DataFrame,
    human_survey_df: pd.DataFrame,
    synthetic_interviews_df: pd.DataFrame | None = None,
) -> dict:
    """
    Rich empirical comparison against an uploaded human survey CSV without conflating
    mean-rating proximity with true demographic/population representativeness.
    """
    from .analytics import compute_inter_persona_agreement, normalize_sentiment_bucket

    limitations = [
        "Matching average ratings on a small synthetic panel does not prove real-world population representativeness.",
        "Human survey overlap is evaluated strictly on matching feature names.",
    ]

    if synthetic_features_df.empty or human_survey_df is None or human_survey_df.empty:
        return {
            "overall_mae": None,
            "segment_mae": {},
            "rating_correlation": None,
            "sentiment_agreement_pct": None,
            "human_annotator_agreement": None,
            "real_observation_count": 0 if human_survey_df is None else len(human_survey_df),
            "matched_synthetic_observations": 0,
            "matched_feature_count": 0,
            "unmatched_human_features": [],
            "unmatched_synthetic_features": [],
            "limitations": limitations,
            "note": "Insufficient data for real-world survey validation.",
        }

    cols = {c.lower().strip(): c for c in human_survey_df.columns}
    if "feature" not in cols or "actual_rating" not in cols:
        return {
            "overall_mae": None,
            "segment_mae": {},
            "rating_correlation": None,
            "sentiment_agreement_pct": None,
            "human_annotator_agreement": None,
            "real_observation_count": len(human_survey_df),
            "matched_synthetic_observations": 0,
            "matched_feature_count": 0,
            "unmatched_human_features": [],
            "unmatched_synthetic_features": [],
            "limitations": limitations,
            "note": "Human survey CSV must include 'feature' and 'actual_rating' columns.",
        }

    h_df = human_survey_df.rename(
        columns={cols["feature"]: "feature", cols["actual_rating"]: "actual_rating"}
    ).copy()
    h_df["feature_norm"] = h_df["feature"].astype(str).str.lower().str.strip()
    h_df["actual_rating"] = pd.to_numeric(h_df["actual_rating"], errors="coerce")
    h_df = h_df.dropna(subset=["actual_rating"])

    s_df = synthetic_features_df.copy()
    s_df["feature_norm"] = s_df["feature"].astype(str).str.lower().str.strip()
    s_df["rating"] = pd.to_numeric(s_df["rating"], errors="coerce")
    s_df = s_df.dropna(subset=["rating"])

    h_agg = h_df.groupby("feature_norm", as_index=False)["actual_rating"].mean()
    s_agg = s_df.groupby("feature_norm", as_index=False)["rating"].mean()
    merged = s_agg.merge(h_agg, on="feature_norm", how="inner")

    h_feats = set(h_df["feature_norm"].unique())
    s_feats = set(s_df["feature_norm"].unique())
    matched_feats = set(merged["feature_norm"].unique())
    unmatched_human = sorted(h_feats - matched_feats)
    unmatched_synth = sorted(s_feats - matched_feats)

    matched_synth_obs = int(s_df[s_df["feature_norm"].isin(matched_feats)].shape[0])
    real_obs = len(h_df)

    if merged.empty:
        return {
            "overall_mae": None,
            "segment_mae": {},
            "rating_correlation": None,
            "sentiment_agreement_pct": None,
            "human_annotator_agreement": None,
            "real_observation_count": real_obs,
            "matched_synthetic_observations": 0,
            "matched_feature_count": 0,
            "unmatched_human_features": unmatched_human,
            "unmatched_synthetic_features": unmatched_synth,
            "limitations": [*limitations, "No overlapping feature names matched between synthetic and human data."],
            "note": "No overlapping feature names between synthetic run and human survey CSV.",
        }

    overall_mae = round(float((merged["rating"] - merged["actual_rating"]).abs().mean()), 3)

    # Pearson correlation when >= 2 matched features have non-zero variance in both series
    rating_corr: float | None = None
    if len(merged) >= 2 and float(merged["rating"].std()) > 0 and float(merged["actual_rating"].std()) > 0:
        corr_val = float(merged["rating"].corr(merged["actual_rating"]))
        if math.isfinite(corr_val):
            rating_corr = round(corr_val, 3)

    # Human annotator agreement (across human observations per feature where n >= 2)
    annotator_agreements: list[float] = []
    for _, grp in h_df.groupby("feature_norm"):
        vals = grp["actual_rating"].tolist()
        if len(vals) >= 2:
            agr = compute_inter_persona_agreement(vals)
            if agr is not None:
                annotator_agreements.append(agr)
    human_agr = (
        round(sum(annotator_agreements) / len(annotator_agreements), 3)
        if annotator_agreements
        else None
    )

    # Sentiment agreement across matched features
    sent_matches = 0
    sent_total = 0
    h_sent_col = cols.get("actual_sentiment") or cols.get("sentiment")
    for fn in matched_feats:
        s_rows = s_df[s_df["feature_norm"] == fn]
        if "polarity_score" in s_rows.columns:
            s_mean_pol = float(pd.to_numeric(s_rows["polarity_score"], errors="coerce").fillna(0.0).mean())
            s_bucket = normalize_sentiment_bucket(None, s_mean_pol)
        else:
            s_bucket = _rating_to_sentiment_bucket(float(s_rows["rating"].mean()))

        h_rows = h_df[h_df["feature_norm"] == fn]
        if h_sent_col and h_sent_col in h_rows.columns and h_rows[h_sent_col].notna().any():
            raw_h_sent = str(h_rows[h_sent_col].dropna().mode().iloc[0])
            h_bucket = normalize_sentiment_bucket(raw_h_sent, None)
        else:
            h_bucket = _rating_to_sentiment_bucket(float(h_rows["actual_rating"].mean()))

        sent_total += 1
        if s_bucket == h_bucket:
            sent_matches += 1
    sent_agr_pct = round((sent_matches / sent_total) * 100, 1) if sent_total else None

    # Segment-level MAE if human CSV carries 'segment' or 'behavior' and synthetic features carry 'behavior'
    segment_mae: dict[str, float] = {}
    h_seg_col = cols.get("segment") or cols.get("behavior")
    if h_seg_col and "behavior" in s_df.columns:
        h_seg = h_df.copy()
        h_seg["seg_norm"] = h_seg[h_seg_col].astype(str).str.lower().str.strip()
        s_seg = s_df.copy()
        s_seg["seg_norm"] = s_seg["behavior"].astype(str).str.lower().str.strip()
        h_seg_agg = h_seg.groupby(["seg_norm", "feature_norm"], as_index=False)["actual_rating"].mean()
        s_seg_agg = s_seg.groupby(["seg_norm", "feature_norm"], as_index=False)["rating"].mean()
        seg_merged = s_seg_agg.merge(h_seg_agg, on=["seg_norm", "feature_norm"], how="inner")
        for seg_key, grp in seg_merged.groupby("seg_norm"):
            segment_mae[str(seg_key)] = round(float((grp["rating"] - grp["actual_rating"]).abs().mean()), 3)

    if synthetic_interviews_df is not None and not synthetic_interviews_df.empty and unmatched_human:
        limitations.append(
            f"{len(unmatched_human)} human survey feature(s) had no matching synthetic feature evaluation."
        )

    return {
        "overall_mae": overall_mae,
        "segment_mae": segment_mae,
        "rating_correlation": rating_corr,
        "sentiment_agreement_pct": sent_agr_pct,
        "human_annotator_agreement": human_agr,
        "real_observation_count": real_obs,
        "matched_synthetic_observations": matched_synth_obs,
        "matched_feature_count": len(merged),
        "unmatched_human_features": unmatched_human,
        "unmatched_synthetic_features": unmatched_synth,
        "limitations": limitations,
        "note": f"Measured against {len(merged)} overlapping survey feature(s) ({real_obs} human rows).",
    }
