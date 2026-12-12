import pandas as pd

from .analytics import summarize_feature_statistics
from .llm_router import LLMRouter
from .schemas import (
    EvidenceBackedInsight,
    EvidenceReference,
    LLMInsightDraft,
    StudyInsights,
)

SYNTHETIC_RESEARCH_DISCLAIMER = (
    "Synthetic Research Finding: Generated from simulated synthetic personas rather than real-world customers. "
    "Treat directional patterns as hypotheses requiring human empirical validation."
)


def _confidence_disclaimer(panel_size: int) -> str:
    if panel_size <= 0:
        return "No synthetic personas evaluated; no sample confidence can be reported."
    if panel_size <= 5:
        return (
            f"Small synthetic panel (n={panel_size}): directional observation only; "
            "statistical confidence cannot be inferred."
        )
    return (
        f"Synthetic panel (n={panel_size}): reflects simulated personas rather than "
        "probability-sampled human customers; validate key claims empirically."
    )


def build_evidence_catalog(
    features_df: pd.DataFrame,
    interviews_df: pd.DataFrame,
) -> dict[str, EvidenceReference]:
    """
    Deterministically assign stable Python evidence IDs and preserve exact verbatim persona text
    from quantitative feature evaluations and qualitative interview transcripts.
    """
    catalog: dict[str, EvidenceReference] = {}

    if not features_df.empty:
        for idx, (_, row) in enumerate(features_df.iterrows(), start=1):
            raw_pid = str(row.get("persona_id") or row.get("user") or f"P-{idx:03d}").strip()
            pid_slug = raw_pid.replace(" ", "_")
            ev_id = f"EV-{pid_slug}-F{idx:03d}"
            quote = str(row.get("feedback") or "").strip()
            rating_val = row.get("rating")
            rating = int(rating_val) if pd.notna(rating_val) else None
            pol_val = row.get("polarity_score", 0.0)
            polarity = round(float(pol_val), 3) if pd.notna(pol_val) else 0.0
            catalog[ev_id] = EvidenceReference(
                evidence_id=ev_id,
                persona_id=raw_pid,
                persona_name=str(row.get("user") or raw_pid),
                source_type="feature_evaluation",
                evidence_kind="quantitative",
                feature_name=str(row.get("feature") or ""),
                rating=rating,
                sentiment=str(row.get("sentiment") or "Neutral"),
                polarity_score=polarity,
                verbatim_quote=quote,
            )

    if not interviews_df.empty:
        for idx, (_, row) in enumerate(interviews_df.iterrows(), start=1):
            raw_pid = str(row.get("persona_id") or row.get("user") or f"P-{idx:03d}").strip()
            pid_slug = raw_pid.replace(" ", "_")
            ev_id = f"EV-{pid_slug}-I{idx:03d}"
            quote = str(row.get("answer") or "").strip()
            pol_val = row.get("polarity_score", 0.0)
            polarity = round(float(pol_val), 3) if pd.notna(pol_val) else 0.0
            catalog[ev_id] = EvidenceReference(
                evidence_id=ev_id,
                persona_id=raw_pid,
                persona_name=str(row.get("user") or raw_pid),
                source_type="interview",
                evidence_kind="qualitative",
                question=str(row.get("question") or ""),
                sentiment=str(row.get("sentiment") or "Neutral"),
                polarity_score=polarity,
                verbatim_quote=quote,
            )

    return catalog


def ground_insight_drafts(
    drafts: list[LLMInsightDraft],
    catalog: dict[str, EvidenceReference],
    panel_size: int,
    features_df: pd.DataFrame,
) -> tuple[list[EvidenceBackedInsight], list[str]]:
    """
    Validate LLM evidence citations against the deterministic Python catalog, reject fabricated IDs,
    attach verbatim quotes and quantitative/qualitative counts, and expose opposing evidence.
    """
    summaries = {s.feature_name: s for s in summarize_feature_statistics(features_df)}
    conf_note = _confidence_disclaimer(panel_size)
    grounded: list[EvidenceBackedInsight] = []
    all_rejected: list[str] = []

    for idx, draft in enumerate(drafts, start=1):
        insight_id = f"INS-{idx:03d}"
        rejected_here: list[str] = []
        valid_supporting: list[EvidenceReference] = []
        seen_support_ids: set[str] = set()

        for raw_id in draft.supporting_evidence_ids:
            ev_id = str(raw_id).strip()
            ref = catalog.get(ev_id)
            if ref is None:
                rejected_here.append(ev_id)
                if ev_id not in all_rejected:
                    all_rejected.append(ev_id)
                continue
            if ev_id not in seen_support_ids:
                seen_support_ids.add(ev_id)
                valid_supporting.append(ref)

        valid_contradictory: list[EvidenceReference] = []
        seen_contra_ids: set[str] = set()
        for raw_id in draft.contradictory_evidence_ids:
            ev_id = str(raw_id).strip()
            ref = catalog.get(ev_id)
            if ref is None:
                rejected_here.append(ev_id)
                if ev_id not in all_rejected:
                    all_rejected.append(ev_id)
                continue
            if ev_id not in seen_contra_ids and ev_id not in seen_support_ids:
                seen_contra_ids.add(ev_id)
                valid_contradictory.append(ref)

        relevant_features = list(
            dict.fromkeys(
                [f for f in draft.relevant_features if str(f).strip()]
                + [ref.feature_name for ref in valid_supporting if ref.feature_name]
            )
        )

        # Deterministically surface any opposing feature-sentiment records for relevant features
        for feat_name in relevant_features:
            stat = summaries.get(feat_name)
            if not stat or not stat.opposing_sentiment_records:
                continue
            opposing_pids = {rec["persona_id"] for rec in stat.opposing_sentiment_records}
            for ref in catalog.values():
                if (
                    ref.source_type == "feature_evaluation"
                    and ref.feature_name == feat_name
                    and ref.persona_id in opposing_pids
                    and ref.evidence_id not in seen_contra_ids
                    and ref.evidence_id not in seen_support_ids
                ):
                    seen_contra_ids.add(ref.evidence_id)
                    valid_contradictory.append(ref)

        supporting_persona_ids = list(dict.fromkeys(r.persona_id for r in valid_supporting))
        interview_refs = [r.evidence_id for r in valid_supporting if r.source_type == "interview"]
        feature_refs = [r.evidence_id for r in valid_supporting if r.source_type == "feature_evaluation"]
        quant_count = sum(1 for r in valid_supporting if r.evidence_kind == "quantitative")
        qual_count = sum(1 for r in valid_supporting if r.evidence_kind == "qualitative")

        if not valid_supporting:
            status = "ungrounded_rejected"
        elif rejected_here:
            status = "partially_grounded"
        else:
            status = "grounded"

        uncertainty = draft.uncertainty_note.strip() or (
            "Some cited evidence IDs did not match study records and were rejected."
            if rejected_here
            else (
                "No valid verbatim study evidence backed this claim."
                if status == "ungrounded_rejected"
                else "Interpretive synthesis derived solely from verified synthetic persona evidence above."
            )
        )

        grounded.append(
            EvidenceBackedInsight(
                insight_id=insight_id,
                title=draft.title.strip(),
                description=draft.interpretation.strip(),
                llm_interpretation=draft.interpretation.strip(),
                category=draft.category,
                supporting_persona_ids=supporting_persona_ids,
                supporting_interview_refs=interview_refs,
                supporting_feature_eval_refs=feature_refs,
                supporting_evidence=valid_supporting,
                contradictory_evidence=valid_contradictory,
                relevant_feature_names=relevant_features,
                evidence_count=len(valid_supporting),
                quantitative_evidence_count=quant_count,
                qualitative_evidence_count=qual_count,
                confidence_note=conf_note,
                uncertainty_note=uncertainty,
                recommended_action=draft.recommended_action.strip(),
                validation_status=status,
                is_synthetic=True,
                rejected_citations=rejected_here,
            )
        )

    return grounded, all_rejected


def _baseline_insights(
    product_name: str,
    users_df: pd.DataFrame,
    features_df: pd.DataFrame,
    interviews_df: pd.DataFrame | None = None,
) -> dict:
    avg_adopt = round(float(users_df["adoption_score"].mean()), 1) if not users_df.empty else 0.0
    catalog = build_evidence_catalog(
        features_df,
        interviews_df if interviews_df is not None else pd.DataFrame(),
    )
    summaries = summarize_feature_statistics(features_df)
    evidence_insights: list[EvidenceBackedInsight] = []

    if summaries:
        sorted_by_rating = sorted(summaries, key=lambda s: s.mean_rating, reverse=True)
        top_s = sorted_by_rating[0]
        low_s = sorted_by_rating[-1]
        verdict = (
            f"Highest rated feature is '{top_s.feature_name}' ({top_s.mean_rating:.2f}/5); "
            f"lowest rated is '{low_s.feature_name}' ({low_s.mean_rating:.2f}/5)."
        )
        conf_note = _confidence_disclaimer(len(users_df))
        for idx, stat in enumerate(sorted_by_rating, start=1):
            feat_refs = [
                ref
                for ref in catalog.values()
                if ref.source_type == "feature_evaluation" and ref.feature_name == stat.feature_name
            ]
            contra_pids = {rec["persona_id"] for rec in stat.opposing_sentiment_records}
            supporting = [r for r in feat_refs if r.persona_id not in contra_pids]
            contradictory = [r for r in feat_refs if r.persona_id in contra_pids]
            if not supporting and feat_refs:
                supporting = feat_refs
                contradictory = []
            evidence_insights.append(
                EvidenceBackedInsight(
                    insight_id=f"INS-{idx:03d}",
                    title=f"Feature evaluation summary: {stat.feature_name}",
                    description=(
                        f"Deterministic aggregation across n={stat.sample_count} persona(s): "
                        f"mean rating {stat.mean_rating:.2f}/5, mean polarity {stat.mean_polarity:+.2f}. "
                        f"{stat.qualitative_contradiction_note}"
                    ),
                    llm_interpretation="Deterministic baseline aggregation (no generative LLM synthesis used).",
                    category="general",
                    supporting_persona_ids=[r.persona_id for r in supporting],
                    supporting_feature_eval_refs=[r.evidence_id for r in supporting],
                    supporting_evidence=supporting,
                    contradictory_evidence=contradictory,
                    relevant_feature_names=[stat.feature_name],
                    evidence_count=len(supporting),
                    quantitative_evidence_count=len(supporting),
                    qualitative_evidence_count=0,
                    confidence_note=conf_note,
                    uncertainty_note=stat.qualitative_contradiction_note,
                    recommended_action="Run with live LLM providers for qualitative synthesis.",
                    validation_status="grounded" if supporting else "ungrounded_rejected",
                    is_synthetic=True,
                )
            )
    else:
        verdict = "No features evaluated."

    return StudyInsights(
        executive_summary=(
            f"Baseline panel run of {len(users_df)} synthetic personas for {product_name} "
            f"with estimated adoption likelihood of {avg_adopt}%."
        ),
        feature_sentiment_verdict=verdict,
        key_themes=["Baseline statistical rating summary."],
        top_opportunities=["Run with live LLM keys for qualitative synthesis."],
        probe_followups=[],
        synthetic_disclaimer=SYNTHETIC_RESEARCH_DISCLAIMER,
        evidence_insights=evidence_insights,
        rejected_fabricated_citations=[],
        evidence_catalog_size=len(catalog),
    ).model_dump()


def build_study_insights(
    product_name: str,
    users_df: pd.DataFrame,
    features_df: pd.DataFrame,
    interviews_df: pd.DataFrame,
    router: LLMRouter | None = None,
    allow_baseline: bool = False,
) -> dict:
    """
    Probe & Insights Builder: Synthesize Quant feature sentiment and Qual transcripts
    into deterministically grounded evidence-backed insights plus follow-up probes.
    """
    if router is None:
        if allow_baseline:
            return _baseline_insights(product_name, users_df, features_df, interviews_df)
        raise RuntimeError("No live LLM router available to synthesize insights.")

    if users_df.empty and features_df.empty and interviews_df.empty:
        raise ValueError("Cannot build insights from empty simulation results.")

    catalog = build_evidence_catalog(features_df, interviews_df)
    summaries = summarize_feature_statistics(features_df)

    stat_lines = [
        f"- {s.feature_name}: n={s.sample_count}, mean={s.mean_rating:.2f}/5 (median={s.median_rating:.2f}), "
        f"polarity={s.mean_polarity:+.2f}, pos={s.positive_percentage}%, neg={s.negative_percentage}%, "
        f"note={s.qualitative_contradiction_note}"
        for s in summaries
    ]

    catalog_lines = []
    for ref in list(catalog.values())[:40]:
        if ref.source_type == "feature_evaluation":
            catalog_lines.append(
                f"[{ref.evidence_id}] (QUANT | persona={ref.persona_id} {ref.persona_name} | "
                f"feature={ref.feature_name} | rating={ref.rating}/5 | sentiment={ref.sentiment}): "
                f"{ref.verbatim_quote[:140]}"
            )
        else:
            catalog_lines.append(
                f"[{ref.evidence_id}] (QUAL | persona={ref.persona_id} {ref.persona_name} | "
                f"sentiment={ref.sentiment} | Q={str(ref.question)[:60]}): "
                f"{ref.verbatim_quote[:140]}"
            )

    avg_adopt = (
        round(float(users_df["adoption_score"].mean()), 1)
        if not users_df.empty and "adoption_score" in users_df.columns
        else 0.0
    )

    system_prompt = (
        "You are an Insights Builder & Research Probe Strategist for synthetic user research. "
        "Populate structured_insights (2-4 items) grounded STRICTLY in the provided [EV-...] evidence IDs. "
        "NEVER invent or alter evidence IDs. Include contradictory_evidence_ids when opposing reactions exist. "
        "Keep statistical caveats modest for small synthetic panels."
    )
    user_prompt = (
        f"Product: {product_name} (Synthetic Panel size: {len(users_df)}, Avg Adoption Score: {avg_adopt}%)\n\n"
        "Feature Statistics:\n" + ("\n".join(stat_lines) or "None") + "\n\n"
        "Verified Evidence Catalog (cite exact [EV-...] IDs only):\n"
        + ("\n".join(catalog_lines) or "None")
        + "\n\n"
        "Return executive_summary, feature_sentiment_verdict, 3 key_themes, 3 top_opportunities, "
        "3 probe_followups, and 2-4 structured_insights citing exact supporting_evidence_ids "
        "and contradictory_evidence_ids from the Verified Evidence Catalog."
    )

    res = router.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=StudyInsights,
        prefer_fast=False,
        max_tokens=900,
        temperature=0.25,
    )
    parsed = res.parsed
    drafts = list(getattr(parsed, "structured_insights", None) or [])

    grounded_insights, rejected_ids = ground_insight_drafts(
        drafts=drafts,
        catalog=catalog,
        panel_size=len(users_df),
        features_df=features_df,
    )

    return StudyInsights(
        executive_summary=parsed.executive_summary,
        feature_sentiment_verdict=parsed.feature_sentiment_verdict,
        key_themes=parsed.key_themes,
        top_opportunities=parsed.top_opportunities,
        probe_followups=parsed.probe_followups,
        structured_insights=drafts,
        synthetic_disclaimer=SYNTHETIC_RESEARCH_DISCLAIMER,
        evidence_insights=grounded_insights,
        rejected_fabricated_citations=rejected_ids,
        evidence_catalog_size=len(catalog),
    ).model_dump()
