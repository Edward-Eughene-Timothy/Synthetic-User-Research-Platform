import csv
import html as html_lib
import io
import json
import statistics
import textwrap
from datetime import UTC, datetime

import pandas as pd

from .agents import main_orchestrator
from .analytics import (
    compare_segments,
    compute_persona_journey_friction,
    flatten_simulation_results,
    summarize_feature_statistics,
)
from .insights import build_study_insights
from .llm_router import LLMRouter
from .pdf_report import render_styled_research_pdf

WHAT_IF_DISCLAIMER = (
    "Simulated Scenario Output Only: Rating and sentiment differences across propositions reflect "
    "synthetic persona responses to hypothetical descriptions, not causal effects or actual market demand."
)


def _pdf_escape(text: str) -> str:
    # Restrict cleanly to WinAnsi/ASCII printable characters for standard Type1 Helvetica PDF output
    ascii_text = text.encode("latin-1", errors="replace").decode("latin-1")
    return ascii_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def render_text_lines_to_pdf_bytes(title: str, lines: list[str]) -> bytes:
    """
    Generate a clean multi-page PDF 1.4 document with wrapped Helvetica typography and valid xref table.
    Zero external PDF dependencies required.
    """
    wrapped_lines: list[tuple[str, bool]] = [(title, True), ("", False)]
    for raw in lines:
        s = str(raw).rstrip()
        if not s:
            wrapped_lines.append(("", False))
            continue
        is_heading = s.startswith("## ")
        clean = s[3:].strip() if is_heading else s
        width = 76 if is_heading else 90
        for part in textwrap.wrap(clean, width=width) or [""]:
            wrapped_lines.append((part, is_heading))

    lines_per_page = 46
    pages: list[list[tuple[str, bool]]] = [
        wrapped_lines[i : i + lines_per_page]
        for i in range(0, max(len(wrapped_lines), 1), lines_per_page)
    ]

    # Object numbering:
    # 1 = Catalog, 2 = Pages, 3 = Regular Font, 4 = Bold Font
    # For each page p (0..P-1): page_obj = 5 + 2*p, content_obj = 6 + 2*p
    num_pages = len(pages)
    page_ids = [5 + 2 * i for i in range(num_pages)]

    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: (
            b"<< /Type /Pages /Kids ["
            + " ".join(f"{pid} 0 R" for pid in page_ids).encode("ascii")
            + f"] /Count {num_pages} >>".encode("ascii")
        ),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        4: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    }

    for p_idx, page_lines in enumerate(pages):
        page_obj_id = 5 + 2 * p_idx
        content_obj_id = 6 + 2 * p_idx

        stream_cmds = ["BT", "/F2 12 Tf", "48 752 Td", "15 TL"]
        for line_idx, (txt, is_heading) in enumerate(page_lines):
            font_tag = "/F2 11 Tf" if is_heading else "/F1 9.5 Tf"
            escaped = _pdf_escape(txt)
            if line_idx == 0 and p_idx == 0:
                stream_cmds.append(f"/F2 14 Tf ({escaped}) Tj T*")
                stream_cmds.append("/F1 9.5 Tf")
            else:
                stream_cmds.append(f"{font_tag} ({escaped}) Tj T*")
        stream_cmds.append(f"/F1 8 Tf 0 -10 Td (Page {p_idx + 1} of {num_pages}) Tj")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1", errors="replace")

        objects[page_obj_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
            f"/Contents {content_obj_id} 0 R >>"
        ).encode("ascii")
        objects[content_obj_id] = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for obj_id in sorted(objects.keys()):
        offsets[obj_id] = len(out)
        out.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        out.extend(objects[obj_id])
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    total_objs = len(objects) + 1
    out.extend(f"xref\n0 {total_objs}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for obj_id in range(1, total_objs):
        out.extend(f"{offsets[obj_id]:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {total_objs} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def run_what_if_simulation(
    product_name: str,
    scenarios: list[dict],
    shared_personas: list[dict],
    questions: list[str],
    router: LLMRouter | None = None,
    allow_baseline: bool = False,
) -> dict:
    """
    Simulate alternative product/pricing propositions across the same persona panel.
    Clearly labels outputs as simulated scenario outputs, not causal or market proof.
    """
    if len(scenarios) < 2:
        raise ValueError("Provide at least 2 scenarios to run a What-if comparison.")
    if not shared_personas:
        raise ValueError("At least one shared persona is required.")
    if not questions:
        raise ValueError("At least one research question is required.")

    scenario_outputs: list[dict] = []
    base_mean_rating: float | None = None
    base_mean_polarity: float | None = None

    for idx, sc in enumerate(scenarios):
        sc_name = str(sc.get("name") or f"Scenario {idx + 1}").strip()
        sc_features = [str(f).strip() for f in (sc.get("features") or []) if str(f).strip()]
        sc_desc = str(sc.get("description") or "").strip()
        if not sc_features:
            raise ValueError(f"Scenario '{sc_name}' must specify at least one feature/proposition.")

        prop_product = f"{product_name} [{sc_name}]" + (f" — {sc_desc}" if sc_desc else "")
        raw_results = [
            main_orchestrator(
                questions=questions,
                features=sc_features,
                memory=None,
                product_name=prop_product,
                router=router,
                persona=p,
                allow_baseline=allow_baseline,
            )
            for p in shared_personas
        ]
        users_df, features_df, interviews_df = flatten_simulation_results(raw_results)
        mean_rating = round(float(features_df["rating"].mean()), 3) if not features_df.empty else 0.0
        mean_polarity = (
            round(float(features_df["polarity_score"].mean()), 3) if not features_df.empty else 0.0
        )
        mean_adoption = round(float(users_df["adoption_score"].mean()), 1) if not users_df.empty else 0.0

        if base_mean_rating is None:
            base_mean_rating = mean_rating
        if base_mean_polarity is None:
            base_mean_polarity = mean_polarity

        objections = []
        if not features_df.empty:
            for _, row in features_df.iterrows():
                if int(row["rating"]) <= 3 or float(row["polarity_score"]) < 0:
                    objections.append(
                        {
                            "persona": row["user"],
                            "feature": row["feature"],
                            "rating": int(row["rating"]),
                            "feedback": row["feedback"],
                        }
                    )

        feat_prefs = []
        for s in summarize_feature_statistics(features_df):
            feat_prefs.append(
                {
                    "feature": s.feature_name,
                    "mean_rating": s.mean_rating,
                    "mean_polarity": s.mean_polarity,
                    "positive_pct": s.positive_percentage,
                }
            )

        insights = build_study_insights(
            product_name=prop_product,
            users_df=users_df,
            features_df=features_df,
            interviews_df=interviews_df,
            router=router,
            allow_baseline=allow_baseline,
        )

        scenario_outputs.append(
            {
                "scenario_name": sc_name,
                "description": sc_desc,
                "features": sc_features,
                "mean_rating": mean_rating,
                "rating_delta_vs_base": round(mean_rating - base_mean_rating, 3),
                "mean_polarity": mean_polarity,
                "polarity_delta_vs_base": round(mean_polarity - base_mean_polarity, 3),
                "mean_adoption": mean_adoption,
                "objections": objections,
                "feature_preferences": feat_prefs,
                "insights_summary": insights.get("executive_summary", ""),
                "insights": insights,
                "is_simulated_scenario": True,
            }
        )

    return {
        "product_name": product_name,
        "shared_persona_ids": [p.get("persona_id", p.get("name")) for p in shared_personas],
        "scenarios": scenario_outputs,
        "disclaimer": WHAT_IF_DISCLAIMER,
    }


def build_persona_comparison(
    personas_or_users_df: pd.DataFrame | list[dict],
    selected_names: list[str],
    features_df: pd.DataFrame,
    interviews_df: pd.DataFrame,
) -> dict:
    """
    Assemble full comparison across demographics, psychographics, feature ratings,
    pain points, sentiment, objections, interview quotes, and journey friction.
    """
    users_df = (
        personas_or_users_df
        if isinstance(personas_or_users_df, pd.DataFrame)
        else pd.DataFrame(personas_or_users_df)
    )
    if users_df.empty or not selected_names:
        return {"personas": [], "profile_table": [], "feature_matrix": [], "interviews": {}}

    sub = users_df[users_df["name"].isin(selected_names)]
    profile_rows: list[dict] = []
    persona_details: list[dict] = []
    interviews_by_persona: dict[str, list[dict]] = {}

    for _, u_row in sub.iterrows():
        pname = str(u_row["name"])
        friction = compute_persona_journey_friction(users_df, features_df, interviews_df, pname)
        p_feats = (
            features_df[features_df["user"] == pname]
            if not features_df.empty and "user" in features_df.columns
            else pd.DataFrame()
        )
        feat_ratings = (
            {str(r["feature"]): int(r["rating"]) for _, r in p_feats.iterrows()}
            if not p_feats.empty
            else {}
        )
        p_ints = (
            interviews_df[interviews_df["name"] == pname]
            if not interviews_df.empty and "name" in interviews_df.columns
            else pd.DataFrame()
        )
        interviews_by_persona[pname] = [
            {
                "question": r.get("question", ""),
                "answer": r.get("answer", ""),
                "sentiment": r.get("sentiment", "Neutral"),
            }
            for _, r in p_ints.iterrows()
        ]
        row_dict = {
            "persona_id": u_row.get("persona_id", ""),
            "name": pname,
            "age": u_row.get("age"),
            "city": u_row.get("city", ""),
            "occupation": u_row.get("occupation", ""),
            "budget": u_row.get("budget", ""),
            "behavior": u_row.get("behavior", ""),
            "risk_taking": u_row.get("risk_taking", "Medium"),
            "price_sensitivity": u_row.get("price_sensitivity", "Medium"),
            "brand_loyalty": u_row.get("brand_loyalty", "Medium"),
            "technology_adoption": u_row.get("technology_adoption", "Medium"),
            "primary_pain_point": u_row.get("primary_pain_point", ""),
            "customer_sentiment": u_row.get("customer_sentiment", "Neutral"),
            "adoption_score": u_row.get("adoption_score", 0),
            "friction_count": friction.get("friction_count", 0),
        }
        profile_rows.append(row_dict)
        persona_details.append(
            {
                **row_dict,
                "feature_ratings": feat_ratings,
                "objections": friction.get("friction_features", []),
                "journey_steps": friction.get("journey_steps", []),
                "interviews": interviews_by_persona[pname],
            }
        )

    feat_matrix = (
        features_df[features_df["user"].isin(selected_names)]
        .pivot_table(index="feature", columns="user", values="rating", aggfunc="mean")
        .round(2)
        .reset_index()
        .to_dict(orient="records")
        if not features_df.empty and {"user", "feature", "rating"}.issubset(features_df.columns)
        else []
    )

    return {
        "personas": persona_details,
        "profile_table": profile_rows,
        "feature_matrix": feat_matrix,
        "interviews": interviews_by_persona,
    }


def _extract_study_snapshot(exp: dict) -> dict:
    payload = exp.get("payload") or {}
    prov = exp.get("provenance") or {}
    insights = payload.get("insights") or {}
    results = payload.get("results") or []

    feat_stats = payload.get("feature_statistics") or []
    feat_map: dict[str, dict] = {}
    if feat_stats:
        for fs in feat_stats:
            fname = str(fs.get("feature_name", ""))
            if fname:
                feat_map[fname] = {
                    "mean_rating": float(fs.get("mean_rating", 0.0)),
                    "mean_polarity": float(fs.get("mean_polarity", 0.0)),
                    "opposing_count": len(fs.get("opposing_sentiment_records") or []),
                }
    elif results:
        _, f_df, _ = flatten_simulation_results(results)
        for s in summarize_feature_statistics(f_df):
            feat_map[s.feature_name] = {
                "mean_rating": s.mean_rating,
                "mean_polarity": s.mean_polarity,
                "opposing_count": len(s.opposing_sentiment_records),
            }

    adoptions = []
    for item in results:
        for turn in item.get("interview", []):
            if turn.get("adoption_score") is not None:
                adoptions.append(float(turn["adoption_score"]))

    return {
        "experiment_id": exp.get("experiment_id", ""),
        "product": prov.get("product_name") or exp.get("product", ""),
        "panel_size": int(prov.get("panel_size") or exp.get("number_of_users") or 0),
        "features": list(prov.get("tested_features") or exp.get("features") or []),
        "questions": list(prov.get("research_questions") or [exp.get("question", "")]),
        "models_used": list(prov.get("models_used") or []),
        "has_provenance": bool(prov),
        "feature_stats": feat_map,
        "key_themes": list(insights.get("key_themes") or []),
        "mean_adoption": round(statistics.mean(adoptions), 1) if adoptions else None,
        "contradictions": [
            fn for fn, meta in feat_map.items() if meta.get("opposing_count", 0) > 0
        ],
    }


def compare_experiments(exp_a: dict, exp_b: dict) -> dict:
    """
    Compare two saved experiments on feature ratings, sentiment polarity, themes,
    contradictions, AND configuration comparability so mismatched studies are flagged.
    """
    snap_a = _extract_study_snapshot(exp_a)
    snap_b = _extract_study_snapshot(exp_b)

    config_diffs: list[str] = []
    warnings: list[str] = []

    if snap_a["product"].lower() != snap_b["product"].lower():
        config_diffs.append(f"Product changed: '{snap_a['product']}' vs '{snap_b['product']}'")
    if snap_a["panel_size"] != snap_b["panel_size"]:
        config_diffs.append(f"Panel size differs: n={snap_a['panel_size']} vs n={snap_b['panel_size']}")
    if set(snap_a["features"]) != set(snap_b["features"]):
        config_diffs.append(
            f"Feature sets differ ({len(snap_a['features'])} vs {len(snap_b['features'])} features)"
        )
    if set(snap_a["questions"]) != set(snap_b["questions"]):
        config_diffs.append("Research question sets differ between studies")
    if snap_a["models_used"] != snap_b["models_used"]:
        config_diffs.append(
            f"Models differ: {snap_a['models_used'] or ['unknown']} vs {snap_b['models_used'] or ['unknown']}"
        )
    if not snap_a["has_provenance"] or not snap_b["has_provenance"]:
        warnings.append("At least one experiment is a legacy run without full provenance metadata.")
    if config_diffs:
        warnings.append(
            "Studies differ in configuration; observe differences cautiously rather than treating runs as equivalent."
        )

    all_feats = sorted(set(snap_a["feature_stats"]) | set(snap_b["feature_stats"]))
    feature_deltas: list[dict] = []
    for fname in all_feats:
        fa = snap_a["feature_stats"].get(fname)
        fb = snap_b["feature_stats"].get(fname)
        feature_deltas.append(
            {
                "feature": fname,
                "rating_a": fa["mean_rating"] if fa else None,
                "rating_b": fb["mean_rating"] if fb else None,
                "rating_diff_b_minus_a": (
                    round(fb["mean_rating"] - fa["mean_rating"], 3) if fa and fb else None
                ),
                "polarity_a": fa["mean_polarity"] if fa else None,
                "polarity_b": fb["mean_polarity"] if fb else None,
                "polarity_diff_b_minus_a": (
                    round(fb["mean_polarity"] - fa["mean_polarity"], 3) if fa and fb else None
                ),
            }
        )

    themes_a = set(snap_a["key_themes"])
    themes_b = set(snap_b["key_themes"])
    adoption_diff = (
        round(snap_b["mean_adoption"] - snap_a["mean_adoption"], 1)
        if snap_a["mean_adoption"] is not None and snap_b["mean_adoption"] is not None
        else None
    )

    return {
        "experiment_a": snap_a["experiment_id"],
        "experiment_b": snap_b["experiment_id"],
        "is_strictly_comparable": len(config_diffs) == 0 and not warnings,
        "configuration_differences": config_diffs,
        "comparability_warnings": warnings,
        "feature_deltas": feature_deltas,
        "newly_appearing_themes": sorted(themes_b - themes_a),
        "disappearing_themes": sorted(themes_a - themes_b),
        "shared_themes": sorted(themes_a & themes_b),
        "contradictory_features_a": snap_a["contradictions"],
        "contradictory_features_b": snap_b["contradictions"],
        "adoption_a": snap_a["mean_adoption"],
        "adoption_b": snap_b["mean_adoption"],
        "adoption_diff_b_minus_a": adoption_diff,
    }


REPORT_PRESETS = (
    "Full Research Report",
    "Executive Brief (BLUF)",
    "PM & Design Readout",
)


def _extract_rag_sources(provenance: dict | None, rag_hits: list[dict] | None) -> list[str]:
    sources: list[str] = []
    for doc_id in (provenance or {}).get("rag_document_ids") or []:
        s = str(doc_id).strip()
        if s and s not in sources:
            sources.append(s)
    for hit in rag_hits or []:
        src = str(hit.get("source") or hit.get("doc_id") or "").strip()
        if src and src not in sources:
            sources.append(src)
    return sources


def _collect_verbatim_quotes(
    users_df: pd.DataFrame,
    features_df: pd.DataFrame,
    interviews_df: pd.DataFrame,
) -> list[dict]:
    """Collect grounded verbatim quotes across feature evaluations and interview turns."""
    segment_by_id: dict[str, str] = {}
    segment_by_name: dict[str, str] = {}
    if not users_df.empty:
        for _, urow in users_df.iterrows():
            pid = str(urow.get("persona_id", "") or "")
            pname = str(urow.get("name", "") or "")
            seg = str(urow.get("behavior", "") or "")
            if pid:
                segment_by_id[pid] = seg
            if pname:
                segment_by_name[pname] = seg

    quotes: list[dict] = []
    seen_texts: set[tuple[str, str]] = set()

    if not features_df.empty:
        for _, frow in features_df.iterrows():
            text = str(frow.get("feedback", "") or "").strip()
            if not text:
                continue
            pid = str(frow.get("persona_id", "") or "")
            pname = str(frow.get("user", frow.get("name", "")) or "")
            key = (pname, text)
            if key in seen_texts:
                continue
            seen_texts.add(key)
            quotes.append(
                {
                    "persona_id": pid,
                    "persona_name": pname,
                    "segment": segment_by_id.get(pid) or segment_by_name.get(pname, ""),
                    "source_type": "feature_evaluation",
                    "topic": str(frow.get("feature", "") or ""),
                    "rating": int(frow["rating"]) if frow.get("rating") is not None else None,
                    "sentiment": str(frow.get("sentiment", "Neutral") or "Neutral"),
                    "quote": text,
                    "is_synthetic": True,
                }
            )

    if not interviews_df.empty:
        for _, irow in interviews_df.iterrows():
            text = str(irow.get("answer", "") or "").strip()
            if not text:
                continue
            pid = str(irow.get("persona_id", "") or "")
            pname = str(irow.get("name", "") or "")
            key = (pname, text)
            if key in seen_texts:
                continue
            seen_texts.add(key)
            quotes.append(
                {
                    "persona_id": pid,
                    "persona_name": pname,
                    "segment": segment_by_id.get(pid) or segment_by_name.get(pname, ""),
                    "source_type": "interview",
                    "topic": str(irow.get("question", "") or ""),
                    "rating": None,
                    "sentiment": str(irow.get("sentiment", "Neutral") or "Neutral"),
                    "quote": text,
                    "is_synthetic": True,
                }
            )
    return quotes


def _build_ranked_insights(evidence_insights: list[dict], panel_size: int) -> list[dict]:
    ranked: list[dict] = []
    denom = max(int(panel_size), 1)
    sorted_items = sorted(
        evidence_insights or [],
        key=lambda ins: (
            int(ins.get("evidence_count") or 0),
            len(ins.get("supporting_persona_ids") or []),
        ),
        reverse=True,
    )
    for idx, ins in enumerate(sorted_items, start=1):
        pids = [str(p) for p in (ins.get("supporting_persona_ids") or []) if str(p)]
        reach_count = len(set(pids)) or int(ins.get("evidence_count") or 0)
        reach_pct = round(min(reach_count / denom * 100.0, 100.0), 1) if panel_size > 0 else 0.0
        cat = str(ins.get("category") or "general")
        severity = "High Impact" if (reach_pct >= 50.0 or cat in ("friction", "pricing")) else "Moderate Signal"
        ranked.append(
            {
                **ins,
                "rank": idx,
                "reach_count": reach_count,
                "reach_pct": reach_pct,
                "priority_tag": severity,
            }
        )
    return ranked


def _build_prioritized_recommendations(
    ranked_insights: list[dict],
    opportunities: list[str],
    contradictions: list[dict],
    followups: list[str],
) -> list[dict]:
    items: list[dict] = []
    seen_texts: set[str] = set()

    for ins in ranked_insights:
        rec = str(ins.get("recommended_action") or "").strip()
        if rec and rec.lower() not in seen_texts:
            seen_texts.add(rec.lower())
            items.append(
                {
                    "priority": ins.get("priority_tag", "High Impact"),
                    "category": ins.get("category", "general"),
                    "recommendation": rec,
                    "rationale": f"Grounded in {ins.get('insight_id', 'insight')}: {ins.get('title', '')} (reach {ins.get('reach_pct', 0)}%).",
                }
            )

    for opp in opportunities or []:
        txt = str(opp).strip()
        if txt and txt.lower() not in seen_texts:
            seen_texts.add(txt.lower())
            items.append(
                {
                    "priority": "High Impact",
                    "category": "product_opportunity",
                    "recommendation": txt,
                    "rationale": "Surfaced in cross-panel opportunity synthesis.",
                }
            )

    if contradictions:
        feat_names = ", ".join(c.get("feature", "") for c in contradictions[:3] if c.get("feature"))
        rec_txt = (
            f"Probe opposing user segments on contested feature(s): {feat_names} "
            "before committing engineering scope."
        )
        items.append(
            {
                "priority": "Validate with Humans",
                "category": "divergence_resolution",
                "recommendation": rec_txt,
                "rationale": f"{len(contradictions)} feature(s) showed opposing sentiment across personas.",
            }
        )

    items.append(
        {
            "priority": "Validate with Humans",
            "category": "empirical_validation",
            "recommendation": "Run a targeted real-user survey (CSV calibration) or 5-8 live customer interviews against top pricing & friction hypotheses.",
            "rationale": "Synthetic panel signals indicate directional themes, not real-world statistical prevalence.",
        }
    )

    for fq in (followups or [])[:2]:
        fq_txt = str(fq).strip()
        if fq_txt and fq_txt.lower() not in seen_texts:
            seen_texts.add(fq_txt.lower())
            items.append(
                {
                    "priority": "Explore Next",
                    "category": "followup_probe",
                    "recommendation": f"Follow-up discussion guide probe: {fq_txt}",
                    "rationale": "Recommended next qualitative probe from synthesis.",
                }
            )
    return items


def build_report_payload_from_study(
    product_name: str,
    questions: list[str],
    features: list[str],
    users_df: pd.DataFrame,
    features_df: pd.DataFrame,
    interviews_df: pd.DataFrame,
    insights: dict,
    provenance: dict | None = None,
    diversity_report: dict | None = None,
    study_id: str | None = None,
    rag_hits: list[dict] | None = None,
    segment_comparison: list[dict] | None = None,
    author_name: str = "",
    report_subtitle: str = "",
) -> dict:
    """Assemble verified, non-fabricated report data aligned with Synthetic Users report formats."""
    stats = [s.model_dump() for s in summarize_feature_statistics(features_df)]
    contradictions = [
        {
            "feature": s["feature_name"],
            "note": s["qualitative_contradiction_note"],
            "opposing_records": s["opposing_sentiment_records"],
        }
        for s in stats
        if s.get("opposing_sentiment_records")
    ]
    panel_cols = (
        "persona_id",
        "name",
        "age",
        "city",
        "occupation",
        "budget",
        "behavior",
        "device",
        "risk_taking",
        "price_sensitivity",
        "brand_loyalty",
        "technology_adoption",
        "primary_pain_point",
        "adoption_score",
        "customer_sentiment",
        "journey",
    )
    panel_comp = (
        users_df[[c for c in panel_cols if c in users_df.columns]].to_dict(orient="records")
        if not users_df.empty
        else []
    )
    interview_findings = (
        interviews_df[
            [
                c
                for c in ("persona_id", "name", "question", "answer", "sentiment", "polarity_score")
                if c in interviews_df.columns
            ]
        ].to_dict(orient="records")
        if not interviews_df.empty
        else []
    )

    limitations = [
        insights.get(
            "synthetic_disclaimer",
            "Synthetic Research Finding: Generated from simulated synthetic personas rather than real human customers.",
        ),
        f"Synthetic sample size: n={len(users_df)} personas.",
    ]
    for lim in (diversity_report or {}).get("diversity_limitations", []):
        if lim not in limitations:
            limitations.append(lim)

    mean_pol = (
        round(float(features_df["polarity_score"].mean()), 3)
        if not features_df.empty and "polarity_score" in features_df.columns
        else None
    )
    overall_mean_rating = (
        round(float(features_df["rating"].mean()), 2)
        if not features_df.empty and "rating" in features_df.columns
        else None
    )
    mean_adoption = (
        round(float(users_df["adoption_score"].mean()), 1)
        if not users_df.empty and "adoption_score" in users_df.columns
        else None
    )

    sent_counts = {"positive": 0, "neutral": 0, "negative": 0}
    if not users_df.empty and "customer_sentiment" in users_df.columns:
        for val in users_df["customer_sentiment"]:
            s_low = str(val or "").lower()
            if "pos" in s_low:
                sent_counts["positive"] += 1
            elif "neg" in s_low or "skept" in s_low:
                sent_counts["negative"] += 1
            else:
                sent_counts["neutral"] += 1

    rag_sources = _extract_rag_sources(provenance, rag_hits)
    grounding_mode = (
        f"RAG-Grounded ({len(rag_sources)} source doc(s))"
        if rag_sources
        else "Calibrated Synthetic Panel (LLM + Psychographic Priors)"
    )

    evidence_insights = list(insights.get("evidence_insights") or [])
    ranked_insights = _build_ranked_insights(evidence_insights, len(users_df))
    verbatim_quotes = _collect_verbatim_quotes(users_df, features_df, interviews_df)

    seg_rows = list(segment_comparison or [])
    if not seg_rows and not features_df.empty and not users_df.empty:
        feats_for_seg = features_df
        if "behavior" not in feats_for_seg.columns and "behavior" in users_df.columns:
            feats_for_seg = feats_for_seg.copy()
            beh_by_id = (
                dict(zip(users_df["persona_id"], users_df["behavior"], strict=False))
                if "persona_id" in users_df.columns
                else {}
            )
            beh_by_name = (
                dict(zip(users_df["name"], users_df["behavior"], strict=False))
                if "name" in users_df.columns
                else {}
            )
            feats_for_seg["behavior"] = [
                beh_by_id.get(r.get("persona_id"))
                or beh_by_name.get(r.get("user", r.get("name")))
                or "General"
                for _, r in feats_for_seg.iterrows()
            ]
        seg_df = compare_segments(feats_for_seg, users_df)
        if not seg_df.empty:
            seg_rows = seg_df.to_dict(orient="records")

    journey_rows: list[dict] = []
    if not users_df.empty and "name" in users_df.columns:
        for pname in users_df["name"].tolist():
            jf = compute_persona_journey_friction(users_df, features_df, interviews_df, str(pname))
            if jf:
                journey_rows.append(
                    {
                        "persona_id": jf.get("persona_id", ""),
                        "name": jf.get("persona_name", pname),
                        "behavior": jf.get("behavior", ""),
                        "adoption_score": jf.get("adoption_score", 0),
                        "friction_count": jf.get("friction_count", 0),
                        "journey": " -> ".join(jf.get("journey_steps") or []),
                    }
                )
    prioritized_recs = _build_prioritized_recommendations(
        ranked_insights=ranked_insights,
        opportunities=list(insights.get("top_opportunities") or []),
        contradictions=contradictions,
        followups=list(insights.get("probe_followups") or []),
    )

    resolved_study_id = (
        study_id
        or ((provenance or {}).get("execution_config") or {}).get("study_id")
        or (provenance or {}).get("experiment_id")
        or "active-session"
    )
    subtitle_clean = (
        report_subtitle.strip()
        or f"Synthetic User Research & Feature Validation Report — {product_name}"
    )

    return {
        "product_name": product_name,
        "report_metadata": {
            "study_id": resolved_study_id,
            "experiment_id": (provenance or {}).get("experiment_id"),
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "study_timestamp": (provenance or {}).get("timestamp", ""),
            "author_name": author_name.strip() or "Product Research Team (SLURP)",
            "report_subtitle": subtitle_clean,
            "grounding_mode": grounding_mode,
            "rag_sources": rag_sources,
            "synthetic_disclosure": (
                "SYNTHETIC RESEARCH DISCLOSURE: Participants, quotes, ratings, and journey steps in this "
                "report were generated by calibrated AI personas in SLURP and reflect directional product signals "
                "rather than empirical human sampling."
            ),
        },
        "kpis": {
            "panel_size": len(users_df),
            "features_tested": len(features),
            "questions_asked": len(questions),
            "overall_mean_rating": overall_mean_rating,
            "mean_adoption_score": mean_adoption,
            "mean_feature_polarity": mean_pol,
            "sentiment_breakdown": sent_counts,
            "grounded_insight_count": sum(
                1 for i in evidence_insights if i.get("validation_status") == "grounded"
            ),
            "contradiction_count": len(contradictions),
        },
        "executive_summary": insights.get("executive_summary", "Not available."),
        "research_objective": "; ".join(questions) if questions else "Evaluate product features & adoption.",
        "research_questions": list(questions),
        "study_configuration": {
            "panel_size": len(users_df),
            "features_count": len(features),
            "questions_count": len(questions),
            "models_used": (provenance or {}).get("models_used", []),
            "providers_used": (provenance or {}).get("providers_used", []),
            "app_version": (provenance or {}).get("app_version", "unknown"),
            "prompt_version": (provenance or {}).get("prompt_version", "unknown"),
            "schema_version": (provenance or {}).get("schema_version", "unknown"),
            "calibration_version": (provenance or {}).get("calibration_version", "unknown"),
            "grounding_mode": grounding_mode,
            "rag_sources": rag_sources,
        },
        "methodology_and_diversity": diversity_report or {},
        "panel_composition": panel_comp,
        "tested_features": list(features),
        "feature_statistics": stats,
        "segment_breakdown": seg_rows,
        "sentiment_analysis": {
            "feature_verdict": insights.get("feature_sentiment_verdict", ""),
            "mean_feature_polarity": mean_pol,
            "mean_adoption_score": mean_adoption,
            "sentiment_breakdown": sent_counts,
        },
        "interview_findings": interview_findings,
        "evidence_backed_insights": evidence_insights,
        "ranked_insights": ranked_insights,
        "verbatim_quotes": verbatim_quotes,
        "journey_friction": journey_rows,
        "contradictory_findings": contradictions,
        "opportunities": list(insights.get("top_opportunities") or []),
        "prioritized_recommendations": prioritized_recs,
        "limitations": limitations,
        "validation_recommendations": [
            "Validate top synthetic drivers and pricing sensitivity with a real human sample (survey CSV / user interviews).",
            "Investigate features showing opposing sentiment stances before finalizing product decisions.",
            *(insights.get("probe_followups") or [])[:2],
        ],
    }


def build_report_payload_from_experiment(
    exp_detail: dict,
    author_name: str = "",
    report_subtitle: str = "",
) -> dict:
    """Assemble a complete report payload directly from any saved historical experiment record."""
    if not exp_detail:
        raise ValueError("Experiment record is empty or missing.")

    payload = exp_detail.get("payload") or {}
    prov = exp_detail.get("provenance") or {}
    raw_results = payload.get("results") or []

    if raw_results:
        users_df, features_df, interviews_df = flatten_simulation_results(raw_results)
    else:
        users_df = pd.DataFrame()
        features_df = pd.DataFrame()
        interviews_df = pd.DataFrame()

    product_name = prov.get("product_name") or exp_detail.get("product") or "Untitled Study"
    questions = list(
        prov.get("research_questions")
        or [q.strip() for q in str(exp_detail.get("question") or "").split("|") if q.strip()]
    )
    features = list(prov.get("tested_features") or exp_detail.get("features") or [])

    insights = dict(payload.get("insights") or {})
    if not insights.get("executive_summary") and exp_detail.get("result"):
        insights["executive_summary"] = str(exp_detail["result"])

    report = build_report_payload_from_study(
        product_name=product_name,
        questions=questions,
        features=features,
        users_df=users_df,
        features_df=features_df,
        interviews_df=interviews_df,
        insights=insights,
        provenance={**prov, "experiment_id": exp_detail.get("experiment_id")},
        diversity_report=payload.get("diversity_report") or {},
        study_id=(prov.get("execution_config") or {}).get("study_id") or exp_detail.get("experiment_id"),
        rag_hits=None,
        segment_comparison=payload.get("segment_comparison") or [],
        author_name=author_name,
        report_subtitle=report_subtitle,
    )
    if not report["feature_statistics"] and payload.get("feature_statistics"):
        report["feature_statistics"] = list(payload["feature_statistics"])
    if not report["kpis"].get("panel_size") and exp_detail.get("number_of_users"):
        report["kpis"]["panel_size"] = int(exp_detail["number_of_users"])
        report["study_configuration"]["panel_size"] = int(exp_detail["number_of_users"])
    return report


def _preset_sections(
    preset: str,
    include_verbatim: bool = True,
    include_contradictions: bool = True,
    include_journey: bool = True,
    include_appendix: bool = True,
) -> dict[str, bool]:
    is_exec = preset == "Executive Brief (BLUF)"
    is_pm = preset == "PM & Design Readout"
    return {
        "methodology": not is_exec,
        "personas": not is_exec,
        "ranked_insights": True,
        "feature_scorecard": True,
        "segment_breakdown": not is_exec,
        "verbatim_quotes": include_verbatim and (not is_exec),
        "contradictions": include_contradictions,
        "journey": include_journey and (not is_exec),
        "recommendations": True,
        "appendix": include_appendix and (not is_exec) and (not is_pm),
    }


def generate_research_report_markdown(
    report: dict,
    preset: str = "Full Research Report",
    include_verbatim: bool = True,
    include_contradictions: bool = True,
    include_journey: bool = True,
    include_appendix: bool = True,
) -> str:
    """Render a Synthetic-Users-style stakeholder research report in clean Markdown."""
    sec = _preset_sections(
        preset,
        include_verbatim=include_verbatim,
        include_contradictions=include_contradictions,
        include_journey=include_journey,
        include_appendix=include_appendix,
    )
    meta = report.get("report_metadata") or {}
    kpis = report.get("kpis") or {}
    cfg = report.get("study_configuration") or {}
    sent = report.get("sentiment_analysis") or {}
    product = report.get("product_name", "Product")

    lines: list[str] = [
        f"# {product} — Synthetic User Research Report",
        f"*{meta.get('report_subtitle', 'Product Discovery & Concept Evaluation')}*  ",
        f"**Format:** {preset} · **Study ID:** `{meta.get('study_id', 'active')}` · **Author:** {meta.get('author_name', 'SLURP')} · **Generated:** {meta.get('generated_at', '')}",
        "",
        f"> **{meta.get('synthetic_disclosure', 'SYNTHETIC RESEARCH DISCLOSURE: Results derive from simulated personas rather than empirical human sampling.')}**",
        "",
        "---",
        "",
        "## 1. Executive Summary (BLUF)",
        "",
        str(report.get("executive_summary", "Not available.")),
        "",
        f"**Feature Verdict:** {sent.get('feature_verdict', 'Not available.')}",
        "",
        "| Headline Metric | Observed Signal |",
        "|---|---|",
        f"| Synthetic Panel Size | n = {kpis.get('panel_size', cfg.get('panel_size', 0))} participants |",
        f"| Mean Feature Rating | {kpis.get('overall_mean_rating', 'N/A')} / 5.0 |",
        f"| Mean Adoption Likelihood | {sent.get('mean_adoption_score', 'N/A')}% |",
        f"| Mean Sentiment Polarity | {sent.get('mean_feature_polarity', 'N/A')} (-1.0 to +1.0) |",
        f"| Grounded Insights | {kpis.get('grounded_insight_count', len(report.get('ranked_insights') or []))} |",
        f"| Opposing / Contradictory Features | {kpis.get('contradiction_count', len(report.get('contradictory_findings') or []))} |",
        "",
    ]

    if sec["methodology"]:
        div = report.get("methodology_and_diversity") or {}
        lines.extend(
            [
                "## 2. Research Objective & Methodology",
                "",
                f"- **Research Questions:** {report.get('research_objective', 'N/A')}",
                f"- **Grounding Architecture:** {meta.get('grounding_mode', cfg.get('grounding_mode', 'Calibrated Synthetic Panel'))}",
                f"- **First-Party Context Documents:** {', '.join(meta.get('rag_sources') or ['None (Prompt + Psychographic Priors Only)'])}",
                f"- **User Segments Represented:** {div.get('unique_segments', 'N/A')} · **Psychographic Diversity Score:** {div.get('psychographic_diversity_score', 'N/A')}",
                "",
            ]
        )

    if sec["personas"]:
        lines.extend(["## 3. Synthetic Personas Profiled", ""])
        panel = report.get("panel_composition") or []
        if panel:
            lines.extend(
                [
                    "| ID | Persona | Segment / Behavior | Role & City | Budget | Risk / Price Sens. / Tech | Pain Point | Adoption | Sentiment |",
                    "|---|---|---|---|---|---|---|---|---|",
                ]
            )
            for p in panel:
                psych = f"{p.get('risk_taking', '-')}/{p.get('price_sensitivity', '-')}/{p.get('technology_adoption', '-')}"
                lines.append(
                    f"| {p.get('persona_id', '')} | {p.get('name', '')} ({p.get('age', '')}) | "
                    f"{p.get('behavior', '')} | {p.get('occupation', '')}, {p.get('city', '')} | "
                    f"{p.get('budget', '')} | {psych} | {p.get('primary_pain_point', '')} | "
                    f"{p.get('adoption_score', '')}% | {p.get('customer_sentiment', '')} |"
                )
        else:
            lines.append("*No detailed persona roster captured in this archive snapshot.*")
        lines.append("")

    if sec["ranked_insights"]:
        lines.extend(["## 4. Ranked Key Insights & Grounded Evidence", ""])
        ranked = report.get("ranked_insights") or []
        if ranked:
            for ins in ranked:
                lines.append(
                    f"### #{ins.get('rank', 1)}: {ins.get('title', '')} "
                    f"`[{ins.get('priority_tag', '')} · Reach: {ins.get('reach_count', 0)}/{kpis.get('panel_size', 0)} ({ins.get('reach_pct', 0)}%)]`"
                )
                lines.append(
                    f"*Category:* `{ins.get('category', 'general')}` · *Validation:* `{ins.get('validation_status', 'grounded')}`"
                )
                lines.append("")
                lines.append(f"**Synthesis Interpretation:** {ins.get('llm_interpretation') or ins.get('description', '')}")
                if ins.get("supporting_evidence"):
                    lines.append("")
                    lines.append("**Direct Participant Evidence (`[SYNTHETIC TRANSCRIPT]`):**")
                    for ev in ins["supporting_evidence"]:
                        tag = ev.get("feature_name") or ev.get("question") or ev.get("source_type")
                        lines.append(
                            f"> *\"{ev.get('verbatim_quote', '')}\"*  \n"
                            f"> — **{ev.get('persona_id', '')} {ev.get('persona_name', '')}** [{tag} · {ev.get('sentiment', '')}] `[SYNTHETIC TRANSCRIPT]`"
                        )
                if sec["contradictions"] and ins.get("contradictory_evidence"):
                    lines.append("")
                    lines.append("**Opposing Participant Signal:**")
                    for cev in ins["contradictory_evidence"]:
                        lines.append(
                            f"- `{cev.get('persona_id', '')} {cev.get('persona_name', '')}` ({cev.get('sentiment', '')}): \"{cev.get('verbatim_quote', '')}\""
                        )
                if ins.get("recommended_action"):
                    lines.append(f"\n- **Recommended Action:** {ins['recommended_action']}")
                lines.append("")
        else:
            for opp in report.get("opportunities") or ["No insights generated."]:
                lines.append(f"- {opp}")
            lines.append("")

    if sec["feature_scorecard"]:
        lines.extend(["## 5. Feature Evaluation Scorecard", ""])
        fstats = report.get("feature_statistics") or []
        if fstats:
            lines.extend(
                [
                    "| Feature | n | Mean | Median | Std Dev | Agreement | Pos % | Neg % | Coverage % | Disagreement / Note |",
                    "|---|---|---|---|---|---|---|---|---|---|",
                ]
            )
            for fs in fstats:
                flag = "Opposing Stances" if fs.get("opposing_sentiment_records") else ("Rating Spread" if fs.get("has_rating_disagreement") else "Aligned")
                lines.append(
                    f"| {fs.get('feature_name', '')} | {fs.get('sample_count', 0)} | {fs.get('mean_rating', 0)}/5 | "
                    f"{fs.get('median_rating', 0)} | {fs.get('standard_deviation', 0)} | {fs.get('inter_persona_agreement', 'N/A')} | "
                    f"{fs.get('positive_percentage', 0)}% | {fs.get('negative_percentage', 0)}% | {fs.get('evidence_coverage', 0)}% | {flag} |"
                )
        else:
            lines.append("*No feature statistics recorded.*")
        lines.append("")

    if sec["segment_breakdown"] and report.get("segment_breakdown"):
        lines.extend(["## 6. Segment-Level Comparison", ""])
        lines.extend(
            [
                "| User Segment | Samples | Mean Rating | Mean Polarity | Positive % | Adoption % |",
                "|---|---|---|---|---|---|",
            ]
        )
        for sr in report["segment_breakdown"]:
            seg_name = sr.get("segment") or sr.get("behavior") or ""
            adp_val = f"{sr['mean_adoption']}%" if sr.get("mean_adoption") is not None else "N/A"
            lines.append(
                f"| {seg_name} | {sr.get('sample_count', '')} | "
                f"{sr.get('mean_rating', '')}/5 | {sr.get('mean_polarity', '')} | "
                f"{sr.get('positive_pct', '')}% | {adp_val} |"
            )
        lines.append("")

    if sec["verbatim_quotes"]:
        quotes = report.get("verbatim_quotes") or []
        lines.extend(["## 7. Verbatim Participant Quotes (`[SYNTHETIC TRANSCRIPT]`)", ""])
        if quotes:
            for q in quotes[:16]:
                meta_q = f"{q.get('topic', '')}"
                if q.get("rating") is not None:
                    meta_q += f" · Rated {q['rating']}/5"
                lines.append(
                    f"- **[{q.get('sentiment', '')}]** \"{q.get('quote', '')}\" — *{q.get('persona_id', '')} {q.get('persona_name', '')} ({q.get('segment', '')})* · `{meta_q}` `[SYNTHETIC TRANSCRIPT]`"
                )
        else:
            lines.append("*No verbatim quotes stored.*")
        lines.append("")

    if sec["contradictions"]:
        lines.extend(["## 8. Contradictory Signals & Edge Cases", ""])
        contras = report.get("contradictory_findings") or []
        if contras:
            for c in contras:
                lines.append(f"- **{c.get('feature', '')}:** {c.get('note', '')}")
        else:
            lines.append("No opposing sentiment stances detected across features.")
        lines.append("")

    if sec["journey"] and report.get("journey_friction"):
        lines.extend(["## 9. User Journey & Friction Hotspots", ""])
        for jr in report["journey_friction"]:
            lines.append(
                f"- **{jr.get('name', '')}** ({jr.get('behavior', '')}) — Adoption: {jr.get('adoption_score', '')}% · "
                f"Friction Signals: {jr.get('friction_count', 0)} · Flow: `{jr.get('journey', '')}`"
            )
        lines.append("")

    if sec["recommendations"]:
        lines.extend(["## 10. Prioritized Recommendations & Validation Roadmap", ""])
        for rec in report.get("prioritized_recommendations") or []:
            lines.append(
                f"- **[{rec.get('priority', 'Action')}]** {rec.get('recommendation', '')}  \n"
                f"  *Rationale:* {rec.get('rationale', '')}"
            )
        lines.extend(["", "### Limitations & Guardrails"])
        for lim in report.get("limitations") or []:
            lines.append(f"- {lim}")
        lines.append("")

    if sec["appendix"]:
        lines.extend(
            [
                "## 11. Appendix — Provenance & Study Configuration",
                "",
                f"- **Experiment ID:** `{meta.get('experiment_id') or 'N/A'}` · **Timestamp:** `{meta.get('study_timestamp') or 'Active Session'}`",
                f"- **LLM Providers:** {', '.join(cfg.get('providers_used') or ['N/A'])} · **Models:** {', '.join(cfg.get('models_used') or ['N/A'])}",
                f"- **Versions:** App `{cfg.get('app_version')}` · Prompt `{cfg.get('prompt_version')}` · Schema `{cfg.get('schema_version')}` · Calibration `{cfg.get('calibration_version')}`",
                "",
            ]
        )
        if report.get("interview_findings"):
            lines.append("### Full Interview Excerpts (`[SYNTHETIC TRANSCRIPT]`)")
            for iv in report["interview_findings"][:20]:
                lines.append(
                    f"- **{iv.get('persona_id', '')} {iv.get('name', '')}** [{iv.get('sentiment', '')}] *Q: {iv.get('question', '')}* -> \"{iv.get('answer', '')}\""
                )

    return "\n".join(lines).strip() + "\n"


def generate_research_report_html(
    report: dict,
    preset: str = "Full Research Report",
    include_verbatim: bool = True,
    include_contradictions: bool = True,
    include_journey: bool = True,
    include_appendix: bool = True,
) -> bytes:
    """Render a clean, self-contained HTML executive research report ready for sharing or browser print."""
    sec = _preset_sections(
        preset,
        include_verbatim=include_verbatim,
        include_contradictions=include_contradictions,
        include_journey=include_journey,
        include_appendix=include_appendix,
    )
    e = html_lib.escape
    meta = report.get("report_metadata") or {}
    kpis = report.get("kpis") or {}
    cfg = report.get("study_configuration") or {}
    sent = report.get("sentiment_analysis") or {}
    product = str(report.get("product_name", "Product"))

    kpi_cards = [
        ("Panel Size", f"n = {kpis.get('panel_size', cfg.get('panel_size', 0))}"),
        ("Mean Rating", f"{kpis.get('overall_mean_rating', 'N/A')} / 5"),
        ("Mean Adoption", f"{sent.get('mean_adoption_score', 'N/A')}%"),
        ("Grounded Insights", str(kpis.get("grounded_insight_count", len(report.get("ranked_insights") or [])))),
        ("Contradictions", str(kpis.get("contradiction_count", 0))),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-label">{e(lbl)}</div><div class="kpi-val">{e(val)}</div></div>'
        for lbl, val in kpi_cards
    )

    body_parts: list[str] = [
        f"""
        <div class="hero">
            <div class="badge">{e(preset)} · Study {e(str(meta.get('study_id', 'active')))}</div>
            <h1>{e(product)} — Synthetic User Research Report</h1>
            <p class="subtitle">{e(str(meta.get('report_subtitle', '')))}</p>
            <div class="meta-row">Author: {e(str(meta.get('author_name', 'SLURP')))} · Grounding: {e(str(meta.get('grounding_mode', '')))} · Generated: {e(str(meta.get('generated_at', '')))}</div>
        </div>
        <div class="disclosure">{e(str(meta.get('synthetic_disclosure', '')))}</div>
        <div class="kpi-grid">{kpi_html}</div>
        <section>
            <h2>1. Executive Summary (BLUF)</h2>
            <p>{e(str(report.get('executive_summary', '')))}</p>
            <p><strong>Feature Verdict:</strong> {e(str(sent.get('feature_verdict', '')))}</p>
            <p><strong>Research Questions:</strong> {e(str(report.get('research_objective', '')))}</p>
        </section>
        """
    ]

    if sec["personas"] and report.get("panel_composition"):
        rows_html = "".join(
            f"<tr><td>{e(str(p.get('persona_id', '')))}</td><td><strong>{e(str(p.get('name', '')))}</strong> ({e(str(p.get('age', '')))})</td>"
            f"<td>{e(str(p.get('behavior', '')))}</td><td>{e(str(p.get('occupation', '')))} · {e(str(p.get('city', '')))}</td>"
            f"<td>{e(str(p.get('primary_pain_point', '')))}</td><td>{e(str(p.get('adoption_score', '')))}%</td><td>{e(str(p.get('customer_sentiment', '')))}</td></tr>"
            for p in report["panel_composition"]
        )
        body_parts.append(
            f"<section><h2>Synthetic Personas Profiled</h2><table><thead><tr><th>ID</th><th>Participant</th><th>Segment</th><th>Role & City</th><th>Primary Pain Point</th><th>Adoption</th><th>Sentiment</th></tr></thead><tbody>{rows_html}</tbody></table></section>"
        )

    if sec["ranked_insights"]:
        ins_blocks: list[str] = []
        for ins in report.get("ranked_insights") or []:
            quotes_html = ""
            for ev in ins.get("supporting_evidence") or []:
                quotes_html += (
                    f'<blockquote>"{e(str(ev.get("verbatim_quote", "")))}"'
                    f'<cite>— {e(str(ev.get("persona_id", "")))} {e(str(ev.get("persona_name", "")))} [{e(str(ev.get("feature_name") or ev.get("question") or ""))} · {e(str(ev.get("sentiment", "")))}] [SYNTHETIC TRANSCRIPT]</cite></blockquote>'
                )
            act_html = (
                f"<p><strong>Recommended Action:</strong> {e(str(ins['recommended_action']))}</p>"
                if ins.get("recommended_action")
                else ""
            )
            ins_blocks.append(
                f'<div class="card"><h3>#{ins.get("rank", 1)}: {e(str(ins.get("title", "")))} '
                f'<span class="tag">{e(str(ins.get("priority_tag", "")))} · Reach {ins.get("reach_count", 0)}/{kpis.get("panel_size", 0)} ({ins.get("reach_pct", 0)}%)</span></h3>'
                f'<p>{e(str(ins.get("llm_interpretation") or ins.get("description", "")))}</p>{quotes_html}{act_html}</div>'
            )
        if ins_blocks:
            body_parts.append(f"<section><h2>Ranked Key Insights & Supporting Evidence</h2>{''.join(ins_blocks)}</section>")

    if sec["feature_scorecard"] and report.get("feature_statistics"):
        f_rows = "".join(
            f"<tr><td><strong>{e(str(fs.get('feature_name', '')))}</strong></td><td>{fs.get('sample_count', 0)}</td>"
            f"<td>{fs.get('mean_rating', 0)}/5</td><td>{fs.get('median_rating', 0)}</td><td>{fs.get('standard_deviation', 0)}</td>"
            f"<td>{fs.get('inter_persona_agreement', 'N/A')}</td><td>{fs.get('positive_percentage', 0)}%</td><td>{fs.get('negative_percentage', 0)}%</td>"
            f"<td>{'Contradiction' if fs.get('opposing_sentiment_records') else 'Aligned'}</td></tr>"
            for fs in report["feature_statistics"]
        )
        body_parts.append(
            f"<section><h2>Feature Evaluation Scorecard</h2><table><thead><tr><th>Feature</th><th>n</th><th>Mean</th><th>Median</th><th>Std Dev</th><th>Agreement</th><th>Positive %</th><th>Negative %</th><th>Signal</th></tr></thead><tbody>{f_rows}</tbody></table></section>"
        )

    if sec["verbatim_quotes"] and report.get("verbatim_quotes"):
        q_html = "".join(
            f'<blockquote>"{e(str(q.get("quote", "")))}"'
            f'<cite>— {e(str(q.get("persona_id", "")))} {e(str(q.get("persona_name", "")))} ({e(str(q.get("segment", "")))}) · {e(str(q.get("topic", "")))} · {e(str(q.get("sentiment", "")))} [SYNTHETIC TRANSCRIPT]</cite></blockquote>'
            for q in report["verbatim_quotes"][:12]
        )
        body_parts.append(f"<section><h2>Verbatim Participant Quotes</h2>{q_html}</section>")

    if sec["journey"] and report.get("journey_friction"):
        j_rows = "".join(
            f"<tr><td>{e(str(jr.get('name', '')))}</td><td>{e(str(jr.get('behavior', '')))}</td>"
            f"<td>{jr.get('friction_count', 0)}</td><td><code>{e(str(jr.get('journey', '')))}</code></td></tr>"
            for jr in report["journey_friction"]
        )
        body_parts.append(
            f"<section><h2>User Journey & Friction Map</h2><table><thead><tr><th>Participant</th><th>Segment</th><th>Friction Signals</th><th>Journey Flow</th></tr></thead><tbody>{j_rows}</tbody></table></section>"
        )

    if sec["recommendations"]:
        rec_items = "".join(
            f"<li><span class='tag'>{e(str(r.get('priority', 'Action')))}</span> <strong>{e(str(r.get('recommendation', '')))}</strong><br><small>{e(str(r.get('rationale', '')))}</small></li>"
            for r in (report.get("prioritized_recommendations") or [])
        )
        lim_items = "".join(f"<li>{e(str(lim))}</li>" for lim in (report.get("limitations") or []))
        body_parts.append(
            f"<section><h2>Prioritized Recommendations & Validation Roadmap</h2><ul>{rec_items}</ul><h3>Study Scope & Limitations</h3><ul>{lim_items}</ul></section>"
        )

    if sec["appendix"]:
        body_parts.append(
            f"<section><h2>Provenance & Study Configuration Appendix</h2>"
            f"<p><strong>Providers:</strong> {e(', '.join(cfg.get('providers_used') or ['N/A']))} · "
            f"<strong>Models:</strong> {e(', '.join(cfg.get('models_used') or ['N/A']))} · "
            f"<strong>App / Prompt / Schema:</strong> {e(str(cfg.get('app_version')))} / {e(str(cfg.get('prompt_version')))} / {e(str(cfg.get('schema_version')))}</p></section>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{e(product)} — SLURP Research Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif; color: #0f172a; background: #f8fafc; margin: 0; padding: 32px; line-height: 1.55; }}
  .wrap {{ max-width: 980px; margin: 0 auto; background: #ffffff; border-radius: 16px; padding: 36px 40px; box-shadow: 0 12px 32px rgba(15, 23, 42, 0.08); }}
  .hero {{ border-bottom: 2px solid #e2e8f0; padding-bottom: 18px; margin-bottom: 18px; }}
  .badge {{ display: inline-block; background: #0f172a; color: #00f5d4; font-size: 12px; font-weight: 700; padding: 4px 10px; border-radius: 999px; letter-spacing: 0.04em; text-transform: uppercase; }}
  h1 {{ margin: 10px 0 4px; font-size: 26px; color: #0f172a; }}
  .subtitle {{ margin: 0 0 8px; color: #475569; font-size: 15px; }}
  .meta-row {{ font-size: 13px; color: #64748b; }}
  .disclosure {{ background: #ecfeff; border-left: 4px solid #0891b2; padding: 12px 16px; border-radius: 8px; font-size: 13px; color: #164e63; margin-bottom: 22px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 26px; }}
  .kpi {{ background: #f1f5f9; border-radius: 10px; padding: 12px 14px; border: 1px solid #e2e8f0; }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; color: #64748b; letter-spacing: 0.05em; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; color: #0f172a; margin-top: 4px; }}
  section {{ margin-bottom: 26px; }}
  h2 {{ font-size: 18px; color: #0f172a; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; margin-top: 0; }}
  h3 {{ font-size: 15px; color: #0f172a; margin: 0 0 6px; }}
  .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; }}
  .tag {{ display: inline-block; background: #e0f2fe; color: #0369a1; font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px; margin-left: 6px; }}
  blockquote {{ margin: 8px 0; padding: 10px 14px; background: #ffffff; border-left: 3px solid #0ea5e9; border-radius: 6px; font-size: 13.5px; color: #1e293b; }}
  blockquote cite {{ display: block; margin-top: 4px; font-style: normal; font-size: 12px; color: #64748b; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
  th {{ background: #f1f5f9; color: #334155; font-weight: 600; }}
  ul {{ padding-left: 20px; }}
  li {{ margin-bottom: 8px; }}
  @media print {{ body {{ background: #ffffff; padding: 0; }} .wrap {{ box-shadow: none; padding: 16px; }} }}
</style>
</head>
<body><div class="wrap">{''.join(body_parts)}</div></body>
</html>"""
    return doc.encode("utf-8")


def generate_research_report_json(report: dict) -> bytes:
    """Serialize full grounded study report payload as indented UTF-8 JSON bytes."""
    return json.dumps(report, indent=2, ensure_ascii=False, default=str).encode("utf-8")


def generate_research_report_csv(report: dict) -> bytes:
    """Export all 13 structured research report sections as clean UTF-8 CSV bytes."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["section", "item", "metric_or_status", "detail"])

    writer.writerow(["1_executive_summary", report.get("product_name", ""), "summary", report.get("executive_summary", "")])
    writer.writerow(["2_research_objective", "questions", "objective", report.get("research_objective", "")])
    for k, v in (report.get("study_configuration") or {}).items():
        writer.writerow(["3_study_configuration", k, "config", str(v)])
    for p in report.get("panel_composition") or []:
        writer.writerow(
            [
                "4_panel_composition",
                f"{p.get('persona_id', '')} {p.get('name', '')}".strip(),
                f"{p.get('behavior', '')} | adoption={p.get('adoption_score', '')}%",
                f"{p.get('occupation', '')}, budget={p.get('budget', '')}, sentiment={p.get('customer_sentiment', '')}",
            ]
        )
    for feat in report.get("tested_features") or []:
        writer.writerow(["5_tested_features", feat, "tested", ""])
    for fs in report.get("feature_statistics") or []:
        writer.writerow(
            [
                "6_feature_statistics",
                fs.get("feature_name", ""),
                f"mean={fs.get('mean_rating')}, median={fs.get('median_rating')}, std={fs.get('standard_deviation')}, n={fs.get('sample_count')}",
                f"pos={fs.get('positive_percentage')}%, neg={fs.get('negative_percentage')}%, agreement={fs.get('inter_persona_agreement')}",
            ]
        )
    sent_info = report.get("sentiment_analysis") or {}
    writer.writerow(
        [
            "7_sentiment_analysis",
            "overall",
            f"mean_polarity={sent_info.get('mean_feature_polarity')}, adoption={sent_info.get('mean_adoption_score')}%",
            sent_info.get("feature_verdict", ""),
        ]
    )
    for iv in report.get("interview_findings") or []:
        writer.writerow(
            [
                "8_interview_findings",
                f"{iv.get('persona_id', '')} {iv.get('name', '')}".strip(),
                iv.get("sentiment", ""),
                f"Q: {iv.get('question', '')} | A: {iv.get('answer', '')}",
            ]
        )
    for ins in report.get("evidence_backed_insights") or []:
        writer.writerow(
            [
                "9_evidence_backed_insights",
                f"{ins.get('insight_id', '')}: {ins.get('title', '')}",
                f"{ins.get('validation_status', '')} (evidence={ins.get('evidence_count', 0)})",
                ins.get("llm_interpretation", ins.get("description", "")),
            ]
        )
    for contra in report.get("contradictory_findings") or []:
        writer.writerow(
            [
                "10_contradictory_findings",
                contra.get("feature", ""),
                f"opposing_count={len(contra.get('opposing_records', []))}",
                contra.get("note", ""),
            ]
        )
    for opp in report.get("opportunities") or []:
        writer.writerow(["11_opportunities", "opportunity", "recommended", opp])
    for lim in report.get("limitations") or []:
        writer.writerow(["12_limitations", "limitation", "caveat", lim])
    for rec in report.get("validation_recommendations") or []:
        writer.writerow(["13_validation_recommendations", "next_step", "action", rec])

    return buf.getvalue().encode("utf-8")


def generate_research_report_pdf(
    report: dict,
    preset: str = "Full Research Report",
    include_verbatim: bool = True,
    include_contradictions: bool = True,
    include_journey: bool = True,
    include_appendix: bool = True,
) -> bytes:
    """Render a multi-page styled vector PDF research report with embedded charts and plain-English insights."""
    sec = _preset_sections(
        preset,
        include_verbatim=include_verbatim,
        include_contradictions=include_contradictions,
        include_journey=include_journey,
        include_appendix=include_appendix,
    )
    return render_styled_research_pdf(report, sections=sec, preset=preset)
