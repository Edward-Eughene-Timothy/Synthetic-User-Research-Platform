import html
import json
import random
import re
import textwrap
import time
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st
from pydantic import ValidationError

from src.agents import StudyCancelledError, run_research_study
from src.analytics import (
    compare_segments,
    compute_persona_journey_friction,
    feature_rating_distribution_df,
    feature_statistics_dataframe,
    flatten_simulation_results,
    overall_customer_sentiment,
    search_interviews,
    summarize_feature_sentiment,
    summarize_feature_statistics,
    summarize_features,
)
from src.benchmark import (
    load_benchmark_history,
    run_fair_benchmark_suite,
    save_benchmark_suite,
)
from src.calibration import PSYCHOGRAPHIC_PRIORS
from src.config import get_settings
from src.experiment_manager import (
    delete_experiment,
    delete_study_template,
    extract_config_from_experiment,
    load_all_experiments,
    load_experiment_detail,
    load_study_templates,
    save_experiment,
    save_study_template,
    validate_study_config,
)
from src.interview_engine import generate_answer
from src.llm_router import LLMRouter
from src.memory_manager import (
    UserMemory,
    list_saved_personas_with_chats,
    list_study_ids_in_memory,
    load_persona_history_from_db,
)
from src.persona_generator import (
    compute_persona_attribute_similarity,
    delete_custom_persona,
    draft_persona_with_ai,
    load_custom_personas,
    preview_custom_persona,
    save_custom_persona,
)
from src.rag_store import (
    extract_text_from_upload,
    ingest_document_with_report,
    list_rag_documents,
)
from src.research_studio import (
    REPORT_PRESETS,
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
from src.security import (
    ALLOWED_SURVEY_EXTENSIONS,
    backup_database,
    install_secret_log_filter,
    purge_old_records,
    redact_secrets,
    restore_database,
    sanitize_user_text,
    validate_environment,
    validate_uploaded_file,
    verify_database_integrity,
)

install_secret_log_filter()

st.set_page_config(
    page_title="SLURP — Synthetic Live User Research Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXECUTION_STAGES = [
    ("Background Context", "Product brief & past studies"),
    ("Research Plan", "Study goals & discussion guide"),
    ("Participant Recruitment", "Target user panel (<=10)"),
    ("Feature Testing", "Ratings & attitudinal feedback"),
    ("User Interviews", "Interviews & user journey flow"),
    ("Synthesis & Takeaways", "Key insights & study archive"),
]

NAV_PAGES = [
    "Home",
    "Insights & Synthesis",
    "1-on-1 Interview",
    "Feedback & User Journey",
    "Research Reports",
    "Validation & Archive",
]

NAV_DISPLAY = {
    "Home": ":material/home:  Home",
    "Insights & Synthesis": ":material/lightbulb:  Insights & Synthesis",
    "1-on-1 Interview": ":material/forum:  1-on-1 Interview",
    "Feedback & User Journey": ":material/route:  Feedback & User Journey",
    "Research Reports": ":material/description:  Research Reports",
    "Validation & Archive": ":material/history:  Validation & Archive",
}

# Liquid Glass Theme + Syne Italic Brand Display + Crisp Inter UI Typography
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Syne:wght@700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at 12% 14%, rgba(0, 245, 212, 0.16) 0%, transparent 38%),
            radial-gradient(circle at 86% 18%, rgba(168, 85, 247, 0.18) 0%, transparent 40%),
            radial-gradient(circle at 55% 88%, rgba(3, 169, 244, 0.15) 0%, transparent 44%),
            linear-gradient(155deg, #040b18 0%, #0a192f 52%, #071326 100%);
        color: #f8fafc;
    }
    header[data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stSidebar"] {
        background: rgba(8, 19, 38, 0.62);
        backdrop-filter: blur(22px) saturate(165%);
        -webkit-backdrop-filter: blur(22px) saturate(165%);
        border-right: 1px solid rgba(255, 255, 255, 0.12);
        box-shadow: 6px 0 30px rgba(2, 10, 24, 0.45);
        min-width: 270px;
    }
    [data-testid="stSidebarContent"] {
        padding: 1.5rem 1.15rem 1.4rem 1.15rem;
    }
    .block-container {
        max-width: 1360px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .slurp-brand {
        font-family: 'Syne', sans-serif;
        font-style: italic;
        font-size: 2.55rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        line-height: 1.1;
        padding-right: 8px;
        display: inline-block;
        background: linear-gradient(135deg, #00f5d4 0%, #03a9f4 52%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .slurp-welcome-title {
        font-family: 'Syne', sans-serif;
        font-style: italic;
        font-size: 2.05rem;
        font-weight: 800;
        letter-spacing: 0.01em;
        line-height: 1.25;
        padding-right: 10px;
        display: inline-block;
        background: linear-gradient(135deg, #00f5d4 0%, #03a9f4 52%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }
    .slurp-pill {
        display: inline-block;
        font-family: 'Inter', sans-serif;
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #00f5d4;
        background: rgba(0, 245, 212, 0.08);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(0, 245, 212, 0.26);
        border-radius: 999px;
        padding: 4px 10px;
        margin-bottom: 0.8rem;
    }
    /* Liquid Glass Surfaces */
    .slurp-card,
    [data-testid="stMetric"],
    [data-testid="stExpander"],
    [data-testid="stForm"],
    [data-testid="stChatMessage"] {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.08) 0%, rgba(17, 34, 64, 0.48) 100%) !important;
        backdrop-filter: blur(18px) saturate(160%);
        -webkit-backdrop-filter: blur(18px) saturate(160%);
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        box-shadow: 0 8px 32px rgba(2, 12, 27, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.18);
        border-radius: 16px !important;
    }
    .slurp-card {
        padding: 16px 20px;
        margin-bottom: 0.95rem;
    }
    [data-testid="stMetric"] {
        padding: 14px 18px;
        border-left: 3px solid #00f5d4 !important;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }
    [data-testid="stForm"] {
        padding: 16px 18px;
    }
    /* Liquid Glass Execution Journey Grid */
    .journey-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
        margin: 8px 0 12px 0;
    }
    .journey-node {
        background: linear-gradient(135deg, rgba(255,255,255,0.06), rgba(17,34,64,0.52));
        border: 1px solid rgba(255,255,255,0.13);
        border-radius: 14px;
        padding: 12px 14px;
        backdrop-filter: blur(14px);
        transition: all 0.2s ease;
    }
    .journey-node.active {
        background: linear-gradient(135deg, rgba(3,169,244,0.34), rgba(0,245,212,0.22));
        border-color: #00f5d4;
        box-shadow: 0 0 18px rgba(0, 245, 212, 0.25);
    }
    .journey-node.done {
        background: linear-gradient(135deg, rgba(0,245,212,0.14), rgba(27,73,101,0.55));
        border-color: rgba(0, 245, 212, 0.55);
    }
    .journey-node.failed {
        background: linear-gradient(135deg, rgba(244,63,94,0.22), rgba(17,34,64,0.65));
        border-color: rgba(244, 63, 94, 0.72);
    }
    .journey-node.cancelled {
        background: linear-gradient(135deg, rgba(245,158,11,0.20), rgba(17,34,64,0.65));
        border-color: rgba(245, 158, 11, 0.72);
    }
    .journey-step-num {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #00f5d4;
        margin-bottom: 3px;
    }
    .journey-step-title {
        font-size: 0.94rem;
        font-weight: 600;
        color: #ffffff;
        line-height: 1.25;
    }
    .journey-step-sub {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: 3px;
    }
    /* Sidebar Nav Card Tabs (no radio dots/points; full-width clickable glass cards) */
    [data-testid="stSidebar"] .stButton {
        margin-bottom: 6px;
    }
    [data-testid="stSidebar"] .stButton > button {
        width: 100% !important;
        display: flex !important;
        justify-content: flex-start !important;
        align-items: center !important;
        text-align: left !important;
        background: rgba(255, 255, 255, 0.04) !important;
        border: 1px solid rgba(255, 255, 255, 0.10) !important;
        border-radius: 14px !important;
        padding: 0.78rem 1rem !important;
        min-height: 48px !important;
        color: #cbd5e1 !important;
        box-shadow: none !important;
        transition: all 0.2s ease !important;
    }
    [data-testid="stSidebar"] .stButton > button p {
        font-size: 0.95rem !important;
        font-weight: 500 !important;
        margin: 0 !important;
        text-align: left !important;
        letter-spacing: 0.01em;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(3, 169, 244, 0.14) !important;
        border-color: rgba(0, 245, 212, 0.45) !important;
        color: #ffffff !important;
        transform: translateX(3px);
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, rgba(0, 245, 212, 0.20), rgba(3, 169, 244, 0.26)) !important;
        border: 1px solid rgba(0, 245, 212, 0.70) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 18px rgba(0, 245, 212, 0.18) !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] p {
        font-weight: 600 !important;
        color: #ffffff !important;
    }
    .slurp-empty-hero {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.07) 0%, rgba(17, 34, 64, 0.52) 100%);
        backdrop-filter: blur(18px) saturate(160%);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 20px;
        padding: 44px 32px;
        text-align: center;
        margin-top: 2.5rem;
        box-shadow: 0 12px 36px rgba(2, 12, 27, 0.45);
    }
    /* Glass Inputs & Buttons */
    .stTextInput input, .stTextArea textarea, .stNumberInput input {
        background: rgba(10, 25, 47, 0.55) !important;
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        border-radius: 10px !important;
        color: #f8fafc !important;
    }
    .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
        background: linear-gradient(135deg, rgba(0, 245, 212, 0.26), rgba(3, 169, 244, 0.34)) !important;
        border: 1px solid rgba(0, 245, 212, 0.55) !important;
        backdrop-filter: blur(12px);
        color: #ffffff !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 20px rgba(3, 169, 244, 0.22);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_pipeline_html(
    active_idx: int | None = None,
    completed_all: bool = False,
    stage_telemetry: list[dict] | None = None,
) -> str:
    """Render a crisp 2-row Liquid Glass execution journey flow with authentic per-stage telemetry."""
    cards = []
    for idx, (title, sub) in enumerate(EXECUTION_STAGES):
        telem = stage_telemetry[idx] if stage_telemetry and idx < len(stage_telemetry) else None
        extra_meta = ""
        if telem is not None:
            status = telem.get("status", "pending")
            dur = telem.get("duration_sec", 0.0)
            cnt = telem.get("count_label", "")
            err = telem.get("error", "")
            if status == "completed":
                cls = "done"
                badge = f"Step {idx + 1} · Completed ({dur:.1f}s)"
            elif status == "running":
                cls = "active"
                badge = f"Step {idx + 1} · Running"
            elif status == "failed":
                cls = "failed"
                badge = f"Step {idx + 1} · Failed ({dur:.1f}s)"
            elif status == "cancelled":
                cls = "cancelled"
                badge = f"Step {idx + 1} · Cancelled ({dur:.1f}s)"
            else:
                cls = ""
                badge = f"Step {idx + 1} · Pending"
            meta_parts = [p for p in [cnt, err[:48]] if p]
            if meta_parts:
                extra_meta = f"<div class='journey-step-sub' style='color:#cbd5e1;'>{html.escape(' · '.join(meta_parts))}</div>"
        else:
            if completed_all or (active_idx is not None and idx < active_idx):
                cls = "done"
                badge = f"Step {idx + 1} · Completed"
            elif active_idx is not None and idx == active_idx:
                cls = "active"
                badge = f"Step {idx + 1} · Running"
            else:
                cls = ""
                badge = f"Step {idx + 1} · Pending"

        cards.append(
            f'<div class="journey-node {cls}">'
            f'<div class="journey-step-num">{badge}</div>'
            f'<div class="journey-step-title">{html.escape(title)}</div>'
            f'<div class="journey-step-sub">{html.escape(sub)}</div>'
            f"{extra_meta}"
            f"</div>"
        )
    return '<div class="journey-grid">' + "".join(cards) + "</div>"


def build_journey_dot(
    steps: list[str], persona_name: str, behavior: str, active_idx: int | None = None
) -> str:
    """Build a crisp 2-row wrapped Graphviz journey flowchart with transparent background."""
    short_behavior = behavior[:28] + "..." if len(behavior) > 28 else behavior
    lines = [
        "digraph Journey {",
        "  rankdir=TB;",
        '  bgcolor="transparent";',
        f'  label="Journey Flow: {persona_name} ({short_behavior})";',
        '  fontcolor="#ffffff";',
        "  fontsize=13;",
        "  nodesep=0.4;",
        "  ranksep=0.5;",
        '  node [shape=box, style="rounded,filled", fontname="Sans", fontsize=12, margin="0.22,0.16", width=2.0, height=0.72, fontcolor="#ffffff", penwidth=1.6];',
        '  edge [color="#00f5d4", penwidth=1.8, arrowsize=0.8];',
    ]

    for idx, step in enumerate(steps):
        if active_idx is not None and idx == active_idx:
            fill, border, font_c = "#03a9f4", "#ffffff", "#0a192f"
        elif active_idx is not None and idx < active_idx:
            fill, border, font_c = "#1b4965", "#00f5d4", "#ffffff"
        else:
            fill, border, font_c = "#112240", "#03a9f4", "#ffffff"

        clean_step = step.replace('"', "'").strip()
        if len(clean_step) > 42:
            clean_step = clean_step[:39].rstrip() + "..."
        wrapped = textwrap.fill(f"{idx + 1}. {clean_step}", width=18).replace("\n", "\\n")
        lines.append(
            f'  step_{idx} [label="{wrapped}", fillcolor="{fill}", color="{border}", fontcolor="{font_c}"];'
        )

    # Arrange into clean 3-node rows so boxes never shrink into flat slivers
    row_size = 3
    for start in range(0, len(steps), row_size):
        row_ids = [f"step_{i}" for i in range(start, min(start + row_size, len(steps)))]
        lines.append("  { rank=same; " + "; ".join(row_ids) + "; }")

    for idx in range(1, len(steps)):
        lines.append(f"  step_{idx - 1} -> step_{idx};")

    lines.append("}")
    return "\n".join(lines)


def style_plotly(fig):
    fig.update_layout(
        paper_bgcolor="rgba(10, 25, 47, 0.35)",
        plot_bgcolor="rgba(17, 34, 64, 0.45)",
        font={"color": "#ffffff", "family": "Inter, sans-serif"},
        xaxis={"gridcolor": "rgba(255,255,255,0.08)", "zerolinecolor": "rgba(255,255,255,0.12)"},
        yaxis={"gridcolor": "rgba(255,255,255,0.08)", "zerolinecolor": "rgba(255,255,255,0.12)"},
        margin={"t": 42, "b": 24, "l": 24, "r": 24},
    )
    return fig


def _parse_feature_list(raw: str) -> list[str]:
    parts = re.split(r"[,\n]+", raw)
    cleaned = [re.sub(r"^[\-\*\•\s]+", "", p).strip() for p in parts]
    return [c for c in cleaned if c]


def run_simulation(
    product_name: str,
    feature_list: list[str],
    question_list: list[str],
    num_users: int,
    custom_personas: list[dict] | None = None,
    journey_placeholder=None,
    segment_weights: dict[str, int | float] | None = None,
    rag_mode: str = "tfidf",
    random_seed: int | None = None,
):
    memory = UserMemory()
    router = LLMRouter()
    st.session_state["cancel_requested"] = False

    live_stages: list[dict] = [
        {"stage_idx": i, "status": "pending", "duration_sec": 0.0, "count_label": "", "error": ""}
        for i in range(len(EXECUTION_STAGES))
    ]
    st.session_state["stage_telemetry"] = live_stages

    progress_bar = st.progress(0, text="Starting SLURP execution journey...")
    stage_note_ph = st.empty()
    if journey_placeholder is not None:
        journey_placeholder.markdown(
            render_pipeline_html(stage_telemetry=live_stages),
            unsafe_allow_html=True,
        )

    def _on_stage_event(event: dict) -> None:
        idx = int(event.get("stage_idx", 0))
        if 0 <= idx < len(live_stages):
            live_stages[idx] = event
            st.session_state["stage_telemetry"] = list(live_stages)
        pct = min(int(((idx + 1) / len(EXECUTION_STAGES)) * 100), 100)
        label = event.get("label", "")
        status = event.get("status", "running")
        if status == "failed":
            stage_note_ph.error(f"**Stage {idx + 1} Failed:** {event.get('error', label)}")
        elif status == "cancelled":
            stage_note_ph.warning(f"**Stage {idx + 1} Cancelled:** {event.get('error', label)}")
        else:
            progress_bar.progress(pct, text=label)
            stage_note_ph.info(f"**Active Stage ({idx + 1}/{len(EXECUTION_STAGES)}):** {label}")
        if journey_placeholder is not None:
            journey_placeholder.markdown(
                render_pipeline_html(stage_telemetry=live_stages),
                unsafe_allow_html=True,
            )

    try:
        study = run_research_study(
            product_name=product_name,
            questions=question_list,
            features=feature_list,
            num_users=num_users,
            memory=memory,
            router=router,
            custom_personas=custom_personas,
            segment_weights=segment_weights,
            random_seed=random_seed,
            rag_mode=rag_mode,
            cancel_check=lambda: bool(st.session_state.get("cancel_requested", False)),
            stage_event_callback=_on_stage_event,
        )
    except (StudyCancelledError, RuntimeError, ValueError, ValidationError, httpx.HTTPError, OSError):
        progress_bar.empty()
        raise

    raw_results = study["results"]
    users_df, features_df, interviews_df = flatten_simulation_results(raw_results)
    feature_summary_df = summarize_features(features_df)
    feature_sentiment_df = summarize_feature_sentiment(features_df)
    heatmap_df = (
        features_df.pivot_table(
            index="behavior", columns="feature", values="rating", aggfunc="mean"
        ).round(2)
        if not features_df.empty
        else pd.DataFrame()
    )
    cust_sent = overall_customer_sentiment(features_df, interviews_df)

    top_feature = (
        f"{feature_summary_df.iloc[0]['feature']} ({feature_summary_df.iloc[0]['avg_rating']}/5)"
        if not feature_summary_df.empty
        else "N/A"
    )
    saved_exp = save_experiment(
        product=product_name,
        num_users=len(users_df),
        top_result=(
            f"Top feature: {top_feature} | Sentiment: {cust_sent['label']} "
            f"({cust_sent['mean_polarity']:+.2f}) | Avg adoption: {users_df['adoption_score'].mean():.1f}%"
        ),
        question=" | ".join(question_list),
        features=feature_list,
        payload={
            "insights": study["insights"],
            "execution_meta": study["execution_meta"],
            "feature_statistics": study.get("feature_statistics", []),
            "disagreements": study.get("disagreements", {}),
            "segment_comparison": study.get("segment_comparison", []),
            "diversity_report": study.get("diversity_report", {}),
            "similar_responses": study.get("similar_responses", []),
            "results": raw_results,
        },
        provenance=study.get("provenance"),
    )

    progress_bar.empty()
    stage_note_ph.empty()

    st.session_state["users_df"] = users_df
    st.session_state["features_df"] = features_df
    st.session_state["interviews_df"] = interviews_df
    st.session_state["feature_summary_df"] = feature_summary_df
    st.session_state["feature_sentiment_df"] = feature_sentiment_df
    st.session_state["heatmap_df"] = heatmap_df
    st.session_state["customer_sentiment"] = cust_sent
    st.session_state["insights"] = study["insights"]
    st.session_state["execution_meta"] = study["execution_meta"]
    st.session_state["feature_statistics"] = study.get("feature_statistics", [])
    st.session_state["disagreements"] = study.get("disagreements", {})
    st.session_state["segment_comparison"] = study.get("segment_comparison", [])
    st.session_state["diversity_report"] = study.get("diversity_report", {})
    st.session_state["similar_responses"] = study.get("similar_responses", [])
    st.session_state["provenance"] = study.get("provenance", {})
    st.session_state["active_study_id"] = study.get("study_id")
    st.session_state["rag_hits"] = study.get("rag_hits", [])
    st.session_state["stage_telemetry"] = study.get("stage_telemetry", live_stages)
    st.session_state["user_memory"] = memory
    st.session_state["memory_log"] = memory.show_memory()
    st.session_state["last_experiment"] = saved_exp
    st.session_state["product_name"] = product_name
    st.session_state["study_features_list"] = feature_list
    st.session_state["study_questions_list"] = question_list
    st.session_state["raw_persona_profiles"] = [item["user"] for item in raw_results if "user" in item]
    st.session_state["persona_chats"] = {}
    st.session_state["chat_probe_log"] = []
    st.session_state["router"] = router


def _handle_chat_turn(
    persona_row: dict,
    prompt_text: str,
    study_id: str | None = None,
    include_cross_study: bool = False,
):
    persona_name = persona_row["name"]
    chats = st.session_state.setdefault("persona_chats", {})
    chats.setdefault(persona_name, []).append({"role": "user", "content": prompt_text})

    memory_obj: UserMemory = st.session_state.get("user_memory") or UserMemory()
    st.session_state["user_memory"] = memory_obj
    router_obj: LLMRouter = st.session_state.get("router") or LLMRouter()

    reply_obj = generate_answer(
        question=prompt_text,
        persona=persona_row,
        product_name=st.session_state.get("product_name") or "Target Product",
        memory=memory_obj,
        router=router_obj,
        chat_history=chats[persona_name],
        kind="chat",
        study_id=study_id,
        include_cross_study=include_cross_study,
    )
    model_tag = reply_obj.get("model", "llm")
    prov_tag = reply_obj.get("provider", "live")
    ins = memory_obj.inspect_persona_memory(
        persona_name=persona_name,
        current_query=prompt_text,
        study_id=study_id,
        include_cross_study=include_cross_study,
        persona_id=persona_row.get("persona_id"),
    )
    recalled_ids = [r.get("memory_id", "") for r in ins.get("recalled_turns", [])]
    mem_src_note = (
        f" · Recalled: {', '.join(recalled_ids)}" if recalled_ids else " · Context: Recent window"
    )
    reply_text = (
        f"{reply_obj['answer']}  \n"
        f"*(Sentiment: {reply_obj['sentiment']} · Adoption: {reply_obj['adoption_score']}% "
        f"· via `{model_tag}`{mem_src_note})*"
    )
    chats[persona_name].append({"role": "assistant", "content": reply_text})
    st.session_state.setdefault("chat_probe_log", []).append(
        {
            "persona": persona_name,
            "persona_id": persona_row.get("persona_id", ""),
            "question": prompt_text,
            "answer": reply_obj["answer"],
            "sentiment": reply_obj["sentiment"],
            "adoption_score": reply_obj["adoption_score"],
            "provider": prov_tag,
            "model": model_tag,
            "study_scope": "Cross-Study" if include_cross_study else (study_id or "All"),
            "recalled_memory_ids": ", ".join(recalled_ids) if recalled_ids else "None",
        }
    )
    st.session_state["memory_log"] = memory_obj.show_memory()


def _render_persona_maker(product_ctx: str):
    st.caption(
        "Craft custom synthetic users with full demographic & psychographic traits, preview & check similarity before saving, or draft one with AI."
    )

    ai_col1, ai_col2 = st.columns([3.5, 1])
    with ai_col1:
        ai_brief = st.text_input(
            "Quick AI Persona Draft (Optional)",
            value="",
            placeholder="e.g., 21-year-old B.Tech student in Chennai obsessed with Notion and tight on budget",
        )
    with ai_col2:
        st.markdown("<div style='padding-top:28px;'></div>", unsafe_allow_html=True)
        draft_btn = st.button("Draft with AI", width="stretch")

    if draft_btn and ai_brief.strip():
        try:
            with st.spinner("Drafting custom persona via LLM..."):
                drafted = draft_persona_with_ai(ai_brief.strip(), product_name=product_ctx or "Product")
                draft_dict = drafted.model_dump()
                draft_dict["source_label"] = "ai_generated"
                st.session_state["maker_draft"] = draft_dict
                st.success(f"Drafted AI persona **{drafted.name}** — preview or save below.")
        except (RuntimeError, ValueError, ValidationError, httpx.HTTPError, OSError) as exc:
            st.error(f"AI draft failed: {exc}")

    draft = st.session_state.get("maker_draft", {})
    draft_psych = draft.get("psychology", {})
    draft_source = draft.get("source_label", "manual")
    st.caption(f"Current Form Source: `{'AI-Generated Draft' if draft_source == 'ai_generated' else 'Manual Entry'}`")

    with st.form("persona_maker_form"):
        m1, m2, m3 = st.columns(3)
        with m1:
            pm_name = st.text_input("Name", value=draft.get("name", ""), placeholder="e.g., Kavya Nair")
            pm_age = st.number_input("Age", min_value=16, max_value=90, value=int(draft.get("age", 24)))
            pm_city = st.text_input("City", value=draft.get("city", ""), placeholder="e.g., Bengaluru")
            pm_occ = st.text_input("Occupation", value=draft.get("occupation", ""), placeholder="e.g., Product Designer")
        with m2:
            pm_income = st.text_input("Income Bracket", value=draft.get("income_bracket", ""), placeholder="e.g., ₹60k – ₹1L/mo")
            budget_opts = ["Low", "Medium", "High"]
            pm_budget = st.selectbox(
                "Budget Tier",
                options=budget_opts,
                index=budget_opts.index(draft.get("budget", "Medium")) if draft.get("budget") in budget_opts else 1,
            )
            pm_behavior = st.text_input("Behavioral Segment (2-4 words)", value=draft.get("behavior", ""), placeholder="e.g., Price conscious")
            pm_device = st.text_input("Primary Device", value=draft.get("device", ""), placeholder="e.g., Android + Laptop")
        with m3:
            pm_pain = st.text_input("Primary Pain Point", value=draft.get("primary_pain_point", ""), placeholder="e.g., Too many paid subscriptions")
            pm_interest = st.text_input("Interest / Domain", value=draft.get("interest", ""), placeholder="e.g., Productivity")
            trait_opts = ["Low", "Medium", "High"]
            pm_risk = st.selectbox("Risk Taking", options=trait_opts, index=trait_opts.index(draft_psych.get("risk_taking", "Medium")))
            pm_price = st.selectbox("Price Sensitivity", options=trait_opts, index=trait_opts.index(draft_psych.get("price_sensitivity", "Medium")))

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            pm_loyalty = st.selectbox("Brand Loyalty", options=trait_opts, index=trait_opts.index(draft_psych.get("brand_loyalty", "Medium")))
        with p_col2:
            pm_tech = st.selectbox("Technology Adoption", options=trait_opts, index=trait_opts.index(draft_psych.get("technology_adoption", "Medium")))

        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            preview_persona_btn = st.form_submit_button("Preview Persona", width="stretch")
        with btn_c2:
            save_persona_btn = st.form_submit_button("Save Custom Persona", type="primary", width="stretch")

    refreshed_custom = load_custom_personas()

    def _assemble_candidate() -> PersonaProfile | None:
        if not pm_name.strip() or not pm_occ.strip() or not pm_behavior.strip() or not pm_pain.strip():
            st.warning("Please fill in **Name**, **Occupation**, **Behavioral Segment**, and **Primary Pain Point**.")
            return None
        return PersonaProfile(
            persona_id=draft.get("persona_id") or f"C-{random.randint(100, 999)}",
            name=pm_name.strip(),
            age=int(pm_age),
            city=pm_city.strip() or "Bengaluru",
            occupation=pm_occ.strip(),
            income_bracket=pm_income.strip() or "Not specified",
            budget=pm_budget,
            behavior=pm_behavior.strip(),
            device=pm_device.strip() or "Mobile + Laptop",
            primary_pain_point=pm_pain.strip(),
            interest=pm_interest.strip() or "Productivity",
            psychology=PsychologyProfile(
                risk_taking=pm_risk,
                price_sensitivity=pm_price,
                brand_loyalty=pm_loyalty,
                technology_adoption=pm_tech,
            ),
        )

    if preview_persona_btn:
        cand = _assemble_candidate()
        if cand is not None:
            cand_dict = cand.model_dump()
            cand_dict["source_label"] = draft_source
            prev = preview_custom_persona(cand_dict, existing_personas=refreshed_custom)
            st.markdown(
                f'<div class="slurp-card">'
                f'<strong>Preview ({prev["persona"]["source_label"]}): {cand.name} (`{cand.persona_id}`)</strong><br>'
                f'{cand.age} yrs · {cand.city} · {cand.occupation} · Budget: {cand.budget}<br>'
                f'Segment: <span style="color:#00f5d4;">{cand.behavior}</span> · Pain Point: {cand.primary_pain_point}'
                f"</div>",
                unsafe_allow_html=True,
            )
            for warn in prev["consistency_warnings"]:
                st.warning(f"Consistency: {warn}")
            if prev["exact_duplicates"]:
                names = ", ".join(d["existing_name"] for d in prev["exact_duplicates"])
                st.error(f"Exact structured duplicate of saved persona: {names}")
            elif prev["similarity_warnings"]:
                sim_desc = ", ".join(
                    f"{w['existing_name']} ({w['similarity']:.0%})" for w in prev["similarity_warnings"]
                )
                st.warning(f"High similarity to existing saved persona(s): {sim_desc}")
            else:
                st.success("Persona validated: distinct profile with no consistency warnings.")

    if save_persona_btn:
        new_persona = _assemble_candidate()
        if new_persona is not None:
            save_custom_persona(new_persona, source_label=draft_source)
            st.session_state.pop("maker_draft", None)
            st.success(f"Saved custom persona **{new_persona.name}** (`{new_persona.persona_id}`).")
            st.rerun()

    if refreshed_custom:
        st.markdown("**Saved Custom Personas**")
        saved_df = pd.DataFrame(refreshed_custom)
        if "source_label" not in saved_df.columns:
            saved_df["source_label"] = "manual"
        saved_df["source_label"] = saved_df["source_label"].fillna("manual")
        st.dataframe(
            saved_df[
                ["persona_id", "name", "source_label", "age", "city", "occupation", "budget", "behavior", "primary_pain_point"]
            ],
            width="stretch",
            hide_index=True,
        )

        if len(refreshed_custom) >= 2:
            with st.expander("Compare Saved Custom Personas"):
                cmp_names = st.multiselect(
                    "Select 2 or more custom personas to compare:",
                    options=[p["name"] for p in refreshed_custom],
                    default=[p["name"] for p in refreshed_custom[:2]],
                    key="custom_persona_cmp",
                )
                sel_objs = [p for p in refreshed_custom if p["name"] in cmp_names]
                if len(sel_objs) >= 2:
                    cmp_rows = []
                    for obj in sel_objs:
                        psych = obj.get("psychology", {})
                        cmp_rows.append(
                            {
                                "persona_id": obj.get("persona_id"),
                                "name": obj.get("name"),
                                "source": obj.get("source_label", "manual"),
                                "age": obj.get("age"),
                                "city": obj.get("city"),
                                "budget": obj.get("budget"),
                                "behavior": obj.get("behavior"),
                                "price_sensitivity": psych.get("price_sensitivity"),
                                "tech_adoption": psych.get("technology_adoption"),
                                "pain_point": obj.get("primary_pain_point"),
                            }
                        )
                    st.dataframe(pd.DataFrame(cmp_rows), width="stretch", hide_index=True)
                    sim_val = compute_persona_attribute_similarity(sel_objs[0], sel_objs[1])
                    st.caption(
                        f"Structured Attribute Similarity ({sel_objs[0]['name']} vs {sel_objs[1]['name']}): **{sim_val:.0%}**"
                    )

        del_id = st.selectbox(
            "Remove Custom Persona:",
            options=[p["persona_id"] for p in refreshed_custom],
            format_func=lambda pid: next(
                (f"{p['name']} ({pid})" for p in refreshed_custom if p["persona_id"] == pid), pid
            ),
        )
        if st.button("Delete Selected Custom Persona"):
            delete_custom_persona(del_id)
            st.rerun()


# --- SIDEBAR: BRAND + NAVIGATION TABS + ENGINE STATUS ---
saved_custom_personas = load_custom_personas()

if "active_page" not in st.session_state or st.session_state["active_page"] not in NAV_PAGES:
    st.session_state["active_page"] = NAV_PAGES[0]

with st.sidebar:
    st.markdown('<div class="slurp-brand">SLURP</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="slurp-pill">Synthetic Live User Research Platform</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    current_page = st.session_state["active_page"]
    for page in NAV_PAGES:
        is_current = page == current_page
        if st.button(
            NAV_DISPLAY.get(page, page),
            key=f"nav_card_{page}",
            type="primary" if is_current else "secondary",
            width="stretch",
        ):
            st.session_state["active_page"] = page
            st.rerun()

    active_page = st.session_state["active_page"]

    st.markdown("<div style='height: 14vh; min-height: 52px;'></div>", unsafe_allow_html=True)
    status_snap = LLMRouter().provider_status()
    st.markdown(
        f"""
        <div class="slurp-card" style="padding: 14px 16px; margin-bottom: 0;">
            <div style="font-size: 0.70rem; letter-spacing: 0.08em; text-transform: uppercase; color: #00f5d4; margin-bottom: 6px;">
                Active Engine
            </div>
            <div style="font-size: 0.86rem; font-weight: 600; color: #ffffff; margin-bottom: 6px;">
                {html.escape(status_snap['mode'])}
            </div>
            <div style="font-size: 0.78rem; color: #94a3b8; line-height: 1.5;">
                Gemini: <code style="color:#e2e8f0;">{html.escape(status_snap['gemini'])}</code><br>
                Groq: <code style="color:#e2e8f0;">{html.escape(status_snap['groq'])}</code> ·
                Ollama: <code style="color:#e2e8f0;">{html.escape(status_snap['ollama'])}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- KPI STRIP WHEN STUDY RESULTS ARE LOADED ---
if "users_df" in st.session_state:
    users_df = st.session_state["users_df"]
    features_df = st.session_state["features_df"]
    interviews_df = st.session_state["interviews_df"]
    feature_sentiment_df = st.session_state["feature_sentiment_df"]
    heatmap_df = st.session_state["heatmap_df"]
    cust_sent = st.session_state["customer_sentiment"]
    insights = st.session_state["insights"]
    exec_meta = st.session_state["execution_meta"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Product", st.session_state["product_name"])
    k2.metric(
        "Participants",
        f"{len(users_df)} Users",
        exec_meta.get("orchestration_mode", ""),
        delta_color="off",
    )
    k3.metric(
        "Overall Reaction",
        cust_sent["label"],
        f"Score {cust_sent['mean_polarity']:+.2f} · {cust_sent['positive_pct']}% Positive",
        delta_color="off",
    )
    k4.metric("Likely Adoption", f"{users_df['adoption_score'].mean():.1f}%")

# --- PAGE ROUTING FROM SIDEBAR TABS ---
if active_page == "Home":
    pending_cfg = st.session_state.pop("pending_home_config", None)
    if isinstance(pending_cfg, dict):
        st.session_state["study_product_name"] = pending_cfg.get("product_name", "")
        st.session_state["study_num_users"] = int(pending_cfg.get("panel_size", 5))
        st.session_state["study_features"] = "\n".join(pending_cfg.get("features", []))
        st.session_state["study_questions"] = "\n".join(pending_cfg.get("questions", []))
        if pending_cfg.get("rag_mode") in ("tfidf", "hybrid_lsa"):
            st.session_state["study_rag_mode"] = pending_cfg["rag_mode"]
        if pending_cfg.get("segment_weights"):
            st.session_state["adv_use_weights"] = True
            for seg_info in PSYCHOGRAPHIC_PRIORS:
                seg_name = seg_info["segment"]
                st.session_state[f"seg_w_{seg_name}"] = float(
                    pending_cfg["segment_weights"].get(seg_name, 1.0)
                )

    if "users_df" not in st.session_state:
        st.markdown(
            """
            <div class="slurp-card" style="padding: 18px 24px; margin-top: 2px;">
                <div class="slurp-welcome-title">Welcome to SLURP</div>
                <p style="color: #00f5d4; font-size: 0.82rem; font-weight: 600; letter-spacing: 0.07em; text-transform: uppercase; margin: 2px 0 0 0;">
                    Synthetic Live User Research Platform
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    home_left, home_right = st.columns([1.08, 1.0], gap="large")

    with home_left:
        st.subheader("Study Setup")
        top_r1, top_r2 = st.columns([1.45, 1.0], gap="medium")
        with top_r1:
            product_name = st.text_input(
                "Product Name",
                placeholder="e.g., AI Tutor",
                key="study_product_name",
            )
        with top_r2:
            num_users = st.slider(
                "Panel Size (Max 10)",
                min_value=1,
                max_value=10,
                value=5,
                key="study_num_users",
            )

        features_input = st.text_area(
            "Features to Test",
            placeholder="Comma or bullet lines, e.g.\n- pay as you go pricing\n- one on one interaction",
            height=96,
            key="study_features",
        )
        questions_input = st.text_area(
            "Research Questions (one per line)",
            placeholder="Enter one research question per line...",
            height=110,
            key="study_questions",
        )

        ctx_c1, ctx_c2 = st.columns([1.05, 1.0], gap="medium")
        with ctx_c1:
            if saved_custom_personas:
                custom_names = [p["name"] for p in saved_custom_personas]
                selected_custom_names = st.multiselect(
                    "Include Custom Users:",
                    options=custom_names,
                    key="study_custom_personas",
                )
                selected_custom_objs = [
                    p for p in saved_custom_personas if p["name"] in selected_custom_names
                ]
            else:
                st.multiselect(
                    "Include Custom Users:",
                    options=[],
                    placeholder="Create custom users below first",
                    key="study_custom_personas_empty",
                )
                selected_custom_objs = []
        with ctx_c2:
            rag_file = st.file_uploader(
                "Product Brief / Background Doc (Optional)",
                type=["txt", "md", "csv", "pdf"],
                key="study_rag_file",
            )

        if rag_file is not None:
            try:
                raw_bytes = rag_file.getvalue()
                safe_name = sanitize_user_text(rag_file.name, max_len=160)
                extracted = extract_text_from_upload(safe_name, raw_bytes)
                rag_rep = ingest_document_with_report(safe_name, extracted)
                st.caption(
                    f"Indexed `{safe_name}` (`{rag_rep['doc_id']}`, {rag_rep['chunk_count']} chunks)"
                )
                if rag_rep.get("duplicate_detected"):
                    st.warning(
                        f"Duplicate content detected: matches existing document `{rag_rep['duplicate_of']}`."
                    )
                if rag_rep.get("injection_flags"):
                    st.warning(
                        "Untrusted instruction-like phrasing detected in uploaded brief "
                        f"({', '.join(rag_rep['injection_flags'])}): neutralized during RAG retrieval."
                    )
            except (ValueError, OSError) as exc:
                st.error(f"Uploaded file rejected: {redact_secrets(str(exc))}")

        parsed_features = _parse_feature_list(features_input)
        parsed_questions = [
            re.sub(r"^[\-\*\•\s]+", "", q).strip()
            for q in questions_input.splitlines()
            if q.strip()
        ]
        run_btn = st.button("Run User Research", type="primary", width="stretch")

    with home_right:
        wf_h1, wf_h2 = st.columns([2.2, 1.0])
        with wf_h1:
            st.subheader("Research Workflow")
        with wf_h2:
            if st.button("Stop Run", width="stretch", key="cancel_study_btn"):
                st.session_state["cancel_requested"] = True
                st.warning("Stop requested; active sequential step will halt safely.")

        journey_ph = st.empty()
        stored_telemetry = st.session_state.get("stage_telemetry")
        if stored_telemetry:
            st.caption("Latest 6-stage pipeline execution telemetry:")
            journey_ph.markdown(
                render_pipeline_html(stage_telemetry=stored_telemetry),
                unsafe_allow_html=True,
            )
        elif "users_df" in st.session_state:
            st.caption("Latest study completed all 6 stages:")
            journey_ph.markdown(render_pipeline_html(completed_all=True), unsafe_allow_html=True)
        else:
            st.caption("Live progress across all 6 research stages:")
            journey_ph.markdown(render_pipeline_html(active_idx=None), unsafe_allow_html=True)

        if "users_df" in st.session_state:
            st.markdown(
                f'<div class="slurp-card">'
                f'<strong>Latest Run Summary ({html.escape(str(st.session_state["product_name"]))}):</strong> '
                f'{html.escape(str(insights.get("executive_summary", "")))}'
                f"</div>",
                unsafe_allow_html=True,
            )

        selected_weights: dict[str, float] | None = None
        rag_docs_indexed = list_rag_documents()

        with st.expander("Study Options, Target Segments & Templates", expanded=False):
            adv_use_weights = st.checkbox(
                "Customize Target Participant Mix (Screener Weights)",
                key="adv_use_weights",
            )
            if adv_use_weights:
                w_cols = st.columns(2)
                raw_w: dict[str, float] = {}
                for idx_s, prior in enumerate(PSYCHOGRAPHIC_PRIORS):
                    seg_label = prior["segment"]
                    with w_cols[idx_s % 2]:
                        raw_w[seg_label] = st.number_input(
                            f"Weight: {seg_label}",
                            min_value=0.0,
                            max_value=10.0,
                            value=1.0,
                            step=0.5,
                            key=f"seg_w_{seg_label}",
                        )
                selected_weights = raw_w

            rag_mode_choice = st.selectbox(
                "Background Matching Mode:",
                options=["tfidf", "hybrid_lsa"],
                format_func=lambda m: (
                    "Keyword Match (Fast)" if m == "tfidf" else "Topic Similarity (Contextual)"
                ),
                key="study_rag_mode",
            )
            seed_val = st.number_input(
                "Repeatability Seed (0 = auto)",
                min_value=0,
                max_value=999999,
                value=0,
                key="study_random_seed",
            )
            random_seed_opt = int(seed_val) if seed_val > 0 else None

            st.markdown("---")
            st.markdown("**Study Templates & Reload Past Setup**")
            tpl_col1, tpl_col2 = st.columns([2.1, 1])
            with tpl_col1:
                tpl_name_in = st.text_input(
                    "Save Setup as Template:",
                    placeholder="e.g., AI Tutor Student Pricing v1",
                    key="tpl_save_name",
                )
            with tpl_col2:
                st.markdown("<div style='padding-top:28px;'></div>", unsafe_allow_html=True)
                save_tpl_btn = st.button("Save Template", width="stretch")

            if save_tpl_btn:
                try:
                    save_study_template(
                        name=tpl_name_in,
                        product_name=product_name,
                        panel_size=num_users,
                        features=parsed_features,
                        questions=parsed_questions,
                        custom_persona_ids=[p["persona_id"] for p in selected_custom_objs],
                        segment_weights=selected_weights,
                        rag_mode=rag_mode_choice,
                    )
                    st.success(f"Saved template **{tpl_name_in.strip()}**.")
                    st.rerun()
                except ValueError as exc:
                    st.warning(str(exc))

            saved_templates = load_study_templates()
            if saved_templates:
                t_sel = st.selectbox(
                    "Load Saved Template:",
                    options=[t["template_id"] for t in saved_templates],
                    format_func=lambda tid: next(
                        (f"{t['name']} ({t['product_name']}, n={t['panel_size']})" for t in saved_templates if t["template_id"] == tid),
                        tid,
                    ),
                    key="tpl_load_select",
                )
                tb1, tb2 = st.columns(2)
                with tb1:
                    if st.button("Load Selected Template", width="stretch"):
                        chosen = next(t for t in saved_templates if t["template_id"] == t_sel)
                        st.session_state["pending_home_config"] = chosen
                        st.rerun()
                with tb2:
                    if st.button("Delete Selected Template", width="stretch"):
                        delete_study_template(t_sel)
                        st.rerun()

            past_exps = load_all_experiments()[:15]
            if past_exps:
                dup_id = st.selectbox(
                    "Reload Setup from Saved Run:",
                    options=[e["experiment_id"] for e in past_exps],
                    format_func=lambda eid: next(
                        (f"{e['product']} · {e['experiment_id']} (n={e['number_of_users']})" for e in past_exps if e["experiment_id"] == eid),
                        eid,
                    ),
                    key="dup_exp_select",
                )
                if st.button("Load Config from Saved Run", width="stretch"):
                    detail = load_experiment_detail(dup_id)
                    if detail:
                        st.session_state["pending_home_config"] = extract_config_from_experiment(detail)
                        st.rerun()

        val_report = validate_study_config(
            product_name=product_name,
            features=parsed_features,
            questions=parsed_questions,
            panel_size=num_users,
            custom_personas=selected_custom_objs,
            segment_weights=selected_weights,
            rag_doc_count=len(rag_docs_indexed),
        )

        # Always-visible Study Readiness Card directly under Workflow to balance columns cleanly
        readiness_badge = (
            "<span style='color:#00f5d4; font-weight:600;'>Ready to Run</span>"
            if val_report["valid"]
            else "<span style='color:#f59e0b; font-weight:600;'>Needs Study Inputs</span>"
        )
        st.markdown(
            f"""
            <div class="slurp-card" style="padding: 14px 18px; margin-top: 6px;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <strong style="color:#ffffff;">Study Readiness & Config Summary</strong>
                    {readiness_badge}
                </div>
                <div style="font-size:0.86rem; color:#cbd5e1; line-height:1.6;">
                    <strong>Product:</strong> {html.escape(product_name.strip() or 'Not set')} ·
                    <strong>Users:</strong> {num_users} ·
                    <strong>Custom:</strong> {len(selected_custom_objs)}<br>
                    <strong>Features:</strong> {len(parsed_features)} ·
                    <strong>Questions:</strong> {len(parsed_questions)} ·
                    <strong>Briefs Indexed:</strong> {len(rag_docs_indexed)} ({html.escape(rag_mode_choice)})
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for err in val_report["errors"]:
            st.caption(f"• {err}")
        for warn in val_report["warnings"]:
            st.caption(f"• {warn}")

    if run_btn:
        if not val_report["valid"]:
            for err in val_report["errors"]:
                st.warning(err)
        else:
            try:
                run_simulation(
                    product_name.strip(),
                    parsed_features,
                    parsed_questions,
                    num_users,
                    custom_personas=selected_custom_objs,
                    journey_placeholder=journey_ph,
                    segment_weights=selected_weights,
                    rag_mode=rag_mode_choice,
                    random_seed=random_seed_opt,
                )
                st.success("Research study completed! Explore the results via the sidebar tabs.")
                st.rerun()
            except StudyCancelledError as exc:
                st.warning(f"Study stopped cooperatively: {exc}")
            except (RuntimeError, ValueError, ValidationError, httpx.HTTPError, OSError) as exc:
                st.error(f"Research run failed: {exc}")

    st.divider()
    with st.expander("Participant Builder — Create, Preview & Compare Custom Users", expanded=False):
        _render_persona_maker(product_name)

elif active_page == "Insights & Synthesis":
    if "users_df" not in st.session_state:
        _, mid_col, _ = st.columns([0.8, 2.2, 0.8])
        with mid_col:
            st.markdown(
                """
                <div class="slurp-empty-hero">
                    <div class="slurp-welcome-title" style="font-size:1.55rem;">No Research Findings Yet</div>
                    <p style="color:#cbd5e1; margin-top:10px; line-height:1.55;">
                        Start a study from <strong>Home</strong> to inspect key themes,
                        evidence-backed takeaways, and full participant interview transcripts.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            f'<div class="slurp-card">'
            f'<strong>Research Summary:</strong> {insights.get("executive_summary", "")}<br>'
            f'<strong>Feature Takeaway:</strong> {insights.get("feature_sentiment_verdict", "")}'
            f"</div>",
            unsafe_allow_html=True,
        )
        if insights.get("synthetic_disclaimer"):
            st.caption(insights["synthetic_disclaimer"])

        evidence_insights = insights.get("evidence_insights", [])
        if evidence_insights:
            with st.expander("Key Insights & Supporting Participant Quotes", expanded=True):
                if insights.get("rejected_fabricated_citations"):
                    st.warning(
                        f"Rejected unverified citations: {', '.join(insights['rejected_fabricated_citations'])}"
                    )
                for ev_ins in evidence_insights:
                    st.markdown(
                        f"**{ev_ins.get('insight_id', '')}: {ev_ins.get('title', '')}** "
                        f"(`{ev_ins.get('validation_status', 'grounded')}` · "
                        f"Ratings: {ev_ins.get('quantitative_evidence_count', 0)}, "
                        f"Quotes: {ev_ins.get('qualitative_evidence_count', 0)})"
                    )
                    st.write(ev_ins.get("llm_interpretation", ev_ins.get("description", "")))
                    if ev_ins.get("confidence_note"):
                        st.caption(ev_ins["confidence_note"])
                    for idx_r, ref in enumerate(ev_ins.get("supporting_evidence", [])):
                        label = ref.get("feature_name") or ref.get("question") or ref.get("source_type")
                        st.markdown(
                            f"- `{ref.get('evidence_id')}` **{ref.get('persona_id')} ({ref.get('persona_name')})** "
                            f"[{label} | {ref.get('sentiment')}]: \"{ref.get('verbatim_quote')}\""
                        )
                        p_target = ref.get("persona_name")
                        if (
                            p_target
                            and p_target in users_df["name"].values
                            and st.button(
                                f"Inspect {p_target}'s Full Interview",
                                key=f"jump_{ev_ins.get('insight_id')}_{idx_r}_{ref.get('evidence_id')}",
                            )
                        ):
                            st.session_state["research_persona_select"] = p_target
                            st.rerun()
                    if ev_ins.get("contradictory_evidence"):
                        st.markdown("*Opposing / Contradictory Responses:*")
                        for cref in ev_ins["contradictory_evidence"]:
                            st.markdown(
                                f"- `{cref.get('evidence_id')}` **{cref.get('persona_id')} ({cref.get('persona_name')})** "
                                f"[{cref.get('sentiment')}]: \"{cref.get('verbatim_quote')}\""
                            )

        div_report = st.session_state.get("diversity_report") or {}
        if div_report:
            with st.expander("Participant Panel Balance & Diversity"):
                st.caption(
                    f"Participants: {div_report.get('panel_size', 0)} · "
                    f"User segments: {div_report.get('unique_segments', 0)} · "
                    f"Trait variety score: {div_report.get('psychographic_diversity_score', 0)}"
                )
                if div_report.get("exact_duplicate_pairs"):
                    st.warning(f"Exact duplicates detected: {len(div_report['exact_duplicate_pairs'])}")
                if div_report.get("high_similarity_pairs"):
                    st.warning(f"High-similarity participant pairs: {len(div_report['high_similarity_pairs'])}")
                for warn in div_report.get("consistency_warnings", []):
                    st.caption(f"Warning: {warn}")
                for lim in div_report.get("diversity_limitations", []):
                    st.caption(f"Limitation: {lim}")

        seg_comp_df = compare_segments(features_df, users_df)
        if not seg_comp_df.empty:
            with st.expander("Findings by User Segment"):
                st.dataframe(seg_comp_df, width="stretch", hide_index=True)

        if len(users_df) >= 2:
            with st.expander("Compare Participants Side-by-Side"):
                cmp_panel_names = st.multiselect(
                    "Select Personas to Compare:",
                    options=users_df["name"].tolist(),
                    default=users_df["name"].tolist()[:2],
                    key="insights_persona_cmp",
                )
                if len(cmp_panel_names) >= 2:
                    comp_bundle = build_persona_comparison(
                        users_df, cmp_panel_names, features_df, interviews_df
                    )
                    st.markdown("**Demographics, Psychographics, Pain Points & Friction**")
                    st.dataframe(pd.DataFrame(comp_bundle["profile_table"]), width="stretch", hide_index=True)
                    if comp_bundle["feature_matrix"]:
                        st.markdown("**Feature Rating Comparison Matrix**")
                        st.dataframe(pd.DataFrame(comp_bundle["feature_matrix"]), width="stretch", hide_index=True)
                    for p_det in comp_bundle["personas"]:
                        st.markdown(f"**{p_det['name']} — Objections & Verbatim Quotes:**")
                        for ob in p_det.get("objections", []):
                            st.markdown(f"- Objection on *{ob['feature']}* ({ob['rating']}/5): \"{ob['feedback']}\"")
                        for iv in p_det.get("interviews", [])[:2]:
                            st.markdown(f"- Q: *{iv['question']}* -> \"{iv['answer']}\"")

        report_payload = build_report_payload_from_study(
            product_name=st.session_state.get("product_name", "Product"),
            questions=st.session_state.get("study_questions_list", []),
            features=st.session_state.get("study_features_list", []),
            users_df=users_df,
            features_df=features_df,
            interviews_df=interviews_df,
            insights=insights,
            provenance=st.session_state.get("provenance"),
            diversity_report=div_report,
        )
        with st.expander("Download Research Report (PDF & CSV)"):
            rep_c1, rep_c2 = st.columns(2)
            slug = str(st.session_state.get("product_name", "slurp")).lower().replace(" ", "_")
            with rep_c1:
                st.download_button(
                    "Download Full Report (PDF)",
                    data=generate_research_report_pdf(report_payload),
                    file_name=f"slurp_{slug}_research_report.pdf",
                    mime="application/pdf",
                    width="stretch",
                )
            with rep_c2:
                st.download_button(
                    "Download Full Report (CSV)",
                    data=generate_research_report_csv(report_payload),
                    file_name=f"slurp_{slug}_research_report.csv",
                    mime="text/csv",
                    width="stretch",
                )

        with st.expander("Study Scope & Research Limitations"):
            st.markdown(
                f"- {insights.get('synthetic_disclaimer', 'Synthetic personas do not represent real-world empirical sampling.')}  \n"
                f"- Sample panel size: **n = {len(users_df)}** (treat percentages and averages strictly as exploratory signals).  \n"
                + "\n".join(
                    f"- {lim}" for lim in (div_report.get("diversity_limitations") or [])
                )
            )

        i_left, i_right = st.columns([1, 1.75], gap="large")
        with i_left:
            t1, t2 = st.columns(2)
            with t1:
                st.markdown("**Key Themes**")
                for theme in insights.get("key_themes", []):
                    st.markdown(f"- {theme}")
            with t2:
                st.markdown("**Opportunities**")
                for opp in insights.get("top_opportunities", []):
                    st.markdown(f"- {opp}")

            sent_counts = users_df["customer_sentiment"].value_counts().reset_index()
            sent_counts.columns = ["sentiment", "count"]
            fig_sent = px.pie(
                sent_counts,
                names="sentiment",
                values="count",
                hole=0.5,
                color="sentiment",
                color_discrete_map={
                    "Positive": "#00f5d4",
                    "Neutral": "#03a9f4",
                    "Negative / Skeptical": "#1b4965",
                },
                title="Customer Sentiment Split",
            )
            st.plotly_chart(style_plotly(fig_sent), width="stretch", key="sentiment_pie")

        with i_right:
            selected_name = st.selectbox(
                "Inspect Persona Interview:",
                options=users_df["name"].tolist(),
                key="research_persona_select",
            )
            person = users_df[users_df["name"] == selected_name].iloc[0]
            p_transcript = interviews_df[interviews_df["name"] == selected_name]

            st.markdown(
                f'<div class="slurp-card" style="padding: 10px 14px; font-size: 0.92rem; color: #cbd5e1;">'
                f'<strong style="color:#ffffff;">{person["name"]}</strong> · {person["age"]} yrs · '
                f'{person["occupation"]} ({person["city"]}) · Budget: <strong>{person["budget"]}</strong> · '
                f'<span style="color:#00f5d4;">{person["behavior"]}</span> · '
                f'Adoption: <strong style="color:#ffffff;">{person["adoption_score"]}%</strong>'
                f"</div>",
                unsafe_allow_html=True,
            )
            for _, row in p_transcript.iterrows():
                st.markdown(f"**{row['turn']}: {row['question']}**")
                st.write(f"> {row['answer']} *(Sentiment: {row['sentiment']})*")

            q_filter = st.text_input("Filter all transcripts:", placeholder="price, onboarding, student...")
            st.dataframe(
                search_interviews(interviews_df, q_filter),
                width="stretch",
                hide_index=True,
                height=240,
            )

elif active_page == "1-on-1 Interview":
    active_personas: list[dict] = []
    if "users_df" in st.session_state:
        active_personas = st.session_state["users_df"].to_dict(orient="records")
    for cp in saved_custom_personas:
        if cp["name"] not in {p["name"] for p in active_personas}:
            active_personas.append(cp)

    saved_chat_names = list_saved_personas_with_chats()

    if not active_personas and not saved_chat_names:
        _, empty_mid, _ = st.columns([0.8, 2.2, 0.8])
        with empty_mid:
            st.markdown(
                """
                <div class="slurp-empty-hero">
                    <div class="slurp-welcome-title" style="font-size:1.75rem;">1-on-1 User Interview Studio</div>
                    <p style="color:#cbd5e1; margin-top:10px; line-height:1.55;">
                        Run a research study or create a custom user on <strong>Home</strong> to launch a
                        focused follow-up interview with full persistent memory.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        _, stage_mid, _ = st.columns([0.08, 3.2, 0.08])
        with stage_mid:
            st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
            persona_map = {p["name"]: p for p in active_personas}
            all_chat_options = list(dict.fromkeys(list(persona_map.keys()) + saved_chat_names))

            hdr_c1, hdr_c2 = st.columns([1.25, 1.1], gap="medium")
            with hdr_c1:
                chat_persona_name = st.selectbox(
                    "Participant to Interview:",
                    options=all_chat_options,
                    key="chat_persona_selector",
                )
            with hdr_c2:
                active_study = st.session_state.get("active_study_id")
                known_studies = list_study_ids_in_memory()
                scope_options = ["All Studies (Cross-Study Recall)"]
                if active_study and active_study not in known_studies:
                    known_studies = [active_study, *known_studies]
                scope_options.extend(known_studies)
                default_scope_idx = 1 if active_study and active_study in scope_options else 0
                selected_scope = st.selectbox(
                    "Interview Context Scope:",
                    options=scope_options,
                    format_func=lambda s: "Include All Past Studies" if s == "All Studies (Cross-Study Recall)" else s,
                    index=default_scope_idx,
                    key="chat_study_scope",
                )
            include_cross = selected_scope == "All Studies (Cross-Study Recall)"
            scoped_study_id = None if include_cross else selected_scope

            c_person = persona_map.get(
                chat_persona_name,
                {
                    "persona_id": "HIST",
                    "name": chat_persona_name,
                    "age": 28,
                    "city": "Unknown",
                    "occupation": "Previous Research Participant",
                    "income_bracket": "N/A",
                    "budget": "Medium",
                    "behavior": "Returning participant",
                    "device": "Mobile",
                    "primary_pain_point": "Previous session feedback",
                    "interest": "Product",
                    "customer_sentiment": "Neutral",
                    "mean_polarity": 0.0,
                },
            )
            st.markdown(
                f'<div class="slurp-card" style="padding: 13px 18px; margin-bottom: 1rem;">'
                f'<div style="display:flex; flex-wrap:wrap; justify-content:space-between; gap:8px; align-items:center;">'
                f'<span style="font-size:1.02rem; font-weight:600; color:#ffffff;">{html.escape(str(c_person["name"]))}</span>'
                f'<span style="color:#00f5d4; font-size:0.86rem;">{html.escape(str(c_person.get("behavior", "")))} · Budget: {html.escape(str(c_person.get("budget", "")))}</span>'
                f'</div>'
                f'<div style="font-size:0.86rem; color:#cbd5e1; margin-top:4px;">'
                f'{html.escape(str(c_person.get("occupation", "")))} ({c_person.get("age", "")} yrs) · '
                f'<strong>Key Pain Point:</strong> {html.escape(str(c_person.get("primary_pain_point", "")))}'
                f'</div></div>',
                unsafe_allow_html=True,
            )

            chat_main, chat_tools = st.columns([2.4, 0.95], gap="large")

            with chat_main:
                chats = st.session_state.setdefault("persona_chats", {})
                if chat_persona_name not in chats or not chats[chat_persona_name]:
                    seeded = []
                    if "interviews_df" in st.session_state:
                        initial_turns = st.session_state["interviews_df"][
                            st.session_state["interviews_df"]["name"] == chat_persona_name
                        ]
                        for _, row in initial_turns.iterrows():
                            seeded.append({"role": "user", "content": row["question"]})
                            seeded.append(
                                {
                                    "role": "assistant",
                                    "content": f"{row['answer']}  \n*(Sentiment: {row['sentiment']} · Adoption: {row['adoption_score']}%)*",
                                }
                            )
                    if not seeded:
                        for t in load_persona_history_from_db(chat_persona_name):
                            seeded.append({"role": "user", "content": t["clean_question"]})
                            seeded.append(
                                {
                                    "role": "assistant",
                                    "content": f"{t['answer']}  \n*(Previous {t['kind']} · Sentiment: {t['sentiment']})*",
                                }
                            )
                    chats[chat_persona_name] = seeded

                chat_box = st.container(height=420)
                with chat_box:
                    if not chats[chat_persona_name]:
                        st.caption("No prior messages yet — ask your first interview question below.")
                    for msg in chats[chat_persona_name]:
                        with st.chat_message(msg["role"]):
                            st.markdown(msg["content"])

                if "insights" in st.session_state:
                    probes = st.session_state["insights"].get("probe_followups", [])[:3]
                    if probes:
                        st.caption("Suggested Follow-Up Questions:")
                        p_cols = st.columns(len(probes))
                        for idx_p, probe_q in enumerate(probes):
                            with p_cols[idx_p]:
                                if st.button(probe_q, key=f"probe_btn_{idx_p}", width="stretch"):
                                    try:
                                        with st.spinner(f"{chat_persona_name} is replying..."):
                                            _handle_chat_turn(
                                                c_person,
                                                probe_q,
                                                study_id=scoped_study_id,
                                                include_cross_study=include_cross,
                                            )
                                        st.rerun()
                                    except (RuntimeError, ValueError, ValidationError, httpx.HTTPError, OSError) as exc:
                                        st.error(f"Chat failed: {redact_secrets(str(exc))}")

                with st.form(key=f"chat_form_{chat_persona_name}", clear_on_submit=True):
                    in_col, send_col = st.columns([4.5, 1])
                    with in_col:
                        user_prompt = st.text_input(
                            "Message",
                            placeholder=f"Ask {chat_persona_name} a follow-up (remembers previous chats & feature ratings)...",
                            label_visibility="collapsed",
                        )
                    with send_col:
                        submitted = st.form_submit_button("Send", type="primary", width="stretch")

                if submitted and user_prompt.strip():
                    try:
                        with st.spinner(f"{chat_persona_name} is thinking..."):
                            _handle_chat_turn(
                                c_person,
                                user_prompt.strip(),
                                study_id=scoped_study_id,
                                include_cross_study=include_cross,
                            )
                        st.rerun()
                    except (RuntimeError, ValueError, ValidationError, httpx.HTTPError, OSError) as exc:
                        st.error(f"Chat reply failed: {redact_secrets(str(exc))}")

            with chat_tools:
                st.markdown("**Session Controls**")
                if st.button("Reload Previous Chat from DB", width="stretch"):
                    db_turns = load_persona_history_from_db(
                        chat_persona_name,
                        study_id=scoped_study_id,
                    )
                    rehydrated = []
                    for t in db_turns:
                        rehydrated.append({"role": "user", "content": t["clean_question"]})
                        rehydrated.append(
                            {
                                "role": "assistant",
                                "content": f"{t['answer']}  \n*(Saved {t['kind']} · Sentiment: {t['sentiment']})*",
                            }
                        )
                    st.session_state.setdefault("persona_chats", {})[chat_persona_name] = rehydrated
                    st.rerun()

                if st.button("Reset Conversation View (Keep DB History)", width="stretch"):
                    st.session_state.setdefault("persona_chats", {})[chat_persona_name] = []
                    st.rerun()

                active_chat_msgs = st.session_state.get("persona_chats", {}).get(chat_persona_name, [])
                if active_chat_msgs:
                    md_lines = [f"# SLURP Interview Transcript — {chat_persona_name}", ""]
                    for m in active_chat_msgs:
                        who = "Researcher" if m["role"] == "user" else chat_persona_name
                        md_lines.append(f"**{who}:** {m['content']}\n")
                    st.download_button(
                        "Export Chat (Markdown)",
                        data="\n".join(md_lines).encode("utf-8"),
                        file_name=f"slurp_interview_{chat_persona_name.lower().replace(' ', '_')}.md",
                        mime="text/markdown",
                        width="stretch",
                    )
                    st.download_button(
                        "Export Chat (JSON)",
                        data=json.dumps(active_chat_msgs, indent=2).encode("utf-8"),
                        file_name=f"slurp_interview_{chat_persona_name.lower().replace(' ', '_')}.json",
                        mime="application/json",
                        width="stretch",
                    )

            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            active_mem_obj: UserMemory = st.session_state.get("user_memory") or UserMemory()
            with st.expander("Recalled Context & Prior Quotes"):
                last_user_q = next(
                    (m["content"] for m in reversed(chats.get(chat_persona_name, [])) if m["role"] == "user"),
                    "",
                )
                mem_ins = active_mem_obj.inspect_persona_memory(
                    persona_name=chat_persona_name,
                    current_query=last_user_q,
                    study_id=scoped_study_id,
                    include_cross_study=include_cross,
                    persona_id=c_person.get("persona_id"),
                )
                st.caption(
                    f"Study Scope: `{mem_ins.get('study_id') or 'All Studies'}` · "
                    f"Cross-study recall: `{mem_ins.get('include_cross_study')}` · "
                    f"Saved turns: {mem_ins.get('total_turns', 0)}"
                )
                if mem_ins.get("rolling_summary"):
                    st.markdown("**Earlier Session Summary:**")
                    st.text(mem_ins["rolling_summary"])
                if mem_ins.get("recalled_turns"):
                    st.markdown("**Relevant Earlier Quotes:**")
                    for rt in mem_ins["recalled_turns"]:
                        st.markdown(
                            f"- `{rt.get('memory_id')}` (study `{rt.get('source_study_id') or 'legacy'}`, "
                            f"relevance `{rt.get('retrieval_score', 0.0)}`): {rt.get('answer')}"
                        )

            probe_log = st.session_state.get("chat_probe_log", [])
            if probe_log:
                with st.expander("Compare Follow-Up Responses"):
                    st.dataframe(pd.DataFrame(probe_log), width="stretch", hide_index=True)

            with st.expander("Past Interviews Repository"):
                if saved_chat_names:
                    arch_person = st.selectbox(
                        "Browse Saved Conversation:",
                        options=saved_chat_names,
                        key="archive_persona_select",
                    )
                    arch_rows = load_persona_history_from_db(arch_person)
                    if arch_rows:
                        arch_df = pd.DataFrame(arch_rows)[
                            ["memory_id", "source_study_id", "created_at", "kind", "clean_question", "answer", "sentiment"]
                        ]
                        st.dataframe(arch_df, width="stretch", hide_index=True)
                else:
                    st.caption("No saved conversations in SQLite yet.")

elif active_page == "Feedback & User Journey":
    if "users_df" not in st.session_state:
        _, mid_col, _ = st.columns([0.8, 2.2, 0.8])
        with mid_col:
            st.markdown(
                """
                <div class="slurp-empty-hero">
                    <div class="slurp-welcome-title" style="font-size:1.55rem;">Feature Feedback & User Journey</div>
                    <p style="color:#cbd5e1; margin-top:10px; line-height:1.55;">
                        Start a research study from <strong>Home</strong> to explore feature ratings,
                        segment comparisons, interactive user journeys, and concept A/B checks.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        f_col1, f_col2 = st.columns(2, gap="large")
        with f_col1:
            st.subheader("Overall Reaction by Feature")
            if not feature_sentiment_df.empty:
                fig_pol = px.bar(
                    feature_sentiment_df,
                    x="feature",
                    y="avg_polarity",
                    color="customer_sentiment",
                    color_discrete_map={
                        "Positive": "#00f5d4",
                        "Neutral": "#03a9f4",
                        "Negative / Skeptical": "#1b4965",
                    },
                    range_y=[-1.0, 1.0],
                    text="avg_polarity",
                )
                fig_pol.update_traces(textfont_color="#ffffff", textposition="outside")
                st.plotly_chart(style_plotly(fig_pol), width="stretch", key="feature_sent_bar")

        with f_col2:
            st.subheader("Feature Rating by Segment")
            if not heatmap_df.empty:
                display_heat = heatmap_df.copy()
                display_heat.index = [
                    (str(idx)[:22] + "...") if len(str(idx)) > 25 else str(idx)
                    for idx in display_heat.index
                ]
                fig_heat = px.imshow(
                    display_heat,
                    text_auto=".2f",
                    aspect="auto",
                    color_continuous_scale=[
                        [0.0, "#0a192f"],
                        [0.4, "#1b4965"],
                        [0.7, "#0288d1"],
                        [1.0, "#00f5d4"],
                    ],
                    zmin=1.0,
                    zmax=5.0,
                )
                fig_heat.update_traces(textfont={"color": "#ffffff", "size": 13})
                fig_heat = style_plotly(fig_heat)
                fig_heat.update_layout(
                    margin={"l": 120, "r": 20, "t": 28, "b": 70},
                    xaxis_tickangle=-20,
                )
                st.plotly_chart(fig_heat, width="stretch", key="segment_heatmap")

        if not feature_sentiment_df.empty:
            st.dataframe(feature_sentiment_df, width="stretch", hide_index=True)

        stats_table = feature_statistics_dataframe(features_df)
        dist_df = feature_rating_distribution_df(features_df)
        if not stats_table.empty:
            d_col1, d_col2 = st.columns(2, gap="large")
            with d_col1:
                if not dist_df.empty:
                    st.subheader("Rating Distribution (1–5)")
                    fig_dist = px.bar(
                        dist_df,
                        x="feature",
                        y="count",
                        color="rating_score",
                        barmode="stack",
                        color_discrete_sequence=["#1b4965", "#27647b", "#03a9f4", "#38bdf8", "#00f5d4"],
                    )
                    st.plotly_chart(style_plotly(fig_dist), width="stretch", key="rating_dist_bar")

            with d_col2:
                st.subheader("Reaction Mix (%) by Feature")
                pct_melt = stats_table.melt(
                    id_vars=["feature"],
                    value_vars=["pos_pct", "neu_pct", "neg_pct"],
                    var_name="bucket",
                    value_name="percentage",
                )
                pct_melt["bucket"] = pct_melt["bucket"].map(
                    {"pos_pct": "Positive %", "neu_pct": "Neutral %", "neg_pct": "Negative %"}
                )
                fig_pct = px.bar(
                    pct_melt,
                    x="feature",
                    y="percentage",
                    color="bucket",
                    barmode="stack",
                    color_discrete_map={
                        "Positive %": "#00f5d4",
                        "Neutral %": "#03a9f4",
                        "Negative %": "#1b4965",
                    },
                    range_y=[0, 100],
                )
                st.plotly_chart(style_plotly(fig_pct), width="stretch", key="sent_split_pct_bar")

            with st.expander("Detailed Score Breakdown & Conflicting Feedback"):
                st.dataframe(stats_table, width="stretch", hide_index=True)
                stat_objs = summarize_feature_statistics(features_df)
                for s_obj in stat_objs:
                    if s_obj.opposing_sentiment_records:
                        st.markdown(f"**Conflicting Reactions — {s_obj.feature_name}:**")
                        for op in s_obj.opposing_sentiment_records:
                            st.markdown(
                                f"- **{op['persona_id']} ({op['persona_name']})** "
                                f"[{op['rating']}/5 · {op['sentiment']}]: \"{op['feedback']}\""
                            )

        st.divider()
        j1, j2 = st.columns([2.2, 1])
        with j1:
            journey_persona = st.selectbox(
                "Select Participant Journey:",
                options=users_df["name"].tolist(),
                key="journey_persona_select",
            )
        selected_row = users_df[users_df["name"] == journey_persona].iloc[0]
        with j2:
            st.markdown("<div style='padding-top:26px;'></div>", unsafe_allow_html=True)
            sim_flow_btn = st.button("Animate Journey Flow", type="primary", width="stretch")

        journey_steps = [s.strip() for s in selected_row["journey"].split("->")]
        status_ph = st.empty()
        chart_ph = st.empty()

        if sim_flow_btn:
            for idx, step_name in enumerate(journey_steps):
                status_ph.info(f"Step {idx + 1}/{len(journey_steps)}: **{step_name}**")
                chart_ph.graphviz_chart(
                    build_journey_dot(journey_steps, selected_row["name"], selected_row["behavior"], active_idx=idx),
                    width="stretch",
                )
                time.sleep(0.3)
            status_ph.success(f"Completed journey for **{selected_row['name']}**")
        else:
            chart_ph.graphviz_chart(
                build_journey_dot(journey_steps, selected_row["name"], selected_row["behavior"]),
                width="stretch",
            )

        st.caption(" **Journey Steps:** " + "  →  ".join(f"**{i + 1}.** {s}" for i, s in enumerate(journey_steps)))

        friction = compute_persona_journey_friction(
            users_df, features_df, interviews_df, journey_persona
        )
        if friction:
            with st.expander(
                f"Friction & Drop-off Signals — {journey_persona} ({friction['friction_count']} signal(s))"
            ):
                st.caption(
                    f"Segment: `{friction['behavior']}` · Primary Pain Point: `{friction['primary_pain_point']}` · "
                    f"Adoption: **{friction['adoption_score']}%**"
                )
                if friction["friction_features"]:
                    st.markdown("**Low-Rated / Negative Feature Friction:**")
                    for ff in friction["friction_features"]:
                        st.markdown(
                            f"- **{ff['feature']}** ({ff['rating']}/5 · {ff['sentiment']}): \"{ff['feedback']}\""
                        )
                if friction["skeptical_quotes"]:
                    st.markdown("**Skeptical Interview Friction Signals:**")
                    for sq in friction["skeptical_quotes"]:
                        st.markdown(f"- *{sq['question']}* -> \"{sq['answer']}\"")
                if not friction["friction_features"] and not friction["skeptical_quotes"]:
                    st.info("No feature ratings <= 3 or skeptical interview turns recorded for this persona.")

        with st.expander("Concept A/B Comparison (What-If)"):
            st.caption(
                "Simulate alternative propositions/pricing models using the same panel personas. "
                "Outputs reflect simulated scenarios, not causal proof or real market demand."
            )
            wc1, wc2 = st.columns(2)
            with wc1:
                sc_a_name = st.text_input("Scenario A Name", value="₹499/month Plan", key="whatif_a_name")
                sc_a_feats = st.text_input("Scenario A Features", value="₹499/month unlimited access", key="whatif_a_feats")
            with wc2:
                sc_b_name = st.text_input("Scenario B Name", value="Pay-as-you-go Plan", key="whatif_b_name")
                sc_b_feats = st.text_input("Scenario B Features", value="₹99 per-module pay-as-you-go", key="whatif_b_feats")
            sc_c_feats = st.text_input(
                "Optional Scenario C Features (leave blank to compare A vs B)",
                value="",
                key="whatif_c_feats",
            )
            if st.button("Run What-if Simulation", key="run_whatif_btn"):
                panel_profiles = st.session_state.get("raw_persona_profiles") or users_df.to_dict(orient="records")
                scenarios_req = [
                    {"name": sc_a_name, "features": _parse_feature_list(sc_a_feats)},
                    {"name": sc_b_name, "features": _parse_feature_list(sc_b_feats)},
                ]
                if sc_c_feats.strip():
                    scenarios_req.append({"name": "Scenario C", "features": _parse_feature_list(sc_c_feats)})
                try:
                    with st.spinner("Simulating alternative propositions across shared personas..."):
                        whatif_out = run_what_if_simulation(
                            product_name=st.session_state.get("product_name", "Product"),
                            scenarios=scenarios_req,
                            shared_personas=panel_profiles[:3],
                            questions=st.session_state.get("study_questions_list") or ["Which option fits best?"],
                            router=st.session_state.get("router") or LLMRouter(),
                        )
                    st.session_state["last_whatif_result"] = whatif_out
                except (RuntimeError, ValueError, ValidationError, httpx.HTTPError, OSError) as exc:
                    st.error(f"What-if simulation failed: {exc}")

            last_wi = st.session_state.get("last_whatif_result")
            if last_wi:
                st.caption(last_wi["disclaimer"])
                wi_df = pd.DataFrame(
                    [
                        {
                            "scenario": sc["scenario_name"],
                            "mean_rating": sc["mean_rating"],
                            "rating_delta_vs_A": sc["rating_delta_vs_base"],
                            "mean_polarity": sc["mean_polarity"],
                            "polarity_delta_vs_A": sc["polarity_delta_vs_base"],
                            "mean_adoption": sc["mean_adoption"],
                            "objections": len(sc["objections"]),
                            "insight": sc["insights_summary"],
                        }
                        for sc in last_wi["scenarios"]
                    ]
                )
                st.dataframe(wi_df, width="stretch", hide_index=True)

elif active_page == "Research Reports":
    st.subheader("Research Report Studio")
    st.caption(
        "Generate executive briefings, PM & design readouts, and grounded stakeholder reports "
        "formatted after Synthetic Users and modern UX research standards."
    )

    archived_exps = load_all_experiments()
    has_active_study = "users_df" in st.session_state

    if not has_active_study and not archived_exps:
        _, mid_col, _ = st.columns([0.8, 2.2, 0.8])
        with mid_col:
            st.markdown(
                """
                <div class="slurp-empty-hero">
                    <div class="slurp-welcome-title" style="font-size:1.55rem;">No Study Data Available for Reports</div>
                    <p style="color:#cbd5e1; margin-top:10px; line-height:1.55;">
                        Run a synthetic user study from <strong>Home</strong> first, and SLURP will assemble an
                        evidence-backed executive report with ranked insights, feature scorecards, and verbatim quotes.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        source_options: list[str] = []
        if has_active_study:
            active_prod = st.session_state.get("product_name", "Active Study")
            source_options.append(f"Current Active Study — {active_prod}")
        exp_map_rep = {
            f"{e.get('experiment_id')} · {e.get('product')} ({e.get('timestamp', '')[:10]})": e.get("experiment_id")
            for e in archived_exps
        }
        source_options.extend(exp_map_rep.keys())

        with st.container(border=True):
            st.markdown("**1. Report Configuration & Audience Format**")
            rc1, rc2, rc3 = st.columns([1.4, 1.1, 1.1])
            with rc1:
                selected_source = st.selectbox(
                    "Study Data Source:",
                    options=source_options,
                    key="rep_source_select",
                )
            with rc2:
                report_preset = st.selectbox(
                    "Report Format / Audience:",
                    options=list(REPORT_PRESETS),
                    index=0,
                    key="rep_preset_select",
                )
            with rc3:
                report_author = st.text_input(
                    "Prepared By / Team:",
                    value="Product Research Team",
                    key="rep_author_input",
                )

            rc_sub1, rc_sub2 = st.columns([1.6, 2.0])
            with rc_sub1:
                report_subtitle = st.text_input(
                    "Report Subtitle (Optional):",
                    value="",
                    placeholder="e.g., Pricing Tier & Onboarding Friction Readout",
                    key="rep_subtitle_input",
                )
            with rc_sub2:
                tg1, tg2 = st.columns(2)
                with tg1:
                    inc_quotes = st.checkbox(
                        "Verbatim Quotes [SYNTHETIC]",
                        value=True,
                        key="rep_inc_quotes",
                    )
                    inc_contras = st.checkbox(
                        "Contradictory Signals",
                        value=True,
                        key="rep_inc_contras",
                    )
                with tg2:
                    inc_journey = st.checkbox(
                        "User Journey & Friction",
                        value=True,
                        key="rep_inc_journey",
                    )
                    inc_appendix = st.checkbox(
                        "Methodology & Provenance",
                        value=True,
                        key="rep_inc_appendix",
                    )

        report_payload = None
        if selected_source.startswith("Current Active Study") and has_active_study:
            report_payload = build_report_payload_from_study(
                product_name=st.session_state.get("product_name", "Product"),
                questions=st.session_state.get("study_questions_list", []),
                features=st.session_state.get("study_features_list", []),
                users_df=users_df,
                features_df=features_df,
                interviews_df=interviews_df,
                insights=insights,
                provenance=st.session_state.get("provenance"),
                diversity_report=st.session_state.get("diversity_report"),
                study_id=st.session_state.get("active_study_id"),
                rag_hits=st.session_state.get("rag_hits"),
                segment_comparison=st.session_state.get("segment_comparison"),
                author_name=report_author,
                report_subtitle=report_subtitle,
            )
        elif selected_source in exp_map_rep:
            chosen_detail = load_experiment_detail(exp_map_rep[selected_source])
            if chosen_detail:
                report_payload = build_report_payload_from_experiment(
                    chosen_detail,
                    author_name=report_author,
                    report_subtitle=report_subtitle,
                )

        if report_payload is None:
            st.warning("Could not load details for the selected study.")
        else:
            rep_meta = report_payload.get("report_metadata") or {}
            rep_kpis = report_payload.get("kpis") or {}
            rep_sent = report_payload.get("sentiment_analysis") or {}
            rep_slug = re.sub(
                r"[^a-z0-9_]+",
                "_",
                str(report_payload.get("product_name", "slurp")).lower(),
            ).strip("_") or "slurp"

            st.info(rep_meta.get("synthetic_disclosure", ""))

            rk1, rk2, rk3, rk4, rk5 = st.columns(5)
            rk1.metric("Panel Size", f"n = {rep_kpis.get('panel_size', 0)}")
            rk2.metric(
                "Mean Feature Rating",
                f"{rep_kpis.get('overall_mean_rating', 'N/A')} / 5"
                if rep_kpis.get("overall_mean_rating") is not None
                else "N/A",
            )
            rk3.metric(
                "Likely Adoption",
                f"{rep_sent.get('mean_adoption_score')}%"
                if rep_sent.get("mean_adoption_score") is not None
                else "N/A",
            )
            rk4.metric("Grounded Insights", str(rep_kpis.get("grounded_insight_count", 0)))
            rk5.metric("Contradictions", str(rep_kpis.get("contradiction_count", 0)))

            md_text = generate_research_report_markdown(
                report_payload,
                preset=report_preset,
                include_verbatim=inc_quotes,
                include_contradictions=inc_contras,
                include_journey=inc_journey,
                include_appendix=inc_appendix,
            )
            html_bytes = generate_research_report_html(
                report_payload,
                preset=report_preset,
                include_verbatim=inc_quotes,
                include_contradictions=inc_contras,
                include_journey=inc_journey,
                include_appendix=inc_appendix,
            )
            pdf_bytes = generate_research_report_pdf(
                report_payload,
                preset=report_preset,
                include_verbatim=inc_quotes,
                include_contradictions=inc_contras,
                include_journey=inc_journey,
                include_appendix=inc_appendix,
            )
            csv_bytes = generate_research_report_csv(report_payload)
            json_bytes = generate_research_report_json(report_payload)

            with st.container(border=True):
                st.markdown("**2. Export & Share Formats**")
                d1, d2, d3, d4, d5 = st.columns(5)
                with d1:
                    st.download_button(
                        "PDF Report",
                        data=pdf_bytes,
                        file_name=f"slurp_{rep_slug}_report.pdf",
                        mime="application/pdf",
                        type="primary",
                        width="stretch",
                        key="rep_dl_pdf",
                    )
                with d2:
                    st.download_button(
                        "HTML Deck/Brief",
                        data=html_bytes,
                        file_name=f"slurp_{rep_slug}_report.html",
                        mime="text/html",
                        width="stretch",
                        key="rep_dl_html",
                    )
                with d3:
                    st.download_button(
                        "Markdown (.md)",
                        data=md_text.encode("utf-8"),
                        file_name=f"slurp_{rep_slug}_report.md",
                        mime="text/markdown",
                        width="stretch",
                        key="rep_dl_md",
                    )
                with d4:
                    st.download_button(
                        "Data Table (CSV)",
                        data=csv_bytes,
                        file_name=f"slurp_{rep_slug}_report.csv",
                        mime="text/csv",
                        width="stretch",
                        key="rep_dl_csv",
                    )
                with d5:
                    st.download_button(
                        "Structured JSON",
                        data=json_bytes,
                        file_name=f"slurp_{rep_slug}_report.json",
                        mime="application/json",
                        width="stretch",
                        key="rep_dl_json",
                    )

            st.markdown("### Interactive Report Preview")
            st.markdown(
                f"""
                <div class="slurp-card">
                    <div style="font-size:0.75rem; color:#00f5d4; letter-spacing:0.06em; text-transform:uppercase;">
                        {html.escape(report_preset)} · Study {html.escape(str(rep_meta.get('study_id', 'active')))}
                    </div>
                    <h3 style="margin:6px 0 4px; color:#ffffff;">
                        {html.escape(str(report_payload.get('product_name', 'Product')))} — Synthetic User Research Report
                    </h3>
                    <div style="font-size:0.86rem; color:#cbd5e1; margin-bottom:8px;">
                        {html.escape(str(rep_meta.get('report_subtitle', '')))}
                    </div>
                    <div style="font-size:0.80rem; color:#94a3b8;">
                        <strong>Author:</strong> {html.escape(str(rep_meta.get('author_name', '')))} ·
                        <strong>Grounding:</strong> {html.escape(str(rep_meta.get('grounding_mode', '')))} ·
                        <strong>Generated:</strong> {html.escape(str(rep_meta.get('generated_at', '')))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("1. Executive Summary (BLUF) & Ranked Key Insights", expanded=True):
                st.markdown(f"**Executive Summary:** {report_payload.get('executive_summary', '')}")
                st.markdown(f"**Feature Verdict:** {rep_sent.get('feature_verdict', '')}")
                st.markdown(f"**Research Questions:** {report_payload.get('research_objective', '')}")

                ranked_list = report_payload.get("ranked_insights") or []
                if ranked_list:
                    st.markdown("---")
                    st.markdown("**Ranked Key Findings (Reach & Priority)**")
                    for ins in ranked_list:
                        st.markdown(
                            f"**#{ins.get('rank', 1)}: {ins.get('title', '')}** "
                            f"(`{ins.get('priority_tag', '')}` · Reach: **{ins.get('reach_count', 0)}/{rep_kpis.get('panel_size', 0)} ({ins.get('reach_pct', 0)}%)** · "
                            f"Category: `{ins.get('category', 'general')}`)"
                        )
                        st.write(ins.get("llm_interpretation") or ins.get("description", ""))
                        if inc_quotes:
                            for ev in ins.get("supporting_evidence") or []:
                                st.markdown(
                                    f"> *\"{ev.get('verbatim_quote', '')}\"* — **{ev.get('persona_id', '')} {ev.get('persona_name', '')}** "
                                    f"(`{ev.get('sentiment', '')}` · `[SYNTHETIC TRANSCRIPT]`)"
                                )
                        if ins.get("recommended_action"):
                            st.caption(f"Recommended Action: {ins['recommended_action']}")

            if report_preset != "Executive Brief (BLUF)":
                with st.expander("2. Synthetic Personas Profiled & Feature Evaluation Scorecard"):
                    if report_payload.get("panel_composition"):
                        st.markdown("**Synthetic Panel Roster**")
                        st.dataframe(
                            pd.DataFrame(report_payload["panel_composition"]),
                            width="stretch",
                            hide_index=True,
                        )
                    if report_payload.get("feature_statistics"):
                        st.markdown("**Feature Evaluation Scorecard**")
                        st.dataframe(
                            pd.DataFrame(report_payload["feature_statistics"]),
                            width="stretch",
                            hide_index=True,
                        )
                    if report_payload.get("segment_breakdown"):
                        st.markdown("**Segment-Level Rating Comparison**")
                        st.dataframe(
                            pd.DataFrame(report_payload["segment_breakdown"]),
                            width="stretch",
                            hide_index=True,
                        )

            with st.expander("3. Verbatim Quotes, Contradictions & User Journey Friction"):
                if inc_quotes:
                    quotes_list = report_payload.get("verbatim_quotes") or []
                    st.markdown("**Selected Verbatim Participant Quotes (`[SYNTHETIC TRANSCRIPT]`)**")
                    if quotes_list:
                        for q in quotes_list[:10]:
                            rate_txt = f" · {q['rating']}/5" if q.get("rating") is not None else ""
                            st.markdown(
                                f"- **[{q.get('sentiment', '')}]** \"{q.get('quote', '')}\" — "
                                f"*{q.get('persona_id', '')} {q.get('persona_name', '')} ({q.get('segment', '')})* "
                                f"`{q.get('topic', '')}{rate_txt}` `[SYNTHETIC TRANSCRIPT]`"
                            )
                    else:
                        st.caption("No verbatim quotes stored.")

                if inc_contras:
                    st.markdown("**Contradictory Signals**")
                    contras_list = report_payload.get("contradictory_findings") or []
                    if contras_list:
                        for c in contras_list:
                            st.markdown(f"- **{c.get('feature', '')}:** {c.get('note', '')}")
                    else:
                        st.caption("No opposing sentiment contradictions detected.")

                if inc_journey and report_payload.get("journey_friction"):
                    st.markdown("**User Journey & Friction Signals**")
                    st.dataframe(
                        pd.DataFrame(report_payload["journey_friction"]),
                        width="stretch",
                        hide_index=True,
                    )

            with st.expander("4. Prioritized Recommendations, Limitations & Full Markdown Preview", expanded=True):
                st.markdown("**Prioritized Product & Validation Roadmap**")
                for pr in report_payload.get("prioritized_recommendations") or []:
                    st.markdown(
                        f"- **`[{pr.get('priority', 'Action')}]`** {pr.get('recommendation', '')}  \n"
                        f"  *{pr.get('rationale', '')}*"
                    )
                st.markdown("**Study Limitations**")
                for lim in report_payload.get("limitations") or []:
                    st.markdown(f"- {lim}")
                if st.checkbox("Show Raw Markdown Source", value=False, key="rep_show_raw_md"):
                    st.code(md_text, language="markdown")

elif active_page == "Validation & Archive":
    st.subheader("Real-World Survey Check & Study Archive")
    st.caption(
        "Compare simulated feedback against real human survey CSVs and review saved research studies."
    )

    b1, b2, b3, b4 = st.columns([1.3, 0.9, 0.8, 1.3])
    with b1:
        bench_targets = st.multiselect(
            "Engines to Benchmark:",
            options=[
                "Baseline (Rule-Based)",
                "Gemini (Google AI Studio)",
                "Groq Console",
                "Ollama Local (<6GB)",
            ],
            default=["Baseline (Rule-Based)"],
        )
    with b2:
        bench_panel = st.slider("Panel Size", min_value=2, max_value=5, value=3)
    with b3:
        bench_trials = st.slider("Trials", min_value=1, max_value=3, value=1)
    with b4:
        survey_csv = st.file_uploader(
            "Optional Real Survey CSV (feature, actual_rating, [segment])",
            type=["csv"],
        )
        human_df = None
        if survey_csv is not None:
            try:
                validate_uploaded_file(
                    survey_csv.name,
                    survey_csv.getvalue(),
                    allowed_extensions=ALLOWED_SURVEY_EXTENSIONS,
                )
                human_df = pd.read_csv(survey_csv)
            except (ValueError, OSError, UnicodeDecodeError) as exc:
                st.error(f"Invalid survey CSV upload: {redact_secrets(str(exc))}")

    if st.button("Run Live Benchmark", type="primary"):
        target_map = {
            "Baseline (Rule-Based)": "baseline",
            "Gemini (Google AI Studio)": "gemini",
            "Groq Console": "groq",
            "Ollama Local (<6GB)": "ollama",
        }
        engine_specs = [(label, target_map[label]) for label in bench_targets]
        with st.spinner("Running standardized fair benchmark suite..."):
            suite = run_fair_benchmark_suite(
                engines=engine_specs,
                panel_size=bench_panel,
                human_survey_df=human_df,
                trials=bench_trials,
            )
        all_bench = suite["llm_results"] + suite["baseline_results"]
        for sk in suite.get("skipped", []):
            st.warning(f"Skipped {sk['engine']}: {sk['reason']}")
        if all_bench:
            save_benchmark_suite(all_bench)
            st.session_state["last_benchmark_suite"] = suite
            st.success(f"Saved {len(all_bench)} live benchmark run(s) across {bench_trials} trial(s).")

    last_suite = st.session_state.get("last_benchmark_suite")
    if last_suite:
        llm_res = [r.model_dump() for r in last_suite.get("llm_results", [])]
        base_res = [r.model_dump() for r in last_suite.get("baseline_results", [])]

        def _render_bench_group(title: str, rows_list: list[dict]) -> None:
            if not rows_list:
                return
            st.markdown(f"**{title}**")
            df_b = pd.DataFrame(rows_list)
            eng_cols = [
                c
                for c in (
                    "engine_name",
                    "model",
                    "trial_count",
                    "latency_sec",
                    "avg_call_latency_ms",
                    "p50_latency_ms",
                    "p95_latency_ms",
                    "total_tokens",
                    "estimated_cost_per_persona_usd",
                    "retry_count",
                    "provider_failure_rate",
                    "schema_pass_rate",
                    "completion_rate",
                )
                if c in df_b.columns
            ]
            st.dataframe(df_b[eng_cols], width="stretch", hide_index=True)
            qual_cols = [
                c
                for c in (
                    "engine_name",
                    "persona_consistency_score",
                    "distinct_2",
                    "contradiction_rate",
                    "research_question_coverage",
                    "feature_eval_completeness",
                    "repeatability_score",
                    "score_variance",
                )
                if c in df_b.columns
            ]
            st.caption("Synthetic Response Quality (distinct_2 & variance measure diversity, NOT accuracy):")
            st.dataframe(df_b[qual_cols], width="stretch", hide_index=True)

            for r_dict in rows_list:
                rw = r_dict.get("real_world_validation")
                if rw:
                    with st.expander(f"Real-World Survey Validation — {r_dict['engine_name']}"):
                        st.markdown(
                            f"- **Overall MAE:** `{rw.get('overall_mae')}` · "
                            f"**Pearson r:** `{rw.get('rating_correlation')}` · "
                            f"**Sentiment Agreement:** `{rw.get('sentiment_agreement_pct')}%` · "
                            f"**Human Inter-Rater Agreement:** `{rw.get('human_annotator_agreement')}`  \n"
                            f"- **Observations:** {rw.get('real_observation_count', 0)} human / "
                            f"{rw.get('matched_synthetic_observations', 0)} matched synthetic "
                            f"({rw.get('matched_feature_count', 0)} features matched)"
                        )
                        if rw.get("segment_mae"):
                            st.write("Segment-level MAE:", rw["segment_mae"])
                        if rw.get("unmatched_human_features"):
                            st.caption(f"Unmatched human features: {', '.join(rw['unmatched_human_features'])}")
                        for lim in rw.get("limitations", []):
                            st.caption(f"Limitation: {lim}")

        _render_bench_group("LLM Engine Comparisons (Live)", llm_res)
        _render_bench_group("Rule-Based Baseline Reference (Separated)", base_res)

    bench_rows = load_benchmark_history()
    if bench_rows:
        with st.expander("Persisted Benchmark History Log", expanded=not bool(last_suite)):
            st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)
    elif not last_suite:
        st.info("Select one or more engines above and click **Run Live Benchmark**.")

    st.divider()
    h1, h2, h3 = st.columns([2, 1.2, 1.2])
    with h1:
        st.subheader("Saved Research History")
    with h2:
        show_legacy = st.checkbox("Include legacy runs", value=False)
    with h3:
        if "users_df" in st.session_state:
            csv_bytes = st.session_state["users_df"].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Export Persona & Sentiment CSV",
                data=csv_bytes,
                file_name=f"slurp_{st.session_state['product_name'].lower().replace(' ', '_')}_research.csv",
                mime="text/csv",
                width="stretch",
            )
    st.write("")
    experiments = load_all_experiments()
    if not show_legacy:
        experiments = [
            e for e in experiments if not str(e.get("experiment_id", "")).startswith("20261207_")
        ]
    exp_ids = [e["experiment_id"] for e in experiments if e.get("experiment_id")]
    if experiments:
        exp_df = pd.DataFrame(experiments)[
            ["timestamp", "product", "number_of_users", "result"]
        ]
        st.dataframe(exp_df, width="stretch", hide_index=True, height=240)

        if exp_ids:
            with st.expander("Study Configuration & Audit Details"):
                sel_exp_id = st.selectbox("Select Study ID:", options=exp_ids, key="inspect_exp_select")
                detail = load_experiment_detail(sel_exp_id)
                if detail:
                    st.json(detail.get("provenance") or {"note": "Legacy study recorded prior to v2 metadata."})

            if len(exp_ids) >= 2:
                with st.expander("Compare Two Saved Studies"):
                    ec1, ec2 = st.columns(2)
                    with ec1:
                        exp_a_id = st.selectbox("Baseline Study A:", options=exp_ids, index=1, key="cmp_exp_a")
                    with ec2:
                        exp_b_id = st.selectbox("Comparison Study B:", options=exp_ids, index=0, key="cmp_exp_b")
                    if exp_a_id != exp_b_id:
                        det_a = load_experiment_detail(exp_a_id)
                        det_b = load_experiment_detail(exp_b_id)
                        if det_a and det_b:
                            exp_cmp = compare_experiments(det_a, det_b)
                            for warn in exp_cmp["comparability_warnings"]:
                                st.warning(warn)
                            if exp_cmp["configuration_differences"]:
                                st.caption("Config differences: " + " | ".join(exp_cmp["configuration_differences"]))
                            if exp_cmp["feature_deltas"]:
                                st.dataframe(pd.DataFrame(exp_cmp["feature_deltas"]), width="stretch", hide_index=True)
                            st.markdown(
                                f"- **Newly Appearing Themes:** {', '.join(exp_cmp['newly_appearing_themes']) or 'None'}  \n"
                                f"- **Disappearing Themes:** {', '.join(exp_cmp['disappearing_themes']) or 'None'}"
                            )
                    else:
                        st.info("Select two distinct experiments above to compare them.")

    st.divider()
    with st.expander("Study Repository, Backups & Retention"):
        cfg_snap = get_settings()
        env_check = validate_environment(cfg_snap)
        db_health = verify_database_integrity(cfg_snap.db_path)
        st.caption(
            f"Env Validation: `{'OK' if env_check['valid'] else 'Errors'}` · "
            f"SQLite Integrity: `{db_health.get('integrity_message', 'N/A')}` · "
            f"Tables: {db_health.get('table_counts', {})}"
        )
        for ew in env_check.get("warnings", []):
            st.caption(f"Security Notice: {ew}")
        for ee in env_check.get("errors", []):
            st.error(ee)

        sec_c1, sec_c2 = st.columns(2)
        with sec_c1:
            if st.button("Create Atomic SQLite Backup", key="create_db_backup_btn", width="stretch"):
                try:
                    bkp_path = backup_database(cfg_snap.db_path)
                    st.success(f"Backup created: `{bkp_path.name}`")
                except (FileNotFoundError, OSError, ValueError) as exc:
                    st.error(f"Backup failed: {redact_secrets(str(exc))}")

            backup_dir = cfg_snap.db_path.parent / "backups"
            backups = sorted(backup_dir.glob("*.db"), reverse=True) if backup_dir.exists() else []
            if backups:
                sel_bkp = st.selectbox(
                    "Restore Verified Backup:",
                    options=[str(p) for p in backups],
                    format_func=lambda s: Path(s).name,
                    key="restore_bkp_select",
                )
                if st.button("Restore Selected Backup", key="restore_db_btn", width="stretch"):
                    try:
                        restore_database(Path(sel_bkp), cfg_snap.db_path)
                        st.success("Database restored and integrity verified.")
                        st.rerun()
                    except (FileNotFoundError, ValueError, OSError) as exc:
                        st.error(f"Restore rejected: {redact_secrets(str(exc))}")

        with sec_c2:
            if exp_ids:
                del_exp_id = st.selectbox("Delete Specific Experiment:", options=exp_ids, key="del_exp_select")
                purge_mem_flag = st.checkbox("Also delete isolated memory turns for this study", value=False)
                if st.button("Delete Selected Experiment", key="del_exp_btn", width="stretch"):
                    res_del = delete_experiment(del_exp_id, purge_memory=purge_mem_flag)
                    st.success(
                        f"Removed `{del_exp_id}` (DB rows: {res_del['deleted_db_rows']}, JSON: {res_del['deleted_json']})."
                    )
                    st.rerun()

            ret_days = st.number_input(
                "Data Retention Window (days, >= 1):",
                min_value=1,
                max_value=3650,
                value=90,
                key="retention_days_input",
            )
            if st.button("Preview Retention Purge", key="preview_purge_btn", width="stretch"):
                dry_rep = purge_old_records(int(ret_days), db_path=cfg_snap.db_path, dry_run=True)
                st.info(
                    f"Would remove {dry_rep['experiments_removed']} experiment(s) & "
                    f"{dry_rep['memory_turns_removed']} memory row(s) older than {ret_days}d."
                )
