import time

import pandas as pd
import plotly.express as px
import streamlit as st

from src.agents import main_orchestrator
from src.analytics import (
    analyze_memory_sentiment,
    feature_segment_matrix,
    flatten_simulation_results,
    search_interviews,
    summarize_behaviors,
    summarize_features,
)
from src.experiment_manager import load_all_experiments, save_experiment
from src.interview_engine import generate_answer
from src.memory_manager import UserMemory

st.set_page_config(
    page_title="Synthetic User Research Platform",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Dark Blue (#0a192f), #03a9f4 Accent, White Typography
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0a192f;
        color: #ffffff;
    }
    header[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }
    .block-container {
        max-width: 1440px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }
    [data-testid="stMetric"] {
        background-color: #112240;
        border: 1px solid #03a9f4;
        border-radius: 10px;
        padding: 14px 18px;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }
    [data-testid="stExpander"] {
        background-color: #112240;
        border: 1px solid #1d3557;
        border-radius: 12px;
    }
    .stTabs [aria-selected="true"] {
        color: #03a9f4 !important;
        border-bottom-color: #03a9f4 !important;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def build_journey_dot(
    steps: list[str], persona_name: str, behavior: str, active_idx: int | None = None
) -> str:
    lines = [
        "digraph Journey {",
        "  rankdir=LR;",
        '  bgcolor="#0a192f";',
        '  label="Journey Flow: ' + persona_name + " (" + behavior + ')";',
        '  fontcolor="#ffffff";',
        "  fontsize=14;",
        '  node [shape=box, style="rounded,filled", fontname="Sans", fontcolor="#ffffff", penwidth=1.5];',
        '  edge [color="#03a9f4", penwidth=2.0, arrowsize=0.8];',
    ]

    for idx, step in enumerate(steps):
        if active_idx is not None and idx == active_idx:
            fill, border, font_c = "#03a9f4", "#ffffff", "#0a192f"
        elif active_idx is not None and idx < active_idx:
            fill, border, font_c = "#1b4965", "#00e5ff", "#ffffff"
        else:
            fill, border, font_c = "#112240", "#03a9f4", "#ffffff"

        lines.append(
            f'  step_{idx} [label="{idx + 1}. {step}", fillcolor="{fill}", color="{border}", fontcolor="{font_c}"];'
        )
        if idx > 0:
            lines.append(f"  step_{idx - 1} -> step_{idx};")

    lines.append("}")
    return "\n".join(lines)


def style_plotly(fig):
    fig.update_layout(
        paper_bgcolor="#0a192f",
        plot_bgcolor="#112240",
        font=dict(color="#ffffff"),
        xaxis=dict(gridcolor="#1d3557", zerolinecolor="#1d3557"),
        yaxis=dict(gridcolor="#1d3557", zerolinecolor="#1d3557"),
    )
    return fig


def run_simulation(product_name: str, feature_list: list[str], question_list: list[str], num_users: int):
    memory = UserMemory()
    raw_results = [
        main_orchestrator(
            questions=question_list,
            features=feature_list,
            memory=memory,
        )
        for _ in range(num_users)
    ]

    users_df, features_df, interviews_df = flatten_simulation_results(raw_results)
    feature_summary_df = summarize_features(features_df)
    behavior_summary_df = summarize_behaviors(users_df)
    heatmap_df = feature_segment_matrix(features_df)

    top_feature = (
        f"{feature_summary_df.iloc[0]['feature']} ({feature_summary_df.iloc[0]['avg_rating']}/5)"
        if not feature_summary_df.empty
        else "N/A"
    )

    saved_exp = save_experiment(
        product=product_name,
        num_users=num_users,
        top_result=f"Top feature: {top_feature} | Avg adoption: {users_df['adoption_score'].mean():.1f}%",
        question=" | ".join(question_list),
        features=feature_list,
    )

    st.session_state["users_df"] = users_df
    st.session_state["features_df"] = features_df
    st.session_state["interviews_df"] = interviews_df
    st.session_state["feature_summary_df"] = feature_summary_df
    st.session_state["behavior_summary_df"] = behavior_summary_df
    st.session_state["heatmap_df"] = heatmap_df
    st.session_state["memory_log"] = memory.show_memory()
    st.session_state["last_experiment"] = saved_exp
    st.session_state["product_name"] = product_name
    st.session_state["persona_chats"] = {}


# --- HEADER ---
st.title("Synthetic User Research Platform")
st.caption("Virtual Focus Groups, 1-on-1 Persona Interviews, Memory Sentiment & Feature Validation")

# --- FULL-WIDTH CONFIGURATION STUDIO ---
with st.expander("Simulation & Research Configuration Studio", expanded=True):
    cfg_col1, cfg_col2, cfg_col3 = st.columns([1.1, 1.2, 1.4])

    with cfg_col1:
        product_name = st.text_input("Product Name", value="AI Study & Productivity Planner")
        num_users = st.slider("Synthetic Panel Size (Personas)", min_value=5, max_value=100, value=20)

    with cfg_col2:
        features_input = st.text_area(
            "Product Features to Test (comma-separated)",
            value="free delivery, cash on delivery, AI recommendations, student discount",
            height=115,
        )

    with cfg_col3:
        questions_input = st.text_area(
            "Research Questions (one per line)",
            value=(
                "What do you expect from this product?\n"
                "Would you pay ₹499/month for a subscription?\n"
                "What is your biggest frustration with existing tools?"
            ),
            height=115,
        )

    btn_col1, btn_col2, btn_col3 = st.columns([1.2, 1, 1.2])
    with btn_col2:
        run_btn = st.button("Run User Research Simulation", type="primary", width="stretch")

if run_btn:
    feature_list = [f.strip() for f in features_input.split(",") if f.strip()]
    question_list = [q.strip() for q in questions_input.splitlines() if q.strip()]
    run_simulation(product_name, feature_list, question_list, num_users)

# --- DASHBOARD ---
if "users_df" in st.session_state:
    users_df = st.session_state["users_df"]
    features_df = st.session_state["features_df"]
    interviews_df = st.session_state["interviews_df"]
    feature_summary_df = st.session_state["feature_summary_df"]
    heatmap_df = st.session_state["heatmap_df"]

    st.write("")

    # Top KPI Strip
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Product", st.session_state["product_name"])
    col2.metric("Synthetic Panel", f"{len(users_df)} Personas")
    col3.metric(
        "Avg Feature Rating",
        f"{feature_summary_df['avg_rating'].mean():.2f} / 5" if not feature_summary_df.empty else "N/A",
    )
    col4.metric("Est. Adoption Likelihood", f"{users_df['adoption_score'].mean():.1f}%")

    st.write("")

    # 7-Tab Navigation (Includes Memory Sentiment Analysis)
    (
        tab_chat,
        tab_sentiment,
        tab_research,
        tab_journey,
        tab_analytics,
        tab_personas,
        tab_history,
    ) = st.tabs(
        [
            "1-on-1 Persona Chat",
            "Memory Sentiment Analysis",
            "User Research & Interviews",
            "User Journey Flowchart",
            "Feature & Segment Analytics",
            "Synthetic Persona Directory",
            "Memory & Experiment History",
        ]
    )

    # TAB 1: LIVE 1-ON-1 CHAT WITH A PERSONA
    with tab_chat:
        st.subheader("Live 1-on-1 Interview Chat")
        st.caption("Select any generated synthetic user and ask follow-up questions directly. Every reply updates UserMemory.")

        chat_left, chat_right = st.columns([1, 2.2])

        with chat_left:
            chat_persona_name = st.selectbox(
                "Select Persona to Interview:",
                options=users_df["name"].tolist(),
                key="chat_persona_selector",
            )
            c_person = users_df[users_df["name"] == chat_persona_name].iloc[0]

            st.info(
                f"**{c_person['name']}**\n\n"
                f"• **Role:** {c_person['occupation']} ({c_person['age']} yrs)\n"
                f"• **City:** {c_person['city']}\n"
                f"• **Segment:** {c_person['behavior']}\n"
                f"• **Budget:** {c_person['budget']} ({c_person['income_bracket']})\n"
                f"• **Device:** {c_person['device']}\n"
                f"• **Pain Point:** {c_person['primary_pain_point']}\n"
                f"• **Adoption Score:** {c_person['adoption_score']}%"
            )

            if st.button("Clear Chat History", width="stretch"):
                st.session_state.setdefault("persona_chats", {})[chat_persona_name] = []
                st.rerun()

        with chat_right:
            chats = st.session_state.setdefault("persona_chats", {})
            if chat_persona_name not in chats or not chats[chat_persona_name]:
                initial_turns = interviews_df[interviews_df["name"] == chat_persona_name]
                seeded = []
                for _, row in initial_turns.iterrows():
                    seeded.append({"role": "user", "content": row["question"]})
                    seeded.append(
                        {
                            "role": "assistant",
                            "content": f"{row['answer']}  \n*(Sentiment: {row['sentiment']} | Adoption: {row['adoption_score']}%)*",
                        }
                    )
                chats[chat_persona_name] = seeded

            chat_box = st.container(height=420)
            with chat_box:
                for msg in chats[chat_persona_name]:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

            user_prompt = st.chat_input(f"Ask {chat_persona_name} a follow-up question...")
            if user_prompt:
                chats[chat_persona_name].append({"role": "user", "content": user_prompt})
                reply_obj = generate_answer(user_prompt, c_person.to_dict())
                reply_text = (
                    f"{reply_obj['answer']}  \n"
                    f"*(Sentiment: {reply_obj['sentiment']} | Adoption: {reply_obj['adoption_score']}%)*"
                )
                chats[chat_persona_name].append({"role": "assistant", "content": reply_text})
                st.session_state["memory_log"].append(
                    {"question": f"[{chat_persona_name}] {user_prompt}", "answer": reply_obj["answer"]}
                )
                st.rerun()

    # TAB 2: MEMORY-BASED SENTIMENT ANALYSIS
    with tab_sentiment:
        st.subheader("Sentiment Analysis on Saved UserMemory")
        st.caption(
            "Analyzes all stored Q&A turns in UserMemory (including live 1-on-1 follow-up chat messages) for polarity and sentiment drivers."
        )

        mem_sent_df = analyze_memory_sentiment(st.session_state["memory_log"])

        if not mem_sent_df.empty:
            # Merge persona segment/occupation metadata for richer breakdown
            enriched_mem = mem_sent_df.merge(
                users_df[["name", "behavior", "occupation"]],
                left_on="persona",
                right_on="name",
                how="left",
            ).drop(columns=["name"])

            s_kpi1, s_kpi2, s_kpi3, s_kpi4 = st.columns(4)
            s_kpi1.metric("Memory Turns Analyzed", len(enriched_mem))
            s_kpi2.metric("Mean Polarity (-1 to +1)", f"{enriched_mem['polarity_score'].mean():+.2f}")
            pos_pct = (enriched_mem["sentiment"] == "Positive").mean() * 100
            neg_pct = (enriched_mem["sentiment"] == "Negative / Skeptical").mean() * 100
            s_kpi3.metric("Positive Memory Share", f"{pos_pct:.1f}%")
            s_kpi4.metric("Skeptical / Negative Share", f"{neg_pct:.1f}%")

            st.write("")
            sc1, sc2 = st.columns(2)

            with sc1:
                st.markdown("**Memory Sentiment Distribution**")
                s_counts = enriched_mem["sentiment"].value_counts().reset_index()
                s_counts.columns = ["sentiment", "count"]
                fig_mem_pie = px.pie(
                    s_counts,
                    names="sentiment",
                    values="count",
                    hole=0.45,
                    color="sentiment",
                    color_discrete_map={
                        "Positive": "#00e5ff",
                        "Neutral": "#03a9f4",
                        "Negative / Skeptical": "#1b4965",
                    },
                )
                st.plotly_chart(style_plotly(fig_mem_pie), width="stretch", key="mem_sent_pie")

            with sc2:
                st.markdown("**Average Memory Polarity by Segment**")
                seg_pol = (  # pyright: ignore[reportCallIssue]
                    enriched_mem.dropna(subset=["behavior"])
                    .groupby("behavior", as_index=False)["polarity_score"]
                    .mean()
                    .round(2)
                )
                if not seg_pol.empty:
                    fig_pol_bar = px.bar(
                        seg_pol,
                        x="behavior",
                        y="polarity_score",
                        color="behavior",
                        color_discrete_sequence=["#03a9f4", "#00e5ff", "#26c6da", "#4fc3f7"],
                        range_y=[-1, 1],
                        text="polarity_score",
                    )
                    fig_pol_bar.update_traces(textfont_color="#ffffff", textposition="outside")
                    fig_pol_bar.update_layout(showlegend=False)
                    st.plotly_chart(style_plotly(fig_pol_bar), width="stretch", key="mem_pol_bar")

            st.divider()
            st.markdown("**Scored Memory Transcript & Keyword Signals**")
            sent_filter = st.multiselect(
                "Filter by Sentiment Classification:",
                options=["Positive", "Neutral", "Negative / Skeptical"],
                default=["Positive", "Neutral", "Negative / Skeptical"],
            )
            filtered_mem = enriched_mem[enriched_mem["sentiment"].isin(sent_filter)]
            st.dataframe(filtered_mem, width="stretch")
        else:
            st.info("No saved memory logs available yet.")

    # TAB 3: BATCH USER RESEARCH
    with tab_research:
        st.subheader("Qualitative User Research & Sentiment Breakdown")

        r_col1, r_col2 = st.columns([1, 2])
        with r_col1:
            sentiment_counts = users_df["sentiment"].value_counts().reset_index()
            sentiment_counts.columns = ["sentiment", "count"]
            fig_sent = px.pie(
                sentiment_counts,
                names="sentiment",
                values="count",
                hole=0.45,
                color="sentiment",
                color_discrete_map={
                    "Positive": "#00e5ff",
                    "Neutral": "#03a9f4",
                    "Skeptical": "#1b4965",
                },
                title="Initial Batch Sentiment Split",
            )
            st.plotly_chart(style_plotly(fig_sent), width="stretch", key="sentiment_pie")

        with r_col2:
            selected_name = st.selectbox(
                "Inspect Batch Interview Transcript:",
                options=users_df["name"].tolist(),
                key="research_persona_select",
            )
            person = users_df[users_df["name"] == selected_name].iloc[0]
            p_transcript = interviews_df[interviews_df["name"] == selected_name]

            st.info(
                f"**{person['name']}** • {person['age']} yrs • {person['occupation']} ({person['city']}) | "
                f"Income: {person['income_bracket']} | Device: {person['device']} | "
                f"Pain Point: *{person['primary_pain_point']}* | Adoption Score: **{person['adoption_score']}%**"
            )
            for _, row in p_transcript.iterrows():
                st.markdown(f"**{row['turn']}: {row['question']}**")
                st.write(f"> {row['answer']} *(Sentiment: {row['sentiment']})*")

        st.divider()
        q_filter = st.text_input("Filter transcripts by keyword, city, pain point, or sentiment:")
        filtered_interviews = search_interviews(interviews_df, q_filter)
        st.dataframe(filtered_interviews, width="stretch")

    # TAB 4: ANIMATED USER JOURNEY FLOWCHART
    with tab_journey:
        st.subheader("Simulated User Journey Flowchart")
        st.caption(
            "All nodes share a uniform theme until you run the live step-by-step path simulation."
        )

        j_col1, j_col2, j_col3 = st.columns([1.2, 1.8, 1])
        with j_col1:
            journey_persona = st.selectbox(
                "Choose Persona to Visualize Flow:",
                options=users_df["name"].tolist(),
                key="journey_persona_select",
            )
        selected_row = users_df[users_df["name"] == journey_persona].iloc[0]
        with j_col2:
            st.markdown("<div style='padding-top:28px;'></div>", unsafe_allow_html=True)
            st.markdown(
                f"**{selected_row['occupation']}** &nbsp;|&nbsp; "
                f"`{selected_row['behavior']}` &nbsp;|&nbsp; "
                f"{selected_row['device']}"
            )
        with j_col3:
            st.markdown("<div style='padding-top:22px;'></div>", unsafe_allow_html=True)
            sim_flow_btn = st.button("Simulate Live Journey Flow", type="primary", width="stretch")

        journey_steps = [s.strip() for s in selected_row["journey"].split("->")]
        status_placeholder = st.empty()
        chart_placeholder = st.empty()
        outcome_placeholder = st.empty()

        if sim_flow_btn:
            for idx, step_name in enumerate(journey_steps):
                status_placeholder.info(
                    f"Simulating **{selected_row['name']}** — Step {idx + 1}/{len(journey_steps)}: **{step_name}**"
                )
                dot_step = build_journey_dot(
                    journey_steps, selected_row["name"], selected_row["behavior"], active_idx=idx
                )
                chart_placeholder.graphviz_chart(dot_step, width="stretch")
                time.sleep(0.35)

            status_placeholder.success(
                f"Journey simulation completed for **{selected_row['name']}** ({selected_row['behavior']})"
            )
            chart_placeholder.graphviz_chart(
                build_journey_dot(journey_steps, selected_row["name"], selected_row["behavior"]),
                width="stretch",
            )
            p_ratings = features_df[features_df["user"] == selected_row["name"]][["feature", "rating"]]
            with outcome_placeholder.container():
                st.markdown("#### Simulated Persona Outcome & Feature Feedback")
                o_col1, o_col2 = st.columns([1.3, 1])
                with o_col1:
                    st.write(f"**Key Quote:** {selected_row['key_quote']}")
                    st.write(
                        f"**Conversion Outcome:** {'Converted' if selected_row['adoption_score'] >= 60 else 'Dropped at Checkout'} "
                        f"(Adoption Likelihood: **{selected_row['adoption_score']}%**)"
                    )
                with o_col2:
                    st.dataframe(p_ratings, width="stretch", hide_index=True)
        else:
            chart_placeholder.graphviz_chart(
                build_journey_dot(journey_steps, selected_row["name"], selected_row["behavior"]),
                width="stretch",
            )

        st.divider()
        st.subheader("Journey Paths Across Behavioral Segments")
        segment_journeys = (
            users_df[["behavior", "occupation", "journey"]]
            .drop_duplicates(subset=["behavior"])
            .reset_index(drop=True)
        )
        st.dataframe(segment_journeys, width="stretch")

    # TAB 5: FEATURE & SEGMENT ANALYTICS
    with tab_analytics:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Average Rating per Feature")
            if not feature_summary_df.empty:
                fig_bar = px.bar(
                    feature_summary_df,
                    x="feature",
                    y="avg_rating",
                    color="feature",
                    color_discrete_sequence=["#03a9f4", "#00e5ff", "#26c6da", "#4fc3f7", "#80deea"],
                    range_y=[0, 5],
                    text="avg_rating",
                )
                fig_bar.update_traces(textfont_color="#ffffff", textposition="outside")
                fig_bar.update_layout(showlegend=False)
                st.plotly_chart(style_plotly(fig_bar), width="stretch", key="feature_bar")

        with c2:
            st.subheader("Feature Preference Heatmap by Segment")
            if not heatmap_df.empty:
                fig_heat = px.imshow(
                    heatmap_df,
                    text_auto=".2f",
                    aspect="auto",
                    color_continuous_scale=[
                        [0.0, "#0a192f"],
                        [0.35, "#1b4965"],
                        [0.65, "#0288d1"],
                        [0.85, "#03a9f4"],
                        [1.0, "#00e5ff"],
                    ],
                    zmin=2.5,
                    zmax=5.0,
                )
                fig_heat.update_traces(textfont=dict(color="#ffffff", size=14))
                st.plotly_chart(style_plotly(fig_heat), width="stretch", key="segment_heatmap")

    # TAB 6: PERSONA DIRECTORY + EXPORT
    with tab_personas:
        st.subheader("Generated Synthetic Population")
        persona_query = st.text_input("Search personas by occupation, city, budget, or journey:")
        filtered_users = search_interviews(users_df, persona_query)
        st.caption(f"Showing {len(filtered_users)} of {len(users_df)} personas")
        st.dataframe(filtered_users, width="stretch")

        csv_bytes = filtered_users.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export Persona Research Report (CSV)",
            data=csv_bytes,
            file_name=f"{st.session_state['product_name'].lower().replace(' ', '_')}_research.csv",
            mime="text/csv",
        )

    # TAB 7: MEMORY & HISTORY
    with tab_history:
        st.subheader("Session UserMemory Log")
        st.dataframe(pd.DataFrame(st.session_state["memory_log"]), width="stretch")
        st.subheader("Saved Experiment Runs")
        experiments = load_all_experiments()
        if experiments:
            st.dataframe(pd.DataFrame(experiments), width="stretch")
else:
    st.info(
        "Configure your product, features, and research questions in the studio above, then click **Run User Research Simulation**."
    )
