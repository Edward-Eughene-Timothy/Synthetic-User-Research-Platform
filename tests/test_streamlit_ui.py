from pathlib import Path

from streamlit.testing.v1 import AppTest

import src.experiment_manager as exp_mgr
import src.persona_generator as p_gen
from src.llm_router import LLMCallResult, LLMRouter
from src.memory_manager import UserMemory
from src.schemas import (
    FeatureEvaluation,
    InterviewTurn,
    PersonaBatch,
    PersonaProfile,
    PersonaStudyOutput,
    ResearchPlan,
    StudyInsights,
)


def _mock_llm_generate(self, system_prompt, user_prompt, response_model=None, **kwargs):
    if response_model is ResearchPlan:
        parsed = ResearchPlan(
            study_goal="Validate SLURP planner adoption",
            target_segments=["Price conscious", "Technology focused"],
            survey_focus=["AI schedule builder", "student discount"],
            interview_probes=["Would you pay monthly?"],
            journey_template=["Discover App", "Test AI", "Check Discount", "Adopt"],
        )
    elif response_model is PersonaBatch:
        parsed = PersonaBatch(
            personas=[
                PersonaProfile(
                    persona_id="P-1001",
                    name="Rohan Verma",
                    age=21,
                    city="Pune",
                    occupation="College Student",
                    income_bracket="₹10k/mo",
                    budget="Low",
                    behavior="Price conscious",
                    device="Android",
                    primary_pain_point="Tight budget",
                    interest="Education",
                ),
                PersonaProfile(
                    persona_id="P-1002",
                    name="Priya Nair",
                    age=28,
                    city="Bengaluru",
                    occupation="Software Engineer",
                    income_bracket="₹1.2L/mo",
                    budget="High",
                    behavior="Technology focused",
                    device="iOS",
                    primary_pain_point="Clunky workflows",
                    interest="Productivity",
                ),
            ]
        )
    elif response_model is PersonaStudyOutput:
        parsed = PersonaStudyOutput(
            evaluations=[
                FeatureEvaluation(
                    feature="AI schedule builder",
                    rating=4,
                    sentiment="Positive",
                    polarity_score=0.6,
                    feedback="Saves planning time.",
                    key_driver="automation",
                ),
                FeatureEvaluation(
                    feature="student discount",
                    rating=5,
                    sentiment="Positive",
                    polarity_score=0.8,
                    feedback="Makes pricing fair.",
                    key_driver="pricing",
                ),
            ],
            journey_steps=["Discover App", "Setup Account", "Test AI", "Check Pricing", "Adopt"],
            interview_turns=[
                InterviewTurn(
                    question="Would you pay ₹499/month?",
                    answer="Only if a student discount lowers it.",
                    sentiment="Neutral",
                    polarity_score=0.1,
                    adoption_score=65,
                )
            ],
        )
    elif response_model is InterviewTurn:
        parsed = InterviewTurn(
            question="Follow-up",
            answer="Yes, I remember liking the student discount most.",
            sentiment="Positive",
            polarity_score=0.7,
            adoption_score=78,
        )
    elif response_model is StudyInsights:
        parsed = StudyInsights(
            executive_summary="Strong demand for AI scheduling with price sensitivity.",
            feature_sentiment_verdict="Student discount leads sentiment.",
            key_themes=["Budget sensitivity", "Automation value"],
            top_opportunities=["Add verified student tier"],
            probe_followups=["What annual price feels right?"],
        )
    else:
        parsed = None

    self.last_provider_used = "groq"
    self.last_mode = "agentic"
    return LLMCallResult(
        text="{}",
        parsed=parsed,
        provider="groq",
        model="openai/gpt-oss-20b",
        mode="agentic",
        prompt_tokens=40,
        completion_tokens=20,
        latency_ms=10.0,
    )


def test_streamlit_app_renders_runs_and_chats(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(LLMRouter, "check_ollama_available", lambda self: False)
    monkeypatch.setattr(LLMRouter, "get_crewai_llm", lambda self: None)
    monkeypatch.setattr(LLMRouter, "generate", _mock_llm_generate)

    orig_save = exp_mgr.save_experiment

    def isolated_save(**kwargs):
        kwargs["output_dir"] = str(tmp_path / "experiments")
        kwargs["db_path"] = tmp_path / "research.db"
        return orig_save(**kwargs)

    monkeypatch.setattr(exp_mgr, "save_experiment", isolated_save)

    orig_init = UserMemory.__init__

    def isolated_mem_init(self, session_id=None, db_path=None):
        orig_init(self, session_id=session_id, db_path=tmp_path / "research.db")

    monkeypatch.setattr(UserMemory, "__init__", isolated_mem_init)
    monkeypatch.setattr(p_gen, "load_custom_personas", lambda db_path=None: [])

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert any("SLURP" in md.value for md in at.sidebar.markdown)
    assert any("Welcome to SLURP" in md.value for md in at.markdown)
    # Single unified Home page (no sub-tabs under Home), all main tabs in sidebar
    assert len(at.tabs) == 0
    assert len(at.sidebar.radio) == 0
    assert [b.label for b in at.sidebar.button] == [
        ":material/home:  Home",
        ":material/lightbulb:  Insights & Synthesis",
        ":material/forum:  1-on-1 Interview",
        ":material/route:  Feedback & User Journey",
        ":material/description:  Research Reports",
        ":material/history:  Validation & Archive",
    ]

    # Home inputs start empty (no default study messages)
    prod_input = next(ti for ti in at.text_input if ti.label == "Product Name")
    assert prod_input.value == ""
    prod_input.set_value("SLURP Study Planner")
    next(sl for sl in at.slider if "Panel Size" in sl.label).set_value(2)
    next(ta for ta in at.text_area if "Features to Test" in ta.label).set_value(
        "AI schedule builder, student discount"
    )
    next(ta for ta in at.text_area if "Research Questions" in ta.label).set_value(
        "Would you pay ₹499/month?"
    )

    run_buttons = [b for b in at.button if "Run User Research" in b.label]
    assert len(run_buttons) == 1
    run_buttons[0].click().run()

    assert not at.exception
    assert len(at.metric) == 4
    # Welcome banner automatically hides on Home once study results exist
    assert not any("Welcome to SLURP" in md.value for md in at.markdown)

    # Switch sidebar tab to 1-on-1 Interview and exercise follow-up chat
    next(b for b in at.sidebar.button if "1-on-1 Interview" in b.label).click().run()
    assert not at.exception

    chat_inputs = [ti for ti in at.text_input if "follow-up" in (ti.placeholder or "")]
    assert len(chat_inputs) == 1
    chat_inputs[0].set_value("Why did you rate the student discount that way?")
    send_btns = [b for b in at.button if b.label == "Send"]
    assert len(send_btns) == 1
    send_btns[0].click().run()

    assert not at.exception
    chats = at.session_state["persona_chats"]
    selected_persona = at.session_state["chat_persona_selector"]
    assert chats[selected_persona][-1]["role"] == "assistant"
    assert "student discount" in chats[selected_persona][-1]["content"]
