import pandas as pd

from src.benchmark import run_fair_benchmark_suite, run_single_engine_benchmark
from src.calibration import compute_real_world_validation
from src.llm_router import LLMCallResult, LLMRouter
from src.schemas import (
    FeatureEvaluation,
    InterviewTurn,
    PersonaBatch,
    PersonaProfile,
    PersonaStudyOutput,
)


def test_real_world_validation_segment_mae_correlation_and_limitations():
    synth_features = pd.DataFrame(
        [
            {"feature": "AI schedule builder", "behavior": "Early Adopter", "rating": 5, "polarity_score": 0.7},
            {"feature": "AI schedule builder", "behavior": "Price conscious", "rating": 4, "polarity_score": 0.4},
            {"feature": "Student discount", "behavior": "Early Adopter", "rating": 4, "polarity_score": 0.25},
            {"feature": "Student discount", "behavior": "Price conscious", "rating": 5, "polarity_score": 0.8},
            {"feature": "Offline sync", "behavior": "Price conscious", "rating": 2, "polarity_score": -0.4},
            {"feature": "Parent dashboard", "behavior": "Price conscious", "rating": 4, "polarity_score": 0.5},
        ]
    )
    human_csv = pd.DataFrame(
        [
            {"feature": "AI schedule builder", "segment": "Early Adopter", "actual_rating": 5.0, "actual_sentiment": "Positive"},
            {"feature": "AI schedule builder", "segment": "Price conscious", "actual_rating": 4.0, "actual_sentiment": "Positive"},
            {"feature": "Student discount", "segment": "Early Adopter", "actual_rating": 4.0, "actual_sentiment": "Positive"},
            {"feature": "Student discount", "segment": "Price conscious", "actual_rating": 5.0, "actual_sentiment": "Positive"},
            {"feature": "Offline sync", "segment": "Price conscious", "actual_rating": 2.0, "actual_sentiment": "Negative"},
            {"feature": "Mobile widget", "segment": "Early Adopter", "actual_rating": 4.0, "actual_sentiment": "Positive"},
        ]
    )

    val = compute_real_world_validation(synth_features, human_csv)
    assert val["overall_mae"] == 0.0
    assert val["matched_feature_count"] == 3
    assert val["real_observation_count"] == 6
    assert val["matched_synthetic_observations"] == 5
    assert val["unmatched_human_features"] == ["mobile widget"]
    assert val["unmatched_synthetic_features"] == ["parent dashboard"]
    assert set(val["segment_mae"].keys()) == {"early adopter", "price conscious"}
    assert val["segment_mae"]["early adopter"] == 0.0
    assert val["rating_correlation"] == 1.0
    assert val["sentiment_agreement_pct"] == 100.0
    assert val["human_annotator_agreement"] is not None
    assert any("representativeness" in lim.lower() for lim in val["limitations"])

    no_overlap = compute_real_world_validation(
        synth_features, pd.DataFrame([{"feature": "Completely Different", "actual_rating": 4}])
    )
    assert no_overlap["overall_mae"] is None
    assert no_overlap["matched_feature_count"] == 0


def test_fair_benchmark_suite_separates_baseline_captures_engineering_and_trials(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(LLMRouter, "check_ollama_available", lambda self: False)

    seen_personas: list[str] = []

    def fake_generate(self, system_prompt, user_prompt, response_model=None, **kwargs):
        if response_model is PersonaBatch:
            raise AssertionError("Fair suite should reuse fixed shared panel without re-generating")
        if response_model is PersonaStudyOutput:
            # Capture persona name from system prompt to verify fixed shared panel fairness
            seen_personas.append(system_prompt.split(",")[0])
            res = LLMCallResult(
                text="{}",
                parsed=PersonaStudyOutput(
                    evaluations=[
                        FeatureEvaluation(
                            feature="AI schedule builder",
                            rating=4,
                            sentiment="Positive",
                            polarity_score=0.5,
                            feedback="Saves scheduling effort daily.",
                            key_driver="automation",
                        ),
                        FeatureEvaluation(
                            feature="student discount",
                            rating=5,
                            sentiment="Positive",
                            polarity_score=0.8,
                            feedback="Affordable monthly option for students.",
                            key_driver="price",
                        ),
                    ],
                    journey_steps=["Discover", "Onboard", "Plan Week", "Retain"],
                    interview_turns=[
                        InterviewTurn(
                            question="Expectations?",
                            answer="Fast planning and clear pricing.",
                            sentiment="Positive",
                            polarity_score=0.6,
                            adoption_score=80,
                        )
                    ],
                ),
                provider="groq",
                model="groq/qwen/qwen3.8-27b",
                mode="agentic",
                prompt_tokens=120,
                completion_tokens=90,
                latency_ms=42.5,
                retries=1,
                schema_valid_first_try=True,
            )
            self.telemetry.append(res)
            return res
        raise AssertionError(f"Unexpected model {response_model}")

    monkeypatch.setattr(LLMRouter, "generate", fake_generate)

    suite = run_fair_benchmark_suite(
        engines=[("Baseline (Rule-Based)", "baseline"), ("Groq Console", "groq")],
        panel_size=2,
        features=["AI schedule builder", "student discount"],
        questions=["Expectations?"],
        trials=2,
    )

    assert suite["fairness_conditions"]["shared_fixed_panel"] is True
    assert len(suite["baseline_results"]) == 1
    assert len(suite["llm_results"]) == 1
    assert len(seen_personas) == 4  # 2 personas x 2 trials using identical shared panel

    llm_res = suite["llm_results"][0]
    assert llm_res.is_baseline is False
    assert llm_res.trial_count == 2
    assert llm_res.total_tokens == (120 + 90) * 4
    assert llm_res.retry_count == 4
    assert llm_res.p50_latency_ms == 42.5
    assert llm_res.p95_latency_ms == 42.5
    assert llm_res.completion_rate == 100.0
    assert llm_res.provider_failure_rate == 0.0
    assert llm_res.research_question_coverage == 100.0
    assert llm_res.feature_eval_completeness == 100.0
    assert llm_res.repeatability_score == 1.0
    assert "latency_std_sec" in llm_res.trial_variability


def test_benchmark_partial_failure_rate_and_completion_rate(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(LLMRouter, "check_ollama_available", lambda self: False)

    calls = {"n": 0}
    fixed = [
        PersonaProfile(
            persona_id="P-1",
            name="Aarav",
            age=21,
            city="Chennai",
            occupation="Student",
            income_bracket="₹10k/mo",
            budget="Low",
            behavior="Price conscious",
            device="Android",
            primary_pain_point="Tight budget",
            interest="Education",
        ).model_dump(),
        PersonaProfile(
            persona_id="P-2",
            name="Diya",
            age=28,
            city="Bengaluru",
            occupation="Engineer",
            income_bracket="₹1L/mo",
            budget="High",
            behavior="Technology focused",
            device="iOS",
            primary_pain_point="Clunky workflows",
            interest="Tech",
        ).model_dump(),
    ]

    def failing_second_persona(self, system_prompt, user_prompt, response_model=None, **kwargs):
        calls["n"] += 1
        if "Diya" in system_prompt:
            raise RuntimeError("Simulated provider timeout")
        res = LLMCallResult(
            text="{}",
            parsed=PersonaStudyOutput(
                evaluations=[
                    FeatureEvaluation(
                        feature="Pricing",
                        rating=4,
                        sentiment="Positive",
                        polarity_score=0.5,
                        feedback="Fair tier.",
                        key_driver="price",
                    )
                ],
                journey_steps=["Discover", "Try", "Pay", "Keep"],
                interview_turns=[
                    InterviewTurn(
                        question="Fair?",
                        answer="Yes.",
                        sentiment="Positive",
                        polarity_score=0.5,
                        adoption_score=75,
                    )
                ],
            ),
            provider="groq",
            model="groq/qwen/qwen3.8-27b",
            mode="agentic",
            prompt_tokens=60,
            completion_tokens=40,
            latency_ms=30.0,
        )
        self.telemetry.append(res)
        return res

    monkeypatch.setattr(LLMRouter, "generate", failing_second_persona)

    res = run_single_engine_benchmark(
        engine_label="Groq Console",
        provider="groq",
        panel_size=2,
        features=["Pricing"],
        questions=["Fair?"],
        fixed_personas=fixed,
    )
    assert res.completion_rate == 50.0
    assert res.provider_failure_rate == 50.0
