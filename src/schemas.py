from typing import Literal

from pydantic import BaseModel, Field


class PsychologyProfile(BaseModel):
    risk_taking: Literal["Low", "Medium", "High"] = "Medium"
    price_sensitivity: Literal["Low", "Medium", "High"] = "Medium"
    brand_loyalty: Literal["Low", "Medium", "High"] = "Medium"
    technology_adoption: Literal["Low", "Medium", "High"] = "Medium"


class PersonaProfile(BaseModel):
    persona_id: str
    name: str
    age: int = Field(ge=16, le=90)
    city: str
    occupation: str
    income_bracket: str
    budget: Literal["Low", "Medium", "High"]
    behavior: str
    device: str
    primary_pain_point: str
    interest: str
    psychology: PsychologyProfile = Field(default_factory=PsychologyProfile)


class PersonaBatch(BaseModel):
    personas: list[PersonaProfile]


class ResearchPlan(BaseModel):
    study_goal: str
    target_segments: list[str]
    survey_focus: list[str]
    interview_probes: list[str]
    journey_template: list[str]


class InterviewTurn(BaseModel):
    question: str = ""
    answer: str
    sentiment: Literal["Positive", "Neutral", "Skeptical"] = "Neutral"
    polarity_score: float = Field(default=0.0, ge=-1.0, le=1.0)
    adoption_score: int = Field(default=60, ge=0, le=100)


class FeatureEvaluation(BaseModel):
    feature: str
    rating: int = Field(ge=1, le=5)
    sentiment: Literal["Positive", "Neutral", "Negative / Skeptical"] = "Neutral"
    polarity_score: float = Field(default=0.0, ge=-1.0, le=1.0)
    feedback: str
    key_driver: str = "general"


class FeatureEvaluationBatch(BaseModel):
    evaluations: list[FeatureEvaluation]
    journey_steps: list[str] = Field(min_length=4, max_length=9)


class PersonaStudyOutput(BaseModel):
    """Single-call combined persona output (features + journey + interview answers)."""

    evaluations: list[FeatureEvaluation]
    journey_steps: list[str] = Field(min_length=4, max_length=9)
    interview_turns: list[InterviewTurn]


class FeatureEvaluationSummary(BaseModel):
    """Complete deterministic statistical & sentiment summary for one product feature."""

    feature_name: str
    sample_count: int
    mean_rating: float
    median_rating: float
    standard_deviation: float
    minimum_rating: int
    maximum_rating: int
    rating_spread: int
    rating_distribution: dict[int, int]
    inter_persona_agreement: float | None = None
    has_rating_disagreement: bool = False
    mean_polarity: float
    positive_percentage: float
    neutral_percentage: float
    negative_percentage: float
    has_sentiment_disagreement: bool = False
    supporting_persona_ids: list[str] = Field(default_factory=list)
    opposing_sentiment_records: list[dict] = Field(default_factory=list)
    evidence_coverage: float = 0.0
    qualitative_contradiction_note: str = ""


class PanelDiversityReport(BaseModel):
    """Structured diversity, duplicate, similarity, and consistency report for a persona panel."""

    panel_size: int
    unique_segments: int
    segment_distribution: dict[str, int] = Field(default_factory=dict)
    target_segment_distribution: dict[str, int] = Field(default_factory=dict)
    segment_alignment_ok: bool = True
    unique_cities: int = 0
    unique_occupations: int = 0
    age_min: int | None = None
    age_max: int | None = None
    psychographic_diversity_score: float = 0.0
    exact_duplicate_pairs: list[dict] = Field(default_factory=list)
    high_similarity_pairs: list[dict] = Field(default_factory=list)
    consistency_warnings: list[str] = Field(default_factory=list)
    diversity_limitations: list[str] = Field(default_factory=list)
    is_diverse: bool = True


class EvidenceReference(BaseModel):
    """Deterministic, unaltered evidence record linked to a real study evaluation or interview turn."""

    evidence_id: str
    persona_id: str
    persona_name: str
    source_type: Literal["feature_evaluation", "interview"]
    evidence_kind: Literal["quantitative", "qualitative"]
    feature_name: str | None = None
    question: str | None = None
    rating: int | None = None
    sentiment: str = "Neutral"
    polarity_score: float = 0.0
    verbatim_quote: str


class LLMInsightDraft(BaseModel):
    """Structured LLM insight candidate prior to deterministic evidence validation."""

    title: str
    category: Literal[
        "adoption_driver",
        "friction",
        "pricing",
        "segment_divergence",
        "opportunity",
        "general",
    ] = "general"
    interpretation: str
    relevant_features: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradictory_evidence_ids: list[str] = Field(default_factory=list)
    recommended_action: str = ""
    uncertainty_note: str = ""


class LLMStudyInsightsResponse(BaseModel):
    """Raw structured LLM output parsed from the insights prompt."""

    executive_summary: str
    feature_sentiment_verdict: str
    key_themes: list[str]
    top_opportunities: list[str]
    probe_followups: list[str]
    structured_insights: list[LLMInsightDraft] = Field(default_factory=list)


class EvidenceBackedInsight(BaseModel):
    """Validated research insight linking LLM interpretation strictly to verified verbatim evidence."""

    insight_id: str
    title: str
    description: str
    llm_interpretation: str
    category: str = "general"
    supporting_persona_ids: list[str] = Field(default_factory=list)
    supporting_interview_refs: list[str] = Field(default_factory=list)
    supporting_feature_eval_refs: list[str] = Field(default_factory=list)
    supporting_evidence: list[EvidenceReference] = Field(default_factory=list)
    contradictory_evidence: list[EvidenceReference] = Field(default_factory=list)
    relevant_feature_names: list[str] = Field(default_factory=list)
    evidence_count: int = 0
    quantitative_evidence_count: int = 0
    qualitative_evidence_count: int = 0
    confidence_note: str = ""
    uncertainty_note: str = ""
    recommended_action: str = ""
    validation_status: Literal["grounded", "partially_grounded", "ungrounded_rejected"] = "grounded"
    is_synthetic: bool = True
    rejected_citations: list[str] = Field(default_factory=list)


class StudyInsights(BaseModel):
    executive_summary: str
    feature_sentiment_verdict: str
    key_themes: list[str]
    top_opportunities: list[str]
    probe_followups: list[str]
    structured_insights: list[LLMInsightDraft] = Field(default_factory=list)
    synthetic_disclaimer: str = (
        "Synthetic Research Finding: Generated from simulated synthetic personas rather than real-world customers."
    )
    evidence_insights: list[EvidenceBackedInsight] = Field(default_factory=list)
    rejected_fabricated_citations: list[str] = Field(default_factory=list)
    evidence_catalog_size: int = 0


class ExperimentProvenance(BaseModel):
    """Reproducibility and multi-provider/multi-model execution provenance for a saved study."""

    experiment_id: str | None = None
    app_version: str
    timestamp: str
    product_name: str
    research_questions: list[str]
    tested_features: list[str]
    panel_size: int
    persona_ids: list[str] = Field(default_factory=list)
    persona_generation_config: dict = Field(default_factory=dict)
    primary_llm_provider: str
    primary_model_id: str
    providers_used: list[str] = Field(default_factory=list)
    models_used: list[str] = Field(default_factory=list)
    stage_models: dict[str, dict] = Field(default_factory=dict)
    persona_executions: list[dict] = Field(default_factory=list)
    prompt_version: str
    schema_version: str
    calibration_version: str
    rag_document_ids: list[str] = Field(default_factory=list)
    random_seed: int | None = None
    execution_config: dict = Field(default_factory=dict)
    execution_status: Literal["completed", "partial", "failed"] = "completed"


class BenchmarkRunResult(BaseModel):
    engine_name: str
    provider: str
    mode: str
    model: str
    panel_size: int
    latency_sec: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    schema_pass_rate: float
    distinct_2: float
    score_variance: float
    survey_mae: float | None = None
    notes: str = ""
    # Phase 4 Engineering, Synthetic Quality, Real-World Validation & Repeatability metrics
    is_baseline: bool = False
    avg_call_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    total_tokens: int = 0
    estimated_cost_per_persona_usd: float = 0.0
    retry_count: int = 0
    provider_failure_rate: float = 0.0
    completion_rate: float = 100.0
    persona_consistency_score: float = 1.0
    contradiction_rate: float = 0.0
    research_question_coverage: float = 100.0
    feature_eval_completeness: float = 100.0
    repeatability_score: float | None = None
    trial_count: int = 1
    trial_variability: dict = Field(default_factory=dict)
    real_world_validation: dict | None = None
