import random
import re

from .llm_router import LLMRouter
from .persona_generator import format_compact_persona_card
from .schemas import FeatureEvaluationBatch


def _baseline_feature_and_journey(
    feature_list: list[str],
    persona: dict | None,
    product_name: str,
) -> tuple[list[dict], list[str]]:
    """Rule-based baseline evaluations used ONLY in baseline benchmarks."""
    behavior = (persona or {}).get("behavior", "").lower()
    evaluations: list[dict] = []
    for feature in feature_list:
        f_low = feature.lower()
        if (
            behavior == "price conscious"
            and any(k in f_low for k in ["free", "discount", "cod", "cash", "student"])
        ) or (
            behavior == "technology focused"
            and any(k in f_low for k in ["ai", "smart", "auto", "analytics"])
        ):
            rating, sent, pol = random.randint(4, 5), "Positive", 0.65
            fb = f"As someone {behavior or 'practical'}, '{feature}' directly improves my experience."
        elif behavior == "price conscious" and any(k in f_low for k in ["premium", "pro", "paid"]):
            rating, sent, pol = random.randint(1, 3), "Negative / Skeptical", -0.45
            fb = f"Worried '{feature}' adds extra cost given my tight budget."
        else:
            rating = random.randint(2, 5)
            sent = "Positive" if rating >= 4 else ("Neutral" if rating == 3 else "Negative / Skeptical")
            pol = round((rating - 3) / 2.0, 2)
            fb = f"Moderate interest in '{feature}' for {product_name}."

        evaluations.append(
            {
                "feature": feature,
                "rating": rating,
                "sentiment": sent,
                "polarity_score": pol,
                "feedback": fb,
                "key_driver": "value" if rating >= 4 else "pricing/fit",
            }
        )

    steps = [
        f"Discover {product_name}",
        "Explore Core Workflow",
        "Test Key Features",
        "Evaluate Pricing",
        "Daily Adoption",
        "Ongoing Retention",
    ]
    return evaluations, steps


def test_features_and_journey(
    feature_list: list[str],
    persona: dict | None,
    product_name: str = "Product",
    journey_template: list[str] | None = None,
    memory=None,
    router: LLMRouter | None = None,
    allow_baseline: bool = False,
) -> tuple[list[dict], list[str]]:
    """
    Quant Researcher (Multiple Surveys) + Feature Sentiment + Dynamic Journey:
    Evaluates all features (rating, sentiment, polarity, feedback) and adapts the
    product journey in a single structured LLM call.
    """
    if not feature_list:
        raise ValueError("Feature list cannot be empty.")
    p_dict = persona or {}

    if router is None:
        if not allow_baseline:
            raise RuntimeError("No live LLM router available for feature evaluation.")
        evals, steps = _baseline_feature_and_journey(feature_list, p_dict, product_name)
    else:
        persona_card = format_compact_persona_card(p_dict)
        template_hint = (
            " -> ".join(journey_template)
            if journey_template
            else f"Discover {product_name} -> Onboarding -> Core Action -> Value Check -> Retention"
        )
        system_prompt = (
            "You are simulating a real customer evaluating product features and walking through "
            "a product journey. Stay strictly in character based on the persona card. "
            "Be honest and critical where budget, friction, or pain points clash with a feature.\n"
            f"{persona_card}"
        )
        user_prompt = (
            f"Product: {product_name}\n"
            f"Evaluate EACH of these features: {', '.join(feature_list)}\n"
            "For every feature, provide:\n"
            "- rating (1-5 integer)\n"
            "- sentiment ('Positive', 'Neutral', or 'Negative / Skeptical')\n"
            "- polarity_score (-1.0 to 1.0)\n"
            "- feedback (1 concise sentence in first-person explaining why)\n"
            "- key_driver (short 1-3 word tag e.g. 'cost', 'speed', 'trust', 'automation')\n"
            f"Also adapt this product journey into 5-6 SHORT steps (2-5 words per step, e.g. 'Discover App', 'Try AI Builder'; baseline: {template_hint})."
        )

        res = router.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=FeatureEvaluationBatch,
            prefer_fast=True,
            max_tokens=750,
            temperature=0.45,
        )
        batch: FeatureEvaluationBatch = res.parsed
        evals = [e.model_dump() for e in batch.evaluations]
        def _norm(s: str) -> str:
            return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

        seen = {_norm(e["feature"]): e for e in evals}
        for idx, f in enumerate(feature_list):
            nf = _norm(f)
            if nf not in seen and idx < len(evals):
                evals[idx]["feature"] = f
            elif nf in seen:
                seen[nf]["feature"] = f
            else:
                raise RuntimeError(f"LLM omitted evaluation for feature '{f}'.")
        steps = batch.journey_steps

    if memory is not None and p_dict.get("name"):
        for item in evals:
            memory.add_memory(
                question=f"Feature feedback on {item['feature']} (rating {item['rating']}/5)",
                answer=item["feedback"],
                persona_name=p_dict["name"],
                kind="feature_feedback",
                sentiment=item["sentiment"],
                polarity_score=float(item.get("polarity_score", 0.0)),
                persona_id=p_dict.get("persona_id"),
            )

    return evals, steps
