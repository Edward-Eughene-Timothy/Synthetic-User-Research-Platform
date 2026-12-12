import json
import logging
import random
import sqlite3
from collections import Counter
from pathlib import Path

import httpx
from pydantic import ValidationError

from .calibration import sample_calibrated_priors
from .config import get_settings
from .llm_router import LLMRouter
from .schemas import PanelDiversityReport, PersonaBatch, PersonaProfile, ResearchPlan

logger = logging.getLogger(__name__)

FIRST_NAMES = [
    "Aarav", "Diya", "Rohan", "Ananya", "Vikram", "Priya", "Karthik", "Meera",
    "Siddharth", "Neha", "Arjun", "Kavya", "Aditya", "Sneha", "Rahul", "Pooja",
]
CITIES = ["Chennai", "Bengaluru", "Mumbai", "Hyderabad", "Pune", "Delhi NCR", "Coimbatore"]


def _ensure_custom_personas_table(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS custom_personas (
                persona_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def save_custom_persona(
    persona: PersonaProfile | dict,
    db_path: Path | None = None,
    source_label: str | None = None,
) -> dict:
    """Persist a user-created persona into SQLite with manual/ai_generated provenance label."""
    model = persona if isinstance(persona, PersonaProfile) else PersonaProfile.model_validate(persona)
    data = model.model_dump()
    raw_label = source_label or (persona.get("source_label") if isinstance(persona, dict) else None)
    data["source_label"] = raw_label if raw_label in ("manual", "ai_generated") else "manual"
    path = db_path or get_settings().db_path
    _ensure_custom_personas_table(path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO custom_personas (persona_id, name, payload_json)
            VALUES (?, ?, ?)
            """,
            (data["persona_id"], data["name"], json.dumps(data)),
        )
    return data


def load_custom_personas(db_path: Path | None = None) -> list[dict]:
    """Load all saved custom personas sorted newest first."""
    path = db_path or get_settings().db_path
    if not path.exists():
        return []
    _ensure_custom_personas_table(path)
    with sqlite3.connect(path) as conn:
        rows = conn.execute(
            "SELECT payload_json FROM custom_personas ORDER BY created_at DESC, rowid DESC"
        ).fetchall()
    personas: list[dict] = []
    for (raw,) in rows:
        try:
            personas.append(json.loads(raw))
        except json.JSONDecodeError as exc:
            logger.warning("Skipping corrupt custom persona JSON: %s", exc)
    return personas


def delete_custom_persona(persona_id: str, db_path: Path | None = None) -> None:
    path = db_path or get_settings().db_path
    if not path.exists():
        return
    _ensure_custom_personas_table(path)
    with sqlite3.connect(path) as conn:
        conn.execute("DELETE FROM custom_personas WHERE persona_id = ?", (persona_id,))


def draft_persona_with_ai(
    description: str,
    product_name: str = "Product",
    router: LLMRouter | None = None,
) -> PersonaProfile:
    """Use the live LLM router to draft a structured PersonaProfile from a short user brief."""
    active_router = router or LLMRouter()
    system_prompt = (
        "You are an Audience Expert building a single realistic synthetic user persona. "
        "Keep 'behavior' strictly 2-4 words (e.g., 'Price conscious', 'Technology focused')."
    )
    user_prompt = (
        f"Product Context: {product_name or 'Software Product'}\n"
        f"Persona Brief: {description}\n"
        f"Assign persona_id 'C-{random.randint(100, 999)}' and fill all PersonaProfile fields realistically."
    )
    res = active_router.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=PersonaProfile,
        prefer_fast=True,
        max_tokens=450,
        temperature=0.5,
    )
    return res.parsed


def format_compact_persona_card(persona: dict) -> str:
    """Compact ~60-token static prefix card for KV-cache-friendly prompting."""
    psych = persona.get("psychology", {})
    return (
        f"Persona: {persona.get('name')} ({persona.get('age')}y, {persona.get('city')}, "
        f"{persona.get('occupation')}, budget={persona.get('budget')}, "
        f"segment={persona.get('behavior')}, device={persona.get('device')}, "
        f"pain_point={persona.get('primary_pain_point')}, "
        f"price_sensitivity={psych.get('price_sensitivity', 'Medium')}, "
        f"tech_adoption={psych.get('technology_adoption', 'Medium')})."
    )


def _baseline_persona_from_prior(idx: int, prior: dict) -> dict:
    """Deterministic baseline persona used ONLY for rule-based benchmarking."""
    age = random.randint(*prior["age_range"])
    return {
        "persona_id": f"P-{1001 + idx}",
        "name": f"{FIRST_NAMES[idx % len(FIRST_NAMES)]} ({10 + idx})",
        "age": age,
        "city": CITIES[idx % len(CITIES)],
        "occupation": prior["occupation"],
        "income_bracket": prior["income_bracket"],
        "budget": prior["budget"],
        "behavior": prior["segment"],
        "device": ["Android (Mid-range)", "Android (Flagship)", "iOS", "Laptop + Mobile"][idx % 4],
        "primary_pain_point": prior["typical_pain_points"][idx % len(prior["typical_pain_points"])],
        "interest": ["Technology", "Productivity", "Education", "Finance", "Shopping"][idx % 5],
        "psychology": dict(prior["psychology"]),
    }


def generate_persona_panel(
    product_name: str,
    features: list[str],
    questions: list[str],
    num_users: int,
    research_plan: ResearchPlan | None = None,
    router: LLMRouter | None = None,
    custom_personas: list[dict] | None = None,
    allow_baseline: bool = False,
    segment_weights: dict[str, int | float] | None = None,
) -> list[dict]:
    """
    Audience Expert: combine optional user-crafted Persona Maker profiles with
    LLM-generated calibrated personas up to a maximum of 10.
    """
    count = min(max(int(num_users), 1), 10)
    selected_custom = list(custom_personas or [])[:count]
    remaining = count - len(selected_custom)
    if remaining == 0:
        return selected_custom

    priors = sample_calibrated_priors(remaining, segment_weights=segment_weights)
    if router is None:
        if allow_baseline:
            return selected_custom + [
                _baseline_persona_from_prior(i, priors[i]) for i in range(remaining)
            ]
        raise RuntimeError("No live LLM router available to generate synthetic personas.")

    prior_lines = "\n".join(
        f"- Slot {i + 1}: segment={p['segment']}, occupation_hint={p['occupation']}, "
        f"age_range={p['age_range']}, budget={p['budget']}, pain_hints={p['typical_pain_points']}"
        for i, p in enumerate(priors)
    )
    segments_hint = ", ".join(research_plan.target_segments) if research_plan else "diverse segments"

    system_prompt = (
        "You are an Audience Expert for synthetic user research. "
        "Generate realistic, distinct synthetic user personas grounded in the provided psychographic priors. "
        "Keep every 'behavior' field to a concise 2-4 word segment label (e.g. 'Price conscious', "
        "'Technology focused', 'Value focused', 'Convenience focused', 'Trust driven')."
    )
    user_prompt = (
        f"Product: {product_name}\n"
        f"Features: {', '.join(features)}\n"
        f"Key Research Topics: {' | '.join(questions[:3])}\n"
        f"Target Segments: {segments_hint}\n"
        f"Generate exactly {remaining} distinct personas matching these calibrated slots:\n"
        f"{prior_lines}\n"
        f"Use persona_id P-1001..P-{1000 + remaining} and unique realistic names. "
        "Ensure 'behavior' is strictly 2-4 words."
    )

    try:
        res = router.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=PersonaBatch,
            prefer_fast=True,
            max_tokens=min(250 * remaining, 1900),
            temperature=0.6,
        )
        batch: PersonaBatch = res.parsed
        generated: list[dict] = []
        for idx, p in enumerate(batch.personas[:remaining]):
            p_dict = p.model_dump()
            if len(p_dict.get("behavior", "")) > 28:
                p_dict["behavior"] = priors[idx]["segment"]
            generated.append(p_dict)
        if len(generated) < remaining:
            if allow_baseline:
                for idx in range(len(generated), remaining):
                    generated.append(_baseline_persona_from_prior(idx, priors[idx]))
            elif not generated:
                raise RuntimeError("LLM returned empty persona batch.")
            else:
                logger.warning(
                    "LLM returned %d/%d requested personas; omitting ungenerated slots without fabrication.",
                    len(generated),
                    remaining,
                )
        return selected_custom + generated
    except (RuntimeError, ValueError, ValidationError, httpx.HTTPError, OSError) as exc:
        if allow_baseline:
            logger.warning("Using baseline personas due to LLM failure: %s", exc)
            return selected_custom + [
                _baseline_persona_from_prior(i, priors[i]) for i in range(remaining)
            ]
        raise


_ORDINAL_TRAIT_LEVELS = {"low": 0, "medium": 1, "high": 2}


def _norm_text(value: object) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _token_jaccard(a: object, b: object) -> float:
    ta = {t for t in _norm_text(a).replace("/", " ").replace(",", " ").split() if t}
    tb = {t for t in _norm_text(b).replace("/", " ").replace(",", " ").split() if t}
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _structured_fingerprint(persona: dict) -> tuple:
    psych = persona.get("psychology", {}) if isinstance(persona.get("psychology"), dict) else {}
    return (
        int(persona.get("age", 0) or 0),
        _norm_text(persona.get("city")),
        _norm_text(persona.get("occupation")),
        _norm_text(persona.get("income_bracket")),
        _norm_text(persona.get("budget")),
        _norm_text(persona.get("behavior")),
        _norm_text(persona.get("device")),
        _norm_text(persona.get("primary_pain_point")),
        _norm_text(persona.get("interest")),
        _norm_text(psych.get("risk_taking", "Medium")),
        _norm_text(psych.get("price_sensitivity", "Medium")),
        _norm_text(psych.get("brand_loyalty", "Medium")),
        _norm_text(psych.get("technology_adoption", "Medium")),
    )


def compute_persona_attribute_similarity(p1: dict, p2: dict) -> float:
    """
    Compute similarity in [0.0, 1.0] across structured persona attributes only.
    Persona names and IDs are intentionally excluded so matching names alone do not inflate similarity.
    """
    age1 = int(p1.get("age", 30) or 30)
    age2 = int(p2.get("age", 30) or 30)
    age_sim = max(0.0, 1.0 - min(abs(age1 - age2) / 30.0, 1.0))

    exact_fields = [
        1.0 if _norm_text(p1.get(f)) == _norm_text(p2.get(f)) else 0.0
        for f in ("city", "budget", "income_bracket")
    ]
    text_fields = [
        _token_jaccard(p1.get(f), p2.get(f))
        for f in ("occupation", "behavior", "device", "primary_pain_point", "interest")
    ]

    psych1 = p1.get("psychology", {}) if isinstance(p1.get("psychology"), dict) else {}
    psych2 = p2.get("psychology", {}) if isinstance(p2.get("psychology"), dict) else {}
    psych_sims: list[float] = []
    for key in ("risk_taking", "price_sensitivity", "brand_loyalty", "technology_adoption"):
        v1 = _ORDINAL_TRAIT_LEVELS.get(_norm_text(psych1.get(key, "Medium")), 1)
        v2 = _ORDINAL_TRAIT_LEVELS.get(_norm_text(psych2.get(key, "Medium")), 1)
        psych_sims.append(1.0 - abs(v1 - v2) / 2.0)

    components = [age_sim, *exact_fields, *text_fields, *psych_sims]
    return round(sum(components) / len(components), 4)


def detect_exact_duplicates(personas: list[dict]) -> list[dict]:
    """Identify pairs of personas whose structured attributes are completely identical."""
    duplicates: list[dict] = []
    for i in range(len(personas)):
        fp_i = _structured_fingerprint(personas[i])
        for j in range(i + 1, len(personas)):
            if fp_i == _structured_fingerprint(personas[j]):
                same_name = _norm_text(personas[i].get("name")) == _norm_text(personas[j].get("name"))
                duplicates.append(
                    {
                        "persona_a": personas[i].get("persona_id", f"idx-{i}"),
                        "persona_b": personas[j].get("persona_id", f"idx-{j}"),
                        "name_a": personas[i].get("name", ""),
                        "name_b": personas[j].get("name", ""),
                        "same_name": same_name,
                        "similarity": 1.0,
                        "reason": (
                            "Exact duplicate profile (identical structured attributes and name)."
                            if same_name
                            else "Identical structured attribute profile across all demographic and psychographic fields."
                        ),
                    }
                )
    return duplicates


def detect_similar_personas(personas: list[dict], threshold: float = 0.8) -> list[dict]:
    """
    Identify non-identical persona pairs whose structured-attribute similarity meets threshold.
    Exact structured duplicates are reported separately via detect_exact_duplicates().
    """
    similar: list[dict] = []
    for i in range(len(personas)):
        fp_i = _structured_fingerprint(personas[i])
        for j in range(i + 1, len(personas)):
            if fp_i == _structured_fingerprint(personas[j]):
                continue
            sim = compute_persona_attribute_similarity(personas[i], personas[j])
            if sim >= threshold:
                similar.append(
                    {
                        "persona_a": personas[i].get("persona_id", f"idx-{i}"),
                        "persona_b": personas[j].get("persona_id", f"idx-{j}"),
                        "name_a": personas[i].get("name", ""),
                        "name_b": personas[j].get("name", ""),
                        "similarity": sim,
                        "reason": f"High structured-attribute similarity ({sim:.2f} >= {threshold:.2f}).",
                    }
                )
    return similar


def validate_persona_consistency(persona: dict) -> list[str]:
    """Validate internal coherence of a single persona profile without imposing demographic stereotypes."""
    warnings: list[str] = []
    pid = str(persona.get("persona_id") or persona.get("name") or "Unknown")

    for req_field in ("name", "city", "occupation", "behavior", "primary_pain_point"):
        if not str(persona.get(req_field, "")).strip():
            warnings.append(f"{pid}: missing required field '{req_field}'.")

    behavior = str(persona.get("behavior", "")).strip()
    if behavior and len(behavior.split()) > 6:
        warnings.append(f"{pid}: behavioral segment label '{behavior}' is overly verbose (>6 words).")

    pain = str(persona.get("primary_pain_point", "")).strip()
    if pain and len(pain) < 4:
        warnings.append(f"{pid}: primary_pain_point is too brief to guide persona responses.")

    psych = persona.get("psychology", {}) if isinstance(persona.get("psychology"), dict) else {}
    low_beh = behavior.lower()
    if "price" in low_beh and _norm_text(psych.get("price_sensitivity")) == "low":
        warnings.append(
            f"{pid}: behavioral segment '{behavior}' conflicts with Low price_sensitivity."
        )
    if "technology" in low_beh and _norm_text(psych.get("technology_adoption")) == "low":
        warnings.append(
            f"{pid}: behavioral segment '{behavior}' conflicts with Low technology_adoption."
        )
    return warnings


def validate_panel_diversity(
    personas: list[dict],
    expected_segments: dict[str, int] | None = None,
    similarity_threshold: float = 0.8,
) -> PanelDiversityReport:
    """Assess demographic breadth, segment alignment, duplicates, similarity, and internal consistency."""
    n = len(personas)
    if n == 0:
        return PanelDiversityReport(
            panel_size=0,
            unique_segments=0,
            segment_alignment_ok=not bool(expected_segments),
            diversity_limitations=["Empty persona panel: no personas available to evaluate diversity."],
            is_diverse=False,
        )

    seg_counts = dict(Counter(str(p.get("behavior", "Unspecified")).strip() or "Unspecified" for p in personas))
    cities = {_norm_text(p.get("city")) for p in personas if _norm_text(p.get("city"))}
    occupations = {_norm_text(p.get("occupation")) for p in personas if _norm_text(p.get("occupation"))}
    ages = [int(p["age"]) for p in personas if p.get("age") is not None]

    psych_vectors = set()
    for p in personas:
        psych = p.get("psychology", {}) if isinstance(p.get("psychology"), dict) else {}
        psych_vectors.add(
            (
                _norm_text(psych.get("risk_taking", "Medium")),
                _norm_text(psych.get("price_sensitivity", "Medium")),
                _norm_text(psych.get("brand_loyalty", "Medium")),
                _norm_text(psych.get("technology_adoption", "Medium")),
            )
        )
    psych_score = round(len(psych_vectors) / n, 3)

    exact_dupes = detect_exact_duplicates(personas)
    similar_pairs = detect_similar_personas(personas, threshold=similarity_threshold)
    consistency_warnings: list[str] = []
    for p in personas:
        consistency_warnings.extend(validate_persona_consistency(p))

    alignment_ok = True
    target_segments = dict(expected_segments or {})
    if target_segments:
        for seg, expected_cnt in target_segments.items():
            actual_cnt = seg_counts.get(seg, 0)
            if actual_cnt != expected_cnt:
                alignment_ok = False
                consistency_warnings.append(
                    f"Segment '{seg}' count mismatch: expected {expected_cnt}, got {actual_cnt}."
                )

    limitations: list[str] = [
        "Synthetic personas reflect configured priors/prompts rather than probability-sampled human respondents."
    ]
    if n == 1:
        limitations.append("Single-persona panel (n=1): segment and demographic diversity cannot be evaluated.")
    elif len(seg_counts) == 1 and not target_segments:
        limitations.append("All personas share a single behavioral segment.")
    if len(cities) == 1 and n >= 2:
        limitations.append(f"All {n} personas originate from a single city.")

    is_diverse = (
        not exact_dupes
        and not similar_pairs
        and alignment_ok
        and (n == 1 or len(seg_counts) > 1 or bool(target_segments))
    )

    return PanelDiversityReport(
        panel_size=n,
        unique_segments=len(seg_counts),
        segment_distribution=seg_counts,
        target_segment_distribution=target_segments,
        segment_alignment_ok=alignment_ok,
        unique_cities=len(cities),
        unique_occupations=len(occupations),
        age_min=min(ages) if ages else None,
        age_max=max(ages) if ages else None,
        psychographic_diversity_score=psych_score,
        exact_duplicate_pairs=exact_dupes,
        high_similarity_pairs=similar_pairs,
        consistency_warnings=consistency_warnings,
        diversity_limitations=limitations,
        is_diverse=is_diverse,
    )


def preview_custom_persona(
    candidate: PersonaProfile | dict,
    existing_personas: list[dict] | None = None,
    similarity_threshold: float = 0.8,
) -> dict:
    """
    Validate a candidate Persona Maker profile before saving and report consistency
    checks plus similarity/duplicate warnings against saved personas.
    """
    model = candidate if isinstance(candidate, PersonaProfile) else PersonaProfile.model_validate(candidate)
    data = model.model_dump()
    if isinstance(candidate, dict) and candidate.get("source_label") in ("manual", "ai_generated"):
        data["source_label"] = candidate["source_label"]
    else:
        data["source_label"] = "manual"

    consistency_warnings = validate_persona_consistency(data)
    similarity_warnings: list[dict] = []
    exact_duplicates: list[dict] = []

    fp_new = _structured_fingerprint(data)
    for other in existing_personas or []:
        if other.get("persona_id") == data.get("persona_id"):
            continue
        if _structured_fingerprint(other) == fp_new:
            exact_duplicates.append(
                {
                    "existing_id": other.get("persona_id"),
                    "existing_name": other.get("name"),
                    "similarity": 1.0,
                }
            )
            continue
        sim = compute_persona_attribute_similarity(data, other)
        if sim >= similarity_threshold:
            similarity_warnings.append(
                {
                    "existing_id": other.get("persona_id"),
                    "existing_name": other.get("name"),
                    "similarity": sim,
                }
            )

    return {
        "persona": data,
        "valid": True,
        "consistency_warnings": consistency_warnings,
        "exact_duplicates": exact_duplicates,
        "similarity_warnings": similarity_warnings,
    }
