import random

from .llm_router import LLMRouter
from .memory_manager import UserMemory
from .persona_generator import format_compact_persona_card
from .schemas import InterviewTurn


def _baseline_answer(question: str, persona: dict) -> dict:
    """Deterministic rule-based answer used ONLY for baseline benchmarking."""
    behavior = persona.get("behavior", "").lower()
    pain = persona.get("primary_pain_point", "high costs").lower()
    occ = persona.get("occupation", "user")
    q_lower = question.lower()

    if any(k in q_lower for k in ["price", "pay", "subscription", "cost", "₹", "$", "fee", "discount"]):
        if behavior == "price conscious":
            answer = f"Honestly, {pain} is my biggest hurdle. As a {occ}, I would only use this with a free tier or student discount."
            sentiment, pol, adoption = "Skeptical", -0.4, random.randint(35, 60)
        elif behavior == "technology focused":
            answer = "If the automation saves me hours every week, paying a monthly subscription makes sense."
            sentiment, pol, adoption = "Positive", 0.65, random.randint(75, 95)
        else:
            answer = "I prefer clear upfront pricing without surprise lock-ins."
            sentiment, pol, adoption = "Neutral", 0.05, random.randint(55, 78)
    else:
        answer = f"As a {occ} ({behavior}), I would adopt this if it directly resolves {pain} without adding friction."
        sentiment, pol, adoption = "Neutral", 0.15, random.randint(55, 82)

    return {
        "question": question,
        "answer": answer,
        "sentiment": sentiment,
        "polarity_score": pol,
        "adoption_score": adoption,
    }


def _format_chat_history_fallback(chat_history: list[dict] | None, limit: int = 5) -> str:
    if not chat_history:
        return "No prior conversation."
    recent = chat_history[-(limit * 2) :]
    lines = []
    for msg in recent:
        role = "Interviewer" if msg.get("role") == "user" else "You"
        lines.append(f"- {role}: {str(msg.get('content', ''))[:220]}")
    return "\n".join(lines)


def generate_answer(
    question: str,
    persona: dict,
    product_name: str = "this product",
    memory: UserMemory | None = None,
    router: LLMRouter | None = None,
    chat_history: list[dict] | None = None,
    kind: str = "chat",
    use_llm: bool = True,
    study_id: str | None = None,
    include_cross_study: bool = False,
) -> dict:
    """
    Qual Researcher / Extender: Return a live persona-authentic answer grounded in
    2-tier persistent memory (rolling summary + recalled turns + recent turns).
    Never emits fake template replies during live runs.
    """
    p_name = persona.get("name", "User")
    p_id = persona.get("persona_id")
    persona_card = format_compact_persona_card(persona)

    if memory is not None:
        context_block = memory.format_context_for_prompt(
            p_name,
            question,
            study_id=study_id,
            include_cross_study=include_cross_study,
            persona_id=p_id,
        )
    else:
        context_block = _format_chat_history_fallback(chat_history)

    if not use_llm:
        result = _baseline_answer(question, persona)
        result["provider"] = "baseline"
        result["model"] = "heuristic-v1"
        if memory is not None:
            memory.add_memory(
                question=question,
                answer=result["answer"],
                persona_name=p_name,
                kind=kind,
                sentiment=result["sentiment"],
                polarity_score=float(result.get("polarity_score", 0.0)),
                study_id=study_id,
                persona_id=p_id,
            )
        return result

    active_router = router
    if active_router is None:
        candidate = LLMRouter()
        if candidate.available_cloud_provider() or candidate.check_ollama_available():
            active_router = candidate
    elif kind == "chat":
        active_router.exhausted_providers.clear()

    if active_router is None:
        raise RuntimeError(
            "No live LLM provider available (check GEMINI_API_KEY, GROQ_API_KEY, or Ollama)."
        )

    system_prompt = (
        f"You are {p_name}, a real synthetic research participant evaluating '{product_name}'. "
        "Respond naturally in 2-4 concise sentences staying strictly faithful to your persona "
        "and your previous statements/feature feedback in memory.\n"
        f"{persona_card}"
    )
    user_prompt = (
        f"Your Prior Context & Feature Feedback:\n{context_block}\n\n"
        f"Current Question from Researcher:\n{question}\n\n"
        "Provide your answer, sentiment ('Positive', 'Neutral', or 'Skeptical'), "
        "polarity_score (-1.0 to 1.0), and adoption_score (0 to 100)."
    )
    res = active_router.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=InterviewTurn,
        prefer_fast=True,
        max_tokens=450,
        temperature=0.5,
    )
    parsed: InterviewTurn = res.parsed
    result = {
        "question": question,
        "answer": parsed.answer,
        "sentiment": parsed.sentiment,
        "polarity_score": float(parsed.polarity_score),
        "adoption_score": int(parsed.adoption_score),
        "provider": res.provider,
        "model": res.model,
    }

    if memory is not None:
        memory.add_memory(
            question=question,
            answer=result["answer"],
            persona_name=p_name,
            kind=kind,
            sentiment=result["sentiment"],
            polarity_score=float(result.get("polarity_score", 0.0)),
            study_id=study_id,
            persona_id=p_id,
        )

    return result


def conduct_full_interview(
    questions: list[str],
    persona: dict,
    memory: UserMemory | None = None,
    product_name: str = "this product",
    router: LLMRouter | None = None,
    use_llm: bool = True,
) -> list[dict]:
    """Conduct sequential multi-turn interview so each answer remembers prior answers & feature ratings."""
    transcript: list[dict] = []
    for q in questions:
        turn = generate_answer(
            question=q,
            persona=persona,
            product_name=product_name,
            memory=memory,
            router=router,
            kind="interview",
            use_llm=use_llm,
        )
        transcript.append(turn)
    return transcript
