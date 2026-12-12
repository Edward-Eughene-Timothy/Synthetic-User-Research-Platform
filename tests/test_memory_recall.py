from src.memory_manager import UserMemory


def test_memory_retains_long_range_feature_and_budget_context(tmp_path):
    db_file = tmp_path / "test_memory.db"
    mem = UserMemory(session_id="sess-1", db_path=db_file)

    # Older turns beyond the recent 5-turn window
    mem.add_memory(
        question="Feature feedback on student discount (rating 5/5)",
        answer="I love the student discount because my ₹500 monthly budget is very tight.",
        persona_name="Aarav (20)",
        kind="feature_feedback",
        sentiment="Positive",
        polarity_score=0.8,
    )
    mem.add_memory(
        question="What is your biggest frustration?",
        answer="Hidden subscription paywalls and slow offline loading.",
        persona_name="Aarav (20)",
        kind="interview",
        sentiment="Skeptical",
        polarity_score=-0.5,
    )

    # 6 newer unrelated turns to push the earlier turns out of the recent 5 window
    for i in range(6):
        mem.add_memory(
            question=f"General UI question {i}",
            answer=f"The dashboard layout looks fine in step {i}.",
            persona_name="Aarav (20)",
            kind="chat",
            sentiment="Neutral",
            polarity_score=0.0,
        )

    ctx = mem.build_context_window("Aarav (20)", "Tell me again about your budget and student discount")
    assert ctx["total_turns"] == 8
    assert len(ctx["recent_turns"]) == 5
    assert "student discount" in ctx["rolling_summary"]

    recalled_answers = " ".join(t["answer"] for t in ctx["recalled_turns"])
    assert "student discount" in recalled_answers or "budget" in recalled_answers

    prompt_text = mem.format_context_for_prompt("Aarav (20)", "What about the student discount?")
    assert "Earlier Memory Summary" in prompt_text
    assert "Recent Conversation" in prompt_text
